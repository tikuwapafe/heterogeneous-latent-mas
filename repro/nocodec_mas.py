#!/usr/bin/env python3
"""codec なしの VW 型 MAS(12/19 作成)。VW と同じ 4 役割(planner → critic → refiner → judger)・同じ文面・同じ入れ方の経路で、
codec を外し、送り手の latent rollout をそのまま次の役割の画像の枠に置き換えで入れる。戻し方だけを変えて比べる。

  --feedback vw    VW と同じ戻し方(最終層の状態を wrapper._apply_latent_realignment で大きさだけ揃える)= codec なしの VW
  --feedback soft  softmax(logits / --soft_temp)で埋め込みを重み付き平均(CIPHER 型)= codec なしの改良版
  --feedback hard  一番確率の高いトークンの埋め込み(= T トークンで打ち切ったテキストを渡すのと同じ)

入れ方:どの役割の入力にも白い画像を 3 枚入れ(--image_size、512px なら 1 枚 256 枠)、
  画像 k の先頭 T 枠を k 番目の送り手の rollout で置き換える(残りの枠は白い画像のまま)。
  critic は planner の分、refiner は 2 人分、judger は 3 人分を受け取る(VW と同じつなぎ方)。
  T(--steps)は 1 枚の枠の数以下。位置は VW と同じ経路(inputs_embeds だけを渡す)で 1 次元の連番。

条件(--cond):self(自分の問題の rollout)/ shuf(別の問題の rollout を judger に渡す。Sattolo、--shuffle_seed)/
  zero(送り手を回さず、白い画像 3 枚だけ)。self は送り手の rollout を --mem_dir に保存し、shuf はそれを読む
  (同じ --feedback・--steps・--image_size の self を先に回す)。

judger:既定は問題文あり(普通の MAS)。--judger_noq で問題文なし(VW_JUDGER_NOQ と同じ文面)。
記録:正答・応答のほか、送り手ごとの rollout の時間、judger の時間・生成トークン数、judger の入力の長さ。
出力:repro_runs/<TAG>/vision_latent_mas_codec_new_gsm8k/preds.jsonl(compare_preds.py がそのまま読める)。途中から再開できる。

使い方(リポジトリ直下で):
  CUDA_VISIBLE_DEVICES=0 python -u repro/nocodec_mas.py --feedback soft --cond self --n 2 --tag ncm_smoke   # 動作確認
  CUDA_VISIBLE_DEVICES=0 python -u repro/nocodec_mas.py --feedback vw --cond self --tag ncm_vw_T256_self
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from argparse import Namespace
from itertools import islice
from typing import List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

QWEN = "Qwen/Qwen3-VL-2B-Thinking"
SENDERS = ["planner", "critic", "refiner"]
N_IMAGES = 3


def qkey(question: str) -> str:
    return hashlib.sha1(question.encode("utf-8")).hexdigest()[:16]


def sattolo(n: int, seed: int) -> List[int]:
    perm = list(range(n))
    rng = random.Random(seed)
    for i in range(n - 1, 0, -1):
        j = rng.randrange(i)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def to_mm(messages, num_images: int):
    """VW の _messages_to_mm と同じ:user の内容を [画像 × num_images, テキスト] にする。system は文字列のまま。"""
    out = []
    for m in messages:
        if m.get("role") == "user" and not isinstance(m.get("content"), list):
            out.append({"role": "user", "content": [{"type": "image"} for _ in range(num_images)]
                        + [{"type": "text", "text": str(m.get("content", ""))}]})
        else:
            out.append(m)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feedback", choices=["vw", "soft", "hard"], default="vw")
    ap.add_argument("--cond", choices=["self", "shuf", "zero"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--steps", type=int, default=256, help="送り手 1 人の rollout の step 数 T(1 枚の画像の枠の数以下)")
    ap.add_argument("--image_size", type=int, default=512, help="白い画像の一辺(512 = 256 枠、448 = 196 枠)")
    ap.add_argument("--soft_temp", type=float, default=1.0)
    ap.add_argument("--judger_noq", action="store_true", help="judger に問題文を見せない")
    ap.add_argument("--mem_dir", default="", help="既定 repro_runs/nocodec_mem/<feedback>_T<steps>_<image_size>")
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shuffle_seed", type=int, default=0)
    args = ap.parse_args()

    from PIL import Image
    from transformers import AutoProcessor, set_seed

    from data import load_gsm8k
    from models import ModelWrapper
    from prompts import build_agent_message_sequential_latent_mas, build_judger_user_prompt_noq
    from utils import extract_answer_with_meta, normalize_answer

    set_seed(args.seed)
    mem_dir = args.mem_dir or os.path.join(ROOT, "repro_runs", "nocodec_mem",
                                           f"{args.feedback}_T{args.steps}_{args.image_size}")
    out_dir = os.path.join(ROOT, "repro_runs", args.tag, "vision_latent_mas_codec_new_gsm8k")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "preds.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["question"] for l in f if l.strip()}
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(args), "mem_dir_used": mem_dir}, f, ensure_ascii=False, indent=1)
    print(f"[nocodec] {vars(args)}  mem_dir={mem_dir}  resume={len(done)}", flush=True)

    items = list(islice(load_gsm8k(split="test"), args.n))
    if len(items) != args.n:
        raise RuntimeError(f"loaded {len(items)} items, expected {args.n}")
    perm = sattolo(len(items), args.shuffle_seed)

    margs = Namespace(latent_space_realign=False, use_second_HF_model=False, model_name=QWEN, task="gsm8k")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = ModelWrapper(QWEN, dev, use_vllm=False, args=margs)
    model, tok = wrapper.model, wrapper.tokenizer
    model.eval()
    emb_layer = model.get_input_embeddings()
    Ew = emb_layer.weight.float() if args.feedback in ("soft", "hard") else None  # [V, H]
    holders = [m for m in (model, getattr(model, "model", None)) if m is not None and hasattr(m, "rope_deltas")]
    pargs = Namespace(model_name="vw-run", task="gsm8k")  # noq_hidden.py と同じ(VW の実行と同じ文面になる)

    proc = AutoProcessor.from_pretrained(QWEN)
    pad_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    white = Image.new("RGB", (args.image_size, args.image_size), (255, 255, 255))

    def msgs_for(role: str, question: str):
        m = build_agent_message_sequential_latent_mas(role=role, question=question, context="",
                                                      method="vision_latent_mas_codec_new", args=pargs)
        if role == "judger" and args.judger_noq:
            users = [i for i, x in enumerate(m) if x.get("role") == "user"]
            if len(users) != 1:
                raise RuntimeError(f"expected 1 user message, got {len(users)}")
            m = [dict(x) for x in m]
            m[users[0]]["content"] = build_judger_user_prompt_noq("latent", "gsm8k", "", pargs)
        return m

    def encode(role: str, question: str):
        chat = proc.apply_chat_template(to_mm(msgs_for(role, question), N_IMAGES), tokenize=False,
                                        add_generation_prompt=True)
        enc = proc(text=[chat], images=[white] * N_IMAGES, return_tensors="pt")
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in enc.items()}, chat

    # 白い画像の埋め込み(VW の _extract_dummy_image_tokens と同じく hidden_states[0] の画像の位置)
    enc0, chat0 = encode("judger", items[0]["question"])
    pos0 = (enc0["input_ids"][0] == pad_id).nonzero().flatten()
    if len(pos0) % N_IMAGES:
        raise RuntimeError(f"image slots {len(pos0)} are not divisible by {N_IMAGES}")
    S = len(pos0) // N_IMAGES
    if args.steps > S:
        raise RuntimeError(f"--steps {args.steps} > slots per image {S}: use a larger --image_size")
    with torch.no_grad():
        hs0 = model(**enc0, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[0][0, pos0]
    white_feats = hs0.detach()
    dmax = max(float((white_feats[k * S:(k + 1) * S] - white_feats[:S]).abs().max()) for k in range(N_IMAGES))
    print(f"[nocodec] {N_IMAGES} white images of {args.image_size}px: {S} slots each, grid "
          f"{enc0['image_grid_thw'].tolist()}, max diff between images {dmax:.2e}", flush=True)
    print("[nocodec] judger prompt:\n" + chat0.replace("<|image_pad|>" * S, f"<|image_pad|>×{S}"), flush=True)

    def build_embeds(enc, mems: Optional[List[torch.Tensor]]):
        ids = enc["input_ids"]
        pos = (ids[0] == pad_id).nonzero().flatten()
        if len(pos) != N_IMAGES * S:
            raise RuntimeError(f"slots changed: {len(pos)} vs {N_IMAGES * S}")
        e = emb_layer(ids)[0].clone()
        e[pos] = white_feats.to(e.dtype)
        for k, m in enumerate(mems or []):
            if m is not None:
                e[pos[k * S:k * S + m.shape[0]]] = m.to(device=dev, dtype=e.dtype)
        return e.unsqueeze(0)

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def rollout(embeds, attn, T):
        for m in holders:
            m.rope_deltas = None
        out = model(inputs_embeds=embeds, attention_mask=attn, use_cache=True, output_hidden_states=True,
                    return_dict=True)
        past = out.past_key_values
        h = out.hidden_states[-1][:, -1, :]
        logits = out.logits[:, -1, :]
        L = embeds.shape[1]
        fed, top = [], []
        for t in range(T):
            top.append(int(logits[0].argmax()))
            if args.feedback == "vw":
                x = wrapper._apply_latent_realignment(h, model)
            elif args.feedback == "soft":
                p = torch.softmax(logits[0].float() / args.soft_temp, -1)
                x = (p @ Ew).view(1, -1)
            else:
                x = Ew[top[-1]].view(1, -1)
            fed.append(x[0].float())
            if t < T - 1:
                mask = torch.ones((1, L + t + 1), dtype=attn.dtype, device=dev)
                o = model(inputs_embeds=x.view(1, 1, -1).to(embeds.dtype), attention_mask=mask, past_key_values=past,
                          use_cache=True, output_hidden_states=True, return_dict=True)
                past = o.past_key_values
                h = o.hidden_states[-1][:, -1, :]
                logits = o.logits[:, -1, :]
        return torch.stack(fed), top

    def chain(question: str):
        mems, info = [], {"t_senders": [], "lens_head": []}
        for role in SENDERS:
            enc, _ = encode(role, question)
            embeds = build_embeds(enc, mems)
            sync()
            t0 = time.time()
            vecs, top = rollout(embeds, enc["attention_mask"], args.steps)
            sync()
            info["t_senders"].append(round(time.time() - t0, 3))
            info["lens_head"].append(tok.decode(top[:120]))
            mems.append(vecs)
        return mems, info

    def mem_path(question: str) -> str:
        return os.path.join(mem_dir, qkey(question) + ".pt")

    n_ok = 0
    with open(out_path, "a", encoding="utf-8") as fout:
        for i, item in enumerate(items):
            q = item["question"]
            if q in done:
                continue
            donor_q = items[perm[i]]["question"] if args.cond == "shuf" else q
            mems, info = None, {"t_senders": None, "lens_head": None}
            if args.cond == "self":
                mems, info = chain(q)
                os.makedirs(mem_dir, exist_ok=True)
                torch.save({"question": q, "mems": [m.half().cpu() for m in mems], **info}, mem_path(q))
            elif args.cond == "shuf":
                if not os.path.exists(mem_path(donor_q)):
                    raise FileNotFoundError(f"{mem_path(donor_q)} がない。同じ設定の --cond self を先に回す")
                rec_mem = torch.load(mem_path(donor_q), map_location="cpu")
                if rec_mem["question"] != donor_q:
                    raise RuntimeError("mem question mismatch")
                mems = [m.float() for m in rec_mem["mems"]]

            enc, _ = encode("judger", q)
            embeds = build_embeds(enc, mems)
            for m in holders:
                m.rope_deltas = None
            sync()
            t0 = time.time()
            with torch.no_grad():
                out = model.generate(inputs_embeds=embeds, attention_mask=enc["attention_mask"],
                                     image_grid_thw=enc["image_grid_thw"], max_new_tokens=args.max_new_tokens,
                                     do_sample=args.temperature > 0, temperature=args.temperature, top_p=args.top_p,
                                     pad_token_id=tok.pad_token_id)
            sync()
            t_judger = time.time() - t0
            text = tok.decode(out[0], skip_special_tokens=True)  # inputs_embeds だけを渡すと新しいトークンだけが返る
            pred_raw, _ = extract_answer_with_meta(text, "gsm8k")
            pred = normalize_answer(pred_raw)
            gold = str(item.get("gold", "")).strip()
            ok = bool(pred and gold and pred == gold)
            n_ok += ok
            rec = {"question": q, "gold": gold, "prediction": pred, "llm_resp": text, "ok": ok,
                   "cond": args.cond, "feedback": args.feedback, "steps": args.steps, "image_size": args.image_size,
                   "slots_per_image": S, "judger_noq": args.judger_noq, "donor_key": qkey(donor_q), "problem_idx": i,
                   "t_senders": info["t_senders"], "t_judger": round(t_judger, 3),
                   "judger_new_tokens": int(out.shape[1]), "judger_input_len": int(embeds.shape[1])}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if i < 2:
                if info["lens_head"]:
                    for role, lh in zip(SENDERS, info["lens_head"]):
                        print(f"[nocodec] #{i} {role} の rollout(logit lens の先頭):{lh[:300]!r}", flush=True)
                print(f"[nocodec] #{i} gold={gold} pred={pred} senders={info['t_senders']}s judger={t_judger:.1f}s "
                      f"new_tokens={out.shape[1]}\n  response tail: {text[-300:]!r}", flush=True)
            print(f"[nocodec] {i + 1}/{len(items)} ok={ok} (この実行で {n_ok} 問正解)", flush=True)
    print("[nocodec] all done", flush=True)


if __name__ == "__main__":
    main()