#!/usr/bin/env python3
"""改良版 VW を GSM8K の問題文なしの judger で測る(12/13 作成。repro/noq_hidden.py の続き。学習なし)

送り手:問題文を書き写させるプロンプト(思考を空で閉じる)で latent rollout を T step(T = 問題文のトークン数 + --extra_steps)。
        戻し方(--feedback)vw / soft / hard は calibrated_rollout.py と同じ。一番確率の高いトークンが <|im_end|> になった
        step で切る(--trim im_end)。
codec :Calibrated で学習した第 2 版(runs_codec/v2_k{K}/codec.pt)をそのまま使う(自然な文章では学習していない)。
judger:noq_hidden.py の --inject_at input と同じ。問題文なしの judger の user message の先頭の目印を N 本のベクトルに差し替え、
        普通に生成して答えを読む(位置はテキストと同じ連番)。

--stage:
  emb          問題文の各トークンの入力埋め込みをそのまま(= テキストで渡すのと同じ。noq_hidden.py の emb と同じ中身)
  emb_codec    問題文の埋め込みを codec で K 本
  emb_interp   問題文の埋め込みを線形補間で K 本
  roll         rollout で戻したベクトルをそのまま
  roll_codec   rollout で戻したベクトルを codec で K 本(改良版 VW の本体)
  roll_interp  rollout で戻したベクトルを線形補間で K 本
--cond self / shuf(Sattolo の巡回置換、noq_hidden.py と同じ)/ zero(何も渡さない)

時間とトークン数も記録する:t_sender(送り手の rollout か埋め込み)、t_codec、t_judger(judger の生成)、
  sender_steps(送り手の forward の回数)、n_vectors(judger に渡した本数)、judger_in(judger の入力の長さ)、gen_tokens。

出力:repro_runs/<TAG>/vision_latent_mas_codec_new_gsm8k/preds.jsonl(noq_hidden.py と同じ形 + 上の欄)。途中から再開できる。

使い方(リポジトリ直下で。codec_train.py・calibrated_rollout.py・calibrated_pilot.py・calibrated_paths.py・rollout_collapse.py
が直下、noq_hidden.py が repro/ にある前提):
  CUDA_VISIBLE_DEVICES=0 python -u repro/noq_rollout_codec.py --stage roll_codec --feedback soft --K 64 --cond self \\
      --tag noqRC_soft_k64_self --n 3          # 動作確認
  CUDA_VISIBLE_DEVICES=0 python -u repro/noq_rollout_codec.py --stage roll_codec --feedback soft --K 64 --cond self \\
      --tag noqRC_soft_k64_self
"""
import argparse
import difflib
import json
import os
import sys
import time
from itertools import islice

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "repro"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from noq_hidden import MARKER, QWEN, char_span_tokens, qkey, sattolo, splice  # noqa: E402

COPY_TMPL = "Copy the following question exactly, word for word.\n\nQuestion:\n{question}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["emb", "emb_codec", "emb_interp", "roll", "roll_codec", "roll_interp"])
    ap.add_argument("--feedback", default="soft", choices=["vw", "soft", "hard"])
    ap.add_argument("--soft_temp", type=float, default=1.0)
    ap.add_argument("--extra_steps", type=int, default=8)
    ap.add_argument("--trim", default="im_end", choices=["im_end", "none"])
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--codecs", default="runs_codec/v2_k{K}/codec.pt")
    ap.add_argument("--cond", required=True, choices=["self", "shuf", "zero"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shuffle_seed", type=int, default=0)
    args = ap.parse_args()

    from argparse import Namespace

    from transformers import set_seed

    import calibrated_pilot as cp
    import codec_train as ct
    import rollout_collapse as rc
    from data import load_gsm8k
    from models import ModelWrapper
    from prompts import build_judger_user_prompt_noq
    from utils import extract_answer_with_meta, normalize_answer

    set_seed(args.seed)
    out_dir = os.path.join(ROOT, "repro_runs", args.tag, "vision_latent_mas_codec_new_gsm8k")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "preds.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["question"] for l in f if l.strip()}
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=1)
    print(f"[noq-rc] {vars(args)}  resume={len(done)}", flush=True)

    items = list(islice(load_gsm8k(split="test"), args.n))
    if len(items) != args.n:
        raise RuntimeError(f"loaded {len(items)} items, expected {args.n}")
    perm = sattolo(len(items), args.shuffle_seed)
    donor_of = {i: (perm[i] if args.cond == "shuf" else i) for i in range(len(items))}

    margs = Namespace(latent_space_realign=False, use_second_HF_model=False, model_name=QWEN, task="gsm8k")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = ModelWrapper(QWEN, device, use_vllm=False, args=margs)
    model, tok = wrapper.model, wrapper.tokenizer
    emb_layer = model.get_input_embeddings()
    lm, lm_path = rc.get_lm(model)
    lm_head = model.get_output_embeddings()
    Ew = lm.get_input_embeddings().weight.float()
    emb_norm = Ew.norm(dim=-1).mean().item()
    H = Ew.shape[1]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    pargs = Namespace(model_name="vw-run", task="gsm8k")

    codec = None
    if args.stage.endswith("_codec"):
        path = os.path.join(ROOT, args.codecs.format(K=args.K))
        ck = torch.load(path, map_location="cpu")
        a = ck["args"]
        if a["K"] != args.K or a.get("feat") != "emb":
            sys.exit(f"{path} は K {a['K']}・入力 {a.get('feat')}(K {args.K}・emb のはず)")
        codec = ct.Codec(H, args.K, a["d"], a["heads"], a["enc_layers"], a["dec_layers"], a["max_in"], emb_norm,
                         residual=(a.get("init") == "interp")).to(device)
        codec.load_state_dict(ck["codec"])
        codec.eval()
        print(f"[noq-rc] codec {path}:step {ck['step']}、n_max {ck['n_max']}、max_in {a['max_in']}", flush=True)

    # ---- 送り手
    def sender_prompt(question):
        s = wrapper.render_chat([{"role": "user", "content": COPY_TMPL.format(question=question)}],
                                add_generation_prompt=True)
        s = cp.close_thinking(s, True)  # Thinking モデル:思考を空で閉じる(書き写しを直接始める)
        assert s.endswith("Answer:")
        return s[: -len("Answer:")]

    def question_span(question):
        s = sender_prompt(question)
        st = s.find(question)
        if st < 0:
            raise RuntimeError("question text not found in the sender prompt")
        enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"], char_span_tokens(enc["offset_mapping"], st, st + len(question))

    @torch.no_grad()
    def rollout(ids_list, T):
        ids = torch.tensor([ids_list], device=device)
        x0 = lm.get_input_embeddings()(ids)
        out = lm(inputs_embeds=x0, use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1:, :]
        fed, top = [], []
        for t in range(T):
            logits = lm_head(h)[0, 0].float()
            top.append(int(logits.argmax()))
            if args.feedback == "vw":
                x = h.float()
                x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6) * emb_norm
            elif args.feedback == "soft":
                x = (torch.softmax(logits / args.soft_temp, -1) @ Ew).view(1, 1, -1)
            else:
                x = Ew[top[-1]].view(1, 1, -1)
            fed.append(x[0, 0])
            if t < T - 1:
                o = lm(inputs_embeds=x.to(x0.dtype), past_key_values=past, use_cache=True)
                past, h = o.past_key_values, o.last_hidden_state[:, -1:, :]
        n_keep = top.index(im_end) if (args.trim == "im_end" and im_end in top) else len(top)
        n_keep = max(1, n_keep)
        return torch.stack(fed)[:n_keep], top[:n_keep], T

    def interp(x, K):
        return F.interpolate(x.t().unsqueeze(0), size=K, mode="linear", align_corners=False)[0].t()

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def vectors_for(question):
        """(judger に渡すベクトル [N, H] か None, 記録)"""
        if args.cond == "zero":
            return None, {}
        info = {}
        sync()
        t0 = time.time()
        ids_list, span = question_span(question)
        info["q_tokens"] = len(span)
        if args.stage.startswith("emb"):
            x = emb_layer(torch.tensor([ids_list], device=device))[0, span].float()
            info["sender_steps"] = 0
        else:
            T = len(span) + args.extra_steps
            x, top, T = rollout(ids_list, T)
            txt = tok.decode(top, skip_special_tokens=False)
            info.update(sender_steps=T, roll_kept=int(x.shape[0]),
                        lens_ratio=round(difflib.SequenceMatcher(None, txt, question).ratio(), 4),
                        lens_exact=int(txt.strip() == question.strip()), lens_head=txt[:120])
        sync()
        info["t_sender"] = round(time.time() - t0, 4)
        t1 = time.time()
        if args.stage.endswith("_codec"):
            if x.shape[0] > codec.max_in:
                raise RuntimeError(f"{x.shape[0]} 本が codec の max_in {codec.max_in} を超える")
            xp, pad = ct.pad_batch([x], device)
            x = codec(xp, pad)[0]
        elif args.stage.endswith("_interp"):
            x = interp(x, args.K)
        sync()
        info["t_codec"] = round(time.time() - t1, 4)
        return x, info

    # ---- judger(noq_hidden.py の --inject_at input と同じ)
    noq_text = build_judger_user_prompt_noq("latent", "gsm8k", "", pargs)
    judger_msgs = [{"role": "system", "content": "You are a helpful assistant."},
                   {"role": "user", "content": MARKER + "\n" + noq_text}]
    judger_prompt = wrapper.render_chat(judger_msgs, add_generation_prompt=True)
    m0 = judger_prompt.find(MARKER)
    jenc = tok(judger_prompt, add_special_tokens=False, return_offsets_mapping=True)
    mspan = char_span_tokens(jenc["offset_mapping"], m0, m0 + len(MARKER))
    jids = torch.tensor([jenc["input_ids"]], device=device)
    with torch.no_grad():
        base = emb_layer(jids)[0]
    print("[noq-rc] judger prompt (marker = vectors):\n" + judger_prompt, flush=True)

    # ---- 自己点検:hard の rollout が generate と一致するか(1 問目)
    ids_list, span = question_span(items[0]["question"])
    fb = args.feedback
    args.feedback = "hard"
    _, top0, _ = rollout(ids_list, min(32, len(span) + args.extra_steps))
    args.feedback = fb
    with torch.no_grad():
        ids = torch.tensor([ids_list], device=device)
        g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=len(top0),
                           do_sample=False)[0, ids.shape[1]:].tolist()
    m = next((i for i, (a_, b_) in enumerate(zip(top0, g)) if a_ != b_), min(len(top0), len(g)))
    print(f"[selfcheck] hard の rollout と generate が先頭から一致した数 {m} / {min(len(top0), len(g))}\n"
          f"  rollout :{tok.decode(top0)!r}\n  generate:{tok.decode(g)!r}", flush=True)
    if m == 0:
        raise RuntimeError("rollout の最初のトークンから generate と違う")

    holders = [mm for mm in (model, getattr(model, "model", None)) if mm is not None and hasattr(mm, "rope_deltas")]
    n_ok = 0
    with open(out_path, "a", encoding="utf-8") as fout:
        for i, item in enumerate(items):
            q = item["question"]
            if q in done:
                continue
            donor_q = items[donor_of[i]]["question"]
            vecs, info = vectors_for(donor_q)
            embeds = splice(base, mspan, vecs).unsqueeze(0)
            for mm in holders:
                mm.rope_deltas = None
            gen_kw = dict(max_new_tokens=args.max_new_tokens, do_sample=args.temperature > 0,
                          temperature=args.temperature, top_p=args.top_p, pad_token_id=tok.pad_token_id)
            sync()
            t2 = time.time()
            with torch.no_grad():
                out = model.generate(inputs_embeds=embeds,
                                     attention_mask=torch.ones(embeds.shape[:2], dtype=torch.long, device=device),
                                     **gen_kw)
            sync()
            t_judger = round(time.time() - t2, 3)
            text = tok.decode(out[0], skip_special_tokens=True)
            pred_raw, _ = extract_answer_with_meta(text, "gsm8k")
            pred = normalize_answer(pred_raw)
            gold = str(item.get("gold", "")).strip()
            ok = bool(pred and gold and pred == gold)
            n_ok += ok
            rec = {"question": q, "gold": gold, "prediction": pred, "llm_resp": text, "ok": ok,
                   "stage": args.stage, "feedback": args.feedback if args.stage.startswith("roll") else None,
                   "K": args.K if args.stage.endswith(("_codec", "_interp")) else None, "cond": args.cond,
                   "inject_at": "input", "n_vectors": 0 if vecs is None else int(vecs.shape[0]),
                   "judger_in": int(embeds.shape[1]), "gen_tokens": int(out.shape[1]), "t_judger": t_judger,
                   "donor_key": qkey(donor_q), "problem_idx": i, **info}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if i < 2:
                print(f"[noq-rc] #{i} n_vectors={rec['n_vectors']} {info} gold={gold} pred={pred}\n"
                      f"  response tail: {text[-300:]!r}", flush=True)
            print(f"[noq-rc] {i + 1}/{len(items)} ok={ok}(この実行で {n_ok} 問正解)", flush=True)
    print("[noq-rc] all done", flush=True)


if __name__ == "__main__":
    main()
