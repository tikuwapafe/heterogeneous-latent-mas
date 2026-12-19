#!/usr/bin/env python3
"""新しい学習方法の段階 1 の教師データ: 問題文ありの Qwen に GSM8K の train の問題を解かせ、生成したトークンを保存する。

学習では「問題文なしの受け手 + 注入」を、この教師の生成した列に沿わせる (teacher forcing)。
教師の logits は学習のときに問題文ありで forward し直せば得られるので、ここではトークン列だけを残す。

プロンプト: VW の judger と同じ文面 (prompts.py の build_agent_message_sequential_latent_mas、role="judger")
  を、画像なしのテキストだけで。noq_hidden.py と同じ args (model_name="vw-run") で作る。最初の 1 問のプロンプトを表示する。
生成: VW の評価と同じ temperature 0.6 / top_p 0.95 (--temperature 0 で greedy)。--max_new_tokens 既定 512
  (学習で使うのは先頭 256〜512 トークン。答えまで要るときは 2048)。

バッチ: --bs > 1 のときは左 padding で generate する。最初に --check_padding で
  greedy のバッチ 1 とバッチ N の先頭トークンが一致するかを確かめる (一致しなければ --bs 1 で回す)。

出力: <out>/teacher.jsonl (1 行 = 1 問: idx, question, gold, gen_ids, text, n_tokens, finished, pred, ok)、
      <out>/config.json、<out>/prompt_example.txt。途中から再開できる (済んだ idx は飛ばす)。

使い方 (リポジトリ直下で):
    CUDA_VISIBLE_DEVICES=0 python -u repro/gen_teacher.py --check_padding --bs 8
    CUDA_VISIBLE_DEVICES=0 nohup python -u repro/gen_teacher.py --n 2000 --bs 8 \
        > repro_runs/ablation_logs/gen_teacher_gsm8k_train.log 2>&1 &
"""
import argparse
import json
import os
import sys
import time
from itertools import islice
from typing import List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

QWEN = "Qwen/Qwen3-VL-2B-Thinking"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--split", default="train")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/teacher_gsm8k_train")
    ap.add_argument("--check_padding", action="store_true",
                    help="greedy でバッチ 1 とバッチ --bs を比べるだけ (保存しない)")
    args = ap.parse_args()

    from argparse import Namespace

    from transformers import set_seed

    from data import load_gsm8k
    from models import ModelWrapper
    from prompts import build_agent_message_sequential_latent_mas
    from utils import extract_answer_with_meta, normalize_answer

    set_seed(args.seed)
    margs = Namespace(latent_space_realign=False, use_second_HF_model=False, model_name=QWEN, task="gsm8k")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = ModelWrapper(QWEN, device, use_vllm=False, args=margs)
    model, tok = wrapper.model, wrapper.tokenizer
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pargs = Namespace(model_name="vw-run", task="gsm8k")  # noq_hidden.py と同じ
    holders = [m for m in (model, getattr(model, "model", None)) if m is not None and hasattr(m, "rope_deltas")]
    _eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    eos_ids = set(_eos if isinstance(_eos, (list, tuple)) else ([_eos] if _eos is not None else []))
    if tok.eos_token_id is not None:
        eos_ids.add(tok.eos_token_id)
    print(f"[teacher] eos ids {sorted(eos_ids)}  pad id {pad_id}", flush=True)

    def prompt_of(q: str) -> str:
        msgs = build_agent_message_sequential_latent_mas(
            role="judger", question=q, context="", method="vision_latent_mas_codec_new", args=pargs)
        return wrapper.render_chat(msgs, add_generation_prompt=True)

    @torch.no_grad()
    def generate(prompts: List[str], greedy: bool, max_new: int) -> List[List[int]]:
        enc = tok(prompts, add_special_tokens=False, return_tensors="pt", padding=True).to(device)
        for m in holders:
            m.rope_deltas = None
        out = model.generate(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], max_new_tokens=max_new,
            do_sample=(not greedy) and args.temperature > 0, temperature=None if greedy else args.temperature,
            top_p=None if greedy else args.top_p, pad_token_id=pad_id)
        L = enc["input_ids"].shape[1]
        res = []
        for row in out[:, L:].tolist():
            # 最初の終わりのトークン (eos) までで切る (eos は残す)。バッチで先に終わった行の後ろの pad を落とすため
            ids = []
            for t in row:
                ids.append(t)
                if t in eos_ids:
                    break
            res.append(ids)
        return res

    items = list(islice(load_gsm8k(split=args.split), args.n))
    print(f"[teacher] {len(items)} items from split={args.split}", flush=True)

    if args.check_padding:
        k = max(2, min(args.bs, 8))
        qs = [it["question"] for it in items[:k]]
        ps = [prompt_of(q) for q in qs]
        single = [generate([p], True, 64)[0] for p in ps]
        batch = generate(ps, True, 64)
        for i, (a, b) in enumerate(zip(single, batch)):
            same = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                same += 1
            lens = len(tok(ps[i], add_special_tokens=False)["input_ids"])
            print(f"[check] #{i} prompt_len={lens} 先頭から一致したトークン {same}/{min(len(a), len(b))}"
                  f"  single={tok.decode(a[:20])!r}  batch={tok.decode(b[:20])!r}", flush=True)
        print("[check] 長さの違うプロンプトで、ほぼ全部 (64 前後) 一致すればバッチで回してよい。"
              "数トークンでずれるなら --bs 1", flush=True)
        return

    out_dir = os.path.join(ROOT, args.out)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "teacher.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["idx"] for l in f if l.strip()}
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "prompt_example.txt"), "w", encoding="utf-8") as f:
        f.write(prompt_of(items[0]["question"]))
    print("[teacher] prompt example:\n" + prompt_of(items[0]["question"]), flush=True)

    todo = [i for i in range(len(items)) if i not in done]
    print(f"[teacher] resume={len(done)} todo={len(todo)}", flush=True)
    t0 = time.time()
    n_new = 0
    with open(out_path, "a", encoding="utf-8") as fout:
        for s in range(0, len(todo), args.bs):
            idxs = todo[s:s + args.bs]
            prompts = [prompt_of(items[i]["question"]) for i in idxs]
            gens = generate(prompts, args.temperature <= 0, args.max_new_tokens)
            for i, ids in zip(idxs, gens):
                text = tok.decode(ids, skip_special_tokens=True)
                pred_raw, _ = extract_answer_with_meta(text, "gsm8k")
                pred = normalize_answer(pred_raw)
                gold = str(items[i].get("gold", "")).strip()
                rec = {"idx": i, "question": items[i]["question"], "gold": gold, "gen_ids": ids, "text": text,
                       "n_tokens": len(ids), "finished": "</think>" in text, "pred": pred,
                       "ok": bool(pred and gold and pred == gold)}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            n_new += len(idxs)
            el = time.time() - t0
            print(f"[teacher] {len(done) + n_new}/{len(items)}  {el / n_new:.1f} s/問  "
                  f"残り約 {(len(todo) - n_new) * el / n_new / 3600:.1f} 時間", flush=True)
    print("[teacher] all done", flush=True)


if __name__ == "__main__":
    main()
