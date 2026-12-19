#!/usr/bin/env python3
"""1 種類の文だけでアンカー文(codec の学習データ)を作る。

codec は「どの出典の文か」しか運ばず、出典の中の文ごとの違いは運ばなかった(11/14、analyze_1d.py)。
学習データを 1 種類の文に絞ると、出典を当てても損失は下がらないので、文ごとの中身を学ぶかを確かめる。

  --source prm800k : 今のアンカー文から PRM800K の文だけ(codec_transfer の texts.jsonl の文は学習から除く)
  --source gsm8k   : GSM8K の train の問題文(評価に使う test とは別)
学習用(--out)と、測定用の文(--eval_out、group = heldout)を書き出す。出力が既にあると止まる。

使い方(リポジトリの最上位で):
  python make_anchor_subset.py --source prm800k \
      --anchors data/vision_codec_anchor_text/mixed_cose_ocr_prm800k_trunc8000.jsonl \
      --exclude analysis/codec_transfer/texts.jsonl \
      --out data/vision_codec_anchor_text/prm800k_only.jsonl --eval_out analysis/eval_texts_prm800k.jsonl
  python make_anchor_subset.py --source gsm8k \
      --out data/vision_codec_anchor_text/gsm8k_train.jsonl --eval_out analysis/eval_texts_gsm8k_train.jsonl
"""
import argparse
import json
import os
import random
import sys


def write(path, rows):
    if os.path.exists(path):
        sys.exit(f"[error] {path} が既にある")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["prm800k", "gsm8k"])
    ap.add_argument("--anchors", default="data/vision_codec_anchor_text/mixed_cose_ocr_prm800k_trunc8000.jsonl")
    ap.add_argument("--exclude", default="analysis/codec_transfer/texts.jsonl")
    ap.add_argument("--n_eval", type=int, default=150)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval_out", required=True)
    args = ap.parse_args()
    for p in (args.out, args.eval_out):
        if os.path.exists(p):
            sys.exit(f"[error] {p} が既にある")

    if args.source == "prm800k":
        rows = [json.loads(l) for l in open(args.anchors, encoding="utf-8") if l.strip()]
        rows = [r for r in rows if "PRM800K" in r.get("dataset", "")]
        excl = set()
        if args.exclude and os.path.exists(args.exclude):
            excl = {json.loads(l)["text"][:8000] for l in open(args.exclude, encoding="utf-8") if l.strip()}
        # 測定用は codec_transfer の heldout と同じく「学習に使わない文」。ここでは除外リストの PRM800K の文を使う
        held = [r for r in rows if r["text"][:8000] in excl]
        train = [r for r in rows if r["text"][:8000] not in excl]
        eval_rows = [{"idx": i, "group": "heldout", "text": r["text"]} for i, r in enumerate(held[: args.n_eval])]
    else:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="train")
        allr = [{"text": q, "dataset": "openai/gsm8k@train"} for q in ds["question"]]
        rnd = random.Random(0)
        idx = list(range(len(allr)))
        rnd.shuffle(idx)
        held_idx = set(idx[: args.n_eval])
        train = [allr[i] for i in range(len(allr)) if i not in held_idx]
        eval_rows = [{"idx": k, "group": "heldout", "text": allr[i]["text"]} for k, i in enumerate(idx[: args.n_eval])]

    write(args.out, train)
    write(args.eval_out, eval_rows)
    lens = sorted(len(r["text"]) for r in train)
    print(f"[done] 学習用 {args.out}: {len(train)} 文(文字数の中央値 {lens[len(lens)//2]}、最大 {lens[-1]})")
    print(f"[done] 測定用 {args.eval_out}: {len(eval_rows)} 文(学習用とは重ならない)")


if __name__ == "__main__":
    main()
