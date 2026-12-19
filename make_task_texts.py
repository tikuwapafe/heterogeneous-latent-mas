#!/usr/bin/env python3
"""タスクの問題文を、inject_const.py の --texts で読める jsonl にする(idx, group, text)。

アンカー文と同じ「Message: {文} Acknowledge.」の形に問題文を入れて注入を測るためのもの。
VW の評価では注入が問題によらずほぼ一定(cos 0.998〜0.9999)、アンカー文では 0.73〜0.95 だった。
タスクの問題文をアンカー文の形で入れて、
  - 注入がアンカー文のようにばらつく → 一定になるのは VW の役割のプロンプト・前段の memory の側が原因
  - タスクの問題文でも一定           → 問題文そのもの(分布)が原因
を切り分ける。

使い方(リポジトリの最上位で):
  python make_task_texts.py --out analysis/task_texts.jsonl --n 200
group は gsm8k / humanevalplus。評価と同じく各タスクの先頭から取る。出力が既にあると止まる。
"""
import argparse
import json
import os
import sys

from datasets import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"[error] {args.out} が既にある")
    rows = []
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    for i in range(min(args.n, len(gsm))):
        rows.append({"idx": len(rows), "group": "gsm8k", "text": gsm[i]["question"]})
    he = load_dataset("evalplus/humanevalplus", split="test")
    for i in range(min(args.n, len(he))):
        rows.append({"idx": len(rows), "group": "humanevalplus", "text": he[i]["prompt"]})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"[done] {args.out}: {dict(Counter(r['group'] for r in rows))}")


if __name__ == "__main__":
    main()
