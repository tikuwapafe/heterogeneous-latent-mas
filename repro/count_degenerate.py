#!/usr/bin/env python3
"""出力が「同じ行の繰り返し」で壊れた問題の割合を数える。

判定: 空でない行が20行以上あり、そのうち半分以上が同じ1行で占められていたら「壊れた」とする。
(例: judger が "fc\nfc\nfc..." を生成上限まで出し続けたケース)

usage: python repro/count_degenerate.py                       # repro_runs 以下の全実行
       python repro/count_degenerate.py repro_runs/bf16_seed7  # 指定したディレクトリだけ
"""
import glob
import json
import sys
from collections import Counter


def degenerate(text):
    lines = [l.strip() for l in (text or "").split("\n") if l.strip()]
    if len(lines) < 20:
        return False
    return Counter(lines).most_common(1)[0][1] / len(lines) > 0.5


roots = sys.argv[1:] or ["repro_runs/*"]
for root in roots:
    for p in sorted(glob.glob(f"{root}/*/preds.jsonl")):
        rows = {}
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                rows[r.get("problem_idx", len(rows))] = r   # 再開で重複した行は後のほうを使う
        rs = list(rows.values())
        if not rs:
            print(f"{p:75s} n=  0  (空)")
            continue
        d = sum(degenerate(r.get("llm_resp") or r.get("raw_prediction")) for r in rs)
        print(f"{p:75s} n={len(rs):3d}  繰り返しで壊れた={d:3d} ({100 * d / len(rs):4.1f}%)")
