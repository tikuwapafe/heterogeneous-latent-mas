#!/usr/bin/env python
"""soft と hard の rollout がたどった内容(logit lens の列 = preds.jsonl の lens_text)を、問題ごとに比べる(12/19 作成、GPU なし)。

同じ問題(id)の self の行どうしで、
  一致        2 つの lens_text が完全に同じ
  分かれた位置 先頭から何文字目で初めて違ったか(全体の長さに対する割合も)
  一致度      difflib の ratio
を数え、n ごとにまとめる。分かれた例を、分かれた位置の前後つきで出す。

  python compare_lens.py analysis/calibrated_rollout/Qwen3-VL-2B-Thinking_copy_soft \\
                         analysis/calibrated_rollout/Qwen3-VL-2B-Thinking_copy_hard
"""
import argparse
import difflib
import json
import os
from collections import defaultdict


def load(run):
    rows = [json.loads(l) for l in open(os.path.join(run, "preds.jsonl"), encoding="utf-8") if l.strip()]
    return {r["id"]: r for r in rows if r.get("cond") == "self" and r.get("lens_text") is not None}


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("soft")
    ap.add_argument("hard")
    ap.add_argument("--examples", type=int, default=8)
    a = ap.parse_args()
    S, H = load(a.soft), load(a.hard)
    ids = sorted(set(S) & set(H))
    print(f"# {os.path.basename(a.soft.rstrip('/'))} vs {os.path.basename(a.hard.rstrip('/'))}(共通 {len(ids)} 問)")
    g = defaultdict(list)
    ex = []
    for i in ids:
        s, h = S[i]["lens_text"], H[i]["lens_text"]
        d = first_diff(s, h)
        ratio = difflib.SequenceMatcher(None, s, h).ratio()
        rec = (d, len(h), ratio, S[i]["correct"], H[i]["correct"])
        g[S[i]["n_pairs"]].append(rec)
        g["全体"].append(rec)
        if d is not None:
            ex.append((d / max(len(h), 1), i, S[i]["n_pairs"], d, s, h))
    for n in sorted([k for k in g if k != "全体"]) + ["全体"]:
        rs = g[n]
        same = sum(r[0] is None for r in rs)
        fr = sorted(r[0] / max(r[1], 1) for r in rs if r[0] is not None)
        med = f"{fr[len(fr) // 2]:.2f}" if fr else "-"
        print(f"  n = {n}: {len(rs)} 問、完全に一致 {same}、分かれた位置(長さに対する割合)の中央値 {med}、"
              f"一致度の平均 {sum(r[2] for r in rs) / len(rs):.3f}、正解 soft {sum(r[3] for r in rs)} / hard {sum(r[4] for r in rs)}")
    ex.sort()
    print(f"  早く分かれた例({min(a.examples, len(ex))} 個)")
    for fr, i, n, d, s, h in ex[: a.examples]:
        lo = max(0, d - 30)
        print(f"    {i} n={n} {d} 文字目({fr:.2f})\n      soft …{s[lo:d + 30]!r}\n      hard …{h[lo:d + 30]!r}")


if __name__ == "__main__":
    main()