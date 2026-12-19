#!/usr/bin/env python3
"""注入があることで応答長・考え終われた割合が変わるかを、同じ問題どうしで比べる (preds.jsonl だけ使う。GPU 不要)。

compare_preds.py は中央値と正答率の McNemar だけなので、応答長の差に検定を足す。

  各 tag の要約     : 正答率・考え終われた割合・応答の文字数の中央値 (compare_preds.py の値と合うかで定義を確かめる)
  A:B の比較 (B − A) : 考え終われた割合の McNemar (正確な 2 項検定)、
                     応答の文字数の差の中央値・B の方が長い問題の割合・Wilcoxon の符号順位検定、
                     両方とも考え終われた問題だけでの同じ比較 (打ち切りの影響を除く)

使い方 (リポジトリ直下で):
    python repro/length_compare.py gsm8k fix_zero:padfix_s42_self fix_zero:codec43_s42_self ...
    見つからない tag は飛ばして警告する。
"""
import argparse
import json
import math
import os
import statistics
import sys
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(tag: str, task: str) -> Optional[Dict[str, dict]]:
    p = os.path.join(ROOT, "repro_runs", tag, f"vision_latent_mas_codec_new_{task}", "preds.jsonl")
    if not os.path.exists(p):
        return None
    out: Dict[str, dict] = {}
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["question"]] = r
    return out


def binom_two_sided(k: int, n: int) -> float:
    """McNemar の正確検定 (不一致の n 件のうち k 件が片側)。"""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def wilcoxon_p(diffs: List[float]) -> float:
    d = [x for x in diffs if x != 0]
    if len(d) < 2:
        return 1.0
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(d).pvalue)
    except Exception:
        pass
    # 正規近似 (同順位の補正つき)
    n = len(d)
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    tie_term = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = r
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    mu = n * (n + 1) / 4
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - tie_term / 48)
    if sd == 0:
        return 1.0
    z = (w_plus - mu) / sd
    return math.erfc(abs(z) / math.sqrt(2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("pairs", nargs="+", help="A:B (B − A を見る)")
    ap.add_argument("--marker", default="</think>", help="考え終われたとみなす文字列")
    args = ap.parse_args()

    tags = []
    for p in args.pairs:
        a, b = p.split(":")
        for t in (a, b):
            if t not in tags:
                tags.append(t)
    data = {t: load(t, args.task) for t in tags}
    for t in tags:
        if data[t] is None:
            print(f"[warn] not found: repro_runs/{t}/vision_latent_mas_codec_new_{args.task}/preds.jsonl", file=sys.stderr)

    def fin(r: dict) -> bool:
        return args.marker in (r.get("llm_resp") or "")

    def ln(r: dict) -> int:
        return len(r.get("llm_resp") or "")

    print(f"#### {args.task}  (考え終われた = 応答に {args.marker!r} がある)")
    for t in tags:
        d = data[t]
        if d is None:
            continue
        rs = list(d.values())
        acc = 100 * sum(bool(r.get("ok")) for r in rs) / len(rs)
        f = 100 * sum(fin(r) for r in rs) / len(rs)
        print(f"  {t:28s} n={len(rs):4d}  正答率 {acc:5.1f}%  考え終われた {f:5.1f}%  文字数の中央値 {statistics.median(ln(r) for r in rs):7,.0f}")

    print()
    print(f"  {'A → B':52s} {'n':>4s} | {'終わった% A→B':>14s} {'p':>6s} | {'文字数 A→B (中央値)':>20s} {'差の中央値':>9s} {'B長%':>5s} {'p':>7s} | "
          f"{'両方終わった n':>12s} {'差の中央値':>9s} {'p':>7s}")
    for p in args.pairs:
        a, b = p.split(":")
        A, B = data[a], data[b]
        if A is None or B is None:
            continue
        qs = [q for q in A if q in B]
        fa = [fin(A[q]) for q in qs]
        fb = [fin(B[q]) for q in qs]
        only_a = sum(x and not y for x, y in zip(fa, fb))
        only_b = sum(y and not x for x, y in zip(fa, fb))
        p_fin = binom_two_sided(only_a, only_a + only_b)
        la = [ln(A[q]) for q in qs]
        lb = [ln(B[q]) for q in qs]
        diffs = [y - x for x, y in zip(la, lb)]
        longer = 100 * sum(x > 0 for x in diffs) / max(1, sum(x != 0 for x in diffs))
        both = [i for i in range(len(qs)) if fa[i] and fb[i]]
        dboth = [diffs[i] for i in both]
        print(f"  {a + ' → ' + b:52s} {len(qs):4d} | "
              f"{100 * sum(fa) / len(qs):5.1f}→{100 * sum(fb) / len(qs):5.1f} {p_fin:6.3f} | "
              f"{statistics.median(la):8,.0f}→{statistics.median(lb):8,.0f}  {statistics.median(diffs):+9,.0f} {longer:5.1f} {wilcoxon_p(diffs):7.4f} | "
              f"{len(both):12d} {(statistics.median(dboth) if dboth else 0):+9,.0f} {wilcoxon_p(dboth):7.4f}")


if __name__ == "__main__":
    main()
