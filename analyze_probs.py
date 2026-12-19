#!/usr/bin/env python
"""calibrated_rollout.py --log_probs の結果から、rollout の各 step の分布の割れ方を集計する(12/19 作成、GPU なし)。

各 run(--out のディレクトリ)の preds.jsonl の self の行について、step を 2 つに分けて集計する:
  表の中      end_step(logit lens で最初に <|im_end|> が出た step)より前
  終わった後  end_step 以降(end_step がない問題は、すべて「表の中」に数える)
数えるもの:一番高い確率の平均、0.9 未満・0.5 未満の step の割合、エントロピーの平均(nat)。
最後に、一番高い確率が低かった step の例を、直前の 6 トークン(logit lens)と上位 3 トークンつきで出す。

  python analyze_probs.py analysis/calibrated_rollout_probs/*          # 全 run
  python analyze_probs.py analysis/calibrated_rollout_probs/X --examples 30
"""
import argparse
import json
import os
from collections import defaultdict


def load(run):
    path = os.path.join(run, "preds.jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return [r for r in rows if r.get("cond") == "self" and r.get("prob_steps")]


def stats(steps):
    if not steps:
        return "   -"
    pm = [d["pmax"] for d in steps]
    ent = [d["ent"] for d in steps]
    n = len(pm)
    return (f"{n:5d} step  最大確率 {sum(pm) / n:.3f}  0.9 未満 {100 * sum(p < 0.9 for p in pm) / n:5.1f}%  "
            f"0.5 未満 {100 * sum(p < 0.5 for p in pm) / n:5.1f}%  エントロピー {sum(ent) / n:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--examples", type=int, default=15, help="最大確率の低い step の例をいくつ出すか")
    a = ap.parse_args()
    for run in a.runs:
        if not os.path.exists(os.path.join(run, "preds.jsonl")):
            continue
        rows = load(run)
        if not rows:
            print(f"# {run}: --log_probs の記録がない\n")
            continue
        print(f"# {os.path.basename(run.rstrip('/'))}({len(rows)} 問)")
        by_n = defaultdict(lambda: ([], []))
        ex = []
        for r in rows:
            e = r.get("end_step")
            steps = r["prob_steps"]
            for d in steps:
                inside = e is None or d["t"] < e
                by_n[r["n_pairs"]][0 if inside else 1].append(d)
                by_n["全体"][0 if inside else 1].append(d)
                prev = "".join(s["top3"][0][0] for s in steps[max(0, d["t"] - 6):d["t"]])
                ex.append((d["pmax"], r["id"], r["n_pairs"], d["t"], e, prev, d["top3"], inside))
        for n in sorted([k for k in by_n if k != "全体"]) + ["全体"]:
            ins, aft = by_n[n]
            print(f"  n = {n}")
            print(f"    表の中      {stats(ins)}")
            print(f"    終わった後  {stats(aft)}")
        ex.sort(key=lambda x: x[0])
        print(f"  最大確率の低い step(低い順に {a.examples} 個)")
        for pm, iid, n, t, e, prev, top3, inside in ex[: a.examples]:
            tops = "  ".join(f"{tk!r} {p:.2f}" for tk, p in top3)
            print(f"    {iid} n={n} step {t}{'' if e is None else f'/終わり {e}'}({'表の中' if inside else '後'})  "
                  f"直前 {prev!r} → {tops}")
        print()


if __name__ == "__main__":
    main()