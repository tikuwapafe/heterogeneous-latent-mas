#!/usr/bin/env python3
"""再現結果を集計し、論文の数値 (SmolVLM2 + Qwen3-VL-2B 構成) と並べて表示する。

usage: python repro/compare.py repro_runs/default [--csv out.csv]

- 精度   = preds.jsonl の ok の平均
- 時間   = time_sec (バッチ実行時間 / バッチ内件数, 論文 B.3 と同じ定義) の平均
- 速度比 = TextMAS 時間 / VW 時間
GPU が A6000 でなければ秒数そのものは比較できないので、速度比で比べること。
"""
import argparse
import json
import math
from pathlib import Path

# 論文 Table 1 (P/R: SmolVLM2-2.2B, C/J: Qwen3-VL-2B) と Table 2 (弱教師 codec)
PAPER = {
    #               Text acc, Text s, VW acc, VW s,  弱教師VW acc, 弱教師VW s
    "gsm8k":         (64.3, 63.8, 74.8, 33.5, 77.0, 25.6),
    "arc_easy":      (88.6, 51.1, 92.3, 28.2, 91.8, 23.6),
    "arc_challenge": (78.2, 68.5, 81.7, 38.2, 81.3, 30.4),
    "gpqa":          (32.3, 483.3, 37.9, 225.5, 33.3, 172.5),
    "medqa":         (44.7, 125.0, 47.0, 93.4, 49.0, 75.8),
    "mbppplus":      (37.8, 125.6, 47.9, 79.9, 49.2, 69.4),
    "humanevalplus": (31.1, 126.1, 40.9, 100.3, 42.7, 80.6),
    "aime2024":      (13.3, 2806.9, 23.3, 513.3, 36.7, 389.8),
    "aime2025":      (16.7, 1996.1, 23.3, 505.7, 23.3, 415.8),
}
METHOD_KEYS = {"text_mas": "text", "vision_latent_mas_codec_new": "vw"}


def load_rows(path: Path):
    rows = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[r.get("problem_idx")] = r  # 再開時の重複は後勝ち
    return list(rows.values())


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_root")
    ap.add_argument("--csv", default="")
    args = ap.parse_args()
    root = Path(args.run_root)

    res = {}  # task -> key -> dict
    for d in sorted(root.glob("*_*")):
        p = d / "preds.jsonl"
        if not p.is_file():
            continue
        for m, key in METHOD_KEYS.items():
            if d.name.startswith(m + "_"):
                task = d.name[len(m) + 1:]
                rows = load_rows(p)
                n = len(rows)
                k = sum(1 for r in rows if r.get("ok"))
                ts = [float(r["time_sec"]) for r in rows if r.get("time_sec") is not None]
                unparsable = sum(1 for r in rows if r.get("prediction") in (None, ""))
                res.setdefault(task, {})[key] = {
                    "n": n, "acc": 100 * k / n if n else float("nan"),
                    "ci": wilson(k, n), "time": sum(ts) / len(ts) if ts else float("nan"),
                    "unparsable": unparsable,
                }

    if not res:
        print(f"no preds.jsonl found under {root}")
        return

    hdr = (f"{'task':<14} {'n':>5} | {'Text acc':>9} {'(paper)':>8} | {'VW acc':>9} {'(paper)':>8} | "
           f"{'ΔAcc':>7} {'(paper)':>8} | {'speedup':>7} {'(paper)':>8}")
    print(hdr)
    print("-" * len(hdr))
    csv_lines = ["task,n,text_acc,text_acc_paper,vw_acc,vw_acc_paper,delta,delta_paper,"
                 "text_time,vw_time,speedup,speedup_paper,text_ci_lo,text_ci_hi,vw_ci_lo,vw_ci_hi"]
    for task in sorted(res):
        t = res[task].get("text"); v = res[task].get("vw")
        pp = PAPER.get(task)
        n = max((x["n"] for x in (t, v) if x), default=0)
        f = lambda x, k: f"{x[k]:.1f}" if x else "-"
        delta = (v["acc"] - t["acc"]) if (t and v) else float("nan")
        spd = (t["time"] / v["time"]) if (t and v and v["time"] > 0) else float("nan")
        p_delta = pp[2] - pp[0] if pp else float("nan")
        p_spd = pp[1] / pp[3] if pp else float("nan")
        print(f"{task:<14} {n:>5} | {f(t,'acc'):>9} {pp[0] if pp else '-':>8} | {f(v,'acc'):>9} "
              f"{pp[2] if pp else '-':>8} | {delta:>+7.1f} {p_delta:>+8.1f} | {spd:>6.2f}x {p_spd:>7.2f}x")
        csv_lines.append(",".join(str(round(x, 3)) if isinstance(x, float) else str(x) for x in [
            task, n, t["acc"] if t else "", pp[0] if pp else "", v["acc"] if v else "", pp[2] if pp else "",
            delta, p_delta, t["time"] if t else "", v["time"] if v else "", spd, p_spd,
            t["ci"][0] if t else "", t["ci"][1] if t else "", v["ci"][0] if v else "", v["ci"][1] if v else ""]))

    print()
    print("詳細 (95% Wilson 区間 / 平均 s/query / 回答抽出失敗数):")
    for task in sorted(res):
        for key, label in (("text", "TextMAS"), ("vw", "VW")):
            x = res[task].get(key)
            if x:
                print(f"  {task:<14} {label:<7} acc={x['acc']:.1f}% [{x['ci'][0]:.1f}, {x['ci'][1]:.1f}]  "
                      f"time={x['time']:.1f}s  unparsable={x['unparsable']}/{x['n']}")
    print("\n注: 論文の数値は全問・A6000。サンプル数が少ないと区間が広いので、論文値が区間内に入るかで判断してください。")

    if args.csv:
        Path(args.csv).write_text("\n".join(csv_lines) + "\n")
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
