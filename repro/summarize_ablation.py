#!/usr/bin/env python
"""Summarize the VW ablation (zero / self / shuffle / scale) and compare with earlier runs.

    python repro/summarize_ablation.py                 # 既定の場所を読む
    python repro/summarize_ablation.py --extra name=path/to/preds.jsonl ... --pairs name:qwen_single
    python repro/summarize_ablation.py --tasks gsm8k

読むもの (無いものは飛ばして "missing" と表示):
  repro_runs/abl_*/vision_latent_mas_codec_new_<task>/preds.jsonl   今回の ablation
  repro_runs/abl_*/gate_<task>.jsonl                                 注入の大きさ
  既存の結果 (下の EXISTING)。パスが違う場合は --extra で上書き・追加する。

出力:
  1. 条件ごとの表: 正答率 [Wilson 95%]、壊れた出力の割合、考え終われた割合 (</think> あり)、
     応答長の中央値、注入÷白い画像の中央値、fallback の回数
  2. McNemar 検定 (正確検定、両側)。同じ problem_idx で突き合わせる
  acc|done% は考え終われた (</think> を含む) 問題の中での正答率。
  正答率 ≈ think_done% × acc|done% なので、考える長さへの効果 (前者) と推論の質への効果 (後者) を分けて見られる
"""
import argparse
import glob
import json
import math
import os
import statistics
from collections import Counter

TASKS = ["gsm8k", "mbppplus"]
VW = "vision_latent_mas_codec_new"

# 既存の結果 (レポートの「再現手順と出典」と tmux の履歴から)。違っていたら --extra で直す。
EXISTING = {
    "qwen_single": "repro_runs/baseline/qwen_{task}/preds.jsonl",
    "vw_s42_orig": "repro_runs/bf16/" + VW + "_{task}/preds.jsonl",
    "vw_s7_orig": "repro_runs/bf16_seed7/" + VW + "_{task}/preds.jsonl",
    "vw_untrained": "repro_runs/ablate_untrained/" + VW + "_{task}/preds.jsonl",
}

# 今回の条件 (TAG -> 表示名)
ABL = [
    ("abl_zero", "zero"),
    ("abl_s42_self", "s42_self"),
    ("abl_s42_shuf", "s42_shuf"),
    ("abl_s42_scale0.25", "s42_scale0.25"),
    ("abl_s7_self", "s7_self"),
    ("abl_s7_shuf", "s7_shuf"),
    ("abl_s7_scale0.25", "s7_scale0.25"),
]

# McNemar で比べる組 (左, 右)
PAIRS = [
    ("zero", "qwen_single"),       # 枠組み (白い画像 + VW 用プロンプト) の効果
    ("vw_untrained", "zero"),      # 意味のない小さな注入の効果
    ("s42_self", "zero"),          # 学習済み注入 (seed 42) の効果
    ("s42_self", "s42_shuf"),      # 問題固有の情報が効いているか (seed 42)
    ("s42_shuf", "zero"),          # 中身の合わない大きな注入の効果
    ("s42_self", "vw_s42_orig"),   # dump/読み込みが元の実行を再現しているか (一致するはず)
    ("s42_scale0.25", "s42_self"), # 注入を縮めると変わるか (seed 42)
    ("s42_scale0.25", "zero"),     # 縮めた注入は注入なしと同じか
    ("s7_self", "s7_shuf"),        # 問題固有の情報が効いているか (seed 7)
    ("s7_shuf", "zero"),
    ("s7_scale0.25", "s7_self"),   # 注入を縮めると壊れ方が減るか
    ("s7_scale0.25", "zero"),
    ("s7_self", "vw_s7_orig"),
    ("s7_scale0.25", "s42_scale0.25"),  # 縮めると 2 つの codec の差は消えるか
    ("s42_scale0.25", "s42_shufscale0.25"),  # 縮めた注入で、問題固有の情報が効いているか
    ("s42_shufscale0.25", "zero"),
    ("s7_scale0.25", "s7_shufscale0.25"),
    ("s7_shufscale0.25", "zero"),
]


def load_preds(path):
    """problem_idx -> row (同じ idx が複数あれば最後のものを使う。run.py の再開と同じ扱い)"""
    rows = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            idx = r.get("problem_idx")
            if isinstance(idx, int):
                rows[idx] = r
    return rows


def is_degenerate(text):
    """レポートの count_degenerate.py と同じ定義: 空でない行が 20 行以上、その半分以上が同じ 1 行。"""
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    if len(lines) < 20:
        return False
    return Counter(lines).most_common(1)[0][1] * 2 >= len(lines)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def mcnemar_exact(b, c):
    """両側の正確検定 (二項検定、p=0.5)。b, c = 片方だけ正解の数。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def gate_summary(tag, task):
    path = f"repro_runs/{tag}/gate_{task}.jsonl"
    if not os.path.exists(path):
        return None, 0
    vals, fallbacks = [], 0
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("event") == "judger_fallback":
                fallbacks += 1
            elif r.get("role") == "judger" and "inj_over_base" in r:
                vals.append(float(r["inj_over_base"]))
    return (statistics.median(vals) if vals else None), fallbacks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="*", default=[], help="name=path ({task} を含めるとタスクごとに置換)")
    ap.add_argument("--n", type=int, default=200, help="期待する問題数 (足りなければ警告)")
    ap.add_argument("--pairs", nargs="*", default=[], help="追加で McNemar を行う組 (左:右。名前は表の condition 列)")
    ap.add_argument("--tasks", default=",".join(TASKS), help="集計するタスク (カンマ区切り)")
    args = ap.parse_args()

    sources = {name: (p, None) for name, p in EXISTING.items()}
    for tag, name in ABL:
        sources[name] = (f"repro_runs/{tag}/{VW}_{{task}}/preds.jsonl", tag)
    # 上の一覧にない abl_* (scale の別の倍率など) も自動で拾う
    known = {t for t, _ in ABL}
    for d in sorted(glob.glob("repro_runs/abl_*")):
        tag = os.path.basename(d)
        if tag not in known and not tag.endswith("_dump"):
            sources[tag[len("abl_"):]] = (f"repro_runs/{tag}/{VW}_{{task}}/preds.jsonl", tag)
    for kv in args.extra:
        name, p = kv.split("=", 1)
        sources[name] = (p, None)

    pairs = PAIRS + [tuple(x.split(":", 1)) for x in args.pairs]
    for task in args.tasks.split(","):
        print(f"\n######## {task} ########")
        data = {}
        print(f"{'condition':<14} {'n':>4} {'acc%':>6} {'95% CI':>14} {'degen%':>7} {'think_done%':>11} "
              f"{'acc|done%':>9} {'len_med':>8} {'inj/base':>8} {'fallback':>8}")
        for name, (pat, tag) in sources.items():
            path = pat.format(task=task)
            if not os.path.exists(path):
                print(f"{name:<14} missing: {path}")
                continue
            rows = load_preds(path)
            data[name] = rows
            n = len(rows)
            k = sum(bool(r.get("ok")) for r in rows.values())
            lo, hi = wilson(k, n)
            resp = [r.get("llm_resp") or "" for r in rows.values()]
            degen = 100 * sum(map(is_degenerate, resp)) / max(n, 1)
            done_rows = [r for r in rows.values() if "</think>" in (r.get("llm_resp") or "")]
            done = 100 * len(done_rows) / max(n, 1)
            acc_done = 100 * sum(bool(r.get("ok")) for r in done_rows) / max(len(done_rows), 1)
            lmed = statistics.median(len(t) for t in resp) if resp else 0
            inj, fb = gate_summary(tag, task) if tag else (None, 0)
            inj_s = f"{inj:.2f}" if inj is not None else "-"
            warn = "  <- 問題数が足りません" if n != args.n else ""
            print(f"{name:<14} {n:>4} {100*k/max(n,1):>6.1f} {f'[{lo:.1f}, {hi:.1f}]':>14} {degen:>7.1f} "
                  f"{done:>11.1f} {acc_done:>9.1f} {lmed:>8.0f} {inj_s:>8} {fb if tag else '-':>8}{warn}")

        print(f"\nMcNemar (exact, two-sided). b = 左だけ正解, c = 右だけ正解")
        for a, b in pairs:
            if a not in data or b not in data:
                continue
            common = sorted(set(data[a]) & set(data[b]))
            ra = [bool(data[a][i].get("ok")) for i in common]
            rb = [bool(data[b][i].get("ok")) for i in common]
            only_a = sum(x and not y for x, y in zip(ra, rb))
            only_b = sum(y and not x for x, y in zip(ra, rb))
            p = mcnemar_exact(only_a, only_b)
            print(f"  {a:<13} vs {b:<13} n={len(common):>3}  {100*sum(ra)/len(common):5.1f}% vs "
                  f"{100*sum(rb)/len(common):5.1f}%  b={only_a:>3} c={only_b:>3}  p={p:.3g}")


if __name__ == "__main__":
    main()