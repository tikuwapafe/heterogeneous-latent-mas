#!/usr/bin/env python
"""同じモデル・同じ問題で回した rollout_collapse.py の 2 つの run を比べる(CPU だけ)

rollout の問題の間の違いが「問題の中身」か「小さな差が rollout で増幅されただけ」かを見る。
例:bf16 と fp32 で回し、同じ問題どうしの状態がどれだけ一致するかを、問題の間の違いと比べる。

  run の間のずれ% = 100 * Σ_i ||a_i - b_i||² / Σ_i ||a_i - ā||²
    (同じ問題どうしのずれを、問題の間のばらつきで割ったもの)
    0 に近い → 計算の精度を変えても同じ軌道。問題の間の違いは入力(問題)で決まっている
    100 前後以上 → 精度の差だけで問題の間の違いと同じくらい離れる。違いは増幅(カオス的)
  同じ問題の cos = 同じ問題どうしの cos の平均

使い方:
  python compare_rollout_runs.py analysis/rollout_collapse/Qwen3-VL-4B-Thinking \
      analysis/rollout_collapse_fp32/Qwen3-VL-4B-Thinking
"""
import sys

import torch


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    A = torch.load(sys.argv[1] + "/states.pt")
    B = torch.load(sys.argv[2] + "/states.pt")
    keys = [k for k in A if k in B]
    print(f"{'key':26s} {'n':>4s} {'run間ずれ%':>10s} {'同じ問題cos':>11s} {'問題間cos':>9s}")
    for k in keys:
        a = A[k].double()
        b = B[k].double()
        n = min(a.shape[0], b.shape[0])
        a, b = a[:n], b[:n]
        between = ((a - a.mean(0)) ** 2).sum()
        drift = ((a - b) ** 2).sum()
        ratio = (100 * drift / between).item() if between > 0 else float("nan")
        same = torch.nn.functional.cosine_similarity(a, b, dim=1).mean().item()
        an = a / a.norm(dim=1, keepdim=True).clamp_min(1e-12)
        C = an @ an.T
        off = C[~torch.eye(n, dtype=torch.bool)].mean().item()
        print(f"{k[:26]:26s} {n:4d} {ratio:10.2f} {same:11.5f} {off:9.5f}")


if __name__ == "__main__":
    main()
