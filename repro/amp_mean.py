#!/usr/bin/env python3
"""VW_AMP_DUMP で保存した注入から、受け手ごとの全問題の平均を作る(apply_amp.py の VW_AMP_MEAN 用)。12/14

  python repro/amp_mean.py --dump amp/inj_qwenonly --out amp/mean_qwenonly.pt

違いの割合(問題ごとの差の二乗和 ÷ 全体の二乗和)と、k 倍したときの割合の見込みも出す。
"""
import argparse
import glob
import os
from collections import defaultdict

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--dump", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ks", default="10,30,100")
a = ap.parse_args()
by = defaultdict(list)
for p in sorted(glob.glob(os.path.join(a.dump, "*.pt"))):
    r = torch.load(p, map_location="cpu")
    by[r["role"]].append(r["inj"].float())
means = {}
for role, xs in sorted(by.items()):
    X = torch.stack(xs)                      # [N, P, H]
    m = X.mean(0)
    f = float(((X - m) ** 2).sum() / (X ** 2).sum())
    flat = X.reshape(len(xs), -1)
    fn = flat / flat.norm(dim=1, keepdim=True)
    C = fn @ fn.T
    off = C[~torch.eye(len(xs), dtype=torch.bool)]
    means[role] = m
    mh = m / m.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    D = X - m
    Dp = (D * mh).sum(-1, keepdim=True) * mh
    fo = float(((D - Dp) ** 2).sum() / (X ** 2).sum())
    fp = float((Dp ** 2).sum() / (X ** 2).sum())
    print(f"{role}: 問題 {len(xs)}、形 {tuple(m.shape)}、問題間の cos 平均 {off.mean():.5f}(最小 {off.min():.5f})、"
          f"違いの割合 {100 * f:.4f}%(平均と同じ向き = 大きさの違い {100 * fp:.4f}%、直交する向きの違い {100 * fo:.4f}%)")
    for k in [float(v) for v in a.ks.split(",")]:
        fk = k * k * fo / (1 - fo + k * k * fo)
        print(f"    直交成分を k = {k:g} 倍 → 直交する違いの割合 約 {100 * fk:.2f}%")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
torch.save(means, a.out)
print(f"保存:{a.out}({list(means)})")
