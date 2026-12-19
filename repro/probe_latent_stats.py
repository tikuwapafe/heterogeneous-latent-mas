#!/usr/bin/env python
"""VW の probe(dump)に保存された rollout の状態と注入が、問題の間でどれだけ変わるかを測る(CPU のみ)。

inject_const.py(アンカー文の形「Message: {文} Acknowledge.」)と同じ指標で、VW の実際の入力
(役割のプロンプト付きの rollout)を測り、問題の違いがどの段階で消えるかを切り分ける。

  CUDA_VISIBLE_DEVICES= python repro/probe_latent_stats.py probe/gsmL16q_s42_dump/gsm8k probe/gsmL16_s42_dump/gsm8k

測るもの(問題ごとのベクトル [N, H] で計算。inject_const.py と同じ定義):
  cos 平均 / 最小 = 問題の組のコサイン類似度。1 に近いほど一定
  変わる%        = Σ‖x_i − 平均‖² / Σ‖x_i‖²
  PR             = 問題の間のばらつきの有効次元数
対象:
  senders.<役割>.latents    encoder の入力(rollout の状態。ノルムを埋め込みにそろえたもの)
                             全 step 平均・最初の step・最後の step
  senders.<役割>.hidden_raw ノルムをそろえる前の状態(全 step 平均・最初の step)
  injections.<役割>.delta    受け手が受け取った注入(トークン平均)
"""
import glob
import os
import sys

import torch


def const_stats(X):
    X = X.double()
    n = X.shape[0]
    Xn = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    C = Xn @ Xn.T
    off = C[~torch.eye(n, dtype=torch.bool)]
    Xc = X - X.mean(0, keepdim=True)
    var_frac = (Xc.pow(2).sum() / X.pow(2).sum().clamp_min(1e-30)).item()
    ev = torch.linalg.eigvalsh(Xc @ Xc.T).clamp_min(0)
    pr = (ev.sum() ** 2 / (ev ** 2).sum()).item() if ev.sum() > 0 else float("nan")
    return {"n": n, "cos_mean": off.mean().item(), "cos_min": off.min().item(), "var_frac": var_frac, "pr": pr,
            "norm": X.norm(dim=1).mean().item()}


def row(label, s):
    return (f"  {label:<44} {s['n']:>4} {s['cos_mean']:>9.5f} {s['cos_min']:>9.5f} {100 * s['var_frac']:>9.3f} "
            f"{s['pr']:>6.1f} {s['norm']:>9.3g}")


HEADER = f"  {'対象':<44} {'問題数':>4} {'cos平均':>9} {'cos最小':>9} {'変わる%':>9} {'PR':>6} {'ノルム':>9}"


def main(d):
    files = sorted(glob.glob(os.path.join(d, "*.pt")))
    lat, raw, inj, model = {}, {}, {}, {}
    n_bad = 0
    for f in files:
        try:
            p = torch.load(f, map_location="cpu", weights_only=False)
        except Exception:
            n_bad += 1
            continue
        if not isinstance(p, dict) or "senders" not in p:
            n_bad += 1
            continue
        for r, s in (p.get("senders") or {}).items():
            if not isinstance(s, dict) or s.get("latents") is None:
                continue
            lat.setdefault(r, []).append(s["latents"].float())
            if s.get("hidden_raw") is not None:
                raw.setdefault(r, []).append(s["hidden_raw"].float())
            model[r] = str(s.get("model", "?")).split("/")[-1]
        for r, s in (p.get("injections") or {}).items():
            if isinstance(s, dict) and s.get("delta") is not None:
                inj.setdefault(r, []).append(s["delta"].float().mean(0))
    print(f"# {d}  ファイル {len(files)}(読めなかった・形が違う {n_bad})")
    print(HEADER)
    for r in lat:
        L = torch.stack(lat[r])                      # [N, steps, H]
        tag = f"{r}({model.get(r, '?')}、{L.shape[1]} step)"
        print(row(f"{tag} latents 全 step 平均", const_stats(L.mean(1))))
        print(row(f"{r} latents 最初の step", const_stats(L[:, 0])))
        print(row(f"{r} latents 最後の step", const_stats(L[:, -1])))
        if r in raw:
            R = torch.stack(raw[r])
            print(row(f"{r} hidden_raw 全 step 平均", const_stats(R.mean(1))))
            print(row(f"{r} hidden_raw 最初の step", const_stats(R[:, 0])))
    for r in inj:
        print(row(f"注入 → {r}(トークン平均)", const_stats(torch.stack(inj[r]))))
    print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for d in sys.argv[1:]:
        main(d)
