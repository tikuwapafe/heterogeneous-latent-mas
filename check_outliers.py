"""マージの 300 文の U に、極端に外れた文があるかを調べ、除いて当てはめ直す (CPU のみ)。
check_fp64_shift.py と同じ場所に置いて実行する:
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 python check_outliers.py
"""
import json
import random

import torch

from check_fp64_shift import (ANCHOR_FILE, ANCHOR_U, CKPT, STATES, TEXTS, apply, fmt, metrics, ridge_fit)

torch.set_grad_enabled(False)
Z_TH = [None, 5.0, 3.0]  # 外れの判定: 中央値からの距離が「距離の中央値」の何倍を超えたら除くか


def main():
    A = torch.load(ANCHOR_U, map_location="cpu")
    S = torch.load(STATES, map_location="cpu")
    C = torch.load(CKPT, map_location="cpu")
    ref = C["align"]["ref_model_name"]
    names = list(A.keys())
    other = [n for n in names if n != ref][0]
    lam = float((C.get("config") or {}).get("vision_codec_ridge", 1e-3))
    texts = [json.loads(l) for l in open(TEXTS)]
    group = [t["group"] for t in texts]
    hi = [i for i, g in enumerate(group) if g == "heldout"]
    anchors = [json.loads(l) for l in open(ANCHOR_FILE)]
    r = random.Random(42); perm = list(range(len(anchors))); r.shuffle(perm)
    order = sorted(perm[:300])                       # check_fp64_shift.py の [C] で判定したマージの順番
    exp_pos = {t["idx"]: i for i, t in enumerate(texts)}

    am = {nm: A[nm].double().mean(1) for nm in names}
    sm = {nm: S["U"][nm].double().mean(1) for nm in names}

    # ---- 外れ具合: 「この実験の 300 文」の中央値からの距離を、その距離の中央値で割ったもの
    z = {}
    print("距離の分布 (この実験の U の中央値からの距離 ÷ 距離の中央値)。左がマージの 300 文、右がこの実験の 300 文")
    for nm in names:
        med = sm[nm].median(0).values
        ds = (sm[nm] - med).norm(dim=1); scale = ds.median()
        da = (am[nm] - med).norm(dim=1)
        z[nm] = da / scale
        q = torch.tensor([0.5, 0.9, 0.99, 1.0], dtype=torch.float64)
        print(f"  {nm.split('/')[-1]:28s}: マージ {[round(v, 1) for v in torch.quantile(z[nm], q).tolist()]} / "
              f"この実験 {[round(v, 1) for v in torch.quantile(ds / scale, q).tolist()]}  (50%, 90%, 99%, 最大)")

    zz = torch.maximum(z[ref], z[other])
    print("\nマージの 300 文で外れの大きい 15 文 (z は 2 モデルの大きい方)")
    print("  順位  z      文字数  相手の文字数  dataset                         この実験での区分と U の差")
    for p in zz.argsort(descending=True)[:15].tolist():
        a = order[p]; part = order[p ^ 1] if (p ^ 1) < 300 else None
        note = ""
        if a in exp_pos:
            i = exp_pos[a]
            rd = ((am[ref][p] - sm[ref][i]).norm() / sm[ref][i].norm()).item()
            note = f"{group[i]} (Qwen の U の相対差 {rd:.2f})"
        print(f"  {p:4d}  {zz[p].item():6.1f} {len(anchors[a]['text']):6d}  {len(anchors[part]['text']) if part is not None else '-':>10}  "
              f"{anchors[a].get('dataset', '?')[:30]:30s}  {note}")

    print("\n外れた文を除いて当てはめ直し、heldout で評価 (比較: refit64 は SmolVLM2→Qwen R² 0.799、Qwen→SmolVLM2 R² 0.351)")
    for th in Z_TH:
        keep = list(range(300)) if th is None else [p for p in range(300) if zz[p] <= th]
        maps = {nm: dict(out=ridge_fit([A[nm][p] for p in keep], [A[ref][p] for p in keep], lam),
                         inn=ridge_fit([A[ref][p] for p in keep], [A[nm][p] for p in keep], lam)) for nm in names}
        label = "除かない" if th is None else f"z > {th} を除く"
        print(f"  {label} ({len(keep)} 文)")
        for src, dst in ((other, ref), (ref, other)):
            Wo, bo = maps[src]["out"]; Wi, bi = maps[dst]["inn"]
            T = apply(apply(sm[src][hi], Wo, bo), Wi, bi)
            sv = torch.linalg.svdvals(maps[other]["out" if src == other else "inn"][0])[0].item()
            print(f"    {src.split('/')[-1]} → {dst.split('/')[-1]}: {fmt(metrics(T, sm[dst][hi]))} | SmolVLM2 の写像の特異値の最大 {sv:.1f}")


if __name__ == "__main__":
    main()
