"""fp64 でやり直したマージの写像が、heldout で全体にずれる原因を調べる (CPU のみ)。

使い方 (リポジトリの直下で):
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 python check_fp64_shift.py

調べること
  [A] anchor_U.pt から float64 で写像を当てはめ直し、チェックポイントの写像と一致するか (手順の再現)
  [B] heldout での評価を 3 種類の写像で比べ、誤差のうち「全体のずれ (切片)」が占める割合を見る
  [C] マージの U とこの実験の U を、同じ文 (align の 75 文) で直接比べる
  [D] マージの 300 文で、4,000 文字を超える文とその相手を除いて当てはめ直すと、ずれが消えるか
"""
import json
import random

import torch

ANCHOR_U = "checkpoints/bf16_fp64/anchor_U.pt"
STATES = "analysis/codec_transfer/states.pt"
TEXTS = "analysis/codec_transfer/texts.jsonl"
CKPT = "checkpoints/bf16_fp64/codec_smolvlm2_qwen3vl2b_merged.pt"
ANCHOR_FILE = "data/vision_codec_anchor_text/mixed_cose_ocr_prm800k.jsonl"
MAX_CHARS = 4000
BS = 2  # マージの --vision_codec_align_batch_size
torch.set_grad_enabled(False)


def ridge_fit(X_list, Y_list, lam):
    """マージと同じ式 W = (X0'X0 + lam I)^-1 X0'Y0、b = mean(Y) - mean(X) W を、トークン単位・float64 で。
    X_list, Y_list は [T, D] のテンソルの列 (文ごと)。メモリ節約のため和を積み上げる。"""
    D = X_list[0].shape[-1]
    n = 0
    sx = torch.zeros(D, dtype=torch.float64); sy = torch.zeros(D, dtype=torch.float64)
    xx = torch.zeros(D, D, dtype=torch.float64); xy = torch.zeros(D, D, dtype=torch.float64)
    for X, Y in zip(X_list, Y_list):
        X = X.double(); Y = Y.double()
        n += X.shape[0]; sx += X.sum(0); sy += Y.sum(0)
        xx += X.T @ X; xy += X.T @ Y
    mx, my = sx / n, sy / n
    G = xx - n * torch.outer(mx, mx) + lam * torch.eye(D, dtype=torch.float64)
    R = xy - n * torch.outer(mx, my)
    W = torch.linalg.solve(G, R)
    b = my - mx @ W
    return W, b


def apply(X, W, b):
    return X.double() @ W + b


def metrics(T, Y):
    """T, Y: [n, D] (文ごとのトークン平均)。R²、誤差のうち全体のずれの割合、ずれを除いた R²、同じ文の一致 top1。"""
    T = T.double(); Y = Y.double()
    err = T - Y
    sst = ((Y - Y.mean(0)) ** 2).sum()
    sse = (err ** 2).sum()
    shift = err.mean(0)
    share = (len(T) * (shift ** 2).sum() / sse).item()
    r2 = (1 - sse / sst).item()
    r2_c = (1 - ((err - shift) ** 2).sum() / sst).item()
    d = torch.cdist(T, Y)
    top1 = (d.argmin(1) == torch.arange(len(T))).float().mean().item()
    return dict(R2=r2, shift_share=share, R2_shift_removed=r2_c, top1=top1,
                shift_norm=shift.norm().item(), target_spread=(Y - Y.mean(0)).norm(dim=1).mean().item())


def fmt(m):
    return (f"R² {m['R2']:8.3f} | ずれの割合 {m['shift_share']:.3f} | ずれを除いた R² {m['R2_shift_removed']:.3f} | "
            f"top1 {m['top1']:.3f} | ずれの大きさ {m['shift_norm']:.2f} (Target の広がり {m['target_spread']:.2f})")


def main():
    A = torch.load(ANCHOR_U, map_location="cpu")
    S = torch.load(STATES, map_location="cpu")
    C = torch.load(CKPT, map_location="cpu")
    ref = C["align"]["ref_model_name"]
    names = list(A.keys())
    other = [n for n in names if n != ref][0]
    lam = float((C.get("config") or {}).get("vision_codec_ridge", 1e-3))
    print(f"基準 {ref} / 相手 {other} / λ = {lam}")

    texts = [json.loads(l) for l in open(TEXTS)]
    assert len(texts) == S["U"][ref].shape[0], "texts.jsonl と states.pt の文の数が違う"
    rows = S.get("rows")
    if rows and isinstance(rows[0], dict) and "idx" in rows[0]:
        assert [r["idx"] for r in rows] == [t["idx"] for t in texts], "rows と texts.jsonl の順番が違う"
    group = [t["group"] for t in texts]
    hi = [i for i, g in enumerate(group) if g == "heldout"]
    fit_i = [i for i, g in enumerate(group) if g in ("align", "train")]
    al = [i for i, g in enumerate(group) if g == "align"]
    print(f"この実験の文: heldout {len(hi)}、align {len(al)}、train {len(fit_i) - len(al)}")

    # ---------------- [A] 手順の再現
    print("\n[A] anchor_U.pt から float64 で当てはめ直した写像 vs チェックポイントの写像")
    maps = {}
    for nm in names:
        Xs = [A[nm][i] for i in range(A[nm].shape[0])]
        Ys = [A[ref][i] for i in range(A[ref].shape[0])]
        Wo, bo = ridge_fit(Xs, Ys, lam)
        Wi, bi = ridge_fit(Ys, Xs, lam)
        maps[nm] = dict(out=(Wo, bo), inn=(Wi, bi))
        for key, (W, b) in (("out", (Wo, bo)), ("in", (Wi, bi))):
            cW = C["align"][key][nm]["W"].double(); cb = C["align"][key][nm]["b"].double().reshape(-1)
            if cW.shape != W.shape or (W - cW).norm() > (W - cW.T).norm():
                cW = cW.T
            print(f"  {nm.split('/')[-1]:28s} {key:3s}: |ΔW|/|W| = {((W - cW).norm() / cW.norm()).item():.2e}, "
                  f"|Δb|/|b| = {((b - cb).norm() / (cb.norm() + 1e-12)).item():.2e}, 特異値の最大 {torch.linalg.svdvals(cW)[0].item():.3f}")

    # ---------------- [B] heldout での評価
    mean = {nm: S["U"][nm].double().mean(1) for nm in names}           # この実験の U (トークン平均)
    def ck(nm, key):
        cW = C["align"][key][nm]["W"].double(); cb = C["align"][key][nm]["b"].double().reshape(-1)
        return cW, cb
    refit64 = {}
    for nm in names:
        Xs = [S["U"][nm][i] for i in fit_i]; Ys = [S["U"][ref][i] for i in fit_i]
        refit64[nm] = dict(out=ridge_fit(Xs, Ys, lam), inn=ridge_fit(Ys, Xs, lam))
    print("\n[B] heldout (トークン平均) での評価。ずれの割合 = 誤差の二乗和のうち、全体の平行移動で説明できる割合")
    for src, dst in ((other, ref), (ref, other)):
        print(f"  {src.split('/')[-1]} → {dst.split('/')[-1]}")
        for label, get in (("チェックポイント (fp64 マージ)", lambda nm, k: ck(nm, k)),
                           ("anchor_U から当てはめ直し", lambda nm, k: maps[nm]["out" if k == "out" else "inn"]),
                           ("refit64 (この実験の 150 文)", lambda nm, k: refit64[nm]["out" if k == "out" else "inn"])):
            Wo, bo = get(src, "out"); Wi, bi = get(dst, "in")
            T = apply(apply(mean[src][hi], Wo, bo), Wi, bi)
            print(f"    {label:24s} {fmt(metrics(T, mean[dst][hi]))}")

    # ---------------- [C] 同じ文の U を直接比べる
    print("\n[C] マージの U とこの実験の U を、同じ文で比べる")
    lines = [json.loads(l)["text"] for l in open(ANCHOR_FILE)]
    N = len(lines)
    al_idx = [texts[i]["idx"] for i in al]
    cands = {}
    r = random.Random(42); perm = list(range(N)); r.shuffle(perm); cands["shuffle 先頭 300"] = perm[:300]
    cands["shuffle 先頭 300 (並べ替え)"] = sorted(perm[:300])
    cands["sample 300"] = random.Random(42).sample(range(N), 300)
    cands["sample 300 (並べ替え)"] = sorted(cands["sample 300"])
    best = None
    am = {nm: A[nm].double().mean(1) for nm in names}
    for k, order in cands.items():
        pos = {a: p for p, a in enumerate(order)}
        if not all(a in pos for a in al_idx):
            print(f"  候補 {k:24s}: align の文が含まれない → 違う")
            continue
        P = [pos[a] for a in al_idx]
        rel = ((am[ref][P] - mean[ref][al]).norm(dim=1) / mean[ref][al].norm(dim=1)).median().item()
        cos = torch.nn.functional.cosine_similarity(am[ref][P] - am[ref].mean(0), mean[ref][al] - mean[ref].mean(0)).median().item()
        print(f"  候補 {k:24s}: 基準モデルの U の相対差 (中央値) {rel:.3f}、平均を引いた cos (中央値) {cos:.3f}")
        if best is None or rel < best[1]:
            best = (k, rel, order, P)
    if best is None:
        print("  マージの文の順番を再現できなかった。repro/anchor_usage.py の merge_script の選び方を確認してください")
        return
    k, _, order, P = best
    print(f"  → マージの順番は「{k}」と判断")
    for nm in names:
        d = (am[nm][P] - mean[nm][al]).norm(dim=1) / mean[nm][al].norm(dim=1)
        dt = []
        for p, i in zip(P, al):
            a = A[nm][p].double(); s = S["U"][nm][i].double()
            dt.append(((a - s).norm() / s.norm()).item())
        print(f"  {nm.split('/')[-1]:28s}: トークン平均の相対差 中央値 {d.median().item():.3f} (最大 {d.max().item():.3f})、"
              f"トークン単位の相対差 中央値 {torch.tensor(dt).median().item():.3f}")
    gap = {nm: (am[nm].mean(0) - mean[nm].mean(0)).norm().item() for nm in names}
    spread = {nm: (mean[nm] - mean[nm].mean(0)).norm(dim=1).mean().item() for nm in names}
    for nm in names:
        print(f"  {nm.split('/')[-1]:28s}: 300 文の平均どうしの差 {gap[nm]:.2f} (文ごとの広がり {spread[nm]:.2f})")

    # padding の影響: 同じバッチの相手との長さの差
    lens = [len(lines[a]) for a in order]
    pair_long = []
    for p in range(0, 300, BS):
        grp = list(range(p, min(p + BS, 300)))
        bad = any(lens[q] > MAX_CHARS for q in grp)
        pair_long += [bad] * len(grp)
    print(f"  マージの 300 文のうち {MAX_CHARS} 文字超: {sum(l > MAX_CHARS for l in lens)} 文、その文を含むバッチの文: {sum(pair_long)} 文")
    if al:
        dd = [((am[ref][p] - mean[ref][i]).norm() / mean[ref][i].norm()).item() for p, i in zip(P, al)]
        diffs = [abs(lens[p] - lens[p ^ 1]) if (p ^ 1) < 300 else 0 for p in P]
        rk = lambda v: torch.tensor(v).argsort().argsort().double()
        rho = torch.corrcoef(torch.stack([rk(dd), rk(diffs)]))[0, 1].item()
        print(f"  align の文で「マージで組んだ相手との長さの差」と「U の差」の順位相関: {rho:.3f} (padding の影響なら正)")

    # ---------------- [D] 長い文とその相手を除いて当てはめ直す
    keep = [p for p in range(300) if not pair_long[p]]
    print(f"\n[D] 長い文を含むバッチを除いた {len(keep)} 文で当てはめ直し、heldout で評価")
    sub = {}
    for nm in names:
        Xs = [A[nm][p] for p in keep]; Ys = [A[ref][p] for p in keep]
        sub[nm] = dict(out=ridge_fit(Xs, Ys, lam), inn=ridge_fit(Ys, Xs, lam))
    for src, dst in ((other, ref), (ref, other)):
        Wo, bo = sub[src]["out"]; Wi, bi = sub[dst]["inn"]
        T = apply(apply(mean[src][hi], Wo, bo), Wi, bi)
        print(f"  {src.split('/')[-1]} → {dst.split('/')[-1]}: {fmt(metrics(T, mean[dst][hi]))}")


if __name__ == "__main__":
    main()
