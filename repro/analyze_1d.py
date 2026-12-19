#!/usr/bin/env python
"""codec の U が文の間でほぼ 1 方向にしか違わない(PR 1.0〜1.4)とき、その 1 方向が何かを調べる(CPU のみ)。

codec_transfer.py の states.pt(U・教師・生徒の状態)と、アンカー文のファイル(dataset の欄)を使う。
U の第 1 主成分(token 平均)の値を、次と比べる:
  - 文の長さ(文字数)
  - 出典(dataset の欄。各出典の平均と、出典で説明できる割合 η²)
  - 教師(学習の目標)の第 1〜5 主成分
  - 生徒(self の注入を受けた状態)の第 1 主成分
使い方(リポジトリの最上位で):
  CUDA_VISIBLE_DEVICES= python repro/analyze_1d.py --states analysis/codec_transfer_padfix/states.pt \
      --anchors data/vision_codec_anchor_text/mixed_cose_ocr_prm800k.jsonl --out analysis/analyze_1d_padfix
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import torch


def pcs(X, k):
    X = X.double()
    Xc = X - X.mean(0, keepdim=True)
    U, S, V = torch.linalg.svd(Xc, full_matrices=False)
    k = min(k, S.numel())
    return (Xc @ V[:k].T), (S[:k] ** 2 / (S ** 2).sum()).tolist()


def corr(a, b):
    a = a.double() - a.double().mean(); b = b.double() - b.double().mean()
    return (a @ b / (a.norm() * b.norm()).clamp_min(1e-12)).item()


def eta2(x, labels):
    x = x.double()
    tot = ((x - x.mean()) ** 2).sum()
    between = 0.0
    for g in set(labels):
        m = torch.tensor([l == g for l in labels])
        between += m.sum() * (x[m].mean() - x.mean()) ** 2
    return (between / tot.clamp_min(1e-30)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--anchors", required=True)
    ap.add_argument("--groups", default="heldout,align,train")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(os.path.join(args.out, "report.txt")):
        sys.exit(f"[error] {args.out}/report.txt が既にある")
    os.makedirs(args.out, exist_ok=True)

    st = torch.load(args.states, map_location="cpu", weights_only=False)
    src = {}
    with open(args.anchors, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                src.setdefault(r["text"], r.get("dataset", "?"))
    rows = st["rows"]
    gs = [g.strip() for g in args.groups.split(",") if g.strip()]
    ii = torch.tensor([i for i, r in enumerate(rows) if r["group"] in gs])
    texts = [rows[i]["text"] for i in ii.tolist()]
    ds = [src.get(t, "?") for t in texts]
    length = torch.tensor([len(t) for t in texts], dtype=torch.float64)
    loglen = length.log()
    n_unk = sum(d == "?" for d in ds)

    rep = [f"# U の 1 方向が何か  states={args.states}", f"文: {', '.join(gs)} の {len(ii)} 文(出典が引けなかった文 {n_unk})"]
    cnt = defaultdict(int)
    for d in ds:
        cnt[d] += 1
    rep.append("出典ごとの文の数: " + "、".join(f"{k} {v}" for k, v in sorted(cnt.items())))
    res = {"n": len(ii), "models": {}}
    for name in st["names"]:
        U = st["U"][name].float()[ii].mean(1)
        u, ur = pcs(U, 3)
        rec = st["recv"].get(name)
        r = {"U_var_ratio": ur, "pc1": {}}
        rep.append(f"\n## {name}")
        rep.append(f"  U の主成分が占める割合: PC1 {ur[0]:.3f}、PC2 {ur[1]:.3f}、PC3 {ur[2]:.3f}")
        p1 = u[:, 0]
        r["pc1"]["len"] = corr(p1, length); r["pc1"]["loglen"] = corr(p1, loglen)
        r["pc1"]["eta2_dataset"] = eta2(p1, ds)
        r["pc1"]["dataset_mean"] = {g: p1[torch.tensor([d == g for d in ds])].mean().item() for g in cnt}
        rep.append(f"  U の PC1 と文の長さ:相関 {r['pc1']['len']:+.3f}(log 長さ {r['pc1']['loglen']:+.3f})")
        rep.append(f"  U の PC1 を出典で説明できる割合 η² = {r['pc1']['eta2_dataset']:.3f}。出典ごとの平均: "
                   + "、".join(f"{k} {v:+.2f}" for k, v in sorted(r['pc1']['dataset_mean'].items())))
        if rec is not None:
            L = rec["teacher_h"].shape[1] - 1
            t, tr = pcs(rec["teacher_h"][ii, L].float(), 5)
            s, _ = pcs(rec["self"]["h"][ii, L].float(), 1)
            r["teacher_var_ratio"] = tr
            r["pc1_vs_teacher_pcs"] = [corr(p1, t[:, k]) for k in range(t.shape[1])]
            r["student_pc1_vs_teacher_pcs"] = [corr(s[:, 0], t[:, k]) for k in range(t.shape[1])]
            r["teacher_pcs_vs_len"] = [corr(t[:, k], loglen) for k in range(t.shape[1])]
            r["teacher_pcs_eta2_dataset"] = [eta2(t[:, k], ds) for k in range(t.shape[1])]
            rep.append(f"  教師(受け手 {name})の主成分が占める割合: " + "、".join(f"PC{k+1} {v:.3f}" for k, v in enumerate(tr)))
            rep.append("  U の PC1 と教師の PC1〜5 の相関: " + "、".join(f"{v:+.2f}" for v in r["pc1_vs_teacher_pcs"]))
            rep.append("  生徒(self)の PC1 と教師の PC1〜5 の相関: " + "、".join(f"{v:+.2f}" for v in r["student_pc1_vs_teacher_pcs"]))
            rep.append("  教師の PC1〜5 と log 長さの相関: " + "、".join(f"{v:+.2f}" for v in r["teacher_pcs_vs_len"]))
            rep.append("  教師の PC1〜5 を出典で説明できる割合 η²: " + "、".join(f"{v:.2f}" for v in r["teacher_pcs_eta2_dataset"]))
        res["models"][name] = r
    rep.append("\n符号は主成分の向きの取り方で決まるので、相関は絶対値で読む")
    with open(os.path.join(args.out, "report.txt"), "w") as f:
        f.write("\n".join(rep) + "\n")
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\n".join(rep))


if __name__ == "__main__":
    main()
