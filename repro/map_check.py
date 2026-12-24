#!/usr/bin/env python3
"""写像(codec の共通空間の out → in)が、問題ごとの違いのある材料でも正しく働くか(12/24 作成)

これまでの評価(codec_transfer.py)は rollout から作った U で行い、U の有効次元が約 1 しかなかった。ここでは rollout の
代わりに、GSM8K の問題文の全トークンのベクトルを各モデル自身の encoder に入れて U を作り、写像の前と後を相手の U と比べる。
  emb   問題文の入力の埋め込み
  last  問題文だけを読ませたときの、各トークンの最終層の状態(VW と同じく大きさだけ埋め込みの平均にそろえる)
写像は 2 通り:
  ckpt   いまの VW の写像(アンカー文の rollout の U で当てはめたもの)
  refit  同じ材料の train の問題の U で当てはめ直したもの(同じ ridge)。材料に合わせれば写せるかを見る
指標は test の問題。U は [1026 本, 512 次元]。
  違い%・PR  問題ごとの違いの大きさと方向の数(本数の平均)
  R²        全体の決定係数。どの問題にも共通の形が合うだけで高くなる
  R²問題    共通の形を除いた決定係数。問題ごとの違いをどれだけ写せたか(0 以下 = 写せていない)
  top1      写した U に一番近い相手の U が、同じ問題のものである割合(偶然 = 1 / 問題数)
  python repro/map_check.py --ckpt checkpoints/bf16_padfix/codec_smolvlm2_qwen3vl2b_merged.pt
出力:<out>/report.txt、pca_<材料>_<写像>.png、points.json(図の座標)
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "repro"))

import torch  # noqa: E402

import codec_transfer as ct  # noqa: E402


def questions(path, n):
    rows = [json.loads(l) for l in open(path if os.path.isabs(path) else os.path.join(ROOT, path)) if l.strip()][:n]
    return [r.get("question_full") or (r["premise"] + " " + r["question"]) for r in rows]


@torch.no_grad()
def collect(name, ck, texts, kinds, dev):
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    import rollout_collapse as rc
    from methods.vision_latent_mas_codec_new import LatentToUniversalEncoder

    tok = AutoTokenizer.from_pretrained(name)
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    try:
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=dt)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(name, torch_dtype=dt)
    model.to(dev).eval()
    lm, _ = rc.get_lm(model)
    W = model.get_input_embeddings().weight
    norm = W.float().norm(dim=-1).mean()
    c = ck["config"]
    enc = LatentToUniversalEncoder(h_in=W.shape[1], d_univ=c["codec_dim"], k_univ=c["codec_tokens"], n_heads=c["codec_heads"],
                                   n_layers=c["codec_layers"], dropout=c["codec_dropout"])
    enc.load_state_dict(ck["encoders"][name], strict=True)
    enc.float().to(dev).eval()
    U, X = {k: [] for k in kinds}, {k: [] for k in kinds}
    for i, t in enumerate(texts):
        ids = torch.tensor([tok(t, add_special_tokens=False)["input_ids"]], device=dev)
        for k in kinds:
            if k == "emb":
                x = W[ids[0]].float()
            else:
                h = lm(input_ids=ids, use_cache=False).last_hidden_state[0].float()
                x = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6) * norm
            U[k].append(enc(x[None])[0].cpu())
            X[k].append(x.mean(0).cpu())
        if (i + 1) % 100 == 0:
            print(f"[map] {ct.short(name)} {i + 1}/{len(texts)}", flush=True)
    del model, enc
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {k: torch.stack(v) for k, v in U.items()}, {k: torch.stack(v) for k, v in X.items()}


def var(X):
    X = X.double()
    return f"{100 * ((X - X.mean(0)) ** 2).sum().item() / (X ** 2).sum().item():8.3f} /{ct.pr(X):5.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="checkpoints/bf16_padfix/codec_smolvlm2_qwen3vl2b_merged.pt")
    ap.add_argument("--src", default="HuggingFaceTB/SmolVLM2-2.2B-Instruct")
    ap.add_argument("--tgt", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--train", default="data/gsm8k_split/train.jsonl")
    ap.add_argument("--test", default="data/gsm8k_split/test.jsonl")
    ap.add_argument("--n_train", type=int, default=300)
    ap.add_argument("--n_test", type=int, default=198)
    ap.add_argument("--kinds", default="emb,last")
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--out", default="analysis/map_check")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    ck = torch.load(a.ckpt if os.path.isabs(a.ckpt) else os.path.join(ROOT, a.ckpt), map_location="cpu", weights_only=False)
    al = ck["align"]
    kinds = a.kinds.split(",")
    tr, te = questions(a.train, a.n_train), questions(a.test, a.n_test)
    if set(tr) & set(te):
        sys.exit("train と test に同じ問題がある")
    n = len(tr)
    US, XS = collect(a.src, ck, tr + te, kinds, dev)
    UT, XT = collect(a.tgt, ck, tr + te, kinds, dev)

    rep = [f"# 写像の確認 {ct.short(a.src)} → {ct.short(a.tgt)}  codec = {a.ckpt}", f"当てはめ直し train {n} 問、評価 test {len(te)} 問",
           "", "[1] 問題ごとの違い(違い% / PR)", f"{'材料':6s} {'モデル':28s} {'encoder の入力':>17s} {'U':>17s}"]
    for k in kinds:
        for nm, X, U in ((a.src, XS, US), (a.tgt, XT, UT)):
            rep.append(f"{k:6s} {ct.short(nm):28s} {var(X[k][n:]):>17s} {var(U[k][n:].float().mean(1)):>17s}")
    rep += ["", "[2] 写した U と相手の U(test)",
            f"{'材料':6s} {'写像':8s} {'R²':>8s} {'R²問題':>8s} {'top1':>7s} {'偶然':>7s} {'CKA':>7s}  写した U の違い% / PR"]
    pts = {}
    for k in kinds:
        S, T = US[k].float(), UT[k].float()
        D = S.shape[-1]
        W, b = ct.ridge64(S[:n].reshape(-1, D), T[:n].reshape(-1, D), a.ridge)
        ps = {"なし": S[n:],
              "ckpt": ct.affine(ct.affine(S[n:], al["out"][a.src]["W"], al["out"][a.src]["b"]), al["in"][a.tgt]["W"], al["in"][a.tgt]["b"]),
              "refit": ct.affine(S[n:], W, b)}
        Y = T[n:]
        for m, P in ps.items():
            pm = ct.pairing(P.mean(1), Y.mean(1))
            rep.append(f"{k:6s} {m:8s} {ct.r2(P, Y):8.3f} {ct.r2(P, Y, per_text=True):8.3f} {100 * pm['top1']:6.1f}% {100 * pm['chance']:6.1f}% "
                       f"{ct.linear_cka(P.mean(1), Y.mean(1)):7.3f}  {var(P.mean(1))}")
        for m in ("ckpt", "refit"):
            s, y, q = S[n:].mean(1), Y.mean(1), ps[m].mean(1)
            c0 = lambda x: x - x.mean(0)  # noqa: E731
            raw, r1 = ct._pca2([s, y, q])
            cen, r2_ = ct._pca2([c0(s), c0(y), c0(q)])
            pts[f"{k}_{m}"] = {"raw": [x.round(5).tolist() for x in raw], "raw_ratio": r1,
                               "centered": [x.round(5).tolist() for x in cen], "centered_ratio": r2_}
            plot(pts[f"{k}_{m}"], os.path.join(out, f"pca_{k}_{m}.png"), f"{k} / map = {m}", ct.short(a.src), ct.short(a.tgt))
    txt = "\n".join(rep)
    print("\n" + txt)
    open(os.path.join(out, "report.txt"), "w").write(txt + "\n")
    json.dump(pts, open(os.path.join(out, "points.json"), "w"))
    print(f"\n[map] all done:{out}", flush=True)


def plot(d, path, title, src, tgt, n_lines=30):
    plt = ct._plt()
    if plt is None:
        return
    import numpy as np
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    for r, key in enumerate(("raw", "centered")):
        s, y, q = (np.array(x) for x in d[key])
        for c, (x, col, lab) in enumerate(((s, "#934E3A", f"{src} (before map)"), (q, "#C98A3C", f"{src} (after map)"))):
            z = ax[r, c]
            for i in range(min(n_lines, len(x))):
                z.plot([x[i, 0], y[i, 0]], [x[i, 1], y[i, 1]], color="#aaa", lw=.5, zorder=1)
            z.scatter(y[:, 0], y[:, 1], s=14, color="#1F4E4A", alpha=.7, label=tgt, zorder=2)
            z.scatter(x[:, 0], x[:, 1], s=14, color=col, alpha=.7, label=lab, zorder=3)
            z.set_title(f"{key}, PC1+2 {100 * sum(d[key + '_ratio']):.0f}%", fontsize=9)
            z.legend(fontsize=7)
    fig.suptitle(f"{title}  (lines: same problem)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
