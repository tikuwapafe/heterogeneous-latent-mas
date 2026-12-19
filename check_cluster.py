"""この実験の U の「塊」と、この実験で 2 文ずつ組んだときの padding の関係を見る (CPU のみ)。
check_fp64_shift.py と同じ場所に置いて実行する:
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 python check_cluster.py
前提: codec_transfer.py は texts.jsonl の順に --bs (既定 2) 文ずつ U を集めた (296 行目 texts[s:s + bs])。
"""
import json
import random
from collections import Counter

import torch

from check_fp64_shift import ANCHOR_FILE, ANCHOR_U, STATES, TEXTS

torch.set_grad_enabled(False)
BS = 2


def main():
    A = torch.load(ANCHOR_U, map_location="cpu")
    S = torch.load(STATES, map_location="cpu")
    texts = [json.loads(l) for l in open(TEXTS)]
    anchors = [json.loads(l) for l in open(ANCHOR_FILE)]
    names = list(A.keys())
    n = len(texts)
    L = [len(t["text"]) for t in texts]
    ds = [anchors[t["idx"]].get("dataset", "?") for t in texts]
    partner = [i ^ 1 if (i ^ 1) < n else None for i in range(n)]       # この実験で同じバッチに入った文
    shorter = [partner[i] is not None and L[i] < L[partner[i]] for i in range(n)]
    pad = [max(0, L[partner[i]] - L[i]) if partner[i] is not None else 0 for i in range(n)]

    r = random.Random(42); perm = list(range(len(anchors))); r.shuffle(perm)
    order = sorted(perm[:300]); mpos = {a: p for p, a in enumerate(order)}
    mL = [len(anchors[a]["text"]) for a in order]

    for nm in names:
        sm = S["U"][nm].double().mean(1); am = A[nm].double().mean(1)
        med = sm.median(0).values
        zs = (sm - med).norm(dim=1); scale = zs.median(); zs = zs / scale
        za = (am - med).norm(dim=1) / scale
        vals = sorted(Counter(round(v, 1) for v in zs.tolist()).items())
        print(f"\n===== {nm.split('/')[-1]} =====")
        print(f"  この実験の z の値と文の数: {vals}")
        print(f"  マージの z の値と文の数:   {sorted(Counter(round(v, 1) for v in za.tolist()).items())}")
        th = (zs.max() + zs.median()).item() / 2
        far = [bool(zs[i] > th) for i in range(n)]
        print(f"  「遠い塊」(z > {th:.2f}) の文: {sum(far)} / {n}")

        def tab(label, key):
            c = Counter((key(i), far[i]) for i in range(n))
            ks = sorted(set(k for k, _ in c))
            print(f"  {label}")
            for k in ks:
                tot = c[(k, True)] + c[(k, False)]
                print(f"    {str(k):34s} 遠い塊 {c[(k, True)]:3d} / {tot:3d} ({c[(k, True)] / tot:.0%})")

        tab("同じバッチで自分が短い方か (= padding が入る側)", lambda i: "短い方 (padding あり)" if shorter[i] else "長い方・同じ (padding なし)")
        tab("padding の量 (相手との文字数の差)", lambda i: ("0" if pad[i] == 0 else "1〜200" if pad[i] <= 200 else "201〜1000" if pad[i] <= 1000 else "1001〜"))
        tab("区分", lambda i: texts[i]["group"])
        tab("出典", lambda i: ds[i])
        tab("バッチ内の位置", lambda i: "1 文目" if i % 2 == 0 else "2 文目")

        print("  align の文: マージとこの実験で入った塊が違う文 (padding はこの実験 / マージでの相手との文字数の差)")
        cnt = 0
        for i, t in enumerate(texts):
            if t["group"] != "align" or t["idx"] not in mpos:
                continue
            p = mpos[t["idx"]]
            fa = bool(za[p] > th)
            if fa != far[i]:
                cnt += 1
                mp = max(0, mL[p ^ 1] - mL[p]) if (p ^ 1) < 300 else 0
                print(f"    文字数 {L[i]:5d}  この実験: {'遠い' if far[i] else '近い'} (padding {pad[i]})  "
                      f"マージ: {'遠い' if fa else '近い'} (padding {mp})  {ds[i]}")
        if cnt == 0:
            print("    なし")


if __name__ == "__main__":
    main()
