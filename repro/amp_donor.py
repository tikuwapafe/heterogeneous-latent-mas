#!/usr/bin/env python3
"""shuf の答えが、memory を渡した側の問題(donor)の正解とどれだけ一致するか(12/14)

VW_MEM_SHUFFLE_SEED=0 の shuf は、Sattolo の巡回置換(methods/vision_latent_mas_codec_new.py の _repro_sattolo と同じ)で
別の問題の memory を渡す。どちら向きの対応か(i が perm[i] の memory を受けるか、その逆か)を両方数える。
preds.jsonl の行は GSM8K test の先頭 N 問を順に並べたものとし、question で対応を取る。

  python repro/amp_donor.py amp ampK30 ampK100 qwenonly     # PREFIX を並べる(<PREFIX>_s42_shuf を読む)
"""
import json
import os
import random
import sys
from itertools import islice

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data import load_gsm8k  # noqa: E402


def sattolo(n, seed):
    perm = list(range(n))
    rng = random.Random(seed)
    for i in range(n - 1, 0, -1):
        j = rng.randrange(i)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def norm(x):
    return str(x).strip().replace(",", "") if x is not None else ""


def main():
    N = 200
    items = list(islice(load_gsm8k(split="test"), N))
    qidx = {it["question"]: i for i, it in enumerate(items)}
    gold = [norm(it.get("gold")) for it in items]
    perm = sattolo(N, 0)
    inv = [0] * N
    for i, p in enumerate(perm):
        inv[p] = i
    print(f"{'shuf の実行':28s} {'問題':>4s} {'自分の正解':>8s} {'donor = perm[i]':>15s} {'donor = perm^-1[i]':>18s}")
    for pre in sys.argv[1:]:
        p = os.path.join(ROOT, "repro_runs", f"{pre}_s42_shuf", "vision_latent_mas_codec_new_gsm8k", "preds.jsonl")
        if not os.path.exists(p):
            print(f"{pre}: {p} がない")
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        own = a = b = n = 0
        for r in rows:
            i = qidx.get(r.get("question"))
            if i is None:
                continue
            pred = norm(r.get("prediction", r.get("pred")))
            n += 1
            own += pred == gold[i]
            a += pred == gold[perm[i]]
            b += pred == gold[inv[i]]
        print(f"{pre + '_s42_shuf':28s} {n:4d} {100 * own / max(n, 1):7.1f}% {100 * a / max(n, 1):14.1f}% "
              f"{100 * b / max(n, 1):17.1f}%")
    print("\n中身が届いていれば、どちらかの列が自分の正解の割合と同じくらい高くなる(⑧の改良版は 74%)。"
          "届いていなければ、どちらも数 % 以下(答えがたまたま同じ問題の分)")


if __name__ == "__main__":
    main()
