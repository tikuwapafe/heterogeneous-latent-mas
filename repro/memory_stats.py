#!/usr/bin/env python
"""dump した judger 用 memory が、問題ごとにどれだけ違うかを測る (GPU 不要)。

    python repro/memory_stats.py mem/abl_s42_gsm8k mem/abl_s42_mbppplus mem/abl_s7_gsm8k mem/abl_s7_mbppplus

memory は chunk (planner / critic / refiner の順) ごとに [1, T, D] のテンソル。chunk ごとに:
  between%   : 問題間のばらつき ÷ 全体の大きさ (二乗ノルム)。0 に近いほど、どの問題でもほぼ同じ memory
  cos_raw    : 異なる 2 問の memory のコサイン類似度の平均 (平均を引かない)
  cos_cent   : 問題の平均を引いてからのコサイン類似度の平均 (0 付近なら、残りの違いは問題ごとにばらばら)
  nn_task%   : (2 つ以上のディレクトリを渡した時) 平均を引いたベクトルの最近傍が、同じディレクトリに入る割合
"""
import json
import os
import sys

import torch


def load_dir(d):
    keys = []
    with open(os.path.join(d, "manifest.jsonl")) as f:
        for line in f:
            k = json.loads(line)["key"]
            if k not in keys:
                keys.append(k)
    mems = [torch.load(os.path.join(d, f"{k}.pt"), map_location="cpu") for k in keys]
    return keys, mems


def chunk_matrix(mems, c):
    vecs = [m[c].float().reshape(-1) for m in mems if len(m) > c]
    n = min(v.numel() for v in vecs)
    if any(v.numel() != n for v in vecs):
        print(f"  [warn] chunk {c}: 長さが揃っていないので先頭 {n} 要素で比べます")
    return torch.stack([v[:n] for v in vecs])


def stats(X):
    mu = X.mean(0, keepdim=True)
    total = X.pow(2).sum(1).mean()
    between = (X - mu).pow(2).sum(1).mean()
    def mean_offdiag_cos(Y):
        Y = torch.nn.functional.normalize(Y, dim=1)
        S = Y @ Y.T
        n = S.shape[0]
        return ((S.sum() - S.diagonal().sum()) / (n * (n - 1))).item()
    return 100 * (between / total).item(), mean_offdiag_cos(X), mean_offdiag_cos(X - mu)


def main(dirs):
    data = {}
    for d in dirs:
        keys, mems = load_dir(d)
        data[d] = mems
        n_chunks = max(len(m) for m in mems)
        shapes = [list(t.shape) for t in mems[0]]
        print(f"\n== {d}  (問題数 {len(mems)}, chunk {n_chunks}, 形 {shapes})")
        print(f"  {'chunk':<6} {'between%':>9} {'cos_raw':>8} {'cos_cent':>9}")
        for c in range(n_chunks):
            b, cr, cc = stats(chunk_matrix(mems, c))
            print(f"  {c:<6} {b:>9.3f} {cr:>8.4f} {cc:>9.4f}")
        X = torch.cat([chunk_matrix(mems, c) for c in range(n_chunks)], dim=1)
        b, cr, cc = stats(X)
        print(f"  {'all':<6} {b:>9.3f} {cr:>8.4f} {cc:>9.4f}")

    if len(dirs) >= 2:
        # 同じ codec の別タスクどうしなどで、memory からタスクが見分けられるか (最近傍)
        print("\n== 最近傍がどのディレクトリに入るか (平均は全体で引く)")
        n_chunks = min(len(data[d][0]) for d in dirs)
        mats, labels = [], []
        for i, d in enumerate(dirs):
            M = torch.cat([chunk_matrix(data[d], c) for c in range(n_chunks)], dim=1)
            mats.append(M)
            labels += [i] * M.shape[0]
        n = min(m.shape[1] for m in mats)
        X = torch.cat([m[:, :n] for m in mats])
        X = torch.nn.functional.normalize(X - X.mean(0, keepdim=True), dim=1)
        S = X @ X.T
        S.fill_diagonal_(-2)
        nn_idx = S.argmax(1)
        labels = torch.tensor(labels)
        for i, d in enumerate(dirs):
            sel = labels == i
            same = (labels[nn_idx[sel]] == i).float().mean().item()
            print(f"  {d}: 最近傍が同じディレクトリ {100*same:.1f}%")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])