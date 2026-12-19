"""注入(critic・refiner が受け取る injections.<role>.delta)の問題間のコサイン類似度と、
2 つの構成の注入どうしのコサイン類似度(同じ問題どうし)を出す。

使い方(リポジトリ直下で):
  python inject_cosine.py probe/noalign_s42_dump/gsm8k
  python inject_cosine.py probe/noalign_s42_dump/gsm8k --ref probe/padfix_s42_dump/gsm8k
"""
import argparse
import glob
import os

import torch


def get(d, path):
    """'injections.critic.delta' を、ネストした dict と平らなキーのどちらでも取り出す。"""
    if path in d:
        return d[path]
    cur = d
    for k in path.split("."):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return None
    return cur


def load_dir(dirpath, role):
    out = {}
    for f in sorted(glob.glob(os.path.join(dirpath, "*.pt"))):
        name = os.path.basename(f)
        if name.startswith("base_"):
            continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        x = get(d, f"injections.{role}.delta")
        if x is None:
            continue
        x = torch.as_tensor(x).double()
        if x.dim() == 2:  # (tokens, hidden) → トークン方向に平均
            x = x.mean(0)
        out[name] = x.flatten()
    return out


def within(vecs):
    X = torch.stack(list(vecs.values()))
    Xn = X / X.norm(dim=1, keepdim=True)
    C = Xn @ Xn.T
    n = len(X)
    off = C[~torch.eye(n, dtype=torch.bool)]
    mu = X.mean(0, keepdim=True)
    unexplained = ((X - mu) ** 2).sum() / (X ** 2).sum()
    return n, off.mean().item(), off.min().item(), unexplained.item(), X.norm(dim=1).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ref", help="比べる相手の probe ディレクトリ(同じ問題どうしのコサイン類似度)")
    ap.add_argument("--roles", default="critic,refiner")
    a = ap.parse_args()
    print(f"== {a.dir}" + (f"  vs  {a.ref}" if a.ref else ""))
    for role in a.roles.split(","):
        v = load_dir(a.dir, role)
        if len(v) < 2:
            print(f"  [{role}] 注入が見つからない({len(v)} 問)")
            continue
        n, cm, cmin, ue, norm = within(v)
        print(f"  [{role}] 問題数 {n}  問題間コサイン 平均 {cm:.4f} / 最小 {cmin:.4f}  "
              f"平均で説明できない割合 {ue:.4f}  ノルム平均 {norm:.3f}")
        if a.ref:
            r = load_dir(a.ref, role)
            common = sorted(set(v) & set(r))
            if not common:
                print(f"  [{role}] 相手と共通の問題がない(ファイル名で突き合わせ)")
                continue
            cs = torch.stack([torch.nn.functional.cosine_similarity(v[k], r[k], dim=0) for k in common])
            ratio = torch.stack([v[k].norm() / r[k].norm() for k in common])
            print(f"  [{role}] 相手との同じ問題どうし({len(common)} 問)コサイン 平均 {cs.mean():.4f} / "
                  f"最小 {cs.min():.4f}  大きさの比(こちら/相手)平均 {ratio.mean():.3f}")


if __name__ == "__main__":
    main()
