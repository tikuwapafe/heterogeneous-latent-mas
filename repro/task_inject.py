#!/usr/bin/env python3
"""VW の注入はタスクごとに違うか(12/14)。GPU なし、保存済みの probe だけを使う。

probe/<TAG>/<task>/<key>.pt の injections.<role>(critic・refiner が受け取る注入。judger は probe にない)から
inj = gate × delta(64 × 2048)を作り、タスクの間の違いと、同じタスクの中の問題の間の違いを比べる。

違いの割合はすべて「Σ‖違い‖² / Σ‖inj‖²」(amp_mean.py の「違いの割合」と同じ測り方)。
  問題の間 = Σ_t Σ_i ‖x_i − m_t‖²     (同じタスクの中、増幅の実験で測ったもの)
  タスクの間 = Σ_t n_t ‖m_t − M‖²      (タスクの平均どうし。M は全体の平均)
それぞれを、全体の平均 M の向き(= 大きさの違い)と、それに直交する成分(= 向きの違い)に分ける。

タスクの見分け:タスクの平均(自分を除く)にいちばん近いものを当てる(leave-one-out)。
  全体 / 向きだけ(M の向きの成分を除いた残り)/ 大きさだけ(‖inj‖)/ gate だけ。偶然の水準も出す。

  ls -d probe/*/*                                     # TAG とタスクを確かめる
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 python repro/task_inject.py --tag qwenonly_s42_dump
  python repro/task_inject.py --tag qwenonly_s42_dump --tasks gsm8k,humanevalplus --max_n 100   # 速く試す
"""
import argparse
import glob
import os
import sys

import torch


def _load(path):
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def _find_inj(d, role):
    """入れ子(d["injections"][role])と、点でつないだキー(d["injections.critic.gate"])の両方に対応"""
    if not isinstance(d, dict):
        return None
    inj = d.get("injections")
    if isinstance(inj, dict) and isinstance(inj.get(role), dict):
        r = inj[role]
    else:
        pre = f"injections.{role}."
        r = {k[len(pre):]: v for k, v in d.items() if isinstance(k, str) and k.startswith(pre)}
    # 入れ物はあっても中身が None のことがある(planner は注入を受け取らない)
    if r.get("gate") is None or r.get("delta") is None:
        return None
    return r


def describe(path):
    d = _load(path)
    if isinstance(d, dict):
        ks = list(d.keys())
        sub = ""
        if isinstance(d.get("injections"), dict):
            sub = "  injections: " + ", ".join(
                f"{r}={'None' if v is None else (list(v.keys()) if isinstance(v, dict) else type(v).__name__)}"
                for r, v in d["injections"].items())
        return f"dict {len(ks)} 個のキー: {ks[:12]}{' …' if len(ks) > 12 else ''}{sub}"
    if torch.is_tensor(d):
        return f"Tensor {tuple(d.shape)} {d.dtype}"
    return type(d).__name__


SKIP = {}


def load_inj(path, role):
    d = _load(path)
    inj = _find_inj(d, role)
    if inj is None:
        SKIP.setdefault(role, []).append(path)
        return None, None
    g = torch.as_tensor(inj["gate"]).float()
    dl = torch.as_tensor(inj["delta"]).float()
    while dl.dim() > 2:          # (1, 64, 2048) などを (64, 2048) に
        dl = dl[0]
    if g.numel() == 1:
        x = g.reshape(()) * dl
    elif g.numel() == dl.shape[0]:
        x = g.reshape(-1, 1) * dl
    else:
        x = g * dl
    return x.reshape(-1), float(g.mean())


def split(v, u):
    """v(…, D)の u 方向の成分の二乗和と、残り(直交)の二乗和"""
    p = v @ u
    tot = (v * v).sum(-1)
    return (p * p), tot - p * p


def loo_centroid(feats, labels):
    """自分を除いたタスクの平均にいちばん近いものを当てる"""
    labels = torch.as_tensor(labels)
    T = int(labels.max()) + 1
    sums = torch.stack([feats[labels == t].sum(0) for t in range(T)])
    cnt = torch.stack([(labels == t).sum() for t in range(T)]).double()
    ok = 0
    for i in range(feats.shape[0]):
        c = sums.clone()
        n = cnt.clone()
        c[labels[i]] -= feats[i]
        n[labels[i]] -= 1
        c = c / n.unsqueeze(1)
        dist = ((feats[i].unsqueeze(0) - c) ** 2).sum(1)
        ok += int(dist.argmin() == labels[i])
    return 100.0 * ok / feats.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="probe/<TAG>/<task>/ の TAG")
    ap.add_argument("--root", default="probe")
    ap.add_argument("--tasks", default="", help="カンマ区切り。空ならあるものすべて")
    ap.add_argument("--roles", default="critic,refiner")
    ap.add_argument("--max_n", type=int, default=200)
    ap.add_argument("--out", default="")
    ap.add_argument("--inspect", action="store_true", help="各タスクの先頭 3 ファイルの中身の形を表示して終わる")
    a = ap.parse_args()

    base = os.path.join(a.root, a.tag)
    if not os.path.isdir(base):
        tags = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.root, "*")))
        sys.exit(f"{base} がない。ある TAG: {' '.join(tags)}")
    tasks = [t for t in a.tasks.split(",") if t] or sorted(
        os.path.basename(p) for p in glob.glob(os.path.join(base, "*")) if os.path.isdir(p))
    lines = []
    if a.inspect:
        for t in tasks:
            fs = sorted(glob.glob(os.path.join(base, t, "*")))
            print(f"{t}: {len(fs)} ファイル(.pt {sum(f.endswith('.pt') for f in fs)})")
            for f in [f for f in fs if f.endswith(".pt")][:3]:
                print(f"  {os.path.basename(f)}: {describe(f)}")
            others = sorted({os.path.splitext(f)[1] or os.path.basename(f) for f in fs if not f.endswith('.pt')})
            if others:
                print(f"  .pt 以外: {others}")
        return

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"probe: {base}  タスク: {', '.join(tasks)}")
    for role in a.roles.split(","):
        X, G, lab, names = [], [], [], []
        for ti, t in enumerate(tasks):
            files = sorted(glob.glob(os.path.join(base, t, "*.pt")))
            n0 = len(X)
            for f in files:
                if len(X) - n0 >= a.max_n:
                    break
                x, g = load_inj(f, role)
                if x is None:
                    continue
                X.append(x)
                G.append(g)
                lab.append(len(names))
            if len(X) > n0:
                names.append(t)
            else:
                lab = lab[:n0]
            sk = [p for p in SKIP.get(role, []) if os.path.dirname(p) == os.path.join(base, t)]
            print(f"  [{role}] {t}: {len(X) - n0} 問(注入のないファイル {len(sk)})", file=sys.stderr, flush=True)
            if sk and len(X) == n0:
                say(f"  [{role}] {t}: 注入が見つからない。例 {os.path.basename(sk[0])}: {describe(sk[0])}")
        if len(names) < 2:
            say(f"\n## {role}: タスクが 2 つ以上ない(注入のあるタスク: {names})")
            continue
        X = torch.stack(X).double()
        G = torch.tensor(G).double()
        lab = torch.tensor(lab)
        T = len(names)
        E = (X * X).sum()
        M = X.mean(0)
        u = M / M.norm()
        m = torch.stack([X[lab == t].mean(0) for t in range(T)])
        n = torch.stack([(lab == t).sum() for t in range(T)]).double()

        w_par, w_ort = split(X - m[lab], u)
        b_par, b_ort = split(m - M, u)
        b_par = (n * b_par).sum()
        b_ort = (n * b_ort).sum()
        pct = lambda v: 100.0 * float(v / E)

        say(f"\n## {role}(全 {X.shape[0]} 問)")
        say(f"{'タスク':16s} {'問題':>4s} {'gate 平均':>9s} {'‖inj‖ 平均':>11s} {'問題の間の違い':>14s}(大きさ / 向き)")
        for t in range(T):
            Xt = X[lab == t]
            Et = (Xt * Xt).sum()
            pp, oo = split(Xt - m[t], m[t] / m[t].norm())
            say(f"{names[t]:16s} {int(n[t]):4d} {float(G[lab == t].mean()):9.3f} {float(Xt.norm(dim=1).mean()):11.2f} "
                f"{100 * float((pp + oo).sum() / Et):13.4f}%({100 * float(pp.sum() / Et):.4f} / {100 * float(oo.sum() / Et):.4f})")
        say("")
        say(f"違いの割合(Σ‖違い‖² / Σ‖inj‖²)      合計      大きさ     向き")
        say(f"  問題の間(同じタスクの中)      {pct(w_par.sum() + w_ort.sum()):8.4f}% {pct(w_par.sum()):8.4f}% {pct(w_ort.sum()):8.4f}%")
        say(f"  タスクの間(タスクの平均どうし){pct(b_par + b_ort):8.4f}% {pct(b_par):8.4f}% {pct(b_ort):8.4f}%")
        r = float(b_ort / max(float(w_ort.sum()), 1e-30))
        say(f"  向きの違い:タスクの間 / 問題の間 = {r:.2f} 倍")

        mn = m / m.norm(dim=1, keepdim=True)
        C = mn @ mn.T
        say("\nタスクの平均どうしの cos")
        say(" " * 16 + "".join(f"{s[:10]:>12s}" for s in names))
        for i in range(T):
            say(f"{names[i]:16s}" + "".join(f"{float(C[i, j]):12.6f}" for j in range(T)))

        Xo = X - (X @ u).unsqueeze(1) * u.unsqueeze(0)
        chance = 100.0 * float(n.max() / n.sum())
        say(f"\nタスクの見分け(自分を除いたタスクの平均に近いもの、偶然 {chance:.1f}%)")
        Xn = X / X.norm(dim=1, keepdim=True)          # 長さを 1 に揃える(gate の影響を除く)
        Xno = Xn - (Xn @ u).unsqueeze(1) * u.unsqueeze(0)
        say(f"  全体 {loo_centroid(X, lab):5.1f}%  向きだけ {loo_centroid(Xo, lab):5.1f}%  "
            f"向きだけ・長さを揃えて {loo_centroid(Xno, lab):5.1f}%  "
            f"大きさだけ {loo_centroid(X.norm(dim=1, keepdim=True), lab):5.1f}%  gate だけ {loo_centroid(G.unsqueeze(1), lab):5.1f}%")

    say("\n読み方:タスクの間の違いが「大きさ」だけなら、タスクごとの違いは gate の開き方の違い。"
        "「向き」が問題の間より何倍も大きく、向きだけで見分けられるなら、注入はタスクの種類を運んでいる"
        "(読まれているかは別タスクの shuf で確かめる)")
    out = a.out or os.path.join("analysis", f"task_inject_{a.tag}.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
