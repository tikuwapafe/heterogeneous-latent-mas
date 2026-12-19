#!/usr/bin/env python
"""潜在情報の PCA による探索的な分析 (GPU 不要)。同じ codec で回した複数タスクの保存を並べて見る。

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 python repro/pca_latent.py                       # 2B ペア、seed 42、3 タスク
    python repro/pca_latent.py --tasks gsm8k,mbppplus,arc_challenge --prefix abl2 --seed 42

読むもの (analyze_latent.py と同じ場所・同じ形式):
  probe/<prefix>_s<seed>_dump/<task>/<key>.pt     送り手の層ごとの状態・潜在ベクトル・注入 (critic / refiner)
  mem/<prefix>_s<seed>_<task>/<key>.pt            judger に渡る memory (共通空間、役割ごとの chunk)
  probe/<prefix>_s<seed>_{self,shuf,scale0.25}/<task>/, probe/<prefix>_zero/<task>/
                                                  judger のプロンプト末尾の全層の状態と、judger への注入

分析 (出力は --out、既定 analysis/pca_<prefix>_s<seed>/):
  [1] 段階ごとに、タスクを見分けられるか
      送り手の rollout 前後 → 潜在ベクトル → memory → 注入 → judger の各段階で、3 タスクをまとめて PCA。
      数字: PC1+PC2 の説明分散、タスクの線形プローブ (balanced accuracy、偶然 = 1/タスク数)、
            最近傍が同じタスクの割合、タスクごとの有効次元数 (participation ratio)。
      各段階は 2 通りに前処理する: z (各次元を標準化) と unit (各ベクトルの長さを 1 にしてから標準化)。
      unit で見分けにくくなるなら、その段階のタスクの違いは主に「大きさ」の違い。
      対照: 送り手の rollout 前と judger の zero はプロンプトがタスクごとに違うので、見分けられて当然 (陽性対照)。
  [2] memory の役割 (planner / critic / refiner) は共通空間のどこにあるか
  [3] 注入で judger の状態がどう動くか: 問題ごとのずれ d = (self の状態) − (zero の状態) を層ごとに調べる。
      共通成分の割合 = ||mean d||^2 / mean ||d||^2   (1 = どの問題も同じ向き・大きさで押される)
      タスク間の cos       = タスクごとの mean d どうしのコサイン (1 = タスクによらず同じ押し方)
      shuf / ×0.25 の cos  = mean d と、shuf・×0.25 のずれの平均とのコサイン
      残差の self-shuf cos = 共通成分を引いた残り (問題ごとの部分) が、自分の memory と別の問題の memory で
                             どれだけ同じか。1 に近いなら、問題ごとの動きを決めているのは memory ではなく
                             受け手が読んだ問題文の側
注意: 探索のための分析で、ここでの図は情報伝達の証拠にはならない。証拠は analyze_latent.py のプローブと ablation。
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_latent as AL  # noqa: E402  (probe, tokproj, reduce_dim, manifest_keys, tload を使い回す)

ROLES = AL.ROLES
JCONDS = ("zero", "self", "shuf", "scale0.25")


# ----------------------------------------------------------------------------- 読み込み
def load_task(prefix, seed, task, max_n=0):
    """1 タスク分の特徴を集める。大きいファイルは 1 つずつ読んで、必要な部分だけ残す。"""
    dump = f"probe/{prefix}_s{seed}_dump/{task}"
    keys = AL.manifest_keys(dump)
    if max_n:
        keys = keys[:max_n]
    feats = defaultdict(dict)        # 段階の名前 -> {key: 1 次元の tensor}
    judger = defaultdict(dict)       # 条件 -> {key: [L+1, H] (fp16)}
    for k in keys:
        p = os.path.join(dump, f"{k}.pt")
        if os.path.exists(p):
            r = AL.tload(p)
            for role, e in r.get("senders", {}).items():
                if "layer_hidden" in e:
                    steps = [int(s) for s in e["layer_steps"]]
                    lh = e["layer_hidden"].float()                 # [len(steps), L+1, H]
                    L = lh.shape[1] - 1
                    pre, post = lh[steps.index(0)], lh[-1]
                    feats[f"{role}.pre.mid"][k] = pre[L // 2].clone()
                    feats[f"{role}.pre.last"][k] = pre[L].clone()
                    feats[f"{role}.post.mid"][k] = post[L // 2].clone()
                    feats[f"{role}.post.last"][k] = post[L].clone()
                if "latents" in e:
                    feats[f"{role}.lat_mean"][k] = e["latents"].float().mean(0)
            for role, e in r.get("injections", {}).items():
                if e.get("delta") is not None:
                    d = e["delta"].float() * (e["gate"] or 0.0) * e.get("scale", 1.0)
                    feats[f"inject.{role}"][k] = d.reshape(-1, d.shape[-1]).mean(0)
            del r
        p = os.path.join(f"mem/{prefix}_s{seed}_{task}", f"{k}.pt")
        if os.path.exists(p):
            chunks = AL.tload(p)
            for i, c in enumerate(chunks):
                feats[f"memory.{ROLES[i] if i < 3 else i}"][k] = c.float().reshape(-1, c.shape[-1]).mean(0)
            feats["memory.all.flat"][k] = torch.cat([AL.tokproj(c, k=64) for c in chunks])
            del chunks
        for cond in JCONDS:
            d = f"probe/{prefix}_zero/{task}" if cond == "zero" else f"probe/{prefix}_s{seed}_{cond}/{task}"
            p = os.path.join(d, f"{k}.pt")
            if not os.path.exists(p):
                continue
            r = AL.tload(p)
            j = r.get("judger")
            if j:
                judger[cond][k] = j["hidden_last"].half().clone()
            if cond == "self":
                e = r.get("injections", {}).get("judger")
                if e and e.get("delta") is not None:
                    d_ = e["delta"].float() * (e["gate"] or 0.0) * e.get("scale", 1.0)
                    feats["inject.judger"][k] = d_.reshape(-1, d_.shape[-1]).mean(0)
            del r
    return keys, feats, judger


# ----------------------------------------------------------------------------- 計算の道具
def prep(X, mode):
    X = X.double()
    if mode == "unit":
        X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    X = X - X.mean(0)
    return X / (X.std(0) + 1e-6)


def pca(A, q=10):
    """A は前処理済み (中心化済み)。座標 [n, q] と、全分散に対する各成分の割合、全固有値を返す。"""
    G = A @ A.T                                         # n x n (n は数百なので d が大きくても速い)
    evals, U = torch.linalg.eigh(G)
    evals, U = evals.flip(0).clamp_min(0), U.flip(1)
    tot = evals.sum().clamp_min(1e-12)
    q = min(q, len(evals))
    coords = U[:, :q] * evals[:q].sqrt()
    return coords, (evals[:q] / tot).tolist(), evals


def participation_ratio(evals):
    s, s2 = evals.sum(), (evals ** 2).sum()
    return (s * s / s2).item() if s2 > 0 else float("nan")


def nn_same(A, y):
    """コサインでの最近傍 (自分以外) が同じタスクに入る割合。"""
    B = A / A.norm(dim=1, keepdim=True).clamp_min(1e-12)
    S = B @ B.T
    S.fill_diagonal_(-2)
    return (y[S.argmax(1)] == y).double().mean().item()


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=0).item()


def stack_stage(per_task, name, tasks):
    """タスクごとの {key: vec} を積む。形が揃わない・足りないタスクは除く。"""
    Xs, ys, used = [], [], []
    for ti, t in enumerate(tasks):
        d = per_task[t].get(name, {})
        if len(d) < 10:
            continue
        shapes = {tuple(v.shape) for v in d.values()}
        if len(shapes) != 1:
            print(f"[pca][warn] {name} / {t}: 問題によって形が違うので飛ばします", flush=True)
            continue
        Xs.append(torch.stack(list(d.values())).float()); ys += [ti] * len(d); used.append(t)
    if len(used) < 2 or len({x.shape[1] for x in Xs}) != 1:
        return None, None, used
    return torch.cat(Xs), torch.tensor(ys), used


# ----------------------------------------------------------------------------- [1] [2]
STAGES = [  # (名前, 説明)
    ("planner.pre.mid", "送り手 planner rollout 前 (中間層)"), ("planner.pre.last", "planner rollout 前 (最終層)"),
    ("planner.post.last", "planner rollout 後 (最終層)"), ("planner.lat_mean", "planner 潜在ベクトル"),
    ("critic.pre.last", "critic rollout 前"), ("critic.post.last", "critic rollout 後"), ("critic.lat_mean", "critic 潜在ベクトル"),
    ("refiner.pre.last", "refiner rollout 前"), ("refiner.post.last", "refiner rollout 後"), ("refiner.lat_mean", "refiner 潜在ベクトル"),
    ("memory.planner", "memory planner"), ("memory.critic", "memory critic"), ("memory.refiner", "memory refiner"),
    ("memory.all.flat", "memory 全体 (平均しない)"),
    ("inject.critic", "注入 → critic"), ("inject.refiner", "注入 → refiner"), ("inject.judger", "注入 → judger"),
    ("judger.zero.mid", "judger zero (中間層)"), ("judger.zero.last", "judger zero (最終層)"),
    ("judger.self.mid", "judger self (中間層)"), ("judger.self.last", "judger self (最終層)"),
]


def add_judger_stages(per_task, judgers):
    for t, J in judgers.items():
        for cond in ("zero", "self"):
            for k, h in J.get(cond, {}).items():
                L = h.shape[0] - 1
                per_task[t].setdefault(f"judger.{cond}.mid", {})[k] = h[L // 2].float()
                per_task[t].setdefault(f"judger.{cond}.last", {})[k] = h[L].float()


def run_stages(per_task, tasks, n_perm, report, res):
    report.append("\n## [1] 段階ごとに、タスクを見分けられるか")
    report.append(f"タスク = {tasks} (偶然 = {1 / len(tasks):.2f})。bacc = タスクの線形プローブ (5 分割)、"
                  "NN = 最近傍が同じタスクの割合、PR = タスクごとの有効次元数 (participation ratio)")
    report.append("z = 各次元を標準化、unit = 長さを 1 にしてから標準化 (unit で下がる = 違いの多くは大きさ)")
    hdr = f"  {'段階':<20} {'次元':>6} {'PC1+2':>6} {'bacc z':>7} {'null95':>7} {'bacc unit':>9} {'NN z':>6} {'NN unit':>7}  PR (タスク順)"
    report.append(hdr)
    res["stages"] = {}
    plots = []
    for name, desc in STAGES:
        X, y, used = stack_stage(per_task, name, tasks)
        if X is None:
            continue
        row = {"desc": desc, "tasks": used, "dim": X.shape[1], "n": len(y)}
        for mode in ("z", "unit"):
            A = prep(X, mode)
            if A.shape[1] > 4096:                     # 平均しない特徴は大きいので、ラベルを使わないランダム射影で落とす
                A = prep(AL.reduce_dim(A.float(), out=2048), "z")
            coords, ratio, evals = pca(A)
            pr = probe_safe(A, y, len(used), n_perm if mode == "z" else 0)
            row[mode] = {"pc_ratio": ratio, "bacc": pr.get("bacc"), "null95": pr.get("null95"), "p_perm": pr.get("p_perm"),
                         "nn_same": nn_same(A, y)}
            if mode == "z":
                row["pr_task"] = {}
                for ti, t in enumerate(used):
                    At = A[y == ti]; At = At - At.mean(0)
                    row["pr_task"][t] = participation_ratio(pca(At)[2])
                plots.append((name, desc, coords[:, :2].numpy(), y.numpy(), used, ratio[:2]))
        res["stages"][name] = row
        f = lambda v: "   -" if v is None else f"{v:.3f}"
        report.append(f"  {name:<20} {row['dim']:>6} {100 * sum(row['z']['pc_ratio'][:2]):>5.1f}% {f(row['z']['bacc']):>7} "
                      f"{f(row['z']['null95']):>7} {f(row['unit']['bacc']):>9} {row['z']['nn_same']:>6.3f} {row['unit']['nn_same']:>7.3f}  "
                      + " / ".join(f"{row['pr_task'][t]:.1f}" for t in used))
    return plots


def probe_safe(A, y, n_cls, n_perm):
    try:
        r = AL.probe(A.float(), y, n_cls=n_cls, n_perm=n_perm)
    except Exception as e:  # 数値の問題などで落ちても、ほかの段階は続ける
        print(f"[pca][warn] probe failed: {e}", flush=True)
        r = None
    return r or {}


def run_roles(per_task, tasks, report, res):
    """memory の 3 役割の chunk 平均を、全タスクまとめて同じ PCA に入れる。"""
    Xs, roles, tk = [], [], []
    for ti, t in enumerate(tasks):
        for ri, role in enumerate(ROLES):
            d = per_task[t].get(f"memory.{role}", {})
            Xs += list(d.values()); roles += [ri] * len(d); tk += [ti] * len(d)
    if not Xs or len({tuple(x.shape) for x in Xs}) != 1:
        return None
    X = torch.stack(Xs).float(); r = torch.tensor(roles); tt = torch.tensor(tk)
    A = prep(X, "z")
    coords, ratio, _ = pca(A)
    report.append("\n## [2] memory の役割は共通空間のどこにあるか (chunk 平均、全タスクまとめて PCA)")
    report.append(f"  PC1+PC2 の説明分散 {100 * sum(ratio[:2]):.1f}%   役割の最近傍一致 {nn_same(A, r):.3f}   タスクの最近傍一致 {nn_same(A, tt):.3f}")
    res["roles"] = {"pc_ratio": ratio, "nn_role": nn_same(A, r), "nn_task": nn_same(A, tt), "spread": {}}
    # 役割ごと・タスクごとのばらつき (平均からのずれの二乗ノルム / 二乗ノルム。memory_stats.py と同じ考え方で、ここでは chunk 平均)
    for ri, role in enumerate(ROLES):
        cells = []
        for ti, t in enumerate(tasks):
            M = X[(r == ri) & (tt == ti)].double()
            if len(M) < 2:
                continue
            v = ((M - M.mean(0)) ** 2).sum().item() / max((M ** 2).sum().item(), 1e-12)
            res["roles"]["spread"][f"{role}/{t}"] = v
            cells.append(f"{t} {100 * v:.1f}%")
        report.append(f"  {role:<8} 問題間のばらつき (chunk 平均): " + "、".join(cells))
    return coords[:, :2].numpy(), r.numpy(), tt.numpy(), ratio[:2]


# ----------------------------------------------------------------------------- [3]
def run_shift(judgers, tasks, report, res):
    report.append("\n## [3] 注入で judger の状態がどう動くか (ずれ d = self − zero、プロンプト末尾)")
    res["shift"] = {}
    means = {}
    curves = {}
    for t in tasks:
        J = judgers.get(t, {})
        if "zero" not in J or "self" not in J:
            continue
        ks = [k for k in J["self"] if k in J["zero"]]
        if len(ks) < 10:
            continue
        Z = torch.stack([J["zero"][k] for k in ks]).double()
        D = torch.stack([J["self"][k] for k in ks]).double() - Z                   # [n, L+1, H]
        extra = {}
        for c in ("shuf", "scale0.25"):
            kc = [k for k in ks if k in J.get(c, {})]
            if len(kc) == len(ks):
                extra[c] = torch.stack([J[c][k] for k in ks]).double() - Z
        L1 = D.shape[1]
        cur = defaultdict(list)
        for l in range(L1):
            d = D[:, l]
            m = d.mean(0)
            msq = (d ** 2).sum(1).mean().item()
            if msq < 1e-10:                      # 層 0 など、ずれのない層
                for key in ("common", "cos_mean", "cos_shuf", "cos_scale", "norm_scale", "resid_self_shuf"):
                    cur[key].append(None)
                continue
            cur["common"].append((m ** 2).sum().item() / msq)
            cur["cos_mean"].append(torch.nn.functional.cosine_similarity(d, m[None], dim=1).mean().item())
            if "shuf" in extra:
                ds = extra["shuf"][:, l]
                cur["cos_shuf"].append(cos(m, ds.mean(0)))
                rs, rd = ds - ds.mean(0), d - m
                cur["resid_self_shuf"].append(torch.nn.functional.cosine_similarity(rd, rs, dim=1).mean().item())
            else:
                cur["cos_shuf"].append(None); cur["resid_self_shuf"].append(None)
            if "scale0.25" in extra:
                dc = extra["scale0.25"][:, l].mean(0)
                cur["cos_scale"].append(cos(m, dc)); cur["norm_scale"].append((dc.norm() / m.norm().clamp_min(1e-12)).item())
            else:
                cur["cos_scale"].append(None); cur["norm_scale"].append(None)
        means[t] = D.mean(0)                     # [L+1, H]
        curves[t] = dict(cur)
        res["shift"][t] = {"n": len(ks), "curves": dict(cur)}

    if not curves:
        report.append("  zero と self の judger のデータがありません")
        return None
    L1 = len(next(iter(curves.values()))["common"])
    show = sorted({L1 // 4, L1 // 2, (3 * L1) // 4, L1 - 1})
    fmt = lambda v: f"{v:>7.3f}" if v is not None else f"{'-':>7}"
    report.append("  層                    " + "".join(f"{l:>7}" for l in show))
    for t, cur in curves.items():
        report.append(f"  [{t}] n={res['shift'][t]['n']}")
        for key, lab in (("common", "共通成分の割合"), ("cos_mean", "平均の向きとの cos"), ("cos_shuf", "shuf のずれとの cos"),
                         ("cos_scale", "×0.25 のずれとの cos"), ("norm_scale", "×0.25 / self の大きさ"),
                         ("resid_self_shuf", "残差 self-shuf cos")):
            report.append(f"    {lab:<18}" + "".join(fmt(cur[key][l]) for l in show))
    # タスク間で、平均のずれの向きが同じか
    ts = list(means)
    if len(ts) >= 2:
        report.append("  タスク間の cos (平均のずれどうし)")
        res["shift"]["cross_task_cos"] = {}
        for i in range(len(ts)):
            for j in range(i + 1, len(ts)):
                v = [None if means[ts[i]][l].norm() < 1e-8 else cos(means[ts[i]][l], means[ts[j]][l]) for l in range(L1)]
                res["shift"]["cross_task_cos"][f"{ts[i]}|{ts[j]}"] = v
                report.append(f"    {ts[i]} vs {ts[j]:<16}" + "".join(fmt(v[l]) for l in show))
    return curves


# ----------------------------------------------------------------------------- 図
def plots(stage_plots, roles, curves, res, tasks, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    files = []
    colors = ["#2a6fdb", "#e0782b", "#2f9e57", "#b0417a", "#7a5bd1"]
    if stage_plots:
        n = len(stage_plots); nc = 4; nr = math.ceil(n / nc)
        fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc, 3.0 * nr), squeeze=False)
        for ax, (name, desc, C, y, used, ratio) in zip(axes.flat, stage_plots):
            for ti, t in enumerate(used):
                m = y == ti
                ax.scatter(C[m, 0], C[m, 1], s=5, alpha=0.6, color=colors[ti % len(colors)], label=t, linewidths=0)
            b = res["stages"][name]["z"]["bacc"]
            ax.set_title(f"{name}\nPC1+2 {100 * sum(ratio):.0f}%  bacc {b:.2f}" if b is not None else name, fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
        for ax in list(axes.flat)[n:]:
            ax.axis("off")
        axes.flat[0].legend(fontsize=7, markerscale=2)
        fig.suptitle("PCA by stage, colored by task (z-scored features)", fontsize=10)
        f = os.path.join(out, "pca_stages.png"); fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(f, dpi=130); plt.close(fig); files.append(f)
    if roles is not None:
        C, r, tt, ratio = roles
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        markers = ["o", "^", "s", "D", "v"]
        for ri, role in enumerate(ROLES):
            for ti, t in enumerate(tasks):
                m = (r == ri) & (tt == ti)
                if m.any():
                    ax.scatter(C[m, 0], C[m, 1], s=7, alpha=0.6, color=colors[ri], marker=markers[ti % len(markers)],
                               label=f"{role} / {t}", linewidths=0)
        ax.set_title(f"memory chunks in the shared space (PC1+2 {100 * sum(ratio):.0f}%)\ncolor = role, marker = task", fontsize=9)
        ax.legend(fontsize=6, markerscale=2, ncol=1); ax.set_xticks([]); ax.set_yticks([])
        f = os.path.join(out, "pca_memory_roles.png"); fig.tight_layout(); fig.savefig(f, dpi=130); plt.close(fig); files.append(f)
    if curves:
        keys = [("common", "common share ||mean d||² / mean ||d||²"), ("cos_shuf", "cos(mean d, mean d_shuf)"),
                ("cos_scale", "cos(mean d, mean d_×0.25)"), ("resid_self_shuf", "residual cos, self vs shuf")]
        fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3.0))
        for ax, (key, lab) in zip(axes, keys):
            for ti, (t, cur) in enumerate(curves.items()):
                v = cur.get(key, [])
                ax.plot(range(len(v)), [float("nan") if a is None else a for a in v], color=colors[ti % len(colors)], label=t, lw=1.5)
            ax.set_title(lab, fontsize=8); ax.set_xlabel("judger layer", fontsize=8); ax.set_ylim(-0.05, 1.05)
            ax.axhline(0, color="gray", lw=0.6, ls=":")
        axes[0].legend(fontsize=7)
        fig.suptitle("how the injection shifts the judger state (d = self − zero, prompt end)", fontsize=10)
        f = os.path.join(out, "shift_by_layer.png"); fig.tight_layout(); fig.savefig(f, dpi=130); plt.close(fig); files.append(f)
    return files


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="gsm8k,mbppplus,arc_challenge")
    ap.add_argument("--prefix", default="abl2")
    ap.add_argument("--seed", default="42")
    ap.add_argument("--max_n", type=int, default=0, help="タスクごとの問題数の上限 (動作確認用。0 = 全部)")
    ap.add_argument("--n_perm", type=int, default=50, help="タスクのプローブの並べ替え検定の回数 (z のみ)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    tasks = [t for t in args.tasks.split(",") if t]
    out = args.out or f"analysis/pca_{args.prefix}_s{args.seed}"
    os.makedirs(out, exist_ok=True)

    per_task, judgers, report = {}, {}, [f"# PCA による探索: prefix={args.prefix} seed={args.seed} tasks={tasks}"]
    for t in tasks:
        print(f"[pca] loading {t} ...", flush=True)
        keys, feats, J = load_task(args.prefix, args.seed, t, args.max_n)
        per_task[t], judgers[t] = dict(feats), dict(J)
        report.append(f"{t}: 問題 {len(keys)}、段階 {len(feats)}、judger の条件 {sorted(J)} "
                      f"({', '.join(f'{c} {len(v)}' for c, v in sorted(J.items()))})")
        if not keys:
            report.append(f"  [注意] probe/{args.prefix}_s{args.seed}_dump/{t}/manifest.jsonl がありません")
    add_judger_stages(per_task, judgers)

    res = {"tasks": tasks, "prefix": args.prefix, "seed": args.seed}
    print("[pca] [1] stages ...", flush=True)
    sp = run_stages(per_task, tasks, args.n_perm, report, res)
    print("[pca] [2] roles ...", flush=True)
    ro = run_roles(per_task, tasks, report, res)
    print("[pca] [3] shift ...", flush=True)
    cu = run_shift(judgers, tasks, report, res)
    files = plots(sp, ro, cu, res, tasks, out)

    with open(os.path.join(out, "report.txt"), "w") as f:
        f.write("\n".join(report) + "\n")
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\n".join(report))
    print(f"\n[pca] wrote {out}/report.txt, results.json" + (f", {len(files)} 枚の図" if files else ""))


if __name__ == "__main__":
    main()
