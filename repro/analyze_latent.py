#!/usr/bin/env python
"""潜在情報の分析: ① 載っているか / ② 運ばれているか / ③ 使われているか (GPU 不要)。

    python repro/analyze_latent.py --task gsm8k                       # 2B ペア (seed 42) の既定の場所を読む
    python repro/analyze_latent.py --task mbppplus
    python repro/analyze_latent.py --task gsm8k --prefix abl4b --preds_prefix abl4b   # 4B ペア

読むもの (--prefix / --seed / --task から決まる):
  probe/<prefix>_s<seed>_dump/<task>/          送り手の潜在表現 (rollout 前後の全層、各ステップ)、注入、logit lens
  probe/<prefix>_s<seed>_{self,shuf,scale0.25,shufscale0.25}/<task>/, probe/<prefix>_zero/<task>/
                                                judger の内部状態と最初のトークンの logits
  mem/<prefix>_s<seed>_<task>/                  judger に渡る memory (共通空間)
  repro_runs/<preds_prefix>_zero/..._<task>/preds.jsonl, ..._self/...  正解と正誤 (ラベル)

出力 (--out、既定 analysis/<prefix>_s<seed>_<task>/):
  report.txt    結果の表
  results.json  すべての数値
  *.png         層ごとの曲線 (matplotlib があれば)

① 載っているか: 各段階の表現から、ラベルを線形プローブ (PCA + ridge、層化 5 分割の交差検証) で予測する。
   指標は balanced accuracy (2 値なら偶然 0.5、4 値なら 0.25)。ラベルを並べ替えた帰無分布の 95% 点も出す。
   比較の基準は「受け手が問題文だけを読んだ状態」= zero 条件の judger の内部状態。
② 運ばれているか: 同じプローブを、送り手の rollout 前 → rollout 後 → memory → 注入 → judger の順に当てる。
③ 使われているか: judger の最初のトークンの分布の KL と、各層の内部状態の距離を、
   self と shuffle (中身の違い) / self と zero (注入の有無) で比べる。
   さらに「donor の転移」: self で学習したプローブを shuffle に当て、予測が自分の問題のラベルと
   memory をくれた問題 (donor) のラベルのどちらに寄るかを見る。donor 側が偶然より高ければ、
   judger は memory の中身を使っている。
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict

import torch

VW = "vision_latent_mas_codec_new"
ROLES = ["planner", "critic", "refiner"]


# ----------------------------------------------------------------------------- データの読み込み
def qkey(q):
    return hashlib.sha1(q.encode("utf-8")).hexdigest()[:16]


def load_preds(path):
    rows = {}
    if not os.path.exists(path):
        return rows
    for line in open(path):
        line = line.strip()
        if line:
            r = json.loads(line)
            rows[qkey(r.get("question", ""))] = r
    return rows


def manifest_keys(d):
    p = os.path.join(d, "manifest.jsonl")
    if not os.path.exists(p):
        return []
    return list(dict.fromkeys(json.loads(l)["key"] for l in open(p)))


def tload(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def parse_number(s):
    s = str(s).replace(",", "").strip()
    m = re.search(r"-?\d+(\.\d+)?", s)
    return float(m.group(0)) if m else None


def make_labels(task, zero_preds, self_preds, keys):
    """ラベル: {名前: {key: int}}。問題文から読めるもの (難しさ) と、答えそのものに関わるものを分ける。"""
    labels = defaultdict(dict)
    for k in keys:
        z, s = zero_preds.get(k), self_preds.get(k)
        if z is not None:
            labels["zero_ok"][k] = int(bool(z.get("ok")))
        if s is not None:
            labels["self_ok"][k] = int(bool(s.get("ok")))
        if task == "gsm8k" and z is not None:
            v = parse_number(z.get("gold"))
            if v is not None:
                digits = len(str(int(abs(v)))) if abs(v) >= 1 else 1
                labels["ans_digits"][k] = min(digits, 4) - 1          # 1 桁 / 2 桁 / 3 桁 / 4 桁以上
                labels["ans_parity"][k] = int(abs(int(v)) % 2)          # 偶奇 (問題文からは直接読めない)
    return labels


# ----------------------------------------------------------------------------- 線形プローブ
def _strat_folds(y, k, seed):
    g = torch.Generator().manual_seed(seed)
    folds = [[] for _ in range(k)]
    for c in torch.unique(y).tolist():
        idx = torch.nonzero(y == c).flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        for i, j in enumerate(idx.tolist()):
            folds[i % k].append(j)
    return [torch.tensor(sorted(f), dtype=torch.long) for f in folds]


def _fit_predict_multi(Xtr, ytr, Xte, n_cls, alphas, pca_dim):
    """標準化 → PCA (学習側で求める) → ridge (one-hot に対する最小二乗)。alpha ごとの予測を返す。"""
    Xtr, Xte = Xtr.double(), Xte.double()
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    q = min(pca_dim, A.shape[0] - 1, A.shape[1])
    if A.shape[1] > A.shape[0]:   # n < d のときは グラム行列の固有分解が速い
        evals, U = torch.linalg.eigh(A @ A.T)
        U = U[:, -q:]
        P = A.T @ U / evals[-q:].clamp_min(1e-12).sqrt()
    else:
        _, _, V = torch.linalg.svd(A, full_matrices=False)
        P = V[:q].T
    Za, Zb = A @ P, B @ P
    Za = torch.cat([Za, torch.ones(len(Za), 1, dtype=Za.dtype)], 1)
    Zb = torch.cat([Zb, torch.ones(len(Zb), 1, dtype=Zb.dtype)], 1)
    Y = torch.nn.functional.one_hot(ytr, n_cls).to(Za.dtype) * 2 - 1
    G, R = Za.T @ Za, Za.T @ Y
    out = []
    for alpha in alphas:
        reg = alpha * torch.eye(Za.shape[1], dtype=Za.dtype); reg[-1, -1] = 0
        out.append((Zb @ torch.linalg.solve(G + reg, R)).argmax(1))
    return out


def _fit_predict(Xtr, ytr, Xte, n_cls, alpha, pca_dim):
    return _fit_predict_multi(Xtr, ytr, Xte, n_cls, [alpha], pca_dim)[0]


def balanced_acc(pred, y, n_cls):
    accs = [((pred == c) & (y == c)).sum().item() / max((y == c).sum().item(), 1) for c in range(n_cls) if (y == c).any()]
    return sum(accs) / len(accs)


def probe(X, y, n_cls=None, k=5, seed=0, alphas=(1.0, 10.0, 100.0, 1000.0), pca_dim=32, n_perm=0, return_model=False):
    """層化 k 分割の交差検証での balanced accuracy。alpha は学習側の内側 3 分割で選ぶ。"""
    X = X.double(); y = y.long()
    n_cls = n_cls or int(y.max()) + 1
    if len(torch.unique(y)) < 2 or min((y == c).sum().item() for c in torch.unique(y)) < k:
        return None

    def cv(yv, s):
        folds = _strat_folds(yv, k, s)
        pred = torch.empty_like(yv)
        for f in folds:
            tr = torch.ones(len(yv), dtype=torch.bool); tr[f] = False
            Xtr, ytr = X[tr], yv[tr]
            inner = _strat_folds(ytr, 3, s + 1)
            sc = [0.0] * len(alphas)
            for g in inner:
                itr = torch.ones(len(ytr), dtype=torch.bool); itr[g] = False
                for i, p in enumerate(_fit_predict_multi(Xtr[itr], ytr[itr], Xtr[g], n_cls, alphas, pca_dim)):
                    sc[i] += balanced_acc(p, ytr[g], n_cls)
            best_a = alphas[max(range(len(alphas)), key=lambda i: sc[i])]
            pred[f] = _fit_predict(Xtr, ytr, X[f], n_cls, best_a, pca_dim)
        return balanced_acc(pred, yv, n_cls)

    acc = cv(y, seed)
    out = {"bacc": acc, "n": len(y), "chance": 1.0 / n_cls}
    if n_perm:
        g = torch.Generator().manual_seed(seed + 99)
        null = sorted(cv(y[torch.randperm(len(y), generator=g)], seed) for _ in range(n_perm))
        out["null95"] = null[int(0.95 * (len(null) - 1))]
        out["p_perm"] = (1 + sum(v >= acc for v in null)) / (1 + len(null))
    return out


# ----------------------------------------------------------------------------- 特徴の集め方
def collect_dump(dump_dir, keys):
    """送り手: 役割ごとに rollout 前 (ステップ 0) / 後 (ステップ T) の全層、潜在ベクトルの平均。注入の差分の平均。"""
    feats = defaultdict(dict)
    lens = defaultdict(dict)
    for k in keys:
        p = os.path.join(dump_dir, f"{k}.pt")
        if not os.path.exists(p):
            continue
        r = tload(p)
        for role, e in r["senders"].items():
            if "layer_hidden" in e:
                steps = e["layer_steps"]
                lh = e["layer_hidden"].float()                 # [len(steps), L+1, H]
                feats[f"{role}.pre"][k] = lh[steps.index(0)]
                feats[f"{role}.post"][k] = lh[-1]
            if "latents" in e:
                feats[f"{role}.lat_mean"][k] = e["latents"].float().mean(0)
                feats[f"{role}.lat_last"][k] = e["latents"][-1].float()
            if "lens_ids" in e:
                lens[role][k] = (e["model"], e["lens_ids"].long())
        for role, e in r["injections"].items():
            if e.get("delta") is not None:
                feats[f"inject.{role}"][k] = (e["delta"].float() * (e["gate"] or 0.0) * e.get("scale", 1.0)).mean(0)
    return feats, lens


def collect_mem(mem_dir, keys):
    feats = defaultdict(dict)
    for k in keys:
        p = os.path.join(mem_dir, f"{k}.pt")
        if not os.path.exists(p):
            continue
        chunks = tload(p)
        for i, c in enumerate(chunks):
            feats[f"memory.{ROLES[i] if i < 3 else i}"][k] = c.float().reshape(-1, c.shape[-1]).mean(0)
        feats["memory.all"][k] = torch.cat([c.float().reshape(-1, c.shape[-1]).mean(0) for c in chunks])
    return feats


def collect_judger(cond_dirs, keys):
    """judger: 条件ごとに プロンプト末尾の全層 [L+1, H]、画像位置の平均の全層、最初のトークンの log 確率、donor。"""
    out = {}
    for cond, d in cond_dirs.items():
        if not os.path.isdir(d):
            continue
        rec = {"last": {}, "img": {}, "logp": {}, "donor": {}, "inject": {}}
        for k in keys:
            p = os.path.join(d, f"{k}.pt")
            if not os.path.exists(p):
                continue
            r = tload(p)
            j = r.get("judger")
            if not j:
                continue
            rec["last"][k] = j["hidden_last"].float()
            if "hidden_img_mean" in j:
                rec["img"][k] = j["hidden_img_mean"].float()
            rec["logp"][k] = torch.log_softmax(j["first_logits"].float(), -1)
            rec["donor"][k] = r["ctx"].get("donor", k)
            e = r["injections"].get("judger")
            if e and e.get("delta") is not None:
                rec["inject"][k] = (e["delta"].float() * (e["gate"] or 0.0) * e.get("scale", 1.0)).mean(0)
        out[cond] = rec
    return out


def stack(fdict, keys):
    ks = [k for k in keys if k in fdict]
    return ks, (torch.stack([fdict[k] for k in ks]) if ks else None)


# ----------------------------------------------------------------------------- 分析本体
def run_presence(feats, judger, labels, keys, n_perm, report, res, layer_null=0):
    """① / ②: 各段階の表現からラベルを予測する。"""
    stages = []
    for role in ROLES:
        for name in (f"{role}.pre", f"{role}.post"):
            if name in feats:
                stages.append((name, "layers"))
        for name in (f"{role}.lat_mean",):
            if name in feats:
                stages.append((name, "vec"))
    for name in ["memory.planner", "memory.critic", "memory.refiner", "memory.all", "inject.critic", "inject.refiner"]:
        if name in feats:
            stages.append((name, "vec"))
    jstages = [(f"judger.{c}.last", c) for c in ("zero", "self", "shuf") if c in judger]

    res["presence"] = {}
    report.append("\n## ① ② 載っているか・運ばれているか (balanced accuracy、5 分割交差検証)")
    report.append("各セルは「最良の層での値 (層番号)」。層を持たない段階は 1 つの値。null95 = ラベルを並べ替えたときの 95% 点")
    report.append("層を持つ段階の null95 は、" + ("並べ替えるたびに最良の層を選び直した厳密な値 (--layer_null)" if layer_null else
                  "最良の層だけで並べ替えた値。層を選んだ分だけ bacc は高めに出るので、厳密には --layer_null を使う"))
    for lname, lab in labels.items():
        ks_lab = [k for k in keys if k in lab]
        y_all = {k: lab[k] for k in ks_lab}
        n_cls = max(y_all.values()) + 1 if y_all else 2
        counts = torch.bincount(torch.tensor(list(y_all.values())), minlength=n_cls).tolist() if y_all else []
        report.append(f"\n### ラベル: {lname}  (n={len(ks_lab)}, クラスの数={n_cls}, 偶然={1/n_cls:.2f}, 内訳={counts})")
        rows, curves = [], {}

        def do(name, X, ks):
            y = torch.tensor([y_all[k] for k in ks])
            return probe(X, y, n_cls=n_cls)

        for name, kind in stages + [(n, "judger") for n, _ in jstages]:
            if kind == "judger":
                cond = name.split(".")[1]
                ks, X = stack(judger[cond]["last"], ks_lab)
            else:
                ks, X = stack(feats[name], ks_lab)
            if X is None or len(ks) < 20:
                continue
            if kind in ("layers", "judger"):
                per_layer = []
                for l in range(X.shape[1]):
                    r = do(name, X[:, l], ks)
                    per_layer.append(None if r is None else r["bacc"])
                valid = [(v, l) for l, v in enumerate(per_layer) if v is not None]
                if not valid:
                    continue
                best, bl = max(valid)
                y = torch.tensor([y_all[k] for k in ks])
                if layer_null:
                    # 厳密な帰無分布: ラベルを並べ替えるたびに、全層で測って最良の層の値を取る
                    g = torch.Generator().manual_seed(123)
                    null = []
                    for _ in range(layer_null):
                        yp = y[torch.randperm(len(y), generator=g)]
                        vals = [probe(X[:, l], yp, n_cls=n_cls) for l in range(X.shape[1])]
                        null.append(max(v["bacc"] for v in vals if v))
                    null.sort()
                    n95, pp = null[int(0.95 * (len(null) - 1))], (1 + sum(v >= best for v in null)) / (1 + len(null))
                else:
                    rb = probe(X[:, bl].double(), y, n_cls=n_cls, n_perm=n_perm)
                    n95, pp = (rb.get("null95"), rb.get("p_perm")) if rb else (None, None)
                curves[name] = per_layer
                rows.append((name, best, bl, n95, pp))
            else:
                r = probe(X, torch.tensor([y_all[k] for k in ks]), n_cls=n_cls, n_perm=n_perm)
                if r is None:
                    continue
                rows.append((name, r["bacc"], None, r.get("null95"), r.get("p_perm")))
        report.append(f"  {'段階':<26} {'bacc':>6} {'層':>4} {'null95':>7} {'p_perm':>7}")
        for name, b, l, n95, pp in rows:
            report.append(f"  {name:<26} {b:>6.3f} {('' if l is None else l):>4} "
                          f"{(f'{n95:.3f}' if n95 is not None else '-'):>7} {(f'{pp:.3f}' if pp is not None else '-'):>7}")
        res["presence"][lname] = {"rows": [dict(stage=a, bacc=b, layer=c, null95=d, p_perm=e) for a, b, c, d, e in rows],
                                  "curves": curves, "n_cls": n_cls}


def kl(p_log, q_log):
    return (p_log.exp() * (p_log - q_log)).sum().item()


def run_usage(judger, keys, labels, zero_preds, self_preds, report, res):
    """③: judger が中身に反応しているか。"""
    res["usage"] = {}
    report.append("\n## ③ 使われているか")
    if "self" not in judger:
        report.append("  self 条件の judger のデータがありません")
        return
    S = judger["self"]
    conds = [c for c in ("shuf", "zero", "scale0.25", "shufscale0.25") if c in judger]

    # 最初のトークンの分布
    report.append("\n### 最初のトークンの分布: KL(self || 条件) の中央値 [25%, 75%] と、最も確率の高いトークンの一致率")
    kls = {}
    for c in conds:
        ks = [k for k in keys if k in S["logp"] and k in judger[c]["logp"]]
        v = sorted(kl(S["logp"][k], judger[c]["logp"][k]) for k in ks)
        top1 = sum(int(S["logp"][k].argmax() == judger[c]["logp"][k].argmax()) for k in ks) / max(len(ks), 1)
        if v:
            q = lambda a: v[min(len(v) - 1, int(a * (len(v) - 1)))]
            kls[c] = {k: kl(S["logp"][k], judger[c]["logp"][k]) for k in ks}
            report.append(f"  self vs {c:<14} n={len(v):>3}  KL={q(.5):.4f} [{q(.25):.4f}, {q(.75):.4f}]  top1一致={top1:.3f}")
            res["usage"][f"kl_{c}"] = {"median": q(.5), "q25": q(.25), "q75": q(.75), "top1_agree": top1, "n": len(v)}
    if "shuf" in kls and "zero" in kls:
        ks = [k for k in kls["shuf"] if k in kls["zero"]]
        ratio = sorted(kls["shuf"][k] / max(kls["zero"][k], 1e-12) for k in ks)
        med = ratio[len(ratio) // 2]
        report.append(f"  中身への感度 = KL(self||shuf) / KL(self||zero) の中央値: {med:.3f}"
                      "   (0 に近い = 中身ではなく注入の有無だけに反応、1 に近い = 中身の違いが注入の有無と同じくらい効く)")
        res["usage"]["content_sensitivity_kl"] = med

    # 各層の内部状態の距離
    report.append("\n### プロンプト末尾の内部状態: 層ごとの (1 - コサイン類似度) の平均。比 = shuf / zero")
    dist = {}
    for c in conds:
        ks = [k for k in keys if k in S["last"] and k in judger[c]["last"]]
        if not ks:
            continue
        A = torch.stack([S["last"][k] for k in ks]); B = torch.stack([judger[c]["last"][k] for k in ks])
        dist[c] = (1 - torch.nn.functional.cosine_similarity(A.double(), B.double(), dim=-1)).clamp_min(0).mean(0)   # [L+1]
    if dist:
        L = len(next(iter(dist.values())))
        show = sorted({0, L // 4, L // 2, (3 * L) // 4, L - 1})
        report.append("  層            " + "  ".join(f"{l:>7}" for l in show))
        for c, d in dist.items():
            report.append(f"  {c:<14}" + "  ".join(f"{d[l].item():>7.4f}" for l in show))
        if "shuf" in dist and "zero" in dist:
            cells = []
            for l in show:
                z = dist["zero"][l].item()
                cells.append(f"{dist['shuf'][l].item() / z:>7.3f}" if z > 1e-4 else f"{'-':>7}")
            report.append(f"  {'比 (shuf/zero)':<14}" + "  ".join(cells) + "   (zero との距離が 1e-4 以下の層は '-')")
        res["usage"]["layer_dist"] = {c: d.tolist() for c, d in dist.items()}

    # donor の転移
    if "shuf" in judger:
        report.append("\n### donor の転移: self で学習したプローブを shuffle に当てる (5 分割、問題で分ける)")
        report.append("  own = 自分の問題のラベルとの一致、donor = memory をくれた問題のラベルとの一致 (どちらも balanced accuracy)")
        res["usage"]["donor_transfer"] = {}
        Sh = judger["shuf"]
        for lname, lab in labels.items():
            ks = [k for k in keys if k in lab and k in S["last"] and k in Sh["last"] and Sh["donor"].get(k) in lab]
            if len(ks) < 40:
                continue
            y_own = torch.tensor([lab[k] for k in ks]); y_don = torch.tensor([lab[Sh["donor"][k]] for k in ks])
            n_cls = int(max(y_own.max(), y_don.max())) + 1
            Xs = torch.stack([S["last"][k] for k in ks]); Xh = torch.stack([Sh["last"][k] for k in ks])
            # 層は self での交差検証が最良のもの
            best = None
            for l in range(Xs.shape[1]):
                r = probe(Xs[:, l], y_own, n_cls=n_cls)
                if r and (best is None or r["bacc"] > best[0]):
                    best = (r["bacc"], l)
            if best is None:
                continue
            l = best[1]
            folds = _strat_folds(y_own, 5, 0)
            pred = torch.empty_like(y_own)
            for f in folds:
                tr = torch.ones(len(ks), dtype=torch.bool); tr[f] = False
                pred[f] = _fit_predict(Xs[tr, l].double(), y_own[tr], Xh[f, l].double(), n_cls, 100.0, 32)
            own, don = balanced_acc(pred, y_own, n_cls), balanced_acc(pred, y_don, n_cls)
            # donor 側の偶然の水準: donor を別の並べ替えにしたときの一致
            g = torch.Generator().manual_seed(7)
            null = sorted(balanced_acc(pred, y_don[torch.randperm(len(ks), generator=g)], n_cls) for _ in range(200))
            n95 = null[int(0.95 * 199)]
            report.append(f"  {lname:<12} 層={l:<3} self での精度={best[0]:.3f}  shuffle: own={own:.3f}  donor={don:.3f}  (donor の null95={n95:.3f})")
            res["usage"]["donor_transfer"][lname] = {"layer": l, "self_cv": best[0], "own": own, "donor": don, "donor_null95": n95}

    # 精度との結び付き
    if "zero" in kls:
        report.append("\n### 精度との結び付き: self と zero で正誤が変わった問題は、KL(self||zero) が大きいか")
        ks = [k for k in kls["zero"] if k in zero_preds and k in self_preds]
        ch = [kls["zero"][k] for k in ks if bool(zero_preds[k].get("ok")) != bool(self_preds[k].get("ok"))]
        un = [kls["zero"][k] for k in ks if bool(zero_preds[k].get("ok")) == bool(self_preds[k].get("ok"))]
        if ch and un:
            auc = sum((a > b) + 0.5 * (a == b) for a in ch for b in un) / (len(ch) * len(un))
            md = lambda v: sorted(v)[len(v) // 2]
            report.append(f"  正誤が変わった {len(ch)} 問の KL 中央値={md(ch):.4f}、変わらない {len(un)} 問={md(un):.4f}、AUC={auc:.3f} (0.5 = 無関係)")
            res["usage"]["kl_vs_flip"] = {"n_changed": len(ch), "n_same": len(un), "auc": auc}


def run_lens(lens, labels_gold, report, res, max_problems=None):
    """GSM8K: 送り手の logit lens の上位トークンに、正解の数字が出てくるか。対照は別の問題の正解。"""
    if not lens or not labels_gold:
        return
    try:
        from transformers import AutoTokenizer
    except Exception as e:
        report.append(f"\n## logit lens: transformers が読めないので省略 ({e})")
        return
    report.append("\n## logit lens: 送り手の各ステップの上位 10 トークンに、正解の数字 (最初のトークン) が出るか")
    report.append("  hit = 1 回でも出た問題の割合、steps = 出たステップの割合の平均。対照 = 別の問題の正解で同じことをしたもの")
    res["lens"] = {}
    toks = {}
    for role, d in lens.items():
        ks = [k for k in d if k in labels_gold]
        if max_problems:
            ks = ks[:max_problems]
        if len(ks) < 10:
            continue
        model = d[ks[0]][0]
        if model not in toks:
            try:
                toks[model] = AutoTokenizer.from_pretrained(model)
            except Exception as e:
                report.append(f"  {role}: tokenizer {model} を読めませんでした ({e})")
                continue
        tok = toks[model]

        def cand(ans):
            ids = set()
            for s in (ans, " " + ans):
                t = tok.encode(s, add_special_tokens=False)
                if t:
                    ids.add(t[0])
            return ids

        def score(pairs):
            hits, steps = 0, 0.0
            for k, ans in pairs:
                ids = d[k][1]
                c = torch.tensor(sorted(cand(ans)))
                m = torch.isin(ids, c).any(1)
                hits += int(m.any()); steps += m.float().mean().item()
            return hits / len(pairs), steps / len(pairs)

        own = [(k, labels_gold[k]) for k in ks]
        other = [(k, labels_gold[ks[(i + 1) % len(ks)]]) for i, k in enumerate(ks)]
        h1, s1 = score(own); h0, s0 = score(other)
        report.append(f"  {role:<8} 正解: hit={h1:.3f} steps={s1:.4f}   対照: hit={h0:.3f} steps={s0:.4f}   (n={len(ks)})")
        res["lens"][role] = {"own_hit": h1, "own_steps": s1, "ctrl_hit": h0, "ctrl_steps": s0, "n": len(ks)}


def plot(res, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    files = []
    for lname, r in res.get("presence", {}).items():
        if not r["curves"]:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        for name, v in r["curves"].items():
            xs = [i / max(len(v) - 1, 1) for i in range(len(v))]
            ax.plot(xs, [float("nan") if a is None else a for a in v], label=name, lw=1.5)
        ax.axhline(1 / r["n_cls"], color="gray", ls=":", lw=1)
        ax.set_xlabel("relative layer depth (0 = embedding, 1 = last layer)"); ax.set_ylabel("balanced accuracy (CV)")
        ax.set_title(f"linear probe for '{lname}' by layer (dotted = chance)"); ax.legend(fontsize=7, ncol=2)
        f = os.path.join(out, f"presence_{lname}.png"); fig.tight_layout(); fig.savefig(f, dpi=120); plt.close(fig)
        files.append(f)
    if "layer_dist" in res.get("usage", {}):
        fig, ax = plt.subplots(figsize=(7, 4))
        for c, v in res["usage"]["layer_dist"].items():
            ax.plot(range(len(v)), v, label=f"self vs {c}")
        ax.set_xlabel("judger layer"); ax.set_ylabel("mean (1 - cosine) at prompt end"); ax.set_yscale("log"); ax.legend()
        ax.set_title("judger state: distance from the self condition")
        f = os.path.join(out, "usage_layer_dist.png"); fig.tight_layout(); fig.savefig(f, dpi=120); plt.close(fig)
        files.append(f)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--prefix", default="abl2", help="probe/ と mem/ の接頭辞 (2B は abl2、4B は abl4b)")
    ap.add_argument("--preds_prefix", default="abl", help="正誤を読む repro_runs/ の接頭辞 (2B は生成ありの abl)")
    ap.add_argument("--seed", default="42")
    ap.add_argument("--out", default="")
    ap.add_argument("--n_perm", type=int, default=50, help="並べ替え検定の回数 (最良の層だけに行う)")
    ap.add_argument("--layer_null", type=int, default=0,
                    help="層を持つ段階で、最良の層の選び直しまで含めた並べ替え検定の回数 (例: 20。時間は層数 x 回数 倍)")
    ap.add_argument("--no_lens", action="store_true")
    args = ap.parse_args()

    t, p, s = args.task, args.prefix, args.seed
    dump = f"probe/{p}_s{s}_dump/{t}"
    conds = {c: f"probe/{p}_s{s}_{c}/{t}" for c in ("self", "shuf", "scale0.25", "shufscale0.25")}
    conds["zero"] = f"probe/{p}_zero/{t}"
    mem = f"mem/{p}_s{s}_{t}"
    pz = load_preds(f"repro_runs/{args.preds_prefix}_zero/{VW}_{t}/preds.jsonl")
    ps = load_preds(f"repro_runs/{args.preds_prefix}_s{s}_self/{VW}_{t}/preds.jsonl")
    out = args.out or f"analysis/{p}_s{s}_{t}"
    os.makedirs(out, exist_ok=True)

    keys = manifest_keys(dump) or manifest_keys(conds["self"])
    report = [f"# 潜在情報の分析: task={t} prefix={p} seed={s}",
              f"問題数={len(keys)}  正誤ラベル: zero {len(pz)} 問 / self {len(ps)} 問  (repro_runs/{args.preds_prefix}_*)"]
    if not keys:
        sys.exit(f"probe が見つかりません: {dump}")
    if not pz:
        report.append(f"[注意] 正誤ラベルがありません: repro_runs/{args.preds_prefix}_zero/{VW}_{t}/preds.jsonl")

    print("[analyze] loading sender dump ...", flush=True)
    feats, lens = collect_dump(dump, keys)
    print("[analyze] loading memory ...", flush=True)
    feats.update(collect_mem(mem, keys))
    print("[analyze] loading judger probes ...", flush=True)
    judger = collect_judger(conds, keys)
    report.append("読めた段階: " + ", ".join(sorted(feats)) + " / judger: " + ", ".join(sorted(judger)))

    labels = make_labels(t, pz, ps, keys)
    res = {"task": t, "prefix": p, "seed": s, "n": len(keys)}
    print("[analyze] probes (① ②) ...", flush=True)
    run_presence(feats, judger, labels, keys, args.n_perm, report, res, layer_null=args.layer_null)
    print("[analyze] usage (③) ...", flush=True)
    run_usage(judger, keys, labels, pz, ps, report, res)
    if t == "gsm8k" and not args.no_lens:
        print("[analyze] logit lens ...", flush=True)
        gold = {k: str(int(parse_number(pz[k]["gold"]))) for k in keys if k in pz and parse_number(pz[k].get("gold")) is not None}
        run_lens(lens, gold, report, res)

    files = plot(res, out)
    with open(os.path.join(out, "report.txt"), "w") as f:
        f.write("\n".join(report) + "\n")
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\n".join(report))
    print(f"\n[analyze] wrote {out}/report.txt, results.json" + (f", {len(files)} 枚の図" if files else ""))


if __name__ == "__main__":
    main()
