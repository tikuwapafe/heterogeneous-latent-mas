#!/usr/bin/env python
"""アンカー文(codec の学習と同じ形の文)でも、注入が文によらずほぼ一定かを調べる。

タスクの問題では、注入は問題によらずほぼ同じベクトルだった(GSM8K で問題間のコサイン類似度 0.998〜0.9999)。
それがアンカー文でも起きるかで、原因を切り分ける:
  - アンカー文でも一定        → codec の学習の仕方が原因
  - アンカー文では文ごとに違う → アンカー文とタスクの分布の違いが原因
あわせて、学習の目標そのもの(教師 = 文をテキストで読んだときの最終層・最後のトークンの状態)が
文によってどれだけ違うかも測る。目標がほぼ一定なら、decoder が一定の注入に潰れるのは学習の目標から見て自然。

2 つのモード:
  states (CPU のみ): codec_transfer.py の states.pt に保存済みの U を decoder に通す。GPU 不要。
      CUDA_VISIBLE_DEVICES= python repro/inject_const.py states \
          --states analysis/codec_transfer_padfix/states.pt \
          --ckpt checkpoints/bf16_padfix/codec_smolvlm2_qwen3vl2b_merged.pt \
          --out analysis/inject_const_padfix
  steps (GPU 1 枚): 1 つのモデルについて、文の潜在ベクトル(latent rollout)と教師を 1 回だけ集め、
      複数の codec(学習途中のもの)を差し替えて注入を測る。潜在ベクトルは codec によらないので使い回せる。
      CUDA_VISIBLE_DEVICES=<GPU> VW_PAD_FIX=1 python repro/inject_const.py steps \
          --model Qwen/Qwen3-VL-2B-Thinking \
          --ckpts checkpoints/q2b_long1600/steps/*.pt \
          --texts analysis/codec_transfer/texts.jsonl --groups heldout \
          --train_flags "$TF" --out analysis/inject_const_q2b_long1600

測るもの(どれも文ごとの token 平均のベクトル [N, H] で計算する):
  cos 平均 / 最小 = 文の組のコサイン類似度(自分どうしを除く)。1 に近いほど一定
  変わる割合     = Σ‖x_i − 平均‖² / Σ‖x_i‖²。文によって変わる部分のエネルギーの割合
  PR             = 文の間のばらつきの有効次元数
  CKA(U)        = 注入の文どうしの位置関係が、encoder の出力 U(token 平均)とどれだけ同じか
リポジトリの最上位で実行する(codec_transfer.py と同じ)。出力ファイルが既にあると止まる。
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

ROOT = os.getcwd()
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ----------------------------------------------------------------------------- 指標
def const_stats(X, U=None):
    """X: [N, D](文ごとのベクトル)。文によらず一定かの指標。"""
    X = X.double()
    n = X.shape[0]
    Xn = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    C = Xn @ Xn.T
    off = C[~torch.eye(n, dtype=torch.bool)]
    Xc = X - X.mean(0, keepdim=True)
    var_frac = (Xc.pow(2).sum() / X.pow(2).sum().clamp_min(1e-30)).item()
    ev = torch.linalg.eigvalsh(Xc @ Xc.T).clamp_min(0)
    pr = (ev.sum() ** 2 / (ev ** 2).sum()).item() if ev.sum() > 0 else float("nan")
    out = {"n": n, "cos_mean": off.mean().item(), "cos_min": off.min().item(), "var_frac": var_frac, "pr": pr,
           "norm_mean": X.norm(dim=1).mean().item()}
    if U is not None:
        out["cka_U"] = linear_cka(U, X)
    return out


def linear_cka(X, Y):
    X = X.double() - X.double().mean(0); Y = Y.double() - Y.double().mean(0)
    Kx, Ky = X @ X.T, Y @ Y.T
    return ((Kx * Ky).sum() / (Kx.norm() * Ky.norm()).clamp_min(1e-12)).item()


def fmt_row(label, s):
    cka = f"{s['cka_U']:>7.3f}" if "cka_U" in s else f"{'-':>7}"
    return (f"  {label:<34} {s['n']:>4} {s['cos_mean']:>9.5f} {s['cos_min']:>9.5f} {100 * s['var_frac']:>9.3f} "
            f"{s['pr']:>6.1f} {s['norm_mean']:>9.3g} {cka}")


HEADER = f"  {'対象':<34} {'文数':>4} {'cos平均':>9} {'cos最小':>9} {'変わる%':>9} {'PR':>6} {'ノルム':>9} {'CKA(U)':>7}"


def build_decoder(cfg, H, sd):
    from methods.vision_latent_mas_codec_new import UniversalToVisionDecoder
    dec = UniversalToVisionDecoder(d_univ=cfg["codec_dim"], h_out=H, k_img=cfg["codec_img_tokens"], n_heads=cfg["codec_heads"],
                                   n_layers=cfg["codec_layers"], dropout=cfg["codec_dropout"],
                                   gate_init_bias=cfg["codec_gate_init_bias"]).float()
    dec.load_state_dict(sd, strict=True)
    return dec.eval()


@torch.no_grad()
def inject_mean(dec, U, bs, device="cpu"):
    """VW の評価と同じ gate × delta(clip なし)を作り、token 平均 [N, H] と gate [N] を返す。"""
    dec = dec.to(device)
    outs, gates = [], []
    for s in range(0, U.shape[0], bs):
        delta, gate = dec(U[s:s + bs].float().to(device))
        g = gate.float().view(delta.shape[0], *([1] * (delta.dim() - 1)))
        outs.append((g * delta.float()).mean(1).cpu())
        gates.append(gate.float().view(-1).cpu())
    return torch.cat(outs), torch.cat(gates)


def affine(U, W, b):
    return U.float() @ W.float() + b.float().view(1, 1, -1)


def write_out(out_dir, rep, res):
    with open(os.path.join(out_dir, "report.txt"), "w") as f:
        f.write("\n".join(rep) + "\n")
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\n".join(rep))
    print(f"\n[done] {out_dir}/report.txt, results.json")


def prepare_out(out_dir):
    if os.path.exists(os.path.join(out_dir, "report.txt")):
        sys.exit(f"[error] {out_dir}/report.txt が既にあります(上書きしない)")
    os.makedirs(out_dir, exist_ok=True)


# ----------------------------------------------------------------------------- states モード(CPU)
def run_states(args):
    prepare_out(args.out)
    st = torch.load(args.states, map_location="cpu", weights_only=False)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    names, rows = st["names"], st["rows"]
    groups = [g.strip() for g in args.groups.split(",") if g.strip()] or sorted({r["group"] for r in rows})
    if "align_used" in st:
        Wm = st["align_used"]
        amap = lambda U, n, d: affine(U, Wm[n][d]["W"], Wm[n][d]["b"])
        align_src = "states.pt の align_used(codec_transfer が受け手に渡した写像)"
    else:
        al = ck["align"]
        amap = lambda U, n, d: affine(U, al[d][n]["W"], al[d][n]["b"])
        align_src = "チェックポイントの align"
    rep = [f"# アンカー文で注入が一定か(states モード)", f"states: {args.states}", f"codec: {args.ckpt}",
           f"写像: {align_src}", f"モデル: {names}",
           "条件: self_raw = 受け手 B 自身の U をそのまま B の decoder へ(学習と同じ経路。写像なし)",
           "      self = B の U を out → in で往復させて B の decoder へ(Qwen だけの構成と同じ経路)",
           "      cross = 送り手 A の U を写して B の decoder へ(異種構成の VW と同じ経路)",
           "      teacher = B が文をテキストで読んだ最終層・最後のトークンの状態(学習の目標)",
           "      student(self) = self の注入を受けた B の最終層・最後のトークンの状態",
           "参考(タスクの問題):GSM8K の注入の問題間のコサイン類似度 0.998〜0.9999、問題で変わる部分 0.01〜0.2%"]
    res = {"mode": "states", "states": args.states, "ckpt": args.ckpt, "recv": {}}
    t0 = time.time()
    for B, rec in st["recv"].items():
        A = rec["sender"]
        H = rec["teacher_h"].shape[-1]
        dec = build_decoder(cfg, H, ck["decoders"][B])
        U_A, U_B = st["U"][A].float(), st["U"][B].float()
        U_in = {"self_raw": U_B, "self": amap(amap(U_B, B, "out"), B, "in"), "cross": amap(amap(U_A, A, "out"), B, "in")}
        inj = {}
        for c, U in U_in.items():
            inj[c] = inject_mean(dec, U, args.bs)
            print(f"[states] 受け手 {B} {c} ({time.time() - t0:.0f}s)", flush=True)
        L = rec["teacher_h"].shape[1] - 1
        rep.append(f"\n## 受け手 {B}(送り手 {A})")
        res["recv"][B] = {"sender": A}
        for g in groups:
            ii = torch.tensor([i for i, r in enumerate(rows) if r["group"] == g])
            if len(ii) < 2:
                continue
            rep.append(f"\n### {g}({len(ii)} 文)")
            rep.append(HEADER)
            rg = {}
            for c in U_in:
                Um = U_in[c][ii].mean(1)
                rg[f"U[{c}]"] = const_stats(Um)
                rg[f"inj[{c}]"] = const_stats(inj[c][0][ii], U=Um)
                rg[f"gate[{c}]"] = {"mean": inj[c][1][ii].mean().item(), "std": inj[c][1][ii].std().item()}
            rg["teacher"] = const_stats(rec["teacher_h"][ii, L].float())
            rg["student(self)"] = const_stats(rec["self"]["h"][ii, L].float())
            rg["student(zero)"] = {"note": "zero はどの文でも同じ入力なので一定(基準)"}
            for k, s in rg.items():
                if "cos_mean" in s:
                    rep.append(fmt_row(k, s))
            rep.append("  gate 平均(標準偏差): " + "、".join(f"{c} {rg[f'gate[{c}]']['mean']:.3f} ({rg[f'gate[{c}]']['std']:.3f})" for c in U_in))
            res["recv"][B][g] = rg
    write_out(args.out, rep, res)


# ----------------------------------------------------------------------------- steps モード(GPU)
def load_rows(path, groups, max_n):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows.append({"idx": r.get("idx", len(rows)), "group": r.get("group", "all"), "text": r["text"]})
    if groups:
        rows = [r for r in rows if r["group"] in groups]
    return rows[:max_n] if max_n else rows


def run_steps(args):
    prepare_out(args.out)
    import train_vision_latent_mas_codec_new as T
    from codec_transfer import ModelCtx, training_cfg
    paths = []
    for p in args.ckpts:
        paths += sorted(glob.glob(p)) or [p]
    if not paths:
        sys.exit("[error] codec が見つかりません")
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    rows = load_rows(args.texts, groups, args.max_n)
    texts = [r["text"] for r in rows]
    N = len(texts)
    print(f"[steps] {args.model}: 文 {N}、codec {len(paths)} 個", flush=True)
    cfg = training_cfg(T, [args.model], args.train_flags)
    device = torch.device(args.device)
    ck0 = torch.load(paths[0], map_location="cpu", weights_only=False)
    M = ModelCtx(T, args.model, cfg, ck0, device)
    t0 = time.time()

    # 潜在ベクトルと教師は codec によらないので 1 回だけ(1 文ずつ = padding なし)
    cache = os.path.join(args.out, "latents_teacher.pt")
    lats, teach = [], []
    with torch.no_grad():
        for i, t in enumerate(texts):
            _, ids, mask, _ = M.wrapper.prepare_chat_batch(M.msgs([t]), add_generation_prompt=True)
            _, lat = M.wrapper.generate_latent_batch(ids.to(device), attention_mask=mask.to(device),
                                                     latent_steps=int(cfg.latent_steps), return_latent_embeds=True)
            lats.append(lat.detach().float().cpu().half())
            th, _ = M.teacher([t])
            teach.append(th[:, -1].float())
            if (i + 1) % 10 == 0 or i + 1 == N:
                print(f"[steps]   rollout {i + 1}/{N} ({time.time() - t0:.0f}s)", flush=True)
    lats = torch.cat(lats)                 # [N, steps, H]
    teach = torch.cat(teach)               # [N, H] 最終層
    if args.save_latents:
        torch.save({"rows": rows, "latents": lats, "teacher_last": teach}, cache)

    rep = [f"# アンカー文で注入が一定か(steps モード)", f"モデル: {args.model}(写像なし = self_raw の経路)",
           f"文: {args.texts} の {','.join(groups) or '全部'} {N} 文", "",
           HEADER.replace("対象", "codec / 対象")]
    res = {"mode": "steps", "model": args.model, "n": N, "teacher": const_stats(teach), "ckpts": {}}
    rep.append(fmt_row("teacher(学習の目標)", res["teacher"]))
    # 教師の平均を常に出したときの誤差(学習ログの MSE と比べる目安。定義が同じかは学習スクリプトで確かめる)
    tc = teach.double() - teach.double().mean(0, keepdim=True)
    res["teacher_mean_mse"] = tc.pow(2).mean().item()
    rep.append(f"  教師の平均を常に出したときの MSE(要素あたり)= {res['teacher_mean_mse']:.4g}、"
               f"教師の要素あたりの 2 乗平均 = {teach.double().pow(2).mean().item():.4g}")
    lat_mean = None
    if args.latent_stats:
        # encoder の入力(latent rollout の状態)の時点で、文の違いがどれだけ残っているか
        S = lats.shape[1]
        win = [("lat 全 step 平均", slice(0, S)), ("lat 最初の step", slice(0, 1)),
               ("lat step 0〜63", slice(0, min(64, S))), ("lat 最後の 64 step", slice(max(0, S - 64), S)),
               ("lat 最後の step", slice(S - 1, S))]
        rep.append("")
        rep.append(f"  ― encoder の入力(latent rollout {S} step の状態、step 方向に平均)―")
        res["latents"] = {}
        for name, sl in win:
            X = lats[:, sl].float().mean(1)
            st_ = const_stats(X)
            st_["cka_teacher"] = linear_cka(X, teach)
            res["latents"][name] = st_
            rep.append(fmt_row(name, st_) + f"  CKA(教師) {st_['cka_teacher']:.3f}")
        lat_mean = lats.float().mean(1)
        # rollout の中で文どうしの違いがどう変わるか(64 step ごと)
        prof = []
        for s0 in range(0, S, 64):
            X = lats[:, s0:min(S, s0 + 64)].float().mean(1)
            st_ = const_stats(X)
            prof.append((s0, st_["cos_mean"], st_["var_frac"], st_["pr"]))
        res["latents"]["profile"] = prof
        rep.append("  rollout の位置ごと(64 step の平均):step 開始 / cos 平均 / 変わる% / PR")
        rep.append("    " + "  ".join(f"{a}:{b:.4f}/{100 * c:.2f}/{d:.1f}" for a, b, c, d in prof))
        rep.append("")
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if args.model not in ck["encoders"]:
            print(f"[steps][skip] {p} に {args.model} の codec がない", flush=True)
            continue
        M.enc.load_state_dict(ck["encoders"][args.model], strict=True)
        M.dec.load_state_dict(ck["decoders"][args.model], strict=True)
        M.enc.eval(); M.dec.eval()
        Us = []
        with torch.no_grad():
            for s in range(0, N, args.bs):
                Us.append(M.enc(lats[s:s + args.bs].to(device).float()).float().cpu())
        U = torch.cat(Us)
        im, gate = inject_mean(M.dec, U, args.bs, device)
        Um = U.mean(1)
        step = ck.get("step", os.path.basename(p))
        r = {"step": step, "U": const_stats(Um), "inj": const_stats(im, U=Um),
             "gate_mean": gate.mean().item(), "gate_std": gate.std().item()}
        if lat_mean is not None:
            r["cka_U_lat"] = linear_cka(lat_mean, Um)
            r["cka_U_teacher"] = linear_cka(Um, teach)
        res["ckpts"][p] = r
        tag = f"step {step}" if isinstance(step, int) else str(step)
        rep.append(fmt_row(f"{tag[:22]} U", r["U"]))
        rep.append(fmt_row(f"{tag[:22]} inj", r["inj"]) + f"  gate {r['gate_mean']:.3f}")
        if "cka_U_lat" in r:
            rep.append(f"  {'':<34} CKA(U, lat 全平均) {r['cka_U_lat']:.3f}、CKA(U, 教師) {r['cka_U_teacher']:.3f}")
        print(f"[steps]   {p} ({time.time() - t0:.0f}s)", flush=True)
    write_out(args.out, rep, res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("states", help="states.pt の U を使う(CPU)")
    a.add_argument("--states", required=True)
    a.add_argument("--ckpt", required=True, help="states.pt を作ったときのマージ済み codec")
    a.add_argument("--groups", default="heldout,align,train")
    a.add_argument("--bs", type=int, default=8)
    a.add_argument("--out", required=True)
    b = sub.add_parser("steps", help="途中の codec を差し替えて測る(GPU)")
    b.add_argument("--model", required=True)
    b.add_argument("--ckpts", nargs="+", required=True, help="codec のファイル(glob 可)。マージ済みでも 1 モデル分でもよい")
    b.add_argument("--texts", default="analysis/codec_transfer/texts.jsonl")
    b.add_argument("--groups", default="heldout")
    b.add_argument("--max_n", type=int, default=0)
    b.add_argument("--train_flags", default="")
    b.add_argument("--device", default="cuda:0")
    b.add_argument("--bs", type=int, default=4, help="encoder・decoder のバッチ(rollout は常に 1 文ずつ)")
    b.add_argument("--save_latents", type=int, default=0, help="1 なら潜在ベクトルと教師を保存(150 文で約 0.6 GB)")
    b.add_argument("--latent_stats", type=int, default=1, help="1 なら encoder の入力(rollout の状態)の統計も出す")
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    run_states(args) if args.mode == "states" else run_steps(args)


if __name__ == "__main__":
    main()
