#!/usr/bin/env python3
"""
merge済み codec の alignment (ridge affine map) の質を診断し、必要なら作り直す。
heterogeneous-latent-mas (VW 再現フォルダ) の直下に置いて実行する。

やること:
  1. merge と同じ anchor サブセット (seed 42 で 300 件) と、held-out 用の GSM8K test 問題文で
     各モデルの Encoder 出力 U を集める (結果は --cache_dir にキャッシュ)
  2. 保存済み alignment の R^2 を in-sample / held-out で評価
     (単方向 out/in と、推論で実際に通る合成経路 Smol->ref->Qwen, Qwen->ref->Smol)
  3. ridge を振って float64 で再 fit し、R^2 と係数ノルムを表示
  4. --save_ridge を指定すると、alignment だけ差し替えた merged ckpt を保存
     (ref モデルは厳密な恒等写像にする)

例:
  CUDA_VISIBLE_DEVICES=1 python diag_alignment_repro.py \
    --merged_path checkpoints/bf16/codec_smolvlm2_qwen3vl2b_merged.pt \
    --anchors data/vision_codec_anchor_text/mixed_cose_ocr_prm800k.jsonl \
    2>&1 | tee logs/diag_alignment_$(date +%Y%m%d_%H%M%S).log
"""
from __future__ import annotations

import argparse
import copy
import os
import random
from typing import Dict, List, Tuple

import torch

from data import load_gsm8k
from merge_vision_codec_checkpoints import _build_merge_namespace
from models import ModelWrapper
from train_vision_latent_mas_codec_new import _collect_anchor_U, _load_anchor_texts


# ---------------------------------------------------------------- ridge / 評価 (float64)

def ridge_fit64(X: torch.Tensor, Y: torch.Tensor, lam: float) -> Tuple[torch.Tensor, torch.Tensor]:
    X = X.double()
    Y = Y.double()
    Xm = X.mean(0, keepdim=True)
    Ym = Y.mean(0, keepdim=True)
    X0 = X - Xm
    Y0 = Y - Ym
    XtX = X0.T @ X0
    D = XtX.shape[0]
    W = torch.linalg.solve(XtX + float(lam) * torch.eye(D, dtype=XtX.dtype), X0.T @ Y0)
    b = (Ym - Xm @ W).squeeze(0)
    return W, b


def apply(X: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return X.double() @ W.double() + b.double().unsqueeze(0)


def r2(P: torch.Tensor, Y: torch.Tensor) -> float:
    Y = Y.double()
    sse = ((P.double() - Y) ** 2).sum()
    sst = ((Y - Y.mean(0, keepdim=True)) ** 2).sum()
    return float(1.0 - sse / sst.clamp_min(1e-30))


def cos_mean(P: torch.Tensor, Y: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(P.double(), Y.double(), dim=1).mean())


# ---------------------------------------------------------------- U 収集

def lookup_sd(sd_map, name: str, idx: int):
    if isinstance(sd_map, dict):
        if name in sd_map:
            return sd_map[name]
        if idx in sd_map:
            return sd_map[idx]
        if str(idx) in sd_map:
            return sd_map[str(idx)]
    if isinstance(sd_map, (list, tuple)) and idx < len(sd_map):
        return sd_map[idx]
    raise KeyError(f"encoder state_dict not found for {name} (idx={idx})")


def collect_U(name: str, enc_sd, texts: List[str], cfg, device: torch.device, cache_path: str) -> torch.Tensor:
    if os.path.exists(cache_path):
        print(f"[cache] load {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu")
    print(f"[collect] {name}: {len(texts)} texts -> {cache_path}", flush=True)
    wrapper = ModelWrapper(name, device, use_vllm=False, args=cfg)
    try:
        U = _collect_anchor_U(wrapper=wrapper, enc_sd=enc_sd, anchor_texts=texts, cfg=cfg)
    finally:
        del wrapper
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    U = U.float().cpu()
    torch.save(U, cache_path)
    return U


def flat(U: torch.Tensor, D: int) -> torch.Tensor:
    return U.reshape(-1, D)


# ---------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--merged_path", required=True)
    p.add_argument("--anchors", required=True, help="merge で使った anchor jsonl")
    p.add_argument("--align_max_anchors", type=int, default=300)
    p.add_argument("--align_seed", type=int, default=42)
    p.add_argument("--n_heldout", type=int, default=50, help="GSM8K test 先頭 N 問を held-out に使う")
    p.add_argument("--latent_steps", type=int, default=1024)
    p.add_argument("--align_batch_size", type=int, default=2)
    p.add_argument("--latent_space_realign", type=int, default=0, help="merge/評価と揃える (再現では 0)")
    p.add_argument("--cache_dir", default="diag_cache")
    p.add_argument("--ridges", default="1e-3,1e-1,1,10,100,1e3,1e4,1e5")
    p.add_argument("--save_ridge", type=float, default=None, help="指定するとこの ridge で alignment を作り直して保存")
    p.add_argument("--save_path", default="", help="既定: <merged_path>_ridge<値>.pt")
    args = p.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    ck = torch.load(args.merged_path, map_location="cpu", weights_only=False)
    models: List[str] = list(ck["models"])
    align = ck["align"]
    ref_name: str = align["ref_model_name"]
    D = int(ck["config"]["codec_dim"])
    others = [m for m in models if m != ref_name]
    if len(others) != 1:
        raise RuntimeError(f"このスクリプトは2モデル構成のみ想定: models={models}")
    oth = others[0]
    print(f"[info] models={models} ref={ref_name} other={oth} codec_dim={D}", flush=True)

    cfg = _build_merge_namespace(
        arch_cfg=ck["config"],
        latent_steps=args.latent_steps,
        train_batch_size=8,
        align_batch_size=args.align_batch_size,
        align_loss_eval_max_rows=16384,
        ridge=1e-3,
        latent_space_realign=bool(args.latent_space_realign),
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # merge と同じ anchor サブセットを再現
    anchors = _load_anchor_texts(args.anchors)
    if args.align_max_anchors > 0 and len(anchors) > args.align_max_anchors:
        rng = random.Random(args.align_seed)
        idx = list(range(len(anchors)))
        rng.shuffle(idx)
        sel = sorted(idx[: args.align_max_anchors])
        anchors = [anchors[i] for i in sel]
    print(f"[info] anchors (in-sample) = {len(anchors)}", flush=True)

    heldout = []
    for i, item in enumerate(load_gsm8k(split="test")):
        if i >= args.n_heldout:
            break
        heldout.append(item["question"])
    print(f"[info] held-out (GSM8K test) = {len(heldout)}", flush=True)

    tag = f"ls{args.latent_steps}_rl{args.latent_space_realign}"
    U_in: Dict[str, torch.Tensor] = {}
    U_ho: Dict[str, torch.Tensor] = {}
    for i, name in enumerate(models):
        enc_sd = lookup_sd(ck["encoders"], name, i)
        safe = name.replace("/", "__")
        U_in[name] = flat(collect_U(name, enc_sd, anchors, cfg, device,
                                    os.path.join(args.cache_dir, f"U_anchor{len(anchors)}_s{args.align_seed}_{tag}_{safe}.pt")), D)
        U_ho[name] = flat(collect_U(name, enc_sd, heldout, cfg, device,
                                    os.path.join(args.cache_dir, f"U_gsm8k{len(heldout)}_{tag}_{safe}.pt")), D)

    for name in models:
        for lab, U in (("anchor", U_in[name]), ("heldout", U_ho[name])):
            print(f"[stats] {name} {lab}: rows={U.shape[0]} mean_abs={U.abs().mean():.4f} "
                  f"std={U.std():.4f} per-dim-var-mean={U.var(0).mean():.4f}", flush=True)

    def W_of(direction: str, name: str):
        e = align[direction][name]
        return e["W"].double(), e["b"].double()

    # ---- 1. 保存済み alignment の評価
    print("\n===== 1. 保存済み alignment (ckpt の W,b) =====", flush=True)
    Wr, br = W_of("in", ref_name)
    eye_dev = float((Wr - torch.eye(D, dtype=Wr.dtype)).norm())
    print(f"ref self-map: |W|={float(Wr.norm()):.2f} (恒等なら {D ** 0.5:.1f}), |W-I|={eye_dev:.2f}, |b|={float(br.norm()):.2f}")

    def report(label, X_in, Y_in, X_ho, Y_ho, fn):
        print(f"{label:<38} R2 in={r2(fn(X_in), Y_in):+9.4f}  held-out={r2(fn(X_ho), Y_ho):+12.4f}  "
              f"cos held-out={cos_mean(fn(X_ho), Y_ho):+.4f}", flush=True)

    Wo, bo = W_of("out", oth)
    Wi, bi = W_of("in", oth)
    Wro, bro = W_of("out", ref_name)
    report(f"out[{oth.split('/')[-1]}] (->ref)", U_in[oth], U_in[ref_name], U_ho[oth], U_ho[ref_name],
           lambda X: apply(X, Wo, bo))
    report(f"in[{oth.split('/')[-1]}] (ref->)", U_in[ref_name], U_in[oth], U_ho[ref_name], U_ho[oth],
           lambda X: apply(X, Wi, bi))
    report("ref self (in[ref])", U_in[ref_name], U_in[ref_name], U_ho[ref_name], U_ho[ref_name],
           lambda X: apply(X, Wr, br))
    # 推論で実際に通る合成経路: 送信側 out -> 受信側 in
    report(f"path {oth.split('/')[-1]}->ref->{ref_name.split('/')[-1]}", U_in[oth], U_in[ref_name], U_ho[oth], U_ho[ref_name],
           lambda X: apply(apply(X, Wo, bo), Wr, br))
    report(f"path {ref_name.split('/')[-1]}->ref->{oth.split('/')[-1]}", U_in[ref_name], U_in[oth], U_ho[ref_name], U_ho[oth],
           lambda X: apply(apply(X, Wro, bro), Wi, bi))

    # ---- 2. ridge を振って再 fit (float64)
    print("\n===== 2. ridge 再 fit (float64, ref は恒等) =====", flush=True)
    X0 = U_in[oth].double() - U_in[oth].double().mean(0, keepdim=True)
    R0 = U_in[ref_name].double() - U_in[ref_name].double().mean(0, keepdim=True)
    print(f"参考: diag(XtX) の平均  other={float((X0 * X0).sum(0).mean()):.3e}  ref={float((R0 * R0).sum(0).mean()):.3e}")
    del X0, R0
    print(f"{'ridge':>8} | {'|W_out|':>10} {'R2out in':>9} {'R2out ho':>9} | {'|W_in|':>10} {'R2in in':>9} {'R2in ho':>9}")
    for lam in [float(x) for x in args.ridges.split(",")]:
        Wo2, bo2 = ridge_fit64(U_in[oth], U_in[ref_name], lam)
        Wi2, bi2 = ridge_fit64(U_in[ref_name], U_in[oth], lam)
        print(f"{lam:>8.0e} | {float(Wo2.norm()):>10.2f} "
              f"{r2(apply(U_in[oth], Wo2, bo2), U_in[ref_name]):>+9.4f} {r2(apply(U_ho[oth], Wo2, bo2), U_ho[ref_name]):>+9.4f} | "
              f"{float(Wi2.norm()):>10.2f} "
              f"{r2(apply(U_in[ref_name], Wi2, bi2), U_in[oth]):>+9.4f} {r2(apply(U_ho[ref_name], Wi2, bi2), U_ho[oth]):>+9.4f}",
              flush=True)

    # ---- 3. 保存
    if args.save_ridge is not None:
        lam = float(args.save_ridge)
        new = copy.deepcopy(ck)
        eye = torch.eye(D, dtype=torch.float32)
        zero = torch.zeros(D, dtype=torch.float32)
        Wo2, bo2 = ridge_fit64(U_in[oth], U_in[ref_name], lam)
        Wi2, bi2 = ridge_fit64(U_in[ref_name], U_in[oth], lam)
        new["align"]["out"][oth] = {"W": Wo2.float(), "b": bo2.float()}
        new["align"]["in"][oth] = {"W": Wi2.float(), "b": bi2.float()}
        new["align"]["out"][ref_name] = {"W": eye.clone(), "b": zero.clone()}
        new["align"]["in"][ref_name] = {"W": eye.clone(), "b": zero.clone()}
        new.setdefault("merge_info", {})
        if isinstance(new["merge_info"], dict):
            new["merge_info"]["realign_ridge"] = lam
            new["merge_info"]["realign_note"] = "alignment refit in float64 by diag_alignment_repro.py; ref=identity"
        out_path = args.save_path or f"{os.path.splitext(args.merged_path)[0]}_ridge{args.save_ridge:g}.pt"
        torch.save(new, out_path)
        print(f"\n[save] alignment (ridge={lam:g}) を差し替えて保存: {out_path}", flush=True)


if __name__ == "__main__":
    main()