#!/usr/bin/env python
"""VW の probe に保存された rollout(encoder の入力)を codec に通し、U と注入が問題ごとに変わるかを測る(CPU)。

VW の dump(PROBE=1)の senders.<役割>.latents を、指定した codec の encoder → decoder に写像なし
(自分の encoder → 自分の decoder。Qwen だけの構成と同じ経路)で通す。指標は inject_const.py と同じ。

  CUDA_VISIBLE_DEVICES= python repro/probe_codec_inject.py \
      --probe probe/gsmL16q_s42_dump/gsm8k --role planner --model Qwen/Qwen3-VL-2B-Thinking \
      --ckpts checkpoints/q2b_gsm_L16/codec.pt "checkpoints/q2b_vwlat_L16/steps/*.pt"

リポジトリの最上位で実行する。
"""
import argparse
import glob
import os
import sys

import torch

ROOT = os.getcwd()
sys.path.insert(0, ROOT)


def const_stats(X, U=None):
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
           "norm": X.norm(dim=1).mean().item()}
    if U is not None:
        out["cka"] = linear_cka(U, X)
    return out


def linear_cka(X, Y):
    X = X.double() - X.double().mean(0); Y = Y.double() - Y.double().mean(0)
    Kx, Ky = X @ X.T, Y @ Y.T
    return ((Kx * Ky).sum() / (Kx.norm() * Ky.norm()).clamp_min(1e-12)).item()


def row(label, s, extra=""):
    cka = f"{s['cka']:>7.3f}" if "cka" in s else f"{'-':>7}"
    return (f"  {label:<40} {s['n']:>4} {s['cos_mean']:>9.5f} {s['cos_min']:>9.5f} {100 * s['var_frac']:>9.3f} "
            f"{s['pr']:>6.1f} {s['norm']:>9.3g} {cka}{extra}")


HEADER = f"  {'codec / 対象':<40} {'問題数':>4} {'cos平均':>9} {'cos最小':>9} {'変わる%':>9} {'PR':>6} {'ノルム':>9} {'CKA(入力)':>7}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--role", default="planner")
    ap.add_argument("--model", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()

    from methods.vision_latent_mas_codec_new import LatentToUniversalEncoder, UniversalToVisionDecoder

    lats = []
    for f in sorted(glob.glob(os.path.join(args.probe, "*.pt"))):
        try:
            p = torch.load(f, map_location="cpu", weights_only=False)
        except Exception:
            continue
        s = ((p or {}).get("senders") or {}).get(args.role) if isinstance(p, dict) else None
        if not s or s.get("latents") is None:
            continue
        if str(s.get("model", "")) != args.model:
            continue
        lats.append(s["latents"].float())
    if len(lats) < 2:
        sys.exit(f"[error] {args.probe} に {args.role}({args.model})の rollout が {len(lats)} 個しかない")
    L = torch.stack(lats)                                   # [N, T, H]
    N, T, H = L.shape
    Lm = L.mean(1)
    print(f"# {args.probe} の {args.role}({args.model})の rollout {N} 問 × {T} step、写像なし")
    print(HEADER)
    print(row("入力(rollout、step 平均)", const_stats(Lm)))

    paths = []
    for p in args.ckpts:
        paths += sorted(glob.glob(p)) or [p]
    for path in paths:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if args.model not in ck.get("encoders", {}):
            print(f"  [skip] {path} に {args.model} がない")
            continue
        cfg = ck["config"]
        enc = LatentToUniversalEncoder(h_in=H, d_univ=cfg["codec_dim"], k_univ=cfg["codec_tokens"],
                                       n_heads=cfg["codec_heads"], n_layers=cfg["codec_layers"],
                                       dropout=cfg["codec_dropout"]).float().eval()
        dec = UniversalToVisionDecoder(d_univ=cfg["codec_dim"], h_out=H, k_img=cfg["codec_img_tokens"],
                                       n_heads=cfg["codec_heads"], n_layers=cfg["codec_layers"],
                                       dropout=cfg["codec_dropout"],
                                       gate_init_bias=cfg["codec_gate_init_bias"]).float().eval()
        enc.load_state_dict(ck["encoders"][args.model], strict=True)
        dec.load_state_dict(ck["decoders"][args.model], strict=True)
        Us, injs, gates = [], [], []
        with torch.no_grad():
            for s0 in range(0, N, args.bs):
                U = enc(L[s0:s0 + args.bs])
                delta, gate = dec(U)
                g = gate.float().view(delta.shape[0], *([1] * (delta.dim() - 1)))
                Us.append(U.mean(1)); injs.append((g * delta.float()).mean(1)); gates.append(gate.float().view(-1))
        U = torch.cat(Us); inj = torch.cat(injs); gate = torch.cat(gates)
        step = ck.get("step")
        tag = f"step {step}" if isinstance(step, int) else os.path.relpath(path)[-38:]
        sU = const_stats(U, U=Lm)
        sI = const_stats(inj, U=Lm)
        print(row(f"{tag} U", sU))
        print(row(f"{tag} 注入", sI, f"  gate {gate.mean():.3f}(sd {gate.std():.3f})  CKA(注入, U) {linear_cka(U, inj):.3f}"))


if __name__ == "__main__":
    main()
