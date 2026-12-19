#!/usr/bin/env python3
"""「似ていること」のチェック (Qwen だけ、GSM8K)。

中身を運べると分かっている表現 (問題文の各トークンの hidden state。8 層目に差し込むと 76.0%) と、
運べていない表現 (VW の注入、planner の rollout) が、問題どうしでどれくらい似ているかを、
同じ定義の指標で並べる。

  - 問題文の状態: noq_hidden.py と同じく planner のプロンプト (prompts.py の文面、テキストのみ) を 1 回通し、
    問題文の部分のトークンの第 l 層の状態を取る。l = 0 は入力埋め込み、-1 は最終層 (norm 後、HF の hidden_states の最後)。
    トークン平均 (mean) と最後のトークン (last) の 2 通り。
  - probe (VW の dump): planner の rollout (senders.planner.latents の平均・最初・最後、layer_hidden の step 0 と最後の step)
    と、注入 (--inject_keys。既定は injections.{critic,refiner}.delta のトークン平均と、gate をかけたもの)。

指標 (n 問を並べた行列 X [n, d] について):
  cos平均 / cos最小  : 問題どうしのコサイン類似度 (対角を除く)
  変わる%            : 100 * Σ||x_i - x̄||² / Σ||x_i||²  (全体の大きさのうち、問題によって変わる部分の割合)
  PR                 : 平均を引いた X の特異値の 2 乗 λ について (Σλ)² / Σλ²  (問題による違いが何方向にあるか)
  ノルム             : ||x_i|| の平均

注意: 既存の inject_cosine.py・inject_const.py と定義が同じかは未確認。注入の行が 11/7 の値
(cos 0.998〜0.9999、変わる部分 0.01〜0.2%) と合うかで確かめる。

使い方 (リポジトリ直下で):
    # 構造だけ見る (モデルを読まない。probe の最初のファイルのキーと形を表示)
    python repro/similarity_check.py --skip_question --probe qwen=probe/qwenonly_s42_dump/gsm8k --n 2
    # 本番
    CUDA_VISIBLE_DEVICES=0 python -u repro/similarity_check.py \
        --probe qwen=probe/qwenonly_s42_dump/gsm8k --probe smol=probe/padfix_s42_dump/gsm8k \
        --out analysis/similarity_check
"""
import argparse
import hashlib
import json
import os
import sys
from itertools import islice
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

QWEN = "Qwen/Qwen3-VL-2B-Thinking"


def qkey(question: str) -> str:
    """VW の repro patch と同じキー (probe のファイル名)。"""
    return hashlib.sha1(question.encode("utf-8")).hexdigest()[:16]


def char_span_tokens(offsets: List[Tuple[int, int]], start: int, end: int) -> List[int]:
    """文字の範囲 [start, end) と重なるトークンの番号 (noq_hidden.py と同じ)。"""
    idx = [i for i, (s, e) in enumerate(offsets) if e > s and s < end and e > start]
    if not idx:
        raise RuntimeError("no token overlaps the character span")
    if idx != list(range(idx[0], idx[-1] + 1)):
        raise RuntimeError("tokens overlapping the span are not contiguous")
    return idx


def get_path(d, path: str):
    """'a.b.c' をたどる。キーそのものに '.' が入っている場合 (例 'inject.critic') も先に試す。"""
    if isinstance(d, dict) and path in d:
        return d[path]
    cur = d
    for p in path.split("."):
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return None
    return cur


def describe(obj, prefix: str = "", depth: int = 0, out: Optional[List[str]] = None) -> List[str]:
    out = [] if out is None else out
    if isinstance(obj, dict) and depth < 5:
        for k, v in obj.items():
            describe(v, f"{prefix}{k}.", depth + 1, out)
    elif torch.is_tensor(obj):
        out.append(f"  {prefix[:-1]}: tensor{tuple(obj.shape)} {obj.dtype}")
    elif isinstance(obj, (list, tuple)):
        out.append(f"  {prefix[:-1]}: {type(obj).__name__}[{len(obj)}]")
    else:
        s = repr(obj)
        out.append(f"  {prefix[:-1]}: {type(obj).__name__} {s[:60]}")
    return out


def pool(t: torch.Tensor, how: str) -> torch.Tensor:
    t = t.float()
    if t.dim() == 1:
        return t
    t = t.reshape(-1, t.shape[-1])
    if how == "mean":
        return t.mean(0)
    if how == "last":
        return t[-1]
    if how == "first":
        return t[0]
    raise ValueError(how)


def stats(vecs: List[torch.Tensor]) -> Dict[str, float]:
    X = torch.stack(vecs).double()
    n = X.shape[0]
    Xn = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    C = Xn @ Xn.T
    off = C[~torch.eye(n, dtype=torch.bool)]
    D = X - X.mean(0, keepdim=True)
    ev = torch.linalg.svdvals(D).pow(2)
    return {
        "n": n,
        "dim": X.shape[1],
        "cos_mean": off.mean().item(),
        "cos_min": off.min().item(),
        "var_pct": 100.0 * (D.pow(2).sum() / X.pow(2).sum()).item(),
        "pr": (ev.sum() ** 2 / ev.pow(2).sum()).item() if ev.sum() > 0 else 0.0,
        "norm": X.norm(dim=1).mean().item(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--layers", default="0,1,8,14,20,27,-1", help="問題文の状態と rollout の layer_hidden で見る層")
    ap.add_argument("--probe", action="append", default=[], help="名前=probe のディレクトリ (複数可)")
    ap.add_argument("--inject_keys", default="injections.critic.delta,injections.refiner.delta",
                    help="probe の中の注入のキー (カンマ区切り。見つからないものは飛ばす)")
    ap.add_argument("--skip_question", action="store_true", help="問題文の状態を測らない (モデルを読まない)")
    ap.add_argument("--save_states", action="store_true", help="問題文の状態 (トークン平均・最後) を states.pt に保存")
    ap.add_argument("--out", default="analysis/similarity_check")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    inject_keys = [k for k in args.inject_keys.split(",") if k.strip()]
    out_dir = os.path.join(ROOT, args.out)
    os.makedirs(out_dir, exist_ok=True)

    from data import load_gsm8k

    items = list(islice(load_gsm8k(split="test"), args.n))
    if len(items) != args.n:
        raise RuntimeError(f"loaded {len(items)} items, expected {args.n}")
    questions = [it["question"] for it in items]

    groups: Dict[str, List[torch.Tensor]] = {}

    def add(name: str, v: torch.Tensor) -> None:
        groups.setdefault(name, []).append(v.detach().cpu())

    # ---- 問題文の状態 ----
    if not args.skip_question:
        from argparse import Namespace

        from models import ModelWrapper
        from prompts import build_agent_message_sequential_latent_mas

        margs = Namespace(latent_space_realign=False, use_second_HF_model=False, model_name=QWEN, task="gsm8k")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        wrapper = ModelWrapper(QWEN, device, use_vllm=False, args=margs)
        model, tok = wrapper.model, wrapper.tokenizer
        pargs = Namespace(model_name="vw-run", task="gsm8k")  # noq_hidden.py と同じ
        n_tok = []
        for i, q in enumerate(questions):
            msgs = build_agent_message_sequential_latent_mas(
                role="planner", question=q, context="", method="vision_latent_mas_codec_new", args=pargs)
            prompt = wrapper.render_chat(msgs, add_generation_prompt=True)
            start = prompt.find(q)
            if start < 0:
                raise RuntimeError("question text not found in the planner prompt")
            enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
            span = char_span_tokens(enc["offset_mapping"], start, start + len(q))
            n_tok.append(len(span))
            ids = torch.tensor([enc["input_ids"]], device=device)
            with torch.no_grad():
                hs = model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True,
                           use_cache=False, return_dict=True).hidden_states
            for l in layers:
                h = hs[l][0, span]
                add(f"question L{l} mean", pool(h, "mean"))
                add(f"question L{l} last", pool(h, "last"))
            if (i + 1) % 20 == 0:
                print(f"[sim] question states {i + 1}/{len(questions)}", flush=True)
        print(f"[sim] question tokens: mean {sum(n_tok) / len(n_tok):.1f}, min {min(n_tok)}, max {max(n_tok)}", flush=True)
        if args.save_states:
            torch.save({k: torch.stack(v) for k, v in groups.items() if k.startswith("question")},
                       os.path.join(out_dir, "states.pt"))

    # ---- probe (VW の dump) ----
    for spec in args.probe:
        name, pdir = spec.split("=", 1)
        pdir = os.path.join(ROOT, pdir)
        shown, missing = False, 0
        for q in questions:
            path = os.path.join(pdir, qkey(q) + ".pt")
            if not os.path.exists(path):
                missing += 1
                continue
            rec = torch.load(path, map_location="cpu")
            if rec.get("question") != q:
                raise RuntimeError(f"probe question mismatch: {path}")
            if not shown:
                print(f"[sim] {name}: structure of {os.path.basename(path)}\n" + "\n".join(describe(rec)), flush=True)
                shown = True
            sender = get_path(rec, "senders.planner") or {}
            lat = sender.get("latents") if isinstance(sender, dict) else None
            if torch.is_tensor(lat):
                for how in ("mean", "first", "last"):
                    add(f"{name} rollout latents {how}", pool(lat, how))
            lh = sender.get("layer_hidden") if isinstance(sender, dict) else None
            steps = list(sender.get("layer_steps", [])) if isinstance(sender, dict) else []
            if torch.is_tensor(lh) and steps:
                for l in layers:
                    if -lh.shape[1] <= l < lh.shape[1]:
                        add(f"{name} rollout L{l} step{steps[0]}", lh[0, l])
                        add(f"{name} rollout L{l} step{steps[-1]}", lh[-1, l])
            for k in inject_keys:
                v = get_path(rec, k)
                if not torch.is_tensor(v):
                    continue
                add(f"{name} {k} mean", pool(v, "mean"))
                # 同じ階層に gate (float) があれば gate × delta も (問題ごとの gate の違いを大きさに含める)
                parent = get_path(rec, k.rsplit(".", 1)[0]) if "." in k else None
                gate = parent.get("gate") if isinstance(parent, dict) else None
                if isinstance(gate, (int, float)):
                    add(f"{name} {k}×gate mean", gate * pool(v, "mean"))
        print(f"[sim] {name}: {len(questions) - missing} files, {missing} missing", flush=True)

    # ---- 集計 ----
    rows = []
    for g, vecs in groups.items():
        if len(vecs) < 3:
            print(f"[sim] skip {g}: only {len(vecs)} vectors (need >= 3)", flush=True)
            continue
        s = stats(vecs)
        s["name"] = g
        rows.append(s)
    hdr = f"{'name':42s} {'n':>4s} {'dim':>5s} {'cos平均':>9s} {'cos最小':>9s} {'変わる%':>9s} {'PR':>7s} {'ノルム':>9s}"
    lines = [hdr]
    for s in rows:
        lines.append(f"{s['name']:42s} {s['n']:4d} {s['dim']:5d} {s['cos_mean']:9.5f} {s['cos_min']:9.5f} "
                     f"{s['var_pct']:9.4f} {s['pr']:7.2f} {s['norm']:9.3f}")
    report = "\n".join(lines)
    print(report, flush=True)
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"[sim] wrote {out_dir}/report.txt", flush=True)


if __name__ == "__main__":
    main()
