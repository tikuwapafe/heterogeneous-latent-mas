#!/usr/bin/env python3
"""分割の設定(送り手だけが前提を持ち、受け手は質問だけ)を GSM8K の生成で評価する(12/19 作成)

受け手:split_common の ANSWER_TMPL(Context の目印を N 本のベクトルに置き換え、位置は連番)+ 質問。普通に生成
        (思考あり、温度 0.6、top_p 0.95、上限 2,048、seed 42。問題文なしの judger と同じ設定)して答えを読む。
--stage(受け手に渡すもの):
  q_only      何も渡さない(質問だけ。下限)
  text        前提のトークンの埋め込みをそのまま(= テキストで前提を渡すのと同じ。上限)
  emb_interp  前提の埋め込みを線形補間で K 本
  emb_codec   前提の埋め込みを codec で K 本(split_codec_train.py の codec。--codec で指定)
  emb_mean    全問に同じ K 本(codec の出力の train での平均 = mean_packet.pt。Constant packet の対照)
  emb_rand    codec の K 本と各本の大きさ(ノルム)は同じで、向きだけ乱数(LatentCommBench の Gaussian と同じ対照。12/20 追加)
  roll        送り手が前提を書き写す rollout(--feedback vw / soft / hard)をそのまま
  roll_codec  その rollout を codec で K 本(改良版 VW の本体)
  roll_interp その rollout を線形補間で K 本
--cond self / shuf(前提だけ別の問題のもの。Sattolo の巡回置換。質問は自分の問題)
  shuf の答えが前提を借りた問題(donor)の正解と一致する割合で、受け手が渡された中身を使っているかが分かる。

問題:data/gsm8k_split/test.jsonl の idx < --idx_max(既定 200 = これまでの実験の先頭 200 問のうち、分けられた問題)。
出力:repro_runs/<TAG>/split_gsm8k/preds.jsonl(途中から再開できる)。集計は --collect。

使い方(リポジトリ直下で):
  CUDA_VISIBLE_DEVICES=0 python -u repro/split_eval.py --stage text --tag split_text --n 3     # 動作確認
  CUDA_VISIBLE_DEVICES=0 python -u repro/split_eval.py --stage emb_codec --codec runs_split/k16_recon/codec.pt \\
      --cond self --tag split_k16_codec_self
  python repro/split_eval.py --collect "split_*"
  python repro/split_eval.py --collect "split_*" --pairs split_text:split_k16_recon_codec,split_k16_recon_codec:split_interp16
      → 2 つの tag の同じ問題どうしで McNemar(正確な二項検定)
  python repro/split_eval.py --collect "split_*" --detail
      → 「前提のトークン数 / K」の区間ごと・質問に数字があるかどうかで分けた正答率
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import zlib
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import split_common as sc  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def norm_ans(x):
    if x is None:
        return None
    x = str(x).strip().lower().replace(",", "").replace("$", "")
    try:
        f = float(x)
    except ValueError:
        return x
    if not math.isfinite(f):  # 「inf」「nan」「1e999」など(12/22:整数に直すところで止まった)
        return x
    return str(int(f)) if f.is_integer() else str(f)


def mcnemar(a, b):
    """同じ問題の正誤の組 a, b(bool の list)から (a だけ正解, b だけ正解, 両側の正確な p 値)"""
    n01 = sum(x and not y for x, y in zip(a, b))
    n10 = sum(y and not x for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return n01, n10, min(1.0, 2 * p)


def load_tag(tag):
    p = os.path.join(ROOT, "repro_runs", tag, "split_gsm8k", "preds.jsonl")
    return {json.loads(l)["idx"]: json.loads(l) for l in open(p) if l.strip()}


def bucket(r):
    if not r.get("K") or not r.get("premise_tokens"):
        return None
    x = r["premise_tokens"] / r["K"]
    # 1 倍未満は前提が K より短く、詰めるのではなく引き伸ばしている(12/21 に分けた)
    for lo, hi, name in ((0, 1, "1倍未満(伸ばす)"), (1, 1.5, "1–1.5倍"), (1.5, 3, "1.5–3倍"), (3, 6, "3–6倍"),
                         (6, 1e9, "6倍以上")):
        if lo <= x < hi:
            return name


def collect(pattern, pairs="", detail=False):
    paths = sorted(glob.glob(os.path.join(ROOT, "repro_runs", pattern, "split_gsm8k", "preds.jsonl")))
    lines = [f"{'tag':34s} {'問題':>4s} {'正答率':>7s} {'95%区間':>15s} {'渡した本数':>9s} {'考え終われた':>11s} {'donor 一致':>10s}"]
    for p in paths:
        rs = [json.loads(l) for l in open(p) if l.strip()]
        if not rs:
            continue
        k = sum(r["ok"] for r in rs)
        lo, hi = wilson(k, len(rs))
        nv = sum(r["n_vectors"] for r in rs) / len(rs)
        td = sum(r["think_done"] for r in rs) / len(rs)
        dm = [r["donor_match"] for r in rs if r.get("donor_match") is not None]
        dms = f"{100 * sum(dm) / len(dm):9.1f}%" if dm else f"{'-':>10s}"
        tag = os.path.basename(os.path.dirname(os.path.dirname(p)))
        lines.append(f"{tag:34s} {len(rs):4d} {100 * k / len(rs):6.1f}% [{100 * lo:5.1f}, {100 * hi:5.1f}] "
                     f"{nv:9.1f} {100 * td:10.1f}% {dms}")
    if pairs:
        lines += ["", "McNemar(同じ問題どうし、両側の正確な二項検定)",
                  f"{'A':30s} {'B':30s} {'問題':>4s} {'A':>6s} {'B':>6s} {'Aだけ':>5s} {'Bだけ':>5s} {'p':>7s}"]
        for pr in pairs.split(","):
            ta, tb = pr.split(":")
            A, B = load_tag(ta), load_tag(tb)
            ks = sorted(set(A) & set(B))
            a = [A[k]["ok"] for k in ks]
            b = [B[k]["ok"] for k in ks]
            n01, n10, p = mcnemar(a, b)
            lines.append(f"{ta:30s} {tb:30s} {len(ks):4d} {100 * sum(a) / max(1, len(ks)):5.1f}% "
                         f"{100 * sum(b) / max(1, len(ks)):5.1f}% {n01:5d} {n10:5d} {p:7.3f}")
    if detail:
        lines += ["", "分けた正答率(%、括弧は問題数)。倍 = 前提のトークン数 / K(K のある条件だけ)"]
        for p in paths:
            rs = [json.loads(l) for l in open(p) if l.strip()]
            if not rs:
                continue
            tag = os.path.basename(os.path.dirname(os.path.dirname(p)))
            g = defaultdict(list)
            for r in rs:
                g["質問に数字" if r.get("q_digits") else "質問に数字なし"].append(r["ok"])
                b = bucket(r)
                if b:
                    g[b].append(r["ok"])
            order = ["質問に数字なし", "質問に数字", "1倍未満(伸ばす)", "1–1.5倍", "1.5–3倍", "3–6倍", "6倍以上"]
            cells = "  ".join(f"{k} {100 * sum(g[k]) / len(g[k]):.0f}({len(g[k])})" for k in order if k in g)
            lines.append(f"{tag:34s} {cells}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(ROOT, "analysis", "split_collect.txt"), "w") as f:
        f.write(txt + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["q_only", "text", "emb_interp", "emb_codec", "emb_mean", "emb_rand", "roll",
                                        "roll_codec", "roll_interp"])
    ap.add_argument("--cond", default="self", choices=["self", "shuf"])
    ap.add_argument("--feedback", default="soft", choices=["vw", "soft", "hard"])
    ap.add_argument("--soft_temp", type=float, default=1.0)
    ap.add_argument("--extra_steps", type=int, default=8)
    ap.add_argument("--K", type=int, default=0, help="interp の本数(codec・mean は codec の K を使う)")
    ap.add_argument("--codec", default="", help="split_codec_train.py の codec.pt(mean は同じ場所の mean_packet.pt)")
    ap.add_argument("--data", default="data/gsm8k_split/test.jsonl")
    ap.add_argument("--idx_max", type=int, default=200)
    ap.add_argument("--n", type=int, default=0, help="先頭 n 問だけ(0 = 全部)")
    ap.add_argument("--tag")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shuffle_seed", type=int, default=0)
    ap.add_argument("--collect", default="", help="repro_runs の下の tag のパターン(例 split_*)。集計だけする")
    ap.add_argument("--pairs", default="", help="--collect で McNemar をする tag の組(A:B をカンマ区切り)")
    ap.add_argument("--detail", action="store_true", help="--collect で圧縮率・質問の数字ごとに分ける")
    args = ap.parse_args()
    if args.collect:
        os.makedirs(os.path.join(ROOT, "analysis"), exist_ok=True)
        collect(args.collect, args.pairs, args.detail)
        return
    if not args.stage or not args.tag:
        sys.exit("--stage と --tag が要る")
    run(args)


def run(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

    import codec_train as ct
    import rollout_collapse as rc
    from utils import extract_answer_with_meta

    set_seed(args.seed)
    rows = sc.load_split(os.path.join(ROOT, args.data) if not os.path.isabs(args.data) else args.data,
                         idx_max=args.idx_max)
    if args.n:
        rows = rows[: args.n]
    perm = sc.sattolo(len(rows), args.shuffle_seed)
    donor_of = {i: (perm[i] if args.cond == "shuf" else i) for i in range(len(rows))}

    out_dir = os.path.join(ROOT, "repro_runs", args.tag, "split_gsm8k")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "preds.jsonl")
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["idx"] for l in open(out_path) if l.strip()}
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "n_items": len(rows)}, f, ensure_ascii=False, indent=1)
    print(f"[split-eval] {vars(args)}  問題 {len(rows)}、済み {len(done)}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = AutoProcessor.from_pretrained(args.model)
    try:
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.to(dev).eval()
    tok = proc.tokenizer
    thinking = "thinking" in args.model.lower()
    emb = model.get_input_embeddings()
    lm, _ = rc.get_lm(model)
    lm_head = model.get_output_embeddings()
    Ew = lm.get_input_embeddings().weight.float()
    emb_norm = Ew.norm(dim=-1).mean().item()
    H = Ew.shape[1]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")

    codec, mean, K = None, None, args.K
    if args.stage in ("emb_codec", "roll_codec", "emb_mean", "emb_rand"):
        if not args.codec:
            sys.exit("--codec が要る")
        ck = torch.load(os.path.join(ROOT, args.codec) if not os.path.isabs(args.codec) else args.codec,
                        map_location="cpu")
        a = ck["args"]
        K = a["K"]
        codec = ct.Codec(H, K, a["d"], a["heads"], a["enc_layers"], a["dec_layers"], a["max_in"], emb_norm,
                         residual=(a.get("init") == "interp")).to(dev)
        codec.load_state_dict(ck["codec"])
        codec.eval()
        print(f"[split-eval] codec {args.codec}:K {K}、step {ck['step']}、損失 {a.get('loss')}", flush=True)
        if args.stage == "emb_mean":
            mp = os.path.join(os.path.dirname(ck_path(args)), "mean_packet.pt")
            mean = torch.load(mp, map_location="cpu")["mean"]
    if args.stage.endswith("_interp") and K <= 0:
        sys.exit("interp には --K が要る")

    @torch.no_grad()
    def vectors(premise):
        """受け手に渡すベクトル [N, H] か None と、記録"""
        info = {}
        if args.stage == "q_only":
            return None, info
        if args.stage == "emb_mean":
            return mean.to(dev), info
        ids, span = sc.premise_span(tok, premise, thinking)
        info["premise_tokens"] = len(span)
        t0 = time.time()
        if args.stage.startswith("roll"):
            x, top = sc.rollout(lm, lm_head, Ew, ids, len(span) + args.extra_steps, args.feedback, im_end, emb_norm,
                                args.soft_temp)
            import difflib
            txt = tok.decode(top, skip_special_tokens=False)
            info.update(sender_steps=len(span) + args.extra_steps, roll_kept=int(x.shape[0]),
                        lens_ratio=round(difflib.SequenceMatcher(None, txt, premise).ratio(), 4))
        else:
            x = emb(torch.tensor([ids], device=dev))[0, span].float()
        info["t_sender"] = round(time.time() - t0, 3)
        if args.stage.endswith("_codec") or args.stage == "emb_rand":
            if x.shape[0] > codec.max_in:
                raise RuntimeError(f"{x.shape[0]} 本が codec の max_in を超える")
            xp, pad = ct.pad_batch([x], dev)
            x = codec(xp, pad)[0]
            if args.stage == "emb_rand":  # 各本の大きさはそのまま、向きだけ乱数(問題ごとに決まった乱数)
                g = torch.Generator(device="cpu").manual_seed(args.seed * 100003 + zlib.crc32(premise.encode()))
                r = torch.randn(x.shape, generator=g).to(dev)
                x = r / r.norm(dim=-1, keepdim=True) * x.float().norm(dim=-1, keepdim=True)
        elif args.stage.endswith("_interp"):
            x = sc.interp(x, K)
        return x, info

    holders = [m for m in (model, getattr(model, "model", None)) if m is not None and hasattr(m, "rope_deltas")]
    n_ok = 0
    with open(out_path, "a") as fout:
        for i, r in enumerate(rows):
            if r["idx"] in done:
                continue
            d = rows[donor_of[i]]
            vecs, info = vectors(d["premise"])
            pre, post = sc.receiver_parts(tok, "answer", thinking, r["question"], close=False)
            E, M, _, _, _ = sc.build_batch(emb, [(pre, vecs, post, None)], dev, emb.weight.dtype)
            for m in holders:
                m.rope_deltas = None
            t2 = time.time()
            with torch.no_grad():
                out = model.generate(inputs_embeds=E, attention_mask=M, max_new_tokens=args.max_new_tokens,
                                     do_sample=args.temperature > 0, temperature=args.temperature, top_p=args.top_p,
                                     pad_token_id=tok.pad_token_id)
            text = tok.decode(out[0], skip_special_tokens=True)
            pred_raw, _ = extract_answer_with_meta(text, "gsm8k")
            pred = norm_ans(pred_raw)
            gold = norm_ans(r["gold"])
            rec = {"idx": r["idx"], "gold": gold, "prediction": pred, "ok": bool(pred is not None and pred == gold),
                   "stage": args.stage, "cond": args.cond, "feedback": args.feedback if args.stage.startswith("roll") else None,
                   "K": K if args.stage.endswith(("_codec", "_interp", "_mean", "_rand")) else None,
                   "n_vectors": 0 if vecs is None else int(vecs.shape[0]), "donor_idx": d["idx"],
                   "donor_match": (pred == norm_ans(d["gold"])) if args.cond == "shuf" else None,
                   "gen_tokens": int(out.shape[1]), "think_done": "</think>" in tok.decode(out[0]),
                   "t_judger": round(time.time() - t2, 2), "q_digits": r["q_digits"], "llm_resp": text, **info}
            n_ok += rec["ok"]
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if i < 2:
                print(f"[split-eval] #{r['idx']} 渡した本数 {rec['n_vectors']} {info} gold {gold} pred {pred}\n"
                      f"  応答の最後:{text[-300:]!r}", flush=True)
            print(f"[split-eval] {i + 1}/{len(rows)} ok={rec['ok']}(この実行で {n_ok} 問正解)", flush=True)
    print("[split-eval] all done", flush=True)


def ck_path(args):
    return os.path.join(ROOT, args.codec) if not os.path.isabs(args.codec) else args.codec


if __name__ == "__main__":
    main()
