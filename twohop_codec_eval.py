#!/usr/bin/env python
"""2 段の表(案 A):TextMAS の送り手が書いたメッセージ(つないだ表)を、学習済みの codec で K 本に詰めて受け手に渡す

学習はしない。Calibrated で学習した codec(codec_train.py、第 2 版 runs_codec/v2_k{8,16,32,64})をそのまま使う。
つないだ表は「第 1 の文字列 → 第 3 の文字列」の 1 段の表で、問題(どの第 1 の文字列が対象の第 3 の文字列につながるか)も
Calibrated の問題と同じ形なので、codec の学習時と同じ文面(calibrated_pilot.py の text 条件)で送り手と受け手を組む。

入力:twohop_textmas.py の sender.jsonl(送り手が考えて書いたメッセージ)と data/calibrated/twohop.jsonl。
メッセージから「7 文字 → 7 文字」の組を取り出して表にする(組が取れなければその問題は 4 択を一様 = 不正解の扱い)。

条件(すべて考えずに答える、logprob):
  msg_text       メッセージの組を text のまま(codec の学習時と同じ文面)。TextMAS の受け手の文面違い
  msg_codec{K}   メッセージの組を学習済み codec で K 本に
  msg_interp{K}  メッセージの組を学習なしの線形補間で K 本に(codec の差分 = 0 と同じ)
  gold_codec{K}  正しいつないだ表(twohop.jsonl の composed)を codec で K 本に(送り手の誤りを除いた上限)
  wrong_codec{K} 同じ n の別の問題のメッセージを codec で K 本に(--wrong_K だけ。偶然の水準になるはず)

使い方(リポジトリ直下で):
  CUDA_VISIBLE_DEVICES=0 python twohop_codec_eval.py --out analysis/calibrated_2hop/codec_msg
  python twohop_codec_eval.py --out analysis/calibrated_2hop/codec_msg --summary_only
"""
import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrated_pilot as cp  # noqa: E402

LETTERS = cp.LETTERS
PAIR = re.compile(r"\b([a-z]{7})\s*(?:→|->|=>|:)\s*([a-z]{7})\b")


def cond_order(c):
    base = re.sub(r"\d+$", "", c)
    k = int(re.findall(r"\d+$", c)[0]) if re.findall(r"\d+$", c) else 0
    return (["msg_text", "msg_codec", "msg_interp", "gold_codec", "wrong_codec"].index(base), k)


def summarize(out):
    rows = [json.loads(l) for l in open(os.path.join(out, "preds.jsonl")) if l.strip()]
    g = defaultdict(list)
    for r in rows:
        g[(r["cond"], r["n_pairs"])].append(r)
    lines = [f"# {out}", "", "2 段の表:TextMAS のメッセージ(つないだ表)を学習済み codec で K 本に詰める(受け手は考えない)", "",
             f"{'cond':14s} {'n':>3s} {'問題':>4s} {'正答率':>7s} {'95%区間':>15s} {'p(正解)':>8s} {'bit':>6s} "
             f"{'受け手に入れる数':>8s}"]
    for (cond, n) in sorted(g, key=lambda x: (cond_order(x[0]), x[1])):
        rs = g[(cond, n)]
        k = sum(r["correct"] for r in rs)
        lo, hi = cp.wilson(k, len(rs))
        pc = [r["p_correct"] for r in rs]
        bits = 2 + sum(math.log2(max(p, 1e-12)) for p in pc) / len(pc)
        has = [r["slots"] for r in rs if not r["no_pairs"]] or [0]
        slots = sum(has) / len(has)
        lines.append(f"{cond:14s} {n:3d} {len(rs):4d} {100*k/len(rs):6.1f}% [{100*lo:5.1f}, {100*hi:5.1f}] "
                     f"{sum(pc)/len(pc):8.3f} {bits:6.2f} {slots:10.1f}")
    nop = sum(1 for r in rows if r.get("no_pairs"))
    lines += ["", "受け手に入れる数 = text はメッセージの表のトークン数の平均、codec・interp は K。",
              f"組が取れず不正解の扱いにした行:{nop}。bit = 2 + 平均 log2 p(正解)"]
    txt = "\n".join(lines)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--data", default="data/calibrated/twohop.jsonl")
    ap.add_argument("--sender", default="analysis/calibrated_2hop/textmas/sender.jsonl")
    ap.add_argument("--codecs", default="runs_codec/v2_k{K}/codec.pt", help="{K} を K に置き換える")
    ap.add_argument("--Ks", default="8,16,32,64")
    ap.add_argument("--wrong_K", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--summary_only", action="store_true")
    args = ap.parse_args()
    if args.summary_only:
        summarize(args.out)
        return
    for p in [args.data, args.sender] + [args.codecs.format(K=k) for k in args.Ks.split(",")]:
        if not os.path.exists(p):
            sys.exit(f"{p} がない")
    os.makedirs(args.out, exist_ok=True)
    run(args)
    summarize(args.out)


def run(args):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import codec_train as ct

    items = [json.loads(l) for l in open(args.data) if l.strip()]
    id2item = {it["id"]: it for it in items}
    sent = {}
    for l in open(args.sender):
        if l.strip():
            r = json.loads(l)
            sent[r["id"]] = r
    miss = [it["id"] for it in items if it["id"] not in sent or it["wrong_from"] not in sent]
    if miss:
        sys.exit(f"sender.jsonl にない問題がある:{miss[:5]} …")

    dev = torch.device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    proc = AutoProcessor.from_pretrained(args.model)
    try:
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype)
    model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = proc.tokenizer
    thinking = "thinking" in args.model.lower()
    env = ct.Env(model, proc, tok, dev, thinking, "emb", 0)
    H = env.emb.weight.shape[1]
    emb_norm = env.emb.weight.float().norm(dim=-1).mean().item()

    Ks = [int(k) for k in args.Ks.split(",")]
    codecs = {}
    for K in Ks:
        ck = torch.load(args.codecs.format(K=K), map_location="cpu")
        a = ck["args"]
        if a["K"] != K or a.get("feat") != "emb":
            sys.exit(f"{args.codecs.format(K=K)} は K {a['K']}・入力 {a.get('feat')}(K {K}・emb のはず)")
        c = ct.Codec(H, K, a["d"], a["heads"], a["enc_layers"], a["dec_layers"], a["max_in"], emb_norm,
                     residual=(a.get("init") == "interp")).to(dev)
        c.load_state_dict(ck["codec"])
        c.eval()
        codecs[K] = c
        print(f"[codec] K {K}:step {ck['step']}、n_max {ck['n_max']}、init {a.get('init')}", flush=True)

    def msg_table(sid):
        # 送り手が考え終われずに思考の途中の組まで拾った場合(12/12:1,657 トークンになった)に備えて、
        # 送り手の手元にある表 1 の第 1 の文字列の組だけを残し、同じ第 1 の文字列は最後に書いたものを使う
        keys = {a for a, _ in id2item[sid]["t1"]}
        last = {}
        for a, c in PAIR.findall(sent[sid]["message"]):
            if a in keys:
                last.pop(a, None)
                last[a] = c
        return [[a, c] for a, c in last.items()]

    n_raw = sum(len(PAIR.findall(sent[it["id"]]["message"])) != len(msg_table(it["id"])) for it in items)
    n_undone = sum(1 for it in items if not sent[it["id"]].get("sender_done", 1))
    print(f"[message] 組の整理で変わったメッセージ {n_raw} / {len(items)}、送り手が考え終われなかった問題 {n_undone}", flush=True)

    def interp(x, K):
        return F.interpolate(x.t().unsqueeze(0), size=K, mode="linear", align_corners=False)[0].t()

    # 自己点検:メッセージの表を codec の受け手の組み立てで text のまま置く = calibrated_pilot の text 条件
    it0 = items[0]
    tab0 = msg_table(it0["id"]) or it0["composed"]
    q0 = {"target": it0["target"], "options": it0["options"]}
    p_text = cp.letter_logprobs(model, tok, env.sender_prompt(tab0, q0), args.device)
    _, ids0 = env.features(tab0, q0)
    with torch.no_grad():
        p_slot = torch.softmax(env.logits4([(env.emb(torch.tensor(ids0, device=dev)), q0)]), -1)[0].tolist()
    d = max(abs(a - b) for a, b in zip(p_text, p_slot))
    print(f"[selfcheck] text {[round(v, 4) for v in p_text]}、表の埋め込みを目印の位置に {[round(v, 4) for v in p_slot]}"
          f"(差 {d:.2e})", flush=True)
    if d > 0.05:
        raise RuntimeError("受け手の組み立てが text 条件と一致しない")

    # 仕事の一覧:(条件, 問題, 表, K または None)
    jobs = []
    for it in items:
        mt = msg_table(it["id"])
        jobs.append(("msg_text", it, mt, None))
        for K in Ks:
            jobs.append((f"msg_codec{K}", it, mt, K))
            jobs.append((f"msg_interp{K}", it, mt, K))
            jobs.append((f"gold_codec{K}", it, it["composed"], K))
        jobs.append((f"wrong_codec{args.wrong_K}", it, msg_table(it["wrong_from"]), args.wrong_K))

    recs = []
    with torch.no_grad():
        for i in range(0, len(jobs), args.bs):
            chunk = jobs[i: i + args.bs]
            rows, meta = [], []
            for cond, it, tab, K in chunk:
                q = {"target": it["target"], "options": it["options"]}
                if not tab:
                    meta.append((cond, it, None, 0))
                    continue
                x, ids = env.features(tab, q)
                if K is None:
                    slots = env.emb(torch.tensor(ids, device=dev))
                elif cond.startswith("msg_interp"):
                    slots = interp(x, K)
                else:
                    xp, pad = ct.pad_batch([x], dev)
                    slots = codecs[K](xp, pad)[0]
                rows.append((slots, q))
                meta.append((cond, it, len(rows) - 1, len(ids) if K is None else K))
            p4s = torch.softmax(env.logits4(rows), -1).cpu().tolist() if rows else []
            for cond, it, j, slots_n in meta:
                p = p4s[j] if j is not None else [0.25] * 4
                pred = LETTERS[max(range(4), key=lambda k: p[k])] if j is not None else "-"
                recs.append({"id": it["id"], "cond": cond, "n_pairs": it["n_pairs"], "answer": it["answer"], "p4": p,
                             "p_correct": p[LETTERS.index(it["answer"])], "pred": pred,
                             "correct": int(pred == it["answer"]), "slots": slots_n, "no_pairs": int(j is None)})
            if (i // args.bs) % 10 == 0:
                print(f"[{min(i + args.bs, len(jobs))}/{len(jobs)}]", flush=True)
    with open(os.path.join(args.out, "preds.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
