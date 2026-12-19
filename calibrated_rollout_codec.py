#!/usr/bin/env python
"""改良版 VW を通しで測る(12/13 作成):送り手の latent rollout → 学習済み codec(第 2 版)で K 本 → 受け手

学習はしない。
送り手:calibrated_rollout.py と同じ。表を読み(問題は見ない)、latent rollout を T step(既定 T = 表のトークン数 + 8)。
        毎 step「次の入力として戻したベクトル」の列 x_1..x_T を作る。戻し方(--feedbacks)は vw / soft / hard。
        --trim im_end(既定):一番確率の高いトークンが <|im_end|> になった step で切る(書き写しが終わった後の余分な step を
        codec に入れない)。vw は表を書けないので切れず、T 本のまま。
codec :codec_train.py の第 2 版(runs_codec/v2_k{K}/codec.pt、表の埋め込みで学習、線形補間 + 学習した差分)をそのまま使う。
受け手:codec_train.Env.logits4(calibrated_pilot.py の text 条件と同じ文面で、表の位置に置く。位置は連番)。考えずに答える。

条件(すべて logprob):
  text            表をテキストで見せる(上限)
  table_codec{K}  表の埋め込みを codec で K 本(⑤ の第 2 版を同じ問題で測り直したもの。比べる相手)
  roll_direct     戻したベクトルを詰めずに全部置く(⑦ と同じ中身を、codec と同じ受け手の組み立てで)
  roll_codec{K}   戻したベクトルを codec で K 本(改良版 VW の本体)
  roll_interp{K}  戻したベクトルを学習なしの線形補間で K 本(VW の _resample_tokens と同じ)
  wrong_codec{K}  同じ n の別の問題(wrong_from)の rollout を codec で K 本(--wrong_K だけ。偶然の水準になるはず)

使い方(リポジトリ直下で。calibrated_rollout.py・codec_train.py と同じ場所):
  CUDA_VISIBLE_DEVICES=0 python calibrated_rollout_codec.py --out analysis/rollout_codec_smoke --limit_per_n 2 --only_n 1,4,16
  CUDA_VISIBLE_DEVICES=0 python calibrated_rollout_codec.py --out analysis/rollout_codec
  python calibrated_rollout_codec.py --out analysis/rollout_codec --summary_only
"""
import argparse
import json
import math
import os
import re
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrated_pilot as cp  # noqa: E402
import calibrated_paths as P  # noqa: E402

LETTERS = cp.LETTERS
BASES = ["text", "table_codec", "roll_direct", "roll_codec", "roll_interp", "wrong_codec"]


def cond_key(c):
    base = re.sub(r"\d+$", "", c)
    k = int(re.findall(r"\d+$", c)[0]) if re.findall(r"\d+$", c) else 0
    return (BASES.index(base) if base in BASES else 9, k)


# ---------------------------------------------------------------- 集計

def summarize(out):
    rows = [json.loads(l) for l in open(os.path.join(out, "preds.jsonl")) if l.strip()]
    cfg = json.load(open(os.path.join(out, "config.json")))
    ns = sorted({r["n_pairs"] for r in rows})
    g = defaultdict(list)
    for r in rows:
        g[(r["feedback"], r["cond"], r["n_pairs"])].append(r)
    lines = [f"# {out}", "",
             f"改良版 VW の通し:送り手の rollout(プロンプト {cfg['prompt']}、思考 {cfg['think_mode_used']}、"
             f"T = 表のトークン数 + {cfg['extra_steps']}、切り方 {cfg['trim']})→ codec 第 2 版で K 本 → 受け手(考えない)。"
             f"self の正答率 %(各 n の問題数は下)", ""]
    hdr = f"{'戻し方':6s} {'cond':16s} " + " ".join(f"{'n=' + str(n):>6s}" for n in ns) + "   入れる数(平均)"
    for fb in [f for f in ["-", "hard", "soft", "vw"] if any(k[0] == f for k in g)]:
        lines += [f"## 戻し方 {fb}" if fb != "-" else "## rollout なし(比べる相手)", hdr]
        conds = sorted({k[1] for k in g if k[0] == fb}, key=cond_key)
        for c in conds:
            cells, slots = [], []
            for n in ns:
                rs = g.get((fb, c, n), [])
                cells.append(f"{100 * sum(r['correct'] for r in rs) / len(rs):6.0f}" if rs else f"{'-':>6s}")
                slots += [r["slots"] for r in rs]
            lines.append(f"{fb:6s} {c:16s} " + " ".join(cells) + f"   {sum(slots) / max(1, len(slots)):.0f}")
        # rollout の中身(logit lens の組の一致)と、使った step 数
        if fb != "-":
            lp, tu = [], []
            for n in ns:
                rs = g.get((fb, "roll_direct", n), [])
                lp.append(f"{sum(r['lens_pairs'] for r in rs) / len(rs):6.2f}" if rs else f"{'-':>6s}")
                tu.append(f"{sum(r['slots'] for r in rs) / len(rs):6.0f}" if rs else f"{'-':>6s}")
            lines.append(f"{fb:6s} {'(lens組)':16s} " + " ".join(lp))
            lines.append(f"{fb:6s} {'(rollout 本数)':16s} " + " ".join(tu))
        lines.append("")
    cnt = defaultdict(int)
    for r in rows:
        if r["cond"] == "text":
            cnt[r["n_pairs"]] += 1
    lines += ["問題数:" + "、".join(f"n = {n} は {cnt[n]}" for n in ns),
              "入れる数 = 受け手に置いたベクトルの数(codec・interp は K、direct は rollout の本数、text はトークン数)",
              "lens組 = rollout の logit lens に表の「a → b」がそのまま出た割合"]
    txt = "\n".join(lines)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


# ---------------------------------------------------------------- 本体

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--data", default="data/calibrated/main.jsonl")
    ap.add_argument("--only_n", default="1,2,4,8,16,32")
    ap.add_argument("--limit_per_n", type=int, default=0)
    ap.add_argument("--codecs", default="runs_codec/v2_k{K}/codec.pt", help="{K} を K に置き換える")
    ap.add_argument("--Ks", default="8,16,32,64")
    ap.add_argument("--wrong_K", type=int, default=64)
    ap.add_argument("--feedbacks", default="hard,soft,vw")
    ap.add_argument("--soft_temp", type=float, default=1.0)
    ap.add_argument("--prompt", default="copy", choices=["read", "copy"])
    ap.add_argument("--think_mode", default="auto", choices=["auto", "open", "closed"])
    ap.add_argument("--steps", default="table")
    ap.add_argument("--extra_steps", type=int, default=8)
    ap.add_argument("--trim", default="im_end", choices=["im_end", "none"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--summary_only", action="store_true")
    args = ap.parse_args()
    if args.summary_only:
        summarize(args.out)
        return
    Ks = [int(k) for k in args.Ks.split(",")]
    for p in [args.data] + [args.codecs.format(K=k) for k in Ks]:
        if not os.path.exists(p):
            sys.exit(f"{p} がない")
    if args.wrong_K not in Ks:
        sys.exit("--wrong_K は --Ks の中から選ぶ")
    os.makedirs(args.out, exist_ok=True)
    lock = os.path.join(args.out, ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        sys.exit(f"{lock} がある。別のプロセスが同じ --out に書いている可能性がある(違うなら消してやり直す)")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        run(args, Ks)
    finally:
        os.remove(lock)
    summarize(args.out)


def run(args, Ks):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import codec_train as ct
    import calibrated_rollout as cr
    import rollout_collapse as rc

    all_items = [json.loads(l) for l in open(args.data) if l.strip()]
    id2item = {it["id"]: it for it in all_items}
    items = P.select_items(all_items, args.only_n, args.limit_per_n)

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
    lm, lm_path = rc.get_lm(model)
    lm_head = model.get_output_embeddings()
    Ew = lm.get_input_embeddings().weight.float()
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    tm = cr.think_mode_of(args)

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
        print(f"[codec] K {K}:step {ck['step']}、n_max {ck['n_max']}、init {a.get('init')}、max_in {a['max_in']}", flush=True)
    max_in = min(c.max_in for c in codecs.values())

    def interp(x, K):
        return F.interpolate(x.t().unsqueeze(0), size=K, mode="linear", align_corners=False)[0].t()

    @torch.no_grad()
    def rollout(ids_list, T, feedback):
        ids = torch.tensor([ids_list], device=dev)
        x0 = lm.get_input_embeddings()(ids)
        out = lm(inputs_embeds=x0, use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1:, :]
        fed, top = [], []
        for t in range(T):
            logits = lm_head(h)[0, 0].float()
            top.append(int(logits.argmax()))
            if feedback == "vw":
                x = h.float()
                x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6) * emb_norm
            elif feedback == "soft":
                x = (torch.softmax(logits / args.soft_temp, -1) @ Ew).view(1, 1, -1)
            else:
                x = Ew[top[-1]].view(1, 1, -1)
            fed.append(x[0, 0])
            if t < T - 1:
                o = lm(inputs_embeds=x.to(x0.dtype), past_key_values=past, use_cache=True)
                past, h = o.past_key_values, o.last_hidden_state[:, -1:, :]
        fed = torch.stack(fed)
        n_keep = len(top)
        if args.trim == "im_end" and im_end in top:
            n_keep = top.index(im_end)
        return fed[: max(1, n_keep)], top[: max(1, n_keep)]

    cache = {}

    def get_roll(iid, fb):
        if (iid, fb) not in cache:
            tab = id2item[iid]["table"]
            s = cr.sender_text(proc, tab, args, thinking)
            ids_list, span = P.table_span(tok, s, tab)
            vecs, top = rollout(ids_list, cr.n_steps(args, len(span)), fb)
            if vecs.shape[0] > max_in:
                raise RuntimeError(f"rollout {vecs.shape[0]} 本が codec の max_in {max_in} を超える")
            _, ratio, pairs = cr.lens_metrics(tok, top, tab)
            cache[(iid, fb)] = (vecs, pairs)
        return cache[(iid, fb)]

    # ---- 自己点検:(1) 受け手の組み立て(案 A と同じ)(2) hard の rollout と generate
    it0 = items[0]
    q0 = {"target": it0["target"], "options": it0["options"]}
    p_text = cp.letter_logprobs(model, tok, env.sender_prompt(it0["table"], q0), args.device)
    _, ids0 = env.features(it0["table"], q0)
    with torch.no_grad():
        p_slot = torch.softmax(env.logits4([(env.emb(torch.tensor(ids0, device=dev)), q0)]), -1)[0].tolist()
    d = max(abs(a - b) for a, b in zip(p_text, p_slot))
    print(f"[selfcheck] (1) text と表の埋め込みを目印の位置に置いたものの差 {d:.2e}(0 に近いはず)", flush=True)
    if d > 0.05:
        raise RuntimeError("受け手の組み立てが text 条件と一致しない")
    s = cr.sender_text(proc, it0["table"], args, thinking)
    ids_list, span = P.table_span(tok, s, it0["table"])
    T0 = min(24, cr.n_steps(args, len(span)))
    _, top0 = rollout(ids_list, T0, "hard")
    with torch.no_grad():
        ids = torch.tensor([ids_list], device=dev)
        g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=T0,
                           do_sample=False)[0, ids.shape[1]:].tolist()
    m = next((i for i, (a, b) in enumerate(zip(top0, g)) if a != b), min(len(top0), len(g)))
    print(f"[selfcheck] (2) hard の rollout(切った後 {len(top0)} 本)と generate が先頭から一致した数 {m}"
          f"\n            rollout:{tok.decode(top0)!r}\n            generate:{tok.decode(g)!r}", flush=True)
    if m == 0:
        raise RuntimeError("rollout の最初のトークンから generate と違う")

    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**vars(args), "think_mode_used": tm, "emb_norm": emb_norm, "lm_path": lm_path,
                   "n_items": len(items)}, f, ensure_ascii=False, indent=1)

    # ---- 仕事の一覧:(戻し方, 条件, 問題, ベクトルを作る関数, K, lens)
    fbs = args.feedbacks.split(",")
    recs = []
    t0 = time.time()

    def score(jobs):
        for i in range(0, len(jobs), args.bs):
            chunk = jobs[i: i + args.bs]
            rows = []
            for fb, cond, it, slots, nslot, lens in chunk:
                rows.append((slots, {"target": it["target"], "options": it["options"]}))
            with torch.no_grad():
                p4s = torch.softmax(env.logits4(rows), -1).cpu().tolist()
            for (fb, cond, it, slots, nslot, lens), p in zip(chunk, p4s):
                pred = LETTERS[max(range(4), key=lambda k: p[k])]
                recs.append({"id": it["id"], "feedback": fb, "cond": cond, "n_pairs": it["n_pairs"],
                             "answer": it["answer"], "p4": p, "p_correct": p[LETTERS.index(it["answer"])],
                             "pred": pred, "correct": int(pred == it["answer"]), "slots": nslot, "lens_pairs": lens})

    with torch.no_grad():
        # rollout なし(比べる相手)
        jobs = []
        for it in items:
            q = {"target": it["target"], "options": it["options"]}
            x, ids = env.features(it["table"], q)
            jobs.append(("-", "text", it, env.emb(torch.tensor(ids, device=dev)), len(ids), None))
            xp, pad = ct.pad_batch([x], dev)
            for K in Ks:
                jobs.append(("-", f"table_codec{K}", it, codecs[K](xp, pad)[0], K, None))
        score(jobs)
        print(f"[run] rollout なし 完了({(time.time() - t0) / 60:.1f} 分)", flush=True)
        # 戻し方ごと
        for fb in fbs:
            jobs = []
            for j, it in enumerate(items):
                vecs, pairs = get_roll(it["id"], fb)
                jobs.append((fb, "roll_direct", it, vecs, vecs.shape[0], pairs))
                xp, pad = ct.pad_batch([vecs], dev)
                for K in Ks:
                    jobs.append((fb, f"roll_codec{K}", it, codecs[K](xp, pad)[0], K, pairs))
                    jobs.append((fb, f"roll_interp{K}", it, interp(vecs, K), K, pairs))
                wv, wp = get_roll(it["wrong_from"], fb)
                xw, padw = ct.pad_batch([wv], dev)
                jobs.append((fb, f"wrong_codec{args.wrong_K}", it, codecs[args.wrong_K](xw, padw)[0], args.wrong_K, wp))
                if (j + 1) % 20 == 0:
                    print(f"[run] {fb}:rollout {j + 1}/{len(items)}({(time.time() - t0) / 60:.1f} 分)", flush=True)
            score(jobs)
            print(f"[run] {fb} 完了({(time.time() - t0) / 60:.1f} 分)", flush=True)

    with open(os.path.join(args.out, "preds.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
