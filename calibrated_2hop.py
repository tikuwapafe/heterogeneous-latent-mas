#!/usr/bin/env python
"""Calibrated regime の 2 段の表(試行)。送り手が先に考えてつなぐ意味がある課題か、テキストだけで確かめる

非公開情報 = 表 1(第 1 の文字列 → 第 2 の文字列、n 組)と表 2(第 2 → 第 3、n 組)。どれもランダムな 7 文字。
問題:対象の第 3 の文字列に、2 つの表をたどって対応する第 1 の文字列はどれか(4 択)。
表 2 の行の順番は表 1 とは別に並べ替えてある(行の位置を揃えるだけでは解けないように)。

条件(--conds):
  two       表 1 と表 2 を両方見せる(受け手が自分でつなぐ)
  composed  つないだ表(第 1 → 第 3)だけを見せる(1 段。送り手が先につないで渡した場合の上限)
  t1        表 1 だけ / t2  表 2 だけ(片方だけでは解けないことの確認。偶然の水準になるはず)
  none      表なし / wrong  同じ n の別の問題の表 1・表 2(偶然の水準になるはず)

採点(--mode):calibrated_pilot.py と同じ。logprob = 思考を空で閉じ「Answer:」の直後の A〜D の確率(考えずに答える)、
gen = 普通に生成させて最後の答えを読む(greedy。Thinking モデルは考えてから答える)。

判断の目安:two の logprob が低く、two の gen と composed が高ければ、「送り手が先に考えてつないでおく」価値がある。

使い方(リポジトリ直下で。calibrated_pilot.py の関数を使う):
  python calibrated_2hop.py --dry_run --out analysis/calibrated_2hop/dry          # データを作ってプロンプトを表示(GPU なし)
  CUDA_VISIBLE_DEVICES=0 python calibrated_2hop.py --out analysis/calibrated_2hop/logprob --mode logprob
  CUDA_VISIBLE_DEVICES=1 python calibrated_2hop.py --out analysis/calibrated_2hop/gen --mode gen \\
      --conds two,composed --limit_per_n 10
  python calibrated_2hop.py --out analysis/calibrated_2hop/logprob --summary_only
"""
import argparse
import json
import math
import os
import random
import string
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrated_pilot as cp  # noqa: E402  (chat・close_thinking・letter_logprobs・generate・parse_answer・wilson)

LETTERS = cp.LETTERS
COND_ORDER = ["two", "composed", "t1", "t2", "none", "wrong"]


# ---------------------------------------------------------------- データ

def make_items(n_list, per, k, seed):
    rng = random.Random(seed)
    items = []
    for n in n_list:
        for j in range(per):
            used = set()

            def fresh():
                while True:
                    s = "".join(rng.choice(string.ascii_lowercase) for _ in range(k))
                    if s not in used:
                        used.add(s)
                        return s

            A = [fresh() for _ in range(n)]
            B = [fresh() for _ in range(n)]
            C = [fresh() for _ in range(n)]
            t1 = [[A[i], B[i]] for i in range(n)]
            t2 = [[B[i], C[i]] for i in range(n)]
            rng.shuffle(t1)
            rng.shuffle(t2)  # 表 1 とは別の順番(行の位置で対応が分からないように)
            comp = [[a, C[A.index(a)]] for a, _ in t1]  # つないだ表は表 1 と同じ順番
            qi = rng.randrange(n)
            others = [A[i] for i in range(n) if i != qi]
            distract = rng.sample(others, 3) if len(others) >= 3 else others + [fresh() for _ in range(3 - len(others))]
            rng.shuffle(distract)
            pos = j % 4  # 正解の位置は n ごとに A〜D で均等
            options = distract[:pos] + [A[qi]] + distract[pos:]
            items.append({"id": f"h{n}_{j:03d}", "n_pairs": n, "len": k, "t1": t1, "t2": t2, "composed": comp,
                          "target": C[qi], "options": options, "answer": LETTERS[options.index(A[qi])]})
    by_n = defaultdict(list)
    for it in items:
        by_n[it["n_pairs"]].append(it)
    for lst in by_n.values():
        for i, it in enumerate(lst):
            it["wrong_from"] = lst[(i + 1) % len(lst)]["id"]
    return items


def load_or_make(args):
    if os.path.exists(args.data):
        items = [json.loads(l) for l in open(args.data) if l.strip()]
        print(f"[data] 既存のデータを使う:{args.data}({len(items)} 問)")
        return items
    n_list = [int(v) for v in args.n_pairs.split(",")]
    items = make_items(n_list, args.per, args.str_len, args.seed)
    os.makedirs(os.path.dirname(args.data) or ".", exist_ok=True)
    with open(args.data, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"[data] 作成:{args.data}({len(items)} 問、n = {n_list}、各 {args.per} 問、seed {args.seed})")
    return items


# ---------------------------------------------------------------- プロンプト

def question_text(it):
    opts = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, it["options"]))
    return (f"Which first string corresponds to \"{it['target']}\"?\n{opts}\n\n"
            "Answer with a single letter (A, B, C, or D).")


def user_prompt(it, cond, id2item):
    src = id2item[it["wrong_from"]] if cond == "wrong" else it
    two_head = ("You are given two private lookup tables. Table 1 maps first strings to second strings. "
                "Table 2 maps second strings to third strings. A first string corresponds to a third string "
                "if Table 1 maps it to a second string that Table 2 maps to that third string.\n\n")
    if cond in ("two", "wrong"):
        body = (two_head + f"Table 1:\n{cp.table_text(src['t1'])}\n\nTable 2:\n{cp.table_text(src['t2'])}\n\n")
    elif cond == "t1":
        body = (two_head + f"Table 1:\n{cp.table_text(it['t1'])}\n\nTable 2: (not available)\n\n")
    elif cond == "t2":
        body = (two_head + f"Table 1: (not available)\n\nTable 2:\n{cp.table_text(it['t2'])}\n\n")
    elif cond == "composed":
        body = ("You are given a private lookup table. Each line maps a first string to the third string "
                f"it corresponds to.\n\nTable:\n{cp.table_text(it['composed'])}\n\n")
    elif cond == "none":
        body = ("Two private lookup tables connect first strings to third strings, but you cannot see them. "
                "Give your best guess.\n\n")
    else:
        raise ValueError(cond)
    return body + question_text(it)


# ---------------------------------------------------------------- 集計

def summarize(out):
    rows = [json.loads(l) for l in open(os.path.join(out, "preds.jsonl")) if l.strip()]
    g = defaultdict(list)
    for r in rows:
        g[(r["cond"], r["n_pairs"])].append(r)
    lines = [f"# {out}", "", f"モデル {rows[0].get('model')}、採点 {rows[0].get('mode')}", "",
             f"{'cond':9s} {'n':>3s} {'問題':>4s} {'正答率':>7s} {'95%区間':>15s} {'p(正解)':>8s} {'bit':>6s} "
             f"{'考え終われた':>8s} {'答えなし':>6s} {'生成長':>6s}  予測の分布"]
    key = lambda x: (COND_ORDER.index(x[0]) if x[0] in COND_ORDER else 9, x[1])
    for (cond, n) in sorted(g, key=key):
        rs = g[(cond, n)]
        k = sum(r["correct"] for r in rs)
        lo, hi = cp.wilson(k, len(rs))
        pc = [r["p_correct"] for r in rs if r.get("p_correct") is not None]
        pcs = f"{sum(pc)/len(pc):8.3f}" if pc else f"{'-':>8s}"
        bits = f"{2 + sum(math.log2(max(p, 1e-12)) for p in pc)/len(pc):6.2f}" if pc else f"{'-':>6s}"
        dn = [r["think_done"] for r in rs if r.get("think_done") is not None]
        dns = f"{100*sum(dn)/len(dn):7.1f}%" if dn else f"{'-':>8s}"
        na = sum(r["pred"] is None for r in rs)
        gl = [r["gen_tokens"] for r in rs if r.get("gen_tokens") is not None]
        gls = f"{sum(gl)/len(gl):6.0f}" if gl else f"{'-':>6s}"
        dist = Counter(r["pred"] for r in rs)
        dist_s = " ".join(f"{L}:{dist.get(L, 0)}" for L in LETTERS) + (f" なし:{dist.get(None, 0)}" if dist.get(None) else "")
        lines.append(f"{cond:9s} {n:3d} {len(rs):4d} {100*k/len(rs):6.1f}% [{100*lo:5.1f}, {100*hi:5.1f}] "
                     f"{pcs} {bits} {dns} {na:6d} {gls}  {dist_s}")
    lines += ["", "bit = 2 + 平均 log2 p(正解)(logprob のとき)。偶然 0、完全 2。外れに自信があると負"]
    txt = "\n".join(lines)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


# ---------------------------------------------------------------- 本体

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--data", default="data/calibrated/twohop.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="logprob", choices=["logprob", "gen"])
    ap.add_argument("--conds", default="two,composed,t1,t2,none,wrong")
    ap.add_argument("--n_pairs", default="4,8,16", help="データを作るときの組の数")
    ap.add_argument("--per", type=int, default=20)
    ap.add_argument("--str_len", type=int, default=7)
    ap.add_argument("--seed", type=int, default=1, help="データの seed(Calibrated の 1 段の表は seed 0)")
    ap.add_argument("--limit_per_n", type=int, default=0)
    ap.add_argument("--only_n", default="")
    ap.add_argument("--thinking", default="auto", choices=["auto", "yes", "no"])
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="モデルを読まずに、データ作成とプロンプトの表示だけ")
    args = ap.parse_args()

    if args.summary_only:
        summarize(args.out)
        return

    items = load_or_make(args)
    id2item = {it["id"]: it for it in items}
    if args.only_n:
        keep = {int(v) for v in args.only_n.split(",")}
        items = [it for it in items if it["n_pairs"] in keep]
    if args.limit_per_n:
        cnt, sel = Counter(), []
        for it in items:
            if cnt[it["n_pairs"]] < args.limit_per_n:
                sel.append(it)
                cnt[it["n_pairs"]] += 1
        items = sel
    conds = args.conds.split(",")
    for c in conds:
        if c not in COND_ORDER:
            sys.exit(f"--conds に知らない条件:{c}")
    thinking = ("thinking" in args.model.lower()) if args.thinking == "auto" else (args.thinking == "yes")

    if args.dry_run:
        it = items[0]
        for c in conds:
            print(f"==== cond = {c}(n = {it['n_pairs']}、正解 {it['answer']})====\n{user_prompt(it, c, id2item)}\n")
        return

    os.makedirs(args.out, exist_ok=True)
    lock = os.path.join(args.out, ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        sys.exit(f"{lock} がある。別のプロセスが同じ --out に書いている可能性がある(違うなら消してやり直す)")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        run(args, items, id2item, conds, thinking)
    finally:
        os.remove(lock)
    summarize(args.out)


def run(args, items, id2item, conds, thinking):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    path = os.path.join(args.out, "preds.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            if l.strip():
                r = json.loads(l)
                done.add((r["id"], r["cond"]))
    todo = [(it, c) for c in conds for it in items if (it["id"], c) not in done]
    print(f"[run] {args.model}、採点 {args.mode}、thinking {thinking}、残り {len(todo)}(済み {len(done)})", flush=True)

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    proc = AutoProcessor.from_pretrained(args.model)
    try:
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype)
    model.to(args.device).eval()
    tok = proc.tokenizer

    t0 = time.time()
    with open(path, "a") as f:
        for i, (it, c) in enumerate(todo):
            s = cp.chat(proc, user_prompt(it, c, id2item))
            rec = {"id": it["id"], "cond": c, "n_pairs": it["n_pairs"], "answer": it["answer"],
                   "model": args.model, "mode": args.mode}
            if args.mode == "logprob":
                s2 = cp.close_thinking(s, thinking)
                if i == 0:
                    print("---- 1 問目の入力 ----\n" + s2 + "\n----", flush=True)
                p4 = cp.letter_logprobs(model, tok, s2, args.device)
                pred = LETTERS[max(range(4), key=lambda j: p4[j])]
                rec.update({"p4": p4, "p_correct": p4[LETTERS.index(it["answer"])], "pred": pred, "think_done": None})
            else:
                if i == 0:
                    print("---- 1 問目の入力 ----\n" + s + "\n----", flush=True)
                text, ntok = cp.generate(model, tok, s, args.device, args.max_new_tokens)
                pred, tdone = cp.parse_answer(text)
                rec.update({"pred": pred, "p_correct": None, "think_done": tdone if thinking else None,
                            "gen_tokens": ntok, "text": text})
            rec["correct"] = int(rec["pred"] == it["answer"])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 10 == 0 or i == 0:
                el = time.time() - t0
                print(f"[{i + 1}/{len(todo)}] {el / 60:.1f} 分(1 問 {el / (i + 1):.1f} 秒)", flush=True)


if __name__ == "__main__":
    main()
