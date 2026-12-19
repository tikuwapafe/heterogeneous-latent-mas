#!/usr/bin/env python
"""Calibrated regime(Cheng et al. arXiv:2608.04893 の設定)を数問で試す

非公開情報 = ランダムな 7 文字の文字列の対応表(n 組)。受け手は「対象の文字列に対応するのは
どれか」を 4 択で答える。受け手は質問(対象の文字列と 4 つの選択肢)を知っていて、対応表だけが
送り手の非公開情報。組の数 n で非公開情報の量を変える。

まず確かめること:テキストで対応表を見せたとき(上限)に、受け手のモデルが解けるか。
上限が偶然の水準(25%)より十分高くないと、情報量の曲線は描けない。

条件(--conds):
  text  対応表をテキストで見せる(上限)
  none  対応表なし(偶然の水準。選択肢の位置の偏りも分かる)
  wrong 同じ n の別の問題の対応表を見せる(表を読んでいるかの確認。対象の文字列が表にないので
        偶然の水準か、それ以下になるはず)

採点(--mode):
  logprob  思考を空で閉じさせ、「Answer:」の直後の A〜D の確率で採点(生成なし、速い)。
           Thinking モデルでは「考えずに答えた」ときの成績になる
  gen      普通に生成させて最後の答えを読む(greedy。Thinking モデルは長くかかる)

データは --data に保存し、次からは同じものを使う(後の実験 — 埋め込み・8 層目・VW — でも同じ問題を
使えるように)。

使い方:
  # 速い確認(数分〜数十分)
  CUDA_VISIBLE_DEVICES=0 python calibrated_pilot.py --model Qwen/Qwen3-VL-2B-Thinking \
      --data data/calibrated/pilot.jsonl --out analysis/calibrated_pilot/q2b_logprob --mode logprob

  # 生成で上限を確かめる(text だけ、各 n 10 問)
  CUDA_VISIBLE_DEVICES=1 python calibrated_pilot.py --model Qwen/Qwen3-VL-2B-Thinking \
      --data data/calibrated/pilot.jsonl --out analysis/calibrated_pilot/q2b_gen --mode gen \
      --conds text --limit_per_n 10 --max_new_tokens 4096

  # 集計だけ
  python calibrated_pilot.py --out analysis/calibrated_pilot/q2b_logprob --summary_only

注意:
- n < 4 のときは、表にない文字列を足して選択肢を 4 つにする(表があれば消去で解ける)
- 1 問ずつ処理する(バッチにしない)。途中で止めても preds.jsonl から再開する
"""
import argparse
import json
import math
import os
import random
import re
import string
import sys
import time
from collections import Counter, defaultdict

import torch

LETTERS = "ABCD"


# ---------------------------------------------------------------- データ

def rand_str(rng, k):
    return "".join(rng.choice(string.ascii_lowercase) for _ in range(k))


def make_items(n_pairs_list, per, k, seed):
    rng = random.Random(seed)
    items = []
    for n in n_pairs_list:
        for j in range(per):
            used = set()

            def fresh():
                while True:
                    s = rand_str(rng, k)
                    if s not in used:
                        used.add(s)
                        return s

            keys = [fresh() for _ in range(n)]
            vals = [fresh() for _ in range(n)]
            qi = rng.randrange(n)
            others = [keys[i] for i in range(n) if i != qi]
            if len(others) >= 3:
                distract = rng.sample(others, 3)
            else:
                distract = others + [fresh() for _ in range(3 - len(others))]
            # 正解の位置は n ごとに A〜D を均等に回す(位置の偏りと、モデルの文字の癖が混ざらないように)
            rng.shuffle(distract)
            pos = j % 4
            options = distract[:pos] + [keys[qi]] + distract[pos:]
            items.append({
                "id": f"n{n}_{j:03d}", "n_pairs": n, "len": k,
                "table": [[a, b] for a, b in zip(keys, vals)],
                "target": vals[qi], "options": options,
                "answer": LETTERS[options.index(keys[qi])],
            })
    # wrong 条件用:同じ n の別の問題の表
    by_n = defaultdict(list)
    for it in items:
        by_n[it["n_pairs"]].append(it)
    for n, lst in by_n.items():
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

def table_text(table):
    return "\n".join(f"{a} → {b}" for a, b in table)


def question_text(it):
    opts = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, it["options"]))
    return (f"Which source string maps to \"{it['target']}\"?\n{opts}\n\n"
            "Answer with a single letter (A, B, C, or D).")


def user_prompt(it, cond, id2item):
    if cond == "text":
        tab = it["table"]
    elif cond == "wrong":
        tab = id2item[it["wrong_from"]]["table"]
    elif cond == "none":
        tab = None
    else:
        raise ValueError(cond)
    if tab is None:
        return ("A private lookup table maps source strings to target strings, but you cannot see it. "
                "Give your best guess.\n\n" + question_text(it))
    return ("You are given a private lookup table. Each line maps a source string to a target string.\n\n"
            f"Table:\n{table_text(tab)}\n\n" + question_text(it))


def chat(proc, text):
    messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    try:
        return proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    except Exception:
        messages = [{"role": "user", "content": text}]
        return proc.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def close_thinking(s, thinking):
    """思考を空で閉じ、答えの書き出しまで置く(logprob モード用)"""
    if thinking:
        if s.rstrip().endswith("<think>"):
            s = s.rstrip() + "\n\n</think>\n\n"
        elif "<think>" not in s[-50:]:
            s = s + "<think>\n\n</think>\n\n"
    return s + "Answer:"


# ---------------------------------------------------------------- 採点

@torch.no_grad()
def letter_logprobs(model, tok, s, device):
    ids = tok(s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    cands = [tok(" " + L, add_special_tokens=False)["input_ids"] for L in LETTERS]
    if all(len(c) == 1 for c in cands):
        logits = model(input_ids=ids).logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)
        vals = torch.stack([lp[c[0]] for c in cands])
    else:  # 複数トークンになる場合は続きの対数確率の和
        vals = []
        for c in cands:
            full = torch.cat([ids, torch.tensor([c], device=device)], 1)
            lp = torch.log_softmax(model(input_ids=full).logits[0].float(), -1)
            L0 = ids.shape[1]
            vals.append(sum(lp[L0 - 1 + t, c[t]] for t in range(len(c))))
        vals = torch.stack(vals)
    # 4 つの中で正規化
    p4 = torch.softmax(vals, -1)
    return p4.cpu().tolist()


ANS_PATTERNS = [
    r"[Aa]nswer\s*(?:is)?\s*[:：]?\s*\**\(?([ABCD])\b",
    r"\\boxed\{\s*([ABCD])\s*\}",
    r"^\s*\**\(?([ABCD])\)?[\.\):]?\**\s*$",
]


def parse_answer(text):
    done = "</think>" in text
    body = text.split("</think>")[-1] if done else text
    for pat in ANS_PATTERNS:
        m = re.findall(pat, body, flags=re.M)
        if m:
            return m[-1], done
    m = re.findall(r"\b([ABCD])\b", body)
    return (m[-1] if m else None), done


@torch.no_grad()
def generate(model, tok, s, device, max_new_tokens):
    enc = tok(s, add_special_tokens=False, return_tensors="pt").to(device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[0, enc["input_ids"].shape[1]:]
    return tok.decode(gen, skip_special_tokens=False), int(gen.shape[0])


# ---------------------------------------------------------------- 集計

def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def summarize(out):
    path = os.path.join(out, "preds.jsonl")
    rows = [json.loads(l) for l in open(path) if l.strip()]
    g = defaultdict(list)
    for r in rows:
        g[(r["cond"], r["n_pairs"])].append(r)
    lines = [f"# {out}", "", f"モデル {rows[0].get('model')}、採点 {rows[0].get('mode')}", ""]
    hdr = f"{'cond':6s} {'n':>3s} {'問題':>4s} {'正答率':>7s} {'95%区間':>15s} {'p(正解)':>8s} {'bit':>6s} {'考え終われた':>8s} {'答えなし':>6s}  予測の分布"
    lines.append(hdr)
    for (cond, n) in sorted(g, key=lambda x: (["text", "none", "wrong"].index(x[0]) if x[0] in ["text", "none", "wrong"] else 9, x[1])):
        rs = g[(cond, n)]
        k = sum(r["correct"] for r in rs)
        lo, hi = wilson(k, len(rs))
        pc = [r["p_correct"] for r in rs if r.get("p_correct") is not None]
        pcs = f"{sum(pc)/len(pc):8.3f}" if pc else f"{'-':>8s}"
        # 情報量の目安:2 + 平均 log2 p(正解)(偶然 0、完全 2 bit。外れに自信があると負になる)
        bits = f"{2 + sum(math.log2(max(p, 1e-12)) for p in pc)/len(pc):6.2f}" if pc else f"{'-':>6s}"
        dn = [r["think_done"] for r in rs if r.get("think_done") is not None]
        dns = f"{100*sum(dn)/len(dn):7.1f}%" if dn else f"{'-':>8s}"
        na = sum(r["pred"] is None for r in rs)
        dist = Counter(r["pred"] for r in rs)
        dist_s = " ".join(f"{L}:{dist.get(L,0)}" for L in LETTERS) + (f" なし:{dist.get(None,0)}" if dist.get(None) else "")
        lines.append(f"{cond:6s} {n:3d} {len(rs):4d} {100*k/len(rs):6.1f}% [{100*lo:5.1f}, {100*hi:5.1f}] {pcs} {bits} {dns} {na:6d}  {dist_s}")
    lines.append("")
    lines.append("bit = 2 + 平均 log2 p(正解)(logprob のとき)。偶然 0、完全 2。外れに自信があると負")
    txt = "\n".join(lines)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


# ---------------------------------------------------------------- 本体

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--data", default="data/calibrated/pilot.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="logprob", choices=["logprob", "gen"])
    ap.add_argument("--conds", default="text,none,wrong")
    ap.add_argument("--n_pairs", default="1,2,4,8", help="データを作るときの組の数")
    ap.add_argument("--per", type=int, default=20, help="データを作るときの n ごとの問題数")
    ap.add_argument("--str_len", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit_per_n", type=int, default=0, help="n ごとに先頭の何問だけ使うか(0 = 全部)")
    ap.add_argument("--only_n", default="", help="使う n(カンマ区切り。空なら全部)")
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
        cnt = Counter()
        sel = []
        for it in items:
            if cnt[it["n_pairs"]] < args.limit_per_n:
                sel.append(it)
                cnt[it["n_pairs"]] += 1
        items = sel
    conds = args.conds.split(",")
    thinking = ("thinking" in args.model.lower()) if args.thinking == "auto" else (args.thinking == "yes")

    if args.dry_run:
        it = next(x for x in items if x["n_pairs"] == max(x["n_pairs"] for x in items))
        for c in conds:
            print(f"==== cond = {c}(正解 {it['answer']})====\n{user_prompt(it, c, id2item)}\n")
        return

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "preds.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            if l.strip():
                r = json.loads(l)
                done.add((r["id"], r["cond"]))
    todo = [(it, c) for c in conds for it in items if (it["id"], c) not in done]
    print(f"[run] {args.model}、採点 {args.mode}、thinking {thinking}、残り {len(todo)}(済み {len(done)})")

    from transformers import AutoProcessor, AutoModelForImageTextToText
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
            s = chat(proc, user_prompt(it, c, id2item))
            rec = {"id": it["id"], "cond": c, "n_pairs": it["n_pairs"], "answer": it["answer"],
                   "model": args.model, "mode": args.mode}
            if args.mode == "logprob":
                s2 = close_thinking(s, thinking)
                if i == 0:
                    print("---- 1 問目の入力 ----\n" + s2 + "\n----")
                p4 = letter_logprobs(model, tok, s2, args.device)
                pred = LETTERS[max(range(4), key=lambda j: p4[j])]
                rec.update({"p4": p4, "p_correct": p4[LETTERS.index(it["answer"])], "pred": pred,
                            "think_done": None})
            else:
                if i == 0:
                    print("---- 1 問目の入力 ----\n" + s + "\n----")
                text, ntok = generate(model, tok, s, args.device, args.max_new_tokens)
                pred, tdone = parse_answer(text)
                rec.update({"pred": pred, "p_correct": None, "think_done": tdone if thinking else None,
                            "gen_tokens": ntok, "text": text})
            rec["correct"] = int(rec["pred"] == it["answer"])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 10 == 0 or i == 0:
                el = time.time() - t0
                print(f"[{i+1}/{len(todo)}] {el/60:.1f} 分(1 問 {el/(i+1):.1f} 秒)", flush=True)
    summarize(args.out)


if __name__ == "__main__":
    main()
