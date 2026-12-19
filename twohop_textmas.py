#!/usr/bin/env python
"""2 段の表の TextMAS:送り手(考える)が問いを知らずに表をつなぎ、つないだ表をテキストで受け手に渡す

データは calibrated_2hop.py と同じ(data/calibrated/twohop.jsonl、n = 4・8・16 各 20 問)。
送り手:表 1 と表 2 を見て、「表 1 のすべての第 1 の文字列について、対応する第 3 の文字列を 'first → third' の
        1 行ずつで書け」と頼まれる。問題(対象と選択肢)は見ない。greedy で考えてから答える(--max_new_tokens)。
メッセージ:送り手の答え(</think> の後)から「7 文字 → 7 文字」の行を取り出したもの。取り出せなければ答えをそのまま。
受け手:calibrated_2hop.py の composed と同じ文面で、表の代わりにメッセージを見て、考えずに答える(logprob)。
条件:self(自分の問題のメッセージ)・wrong(同じ n の別の問題のメッセージ。偶然の水準になるはず)。

記録:送り手の生成トークン数(思考と答え)、メッセージのトークン数、メッセージの組の正しさ(正しい組の割合、
      対象の組が正しいか)、受け手の 4 択の確率。送り手の出力は sender.jsonl に残し、途中から再開できる。

使い方(リポジトリ直下で):
  CUDA_VISIBLE_DEVICES=0 python twohop_textmas.py --out analysis/calibrated_2hop/textmas
  python twohop_textmas.py --out analysis/calibrated_2hop/textmas --summary_only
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
import calibrated_2hop as h2  # noqa: E402

LETTERS = cp.LETTERS
PAIR = re.compile(r"\b([a-z]{7})\s*(?:→|->|=>|:)\s*([a-z]{7})\b")


def sender_prompt(it):
    return ("You are given two private lookup tables. Table 1 maps first strings to second strings. "
            "Table 2 maps second strings to third strings. A first string corresponds to a third string "
            "if Table 1 maps it to a second string that Table 2 maps to that third string.\n\n"
            f"Table 1:\n{cp.table_text(it['t1'])}\n\nTable 2:\n{cp.table_text(it['t2'])}\n\n"
            "For every first string in Table 1, find the third string it corresponds to. "
            "Write the result as a table with one line per first string, in the form \"first → third\", "
            "and nothing else.")


def receiver_prompt(it, message):
    return ("You are given a private lookup table. Each line maps a first string to the third string "
            f"it corresponds to.\n\nTable:\n{message}\n\n" + h2.question_text(it))


def parse_message(text):
    body = text.split("</think>")[-1] if "</think>" in text else text
    body = body.replace("<|im_end|>", "").strip()
    pairs = PAIR.findall(body)
    msg = "\n".join(f"{a} → {c}" for a, c in pairs) if pairs else body
    return msg, pairs


def summarize(out):
    rows = [json.loads(l) for l in open(os.path.join(out, "preds.jsonl")) if l.strip()]
    g = defaultdict(list)
    for r in rows:
        g[(r["cond"], r["n_pairs"])].append(r)
    lines = [f"# {out}", "", "2 段の表の TextMAS(送り手は考えて、つないだ表を書く。受け手は考えずに答える)", "",
             f"{'cond':6s} {'n':>3s} {'問題':>4s} {'正答率':>7s} {'95%区間':>15s} {'p(正解)':>8s} {'bit':>6s} "
             f"{'送り手の生成':>8s} {'考え終われた':>8s} {'メッセージ':>8s} {'正しい組':>8s} {'対象の組':>8s}"]
    for (cond, n) in sorted(g, key=lambda x: (["self", "wrong"].index(x[0]), x[1])):
        rs = g[(cond, n)]
        k = sum(r["correct"] for r in rs)
        lo, hi = cp.wilson(k, len(rs))
        pc = [r["p_correct"] for r in rs]
        bits = 2 + sum(math.log2(max(p, 1e-12)) for p in pc) / len(pc)
        avg = lambda key: sum(r[key] for r in rs) / len(rs)
        lines.append(f"{cond:6s} {n:3d} {len(rs):4d} {100*k/len(rs):6.1f}% [{100*lo:5.1f}, {100*hi:5.1f}] "
                     f"{sum(pc)/len(pc):8.3f} {bits:6.2f} {avg('sender_tokens'):8.0f} {100*avg('sender_done'):7.1f}% "
                     f"{avg('message_tokens'):8.0f} {100*avg('pairs_correct'):7.1f}% {100*avg('target_pair_ok'):7.1f}%")
    lines += ["", "送り手の生成・メッセージはトークン数の平均。正しい組 = メッセージの組のうち正しいものの割合(表 1 の全組に対して)。",
              "対象の組 = 問題の正解の組がメッセージに正しく書かれていた割合。wrong の送り手の欄は donor の値"]
    txt = "\n".join(lines)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--data", default="data/calibrated/twohop.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conds", default="self,wrong")
    ap.add_argument("--only_n", default="")
    ap.add_argument("--limit_per_n", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=8192)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--summary_only", action="store_true")
    args = ap.parse_args()
    if args.summary_only:
        summarize(args.out)
        return
    if not os.path.exists(args.data):
        sys.exit(f"{args.data} がない。先に calibrated_2hop.py を回す")
    all_items = [json.loads(l) for l in open(args.data) if l.strip()]
    id2item = {it["id"]: it for it in all_items}
    items = all_items
    if args.only_n:
        keep = {int(v) for v in args.only_n.split(",")}
        items = [it for it in items if it["n_pairs"] in keep]
    if args.limit_per_n:
        cnt, sel = defaultdict(int), []
        for it in items:
            if cnt[it["n_pairs"]] < args.limit_per_n:
                sel.append(it)
                cnt[it["n_pairs"]] += 1
        items = sel
    conds = args.conds.split(",")
    os.makedirs(args.out, exist_ok=True)
    lock = os.path.join(args.out, ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        sys.exit(f"{lock} がある。別のプロセスが同じ --out に書いている可能性がある(違うなら消してやり直す)")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        run(args, items, id2item, conds)
    finally:
        os.remove(lock)
    summarize(args.out)


def run(args, items, id2item, conds):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    proc = AutoProcessor.from_pretrained(args.model)
    try:
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype)
    model.to(args.device).eval()
    tok = proc.tokenizer
    thinking = "thinking" in args.model.lower()

    # ---- 送り手(問題ごとに 1 回。wrong の donor も含めて、必要な問題すべて)
    spath = os.path.join(args.out, "sender.jsonl")
    sent = {}
    if os.path.exists(spath):
        for l in open(spath):
            if l.strip():
                r = json.loads(l)
                sent[r["id"]] = r
    need = []
    for it in items:
        for c in conds:
            sid = it["wrong_from"] if c == "wrong" else it["id"]
            if sid not in sent and sid not in need:
                need.append(sid)
    print(f"[sender] 残り {len(need)}(済み {len(sent)})", flush=True)
    t0 = time.time()
    with open(spath, "a") as f:
        for i, sid in enumerate(need):
            it = id2item[sid]
            s = cp.chat(proc, sender_prompt(it))
            if i == 0:
                print("---- 送り手の入力(1 問目)----\n" + s + "\n----", flush=True)
            text, ntok = cp.generate(model, tok, s, args.device, args.max_new_tokens)
            msg, pairs = parse_message(text)
            truth = {a: c for a, c in it["composed"]}
            got = dict(pairs)
            ok = sum(1 for a, c in truth.items() if got.get(a) == c)
            ans_a = it["options"][LETTERS.index(it["answer"])]
            r = {"id": sid, "n_pairs": it["n_pairs"], "sender_tokens": ntok, "sender_done": int("</think>" in text),
                 "message": msg, "message_tokens": len(tok(msg, add_special_tokens=False)["input_ids"]),
                 "pairs_found": len(pairs), "pairs_correct": ok / len(truth),
                 "target_pair_ok": int(got.get(ans_a) == it["target"]), "text": text}
            sent[sid] = r
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            el = time.time() - t0
            print(f"[sender {i + 1}/{len(need)}] {sid} n={it['n_pairs']} 生成 {ntok}、組 {ok}/{len(truth)} 正しい、"
                  f"{el / 60:.1f} 分", flush=True)

    # ---- 受け手(考えずに答える)
    ppath = os.path.join(args.out, "preds.jsonl")
    done = set()
    if os.path.exists(ppath):
        for l in open(ppath):
            if l.strip():
                r = json.loads(l)
                done.add((r["id"], r["cond"]))
    with open(ppath, "a") as f:
        for c in conds:
            for it in items:
                if (it["id"], c) in done:
                    continue
                sr = sent[it["wrong_from"] if c == "wrong" else it["id"]]
                s = cp.close_thinking(cp.chat(proc, receiver_prompt(it, sr["message"])), thinking)
                p4 = cp.letter_logprobs(model, tok, s, args.device)
                pred = LETTERS[max(range(4), key=lambda j: p4[j])]
                own = sent[it["id"]] if it["id"] in sent else sr
                rec = {"id": it["id"], "cond": c, "n_pairs": it["n_pairs"], "answer": it["answer"], "p4": p4,
                       "p_correct": p4[LETTERS.index(it["answer"])], "pred": pred, "correct": int(pred == it["answer"]),
                       "sender_tokens": sr["sender_tokens"], "sender_done": sr["sender_done"],
                       "message_tokens": sr["message_tokens"], "pairs_correct": sr["pairs_correct"],
                       "target_pair_ok": own["target_pair_ok"] if c == "self" else 0}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
