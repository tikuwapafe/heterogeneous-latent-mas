#!/usr/bin/env python
"""Hidden Profile の課題が成り立つかの確認(12/22 作成)。潜在メッセージはまだ使わない(テキストだけ)

--stage check     名前が 1 トークンか、問題とプロンプトの例を表示(モデルは読まない)
--stage sender    送り手が「ANSWER:」の次に 4 人の名前を書く確率。COUNT 行あり(own)・なし(none)
--stage receiver  受け手の正答率。cond:upper(送り手の手がかりを全部見せる、上限)/ hard(推薦の名前だけ、flip は最大 1/3)/
                  second(「Avery (second choice: Blake)」)。COUNT 行:own(自分の分)・total(2 人の合計)
--stage summary   集計だけ

思考は空で閉じる(--think で受け手に考えさせる)。greedy、1 問ずつ(左 padding を使わない)。1 問ごとに書き足し、同じコマンドで再開できる。
プロンプトが同じもの(hard は 1 組の 3 問で同じ)は 1 回だけ生成して使い回す。

  python hidden_profile_pilot.py --stage check
  CUDA_VISIBLE_DEVICES=0 python -u hidden_profile_pilot.py --stage sender
  CUDA_VISIBLE_DEVICES=1 python -u hidden_profile_pilot.py --stage receiver
  python hidden_profile_pilot.py --stage summary
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

import hidden_profile as hp

KEYS = ("model", "n_base", "seed", "names")  # 同じ --out で変えてはいけないもの


def load_tok(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def one_token_names(tok):
    """「ANSWER: Avery」の Avery が 1 トークンになる名前と、そのトークン id"""
    base = tok("ANSWER:", add_special_tokens=False)["input_ids"]
    out = {}
    for n in hp.NAMES:
        ids = tok(f"ANSWER: {n}", add_special_tokens=False)["input_ids"]
        if ids[: len(base)] == base and len(ids) == len(base) + 1:
            out[n] = ids[-1]
    return out


def chat(tok, system, user, close):
    import split_common as sc
    return sc.close_thinking(sc.chat(tok, user, system=system), close)


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []


def load_model(args):
    import torch
    from transformers import AutoModelForImageTextToText
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype)
    return model.to(dev).eval(), dev


def generate(model, tok, dev, prompt, max_new):
    import torch
    ids = torch.tensor([tok(prompt, add_special_tokens=False)["input_ids"]], device=dev)
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new,
                             do_sample=False, temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)
    new = out[0, ids.shape[1]:]
    return tok.decode(new, skip_special_tokens=True), int(new.shape[0])


def next_probs(model, tok, dev, prompt):
    import torch
    ids = torch.tensor([tok(prompt, add_special_tokens=False)["input_ids"]], device=dev)
    with torch.no_grad():
        h = model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state[0, -1]
        # bf16 のままだと logit が 0.125 刻みに丸まるので、最後の行列積だけ float32 で計算する
        return torch.softmax(torch.nn.functional.linear(h.float(), model.lm_head.weight.float()), -1)


# ---------------------------------------------------------------- 実行

def run_sender(args, items, tok, name_ids):
    path = os.path.join(args.out, "sender.jsonl")
    done = {(r["sender_id"], r["count"]) for r in read_jsonl(path)}
    uniq = list({it["sender_id"]: it for it in items}.values())
    todo = [(it, c) for c in args.sender_count.split(",") for it in uniq if (it["sender_id"], c) not in done]
    print(f"[sender] 残り {len(todo)}(済み {len(done)})", flush=True)
    if not todo:
        return
    model, dev = load_model(args)
    thinking = "thinking" in args.model.lower()
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for k, (it, count) in enumerate(todo):
            prompt = chat(tok, *hp.sender_messages(it, count), thinking)
            text, prefix, fmt_ok = "", "ANSWER:", True
            if count != "none":  # COUNT 行は自分で書かせ、その続きに「ANSWER:」を置いて次の確率を見る
                text, _ = generate(model, tok, dev, prompt, args.max_new_tokens)
                fmt_ok = hp.parse_count(text, it["names"]) is not None and "ANSWER:" in text
                prefix = (text.split("ANSWER:")[0].rstrip() + "\nANSWER:").lstrip()
            p = next_probs(model, tok, dev, prompt + prefix)
            top_p, top_i = p.topk(5)
            rec = {"sender_id": it["sender_id"], "kind": it["kind"], "count": count, "names": it["names"],
                   "top": it["top"], "second": it["second"],
                   "p": {n: float(p[name_ids[n]]) for n in it["names"]},
                   "first_note": it["sender_facts"][0][0],
                   "top5": [[tok.decode([i]), round(q, 5)] for q, i in zip(top_p.tolist(), top_i.tolist())],
                   "format_ok": fmt_ok, "text": text,
                   "count_ok": None if count == "none" else hp.parse_count(text, it["names"]) == it["sender_count"]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if k < 2:
                print(f"--- 例\n{prompt}{prefix}\n--- 次のトークン {rec['top5']}", flush=True)
            if (k + 1) % 20 == 0 or k + 1 == len(todo):
                print(f"[sender] {k + 1}/{len(todo)} {(time.time() - t0) / (k + 1):.2f} 秒/問", flush=True)


def run_receiver(args, items, tok):
    tag = "receiver_think" if args.think else "receiver"
    path = os.path.join(args.out, tag + ".jsonl")
    prev = read_jsonl(path)
    done = {(r["id"], r["cond"], r["count"]) for r in prev}
    # 問題ごとに全条件を回すので、途中で止めても条件どうしを同じ問題で比べられる
    todo = [(it, c, n) for it in items for c in args.conds.split(",") for n in args.recv_count.split(",")
            if (it["id"], c, n) not in done]
    print(f"[{tag}] 残り {len(todo)}(済み {len(done)})", flush=True)
    if not todo:
        return
    model, dev = load_model(args)
    close = "thinking" in args.model.lower() and not args.think
    max_new = args.think_tokens if args.think else args.max_new_tokens
    cache, n_gen, t0 = {}, 0, time.time()
    with open(path, "a", encoding="utf-8") as f:
        for k, (it, cond, count) in enumerate(todo):
            prompt = chat(tok, *hp.receiver_messages(it, cond, count), close)
            if prompt not in cache:
                cache[prompt] = generate(model, tok, dev, prompt, max_new)
                n_gen += 1
            text, n_tok = cache[prompt]
            body = text.split("</think>")[-1]
            unfinished = args.think and "</think>" not in text
            pred = None if unfinished else hp.parse_answer(body, it["names"])
            got = None if unfinished else hp.parse_count(body, it["names"])
            want = it["total"] if count == "total" else it["receiver_count"]
            rec = {"id": it["id"], "base": it["base"], "kind": it["kind"], "gold_type": it["gold_type"], "cond": cond,
                   "count": count, "top": it["top"], "second": it["second"], "gold": it["gold"], "pred": pred,
                   "ok": pred == it["gold"], "count_pred": got, "count_ok": got == want, "gen_tokens": n_tok,
                   "text": text}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if k < 6:
                print(f"--- 例 {cond}・{count}(正解 {it['gold']}、答え {pred})\n{prompt}{text}", flush=True)
            if (k + 1) % 50 == 0 or k + 1 == len(todo):
                print(f"[{tag}] {k + 1}/{len(todo)}、生成 {n_gen} 回、{(time.time() - t0) / n_gen:.2f} 秒/回", flush=True)


# ---------------------------------------------------------------- 集計

def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def summary(args):
    lines = []
    rows = read_jsonl(os.path.join(args.out, "sender.jsonl"))
    if rows:
        lines += ["## 送り手:「ANSWER:」の次の名前の確率", "",
                  "1 番手・2 番手・ほか 2 人は、4 人の名前の合計を 1 にした値。迷い = 一番高い名前の割合が 0.9 未満の問題の割合",
                  "", "| 型 | COUNT | 問題数 | 数え方が正しい | 4 人の合計 | 1 番手 | 2 番手 | ほか 2 人の合計 | 1 番手を推薦 | 迷い | "
                  "エントロピー | 最初の手がかりの人を推薦 |", "|" + " --- |" * 12]
        g = defaultdict(list)
        for r in rows:
            g[(r["kind"], r["count"])].append(r)
        for (kind, count), rs in sorted(g.items()):
            q = []
            for r in rs:
                s = sum(r["p"].values())
                q.append({n: v / s for n, v in r["p"].items()} if s > 0 else {n: 0.25 for n in r["p"]})
            t = [x[r["top"]] for x, r in zip(q, rs)]
            s2 = [x[r["second"]] for x, r in zip(q, rs)]
            best = [max(x, key=x.get) for x in q]
            ent = [-sum(v * math.log(v) for v in x.values() if v > 0) for x in q]
            c_ok = "-" if count == "none" else f"{mean(bool(r['count_ok']) for r in rs):.1%}"
            lines.append(f"| {kind} | {count} | {len(rs)} | {c_ok} | {mean(sum(r['p'].values()) for r in rs):.3f} | "
                         f"{mean(t):.3f} | {mean(s2):.3f} | {mean(1 - a - b for a, b in zip(t, s2)):.3f} | "
                         f"{mean(b == r['top'] for b, r in zip(best, rs)):.1%} | "
                         f"{mean(max(x.values()) < 0.9 for x in q):.1%} | {mean(ent):.3f} | "
                         f"{mean(b == r['first_note'] for b, r in zip(best, rs)):.1%} |")
        bad = [r for r in rows if not r["format_ok"]]
        lines += ["", f"COUNT・ANSWER の形式が崩れた送り手:{len(bad)} / {len(rows)}", ""]
    for tag, title in (("receiver", "受け手(思考なし)"), ("receiver_think", "受け手(思考あり)")):
        rows = read_jsonl(os.path.join(args.out, tag + ".jsonl"))
        if not rows:
            continue
        lines += [f"## {title}", "", "選んだ人の列は、1 番手 / 2 番手 / ほか 2 人 / 読み取れない、の割合", "",
                  "| 条件 | COUNT | 型 | 正解 | 問題数 | 正答率 | 数え方が正しい | 1 番手 | 2 番手 | ほか | 読み取れない |",
                  "|" + " --- |" * 11]
        g = defaultdict(list)
        for r in rows:
            g[(r["cond"], r["count"], r["kind"], r["gold_type"])].append(r)
        order = {"upper": 0, "second": 1, "hard": 2}
        for key in sorted(g, key=lambda x: (order.get(x[0], 9),) + x[1:]):
            rs = g[key]
            t = mean(r["pred"] == r["top"] for r in rs)
            s2 = mean(r["pred"] == r["second"] for r in rs)
            no = mean(r["pred"] is None for r in rs)
            c_ok = "-" if key[1] == "none" else f"{mean(r['count_ok'] for r in rs):.1%}"
            lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {len(rs)} | {mean(r['ok'] for r in rs):.1%} | {c_ok} | "
                         f"{t:.1%} | {s2:.1%} | {max(0.0, 1 - t - s2 - no):.1%} | {no:.1%} |")
        lines.append("")
        for count in sorted({r["count"] for r in rows}):
            up = [r for r in rows if r["cond"] == "upper" and r["count"] == count]
            if up:
                a = mean(r["ok"] for r in up)
                lines.append(f"upper(COUNT = {count})の全体 {a:.1%}({len(up)} 問)。目安の 80% {'以上' if a >= 0.8 else 'に届かない'}")
        lines.append("")
    if not lines:
        sys.exit(f"{args.out} に結果がない")
    text = "\n".join(lines)
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["check", "sender", "receiver", "summary"])
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--out", default="analysis/hidden_profile_pilot")
    ap.add_argument("--n_base", type=int, default=20, help="型ごとの組の数。受け手の問題は 2 型 × 組 × 3 × 2(flip・stay)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sender_count", default="own,none")
    ap.add_argument("--conds", default="upper,hard,second")
    ap.add_argument("--recv_count", default="own,total")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--think", action="store_true", help="受け手に思考させる(結果は receiver_think.jsonl)")
    ap.add_argument("--think_tokens", type=int, default=2048)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    args = ap.parse_args()
    for v, ok in ((args.sender_count, {"own", "none"}), (args.recv_count, {"own", "total", "none"}),
                  (args.conds, set(hp.MESSAGES))):
        if not set(v.split(",")) <= ok:
            sys.exit(f"{v} は使えない。選べるもの:{sorted(ok)}")

    if args.stage == "summary":
        return summary(args)
    tok = load_tok(args.model)
    name_ids = one_token_names(tok)
    names = [n for n in hp.NAMES if n in name_ids]
    print(f"1 トークンの名前 {len(names)} / {len(hp.NAMES)}:{names}", flush=True)
    items = hp.make_items(args.n_base, args.seed, names)
    if args.stage == "check":
        thinking = "thinking" in args.model.lower()
        it = items[0]
        print(f"受け手の問題 {len(items)}、送り手の問題 {len({i['sender_id'] for i in items})}\n合計点 {it['total']}、正解 {it['gold']}")
        print("\n=== 送り手\n" + chat(tok, *hp.sender_messages(it, "own"), thinking))
        for c in ("hard", "upper"):
            print(f"\n=== 受け手 {c}\n" + chat(tok, *hp.receiver_messages(it, c, "own"), thinking))
        return
    os.makedirs(args.out, exist_ok=True)
    cfg = {k: getattr(args, k, None) for k in KEYS[:-1]}
    cfg["names"] = names
    cfg_path = os.path.join(args.out, "config.json")
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        if old != cfg:
            sys.exit(f"{cfg_path} と設定が違う。--out を変える\n前 {old}\n今 {cfg}")
    else:
        json.dump(cfg, open(cfg_path, "w"), ensure_ascii=False, indent=1)
    if args.stage == "sender":
        run_sender(args, items, tok, name_ids)
    else:
        run_receiver(args, items, tok)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
