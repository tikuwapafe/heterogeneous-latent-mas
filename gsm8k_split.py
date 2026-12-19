#!/usr/bin/env python
"""GSM8K の問題を「前提」と「質問」に分ける(12/19 作成。分割の設定の実験用)

送り手だけが前提を持ち、受け手は質問だけを持つ設定(LatentCommBench・LatComm・Chen et al. の
context-unaware と同じ型。GSM-Agent の「質問 + 前提」への分解に近い)のためのデータを作る。

分け方(規則だけ、LLM は使わない):
  1. 問題文を文に分ける(. ? ! の後の空白。Mr. などの略語と小数は切らない)
  2. 「?」で終わる最後の文を質問の始まりにする(その後ろの文も質問に含める。
     例「How much …? Round to the nearest dollar.」)。「?」の文がなければ最後の文を質問にする
  3. それより前を前提にする。前提が空(1 文だけの問題)は使わない
  4. q_digits = 質問に数字が入っているか(例「… if the flock is 20 chickens?」)。入っていても前提なしでは
     解けないので除かない(受け手と送り手が別々の情報を持つ形になる)。分析で分けて見るための印
  12/19 に公開の GSM8K で確かめた結果:train 7,473 問中 7,390、test 1,319 問中 1,303 を分けられた(残りは 1 文だけ)。
  質問に数字あり約 42%、「?」の文がなく最後の文で代用したもの train 268・test 59、前提の語数の中央値 28〜29

出力:--out の下に train.jsonl・test.jsonl。各行
  {"idx", "question_full", "premise", "question", "gold", "solution", "q_digits", "n_sent_premise"}
  idx は元の split の中の番号(test の先頭 200 問など、既存の実験と同じ問題を選べるように)

使い方(リポジトリ直下で):
  python gsm8k_split.py --out data/gsm8k_split              # Hugging Face の openai/gsm8k から
  python gsm8k_split.py --out data/gsm8k_split --check       # 例と統計を表示するだけ(書き出さない)
  python gsm8k_split.py --jsonl_dir <grade-school-math/grade_school_math/data> --out ...   # 手元の jsonl から
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

ABBREV = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "vs", "etc", "e.g", "i.e", "a.m", "p.m", "no", "approx", "lb", "lbs",
          "oz", "ft", "in", "min", "hr", "hrs", "sq", "mt", "mph"}


def split_sentences(text):
    """文に分ける。区切りの候補は「. ? !(と閉じ引用符)の後の空白」。略語の後は切らない"""
    text = " ".join(text.split())
    out, start = [], 0
    for m in re.finditer(r'[.?!]["\')\]]*\s+', text):
        end = m.end()
        piece = text[start:end].strip()
        if m.group(0)[0] == ".":
            last = re.findall(r"([A-Za-z][A-Za-z.]*)\.[\"')\]]*\s*$", piece)
            if last and last[0].lower().rstrip(".") in ABBREV:
                continue
        out.append(piece)
        start = end
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def split_problem(question_full):
    """(前提, 質問, 前提の文の数) を返す。前提が空なら None"""
    sents = split_sentences(question_full)
    qi = None
    for i in range(len(sents) - 1, -1, -1):
        if sents[i].rstrip("\"')] ").endswith("?"):
            qi = i
            break
    if qi is None:
        qi = len(sents) - 1
    if qi == 0:
        return None
    return " ".join(sents[:qi]), " ".join(sents[qi:]), qi


def extract_gold(solution):
    m = re.search(r"####\s*(.+)$", solution.strip())
    return m.group(1).strip().replace(",", "").lower() if m else None


def load(split, args):
    if args.jsonl_dir:
        path = os.path.join(args.jsonl_dir, f"{split}.jsonl")
        return [json.loads(l) for l in open(path) if l.strip()]
    from datasets import load_dataset
    return list(load_dataset("openai/gsm8k", "main", split=split))


def build(split, args):
    rows, skipped = [], Counter()
    for i, it in enumerate(load(split, args)):
        q = it["question"].strip()
        r = split_problem(q)
        if r is None:
            skipped["1 文だけ"] += 1
            continue
        premise, question, ns = r
        rows.append({"idx": i, "question_full": q, "premise": premise, "question": question,
                     "gold": extract_gold(it["answer"]), "solution": it["answer"],
                     "q_digits": bool(re.search(r"\d", question)), "n_sent_premise": ns})
    return rows, skipped


def report(split, rows, skipped, n_all):
    qd = sum(r["q_digits"] for r in rows)
    pw = sorted(len(r["premise"].split()) for r in rows)
    print(f"[{split}] 全 {n_all}、分けられた {len(rows)}、除いた {dict(skipped)}、"
          f"質問に数字あり {qd}({100 * qd / max(1, len(rows)):.1f}%)、"
          f"前提の語数 中央値 {pw[len(pw) // 2] if pw else 0}・最大 {pw[-1] if pw else 0}", flush=True)
    no_qmark = sum(not r["question"].rstrip("\"')] ").endswith("?") and "?" not in r["question"] for r in rows)
    print(f"[{split}] 質問に「?」がないもの(最後の文で代用){no_qmark}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/gsm8k_split")
    ap.add_argument("--jsonl_dir", default="", help="train.jsonl・test.jsonl のある場所(なければ Hugging Face から)")
    ap.add_argument("--check", action="store_true", help="統計と例を表示するだけ")
    ap.add_argument("--show", type=int, default=6)
    args = ap.parse_args()

    for split in ("train", "test"):
        n_all = len(load(split, args))
        rows, skipped = build(split, args)
        report(split, rows, skipped, n_all)
        if args.check:
            for r in rows[: args.show]:
                print(f"  #{r['idx']} 前提:{r['premise']}\n        質問:{r['question']}(gold {r['gold']}、"
                      f"数字 {r['q_digits']})", flush=True)
            continue
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, f"{split}.jsonl")
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{split}] {path} に {len(rows)} 行", flush=True)


if __name__ == "__main__":
    main()
