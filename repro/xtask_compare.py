#!/usr/bin/env python3
"""別のタスクの memory を渡したときに、judger の振る舞い(正答率・長さ・形式)が変わるか(12/14)

  python repro/xtask_compare.py gsm8k qwenonly_s42_self qwenonly_s42_shuf qwenonly_zero xHE_s42_self
  python repro/xtask_compare.py humanevalplus qwenonly_s42_self qwenonly_s42_shuf qwenonly_zero xGSM_s42_self
"""
import json
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARK = {
    "コードを書く": re.compile(r"```python|\bdef \w+\(|\bimport \w+"),
    "\\boxed": re.compile(r"\\boxed"),
    "####": re.compile(r"####"),
}


def main():
    task, tags = sys.argv[1], sys.argv[2:]
    print(f"{'実行':24s} {'問題':>4s} {'正答率':>6s} {'考え終われた':>10s} {'文字数(中央値)':>12s} "
          + " ".join(f"{k:>10s}" for k in MARK))
    for t in tags:
        p = os.path.join(ROOT, "repro_runs", t, f"vision_latent_mas_codec_new_{task}", "preds.jsonl")
        if not os.path.exists(p):
            print(f"{t:24s} {p} がない")
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        txt = [str(r.get("llm_resp") or r.get("response") or "") for r in rows]
        ok = [bool(r.get("ok", r.get("correct", False))) for r in rows]
        n = len(rows)
        done = sum("</think>" in x for x in txt)
        marks = [100 * sum(bool(rx.search(x.split("</think>")[-1])) for x in txt) / max(n, 1) for rx in MARK.values()]
        print(f"{t:24s} {n:4d} {100 * sum(ok) / max(n, 1):5.1f}% {100 * done / max(n, 1):9.1f}% "
              f"{statistics.median(len(x) for x in txt) if txt else 0:12,.0f} "
              + " ".join(f"{m:9.1f}%" for m in marks))
    print("\n形式の欄は「考え終わった後(</think> の後)の答えの部分」に出てくる割合。"
          "GSM8K の judger がコードを書き始める、HE+ の judger が \\boxed で数を答える、などが増えれば、"
          "judger は注入からタスクの種類を読んでいる")


if __name__ == "__main__":
    main()
