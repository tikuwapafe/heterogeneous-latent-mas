#!/usr/bin/env python3
"""別のタスクの memory を渡すための memory のディレクトリを作る(12/14)

受け手のタスク(dst)の各問題の key のファイル名で、別のタスク(src)の memory を置く。
src の問題は manifest の順に 1 問ずつ割り当て、足りなければ先頭に戻る(HE+ 164 問 → GSM8K 200 問など)。
run_ablation.sh を ONLY=self で回せば、judger は自分の key で「別のタスクの memory」を読む。

  python repro/build_xtask_mem.py --inspect --src mem/qwenonly_s42_humanevalplus      # 中身の形を見るだけ
  python repro/build_xtask_mem.py --src mem/qwenonly_s42_humanevalplus --dst mem/qwenonly_s42_gsm8k \
      --out mem/xHE_s42_gsm8k --n 200
"""
import argparse
import json
import os
import shutil
import sys

import torch


def read_manifest(d):
    rows, seen = [], set()
    for line in open(os.path.join(d, "manifest.jsonl"), encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["key"] in seen:
            continue
        seen.add(r["key"])
        rows.append(r)
    return rows


def describe(x, depth=0):
    if torch.is_tensor(x):
        return f"Tensor{tuple(x.shape)} {x.dtype}"
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k}: {describe(v, depth + 1) if depth < 2 else type(v).__name__}"
                               for k, v in list(x.items())[:12]) + "}"
    if isinstance(x, (list, tuple)):
        return f"{type(x).__name__}[{len(x)}] " + (describe(x[0], depth + 1) if x and depth < 2 else "")
    s = repr(x)
    return s[:60] + ("…" if len(s) > 60 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="渡す側(別のタスク)の memory のディレクトリ")
    ap.add_argument("--dst", help="受け手のタスクの memory のディレクトリ(key と順番を使う)")
    ap.add_argument("--out", help="作るディレクトリ(mem/<PREFIX>_s42_<受け手のタスク>)")
    ap.add_argument("--n", type=int, default=200, help="受け手の先頭 n 問")
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()

    src_rows = read_manifest(a.src)
    if a.inspect:
        p = os.path.join(a.src, src_rows[0]["key"] + ".pt")
        print(f"{a.src}: manifest {len(src_rows)} 問。例 {os.path.basename(p)}")
        print("  manifest:", {k: v for k, v in src_rows[0].items() if k != "question_head"})
        print("  中身:", describe(torch.load(p, map_location="cpu", weights_only=False)))
        return
    if not (a.dst and a.out):
        sys.exit("--dst と --out が要る")
    if os.path.exists(a.out):
        sys.exit(f"{a.out} が既にある(作り直すときは消す)")
    dst_rows = read_manifest(a.dst)[: a.n]
    if len(dst_rows) < a.n:
        sys.exit(f"{a.dst} の manifest に {a.n} 問ない({len(dst_rows)})")
    s0, d0 = src_rows[0].get("shapes"), dst_rows[0].get("shapes")
    if s0 and d0 and [s[1:] for s in s0] != [s[1:] for s in d0]:
        print(f"[注意] memory の形が違う(渡す側 {s0}、受け手 {d0})。rollout の長さが違う可能性", file=sys.stderr)

    os.makedirs(a.out)
    rewrote = 0
    with open(os.path.join(a.out, "manifest.jsonl"), "w", encoding="utf-8") as g, \
            open(os.path.join(a.out, "donors.jsonl"), "w", encoding="utf-8") as h:
        for i, d in enumerate(dst_rows):
            s = src_rows[i % len(src_rows)]
            sp = os.path.join(a.src, s["key"] + ".pt")
            op = os.path.join(a.out, d["key"] + ".pt")
            obj = torch.load(sp, map_location="cpu", weights_only=False)
            if isinstance(obj, dict) and "key" in obj:   # ファイルの中に key があれば受け手の key に直す
                obj = dict(obj)
                obj["donor_key"] = obj["key"]
                obj["key"] = d["key"]
                torch.save(obj, op)
                rewrote += 1
            else:
                shutil.copy(os.path.realpath(sp), op)
            row = dict(s)
            row["key"] = d["key"]
            row["question_head"] = d.get("question_head", "")
            row["donor_key"] = s["key"]
            row["donor_question_head"] = s.get("question_head", "")
            g.write(json.dumps(row, ensure_ascii=False) + "\n")
            h.write(json.dumps({"i": i, "key": d["key"], "donor_key": s["key"],
                                "question_head": d.get("question_head", "")[:60],
                                "donor_question_head": s.get("question_head", "")[:60]}, ensure_ascii=False) + "\n")
    print(f"[xtask] {a.out}:受け手 {len(dst_rows)} 問に、{a.src} の {len(src_rows)} 問の memory を割り当てた"
          f"(ファイルの中の key を直したもの {rewrote})")


if __name__ == "__main__":
    main()
