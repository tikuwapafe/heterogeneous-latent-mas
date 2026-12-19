#!/usr/bin/env python3
"""repro_runs/noqRC_*/ の結果を 1 つの表にまとめる(正答率・渡した本数・時間)。使い方:python repro/noq_rc_collect.py"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pat = sys.argv[1] if len(sys.argv) > 1 else "noqRC_*"
rows = []
for p in sorted(glob.glob(os.path.join(ROOT, "repro_runs", pat, "vision_latent_mas_codec_new_gsm8k", "preds.jsonl"))):
    rs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    if not rs:
        continue
    tag = p.split(os.sep)[-3]
    # shuf:別の問題(donor)の答えと一致した割合。donor の答えは同じ実行の中の記録から引く
    gold_of = {}
    for r in rs:
        import hashlib
        gold_of[hashlib.sha1(r["question"].encode("utf-8")).hexdigest()[:16]] = r["gold"]
    dm = [r["prediction"] == gold_of.get(r.get("donor_key")) for r in rs
          if r["cond"] == "shuf" and r.get("donor_key") in gold_of and r.get("prediction")]
    donor = 100 * sum(dm) / len([r for r in rs if r["cond"] == "shuf"]) if rs[0]["cond"] == "shuf" else None
    r0 = rs[0]
    m = lambda k: (sum(r.get(k) or 0 for r in rs) / len(rs))
    rows.append((tag, r0["stage"], r0.get("feedback") or "-", r0.get("K") or "-", r0["cond"], len(rs),
                 100 * sum(r["ok"] for r in rs) / len(rs), m("n_vectors"), m("q_tokens"), m("sender_steps"),
                 m("t_sender"), m("t_codec"), m("t_judger"), m("gen_tokens"),
                 (sum(r.get("lens_ratio", 0) for r in rs) / len(rs)) if "lens_ratio" in r0 else None, donor))
hdr = (f"{'tag':30s} {'stage':11s} {'戻し方':5s} {'K':>3s} {'cond':5s} {'問題':>4s} {'正答率':>6s} {'渡した本数':>7s} "
       f"{'問題文':>5s} {'送り手step':>8s} {'t送り手':>7s} {'tcodec':>7s} {'tjudger':>8s} {'生成':>6s} {'書き写し':>6s} {'donor一致':>8s}")
lines = ["# 問題文なしの judger(GSM8K)× 改良版 VW", "", hdr]
for r in rows:
    lines.append(f"{r[0][:30]:30s} {r[1]:11s} {r[2]:5s} {str(r[3]):>3s} {r[4]:5s} {r[5]:4d} {r[6]:5.1f}% {r[7]:9.1f} "
                 f"{r[8]:6.1f} {r[9]:9.1f} {r[10]:7.3f} {r[11]:7.4f} {r[12]:8.2f} {r[13]:6.0f} "
                 f"{'' if r[14] is None else f'{r[14]:.2f}':>6s} {'' if r[15] is None else f'{r[15]:.1f}%':>8s}")
lines += ["", "時間は 1 問あたりの平均(秒)。生成 = judger が生成したトークン数。書き写し = rollout の logit lens と問題文の一致度(difflib、1 = 完全)。donor一致 = shuf で別の問題の正解と一致した割合",
          "比べる相手(既存):問題文の埋め込みを入力の位置 72.0%、zero 3.5%、VW 0.5〜2.5%、TextMAS 58.5%(200 問)"]
txt = "\n".join(lines)
os.makedirs(os.path.join(ROOT, "analysis"), exist_ok=True)
open(os.path.join(ROOT, "analysis", "noq_rc_collect.txt"), "w", encoding="utf-8").write(txt + "\n")
print(txt)
