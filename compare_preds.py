"""preds.jsonl どうしを問題で突き合わせて、正答率・考え終われた割合・McNemar を出す。

使い方(リポジトリ直下で):
  python compare_preds.py gsm8k fix_zero:padfixe1_zero padfixe1_zero:noalign_s42_self ...
  各引数は「左:右」。名前は repro_runs/<名前>/vision_latent_mas_codec_new_<task>/preds.jsonl
"""
import json
import math
import os
import statistics
import sys

ID_KEYS = ["problem_id", "idx", "index", "id", "qid", "task_id"]
Q_KEYS = ["question", "problem", "prompt"]
OK_KEYS = ["correct", "is_correct", "ok", "passed", "match"]
TEXT_KEYS = ["llm_resp", "raw_prediction", "raw_output", "output", "response", "generated_text", "completion", "text"]


def pick(d, keys):
    for k in keys:
        if k in d and d[k] is not None:
            return k
    return None


def load(task, name):
    p = f"repro_runs/{name}/vision_latent_mas_codec_new_{task}/preds.jsonl"
    if not os.path.exists(p):
        sys.exit(f"ない: {p}")
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    r0 = rows[0]
    kk = pick(r0, ID_KEYS) or pick(r0, Q_KEYS)
    ok, tx = pick(r0, OK_KEYS), pick(r0, TEXT_KEYS)
    if ok is None:
        sys.exit(f"正誤の欄が見つからない: {sorted(r0)}")
    out = {}
    for i, r in enumerate(rows):
        key = str(r.get(kk)).strip() if kk else i
        v = r[ok]
        okv = v if isinstance(v, bool) else str(v).strip().lower() in ("true", "1", "yes")
        text = str(r.get(tx, "")) if tx else ""
        out[key] = (okv, "</think>" in text if tx else None, len(text))
    return out, (kk, ok, tx)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def summary(name, d):
    n = len(d)
    acc = sum(v[0] for v in d.values()) / n
    s = f"{name:<22} n={n:<4} 正答率 {acc:6.1%}"
    th = [v for v in d.values() if v[1] is not None]
    if th:
        done = [v for v in th if v[1]]
        s += f"  考え終われた {len(done)/len(th):6.1%}"
        if done:
            s += f"  その中の正答率 {sum(v[0] for v in done)/len(done):6.1%}"
        s += f"  応答の文字数の中央値 {statistics.median(v[2] for v in th):,.0f}"
    return s


def main():
    task, pairs = sys.argv[1], sys.argv[2:]
    cache, shown = {}, []
    for p in pairs:
        for nm in p.split(":"):
            if nm not in cache:
                cache[nm], keys = load(task, nm)
                shown.append(nm)
    print(f"#### {task}  (突き合わせ・正誤・テキストの欄: {keys})")
    for nm in shown:
        print("  " + summary(nm, cache[nm]))
    print(f"  {'比較':<44} {'左だけ正解':>8} {'右だけ正解':>8} {'共通':>5}  p")
    for p in pairs:
        a, b = p.split(":")
        A, B = cache[a], cache[b]
        common = [k for k in A if k in B]
        lo = sum(A[k][0] and not B[k][0] for k in common)
        ro = sum(B[k][0] and not A[k][0] for k in common)
        print(f"  {a + ' vs ' + b:<44} {lo:>8} {ro:>8} {len(common):>5}  {mcnemar(lo, ro):.3f}")
    print()


if __name__ == "__main__":
    main()
