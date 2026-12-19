#!/usr/bin/env python3
"""問題文なしの judger の集計。各 PREFIX の self・shuf の正答率・考え終われた割合と、shuf の donor の答えとの一致。"""
import hashlib, json, os, random
R = "repro_runs"
ROWS = [("Transformed seed 42", "noq"), ("Transformed seed 43", "noq43"), ("Transformed seed 44", "noq44"),
        ("Target seed 42", "noqT"), ("Target seed 43", "noqT43"), ("Target seed 44", "noqT44")]
def preds(tag):
    p = f"{R}/{tag}/vision_latent_mas_codec_new_gsm8k/preds.jsonl"
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
def qk(q): return hashlib.sha1(q.encode("utf-8")).hexdigest()[:16]
def first(d, *ks):
    for k in ks:
        if d.get(k) not in (None, ""): return d[k]
    return None
gold_of = {}
for tag in ("fix_zero", "noq_zero"):
    for r in preds(tag):
        g = first(r, "gold", "answer", "gt", "label")
        if g is not None: gold_of[qk(r["question"])] = str(g).strip()
def donors(prefix):
    man = f"mem/{prefix}_s42_gsm8k/manifest.jsonl"
    if not os.path.exists(man): return {}
    keys = []
    for l in open(man):
        k = json.loads(l)["key"]
        if k not in keys: keys.append(k)
    perm = list(range(len(keys))); rng = random.Random(0)
    for i in range(len(keys) - 1, 0, -1):
        j = rng.randrange(i); perm[i], perm[j] = perm[j], perm[i]
    return {keys[i]: keys[perm[i]] for i in range(len(keys))}
def summary(tag, donor=None):
    ps = preds(tag)
    if not ps: return "まだなし"
    acc = 100 * sum(bool(r.get("ok")) for r in ps) / len(ps)
    fin = 100 * sum("</think>" in (r.get("llm_resp") or "") for r in ps) / len(ps)
    s = f"n={len(ps):3d} 正答率 {acc:4.1f}% 考え終われた {fin:4.1f}%"
    if donor is not None:
        hit = n = 0
        for r in ps:
            d = donor.get(qk(r["question"])); pred = first(r, "prediction", "pred", "pred_answer")
            if d in gold_of and pred is not None:
                n += 1; hit += str(pred).strip() == gold_of[d]
        s += f" donor 一致 {hit}/{n}" + (f" ({100 * hit / n:.1f}%)" if n else "")
    return s
print(f"正解が分かった問題 {len(gold_of)}")
print(f"  {'zero (共通)':22s} {summary('noq_zero')}")
for name, pre in ROWS:
    print(f"  {name:22s} self: {summary(pre + '_s42_self')}")
    print(f"  {'':22s} shuf: {summary(pre + '_s42_shuf', donors(pre))}")
