#!/usr/bin/env python3
"""実験⑤の設定で、soft と hard の戻すベクトルがどれだけ違うか(受け手の生成なし。12/24 作成)

送り手が前提文を書き写す soft の rollout を 198 問で回し、各 step で
  最大確率     一番確率の高い単語の確率(1 に近いほど迷いがない)
  soft-hard   soft の埋め込み(確率で平均)と、同じ step の hard の埋め込み(1 語)の cos と、差の大きさ / hard の大きさ
を測る。hard の rollout も別に回し、選んだ単語の列が soft と同じかを数える。
split_soft / split_hard の preds があれば、正誤が分かれた問題と一致した問題を比べる。
  CUDA_VISIBLE_DEVICES=1 python repro/soft_hard_diff.py
出力:analysis/soft_hard_diff.txt、analysis/soft_hard_diff.jsonl(1 問 1 行)
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "repro"))

import torch  # noqa: E402

import split_common as sc  # noqa: E402
from vw_codec_soft import QWEN, Env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=QWEN)
    ap.add_argument("--data", default="data/gsm8k_split/test.jsonl")
    ap.add_argument("--idx_max", type=int, default=200)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--out", default="analysis/soft_hard_diff")
    a = ap.parse_args()
    env = Env(a.model)
    rows = sc.load_split(os.path.join(ROOT, a.data), idx_max=a.idx_max)
    rows = rows[: a.n] if a.n else rows
    log = []

    def head(h):  # rollout が毎 step 呼ぶ出力層。確率を記録するだけで、値は変えない
        L = env.lm_head(h)
        p, i = torch.softmax(L[0, 0].float(), -1).topk(2)
        log.append((p[0].item(), p[1].item(), int(i[1])))
        return L

    recs, P, C, D = [], [], [], []
    for k, r in enumerate(rows):
        ids, span = sc.premise_span(env.tok, r["premise"], True)
        T = len(span) + 8
        log.clear()
        x, top = sc.rollout(env.lm, head, env.Ew, ids, T, "soft", env.im_end, env.emb_norm)
        n = len(top)
        st = log[:n]
        _, top_h = sc.rollout(env.lm, env.lm_head, env.Ew, ids, T, "hard", env.im_end, env.emb_norm)
        e = env.Ew[torch.tensor(top, device=env.Ew.device)]
        cos = torch.nn.functional.cosine_similarity(x.float(), e, dim=-1).tolist()
        dist = ((x.float() - e).norm(dim=-1) / e.norm(dim=-1).clamp_min(1e-9)).tolist()
        P += [s[0] for s in st]; C += cos; D += dist
        j = min(range(n), key=lambda t: st[t][0])
        recs.append({"idx": r["idx"], "steps": n, "min_p": st[j][0], "min_cos": min(cos), "same_tokens": top == top_h,
                     "least_sure": [env.tok.decode([top[j]]), round(st[j][0], 3), env.tok.decode([st[j][2]]), round(st[j][1], 3)]})
        if (k + 1) % 20 == 0:
            print(f"[soft-hard] {k + 1}/{len(rows)}", flush=True)
    N = len(P)
    q = lambda v, f: sorted(v)[min(len(v) - 1, int(f * len(v)))]  # noqa: E731
    lines = [f"# 実験⑤の設定での soft と hard の違い({len(rows)} 問、全 {N} step)",
             f"最大確率:平均 {sum(P) / N:.4f}、中央値 {q(P, .5):.4f}、下位 1% {q(P, .01):.4f}、最小 {min(P):.4f}",
             "最大確率が低い step の割合:" + "、".join(f"{t} 未満 {100 * sum(p < t for p in P) / N:.2f}%" for t in (.99, .9, .5)),
             f"soft と hard の埋め込みの cos:平均 {sum(C) / N:.4f}、下位 1% {q(C, .01):.4f}、最小 {min(C):.4f}",
             f"差の大きさ / hard の大きさ:平均 {sum(D) / N:.4f}、中央値 {q(D, .5):.4f}、上位 1% {q(D, .99):.4f}",
             f"選んだ単語の列が soft と hard で同じ:{sum(r['same_tokens'] for r in recs)} / {len(recs)} 問",
             f"迷った step(最大確率 0.9 未満)が 1 つもない:{sum(r['min_p'] >= .9 for r in recs)} / {len(recs)} 問"]
    ok = {}
    for t in ("soft", "hard"):
        p = os.path.join(ROOT, f"repro_runs/split_{t}/split_gsm8k/preds.jsonl")
        if os.path.exists(p):
            ok[t] = {z["idx"]: z["ok"] for z in map(json.loads, open(p))}
    if len(ok) == 2:
        for nm, f in (("正誤が分かれた", True), ("正誤が同じ", False)):
            g = [r for r in recs if r["idx"] in ok["soft"] and r["idx"] in ok["hard"] and (ok["soft"][r["idx"]] != ok["hard"][r["idx"]]) == f]
            if g:
                lines.append(f"{nm}問題 {len(g)} 問:一番迷った step の最大確率の平均 {sum(r['min_p'] for r in g) / len(g):.3f}、"
                             f"迷った step がある {sum(r['min_p'] < .9 for r in g)} 問")
    lines.append("一番迷った step(選んだ語 確率 / 2 番目の語 確率):")
    lines += [f"  #{r['idx']} {r['least_sure']}" for r in sorted(recs, key=lambda r: r["min_p"])[:10]]
    out = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out + ".txt", "w").write("\n".join(lines) + "\n")
    with open(out + ".jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("\n" + "\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
