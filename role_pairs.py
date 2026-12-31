#!/usr/bin/env python3
"""本番(rollout_role.py)の結果を、同じ問題どうしで比べる(12/31 作成。保存済みの結果を読むだけで、GPU は使わない)

  python role_pairs.py --root repro_runs/role_main_cap2048 | tee main_pairs.md

1. 条件の組ごとの正答率の差、95% 区間(対応あり、Wald)、McNemar(正確な二項検定)。
   「通常」は summary と同じ採点。「厳しい」は </think> で考え終わり、その後ろに正しい答えを書いたものだけを正解にする
   (通常の採点は、「####」も \\boxed もないとき最後の数字を答えとして読むので、書きかけの文章でも正解になることがある)
2. 送り手が考え終えた問題と、終わらなかった問題に分けた正答率
3. vw を渡した受け手の文章の例

別の場所の結果も比べるとき:--extra 名前=recv のフォルダ と --pairs A:B,A:B(その組だけを出す)
"""
import argparse
import json
import os
from collections import Counter
from math import comb, sqrt

from rollout_role import grade, read_jsonl

H, S, S06, S2, V = "solve_hard", "solve_soft_t1_top10", "solve_soft_t0.6_top10", "solve_soft_t2_top10", "solve_vw"


def r(view, sender, steps, cond="self"):
    return f"{view}__{sender}__{steps}__{cond}"


def groups(cap):
    c, g = str(cap), []
    for v in ("q", "noq"):
        g.append((f"戻し方(考える、{v})", [(r(v, H, n), r(v, x, n)) for n in ("80", "256", c) for x in (S, V)]
                  + [(r(v, H, c), r(v, x, c)) for x in (S06, S2)]))
    g.append(("メッセージなしとの差(q)", [("q__zero", r("q", x, n)) for x in (H, S) for n in ("80", "256", c)]
              + [("q__zero", r("q", x, c)) for x in (S06, S2)]))
    g.append(("渡す長さ", [(r(v, x, a), r(v, x, b)) for v in ("q", "noq") for x in (H, S) for a, b in (("80", "256"), ("256", c))]))
    g.append(("戻し方(運ぶ、noq)", [(r("noq", "copy_hard", "end"), r("noq", x, "end"))
                               for x in ("copy_soft_t0.6_top10", "copy_soft_t1_top10", "copy_soft_t2_top10", "copy_vw")]))
    g.append(("問題文の有無", [(r("noq", x, c), r("q", x, c)) for x in (H, S)]))
    return g


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def strict(x):
    t = x["llm_resp"]
    return "</think>" in t and grade(t.split("</think>")[-1], x["gold"])[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--cap", type=int, default=2048)
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--extra", action="append", default=[], help="名前=recv/<条件> のフォルダ(何度でも)")
    ap.add_argument("--pairs", default="", help="A:B をカンマ区切り。指定するとこの組の表だけを出す")
    a = ap.parse_args()
    dirs = {n: os.path.join(a.root, "recv", n) for n in sorted(os.listdir(os.path.join(a.root, "recv")))}
    dirs.update(x.split("=", 1) for x in a.extra)
    D = {n: {x["problem_idx"]: {**x, "strict": strict(x)} for x in read_jsonl(os.path.join(d, "preds.jsonl"))} for n, d in dirs.items()}
    picked = [("指定した組", [tuple(x.split(":", 1)) for x in a.pairs.split(",")])] if a.pairs else groups(a.cap)
    p1 = lambda x: f"{100 * x:.1f}"  # noqa: E731

    print("## 正答率(採点 2 通り)\n\n| 条件 | 問題数 | 通常 | 厳しい |\n| --- | --- | --- | --- |")
    for n, d in D.items():
        if d:
            print(f"| {n} | {len(d)} | {p1(sum(x['ok'] for x in d.values()) / len(d))} | {p1(sum(x['strict'] for x in d.values()) / len(d))} |")

    for title, ps in picked:
        print(f"\n## {title}\n\n| A | B | 問題数 | A% | B% | B − A(95% 区間) | A だけ正解 / B だけ正解 | p | 厳しい:B − A | 厳しい:p |\n"
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for A, B in ps:
            ks = sorted(set(D.get(A, {})) & set(D.get(B, {})))
            if not ks:
                print(f"| {A} | {B} | 0 | - | - | - | - | - | - | - |")
                continue
            n, out = len(ks), []
            for key in ("ok", "strict"):
                x, y = [bool(D[A][k][key]) for k in ks], [bool(D[B][k][key]) for k in ks]
                b, c = sum(i and not j for i, j in zip(x, y)), sum(j and not i for i, j in zip(x, y))
                d = (c - b) / n
                w = 1.96 * sqrt(max(0.0, b + c - (c - b) ** 2 / n)) / n
                out.append((sum(x) / n, sum(y) / n, d, w, b, c, mcnemar(b, c)))
            o, s = out
            print(f"| {A} | {B} | {n} | {p1(o[0])} | {p1(o[1])} | {100 * o[2]:+.1f}({100 * (o[2] - o[3]):+.1f}〜{100 * (o[2] + o[3]):+.1f}) "
                  f"| {o[4]} / {o[5]} | {o[6]:.3g} | {100 * s[2]:+.1f} | {s[6]:.3g} |")

    if a.pairs:
        return
    print("\n## 送り手が終わったかどうかで分けた正答%(通常の採点、かっこ内は同じ問題でのメッセージなし・問題文ありの正答%)\n\n"
          "| 送り手 | 終わったか | 問題数 | 送り手自身 | 受け手 q | 受け手 noq | (q__zero) |\n| --- | --- | --- | --- | --- | --- | --- |")
    for s in (H, S06, S, S2):
        rec = {x["problem_idx"]: x for x in read_jsonl(os.path.join(a.root, "send", s, "send.jsonl"))}
        for e in (True, False):
            ks = [k for k, x in rec.items() if bool(x["ended"]) == e]
            f = lambda d: p1(sum(bool(d[k]["ok"]) for k in ks if k in d) / max(1, sum(k in d for k in ks))) if ks else "-"  # noqa: E731
            print(f"| {s} | {'はい' if e else 'いいえ'} | {len(ks)} | {f(rec)} | {f(D.get(r('q', s, a.cap), {}))} "
                  f"| {f(D.get(r('noq', s, a.cap), {}))} | ({f(D.get('q__zero', {}))}) |")

    print("\n## vw を渡した受け手の文章の例(改行は \\n で表示)")
    for n in [r(v, V, x) for v in ("q", "noq") for x in ("80", "256", str(a.cap))]:
        d = D.get(n, {})
        if not d:
            continue
        heads = Counter(x["llm_resp"].strip()[:30] for x in d.values())
        print(f"\n### {n}\n\n書き出し 30 文字の上位:" + "、".join(f"{json.dumps(k, ensure_ascii=False)} × {c}" for k, c in heads.most_common(3)))
        for k in sorted(d)[:a.examples]:
            t = json.dumps(d[k]["llm_resp"], ensure_ascii=False)
            print(f"\n- 問題 {k}({d[k]['gen_tokens']} トークン、正解 {d[k]['gold']}):`{t if len(t) < 420 else t[:260] + ' …(略)… ' + t[-140:]}`")


if __name__ == "__main__":
    main()
