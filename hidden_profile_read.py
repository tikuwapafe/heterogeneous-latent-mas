#!/usr/bin/env python
"""混ぜた名前のベクトルを、受け手がそもそも読めるか(12/29 作成)。推論も足し算もさせない一番単純な確認

「The other panelist's message: ■」の ■(1 トークン)に、w × 1 番手の名前 + (1-w) × 2 番手の名前 の埋め込みを入れ、
  yesno  4 人それぞれについて「メッセージに名前があるか」を聞き、Yes の確率(Yes と No の合計を 1 にした値)を測る。聞き方 2 通り
  list   メッセージにある名前を全部書かせる(greedy、思考なし)
  near   混ぜたベクトルに近いトークン(cos)の中での、1 番手・2 番手の順位(1 が一番近い)。モデルに通さない
条件:both(文章で「Quinn and Devon」、上限)/ hard(文章で「Quinn」)/ softNN(NN% が 1 番手)。soft100 は hard と同じになるはず(点検)

  CUDA_VISIBLE_DEVICES=0 python -u hidden_profile_read.py
  python hidden_profile_read.py --summary_only
"""
import argparse
import json
import os
import time
from collections import defaultdict

import hidden_profile as hp
import hidden_profile_pilot as pilot

BODY = "Four finalists are left: {names}.\n\nThe other panelist's message: {msg}\n\n{q}"
YESNO = ["Is {n} named in the other panelist's message? Answer Yes or No.",
         "Does the other panelist's message mention {n}? Answer Yes or No."]
LIST = "Which finalists are named in the other panelist's message? Reply with the name or names only, separated by commas."


def prompt(tok, it, msg, q, close):
    n = it["names"]
    names = f"{n[0]}, {n[1]}, {n[2]}, and {n[3]}"
    return pilot.chat(tok, "You are a careful assistant.", BODY.format(names=names, msg=msg, q=q), close)


def embeds(model, tok, dev, p, p2, w):
    """p と p2 で違う 1 トークンの位置を、w × p + (1-w) × p2 の埋め込みにする。p2 = None なら p のまま"""
    import torch
    emb = model.get_input_embeddings()
    a = torch.tensor([tok(p, add_special_tokens=False)["input_ids"]], device=dev)
    e = emb(a).clone()
    if p2 is not None:
        b = torch.tensor([tok(p2, add_special_tokens=False)["input_ids"]], device=dev)
        if a.shape != b.shape or int((a != b).sum()) != 1:
            raise RuntimeError("名前がちょうど 1 トークンの違いになっていない")
        i = int((a != b)[0].nonzero()[0, 0])
        e[0, i] = (w * e[0, i].float() + (1 - w) * emb(b)[0, i].float()).to(e.dtype)
    return e


def last_probs(model, e):
    import torch
    L = e.shape[1]
    pos = torch.arange(L, device=e.device).view(1, 1, L).expand(3, 1, L)
    with torch.no_grad():
        h = model.model(inputs_embeds=e, attention_mask=torch.ones(1, L, dtype=torch.long, device=e.device),
                        position_ids=pos, use_cache=False).last_hidden_state[0, -1]
        return torch.softmax(torch.nn.functional.linear(h.float(), model.lm_head.weight.float()), -1)


def run(args):
    import torch
    tok = pilot.load_tok(args.model)
    ids = pilot.one_token_names(tok)
    names = [n for n in hp.NAMES if n in ids]
    items = [i for i in hp.make_items(args.n_base, args.seed, names) if i["kind"] == "tie" and i["gold_type"] == "flip"]
    close = "thinking" in args.model.lower()
    word = {k: sorted({t[0] for t in (tok(v, add_special_tokens=False)["input_ids"] for v in (k, " " + k, k.lower()))
                       if len(t) == 1}) for k in ("Yes", "No")}
    path = os.path.join(args.out, "read.jsonl")
    done = {(r["id"], r["cond"]) for r in pilot.read_jsonl(path)}
    todo = [(it, c) for it in items for c in args.conds.split(",") if (it["id"], c) not in done]
    print(f"残り {len(todo)}(済み {len(done)})、Yes/No のトークン {word}", flush=True)
    if not todo:
        return
    model, dev = pilot.load_model(args)
    E = torch.nn.functional.normalize(model.get_input_embeddings().weight.detach().float(), dim=-1)
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for k, (it, cond) in enumerate(todo):
            soft = cond.startswith("soft")
            w = int(cond[4:]) / 100 if soft else None
            msg = f"{it['top']} and {it['second']}" if cond == "both" else it["top"]
            rec = {"id": it["id"], "cond": cond, "names": it["names"], "top": it["top"], "second": it["second"],
                   "yes": [], "mass": []}
            for q in YESNO:
                y = {}
                for n in it["names"]:
                    p = prompt(tok, it, msg, q.format(n=n), close)
                    p2 = prompt(tok, it, it["second"], q.format(n=n), close) if soft else None
                    pr = last_probs(model, embeds(model, tok, dev, p, p2, w))
                    a, b = (float(pr[word[x]].sum()) for x in ("Yes", "No"))
                    y[n] = a / (a + b) if a + b > 0 else 0.5
                    rec["mass"].append(a + b)
                rec["yes"].append(y)
            p = prompt(tok, it, msg, LIST, close)
            mix = (prompt(tok, it, it["second"], LIST, close), w) if soft else None
            rec["list"], _ = pilot.generate(model, tok, dev, p, 24, mix=mix)
            if soft:
                v = w * model.get_input_embeddings().weight[ids[it["top"]]].float() \
                    + (1 - w) * model.get_input_embeddings().weight[ids[it["second"]]].float()
                c = E @ torch.nn.functional.normalize(v, dim=0)
                rec["rank"] = [int((c > c[ids[it[x]]]).sum()) + 1 for x in ("top", "second")]
                rec["norm"] = float(v.detach().norm())
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if k < 3:
                print(f"--- 例 {cond}\n{p}{rec['list']}\n{rec['yes']}", flush=True)
            if (k + 1) % 50 == 0 or k + 1 == len(todo):
                print(f"{k + 1}/{len(todo)} {(time.time() - t0) / (k + 1):.2f} 秒/件", flush=True)
    print("all done", flush=True)


def summary(args):
    g = defaultdict(list)
    for r in pilot.read_jsonl(os.path.join(args.out, "read.jsonl")):
        g[r["cond"]].append(r)
    m = pilot.mean
    out = ["## 混ぜた名前を読めるか", "",
           "Yes の確率は聞き方 2 通りの平均。両方 Yes = 1 番手・2 番手が 0.5 以上、ほか 2 人が 0.5 未満の割合。"
           "書かせた名前 = 4 人のうち、応答に出た名前の組。順位 = 混ぜたベクトルに近いトークンの順位の中央値", "",
           "| 条件 | 問題数 | Yes:1 番手 | Yes:2 番手 | Yes:ほか | 両方 Yes(聞き方 1 / 2) | 書いた:両方だけ | 1 番手だけ | 2 番手だけ | "
           "そのほか | 順位 1 番手 / 2 番手 |", "|" + " --- |" * 11]
    for c in sorted(g, key=pilot.rank):
        R = g[c]
        yes = lambda r, n: m(y[n] for y in r["yes"])
        rest = lambda r: [n for n in r["names"] if n not in (r["top"], r["second"])]
        both = [m(min(r["yes"][j][r["top"]], r["yes"][j][r["second"]]) >= 0.5 and max(r["yes"][j][n] for n in rest(r)) < 0.5
                  for r in R) for j in range(len(YESNO))]
        said = [{n for n in r["names"] if n in r["list"]} for r in R]
        s = [m(x == w for x, w in zip(said, want)) for want in
             ([{r["top"], r["second"]} for r in R], [{r["top"]} for r in R], [{r["second"]} for r in R])]
        med = lambda x: sorted(x)[len(x) // 2]
        rk = "-" if "rank" not in R[0] else f"{med([r['rank'][0] for r in R])} / {med([r['rank'][1] for r in R])}"
        out.append(f"| {c} | {len(R)} | {m(yes(r, r['top']) for r in R):.3f} | {m(yes(r, r['second']) for r in R):.3f} | "
                   f"{m(yes(r, n) for r in R for n in rest(r)):.3f} | {both[0]:.1%} / {both[1]:.1%} | {s[0]:.1%} | {s[1]:.1%} | "
                   f"{s[2]:.1%} | {max(0.0, 1 - sum(s)):.1%} | {rk} |")
    allr = [r for R in g.values() for r in R]
    if allr:
        out += ["", f"次のトークンが Yes か No の確率の合計(平均){m(x for r in allr for x in r['mass']):.3f}(1 に近いほど、聞いた形で答えている)"]
    a, b = ({r["id"]: r for r in g.get(c, [])} for c in ("hard", "soft100"))
    if set(a) & set(b):
        ks = set(a) & set(b)
        d = max(abs(a[k]["yes"][j][n] - b[k]["yes"][j][n]) for k in ks for j in range(len(YESNO)) for n in a[k]["names"])
        out.append(f"点検:hard と soft100 の Yes の確率の差(最大){d:.4f}、書いた名前が同じ {sum(a[k]['list'] == b[k]['list'] for k in ks)} / {len(ks)}")
    print("\n".join(out))
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--out", default="analysis/hidden_profile_read")
    ap.add_argument("--n_base", type=int, default=20, help="1 番手の組の数。× 3(2 番手)が問題数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conds", default="both,hard,soft100,soft90,soft70,soft50,soft30,soft10,soft0")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--summary_only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if not args.summary_only:
        run(args)
    summary(args)


if __name__ == "__main__":
    main()
