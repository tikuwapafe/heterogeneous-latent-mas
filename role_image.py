#!/usr/bin/env python3
"""画像枠に rollout を戻す試行(2027/1/2 作成)。送り手だけ、GSM8K の先頭 20 問、考える課題。学習なし、codec なし。
ふつうは launch_image.sh から使う。rollout_role.py は読み込むだけで変えない(Pass@1 の実行と混ざらない)

戻す場所
  text  これまでと同じ(プロンプトのすぐ後ろに続ける)
  imgA  <|vision_start|> を 1 つ置き、その後ろに戻すベクトルだけを並べる。大きさはそのまま
  imgB  imgA と同じ並びで、全ベクトルを同じ倍率(--b_norm / 語の埋め込みの平均ノルム、約 11.2 倍)で大きくする
        1 本目のベクトルはどの場所でもプロンプトの末尾の状態から作る。位置番号は 3 つとも連番。DeepStack は使わない
戻すもの
  hard  確率が最大の語の埋め込み
  soft  温度 0.6 → top-k 20 → top-p 0.95 → 上位 10 語 → 合計を 1 にして埋め込みの重み付き平均
  vw    最終層の状態を、語の埋め込みの平均ノルムにそろえる

  run      ① 9 条件の rollout と、② 同じ文章を読ませた分布の比較。問題を GPU ごとに分ける(--shard 0/4)
           ② は、text・hard の rollout の文章に固定する。その各 step の状態から hard・soft・vw のベクトル列を作り、
           列全体を text / imgA / imgB / imgA2d / imgB2d に入れて、次の語の分布を比べる
           (2d = 位置番号を画像と同じ縦横にする。正方形に近い格子)
  summary  一覧と、先に決めた基準での判定
  compare  テキストの位置と画像枠を、soft・hard のそれぞれで細かく比べる
  check    本番の hard と分かれた場所と、終わらなかった rollout の末尾

保存先 --root(既定 repro_runs/role_image)。問題ごとに保存し、同じコマンドで続きから
  roll/<場所>_<戻すもの>/<key>.json・.pt   ids、pmax、entropy(温度 1、nat)、top_ids・top_p(上位 20 語)、
                                          mix_ids・mix_w(soft で混ぜた語と重み)、h(最終層の状態、fp16)
  dist/<key>.pt                           ② の step ごとの値

分布の差は JS(自然対数、最大 0.693)。温度 0.6 の確率で計算し(Single-threaded の公式コードと同じ温度)、温度 1 の値も保存する
"""
import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "repro"))

import torch  # noqa: E402

import rollout_role as rr  # noqa: E402
from noq_hidden import QWEN, qkey  # noqa: E402

PLACES, FEEDS = ["text", "imgA", "imgB"], ["hard", "soft", "vw"]
READS = ["text", "imgA", "imgB", "imgA2d", "imgB2d"]
JA = {"text": "テキスト", "imgA": "画像枠A", "imgB": "画像枠B", "imgA2d": "画像枠A・2次元", "imgB2d": "画像枠B・2次元"}
TEMP, TOPK, TOPP, TOPN = 0.6, 20, 0.95, 10
JST = (0.6, 1.0)  # JS を出す温度。判定は先頭
# 判定の基準(1/2 に、結果を見る前に決めた。20 問用)
N_PILOT, MAX_LOOP, MIN_DONE, MIN_Q, MIN_RATIO = 20, 4, 10, 15, 2.0


# ---------------------------------------------------------------- ベクトルを作る

def soft_weights(logits):
    """[..., V] → 語の番号と重み [..., TOPN]。top-p は「手前までの合計が TOPP 未満の語」を残す(1 位は必ず残る)"""
    v, i = torch.softmax(logits / TEMP, -1).topk(TOPK, -1)
    v = v / v.sum(-1, keepdim=True)
    v = v * ((v.cumsum(-1) - v) < TOPP)
    v, i = v[..., :TOPN], i[..., :TOPN]
    return i, v / v.sum(-1, keepdim=True)


def feed_vectors(m, h, logits, feed):
    """soft・vw:最終層の状態 h [N, H] と logits [N, V] → 戻すベクトル [N, H](大きくする前)と、混ぜた語・重み"""
    if feed == "vw":
        h = h.float()
        return h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6) * m.norm, None, None
    i, w = soft_weights(logits)
    return torch.einsum("nk,nkh->nh", w, m.Ew[i]), i, w


def scale_of(m, a, place):
    return a.b_norm / m.norm if place.startswith("imgB") else 1.0


def logits_of(m, h):
    return m.head(h.to(m.dtype).unsqueeze(1))[:, 0].float()


# ---------------------------------------------------------------- ① rollout

@torch.no_grad()
def rollout(m, a, ids, T, place, feed):
    emb = m.lm.get_input_embeddings()
    rr.sync(m)
    t0 = time.time()
    out = m.lm(inputs_embeds=emb(torch.tensor([ids], device=m.dev)), use_cache=True)
    past, h = out.past_key_values, out.last_hidden_state[0, -1:]
    if place != "text":  # 記号を 1 つ置く。この位置の予測は使わない
        past = m.lm(inputs_embeds=emb(torch.tensor([[m.vs]], device=m.dev)), past_key_values=past, use_cache=True).past_key_values
    s, r, ended = scale_of(m, a, place), {k: [] for k in ("ids", "pmax", "entropy", "top_ids", "top_p", "mix_ids", "mix_w", "h")}, False
    for t in range(T):
        logits = logits_of(m, h)
        logp = torch.log_softmax(logits[0], -1)
        p = logp.exp()
        top = int(p.topk(10).indices[0])  # rollout_role.py と同じ選び方(同点のとき、取り出す数でも選ばれる語が変わる)
        tv, ti = p.topk(20)
        if top in m.ends:
            ended = True
            break
        # hard は記録した語そのものを戻す。bf16 の logits は 1 位が同点になりやすく、argmax と topk で選ぶ語が違うことがある
        x, mi, mw = (m.Ew[[top]], None, None) if feed == "hard" else feed_vectors(m, h, logits, feed)
        r["ids"].append(top)
        r["pmax"].append(tv[0])
        r["entropy"].append(-(p * logp).sum())
        r["top_ids"].append(ti)
        r["top_p"].append(tv)
        r["h"].append(h[0].half())
        if mi is not None:
            r["mix_ids"].append(mi[0])
            r["mix_w"].append(mw[0])
        if t < T - 1:
            o = m.lm(inputs_embeds=(x * s).view(1, 1, -1).to(m.dtype), past_key_values=past, use_cache=True)
            past, h = o.past_key_values, o.last_hidden_state[0, -1:]
    rr.sync(m)
    rec = {"ids": torch.tensor(r.pop("ids"), dtype=torch.long), "ended": ended, "t_total": time.time() - t0}
    rec.update({k: torch.stack(v).cpu() for k, v in r.items() if v})
    return rec


# ---------------------------------------------------------------- ② 同じ文章を読ませる

def positions(L, n, read):
    """プロンプト L 語、(記号 1 つ)、ベクトル n 本の位置番号 [3, 1, 全長]。2d は画像と同じ縦横の番号"""
    k = L if read == "text" else L + 1
    pos = torch.arange(k + n).repeat(3, 1)
    if read.endswith("2d"):
        w = math.ceil(math.sqrt(n))
        j = torch.arange(n)
        pos[:, k:] = torch.stack([torch.full((n,), k), k + j // w, k + j % w])
    return pos[:, None]


@torch.no_grad()
def read_states(m, a, ids, x, read):
    """ベクトル列 x [n, H] を入れて 1 回で読ませ、各ベクトルの位置の最終層の状態 [n, H] を返す(i 番目 = i 本目を読んだ後)"""
    pre = ids if read == "text" else ids + [m.vs]
    e = m.lm.get_input_embeddings()(torch.tensor([pre], device=m.dev))[0]
    e = torch.cat([e, (x * scale_of(m, a, read)).to(e.dtype)])
    return m.lm(inputs_embeds=e[None], position_ids=positions(len(ids), len(x), read).to(m.dev), use_cache=False).last_hidden_state[0, len(pre):]


def js_div(la, lb):
    """log 確率 [N, V] どうしの JS(自然対数)"""
    mid = torch.logaddexp(la, lb) - math.log(2)
    return 0.5 * ((la.exp() * (la - mid)).sum(-1) + (lb.exp() * (lb - mid)).sum(-1))


@torch.no_grad()
def dist(m, a, ids, base):
    """base = text・hard の rollout。step ごとの値を返す"""
    H = base["h"].to(m.dev)
    n = len(H)
    X = {f: [] for f in FEEDS}
    for i in range(0, n, 128):
        lg = logits_of(m, H[i:i + 128])
        for f in FEEDS:
            X[f].append(base["ids"][i:i + 128].to(m.dev) if f == "hard" else feed_vectors(m, H[i:i + 128], lg, f)[0])
    X = {f: (m.Ew[torch.cat(v)] if f == "hard" else torch.cat(v)) for f, v in X.items()}
    S = {(r, f): read_states(m, a, ids, X[f], r) for r in READS for f in FEEDS}
    out = {}
    for i in range(0, n, 64):
        for T in JST:
            lp = {k: torch.log_softmax(logits_of(m, h[i:i + 64]) / T, -1) for k, h in S.items()}
            top = {k: v.argmax(-1) for k, v in lp.items()}
            for (r, f), l in lp.items():
                v = {f"js_place_{T}": js_div(l, lp["text", f]),    # 入力は同じ、場所だけ text と違う
                     f"js_feed_{T}": js_div(l, lp[r, "hard"])}     # 場所は同じ、入力だけ hard と違う
                if T == 1.0:
                    v.update(top=top[r, f], same_place=(top[r, f] == top["text", f]).float(),
                             same_feed=(top[r, f] == top[r, "hard"]).float(), pmax=l.max(-1).values.exp(),
                             entropy=-(l.exp() * l).sum(-1))
                for k, x in v.items():
                    out.setdefault((r, f, k), []).append(x.cpu())
    out = {f"{r}|{f}|{k}": torch.cat(v) for (r, f, k), v in out.items()}
    # 点検:text・hard をまとめて読ませたときの 1 位の語と、rollout で実際に出た次の語
    out["check"] = (out["text|hard|top"][:-1] == base["ids"][1:]).float().mean().item() if n > 1 else 1.0
    out["n"] = n
    return out


# ---------------------------------------------------------------- 実行

def save(obj, path, js=False):
    with open(path + ".tmp", "w" if js else "wb", **({"encoding": "utf-8"} if js else {})) as f:
        json.dump(obj, f, ensure_ascii=False) if js else torch.save(obj, f)
    os.replace(path + ".tmp", path)


def cmd_run(a):
    k, g = map(int, a.shard.split("/"))
    items = rr.load_items(a)
    mine = [i for i in range(len(items)) if i % g == k]
    os.makedirs(os.path.join(a.root, "dist"), exist_ok=True)
    cfg = {x: getattr(a, x) for x in ("max_steps", "b_norm", "model", "data", "n")} | {"soft": [TEMP, TOPK, TOPP, TOPN]}
    # 4 つが同時に書くので、フォルダごとに設定を分けて持つ
    os.makedirs(os.path.join(a.root, "config"), exist_ok=True)
    rr.check_config(os.path.join(a.root, "config", f"{k}of{g}.json"), cfg)
    m = rr.load_model(a)
    m.ends = {m.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")} - {None}
    m.vs = m.tok.convert_tokens_to_ids("<|vision_start|>")
    if m.vs is None or m.vs != m.model.config.vision_start_token_id:
        raise RuntimeError("<|vision_start|> の番号がモデルの設定と合わない")
    print(f"[image] {a.shard}:{len(mine)} 問。語の埋め込みの平均ノルム {m.norm:.3f}、B の倍率 {scale_of(m, a, 'imgB'):.2f}", flush=True)
    prompt = {i: rr.sender_ids(m, "solve", items[i]["question"], a.model)[1] for i in mine}
    path = lambda c, i, e: os.path.join(a.root, "roll", c, qkey(items[i]["question"]) + e)  # noqa: E731

    def roll(place, feed):
        c = f"{place}_{feed}"
        os.makedirs(os.path.join(a.root, "roll", c), exist_ok=True)
        for i in mine:
            if os.path.exists(path(c, i, ".json")):
                continue
            r = rollout(m, a, prompt[i], a.max_steps, place, feed)
            tops = r["ids"].tolist()
            text = m.tok.decode(tops, skip_special_tokens=False)
            done = "</think>" in text
            pred, ok = rr.grade(text.split("</think>")[-1], str(items[i]["gold"]).strip()) if done else (None, False)
            save(r, path(c, i, ".pt"))
            rec = {"problem_idx": i, "cond": c, "steps": len(tops), "ended": r["ended"], "thought_done": done, "looped": rr.looped(tops),
                   "prediction": pred, "gold": str(items[i]["gold"]).strip(), "ok": ok, "t_sender": round(r["t_total"], 2),
                   "pmax_mean": r["pmax"].float().mean().item() if tops else None,
                   "entropy_mean": r["entropy"].float().mean().item() if tops else None, "text": text}
            save(rec, path(c, i, ".json"), js=True)
            print(f"[image] {c} 問題 {i} step {len(tops)} 終了 {r['ended']} 考え終えた {done} 繰り返し {rec['looped']} 正解 {ok} "
                  f"{r['t_total']:.1f} 秒", flush=True)

    for place in PLACES:  # hard を先に回し、画像枠で崩れるかが早く分かるようにする
        roll(place, "hard")
    for i in mine:
        p = os.path.join(a.root, "dist", qkey(items[i]["question"]) + ".pt")
        if os.path.exists(p):
            continue
        base = torch.load(path("text_hard", i, ".pt"), map_location="cpu")
        if not len(base["ids"]):
            continue
        t0 = time.time()
        d = dist(m, a, prompt[i], base)
        save(d, p)
        print(f"[image] 分布 問題 {i} {d['n']} step {time.time() - t0:.1f} 秒 点検(rollout の語との一致){d['check']:.3f}", flush=True)
    for feed in FEEDS[1:]:
        for place in PLACES:
            roll(place, feed)
    print(f"[image] {a.shard} all done", flush=True)


# ---------------------------------------------------------------- 集計

def judge(loops, done, js_text, js_img):
    """先に決めた基準。loops・done は hard の問題数、js_* は問題ごとの hard と soft の JS"""
    held = loops <= MAX_LOOP and done >= MIN_DONE
    up = sum(y > x for x, y in zip(js_text, js_img))
    mt, mi = sum(js_text) / len(js_text), sum(js_img) / len(js_img)
    ratio = mi / mt if mt > 0 else float("inf") if mi > 0 else 1.0
    return held, up, ratio, up >= MIN_Q and ratio >= MIN_RATIO


def cmd_summary(a):
    items = rr.load_items(a)
    keys = [qkey(it["question"]) for it in items]
    R = {}
    for p in PLACES:
        for f in FEEDS:
            c = f"{p}_{f}"
            fs = {k: os.path.join(a.root, "roll", c, k + ".json") for k in keys}
            R[c] = {k: json.load(open(x, encoding="utf-8")) for k, x in fs.items() if os.path.exists(x)}
    mean = lambda v: sum(v) / len(v) if v else float("nan")  # noqa: E731
    med = lambda v: sorted(v)[len(v) // 2] if v else "-"  # noqa: E731
    ids = {c: {k: torch.load(os.path.join(a.root, "roll", c, k + ".pt"), map_location="cpu")["ids"].tolist() for k in d} for c, d in R.items()}
    print("## ① rollout の結果(繰り返し・考え終えた・正解は問題数)\n")
    rows = []
    for c, d in R.items():
        p, f = c.split("_")
        v, both = list(d.values()), [k for k in d if k in R["text_hard"]]
        num = [r for r in v if r["steps"]]
        rows.append([JA[p], f, len(v), sum(r["looped"] for r in v), sum(r["thought_done"] for r in v), sum(r["ended"] for r in v),
                     sum(r["ok"] for r in v), med([r["steps"] for r in v]), f"{mean([r['pmax_mean'] for r in num]):.3f}",
                     f"{mean([r['entropy_mean'] for r in num]):.3f}",
                     "-" if c == "text_hard" else f"{mean([rr.rouge_l(ids['text_hard'][k], ids[c][k]) for k in both]):.3f}",
                     f"{mean([r['t_sender'] for r in v]):.0f}"])
    rr.table(["場所", "戻すもの", "問題数", "繰り返し", "考え終えた", "終了", "正解", "step の中央値", "最大確率", "エントロピー",
              "テキスト・hard との ROUGE-L", "秒/問"], rows)
    old = os.path.join(a.main_root, "send", "solve_hard")
    same = [k for k in ids["text_hard"] if os.path.exists(os.path.join(old, k + ".pt"))]
    if same:
        eq = sum(torch.load(os.path.join(old, k + ".pt"), map_location="cpu")["ids"].tolist() == ids["text_hard"][k] for k in same)
        print(f"点検:テキスト・hard が本番の rollout と完全に同じ {eq} / {len(same)} 問\n")

    D = {k: torch.load(p, map_location="cpu") for k in keys if os.path.exists(p := os.path.join(a.root, "dist", k + ".pt"))}
    if not D:
        print("② はまだない")
        return
    q = lambda r, f, x: [d[f"{r}|{f}|{x}"].float().mean().item() for d in D.values()]  # noqa: E731  問題ごとの平均
    T = JST[0]
    print(f"## ② 同じ文章(テキスト・hard の rollout)を読ませた結果({len(D)} 問。問題ごとの平均の平均。JS は温度 {T}、最大 0.693)\n")
    rr.table(["読ませる場所", "入力", "場所の影響:JS", "1 位の語の一致%", "戻し方の影響:JS(hard との差)", "1 位の語の一致%", "最大確率", "エントロピー"],
             [[JA[r], f] + (["-", "-"] if r == "text" else [f"{mean(q(r, f, f'js_place_{T}')):.4f}", rr.pct(mean(q(r, f, "same_place")))])
              + (["-", "-"] if f == "hard" else [f"{mean(q(r, f, f'js_feed_{T}')):.4f}", rr.pct(mean(q(r, f, "same_feed")))])
              + [f"{mean(q(r, f, 'pmax')):.3f}", f"{mean(q(r, f, 'entropy')):.3f}"] for r in READS for f in FEEDS])
    c = [d["check"] for d in D.values()]
    print(f"点検:まとめて読ませたときの 1 位の語と、rollout で出た語の一致 平均 {mean(c):.3f} 最小 {min(c):.3f}\n")

    print("## 判定(結果を見る前に決めた基準)\n")
    full = all(len(d) == len(items) for d in (R["text_hard"], R["imgA_hard"], R["imgB_hard"], D))
    if len(items) != N_PILOT or not full:
        print(f"判定は {N_PILOT} 問の hard と ② がそろってから出す")
        return
    jt, rows, J = q("text", "soft", f"js_feed_{T}"), [], {}
    for p in ("imgA", "imgB"):
        v = R[p + "_hard"].values()
        lo, dn = sum(r["looped"] for r in v), sum(r["thought_done"] for r in v)
        held, up, ratio, big = J[p] = judge(lo, dn, jt, q(p, "soft", f"js_feed_{T}"))
        rows.append([JA[p], f"{lo}({MAX_LOOP} 以下)", f"{dn}({MIN_DONE} 以上)", "保たれた" if held else "崩れた",
                     f"{up} / {len(jt)}({MIN_Q} 以上)", f"{ratio:.2f} 倍({MIN_RATIO:g} 以上)", "大きくなった" if big else "大きくなっていない"])
    rr.table(["場所", "hard の繰り返し", "hard の考え終えた", "hard", "soft との差がテキストより大きい問題", "差の平均の比", "hard と soft の差"], rows)
    use = "imgB" if J["imgB"][0] else "imgA" if J["imgA"][0] else None
    if use is None:
        print("→ A・B とも hard が崩れた:キャッシュ案へ")
    else:
        print(f"→ 使うのは{JA[use]}。hard と soft の差は" + ("大きくなった:画像枠を主に、200 問へ" if J[use][3] else "大きくなっていない:キャッシュ案へ"))


def period(ids, longest=600):
    """末尾が同じ並びの繰り返しなら、その 1 周の長さ(3 周以上続くとき)。なければ 0"""
    for p in range(1, min(longest, len(ids) // 3) + 1):
        if ids[-p:] == ids[-2 * p:-p] == ids[-3 * p:-2 * p]:
            return p
    return 0


def cmd_check(a):
    """本番の rollout と分かれた場所、画像枠の hard・soft が終わらなかったときの末尾を出す(GPU は使わない)"""
    items = rr.load_items(a)
    load = lambda d, k: torch.load(os.path.join(d, k + ".pt"), map_location="cpu")  # noqa: E731
    new, old = os.path.join(a.root, "roll", "text_hard"), os.path.join(a.main_root, "send", "solve_hard")
    rows = []
    for i, it in enumerate(items):
        k = qkey(it["question"])
        if not all(os.path.exists(os.path.join(d, k + ".pt")) for d in (new, old)):
            continue
        x, y = load(new, k), load(old, k)
        u, v = x["ids"].tolist(), y["ids"].tolist()
        s = next((j for j in range(min(len(u), len(v))) if u[j] != v[j]), min(len(u), len(v)))
        tie = (x["top_p"][:, 0] == x["top_p"][:, 1]).nonzero()[:, 0].tolist()
        rows.append([i, len(u), len(v), "同じ" if u == v else s, len(tie), next((t for t in tie if t <= s), "-")])
    print("## 本番の hard との比較\n")
    rr.table(["問題", "step(今回)", "step(本番)", "最初に違う step", "1 位が同点の step 数", "違う所より前で最初の同点"], rows)
    print("## 末尾の繰り返し(1 周の長さ。0 = 同じ並びの繰り返しではない)\n")
    for c in [f"{p}_{f}" for p in PLACES for f in ("hard", "soft")]:
        fs = {i: os.path.join(a.root, "roll", c, qkey(it["question"]) + ".json") for i, it in enumerate(items)}
        v = {i: json.load(open(f, encoding="utf-8")) for i, f in fs.items() if os.path.exists(f)}
        bad = {i: r for i, r in v.items() if not r["ended"]}
        pd = {i: period(load(os.path.join(a.root, "roll", c), qkey(items[i]["question"]))["ids"].tolist()) for i in bad}
        print(f"{c}:終わらなかった {len(bad)} / {len(v)} 問、うち繰り返し {sum(x > 0 for x in pd.values())} 問  {pd}")
        if c.startswith("imgB"):
            for i in list(bad)[:3]:
                print(f"  [問題 {i} の末尾] {bad[i]['text'][-300:]!r}")


BANDS = [(0, 64), (64, 256), (256, 1024), (1024, 10 ** 9)]


def cmd_compare(a):
    """テキストの位置と画像枠を、soft と hard のそれぞれで細かく比べる(保存した結果だけを使う。GPU は使わない)"""
    items = rr.load_items(a)
    keys = [qkey(it["question"]) for it in items]
    mean = lambda v: sum(v) / len(v) if v else float("nan")  # noqa: E731
    med = lambda v: sorted(v)[len(v) // 2] if v else "-"  # noqa: E731
    num = lambda v, d=4: f"{mean(v):.{d}f}" if v else "-"  # noqa: E731
    name = lambda b: f"{b[0]}〜{b[1]}" if b[1] < 10 ** 9 else f"{b[0]}〜"  # noqa: E731
    P, J = {}, {}
    for p in PLACES:
        for f in ("hard", "soft"):
            d = os.path.join(a.root, "roll", f"{p}_{f}")
            ok = [k for k in keys if os.path.exists(os.path.join(d, k + ".json"))]
            J[p, f] = {k: json.load(open(os.path.join(d, k + ".json"), encoding="utf-8")) for k in ok}
            P[p, f] = {k: torch.load(os.path.join(d, k + ".pt"), map_location="cpu") for k in ok}

    print("## 1. soft の問題ごとの結果(step 数。○ 正解、△ 考え終えたが不正解、× 考え終えず、繰 繰り返し)\n")
    mark = lambda r: f"{r['steps']} " + ("○" if r["ok"] else "△" if r["thought_done"] else "繰" if r["looped"] else "×")  # noqa: E731
    cell = lambda p, k: mark(J[p, "soft"][k]) if k in J[p, "soft"] else "-"  # noqa: E731
    rr.table(["問題"] + [JA[p] for p in PLACES], [[i] + [cell(p, k) for p in PLACES] for i, k in enumerate(keys)])

    print("## 2. rollout の文章は、同じ戻し方のテキストの位置とどこで分かれるか\n")
    rows = []
    for f in ("soft", "hard"):
        for p in PLACES[1:]:
            z = [(P["text", f][k]["ids"].tolist(), P[p, f][k]["ids"].tolist()) for k in keys if k in P["text", f] and k in P[p, f]]
            first = [next((j for j, (x, y) in enumerate(zip(u, v)) if x != y), min(len(u), len(v))) for u, v in z]
            rows.append([f, JA[p], len(z), med(first), min(first) if first else "-", max(first) if first else "-"]
                        + [num([rr.rouge_l(u[:L], v[:L]) for u, v in z if min(len(u), len(v)) >= L], 3) for L in (64, 256, 512)]
                        + [num([rr.rouge_l(u, v) for u, v in z], 3)])
    rr.table(["戻し方", "場所", "問題数", "最初に分かれる step:中央値", "最小", "最大", "ROUGE-L 先頭 64", "先頭 256", "先頭 512", "全体"], rows)

    print("## 3. soft で実際に混ぜた重み(rollout 中。文章は場所ごとに違う。step ごとの平均)\n")
    rows = []
    for p in PLACES:
        for b in BANDS:
            w = [x["mix_w"][b[0]:b[1]].float() for x in P[p, "soft"].values() if len(x["ids"]) > b[0]]
            if not w:
                continue
            n, w = len(w), torch.cat(w)
            e = -(w * w.clamp_min(1e-12).log()).sum(-1) / math.log(TOPN)
            rows.append([JA[p], name(b), n, len(w), f"{w[:, 0].mean():.3f}", f"{e.mean():.4f}", rr.pct((w[:, 1] == 0).float().mean().item()),
                         f"{(w > 0).sum(-1).float().mean():.2f}"])
    rr.table(["場所", "step", "問題数", "step 数", "1 位の語の重み", "ソフトさ(÷log 10)", "1 語だけ(= hard と同じ)の step%", "混ぜた語の数"], rows)

    D = [torch.load(f, map_location="cpu") for k in keys if os.path.exists(f := os.path.join(a.root, "dist", k + ".pt"))]
    if not D:
        print("同じ文章を読ませた結果はまだない")
        return
    T = JST[0]
    g = lambda d, r, f, x: d[f"{r}|{f}|{x}"].float()  # noqa: E731
    sure = lambda d: g(d, "text", "hard", "pmax") >= 0.9  # noqa: E731  迷いの有無は、テキストの位置・hard の最大確率で分ける

    def per(r, f, x, sel):
        """sel に入る step の問題ごとの平均"""
        v = [g(d, r, f, x)[sel(d)] for d in D]
        return [x.mean().item() for x in v if len(x)]

    groups = [("全部", lambda d: torch.ones_like(sure(d))), ("迷わない step(最大確率 0.9 以上)", sure), ("迷う step(0.9 未満)", lambda d: ~sure(d))]
    groups += [(f"step {name(b)}", lambda d, b=b: (torch.arange(d["n"]) >= b[0]) & (torch.arange(d["n"]) < b[1])) for b in BANDS]
    print(f"## 4. 同じ文章を読ませたとき、場所を変えた影響(JS は温度 {T}、最大 0.693。問題ごとの平均の平均。{len(D)} 問)\n")
    rows = []
    for r in READS[1:]:
        for gn, sel in groups:
            s, h = per(r, "soft", f"js_place_{T}", sel), per(r, "hard", f"js_place_{T}", sel)
            rows.append([JA[r], gn, len(s), num(s), num(h), f"{sum(x > y for x, y in zip(s, h))} / {len(s)}",
                         num([100 * x for x in per(r, "soft", "same_place", sel)], 1), num([100 * x for x in per(r, "hard", "same_place", sel)], 1)])
    rr.table(["場所", "step の種類", "問題数", "soft:JS", "hard:JS", "soft の方が大きい問題", "soft:1 位の語の一致%", "hard:1 位の語の一致%"], rows)

    print("## 5. soft と hard の差は、場所によって変わるか(同じ文章、場所ごとの JS)\n")
    rows = []
    for gn, sel in groups:
        t = per("text", "soft", f"js_feed_{T}", sel)
        v = {r: per(r, "soft", f"js_feed_{T}", sel) for r in READS}
        rows.append([gn, len(t)] + [num(v[r]) + ("" if r == "text" else f"({sum(y > x for x, y in zip(t, v[r]))})") for r in READS])
    rr.table(["step の種類", "問題数"] + [JA[r] + ("" if r == "text" else "(テキストより大きい問題数)") for r in READS], rows)

    print("## 6. soft の次の語の分布(同じ文章)\n")
    rows = []
    for r in READS:
        js = torch.cat([g(d, r, "soft", f"js_place_{T}") for d in D])
        qs = ["-"] * 3 if r == "text" else [f"{x:.4f}" for x in torch.quantile(js, torch.tensor([0.5, 0.9, 0.99])).tolist()]
        rows.append([JA[r], num(per(r, "soft", "pmax", groups[0][1]), 3), num(per(r, "soft", "entropy", groups[0][1]), 3)] + qs)
    rr.table(["場所", "最大確率", "エントロピー", "テキストとの JS:中央値", "上位 10%", "上位 1%"], rows)

    from collections import Counter
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    for r in ("imgA", "imgB"):
        c, m = Counter(), 0
        for d in D:
            x, y = d["text|soft|top"].tolist(), d[f"{r}|soft|top"].tolist()
            ch = [(u, v) for u, v in zip(x, y) if u != v]
            m += len(ch)
            c.update(ch)
        print(f"{JA[r]}:soft で 1 位の語が変わった {m} step。多い順(テキスト → {JA[r]}):"
              + "、".join(f"{tok.decode([u])!r}→{tok.decode([v])!r} {n}" for (u, v), n in c.most_common(12)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary", "check", "compare"])
    ap.add_argument("--root", default="repro_runs/role_image")
    ap.add_argument("--main_root", default="repro_runs/role_main_cap2048", help="点検に使う本番の rollout")
    ap.add_argument("--model", default=QWEN)
    ap.add_argument("--data", default="", help="試験用の jsonl")
    ap.add_argument("--n", type=int, default=N_PILOT)
    ap.add_argument("--max_steps", type=int, default=2048)
    ap.add_argument("--b_norm", type=float, default=15.3, help="B の大きさの基準(画像の埋め込みの平均ノルム)")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    {"run": cmd_run, "summary": cmd_summary, "check": cmd_check, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
