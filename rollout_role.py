#!/usr/bin/env python
"""latent rollout の戻し方の比較:送り手 1 人・受け手 1 人(12/29 作成。学習なし、codec なし、KV キャッシュは渡さない)

送り手が rollout し、各 step で「次の入力として戻したベクトル」の列を、受け手の user message の先頭(テキストの位置)に入れる。

  send     送り手だけを回して保存する
     --prompt   copy   問題文を一字一句書き写す(思考は空で閉じる。noq_rollout_codec.py と同じ文面。T = 問題文のトークン数 + 8)
                solve  VW の単体用の文面(step-by-step、prompts.build_agent_messages_single_agent)。思考は開いたまま
     --feedback hard   確率が最大の単語の埋め込み
                soft   softmax(logits / --temp) → 上位 --topn 語だけ残して正規化(0 = 全語彙)→ 埋め込みの重み付き平均
                vw     最終層の状態を、埋め込みの平均ノルムに揃えて戻す(codec なしの VW と同じ)
     終了トークンが一番確率の高い語になったら終わり。--max_steps が上限
  recv     保存した rollout を受け手に渡して生成する
     --view     q      問題文あり(VW の judger の文面)
                noq    問題文なし(prompts.build_judger_user_prompt_noq)
     --steps    先頭の何 step を渡すか(0 = 全部)。rollout は 1 本を使い回し、先頭だけを切り出す
     --cond     self / shuf(別の問題の rollout、Sattolo)/ zero(何も渡さない。--sender は不要)
     乱数は問題ごとに固定(seed と問題の番号だけで決まる)ので、止めて再開しても同じ結果になる
  entropy  保存した h から、Single-threaded(arXiv 2508.03440)の公式コードと同じエントロピーを計算し直す(rollout はしない)
           softmax(logits / 0.6) の全語彙のエントロピー ÷ log(語彙数)。send/<名前>/entropy_norm.pt に保存し、summary が読む
  summary  送り手と受け手の一覧を出す

保存先:--root(既定 repro_runs/role)の下の send/<送り手の名前>/ と recv/<受け手の名前>/。どちらも途中から再開できる
  send/<名前>/<key>.pt   ids(各 step の最大確率の語)、pmax、entropy(nat、温度 1 の全語彙)、top_ids・top_p(上位 10 語)、
                         h(最終層の状態、fp16)、fed(soft で戻したベクトル。hard は ids、vw は h から作り直す)、t(各 step までの秒)

  CUDA_VISIBLE_DEVICES=0 python -u rollout_role.py send --prompt solve --feedback soft --temp 0.6 --topn 10 --n 20
  CUDA_VISIBLE_DEVICES=0 python -u rollout_role.py recv --sender solve_soft_t0.6_top10 --view noq --steps 80 --n 20
  python rollout_role.py summary
"""
import argparse
import difflib
import glob
import json
import math
import os
import re
import statistics as stat
import sys
import time
from argparse import Namespace
from itertools import islice

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "repro"))

import torch  # noqa: E402

from noq_hidden import MARKER, QWEN, char_span_tokens, qkey, sattolo, splice  # noqa: E402

COPY_TMPL = "Copy the following question exactly, word for word.\n\nQuestion:\n{question}"  # noq_rollout_codec.py と同じ
CUTS = [80, 256, 1024]


# ---------------------------------------------------------------- 共通

def sender_name(a):
    s = f"{a.prompt}_{a.feedback}"
    if a.feedback == "soft":
        s += f"_t{a.temp:g}_" + (f"top{a.topn}" if a.topn else "all")
    return s


def recv_name(a):
    if a.cond == "zero":
        return f"{a.view}__zero"
    return f"{a.view}__{a.sender}__{a.steps or 'end'}__{a.cond}"


def load_items(a):
    if a.data:
        items = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()][: a.n]
    else:
        from data import load_gsm8k
        items = list(islice(load_gsm8k(split="test"), a.n))
    if len(items) != a.n:
        raise RuntimeError(f"{len(items)} 問しか読めない(--n {a.n})")
    return items


def load_model(a):
    import rollout_collapse as rc
    from transformers.utils import logging as hf_logging
    from models import ModelWrapper
    hf_logging.disable_progress_bar()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = ModelWrapper(a.model, dev, use_vllm=False,
                     args=Namespace(latent_space_realign=False, use_second_HF_model=False, model_name=a.model, task="gsm8k"))
    lm, _ = rc.get_lm(w.model)
    Ew = lm.get_input_embeddings().weight.detach().float()
    return Namespace(w=w, model=w.model, tok=w.tokenizer, dev=dev, lm=lm, head=w.model.get_output_embeddings(), Ew=Ew,
                     norm=Ew.norm(dim=-1).mean().item(), dtype=lm.get_input_embeddings().weight.dtype)


def check_config(path, cfg):
    """再開するとき、前と違う設定が混ざらないようにする(問題数だけは増やしてよい)"""
    if os.path.exists(path):
        old = json.load(open(path, encoding="utf-8"))
        diff = {k: (old.get(k), v) for k, v in cfg.items() if k != "n" and old.get(k) != v}
        if diff:
            sys.exit(f"{path} と設定が違う(前, 今):{diff}\n別の --root にするか、古いフォルダを移してください")
        cfg = {**cfg, "n": max(cfg["n"], old["n"])}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []


def grade(text, gold):
    """GSM8K の採点。公式の採点は 1,000 のようなカンマ入りの答えを読み違えるので、数字の間のカンマを先に除く。
    18 と 18.00 は同じとみなす"""
    from utils import extract_answer_with_meta
    num = lambda x: None if x is None else (f"{float(x):g}" if re.fullmatch(r"[-+]?\d+(\.\d+)?", x) and len(x) < 15 else x)  # noqa: E731
    clean = lambda x: re.sub(r"(?<=\d),(?=\d)", "", x)  # noqa: E731
    pred = extract_answer_with_meta(clean(text), "gsm8k")[0]
    return pred, bool(pred and gold and num(pred.strip()) == num(clean(gold)))


def sync(m):
    if m.dev.type == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------- 送り手

def sender_ids(m, prompt, question, model_name):
    """(プロンプトの文, トークン列, copy のときの問題文のトークン数)"""
    if prompt == "copy":
        import calibrated_pilot as cp
        s = m.w.render_chat([{"role": "user", "content": COPY_TMPL.format(question=question)}], add_generation_prompt=True)
        s = cp.close_thinking(s, True)
        s = s[: -len("Answer:")]
    else:
        from prompts import build_agent_messages_single_agent
        msgs = build_agent_messages_single_agent(question, args=Namespace(method="baseline", model_name=QWEN, task="gsm8k"))
        s = m.w.render_chat(msgs, add_generation_prompt=True)
        if not s.rstrip().endswith("<think>"):
            raise RuntimeError("プロンプトの末尾が <think> ではない(Thinking モデルを使う):" + repr(s[-60:]))
    enc = m.tok(s, add_special_tokens=False, return_offsets_mapping=True)
    st = s.find(question)
    if st < 0:
        raise RuntimeError("プロンプトの中に問題文がない")
    return s, enc["input_ids"], len(char_span_tokens(enc["offset_mapping"], st, st + len(question)))


def mix_weights(logits, temp, topn):
    """温度で割って確率にする → 上位 topn 語を残す → 合計を 1 にする。(語の番号 か None, 重み)"""
    p = torch.softmax(logits / temp, -1)
    if topn:
        v, i = p.topk(topn)
        return i, v / v.sum()
    return None, p


@torch.no_grad()
def rollout(m, ids, T, feedback, temp, topn, ends):
    x0 = m.lm.get_input_embeddings()(torch.tensor([ids], device=m.dev))
    sync(m)
    t0 = time.time()
    out = m.lm(inputs_embeds=x0, use_cache=True)
    past, h = out.past_key_values, out.last_hidden_state[0, -1]
    r = {k: [] for k in ("ids", "pmax", "entropy", "top_ids", "top_p", "h", "fed", "t")}
    ended = False
    for t in range(T):
        logits = m.head(h.view(1, 1, -1))[0, 0].float()
        logp = torch.log_softmax(logits, -1)
        p = logp.exp()
        tv, ti = p.topk(10)
        top = int(ti[0])  # CPU に取り出すので、ここで GPU の計算を待つ
        if top in ends:
            ended = True
            break
        if feedback == "hard":
            x = m.Ew[top]
        elif feedback == "vw":
            x = h.float()
            x = x / x.norm().clamp_min(1e-6) * m.norm
        else:
            i, wgt = mix_weights(logits, temp, topn)
            x = wgt @ (m.Ew if i is None else m.Ew[i])
            r["fed"].append(x.half())
        r["ids"].append(top)
        r["pmax"].append(tv[0])
        r["entropy"].append(-(p * logp).sum())
        r["top_ids"].append(ti)
        r["top_p"].append(tv)
        r["h"].append(h.half())
        r["t"].append(time.time() - t0)
        if t < T - 1:
            o = m.lm(inputs_embeds=x.view(1, 1, -1).to(x0.dtype), past_key_values=past, use_cache=True)
            past, h = o.past_key_values, o.last_hidden_state[0, -1]
    sync(m)
    n = len(r["ids"])
    rec = {"ids": torch.tensor(r["ids"], dtype=torch.long), "t": torch.tensor(r["t"]), "ended": ended,
           "t_total": time.time() - t0}
    for k in ("pmax", "entropy", "top_ids", "top_p", "h", "fed"):
        if r[k]:
            rec[k] = torch.stack(r[k]).cpu()
    assert n == len(rec["t"])
    return rec


def message_vectors(m, rec, feedback, steps):
    """保存した rollout から、受け手に渡すベクトル [N, H]"""
    n = len(rec["ids"]) if not steps else min(steps, len(rec["ids"]))
    if n == 0:
        return None
    if feedback == "hard":
        return m.Ew[rec["ids"][:n].to(m.dev)]
    if feedback == "vw":
        h = rec["h"][:n].to(m.dev).float()
        return h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6) * m.norm
    return rec["fed"][:n].to(m.dev).float()


def broken(r):
    """受け手の文章が崩れている = 20 語未満で終わった、または終わりの 64 単語に違う単語が 12 種類以下(短い文では 1/3 以下)"""
    w = r["llm_resp"].split()[-64:]
    return r["gen_tokens"] < 20 or (len(w) >= 10 and len(set(w)) <= min(12, len(w) / 3))


def looped(ids, w=64, kinds=12):
    """終わりの w 語に、違う語が kinds 種類以下しかない = 繰り返しに崩れている"""
    return len(ids) >= w and len(set(ids[-w:])) <= kinds


def self_check_sender(m, a, q, ends):
    _, ids, nq = sender_ids(m, a.prompt, q, a.model)
    T = 48
    r = rollout(m, ids, T, "hard", 1.0, 0, ends)
    x = torch.tensor([ids], device=m.dev)
    with torch.no_grad():
        g = m.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=T, do_sample=False)[0, len(ids):].tolist()
    g = g[: next((i for i, t in enumerate(g) if t in ends), len(g))]
    h = r["ids"].tolist()
    k = min(len(h), len(g))
    same = next((i for i in range(k) if h[i] != g[i]), k)
    print(f"[点検] hard の rollout と通常の greedy 生成:先頭から {same} / {k} 語が一致", flush=True)
    if same == 0 and k:
        raise RuntimeError("最初の語から違う")
    c = rollout(m, ids, 8, "soft", 1e-3, 10, ends)
    n = min(len(c["ids"]), len(h))
    if n:
        d = (message_vectors(m, c, "soft", n) - m.Ew[r["ids"][:n].to(m.dev)]).abs().max().item()
        print(f"[点検] 温度をほぼ 0 にした soft と hard:{'一致' if c['ids'][:n].tolist() == h[:n] else '不一致'}、"
              f"ベクトルの差の最大 {d:.1e}", flush=True)


def cmd_send(a):
    items = load_items(a)
    name = sender_name(a)
    out = os.path.join(a.root, "send", name)
    os.makedirs(out, exist_ok=True)
    check_config(os.path.join(out, "config.json"),
                 {k: getattr(a, k) for k in ("prompt", "feedback", "temp", "topn", "max_steps", "model", "data", "n")})
    log = os.path.join(out, "send.jsonl")
    done = {r["key"] for r in read_jsonl(log)}
    todo = [(i, it) for i, it in enumerate(items) if qkey(it["question"]) not in done]
    print(f"[send] {name}:{len(todo)} 問(済み {len(done)})→ {out}", flush=True)
    if not todo:
        return
    m = load_model(a)
    ends = {m.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")} - {None}
    s0, _, _ = sender_ids(m, a.prompt, todo[0][1]["question"], a.model)
    print("[send] プロンプト:\n" + s0 + "\n" + "-" * 40, flush=True)
    self_check_sender(m, a, todo[0][1]["question"], ends)
    with open(log, "a", encoding="utf-8") as f:
        for c, (i, it) in enumerate(todo):
            q, key = it["question"], qkey(it["question"])
            _, ids, nq = sender_ids(m, a.prompt, q, a.model)
            r = rollout(m, ids, nq + 8 if a.prompt == "copy" else a.max_steps, a.feedback, a.temp, a.topn, ends)
            tops = r["ids"].tolist()
            text = m.tok.decode(tops, skip_special_tokens=False)
            pred, ok = grade(text.split("</think>")[-1], str(it["gold"]).strip()) if "</think>" in text else (None, False)
            torch.save({k: v for k, v in r.items()}, os.path.join(out, key + ".pt"))
            rec = {"key": key, "problem_idx": i, "steps": len(tops), "ended": r["ended"], "t_sender": round(r["t_total"], 3),
                   "prompt_tokens": len(ids), "q_tokens": nq, "thought_done": "</think>" in text, "looped": looped(tops),
                   "prediction": pred, "gold": str(it["gold"]).strip(), "ok": ok,
                   "pmax_mean": r["pmax"].float().mean().item() if tops else None,
                   "pmax_lt09": (r["pmax"] < 0.9).float().mean().item() if tops else None,
                   "entropy_mean": r["entropy"].float().mean().item() if tops else None, "text": text}
            if a.prompt == "copy":
                body = text.split("Question:\n", 1)[-1].strip()
                rec["copy_ratio"] = difflib.SequenceMatcher(None, body, q, autojunk=False).ratio()
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[send] {c + 1}/{len(todo)} step {len(tops)} 終了 {r['ended']} 正解 {ok} {r['t_total']:.1f} 秒 "
                  f"最大確率の平均 {rec['pmax_mean'] or 0:.3f}", flush=True)
    print("[send] all done", flush=True)


# ---------------------------------------------------------------- 受け手

def receiver_prompt(m, view, question):
    from prompts import build_agent_message_sequential_latent_mas, build_judger_user_prompt_noq
    pa = Namespace(model_name="vw-run", task="gsm8k")  # これまでの VW の評価と同じ文面(system は helpful assistant)
    if view == "q":
        msgs = build_agent_message_sequential_latent_mas(role="judger", question=question, context="",
                                                         method="vision_latent_mas_codec_new", args=pa)
    else:
        msgs = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": build_judger_user_prompt_noq("latent", "gsm8k", "", pa)}]
    msgs = [dict(x) for x in msgs]
    for x in msgs:
        if x["role"] == "user":
            x["content"] = MARKER + "\n" + x["content"]
    s = m.w.render_chat(msgs, add_generation_prompt=True)
    if s.count(MARKER) != 1:
        raise RuntimeError("目印が 1 つではない")
    enc = m.tok(s, add_special_tokens=False, return_offsets_mapping=True)
    st = s.find(MARKER)
    return s, enc["input_ids"], char_span_tokens(enc["offset_mapping"], st, st + len(MARKER))


def cmd_recv(a):
    if a.cond != "zero" and not a.sender:
        sys.exit("--sender が必要(send/ の下のフォルダの名前)")
    items = load_items(a)
    name = recv_name(a)
    out = os.path.join(a.root, "recv", name)
    os.makedirs(out, exist_ok=True)
    cfg = {k: getattr(a, k) for k in ("sender", "view", "steps", "cond", "seed", "shuffle_seed", "temperature", "top_p",
                                      "max_new_tokens", "model", "data", "n")}
    # shuf の並べ替えは問題数で変わるので、問題数を変えて続きを回せない
    path = os.path.join(out, "config.json")
    if a.cond == "shuf" and os.path.exists(path) and json.load(open(path, encoding="utf-8"))["n"] != a.n:
        sys.exit("shuf は問題数を変えて続きを回せない(並べ替えが変わる)。別の --root にするか、古いフォルダを移してください")
    send_dir, feedback = None, None
    if a.cond != "zero":
        send_dir = os.path.join(a.root, "send", a.sender)
        feedback = json.load(open(os.path.join(send_dir, "config.json"), encoding="utf-8"))["feedback"]
        lack = [i for i, it in enumerate(items) if not os.path.exists(os.path.join(send_dir, qkey(it["question"]) + ".pt"))]
        if lack:
            sys.exit(f"送り手 {a.sender} の rollout が {len(lack)} 問ない。先に send を終わらせてください")
    check_config(path, cfg)
    preds = os.path.join(out, "preds.jsonl")
    done = {r["problem_idx"] for r in read_jsonl(preds)}
    todo = [i for i in range(len(items)) if i not in done]
    print(f"[recv] {name}:{len(todo)} 問(済み {len(done)})→ {out}", flush=True)
    if not todo:
        return
    m = load_model(a)
    perm = sattolo(len(items), a.shuffle_seed) if a.cond == "shuf" else list(range(len(items)))
    holders = [x for x in (m.model, getattr(m.model, "model", None)) if x is not None and hasattr(x, "rope_deltas")]
    with open(preds, "a", encoding="utf-8") as f:
        for c, i in enumerate(todo):
            it, donor = items[i], items[perm[i]]
            q, gold = it["question"], str(it["gold"]).strip()
            s, ids, span = receiver_prompt(m, a.view, q)
            if c == 0:
                print("[recv] プロンプト(目印の所に rollout が入る):\n" + s + "\n" + "-" * 40, flush=True)
            vecs, t_msg = None, 0.0
            if a.cond != "zero":
                r = torch.load(os.path.join(send_dir, qkey(donor["question"]) + ".pt"), map_location="cpu")
                vecs = message_vectors(m, r, feedback, a.steps)
                n = 0 if vecs is None else len(vecs)
                t_msg = float(r["t_total"]) if n == len(r["ids"]) else float(r["t"][n - 1])  # 渡した step までの時間
            with torch.no_grad():
                emb = m.lm.get_input_embeddings()(torch.tensor([ids], device=m.dev))[0]
                x = splice(emb, span, vecs).unsqueeze(0)
                for hd in holders:
                    hd.rope_deltas = None
                torch.manual_seed(a.seed * 1_000_003 + i)
                torch.cuda.manual_seed_all(a.seed * 1_000_003 + i)
                sync(m)
                t0 = time.time()
                g = m.model.generate(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long, device=m.dev),
                                     max_new_tokens=a.max_new_tokens, do_sample=a.temperature > 0,
                                     temperature=a.temperature, top_p=a.top_p, pad_token_id=m.tok.pad_token_id)[0]
                sync(m)
            text = m.tok.decode(g, skip_special_tokens=True)
            pred, ok = grade(text, gold)
            rec = {"problem_idx": i, "question": q, "gold": gold, "prediction": pred, "ok": ok, "llm_resp": text,
                   "donor_idx": perm[i], "donor_gold": str(donor["gold"]).strip(),
                   "donor_match": grade(text, str(donor["gold"]).strip())[1],
                   "n_vectors": 0 if vecs is None else int(vecs.shape[0]), "judger_in": int(x.shape[1]),
                   "gen_tokens": int(g.shape[0]), "thought_done": "</think>" in text,
                   "t_sender": round(t_msg, 3), "t_receiver": round(time.time() - t0, 3)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[recv] {c + 1}/{len(todo)} 渡した本数 {rec['n_vectors']} 答え {pred}(正解 {gold}){'○' if ok else '×'} "
                  f"生成 {rec['gen_tokens']} 語 {rec['t_receiver']:.1f} 秒", flush=True)
    print("[recv] all done", flush=True)


# ---------------------------------------------------------------- 集計

def lcs(a, b):
    """最長共通部分列の長さ(ビット並列)"""
    pos = {}
    for i, x in enumerate(a):
        pos[x] = pos.get(x, 0) | (1 << i)
    full = (1 << len(a)) - 1
    v = full
    for y in b:
        u = v & pos.get(y, 0)
        v = ((v + u) | (v - u)) & full
    return len(a) - bin(v).count("1")


def rouge_l(a, b):
    if not a or not b:
        return 0.0
    k = lcs(a, b)
    return 2 * k / (len(a) + len(b))


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def pct(x):
    return f"{100 * x:.1f}"


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + " --- |" * len(head))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


ENT_T = 0.6  # Single-threaded の実行スクリプトの温度


@torch.no_grad()
def cmd_entropy(a):
    """保存した最終層の状態から、温度 ENT_T・全語彙・log(語彙数)で割ったエントロピーを step ごとに出す"""
    m = None
    for d in sorted(glob.glob(os.path.join(a.root, "send", "*", ""))):
        name, path = os.path.basename(d[:-1]), os.path.join(d, "entropy_norm.pt")
        old = torch.load(path, map_location="cpu") if os.path.exists(path) else {}
        keys = [r["key"] for r in read_jsonl(os.path.join(d, "send.jsonl")) if r["key"] not in old]
        if not keys:
            print(f"[entropy] {name}:済み {len(old)} 問", flush=True)
            continue
        cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
        if cfg["model"] != a.model:
            sys.exit(f"{name} のモデルは {cfg['model']}。--model を合わせてください")
        m = m or load_model(a)
        gaps = []
        for k in keys:
            x = torch.load(os.path.join(d, k + ".pt"), map_location="cpu")
            if not len(x["ids"]):
                old[k] = torch.zeros(0)
                continue
            out = []
            for i in range(0, len(x["h"]), 128):
                l = m.head(x["h"][i:i + 128].to(m.dev, m.dtype).unsqueeze(1))[:, 0].float()
                p1, p = torch.log_softmax(l, -1), torch.log_softmax(l / ENT_T, -1)
                gaps.append((-(p1.exp() * p1).sum(-1).cpu() - x["entropy"][i:i + 128].float()).abs())
                out.append((-(p.exp() * p).sum(-1) / math.log(l.shape[-1])).cpu())
            old[k] = torch.cat(out)
        torch.save(old, path + ".tmp")
        os.replace(path + ".tmp", path)
        g = torch.cat(gaps) if gaps else torch.zeros(1)
        print(f"[entropy] {name}:{len(keys)} 問を計算。点検:温度 1 で計算し直した値と保存した値の差 平均 {g.mean():.1e} 最大 {g.max():.1e}"
              + ("" if g.mean() < 0.02 else "  ← 差が大きい。使わずに確認してください"), flush=True)
    print("[entropy] all done", flush=True)


PREFIX = [32, 64, 128, 256, 512, 1024]


def prefix_rouge(A, B, L):
    """両方が L step 以上ある問題だけ、先頭 L step どうしの ROUGE-L。長さが同じなので F1 = 再現率 = 適合率"""
    v = [rouge_l(p[:L], q[:L]) for p, q in zip(A, B) if len(p) >= L and len(q) >= L]
    return f"{sum(v) / len(v):.3f} ({len(v)})" if v else "-"


LONG = "(切らない)"


def cut_sender(rec, x, cap, tok):
    """送り手の記録と rollout を先頭 cap step にそろえる(上限 cap で作ったときと同じ値になる)"""
    if len(x["ids"]) <= cap and (x["ended"] or len(x["ids"]) < cap):
        return rec, x
    y = {k: v[:cap] if torch.is_tensor(v) and v.dim() else v for k, v in x.items()}
    y.update(ended=False, t_total=float(x["t"][cap - 1]) if len(x["ids"]) > cap else x["t_total"])
    tops = y["ids"].tolist()
    text = tok.decode(tops, skip_special_tokens=False)
    pred, ok = grade(text.split("</think>")[-1], rec["gold"]) if "</think>" in text else (None, False)
    return {**rec, "steps": len(tops), "ended": False, "t_sender": round(y["t_total"], 3), "text": text, "prediction": pred, "ok": ok,
            "thought_done": "</think>" in text, "looped": looped(tops), "pmax_mean": y["pmax"].float().mean().item(),
            "pmax_lt09": (y["pmax"] < 0.9).float().mean().item(), "entropy_mean": y["entropy"].float().mean().item()}, y


def cmd_summary(a):
    sd = {}
    for p in sorted(glob.glob(os.path.join(a.root, "send", "*", "send.jsonl"))):
        sd[os.path.basename(os.path.dirname(p))] = {r["key"]: r for r in read_jsonl(p)}
    ids = {n: {k: torch.load(os.path.join(a.root, "send", n, k + ".pt"), map_location="cpu") for k in d} for n, d in sd.items()} \
        if a.detail else {}
    if a.cap and a.detail:
        from transformers import AutoTokenizer
        for n in [n for n in sd if n.startswith("solve_") and any(len(x["ids"]) > a.cap for x in ids[n].values())]:
            tok = AutoTokenizer.from_pretrained(json.load(open(os.path.join(a.root, "send", n, "config.json"), encoding="utf-8"))["model"])
            sd[n + LONG], ids[n + LONG] = sd[n], ids[n]
            z = {k: cut_sender(r, ids[n][k], a.cap, tok) for k, r in sd[n].items()}
            sd[n], ids[n] = {k: v[0] for k, v in z.items()}, {k: v[1] for k, v in z.items()}
    ent = {}
    for n in ids:
        p = os.path.join(a.root, "send", n.replace(LONG, ""), "entropy_norm.pt")
        if os.path.exists(p):
            e = torch.load(p, map_location="cpu")
            ent[n] = {k: e[k][:len(x["ids"])] for k, x in ids[n].items() if k in e and len(x["ids"])}
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    for pr in ("solve", "copy"):
        names = [n for n in sd if n.startswith(pr + "_") and sd[n]]
        if not names:
            continue
        rows = []
        for n in names:
            v = list(sd[n].values())
            end = [r["steps"] for r in v if r["ended"]]
            base = [n, len(v), pct(mean([r["ended"] for r in v]))]
            if pr == "solve":
                base += [pct(sum(s <= c for s in end) / len(v)) for c in CUTS]
                base += [pct(mean([r["thought_done"] for r in v])), pct(mean([r["ok"] for r in v]))]
            else:
                base += [f"{mean([r['copy_ratio'] for r in v]):.3f}"]
            base += [int(stat.median(r["steps"] for r in v)), pct(mean([r["looped"] for r in v])),
                     f"{mean([r['pmax_mean'] for r in v if r['steps']]):.3f}",
                     pct(mean([r["pmax_lt09"] for r in v if r["steps"]])),
                     f"{mean([r['entropy_mean'] for r in v if r['steps']]):.3f}", f"{mean([r['t_sender'] for r in v]):.1f}"]
            rows.append(base)
        print(f"## 送り手({'考える' if pr == 'solve' else '運ぶ'})\n")
        mid = [f"{c} step までに終了%" for c in CUTS] + ["</think> あり%", "送り手自身の正答%"] if pr == "solve" else ["書き写しの一致"]
        table(["送り手", "問題数", "終了%"] + mid + ["step の中央値", "繰り返し%", "最大確率", "0.9 未満%", "エントロピー", "秒/問"], rows)
        if a.detail:
            rows = []
            for n in names:
                r = [n]
                for lo, hi in zip([0] + CUTS, CUTS + [10 ** 9]):
                    pm = [x["pmax"][lo:hi].float() for x in ids[n].values() if len(x["ids"]) > lo]
                    pm = torch.cat(pm) if pm else torch.zeros(0)
                    r.append(f"{pm.mean():.3f} / {100 * (pm < 0.9).float().mean():.1f}" if len(pm) else "-")
                h = f"{pr}_hard"
                if h in ids and n != h and not n.endswith(LONG):
                    ks = [k for k in ids[n] if k in ids[h]]
                    A, B = [ids[n][k]["ids"].tolist() for k in ks], [ids[h][k]["ids"].tolist() for k in ks]
                    first = [next((i for i, (x, y) in enumerate(zip(p, q)) if x != y), min(len(p), len(q))) for p, q in zip(A, B)]
                    r += [f"{mean([rouge_l(p, q) for p, q in zip(A, B)]):.3f}", int(stat.median(first)) if first else "-"]
                else:
                    r += ["-", "-"]
                rows.append(r)
            print("最大確率の平均 / 0.9 未満の step の%(step の区間ごと)と、hard の文章との近さ\n")
            table(["送り手", "0–80", "80–256", "256–1024", "1024–", "hard との ROUGE-L", "hard と初めて分かれる step(中央値)"], rows)
            h = f"{pr}_hard"
            rows = []
            for n in names:
                if h in ids and n != h and not n.endswith(LONG):
                    ks = [k for k in ids[n] if k in ids[h]]
                    A, B = [ids[n][k]["ids"].tolist() for k in ks], [ids[h][k]["ids"].tolist() for k in ks]
                    rows.append([n] + [prefix_rouge(A, B, L) for L in PREFIX])
            if rows:
                print("先頭 L step どうしの hard との ROUGE-L(かっこ内は両方が L step 以上ある問題数)\n")
                table(["送り手"] + [f"L={L}" for L in PREFIX], rows)
            rows = []
            for n in [n for n in names if ent.get(n)]:
                v = list(ent[n].values())
                row = [n, len(v), f"{mean([x.mean().item() for x in v]):.4f}"]
                for lo, hi in zip([0] + CUTS, CUTS + [10 ** 9]):
                    c = torch.cat([x[lo:hi] for x in v])
                    row.append(f"{c.mean():.4f}" if len(c) else "-")
                rows.append(row)
            if rows:
                print(f"正規化エントロピー(温度 {ENT_T}・全語彙・÷ log(語彙数)。問題ごとの平均の平均と、step の区間ごと)\n")
                table(["送り手", "問題数", "平均", "0–80", "80–256", "256–1024", "1024–"], rows)
    rows = []
    for p in sorted(glob.glob(os.path.join(a.root, "recv", "*", "preds.jsonl"))):
        v = read_jsonl(p)
        if not v:
            continue
        k, n = sum(r["ok"] for r in v), len(v)
        lo, hi = wilson(k, n)
        name = os.path.basename(os.path.dirname(p))
        rows.append([name, n, pct(k / n), f"{pct(lo)}–{pct(hi)}", pct(mean([r["thought_done"] for r in v])),
                     pct(mean(["####" in r["llm_resp"] for r in v])), pct(mean([broken(r) for r in v])),
                     int(stat.median(r["n_vectors"] for r in v)), int(stat.median(r["gen_tokens"] for r in v)),
                     f"{mean([r['t_sender'] for r in v]):.1f}", f"{mean([r['t_receiver'] for r in v]):.1f}",
                     f"{mean([r['t_sender'] + r['t_receiver'] for r in v]):.1f}",
                     pct(mean([r["donor_match"] for r in v])) if name.endswith("__shuf") else "-"])
    if rows:
        print("## 受け手(q = 問題文あり、noq = 問題文なし)\n")
        table(["条件", "問題数", "正答%", "95% 区間", "</think> あり%", "#### あり%", "崩れ%", "渡した本数(中央値)", "生成(中央値)", "送り手 秒", "受け手 秒",
               "合計 秒", "渡した問題の答えと一致%"], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    com = argparse.ArgumentParser(add_help=False)
    com.add_argument("--root", default="repro_runs/role")
    com.add_argument("--n", type=int, default=200)
    com.add_argument("--model", default=QWEN)
    com.add_argument("--data", default="", help="動作確認用の jsonl(question・gold)。既定は GSM8K test の先頭から")
    s = sub.add_parser("send", parents=[com])
    s.add_argument("--prompt", required=True, choices=["copy", "solve"])
    s.add_argument("--feedback", required=True, choices=["hard", "soft", "vw"])
    s.add_argument("--temp", type=float, default=1.0)
    s.add_argument("--topn", type=int, default=10, help="soft で残す語の数(0 = 全語彙)")
    s.add_argument("--max_steps", type=int, default=2048)
    r = sub.add_parser("recv", parents=[com])
    r.add_argument("--sender", default="")
    r.add_argument("--view", required=True, choices=["q", "noq"])
    r.add_argument("--steps", type=int, default=0)
    r.add_argument("--cond", default="self", choices=["self", "shuf", "zero"])
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--shuffle_seed", type=int, default=0)
    r.add_argument("--temperature", type=float, default=0.6)
    r.add_argument("--top_p", type=float, default=0.95)
    r.add_argument("--max_new_tokens", type=int, default=2048)
    sub.add_parser("entropy", parents=[com])
    u = sub.add_parser("summary", parents=[com])
    u.add_argument("--detail", type=int, default=1, help="1 = 保存した .pt も読んで、区間ごとの確率と hard との近さを出す")
    u.add_argument("--cap", type=int, default=0, help="「考える」の送り手を先頭 cap step にそろえて比べる(0 = そのまま)")
    a = ap.parse_args()
    if a.cmd == "send" and a.feedback == "soft" and (a.temp <= 0 or a.topn < 0):
        sys.exit("--temp は正、--topn は 0 以上")
    if a.cmd == "send" and a.feedback != "soft":
        a.temp, a.topn = 1.0, 0  # 使わない
    {"send": cmd_send, "recv": cmd_recv, "entropy": cmd_entropy, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
