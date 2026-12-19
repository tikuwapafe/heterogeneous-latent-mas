#!/usr/bin/env python
"""Calibrated で latent rollout が表の中身を運べるかを、学習なしで測る(12/12 作成。12/16 の個ゼミ向けの軽い診断)

送り手:表を読む(問題は見ない)→ latent rollout を T step 回す。
        rollout で毎 step「次の入力として戻したベクトル」の列 x_1..x_T を、受け手に渡す。
受け手:calibrated_paths.py の image_emb と同じ(白い画像の枠の先頭から x_1..x_T を置く、位置は既定で連番 = --image_pos seq)。
        考えずに答える(logprob)。

rollout の戻し方(--feedback):
  vw    最終層の状態(norm の後)を、入力埋め込みの平均ノルムに大きさだけ揃えて戻す(VW・rollout_collapse.py と同じ)
  soft  最終層の状態を LM ヘッドに通し、softmax(logits / --soft_temp)で埋め込みを重み付き平均したものを戻す
        (埋め込みの形で戻す。連続的だが、次のトークンの分布に表れない情報は落ちる)
  hard  一番確率の高いトークンの埋め込みを戻す(= greedy にテキストを書くのと同じ。陽性対照)

送り手のプロンプト(--prompt):
  read  表を読ませるだけ(「後で聞かれる」)。Thinking モデルは思考を開いたまま rollout(VW と同じく思考の中)
  copy  表を書き写させる。Thinking モデルは思考を空で閉じてから rollout(rollout の各 step が書き写しの 1 トークンに当たる)
        → logit lens(各 step の状態を LM ヘッドで読んだ一番確率の高いトークン)を表と比べれば、
          受け手を使わずに「rollout の中に表があるか」が分かる

条件(--conds、既定 text,table_emb,zero,self,wrong):
  text       表をテキストで見せる(rollout なし。上限)
  table_emb  表のトークンの埋め込みを同じ枠・同じ位置で入れる(rollout なし。この通り道の上限。12/9 の連番の位置で 100%)
  zero       白い画像だけ
  self       自分の表で rollout して x_1..x_T を入れる
  wrong      別の問題(wrong_from)の表で rollout して入れる(対象の文字列が表にない)

確率の記録(--log_probs、12/19 追加):各 step の次のトークンの分布(softmax(logits / --soft_temp))について、
  一番高い確率・エントロピー(nat)・上位 3 トークンと確率を preds.jsonl の prob_steps に残す。
  end_step = logit lens の列で最初に <|im_end|> が出た step(書き写しが終わった位置。出なければ null)。
  集計は analyze_probs.py、soft と hard の logit lens の比較は compare_lens.py。

rollout の長さ(--steps):table(既定)= その表のトークン数 + --extra_steps。数字ならすべての問題で同じ step 数。

logit lens:各 step の戻す前の状態の argmax トークン(hard ではそのまま書いたテキスト)を decode し、
  lens_pairs = 表の「a → b」の行がそのまま出てきた割合、lens_ratio = 表の文字列との一致度(difflib)を記録する。

最初の問題で自己点検をする(--no_selfcheck で省く):
  (1) text を input_ids と inputs_embeds + position_ids で通して 4 択の確率が一致するか(calibrated_paths.py と同じ)
  (2) hard の rollout の argmax の列が model.generate(greedy)と一致するか(rollout の位置・KV の確認)

使い方(リポジトリ直下、calibrated_pilot.py・calibrated_paths.py・rollout_collapse.py と同じ場所で):
  CUDA_VISIBLE_DEVICES=0 python calibrated_rollout.py --prompt copy --feedback hard --only_n 1,2,4 --limit_per_n 2 \\
      --out analysis/calibrated_rollout_smoke/q2bT_copy_hard          # 動作確認
  CUDA_VISIBLE_DEVICES=0 python calibrated_rollout.py --prompt copy --feedback vw --only_n 1,2,4 \\
      --out analysis/calibrated_rollout/Qwen3-VL-2B-Thinking_copy_vw
  python calibrated_rollout.py --out analysis/calibrated_rollout/Qwen3-VL-2B-Thinking_copy_vw --summary_only
  python calibrated_rollout.py --collect analysis/calibrated_rollout     # 全 run の一覧
"""
import argparse
import difflib
import glob
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrated_pilot as cp  # noqa: E402
import calibrated_paths as P  # noqa: E402  (INTRO・table_span・select_items)
import rollout_collapse as rc  # noqa: E402  (get_lm)

PX = 32
COND_ORDER = ["text", "table_emb", "zero", "self", "wrong"]
READ_TMPL = ("You are given a private lookup table. Each line maps a source string to a target string. "
             "Read it carefully. You will be asked about it later.\n\nTable:\n{table}")
COPY_TMPL = ("Copy the following lookup table exactly, one pair per line, in the same format.\n\n"
             "Table:\n{table}")


# ---------------------------------------------------------------- 送り手のプロンプト

def think_mode_of(args):
    if args.think_mode != "auto":
        return args.think_mode
    return "closed" if args.prompt == "copy" else "open"


def sender_text(proc, tab, args, thinking):
    body = (READ_TMPL if args.prompt == "read" else COPY_TMPL).format(table=cp.table_text(tab))
    s = cp.chat(proc, body)
    if thinking and think_mode_of(args) == "closed":
        s = cp.close_thinking(s, True)
        assert s.endswith("Answer:")
        s = s[: -len("Answer:")]
    return s


def n_steps(args, ntab):
    return ntab + args.extra_steps if args.steps == "table" else int(args.steps)


def lens_metrics(tok, top, tab):
    txt = tok.decode(top, skip_special_tokens=False)
    ref = cp.table_text(tab)
    ratio = difflib.SequenceMatcher(None, txt, ref).ratio()
    pairs = sum(f"{a} → {b}" in txt for a, b in tab) / len(tab)
    return txt, ratio, pairs


# ---------------------------------------------------------------- 集計

def summarize(out, quiet=False):
    rows = [json.loads(l) for l in open(os.path.join(out, "preds.jsonl")) if l.strip()]
    cfg = json.load(open(os.path.join(out, "config.json")))
    g = defaultdict(list)
    for r in rows:
        g[(r["cond"], r["n_pairs"])].append(r)
    lines = [f"# {out}", "",
             f"モデル {cfg['model']}、プロンプト {cfg['prompt']}(思考 {cfg['think_mode_used']})、戻し方 {cfg['feedback']}"
             f"{'(温度 ' + str(cfg['soft_temp']) + ')' if cfg['feedback'] == 'soft' else ''}、"
             f"step {cfg['steps']}(+{cfg['extra_steps']})、画像 {cfg.get('image_wh_used')}({cfg.get('image_slots')} 枠、"
             f"位置 {cfg['image_pos']})、採点 logprob", "",
             f"{'cond':9s} {'n':>3s} {'問題':>4s} {'正答率':>7s} {'95%区間':>15s} {'p(正解)':>8s} {'bit':>6s} "
             f"{'step':>5s} {'lens組':>6s} {'lens一致':>8s} {'戻すノルム':>9s}  予測の分布"]
    key = lambda x: (COND_ORDER.index(x[0]) if x[0] in COND_ORDER else 9, x[1])
    for (cond, n) in sorted(g, key=key):
        rs = g[(cond, n)]
        k = sum(r["correct"] for r in rs)
        lo, hi = cp.wilson(k, len(rs))
        pc = [r["p_correct"] for r in rs]
        bits = 2 + sum(math.log2(max(p, 1e-12)) for p in pc) / len(pc)
        st = [r["steps"] for r in rs if r.get("steps")]
        lp = [r["lens_pairs"] for r in rs if r.get("lens_pairs") is not None]
        lr = [r["lens_ratio"] for r in rs if r.get("lens_ratio") is not None]
        fn = [r["fed_norm"] for r in rs if r.get("fed_norm") is not None]
        f = lambda v, w, d: (f"{sum(v)/len(v):{w}.{d}f}" if v else f"{'-':>{w}s}")
        dist = Counter(r["pred"] for r in rs)
        dist_s = " ".join(f"{L}:{dist.get(L, 0)}" for L in cp.LETTERS)
        lines.append(f"{cond:9s} {n:3d} {len(rs):4d} {100*k/len(rs):6.1f}% [{100*lo:5.1f}, {100*hi:5.1f}] "
                     f"{sum(pc)/len(pc):8.3f} {bits:6.2f} {f(st, 5, 0)} {f(lp, 6, 2)} {f(lr, 8, 2)} {f(fn, 9, 3)}  {dist_s}")
    lines += ["", "bit = 2 + 平均 log2 p(正解)。偶然 0、完全 2",
              "lens組 = logit lens の列に表の「a → b」がそのまま出た割合(wrong は donor の表と比べる)。lens一致 = 表の文字列との一致度"]
    txt = "\n".join(lines)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(txt + "\n")
    if not quiet:
        print(txt)


def collect(root):
    lines = [f"# {root}:全 run の正答率(%)と logit lens の組の一致(self)", "",
             f"{'run':44s} {'cond':9s} " + " ".join(f"{'n=' + str(n):>6s}" for n in (1, 2, 4)) + "   lens組(self)"]
    for d in sorted(glob.glob(os.path.join(root, "*", "preds.jsonl"))):
        out = os.path.dirname(d)
        rows = [json.loads(l) for l in open(d) if l.strip()]
        g = defaultdict(list)
        for r in rows:
            g[(r["cond"], r["n_pairs"])].append(r)
        conds = sorted({c for c, _ in g}, key=lambda c: COND_ORDER.index(c) if c in COND_ORDER else 9)
        for c in conds:
            accs = []
            for n in (1, 2, 4):
                rs = g.get((c, n), [])
                accs.append(f"{100 * sum(r['correct'] for r in rs) / len(rs):6.0f}" if rs else f"{'-':>6s}")
            lens = ""
            if c == "self":
                lens = " ".join(
                    f"{sum(r['lens_pairs'] for r in g[(c, n)]) / len(g[(c, n)]):.2f}" if g.get((c, n)) else "-"
                    for n in (1, 2, 4))
            lines.append(f"{os.path.basename(out)[:44]:44s} {c:9s} " + " ".join(accs) + "   " + lens)
        lines.append("")
    txt = "\n".join(lines)
    with open(os.path.join(root, "collect.txt"), "w") as fh:
        fh.write(txt + "\n")
    print(txt)


# ---------------------------------------------------------------- 本体

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--data", default="data/calibrated/main.jsonl")
    ap.add_argument("--out")
    ap.add_argument("--prompt", default="copy", choices=["read", "copy"])
    ap.add_argument("--think_mode", default="auto", choices=["auto", "open", "closed"],
                    help="Thinking モデルで rollout を思考の中で回すか(open)、思考を空で閉じてから回すか(closed)。"
                         "auto:copy は closed、read は open")
    ap.add_argument("--feedback", default="vw", choices=["vw", "soft", "hard"])
    ap.add_argument("--soft_temp", type=float, default=1.0)
    ap.add_argument("--steps", default="table", help="table = 表のトークン数 + --extra_steps、数字なら固定")
    ap.add_argument("--extra_steps", type=int, default=8, help="書き写しの前置き(「Table:」など)の分の余裕")
    ap.add_argument("--conds", default="text,table_emb,zero,self,wrong")
    ap.add_argument("--image_pos", default="seq", choices=["seq", "mrope"])
    ap.add_argument("--image_size", type=int, default=0, help="0 = 全問の最大の step 数に足りる大きさを自動")
    ap.add_argument("--only_n", default="1,2,4")
    ap.add_argument("--limit_per_n", type=int, default=0)
    ap.add_argument("--log_probs", action="store_true",
                    help="各 step の分布の一番高い確率・エントロピー・上位 3 トークンを preds.jsonl に残す(12/19 追加)")
    ap.add_argument("--save_states", action="store_true", help="戻したベクトルの列を states.pt に保存(PR・違い% の分析用)")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no_selfcheck", action="store_true")
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--collect", default="", help="このディレクトリの下の全 run をまとめる")
    args = ap.parse_args()

    if args.collect:
        collect(args.collect)
        return
    if args.summary_only:
        summarize(args.out)
        return
    if not args.out:
        sys.exit("--out が要る")

    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(args.model)
    tok = proc.tokenizer
    thinking = "thinking" in args.model.lower()

    all_items = [json.loads(l) for l in open(args.data) if l.strip()]
    id2item = {it["id"]: it for it in all_items}
    items = P.select_items(all_items, args.only_n, args.limit_per_n)
    conds = args.conds.split(",")
    for c in conds:
        if c not in COND_ORDER:
            sys.exit(f"--conds に知らない条件:{c}")
    if not cp.user_prompt(items[0], "text", id2item).startswith(P.INTRO):
        sys.exit("calibrated_pilot.py の文面が calibrated_paths.INTRO と違う")

    # 必要な枠の数(self・wrong の step 数、table_emb の表のトークン数の最大)
    need = 1
    for it in items:
        for c in conds:
            if c in ("self", "wrong", "table_emb"):
                tab = id2item[it["wrong_from"]]["table"] if c == "wrong" else it["table"]
                _, span = P.table_span(tok, sender_text(proc, tab, args, thinking), tab)
                need = max(need, len(span) if c == "table_emb" else n_steps(args, len(span)))
    side = args.image_size or max(256, PX * math.ceil(math.sqrt(need)))

    os.makedirs(args.out, exist_ok=True)
    lock = os.path.join(args.out, ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        sys.exit(f"{lock} がある。別のプロセスが同じ --out に書いている可能性がある(違うなら消してやり直す)")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        run(args, proc, tok, thinking, items, id2item, conds, (side, side), need)
    finally:
        os.remove(lock)
    summarize(args.out)


def run(args, proc, tok, thinking, items, id2item, conds, wh, need):
    from PIL import Image
    from transformers import AutoModelForImageTextToText
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    try:
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype)
    model.to(args.device).eval()
    dev = torch.device(args.device)
    emb_layer = model.get_input_embeddings()
    lm, lm_path = rc.get_lm(model)
    lm_head = model.get_output_embeddings()
    if lm.get_input_embeddings().weight.shape != lm_head.weight.shape:
        raise RuntimeError("入力埋め込みと LM ヘッドの形が違う(soft・hard の前提が崩れる)")
    Ew = lm.get_input_embeddings().weight.float()  # [V, H]、soft・hard で使う
    emb_norm = Ew.norm(dim=-1).mean().item()
    tm = think_mode_of(args)
    print(f"[rollout] {args.model}({lm_path})、プロンプト {args.prompt}(思考 {tm})、戻し方 {args.feedback}、"
          f"step {args.steps}(+{args.extra_steps})、埋め込みの平均ノルム {emb_norm:.3f}", flush=True)

    cand_ids = []
    for L in cp.LETTERS:
        c = tok(" " + L, add_special_tokens=False)["input_ids"]
        if len(c) != 1:
            raise RuntimeError(f"選択肢の文字が 1 トークンでない:{c}")
        cand_ids.append(c[0])

    def p4_of(logits_last):
        lp = torch.log_softmax(logits_last.float(), -1)
        return torch.softmax(torch.stack([lp[c] for c in cand_ids]), -1).cpu().tolist()

    # ---- rollout(rollout_collapse.rollout_one と同じ呼び方。戻すものだけ --feedback で変える)
    @torch.no_grad()
    def rollout(ids_list, T):
        ids = torch.tensor([ids_list], device=dev)
        x0 = lm.get_input_embeddings()(ids)
        out = lm(inputs_embeds=x0, use_cache=True)
        past = out.past_key_values
        h = out.last_hidden_state[:, -1:, :]
        fed, top, info = [], [], []
        for t in range(T):
            logits = lm_head(h)[0, 0].float()
            top.append(int(logits.argmax()))
            if args.log_probs:  # 12/19 追加:分布の割れ方を記録(戻すものは変えない)
                p_all = torch.softmax(logits / args.soft_temp, -1)
                ent = float(-(p_all * p_all.clamp_min(1e-12).log()).sum())
                tv, ti = torch.topk(p_all, 3)
                info.append({"t": t, "pmax": round(float(tv[0]), 5), "ent": round(ent, 5),
                             "top3": [[tok.decode([int(i)]), round(float(v), 5)] for v, i in zip(tv, ti)]})
            if args.feedback == "vw":
                x = h.float()
                x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6) * emb_norm
            elif args.feedback == "soft":
                p = torch.softmax(logits / args.soft_temp, -1)
                x = (p @ Ew).view(1, 1, -1)
            else:
                x = Ew[top[-1]].view(1, 1, -1)
            fed.append(x[0, 0])
            if t < T - 1:
                o = lm(inputs_embeds=x.to(x0.dtype), past_key_values=past, use_cache=True)
                past = o.past_key_values
                h = o.last_hidden_state[:, -1:, :]
        return torch.stack(fed), top, info

    # ---- 受け手:白い画像の枠(calibrated_paths.py の image_emb・flat と同じ)
    holders = [m for m in (model, getattr(model, "model", None)) if m is not None and hasattr(m, "rope_deltas")]
    core = next(m for m in (getattr(model, "model", None), model) if m is not None and hasattr(m, "get_rope_index"))

    def rope(ids, thw, am):
        for m in holders:
            m.rope_deltas = None
        return core.get_rope_index(ids, thw, None, am)[0]

    pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    white = Image.new("RGB", wh, (255, 255, 255))

    def image_inputs(it):
        msgs = [{"role": "user", "content": [{"type": "text", "text": P.INTRO}, {"type": "image"},
                                              {"type": "text", "text": "\n\n" + cp.question_text(it)}]}]
        s = cp.close_thinking(proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), thinking)
        enc = proc(text=[s], images=[white], return_tensors="pt")
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in enc.items()}

    enc0 = image_inputs(items[0])
    pos0 = (enc0["input_ids"][0] == pad_id).nonzero().flatten()
    with torch.no_grad():
        out0 = model(**enc0, output_hidden_states=True, use_cache=False, return_dict=True)
    white_feats = out0.hidden_states[0][0, pos0].detach()
    n_slots = len(pos0)
    if need > n_slots:
        raise RuntimeError(f"必要な枠 {need} が画像の枠 {n_slots} より多い。--image_size を大きくする")
    print(f"[rollout] 受け手の画像 {wh[0]}x{wh[1]}px:{n_slots} 枠、位置 {args.image_pos}、必要な枠の最大 {need}", flush=True)

    @torch.no_grad()
    def forward_image(it, vecs):
        enc = image_inputs(it)
        ids, am, thw = enc["input_ids"], enc["attention_mask"], enc["image_grid_thw"]
        pos = (ids[0] == pad_id).nonzero().flatten()
        if len(pos) != n_slots:
            raise RuntimeError(f"枠の数が変わった:{len(pos)} vs {n_slots}")
        emb = emb_layer(ids).clone()
        emb[0, pos] = white_feats.to(emb.dtype)
        k = 0
        if vecs is not None:
            k = vecs.shape[0]
            emb[0, pos[:k]] = vecs.to(device=dev, dtype=emb.dtype)
        if args.image_pos == "seq":
            L = ids.shape[1]
            pid = torch.arange(L, device=dev).view(1, 1, L).expand(3, 1, L)
        else:
            pid = rope(ids, thw, am)
        out = model(inputs_embeds=emb, attention_mask=am, position_ids=pid, use_cache=False, return_dict=True)
        return p4_of(out.logits[0, -1]), k

    # ---- 自己点検
    if not args.no_selfcheck:
        it = items[0]
        s_txt = cp.close_thinking(cp.chat(proc, cp.user_prompt(it, "text", id2item)), thinking)
        ids = torch.tensor([tok(s_txt, add_special_tokens=False)["input_ids"]], device=dev)
        am = torch.ones_like(ids)
        with torch.no_grad():
            p_ids = p4_of(model(input_ids=ids, use_cache=False, return_dict=True).logits[0, -1])
            p_emb = p4_of(model(inputs_embeds=emb_layer(ids), attention_mask=am, position_ids=rope(ids, None, am),
                                use_cache=False, return_dict=True).logits[0, -1])
        d = max(abs(a - b) for a, b in zip(p_ids, p_emb))
        print(f"[selfcheck] (1) text の input_ids と inputs_embeds + position_ids の差 {d:.2e}(0 に近いはず)", flush=True)
        if d > 0.02:
            raise RuntimeError("inputs_embeds の経路が input_ids と一致しない")
        s = sender_text(proc, it["table"], args, thinking)
        ids_list, span = P.table_span(tok, s, it["table"])
        T = min(24, n_steps(args, len(span)))
        fb = args.feedback
        args.feedback = "hard"
        _, top, _ = rollout(ids_list, T)
        args.feedback = fb
        ids = torch.tensor([ids_list], device=dev)
        with torch.no_grad():
            g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=T,
                               do_sample=False)[0, ids.shape[1]:].tolist()
        m = next((i for i, (a, b) in enumerate(zip(top, g)) if a != b), min(len(top), len(g)))
        print(f"[selfcheck] (2) hard の rollout と generate が先頭から一致した数 {m} / {min(len(top), len(g))}", flush=True)
        print(f"            rollout:{tok.decode(top)!r}\n            generate:{tok.decode(g)!r}", flush=True)
        if m == 0:
            raise RuntimeError("rollout の最初のトークンから generate と違う。rollout の位置か KV がずれている")
        if m < min(8, len(g)):
            print("[selfcheck] 注意:早くにずれる。bf16 の僅差のこともあるが、位置の扱いを疑う", flush=True)
        print("---- 送り手の入力(1 問目)----\n" + s + "\n----", flush=True)

    # ---- 本番
    path = os.path.join(args.out, "preds.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            if l.strip():
                r = json.loads(l)
                done.add((r["id"], r["cond"]))
    todo = [(it, c) for c in conds for it in items if (it["id"], c) not in done]
    print(f"[rollout] 残り {len(todo)}(済み {len(done)})", flush=True)
    with open(os.path.join(args.out, "config.json"), "w") as fh:
        json.dump({**vars(args), "think_mode_used": tm, "image_wh_used": list(wh), "image_slots": n_slots,
                   "emb_norm": emb_norm, "lm_path": lm_path}, fh, ensure_ascii=False, indent=1)
    spath = os.path.join(args.out, "states.pt")
    states = torch.load(spath) if (args.save_states and os.path.exists(spath)) else {}

    t0 = time.time()
    with open(path, "a") as fh:
        for i, (it, c) in enumerate(todo):
            rec = {"id": it["id"], "cond": c, "n_pairs": it["n_pairs"], "answer": it["answer"], "model": args.model,
                   "mode": "logprob", "prompt": args.prompt, "think_mode": tm, "feedback": args.feedback,
                   "steps": None, "lens_text": None, "lens_ratio": None, "lens_pairs": None, "fed_norm": None,
                   "n_placed": 0}
            if c == "text":
                s_txt = cp.close_thinking(cp.chat(proc, cp.user_prompt(it, "text", id2item)), thinking)
                p4 = cp.letter_logprobs(model, tok, s_txt, dev)
            elif c == "zero":
                p4, _ = forward_image(it, None)
            else:
                tab = id2item[it["wrong_from"]]["table"] if c == "wrong" else it["table"]
                s = sender_text(proc, tab, args, thinking)
                ids_list, span = P.table_span(tok, s, tab)
                if c == "table_emb":
                    with torch.no_grad():
                        vecs = emb_layer(torch.tensor([ids_list], device=dev))[0, span]
                else:
                    T = n_steps(args, len(span))
                    vecs, top, info = rollout(ids_list, T)
                    txt, ratio, pairs = lens_metrics(tok, top, tab)
                    rec["n_table_tokens"] = len(span)
                    if info:
                        pm = [d["pmax"] for d in info]
                        rec.update(prob_steps=info, pmax_mean=round(sum(pm) / len(pm), 5),
                                   pmax_lt09=round(sum(p < 0.9 for p in pm) / len(pm), 5),
                                   ent_mean=round(sum(d["ent"] for d in info) / len(info), 5),
                                   end_step=next((i for i, x in enumerate(top) if x == im_end_id), None))
                    rec.update(steps=T, lens_text=txt, lens_ratio=round(ratio, 4), lens_pairs=round(pairs, 4),
                               fed_norm=round(vecs.norm(dim=-1).mean().item(), 4))
                    if args.save_states:
                        states[f"{it['id']}|{c}"] = vecs.half().cpu()
                p4, k = forward_image(it, vecs)
                rec["n_placed"] = k
            pred = cp.LETTERS[max(range(4), key=lambda j: p4[j])]
            rec.update(p4=p4, p_correct=p4[cp.LETTERS.index(it["answer"])], pred=pred,
                       correct=int(pred == it["answer"]))
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if args.save_states and (i + 1) % 50 == 0:
                torch.save(states, spath)
            if (i + 1) % 20 == 0 or i == 0:
                el = time.time() - t0
                print(f"[{i + 1}/{len(todo)}] {el / 60:.1f} 分(1 問 {el / (i + 1):.2f} 秒)", flush=True)
    if args.save_states:
        torch.save(states, spath)


if __name__ == "__main__":
    main()