#!/usr/bin/env python
"""2 段の表(案 B):考えない送り手が 2 つの表を読んだときの状態から、codec が「つないだ表」を K 本で作る

送り手:頼みごと(「表 1 の第 1 の文字列ごとに、つながる第 3 の文字列を求めよ」)を先に、その後に表 1・表 2 を読む。
        問題(対象と選択肢)は見ない。考えない(生成しない、1 回の forward だけ)。表 1・表 2 の部分の各トークンの
        第 --layer 層の状態(--feat layer)か入力埋め込み(--feat emb)を codec に渡す。
codec :codec_train.py の Codec と同じ形(入力の自己注意 → K 個のクエリが読む → 埋め込みの空間へ)。
        出力 = 出発点 + 学習する差分(0 から、埋め込みの目盛り emb_norm/√H を掛ける)。
        出発点(--base):t1 = 表 1 の埋め込みの線形補間(第 1 の文字列は正しい位置にあり、第 3 の文字列だけが足りない)、
        both = 表 1・表 2 の埋め込みをつなげて線形補間、none = 0。
受け手:codec_train.py と同じ(1 段の表の文面で表の位置に K 本、考えずに答える、凍結)。問題は「どの第 1 の文字列が
        対象の第 3 の文字列につながるか」で、Calibrated の問題と同じ形。
損失 :A〜D の交差エントロピー + --distill × 先生との差。先生 = Calibrated で学習済みの codec(--teacher、同じ K)が
        正しいつないだ表から作る K 本(Coconut の「言葉の推論を潜在で置き換える」の、置き換え先を先生の K 本にしたもの)。
        差 = Σ‖生徒 − 先生‖² / Σ‖先生‖²(表ごと)。--distill 0 で答えの損失だけ。
データ:毎ステップ新しいランダムな 2 段の表(calibrated_2hop.py と同じ作り方、表 2 の順番は別)。n はカリキュラム
        (--n_start から、直近 --promote_window 問の正答率が --promote_acc で 2 倍、--n_cap まで)。
評価 :data/calibrated/twohop.jsonl(n = 4・8・16 各 20 問)の self・wrong。比べる相手:
        受け手が 2 つの表を考えずに読む 35/60/50%、TextMAS(送り手が 900〜2,700 トークン考えて書く)100/100/95%。

使い方(リポジトリ直下で):
  CUDA_VISIBLE_DEVICES=0 python twohop_codec_train.py --out runs_2hop/k64_l14_d1 --K 64 --feat layer --layer 14 --smoke
  CUDA_VISIBLE_DEVICES=0 python twohop_codec_train.py --out runs_2hop/k64_l14_d1 --K 64 --feat layer --layer 14
  python twohop_codec_train.py --out runs_2hop/k64_l14_d1 --summary_only
"""
import argparse
import json
import math
import os
import random
import string
import sys
import time
from collections import defaultdict, deque

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrated_pilot as cp  # noqa: E402
import calibrated_paths as P  # noqa: E402  (char_span_tokens)
import codec_train as ct  # noqa: E402  (Codec・Env・pad_batch)

LETTERS = cp.LETTERS


# ---------------------------------------------------------------- データ

def rand_2hop(rng, n, k, n_queries):
    used = set()

    def fresh():
        while True:
            s = "".join(rng.choice(string.ascii_lowercase) for _ in range(k))
            if s not in used:
                used.add(s)
                return s

    A = [fresh() for _ in range(n)]
    B = [fresh() for _ in range(n)]
    C = [fresh() for _ in range(n)]
    t1 = [[A[i], B[i]] for i in range(n)]
    t2 = [[B[i], C[i]] for i in range(n)]
    rng.shuffle(t1)
    rng.shuffle(t2)
    comp = [[a, C[A.index(a)]] for a, _ in t1]
    qs = []
    for _ in range(n_queries):
        qi = rng.randrange(n)
        others = [A[i] for i in range(n) if i != qi]
        distract = rng.sample(others, 3) if len(others) >= 3 else others + [fresh() for _ in range(3 - len(others))]
        rng.shuffle(distract)
        pos = rng.randrange(4)
        options = distract[:pos] + [A[qi]] + distract[pos:]
        qs.append({"target": C[qi], "options": options, "answer": LETTERS[pos]})
    return {"n_pairs": n, "t1": t1, "t2": t2, "composed": comp, "queries": qs}


# ---------------------------------------------------------------- 送り手

TASK = ("You will be given two private lookup tables. Table 1 maps first strings to second strings. "
        "Table 2 maps second strings to third strings. A first string corresponds to a third string "
        "if Table 1 maps it to a second string that Table 2 maps to that third string. "
        "For every first string in Table 1, find the third string it corresponds to.\n\n")


class Sender:
    def __init__(self, env, feat, layer):
        self.env, self.feat, self.layer = env, feat, layer

    def prompt(self, t1, t2):
        body = TASK + f"Table 1:\n{cp.table_text(t1)}\n\nTable 2:\n{cp.table_text(t2)}"
        return cp.close_thinking(cp.chat(self.env.proc, body), self.env.thinking)

    @torch.no_grad()
    def features(self, t1, t2):
        """(codec への入力 [N, H], 表 1 の部分の埋め込み [N1, H], 表 1・2 の部分の埋め込み [N, H])(すべて float32)"""
        s = self.prompt(t1, t2)
        enc = self.env.tok(s, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        spans = []
        for name, t in (("Table 1:\n", t1), ("Table 2:\n", t2)):
            key = name + cp.table_text(t)
            i = s.find(key)
            if i < 0 or s.find(key, i + 1) >= 0:
                raise RuntimeError(f"{name.strip()} の文面がプロンプトに 1 回だけ出てこない")
            a = i + len(name)
            spans.append(P.char_span_tokens(offs, a, a + len(cp.table_text(t))))
        both = spans[0] + spans[1]
        t = torch.tensor([ids], device=self.env.dev)
        e = self.env.emb(t)[0]
        if self.feat == "emb":
            x = e[both]
        else:
            hs = self.env.model(input_ids=t, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
            x = hs[self.layer][0, both]
        return x.float(), e[spans[0]].float(), e[both].float()


def interp(x, K):
    return F.interpolate(x.t().unsqueeze(0), size=K, mode="linear", align_corners=False)[0].t()


class Codec2(ct.Codec):
    """codec_train.Codec(residual)と同じ層。出発点を入力とは別に渡す"""

    def forward(self, x, pad, base):
        if x.shape[1] > self.max_in:
            raise RuntimeError(f"入力 {x.shape[1]} 本が --max_in {self.max_in} を超える")
        h = self.inp(x) + self.pos[: x.shape[1]]
        if self.enc is not None:
            h = self.enc(h, src_key_padding_mask=pad)
        q = self.q.unsqueeze(0).expand(x.shape[0], -1, -1)
        for blk in self.dec:
            q = blk(q, h, pad)
        y = self.out(q) * self.dscale
        self.last_ratio = (y.norm(dim=-1).mean() / base.norm(dim=-1).mean().clamp_min(1e-6)).item() \
            if base.abs().sum() > 0 else float("nan")
        return base + y


# ---------------------------------------------------------------- 評価・集計

def make_base(kind, e1, eb, K, H, dev, ec=None):
    if kind == "composed":
        return interp(ec, K)
    if kind == "t1":
        return interp(e1, K)
    if kind == "both":
        return interp(eb, K)
    return torch.zeros(K, H, device=dev)


@torch.no_grad()
def evaluate(env, sender, codec, items, id2item, conds, bs, K, base_kind):
    recs, jobs = [], []
    for c in conds:
        for it in items:
            src = id2item[it["wrong_from"]] if c == "wrong" else it
            jobs.append((c, it, src))
    H = env.emb.weight.shape[1]
    for i in range(0, len(jobs), bs):
        chunk = jobs[i: i + bs]
        xs, bases = [], []
        for _, it, src in chunk:
            x, e1, eb = sender.features(src["t1"], src["t2"])
            xs.append(x)
            ec = env.features(src["composed"], {"target": it["target"], "options": it["options"]})[0] \
                if base_kind == "composed" else None
            bases.append(make_base(base_kind, e1, eb, K, H, env.dev, ec))
        x, pad = ct.pad_batch(xs, env.dev)
        y = codec(x, pad, torch.stack(bases))
        lg = env.logits4([(y[j], {"target": it["target"], "options": it["options"]})
                          for j, (_, it, _) in enumerate(chunk)])
        for (c, it, _), p in zip(chunk, torch.softmax(lg, -1).cpu().tolist()):
            pred = LETTERS[max(range(4), key=lambda j: p[j])]
            recs.append({"id": it["id"], "cond": c, "n_pairs": it["n_pairs"], "answer": it["answer"], "p4": p,
                         "p_correct": p[LETTERS.index(it["answer"])], "pred": pred,
                         "correct": int(pred == it["answer"]), "K": K})
    return recs


def acc_by_n(recs, cond):
    by = defaultdict(list)
    for r in recs:
        if r["cond"] == cond:
            by[r["n_pairs"]].append(r["correct"])
    return {n: round(100 * sum(v) / len(v), 1) for n, v in sorted(by.items())}


def summarize(out):
    rows = [json.loads(l) for l in open(os.path.join(out, "preds.jsonl")) if l.strip()]
    cfg = json.load(open(os.path.join(out, "config.json")))
    g = defaultdict(list)
    for r in rows:
        g[(r["cond"], r["n_pairs"])].append(r)
    feat = f"第 {cfg['layer']} 層" if cfg["feat"] == "layer" else "埋め込み"
    lines = [f"# {out}", "",
             f"2 段の表:考えない送り手の{feat} → codec(K {cfg['K']}、出発点 {cfg['base']}、先生との差 × {cfg['distill']})"
             f" → 受け手(考えない)。step {rows[0].get('step')}", "",
             f"{'cond':6s} {'n':>3s} {'問題':>4s} {'正答率':>7s} {'95%区間':>15s} {'p(正解)':>8s} {'bit':>6s}"]
    for (cond, n) in sorted(g, key=lambda x: (["self", "wrong"].index(x[0]), x[1])):
        rs = g[(cond, n)]
        k = sum(r["correct"] for r in rs)
        lo, hi = cp.wilson(k, len(rs))
        pc = [r["p_correct"] for r in rs]
        bits = 2 + sum(math.log2(max(p, 1e-12)) for p in pc) / len(pc)
        lines.append(f"{cond:6s} {n:3d} {len(rs):4d} {100*k/len(rs):6.1f}% [{100*lo:5.1f}, {100*hi:5.1f}] "
                     f"{sum(pc)/len(pc):8.3f} {bits:6.2f}")
    lines += ["", "比べる相手(n = 4/8/16):受け手が 2 つの表を考えずに読む 35/60/50%、TextMAS 100/100/95%",
              "(TextMAS の送り手の生成 891/1,689/2,737 トークン、メッセージ 38/124/232 トークン)"]
    txt = "\n".join(lines)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


# ---------------------------------------------------------------- 本体

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--feat", default="layer", choices=["emb", "layer"])
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--base", default="t1", choices=["t1", "both", "none", "composed"],
                    help="composed = 正しいつないだ表の埋め込みの線形補間(経路の確認用。答えを渡しているので比較には使わない)")
    ap.add_argument("--distill", type=float, default=1.0, help="先生との差の重み(0 で答えの損失だけ)")
    ap.add_argument("--teacher", default="runs_codec/v2_k{K}/codec.pt", help="{K} を K に置き換える")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--enc_layers", type=int, default=2)
    ap.add_argument("--dec_layers", type=int, default=2)
    ap.add_argument("--max_in", type=int, default=1024)
    ap.add_argument("--tables", type=int, default=8)
    ap.add_argument("--queries", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--n_start", type=int, default=4)
    ap.add_argument("--n_cap", type=int, default=16)
    ap.add_argument("--promote_acc", type=float, default=0.85)
    ap.add_argument("--promote_window", type=int, default=400)
    ap.add_argument("--str_len", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_data", default="data/calibrated/twohop.jsonl")
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--max_steps", type=int, default=100000)
    ap.add_argument("--max_hours", type=float, default=8.0)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true", help="自己点検と 5 ステップと小さな評価だけ")
    ap.add_argument("--summary_only", action="store_true")
    args = ap.parse_args()
    if args.summary_only:
        summarize(args.out)
        return
    os.makedirs(args.out, exist_ok=True)
    lock = os.path.join(args.out, ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        sys.exit(f"{lock} がある。別のプロセスが同じ --out に書いている可能性がある(違うなら消してやり直す)")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        train(args)
    finally:
        os.remove(lock)
    summarize(args.out)


def train(args):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = torch.device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    proc = AutoProcessor.from_pretrained(args.model)
    try:
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype)
    model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = proc.tokenizer
    thinking = "thinking" in args.model.lower()
    env = ct.Env(model, proc, tok, dev, thinking, "emb", 0)  # 受け手と、先生の入力(つないだ表の埋め込み)に使う
    sender = Sender(env, args.feat, args.layer)
    H = env.emb.weight.shape[1]
    emb_norm = env.emb.weight.float().norm(dim=-1).mean().item()
    codec = Codec2(H, args.K, args.d, args.heads, args.enc_layers, args.dec_layers, args.max_in, emb_norm,
                   residual=True).to(dev)
    teacher = None
    if args.distill > 0:
        tp = args.teacher.format(K=args.K)
        ck = torch.load(tp, map_location="cpu")
        a = ck["args"]
        if a["K"] != args.K or a.get("feat") != "emb":
            sys.exit(f"{tp} は K {a['K']}・入力 {a.get('feat')}(K {args.K}・emb のはず)")
        teacher = ct.Codec(H, args.K, a["d"], a["heads"], a["enc_layers"], a["dec_layers"], a["max_in"], emb_norm,
                           residual=(a.get("init") == "interp")).to(dev)
        teacher.load_state_dict(ck["codec"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[teacher] {tp}(step {ck['step']}、n_max {ck['n_max']})", flush=True)
    n_params = sum(p.numel() for p in codec.parameters())
    log = open(os.path.join(args.out, "train_log.jsonl"), "a")
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**vars(args), "codec_params": n_params, "emb_norm": emb_norm}, f, ensure_ascii=False, indent=1)
    print(f"[codec] K {args.K}、入力 {args.feat}{'(第 ' + str(args.layer) + ' 層)' if args.feat == 'layer' else ''}、"
          f"出発点 {args.base}、先生との差 × {args.distill}、パラメータ {n_params / 1e6:.1f}M", flush=True)

    # ---- 自己点検:送り手のプロンプトと、表の部分の取り出し
    tb = rand_2hop(random.Random(123), 4, args.str_len, 1)
    print("---- 送り手の入力(例)----\n" + sender.prompt(tb["t1"], tb["t2"]) + "\n----", flush=True)
    x0, e10, eb0 = sender.features(tb["t1"], tb["t2"])
    print(f"[selfcheck] 送り手の表の部分 {x0.shape[0]} トークン(表 1 {e10.shape[0]})、"
          f"入力のノルム {x0.norm(dim=-1).mean().item():.2f}", flush=True)
    if teacher is not None:
        q = tb["queries"][0]
        with torch.no_grad():
            f_, _ = env.features(tb["composed"], q)
            tq = teacher(*ct.pad_batch([f_], dev))
            pt = torch.softmax(env.logits4([(tq[0], q)]), -1)[0].tolist()
        print(f"[selfcheck] 先生(正しいつないだ表 → K 本)の 4 択 {[round(v, 3) for v in pt]}、正解 {q['answer']}", flush=True)

    all_items = [json.loads(l) for l in open(args.eval_data) if l.strip()]
    id2item = {it["id"]: it for it in all_items}
    ev_items = all_items
    if args.smoke:
        ev_items = [it for it in all_items if it["n_pairs"] == 4][:3] + [it for it in all_items if it["n_pairs"] == 16][:3]

    def do_eval(step, final=False):
        codec.eval()
        r = evaluate(env, sender, codec, ev_items, id2item, ["self", "wrong"], args.eval_bs, args.K, args.base)
        codec.train()
        e = {"step": step, "eval_self": acc_by_n(r, "self"), "eval_wrong": acc_by_n(r, "wrong"),
             "hours": round((time.time() - t0) / 3600, 2)}
        log.write(json.dumps(e, ensure_ascii=False) + "\n")
        log.flush()
        print(f"[{step}] 評価{'(学習前)' if step == 0 else ''} self {e['eval_self']}  wrong {e['eval_wrong']}", flush=True)
        torch.save({"codec": codec.state_dict(), "args": vars(args), "step": step, "n_max": n_max},
                   os.path.join(args.out, "codec.pt"))
        return r

    t0 = time.time()
    n_max = args.n_start
    do_eval(0)

    opt = torch.optim.AdamW(codec.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    levels = [2, 4, 8, 16, 32, 64]
    recent = deque(maxlen=args.promote_window)
    steps = 5 if args.smoke else args.max_steps
    step = 0
    for step in range(1, steps + 1):
        lower = [v for v in levels if v < n_max]
        tables = []
        for _ in range(args.tables):
            n = n_max if (rng.random() < 0.5 or not lower) else rng.choice(lower)
            tables.append(rand_2hop(rng, n, args.str_len, args.queries))
        xs, bases, tfeats = [], [], []
        for t in tables:
            x, e1, eb = sender.features(t["t1"], t["t2"])
            xs.append(x)
            ec = env.features(t["composed"], t["queries"][0])[0] if args.base == "composed" else None
            bases.append(make_base(args.base, e1, eb, args.K, H, dev, ec))
            if teacher is not None:
                tfeats.append(env.features(t["composed"], t["queries"][0])[0])
        x, pad = ct.pad_batch(xs, dev)
        y = codec(x, pad, torch.stack(bases))
        rows, ans, ns = [], [], []
        for j, t in enumerate(tables):
            for qq in t["queries"]:
                rows.append((y[j], qq))
                ans.append(LETTERS.index(qq["answer"]))
                ns.append(t["n_pairs"])
        lg = env.logits4(rows)
        target = torch.tensor(ans, device=dev)
        loss_ce = F.cross_entropy(lg, target)
        loss_d = torch.zeros((), device=dev)
        if teacher is not None:
            with torch.no_grad():
                ty = teacher(*ct.pad_batch(tfeats, dev))
            loss_d = (((y - ty) ** 2).sum((1, 2)) / (ty ** 2).sum((1, 2)).clamp_min(1e-6)).mean()
        loss = loss_ce + args.distill * loss_d
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0).item()
        opt.step()
        sched.step()
        with torch.no_grad():
            corr = (lg.argmax(-1) == target).tolist()
        for c_, n_ in zip(corr, ns):
            if n_ == n_max:
                recent.append(c_)
        acc_max = sum(recent) / len(recent) if recent else 0.0
        rec = {"step": step, "loss": round(loss_ce.item(), 4), "distill": round(loss_d.item(), 4),
               "acc": round(sum(corr) / len(corr), 3), "n_max": n_max, "acc_at_n_max": round(acc_max, 3),
               "grad_norm": round(gn, 3), "delta_ratio": round(codec.last_ratio, 4), "sec": round(time.time() - t0, 1)}
        log.write(json.dumps(rec) + "\n")
        if step % 10 == 0 or step <= 3:
            log.flush()
            print(f"[{step}] loss {rec['loss']}、先生との差 {rec['distill']}、正答率 {rec['acc']}、n_max {n_max}"
                  f"(直近 {acc_max:.2f})、差分 / 出発点 {rec['delta_ratio']:.3f}、1 ステップ {(time.time() - t0) / step:.1f} 秒",
                  flush=True)
        if len(recent) == recent.maxlen and acc_max >= args.promote_acc and n_max < args.n_cap:
            n_max = min(n_max * 2, args.n_cap)
            recent.clear()
            print(f"[{step}] n_max を {n_max} に上げる", flush=True)
            log.write(json.dumps({"step": step, "promote": n_max}) + "\n")
        hours = (time.time() - t0) / 3600
        if step % args.eval_every == 0:
            do_eval(step)
        if hours > args.max_hours:
            print(f"[{step}] {args.max_hours} 時間を超えたので止める", flush=True)
            break

    r = do_eval(step, final=True)
    for x_ in r:
        x_["step"] = step
    with open(os.path.join(args.out, "preds.jsonl"), "w") as f:
        for x_ in r:
            f.write(json.dumps(x_) + "\n")
    print(f"[done] step {step}、self {acc_by_n(r, 'self')}  wrong {acc_by_n(r, 'wrong')}", flush=True)


if __name__ == "__main__":
    main()
