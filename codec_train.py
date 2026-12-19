#!/usr/bin/env python
"""Calibrated regime で、表を K 本のベクトルに詰める codec を学習する(最初の版)

送り手:表(n 組)を text 条件のプロンプトで読んだときの、表の部分の各トークンの表現(--feat emb = 入力埋め込み、
        --feat layer = 第 --layer 層の状態)。calibrated_paths.py の送り手と同じ。問題文は見ない(causal)。
codec :入力 N 本 → (入力どうしの自己注意 --enc_layers 層)→ 学習するクエリ K 本が入力を読む(--dec_layers 層)→
        線形で埋め込みの空間へ → 大きさを入力埋め込みの平均ノルムに揃える(× 学習する倍率)。
受け手:calibrated_pilot.py の text 条件と同じ文面で、表の位置に K 本を置く(テキストの位置 = 連番の位置。画像の入口に
        連番の位置で入れるのと同じことを 12/9 に確認済み)。思考を空で閉じ「Answer:」の直後の A〜D の確率で答える。
        受け手(Qwen)は凍結、学習するのは codec だけ。
損失 :A〜D の 4 つの中で正規化した交差エントロピー(潜在の位置には目標を置かない)。1 つの表に --queries 問。
データ:毎ステップ新しいランダムな表(7 文字、seed は --seed)。n はカリキュラム:--n_start から始め、いまの最大の n
        での正答率(直近 --promote_window 問)が --promote_acc を超えたら 2 倍(--n_cap まで)。半分は最大の n、残りは
        それより小さい n(1, 2, 4, …)から一様に。
評価 :--eval_data(既定 data/calibrated/main.jsonl、n = 1〜64 各 20 問)の self と wrong を --eval_every ごとに。
        最後の評価は --out/preds.jsonl(calibrated_paths.py --summary_only で集計できる形)。
学習なしの比較:同じ K に線形補間で詰めると、K = 64 で n = 8(1.2 倍)まで、n = 16(2.5 倍)で偶然の水準(12/10)。

最初に自己点検:codec を使わず表のトークンの埋め込みをそのまま置いたときの 4 択の確率が、calibrated_pilot.py の
text 条件と一致するか(プロンプトの組み立ての確認)。--smoke で数ステップだけ回して止まる。

使い方(リポジトリ直下で):
  CUDA_VISIBLE_DEVICES=1 python codec_train.py --out runs_codec/k64_emb --K 64 --feat emb --smoke
  CUDA_VISIBLE_DEVICES=1 python codec_train.py --out runs_codec/k64_emb --K 64 --feat emb --max_hours 8
  python calibrated_paths.py --out runs_codec/k64_emb --summary_only
"""
import argparse
import json
import math
import os
import random
import string
import sys
import time
from collections import Counter, deque

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrated_pilot as cp  # noqa: E402
import calibrated_paths as P  # noqa: E402  (INTRO・table_span・summarize)

LETTERS = cp.LETTERS
MARK = "ZQLATENTSLOTQZ"


# ---------------------------------------------------------------- データ

def rand_table(rng, n, k, n_queries):
    used = set()

    def fresh():
        while True:
            s = "".join(rng.choice(string.ascii_lowercase) for _ in range(k))
            if s not in used:
                used.add(s)
                return s

    keys = [fresh() for _ in range(n)]
    vals = [fresh() for _ in range(n)]
    qs = []
    for _ in range(n_queries):
        qi = rng.randrange(n)
        others = [keys[i] for i in range(n) if i != qi]
        distract = rng.sample(others, 3) if len(others) >= 3 else others + [fresh() for _ in range(3 - len(others))]
        rng.shuffle(distract)
        pos = rng.randrange(4)
        options = distract[:pos] + [keys[qi]] + distract[pos:]
        qs.append({"target": vals[qi], "options": options, "answer": LETTERS[pos]})
    return {"n_pairs": n, "table": [[a, b] for a, b in zip(keys, vals)], "queries": qs}


# ---------------------------------------------------------------- codec

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2, self.n3, self.nk = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.cross = nn.MultiheadAttention(d, heads, batch_first=True)
        self.self_ = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, q, h, pad):  # pad: True = 詰め物(読まない)
        k = self.nk(h)
        q = q + self.cross(self.n1(q), k, k, key_padding_mask=pad, need_weights=False)[0]
        x = self.n2(q)
        q = q + self.self_(x, x, x, need_weights=False)[0]
        return q + self.mlp(self.n3(q))


class Codec(nn.Module):
    def __init__(self, H, K, d=512, heads=8, enc_layers=2, dec_layers=2, max_in=1024, emb_norm=1.0, residual=False):
        super().__init__()
        self.residual, self.K = residual, K
        self.dscale = emb_norm / math.sqrt(H)  # 埋め込みの 1 成分の大きさの目安(平均ノルム / √H)
        self.last_ratio = 0.0
        self.inp = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, d))
        self.pos = nn.Parameter(torch.randn(max_in, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, enc_layers) if enc_layers > 0 else None
        self.q = nn.Parameter(torch.randn(K, d) * 0.02)
        self.dec = nn.ModuleList([Block(d, heads) for _ in range(dec_layers)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, H))
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.emb_norm = emb_norm
        self.max_in = max_in
        if residual:  # 差分は 0 から始める(最初の出力 = 学習なしの線形補間)
            nn.init.zeros_(self.out[1].weight)
            nn.init.zeros_(self.out[1].bias)

    def forward(self, x, pad):  # x [B, N, H](float32)、pad [B, N] True = 詰め物
        if x.shape[1] > self.max_in:
            raise RuntimeError(f"入力 {x.shape[1]} 本が --max_in {self.max_in} を超える")
        h = self.inp(x) + self.pos[: x.shape[1]]
        if self.enc is not None:
            h = self.enc(h, src_key_padding_mask=pad)
        q = self.q.unsqueeze(0).expand(x.shape[0], -1, -1)
        for blk in self.dec:
            q = blk(q, h, pad)
        y = self.out(q)
        if self.residual:  # VW の _resample_tokens と同じ線形補間で、各表の本当の長さから K 本へ
            lens = (~pad).sum(1).tolist()
            base = torch.stack([F.interpolate(x[i, :n].t().unsqueeze(0), size=self.K, mode="linear",
                                              align_corners=False)[0].t() for i, n in enumerate(lens)])
            y = y * self.dscale  # 差分を埋め込みの目盛りで出す(12/11 昼:そのままだと数十 step で補間を塗りつぶした)
            self.last_ratio = (y.norm(dim=-1).mean() / base.norm(dim=-1).mean().clamp_min(1e-6)).item()
            return base + y
        return y / y.norm(dim=-1, keepdim=True).clamp_min(1e-6) * (self.emb_norm * self.gain)


# ---------------------------------------------------------------- 受け手・送り手

class Env:
    """凍結した Qwen を送り手と受け手の両方に使う"""

    def __init__(self, model, proc, tok, device, thinking, feat, layer):
        self.model, self.proc, self.tok, self.dev = model, proc, tok, device
        self.thinking, self.feat, self.layer = thinking, feat, layer
        self.emb = model.get_input_embeddings()
        self.core = model.model  # 最終の norm の後の状態を返す本体
        self.lm_head = model.lm_head
        cands = [tok(" " + L, add_special_tokens=False)["input_ids"] for L in LETTERS]
        if not all(len(c) == 1 for c in cands):
            raise RuntimeError(f"選択肢の文字が 1 トークンでない:{cands}")
        self.cand = torch.tensor([c[0] for c in cands], device=device)
        self.pre_ids = None

    def sender_prompt(self, table, q):
        it = {"table": table, "target": q["target"], "options": q["options"]}
        return cp.close_thinking(cp.chat(self.proc, cp.user_prompt(it, "text", {})), self.thinking)

    @torch.no_grad()
    def features(self, table, q):
        """表の部分のトークンの表現 [N, H](float32)と、そのトークン id"""
        s = self.sender_prompt(table, q)
        ids, span = P.table_span(self.tok, s, table)
        t = torch.tensor([ids], device=self.dev)
        if self.feat == "emb":
            x = self.emb(t)[0, span]
        else:
            hs = self.model(input_ids=t, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
            x = hs[self.layer][0, span]
        return x.float(), [ids[i] for i in span]

    def receiver_parts(self, q):
        it = {"target": q["target"], "options": q["options"]}
        s = cp.close_thinking(cp.chat(self.proc, P.INTRO + MARK + "\n\n" + cp.question_text(it)), self.thinking)
        if s.count(MARK) != 1:
            raise RuntimeError("目印がプロンプトに 1 回だけ出てこない")
        pre, post = s.split(MARK)
        pre_ids = self.tok(pre, add_special_tokens=False)["input_ids"]
        if self.pre_ids is None:
            self.pre_ids = pre_ids
        elif pre_ids != self.pre_ids:
            raise RuntimeError("目印より前の部分が問題によって変わった")
        return pre_ids, self.tok(post, add_special_tokens=False)["input_ids"]

    def logits4(self, rows):
        """rows: [(slots [S, H] の tensor, 問題)] → 4 択の対数確率の元 [B, 4](float32)。勾配は slots に流れる"""
        seqs = []
        for slots, q in rows:
            pre, post = self.receiver_parts(q)
            e_pre = self.emb(torch.tensor(pre, device=self.dev))
            e_post = self.emb(torch.tensor(post, device=self.dev))
            seqs.append(torch.cat([e_pre, slots.to(e_pre.dtype), e_post], 0))
        L = max(s.shape[0] for s in seqs)
        H = seqs[0].shape[1]
        B = len(seqs)
        E = seqs[0].new_zeros(B, L, H)
        M = torch.zeros(B, L, dtype=torch.long, device=self.dev)
        lens = []
        for i, s in enumerate(seqs):  # 右詰め(causal なので後ろの詰め物は前の位置に影響しない)
            E[i, : s.shape[0]] = s
            M[i, : s.shape[0]] = 1
            lens.append(s.shape[0])
        pid = torch.arange(L, device=self.dev).view(1, 1, L).expand(3, B, L)
        out = self.core(inputs_embeds=E, attention_mask=M, position_ids=pid, use_cache=False, return_dict=True)
        last = out.last_hidden_state[torch.arange(B, device=self.dev), torch.tensor(lens, device=self.dev) - 1]
        return self.lm_head(last)[:, self.cand].float()


# ---------------------------------------------------------------- 評価

@torch.no_grad()
def evaluate(env, codec, items, id2item, conds, bs, K):
    recs = []
    jobs = []
    for c in conds:
        for it in items:
            src = id2item[it["wrong_from"]] if c == "wrong" else it
            q = {"target": it["target"], "options": it["options"], "answer": it["answer"]}
            jobs.append((c, it, src, q))
    for i in range(0, len(jobs), bs):
        chunk = jobs[i: i + bs]
        feats = [env.features(src["table"], {"target": it["target"], "options": it["options"]})[0]
                 for _, it, src, _ in chunk]
        x, pad = pad_batch(feats, env.dev)
        y = codec(x, pad)
        lg = env.logits4([(y[j], q) for j, (_, _, _, q) in enumerate(chunk)])
        p4 = torch.softmax(lg, -1).cpu().tolist()
        for (c, it, src, q), p, f in zip(chunk, p4, feats):
            pred = LETTERS[max(range(4), key=lambda j: p[j])]
            recs.append({"id": it["id"], "cond": c, "n_pairs": it["n_pairs"], "answer": it["answer"],
                         "p4": p, "p_correct": p[LETTERS.index(it["answer"])], "pred": pred,
                         "correct": int(pred == it["answer"]), "n_table_tokens": int(f.shape[0]), "K": K})
    return recs


def acc_by_n(recs, cond="self"):
    by = {}
    for r in recs:
        if r["cond"] == cond:
            by.setdefault(r["n_pairs"], []).append(r["correct"])
    return {n: round(100 * sum(v) / len(v), 1) for n, v in sorted(by.items())}


def pad_batch(feats, dev):
    N = max(f.shape[0] for f in feats)
    H = feats[0].shape[1]
    x = torch.zeros(len(feats), N, H, device=dev)
    pad = torch.ones(len(feats), N, dtype=torch.bool, device=dev)
    for i, f in enumerate(feats):
        x[i, : f.shape[0]] = f
        pad[i, : f.shape[0]] = False
    return x, pad


# ---------------------------------------------------------------- 本体

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--feat", default="emb", choices=["emb", "layer"])
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--enc_layers", type=int, default=2)
    ap.add_argument("--dec_layers", type=int, default=2)
    ap.add_argument("--max_in", type=int, default=1024)
    ap.add_argument("--init", default="random", choices=["random", "interp"],
                    help="interp:出力 = 学習なしの線形補間 + 学習する差分(0 から)。random:12/11 夜の版")
    ap.add_argument("--tables", type=int, default=8, help="1 ステップの表の数")
    ap.add_argument("--queries", type=int, default=4, help="1 つの表あたりの問題の数")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--n_start", type=int, default=4)
    ap.add_argument("--n_cap", type=int, default=64)
    ap.add_argument("--promote_acc", type=float, default=0.9)
    ap.add_argument("--promote_window", type=int, default=400)
    ap.add_argument("--str_len", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_data", default="data/calibrated/main.jsonl")
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_n", default="4,8,16,32,64", help="途中の評価に使う n(最後は全部)")
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--max_steps", type=int, default=100000)
    ap.add_argument("--max_hours", type=float, default=8.0)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true", help="自己点検と 5 ステップと小さな評価だけ")
    args = ap.parse_args()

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
    env = Env(model, proc, tok, dev, thinking, args.feat, args.layer)
    H = env.emb.weight.shape[1]
    emb_norm = env.emb.weight.float().norm(dim=-1).mean().item()
    codec = Codec(H, args.K, args.d, args.heads, args.enc_layers, args.dec_layers, args.max_in, emb_norm,
                  residual=(args.init == "interp")).to(dev)
    n_params = sum(p.numel() for p in codec.parameters())
    log = open(os.path.join(args.out, "train_log.jsonl"), "a")
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**vars(args), "codec_params": n_params, "emb_norm": emb_norm}, f, ensure_ascii=False, indent=1)
    print(f"[codec] K {args.K}、入力 {args.feat}{'(第 ' + str(args.layer) + ' 層)' if args.feat == 'layer' else ''}、"
          f"パラメータ {n_params / 1e6:.1f}M、埋め込みの平均ノルム {emb_norm:.3f}", flush=True)

    # ---- 自己点検:codec なしで表の埋め込みをそのまま置く = text 条件
    tb = rand_table(random.Random(123), 4, args.str_len, 1)
    q = tb["queries"][0]
    s = env.sender_prompt(tb["table"], q)
    p_text = cp.letter_logprobs(model, tok, s, args.device)
    _, ids = env.features(tb["table"], q)
    with torch.no_grad():
        slots = env.emb(torch.tensor(ids, device=dev))
        p_slot = torch.softmax(env.logits4([(slots, q)]), -1)[0].tolist()
    d = max(abs(a - b) for a, b in zip(p_text, p_slot))
    print(f"[selfcheck] text {[round(v, 4) for v in p_text]}、表の埋め込みを目印の位置に {[round(v, 4) for v in p_slot]}"
          f"(差 {d:.2e}、正解 {q['answer']})", flush=True)
    if d > 0.05:
        raise RuntimeError("受け手のプロンプトの組み立てが text 条件と一致しない")

    # ---- 評価のデータ
    all_items = [json.loads(l) for l in open(args.eval_data) if l.strip()]
    id2item = {it["id"]: it for it in all_items}
    eval_n = {int(v) for v in args.eval_n.split(",")}
    mid_items = [it for it in all_items if it["n_pairs"] in eval_n]
    if args.smoke:
        mid_items = [it for it in mid_items if it["n_pairs"] in (4, 64)][:4] + \
                    [it for it in mid_items if it["n_pairs"] == 64][:2]

    codec.eval()
    r0 = evaluate(env, codec, mid_items, id2item, ["self", "wrong"], args.eval_bs, args.K)
    codec.train()
    e0 = {"step": 0, "eval_self": acc_by_n(r0, "self"), "eval_wrong": acc_by_n(r0, "wrong"), "hours": 0.0}
    log.write(json.dumps(e0, ensure_ascii=False) + "\n")
    log.flush()
    print(f"[0] 評価(学習前) self {e0['eval_self']}  wrong {e0['eval_wrong']}", flush=True)

    opt = torch.optim.AdamW(codec.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    levels = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    n_max = args.n_start
    recent = deque(maxlen=args.promote_window)
    t0 = time.time()
    steps = 5 if args.smoke else args.max_steps
    step = 0
    for step in range(1, steps + 1):
        lower = [v for v in levels if v < n_max]
        tables = []
        for _ in range(args.tables):
            n = n_max if (rng.random() < 0.5 or not lower) else rng.choice(lower)
            tables.append(rand_table(rng, n, args.str_len, args.queries))
        feats = [env.features(t["table"], t["queries"][0])[0] for t in tables]
        x, pad = pad_batch(feats, dev)
        y = codec(x, pad)
        rows, ans, ns = [], [], []
        for j, t in enumerate(tables):
            for qq in t["queries"]:
                rows.append((y[j], qq))
                ans.append(LETTERS.index(qq["answer"]))
                ns.append(t["n_pairs"])
        lg = env.logits4(rows)
        target = torch.tensor(ans, device=dev)
        loss = F.cross_entropy(lg, target)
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
        rec = {"step": step, "loss": round(loss.item(), 4), "acc": round(sum(corr) / len(corr), 3), "n_max": n_max,
               "acc_at_n_max": round(acc_max, 3), "grad_norm": round(gn, 3), "gain": round(codec.gain.item(), 3), "delta_ratio": round(codec.last_ratio, 4),
               "sec": round(time.time() - t0, 1)}
        log.write(json.dumps(rec) + "\n")
        if step % 10 == 0 or step <= 3:
            log.flush()
            print(f"[{step}] loss {rec['loss']}、正答率 {rec['acc']}、n_max {n_max}(直近 {acc_max:.2f})、"
                  f"差分 / 補間 {rec['delta_ratio']:.3f}、1 ステップ {(time.time() - t0) / step:.1f} 秒", flush=True)
        if len(recent) == recent.maxlen and acc_max >= args.promote_acc and n_max < args.n_cap:
            n_max = min(n_max * 2, args.n_cap)
            recent.clear()
            print(f"[{step}] n_max を {n_max} に上げる", flush=True)
            log.write(json.dumps({"step": step, "promote": n_max}) + "\n")
        hours = (time.time() - t0) / 3600
        if step % args.eval_every == 0 or args.smoke and step == steps:
            codec.eval()
            r = evaluate(env, codec, mid_items, id2item, ["self", "wrong"], args.eval_bs, args.K)
            codec.train()
            e = {"step": step, "eval_self": acc_by_n(r, "self"), "eval_wrong": acc_by_n(r, "wrong"), "hours": round(hours, 2)}
            log.write(json.dumps(e, ensure_ascii=False) + "\n")
            log.flush()
            print(f"[{step}] 評価 self {e['eval_self']}  wrong {e['eval_wrong']}", flush=True)
            torch.save({"codec": codec.state_dict(), "args": vars(args), "step": step, "n_max": n_max},
                       os.path.join(args.out, "codec.pt"))
        if hours > args.max_hours:
            print(f"[{step}] {args.max_hours} 時間を超えたので止める", flush=True)
            break

    # ---- 最後の評価(全 n、self・wrong)
    codec.eval()
    final = all_items if not args.smoke else mid_items
    r = evaluate(env, codec, final, id2item, ["self", "wrong"], args.eval_bs, args.K)
    for x_ in r:
        x_.update({"model": args.model, "mode": "logprob", "path": f"codec_K{args.K}_{args.feat}", "layer":
                   args.layer if args.feat == "layer" else 0, "think_done": None, "image_size": None,
                   "image_slots": args.K, "image_fit": "codec", "image_layout": None, "image_pos": "seq",
                   "step": step})
    with open(os.path.join(args.out, "preds.jsonl"), "w") as f:
        for x_ in r:
            f.write(json.dumps(x_) + "\n")
    torch.save({"codec": codec.state_dict(), "args": vars(args), "step": step, "n_max": n_max},
               os.path.join(args.out, "codec.pt"))
    print(f"[done] step {step}、self {acc_by_n(r, 'self')}  wrong {acc_by_n(r, 'wrong')}", flush=True)
    P.summarize(args.out)


if __name__ == "__main__":
    main()
