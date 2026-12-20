#!/usr/bin/env python
"""分割の設定で、GSM8K の前提を K 本のベクトルに詰める codec を学習する(12/19 作成)

送り手:前提を書き写すプロンプトの中の、前提のトークンの入力埋め込み(split_common.premise_span)。
        書き写しの soft・hard の rollout は前提のテキストとほぼ同じ(12/13・12/19)なので、学習は埋め込みで行い、
        rollout への移り方は評価(repro/split_eval.py)で確かめる。
codec :codec_train.Codec(第 2 版と同じ作り。--init interp:出力 = 線形補間 + 学習する補正 × emb_norm/√H)。
受け手:split_common の受け手のプロンプト(目印を K 本に置き換え、位置は連番)。凍結。
損失(--loss):
  recon   受け手が K 本だけから前提を書き戻す交差エントロピー(LatComm の Stage 1 と同じ考え方。課題によらない)
  answer  受け手が質問と K 本から、GSM8K の解答(計算の注釈を除いたもの、思考は空で閉じる)を書く交差エントロピー
  both    recon + --answer_weight × answer
  distill 元の VW の codec の損失(自己蒸留):「Message: {前提} Acknowledge.」をテキストで読んだ受け手(先生)と、
          前提を K 本で読んだ受け手(生徒)の、最後の位置の最終層の状態の MSE × --mse_weight(既定 1.0)と、次のトークンの
          分布の KL(先生 ‖ 生徒)× --kl_weight(既定 0.25)。重みは train_vision_latent_mas_codec_new.py の既定と同じ。
          注入の大きさを白い画像に揃える項(stats)は、白い画像に足さないので使わない。損失の違いだけを切り分けるための版
評価(--eval_every ごと、学習しない test の前提 --eval_n 本、idx >= --eval_idx_min):
  K 本(codec)/ 線形補間で K 本 / 詰めない埋め込み(上限)/ 何も渡さない(下限)の、書き戻しの交差エントロピーと
  トークンの正解率(teacher forcing)。書き戻しはどの損失でも測る(損失どうしを同じ物差しで比べるため)。
  answer を使うときは解答の、distill を使うときは自己蒸留の損失も。
  学習の目的(recon → 書き戻しの ce、answer → 解答の ce、both → 書き戻し + 重み × 解答、distill → 自己蒸留の損失)が
  一番よかった時点の codec を codec_best.pt に残す(12/20 追加。8 時間の学習で途中から過学習したため)。codec.pt は最後。
最後に:一番よかった codec で、train の --mean_n 本の出力の平均(全問に同じものを渡す対照 = LatComm の Constant packet)を
  mean_packet.pt に保存する。

最初に自己点検:(1) 受け手のプロンプトを目印の位置で分けて組み立てたものと、テキストを 1 回で tokenize したものの
  損失が一致するか、(2) 詰めない埋め込みでの書き戻しの正解率が高いか(プロンプトが機能しているか)。--smoke で数 step。

使い方(リポジトリ直下で。codec_train.py・split_common.py と同じ場所。データは gsm8k_split.py で作る):
  python gsm8k_split.py --out data/gsm8k_split
  CUDA_VISIBLE_DEVICES=0 python split_codec_train.py --out runs_split/k16_recon --K 16 --smoke
  CUDA_VISIBLE_DEVICES=0 python split_codec_train.py --out runs_split/k16_recon --K 16 --max_hours 8
  評価には codec_best.pt を使う(repro/split_eval.py --codec runs_split/k16_recon/codec_best.pt)
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codec_train as ct  # noqa: E402
import split_common as sc  # noqa: E402


class Receiver:
    """凍結した Qwen を送り手(埋め込み)と受け手に使う"""

    def __init__(self, model, tok, device, thinking):
        self.model, self.tok, self.dev, self.thinking = model, tok, device, thinking
        self.emb = model.get_input_embeddings()
        self.core = model.model
        self.lm_head = model.lm_head
        self.im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self._parts = {}

    def parts(self, kind, question=None):
        key = (kind, question)
        if key not in self._parts:
            self._parts[key] = sc.receiver_parts(self.tok, kind, self.thinking, question, close=True)
        return self._parts[key]

    @torch.no_grad()
    def features(self, premise):
        ids, span = sc.premise_span(self.tok, premise, self.thinking)
        return self.emb(torch.tensor([ids], device=self.dev))[0, span].float(), [ids[i] for i in span]

    def recon_target(self, premise):
        return self.tok(premise, add_special_tokens=False)["input_ids"] + [self.im_end]

    def answer_target(self, row):
        return self.tok(sc.clean_solution(row["solution"]), add_special_tokens=False)["input_ids"] + [self.im_end]

    def distill(self, rows, slots_list, feats=None):
        """自己蒸留の (MSE, KL)。先生 = 前提の埋め込みをそのまま置いたもの(= テキストで読む)、生徒 = slots"""
        pre, post = self.parts("distill")
        if feats is None:
            feats = [self.features(r["premise"])[0] for r in rows]
        dt = self.emb.weight.dtype
        Et, Mt, _, _, lt = sc.build_batch(self.emb, [(pre, f, post, None) for f in feats], self.dev, dt)
        Es, Ms, _, _, ls = sc.build_batch(self.emb, [(pre, s, post, None) for s in slots_list], self.dev, dt)
        return sc.distill_loss(self.core, self.lm_head, Et, Mt, lt, Es, Ms, ls)

    def loss(self, kind, rows, slots_list):
        """rows と slots_list(各 [S, H] か None)から、kind の損失と正解率"""
        batch = []
        for r, s in zip(rows, slots_list):
            pre, post = self.parts(kind, r["question"] if kind == "answer" else None)
            tgt = self.recon_target(r["premise"]) if kind == "recon" else self.answer_target(r)
            batch.append((pre, s, post, tgt))
        E, M, tps, tids, _ = sc.build_batch(self.emb, batch, self.dev, self.emb.weight.dtype)
        return sc.target_loss(self.core, self.lm_head, E, M, tps, tids)


@torch.no_grad()
def evaluate(env, codec, rows, K, kinds, bs, args=None):
    """書き戻し(と解答)の交差エントロピー・正解率を、codec / interp / direct / zero で。distill は codec・interp・zero の
    自己蒸留の損失(direct は先生そのものなので 0)"""
    res = {}
    if "distill" in kinds:
        for cond in ("codec", "interp", "zero"):
            tm, tk, n = 0.0, 0.0, 0
            for i in range(0, len(rows), bs):
                chunk = rows[i: i + bs]
                feats = [env.features(r["premise"])[0] for r in chunk]
                if cond == "codec":
                    x, pad = ct.pad_batch(feats, env.dev)
                    y = codec(x, pad)
                    slots = [y[j] for j in range(len(chunk))]
                elif cond == "interp":
                    slots = [sc.interp(f, K) for f in feats]
                else:
                    slots = [None] * len(chunk)
                mse, kl = env.distill(chunk, slots, feats)
                tm += mse.item() * len(chunk)
                tk += kl.item() * len(chunk)
                n += len(chunk)
            res[f"distill_{cond}_mse"] = round(tm / n, 5)
            res[f"distill_{cond}_kl"] = round(tk / n, 5)
            w_m, w_k = (args.mse_weight, args.kl_weight) if args else (1.0, 0.25)
            res[f"distill_{cond}_loss"] = round(w_m * tm / n + w_k * tk / n, 5)
    for kind in [k for k in kinds if k != "distill"]:
        for cond in ("codec", "interp", "direct", "zero"):
            tot_l, tot_a, n = 0.0, 0.0, 0
            for i in range(0, len(rows), bs):
                chunk = rows[i: i + bs]
                feats = [env.features(r["premise"])[0] for r in chunk]
                if cond == "codec":
                    x, pad = ct.pad_batch(feats, env.dev)
                    y = codec(x, pad)
                    slots = [y[j] for j in range(len(chunk))]
                elif cond == "interp":
                    slots = [sc.interp(f, K) for f in feats]
                elif cond == "direct":
                    slots = feats
                else:
                    slots = [None] * len(chunk)
                l, a = env.loss(kind, chunk, slots)
                tot_l += l.item() * len(chunk)
                tot_a += a.item() * len(chunk)
                n += len(chunk)
            res[f"{kind}_{cond}_ce"] = round(tot_l / n, 4)
            res[f"{kind}_{cond}_acc"] = round(tot_a / n, 4)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--data", default="data/gsm8k_split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--enc_layers", type=int, default=2)
    ap.add_argument("--dec_layers", type=int, default=2)
    ap.add_argument("--max_in", type=int, default=1024)
    ap.add_argument("--init", default="interp", choices=["interp", "random"])
    ap.add_argument("--loss", default="recon", choices=["recon", "answer", "both", "distill"])
    ap.add_argument("--answer_weight", type=float, default=1.0)
    ap.add_argument("--mse_weight", type=float, default=1.0, help="distill の状態の MSE の重み(元の VW の既定 1.0)")
    ap.add_argument("--kl_weight", type=float, default=0.25, help="distill の KL の重み(元の VW の既定 0.25)")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_n", type=int, default=64)
    ap.add_argument("--eval_idx_min", type=int, default=200, help="評価の書き戻しに使う test の idx の下限(生成の評価の先頭 200 問と分ける)")
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--mean_n", type=int, default=512)
    ap.add_argument("--max_steps", type=int, default=100000)
    ap.add_argument("--max_hours", type=float, default=8.0)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true")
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
    tr_rows = sc.load_split(os.path.join(args.data, "train.jsonl"))
    ev_rows = sc.load_split(os.path.join(args.data, "test.jsonl"), idx_min=args.eval_idx_min)[: args.eval_n]
    if args.smoke:
        ev_rows = ev_rows[:8]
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
    env = Receiver(model, tok, dev, thinking)
    H = env.emb.weight.shape[1]
    emb_norm = env.emb.weight.float().norm(dim=-1).mean().item()
    codec = ct.Codec(H, args.K, args.d, args.heads, args.enc_layers, args.dec_layers, args.max_in, emb_norm,
                     residual=(args.init == "interp")).to(dev)
    n_params = sum(p.numel() for p in codec.parameters())
    kinds = {"recon": ["recon"], "answer": ["recon", "answer"], "both": ["recon", "answer"],
             "distill": ["recon", "distill"]}[args.loss]
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**vars(args), "codec_params": n_params, "emb_norm": emb_norm, "n_train": len(tr_rows),
                   "n_eval": len(ev_rows)}, f, ensure_ascii=False, indent=1)
    print(f"[split-codec] K {args.K}、損失 {args.loss}、パラメータ {n_params / 1e6:.1f}M、train {len(tr_rows)} 問、"
          f"評価 {len(ev_rows)} 問、埋め込みの平均ノルム {emb_norm:.3f}", flush=True)

    # ---- 自己点検
    r0 = ev_rows[0]
    with torch.no_grad():
        for kind in [k for k in kinds if k != "distill"]:
            pre, post = env.parts(kind, r0["question"] if kind == "answer" else None)
            x, pids = env.features(r0["premise"])
            tgt = env.recon_target(r0["premise"]) if kind == "recon" else env.answer_target(r0)
            joint = sc.text_ids(tok, kind, thinking, r0["premise"], r0["question"]) + tgt
            E1, M1, t1, i1, _ = sc.build_batch(env.emb, [(joint[: len(joint) - len(tgt)], None, [], tgt)], dev,
                                               env.emb.weight.dtype)
            l_joint, a_joint = sc.target_loss(env.core, env.lm_head, E1, M1, t1, i1)
            l_split, a_split = env.loss(kind, [r0], [x])
            same = (pre + pids + post) == joint[: len(joint) - len(tgt)]
            print(f"[selfcheck] {kind}:1 回で tokenize {l_joint.item():.4f}(正解率 {a_joint.item():.3f})、"
                  f"目印で分けて埋め込み {l_split.item():.4f}({a_split.item():.3f})、トークン列が同じ {same}", flush=True)
            if same and abs(l_joint.item() - l_split.item()) > 0.02:
                raise RuntimeError("トークン列が同じなのに損失が一致しない(位置か組み立ての不具合)")
            if not same:
                print("[selfcheck] 注意:前提の最後と後ろの改行が 1 回の tokenize では別のトークンにまとまる"
                      "(例「.\\n\\n」)。損失の差が小さければ問題ない", flush=True)
        if "distill" in kinds:
            mse, kl = env.distill([r0], [env.features(r0["premise"])[0]])
            print(f"[selfcheck] distill:先生と同じものを生徒に渡すと MSE {mse.item():.2e}・KL {kl.item():.2e}(0 のはず)",
                  flush=True)
            if mse.item() > 1e-4 or kl.item() > 1e-4:
                raise RuntimeError("自己蒸留の先生と生徒の組み立てが一致しない")
    e0 = evaluate(env, codec, ev_rows, args.K, kinds, args.eval_bs, args)
    log = open(os.path.join(args.out, "train_log.jsonl"), "a")
    log.write(json.dumps({"step": 0, **e0}) + "\n")
    log.flush()
    print(f"[0] 評価(学習前){e0}", flush=True)
    for kind in [k for k in kinds if k != "distill"]:
        if e0[f"{kind}_direct_acc"] < 0.5:
            print(f"[selfcheck] 注意:詰めない埋め込みでも {kind} の正解率 {e0[f'{kind}_direct_acc']}。プロンプトを疑う",
                  flush=True)

    opt = torch.optim.AdamW(codec.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    best = {"crit": objective(e0, args), "step": 0}
    save(codec, args, 0, os.path.join(args.out, "codec_best.pt"), extra={"objective": best["crit"]})
    t0 = time.time()
    steps = 5 if args.smoke else args.max_steps
    step = 0
    for step in range(1, steps + 1):
        batch = rng.sample(tr_rows, args.bs)
        feats = [env.features(r["premise"])[0] for r in batch]
        x, pad = ct.pad_batch(feats, dev)
        y = codec(x, pad)
        slots = [y[j] for j in range(len(batch))]
        rec = {"step": step}
        loss = 0.0
        if args.loss in ("recon", "both"):
            l, a = env.loss("recon", batch, slots)
            loss = loss + l
            rec.update(recon_ce=round(l.item(), 4), recon_acc=round(a.item(), 3))
        if args.loss in ("answer", "both"):
            l, a = env.loss("answer", batch, slots)
            loss = loss + (args.answer_weight if args.loss == "both" else 1.0) * l
            rec.update(answer_ce=round(l.item(), 4), answer_acc=round(a.item(), 3))
        if args.loss == "distill":
            mse, kl = env.distill(batch, slots, feats)
            loss = loss + args.mse_weight * mse + args.kl_weight * kl
            rec.update(distill_mse=round(mse.item(), 5), distill_kl=round(kl.item(), 5))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0).item()
        opt.step()
        sched.step()
        rec.update(grad_norm=round(gn, 3), delta_ratio=round(codec.last_ratio, 4), sec=round(time.time() - t0, 1),
                   n_in=round(sum(f.shape[0] for f in feats) / len(feats), 1))
        log.write(json.dumps(rec) + "\n")
        if step % 10 == 0 or step <= 3:
            log.flush()
            print(f"[{step}] {rec}  1 step {(time.time() - t0) / step:.2f} 秒", flush=True)
        hours = (time.time() - t0) / 3600
        if step % args.eval_every == 0 or (args.smoke and step == steps):
            codec.eval()
            e = evaluate(env, codec, ev_rows, args.K, kinds, args.eval_bs, args)
            codec.train()
            crit = objective(e, args)
            is_best = crit < best["crit"]
            log.write(json.dumps({"step": step, "hours": round(hours, 2), "objective": round(crit, 5),
                                  "best": is_best, **e}) + "\n")
            log.flush()
            print(f"[{step}] 評価 目的 {crit:.4f}{'(これまでで一番よい)' if is_best else ''} {e}", flush=True)
            save(codec, args, step, os.path.join(args.out, "codec.pt"))
            if is_best:
                best.update(crit=crit, step=step)
                save(codec, args, step, os.path.join(args.out, "codec_best.pt"), extra={"objective": crit})
        if hours > args.max_hours:
            print(f"[{step}] {args.max_hours} 時間を超えたので止める", flush=True)
            break

    codec.eval()
    save(codec, args, step, os.path.join(args.out, "codec.pt"))
    # ---- 一番よかった codec に戻してから、全問に同じものを渡す対照(Constant packet):train の codec の出力の平均
    codec.load_state_dict(torch.load(os.path.join(args.out, "codec_best.pt"), map_location="cpu")["codec"])
    print(f"[done] 一番よかったのは step {best['step']}(目的 {best['crit']:.4f})。mean_packet.pt はこの codec で作る",
          flush=True)
    with torch.no_grad():
        mrows = tr_rows[: (16 if args.smoke else args.mean_n)]
        acc = None
        for i in range(0, len(mrows), args.eval_bs):
            feats = [env.features(r["premise"])[0] for r in mrows[i: i + args.eval_bs]]
            x, pad = ct.pad_batch(feats, dev)
            s = codec(x, pad).float().sum(0)
            acc = s if acc is None else acc + s
        torch.save({"mean": (acc / len(mrows)).cpu(), "n": len(mrows), "K": args.K, "from_step": best["step"]},
                   os.path.join(args.out, "mean_packet.pt"))
    print(f"[done] step {step}。codec.pt(最後)、codec_best.pt(step {best['step']})、mean_packet.pt(train {len(mrows)} 本の"
          f"平均、best から)を保存", flush=True)


def objective(e, args):
    """学習の目的を評価の値で(小さいほどよい)。codec_best.pt を選ぶのに使う"""
    if args.loss == "recon":
        return e["recon_codec_ce"]
    if args.loss == "answer":
        return e["answer_codec_ce"]
    if args.loss == "both":
        return e["recon_codec_ce"] + args.answer_weight * e["answer_codec_ce"]
    return e["distill_codec_loss"]


def save(codec, args, step, path, extra=None):
    a = {**vars(args), "feat": "emb"}  # calibrated_rollout_codec.py などと同じ読み方ができるように
    torch.save({"codec": codec.state_dict(), "args": a, "step": step, "n_max": None, **(extra or {})}, path)


if __name__ == "__main__":
    main()
