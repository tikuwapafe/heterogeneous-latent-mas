#!/usr/bin/env python3
"""元の VW の codec に soft の rollout を通す(分割の設定、Qwen 2B Thinking どうし。12/24 作成)

元の VW の codec(作り・損失・画像枠への足し込みは公開コードのまま)に、読める材料(soft の rollout)を渡したら
中身が伝わるかを見る。既存のファイルは変えず、学習スクリプトは import して入力だけを差し替える。

  train  元の学習スクリプト(train_vision_latent_mas_codec_new.py)をそのまま使い、encoder の入力だけを
         GSM8K の train の前提の埋め込みに替える(前提を書き写す soft の rollout は埋め込みとほぼ同じなので)。
         教師・生徒・損失・codec の作りは変えない。--pos を付けると、入力に位置の情報(固定の sin/cos)を足す
         (元の encoder は入力の順番を見ない作りなので、順番が原因かを切り分ける)
  stats  test の 198 問の rollout を codec に通し、入力・Δ・gate×Δ の違い%・PR を出す(生成なし、数分)
  eval   受け手の画像枠に入れて、質問に答えさせる(前提は送り手しか持たない)
           --stage zero      白い画像だけ
           --stage replace   rollout をそのまま(codec なし)白い画像の枠の先頭 N 個と置き換える
           --stage codec     rollout → codec → gate×Δ を白い画像に足す(元の VW と同じ入れ方。写像なし)
         --feedback soft / vw、--cond self / shuf(前提だけ別の問題。shuf は 198 問全体で決めるので --n によらない)

出力:repro_runs/<TAG>/split_gsm8k/preds.jsonl(split_eval.py --collect で読める。途中から再開できる)
"""
import argparse
import difflib
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "repro"))

import torch  # noqa: E402

QWEN = "Qwen/Qwen3-VL-2B-Thinking"


def pos_table(n, H, norm):
    """固定の sin/cos の位置の情報 [n, H]。1 本の大きさを norm(埋め込みの平均の大きさ)にそろえる"""
    p = torch.arange(n, dtype=torch.float32)[:, None]
    f = torch.exp(-math.log(10000.0) * torch.arange(0, H, 2, dtype=torch.float32) / H)[None]
    t = torch.zeros(n, H)
    t[:, 0::2] = torch.sin(p * f)
    t[:, 1::2] = torch.cos(p * f)[:, : t[:, 1::2].shape[1]]
    return t / t.norm(dim=-1, keepdim=True) * norm


def abspath(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


# ---------------------------------------------------------------- 学習

def train(a):
    import train_vision_latent_mas_codec_new as T
    from models import ModelWrapper

    rows = [json.loads(l) for l in open(abspath(a.train_data)) if l.strip()]
    out_dir = abspath(a.out)
    os.makedirs(os.path.join(out_dir, "steps"), exist_ok=True)
    texts = os.path.join(out_dir, "premises.jsonl")
    with open(texts, "w") as f:
        for r in rows:
            f.write(json.dumps({"text": r["premise"]}, ensure_ascii=False) + "\n")
    seen = {"texts": None, "n": 0}
    PRE, POST = "Message:\n", "\n\nAcknowledge."

    prep0 = ModelWrapper.prepare_chat_batch

    def prep(self, batch_messages, *args, **kw):
        cs = [m[-1]["content"] for m in batch_messages]
        assert all(c.startswith(PRE) and c.endswith(POST) for c in cs), "教師の文面が想定と違う"
        seen["texts"] = [c[len(PRE):-len(POST)] for c in cs]
        return prep0(self, batch_messages, *args, **kw)

    def gen(self, input_ids, attention_mask=None, *, latent_steps, past_key_values=None, return_latent_embeds=False):
        """rollout の代わりに、前提の埋め込みを返す。長さの違いは 0 の行で埋め、encoder の側で除く"""
        W = self.model.get_input_embeddings().weight
        xs = []
        for t in seen["texts"]:
            ids = torch.tensor(self.tokenizer(t, add_special_tokens=False)["input_ids"], device=W.device)
            x = W[ids].float()
            if a.pos:
                x = x + pos_table(len(ids), W.shape[1], W.float().norm(dim=-1).mean().item()).to(x)
            xs.append(x)
        L = max(x.shape[0] for x in xs)
        out = torch.zeros(len(xs), L, W.shape[1], device=W.device)
        for i, x in enumerate(xs):
            out[i, : x.shape[0]] = x
        if seen["n"] == 0:
            print(f"[vw-soft] encoder の入力 = 前提の埋め込み。長さ {[x.shape[0] for x in xs]}、位置の情報 {bool(a.pos)}、"
                  f"例 {seen['texts'][0][:80]!r}", flush=True)
        seen["n"] += 1
        return None, out

    Enc0 = T.LatentToUniversalEncoder

    class Enc(Enc0):  # 重みの名前は元と同じ。0 で埋めた行を除いて 1 問ずつ通すだけ
        def forward(self, latents, latents_key_padding_mask=None):
            keep = latents.abs().sum(-1) > 0
            return torch.cat([super(Enc, self).forward(latents[b:b + 1, keep[b]]) for b in range(latents.shape[0])], 0)

    ModelWrapper.prepare_chat_batch = prep
    ModelWrapper.generate_latent_batch = gen
    T.LatentToUniversalEncoder = Enc
    os.environ["VW_PAD_FIX"] = "1"
    os.environ.pop("VW_TRAIN_LATENTS_DIR", None)
    os.environ["VW_SAVE_EVERY"] = str(a.save_every)
    os.environ["VW_SAVE_DIR"] = os.path.join(out_dir, "steps")
    ck = os.path.join(out_dir, "codec.pt")
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(vars(a), f, ensure_ascii=False, indent=1)
    # 引数は padfix の codec の学習(repro/run_padfix_train.sh)と同じ。違うのは step 数と学習の文だけ
    sys.argv = ["train_vision_latent_mas_codec_new.py", "--model_name", a.model, "--vision_codec_path", ck,
                "--vision_codec_partial_ckpt_path", os.path.join(out_dir, "codec.partial.pt"),
                "--vision_codec_anchor_texts_path", texts,
                "--vision_codec_dim", str(a.dim), "--vision_codec_tokens", str(a.tokens),
                "--vision_codec_img_tokens", "256", "--vision_codec_heads", "8", "--vision_codec_layers", str(a.layers),
                "--vision_codec_dropout", "0.10", "--vision_codec_train_steps", str(a.steps),
                "--vision_codec_train_batch_size", "2", "--vision_codec_train_lr", "2e-4", "--latent_steps", "1024",
                "--vision_codec_skip_alignment_if_single", "1", "--vision_codec_save_per_model", "1", "--seed", "42",
                "--vision_codec_log_every", "50"]
    T.main()
    print(f"[vw-soft] 学習が終わりました:{ck}", flush=True)


# ---------------------------------------------------------------- 共通

class Env:
    def __init__(self, model_name):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        import rollout_collapse as rc

        self.name = model_name
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoProcessor.from_pretrained(model_name)
        self.tok = self.proc.tokenizer
        dt = torch.bfloat16 if self.dev.type == "cuda" else torch.float32
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(model_name, dtype=dt)
        except TypeError:
            self.model = AutoModelForImageTextToText.from_pretrained(model_name, torch_dtype=dt)
        self.model.to(self.dev).eval()
        self.emb = self.model.get_input_embeddings()
        self.lm, _ = rc.get_lm(self.model)
        self.lm_head = self.model.get_output_embeddings()
        self.Ew = self.emb.weight.float()
        self.emb_norm = self.Ew.norm(dim=-1).mean().item()
        self.H = self.Ew.shape[1]
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.pad = self.tok.convert_tokens_to_ids("<|image_pad|>")

    def rollout(self, premise, feedback):
        import split_common as sc
        ids, span = sc.premise_span(self.tok, premise, True)
        x, top = sc.rollout(self.lm, self.lm_head, self.Ew, ids, len(span) + 8, feedback, self.im_end, self.emb_norm)
        txt = self.tok.decode(top)
        return x, {"premise_tokens": len(span), "roll_kept": int(x.shape[0]),
                   "lens_ratio": round(difflib.SequenceMatcher(None, txt, premise).ratio(), 4), "lens_head": txt[:120]}


class Codec:
    """公開コードの encoder・decoder(写像なし = Qwen どうし)"""

    def __init__(self, path, env, pos=None):
        from methods.vision_latent_mas_codec_new import LatentToUniversalEncoder, UniversalToVisionDecoder

        ck = torch.load(abspath(path), map_location="cpu", weights_only=False)
        if env.name not in ck.get("encoders", {}):
            sys.exit(f"{path} に {env.name} の codec がない(ある: {list(ck.get('encoders', {}))})")
        c = ck["config"]
        kw = dict(d_univ=c["codec_dim"], n_heads=c["codec_heads"], n_layers=c["codec_layers"], dropout=c["codec_dropout"])
        self.enc = LatentToUniversalEncoder(h_in=env.H, k_univ=c["codec_tokens"], **kw)
        self.dec = UniversalToVisionDecoder(h_out=env.H, k_img=c["codec_img_tokens"],
                                            gate_init_bias=c["codec_gate_init_bias"], **kw)
        self.enc.load_state_dict(ck["encoders"][env.name], strict=True)
        self.dec.load_state_dict(ck["decoders"][env.name], strict=True)
        self.enc.float().to(env.dev).eval()
        self.dec.float().to(env.dev).eval()
        if pos is None:  # 学習のときの meta.json から読む(steps/ の下の codec は 1 つ上)
            pos, d = False, os.path.dirname(abspath(path))
            for p in (os.path.join(d, "meta.json"), os.path.join(os.path.dirname(d), "meta.json")):
                if os.path.exists(p):
                    pos = bool(json.load(open(p)).get("pos"))
                    break
        self.pos, self.env = pos, env
        print(f"[vw-soft] codec {path}:step {ck.get('step', '最後')}、位置の情報 {pos}、設定 {c}", flush=True)

    @torch.no_grad()
    def __call__(self, x):
        """x [N, H] → Δ [256, H]、gate"""
        x = x.float()
        if self.pos:
            x = x + pos_table(x.shape[0], x.shape[1], self.env.emb_norm).to(x)
        d, g = self.dec(self.enc(x[None].clamp(-50, 50)))
        return d[0], g.item()


def load_rows(a):
    import split_common as sc
    return sc.load_split(abspath(a.data), idx_max=a.idx_max)


# ---------------------------------------------------------------- 違い%・PR

def var_pr(vs):
    X = torch.stack(vs).double()
    D = X - X.mean(0, keepdim=True)
    ev = torch.linalg.svdvals(D).pow(2)
    return (100 * (D.pow(2).sum() / X.pow(2).sum()).item(),
            (ev.sum() ** 2 / ev.pow(2).sum().clamp_min(1e-300)).item())


@torch.no_grad()
def stats(a):
    env = Env(a.model)
    rows = load_rows(a)
    rows = rows[: a.n] if a.n else rows
    lines = [f"問題 {len(rows)}。ベクトルは 1 問ごとにトークン平均。違い% / PR",
             f"{'材料':6s} {'codec':52s} {'入力':>16s} {'Δ':>16s} {'gate×Δ':>16s} {'gate':>6s}"]
    feats = {}
    for fb in a.feedbacks.split(","):
        feats[fb] = [env.rollout(r["premise"], fb)[0] for r in rows]
        print(f"[vw-soft] {fb} の rollout {len(rows)} 問", flush=True)
    for path in a.codecs:
        cd = Codec(path, env)
        for fb, xs in feats.items():
            D, G, g_ = [], [], []
            for x in xs:
                d, g = cd(x)
                m = d.mean(0).cpu()
                D.append(m); G.append(m * g); g_.append(g)
            c = [f"{v:8.3f} /{p:5.1f}" for v, p in (var_pr([x.mean(0).cpu() for x in xs]), var_pr(D), var_pr(G))]
            lines.append(f"{fb:6s} {path[-52:]:52s} " + " ".join(f"{s:>16s}" for s in c) + f" {sum(g_) / len(g_):6.3f}")
            print(lines[-1], flush=True)
    os.makedirs(os.path.join(ROOT, "analysis"), exist_ok=True)
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(abspath(a.save), "w") as f:
        f.write(txt + "\n")


# ---------------------------------------------------------------- 生成で評価

def receiver_text(question):
    """split_eval.py の受け手の文面から目印を除いたもの(中身は前の画像枠にある)"""
    import split_common as sc
    return sc.ANSWER_TMPL.format(question=question).replace(sc.MARK + "\n", "")


def evaluate(a):
    from PIL import Image
    from transformers import set_seed

    import split_common as sc
    import split_eval as se
    from methods.vision_latent_mas_codec_new import _resample_tokens
    from utils import extract_answer_with_meta

    if a.stage == "codec" and not a.codec:
        sys.exit("--stage codec には --codec が要る")
    set_seed(a.seed)
    env = Env(a.model)
    rows = load_rows(a)
    perm = sc.sattolo(len(rows), 0)
    todo = range(len(rows))[: a.n] if a.n else range(len(rows))
    size = a.image_size or (448 if a.stage == "replace" else 224)
    white = Image.new("RGB", (size, size), (255, 255, 255))

    def encode(text):
        msgs = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        s = env.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        e = env.proc(text=[s], images=[white], return_tensors="pt")
        return s, {k: (v.to(env.dev) if torch.is_tensor(v) else v) for k, v in e.items()}

    # 白い画像の埋め込み(VW の _extract_dummy_image_tokens と同じく hidden_states[0] の画像の位置)
    _, e0 = encode(" ")
    pos0 = (e0["input_ids"][0] == env.pad).nonzero().flatten()
    with torch.no_grad():
        base = env.model(**e0, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[0][0, pos0].float()
    P = len(pos0)
    codec = Codec(a.codec, env) if a.stage == "codec" else None

    out_dir = os.path.join(ROOT, "repro_runs", a.tag, "split_gsm8k")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "preds.jsonl")
    done = {json.loads(l)["idx"] for l in open(path) if l.strip()} if os.path.exists(path) else set()
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**vars(a), "image_size_used": size, "slots": P}, f, ensure_ascii=False, indent=1)
    print(f"[vw-soft] {vars(a)} 画像 {size}px = {P} 枠、対象 {len(todo)} 問、済み {len(done)}", flush=True)
    holders = [m for m in (env.model, getattr(env.model, "model", None)) if m is not None and hasattr(m, "rope_deltas")]

    n_ok = n_run = 0
    with open(path, "a") as fout:
        for i in todo:
            r = rows[i]
            if r["idx"] in done:
                continue
            d = rows[perm[i]] if a.cond == "shuf" else r
            s, e = encode(receiver_text(r["question"]))
            ipos = (e["input_ids"][0] == env.pad).nonzero().flatten()
            assert len(ipos) == P, (len(ipos), P)
            img, info, nv = base.clone(), {}, 0
            t0 = time.time()
            if a.stage != "zero":
                x, info = env.rollout(d["premise"], a.feedback)
                nv = int(x.shape[0])
                if a.stage == "replace":
                    if nv > P:
                        raise RuntimeError(f"{nv} 本が画像の枠 {P} に入らない(--image_size を大きく)")
                    img[:nv] = x.to(img)
                else:
                    delta, gate = codec(x)
                    add = _resample_tokens(gate * delta, P).to(img)
                    img = img + add
                    info.update(gate=round(gate, 4), inj_over_base=round((add.pow(2).mean().sqrt() / base.pow(2).mean().sqrt()).item(), 3))
            info["t_sender"] = round(time.time() - t0, 3)
            with torch.no_grad():
                E = env.emb(e["input_ids"]).clone()
                E[0, ipos] = img.to(E.dtype)
                for m in holders:
                    m.rope_deltas = None
                t1 = time.time()
                # VW の judger と同じ:inputs_embeds・attention_mask・image_grid_thw(pixel_values は渡さない)
                g = env.model.generate(inputs_embeds=E, attention_mask=e["attention_mask"], image_grid_thw=e["image_grid_thw"],
                                       max_new_tokens=a.max_new_tokens, do_sample=True, temperature=0.6, top_p=0.95,
                                       pad_token_id=env.tok.pad_token_id)
            text = env.tok.decode(g[0], skip_special_tokens=True)
            pred = se.norm_ans(extract_answer_with_meta(text, "gsm8k")[0])
            gold = se.norm_ans(r["gold"])
            rec = {"idx": r["idx"], "gold": gold, "prediction": pred, "ok": bool(pred is not None and pred == gold),
                   "stage": f"img_{a.stage}", "cond": a.cond, "feedback": a.feedback if a.stage != "zero" else None, "K": None,
                   "n_vectors": nv, "donor_idx": d["idx"],
                   "donor_match": (pred == se.norm_ans(d["gold"])) if a.cond == "shuf" else None,
                   "gen_tokens": int(g.shape[1]), "think_done": "</think>" in env.tok.decode(g[0]),
                   "t_judger": round(time.time() - t1, 2), "q_digits": r["q_digits"], "llm_resp": text, **info}
            n_ok += rec["ok"]; n_run += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if n_run <= 2:
                print(f"[vw-soft] #{r['idx']} {info} gold {gold} pred {pred}\n  受け手のプロンプト:{s.replace('<|image_pad|>', '')!r}\n"
                      f"  応答の最後:{text[-300:]!r}", flush=True)
            print(f"[vw-soft] {i + 1}/{len(todo)} ok={rec['ok']}(この実行で {n_ok}/{n_run} 問正解、{rec['t_judger']} 秒)", flush=True)
    print("[vw-soft] all done", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=8000)
    t.add_argument("--save_every", type=int, default=2000)
    t.add_argument("--pos", action="store_true")
    t.add_argument("--train_data", default="data/gsm8k_split/train.jsonl")
    t.add_argument("--dim", type=int, default=512)
    t.add_argument("--tokens", type=int, default=1024)
    t.add_argument("--layers", type=int, default=6)
    s = sub.add_parser("stats")
    s.add_argument("--codecs", nargs="+", required=True)
    s.add_argument("--feedbacks", default="vw,soft")
    s.add_argument("--save", default="analysis/vw_codec_soft_stats.txt")
    e = sub.add_parser("eval")
    e.add_argument("--stage", required=True, choices=["zero", "replace", "codec"])
    e.add_argument("--feedback", default="soft", choices=["soft", "vw", "hard"])
    e.add_argument("--cond", default="self", choices=["self", "shuf"])
    e.add_argument("--codec", default="")
    e.add_argument("--tag", required=True)
    e.add_argument("--image_size", type=int, default=0, help="0 = codec・zero は 224(VW と同じ 64 枠)、replace は 448(196 枠)")
    e.add_argument("--max_new_tokens", type=int, default=2048)
    e.add_argument("--seed", type=int, default=42)
    for q in (t, s, e):
        q.add_argument("--model", default=QWEN)
    for q in (s, e):
        q.add_argument("--data", default="data/gsm8k_split/test.jsonl")
        q.add_argument("--idx_max", type=int, default=200)
        q.add_argument("--n", type=int, default=0, help="先頭 n 問(0 = 全部)")
    a = ap.parse_args()
    {"train": train, "stats": stats, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
