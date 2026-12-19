#!/usr/bin/env python
"""codec の変換能力を、学習と同じ「Message: {文} Acknowledge.」の形で調べる。

  ① 共通空間 (codec の U):
       Source      = A の encoder の出力 U_A
       Transformed = align_in_B(align_out_A(U_A))   (VW で B の decoder に実際に入る形)
       Target      = B の encoder の出力 U_B        (同じ文を B が読んで書いたもの)
  ③ 受け手 B の内部状態 (学習の目標そのもの。最終層の最後のトークンと、次のトークンの分布):
       teacher    = B が文をテキストで読んだ状態           (学習の教師)
       self       = B → B の codec を通した注入を受けた状態 (VW の Qwen → Qwen と同じ経路)
       self_shuf  = 別の文の B → B の注入                   (B 自身の codec が中身を運べるかの対照 = 上限)
       self_raw   = B の U をアライメントを通さずに B の decoder へ (学習と同じ経路。写像の影響を除いた codec そのもの)
       cross      = A → B (アライメントあり) の注入        (VW の SmolVLM2 → Qwen と同じ経路)
       cross_raw  = A → B (アライメントなし) の注入        (変換が効いているかの対照)
       cross_shuf = 別の文の A の注入                       (中身が効いているかの対照)
       zero       = 注入なし (白い画像だけ)                 (下限)
  生徒の入力には文が入っていない (白い画像 + 'Message:\n\nAcknowledge.') ので、文ごとの違いはすべて注入から来る。
  zero はどの文でも同じ入力になる。
  注入の作り方は VW の評価 (methods/vision_latent_mas_codec_new.py) と同じ (gate × delta、clip なし)。
  生徒の入力の作り方と教師の作り方は、学習 (train_vision_latent_mas_codec_new.py) と同じ関数を使う。

アライメント (--align):
  ckpt    = チェックポイントの写像 (公開コードの _ridge_fit で float32 で解いたもの。VW の評価と同じ)
  refit64 = 保存した U から float64 で当てはめ直した写像 (--refit_groups の文で当てはめ、heldout で評価する)
  --reuse_states <states.pt> で、前に集めた U を使い回す (rollout を省くので、受け手の分だけ GPU を使う)

2 段階で動く:
  --stage collect  (GPU)  モデルを 1 つずつ読み込み、U・教師・生徒の状態と KL を集めて <out>/states.pt に保存
  --stage analyze  (CPU)  states.pt から数字と図を作る (report.txt、results.json、*.png)
  --stage all      (既定) 両方

使い方 (リポジトリの最上位で):
  python repro/codec_transfer.py --ckpt checkpoints/bf16/codec_smolvlm2_qwen3vl2b_merged.pt \\
      --texts analysis/codec_transfer/texts.jsonl --train_flags "<run_smol_qwen.sh の学習と同じ引数>" --gpu 0
"""
import argparse
import json
import math
import os
import shlex
import sys
import time
from collections import defaultdict

import torch

ROOT = os.getcwd()
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CONDS = ["self", "self_shuf", "self_raw", "cross", "cross_shuf", "cross_raw", "zero"]


# ============================================================================= collect (GPU)
def training_cfg(T, model_names, train_flags):
    """学習スクリプトの main をパース直後で止めて、学習と同じ引数の Namespace を得る (既定値も学習と同じになる)。"""
    import argparse as _ap

    class _Grab(Exception):
        pass

    orig = _ap.ArgumentParser.parse_args

    def grab(self, args=None, namespace=None):
        raise _Grab(orig(self, args, namespace))

    argv = sys.argv
    sys.argv = ["train", "--agent_model_names", ",".join(model_names), "--vision_codec_path", "/tmp/_unused_codec.pt"] \
        + shlex.split(train_flags)
    _ap.ArgumentParser.parse_args = grab
    try:
        T.main()
    except _Grab as e:
        return e.args[0]
    finally:
        _ap.ArgumentParser.parse_args = orig
        sys.argv = argv
    raise RuntimeError("学習スクリプトの引数を取得できませんでした")


def load_texts(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                rows.append({"idx": r.get("idx", len(rows)), "group": r.get("group", "all"), "text": r["text"]})
    return rows


def derangement(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    while True:
        p = torch.randperm(n, generator=g)
        if n < 2 or not bool((p == torch.arange(n)).any()):
            return p


class ModelCtx:
    """1 つのモデルの読み込みと、学習と同じ前処理の道具一式。"""

    def __init__(self, T, name, cfg, ckpt, device):
        self.T, self.name, self.cfg, self.device = T, name, cfg, device
        self.wrapper = T.ModelWrapper(name, device, use_vllm=False, args=cfg)
        if T._is_internvl_wrapper(self.wrapper) or T._is_minicpm_wrapper(self.wrapper):
            raise NotImplementedError("InternVL / MiniCPM の経路はこのスクリプトでは未対応です")
        self.wrapper.model.eval()
        self.processor = T._load_mm_processor_or_tokenizer(name, self.wrapper)
        self.tok = T._get_tokenizer_like(self.processor) or getattr(self.wrapper, "tokenizer", None)
        self.special = T._infer_special_token_ids(self.processor)
        spec = T._resolve_dummy_image_specs([name], cfg)[name]
        self.dummy_imgs = [T._make_dummy_image(spec.size) for _ in range(spec.count)]
        self.dummy_tokens = T._extract_dummy_image_tokens(self.wrapper, self.processor, self.special, self.dummy_imgs)
        self.text_model = T._get_text_backbone(self.wrapper)
        c = dict(ckpt.get("config") or {})
        for k, a in (("codec_dim", "vision_codec_dim"), ("codec_tokens", "vision_codec_tokens"),
                     ("codec_img_tokens", "vision_codec_img_tokens"), ("codec_heads", "vision_codec_heads"),
                     ("codec_layers", "vision_codec_layers"), ("codec_dropout", "vision_codec_dropout"),
                     ("codec_gate_init_bias", "vision_codec_gate_init_bias")):
            c.setdefault(k, getattr(cfg, a))
        H = T._infer_hidden_size(self.wrapper)
        from methods.vision_latent_mas_codec_new import LatentToUniversalEncoder, UniversalToVisionDecoder
        self.enc = LatentToUniversalEncoder(h_in=H, d_univ=c["codec_dim"], k_univ=c["codec_tokens"], n_heads=c["codec_heads"],
                                            n_layers=c["codec_layers"], dropout=c["codec_dropout"]).to(device=device, dtype=torch.float32)
        self.dec = UniversalToVisionDecoder(d_univ=c["codec_dim"], h_out=H, k_img=c["codec_img_tokens"], n_heads=c["codec_heads"],
                                            n_layers=c["codec_layers"], dropout=c["codec_dropout"],
                                            gate_init_bias=c["codec_gate_init_bias"]).to(device=device, dtype=torch.float32)
        self.enc.load_state_dict(ckpt["encoders"][name], strict=True)
        self.dec.load_state_dict(ckpt["decoders"][name], strict=True)
        self.enc.eval(); self.dec.eval()

    def msgs(self, texts):
        return [[{"role": "system", "content": "You are a helpful assistant."},
                 {"role": "user", "content": f"Message:\n{t}\n\nAcknowledge."}] for t in texts]

    @torch.no_grad()
    def encode(self, texts):
        """_collect_anchor_U と同じ: 文を読ませて latent rollout し、encoder に通す。"""
        _, ids, mask, _ = self.wrapper.prepare_chat_batch(self.msgs(texts), add_generation_prompt=True)
        _, lat = self.wrapper.generate_latent_batch(ids.to(self.device), attention_mask=mask.to(self.device),
                                                    latent_steps=int(self.cfg.latent_steps), return_latent_embeds=True)
        U = self.enc(lat.detach().float()).float()
        return U.cpu(), lat.float().mean(1).cpu()          # U [B, K+2, D]、潜在ベクトルのステップ平均 [B, H]

    @torch.no_grad()
    def teacher(self, texts):
        """学習の教師と同じ: テキストで読ませた最後のトークンの全層の状態と logits。"""
        _, ids, mask, _ = self.wrapper.prepare_chat_batch(self.msgs(texts), add_generation_prompt=True)
        ids, mask = ids.to(self.device), mask.to(self.device)
        out = self.text_model(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=True, return_dict=True)
        hs = self.T._get_hidden_states_tuple(out)
        last = (mask.sum(1) - 1).long()
        ar = torch.arange(ids.shape[0], device=self.device)
        H = torch.stack([h[ar, last, :] for h in hs], dim=1)    # [B, L+1, H]
        return H.float().cpu(), out.logits[ar, last, :].float().cpu()

    @torch.no_grad()
    def inject(self, U_i):
        """B の空間に写した U から、VW の評価と同じく gate × delta を作る。"""
        delta, gate = self.dec(U_i.to(self.device, torch.float32))
        return (gate * delta), gate.view(-1)

    @torch.no_grad()
    def student(self, inj):
        """学習の生徒と同じ入力 (白い画像 + 'Message:\\n\\nAcknowledge.')。inj が None なら注入なし。"""
        T = self.T
        B = inj.shape[0] if inj is not None else 1
        student_msgs = [{"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": T._build_mm_user_content(num_images=len(self.dummy_imgs),
                                                                           text="Message:\n\nAcknowledge.")}]
        chat = self.tok.apply_chat_template(student_msgs, tokenize=False, add_generation_prompt=True)
        mm = T._maybe_to_device(T._processor_encode_multimodal(self.processor, texts=[chat] * B, dummy_imgs=self.dummy_imgs),
                                self.device)
        input_ids = mm["input_ids"]
        emb = self.wrapper.model.get_input_embeddings()
        base = emb(input_ids).detach()
        x = base.clone()
        rms = []
        for b in range(B):
            pos = T._find_image_positions(input_ids, self.special, tokenizer=self.tok, batch_index=b)
            if not pos:
                raise RuntimeError("画像トークンの位置が見つかりません")
            base_img = T._resample_tokens(self.dummy_tokens, len(pos)).to(device=self.device, dtype=base.dtype)
            if inj is None:
                x[b, pos, :] = base_img
                rms.append(0.0)
            else:
                add = T._resample_tokens(inj[b], len(pos)).to(device=self.device, dtype=base.dtype)
                x[b, pos, :] = base_img + add
                rms.append(float(add.float().pow(2).mean().sqrt() / base_img.float().pow(2).mean().sqrt().clamp_min(1e-8)))
        fwd = {k: v for k, v in mm.items() if k not in ("input_ids", "pixel_values")}
        fwd["inputs_embeds"] = x
        out = self.wrapper.model(**fwd, use_cache=False, output_hidden_states=True, return_dict=True)
        hs = T._get_hidden_states_tuple(out)
        attn = mm.get("attention_mask")
        last = (attn.sum(1) - 1).long() if attn is not None else torch.full((B,), x.shape[1] - 1, device=self.device)
        ar = torch.arange(B, device=self.device)
        H = torch.stack([h[ar, last, :] for h in hs], dim=1)
        return H.float().cpu(), out.logits[ar, last, :].float().cpu(), rms

    def close(self):
        del self.wrapper, self.enc, self.dec
        torch.cuda.empty_cache()


def affine(U, W, b):
    return U @ W.float() + b.float().view(1, 1, -1)


def ridge64(X, Y, lam):
    """train_vision_latent_mas_codec_new._ridge_fit と同じ式を float64 で解く。"""
    X, Y = X.double(), Y.double()
    Xm, Ym = X.mean(0, keepdim=True), Y.mean(0, keepdim=True)
    X0, Y0 = X - Xm, Y - Ym
    W = torch.linalg.solve(X0.T @ X0 + lam * torch.eye(X.shape[1], dtype=X.dtype), X0.T @ Y0)
    return W, (Ym - Xm @ W).squeeze(0)


def make_maps(st, align_ckpt, mode, groups, lam):
    """受け手に渡す写像 {model: {"out": {W, b}, "in": {W, b}}} と、その情報を返す。"""
    names = st["names"]
    if mode == "ckpt":
        return {n: {"out": align_ckpt["out"][n], "in": align_ckpt["in"][n]} for n in names}, {"mode": "ckpt"}
    ref = align_ckpt.get("ref_model_name") or names[0]
    gs = [g.strip() for g in groups.split(",") if g.strip()]
    fit = torch.tensor([i for i, r in enumerate(st["rows"]) if r["group"] in gs])
    held = torch.tensor([i for i, r in enumerate(st["rows"]) if r["group"] not in gs])
    D = st["U"][ref].shape[-1]
    I, z = torch.eye(D), torch.zeros(D)
    maps, info = {}, {"mode": "refit64", "fit_groups": gs, "n_fit_texts": len(fit), "ridge": lam, "ref": ref, "maps": {}}
    for n in names:
        if n == ref:
            maps[n] = {"out": {"W": I.clone(), "b": z.clone()}, "in": {"W": I.clone(), "b": z.clone()}}
            continue
        maps[n] = {}
        for d, (src, dst) in (("out", (n, ref)), ("in", (ref, n))):
            Xs, Ys = st["U"][src].float(), st["U"][dst].float()
            W, b = ridge64(Xs[fit].reshape(-1, D), Ys[fit].reshape(-1, D), lam)
            maps[n][d] = {"W": W.float(), "b": b.float()}
            def rel(idx):
                if len(idx) == 0:
                    return float("nan")
                P = affine(Xs[idx], W.float(), b.float()); Y = Ys[idx]
                return (((P - Y) ** 2).mean() / ((Y - Y.mean((0, 1))) ** 2).mean()).item()
            sv = torch.linalg.svdvals(W)
            info["maps"][f"{n}:{d}"] = {"rel_mse_fit": rel(fit), "rel_mse_heldout": rel(held),
                                        "sv_max": sv.max().item(), "sv_min": sv.min().item()}
    return maps, info


def collect(args):
    import train_vision_latent_mas_codec_new as T
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    names = list(ckpt.get("models") or ckpt["encoders"].keys())
    align = ckpt.get("align", {})
    print(f"[collect] codec {args.ckpt}: models={names} ref={align.get('ref_model_name')} config={ckpt.get('config')}", flush=True)
    if len(names) != 2:
        raise SystemExit("このスクリプトは 2 モデルの codec を前提にしています")
    for n in names:
        if n not in align.get("out", {}) or n not in align.get("in", {}):
            raise SystemExit(f"アライメントが見つかりません: {n}")
    cfg = training_cfg(T, names, args.train_flags)
    for k in ("latent_steps", "latent_space_realign", "seed"):
        print(f"[collect] 学習の引数 {k} = {getattr(cfg, k, None)}", flush=True)

    old = None
    if args.reuse_states:
        old = torch.load(args.reuse_states, map_location="cpu", weights_only=False)
        rows = old["rows"]
        print(f"[collect] U を使い回します: {args.reuse_states} ({len(rows)} 文)。--texts と --max_n は使いません", flush=True)
    else:
        rows = load_texts(args.texts)
        if args.max_n:
            rows = rows[:args.max_n]
    texts = [r["text"] for r in rows]
    N = len(texts)
    perm = old["perm"] if old is not None else derangement(N, 0)
    device = torch.device(args.device)
    st = {"names": names, "rows": rows, "perm": perm, "ref": align.get("ref_model_name"), "U": {}, "latmean": {},
          "recv": {}, "cfg": {k: getattr(cfg, k) for k in ("latent_steps", "vision_codec_kl_temp", "vision_codec_kl_logit_clip")}}
    if old is not None:
        st["U"], st["latmean"] = dict(old["U"]), dict(old.get("latmean", {}))
    W = None
    bs = args.bs
    t0 = time.time()

    # 1) 1 つ目のモデルの U (後でもう一度読み込んで、受け手としての分を取る)
    order = [names[1], names[0]] if old is not None else [names[0], names[1], names[0]]
    for step, name in enumerate(order):
        print(f"\n[collect] ({step + 1}/3) {name} を読み込み ...", flush=True)
        M = ModelCtx(T, name, cfg, ckpt, device)
        if name not in st["U"]:
            Us, Ls = [], []
            for s in range(0, N, bs):
                U, lm = M.encode(texts[s:s + bs])
                Us.append(U.half()); Ls.append(lm.half())
                print(f"[collect]   {name} encode {min(s + bs, N)}/{N}  ({time.time() - t0:.0f}s)", flush=True)
            st["U"][name], st["latmean"][name] = torch.cat(Us), torch.cat(Ls)
        other = names[1] if name == names[0] else names[0]
        if other in st["U"] and name in st["U"] and name not in st["recv"]:
            if W is None:
                W, info = make_maps(st, align, args.align, args.refit_groups, args.ridge)
                st["align_used"], st["align_info"] = W, info
                print(f"[collect] 写像: {json.dumps(info, ensure_ascii=False)}", flush=True)
            st["recv"][name] = receiver(M, name, other, texts, st, W, bs, t0, T)
        M.close()
    os.makedirs(args.out, exist_ok=True)
    torch.save(st, os.path.join(args.out, "states.pt"))
    print(f"[collect] 保存: {os.path.join(args.out, 'states.pt')}  ({time.time() - t0:.0f}s)", flush=True)


def receiver(M, B, A, texts, st, W, bs, t0, T):
    """受け手 B について、教師と各条件の状態・KL を集める。"""
    N = len(texts)
    perm = st["perm"]
    U_A, U_B = st["U"][A].float(), st["U"][B].float()
    U_in = {
        "self": affine(affine(U_B, W[B]["out"]["W"], W[B]["out"]["b"]), W[B]["in"]["W"], W[B]["in"]["b"]),
        "cross": affine(affine(U_A, W[A]["out"]["W"], W[A]["out"]["b"]), W[B]["in"]["W"], W[B]["in"]["b"]),
        "cross_raw": U_A,
        "self_raw": U_B,
    }
    U_in["cross_shuf"] = U_in["cross"][perm]
    U_in["self_shuf"] = U_in["self"][perm]
    z_h, z_l, z_r = M.student(None)        # zero はどの文でも同じ入力なので 1 回だけ
    rec = {"teacher_h": [], "teacher_top1": []}
    for c in CONDS:
        rec[c] = {"h": [], "kl": [], "top1": [], "gate": [], "inj_ratio": []}
    for s in range(0, N, bs):
        sl = slice(s, min(s + bs, N))
        th, tl = M.teacher(texts[sl])
        rec["teacher_h"].append(th.half())
        rec["teacher_top1"] += tl.argmax(-1).tolist()
        for c in CONDS:
            if c == "zero":
                n_ = th.shape[0]
                h, l, rms = z_h.expand(n_, -1, -1).clone(), z_l.expand(n_, -1).clone(), z_r * n_
                gate = torch.zeros(n_)
            else:
                inj, gate = M.inject(U_in[c][sl])
                h, l, rms = M.student(inj)
                gate = gate.float().cpu()
            kl = [float(T._compute_kl_loss(student_logits=l[i:i + 1], teacher_logits=tl[i:i + 1],
                                           temp=float(st["cfg"]["vision_codec_kl_temp"]), mode="full",
                                           logit_clip=float(st["cfg"]["vision_codec_kl_logit_clip"]), topk=0))
                  for i in range(th.shape[0])]
            r = rec[c]
            r["h"].append(h.half()); r["kl"] += kl; r["top1"] += l.argmax(-1).tolist()
            r["gate"] += gate.tolist(); r["inj_ratio"] += rms
        print(f"[collect]   受け手 {B}: {sl.stop}/{N}  ({time.time() - t0:.0f}s)", flush=True)
    rec["teacher_h"] = torch.cat(rec["teacher_h"])
    for c in CONDS:
        rec[c]["h"] = torch.cat(rec[c]["h"])
    rec["sender"] = A
    return rec


# ============================================================================= analyze (CPU)
def pr(X):
    Xc = X.double() - X.double().mean(0)
    ev = torch.linalg.eigvalsh(Xc @ Xc.T).clamp_min(0)
    return (ev.sum() ** 2 / (ev ** 2).sum()).item() if ev.sum() > 0 else float("nan")


def linear_cka(X, Y):
    X = X.double() - X.double().mean(0); Y = Y.double() - Y.double().mean(0)
    Kx, Ky = X @ X.T, Y @ Y.T
    hs = (Kx * Ky).sum()
    return (hs / (Kx.norm() * Ky.norm()).clamp_min(1e-12)).item()


def pairing(X, Y):
    """X[i] と Y[i] がペア。各集合の平均を引いてからコサインで、X[i] に一番近い Y が Y[i] である割合など。"""
    Xc = X.double() - X.double().mean(0); Yc = Y.double() - Y.double().mean(0)
    Xn = Xc / Xc.norm(dim=1, keepdim=True).clamp_min(1e-12); Yn = Yc / Yc.norm(dim=1, keepdim=True).clamp_min(1e-12)
    C = Xn @ Yn.T
    n = len(X)
    top1 = (C.argmax(1) == torch.arange(n)).double().mean().item()
    rank = (C > C.diag()[:, None]).sum(1).double()            # 自分のペアより近い相手の数 (0 が最良)
    D = torch.cdist(X.double(), Y.double())
    off = D[~torch.eye(n, dtype=torch.bool)]
    return {"top1": top1, "chance": 1.0 / n, "median_rank": rank.median().item(), "pair_cos": C.diag().mean().item(),
            "nonpair_cos": C[~torch.eye(n, dtype=torch.bool)].mean().item(),
            "dist_ratio": (D.diag().mean() / off.mean()).item()}


def r2(P, Yt, per_text=False):
    """トークン単位の決定係数 1 − Σ(P−Y)² / Σ(Y−基準)²。
    per_text=False: 基準 = 全文・全トークンでの次元ごとの平均。
    per_text=True : 基準 = 各トークン位置での文の平均 (= どの文にも共通の部分)。文ごとの違いをどれだけ当てたかを見る。"""
    P, Y = P.double(), Yt.double()
    base = Y.mean(0, keepdim=True) if per_text else Y.reshape(-1, Y.shape[-1]).mean(0).view(1, 1, -1)
    return 1 - ((P - Y) ** 2).sum().item() / ((Y - base) ** 2).sum().item()


def flat(U, k=64, seed=1234):
    """トークン方向をランダム射影して平らにする (analyze_latent.tokproj と同じ考え方)。"""
    N, K, D = U.shape
    g = torch.Generator().manual_seed(seed + K)
    R = torch.randn(K, k, generator=g) / math.sqrt(k)
    return torch.einsum("nkd,kj->njd", U.float(), R).reshape(N, -1)


def analyze(args):
    st = torch.load(os.path.join(args.out, "states.pt"), map_location="cpu", weights_only=False)
    names, rows, perm = st["names"], st["rows"], st["perm"]
    groups = sorted({r["group"] for r in rows}, key=lambda g: ["heldout", "align", "train"].index(g) if g in ("heldout", "align", "train") else 9)
    gidx = {g: torch.tensor([i for i, r in enumerate(rows) if r["group"] == g]) for g in groups}
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if "align_used" in st:
        Wu = st["align_used"]
        A_ = lambda U, n, d: affine(U, Wu[n][d]["W"], Wu[n][d]["b"])
    else:
        align = ckpt["align"]
        A_ = lambda U, n, d: affine(U, align[d][n]["W"], align[d][n]["b"])
    rep = [f"# codec の変換能力  codec={args.ckpt}", f"モデル: {names}  基準 (ref): {st.get('ref')}",
           "文の数: " + "、".join(f"{g} {len(gidx[g])}" for g in groups),
           "heldout = 学習にもアライメントにも使っていない文、align = アライメントの当てはめに使った文、train = codec の学習に使った文"]
    info = st.get("align_info", {"mode": "ckpt"})
    rep.append(f"写像: {info.get('mode')}" + ("" if info.get("mode") == "ckpt" else
               f" (float64 で当てはめ直し。当てはめた文 = {info.get('fit_groups')} の {info.get('n_fit_texts')} 文、ridge = {info.get('ridge')}。heldout は当てはめに使っていない)"))
    for k, v in info.get("maps", {}).items():
        rep.append(f"  {k}: 相対誤差 (誤差 / 分散) 当てはめた文 {v['rel_mse_fit']:.3f}、それ以外 {v['rel_mse_heldout']:.3f}、特異値 {v['sv_min']:.3g}〜{v['sv_max']:.3g}")
    res = {"names": names, "groups": {g: len(v) for g, v in gidx.items()}, "univ": {}, "recv": {}, "align_info": info}
    figs = []

    # ---------------------------------------------------------------- ① 共通空間
    rep.append("\n## ① 共通空間: A の U を B の空間に写したもの (Transformed) と、B 自身の U (Target) の比較")
    rep.append("  R² = トークン単位の決定係数 (1 で完全一致、0 で平均を当てるのと同じ、負はそれより悪い)")
    rep.append("  R²文 = 基準を「各トークン位置での文の平均」にした R²。文ごとの違いをどれだけ当てたか (0 以下 = 文ごとの違いは伝わっていない)")
    rep.append("  top1 = Transformed の各文に一番近い Target が、同じ文のものである割合 (平均を引いてコサイン。偶然 = 1/文の数)")
    rep.append("  rank = 自分のペアより近い Target の数の中央値 (0 が最良)、cos 対/非対 = ペア / ペアでない組のコサインの平均")
    rep.append("  dist 比 = ペアの距離 / ペアでない組の距離 (1 未満ほど対応している)、CKA = 文どうしの位置関係の一致 (0〜1)")
    rep.append("  PR = 文の間のばらつきの有効次元数 (トークン平均)。Transformed だけ小さければ、変換で潰れている")
    for A, B in [(names[0], names[1]), (names[1], names[0]), (names[1], names[1]), (names[0], names[0])]:
        UA, UB = st["U"][A].float(), st["U"][B].float()
        if A == B:
            P = A_(A_(UA, A, "out"), B, "in")
            label = f"{A} → {B} (同じモデル。out → in の往復)"
        else:
            P = A_(A_(UA, A, "out"), B, "in")
            label = f"{A} → {B}"
        key = f"{A}->{B}"
        res["univ"][key] = {}
        rep.append(f"\n### {label}")
        rep.append(f"  {'group':<8} {'比較':<26} {'R²':>7} {'R²文':>7} {'top1':>6} {'偶然':>6} {'rank':>6} {'cos対':>6} {'cos非対':>7} {'dist比':>7} {'CKA':>6}  PR (比較元 / Target)")
        for g in groups:
            ii = gidx[g]
            for cname, Xs in (("Transformed vs Target", P), ("Source(変換なし) vs Target", UA)):
                if A == B and cname.startswith("Source"):
                    continue
                Xm, Ym = Xs[ii].mean(1), UB[ii].mean(1)
                pm = pairing(flat(Xs[ii]), flat(UB[ii]))
                row = {"r2": r2(Xs[ii], UB[ii]), "r2_text": r2(Xs[ii], UB[ii], per_text=True), **pm, "cka_mean": linear_cka(Xm, Ym), "cka_flat": linear_cka(flat(Xs[ii]), flat(UB[ii])),
                       "pr_src": pr(Xm), "pr_tgt": pr(Ym)}
                res["univ"][key].setdefault(g, {})[cname] = row
                rep.append(f"  {g:<8} {cname:<26} {row['r2']:>7.3f} {row['r2_text']:>7.3f} {row['top1']:>6.3f} {row['chance']:>6.3f} {row['median_rank']:>6.0f} "
                           f"{row['pair_cos']:>6.3f} {row['nonpair_cos']:>7.3f} {row['dist_ratio']:>7.3f} {row['cka_flat']:>6.3f}  "
                           f"{row['pr_src']:.1f} / {row['pr_tgt']:.1f}")
        if A != B:
            figs.append(plot_univ(UA, P, UB, gidx.get("heldout", gidx[groups[0]]), A, B, args.out))

    # ---------------------------------------------------------------- ③ 受け手の内部状態
    rep.append("\n## ③ 受け手の内部状態: 各条件の、最終層・最後のトークンの状態と次のトークンの分布を、教師 (文をテキストで読んだ状態) と比べる")
    rep.append("  KL = KL(教師 || 条件) (学習と同じ計算、温度 1)。cos = 教師とのコサイン、top1 = 次のトークンの最上位が教師と一致する割合")
    rep.append("  対応 top1 = 条件の各文に一番近い教師が同じ文のものである割合 (平均を引いてコサイン)。*_shuf は memory をくれた文の教師で数える")
    rep.append("  gate / 注入比 = gate の平均 / 注入 ÷ 白い画像 (RMS) の中央値。zero はどの文でも同じ入力なので、PR と対応 top1 は意味を持たない")
    for B, rec in st["recv"].items():
        A = rec["sender"]
        Th = rec["teacher_h"].float()
        L = Th.shape[1] - 1
        res["recv"][B] = {"sender": A}
        rep.append(f"\n### 受け手 {B} (送り手 A = {A})")
        rep.append(f"  {'group':<8} {'条件':<11} {'KL 中央値':>9} {'KL 平均':>8} {'cos':>6} {'top1一致':>8} {'対応top1':>8} {'偶然':>6} {'PR':>6} {'gate':>6} {'注入比':>6}")
        curves = {}
        for g in groups:
            ii = gidx[g]
            rep.append(f"  {g:<8} {'teacher':<11} {'-':>9} {'-':>8} {'-':>6} {'-':>8} {'-':>8} {'-':>6} {pr(Th[ii, L]):>6.1f}")
            for c in CONDS:
                if c not in rec:
                    continue
                r = rec[c]
                H = r["h"].float()
                kl = torch.tensor(r["kl"])[ii]
                cosv = torch.nn.functional.cosine_similarity(H[ii, L].double(), Th[ii, L].double(), dim=1)
                t1 = (torch.tensor(r["top1"])[ii] == torch.tensor(rec["teacher_top1"])[ii]).double().mean().item()
                tgt = Th[perm[ii], L] if c.endswith("_shuf") else Th[ii, L]   # shuf は memory をくれた文の教師と対応するか
                pm = pairing(H[ii, L], tgt)
                gate = torch.tensor(r["gate"])[ii].mean().item()
                ir = torch.tensor(r["inj_ratio"])[ii].median().item()
                row = {"kl_median": kl.median().item(), "kl_mean": kl.mean().item(), "cos": cosv.mean().item(), "top1_agree": t1,
                       "pair": pm, "pr": pr(H[ii, L]), "gate": gate, "inj_ratio": ir}
                res["recv"][B].setdefault(g, {})[c] = row
                rep.append(f"  {g:<8} {c:<11} {row['kl_median']:>9.3f} {row['kl_mean']:>8.3f} {row['cos']:>6.3f} {t1:>8.3f} "
                           f"{pm['top1']:>8.3f} {pm['chance']:>6.3f} {row['pr']:>6.1f} {gate:>6.3f} {ir:>6.2f}")
                if g == groups[0]:
                    # 文に共通の部分 (各集合の文の平均) を引いてからのコサイン = 文ごとの違いが教師と同じ向きか
                    Tt = Th[perm[ii]] if c.endswith("_shuf") else Th[ii]
                    Hc = H[ii].double() - H[ii].double().mean(0); Tc = Tt.double() - Tt.double().mean(0)
                    curves[c] = torch.nn.functional.cosine_similarity(Hc, Tc, dim=2).mean(0).tolist()
            for c, cs in (("self", "self_shuf"), ("cross", "cross_shuf")):
                k1 = torch.tensor(rec[c]["kl"])[ii]; k2 = torch.tensor(rec[cs]["kl"])[ii]
                H1 = rec[c]["h"].float()[ii, L]; H2 = rec[cs]["h"].float()[ii, L]
                c1 = torch.nn.functional.cosine_similarity(H1.double(), Th[ii, L].double(), dim=1)
                c2 = torch.nn.functional.cosine_similarity(H2.double(), Th[ii, L].double(), dim=1)
                own = {"kl_own_better": (k1 < k2).double().mean().item(), "cos_own_better": (c1 > c2).double().mean().item(),
                       "kl_diff_median": (k2 - k1).median().item()}
                res["recv"][B][g][f"{c}_vs_{cs}"] = own
                rep.append(f"  {g:<8} 中身の効果 {c} vs {cs}: 自分の文の注入のほうが教師に近い割合  KL で {own['kl_own_better']:.3f}、"
                           f"cos で {own['cos_own_better']:.3f}  (0.5 = 中身は効いていない)、KL の差の中央値 {own['kl_diff_median']:+.3f}")
        res["recv"][B]["layer_cos"] = curves
        figs.append(plot_recv(rec, gidx.get("heldout", gidx[groups[0]]), B, args.out))
        figs.append(plot_layers(curves, B, args.out))

    with open(os.path.join(args.out, "report.txt"), "w") as f:
        f.write("\n".join(rep) + "\n")
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\n".join(rep))
    print(f"\n[analyze] wrote {args.out}/report.txt, results.json, 図 {len([x for x in figs if x])} 枚")


# ----------------------------------------------------------------------------- 図
def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:
        return None


def _pca2(Xs):
    X = torch.cat(Xs).double()
    X = X - X.mean(0)
    U, S, V = torch.linalg.svd(X, full_matrices=False)
    C = X @ V[:2].T
    ratio = (S[:2] ** 2 / (S ** 2).sum()).tolist()
    out, s = [], 0
    for x in Xs:
        out.append(C[s:s + len(x)].numpy()); s += len(x)
    return out, ratio


def short(n):
    return n.split("/")[-1]


def plot_univ(UA, P, UB, ii, A, B, out, n_lines=25):
    plt = _plt()
    if plt is None:
        return None
    (cs, ct, cb), ratio = _pca2([UA[ii].mean(1), UB[ii].mean(1), P[ii].mean(1)])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i in range(min(n_lines, len(ii))):
        ax.plot([cb[i, 0], ct[i, 0]], [cb[i, 1], ct[i, 1]], color="#9aa", lw=0.5, alpha=0.6, zorder=1)
    ax.scatter(cs[:, 0], cs[:, 1], s=14, color="#b8352b", alpha=0.75, label=f"Source U ({short(A)})", zorder=2)
    ax.scatter(ct[:, 0], ct[:, 1], s=14, color="#8c8c8c", alpha=0.75, label=f"Target U ({short(B)})", zorder=2)
    ax.scatter(cb[:, 0], cb[:, 1], s=14, color="#5b7fc7", alpha=0.85, label="Transformed (A → B space)", zorder=3)
    ax.set_title(f"shared space (token mean), held-out texts  PC1+2 {100 * sum(ratio):.0f}%\n"
                 f"lines: transformed ↔ target of the same text (first {min(n_lines, len(ii))})", fontsize=9)
    ax.legend(fontsize=7, loc="best"); ax.grid(ls=":", lw=0.5)
    f = os.path.join(out, f"univ_{short(A)}_to_{short(B)}.png")
    fig.tight_layout(); fig.savefig(f, dpi=140); plt.close(fig)
    return f


def plot_recv(rec, ii, B, out, n_lines=25):
    plt = _plt()
    if plt is None:
        return None
    L = rec["teacher_h"].shape[1] - 1
    sets = [("teacher (text)", rec["teacher_h"][ii, L].float(), "#8c8c8c"),
            ("zero", rec["zero"]["h"][ii, L].float(), "#b8352b"),
            ("self (B→B)", rec["self"]["h"][ii, L].float(), "#2f9e57"),
            ("cross (A→B)", rec["cross"]["h"][ii, L].float(), "#5b7fc7")]
    C, ratio = _pca2([s[1] for s in sets])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ct, cb = C[0], C[3]
    for i in range(min(n_lines, len(ii))):
        ax.plot([cb[i, 0], ct[i, 0]], [cb[i, 1], ct[i, 1]], color="#9aa", lw=0.5, alpha=0.6, zorder=1)
    for (lab, _, col), c in zip(sets, C):
        ax.scatter(c[:, 0], c[:, 1], s=14, color=col, alpha=0.75, label=lab, zorder=2)
    ax.set_title(f"receiver {short(B)}: last-layer state at prompt end, held-out  PC1+2 {100 * sum(ratio):.0f}%\n"
                 f"lines: cross ↔ teacher of the same text (first {min(n_lines, len(ii))})", fontsize=9)
    ax.legend(fontsize=7); ax.grid(ls=":", lw=0.5)
    f = os.path.join(out, f"recv_{short(B)}.png")
    fig.tight_layout(); fig.savefig(f, dpi=140); plt.close(fig)
    return f


def plot_layers(curves, B, out):
    plt = _plt()
    if plt is None or not curves:
        return None
    cols = {"self": "#2f9e57", "self_shuf": "#9fd3ae", "self_raw": "#1b5e20", "cross": "#5b7fc7", "cross_raw": "#7a5bd1", "cross_shuf": "#e0782b", "zero": "#b8352b"}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for c, v in curves.items():
        ax.plot(range(len(v)), v, label=c, color=cols.get(c), lw=1.6)
    ax.set_xlabel("receiver layer"); ax.set_ylabel("mean cos (mean-removed)")
    ax.axhline(0, color="gray", lw=0.6, ls=":")
    ax.set_title(f"receiver {short(B)}: text-specific similarity to the text-reading state (held-out)\n"
                 "each set's mean over texts removed; *_shuf compared with the donor text's teacher", fontsize=9)
    ax.legend(fontsize=7); ax.grid(ls=":", lw=0.5)
    f = os.path.join(out, f"recv_layers_{short(B)}.png")
    fig.tight_layout(); fig.savefig(f, dpi=140); plt.close(fig)
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="マージ済みの codec (アライメント入り)")
    ap.add_argument("--texts", default="analysis/codec_transfer/texts.jsonl", help="anchor_usage.py の出力")
    ap.add_argument("--train_flags", default="", help="run_smol_qwen.sh の学習コマンドと同じ追加の引数 (ModelWrapper の設定を学習と揃える)")
    ap.add_argument("--stage", default="all", choices=["collect", "analyze", "all"])
    ap.add_argument("--device", default="cuda:0", help="CUDA_VISIBLE_DEVICES で GPU を 1 枚に絞ったうえで cuda:0")
    ap.add_argument("--bs", type=int, default=2, help="アライメントの U 集めと同じ 2 が既定")
    ap.add_argument("--max_n", type=int, default=0, help="動作確認用に文の数を絞る")
    ap.add_argument("--out", default="analysis/codec_transfer")
    ap.add_argument("--align", default="ckpt", choices=["ckpt", "refit64"], help="受け手に渡す写像")
    ap.add_argument("--refit_groups", default="align,train", help="refit64 で当てはめに使う文のグループ")
    ap.add_argument("--ridge", type=float, default=1e-3, help="refit64 の ridge の強さ (公開コードと同じ 1e-3 が既定)")
    ap.add_argument("--reuse_states", default="", help="前の states.pt の U を使い回す (rollout を省く)")
    args = ap.parse_args()
    if args.stage in ("collect", "all"):
        collect(args)
    if args.stage in ("analyze", "all"):
        analyze(args)


if __name__ == "__main__":
    main()
