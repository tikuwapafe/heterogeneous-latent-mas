#!/usr/bin/env python3
"""問題文なしの judger に、ベクトル列を直接渡す (Qwen だけ、GSM8K)。

judger の user message の先頭に目印を置き、目印のトークンを N 個のベクトルに差し替えて生成する
(VW の画像の入口は使わない。入口の大きさの制約なしに「何を渡すか」だけを比べるため)。

    --stage emb      問題文の各トークンの入力埋め込み (0 層目)。テキストを渡すのと同等 (実装の確認用)
    --stage hidden   問題文の各トークンの最終層の hidden state (--layer で層を変えられる)。
                     VW の rollout と同じく _apply_latent_realignment を通す
                     (--latent_space_realign はオフなので、変換なしで大きさだけ入力の埋め込みに揃える)
    --stage rollout  保存済みの planner の rollout の潜在 (probe の senders.planner.latents、再整列済み)。
                     --rollout_steps で先頭の何 step を使うか (既定: 全部)
    --stage rollout_layer  保存済みの planner の rollout の途中の状態 (probe の senders.planner.layer_hidden、
                     step 0, 1, 2, 4, ..., 1023, 1024 の全層) のうち第 l 層を、--inject_at layer で同じ層に差し込む。
                     step 0 = プロンプトを読み終えた直後の最後のトークン、step s = s 番目の潜在を入力したときの状態。
                     --rollout_select で使う step を選ぶ (all / after0 = step 0 を除く / カンマ区切りの step 番号)
    --realign identity|lstsq  hidden・rollout の入力の空間への戻し方。identity は VW と同じ (変換なしで大きさだけ揃える)。
                     lstsq は LatentMAS の --latent_space_realign と同じ変換行列 (rollout では probe の hidden_raw にかけ直す)
    --inject_at input|layer  input: ベクトルを入力の位置 (0 層目) に入れる。
                     layer: activation patching。目印の位置には穴埋めのトークン (--filler) を入れ、
                     受け手の第 l 層 (--layer) の出力のその位置を、送り手の第 l 層の hidden state で書き換える
                     (最初の読み込み = prefill のときだけ)。--stage hidden、1 <= l < 層数 のときだけ使える。
                     再整列はかけない (同じ層どうしなので空間は同じ)
    --inject_at image  (12/3 追加) VW と同じく judger に白い画像を 1 枚入れ、その画像の位置 (0 層目) にベクトルを入れる。
                     白い画像の埋め込みは VW の _extract_dummy_image_tokens と同じく hidden_states[0] の画像の位置。
                     generate には VW と同じく inputs_embeds・attention_mask・image_grid_thw を渡し、pixel_values は渡さない
                     (DeepStack は通らず、位置は VW と同じ経路で決まる)。--stage emb / hidden / rollout で使える。
                     --image_size  白い画像の一辺 (224 = VW の既定で 64 枠、336 = 100、448 = 196、512 = 256)
                     --image_mode replace|add  枠の先頭 N 個を置き換える / 白い画像に足す (VW の注入と同じ足し方)
                     --add_rms_ratio r  (12/16 追加) add のとき、足す前に v 全体を 1 つの係数でスケールし、
                                  v の RMS を「足す先の白い画像の枠の RMS × r」に揃える (0 = スケールしない。
                                  VW の注入 ÷ 白い画像 ≈ 1.4)。トークンどうしの大きさの比は保つ
                     --image_fit error|truncate|resample  N が枠より多いとき: 止める / 先頭だけ使う /
                                  VW と同じ線形補間で枠の数に揃える (resample は N が少なくても枠の数に伸ばす)
    --slot_pos start|end  目印 (ベクトルを入れる場所) を judger の user message の先頭に置くか、末尾に置くか。
                     end にすると、ベクトルより後ろのトークンは assistant の書き出しだけになるので、
                     --inject_at layer で穴埋めのトークンの影響を受ける位置がほぼなくなる
    --debug_pos      (12/16 追加) 受け手の generate の最初の forward で、言語モデルに渡る position_ids と
                     rope_deltas を表示する (最初の 2 問)。画像の枠の位置が 2 次元か連番かを確かめる
    --cond self|shuf|zero   自分の問題 / 別の問題 (Sattolo の巡回置換、--shuffle_seed) / 何も渡さない

問題文の各トークンは、planner のプロンプト (VW と同じ prompts.py の文面、テキストのみ) を
1 回通したときの、問題文の部分のトークン。

出力: repro_runs/<TAG>/vision_latent_mas_codec_new_gsm8k/preds.jsonl (compare_preds.py がそのまま読める)。
途中から再開できる (済んだ問題は飛ばす)。

使い方 (リポジトリ直下で):
    CUDA_VISIBLE_DEVICES=0 python -u repro/noq_hidden.py --stage emb --cond self --tag noqH_test --n 2
"""
import argparse
import hashlib
import json
import os
import random
import sys
from itertools import islice
from typing import List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

MARKER = "LATENTSLOT7f3a9cQ"  # 記号で終わると後ろの改行と 1 つのトークンになるので、英数字だけにする
QWEN = "Qwen/Qwen3-VL-2B-Thinking"


def qkey(question: str) -> str:
    """VW の repro patch と同じキー (probe のファイル名)。"""
    return hashlib.sha1(question.encode("utf-8")).hexdigest()[:16]


def sattolo(n: int, seed: int) -> List[int]:
    """自分自身を選ばない巡回置換 (VW・TextMAS の shuf と同じ作り方)。"""
    perm = list(range(n))
    rng = random.Random(seed)
    for i in range(n - 1, 0, -1):
        j = rng.randrange(i)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def char_span_tokens(offsets: List[Tuple[int, int]], start: int, end: int) -> List[int]:
    """文字の範囲 [start, end) と重なるトークンの番号 (連続していることを確かめる)。"""
    idx = [i for i, (s, e) in enumerate(offsets) if e > s and s < end and e > start]
    if not idx:
        raise RuntimeError("no token overlaps the character span")
    if idx != list(range(idx[0], idx[-1] + 1)):
        raise RuntimeError("tokens overlapping the span are not contiguous")
    return idx


def select_steps(steps: List[int], spec: str) -> List[int]:
    """保存されている step の並び (steps) から、spec に当たるものの番号 (steps の中の位置) を返す。"""
    if spec == "all":
        return list(range(len(steps)))
    if spec == "after0":
        return [i for i, st in enumerate(steps) if st != 0]
    want = [int(x) for x in spec.split(",") if x.strip()]
    missing = [w for w in want if w not in steps]
    if missing:
        raise RuntimeError(f"steps {missing} are not saved (saved: {steps})")
    return [steps.index(w) for w in want]


def splice(embeds: torch.Tensor, span: List[int], vecs: Optional[torch.Tensor]) -> torch.Tensor:
    """embeds [L, H] の span のトークンを vecs [N, H] に置き換える (vecs が None なら取り除くだけ)。"""
    parts = [embeds[: span[0]]]
    if vecs is not None and vecs.shape[0] > 0:
        parts.append(vecs.to(device=embeds.device, dtype=embeds.dtype))
    parts.append(embeds[span[-1] + 1:])
    return torch.cat(parts, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["emb", "hidden", "rollout", "rollout_layer"])
    ap.add_argument("--rollout_select", default="all",
                    help="--stage rollout_layer で使う step: all / after0 / カンマ区切りの step 番号 (例: 0 や 0,1024)")
    ap.add_argument("--cond", required=True, choices=["self", "shuf", "zero"])
    ap.add_argument("--tag", required=True, help="出力先 repro_runs/<TAG>/")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--probe_dir", default="probe/qwenonly_s42_dump/gsm8k")
    ap.add_argument("--layer", type=int, default=-1, help="--stage hidden の層 (既定 -1 = 最終層)")
    ap.add_argument("--q_take", default="all", help="問題文のトークンの一部だけ使う: all / last:K / first:K (--stage emb・hidden)")
    ap.add_argument("--inject_at", default="input", choices=["input", "layer", "image"])
    ap.add_argument("--image_size", type=int, default=224, help="--inject_at image の白い画像の一辺")
    ap.add_argument("--image_mode", default="replace", choices=["replace", "add"])
    ap.add_argument("--image_fit", default="error", choices=["error", "truncate", "resample"])
    ap.add_argument("--add_rms_ratio", type=float, default=0.0,
                    help="--image_mode add で、v の RMS を白い画像の枠の RMS の何倍に揃えてから足すか (0 = そのまま)")
    ap.add_argument("--debug_pos", action="store_true",
                    help="受け手の generate の最初の forward の position_ids を表示する (最初の 2 問)")
    ap.add_argument("--slot_pos", default="start", choices=["start", "end"])
    ap.add_argument("--filler", default=".", help="--inject_at layer で目印の位置に入れる穴埋めのトークン")
    ap.add_argument("--realign", default="identity", choices=["identity", "lstsq"],
                    help="identity: VW と同じ (変換なしで大きさだけ揃える)。"
                         "lstsq: LatentMAS の --latent_space_realign と同じ、出力の空間から入力の空間への変換行列")
    ap.add_argument("--rollout_steps", type=int, default=0, help="--stage rollout で使う先頭の step 数 (0 = 全部)")
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shuffle_seed", type=int, default=0)
    args = ap.parse_args()
    if args.inject_at == "layer" and (args.stage not in ("hidden", "rollout_layer") or args.layer < 1):
        ap.error("--inject_at layer needs --stage hidden or rollout_layer, and --layer >= 1")
    if args.stage == "rollout_layer" and args.inject_at != "layer":
        ap.error("--stage rollout_layer needs --inject_at layer")
    if args.inject_at == "image" and args.stage not in ("emb", "hidden", "rollout"):
        ap.error("--inject_at image needs --stage emb, hidden or rollout")
    if args.add_rms_ratio > 0 and not (args.inject_at == "image" and args.image_mode == "add"):
        ap.error("--add_rms_ratio needs --inject_at image --image_mode add")

    from argparse import Namespace

    from transformers import set_seed

    from data import load_gsm8k
    from models import ModelWrapper
    from prompts import build_agent_message_sequential_latent_mas, build_judger_user_prompt_noq
    from utils import extract_answer_with_meta, normalize_answer

    set_seed(args.seed)
    out_dir = os.path.join(ROOT, "repro_runs", args.tag, "vision_latent_mas_codec_new_gsm8k")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "preds.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["question"] for l in f if l.strip()}
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=1)
    print(f"[noq-hidden] {vars(args)}  resume={len(done)}", flush=True)

    items = list(islice(load_gsm8k(split="test"), args.n))
    if len(items) != args.n:
        raise RuntimeError(f"loaded {len(items)} items, expected {args.n}")
    perm = sattolo(len(items), args.shuffle_seed)
    donor_of = {i: (perm[i] if args.cond == "shuf" else i) for i in range(len(items))}

    margs = Namespace(latent_space_realign=(args.realign == "lstsq"), use_second_HF_model=False,
                      model_name=QWEN, task="gsm8k")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = ModelWrapper(QWEN, device, use_vllm=False, args=margs)
    model, tok = wrapper.model, wrapper.tokenizer
    emb_layer = model.get_input_embeddings()

    # system message は VW の judger のログと同じ "You are a helpful assistant."
    # (VW のプロンプトは先頭のモデル名で決まり、その実行では Qwen 用の文ではなかった)
    pargs = Namespace(model_name="vw-run", task="gsm8k")

    @torch.no_grad()
    def question_vectors(question: str) -> torch.Tensor:
        """planner のプロンプトを通し、問題文の部分のトークンの埋め込み / hidden state を返す [N, H]。"""
        msgs = build_agent_message_sequential_latent_mas(
            role="planner", question=question, context="", method="vision_latent_mas_codec_new", args=pargs)
        prompt = wrapper.render_chat(msgs, add_generation_prompt=True)
        start = prompt.find(question)
        if start < 0:
            raise RuntimeError("question text not found in the planner prompt")
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        span = char_span_tokens(enc["offset_mapping"], start, start + len(question))
        if args.q_take != "all":
            _m, _k = args.q_take.split(":"); _k = int(_k)
            assert _m in ("last", "first") and _k >= 1, args.q_take
            span = list(span)[-_k:] if _m == "last" else list(span)[:_k]
        ids = torch.tensor([enc["input_ids"]], device=device)
        if args.stage == "emb":
            return emb_layer(ids)[0, span].float()
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True,
                    use_cache=False, return_dict=True)
        h = out.hidden_states[args.layer][0, span]
        if args.inject_at == "layer":
            return h.float()  # 同じ層に差し込むので、そのまま
        return wrapper._apply_latent_realignment(h, model).float()

    def rollout_vectors(question: str) -> torch.Tensor:
        rec = torch.load(os.path.join(ROOT, args.probe_dir, qkey(question) + ".pt"), map_location="cpu")
        if rec.get("question") != question:
            raise RuntimeError(f"probe question mismatch for key {qkey(question)}")
        sender = rec["senders"]["planner"]
        if args.realign == "identity":
            lat = sender["latents"].float()  # [T, H]、codec に入る直前 (VW と同じ再整列済み)
        else:
            # 再整列前の最終層の状態に、LatentMAS の変換行列をかけ直す
            raw = sender["hidden_raw"].to(device=device, dtype=model.dtype)
            lat = wrapper._apply_latent_realignment(raw, model).float().cpu()
        return lat[: args.rollout_steps] if args.rollout_steps > 0 else lat

    def rollout_layer_vectors(question: str) -> torch.Tensor:
        rec = torch.load(os.path.join(ROOT, args.probe_dir, qkey(question) + ".pt"), map_location="cpu")
        if rec.get("question") != question:
            raise RuntimeError(f"probe question mismatch for key {qkey(question)}")
        sender = rec["senders"]["planner"]
        steps, lh = list(sender["layer_steps"]), sender["layer_hidden"]  # [S, L+1, H]
        if args.layer >= lh.shape[1]:
            raise RuntimeError(f"--layer {args.layer} is out of range for layer_hidden {tuple(lh.shape)}")
        idx = select_steps(steps, args.rollout_select)
        return lh[idx, args.layer].float()

    def vectors_for(question: str) -> Optional[torch.Tensor]:
        if args.cond == "zero":
            return None
        if args.stage == "rollout":
            return rollout_vectors(question)
        if args.stage == "rollout_layer":
            return rollout_layer_vectors(question)
        return question_vectors(question)

    noq_text = build_judger_user_prompt_noq("latent", "gsm8k", "", pargs)
    judger_user = (MARKER + "\n" + noq_text) if args.slot_pos == "start" else (noq_text + "\n" + MARKER)
    judger_msgs = [{"role": "system", "content": "You are a helpful assistant."},
                   {"role": "user", "content": judger_user}]
    judger_prompt = wrapper.render_chat(judger_msgs, add_generation_prompt=True)
    m0 = judger_prompt.find(MARKER)
    jenc = tok(judger_prompt, add_special_tokens=False, return_offsets_mapping=True)
    mspan = char_span_tokens(jenc["offset_mapping"], m0, m0 + len(MARKER))
    jids = torch.tensor([jenc["input_ids"]], device=device)
    print("[noq-hidden] judger prompt (marker = vectors):\n" + judger_prompt, flush=True)
    print(f"[noq-hidden] marker tokens {mspan[0]}..{mspan[-1]}: {tok.decode(jids[0, mspan])!r}", flush=True)
    with torch.no_grad():
        base = emb_layer(jids)[0]  # [L, H]

    # --- (12/3 追加) --inject_at image: VW と同じく白い画像の位置に入れる ---
    img = None
    if args.inject_at == "image":
        import torch.nn.functional as F
        from PIL import Image
        from transformers import AutoProcessor

        proc = AutoProcessor.from_pretrained(QWEN)
        pad_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        white = Image.new("RGB", (args.image_size, args.image_size), (255, 255, 255))
        # VW の _messages_to_mm と同じ形: user の内容 = [画像, テキスト]。system は文字列のまま
        mm_msgs = [{"role": "system", "content": "You are a helpful assistant."},
                   {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": noq_text}]}]
        ichat = proc.apply_chat_template(mm_msgs, tokenize=False, add_generation_prompt=True)
        ienc = proc(text=[ichat], images=[white], return_tensors="pt")
        ienc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in ienc.items()}
        ipos = (ienc["input_ids"][0] == pad_id).nonzero().flatten().tolist()
        if not ipos:
            raise RuntimeError("no <|image_pad|> tokens in the judger prompt")
        with torch.no_grad():
            hs0 = model(**ienc, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states[0]
        img = {"pos": ipos, "base": hs0[0].detach(), "attn": ienc["attention_mask"],
               "thw": ienc["image_grid_thw"]}
        print(f"[noq-hidden] norm: white image slot mean {hs0[0, ipos].float().norm(dim=-1).mean():.3f} / "
              f"judger text emb mean {base.float().norm(dim=-1).mean():.3f}", flush=True)
        print("[noq-hidden] judger prompt (image = vectors):\n" + ichat.replace("<|image_pad|>" * len(ipos), f"<|image_pad|>×{len(ipos)}"), flush=True)
        print(f"[noq-hidden] image {args.image_size}px: {len(ipos)} slots at {ipos[0]}..{ipos[-1]}, "
              f"grid={ienc['image_grid_thw'].tolist()}, mode={args.image_mode}, fit={args.image_fit}", flush=True)

        def _resample(x: torch.Tensor, n: int) -> torch.Tensor:  # VW の _resample_tokens と同じ線形補間
            y = F.interpolate(x.float().t().unsqueeze(0), size=n, mode="linear", align_corners=False)
            return y[0].t().to(dtype=x.dtype)

        def image_embeds(vecs: Optional[torch.Tensor]) -> Tuple[torch.Tensor, int, dict]:
            e = img["base"].clone()
            if vecs is None:
                return e.unsqueeze(0), 0, {}  # 白い画像だけ (= このモードの zero)
            pos, P = img["pos"], len(img["pos"])
            v = vecs.to(device=e.device, dtype=e.dtype)
            if args.image_fit == "resample":
                v = _resample(v, P)
            elif v.shape[0] > P:
                if args.image_fit == "error":
                    raise RuntimeError(f"{v.shape[0]} vectors do not fit in {P} image slots "
                                       f"(use a larger --image_size or --image_fit truncate/resample)")
                v = v[:P]
            k = v.shape[0]
            info = {}
            if args.image_mode == "replace":
                e[pos[:k]] = v
            else:
                w = e[pos[:k]]
                w_rms = w.float().pow(2).mean().sqrt()
                v_rms0 = v.float().pow(2).mean().sqrt()
                if args.add_rms_ratio > 0:
                    # v 全体を 1 つの係数でスケール (トークンどうしの大きさの比は保つ)
                    v = (v.float() * (args.add_rms_ratio * w_rms / v_rms0)).to(dtype=e.dtype)
                info = {"white_rms": float(w_rms), "v_rms_raw": float(v_rms0),
                        "v_rms": float(v.float().pow(2).mean().sqrt())}
                e[pos[:k]] = w + v
            return e.unsqueeze(0), k, info

    # active が True の間 (= 受け手の generate の間) だけ書き換える。
    # 同じモデルを送り手の計算 (question_vectors) にも使うので、それ以外のときに書き換えてはいけない
    patch = {"pos0": None, "vecs": None, "active": False}
    if args.inject_at == "layer":
        filler_ids = tok(args.filler, add_special_tokens=False)["input_ids"]
        if len(filler_ids) != 1:
            raise RuntimeError(f"--filler must be a single token (got {filler_ids})")
        with torch.no_grad():
            filler_emb = emb_layer(torch.tensor([filler_ids], device=device))[0]  # [1, H]
        n_layers = None
        cands = [(name, mod) for name, mod in model.named_modules()
                 if isinstance(mod, torch.nn.ModuleList) and name.endswith("layers")
                 and "visual" not in name and "vision" not in name]
        with torch.no_grad():
            n_layers = len(model(input_ids=jids[:, :4], output_hidden_states=True, use_cache=False,
                                 return_dict=True).hidden_states) - 1
        cands = [(name, mod) for name, mod in cands if len(mod) == n_layers]
        if len(cands) != 1:
            raise RuntimeError(f"could not find the text decoder layers uniquely: {[c[0] for c in cands]}")
        if not (1 <= args.layer < n_layers):
            raise RuntimeError(f"--layer must be in [1, {n_layers - 1}] for patching")
        layer_name, layers = cands[0]
        print(f"[noq-hidden] patching the output of {layer_name}[{args.layer - 1}] "
              f"(= hidden_states[{args.layer}]), filler={args.filler!r}", flush=True)

        def _hook(module, inputs, output):
            hs = output[0] if isinstance(output, tuple) else output
            if not patch["active"] or patch["vecs"] is None or hs.shape[1] <= 1:  # 受け手の prefill のときだけ
                return output
            if hs.shape[1] < patch["pos0"] + patch["vecs"].shape[0]:
                raise RuntimeError(f"patch does not fit: seq {hs.shape[1]} < {patch['pos0']} + {patch['vecs'].shape[0]}")
            p0, v = patch["pos0"], patch["vecs"]
            hs[:, p0:p0 + v.shape[0]] = v.to(device=hs.device, dtype=hs.dtype)
            return output

        layers[args.layer - 1].register_forward_hook(_hook)

    holders = [m for m in (model, getattr(model, "model", None)) if m is not None and hasattr(m, "rope_deltas")]

    # --- (12/16 追加) --debug_pos: 言語モデルに渡る position_ids を、受け手の最初の forward (prefill) で捕まえる ---
    pos_log = {"want": False}
    if args.debug_pos:
        lm = getattr(getattr(model, "model", None), "language_model", None)
        if lm is None:
            c = [m for _n, m in model.named_modules() if type(m).__name__.endswith("TextModel")]
            lm = c[0] if len(c) == 1 else None
        if lm is None:
            raise RuntimeError("--debug_pos: could not find the text model")

        def _pos_hook(module, a_, kw):
            if not pos_log["want"]:
                return
            emb = kw.get("inputs_embeds")
            if emb is None or emb.shape[1] <= 1:
                return
            pos_log["want"] = False
            pid = kw.get("position_ids")
            pos_log["pid"] = None if pid is None else pid.detach().cpu()
            pos_log["seq"] = int(emb.shape[1])

        lm.register_forward_pre_hook(_pos_hook, with_kwargs=True)
        print(f"[noq-hidden] debug_pos: hooking {type(lm).__name__}", flush=True)

    def report_pos(i: int) -> None:
        rd = [getattr(m, "rope_deltas", None) for m in holders]
        print(f"[noq-hidden] #{i} rope_deltas = {[None if r is None else r.flatten().tolist() for r in rd]}", flush=True)
        if "pid" not in pos_log:
            print(f"[noq-hidden] #{i} position_ids: フックが呼ばれなかった (inputs_embeds が kwargs で渡っていない可能性)", flush=True)
            return
        pid = pos_log.pop("pid")
        if pid is None:
            print(f"[noq-hidden] #{i} position_ids = None (言語モデルの中で cache_position から作る = 1 次元の連番)", flush=True)
            return
        print(f"[noq-hidden] #{i} position_ids shape {tuple(pid.shape)}, seq {pos_log.get('seq')}", flush=True)
        rows = pid[:, 0] if pid.dim() == 3 else pid[:1]          # [行, L]
        if args.inject_at == "image":
            ip = img["pos"]
            seg = rows[:, ip]
            print(f"  画像の枠の先頭 8 個: {[r[:8].tolist() for r in seg]}", flush=True)
            print(f"  画像の枠の最後 4 個: {[r[-4:].tolist() for r in seg]}", flush=True)
            print(f"  画像の直前 2 個・直後 3 個: {rows[:, ip[0] - 2:ip[0]].tolist()} / "
                  f"{rows[:, ip[-1] + 1:ip[-1] + 4].tolist()}", flush=True)
            same = all(torch.equal(seg[0], seg[j]) for j in range(seg.shape[0]))
            consec = bool((seg[0][1:] - seg[0][:-1] == 1).all())
            print(f"  判定: {'1 次元の連番 (全行が同じで 1 ずつ増える)' if same and consec else '連番ではない (2 次元の位置の可能性)'}",
                  flush=True)
        else:
            print(f"  先頭 8 個: {[r[:8].tolist() for r in rows]}", flush=True)
    n_ok = 0
    with open(out_path, "a", encoding="utf-8") as fout:
        for i, item in enumerate(items):
            q = item["question"]
            if q in done:
                continue
            donor_q = items[donor_of[i]]["question"]
            vecs = vectors_for(donor_q)
            n_placed, add_info = None, {}
            if args.inject_at == "image":
                embeds, n_placed, add_info = image_embeds(vecs)
                patch["pos0"], patch["vecs"] = None, None
            elif args.inject_at == "layer" and vecs is not None:
                # 入力の位置には穴埋めのトークン、第 l 層の出力で送り手の状態に書き換える
                embeds = splice(base, mspan, filler_emb.expand(vecs.shape[0], -1)).unsqueeze(0)
                patch["pos0"], patch["vecs"] = mspan[0], vecs
            else:
                embeds = splice(base, mspan, vecs).unsqueeze(0)
                patch["pos0"], patch["vecs"] = None, None
            for m in holders:
                m.rope_deltas = None
            patch["active"] = True
            pos_log["want"] = args.debug_pos and i < 2
            try:
                gen_kw = dict(max_new_tokens=args.max_new_tokens, do_sample=args.temperature > 0,
                              temperature=args.temperature, top_p=args.top_p, pad_token_id=tok.pad_token_id)
                with torch.no_grad():
                    if args.inject_at == "image":
                        # VW の judger と同じ: inputs_embeds・attention_mask・image_grid_thw (pixel_values なし)
                        out = model.generate(inputs_embeds=embeds, attention_mask=img["attn"],
                                             image_grid_thw=img["thw"], **gen_kw)
                    else:
                        out = model.generate(
                            inputs_embeds=embeds, attention_mask=torch.ones(embeds.shape[:2], dtype=torch.long, device=device),
                            **gen_kw)
            finally:
                patch["active"], patch["pos0"], patch["vecs"] = False, None, None
            pos_log["want"] = False
            if args.debug_pos and i < 2:
                report_pos(i)
            text = tok.decode(out[0], skip_special_tokens=True)  # inputs_embeds だけを渡すと新しいトークンだけが返る
            pred_raw, _ = extract_answer_with_meta(text, "gsm8k")
            pred = normalize_answer(pred_raw)
            gold = str(item.get("gold", "")).strip()
            ok = bool(pred and gold and pred == gold)
            n_ok += ok
            rec = {"question": q, "gold": gold, "prediction": pred, "llm_resp": text, "ok": ok,
                   "stage": args.stage, "cond": args.cond, "inject_at": args.inject_at, "layer": args.layer, "q_take": args.q_take, "n_vectors": 0 if vecs is None else int(vecs.shape[0]),
                   "donor_key": qkey(donor_q), "problem_idx": i}
            if args.inject_at == "image":
                rec.update({"image_size": args.image_size, "image_slots": len(img["pos"]), "n_placed": n_placed,
                            "image_mode": args.image_mode, "image_fit": args.image_fit,
                            "add_rms_ratio": args.add_rms_ratio, **add_info})
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if i < 2:
                print(f"[noq-hidden] #{i} n_vectors={rec['n_vectors']} gold={gold} pred={pred}\n"
                      f"  response tail: {text[-300:]!r}", flush=True)
            print(f"[noq-hidden] {i + 1}/{len(items)} ok={ok} (この実行で {n_ok} 問正解)", flush=True)
    print("[noq-hidden] all done", flush=True)


if __name__ == "__main__":
    main()
