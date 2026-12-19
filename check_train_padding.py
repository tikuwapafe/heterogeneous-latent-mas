"""codec の学習 (バッチ 2) が padding の影響を受けるかを、学習と同じ呼び出しで直接確かめる (GPU 1 枚、数分〜十数分)。

リポジトリの直下で:
  CUDA_VISIBLE_DEVICES=2 python check_train_padding.py --model Qwen/Qwen3-VL-2B-Thinking
  CUDA_VISIBLE_DEVICES=2 python check_train_padding.py --model HuggingFaceTB/SmolVLM2-2.2B-Instruct

長さの違う 2 文を組み、学習と同じ処理 (prepare_chat_batch → 教師の forward → last_pos = mask.sum - 1、
generate_latent_batch) をバッチ 2 で行ったものと、1 文ずつ行ったもの (正解) を比べる。
"""
import argparse
import json
import os
from types import SimpleNamespace

import torch

from models import ModelWrapper

ANCHOR_FILE = "data/vision_codec_anchor_text/mixed_cose_ocr_prm800k.jsonl"


def msgs(texts):
    return [[{"role": "system", "content": "You are a helpful assistant."},
             {"role": "user", "content": f"Message:\n{t}\n\nAcknowledge."}] for t in texts]


def rel(a, b):
    a = a.float(); b = b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item()


@torch.no_grad()
def teacher(w, texts, dev):
    _, ids, mask, _ = w.prepare_chat_batch(msgs(texts), add_generation_prompt=True)
    ids, mask = ids.to(dev), mask.to(dev)
    out = w._get_text_model()(input_ids=ids, attention_mask=mask, use_cache=True, output_hidden_states=True, return_dict=True)
    h = out.hidden_states[-1]
    B = ids.shape[0]
    if os.environ.get("VW_PAD_FIX", "") == "1":                 # 修正後の学習スクリプトと同じ計算
        m = (mask != 0).long(); last_pos = (m.shape[1] - 1 - m.flip(1).argmax(dim=1)).long()
    else:                                                       # 修正前の学習スクリプトと同じ計算
        last_pos = (mask.sum(dim=1) - 1).long()
    h_train = h[torch.arange(B, device=dev), last_pos, :]
    h_end = h[:, -1, :]                                         # 列の末尾 (左 padding なら本当の最後のトークン)
    return ids, mask, last_pos, h_train, h_end


@torch.no_grad()
def rollout(w, texts, dev, steps):
    _, ids, mask, _ = w.prepare_chat_batch(msgs(texts), add_generation_prompt=True)
    _, lat = w.generate_latent_batch(ids.to(dev), attention_mask=mask.to(dev), latent_steps=steps, return_latent_embeds=True)
    return lat.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1024, help="rollout のステップ数 (学習と同じ 1024)")
    a = ap.parse_args()
    os.environ.setdefault("VW_TORCH_DTYPE", "bf16")
    dev = torch.device("cuda:0")
    w = ModelWrapper(a.model, dev, use_vllm=False, args=SimpleNamespace(latent_space_realign=False))
    print(f"モデル {a.model}  padding_side = {w.tokenizer.padding_side}  dtype = {next(w.model.parameters()).dtype}  "
          f"VW_PAD_FIX = {os.environ.get('VW_PAD_FIX', '') or '未設定 (修正前の動作)'}")

    rows = [json.loads(l) for l in open(ANCHOR_FILE)]
    short = [r["text"] for r in rows if r.get("dataset", "").endswith("cos_e") and 150 <= len(r["text"]) <= 300][: a.pairs]
    long_ = [r["text"] for r in rows if "PRM800K" in r.get("dataset", "") and 800 <= len(r["text"]) <= 1500][: a.pairs]

    for k, (s, l) in enumerate(zip(short, long_)):
        print(f"\n===== 組 {k + 1}: 短い文 {len(s)} 文字 / 長い文 {len(l)} 文字 =====")
        ids, mask, last_pos, h_train, h_end = teacher(w, [s, l], dev)
        n_pad = int((mask[0] == 0).sum())
        tok = w.tokenizer.decode(ids[0, last_pos[0]:last_pos[0] + 1])
        print(f"  バッチ 2:短い文の左の padding {n_pad} トークン。学習の last_pos が指すトークン = {tok!r}"
              f"(位置 {int(last_pos[0])} / 列の長さ {ids.shape[1]})")
        for i, t in enumerate([s, l]):
            _, _, _, _, ref = teacher(w, [t], dev)               # 1 文ずつ:末尾が正解の教師
            name = "短い文" if i == 0 else "長い文"
            print(f"  教師の状態 {name}: 学習の位置と正解の差 {rel(h_train[i], ref[0]):.3f} (cos {cos(h_train[i], ref[0]):.3f}) / "
                  f"列の末尾と正解の差 {rel(h_end[i], ref[0]):.3f} (cos {cos(h_end[i], ref[0]):.3f})")
        lat2 = rollout(w, [s, l], dev, a.steps)
        for i, t in enumerate([s, l]):
            lat1 = rollout(w, [t], dev, a.steps)
            name = "短い文" if i == 0 else "長い文"
            d = [rel(lat2[i, j], lat1[0, j]) for j in (0, a.steps // 4, a.steps // 2, a.steps - 1)]
            print(f"  rollout {name}: バッチ 2 と 1 文ずつの差 (ステップ 0, {a.steps // 4}, {a.steps // 2}, {a.steps - 1}) = "
                  + ", ".join(f"{v:.3f}" for v in d) + f" / 全体の平均の差 {rel(lat2[i].mean(0), lat1[0].mean(0)):.3f}")


if __name__ == "__main__":
    main()
