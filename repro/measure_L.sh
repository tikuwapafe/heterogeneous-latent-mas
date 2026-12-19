#!/bin/bash
# 使い方: bash repro/measure_L.sh <GPU> <モデル> <rollout の長さ> <run 名>
set -u
G=$1; M=$2; L=$3; R=$4
while [ ! -s checkpoints/$R/codec.pt ]; do sleep 60; done
sleep 30
TF="--vision_codec_anchor_texts_path data/vision_codec_anchor_text/gsm8k_train.jsonl \
--vision_codec_dim 512 --vision_codec_tokens 1024 --vision_codec_img_tokens 256 --vision_codec_heads 8 \
--vision_codec_layers 6 --vision_codec_dropout 0.10 --vision_codec_train_steps 400 \
--vision_codec_train_batch_size 2 --vision_codec_train_lr 2e-4 --latent_steps $L"
for spec in "analysis/task_texts.jsonl gsm8k gsmtest" "analysis/eval_texts_gsm8k_train.jsonl heldout gsmtrain"; do
  set -- $spec
  CUDA_VISIBLE_DEVICES=$G VW_PAD_FIX=1 python repro/inject_const.py steps --model $M \
    --ckpts "checkpoints/$R/steps/*.pt" --texts $1 --groups $2 \
    --train_flags "$TF" --out analysis/lat_${R}_$3
done
echo "[measure_L] done $R"
