#!/bin/bash
# 使い方: bash repro/train_vwlat.sh <GPU> <モデル> <dump の PREFIX> <run 名>
set -u
G=$1; M=$2; P=$3; R=$4
LOG=repro_runs/ablation_logs/${P}_dump.log
echo "[wait] $LOG の dump の終了を待つ"
until grep -q "end   tag=${P}_s42_dump" $LOG 2>/dev/null; do sleep 120; done
grep "end   tag=${P}_s42_dump" $LOG
mkdir -p checkpoints/$R/steps repro_runs/$R/logs
env CUDA_VISIBLE_DEVICES=$G VW_PAD_FIX=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  VW_TRAIN_LATENTS_DIR=probe/${P}_s42_dump/gsm8k VW_TRAIN_LATENTS_ROLE=planner \
  VW_TRAIN_LATENTS_EXCLUDE=analysis/eval_texts_gsm8k_train.jsonl \
  VW_SAVE_EVERY=${SAVE_EVERY:-100} VW_SAVE_DIR=checkpoints/$R/steps \
  python -u train_vision_latent_mas_codec_new.py --model_name $M \
  --vision_codec_path checkpoints/$R/codec.pt --vision_codec_partial_ckpt_path checkpoints/$R/codec.partial.pt \
  --vision_codec_anchor_texts_path data/vision_codec_anchor_text/gsm8k_train.jsonl \
  --vision_codec_dim 512 --vision_codec_tokens 1024 --vision_codec_img_tokens 256 \
  --vision_codec_heads 8 --vision_codec_layers 6 --vision_codec_dropout 0.10 \
  --vision_codec_train_steps ${STEPS:-400} --vision_codec_train_batch_size 2 --vision_codec_train_lr 2e-4 \
  --latent_steps 16 --vision_codec_skip_alignment_if_single 1 --vision_codec_save_per_model 1 --seed 42 \
  2>&1 | tee repro_runs/$R/logs/train.log
