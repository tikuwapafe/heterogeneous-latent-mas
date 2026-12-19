#!/bin/bash
# 使い方: bash merge_seeds_1202.sh <seed> <GPU2枚 例 0,1> [待つ PID]
cd ~/heterogeneous-latent-mas
unset ROLE_MAP SEED
S=$1; G=$2; W=$3
[[ -n "$W" ]] && while kill -0 "$W" 2>/dev/null; do sleep 60; done
QWEN=Qwen/Qwen3-VL-2B-Thinking
SMOL=HuggingFaceTB/SmolVLM2-2.2B-Instruct
ANCHORS=data/vision_codec_anchor_text/mixed_cose_ocr_prm800k.jsonl
CKPT=checkpoints/q2b_padfix_s$S; LOG=repro_runs/q2b_padfix_s$S/logs
echo "[merge] $(date '+%F %T') seed $S GPU $G"
CUDA_VISIBLE_DEVICES=$G VW_RIDGE_FP64=1 VW_ALIGN_U_SAVE=$CKPT/anchor_U.pt \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u merge_vision_codec_checkpoints.py \
  --codec_paths $CKPT/codec_qwen3vl2b.pt $CKPT/codec_smolvlm2_2b.pt \
  --vision_codec_path $CKPT/codec_smolvlm2_qwen3vl2b_merged.pt \
  --agent_model_names "$QWEN,$SMOL" \
  --ref_model_name "$QWEN" \
  --vision_codec_anchor_texts_path $ANCHORS \
  --vision_codec_align_max_anchors 300 --vision_codec_align_batch_size 1 --latent_steps 1024 \
  --vision_codec_align_devices 0,1 > $LOG/merge.log 2>&1
echo "[merge] $(date '+%F %T') seed $S exit $?"
