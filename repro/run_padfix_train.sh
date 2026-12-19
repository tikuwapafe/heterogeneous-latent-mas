#!/usr/bin/env bash
# padding を直した codec の学習 → float64 のマージ → codec の変換能力の評価 (padding なし) を続けて行う。
# 学習の引数は repro/run_pair.sh の train_one と同じ (seed 42、400 step、バッチ 2)。違いは VW_PAD_FIX=1 だけ。
#
# 使い方 (リポジトリの直下、tmux の中で):
#   GPU_SMOL=0 GPU_QWEN=1 bash repro/run_padfix_train.sh 2>&1 | tee repro_runs/bf16_padfix_run.log
# 途中で止まっても、できたファイルは飛ばして続きから再開する。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GPU_SMOL="${GPU_SMOL:-0}"
GPU_QWEN="${GPU_QWEN:-1}"
TAG="${TAG:-bf16_padfix}"
SEED="${TRAIN_SEED:-42}"
DO_EVAL="${DO_EVAL:-1}"
PYTHON="${PYTHON:-python}"
ANCHORS="data/vision_codec_anchor_text/mixed_cose_ocr_prm800k.jsonl"
SMOL="HuggingFaceTB/SmolVLM2-2.2B-Instruct"
QWEN="Qwen/Qwen3-VL-2B-Thinking"

export VW_TORCH_DTYPE=bf16
export VW_PAD_FIX=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CKPT="checkpoints/$TAG"
LOG="repro_runs/$TAG/logs"
CODEC_SMOL="$CKPT/codec_smolvlm2_2b.pt"
CODEC_QWEN="$CKPT/codec_qwen3vl2b.pt"
MERGED="$CKPT/codec_smolvlm2_qwen3vl2b_merged.pt"
mkdir -p "$CKPT" "$LOG"

# --- 修正が当たっているか確かめる (当たっていなければ止める)
grep -q "VW_PAD_FIX" models.py || { echo "[error] models.py に padding の修正がない (python apply_pad_fix.py)" >&2; exit 1; }
grep -q "_vw_last_pos" train_vision_latent_mas_codec_new.py || { echo "[error] 学習スクリプトに修正がない" >&2; exit 1; }
grep -q "VW_RIDGE_FP64" train_vision_latent_mas_codec_new.py || { echo "[error] _ridge_fit の float64 の修正がない" >&2; exit 1; }
if [[ -f "$CKPT/DTYPE" && "$(cat "$CKPT/DTYPE")" != "$VW_TORCH_DTYPE" ]]; then echo "[error] $CKPT の dtype が違う" >&2; exit 1; fi
echo "$VW_TORCH_DTYPE" > "$CKPT/DTYPE"
{
  echo "$(date '+%F %T') padfix: TAG=$TAG SEED=$SEED GPU_SMOL=$GPU_SMOL GPU_QWEN=$GPU_QWEN VW_PAD_FIX=1 VW_RIDGE_FP64=1"
  sha256sum models.py train_vision_latent_mas_codec_new.py merge_vision_codec_checkpoints.py
} >> "$CKPT/RUNS.txt"

TRAIN_ARGS=(
  --vision_codec_anchor_texts_path "$ANCHORS"
  --vision_codec_dim 512 --vision_codec_tokens 1024 --vision_codec_img_tokens 256
  --vision_codec_heads 8 --vision_codec_layers 6 --vision_codec_dropout 0.10
  --vision_codec_train_steps 400 --vision_codec_train_batch_size 2 --vision_codec_train_lr 2e-4
  --latent_steps 1024 --vision_codec_skip_alignment_if_single 1 --vision_codec_save_per_model 1
  --seed "$SEED"
)

train_one() {  # $1=GPU $2=model $3=out
  local gpu="$1" model="$2" out="$3"
  if [[ -f "$out" ]]; then echo "[train] skip (exists): $out"; return 0; fi
  echo "[train] $(date '+%F %T') $model -> $out (GPU $gpu)"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -u train_vision_latent_mas_codec_new.py \
    --model_name "$model" --vision_codec_path "$out" --vision_codec_partial_ckpt_path "${out%.pt}.partial.pt" \
    "${TRAIN_ARGS[@]}" > "$LOG/train_$(basename "${out%.pt}").log" 2>&1
}

# --- 1. 学習 (2 モデルを並行)
train_one "$GPU_SMOL" "$SMOL" "$CODEC_SMOL" & P1=$!
train_one "$GPU_QWEN" "$QWEN" "$CODEC_QWEN" & P2=$!
RC=0
wait $P1 || { echo "[train] FAILED: SmolVLM2 (log: $LOG/train_codec_smolvlm2_2b.log)" >&2; RC=1; }
wait $P2 || { echo "[train] FAILED: Qwen (log: $LOG/train_codec_qwen3vl2b.log)" >&2; RC=1; }
(( RC == 0 )) || exit 1
echo "[train] $(date '+%F %T') done"

# --- 2. float64 のマージ (U も保存)
if [[ -f "$MERGED" ]]; then
  echo "[merge] skip (exists): $MERGED"
else
  echo "[merge] $(date '+%F %T') -> $MERGED"
  CUDA_VISIBLE_DEVICES="$GPU_SMOL,$GPU_QWEN" VW_RIDGE_FP64=1 VW_ALIGN_U_SAVE="$CKPT/anchor_U.pt" \
  "$PYTHON" -u merge_vision_codec_checkpoints.py \
    --codec_paths "$CODEC_QWEN" "$CODEC_SMOL" \
    --vision_codec_path "$MERGED" \
    --agent_model_names "$QWEN,$SMOL" \
    --ref_model_name "$QWEN" \
    --vision_codec_anchor_texts_path "$ANCHORS" \
    --vision_codec_align_max_anchors 300 --vision_codec_align_batch_size "${ALIGN_BS:-1}" --latent_steps 1024 \
    --vision_codec_align_devices 0,1 > "$LOG/merge.log" 2>&1 \
    || { echo "[merge] FAILED (log: $LOG/merge.log)" >&2; exit 1; }
  echo "[merge] $(date '+%F %T') done"
fi

# --- 3. codec の変換能力の評価 (padding なし。古い codec の結果 analysis/codec_transfer_bs1/ と比べる)
if [[ "$DO_EVAL" == "1" ]]; then
  OUT="analysis/codec_transfer_padfix"
  TF="--vision_codec_anchor_texts_path $ANCHORS --vision_codec_dim 512 --vision_codec_tokens 1024 --vision_codec_img_tokens 256 --vision_codec_heads 8 --vision_codec_layers 6 --vision_codec_dropout 0.10 --vision_codec_train_steps 400 --vision_codec_train_batch_size 2 --vision_codec_train_lr 2e-4 --latent_steps 1024"
  echo "[eval] $(date '+%F %T') -> $OUT"
  CUDA_VISIBLE_DEVICES="$GPU_SMOL" "$PYTHON" -u repro/codec_transfer.py --ckpt "$MERGED" \
    --texts analysis/codec_transfer/texts.jsonl --train_flags "$TF" --bs 1 --align ckpt --out "$OUT" \
    > "$LOG/codec_transfer.log" 2>&1 || { echo "[eval] FAILED (log: $LOG/codec_transfer.log)" >&2; exit 1; }
  echo "[eval] $(date '+%F %T') done: $OUT/report.txt"
fi
echo "[all] $(date '+%F %T') finished"
