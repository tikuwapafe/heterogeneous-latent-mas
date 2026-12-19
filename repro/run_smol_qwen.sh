#!/usr/bin/env bash
# Vision Wormhole 再現: 構成「P/R: SmolVLM2-2.2B, C/J: Qwen3-VL-2B」(論文 Table 1 の5列目)
#
#   STAGE=smoke  bash repro/run_smol_qwen.sh   # 各4問だけで全経路が動くか確認 (codec は短時間学習)
#   STAGE=train  bash repro/run_smol_qwen.sh   # 2モデル分の codec を学習 (論文設定: 400 step, rollout 1024)
#   STAGE=merge  bash repro/run_smol_qwen.sh   # codec をマージし、アフィン整列を ridge で fit
#   STAGE=eval   bash repro/run_smol_qwen.sh   # TextMAS と Vision Wormhole を評価
#   STAGE=all    bash repro/run_smol_qwen.sh   # train → merge → eval
#
# 主な環境変数:
#   GPU=0                       使う GPU 番号
#   TASKS=gsm8k,arc_easy,arc_challenge
#   MAX_SAMPLES=200             各タスクの先頭 N 問 (-1 で全問。全問は数日かかる)
#   METHODS=text_mas,vision_latent_mas_codec_new
#   TEMPERATURE=0.6 TOP_P=0.95  論文 v3 (B.3) の設定: sampling, temperature 0.6, top-p 0.95, seed 42
#                               (v1 では "greedy" と書かれていた。greedy で回すなら TEMPERATURE=0)
#   SEED=42
#   VW_TORCH_DTYPE=bf16         backbone の dtype (bf16 = 論文どおり / fp32 / fp16)。V100 は bf16 がエミュレーションで遅い
#   AGENT_DEVICES=cuda:0        2モデルを別 GPU に置く場合は GPU=0,1 AGENT_DEVICES=cuda:0,cuda:1
#   ANCHORS=data/vision_codec_anchor_text/mixed_cose_ocr_prm800k.jsonl  (弱教師版は ..._small.jsonl)
#   TAG=default                 出力ディレクトリ名の区別用
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAGE="${STAGE:-all}"
GPU="${GPU:-0}"
TASKS="${TASKS:-gsm8k,arc_easy,arc_challenge}"
MAX_SAMPLES="${MAX_SAMPLES:-200}"
METHODS="${METHODS:-text_mas,vision_latent_mas_codec_new}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.95}"
SEED="${SEED:-42}"
ANCHORS="${ANCHORS:-data/vision_codec_anchor_text/mixed_cose_ocr_prm800k.jsonl}"
TAG="${TAG:-default}"
export VW_TORCH_DTYPE="${VW_TORCH_DTYPE:-bf16}"
PYTHON="${PYTHON:-python}"

SMOL="HuggingFaceTB/SmolVLM2-2.2B-Instruct"
QWEN="Qwen/Qwen3-VL-2B-Thinking"
AGENTS="$SMOL,$QWEN"                                   # index 0 = SmolVLM2, 1 = Qwen3-VL
ROLE_MAP_DEFAULT='{"planner":0,"critic":1,"refiner":0,"judger":1}'
ROLE_MAP="${ROLE_MAP:-$ROLE_MAP_DEFAULT}"   # 0=SmolVLM2, 1=Qwen3-VL

# 論文の設定 (Appendix B.2)
TRAIN_STEPS="${TRAIN_STEPS:-400}"
LATENT_STEPS="${LATENT_STEPS:-1024}"

if [[ "$STAGE" == "smoke" ]]; then
  TAG="smoke_${VW_TORCH_DTYPE}"; MAX_SAMPLES=4; TRAIN_STEPS=10
  TASKS="${SMOKE_TASKS:-gsm8k}"
fi

CKPT_DIR="checkpoints/${CKPT_TAG:-$TAG}"   # 別 seed で評価だけやり直す時は CKPT_TAG=default
CODEC_SMOL="$CKPT_DIR/codec_smolvlm2_2b.pt"
CODEC_QWEN="$CKPT_DIR/codec_qwen3vl2b.pt"
CODEC_MERGED="$CKPT_DIR/codec_smolvlm2_qwen3vl2b_merged.pt"
OUT_DIR="repro_runs/$TAG"
mkdir -p "$CKPT_DIR" "$OUT_DIR/logs"
# codec は backbone の dtype ごとに別物なので、混ざらないように記録してチェックする
if [[ -f "$CKPT_DIR/DTYPE" && "$(cat "$CKPT_DIR/DTYPE")" != "$VW_TORCH_DTYPE" ]]; then
  echo "[error] $CKPT_DIR の codec は dtype=$(cat "$CKPT_DIR/DTYPE") で作られています (今は $VW_TORCH_DTYPE)。TAG を変えてください。" >&2
  exit 1
fi
echo "$VW_TORCH_DTYPE" > "$CKPT_DIR/DTYPE"

export CUDA_VISIBLE_DEVICES="$GPU"
export TOKENIZERS_PARALLELISM=false
echo "[config] GPU=$GPU dtype=$VW_TORCH_DTYPE tag=$TAG role_map=$ROLE_MAP"

# 論文 Table 4 の生成上限とバッチサイズ
max_tokens_for() {
  case "$1" in
    gsm8k|arc_easy|arc_challenge) echo 2048 ;;
    medqa|mbppplus|humanevalplus) echo 4096 ;;
    gpqa) echo 8192 ;;
    aime2024|aime2025) echo 20000 ;;
    *) echo "unknown task $1" >&2; exit 1 ;;
  esac
}
bs_for() {
  local t; t=$(max_tokens_for "$1")
  if (( t <= 2048 )); then echo 12; elif (( t <= 4096 )); then echo 8; else echo 4; fi
}

train_one() {
  local model="$1" out="$2"
  if [[ -f "$out" ]]; then echo "[train] skip (exists): $out"; return; fi
  echo "[train] $model -> $out  (steps=$TRAIN_STEPS, latent_steps=$LATENT_STEPS)"
  "$PYTHON" -u train_vision_latent_mas_codec_new.py \
    --model_name "$model" \
    --vision_codec_path "$out" \
    --vision_codec_partial_ckpt_path "${out%.pt}.partial.pt" \
    --vision_codec_anchor_texts_path "$ANCHORS" \
    --vision_codec_dim 512 \
    --vision_codec_tokens 1024 \
    --vision_codec_img_tokens 256 \
    --vision_codec_heads 8 \
    --vision_codec_layers 6 \
    --vision_codec_dropout 0.10 \
    --vision_codec_train_steps "$TRAIN_STEPS" \
    --vision_codec_train_batch_size 2 \
    --vision_codec_train_lr 2e-4 \
    --latent_steps "$LATENT_STEPS" \
    --vision_codec_skip_alignment_if_single 1 \
    --vision_codec_save_per_model 1 \
    2>&1 | tee "$OUT_DIR/logs/train_$(basename "${out%.pt}").log"
}

do_train() {
  train_one "$SMOL" "$CODEC_SMOL"
  train_one "$QWEN" "$CODEC_QWEN"
}

do_merge() {
  if [[ -f "$CODEC_MERGED" ]]; then echo "[merge] skip (exists): $CODEC_MERGED"; return; fi
  local max_anchors=300
  [[ "$STAGE" == "smoke" ]] && max_anchors=8
  echo "[merge] -> $CODEC_MERGED (ref=Qwen3-VL-2B)"
  "$PYTHON" -u merge_vision_codec_checkpoints.py \
    --codec_paths "$CODEC_QWEN" "$CODEC_SMOL" \
    --vision_codec_path "$CODEC_MERGED" \
    --agent_model_names "$QWEN,$SMOL" \
    --ref_model_name "$QWEN" \
    --vision_codec_anchor_texts_path "$ANCHORS" \
    --vision_codec_align_max_anchors "$max_anchors" \
    --vision_codec_align_batch_size 2 \
    --latent_steps "$LATENT_STEPS" \
    2>&1 | tee "$OUT_DIR/logs/merge.log"
}

run_one() {
  local task="$1" method="$2"
  local mnt bs run_dir
  mnt=$(max_tokens_for "$task"); bs=$(bs_for "$task")
  run_dir="$OUT_DIR/${method}_${task}"
  mkdir -p "$run_dir"
  local extra=()
  if [[ "$method" == "vision_latent_mas_codec_new" ]]; then
    extra+=(--vision_codec_path "$CODEC_MERGED"
            --vision_hier_comm_mode chained --vision_hier_join_agg concat
            --vision_codec_dummy_image_count 1 --vision_codec_dummy_image_size 224
            --vision_codec_decode_chunks 1)
  fi
  # OOM 時は論文と同じくバッチサイズを下げて再試行 (preds.jsonl から再開する)
  for try_bs in $bs 8 4 2 1; do
    (( try_bs > bs )) && continue
    echo "[eval] task=$task method=$method bs=$try_bs max_new_tokens=$mnt max_samples=$MAX_SAMPLES temp=$TEMPERATURE top_p=$TOP_P seed=$SEED"
    if "$PYTHON" -u run.py \
        --method "$method" --task "$task" --prompt sequential \
        --agent_model_names "$AGENTS" --role_model_map "$ROLE_MAP" \
        --agent_devices "${AGENT_DEVICES:-cuda:0}" \
        --max_new_tokens "$mnt" --generate_bs "$try_bs" \
        --max_samples "$MAX_SAMPLES" --split "${SPLIT:-test}" \
        --temperature "$TEMPERATURE" --top_p "$TOP_P" --seed "$SEED" \
        --latent_steps "$LATENT_STEPS" \
        --run_dir "$run_dir" \
        --save_preds_jsonl --preds_jsonl_path "$run_dir/preds.jsonl" --resume_preds_jsonl 1 \
        "${extra[@]}" \
        > "$run_dir/run_bs${try_bs}.log" 2>&1; then
      echo "[eval] done -> $run_dir"
      return 0
    fi
    if grep -q "out of memory\|OutOfMemoryError" "$run_dir/run_bs${try_bs}.log"; then
      echo "[eval] OOM at bs=$try_bs, retrying smaller"; continue
    fi
    echo "[eval] FAILED (non-OOM). see $run_dir/run_bs${try_bs}.log" >&2
    tail -n 30 "$run_dir/run_bs${try_bs}.log" >&2
    return 1
  done
  return 1
}

do_eval() {
  IFS=',' read -r -a task_arr <<< "$TASKS"
  IFS=',' read -r -a method_arr <<< "$METHODS"
  for task in "${task_arr[@]}"; do
    for method in "${method_arr[@]}"; do
      if [[ "$method" == "vision_latent_mas_codec_new" && ! -f "$CODEC_MERGED" ]]; then
        echo "[eval] merged codec missing: $CODEC_MERGED (run STAGE=train,merge first)" >&2; exit 1
      fi
      run_one "$task" "$method" || echo "[eval] continuing after failure: $task/$method"
    done
  done
  "$PYTHON" repro/compare.py "$OUT_DIR"
}

case "$STAGE" in
  smoke) do_train; do_merge; do_eval ;;
  train) do_train ;;
  merge) do_merge ;;
  eval)  do_eval ;;
  all)   do_train; do_merge; do_eval ;;
  *) echo "unknown STAGE=$STAGE" >&2; exit 1 ;;
esac
