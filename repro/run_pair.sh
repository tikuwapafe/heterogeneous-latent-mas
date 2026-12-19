#!/usr/bin/env bash
# Vision Wormhole: P/R は SmolVLM2-2.2B のまま、C/J の Qwen3-VL-Thinking のサイズを変える版。
# repro/run_smol_qwen.sh (2B 用、結果の出どころなので変更しない) をコピーして、次を変えた:
#   - QWEN_SIZE=4b|8b|2b で受け手を選ぶ。codec のファイル名にもサイズが入る
#   - SmolVLM2 の codec はモデルごとに独立に学習されるので、2B ペアのもの (SMOL_CODEC_SRC) をコピーして使う
#   - train_one に --seed "$TRAIN_SEED" を渡す (元のスクリプトは渡していなかった)
#   - マージを GPU 2 枚で並列にできる (MERGE_DEVICES=0,1。GPU=0,1 と組み合わせる)
#   - MEMLOG=1 で nvidia-smi の使用メモリを 5 秒ごとに記録する
#
#   QWEN_SIZE=4b TAG=q4b_s42 TRAIN_SEED=42 STAGE=train bash repro/run_pair.sh
#   QWEN_SIZE=4b TAG=q4b_s42 STAGE=merge GPU=0,1 MERGE_DEVICES=0,1 bash repro/run_pair.sh
#   STAGE=smoke  各4問だけで全経路が動くか確認 (Qwen の codec は 10 step)
#   STAGE=train / merge / eval / all  は元のスクリプトと同じ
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
#   TAG=default                 出力ディレクトリ名の区別用 (checkpoints/<TAG>/、repro_runs/<TAG>/)
#   QWEN_SIZE=4b                受け手の Qwen3-VL-Thinking のサイズ (2b / 4b / 8b)
#   TRAIN_SEED=42               codec 学習の seed (評価の SEED とは別)
#   SMOL_CODEC_SRC=checkpoints/bf16/codec_smolvlm2_2b.pt
#   MERGE_DEVICES=              マージの GPU (例: 0,1。空なら cuda:0 だけ)
#   MEMLOG=0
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
QWEN_SIZE="${QWEN_SIZE:-4b}"
case "$QWEN_SIZE" in
  2b) QWEN="Qwen/Qwen3-VL-2B-Thinking" ;;
  4b) QWEN="Qwen/Qwen3-VL-4B-Thinking" ;;
  8b) QWEN="Qwen/Qwen3-VL-8B-Thinking" ;;
  *) echo "QWEN_SIZE must be 2b|4b|8b" >&2; exit 1 ;;
esac
TRAIN_SEED="${TRAIN_SEED:-42}"
SMOL_CODEC_SRC="${SMOL_CODEC_SRC:-checkpoints/bf16/codec_smolvlm2_2b.pt}"
AGENTS="$SMOL,$QWEN"                                   # index 0 = SmolVLM2, 1 = Qwen3-VL
ROLE_MAP_DEFAULT='{"planner":0,"critic":1,"refiner":0,"judger":1}'
ROLE_MAP="${ROLE_MAP:-$ROLE_MAP_DEFAULT}"   # 0=SmolVLM2, 1=Qwen3-VL

# 論文の設定 (Appendix B.2)
TRAIN_STEPS="${TRAIN_STEPS:-400}"
LATENT_STEPS="${LATENT_STEPS:-1024}"

if [[ "$STAGE" == "smoke" ]]; then
  TAG="smoke_q${QWEN_SIZE}_${VW_TORCH_DTYPE}"; MAX_SAMPLES=4; TRAIN_STEPS=10
  TASKS="${SMOKE_TASKS:-gsm8k}"
fi

CKPT_DIR="checkpoints/${CKPT_TAG:-$TAG}"   # 別 seed で評価だけやり直す時は CKPT_TAG=default
CODEC_SMOL="$CKPT_DIR/codec_smolvlm2_2b.pt"
CODEC_QWEN="$CKPT_DIR/codec_qwen3vl${QWEN_SIZE}.pt"
CODEC_MERGED="$CKPT_DIR/codec_smolvlm2_qwen3vl${QWEN_SIZE}_merged.pt"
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
echo "[config] GPU=$GPU dtype=$VW_TORCH_DTYPE tag=$TAG role_map=$ROLE_MAP qwen=$QWEN train_seed=$TRAIN_SEED"
# 実行の設定を残す (どの codec をどの seed で作ったかを後から確かめるため)
echo "$(date '+%F %T') STAGE=$STAGE QWEN=$QWEN TRAIN_SEED=$TRAIN_SEED TRAIN_STEPS=$TRAIN_STEPS SMOL_CODEC_SRC=$SMOL_CODEC_SRC GPU=$GPU" >> "$CKPT_DIR/RUNS.txt"

if [[ "${MEMLOG:-0}" == "1" ]]; then
  nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv -l 5 \
    > "$OUT_DIR/logs/gpumem_${STAGE}_$(date +%m%d_%H%M).csv" 2>&1 &
  MEMLOG_PID=$!
  trap 'kill $MEMLOG_PID 2>/dev/null || true' EXIT
fi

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
    --seed "$TRAIN_SEED" \
    2>&1 | tee "$OUT_DIR/logs/train_$(basename "${out%.pt}").log"
  local rc=${PIPESTATUS[0]}
  if (( rc != 0 )); then echo "[train] FAILED (exit $rc): $model" >&2; exit "$rc"; fi
}

do_train() {
  # SmolVLM2 の codec は相手のモデルに依存しないので、2B ペアのものを使い回す (smoke でも同じ)
  if [[ ! -f "$CODEC_SMOL" ]]; then
    [[ -f "$SMOL_CODEC_SRC" ]] || { echo "[train] SmolVLM2 codec not found: $SMOL_CODEC_SRC" >&2; exit 1; }
    cp "$SMOL_CODEC_SRC" "$CODEC_SMOL"
    echo "[train] copied SmolVLM2 codec: $SMOL_CODEC_SRC -> $CODEC_SMOL ($(sha256sum "$CODEC_SMOL" | cut -c1-16))"
  fi
  train_one "$QWEN" "$CODEC_QWEN"
}

do_merge() {
  if [[ -f "$CODEC_MERGED" ]]; then echo "[merge] skip (exists): $CODEC_MERGED"; return; fi
  local max_anchors=300
  [[ "$STAGE" == "smoke" ]] && max_anchors=8
  echo "[merge] -> $CODEC_MERGED (ref=$QWEN)"
  local dev=()
  [[ -n "${MERGE_DEVICES:-}" ]] && dev=(--vision_codec_align_devices "$MERGE_DEVICES")
  "$PYTHON" -u merge_vision_codec_checkpoints.py \
    --codec_paths "$CODEC_QWEN" "$CODEC_SMOL" \
    --vision_codec_path "$CODEC_MERGED" \
    --agent_model_names "$QWEN,$SMOL" \
    --ref_model_name "$QWEN" \
    --vision_codec_anchor_texts_path "$ANCHORS" \
    --vision_codec_align_max_anchors "$max_anchors" \
    --vision_codec_align_batch_size "${ALIGN_BS:-2}" \
    --latent_steps "$LATENT_STEPS" \
    "${dev[@]}" \
    2>&1 | tee "$OUT_DIR/logs/merge.log"
  local rc=${PIPESTATUS[0]}
  if (( rc != 0 )); then echo "[merge] FAILED (exit $rc)" >&2; exit "$rc"; fi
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
  local tries=("$bs") b
  for b in 8 4 2 1; do (( b < bs )) && tries+=("$b"); done
  for try_bs in "${tries[@]}"; do
    echo "[eval] task=$task method=$method bs=$try_bs max_new_tokens=$mnt max_samples=$MAX_SAMPLES temp=$TEMPERATURE top_p=$TOP_P seed=$SEED"
    if "$PYTHON" -u run.py \
        --method "$method" --task "$task" --prompt sequential \
        --agent_model_names "$AGENTS" --role_model_map "$ROLE_MAP" \
        --agent_devices "${AGENT_DEVICES:-cuda:0}" \
        --max_new_tokens "$mnt" --generate_bs "$try_bs" \
        --max_samples "$MAX_SAMPLES" \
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
  "$PYTHON" repro/compare.py "$OUT_DIR" || echo "[eval] compare.py failed (VW だけの実行では text_mas がないため。評価自体は終わっている)"
}

case "$STAGE" in
  smoke) do_train; do_merge; do_eval ;;
  train) do_train ;;
  merge) do_merge ;;
  eval)  do_eval ;;
  all)   do_train; do_merge; do_eval ;;
  *) echo "unknown STAGE=$STAGE" >&2; exit 1 ;;
esac
