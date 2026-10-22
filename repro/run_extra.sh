#!/usr/bin/env bash
# 追加実験 1・2 (run.py を直接呼ぶ。引数は run_smol_qwen.sh の run_one と、単体ベースラインの実行コマンドに合わせた)
#
# 実験 1: GSM8K の生成上限を上げて、打ち切りが VW の上積みの原因かを確かめる (Qwen3-VL-2B)
#   bash repro/run_extra.sh budget single <GPU> [生成上限=4096]   # Qwen 単体
#   bash repro/run_extra.sh budget zero   <GPU> [生成上限=4096]   # 注入なし (judger のみ)
#   bash repro/run_extra.sh budget self   <GPU> [生成上限=4096]   # 元の VW と同じ入力 (dump 済みの memory、judger のみ)
#   bash repro/run_extra.sh budget textmas <GPU> [生成上限=4096]  # TextMAS (SmolVLM2 + Qwen3-VL-2B)。
#        TextMAS では生成上限が judger だけでなく planner・critic・refiner にもかかる (論文の Task cap と同じ扱い)
#
# 実験 2: 大きい Qwen3-VL-Thinking の単体で、考え終われた割合を測る (codec 不要)
#   bash repro/run_extra.sh size 4b gsm8k    <GPU>
#   bash repro/run_extra.sh size 8b mbppplus <GPU>
#   生成上限はタスクの既定 (gsm8k 2048 / mbppplus 4096。2B の結果と同じ条件)
#
# 共通: 問題数は N=200 (環境変数で変更可)、temperature 0.6、top-p 0.95、seed 42。
#       OOM のときはバッチサイズを下げて preds.jsonl から再開する。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export VW_TORCH_DTYPE="${VW_TORCH_DTYPE:-bf16}"
export TOKENIZERS_PARALLELISM=false
PYTHON="${PYTHON:-python}"
N="${N:-200}"
SMOL="HuggingFaceTB/SmolVLM2-2.2B-Instruct"
QWEN2B="Qwen/Qwen3-VL-2B-Thinking"
unset VW_ZERO_INJECT VW_MEM_DUMP_DIR VW_DUMP_ONLY VW_MEM_LOAD_DIR VW_MEM_SHUFFLE_SEED VW_INJECT_SCALE VW_GATE_LOG

task_default_mnt() {
  case "$1" in
    gsm8k|arc_easy|arc_challenge) echo 2048 ;;
    medqa|mbppplus|humanevalplus) echo 4096 ;;
    *) echo "unknown task $1" >&2; exit 1 ;;
  esac
}

# run_with_retry <run_dir> <最初のバッチサイズ> <run.py の引数...>
run_with_retry() {
  local run_dir="$1" bs0="$2"; shift 2
  mkdir -p "$run_dir"
  local tries=("$bs0") b
  for b in 8 4 2 1; do (( b < bs0 )) && tries+=("$b"); done
  for bs in "${tries[@]}"; do
    echo "[extra] $(date '+%F %T') start bs=$bs -> $run_dir"
    if "$PYTHON" -u run.py "$@" --generate_bs "$bs" --max_samples "$N" \
        --temperature 0.6 --top_p 0.95 --seed 42 \
        --run_dir "$run_dir" --save_preds_jsonl --preds_jsonl_path "$run_dir/preds.jsonl" --resume_preds_jsonl 1 \
        > "$run_dir/run_bs${bs}.log" 2>&1; then
      echo "[extra] $(date '+%F %T') done -> $run_dir"; return 0
    fi
    if grep -q "out of memory\|OutOfMemoryError" "$run_dir/run_bs${bs}.log"; then
      echo "[extra] OOM at bs=$bs, retrying smaller"; continue
    fi
    echo "[extra] FAILED (non-OOM). see $run_dir/run_bs${bs}.log" >&2
    tail -n 30 "$run_dir/run_bs${bs}.log" >&2
    return 1
  done
  return 1
}

mode="${1:?budget|size}"
case "$mode" in
  budget)
    cond="${2:?single|zero|self}"; gpu="${3:?GPU}"; mnt="${4:-4096}"
    export CUDA_VISIBLE_DEVICES="$gpu"
    out="repro_runs/budget${mnt}"
    case "$cond" in
      single)
        run_with_retry "$out/qwen_single_gsm8k" 4 \
          --method baseline --model_name "$QWEN2B" --task gsm8k --max_new_tokens "$mnt" ;;
      zero|self)
        codec="checkpoints/bf16/codec_smolvlm2_qwen3vl2b_merged.pt"
        [[ -f "$codec" ]] || { echo "codec not found: $codec" >&2; exit 1; }
        run_dir="$out/abl_${cond/self/s42_self}_gsm8k"
        if [[ "$cond" == "zero" ]]; then
          export VW_ZERO_INJECT=1
        else
          mem="$ROOT/mem/abl_s42_gsm8k"
          [[ -f "$mem/manifest.jsonl" ]] || { echo "dump not found: $mem" >&2; exit 1; }
          export VW_MEM_LOAD_DIR="$mem"
        fi
        mkdir -p "$run_dir"
        export VW_GATE_LOG="$ROOT/$run_dir/gate_gsm8k.jsonl"
        run_with_retry "$run_dir" 12 \
          --method vision_latent_mas_codec_new --task gsm8k --prompt sequential \
          --agent_model_names "$SMOL,$QWEN2B" --role_model_map '{"planner":0,"critic":1,"refiner":0,"judger":1}' \
          --agent_devices cuda:0 --max_new_tokens "$mnt" --latent_steps 1024 \
          --vision_codec_path "$codec" \
          --vision_hier_comm_mode chained --vision_hier_join_agg concat \
          --vision_codec_dummy_image_count 1 --vision_codec_dummy_image_size 224 \
          --vision_codec_decode_chunks 1 ;;
      textmas)
        run_with_retry "$out/text_mas_gsm8k" 8 \
          --method text_mas --task gsm8k --prompt sequential \
          --agent_model_names "$SMOL,$QWEN2B" --role_model_map '{"planner":0,"critic":1,"refiner":0,"judger":1}' \
          --agent_devices cuda:0 --max_new_tokens "$mnt" --latent_steps 1024 ;;
      *) echo "cond must be single|zero|self|textmas" >&2; exit 1 ;;
    esac ;;
  size)
    size="${2:?4b|8b}"; task="${3:?task}"; gpu="${4:?GPU}"
    case "$size" in
      4b) model="Qwen/Qwen3-VL-4B-Thinking" ;;
      8b) model="Qwen/Qwen3-VL-8B-Thinking" ;;
      *) echo "size must be 4b|8b" >&2; exit 1 ;;
    esac
    export CUDA_VISIBLE_DEVICES="$gpu"
    run_with_retry "repro_runs/baseline/qwen${size}_${task}" 4 \
      --method baseline --model_name "$model" --task "$task" --max_new_tokens "$(task_default_mnt "$task")" ;;
  *) echo "mode must be budget|size" >&2; exit 1 ;;
esac
