#!/usr/bin/env bash
# Ablation (zero / self / shuffle / scale) for P/R: SmolVLM2-2.2B, C/J: Qwen3-VL-2B.
# repro/run_smol_qwen.sh (STAGE=eval) に環境変数を渡して呼ぶだけのラッパー。
#
#   bash repro/run_ablation.sh <codec seed: 42|7> <task> <GPU> [問題数=200]
#
#   1 回の呼び出しで、次を順番に実行する (同じ GPU 上で):
#     dump  : 前段だけ回して judger 用の memory を保存 (VW_DUMP_ONLY。精度は無意味)
#     self  : 自分の memory で judger だけ回す
#     shuf  : 別の問題の memory で judger だけ回す (VW_MEM_SHUFFLE_SEED=0)
#     zero  : 注入なしで judger だけ回す (codec に依存しないので seed 42 の時だけ)
#     scale : SCALE=<x> を指定した時だけ、self と同じ memory で注入を x 倍
#     shufscale : SCALE=<x> を指定した時だけ、shuf と同じ memory で注入を x 倍
#
# 環境変数:
#   PAIR=2b            受け手の Qwen3-VL のサイズ。2b は run_smol_qwen.sh、4b / 8b は run_pair.sh を使う
#   CKPT_S42           seed 42 の codec の CKPT_TAG (checkpoints/<これ>/)。既定: 2b は bf16、4b は q4b_s42
#   CKPT_S7            seed 7 の codec の CKPT_TAG。既定: 2b はなし (要指定)、4b は q4b_s7
#   PREFIX             出力名の接頭辞。既定: 2b は abl、4b は abl4b (動作確認は PREFIX=abltest など)
#   SCALE=             例: SCALE=0.25
#   PROBE=1            分析用の潜在情報を probe/<TAG>/<task>/<key>.pt に保存する (VW_PROBE_DIR)。生成結果は変わらない
#   PROBE_ONLY=1       judger の生成を省き、内部状態の保存だけ行う (dump 以外)。生成結果が既にある条件の取り直し用。
#                      この場合の preds.jsonl は空の回答なので、精度は既存の実行のものを使う
#   ONLY=              例: ONLY=self,shuf  (指定した条件だけ回す。dump 済みの時など)
#                      条件名: dump self shuf zero scale shufscale
#
# 出力:
#   memory : mem/<PREFIX>_s<seed>_<task>/
#   結果   : repro_runs/<PREFIX>_s<seed>_<cond>/vision_latent_mas_codec_new_<task>/preds.jsonl
#            (zero は repro_runs/<PREFIX>_zero/...)
#   gate   : repro_runs/<上と同じ TAG>/gate_<task>.jsonl
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

seed="${1:?codec seed (42|7)}"; task="${2:?task}"; gpu="${3:?GPU}"; n="${4:-200}"
# ペア: 2b は従来どおり run_smol_qwen.sh、4b / 8b は run_pair.sh (QWEN_SIZE) を使う
PAIR="${PAIR:-2b}"
case "$PAIR" in
  2b)    script="repro/run_smol_qwen.sh"; def42="bf16";       def7="";             defpre="abl" ;;
  4b|8b) script="repro/run_pair.sh";      def42="q${PAIR}_s42"; def7="q${PAIR}_s7"; defpre="abl${PAIR}" ;;
  *)     echo "PAIR must be 2b|4b|8b" >&2; exit 1 ;;
esac
merged="codec_smolvlm2_qwen3vl${PAIR}_merged.pt"
pre="${PREFIX:-$defpre}"
case "$seed" in
  42) ckpt="${CKPT_S42:-$def42}" ;;
  7)  ckpt="${CKPT_S7:-$def7}"
      [[ -n "$ckpt" ]] || { echo "CKPT_S7 (seed 7 の codec の CKPT_TAG) を指定してください" >&2; exit 1; } ;;
  *)  echo "seed must be 42 or 7" >&2; exit 1 ;;
esac
if [[ ! -f "checkpoints/$ckpt/$merged" ]]; then
  echo "[ablation] codec が見つかりません: checkpoints/$ckpt/$merged" >&2; exit 1
fi
mem="$ROOT/mem/${pre}_s${seed}_${task}"

# 呼び出し元のシェルに残った ablation 用の変数が混ざらないようにする
unset VW_ZERO_INJECT VW_MEM_DUMP_DIR VW_DUMP_ONLY VW_MEM_LOAD_DIR VW_MEM_SHUFFLE_SEED VW_INJECT_SCALE VW_GATE_LOG VW_PROBE_DIR VW_JUDGER_SKIP_GENERATE

want() { [[ -z "${ONLY:-}" ]] || [[ ",$ONLY," == *",$1,"* ]]; }

run() {  # run <TAG> [VAR=val ...]
  local tag="$1"; shift
  local probe=()
  [[ "${PROBE:-0}" == "1" ]] && probe=(VW_PROBE_DIR="$ROOT/probe/$tag/$task")
  # PROBE_ONLY=1: judger の生成を省き、内部状態だけ取る (dump には効かない)
  if [[ "${PROBE_ONLY:-0}" == "1" && "$tag" != *_dump ]]; then
    probe=(VW_PROBE_DIR="$ROOT/probe/$tag/$task" VW_JUDGER_SKIP_GENERATE=1)
  fi
  echo "[ablation] $(date '+%F %T') start pair=$PAIR tag=$tag task=$task codec=$ckpt gpu=$gpu n=$n ${probe[*]} $*"
  env STAGE=eval METHODS=vision_latent_mas_codec_new TASKS="$task" MAX_SAMPLES="$n" GPU="$gpu" \
      TAG="$tag" CKPT_TAG="$ckpt" QWEN_SIZE="$PAIR" VW_GATE_LOG="$ROOT/repro_runs/$tag/gate_${task}.jsonl" "${probe[@]}" "$@" \
      bash "$script"
  echo "[ablation] $(date '+%F %T') end   tag=$tag (exit $?)"
}

dump_count() {
  [[ -f "$mem/manifest.jsonl" ]] || { echo 0; return; }
  "${PYTHON:-python}" -c 'import json,sys; print(len({json.loads(l)["key"] for l in open(sys.argv[1])}))' "$mem/manifest.jsonl"
}

if want dump; then
  run "${pre}_s${seed}_dump" VW_MEM_DUMP_DIR="$mem" VW_DUMP_ONLY=1
fi
got="$(dump_count)"
if [[ "$got" != "$n" ]]; then
  echo "[ablation] dump が不完全です ($got / $n 問): $mem 。judger の条件は回しません。" >&2
  exit 1
fi

want self  && run "${pre}_s${seed}_self" VW_MEM_LOAD_DIR="$mem"
want shuf  && run "${pre}_s${seed}_shuf" VW_MEM_LOAD_DIR="$mem" VW_MEM_SHUFFLE_SEED=0
if [[ "$seed" == "42" ]] && want zero; then
  run "${pre}_zero" VW_ZERO_INJECT=1
fi
if [[ -n "${SCALE:-}" ]] && want scale; then
  run "${pre}_s${seed}_scale${SCALE}" VW_MEM_LOAD_DIR="$mem" VW_INJECT_SCALE="$SCALE"
fi
if [[ -n "${SCALE:-}" ]] && want shufscale; then
  run "${pre}_s${seed}_shufscale${SCALE}" VW_MEM_LOAD_DIR="$mem" VW_MEM_SHUFFLE_SEED=0 VW_INJECT_SCALE="$SCALE"
fi
echo "[ablation] all done: seed=$seed task=$task"
