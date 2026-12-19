#!/usr/bin/env bash
# codec seed 43・44 の VW (Transformed: SmolVLM2 → Qwen) を GSM8K 以外の 4 タスクで (dump・self・shuf、潜在情報も保存)。
# リポジトリ直下に置いて、リポジトリ直下で:
#   ls launch_tasks.sh && nohup bash launch_tasks.sh > repro_runs/ablation_logs/launch_tasks.log 2>&1 &
# GPU ごとに 2 タスクを順に回す:
#   GPU 0: seed 43 HE+   → MBPP+
#   GPU 1: seed 44 HE+   → MBPP+
#   GPU 2: seed 43 ARC-C → ARC-E
#   GPU 3: seed 44 ARC-C → ARC-E
# 問題数は seed 42 の結果 (repro_runs/padfix_s42_self/vision_latent_mas_codec_new_<task>/preds.jsonl の行数) に揃える。
# 形は 12/2 の eval_after_merge_1202.sh の Transformed と同じ。zero は seed 42 の padfix_zero を使い回す。
set -u
cd "$(dirname "$0")"
L=repro_runs/ablation_logs
TASKS="humanevalplus mbppplus arc_challenge arc_easy"   # seed 42 の結果のディレクトリ名と同じか、下で確かめる

declare -A N
for t in $TASKS; do
  f=repro_runs/padfix_s42_self/vision_latent_mas_codec_new_${t}/preds.jsonl
  [[ -f $f ]] || { echo "seed 42 の結果がない: $f (タスク名を確かめる: ls repro_runs/padfix_s42_self/)"; exit 1; }
  N[$t]=$(wc -l < "$f")
  echo "$t: seed 42 は ${N[$t]} 問"
done
for S in 43 44; do
  f=checkpoints/q2b_padfix_s$S/codec_smolvlm2_qwen3vl2b_merged.pt
  [[ -f $f ]] || { echo "missing $f"; exit 1; }
done
df -h . | tail -1

run_queue() {  # GPU, codec seed, タスク...
  local g=$1 S=$2; shift 2
  for t in "$@"; do
    echo "$(date '+%F %T') start codec${S} $t (${N[$t]} 問) on GPU $g"
    ( unset ROLE_MAP SEED VW_JUDGER_NOQ VW_INJECT_RANDOM VW_INJECT_RANDOM_PER VW_INJECT_RANDOM_SEED VW_INJECT_SCALE
      export VW_PAD_FIX=1 CKPT_S42=q2b_padfix_s$S PREFIX=codec${S} PROBE=1 ONLY=dump,self,shuf
      bash repro/run_ablation.sh 42 $t $g ${N[$t]} ) > $L/codec${S}_${t}.log 2>&1
    echo "$(date '+%F %T') end codec${S} $t (exit $?)"
  done
}
run_queue 0 43 humanevalplus mbppplus &
run_queue 1 44 humanevalplus mbppplus &
run_queue 2 43 arc_challenge arc_easy &
run_queue 3 44 arc_challenge arc_easy &
wait
echo "$(date '+%F %T') all finished"
