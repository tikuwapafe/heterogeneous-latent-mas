#!/usr/bin/env bash
# 12/7 の 5 本:
#   GPU 0: codec43qwen  Target seed 43 の HE+ (dump・self・shuf、潜在情報も保存)
#   GPU 1: codec44qwen  Target seed 44 の HE+ (同上)
#   GPU 2: noq43        Transformed seed 43、問題文なしの judger (self → shuf)
#   GPU 3: noqT43 → noqT44  Target seed 43・44、問題文なしの judger (それぞれ self → shuf)
set -u
cd "$(dirname "$0")"
L=repro_runs/ablation_logs
TGT='{"planner":1,"critic":1,"refiner":1,"judger":1}'
CLEAN="ROLE_MAP SEED VW_JUDGER_NOQ VW_INJECT_RANDOM VW_INJECT_RANDOM_PER VW_INJECT_RANDOM_SEED VW_INJECT_SCALE"
grep -q _noq_on methods/vision_latent_mas_codec_new.py || { echo "apply_noq.py が当たっていない"; exit 1; }
for S in 43 44; do
  f=checkpoints/q2b_padfix_s$S/codec_smolvlm2_qwen3vl2b_merged.pt
  [[ -f $f ]] || { echo "missing $f"; exit 1; }
done
link() {
  [[ -d mem/$1 ]] || { echo "missing mem/$1"; exit 1; }
  [[ -e mem/$2 ]] || ln -s "$(realpath mem/$1)" mem/$2
  echo "mem/$2 -> $(readlink -f mem/$2) ($(ls mem/$2/*.pt 2>/dev/null | wc -l) files)"
}
link codec43_s42_gsm8k     noq43_s42_gsm8k
link codec43qwen_s42_gsm8k noqT43_s42_gsm8k
link codec44qwen_s42_gsm8k noqT44_s42_gsm8k
df -h . | tail -1
g=0
for S in 43 44; do
  ( unset $CLEAN
    export ROLE_MAP="$TGT" VW_PAD_FIX=1 CKPT_S42=q2b_padfix_s$S PREFIX=codec${S}qwen PROBE=1 ONLY=dump,self,shuf
    bash repro/run_ablation.sh 42 humanevalplus $g 164 ) > $L/codec${S}qwen_humanevalplus.log 2>&1 &
  echo "$(date '+%F %T') started codec${S}qwen HE+ on GPU $g"
  g=$((g + 1))
done
( unset $CLEAN
  export VW_JUDGER_NOQ=1 VW_PAD_FIX=1 CKPT_S42=q2b_padfix_s43 PREFIX=noq43 ONLY=self,shuf
  bash repro/run_ablation.sh 42 gsm8k 2 200 ) > $L/noq43_gsm8k.log 2>&1 &
echo "$(date '+%F %T') started noq43 on GPU 2"
( for S in 43 44; do
    ( unset $CLEAN
      export ROLE_MAP="$TGT" VW_JUDGER_NOQ=1 VW_PAD_FIX=1 CKPT_S42=q2b_padfix_s$S PREFIX=noqT${S} ONLY=self,shuf
      bash repro/run_ablation.sh 42 gsm8k 3 200 ) > $L/noqT${S}_gsm8k.log 2>&1
    echo "$(date '+%F %T') end noqT${S} (exit $?)"
  done ) &
echo "$(date '+%F %T') started noqT43 → noqT44 on GPU 3"
wait
echo "$(date '+%F %T') all finished"
