#!/bin/bash
# 使い方: bash eval_after_merge_1202.sh <seed> <Transformed の GPU> <Target の GPU>
cd ~/heterogeneous-latent-mas
S=$1; GT=$2; GQ=$3; L=repro_runs/ablation_logs
Q=repro_runs/q2b_padfix_s$S/logs/merge_queue.log
M=checkpoints/q2b_padfix_s$S/codec_smolvlm2_qwen3vl2b_merged.pt
until grep -q "seed $S exit" $Q 2>/dev/null; do sleep 120; done
if ! grep -q "seed $S exit 0" $Q || [[ ! -f $M ]]; then echo "[eval] merge failed for seed $S"; exit 1; fi
echo "[eval] $(date '+%F %T') seed $S start"
( unset ROLE_MAP SEED
  VW_PAD_FIX=1 CKPT_S42=q2b_padfix_s$S PREFIX=codec${S} PROBE=1 ONLY=dump,self,shuf \
    bash repro/run_ablation.sh 42 gsm8k $GT 200 > $L/codec${S}_gsm8k.log 2>&1 ) &
( unset ROLE_MAP SEED
  ROLE_MAP='{"planner":1,"critic":1,"refiner":1,"judger":1}' \
  VW_PAD_FIX=1 CKPT_S42=q2b_padfix_s$S PREFIX=codec${S}qwen PROBE=1 ONLY=dump,self,shuf \
    bash repro/run_ablation.sh 42 gsm8k $GQ 200 > $L/codec${S}qwen_gsm8k.log 2>&1 ) &
wait
echo "[eval] $(date '+%F %T') seed $S done"
