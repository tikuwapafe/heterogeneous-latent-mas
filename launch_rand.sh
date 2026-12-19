#!/usr/bin/env bash
# 乱数の向きの注入を、指定した GPU で seed を順に回す (リポジトリ直下で、apply_rand.py を当てた後):
#   nohup bash launch_rand.sh 0 2 4 > repro_runs/ablation_logs/launch_rand_gpu0.log 2>&1 &   # GPU 0 で seed 2 → 4
#   nohup bash launch_rand.sh 1 3 5 > repro_runs/ablation_logs/launch_rand_gpu1.log 2>&1 &   # GPU 1 で seed 3 → 5
# 中身は launch_1203.sh の rand0qwen・rand1qwen と同じ (Target seed 42 の memory、judger だけ、どの問題でも同じ乱数、
# gate と大きさは本物)。出力は repro_runs/rand<seed>qwen_s42_self/。
set -u
cd "$(dirname "$0")"
GPU=$1; shift
L=repro_runs/ablation_logs
grep -q _repro_randomize_delta methods/vision_latent_mas_codec_new.py || { echo "先に python apply_rand.py を"; exit 1; }
TGT='{"planner":1,"critic":1,"refiner":1,"judger":1}'
for s in "$@"; do
  [[ -e mem/rand${s}qwen_s42_gsm8k ]] || ln -s "$(realpath mem/qwenonly_s42_gsm8k)" mem/rand${s}qwen_s42_gsm8k
  echo "$(date '+%F %T') start rand${s}qwen on GPU $GPU"
  ( unset ROLE_MAP SEED VW_JUDGER_NOQ VW_INJECT_RANDOM VW_INJECT_RANDOM_PER VW_INJECT_RANDOM_SEED
    export ROLE_MAP="$TGT" VW_INJECT_RANDOM=norm VW_INJECT_RANDOM_PER=fixed VW_INJECT_RANDOM_SEED=$s \
           VW_PAD_FIX=1 CKPT_S42=bf16_padfix PREFIX=rand${s}qwen PROBE=1 ONLY=self
    bash repro/run_ablation.sh 42 gsm8k $GPU 200 ) > $L/rand${s}qwen_gsm8k.log 2>&1
  echo "$(date '+%F %T') end rand${s}qwen (exit $?)"
done
