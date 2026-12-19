#!/usr/bin/env bash
# codec なしの VW 型 MAS:4 条件を GPU 0〜3 で並べて回す(12/19)
#   bash launch_nocodec.sh smoke   # 各 2 問の動作確認(GPU 0 で順に)
#   bash launch_nocodec.sh         # 本番(200 問、T = 256、512px × 3 枚)
set -euo pipefail
unset ROLE_MAP SEED
mkdir -p repro_runs/ablation_logs
T=${T:-256}; SIZE=${SIZE:-512}; N=${N:-200}
if [ "${1:-}" = "smoke" ]; then
  for fb in vw soft hard; do
    CUDA_VISIBLE_DEVICES=0 python -u repro/nocodec_mas.py --feedback $fb --cond self --n 2 --steps 32 \
      --image_size $SIZE --tag ncm_smoke_$fb --mem_dir repro_runs/nocodec_mem/smoke_$fb
  done
  CUDA_VISIBLE_DEVICES=0 python -u repro/nocodec_mas.py --cond zero --n 2 --image_size $SIZE --tag ncm_smoke_zero
  exit 0
fi
i=0
for fb in vw soft hard; do
  t=ncm_${fb}_T${T}_self
  CUDA_VISIBLE_DEVICES=$i nohup python -u repro/nocodec_mas.py --feedback $fb --cond self --n $N --steps $T \
    --image_size $SIZE --tag $t > repro_runs/ablation_logs/$t.log 2>&1 &
  i=$((i+1))
done
CUDA_VISIBLE_DEVICES=3 nohup python -u repro/nocodec_mas.py --cond zero --n $N --image_size $SIZE \
  --tag ncm_zero_${SIZE} > repro_runs/ablation_logs/ncm_zero_${SIZE}.log 2>&1 &
echo "started: vw / soft / hard (self, T=$T) on GPU 0-2, zero on GPU 3"