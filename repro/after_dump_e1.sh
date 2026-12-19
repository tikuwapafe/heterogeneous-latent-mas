#!/bin/bash
# 使い方: bash repro/after_dump_e1.sh <元の PREFIX> <GPU> [ROLE_MAP]
set -u
P=$1; G=$2; RM=${3:-}
M=mem/${P}_s42_gsm8k
echo "[wait] $M の dump(200 問)を待つ"
until [ -f $M/manifest.jsonl ] && [ "$(python -c 'import json,sys; print(len({json.loads(l)["key"] for l in open(sys.argv[1])}))' $M/manifest.jsonl)" = 200 ]; do sleep 120; done
sleep 60
ln -sfn "$(realpath $M)" mem/${P}e1_s42_gsm8k
for c in self shuf; do
  if [ -n "$RM" ]; then
    env VW_PAD_FIX=1 LATENT_STEPS=16 CKPT_S42=${CKPT:-gsmL16} SEED=1 PREFIX=${P}e1 ROLE_MAP="$RM" ONLY=$c bash repro/run_ablation.sh 42 gsm8k $G 200
  else
    env VW_PAD_FIX=1 LATENT_STEPS=16 CKPT_S42=${CKPT:-gsmL16} SEED=1 PREFIX=${P}e1 ONLY=$c bash repro/run_ablation.sh 42 gsm8k $G 200
  fi
done
