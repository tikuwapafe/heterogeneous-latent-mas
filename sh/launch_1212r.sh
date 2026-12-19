#!/bin/bash
# latent rollout の診断(calibrated_rollout.py)を 1 枚の GPU で順に回す。12/12 作成
#
# 使い方(リポジトリ直下で、conda activate env011 の後):
#   bash launch_1212r.sh 0 smoke     # 動作確認:各 n 2 問、1 モデル × 3 通り(数分)
#   bash launch_1212r.sh 0           # 本番:2 モデル × 2 プロンプト × 3 戻し方 = 12 run、n = 1・2・4 各 20 問
#
# text・table_emb・zero は rollout によらないので、モデルごとに最初の run だけで回す。
# 終わると analysis/calibrated_rollout/collect.txt に一覧ができる。
set -e
G=${1:-0}
MODE=${2:-}

if [ "$MODE" = "smoke" ]; then
  ROOT=analysis/calibrated_rollout_smoke
  M=Qwen/Qwen3-VL-2B-Thinking
  tag=$(basename $M)
  for FB in hard soft vw; do
    CONDS="self,wrong"
    [ $FB = hard ] && CONDS="text,table_emb,zero,self,wrong"
    CUDA_VISIBLE_DEVICES=$G python calibrated_rollout.py --model $M --prompt copy --feedback $FB \
      --conds $CONDS --only_n 1,2,4 --limit_per_n 2 --out $ROOT/${tag}_copy_${FB}
  done
  python calibrated_rollout.py --collect $ROOT
  exit 0
fi

ROOT=analysis/calibrated_rollout
mkdir -p $ROOT/logs
for M in Qwen/Qwen3-VL-2B-Thinking Qwen/Qwen3-VL-2B-Instruct; do
  tag=$(basename $M)
  first=1
  for PR in copy read; do
    for FB in hard soft vw; do
      CONDS="self,wrong"
      if [ $first = 1 ]; then CONDS="text,table_emb,zero,self,wrong"; first=0; fi
      CUDA_VISIBLE_DEVICES=$G python calibrated_rollout.py --model $M --prompt $PR --feedback $FB \
        --conds $CONDS --only_n 1,2,4 --save_states --out $ROOT/${tag}_${PR}_${FB} \
        2>&1 | tee $ROOT/logs/${tag}_${PR}_${FB}.log
    done
  done
done
python calibrated_rollout.py --collect $ROOT
