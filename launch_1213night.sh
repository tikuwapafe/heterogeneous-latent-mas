#!/bin/bash
# 12/13 夜:リポジトリ直下で、conda activate env011 の後:
#   bash launch_1213night.sh
# ログは logs_1213night/。終わったら:
#   python calibrated_rollout_codec.py --out analysis/rollout_codec100_soft --summary_only
#   python calibrated_rollout_codec.py --out analysis/rollout_codec100_vw --summary_only
#   python repro/noq_rc_collect.py
#   grep 評価 runs_codec/v2_k16_s1/train_log.jsonl | tail   (seed 0 は runs_codec/v2_k16/train_log.jsonl)
set -e
mkdir -p logs_1213night

# ---- Calibrated の 100 問のデータ(n = 8・16・32、seed 1 = 今の main.jsonl と別の問題)。モデルは読まない
D=data/calibrated/main100_s1.jsonl
if [ ! -f $D ]; then
  python calibrated_pilot.py --data $D --n_pairs 8,16,32 --per 100 --seed 1 --out logs_1213night/datagen --dry_run \
    > logs_1213night/datagen.log 2>&1
fi
echo "データ:$(wc -l < $D) 問"

# GPU 0:Calibrated 100 問 soft → GSM8K soft self を 200 問に(済んだ 50 問は飛ばす)
( CUDA_VISIBLE_DEVICES=0 python calibrated_rollout_codec.py --data $D --only_n 8,16,32 --feedbacks soft --Ks 32,64 \
    --wrong_K 64 --out analysis/rollout_codec100_soft > logs_1213night/cal100_soft.log 2>&1
  CUDA_VISIBLE_DEVICES=0 python -u repro/noq_rollout_codec.py --stage roll --feedback soft --cond self \
    --tag noqRC_soft_roll_self --n 200 > logs_1213night/noq_soft_self200.log 2>&1 ) &

# GPU 1:Calibrated 100 問 vw → GSM8K soft shuf を 200 問で(並べ替えが問題数で変わるので新しい tag)
( CUDA_VISIBLE_DEVICES=1 python calibrated_rollout_codec.py --data $D --only_n 8,16,32 --feedbacks vw --Ks 32,64 \
    --wrong_K 64 --out analysis/rollout_codec100_vw > logs_1213night/cal100_vw.log 2>&1
  CUDA_VISIBLE_DEVICES=1 python -u repro/noq_rollout_codec.py --stage roll --feedback soft --cond shuf \
    --tag noqRC_soft_roll_shuf200 --n 200 > logs_1213night/noq_soft_shuf200.log 2>&1 ) &

# GPU 2:GSM8K hard self → vw self を 200 問に(済んだ 50 問は飛ばす)
( CUDA_VISIBLE_DEVICES=2 python -u repro/noq_rollout_codec.py --stage roll --feedback hard --cond self \
    --tag noqRC_hard_roll_self --n 200 > logs_1213night/noq_hard_self200.log 2>&1
  CUDA_VISIBLE_DEVICES=2 python -u repro/noq_rollout_codec.py --stage roll --feedback vw --cond self \
    --tag noqRC_vw_roll_self --n 200 > logs_1213night/noq_vw_self200.log 2>&1 ) &

# GPU 3:codec 第 2 版を seed 1 で学習し直す(K = 16、8 時間。seed 0 = runs_codec/v2_k16 と同じ設定のつもり)
( CUDA_VISIBLE_DEVICES=3 python codec_train.py --out runs_codec/v2_k16_s1 --K 16 --feat emb --init interp \
    --lr 1e-4 --promote_acc 0.85 --n_start 2 --eval_every 500 --max_hours 8 --seed 1 \
    > logs_1213night/codec_k16_s1.log 2>&1 ) &

wait
python repro/noq_rc_collect.py > logs_1213night/noq_collect.log 2>&1 || true
echo "all done"
