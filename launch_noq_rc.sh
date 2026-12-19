#!/bin/bash
# 改良版 VW を GSM8K の問題文なしの judger で測る(repro/noq_rollout_codec.py)。12/13 作成
# 使い方(リポジトリ直下で、conda activate env011 の後):
#   bash launch_noq_rc.sh smoke        # 動作確認(GPU 0、3 問、1 条件)
#   bash launch_noq_rc.sh check        # 本番の前の確認(10 問、4 条件を 4 枚の GPU で)
#   N=50 bash launch_noq_rc.sh         # 本番:4 枚の GPU に 2〜3 条件ずつ(既定 N=200)
set -e
N=${N:-200}
mkdir -p repro_runs/logs
run() {  # GPU tag args...
  local g=$1 tag=$2; shift 2
  CUDA_VISIBLE_DEVICES=$g python -u repro/noq_rollout_codec.py --tag $tag --n $N "$@" > repro_runs/logs/$tag.log 2>&1
}
if [ "${1:-}" = "check" ]; then
  # 本番の前の確認(10 問):codec なしの埋め込み(陽性対照、noq_hidden.py の 72% の再現)と、埋め込み → codec
  N=10
  ( run 0 noqRCcheck_emb_self --stage emb --cond self ) &
  ( run 1 noqRCcheck_embcodec_k64_self --stage emb_codec --K 64 --cond self ) &
  ( run 2 noqRCcheck_soft_roll_self --stage roll --feedback soft --cond self ) &
  ( run 3 noqRCcheck_soft_interp_k64_self --stage roll_interp --feedback soft --K 64 --cond self ) &
  wait
  python repro/noq_rc_collect.py "noqRCcheck_*"
  exit 0
fi
if [ "${1:-}" = "smoke" ]; then
  N=3
  CUDA_VISIBLE_DEVICES=0 python -u repro/noq_rollout_codec.py --stage roll_codec --feedback soft --K 64 --cond self \
    --tag noqRCsmoke_soft_k64 --n 3
  python repro/noq_rc_collect.py "noqRCsmoke_*"
  exit 0
fi
# 12/13 昼に差し替え:check で codec・補間は自然な文章に効かなかったので、戻し方の効果を中心にする
( run 0 noqRC_emb_self --stage emb --cond self
  run 0 noqRC_embinterp_k64_self --stage emb_interp --K 64 --cond self ) &
( run 1 noqRC_soft_roll_self --stage roll --feedback soft --cond self
  run 1 noqRC_soft_roll_shuf --stage roll --feedback soft --cond shuf ) &
( run 2 noqRC_vw_roll_self --stage roll --feedback vw --cond self
  run 2 noqRC_hard_roll_self --stage roll --feedback hard --cond self ) &
( run 3 noqRC_embcodec_k64_self --stage emb_codec --K 64 --cond self
  run 3 noqRC_soft_codec_k64_self --stage roll_codec --feedback soft --K 64 --cond self ) &
wait
python repro/noq_rc_collect.py
