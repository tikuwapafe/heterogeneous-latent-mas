#!/usr/bin/env bash
# 12/3 の 4 本を GPU 0〜3 で起動する (リポジトリ直下で、apply_rand.py を当ててから):
#   nohup bash launch_1203.sh > repro_runs/ablation_logs/launch_1203.log 2>&1 &
# 条件ごとに ( ) の中で環境変数を渡すので、ROLE_MAP・SEED などが他の条件に残らない。
#   GPU 0: rand0qwen  Target seed 42 の memory、judger だけ、注入の向きを乱数 (seed 0、どの問題でも同じ) に。大きさ・gate は本物
#   GPU 1: rand1qwen  同上、乱数の seed 1 (別の向き)
#   GPU 2: codec44e1  seed 44 の Transformed、評価の seed 1 で self → shuf (self > shuf p = 0.043 が再現するか)
#   GPU 3: noq44      seed 44 の Transformed、問題文なしの judger で self → shuf (zero は noq_zero 1.5% を使い回す)
set -u
cd "$(dirname "$0")"
L=repro_runs/ablation_logs
grep -q _repro_randomize_delta methods/vision_latent_mas_codec_new.py || { echo "先に python apply_rand.py を"; exit 1; }
grep -q _noq_on methods/vision_latent_mas_codec_new.py || { echo "apply_noq.py が当たっていない"; exit 1; }

link() {  # 既存の memory を新しい PREFIX の名前で使う
  [[ -e mem/$2 ]] || ln -s "$(realpath mem/$1)" mem/$2
  echo "mem/$2 -> $(readlink -f mem/$2) ($(ls mem/$2/*.pt 2>/dev/null | wc -l) files)"
}
link qwenonly_s42_gsm8k rand0qwen_s42_gsm8k
link qwenonly_s42_gsm8k rand1qwen_s42_gsm8k
link codec44_s42_gsm8k  codec44e1_s42_gsm8k
link codec44_s42_gsm8k  noq44_s42_gsm8k

TGT='{"planner":1,"critic":1,"refiner":1,"judger":1}'
for g in 0 1; do
  ( unset ROLE_MAP SEED VW_JUDGER_NOQ VW_INJECT_RANDOM VW_INJECT_RANDOM_PER VW_INJECT_RANDOM_SEED
    export ROLE_MAP="$TGT" VW_INJECT_RANDOM=norm VW_INJECT_RANDOM_PER=fixed VW_INJECT_RANDOM_SEED=$g \
           VW_PAD_FIX=1 CKPT_S42=bf16_padfix PREFIX=rand${g}qwen PROBE=1 ONLY=self
    bash repro/run_ablation.sh 42 gsm8k $g 200 ) > $L/rand${g}qwen_gsm8k.log 2>&1 &
  echo "started rand${g}qwen on GPU $g"
done
( unset ROLE_MAP SEED VW_JUDGER_NOQ VW_INJECT_RANDOM VW_INJECT_RANDOM_PER VW_INJECT_RANDOM_SEED
  export SEED=1 VW_PAD_FIX=1 CKPT_S42=q2b_padfix_s44 PREFIX=codec44e1 ONLY=self,shuf
  bash repro/run_ablation.sh 42 gsm8k 2 200 ) > $L/codec44e1_gsm8k.log 2>&1 &
echo "started codec44e1 on GPU 2"
( unset ROLE_MAP SEED VW_JUDGER_NOQ VW_INJECT_RANDOM VW_INJECT_RANDOM_PER VW_INJECT_RANDOM_SEED
  export VW_JUDGER_NOQ=1 VW_PAD_FIX=1 CKPT_S42=q2b_padfix_s44 PREFIX=noq44 ONLY=self,shuf
  bash repro/run_ablation.sh 42 gsm8k 3 200 ) > $L/noq44_gsm8k.log 2>&1 &
echo "started noq44 on GPU 3"
wait
echo "all finished: $(date)"
