#!/bin/bash
# 別のタスクの memory を judger に渡す(Target = Qwen だけ、codec bf16_padfix、評価の seed 42)。12/14
#   GPU 0:GSM8K の judger に HE+ の memory(PREFIX xHE)
#   GPU 1:HE+ の judger に GSM8K の memory(PREFIX xGSM)
# 使い方(リポジトリ直下、conda activate env011 の後):
#   bash launch_xtask.sh smoke     # 4 問ずつの動作確認(数分〜十数分)
#   bash launch_xtask.sh           # 本番(GSM8K 200 問・HE+ 164 問、一晩)
# memory のディレクトリは既にあれば使い回す。作り直すときは mem/xHE*・mem/xGSM* を消す
set -eo pipefail
trap 'echo "[失敗] ログを見る(logs_xtask/)"' ERR
export ROLE_MAP='{"planner":1,"critic":1,"refiner":1,"judger":1}' VW_PAD_FIX=1 CKPT_S42=bf16_padfix
unset VW_AMP_K VW_AMP_MEAN VW_AMP_DUMP VW_AMP_MODE VW_AMP_PART   # 増幅の設定が残っていないように
NG=200; NH=164; S=x
if [ "${1:-}" = "smoke" ]; then NG=4; NH=4; S=xsmoke; fi
mkdir -p logs_xtask

build() {  # src dst out n
  [ -e "$3" ] && { echo "[xtask] $3 は既にある(使い回す)"; return 0; }
  python repro/build_xtask_mem.py --src "$1" --dst "$2" --out "$3" --n "$4"
}
build mem/qwenonly_s42_humanevalplus mem/qwenonly_s42_gsm8k        mem/${S}HE_s42_gsm8k        $NG
build mem/qwenonly_s42_gsm8k        mem/qwenonly_s42_humanevalplus mem/${S}GSM_s42_humanevalplus $NH
head -2 mem/${S}HE_s42_gsm8k/donors.jsonl

run() {  # GPU prefix task n
  rm -rf repro_runs/$2_s42_self
  PREFIX=$2 ONLY=self bash repro/run_ablation.sh 42 $3 $1 $4 > logs_xtask/$2_$3.log 2>&1
  echo "[done] $2 $3"
}
echo "GSM8K ← HE+ の memory(GPU 0、logs_xtask/${S}HE_gsm8k.log)/ HE+ ← GSM8K の memory(GPU 1、logs_xtask/${S}GSM_humanevalplus.log)"
( run 0 ${S}HE gsm8k $NG ) &
( run 1 ${S}GSM humanevalplus $NH ) &
wait
python repro/xtask_compare.py gsm8k qwenonly_s42_self qwenonly_s42_shuf qwenonly_zero ${S}HE_s42_self | tee logs_xtask/${S}_compare_gsm8k.txt
python repro/xtask_compare.py humanevalplus qwenonly_s42_self qwenonly_s42_shuf qwenonly_zero ${S}GSM_s42_self | tee logs_xtask/${S}_compare_he.txt
echo "all done"
