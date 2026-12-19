#!/bin/bash
# 12/11 夕〜12/12 朝:codec 第 2 版(線形補間から始める + 差分の目盛り合わせ)を K = 8・16・32・64 で長く回す
# conda activate env011 してから、tmux の中で bash launch_1211b.sh
set -u
cd ~/heterogeneous-latent-mas
ls codec_train.py data/calibrated/main.jsonl > /dev/null || exit 1
grep -q "self.dscale" codec_train.py || { echo "差分の目盛り合わせが当たっていない"; exit 1; }
python -c "import torch, transformers" || { echo "torch がない。conda activate env011 を忘れていないか"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.used --format=csv
L=runs_codec/logs
mkdir -p $L
HRS=15
COMMON="--feat emb --init interp --lr 1e-4 --promote_acc 0.85 --eval_every 500 --max_hours $HRS"
run() {  # run <GPU> <名前> <引数...>
  local g=$1 name=$2; shift 2
  echo "[$(date +%H:%M)] GPU $g 開始 $name"
  CUDA_VISIBLE_DEVICES=$g python codec_train.py --out runs_codec/$name $COMMON "$@" > $L/$name.log 2>&1
  echo "[$(date +%H:%M)] GPU $g 終了 $name (exit $?)"
}
run 0 v2_k64 --K 64 --n_start 8 &
run 1 v2_k32 --K 32 --n_start 4 &
run 2 v2_k16 --K 16 --n_start 2 &
run 3 v2_k8  --K 8  --n_start 2 &
wait
for k in 64 32 16 8; do echo "== K = $k"; grep -h "評価\|n_max を\|done" $L/v2_k$k.log | tail -8; done
