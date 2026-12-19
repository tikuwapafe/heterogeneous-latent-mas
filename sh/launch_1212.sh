#!/bin/bash
# 12/12 昼〜夜:2 段の表の案 B(考えない送り手の状態 → codec → 受け手)を 4 通り。各 8 時間
# conda activate env011 してから、tmux の中で bash launch_1212.sh
set -u
cd ~/heterogeneous-latent-mas
ls twohop_codec_train.py codec_train.py data/calibrated/twohop.jsonl runs_codec/v2_k64/codec.pt > /dev/null || exit 1
grep -q "self.dscale" codec_train.py || { echo "codec_train.py に差分の目盛り合わせが当たっていない"; exit 1; }
python -c "import torch, transformers" || { echo "torch がない。conda activate env011 を忘れていないか"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.used --format=csv
L=runs_2hop/logs
mkdir -p $L
HRS=8
run() {  # run <GPU> <名前> <引数...>:動作確認(--smoke)が通ったら本番
  local g=$1 name=$2; shift 2
  echo "[$(date +%H:%M)] GPU $g 動作確認 $name"
  CUDA_VISIBLE_DEVICES=$g python twohop_codec_train.py --out runs_2hop/smoke_$name --smoke "$@" > $L/smoke_$name.log 2>&1
  local ec=$?
  if [ $ec -ne 0 ]; then echo "[$(date +%H:%M)] GPU $g 動作確認で失敗 $name (exit $ec)。$L/smoke_$name.log"; return; fi
  echo "[$(date +%H:%M)] GPU $g 開始 $name($HRS 時間)"
  CUDA_VISIBLE_DEVICES=$g python twohop_codec_train.py --out runs_2hop/$name --max_hours $HRS "$@" > $L/$name.log 2>&1
  echo "[$(date +%H:%M)] GPU $g 終了 $name (exit $?)"
}
run 0 k64_l14_d1  --K 64 --feat layer --layer 14 --base t1 --distill 1 &
run 1 k64_l14_d0  --K 64 --feat layer --layer 14 --base t1 --distill 0 &
run 2 k64_emb_d1  --K 64 --feat emb              --base t1 --distill 1 &
run 3 k64_l22_d1  --K 64 --feat layer --layer 22 --base t1 --distill 1 &
wait
for n in k64_l14_d1 k64_l14_d0 k64_emb_d1 k64_l22_d1; do echo "== $n"; grep -h "評価\|n_max を\|done" $L/$n.log | tail -6; done
