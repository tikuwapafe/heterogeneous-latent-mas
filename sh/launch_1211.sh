#!/bin/bash
# 12/11 夜〜昼:(GPU 0)2 段の表の TextMAS → codec K = 8、(GPU 1〜3)codec の学習 K = 64・16(埋め込み)、K = 64(8 層目の状態)
# conda activate env011 してから、tmux の中で bash launch_1211.sh
set -u
cd ~/heterogeneous-latent-mas
ls codec_train.py twohop_textmas.py calibrated_paths.py calibrated_2hop.py data/calibrated/main.jsonl data/calibrated/twohop.jsonl > /dev/null || exit 1
python -c "import torch, transformers" || { echo "torch がない。conda activate env011 を忘れていないか"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.used --format=csv
L=runs_codec/logs
mkdir -p $L
codec() {  # codec <GPU> <名前> <時間> <codec_train.py の引数...>:動作確認(--smoke)が通ったら本番
  local g=$1 name=$2 hrs=$3; shift 3
  echo "[$(date +%H:%M)] GPU $g 動作確認 $name"
  CUDA_VISIBLE_DEVICES=$g python codec_train.py --out runs_codec/smoke_$name --smoke "$@" > $L/smoke_$name.log 2>&1
  local ec=$?
  if [ $ec -ne 0 ]; then echo "[$(date +%H:%M)] GPU $g 動作確認で失敗 $name (exit $ec)。$L/smoke_$name.log"; return; fi
  echo "[$(date +%H:%M)] GPU $g 開始 $name($hrs 時間)"
  CUDA_VISIBLE_DEVICES=$g python codec_train.py --out runs_codec/$name --max_hours $hrs "$@" > $L/$name.log 2>&1
  echo "[$(date +%H:%M)] GPU $g 終了 $name (exit $?)"
}
(
  echo "[$(date +%H:%M)] GPU 0 開始 textmas"
  CUDA_VISIBLE_DEVICES=0 python twohop_textmas.py --out analysis/calibrated_2hop/textmas > $L/textmas.log 2>&1
  echo "[$(date +%H:%M)] GPU 0 終了 textmas (exit $?)"
  codec 0 k8_emb 5 --K 8 --feat emb
) &
codec 1 k64_emb 9 --K 64 --feat emb &
codec 2 k16_emb 9 --K 16 --feat emb &
codec 3 k64_l8 9 --K 64 --feat layer --layer 8 &
wait
{
  python twohop_textmas.py --out analysis/calibrated_2hop/textmas --summary_only
  for d in k64_emb k16_emb k8_emb k64_l8; do
    echo; echo "== $d"
    [ -f runs_codec/$d/preds.jsonl ] && python calibrated_paths.py --out runs_codec/$d --summary_only
    grep -h "評価\|n_max を\|selfcheck" $L/$d.log | tail -n 30
  done
} > runs_codec/summary_1211.txt 2>&1
echo "[$(date +%H:%M)] 全部終了。runs_codec/summary_1211.txt"
