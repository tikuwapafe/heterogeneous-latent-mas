#!/bin/bash
# 12/9 深夜:(1) n を 1024 まで広げて上限がどこで崩れるか (2) 枠の数 K を固定して詰める(学習なし、位置は連番)
# tmux の中で bash launch_1210.sh
set -u
cd ~/heterogeneous-latent-mas
ls calibrated_paths.py calibrated_pilot.py > /dev/null || exit 1
B=data/calibrated/big.jsonl      # n = 1〜1024(n = 1〜64 は main.jsonl と同じ)
M=data/calibrated/main.jsonl
BIG=128,256,512,1024
O=analysis/calibrated_paths
L=$O/logs
mkdir -p $L
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
run() {  # run <GPU> <名前> <calibrated_paths.py の引数...>
  local g=$1 name=$2; shift 2
  echo "[$(date +%H:%M)] GPU $g 開始 $name"
  CUDA_VISIBLE_DEVICES=$g python calibrated_paths.py --out $O/$name "$@" > $L/$name.log 2>&1
  echo "[$(date +%H:%M)] GPU $g 終了 $name (exit $?)"
}
(
  echo "[$(date +%H:%M)] GPU 0 開始 text_big"
  CUDA_VISIBLE_DEVICES=0 python calibrated_pilot.py --data $B --only_n $BIG --out analysis/calibrated_main/text_big --mode logprob > $L/text_big.log 2>&1
  echo "[$(date +%H:%M)] GPU 0 終了 text_big (exit $?)"
) &
(
  run 1 layer1_big --data $B --only_n $BIG --path layer --layer 1
  run 1 layer4_big --data $B --only_n $BIG --path layer --layer 4
) &
(
  run 2 layer8_big --data $B --only_n $BIG --path layer --layer 8
  run 2 img_emb_seq_big --data $B --only_n 128,256 --path image_emb --image_pos seq
  run 2 img_emb_seq_512 --data $B --only_n 512 --path image_emb --image_pos seq
) &
(
  run 3 img_k64_seq --data $M --path image_emb --image_size 224 --image_fit resample --image_pos seq
  run 3 img_k256_seq --data $M --path image_emb --image_size 512 --image_fit resample --image_pos seq
  run 3 img_k676_seq --data $M --path image_emb --image_size 832 --image_fit resample --image_pos seq
) &
wait
{
  python calibrated_pilot.py --out analysis/calibrated_main/text_big --summary_only
  for d in layer1_big layer4_big layer8_big img_emb_seq_big img_emb_seq_512 img_k64_seq img_k256_seq img_k676_seq; do
    [ -f $O/$d/preds.jsonl ] && python calibrated_paths.py --out $O/$d --summary_only
    echo
  done
  grep -h "\[paths\] 画像\|selfcheck\|Error\|error" $L/*_big.log $L/img_emb_seq_512.log $L/img_k*_seq.log
} > $O/summary_1210.txt 2>&1
echo "[$(date +%H:%M)] 全部終了。$O/summary_1210.txt"
