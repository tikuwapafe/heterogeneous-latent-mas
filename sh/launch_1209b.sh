#!/bin/bash
# 12/9 夜:画像の入口で組の結びつきが失われる原因の切り分け。tmux の中で bash launch_1209b.sh
set -u
cd ~/heterogeneous-latent-mas
ls calibrated_paths.py > /dev/null || exit 1
D=data/calibrated/main.jsonl
O=analysis/calibrated_paths
L=$O/logs
mkdir -p $L
run() {  # run <GPU> <名前> <calibrated_paths.py の引数...>
  local g=$1 name=$2; shift 2
  echo "[$(date +%H:%M)] GPU $g 開始 $name"
  CUDA_VISIBLE_DEVICES=$g python calibrated_paths.py --data $D --out $O/$name "$@" > $L/$name.log 2>&1
  echo "[$(date +%H:%M)] GPU $g 終了 $name (exit $?)"
}
run 0 img_emb_seq --path image_emb --image_pos seq &
run 1 img_emb_row --path image_emb --image_layout row &
run 2 img_emb_row_seq --path image_emb --image_layout row --image_pos seq &
wait
{
  for d in img_emb img_emb_seq img_emb_row img_emb_row_seq; do
    python calibrated_paths.py --out $O/$d --summary_only
    echo
  done
  grep -h "selfcheck\|\[paths\] 画像" $L/img_emb_seq.log $L/img_emb_row.log $L/img_emb_row_seq.log
} > $O/summary_layout.txt 2>&1
echo "[$(date +%H:%M)] 全部終了。$O/summary_layout.txt"
