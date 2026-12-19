#!/bin/bash
# 12/9 学習なしの通り道(Calibrated、n = 1〜64、各 20 問)。tmux の中で bash launch_1209.sh
set -u
cd ~/heterogeneous-latent-mas
ls calibrated_paths.py calibrated_pilot.py > /dev/null || exit 1
D=data/calibrated/main.jsonl
O=analysis/calibrated_paths
L=$O/logs
mkdir -p $L
nvidia-smi --query-gpu=index,memory.used --format=csv
if [ ! -f $D ]; then
  python calibrated_pilot.py --dry_run --data $D --n_pairs 1,2,4,8,16,32,64 --per 20 --out $O/dryrun > /dev/null || exit 1
fi
diff <(head -n 80 $D) data/calibrated/pilot.jsonl > /dev/null || { echo "n=1〜8 が pilot.jsonl と違う。止める"; exit 1; }
python calibrated_paths.py --count_only --data $D | tee $L/count.txt

run() {  # run <GPU> <名前> <calibrated_paths.py の引数...>
  local g=$1 name=$2; shift 2
  echo "[$(date +%H:%M)] GPU $g 開始 $name"
  CUDA_VISIBLE_DEVICES=$g python calibrated_paths.py --data $D --out $O/$name "$@" > $L/$name.log 2>&1
  echo "[$(date +%H:%M)] GPU $g 終了 $name (exit $?)"
}

(
  echo "[$(date +%H:%M)] GPU 0 開始 text"
  CUDA_VISIBLE_DEVICES=0 python calibrated_pilot.py --data $D --out analysis/calibrated_main/text --mode logprob > $L/text.log 2>&1
  echo "[$(date +%H:%M)] GPU 0 終了 text (exit $?)"
  run 0 layer1 --path layer --layer 1
  run 0 layer4 --path layer --layer 4
) &
(
  run 1 img_emb --path image_emb
  run 1 img_hidden1 --path image_hidden --layer 1
  run 1 img_hidden4 --path image_hidden --layer 4
) &
(
  run 2 layer8 --path layer --layer 8
  run 2 layer14 --path layer --layer 14
  run 2 layer20 --path layer --layer 20
) &
(
  run 3 img_emb_vw224 --path image_emb --image_size 224 --image_fit resample
  run 3 img_hidden8 --path image_hidden --layer 8
  run 3 layer24 --path layer --layer 24
  run 3 layer27 --path layer --layer 27
) &
wait

{
  python calibrated_pilot.py --out analysis/calibrated_main/text --summary_only
  for d in img_emb img_emb_vw224 img_hidden1 img_hidden4 img_hidden8 layer1 layer4 layer8 layer14 layer20 layer24 layer27; do
    [ -f $O/$d/preds.jsonl ] && python calibrated_paths.py --out $O/$d --summary_only
    echo
  done
  grep -h "selfcheck" $L/*.log
} > $O/all_summary.txt 2>&1
echo "[$(date +%H:%M)] 全部終了。$O/all_summary.txt"
