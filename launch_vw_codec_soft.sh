#!/bin/bash
# 元の VW の codec に soft の rollout を通す(repro/vw_codec_soft.py)。12/24 作成
# 使い方(リポジトリ直下、conda activate env011 の後):
#   GPUS="0 2 3" bash launch_vw_codec_soft.sh smoke   # 動作確認(1 枚目の GPU、約 10 分)
#   GPUS="0 2 3" bash launch_vw_codec_soft.sh run     # 本番(3 枚。100 問 → 198 問の順。shuf と今の codec × vw は最後)
#   bash launch_vw_codec_soft.sh collect              # 途中でも集計できる
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
read -r A B C <<< "${GPUS:-0 2 3}"
OLD=${OLD:-checkpoints/bf16_padfix/codec_qwen3vl2b.pt}   # いまのスライドの VW(Qwen)の codec
S=repro/vw_codec_soft.py
L=logs_vwsoft; O=runs_vwsoft
mkdir -p $L $O analysis
go() { local g=$1; shift; echo "[launch] $(date '+%m/%d %H:%M') GPU $g:$*"; CUDA_VISIBLE_DEVICES=$g $PY -u $S "$@" || echo "[launch] 失敗:$*"; }

case "${1:-}" in
  smoke)
    ls data/gsm8k_split/train.jsonl data/gsm8k_split/test.jsonl $OLD || exit 1
    ( go $A train --out $O/smoke --steps 20 --save_every 10 --pos
      go $A stats --n 8 --codecs $OLD $O/smoke/codec.pt --save analysis/vw_codec_soft_smoke.txt
      go $A eval --stage replace --tag vwsoftsmoke_replace --n 2
      go $A eval --stage codec --codec $O/smoke/codec.pt --tag vwsoftsmoke_codec --n 2
      go $A eval --stage zero --tag vwsoftsmoke_zero --n 1 ) 2>&1 | tee $L/smoke.log
    if grep -q "失敗\|Traceback" $L/smoke.log; then echo "=== 失敗あり。$L/smoke.log を見せてください"; else echo "=== smoke OK"; fi
    ;;
  run)
    ls $OLD || exit 1
    ( go $A stats --codecs $OLD --save analysis/vw_codec_soft_stats_old.txt
      for n in 100 0; do
        go $A eval --stage replace --tag vwsoft_replace --n $n
        go $A eval --stage codec --codec $OLD --tag vwsoft_old_soft --n $n
        go $A eval --stage zero --tag vwsoft_zero --n $n
      done
      for n in 100 0; do
        go $A eval --stage codec --codec $OLD --feedback vw --tag vwsoft_old_vw --n $n
      done ) > $L/gpuA.log 2>&1 &
    ( [ -f $O/nopos/codec.pt ] || go $B train --out $O/nopos
      go $B stats --feedbacks soft --codecs $O/nopos/steps/*.pt --save analysis/vw_codec_soft_stats_nopos.txt
      for c in self shuf; do for n in 100 0; do
        go $B eval --stage codec --codec $O/nopos/codec.pt --cond $c --tag vwsoft_nopos_$c --n $n
      done; done ) > $L/gpuB.log 2>&1 &
    ( [ -f $O/pos/codec.pt ] || go $C train --out $O/pos --pos
      go $C stats --feedbacks soft --codecs $O/pos/steps/*.pt --save analysis/vw_codec_soft_stats_pos.txt
      for c in self shuf; do for n in 100 0; do
        go $C eval --stage codec --codec $O/pos/codec.pt --cond $c --tag vwsoft_pos_$c --n $n
      done; done ) > $L/gpuC.log 2>&1 &
    echo "[launch] GPU $A・$B・$C で開始。ログ $L/gpu{A,B,C}.log"
    wait
    ;;
  collect)
    $PY repro/split_eval.py --collect "vwsoft_*"
    cat analysis/vw_codec_soft_stats_*.txt 2>/dev/null
    grep -h "失敗\|Traceback" $L/gpu?.log 2>/dev/null
    ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
