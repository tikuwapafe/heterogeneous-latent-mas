#!/usr/bin/env bash
# 分割の設定(送り手だけが GSM8K の前提を持つ)の実験(12/19 作成)
#
#   bash launch_split.sh data          # 前提と質問に分けたデータを作る(CPU、数分)
#   bash launch_split.sh smoke         # 学習 5 step と評価 3 問ずつで全経路が動くか(GPU 0、20〜30 分)
#   bash launch_split.sh train         # (12/19 の 1 回目)codec を 4 本並べて学習(GPU 0〜3、各 --max_hours)。最後の codec しか残らない
#   bash launch_split.sh train2        # (12/20)一番よい時点を codec_best.pt に残す版で学習し直す + 元の VW の損失(distill)。runs_split2/
#   bash launch_split.sh eval_base     # codec の要らない条件(q_only・text・interp・soft の rollout)を評価(GPU 0〜3)
#   bash launch_split.sh eval_codec    # runs_split2 の codec_best.pt で self・shuf・平均(GPU 0〜3)
#   bash launch_split.sh eval_codec2   # 同じ codec で、乱数の向き(rand)と soft の rollout → codec(GPU 0〜3)
#   python repro/split_eval.py --collect "split_*" --detail   # 一覧(--pairs A:B で McNemar)
#
# 環境変数:HOURS(学習の時間、既定 8)、N(評価の問題数、0 = idx < 200 の全部)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY=${PYTHON:-python}
HOURS=${HOURS:-8}
N=${N:-0}
mkdir -p logs_split

case "${1:-}" in
  data)
    $PY gsm8k_split.py --out data/gsm8k_split
    ;;
  smoke)
    ls data/gsm8k_split/train.jsonl data/gsm8k_split/test.jsonl
    CUDA_VISIBLE_DEVICES=0 $PY -u split_codec_train.py --out runs_split/smoke_k16 --K 16 --loss both --smoke \
      2>&1 | tee logs_split/smoke_train.log
    for st in q_only text; do
      CUDA_VISIBLE_DEVICES=0 $PY -u repro/split_eval.py --stage $st --tag split_smoke_$st --n 3 \
        2>&1 | tee logs_split/smoke_$st.log
    done
    CUDA_VISIBLE_DEVICES=0 $PY -u repro/split_eval.py --stage emb_interp --K 16 --tag split_smoke_interp16 --n 3 \
      2>&1 | tee logs_split/smoke_interp16.log
    CUDA_VISIBLE_DEVICES=0 $PY -u repro/split_eval.py --stage roll --feedback soft --tag split_smoke_soft --n 3 \
      2>&1 | tee logs_split/smoke_soft.log
    for st in emb_codec roll_codec emb_mean; do
      CUDA_VISIBLE_DEVICES=0 $PY -u repro/split_eval.py --stage $st --codec runs_split/smoke_k16/codec.pt \
        --tag split_smoke_$st --n 3 2>&1 | tee logs_split/smoke_$st.log
    done
    CUDA_VISIBLE_DEVICES=0 $PY -u repro/split_eval.py --stage emb_codec --codec runs_split/smoke_k16/codec.pt \
      --cond shuf --tag split_smoke_emb_codec_shuf --n 3 2>&1 | tee logs_split/smoke_emb_codec_shuf.log
    $PY repro/split_eval.py --collect "split_smoke_*"
    ;;
  train)
    # GPU 0〜2:書き戻しの損失で K = 8・16・32、GPU 3:K = 16 で書き戻し + 解答の損失
    for spec in "0 8 recon" "1 16 recon" "2 32 recon" "3 16 both"; do
      set -- $spec
      out=runs_split/k$2_$3
      CUDA_VISIBLE_DEVICES=$1 $PY -u split_codec_train.py --out $out --K $2 --loss $3 --max_hours $HOURS \
        > logs_split/train_k$2_$3.log 2>&1 &
      echo "[launch] GPU $1:$out(ログ logs_split/train_k$2_$3.log)"
    done
    wait
    ;;
  train2)
    # 1 回目の一番よい時点(k8 4.3 時間、k16 2.1 時間、k32 2.3 時間、k16_both 4.7 時間)の少し先まで。GPU 1 は k16 の後に distill
    tr() { CUDA_VISIBLE_DEVICES=$1 $PY -u split_codec_train.py --out runs_split2/$2 --K $3 --loss $4 --max_hours $5 \
             > logs_split/train2_$2.log 2>&1; }
    tr 0 k8_recon 8 recon 5.5 &
    ( tr 1 k16_recon 16 recon 3; tr 1 k16_distill 16 distill 5 ) &
    tr 2 k32_recon 32 recon 3 &
    tr 3 k16_both 16 both 5.5 &
    echo "[launch] ログ logs_split/train2_*.log"
    wait
    ;;
  eval_base)
    # 1 つの条件が失敗しても、同じ GPU の残りの条件は続ける(12/22)
    run() { CUDA_VISIBLE_DEVICES=$1 $PY -u repro/split_eval.py "${@:2}" --n $N || echo "[launch] 失敗:${*:2}"; }
    ( run 0 --stage q_only --tag split_q_only; run 0 --stage text --cond shuf --tag split_text_shuf ) > logs_split/eval_b0.log 2>&1 &
    ( run 1 --stage text --tag split_text; run 1 --stage emb_interp --K 16 --tag split_interp16 ) > logs_split/eval_b1.log 2>&1 &
    ( run 2 --stage roll --feedback soft --tag split_soft; run 2 --stage emb_interp --K 32 --tag split_interp32 ) > logs_split/eval_b2.log 2>&1 &
    ( run 3 --stage roll --feedback vw --tag split_vw; run 3 --stage emb_interp --K 8 --tag split_interp8 ) > logs_split/eval_b3.log 2>&1 &
    wait
    $PY repro/split_eval.py --collect "split_*"
    ;;
  eval_codec|eval_codec2)
    # 1 つの条件が失敗しても、同じ GPU の残りの条件は続ける(12/22)
    run() { CUDA_VISIBLE_DEVICES=$1 $PY -u repro/split_eval.py "${@:2}" --n $N || echo "[launch] 失敗:${*:2}"; }
    names=(k8_recon k16_recon k32_recon k16_both k16_distill)
    for name in "${names[@]}"; do ls runs_split2/$name/codec_best.pt runs_split2/$name/mean_packet.pt; done
    # 5 本の codec を 4 枚の GPU に:GPU 3 は k16_both の後に k16_distill
    for i in 0 1 2 3; do
      (
        list=("${names[$i]}"); [[ $i == 3 ]] && list+=("${names[4]}")
        for name in "${list[@]}"; do
          c=runs_split2/$name/codec_best.pt
          if [[ "$1" == eval_codec ]]; then
            run $i --stage emb_codec --codec $c --tag split_${name}_codec
            run $i --stage emb_codec --codec $c --cond shuf --tag split_${name}_codec_shuf
            run $i --stage emb_mean --codec $c --tag split_${name}_mean
          else
            run $i --stage emb_rand --codec $c --tag split_${name}_rand
            run $i --stage roll_codec --feedback soft --codec $c --tag split_${name}_softcodec
          fi
        done
      ) > logs_split/$1_gpu$i.log 2>&1 &
    done
    wait
    $PY repro/split_eval.py --collect "split_*" --detail
    ;;
  *)
    sed -n 2,12p "$0"; exit 1 ;;
esac
