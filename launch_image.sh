#!/usr/bin/env bash
# 画像枠に rollout を戻す試行(2027/1/2 作成)。中身は role_image.py
#   bash launch_image.sh smoke     # 2 問・32 step で全経路が動くか(GPU 1 枚、数分)
#   bash launch_image.sh pilot     # 20 問・9 条件(GPU 4 枚に問題を分けて裏で動く)。止まっても同じコマンドで続きから
#   bash launch_image.sh summary   # 一覧と判定(途中でも見られる)
#   bash launch_image.sh compare   # テキストの位置と画像枠を soft・hard ごとに細かく比べる(GPU は使わない)
#   bash launch_image.sh check     # 本番の hard と分かれた場所と、終わらなかった rollout の末尾
# 環境変数:GPUS(既定 "0 1 2 3")、FORCE=1(Pass@1 の実行中でも始める)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY=${PYTHON:-python}
read -r -a G <<< "${GPUS:-0 1 2 3}"
EXTRA=${EXTRA:-}
mkdir -p logs_role

free() {
  if [ -z "${FORCE:-}" ] && pgrep -u "$(id -u)" -f "role_samples.py run|role_image.py run" > /dev/null; then
    echo "Pass@1 か画像枠の試行がまだ動いています。終わってから始めてください"; exit 1
  fi
}

case "${1:-}" in
  smoke)
    free
    A="--root repro_runs/role_image_smoke --n 2 --max_steps 32 $EXTRA"
    CUDA_VISIBLE_DEVICES=${G[0]} $PY -u role_image.py run $A && $PY role_image.py summary $A
    ;;
  pilot)
    free
    trap '' HUP
    for i in "${!G[@]}"; do
      CUDA_VISIBLE_DEVICES=${G[$i]} nohup $PY -u role_image.py run --shard "$i/${#G[@]}" $EXTRA >> "logs_role/image_$i.log" 2>&1 &
    done
    echo "開始しました。進み具合:tail -n 2 logs_role/image_*.log"
    [ -z "${WAIT:-}" ] || wait
    ;;
  summary)
    $PY role_image.py summary $EXTRA
    grep -H "Error\|Killed" logs_role/image_*.log 2> /dev/null || true
    ;;
  compare)
    $PY role_image.py compare $EXTRA
    ;;
  check)
    $PY role_image.py check $EXTRA
    ;;
  *)
    sed -n 2,8p "$0"; exit 1 ;;
esac
