#!/usr/bin/env bash
# latent rollout の戻し方の比較(送り手 1 人・受け手 1 人、12/29 作成)。中身は rollout_role.py
#   bash launch_role.sh smoke     # 2 問・64 step で全経路が動くか(GPU 1 枚、順に)
#   bash launch_role.sh pilot     # 20 問の試行(GPU 4 枚に分けて裏で動く)
#   bash launch_role.sh summary   # 試行の一覧
#   CAP=1024 bash launch_role.sh main      # 本番(200 問)。CAP は 1024 か 2048。進み具合は logs_role/main.log
#   CAP=1024 bash launch_role.sh main_sum  # 本番の一覧
#   bash launch_role.sh ent / CAP=1024 bash launch_role.sh main_ent   # 正規化エントロピーを後から計算(GPU 1 枚)。一覧の前に
#   bash launch_role.sh samples / samples_sum   # 主な条件の回答を 5 回に増やして Pass@1 を出す。進み具合は logs_role/samples.log
# 環境変数:GPUS(既定 "0 1 2 3")、N(試行の問題数、既定 20)、EXTRA(全コマンドに足す引数)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY=${PYTHON:-python}
read -r -a G <<< "${GPUS:-0 1 2 3}"
EXTRA=${EXTRA:-}
R=rollout_role.py
mkdir -p logs_role

run() { $PY -u $R "$@" $EXTRA || echo "[launch] 失敗:$*"; }

case "${1:-}" in
  smoke)
    export CUDA_VISIBLE_DEVICES=${G[0]}
    A="--root repro_runs/role_smoke --n 2"
    for f in "--feedback hard" "--feedback soft --temp 0.6" "--feedback soft --temp 1 --topn 0" "--feedback vw"; do
      run send $A --prompt solve $f --max_steps 64
    done
    run send $A --prompt copy --feedback soft --temp 1
    run recv $A --view q --cond zero --max_new_tokens 64
    run recv $A --view q --sender solve_vw --steps 32 --max_new_tokens 64
    run recv $A --view noq --sender solve_soft_t0.6_top10 --max_new_tokens 64
    run recv $A --view noq --sender solve_hard --cond shuf --max_new_tokens 64
    $PY $R summary --root repro_runs/role_smoke
    ;;
  pilot)
    [ ${#G[@]} -ge 4 ] || { echo "GPUS に 4 枚を指定してください"; exit 1; }
    trap '' HUP  # 接続が切れても続ける
    A="--root repro_runs/role_pilot --n ${N:-20}"
    ( export CUDA_VISIBLE_DEVICES=${G[0]}
      run send $A --prompt solve --feedback hard
      run recv $A --view noq --sender solve_hard
      run recv $A --view q --sender solve_hard ) > logs_role/pilot_a.log 2>&1 &
    ( export CUDA_VISIBLE_DEVICES=${G[1]}
      run send $A --prompt solve --feedback soft --temp 1
      run recv $A --view noq --sender solve_soft_t1_top10
      run send $A --prompt copy --feedback soft --temp 1 ) > logs_role/pilot_b.log 2>&1 &
    ( export CUDA_VISIBLE_DEVICES=${G[2]}
      run send $A --prompt solve --feedback soft --temp 0.6
      run send $A --prompt solve --feedback soft --temp 2
      run send $A --prompt copy --feedback soft --temp 0.6
      run send $A --prompt copy --feedback soft --temp 2 ) > logs_role/pilot_c.log 2>&1 &
    ( export CUDA_VISIBLE_DEVICES=${G[3]}
      run send $A --prompt solve --feedback vw
      run recv $A --view q --cond zero
      run send $A --prompt solve --feedback soft --temp 1 --topn 0
      run send $A --prompt copy --feedback hard ) > logs_role/pilot_d.log 2>&1 &
    echo "開始しました。進み具合:tail -n 2 logs_role/pilot_*.log"
    [ -z "${WAIT:-}" ] || wait
    ;;
  summary)
    $PY $R summary --root repro_runs/role_pilot
    grep -h "失敗\|Error" logs_role/pilot_*.log || true
    ;;
  main)
    trap '' HUP
    [ "${CAP:-}" = 1024 ] || [ "${CAP:-}" = 2048 ] || { echo "CAP=1024 か CAP=2048 を付けてください"; exit 1; }
    nohup $PY -u role_main.py --cap "$CAP" --n "${N:-200}" --gpus "${G[*]}" --extra "$EXTRA" >> logs_role/main.log 2>&1 &
    echo "開始しました。進み具合:tail logs_role/main.log"
    ;;
  ent)
    CUDA_VISIBLE_DEVICES=${G[0]} $PY -u $R entropy --root repro_runs/role_pilot $EXTRA
    ;;
  main_ent)
    CUDA_VISIBLE_DEVICES=${G[0]} $PY -u $R entropy --root "repro_runs/role_main_cap${CAP:?CAP=1024 か CAP=2048 を付けてください}" $EXTRA
    ;;
  main_sum)
    $PY $R summary --root "repro_runs/role_main_cap${CAP:?CAP=1024 か CAP=2048 を付けてください}" --cap "$CAP"
    ;;
  samples)
    trap '' HUP
    nohup $PY -u role_samples.py run --n "${N:-200}" --gpus "${G[*]}" --extra "$EXTRA" >> logs_role/samples.log 2>&1 &
    echo "開始しました。進み具合:tail logs_role/samples.log"
    ;;
  samples_sum)
    $PY role_samples.py summary --n "${N:-200}"
    ;;
  *)
    sed -n 2,10p "$0"; exit 1 ;;
esac
