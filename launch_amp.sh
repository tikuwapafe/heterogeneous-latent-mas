#!/bin/bash
# VW の注入の「問題で変わる部分」を k 倍にする実験(Target = Qwen だけ、GSM8K、judger だけに memory を読み込む self・shuf)。12/14
# 先に:python repro/apply_amp.py(パッチ。前の版が当たっていれば --reapply)。直交成分だけを変える(VW_AMP_PART=orth、既定)。使い方(リポジトリ直下、conda activate env011 の後):
#   bash launch_amp.sh smoke      # 動作確認(4 問:注入を集める → 平均 → k = 10 の self を 4 問)
#   bash launch_amp.sh            # 本番(200 問:注入を集める → 平均 → 4 枚の GPU で 7 条件。k は KL=30 KH=100 が既定)
set -eo pipefail
trap 'echo "[失敗] 直前の段階のログを見る(logs_amp/)"' ERR
export ROLE_MAP='{"planner":1,"critic":1,"refiner":1,"judger":1}' VW_PAD_FIX=1 CKPT_S42=bf16_padfix
MEM=mem/qwenonly_s42_gsm8k
N=200; P=amp
if [ "${1:-}" = "smoke" ]; then N=4; P=ampsmoke; fi
mkdir -p amp logs_amp
# memory のディレクトリを用意する。run_ablation.sh は manifest.jsonl の key の数が問題数と同じかを確かめるので、
# 200 問ならディレクトリごとリンク、それより少なければ先頭 N 問の <key>.pt と manifest.jsonl の行だけをコピーする
link() {
  local d=mem/$1_s42_gsm8k
  [ -e $d ] && return 0   # 既にあれば使い回す(作り直すときは消す)
  if [ "$N" = "200" ]; then ln -s "$(realpath $MEM)" $d; return 0; fi
  python - "$(realpath $MEM)" $d $N <<'PY'
import hashlib, os, shutil, sys
from itertools import islice
sys.path.insert(0, ".")
from data import load_gsm8k
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(dst)
keys = set()
for it in islice(load_gsm8k(split="test"), n):
    key = hashlib.sha1(it["question"].encode("utf-8")).hexdigest()[:16]
    p = os.path.join(src, key + ".pt")
    if not os.path.exists(p):
        sys.exit(f"{p} がない(memory のファイル名が <key>.pt でない?)")
    shutil.copy(os.path.realpath(p), os.path.join(dst, key + ".pt"))
    keys.add(key)
# run_ablation.sh は manifest.jsonl の key の数で memory がそろっているかを確かめるので、先頭 N 問の行だけを残す
import json
with open(os.path.join(src, "manifest.jsonl")) as f, open(os.path.join(dst, "manifest.jsonl"), "w") as g:
    kept = 0
    for line in f:
        if line.strip() and json.loads(line).get("key") in keys:
            g.write(line)
            kept += 1
if len({json.loads(l)["key"] for l in open(os.path.join(dst, "manifest.jsonl"))}) != n:
    sys.exit(f"manifest.jsonl に先頭 {n} 問の key がそろわない({kept} 行)")
print(f"[link] {dst}:先頭 {n} 問の memory をコピーした")
PY
}

# ---- 1・2. judger の注入を集めて平均を作る(amp/mean_${P}.pt があれば飛ばす。やり直すときはそのファイルを消す)
if [ -f amp/mean_${P}.pt ]; then
  echo "[1-2/3] amp/mean_${P}.pt があるので、注入を集める・平均を作るのは飛ばす"
else
  link ${P}dump
  rm -rf amp/inj_${P} repro_runs/${P}dump_s42_self probe/${P}dump_s42_self
  echo "[1/3] judger の注入を集める(ログ logs_amp/${P}dump.log)"
  PROBE=1 VW_JUDGER_SKIP_GENERATE=1 VW_AMP_DUMP=$PWD/amp/inj_${P} PREFIX=${P}dump ONLY=self \
    bash repro/run_ablation.sh 42 gsm8k 0 $N > logs_amp/${P}dump.log 2>&1
  [ -f repro/amp_mean.py ] || { echo "repro/amp_mean.py がない"; exit 1; }
  n_inj=$(ls amp/inj_${P} 2>/dev/null | wc -l)
  echo "[2/3] 平均を作る(集めた注入 ${n_inj} 個)"
  [ "$n_inj" -gt 0 ] || { echo "注入が 1 つも保存されていない(logs_amp/${P}dump.log を見る)"; exit 1; }
  python repro/amp_mean.py --dump amp/inj_${P} --out amp/mean_${P}.pt | tee logs_amp/${P}mean.log
fi
export VW_AMP_MEAN=$PWD/amp/mean_${P}.pt

run() {  # GPU prefix only k mode
  local g=$1 pre=$2 only=$3 k=$4 mode=$5
  link $pre
  rm -rf repro_runs/${pre}_s42_self repro_runs/${pre}_s42_shuf probe/${pre}_s42_self probe/${pre}_s42_shuf
  # gate のログは run_ablation.sh が repro_runs/<tag>/gate_gsm8k.jsonl に書く
  VW_AMP_K=$k VW_AMP_MODE=$mode VW_AMP_PART=${VW_AMP_PART:-orth} PREFIX=$pre ONLY=$only \
    bash repro/run_ablation.sh 42 gsm8k $g $N > logs_amp/${pre}.log 2>&1
}
if [ "${1:-}" = "smoke" ]; then
  echo "[3/3] k = 10 の self(ログ logs_amp/${P}K10.log)"
  run 0 ${P}K10 self 10 orig
  GL=repro_runs/${P}K10_s42_self/gate_gsm8k.jsonl
  n_amp=$(grep -c '"event": "amp"' $GL 2>/dev/null || true)
  echo "変換した回数 ${n_amp:-0}(gate のログ $GL)"
  [ "${n_amp:-0}" -gt 0 ] || { echo "変換が 1 回も記録されていない(logs_amp/${P}K10.log を見る)"; exit 1; }
  grep '"event": "amp"' $GL | head -4
  grep -rh "\[amp\]" repro_runs/${P}K10_s42_self 2>/dev/null | head -2 || true
  echo "smoke done"; exit 0
fi

# ---- 2. 本番:直交成分を k 倍(self・shuf)、同じ大きさの乱数(self)。k は KL・KH で変えられる(既定 30・100)
KL=${KL:-30}; KH=${KH:-100}
echo "[3/3] 本番:k = ${KL}・${KH}(ログ logs_amp/、各条件の gate のログは repro_runs/<tag>/gate_gsm8k.jsonl)"
( run 0 ${P}K${KL} self,shuf $KL orig ) &
( run 1 ${P}K${KH} self,shuf $KH orig ) &
( run 2 ${P}R${KL} self $KL rand
  run 2 ${P}R${KH} self $KH rand ) &
( run 3 ${P}K1 self 1 orig ) &      # k = 1(変換を通すが元と同じはず。既存の Target self 72.5% と同じくらいになるかの確認)
wait
echo "all done"
