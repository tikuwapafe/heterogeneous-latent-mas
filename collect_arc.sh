#!/usr/bin/env bash
# codec seed 43・44 の Transformed の ARC-C・ARC-E の集計 (リポジトリ直下で: bash collect_arc.sh)。
# 出力は analysis/collect_arc.txt にも残す。比べる相手は seed 42 (padfix_s42_*) と zero (padfix_zero)。
cd "$(dirname "$0")"
OUT=analysis/collect_arc.txt
mkdir -p analysis
exec > >(tee "$OUT") 2>&1

for t in arc_challenge arc_easy; do
  echo "################ $t ################"
  echo "==== 完了の確認 ===="
  for S in 43 44; do
    tail -n 2 repro_runs/ablation_logs/codec${S}_${t}.log 2>/dev/null
    for c in self shuf; do
      f=repro_runs/codec${S}_s42_${c}/vision_latent_mas_codec_new_${t}/preds.jsonl
      [[ -f $f ]] && echo "  codec${S} $c: $(wc -l < $f) 行" || echo "  codec${S} $c: なし"
    done
    grep -h "role_map" repro_runs/ablation_logs/codec${S}_${t}.log 2>/dev/null | head -1
  done

  echo; echo "==== 正答率 ===="
  python compare_preds.py $t \
    padfix_zero:padfix_s42_self padfix_s42_shuf:padfix_s42_self \
    padfix_zero:codec43_s42_self codec43_s42_shuf:codec43_s42_self \
    padfix_zero:codec44_s42_self codec44_s42_shuf:codec44_s42_self \
    padfix_s42_self:codec43_s42_self padfix_s42_self:codec44_s42_self

  echo; echo "==== 注入 (問題間の cos、seed 42 との向き) ===="
  for S in 43 44; do
    [[ -d probe/codec${S}_s42_dump/$t && -d probe/padfix_s42_dump/$t ]] \
      && python inject_cosine.py probe/codec${S}_s42_dump/$t --ref probe/padfix_s42_dump/$t || echo "(skip codec${S})"
  done

  echo; echo "==== gate (順に: seed 42・43・44 の dump、seed 42・43・44 の self) ===="
  G=""
  for tag in padfix_s42_dump codec43_s42_dump codec44_s42_dump padfix_s42_self codec43_s42_self codec44_s42_self; do
    f=repro_runs/$tag/gate_${t}.jsonl
    [[ -f $f ]] && G="$G $f" || echo "  (なし: $f)"
  done
  [[ -n "$G" ]] && python repro/summarize_gatelog.py $G

  echo; echo "==== 応答長 ===="
  python repro/length_compare.py $t \
    padfix_zero:padfix_s42_self padfix_zero:padfix_s42_shuf \
    padfix_zero:codec43_s42_self padfix_zero:codec43_s42_shuf \
    padfix_zero:codec44_s42_self padfix_zero:codec44_s42_shuf
  echo
done
echo "[collect_arc] wrote $OUT"
