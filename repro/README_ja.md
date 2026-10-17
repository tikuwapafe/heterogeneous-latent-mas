# Vision Wormhole 再現キット(SmolVLM2 + Qwen3-VL-2B 構成)

論文: *The Vision Wormhole: Latent-Space Communication in Heterogeneous Multi-Agent Systems* (arXiv:2602.15382)
リポジトリ: https://github.com/xz-liu/heterogeneous-latent-mas (commit `f55e921`)

## 再現する範囲

論文 Table 1 の **P/R: SmolVLM2-2.2B, C/J: Qwen3-VL-2B** 構成で、TextMAS と Vision Wormhole (VW) を比較します。
この構成を選んだ理由は、VW の効果が大きく出ていること、Gemma(要同意)や LFM(transformers の特定コミットが必要)を使わずに済むことです。

| タスク | TextMAS | VW | ΔAcc | 速度比 |
|---|---|---|---|---|
| GSM8K | 64.3% (63.8s) | 74.8% (33.5s) | +10.5pp | 1.90× |
| ARC-Easy | 88.6% (51.1s) | 92.3% (28.2s) | +3.7pp | 1.81× |
| ARC-Challenge | 78.2% (68.5s) | 81.7% (38.2s) | +3.5pp | 1.79× |

## リポジトリを調べてわかったこと(再現前に知っておくべき点)

1. **公開版の `run.py` はそのままでは起動しません。** `methods/` に存在しない6モジュール(`baseline`, `latent_mas`, `procrustes_latent_mas`, `text_mas_c2c`, `vision_latent_mas_codec_vllm`, `vision_latent_mas_codec_sglang`)を import しているため、`ModuleNotFoundError` で止まります。
   → このキットのパッチ(`repro.patch`)でこれらを「あれば読み込む」形に変えました。`text_mas` / `vision_latent_mas_codec_new` / `vision_latent_mas_ocr` は動きます。
   → **単一エージェントのベースライン(論文 Table 6)は、コードが公開されていないため実行できません。**
2. **学習済み codec は公開されていません。** そのため codec の学習から自分で行う必要があります。
3. **デコード設定は論文の最新版(v3)に合わせています。** v3 の Appendix B.3 では「sampling, temperature 0.6, top-p 0.95, seed 42」になっていて、公式ランチャーが使う `run.py` の既定値と一致します(v1 には「greedy decoding」と書かれていましたが、v3 で修正されました)。v3 でも、この構成の秒数と速度比は v1 と同じです。
   → このキットの既定値は `TEMPERATURE=0.6 TOP_P=0.95 SEED=42` です。
   → サンプリングなので、seed を固定しても完全には同じ結果になりません。OOM でバッチサイズが変わったり、GPU や transformers のバージョンが違ったりすると、生成が変わります。数 pp のぶれは想定内です。ぶれの大きさを知りたい場合は、`SEED=1 TAG=seed1 CKPT_TAG=default STAGE=eval` のように、学習済み codec はそのままで seed だけ変えて、もう1回回してください。
4. 時間の数値は A6000 での値です。GPU が違えば秒数は変わるので、**速度比(TextMAS 時間 / VW 時間)**で比較してください。

## 手順(研究室の GPU サーバーで実行)

```bash
# 0) リポジトリを取得してパッチを当てる
git clone https://github.com/xz-liu/heterogeneous-latent-mas.git
cd heterogeneous-latent-mas
git checkout f55e921
git apply /path/to/repro.patch        # repro/ ディレクトリと run.py の修正が入る

# 1) 環境構築 (CUDA のバージョンに合わせて TORCH_INDEX を変える)
TORCH_INDEX=https://download.pytorch.org/whl/cu124 bash repro/setup_env.sh
conda activate vwormhole

# 2) スモークテスト: codec を10ステップだけ学習し、GSM8K 4問で両手法を回す (数十分)
STAGE=smoke GPU=0 bash repro/run_smol_qwen.sh

# 3) 本番: codec 学習 → マージ → 評価 (各タスク先頭200問)
#    長時間かかるので tmux / nohup で
mkdir -p logs
nohup env STAGE=all GPU=0 MAX_SAMPLES=200 bash repro/run_smol_qwen.sh > logs/repro_all.log 2>&1 &
tail -f logs/repro_all.log

# 4) 集計 (途中経過でも実行可能)
python repro/compare.py repro_runs/default --csv repro_runs/default/summary.csv
```

### 所要時間の目安(論文の 1問あたり時間 × 問題数。A6000 1枚の場合)

| 段階 | 目安 |
|---|---|
| codec 学習 (2モデル × 400 step, rollout 1024) | 論文に記載なし。ログの進捗バーで確認 |
| GSM8K 200問 | TextMAS 約3.5h + VW 約1.9h |
| ARC-Easy 200問 | TextMAS 約2.8h + VW 約1.6h |
| ARC-Challenge 200問 | TextMAS 約3.8h + VW 約2.1h |
| **合計(200問×3タスク)** | **約16時間 + codec 学習** |
| 参考: GSM8K 全1319問 | TextMAS 約23h + VW 約12h |

200問の場合、95%信頼区間は ±5〜7pp ほどになります。論文の差(+3.5〜+10.5pp)をはっきり確認したい場合は、`MAX_SAMPLES=-1`(全問)で回してください。

### よく使うオプション

| 変数 | 既定値 | 説明 |
|---|---|---|
| `GPU` | `0` | 使う GPU |
| `TASKS` | `gsm8k,arc_easy,arc_challenge` | 他に `gpqa,medqa,mbppplus,humanevalplus,aime2024,aime2025` |
| `MAX_SAMPLES` | `200` | 先頭 N 問。`-1` で全問 |
| `METHODS` | `text_mas,vision_latent_mas_codec_new` | OCR ベースラインは `vision_latent_mas_ocr` |
| `TEMPERATURE` / `TOP_P` / `SEED` | `0.6` / `0.95` / `42` | 論文 v3 の設定。`TEMPERATURE=0` で greedy |
| `ANCHORS` | 3000件版 | 弱教師版(Table 2)は `data/vision_codec_anchor_text/mixed_cose_ocr_prm800k_small.jsonl` と `TAG=weak` を一緒に指定 |
| `TAG` | `default` | 出力先(`checkpoints/<TAG>`, `repro_runs/<TAG>`)の区別用 |

途中で止まっても、同じコマンドをもう一度実行すれば続きから再開します(codec は既にあれば学習をスキップし、評価は `preds.jsonl` から再開)。

## 出力

- `checkpoints/<TAG>/` … codec(SmolVLM2、Qwen、マージ済み)
- `repro_runs/<TAG>/<method>_<task>/preds.jsonl` … 1問ごとの予測・正誤・時間
- `repro_runs/<TAG>/<method>_<task>/metrics.json` … 精度などのまとめ
- `repro_runs/<TAG>/logs/` … 学習とマージのログ

## V100 で動かす場合の注意

- **PyTorch は cu124 版を入れてください**(`TORCH_INDEX=https://download.pytorch.org/whl/cu124`)。ドライバ 550 は CUDA 12.4 までの対応です。cu128 版の PyTorch は V100(sm_70)のサポートを外しているので使えません。
- **V100 はハードウェアで bf16 を扱えません。** このコードは backbone を bf16 で読み込むので、V100 ではエミュレーションになって遅くなります。まず `python repro/check_gpu.py` を実行して、bf16 の速度と、そもそも動くかどうかを確認してください。
- dtype は環境変数 `VW_TORCH_DTYPE` で切り替えられます(パッチで追加)。
  - `bf16`(既定): 論文と同じ数値精度。遅くても動くならこれが第一候補です。
  - `fp32`: 精度の面では安全です。メモリは2倍(2モデルで約18GB)ですが、32GB に収まります。
  - `fp16`: 最速ですが、長い latent rollout で値があふれて NaN になるおそれがあり、論文とは条件が変わります。おすすめしません。
- **codec の学習・マージ・評価は、すべて同じ dtype で行ってください。** dtype を変えるときは、`TAG=fp32` のように出力先も分けてください。
- メモリは 32GB で(A6000 の 48GB より少ない)、2モデルを1枚の GPU に同居させても足りる見込みです。OOM が出た場合はバッチサイズを自動で下げて再試行します。
- 秒数は A6000 とは比べられません。速度比(TextMAS / VW)で比べてください。bf16 のエミュレーションは両方の手法に同じようにかかるので、速度比への影響は小さいはずです。ただし、生成(TextMAS 側で重い処理)と latent rollout(VW 側)とでは遅くなり方が違う可能性があります。この点は結果に注記してください。

## 2台目の GPU がある場合

TextMAS と VW は独立しているので、並列に回せます。

```bash
STAGE=train GPU=0 bash repro/run_smol_qwen.sh && STAGE=merge GPU=0 bash repro/run_smol_qwen.sh
STAGE=eval GPU=0 METHODS=text_mas bash repro/run_smol_qwen.sh &
STAGE=eval GPU=1 METHODS=vision_latent_mas_codec_new bash repro/run_smol_qwen.sh &
```

ただし、並列で動かすと同じ GPU を取り合うことがあるので、時間の比較が目的なら1つずつ順番に回すほうが正確です。
