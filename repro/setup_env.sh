#!/usr/bin/env bash
# Vision Wormhole 再現用の環境構築 (研究室の CUDA GPU サーバー向け)
#   使い方:  bash repro/setup_env.sh
# 前提: conda (または mamba) が使えること、CUDA ドライバが入っていること (nvidia-smi が動く)
set -euo pipefail

ENV_NAME="${ENV_NAME:-vwormhole}"
PY_VER="${PY_VER:-3.11}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[warn] nvidia-smi が見つかりません。CUDA GPU のあるマシンで実行してください。" >&2
fi
nvidia-smi --query-gpu=name,memory.total --format=csv || true

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" "python=$PY_VER"
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

python -m pip install -U pip
# PyTorch: サーバーの CUDA に合わせて変更してください (例: cu121 / cu124 / cu128)
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
python -m pip install torch torchvision --index-url "$TORCH_INDEX"

# README 指定は transformers==5.0.0 (SmolVLM2 / Qwen3-VL / Gemma-3 用)。
# LFM2.5-VL を使う場合のみ README の特定コミット版に入れ替えが必要。
python -m pip install "transformers==5.0.0" datasets accelerate einops timm tqdm \
  num2words pillow matplotlib numpy

# vLLM / bitsandbytes は今回の TextMAS / Vision Wormhole の経路では不要 (入れなくても動く)。

python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("transformers", transformers.__version__)
PY

echo
echo "[next] HuggingFace からモデルとデータセットを取得するので、必要なら  huggingface-cli login  を実行してください。"
echo "       (SmolVLM2 と Qwen3-VL-2B はゲートなし。Gemma-3 を使う場合は利用規約への同意が必要です)"
