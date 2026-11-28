#!/usr/bin/env bash
# LoRA SFT with mlx_lm.lora. Usage: scripts/train_sft.sh [CONFIG] [extra mlx_lm.lora flags...]
# e.g. tiny smoke run: scripts/train_sft.sh configs/lora_qwen3_4b.yaml --iters 10 --max-seq-length 8192
# Stop the MLX server first on a 16 GB Mac (training and serving together will OOM).
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/lora_qwen3_4b.yaml}"; shift || true
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" .venv/bin/mlx_lm.lora --config "$CONFIG" "$@"
