#!/usr/bin/env bash
# Fuse a LoRA adapter into the base model -> fused_models/<name> (servable without --adapter-path).
# Usage: scripts/fuse_adapter.sh [ADAPTER_DIR] [OUT_DIR] [BASE_MODEL]
# Alternative without fusing: scripts/serve_mlx.sh <BASE_MODEL> <ADAPTER_DIR>
set -euo pipefail
cd "$(dirname "$0")/.."
ADAPTER="${1:-adapters/qwen3-4b-sft}"
OUT="${2:-fused_models/qwen3-4b-sft}"
BASE="${3:-mlx-community/Qwen3-4B-Instruct-2507-4bit}"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" .venv/bin/mlx_lm.fuse --model "$BASE" --adapter-path "$ADAPTER" --save-path "$OUT"
echo "fused -> $OUT  (serve: scripts/serve_mlx.sh $OUT)"
