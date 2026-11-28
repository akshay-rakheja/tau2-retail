#!/usr/bin/env bash
# Serve an MLX model behind an OpenAI-compatible endpoint (http://127.0.0.1:$PORT/v1).
# Usage: scripts/serve_mlx.sh [MODEL] [ADAPTER_PATH]
#   MODEL defaults to $MLX_MODEL or mlx-community/Qwen3-4B-Instruct-2507-4bit
#   ADAPTER_PATH (optional) = a LoRA adapter dir from scripts/train_sft.sh
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:-${MLX_MODEL:-mlx-community/Qwen3-4B-Instruct-2507-4bit}}"
ADAPTER="${2:-}"
PORT="${PORT:-8080}"
ARGS=(--model "$MODEL" --host 127.0.0.1 --port "$PORT" --temp 0.0 --max-tokens 2048
      --decode-concurrency "${DECODE_CONCURRENCY:-4}" --log-level WARNING)
[ -n "$ADAPTER" ] && ARGS+=(--adapter-path "$ADAPTER")
exec .venv/bin/mlx_lm.server "${ARGS[@]}"
