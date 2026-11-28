#!/usr/bin/env bash
# Serve an MLX model behind an OpenAI-compatible endpoint (http://127.0.0.1:$PORT/v1).
# Memory: Qwen3-4B 4-bit ~2.3 GB weights + ~150 KB/token KV (~1.2 GB per 8k-token
# conversation). On a 16 GB Mac with other apps open, DECODE_CONCURRENCY=2 already Metal-OOMs; default 1.
# Usage: scripts/serve_mlx.sh [MODEL] [ADAPTER_PATH]
#   MODEL defaults to $MLX_MODEL or mlx-community/Qwen3-4B-Instruct-2507-4bit
#   ADAPTER_PATH (optional) = a LoRA adapter dir from scripts/train_sft.sh
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:-${MLX_MODEL:-mlx-community/Qwen3-4B-Instruct-2507-4bit}}"
ADAPTER="${2:-}"
PORT="${PORT:-8080}"
ARGS=(--model "$MODEL" --host 127.0.0.1 --port "$PORT" --temp 0.0 --max-tokens 2048
      --decode-concurrency "${DECODE_CONCURRENCY:-1}" --prompt-concurrency 1
      --prefill-step-size 512
      --prompt-cache-bytes "${PROMPT_CACHE_BYTES:-2147483648}"   # 2 GiB of KV cache (16 GB Mac)
      --log-level WARNING)
[ -n "$ADAPTER" ] && ARGS+=(--adapter-path "$ADAPTER")
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" exec .venv/bin/mlx_lm.server "${ARGS[@]}"
