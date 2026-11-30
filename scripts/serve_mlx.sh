#!/usr/bin/env bash
# Serve an MLX model behind an OpenAI-compatible endpoint (http://127.0.0.1:$PORT/v1).
# Usage: scripts/serve_mlx.sh [MODEL] [ADAPTER_PATH]
#   MODEL defaults to $MLX_MODEL or mlx-community/Qwen3-4B-Instruct-2507-4bit
#   ADAPTER_PATH (optional) = a LoRA adapter dir from scripts/train_sft.sh
# Memory (16 GB Mac): weights ~2.3 GB; KV ~150 KB/token => ~1.5 GB per 10k-token
# retail conversation. We keep at most PROMPT_CACHE_SIZE cached conversations and
# cap MLX's buffer cache (see tau2kit/serve.py). Unbounded, the server reached
# 12 GB and requests died with Metal 'Insufficient Memory'.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:-${MLX_MODEL:-mlx-community/Qwen3-4B-Instruct-2507-4bit}}"
ADAPTER="${2:-}"
PORT="${PORT:-8080}"
ARGS=(--model "$MODEL" --host 127.0.0.1 --port "$PORT" --temp 0.0 --max-tokens 2048
      --decode-concurrency "${DECODE_CONCURRENCY:-1}" --prompt-concurrency 1
      --prefill-step-size 512
      --prompt-cache-size "${PROMPT_CACHE_SIZE:-2}"
      --prompt-cache-bytes "${PROMPT_CACHE_BYTES:-2147483648}"
      --mlx-cache-limit-gb "${MLX_CACHE_LIMIT_GB:-1}" --mlx-memory-limit-gb "${MLX_MEMORY_LIMIT_GB:-9}"
      --log-level WARNING)
[ -n "$ADAPTER" ] && ARGS+=(--adapter-path "$ADAPTER")
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" exec .venv/bin/python -m tau2kit.serve "${ARGS[@]}"
