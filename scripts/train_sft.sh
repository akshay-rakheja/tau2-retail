#!/usr/bin/env bash
# LoRA SFT with mlx_lm.lora. Usage: scripts/train_sft.sh [CONFIG] [extra mlx_lm.lora flags...]
# e.g. tiny smoke run: scripts/train_sft.sh configs/lora_qwen3_4b.yaml --iters 10
# Log -> runs/train_<RUN_NAME>.log (shown live on the dashboard: python -m tau2kit.dashboard)
# W&B: if WANDB_API_KEY is set (env or .env), curves also go to W&B project $WANDB_PROJECT
#      (default tau2-retail). Set WANDB=0 to disable for one run.
# Stop the MLX server first on a 16 GB Mac (training and serving together will OOM).
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/lora_qwen3_4b.yaml}"; shift || true
RUN_NAME="${RUN_NAME:-$(basename "$CONFIG" .yaml)_$(date +%m%d_%H%M)}"
[ -f .env ] && { set -a; . ./.env; set +a; }
# each run gets its own adapter dir (W&B names the run after it)
ADAPTER_PATH="${ADAPTER_PATH:-adapters/$RUN_NAME}"
EXTRA=(--adapter-path "$ADAPTER_PATH")
if [ -n "${WANDB_API_KEY:-}" ] && [ "${WANDB:-1}" != "0" ]; then
  EXTRA+=(--report-to wandb --project-name "${WANDB_PROJECT:-tau2-retail}")
  export WANDB_DIR="runs"
  echo "W&B logging on (project ${WANDB_PROJECT:-tau2-retail}, run $RUN_NAME)"
fi
mkdir -p runs
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" PYTHONUNBUFFERED=1 \
  .venv/bin/mlx_lm.lora --config "$CONFIG" "${EXTRA[@]}" "$@" 2>&1 | tee "runs/train_${RUN_NAME}.log"
echo "adapter -> $ADAPTER_PATH   serve: scripts/serve_mlx.sh <base> $ADAPTER_PATH   fuse: scripts/fuse_adapter.sh $ADAPTER_PATH"
