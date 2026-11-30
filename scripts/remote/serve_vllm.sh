#!/usr/bin/env bash
# Runs ON the GPU box: serve a model with Halo's vLLM image (the same server Halo's RL uses).
# Usage: MODEL=google/gemma-4-26B-A4B-it TP=1 bash serve_vllm.sh
set -euo pipefail
MODEL="${MODEL:-google/gemma-4-26B-A4B-it}"
TP="${TP:-1}"
HALO_REF="${HALO_REF:-v1.3.0rc2}"
IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0rc2}"
MAX_LEN="${MAX_LEN:-32768}"
export HALO_SCRATCH="${HALO_SCRATCH:-$HOME/scratch}"; mkdir -p "$HALO_SCRATCH"

if ! docker compose version >/dev/null 2>&1; then
  sudo apt-get update -qq && sudo apt-get install -y -qq docker-compose-plugin
fi
docker info >/dev/null 2>&1 || sudo usermod -aG docker "$USER"
DOCKER="docker"; docker info >/dev/null 2>&1 || DOCKER="sudo docker"

[ -d ~/halo ] || git clone -q https://github.com/whitecircle/halo ~/halo
git -C ~/halo fetch -q --tags && git -C ~/halo checkout -q "$HALO_REF"
$DOCKER pull -q "$IMAGE"

# Optional LoRA adapter (copied to $HALO_SCRATCH/adapters/<name> by tau2kit.remote_eval; same path inside the container)
if [ -n "${LORA_NAME:-}" ]; then
  EXTRA_ARGS="${EXTRA_ARGS:-} --enable-lora --max-lora-rank ${LORA_RANK:-64} --max-loras 1 --lora-modules ${LORA_NAME}=${HALO_SCRATCH}/adapters/${LORA_NAME}"
fi
GPUS=$(seq -s, 0 $((TP - 1)))
cd ~/halo
# compose reads ./.env itself; env vars would be dropped when docker needs sudo
cat > .env <<ENV
HALO_SCRATCH=$HALO_SCRATCH
VLLM_IMAGE=$IMAGE
VLLM_MODEL=$MODEL
VLLM_CUDA_DEVICES=$GPUS
VLLM_TP=$TP
VLLM_GPU_MEM=${GPU_MEM:-0.90}
VLLM_TOOL_PARSER=${TOOL_PARSER:-gemma4}
VLLM_REASONING_PARSER=${REASONING_PARSER:-gemma4}
VLLM_EXTRA_ARGS=--max-model-len $MAX_LEN --served-model-name $MODEL ${EXTRA_ARGS:-}
HF_TOKEN=${HF_TOKEN:-}
ENV
$DOCKER compose -f docker-compose.vllm.yml up -d vllm-server

echo "waiting for vLLM (weights download + load can take ~10 min) ..."
for i in $(seq 1 180); do
  curl -sf localhost:8000/health >/dev/null && { echo "vLLM ready"; exit 0; }
  sleep 10
done
$DOCKER compose -f docker-compose.vllm.yml logs --tail 80 vllm-server
exit 1
