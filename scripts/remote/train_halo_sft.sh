#!/usr/bin/env bash
# Runs ON the GPU box (Hopper): Halo SFT inside the halo:hopper image.
# Expects ~/tau2-retail with configs/ and data/sft/ (rsync'd by tau2kit.remote_train), and
# ~/tau2-retail/.env.remote holding WANDB_API_KEY / HF_TOKEN (one KEY=value per line, no quotes).
# NOTE: the image installs Halo from /workspace (editable); never mount over it (LOGBOOK 02:44).
# DRY_RUN=1 prints the resolved launch command without training (validates config + data load path).
# Usage: CONFIG=configs/halo/sft-gemma4-26b-a4b-tau2-lora.yaml bash train_halo_sft.sh
set -euo pipefail
CONFIG="${CONFIG:-configs/halo/sft-gemma4-26b-a4b-tau2-lora.yaml}"
IMAGE="${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2}"
D="${HALO_DATA:-$HOME/scratch}"; mkdir -p "$D/hf" "$D/tmp"
DOCKER="docker"; docker info >/dev/null 2>&1 || DOCKER="sudo docker"
$DOCKER pull -q "$IMAGE"
cd ~/tau2-retail
$DOCKER run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=64g \
  --env-file .env.remote -e WANDB_PROJECT="${WANDB_PROJECT:-tau2-retail}" \
  -e HF_HOME="$D/hf" -e TMPDIR="$D/tmp" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$PWD:/tau2" -v "$D:$D" -w /tau2 "$IMAGE" \
  bash -lc "halo launch sft $CONFIG ${DRY_RUN:+--dry_run}" 2>&1 | tee "train_$(date +%m%d_%H%M).log"
