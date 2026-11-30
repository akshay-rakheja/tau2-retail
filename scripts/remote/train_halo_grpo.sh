#!/usr/bin/env bash
# Runs ON a 2-GPU box: Halo async GRPO with the tau2-retail environment.
#   GPU1: Halo vLLM rollout server (gemma4 tool/reasoning parsers, our thinking-on template, NCCL weight sync)
#   GPU0: trainer container (halo:hopper) with tau2-bench + tau2kit installed and `tau2_retail` registered in
#         Halo's environment registry (Ray actors import the registry module, so we patch it there).
# Expects ~/tau2-retail with configs/, scripts/, tau2kit/, data/grpo/hf and .env.remote (ANTHROPIC_API_KEY, WANDB_API_KEY).
# Usage: CONFIG=configs/halo/grpo-gemma4-26b-a4b-tau2-lora.yaml bash scripts/remote/train_halo_grpo.sh [halo overrides...]
set -euo pipefail
CONFIG="${CONFIG:-configs/halo/grpo-gemma4-26b-a4b-tau2-lora.yaml}"
HALO_REF="${HALO_REF:-v1.3.0rc2}"
TRAIN_IMAGE="${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2}"
VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0rc2}"
MODEL="${MODEL:-google/gemma-4-26B-A4B-it}"
export HALO_SCRATCH="${HALO_SCRATCH:-$HOME/scratch}"; mkdir -p "$HALO_SCRATCH/hf" "$HALO_SCRATCH/tmp"
DOCKER="docker"; docker info >/dev/null 2>&1 || DOCKER="sudo docker"
docker compose version >/dev/null 2>&1 || { sudo apt-get update -qq && sudo apt-get install -y -qq docker-compose-plugin; }

# tau2-bench (pinned) for the environment
[ -d ~/tau2-retail/third_party/tau2-bench ] || git clone -q https://github.com/sierra-research/tau2-bench ~/tau2-retail/third_party/tau2-bench
git -C ~/tau2-retail/third_party/tau2-bench checkout -q 989d3285ae669e49503324bdb9981bf14fccedeb

# 1) rollout server on GPU1
[ -d ~/halo ] || git clone -q https://github.com/whitecircle/halo ~/halo
git -C ~/halo fetch -q --tags && git -C ~/halo checkout -q "$HALO_REF"
mkdir -p ~/halo/jinja-templates/tau2 && cp ~/tau2-retail/configs/templates/gemma4-thinking-on.jinja ~/halo/jinja-templates/tau2/
cd ~/halo
cat > .env <<ENV
HALO_SCRATCH=$HALO_SCRATCH
VLLM_IMAGE=$VLLM_IMAGE
VLLM_MODEL=$MODEL
VLLM_CUDA_DEVICES=1
VLLM_TP=1
VLLM_GPU_MEM=0.90
VLLM_TOOL_PARSER=gemma4
VLLM_REASONING_PARSER=gemma4
VLLM_CHAT_TEMPLATE=/jinja-templates/tau2/gemma4-thinking-on.jinja
VLLM_EXTRA_ARGS=--max-model-len 65536 --served-model-name $MODEL
ENV
$DOCKER pull -q "$VLLM_IMAGE" && $DOCKER pull -q "$TRAIN_IMAGE"
$DOCKER compose -f docker-compose.vllm.yml up -d vllm-server
for i in $(seq 1 180); do curl -sf localhost:8000/health >/dev/null && break; sleep 10; done
curl -sf localhost:8000/health >/dev/null || { $DOCKER compose -f docker-compose.vllm.yml logs --tail 100 vllm-server; exit 1; }
echo "rollout server ready"

# 2) trainer on GPU0
cd ~/tau2-retail
$DOCKER run --rm --gpus all --network host --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=64g \
  --env-file .env.remote -e CUDA_VISIBLE_DEVICES=0 -e WANDB_PROJECT=tau2-retail \
  -e HF_HOME="$HALO_SCRATCH/hf" -e TMPDIR="$HALO_SCRATCH/tmp" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e PYTHONPATH=/tau2 -e TAU2_DATA_DIR=/tau2/third_party/tau2-bench/data -e DIST_NCCL_TIMEOUT_MINUTES=60 \
  -v "$PWD:/tau2" -v "$HALO_SCRATCH:$HALO_SCRATCH" "$TRAIN_IMAGE" bash -lc "
    set -e
    pip install -q -e /tau2/third_party/tau2-bench python-dotenv rapidfuzz 'anthropic>=0.70' >/dev/null
    python - <<'PY'
import pathlib
p = pathlib.Path('/workspace/halo/environments/registry.py')
s = p.read_text()
hook = '\n# tau2-retail: register the custom environment in every process that imports the registry\ntry:\n    from tau2kit.halo_env.tau2_retail_env import register as _tau2_register\n    _tau2_register()\nexcept Exception as _e:  # noqa: BLE001\n    print(\"tau2_retail env not registered:\", _e)\n'
if 'tau2_retail' not in s:
    p.write_text(s + hook)
print('registry patched')
PY
    python -c 'from halo.environments.registry import get_registered_environments as g; assert \"tau2_retail\" in g(), g(); print(\"tau2_retail registered\")'
    cd /workspace && torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py /tau2/$CONFIG $*
  " 2>&1 | tee "grpo_$(date +%m%d_%H%M).log"
