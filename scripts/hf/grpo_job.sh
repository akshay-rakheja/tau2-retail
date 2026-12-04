#!/usr/bin/env bash
# Halo async GRPO as a Hugging Face Job (2x H200): the same layout as tau2kit/modal_grpo.py, built at job start.
#
# HF Jobs can't build our merged image (Docker Spaces need PRO), so this script reproduces
# configs/modal/Dockerfile.grpo inside the stock trainer image:
#   trainer        = public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2 (the job image)
#   rollout server = the python stack of halo:vllm-0.32.0-1.3.0rc2, pulled with `crane export` into /opt/vllm-venv
# Checkpoints come from and go back to the Modal volume `tau2-grpo-ckpt` (one store for both platforms).
#
# Env:  MODE=check|train   RUN=<run name>   REF=<git ref of akshay-rakheja/tau2-retail>
#       GRPO_TASKS="data/synthetic/a.json data/synthetic/b.json"   OVERRIDES="--max_steps=28 ..."
#       RESUME_FROM=<modal volume dir holding checkpoint-N dirs, e.g. grpo-v4-r1/checkpoints>  (optional)
# Secrets (job -s): OPENROUTER_API_KEY WANDB_API_KEY HF_TOKEN MODAL_TOKEN_ID MODAL_TOKEN_SECRET
set -euo pipefail
MODE="${MODE:-train}"; RUN="${RUN:?set RUN}"; REF="${REF:-feat/starter-kit}"
CONFIG="${CONFIG:-configs/halo/grpo-gemma4-26b-a4b-tau2-lora.yaml}"
GRPO_TASKS="${GRPO_TASKS:-data/synthetic/tasks_v4_learnable.json data/synthetic/tasks_grpo_learnable_clean.json}"
VLLM_IMAGE="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0rc2"
MODEL="google/gemma-4-26B-A4B-it"
OUT=/ckpt/$RUN; mkdir -p "$OUT"
export HF_HOME=/data/hf; mkdir -p "$HF_HOME"
log() { echo "[grpo_job $(date -u +%H:%M:%S)] $*"; }

# --- 1. vLLM stack (same files the Modal Dockerfile copies) --------------------------------------------------
log "pulling vLLM stack from $VLLM_IMAGE"
curl -sSL https://github.com/google/go-containerregistry/releases/download/v0.20.2/go-containerregistry_Linux_x86_64.tar.gz \
  | tar -xz -C /usr/local/bin crane
python3 -m venv --without-pip /opt/vllm-venv && rm -rf /opt/vllm-venv/lib/python3.12/site-packages
mkdir -p /tmp/vx
crane export "$VLLM_IMAGE" - | tar -x -C /tmp/vx usr/local/lib/python3.12/dist-packages opt/vllm_patches opt/nccl_compat \
  opt/gpt_oss_text_tool_parser.py opt/gpt_oss_reasoning_parser.py
mv /tmp/vx/usr/local/lib/python3.12/dist-packages /opt/vllm-venv/lib/python3.12/site-packages
cp -r /tmp/vx/opt/. /opt/ && rm -rf /tmp/vx
VLLM_PY=/opt/vllm-venv/bin/python
VLLM_ENV=(env -u PYTHONPATH -u VIRTUAL_ENV CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat
  PATH=/opt/vllm-venv/bin:$PATH VLLM_NCCL_SO_PATH=/opt/vllm-venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2
  VLLM_USE_V2_MODEL_RUNNER=1 VLLM_SERVER_DEV_MODE=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0)
(cd / && "${VLLM_ENV[@]}" $VLLM_PY -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)")

# --- 2. our code, tau2-bench, env registration, data --------------------------------------------------------
log "repo @ $REF"
git clone -q https://github.com/akshay-rakheja/tau2-retail /tau2 && git -C /tau2 checkout -q "$REF"
git clone -q https://github.com/sierra-research/tau2-bench /tau2/third_party/tau2-bench
git -C /tau2/third_party/tau2-bench checkout -q 989d3285ae669e49503324bdb9981bf14fccedeb
pip install -q -e /tau2/third_party/tau2-bench python-dotenv rapidfuzz "anthropic>=0.70" >/dev/null
python3 - <<'PY'
import pathlib
p = pathlib.Path('/workspace/halo/environments/registry.py'); s = p.read_text()
hook = ('\n# tau2-retail: register the custom environment in every process that imports the registry\n'
        'try:\n    from tau2kit.halo_env.tau2_retail_env import register as _tau2_register\n    _tau2_register()\n'
        'except Exception as _e:  # noqa: BLE001\n    print("tau2_retail env not registered:", _e)\n')
if 'tau2_retail' not in s:
    p.write_text(s + hook)
PY
export PYTHONPATH=/workspace:/tau2 TAU2_DATA_DIR=/tau2/third_party/tau2-bench/data
cd /tau2 && python3 -m tau2kit.build_grpo_data --tasks $GRPO_TASKS --out data/grpo/hf
python3 -c "from halo.environments.registry import get_registered_environments as g; assert 'tau2_retail' in g(); print('tau2_retail registered')"

# Modal client in its own venv (checkpoint transfer only)
python3 -m venv /opt/modal-venv && /opt/modal-venv/bin/pip install -q modal >/dev/null
MODAL=/opt/modal-venv/bin/modal
if [ -n "${RESUME_FROM:-}" ]; then
  log "restoring checkpoints from modal volume tau2-grpo-ckpt:$RESUME_FROM"
  mkdir -p "$OUT/checkpoints"
  for c in $($MODAL volume ls tau2-grpo-ckpt "$RESUME_FROM" | grep -o 'checkpoint-[0-9]*' | sort -t- -k2 -n | tail -1); do
    $MODAL volume get tau2-grpo-ckpt "$RESUME_FROM/$c" "$OUT/checkpoints/" --force
    log "restored $c"
  done
fi
push() { $MODAL volume put tau2-grpo-ckpt "$OUT" "/$RUN-hf" --force >/dev/null 2>&1 || log "push to modal failed"; }

if [ "$MODE" = "check" ]; then
  python3 -m pytest -q tests/test_halo_env.py 2>&1 | tail -3
  nvidia-smi -L || true
  log "check done"; exit 0
fi

# --- 3. rollout server on GPU1 + trainer on GPU0 ------------------------------------------------------------
export NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_P2P_LEVEL=NVL DIST_NCCL_TIMEOUT_MINUTES=60 \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_PROJECT=tau2-retail
(cd / && "${VLLM_ENV[@]}" $VLLM_PY -m vllm.entrypoints.cli.main serve "$MODEL" --port 8000 --tensor-parallel-size 1 \
   --gpu-memory-utilization 0.90 --dtype auto --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton \
   --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching \
   --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
   --chat-template /tau2/configs/templates/gemma4-thinking-on.jinja --max-model-len 65536 --served-model-name "$MODEL" \
   > "$OUT/vllm.log" 2>&1) &
VPID=$!
for i in $(seq 1 240); do curl -sf localhost:8000/health >/dev/null && break; kill -0 $VPID 2>/dev/null || { tail -50 "$OUT/vllm.log"; exit 1; }; sleep 10; done
curl -sf localhost:8000/health >/dev/null || { tail -80 "$OUT/vllm.log"; exit 1; }
log "rollout server ready"
( while sleep 300; do push; done ) &
RESUME_FLAG=""; [ -n "${RESUME_FROM:-}" ] && RESUME_FLAG="--resume_from_checkpoint=true"
cd /workspace
set +e
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py "/tau2/$CONFIG" \
  --output_dir="$OUT/checkpoints" --run_name="$RUN" $RESUME_FLAG ${OVERRIDES:-} 2>&1 | tee "$OUT/train.log"
RC=${PIPESTATUS[0]}
set -e
log "trainer exited $RC"
kill $VPID 2>/dev/null || true
push
exit $RC
