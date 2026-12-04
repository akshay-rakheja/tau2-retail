"""Halo async GRPO on Modal: one 2x H100 container, vLLM rollout server on GPU1 + trainer on GPU0.

    # cheap CPU check of the image (imports, env registration) - no GPU
    .venv/bin/modal run tau2kit/modal_grpo.py::check
    # smoke run (detached: survives this laptop disconnecting)
    .venv/bin/modal run --detach tau2kit/modal_grpo.py::train --name grpo-smoke --overrides "--max_steps=3"
    # pull the checkpoint + log back
    .venv/bin/modal volume get tau2-grpo-ckpt grpo-smoke adapters/

Same layout as scripts/remote/train_halo_grpo.sh (Lambda), minus Docker: Modal cannot run containers inside its
containers, so configs/modal/Dockerfile.grpo merges Halo's two images (trainer image + vLLM stack in an isolated venv).
Secrets come from the Modal secret `tau2-retail` (ANTHROPIC_API_KEY, WANDB_API_KEY, OPENROUTER_API_KEY), created from
.env without printing. HF weights are cached on the `tau2-hf-cache` volume; checkpoints + logs land on `tau2-grpo-ckpt`.
Cost bound: the function timeout (TIMEOUT_H) - Modal kills the container and billing stops.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
GPU = "H100:2"
TIMEOUT_H = float(os.environ.get("TAU2_MODAL_TIMEOUT_H", "3"))
MODEL = "google/gemma-4-26B-A4B-it"
CONFIG = "configs/halo/grpo-gemma4-26b-a4b-tau2-lora.yaml"
# Which local task pool is served at the config's dataset path (/tau2/data/grpo/hf), e.g. data/grpo_learnable/hf
GRPO_DATA = os.environ.get("TAU2_GRPO_DATA", "data/grpo/hf")

image = (
    modal.Image.from_dockerfile(REPO / "configs/modal/Dockerfile.grpo", context_dir=REPO / "configs/modal")
    .env({
        "PYTHONPATH": "/workspace:/tau2",
        "TAU2_DATA_DIR": "/opt/tau2-bench/data",
        "HF_HOME": "/cache/hf",
        "WANDB_PROJECT": "tau2-retail",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "DIST_NCCL_TIMEOUT_MINUTES": "60",
        # single host, no fabric: Halo's no-fabric recipe (compose files), NVLink P2P between the two GPUs
        "NCCL_IB_DISABLE": "1",
        "NCCL_NET": "Socket",
        "NCCL_P2P_LEVEL": "NVL",
    })
    .add_local_dir(REPO / "tau2kit", "/tau2/tau2kit", ignore=["__pycache__", "*.pyc"])
    .add_local_dir(REPO / "configs", "/tau2/configs")
    .add_local_dir(REPO / GRPO_DATA, "/tau2/data/grpo/hf")
    .add_local_dir(REPO / "tests", "/tau2/tests", ignore=["__pycache__"])
    .add_local_file(REPO / "data/synthetic/tasks_hard_selected.json", "/tau2/data/synthetic/tasks_hard_selected.json")
)

app = modal.App("tau2-retail-grpo", image=image)
secret = modal.Secret.from_name("tau2-retail")
hf_cache = modal.Volume.from_name("tau2-hf-cache", create_if_missing=True)
ckpt = modal.Volume.from_name("tau2-grpo-ckpt", create_if_missing=True)

VLLM_ARGS = [
    MODEL, "--port", "8000", "--tensor-parallel-size", "1", "--gpu-memory-utilization", "0.90", "--dtype", "auto",
    "--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton",
    "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching",
    "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
    "--chat-template", "/tau2/configs/templates/gemma4-thinking-on.jinja",
    "--max-model-len", "65536", "--served-model-name", MODEL,
]


def _vllm_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    env.update({
        "CUDA_VISIBLE_DEVICES": "1",
        "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
        "PATH": "/opt/vllm-venv/bin:" + env.get("PATH", ""),
        "VLLM_NCCL_SO_PATH": "/opt/vllm-venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    })
    return env


def _wait_health(proc, log: Path, minutes: int = 40) -> None:
    import urllib.request

    for _ in range(minutes * 6):
        if proc.poll() is not None:
            sys.stdout.write(log.read_text()[-6000:])
            raise RuntimeError(f"vLLM server exited with {proc.returncode}")
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=5)
            return
        except Exception:
            time.sleep(10)
    sys.stdout.write(log.read_text()[-6000:])
    raise TimeoutError("vLLM server not healthy")


@app.function(cpu=4, memory=16384, timeout=1800, secrets=[secret])
def check():
    """CPU-only image check: both stacks import, the env registers, a task resets with the scripted customer."""
    out = subprocess.run(["/opt/vllm-venv/bin/python", "-c", "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"],
                         env=_vllm_env(), capture_output=True, text=True, cwd="/")
    print(out.stdout, out.stderr[-2000:])
    code = ("import torch, halo; from halo.environments.registry import get_registered_environments as g; "
            "assert 'tau2_retail' in g(), g(); print('trainer torch', torch.__version__, '| tau2_retail registered')")
    out2 = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd="/workspace")
    print(out2.stdout, out2.stderr[-2000:])
    t = subprocess.run([sys.executable, "-m", "pytest", "-q", "/tau2/tests/test_halo_env.py"], capture_output=True, text=True, cwd="/tau2")
    print(t.stdout[-1500:], t.stderr[-1500:])
    return out.returncode == 0 and out2.returncode == 0


@app.function(gpu=GPU, timeout=int(TIMEOUT_H * 3600), secrets=[secret], cpu=8, memory=98304,  # memory is billed on the request; 96 GiB covers weight loading + Ray actors
              volumes={"/cache/hf": hf_cache, "/ckpt": ckpt})
def train(name: str = "grpo-smoke", overrides: str = "", config: str = CONFIG):
    run_dir = Path("/ckpt") / name
    run_dir.mkdir(parents=True, exist_ok=True)
    vlog = run_dir / "vllm.log"
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)
    vproc = subprocess.Popen(["/opt/vllm-venv/bin/python", "-m", "vllm.entrypoints.cli.main", "serve", *VLLM_ARGS],
                             env=_vllm_env(), stdout=open(vlog, "w"), stderr=subprocess.STDOUT, cwd="/")
    try:
        t0 = time.time()
        _wait_health(vproc, vlog)
        print(f"rollout server ready after {time.time() - t0:.0f}s", flush=True)
        hf_cache.commit()  # keep the downloaded weights even if training fails
        args = ["torchrun", "--nproc_per_node=1", "scripts/training/grpo/environmental.py", f"/tau2/{config}",
                f"--output_dir={run_dir}/checkpoints", f"--run_name={name}", *shlex.split(overrides)]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
        tlog = run_dir / "train.log"
        # Persist checkpoints + logs every 5 min: a run killed by a spend limit or timeout keeps what it saved.
        import threading

        def _periodic_commit():
            while True:
                time.sleep(300)
                try:
                    ckpt.commit()
                except Exception as e:  # noqa: BLE001
                    print(f"periodic volume commit failed: {e}", flush=True)
        threading.Thread(target=_periodic_commit, daemon=True).start()
        with open(tlog, "w") as fh:
            p = subprocess.Popen(args, cwd="/workspace", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                sys.stdout.write(line)
                fh.write(line)
                fh.flush()
            rc = p.wait()
        print(f"trainer exited {rc}", flush=True)
        return rc
    finally:
        vproc.terminate()
        try:
            vproc.wait(timeout=60)
        except Exception:
            vproc.kill()
        ckpt.commit()
        hf_cache.commit()
