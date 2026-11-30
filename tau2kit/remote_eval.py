"""Evaluate a model served on a rented Lambda GPU; tau2 + the user simulator stay on this Mac.

    python -m tau2kit.remote_eval --name gemma4-26b_test40_p4 --split test --trials 4 --concurrency 16

Steps: launch (or --instance-id reuse) -> scp + run scripts/remote/serve_vllm.sh (Halo's vLLM
image) -> SSH tunnel localhost:8000 -> tau2kit.evaluate against it -> terminate the box in a
`finally` block unless --keep. Cost guard: MAX_USD_PER_HR (default $4) in tau2kit.lambda_cloud.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

from tau2kit import common, lambda_cloud as lc

GEMMA_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}  # Gemma 4 recommended sampling


def _ssh(ip, cmd, **kw):
    return subprocess.run(lc.ssh_cmd(ip) + [cmd], **kw)


def _wait_ssh(ip, tries=60):
    for _ in range(tries):
        if _ssh(ip, "true", capture_output=True).returncode == 0:
            return
        time.sleep(10)
    raise RuntimeError(f"ssh to {ip} never came up")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--type", default="gpu_1x_h100_sxm5")
    ap.add_argument("--region")
    ap.add_argument("--instance-id", help="reuse a running instance instead of launching")
    ap.add_argument("--keep", action="store_true", help="do not terminate the instance at the end")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--thinking", choices=["on", "off"], default="on")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tasks-file")
    ap.add_argument("--num-tasks", type=int)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--user-llm", default=common.DEFAULT_USER_LLM)
    ap.add_argument("--user-effort", default=None)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--adapter", help="local LoRA adapter dir (e.g. adapters/<run>/checkpoint-N) to serve on top of --model")
    ap.add_argument("--adapter-name", default="sft", help="served name of the adapter (the agent model id)")
    ap.add_argument("--min-openrouter-usd", type=float, default=0.0,
                    help="refuse to launch if the OpenRouter account balance is below this (set to the expected API cost)")
    a = ap.parse_args()

    ap_min = a.min_openrouter_usd
    if a.user_llm.startswith("openrouter/") and ap_min > 0:
        bal = common.openrouter_balance()
        if bal is not None and bal < ap_min:
            sys.exit(f"OpenRouter account balance ${bal:.2f} < required ${ap_min:.2f} for this run; add credits first "
                     "(LOGBOOK 2026-11-28 19:57: a run died mid-way when credits ran out)")
        print(f"OpenRouter balance: ${bal:.2f}" if bal is not None else "OpenRouter balance: unknown")
    inst = None
    tunnel = None
    try:
        if a.instance_id:
            inst = lc.get_instance(a.instance_id)
            ip = inst["ip"]
        else:
            inst = lc.launch(a.type, a.region, name=f"tau2-{a.name}"[:60])
            ip = inst["ip"]
        _wait_ssh(ip)
        subprocess.run(["scp", "-i", str(lc.SSH_KEY), "-o", "StrictHostKeyChecking=accept-new",
                        str(common.REPO / "scripts/remote/serve_vllm.sh"), f"ubuntu@{ip}:serve_vllm.sh"], check=True)
        hf = f"HF_TOKEN={os.environ['HF_TOKEN']} " if os.environ.get("HF_TOKEN") else ""
        lora = ""
        if a.adapter:
            _ssh(ip, f"mkdir -p ~/scratch/adapters/{a.adapter_name}", check=True)
            subprocess.run(["rsync", "-az", "-e", f"ssh -i {lc.SSH_KEY} -o StrictHostKeyChecking=accept-new",
                            "--include", "adapter_config.json", "--include", "adapter_model.safetensors",
                            "--exclude", "*", str(common.REPO / a.adapter) + "/",
                            f"ubuntu@{ip}:scratch/adapters/{a.adapter_name}/"], check=True)
            if _ssh(ip, f"test -s ~/scratch/adapters/{a.adapter_name}/adapter_model.safetensors").returncode:
                raise RuntimeError("adapter did not arrive on the box")
            lora = f"LORA_NAME={a.adapter_name} "
        r = _ssh(ip, f"{hf}{lora}MODEL={a.model} TP={a.tp} bash serve_vllm.sh")
        if r.returncode:
            raise RuntimeError("remote vLLM failed to start (log above)")
        tunnel = subprocess.Popen(lc.ssh_cmd(ip)[:-1] + ["-N", "-L", f"{a.port}:localhost:8000", f"ubuntu@{ip}"])
        base = f"http://127.0.0.1:{a.port}/v1"
        for _ in range(30):
            try:
                urllib.request.urlopen(base + "/models", timeout=5)
                break
            except Exception:
                time.sleep(2)
        agent_args = {"api_base": base, "api_key": "remote", **GEMMA_SAMPLING,
                      "extra_body": {"chat_template_kwargs": {"enable_thinking": a.thinking == "on"}}}
        served = a.adapter_name if a.adapter else a.model
        cmd = [sys.executable, "-m", "tau2kit.evaluate", "--agent", f"openai/{served}", "--name", a.name,
               "--trials", str(a.trials), "--concurrency", str(a.concurrency), "--user-llm", a.user_llm,
               *(["--user-effort", a.user_effort] if a.user_effort else []),
               "--agent-args", json.dumps(agent_args)]
        cmd += ["--tasks-file", a.tasks_file] if a.tasks_file else ["--split", a.split]
        if a.num_tasks:
            cmd += ["--num-tasks", str(a.num_tasks)]
        env = {**os.environ, "LOCAL_API_BASE": base}
        subprocess.run(cmd, env=env, check=False)
    finally:
        if tunnel:
            tunnel.terminate()
        if inst and not a.keep and not a.instance_id:
            lc.terminate([inst["id"]])
        elif inst:
            print(f"instance {inst['id']} left RUNNING (billing!) - terminate: python -m tau2kit.lambda_cloud down {inst['id']}")


if __name__ == "__main__":
    main()
