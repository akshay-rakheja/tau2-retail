"""Run a Halo training job on a Lambda GPU, pull the adapter back, always terminate.

    python -m tau2kit.remote_train --name sft-gemma4-validate --config configs/halo/sft-gemma4-26b-a4b-tau2-lora.yaml \
        --types gpu_1x_h100_sxm5,gpu_1x_h100_pcie --wait --max-usd-per-hr 4.89 -- --max_steps=20

  --wait        poll Lambda every 60 s until one of --types has capacity (H100s are often sold out)
  -- <args>     passed to `halo launch sft <config>` (override YAML keys, e.g. --max_steps=20)

Logged: reports/experiments.jsonl (kind=train: config + sha256, data stats, instance, hours, GPU $, outcome,
error tail on failure, W&B project), runs/train_<name>.log (full remote log), adapters/<name>/ (LoRA).
Secrets: only WANDB_API_KEY / HF_TOKEN are sent, over ssh stdin into ~/tau2-retail/.env.remote (chmod 600).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

from tau2kit import common, lambda_cloud as lc, provenance

RSYNC_SSH = f"ssh -i {lc.SSH_KEY} -o StrictHostKeyChecking=accept-new"


def wait_for_capacity(types: list[str], max_usd: float, poll_s: int = 60, max_hours: float = 12) -> str:
    t0 = time.time()
    while time.time() - t0 < max_hours * 3600:
        avail = lc.instance_types()
        for t in types:
            it = avail.get(t)
            if it and it["regions_with_capacity_available"] and it["instance_type"]["price_cents_per_hour"] / 100 <= max_usd:
                return t
        print(f"[{time.strftime('%H:%M')}] no capacity for {types}; retrying in {poll_s}s", flush=True)
        time.sleep(poll_s)
    raise lc.LambdaError(f"no capacity for {types} within {max_hours} h")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--config", default="configs/halo/sft-gemma4-26b-a4b-tau2-lora.yaml")
    ap.add_argument("--types", default="gpu_1x_h100_sxm5,gpu_1x_h100_pcie")
    ap.add_argument("--max-usd-per-hr", type=float, default=lc.MAX_USD_PER_HR)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--data", default="data/sft")
    ap.add_argument("--image", help="Halo training image (default: hopper; use ...:blackwell-1.3.0rc2 on A100/A6000/4090)")
    ap.add_argument("--script", default="scripts/remote/train_halo_sft.sh",
                    help="remote launcher (train_halo_grpo.sh for GRPO on a 2-GPU box)")
    ap.add_argument("--secrets", default="WANDB_API_KEY,HF_TOKEN",
                    help="comma-separated env vars sent to the box (GRPO also needs ANTHROPIC_API_KEY for the customer)")
    ap.add_argument("halo_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    halo_args = [x for x in a.halo_args if x != "--"]
    lc.MAX_USD_PER_HR = a.max_usd_per_hr
    types = a.types.split(",")

    cfg = common.REPO / a.config
    out_dir = common.RUNS / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = common.RUNS / f"train_{a.name}.log"  # dashboard picks up runs/train_*.log
    base = dict(script=a.script, image=a.image, config=a.config, config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest()[:16],
                halo_args=halo_args, data=a.data,
                data_stats=json.loads((common.REPO / a.data / "stats.json").read_text())
                if (common.REPO / a.data / "stats.json").exists() else None,
                wandb_project=os.environ.get("WANDB_PROJECT", "tau2-retail"))
    inst, t_start, outcome, err = None, time.time(), "failed", None
    try:
        while True:
            t = wait_for_capacity(types, a.max_usd_per_hr) if a.wait else types[0]
            try:
                inst = lc.launch(t, name=f"tau2-{a.name}"[:60], allow_expensive=True)
                break
            except lc.LambdaError as e:
                # capacity shown in /instance-types can vanish before the launch call lands: keep waiting
                if a.wait and "insufficient-capacity" in str(e):
                    print(f"[{time.strftime('%H:%M')}] lost the race for {t}; back to waiting", flush=True)
                    time.sleep(30)
                    continue
                raise
        t_start = time.time()  # bill from launch, not from the capacity wait
        ip = inst["ip"]
        for _ in range(60):
            if subprocess.run(lc.ssh_cmd(ip) + ["true"], capture_output=True).returncode == 0:
                break
            time.sleep(10)
        subprocess.run(lc.ssh_cmd(ip) + ["mkdir -p ~/tau2-retail"], check=True)
        subprocess.run(["rsync", "-az", "-e", RSYNC_SSH, "--relative", "configs", "scripts/remote", "tau2kit", a.data,
                        f"ubuntu@{ip}:tau2-retail/"], cwd=common.REPO, check=True)
        # rsync has been seen to "succeed" without copying (LOGBOOK 03:30): verify, retry once
        chk = f"test -f ~/tau2-retail/{a.config} && test -d ~/tau2-retail/{a.data} && test -n \"$(ls -A ~/tau2-retail/{a.data})\""
        if subprocess.run(lc.ssh_cmd(ip) + [chk]).returncode:
            subprocess.run(["rsync", "-az", "-e", RSYNC_SSH, "--relative", "configs", "scripts/remote", a.data,
                            f"ubuntu@{ip}:tau2-retail/"], cwd=common.REPO, check=True)
            subprocess.run(lc.ssh_cmd(ip) + [chk], check=True)
        secrets = "".join(f"{k}={os.environ[k]}\n" for k in a.secrets.split(",") if os.environ.get(k))
        subprocess.run(lc.ssh_cmd(ip) + ["umask 077 && cat > ~/tau2-retail/.env.remote"], input=secrets.encode(),
                       check=True)
        # CONFIG is word-split into `halo launch sft <config> <overrides...>` on the box
        img = f"HALO_IMAGE={a.image} " if a.image else ""
        remote = f"cd ~/tau2-retail && {img}CONFIG='{' '.join([a.config, *halo_args])}' bash {a.script}"
        with open(log_path, "w") as lf:
            p = subprocess.Popen(lc.ssh_cmd(ip) + [remote], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                sys.stdout.write(line)
                lf.write(line)
            rc = p.wait()
        ckpt = "tau2-retail/" + (cfg.read_text().split("output_dir:")[1].split()[0]).removeprefix("/tau2/")
        subprocess.run(["rsync", "-az", "-e", RSYNC_SSH, "--exclude", "*optimizer*", "--exclude", "global_step*",
                        f"ubuntu@{ip}:{ckpt}/", str(common.REPO / "adapters" / a.name) + "/"], check=False)
        outcome = "succeeded" if rc == 0 else f"failed (exit {rc})"
        if rc:
            err = "".join(log_path.read_text().splitlines(keepends=True)[-40:])
    except Exception as e:  # noqa: BLE001 - record any failure
        err = f"{type(e).__name__}: {e}"
        raise
    finally:
        hours = (time.time() - t_start) / 3600
        if inst and not a.keep:
            lc.terminate([inst["id"]])
        provenance.record("train", a.name, outcome=outcome, error_tail=err, instance=inst and {
            k: inst.get(k) for k in ("id", "type", "region", "usd_per_hr")},
            hours=round(hours, 3), cost_usd={"gpu": round(hours * (inst or {}).get("usd_per_hr", 0), 2)},
            log=str(log_path.relative_to(common.REPO)), adapter=f"adapters/{a.name}", **base)
        print(f"[remote_train] {outcome}; log: {log_path}")


if __name__ == "__main__":
    main()
