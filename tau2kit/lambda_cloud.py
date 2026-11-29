"""Minimal Lambda Cloud client (stdlib only). Needs LAMBDA_API_KEY in .env.

    python -m tau2kit.lambda_cloud types                 # GPU types, $/hr, regions with capacity
    python -m tau2kit.lambda_cloud ls                    # running instances + uptime + accrued $
    python -m tau2kit.lambda_cloud up gpu_1x_h100_sxm5 [--region us-east-1] [--name tau2]
    python -m tau2kit.lambda_cloud down <instance_id>|all
    python -m tau2kit.lambda_cloud ssh-key               # register ~/.ssh/tau2_lambda.pub (created if missing)

Lambda bills per minute until an instance is *terminated* (stopping it is not enough),
so `up` refuses types above MAX_USD_PER_HR (default 4.0) unless --allow-expensive, and
every launch is recorded in runs/lambda_instances.jsonl for the dashboard.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from tau2kit.common import RUNS

API = os.environ.get("LAMBDA_API_BASE", "https://cloud.lambda.ai/api/v1")
SSH_KEY = Path(os.environ.get("LAMBDA_SSH_KEY", Path.home() / ".ssh" / "tau2_lambda"))
SSH_KEY_NAME = os.environ.get("LAMBDA_SSH_KEY_NAME", "tau2-retail")
MAX_USD_PER_HR = float(os.environ.get("MAX_USD_PER_HR", "4.0"))
LEDGER = RUNS / "lambda_instances.jsonl"


class LambdaError(RuntimeError):
    pass


def _req(method: str, path: str, body: dict | None = None) -> dict:
    key = os.environ.get("LAMBDA_API_KEY")
    if not key:
        raise LambdaError("LAMBDA_API_KEY not set (add it to .env on its own line)")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method)
    req.add_header("Authorization", "Basic " + base64.b64encode(f"{key}:".encode()).decode())
    req.add_header("Content-Type", "application/json")
    req.add_header("User-Agent", "tau2kit/0.1")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise LambdaError(f"{method} {path} -> {e.code}: {e.read().decode(errors='ignore')[:400]}") from None


def instance_types() -> dict:
    return _req("GET", "/instance-types")["data"]


def instances() -> list[dict]:
    return _req("GET", "/instances")["data"]


def get_instance(iid: str) -> dict:
    return _req("GET", f"/instances/{iid}")["data"]


def ensure_ssh_key() -> str:
    if not SSH_KEY.exists():
        SSH_KEY.parent.mkdir(mode=0o700, exist_ok=True)
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-C", "tau2-retail-lambda", "-f", str(SSH_KEY)],
                       check=True, capture_output=True)
    pub = SSH_KEY.with_suffix(".pub").read_text().strip()
    existing = _req("GET", "/ssh-keys")["data"]
    if not any(k["name"] == SSH_KEY_NAME for k in existing):
        _req("POST", "/ssh-keys", {"name": SSH_KEY_NAME, "public_key": pub})
    return SSH_KEY_NAME


def _price(type_name: str) -> float:
    return instance_types()[type_name]["instance_type"]["price_cents_per_hour"] / 100


def launch(type_name: str, region: str | None = None, name: str = "tau2-retail",
           allow_expensive: bool = False) -> dict:
    types = instance_types()
    if type_name not in types:
        raise LambdaError(f"unknown type {type_name}; see `types`")
    price = types[type_name]["instance_type"]["price_cents_per_hour"] / 100
    if price > MAX_USD_PER_HR and not allow_expensive:
        raise LambdaError(f"{type_name} is ${price:.2f}/hr > MAX_USD_PER_HR={MAX_USD_PER_HR}; pass --allow-expensive")
    regions = [r["name"] for r in types[type_name]["regions_with_capacity_available"]]
    if not regions:
        raise LambdaError(f"no capacity for {type_name} right now")
    region = region if region in regions else regions[0]
    key = ensure_ssh_key()
    out = _req("POST", "/instance-operations/launch", {
        "region_name": region, "instance_type_name": type_name, "ssh_key_names": [key], "name": name})
    iid = out["data"]["instance_ids"][0]
    rec = {"id": iid, "type": type_name, "region": region, "usd_per_hr": price, "name": name,
           "launched_at": datetime.now(timezone.utc).isoformat()}
    LEDGER.parent.mkdir(exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec) + "\n")
    from tau2kit import provenance

    provenance.record("gpu", name, action="launch", instance_id=iid, type=type_name, region=region, usd_per_hr=price)
    print(f"launched {iid} ({type_name} in {region}, ${price:.2f}/hr); waiting for it to boot ...", flush=True)
    for _ in range(120):  # up to ~20 min
        inst = get_instance(iid)
        if inst.get("status") == "active" and inst.get("ip"):
            rec["ip"] = inst["ip"]
            print(f"active: ssh -i {SSH_KEY} ubuntu@{inst['ip']}", flush=True)
            return rec
        time.sleep(10)
    # never leave a billing box behind: a box stuck in boot is terminated here (LOGBOOK 2026-11-29 04:10)
    try:
        terminate([iid])
    except LambdaError as e:
        raise LambdaError(f"{iid} did not become active AND terminate failed ({e}); run `down {iid}` by hand") from None
    raise LambdaError(f"{iid} did not become active within ~20 min; terminated it")


def terminate(ids: list[str]) -> None:
    if ids == ["all"]:
        ids = [i["id"] for i in instances()]
    if not ids:
        print("nothing to terminate")
        return
    _req("POST", "/instance-operations/terminate", {"instance_ids": ids})
    with open(LEDGER, "a") as f:
        for i in ids:
            f.write(json.dumps({"id": i, "terminated_at": datetime.now(timezone.utc).isoformat()}) + "\n")
    from tau2kit import provenance

    for r in ledger_summary():
        if r["id"] in ids:
            provenance.record("gpu", r.get("name", r["id"]), action="terminate", instance_id=r["id"], type=r.get("type"),
                              hours=round(r["hours"], 3), cost_usd={"gpu": round(r["usd"], 2)})
    print("terminated:", ", ".join(ids))


def ledger_summary() -> list[dict]:
    """Per-instance uptime and cost from the local ledger (for the dashboard)."""
    if not LEDGER.exists():
        return []
    recs: dict[str, dict] = {}
    for line in LEDGER.read_text().splitlines():
        r = json.loads(line)
        recs.setdefault(r["id"], {}).update(r)
    now = datetime.now(timezone.utc)
    out = []
    for r in recs.values():
        if "launched_at" not in r:
            continue
        end = datetime.fromisoformat(r["terminated_at"]) if r.get("terminated_at") else now
        hrs = (end - datetime.fromisoformat(r["launched_at"])).total_seconds() / 3600
        out.append({**r, "hours": hrs, "usd": hrs * r.get("usd_per_hr", 0), "running": not r.get("terminated_at")})
    return out


def ssh_cmd(ip: str) -> list[str]:
    return ["ssh", "-i", str(SSH_KEY), "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=30",
            f"ubuntu@{ip}"]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("types")
    sub.add_parser("ls")
    sub.add_parser("ssh-key")
    up = sub.add_parser("up")
    up.add_argument("type")
    up.add_argument("--region")
    up.add_argument("--name", default="tau2-retail")
    up.add_argument("--allow-expensive", action="store_true")
    dn = sub.add_parser("down")
    dn.add_argument("ids", nargs="+")
    a = ap.parse_args()
    try:
        if a.cmd == "types":
            rows = sorted(instance_types().items(), key=lambda kv: kv[1]["instance_type"]["price_cents_per_hour"])
            for name, t in rows:
                regs = ",".join(r["name"] for r in t["regions_with_capacity_available"]) or "-"
                print(f"{name:28s} ${t['instance_type']['price_cents_per_hour'] / 100:6.2f}/hr  {regs}")
        elif a.cmd == "ls":
            for i in instances():
                print(i["id"], i.get("name"), i["instance_type"]["name"], i.get("status"), i.get("ip"))
            for r in ledger_summary():
                if r["running"]:
                    print(f"  ledger: {r['id']} up {r['hours']:.2f} h ~ ${r['usd']:.2f}")
        elif a.cmd == "ssh-key":
            print("registered key:", ensure_ssh_key(), "->", SSH_KEY)
        elif a.cmd == "up":
            print(json.dumps(launch(a.type, a.region, a.name, a.allow_expensive)))
        elif a.cmd == "down":
            terminate(a.ids)
    except LambdaError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
