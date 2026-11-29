"""Stop a running eval if its API spend (actual or projected) exceeds a cap.

    python -m tau2kit.budget_guard --run <name> --cap 30 --total 160 --pattern "remote_eval --name <name>"

Every 60 s: reads runs/<run>/results.json (finished sims), computes actual API $ (agent + user sim)
and projected $ = actual / done * total. After --min-done sims, if projected or actual > cap:
SIGINT the eval processes (so remote_eval's `finally` terminates the GPU box), then make sure any
instance recorded for the run is terminated. Writes the decision to reports/experiments.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time

from tau2kit import provenance
from tau2kit.common import RUNS
from tau2kit.report import _msg_cost


def spend(run: str):
    try:
        d = json.loads((RUNS / run / "results.json").read_text())
    except Exception:
        return 0, 0.0
    sims = [s for s in d.get("simulations", []) if s.get("termination_reason") != "infrastructure_error"]
    usd = sum((s.get("agent_cost") or _msg_cost(s.get("messages"), "assistant"))
              + (s.get("user_cost") or _msg_cost(s.get("messages"), "user")) for s in sims)
    return len(sims), usd


def pids(pattern: str) -> list[int]:
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out if int(p) != os.getpid()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--total", type=int, required=True, help="expected number of sims")
    ap.add_argument("--pattern", required=True, help="pgrep -f pattern of the processes to stop")
    ap.add_argument("--min-done", type=int, default=16)
    ap.add_argument("--stall-min", type=int, default=15,
                    help="stop if no new finished sim for this many minutes while the eval runs (e.g. provider out of credits)")
    a = ap.parse_args()
    last_done, last_change = -1, time.time()
    while True:
        time.sleep(60)
        alive = pids(a.pattern)
        done, usd = spend(a.run)
        proj = usd / done * a.total if done else 0.0
        print(f"[{time.strftime('%H:%M')}] {a.run}: {done}/{a.total} sims, ${usd:.2f} spent, projected ${proj:.2f} "
              f"(cap ${a.cap:.0f})", flush=True)
        if not alive:
            print("eval finished; guard exiting")
            return
        if done != last_done:
            last_done, last_change = done, time.time()
        stalled = (time.time() - last_change) / 60 > a.stall_min
        if usd > a.cap or (done >= a.min_done and proj > a.cap) or stalled:
            why = (f"STALL: no finished sim in {a.stall_min} min" if stalled else
                   f"BUDGET STOP: actual ${usd:.2f} / projected ${proj:.2f} > cap ${a.cap}")
            print(why, flush=True)
            for p in pids("tau2kit.evaluate --agent") + alive:
                try:
                    os.kill(p, signal.SIGINT)
                except ProcessLookupError:
                    pass
            time.sleep(60)
            # tau2's thread pool can ignore SIGINT (seen 2026-11-28): escalate, then terminate the box directly
            for p in pids("tau2kit.evaluate --agent") + pids(a.pattern):
                try:
                    os.kill(p, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            from tau2kit import lambda_cloud as lc

            running = [r["id"] for r in lc.ledger_summary() if r["running"] and a.run in r.get("name", "")]
            if running:
                lc.terminate(running)
            provenance.record("budget_stop", a.run, reason=why, cap_usd=a.cap, spent_usd=round(usd, 2), projected_usd=round(proj, 2),
                              sims_done=done, sims_total=a.total)
            return


if __name__ == "__main__":
    main()
