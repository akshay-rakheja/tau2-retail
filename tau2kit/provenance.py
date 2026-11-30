"""Append-only experiment registry: reports/experiments.jsonl (committed to git).

Every eval / teacher / training run calls `record(...)`. One JSON object per line with
enough to reproduce or audit the run: code versions, models, args, task source, metrics,
cost, infra failures, artifacts. See docs/METHODOLOGY.md §8.

    python -m tau2kit.provenance            # print the registry as a table
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone

from tau2kit.common import REPO

REGISTRY = REPO / "reports" / "experiments.jsonl"


def _git(*args, cwd=REPO) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def code_versions() -> dict:
    tau2 = REPO / "third_party" / "tau2-bench"
    return {
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "tau2_commit": _git("rev-parse", "--short", "HEAD", cwd=tau2),
        "tau2_tag": _git("describe", "--tags", "--exact-match", cwd=tau2) or None,
    }


def judges() -> dict:
    from tau2kit import common

    return {"communicate_scorer": common.COMMUNICATE_SCORER, "communicate_judge": common.COMMUNICATE_JUDGE,
            "nl_assertions_judge": common.NL_ASSERTIONS_JUDGE}


def record(kind: str, name: str, **fields) -> dict:
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kind": kind, "name": name,
           **code_versions(), **fields}
    REGISTRY.parent.mkdir(exist_ok=True)
    with open(REGISTRY, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    return rec


def summary_fields(s: dict) -> dict:
    """The parts of tau2kit.report.summarize() worth keeping in the registry."""
    return {
        "agent": s["agent"], "user_sim": s["user"], "num_tasks": s["num_tasks"], "num_trials": s["num_trials"],
        "pass_k": {str(k): round(v, 4) for k, v in s["pass_k"].items()},
        "cost_usd": {"agent": round(s["total_agent_cost"], 4), "user_sim": round(s["total_user_cost"], 4)},
        "mean_latency_s": round(s["mean_latency_s"], 1), "terminations": s.get("terminations"),
        "infra_errors": s.get("infra_errors"), "infra_task_ids": s.get("infra_task_ids"),
        "results": str(s["results"]).replace(str(REPO) + "/", ""),
    }


def main():
    """`*` after the commit = backfilled record (commit = the one the run actually used)."""
    if not REGISTRY.exists():
        print("no experiments yet")
        return
    for line in REGISTRY.read_text().splitlines():
        r = json.loads(line)
        pk = r.get("pass_k") or {}
        commit = r.get("run_git_commit") or r.get("git_commit", "")
        commit += "*" if r.get("backfilled") else ""
        print(f"{r['ts'][:16]}  {r['kind']:8s} {r['name'][:42]:42s} {commit:9s} "
              + " ".join(f"p^{k}={v:.3f}" for k, v in pk.items())
              + (f"  infra={r['infra_errors']}" if r.get("infra_errors") else ""))


if __name__ == "__main__":
    main()
