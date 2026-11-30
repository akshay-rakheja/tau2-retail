"""Optional Weights & Biases logging. No-op unless WANDB_API_KEY is set (e.g. in .env).

Env: WANDB_API_KEY, WANDB_PROJECT (default tau2-retail), WANDB_ENTITY (optional team).
Training curves come from mlx_lm.lora's built-in `--report-to wandb` (see scripts/train_sft.sh);
this module logs eval / teacher runs: pass^k, cost, latency, and a per-task table.
"""

from __future__ import annotations

import os

from tau2kit import common  # loads .env

PROJECT = os.environ.get("WANDB_PROJECT", "tau2-retail")


def enabled() -> bool:
    return bool(os.environ.get("WANDB_API_KEY"))


def log_run(summary: dict, *, name: str, job_type: str, config: dict | None = None) -> str | None:
    """Log one tau2 run summary (from tau2kit.report.summarize). Returns the run URL."""
    if not enabled():
        return None
    try:
        import wandb
    except ImportError:
        print("wandb not installed; skipping W&B logging")
        return None
    (common.RUNS / "wandb").mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        dir=str(common.RUNS),  # never write W&B run files (they hold email/paths) into the repo root
        project=PROJECT, entity=os.environ.get("WANDB_ENTITY") or None, name=name, job_type=job_type,
        config={"agent": summary["agent"], "user_sim": summary["user"], "num_tasks": summary["num_tasks"],
                "num_trials": summary["num_trials"], **(config or {})},
        reinit="finish_previous",
    )
    metrics = {f"pass^{k}": v for k, v in summary["pass_k"].items()}
    metrics |= {
        "cost/agent_usd": summary["total_agent_cost"], "cost/user_sim_usd": summary["total_user_cost"],
        "cost/total_usd": summary["total_agent_cost"] + summary["total_user_cost"],
        "latency/mean_s": summary["mean_latency_s"], "infra_errors": summary.get("infra_errors", 0),
    }
    run.summary.update(metrics)
    ks = sorted(summary["pass_k"])
    cols = ["task_id", "successes", "trials", *[f"pass^{k}" for k in ks], "agent_tokens_in/out",
            "user_tokens_in/out", "agent_usd", "user_usd", "latency_s", "agent_turns"]
    table = wandb.Table(columns=cols)
    for r in summary["rows"]:
        table.add_data(r["task_id"], r["c"], r["n"], *[r["pass_k"].get(k, 0.0) for k in ks], r["agent_tokens"],
                       r["user_tokens"], r["agent_cost"], r["user_cost"], r["latency"], r["turns"])
    run.log({"per_task": table, **metrics})
    url = run.url
    run.finish()
    return url


def main():
    """Backfill: python -m tau2kit.wandb_log runs/*/results.json [--job-type eval]"""
    import argparse
    from pathlib import Path

    from tau2kit.report import summarize

    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--job-type", default=None, help="default: 'teacher' if run name starts with teacher, else 'eval'")
    a = ap.parse_args()
    if not enabled():
        raise SystemExit("WANDB_API_KEY not set (add it to .env)")
    for p in a.results:
        name = Path(p).parent.name
        jt = a.job_type or ("teacher" if name.startswith("teacher") else "eval")
        print(name, "->", log_run(summarize(Path(p)), name=name, job_type=jt))


if __name__ == "__main__":
    main()
