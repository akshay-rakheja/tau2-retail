"""Run a strong teacher agent on synthetic tasks, keep successful trajectories, build SFT data.

    python -m tau2kit.collect_teacher --tasks data/synthetic/tasks.json --num-tasks 25 \
        --teacher anthropic/claude-sonnet-5-5 --effort low --trials 1 --name teacher_sonnet55

Success = tau2's own reward == 1 (final DB state equals the DB produced by the
task's gold actions). Only those trajectories are written to data/sft/.
Never point this at official *test* tasks.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections import defaultdict

from tau2kit import common
from tau2kit.report import summarize, to_markdown


def stratified(tasks, n, seed=0):
    """Round-robin over scenario types so a small run still covers all of them."""
    by = defaultdict(list)
    for t in tasks:
        by[(t.description.notes or "").split("=")[-1]].append(t)
    rng = random.Random(seed)
    for v in by.values():
        rng.shuffle(v)
    out, keys = [], sorted(by)
    while len(out) < min(n, len(tasks)):
        for k in keys:
            if by[k] and len(out) < n:
                out.append(by[k].pop())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/synthetic/tasks.json")
    ap.add_argument("--num-tasks", type=int, default=25)
    ap.add_argument("--teacher", default=common.DEFAULT_TEACHER_LLM)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--user-llm", default=common.DEFAULT_USER_LLM)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--name", default="teacher")
    ap.add_argument("--sft-out", default="data/sft")
    a = ap.parse_args()

    tasks = common.load_task_file(a.tasks)
    test_ids = {t.id for t in common.load_benchmark_tasks("test")}
    assert not any(t.id in test_ids for t in tasks), "refusing to collect teacher data on official test tasks"
    tasks = stratified(tasks, a.num_tasks)
    print(f"teacher={a.teacher} effort={a.effort} on {len(tasks)} tasks x {a.trials} trials")
    _, path = common.run(
        tasks,
        agent_llm=a.teacher,
        agent_args=common.llm_args_for(a.teacher, effort=a.effort),
        user_llm=a.user_llm,
        num_trials=a.trials,
        max_concurrency=a.concurrency,
        save_name=a.name,
    )
    s = summarize(path)
    md = to_markdown(s, f"{a.name} (teacher on synthetic tasks)")
    (common.REPO / "reports" / f"{a.name}.md").write_text(md)
    print(md)
    from tau2kit import wandb_log

    url = wandb_log.log_run(s, name=a.name, job_type="teacher",
                            config={"task_source": a.tasks, "teacher_effort": a.effort})
    if url:
        print(f"W&B: {url}")
    subprocess.run([sys.executable, "-m", "tau2kit.build_sft", str(path), "--out", a.sft_out], check=True)
    from tau2kit import provenance

    stats = json.loads((common.REPO / a.sft_out / "stats.json").read_text())
    provenance.record("teacher", a.name, task_source=a.tasks, teacher_effort=a.effort, wandb=url,
                      judges=provenance.judges(), sft_stats=stats, **provenance.summary_fields(s))
    print(json.dumps({"pass^1": s["pass_k"].get(1), "cost": s["total_agent_cost"] + s["total_user_cost"]}))


if __name__ == "__main__":
    main()
