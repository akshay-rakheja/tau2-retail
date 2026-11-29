"""Run tau2 retail with N trials per task and write a pass^1..pass^k report.

Examples
  # baseline smoke test: local MLX model, 10 official *test* tasks, 1 trial
  python -m tau2kit.evaluate --agent mlx-community/Qwen3-4B-Instruct-2507-4bit \
      --split test --num-tasks 10 --trials 1 --name baseline_qwen3-4b

  # pass^4 on 5 tasks
  python -m tau2kit.evaluate --agent <model> --split test --num-tasks 5 --trials 4 --name p4

  # any tasks JSON (e.g. synthetic) instead of an official split
  python -m tau2kit.evaluate --agent anthropic/claude-sonnet-5-5 --tasks-file data/synthetic/tasks.json

The local model must be served first (scripts/serve_mlx.sh). Anthropic agents
use prompt caching; user simulator defaults to a cheap Claude model.
"""

from __future__ import annotations

import argparse
import json
import time

from tau2kit import common
from tau2kit.report import summarize, to_markdown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default=common.DEFAULT_LOCAL_MODEL,
                    help="local MLX model id (served at LOCAL_API_BASE) or anthropic/<model>")
    ap.add_argument("--agent-args", help="JSON litellm kwargs for the agent (overrides the defaults)")
    ap.add_argument("--agent-effort", default=None, help="reasoning effort for Anthropic agents (low|medium|high)")
    ap.add_argument("--user-llm", default=common.DEFAULT_USER_LLM)
    ap.add_argument("--user-effort", default=None, help="reasoning effort for an Anthropic user simulator (e.g. low)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--split", default="test", choices=["train", "test", "base"])
    src.add_argument("--tasks-file")
    ap.add_argument("--num-tasks", type=int)
    ap.add_argument("--task-ids", nargs="+")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--name", required=True, help="run name -> runs/<name>/, reports/<name>.md")
    ap.add_argument("--resume-rounds", type=int, default=3,
                    help="after the run, re-run only infrastructure-failed sims up to this many times")
    a = ap.parse_args()

    tasks = common.load_task_file(a.tasks_file) if a.tasks_file else common.load_benchmark_tasks(a.split)
    if a.task_ids:
        tasks = [t for t in tasks if t.id in set(a.task_ids)]
    if a.num_tasks:
        tasks = tasks[: a.num_tasks]
    agent = common.local_model_id(a.agent)
    print(f"running {len(tasks)} tasks x {a.trials} trials | agent={agent} user={a.user_llm}")
    t0 = time.time()
    or_usage_start = common.openrouter_key_usage()
    for rnd in range(a.resume_rounds + 1):
        if common.is_local(agent):
            common.wait_for_server()
        # auto_resume: completed sims are kept; infrastructure_error sims are dropped and re-run
        _, path = common.run(
            tasks,
            agent_llm=agent,
            agent_args=json.loads(a.agent_args) if a.agent_args else common.llm_args_for(agent, effort=a.agent_effort),
            user_llm=a.user_llm,
            user_args=common.llm_args_for(a.user_llm, effort=a.user_effort),
            num_trials=a.trials,
            max_concurrency=a.concurrency,
            save_name=a.name,
            max_steps=a.max_steps,
        )
        s = summarize(path)
        if not s["infra_task_ids"]:
            break
        print(f"[round {rnd}] {len(s['infra_task_ids'])} infra-failed sims: {s['infra_task_ids']} -> resuming")
    wall = time.time() - t0
    src_desc = a.tasks_file or f"official retail `{a.split}` split"
    md = to_markdown(s, f"{a.name}")
    md = md.replace("\n\n|", f"\n- task source: {src_desc}\n- wall clock: {wall / 60:.1f} min "
                    f"(concurrency {a.concurrency})\n\n|", 1)
    out = common.REPO / "reports" / f"{a.name}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(md)
    (common.REPO / "reports" / f"{a.name}.json").write_text(
        json.dumps({k: v for k, v in s.items() if k != "rows"} | {"wall_s": wall}, indent=2))
    print(md)
    print(f"wrote {out}")
    from tau2kit import provenance, wandb_log

    url = wandb_log.log_run(s, name=a.name, job_type="eval",
                            config={"task_source": src_desc, "agent_effort": a.agent_effort,
                                    "user_effort": a.user_effort,
                                    "agent_args": {k: v for k, v in json.loads(a.agent_args or "{}").items()
                                                   if k != "api_key"}})
    if url:
        print(f"W&B: {url}")
    agent_args = {k: v for k, v in json.loads(a.agent_args or "{}").items() if k not in ("api_key", "api_base")}
    or_usage_end = common.openrouter_key_usage()
    billed = (round(or_usage_end - or_usage_start, 2) if None not in (or_usage_start, or_usage_end) else None)
    print(f"OpenRouter billed to this key during the run: ${billed} (includes any other app using the same key)")
    provenance.record("eval", a.name, openrouter_billed_usd=billed, task_source=src_desc, user_effort=a.user_effort, agent_args=agent_args or None,
                      agent_effort=a.agent_effort, max_steps=a.max_steps, concurrency=a.concurrency,
                      wall_min=round(wall / 60, 1), wandb=url, judges=provenance.judges(),
                      **provenance.summary_fields(s))


if __name__ == "__main__":
    main()
