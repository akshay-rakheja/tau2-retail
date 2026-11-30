"""Drive the Halo tau2-retail environment with any litellm model as the agent (live smoke test, no GPU).

    .venv-halo/bin/python -m tau2kit.halo_env.drive_env --tasks data/synthetic/tasks_hard_selected.json --n 3 \
        --agent anthropic/claude-sonnet-5-5 --user anthropic/claude-sonnet-5-5

Prints per-task reward, turns, user-sim cost. Uses the real customer simulator, so it costs a few cents per task.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import litellm

from tau2kit import common
from tau2kit.halo_env.tau2_retail_env import Tau2RetailEnvironment


def _openai_messages(traj) -> list[dict]:
    out = []
    for m in traj.messages:
        d = m.to_dict()
        msg = {"role": d["role"], "content": d.get("content") or ""}
        if d.get("tool_calls"):
            msg["tool_calls"] = d["tool_calls"]
        if d["role"] == "tool":
            msg["tool_call_id"] = d.get("tool_call_id")
        out.append(msg)
    return out


async def run_task(env, task, agent, agent_args):
    ids, steps = await env.reset_async([task["id"]], [{"task": json.dumps(task)}])
    traj = env._trajectories[ids[0]]
    for turn in range(env.max_turns):
        r = await asyncio.to_thread(litellm.completion, model=agent, messages=_openai_messages(traj),
                                    tools=env.get_tools_schema(), **agent_args)
        msg = r.choices[0].message
        calls = [{"id": tc.id, "type": "function", "function": {"name": tc.function.name,
                                                                 "arguments": tc.function.arguments}}
                 for tc in (msg.tool_calls or [])][:1]  # tau2 policy: one tool call at a time
        action = "" if calls else (msg.content or "")
        ctx = {"task": json.dumps(task)}
        if calls:
            ctx["tool_calls"] = calls
        step = (await env.step_async(ids, [action], [ctx]))[0]
        if step.done:
            return step.trajectory.total_reward, turn + 1, step.trajectory
    return 0.0, env.max_turns, traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/synthetic/tasks_hard_selected.json")
    ap.add_argument("--task-ids", nargs="*")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--agent", default="anthropic/claude-sonnet-5-5")
    ap.add_argument("--user", default="anthropic/claude-sonnet-5-5")
    a = ap.parse_args()
    tasks = json.loads((common.REPO / a.tasks).read_text())
    if a.task_ids:
        tasks = [t for t in tasks if t["id"] in set(a.task_ids)]
    tasks = tasks[: a.n]
    env = Tau2RetailEnvironment(user_llm=a.user, user_effort="low", max_turns=40)
    agent_args = common.llm_args_for(a.agent, effort="low")
    for t in tasks:
        t0 = time.time()
        reward, turns, traj = asyncio.run(run_task(env, t, a.agent, agent_args))
        key = traj.info.get("tau2_state_key")
        ucost = env._state.get(key, {}).get("user_cost", 0.0)
        print(f"{t['id']}: reward={reward:.1f} turns={turns} completed={traj.info.get('completed')} "
              f"user_cost=${ucost:.4f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
