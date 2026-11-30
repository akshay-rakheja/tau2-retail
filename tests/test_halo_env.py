"""CPU tests for the Halo tau2-retail environment (scripted customer, no API calls).

    .venv-halo/bin/python -m pytest tests/test_halo_env.py -q
"""

import asyncio
import json
from pathlib import Path

import pytest

from tau2.data_model.message import UserMessage
from tau2kit.halo_env.tau2_retail_env import Tau2RetailEnvironment

REPO = Path(__file__).resolve().parents[1]
WRITES = {"cancel_pending_order", "exchange_delivered_order_items", "return_delivered_order_items",
          "modify_pending_order_items", "modify_pending_order_address", "modify_pending_order_payment",
          "modify_user_address"}


class ScriptedUser:
    """Opens with a fixed request, then stops as soon as the agent says anything."""

    def __init__(self, opening):
        self.opening = opening

    def get_init_state(self, message_history=None):
        return {"turn": 0}

    def generate_next_message(self, message, state):
        state = {"turn": state["turn"] + 1}
        text = self.opening if state["turn"] == 1 else "Thanks, that's all. ###STOP###"
        return UserMessage(role="user", content=text), state

    @classmethod
    def is_stop(cls, message):
        return "###STOP###" in (message.content or "")


def _task_with_writes():
    for f in ("data/synthetic/tasks_hard_selected.json", "data/synthetic/tasks.json"):
        p = REPO / f
        if p.exists():
            for t in json.loads(p.read_text()):
                if any(a["name"] in WRITES for a in t["evaluation_criteria"]["actions"]):
                    return t
    pytest.skip("no synthetic task with writes available")


def _call(i, a):
    return {"id": f"call_{i}", "type": "function", "function": {"name": a["name"], "arguments": json.dumps(a["arguments"])}}


def _run(actions_per_turn, task):
    env = Tau2RetailEnvironment(user_simulator_factory=lambda t: ScriptedUser("I need help with my order."))

    async def go():
        ids, steps = await env.reset_async([task["id"]], [{"task": json.dumps(task)}])
        traj = steps[0].trajectory if hasattr(steps[0], "trajectory") else None
        for i, a in enumerate(actions_per_turn):
            await env.step_async(ids, [""], [{"tool_calls": [_call(i, a)], "task": json.dumps(task)}])
        final = await env.step_async(ids, ["Your request has been completed."], [{"task": json.dumps(task)}])
        return env, ids, final[0], traj

    return asyncio.run(go())


def test_gold_actions_score_one():
    task = _task_with_writes()
    env, ids, final, _ = _run(task["evaluation_criteria"]["actions"], task)
    assert final.done
    assert final.trajectory.total_reward == pytest.approx(1.0)


def test_no_changes_score_zero():
    task = _task_with_writes()
    reads = [a for a in task["evaluation_criteria"]["actions"] if a["name"] not in WRITES]
    env, ids, final, _ = _run(reads, task)
    assert final.done
    assert final.trajectory.total_reward == pytest.approx(0.0)


def test_tool_error_is_tau2_format_and_system_prompt_is_tau2():
    task = _task_with_writes()
    bad = {"name": "get_order_details", "arguments": {"order_id": "#W0000000"}}
    env, ids, final, _ = _run([bad], task)
    msgs = final.trajectory.messages
    assert msgs[0].role == "system" and "<policy>" in msgs[0].content
    tool_msgs = [m for m in msgs if m.role == "tool"]
    assert tool_msgs and tool_msgs[0].content.startswith("Error:")
    assert env.get_tools_schema() and len(env.get_tools_schema()) == 16
