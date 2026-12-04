"""τ²-bench retail as a Halo async-GRPO environment.

One episode = one synthetic retail task:
  reset  -> a fresh retail DB for the episode + tau2's own UserSimulator (the customer); the customer's opening
            message becomes the first user turn. The system turn is tau2's stock LLMAgent prompt (instructions + policy).
  step   -> tool calls run against the episode's DB with tau2's own RetailTools (results formatted exactly like tau2's
            ToolMessage content, errors as "Error: ..."); a text turn goes to the customer simulator; the episode
            ends when the customer stops (###STOP### / transfer), like tau2's orchestrator.
  grade  -> tau2's DB check: replay the task's gold actions on a fresh DB and compare DB hashes (1.0 / 0.0).
            Synthetic tasks use reward_basis = DB, so this equals tau2's own reward.

Dataset rows: {"prompt": "<task id>", "task": "<task JSON>"} with `context_fields: [task]` in the GRPO config.
Known deviation from tau2 eval: tau2 starts with a fixed agent greeting; here the episode starts at the customer's
first message (an assistant turn not produced by the policy would push Halo to its re-tokenization fallback).
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from typing import Any

from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

COMPLETED_KEY = "completed"
STATE_KEY = "tau2_state_key"
GREETING = "Hi! How can I help you today?"


def _tau2():
    """Lazy imports: tau2 is only needed inside the environment process."""
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
    from tau2.data_model.message import AssistantMessage
    from tau2.data_model.tasks import Task
    from tau2.domains.retail.environment import get_environment
    from tau2.user.user_simulator import UserSimulator

    return AGENT_INSTRUCTION, SYSTEM_PROMPT, AssistantMessage, Task, get_environment, UserSimulator


def _tool_parameters(schema: dict) -> list[ToolParameter]:
    props = schema.get("properties", {}) or {}
    req = set(schema.get("required", []) or [])
    return [ToolParameter(name=n, type=p.get("type"), description=p.get("description", ""), required=n in req)
            for n, p in props.items()]


class Tau2RetailEnvironment(AsyncNativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 40
    # reward = the task grade only; no per-call pay (tool spam must not earn anything)
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    EMPTY_TURN_NUDGE = ("Your previous turn ended without a tool call or a message to the customer, so nothing was "
                        "recorded. Make your tool call or reply to the customer now.")
    EMPTY_TURN_NUDGE_NO_REASONING = EMPTY_TURN_NUDGE

    def __init__(self, user_llm: str = "anthropic/claude-sonnet-5-5", user_effort: str | None = "low",
                 user_simulator_factory=None, **kwargs):
        """``user_simulator_factory(task) -> tau2 user`` overrides the LLM customer (tests use a scripted one)."""
        (self._AGENT_INSTRUCTION, self._SYSTEM_PROMPT, self._AssistantMessage, self._Task, self._get_environment,
         self._UserSimulator) = _tau2()
        self.user_llm = user_llm
        self.user_args = self._user_args(user_llm, user_effort)
        self._user_factory = user_simulator_factory
        self._state: dict[str, dict[str, Any]] = {}
        probe = self._get_environment()
        self._policy = probe.get_policy()
        registry = NativeToolRegistry()
        for tool in probe.get_tools():
            schema = tool.openai_schema["function"]
            registry.register(NativeTool(
                name=schema["name"], description=schema.get("description", ""),
                parameters=_tool_parameters(schema.get("parameters", {})),
                input_schema=schema.get("parameters"),
                handler=self._make_handler(schema["name"]),
            ))
        super().__init__(tool_registry=registry, system_prompt=self._system_prompt(), **kwargs)

    # ---- setup helpers ------------------------------------------------------------------------------------------
    @staticmethod
    def _user_args(model: str, effort: str | None) -> dict:
        if model.startswith("anthropic/"):
            return {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}} if effort else {}
        if model.startswith("openrouter/openai/gpt-5"):
            return {"reasoning_effort": effort or "low"}
        if model.startswith("openai/gpt-"):
            # OpenAI direct (Akshay's OpenAI credits). The key is OPENAI_TEACHER_KEY, never OPENAI_API_KEY: tau2kit
            # treats an unset OPENAI_API_KEY as "openai/* = our own Gemma server" (see tau2kit/common.py).
            key = os.environ.get("OPENAI_TEACHER_KEY")
            if not key:
                raise RuntimeError(f"{model} as customer needs OPENAI_TEACHER_KEY")
            return {"reasoning_effort": effort or "low", "api_key": key}
        return {"temperature": 0.0}

    def _system_prompt(self) -> str:
        return self._SYSTEM_PROMPT.format(domain_policy=self._policy, agent_instruction=self._AGENT_INSTRUCTION)

    def _tau2_episode(self, trajectory: Trajectory) -> dict[str, Any]:
        return self._state[trajectory.info[STATE_KEY]]

    def _make_handler(self, name: str):
        def handler(**kwargs):
            trajectory = self.active_trajectory()
            env = self._tau2_episode(trajectory)["env"]
            try:
                result = env.use_tool(name, **kwargs)
                return env.to_json_str(result)
            except Exception as e:  # tau2 shows tool failures to the agent as "Error: <msg>"
                return f"Error: {e}"
        return handler

    @staticmethod
    def _task_from_context(context: dict[str, Any] | None):
        raw = (context or {}).get("task")
        if raw is None:
            raise ValueError("row has no 'task' column (set context_fields: [task])")
        return json.loads(raw) if isinstance(raw, str) else raw

    # ---- episode lifecycle --------------------------------------------------------------------------------------
    async def _reset_single_async(self, prompt, context=None) -> Trajectory:
        task = self._Task.model_validate(self._task_from_context(context))
        env = self._get_environment()
        if task.initial_state is not None:
            env.set_state(initialization_data=task.initial_state.initialization_data,
                          initialization_actions=task.initial_state.initialization_actions, message_history=[])
        user = (self._user_factory(task) if self._user_factory else
                self._UserSimulator(tools=None, instructions=task.user_scenario, llm=self.user_llm,
                                    llm_args=self.user_args))
        ustate = user.get_init_state()
        first, ustate = await asyncio.to_thread(user.generate_next_message,
                                                self._AssistantMessage(role="assistant", content=GREETING), ustate)
        key = uuid.uuid4().hex
        self._state[key] = {"env": env, "user": user, "user_state": ustate, "task": task,
                            "user_cost": first.cost or 0.0}
        traj = self._init_trajectory(first.content or "", context, system_prompt=self.system_prompt,
                                     extra_info={STATE_KEY: key, "task_id": task.id,
                                                 **initial_tool_counters(self.tool_budgets)})
        return traj

    async def _step_single_async(self, trajectory: Trajectory, action: str, context=None) -> StepOutcome:
        ctx = context or {}
        if ctx.get("tool_calls"):
            return await super()._step_single_async(trajectory, action, context)
        # cut or empty turns: the base's recovery (nudge + retry)
        from halo.environments.protocols.native_tool_use import CUT_TOOL_CALLS_KEY, ENGINE_CUT_FINISH_REASONS  # noqa
        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS or not action.strip():
            return self._step_without_tool_calls(trajectory, action, ctx)
        # a message to the customer: get the simulated customer's reply
        ep = self._tau2_episode(trajectory)
        reply, ep["user_state"] = await asyncio.to_thread(
            ep["user"].generate_next_message, self._AssistantMessage(role="assistant", content=action), ep["user_state"])
        ep["user_cost"] += reply.cost or 0.0
        if ep["user"].is_stop(reply):
            trajectory.info[COMPLETED_KEY] = True
            trajectory.info["final_response"] = action
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})
        trajectory.add_message(Message.user(reply.content or ""))
        return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})

    def _grade_episode(self, trajectory: Trajectory, context=None) -> EpisodeGrade:
        """tau2's DB check: completed episodes only (tau2 scores non-stop terminations 0)."""
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        ep = self._tau2_episode(trajectory)
        gold = self._get_environment()
        task = ep["task"]
        if task.initial_state is not None:
            gold.set_state(initialization_data=task.initial_state.initialization_data,
                           initialization_actions=task.initial_state.initialization_actions, message_history=[])
        for a in task.evaluation_criteria.actions or []:
            try:
                gold.use_tool(a.name, **a.arguments)
            except Exception:
                pass  # failing gold reads (e.g. a deliberately wrong zip) have no DB effect
        return EpisodeGrade(1.0 if gold.get_db_hash() == ep["env"].get_db_hash() else 0.0)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        m = super().rollout_metrics(trajectory)
        key = trajectory.info.get(STATE_KEY)
        if key in self._state:
            m["episode/user_sim_cost_usd"] = float(self._state[key]["user_cost"])
        return m

    def _release_episode(self, episode_id: int) -> None:
        traj = self._trajectories.get(episode_id)
        if traj is not None:
            self._state.pop(traj.info.get(STATE_KEY), None)
        super()._release_episode(episode_id)


def register() -> None:
    """Register `tau2_retail` with Halo's environment registry (call inside every Ray actor; see halo_patch.py)."""
    from halo.environments.registry import register_environment

    register_environment("tau2_retail", lambda c: Tau2RetailEnvironment(**c))


if os.environ.get("TAU2_RETAIL_AUTO_REGISTER") == "1":
    register()
