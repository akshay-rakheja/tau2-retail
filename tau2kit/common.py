"""Shared helpers: env loading, model presets, running tau2 on a list of tasks."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
load_dotenv(REPO / ".env")
os.environ.setdefault("LITELLM_LOG", "ERROR")
warnings.filterwarnings("ignore")

LOCAL_API_BASE = os.environ.get("LOCAL_API_BASE", "http://127.0.0.1:8080/v1")
DEFAULT_LOCAL_MODEL = os.environ.get("MLX_MODEL", "mlx-community/Qwen3-4B-Instruct-2507-4bit")
# Cheap user simulator. Override with --user-llm or USER_LLM.
DEFAULT_USER_LLM = os.environ.get("USER_LLM", "anthropic/claude-haiku-5-5")
# Teacher agent for trajectory collection. Override with --teacher-llm or TEACHER_LLM.
DEFAULT_TEACHER_LLM = os.environ.get("TEACHER_LLM", "anthropic/claude-sonnet-5-5")

# communicate_info grading ("did the agent tell the user X"). tau2 v2.0.0 defaults to a
# semantic judge on openai gpt-5.5; we call the same model through OpenRouter (no OpenAI key).
# COMMUNICATE_SCORER=substring switches to the original deterministic substring match.
COMMUNICATE_SCORER = os.environ.get("COMMUNICATE_SCORER", "semantic")
COMMUNICATE_JUDGE = os.environ.get("COMMUNICATE_JUDGE", "openrouter/openai/gpt-5.5")


# NL-assertion grading ("Agent should tell the user the camera costs $481.50") is part of the
# reward for many retail test tasks. tau2 hard-wires openai gpt-5.4-mini; without an OpenAI key we
# route the same model through OpenRouter by patching the evaluator's module constant.
NL_ASSERTIONS_JUDGE = os.environ.get("NL_ASSERTIONS_JUDGE", "openrouter/openai/gpt-5.4-mini")


def _patch_nl_assertions_judge():
    if os.environ.get("OPENAI_API_KEY") and "NL_ASSERTIONS_JUDGE" not in os.environ:
        return  # official default works
    import tau2.evaluator.evaluator_nl_assertions as nl

    nl.DEFAULT_LLM_NL_ASSERTIONS = NL_ASSERTIONS_JUDGE


class EmptyAgentTurn(ValueError):
    pass


def _patch_empty_agent_turn():
    """Score an empty agent turn (no text, no tool call) as a model failure, not an infra error.

    tau2 v2.0.0 calls AssistantMessage.validate() right after generation and raises ValueError, which the
    batch runner treats as an infrastructure failure and re-runs the whole simulation - so a model that
    sometimes emits empty turns gets retried until it doesn't (optimistic scores; seen with Gemma 4
    think-off, LOGBOOK 2026-11-28 02:02). We end the simulation with AGENT_ERROR instead, which tau2's
    evaluator scores as reward 0.
    """
    from tau2.data_model.message import AssistantMessage
    from tau2.data_model.simulation import TerminationReason
    from tau2.orchestrator.orchestrator import Orchestrator

    if getattr(Orchestrator, "_tau2kit_patched", False):
        return
    orig_validate = AssistantMessage.validate

    def validate(self):
        if not (self.has_content() or self.is_tool_call()):
            raise EmptyAgentTurn(f"empty agent turn: {self}")
        return orig_validate(self)

    orig_step = Orchestrator.step

    def step(self):
        try:
            return orig_step(self)
        except EmptyAgentTurn:
            self.done = True
            self.termination_reason = TerminationReason.AGENT_ERROR

    AssistantMessage.validate = validate
    Orchestrator.step = step
    Orchestrator._tau2kit_patched = True


def openrouter_key_usage() -> float | None:
    """Ground-truth lifetime $ billed to this OpenRouter key (snapshot before/after runs to get a run's real cost)."""
    import urllib.request

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return None
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"})
        return float(json.loads(urllib.request.urlopen(req, timeout=15).read())["data"]["usage"])
    except Exception:
        return None


def openrouter_balance() -> float | None:
    """Account-level OpenRouter credit left (total_credits - total_usage), or None if unavailable."""
    import urllib.request

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return None
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/credits", headers={"Authorization": f"Bearer {key}"})
        d = json.loads(urllib.request.urlopen(req, timeout=15).read())["data"]
        return float(d["total_credits"]) - float(d["total_usage"])
    except Exception:
        return None


def communicate_scoring():
    from tau2.data_model.semantic_communication import CommunicateScoring, SemanticCommunicateSettings

    if COMMUNICATE_SCORER == "substring":
        return CommunicateScoring(scorer="substring")
    return CommunicateScoring(scorer="semantic", judge=SemanticCommunicateSettings(
        model=COMMUNICATE_JUDGE, model_args={"reasoning_effort": "low"}))


# Prompt-cache the (large, stable) system prompt + growing history on Anthropic models.
ANTHROPIC_CACHE = {
    "cache_control_injection_points": [
        {"location": "message", "role": "system"},
        {"location": "message", "index": -1},
    ]
}


def llm_args_for(model: str, *, effort: str | None = None) -> dict:
    """Default litellm kwargs for a model string.

    - local MLX server: OpenAI-compatible endpoint, greedy decoding.
    - Anthropic 5.x: no temperature (400s on these models), prompt caching on,
      optional effort (adaptive thinking + output_config.effort).
    """
    if model.startswith("openai/") and not os.environ.get("OPENAI_API_KEY"):
        return {"api_base": LOCAL_API_BASE, "api_key": "local", "temperature": 0.0}
    if model.startswith("openrouter/openai/gpt-5"):
        return {"reasoning_effort": "low"}  # = tau2 released-benchmark user-sim args (no temperature on GPT-5.x)
    if model.startswith("anthropic/"):
        args = dict(ANTHROPIC_CACHE)
        if effort:
            # pass adaptive thinking + effort directly: tau2 v2.0.0 only translates
            # reasoning_effort for opus-4.6+/fable, and litellm would send the
            # removed `thinking.type=enabled` form to 5.x models.
            args["thinking"] = {"type": "adaptive"}
            args["output_config"] = {"effort": effort}
        return args
    return {"temperature": 0.0}


def is_local(model: str) -> bool:
    return model.startswith("openai/") and not os.environ.get("OPENAI_API_KEY")


def wait_for_server(timeout_s: float = 600) -> None:
    """Block until the local OpenAI-compatible server answers /models (fail loudly otherwise)."""
    import time
    import urllib.request

    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(f"{LOCAL_API_BASE}/models", timeout=5).read()
            return
        except Exception as e:
            if time.time() - t0 > timeout_s:
                raise SystemExit(f"local model server not reachable at {LOCAL_API_BASE}: {e}\n"
                                 "start it with scripts/serve_mlx.sh")
            print(f"waiting for local server at {LOCAL_API_BASE} ...")
            time.sleep(10)


def local_model_id(model: str) -> str:
    """'mlx-community/X' -> 'openai/mlx-community/X' (litellm OpenAI-compatible route)."""
    return model if model.startswith(("openai/", "anthropic/")) else f"openai/{model}"


# $/token for models litellm's price map lacks (OpenRouter list prices, checked 2026-11-28)
OPENROUTER_PRICES = {
    "openrouter/openai/gpt-5.5": (5.0e-6, 30.0e-6, 0.5e-6),
    "openrouter/openai/gpt-5.4-mini": (0.75e-6, 4.5e-6, 0.075e-6),
}


def _register_api_prices():
    import litellm

    litellm.register_model({m: {"input_cost_per_token": i, "output_cost_per_token": o,
                                "cache_read_input_token_cost": c, "litellm_provider": "openrouter", "mode": "chat"}
                            for m, (i, o, c) in OPENROUTER_PRICES.items()})


def _register_zero_cost(model: str):
    """Tell litellm a locally served model costs $0 (silences 'model isn't mapped')."""
    if model.startswith("openai/") and not os.environ.get("OPENAI_API_KEY"):
        import litellm

        litellm.register_model({model.split("/", 1)[1]: {
            "input_cost_per_token": 0.0, "output_cost_per_token": 0.0,
            "litellm_provider": "openai", "mode": "chat"}})


def load_benchmark_tasks(split: str):
    """Official retail tasks for a split ('train' | 'test' | 'base')."""
    from tau2.domains.retail.environment import get_tasks

    return get_tasks(split)


def load_task_file(path: str | Path):
    from tau2.data_model.tasks import Task

    return [Task.model_validate(t) for t in json.loads(Path(path).read_text())]


def run(
    tasks,
    *,
    agent_llm: str,
    user_llm: str = DEFAULT_USER_LLM,
    agent_args: dict | None = None,
    user_args: dict | None = None,
    num_trials: int = 1,
    max_concurrency: int = 2,
    save_name: str,
    seed: int = 300,
    max_steps: int = 100,
):
    """Run tau2 retail (text, half-duplex) on `tasks`; results -> runs/<save_name>/results.json."""
    from tau2 import TextRunConfig
    from tau2.runner import run_tasks

    cfg = TextRunConfig(
        domain="retail",
        agent="llm_agent",
        llm_agent=agent_llm,
        llm_args_agent=agent_args if agent_args is not None else llm_args_for(agent_llm),
        user="user_simulator",
        llm_user=user_llm,
        llm_args_user=user_args if user_args is not None else llm_args_for(user_llm),
        num_trials=num_trials,
        max_concurrency=max_concurrency,
        seed=seed,
        max_steps=max_steps,
        communicate_scoring=communicate_scoring(),
        log_level="ERROR",
        max_retries=3,
        retry_delay=15.0,  # give a struggling local server time to recover before re-running a sim
        auto_resume=True,
    )
    _register_zero_cost(agent_llm)
    _patch_nl_assertions_judge()
    _patch_empty_agent_turn()
    _register_api_prices()
    save_path = RUNS / save_name / "results.json"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    return run_tasks(cfg, tasks, save_path=save_path, console_display=False), save_path
