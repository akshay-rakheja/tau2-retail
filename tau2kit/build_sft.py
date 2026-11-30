"""Convert successful tau2 trajectories into chat-format JSONL for MLX LoRA SFT.

    python -m tau2kit.build_sft runs/teacher_*/results.json --out data/sft

Keeps only simulations with reward == 1 (final DB state matches the task's gold
DB). Each trajectory is rendered exactly as the agent saw it at eval time:
    system = tau2 LLMAgent system prompt (instructions + retail policy)
    tools  = retail tool schemas (OpenAI format)
    then user / assistant(+tool_calls) / tool messages.

Outputs
  trajectories.jsonl  one full conversation per line (for TRL / other trainers
                      with assistant-only loss over all turns).
  train.jsonl / valid.jsonl  for `mlx_lm.lora --mask-prompt`: mlx-lm masks
                      everything except the LAST assistant message, so each
                      trajectory is expanded into one example per assistant
                      turn (prefix ending at that turn). Net effect = loss on
                      every assistant turn and nothing else (exact
                      assistant-only loss), at the price of re-encoding
                      prefixes. Split is by trajectory (no leakage).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from tau2kit import common

GREETING = "Hi! How can I help you today?"


def agent_system_prompt(policy: str) -> str:
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT

    return SYSTEM_PROMPT.format(domain_policy=policy, agent_instruction=AGENT_INSTRUCTION)


def retail_tools() -> list[dict]:
    from tau2.domains.retail.environment import get_environment

    return [t.openai_schema for t in get_environment().get_tools()]


def to_chat(sim: dict, system: str) -> list[dict]:
    msgs = [{"role": "system", "content": system}]
    for m in sim["messages"]:
        r = m["role"]
        if r == "user":
            msgs.append({"role": "user", "content": m.get("content") or ""})
        elif r == "assistant":
            out = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                out["tool_calls"] = [
                    {"id": tc["id"], "type": "function",
                     "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])}}
                    for tc in m["tool_calls"]
                ]
            msgs.append(out)
        elif r == "tool":
            msgs.append({"role": "tool", "tool_call_id": m.get("id"), "content": m.get("content") or ""})
    return msgs


def expand_turns(conv: list[dict], tools, tokenizer=None, max_tokens: int = 0) -> list[dict]:
    """One example per model-generated assistant turn (the fixed greeting is skipped).

    Examples longer than max_tokens are dropped (mlx-lm would truncate them,
    which cuts off exactly the turn we want to learn)."""
    out = []
    for i, m in enumerate(conv):
        if m["role"] != "assistant" or (i == 1 and m.get("content") == GREETING and not m.get("tool_calls")):
            continue
        ex = {"messages": conv[: i + 1], "tools": tools}
        if tokenizer is not None:
            if not _prefix_ok(tokenizer, ex):
                continue
            if max_tokens and _n_tokens(tokenizer, ex) > max_tokens:
                continue
        out.append(ex)
    return out


def _n_tokens(tok, ex) -> int:
    return len(tok.apply_chat_template(ex["messages"], tools=ex["tools"], return_dict=False))


def _prefix_ok(tok, ex) -> bool:
    """mask_prompt assumes template(msgs[:-1], gen_prompt) is a token prefix of template(msgs)."""
    full = tok.apply_chat_template(ex["messages"], tools=ex["tools"], return_dict=False)
    pre = tok.apply_chat_template(ex["messages"][:-1], tools=ex["tools"], add_generation_prompt=True, return_dict=False)
    return full[: len(pre)] == pre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--valid-frac", type=float, default=0.1)
    ap.add_argument("--tokenizer", default=common.DEFAULT_LOCAL_MODEL,
                    help="check chat-template prefix consistency with this tokenizer ('' to skip)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=12288,
                    help="drop per-turn examples longer than this (match max_seq_length in the LoRA config)")
    a = ap.parse_args()

    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    tools = retail_tools()
    convs, n_total = [], 0
    for p in a.results:
        d = json.loads(Path(p).read_text())
        for s in d["simulations"]:
            n_total += 1
            if ((s.get("reward_info") or {}).get("reward") or 0) < 1 - 1e-6:
                continue
            convs.append({"task_id": s["task_id"], "messages": to_chat(s, agent_system_prompt(s["policy"]))})
    rng = random.Random(a.seed)
    rng.shuffle(convs)
    n_valid = max(1, round(len(convs) * a.valid_frac)) if len(convs) > 1 else 0
    splits = {"valid": convs[:n_valid], "train": convs[n_valid:]}
    out = common.REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "trajectories.jsonl", "w") as f:
        for c in convs:
            f.write(json.dumps({"task_id": c["task_id"], "messages": c["messages"], "tools": tools}) + "\n")
    stats = {"simulations_in": n_total, "successful_kept": len(convs)}
    for name, cs in splits.items():
        exs = [e for c in cs for e in expand_turns(c["messages"], tools, tok, a.max_tokens)]
        with open(out / f"{name}.jsonl", "w") as f:
            for e in exs:
                f.write(json.dumps(e) + "\n")
        stats[f"{name}_trajectories"] = len(cs)
        stats[f"{name}_examples"] = len(exs)
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
