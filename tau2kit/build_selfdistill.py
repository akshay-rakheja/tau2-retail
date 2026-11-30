"""Self-distillation SFT data: Gemma's own winning trajectories, with Gemma's own reasoning.

    python -m tau2kit.build_selfdistill runs/<rollout_run>/results.json --out data/sft_selfdistill

Selection (per task, from n sampled trials):
  - tasks solved 0/n           -> dropped (possibly broken/unsolvable; listed in stats)
  - tasks solved 1..n-1 ("sometimes") -> all winning trajectories kept  (where pass^k is lost)
  - tasks solved n/n           -> at most --cap-easy winning trajectories
Holdout: --valid-frac of *tasks* (not rows) go to the validation split.

Row format (mirrors inference exactly, see LOGBOOK 2026-11-28 "self-distillation data design"):
  one row per selected assistant turn; history = everything before it, with NO reasoning on earlier assistant
  turns (tau2 never sends reasoning back to the model); the target turn carries Gemma's own `reasoning_content`
  (from the vLLM response saved in raw_data). Halo trains only that last assistant turn
  (`train_on_last_assistant_only: true`), rendered with configs/templates/gemma4-thinking-on.jinja.
Turn sampling per trajectory: every write tool call, every agent message right before a write (the
confirmation turn), the first agent action after each user message, plus up to --extra-turns others.
Every row records its source (run, simulation id, task, trial, turn) for the audit.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from tau2kit import common
from tau2kit.build_sft import agent_system_prompt, retail_tools

WRITE_TOOLS = {
    "cancel_pending_order", "exchange_delivered_order_items", "return_delivered_order_items",
    "modify_pending_order_items", "modify_pending_order_address", "modify_pending_order_payment",
    "modify_user_address", "transfer_to_human_agents",
}
GREETING = "Hi! How can I help you today?"


def reasoning_of(m: dict) -> str | None:
    try:
        msg = (m.get("raw_data") or {})["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return None
    r = msg.get("reasoning_content") or msg.get("reasoning")
    return r.strip() if isinstance(r, str) and r.strip() else None


def to_chat(sim: dict) -> tuple[list[dict], list[str | None]]:
    """OpenAI-format messages (no reasoning anywhere) + parallel list of each message's reasoning."""
    msgs = [{"role": "system", "content": agent_system_prompt(sim["policy"])}]
    reasons: list[str | None] = [None]
    for m in sim["messages"]:
        r = m["role"]
        if r == "user":
            msgs.append({"role": "user", "content": m.get("content") or ""})
            reasons.append(None)
        elif r == "assistant":
            out = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                out["tool_calls"] = [{"id": tc["id"], "type": "function",
                                      "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                                     for tc in m["tool_calls"]]
            msgs.append(out)
            reasons.append(reasoning_of(m))
        elif r == "tool":
            msgs.append({"role": "tool", "tool_call_id": m.get("id"), "content": m.get("content") or ""})
            reasons.append(None)
    return msgs, reasons


def pick_turns(msgs: list[dict], rng: random.Random, extra: int) -> list[int]:
    idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"
           and not (i == 1 and m.get("content") == GREETING and not m.get("tool_calls"))]
    must = set()
    for j, i in enumerate(idx):
        names = {tc["function"]["name"] for tc in msgs[i].get("tool_calls") or []}
        if names & WRITE_TOOLS:
            must.add(i)
            prev = [k for k in idx if k < i and not msgs[k].get("tool_calls")]
            if prev:
                must.add(prev[-1])  # the confirmation message before the write
        if msgs[i - 1]["role"] == "user":
            must.add(i)  # first agent action after each user message
    rest = [i for i in idx if i not in must]
    rng.shuffle(rest)
    return sorted(must | set(rest[:extra]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default="data/sft_selfdistill")
    ap.add_argument("--cap-easy", type=int, default=2)
    ap.add_argument("--extra-turns", type=int, default=3)
    ap.add_argument("--valid-frac", type=float, default=0.1)
    ap.add_argument("--require-reasoning", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--review", nargs="*", default=[],
                    help="review_tasks outputs; any reviewed task whose verdict != valid is excluded entirely")
    ap.add_argument("--easy-frac", type=float, default=0.5,
                    help="max fraction of trajectories that come from always-solved tasks (sampled down to fit)")
    ap.add_argument("--upsample-sometimes", type=int, default=2,
                    help="repeat each winning trajectory of a 'sometimes' task this many times")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    test_ids = {t.id for t in common.load_benchmark_tasks("test")}

    verdicts = {}
    for f in a.review:
        verdicts.update({k: v["verdict"] for k, v in json.loads((common.REPO / f).read_text()).items()})
    by_task: dict[str, list] = defaultdict(list)
    for p in a.results:
        d = json.loads(Path(p).read_text())
        for s in d["simulations"]:
            if s.get("termination_reason") == "infrastructure_error":
                continue
            assert s["task_id"] not in test_ids, f"test task {s['task_id']} in rollouts"
            by_task[s["task_id"]].append((p, s))

    tasks = sorted(by_task)
    rng.shuffle(tasks)
    n_valid = max(1, round(len(tasks) * a.valid_frac))
    valid_tasks = set(tasks[:n_valid])
    tools = retail_tools()
    stats = {"tasks": len(tasks), "solve_hist": defaultdict(int), "dropped_never_solved": [],
             "trajectories": {"train": 0, "valid": 0}, "rows": {"train": 0, "valid": 0},
             "turns_missing_reasoning_skipped": 0}
    out = common.REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    files = {k: open(out / f"{k}.jsonl", "w") for k in ("train", "valid")}
    stats["excluded_by_review"] = {}
    sometimes, easy = [], []
    for tid in sorted(by_task):
        sims = by_task[tid]
        wins = [(p, s) for p, s in sims if ((s.get("reward_info") or {}).get("reward") or 0) >= 1 - 1e-6]
        stats["solve_hist"][f"{len(wins)}/{len(sims)}"] += 1
        if tid in verdicts and verdicts[tid] != "valid":
            stats["excluded_by_review"][tid] = verdicts[tid]
            continue
        if not wins:
            stats["dropped_never_solved"].append(tid)
            continue
        if len(wins) == len(sims):
            easy.append((tid, wins[: a.cap_easy]))
        else:
            sometimes.append((tid, wins * a.upsample_sometimes))
    n_some = sum(len(w) for _, w in sometimes)
    max_easy = int(n_some * a.easy_frac / (1 - a.easy_frac)) if a.easy_frac < 1 else 10**9
    rng.shuffle(easy)
    kept_easy, n_easy = [], 0
    for tid, w in easy:
        if n_easy + len(w) > max_easy:
            break
        kept_easy.append((tid, w))
        n_easy += len(w)
    stats["sometimes_tasks"] = len(sometimes)
    stats["sometimes_trajectories_after_upsample"] = n_some
    stats["easy_tasks_available"] = len(easy)
    stats["easy_tasks_kept"] = len(kept_easy)
    for tid, wins in sometimes + kept_easy:
        split = "valid" if tid in valid_tasks else "train"
        for p, s in wins:
            msgs, reasons = to_chat(s)
            stats["trajectories"][split] += 1
            for i in pick_turns(msgs, rng, a.extra_turns):
                if a.require_reasoning and not reasons[i]:
                    stats["turns_missing_reasoning_skipped"] += 1
                    continue
                target = dict(msgs[i])
                if reasons[i]:
                    target["reasoning_content"] = reasons[i]
                row = {"messages": msgs[:i] + [target], "tools": tools,
                       "source": {"results": str(p), "sim_id": s["id"], "task_id": tid, "trial": s.get("trial"),
                                  "turn": i, "reward": s["reward_info"]["reward"]}}
                files[split].write(json.dumps(row) + "\n")
                stats["rows"][split] += 1
    for f in files.values():
        f.close()
    stats["solve_hist"] = dict(stats["solve_hist"])
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
