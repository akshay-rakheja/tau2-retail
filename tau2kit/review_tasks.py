"""Answer-key validity review of synthetic tasks (Claude as reviewer).

    python -m tau2kit.review_tasks --tasks data/synthetic/tasks_hard_selected.json \
        --results runs/<rollouts>/results.json --only-not-always --out reports/review_hard29.json

For each task Gemma doesn't always solve, the reviewer sees: the retail policy, the customer script, the gold
tool calls, the DB records the task touches (user, orders, product variants), one FAILED conversation and, if any,
one WINNING conversation. It returns a verdict:
  valid      gold is the unique correct outcome given the script + policy; failures are agent mistakes
  ambiguous  a reasonable policy-following agent could end in a different DB state (script underspecified)
  invalid    gold contradicts the policy, the data or the script
Only `valid` tasks may contribute training data (`build_selfdistill --review`).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import anthropic
from pydantic import BaseModel

from tau2kit import common, provenance

TAU2_RETAIL = common.REPO / "third_party/tau2-bench/data/tau2/domains/retail"


class Review(BaseModel):
    # reason FIRST: with the verdict first, the reviewer committed to "invalid" and then argued itself to "valid" in
    # the reason (8 of 10 "invalid" verdicts on the first v4 batch, Dec 4)
    reason: str
    failure_cause: str  # what went wrong in the failed conversation (agent error / user-sim error / task issue)
    verdict: Literal["valid", "ambiguous", "invalid"]


SYSTEM = """You audit evaluation tasks for a retail customer-service agent benchmark. The grader compares the final
database state after the conversation with the state produced by the task's gold tool calls, so a task is only usable if
its gold calls are the UNIQUE correct outcome for a policy-following agent given the customer script and the data.

Decide:
- valid: the gold is correct and uniquely determined; every write argument (order, items, new variants, payment method,
  address, reason) follows from the customer script + data + policy.
- ambiguous: a reasonable, policy-following agent could legitimately end in a different final state (e.g. the script
  leaves a choice open, two variants match the description, the order of conditional steps is unclear).
- invalid: the gold violates the policy, contradicts the data, or contradicts the script.
Also say briefly what caused the failed conversation to fail (agent mistake, simulated-customer mistake, or task issue).
Be strict: when in doubt between valid and ambiguous, choose ambiguous.

<policy>
{policy}
</policy>"""


def _records(db, task):
    blob = json.dumps(task)
    import re

    orders = {o: db["orders"][o] for o in re.findall(r"#W\d{7}", blob) if o in db["orders"]}
    users = {o["user_id"]: db["users"][o["user_id"]] for o in orders.values()}
    for a in task["evaluation_criteria"]["actions"]:
        uid = (a.get("arguments") or {}).get("user_id")
        if uid in db["users"]:
            users[uid] = db["users"][uid]
    for u in list(users.values()):
        for o in u["orders"]:
            orders.setdefault(o, db["orders"][o])
    pids = {it["product_id"] for o in orders.values() for it in o["items"]}
    products = {p: {"name": db["products"][p]["name"], "variants": db["products"][p]["variants"]} for p in pids}
    return {"users": users, "orders": orders, "products": products}


def _transcript(sim, limit=14000):
    lines = []
    for m in sim["messages"]:
        if m["role"] == "tool":
            lines.append(f"TOOL RESULT: {(m.get('content') or '')[:600]}")
        elif m.get("tool_calls"):
            lines += [f"AGENT CALLS {tc['name']}({json.dumps(tc['arguments'])})" for tc in m["tool_calls"]]
        else:
            lines.append(f"{m['role'].upper()}: {m.get('content') or ''}")
    t = "\n".join(lines)
    return t if len(t) <= limit else t[:limit // 2] + "\n...[cut]...\n" + t[-limit // 2:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--results", nargs="*", default=[],
                    help="rollout results; omit to review tasks on their own (generation-time gate)")
    ap.add_argument("--only-not-always", action="store_true")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-valid-to", help="write only tasks judged valid to this tasks file")
    a = ap.parse_args()

    db = json.loads((TAU2_RETAIL / "db.json").read_text())
    tasks = {t["id"]: t for f in a.tasks for t in json.loads((common.REPO / f).read_text())}
    sims = defaultdict(list)
    for r in a.results:
        for s in json.loads((common.REPO / r).read_text())["simulations"]:
            if s.get("termination_reason") != "infrastructure_error" and s["task_id"] in tasks:
                sims[s["task_id"]].append(s)
    todo = []
    if not a.results:  # generation-time gate: review every task without transcripts
        todo = [(tid, [], []) for tid in tasks]
    for tid, ss in sims.items():
        wins = [s for s in ss if ((s.get("reward_info") or {}).get("reward") or 0) >= 1 - 1e-6]
        fails = [s for s in ss if s not in wins]
        if a.only_not_always and not fails:
            continue
        todo.append((tid, wins, fails))

    client = anthropic.Anthropic()
    system = SYSTEM.format(policy=(TAU2_RETAIL / "policy.md").read_text())
    usage = {"in": 0, "out": 0, "cache_r": 0, "cache_w": 0}

    def review(item):
        tid, wins, fails = item
        t = tasks[tid]
        body = {
            "task_id": tid, "customer_script": t["user_scenario"]["instructions"],
            "gold_calls": [{"name": x["name"], "arguments": x["arguments"]} for x in t["evaluation_criteria"]["actions"]],
            "db_records": _records(db, t),
            "solve_rate": f"{len(wins)}/{len(wins) + len(fails)}" if (wins or fails) else "not rolled out yet",
        }
        content = json.dumps(body, indent=1)
        if fails:
            content += "\n\n=== A FAILED conversation ===\n" + _transcript(fails[0])
        if wins:
            content += "\n\n=== A WINNING conversation ===\n" + _transcript(wins[0])
        r = client.messages.parse(
            model=a.model, max_tokens=16000,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            output_config={"effort": a.effort},
            messages=[{"role": "user", "content": content + "\n\nReview this task."}],
            output_format=Review)
        u = r.usage
        usage["in"] += u.input_tokens
        usage["out"] += u.output_tokens
        usage["cache_r"] += u.cache_read_input_tokens or 0
        usage["cache_w"] += u.cache_creation_input_tokens or 0
        return tid, body["solve_rate"], r.parsed_output

    with ThreadPoolExecutor(6) as ex:
        results = list(ex.map(review, todo))
    out = {tid: {"solve_rate": sr, **rv.model_dump()} for tid, sr, rv in sorted(results)}
    usd = (usage["in"] * 2 + usage["out"] * 10 + usage["cache_r"] * 0.10 + usage["cache_w"] * 2.5) / 1e6
    (common.REPO / a.out).write_text(json.dumps(out, indent=1))
    from collections import Counter

    print(json.dumps({"reviewed": len(out), "verdicts": Counter(v["verdict"] for v in out.values()),
                      "cost_usd": round(usd, 3)}, indent=1))
    for tid, v in out.items():
        print(f"{tid} {v['solve_rate']:>4} {v['verdict']:9s} {v['reason'][:150]}")
    if a.keep_valid_to:
        keep = [tasks[t] for t in sorted(out) if out[t]["verdict"] == "valid"]
        (common.REPO / a.keep_valid_to).write_text(json.dumps(keep, indent=1))
        print(f"kept {len(keep)}/{len(out)} valid tasks -> {a.keep_valid_to}")
    provenance.record("review", Path(a.out).name, model=a.model, effort=a.effort, tasks=a.tasks, results=a.results,
                      verdicts=dict(Counter(v["verdict"] for v in out.values())), cost_usd={"api": round(usd, 3)})


if __name__ == "__main__":
    main()
