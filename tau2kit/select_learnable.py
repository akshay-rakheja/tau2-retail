"""Pick GRPO-learnable tasks from a difficulty run and check that their failures are the agent's fault.

    python -m tau2kit.select_learnable --tasks data/synthetic/tasks_v4_valid.json \
        --results runs/gemma4-26b_v4_x4_gpt55user/results.json [more results] \
        --plans data/synthetic/tasks_v4.plans.json --out data/synthetic/tasks_v4_learnable.json \
        --report reports/v4_learnable_selection.json

1. Count passes per task over all given runs (infra errors excluded).
2. Candidates: tasks passed at least once but not always, plus never-passed tasks (kept only under the strict rule).
3. For every candidate, each DISTINCT failure (distinct set of database writes) is attributed by an LLM reviewer that
   sees the policy, the customer script, the answer key, the deterministic write diff and the transcript:
       agent     wrote without the customer's approval of the complete final action, wrong arguments, wrong numbers,
                 transfer, missed a request the customer raised
       customer  the simulated customer broke its script (approved something it doesn't finally want, never raised a
                 request, misapplied its own condition although the agent's numbers were right)
       task      script/rules contradictory or ambiguous, or the answer key is not the unique correct outcome
       grader    the agent's writes are equivalent to the key but were scored 0
4. Keep rule: no `task` or `grader` failure; at least half of the failures are `agent`. Never-passed tasks are kept
   only if EVERY failure is `agent` with high confidence (at most --max-zero of them).
Transcripts go to the LLM reviewer only. The report holds labels plus short evidence quotes; strip the quotes (or
keep the report under data_private/) before committing, since model-generated conversation text is not published.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from pydantic import BaseModel

from tau2kit import common, provenance
from tau2kit.label_failures import _calls, _fmt_call, _won, diff_writes, transcript
from tau2kit.step4 import WRITE_TOOLS

TAU2_RETAIL = common.REPO / "third_party/tau2-bench/data/tau2/domains/retail"


class Label(BaseModel):
    fault: Literal["agent", "customer", "task", "grader"]
    confidence: Literal["high", "medium", "low"]
    first_wrong_msg_index: int
    what_happened: str
    evidence: list[str]


SYSTEM = """You attribute failures of a retail customer-service agent on a synthetic evaluation task. The grader
compares the final database with the one produced by the answer key's write calls. You get the customer script (what
the simulated customer was told, including numbered behaviour rules), the answer key, a deterministic diff of the
agent's writes against the key, and the transcript ([i] = message index; THINKS = the agent's private reasoning).

Decide whose fault the failure is:
- agent: the agent made a database write without the customer's explicit approval of the complete, final action
  (e.g. it asked "confirm + which payment method?" and wrote as soon as a method was named), used wrong arguments,
  gave the customer wrong facts or numbers, transferred to a human while valid requests remained, refused something
  the policy allows, or skipped a request the customer raised.
- customer: the simulated customer broke its own script: approved an action it does not finally want, never raised a
  scripted request although nothing stopped it, changed something the script doesn't mention, or misapplied its own
  condition even though the agent's facts were correct. If the agent ALSO wrote without proper approval and that
  write is what differs from the key, the fault is the agent's.
- task: the script or its rules are contradictory, ambiguous or contradict the data, or the answer key is not the
  unique correct outcome for a policy-following agent.
- grader: the agent's writes are equivalent to the key yet it was scored as failed.
Give the index of the first message where things went wrong, 1-3 short quoted pieces of evidence, and two sentences
on what happened. Be strict and specific.

<policy>
{policy}
</policy>"""


def _sig(s):
    return json.dumps([(n, a) for _, n, a, _, err in _calls(s) if n in WRITE_TOOLS and not err], sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--plans")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-zero", type=int, default=8, help="max never-passed tasks to keep")
    ap.add_argument("--min-trials", type=int, default=4)
    a = ap.parse_args()
    import anthropic

    tasks = {t["id"]: t for f in a.tasks for t in json.loads((common.REPO / f).read_text())}
    plans = json.loads((common.REPO / a.plans).read_text()) if a.plans else {}
    official = {t.id for t in common.load_benchmark_tasks("base")}
    assert not set(tasks) & official, "official task in selection"
    by = defaultdict(list)
    for r in a.results:
        for s in json.loads((common.REPO / r).read_text())["simulations"]:
            if s.get("termination_reason") != "infrastructure_error" and s["task_id"] in tasks:
                by[s["task_id"]].append(s)
    hist = Counter()
    cands = {}
    for tid, ss in by.items():
        if len(ss) < a.min_trials:
            continue
        w = sum(_won(s) for s in ss)
        hist[f"{w}/{len(ss)}"] += 1
        if w < len(ss):
            cands[tid] = ss

    client = anthropic.Anthropic()
    system = SYSTEM.format(policy=(TAU2_RETAIL / "policy.md").read_text())
    usage = Counter()
    jobs = []
    for tid, ss in cands.items():
        seen = {}
        for s in ss:
            if not _won(s):
                seen.setdefault(_sig(s), []).append(s)
        jobs += [(tid, group) for group in seen.values()]

    def label(job):
        tid, group = job
        s, t = group[0], tasks[tid]
        gold = [(x["name"], x["arguments"]) for x in t["evaluation_criteria"]["actions"] if x["name"] in WRITE_TOOLS]
        agent = [(n, ar) for _, n, ar, _, err in _calls(s) if n in WRITE_TOOLS and not err]
        errs = [_fmt_call(n, ar) for _, n, ar, _, err in _calls(s) if n in WRITE_TOOLS and err]
        first, summary = diff_writes(gold, agent)
        ins = t["user_scenario"]["instructions"]
        body = "\n".join([
            f"# task {tid} (trap: {(plans.get(tid) or {}).get('trap')}; termination: {s.get('termination_reason')})",
            "## Customer script", f"reason_for_call: {ins['reason_for_call']}",
            f"task_instructions: {ins['task_instructions']}", f"known_info: {ins['known_info']}",
            "## Answer key writes"] + [_fmt_call(*g) for g in gold] + [
            "## Agent's successful writes"] + ([_fmt_call(*g) for g in agent] or ["(none)"]) + [
            "## Agent's write attempts that errored"] + (errs or ["(none)"]) + [
            f"## Deterministic diff: first divergence {json.dumps(first)}; summary {json.dumps(summary)}",
            "## Transcript", transcript(s, tool_chars=700, think_chars=500)])
        r = client.messages.parse(
            model=a.model, max_tokens=8000,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            output_config={"effort": a.effort},
            messages=[{"role": "user", "content": body + "\n\nAttribute this failure."}], output_format=Label)
        u = r.usage
        usage.update({"in": u.input_tokens, "out": u.output_tokens, "cache_r": u.cache_read_input_tokens or 0,
                      "cache_w": u.cache_creation_input_tokens or 0})
        return tid, len(group), [x["id"][:8] for x in group], r.parsed_output, summary

    with ThreadPoolExecutor(6) as ex:
        labelled = list(ex.map(label, jobs))
    per = defaultdict(list)
    for tid, n, sims, lab, summary in labelled:
        per[tid].append({"n_failures": n, "sims": sims, "same_writes_as_key": summary["same_multiset"],
                         **lab.model_dump()})

    report, keep, zero = {}, [], []
    for tid, ss in sorted(cands.items()):
        w, n = sum(_won(s) for s in ss), len(ss)
        faults = Counter()
        for g in per[tid]:
            faults[g["fault"]] += g["n_failures"]
        nf = n - w
        ok = not faults["task"] and not faults["grader"] and faults["agent"] * 2 >= nf
        if w == 0:
            ok = ok and faults["agent"] == nf and all(g["confidence"] == "high" for g in per[tid])
            if ok:
                zero.append(tid)
        elif ok:
            keep.append(tid)
        report[tid] = {"passes": w, "trials": n, "trap": (plans.get(tid) or {}).get("trap"),
                       "knobs": (plans.get(tid) or {}).get("knobs"), "faults": dict(faults), "kept": ok,
                       "failure_groups": per[tid]}
    for tid in zero[a.max_zero:]:
        report[tid]["kept"] = False
        report[tid]["note"] = "never passed; over the --max-zero limit"
    keep += zero[:a.max_zero]
    usd = (usage["in"] * 2 + usage["out"] * 10 + usage["cache_r"] * 0.10 + usage["cache_w"] * 2.5) / 1e6
    fault_total = Counter()
    for r in report.values():
        fault_total.update(r["faults"])
    summary = {"tasks_measured": sum(hist.values()), "pass_histogram": dict(sorted(hist.items())),
               "candidates": len(cands), "kept": len(keep), "kept_never_passed": len(zero[:a.max_zero]),
               "kept_by_passes": dict(Counter(f"{report[t]['passes']}/{report[t]['trials']}" for t in keep)),
               "kept_by_trap": dict(Counter(report[t]["trap"] for t in keep)),
               "failures_by_fault": dict(fault_total), "label_cost_usd": round(usd, 3)}
    (common.REPO / a.report).write_text(json.dumps({"summary": summary, "tasks": report}, indent=1, ensure_ascii=False))
    (common.REPO / a.out).write_text(json.dumps([tasks[t] for t in sorted(keep)], indent=1))
    provenance.record("select_learnable", a.out, tasks=a.tasks, results=a.results, model=a.model, **summary,
                      cost_usd={"api": round(usd, 3)})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
