"""pass^k + tokens/cost/latency report from a tau2 results.json.

    python -m tau2kit.report runs/<name>/results.json [--out reports/<name>.md]

pass^k (tau-bench definition): for a task with n trials and c successes,
pass^k = C(c, k) / C(n, k); averaged over tasks. pass^1 == mean success rate.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path

from tau2kit.common import REPO

SUCCESS_THRESHOLD = 1.0 - 1e-6


def _usage(messages, role):
    p = c = 0
    for m in messages or []:
        if m.get("role") == role and m.get("usage"):
            p += m["usage"].get("prompt_tokens") or 0
            c += m["usage"].get("completion_tokens") or 0
    return p, c


def _msg_cost(messages, role):
    return sum((m.get("cost") or 0.0) for m in messages or [] if m.get("role") == role)


INFRA_TERMINATIONS = {"agent_error", "user_error", "too_many_errors", "infrastructure_error", "unexpected_error", "context_window_exceeded"}


def summarize(results_path: Path) -> dict:
    d = json.loads(Path(results_path).read_text())
    info = d.get("info", {})
    by_task = defaultdict(list)
    infra = []  # sims that never ran properly (server down/OOM): excluded from pass^k, listed separately
    for s in d["simulations"]:
        if s.get("termination_reason") == "infrastructure_error":
            infra.append(s["task_id"])
            continue
        r = (s.get("reward_info") or {}).get("reward", 0.0) or 0.0
        ap, ac = _usage(s.get("messages"), "assistant")
        up, uc = _usage(s.get("messages"), "user")
        by_task[s["task_id"]].append(
            dict(
                ok=r >= SUCCESS_THRESHOLD,
                agent_cost=s.get("agent_cost") or _msg_cost(s.get("messages"), "assistant"),
                user_cost=s.get("user_cost") or _msg_cost(s.get("messages"), "user"),
                duration=s.get("duration") or 0.0,
                agent_prompt=ap,
                agent_completion=ac,
                user_prompt=up,
                user_completion=uc,
                turns=sum(1 for m in s.get("messages") or [] if m.get("role") == "assistant"),
                term=s.get("termination_reason"),
            )
        )
    n_trials = min(len(v) for v in by_task.values()) if by_task else 0
    rows = []
    for tid, trials in sorted(by_task.items(), key=lambda kv: (len(kv[0]), kv[0])):
        n, c = len(trials), sum(t["ok"] for t in trials)
        avg = lambda k: sum(t[k] for t in trials) / n  # noqa: E731
        rows.append(
            dict(
                task_id=tid,
                n=n,
                c=c,
                agent_tokens=f"{avg('agent_prompt'):.0f}/{avg('agent_completion'):.0f}",
                user_tokens=f"{avg('user_prompt'):.0f}/{avg('user_completion'):.0f}",
                agent_cost=avg("agent_cost"),
                user_cost=avg("user_cost"),
                latency=avg("duration"),
                turns=avg("turns"),
                pass_k={k: comb(c, k) / comb(n, k) for k in range(1, n_trials + 1)},
            )
        )
    pass_k = {
        k: sum(r["pass_k"][k] for r in rows) / len(rows) for k in range(1, n_trials + 1)
    } if rows else {}
    sims = [t for v in by_task.values() for t in v]
    agent_cfg = (info.get("agent_info") or {})
    user_cfg = (info.get("user_info") or {})
    return dict(
        results=str(results_path).replace(str(REPO) + "/", ""),
        agent=agent_cfg.get("llm"),
        user=user_cfg.get("llm"),
        num_tasks=len(rows),
        num_trials=n_trials,
        pass_k=pass_k,
        total_agent_cost=sum(t["agent_cost"] for t in sims),
        total_user_cost=sum(t["user_cost"] for t in sims),
        total_wall_s=sum(t["duration"] for t in sims),
        infra_errors=len(infra) + sum(1 for t in sims if str(t["term"]).split(".")[-1].lower() in INFRA_TERMINATIONS),
        infra_task_ids=infra,
        terminations={k: sum(1 for t in sims if t["term"] == k) for k in {t["term"] for t in sims}},
        mean_latency_s=sum(t["duration"] for t in sims) / max(1, len(sims)),
        rows=rows,
    )


def to_markdown(s: dict, title: str | None = None) -> str:
    ks = sorted(s["pass_k"])
    out = [f"# {title or 'tau2 retail eval'}", ""]
    out += [
        f"- results: `{Path(s['results']).relative_to(REPO) if Path(s['results']).is_relative_to(REPO) else s['results']}`",
        f"- agent: `{s['agent']}`  |  user simulator: `{s['user']}`",
        f"- tasks: {s['num_tasks']}  |  trials/task: {s['num_trials']}",
        f"- cost: agent ${s['total_agent_cost']:.4f} + user-sim ${s['total_user_cost']:.4f}"
        f" = ${s['total_agent_cost'] + s['total_user_cost']:.4f} (local MLX agent = $0)",
        f"- terminations: {s['terminations']}  (infra/error terminations: {s['infra_errors']})",
        *([f"- **excluded {len(s['infra_task_ids'])} infra-failed sims (tasks {', '.join(map(str, s['infra_task_ids']))}); "
           f"rerun the same command to resume them**"] if s.get("infra_task_ids") else []),
        f"- latency: mean {s['mean_latency_s']:.1f}s per simulation, sum {s['total_wall_s'] / 60:.1f} min",
        "",
        "| " + " | ".join(f"pass^{k}" for k in ks) + " |",
        "|" + "---|" * len(ks),
        "| " + " | ".join(f"{s['pass_k'][k]:.3f}" for k in ks) + " |",
        "",
        "## Per task",
        "",
        "| task | succ/n | " + " | ".join(f"p^{k}" for k in ks)
        + " | agent tok in/out | user tok in/out | agent $ | user $ | latency s | agent turns |",
        "|---|---|" + "---|" * len(ks) + "---|---|---|---|---|---|",
    ]
    for r in s["rows"]:
        out.append(
            f"| {r['task_id']} | {r['c']}/{r['n']} | "
            + " | ".join(f"{r['pass_k'].get(k, 0):.2f}" for k in ks)
            + f" | {r['agent_tokens']} | {r['user_tokens']} | {r['agent_cost']:.4f} | {r['user_cost']:.4f}"
            f" | {r['latency']:.0f} | {r['turns']:.1f} |"
        )
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out")
    ap.add_argument("--title")
    a = ap.parse_args()
    s = summarize(Path(a.results))
    md = to_markdown(s, a.title)
    out = Path(a.out) if a.out else REPO / "reports" / f"{Path(a.results).parent.name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(md)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
