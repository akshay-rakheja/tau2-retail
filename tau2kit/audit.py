"""Independent checks on training data. Prints PASS/FAIL per check; exit code 1 on any FAIL.

    python -m tau2kit.audit                               # synthetic tasks + data/sft_selfdistill
    python -m tau2kit.audit --sft data/sft_selfdistill --render 3
    python -m tau2kit.audit --selftest                    # must FAIL on a deliberately contaminated fixture

Checks
  contamination.tasks     no synthetic task references a DB user/order used by ANY official retail task;
                          no synthetic id collides with an official id; max fuzzy similarity < threshold
  contamination.sft       no SFT row comes from an official task id (train or test); every row's task is synthetic
  sft.winners_only        every row's source simulation exists in its results.json and has reward == 1
  sft.reasoning           every row's target (last) assistant turn has non-empty reasoning_content
  sft.history_clean       no history assistant turn carries reasoning (matches inference)
  sft.split_by_task       no task appears in both train and valid
  sft.render              N random rows render with the thinking-on template: <|think|> present, exactly one
                          thought block, and the inference prompt is a prefix of the training text
Report written to reports/audit_<sft-dir-name>.md
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from rapidfuzz import fuzz

from tau2kit import common

TAU2_RETAIL = common.REPO / "third_party/tau2-bench/data/tau2/domains/retail"


class Report:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail):
        self.rows.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    @property
    def ok(self):
        return all(r[1] for r in self.rows)

    def markdown(self, title):
        out = [f"# Audit: {title}", "", f"**Overall: {'PASS' if self.ok else 'FAIL'}**", "",
               "| check | result | detail |", "|---|---|---|"]
        out += [f"| {n} | {'PASS' if ok else '**FAIL**'} | {d} |" for n, ok, d in self.rows]
        return "\n".join(out) + "\n"


def check_tasks(rep: Report, tasks: list[dict], threshold: float):
    from tau2kit.gen_tasks import _excluded_users

    db = json.loads((TAU2_RETAIL / "db.json").read_text())
    bench = json.loads((TAU2_RETAIL / "tasks.json").read_text())
    excluded = _excluded_users(db, bench)
    bench_ids = {t["id"] for t in bench}
    bad = []
    for t in tasks:
        blob = json.dumps(t)
        users = {db["orders"][o]["user_id"] for o in re.findall(r"#W\d{7}", blob) if o in db["orders"]}
        users |= {u for u in re.findall(r'"user_id": "([a-z_0-9]+)"', blob)}
        if users & excluded or t["id"] in bench_ids:
            bad.append(t["id"])
    rep.add("contamination.tasks", not bad,
            f"{len(tasks)} synthetic tasks, {len(excluded)} benchmark users excluded, offending: {bad[:10] or 'none'}")
    texts = [b["user_scenario"]["instructions"]["reason_for_call"] for b in bench]
    worst = max(((max(fuzz.token_set_ratio(t["user_scenario"]["instructions"]["reason_for_call"], x) for x in texts),
                  t["id"]) for t in tasks), default=(0, None))
    rep.add("contamination.similarity", worst[0] < threshold,
            f"max reason_for_call similarity to any benchmark task = {worst[0]:.0f} ({worst[1]}), threshold {threshold:.0f}")


def check_sft(rep: Report, sft_dir: Path, n_render: int, synthetic_ids: set[str]):
    bench_ids = {t["id"] for t in json.loads((TAU2_RETAIL / "tasks.json").read_text())}
    rows = {}
    for split in ("train", "valid"):
        p = sft_dir / f"{split}.jsonl"
        rows[split] = [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
    allrows = rows["train"] + rows["valid"]
    if not allrows:
        rep.add("sft.present", False, f"no rows in {sft_dir}")
        return
    src_tasks = {r["source"]["task_id"] for r in allrows}
    leak = sorted(src_tasks & bench_ids)
    not_syn = sorted(src_tasks - synthetic_ids)
    rep.add("contamination.sft", not leak and not not_syn,
            f"{len(allrows)} rows from {len(src_tasks)} tasks; official ids: {leak or 'none'}; non-synthetic: {not_syn[:5] or 'none'}")

    sims = {}
    for res in {r["source"]["results"] for r in allrows}:
        d = json.loads(Path(res).read_text() if Path(res).is_absolute() else (common.REPO / res).read_text())
        sims.update({s["id"]: s for s in d["simulations"]})
    missing = [r["source"]["sim_id"] for r in allrows if r["source"]["sim_id"] not in sims]
    losers = [r["source"]["sim_id"] for r in allrows if r["source"]["sim_id"] in sims
              and ((sims[r["source"]["sim_id"]].get("reward_info") or {}).get("reward") or 0) < 1 - 1e-6]
    rep.add("sft.winners_only", not missing and not losers,
            f"rows whose source sim is missing: {len(missing)}; from a reward<1 sim: {len(losers)}")

    no_reason = sum(1 for r in allrows if not (r["messages"][-1].get("reasoning_content") or "").strip())
    rep.add("sft.reasoning", no_reason == 0, f"target turns without reasoning: {no_reason}/{len(allrows)}")
    dirty = sum(1 for r in allrows for m in r["messages"][:-1] if m.get("role") == "assistant" and m.get("reasoning_content"))
    rep.add("sft.history_clean", dirty == 0, f"history assistant turns carrying reasoning: {dirty}")
    tr = {r["source"]["task_id"] for r in rows["train"]}
    va = {r["source"]["task_id"] for r in rows["valid"]}
    rep.add("sft.split_by_task", not (tr & va), f"train tasks {len(tr)}, valid tasks {len(va)}, overlap {sorted(tr & va)[:5] or 'none'}")

    if n_render:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("google/gemma-4-26B-A4B-it")
        tmpl = (common.REPO / "configs/templates/gemma4-thinking-on.jinja").read_text()
        fails, lens = [], []
        for r in random.Random(0).sample(allrows, min(n_render, len(allrows))):
            full = tok.apply_chat_template(r["messages"], tools=r["tools"], chat_template=tmpl, tokenize=False)
            gen = tok.apply_chat_template(r["messages"][:-1], tools=r["tools"], chat_template=tmpl, tokenize=False,
                                          add_generation_prompt=True)
            lens.append(len(tok(full).input_ids))
            if "<|think|>" not in full[:400] or full.count("<|channel>thought") != 1 or not full.startswith(gen):
                fails.append(r["source"]["sim_id"])
        rep.add("sft.render", not fails, f"{len(lens)} rows rendered; token lengths {min(lens)}–{max(lens)}; failures {fails or 'none'}")


def selftest():
    """The audit must catch a contaminated fixture."""
    bench = json.loads((TAU2_RETAIL / "tasks.json").read_text())
    rep = Report()
    fake = json.loads(json.dumps(bench[0]))
    fake["id"] = "syn_fake"
    check_tasks(rep, [fake], 85.0)
    caught = not rep.ok
    print(f"\nselftest: contaminated fixture {'CAUGHT' if caught else 'NOT CAUGHT'}")
    return caught


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["data/synthetic/tasks.json"],
                    help="one or more synthetic task files (ids must be unique across them)")
    ap.add_argument("--sft", default="data/sft_selfdistill")
    ap.add_argument("--render", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=85.0)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    rep = Report()
    tasks = [t for f in a.tasks for t in json.loads((common.REPO / f).read_text())]
    dup = [i for i, n in __import__("collections").Counter(t["id"] for t in tasks).items() if n > 1]
    rep.add("tasks.unique_ids", not dup, f"{len(tasks)} tasks across {len(a.tasks)} file(s); duplicate ids: {dup[:5] or 'none'}")
    check_tasks(rep, tasks, a.threshold)
    sft_dir = common.REPO / a.sft
    if sft_dir.exists():
        check_sft(rep, sft_dir, a.render, {t["id"] for t in tasks})
    out = common.REPO / "reports" / f"audit_{Path(a.sft).name}.md"
    out.write_text(rep.markdown(f"{', '.join(a.tasks)} + {a.sft}"))
    print(f"\n{'PASS' if rep.ok else 'FAIL'} -> {out}")
    sys.exit(0 if rep.ok else 1)


if __name__ == "__main__":
    main()
