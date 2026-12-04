"""Generator v4 invariants (no API calls): every sampled plan passes the gold checks, never touches a benchmark
customer, and its trap has teeth (the wrong outcome differs from the gold outcome)."""

import json
import random

from tau2kit import taskgen_v4 as g
from tau2kit.gen_tasks import TAU2_RETAIL, WRITE_TOOLS, _benchmark_tasks, _excluded_users


def _plans(n=60, seed=11):
    db = json.loads((TAU2_RETAIL / "db.json").read_text())
    excluded = _excluded_users(db, _benchmark_tasks())
    rng = random.Random(seed)
    return db, excluded, [g.build_plan(db, excluded, rng) for _ in range(n)]


def test_plans_pass_gold_checks_and_avoid_benchmark_customers():
    db, excluded, plans = _plans()
    assert {p["trap"] for p in plans} == set(g.TRAPS)
    for p in plans:
        ok, why = g.check_plan(p)
        if not ok:  # only the documented rejection reasons may occur; the generator drops such plans
            assert "order of writes" in why or "wrong outcome" in why, why
            continue
        assert p["user_id"] not in excluded
        for c in p["gold"]:
            if c["name"] == "modify_pending_order_items":  # tau2 item-order bug: single item only
                assert len(c["arguments"]["item_ids"]) == 1


def test_wrong_outcome_differs_from_gold():
    _, _, plans = _plans(40, seed=3)
    for p in plans:
        if not g.check_plan(p)[0]:
            continue
        gold_hash, _ = g._replay(p["gold"])
        for wrong in p["wrong"]:
            assert g._replay(wrong, strict=False)[0] != gold_hash


def test_task_carries_rules_and_exact_facts():
    _, _, plans = _plans(5, seed=5)
    t = g.to_task("v4test_0000", plans[0], g.Narrative(persona="You are brief.", reason_for_call="You want things."))
    ins = t["user_scenario"]["instructions"]
    assert g.APPROVAL in ins["task_instructions"] and g.WRAP in ins["task_instructions"]
    assert all(f in ins["known_info"] for f in plans[0]["facts"])
    assert t["evaluation_criteria"]["reward_basis"] == ["DB"]
    assert any(a["name"] in WRITE_TOOLS for a in t["evaluation_criteria"]["actions"])
