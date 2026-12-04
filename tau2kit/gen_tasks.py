"""Synthetic retail task generator (tau2 task format).

Pipeline per task:
  1. Python samples a *seed* from the retail DB: a scenario type + a user + their
     relevant order(s) + candidate variants/payment methods. Users referenced by
     ANY official retail task (train or test) are excluded, so synthetic tasks
     never re-target a benchmark customer.
  2. An LLM (Claude, configurable) writes the user scenario + gold action list.
  3. Gold actions are executed against a fresh retail environment; any tool error
     rejects the task. Non-refusal tasks must change the DB; refusal tasks
     (policy-violating requests) must leave it unchanged.
  4. Dedupe: fuzzy-match reason_for_call against all official tasks and the
     synthetic tasks so far (rapidfuzz token_set_ratio).

    python -m tau2kit.gen_tasks --n 50 --out data/synthetic/tasks.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import anthropic
from pydantic import BaseModel
from rapidfuzz import fuzz

from tau2kit import common

TAU2_RETAIL = common.REPO / "third_party/tau2-bench/data/tau2/domains/retail"
WRITE_TOOLS = {
    "cancel_pending_order", "exchange_delivered_order_items", "return_delivered_order_items",
    "modify_pending_order_items", "modify_pending_order_address", "modify_pending_order_payment",
    "modify_user_address",
}

# scenario -> (required order status or None, weight, description for the LLM)
SCENARIOS = {
    "return": ("delivered", 3, "Return one or more items from a delivered order; refund to the original payment method or an existing gift card."),
    "exchange": ("delivered", 3, "Exchange one or more delivered items for a different available variant of the SAME product (all items in ONE exchange call)."),
    "cancel": ("pending", 2, "Cancel a pending order with reason 'no longer needed' or 'ordered by mistake'."),
    "modify_items": ("pending", 2, "Modify item options of a pending order to other available variants of the same product (ONE modify call with all items)."),
    "modify_order_address": ("pending", 1, "Change the shipping address of a pending order."),
    "modify_payment": ("pending", 1, "Change the payment method of a pending order to a different existing method of the user (gift card must cover the total)."),
    "user_address": (None, 1, "Update the user's default profile address (optionally also a pending order's address if they ask)."),
    "compound": (None, 2, "Two different requests in one call from the same user across their orders (e.g. cancel one pending order and return an item from a delivered one)."),
    "refuse_policy": (None, 3, "The user asks for something the policy forbids and must be refused, e.g. cancel/modify a processed or delivered order, return/exchange a pending order, exchange to a different product type, cancel for a reason other than the two allowed ones and refuse to give an allowed one, refund to a new/non-owned payment method, act on another customer's order, or modify a pending order a second time. The user insists but finally gives up. The correct agent makes NO database changes (gold actions are only reads, or empty)."),
    "ambiguous_order": (None, 2, "The user does NOT know the order id and refers to the order only by a description (destination city, an item in it, or its status). The user has several orders, possibly with overlapping items, so the agent must check order details to find the right one instead of guessing. Then one allowed action (return / exchange / modify / cancel) on that order. known_info must not contain the order id."),
    "change_of_mind": (None, 2, "The user requests an allowed change, but when the agent lists the final details and asks for confirmation, the user changes ONE detail (payment method, which items, or drops one of several requested changes). Gold actions reflect only the final, changed decision. task_instructions must say exactly when and how the user changes their mind."),
    "auth_hard": (None, 1, "Identity verification is tricky: user first gives only a user id or wrong zip, and must eventually authenticate via email or correct name+zip before a simple action (any allowed write)."),
}


# Hand-written, illustrative format examples (fictional people/ids). Official benchmark tasks are NOT used as
# examples from round 2 on (METHODOLOGY §2.5).
HAND_EXAMPLES = [
    {"user_scenario": {
        "task_instructions": "You are brisk but polite. Only confirm once the agent has read back every item and the payment method.",
        "domain": "retail",
        "reason_for_call": "You want to exchange two things from your delivered order #W0000001: the coffee grinder for the same model in black, and the yoga mat for the 6mm thick one. If the black grinder is not available, you'll take silver instead. Pay any difference with your PayPal.",
        "known_info": "You are Dana Example, zip 00001.",
        "unknown_info": "You don't remember your email."},
     "actions": [
        {"name": "find_user_id_by_name_zip", "arguments": {"first_name": "Dana", "last_name": "Example", "zip": "00001"}},
        {"name": "get_order_details", "arguments": {"order_id": "#W0000001"}},
        {"name": "get_product_details", "arguments": {"product_id": "1000000001"}},
        {"name": "get_product_details", "arguments": {"product_id": "1000000002"}},
        {"name": "exchange_delivered_order_items", "arguments": {"order_id": "#W0000001", "item_ids": ["2000000001", "2000000002"], "new_item_ids": ["2000000011", "2000000012"], "payment_method_id": "paypal_0000001"}}]},
    {"user_scenario": {
        "task_instructions": "You are chatty. When the agent says the second request is not allowed, accept it after asking once why.",
        "domain": "retail",
        "reason_for_call": "You want to cancel your pending order with the desk chair because you ordered it by mistake, and you also want to return the headphones from an order that hasn't been delivered yet.",
        "known_info": "Your email is sam.sample@example.com.",
        "unknown_info": "You don't know your order ids."},
     "actions": [
        {"name": "find_user_id_by_email", "arguments": {"email": "sam.sample@example.com"}},
        {"name": "get_user_details", "arguments": {"user_id": "sam_sample_0001"}},
        {"name": "get_order_details", "arguments": {"order_id": "#W0000002"}},
        {"name": "get_order_details", "arguments": {"order_id": "#W0000003"}},
        {"name": "cancel_pending_order", "arguments": {"order_id": "#W0000002", "reason": "ordered by mistake"}}]},
]

HARD_COMPONENTS = [
    "conditional preference: the customer wants a specific variant and states a fallback ('if X isn't available, pick Y'); gold uses whichever is actually available per the data",
    "several items in ONE exchange or modify call (2-3 items of the same order, all listed together)",
    "two different orders needing two different actions in one call (e.g. modify a pending one and return or exchange a delivered one)",
    "change of mind at the final confirmation (payment method, or drops one of the items/changes); gold reflects only the final decision",
    "one sub-request violates policy and must be refused (e.g. return from a non-delivered order, cancel a processed order, refund to a payment method the user doesn't own, unacceptable cancel reason) while the valid requests are carried out",
    "the customer doesn't know the order id and describes the order (item in it, destination city, roughly when); the user has several orders, possibly with overlapping items",
    "payment constraint: the gift card the customer first names can't cover the difference (check its balance), so they pick another of their methods; or a refund must go to the original method / an existing gift card",
    "identity twist: the customer first gives a wrong zip or only a user id, and must authenticate properly (email, or correct name + zip) before anything",
    "the customer also updates their default profile address and wants one pending order shipped to the new address",
    "the customer asks a factual question that needs a lookup and a small calculation (e.g. price difference, total refund) before deciding",
]


class GoldAction(BaseModel):
    name: str
    arguments_json: str  # JSON object of the tool arguments


class GenTask(BaseModel):
    reason_for_call: str
    known_info: str
    unknown_info: str
    task_instructions: str
    purpose: str
    actions: list[GoldAction]
    outcome: Literal["db_change", "no_db_change"]


SYSTEM = """You write evaluation tasks for a retail customer-service agent benchmark (tau2-bench retail).
A task = instructions for a *simulated customer* + the exact gold list of tool calls a perfect, policy-following agent makes.
The evaluator replays the gold calls on a fresh database and compares the final DB with the agent's, so:
- Every write-call argument must be exact (ids, item ids, payment method ids, address fields, cancel reason) and must be fully determined by what the customer says. Never leave a choice open (which payment method, which variant, which items) - spell it out in the customer instructions, in natural customer language (describe variants by their options, e.g. "the blue 1000ml glass one", not by item id).
- Include the read calls the agent would naturally make (find_user_id_by_..., get_user_details, get_order_details, get_product_details) and then the write calls, in order. Write calls: at most one exchange / modify-items call per order, listing all items.
- Follow the policy exactly. If the request violates policy, the gold list contains only reads and outcome="no_db_change".
- The customer knows only what is in known_info (name+zip and/or email, order ids if appropriate). unknown_info is what they don't know/remember.
- task_instructions: persona/behaviour (e.g. impatient, detail oriented, only confirms after hearing the price difference, insists before giving up). Keep it short.
- Write natural, varied customers; do not copy the examples' wording.
- purpose: one sentence describing what this task tests.
- Data consistency: never let the script assert something the data contradicts (balance, availability, status, price).
  Use computed_facts. A refund always goes to the original payment method or an existing gift card.
- Policy ordering: after modify_pending_order_items on an order, that order cannot be modified or cancelled again, so
  any address/payment change on the same order must come BEFORE the item modification in the gold list.

<policy>
{policy}
</policy>

<tools>
{tools}
</tools>

<format_examples>
{examples}
</format_examples>"""


def _benchmark_tasks():
    return json.loads((TAU2_RETAIL / "tasks.json").read_text())


def _excluded_users(db, tasks) -> set[str]:
    """All users that any official retail task (any split) touches."""
    by_name_zip = {(u["name"]["first_name"], u["name"]["last_name"], u["address"]["zip"]): uid
                   for uid, u in db["users"].items()}
    by_email = {u["email"]: uid for uid, u in db["users"].items()}
    out = set()
    for t in tasks:
        blob = json.dumps(t)
        for oid in re.findall(r"#W\d{7}", blob):
            if oid in db["orders"]:
                out.add(db["orders"][oid]["user_id"])
        for a in t["evaluation_criteria"]["actions"] or []:
            args = a.get("arguments") or {}
            if "user_id" in args:
                out.add(args["user_id"])
            if "email" in args and args["email"] in by_email:
                out.add(by_email[args["email"]])
            k = (args.get("first_name"), args.get("last_name"), args.get("zip"))
            if k in by_name_zip:
                out.add(by_name_zip[k])
    return out


def _order_view(db, oid):
    o = db["orders"][oid]
    items = []
    for it in o["items"]:
        p = db["products"][it["product_id"]]
        alts = [
            {"item_id": v["item_id"], "options": v["options"], "price": v["price"], "available": v["available"],
             "price_difference_vs_current": round(v["price"] - it["price"], 2)}
            for v in p["variants"].values() if v["item_id"] != it["item_id"]
        ]
        random.shuffle(alts)
        items.append({**it, "other_variants_of_same_product": alts[:6]})
    paid_with = sorted({ph["payment_method_id"] for ph in o["payment_history"] if ph.get("transaction_type") == "payment"})
    return {k: o[k] for k in ("order_id", "status", "address", "payment_history")} | {
        "items": items, "original_payment_method_ids": paid_with,
        "items_total": round(sum(i["price"] for i in o["items"]), 2)}


def sample_hard_seed(db, excluded, rng: random.Random):
    """A user with >= 2 orders; 2-4 focus orders with mixed statuses; 2-3 stacked complications."""
    users = [u for uid, u in db["users"].items() if uid not in excluded and len(u["orders"]) >= 2]
    for _ in range(500):
        u = rng.choice(users)
        orders = [db["orders"][o] for o in u["orders"] if o in db["orders"]]
        actionable = [o for o in orders if o["status"] in ("pending", "delivered")]
        if len(actionable) < 1 or len(orders) < 2:
            continue
        focus = [o["order_id"] for o in rng.sample(orders, min(len(orders), rng.choice([2, 3, 4])))]
        if not any(db["orders"][o]["status"] in ("pending", "delivered") for o in focus):
            continue
        comps = rng.sample(HARD_COMPONENTS, rng.choice([2, 2, 3]))
        writes = rng.choices([1, 2, 3], weights=[4, 4, 2])[0]
        return "hard", u, focus, comps, writes
    raise RuntimeError("could not sample hard seed")


def sample_seed(db, excluded, rng: random.Random, only: list[str] | None = None):
    names = only or list(SCENARIOS)
    scen = rng.choices(names, weights=[SCENARIOS[n][1] for n in names])[0]
    status = SCENARIOS[scen][0]
    users = [u for uid, u in db["users"].items() if uid not in excluded]
    for _ in range(200):
        u = rng.choice(users)
        orders = [db["orders"][o] for o in u["orders"] if o in db["orders"]]
        if status:
            cand = [o for o in orders if o["status"] == status]
            if not cand:
                continue
            focus = [rng.choice(cand)["order_id"]]
        else:
            if not orders:
                continue
            k = 4 if scen == "ambiguous_order" else 3
            focus = [o["order_id"] for o in rng.sample(orders, min(len(orders), k))]
        if scen == "ambiguous_order" and len(focus) < 2:
            continue
        if scen == "compound" and len({db["orders"][o]["status"] for o in focus}) < 2:
            continue
        return scen, u, focus
    raise RuntimeError("could not sample seed")


def build_user_prompt(db, scen, user, focus, comps=None, writes=None):
    other_orders = {o: db["orders"][o]["status"] for o in user["orders"] if o not in focus}
    if scen == "hard":
        desc = ("A HARD, realistic call that stacks these complications in one conversation: "
                + " | ".join(comps)
                + f". Target about {writes} successful write action(s) in the gold list (fewer only if policy forbids). "
                  "Keep it fully determined: every choice the agent must make follows from what the customer says plus the data.")
    else:
        desc = SCENARIOS[scen][2]
    return json.dumps({
        "scenario_type": scen,
        "scenario_description": desc,
        "user": {k: user[k] for k in ("user_id", "name", "address", "email", "payment_methods")},
        "computed_facts": {
            "gift_card_balances": {pid: pm.get("balance") for pid, pm in user["payment_methods"].items()
                                   if pm.get("source") == "gift_card"},
            "note": ("These numbers are exact. Every claim in the customer script about prices, price differences, "
                     "availability or whether a gift card can cover a difference MUST agree with them. To make a gift "
                     "card 'too small', the computed total difference must really exceed its balance."),
        },
        "focus_orders": [_order_view(db, o) for o in focus],
        "user_other_orders_status": other_orders,
    }, indent=1) + "\n\nWrite one task for this seed."


def validate(gt: GenTask) -> tuple[bool, str, list[dict]]:
    """Execute gold actions on a fresh env. Return (ok, reason, parsed_actions)."""
    from tau2.domains.retail.environment import get_environment

    env = get_environment()
    h0 = env.get_db_hash()
    acts = []
    for i, a in enumerate(gt.actions):
        try:
            args = json.loads(a.arguments_json) if a.arguments_json.strip() else {}
        except json.JSONDecodeError as e:
            return False, f"bad json in action {i}: {e}", []
        try:
            env.use_tool(a.name, **args)
        except Exception as e:
            if a.name in WRITE_TOOLS:  # a gold write the tools reject -> gold is wrong
                return False, f"action {i} {a.name} failed: {e}", []
            continue  # failing read (e.g. wrong zip on purpose): no DB effect, drop from gold
        acts.append({"name": a.name, "arguments": args})
    changed = env.get_db_hash() != h0
    writes = [a for a in acts if a["name"] in WRITE_TOOLS]
    if gt.outcome == "db_change" and not (changed and writes):
        return False, "db_change task but DB unchanged", []
    if gt.outcome == "no_db_change" and (changed or writes):
        return False, "refusal task has write actions", []
    modified = set()
    for a in writes:  # policy: after modify_pending_order_items the order can't be modified/cancelled again
        oid = a["arguments"].get("order_id")
        if oid in modified:
            return False, f"write on {oid} after its items were modified (policy forbids)", []
        if a["name"] == "modify_pending_order_items":
            modified.add(oid)
    if len([a for a in writes if a["name"] in ("exchange_delivered_order_items", "modify_pending_order_items")]) != \
       len({(a["name"], a["arguments"].get("order_id")) for a in writes if a["name"] in ("exchange_delivered_order_items", "modify_pending_order_items")}):
        return False, "multiple exchange/modify calls on one order", []
    return True, "ok", acts


def to_tau2_task(tid: str, gt: GenTask, acts, scen) -> dict:
    return {
        "id": tid,
        "description": {"purpose": gt.purpose, "relevant_policies": None, "notes": f"synthetic; scenario={scen}"},
        "user_scenario": {
            "persona": None,
            "instructions": {
                "task_instructions": gt.task_instructions,
                "domain": "retail",
                "reason_for_call": gt.reason_for_call,
                "known_info": gt.known_info,
                "unknown_info": gt.unknown_info,
            },
        },
        "initial_state": None,
        "evaluation_criteria": {
            "actions": [{"action_id": f"{tid}_{i}", "name": a["name"], "arguments": a["arguments"], "info": None}
                        for i, a in enumerate(acts)],
            "communicate_info": [],
            "nl_assertions": None,
            "reward_basis": ["DB"],
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--out", default="data/synthetic/tasks.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dedupe-threshold", type=float, default=85.0)
    ap.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), help="restrict scenario types")
    ap.add_argument("--append", action="store_true", help="add --n new tasks to an existing --out file")
    ap.add_argument("--id-prefix", default="syn", help="task id prefix (keep ids unique across task files)")
    ap.add_argument("--profile", choices=["basic", "hard", "v4"], default="basic",
                    help="hard = 2-3 stacked complications per task, ~60%% with >=2 writes (benchmark-like difficulty); "
                         "v4 = code-built plans + gold aimed at Gemma's measured weaknesses (tau2kit/taskgen_v4.py)")
    a = ap.parse_args()
    if a.profile == "v4":  # gold computed by code; the LLM only words the customer script
        from tau2kit import taskgen_v4

        db = json.loads((TAU2_RETAIL / "db.json").read_text())
        bench = _benchmark_tasks()
        return taskgen_v4.run(a, db, _excluded_users(db, bench),
                              [t["user_scenario"]["instructions"]["reason_for_call"] for t in bench])

    from tau2.domains.retail.environment import get_environment

    db = json.loads((TAU2_RETAIL / "db.json").read_text())
    bench = _benchmark_tasks()
    excluded = _excluded_users(db, bench)
    print(f"excluding {len(excluded)} users referenced by official tasks; {len(db['users']) - len(excluded)} remain")
    ex_txt = json.dumps(HAND_EXAMPLES, indent=1)  # hand-written; no official tasks (METHODOLOGY §2.5)
    tools = json.dumps([t.openai_schema["function"] for t in get_environment().get_tools()])
    system = SYSTEM.format(policy=(TAU2_RETAIL / "policy.md").read_text(), tools=tools, examples=ex_txt)
    bench_texts = [t["user_scenario"]["instructions"]["reason_for_call"] for t in bench]

    client = anthropic.Anthropic()
    rng = random.Random(a.seed)
    cost = {"in": 0, "out": 0, "cache_r": 0, "cache_w": 0}
    out = common.REPO / a.out
    partial_path = out.with_suffix(".partial.jsonl")
    prior = json.loads(out.read_text()) if a.append and out.exists() else []
    if partial_path.exists():  # resume a crashed run: its accepted tasks count as prior
        prior += [json.loads(line) for line in partial_path.read_text().splitlines() if line.strip()]
        print(f"resuming: {len(prior)} tasks recovered from {partial_path.name}")
        partial_path.rename(partial_path.with_suffix(".consumed"))
    accepted, rejects = [], []
    used_orders: set[str] = {o for t in prior for o in re.findall(r"#W\d{7}", json.dumps(t))}

    def one(seed):
        scen, user, focus = seed[:3]
        comps, writes = (seed[3], seed[4]) if len(seed) > 3 else (None, None)
        r = client.messages.parse(
            model=a.model, max_tokens=16000,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            output_config={"effort": a.effort},
            messages=[{"role": "user", "content": build_user_prompt(db, scen, user, focus, comps, writes)}],
            output_format=GenTask,
        )
        u = r.usage
        cost["in"] += u.input_tokens
        cost["out"] += u.output_tokens
        cost["cache_r"] += u.cache_read_input_tokens or 0
        cost["cache_w"] += u.cache_creation_input_tokens or 0
        return scen, focus, r.parsed_output, comps

    t0 = time.time()
    attempts = 0
    with ThreadPoolExecutor(a.workers) as ex:
        exhausted = False
        while len(accepted) < a.n and attempts < a.n * 3 and not exhausted:
            batch, tries = [], 0
            while len(batch) < a.workers:
                tries += 1
                if tries > 5000:  # every candidate overlaps an already-used order: stop instead of spinning forever
                    print("seed pool exhausted (no unused orders left); stopping early", flush=True)
                    exhausted = True
                    break
                s = sample_hard_seed(db, excluded, rng) if a.profile == "hard" else sample_seed(db, excluded, rng, a.scenarios)
                if not set(s[2]) & used_orders:
                    batch.append(s)
            if not batch:
                break
            attempts += len(batch)
            for fut in [ex.submit(one, s) for s in batch]:
                try:
                    scen, focus, gt, comps = fut.result()
                except Exception as e:
                    rejects.append(("api", str(e)[:200]))
                    continue
                ok, why, acts = validate(gt)
                if ok:
                    texts = bench_texts + [t["user_scenario"]["instructions"]["reason_for_call"] for t in prior + accepted]
                    best = max(fuzz.token_set_ratio(gt.reason_for_call, x) for x in texts)
                    if best >= a.dedupe_threshold:
                        ok, why = False, f"near-duplicate (similarity {best:.0f})"
                if not ok:
                    rejects.append((scen, why))
                    print(f"  reject [{scen}] {why}")
                    continue
                if len(accepted) >= a.n:
                    break
                used_orders.update(focus)
                t = to_tau2_task(f"{a.id_prefix}_{len(prior) + len(accepted):04d}", gt, acts, scen)
                if comps:
                    t["description"]["relevant_policies"] = "complications: " + " || ".join(c.split(":")[0] for c in comps)
                accepted.append(t)
                with open(partial_path, "a") as pf:  # crash-safe: every accepted task hits disk immediately
                    pf.write(json.dumps(t) + "\n")
                print(f"  accept {len(accepted)}/{a.n} [{scen}] {gt.reason_for_call[:90]}")

    # Sonnet 5.5 pricing ($/MTok): in 2, out 10, cache read 0.10, cache write 2.5 (5-min)
    usd = (cost["in"] * 2 + cost["out"] * 10 + cost["cache_r"] * 0.10 + cost["cache_w"] * 2.5) / 1e6 \
        if "sonnet-5" in a.model else None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prior + accepted, indent=1))
    if partial_path.exists():
        partial_path.unlink()
    from collections import Counter
    meta = {
        "n_accepted": len(accepted), "n_rejected": len(rejects), "model": a.model, "effort": a.effort,
        "scenarios": Counter(t["description"]["notes"].split("=")[1] for t in accepted),
        "reject_reasons": Counter(r[1].split(":")[0][:60] for r in rejects),
        "usage_tokens": cost, "est_cost_usd": usd, "excluded_users": len(excluded),
        "minutes": (time.time() - t0) / 60,
    }
    meta_path = out.with_suffix(".meta.json")
    old = json.loads(meta_path.read_text()) if a.append and meta_path.exists() else {}
    runs_meta = old.get("runs") or ([{k: old.get(k) for k in ("n_accepted", "est_cost_usd", "model")}] if old else [])
    meta["runs"] = runs_meta + [{k: meta[k] for k in ("n_accepted", "est_cost_usd", "model")}]
    meta["n_total"] = len(prior) + len(accepted)
    meta_path.write_text(json.dumps(meta, indent=1))
    from tau2kit import provenance

    provenance.record("taskgen", out.name, model=a.model, effort=a.effort, seed=a.seed, scenarios_filter=a.scenarios,
                      n_accepted=len(accepted), n_rejected=len(rejects), n_total=len(prior) + len(accepted),
                      reject_reasons=meta["reject_reasons"], cost_usd={"api": usd}, output=a.out)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
