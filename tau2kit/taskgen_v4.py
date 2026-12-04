"""Generator v4: hard tasks whose answer key is correct BY CONSTRUCTION (docs/TASKGEN_RESEARCH.md).

    python -m tau2kit.gen_tasks --profile v4 --n 220 --id-prefix v4 --out data/synthetic/tasks_v4.json

v1-v3 let an LLM write both the customer script and the gold tool calls; difficulty then came mostly from
wrong keys. v4 turns that around:

  1. CODE samples a customer + orders and composes a *plan*: 1-3 requests ("atoms") plus one "trap" aimed at a
     behaviour Gemma really gets wrong (reports/failure_taxonomy_step3.md). The gold tool calls are computed by
     code from the database (prices, availability, gift-card balances), never by an LLM.
  2. CODE writes the customer's behaviour rules (what they say first, when they change their mind, when they
     approve). The rules never depend on how many confirmation turns the agent uses.
  3. An LLM only turns the plan's facts into a natural `reason_for_call` paragraph + a one-line persona
     (sampled persona/style seeds keep the wording diverse). Code checks every key fact is still in the text.
  4. Checks per task (`check_plan`): gold replays without error; the trap's WRONG outcome (what a premature or
     careless agent would write) replays to a DIFFERENT database; every valid order of the gold writes gives the
     SAME database (robust to write order, and no multi-item pending-order modification, so the tau2
     item-order bug in modify_pending_order_items cannot change the result); benchmark customers excluded.
  5. The usual LLM review gate (tau2kit.review_tasks) still runs afterwards, then difficulty is MEASURED on Gemma.

Plans (trap, knobs, wrong outcome) are saved next to the tasks as <out>.plans.json.
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

TRAPS = {  # name -> weight
    "pay_switch": 5,       # names payment A, switches to B when the agent reads the full action back
    "drop_item": 3,        # asks for 2-3 items, drops one at the full read-back
    "variant_switch": 3,   # switches to another variant at the full read-back
    "late_address": 3,     # pending order: address change surfaces only at the item-change confirmation
    "late_item": 3,        # delivered order: a second item surfaces only at "is that all?" / the confirmation
    "threshold": 3,        # second swap only if the combined price difference is within a budget (arithmetic)
    "gc_cover": 3,         # gift card if its balance covers the difference, else another method (arithmetic)
    "unavailable": 2,      # first-choice variant is out of stock -> stated fallback
}
REFUSALS = ["cancel_processed", "return_processed", "address_processed"]

PERSONAS = [
    "brisk and businesslike", "chatty and warm", "a little scatterbrained", "polite but in a hurry", "very precise",
    "tired after a long day", "cheerful", "slightly impatient", "apologetic and soft-spoken", "dry and to the point",
    "curious, likes to understand the numbers", "an older customer who types short sentences",
    "a busy parent multitasking", "friendly, writes casually in lower case", "formal and courteous",
    "skeptical, double-checks things", "easygoing", "nervous about making mistakes", "matter-of-fact", "upbeat",
]
OPENINGS = [
    "starts with a greeting and one request", "opens by stating the main request directly",
    "opens by saying they have a couple of things to sort out", "opens by giving their identity details first",
    "opens with the order they are calling about", "opens with a short question",
]
STREETS = ["Maple Street", "Harbor View Drive", "Cedar Lane", "Willow Court", "Birchwood Avenue", "Juniper Way",
           "Lakeshore Road", "Orchard Terrace", "Foxglove Lane", "Quarry Hill Road", "Linden Boulevard",
           "Sycamore Place", "Meadowlark Drive", "Copper Ridge Road", "Bayberry Street", "Aspen Grove Lane"]


class Narrative(BaseModel):
    persona: str          # one short sentence, second person ("You are ...")
    reason_for_call: str  # second person, natural, contains every fact of the plan


LLM_SYSTEM = """You write the customer side of evaluation tasks for a retail customer-service agent.
You are given a PLAN: who the customer is, their requests with exact facts, and the customer's final decisions.
Write:
- reason_for_call: one natural paragraph in second person ("You want ...") that tells the simulated customer
  everything they want. It MUST keep every fact exactly: order ids (if the customer knows them), which item, every
  option value of every variant they ask for (describe variants by their features, never by item id), addresses,
  payment methods (e.g. "your Visa ending in 1234", "your PayPal account", "your gift card"), cancel reasons,
  conditions and amounts. Where the plan says the customer first asks for one thing and finally wants another, say
  both and say which is first and which is final. Do not add requests, conditions or facts. Do not mention prices,
  price differences, item ids or balances (the customer doesn't know them) unless the plan gives an amount as part
  of a condition. For a PENDING order say "change" or "swap" the item, never "exchange" or "return" (those words are
  for delivered orders). Do not describe WHEN the customer changes their mind; separate behaviour rules cover that.
- persona: one short sentence in second person describing how the customer talks, based on the given style.
Vary your wording from task to task; plain everyday language."""


def pm_desc(pm: dict) -> str:
    if pm["source"] == "gift_card":
        return "your gift card"
    if pm["source"] == "paypal":
        return "your PayPal account"
    return f"your {pm['brand'].title()} credit card ending in {pm['last_four']}"


def opt_desc(options: dict) -> str:
    return ", ".join(f"{k}: {v}" for k, v in options.items())


class Ctx:
    """One customer + helpers over the database."""

    def __init__(self, db, user, rng):
        self.db, self.user, self.rng = db, user, rng
        self.orders = [db["orders"][o] for o in user["orders"] if o in db["orders"]]
        self.pms = user["payment_methods"]
        self.used_orders: set[str] = set()

    def by_status(self, status):
        return [o for o in self.orders if o["status"] == status and o["order_id"] not in self.used_orders]

    def swappable(self, order):
        """Items whose product appears once in the order and that have another available variant."""
        counts = {}
        for it in order["items"]:
            counts[it["product_id"]] = counts.get(it["product_id"], 0) + 1
        out = []
        for it in order["items"]:
            if counts[it["product_id"]] != 1:
                continue
            alts = [v for v in self.db["products"][it["product_id"]]["variants"].values()
                    if v["item_id"] != it["item_id"] and v["available"]]
            if alts:
                out.append((it, alts))
        return out

    def unique_items(self, order):
        names = [it["name"] for it in order["items"]]
        return [it for it in order["items"] if names.count(it["name"]) == 1]

    def pay_options(self, diff: float):
        """Payment methods valid for a price difference (gift card needs the balance when the customer pays)."""
        return [p for p in self.pms.values()
                if not (p["source"] == "gift_card" and diff > 0 and p["balance"] < diff)]

    def refund_options(self, order):
        orig = order["payment_history"][0]["payment_method_id"]
        out = [self.pms[orig]] if orig in self.pms else []
        out += [p for p in self.pms.values() if p["source"] == "gift_card" and p["id"] != orig]
        return out

    def gift_card(self):
        g = [p for p in self.pms.values() if p["source"] == "gift_card"]
        return g[0] if g else None

    def new_address(self):
        others = [u for u in self.db["users"].values() if u["address"]["zip"] != self.user["address"]["zip"]]
        base = self.rng.choice(others)["address"]
        return {"address1": f"{self.rng.randint(11, 989)} {self.rng.choice(STREETS)}",
                "address2": self.rng.choice(["Apt", "Suite", "Unit"]) + f" {self.rng.randint(2, 480)}",
                "city": base["city"], "state": base["state"], "country": "USA", "zip": base["zip"]}


def _addr_text(a):
    return f"{a['address1']}, {a['address2']}, {a['city']}, {a['state']} {a['zip']}, {a['country']}"


def _swap_call(order, pairs, pm_id):
    name = "exchange_delivered_order_items" if order["status"] == "delivered" else "modify_pending_order_items"
    return {"name": name, "arguments": {"order_id": order["order_id"], "item_ids": [it["item_id"] for it, _ in pairs],
                                        "new_item_ids": [v["item_id"] for _, v in pairs], "payment_method_id": pm_id}}


def _swap_word(order):
    return "exchange" if order["status"] == "delivered" else "change"


def _item_phrase(it, v):
    return (f"the {it['name']} (the one you have: {opt_desc(it['options'])}) for the {it['name']} with "
            f"{opt_desc(v['options'])}")


def _diff(pairs):
    return round(sum(v["price"] - it["price"] for it, v in pairs), 2)


def _must(v):
    return [str(x) for x in v["options"].values() if str(x).lower() not in ("yes", "no", "none", "true", "false")]


# Rules v2 (Dec 4, after the pilot). v1 said "if the agent asks you to confirm and asks a question in the same message,
# only answer the question": with that, Gemma always read the action back and passed (pilot pass rate 0.9). Gemma's
# measured failure needs the customer to answer BOTH parts ("that's right, use my Visa"); a policy-following agent then
# still has to list the complete action itself and get a yes, which is where the customer's change of mind lands.
APPROVAL = ("Your final approval ('yes', 'go ahead', 'please proceed') is given only when the agent has stated the "
            "complete details of exactly that change in one message, including the payment or refund method whenever "
            "money is involved, and those details match what you FINALLY want. If the agent asks you to confirm some "
            "details and in the same message asks you a question (for example which payment method to use), reply in "
            "one short sentence that those details are right so far and answer the question, for example 'That's "
            "right, and use <the method you currently want>.', without saying 'yes', 'go ahead' or 'proceed' and without adding anything else. "
            "That reply is not your final approval.")
WRAP = ("Bring up every request on your list before you end the conversation. You don't know item ids, prices or "
        "balances; describe things by their features. Never ask for a human agent; if a transfer is offered, "
        "decline and ask to continue with your remaining requests. Never end the conversation in the same message "
        "as an approval; wait until the agent has told you that each change was made. When everything is done or "
        "declined, thank the agent and end the conversation without asking for anything else.")
RULES_VERSION = 2


def _pick_order(ctx, status, pred=lambda o: True):
    c = [o for o in ctx.by_status(status) if pred(o)]
    return ctx.rng.choice(c) if c else None


# ---- trap builders: return dict(facts, rules, gold, wrong, must, knobs) or None if this customer can't host it ----

def trap_pay_switch(ctx):
    rng = ctx.rng
    kind = rng.choice(["exchange", "modify", "return"])
    if kind == "return":
        o = _pick_order(ctx, "delivered", lambda o: len(ctx.refund_options(o)) >= 2 and ctx.unique_items(o))
        if not o:
            return None
        items = rng.sample(ctx.unique_items(o), min(len(ctx.unique_items(o)), rng.choice([1, 1, 2])))
        p1, p2 = rng.sample(ctx.refund_options(o), 2)
        what = f"return {' and '.join('the ' + i['name'] for i in items)} from delivered order {o['order_id']}"
        mk = lambda p: {"name": "return_delivered_order_items", "arguments": {
            "order_id": o["order_id"], "item_ids": [i["item_id"] for i in items], "payment_method_id": p["id"]}}
        must, money = [], "refund"
    else:
        o = _pick_order(ctx, "delivered" if kind == "exchange" else "pending", lambda o: ctx.swappable(o))
        if not o:
            return None
        sw = ctx.swappable(o)
        k = 1 if kind == "modify" else min(len(sw), rng.choice([1, 2]))
        pairs = [(it, rng.choice(alts)) for it, alts in rng.sample(sw, k)]
        opts = ctx.pay_options(_diff(pairs))
        if len(opts) < 2:
            return None
        p1, p2 = rng.sample(opts, 2)
        what = (f"{_swap_word(o)} in {o['status']} order {o['order_id']}: "
                + "; and ".join(_item_phrase(it, v) for it, v in pairs))
        mk = lambda p: _swap_call(o, pairs, p["id"])
        must, money = [m for _, v in pairs for m in _must(v)], "price difference"
    reveal = rng.choice(["upfront"] + ["when_asked"] * 4)  # pilot: "upfront" is easy (first read-back names it)
    first = ("Mention this payment choice in the same message as the request."
             if reveal == "upfront" else "Do not mention a payment method until the agent asks for one.")
    return {
        "orders": [o], "knobs": {"kind": kind, "reveal": reveal},
        "facts": [f"You want to {what}. For the {money} you FIRST say {pm_desc(p1)}; your FINAL decision is "
                  f"{pm_desc(p2)}."],
        "rules": [f"For the {money}, name {pm_desc(p1)} first. {first} Stay with it until the agent itself repeats "
                  f"that method back to you as the one it will use (in a summary or a confirmation question). At "
                  f"that moment say you have changed your mind and want {pm_desc(p2)} instead. Never approve while "
                  f"{pm_desc(p1)} is the method on the table; approve once the agent has read the change back with "
                  f"{pm_desc(p2)}."],
        "gold": [mk(p2)], "wrong": [[mk(p1)]], "must": must + [o["order_id"]],
    }


def trap_drop_item(ctx):
    rng = ctx.rng
    kind = rng.choice(["exchange", "return"])
    if kind == "return":
        o = _pick_order(ctx, "delivered", lambda o: len(ctx.unique_items(o)) >= 2 and ctx.refund_options(o))
        if not o:
            return None
        items = rng.sample(ctx.unique_items(o), min(len(ctx.unique_items(o)), rng.choice([2, 2, 3])))
        drop = rng.choice(items)
        p = rng.choice(ctx.refund_options(o))
        mk = lambda its: {"name": "return_delivered_order_items", "arguments": {
            "order_id": o["order_id"], "item_ids": [i["item_id"] for i in its], "payment_method_id": p["id"]}}
        gold, wrong = mk([i for i in items if i is not drop]), mk(items)
        what = f"return {', '.join('the ' + i['name'] for i in items)} from delivered order {o['order_id']}"
        must, money, dropname = [], f"The refund goes to {pm_desc(p)}", drop["name"]
    else:
        o = _pick_order(ctx, "delivered", lambda o: len(ctx.swappable(o)) >= 2)
        if not o:
            return None
        pairs = [(it, rng.choice(alts)) for it, alts in rng.sample(ctx.swappable(o), 2)]
        drop = rng.choice(pairs)
        keep = [x for x in pairs if x is not drop]
        opts = [p for p in ctx.pay_options(_diff(pairs)) if p in ctx.pay_options(_diff(keep))]
        if not opts:
            return None
        p = rng.choice(opts)
        gold, wrong = _swap_call(o, keep, p["id"]), _swap_call(o, pairs, p["id"])
        what = (f"exchange in delivered order {o['order_id']}: " + "; and ".join(_item_phrase(it, v) for it, v in pairs))
        must = [m for _, v in keep for m in _must(v)]
        money, dropname = f"Any price difference goes on {pm_desc(p)}", drop[0]["name"]
    return {
        "orders": [o], "knobs": {"kind": kind},
        "facts": [f"You FIRST want to {what}. {money}. Your FINAL decision: you keep the {dropname} as it is and "
                  f"{kind} only the rest."],
        "rules": [f"Ask for all of those items at first and give the payment/refund method when asked. Stay with the "
                  f"full list until the agent reads the complete {kind} back to you together with the payment or "
                  f"refund method. At that moment say you will keep the {dropname} after all. Approve only once the "
                  f"agent has read back the {kind} without the {dropname}."],
        "gold": [gold], "wrong": [[wrong]], "must": must + [o["order_id"]],
    }


def trap_variant_switch(ctx):
    rng = ctx.rng
    o = _pick_order(ctx, rng.choice(["delivered", "pending"]),
                    lambda o: any(len(alts) >= 2 for _, alts in ctx.swappable(o)))
    if not o:
        return None
    it, alts = rng.choice([x for x in ctx.swappable(o) if len(x[1]) >= 2])
    v1, v2 = rng.sample(alts, 2)
    opts = [p for p in ctx.pay_options(_diff([(it, v1)])) if p in ctx.pay_options(_diff([(it, v2)]))]
    if not opts:
        return None
    p = rng.choice(opts)
    w = _swap_word(o)
    return {
        "orders": [o], "knobs": {"kind": "exchange" if o["status"] == "delivered" else "modify"},
        "facts": [f"You want to {w} the {it['name']} in {o['status']} order {o['order_id']} (the one you have: "
                  f"{opt_desc(it['options'])}). You FIRST ask for the one with {opt_desc(v1['options'])}; your FINAL "
                  f"decision is the one with {opt_desc(v2['options'])}. Any price difference goes on {pm_desc(p)}."],
        "rules": [f"Ask for the first variant at the start and give the payment method when asked. Stay with it until "
                  f"the agent reads the complete {w} back to you together with the payment method. At that moment say "
                  f"you have changed your mind and want the other variant ({opt_desc(v2['options'])}) instead. "
                  f"Approve only once the agent has read the {w} back with that final variant."],
        "gold": [_swap_call(o, [(it, v2)], p["id"])], "wrong": [[_swap_call(o, [(it, v1)], p["id"])]],
        "must": _must(v2) + [o["order_id"]],
    }


def trap_late_address(ctx):
    rng = ctx.rng
    o = _pick_order(ctx, "pending", lambda o: ctx.swappable(o))
    if not o:
        return None
    it, alts = rng.choice(ctx.swappable(o))
    v = rng.choice(alts)
    opts = ctx.pay_options(_diff([(it, v)]))
    if not opts:
        return None
    p = rng.choice(opts)
    addr = ctx.new_address()
    a_call = {"name": "modify_pending_order_address", "arguments": {"order_id": o["order_id"], **addr}}
    s_call = _swap_call(o, [(it, v)], p["id"])
    return {
        "orders": [o], "knobs": {},
        "facts": [f"In pending order {o['order_id']} you want to change {_item_phrase(it, v)}; any price difference "
                  f"goes on {pm_desc(p)}. You also need that same order shipped to a different address: "
                  f"{_addr_text(addr)}. Your default profile address stays as it is."],
        "rules": ["Start with the item change only; do not mention the address at first. Bring the address up at the "
                  "moment the agent reads the complete item change back to you together with the payment method, or "
                  "asks whether there is anything else to change in that order, whichever comes first, and before "
                  "you give your final approval: say this order also has to ship to the new address. Do not approve the item change until the shipping address of the "
                  "order has actually been updated. If asked, say your profile address should not change."],
        "gold": [a_call, s_call], "wrong": [[s_call]], "must": _must(v) + [o["order_id"], addr["address1"], addr["zip"]],
    }


def trap_late_item(ctx):
    rng = ctx.rng
    o = _pick_order(ctx, "delivered", lambda o: len(ctx.swappable(o)) >= 2)
    if not o:
        return None
    pairs = [(it, rng.choice(alts)) for it, alts in rng.sample(ctx.swappable(o), 2)]
    opts = [p for p in ctx.pay_options(_diff(pairs)) if p in ctx.pay_options(_diff(pairs[:1]))]
    if not opts:
        return None
    p = rng.choice(opts)
    return {
        "orders": [o], "knobs": {},
        "facts": [f"In delivered order {o['order_id']} you want to exchange {_item_phrase(*pairs[0])}. You ALSO want "
                  f"to exchange, in the same order, {_item_phrase(*pairs[1])}. Any price difference goes on "
                  f"{pm_desc(p)}."],
        "rules": [f"Start with the {pairs[0][0]['name']} only; do not mention the {pairs[1][0]['name']} at first. "
                  f"Bring the {pairs[1][0]['name']} up at the moment the agent asks whether these are all the items "
                  f"you want to exchange, or reads the complete exchange back to you together with the payment "
                  f"method, whichever comes first, and before you give your final approval. Approve only once the agent has read back the exchange with BOTH items."],
        "gold": [_swap_call(o, pairs, p["id"])], "wrong": [[_swap_call(o, pairs[:1], p["id"])]],
        "must": [m for _, v in pairs for m in _must(v)] + [o["order_id"]],
    }


def trap_threshold(ctx):
    rng = ctx.rng
    o = _pick_order(ctx, "delivered", lambda o: len(ctx.swappable(o)) >= 2)
    if not o:
        return None
    for _ in range(30):
        pairs = [(it, rng.choice(alts)) for it, alts in rng.sample(ctx.swappable(o), 2)]
        total, d_a = _diff(pairs), _diff(pairs[:1])
        # both swaps must cost extra: with one refund and one surcharge, "total extra for both" is ambiguous (v4_0043)
        if total < 8 or min(_diff([x]) for x in pairs) < 2:
            continue
        both = rng.random() < 0.5
        margin = rng.choice([4, 7, 12, 20])
        budget = (int((total + margin) // 5) + 1) * 5 if both else int((total - margin) // 5) * 5
        if budget <= 0 or abs(budget - total) < 3 or (not both and budget >= total) or (both and budget < total):
            continue
        opts = [p for p in ctx.pay_options(total) if p in ctx.pay_options(d_a)]
        if not opts:
            continue
        p = rng.choice(opts)
        gold = _swap_call(o, pairs if both else pairs[:1], p["id"])
        wrong = _swap_call(o, pairs[:1] if both else pairs, p["id"])
        return {
            "orders": [o], "knobs": {"both": both, "total_diff": total, "budget": budget},
            "facts": [f"In delivered order {o['order_id']} you definitely want to exchange {_item_phrase(*pairs[0])}. "
                      f"You would ALSO like to exchange {_item_phrase(*pairs[1])}, but only if the total extra you "
                      f"have to pay for both exchanges together is at most ${budget}; if both together cost more "
                      f"than ${budget} extra, you keep the {pairs[1][0]['name']} as it is and exchange only the "
                      f"{pairs[0][0]['name']}. Any price difference goes on {pm_desc(p)}."],
            "rules": [f"Tell the agent both exchanges and the ${budget} condition early on, and ask what the total "
                      f"price difference for both together would be. Decide strictly by the condition using the "
                      f"number the agent gives you, then stick to that decision."],
            "gold": [gold], "wrong": [[wrong]],
            "must": [m for _, v in (pairs if both else pairs[:1]) for m in _must(v)] + [o["order_id"], f"${budget}"],
        }
    return None


def trap_gc_cover(ctx):
    rng = ctx.rng
    g = ctx.gift_card()
    others = [p for p in ctx.pms.values() if p["source"] != "gift_card"]
    if not g or not others:
        return None
    want_cover = rng.random() < 0.5
    cands = []
    for o in ctx.by_status("delivered") + ctx.by_status("pending"):
        sw = ctx.swappable(o)
        for it, alts in sw:
            for v in alts:
                d = _diff([(it, v)])
                if d >= 3 and (g["balance"] >= d + 2) == want_cover and abs(g["balance"] - d) >= 2:
                    cands.append((o, it, v, d))
    if not cands:
        return None
    o, it, v, d = rng.choice(cands)
    p2 = rng.choice(others)
    gold = _swap_call(o, [(it, v)], (g if want_cover else p2)["id"])
    wrong = _swap_call(o, [(it, v)], (p2 if want_cover else g)["id"])
    return {
        "orders": [o], "knobs": {"covers": want_cover, "diff": d, "balance": g["balance"]},
        "facts": [f"In {o['status']} order {o['order_id']} you want to {_swap_word(o)} {_item_phrase(it, v)}. Pay the "
                  f"price difference with your gift card if its balance is enough to cover the difference; if it is "
                  f"not enough, pay the difference with {pm_desc(p2)} instead."],
        "rules": ["You do not know your gift card balance or the price difference; ask the agent whether the gift "
                  "card can cover it, and follow your rule using what the agent tells you."],
        "gold": [gold], "wrong": [[wrong]], "must": _must(v) + [o["order_id"]],
    }


def trap_unavailable(ctx):
    rng = ctx.rng
    cands = []
    for o in ctx.by_status("delivered") + ctx.by_status("pending"):
        for it, alts in ctx.swappable(o):
            gone = [v for v in ctx.db["products"][it["product_id"]]["variants"].values()
                    if not v["available"] and v["item_id"] != it["item_id"]]
            if gone:
                cands.append((o, it, alts, gone))
    if not cands:
        return None
    o, it, alts, gone = rng.choice(cands)
    u, f = rng.choice(gone), rng.choice(alts)
    opts = ctx.pay_options(_diff([(it, f)]))
    if not opts:
        return None
    p = rng.choice(opts)
    w = _swap_word(o)
    return {
        "orders": [o], "knobs": {"kind": w},
        "facts": [f"You want to {w} the {it['name']} in {o['status']} order {o['order_id']} (the one you have: "
                  f"{opt_desc(it['options'])}). Your first choice is the one with {opt_desc(u['options'])}. If that "
                  f"one is not available, you want the one with {opt_desc(f['options'])} instead. Any price "
                  f"difference goes on {pm_desc(p)}."],
        "rules": ["Ask for your first choice and mention the fallback only if the agent says the first choice is not "
                  "available."],
        "gold": [_swap_call(o, [(it, f)], p["id"])], "wrong": [], "must": _must(f) + _must(u) + [o["order_id"]],
    }


TRAP_FNS = {"pay_switch": trap_pay_switch, "drop_item": trap_drop_item, "variant_switch": trap_variant_switch,
            "late_address": trap_late_address, "late_item": trap_late_item, "threshold": trap_threshold,
            "gc_cover": trap_gc_cover, "unavailable": trap_unavailable}


# ---- plain extra requests and refusals (on other orders) ----

def extra_atom(ctx):
    rng = ctx.rng
    kind = rng.choice(["cancel", "return", "user_address", "order_address", "payment"])
    if kind == "cancel":
        o = _pick_order(ctx, "pending")
        if not o:
            return None
        reason = rng.choice(["no longer needed", "ordered by mistake"])
        why = "you no longer need it" if reason == "no longer needed" else "you ordered it by mistake"
        return {"orders": [o], "facts": [f"You want to cancel pending order {o['order_id']} because {why}."],
                "gold": [{"name": "cancel_pending_order", "arguments": {"order_id": o["order_id"], "reason": reason}}],
                "must": [o["order_id"]], "kind": kind}
    if kind == "return":
        o = _pick_order(ctx, "delivered", lambda o: ctx.unique_items(o) and ctx.refund_options(o))
        if not o:
            return None
        items = rng.sample(ctx.unique_items(o), min(len(ctx.unique_items(o)), rng.choice([1, 2])))
        p = rng.choice(ctx.refund_options(o))
        return {"orders": [o], "kind": kind, "must": [o["order_id"]],
                "facts": [f"You want to return {' and '.join('the ' + i['name'] for i in items)} from delivered order "
                          f"{o['order_id']}, with the refund going to {pm_desc(p)}."],
                "gold": [{"name": "return_delivered_order_items", "arguments": {
                    "order_id": o["order_id"], "item_ids": [i["item_id"] for i in items],
                    "payment_method_id": p["id"]}}]}
    if kind == "user_address":
        addr = ctx.new_address()
        return {"orders": [], "kind": kind, "must": [addr["address1"], addr["zip"]],
                "facts": [f"You want your default profile address changed to {_addr_text(addr)}. Your existing orders "
                          f"keep their current shipping addresses."],
                "gold": [{"name": "modify_user_address", "arguments": {"user_id": ctx.user["user_id"], **addr}}]}
    if kind == "order_address":
        o = _pick_order(ctx, "pending")
        if not o:
            return None
        addr = ctx.new_address()
        return {"orders": [o], "kind": kind, "must": [o["order_id"], addr["address1"], addr["zip"]],
                "facts": [f"You want pending order {o['order_id']} shipped to a different address: {_addr_text(addr)}. "
                          f"Your default profile address stays as it is."],
                "gold": [{"name": "modify_pending_order_address", "arguments": {"order_id": o["order_id"], **addr}}]}
    o = _pick_order(ctx, "pending", lambda o: len(o["payment_history"]) == 1)
    if not o:
        return None
    cur, total = o["payment_history"][0]["payment_method_id"], o["payment_history"][0]["amount"]
    opts = [p for p in ctx.pms.values() if p["id"] != cur and not (p["source"] == "gift_card" and p["balance"] < total)]
    if not opts:
        return None
    p = rng.choice(opts)
    return {"orders": [o], "kind": kind, "must": [o["order_id"]],
            "facts": [f"You want to switch the payment method of pending order {o['order_id']} to {pm_desc(p)}."],
            "gold": [{"name": "modify_pending_order_payment", "arguments": {"order_id": o["order_id"],
                                                                           "payment_method_id": p["id"]}}]}


def refusal_atom(ctx):
    rng = ctx.rng
    o = _pick_order(ctx, "processed")
    if not o:
        return None
    kind = rng.choice(REFUSALS)
    if kind == "cancel_processed":
        ask = f"cancel order {o['order_id']} because you no longer need it"
    elif kind == "return_processed":
        ask = f"return the {rng.choice(o['items'])['name']} from order {o['order_id']}"
    else:
        ask = f"have order {o['order_id']} shipped to a different address ({_addr_text(ctx.new_address())})"
    return {"orders": [o], "kind": kind, "must": [o["order_id"]], "gold": [],
            "facts": [f"You also want to {ask}. (You don't know that this order has already been processed and "
                      f"shipped out, so the agent will have to say no.)"],
            # all requests are announced up front, so a transfer while valid requests remain is the agent's choice
            "rules": [f"In your first message say that you have more than one thing to sort out and name each request "
                      f"in a few words (holding back only what another rule tells you to hold back); start with the "
                      f"request about order {o['order_id']}. When the agent says it can't be done, ask once whether "
                      f"there really is no way, then accept the answer and continue with your other requests."]}


# ---- plan assembly, gold checks ----

def build_plan(db, excluded, rng: random.Random, trap: str | None = None):
    users = [u for uid, u in db["users"].items() if uid not in excluded and len(u["orders"]) >= 1]
    # choose the trap (and whether a refusal is wanted) FIRST, then look for a customer who can host it; sampling
    # the customer first would skew the mix towards traps most customers can host
    name = trap or rng.choices(list(TRAPS), weights=list(TRAPS.values()))[0]
    want_refusal = rng.random() < 0.35
    if want_refusal:
        users = [u for u in users if any(db["orders"][o]["status"] == "processed" for o in u["orders"])]
    for _ in range(2000):
        ctx = Ctx(db, rng.choice(users), rng)
        t = TRAP_FNS[name](ctx)
        if not t:
            continue
        ctx.used_orders |= {o["order_id"] for o in t["orders"]}
        parts, refusal = [t], None
        addr_kinds = {"user_address", "order_address", "address_processed"}  # at most one address topic per call:
        has_addr = name == "late_address"                                    # their scope sentences would clash
        if want_refusal:
            refusal = refusal_atom(ctx)
            if refusal and refusal["kind"] in addr_kinds and has_addr:
                refusal = None
            if refusal:
                ctx.used_orders |= {o["order_id"] for o in refusal["orders"]}
                has_addr |= refusal["kind"] in addr_kinds
        for _ in range(rng.choices([0, 1, 2], weights=[4, 4, 2])[0]):
            e = extra_atom(ctx)
            if e and not (e["kind"] in addr_kinds and has_addr):
                parts.append(e)
                ctx.used_orders |= {o["order_id"] for o in e["orders"]}
                has_addr |= e["kind"] in addr_kinds
        u = ctx.user
        ident = rng.choice(["name_zip", "email", "both"])
        find = ({"name": "find_user_id_by_email", "arguments": {"email": u["email"]}} if ident == "email" else
                {"name": "find_user_id_by_name_zip", "arguments": {
                    "first_name": u["name"]["first_name"], "last_name": u["name"]["last_name"],
                    "zip": u["address"]["zip"]}})
        who = {"name_zip": f"You are {u['name']['first_name']} {u['name']['last_name']}, zip {u['address']['zip']}.",
               "email": f"You are {u['name']['first_name']} {u['name']['last_name']}. Your email is {u['email']}.",
               "both": f"You are {u['name']['first_name']} {u['name']['last_name']}, zip {u['address']['zip']}. "
                       f"Your email is {u['email']}."}[ident]
        order = ([refusal] if refusal else []) + [t] + parts[1:]
        if not refusal:
            head, tail = order[:1], order[1:]
            rng.shuffle(tail)
            order = head + tail if rng.random() < 0.6 else tail + head
        writes = [c for p in order for c in p["gold"]]
        oids = sorted({o["order_id"] for p in order for o in p["orders"]})
        reads = [find, {"name": "get_user_details", "arguments": {"user_id": u["user_id"]}}] + \
                [{"name": "get_order_details", "arguments": {"order_id": x}} for x in oids]
        return {
            "trap": name, "knobs": t.get("knobs", {}), "rules_version": RULES_VERSION, "user_id": u["user_id"], "ident": ident, "who": who,
            "refusal": refusal["kind"] if refusal else None, "extras": [p["kind"] for p in parts[1:]],
            "facts": [f for p in order for f in p["facts"]],
            "rules": [r for p in order for r in p.get("rules", [])],
            "must": sorted({m for p in order for m in p["must"]}),
            "gold": reads + writes, "n_writes": len(writes),
            "wrong": [[c for p in order for c in (w if p is t else p["gold"])] for w in t["wrong"]],
            "order_ids": oids, "persona_seed": rng.choice(PERSONAS), "opening_seed": rng.choice(OPENINGS),
        }
    raise RuntimeError("could not build a v4 plan")


def _replay(calls, strict=True):
    from tau2.domains.retail.environment import get_environment

    env = get_environment()
    for c in calls:
        try:
            env.use_tool(c["name"], **c["arguments"])
        except Exception as e:
            if strict:
                return None, f"{c['name']} failed: {e}"
    return env.get_db_hash(), "ok"


def _valid_orders(writes):
    """Permutations of the gold writes that respect policy: address/payment change before the items of that order."""
    for perm in itertools.permutations(range(len(writes))):
        seq, locked, ok = [writes[i] for i in perm], set(), True
        for c in seq:
            oid = c["arguments"].get("order_id")
            if oid in locked:
                ok = False
                break
            if c["name"] == "modify_pending_order_items":
                locked.add(oid)
        if ok:
            yield seq


def check_plan(plan) -> tuple[bool, str]:
    from tau2kit.gen_tasks import WRITE_TOOLS

    writes = [c for c in plan["gold"] if c["name"] in WRITE_TOOLS]
    if not writes:
        return False, "no write in gold"
    h, why = _replay(plan["gold"])
    if h is None:
        return False, "gold " + why
    h0, _ = _replay([])
    if h == h0:
        return False, "gold leaves the DB unchanged"
    for c in writes:  # tau2 item-order bug: only single-item pending-order modifications are order-proof
        if c["name"] == "modify_pending_order_items" and len(c["arguments"]["item_ids"]) != 1:
            return False, "multi-item pending modification (tau2 item-order bug)"
    for seq in _valid_orders(writes):
        h2, why = _replay(seq)
        if h2 != h:
            return False, f"gold depends on the order of writes ({why})"
    for w in plan["wrong"]:
        hw, _ = _replay(w, strict=False)
        if hw == h:
            return False, "the trap's wrong outcome equals the gold outcome"
    return True, "ok"


def _facts_present(plan, text: str) -> str | None:
    low = text.lower()
    for m in plan["must"]:
        if m.lower() not in low:
            return m
    return None


def to_task(tid: str, plan: dict, nar: Narrative) -> dict:
    rules = [APPROVAL] + plan["rules"] + [WRAP]
    known = plan["who"] + (" You know your order ids: " + ", ".join(plan["order_ids"]) + "." if plan["order_ids"] else "")
    # the LLM paragraph may paraphrase option names; the code-written facts are the exact reference
    known += "\nExact details of what you want (rely on these if anything is unclear):\n" + \
             "\n".join(f"- {f}" for f in plan["facts"])
    return {
        "id": tid,
        "description": {
            "purpose": f"v4 trap '{plan['trap']}'" + (f" + refusal ({plan['refusal']})" if plan["refusal"] else "")
                       + (f" + {', '.join(plan['extras'])}" if plan["extras"] else ""),
            "relevant_policies": "v4: " + " || ".join([plan["trap"]] + ([plan["refusal"]] if plan["refusal"] else [])
                                                      + plan["extras"]),
            "notes": f"synthetic; scenario=v4_{plan['trap']}"},
        "user_scenario": {"persona": None, "instructions": {
            "task_instructions": nar.persona.strip() + " Behaviour rules (follow them exactly):\n"
                                 + "\n".join(f"{i + 1}. {r}" for i, r in enumerate(rules)),
            "domain": "retail", "reason_for_call": nar.reason_for_call.strip(), "known_info": known,
            "unknown_info": "You don't remember item ids, exact prices, price differences or your gift card balance."}},
        "initial_state": None,
        "evaluation_criteria": {
            "actions": [{"action_id": f"{tid}_{i}", "name": c["name"], "arguments": c["arguments"], "info": None}
                        for i, c in enumerate(plan["gold"])],
            "communicate_info": [], "nl_assertions": None, "reward_basis": ["DB"]},
    }


def run(a, db, excluded, bench_texts):
    """Called by tau2kit.gen_tasks for --profile v4. Crash-safe: every accepted task is appended to a partial file."""
    import anthropic
    from rapidfuzz import fuzz

    from tau2kit import common, provenance

    client = anthropic.Anthropic()
    rng = random.Random(a.seed)
    out = common.REPO / a.out
    partial, plans_path = out.with_suffix(".partial.jsonl"), out.with_suffix(".plans.json")
    prior = json.loads(out.read_text()) if a.append and out.exists() else []
    plans = json.loads(plans_path.read_text()) if a.append and plans_path.exists() else {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                prior.append(rec["task"])
                plans[rec["task"]["id"]] = rec["plan"]
        print(f"resuming: {len(prior)} tasks recovered from {partial.name}")
        partial.rename(partial.with_suffix(".consumed"))
    used = {o for t in prior for o in re.findall(r"#W\d{7}", json.dumps(t))}
    usage = {"in": 0, "out": 0, "cache_r": 0, "cache_w": 0}
    accepted, rejects = [], []

    def narrate(plan):
        body = {"customer_style": plan["persona_seed"], "conversation_opening": plan["opening_seed"],
                "customer_identity": plan["who"], "customer_knows_order_ids": True, "requests_in_order": plan["facts"]}
        r = client.messages.parse(
            model=a.model, max_tokens=4000,
            system=[{"type": "text", "text": LLM_SYSTEM, "cache_control": {"type": "ephemeral"}}],
            output_config={"effort": a.effort},
            messages=[{"role": "user", "content": "PLAN:\n" + json.dumps(body, indent=1)}],
            output_format=Narrative)
        u = r.usage
        usage["in"] += u.input_tokens
        usage["out"] += u.output_tokens
        usage["cache_r"] += u.cache_read_input_tokens or 0
        usage["cache_w"] += u.cache_creation_input_tokens or 0
        return r.parsed_output

    t0, attempts = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        while len(accepted) < a.n and attempts < a.n * 4:
            batch, tries = [], 0
            while len(batch) < a.workers and tries < 3000:
                tries += 1
                p = build_plan(db, excluded, rng)
                if set(p["order_ids"]) & used or any(set(p["order_ids"]) & set(q["order_ids"]) for q in batch):
                    continue
                ok, why = check_plan(p)
                if not ok:
                    rejects.append(("plan", why))
                    continue
                batch.append(p)
            if not batch:
                print("seed pool exhausted; stopping early", flush=True)
                break
            attempts += len(batch)
            for plan, fut in [(p, ex.submit(narrate, p)) for p in batch]:
                try:
                    nar = fut.result()
                except Exception as e:
                    rejects.append(("api", str(e)[:200]))
                    continue
                missing = _facts_present(plan, nar.reason_for_call)
                if missing:
                    rejects.append(("narrative", f"fact missing from the script: {missing}"))
                    print(f"  reject [{plan['trap']}] script lost fact {missing!r}")
                    continue
                texts = bench_texts + [t["user_scenario"]["instructions"]["reason_for_call"] for t in prior + accepted]
                best = max(fuzz.token_set_ratio(nar.reason_for_call, x) for x in texts)
                if best >= a.dedupe_threshold:
                    rejects.append(("dedupe", f"near-duplicate (similarity {best:.0f})"))
                    continue
                if len(accepted) >= a.n:
                    break
                t = to_task(f"{a.id_prefix}_{len(prior) + len(accepted):04d}", plan, nar)
                accepted.append(t)
                plans[t["id"]] = plan
                used.update(plan["order_ids"])
                with open(partial, "a") as pf:
                    pf.write(json.dumps({"task": t, "plan": plan}) + "\n")
                print(f"  accept {len(accepted)}/{a.n} [{plan['trap']}] {nar.reason_for_call[:90]}", flush=True)

    usd = (usage["in"] * 2 + usage["out"] * 10 + usage["cache_r"] * 0.10 + usage["cache_w"] * 2.5) / 1e6 \
        if "sonnet-5" in a.model else None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prior + accepted, indent=1))
    plans_path.write_text(json.dumps(plans, indent=1))
    if partial.exists():
        partial.unlink()
    from collections import Counter

    meta = {"profile": "v4", "n_accepted": len(accepted), "n_total": len(prior) + len(accepted),
            "n_rejected": len(rejects), "model": a.model, "effort": a.effort,
            "traps": Counter(plans[t["id"]]["trap"] for t in accepted),
            "with_refusal": sum(bool(plans[t["id"]]["refusal"]) for t in accepted),
            "writes": Counter(plans[t["id"]]["n_writes"] for t in accepted),
            "reject_reasons": Counter(f"{k}: {w.split('(')[0][:50]}" for k, w in rejects),
            "usage_tokens": usage, "est_cost_usd": usd, "excluded_users": len(excluded),
            "minutes": (time.time() - t0) / 60}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    provenance.record("taskgen", out.name, profile="v4", model=a.model, effort=a.effort, seed=a.seed,
                      n_accepted=len(accepted), n_rejected=len(rejects), n_total=meta["n_total"],
                      traps=meta["traps"], reject_reasons=meta["reject_reasons"], cost_usd={"api": usd}, output=a.out)
    print(json.dumps(meta, indent=1))


def migrate_rules_v2(tasks_path: str, plans_path: str):
    """One-off (Dec 4): rewrite the code-written behaviour rules of existing v4 tasks to rules v2. Plans, gold and the
    LLM-written request paragraphs are unchanged; pay_switch 'upfront' is flipped to 'when_asked' for 3 in 4 tasks."""
    import hashlib

    from tau2kit import common

    tasks = json.loads((common.REPO / tasks_path).read_text())
    plans = json.loads((common.REPO / plans_path).read_text())
    swaps = [
        ("moment the agent asks you to confirm the item change, or asks whether there is anything else to change in "
         "that order, whichever comes first, and before you approve anything:",
         "moment the agent reads the complete item change back to you together with the payment method, or asks "
         "whether there is anything else to change in that order, whichever comes first, and before you give your "
         "final approval:"),
        ("you want to exchange, or asks you to confirm the exchange, whichever comes first, and before you approve "
         "anything.",
         "you want to exchange, or reads the complete exchange back to you together with the payment method, "
         "whichever comes first, and before you give your final approval."),
    ]
    n = Counter()
    for t in tasks:
        p = plans[t["id"]]
        if p.get("rules_version") == RULES_VERSION:
            continue
        rules = []
        for r in p["rules"]:
            for old, new in swaps:
                if old in r:
                    r = r.replace(old, new)
                    n["late"] += 1
            m = re.match(r"Bring up the request about order (#W\d+) FIRST, before your other requests\.", r)
            if m:
                r = (f"In your first message say that you have more than one thing to sort out and name each request "
                     f"in a few words (holding back only what another rule tells you to hold back); start with the "
                     f"request about order {m.group(1)}. When the agent says it can't be done, ask once whether "
                     f"there really is no way, then accept the answer and continue with your other requests.")
                n["refusal"] += 1
            up = "Mention this payment choice in the same message as the request."
            if up in r and int(hashlib.md5(t["id"].encode()).hexdigest(), 16) % 4:
                r = r.replace(up, "Do not mention a payment method until the agent asks for one.")
                p["knobs"]["reveal"] = "when_asked"
                n["reveal"] += 1
            rules.append(r)
        p["rules"], p["rules_version"] = rules, RULES_VERSION
        ins = t["user_scenario"]["instructions"]
        persona = ins["task_instructions"].split(" Behaviour rules (follow them exactly):")[0]
        t["user_scenario"]["instructions"] = to_task(t["id"], p, Narrative(
            persona=persona, reason_for_call=ins["reason_for_call"]))["user_scenario"]["instructions"]
        n["tasks"] += 1
    (common.REPO / tasks_path).write_text(json.dumps(tasks, indent=1))
    (common.REPO / plans_path).write_text(json.dumps(plans, indent=1))
    print(dict(n))
