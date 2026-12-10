"""Turns the desk's spoken English rules into exact rules, using an LLM.

Configure with environment variables (pick ONE provider):
  LLM_PROVIDER = gemini | openai | groq | anthropic | openrouter   (default: gemini)
  LLM_API_KEY  = your key
  LLM_MODEL    = optional model override
Compiled texts are cached in memory and on disk (rule_cache.json), so the same
text is never sent twice.
"""
import asyncio
import hashlib
import json
import os
import re

import httpx

PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "gemini-2.5-flash"),
    "openai": ("https://api.openai.com/v1/chat/completions", "gpt-4.1-mini"),
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "llama-3.3-70b-versatile"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "openai/gpt-4.1-mini"),
    "anthropic": ("https://api.anthropic.com/v1/messages", "claude-haiku-4-5"),
}

CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rule_cache.json")
_cache = {}
try:
    with open(CACHE_FILE) as fh:
        _cache = json.load(fh)
except Exception:
    _cache = {}
_inflight = {}

DECISIONS = {"APPROVE", "HOLD", "DECLINE"}
REASONS = {"ACCOUNT_TAKEOVER", "MULE_ACTIVITY", "SOCIAL_ENGINEERING_SCAM", "CARD_TESTING",
           "DORMANT_REACTIVATION", "NONE"}
OPS = {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"}

SYSTEM = r"""You compile a bank risk desk's spoken English fraud rule into an exact JSON rule. Output ONLY JSON.

OUTPUT FORMAT (one object):
{"when": <condition>, "decision": "APPROVE"|"HOLD"|"DECLINE", "reason": <reason>, "freeze": bool, "stop": bool}
condition := {"fact": <keyword>, "op": <op>, "value": <value>} | {"all": [condition,...]} | {"any": [condition,...]} | {"not": condition}
reason: ACCOUNT_TAKEOVER ("account takeover"), MULE_ACTIVITY ("mule activity"), SOCIAL_ENGINEERING_SCAM ("social engineering scam"), CARD_TESTING ("card testing"), DORMANT_REACTIVATION ("dormant reactivation"), NONE ("with no fraud reason").
freeze true only if text says "freeze the account". stop true if "don't check any further rules", false if "keep checking the rest".

OPERATORS and how they are spoken:
gte: "X or more", "at least X". lte: "X or less", "no more than X". gt: "more than X". lt: "less than X".
eq: "is/equals X". neq: "is not equal to X", "is something other than X". in: "is one of ...". not_in: "is none of ...".
contains_any: "contains any of these, ignoring case: ..." (value = array of strings exactly as quoted).
is_missing: "is missing or null" (value null). not: "it is not the case that ..." wraps the whole group it covers.
Grouping: "both A and B" -> all; "either A or B" -> any; "all of these"/"N things come together" -> all; "any one of these" -> any.
A top-level list of conditions joined by "and" is all.

VALUES: numbers are JSON integers exactly as written (keep negatives). Quoted text values are JSON strings exactly as quoted (case, spaces, Bangla kept). Booleans true/false, null is null.
TYPES MATTER: if the text says "the number 1" use 1 (integer) even for a boolean fact; "the string \"7000\"" -> "7000" (string). Never fix the type mismatch - copy it as said.
Enum values spoken in plain words map to the exact enum: rails NPSB, BEFTN, RTGS, INTERNAL; segments STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY, GENERAL ("elderly customers" -> "ELDERLY", "expat family" -> "EXPAT_FAMILY"); age bands "18-25","26-35","36-45","46-59","60+" ("aged 60 or more" -> "60+"); entry modes ONLINE, POS ("at a point of sale"/"in person" -> "POS"); verdicts FRAUD, LEGIT; event types TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY, LOGIN, SIM_SWAP, DEVICE_CHANGE, PASSWORD_RESET, BENEFICIARY_ADD, SALARY_CREDIT, REMITTANCE_IN, ANALYST_VERDICT.
"it's a transfer" / "it is a card payment" etc. -> {"fact":"event.type","op":"eq","value":"TRANSFER"} (only when the text actually states the event kind as a condition; a phrase like "a transfer to a payee they have never paid before" means BOTH event.type eq TRANSFER is NOT added — use only counterparty.is_new eq true; the kind is implied by the payee fact). Add an event.type condition only when the text names the kind as its own separate requirement such as "it's a card payment made online" -> event.type eq CARD_TXN and event.entry_mode eq ONLINE.
Every part said must appear; add nothing that is not said.

KEYWORDS (use exactly these names). If the text mentions something not defined below (a risk score, a window not listed), use a name starting with "undefined." e.g. "undefined.risk_score" - never substitute a similar keyword.

Event fields: event.type, event.amount, event.account_id, event.customer.id, event.customer.segment, event.customer.age_band, event.customer.account_age_days (days since account opened), event.customer.last_active_days (days since last active before tonight), event.customer.avg_monthly_out, event.customer.home_geo (usual city), event.geo (where event was made), event.device_id, event.rail, event.memo (free text the customer wrote), event.counterparty.account_id, event.counterparty.bank, event.counterparty.name (payee's name), event.counterparty.first_seen, event.agent_id, event.card_id, event.merchant.id, event.merchant.category, event.merchant.country, event.entry_mode, event.biller_category, event.source (who paid the salary), event.source_country, event.success, event.old_device_id, event.new_device_id, event.method (password reset method), event.beneficiary.account_id, event.beneficiary.bank, event.beneficiary.name, event.ref_seq, event.verdict.

Built-in facts:
account.balance = what the customer could still spend from the account just before this event (available balance).
txn.hour = hour on a Dhaka clock when it happened, 0-23.
txn.geo_is_home = whether the event's place is exactly the customer's usual city/home (boolean).
txn.amount_pct_of_monthly_avg = amount as a whole-number percentage of the customer's average monthly outgoing.
counterparty.is_new = transfer to a payee this customer has never paid before (boolean). "never paid before" -> eq true; "has paid before" -> eq false.
counterparty.first_seen_days = how many days ago (Dhaka calendar) the customer first paid this payee.
counterparty.confirmed_fraud = analysts have confirmed this payee as a fraudster (boolean).
counterparty.mins_since_beneficiary_add = full minutes since this customer last added this payee as a beneficiary.

Features ("outgoing payments" always means transfers, MFS cash-outs, card payments or bill payments; "earlier"/"before this one" = current event not counted; "including this one"/"this one too" = current counts):
f.agents_90m = number of different MFS agents among MFS cash-outs of the same account in the 90 min before, current included.
f.bills_20m = number of earlier bill payments of the same account in the 20 min before.
f.card_30m = number of earlier card payments of the same card in the 30 min before.
f.card_cnt_5m = same, 5 min.  f.card_count_10m = same, 10 min.  f.card_txn_15m = same, 15 min.
f.card_max_120m = largest amount among card payments of the same card in the 120 min before, current included.
f.card_max_30m = largest amount among earlier card payments of the same card in the 30 min before (current not counted).
f.cash_count_60m = number of earlier MFS cash-outs of the same CUSTOMER in the 60 min before.
f.cash_max_45m = largest amount among earlier MFS cash-outs of the same account in the 45 min before.
f.cashouts_10m = number of earlier MFS cash-outs of the same account in the 10 min before.
f.cp_senders_30m = number of different sending accounts among transfers to the same payee account in the 30 min before, current included.
f.cust_amt_60m = sum of amounts of earlier transfers or logins of the same customer in the 60 min before.
f.dev_big_60m = number of earlier transfers or MFS cash-outs from the same device with amount at least 10000 in the 60 min before.
f.dev_fail_30m = number of earlier failed logins on the same device in the 30 min before.
f.dev_people_60m = number of different customers among earlier logins or transfers on the same device in the 60 min before.
f.devices_60m = number of different devices among earlier logins of the same customer in the 60 min before.
f.failed_25m = number of earlier failed logins of the same customer in the 25 min before.
f.failed_logins_20m / f.failed_logins_30m / f.failed_logins_45m / f.failed_logins_60m = number of earlier failed logins of the same customer in the N min before (only N = 20,30,45,60 exist; failed logins in 25 min is f.failed_25m).
f.last_memo = memo of the latest earlier transfer of the same account.
f.last_out_memo = memo of the latest earlier transfer or MFS cash-out of the same account.
f.last_reset_method = method of the customer's latest earlier password reset.
f.mins_since_device_change = minutes since the customer's latest device change.
f.mins_since_fail = minutes since the customer's latest failed login.
f.mins_since_login = minutes since the customer's latest successful login.
f.mins_since_out = minutes since the account's latest earlier outgoing payment.
f.mins_since_reset = minutes since the customer's latest password reset.
f.mins_since_sim_swap = minutes since the customer's latest SIM swap ("SIM was swapped 60 minutes ago or less" -> lte 60).
f.new_device = the new device id of the customer's latest device change.
f.out_cnt_60m = number of earlier outgoing payments of the same account in the 60 min before.
f.out_count_10m / _15m / _20m / _25m / _30m = number of earlier outgoing payments of the same account in the N min before.
f.out_new_sum_90m = sum of amounts of earlier transfers of the same account to never-paid-before payees in the 90 min before.
f.out_sum_30m_inc = sum of amounts of outgoing payments of the same account in the 30 min before, current INCLUDED.
f.out_sum_15m / _30m / _60m / _90m = sum of amounts of earlier outgoing payments of the same account in the N min before (current not counted).
f.payers_60m = number of different sending accounts among EARLIER transfers to the same payee account in the 60 min before (current not counted).
f.senders_15m = number of different sending accounts among transfers to the same payee account in the 15 min before, current included.
f.senders_to_cp_60m = same over 60 min, current included.
f.small_card_10m = number of earlier card payments of the same card with amount at most 100 in the 10 min before.
f.tr_max_60m = largest amount among earlier transfers of the same account in the 60 min before.

EXAMPLE
Text: "Decline it as an account takeover and freeze the account when three things come together: the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. Once that matches, don't check any further rules."
Output: {"when":{"all":[{"fact":"f.mins_since_sim_swap","op":"lte","value":60},{"fact":"counterparty.is_new","op":"eq","value":true},{"any":[{"fact":"event.amount","op":"gte","value":50000},{"fact":"f.out_count_10m","op":"gte","value":1}]}]},"decision":"DECLINE","reason":"ACCOUNT_TAKEOVER","freeze":true,"stop":true}
"""


def _key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _valid_cond(c, depth=0):
    if not isinstance(c, dict) or depth > 12:
        return False
    if "all" in c or "any" in c:
        k = "all" if "all" in c else "any"
        return isinstance(c[k], list) and all(_valid_cond(x, depth + 1) for x in c[k])
    if "not" in c:
        return _valid_cond(c["not"], depth + 1)
    return isinstance(c.get("fact"), str) and c.get("op") in OPS


def _check(obj):
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    when = obj.get("when")
    if not _valid_cond(when):
        raise ValueError("bad condition")
    d, r = obj.get("decision"), obj.get("reason")
    if d not in DECISIONS or r not in REASONS:
        raise ValueError("bad outcome")
    freeze = bool(obj.get("freeze", False)) and d == "DECLINE"
    stop = obj.get("stop")
    if not isinstance(stop, bool):
        raise ValueError("bad stop")
    return {"when": when, "decision": d, "reason": r, "freeze": freeze, "stop": stop}


def _extract_json(s):
    s = s.strip()
    s = re.sub(r"^```(?:json)?", "", s).strip()
    s = re.sub(r"```$", "", s).strip()
    try:
        return json.loads(s)
    except Exception:
        i, j = s.find("{"), s.rfind("}")
        return json.loads(s[i:j + 1])


async def _call_llm(client, text):
    provider = os.environ.get("LLM_PROVIDER", "gemini").lower()
    key = os.environ.get("LLM_API_KEY", "")
    if not key:
        raise RuntimeError("LLM_API_KEY not set")
    url, model = PROVIDERS.get(provider, PROVIDERS["gemini"])
    model = os.environ.get("LLM_MODEL") or model
    user = "Text: " + json.dumps(text, ensure_ascii=False) + "\nOutput:"
    if provider == "anthropic":
        r = await client.post(url, headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                            "content-type": "application/json"},
                              json={"model": model, "max_tokens": 1500, "temperature": 0,
                                    "system": SYSTEM, "messages": [{"role": "user", "content": user}]})
        r.raise_for_status()
        out = "".join(b.get("text", "") for b in r.json()["content"])
    else:
        body = {"model": model, "temperature": 0,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"}}
        if provider == "gemini":
            body["reasoning_effort"] = os.environ.get("LLM_REASONING", "low")
        r = await client.post(url, headers={"Authorization": f"Bearer {key}"}, json=body)
        if r.status_code == 400 and "reasoning_effort" in body:
            body.pop("reasoning_effort")
            r = await client.post(url, headers={"Authorization": f"Bearer {key}"}, json=body)
        r.raise_for_status()
        out = r.json()["choices"][0]["message"]["content"]
    return _check(_extract_json(out))


async def _compile_text(text, deadline):
    k = _key(text)
    if k in _cache:
        return _cache[k]
    loop = asyncio.get_running_loop()
    last = None
    async with httpx.AsyncClient(timeout=httpx.Timeout(6.5)) as client:
        for attempt in range(3):
            remaining = deadline - loop.time()
            if remaining < 0.8:
                break
            try:
                res = await asyncio.wait_for(_call_llm(client, text), timeout=remaining - 0.3)
                _cache[k] = res
                _save()
                return res
            except Exception as e:  # retry on rate limit / bad output
                last = e
                await asyncio.sleep(0.3 * (attempt + 1))
    raise RuntimeError(f"compile failed: {last!r}")


def _save():
    try:
        tmp = CACHE_FILE + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(_cache, fh, ensure_ascii=False)
        os.replace(tmp, CACHE_FILE)
    except Exception:
        pass


def compile_text(text, budget=7.0):
    """Returns an awaitable future; concurrent requests for one text share it."""
    k = _key(text)
    fut = _inflight.get(k)
    if fut is None or (fut.done() and fut.exception() is not None):
        loop = asyncio.get_running_loop()
        fut = asyncio.ensure_future(_compile_text(text, loop.time() + budget))
        _inflight[k] = fut
    return fut


def prefetch(ruleset):
    try:
        for r in ruleset.get("rules", []):
            if isinstance(r, dict) and isinstance(r.get("text"), str) and r.get("enabled", True):
                f = compile_text(r["text"])
                f.add_done_callback(lambda f: f.exception())
    except Exception:
        pass


async def compile_ruleset(ruleset):
    """Returns list of compiled rules sorted by (priority, id). Raises on failure."""
    rules = [r for r in ruleset.get("rules", []) if r.get("enabled") is True]
    futs = [compile_text(r["text"]) for r in rules]
    results = await asyncio.gather(*futs)
    out = []
    for r, c in zip(rules, results):
        out.append({"id": r["id"], "priority": r["priority"], **c})
    out.sort(key=lambda x: (x["priority"], x["id"]))
    return out
