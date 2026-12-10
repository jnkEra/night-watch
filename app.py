"""Night Watch — real-time rule engine for Byte City Bank (RUET CSE Fest 2K27)."""
import asyncio
import json
import re
from datetime import datetime

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import compiler
from features import (MISSING, MONEY_IN, MONEY_OUT, cond_facts, eval_cond, fact_value,
                      known_fact)

app = FastAPI(title="Night Watch")

EVENT_TYPES = {"ANALYST_VERDICT", "BENEFICIARY_ADD", "BILL_PAY", "CARD_TXN", "DEVICE_CHANGE",
               "LOGIN", "MFS_CASHOUT", "PASSWORD_RESET", "REMITTANCE_IN", "RULES_UPDATE",
               "SALARY_CREDIT", "SESSION_END", "SESSION_START", "SIM_SWAP", "TRANSFER"}
SEGMENTS = {"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"}
AGE_BANDS = {"18-25", "26-35", "36-45", "46-59", "60+"}
RAILS = {"NPSB", "BEFTN", "RTGS", "INTERNAL"}
ENTRY = {"ONLINE", "POS"}
VERDICTS = {"FRAUD", "LEGIT"}
SEVERITY = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}
TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

ACK = {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}


class BadEvent(Exception):
    def __init__(self, status, code):
        self.status, self.code = status, code


def err(status, code):
    return status, {"error": code}


# ---------------------------------------------------------------- validation
def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def need(obj, field):
    if not isinstance(obj, dict) or field not in obj or obj[field] is None:
        raise BadEvent(400, "MISSING_FIELD")
    return obj[field]


def v_str(obj, f):
    v = need(obj, f)
    if not isinstance(v, str):
        raise BadEvent(400, "INVALID_FIELD")
    return v


def v_int(obj, f, minimum=None):
    v = need(obj, f)
    if not is_int(v) or (minimum is not None and v < minimum):
        raise BadEvent(400, "INVALID_FIELD")
    return v


def v_bool(obj, f):
    v = need(obj, f)
    if not isinstance(v, bool):
        raise BadEvent(400, "INVALID_FIELD")
    return v


def v_enum(obj, f, allowed):
    v = need(obj, f)
    if not isinstance(v, str) or v not in allowed:
        raise BadEvent(400, "INVALID_FIELD")
    return v


def v_obj(obj, f):
    v = need(obj, f)
    if not isinstance(v, dict):
        raise BadEvent(400, "INVALID_FIELD")
    return v


def parse_ts(s):
    if not isinstance(s, str) or not TS_RE.match(s):
        raise BadEvent(400, "INVALID_FIELD")
    try:
        return datetime.fromisoformat(s).timestamp()
    except Exception:
        raise BadEvent(400, "INVALID_FIELD")


def v_ts(obj, f):
    need(obj, f)
    return parse_ts(obj[f])


def v_customer(ev):
    c = v_obj(ev, "customer")
    v_str(c, "id")
    v_enum(c, "segment", SEGMENTS)
    v_enum(c, "age_band", AGE_BANDS)
    v_int(c, "account_age_days", 0)
    v_int(c, "last_active_days", 0)
    v_int(c, "avg_monthly_out", 0)
    v_str(c, "home_geo")


def v_ruleset(rs):
    if not isinstance(rs, dict):
        raise BadEvent(400, "INVALID_FIELD")
    need(rs, "rules")
    if not isinstance(rs["rules"], list):
        raise BadEvent(400, "INVALID_FIELD")


def validate(ev):
    """Structural validation. Returns ts seconds. Raises BadEvent."""
    v_str(ev, "session_id")
    v_int(ev, "seq", 1)
    typ = need(ev, "type")
    if not isinstance(typ, str):
        raise BadEvent(400, "INVALID_FIELD")
    t = v_ts(ev, "ts")
    if typ not in EVENT_TYPES:
        # envelope still needs received_at; unknown type is the one problem
        raise BadEvent(400, "UNKNOWN_TYPE")
    r = v_ts(ev, "received_at")
    if r < t:
        raise BadEvent(400, "INVALID_FIELD")

    if typ == "SESSION_START":
        cfg = v_obj(ev, "config")
        v_ts(cfg, "night_start")
        v_ts(cfg, "night_end")
        v_int(cfg, "hold_capacity_per_hour", 0)
        v_int(cfg, "gap_timeout_ms", 0)
        accs = need(cfg, "accounts")
        if not isinstance(accs, list):
            raise BadEvent(400, "INVALID_FIELD")
        for a in accs:
            if not isinstance(a, dict):
                raise BadEvent(400, "INVALID_FIELD")
            v_str(a, "account_id")
            v_str(a, "customer_id")
            v_int(a, "balance")
        need(cfg, "rules")
        v_ruleset(cfg["rules"])
    elif typ == "RULES_UPDATE":
        need(ev, "rules")
        v_ruleset(ev["rules"])
    elif typ == "SESSION_END":
        pass
    elif typ == "ANALYST_VERDICT":
        v_int(ev, "ref_seq", 1)
        v_enum(ev, "verdict", VERDICTS)
    else:
        v_customer(ev)
        if typ in MONEY_OUT or typ in MONEY_IN:
            v_str(ev, "account_id")
            v_int(ev, "amount", 1)
        if typ == "BENEFICIARY_ADD":
            b = v_obj(ev, "beneficiary")
            v_str(b, "account_id"); v_str(b, "bank"); v_str(b, "name")
        elif typ == "BILL_PAY":
            v_str(ev, "biller_category")
        elif typ == "CARD_TXN":
            v_str(ev, "card_id")
            m = v_obj(ev, "merchant")
            v_str(m, "id"); v_str(m, "category"); v_str(m, "country")
            v_enum(ev, "entry_mode", ENTRY)
        elif typ == "DEVICE_CHANGE":
            v_str(ev, "old_device_id"); v_str(ev, "new_device_id")
        elif typ == "LOGIN":
            v_str(ev, "device_id"); v_str(ev, "geo"); v_bool(ev, "success")
        elif typ == "MFS_CASHOUT":
            v_str(ev, "agent_id"); v_str(ev, "geo")
            if ev.get("memo") is not None and not isinstance(ev["memo"], str):
                raise BadEvent(400, "INVALID_FIELD")
        elif typ == "PASSWORD_RESET":
            v_str(ev, "device_id"); v_str(ev, "method")
        elif typ == "REMITTANCE_IN":
            v_str(ev, "source_country")
        elif typ == "SALARY_CREDIT":
            v_str(ev, "source")
        elif typ == "TRANSFER":
            v_enum(ev, "rail", RAILS)
            v_str(ev, "device_id"); v_str(ev, "geo")
            cp = v_obj(ev, "counterparty")
            v_str(cp, "account_id"); v_str(cp, "bank"); v_str(cp, "name")
            if "first_seen" not in cp:
                raise BadEvent(400, "MISSING_FIELD")
            fs = cp["first_seen"]
            if fs is not None:
                if not isinstance(fs, str) or not DATE_RE.match(fs):
                    raise BadEvent(400, "INVALID_FIELD")
                try:
                    datetime.strptime(fs, "%Y-%m-%d")
                except Exception:
                    raise BadEvent(400, "INVALID_FIELD")
            if ev.get("memo") is not None and not isinstance(ev["memo"], str):
                raise BadEvent(400, "INVALID_FIELD")
    return t


def canon(ev):
    e = {k: v for k, v in ev.items() if k != "received_at"}
    return json.dumps(e, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------- session
class Pending:
    __slots__ = ("ev", "t", "canon", "fut")

    def __init__(self, ev, t, c, fut):
        self.ev, self.t, self.canon, self.fut = ev, t, c, fut


class Session:
    def __init__(self, sid, cfg):
        self.sid = sid
        self.cfg = cfg
        self.gap = max(0, cfg.get("gap_timeout_ms", 1500)) / 1000.0
        self.capacity = cfg.get("hold_capacity_per_hour", 0)
        self.accounts = {a["account_id"]: a for a in cfg["accounts"]}
        self.balances = {a["account_id"]: a["balance"] for a in cfg["accounts"]}
        self.frozen = set()
        self.rules = []          # compiled
        self.ruleset = None      # raw ruleset in force
        self.default = {"decision": "APPROVE", "reason": "NONE"}
        self.history = []        # (event, t)
        self.events = {}         # seq -> event (processed)
        self.done = {}           # seq -> (canon, status, body)
        self.pending = {}        # seq -> Pending
        self.given_up = set()
        self.next_seq = 1
        self.holds = {}          # seq -> dict(account, amount, open, internal_to)
        self.hold_used = {}      # "YYYY-MM-DDTHH" -> count
        self.fraud_payees = set()
        self.lock = asyncio.Lock()
        self.timer = None
        self.timer_for = None


SESSIONS = {}
SESSION_CREATE_LOCK = asyncio.Lock()


def set_ruleset(sess, rs):
    d = rs.get("default") or {}
    sess.default = {"decision": d.get("decision", "APPROVE"), "reason": d.get("reason", "NONE")}
    sess.ruleset = rs


# ---------------------------------------------------------------- processing
async def process(sess, ev, t):
    """Process one in-order event. Returns (status, body)."""
    typ = ev["type"]
    if typ == "SESSION_START":
        rs = ev["config"]["rules"]
        set_ruleset(sess, rs)
        try:
            sess.rules = await compiler.compile_ruleset(rs)
        except Exception as e:
            print(f"[{sess.sid}] compile failed at seq {ev['seq']}: {e}", flush=True)
            sess.rules = []
            return err(422, "COMPILATION_FAILED")
        return 200, dict(ACK)
    if typ == "RULES_UPDATE":
        rs = ev["rules"]
        try:
            compiled = await compiler.compile_ruleset(rs)
        except Exception as e:
            print(f"[{sess.sid}] compile failed at seq {ev['seq']}: {e}", flush=True)
            return err(422, "COMPILATION_FAILED")
        set_ruleset(sess, rs)
        sess.rules = compiled
        return 200, dict(ACK)
    if typ == "ANALYST_VERDICT":
        apply_verdict(sess, ev)
        return 200, dict(ACK)
    if typ in MONEY_IN:
        acc = ev["account_id"]
        sess.balances[acc] += ev["amount"]
        return 200, {"decision": "APPROVE", "reason_codes": ["NONE"], "matched_rules": [],
                     "actions": [], "balance_after": sess.balances[acc], "facts": {},
                     "explanation": f"Incoming {typ} of {ev['amount']} Taka credited; no rules apply to money coming in."}
    if typ in MONEY_OUT:
        return 200, money_out(sess, ev, t)
    return 200, dict(ACK)


def money_out(sess, ev, t):
    acc, amt = ev["account_id"], ev["amount"]
    bal = sess.balances[acc]
    if acc in sess.frozen:
        return {"decision": "DECLINE", "reason_codes": ["ACCOUNT_FROZEN"], "matched_rules": [],
                "actions": [], "balance_after": bal, "facts": {},
                "explanation": f"DECLINE: account {acc} is frozen."}
    if bal < amt:
        return {"decision": "DECLINE", "reason_codes": ["INSUFFICIENT_FUNDS"], "matched_rules": [],
                "actions": [], "balance_after": bal, "facts": {},
                "explanation": f"DECLINE: available balance {bal} is lower than amount {amt}."}

    # step 4: rule engine
    cache = {}
    get = lambda name: fact_value(name, ev, t, sess, cache)
    names = []
    for r in sess.rules:
        cond_facts(r["when"], names)
    facts = {}
    for n in names:
        if known_fact(n):
            v = get(n)
            facts[n] = None if v is MISSING else v

    matched = []
    for r in sess.rules:
        if eval_cond(r["when"], get):
            matched.append(r)
            if r["stop"]:
                break
    if matched:
        decision = max((r["decision"] for r in matched), key=lambda d: SEVERITY[d])
        reasons = []
        for r in matched:
            if r["decision"] != decision:
                continue  # only reasons of rules whose decision won
            if r["reason"] != "NONE" and r["reason"] not in reasons:
                reasons.append(r["reason"])
        if not reasons:
            reasons = ["NONE"]
    else:
        decision = sess.default["decision"]
        reasons = [sess.default["reason"]]
    matched_ids = [r["id"] for r in matched]

    # step 5: hold capacity
    hour = ev["ts"][:13]
    if decision == "HOLD" and sess.hold_used.get(hour, 0) >= sess.capacity:
        decision = "APPROVE"
        reasons = ["HOLD_CAPACITY_EXCEEDED"]

    # step 6: freeze
    actions = []
    if decision == "DECLINE" and any(r["decision"] == "DECLINE" and r["freeze"] for r in matched):
        actions = [{"type": "FREEZE", "account_id": acc}]
        sess.frozen.add(acc)

    # step 7: apply
    internal_to = None
    if ev["type"] == "TRANSFER" and ev.get("rail") == "INTERNAL":
        internal_to = ev["counterparty"]["account_id"]
    if decision == "APPROVE":
        sess.balances[acc] -= amt
        if internal_to in sess.balances:
            sess.balances[internal_to] += amt
    elif decision == "HOLD":
        sess.balances[acc] -= amt
        sess.hold_used[hour] = sess.hold_used.get(hour, 0) + 1
        sess.holds[ev["seq"]] = {"account": acc, "amount": amt, "open": True, "internal_to": internal_to}

    fact_txt = ", ".join(f"{k}={json.dumps(v)}" for k, v in facts.items())
    if matched_ids:
        expl = f"{decision} by {', '.join(matched_ids)} ({', '.join(reasons)})"
    else:
        expl = f"{decision} by default ({', '.join(reasons)}); no rule matched"
    if reasons == ["HOLD_CAPACITY_EXCEEDED"]:
        expl += "; analyst hold capacity for this hour used up, so approved"
    if actions:
        expl += f"; account {acc} frozen"
    if fact_txt:
        expl += f"; facts: {fact_txt}"
    return {"decision": decision, "reason_codes": reasons, "matched_rules": matched_ids,
            "actions": actions, "balance_after": sess.balances[acc], "facts": facts,
            "explanation": expl + "."}


def apply_verdict(sess, ev):
    ref, verdict = ev["ref_seq"], ev["verdict"]
    target = sess.events.get(ref)
    if target is None:
        return
    h = sess.holds.get(ref)
    if h and h["open"]:
        h["open"] = False
        if verdict == "FRAUD":
            sess.balances[h["account"]] += h["amount"]
        else:
            if h["internal_to"] in sess.balances:
                sess.balances[h["internal_to"]] += h["amount"]
    if verdict == "FRAUD" and target.get("type") == "TRANSFER":
        sess.fraud_payees.add(target["counterparty"]["account_id"])


# ---------------------------------------------------------------- ordering
async def drain(sess):
    async with sess.lock:
        while sess.next_seq in sess.pending:
            p = sess.pending.pop(sess.next_seq)
            try:
                status, body = await process(sess, p.ev, p.t)
            except Exception as e:  # never crash a night
                print(f"[{sess.sid}] error at seq {p.ev['seq']}: {e!r}", flush=True)
                status, body = 200, dict(ACK)
            if status in (200, 422):
                sess.done[p.ev["seq"]] = (p.canon, status, body)
                sess.events[p.ev["seq"]] = p.ev
                if status == 200:
                    sess.history.append((p.ev, p.t))
            sess.next_seq += 1
            if not p.fut.done():
                p.fut.set_result((status, body))
        schedule_timer(sess)


def schedule_timer(sess):
    if sess.pending:
        if sess.timer is not None and sess.timer_for == sess.next_seq:
            return
        if sess.timer is not None:
            sess.timer.cancel()
        loop = asyncio.get_running_loop()
        fs = sess.next_seq
        sess.timer_for = fs
        sess.timer = loop.call_later(sess.gap, lambda: asyncio.ensure_future(give_up(sess, fs)))
    elif sess.timer is not None:
        sess.timer.cancel()
        sess.timer = None
        sess.timer_for = None


async def give_up(sess, for_seq):
    async with sess.lock:
        sess.timer = None
        if sess.next_seq != for_seq or not sess.pending or sess.next_seq in sess.pending:
            sess.timer_for = None
        else:
            lowest = min(sess.pending)
            for s in range(sess.next_seq, lowest):
                sess.given_up.add(s)
            sess.next_seq = lowest
            sess.timer_for = None
    await drain(sess)


async def handle(ev):
    t = validate(ev)
    sid, seq, typ = ev["session_id"], ev["seq"], ev["type"]
    c = canon(ev)

    sess = SESSIONS.get(sid)
    if sess is None:
        if typ != "SESSION_START":
            raise BadEvent(400, "UNKNOWN_SESSION")
        async with SESSION_CREATE_LOCK:
            sess = SESSIONS.get(sid)
            if sess is None:
                sess = Session(sid, ev["config"])
                SESSIONS[sid] = sess

    if typ in MONEY_OUT or typ in MONEY_IN:
        if ev["account_id"] not in sess.accounts:
            raise BadEvent(400, "UNKNOWN_ACCOUNT")
        if typ == "TRANSFER" and ev["rail"] == "INTERNAL" and ev["counterparty"]["account_id"] not in sess.accounts:
            raise BadEvent(400, "UNKNOWN_ACCOUNT")

    if seq in sess.done:
        dc, status, body = sess.done[seq]
        if dc != c:
            raise BadEvent(409, "PAYLOAD_MISMATCH")
        return status, body
    if seq in sess.pending:
        p = sess.pending[seq]
        if p.canon != c:
            raise BadEvent(409, "PAYLOAD_MISMATCH")
        return await asyncio.shield(p.fut)
    if seq in sess.given_up or seq < sess.next_seq:
        raise BadEvent(409, "STALE_SEQ")

    if typ == "RULES_UPDATE":
        compiler.prefetch(ev["rules"])
    elif typ == "SESSION_START":
        compiler.prefetch(ev["config"]["rules"])
    fut = asyncio.get_running_loop().create_future()
    sess.pending[seq] = Pending(ev, t, c, fut)
    asyncio.ensure_future(drain(sess))
    return await asyncio.shield(fut)


# ---------------------------------------------------------------- HTTP
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/selftest")
async def selftest():
    """Compiles one fresh rule with the LLM to prove the API key works."""
    import os, time
    text = ("If the customer has failed to log in 3 or more times in the 30 minutes before this event, "
            "and the amount is at least 20000 Taka, decline it as an account takeover, freeze the account, "
            "and don't check any further rules.")
    t0 = time.time()
    try:
        res = await compiler._compile_text(text + f" ", asyncio.get_running_loop().time() + 15)
        return {"ok": True, "seconds": round(time.time() - t0, 2), "compiled": res,
                "provider": os.environ.get("LLM_PROVIDER", "gemini"),
                "model": os.environ.get("LLM_MODEL") or "default"}
    except Exception as e:
        return {"ok": False, "seconds": round(time.time() - t0, 2), "error": repr(e)[:800],
                "provider": os.environ.get("LLM_PROVIDER", "gemini"),
                "key_set": bool(os.environ.get("LLM_API_KEY"))}


@app.get("/")
async def root():
    return {"service": "Night Watch", "status": "ok"}


@app.post("/decide")
async def decide(request: Request):
    raw = await request.body()
    try:
        ev = json.loads(raw)
    except Exception:
        return JSONResponse({"error": "MALFORMED_JSON"}, status_code=400)
    if not isinstance(ev, dict):
        return JSONResponse({"error": "MALFORMED_JSON"}, status_code=400)
    try:
        status, body = await asyncio.wait_for(handle(ev), timeout=7.6)
    except BadEvent as b:
        status, body = err(b.status, b.code)
    except asyncio.TimeoutError:
        status, body = 200, dict(ACK)
    except Exception as e:
        print("unexpected:", repr(e), flush=True)
        status, body = 200, dict(ACK)
    return JSONResponse(body, status_code=status)
