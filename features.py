"""Facts and features from the keyword table (Rule Language §1.5, §1.6, §2)."""
from datetime import date
import unicodedata

MISSING = object()  # sentinel for "missing or null"

OUT4 = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
MONEY_OUT = OUT4
MONEY_IN = {"SALARY_CREDIT", "REMITTANCE_IN"}


def get_path(ev, path):
    cur = ev
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return MISSING
    if cur is None or isinstance(cur, (dict, list)):
        return MISSING if cur is None else cur
    return cur


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


# ---------------------------------------------------------------- features
# spec: types, key, agg, window (minutes or None), inc (current counts), filt, empty
def F(types, key, agg, win=None, inc=False, filt=None, empty=0):
    return dict(types=set(types), key=key, agg=agg, win=win, inc=inc, filt=filt, empty=empty)


fail = lambda e: e.get("success") is False
succ = lambda e: e.get("success") is True
big10k = lambda e: _is_int(e.get("amount")) and e["amount"] >= 10000
small100 = lambda e: _is_int(e.get("amount")) and e["amount"] <= 100
newpayee = lambda e: get_path(e, "counterparty.first_seen") is MISSING

FEATURES = {
    "f.agents_90m": F({"MFS_CASHOUT"}, "account_id", ("distinct", "agent_id"), 90, True),
    "f.bills_20m": F({"BILL_PAY"}, "account_id", ("count",), 20),
    "f.card_30m": F({"CARD_TXN"}, "card_id", ("count",), 30),
    "f.card_cnt_5m": F({"CARD_TXN"}, "card_id", ("count",), 5),
    "f.card_count_10m": F({"CARD_TXN"}, "card_id", ("count",), 10),
    "f.card_max_120m": F({"CARD_TXN"}, "card_id", ("max",), 120, True, empty=MISSING),
    "f.card_max_30m": F({"CARD_TXN"}, "card_id", ("max",), 30, False, empty=MISSING),
    "f.card_txn_15m": F({"CARD_TXN"}, "card_id", ("count",), 15),
    "f.cash_count_60m": F({"MFS_CASHOUT"}, "customer.id", ("count",), 60),
    "f.cash_max_45m": F({"MFS_CASHOUT"}, "account_id", ("max",), 45, empty=MISSING),
    "f.cashouts_10m": F({"MFS_CASHOUT"}, "account_id", ("count",), 10),
    "f.cp_senders_30m": F({"TRANSFER"}, "counterparty.account_id", ("distinct", "account_id"), 30, True),
    "f.cust_amt_60m": F({"TRANSFER", "LOGIN"}, "customer.id", ("sum",), 60),
    "f.dev_big_60m": F({"TRANSFER", "MFS_CASHOUT"}, "device_id", ("count",), 60, filt=big10k),
    "f.dev_fail_30m": F({"LOGIN"}, "device_id", ("count",), 30, filt=fail),
    "f.dev_people_60m": F({"LOGIN", "TRANSFER"}, "device_id", ("distinct", "customer.id"), 60),
    "f.devices_60m": F({"LOGIN"}, "customer.id", ("distinct", "device_id"), 60),
    "f.failed_25m": F({"LOGIN"}, "customer.id", ("count",), 25, filt=fail),
    "f.last_memo": F({"TRANSFER"}, "account_id", ("latest", "memo")),
    "f.last_out_memo": F({"TRANSFER", "MFS_CASHOUT"}, "account_id", ("latest", "memo")),
    "f.last_reset_method": F({"PASSWORD_RESET"}, "customer.id", ("latest", "method")),
    "f.mins_since_device_change": F({"DEVICE_CHANGE"}, "customer.id", ("since",)),
    "f.mins_since_fail": F({"LOGIN"}, "customer.id", ("since",), filt=fail),
    "f.mins_since_login": F({"LOGIN"}, "customer.id", ("since",), filt=succ),
    "f.mins_since_out": F(OUT4, "account_id", ("since",)),
    "f.mins_since_reset": F({"PASSWORD_RESET"}, "customer.id", ("since",)),
    "f.mins_since_sim_swap": F({"SIM_SWAP"}, "customer.id", ("since",)),
    "f.new_device": F({"DEVICE_CHANGE"}, "customer.id", ("latest", "new_device_id")),
    "f.out_cnt_60m": F(OUT4, "account_id", ("count",), 60),
    "f.out_new_sum_90m": F({"TRANSFER"}, "account_id", ("sum",), 90, filt=newpayee),
    "f.out_sum_30m_inc": F(OUT4, "account_id", ("sum",), 30, True),
    "f.payers_60m": F({"TRANSFER"}, "counterparty.account_id", ("distinct", "account_id"), 60),
    "f.senders_15m": F({"TRANSFER"}, "counterparty.account_id", ("distinct", "account_id"), 15, True),
    "f.senders_to_cp_60m": F({"TRANSFER"}, "counterparty.account_id", ("distinct", "account_id"), 60, True),
    "f.small_card_10m": F({"CARD_TXN"}, "card_id", ("count",), 10, filt=small100),
    "f.tr_max_60m": F({"TRANSFER"}, "account_id", ("max",), 60, empty=MISSING),
}
for n in (20, 30, 45, 60):
    FEATURES[f"f.failed_logins_{n}m"] = F({"LOGIN"}, "customer.id", ("count",), n, filt=fail)
for n in (10, 15, 20, 25, 30):
    FEATURES[f"f.out_count_{n}m"] = F(OUT4, "account_id", ("count",), n)
for n in (15, 30, 60, 90):
    FEATURES[f"f.out_sum_{n}m"] = F(OUT4, "account_id", ("sum",), n)

BUILTINS = {
    "account.balance", "txn.hour", "txn.geo_is_home", "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new", "counterparty.first_seen_days", "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
}


def _tkey(v):
    return (type(v).__name__, v)


def compute_feature(name, ev, t, history):
    """history: list of (event, t_seconds) processed earlier, in seq order."""
    spec = FEATURES[name]
    key = get_path(ev, spec["key"])
    if key is MISSING:
        return MISSING
    types, filt, agg, win = spec["types"], spec["filt"], spec["agg"], spec["win"]
    lo = t - win * 60 if win is not None else None

    def qualifies(e, te):
        if e.get("type") not in types:
            return False
        if get_path(e, spec["key"]) != key or type(get_path(e, spec["key"])) is not type(key):
            return False
        if lo is not None and not (lo <= te <= t):
            return False
        if filt is not None and not filt(e):
            return False
        return True

    items = [(e, te) for e, te in history if qualifies(e, te)]
    if spec["inc"] and qualifies(ev, t):
        items.append((ev, t))

    kind = agg[0]
    if kind == "count":
        return len(items)
    if kind == "sum":
        s = 0
        for e, _ in items:
            a = e.get("amount")
            if _is_int(a):
                s += a
        return s
    if kind == "max":
        vals = [e["amount"] for e, _ in items if _is_int(e.get("amount"))]
        return max(vals) if vals else spec["empty"]
    if kind == "distinct":
        vals = set()
        for e, _ in items:
            v = get_path(e, agg[1])
            if v is not MISSING:
                vals.add(_tkey(v))
        return len(vals)
    if kind == "latest":
        if not items:
            return MISSING
        e, _ = items[-1]
        return get_path(e, agg[1])
    if kind == "since":
        if not items:
            return MISSING
        _, te = items[-1]
        return int((t - te) // 60)
    raise ValueError(kind)


def compute_builtin(name, ev, t, sess):
    typ = ev.get("type")
    out = typ in MONEY_OUT
    if name == "account.balance":
        return sess.balances.get(ev.get("account_id"), MISSING) if out else MISSING
    if name == "txn.hour":
        return int(ev["ts"][11:13]) if out else MISSING
    if name == "txn.geo_is_home":
        if not out:
            return MISSING
        g, h = get_path(ev, "geo"), get_path(ev, "customer.home_geo")
        if g is MISSING or h is MISSING:
            return MISSING
        return g == h
    if name == "txn.amount_pct_of_monthly_avg":
        if not out:
            return MISSING
        a, m = ev.get("amount"), get_path(ev, "customer.avg_monthly_out")
        if not _is_int(a) or not _is_int(m):
            return MISSING
        return (a * 100) // max(1, m)
    if typ != "TRANSFER":
        return MISSING
    cp = ev.get("counterparty") or {}
    if name == "counterparty.is_new":
        return cp.get("first_seen") is None
    if name == "counterparty.first_seen_days":
        fs = cp.get("first_seen")
        if fs is None:
            return MISSING
        try:
            return (date.fromisoformat(ev["ts"][:10]) - date.fromisoformat(fs)).days
        except Exception:
            return MISSING
    if name == "counterparty.confirmed_fraud":
        return cp.get("account_id") in sess.fraud_payees
    if name == "counterparty.mins_since_beneficiary_add":
        cid, acc = get_path(ev, "customer.id"), cp.get("account_id")
        last = None
        for e, te in sess.history:
            if (e.get("type") == "BENEFICIARY_ADD" and get_path(e, "customer.id") == cid
                    and get_path(e, "beneficiary.account_id") == acc):
                last = te
        return MISSING if last is None else int((t - last) // 60)
    return MISSING


def known_fact(name):
    return name in FEATURES or name in BUILTINS


def fact_value(name, ev, t, sess, cache):
    if name in cache:
        return cache[name]
    if name.startswith("event."):
        v = get_path(ev, name[6:])
        if isinstance(v, (dict, list)):
            v = MISSING
    elif name in FEATURES:
        v = compute_feature(name, ev, t, sess.history)
    elif name in BUILTINS:
        v = compute_builtin(name, ev, t, sess)
    else:
        v = MISSING
    cache[name] = v
    return v


# ---------------------------------------------------------------- conditions
def _num(v):
    return _is_int(v)


def _same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _num(a) or isinstance(a, float):
        return (_num(b) or isinstance(b, float)) and a == b
    if isinstance(a, str):
        return isinstance(b, str) and a == b
    return False


def _norm(s):
    return unicodedata.normalize("NFC", s).lower()


def eval_cond(c, get):
    if "all" in c:
        return all(eval_cond(x, get) for x in c["all"])
    if "any" in c:
        return any(eval_cond(x, get) for x in c["any"])
    if "not" in c:
        return not eval_cond(c["not"], get)
    v = get(c["fact"])
    op, val = c["op"], c.get("value")
    if op == "is_missing":
        return v is MISSING
    if v is MISSING:
        return False
    if op == "eq":
        return _same(v, val)
    if op == "neq":
        if isinstance(v, bool) != isinstance(val, bool):
            return False
        if isinstance(v, str) != isinstance(val, str):
            return False
        if _num(v) != (_num(val) or isinstance(val, float)):
            return False
        return not _same(v, val)
    if op in ("gt", "gte", "lt", "lte"):
        if not _num(v) or not (_num(val) or isinstance(val, float)):
            return False
        return {"gt": v > val, "gte": v >= val, "lt": v < val, "lte": v <= val}[op]
    if op in ("in", "not_in"):
        if not isinstance(val, list):
            return False
        hit = any(_same(v, x) for x in val)
        return hit if op == "in" else not hit
    if op == "contains_any":
        if not isinstance(v, str) or not isinstance(val, list):
            return False
        nv = _norm(v)
        return any(isinstance(x, str) and _norm(x) in nv for x in val)
    return False


def cond_facts(c, acc):
    if "all" in c:
        for x in c["all"]:
            cond_facts(x, acc)
    elif "any" in c:
        for x in c["any"]:
            cond_facts(x, acc)
    elif "not" in c:
        cond_facts(c["not"], acc)
    elif "fact" in c and c["fact"] not in acc:
        acc.append(c["fact"])
    return acc
