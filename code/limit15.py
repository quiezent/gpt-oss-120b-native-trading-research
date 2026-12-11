"""The 15-order state line (the Trading Model Researcher's final words of Mon 7 Dec 2026, option (a); built Tue 8 Dec).

IBKR refuses a 16th working order on one side of one symbol in the paper account, which all sleeves share: 111 orders were
refused that way when sent, and 148 more were left out of submits after check_orders' what-if showed the refusal (30 Nov to
7 Dec; NVDA, AMD, ORCL and TSLA buy sides full on 7 Dec). The line tells every sleeve of a look the limit and the sides near
it, from one read of every client's open orders (Gateway.all_open_orders) on the loop's client 10 at the look's start, with
that read's own time. Finished statuses are dropped as check_orders does (checks.py, its resting orders); an order still
CANCEL-PENDING at IBKR is counted, and a held close_only exit, never sent, is not at IBKR and so not counted. A failed read
says so; it never stands for "none".
"""
from datetime import datetime
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DONE = ("Cancelled", "ApiCancelled", "Filled", "Inactive")   # checks.DONE: what check_orders drops from all_open_orders
SHOW = 10                                                    # a side is named from 10 orders up
HEAD = ("IBKR allows the account, which all sleeves share, at most 15 orders at the broker on one side (buy or sell) of one "
        "symbol. It counts orders, not shares, and rejects any further order on that side, closing orders included, until one "
        "of the 15 ends. An order listed as held is counted only once the desk sends it; one listed as CANCEL-PENDING is still "
        "counted.")
SIDES = "Sides with 10 or more at {t} ET: {sides}; every other side had fewer than 10."
NONE = "No side had 10 or more at {t} ET."
UNREAD = "The account's orders could not be read for this look."


def fix_loaded():
    """Whether this process's tws drops the session when an untagged read goes unanswered (the TWS Gateway Owner's fix of
    8 Dec 2026: tws.gateway.UNTAGGED, which includes "all open"). Without it, a stray End from an earlier open-orders read
    can end all_open_orders early with 0 rows and no error (the Owner measured it 4 times of 4), and the line would say "No
    side had 10 or more" while sides are full. The Trading Model Researcher's condition (8 Dec): the line is shown only on
    a tws with the fix."""
    try:
        import tws.gateway as tg
        return "all open" in getattr(tg, "UNTAGGED", ())
    except Exception:                       # noqa: BLE001
        return False


def counts(rows):
    """{(symbol, action): orders} over every client's working orders: rows with a symbol, a quantity and a status that
    is not finished (DONE), as check_orders reads them."""
    out = {}
    for x in rows or []:
        if x.get("status") in DONE or not x.get("symbol") or not x.get("quantity") or x.get("action") not in ("BUY", "SELL"):
            continue
        k = (x["symbol"], x["action"])
        out[k] = out.get(k, 0) + 1
    return out


def sides(c):
    """The sides with SHOW or more orders, by count (most first), then symbol, then buy before sell."""
    return sorted(((s, a, n) for (s, a), n in c.items() if n >= SHOW), key=lambda x: (-x[2], x[0], x[1]))


def line(c, t):
    """The whole line: HEAD, then the sides with SHOW or more at t (ET), or that there are none, or, when c is None (the
    read failed), that the orders could not be read."""
    if c is None:
        return f"{HEAD} {UNREAD}"
    big = sides(c)
    at = t.astimezone(ET).strftime("%H:%M")
    if not big:
        return f"{HEAD} {NONE.format(t=at)}"
    return f"{HEAD} {SIDES.format(t=at, sides=', '.join(f'{s} {a.lower()} {n}' for s, a, n in big))}"


def read(gw, log=None, now=lambda: datetime.now(ET)):
    """(line, record) from one all_open_orders() read on gw. The record (kept in the look record's state) has the read's
    start and end times, the rows read, and the sides shown; or the error. A failure is logged and never raises."""
    t0 = now()
    try:
        f = getattr(gw, "all_open_orders", None)
        if not callable(f):
            raise AttributeError("this tws framework has no all_open_orders")
        rows = f()
        if not isinstance(rows, list):
            raise TypeError(f"all_open_orders returned {type(rows).__name__}")
        c = counts(rows)
    except Exception as e:                  # noqa: BLE001 - a failed read is said as such, never as "none"
        if log:
            log(f"15-order line: the account's orders could not be read ({type(e).__name__}: {str(e)[:160]})")
        return line(None, None), {"error": f"{type(e).__name__}: {e}"[:300], "started": t0.isoformat(timespec="seconds")}
    t = now()
    return line(c, t), {"started": t0.isoformat(timespec="seconds"), "read_at": t.isoformat(timespec="seconds"),
                        "rows": len(rows), "working": sum(c.values()),
                        "sides": {f"{s} {a.lower()}": n for s, a, n in sides(c)}}
