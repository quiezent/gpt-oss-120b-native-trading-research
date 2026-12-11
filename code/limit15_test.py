"""The 15-order state line (limit15.py; the Trading Model Researcher's final words of Mon 7 Dec 2026, built Tue 8 Dec): its
words, the count from one all_open_orders() read (finished statuses dropped as check_orders does, CANCEL-PENDING counted),
the sides shown, a failed read, and where render_account puts it (text B only). The whole-look check, one read shared by
every sleeve of a look, is in max_calls_test.py (section 4). Offline: fakes only, tws.Gateway blocked.

    python limit15_test.py
"""
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import tws  # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("limit15_test: no broker")


tws.Gateway = _no_broker
import checks  # noqa: E402
import limit15  # noqa: E402
import trader  # noqa: E402

ok = []


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {detail}" if detail and not good else ""))


ET = limit15.ET
T = datetime(2026, 12, 8, 9, 0, 41, tzinfo=ET)

# ================================================================ the words, exactly as ruled
check("the first three sentences are the Researcher's",
      limit15.HEAD == ("IBKR allows the account, which all sleeves share, at most 15 orders at the broker on one side (buy or "
                       "sell) of one symbol. It counts orders, not shares, and rejects any further order on that side, closing "
                       "orders included, until one of the 15 ends. An order listed as held is counted only once the desk sends "
                       "it; one listed as CANCEL-PENDING is still counted."))
check("the three endings are the Researcher's",
      limit15.SIDES == "Sides with 10 or more at {t} ET: {sides}; every other side had fewer than 10."
      and limit15.NONE == "No side had 10 or more at {t} ET."
      and limit15.UNREAD == "The account's orders could not be read for this look.")
check("finished statuses are check_orders' own (checks.DONE)", tuple(limit15.DONE) == tuple(checks.DONE))


# ================================================================ the count
def R(sym, act, n, status="Submitted", qty=5, client=10):
    return [{"symbol": sym, "action": act, "quantity": qty, "status": status, "client_id": client}] * n


rows = (R("NVDA", "BUY", 14) + R("NVDA", "BUY", 1, "PendingCancel", client=1)      # 15: CANCEL-PENDING counted
        + R("NVDA", "BUY", 4, "Filled") + R("NVDA", "BUY", 2, "Cancelled") + R("NVDA", "BUY", 1, "Inactive")
        + R("NVDA", "BUY", 1, "ApiCancelled")                                       # finished: dropped
        + R("AMD", "BUY", 15, "PreSubmitted") + R("AMD", "SELL", 10)                 # buy before sell at a tie of symbol
        + R("ORCL", "BUY", 10, "PreSubmitted", client=0) + R("TSLA", "SELL", 9)      # another client counts; 9 not shown
        + R("BE", "SELL", 12) + R("BE", "BUY", 12, "PendingSubmit")                  # one symbol, both sides at 12
        + R("MU", "SELL", 12, qty=0) + [{"symbol": "", "action": "BUY", "quantity": 5, "status": "Submitted"}] * 12
        + [{"symbol": "X", "action": "SSHORT", "quantity": 5, "status": "Submitted"}] * 12)   # no quantity, symbol or side
c = limit15.counts(rows)
check("count: orders, not shares, per symbol and side; CANCEL-PENDING and other clients in; finished, no quantity, no symbol "
      "and no buy/sell side out",
      c == {("NVDA", "BUY"): 15, ("AMD", "BUY"): 15, ("AMD", "SELL"): 10, ("ORCL", "BUY"): 10, ("TSLA", "SELL"): 9,
            ("BE", "SELL"): 12, ("BE", "BUY"): 12}, c)
check("sides: 10 or more, most first, then symbol, then buy before sell (BE buy and sell both at 12)",
      limit15.sides(c) == [("AMD", "BUY", 15), ("NVDA", "BUY", 15), ("BE", "BUY", 12), ("BE", "SELL", 12), ("AMD", "SELL", 10),
                           ("ORCL", "BUY", 10)], limit15.sides(c))
line = limit15.line(c, T)
check("the line with sides: the read's time HH:MM ET, lower-case sides, then 'every other side had fewer than 10.'",
      line == limit15.HEAD + " Sides with 10 or more at 09:00 ET: AMD buy 15, NVDA buy 15, BE buy 12, BE sell 12, AMD sell 10, "
                             "ORCL buy 10; every other side had fewer than 10.", line)
check("no side at 10: 'No side had 10 or more at HH:MM ET.'",
      limit15.line({("TSLA", "SELL"): 9}, T) == limit15.HEAD + " No side had 10 or more at 09:00 ET."
      and limit15.line({}, T) == limit15.HEAD + " No side had 10 or more at 09:00 ET.")
check("a failed read: 'The account's orders could not be read for this look.', never 'none'",
      limit15.line(None, None) == limit15.HEAD + " The account's orders could not be read for this look.")
check("the time is shown in ET whatever zone it comes in",
      "at 09:00 ET" in limit15.line({}, datetime(2026, 12, 8, 14, 0, 59, tzinfo=limit15.ZoneInfo("UTC"))))


# ================================================================ the read
class GW:
    def __init__(self, rows=None, err=None, ret=None):
        self.rows, self.err, self.ret, self.calls = rows, err, ret, 0

    def all_open_orders(self):
        self.calls += 1
        if self.err:
            raise self.err
        return self.ret if self.ret is not None else list(self.rows)


ticks = iter([datetime(2026, 12, 8, 9, 0, 58, tzinfo=ET), datetime(2026, 12, 8, 9, 1, 3, tzinfo=ET)])
gw = GW(rows)
text, rec = limit15.read(gw, now=lambda: next(ticks))
check("read: one call; the line carries the time the answer came (09:01), the record both times, rows, working, sides",
      gw.calls == 1 and "at 09:01 ET:" in text and rec == {"started": "2026-12-08T09:00:58-05:00",
                                                           "read_at": "2026-12-08T09:01:03-05:00", "rows": len(rows),
                                                           "working": 83, "sides": {"AMD buy": 15, "NVDA buy": 15,
                                                                                    "BE buy": 12, "BE sell": 12,
                                                                                    "AMD sell": 10, "ORCL buy": 10}}, rec)
logged = []
text, rec = limit15.read(GW(err=TimeoutError("all open orders: no answer in 30s")), log=logged.append, now=lambda: T)
check("read: a failed read gives the 'could not be read' ending, a record with the error, and one log line",
      text == limit15.line(None, None) and rec["error"].startswith("TimeoutError") and "read_at" not in rec
      and len(logged) == 1 and logged[0].startswith("15-order line: the account's orders could not be read"), (text, rec))


class Old:
    pass


text, rec = limit15.read(Old(), now=lambda: T)
check("read: a tws without all_open_orders: 'could not be read', not 'none'", text == limit15.line(None, None)
      and "AttributeError" in rec["error"], rec)
text, rec = limit15.read(GW(ret={"x": 1}), now=lambda: T)
check("read: an answer that is not a list: 'could not be read'", text == limit15.line(None, None) and "TypeError" in rec["error"])
text, rec = limit15.read(GW(rows=[]), now=lambda: T)
check("read: an account with no working orders (a read that succeeded): 'No side had 10 or more'",
      text == limit15.HEAD + " No side had 10 or more at 09:00 ET." and rec["rows"] == 0 and rec["sides"] == {}, rec)

# ================================================================ in the state: straight after the open orders, text B only
ST = {"value": 30000.0, "cash": 30000.0, "gross": 0.0, "net": 0.0, "beta_net": 0.0, "positions": [], "events": []}
ORD = [{"ref": "tt-cand2-0001", "symbol": "NVDA", "action": "BUY", "quantity": 5, "type": "LMT", "limit": 150.0, "stop": None,
        "trail_percent": None, "tif": "GTC", "cancel_pending": True, "close_only": True}]
L15 = limit15.line({("NVDA", "BUY"): 15}, T)


def render(orders, **k):
    return trader.render_account(dict(ST, orders=orders), {}, "HEADER", None, None, **k)


# 8b25a752's own render_account on these inputs (range_line "RANGE"), produced by that commit's trader.py (git archive)
HEAD8B = ("HEADER\nSleeve value at last close: $30,000 (cash $30,000). Gross exposure 0.00x, net +0.00x, beta-weighted "
          "+0.00x.\nPositions: none.\n")
MAIN = {"orders": HEAD8B + "Open orders (ref sym action qty type limit stop trail% tif status):\n  tt-cand2-0001 NVDA BUY 5 LMT 150 - - GTC "
                           "CANCEL-PENDING close_only\n  (CANCEL-PENDING: you already asked to cancel it and the broker has not "
                           "confirmed yet. It can still fill until it leaves this list. Cancelling it again does nothing.)\n  (A "
                           "close_only order can also be CANCEL-PENDING because the close_only check cancelled it.)\nRANGE\n"
                           "Since your last decision: nothing happened.",
        "none": HEAD8B + "Open orders: none.\nRANGE\nSince your last decision: nothing happened."}
for orders, what, key in ((ORD, "with open orders", "orders"), ([], "with no open orders", "none")):
    got = render(orders, limit15=L15, range_line="RANGE")
    lines = got.split("\n")
    i = lines.index(L15)
    check(f"render_account {what}: the line straight after the open-orders block, before the range line and the events",
          lines[i + 1] == "RANGE" and lines[i - 1].startswith("  (A close_only order can also be CANCEL-PENDING" if orders
                                                              else "Open orders: none.")
          and lines[-1].startswith("Since your last decision"), got)
    check(f"render_account {what}, no line given: 8b25a752's text exactly; with the line: that text plus the line only",
          render(orders, range_line="RANGE") == MAIN[key] and got.replace(L15 + "\n", "") == MAIN[key],
          render(orders, range_line="RANGE"))


class World:
    MAX_GROSS = None
    SHOCK_CAP = None
    RANGE_LINE = False
    ACCOUNT = None
    OWN_LIMIT = None
    PREMARKET = None
    LIMIT15 = L15

    def __init__(self, text):
        self.TEXT = text

    def state(self, d, feats):
        return dict(ST, orders=[])


class Data:
    def iso(self, d):
        return "2026-12-08"


a_text, _ = trader.account_text(World("A"), Data(), 0, {})
b_text, _ = trader.account_text(World("B"), Data(), 0, {})
check("account_text: text B shows the world's line; text A (the frozen control) does not",
      L15 in b_text and limit15.HEAD not in a_text and b_text.replace(L15 + "\n", "") == a_text, (a_text, b_text))
check("the line is about 120 tokens or fewer of state (by characters, about 4 a token)",
      len(limit15.line({("AMD", "BUY"): 15, ("NVDA", "BUY"): 15, ("ORCL", "BUY"): 12, ("TSLA", "BUY"): 11}, T)) / 4 <= 130,
      len(L15))

# ================================================================ the condition: only on a tws with the drop-on-timeout fix
import tws.gateway as tg  # noqa: E402

had = getattr(tg, "UNTAGGED", None)
try:
    tg.UNTAGGED = {"open", "all open", "completed", "unbound", "positions"}
    with_fix = limit15.fix_loaded()
    tg.UNTAGGED = {"open", "completed"}
    without_all_open = limit15.fix_loaded()
    del tg.UNTAGGED
    without = limit15.fix_loaded()
finally:
    if had is not None:
        tg.UNTAGGED = had
check("fix_loaded: True only when this process's tws.gateway.UNTAGGED includes 'all open'",
      with_fix is True and without_all_open is False and without is False, (with_fix, without_all_open, without))

print(f"\n{sum(ok)}/{len(ok)} passed")
sys.exit(0 if all(ok) else 1)
