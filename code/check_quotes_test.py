"""check_orders' prices of Thu 3 Dec 2026 (checks.QUOTE_WORDS): QuoteCache, the bounded read on the checks' own
connection, and the Trading Model Researcher's words for each case (a-g, 2 Dec); the placing echo's basis words and the
pre-market block's "no last trade in its quote". Fake gateways only; nothing reaches IB Gateway.
Run: python -B check_quotes_test.py"""
import json
import sys
import threading
import time
from datetime import datetime, timedelta, timezone

import checks
import premarket
import trader

ok = []


def check(name, cond, detail=""):
    ok.append(bool(cond))
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  [{detail}]"))


ET = checks.ET
NOW = datetime(2026, 12, 3, 10, 0, 0, tzinfo=ET)
U = lambda d: d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")   # a trade time as the framework gives it


def row(sym, **k):
    return {"symbol": sym, **k}


class QGW:
    """A quotes() gateway: scripted rows by symbol; calls recorded; optional raise or timeout; a real RLock."""
    def __init__(self, rows=None, raise_=None, delay=0.0):
        self.rows, self.raise_, self.delay, self.calls = dict(rows or {}), raise_, delay, []
        self._lock = threading.RLock()

    def quotes(self, symbols, primary="", timeout=12.0, mark=False):
        with self._lock:
            self.calls.append((list(symbols), timeout))
            if self.delay:
                time.sleep(self.delay)
            if self.raise_:
                raise self.raise_
            return [dict(self.rows.get(s) or {"symbol": s, "timed_out": True}) for s in symbols]


# ---- QuoteCache: kept rows, usable rows only, attach and detach, seed and snapshot
qc = checks.QuoteCache()
g10 = QGW({"NVDA": row("NVDA", last=158.11, last_time=U(NOW - timedelta(minutes=16)), bid=158.1, ask=158.14, close=152.55)})
qc.attach(g10)
g10.quotes(["NVDA", "ZZZ"])
check("attach: a client-10 read is kept with its read time; an empty (timed-out, priceless) row is not",
      qc.get("NVDA") is not None and qc.get("ZZZ") is None, qc.snapshot())
checks.QuoteCache.detach(g10)
check("detach: the gateway's own quotes() again", getattr(g10.quotes, "_qcache", None) is None)
qc.put(row("ERR", error="101: Max number of tickers"), NOW)
qc.put(row("ONE", bid=10.0), NOW)
check("an error row (101) and a one-sided row with no last or close are not kept", qc.get("ERR") is None and qc.get("ONE") is None)
snap = qc.snapshot()
qc2 = checks.QuoteCache(seed=json.loads(json.dumps(snap)))
check("snapshot is JSON-able and seeds another cache with the same row and read time",
      qc2.get("NVDA") is not None and qc2.get("NVDA")[1] == qc.get("NVDA")[1])

# ---- the review of 2 Dec: a futures or index contract's row is never kept under its bare symbol (ES is also a stock)
class FGW(QGW):
    def quotes(self, symbols, primary="", timeout=12.0, mark=False):
        self.calls.append((list(symbols), timeout))
        return [dict(row(s["symbol"], last=6812.25, last_time=U(NOW)) if isinstance(s, dict) else
                     (self.rows.get(s) or {"symbol": s, "timed_out": True})) for s in symbols]


qf = checks.QuoteCache()
gf = FGW({"ES": row("ES", last=72.10, last_time=U(NOW))})
qf.attach(gf)
gf.quotes(["ES"])
gf.quotes([{"symbol": "ES", "secType": "FUT", "exchange": "CME", "lastTradeDateOrContractMonth": "202612"}])
check("the ES futures row read after the Eversource row does not replace it", qf.get("ES")[0]["last"] == 72.10, qf.get("ES"))
qf2 = checks.QuoteCache()
qf2.attach(gf)
gf.quotes([{"symbol": "NQ", "secType": "FUT"}, {"symbol": "VIX", "secType": "IND"}])
check("futures and index rows are not kept at all", qf2.get("NQ") is None and qf2.get("VIX") is None)
qt = checks.QuoteCache()
qt.put(row("MU", bid=700.0, ask=701.0, timed_out=True), NOW)
qt.put(row("AMD", close=427.78, timed_out=True), NOW)
check("a timed-out row with no timed last is not kept (the read may have stopped before a tick)",
      qt.get("MU") is None and qt.get("AMD") is None)
qt.put(row("NVDA", last=158.11, last_time=U(NOW), bid=158.1, ask=158.14), NOW - timedelta(seconds=10))
qt.put(row("NVDA", last=158.2, last_time=U(NOW), timed_out=True), NOW)
check("a timed-out row never replaces a complete one", qt.get("NVDA")[0]["last"] == 158.11, qt.get("NVDA"))
check("pre-market: a timed-out row with a bid and an ask but no last stays unknown",
      premarket.status({"symbol": "X", "bid": 1.0, "ask": 2.0, "timed_out": True}, NOW.date()) == ("unknown",))

# ---- rows_for: fresh rows read nothing; misses read once on the reader, in parts of at most READ_CAP; never raises
rd = QGW({f"S{i}": row(f"S{i}", last=10.0 + i, last_time=U(NOW - timedelta(minutes=15))) for i in range(25)})
qc = checks.QuoteCache(reader=rd)
RNOW = datetime.now(ET)                    # rows read here are stamped with the real clock
qc.put(row("NVDA", last=158.11, last_time=U(NOW - timedelta(minutes=15))), RNOW - timedelta(seconds=30))
got = qc.rows_for(["NVDA"] + [f"S{i}" for i in range(25)], datetime.now(ET))
check("a fresh row needs no read; 25 misses are read in parts of at most 10 with a 5 s timeout",
      [len(c[0]) for c in rd.calls] == [10, 10, 5] and all(c[1] == checks.QREAD_TIMEOUT for c in rd.calls)
      and "NVDA" not in sum((c[0] for c in rd.calls), []) and len(got) == 26 and all(v[2] for v in got.values()),
      rd.calls)
rd2 = QGW(raise_=RuntimeError("Disconnected from IB Gateway"))
qc = checks.QuoteCache(reader=rd2)
qc.put(row("AMD", last=438.9, last_time=U(NOW - timedelta(minutes=20))), NOW - timedelta(minutes=8))
got = qc.rows_for(["AMD", "MU"], NOW)
check("a read that raises: no raise, reads off for the look, the older row kept (not fresh), the miss empty",
      qc.off and "Disconnected" in qc.off and got.get("AMD") and got["AMD"][2] is False and "MU" not in got, (qc.off, got))
got2 = qc.rows_for(["MU"], NOW)
check("...and no further read once off", len(rd2.calls) == 1 and got2 == {}, rd2.calls)
rd3 = QGW({})
qc = checks.QuoteCache(reader=rd3)
qc.rows_for(["XX", "YY"], NOW)
check("a read whose rows all timed out with no price turns reads off", qc.off == "a read timed out with no price", qc.off)
rd4 = QGW({"AA": row("AA", error="101: Max number of tickers has been reached"), "BB": row("BB", last=5.0, last_time=U(NOW))})
qc = checks.QuoteCache(reader=rd4)
got = qc.rows_for(["AA", "BB"], NOW)
check("a 101 row is no fresh quote (no retry), the others are used, reads stay on", "AA" not in got and "BB" in got
      and qc.off is None and len(rd4.calls) == 1, (got, qc.off))
rd5 = QGW({"CC": row("CC", last=1.0, last_time=U(NOW))})
held = threading.Event()
t = threading.Thread(target=lambda: (rd5._lock.acquire(), held.set(), time.sleep(1.0), rd5._lock.release()))
t.start()
held.wait()
checks.QLOCK_WAIT, w0 = 0.2, checks.QLOCK_WAIT
t0 = time.time()
got = checks.QuoteCache(reader=rd5).rows_for(["CC"], NOW)
dt = time.time() - t0
checks.QLOCK_WAIT = w0
t.join()
check("the connection's lock held elsewhere: the read gives up after QLOCK_WAIT, nothing read, reads not turned off",
      got == {} and dt < 0.8 and rd5.calls == [], (dt, rd5.calls))

# ---- the words, case by case (the Researcher's of 2 Dec), through checks.check with a fake what-if gateway
ACCT = {"NetLiquidation": 900000.0, "EquityWithLoanValue": 900000.0, "InitMarginReq": 400000.0, "ExcessLiquidity": 500000.0,
        "SMA": 600000.0, "GrossPositionValue": 1600000.0}


class WGW:
    timeout = 10.0

    def account(self):
        return dict(ACCT)

    def positions(self):
        return []

    def all_open_orders(self):
        return []

    def whatif_many(self, specs, timeout=10.0):
        return [{"symbol": s["symbol"], "init_before": 400000.0, "init_change": 100.0, "init_after": 400100.0,
                 "ewl_before": 900000.0, "ewl_change": -1.0, "ewl_after": 899999.0, "commission": 1.0, "warning": None,
                 "error_code": None, "error": None} for s in specs]


CTX = {"value": 30000.0, "positions": {}, "prices": {"NVDA": [152.55, "last close"], "GLD": [300.0, "position mark"]},
       "sleeves": 21, "looking": 21}


def line(place, qc, now=NOW, ctx=CTX):
    text, _, _ = checks.check(checks.Link(WGW()), {"place": place}, ctx, now=now, quotes=qc)
    return next(ln for ln in text.split("\n") if ln.startswith("1. "))


B30 = {"symbol": "NVDA", "action": "BUY", "quantity": 30, "type": "MKT", "tif": "DAY"}


def cached(r, read_at):
    q = checks.QuoteCache()
    q.put(r, read_at)
    return q


ln = line([B30], cached(row("NVDA", last=158.11, last_time=U(NOW.replace(hour=9, minute=38)), bid=158.1, ask=158.14),
                        NOW - timedelta(seconds=40)))
check("a. a last traded today from 09:30: 'at the last trade 158.11 (traded 09:38 ET)'",
      "value $4,743 at the last trade 158.11 (traded 09:38 ET) = " in ln, ln)
ln = line([B30], cached(row("NVDA", last=158.11, last_time=U(NOW.replace(hour=8, minute=46))), NOW - timedelta(seconds=40)))
check("b. traded today before 09:30: '(traded 08:46 ET, before the open)'", "at the last trade 158.11 (traded 08:46 ET, "
      "before the open) = " in ln, ln)
fri = datetime(2026, 11, 27, 16, 22, tzinfo=ET)
ln = line([B30], cached(row("NVDA", last=158.11, last_time=U(fri)), NOW - timedelta(seconds=40)))
check("c. traded on an earlier day: '(traded Fri 27 Nov 16:22 ET)'", "at the last trade 158.11 (traded Fri 27 Nov 16:22 ET) = "
      in ln, ln)
ln = line([B30], cached(row("NVDA", bid=158.05, ask=158.17), NOW - timedelta(seconds=40)))
check("d. a midpoint: 'at the midpoint of bid 158.05 and ask 158.17 (the quote has no last trade)'",
      "value $4,743 at the midpoint of bid 158.05 and ask 158.17 (the quote has no last trade) = " in ln, ln)
ln = line([B30], cached(row("NVDA", close=152.55, bid=150.0), NOW - timedelta(seconds=40)))
check("e. the close (one-sided quote): '(the quote has no last trade and not both a bid and an ask)'",
      "value $4,576 at the last close 152.55 (the quote has no last trade and not both a bid and an ask) = " in ln, ln)
ln = line([B30], cached(row("NVDA", last=158.11), NOW - timedelta(seconds=40)))
check("a last with no trade time: '(the quote gives no trade time)'", "at the last trade 158.11 (the quote gives no trade "
      "time) = " in ln, ln)
old = NOW.replace(hour=9, minute=3)
ln = line([B30], cached(row("NVDA", last=158.11, last_time=U(NOW.replace(hour=8, minute=46))), old))
check("f. an older row: '(traded 08:46 ET, before the open; quote read 09:03 ET)'", "(traded 08:46 ET, before the open; "
      "quote read 09:03 ET) = " in ln, ln)
ln = line([B30], cached(row("NVDA", bid=158.05, ask=158.17), old))
check("f. an older midpoint: '(the quote, read 09:03 ET, has no last trade)'", "(the quote, read 09:03 ET, has no last trade) = "
      in ln, ln)
ln = line([B30], cached(row("NVDA", close=152.55), old))
check("f. an older close: '(the quote, read 09:03 ET, has no last trade and not both a bid and an ask)'",
      "(the quote, read 09:03 ET, has no last trade and not both a bid and an ask) = " in ln, ln)
ln = line([B30], checks.QuoteCache())
check("g. no row at all: 'at the last close 152.55 (no quote could be read)'",
      "value $4,576 at the last close 152.55 (no quote could be read) = " in ln, ln)
ln = line([dict(B30, symbol="GLD", quantity=10, action="SELL")], checks.QuoteCache())
check("g. the position mark: 'at the position mark 300.00 (no quote could be read)'",
      "at the position mark 300.00 (no quote could be read) = " in ln, ln)
ln = line([dict(B30, symbol="QQQ")], checks.QuoteCache())
check("no row and no look price: 'value not known' as before", "value not known (no price for QQQ in this look)" in ln, ln)
ln = line([dict(B30, type="LMT", limit=150.0), dict(B30, type="STP", stop=160.0)], checks.QuoteCache())
check("an order with a limit keeps 'at its limit' (and no quote is needed)", "value $4,500 at its limit = " in ln, ln)
tr = {"symbol": "NVDA", "action": "SELL", "quantity": 30, "type": "TRAIL", "trail_percent": 2.0, "tif": "DAY"}
ln = line([tr], cached(row("NVDA", last=158.11, last_time=U(NOW.replace(hour=9, minute=38))), NOW - timedelta(seconds=40)))
check("a TRAIL's trail is worked from the quote's price", "the trail is $3.16 (158.11 x 2 / 100)" in ln, ln)
ln = line([B30], None)
check("no cache passed (an older caller): the look's price with no reason, as before",
      "value $4,576 at the last close 152.55 = " in ln, ln)

# ---- the switch off: today's prices, the "delayed last" label from the look-start marks
checks.QUOTE_WORDS = False
try:
    ctx_off = checks.context({"value": 30000.0, "positions": []}, {"NVDA": {"close": 152.55}}, {"NVDA": 158.11}, 21, 21)
    ln = line([B30], cached(row("NVDA", last=158.0, last_time=U(NOW)), NOW), ctx=ctx_off)
    check("QUOTE_WORDS off: 'at the delayed last 158.11' from the look's marks, no quote words",
          "value $4,743 at the delayed last 158.11 = " in ln, ln)
finally:
    checks.QUOTE_WORDS = True
ctx_on = checks.context({"value": 30000.0, "positions": []}, {"NVDA": {"close": 152.55}}, {"NVDA": 158.11}, 21, 21)
check("QUOTE_WORDS on: the context's prices are the last close (the look-start marks are cache rows instead)",
      ctx_on["prices"]["NVDA"] == [152.55, "last close"], ctx_on["prices"])

# ---- the placing echo names its basis; the pre-market block's new status
o = {"symbol": "NVDA", "action": "BUY", "quantity": 30, "type": "MOO"}
check("echo: a last stays 'at the last price'", trader.order_echo(o, 158.11, 30000.0, basis="last").startswith(
      "BUY 30 NVDA MOO: about $4,743 at the last price, "))
check("echo: a midpoint 'at the midpoint of the bid and ask'; a close 'at the last close'",
      "at the midpoint of the bid and ask, " in trader.order_echo(o, 158.11, 30000.0, basis="mid")
      and "at the last close, " in trader.order_echo(o, 152.55, 30000.0, basis="close"))
check("quote_basis follows paper.mark's order", [trader.quote_basis(q) for q in (
      {"last": 1.0, "bid": 1, "ask": 2}, {"bid": 1.0, "ask": 2.0, "close": 3.0}, {"bid": 1.0, "close": 3.0}, None)]
      == ["last", "mid", "close", "last"])
today = NOW.date()
check("pre-market: read, no last, a bid and an ask: 'no_last' (no longer 'no pre-market quote')",
      premarket.status({"symbol": "WSM", "bid": 41.97, "ask": 52.82}, today) == ("no_last",)
      and premarket.NO_LAST.format(sym="WSM") == "WSM no last trade in its quote")
t846 = U(NOW.replace(hour=8, minute=46))
check("pre-market: a timed-out row with a last is read as any other; an empty or errored one stays unknown",
      premarket.status({"symbol": "X", "last": 10.0, "last_time": t846, "timed_out": True}, today)[0] == "trade"
      and premarket.status({"symbol": "X", "timed_out": True}, today) == ("unknown",)
      and premarket.status({"symbol": "X", "error": "x"}, today) == ("unknown",))
txt, rec = premarket.block([{"symbol": "WSM", "quantity": 10, "ref": 47.0}, {"symbol": "X", "quantity": 1, "ref": 9.0}], 0.0, 479.0,
                           {"WSM": {"symbol": "WSM", "bid": 41.97, "ask": 52.82},
                            "X": {"symbol": "X", "last": 10.0, "last_time": t846}}, today)
check("pre-market block: the no-last name is named so and counted at its table price (NONE_ONE stays true)",
      "WSM no last trade in its quote" in txt and premarket.NONE_ONE in txt and rec["names"]["WSM"]["status"] == "no_last", txt)

# ---- the live loop passes the cache to every checker and reads on client 20
src = open(checks.__file__.replace("checks.py", "live.py"), encoding="utf-8").read()
check("live.py: the cache is attached to client 10, its reader is trader-checkquote, every checker gets quotes=qcache",
      "qcache.attach(gw)" in src and 'Gateway("trader-checkquote", timeout=10)' in src and "quotes=qcache" in src
      and 'check_ctxs[name]["quote_rows"] = qcache.snapshot()' in src)

print(f"{sum(ok)}/{len(ok)} ok")
sys.exit(0 if all(ok) else 1)
