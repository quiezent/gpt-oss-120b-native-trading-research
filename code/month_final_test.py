"""month_final.py: the sleeves' results at their last_day. Offline: temporary ledgers, a fake gateway for the closes; nothing
under runs/ is written.

    python month_final_test.py
"""
import contextlib
import io
import json
import random
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import tws  # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("month_final_test: no broker")


tws.Gateway = _no_broker
import live  # noqa: E402
import month_final as mf  # noqa: E402
import paper  # noqa: E402

ok = []


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {detail}" if detail != "" and not good else ""))


TMP = Path(tempfile.mkdtemp())
_base = paper.RUNS
for _n in [n for n in dir(paper) if isinstance(getattr(paper, n), Path)]:
    setattr(paper, _n, TMP / getattr(paper, _n).relative_to(_base))
_out = [n for n in dir(paper) if isinstance(getattr(paper, n), Path) and TMP not in getattr(paper, n).parents and getattr(paper, n) != TMP]
if _out:                                   # never go on with a ledger path outside the temporary folder (8 Dec)
    print(f"FAIL paths still outside the temporary folder: {_out}")
    sys.exit(1)
(TMP / "live").mkdir()
DAY, ISO = "20261224", "2026-12-24"
CLOCK = [None]
mf.now_et = lambda: CLOCK[0]
paper.now_iso = lambda: CLOCK[0].astimezone(timezone.utc).isoformat(timespec="seconds")
paper.et_today = lambda: f"{CLOCK[0]:%Y%m%d}"


def at(d, hm):
    CLOCK[0] = datetime.strptime(f"{d} {hm}", "%Y%m%d %H:%M").replace(tzinfo=mf.ET)


_id = [0]


def fill(sleeve, sym, q, px, t="20261201 10:00:00", com=1.0, eid=None):
    _id[0] += 1
    return {"exec_id": eid or f"0001.{_id[0]:06d}.01.01", "time": f"{t} US/Eastern", "symbol": sym, "side": "BOT" if q > 0 else "SLD",
            "shares": abs(q), "price": px, "ref": f"tt-{sleeve}-{_id[0]:010x}", "commission": com, "sleeve": sleeve}


def O(ref, sym, act, qty, typ="STP", status="PreSubmitted"):
    return {"ref": ref, "symbol": sym, "action": act, "quantity": qty, "order_type": typ, "tif": "GTC", "status": status, "client_id": 10}


class Bars:
    vals, reads, open, order_reads = {}, [], [], 0

    def all_open_orders(self):
        Bars.order_reads += 1
        if self.open is None:
            raise RuntimeError("no orders")
        return [dict(o) for o in self.open]

    def __init__(self, client, timeout=None):
        assert client == "trader-research"

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def bars(self, s, duration="", bar_size="", what="", rth=None):
        self.reads.append(s)
        if self.vals.get(s) is None:
            raise RuntimeError("no data")
        px = self.vals[s] if (bar_size, what, rth) == ("1 day", "TRADES", True) else 2.0
        if px == "no bar":                       # a name that did not trade that day
            return [{"date": "20261223", "close": 1.0}]
        return [{"date": "20261223", "close": 1.0}, {"date": DAY, "close": px}, {"date": "20261228", "close": 3.0}]


A = {"start_cash": 30000.0, "start": "2026-11-30T00:35:14+00:00", "model": "base", "last_day": ISO, "label": "A", "ml_tool": "ML5"}
GONE = {**A, "model": "hold", "model_held": "tinker://x", "dropped": {"at": "2026-12-09T16:54:07+00:00", "why": "x"}}
ALL_DONE = [(ISO, "refresh"), (ISO, "record"), (ISO, "sync")]


def reset(fills=(), sleeves=None, done=ALL_DONE, **closes):
    for f in list(TMP.glob("*.json*")) + [p for p in (TMP / "live").iterdir() if p.is_file()]:
        f.unlink()
    paper.SLEEVES.write_text(json.dumps(sleeves or {"a": A}))
    for f in fills:
        paper.append(paper.FILLS, f)
    (TMP / "live" / "done.json").write_text(json.dumps(done))
    Bars.vals, Bars.reads, Bars.open, Bars.order_reads = {"SPY": 700.0, **closes}, [], [], 0
    tws.Gateway = Bars
    at(DAY, "20:20")


def run(*argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            rc = mf.main(list(argv))
        except SystemExit as e:
            rc = e.code
    return rc, buf.getvalue()


def got():
    return json.loads(mf.final_path(DAY).read_text(encoding="utf-8"))


def ledgers():
    return {p.name: p.read_bytes() for p in TMP.glob("*.json*")}


# ================================================================ dates
check("the file is named by its month", mf.final_path(DAY).name == "final_december.json")
check("the window is the six sessions 17-24 Dec", mf.first_told(DAY) == "20261217", mf.first_told(DAY))
check("with a sleeve's own notice (end_notice): two sessions from the 23rd, one the last day alone, ten over a weekend and a half day",
      [mf.first_told(DAY, k) for k in (2, 1, 10)] == ["20261223", DAY, "20261211"] and mf.WINDOW == live.END_NOTICE_SESSIONS,
      [mf.first_told(DAY, k) for k in (2, 1, 10)])
d = datetime(2026, 12, 24).date()
check("19 sessions from 30 Nov, 18 from 1 Dec (cand4 was set up Mon 30 Nov 20:12 ET)",
      mf.sessions(mf.first_session(A["start"]), d) == 19 and mf.sessions(mf.first_session("2026-12-01T01:12:16+00:00"), d) == 18
      and mf.first_session("2026-12-01T01:12:16+00:00").isoformat() == "2026-12-01")
check("a bare Gateway time is UTC+8", mf.when("20261224 13:05:12 US/Eastern") == mf.when("20261225 02:05:12"))

# ================================================================ one sleeve, every field by hand
FILLS = [fill("a", "AAA", 10, 100), fill("a", "AAA", -4, 110, "20261216 10:00:00"),          # before the window
         fill("a", "AAA", -6, 120, "20261217 10:00:00"),                                     # ends at a gain: +120 - 1
         fill("a", "BBB", -10, 50), fill("a", "BBB", 15, 60, "20261218 10:00:00"),           # a flip: ends at a loss, -100 - 1; 5 long at 60
         fill("a", "BBB", -2, 61, "20261221 10:00:00"),                                      # a trim: +2 - 1, ends nothing; 3 left
         fill("a", "DDD", 2, 10), fill("a", "DDD", -2, 12, "20261222 10:00:00"),             # ends at a gain: +4 - 1
         fill("a", "CCC", 3, 30),                                                            # 3-for-2 into 4.5: 4 held, .5 paid at 21
         fill("a", "EEE", -7, 80), fill("a", "EEE", 1, 78, f"{DAY} 16:45:00"),               # short; covers after the 13:00 close count,
         fill("a", "EEE", 1, 78, f"{DAY} 20:00:00"),                                         # to the last second
         fill("gone", "AAA", 5, 100), fill("gone", "AAA", -5, 103, "20261209 12:13:00", eid="close-20261209-AAA-gone")]
DIV = [{"sleeve": "a", "symbol": "AAA", "ex_date": "20261204", "quantity": 10, "per_share": .5, "amount": 4.0},
       {"sleeve": "a", "symbol": "BBB", "ex_date": DAY, "quantity": 3, "per_share": .34, "amount": 1.0}]       # ex on the last day
CL = {"BBB": 62.0, "CCC": 20.0, "EEE": 75.0}


OPEN = [O("tt-a-01", "BBB", "SELL", 3), O("tt-a-02", "EEE", "BUY", 5, "LMT"),        # behind each a position it would close
        O("tt-a-03", "BBB", "BUY", 1, "LMT"), O("tt-a-04", "EEE", "SELL", 2), O("tt-a-05", "ZZZ", "SELL", 9, "TRAIL"),    # add, add, open
        O("tt-a-06", "AAA", "BUY", 1, "LMT", "Filled"), O("tt-a-09", "AAA", "BUY", 1, "LMT", "Cancelled"),
        O("tt-a-10", "BBB", "SELL", 1, "LMT"),                                              # with a-01, 4 to sell against 3 held
        O("tt-a-ml-11", "BBB", "SELL", 3), O("tt-other-07", "BBB", "SELL", 3), O("cut-x", "BBB", "SELL", 3)]
HELD = {"time": "2026-12-24T15:00:00+00:00", "sleeve": "a", "ref": "tt-a-08", "symbol": "CCC", "action": "SELL", "quantity": 4, "order_type": "STP",
        "aux": 18, "tif": "GTC", "fields": {}, "close_only": True, "held": {"after": {}, "left": 0, "had": 4}}


def rich():
    reset(FILLS, {"a": A, "gone": GONE}, **CL)
    Bars.open = OPEN
    paper.append(paper.ORDERS, HELD)
    paper.append(paper.ORDERS, {**HELD, "ref": "tt-a-12"})                                  # released, then one cancelled: not held
    paper.append(paper.ORDERS, {"time": HELD["time"], "sleeve": "a", "release": "tt-a-12", "quantity": 4})
    paper.append(paper.ORDERS, {**HELD, "ref": "tt-a-13"})
    paper.append(paper.ORDERS, {"time": HELD["time"], "sleeve": "a", "cancel": "tt-a-13", "held": True, "result": {"status": "Cancelled"}})
    paper.append(paper.SPLITS, {"symbol": "CCC", "ex_date": "20261210", "ratio": 1.5, "cash_price": 21.0})
    for r in DIV:
        paper.append(paper.DIVIDENDS, r)


rich()
before = ledgers()
rc, out = run()
check("without --go no result is written", rc == 0 and not mf.final_path(DAY).exists() and "left open 3" in out, out)
rc, out = run("--go")
g = got()["sleeves"]
com = 12.0
cash = 30000 - 1000 + 440 + 720 + 500 - 900 + 122 - 20 + 24 - 90 + 10.5 + 560 - 156 + 5 - com
final = cash + 3 * 62 + 4 * 20 - 5 * 75
real = (40 - 1) + (120 - 1) + (-100 - 1) + (2 - 1) + (4 - 1) + (4 - 2) + .5 + 5 - 5       # the five opening fills' commissions last
want = {"label": "A", "model": "base", "ml_tool": "ML5", "start": A["start"], "first_session": "2026-11-30", "sessions": 19,
        "start_cash": 30000.0, "final_value": round(final, 2), "return_pct": round(100 * (final / 30000 - 1), 4), "realized": real,
        "dividends": 5.0, "commissions": com, "fills": 12,
        "closed_itself": {"from": "20261217", "fills": 6, "realized": 119 - 101 + 1 + 3 + 2.0, "positions_gain": 2, "positions_not": 1},
        "left_open": {"count": 3, "long_value": 266.0, "short_value": -375.0, "gross_x": round(641 / final, 4), "unrealized": 3 * 2 + 4 * 0 + 5 * 5.0,
                      "positions": {"BBB": 3, "CCC": 4, "EEE": -5}}, "split_cash": .5,
        "orders_left": {"count": 7, "by_type": {"LMT": 3, "STP": 3, "TRAIL": 1}, "held_at_desk": 1,
                        "no_position": ["BUY 1 BBB LMT", "SELL 2 EEE STP", "SELL 9 ZZZ TRAIL"],
                        "beyond_position": ["BBB: SELL orders for 4 against 3 held"]}}
check("every field of one sleeve, by hand", rc == 0 and g["a"] == want,
      {k: (g["a"].get(k), want.get(k)) for k in set(want) | set(g["a"]) if g["a"].get(k) != want.get(k)})
check("the dropped sleeve: its model, 8 sessions, cash, the 9 Dec row apart", g["gone"]["model"] == "tinker://x" and g["gone"]["sessions"] == 8
      and g["gone"]["final_value"] == 30013.0 and g["gone"]["fills"] == 1 and g["gone"]["closed_itself"]["fills"] == 0
      and g["gone"]["left_open"]["count"] == 0 and g["gone"]["dropped"] == {"at": GONE["dropped"]["at"], "rows": 1, "realized": 14.0}, g["gone"])
check("no note when the sync ran", got()["note"] is None)
check("SPY's close, and a description for every field that needs one",
      got()["spy_close"] == 700.0 and set(mf.HOW) <= set(g["a"]) | {"dropped"} and got()["fields"] == mf.HOW)
check("no ledger is touched", ledgers() == before)
check("the dropped sleeve left no order; when they were read", g["gone"]["orders_left"] == {"count": 0, "by_type": {}, "held_at_desk": 0, "no_position": [], "beyond_position": []}
      and got()["orders_read_at"] == "2026-12-24 20:20:00 ET")
Bars.open = []

# ================================================================ nothing after the last day moves it
for r in (fill("a", "EEE", 5, 90, "20261228 09:30:01"), fill("a", "BBB", -3, 40, "20261224 21:30:00"), fill("a", "SPY", 9, 700, "20261229 10:00:00", None)):
    paper.append(paper.FILLS, r)                # an old stop fills on Monday; one overnight at 21:30 ET; one without a commission yet
paper.append(paper.DIVIDENDS, {"sleeve": "a", "symbol": "EEE", "ex_date": "20261228", "quantity": -5, "per_share": 1, "amount": -5.0})
paper.append(paper.SPLITS, {"symbol": "CCC", "ex_date": "20261229", "ratio": 2})
Bars.vals.update(BBB=31.0, CCC=10.0)            # re-based history
n = len(Bars.reads)
at("20261230", "10:00")
rc, out = run("--go")
check("a later run: the same results, no close and no order read again", rc == 0 and got()["sleeves"] == g and len(Bars.reads) == n
      and Bars.order_reads == 1 and got()["orders_read_at"] == "2026-12-24 20:20:00 ET", out)

# ================================================================ when it must wait or stop
rich()
for hm, done, word in (("16:40", ALL_DONE, "outside_hours can fill until 20:00"), ("20:20", [(ISO, "refresh"), (ISO, "sync")], "16:15 record"),
                       ("20:20", [(ISO, "record")], "no fill sync has run"), ("20:20", [(ISO, "record"), ("2026-12-28", "sync")], "no fill sync has run"), ("20:20", [("2026-12-23", "record"), ("2026-12-23", "sync")], "16:15 record")):
    at(DAY, hm)
    (TMP / "live" / "done.json").write_text(json.dumps(done))
    rc, out = run("--go")
    check(f"not yet: {hm}, {[j for _, j in done]}", rc == 1 and word in out and not mf.final_path(DAY).exists() and not Bars.reads, out)
(TMP / "live" / "done.json").write_text(json.dumps([(ISO, "record"), (ISO, "late")]))
check("the 23:50 late pass syncs too", run()[0] == 0)
at("20261228", "08:30")
(TMP / "live" / "done.json").write_text(json.dumps([("2026-12-28", "refresh")]))
rc, out = run("--go")
check("the next session's refresh books the dividends, not the fills: still refused", rc == 1 and "no fill sync has run" in out and "record" not in out.split("no fill")[0], out)
rc, out = run("--go", "--unsynced")
check("--unsynced goes on and says so in the file", rc == 0 and "may be missing" in got()["note"] and got()["sleeves"]["a"]["final_value"] == g["a"]["final_value"], out)
rich()
Bars.vals["EEE"] = None
rc, out = run("--go")
check("a held name without a close: nothing is written, the name said", rc == 1 and "no official close for EEE" in out and not mf.final_path(DAY).exists(), out)
reset(FILLS, {"a": A, "gone": GONE}, **CL)
tws.Gateway = _no_broker                        # client 11 taken, or the Gateway down
rc, out = run("--go")
check("no connection: said name by name, nothing written", rc == 1 and "no official close for EEE: RuntimeError" in out
      and not mf.closes_path(DAY).exists() and not mf.final_path(DAY).exists(), out)
rich()
Bars.vals["EEE"] = None
run("--go")
Bars.vals["EEE"] = 75.0
Bars.reads.clear()
rc, out = run("--go")
check("the next run reads only that name", rc == 0 and Bars.reads == ["EEE"] and got()["sleeves"] == g, Bars.reads)
rich()
paper.append(paper.FILLS, fill("a", "QQQ", 1, 600, f"{DAY} 12:31:00", None))
Bars.vals["QQQ"] = 600.0
rc, out = run("--go")
check("a fill of the month without a commission: nothing is written", rc == 1 and "without a commission" in out and not mf.final_path(DAY).exists(), out)
rich()
Bars.open = None
rc, out = run("--go")
check("the orders not read: the results are written, orders_left null and said", rc == 0 and got()["sleeves"]["a"]["orders_left"] is None
      and got()["orders_read_at"] is None and "open orders were not read" in out and got()["sleeves"]["a"]["final_value"] == g["a"]["final_value"], out)
Bars.open = OPEN
rc, out = run("--go")
check("and the next run reads them", got()["sleeves"] == g)
rich()
_book = paper.book
paper.book = lambda s: {**_book(s), "cash": _book(s)["cash"] + 1}
rc, out = run("--go")
paper.book = _book
check("the result and the desk's book must agree", rc == 1 and "differ by 1.00" in out and not mf.final_path(DAY).exists(), out)
paper.book = lambda s: {**_book(s), "positions": {k: v for k, v in _book(s)["positions"].items() if k != "BBB"}}
rc, out = run("--go")
paper.book = _book
check("position by position too", rc == 1 and "differ by inf" in out and not mf.final_path(DAY).exists(), out)
rich()
LOGGED = "\n".join((
    "2026-12-04 16:20:00 ET  dividends: OLD bars failed (x)", "2026-12-17 16:20:00 ET  dividends: EEE bars failed (x)",
    "2026-12-23 16:15:40 ET  dividends failed: GatewayError: no", "2026-12-23 16:16:00 ET  POSITION MISMATCH (account, sleeves): EARLIER",
    "2026-12-24 16:15:40 ET  SPLIT SUSPECTED, NOT BOOKED: QQ on 20261224", "2026-12-24 16:15:41 ET  splits: account positions failed (x); no split check",
    "2026-12-24 16:15:42 ET  POSITION MISMATCH (account, sleeves): FIRST", "2026-12-24 20:05:04 ET  POSITION MISMATCH (account, sleeves): LAST",
    "2026-12-24 16:15:43 ET  dividends: 0 booked")) + "\n"
(TMP / "live" / "live.log").write_text(LOGGED)
rc, out = run()
check("log lines to see first: failed dividends and splits in the window, the last mismatch", rc == 0 and out.count("look at this line") == 5
      and all(w in out for w in ("EEE bars failed", "dividends failed", "SPLIT SUSPECTED", "no split check", "LAST")) and "OLD" not in out
      and "FIRST" not in out and "EARLIER" not in out, out)
reset(FILLS, {"a": {**A, "end_notice": 1}}, **CL)                     # a failed split is logged once, on its day
(TMP / "live" / "live.log").write_text(LOGGED)
rc, out = run()
check("  and from the same six sessions when a sleeve is told its end on the last day alone", rc == 0 and out.count("look at this line") == 5
      and "EEE bars failed" in out and "OLD" not in out, out)
reset([fill("a", "FFF", 10, 30)], FFF="no bar")
rc, out = run("--go")
check("a held name with no bar for the day: refused, not valued at another day's close", rc == 1 and "no bar for 20261224" in out, out)
reset([fill("a", "FFF", 10, 30)], FFF=55.0)
at("20261230", "10:00")
paper.append(paper.SPLITS, {"symbol": "FFF", "ex_date": "20261229", "ratio": 2})
rc, out = run("--go")
check("a first read after a split since: refused, the split named", rc == 1 and "split since (2 on 20261229)" in out and not mf.final_path(DAY).exists(), out)
reset([fill("a", "FFF", 25, 100)], FFF=110.0)
run("--go")
v = got()["sleeves"]["a"]["final_value"]
at("20261230", "10:00")
paper.append(paper.SPLITS, {"symbol": "FFF", "ex_date": "20261229", "ratio": .1, "cash_price": 1100.0})
rc, out = run("--go")
check("a split since that paid a fraction: the saved closes give the same result", rc == 0 and got()["sleeves"]["a"]["final_value"] == v == 30249.0, out)
reset([fill("a", "FFF", 10, 30), fill("a", "FFF", -4, 16, f"{DAY} 10:00:00")], FFF=16.0)       # 20 new shares, 4 of them sold that day
paper.append(paper.SPLITS, {"symbol": "FFF", "ex_date": DAY, "ratio": 2})
check("a split on the last day comes before that day's fills", run("--go")[0] == 0 and got()["sleeves"]["a"]["left_open"]["positions"] == {"FFF": 16})
reset([fill("a", "FFF", 100, 400)], FFF=50.0)
rc, out = run("--go")
check("a value below zero: no multiple", rc == 0 and got()["sleeves"]["a"]["final_value"] == -5001.0 and got()["sleeves"]["a"]["left_open"]["gross_x"] is None, out)
reset([fill("a", "GGG", 5, 10), fill("a", "GGG", -5, 12, "20261218 11:00:00", eid="close-x")], GGG=1.0)
check("a row booked to close a book is not the sleeve's own close", run("--go")[0] == 0 and got()["sleeves"]["a"]["closed_itself"]["fills"] == 0)
mf.final_path(DAY).write_text(json.dumps({"last_day": "20261218"}))
rc, out = run("--go")
check("another day's results under the same name are not overwritten", rc == 1 and "holds the results of 20261218" in out and json.loads(mf.final_path(DAY).read_text())["last_day"] == "20261218", out)
reset([fill("a", "FFF", 10, 30)], FFF=16.0)
paper.append(paper.SPLITS, {"symbol": "FFF", "ex_date": "20261223", "ratio": 2})
rc, out = run("--go")
check("a split after the last fill: 20 shares at the close", rc == 0 and got()["sleeves"]["a"]["final_value"] == 30000 - 301 + 320
      and got()["sleeves"]["a"]["left_open"]["positions"] == {"FFF": 20}, out)
reset(FILLS, {"a": A, "jan": {**A, "last_day": "2027-01-29"}}, **CL)
check("two last days: --day is needed, and then only its sleeves", "name one with --day" in str(run()[0]) and run("--day", DAY, "--go")[0] == 0
      and sorted(got()["sleeves"]) == ["a"])

# ================================================================ random books against paper.book's own marks
rnd, bad = random.Random(4), []
for trial in range(40):
    syms = [f"Q{i}" for i in range(8)]
    fs = [fill("a", rnd.choice(syms), rnd.choice([-1, 1]) * rnd.randint(1, 50), round(rnd.uniform(5, 300), 2),
               f"202612{rnd.choice(['01', '08', '16', '17', '22', '24'])} {rnd.randint(10, 15)}:{rnd.randint(10, 59)}:{rnd.randint(10, 59)}",
               round(rnd.uniform(.3, 2), 4)) for _ in range(rnd.randint(1, 60))]
    px = {s: round(rnd.uniform(5, 300), 2) for s in syms}
    reset(fs, **px)
    rc, out = run("--go")
    b, r = paper.book("a", px), got()["sleeves"]["a"]
    if rc or abs(r["final_value"] - b["nav"]) > .0051 or abs(r["realized"] - b["realized"]) > .0051 or abs(r["left_open"]["unrealized"] - b["unrealized"]) > .0051:
        bad.append((trial, r, b["nav"], out))
check("40 random books: value, realized and unrealized as paper.book has them", not bad, bad[:1])

tws.Gateway = _no_broker
print(f"{sum(ok)} of {len(ok)} passed")
sys.exit(0 if all(ok) else 1)
