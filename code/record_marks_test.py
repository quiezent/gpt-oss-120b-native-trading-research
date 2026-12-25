"""The 16:15 record's daily.jsonl rows carry "marks": the price paper.book valued each held name at (None when IBKR gave
no mark, and nav is then None), so a day split reconciles to the cent (the Researcher, 20 Nov). On a half day the marks are
the official 13:00 closes, and a full day's rows are what they were, to the byte (Jan 2027 build). The real live.record and
paper.book on temporary ledger files and a fake gateway; offline, nothing under runs/ is written.

    python record_marks_test.py
"""
import contextlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import live  # noqa: E402
import paper  # noqa: E402

ok = []


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {detail}" if detail and not good else ""))


tmp = Path(tempfile.mkdtemp(prefix="record_marks_"))
for k, f in (("FILLS", "fills.jsonl"), ("ORDERS", "orders.jsonl"), ("SLEEVES", "sleeves.json"),
             ("DIVIDENDS", "dividends.jsonl"), ("SPLITS", "splits.jsonl")):
    setattr(paper, k, tmp / f)
live.LIVE = tmp / "live"
paper.SLEEVES.write_text(json.dumps({
    "a": {"start_cash": 30000.0, "start": "2026-11-23T12:00:00+00:00", "model": "m"},
    "b": {"start_cash": 30000.0, "start": "2026-11-23T12:00:00+00:00", "model": "m"},
    "c": {"start_cash": 30000.0, "start": "2026-11-23T12:00:00+00:00", "model": "m"}}), encoding="utf-8")
fill = lambda n, sl, sym, side, sh, px: {"exec_id": f"e{n}", "time": "20261123 10:00:00 US/Eastern", "symbol": sym,
                                         "side": side, "shares": sh, "price": px, "commission": 1.0, "sleeve": sl}
for r in (fill(1, "a", "AAA", "BOT", 10, 100.0), fill(2, "a", "BBB", "SLD", 5, 50.0), fill(3, "a", "CCC", "BOT", 3, 20.0),
          fill(4, "a", "CCC", "SLD", 3, 21.0), fill(5, "b", "AAA", "BOT", 2, 100.0), fill(6, "b", "ZZZ", "BOT", 4, 10.0)):
    paper.append(paper.FILLS, r)

QUOTES = {"AAA": {"last": 101.5}, "BBB": {"bid": 48.0, "ask": 48.5}, "SPY": {"last": 600.0},
          "ZZZ": {"error": "no market data"}}


BARS = {}                                       # symbol: IBKR's daily bars of regular hours, [(YYYYMMDD, close)]
ASKED = []


class GW:
    def quotes(self, syms):
        ASKED.append(("quotes", tuple(syms)))
        return [{"symbol": s, **QUOTES.get(s, {"error": "unknown"})} for s in syms]

    def account(self):
        ASKED.append("account")
        return {"NetLiquidation": 720000.0}

    def bars(self, sym, duration, bar_size, what, rth):
        ASKED.append(("bars", sym, bar_size, what, rth))
        if sym not in BARS:
            raise RuntimeError("HMDS query returned no data")
        return [{"date": d, "open": 1.0, "close": c} for d, c in BARS[sym]]


@contextlib.contextmanager
def fake_gateway():
    yield GW()


live.gateway = fake_gateway
paper.sync_fills = lambda gw: None
live.reconcile = lambda gw: None
live.book_dividends = lambda gw=None: None
live.macro_rebuild = lambda: None
live.widen_update = lambda: WIDEN.append(1)
WIDEN = []
LOG = []
live.log = lambda *a, **k: LOG.append(a[0])
real_dt = live.datetime


class DT(live.datetime):
    at = (2026, 11, 24, 16, 15, 18)             # Tue 24 Nov, a full day

    @classmethod
    def now(cls, tz=None):
        return real_dt(*cls.at, tzinfo=live.ET)


live.datetime = DT
live.record()

rows = {r["sleeve"]: r for r in paper.read(live.LIVE / "daily.jsonl")}
a, b, c = rows["a"], rows["b"], rows["c"]
check("a row a sleeve", set(rows) == {"a", "b", "c"}, sorted(rows))
check("marks: one per held name, a closed name absent, last else mid", a["marks"] == {"AAA": 101.5, "BBB": 48.25}, a["marks"])
check("marks: the names of positions, and only those", set(a["marks"]) == set(a["positions"]), (a["marks"], a["positions"]))
check("marks reconcile nav to the cent: cash + sum(quantity x mark)",
      abs(a["nav"] - (a["cash"] + sum(q * a["marks"][s] for s, q in a["positions"].items()))) < 0.005, a)
check("an unmarked name is null, and nav is null with it", b["marks"] == {"AAA": 101.5, "ZZZ": None} and b["nav"] is None, b)
check("a sleeve in cash: marks empty", c["marks"] == {} and c["positions"] == {} and c["nav"] == 30000.0, c)
check("SPY stays its own field, not a mark unless held", a["spy"] == 600.0 and "SPY" not in a["marks"], a)
check("the row as before otherwise: the fields written before 23 Nov all kept",
      {"date", "sleeve", "model", "nav", "cash", "start_cash", "realized", "unrealized", "commissions", "fills",
       "missing_commissions", "positions", "spy", "account_net_liquidation", "ml_tool"} <= set(a), sorted(a))
check("a mark survives the JSON line as a number", json.loads(json.dumps(a))["marks"]["BBB"] == 48.25)

# A full day: the rows and the calls of 23 Dec as main (f099a3db) made them, to the byte; no bar is asked for.
FULL = """\
{"date": "2026-12-23", "sleeve": "a", "model": "m", "nav": 30022.75, "cash": 29249.0, "start_cash": 30000.0, "realized": -1.0, "unrealized": 23.75, "commissions": 4.0, "fills": 4, "missing_commissions": 0, "positions": {"AAA": 10, "BBB": -5}, "marks": {"AAA": 101.5, "BBB": 48.25}, "spy": 600.0, "account_net_liquidation": 720000.0, "ml_tool": null}
{"date": "2026-12-23", "sleeve": "b", "model": "m", "nav": null, "cash": 29758.0, "start_cash": 30000.0, "realized": -2.0, "unrealized": 3.0, "commissions": 2.0, "fills": 2, "missing_commissions": 0, "positions": {"AAA": 2, "ZZZ": 4}, "marks": {"AAA": 101.5, "ZZZ": null}, "spy": 600.0, "account_net_liquidation": 720000.0, "ml_tool": null}
{"date": "2026-12-23", "sleeve": "c", "model": "m", "nav": 30000.0, "cash": 30000.0, "start_cash": 30000.0, "realized": 0.0, "unrealized": 0.0, "commissions": 0.0, "fills": 0, "missing_commissions": 0, "positions": {}, "marks": {}, "spy": 600.0, "account_net_liquidation": 720000.0, "ml_tool": null}
"""


def record_on(*at):
    """live.record at an ET time, on an empty daily.jsonl -> (its text, the gateway's calls, the log)."""
    DT.at = at
    (live.LIVE / "daily.jsonl").unlink()
    ASKED.clear(), LOG.clear()
    live.record()
    return (live.LIVE / "daily.jsonl").read_text(encoding="utf-8"), list(ASKED), list(LOG)


BARS = {"AAA": [("20261223", 99.0), ("20261224", 100.9)], "SPY": [("20261223", 597.0), ("20261224", 598.5)],
        "BBB": [("20261223", 47.0)], "ZZZ": [("20261224", 9.7)]}        # BBB's bar of the 24th is not in; ZZZ has no quote
text, asked, log = record_on(2026, 12, 23, 16, 15, 18)
check("a full day: the rows of before, byte for byte", text == FULL, text)
check("a full day: the same calls, no bar asked for", asked == ["account", ("quotes", ("AAA", "BBB", "SPY")),
      ("quotes", ("AAA", "SPY", "ZZZ")), ("quotes", ("SPY",))], asked)

text, asked, log = record_on(2026, 12, 24, 16, 15, 18)          # closed at 13:00: the quotes are after-hours prices
rows = {r["sleeve"]: r for r in map(json.loads, text.splitlines())}
a, b, c = rows["a"], rows["b"], rows["c"]
check("a half day: marked at the official close, SPY too", a["marks"]["AAA"] == b["marks"]["AAA"] == 100.9
      and [r["spy"] for r in rows.values()] == [598.5] * 3, (a["marks"], a["spy"]))
check("a half day: nav is cash + sum(quantity x close)", abs(a["nav"] - (a["cash"] + 10 * 100.9 - 5 * 48.25)) < 1e-9
      and abs(b["nav"] - (b["cash"] + 2 * 100.9 + 4 * 9.7)) < 1e-9 and b["marks"]["ZZZ"] == 9.7, (a["nav"], b["nav"]))
check("a half day: a name whose bar of the day is not in keeps its quote, and the log names it", a["marks"]["BBB"] == 48.25
      and [x for x in log if "official close" in x] == ["record: no official close of 2026-12-24 for BBB (KeyError): marked at the "
                                                       "16:15 quote"], log[:2])
check("a half day: each name's daily bar of regular hours is asked for once",
      [x for x in asked if x[0] == "bars"] == [("bars", s, "1 day", "TRADES", True) for s in ("AAA", "BBB", "SPY", "ZZZ")], asked)
check("a half day: the rows differ from the full day's only in the date, the marks and what follows from them",
      {k for r, w in zip(map(json.loads, text.splitlines()), map(json.loads, FULL.splitlines())) for k in r if r[k] != w[k]}
      == {"date", "marks", "spy", "nav", "unrealized"} and list(a) == list(json.loads(FULL.splitlines()[0])))
BARS = {}
text, asked, log = record_on(2026, 12, 24, 16, 15, 18)
check("a half day with no bar at all: the rows a full day's quotes give, and the log says so",
      text.replace("2026-12-24", "2026-12-23") == FULL and any("for AAA (RuntimeError), BBB (RuntimeError), SPY" in x for x in log), log[:2])

print(f"\nrecord_marks_test.py: {'ALL OK' if all(ok) else f'{ok.count(False)} FAILED'}")
sys.exit(0 if all(ok) else 1)
