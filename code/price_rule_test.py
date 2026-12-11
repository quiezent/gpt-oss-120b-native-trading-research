"""close_only's price rule outside the session (Sat 5 Dec 2026): span, reach and cover_at as pure functions, and the switch
(TRADER_CO_PRICE=0 gives the groups of 6dde545f outside the session too). Nothing reaches IB Gateway. Run: python -B
price_rule_test.py"""
import os
import subprocess
import sys

import close_only as co

ok = []


def check(name, cond, detail=""):
    ok.append(bool(cond))
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  [{detail}]"))


I = co.INF
check("a buy LMT fills at or under its limit; a sell at or over", co.span("LMT", "BUY", 90) == (-I, 90) and
      co.span("lmt", "SELL", 110) == (110, I))
check("a LOC, a LMT with tif OPG, a stop-limit and a TRAIL LIMIT: every price (the review of 5 Dec)",
      co.span("LOC", "BUY", 90) == co.EVERY and co.span("LMT", "BUY", 90, tif="OPG") == co.EVERY
      and co.span("STP LMT", "BUY", 115, 110) == co.EVERY and co.span("TRAIL LIMIT", "SELL", trail_stop=98) == co.EVERY)
check("a buy STP fills at or over its stop; a sell at or under", co.span("STP", "BUY", stop=110) == (110, I) and
      co.span("STP", "SELL", stop=90) == (-I, 90))
check("a trail at IBKR's trail_stop; none given: every price",
      co.span("TRAIL", "SELL", trail_stop=98) == (-I, 98) and co.span("TRAIL", "SELL") == co.EVERY)
check("MOO, MOC, MKT: every price", all(co.span(t, "BUY", 90, 110) == co.EVERY for t in ("MOO", "MOC", "MKT")))
check("a missing or bad price: every price", co.span("LMT", "BUY", None) == co.EVERY and co.span("STP", "SELL", stop=0) == co.EVERY
      and co.span("LMT", "BUY", "x") == co.EVERY)
check("leg_span reads a broker row (aux for a stop, trail_stop for a trail)",
      co.leg_span({"order_type": "STP", "action": "BUY", "aux": 110}) == (110, I)
      and co.leg_span({"order_type": "TRAIL", "action": "SELL", "aux": 2.5, "trail_stop": 98}) == (-I, 98)
      and co.leg_span({"order_type": "MKT", "action": "SELL", "tif": "OPG"}) == co.EVERY
      and co.leg_span({"order_type": "LMT", "action": "SELL", "limit": 120, "tif": "OPG"}) == co.EVERY)

L = lambda sp, rem: {"span": co.Span(sp), "rem": rem, "groups": frozenset(), "pending": False}
stop110 = L((110, I), 50)
check("IBIT: a buy LMT 90 beside a full buy STP 110 counts 0", co.cover(([stop110]), co.span("LMT", "BUY", 90)) == (0.0, None))
check("a buy LMT 115 over a buy STP 110 counts the stop (both fill at 110-115)",
      co.cover([stop110], co.span("LMT", "BUY", 115))[0] == 50)
check("two stops on one side always count together", co.cover([stop110], co.span("STP", "BUY", stop=130))[0] == 50)
check("the price where they add up to the most: STP 110 (30), LMT 112 (40), LMT 90 (20); a buy LMT 115 counts 70",
      co.cover([L((110, I), 30), L((-I, 112), 40), L((-I, 90), 20)], co.span("LMT", "BUY", 115))[0] == 70)
check("a leg with no span counts at every price", co.cover([{"rem": 7, "groups": frozenset()}], co.span("LMT", "BUY", 1))[0] == 7)
check("fits and room take a Span: 50 short, the stop full, a buy LMT 90 fits whole",
      co.fits(25, -50, "BUY", [stop110], co.span("LMT", "BUY", 90))[0] is True
      and co.room(-50, [stop110], co.span("LMT", "BUY", 90)) == 50)

# The invariant (the review of 5 Dec): whatever the price rule lets go before the open also fits every type group, so the
# by-type shrink at the next check (co.shrink) never cuts it. Random books of LMT, STP, TRAIL (with and without IBKR's
# level), LOC, MOO, MKT, STP LMT and LMT OPG legs on one side.
import random
rng = random.Random(5122026)
KINDS = [("LMT", "DAY"), ("STP", "GTC"), ("TRAIL", "GTC"), ("LOC", "DAY"), ("MOO", "DAY"), ("MKT", "DAY"), ("STP LMT", "GTC"),
         ("LMT", "OPG")]


def leg(kind, act):
    t, tif = kind
    row = {"order_type": "MKT" if t == "MOO" else t, "tif": "OPG" if t == "MOO" else tif, "action": act,
           "limit": rng.choice([None, rng.uniform(80, 120)]) if t in ("LMT", "LOC", "STP LMT") else None,
           "aux": rng.uniform(80, 120) if t in ("STP", "STP LMT") else None,
           "trail_stop": rng.choice([None, rng.uniform(80, 120)]) if t == "TRAIL" else None}
    return {"rem": float(rng.randint(1, 60)), "groups": co.groups(row["order_type"], row["tif"]), "span": co.leg_span(row),
            "pending": rng.random() < 0.1}


bad = tried = 0
for _ in range(20000):
    act = rng.choice(["BUY", "SELL"])
    h = float(rng.randint(1, 120)) * (-1 if act == "BUY" else 1)
    legs = [leg(rng.choice(KINDS), act) for _ in range(rng.randint(0, 4))]
    if any(sum(l["rem"] for l in legs if g in l["groups"] or not l["groups"]) > abs(h) + co.EPS for g in ("stop", "limit")):
        continue                            # a book the checks would already have cut: not this rule's to keep
    k = rng.choice(KINDS)
    new = leg(k, act)
    ok_, _, _, _ = co.fits(new["rem"], h, act, legs, new["span"])
    if not ok_:
        continue
    tried += 1
    book = legs + [new]
    for g in ("stop", "limit"):
        if sum(l["rem"] for l in book if g in l["groups"] or not l["groups"]) > abs(h) + co.EPS:
            bad += 1
            break
check(f"what the price rule lets go before the open fits every type group ({tried} admitted of 20000 random books)",
      bad == 0 and tried > 1000, bad)

# The tool text's hours for the check (tools._SHRINK_WHEN, the Researcher's words of 5 Dec) are live.guard_window's, and
# hold only while a sleeve has outside_hours: this fails if the lineup in sleeves.json has none, so the text cannot go
# stale silently.
import json as _json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import live
import paper
import tools
import checks as checks_mod

if co.PRICE:
    check("the tool text gives the check's hours, 04:00 to 20:00 ET (17:00 on a half day)",
          "at intervals of a minute or more from 04:00 to 20:00 ET on trading days (to 17:00 on a half day), close_only orders at the "
          "broker that, by the in-session grouping, could fill" in tools.CLOSE_DESC_V2)
    here = Path(__file__).resolve().parent         # the lineup the loop runs: the main checkout's runs/sleeves.json (in a
    g = here / ".git"                              # worktree .git is a file naming .git/worktrees/<name>; no git command,
    main = Path(g.read_text(encoding="utf-8").split("gitdir:", 1)[1].strip()).resolve().parents[2] if g.is_file() else here
    f = main / "runs" / "sleeves.json"             # so it is safe in main while looks run); the committed copy is stale
    lineup = _json.loads(f.read_text(encoding="utf-8")) if f.exists() else paper.sleeves()
    check(f"{f}: a sleeve with outside_hours (else the check runs only in the session and the text is untrue: "
          "change tools._SHRINK_WHEN with the lineup)", any(live.outside_hours_of(m) for m in lineup.values()),
          sorted(lineup))
    E = live.ET
    at = lambda d, h, m: datetime(2026, 12, d, h, m, tzinfo=E)
    sl = {"x": {"outside_hours": True}}
    check("guard_window: 04:00 to 20:00 on a trading day, 17:00 on the half day of 24 Dec, none on a Saturday",
          [live.guard_window(at(7, 3, 59), sl), live.guard_window(at(7, 4, 0), sl), live.guard_window(at(7, 19, 59), sl),
           live.guard_window(at(7, 20, 0), sl), live.guard_window(at(24, 16, 59), sl), live.guard_window(at(24, 17, 0), sl),
           live.guard_window(at(5, 10, 0), sl)] == [False, True, True, False, True, False, False])

# one stamp for the guard and the tick (5 Dec: "at intervals of a minute or more"): a tick within a minute of the guard
# does nothing, a minute on it runs
check("is_auction: MOO, MOC, LOC, and a MKT with tif OPG; not a LMT with tif OPG or a DAY MKT",
      [co.is_auction(t, f) for t, f in (("MOO", "DAY"), ("moc", None), ("LOC", "DAY"), ("MKT", "OPG"), ("mkt", "opg"),
                                         ("LMT", "OPG"), ("MKT", "DAY"), ("STP", "GTC"))] == [True] * 5 + [False] * 3)
ran = []
_rec = paper.close_only_recent
paper.close_only_recent = lambda days=10: ran.append(1) or []
live._CO_GUARD.clear()
t0 = datetime(2026, 12, 7, 10, 0, 0, tzinfo=live.ET)
live.close_only_guard(t0)
live.close_only_tick(None, None, t0 + timedelta(seconds=30))
live.close_only_tick(None, None, t0 + timedelta(seconds=61))
check("the guard at 10:00:00, a tick at 10:00:30 does nothing, a tick at 10:01:01 runs", ran == [1, 1], ran)
paper.close_only_recent = _rec
live._CO_GUARD.clear()
# the stamp is when the check begins: after the guard's connection and after the tick's lock wait (the re-check of 5 Dec)
import contextlib
import time as _t


@contextlib.contextmanager
def _slow(*a, **k):
    _t.sleep(1.2)
    yield None


_saved = paper.close_only_recent, paper.sleeves, live.co_all, live.gateway
paper.close_only_recent, paper.sleeves = (lambda days=10: ["x"]), (lambda: {"x": {}})
live.co_all, live.gateway = (lambda *a, **k: None), _slow
live._CO_GUARD.clear()
live.close_only_guard(t0)
g = (live._CO_GUARD["last"] - t0).total_seconds()
live.close_only_tick(None, _slow(), t0 + timedelta(seconds=g + 61))
k = (live._CO_GUARD["last"] - (t0 + timedelta(seconds=g + 61))).total_seconds()
check(f"the guard stamps after its connection ({g:.1f} s) and the tick after its lock wait ({k:.1f} s)", g >= 1.1 and k >= 1.1,
      (g, k))
paper.close_only_recent = lambda days=10: _t.sleep(0.6) or ["x"]      # the tick's own ledger reads count too
live._CO_GUARD.clear()
t1 = t0 + timedelta(minutes=5)
live.close_only_tick(None, _slow(), t1)
k2 = (live._CO_GUARD["last"] - t1).total_seconds()
check(f"the tick's stamp counts its reads and its lock wait ({k2:.1f} s)", k2 >= 1.7, k2)
reads = []                                              # a stalled sleeves.json read in the first window test is counted,
paper.sleeves = lambda: reads.append(1) or _t.sleep(0.5 if len(reads) == 1 else 0) or {"x": {}}   # and the lineup is read
paper.close_only_recent = lambda days=10: ["x"]         # no more after the stamp
live._CO_GUARD.clear()
t2 = t0 + timedelta(minutes=10)
live.close_only_guard(t2)
g2 = (live._CO_GUARD["last"] - t2).total_seconds()
check(f"the guard's stamp counts a stalled lineup read and its connection ({g2:.1f} s); the lineup is read {len(reads)} times",
      g2 >= 1.6 and len(reads) == 2, (g2, len(reads)))
paper.sleeves = lambda: {"x": {}}
ran = []
live.co_all = lambda *a, **k: ran.append(1)
paper.close_only_recent = lambda days=10: ["x"]
live._CO_GUARD.clear()
live.close_only_guard(datetime(2026, 12, 7, 15, 59, 59, 500000, tzinfo=live.ET))   # no outside_hours here: to 16:00
check("a guard called at 15:59:59.5 that connects after 16:00 runs no check", ran == [], ran)
live._CO_GUARD.clear()
live.close_only_guard(datetime(2026, 12, 7, 15, 58, 0, tzinfo=live.ET))
check("...and one called at 15:58:00 runs its check", ran == [1], ran)
paper.close_only_recent, paper.sleeves, live.co_all, live.gateway = _saved
live._CO_GUARD.clear()
check("one constant for the auction words: the check's clause and (switch on) the tool text's hold sentence",
      checks_mod.CO_AUCTION == "; " + co.AUCTION_WORDS + " is not held" and co.AUCTION_WORDS == "a MOO, MOC, LOC or MKT with tif OPG"
      and (("it is held (" + co.AUCTION_WORDS + " is not)") in tools.CLOSE_DESC_V2 if co.PRICE
           else "it is held (a MOO, MOC or LOC is not)" in tools.CLOSE_DESC_V2))

# close_only_recent (the Researcher, 5 Dec): a sleeve whose close_only order was placed since its own book's start stays
# in the between-looks guard however old the order is; one placed before its start (a restart cancels it) does not
tmp = Path(tempfile.mkdtemp())
saved = paper.ORDERS, paper.SLEEVES
paper.ORDERS, paper.SLEEVES = tmp / "orders.jsonl", tmp / "sleeves.json"
now = datetime.now(timezone.utc)
iso = lambda days: (now - timedelta(days=days)).isoformat()
paper.SLEEVES.write_text(_json.dumps({"old": {"start": iso(25)}, "new": {"start": iso(3)}, "none": {}}), encoding="utf-8")
paper.ORDERS.write_text("\n".join(_json.dumps(r) for r in (
    {"time": iso(20), "sleeve": "old", "ref": "a", "close_only": True},      # since its start 25 days ago, 20 days old
    {"time": iso(20), "sleeve": "new", "ref": "b", "close_only": True},      # before its start 3 days ago
    {"time": iso(20), "sleeve": "none", "ref": "c", "close_only": True},     # no start: the 10 days alone
    {"time": iso(2), "sleeve": "none", "ref": "d", "close_only": False})) + "\n", encoding="utf-8")
check("close_only_recent: a close_only order placed since the book's start, 20 days ago, keeps the sleeve in the guard",
      paper.close_only_recent() == ["old"], paper.close_only_recent())
paper.ORDERS, paper.SLEEVES = saved

env = dict(os.environ)
for v, want in (("1", co.Span), ("0", frozenset)):
    env["TRADER_CO_PRICE"] = v
    code = ("import close_only as co; r = co.reach('LMT', 'DAY', False, 'BUY', 90); "
            "print(type(r).__name__, sorted(r) if isinstance(r, frozenset) else tuple(r), co.PRICE)")
    out = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    check(f"TRADER_CO_PRICE={v}: outside the session reach gives a {want.__name__}"
          + (" (the groups of 6dde545f: both)" if v == "0" else ""),
          out.startswith(want.__name__) and (("['limit', 'stop'] False" in out) if v == "0" else ("True" in out)), out)
check("in the session reach gives the groups under both switches", co.reach("LMT", "DAY", True, "BUY", 90) == frozenset({"limit"}))

print(f"{sum(ok)}/{len(ok)} ok")
sys.exit(0 if all(ok) else 1)
