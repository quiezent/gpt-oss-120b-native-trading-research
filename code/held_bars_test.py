"""live.held_bars (12 Dec 2026): the daily bars of a name bought outside the universe are read after the look that bought it, so
the next look's beta-weighted figure uses its beta and not 1.0. Offline: fakes, a temporary folder; nothing under data/ is written.

    python held_bars_test.py
"""
import math
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import tws  # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("held_bars_test: no broker")


tws.Gateway = _no_broker
import numpy as np  # noqa: E402

import bars  # noqa: E402
import live  # noqa: E402
import paper  # noqa: E402
import trader  # noqa: E402

bars.DATA = Path(tempfile.mkdtemp())
assert live.barsmod is bars and trader.barsmod is bars
ok, said = [], []
live.log = said.append


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {str(detail)[:400]}" if detail != "" and not good else ""))


DAYS, d = [], datetime(2026, 6, 1)
while d <= datetime(2026, 12, 10):
    if d.weekday() < 5:
        DAYS.append(d.strftime("%Y%m%d"))
    d += timedelta(days=1)
rng = np.random.default_rng(1)
spy = np.concatenate([[0.0], rng.normal(0, .01, len(DAYS) - 1)])


class Data:                                     # trader.Data as far as outside_features and held_bars read it
    dates, k, lr = DAYS, {"SPY": 0, "AAPL": 1}, np.vstack([spy, spy])
    outside_features = trader.Data.outside_features


class GW:
    def __init__(self):
        self.asked, self.timeouts, self.durations = [], [], []

    def bars(self, s, duration="", bar_size="", what="", rth=True, timeout=None):
        if self.asked[-1:] != [s]:
            self.asked.append(s)
        assert (bar_size, what, rth) == ("1 day", "ADJUSTED_LAST", True), (bar_size, what, rth)
        self.timeouts.append(timeout)
        self.durations.append(duration)
        if s == "NONE":
            raise RuntimeError("200: no security definition")
        px = 100 * np.exp(np.cumsum(-2.0 * spy))          # an inverse fund: beta -2
        rows = [{"date": x, "open": 1, "high": 1, "low": 1, "close": float(c), "volume": 1} for x, c in zip(DAYS, px)]
        return rows[{"1 M": -21, "3 Y": 0}[duration]:]             # a month asked is a month served


HELD = {"a": {"AAPL": 5}, "b": {}}
paper.sleeves = lambda: {"a": {}, "b": {}}
paper.book = lambda s: {"positions": {k: {"quantity": q} for k, q in HELD[s].items()}}
g, D = GW(), Data()
live.held_bars(g, D, 60)
check("universe names only: nothing is read or said", not g.asked and not said)
HELD["b"] = {"SDS": -100}                      # a short: December's books are mostly that
check("before: no file, so no beta", D.outside_features(len(DAYS), ["SDS"]) == {})
live.held_bars(g, D, 60)
b = D.outside_features(len(DAYS), ["SDS"])["SDS"]["beta"]
check("after the look that bought it: read once, whole, and its beta is there", g.asked == ["SDS"] and g.durations == ["3 Y"] and abs(b + 2) < 1e-6
      and "1 read (SDS)" in said[-1], (g.asked, g.durations, b, said))
live.held_bars(g, D, 60)
check("the file reaches the last session: not read again", g.asked == ["SDS"])
HELD["a"]["NONE"] = 3
for _ in range(4):
    g.asked.append("-")
    live.held_bars(g, D, 60)
check("a name IBKR has no bars for: named, and asked for twice a day, not at every look", g.asked.count("NONE") == 2 and "1 failed" in said[-1] and "NONE" in said[-1], (g.asked, said[-1]))
HELD["b"] = {"AA": 1, "BB": 1, "CC": 1}
t = [0.0]
real = live.time.time
live.time = type("T", (), {"time": staticmethod(lambda: t.__setitem__(0, t[0] + 2.0) or t[0]), "sleep": staticmethod(lambda s: None)})
g2 = GW()
live.held_bars(g2, D, 3, timeout=5)
check("before a look: no request starts past the budget, each with its own short timeout", 1 <= len(g2.asked) < 3 and set(g2.timeouts) == {5} and "left" in said[-1], (g2.asked, said[-1]))
import time as _time  # noqa: E402
live.time = _time
(bars.DATA / "BAD.json").write_text("{", encoding="utf-8")
HELD["b"] = {"BAD": 1}
live.held_bars(GW(), D, 60)
check("an unreadable file (a write cut off) is read whole, not left for someone to delete", "1 read (BAD)" in said[-1] and len(bars.load("BAD")["bars"]) == len(DAYS), said[-1])
paper.book = lambda s: 1 / 0
live.held_bars(GW(), D, 60)
check("any failure costs only itself", "not read" in said[-1] and "ZeroDivisionError" in said[-1], said[-1])
n = len(said)
live.held_bars(GW(), type("F", (), {"dates": ["20261210"]})(), 60)
check("data without a universe (a test's fake): nothing", len(said) == n)

# ---- a slow or lost read before a look's states (the Researcher, 12 Dec; the link drops of 27 Nov)
import threading  # noqa: E402
import types  # noqa: E402

from tws import gateway as tg  # noqa: E402

paper.book = lambda s: {"positions": {k: {"quantity": q} for k, q in HELD[s].items()}}


class Sess:                                     # what Gateway._request reads of a session
    def __init__(self):
        self.cond, self.next_req, self.reqs, self.connected, self.cancelled = threading.Condition(), 1, {}, True, set()


def request(key, what):
    g_, s_, closed = object.__new__(tg.Gateway), Sess(), []
    g_.timeout, g_._s, g_.close = 1.0, s_, lambda: closed.append(1)
    try:
        tg.Gateway._request(g_, s_, key, lambda k: None, what, timeout=0.05)
    except tg.GatewayError as e:
        return closed, str(e), s_.reqs
    return closed, "answered", s_.reqs


closed, said_, reqs = request(None, "historical data")
check("the framework: a history read that gets no answer raises and leaves the session up; its number is forgotten", not closed and "No reply" in said_ and not reqs, (closed, said_))
check("(an open-orders read does drop it, so this test can tell)", request("open", "open orders")[0] == [1])


class Raw:                                      # client 10: every read needs the session; connect() brings it back
    def __init__(self, on_bars=None):
        self.connected, self.connects, self.on_bars, self.calls = True, 0, on_bars, []

    def connect(self):
        self.connects += 1
        self.connected = True

    def _need(self, what):
        self.calls.append(what)
        if not self.connected:
            raise tg.GatewayError("Disconnected from IB Gateway", 504)

    def bars(self, s, timeout=None, **k):
        self._need(f"bars {s}")
        return self.on_bars(self, s)

    def quotes(self, syms):
        self._need("quotes")
        return [{"symbol": x, "last": 1.0} for x in syms]

    def orders(self):
        self._need("orders")
        return []


def slow(raw, s):
    raise tg.GatewayError("No reply from IB Gateway to the historical data request within 5s")


def drop(raw, s):
    raw.connected = False
    raise tg.GatewayError("Disconnected from IB Gateway", 504)


def lost_at_ibkr(raw, s):                       # 1100: the socket is up, IBKR's own link is down
    raise tg.GatewayError("Connectivity between IBKR and Trader Workstation has been lost.", 1100)


def look_after(raw):
    """What _look does next: its relink, then the reads its states are built from."""
    gw = live.Relinked(raw)
    live.HELD_TRIES.clear()
    live.held_bars(gw, D, budget=6, timeout=5, before=True)
    live.relink(gw, "look", force=True)
    return gw.quotes(["DD"])[0]["last"] == 1.0 and gw.orders() == []


HELD["b"] = {"DD": 1, "EE": 1, "FF": 1}
HELD["a"] = {}
raw = Raw(slow)
check("a read that times out: one try, no other name is asked, the look's quotes and orders come without a reconnect",
      look_after(raw) and [c for c in raw.calls if c.startswith("bars")] == ["bars DD"] and raw.connects == 0, (raw.calls, raw.connects))
raw = Raw(drop)
check("the link drops in the read: one reconnect by the look's own relink, then its quotes and orders", look_after(raw) and raw.connects == 1
      and [c for c in raw.calls if c.startswith("bars")] == ["bars DD"], (raw.calls, raw.connects))
raw = Raw(slow)
raw.connected = False
check("the link is down already: nothing is asked here, no extra handshake", look_after(raw) and raw.connects == 1 and not [c for c in raw.calls if c.startswith("bars")], raw.calls)
asks = lambda raw: [c for c in raw.calls if c.startswith("bars")]
raw = Raw(slow)
live.HELD_TRIES.clear()
for k in range(6):
    live.held_bars(live.Relinked(raw), D, budget=60)
check("after a look one name's slow read does not cost the others, and a slow read is half a try: four in a day, no more",
      asks(raw)[:3] == ["bars DD", "bars EE", "bars FF"] and len(asks(raw)) == 12, raw.calls)
for name, why in (("the link drops", drop), ("IBKR's own link is lost (1100)", lost_at_ibkr)):
    raw = Raw(why)
    live.HELD_TRIES.clear()
    for k in range(5):
        raw.connected = True
        live.held_bars(live.Relinked(raw), D, budget=60)
    once = asks(raw) == ["bars DD"] * 5 and not any(live.HELD_TRIES.values())
    raw.connected, raw.on_bars = True, lambda r, s: GW().bars(s, "3 Y", "1 day", "ADJUSTED_LAST")
    live.held_bars(live.Relinked(raw), D, budget=60)
    check(f"{name}: the pass ends at once, no try is used, and the names are read once it is back", once and "3 read (DD, EE, FF)" in said[-1], (asks(raw), said[-1]))
    for x in ("DD", "EE", "FF"):
        (bars.DATA / f"{x}.json").unlink()


class Fixed(datetime):                          # a look at 10:05: IBKR serves today's unfinished bar with the history
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 11, 10, 5, tzinfo=tz)


live.HELD_TRIES.clear()
real_dt, bars.datetime = bars.datetime, Fixed
raw = Raw(lambda r, s: GW().bars(s, "3 Y", "1 day", "ADJUSTED_LAST") + [{"date": "20261211", "open": 1, "high": 1, "low": 1, "close": 1.0, "volume": 1}])
live.held_bars(live.Relinked(raw), D, budget=60)
bars.datetime = real_dt
check("today's unfinished bar is not kept", bars.load("DD")["bars"][-1]["date"] == DAYS[-1] == "20261210", bars.load("DD")["bars"][-1])
HELD["b"] = {"OLDBAR": 1}


class Halted(GW):                               # served, but its last bar is old (halted)
    def bars(self, s, **k):
        return super().bars(s, **k)[:-9]


g3 = Halted()
live.HELD_TRIES.clear()
for _ in range(5):
    live.held_bars(g3, D, 60)
check("a halted name, served without the last session, is also asked for twice a day at most", live.HELD_TRIES == {(datetime.now(live.ET).date().isoformat(), "OLDBAR"): 2}, live.HELD_TRIES)
src = (ROOT / "live.py").read_text(encoding="utf-8")
look = src[src.index("\ndef _look("):src.index("\ndef record():")]
i, j = look.index("held_bars(gw, data, budget=6, timeout=5, before=True)"), look.index("held_bars(gw, data, budget=60)")
check("a look reads them before the states, then relinks, and again after its own fills' sync",
      look.count("held_bars(") == 2 and look.index("reconcile(gw)") < i < look.index('relink(gw, "look", force=True)') < look.index("def build(")
      and look.rindex("paper.sync_fills(gw)") < j and "if not dry_run:" in look[look.index("reconcile(gw)"):i])
print(f"{sum(ok)} of {len(ok)} passed")
sys.exit(0 if all(ok) else 1)
