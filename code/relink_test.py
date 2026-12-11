"""live.relink (Tue 8 Dec 2026): the look's shared client-10 Gateway is reconnected, once, when its session is down. From the
TWS Gateway Owner's fix of 8 Dec, a read that ends without its end message closes the session before it raises, and every
later call raises 504 until gw.connect(). The whole-look drop is in max_calls_test.py (section 4b). Offline: fakes only.

    python relink_test.py
"""
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import tws  # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("relink_test: no broker")


tws.Gateway = _no_broker
import live  # noqa: E402

ok = []
LOGGED = []
live.log = LOGGED.append


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {detail}" if detail and not good else ""))


class GW:
    def __init__(self, connected=True, fail=None, slow=0.0):
        self.connected, self.fail, self.slow, self.connects = connected, fail, slow, 0

    def connect(self):
        self.connects += 1
        time.sleep(self.slow)
        if self.fail:
            raise self.fail
        self.connected = True


gw = GW(True)
check("connected: nothing is done, nothing logged", live.relink(gw, "look") is True and gw.connects == 0 and LOGGED == [])
gw = GW(False)
check("down: one connect, logged with who asked", live.relink(gw, "cand2") is True and gw.connects == 1 and gw.connected
      and LOGGED == ["cand2: client 10's session was down; reconnected"], LOGGED)
LOGGED.clear()
gw = GW(False, fail=tws.GatewayError("Couldn't connect to IB Gateway at 127.0.0.1:4002. Is it running and logged in to "
                                     "paper? It restarts daily at 05:00 ET.", 502))
check("a reconnect that fails: False, logged, never raised", live.relink(gw, "cand2") is False and gw.connects == 1
      and len(LOGGED) == 1 and LOGGED[0].startswith("cand2: client 10's session was down and did not reconnect (GatewayError"),
      LOGGED)


class Bare:
    pass


LOGGED.clear()
check("a Gateway that does not say (no connected attribute, e.g. a test fake): taken as connected",
      live.relink(Bare(), "look") is True and LOGGED == [])

# 12 lanes find the session down at once: one reconnects, the others find it up (the Owner's live test: one connect)
LOGGED.clear()
gw = GW(False, slow=0.05)
res, start = [], threading.Barrier(12)


def lane(i):
    start.wait()
    res.append(live.relink(gw, f"lane{i}"))


ts = [threading.Thread(target=lane, args=(i,)) for i in range(12)]
for t in ts:
    t.start()
for t in ts:
    t.join()
check("12 lanes at once: one connect, one log line, every lane told True", gw.connects == 1 and res == [True] * 12
      and len(LOGGED) == 1, (gw.connects, LOGGED))


# ================================================================ Relinked: every call relinks first (the review of 8 Dec)
import functools  # noqa: E402,F401
import json  # noqa: E402
import tempfile  # noqa: E402
from datetime import datetime  # noqa: E402

import checks  # noqa: E402
import paper  # noqa: E402


class Raw:
    """A client-10 Gateway: while down, every call raises the framework's 504."""
    def __init__(self):
        self.connected, self.connects, self.calls, self.timeout, self.closed = True, 0, [], 30, False
        self._lock = threading.RLock()

    def _up(self, what):
        self.calls.append(what)
        if not self.connected:
            raise tws.GatewayError("Not connected to IB Gateway (it restarts daily at 05:00 ET); call connect() to reconnect",
                                   504)

    def connect(self):
        self.connects += 1
        self.connected = True

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def orders(self):
        self._up("orders")
        return []

    def quotes(self, syms):
        self._up("quotes")
        return [{"symbol": s, "last": 1.0} for s in syms]


LOGGED.clear()
raw = Raw()
gw = live.Relinked(raw)
raw.connected = False
check("Relinked: a call on a closed session reconnects first, then runs, logged with the call's name",
      gw.orders() == [] and raw.connects == 1 and raw.calls == ["orders"]
      and LOGGED == ["orders(): client 10's session was down; reconnected"], (raw.calls, LOGGED))
LOGGED.clear()
check("Relinked: an open session: no reconnect, no log", gw.orders() == [] and raw.connects == 1 and LOGGED == [])
check("Relinked: plain attributes and the lock are the Gateway's own; connect and close pass through unwrapped",
      gw.timeout == 30 and gw._lock is raw._lock and gw.connected is True and gw.connect == raw.connect
      and gw.close == raw.close)
gw.timeout = 5
check("Relinked: attribute writes go to the Gateway (checks.Link bounds a read this way)", raw.timeout == 5 and "timeout" not in
      vars(gw))
with live.Relinked(Raw()) as g2:
    inner = g2._gw
check("Relinked: a context manager that closes the Gateway, as gateway() is used", isinstance(g2, live.Relinked) and inner.closed)
qc = checks.QuoteCache()
raw2 = Raw()
g3 = live.Relinked(raw2)
qc.attach(g3)
attached = getattr(g3.quotes, "_qcache", None) is qc
raw2.connected = False
got = g3.quotes(["AAA"])
cached = qc.get("AAA") is not None
qc.detach(g3)
check("Relinked: QuoteCache attaches and detaches through it, and a cached quotes read still reconnects first",
      attached and got == [{"symbol": "AAA", "last": 1.0}] and cached and raw2.connects == 1 and "quotes" not in vars(raw2),
      (attached, got, cached, raw2.connects, vars(raw2).keys()))


class Down(Raw):
    def connect(self):
        self.connects += 1
        raise tws.GatewayError("Couldn't connect to IB Gateway at 127.0.0.1:4002.", 502)


LOGGED.clear()
raw4 = Down()
raw4.connected = False
g4 = live.Relinked(raw4)
errs = []
for _ in range(3):
    try:
        g4.orders()
    except tws.GatewayError as e:
        errs.append(str(e)[:3])
check("Relinked: a failed reconnect is not tried again for RELINK_BACKOFF s; the calls meanwhile raise the 504 at once",
      raw4.connects == 1 and errs == ["504"] * 3 and sum("did not reconnect" in m for m in LOGGED) == 1, (raw4.connects, errs, LOGGED))
live._RELINK_FAILED[raw4] -= live.RELINK_BACKOFF + 1
try:
    g4.orders()
except tws.GatewayError:
    pass
check("Relinked: after RELINK_BACKOFF s it tries again", raw4.connects == 2, raw4.connects)
check("relink: the look's own points (force) try even inside the back-off, so one failed try never idles a Gateway",
      live.relink(g4, "cand2", force=True) is False and raw4.connects == 3, raw4.connects)
live._RELINK_FAILED[raw4] = __import__("time").monotonic()       # inside the back-off again
raw4.connect = lambda: (setattr(raw4, "connected", True), setattr(raw4, "connects", raw4.connects + 1))[0]
check("relink: a forced reconnect that works clears the back-off (the next drop reconnects at once from a wrapped call)",
      live.relink(g4, "cand2", force=True) is True and raw4 not in live._RELINK_FAILED, raw4 in live._RELINK_FAILED)
raw4.connected = False
check("...and after it a wrapped call on a dropped session reconnects again", g4.orders() == [] and raw4.connected, raw4.connects)


class AnyAttr:
    """A client-10 object that answers any attribute (as a test fake's __getattr__ does): never mistaken for a wrapper."""
    def __init__(self):
        self.connected, self.connects = False, 0

    def connect(self):
        self.connects += 1
        self.connected = True

    def __getattr__(self, name):
        return lambda *a, **k: []


aa = AnyAttr()
check("relink: an object answering any attribute is reconnected, not unwrapped (isinstance, not getattr '_gw')",
      live.relink(aa, "look", force=True) is True and aa.connects == 1 and aa.connected, aa.connects)
import gc  # noqa: E402

raw5 = Down()
raw5.connected = False
live.relink(live.Relinked(raw5), "x")
had, n_with, ref5 = raw5 in live._RELINK_FAILED, len(live._RELINK_FAILED), __import__("weakref").ref(raw5)
del raw5
gc.collect()
check("relink: the back-off is kept per Gateway object and goes with it (never inherited by a new one at its address)",
      had and ref5() is None and len(live._RELINK_FAILED) < n_with
      and all(k is not None for k in live._RELINK_FAILED.keys()), (had, n_with, len(live._RELINK_FAILED)))

# ---------------------------------------------------------------- the close_only pass (co_all) the review showed
TMP = Path(tempfile.mkdtemp())
BASE = paper.RUNS                          # taken once: RUNS is itself one of the paths moved below (the Trading Model
for name in dir(paper):                    # Researcher, 8 Dec: compared with a moving RUNS, SLEEVES and SPLITS kept their
    v = getattr(paper, name)               # real paths and this test overwrote the checkout's runs/sleeves.json)
    if isinstance(v, Path) and (v == BASE or BASE in v.parents):
        setattr(paper, name, TMP / v.relative_to(BASE))
left = [n for n in dir(paper) if isinstance(getattr(paper, n), Path) and TMP not in getattr(paper, n).parents
        and getattr(paper, n) != TMP]
if left or paper.SLEEVES.parent != TMP:     # never go on with a ledger path outside the temporary folder
    print(f"FAIL paper paths still outside the temporary folder: {left}")
    sys.exit(1)
live.LIVE, live.HOLD = TMP / "live", TMP / "live" / "HOLD"
live.PF_FILE, live.DONE = TMP / "live" / "place_failed.json", TMP / "live" / "done.json"
paper._now = lambda: datetime(2026, 12, 9, 10, 31, tzinfo=paper.ET)
T0 = "2026-12-09T15:00:00+00:00"
json.dump({"s1": {"start_cash": 30000.0, "start": "2026-12-01T00:00:00+00:00", "model": "m"},
           "s2": {"start_cash": 30000.0, "start": "2026-12-01T00:00:00+00:00", "model": "m"}}, open(paper.SLEEVES, "w"))
LEG, ENTRY, HELD = "tt-s1-aaaa000001", "tt-s2-bbbb000001", "tt-s2-bbbb000002"
for r in ({"time": T0, "sleeve": "s1", "ref": LEG, "symbol": "AAA", "action": "SELL", "quantity": 10, "order_type": "STP",
           "limit": None, "aux": 90.0, "tif": "GTC", "fields": {}, "close_only": True, "result": {"status": "Submitted"}},
          {"time": T0, "sleeve": "s2", "ref": ENTRY, "symbol": "BBB", "action": "BUY", "quantity": 10, "order_type": "LMT",
           "limit": 50.0, "aux": None, "tif": "DAY", "fields": {}, "result": {"status": "Submitted"}},
          {"time": T0, "sleeve": "s2", "ref": HELD, "symbol": "BBB", "action": "SELL", "quantity": 10, "order_type": "STP",
           "limit": None, "aux": 45.0, "tif": "GTC", "fields": {}, "close_only": True,
           "held": {"after": {ENTRY: 0}, "left": 10, "had": 0}}):
    paper.append(paper.ORDERS, r)
paper.append(paper.FILLS, {"exec_id": "e1", "time": "20261209  10:00:00 US/Eastern", "sleeve": "s2", "ref": ENTRY,
                           "symbol": "BBB", "side": "BOT", "shares": 10, "price": 50.0, "commission": 1.0})


class C10(Raw):
    """s1's cancel: its open-orders lookup goes unanswered and the framework closes the session (once)."""
    def __init__(self, place_raises=False):
        super().__init__()
        self.dropped, self.place_raises = False, place_raises

    def cancel(self, order_id=None, ref=None, timeout=None):
        self._up(f"cancel {ref}")
        if not self.dropped:
            self.dropped, self.connected = True, False
            raise tws.GatewayError("No reply from IB Gateway to the open orders request within 30s; disconnected, so its "
                                   "late reply can't cut the next read short: call connect()", 504)
        return {"status": "Cancelled", "messages": ["202: Order Canceled"]}

    def place(self, symbol, action, quantity, *a, **k):
        self._up(f"place {action} {quantity} {symbol} ref={k.get('ref')}")
        if self.place_raises:
            raise tws.GatewayError("Error validating request", 321)
        return {"status": "PreSubmitted"}

    def modify(self, **k):
        self._up("modify")
        return {"modified": True, "status": "Submitted"}

    def executions(self, *a, **k):
        self._up("executions")
        return []


BROKER = [{"ref": LEG, "symbol": "AAA", "action": "SELL", "quantity": 10, "order_type": "STP", "aux": 90.0, "tif": "GTC",
           "status": "Submitted", "order_id": 1},
          {"ref": ENTRY, "symbol": "BBB", "action": "BUY", "quantity": 10, "order_type": "LMT", "limit": 50.0, "tif": "DAY",
           "status": "Filled", "order_id": 2}]
c10 = C10()
LOGGED.clear()
live.co_all(live.Relinked(c10), ["s1", "s2"], rows=BROKER)
notes = paper._read_json(paper.NOTES, {})
check("co_all: s1's cancel lookup drops the session; s2's held exit, next in the same pass, reconnects first and goes to the "
      "broker (before: 504, noted 'refused ... will not be sent again', lost)",
      c10.connects == 1 and f"place SELL 10 BBB ref={HELD}" in c10.calls and HELD not in paper.held_waiting("s2")
      and "went to the broker at 10" in " ".join(notes.get("s2", [])) and "refused" not in " ".join(notes.get("s2", []))
      and "the check tried to cancel" in " ".join(notes.get("s1", [])), (c10.calls, notes))

# a held exit whose send raises: the Researcher's words, not "was sent ... and refused"
for f in (paper.ORDERS, paper.NOTES):
    if f.exists():
        f.unlink()
for r in ({"time": T0, "sleeve": "s2", "ref": ENTRY, "symbol": "BBB", "action": "BUY", "quantity": 10, "order_type": "LMT",
           "limit": 50.0, "aux": None, "tif": "DAY", "fields": {}, "result": {"status": "Submitted"}},
          {"time": T0, "sleeve": "s2", "ref": HELD, "symbol": "BBB", "action": "SELL", "quantity": 10, "order_type": "STP",
           "limit": None, "aux": 45.0, "tif": "GTC", "fields": {}, "close_only": True,
           "held": {"after": {ENTRY: 0}, "left": 10, "had": 0}}):
    paper.append(paper.ORDERS, r)
c11 = C10(place_raises=True)
live.co_all(live.Relinked(c11), ["s2"], rows=BROKER[1:])
n2 = " ".join(paper._read_json(paper.NOTES, {}).get("s2", []))
check("release: a send that raised: 'the check tried to send your held {ref} {desc} to the broker at {t}; the send failed "
      "({error}); it will not be sent again' (the Researcher's words, 8 Dec), never 'was sent ... and refused'",
      f"the check tried to send your held {HELD} SELL 10 BBB STP to the broker at 10; the send failed (GatewayError: 321: "
      "Error validating request); it will not be sent again" in n2 and "was sent to the broker" not in n2, n2)

print(f"\n{sum(ok)}/{len(ok)} passed")
sys.exit(0 if all(ok) else 1)
