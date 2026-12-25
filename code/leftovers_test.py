"""leftovers.py on a made-up desk and broker in a temporary tree: the orders end before anything is listed to be closed, whatever
does not add up stops it, a connection that breaks is said, and the closes are booked once. Offline: tws.Gateway is blocked;
nothing under runs/ is read or written.

    python leftovers_test.py
"""
import atexit
import contextlib
import io
import json
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import tws  # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("leftovers_test: no broker")


tws.Gateway = _no_broker
import leftovers  # noqa: E402
import live  # noqa: E402
import paper  # noqa: E402

ok = []


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {detail}" if detail and not good else ""))


TMP = Path(tempfile.mkdtemp()).resolve()
atexit.register(shutil.rmtree, TMP, True)
REAL = paper.RUNS
for m in (paper, live):
    for n in dir(m):
        v = getattr(m, n)
        if isinstance(v, Path) and (v == REAL or REAL in v.parents):
            setattr(m, n, TMP / v.relative_to(REAL))
assert not [n for m in (paper, live) for n in dir(m) if isinstance(getattr(m, n), Path) and REAL in getattr(m, n).parents]
CLOCK = [datetime(2026, 12, 29, 10, 45, tzinfo=paper.ET)]
paper._now = lambda: CLOCK[0]
leftovers.running = lambda: LOOP
leftovers.WAIT_S = 3
WORD = "Yes, close them on Tuesday"


def fill(sleeve, sym, q, px, t="20261224 11:00:00", eid=None):
    return {"exec_id": eid or f"{sleeve}-{sym}-{q}", "time": t + " US/Eastern", "symbol": sym, "side": "BOT" if q > 0 else "SLD",
            "shares": abs(q), "price": px, "commission": 1.0, "ref": f"tt-{sleeve}-0123456789", "sleeve": sleeve}


class Broker:
    """The desk's orders and the account. slow: listings before a cancel is confirmed (0: at once, as the framework waits for it);
    stuck: refs that never end; hit: a ref that fills when the first cancel goes out; refuse: refs whose cancel is refused as not
    open; drop: (method, n), the call at which the connection breaks."""
    def __init__(self, orders, account, slow=0, stuck=(), hit=None, refuse=(), drop=None):
        self.o, self.acc, self.slow, self.stuck, self.hit, self.refuse, self.exe, self.asked = orders, dict(account), slow, stuck, hit, refuse, [], []
        self.drop, self.down, self.calls = drop, False, []

    def link(self, what):
        self.calls.append(what)
        self.down = self.down or self.drop == (what, self.calls.count(what))
        if self.down:
            raise tws.GatewayError("Not connected to IB Gateway", 504)

    def __enter__(self):
        self.link("connect")
        return self

    def __exit__(self, *a):
        return False

    def executions(self, days=7):
        self.link("executions")
        return [dict(e) for e in self.exe]

    def positions(self):
        self.link("positions")
        return [{"symbol": s, "quantity": q} for s, q in self.acc.items()]

    def orders(self):
        self.link("orders")
        for x in self.o:
            if x["status"] == "PendingCancel" and x["ref"] not in self.stuck:
                x["n"] = x.get("n", 0) + 1
                if x["n"] > self.slow:
                    x["status"] = "Cancelled"
        return [dict(x) for x in self.o]

    def cancel(self, order_id=None, ref=None):
        self.asked.append(ref)
        self.link("cancel")
        if self.hit:
            x = next(x for x in self.o if x["ref"] == self.hit)
            self.hit, x["status"] = None, "Filled"
            q = x["quantity"] if x["action"] == "BUY" else -x["quantity"]
            self.acc[x["symbol"]] = self.acc.get(x["symbol"], 0) + q
            e = fill(paper.sleeve_of(x["ref"]), x["symbol"], q, 20.0, "20261229 10:45:02", "hit.01")
            self.exe.append({**{k: v for k, v in e.items() if k != "sleeve"}, "ref": x["ref"]})
        if ref in self.refuse:
            raise tws.GatewayError(f"Ref '{ref}' is not an open order of client trader-training", reason="not_open")
        x = next(x for x in self.o if x["ref"] == ref)
        if x["status"] != "Filled":
            x["status"] = "PendingCancel" if self.slow or ref in self.stuck else "Cancelled"
        return {"status": x["status"]}


def order(sleeve, k, sym, action, q, kind="STP"):
    return {"order_id": k, "ref": f"tt-{sleeve}-{k:010x}", "symbol": sym, "action": action, "quantity": q, "order_type": kind, "status": "PreSubmitted"}


def desk(orders, account, last_day="2026-12-24", held=(), **how):
    """The ledgers and the broker afresh. a: 10 AAA, 4 CCC; b: -5 AAA, 7 B B; c: -4 CCC; d: nothing."""
    global LOOP, GW
    shutil.rmtree(TMP, True)
    (TMP / "live").mkdir(parents=True)
    LOOP = []
    paper.SLEEVES.write_text(json.dumps({n: {"start_cash": 30000.0, "start": "2026-11-30T12:00:00+00:00", "model": "x", "last_day": last_day}
                                         for n in "abcd"}), encoding="utf-8")
    for f in (fill("a", "AAA", 10, 100), fill("a", "CCC", 4, 50), fill("b", "AAA", -5, 101), fill("b", "B B", 7, 20), fill("c", "CCC", -4, 51)):
        paper.append(paper.FILLS, f)
    for r in held:
        paper.append(paper.ORDERS, r)
    GW = Broker(orders, account, **how)
    live.gateway = lambda: GW


def run(*argv):
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        code = leftovers.main(list(argv))
    return code, b.getvalue()


ACC = {"AAA": 5, "B B": 7}
DAY = TMP / "live" / "leftovers_20261229.json"
stops = lambda: [order("a", 1, "AAA", "SELL", 10), order("a", 2, "CCC", "SELL", 4), order("b", 3, "AAA", "BUY", 5)]

desk(stops(), ACC)
code, out = run()
check("without an argument: the holdings from the ledgers, no broker", code == 0 and "5 positions of 3 sleeves" in out and "AAA +5, B B +7, CCC +0" in out and not GW.asked, out)

code, out = run("--plan")
plan = json.loads((TMP / "live" / "leftovers_plan_20261229.json").read_text(encoding="utf-8"))
check("--plan writes the same holdings into a file of its own, no broker", code == 0 and plan["net"] == {"AAA": 5, "B B": 7, "CCC": 0} and plan["positions"]["b"] == {"AAA": -5, "B B": 7}
      and "nothing may be closed" in plan["by"] and not GW.asked, plan)
(TMP / "owner.json").write_text('{"fills": []}', encoding="utf-8")
code, out = run("--book", str(TMP / "owner.json"))
check("and --book does not take the plan for the list", code == 1 and "--cancel writes it" in out, out)

for name, change, want in (
        ("without Clayton's words nothing is sent", {"word": " "}, "Clayton's own answer"),
        ("nor while the loop runs", {"loop": ["29204"]}, "stop the loop first"),
        ("nor in a look", {"looking": True}, "a look is running"),
        ("nor before the sleeves' last look", {"last_day": "2026-12-29"}, "still have looks to come"),
        ("nor for a sleeve without a last day", {"last_day": None}, "still have looks to come"),
        ("nor with the market closed", {"clock": datetime(2026, 12, 29, 16, 5, tzinfo=paper.ET)}, "the market is closed"),
        ("nor on a holiday", {"clock": datetime(2026, 12, 25, 11, 0, tzinfo=paper.ET)}, "the market is closed"),
        ("nor after a half day's close", {"clock": datetime(2027, 11, 26, 13, 5, tzinfo=paper.ET)}, "the market is closed")):
    desk(stops(), ACC, change.get("last_day", "2026-12-24"))
    LOOP, CLOCK[0] = change.get("loop", []), change.get("clock", datetime(2026, 12, 29, 10, 45, tzinfo=paper.ET))
    if change.get("looking"):
        (TMP / "live" / "LOOKING").write_text("x")
    code, out = run("--cancel", "--word", change.get("word", WORD))
    check(name, code == 1 and want in out and not GW.asked and not list((TMP / "live").glob("leftovers_*")), out)
CLOCK[0] = datetime(2026, 12, 29, 16, 5, tzinfo=paper.ET)
desk(stops(), ACC)
code, out = run("--cancel", "--any-time", "--word", WORD)
check("--any-time goes on with the market closed", code == 0 and len(GW.asked) == 3, out)
CLOCK[0] = datetime(2026, 12, 29, 10, 45, tzinfo=paper.ET)

held = {"time": "2026-12-24T17:30:00+00:00", "sleeve": "b", "ref": "tt-b-00000000ff", "symbol": "B B", "action": "SELL", "quantity": 7, "order_type": "MKT",
        "tif": "GTC", "close_only": True, "held": True, "result": {"status": "Held"}}
desk(stops(), ACC, held=[held], slow=1)
check("the made-up held exit is one the desk holds back", list(paper.held_waiting("b")) == ["tt-b-00000000ff"], paper.held_waiting("b"))
code, out = run("--cancel", "--word", WORD)
j = json.loads(DAY.read_text(encoding="utf-8"))
check("every order is cancelled and confirmed, the held exit too, and the list has the positions",
      code == 0 and len(j["cancelled"]) == 4 and not j["still_working"] and j["positions"] == {"a": {"AAA": 10, "CCC": 4}, "b": {"AAA": -5, "B B": 7}, "c": {"CCC": -4}}
      and j["net"] == {"AAA": 5, "B B": 7, "CCC": 0} and not paper.held_waiting("b") and "NOT YET" not in out, (code, out, j))
check("Clayton's words are in the list, in the ledger's cancels and nowhere cut", WORD in j["by"] and all(WORD in r["by"] for r in paper.read(paper.ORDERS) if r.get("cancel")), j["by"])
code, out = run("--cancel", "--word", WORD)
check("a second run the same day keeps what the first one cancelled", code == 0 and len(json.loads(DAY.read_text(encoding="utf-8"))["cancelled"]) == 4, out)

desk(stops(), ACC, stuck=("tt-a-0000000002",))
code, out = run("--cancel", "--word", WORD)
check("an order that does not end: NOT YET, status 1, named", code == 1 and "2 orders cancelled;" in out and "NOT YET: 1 orders still working" in out and "tt-a-0000000002" in out
      and json.loads(DAY.read_text(encoding="utf-8"))["still_working"] == [{"sleeve": "a", "ref": "tt-a-0000000002", "symbol": "CCC", "action": "SELL", "quantity": 4, "status": "PendingCancel"}], out)
desk(stops(), ACC, refuse=("tt-b-0000000003",))
code, out = run("--cancel", "--word", WORD)
j = json.loads(DAY.read_text(encoding="utf-8"))
check("a cancel that fails while its order works on: NOT YET, the reason in the record", code == 1 and "1 cancels failed" in out and "1 orders still working" in out
      and "not an open order" in j["errors"][0]["error"] and not j.get("ended"), (out, j))
desk(stops() + [{**order("a", 9, "ZZZ", "BUY", 3), "ref": "someone-else"}], ACC)
code, out = run("--cancel", "--word", WORD)
check("an order of no sleeve is left alone and said", code == 1 and "1 orders of no sleeve" in out and "someone-else" not in GW.asked, out)
desk(stops(), {**ACC, "QQQ": 3, "AAA": 4})
code, out = run("--cancel", "--word", WORD)
check("an account that holds something else: NOT YET, both figures given", code == 1 and "'AAA': [4, 5]" in out and "'QQQ': [3, 0]" in out, out)

desk(stops(), ACC, hit="tt-b-0000000003")            # b's buy stop fills while a's order is being cancelled
code, out = run("--cancel", "--word", WORD)
j = json.loads(DAY.read_text(encoding="utf-8"))
check("a stop that fills meanwhile is booked, and the list has what is left", code == 0 and j["positions"]["b"] == {"B B": 7} and j["net"]["AAA"] == 10, (code, out, j["positions"]))
desk(stops(), ACC, hit="tt-b-0000000003", refuse=("tt-b-0000000003",))
code, out = run("--cancel", "--word", WORD)
j = json.loads(DAY.read_text(encoding="utf-8"))
check("and when IBKR refuses its cancel because it has ended, that is no failure: status 0, the reason in the record", code == 0 and "NOT YET" not in out
      and "2 orders cancelled, 1 had ended by themselves" in out and j["net"]["AAA"] == 10 and not j["errors"]
      and [(x["ref"], "not an open order" in x["error"]) for x in j.get("ended", [])] == [("tt-b-0000000003", True)], (code, out, j))

everyone = {"tt-a-0000000001", "tt-a-0000000002", "tt-b-0000000003", "tt-b-00000000ff"}
for drop, slow, said, n in ((("connect", 1), 0, "No order is cancelled yet", 0), (("orders", 1), 0, "No order is cancelled yet", 0), (("cancel", 2), 0, "1 orders are cancelled (", 1),
                            (("orders", 2), 0, "4 orders are cancelled (", 4), (("orders", 2), 1, "1 orders are cancelled and 3 more asked for, not confirmed (", 4),
                            (("executions", 2), 0, "4 orders are cancelled (", 4), (("positions", 1), 0, "4 orders are cancelled (", 4)):
    desk(stops(), ACC, held=[held], drop=drop, slow=slow)
    try:
        code, out = run("--cancel", "--word", WORD)
    except Exception as e:                                       # noqa: BLE001
        code, out = "raised", repr(e)
    j = json.loads(DAY.read_text(encoding="utf-8")) if DAY.exists() else {}
    check(f"the connection breaks at {drop[0]} {drop[1]}{', no cancel confirmed yet' if slow else ''}: no traceback, status 1, the list has what is cancelled and no positions",
          code == 1 and said in out and "Run --cancel again as soon as the connection is back, before anything is closed" in out and ("have no stop" in out) == (n > 0)
          and "504" in j.get("broke_off", "") and len(j.get("cancelled", ())) == n and not {"positions", "net"} & set(j)
          and sum(bool(r.get("error")) for r in paper.read(paper.ORDERS)) == (drop[0] == "cancel"), (code, out, j))
    (TMP / "owner.json").write_text('{"fills": []}', encoding="utf-8")
    code, out = run("--book", str(TMP / "owner.json"), "--go") if j else ("no list", "")
    check("  --book refuses that list", code == 1 and "nothing done: leftovers_20261229.json has no positions" in out and "Run --cancel again first" in out, (code, out))
    GW.drop, GW.down = None, False
    code, out = run("--cancel", "--word", WORD)
    j = json.loads(DAY.read_text(encoding="utf-8"))
    check("  the run after it cancels the others and keeps the earlier cancels, each once", code == 0 and "4 orders cancelled" in out and "broke_off" not in j
          and sorted(x["ref"] for x in j["cancelled"]) == sorted(everyone) and j["net"] == {"AAA": 5, "B B": 7, "CCC": 0}, (code, out, j))

OWN = TMP / "owner.json"


def closes(fills, **more):
    OWN.write_text(json.dumps({"client_id": 1, "order_type": "MKT", "fills": fills, **more}), encoding="utf-8")


def trade(sym, q, px, com, eid, t="20261229 10:51:07"):
    return {"symbol": sym, "side": "BOT" if q > 0 else "SLD", "shares": abs(q), "price": px, "commission": com, "exec_id": eid, "time": t + " US/Eastern"}


desk(stops(), ACC)
closes([])
code, out = run("--book", str(OWN))
check("nothing is booked without a list", code == 1 and "--cancel writes it" in out, out)
run("--cancel", "--word", WORD)
closes([trade("AAA", -3, 110.0, 1.0, "x1"), trade("AAA", -2, 111.0, 0.5, "x2"), trade("AAA", -2, 111.0, 0.5, "x2"), trade("B B", -6, 21.0, 1.0, "x3")])
n0 = len(paper.fills())
code, out = run("--book", str(OWN))
check("without --go: shown, not booked", code == 1 and len(paper.fills()) == n0 and "2 rows for 1 symbols" in out
      and "B B IBKR traded -6, the sleeves' net is +7" in out and "CCC the sleeves net to zero" in out, out)
code, out = run("--book", str(OWN), "--go")
new = {r["exec_id"]: r for r in paper.fills() if r["exec_id"].startswith("close-")}
a, b = new.get("close-20261229-AAA-a", {}), new.get("close-20261229-AAA-b", {})
check("a symbol two sleeves hold both ways: each closes its own shares at IBKR's average price, an execution given twice counted once",
      code == 1 and len(new) == 2 and (a["side"], a["shares"], b["side"], b["shares"]) == ("SLD", 10, "BOT", 5) and abs(a["price"] - 110.4) < 1e-9 and abs(b["price"] - 110.4) < 1e-9
      and abs(a["commission"] - 1.0) < 1e-9 and abs(b["commission"] - 0.5) < 1e-9 and "crossed" in a["exchange"], (code, new))
check("the rows are the 9 December ones' form, with the executions they were made from and the whole booking", set(a) == {"exec_id", "time", "symbol", "side", "shares",
      "price", "order_id", "perm_id", "ref", "exchange", "client_id", "liquidation", "commission", "commission_currency", "sleeve", "synced", "booked_by", "made_from", "parts"}
      and a["ref"] == "close-20261229-AAA" and a["time"] == "20261229 10:51:07 US/Eastern" and a["made_from"] == ["x1", "x2"] and b["parts"] == {"a": 10, "b": -5}, a)
closes([trade("AAA", -3, 110.0, 1.0, "x1"), trade("AAA", -2, 111.0, 0.5, "x2"), trade("B B", -6, 21.0, 1.0, "x3"), trade("B B", -1, 21.7, 0.0, "x4")], marks={"CCC": 52.0})
code, out = run("--book", str(OWN), "--go")
f = {r["exec_id"]: r for r in paper.fills() if r["exec_id"].startswith("close-")}
check("the second run books only what the first one left out, a net of zero at the file's mark", code == 0 and len(f) == 5 and abs(f["close-20261229-B_B-b"]["price"] - 21.1) < 1e-9
      and {f["close-20261229-CCC-a"]["price"], f["close-20261229-CCC-c"]["price"]} == {52.0} and f["close-20261229-AAA-a"] == a, (code, out))
check("every sleeve is flat, its cash what the trades leave", not leftovers.holdings()[0]
      and abs(paper.book("a")["cash"] - (30000 - 1000 - 1 - 200 - 1 + 1104 - 1.0 + 208)) < 1e-6 and paper.book("d")["cash"] == 30000.0, paper.book("a"))
n1 = len(paper.fills())
code, out = run("--book", str(OWN), "--go")
check("a third run books nothing", code == 0 and len(paper.fills()) == n1, out)

desk(stops(), ACC)
run("--cancel", "--word", WORD)
paper.append(paper.FILLS, fill("a", "AAA", -10, 109.0, "20261229 10:47:00", "own-exit"))
closes([trade("AAA", -5, 110.0, 1.0, "y1"), trade("B B", -7, 21.0, 1.0, "y2"), trade("DDD", 2, 5.0, 1.0, "y3")], marks={"CCC": 52.0})
code, out = run("--book", str(OWN), "--go")
got = {r["exec_id"] for r in paper.fills() if r["exec_id"].startswith("close-")}
check("a book that moved since the list, or a trade no sleeve held, is named and not booked", code == 1 and "AAA the books moved" in out
      and "DDD IBKR traded +2, the sleeves' net is +0" in out and got == {"close-20261229-B_B-b", "close-20261229-CCC-a", "close-20261229-CCC-c"}, (out, got))

booked = lambda: {r["exec_id"]: r for r in paper.fills() if r["exec_id"].startswith("close-")}
first, second = [trade("B B", -7, 21.0, 1.0, "z1")], [trade("AAA", -5, 110.0, 1.0, "z2")]
for day, when in ((29, "the same day"), (30, "a day later")):    # two rounds: a's AAA stop does not end at first
    desk(stops(), ACC, stuck=("tt-a-0000000001",))
    code1, _ = run("--cancel", "--word", WORD)
    closes(first, marks={"CCC": 52.0})
    code2, out2 = run("--book", str(OWN), "--go")                # AAA was left out of the closes
    CLOCK[0], GW.stuck, GW.acc = datetime(2026, 12, day, 11, 45, tzinfo=paper.ET), (), {"AAA": 5}
    code3, out3 = run("--cancel", "--word", WORD)
    again = json.loads((TMP / "live" / f"leftovers_202612{day}.json").read_text(encoding="utf-8"))
    closes(first + second, marks={"CCC": 52.0})
    code4, out4 = run("--book", str(OWN), "--go")
    check(f"two rounds, the second list {when}: the symbol left out is listed alone after the first booking, and the Owner's file may hold every fill",
          (code1, code2, code3, code4) == (1, 1, 0, 0) and "AAA IBKR traded +0" in out2 and again["net"] == {"AAA": 5} and not leftovers.holdings()[0]
          and "left out: 0" in out4 and len(booked()) == 5, (code1, code2, code3, code4, out2, out3, out4))
    code, out = run("--book", str(OWN), "--go")
    check("  once more: nothing left to book, status 0", code == 0 and "NOT BOOKED" not in out and len(booked()) == 5, (code, out))
    closes(first + second + [trade("B B", 2, 21.5, 1.0, "z3")], marks={"CCC": 52.0})
    code, out = run("--book", str(OWN), "--go")
    check("  a later trade nobody booked is named", code == 1 and "left out: 1" in out and "B B IBKR traded +2, the sleeves' net is +0" in out and len(booked()) == 5, (code, out))
    paper.append(paper.FILLS, fill("b", "B B", 3, 21.4, f"202612{day} 12:00:00", "late-stop"))       # b holds B B again
    GW.acc, was = {"B B": 3}, booked()
    run("--cancel", "--word", WORD)
    closes(first + second + [trade("B B", -3, 22.0, 1.0, "z4")], marks={"CCC": 52.0})
    code, out = run("--book", str(OWN), "--go")
    check("  a symbol held again after its booking is booked again, beside the first rows", code == 0 and not leftovers.holdings()[0] and len(booked()) == 6
          and {k: booked()[k] for k in was} == was, (code, out, sorted(booked())))
    CLOCK[0] = datetime(2026, 12, 29, 10, 45, tzinfo=paper.ET)


def crash_at(n):
    """--book --go stopped as the n-th row goes into the ledger."""
    real, k = paper.append, [0]

    def append(path, row):
        k[0] += path == paper.FILLS
        if k[0] == n:
            raise KeyboardInterrupt
        real(path, row)
    paper.append = append
    try:
        run("--book", str(OWN), "--go")
    except KeyboardInterrupt:
        pass
    paper.append = real


strip = lambda rows: {k: {x: v for x, v in r.items() if x != "synced"} for k, r in rows.items()}
desk(stops(), ACC)
run("--cancel", "--word", WORD)
closes(first + second, marks={"CCC": 52.0})
run("--book", str(OWN), "--go")
whole = strip(booked())
for n, day in ((2, None), (2, 29), (2, 30), (5, None), (5, 30)):                 # row 2 is AAA's second, row 5 CCC's second
    desk(stops(), ACC)
    run("--cancel", "--word", WORD)
    closes(first + second, marks={"CCC": 52.0})
    crash_at(n)
    k = len(booked())
    if day:
        CLOCK[0], GW.acc = datetime(2026, 12, day, 11, 45, tzinfo=paper.ET), {}
        run("--cancel", "--word", WORD)
    code, out = run("--book", str(OWN), "--go")
    begun = [x for x in whole if (n, day) != (2, 30) or "AAA" in x]     # what a list of 30 Dec books whole has that day in its id
    check(f"stopped after {n - 1} rows, {'the same list' if not day else f'a new list on {day} Dec'}: --book again writes the missing one", k == n - 1 and code == 0
          and all(strip(booked()).get(x) == whole[x] for x in begun) and len(booked()) == 5 and not leftovers.holdings()[0], (k, code, out, sorted(booked())))
    CLOCK[0] = datetime(2026, 12, 29, 10, 45, tzinfo=paper.ET)
desk(stops(), ACC)
run("--cancel", "--word", WORD)
closes(first + second, marks={"CCC": 52.0})
crash_at(2)
paper.append(paper.FILLS, fill("b", "AAA", -2, 112.0, "20261229 11:00:00", "late-stop"))
code, out = run("--book", str(OWN), "--go")
check("  unless the sleeve no longer holds what that booking closed: named", code == 1 and "AAA an earlier run stopped before it booked b's -5, and b holds -7 now" in out
      and "close-20261229-AAA-b" not in booked(), (code, out))

REST = ": what the account still holds of it is left to trade, then give the file with all its fills"
desk(stops(), ACC)
run("--cancel", "--word", WORD)
some = [*second, trade("B B", -3, 21.0, 1.0, "p1")]
closes(some, marks={"CCC": 52.0})
code, out = run("--book", str(OWN), "--go")
check("a symbol closed only in part: the line says that the account's rest is left to trade, and nothing of it is booked", code == 1
      and f"NOT BOOKED B B IBKR traded -3, the sleeves' net is +7{REST}\n" in out and not any("B_B" in x for x in booked()) and len(booked()) == 4, (code, out))
closes(some + [trade("B B", -4, 22.0, None, "p2")], marks={"CCC": 52.0})
code, out = run("--book", str(OWN), "--go")
check("a fill without its commission: left out with the reason", code == 1 and "NOT BOOKED B B the commission of a fill is missing" in out and len(booked()) == 4, (code, out))
closes(some + [trade("B B", -4, 22.0, 1.5, "p2")], marks={"CCC": 52.0})
code, out = run("--book", str(OWN), "--go")
x = booked().get("close-20261229-B_B-b", {})
check("  and booked whole once all of it has traded and every commission is there", code == 0 and x.get("shares") == 7 and abs(x["price"] - (3 * 21 + 4 * 22) / 7) < 1e-9
      and x["commission"] == 2.5 and x.get("made_from") == ["p1", "p2"] and not leftovers.holdings()[0], (code, out, x))

for again in (False, True):                          # B B closed over two days, 3 and 4 of its 7: after the second the account holds none
    desk(stops(), ACC)
    run("--cancel", "--word", WORD)
    closes(some, marks={"CCC": 52.0})
    run("--book", str(OWN), "--go")
    CLOCK[0], GW.acc = datetime(2026, 12, 30, 10, 45, tzinfo=paper.ET), {"B B": 4}
    if again:
        run("--cancel", "--word", WORD)
    rest = trade("B B", -4, 22.0, 1.5, "p2", "20261230 10:51:07")
    closes([rest])
    code, out = run("--book", str(OWN), "--go")
    check(f"closed over two days{', --cancel run again between them' if again else ''}, a file with the second day's fills alone: no quantity to trade is named, or the account would end short",
          code == 1 and f"NOT BOOKED B B IBKR traded -4, the sleeves' net is +7{REST}\n" in out and len(booked()) == 4, (code, out))
    closes(some + [rest], marks={"CCC": 52.0})
    code, out = run("--book", str(OWN), "--go")
    check("  and booked whole from the file with both days' fills", code == 0 and len(booked()) == 5 and not leftovers.holdings()[0], (code, out))
    CLOCK[0] = datetime(2026, 12, 29, 10, 45, tzinfo=paper.ET)


def why(held, *fills, now=None):
    """What --book says of one symbol a sleeve holds `held` of in the list, when IBKR traded fills."""
    fs = [trade("XLE", q, 90.0, 1.0, f"w{k}") for k, q in enumerate(fills)]
    rows, left = leftovers.divide({"fills": fs}, {"day": "20261229", "positions": {"a": {"XLE": held}}}, {"a": {"XLE": now or held}}, [])
    return "booked" if rows else left["XLE"]


check("a short closed in part: the same words", why(-7, 3) == "IBKR traded +3, the sleeves' net is -7" + REST, why(-7, 3))
check("nothing, too much or the wrong way traded: the two figures, no order to give", [why(7), why(7, -9), why(7, 7)] == [
      f"IBKR traded {q}, the sleeves' net is +7" for q in ("+0", "-9", "+7")], [why(7), why(7, -9), why(7, 7)])
check("closed in part while the sleeve's own order traded: both reasons, no order to give", why(7, -3, now=5)
      == "the books moved since the list (listed, now): {'a': (7, 5)}; IBKR traded -3, the sleeves' net is +7", why(7, -3, now=5))
check("traded on both sides: left out with the reason", why(7, -9, 2).startswith("it traded on both sides") and why(7, -7) == "booked", (why(7, -9, 2), why(7, -7)))

print(f"\n{sum(ok)} of {len(ok)}: " + ("ALL OK" if all(ok) else "FAILED"))
sys.exit(0 if all(ok) else 1)
