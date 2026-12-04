"""ML5 end to end (from the ML5 wiring review's harness, 30 Nov 2026): the real live._look on fakes, for ML5 gpt-oss,
Inkling and Claude sleeves plus an ML4 and a no-tool sleeve, at a 09:00 slot, a 09:30 slot (its wait patched), a 10:00
slot and a hand-run look. Each ML5 path gets the book of its own state, once; its record keeps it; ML4, no tool and a
sleeve on its last_day get None. Every look function is a spy; tws.Gateway raises and live.gateway is a fake."""
import contextlib
import copy
import json
import os
import sys
import tempfile
import threading
import types
from datetime import datetime, time as dtime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import tws  # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("ml5_look_test: no broker")


tws.Gateway = _no_broker
import agent  # noqa: E402
import forecast5  # noqa: E402
import inkling  # noqa: E402
import live  # noqa: E402
import paper  # noqa: E402
import tools  # noqa: E402
import trader  # noqa: E402

OUT = []


def check(name, good, detail=""):
    OUT.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {str(detail)[:600]}" if detail and not good else ""))


class FakeGW:
    def __getattr__(self, name):
        return lambda *a, **k: []


@contextlib.contextmanager
def fake_gateway():
    yield FakeGW()


class FakeData:
    dates = ["20261127"]

    def __init__(self, **k):
        pass

    def table_rows(self, d, extra=None):
        return ["AAPL"], None


class FakeWorld:
    def __init__(self, gw, name, data):
        self.gw, self.name = gw, name

    def symbols_in_play(self):
        return []

    def act(self, call):
        return []


QTY = {"g5": 50, "i5": 40, "c5": 30, "g4": 20, "n0": 10, "g5last": 5}


def fake_state_text(world, data, d, header=None, live=None, book=False, cash_clause=False):
    q = QTY[world.name]
    st = {"value": 30000.0, "cash": 30000.0 - q * 230.0, "gross": q * 230 / 30000, "net": q * 230 / 30000,
          "beta_net": 1.1 * q * 230 / 30000, "orders": [], "events": [],
          "positions": [{"symbol": "AAPL", "quantity": q, "avg_cost": 220.0, "close": 230.0, "unrealized": 1.0, "days": 1},
                        {"symbol": "SPY", "quantity": -q // 5 or -1, "avg_cost": 600.0, "close": 650.0, "unrealized": 1.0,
                         "days": 1}]}
    BUILT.setdefault(world.name, []).append(copy.deepcopy(st))
    return "state", st, {}


SEEN, BUILT, RECORDED, LOGS = {}, {}, {}, []


def spy_gptoss(sc, gw, system, text, date, sp, effort, **k):
    SEEN.setdefault(k["look"][0], []).append(("gptoss", k.get("book", "ABSENT"), [s["name"] for s in sp]))
    return None, [], 0, 0


def spy_inkling(gw, system, text, sp, **k):
    SEEN.setdefault(k["look_key"][0], []).append(("inkling", k.get("book", "ABSENT"), [s["name"] for s in sp]))
    return None, [], 0, 0


def spy_claude(model, system, state_text, sp, workdir, effort, **k):
    nm = Path(workdir).name.rsplit("-", 1)[0]
    SEEN.setdefault(nm, []).append(("claude", k.get("book", "ABSENT"), [s["name"] for s in sp], Path(workdir).name))
    return None, []


def fake_finish(now, name, meta, text, st, call, trace, notes, rows, dry_run, **k):
    RECORDED[name] = copy.deepcopy(st)
    if name == "c5" and trace and "error" in str(trace):
        print("C5 TRACE", str(trace)[-700:])


class FakeService:
    def __init__(self, **k):
        pass

    def create_sampling_client(self, base_model=None, model_path=None):
        return object()


class TimeShim:
    def __getattr__(self, n):
        import time as _t
        return getattr(_t, n)

    def sleep(self, s):
        SLEPT.append(s)


SLEPT = []
TMP = Path(tempfile.mkdtemp())
SLEEVES = {
    "g5": {"model": "base", "ml": True, "ml_tool": "ML5", "start_cash": 30000.0, "last_day": "2026-12-24"},
    "i5": {"model": "thinkingmachines/Inkling-2-Small", "ml": True, "ml_tool": "ML5", "start_cash": 30000.0, "last_day": "2026-12-24"},
    "c5": {"model": "claude-fable-5-2", "ml": True, "ml_tool": "ML5", "start_cash": 30000.0, "last_day": "2026-12-24"},
    "g4": {"model": "base", "ml": True, "ml_tool": "ML4", "start_cash": 30000.0, "last_day": "2026-12-24"},
    "n0": {"model": "base", "ml": False, "start_cash": 30000.0, "last_day": "2026-12-24"},
    "g5last": {"model": "base", "ml": True, "ml_tool": "ML5", "start_cash": 30000.0, "last_day": "2026-11-30"},
}


def run(now, slot, dry_run=True):
    class FakeDT(live.datetime):
        @classmethod
        def now(cls, tz=None):
            return now
    SEEN.clear(), BUILT.clear(), RECORDED.clear(), SLEPT.clear()
    patches = [
        (paper, "sleeves", lambda: SLEEVES), (paper, "sync_fills", lambda gw: None),
        (paper, "book", lambda *a, **k: {"positions": {}, "cash": 30000.0}),
        (live, "gateway", fake_gateway), (live, "reconcile", lambda gw: {}), (live, "ml2_guard", lambda: None),
        (live, "open_whatif", lambda: (None, False)), (live, "LOOKING", TMP / "LOOKING"), (live, "LIVE", TMP / "live"),
        (live, "finish", fake_finish), (live, "log", lambda m: LOGS.append(m)), (live, "load_memo", lambda n: {}),
        (live, "sessions_left", lambda t: 5), (live.rates, "line", lambda now: ""), (live, "datetime", FakeDT),
        (live, "catch_up_sleeve", lambda gw, name, live=None, dry_run=False: []), (live, "time", TimeShim()),
        (live, "pf_take", lambda name, commit=False: []),
        (live.tinker, "ServiceClient", FakeService), (tools, "available", lambda gw: [tools.SPECS[0]]),
        (agent, "gptoss_look", spy_gptoss), (agent, "claude_look", spy_claude), (inkling, "look", spy_inkling),
        (trader, "Data", FakeData), (trader, "PaperWorld", FakeWorld), (trader, "state_text", fake_state_text),
        (trader, "tokenizer", lambda: None),
        (trader, "goal_line", lambda *a, **k: "goal"), (trader, "live_user", lambda *a, **k: "user"),
        (trader, "live_steps", lambda ml, **k: ""), (trader, "live_system", lambda *a, **k: "system"),
    ]
    saved = [(m, a, getattr(m, a)) for m, a, _ in patches]
    for m, a, v in patches:
        setattr(m, a, v)
    try:
        if slot is not None:
            live._SLOT["slot"] = slot
        live._look(dry_run=dry_run)
    finally:
        live._SLOT.pop("slot", None)
        for m, a, v in saved:
            setattr(m, a, v)


def expect(name, now, slot):
    st = BUILT[name][-1]
    at = datetime.combine(now.date(), slot, tzinfo=live.ET) if slot is not None else now
    return forecast5.book_of(st, now.date(), close_hhmm=f"{live.close_time(now.date()):%H:%M}",
                             next_open=live.next_session(now.date()), look_hhmm=f"{at:%H:%M}")


ET = live.ET
for label, now, slot in [("09:00 pre-open", datetime(2026, 11, 30, 9, 0, 7, tzinfo=ET), dtime(9, 0)),
                         ("09:30 with its wait", datetime(2026, 11, 30, 9, 30, 6, tzinfo=ET), dtime(9, 30)),
                         ("10:00 session", datetime(2026, 11, 30, 10, 0, 6, tzinfo=ET), dtime(10, 0)),
                         ("by hand, no slot, 11:07", datetime(2026, 11, 30, 11, 7, 40, tzinfo=ET), None)]:
    run(now, slot)
    for nm in ("g5", "i5", "c5"):
        got = SEEN.get(nm) or []
        exp = expect(nm, now, slot)
        check(f"{label}: {nm} looked once with the book of its own state", len(got) == 1 and got[0][1] == exp
              and exp is not None and exp["look_hhmm"] == (f"{slot:%H:%M}" if slot else f"{now:%H:%M}"), (got, exp))
        check(f"{label}: {nm}'s record state keeps that book", RECORDED.get(nm, {}).get("book") == exp, RECORDED.get(nm))
        check(f"{label}: {nm} was offered forecast5's SPEC", got and "forecast" in got[0][2])
    for nm in ("g4", "n0"):
        got = SEEN.get(nm) or []
        check(f"{label}: {nm} (not ML5) got book None and its record has no book key",
              len(got) == 1 and got[0][1] is None and "book" not in RECORDED.get(nm, {"book": 1}), (got, RECORDED.get(nm)))
    got = SEEN.get("g5last") or []
    check(f"{label}: an ML5 sleeve on its last_day gets None", len(got) == 1 and got[0][1] is None
          and RECORDED["g5last"].get("book", "absent") is None, got)
    if slot == dtime(9, 30):
        check("09:30: the wait ran before the states (slept once, about 39 s)", len(SLEPT) == 1 and 38 < SLEPT[0] < 40, SLEPT)
    if slot is None:
        check("by hand: c5's workdir is named by the look's start minute", (SEEN.get("c5") or [[None] * 4])[0][3] == "c5-1107",
              SEEN.get("c5"))

bad = [m for m in LOGS if "book line off" in m or "forecast tool" in m]
check("no book-line failure was logged", not bad, bad)
print(f"\n{len(OUT)} checks, {OUT.count(False)} failed")
print("ALL OK" if all(OUT) else "FAILED")
sys.exit(0 if all(OUT) else 1)
