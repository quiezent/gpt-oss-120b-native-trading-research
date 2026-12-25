"""reset_week.main on a fake gateway and a temporary tree: every state file of the old week is archived whole, and a restarted
sleeve's next look finds none of it. Offline: tws.Gateway blocked; nothing under runs/ is read or written.

    python reset_week_test.py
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
    raise RuntimeError("reset_week_test: no broker")


tws.Gateway = _no_broker
import live  # noqa: E402
import paper  # noqa: E402
import reset_week  # noqa: E402

ok = []


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {detail}" if detail and not good else ""))


TMP = Path(tempfile.mkdtemp()).resolve()
atexit.register(shutil.rmtree, TMP, True)
REAL = reset_week.RUNS                          # every case moves the paths from where they were at import, never from a moved one
PATHS = [(m, n, getattr(m, n)) for m in (paper, live, reset_week) for n in dir(m)
         if isinstance(getattr(m, n), Path) and (getattr(m, n) == REAL or REAL in getattr(m, n).parents)]
LEDGERS = list(reset_week.LEDGERS)
OLD = {"base-30k": {"start_cash": 30000.0, "start": "2026-11-30T12:00:00+00:00", "model": "x"},
       "cand4": {"start_cash": 30000.0, "start": "2026-11-30T12:00:00+00:00", "model": "y"}}
LINE = "2 of your orders did not reach IBKR (oldweek): SELL 20 SNDK MKT; BUY 5 SPY LMT 730.00."


class GW:
    """The desk's orders at the reset; a cancel ends one. drop: (method, n), the call at which the connection breaks."""
    rows, fills, on_cancel, drop, down, calls = [], [], None, None, False, []

    def __init__(self, *a, **k):
        pass

    def link(self, what):
        GW.calls.append(what)
        GW.down = GW.down or GW.drop == (what, GW.calls.count(what))
        if GW.down:
            raise tws.GatewayError("Not connected to IB Gateway", 504)

    def __enter__(self):
        self.link("connect")
        return self

    def __exit__(self, *a):
        return False

    def executions(self, days=7):
        self.link("executions")
        return [dict(e) for e in GW.fills]

    def orders(self):
        self.link("orders")
        return [dict(o) for o in GW.rows]

    def cancel(self, order_id):
        self.link("cancel")
        o = next(o for o in GW.rows if o["order_id"] == order_id)
        if o["status"] in ("Filled", "Cancelled"):
            raise tws.GatewayError(f"Order {order_id} is not an open order of client trader-training", reason="not_open")
        o["status"] = "Cancelled"
        if GW.on_cancel:
            GW.on_cancel()
        return {"status": "Cancelled"}


def tree(case, failed=True):
    """A week's state in a new temporary runs/ folder; the lines on failed orders are kept by live's own pf_add."""
    t = TMP / case
    for m, n, p in PATHS:
        setattr(m, n, t / p.relative_to(REAL))
    reset_week.LEDGERS = [t / p.relative_to(REAL) for p in LEDGERS]
    outside = [str(p) for p in [getattr(m, n) for m, n, _ in PATHS] + reset_week.LEDGERS if TMP not in p.parents]
    if outside or paper.FILLS != t / "fills.jsonl" or live.PF_FILE != t / "live" / "place_failed.json":
        print(f"FAIL paths outside the temporary folder: {outside}")       # never go on with one (8 Dec)
        sys.exit(1)
    (t / "live").mkdir(parents=True)
    for f in reset_week.LEDGERS:
        if f == paper.SLEEVES:
            f.write_text(json.dumps(OLD), encoding="utf-8")
        elif f.suffix == ".jsonl":
            rows = [] if f == paper.FILLS else [{"sleeve": s, "ref": f"tt-{s}-0001", "amount": 1.0, "note": "oldweek"} for s in OLD]
            f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        elif f != live.PF_FILE:
            f.write_text(json.dumps({s: ["oldweek"] for s in OLD}), encoding="utf-8")
    if failed:
        for s in OLD:
            live.pf_add(s, [f"{s}: {LINE}"])
    (t / "new.json").write_text(json.dumps({"cand4": {"start_cash": 30000.0, "model": "y"}} | (
        {} if "carry" in case else {"base-30k": {"start_cash": 30000.0, "model": "x"}})), encoding="utf-8")
    GW.rows = [{"ref": f"tt-{s}-0001", "order_id": i, "symbol": "SPY", "action": "BUY", "quantity": 1, "order_type": "LMT",
                "status": "Submitted"} for i, s in enumerate(OLD)]
    GW.fills, GW.on_cancel, GW.drop, GW.down, GW.calls = [], None, None, False, []
    return t


def reset(t, *more, out=None):
    reset_week.Gateway = GW
    sys.argv = ["reset_week.py", "weekX", "--new", str(t / "new.json"), *more]
    with contextlib.redirect_stdout(out or io.StringIO()):
        reset_week.main()


def tried(t, *more):
    """(how reset_week ended, what it printed): "ran", its last message, or the error of a traceback."""
    b = io.StringIO()
    try:
        reset(t, *more, out=b)
        end = "ran"
    except SystemExit as e:
        end = str(e)
    except Exception as e:                                      # noqa: BLE001
        end = f"TRACEBACK {type(e).__name__}: {e}"
    return end, b.getvalue()


files = lambda t: {str(p.relative_to(t)): p.read_bytes() for p in t.rglob("*") if p.is_file()}


def left(t):
    """The files outside the archive that still hold the old week's words."""
    return sorted(str(p.relative_to(t)) for p in t.rglob("*") if p.is_file() and "archive" not in p.relative_to(t).parts
                  and "oldweek" in p.read_text(encoding="utf-8"))


t = tree("plan")
check("before the reset the next look would show the line", live.pf_take("cand4", commit=False) == [f"cand4: {LINE}"])
before = {p: p.read_bytes() for p in t.rglob("*") if p.is_file()}
reset(t)
check("without --go nothing is moved and no order is cancelled", {p: p.read_bytes() for p in t.rglob("*") if p.is_file()} == before
      and [o["status"] for o in GW.rows] == ["Submitted"] * 2)

t = tree("restart")
kept = live.PF_FILE.read_bytes()
before = {f.name: f.read_bytes() for f in reset_week.LEDGERS}
reset(t, "--go")
a = t / "archive" / "weekX"
check("a restart archives the lines on failed orders as they were", (a / "place_failed.json").is_file()
      and (a / "place_failed.json").read_bytes() == kept, sorted(p.name for p in a.iterdir()))
check("the restarted sleeves' next looks show none of them", [live.pf_take(s, commit=False) for s in OLD] == [[], []],
      [live.pf_take(s, commit=False) for s in OLD])
check("every state file of the old week is in the archive, byte for byte", {p.name: p.read_bytes() for p in a.iterdir()} == before,
      sorted(set(before) ^ {p.name for p in a.iterdir()}))
check("none of it is left for the new week", left(t) == [] and list(paper.sleeves()) == ["cand4", "base-30k"], left(t))
live.pf_add("cand4", ["a line of the new week"])
check("the new week keeps and shows its own lines", live.pf_take("cand4", commit=False) == ["a line of the new week"])

t = tree("carry")
kept = live.PF_FILE.read_bytes()
reset(t, "--carry", "base-30k", "--go")
a = t / "archive" / "weekX"
check("a carried sleeve keeps its line for its next look, a restarted one does not; the archive has both",
      live.pf_take("base-30k", commit=False) == [f"base-30k: {LINE}"] and live.pf_take("cand4", commit=False) == []
      and (a / "place_failed.json").is_file() and (a / "place_failed.json").read_bytes() == kept,
      [live.pf_take(s, commit=False) for s in OLD])
check("the carried sleeve's order works on, the restarted one's is cancelled", {o["ref"]: o["status"] for o in GW.rows}
      == {"tt-base-30k-0001": "Submitted", "tt-cand4-0001": "Cancelled"}, GW.rows)

t = tree("none", failed=False)
reset(t, "--go")
check("a week with no failed order: the reset runs, and there is no such file", not live.PF_FILE.exists()
      and not (t / "archive" / "weekX" / "place_failed.json").exists() and (t / "archive" / "weekX" / "notes.json").exists())

# ---------------------------------------------------------------- the review of 22 Dec: what of December could reach January
FILL = {"exec_id": "e1", "time": "20261231 17:10:20", "symbol": "SPY", "side": "BOT", "shares": 30.0, "price": 700.0, "commission": 0.35,
        "ref": "tt-cand4-0001"}
t = tree("filled while cancelling")
GW.on_cancel = lambda: GW.fills.__setitem__(slice(None), [FILL])        # an order fills while another is being cancelled
reset(t, "--go")
paper.sync_fills(GW())                                                  # the 20:05 sync, in the new week's ledger
check("an order that fills during the cancels is the old week's: the new sleeve of that name holds nothing",
      paper.read(paper.FILLS) == [] and [f["exec_id"] for f in paper.read(t / "archive" / "weekX" / "fills.jsonl")] == ["e1"])

t = tree("commission late")
GW.fills = [{**FILL, "commission": None}]
reset(t, "--go")
GW.fills = [FILL]
paper.sync_fills(GW())
check("a fill archived before its commission came is not booked again when it comes", paper.read(paper.FILLS) == [], paper.read(paper.FILLS))

t = tree("first look the same day")
reset(t, "--go")
GW.rows.append({"ref": "tt-cand4-9999", "order_id": 9, "perm_id": 9, "symbol": "QQQ", "action": "BUY", "quantity": 1, "order_type": "LMT", "status": "Cancelled"})
for k, o in enumerate(GW.rows[:2]):
    o["perm_id"] = 100 + k
told = paper.events_since_last_look(GW(), "cand4", commit=False)
check("the old week's cancelled orders, which IBKR lists until midnight, are not told to the new sleeve of that name; an order in "
      "no ledger still is", len(told) == 1 and "tt-cand4-9999" in told[0], told)
reads, real_read = [], paper.read
paper.read = lambda q: (reads.append(Path(q).parent.name + "/" + Path(q).name), real_read(q))[1]
GW.rows += [{**GW.rows[0], "ref": f"tt-cand4-new{k}", "perm_id": 200 + k, "status": "Cancelled"} for k in range(40)]
told = paper.events_since_last_look(GW(), "cand4", commit=False)
paper.read = real_read
check("  and forty ended orders of its own cost no reading of the order ledgers", len(told) == 41 and not [r for r in reads if r.endswith("orders.jsonl") and "weekX" in r]
      and sum(r.endswith("/orders.jsonl") for r in reads) <= 2, (len(told), reads))
paper.append(paper.ORDERS, {"ref": GW.rows[1]["ref"], "sleeve": "cand4", "action": "BUY"})
told = paper.events_since_last_look(GW(), "cand4", commit=False)
check("  an order that is in the current ledger too (a carried sleeve's) is told", any(GW.rows[1]["ref"] in x for x in told), told)

for how, text in (("missing", None), ("no JSON", "{"), ("empty", "{}"), ("no start_cash", '{"cand4": {"model": "y"}}'), ("no model", '{"cand4": {"start_cash": 30000}}'),
                  ("start_cash 0", '{"cand4": {"model": "y", "start_cash": 0}}')):
    t = tree(f"bad new {how}")
    (t / "new.json").unlink() if text is None else (t / "new.json").write_text(text, encoding="utf-8")
    before = {p: p.read_bytes() for p in t.rglob("*") if p.is_file()}
    out = []
    for more in ((), ("--go",)):
        try:
            reset(t, *more)
            out.append("ran")
        except SystemExit as e:
            out.append("nothing was done" in str(e))
    check(f"--new {how}: refused in the plan and with --go, before anything is sent or moved", out == [True, True]
          and {p: p.read_bytes() for p in t.rglob("*") if p.is_file()} == before and [o["status"] for o in GW.rows] == ["Submitted"] * 2, out)

t = tree("held open")
real_sleep, naps = reset_week.time.sleep, []
f = open(t / "orders.jsonl", encoding="utf-8")                          # another process reads a ledger: Windows refuses its removal
reset_week.time.sleep = lambda s: (naps.append(s), f.close())
reset(t, "--go")
reset_week.time.sleep = real_sleep
check("a ledger another process holds for a moment is waited for", list(paper.sleeves()) == ["cand4", "base-30k"] and not (t / "orders.jsonl").exists()
      and (len(naps) == 1 or sys.platform != "win32"), naps)
t = tree("copy refused")
real_copy = reset_week.shutil.copy2
reset_week.shutil.copy2 = lambda a, b: (_ for _ in ()).throw(PermissionError("held")) if a.endswith("notes.json") else real_copy(a, b)
before = {p: p.read_bytes() for p in t.rglob("*") if p.is_file()}
try:
    reset(t, "--go")
    said = ""
except SystemExit as e:
    said = str(e)
reset_week.shutil.copy2 = real_copy
check("a copy that is refused leaves every ledger where it was, and --go can be run again", "nothing archived" in said
      and {p: p.read_bytes() for p in t.rglob("*") if p.is_file()} == before, said)
reset(t, "--go")
check("  and then runs", list(paper.sleeves()) == ["cand4", "base-30k"] and (t / "archive" / "weekX" / "notes.json").exists())

# ---------------------------------------------------------------- the last review of 22 Dec: refusals, a broken connection, the last write
real_now = paper._now
paper._now = lambda: datetime(2027, 1, 2, 9, 10, tzinfo=paper.ET)
t = tree("both lists")
before = files(t)
ends = [tried(t, "--carry", "cand4", *more)[0] for more in ((), ("--go",))]
check("a name in --carry and in --new: refused in the plan and with --go, before anything is sent", all("in --carry and in --new: ['cand4']" in e for e in ends)
      and files(t) == before and not GW.calls, ends)

for case, last_day, now, good in (("carry, its last day passed", "2026-12-24", (2027, 1, 2, 9, 10), False), ("carry, the evening of its last day", "2026-12-24", (2026, 12, 24, 17, 0), False),
                                  ("carry, the morning of its last day", "2026-12-24", (2026, 12, 24, 8, 0), True), ("carry, a day to come", "2027-01-29", (2027, 1, 2, 9, 10), True)):
    t = tree(case)
    paper.SLEEVES.write_text(json.dumps({k: {**m, "last_day": last_day} for k, m in OLD.items()}), encoding="utf-8")
    paper._now = lambda now=now: datetime(*now, tzinfo=paper.ET)
    before = files(t)
    plan, out = tried(t, "--carry", "base-30k")
    same = files(t) == before
    go, _ = tried(t, "--carry", "base-30k", "--go")
    check(f"--{case}: the plan prints it" + ("" if good else ", and it is refused before anything is sent"), f"carried: base-30k: last_day {last_day}" in out and same and (
        plan == go == "ran" and paper.sleeves()["base-30k"]["last_day"] == last_day if good
        else all("the last_day has passed" in e for e in (plan, go)) and files(t) == before and not GW.calls), (plan, go, out))
paper._now = lambda: datetime(2027, 1, 2, 9, 10, tzinfo=paper.ET)

t = tree("ended by itself")
GW.on_cancel = lambda: (GW.rows[1].update(status="Filled"), GW.fills.__setitem__(slice(None), [FILL]))         # cand4's order fills before its own cancel
end, out = tried(t, "--go")
check("an order that has ended when its cancel is sent does not stop the restart, and its fill is the old week's", end == "ran" and "had already ended" in out
      and paper.read(paper.FILLS) == [] and [f["exec_id"] for f in paper.read(t / "archive" / "weekX" / "fills.jsonl")] == ["e1"], (end, out))

for drop, n in ((("connect", 1), 0), (("orders", 1), 0), (("cancel", 2), 1), (("orders", 2), 2), (("executions", 2), 2)):
    t = tree(f"drop {drop[0]} {drop[1]}")
    before, GW.drop = files(t), drop
    end, out = tried(t, "--go")
    kept_all = files(t) == before
    GW.drop, GW.down = None, False
    again, _ = tried(t, "--go")
    check(f"the connection breaks at {drop[0]} {drop[1]}: nothing archived, said with status 1, and --go again finishes",
          end.startswith(f"nothing archived, {n} cancels sent, then GatewayError: 504") and end.endswith("rerun --go") and kept_all
          and "already ended" not in out and again == "ran" and list(paper.sleeves()) == ["cand4", "base-30k"], (end, out, again))
t = tree("drop in the plan")
GW.drop = ("connect", 1)
end, _ = tried(t)
check("  in the plan too", end.startswith("nothing archived, 0 cancels sent") and end.endswith("rerun"), end)


def refuse(method, *names):
    """Path.unlink, .replace or .write_text refused for these file names, as while another process holds the file."""
    real = getattr(Path, method)
    setattr(Path, method, lambda self, *a, **k: (_ for _ in ()).throw(PermissionError(13, "held", str(self))) if self.name in names else real(self, *a, **k))
    return lambda: setattr(Path, method, real)


lineup = lambda f: {k: (m["model"], m["start_cash"]) for k, m in json.loads(f.read_text(encoding="utf-8")).items()} if f.exists() else None
new = {"cand4": ("y", 30000.0), "base-30k": ("x", 30000.0)}
reset_week.time.sleep = lambda s: None
t = tree("a ledger held for good")
back = refuse("unlink", "looks.json")
end, _ = tried(t, "--go")
back()
a, fresh = t / "archive" / "weekX", t / "sleeves_new.json"
check("a ledger that can't be removed: the message names the file with the new sleeves, which is there", "looks.json can't be removed" in end and str(fresh) in end
      and "rename" in end and lineup(fresh) == new and {p.name for p in a.iterdir()} == {f.name for f in reset_week.LEDGERS}, end)
for f in reset_week.LEDGERS:                                            # by hand, as the message says
    f.unlink(missing_ok=True)
if fresh.exists():
    fresh.rename(paper.SLEEVES)
check("  and doing what it says gives the new week", lineup(paper.SLEEVES) == new and left(t) == [])

t = tree("the new file can't be written")
before, back = files(t), refuse("write_text", "sleeves_new.json", "sleeves.json")
end, _ = tried(t, "--go")
back()
check("a new sleeves file that can't be written stops before the first ledger is removed", "nothing archived" in end and end.endswith("rerun --go") and files(t) == before, end)
check("  and --go again finishes", tried(t, "--go")[0] == "ran" and lineup(paper.SLEEVES) == new and not (t / "sleeves_new.json").exists())

for case, more in (("sleeves.json held", ()), ("sleeves.json held, carry", ("--carry", "base-30k"))):
    t = tree(case)
    back = refuse("replace", "sleeves_new.json")
    end, _ = tried(t, *more, "--go")
    back()
    check(f"{case} for good: said, and the new sleeves are not lost", "sleeves_new.json, which has the new sleeves, can't take the place of sleeves.json" in end
          and lineup(t / "sleeves_new.json") == new and list(paper.sleeves()) == list(OLD), end)
t = tree("sleeves.json held for a moment")
back = refuse("replace", "sleeves_new.json")
reset_week.time.sleep = lambda s: back()
check("  and one that is held for a moment is waited for", tried(t, "--go")[0] == "ran" and lineup(paper.SLEEVES) == new and not (t / "sleeves_new.json").exists())
back()
reset_week.time.sleep, paper._now = real_sleep, real_now
print(f"reset_week_test.py: {'ALL OK' if all(ok) else 'FAILED'}")
sys.exit(0 if all(ok) else 1)
