"""The late pass (paper.late_pass, live.late_tick/late_due/late_job; Tue 8 Dec 2026) and act's IBKR text after a bare
refusal (trader.PaperWorld._ibkr_reasons). IBKR clears a day's completed orders at 00:00 ET, and an order that ends between
00:00 and the Gateway's 05:00 restart comes back as client 0 (the TWS Gateway Owner, 7-8 Dec), so an order that ended after a
sleeve's last look was never told. The pass stashes each such ending at 23:50 ET (client 10's orders, after a fill sync) and
08:40 ET (the client-0 rows), and the next state build tells it in the look's existing "ended {status}: {why}" form, once by
perm_id. Offline: temporary ledgers, fake gateways, tws.Gateway blocked; nothing under runs/ is written.

    python late_pass_test.py
"""
import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import tws  # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("late_pass_test: no broker")


tws.Gateway = _no_broker
import close_only as co  # noqa: E402
import live  # noqa: E402
import paper  # noqa: E402
import reset_week  # noqa: E402
import trader  # noqa: E402

co.V2 = True
trader._time.sleep = lambda s: None
ok = []


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {detail}" if detail and not good else ""))


TMP = Path(tempfile.mkdtemp())
paper.RUNS, paper.FILLS, paper.ORDERS = TMP, TMP / "fills.jsonl", TMP / "orders.jsonl"
paper.SLEEVES, paper.LOOKS, paper.NOTES, paper.SPLITS = TMP / "sleeves.json", TMP / "looks.json", TMP / "notes.json", TMP / "splits.jsonl"
paper.ARCHIVE, paper.LATE, paper.LATE_LOG = TMP / "archive", TMP / "late_endings.json", TMP / "late_pass.jsonl"
paper.DIVIDENDS = TMP / "dividends.jsonl"
_left = [n for n in dir(paper) if isinstance(getattr(paper, n), Path) and TMP not in getattr(paper, n).parents
         and getattr(paper, n) != TMP]
if _left:                                  # never go on with a ledger path outside the temporary folder (8 Dec)
    print(f"FAIL paper paths still outside the temporary folder: {_left}")
    sys.exit(1)
live.LIVE, live.DONE = TMP / "live", TMP / "live" / "done.json"
live.LIVE.mkdir()
LOGGED = []
live.log = LOGGED.append
SLEEVES = {"cand2": {"start_cash": 30000.0, "start": "2026-11-30T14:00:00+00:00", "model": "x"},
           "cand2-ml": {"start_cash": 30000.0, "start": "2026-11-30T14:00:00+00:00", "model": "x"}}
CLOCK = [datetime(2026, 12, 4, 23, 50, tzinfo=paper.ET)]
paper._now = lambda: CLOCK[0]
paper.now_iso = lambda: CLOCK[0].astimezone(timezone.utc).isoformat(timespec="seconds")
EXPIRED = "Expired (5)"
R201 = ("201: Order rejected - reason:Your account has a minimum of 15 orders working on either the buy or sell side for "
        "this particular contract.")


def O(ref, status, perm, qty=10, sym="X", act="BUY", typ="LMT", **k):
    return {"ref": ref, "perm_id": perm, "order_id": perm % 10000 if perm else 0, "symbol": sym, "action": act,
            "quantity": qty, "order_type": typ, "status": status, "messages": [], **k}


class GW:
    def __init__(self, rows=(), execs=(), unbound=None):
        self.rows, self.execs = [dict(r) for r in rows], list(execs)
        self.unbound = unbound
        self.orders_reads, self.calls = 0, []

    def executions(self, days=7):
        self.calls.append("executions")
        return list(self.execs)

    def orders(self):
        self.orders_reads += 1
        self.calls.append("orders")
        return [dict(r) for r in self.rows]

    def unbound_orders(self, prefix):
        assert prefix == "tt-"
        self.calls.append("unbound")
        return [dict(r) for r in (self.unbound or [])]


def fresh(clock):
    for f in (paper.FILLS, paper.ORDERS, paper.NOTES, paper.LOOKS, paper.LATE, paper.LATE_LOG):
        if f.exists():
            f.unlink()
    paper.SLEEVES.write_text(json.dumps(SLEEVES))
    CLOCK[0] = clock


def placed(ref, status="Submitted", sym="X"):
    """The ledger row act's paper.place writes for an order this desk sent (its answer: `status`)."""
    paper.append(paper.ORDERS, {"time": paper.now_iso(), "sleeve": paper.sleeve_of(ref), "ref": ref, "symbol": sym,
                                "action": "BUY", "quantity": 10, "order_type": "LMT", "tif": "DAY",
                                "result": {"status": status}})


def stash():
    return json.loads(paper.LATE.read_text()) if paper.LATE.exists() else {}


def log_rows():
    return [json.loads(x) for x in paper.LATE_LOG.read_text().splitlines() if x.strip()] if paper.LATE_LOG.exists() else []


# ================================================================ the line: the look's own form, unchanged
o = O("tt-cand2-aa01", "Cancelled", 101, completed_status=EXPIRED)
old = lambda o: (f"{o['ref']} {o['action']} {o['quantity']:g} {o['symbol']} {o['order_type']} ended {o.get('status')}: "
                 + str(o.get("completed_status") or "; ".join(o.get("messages", []) or []) or o.get("status")))
cases = [o, O("tt-cand2-aa02", "Inactive", 102, messages=[R201]), O("tt-cand2-aa03", "ApiCancelled", 103),
         O("tt-cand2-aa04", "Cancelled", 104, qty=7.5, messages=["a", "b"]),
         O("tt-cand2-aa05", "Inactive", 105, completed_status="Rejected", messages=[R201])]   # both: the completed status
check("ended_line is the look's line as before (8b25a752's f-string), for each why", all(paper.ended_line(c) == old(c) for c in cases),
      [paper.ended_line(c) for c in cases])

# ================================================================ the evening pass, Friday 4 Dec 23:50 ET
fresh(datetime(2026, 12, 4, 23, 50, tzinfo=paper.ET))
rows = [
    O("tt-cand2-0001", "Cancelled", 1001, completed_status=EXPIRED, completed_time="20261204 16:00:01 US/Eastern"),   # DAY expired
    O("tt-cand2-0002", "Cancelled", 1002, qty=100, filled=40, completed_status=EXPIRED, tif="DAY"),   # 40 of 100 filled, expired
    O("tt-cand2-0003", "Cancelled", 1003, completed_status=EXPIRED, outside_rth=True,
      completed_time="20261204 20:31:05 US/Eastern"),                                                  # outside_hours, 20:31
    O("tt-cand2-0004", "Inactive", 1004, messages=[R201]),                                             # IBKR's refusal after the answer
    O("tt-cand2-0005", "Filled", 1005),                                                                # a fill: no ending line
    O("tt-cand2-0006", "Submitted", 1006),                                                             # still working (GTC)
    O("tt-cand2-ml-0007", "ApiCancelled", 1007),                                                       # another sleeve
    O("tt-gone-0008", "Cancelled", 1008),                                                              # not a sleeve now
    O("tt-cand2-0009", "Cancelled", None),                                                             # no perm_id
    O("tt-cand2-0010", "Cancelled", 1010, completed_status=EXPIRED),                                   # told at a look already
    O("zz-other-0011", "Cancelled", 1011),                                                             # not ours
    O("tt-cand2-0012", "Cancelled", 1012, completed_status="Rejected by System: 15 orders"),           # refused when sent
    O("tt-cand2-0013", "Cancelled", 1013),                                                             # not in this ledger
]
for ref in ("tt-cand2-0001", "tt-cand2-0002", "tt-cand2-0003", "tt-cand2-0004", "tt-cand2-0005", "tt-cand2-0006",
            "tt-cand2-ml-0007", "tt-gone-0008", "tt-cand2-0009", "tt-cand2-0010"):
    placed(ref, "PreSubmitted")
placed("tt-cand2-0012", "Inactive")          # act's own note told this refusal at the look that sent it
paper._write_json(paper.LOOKS, {"cand2": {"reported_exec": [], "reported_orders": ["1010"]}})
ex = {"exec_id": "e1", "time": "20261204 15:59:40 US/Eastern", "symbol": "X", "side": "BOT", "shares": 40, "price": 100.0,
      "ref": "tt-cand2-0002", "commission": 1.0, "client_id": 10}
gw = GW(rows, [ex])
r1 = paper.late_pass(gw, "evening")
s = stash()
want = {"cand2": ["1001", "1002", "1003", "1004"], "cand2-ml": ["1007"]}
check("evening: each sleeve's ended orders not yet told are stashed (expired DAY, partly filled then expired, outside_hours "
      "ended 20:31, IBKR's later refusal); fills, working orders, a sleeve not in sleeves.json, refs not in this ledger, a "
      "refusal act already told, no perm_id and told ones are not",
      {k: [e["perm_id"] for e in v] for k, v in s.items()} == want, s)
check("evening: each stashed line is the look's own line for that order",
      [e["line"] for e in s["cand2"]] == [paper.ended_line(o) for o in rows[:4]]
      and s["cand2"][1]["line"] == "tt-cand2-0002 BUY 100 X LMT ended Cancelled: Expired (5)"
      and s["cand2"][3]["line"] == f"tt-cand2-0004 BUY 10 X LMT ended Inactive: {R201}", [e["line"] for e in s["cand2"]])
check("evening: the stash keeps IBKR's completed status and time, the read time, the pass and client 10",
      s["cand2"][2]["completed_time"] == "20261204 20:31:05 US/Eastern" and s["cand2"][2]["completed_status"] == EXPIRED
      and s["cand2"][2]["read_at"] == "2026-12-05T04:50:00+00:00" and {e["pass"] for e in s["cand2"]} == {"evening"}
      and {e["client"] for e in s["cand2"]} == {10}, s["cand2"][2])
book = [json.loads(x) for x in paper.FILLS.read_text().splitlines() if x.strip()]
check("evening: the fills are synced first (client 10's executions read and booked before its orders are read)",
      r1["fills_booked"] == 1 and [b["exec_id"] for b in book] == ["e1"]
      and gw.calls.index("executions") < gw.calls.index("orders"), (r1, book, gw.calls))
check("evening: the pass's log row counts what it read and did",
      log_rows() == [r1] and r1["rows"] == 13 and r1["stashed"] == {"cand2": 4, "cand2-ml": 1} and r1["already_told"] == 1
      and r1["no_perm_id"] == 1 and r1["not_a_sleeve"] == 1 and r1["not_in_ledger"] == 2 and r1["refused_when_sent"] == 1
      and r1["pass"] == "evening", r1)
r2 = paper.late_pass(gw, "evening")
check("evening: a second pass stashes nothing again", stash() == s and r2["stashed"] == {} and r2["already_stashed"] == 5, r2)

# ================================================================ Monday 7 Dec 09:00: the next look tells them once
CLOCK[0] = datetime(2026, 12, 7, 9, 0, tzinfo=paper.ET)
gw_mon = GW([])                                          # IBKR cleared Friday's completed orders at 00:00 ET
ev = paper.events_since_last_look(gw_mon, "cand2", commit=False)
check("a dry state build (commit False) shows the lines and changes neither file",
      ev[1:] == [e["line"] for e in s["cand2"]] and stash() == s
      and json.loads(paper.LOOKS.read_text())["cand2"]["reported_orders"] == ["1010"], ev)
ev = paper.events_since_last_look(gw_mon, "cand2")
check("Monday 09:00: a Friday ending is told at the next look, after the fills, in the look's own form",
      ev == ["filled BUY 40 X @ 100.00 (commission $1.00) [tt-cand2-0002]"] + [e["line"] for e in s["cand2"]], ev)
lk = json.loads(paper.LOOKS.read_text())
check("told: looks.json has the perm_ids and the sleeve's stash is emptied; another sleeve's stash stays",
      lk["cand2"]["reported_orders"] == ["1010", "1001", "1002", "1003", "1004"] and "cand2" not in stash()
      and [e["perm_id"] for e in stash()["cand2-ml"]] == ["1007"], (lk, stash()))
check("no ending is told twice: the next look says nothing new", paper.events_since_last_look(gw_mon, "cand2") == [])
r3 = paper.late_pass(GW(rows[:4]), "evening")
check("a later pass does not stash again what a look has told", r3["stashed"] == {} and r3["already_told"] == 4, r3)

# a weekly reset on a Sunday before 23:50 (runs/archive/week7: Sun 29 Nov 19:35 ET): reset_week cancels the old week's orders
# on client 10 and archives orders.jsonl, so the restarted sleeve's fresh ledger has none of those refs
fresh(datetime(2026, 12, 6, 23, 50, tzinfo=paper.ET))
placed("tt-cand2-new1")
rr = paper.late_pass(GW([O("tt-cand2-old1", "Cancelled", 9001, completed_status="Cancelled by Trader")]), "evening")
check("a Sunday pass after a weekly reset does not tell a restarted sleeve the old week's cancels (refs not in its ledger)",
      stash() == {} and rr["not_in_ledger"] == 1 and rr["stashed"] == {}, rr)

# a held close_only exit: its placement row has no answer (it went to the broker later, when its entry filled); its later
# ending is told like any other
fresh(datetime(2026, 12, 8, 23, 50, tzinfo=paper.ET))
paper.append(paper.ORDERS, {"time": paper.now_iso(), "sleeve": "cand2", "ref": "tt-cand2-held1", "symbol": "X", "action": "SELL",
                            "quantity": 10, "order_type": "STP", "aux": 90.0, "tif": "GTC", "close_only": True,
                            "held": {"after": {"tt-cand2-ent1": 0.0}, "left": 10.0, "had": 0.0}})
rh = paper.late_pass(GW([O("tt-cand2-held1", "Cancelled", 6060, act="SELL", typ="STP", completed_status="Cancelled by Trader")]),
                     "evening")
check("a released held exit that ended is stashed (a held row is not a refusal when sent)",
      [e["perm_id"] for e in stash().get("cand2", [])] == ["6060"] and rh["refused_when_sent"] == 0, rh)

# the same order both stashed and still listed (a pass and a look before 00:00): told once
fresh(datetime(2026, 12, 8, 23, 50, tzinfo=paper.ET))
placed("tt-cand2-0020")
both = O("tt-cand2-0020", "Cancelled", 2020, completed_status=EXPIRED)
paper.late_pass(GW([both]), "evening")
ev = paper.events_since_last_look(GW([both, O("tt-cand2-0021", "Cancelled", 2021, completed_status=EXPIRED)]), "cand2")
check("an ending both stashed and listed by the look's own read is told once, the stashed line first",
      ev == [paper.ended_line(both), paper.ended_line(O("tt-cand2-0021", "Cancelled", 2021, completed_status=EXPIRED))], ev)

# ================================================================ the morning pass: client-0 rows after the 05:00 restart
fresh(datetime(2026, 12, 8, 8, 40, tzinfo=paper.ET))
placed("tt-cand2-0030")
placed("tt-cand2-0032")
unb = [O("tt-cand2-0030", "Cancelled", 3030, completed_status="Cancelled by Trader", client_id=0, order_id=0,
         completed_time="20261208 02:00:11 US/Eastern"),
       O("tt-cand2-0031", "Cancelled", 3031, client_id=0, order_id=0),        # tt- but never placed by this desk
       O("tt-cand2-0032", "Filled", 3032, client_id=0, order_id=0)]
gw = GW([O("tt-cand2-0033", "Cancelled", 3033)], unbound=unb)
r = paper.late_pass(gw, "morning")
s = stash()
check("morning: an ending at 02:00 ET (client 0 after the restart) is stashed with client 0; a tt- ref this desk never "
      "placed and a fill are not; client 10's orders are not read and no fills are synced",
      [e["perm_id"] for e in s.get("cand2", [])] == ["3030"] and s["cand2"][0]["client"] == 0 and s["cand2"][0]["pass"] == "morning"
      and s["cand2"][0]["line"] == "tt-cand2-0030 BUY 10 X LMT ended Cancelled: Cancelled by Trader"
      and gw.orders_reads == 0 and r["fills_booked"] is None and not paper.FILLS.exists(), (r, s))
CLOCK[0] = datetime(2026, 12, 8, 9, 0, tzinfo=paper.ET)
ev = paper.events_since_last_look(GW([]), "cand2")
check("09:00: the 02:00 ending is told once", ev == ["tt-cand2-0030 BUY 10 X LMT ended Cancelled: Cancelled by Trader"]
      and paper.events_since_last_look(GW([]), "cand2") == [], ev)
gw = GW([O("tt-cand2-0030", "Cancelled", 3030)], unbound=unb)
n_log = len(log_rows())
try:
    paper.late_pass(gw, "noon")
    bad_kind = False
except ValueError:
    bad_kind = True
check("an unknown pass kind raises before reading anything", bad_kind and gw.calls == [] and len(log_rows()) == n_log,
      gw.calls)

# a refused write of the emptied stash (Windows refusing an in-place write) after looks.json has the perm_ids: the look's
# events are still returned, and the stash left in place is never told again (the review of 8 Dec)
fresh(datetime(2026, 12, 8, 23, 50, tzinfo=paper.ET))
placed("tt-cand2-0050")
paper.late_pass(GW([O("tt-cand2-0050", "Cancelled", 5050, completed_status=EXPIRED)]), "evening")
real_write = paper._write_json


def refuse_late(path, obj, **kw):
    if Path(path) == paper.LATE:
        raise OSError(22, "Invalid argument")
    return real_write(path, obj, **kw)


paper._write_json = refuse_late
try:
    ev = paper.events_since_last_look(GW([]), "cand2")
    raised = None
except OSError as e:
    ev, raised = None, e
paper._write_json = real_write
left = stash()
ev2 = paper.events_since_last_look(GW([]), "cand2")
check("a refused stash write after looks.json: the line is still told now, never again, and the stash empties next time",
      raised is None and ev == ["tt-cand2-0050 BUY 10 X LMT ended Cancelled: Expired (5)"] and "cand2" in left and ev2 == []
      and "cand2" not in stash(), (raised, ev, ev2, stash()))

# ================================================================ when the jobs run (live.late_due)
D = lambda y, m, d, hh, mm, ss=0: datetime(y, m, d, hh, mm, ss, tzinfo=live.ET)
due = {
    "Fri 4 Dec 23:50 late": live.late_due("late", D(2026, 12, 4, 23, 50)),
    "Sat 5 Dec 23:50 late": live.late_due("late", D(2026, 12, 5, 23, 50)),
    "Sun 6 Dec 23:50 late": live.late_due("late", D(2026, 12, 6, 23, 50)),
    "Mon 7 Dec 23:55:59 late": live.late_due("late", D(2026, 12, 7, 23, 55, 59)),
    "Mon 7 Dec 23:56 late": live.late_due("late", D(2026, 12, 7, 23, 56)),
    "Mon 7 Dec 23:49:59 late": live.late_due("late", D(2026, 12, 7, 23, 49, 59)),
    "Thu 26 Nov 23:50 late (holiday, Friday trades)": live.late_due("late", D(2026, 11, 26, 23, 50)),
    "Thu 24 Dec 23:50 late (half day; 25 Dec a holiday)": live.late_due("late", D(2026, 12, 24, 23, 50)),
    "Fri 25 Dec 23:50 late (holiday before a Saturday)": live.late_due("late", D(2026, 12, 25, 23, 50)),
    "Sat 5 Dec 08:40 early": live.late_due("early", D(2026, 12, 5, 8, 40)),
    "Sun 6 Dec 08:40 early": live.late_due("early", D(2026, 12, 6, 8, 40)),
    "Mon 7 Dec 08:40 early": live.late_due("early", D(2026, 12, 7, 8, 40)),
    "Mon 7 Dec 08:55 early": live.late_due("early", D(2026, 12, 7, 8, 55)),
    "Mon 7 Dec 09:24:59 early": live.late_due("early", D(2026, 12, 7, 9, 24, 59)),
    "Mon 7 Dec 09:25 early": live.late_due("early", D(2026, 12, 7, 9, 25)),
    "Mon 7 Dec 08:39:59 early": live.late_due("early", D(2026, 12, 7, 8, 39, 59)),
    "Mon 7 Dec 05:00 early": live.late_due("early", D(2026, 12, 7, 5, 0)),
}
want = {k: k.split(" late")[0] not in ("Sat 5 Dec 23:50", "Mon 7 Dec 23:56", "Mon 7 Dec 23:49:59", "Fri 25 Dec 23:50")
        for k in due if " late" in k}
want.update({k: k.split(" early")[0] not in ("Sun 6 Dec 08:40", "Mon 7 Dec 09:25", "Mon 7 Dec 08:39:59", "Mon 7 Dec 05:00")
             for k in due if " early" in k})
check("late runs 23:50-23:56 on an evening when that day or the next is a trading day (Sunday yes, Saturday no); early runs "
      "08:40-09:25 on a day that is or follows a trading day (Saturday yes, Sunday no); never near 04:55-05:15",
      due == want, {k: v for k, v in due.items() if v != want[k]})
check("the evening window ends before 00:00 ET; the morning one within the 09:00 look's own window; neither in 04:55-05:15",
      live.LATE_JOBS["late"][2] <= live.dtime(23, 57)
      and live.LATE_JOBS["early"][2] <= (datetime.combine(D(2026, 12, 7, 9, 0).date(), live.dtime(9, 0)) + live.WINDOW).time()
      and live.LATE_JOBS["early"][1] >= live.dtime(5, 15))

# ================================================================ the loop's tick (live.late_tick): once, retried, done
runs = []
live_late_job = live.late_job
live.late_job = lambda kind: runs.append(kind) or (_ for _ in ()).throw(RuntimeError("link down")) if FAIL[0] else runs.append(kind)
FAIL = [True]
done, tried = set(), {}
live.late_tick(D(2026, 12, 4, 23, 50), done, tried)
live.late_tick(D(2026, 12, 4, 23, 51), done, tried)
check("a failed try is logged and not marked done; the next try waits 2 minutes", runs == ["evening"] and not done
      and any("late FAILED" in x for x in LOGGED), (runs, done))
FAIL[0] = False
live.late_tick(D(2026, 12, 4, 23, 52), done, tried)
live.late_tick(D(2026, 12, 4, 23, 54, 30), done, tried)
check("the retry after 2 minutes succeeds and is marked done; no third run", runs == ["evening", "evening"]
      and done == {("2026-12-04", "late")} and json.loads(live.DONE.read_text()) == [["2026-12-04", "late"]], (runs, done))
live.late_tick(D(2026, 12, 5, 8, 41), done, tried)
live.late_tick(D(2026, 12, 5, 23, 50), done, tried)
live.late_tick(D(2026, 12, 6, 8, 40), done, tried)
live.late_tick(D(2026, 12, 6, 23, 50), done, tried)
check("Saturday morning runs, Saturday evening and Sunday morning do not, Sunday evening runs",
      runs == ["evening", "evening", "morning", "evening"], runs)
LOGGED.clear()
live.late_tick(D(2026, 12, 7, 8, 30), done, tried)       # the loop sees Monday's window ahead...
live.late_tick(D(2026, 12, 7, 9, 26), done, tried)       # ...then was busy through all of it
live.late_tick(D(2026, 12, 7, 9, 40), done, tried)
live.late_tick(D(2026, 12, 6, 9, 26), done, tried)       # a Sunday: no morning pass due, nothing to say
check("a window this process saw open that passes without a run is logged once, and only on a day the job is due",
      runs == ["evening", "evening", "morning", "evening"]
      and LOGGED == ["late pass (morning) not run in its window (to 09:25 ET): its endings wait for the next pass"], LOGGED)
LOGGED.clear()
live.late_tick(D(2026, 12, 8, 16, 30), done, {})         # a restart after the window (a merge after the 16:15 record)
check("a loop started after a window says nothing about it", LOGGED == [] and runs == ["evening", "evening", "morning",
                                                                                         "evening"], LOGGED)
live.late_job = live_late_job

# ================================================================ live.late_job on a fake connection
class Ctx:
    def __init__(self, gw):
        self.gw = gw

    def __enter__(self):
        return self.gw

    def __exit__(self, *a):
        return False


class OldGW:
    """A client of the tws framework before a1a4c97: no unbound_orders."""
    calls = []

    def executions(self, days=7):
        OldGW.calls.append("executions")
        return []

    def orders(self):
        OldGW.calls.append("orders")
        return []


fresh(datetime(2026, 12, 8, 8, 40, tzinfo=paper.ET))
live.gateway = lambda: Ctx(OldGW())
LOGGED.clear()
live.late_job("morning")
check("morning on a tws without unbound_orders: logged as skipped, nothing read or written",
      LOGGED == ["late pass (morning) skipped: this process's tws has no unbound_orders"] and OldGW.calls == []
      and not paper.LATE_LOG.exists() and not paper.LATE.exists() and not paper.FILLS.exists(), (LOGGED, OldGW.calls))
placed("tt-cand2-0040")
live.gateway = lambda: Ctx(GW([], unbound=[O("tt-cand2-0040", "Cancelled", 4040, client_id=0, order_id=0)]))
LOGGED.clear()
live.late_job("morning")
check("late_job logs what it stashed", LOGGED == ["late pass (morning): 1 orders read, 1 endings stashed for the next look "
                                                  "(cand2 1)"], LOGGED)
CLOCK[0] = datetime(2026, 12, 8, 23, 50, tzinfo=paper.ET)
live.gateway = lambda: Ctx(GW([], []))
LOGGED.clear()
live.late_job("evening")
check("an evening with nothing to stash says so, with the fills booked", LOGGED == ["late pass (evening): 0 orders read, 0 "
                                                                                    "endings stashed for the next look; 0 new fills booked"], LOGGED)
carry = TMP / "carry" / "late_endings.json"
carry.parent.mkdir()
carry.write_text(json.dumps({"cand2": [{"perm_id": "1"}], "base-30k": [{"perm_id": "2"}]}))
reset_week.carry_rows(carry, {"base-30k"})
check("reset_week archives the stash with the ledgers and keeps only the carried sleeves' entries, as for notes.json",
      reset_week.RUNS / "late_endings.json" in reset_week.LEDGERS
      and json.loads(carry.read_text()) == {"base-30k": [{"perm_id": "2"}]}, carry.read_text())

# ================================================================ act: IBKR's text after a bare refusal
class PlaceGW:
    """A fake client 10 for act: place answers each symbol with answers[symbol] (default Submitted); orders() lists, by
    ref, the row IBKR filled in later (rows[symbol]), after another sleeve's order."""
    def __init__(self, answers, rows=None, fail=False):
        self.answers, self.rows, self.fail, self.placed, self.reads = answers, rows or {}, fail, {}, 0

    def executions(self, days=7):
        return []

    def quotes(self, syms):
        return [{"symbol": s, "last": 100.0, "bid": 99.9, "ask": 100.1, "close": 100.0} for s in syms]

    def place(self, symbol, action, quantity, order_type, limit=None, aux=None, tif="DAY", ref=None, **f):
        self.placed[symbol] = ref
        return dict(self.answers.get(symbol, {"status": "Submitted", "messages": []}), ref=ref)

    def orders(self):
        self.reads += 1
        if self.fail:
            raise RuntimeError("504 not connected")
        out = [dict(row, ref=self.placed[sym]) for sym, row in self.rows.items() if sym in self.placed]
        return [{"ref": "tt-cand2-ml-other", "status": "Inactive", "messages": ["201: someone else's"]}] + out


SLEEPS = []


def act_notes(answers, rows=None, fail=False, syms=("X",)):
    fresh(datetime(2026, 12, 8, 10, 0, tzinfo=paper.ET))
    gw = PlaceGW(answers, rows, fail)
    w = trader.PaperWorld.__new__(trader.PaperWorld)
    w.gw, w.sleeve, w.paper, w.dry_run, w.log = gw, "cand2", paper, False, None
    w.MAX_GROSS, w.SHOCK_CAP, w.TEXT = None, None, "B"
    SLEEPS.clear()
    trader._time.sleep = SLEEPS.append
    try:
        w.act({"place": [{"symbol": s, "action": "BUY", "quantity": 10, "type": "MKT", "tif": "DAY"} for s in syms],
               "cancel": []})
    finally:
        trader._time.sleep = lambda s: None
    return [n for n in w.act_notes if n.startswith("BUY 10 ")], gw


BARE = {"status": "Inactive", "messages": []}
n, gw = act_notes({"X": BARE}, {"X": {"status": "Inactive", "messages": [R201]}})
check("act: a bare Inactive gets IBKR's coded text, verbatim, from one read after a 1 s wait",
      n == [f"BUY 10 X MKT: Inactive {R201}"] and gw.reads == 1 and SLEEPS == [1], (n, SLEEPS))
REJ = "Order price is outside the price band of 5.88% from the current market price"
n, gw = act_notes({"X": BARE}, {"X": {"status": "Inactive", "messages": [REJ]}})
check("act: IBKR's own uncoded rejectReason is printed too (orders() rows carry only IBKR's text)",
      n == [f"BUY 10 X MKT: Inactive {REJ}"], n)
n, gw = act_notes({"X": BARE}, {"X": {"status": "Inactive", "messages": [], "completed_status": "Rejected"}})
check("act: no message: IBKR's completed status", n == ["BUY 10 X MKT: Inactive Rejected"], n)
n, gw = act_notes({"X": BARE}, {"X": {"status": "Inactive", "messages": [R201], "completed_status": "Rejected"}})
check("act: messages and a completed status: the messages, as a refusal with text had",
      n == [f"BUY 10 X MKT: Inactive {R201}"], n)
n, gw = act_notes({"X": BARE}, {"X": {"status": "Inactive", "messages": []}})
check("act: no text yet: the note stays as it was", n == ["BUY 10 X MKT: Inactive"], n)
n, gw = act_notes({"X": BARE}, fail=True)
check("act: a failed read leaves the note as it was and costs nothing else", n == ["BUY 10 X MKT: Inactive"] and gw.reads == 1, n)
n, gw = act_notes({"X": {"status": "Inactive", "messages": ["202: other"]}}, {"X": {"status": "Inactive", "messages": [R201]}})
check("act: a refusal that already had text is unchanged, and no read or wait is made",
      n == ["BUY 10 X MKT: Inactive 202: other"] and gw.reads == 0 and SLEEPS == [], n)
n, gw = act_notes({}, {"X": {"status": "Submitted", "messages": [R201]}})
check("act: an accepted order is not a refusal: no read", not any("201" in x for x in n) and gw.reads == 0, n)
n, gw = act_notes({"A": BARE, "C": {"status": "Cancelled", "messages": []}, "D": {"status": "ApiCancelled", "messages": []},
                   "E": {"status": "Inactive", "messages": ["399: kept"]}},
                  {"A": {"status": "Inactive", "messages": [R201]}, "B": {"status": "Submitted", "messages": ["399: no"]},
                   "C": {"status": "Cancelled", "messages": [], "completed_status": "Rejected by System"},
                   "D": {"status": "ApiCancelled", "messages": ["202: Order Canceled - reason:"]},
                   "E": {"status": "Inactive", "messages": ["201: not this"]}},
                  syms=("A", "B", "C", "D", "E"))
check("act: several refusals in one submit, between accepted orders: one read, each note its own order's text, in place "
      "(bare Inactive, Cancelled and ApiCancelled; a refusal with text and an accepted order untouched)",
      n[:4] == [f"BUY 10 A MKT: Inactive {R201}", "BUY 10 C MKT: Cancelled Rejected by System",
                "BUY 10 D MKT: ApiCancelled 202: Order Canceled - reason:", "BUY 10 E MKT: Inactive 399: kept"]
      and not any(x.startswith("BUY 10 B MKT:") and "399" in x for x in n) and gw.reads == 1, n)

print(f"\n{sum(ok)}/{len(ok)} passed")
sys.exit(0 if all(ok) else 1)
