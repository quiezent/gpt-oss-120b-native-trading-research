"""The close_only check's own cancel, said by what cancel() returned (paper.cancel_said; the Trading Model Researcher's
words, Mon 7 Dec 2026). Before, every cancel without an error said "it is working until the broker confirms it", false
for all 77 of the check's cancels from 30 Nov to 7 Dec (each came back Cancelled 202). (d), built Tue 8 Dec: when cancel()
returned an error the note says "so the check tried to cancel ...; the cancel failed (...)", never "a cancel was sent"
(paper.cancel_note: the why and the outcome chosen together). The real paper.close_only_check
and trader.PaperWorld.act on temporary ledger files and a fake client-10 gateway; offline, nothing under runs/ is written.

    python cancel_note_test.py
"""
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import tws  # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("cancel_note_test: no broker")


tws.Gateway = _no_broker
import close_only as co  # noqa: E402
import paper  # noqa: E402
import trader  # noqa: E402

co.V2 = True
trader._time.sleep = lambda s: None
ok = []
OLD = "working until the broker confirms it"
GW_NOTE = "Cancel not confirmed within 30s; check orders()"


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {detail}" if detail and not good else ""))


# ================================================================ the clause alone
cs = paper.cancel_said
check("(a) Cancelled and ApiCancelled: 'the broker reported it cancelled'",
      cs({"result": {"status": "Cancelled", "messages": ["202: Order Canceled - reason:"]}}) == "; the broker reported it cancelled"
      and cs({"result": {"status": "ApiCancelled"}}) == "; the broker reported it cancelled")
check("(b) Filled and Inactive: IBKR's own word, 'not cancelled'",
      cs({"result": {"status": "Filled"}}) == "; the broker reported it Filled, not cancelled"
      and cs({"result": {"status": "Inactive"}}) == "; the broker reported it Inactive, not cancelled")
c_open = [cs({"result": {"status": s, "messages": [GW_NOTE]}}) for s in ("Submitted", "PreSubmitted", "PendingCancel",
                                                                          "Unknown", None)]
check("(c) any other status (a timeout, an error with no final status, no result): not confirmed when the check stopped "
      "waiting; the Gateway's own note is not printed",
      set(c_open) == {"; the broker had not confirmed the cancel when the check stopped waiting"}
      and cs({}) == c_open[0] and cs({"result": None}) == c_open[0] and not any("orders()" in x for x in c_open), c_open)
check("(a) IBKR's '202: Order Canceled' with no final status (a link drop just after it): the broker reported it cancelled",
      cs({"result": {"status": "PendingCancel", "messages": ["202: Order Canceled - reason:", GW_NOTE]}})
      == "; the broker reported it cancelled"
      and cs({"result": {"status": "Submitted", "messages": ["10148: cannot cancel", GW_NOTE]}}) == c_open[0])
check("(c) a message that only begins with the digits 202 (IBKR's raw rejectReason or warningText, a date, code 2020) is not a "
      "202: the broker had not confirmed the cancel",
      all(cs({"result": {"status": "PendingCancel", "messages": [m, GW_NOTE]}}) == c_open[0]
          for m in ("2020: some other notice", "2026-12-07 09:31:02 order held", "202 Order Canceled", "2021:x")))
cn = paper.cancel_note
WHY, WHAT = "your position in X was +0 at the check", "tt-cand2-0001 SELL 100 X STP"
ERR = "GatewayError: Ref 'x' is not an open order of client trader-training"
check("(d) an error, whatever the result: 'so the check tried to cancel {ref} {desc}; the cancel failed ({error})' "
      "(the Researcher's words, 7 Dec)",
      cn(WHY, WHAT, {"error": ERR, "result": {"status": "Cancelled"}})
      == f"{WHY}, so the check tried to cancel {WHAT}; the cancel failed ({ERR})"
      and cn(WHY, WHAT, {"error": ERR}) == f"{WHY}, so the check tried to cancel {WHAT}; the cancel failed ({ERR})")
check("(d) on a why that names the order: 'so the check tried to cancel it; the cancel failed ({error})'",
      cn("your position in X was -100 at the check; tt-cand2-0001 BUY 200 X STP could not be reduced to 100 (refused)", "it",
         {"error": ERR}) == "your position in X was -100 at the check; tt-cand2-0001 BUY 200 X STP could not be reduced to 100 "
                            f"(refused), so the check tried to cancel it; the cancel failed ({ERR})")
check("(d) never says 'a cancel was sent', 'cancel failed:' or 'nothing reached the broker'",
      not any(x in cn(WHY, w, {"error": ERR}) for w in (WHAT, "it")
              for x in ("a cancel was sent", "cancel failed:", "nothing reached", OLD)))
check("(a)-(c) through cancel_note: '{why}, so a cancel was sent for {what}' and the clause, as merged on 7 Dec",
      all(cn(WHY, w, {"result": {"status": st}}) == f"{WHY}, so a cancel was sent for {w}" + cs({"result": {"status": st}})
          for w in (WHAT, "it") for st in ("Cancelled", "ApiCancelled", "Filled", "Inactive", "Submitted", None))
      and cn(WHY, WHAT, {"result": {"status": "Cancelled"}}) == f"{WHY}, so a cancel was sent for {WHAT}; the broker reported it "
                                                               "cancelled")
check("no clause says the old words", not any(OLD in x for x in [cs({"result": {"status": s}}) for s in
                                                                    ("Cancelled", "ApiCancelled", "Filled", "Inactive", "Submitted")]))

# ================================================================ the check, on a temporary ledger and a fake client 10
TMP = Path(tempfile.mkdtemp())
paper.RUNS, paper.FILLS, paper.ORDERS = TMP, TMP / "fills.jsonl", TMP / "orders.jsonl"
paper.SLEEVES, paper.LOOKS, paper.NOTES, paper.SPLITS = TMP / "sleeves.json", TMP / "looks.json", TMP / "notes.json", TMP / "splits.jsonl"
paper.ARCHIVE = TMP / "archive"
paper.LATE, paper.LATE_LOG, paper.DIVIDENDS = TMP / "late_endings.json", TMP / "late_pass.jsonl", TMP / "dividends.jsonl"
_left = [n for n in dir(paper) if isinstance(getattr(paper, n), Path) and TMP not in getattr(paper, n).parents
         and getattr(paper, n) != TMP]
if _left:                                  # never go on with a ledger path outside the temporary folder (8 Dec)
    print(f"FAIL paper paths still outside the temporary folder: {_left}")
    sys.exit(1)
paper.SLEEVES.write_text(json.dumps({"cand2": {"start_cash": 90000.0, "start": "2026-11-16T11:00:00+00:00", "model": "x"}}))
CLOCK = [datetime(2026, 11, 23, 10, 0, tzinfo=paper.ET)]
paper._now = lambda: CLOCK[0]
paper.now_iso = lambda: CLOCK[0].astimezone(timezone.utc).isoformat(timespec="seconds")
N = [0]


def ex(sym, side, qty, ref, px=100.0):
    N[0] += 1
    return {"exec_id": f"e{N[0]}", "time": "20261123 10:00:00 US/Eastern", "symbol": sym, "side": side, "shares": qty,
            "price": px, "ref": ref, "commission": 1.0, "client_id": 10}


class GW:
    """A fake client 10. cancel_as: what cancel() returns ("Cancelled" as IBKR confirms it in the call, as on every one
    of the 77; a status that is not finished, with the Gateway's own note, as after a timeout; "raise")."""
    def __init__(self, cancel_as="Cancelled"):
        self.execs, self.open, self.placed, self.cancelled, self.modified = [], [], [], [], []
        self.cancel_as = cancel_as
        self.modify_result = {"modified": False, "error_code": 201, "error": "refused", "messages": []}

    def executions(self, days=7):
        return list(self.execs)

    def orders(self):
        return [dict(o) for o in self.open]

    def quotes(self, syms):
        return [{"symbol": s, "last": 100.0, "bid": 99.9, "ask": 100.1, "close": 100.0} for s in syms]

    def place(self, symbol, action, quantity, order_type, limit=None, aux=None, tif="DAY", ref=None, **f):
        self.placed.append({"symbol": symbol, "action": action, "quantity": quantity, "order_type": order_type, "ref": ref})
        self.open.append({"ref": ref, "symbol": symbol, "action": action, "quantity": quantity, "order_type": order_type,
                          "aux": aux, "limit": limit, "tif": tif, "status": "Submitted", "remaining": quantity, "filled": 0,
                          "order_id": 1000 + len(self.placed)})
        return {"status": "Submitted", "messages": []}

    def cancel(self, ref=None):
        self.cancelled.append(ref)
        if self.cancel_as == "raise":
            raise RuntimeError(f"Ref {ref!r} is not an open order")
        if self.cancel_as == "not_open":                     # Gateway.cancel's own refusal, raised before anything is sent
            raise tws.GatewayError(f"Ref {ref!r} is not an open order of client 10", reason="not_open")
        if self.cancel_as in ("Cancelled", "ApiCancelled", "Filled", "Inactive"):
            self.open = [o for o in self.open if o["ref"] != ref]
            return {"ref": ref, "status": self.cancel_as, "messages": ["202: Order Canceled - reason:"]
                    if self.cancel_as == "Cancelled" else []}
        return {"ref": ref, "status": self.cancel_as, "messages": [GW_NOTE]}

    def modify(self, ref=None, quantity=None, **k):
        self.modified.append((ref, quantity))
        if getattr(self, "modify_raise", None):
            raise self.modify_raise
        return dict(self.modify_result)

    def fill(self, ref, qty):
        o = next(o for o in self.open if o["ref"] == ref)
        self.execs.append(ex(o["symbol"], "BOT" if o["action"] == "BUY" else "SLD", qty, ref))
        o["filled"] += qty
        o["remaining"] -= qty
        if o["remaining"] <= 0:
            self.open.remove(o)


def world(gw):
    w = trader.PaperWorld.__new__(trader.PaperWorld)
    w.gw, w.sleeve, w.paper, w.dry_run, w.log = gw, "cand2", paper, False, None
    w.MAX_GROSS, w.SHOCK_CAP, w.TEXT = None, None, "B"
    return w


def fresh(pos=0, sym="X", cancel_as="Cancelled", at=(10, 0)):
    for f in (paper.FILLS, paper.ORDERS, paper.NOTES, paper.LOOKS):
        if f.exists():
            f.unlink()
    CLOCK[0] = datetime(2026, 11, 23, *at, tzinfo=paper.ET)
    gw = GW(cancel_as)
    if pos:
        gw.execs.append(ex(sym, "BOT" if pos > 0 else "SLD", abs(pos), "tt-cand2-0001"))
    paper.sync_fills(gw)
    return gw


def O(act, q, typ, sym="X", tif="GTC", co_=True, **k):
    o = {"symbol": sym, "action": act, "quantity": q, "type": typ, "tif": tif, **k}
    if co_:
        o["close_only"] = True
    if typ == "STP":
        o.setdefault("stop", 90.0 if act == "SELL" else 110.0)
    if typ == "LMT":
        o.setdefault("limit", 110.0 if act == "SELL" else 90.0)
    return o


notes_now = lambda: " ".join(paper.take_notes("cand2"))
stop_ref = lambda gw: next(o["ref"] for o in gw.open if o["order_type"] == "STP")


def flat_stop(cancel_as):
    """Long 100 with a close_only SELL 100 STP; a plain sell elsewhere closes the position; the check's step (1)
    cancels the stop (no position)."""
    gw = fresh(100, cancel_as=cancel_as)
    world(gw).act({"place": [O("SELL", 100, "STP")], "cancel": []})
    ref = stop_ref(gw)
    gw.execs.append(ex("X", "SLD", 100, "tt-cand2-0099"))
    paper.close_only_check(gw, "cand2")
    return gw, ref, notes_now()


for status, want in (("Cancelled", "; the broker reported it cancelled"),
                     ("ApiCancelled", "; the broker reported it cancelled"),
                     ("Filled", "; the broker reported it Filled, not cancelled"),
                     ("Inactive", "; the broker reported it Inactive, not cancelled"),
                     ("Submitted", "; the broker had not confirmed the cancel when the check stopped waiting")):
    gw, ref, n = flat_stop(status)
    check(f"step (1), no position, cancel() returned {status}: the note ends '{want.strip()}', never the old words",
          gw.cancelled == [ref] and f"so a cancel was sent for {ref} SELL 100 X STP{want}" in n and OLD not in n
          and "orders()" not in n, n)
for how, err in (("raise", "RuntimeError: Ref '{ref}' is not an open order"),
                 ("not_open", "GatewayError: Ref '{ref}' is not an open order of client 10")):
    gw, ref, n = flat_stop(how)
    want = (f"your position in X was +0 at the check, so the check tried to cancel {ref} SELL 100 X STP; the cancel failed ("
            + err.format(ref=ref) + ")")
    check(f"step (1), no position, cancel() raised ({how}): (d) 'the check tried to cancel ...; the cancel failed (...)', "
          "and the note never says 'a cancel was sent'",
          gw.cancelled == [ref] and want in n and "a cancel was sent" not in n and "cancel failed:" not in n
          and "nothing reached" not in n and OLD not in n, n)
    rows = [json.loads(x) for x in paper.ORDERS.read_text().splitlines() if x.strip()]
    check(f"step (1), {how}: the ledger's cancel row keeps the error, once, by the check",
          [(r.get("by"), r.get("error")) for r in rows if r.get("cancel") == ref] == [("close_only", err.format(ref=ref))], rows)

# step (4), the shrink: short 100 with two close_only BUY STPs of 100 (the second sent outside act's check, as a leg left
# from before): the newest is cut to 0 and cancelled
gw = fresh(-100)
world(gw).act({"place": [O("BUY", 100, "STP")], "cancel": []})
first = stop_ref(gw)
gw.place("X", "BUY", 100, "STP", aux=110.0, tif="GTC", ref="tt-cand2-0777")
paper.append(paper.ORDERS, {"time": paper.now_iso(), "sleeve": "cand2", "ref": "tt-cand2-0777", "symbol": "X", "action": "BUY",
                            "quantity": 100, "order_type": "STP", "aux": 110.0, "tif": "GTC", "close_only": True,
                            "result": {"status": "Submitted"}})
paper.close_only_check(gw, "cand2")
n = notes_now()
check("step (4), two stops over a 100 short: the newer is cancelled, and the note says the broker reported it cancelled",
      gw.cancelled == ["tt-cand2-0777"] and "already cover it, so a cancel was sent for tt-cand2-0777 BUY 100 X STP; the broker "
      "reported it cancelled" in n and OLD not in n and first not in gw.cancelled, n)

# the same shrink with the cancel refused by the Gateway (not_open): the 'already cover it' form says the check tried to cancel
# {ref} {desc} and the cancel failed (the review of 8 Dec, wf_f4214f57-b12: this form was tested only with a cancel that
# succeeded). Its twin at the "total <= filled" branch has the same why and what and is reached only by a cut that leaves
# less than one share above the filled ones, which whole-share positions do not make.
gw = fresh(-100, cancel_as="not_open")
world(gw).act({"place": [O("BUY", 100, "STP")], "cancel": []})
first = stop_ref(gw)
gw.place("X", "BUY", 100, "STP", aux=110.0, tif="GTC", ref="tt-cand2-0777")
paper.append(paper.ORDERS, {"time": paper.now_iso(), "sleeve": "cand2", "ref": "tt-cand2-0777", "symbol": "X", "action": "BUY",
                            "quantity": 100, "order_type": "STP", "aux": 110.0, "tif": "GTC", "close_only": True,
                            "result": {"status": "Submitted"}})
paper.close_only_check(gw, "cand2")
n = notes_now()
check("step (4), two stops over a 100 short, cancel refused (not_open): 'already cover it, so the check tried to cancel "
      "{ref} {desc}; the cancel failed (...)', never 'a cancel was sent'",
      gw.cancelled == ["tt-cand2-0777"] and "your position in X was -100 at the check and your other close_only orders there "
      "that could fill with it already cover it, so the check tried to cancel tt-cand2-0777 BUY 100 X STP; the cancel failed "
      "(GatewayError: Ref 'tt-cand2-0777' is not an open order of client 10)" in n and "a cancel was sent" not in n, n)

# a held exit never reaches send_cancel: once released (its release row is written before it is sent) it is a broker leg,
# and a later cancel of it goes to the broker, not to paper.cancel's held branch
gw = fresh(0, at=(9, 0))
world(gw).act({"place": [O("BUY", 30, "MOO", co_=False), O("SELL", 30, "STP")], "cancel": []})
h = next(iter(paper.held_waiting("cand2")))
CLOCK[0] = datetime(2026, 11, 23, 9, 30, 45, tzinfo=paper.ET)
gw.fill(next(o["ref"] for o in gw.open if o["order_type"] == "MKT"), 30)
paper.close_only_check(gw, "cand2")
released = any(p["ref"] == h for p in gw.placed)
notes_now()
CLOCK[0] = datetime(2026, 11, 23, 9, 35, tzinfo=paper.ET)
gw.execs.append(ex("X", "SLD", 30, "tt-cand2-0098"))              # another order closes the position
paper.close_only_check(gw, "cand2")
n = notes_now()
rows = [json.loads(x) for x in paper.ORDERS.read_text().splitlines() if x.strip()]
crow = [r for r in rows if r.get("cancel") == h]
check("a released held exit, cancelled by the check: sent to the broker (not the held branch), and said as cancelled by it",
      released and h not in paper.held_waiting("cand2") and gw.cancelled == [h] and len(crow) == 1
      and not crow[0].get("held") and f"so a cancel was sent for {h} SELL 30 X STP; the broker reported it cancelled" in n, n)


# the two forms whose why names the order ("..., so a cancel was sent for it"), through the real step (4): short 200 with a
# close_only BUY 200 STP; another order closes 100, so the stop is to be reduced to 100
def reduce_case(cancel_as, modify_result, checks=1):
    gw = fresh(-200, cancel_as=cancel_as)
    world(gw).act({"place": [O("BUY", 200, "STP")], "cancel": []})
    stop = stop_ref(gw)
    gw.execs.append(ex("X", "BOT", 100, "tt-cand2-0009"))
    gw.modify_result = modify_result
    n = []
    for _ in range(checks):
        paper.close_only_check(gw, "cand2")
        n.append(notes_now())
    return gw, stop, n


REFUSED = {"modified": False, "error_code": 201, "error": "refused", "messages": []}
UNCONF = {"modified": None, "error_code": 2102, "messages": ["2102 still being processed"]}
for how in ("Cancelled", "not_open"):
    gw, stop, (n,) = reduce_case(how, REFUSED)
    head = f"your position in X was -100 at the check; {stop} BUY 200 X STP could not be reduced to 100 (201 refused)"
    if how == "Cancelled":
        good = f"{head}, so a cancel was sent for it; the broker reported it cancelled" in n
    else:
        good = (f"{head}, so the check tried to cancel it; the cancel failed (GatewayError: Ref '{stop}' is not an open order "
                "of client 10)" in n and "a cancel was sent" not in n)
    check(f"step (4), a refused reduce, cancel {how}: the 'could not be reduced' form "
          + ("as merged on 7 Dec" if how == "Cancelled" else "says the check tried to cancel it and the cancel failed"),
          gw.cancelled == [stop] and good, n)
    gw, stop, (n1, n2) = reduce_case(how, UNCONF, checks=2)
    head = f"your position in X was -100 at the check; the broker did not confirm {stop} BUY 200 X STP reduced to 100"
    if how == "Cancelled":
        good = f"{head}, so a cancel was sent for it; the broker reported it cancelled" in n2
    else:
        good = (f"{head}, so the check tried to cancel it; the cancel failed (GatewayError: Ref '{stop}' is not an open order "
                "of client 10)" in n2 and "a cancel was sent" not in n2)
    check(f"step (4), a reduce not confirmed then cancelled at the next check, cancel {how}: the 'did not confirm' form "
          + ("as merged on 7 Dec" if how == "Cancelled" else "says the check tried to cancel it and the cancel failed"),
          "has not confirmed" in n1 and gw.cancelled == [stop] and good, (n1, n2))

# resize's "cancel" branch (Gateway.modify refused with reason "filled": the broker counts more filled than the ledger, so
# the rest is cancelled): the step-(1) form "your position ... at the check, so a cancel was sent for {ref} {desc}"
for how in ("Cancelled", "not_open"):
    gw = fresh(-200, cancel_as=how)
    world(gw).act({"place": [O("BUY", 200, "STP")], "cancel": []})
    stop = stop_ref(gw)
    gw.execs.append(ex("X", "BOT", 100, "tt-cand2-0009"))
    gw.modify_raise = tws.GatewayError("Total 100 is not above the 100 filled", reason="filled")
    paper.close_only_check(gw, "cand2")
    n = notes_now()
    head = f"your position in X was -100 at the check"
    if how == "Cancelled":
        good = f"{head}, so a cancel was sent for {stop} BUY 200 X STP; the broker reported it cancelled" in n
    else:
        good = (f"{head}, so the check tried to cancel {stop} BUY 200 X STP; the cancel failed (GatewayError: Ref '{stop}' is "
                "not an open order of client 10)" in n and "a cancel was sent" not in n)
    check(f"step (4), a reduce the broker counts as filled, cancel {how}: "
          + ("as merged on 7 Dec" if how == "Cancelled" else "'the check tried to cancel {ref} {desc}; the cancel failed (...)'"),
          gw.cancelled == [stop] and good, n)

# a failed cancel is tried once: the next check neither sends it again nor says it again
gw, ref, n = flat_stop("not_open")
paper.close_only_check(gw, "cand2")
check("(d) a failed cancel is not tried again at the next check, and no second note is written",
      gw.cancelled == [ref] and notes_now() == "", gw.cancelled)

print(f"\n{sum(ok)}/{len(ok)} passed")
sys.exit(0 if all(ok) else 1)
