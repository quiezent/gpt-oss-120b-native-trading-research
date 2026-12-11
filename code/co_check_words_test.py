"""check_orders' sleeve sentences of Thu 3 Dec 2026: the Trading Model Researcher's final words (check_words/WORDS_FINAL.md,
1 Dec): one ledger position for every sleeve sentence (with the head line), and for a close_only order whether that position
covers it at the check (C1), does not (C2, with {beside} and {held_for}), or the check's broker read failed (C3).
A fake gateway and a fake ledger only; nothing reaches IB Gateway. Run: python -B co_check_words_test.py"""
import sys
from datetime import datetime

import checks
import close_only as co
import paper

ok = []


def check(name, cond, detail=""):
    ok.append(bool(cond))
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  [{detail}]"))


IN = datetime(2026, 12, 3, 11, 0, 0, tzinfo=checks.ET)       # in the session
PRE = datetime(2026, 12, 3, 9, 17, 0, tzinfo=checks.ET)      # before the open
ACCT = {"NetLiquidation": 900000.0, "EquityWithLoanValue": 900000.0, "InitMarginReq": 400000.0, "ExcessLiquidity": 500000.0,
        "SMA": 600000.0, "GrossPositionValue": 1600000.0}


class GW:
    def __init__(self, resting=(), fail_open=False, whatif=None, fail_pos=False):
        self.resting, self.fail_open, self.whatif, self.fail_pos = list(resting), fail_open, whatif or {}, fail_pos
        self.timeout = 10.0

    def account(self):
        return dict(ACCT)

    def positions(self):
        if self.fail_pos:
            raise RuntimeError("positions read failed")
        return []

    def all_open_orders(self):
        if self.fail_open:
            raise RuntimeError("open orders read failed")
        return list(self.resting)

    def whatif_many(self, specs, timeout=10.0):
        if any(sp["quantity"] == 999 for sp in specs):        # the marker for a what-if the framework refuses as malformed
            raise ValueError("What-if order has a bad field")
        out = []
        for s in specs:
            r = self.whatif.get(s["symbol"])
            out.append(dict(r) if r else {"symbol": s["symbol"], "init_before": 400000.0, "init_change": 100.0,
                                          "init_after": 400100.0, "ewl_before": 900000.0, "ewl_change": -1.0,
                                          "ewl_after": 899999.0, "commission": 1.0, "warning": None, "error_code": None,
                                          "error": None})
        return out


LEDGER = {}


def ledger(pos=None, refs=(), asked=(), fills=None, fail=False):
    LEDGER.clear()
    LEDGER.update(pos=dict(pos or {}), refs=set(refs), asked=set(asked), fills=dict(fills or {}), fail=fail)


def _book(sleeve, px=None):
    if LEDGER.get("fail"):
        raise OSError("torn ledger line")
    return {"cash": 0.0, "positions": {s: {"quantity": q, "avg_cost": 1.0} for s, q in LEDGER["pos"].items()}}


paper.book = _book
paper.close_only_refs = lambda sleeve: set(LEDGER["refs"])
paper.cancel_requested = lambda sleeve: set(LEDGER["asked"])
paper.ref_fills = lambda: dict(LEDGER["fills"])

CTX = {"value": 30000.0, "positions": {"NVDA": 999}, "prices": {"NVDA": [152.55, "last close"], "MU": [700.0, "last close"],
       "GOOGL": [294.0, "last close"], "AMD": [427.78, "last close"]}, "sleeves": 21, "looking": 21, "sleeve": "cand4"}


RAW = {}


def run(place, gw=None, now=IN, ctx=CTX, slow=None):
    link = checks.Link(gw or GW())
    link.slow = slow
    text, counted, raw = checks.check(link, {"place": place}, ctx, now=now)
    RAW.clear()
    RAW.update(raw or {})
    return text


def line(text, n):
    return next(ln for ln in text.split("\n") if ln.startswith(f"{n}. "))


def O(sym, act, q, typ, co_=False, **k):
    return dict(symbol=sym, action=act, quantity=q, type=typ, tif=k.pop("tif", "DAY"), **({"close_only": True} if co_ else {}), **k)


def rest(ref, sym, act, q, typ, tif="DAY", status="Submitted"):
    return {"ref": ref, "symbol": sym, "action": act, "quantity": q, "order_type": typ, "tif": tif, "status": status,
            "client_id": 10}


check("the switch is on in this test (v2.1)", co.V2 is True)

# 1. cand4, 1 Dec 09:00: flat; 1. BUY 30 NVDA MOO, 2. SELL 30 NVDA STP 152 close_only
ledger()
t = run([O("NVDA", "BUY", 30, "MOO"), O("NVDA", "SELL", 30, "STP", True, stop=152)], now=PRE)
check("the head line follows the first line", t.split("\n")[1] == checks.HEAD_POSITION, t.split("\n")[:3])
check("cand4's exit: C2, held for order 1 of this list",
      "Your sleeve holds no NVDA; close_only, and your position does not cover it at this check; it could be held for order 1 "
      "of this list (BUY 30 NVDA MOO). Account:" in line(t, 2), line(t, 2))
check("cand4's entry keeps today's sentence on the ledger position (not the look's 999)",
      "Your sleeve holds no NVDA; if it fills, it opens a 30-share long." in line(t, 1), line(t, 1))

# 2. a stop replaced: 10 MU long, a close_only SELL 10 MU STP 660 at the broker; list: SELL 10 MU STP 680 close_only
ledger(pos={"MU": 10}, refs={"tt-cand4-old"})
t = run([O("MU", "SELL", 10, "STP", True, stop=680)], GW([rest("tt-cand4-old", "MU", "SELL", 10, "STP")]))
check("a stop replaced: C2 beside the old leg, the cancels clause, no order it could be held for",
      "Your sleeve holds 10 MU long; close_only, and your position does not cover it at this check beside your other close_only "
      "orders there that could fill at the same moment (this check does not see your submit's cancels, which go before its "
      "orders); no order it could be held for is at the broker or earlier in this list. Account:" in line(t, 1), line(t, 1))

# a leg partly filled counts what it has left (its size less the ledger's fills): 10 long, a 10-share stop with 4 filled
ledger(pos={"MU": 10}, refs={"tt-cand4-old"}, fills={"tt-cand4-old": 4.0})
t = run([O("MU", "SELL", 6, "STP", True, stop=680)], GW([rest("tt-cand4-old", "MU", "SELL", 10, "STP")]))
check("a partly filled leg counts what it has left: 6 more fit beside 6 left on a 10 long? no (6 + 6 > 10): C2",
      "does not cover it at this check beside" in line(t, 1), line(t, 1))
t = run([O("MU", "SELL", 4, "STP", True, stop=680)], GW([rest("tt-cand4-old", "MU", "SELL", 10, "STP")]))
check("...and 4 beside its 6 left fit: C1", "close_only, and your position covers it at this check: if it fills, it sells 4 "
      "of your 10-share long." in line(t, 1), line(t, 1))

# 3. an exit listed before its entry
ledger()
t = run([O("NVDA", "SELL", 30, "STP", True, stop=152), O("NVDA", "BUY", 30, "MOO")])
check("an exit before its entry: none, and the later entry named",
      "Your sleeve holds no NVDA; close_only, and your position does not cover it at this check; no order it could be held for "
      "is at the broker or earlier in this list (order 2 (BUY 30 NVDA MOO) is listed after it). Account:" in line(t, 1),
      line(t, 1))
t = run([O("NVDA", "SELL", 30, "STP", True, stop=152), O("NVDA", "BUY", 10, "MOO"), O("NVDA", "BUY", 20, "LMT", limit=150)])
check("two later entries: joined with 'and', 'are'",
      "(order 2 (BUY 10 NVDA MOO) and order 3 (BUY 20 NVDA LMT) are listed after it)." in line(t, 1), line(t, 1))
place = [O("NVDA", "SELL", 30, "STP", True, stop=152)] + [O(f"S{k}", "BUY", 1, "MKT") for k in range(20)] + \
        [O("NVDA", "BUY", 30, "MOO")]
t = run(place)
check("an entry past the 20th is named too", "(order 22 (BUY 30 NVDA MOO) is listed after it)." in line(t, 1), line(t, 1))

# 4. a held book: 60 NVDA long, no other close_only order there
ledger(pos={"NVDA": 60})
t = run([O("NVDA", "SELL", 30, "STP", True, stop=150)])
check("a held book: C1",
      "Your sleeve holds 60 NVDA long; close_only, and your position covers it at this check: if it fills, it sells 30 of your "
      "60-share long. Account:" in line(t, 1), line(t, 1))

# an earlier covered close_only order in the list is a leg for a later one (act counts one it sent)
ledger(pos={"NVDA": 100})
t = run([O("NVDA", "SELL", 100, "STP", True, stop=150), O("NVDA", "SELL", 100, "STP", True, stop=140)])
check("two exits for one 100 long: the first covers, the second does not, beside the first",
      "covers it at this check" in line(t, 1) and "does not cover it at this check beside your other close_only" in line(t, 2),
      (line(t, 1), line(t, 2)))
# an earlier exit whose own line did not cover is not a leg
ledger(pos={"NVDA": 50})
t = run([O("NVDA", "SELL", 100, "STP", True, stop=150), O("NVDA", "SELL", 50, "STP", True, stop=140)])
check("an earlier exit that did not cover is no leg: the second covers",
      "does not cover it" in line(t, 1) and "covers it at this check: if it fills, it closes your 50-share long" in line(t, 2),
      (line(t, 1), line(t, 2)))

# fable-ml's GOOGL of 1 Dec 09:00: before the open a new order counts with stops and limits alike
ledger(pos={"GOOGL": 12})
t = run([O("GOOGL", "SELL", 12, "STP", True, stop=286.9, tif="GTC"), O("GOOGL", "SELL", 6, "LMT", True, limit=303.8, tif="GTC")],
        now=PRE)
if co.PRICE:   # 5 Dec: before the open the take-profit above the price and the stop below it cannot fill at one price
    check("before the open (price rule): the limit exit above the price covers beside the just-listed stop below it",
          "covers it at this check" in line(t, 1) and "covers it at this check: if it fills, it sells 6" in line(t, 2), line(t, 2))
else:
    check("before the open: the limit exit does not cover beside the just-listed stop",
          "covers it at this check" in line(t, 1) and "does not cover it at this check beside" in line(t, 2), line(t, 2))
t = run([O("GOOGL", "SELL", 12, "STP", True, stop=286.9, tif="GTC"), O("GOOGL", "SELL", 6, "LMT", True, limit=303.8, tif="GTC")],
        now=IN)
check("in the session: stops and limits are apart, so the limit exit covers", "covers it at this check" in line(t, 2), line(t, 2))

# Fri 4 Dec 2026 (the Trading Model Researcher's words): fable-ml's IBIT at 09:00, 50 short with its BUY 50 STP 30.26 at the
# broker and a BUY 25 LMT 28.80 close_only: counted beside the stop by the rule (outside the session a LMT or a stop counts with
# stops and limits alike), not by price, so its line says the rule in place of "could fill at the same moment"
OUT = (" beside your other close_only orders there that this check counts with it (the check is outside the 09:30 to 16:00 ET "
       "session; it does not see your submit's cancels, which go before its orders)")
SAME = " beside your other close_only orders there that could fill at the same moment ("
STP50 = lambda tif="GTC": GW([rest("tt-cand4-stp", "NVDA", "BUY", 50, "STP", tif=tif)])
ledger(pos={"NVDA": -50}, refs={"tt-cand4-stp"})
t = run([O("NVDA", "BUY", 25, "LMT", True, limit=140.0)], STP50(), now=PRE)
check("4 Dec: before the open, a LMT beside a full stop: the outside-session words in place of 'could fill at the same moment'",
      ("Your sleeve holds 50 NVDA short; close_only, and your position does not cover it at this check" + OUT
       + "; no order it could be held for is at the broker or earlier in this list. Account:") in line(t, 1) and SAME not in t,
      line(t, 1))
t = run([O("NVDA", "BUY", 50, "STP", True, stop=160.0)], STP50(), now=PRE)
check("4 Dec: before the open, a stop beside a full stop: the outside-session words too", OUT in line(t, 1) and SAME not in t,
      line(t, 1))
t = run([O("NVDA", "BUY", 50, "TRAIL", True, trail_percent=2.0)], STP50(), now=PRE)
check("4 Dec: before the open, a TRAIL beside a full stop: the outside-session words too", OUT in line(t, 1), line(t, 1))
t = run([O("NVDA", "BUY", 50, "MOO", True)], STP50(), now=PRE)
check("4 Dec: a MOO before the open keeps 'could fill at the same moment' and 'not held'",
      SAME in line(t, 1) and "; a MOO, MOC, LOC or MKT with tif OPG is not held." in line(t, 1) and OUT not in t, line(t, 1))
t = run([O("NVDA", "BUY", 50, "MKT", True)], STP50(), now=PRE)
check("4 Dec: a MKT before the open keeps 'could fill at the same moment'", SAME in line(t, 1) and OUT not in t, line(t, 1))
t = run([O("NVDA", "BUY", 50, "STP", True, stop=160.0)], STP50(), now=IN)
check("4 Dec: in the session, a stop beside a full stop keeps 'could fill at the same moment'",
      SAME in line(t, 1) and OUT not in t, line(t, 1))
ledger(pos={"NVDA": -50}, refs={"tt-cand4-lmt"})
t = run([O("NVDA", "BUY", 30, "LMT", True, limit=140.0)], GW([rest("tt-cand4-lmt", "NVDA", "BUY", 30, "LMT")]), now=IN)
check("4 Dec: in the session, a LMT beside limits that leave too little keeps 'could fill at the same moment'",
      SAME in line(t, 1) and OUT not in t, line(t, 1))
ledger(pos={"NVDA": -50}, refs={"tt-cand4-stp"})
t = run([O("NVDA", "BUY", 25, "LMT", True, limit=140.0)], STP50(), now=IN)
check("4 Dec: the same LMT in the session covers (stops and limits apart)", "covers it at this check" in line(t, 1), line(t, 1))
ledger(pos={"GOOGL": 12})
t = run([O("GOOGL", "SELL", 12, "STP", True, stop=286.9, tif="GTC"), O("GOOGL", "SELL", 6, "LMT", True, limit=303.8, tif="GTC")],
        now=PRE)
check("4 Dec: the GOOGL limit before the open, beside a just-listed stop of this list: the outside-session words"
      + (" (price rule: it covers)" if co.PRICE else ""),
      ("covers it at this check: if it fills" in line(t, 2)) if co.PRICE else (OUT in line(t, 2)), line(t, 2))
if co.PRICE:   # Sat 5 Dec: before the open a leg counts only if it could fill at one same price as the order
    ledger(pos={"NVDA": -50}, refs={"tt-cand4-stp"})
    for leg, label, covers in ((dict(aux=160.0), "a BUY 50 STP 160", True), (dict(trail_stop=160.0), "a BUY 50 TRAIL at 160", True),
                               (dict(), "a BUY 50 TRAIL with no trail stop from IBKR", False),
                               (dict(aux=130.0), "a BUY 50 STP 130 (meets the 140 limit at 130-140)", False)):
        r = rest("tt-cand4-stp", "NVDA", "BUY", 50, "STP" if "aux" in leg else "TRAIL", tif="GTC")
        r.update(leg)
        t = run([O("NVDA", "BUY", 25, "LMT", True, limit=140.0)], GW([r]), now=PRE)
        check(f"5 Dec price rule: before the open a BUY 25 LMT 140 beside {label}: " + ("covers" if covers else "does not cover"),
              ("covers it at this check: if it fills" in line(t, 1)) if covers else (OUT in line(t, 1)), line(t, 1))
    t = run([O("NVDA", "BUY", 25, "LMT", True, limit=140.0)], STP50(), now=IN)
    check("5 Dec price rule: in the session the groups stay (a LMT beside a stop covers)", "covers it at this check" in line(t, 1),
          line(t, 1))
ledger()
for when in (PRE, IN):
    t = run([O("NVDA", "BUY", 30, "LMT", limit=150), O("NVDA", "SELL", 30, "MKT", True, tif="OPG")], now=when)
    check("5 Dec: a close_only MKT with tif OPG beside an entry: 'a MOO, MOC or LOC is not held' (act's own test)",
          "; a MOO, MOC, LOC or MKT with tif OPG is not held." in line(t, 2) and "could be held for" not in line(t, 2), line(t, 2))
HALF_OUT = OUT.replace("09:30 to 16:00 ET", "09:30 to 13:00 ET")
ledger(pos={"NVDA": -50}, refs={"tt-cand4-stp"})
for when, label in ((datetime(2026, 12, 24, 9, 10, tzinfo=checks.ET), "before the open"),
                    (datetime(2026, 12, 24, 13, 20, tzinfo=checks.ET), "after its 13:00 close")):
    t = run([O("NVDA", "BUY", 25, "LMT", True, limit=140.0)], STP50(), now=when)
    check(f"4 Dec: on the half day of Thu 24 Dec, {label}: the session is 09:30 to 13:00 ET",
          HALF_OUT in line(t, 1) and OUT not in t, line(t, 1))

# 5. a working entry at the broker, its cancel not confirmed
ledger(refs=set(), asked={"tt-cand4-e1"})
t = run([O("NVDA", "SELL", 10, "STP", True, stop=150)], GW([rest("tt-cand4-e1", "NVDA", "BUY", 10, "LMT")]))
check("an entry at the broker, cancel pending: named with its ref and CANCEL-PENDING",
      "; it could be held for tt-cand4-e1 BUY 10 NVDA LMT (CANCEL-PENDING)." in line(t, 1), line(t, 1))
ledger()
t = run([O("NVDA", "SELL", 10, "STP", True, stop=150), O("NVDA", "BUY", 10, "MOO")],
        GW([rest("tt-cand4-e2", "NVDA", "BUY", 5, "MKT", tif="OPG", status="PreSubmitted"),
            rest("tt-other-x", "NVDA", "BUY", 50, "LMT")]))
check("a broker entry (MKT OPG named MOO) and no other sleeve's order; the later list entry is not named under C2",
      line(t, 1).endswith("; it could be held for tt-cand4-e2 BUY 5 NVDA MOO. Account: " + line(t, 1).split(". Account: ")[1])
      and "tt-other-x" not in line(t, 1) and "listed after it" not in line(t, 1), line(t, 1))

# 6. an auction exit with an entry: not held
ledger(pos={})
t = run([O("NVDA", "BUY", 30, "MOO"), O("NVDA", "SELL", 30, "MOC", True)])
check("a MOC exit: 'a MOO, MOC or LOC is not held', even with an entry",
      "does not cover it at this check; a MOO, MOC, LOC or MKT with tif OPG is not held. Account:" in line(t, 2), line(t, 2))
t = run([O("NVDA", "BUY", 30, "MOO"), O("NVDA", "SELL", 30, "MKT", True, tif="OPG")])
check("a MKT with tif OPG as the model typed it: not held, as a MOO (co.is_auction, act's own test since 5 Dec)",
      "; a MOO, MOC, LOC or MKT with tif OPG is not held." in line(t, 2) and "could be held for" not in line(t, 2), line(t, 2))

# 7. the check's broker read failed: C3 for close_only, today's sentence for the others
ledger(pos={"NVDA": 60})
t = run([O("NVDA", "SELL", 30, "STP", True, stop=150), O("MU", "BUY", 1, "MKT")], GW(fail_open=True))
check("C3 when the open orders could not be read",
      "Your sleeve holds 60 NVDA long; close_only: this check's read of the broker failed, so it does not say whether your "
      "position covers it. Account:" in line(t, 1), line(t, 1))
check("...and an ordinary order keeps its sentence", "Your sleeve holds no MU; if it fills, it opens a 1-share long." in line(t, 2))

# 8. the ledger cannot be read: no head line; the others keep the 1 Dec sentence on the look's state; a close_only order
#    gets the Researcher's sentence for it (2 Dec), and the result's raw says so (countable)
ledger(fail=True)
t = run([O("NVDA", "SELL", 30, "STP", True, stop=150), O("MU", "BUY", 1, "MKT")])
check("ledger unreadable: no head line; a close_only order says the record could not be read (on the look's state)",
      checks.HEAD_POSITION not in t and "Your sleeve held 999 NVDA long at the start of this look; close_only: this check could "
      "not read the desk's records, so it does not say whether your position covers it. Account:" in line(t, 1), t)
check("...an order without close_only keeps the 1 Dec sentence on the look's state",
      "Your sleeve holds no MU; if it fills, it opens a 1-share long." in line(t, 2) and "if it fills" not in line(t, 1), line(t, 2))
check("...and the result's raw names the fallback", str(RAW.get("sleeve_lines", "")).startswith("look's state (OSError"), RAW)
t = run([O("NVDA", "SELL", 30, "STP", True, stop=150)], ctx={k: v for k, v in CTX.items() if k != "sleeve"})
check("no sleeve in the context (an older check.json): the same fallback", checks.HEAD_POSITION not in t
      and "Your sleeve held 999 NVDA long at the start of this look; close_only: this check could not read the desk's records" in line(t, 1), t)

# 8b. a fault inside the sentences' code after the ledger read: no close_only sentence, the others as 1 Dec, logged in raw
ledger(pos={"NVDA": 60})
_fits = co.fits
co.fits = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
try:
    t = run([O("NVDA", "SELL", 30, "STP", True, stop=150), O("MU", "BUY", 1, "MKT")])
finally:
    co.fits = _fits
check("a fault in the code: the close_only line has no sleeve sentence; the other keeps the 1 Dec one; no head line",
      "Your sleeve" not in line(t, 1) and "Account:" in line(t, 1) and "Your sleeve holds no MU; if it fills" in line(t, 2)
      and checks.HEAD_POSITION not in t and "RuntimeError: boom" in str(RAW.get("sleeve_lines")), t)

# 8c. the broker read skipped (an earlier read in the look got no reply) and a failed positions() read
ledger(pos={"NVDA": 60})
t = run([O("NVDA", "SELL", 30, "STP", True, stop=150)], slow="account() gave no reply within 5 s")
check("the broker read skipped: C3b (the Researcher's words, 2 Dec)",
      "Your sleeve holds 60 NVDA long; close_only: this check did not read your open orders (skipped after an earlier read got "
      "no reply), so it does not say whether your position covers it. Account:" in line(t, 1), line(t, 1))
t = run([O("NVDA", "SELL", 30, "STP", True, stop=150)], GW(fail_pos=True))
check("a failed positions() read: C3", "close_only: this check's read of the broker failed, so it does not say" in line(t, 1),
      line(t, 1))

# 9. what-if error lines carry the close_only sentence, an ordinary order's do not
ledger(pos={"NVDA": 60})
gw = GW(whatif={"NVDA": {"symbol": "NVDA", "error": "timeout"}, "MU": {"symbol": "MU", "error": "timeout"}})
t = run([O("NVDA", "SELL", 30, "STP", True, stop=150), O("MU", "BUY", 1, "MKT")], gw)
check("a what-if timeout: the close_only sentence follows the line",
      line(t, 1).endswith("it is not in the all-orders line. Your sleeve holds 60 NVDA long; close_only, and your position "
                          "covers it at this check: if it fills, it sells 30 of your 60-share long."), line(t, 1))
check("...an ordinary order's timeout line as before", line(t, 2).endswith("it is not in the all-orders line."), line(t, 2))
gw = GW(whatif={"NVDA": {"symbol": "NVDA", "error_code": 110, "error": "The price does not conform to the minimum price variation"}})
t = run([O("NVDA", "SELL", 30, "STP", True, stop=150.001)], gw)
check("an IBKR error line: '.', then the sentence",
      "IBKR error 110: The price does not conform to the minimum price variation. Your sleeve holds 60 NVDA long; close_only"
      in line(t, 1), line(t, 1))

# 10. the switch off (the rollback): today's result whole: the look's state, no head line, no sentence on error lines
co.V2 = False
try:
    ledger(pos={"NVDA": 60})
    t = run([O("NVDA", "SELL", 30, "STP", True, stop=150)])
    check("v2 off: today's sentence on the look's state (999), no head line", checks.HEAD_POSITION not in t
          and "Your sleeve holds 999 NVDA long; if it fills, it sells 30 of your 999-share long." in line(t, 1), t)
    gw = GW(whatif={"NVDA": {"symbol": "NVDA", "error": "timeout"}})
    t = run([O("NVDA", "SELL", 30, "STP", True, stop=150)], gw)
    check("v2 off: a close_only order's timeout line as today (no sentence)", line(t, 1).endswith("not in the all-orders line."),
          line(t, 1))
finally:
    co.V2 = True
import os, subprocess
_r = subprocess.run([sys.executable, "-B", "-c", "import checks; print('covers it at the check' in checks.CHECK_DESC, "
                     "'covers it at the check' in checks.CHECK_DESC_MCP)"], capture_output=True, text=True,
                    env=dict(os.environ, TRADER_CLOSE_ONLY_V2="0", PYTHONPATH=os.pathsep.join(
                        [os.path.dirname(os.path.abspath(checks.__file__))] + [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x])),
                    cwd=os.path.dirname(os.path.abspath(checks.__file__)))   # this copy's checks, from any working directory
check("v2 off at import: CHECK_DESC and CHECK_DESC_MCP without the clause", _r.stdout.strip().endswith("False False"),
      (_r.stdout, _r.stderr[-300:]))

# 10b. more forms (the review's gaps)
ledger(pos={"NVDA": -10})
t = run([O("NVDA", "BUY", 5, "STP", True, stop=160)])
check("the short side: C1 'covers 5 of your 10-share short'", "covers it at this check: if it fills, it covers 5 of your "
      "10-share short." in line(t, 1), line(t, 1))
ledger()
for typ in ("MOO", "LOC"):
    extra = {"limit": 150} if typ == "LOC" else {}
    t = run([O("NVDA", "BUY", 30, "MOO"), O("NVDA", "SELL", 30, typ, True, **extra)])
    check(f"a {typ} exit: not held", "; a MOO, MOC, LOC or MKT with tif OPG is not held." in line(t, 2), line(t, 2))
ledger(pos={"MU": 10}, refs={"tt-cand4-old"})
t = run([O("MU", "SELL", 10, "STP", True, stop=680)],
        GW([rest("tt-cand4-old", "MU", "SELL", 10, "STP"), rest("tt-cand4-e9", "MU", "BUY", 5, "LMT")]))
check("C2 with both {beside} and {held_for}", "does not cover it at this check beside your other close_only orders there that "
      "could fill at the same moment (this check does not see your submit's cancels, which go before its orders); it could be "
      "held for tt-cand4-e9 BUY 5 MU LMT." in line(t, 1), line(t, 1))
ledger()
t = run([O("NVDA", "BUY", 10, "LMT", limit=150), O("NVDA", "SELL", 10, "STP", True, stop=140)],
        GW([rest("tt-cand4-e7", "NVDA", "BUY", 5, "LMT", status="PendingCancel")]))
check("several entries joined with 'and', the broker's first; CANCEL-PENDING by IBKR's status alone",
      "; it could be held for tt-cand4-e7 BUY 5 NVDA LMT (CANCEL-PENDING) and order 1 of this list (BUY 10 NVDA LMT)." in line(t, 2),
      line(t, 2))
ledger(pos={"MU": 10}, refs={"tt-cand4-old"})
t = run([O("MU", "SELL", 10, "STP", True, stop=680)], GW([rest("tt-cand4-old", "MU", "SELL", 10, "STP", status="PendingCancel")]))
check("a leg whose cancel IBKR reports pending still counts", "does not cover it at this check beside" in line(t, 1), line(t, 1))
ledger()
t = run([O("NVDA", "BUY", 999, "MOO"), O("NVDA", "SELL", 30, "STP", True, stop=152)])
check("an entry whose what-if was refused as malformed is not named: 'no order it could be held for'",
      line(t, 1).startswith("1. not checked:") and "; no order it could be held for is at the broker or earlier in this list."
      in line(t, 2), (line(t, 1), line(t, 2)))
ledger(pos={"NVDA": 60})
t = run([O("NVDA", "SELL", 999, "STP", True, stop=150)])
check("no sleeve sentence in the result (every order malformed): no head line", checks.HEAD_POSITION not in t
      and line(t, 1).startswith("1. not checked:"), t)
gw = GW(whatif={"NVDA": {"symbol": "NVDA", "error_code": 103, "error": "Duplicate order id"}})
t = run([O("NVDA", "SELL", 30, "STP", True, stop=150), O("MU", "BUY", 1, "MKT")], gw)
check("an IBKR 103 line carries the close_only sentence", "duplicate order id); a fault on our side, not IBKR's answer on the "
      "order. Your sleeve holds 60 NVDA long; close_only, and your position covers it" in line(t, 1), line(t, 1))

# 10c. the head line goes only with a printed sleeve sentence (the second review of 2 Dec)
ledger(pos={"NVDA": 60})
gw = GW(whatif={"MU": {"symbol": "MU", "error": "timeout"}, "AMD": {"symbol": "AMD", "error_code": 110, "error": "bad tick"}})
t = run([O("MU", "BUY", 1, "MKT"), O("AMD", "BUY", 1, "LMT", limit=400.001)], gw)
check("only ordinary orders on what-if error lines: no sleeve sentence printed, no head line",
      checks.HEAD_POSITION not in t and "Your sleeve" not in t, t)
gw = GW(whatif={"MU": {"symbol": "MU", "error": "timeout"}})
t = run([O("MU", "BUY", 1, "MKT"), O("NVDA", "SELL", 30, "STP", True, stop=150)], gw)
check("...one figures line among them: the head line", t.split(chr(10))[1] == checks.HEAD_POSITION, t)

# 10d. a close_only order is never an entry: not earlier in the list, not 'listed after it'
ledger()
t = run([O("NVDA", "BUY", 30, "STP", True, stop=160), O("NVDA", "SELL", 30, "STP", True, stop=152),
         O("NVDA", "BUY", 10, "STP", True, stop=161)])
check("an earlier and a later close_only order on the other side are not named",
      "; no order it could be held for is at the broker or earlier in this list. Account:" in line(t, 2), line(t, 2))

# 10e. the retry after a lost connection: the first attempt read the open orders, then its what-if lost the connection;
#      another lane marked the link slow before the retry, which skips its reads: C3 ("failed"), not C3b (the third review)
class GWLost(GW):
    def __init__(self, link_ref, **k):
        super().__init__(**k)
        self.link_ref, self.n = link_ref, 0

    def whatif_many(self, specs, timeout=10.0):
        self.n += 1
        if self.n == 1:
            raise RuntimeError("Disconnected from IB Gateway")
        return super().whatif_many(specs, timeout)

    def connect(self):
        self.link_ref[0].slow = "another lane's read got no reply"


ledger(pos={"NVDA": 60})
ref = [None]
gw = GWLost(ref)
lk = checks.Link(gw)
ref[0] = lk
t_r, _, _ = checks.check(lk, {"place": [O("NVDA", "SELL", 30, "STP", True, stop=150)]}, CTX, now=IN)
check("the retry after a lost connection, its reads skipped: C3 (the first attempt's broker work failed)",
      "close_only: this check's read of the broker failed, so it does not say" in line(t_r, 1)
      and "did not read your open orders" not in t_r, t_r)

# 11. the description
check("CHECK_DESC carries the Researcher's clause, for gpt-oss and the MCP tool alike",
      all("what it does to your sleeve's position (for a close_only order: whether your position covers it at the check, and "
          "any order it could be held for) and to the account's net position in that symbol" in d
          for d in (checks.CHECK_DESC, checks.CHECK_DESC_MCP)))

print(f"{sum(ok)}/{len(ok)} ok")
sys.exit(0 if all(ok) else 1)
