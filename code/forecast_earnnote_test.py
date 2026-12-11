"""ML5.1 (Thu 10 Dec 2026): the Alpha Vantage calendar clause on a stock outside the validated universe (forecast._flags,
_calendar_clause; the Trading Model Researcher's words at Clayton's request). ML5.2 (same day; the Researcher's ruled
words): a row with a time of day dated on a session now gives the validated names' clause "next earnings YYYY-MM-DD
(after close|before open; Alpha Vantage calendar)", so gap1 is raised for its night as for a validated name; where gap1
is not raised (a row with no time of day, a before-open date equal to today at any look of that day, a timed date
that is not a session) the clause ends "(neither gap1 nor the book line is adjusted for this date)"; a date after the last
session of events.calendar()'s list (31 Dec 2027) gives no clause.

Offline: tws.Gateway blocked; nothing under runs/ or data/ is written. Parts a-c use a temporary calendar folder
(events.ROOT moved there for them). Part d reads the real newest snapshot and the real on-demand rows (read-only) and
compares every note with ML5.1's final forecast.py (the frozen copy frozen_earnnote_d123b94e, loaded from its file) and,
part d0, with forecast.py before ML5.1 (the frozen copy frozen_desk, loaded from its file). ML5.2's rules for this build
forbid git, so neither part reads main 077afa56 by git show; c' reads ML5.1's RECORD_EARN and DESC_EARN from
frozen_earnnote_d123b94e/forecast5.py.

  a. the words: after close, before open, no time of day, today (k=0) and k=9 in; k=10, before today, no row out; newest
     snapshot only; dash and dot to space either side; ETFs, ETNs, leveraged funds and bond funds get none; implied-vol
     clause still last; a past holiday or weekend date out; a future weekend date with a time of day keeps the unraised
     clause; ML5.2: a before-open date equal to today keeps the unraised clause at every look of that day (09:00 and 10:00);
     a date after 31 Dec 2027 out
  b. a failed or unwordable read: note exactly as before, one LOG line, never an exception; forecast5 routes LOG
  c'. RECORD_EARN: ML5.1's sentence replaced by the ruled one (ruled F with S2, the Researcher's words of 10 Dec), nothing
     else changed; DESC_EARN is ML5.1's with exactly S1 applied
  c. gap1: every new clause is byte for byte the clause events.note gives a validated name with the same calendar row,
     and forecast3._earn gives the same kind on it as on that name's note, for every night; the unraised clauses never
     match forecast3.CAL or EST and leave _earn unchanged; no banned phrase (ml4_test.BANNED)
  d. real rows: every note equals ML5.1's, or ML5.1's with its one calendar clause replaced as designed
  d0. real rows: every note equals the pre-ML5.1 note, or that note with exactly one clause inserted after "no 8-K
     earnings correction"
"""
import ast
import json
import importlib.util
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import tws  # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("forecast_earnnote_test: no broker")


tws.Gateway = _no_broker
import numpy as np  # noqa: E402

import forecast  # noqa: E402
import forecast3  # noqa: E402
import forecast5  # noqa: E402
from ml_research import events  # noqa: E402

results = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok or not detail else f": {detail}"), flush=True)
    results.append(bool(ok))
    return ok


ET = ZoneInfo("America/New_York")
TAIL = "(neither gap1 nor the book line is adjusted for this date)"          # the Researcher's ruled words (B), 10 Dec
OLD_TAILS = ("(gap1 is not raised for earnings outside the validated universe)",
             "(outside the validated universe: neither gap1 nor the book line is adjusted for these earnings)")
NOTIME_MID = "time of day not given and the date may itself be an estimate"
HEAD = "outside the validated universe; no 8-K earnings correction"
TODAY = "2026-12-10"
AT10 = datetime(2026, 12, 10, 10, 0, tzinfo=ET)          # the session has opened
AT9 = datetime(2026, 12, 10, 9, 0, tzinfo=ET)            # it has not
sess = list(events.calendar()[0])
i0 = sess.index(TODAY)
D9, D10, NEXT, PREV = sess[i0 + 9], sess[i0 + 10], sess[i0 + 1], sess[i0 - 1]
FROZEN51 = Path("C:/Claude/Trader-models/runs/ml/research/week8/checks/frozen_earnnote_d123b94e")
FROZEN_PRE = Path("C:/Claude/Trader-models/runs/ml/research/week8/checks/frozen_desk")     # forecast.py before ML5.1


def new(day, when):
    return f"next earnings {day} ({when}; Alpha Vantage calendar)"


def unraised(day, when):
    return f"Alpha Vantage calendar: earnings {day} {when} {TAIL}"


def stock(sym, iv=None, typ="STK", name="SOME COMPANY INC"):
    return {"row": ({"iv_pct": iv} if iv is not None else {}), "symbol": sym, "long_name": name, "stock_type": typ}


# ---------------------------------------------------------------- a. the words, on a temporary calendar
CSV_HEAD = "symbol,name,reportDate,fiscalDateEnding,estimate,currency,timeOfTheDay\n"
NEWEST = [("DOCU", TODAY, "post-market"), ("SAIL", NEXT, "pre-market"), ("NOTIME", NEXT, ""), ("NINE", D9, "post-market"),
          ("TEN", D10, "post-market"), ("OLD", PREV, "post-market"), ("BRK-B", NEXT, "post-market"),
          ("BF.B", NEXT, "pre-market"), ("SPYETF", NEXT, "post-market"), ("WEIRD", NEXT, "during-market"),
          ("BADDATE", "12/11/2026", "post-market"), ("PRE0", TODAY, "pre-market")]
OLDER = [("ONLYOLD", NEXT, "post-market"), ("DOCU", D9, "pre-market")]

tmp = Path(tempfile.mkdtemp(prefix="earnnote_"))
cal = tmp / "data" / "av" / "calendar"
cal.mkdir(parents=True)
(cal / "20261208.csv").write_text(CSV_HEAD + "".join(f"{s},X,{d},2026-10-31,,USD,{w}\n" for s, d, w in OLDER), encoding="utf-8")
(cal / "20261209.csv").write_text(CSV_HEAD + "".join(f"{s},X,{d},2026-10-31,,USD,{w}\n" for s, d, w in NEWEST), encoding="utf-8")

LOGGED = []
real_root, real_log = events.ROOT, forecast.LOG
events.ROOT = tmp
forecast.LOG = LOGGED.append
try:
    f = lambda doc, now=AT10: forecast._flags(doc, today=TODAY, now=now)
    exp = {
        "DOCU": f"{HEAD}; {new(TODAY, 'after close')}",
        "SAIL": f"{HEAD}; {new(NEXT, 'before open')}",
        "NOTIME": f"{HEAD}; Alpha Vantage calendar: earnings {NEXT}, {NOTIME_MID} {TAIL}",
        "NINE": f"{HEAD}; {new(D9, 'after close')}",
        "PRE0": f"{HEAD}; {unraised(TODAY, 'before open')}",
        "TEN": HEAD, "OLD": HEAD, "ONLYOLD": HEAD, "NOSUCH": HEAD,
    }
    for s, want in exp.items():
        check(f"a. {s}: {want[len(HEAD):] or '(no clause)'}", f(stock(s)) == want, f(stock(s)))
    check("a. PRE0 (before open today) at the 09:00 look: the unraised clause (the release is almost always out by then)",
          f(stock("PRE0"), AT9) == exp["PRE0"], f(stock("PRE0"), AT9))
    check("a. PRE0 at the 10:00 look: the unraised clause", f(stock("PRE0"), AT10) == exp["PRE0"], f(stock("PRE0"), AT10))
    check("a. PRE0 at 09:29:59: the unraised clause (no 09:30 switch)",
          f(stock("PRE0"), datetime(2026, 12, 10, 9, 29, 59, tzinfo=ET)) == exp["PRE0"])
    check("a. PRE0 on a later day (now 11 Dec): no clause (dated before today)",
          forecast._flags(stock("PRE0"), today=NEXT, now=datetime(2026, 12, 11, 8, 0, tzinfo=ET)) == HEAD)
    check("a. SAIL (before open tomorrow) after today's open: the new clause",
          f(stock("SAIL"), datetime(2026, 12, 10, 15, 0, tzinfo=ET)) == exp["SAIL"])
    check("a. k=0 is today, k=9 in, k=10 out (events.note's 0 <= k < 10)", D9 == sess[i0 + 9] and D10 == sess[i0 + 10])
    for s in ("BRK B", "BRK.B", "BRK-B"):
        check(f"a. {s!r} matches the calendar's BRK-B", f(stock(s)).endswith("; " + new(NEXT, "after close")), f(stock(s)))
    for s in ("BF B", "BF-B", "BF.B"):
        check(f"a. {s!r} matches the calendar's BF.B", f(stock(s)).endswith("; " + new(NEXT, "before open")), f(stock(s)))
    check("a. an ETF gets no clause", f(stock("SPYETF", typ="ETF")) ==
          "outside the validated universe (an ETF: session ranges were validated on stocks)", f(stock("SPYETF", typ="ETF")))
    check("a. an ETN gets no clause", "earnings" not in f(stock("SPYETF", typ="ETN")).split("; ", 1)[-1])
    check("a. a leveraged ETF gets no clause", "Alpha Vantage" not in f(stock("SPYETF", typ="ETF", name="DIREXION DAILY BULL 3X")))
    check("a. a bond ETF gets no clause", "Alpha Vantage" not in f(stock("SPYETF", typ="ETF", name="ISHARES 20+ YEAR TREASURY BD")))
    check("a. an implied-vol clause still comes last",
          f(stock("DOCU", iv=120)) == f"{exp['DOCU']}; implied vol 120% is above the training range (99%)", f(stock("DOCU", iv=120)))
    check("a. a symbol of '' gets no clause and no read", forecast._calendar_clause("", TODAY) == "")
    # review (10 Dec): a past holiday or weekend date maps to today's session in the count; it must stay out
    with open(cal / "20261209.csv", "a", encoding="utf-8") as fh:
        fh.write("TGIVING,X,2026-11-26,2026-10-31,,USD,\nSATPRE,X,2026-12-12,2026-10-31,,USD,pre-market\n")
        # ML5.2: the calendar-end guard (events.calendar()'s list ends on 31 Dec 2027)
        fh.write("LATE,X,2028-01-10,2027-12-31,,USD,post-market\nLATENT,X,2028-01-10,2027-12-31,,USD,\n"
                 "LASTDAY,X,2027-12-31,2027-12-31,,USD,post-market\n")
    check("a. a Thanksgiving date (26 Nov) on 27 Nov: no clause", forecast._calendar_clause("TGIVING", "2026-11-27") == "",
          forecast._calendar_clause("TGIVING", "2026-11-27"))
    check("a. a Saturday date (12 Dec) on Mon 14 Dec: no clause", forecast._calendar_clause("SATPRE", "2026-12-14") == "",
          forecast._calendar_clause("SATPRE", "2026-12-14"))
    check("a. the same Saturday date on Thu 10 Dec: in, as the calendar writes it, unraised (not a session)",
          forecast._calendar_clause("SATPRE", TODAY) == unraised("2026-12-12", "before open"),
          forecast._calendar_clause("SATPRE", TODAY))
    check("a. Thanksgiving is not a session in events.calendar()", "2026-11-26" not in sess and "2026-11-27" in sess)
    at_late = datetime(2027, 12, 20, 10, 0, tzinfo=ET)
    check("a. the session list ends on 31 Dec 2027", sess[-1] == "2027-12-31", sess[-1])
    check("a. a timed row dated 2028-01-10 seen with today = 2027-12-20: no clause (after the session list's end)",
          forecast._calendar_clause("LATE", "2027-12-20", at_late) == "", forecast._calendar_clause("LATE", "2027-12-20", at_late))
    check("a. a row with no time of day dated 2028-01-10 seen with today = 2027-12-20: no clause",
          forecast._calendar_clause("LATENT", "2027-12-20", at_late) == "", forecast._calendar_clause("LATENT", "2027-12-20", at_late))
    check("a. a timed row dated on the list's last session (31 Dec 2027) seen on 20 Dec 2027: the new clause",
          forecast._calendar_clause("LASTDAY", "2027-12-20", at_late) == new("2027-12-31", "after close"),
          forecast._calendar_clause("LASTDAY", "2027-12-20", at_late))
    check("a. nothing logged for the cases above", LOGGED == [], LOGGED)
    # today defaulting to the ET date: a row dated today after close must be in, whatever the hour
    et_today = datetime.now(ET).strftime("%Y-%m-%d")
    if et_today == TODAY:
        check("a. today=None uses the ET date (DOCU, dated today after close, is in)",
              forecast._calendar_clause("DOCU") == new(TODAY, "after close"))
    else:
        print(f"     (today=None case skipped: the ET date is {et_today}, not {TODAY})")
    check("a. now=None, today given: the clock decides only the before-open-today case (SAIL is NEXT, unaffected)",
          forecast._calendar_clause("SAIL", TODAY) == new(NEXT, "before open"))

    # ------------------------------------------------------------ b. failures
    for s in ("WEIRD", "BADDATE"):
        LOGGED.clear()
        got = f(stock(s))
        check(f"b. {s}: no clause, note as before", got == HEAD, got)
        check(f"b. {s}: one LOG line naming it", len(LOGGED) == 1 and s in LOGGED[0], LOGGED)

    def boom():
        raise OSError("calendar unreadable")
    real_cd = events._confirmed_dates
    events._confirmed_dates = boom
    LOGGED.clear()
    try:
        got = f(stock("DOCU", iv=120))
    except Exception as e:  # noqa: BLE001
        got = f"raised {e!r}"
    events._confirmed_dates = real_cd
    check("b. a failed read: note exactly as before (implied vol kept)",
          got == f"{HEAD}; implied vol 120% is above the training range (99%)", got)
    check("b. a failed read: one LOG line", len(LOGGED) == 1 and "OSError" in LOGGED[0] and "DOCU" in LOGGED[0], LOGGED)

    def bad_log(msg):
        raise RuntimeError("log down")
    forecast.LOG = bad_log
    events._confirmed_dates = boom
    try:
        got = f(stock("DOCU"))
    except Exception as e:  # noqa: BLE001
        got = f"raised {e!r}"
    events._confirmed_dates = real_cd
    check("b. a LOG that raises still costs nothing", got == HEAD, got)

    for p in cal.glob("*.csv"):
        p.unlink()
    forecast.LOG = LOGGED.append
    LOGGED.clear()
    check("b. no snapshot at all: no clause, nothing logged", f(stock("DOCU")) == HEAD and LOGGED == [], (f(stock("DOCU")), LOGGED))
finally:
    events.ROOT = real_root
    forecast.LOG = real_log

# forecast5 routes forecast.LOG to its own LOG (live.py sets forecast5.LOG to live.log each ML5 look; mcp_server to BOOK_LOG)
GOT = []
real5 = forecast5.LOG
forecast5.LOG = GOT.append
forecast.LOG("calendar clause off for X: test")
forecast5.LOG = real5
check("b. forecast.LOG reaches forecast5.LOG as set at call time", GOT == ["calendar clause off for X: test"], GOT)
check("b. forecast5.VERSION is ML5.3", forecast5.VERSION == "ML5.3")

# WORDS 1 (c), the Researcher's rulings of 10 Dec: RECORD_EARN's sentence (ML5.1's bracket, then ML5.2's ruled F, then
# S2 inside it); DESC_EARN: ML5.1's with S1 (the code raises gap1 and names a held name only for a release dated today
# after the close or the next session before the open, so a weekend or holiday date inside the night is neither)
S1_OLD = "falls between today's close and the following open, the line names it"
S1_NEW = "is today after the close or the next session before the open, the line names it"
S2_OLD = "falls between today's close and the following open (the Alpha Vantage"
S2_NEW = "is today after the close or the next session before the open (the Alpha Vantage"
OLD_C = "for a name outside that universe no date is held"                                           # before ML5.1
ML51_C = "for a name outside that universe the line uses no date, though the name's note may show the calendar's"  # ML5.1
OLD_F = ("When the earnings date this tool holds for a held name of the validated universe falls between today's close and "
         "the following open (the Alpha Vantage calendar's date, whose accuracy was not measured, else our own estimate of "
         "the date; it is read from the tool's files as last saved, so a filing since then can be missed; " + ML51_C +
         "), the line names it")
F_BRACKET = ("When the earnings date this tool holds for a held name falls between today's close and the following open (the "
             "Alpha Vantage calendar's date, whose accuracy was not measured, else, for a name of the validated universe, our "
             "own estimate of the date; it is read from the tool's files as last saved, so a filing since then can be missed; "
             "for a stock outside that universe the line uses only a calendar date with a time of day), the line names it")
NEW_F = ("When the earnings date this tool holds for a held name is today after the close or the next session before the "
         "open (the Alpha Vantage calendar's date, whose accuracy was not measured, else, for a name of the validated "
         "universe, our own estimate of the date; it is read from the tool's files as last saved, so a filing since then can "
         "be missed; for a stock outside that universe the line uses only a calendar date with a time of day), the line "
         "names it")
check("c'. the ruled sentence is the ruled bracket's with exactly S2 applied",
      F_BRACKET.count(S2_OLD) == 1 and NEW_F == F_BRACKET.replace(S2_OLD, S2_NEW))
old5 = (FROZEN51 / "forecast5.py").read_text(encoding="utf-8")
old_rec = next(x for x in old5.splitlines() if x.startswith("RECORD_EARN = "))
old_desc = next(x for x in old5.splitlines() if x.startswith("DESC_EARN = "))
rec51 = ast.literal_eval(old_rec.split("=", 1)[1].strip())
check("c'. RECORD_EARN: ML5.1's sentence replaced by the ruled one (the bracket and S2), nothing else changed",
      NEW_F in forecast5.RECORD_EARN and OLD_F not in forecast5.RECORD_EARN and ML51_C not in forecast5.RECORD_EARN
      and OLD_C not in forecast5.RECORD_EARN and S2_OLD not in forecast5.RECORD_EARN and rec51.count(OLD_F) == 1
      and forecast5.RECORD_EARN == rec51.replace(OLD_F, NEW_F))
check("c'. the record served on request carries the new sentence and neither old bracket",
      NEW_F in forecast5.TRACK_RECORD and OLD_C not in forecast5.TRACK_RECORD and ML51_C not in forecast5.TRACK_RECORD)
desc51 = ast.literal_eval(old_desc.split("=", 1)[1].strip())
check("c'. DESC_EARN is ML5.1's (frozen_earnnote_d123b94e) with exactly S1 applied",
      desc51.count(S1_OLD) == 1 and forecast5.DESC_EARN == desc51.replace(S1_OLD, S1_NEW)
      and S1_OLD not in forecast5.DESC_EARN)
check("c'. no semicolon inside a clause (the note joins its parts with '; ')",
      ";" not in TAIL and ";" not in NOTIME_MID and ";" not in "Alpha Vantage calendar: earnings")
check("c'. forecast.AV_OUTSIDE is the ruled bracket", forecast.AV_OUTSIDE == TAIL, forecast.AV_OUTSIDE)

# ---------------------------------------------------------------- c. gap1: the new clause is the validated name's
nights = [(sess[i0 + k], sess[i0 + k + 1]) for k in range(-2, 11)]
row = "DOCU 250.1 2.1(1.5-3.2) 2.4 3.0 120 0.4 0.012 "
bad, n_cmp, n_earn = [], 0, 0
for d in sess[i0 - 2:i0 + 12]:
    for w in ("post-market", "pre-market"):
        conf = {"DOCU": (d, w)}
        got = forecast._calendar_clause("DOCU", TODAY, AT9, conf)
        val = events.note(events.calendar_fields(d, w, TODAY, []))      # a validated name's note on the same row, no 8-K
        want = unraised(d, "before open") if (d == TODAY and w == "pre-market") else val    # today's before-open: past
        if got != want:
            bad.append((d, w, got, val))
        for n in nights:
            if d == TODAY and w == "pre-market" and n[0] < TODAY:
                continue        # that night ended at today's open, before any look; forecast4's night starts on the look's day
            n_cmp += 1
            a, b = forecast3._earn(row + HEAD + "; " + got, n), forecast3._earn(row + "; " + val, n)
            n_earn += a == "earn"
            if a != b:
                bad.append((d, w, n, a, b))
check(f"c. on {n_cmp} clause-nights, the outside clause equals events.note's validated clause byte for byte and "
      f"forecast3._earn gives the same kind ({n_earn} raised as 'earn')", not bad and n_earn > 0, bad[:3])
# every unraised wording the code can print (B1, B2, B3), on session dates and on weekend and holiday dates
clauses = [unraised(d, w) for d in (TODAY, NEXT, PREV, D9, "2026-12-12", "2026-12-13", "2026-12-25")
           for w in ("after close", "before open")] + [f"Alpha Vantage calendar: earnings {d}, {NOTIME_MID} {TAIL}"
                                                       for d in (TODAY, NEXT, "2026-12-12")]
check("c. no unraised clause matches forecast3.CAL or EST",
      all(not forecast3.CAL.findall(c) and not forecast3.EST.findall(c) for c in clauses))
same = all(forecast3._earn(row + HEAD + "; " + c, n) == forecast3._earn(row + HEAD, n) is None for c in clauses for n in nights)
check(f"c. forecast3._earn is None with and without each unraised clause on {len(nights)} nights (gap1's multiplier unchanged)", same)
src = (ROOT / "ml4_test.py").read_text(encoding="utf-8")
node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "BANNED")
import re  # noqa: E402
banned = [re.compile(p, re.I) for p in ast.literal_eval(node.value)]
allc = clauses + [new(d, w) for d in (TODAY, NEXT, D9) for w in ("after close", "before open")] + [NEW_F]
hits = [(c, b.pattern) for c in allc for b in banned if b.search(c)]
check(f"c. no banned phrase in any clause or in the ruled RECORD_EARN sentence ({len(banned)} patterns of ml4_test)", not hits, hits)

# ---------------------------------------------------------------- d. real rows against ML5.1's final forecast.py
spec = importlib.util.spec_from_file_location("forecast_ml51", FROZEN51 / "forecast.py")
fm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fm)
spec0 = importlib.util.spec_from_file_location("forecast_pre51", FROZEN_PRE / "forecast.py")
f0 = importlib.util.module_from_spec(spec0)
spec0.loader.exec_module(f0)
check("d. the pre-ML5.1 copy has no calendar clause and ML5.1's has the old bracket",
      not hasattr(f0, "_calendar_clause") and fm.AV_OUTSIDE == OLD_TAILS[1])
OND = Path("C:/Claude/Trader/runs/ml/forecast/ondemand")
n = same_n = with_n = bad = 0
n0 = same0 = ins0 = bad0 = 0
kinds = {}
fired, problems, problems0 = {}, [], []
newest = sorted((Path("C:/Claude/Trader/data/av/calendar")).glob("*.csv"))[-1].stem
SET = set(sess)
T51 = re.escape(OLD_TAILS[1])
RX51 = re.compile(r"Alpha Vantage calendar: earnings (\d{4}-\d{2}-\d{2})(?: (after close|before open)|, " + re.escape(NOTIME_MID)
                  + r") " + T51)


def expected(o, look_day, at):
    """ML5.2's note from ML5.1's: its one calendar clause replaced as designed (A on a session date with a time of day, but
    a before-open date equal to the look day; otherwise the same words with the ruled bracket)."""
    m = list(RX51.finditer(o))
    if len(m) != 1:
        return None, None
    day, w = m[0].group(1), m[0].group(2)
    if w is None:
        rep, kind = f"Alpha Vantage calendar: earnings {day}, {NOTIME_MID} {TAIL}", "B1"
    elif day not in SET:
        rep, kind = unraised(day, w), "B3"
    elif w == "before open" and day == look_day:
        rep, kind = unraised(day, w), "B2"
    else:
        rep, kind = new(day, w), "A"
    return o[:m[0].start()] + rep + o[m[0].end():], kind


for d in sorted(p for p in OND.iterdir() if p.is_dir() and p.name >= "20261127"):
    look_day = next(s for s in sess if s.replace("-", "") > d.name)
    at = datetime(*map(int, look_day.split("-")), 10, 0, tzinfo=ET)
    for p in sorted(d.glob("*.json")):
        try:
            import json
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if doc.get("v") != forecast.ONDEMAND_V or "close" not in (doc.get("row") or {}):
            continue
        n += 1
        o, w = fm._flags(doc, today=look_day), forecast._flags(doc, today=look_day, now=at)
        if any(t in w for t in OLD_TAILS):
            bad += 1
            problems.append(("old bracket", p.name, w))
            continue
        if o == w:
            same_n += 1
        else:
            want, kind = expected(o, look_day, at)
            if want == w:
                with_n += 1
                kinds[kind] = kinds.get(kind, 0) + 1
                fired.setdefault(look_day, []).append(f"{doc['symbol']}: {kind}")
            else:
                bad += 1
                problems.append((p.name, o, w))
        # d0 (theirs's part d, against forecast.py before ML5.1; the clock's date there, as in that part)
        n0 += 1
        o0 = f0._flags(doc)
        k = o0.find("no 8-K earnings correction")
        cut = k + len("no 8-K earnings correction")
        ins = w[cut:len(w) - len(o0) + cut] if k >= 0 else None
        if o0 == w:
            same0 += 1
        elif (k >= 0 and w[:cut] == o0[:cut] and w[len(w) - len(o0) + cut:] == o0[cut:]
              and (re.fullmatch(r"; next earnings \d{4}-\d{2}-\d{2} \((?:after close|before open); Alpha Vantage calendar\)", ins)
                   or (ins.startswith("; Alpha Vantage calendar: ") and ins.endswith(TAIL) and ins.count(";") == 1))):
            ins0 += 1
        else:
            bad0 += 1
            problems0.append((p.name, o0, w))
check(f"d. {n} real on-demand rows (as of 27 Nov-8 Dec), snapshot {newest}, at 10:00 ET of each look day: {same_n} byte "
      f"for byte as ML5.1, {with_n} with ML5.1's one calendar clause replaced as designed ({kinds}), {bad} otherwise; "
      f"no old bracket", n > 0 and bad == 0 and same_n + with_n == n, problems[:3])
for day, xs in sorted(fired.items()):
    print(f"     look day {day}: " + "; ".join(xs))
check(f"d0. the same {n0} rows against forecast.py before ML5.1 (frozen_desk): {same0} byte for byte, {ins0} with one "
      f"clause after 'no 8-K earnings correction', {bad0} otherwise", n0 > 0 and bad0 == 0 and same0 + ins0 == n0, problems0[:3])

# ---------------------------------------------------------------- e. ML5.3: one stock test; the cost-only row's clause
import forecast5 as _f5  # noqa: E402
tmp_e = Path(tempfile.mkdtemp(prefix="earnnote_e_"))
cal_e = tmp_e / "data" / "av" / "calendar"
cal_e.mkdir(parents=True)
(cal_e / "20261209.csv").write_text(CSV_HEAD + "".join(f"{s},X,{d},2026-10-31,,USD,{w}\n" for s, d, w in
                                    [("DOCU", TODAY, "post-market"), ("SPYETF", NEXT, "post-market"), ("NOTIME", NEXT, ""),
                                     ("PRE0", TODAY, "pre-market"), ("WEIRD", NEXT, "during-market")]), encoding="utf-8")
ond = tmp_e / "ondemand"
DOCS = {("20261209", "STKA"): {"stock_type": "STK", "long_name": "A INC"},
        ("20261209", "ETFB"): {"stock_type": "ETF", "long_name": "B FUND"},
        ("20261208", "OLDETF"): {"stock_type": "ETF", "long_name": "OLD FUND"},
        ("20261211", "FUTETF"): {"stock_type": "ETF", "long_name": "LATER FUND"},
        ("20261208", "FLIP"): {"stock_type": "ETF", "long_name": "FLIP"},
        ("20261209", "FLIP"): {"stock_type": "STK", "long_name": "FLIP INC"},
        ("20261208", "LISTY"): {"stock_type": "ETF", "long_name": "L FUND"},
        ("20261209", "SPYETF"): {"stock_type": "ETF", "long_name": "SOME ETF TRUST"},
        ("20261209", "BONDY"): {"stock_type": "ETF", "long_name": "ISHARES 20+ YEAR TREASURY BOND ETF"}}
for (d, s), doc in DOCS.items():
    (ond / d).mkdir(parents=True, exist_ok=True)
    (ond / d / f"{s}.json").write_text(json.dumps(dict(doc, symbol=s, row={})), encoding="utf-8")
(ond / "20261209" / "LISTY.json").write_text("[]", encoding="utf-8")         # not an object: the older document decides
real_ond, real_root_e, real_log_e = forecast.ONDEMAND, events.ROOT, forecast.LOG
forecast.ONDEMAND, events.ROOT = ond, tmp_e
LOGGED_E = []
forecast.LOG = LOGGED_E.append
try:
    import trader  # noqa: E402
    etf_name = sorted(trader.etfs())[0]
    want = {"STKA": True, "ETFB": False, "OLDETF": False, "FUTETF": True, "FLIP": True, "LISTY": False, "BONDY": False,
            etf_name: False, "TLT": False, "ZZQQ": True}
    got = {s: forecast.outside_stock(s, "20261209") for s in want}
    check("e. outside_stock: the newest document on or before as_of decides (FLIP: STK over an older ETF; FUTETF's later "
          "document ignored; LISTY's non-object skipped for the older ETF), else the ETF list and bondfx, else a stock",
          got == want, {s: (got[s], want[s]) for s in want if got[s] != want[s]})
    check("e. forecast5._outside_stock is forecast.outside_stock on every case",
          all(_f5._outside_stock(s, "20261209") == forecast.outside_stock(s, "20261209") for s in want))
    check("e. a scored row's _flags reads its document as outside_stock does (_doc_is_stock)",
          all(("no 8-K earnings correction" in forecast._flags(dict(DOCS[("20261209", s)], symbol=s, row={}), today=TODAY,
                                                               now=AT10)) == forecast.outside_stock(s, "20261209")
              for s in ("STKA", "ETFB", "SPYETF", "BONDY")))

    def o_row(sym):
        return {"symbol": sym, "price": 250.0, "spread_bps": 5, "spread_bps_10": 3, "spread_bps_90": 9, "cost_bps": 12,
                "cost_bps_10": 8, "cost_bps_90": 20, "tier": "B", "adv_usd_m": 80}

    def old_line(o, why, sess):       # ML5.2's cost-only line, as forecast.run built it
        f = lambda x: "na" if x is None else f"{x:g}"
        return (f"{o['symbol']} {f(o.get('price'))} na na na {f(o['spread_bps'])}({f(o['spread_bps_10'])}-"
                f"{f(o['spread_bps_90'])}) {f(o['cost_bps'])}({f(o['cost_bps_10'])}-{f(o['cost_bps_90'])}) "
                f"{o['tier']} {f(o['adv_usd_m'])}{' na na' if sess else ''} na na "
                f"{why.get(o['symbol'], 'not in the risk universe')}; cost from live data (rough)")

    why = {"DOCU": "risk columns skipped (time cap)", "SPYETF": "risk columns skipped (time cap)"}
    for sess_ in ({}, {"X": 1}):
        line = forecast._cost_only_line(o_row("DOCU"), why, "20261209", sess_, TODAY, AT10)
        check(f"e. a time-capped outside stock's cost-only row (sess {'on' if sess_ else 'off'}) gets the clause after its "
              f"note, the rest byte for byte ML5.2's", line == old_line(o_row("DOCU"), why, sess_) + "; " +
              new(TODAY, "after close"), line)
        check("e. ... and forecast3._earn raises gap1 on it for tonight as for a validated name",
              forecast3._earn(line, (TODAY, NEXT)) == "earn" and forecast3._earn(line, (PREV, TODAY)) is None)
    for s, w in (("SPYETF", "an ETF by its document"), ("ZZQQ", "a stock with no calendar row")):
        check(f"e. {w}: the cost-only row exactly as ML5.2's",
              forecast._cost_only_line(o_row(s), why, "20261209", {}, TODAY, AT10) == old_line(o_row(s), why, {}))
    check("e. a no-time row and today's before-open row give the unraised clause on a cost-only row too",
          forecast._cost_only_line(o_row("NOTIME"), why, "20261209", {}, TODAY, AT10).endswith(
              f"; Alpha Vantage calendar: earnings {NEXT}, {NOTIME_MID} {TAIL}")
          and forecast._cost_only_line(o_row("PRE0"), why, "20261209", {}, TODAY, AT9).endswith("; " + unraised(TODAY, "before open")))
    LOGGED_E.clear()
    weird = forecast._cost_only_line(o_row("WEIRD"), why, "20261209", {}, TODAY, AT10)
    check("e. an unwordable row: the cost-only row as before, one LOG line",
          weird == old_line(o_row("WEIRD"), why, {}) and len(LOGGED_E) == 1 and "WEIRD" in LOGGED_E[0], (weird, LOGGED_E))
    real_os = forecast.outside_stock

    def boom(*a, **k):
        raise OSError("ondemand unreadable")
    forecast.outside_stock = boom
    LOGGED_E.clear()
    try:
        got_b = forecast._cost_only_line(o_row("DOCU"), why, "20261209", {}, TODAY, AT10)
    except Exception as e:  # noqa: BLE001
        got_b = f"raised {e!r}"
    forecast.outside_stock = real_os
    check("e. a failed stock test: the cost-only row as before, one LOG line, never raised",
          got_b == old_line(o_row("DOCU"), why, {}) and len(LOGGED_E) == 1 and "OSError" in LOGGED_E[0], (got_b, LOGGED_E))

    def bad_log(msg):
        raise RuntimeError("log down")
    forecast.LOG = bad_log
    forecast.outside_stock = boom
    try:
        got_c = forecast._cost_only_line(o_row("DOCU"), why, "20261209", {}, TODAY, AT10)
    except Exception as e:  # noqa: BLE001
        got_c = f"raised {e!r}"
    forecast.outside_stock = real_os
    check("e. a LOG that raises still costs nothing", got_c == old_line(o_row("DOCU"), why, {}), got_c)
finally:
    forecast.ONDEMAND, events.ROOT, forecast.LOG = real_ond, real_root_e, real_log_e

print(f"\n{sum(results)} of {len(results)} passed")
sys.exit(0 if all(results) else 1)
