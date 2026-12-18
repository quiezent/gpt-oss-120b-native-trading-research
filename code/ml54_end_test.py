"""ML5.4 items T, B and E (week8/DECEMBER_PREREG.md "ML5.4"; words week8/ml54/words.py, third version, whose copy is
ml_research/ml54_harness/words.py): the to_end line, the book to the last day and the held names' earnings dates up to
it. Run from any folder that holds this tree:

    C:/Claude/Trader/.venv/Scripts/python.exe -B ml54_end_test.py

Offline and $0 (the harness is ml_research/ml54_harness, found from this file's own location: harness.py, replay_c.py,
words.py, book_to_end.py (a copy of week8/ml54/bt_book's) and fixtures/map_out.json (a copy of week8/ml54/map_earn's)):
no network, no broker (a stub tws module; the real one is never imported), writes refused outside a fresh
tempfile.mkdtemp() folder, removed at exit (nothing is written under the folder this runs from); data, caches, SEC files,
calendar snapshots and look records are read from C:/Claude/Trader as they are. forecast4.run is stubbed to return a
recorded table (forecast4's text rebuilt from a look record), so nothing here samples a model or reads a gateway. The
clock is the harness's (set_now). The frozen base (FROZEN, read only) is copied into the scratch folder; if FROZEN does
not exist, every check that needs it prints a line starting with "skipped" and the others still run.
Third build (words.py third version): part (d) adds the upper bound of 2 to 6 from both sides (N = 6 and N = 7); the
harness moved into ml_research/ml54_harness. Parts (a)-(i) as the build brief names them, with (a) the replaced older
strings, (i) the description and record ML5 serves and the import check of the older strings, (d) T's rows and earnings
mark by the new rule, (e) no LOG line in the no-history case, (k) the record with no book, (z) the one self-check of the
tree (its top-level files and ml_research/) against the frozen base. Prints PASS/FAIL lines and a final count; exits 1
on a failure.
Fourth build (words.py fourth version): (f) "100%" in the two earnings sentences when every held name is in the sum
(change c), gap 7 (a covered and an outside held name dated night[1] before the open are tonight's, not "ahead") and a
malformed last_day keeping tonight's read; (k) gap 8 (a forced failure in T, B or E costs that piece only, one LOG line).
"""

import ast
import atexit
import bisect
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
import types
from datetime import date, datetime, time as dtime
from pathlib import Path

FROZEN = Path("C:/Claude/Trader-models/runs/ml/research/week8/checks/frozen_dec_331359fb")   # read only; the one place to change it
ROOT = Path(__file__).resolve().parent                    # the tree
HARN = ROOT / "ml_research" / "ml54_harness"              # harness.py, replay_c.py, words.py, book_to_end.py, fixtures/
SCRATCH = Path(tempfile.mkdtemp(prefix="ml54_end_")).resolve()
atexit.register(shutil.rmtree, SCRATCH, ignore_errors=True)
assert ROOT not in SCRATCH.parents, SCRATCH
BUILD = SCRATCH                                           # base/ (the frozen base's copy), out/, tmp/
(SCRATCH / "out").mkdir()
BASE_OK = FROZEN.is_dir()
if BASE_OK:
    shutil.copytree(FROZEN, SCRATCH / "base")
sys.path.insert(0, str(HARN))
import harness  # noqa: E402

NS = harness.setup(ROOT, SCRATCH)
f3, f4, f5, trader, events = NS.forecast3, NS.forecast4, NS.forecast5, NS.trader, NS.events
import live  # noqa: E402
import ml_tools  # noqa: E402
import tools  # noqa: E402

assert Path(live.__file__).resolve().parent == ROOT
LIVE_LOG = []
live.log = lambda m: LIVE_LOG.append(m)
ET = harness.ET
N_PASS, FAILS, SKIPPED = [0], [], []


def check(name, good, detail=""):
    if good:
        N_PASS[0] += 1
        print("PASS " + name)
    else:
        FAILS.append(name)
        print("FAIL " + name + (f": {str(detail)[:1500]}" if detail != "" else ""))


def skip(name):
    SKIPPED.append(name)
    print(f"skipped {name}" + ("" if BASE_OK else f" (needs the frozen base; {FROZEN} does not exist)"))


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


WORDS = load_mod("ml54_words", HARN / "words.py")
REF = load_mod("book_to_end_ref", HARN / "book_to_end.py")


class GW:
    """The gateway stub: no attribute at all (hasattr(gw, "forecast_provider") is False, as on a live look)."""

    def __getattr__(self, name):
        raise AttributeError(f"stub gateway: no {name}")


def rec(day, name):
    return json.loads((harness.LIVE / "runs" / "live" / day / f"{name}.json").read_text(encoding="utf-8"))


def fcalls(r):
    return [t for t in r.get("trace") or [] if isinstance(t, dict) and t.get("tool") == "forecast"
            and isinstance(t.get("result"), str)]


CANNED = [None]
f4.run = lambda gw, args, sleeve_value=None, look=None: CANNED[0]
CAL = events.calendar()[0]
HEAD = f5.BOOK_HEAD
TO = "to_end ±(10-90): "
B_MARK = "Held fixed to the close of "
E_MARK, E_NA = "Earnings dates of held names in this tool's notes", f5.BOOK_AHEAD_NA


def sess_after(d, k):
    i = bisect.bisect_left(CAL, d)
    return CAL[i + k]


def lines_of(text, prefix):
    return [x for x in text.split("\n") if x.startswith(prefix)]


def run(args, book, look, now=datetime(2026, 12, 11, 15, 30, tzinfo=ET)):
    harness.set_now(now)
    return f5.run(GW(), args, look=look, book=book)


# ======================================================================== (a) the words
NAMES = ["TOEND_LINE", "TOEND_ITEM", "TOEND_ITEM_EARN", "TOEND_Q", "BOOK_END", "BOOK_END_NOQ", "BOOK_AHEAD",
         "BOOK_AHEAD_ITEM", "BOOK_AHEAD_NA", "DESC_END", "RECORD_TOEND", "RECORD_BOOK_END", "RECORD_HALF",
         "DESC_SESSION_OLD", "DESC_SESSION_NEW", "RECORD_OLD_HALF", "RECORD_NEW_HALF"]
for k in NAMES:
    check(f"(a) {k} equals words.py character for character", getattr(f5, k, None) == getattr(WORDS, k), k)
ALL_W = {k for k in dir(WORDS) if k.isupper()}
H_W = {k for k in ALL_W if k.startswith("HALF_")}
check("(a) words.py's constants are T, B, E and the text (all in forecast5) and H's (the other build's, not here)",
      ALL_W == set(NAMES) | H_W and not any(hasattr(f5, k) for k in H_W), sorted(ALL_W - set(NAMES) - H_W))
check("(a) VERSION is ML5.4", f5.VERSION == "ML5.4", f5.VERSION)

# ======================================================================== (i) description and record
import forecast as _fc  # noqa: E402
_fc.LOG = lambda m: harness.LOGS.append("forecast: " + m)
NM_I = ["(i) description5 is the base's plus DESC_END",
        "(i) the tool's description (SPEC) is the base's with DESC_SESSION_OLD replaced by DESC_SESSION_NEW, plus DESC_END; "
        "parameters unchanged",
        "(i) TRACK_RECORD is the base's with RECORD_OLD_HALF replaced by RECORD_NEW_HALF, plus the three bullets, each on its "
        "own line",
        "(i) ML4's own module text is not edited (forecast4.DESCRIPTION, forecast4.TRACK_RECORD equal the frozen base's)"]
if BASE_OK:
    BASE5 = load_mod("forecast5_base", SCRATCH / "base" / "forecast5.py")   # imports this tree's forecast, 3 and 4 (identical)
    check(NM_I[0], f5.description5(f5.DESC_MEASURED_FIGURES) == BASE5.description5(BASE5.DESC_MEASURED_FIGURES) + WORDS.DESC_END)
    check(NM_I[1],
          BASE5.SPEC["description"].count(WORDS.DESC_SESSION_OLD) == 1
          and f5.SPEC["description"] == BASE5.SPEC["description"].replace(WORDS.DESC_SESSION_OLD, WORDS.DESC_SESSION_NEW)
          + WORDS.DESC_END and f5.SPEC["parameters"] == BASE5.SPEC["parameters"]
          and f5.DESCRIPTION5 == BASE5.DESCRIPTION5.replace(WORDS.DESC_SESSION_OLD, WORDS.DESC_SESSION_NEW) + WORDS.DESC_END
          and WORDS.DESC_SESSION_OLD not in f5.SPEC["description"])
    check(NM_I[2], BASE5.TRACK_RECORD.count(WORDS.RECORD_OLD_HALF) == 1
          and f5.TRACK_RECORD == BASE5.TRACK_RECORD.replace(WORDS.RECORD_OLD_HALF, WORDS.RECORD_NEW_HALF) + "\n"
          + WORDS.RECORD_TOEND + "\n" + WORDS.RECORD_BOOK_END + "\n" + WORDS.RECORD_HALF
          and WORDS.RECORD_OLD_HALF not in f5.TRACK_RECORD)
    BASE4 = load_mod("forecast4_base", SCRATCH / "base" / "forecast4.py")
    check(NM_I[3], f4.DESCRIPTION == BASE4.DESCRIPTION and f4.TRACK_RECORD == BASE4.TRACK_RECORD
          and WORDS.DESC_SESSION_OLD in f4.DESCRIPTION and WORDS.RECORD_OLD_HALF in f4.TRACK_RECORD)
else:
    BASE5 = BASE4 = None
    for _nm in NM_I:
        skip(_nm)
_src5 = (ROOT / "forecast5.py").read_text(encoding="utf-8")
for what, attr, old_s, times in (("DESC_SESSION_OLD", "DESCRIPTION", WORDS.DESC_SESSION_OLD, 0),
                                 ("DESC_SESSION_OLD", "DESCRIPTION", WORDS.DESC_SESSION_OLD, 2),
                                 ("RECORD_OLD_HALF", "TRACK_RECORD", WORDS.RECORD_OLD_HALF, 0),
                                 ("RECORD_OLD_HALF", "TRACK_RECORD", WORDS.RECORD_OLD_HALF, 2),
                                 ("RECORD_OLD_HALF", "TRACK_RECORD", WORDS.RECORD_OLD_HALF, 1)):
    saved = getattr(f4, attr)
    setattr(f4, attr, saved.replace(old_s, "") if times == 0 else saved + " " + old_s if times == 2 else saved)
    try:
        m = types.ModuleType(f"f5_import_check_{what}_{times}")
        m.__file__ = str(ROOT / "forecast5.py")
        exec(compile(_src5, str(ROOT / "forecast5.py"), "exec"), m.__dict__)
        raised = None
    except ImportError as e:
        raised = str(e)
    finally:
        setattr(f4, attr, saved)
    check(f"(i) import check: {what} {times} time(s) in forecast4.{attr} {'stops the import' if times != 1 else 'imports'}",
          (raised is not None and f"forecast4.{attr}" in raised and f"occurs {times} times" in raised) if times != 1
          else raised is None, raised)
check("(i) no new word in the record or description has a brace or a newline",
      all("{" not in x and "}" not in x and "\n" not in x for x in (WORDS.DESC_END, WORDS.RECORD_TOEND,
                                                                    WORDS.RECORD_BOOK_END, WORDS.RECORD_HALF)))
if BASE_OK:
    check("(i) the base module's other words are unchanged",
          all(getattr(f5, k) == getattr(BASE5, k) for k in dir(BASE5) if k.isupper()
              and isinstance(getattr(BASE5, k), (str, dict)) and k not in ("VERSION", "DESCRIPTION5", "TRACK_RECORD", "SPEC")),
          [k for k in dir(BASE5) if k.isupper() and isinstance(getattr(BASE5, k), (str, dict))
           and k not in ("VERSION", "DESCRIPTION5", "TRACK_RECORD", "SPEC") and getattr(f5, k) != getattr(BASE5, k)])
else:
    skip("(i) the base module's other words are unchanged")
_sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def _files(root):
    """The code area the frozen base holds: the root's own files and everything under ml_research/ (never a recursive
    walk of the whole root: from a repository root that would reach runs/, data/ and .venv/)."""
    out = {p.name: _sha(p) for p in root.iterdir() if p.is_file()}
    out.update({p.relative_to(root).as_posix(): _sha(p) for p in (root / "ml_research").rglob("*")
                if p.is_file() and "__pycache__" not in p.parts})
    return out


# (z) THE self-check (one, for both ML5.4 test files): the tree differs from the frozen base only in these files
HARN_FILES = {"ml_research/ml54_harness/" + x for x in ("harness.py", "half_runner.py", "replay_c.py", "words.py",
                                                         "book_to_end.py", "fixtures/map_out.json")}
ALLOWED = {"forecast.py", "forecast3.py", "forecast4.py", "forecast5.py", "live.py", "ml54_half_test.py", "ml54_end_test.py",
           "ml_research/staleness_test.py", "forecast_earnnote_test.py", "ml5_wiring_test.py"} | HARN_FILES
# A build-only check: in a repository (a root with a .git entry) other branches change other files, so it is skipped there.
if BASE_OK and not (ROOT / ".git").exists():
    _fz, _tr = _files(SCRATCH / "base"), _files(ROOT)
    _differ = sorted(k for k in set(_fz) | set(_tr) if _fz.get(k) != _tr.get(k))
    check(f"(z) the tree differs from the frozen base only in {sorted(ALLOWED)} ({len(_fz)} frozen files, {len(_tr)} in the "
          f"tree; differing: {_differ})", set(_differ) <= ALLOWED and not (set(_fz) - set(_tr))
          and {"forecast.py", "forecast5.py"} <= set(_differ) and HARN_FILES <= set(_tr), _differ)
else:
    skip("(z) the tree differs from the frozen base only in the named files (a build-only check: no frozen base here, or "
         "this root is a repository)")

# ======================================================================== a recorded table and book (11 Dec 15:00, cand3b-ml)
R = rec("2026-12-11", "cand3b-ml-1500")
C = fcalls(R)[0]
TEXT = harness.f4_text_of(C["result"], f4.TRACK_RECORD)
ARGS, ST = C["args"], R["state"]
check("fixture: the recorded table (MU with a calendar date, XLE, AMD, NVDA) and its state",
      TEXT.split("\n")[0].startswith("as of the close of 2026-12-10") and any(x.startswith("MU ") for x in TEXT.split("\n"))
      and isinstance(ST.get("positions"), list), ARGS)
CANNED[0] = TEXT

# ======================================================================== (b) the days, through live.book_for
META = {"ml": True, "ml_tool": "ML5", "last_day": "2026-12-24"}
DAYS = [date(2026, 12, d) for d in (14, 15, 16, 17, 18, 21, 22, 23, 24, 28, 29, 30, 31)]
WANT_N = {date(2026, 12, 17): 5, date(2026, 12, 18): 4, date(2026, 12, 21): 3, date(2026, 12, 22): 2, date(2026, 12, 23): 1}
OUTS = {}
for d in DAYS:
    at = datetime.combine(d, dtime(10, 30), tzinfo=ET)
    book = live.book_for("cand3b-ml", META, ST, d, live.close_time(d), at)
    book_no = live.book_for("cand3b-ml", {"ml": True, "ml_tool": "ML5"}, ST, d, live.close_time(d), at)
    now = datetime.combine(d, dtime(10, 30), tzinfo=ET)
    o = run(ARGS, book, f"b-{d}", now) if book is not None else None
    o_no = run(ARGS, book_no, f"b-no-{d}", now) if book_no is not None else None
    base = run(ARGS, {k: v for k, v in book.items() if k != "last_day"}, f"b-base-{d}", now) if book is not None else None
    OUTS[d] = (book, o, o_no, base)
    t_on, b_on, e_on = d in (date(2026, 12, 17), date(2026, 12, 18), date(2026, 12, 21), date(2026, 12, 22)), \
        d in (date(2026, 12, 17), date(2026, 12, 18), date(2026, 12, 21), date(2026, 12, 22)), \
        date(2026, 12, 17) <= d <= date(2026, 12, 23)
    has_ld = book is not None and "last_day" in book
    check(f"(b) {d:%a %d %b}: the book carries last_day exactly on a told day before the last day",
          has_ld == (date(2026, 12, 17) <= d <= date(2026, 12, 23)) and (book is None) == (d >= date(2026, 12, 24))
          and (not has_ld or book["last_day"] == "2026-12-24"), book and book.get("last_day"))
    if has_ld:
        check(f"(b) {d:%a %d %b}: N = {WANT_N[d]}", f5.n_after(book["today"], book["last_day"]) == WANT_N[d],
              f5.n_after(book["today"], book["last_day"]))
    if o is None:
        check(f"(b) {d:%a %d %b}: no book on and after the last day (book_for), so nothing new", d >= date(2026, 12, 24))
        continue
    bl = lines_of(o, HEAD)
    check(f"(b) {d:%a %d %b}: T {'on' if t_on else 'off'}", (len(lines_of(o, TO)) == 1) == t_on, lines_of(o, TO))
    check(f"(b) {d:%a %d %b}: B {'on' if b_on else 'off'}", (len(bl) == 1 and B_MARK in bl[0]) == b_on, bl)
    check(f"(b) {d:%a %d %b}: E {'on' if e_on else 'off'} (here the NA sentence: the recorded table is as of 10 Dec)",
          (len(bl) == 1 and (E_MARK in bl[0] or E_NA in bl[0])) == e_on, bl)
    check(f"(b) {d:%a %d %b}: without a last day in sleeves.json, the output is the same as without the key",
          o_no == base, (o_no or "")[-600:])
    if not (t_on or e_on):
        check(f"(b) {d:%a %d %b}: byte-identical to the book without last_day", o == base)
    else:                                       # (h) the base text plus the T line, and the book line extended
        bb = lines_of(base, HEAD)
        ol, bl_ = o.split("\n"), base.split("\n")
        if t_on:
            i = ol.index(lines_of(o, TO)[0])
            check(f"(b,h) {d:%a %d %b}: the to_end line sits after the last row and before the book line, one line",
                  ol[:i] + ol[i + 1:] != bl_ and len(ol) == len(bl_) + 1 and ol[i + 1].startswith(HEAD)
                  and ol[i - 1] == bl_[i - 1] and "\n" not in ol[i], (ol[i - 1:i + 2]))
        check(f"(b,h) {d:%a %d %b}: the book line is the base's line with sentences appended, no newline",
              len(bb) == 1 and len(bl) == 1 and bl[0].startswith(bb[0] + " ") and "\n" not in bl[0], (bb, bl))
# nothing after the last day; nothing on 16 Dec; a book of today 24 Dec with a last_day of 24 Dec gives nothing
for d in (date(2026, 12, 28), date(2026, 12, 31)):
    told = live.end_told(META, d)
    check(f"(b) {d:%a %d %b}: after the last day no book (book_for) and not told", OUTS[d][0] is None and not told)
bk24 = dict(OUTS[date(2026, 12, 23)][0], today="2026-12-24", next_open="2026-12-28", last_day="2026-12-24")
base24 = dict(bk24)
del base24["last_day"]
check("(b) a book dated on its last day (book_for never makes one) prints nothing new",
      run(ARGS, bk24, "b24a", datetime(2026, 12, 24, 10, 30, tzinfo=ET)) == run(ARGS, base24, "b24b",
                                                                                 datetime(2026, 12, 24, 10, 30, tzinfo=ET)))
bk_after = dict(bk24, today="2026-12-28", next_open="2026-12-29")
base_after = {k: v for k, v in bk_after.items() if k != "last_day"}
check("(b) a book dated after its last day prints nothing new",
      run(ARGS, bk_after, "b28a") == run(ARGS, base_after, "b28b"))
NEWLOG = [x for x in harness.LOGS + LIVE_LOG if "last day" in x or "last-day" in x or "to_end" in x]
check("(b) no LOG line from the new code on these days (forecast5.LOG is live.log's here: book_for sets it)", not NEWLOG,
      NEWLOG[-5:])

# ======================================================================== (d) T: arithmetic, rows, marks, every table
HDR = next(x for x in TEXT.split("\n") if x.startswith("sym close range1"))
PRE = TEXT.split("\n")[:TEXT.split("\n").index(HDR)]


def table(rows):
    return "\n".join(PRE + [HDR] + rows) + "\n\n" + f4.TRACK_RECORD


def fmt_ind(x):
    """An independent formatter of the table's ± figures: two decimals, trailing zeros and point dropped."""
    s = "%.2f" % (math.floor(x * 100 + 0.5) / 100)
    return s.rstrip("0").rstrip(".") if "." in s else s


SROW = lambda s, v, note="": (f"{s} 100 1.5(0.8-2.2) 2.1 0.9(0.1-2.7) {v} 2(1.6-2.4) 9(8-10) A 900 0.5(0.3-0.7) 0.9(0.5-1.3) "
                              f"±22(33) ±0.07(0.11) {note}").rstrip()
for n in range(2, 7):
    last = sess_after("2026-12-17", n)
    bk = {"today": "2026-12-17", "last_day": last, "positions": [], "value": 30000.0}
    vols = [5.5, 20.1, 33.33, 80.1, 150, 0.4]
    rows = [SROW(f"S{i}", v) for i, v in enumerate(vols)]
    line = f5.toend_line(table(rows), {"symbols": [f"S{i}" for i in range(len(vols))]}, bk)
    q = WORDS.TOEND_Q[n]
    want = []
    for i, v in enumerate(vols):
        sc = v * math.sqrt(n / 252.0)                       # % of the price: vol20% as a daily figure times sqrt(N)
        want.append(f"S{i} {fmt_ind(q[1] * sc)}({fmt_ind(q[0] * sc)}-{fmt_ind(q[2] * sc)})")
    d_last = date.fromisoformat(last)
    exp = (f"to_end ±(10-90): the size of each symbol's move from today's close to the close of {d_last:%a} {d_last.day} "
           f"{d_last:%b}, your sleeve's last day ({n} sessions after today), up or down, median and 10-90% range, % of the "
           f"price: " + "; ".join(want))
    check(f"(d) T arithmetic and format against an independent formula, N = {n}", line == exp, (line, exp))
N3_LAST = sess_after("2026-12-17", 3)                       # 2026-12-22
BK3 = {"today": "2026-12-17", "last_day": N3_LAST, "positions": [], "value": 30000.0}
COST_ONLY = ("CCC 12.5 na na 0.9(0.1-2.7) na 5(4-6) 20(18-25) C 3 na na na na not in the risk universe; cost from live data "
             "(rough)")
rows = [SROW("AAA", 30), SROW("NOV", "na"), COST_ONLY, "DDD not covered (cost skipped (time cap): ask again)",
        SROW("TLT", 13, "bond, credit or currency fund: range1 from its own last 20 sessions, recalibrated; vol20 from "
                        "its own last 20 sessions, recalibrated"),
        SROW("BNDX", 6.1, "outside the validated universe (an ETF: session ranges were validated on stocks); bond, credit "
                          "or currency fund (validated on 8 listed funds, not on this one)"),
        SROW("IEF", 7.3), SROW("ZZZ", 40)]
SY = {"symbols": ["AAA", "NOV", "CCC", "DDD", "TLT", "BNDX", "IEF", "ZZZ"]}
line = f5.toend_line(table(rows), SY, BK3)
items = line.split("% of the price: ", 1)[1].split("; ")
check("(d) items only for numeric vol20 rows not priced by the bond and FX model, in row order",
      [x.split(" ")[0] for x in items] == ["AAA", "ZZZ"], items)
# fix 6: a stock outside the validated universe gets an item; a fund outside it (forecast._flags's "(an ETF" words) and a
# leveraged, inverse or volatility product get none; an ETF of the validated universe (a cached row, no flag) gets one
OUT_STOCK = "outside the validated universe; no 8-K earnings correction"
OUT_ETF = "outside the validated universe (an ETF: session ranges were validated on stocks)"
LEV = OUT_ETF + "; leveraged, inverse or volatility product (daily reset): not validated"
rows6 = [SROW("COIN", 60.2, OUT_STOCK), SROW("COPX", 51.7, OUT_ETF), SROW("SOXL", 194.9, LEV), SROW("XLE", 22.0),
         SROW("SVXY", 48.5, LEV), SROW("ARM", 70.1, OUT_STOCK + "; implied vol 120% is above the training range (99%)"),
         SROW("QYLD", 26.7, OUT_ETF), SROW("AMD", 79.1)]
SY6 = {"symbols": ["COIN", "COPX", "SOXL", "XLE", "SVXY", "ARM", "QYLD", "AMD"]}
its6 = [x.split(" ")[0] for x in f5.toend_line(table(rows6), SY6, BK3).split("% of the price: ", 1)[1].split("; ")]
check("(d) fix 6: items for a validated stock, a validated ETF and outside stocks; none for an outside fund or a leveraged, "
      "inverse or volatility product", its6 == ["COIN", "XLE", "ARM", "AMD"], its6)
check("(d) fix 6: no line when the only rows are outside funds and leveraged products",
      f5.toend_line(table([SROW("COPX", 51.7, OUT_ETF), SROW("SOXL", 194.9, LEV)]), {"symbols": ["COPX", "SOXL"]}, BK3) is None)
check("(d) no line when no row has an item",
      f5.toend_line(table(rows[1:6]), SY, BK3) is None)
check("(d) a vol20 of 0, nan or inf gives no item",
      f5.toend_line(table([SROW("AAA", 0), SROW("NOV", "nan"), SROW("ZZZ", "inf")]), SY, BK3) is None)
# the earnings mark: each form, each side of both bounds (today 17 Dec, last day 22 Dec)
AVX = " (neither gap1 nor the book line is adjusted for this date)"
NOT = ", time of day not given and the date may itself be an estimate" + AVX
MARKS = [   # today Thu 17 Dec, last day Tue 22 Dec (N = 3); words.py under TOEND_Q, each bound from both sides
    # a date of today: only after close, or no time of day
    ("next earnings 2026-12-17 (after close; Alpha Vantage calendar)", "2026-12-17"),
    ("next earnings 2026-12-17 (before open; Alpha Vantage calendar)", None),
    ("next earnings est. 2026-12-17 (after close)", "2026-12-17"),
    ("next earnings est. 2026-12-17 (before open)", None),
    ("next earnings est. 2026-12-17 (during session)", None),
    ("Alpha Vantage calendar: earnings 2026-12-17 before open" + AVX, None),
    ("Alpha Vantage calendar: earnings 2026-12-17 after close" + AVX, "2026-12-17"),
    ("Alpha Vantage calendar: earnings 2026-12-17" + NOT, "2026-12-17"),
    # a past date: never
    ("next earnings 2026-12-16 (after close; Alpha Vantage calendar)", None),
    ("next earnings est. 2026-12-16 (after close)", None),
    ("Alpha Vantage calendar: earnings 2026-12-16" + NOT, None),
    # a date between: always (a weekend date included)
    ("next earnings 2026-12-18 (before open; Alpha Vantage calendar)", "2026-12-18"),
    ("next earnings 2026-12-18 (after close; Alpha Vantage calendar)", "2026-12-18"),
    ("next earnings est. 2026-12-21 (during session)", "2026-12-21"),
    ("next earnings est. 2026-12-19 (closed day)", "2026-12-19"),
    ("Alpha Vantage calendar: earnings 2026-12-19 after close" + AVX, "2026-12-19"),
    ("Alpha Vantage calendar: earnings 2026-12-20" + NOT, "2026-12-20"),
    ("outside the validated universe; no 8-K earnings correction; next earnings 2026-12-21 (after close; Alpha Vantage "
     "calendar)", "2026-12-21"),
    # a date of the last day: unless after close
    ("next earnings 2026-12-22 (after close; Alpha Vantage calendar)", None),
    ("next earnings 2026-12-22 (before open; Alpha Vantage calendar)", "2026-12-22"),
    ("next earnings est. 2026-12-22 (before open)", "2026-12-22"),
    ("next earnings est. 2026-12-22 (during session)", "2026-12-22"),
    ("next earnings est. 2026-12-22 (after close)", None),
    ("Alpha Vantage calendar: earnings 2026-12-22 after close" + AVX, None),
    ("Alpha Vantage calendar: earnings 2026-12-22 before open" + AVX, "2026-12-22"),
    ("Alpha Vantage calendar: earnings 2026-12-22" + NOT, "2026-12-22"),
    # a date after the last day: never
    ("next earnings 2026-12-23 (before open; Alpha Vantage calendar)", None),
    ("next earnings est. 2026-12-23 (after close)", None),
    ("Alpha Vantage calendar: earnings 2026-12-23" + NOT, None),
    # overdue: never (dated before, on or after today)
    ("next earnings est. 2026-12-18 (overdue)", None),
    ("next earnings est. 2026-12-17 (overdue)", None),
    ("next earnings est. 2026-12-10 (overdue)", None),
    # no earnings date: an 8-K's acceptance time
    ("8-K 12-16 16:05 ET (after close): 2.02 results of operations", None),
    # two dates: the earliest that qualifies
    ("next earnings est. 2026-12-17 (before open); next earnings 2026-12-21 (before open; Alpha Vantage calendar)",
     "2026-12-21"),
]
for note, want in MARKS:
    got = f5.toend_earn_day(note, "2026-12-17", N3_LAST)
    ln = f5.toend_line(table([SROW("AAA", 30, note)]), {"symbols": ["AAA"]}, BK3)
    it = ln.split("% of the price: ", 1)[1]
    check(f"(d) earnings mark {want or 'none'}: {note[:70]}",
          got == want and (it.endswith(f", not adjusted for the earnings date {want} in its note") if want else
                           "not adjusted" not in it), (got, it))
# on every table of a look; the book line once a look
BK_T = dict(live.book_for("cand3b-ml", META, ST, date(2026, 12, 17), live.close_time(date(2026, 12, 17)),
                          datetime(2026, 12, 17, 10, 30, tzinfo=ET)))
outs = [run(ARGS, BK_T, "same-look", datetime(2026, 12, 17, 10, 30, tzinfo=ET)) for _ in range(3)]
check("(d) T on every table of a look (3 calls), the book line on the first only",
      [len(lines_of(o, TO)) for o in outs] == [1, 1, 1] and [len(lines_of(o, HEAD)) for o in outs] == [1, 0, 0],
      [(len(lines_of(o, TO)), len(lines_of(o, HEAD))) for o in outs])
o2 = outs[1].split("\n")
i2 = o2.index(lines_of(outs[1], TO)[0])
check("(d) on a later call the to_end line is right after the last row, before the blank line and the record",
      o2[i2 + 1] == "" and o2[i2 - 1].startswith("NVDA "), o2[i2 - 1:i2 + 2])
CANNED[0] = f4.TRACK_RECORD
rec_only = run({"symbols": [], "track_record": True}, BK_T, "rec-only")
check("(d) a record-only call gets no to_end line (no table)", TO not in rec_only and rec_only == f5.TRACK_RECORD)
CANNED[0] = TEXT
nopos = dict(BK_T, positions=[])
o_np = run(ARGS, nopos, "nopos", datetime(2026, 12, 17, 10, 30, tzinfo=ET))
check("(d) T prints when the sleeve holds no position (no book line then)", len(lines_of(o_np, TO)) == 1
      and not lines_of(o_np, HEAD))
# third build: the upper bound of 2 to 6 from both sides, through f5.run with a real book (today Mon 14 Dec): 6 sessions after
# today through the last day (22 Dec) gives the to_end line and the book sentence to the last day; 7 (23 Dec) gives neither
for n_ub in (6, 7):
    last_ub = sess_after("2026-12-14", n_ub)
    bk_ub = dict(BK_T, today="2026-12-14", next_open="2026-12-15", last_day=last_ub)
    on = n_ub <= 6
    check(f"(d) bound: N = {n_ub} by n_after (today 2026-12-14, last day {last_ub})",
          f5.n_after("2026-12-14", last_ub) == n_ub, f5.n_after("2026-12-14", last_ub))
    o_ub = run(ARGS, bk_ub, f"ub-{n_ub}", datetime(2026, 12, 14, 10, 30, tzinfo=ET))
    bl_ub = lines_of(o_ub, HEAD)
    check(f"(d) bound: N = {n_ub}: {'a' if on else 'no'} to_end line and {'a' if on else 'no'} book sentence to the last day "
          f"(the book line itself {'carries it' if on else 'still prints'})",
          (len(lines_of(o_ub, TO)) == (1 if on else 0)) and len(bl_ub) == 1 and ((B_MARK in bl_ub[0]) == on)
          and ((f5.book_parts(bk_ub).get("end") is not None) == on), (lines_of(o_ub, TO), bl_ub))
    try:
        tl_ub = f5.toend_line(table([SROW("AAA", 30)]), {"symbols": ["AAA"]}, dict(BK3, today="2026-12-14", last_day=last_ub))
    except Exception as e:                                  # noqa: BLE001 - a raise is a failure of this check, not a crash
        tl_ub = e
    check(f"(d) bound: toend_line on a table with N = {n_ub} {'gives a line' if on else 'gives None'}",
          (isinstance(tl_ub, str) if on else tl_ub is None), repr(tl_ub)[:300])
# real bond and ETF rows from look records: no item for TLT, IEF, LQD, VGLT; an item for XLE
for day, nm, sym in (("2026-12-10", "cand3b-ml-0930", "TLT"), ("2026-12-10", "cand4-ml-1530", "IEF"),
                     ("2026-12-10", "fable-ml-1300", "VGLT")):
    rr = rec(day, nm)
    found = False
    for c in fcalls(rr):
        if any(x.startswith(sym + " ") for x in c["result"].split("\n")):
            t = harness.f4_text_of(c["result"], f4.TRACK_RECORD)
            ln = f5.toend_line(t, c["args"], dict(BK3))
            its = [] if ln is None else [x.split(" ")[0] for x in ln.split("% of the price: ", 1)[1].split("; ")]
            check(f"(d) recorded {sym} row ({day} {nm}): no to_end item", sym not in its, its)
            found = True
            break
    check(f"(d) fixture: a recorded {sym} row was found", found)
ln = f5.toend_line(TEXT, ARGS, dict(BK3))
check("(d) recorded XLE row (an equity ETF): an item", "XLE " in ln, ln)

# ======================================================================== (e) B against bt_book/book_to_end.py on real books
def ref_left(f):
    k = len(f["left"])
    if not k:
        return ""
    sh = f["left_share"]
    s = f"{sh:.1f}"
    s = "under 0.1%" if s in ("0.0", "-0.0") else ("over 99.9%" if s == "100.0" else s + "%")
    return f5.BOOK_LEFT_ONE.format(share=s) if k == 1 else f5.BOOK_LEFT_MANY.format(k=k, share=s)


def ref_pct(x):
    s = f"{x:+.1f}"
    return "0.0%" if s in ("+0.0", "-0.0") else s + "%"


def ref_dmy(k):
    d = date(int(k[:4]), int(k[4:6]), int(k[6:]))
    return f"{d.day} {d:%b %Y}"


def ref_sentence(f, last, n):
    d = date.fromisoformat(last)
    fl = dict(last=f"{d:%a} {d.day} {d:%b}", n=n, w=f["n_windows"], end=ref_dmy(f["last_close"]), lo=ref_pct(f["lo"]),
              lo_date=ref_dmy(f["lo_start"]), hi=ref_pct(f["hi"]), hi_date=ref_dmy(f["hi_start"]), left=ref_left(f))
    if f["q5"] is None:
        return WORDS.BOOK_END_NOQ.format(**fl)
    return WORDS.BOOK_END.format(q=ref_pct(f["q5"]), q95=ref_pct(f["q95"]), **fl)


def ref_facts(book, n):
    today_k = book["today"].replace("-", "")
    spy = trader._daily("SPY")
    sess = [x for x in spy if x < today_k]
    held = REF._held(book["positions"])
    bars = {s: trader._daily(s) for s in held}
    return REF.book_to_end(book["positions"], book["value"], bars, sess, max(sess), n)


BOOKS = []
for day in ("2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09",
            "2026-12-10", "2026-12-11"):
    for p in sorted((harness.LIVE / "runs" / "live" / day).glob("*-1100.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        b = (r.get("state") or {}).get("book")
        if isinstance(b, dict) and b.get("positions") and str(r.get("ml_tool") or "").startswith("ML5"):
            BOOKS.append((f"{day}/{p.name}", b))
BOOKS = BOOKS[::max(1, len(BOOKS) // 30)][:30]             # 30 books spread over the ten days
n_eq = n_left = n_q = 0
for j, (nm, b) in enumerate(BOOKS):
    n = 2 + j % 5
    last = sess_after(b["today"], n)
    bk = dict(b, last_day=last)
    parts = f5.book_parts(bk)
    f_ref = ref_facts(bk, n)
    if f_ref.get("why"):
        check(f"(e) {nm} N={n}: no window, no sentence ({f_ref['why']})", parts.get("end") is None)
        continue
    held = f5._held(bk["positions"])
    f_mine = f5._to_end(bk["positions"], bk["value"], {s: trader._daily(s) for s in held},
                        [x for x in trader._daily("SPY") if x < bk["today"].replace("-", "")], f_ref["last_close"], n)
    exp = ref_sentence(f_ref, last, n)
    ok = parts.get("end") == exp and f_mine == f_ref and (not f_ref["left"] or ref_left(f_ref) in parts["hist"])
    n_eq += ok
    n_left += bool(f_ref["left"])
    n_q += f_ref["q5"] is not None
    check(f"(e) {nm} N={n}: B equals book_to_end.py (facts identical; sentence; left-out clause the night sentence's)",
          ok, (parts.get("end"), exp))
check(f"(e) at least 20 real books equal ({n_eq}), some with names left out ({n_left}), the scaled variant ({n_q})",
      n_eq >= 20 and n_left >= 3 and n_q >= 20, (n_eq, n_left, n_q))
# the NOQ variant and no history: synthetic bars (flat prices: sigma 0, so no scaled figure), and names without bars
_real_daily = trader._daily
SPYB = _real_daily("SPY")
FLAT = {k: (100.0, 100.0) for k in SPYB}


def fake_daily(sym):
    return FLAT if sym in ("FLATA", "FLATB") else _real_daily(sym)


trader._daily = fake_daily
try:
    bkf = {"value": 30000.0, "beta_net": 0.5, "today": "2026-12-11", "close_hhmm": "16:00", "next_open": "2026-12-14",
           "look_hhmm": "11:00", "last_day": "2026-12-16",
           "positions": [{"symbol": "FLATA", "quantity": 100, "close": 100.0}, {"symbol": "FLATB", "quantity": -50, "close": 100.0}]}
    pf = f5.book_parts(bkf)
    fr = ref_facts(bkf, 3)
    check("(e) NOQ: flat bars give BOOK_END_NOQ, equal to book_to_end.py's facts", fr["q5"] is None and
          pf.get("end") == ref_sentence(fr, "2026-12-16", 3) and pf["end"].startswith(B_MARK) and "5th-percentile" not in pf["end"],
          pf.get("end"))
    bkn = dict(bkf, positions=[{"symbol": "ZZNOBARS", "quantity": 10, "close": 50.0}])
    f5.LOG = lambda m: harness.LOGS.append(m)                 # (b)'s live.book_for pointed it at live.log
    n_logs = len(harness.LOGS)
    pn = f5.book_parts(bkn)
    check("(e) no history: no name kept, the line says No history and has no B", pn.get("nohist") == f5.BOOK_NOHIST
          and pn.get("end") is None and B_MARK not in (pn.get("line") or ""), pn.get("line"))
    check("(e) no history: no LOG line is written (B is not attempted)", len(harness.LOGS) == n_logs, harness.LOGS[n_logs:])
    n_logs = len(harness.LOGS)
    pn2 = f5.book_parts(dict(bkn, last_day="2026-12-14"))        # N = 1: no B by its bound, and still no LOG line
    pk = f5.book_parts(dict(bkf, last_day="2026-12-14"))         # a name kept, N = 1: no B either
    check("(e) N = 1 (outside 2-6): no B, no LOG line, with or without history",
          pn2.get("end") is None and pk.get("end") is None and len(harness.LOGS) == n_logs, harness.LOGS[n_logs:])
    bkm = dict(bkf, positions=bkf["positions"] + [{"symbol": "ZZNOBARS", "quantity": 10, "close": 50.0}])
    pm = f5.book_parts(bkm)
    check("(e) a name left out: B carries the night sentence's own left-out clause",
          " (1 name, " in (pm.get("end") or "") and pm["facts"]["left_clause"] in pm["end"] and pm["facts"]["left_clause"] in pm["hist"],
          pm.get("end"))
finally:
    trader._daily = _real_daily

# ======================================================================== (f) E: the case table, ordering, shares, NA, outside
D1, LAST = "2026-12-14", "2026-12-24"                      # night [11 Dec, 14 Dec]; a last day of 24 Dec
CASES = [  # (case, note as the row prints it, listed as)
    ("V1 calendar after close on the next session", "next earnings 2026-12-14 (after close; Alpha Vantage calendar)",
     ["2026-12-14", "after close", "earn"]),
    ("V2 calendar before open on the next session (tonight's)", "next earnings 2026-12-14 (before open; Alpha Vantage calendar)", None),
    ("V3 calendar after close today (tonight's)", "next earnings 2026-12-11 (after close; Alpha Vantage calendar)", None),
    ("V4 calendar before open after the next session", "next earnings 2026-12-15 (before open; Alpha Vantage calendar)",
     ["2026-12-15", "before open", "earn"]),
    ("V5 calendar after close on the last day", "next earnings 2026-12-24 (after close; Alpha Vantage calendar)",
     ["2026-12-24", "after close", "earn"]),
    ("V6 calendar after the last day", "next earnings 2026-12-28 (before open; Alpha Vantage calendar)", None),
    ("V7 estimate after close", "next earnings est. 2026-12-16 (after close)", ["2026-12-16", "after close", "earn_e1"]),
    ("V8 estimate before open", "next earnings est. 2026-12-21 (before open)", ["2026-12-21", "before open", "earn_e1"]),
    ("V9 estimate overdue", "next earnings est. 2026-12-01 (overdue)", None),
    ("V10 estimate during the session", "next earnings est. 2026-12-17 (during session)", None),
    ("V11 estimate on a closed day", "next earnings est. 2026-12-19 (closed day)", None),
    ("V12 a calendar date reported (no date in the note) / no time of day (E1 stays)", "8-K 12-10 16:05 ET (after close): 2.02", None),
    ("O1 outside stock, timed, on a session", "outside the validated universe; no 8-K earnings correction; next earnings "
     "2026-12-17 (after close; Alpha Vantage calendar)", ["2026-12-17", "after close", "earn"]),
    ("O2 outside stock, timed, not a session", "Alpha Vantage calendar: earnings 2026-12-19 after close (neither gap1 nor "
     "the book line is adjusted for this date)", None),
    ("O3 outside stock, before open today", "Alpha Vantage calendar: earnings 2026-12-11 before open (neither gap1 nor the "
     "book line is adjusted for this date)", None),
    ("O4 outside stock, no time of day", "Alpha Vantage calendar: earnings 2026-12-17, time of day not given and the date "
     "may itself be an estimate (neither gap1 nor the book line is adjusted for this date)", None),
    ("O5 outside stock, 10 or more sessions ahead (no clause)", "", None),
]
for case, note, want in CASES:
    a = {}
    f5._ahead_add(a, "X", note, D1, LAST)
    check(f"(f) {case}: {'listed' if want else 'not listed'}", a.get("X") == want, a)
# ordering and shares, through book_parts with a made-up read
bko = {"value": 50000.0, "beta_net": 1.0, "today": "2026-12-17", "close_hhmm": "16:00", "next_open": "2026-12-18",
       "look_hhmm": "11:00", "last_day": "2026-12-24",
       "positions": [{"symbol": "ZZB", "quantity": 100, "close": 30.0}, {"symbol": "ZZA", "quantity": -10, "close": 70.0},
                     {"symbol": "AAA", "quantity": 1, "close": 9.0}, {"symbol": "ZZC", "quantity": 5, "close": 10.0}]}
earn = {"night": ["2026-12-17", "2026-12-18"], "names": {},
        "ahead": {"ZZB": ["2026-12-21", "before open", "earn"], "ZZA": ["2026-12-21", "after close", "earn_e1"],
                  "AAA": ["2026-12-18", "after close", "earn"], "NOTHELD": ["2026-12-21", "after close", "earn"]}}
po = f5.book_parts(bko, earn)
g = 3000 + 700 + 9 + 50
want_e = ("Earnings dates of held names in this tool's notes, later than the Fri 18 Dec open and on or before Thu 24 Dec: "
          f"AAA Fri 18 Dec after close (Alpha Vantage calendar), {100 * 9 / g:.1f}% of its gross; ZZA Mon 21 Dec after close "
          f"(our estimate), {100 * 700 / g:.1f}% of its gross; ZZB Mon 21 Dec before open (Alpha Vantage calendar), "
          f"{100 * 3000 / g:.1f}% of its gross.")
check("(f) order by date then symbol; each share of gross; a name not held is not listed", po.get("ahead") == want_e,
      (po.get("ahead"), want_e))
check("(f) E is the line's last sentence, after the next-open sentence (no B: no name kept)",
      po["line"].endswith(" " + want_e) and po["line"].index(po["next"]) < po["line"].index(want_e), po["line"])
check("(f) nothing when no name qualifies", f5.book_parts(bko, dict(earn, ahead={}))["ahead"] is None)
pna = f5.book_parts(bko, {"na": "ML4's night starts 2026-12-16, not today 2026-12-17"})
check("(f) the NA path: BOOK_AHEAD_NA, and tonight's own NA sentence still prints",
      pna.get("ahead") == f5.BOOK_AHEAD_NA and f5.BOOK_EARN_NA in pna["line"] and pna["line"].endswith(f5.BOOK_AHEAD_NA),
      pna["line"])
check("(f) a read that fails book_parts' own check prints the NA sentences too",
      f5.book_parts(bko, {"night": ["x"], "names": {}})["ahead"] == f5.BOOK_AHEAD_NA)
check("(f) no E with N = 0 (today is the last day) or without a last day",
      f5.book_parts(dict(bko, today="2026-12-24"), earn)["ahead"] is None
      and f5.book_parts({k: v for k, v in bko.items() if k != "last_day"}, earn)["ahead"] is None)
# real reads: the ten 11 Dec 15:30 books (week8/ml54/map_earn) with a made-up last day of 24 Dec
MAP = json.loads((HARN / "fixtures" / "map_out.json").read_text(encoding="utf-8"))
harness.set_now(datetime(2026, 12, 11, 15, 30, tzinfo=ET))
stub_text = "as of the close of 2026-12-10; stub\n"
n_read = 0
for sl, sd in MAP["sleeves"].items():
    r = rec("2026-12-11", f"{sl}-1530")
    bk = f5.book_of(r["state"], "2026-12-11", "16:00", "2026-12-14", "15:30", last_day="2026-12-24")
    er = f5.earn_read(None, stub_text, bk)
    want = {}
    for nmx in sd["names"]:
        a = {}
        f5._ahead_add(a, nmx["symbol"], nmx.get("note") or "", "2026-12-14", "2026-12-24")
        want.update(a)
    check(f"(f) real read {sl}: tonight's names unchanged and the dates match the map's notes",
          er.get("names") == sd["earn_read"]["names"] and er.get("ahead") == want, (er, want))
    n_read += 1
    if sl == "cand3b-ml":
        held = f5._held(bk["positions"])
        s_e = f5.ahead_sentence(er, None, held, "2026-12-24")
        check("(f) cand3b-ml: ORCL (14 Dec after close) then MU (17 Dec after close), shares as the map's",
              s_e is not None and s_e.index("ORCL Mon 14 Dec after close (Alpha Vantage calendar), 1.2% of its gross")
              < s_e.index("MU Thu 17 Dec after close (Alpha Vantage calendar), 16.1% of its gross"), s_e)
check("(f) the ten books of the map were read", n_read == 10)
# an outside stock: a held name outside ML2's document with a timed calendar row on a session inside the window
conf = f5._av_snapshot(events, "20261211")
rows10 = json.loads((NS.forecast.OUT / "fc_20261210.json").read_text(encoding="utf-8"))["forecasts"]
cand = None
for s, (dd, w) in sorted(conf.items(), key=lambda kv: (kv[1][0], kv[0])):
    if s in rows10 or " " in s or w not in events.AV_WHEN or not ("2026-12-15" <= dd <= "2026-12-23") or dd not in CAL:
        continue
    if NS.forecast.outside_stock(s, "20261210"):
        cand = (s, dd, events.AV_WHEN[w])
        break
check("fixture: an outside stock with a timed calendar row on a session 15-23 Dec in the 11 Dec snapshot", cand is not None)
cand = cand or ("NONE", "", "")
bko2 = f5.book_of({"value": 30000.0, "beta_net": 1.0, "positions": [{"symbol": cand[0], "quantity": 10, "close": 20.0},
                                                                     {"symbol": "AAPL", "quantity": 5, "close": 300.0}]},
                  "2026-12-11", "16:00", "2026-12-14", "15:30", last_day="2026-12-24")
er2 = f5.earn_read(None, stub_text, bko2)
check(f"(f) an outside stock ({cand}) is listed from its calendar clause",
      er2.get("ahead", {}).get(cand[0]) == [cand[1], cand[2], "earn"], er2)
# fourth build, review2 join [5] (gap 7): a covered (validated) held name and a held outside stock, each with a snapshot row
# dated night[1] (Mon 14 Dec) before the open, are tonight's names and are NOT in "ahead" (later than the 14 Dec open).
# night[1] -> night[0] in either _ahead_add call of earn_read lists the name there too. Expected values typed by hand.
COVN = "AAPL"
_real_snap = f5._av_snapshot
f5._av_snapshot = lambda ev, day_k: dict(_real_snap(ev, day_k), **{COVN: ("2026-12-14", "pre-market"),
                                                                    cand[0]: ("2026-12-14", "pre-market")})
try:
    bk7 = f5.book_of({"value": 30000.0, "beta_net": 1.0, "positions": [{"symbol": cand[0], "quantity": 10, "close": 20.0},
                                                                       {"symbol": COVN, "quantity": 5, "close": 300.0}]},
                     "2026-12-11", "16:00", "2026-12-14", "15:30", last_day="2026-12-24")
    er7 = f5.earn_read(None, stub_text, bk7)
    check(f"(f) gap 7: fixture: {COVN} is covered (in ML2's 10 Dec document and companies.json); {cand[0]} is outside it",
          COVN in rows10 and cand[0] not in rows10, (COVN in rows10, cand[0] in rows10))
    check(f"(f) gap 7: {COVN} (covered) and {cand[0]} (outside stock), both dated Mon 14 Dec before open, are tonight's names "
          f"and 'ahead' is empty", er7 == {"night": ["2026-12-11", "2026-12-14"], "names": {COVN: "earn", cand[0]: "earn"},
                                          "ahead": {}}, er7)
    # review2 week [6] (A29): a malformed last_day costs E only, never tonight's read
    for bad_ld in ("24 Dec", 20261224, "2026-02-30"):
        er_bad = f5.earn_read(None, stub_text, dict(bk7, last_day=bad_ld))
        check(f"(f) gap 8: a malformed last_day ({bad_ld!r}) keeps tonight's read (names) and makes no 'ahead'",
              er_bad == {"night": ["2026-12-11", "2026-12-14"], "names": {COVN: "earn", cand[0]: "earn"}}, er_bad)
finally:
    f5._av_snapshot = _real_snap

# fourth build, review2 week [2] (change c): "100%" in the two earnings sentences when every held name is in the sum
EN = {"night": ["2026-12-17", "2026-12-18"], "names": {}}
check("(f) c: tonight's sentence, a one-name book: 100% of its gross",
      f5._earn_sentence(EN, {"MU": 5000.0}, {"MU": 6.4}, {"MU": "earn"}, None, {})
      == "Earnings release dated between the Thu 17 Dec close and the Fri 18 Dec open: MU (Alpha Vantage calendar), 100% of "
         "its gross.")
check("(f) c: tonight's sentence, every held name reporting: together 100% of its gross",
      f5._earn_sentence(EN, {"MU": 3000.0, "PAYX": -1000.0}, {"MU": 6.4, "PAYX": 6.4}, {"MU": "earn", "PAYX": "earn"}, None, {})
      == "Earnings releases dated between the Thu 17 Dec close and the Fri 18 Dec open: MU (Alpha Vantage calendar), PAYX "
         "(Alpha Vantage calendar), together 100% of its gross.")
check("(f) c: tonight's sentence, another name held (a tiny one): over 99.9% (not 100%)",
      f5._earn_sentence(EN, {"MU": 99999.0, "AAPL": 1.0}, {"MU": 6.4}, {"MU": "earn"}, None, {})
      == "Earnings release dated between the Thu 17 Dec close and the Fri 18 Dec open: MU (Alpha Vantage calendar), over "
         "99.9% of its gross.")
check("(f) c: tonight's sentence, another name held: 75.0%",
      f5._earn_sentence(EN, {"MU": 3000.0, "AAPL": -1000.0}, {"MU": 6.4}, {"MU": "earn"}, None, {})
      == "Earnings release dated between the Thu 17 Dec close and the Fri 18 Dec open: MU (Alpha Vantage calendar), 75.0% of "
         "its gross.")
EA = dict(EN, ahead={"PAYX": ["2026-12-22", "before open", "earn"], "MU": ["2026-12-21", "after close", "earn_e1"]})
check("(f) c: the list of later dates, a one-name book: 100% of its gross",
      f5.ahead_sentence(EA, None, {"PAYX": -2000.0}, "2026-12-24")
      == "Earnings dates of held names in this tool's notes, later than the Fri 18 Dec open and on or before Thu 24 Dec: PAYX "
         "Tue 22 Dec before open (Alpha Vantage calendar), 100% of its gross.")
check("(f) c: the list of later dates, another name held (a tiny one): over 99.9% (not 100%)",
      f5.ahead_sentence(EA, None, {"PAYX": -99999.0, "AAPL": 1.0}, "2026-12-24")
      == "Earnings dates of held names in this tool's notes, later than the Fri 18 Dec open and on or before Thu 24 Dec: PAYX "
         "Tue 22 Dec before open (Alpha Vantage calendar), over 99.9% of its gross.")
check("(f) c: the list of later dates, two held names both listed: each its own share (75.0%, 25.0%), never 100%",
      f5.ahead_sentence(EA, None, {"PAYX": -1000.0, "MU": 3000.0}, "2026-12-24")
      == "Earnings dates of held names in this tool's notes, later than the Fri 18 Dec open and on or before Thu 24 Dec: MU "
         "Mon 21 Dec after close (our estimate), 75.0% of its gross; PAYX Tue 22 Dec before open (Alpha Vantage calendar), "
         "25.0% of its gross.")
check("(f) c: _share itself is unchanged (the left-out clause keeps 'over 99.9%')",
      f5._share(100.0) == "over 99.9%" and f5._share(99.96) == "over 99.9%" and f5._share(37.25) == "37.2%"
      and f5.BOOK_LEFT_ONE.format(share=f5._share(99.99)) == " (1 name, over 99.9% of its gross, is left out: its daily bars "
                                                               "are too few, have a gap or stop early)")

# ======================================================================== (g) JSON and the paths that carry the book
bkg = live.book_for("cand3b-ml", META, ST, date(2026, 12, 18), live.close_time(date(2026, 12, 18)),
                    datetime(2026, 12, 18, 11, 0, tzinfo=ET))
check("(g) the book with last_day is JSON-serialisable and round-trips", json.loads(json.dumps(bkg)) == bkg
      and bkg["last_day"] == "2026-12-24")
if BASE_OK:
    check("(g) book_of without last_day is ML5.3's dict (no key)", "last_day" not in f5.book_of(ST, "2026-12-11")
          and set(f5.book_of(ST, "2026-12-11")) == set(BASE5.book_of(ST, "2026-12-11")))
else:
    skip("(g) book_of without last_day is ML5.3's dict (no key)")
# Fable (Claude) path: agent.claude_look writes json.dumps(book) to book.json; mcp_server._book reads it back; tools.run
agent_src = (ROOT / "agent.py").read_text(encoding="utf-8")
check("(g) agent.claude_look writes the book as json.dumps(book) (unchanged)",
      'book_file.write_text(json.dumps(book), encoding="utf-8")' in agent_src)
mcp_src = (ROOT / "mcp_server.py").read_text(encoding="utf-8")
fn = next(n for n in ast.parse(mcp_src).body if isinstance(n, ast.FunctionDef) and n.name == "_book")
bf = BUILD / "tmp" / "book_ml54.json"
bf.write_text(json.dumps(bkg), encoding="utf-8")
ns = {"os": types.SimpleNamespace(environ={"TRADER_BOOK_FILE": str(bf)}), "json": json, "Path": Path,
      "_book_log": lambda m: None}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "mcp_server._book", "exec"), ns)
fable_book = ns["_book"]()
check("(g) mcp_server._book (its own code, given a fake environment) reads last_day back", fable_book == bkg, fable_book)
og = tools.run(GW(), "forecast", ARGS, ml_tool="ML5", look="fable-g", book=fable_book)
check("(g) tools.run passes the Fable book to ML5: the to_end line and the last-day sentences print",
      len(lines_of(og, TO)) == 1 and B_MARK in lines_of(og, HEAD)[0], og[-800:])
og4 = tools.run(GW(), "forecast", ARGS, ml_tool="ML4", look="fable-g4", book=fable_book)
check("(g) ML4 is never given the book (its run has no book parameter) and keeps working", og4 == TEXT)
fake_mod = types.SimpleNamespace(LOG=None, book_of=lambda st, d, close_hhmm=None, next_open=None, look_hhmm=None:
                                 {"today": str(d)})
_bm = live.book_module
live.book_module = lambda meta: fake_mod
try:
    b16 = live.book_for("x", META, ST, date(2026, 12, 16), live.close_time(date(2026, 12, 16)),
                        datetime(2026, 12, 16, 11, 0, tzinfo=ET))
    n_log = len(LIVE_LOG)
    b17 = live.book_for("x", META, ST, date(2026, 12, 17), live.close_time(date(2026, 12, 17)),
                        datetime(2026, 12, 17, 11, 0, tzinfo=ET))
finally:
    live.book_module = _bm
check("(g) a book module without last_day keeps working on an untold day (called exactly as before)",
      b16 == {"today": "2026-12-16"})
check("(g) ... and on a told day its TypeError costs the book only (logged), as any book_of failure",
      b17 is None and len(LIVE_LOG) == n_log + 1, LIVE_LOG[-1:])

# ======================================================================== (c) no last day: byte-identical on recorded calls
outs_c = {}
for tag, tree in (("base", BUILD / "base"), ("new", ROOT)):
    if tag == "base" and not BASE_OK:
        continue
    p = BUILD / "out" / f"replay_{tag}_{ROOT.name}_out.json"
    cp = subprocess.run([sys.executable, "-B", str(HARN / "replay_c.py"), str(tree), str(p), str(SCRATCH)],
                        cwd=str(SCRATCH), capture_output=True, text=True, timeout=900)
    outs_c[tag] = json.loads(p.read_text(encoding="utf-8")) if cp.returncode == 0 else {"calls": [], "err": cp.stderr[-800:]}
b_ = outs_c["new"]["calls"]
if BASE_OK:
    a_ = outs_c["base"]["calls"]
    same_c = sum(x["out"] == y["out"] and x["file"] == y["file"] for x, y in zip(a_, b_))
    check(f"(c) {len(a_)} recorded forecast calls replayed through both trees: {same_c} byte-identical (record text aside)",
          len(a_) >= 30 and len(a_) == len(b_) and same_c == len(a_) and not any(x["has_last_day"] for x in a_),
          (len(a_), len(b_), same_c, outs_c["base"].get("err"), outs_c["new"].get("err")))
    check("(c) the replays carry book lines (once a look) and no new LOG line",
          sum(HEAD in x["out"] for x in b_) >= 30 and all(x["logs"] == y["logs"] for x, y in zip(a_, b_)),
          sum(HEAD in x["out"] for x in b_))
else:
    skip("(c) recorded forecast calls replayed through both trees: byte-identical (record text aside)")
    skip("(c) the replays carry book lines (once a look) and no new LOG line")
check("(c) no to_end line or last-day sentence in any replay", not any(TO in x["out"] or B_MARK in x["out"] or E_MARK in x["out"]
                                                                        for x in b_))

# ======================================================================== (k) fix 2: ML5's record with or without a book
no_rec = TEXT[:-len("\n\n" + f4.TRACK_RECORD)] if TEXT.endswith("\n\n" + f4.TRACK_RECORD) else TEXT
CANNED[0] = no_rec
o_nb = run(ARGS, None, "k-nobook")
check("(k) no book, no record asked: forecast4's text unchanged", o_nb == no_rec and "track record" not in o_nb)
TEXT_REC = no_rec + "\n\n" + f4.TRACK_RECORD          # forecast4's text when the record is asked
CANNED[0] = TEXT_REC
o_nb = run(dict(ARGS, track_record=True), None, "k-nobook-rec")
check("(k) no book, record asked: the rows, then ML5's record (RECORD_NEW_HALF and the three ML5.4 bullets)",
      o_nb == no_rec + "\n\n" + f5.TRACK_RECORD and WORDS.RECORD_NEW_HALF in o_nb and WORDS.RECORD_OLD_HALF not in o_nb
      and o_nb.endswith(WORDS.RECORD_HALF), o_nb[-300:])
CANNED[0] = f4.TRACK_RECORD
check("(k) no book, a record-only call: ML5's record alone", run({"symbols": [], "track_record": True}, None, "k-ro")
      == f5.TRACK_RECORD)
check("(k) with a book, a record-only call: ML5's record alone (as before)",
      run({"symbols": [], "track_record": True}, BK_T, "k-ro-b") == f5.TRACK_RECORD)
CANNED[0] = TEXT_REC
_bl = f5.book_line
f5.book_line = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("k: forced"))
try:
    f5.LOG = lambda m: harness.LOGS.append(m)                 # (b)'s live.book_for pointed it at live.log
    n_logs = len(harness.LOGS)
    o_fail = run(ARGS, BK_T, "k-fail", datetime(2026, 12, 17, 10, 30, tzinfo=ET))
finally:
    f5.book_line = _bl
check("(k) a failed book line (book given): the call returns with ML5's record, the to_end line kept, one LOG line for it",
      o_fail.endswith("\n\n" + f5.TRACK_RECORD) and len(lines_of(o_fail, TO)) == 1 and not lines_of(o_fail, HEAD)
      and sum("book line failed" in x for x in harness.LOGS[n_logs:]) == 1 and "book line failed" in harness.LOGS[-1],
      (o_fail[-200:], harness.LOGS[n_logs:]))
CANNED[0] = TEXT

# fourth build, review2 join [6] (gap 8): "a failure in T, B or E costs that piece only". A 17 Dec look with T, B and E all
# printed (E from a made-up read: one held name dated Mon 21 Dec before open); each piece forced to raise in turn. The
# output must be the full one less that piece only, with one LOG line naming it.
HELD_T = f5._held(BK_T["positions"])
E_SYM = sorted(HELD_T)[0]
FAKE_E = {"night": ["2026-12-17", "2026-12-18"], "names": {}, "ahead": {E_SYM: ["2026-12-21", "before open", "earn"]}}
_er = f5.earn_read
f5.earn_read = lambda gw, text, book: dict(FAKE_E, ahead=dict(FAKE_E["ahead"]))
f5.LOG = lambda m: harness.LOGS.append(m)
NOW17 = datetime(2026, 12, 17, 10, 30, tzinfo=ET)
try:
    n0 = len(harness.LOGS)
    o_full = run(ARGS, BK_T, "g8-full", NOW17)
    P8 = f5.book_parts(BK_T, FAKE_E)
    t_full, b_full = lines_of(o_full, TO), lines_of(o_full, HEAD)
    ok_full = (len(t_full) == 1 and len(b_full) == 1 and P8["end"] and P8["ahead"] and b_full[0] == P8["line"]
               and B_MARK in b_full[0] and b_full[0].endswith(" " + P8["ahead"]) and f"{E_SYM} Mon 21 Dec before open" in
               P8["ahead"] and len(harness.LOGS) == n0)
    check("(k) gap 8: fixture: the full 17 Dec output has T, B and E (made-up read) and logs nothing", ok_full,
          (t_full, b_full, harness.LOGS[n0:]))
    no_t = "\n".join(x for x in o_full.split("\n") if not x.startswith(TO))

    def boom(*a, **k):
        raise RuntimeError("gap 8: forced")

    for piece, attr, want, log_word in (
            ("T", "toend_line", no_t, "to_end line failed"),
            ("B", "book_end_parts", o_full.replace(" " + P8["end"], "", 1), "book to the last day failed"),
            ("E", "ahead_sentence", o_full.replace(" " + P8["ahead"], "", 1), "earnings dates to the last day failed")):
        saved = getattr(f5, attr)
        setattr(f5, attr, boom)
        try:
            n0 = len(harness.LOGS)
            o_x = run(ARGS, BK_T, f"g8-{piece}", NOW17)
        finally:
            setattr(f5, attr, saved)
        new_logs = harness.LOGS[n0:]
        check(f"(k) gap 8: {attr} raising costs {piece} only: the output is the full one less {piece}, the other two and "
              f"the rest of the table intact, one LOG line naming it",
              o_x == want and o_x != o_full and len(new_logs) == 1 and log_word in new_logs[0] and "gap 8: forced" in
              new_logs[0], (new_logs, [x for x in o_x.split("\n") if x not in o_full.split("\n")][:3]))
    # the last-day count itself (n_after) is shared by T, B and E: it costs the three together, never the rest
    saved = f5.n_after
    f5.n_after = boom
    try:
        n0 = len(harness.LOGS)
        o_n = run(ARGS, BK_T, "g8-n", NOW17)
    finally:
        f5.n_after = saved
    new_logs = harness.LOGS[n0:]
    want_n = no_t.replace(" " + P8["end"], "", 1).replace(" " + P8["ahead"], "", 1)
    check("(k) gap 8: n_after raising costs T, B and E together and nothing else (the night, next-open sentences and the "
          "table stay), with one LOG line for T and one for B and E",
          o_n == want_n and len(lines_of(o_n, HEAD)) == 1 and sorted(x.split(" (")[0] for x in new_logs)
          == ["last-day sentences failed", "to_end line failed"], (new_logs, lines_of(o_n, HEAD)))
finally:
    f5.earn_read = _er

# ======================================================================== (h) no newline in any new line
new_lines = [x for d in OUTS for o in (OUTS[d][1],) if o for x in o.split("\n") if x.startswith(TO) or x.startswith(HEAD)]
check(f"(h) every to_end and book line of part (b) is one line ({len(new_lines)})", new_lines and
      all("\n" not in x and "\r" not in x for x in new_lines))
check("(h) the words themselves have no newline", all("\n" not in getattr(WORDS, k) for k in NAMES if isinstance(getattr(WORDS, k), str)))

print(f"\n{N_PASS[0]} passed, {len(FAILS)} failed")
for x in FAILS:
    print("  failed: " + x)
if SKIPPED:
    print(f"{len(SKIPPED)} skipped" + ("" if BASE_OK else f" (the frozen base {FROZEN} does not exist)"))
sys.exit(1 if FAILS else 0)
