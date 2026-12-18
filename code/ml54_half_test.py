"""ML5.4 item H (the half day), third build: tests of forecast.py, forecast3.py, forecast4.py and forecast5.py (book None)
in this tree against the frozen base, for the words of week8/ml54/words.py (third version; its copy is
ml_research/ml54_harness/words.py) and the Researcher's fixes 1-5.

Run from any folder that holds this tree:  C:/Claude/Trader/.venv/Scripts/python.exe -B ml54_half_test.py
$0: no network, no broker, no model sampling. The tools run in subprocesses (ml_research/ml54_harness/half_runner.py,
found from this file's own location) with a file-backed gateway stub, a stubbed clock and stand-ins for live, trader, tws
and tinker (the runner's docstring lists every stub; it refuses any write outside this run's scratch folder). Three runs:
this tree; a pristine copy of the frozen base (FROZEN, copied into the scratch folder and checked against its manifest);
the same base with live.HALF_DAYS empty (the test-only bypass that gives the unscaled half-day figures). Exact figures are
recomputed here from the raw inputs: ML2's cached rows (the fixture's fc_<as_of>.json), the on-demand documents, and the
intraday model's own unscaled rows (recorded by the runner).
Writes only into a fresh tempfile.mkdtemp() folder (fixtures copied from the live nightly caches, scenarios, scratch, out,
tmp), removed at exit; nothing under the folder this runs from. If FROZEN does not exist, every check that needs the base
prints a line starting with "skipped" and the others still run. Prints PASS/FAIL lines and a final count; exits 1 on a
failure. The one check that this tree differs from the frozen base only in the named files is in ml54_end_test.py.
Fourth build (words.py fourth version): (c) a row outside the validated universe keeps range1, move$ and sleeve% unscaled
and its next60 and rest_of_day scaled (change b); (d) _half_outside both sides; (h) live not importable: one LOG line a
call, the text as before (change d; the runner's "live_fail" scenario).
"""

import atexit
import hashlib
import json
import re
import runpy
import shutil
import socket
import subprocess
import sys
import tempfile
import types
from pathlib import Path

FROZEN = Path("C:/Claude/Trader-models/runs/ml/research/week8/checks/frozen_dec_331359fb")   # read only; the one place to change it
TREE = Path(__file__).resolve().parent
HARN = TREE / "ml_research" / "ml54_harness"
WORDS = HARN / "words.py"
LIVE = Path("C:/Claude/Trader")
RUNNER = HARN / "half_runner.py"
SCRATCH = Path(tempfile.mkdtemp(prefix="ml54_half_")).resolve()
atexit.register(shutil.rmtree, SCRATCH, ignore_errors=True)
assert TREE not in SCRATCH.parents, SCRATCH
BUILD = SCRATCH                                   # fixtures/, scratch/, tmp/ (the runner's) and out/ live here
BASE = SCRATCH / "base"
OUT = SCRATCH / "out"


def _no_net(*a, **k):
    raise RuntimeError("network blocked (ml54_half_test)")


socket.socket.connect = _no_net
socket.create_connection = _no_net

RESULTS = []
SKIPPED = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok else f" :: {str(detail)[:600]}"))


def skip(name):
    SKIPPED.append(name)
    print(f"skipped {name} (needs the frozen base; {FROZEN} does not exist)")


# ---------------------------------------------------------------- 0. the base copy is the frozen base
BASE_OK = FROZEN.is_dir()
if BASE_OK:
    shutil.copytree(FROZEN, BASE)
    man = json.loads((FROZEN / "manifest.json").read_text())["files"]
    bad = [f for f, h in man.items() if hashlib.sha256((BASE / f).read_bytes()).hexdigest() != h]
    check(f"base copy matches the frozen manifest ({len(man)} files)", not bad, bad)
else:
    skip("base copy matches the frozen manifest")

# ---------------------------------------------------------------- 1. fixtures (copies of the live nightly caches)
FULL_SYMS = ["AMD", "NVDA", "MU", "SPY", "XLK", "TLT", "COIN", "COPX", "BOTZ", "ZZZZ"]
HALF_SYMS = ["AMD", "NVDA", "MU", "SPY", "XLK", "XLY", "TLT", "UUP", "COIN", "COPX", "EDV", "ZROZ", "SOXL", "ZZZZ"]
OUTSIDE = {"20261130": ["COIN", "COPX", "BOTZ"], "20261125": ["COIN", "COPX", "EDV", "ZROZ", "SOXL"],
           "20261124": ["COIN", "COPX", "EDV", "ZROZ", "SOXL"]}
for as_of, names in OUTSIDE.items():
    fx = BUILD / "fixtures" / f"fc2_{as_of}"
    if fx.exists():
        shutil.rmtree(fx)
    (fx / "ondemand" / as_of).mkdir(parents=True)
    shutil.copyfile(LIVE / "runs" / "ml" / "forecast" / f"fc_{as_of}.json", fx / f"fc_{as_of}.json")
    for s in names:
        shutil.copyfile(LIVE / "runs" / "ml" / "forecast" / "ondemand" / as_of / f"{s}.json", fx / "ondemand" / as_of / f"{s}.json")
FC = json.loads((BUILD / "fixtures" / "fc2_20261125" / "fc_20261125.json").read_text(encoding="utf-8"))["forecasts"]
DOC = {s: json.loads((BUILD / "fixtures" / "fc2_20261125" / "ondemand" / "20261125" / f"{s}.json").read_text(encoding="utf-8"))
       for s in OUTSIDE["20261125"]}

# ---------------------------------------------------------------- 2. scenarios
ARGS_FULL = {"symbols": FULL_SYMS, "notional_usd": 3000}
ARGS_HALF = {"symbols": HALF_SYMS, "notional_usd": 3000}
FULL_T = ["09:00", "09:30", "10:00", "10:15", "11:45", "12:00", "12:30", "13:00", "15:00", "15:45", "16:30"]
HALF_T = ["09:00", "09:29", "09:30", "09:45", "09:59", "10:00", "10:15", "11:30", "11:45", "11:59", "12:00", "12:15", "12:30",
          "12:45", "12:59", "13:00", "15:00", "16:30"]
SV = 28773
EVENTS = [{"symbol": "AMD", "mult": 1.08, "reason": "a headline"}, {"symbol": "NVDA", "mult": 1.3, "reason": "an earnings 8-K"},
          {"symbol": "MU", "mult": 1.2, "reason": "an 8-K"}, {"symbol": "TLT", "mult": 1.5, "reason": "a headline"}]
scen = []
for t in FULL_T:
    scen.append({"id": f"full_{t.replace(':', '')}", "now": f"2026-12-01T{t}:00", "as_of": "20261130", "args": ARGS_FULL,
                 "sleeve_value": SV})
scen.append({"id": "full_1000_event", "now": "2026-12-01T10:00:00", "as_of": "20261130", "args": ARGS_FULL,
             "sleeve_value": SV, "event": EVENTS})
scen.append({"id": "full_1000_twocalls", "now": "2026-12-01T10:00:00", "as_of": "20261130", "args": ARGS_FULL,
             "sleeve_value": SV, "look": "L1", "calls": 2})
scen.append({"id": "full_1000_record", "now": "2026-12-01T10:00:00", "as_of": "20261130",
             "args": dict(ARGS_FULL, track_record=True), "sleeve_value": SV, "vers": ["ML4", "ML5"]})
scen.append({"id": "full_record_only", "now": "2026-12-01T10:00:00", "as_of": "20261130",
             "args": {"symbols": [], "track_record": True}, "sleeve_value": SV, "vers": ["ML4", "ML5"]})
for t in HALF_T:
    scen.append({"id": f"half_{t.replace(':', '')}", "now": f"2026-11-27T{t}:00", "as_of": "20261125", "args": ARGS_HALF,
                 "sleeve_value": SV})
for t in ("09:45", "10:00", "13:15"):
    scen.append({"id": f"half_{t.replace(':', '')}_event", "now": f"2026-11-27T{t}:00", "as_of": "20261125", "args": ARGS_HALF,
                 "sleeve_value": SV, "event": EVENTS})
scen.append({"id": "half_1000_twocalls", "now": "2026-11-27T10:00:00", "as_of": "20261125", "args": ARGS_HALF,
             "sleeve_value": SV, "look": "L1", "calls": 2})
scen.append({"id": "half_1000_intraday_fail", "now": "2026-11-27T10:00:00", "as_of": "20261125", "args": ARGS_HALF,
             "sleeve_value": SV, "intraday_fail": True})
scen.append({"id": "half_1000_livefail", "now": "2026-11-27T10:00:00", "as_of": "20261125", "args": ARGS_HALF,
             "sleeve_value": SV, "live_fail": True})     # fourth build, change d: live not importable in that scenario
scen.append({"id": "half_1000_record", "now": "2026-11-27T10:00:00", "as_of": "20261125",
             "args": dict(ARGS_HALF, track_record=True), "sleeve_value": SV, "vers": ["ML4", "ML5"]})
for t in ("10:00", "12:30"):                 # the guard: a table as of an older close on the half day
    scen.append({"id": f"half_stale_{t.replace(':', '')}", "now": f"2026-11-27T{t}:00", "as_of": "20261124",
                 "args": ARGS_HALF, "sleeve_value": SV, "event": EVENTS})
SCEN = SCRATCH / "scenarios.json"
SCEN.write_text(json.dumps(scen, indent=1), encoding="utf-8")


def run(tree, name, *extra):
    p = subprocess.run([sys.executable, "-B", str(RUNNER), str(tree), str(SCEN), str(OUT / f"{name}.json"), str(SCRATCH),
                        *extra], cwd=str(SCRATCH), capture_output=True, text=True, timeout=3000)
    (OUT / f"{name}_runner_stdout_out.txt").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr, encoding="utf-8")
    check(f"runner {name} exits 0", p.returncode == 0, p.stderr[-1500:])
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8")) if p.returncode == 0 else {}


OUT.mkdir(exist_ok=True)
new = run(TREE, "half_tree")
if BASE_OK:
    old = run(BASE, "half_base")
    raw = run(BASE, "half_base_nohalf", "--no-half-days")
else:
    old = raw = None
    skip("runner half_base exits 0")
    skip("runner half_base_nohalf exits 0")
if not new or (BASE_OK and not (old and raw)):
    print(f"{sum(ok for _, ok in RESULTS)} passed, {sum(not ok for _, ok in RESULTS)} failed")
    sys.exit(1)

VERS = ("ML2", "ML3", "ML4", "ML5")
W = runpy.run_path(str(WORDS))
HL = W["HALF_LINE"].format(**W["HALF_FIGURES"])
HLP = W["HALF_LINE_PRE"].format(**W["HALF_FIGURES"])
SESS_COLS = " next60±%(10-90) rest_of_day±%(10-90)"
F_R1, F_N60, F_ROD = 0.55, 0.78, 0.56                     # fix 1: the stated factors, typed here independently
check("(f) words.py's factors are the stated ones (0.55, 0.78, 0.56)",
      (W["HALF_R1"], W["HALF_N60"], W["HALF_ROD"]) == (F_R1, F_N60, F_ROD))
BOND = {"TLT", "UUP", "EDV"}                    # TLT, UUP: bondfx.GROUPS; EDV: an outside fund bondfx.group names (its note)
# fourth build (words.py fourth version, change b): a row whose note says "outside the validated universe" (scored on
# request: COIN a stock, COPX / ZROZ / SOXL ETFs, EDV a bond fund) keeps range1, move$ and sleeve% unscaled too; its next60
# and rest_of_day are scaled like every row's
OUTSIDE_ROWS = {"COIN", "COPX", "EDV", "ZROZ", "SOXL"}
UNSCALED = BOND | OUTSIDE_ROWS
NONBOND = ["AMD", "NVDA", "MU", "SPY", "XLK", "XLY"]          # range1 scaled: the validated universe's stocks and ETFs


def text(res, sid, ver, k=0):
    return res[sid][ver]["texts"][k]


def h(x):
    return "na" if x is None else f"{round(x / 2, 2):g}"


def trip3(a, lo, hi):
    return f"{h(a)}({h(lo)}-{h(hi)})"


def parse(t):
    L = t.split("\n")
    hdr = next(ln for ln in L if ln.startswith("sym close range1")).split(" ")
    rows = {}
    for ln in L[L.index(" ".join(hdr)) + 1:]:
        if ln == "":
            break
        tok = ln.split(" ")
        rows[tok[0]] = tok
    return L, hdr, rows


def col(hdr, tok, name):
    return tok[hdr.index(name)]


def note_of(hdr, tok):
    return " ".join(tok[len(hdr) - 1:])


# ---------------------------------------------------------------- (a) full day: byte-identical (ML2-ML5)
for sc in scen:
    sid = sc["id"]
    if not sid.startswith("full_") or "record" in sid:
        continue
    for v in VERS:
        if not BASE_OK:
            skip(f"(a) {sid} {v}: text byte-identical to the frozen base")
            skip(f"(a) {sid} {v}: log identical (no half-day line)")
            continue
        same_t = new[sid][v]["texts"] == old[sid][v]["texts"]
        check(f"(a) {sid} {v}: text byte-identical to the frozen base", same_t,
              next((f"{a!r} != {b!r}" for a, b in zip(new[sid][v]["texts"][0].split("\n"), old[sid][v]["texts"][0].split("\n"))
                    if a != b), ""))
        check(f"(a) {sid} {v}: log identical (no half-day line)", new[sid][v]["log"] == old[sid][v]["log"], new[sid][v]["log"])
t = text(new, "full_1000", "ML4")
check("(a) the full-day fixture has session columns, a market-now line, scored outside names and a cost-only row",
      SESS_COLS in t and "\nmarket now: SPY " in t and "\nCOIN " in t and "\nCOPX " in t and "\nZZZZ " in t
      and "cost from live data (rough)" in t, t)
L_, hdr_, rows_ = parse(text(new, "full_1000_event", "ML2"))
if BASE_OK:
    check("(a) full-day correction notes are the unscaled events.note figures (base's own text)",
          "uncorrected ±" in note_of(hdr_, rows_["AMD"]) and text(new, "full_1000_event", "ML2") == text(old, "full_1000_event", "ML2"))
else:
    skip("(a) full-day correction notes are the unscaled events.note figures (base's own text)")

# ---------------------------------------------------------------- (b) the half day, look by look (fix 5: next60's slots)
LABEL4 = {"09:30": "09:30", "09:45": "09:30", "09:59": "09:30", "10:00": "10:00", "10:15": "10:00", "11:30": "11:30",
          "11:45": "11:30", "11:59": "11:30", "12:00": "12:00", "12:15": "12:00", "12:30": "12:30", "12:45": "12:30",
          "12:59": "12:30"}
NUM3 = re.compile(r"[\d.]+\([\d.]+-[\d.]+\)")
for t_ in HALF_T:
    sid = f"half_{t_.replace(':', '')}"
    insess = "09:30" <= t_ < "13:00"
    n60_given = "10:00" <= t_ < "12:00"
    for v in VERS:
        L = text(new, sid, v).split("\n")
        if insess:
            lab = LABEL4[t_] if v in ("ML4", "ML5") else t_
            want = "as of the close of 2026-11-25; " + W["HALF_SESSION"].format(hhmm=lab)
        else:
            want = "as of the close of 2026-11-25; session ranges from 09:30 ET"
        check(f"(b) {sid} {v}: first line", L[0] == want, f"{L[0]!r} want {want!r}")
        mi = next(i for i, ln in enumerate(L) if ln.startswith("market:"))
        if v == "ML2":
            hi = mi + 1
            check(f"(b) {sid} ML2: no market-now line (ML2 has none)", not any(ln.startswith("market now") for ln in L))
        else:
            mn = L[mi + 1]
            hi = mi + 2
            if t_ < "09:30" and not BASE_OK:
                skip(f"(b) {sid} {v}: market now is the pre-market branch, unchanged")
            elif t_ < "09:30":
                exp_mn = next(ln for ln in text(old, sid, v).split("\n") if ln.startswith("market now"))
                check(f"(b) {sid} {v}: market now is the pre-market branch, unchanged", mn == exp_mn and "pre-market" in mn,
                      f"{mn!r} vs {exp_mn!r}")
            elif insess and not BASE_OK:
                skip(f"(b) {sid} {v}: market now is the full day's arithmetic line")
            elif insess:
                exp_mn = next(ln for ln in text(raw, sid, v).split("\n") if ln.startswith("market now"))
                check(f"(b) {sid} {v}: market now is the full day's arithmetic line", mn == exp_mn and
                      mn.startswith("market now: SPY ") and "size_scale_now" not in mn, f"{mn!r} vs {exp_mn!r}")
            else:
                check(f"(b) {sid} {v}: market now: the session has closed", mn == "market now: the session has closed", mn)
        check(f"(b) {sid} {v}: the half line right after the market{'' if v == 'ML2' else ' now'} line, "
              f"{'HALF_LINE' if insess else 'HALF_LINE_PRE'}", L[hi] == (HL if insess else HLP), L[hi])
        check(f"(b) {sid} {v}: one half line only", sum(ln.startswith("half day:") for ln in L) == 1)
        _, hdr, rows = parse(text(new, sid, v))
        check(f"(b) {sid} {v}: session columns {'present' if insess else 'absent'}", (SESS_COLS in " ".join(hdr)) == insess, hdr)
        if insess:
            cov = [s for s in ("AMD", "NVDA", "MU", "SPY", "XLK", "XLY", "TLT", "UUP") if s in rows]
            n60 = [col(hdr, rows[s], "next60±%(10-90)") for s in cov]
            rod = [col(hdr, rows[s], "rest_of_day±%(10-90)") for s in cov]
            if n60_given:
                check(f"(b) fix 5 {sid} {v}: next60 given (numeric) on every covered row at the {LABEL4[t_]} slot",
                      len(cov) == 8 and all(NUM3.fullmatch(x) for x in n60), n60)
            else:
                check(f"(b) fix 5 {sid} {v}: next60 printed as a missing figure, na(na-na), on every covered row "
                      f"({'the 09:30 slot' if t_ < '10:00' else 'from the 12:00 slot'})",
                      len(cov) == 8 and all(x == "na(na-na)" for x in n60), n60)
            check(f"(b) fix 5 {sid} {v}: rest_of_day numeric on every covered row", all(NUM3.fullmatch(x) for x in rod), rod)
        check(f"(b) {sid} {v}: no 'no session ranges on half-days' or 'no intraday line' text",
              "not validated)" not in L[0] and "no intraday line on half-days" not in "\n".join(L))
        check(f"(b) {sid} {v}: no log line (the guard holds)", new[sid][v]["log"] == [], new[sid][v]["log"])

# ---------------------------------------------------------------- (c) exact figures from the raw inputs (fixes 1, 3, 4, 5)
def raw_range1(s, mult=None):
    r = FC.get(s) or DOC[s]["row"]
    a, lo, hi = r.get("range1_pct"), r.get("range1_lo"), r.get("range1_hi")
    if mult is not None:                         # the runner's injected correction: b[...] * k
        a, lo, hi = a * mult, lo * mult, hi * mult
    return a, lo, hi


def scaled(x, f):
    return None if x is None else x * f


def move_tokens(one, p90, sv=SV, notional=3000):
    usd = lambda x: f"{notional * x / 200:.0f}" if x is not None else "na"
    pct = lambda x: f"{round(notional * x / 2 / sv, 2):g}" if x is not None else "na"
    return f"±{usd(one)}({usd(p90)})", f"±{pct(one)}({pct(p90)})"


MULT = {e["symbol"]: e["mult"] for e in EVENTS}
cnt = {"range1": 0, "range1_teeth": 0, "next60": 0, "next60_teeth": 0, "rod": 0, "rod_teeth": 0, "move": 0, "bond": 0,
       "note": 0, "outside": 0, "outside_sess": 0}
SCALED_SIDS = [f"half_{x.replace(':', '')}" for x in HALF_T] + ["half_0945_event", "half_1000_event", "half_1315_event"]
for sid in SCALED_SIDS:
    ev = sid.endswith("_event")
    for v in VERS:
        if not BASE_OK:
            skip(f"(c) {sid} {v}: header row identical to the unscaled base's")
            skip(f"(c) {sid} {v}: range1, move$, sleeve%, next60, rest_of_day and the correction note exact from the raw "
                 f"inputs; bond fund rows unscaled; every other column unchanged")
            continue
        _, hdr, rows = parse(text(new, sid, v))
        t_ = sid.split("_")[1]
        # the unscaled reference: the base with no half day during 09:30-12:59 (both print session columns); before 09:30
        # and from 13:00 the frozen base as it is (no session columns on a half day, nothing scaled), as this tree prints
        ref = raw if "0930" <= t_ < "1300" else old
        _, hdr_b, rows_b = parse(text(ref, sid, v))
        intra = new[sid][v]["intra"]
        errs = []
        check(f"(c) {sid} {v}: header row identical to the unscaled base's", hdr == hdr_b)
        for s in HALF_SYMS:
            if s not in rows:
                errs.append(f"{s} missing")
                continue
            a, b = rows[s], rows_b[s]
            if a[1] == "not" or col(hdr, a, "range1±%(10-90)") == "na":     # not covered / cost-only (ZZZZ): unchanged
                errs += [] if a == b else [f"{s} cost-only or not-covered line differs"]
                continue
            m = MULT.get(s) if ev else None
            r1 = raw_range1(s, m) if s not in ("EDV",) else None
            bond = s in UNSCALED
            # fix 1 and fix 4: range1 (and move$, sleeve%) times 0.55, except a bond, credit or currency fund's row and
            # (fourth build, change b) a row outside the validated universe
            if bond:
                cnt["bond" if s in BOND else "outside"] += 1
                for c in ("range1±%(10-90)", "move$±(90)", "sleeve%±(90)"):
                    if col(hdr, a, c) != col(hdr_b, b, c):
                        errs.append(f"fix 4 {s} {c} {col(hdr, a, c)} != unscaled {col(hdr_b, b, c)}")
                if r1 is not None and col(hdr, a, "range1±%(10-90)") != trip3(*r1):
                    errs.append(f"fix 4 {s} range1 {col(hdr, a, 'range1±%(10-90)')} != raw {trip3(*r1)}")
                if r1 is not None and s in OUTSIDE_ROWS and (col(hdr, a, "move$±(90)"), col(hdr, a, "sleeve%±(90)")) \
                        != move_tokens(r1[0], r1[2]):
                    errs.append(f"b {s} move$/sleeve% {col(hdr, a, 'move$±(90)')} {col(hdr, a, 'sleeve%±(90)')} != "
                                f"unscaled {move_tokens(r1[0], r1[2])}")
                if s in OUTSIDE_ROWS and "outside the validated universe" not in note_of(hdr, a):
                    errs.append(f"b {s}: the note lacks 'outside the validated universe'")
            else:
                want = trip3(*(scaled(x, F_R1) for x in r1))
                cnt["range1"] += 1
                if col(hdr, a, "range1±%(10-90)") != want:
                    errs.append(f"fix 1 {s} range1 {col(hdr, a, 'range1±%(10-90)')} != {want}")
                cnt["range1_teeth"] += want != trip3(*(scaled(x, 0.5489) for x in r1))
                if col(hdr, a, "range1±%(10-90)") == col(hdr_b, b, "range1±%(10-90)"):
                    errs.append(f"fix 4 {s} (not a bond fund) range1 is not scaled")
                mv, sl = move_tokens(scaled(r1[0], F_R1), scaled(r1[2], F_R1))
                cnt["move"] += 1
                if (col(hdr, a, "move$±(90)"), col(hdr, a, "sleeve%±(90)")) != (mv, sl):
                    errs.append(f"{s} move$/sleeve% {col(hdr, a, 'move$±(90)')} {col(hdr, a, 'sleeve%±(90)')} != {mv} {sl}")
            # fix 5: next60 (times 0.78) at clock 10:00-11:59 only; rest_of_day (times 0.56) at 09:30-12:59
            if "next60±%(10-90)" in hdr and s in intra:
                x = intra[s]
                w60 = trip3(*(scaled(y, F_N60) for y in x[:3])) if "1000" <= t_ < "1200" else "na(na-na)"
                wrd = trip3(*(scaled(y, F_ROD) for y in x[3:]))
                cnt["next60"] += w60 != "na(na-na)"
                cnt["next60_teeth"] += w60 != "na(na-na)" and w60 != trip3(*(scaled(y, 0.7818) for y in x[:3]))
                cnt["rod"] += 1
                cnt["rod_teeth"] += wrd != trip3(*(scaled(y, 0.558) for y in x[3:]))
                cnt["outside_sess"] += s in OUTSIDE_ROWS and wrd != trip3(*x[3:])     # b: scaled in an outside row too
                if col(hdr, a, "next60±%(10-90)") != w60:
                    errs.append(f"fix 5 {s} next60 {col(hdr, a, 'next60±%(10-90)')} != {w60}")
                if col(hdr, a, "rest_of_day±%(10-90)") != wrd:
                    errs.append(f"fix 5 {s} rest_of_day {col(hdr, a, 'rest_of_day±%(10-90)')} != {wrd}")
                if col(hdr_b, b, "rest_of_day±%(10-90)") != trip3(*x[3:]):
                    errs.append(f"{s}: the recorded intraday row is not what the unscaled base printed")
            # every other figure unchanged
            keep = [k for k in hdr if k not in ("range1±%(10-90)", "next60±%(10-90)", "rest_of_day±%(10-90)",
                                                 "move$±(90)", "sleeve%±(90)", "note")]
            for k in keep:
                if col(hdr, a, k) != col(hdr_b, b, k):
                    errs.append(f"{s} {k} {col(hdr, a, k)} != {col(hdr_b, b, k)}")
            # fix 3: the note's uncorrected figure scaled as range1 is (not for a bond fund); the rest of the note unchanged
            na_, nb_ = note_of(hdr, a), note_of(hdr_b, b)
            if ev and s in MULT:
                cnt["note"] += 1
                full = FC[s]["range1_pct"]
                wn = f"(uncorrected ±{round(full * (1 if bond else F_R1) / 2, 2):g})"
                if wn not in na_ or nb_.replace(f"(uncorrected ±{round(full / 2, 2):g})", wn) != na_:
                    errs.append(f"fix 3 {s} note {na_!r} (want {wn} in place of the unscaled {nb_!r})")
            elif na_ != nb_:
                errs.append(f"{s} note {na_!r} != {nb_!r}")
        check(f"(c) {sid} {v}: range1, move$, sleeve%, next60, rest_of_day and the correction note exact from the raw inputs; "
              f"bond fund rows unscaled; every other column unchanged", not errs, errs[:6])
if BASE_OK:
    check(f"(c) compared {cnt}: some figures would print differently with the fitted 0.5489/0.7818/0.558 (the test tells "
          f"them apart)", cnt["range1"] > 400 and cnt["range1_teeth"] > 20 and cnt["next60"] > 100 and cnt["next60_teeth"] > 5
          and cnt["rod"] > 200 and cnt["rod_teeth"] > 5 and cnt["bond"] > 100 and cnt["note"] >= 36
          and cnt["outside"] > 200 and cnt["outside_sess"] > 50, cnt)
else:
    skip("(c) compared counts: some figures would print differently with the fitted 0.5489/0.7818/0.558")

# fix 4, both sides, named: TLT and UUP (listed funds) and EDV (an outside fund bondfx.group names) keep range1; ZROZ
# ("PIMCO 25+ YR ZERO CPN US TIF": no bond term in IBKR's long name, so bondfx.group gives none) and SOXL are not bond
# funds but (fourth build, change b) are outside the validated universe, as COIN and COPX are: they keep range1 too, and
# their rest_of_day is scaled; SPY, XLK (validated ETFs) and AMD, NVDA (validated stocks) are scaled
_, hdr, rows = parse(text(new, "half_1000", "ML4"))
if BASE_OK:
    _, hdr_b, rows_b = parse(text(raw, "half_1000", "ML4"))
for s in ("TLT", "UUP", "EDV"):
    if not BASE_OK:
        skip(f"(c) fix 4 {s}: a bond, credit or currency fund's range1 is not scaled")
        continue
    check(f"(c) fix 4 {s}: a bond, credit or currency fund's range1 is not scaled ({col(hdr, rows[s], 'range1±%(10-90)')})",
          col(hdr, rows[s], "range1±%(10-90)") == col(hdr_b, rows_b[s], "range1±%(10-90)")
          and "bond, credit or currency fund" in note_of(hdr, rows[s]))
INTRA_1000 = new["half_1000"]["ML4"]["intra"]
check("(c) b fixture: COIN (an outside stock) has session figures at the 10:00 half-day look (COPX, ZROZ and SOXL have no "
      "30-minute bars on disk, so no session figures)", "COIN" in INTRA_1000 and not {"COPX", "ZROZ", "SOXL"} & set(INTRA_1000),
      sorted(INTRA_1000))
for s in ("COPX", "COIN", "ZROZ", "SOXL"):
    if not BASE_OK:
        skip(f"(c) b {s}: not a bond fund, outside the validated universe: range1, move$, sleeve% not scaled, next60 and "
             f"rest_of_day (where given) scaled")
        continue
    check(f"(c) b {s}: not a bond fund, outside the validated universe: range1, move$, sleeve% not scaled, next60 and "
          f"rest_of_day (where given) scaled",
          all(col(hdr, rows[s], c) == col(hdr_b, rows_b[s], c) for c in ("range1±%(10-90)", "move$±(90)", "sleeve%±(90)"))
          and (s not in INTRA_1000 or (
              col(hdr, rows[s], "rest_of_day±%(10-90)") != col(hdr_b, rows_b[s], "rest_of_day±%(10-90)")
              and col(hdr, rows[s], "rest_of_day±%(10-90)") == trip3(*(scaled(y, F_ROD) for y in INTRA_1000[s][3:]))
              and col(hdr, rows[s], "next60±%(10-90)") == trip3(*(scaled(y, F_N60) for y in INTRA_1000[s][:3]))))
          and "outside the validated universe" in note_of(hdr, rows[s])
          and "bond, credit or currency fund" not in note_of(hdr, rows[s]), (" ".join(rows[s]), " ".join(rows_b[s]),
                                                                             new["half_1000"]["ML4"]["intra"].get(s)))
for s in ("SPY", "XLK", "AMD", "NVDA"):
    if not BASE_OK:
        skip(f"(c) fix 4 / b {s}: of the validated universe, not a bond fund: range1 scaled")
        continue
    check(f"(c) fix 4 / b {s}: of the validated universe, not a bond fund: range1 scaled",
          col(hdr, rows[s], "range1±%(10-90)") != col(hdr_b, rows_b[s], "range1±%(10-90)")
          and "bond, credit or currency fund" not in note_of(hdr, rows[s])
          and "outside the validated universe" not in note_of(hdr, rows[s]))

# fix 3 on the other side: a stale half-day table (older close) and the full day keep the unscaled note
for sid in ("half_stale_1000", "half_stale_1230"):
    _, hdr, rows = parse(text(new, sid, "ML2"))
    check(f"(c) fix 3 {sid}: the correction notes are unscaled (nothing is scaled when the guard does not hold)",
          all(f"(uncorrected ±{round(json.loads((BUILD / 'fixtures' / 'fc2_20261124' / 'fc_20261124.json').read_text())['forecasts'][s]['range1_pct'] / 2, 2):g})"
              in note_of(hdr, rows[s]) for s in MULT))

# ---------------------------------------------------------------- (d) the words, character for character
sys.modules.setdefault("tws", types.ModuleType("tws"))
_live = types.ModuleType("live")
_live.HOLIDAYS = {"2026-11-26", "2026-12-25"}
_live.HALF_DAYS = {"2026-11-27", "2026-12-24"}
sys.modules["live"] = _live
sys.path.insert(0, str(TREE))
import forecast  # noqa: E402
import forecast3  # noqa: E402

for k in ("HALF_SESSION", "HALF_LINE", "HALF_LINE_PRE", "HALF_FIGURES", "HALF_R1", "HALF_N60", "HALF_ROD"):
    check(f"(d) forecast.{k} == words.{k}", getattr(forecast, k) == W[k] and type(getattr(forecast, k)) is type(W[k]),
          (getattr(forecast, k), W[k]))
check("(d) the printed half lines are words.py's, filled with words.HALF_FIGURES",
      HL in text(new, "half_1000", "ML4") and HLP in text(new, "half_0900", "ML4") and HL in text(new, "half_1000", "ML5"))
check("(d) NOW_SHIPS stays off", forecast3.NOW_SHIPS is False)

# _half_note: every form events.note prints, both sides (fix 3)
for note, shipped, want in [
        ("range1 corrected for a headline (uncorrected ±3.96)", 7.92, "range1 corrected for a headline (uncorrected ±2.18)"),
        ("range1 corrected for an earnings 8-K (uncorrected ±1.5); 8-K 11-26 16:05 ET (after close): 2.02 results",
         3.0, "range1 corrected for an earnings 8-K (uncorrected ±0.83); 8-K 11-26 16:05 ET (after close): 2.02 results"),
        # (3.0 * 0.55 = 1.6500000000000001 in floating point, so its half rounds to 0.83, as range1's own column does)
        ("range1 corrected for an 8-K (uncorrected ±2)", None, "range1 corrected for an 8-K (uncorrected ±1.1)"),
        ("range1 corrected for an 8-K (uncorrected ±2.01)", 4.0, "range1 corrected for an 8-K (uncorrected ±1.11)"),
        ("next earnings 2026-12-17 (after close; Alpha Vantage calendar)", 5.0,
         "next earnings 2026-12-17 (after close; Alpha Vantage calendar)"),
        ("", None, "")]:
    got = forecast._half_note(note, shipped)
    check(f"(d) fix 3 _half_note({note[:50]!r}, {shipped}) -> {want[-40:]!r}", got == want, got)
check("(d) fix 3: _half_note uses the raw uncorrected figure when it is the one printed (7.92 -> 2.18, not 3.96 x 0.55 = 2.178)",
      forecast._half_note("(uncorrected ±3.96)", 7.92) == "(uncorrected ±2.18)")
# _half_bondfx: the code's test, both sides
check("(d) fix 4 _half_bondfx: listed funds by symbol, an outside fund by its note's clause; a stock, an equity ETF, an "
      "unnamed bond fund (ZROZ) not",
      forecast._half_bondfx("TLT", {"note": ""}) and forecast._half_bondfx("UUP", {"note": None})
      and forecast._half_bondfx("EDV", {"note": "outside the validated universe (an ETF: session ranges were validated on "
                                                "stocks); bond, credit or currency fund (validated on 8 listed funds, not "
                                                "on this one)"})
      and not forecast._half_bondfx("SPY", {"note": ""}) and not forecast._half_bondfx("AMD", {"note": "8-K x"})
      and not forecast._half_bondfx("ZROZ", {"note": DOC["ZROZ"]["row"].get("note") or ""}))
# fourth build, change b: _half_outside, both sides (the note's words "outside the validated universe", as _flags writes them)
check("(d) b _half_outside: a stock and an ETF scored on request (their notes as _flags writes them) are outside; a "
      "validated row (no note, an 8-K note, a listed bond fund's note, None) is not",
      forecast._half_outside({"note": "outside the validated universe; no 8-K earnings correction"})
      and forecast._half_outside({"note": "outside the validated universe (an ETF: session ranges were validated on stocks)"})
      and forecast._half_outside({"note": "outside the validated universe (an ETF: session ranges were validated on stocks); "
                                          "leveraged, inverse or volatility product (daily reset): not validated"})
      and not forecast._half_outside({"note": ""}) and not forecast._half_outside({"note": None})
      and not forecast._half_outside({})
      and not forecast._half_outside({"note": "range1 corrected for an earnings 8-K (uncorrected ±1.5)"})
      and not forecast._half_outside({"note": "bond, credit or currency fund: range1 from its own last 20 sessions"})
      and not forecast._half_outside({"note": "outside the validated"}))

# ---------------------------------------------------------------- (e) the intraday model fails on a half day
for v in VERS:
    L = text(new, "half_1000_intraday_fail", v).split("\n")
    hdr = next(ln for ln in L if ln.startswith("sym close range1"))
    check(f"(e) {v}: intraday failure gives HALF_LINE_PRE and no session columns",
          HLP in L and HL not in L and SESS_COLS not in hdr
          and L[0] == "as of the close of 2026-11-25; session ranges unavailable (RuntimeError: harness: intraday model failed)",
          L[:4])

# ---------------------------------------------------------------- (h) the guard
for sid in ("half_stale_1000", "half_stale_1230"):
    for v in VERS:
        if not BASE_OK:
            skip(f"(h) {sid} {v}: a table as of an older close on the half day: text identical to the frozen base")
            skip(f"(h) {sid} {v}: one log line, and the base logs none")
            continue
        check(f"(h) {sid} {v}: a table as of an older close on the half day: text identical to the frozen base",
              new[sid][v]["texts"] == old[sid][v]["texts"])
        lg = [x for x in new[sid][v]["log"] if x.startswith("half day")]
        check(f"(h) {sid} {v}: one log line, and the base logs none",
              len(lg) == 1 and old[sid][v]["log"] == [] and new[sid][v]["log"] == lg
              and lg[0] == ("half day 2026-11-27: the table is as of the 20261124 close, whose next session is 2026-11-25, "
                            "not today; nothing is scaled and the half-day lines are not printed"), new[sid][v]["log"])
from datetime import datetime  # noqa: E402
from zoneinfo import ZoneInfo  # noqa: E402

ET = ZoneInfo("America/New_York")
said = []
forecast.LOG = said.append
cases = [("20261125", datetime(2026, 11, 27, 10, 0, tzinfo=ET), True, 0),
         ("20261124", datetime(2026, 11, 27, 10, 0, tzinfo=ET), False, 1),
         ("20261127", datetime(2026, 11, 27, 14, 0, tzinfo=ET), False, 1),
         ("20261223", datetime(2026, 12, 24, 9, 0, tzinfo=ET), True, 0),
         ("20261222", datetime(2026, 12, 24, 9, 0, tzinfo=ET), False, 1),
         ("20261130", datetime(2026, 12, 1, 10, 0, tzinfo=ET), False, 0),
         ("20261223", datetime(2026, 12, 23, 10, 0, tzinfo=ET), False, 0)]
for as_of, now, want, nlog in cases:
    said.clear()
    got = forecast.half_scope(as_of, now, log=True)
    check(f"(h) half_scope({as_of}, {now:%Y-%m-%d %H:%M}) is {want} with {nlog} log line(s)", got is want and len(said) == nlog,
          (got, said))
said.clear()
check("(h) half_scope without log= logs nothing", forecast.half_scope("20261124", datetime(2026, 11, 27, 10, tzinfo=ET)) is False
      and said == [])
# fourth build, change d: live cannot be imported -> ONE LOG line from the call's logging ask (forecast.run's
# half_scope(log=True)), none from the silent asks (forecast3, forecast4); every day is then a full day, as before
said.clear()
check("(h) d: with live importable, _half_days(log=True) logs nothing", forecast._half_days(log=True) == _live.HALF_DAYS
      and said == [], said)
sys.modules["live"] = None                                 # "import live" now raises ImportError
try:
    said.clear()
    hd = forecast._half_days(log=True)
    check("(h) d: live not importable: _half_days(log=True) gives no half day and writes one LOG line saying detection is off "
          "and why", hd == set() and len(said) == 1 and said[0].startswith("half-day detection is off: live could not be "
                                                                            "imported (ModuleNotFoundError: ")
          and said[0].endswith("; every day is treated as a full day") and "\n" not in said[0], said)
    said.clear()
    got = forecast.half_scope("20261125", datetime(2026, 11, 27, 10, 0, tzinfo=ET), log=True)
    check("(h) d: live not importable: half_scope(.., log=True) on the half day is False with exactly one LOG line",
          got is False and len(said) == 1 and said[0].startswith("half-day detection is off"), said)
    said.clear()
    got = (forecast.half_scope("20261125", datetime(2026, 11, 27, 10, 0, tzinfo=ET)), forecast._half_days(),
           forecast3._holidays())
    check("(h) d: live not importable: the silent asks (half_scope without log=, _half_days(), forecast3._holidays) log "
          "nothing and behave as before (no half day)", got == (False, set(), (set(), set())) and said == [], (got, said))
    def _raising(m):
        raise RuntimeError("LOG down")
    forecast.LOG = _raising
    check("(h) d: a LOG that raises costs nothing", forecast._half_days(log=True) == set())
    forecast.LOG = said.append
finally:
    sys.modules["live"] = _live
said.clear()
check("(h) d: live importable again: the half day is back, no line", forecast.half_scope(
    "20261125", datetime(2026, 11, 27, 10, 0, tzinfo=ET), log=True) is True and said == [], said)
# the whole call (runner scenario half_1000_livefail: live is None in sys.modules for that scenario): one line a call in
# every version, the text exactly the frozen base's under the same failure (it behaves as now)
for v in VERS:
    lg = new["half_1000_livefail"][v]["log"]
    check(f"(h) d: {v}: a whole call with live not importable writes exactly one LOG line, the detection-off line",
          len(lg) == 1 and lg[0].startswith("half-day detection is off: live could not be imported (ModuleNotFoundError: "), lg)
    t_lf = text(new, "half_1000_livefail", v)
    check(f"(h) d: {v}: ... and prints the full day's table (no half line, unscaled range1)",
          "half day:" not in t_lf and "session ranges at the 10:00 look" in t_lf.split("\n")[0], t_lf.split("\n")[:3])
    if not BASE_OK:
        skip(f"(h) d: {v}: ... text identical to the frozen base's under the same failure, which logs nothing")
        continue
    check(f"(h) d: {v}: ... text identical to the frozen base's under the same failure, which logs nothing",
          new["half_1000_livefail"][v]["texts"] == old["half_1000_livefail"][v]["texts"]
          and old["half_1000_livefail"][v]["log"] == [], old["half_1000_livefail"][v]["log"])
_live.HALF_DAYS = set()
check("(h) with no half day known, nothing is a half day", forecast.half_scope("20261125", datetime(2026, 11, 27, 10, tzinfo=ET))
      is False)

# ---------------------------------------------------------------- the later call of a look (legend reference) on the half day
for v in ("ML2", "ML4", "ML5"):
    t2 = text(new, "half_1000_twocalls", v, 1).split("\n")
    check(f"{v}: the look's second call prints the half line too", HL in t2 and t2[0] == text(new, "half_1000_twocalls", v, 0)
          .split("\n")[0], t2[:5])

# ---------------------------------------------------------------- (k) fix 2: what ML5 serves with no book
for sid in ("half_1000", "half_1200", "half_0900", "half_1000_event"):
    check(f"(k) fix 2 {sid}: ML5 with no book and no record asked = ML4's text (nothing else changes)",
          text(new, sid, "ML5") == text(new, sid, "ML4"))
for sid in ("full_1000_record", "half_1000_record", "full_record_only"):
    if not BASE_OK:
        skip(f"(k) fix 2 {sid}: ML5 (book None) serves ML5's record after the same rows; the frozen base served ML4's")
        continue
    t4, t5 = text(new, sid, "ML4"), text(new, sid, "ML5")
    b4, b5 = text(old, sid, "ML4"), text(old, sid, "ML5")
    i4 = t4.find("Forecast tool track record")
    i5 = t5.find("Forecast tool track record")
    check(f"(k) fix 2 {sid}: ML5 (book None) serves ML5's record after the same rows; the frozen base served ML4's",
          i4 >= 0 and i5 == i4 and t5[:i5] == t4[:i4] and W["RECORD_NEW_HALF"] in t5[i5:] and W["RECORD_OLD_HALF"] not in t5
          and t5.endswith(W["RECORD_HALF"]) and W["RECORD_TOEND"] in t5 and W["RECORD_BOOK_END"] in t5
          and W["RECORD_OLD_HALF"] in t4 and b5 == b4 and (t4 == b4 or sid.startswith("half_")), (i4, i5, t5[-200:]))

n_ok = sum(ok for _, ok in RESULTS)
n_bad = len(RESULTS) - n_ok
print(f"{n_ok} passed, {n_bad} failed")
if SKIPPED:
    print(f"{len(SKIPPED)} skipped (the frozen base {FROZEN} does not exist)")
sys.exit(1 if n_bad else 0)
