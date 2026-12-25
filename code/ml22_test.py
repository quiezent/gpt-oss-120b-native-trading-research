"""ML2.2 checks (no network, no gateway). The build: a release dated today counts once FRED has posted all of it (for GDP,
the growth-rate series itself); ISM and FOMC minutes count on their own day after their hour; the calendar is swapped in
whole; one build at a time. The loop's intraday rebuild: starts 40 minutes after a release with no value, waits 30
minutes between tries, stops at 6 tries or 15:00 ET, never runs two at once or beside another build, kills a hung one."""
import contextlib
import io
import json
import sys
import tempfile
import types
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import live
from ml_research import macro_feats
from ml_research import macro_fetch as mf

ET = ZoneInfo("America/New_York")
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("ok   " if cond else "FAIL ") + name)


def fake_fred(series, release_dates):
    """series: {id: (vintage_dates, [(obs_date, value, rt_start)])}; every row's realtime_end is open."""
    def get(path, **p):
        if path == "release/dates":
            return {"release_dates": [{"date": d} for d in release_dates]}
        if path == "series/vintagedates":
            return {"vintage_dates": series[p["series_id"]][0]}
        if path == "series/observations":
            return {"observations": [dict(date=d, value=str(v), realtime_start=a, realtime_end="9999-12-31")
                                     for d, v, a in series[p["series_id"]][1]]}
        if path == "series":
            vd = series[p["series_id"]][0]
            return {"seriess": [{"last_updated": f"{max(vd)} 09:24:00-05"}]}
        raise AssertionError(path)
    return get


def build(release, series, release_dates, today):
    mf.RELEASES = [release]
    mf.TODAY = today
    mf._vint_cache.clear()
    mf.fred.get = fake_fred(series, release_dates)
    ev, rep = mf.fred_events()
    return {e["date"]: e for e in ev}, rep[release[0]], ev


# ---------------------------------------------------------------- payrolls on 6 Nov
NFP = ("nfp", "Employment Situation", 50, "08:30", "BLS", 1, "PAYEMS",
       [("nfp_change_k", "PAYEMS", "chg", "M"), ("unemployment_rate", "UNRATE", "lin", "M")])
OLD = {"PAYEMS": [("2026-08-01", 100000.0, "2026-09-05"), ("2026-09-01", 100029.0, "2026-10-02")],
       "UNRATE": [("2026-08-01", 4.2, "2026-09-05"), ("2026-09-01", 4.2, "2026-10-02")]}
DATES = ["2026-09-05", "2026-10-02", "2026-11-06", "2026-12-04"]


def nfp(payems_today=True, unrate_today=True, revision_only=False):
    s = {}
    for k, rows in OLD.items():
        posted = payems_today if k == "PAYEMS" else unrate_today
        new = []
        if posted:
            new = [("2026-09-01", 100010.0, "2026-11-06")] if revision_only else \
                  [("2026-10-01", 100194.0 if k == "PAYEMS" else 4.3, "2026-11-06")]
        s[k] = (["2026-09-05", "2026-10-02"] + (["2026-11-06"] if posted else []), rows + new)
    return build(NFP, s, DATES, date(2026, 11, 6))


ev, rep, rows = nfp()
e = ev["2026-11-06"]
check("payrolls posted today: released, new period", e["status"] == "released" and e["kind"] == "new_period")
check("  with October's values", e["first_release"] == {"nfp_change_k": 165.0, "unemployment_rate": 4.3})
check("  an earlier release unchanged", ev["2026-10-02"]["first_release"]["nfp_change_k"] == 29.0)
check("  a later release still scheduled", ev["2026-12-04"]["status"] == "scheduled")
check("  posted time recorded", e["time_check"].get("fred_posted_et") == "09:24")

ev, rep, rows = nfp(payems_today=False, unrate_today=False)
check("not posted: scheduled, not dropped", ev["2026-11-06"]["status"] == "scheduled"
      and "2026-11-06" not in rep["dropped_no_headline_update"])

ev, rep, rows = nfp(unrate_today=False)
check("partly posted (UNRATE still September): scheduled and reported", ev["2026-11-06"]["status"] == "scheduled"
      and rep.get("today_incomplete") == ["2026-11-06"])
check("  one row for the day, and the released count leaves it out",
      sum(1 for x in rows if x["date"] == "2026-11-06") == 1 and rep["released"] == 2)

ev, rep, rows = nfp(revision_only=True)
check("only a revision posted today: scheduled, not a dropped revision-only row",
      ev["2026-11-06"]["status"] == "scheduled" and ev["2026-11-06"].get("kind") is None
      and rep.get("today_incomplete") == ["2026-11-06"])

# ---------------------------------------------------------------- GDP: three series, one headline
GDP = ("gdp", "GDP", 53, "08:30", "BEA", 1, ("A191RL1Q225SBEA", "GDPC1", "GDP"),
       [("real_gdp_qoq_saar", "A191RL1Q225SBEA", "lin", "Q")])


def gdp(a191_today, others_today):
    t = "2026-10-29"
    a191 = (["2026-07-30"] + ([t] if a191_today else []),
            [("2026-04-01", 3.8, "2026-07-30")] + ([("2026-07-01", 2.1, t)] if a191_today else []))
    other = (["2026-07-30"] + ([t] if others_today else []), [("2026-04-01", 23000.0, "2026-07-30")])
    return build(GDP, {"A191RL1Q225SBEA": a191, "GDPC1": other, "GDP": other},
                 ["2026-07-30", t, "2026-11-25"], date(2026, 10, 29))


ev, rep, rows = gdp(a191_today=False, others_today=True)
check("GDP: GDPC1 posted today, growth rate not yet: scheduled (no Q2 value shown as Q3)",
      ev["2026-10-29"]["status"] == "scheduled" and ev["2026-10-29"]["first_release"] is None)
ev, rep, rows = gdp(a191_today=True, others_today=True)
e = ev["2026-10-29"]
check("GDP: growth rate posted today: released as Q3's advance estimate",
      e["status"] == "released" and e["kind"] == "advance" and e["reference_period"] == "2026-07-01"
      and e["first_release"]["real_gdp_qoq_saar"] == 2.1)
check("  Q2's row unchanged", ev["2026-07-30"]["first_release"]["real_gdp_qoq_saar"] == 3.8)

# ---------------------------------------------------------------- ISM and FOMC minutes on their own day
mf.TODAY = date(2026, 11, 2)
mf.NOW = datetime(2026, 11, 2, 9, 0, tzinfo=ET)
ism = {e["date"]: e for e in mf.ism_events() if e["key"] == "ism_mfg"}
check("ISM (Mon 2 Nov) in a 09:00 build: scheduled", ism["2026-11-02"]["status"] == "scheduled")
mf.NOW = datetime(2026, 11, 2, 16, 30, tzinfo=ET)
ism = {e["date"]: e for e in mf.ism_events() if e["key"] == "ism_mfg"}
check("ISM in that day's evening build: released", ism["2026-11-02"]["status"] == "released")
check("  October's ISM still released, December's scheduled", ism["2026-10-01"]["status"] == "released"
      and ism["2026-12-01"]["status"] == "scheduled")
check("minutes dated tomorrow: not out; an earlier day: out",
      not mf._out(date(2026, 11, 3), 14) and mf._out(date(2026, 10, 30), 14))

# January: the 2nd and the 4th business day (ISM's own releases of 2024-2026; Kalshi's KXISMPMI-26DEC closes 5 Jan 2027)
rule = {}
for e in mf.ism_events():
    rule.setdefault(e["date"][:7], []).append((e["key"], e["date"]))
for m, a, b in (("2024-01", "03", "05"), ("2025-01", "03", "07"), ("2026-01", "05", "07"), ("2027-01", "05", "07")):
    check(f"ISM in {m}: {a} and {b}", rule[m] == [("ism_mfg", f"{m}-{a}"), ("ism_services", f"{m}-{b}")])
check("  other months as before: the 1st and the 3rd business day", rule["2026-07"] == [("ism_mfg", "2026-07-01"),
      ("ism_services", "2026-07-06")] and rule["2026-12"] == [("ism_mfg", "2026-12-01"), ("ism_services", "2026-12-03")])
check("  and to the end of the calendar's window", max(rule) == mf.END[:7] == "2027-12")

# ---------------------------------------------------------------- dates FRED does not list yet (22 Dec 2026: none for 2027)
D26 = {"PAYEMS": (["2026-11-06", "2026-12-04"], [("2026-10-01", 100194.0, "2026-11-06"), ("2026-11-01", 100300.0, "2026-12-04")]),
       "UNRATE": (["2026-11-06", "2026-12-04"], [("2026-10-01", 4.3, "2026-11-06"), ("2026-11-01", 4.3, "2026-12-04")])}
POSTED = {k: (v + ["2027-01-08"], r + [("2026-12-01", 100420.0 if k == "PAYEMS" else 4.2, "2027-01-08")]) for k, (v, r) in D26.items()}
FL = ["2026-11-06", "2026-12-04"]


def after(listed, today, series=D26):
    ev, rep, rows = build(NFP, series, listed, today)
    return {d: e for d, e in ev.items() if d > "2026-12-31"}, rep


ev, rep = after(FL, date(2026, 12, 22))
check("FRED lists none: the agency's dates, scheduled, their source said", sorted(ev) == ["2027-01-08", "2027-02-05", "2027-03-05"]
      and all(e["status"] == "scheduled" and e["source"]["dates"].startswith("bls.gov schedule") for e in ev.values())
      and rep["fred_dates"] == 2 and rep["dates_not_from_fred"] == sorted(ev) and "disputed" not in rep)
ev, rep = after(FL + ["2027-01-08"], date(2026, 12, 22))
check("FRED lists January's: one row for it, FRED's own", sorted(ev) == ["2027-01-08", "2027-02-05", "2027-03-05"]
      and ev["2027-01-08"]["source"]["dates"].startswith("FRED") and rep["dates_not_from_fred"] == ["2027-02-05", "2027-03-05"] and "disputed" not in rep)
JOBS = "Employment Situation: the agency says 8 Jan, FRED lists only %s: check which is right"
ev, rep = after(FL + ["2027-01-12"], date(2026, 12, 22))
check("FRED moves it: FRED's date alone, and the difference is named", sorted(ev) == ["2027-01-12", "2027-02-05", "2027-03-05"] and rep["disputed"] == JOBS % "12 Jan")
ev, rep = after(FL + ["2027-01-25"], date(2026, 12, 22))
check("FRED lists only a day weeks later: the agency's date stays beside it, and the difference is named",
      sorted(ev) == ["2027-01-08", "2027-01-25", "2027-02-05", "2027-03-05"] and rep["disputed"] == JOBS % "25 Jan")
# the review of 22 Dec: one far day in FRED's list took every agency date before it away, and no line of the log said so
CPI_SAYS = "CPI: the agency says 13 Jan, %s: check which is right"
for what, key, name, fred, want, said in (
        ("only CPI's revision day of 5 Feb", "cpi", "CPI", ["02-05"], ["01-13", "03-10"], CPI_SAYS % "11 Feb, FRED lists only 5 Feb"),
        ("only a day without a jobs report, 20 Jan", "nfp", "Employment Situation", ["01-20"], ["01-08", "02-05", "03-05"], JOBS % "20 Jan"),
        ("February before January", "cpi", "CPI", ["02-11", "03-10"], ["01-13"], CPI_SAYS % "FRED lists only 11 Feb, 10 Mar"),
        ("the year from February on", "cpi", "CPI", ["02-11", "03-10", "04-13", "05-12"], ["01-13"], CPI_SAYS % "FRED lists 11 Feb, 10 Mar, 13 Apr"),
        ("January's moved by days, the rest as the agency has it", "cpi", "CPI", ["01-15", "02-11", "03-10"], [], CPI_SAYS % "FRED lists 15 Jan"),
        ("a day more than the agency's", "cpi", "CPI", ["01-13", "02-05", "02-11", "03-10"], [], "CPI: FRED lists 5 Feb, the agency does not: check which is right"),
        ("the agency's days and the next quarter's", "cpi", "CPI", ["01-13", "02-11", "03-10", "04-13"], [], None),
        ("January's alone", "cpi", "CPI", ["01-13"], ["02-11", "03-10"], None),
        ("nothing for 2027", "gdp", "GDP", [], ["01-28", "02-25", "03-31"], None),
        ("housing starts' second day of the month", "housing_starts", "Housing Starts", ["01-20", "01-26", "02-18", "02-24", "03-17"], [], None),
        ("housing starts' second day alone", "housing_starts", "Housing Starts", ["01-26"], ["02-18", "03-17"],
         "Housing Starts: the agency says 20 Jan, FRED lists only 26 Jan: check which is right"),
        ("a report without agency dates", "adp", "ADP National Employment", ["01-06"], [], None)):
    fred = ["2026-12-01"] + ["2026-12-23"] * (key == "gdp") + [f"2027-{d}" for d in fred]
    mf.TODAY = date(2026, 12, 22)
    got = sorted(mf.unlisted(key, fred)), mf.disputed(key, name, fred)
    check(f"FRED lists {what}: the agency's dates kept, and what the log says", got == ([f"2027-{d}" for d in want], said))
mf.TODAY = date(2027, 1, 8)
check("on the agency's day, FRED listing only February: named until the report is out",
      [mf.disputed("nfp", "Employment Situation", ["2027-02-05"], lambda d: c) for c in (None, True)] == [JOBS % "5 Feb", None])
mf.TODAY = date(2027, 1, 14)
check("  a day passed without its report is not named any more; FRED's other day still is", mf.disputed("cpi", "CPI", ["2027-01-29"], lambda d: None) ==
      "CPI: FRED lists 29 Jan, the agency does not: check which is right")
mf.TODAY = date(2027, 2, 8)
came = {date(2027, 2, 5): False}.get
check("a day that only revised old values does not take the report's date away", sorted(mf.unlisted("cpi", ["2027-01-13", "2027-02-05"], came)) ==
      ["2027-02-11", "2027-03-10"])
check("  the report itself come early does", sorted(mf.unlisted("cpi", ["2027-01-13", "2027-02-05"], {date(2027, 2, 5): True}.get)) == ["2027-03-10"])
mf.TODAY = date(2027, 2, 5)
check("  on that day: nothing posted yet, FRED's date stands alone; a revision posted, the agency's comes back",
      [sorted(mf.unlisted("cpi", ["2027-02-05"], came)) for came in ((lambda d: None), (lambda d: False))] == [["2027-03-10"], ["2027-02-11", "2027-03-10"]])
ev, rep = after(FL, date(2027, 1, 8))
check("the day itself, nothing posted: scheduled", ev["2027-01-08"]["status"] == "scheduled")
ev, rep = after(FL, date(2027, 1, 8), POSTED)
check("  posted, FRED's list of dates behind: released with its values", ev["2027-01-08"]["status"] == "released"
      and ev["2027-01-08"]["first_release"] == {"nfp_change_k": 120.0, "unemployment_rate": 4.2})
ev, rep = after(FL, date(2027, 1, 11))
check("  passed without a release: gone, never 'released'", sorted(ev) == ["2027-02-05", "2027-03-05"])
ev, rep = after(FL, date(2027, 1, 11), POSTED)
check("  passed with one: released, from FRED's vintages", ev["2027-01-08"]["status"] == "released"
      and rep["added_from_vintages"] == ["2027-01-08"])
mf.TODAY = date(2026, 12, 22)
check("claims: Thursdays, past what FRED lists", sorted(mf.unlisted("claims", ["2026-12-24", "2026-12-31"])) ==
      ["2027-01-07", "2027-01-14", "2027-01-21"])
for t, want in ((date(2026, 11, 20), ["2026-11-25", "2026-12-03"]), (date(2025, 12, 22), ["2025-12-24", "2025-12-31", "2026-01-08"]),
                (date(2025, 6, 16), ["2025-06-18", "2025-06-26"]), (date(2024, 7, 1), ["2024-07-03", "2024-07-11"])):
    mf.TODAY = t
    check(f"  around a Thursday holiday ({want[0]}): the Wednesday", sorted(mf.unlisted("claims", []))[:len(want)] == want)
check("a report without agency dates (ADP): none made up", mf.unlisted("adp", ["2026-12-02"]) == {})
mf.TODAY = date(2026, 12, 22)
fred_only = [{"key": k, "date": d} for k, d in (("gdp", "2026-12-23"), ("pce", "2026-12-23"), ("claims", "2026-12-24"), ("fomc", "2027-01-27"))]
check("the evening log names the reports without a coming date", live.macro_undated(fred_only, mf.TODAY) ==
      ["nfp", "cpi", "ppi", "retail", "jolts", "ism_mfg", "ism_services"])
full = fred_only + [{"key": k, "date": d} for k in mf.AGENCY_DATES for d in mf.unlisted(k, ["2026-12-04"])] + mf.ism_events()
check("  and none once the agencies' dates are in", live.macro_undated(full, mf.TODAY) == [])
check("  nor on any day to 1 March (each report within 45 days)", all(live.macro_undated(full, mf.TODAY + timedelta(days=k)) == []
                                                                       for k in range(14, 70)))


# ---------------------------------------------------------------- a report's days settled by hand
class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls.at


def evening(lines, listed, day, series=D26, look=date(2027, 1, 7)):
    """The whole build on `day`'s evening with these lines in OVERRIDES (until 22 Dec one could only change a row that stood):
    the report's rows of 2027, what the log says of its days, what a look reads."""
    kept, out, said = (dict(mf.OVERRIDES), sys.argv, live.log), Path(tempfile.mkdtemp()), []
    mf.OVERRIDES.update(lines)
    mf.RELEASES, mf.OUT, mf.LOCK = [NFP], out, out / "build.lock"
    mf.datetime, Clock.at = Clock, datetime(day.year, day.month, day.day, 16, 40, tzinfo=ET)
    mf.fomc_events, mf.empirical_time_check, mf.fred.get = (lambda: []), (lambda ev: {}), fake_fred(series, listed)
    sys.argv, live.log = ["", "--no-kalshi"], said.append
    mf._vint_cache.clear()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mf.main()
        live.macro_check(Clock.at, out / "calendar.json")
    finally:
        mf.OVERRIDES.clear()
        mf.OVERRIDES.update(kept[0])
        mf.datetime, sys.argv, live.log = datetime, *kept[1:]
    rows = json.loads((out / "calendar.json").read_text(encoding="utf-8"))["events"]
    rows = [e for e in rows if e["key"] == "nfp" and e["date"] > "2026-12-31"]
    text = macro_feats.macro_today(datetime(look.year, look.month, look.day, 10, 0, tzinfo=ET), value_delay_min=60,
                                   events=macro_feats.load_calendar(out / "calendar.json", refresh=True))
    return ([f"{e['date'][5:]} {e['time_et']} {e['kind'] if e['status'] == 'released' else e['status']}" for e in rows],
            said[0].partition("Employment Situation: ")[2], text.partition(", as of 10:00: ")[2], rows)


SRC, AGENCY_ROWS = "bls.gov, read by hand", ["01-08 08:30 scheduled", "02-05 08:30 scheduled", "03-05 08:30 scheduled"]
MOVED = ["01-29 10:00 scheduled", "02-05 08:30 scheduled", "03-05 08:30 scheduled"]
T = date(2026, 12, 22)
rows, said_, text, _ = evening({}, FL + ["2027-01-29"], T)
check("FRED lists the jobs report on 29 Jan alone: both days stand, and the log asks for a person",
      rows == ["01-08 08:30 scheduled", "01-29 08:30 scheduled", "03-05 08:30 scheduled"]
      and said_ == "the agency says 8 Jan, 5 Feb, FRED lists only 29 Jan: check which is right" and "01-08 08:30 jobs report" in text)
rows, said_, text, _ = evening({"2027-01-29_nfp": None}, FL + ["2027-01-29"], T)
check("  one line, None: that day is out, the agency's days stand, nothing is asked any more", (rows, said_) == (AGENCY_ROWS, "")
      and "01-08 08:30 jobs report" in text)
text = evening({"2027-01-29_nfp": None}, FL + ["2027-01-29"], T, look=date(2027, 1, 29))[2]
check("  and a look on the day itself reads the next one", text == "no scheduled US macro releases; next: Fri 02-05 08:30 jobs report.")
rows, said_, text, _ = evening({"2027-01-29_nfp": ("2027-01-08", "08:30", SRC)}, FL + ["2027-01-29"], T)
check("  one line that gives the right day for the wrong one: the same", (rows, said_) == (AGENCY_ROWS, ""))
rows, said_, text, full = evening({"2027-01-08_nfp": ("2027-01-29", "10:00", SRC)}, FL + ["2027-01-29"], T, look=date(2027, 1, 28))
check("  the other way round, the report moved by weeks: on the new day at its hour, 8 Jan gone, 5 Feb back", (rows, said_) == (MOVED, "")
      and full[0]["time_check"]["verified"] and full[0]["time_check"]["primary_source"] == SRC
      and text == "no scheduled US macro releases; next: Fri 01-29 10:00 jobs report.")
rows, said_, text, _ = evening({"2027-01-08_nfp": ("2027-01-29", "10:00", SRC)}, FL + ["2027-01-08"], T)
check("  also while FRED has the old day", (rows, said_) == (MOVED, ""))
rows, said_, text, full = evening({"2027-01-13_nfp": ("2027-01-13", "08:30", SRC)}, FL, T)
check("a day put in that neither lists: a row with its source, and nothing said of FRED",
      (rows, said_) == ([AGENCY_ROWS[0], "01-13 08:30 scheduled", *AGENCY_ROWS[1:]], "")
      and full[1]["source"]["dates"] == SRC and "01-13 08:30 jobs report" in text)
for what, day, more in (("later", "2027-01-12", {}), ("later, another of FRED's days answered before", "2027-01-12", {"2027-02-19_nfp": None}), ("early", "2027-01-06", {})):
    check(f"a line that only confirms the day FRED lists ({what}): the agency's old day does not come back",
          evening({f"{day}_nfp": (day, "08:30", SRC), **more}, FL + [day, "2027-02-19"][:1 + len(more)], T)[0] == [f"{day[5:]} 08:30 scheduled", *AGENCY_ROWS[1:]])
check("  a line on another report changes nothing here",
      evening({"2027-01-08_cpi": None, "2027-01-13_cpi": ("2027-01-13", "08:30", SRC)}, FL, T)[:2] == (AGENCY_ROWS, ""))
OUT29 = {k: (v + ["2027-01-29"], r + [("2026-12-01", 100420.0 if k == "PAYEMS" else 4.2, "2027-01-29")]) for k, (v, r) in D26.items()}
REV29 = {k: (v + ["2027-01-29"], r + [("2026-11-01", 100310.0 if k == "PAYEMS" else 4.4, "2027-01-29")]) for k, (v, r) in D26.items()}
check("the moved report is out: released on its day, and the next one, a week later, still stands",
      evening({"2027-01-08_nfp": ("2027-01-29", "10:00", SRC)}, FL + ["2027-01-29"], date(2027, 2, 1), OUT29)[:2] == (["01-29 10:00 new_period", *MOVED[1:]], ""))
check("the wrong day has passed and only revised: its row stays on its own day, not on the right one",
      evening({"2027-01-29_nfp": ("2027-02-05", "08:30", SRC)}, FL + ["2027-01-29"], date(2027, 2, 1), REV29)[:2] == (["01-29 08:30 revision_only", *MOVED[1:]], ""))
mf.TODAY = T
hand = {"2027-02-05_cpi": None, "2027-01-07_claims": ("2027-01-06", "08:30", SRC), "2027-01-14_claims": None, "2027-01-06_adp": ("2027-01-06", "08:15", SRC)}
mf.OVERRIDES.update(hand)
check("the whole year with CPI's revision day: that one line settles it",
      mf.disputed("cpi", "CPI", ["2027-01-13", "2027-02-05", "2027-02-11", "2027-03-10"]) is None)
check("claims made by the rule are taken out and moved too",
      sorted(mf.unlisted("claims", ["2026-12-24", "2026-12-31"])) == ["2027-01-06", "2027-01-21"])
check("  and a day is put in for a report without agency dates",
      mf.unlisted("adp", ["2026-12-02"]) == {"2027-01-06": SRC} and mf.disputed("adp", "ADP", ["2027-01-07"]) is None)
for i in hand:
    del mf.OVERRIDES[i]

# ---------------------------------------------------------------- the 07:30 line on the calendar file
said, real_log = [], live.log
live.log = said.append
cal = Path(tempfile.mkdtemp()) / "calendar.json"
now = datetime(2027, 1, 8, 7, 31, tzinfo=live.ET)
rows = [{"key": k, "date": "2027-01-20", "status": "scheduled"} for k in ("nfp", "cpi", "pce", "gdp", "ppi", "retail", "jolts", "ism_mfg", "ism_services")]
for built, ev_ in (("2027-01-07T16:42:11", rows), ("2026-12-22T16:42:11", rows[1:])):
    cal.write_text(json.dumps({"meta": {"built_et": built}, "events": ev_}), encoding="utf-8")
    live.macro_check(now, cal)
live.macro_check(now, cal.parent / "none.json")
FRED_REP = {"nfp": {"fred_dates": 2}, "cpi": {"disputed": CPI_SAYS % "FRED lists only 5 Feb"}, "ppi": {"disputed": "PPI: FRED lists 3 Feb, the agency does not: check which is right"}}
WORDS = "; ".join(["", FRED_REP["cpi"]["disputed"], FRED_REP["ppi"]["disputed"]])
cal.write_text(json.dumps({"meta": {"built_et": "2027-01-07T16:42:11", "fred_report": FRED_REP}, "events": rows}), encoding="utf-8")
live.macro_check(now, cal)
real_run, real_root, live.ROOT = live.subprocess.run, live.ROOT, cal.parent       # the evening job, the build itself left out
(live.ROOT / "data" / "macro").mkdir(parents=True)
(live.ROOT / "data" / "macro" / "calendar.json").write_text(cal.read_text(encoding="utf-8"), encoding="utf-8")
live.subprocess.run = lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="", stderr="")
live.macro_rebuild()
live.subprocess.run, live.ROOT = real_run, real_root
live.log = real_log
check("the morning line: when the calendar was built", said[0] == "macro calendar in use: built 2027-01-07 16:42 ET")
check("  an old file and a report without a date are said", "OLD: 17 days" in said[1] and "NO COMING DATE for nfp" in said[1])
check("  a missing file too, and nothing is raised", "not read" in said[2])
check("  the reports on whose day FRED and the agency differ", said[3] == "macro calendar in use: built 2027-01-07 16:42 ET" + WORDS)
check("the evening line names them too", said[4].startswith("macro calendar rebuilt in ") and said[4].endswith(".json" + WORDS))

# ---------------------------------------------------------------- the calendar write and the build lock
tmp = Path(tempfile.mkdtemp())
calls = []
real_replace, real_sleep = mf.os.replace, mf.time.sleep


def flaky_replace(a, b):
    calls.append(1)
    if len(calls) <= 2:
        raise PermissionError("in use")
    real_replace(a, b)


mf.os.replace, mf.time.sleep = flaky_replace, (lambda s: None)
mf.write_calendar({"meta": {}, "events": [1]}, out=tmp)
check("write: retried while a reader held the file, then swapped in whole",
      len(calls) == 3 and json.loads((tmp / "calendar.json").read_text())["events"] == [1]
      and not list(tmp.glob("*.tmp")))
mf.os.replace = lambda a, b: (_ for _ in ()).throw(PermissionError("in use"))
try:
    mf.write_calendar({"meta": {}, "events": [2]}, out=tmp)
except PermissionError:
    pass
check("write: a swap that never succeeds leaves the old file and no temp file",
      json.loads((tmp / "calendar.json").read_text())["events"] == [1] and not list(tmp.glob("*.tmp")))
mf.os.replace = real_replace
(tmp / "calendar.json.99999.tmp").write_text("x")
mf.sweep_temps(tmp)
check("sweep: a killed build's temp file is removed", not list(tmp.glob("*.tmp")))

import os  # noqa: E402
kal = tmp / "feats_calendar.json"


def feats_cal(n):
    kal.write_text(json.dumps({"meta": {}, "events": [
        {"key": "claims", "date": f"2026-11-{5 + 7 * i:02d}", "time_et": "08:30", "status": "released",
         "datetime_et": f"2026-11-{5 + 7 * i:02d}T08:30:00-05:00", "first_release": {"initial_claims": 189000.0},
         "expectation": None} for i in range(n)]}), encoding="utf-8")


macro_feats.CAL = kal
feats_cal(1)
os.utime(kal, (1_700_000_000, 1_700_000_000))
n1 = len(macro_feats.load_calendar(path=kal))
feats_cal(2)
os.utime(kal, (1_700_000_100, 1_700_000_100))
n2 = len(macro_feats.load_calendar(path=kal))
check("load_calendar: a swapped-in calendar is read, not the cached one", (n1, n2) == (1, 2))

mf.OUT, mf.LOCK = tmp, tmp / "build.lock"
held = mf.build_lock()
check("lock: busy while a build holds it", live.macro_busy(tmp / "build.lock"))
try:
    mf.build_lock(wait_s=0)
    check("lock: a second build can't take it", False)
except RuntimeError:
    check("lock: a second build can't take it", True)
held.close()
check("lock: free once the build ends", not live.macro_busy(tmp / "build.lock"))
check("lock: free when there's no lock file", not live.macro_busy(tmp / "none.lock"))
mf.time.sleep = real_sleep


# ---------------------------------------------------------------- the loop's intraday rebuild
class FakeProc:
    def __init__(self):
        self.done, self.returncode, self.killed = False, None, False

    def poll(self):
        return self.returncode if self.done else None

    def kill(self):
        self.killed = True


cal = tmp / "calendar.json"
live.LIVE = tmp
live.macro_missing.__defaults__ = (cal,)
live.macro_busy = lambda *a: False
logs, procs = [], []
live.log = logs.append


def popen(*a, **k):
    procs.append(FakeProc())
    return procs[-1]


def finish(p, code=0):
    p.done, p.returncode = True, code


def write_cal(valued):
    cal.write_text(json.dumps({"meta": {}, "events": [
        {"key": "cpi", "date": "2026-11-10", "datetime_et": "2026-11-10T08:30:00-05:00", "status":
         "released" if valued else "scheduled", "first_release": {"cpi_mom_pct": 0.3} if valued else None},
        {"key": "ism_mfg", "date": "2026-11-10", "datetime_et": "2026-11-10T10:00:00-05:00", "status": "scheduled",
         "first_release": None}]}), encoding="utf-8")


def at(hm, day=10):
    h, m = map(int, hm.split(":"))
    return datetime(2026, 11, day, h, m, tzinfo=ET)


write_cal(False)
st = {}
check("missing before +40 min: none", live.macro_missing(at("09:09")) == [])
check("missing at +40 min: cpi only (ISM has no FRED value)", live.macro_missing(at("09:10")) == ["cpi"])
live.macro_intraday(st, at("09:05"), popen)
check("no try before +40 min", len(procs) == 0)
live.macro_intraday(st, at("09:12"), popen)
check("try 1 at 09:12", len(procs) == 1 and st["n"] == 1)
live.macro_intraday(st, at("09:15"), popen)
check("no second while one runs", len(procs) == 1)
finish(procs[0])
live.macro_intraday(st, at("09:22"), popen)
check("ended, value still missing, within 30 min: no new try", len(procs) == 1 and "still no value for cpi" in logs[-1])
live.macro_busy = lambda *a: True
live.macro_intraday(st, at("09:42"), popen)
check("another build holds the lock: no try, none counted", len(procs) == 1 and st["n"] == 1)
live.macro_busy = lambda *a: False
live.macro_intraday(st, at("09:43"), popen)
check("try 2 once it's free", len(procs) == 2)
write_cal(True)
finish(procs[1])
live.macro_intraday(st, at("09:55"), popen)
check("ended with the value in: logged", "values are in" in logs[-1])
live.macro_intraday(st, at("10:30"), popen)
check("value in: no more tries", len(procs) == 2)

write_cal(False)
st, procs[:] = {}, []
for i in range(12):
    live.macro_intraday(st, at(f"{9 + i // 2:02d}:{12 + 30 * (i % 2):02d}"), popen)
    if procs:
        finish(procs[-1])
check("at most 6 tries a day", len(procs) == 6)
st, procs[:] = {}, []
live.macro_intraday(st, at("15:00"), popen)
check("none started from 15:00", len(procs) == 0)

st, procs[:] = {}, []
live.macro_intraday(st, at("09:12"), popen)
st["t0"] -= 31 * 60
live.macro_intraday(st, at("09:44"), popen)
n_logs = len(logs)
live.macro_intraday(st, at("09:45"), popen)
check("hung: killed after 30 minutes, logged once", procs[0].killed and "killed" in logs[n_logs - 1]
      and len(logs) == n_logs)
finish(procs[0], 1)
live.macro_intraday(st, at("09:46"), popen)
check("  then reaped and logged, and a new try started (34 minutes on)", st["proc"] is procs[1] and len(procs) == 2
      and any("ended (exit 1" in x for x in logs[-2:]))

st, procs[:] = {}, []
live.macro_intraday(st, at("14:55"), popen)
st["t0"] -= 31 * 60
live.macro_intraday(st, at("09:00", day=11), popen)
check("hung past midnight: still killed", procs[0].killed and st["day"] == date(2026, 11, 10))
finish(procs[0], 1)
live.macro_intraday(st, at("09:01", day=11), popen)
check("  then the new day starts clean", st["day"] == date(2026, 11, 11) and st["n"] == 0 and st["proc"] is None)

st = {}
live.macro_intraday(st, at("09:12"), lambda *a, **k: (_ for _ in ()).throw(OSError("no python")))
check("a failed start is logged, not raised", "intraday macro rebuild error" in logs[-1] and st.get("proc") is None)
live.log = lambda m: (_ for _ in ()).throw(ValueError("log down"))
st, procs[:] = {}, []
live.macro_intraday(st, at("09:12"), popen)
check("a failing log doesn't raise or orphan the build", len(procs) == 1 and st["proc"] is procs[0])

print("ALL OK" if ok else "FAILURES")
