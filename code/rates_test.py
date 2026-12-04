"""rates.line on fixed figures: a normal look, an FOMC afternoon before the next refresh, stale figures, a missing or
broken file. Offline.

    python rates_test.py
"""
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import rates

FIG = {"fetched_et": "2026-10-28T07:30:05-04:00", "source": "FRED DFEDTARL, DFEDTARU, DGS3MO", "target": [3.75, 4.0],
       "target_as_of": "2026-10-28", "last_change": {"date": "2026-09-17", "bps": 25}, "bill3m": 4.22,
       "bill3m_as_of": "2026-10-27"}


def _fomc(day, odds=None, asof="2026-10-23T20:00:00+00:00"):
    e = {"key": "fomc", "date": day, "time_et": "14:00",
         "datetime_et": f"{day}T14:00:00{'-05:00' if day[5:7] in ('01', '02', '12') else '-04:00'}"}
    if odds:
        e["expectation"] = {"rate_change_bps": {"probabilities_bps": odds, "as_of_utc": asof, "quality": "ok"}}
    return e


# A fixed calendar (30 Nov): through 81026bf1 this test read data/macro/calendar.json, which the nightly rebuild changes
# (its Kalshi rows had moved on, and the test failed on main for that alone)
CAL = {"events": [_fomc("2026-09-16"), _fomc("2026-10-28", {"0": 0.91, "25": 0.07}),
                  _fomc("2026-12-09", {"25": 0.70, "0": 0.23}), _fomc("2027-01-27"),
                  {"key": "cpi", "date": "2026-10-29", "time_et": "08:30", "datetime_et": "2026-10-29T08:30:00-04:00"}]}


class _Clock(datetime):
    """rates._day prints a date's year when it is not the wall clock's year (in live the look's own now is the wall
    clock). The pins below are written for a 2026 clock, so the test runs on one in any year (the review of 30 Nov:
    from 1 Jan 2027, 7 of the 10 checks failed on the clock alone)."""
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 1, 9, 0, tzinfo=tz)


rates.datetime = _Clock


def at(iso, fig=FIG, raw=None, cal=None):
    with tempfile.TemporaryDirectory() as d:
        rates.CALENDAR = Path(d) / "calendar.json"
        rates.CALENDAR.write_text(json.dumps(CAL if cal is None else cal), encoding="utf-8")
        rates.FILE = Path(d) / "rates.json"
        if raw is not None:
            rates.FILE.write_text(raw, encoding="utf-8")
        elif fig is not None:
            rates.FILE.write_text(json.dumps(fig), encoding="utf-8")
        return rates.line(datetime.fromisoformat(iso))


def check(name, got, want=(), absent=()):
    ok = all(w in got for w in want) and not any(a in got for a in absent)
    print(("ok   " if ok else "FAIL ") + name + ": " + got)
    return ok


# The next decision's words are the Trading Model Researcher's of Mon 30 Nov 2026 (rates.next_words): N calendar days from
# the look's date; "no scheduled FOMC decision today" only when the next date is known and is not today; after a decision
# made today, the next one only. The decided clause also shows the morning after a decision while the target shown is as
# of the decision's day (FRED dates a range from the day it took effect, the day after); it goes once a refresh carries a
# later day's target, whether the range changed or not.
STALE = dict(FIG, target_as_of="2026-10-10", bill3m_as_of="2026-10-09")
LATE = dict(FIG, fetched_et="2027-11-30T07:30:00-05:00", target_as_of="2027-11-30", bill3m_as_of="2027-11-29")
NEXT_AM = dict(FIG, fetched_et="2026-10-29T07:30:00-04:00")                          # target as of 28 Oct, the decision's day
RAISED = dict(FIG, fetched_et="2026-10-29T08:30:00-04:00", target=[4.0, 4.25], target_as_of="2026-10-29",
              last_change={"date": "2026-10-29", "bps": 25}, bill3m_as_of="2026-10-28")  # the refresh carries the new range
HELD = dict(FIG, fetched_et="2026-10-29T08:30:00-04:00", target_as_of="2026-10-29", bill3m_as_of="2026-10-28")  # a hold
ok = [check("morning of FOMC day (N = 0)", at("2026-10-28T09:00:00-04:00"),
            ["fed funds target 3.75-4.00% (raised 25 bp at the FOMC decision of Wed 16 Sep)",
             "3-month Treasury yield 4.22% (constant maturity, Tue 27 Oct)", "; FOMC decision today, Wed 28 Oct, at 14:00 ET "
             "(Kalshi: hold 91%, +25 bp 7%), then Wed 9 Dec (Kalshi: +25 bp 70%, hold 23%); Kalshi prices of Fri 23 Oct."],
            ["after these", "FOMC decision today;", "next FOMC decision", "the next is"]),
      check("morning of FOMC day, a refresh that already carries the day's target: no flag", at(
            "2026-10-28T09:00:00-04:00", dict(FIG, fetched_et="2026-10-28T08:30:00-04:00")),
            ["; FOMC decision today, Wed 28 Oct, at 14:00 ET"], ["after these"]),
      check("the day before (N = 1)", at("2026-10-27T09:00:00-04:00"),
            ["; no scheduled FOMC decision today; the next is tomorrow, Wed 28 Oct, at 14:00 ET (Kalshi: hold 91%, +25 bp 7%), "
             "then Wed 9 Dec (Kalshi: +25 bp 70%, hold 23%); Kalshi prices of Fri 23 Oct."],
            ["after these", "FOMC decision today,", "next FOMC decision", "; no FOMC decision"]),
      check("FOMC afternoon, figures from 07:30: the decided clause, then the next one only",
            at("2026-10-28T14:30:00-04:00"),
            ["; the FOMC decided on Wed 28 Oct at 14:00 ET, after these figures (see tape); the next is in 42 days, on Wed 9 "
             "Dec at 14:00 ET, then Wed 27 Jan 2027"],
            ["Kalshi", "FOMC decision today;", "decided today", "FOMC decision today,"]),   # odds priced before the decision
      check("the 14:00 look itself is after the decision", at("2026-10-28T14:00:05-04:00"),
            ["the FOMC decided on Wed 28 Oct at 14:00 ET, after these figures (see tape); the next is in 42 days, on Wed 9 Dec"],
            ["FOMC decision today;", "FOMC decision today,"]),
      check("FOMC afternoon, figures stale: the line's own decided words", at("2026-10-28T14:30:00-04:00", STALE),
            ["Rates: the FOMC decided today, Wed 28 Oct, at 14:00 ET; the next is in 42 days, on Wed 9 Dec at 14:00 ET, "
             "then Wed 27 Jan 2027."],
            ["fed funds", "Treasury", "after these", "FOMC decision today;", "Kalshi"]),
      check("next morning, the target as of the decision's day: flagged (the 30 Nov review's case)", at(
            "2026-10-29T09:00:00-04:00", NEXT_AM),
            ["Rates: fed funds target 3.75-4.00% (raised 25 bp at the FOMC decision of Wed 16 Sep); 3-month Treasury yield "
             "4.22% (constant maturity, Tue 27 Oct); the FOMC decided on Wed 28 Oct at 14:00 ET, after these figures (see "
             "tape); no scheduled FOMC decision today; the next is in 41 days, on Wed 9 Dec at 14:00 ET, then Wed 27 Jan 2027."],
            ["decided today", "Kalshi"]),
      check("next morning, a refresh carrying the new range: no flag, the new target and its decision",
            at("2026-10-29T09:00:00-04:00", RAISED),
            ["Rates: fed funds target 4.00-4.25% (raised 25 bp at the FOMC decision of Wed 28 Oct); 3-month Treasury yield "
             "4.22% (constant maturity, Wed 28 Oct); no scheduled FOMC decision today; the next is in 41 days, on Wed 9 Dec"],
            ["after these", "decided today", "Wed 16 Sep"]),
      check("next morning after a hold, a refresh as of that day: no flag, the old change stands",
            at("2026-10-29T09:00:00-04:00", HELD),
            ["Rates: fed funds target 3.75-4.00% (raised 25 bp at the FOMC decision of Wed 16 Sep); 3-month Treasury yield "
             "4.22% (constant maturity, Wed 28 Oct); no scheduled FOMC decision today; the next is in 41 days"],
            ["after these", "decided today"]),
      check("next morning after a hold, the target as of the decision's day: flagged (true either way)",
            at("2026-10-29T09:00:00-04:00", dict(HELD, target_as_of="2026-10-28", bill3m_as_of="2026-10-27")),
            ["; the FOMC decided on Wed 28 Oct at 14:00 ET, after these figures (see tape); no scheduled FOMC decision today; "
             "the next is in 41 days"], ["decided today"]),
      check("two days later, FRED still a day behind: the decision is after the target shown, flagged",
            at("2026-10-30T09:00:00-04:00", dict(NEXT_AM, fetched_et="2026-10-30T07:30:00-04:00")),
            ["; the FOMC decided on Wed 28 Oct at 14:00 ET, after these figures (see tape); no scheduled FOMC decision today; "
             "the next is in 40 days"], []),
      check("FRED's target a day late beside a yield dated the decision's day: the clause names the target only (the "
            "second review's case; the Researcher's variant)",
            at("2026-10-30T09:00:00-04:00", dict(NEXT_AM, fetched_et="2026-10-30T07:39:00-04:00", bill3m_as_of="2026-10-28")),
            ["3-month Treasury yield 4.22% (constant maturity, Wed 28 Oct); the FOMC decided on Wed 28 Oct at 14:00 ET, after "
             "the fed funds target shown here (see tape); no scheduled FOMC decision today; the next is in 40 days"],
            ["after these"]),
      check("the same with the yield a day after the decision: the target-only clause",
            at("2026-11-02T09:00:00-05:00", dict(NEXT_AM, fetched_et="2026-11-02T07:39:00-05:00", bill3m_as_of="2026-10-29")),
            ["; the FOMC decided on Wed 28 Oct at 14:00 ET, after the fed funds target shown here (see tape); no scheduled "
             "FOMC decision today; the next is in 37 days"], ["after these"]),
      check("after a hold, the target as of the decision's day beside the decision-day yield: the target-only clause",
            at("2026-10-30T09:00:00-04:00", dict(HELD, fetched_et="2026-10-30T07:39:00-04:00", target_as_of="2026-10-28",
                                                 bill3m_as_of="2026-10-28")),
            ["Rates: fed funds target 3.75-4.00% (raised 25 bp at the FOMC decision of Wed 16 Sep); 3-month Treasury yield "
             "4.22% (constant maturity, Wed 28 Oct); the FOMC decided on Wed 28 Oct at 14:00 ET, after the fed funds target "
             "shown here (see tape)"], ["after these"]),
      check("the target past the decision beside a later yield: no clause",
            at("2026-10-30T09:00:00-04:00", dict(RAISED, fetched_et="2026-10-30T07:39:00-04:00", bill3m_as_of="2026-10-28")),
            ["fed funds target 4.00-4.25% (raised 25 bp at the FOMC decision of Wed 28 Oct)"], ["after these", "after the"]),
      check("the target as of the decision's day with the yield stale: the target alone, flagged",
            at("2026-10-29T09:00:00-04:00", dict(NEXT_AM, bill3m_as_of="2026-10-19")),
            ["Rates: fed funds target 3.75-4.00% (raised 25 bp at the FOMC decision of Wed 16 Sep); the FOMC decided on Wed "
             "28 Oct at 14:00 ET, after these figures (see tape); no scheduled FOMC decision today"], ["Treasury"]),
      check("no fetched_et and both figures stale: the decision clause alone, as before (no KeyError)",
            at("2026-11-08T09:00:00-05:00", {k: v for k, v in FIG.items() if k != "fetched_et"}),
            ["Rates: no scheduled FOMC decision today; the next is in 31 days"], ["after these"]),
      check("a week on, the target past the decision: no flag", at(
            "2026-11-04T09:00:00-05:00", dict(RAISED, fetched_et="2026-11-04T07:30:00-05:00", target_as_of="2026-11-03",
                                              bill3m_as_of="2026-11-03")),
            ["fed funds target 4.00-4.25% (raised 25 bp at the FOMC decision of Wed 28 Oct)",
             "; no scheduled FOMC decision today; the next is in 35 days"], ["after these"]),
      check("figures 10 days old (N = 31)", at("2026-11-08T09:00:00-05:00"),
            ["Rates: no scheduled FOMC decision today; the next is in 31 days, on Wed 9 Dec at 14:00 ET"],
            ["fed funds", "Treasury", "after these", "Kalshi"]),     # the calendar's Kalshi prices are stale too
      check("the calendar has run out: as before, nothing added", at("2027-12-01T09:00:00-05:00", LATE),
            ["Rates: fed funds target 3.75-4.00%", "3-month Treasury yield 4.22%"],
            ["FOMC decision today", "the next is", "after these"]),
      check("no file", at("2026-10-28T09:00:00-04:00", fig=None) or "(empty)", ["(empty)"]),
      check("broken file", at("2026-10-28T09:00:00-04:00", raw="{not json") or "(empty)", ["(empty)"])]

# The review of 183d2dd5 (wf_04fee801-4c4): a change dated on the decision's own day (FRED did so for 16 Dec 2015 and 14 Dec
# 2016): the target shown already holds the decision, its annotation says so, and no clause is added, with either yield
SAMEDAY = dict(FIG, fetched_et="2026-10-30T07:39:00-04:00", target=[4.0, 4.25], target_as_of="2026-10-28",
               last_change={"date": "2026-10-28", "bps": 25})
_bad_cal = {"events": [dict(_fomc("2026-09-16"), date="2026-09-16 "), _fomc("2026-10-28"), _fomc("2026-12-09")]}
ok += [check("a change FRED dates on the decision's day, beside the decision-day yield: no clause",
             at("2026-10-30T09:00:00-04:00", dict(SAMEDAY, bill3m_as_of="2026-10-28")),
             ["fed funds target 4.00-4.25% (raised 25 bp at the FOMC decision of Wed 28 Oct); 3-month Treasury yield 4.22% "
              "(constant maturity, Wed 28 Oct); no scheduled FOMC decision today"], ["after these", "after the"]),
       check("the same beside an earlier yield: no clause", at("2026-10-29T09:00:00-04:00",
             dict(SAMEDAY, fetched_et="2026-10-29T07:39:00-04:00", bill3m_as_of="2026-10-27")),
             ["fed funds target 4.00-4.25% (raised 25 bp at the FOMC decision of Wed 28 Oct)"], ["after these", "after the"]),
       check("the latest past row's date malformed, on the next decision's morning: no exception, as in 261bf6f7 (the "
             "review of cd82966f's minor)",
             at("2026-10-28T09:00:00-04:00", dict(FIG, last_change=None), cal=_bad_cal) or "(empty)",
             ["Rates: fed funds target 3.75-4.00%; 3-month Treasury yield 4.22% (constant maturity, Tue 27 Oct); FOMC "
              "decision today, Wed 28 Oct, at 14:00 ET"], ["after these", "after the"])]


def _fetch(series):                 # rates.fetch on stubbed FRED series, written to a temp file
    with tempfile.TemporaryDirectory() as d:
        rates.FILE, saved = Path(d) / "rates.json", rates._obs
        rates._obs = lambda s, start: series[s]
        try:
            return rates.fetch()
        finally:
            rates._obs = saved


_bill = [("2026-12-08", 4.30)]
_paired = _fetch({"DFEDTARL": [("2026-12-08", 3.75), ("2026-12-09", 3.75)],
                  "DFEDTARU": [("2026-12-08", 4.00), ("2026-12-09", 4.00), ("2026-12-10", 4.25)], "DGS3MO": _bill})
_both = _fetch({"DFEDTARL": [("2026-12-08", 3.75), ("2026-12-09", 3.75), ("2026-12-10", 4.00)],
                "DFEDTARU": [("2026-12-08", 4.00), ("2026-12-09", 4.00), ("2026-12-10", 4.25)], "DGS3MO": _bill})
ok += [check("fetch: the upper bound posted before the lower (a second apart): both as of their last common date",
             json.dumps([_paired["target"], _paired["target_as_of"], _paired["last_change"]]),
             ['[[3.75, 4.0], "2026-12-09", null]']),
       check("fetch: both posted: the new range as of its day, with its change",
             json.dumps([_both["target"], _both["target_as_of"], _both["last_change"]]),
             ['[[4.0, 4.25], "2026-12-10", {"date": "2026-12-10", "bps": 25}]'])]
print("ALL OK" if all(ok) else "FAILED")
sys.exit(0 if all(ok) else 1)      # 30 Nov: the suite runner goes by exit code; this test exited 0 on a FAIL
