"""December's end-date text (Clayton, 30 Nov and 11 Dec 2026; the Trading Model Researcher's words and placements, 10 and 12 Dec): the real
live._look on fakes renders each sleeve's system text, date line and steps line on Wed 16, Thu 17, Fri 18, Wed 23 and
Thu 24 Dec 2026, for a 30-minute gpt-oss sleeve with the weekend step (as base-30k-ml-wknd), a 15-minute gpt-oss sleeve,
the Fable sleeve (claude-fable-5-2, no software limit, as fable-ml) and a control sleeve with no last_day.

  - the end-date term (trader.END_TEXT, the Researcher's words byte for byte) is its own system-text paragraph straight
    after the exposure-limit paragraph at every look of 17-24 Dec, on every path, and nowhere on 16 Dec or without a
    last_day;
  - "Today is this sleeve's last day." right after the date line's day sentence at every look of 24 Dec (pre-open,
    mid-session and the last look), on no other day;
  - on 24 Dec the last look's line opens "This is this sleeve's last look." and keeps its second sentence without "your
    next look"; the weekend step is off; on Fri 18 Dec the weekend step and the usual last-look line are unchanged.
Offline: tws.Gateway raises, live.gateway is a fake, every look function is a spy; nothing under runs/ is written."""
import json
import sys
import tempfile
from datetime import datetime, time as dtime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import tws  # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("endtext_test: no broker")


tws.Gateway = _no_broker
import agent  # noqa: E402
import inkling  # noqa: E402
import live  # noqa: E402
import paper  # noqa: E402
import tools  # noqa: E402
import trader  # noqa: E402

OUT = []


def check(name, good, detail=""):
    OUT.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {str(detail)[:700]}" if detail and not good else ""), flush=True)


class FakeGW:
    def __getattr__(self, name):
        return lambda *a, **k: []


class _CM:
    def __enter__(self):
        return FakeGW()

    def __exit__(self, *a):
        return False


class FakeData:
    dates = ["20261215"]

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


def fake_state_text(world, data, d, header=None, live=None, book=False, cash_clause=False):
    st = {"value": 30000.0, "cash": 30000.0, "gross": 0.0, "net": 0.0, "beta_net": 0.0, "orders": [], "events": [],
          "positions": []}
    return f"{header}\nSTATE", st, {}


SEEN, STS, LOGS = {}, {}, []


WORDS_SENT = {}


def fake_finish(now, name, meta, text, st, call, trace, notes, rows, dry_run, **k):
    STS[name] = dict(st)
    WORDS_SENT[name] = k.get("words")


def spy_gptoss(sc, gw, system, text, date, sp, effort, **k):
    SEEN[k["look"][0]] = {"system": system, "text": text}
    return None, [], 0, 0


def spy_claude(model, system, state_text, sp, workdir, effort, **k):
    SEEN[Path(workdir).name.rsplit("-", 1)[0]] = {"system": system, "text": state_text}
    return None, []


def spy_inkling(gw, system, text, sp, **k):
    SEEN[k["look_key"][0]] = {"system": system, "text": text}
    return None, [], 0, 0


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
        pass


TMP = Path(tempfile.mkdtemp(prefix="endtext_"))
BASE = {"model": "base", "start_cash": 30000.0, "max_gross": None, "outside_hours": True, "last_look_line": True}
SLEEVES = {
    "w30": dict(BASE, ml=True, ml_tool="ML5", own_limit=3.0, weekend_step=True, last_day="2026-12-24"),
    "q15": dict(BASE, ml=False, own_limit=3.0, weekend_step=True, cadence=15, last_day="2026-12-24"),
    "fab": {"model": "claude-fable-5-2", "start_cash": 30000.0, "max_gross": None, "ml": True, "ml_tool": "ML5",
            "outside_hours": True, "last_look_line": True, "last_day": "2026-12-24"},
    "ctl": dict(BASE, ml=False, own_limit=3.0, weekend_step=True),
    "ink": dict(BASE, model="thinkingmachines/Inkling-2-Small", ml=True, ml_tool="ML5", own_limit=3.0, last_day="2026-12-24"),
    "g2x": {"model": "base", "start_cash": 30000.0, "ml": False, "outside_hours": True, "last_day": "2026-12-24"},  # 2x rule
    "blk": dict(BASE, ml=False, own_limit=3.0, system_block="tb", last_day="2026-12-24"),
    "nb": {"model": "base", "start_cash": 30000.0, "max_gross": None, "own_limit": 3.0, "ml": False,   # as base-30k: no
           "outside_hours": True, "last_day": "2026-12-24"},                                         # last-look switches
}


def dline(text):
    """The date line of a look's text (live_user puts the steps line first)."""
    return next((x for x in text.splitlines() if x.startswith("Date: ")), "")


def run(now, slot):
    class FakeDT(live.datetime):
        @classmethod
        def now(cls, tz=None):
            return now
    SEEN.clear(), STS.clear(), LOGS.clear()
    patches = [
        (paper, "sleeves", lambda: SLEEVES), (paper, "sync_fills", lambda gw: None),
        (paper, "book", lambda *a, **k: {"positions": {}, "cash": 30000.0}),
        (live, "gateway", lambda: _CM()), (live, "reconcile", lambda gw: {}), (live, "ml2_guard", lambda: None),
        (live, "open_whatif", lambda: (None, False)), (live, "LOOKING", TMP / "LOOKING"), (live, "LIVE", TMP / "live"),
        (live, "finish", fake_finish), (live, "log", lambda m: LOGS.append(m)), (live, "load_memo", lambda n: {}),
        (live, "sessions_left", lambda t: 5), (live.rates, "line", lambda now: ""), (live, "datetime", FakeDT),
        (live, "catch_up_sleeve", lambda gw, name, live=None, dry_run=False: []), (live, "time", TimeShim()),
        (live, "pf_take", lambda name, commit=False: []), (live, "book_for", lambda *a, **k: None),
        (live.tinker, "ServiceClient", FakeService), (tools, "available", lambda gw: [tools.SPECS[0]]),
        (agent, "gptoss_look", spy_gptoss), (agent, "claude_look", spy_claude), (inkling, "look", spy_inkling),
        (trader, "Data", FakeData), (trader, "PaperWorld", FakeWorld), (trader, "state_text", fake_state_text),
        (trader, "tokenizer", lambda: None),
    ]
    saved = [(m, a, getattr(m, a)) for m, a, _ in patches]
    for m, a, v in patches:
        setattr(m, a, v)
    try:
        if slot is not None:
            live._SLOT["slot"] = slot
        quarter = slot is not None and slot.minute in (15, 45)   # as the loop: a quarter look runs the 15-minute sleeves
        live._look(dry_run=True, only=live.quarter_sleeves(SLEEVES) if quarter else None)
    finally:
        live._SLOT.pop("slot", None)
        for m, a, v in saved:
            setattr(m, a, v)
    return {k: dict(v, st=STS.get(k), sha=live.words_of(WORDS_SENT.get(k))) for k, v in SEEN.items()}


# the term as the Researcher sent it on Sat 12 Dec, after Clayton's answer ("Add take profit ...")
WORDS = ("This sleeve runs until Thu 24 Dec 2026, and your objective in the sessions that remain is to take profit. Its window for that is "
         "the five sessions from Thu 17 Dec to Wed 23 Dec and the half session of Thu 24 Dec. Close its positions yourself by its last "
         "look that day, at 12:30 ET (the market closes at 13:00 ET that day): they are not closed for you, on that day or after, and "
         "your open orders are not cancelled because the sleeve has ended. Its final value is its cash plus any position it still holds, "
         "priced at that day's official close; fills in that day's after-hours trading count.")
_d24, _d23 = live.date(2026, 12, 24), live.date(2026, 12, 23)
_text = lambda d, cadence=30: trader.end_text(d, live.close_time(d), live.told_before(d), cadence)
END = _text(_d24)
check("the end-date term is the Researcher's byte for byte", END == WORDS, (END, WORDS))
full = _text(_d23)
check("a made-up full-day last_day: its own window, no half session, 15:30 and 16:00",
      full == WORDS.replace("from Thu 17 Dec to Wed 23 Dec and the half session of Thu 24 Dec", "from Wed 16 Dec to Tue 22 Dec and the session of Wed 23 Dec")
      .replace("until Thu 24 Dec", "until Wed 23 Dec").replace("12:30", "15:30").replace("13:00", "16:00"), full)
for _ld in (_d24, _d23, live.date(2027, 1, 29), live.date(2026, 12, 1)):      # 1 Dec: across Thanksgiving and its half day
    _told = [x for x in (_ld - live.timedelta(days=k) for k in range(30, 0, -1)) if live.trading_day(x) and live.end_told({"last_day": _ld.isoformat()}, x)]
    check(f"last_day {_ld}: the window's first day is the first day it is told, and the count word is the told sessions before last_day",
          _told == live.told_before(_ld) and f"the {trader.COUNT_WORDS[len(_told)]} sessions from {_told[0]:%a} {_told[0].day} {_told[0]:%b} to "
          f"{_told[-1]:%a} {_told[-1].day} {_told[-1]:%b} and" in _text(_ld), (_told, _text(_ld)[:260]))
_n, live.END_NOTICE_SESSIONS = live.END_NOTICE_SESSIONS, 4
check("a notice of four sessions would read 'the three sessions from Mon 21 Dec to Wed 23 Dec': the count is not typed in",
      "the three sessions from Mon 21 Dec to Wed 23 Dec and the half session of Thu 24 Dec." in _text(_d24), _text(_d24)[:260])
live.END_NOTICE_SESSIONS = _n

# the notice per sleeve (sleeves.json "end_notice", 22 Dec 2026): 6 where none is given; 1 is the last day alone
_ld = live.date(2027, 1, 29)
_of = lambda v: {"last_day": _ld.isoformat(), **({} if v is None else {"end_notice": v})}
for _v, _want in ((None, 6), (6, 6), (2, 2), (1, 1), (10, 10), (0, 6), (11, 6), (True, 6), ("2", 6), (2.0, 6)):
    _days = [x for x in (_ld - live.timedelta(days=k) for k in range(40, -1, -1)) if live.trading_day(x) and live.end_told(_of(_v), x)]
    check(f"end_notice {_v!r}: told on {_want} sessions, the last day counted, and the paragraph's window is those before it",
          len(_days) == _want and _days[-1] == _ld and _days[:-1] == live.told_before(_ld, live.end_notice_of(_of(_v))), _days)
    check(f"end_notice {_v!r}: a value that is not used is said at the look, no other", any("end_notice" in m for m in live.switch_bad(_of(_v))) == (_v is not None and live.end_notice_of(_of(_v)) is not _v))
_say = lambda n: trader.end_text(_ld, live.close_time(_ld), live.told_before(_ld, n))
check("the window by notice: five sessions and the day; the session before and the day; the day alone",
      "Its window for that is the five sessions from Fri 22 Jan to Thu 28 Jan and the session of Fri 29 Jan. " in _say(6)
      and "Its window for that is the session of Thu 28 Jan and the session of Fri 29 Jan. " in _say(2)
      and "Its window for that is the session of Fri 29 Jan. " in _say(1), [_say(n)[:190] for n in (6, 2, 1)])
END15 = _text(_d24, 15)
check("and the sleeve's own last look: 12:45 at a 15-minute cadence", END15 == WORDS.replace("12:30", "12:45"), END15)
LDL = trader.LAST_DAY_LINE
check("LAST_DAY_LINE and LAST_LOOK_FINAL are the Researcher's words",
      LDL == "Today is this sleeve's last day." and trader.LAST_LOOK_FINAL
      == "This is this sleeve's last look: no later look reports what becomes of the orders you submit now.", LDL)
trader.SYSTEM_BLOCKS["tb"] = "TEST BLOCK PARAGRAPH."        # a system block for the blk sleeve (SYSTEM_BLOCKS is empty live)

ET = live.ET
LIM = {"w30": None, "q15": None, "fab": trader.NO_GROSS_RULE}
import own_limit as _ol  # noqa: E402
LIM["w30"] = LIM["q15"] = LIM["ctl"] = LIM["nb"] = LIM["ink"] = LIM["blk"] = _ol.term(3.0)
LIM["g2x"] = trader.GROSS_RULE
LASTLOOK_24 = ("This is this sleeve's last look: no later look reports what becomes of the orders you submit now. After today's 13:00 "
               "ET close the regular session is closed until Mon 28 Dec 09:30 ET (92 hours 30 minutes).")
RENDERS = {}
CASES = [  # (label, day, hh, mm, slot)
    ("Wed 16 Dec 09:00", 16, 9, 0), ("Wed 16 Dec 10:00", 16, 10, 0), ("Wed 16 Dec 15:30", 16, 15, 30), ("Wed 16 Dec 15:45", 16, 15, 45),
    ("Thu 17 Dec 09:00", 17, 9, 0), ("Thu 17 Dec 15:30", 17, 15, 30),
    ("Fri 18 Dec 15:30", 18, 15, 30), ("Fri 18 Dec 15:45", 18, 15, 45),
    ("Wed 23 Dec 09:00", 23, 9, 0), ("Wed 23 Dec 15:30", 23, 15, 30),
    ("Thu 24 Dec 09:00", 24, 9, 0), ("Thu 24 Dec 10:00", 24, 10, 0), ("Thu 24 Dec 12:30", 24, 12, 30), ("Thu 24 Dec 12:45", 24, 12, 45),
]
for label, day, hh, mm in CASES:
    now = datetime(2026, 12, day, hh, mm, 6, tzinfo=ET)
    got = run(now, dtime(hh, mm))
    RENDERS[label] = got
    told = day >= 17
    for nm, r in got.items():
        sysx, text = r["system"], r["text"]
        first = dline(text)
        lim = LIM[nm]
        END = END15 if nm == "q15" else WORDS
        has_end = END in sysx
        if nm == "ctl" or not told:
            check(f"{label} {nm}: no end-date sentence", not has_end and "This sleeve runs until" not in sysx + text)
        else:
            check(f"{label} {nm}: the end-date sentence is its own paragraph straight after the exposure-limit paragraph",
                  sysx.count(END) == 1 and lim + "\n\n" + END + "\n\n" in sysx + "\n\n" and END not in text,
                  sysx[sysx.find(lim) - 40: sysx.find(lim) + len(lim) + 80] if lim in sysx else "limit paragraph not found")
        is_last_day = day == 24 and nm != "ctl"
        check(f"{label} {nm}: \"Today is this sleeve's last day.\" {'right after the day sentence' if is_last_day else 'absent'}",
              (first.startswith(f"Date: 2026-12-{day} (") and first.count(LDL) == 1
               and f" ET. {LDL} " in first) if is_last_day else "Today is this sleeve's last day" not in sysx + text, first)
        import hashlib
        check(f"{label} {nm}: the record's system_sha is the hash of the system text sent",     # fab too (the Researcher, 12 Dec)
              r["sha"][0] == hashlib.sha256(sysx.encode()).hexdigest()[:16], r["sha"])
        st_ = r.get("st") or {}
        check(f"{label} {nm}: the record's state has end_told exactly when the paragraph was sent, and no text has it",
              (st_.get("end_told") is True) == (told and nm != "ctl") and "end_told" not in sysx + text, st_.get("end_told"))
        if nm == "blk" and told:
            check(f"{label} blk: the end-date paragraph, then the system block",
                  lim + "\n\n" + END + "\n\nTEST BLOCK PARAGRAPH." in sysx, sysx[sysx.find(lim):sysx.find(lim) + 900])
    ran = sorted(got)
    want = sorted(["w30", "fab", "ctl", "nb", "q15", "ink", "g2x", "blk"]) if mm in (0, 30) else ["q15"]
    check(f"{label}: the sleeves that look at this slot looked ({', '.join(want)})", ran == want, ran)

# the last looks: 24 Dec (12:30 for the 30-minute and Fable sleeves, 12:45 for the 15-minute one)
for label, nm in (("Thu 24 Dec 12:30", "w30"), ("Thu 24 Dec 12:30", "fab"), ("Thu 24 Dec 12:45", "q15"), ("Thu 24 Dec 12:30", "nb"),
                  ("Thu 24 Dec 12:30", "ink"), ("Thu 24 Dec 12:30", "g2x"), ("Thu 24 Dec 12:30", "blk")):     # nb, g2x: the switch off
    r = RENDERS[label][nm]
    first = dline(r["text"])
    check(f"{label} {nm}: the last look's line reads exactly the Researcher's two sentences, no 'your next look'",
          LASTLOOK_24 in first and "your next look" not in first and "the last before" not in first, first)
    check(f"{label} {nm}: no weekend step", "your last look before" not in r["text"] and "decide the book you carry" not in r["text"],
          r["text"][-400:])
r = RENDERS["Thu 24 Dec 12:30"]["ctl"]
check("Thu 24 Dec 12:30 ctl (no last_day): the weekend step and the usual last-look line are kept",
      "decide the book you carry" in r["text"] and "This is your last look today and the last before the weekend and a market holiday."
      in dline(r["text"]) and "your next look" in dline(r["text"]), r["text"][:300])
for label, nm in (("Fri 18 Dec 15:30", "w30"), ("Fri 18 Dec 15:45", "q15")):
    r = RENDERS[label][nm]
    first = dline(r["text"])
    check(f"{label} {nm}: before the last weekend the weekend step and the usual line are unchanged",
          "decide the book you carry" in r["text"] and "This is your last look today and the last before the weekend." in first
          and "your next look is at 09:00 ET that day" in first and trader.LAST_LOOK_FINAL not in first, first)
for label, nm in (("Thu 24 Dec 10:00", "w30"), ("Thu 24 Dec 10:00", "fab"), ("Thu 24 Dec 09:00", "w30")):
    first = dline(RENDERS[label][nm]["text"])
    check(f"{label} {nm}: not a last look, so no last-look line", "last look" not in first, first)
r16, r17 = RENDERS["Wed 16 Dec 09:00"], RENDERS["Thu 17 Dec 09:00"]
for nm in ("w30", "q15", "fab"):
    a, b = r16.get(nm, {}).get("system"), r17.get(nm, {}).get("system")
    if a is None or b is None:
        continue
    check(f"{nm}: 17 Dec's system text is 16 Dec's with exactly the paragraph added",
          b.replace("\n\n" + (END15 if nm == "q15" else WORDS), "", 1) == a, (len(a), len(b)))

# the steps line at last_day's last look (the Researcher, 10 Dec): "(5) call submit." there only
def steps(r):
    return r["text"].splitlines()[0]


for label, nm in (("Thu 24 Dec 12:30", "w30"), ("Thu 24 Dec 12:30", "fab"), ("Thu 24 Dec 12:30", "nb"),
                  ("Thu 24 Dec 12:30", "ink"), ("Thu 24 Dec 12:30", "g2x"), ("Thu 24 Dec 12:30", "blk"),
                  ("Thu 24 Dec 12:45", "q15")):
    s = steps(RENDERS[label][nm])
    check(f"{label} {nm}: the steps line ends with \"(5) call submit.\" and nothing about a next look",
          s.endswith(trader.STEP5_FINAL) and "next look" not in s and trader.STEP5 not in s, s[-120:])
check("STEP5_FINAL is the Researcher's words", trader.STEP5_FINAL == "(5) call submit.")
for label, nm in (("Thu 24 Dec 10:00", "w30"), ("Thu 24 Dec 09:00", "fab"), ("Thu 24 Dec 10:00", "nb"),
                  ("Wed 23 Dec 15:30", "w30"), ("Wed 23 Dec 15:30", "nb"), ("Wed 16 Dec 15:45", "q15"),
                  ("Thu 24 Dec 12:30", "q15")):
    s = steps(RENDERS[label][nm])
    check(f"{label} {nm}: not last_day's last look, so step 5 keeps its words", s.endswith(trader.STEP5), s[-120:])
for label, nm in (("Fri 18 Dec 15:30", "w30"), ("Thu 24 Dec 12:30", "ctl")):
    s = steps(RENDERS[label][nm])
    check(f"{label} {nm}: a weekend step keeps \"(6) call submit, with notes for your next look.\"",
          s.endswith("(6) call submit, with notes for your next look."), s[-120:])
for label in ("Wed 16 Dec 15:30", "Fri 18 Dec 15:30", "Wed 23 Dec 15:30"):
    r = RENDERS[label]["nb"]
    check(f"{label} nb (as base-30k: no last-look switch): no last-look line on any day before last_day",
          "last look" not in dline(r["text"]), dline(r["text"]))

# a look run by hand on 24 Dec (no slot): the last-day line, no last-look line, step 5 as usual
hand = run(datetime(2026, 12, 24, 11, 7, 40, tzinfo=ET), None)
for nm in ("w30", "fab", "q15"):
    r = hand[nm]
    check(f"24 Dec by hand 11:07 {nm}: the last-day line, no last-look line, step 5 as usual",
          LDL in dline(r["text"]) and "last look" not in dline(r["text"]) and steps(r).endswith(trader.STEP5), dline(r["text"]))
# no look after last_day (Mon 28 Dec): only the control sleeve looks, the rest are logged
mon = run(datetime(2026, 12, 28, 10, 0, 6, tzinfo=ET), dtime(10, 0))
check("Mon 28 Dec 10:00: no look for a sleeve past its last_day; the control looks", sorted(mon) == ["ctl"], sorted(mon))
check("Mon 28 Dec 10:00: the skip is logged", any(m.startswith("no look for ") and "past its last_day" in m for m in LOGS), LOGS[:5])
check("Thu 24 Dec: every sleeve with that last_day still looks (the gate is after last_day)",
      sorted(RENDERS["Thu 24 Dec 10:00"]) == sorted(SLEEVES), sorted(RENDERS["Thu 24 Dec 10:00"]))
# switch_bad: a last_day that is not a trading day
check("switch_bad: a last_day on a holiday is named", any("not a trading day" in x for x in live.switch_bad({"model": "base", "last_day": "2026-12-25"})))
check("switch_bad: 24 Dec is not named", not any("last_day" in x for x in live.switch_bad({"model": "base", "last_day": "2026-12-24"})))
# live_steps: final wins over a weekend step, never raises
try:
    s_both = trader.live_steps(False, weekend="this is your last look before the weekend: x", final=True)
except Exception as e:  # noqa: BLE001
    s_both = f"raised {e!r}"
check("live_steps(weekend=..., final=True) gives the final step and no weekend step",
      s_both.rstrip().endswith(trader.STEP5_FINAL) and "last look before" not in s_both, s_both[-120:])

out = TMP / "renders.json"
out.write_text(json.dumps(RENDERS, indent=1), encoding="utf-8")
print(f"renders: {out}")
print(f"\n{sum(OUT)} of {len(OUT)} passed")
sys.exit(0 if all(OUT) else 1)
