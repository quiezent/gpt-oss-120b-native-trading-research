"""widen_fetch.py (the 40 outside names' price data, read by no live model) and live.widen_update, which starts its daily update
after the 16:15 record. Offline: a fake gateway, a temporary folder; nothing under data/ or runs/ is written.

    python widen_fetch_test.py
"""
import json
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import tws  # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("widen_fetch_test: no broker")


tws.Gateway = _no_broker
import live  # noqa: E402
import paper  # noqa: E402
import widen_fetch as wf  # noqa: E402

ok = []


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {str(detail)[:600]}" if detail != "" and not good else ""))


TMP = Path(tempfile.mkdtemp())
wf.SPACING = 0
DAYS = []
d = datetime(2023, 3, 1)
while d <= datetime(2026, 12, 11):
    if d.weekday() < 5:
        DAYS.append(d.strftime("%Y%m%d"))
    d += timedelta(days=1)


class GW:
    """IBKR's history: a name listed from `listed`; 30-minute bars a year at a time; a span before the listing is error 162."""
    listed, calls, fail, scale, last, pace = {"NEW": "20260604"}, [], set(), {}, "20261211", 0

    def __init__(self, client, timeout=None):
        assert client == "trader-widen", client

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def bars(self, s, duration="", bar_size="", what="", rth=None, end=""):
        self.calls.append((s, duration, bar_size, what, end))
        if (s, what) in self.fail:
            raise RuntimeError("504 not connected" if s == "DOWN" else "162: permission")
        assert rth is True
        if bar_size == "30 mins" and end and GW.pace:
            GW.pace -= 1
            raise RuntimeError("162: Historical Market Data Service error message:Historical data request pacing violation")
        hi = end[:8] if end else "99999999"
        n = {"1 Y": 252, "4 Y": 1008, "5 D": 5, "1 M": 21}[duration]
        ds = [x for x in DAYS if x < hi and x <= self.last][-n:]
        ds = [x for x in ds if x >= self.listed.get(s, "0")]
        if not ds:
            raise RuntimeError("162: Historical Market Data Service error message:HMDS query returned no data")
        k = self.scale.get(s, 1.0)
        if bar_size == "30 mins":
            return [{"date": f"{x} {t} US/Eastern", "open": k, "high": k, "low": k, "close": 10.0 * k, "volume": 1.0}
                    for x in ds for t in ("09:30:00", "10:00:00")]
        return [{"date": x, "open": k, "high": k, "low": k, "close": 10.0 * k, "volume": 1.0} for x in ds]


LOG = []
tws.Gateway = GW
wf.time.sleep = lambda s: None
NAMES = ["OLD", "NEW"]
bad = wf.fill(TMP, None, LOG.append, NAMES)
R = {(k, s): wf.read(TMP / k / f"{s}.json") for k in ("bars", "bars30", "iv", "bidask") for s in NAMES}
days = lambda doc: sorted({wf.day(b) for b in doc["bars"]})
check("every set of both names, none failed", not bad and all(R.values()), bad)
check("30-minute bars back to START, in order, no day twice or missing", days(R["bars30", "OLD"]) == [x for x in DAYS if wf.START <= x <= "20261211"]
      and len(R["bars30", "OLD"]["bars"]) == 2 * len(days(R["bars30", "OLD"])) and R["bars30", "OLD"]["full"], days(R["bars30", "OLD"])[:3])
check("a recent listing: from its first day, then the 'no data' answer ends it", days(R["bars30", "NEW"])[0] == "20260604" and R["bars30", "NEW"]["full"])
check("daily sets begin at START", days(R["bars", "OLD"])[0] >= wf.START and days(R["iv", "OLD"])[0] >= wf.START and R["iv", "OLD"]["what"] == "OPTION_IMPLIED_VOLATILITY"
      and R["bidask", "OLD"]["what"] == "BID_ASK")
n = len(GW.calls)
wf.fill(TMP, None, LOG.append, NAMES)
check("run again: nothing is asked for", len(GW.calls) == n)
T2 = Path(tempfile.mkdtemp())
wf.fill(T2, datetime.now(wf.ET) - timedelta(minutes=1), LOG.append, NAMES)
check("past --until: no request", len(GW.calls) == n and any("stopped at" in x for x in LOG))
GW.fail = {("OLD", "BID_ASK"), ("OLD", "TRADES")}
bad = wf.fill(T2, None, LOG.append, NAMES)
check("a failed set is named, the rest are fetched, nothing half is kept as whole",
      sorted(bad) == ["bars30 OLD", "bidask OLD"] and not (T2 / "bars30" / "OLD.json").exists() and (T2 / "bidask" / "NEW.json").exists(), bad)
GW.fail = set()
check("and the next run fetches just those", not wf.fill(T2, None, LOG.append, NAMES) and (T2 / "bidask" / "OLD.json").exists())

T3 = Path(tempfile.mkdtemp())
GW.pace = 1
bad = wf.fill(T3, None, LOG.append, ["OLD"])
short = wf.read(T3 / "bars30" / "OLD.json")
check("a pacing refusal (162 too) is a failure, not the start of the listing: the name is not marked whole",
      list(bad) == ["bars30 OLD"] and "pacing" in bad["bars30 OLD"] and short["full"] is False, (bad, short["full"]))
check("and the next run fetches the rest", not wf.fill(T3, None, LOG.append, ["OLD"]) and days(wf.read(T3 / "bars30" / "OLD.json")) == days(R["bars30", "OLD"]))

# the update: a new session added, stored sessions kept as they were traded, a dividend re-basing refetches the daily history
paper.SPLITS = TMP / "splits.jsonl"
DAYS.append("20261214")
GW.last = "20261214"
GW.calls.clear()
check("the update adds the new session to every set", not wf.update(TMP, LOG.append, NAMES, spacing=0)
      and all(days(wf.read(TMP / k / f"{s}.json"))[-1] == "20261214" for k in ("bars", "bars30", "iv", "bidask") for s in NAMES))
check("with one request a set", len(GW.calls) == 8, len(GW.calls))
GW.scale["OLD"] = 0.99
wf.update(TMP, LOG.append, ["OLD"], spacing=0)
check("a dividend re-bases the adjusted daily closes: the whole history is read again",
      {b["close"] for b in wf.read(TMP / "bars" / "OLD.json")["bars"]} == {9.9} and ("OLD", "4 Y", "1 day", "ADJUSTED_LAST", "") in GW.calls)
m = len(GW.calls)
late = wf.update(TMP, LOG.append, NAMES, spacing=0, until=datetime.now(wf.ET) - timedelta(minutes=1))
check("past its time the update asks for nothing, and says what it left", len(GW.calls) == m and len(late) == 8 and "not asked for" in late["bars OLD"], late)
check("a name not fetched yet is named", "bars ZZZ" in wf.update(TMP, LOG.append, ["ZZZ"], spacing=0))
check("the 40 names, none of them in the 523", len(wf.NAMES) == len(set(wf.NAMES)) == 40
      and not set(wf.NAMES) & {x.strip() for x in (ROOT / "lists" / "universe.txt").read_text().split()} if (ROOT / "lists" / "universe.txt").exists() else True)

# the loop's part
STARTED = []


class P:
    pid = 7


said = []
live.log = said.append
root = live.ROOT
live.ROOT = Path(tempfile.mkdtemp())
start = lambda cmd, **k: (STARTED.append((cmd, k)), P())[1]
live.widen_update(popen=start)
check("live.widen_update: without the folder it does nothing", not STARTED and not said)
(live.ROOT / "data" / "widen40" / "bars30").mkdir(parents=True)
live.widen_update(popen=start)
check("with it: widen_fetch.py --update, in the background, logged", len(STARTED) == 1 and STARTED[0][0][1:] == [str(live.ROOT / "widen_fetch.py"), "--update", "--until", "19:45"]
      and STARTED[0][1]["stdout"].name.endswith("update.out.log") and STARTED[0][1]["stderr"] == live.subprocess.STDOUT
      and "update started (pid 7)" in said[-1], (STARTED, said))


def boom(*a, **k):
    raise OSError("no process")


live.widen_update(popen=boom)
check("a failure to start is logged, never raised", "not started: OSError" in said[-1], said)
live.ROOT = root
src = (ROOT / "live.py").read_text(encoding="utf-8")
body = src[src.index("\ndef record():"):src.index("\ndef macro_rebuild():")]
check("record starts it once, after the sleeves' rows are written", body.count("widen_update()") == 1 and body.index("daily.jsonl") < body.index("widen_update()"))

tws.Gateway = _no_broker
print(f"{sum(ok)} of {len(ok)} passed")
sys.exit(0 if all(ok) else 1)
