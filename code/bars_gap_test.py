"""bars.refresh: the daily cache's merge (12 Dec 2026: a name back after more than a month was merged with the sessions between
left out). Offline: a fake gateway, a temporary folder.

    python bars_gap_test.py
"""
import json
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import bars  # noqa: E402

bars.DATA = Path(tempfile.mkdtemp())
ok = []


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {str(detail)[:300]}" if detail != "" and not good else ""))


DAYS, d = [], datetime(2024, 1, 2)
while d < datetime(2026, 12, 1):
    if d.weekday() < 5:
        DAYS.append(d.strftime("%Y%m%d"))
    d += timedelta(days=1)


class GW:
    def __init__(self, scale=1.0, empty=False):
        self.asked, self.scale, self.empty = [], scale, empty

    def bars(self, s, duration="", bar_size="", what="", rth=True):
        self.asked.append(duration)
        assert (bar_size, what, rth) == ("1 day", "ADJUSTED_LAST", True), (bar_size, what, rth)
        ds = [] if self.empty else DAYS[-21:] if duration == "1 M" else DAYS
        return [{"date": x, "open": 1.0, "high": 1.0, "low": 1.0, "close": 100.0 * self.scale, "volume": 1} for x in ds]


def stored(days):
    (bars.DATA / "X.json").write_text(json.dumps({"symbol": "X", "what": "ADJUSTED_LAST", "bars": [
        {"date": x, "open": 1.0, "high": 1.0, "low": 1.0, "close": 100.0, "volume": 1} for x in days]}))


dates = lambda: [b["date"] for b in bars.load("X")["bars"]]
stored(DAYS[:-45])
g = GW()
bars.refresh(g, "X")
check("no overlap (45 sessions away, a month asked): the whole history is read, no session missing", dates() == DAYS and g.asked == ["1 M", "3 Y"], g.asked)
stored(DAYS[:-45])
bars.refresh(GW(scale=0.99), "X")
check("and a re-base across the gap is not mixed in", {b["close"] for b in bars.load("X")["bars"]} == {99.0})
stored(DAYS[:-21])
g = GW()
bars.refresh(g, "X")
check("away for exactly the month asked: no overlap either, read whole", dates() == DAYS and g.asked == ["1 M", "3 Y"], g.asked)
stored(DAYS[:-5])
g = GW()
bars.refresh(g, "X")
check("an overlap on the same scale merges, one request", dates() == DAYS and g.asked == ["1 M"], g.asked)
g = GW(scale=0.99)
bars.refresh(g, "X")
check("an overlap on another scale is read whole, as before", {b["close"] for b in bars.load("X")["bars"]} == {99.0} and g.asked == ["1 M", "3 Y"])
stored(DAYS[:-45])
g = GW(empty=True)
bars.refresh(g, "X")
check("an empty answer changes nothing", dates() == DAYS[:-45] and g.asked == ["1 M"], g.asked)
(bars.DATA / "X.json").write_text('{"symbol": "X", "bars": [{"date"', encoding="utf-8")
g = GW()
bars.refresh(g, "X")
check("a file cut off in a write is read whole, not raised on", dates() == DAYS and g.asked == ["3 Y"], g.asked)
print(f"{sum(ok)} of {len(ok)} passed")
sys.exit(0 if all(ok) else 1)
