"""Test (c): recorded forecast calls (no last day) replayed through one tree's forecast5.run; run once per tree.

    python -B replay_c.py <tree folder> <out json> <scratch folder>

(ml_research/ml54_harness; launched by ml54_end_test.py; <out json> lies inside <scratch folder>, the test's
tempfile.mkdtemp() folder, the only place harness.setup lets this process write.)

Calls: every forecast call in the look records of ML5 sleeves (ml_tool starting "ML5", a state with a book) from
30 Nov to 11 Dec 2026, in record order, at most MAX_CALLS, spread over the days. Each call: the clock (forecast3._now,
forecast._today_et) is the record's time; forecast4.run is stubbed to return forecast4's text rebuilt from the recorded
result (harness.f4_text_of: the call-count suffix, the book line and the record version taken off, this tree's
forecast4.TRACK_RECORD put back); args, sleeve value, book and look key (the record's file name) are the record's own;
the gateway is a stub with no attribute (hasattr(gw, "forecast_provider") is False, as live). Bars, caches, the SEC
archive and the calendar snapshots on disk are read as they are (harness.setup). Writes only <out json>.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import harness

TREE, OUT, SCRATCH = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
MAX_CALLS = 80
DAYS = ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09",
        "2026-12-10", "2026-12-11"]


class StubGW:
    def __getattr__(self, name):
        raise AttributeError(f"stub gateway: no {name}")


def calls():
    out = []
    per_day = MAX_CALLS // len(DAYS)
    for d in DAYS:
        n = 0
        for p in sorted((harness.LIVE / "runs" / "live" / d).glob("*.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not str(rec.get("ml_tool") or "").startswith("ML5") or not isinstance((rec.get("state") or {}).get("book"), dict):
                continue
            for t in rec.get("trace") or []:
                if isinstance(t, dict) and t.get("tool") == "forecast" and isinstance(t.get("result"), str):
                    out.append({"file": f"{d}/{p.name}", "time": rec["time"], "args": t.get("args") or {},
                                "result": t["result"], "book": rec["state"]["book"],
                                "value": rec["state"].get("value")})
                    n += 1
            if n >= per_day:
                break
    return out


def main():
    ns = harness.setup(TREE, SCRATCH)
    f4, f5 = ns.forecast4, ns.forecast5
    canned = [None]
    f4.run = lambda gw, args, sleeve_value=None, look=None: canned[0]
    res = []
    for c in calls():
        text = harness.f4_text_of(c["result"], f4.TRACK_RECORD)
        if text is None:
            continue
        canned[0] = text
        harness.set_now(datetime.fromisoformat(c["time"]).astimezone(harness.ET))
        n0 = len(harness.LOGS)
        o = f5.run(StubGW(), c["args"], sleeve_value=c["value"], look=c["file"], book=c["book"])
        rec = c["result"].rsplit("\n(research call ", 1)[0]
        res.append({"file": c["file"], "args": c["args"], "out": o.replace(f5.TRACK_RECORD, "<RECORD>"),
                    "recorded": rec, "logs": harness.LOGS[n0:], "has_last_day": "last_day" in c["book"]})
    OUT.write_text(json.dumps({"tree": str(ns.tree), "version": f5.VERSION, "calls": res}, indent=0), encoding="utf-8")
    print(f"{len(res)} calls replayed on {ns.tree} ({f5.VERSION})")


if __name__ == "__main__":
    main()
