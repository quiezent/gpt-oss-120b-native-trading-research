"""Data for widening the forecast tool's universe (the Trading Model Researcher's request of Sat 12 Dec 2026: the 40 outside
stocks the ML sleeves ask the tool about most, 83% of such asks). For the Researcher's refits only: no live model reads it.

    python widen_fetch.py [--until 04:52]      # what is missing, oldest first; run again to go on
    python widen_fetch.py --update [--until 19:45]     # the last sessions, after a session's 16:15 record (live.widen_update)
    python widen_fetch.py --av 24              # Alpha Vantage EARNINGS for up to 24 names (the key allows 25 calls a day)
    python widen_fetch.py --status

Everything is under data/widen40 (git ignores data/), never in the 523 names' folders. The live tool looks a name up there by
its file (ml_research/intraday.py in data/bars30 and data/iv, ml_research/cost.py in data/bidask), so a file added there would
change what a sleeve is told about the name before any refit; and data/edgar's tables are hashed in ML2's manifest.

    bars/<SYM>.json       daily ADJUSTED_LAST, from START (data/bars' kind)
    bars30/<SYM>.json     30-minute TRADES, regular hours, back to START or the listing. History as IBKR serves it on the day
                          of the first fetch (split-adjusted, with IBKR's later revisions); as traded from then on, when
                          --update runs after each session (fetch_extra.merge_bars30, as for the 523)
    iv/<SYM>.json         daily OPTION_IMPLIED_VOLATILITY, from START
    bidask/<SYM>.json     daily BID_ASK (open = average bid, close = average ask), from START
    av/<SYM>.json         Alpha Vantage EARNINGS as received
    EDGAR is not fetched here.

Read-only, on its own client (CLIENT); SPACING keeps IBKR's 60 historical requests in any 10 minutes.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
ET = ZoneInfo("America/New_York")
NAMES = ("NET ZS OKTA LSCC MSTR SNDK RBRK CBRS AI IONQ ALAB MRVL SAIL SPOT TSEM NBIS BE SKHY CRWV COIN ARM SNOW CRDO QNT TSM NTSK "
         "DDOG MDB ZM RBLX VRT ASML S U CLS MTSI DOCU SMMT CHPT ENTG").split()      # widen_request.txt, the first 40
START = "20231001"
DAILY = {"bars": "ADJUSTED_LAST", "iv": "OPTION_IMPLIED_VOLATILITY", "bidask": "BID_ASK"}
SPACING = 10.5
CLIENT = "trader-widen"        # 21, its own (the TWS Gateway Owner, 12 Dec): never in the way of client 10 or of reads on client 11


def read(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def write(p, doc):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    tmp.replace(p)


def day(b):
    return str(b["date"])[:8]


class Feed:
    """IBKR's history on client 11, one request each SPACING seconds, stopping at `until` (an ET datetime)."""
    def __init__(self, until=None, spacing=SPACING):
        self.gw, self.until, self.spacing, self.last, self.n = None, until, spacing, 0.0, 0

    def over(self):
        return self.until is not None and datetime.now(ET) >= self.until

    def bars(self, sym, **k):
        from tws import Gateway
        if self.over():
            raise TimeoutError("until")
        time.sleep(max(0.0, self.spacing - (time.time() - self.last)))
        if self.gw is None:
            self.gw = Gateway(CLIENT, timeout=120).__enter__()
        self.last = time.time()
        self.n += 1
        return self.gw.bars(sym, **k)

    def close(self):
        if self.gw is not None:
            self.gw.__exit__(None, None, None)


def merged(old, new):
    out = {str(b["date"]): b for b in old}
    out.update({str(b["date"]): b for b in new})
    return [out[k] for k in sorted(out)]


def fill_bars30(feed, out, sym, log):
    """A year at a time back from the oldest bar held, saved after each, until START, the listing or a year with nothing."""
    p = out / "bars30" / f"{sym}.json"
    doc = read(p) or {"symbol": sym, "what": "TRADES", "bars": [], "first_fetched": f"{datetime.now(ET):%Y-%m-%d %H:%M} ET", "full": False}
    while not doc["full"]:
        oldest = day(doc["bars"][0]) if doc["bars"] else None
        end = "" if oldest is None else f"{oldest} 00:00:00 US/Eastern"
        try:
            got = feed.bars(sym, duration="1 Y", bar_size="30 mins", what="TRADES", rth=True, end=end)
        except Exception as e:                    # noqa: BLE001
            if oldest is None or isinstance(e, TimeoutError) or "no data" not in str(e).lower():
                raise                             # its words, not its code: 162 is a pacing refusal too (the TWS Gateway Owner, 12 Dec),
            got = []                              # and taking that for "before the listing" would cut the history short unsaid
        new = [b for b in got if oldest is None or day(b) < oldest]
        doc["bars"] = merged(doc["bars"], new)
        doc["full"] = not new or day(doc["bars"][0]) <= START
        doc["bars"] = [b for b in doc["bars"] if day(b) >= START]
        write(p, doc)
        log(f"bars30 {sym}: {len(new)} bars, {day(doc['bars'][0]) if doc['bars'] else '-'}..{day(doc['bars'][-1]) if doc['bars'] else '-'}"
            f"{' full' if doc['full'] else ''}")


def fill(out, until, log, names=NAMES):
    """Each name's missing sets, the sets that matter most to the Researcher first. -> what is still missing."""
    feed = Feed(until)
    bad = {}
    try:
        for kind in ("bars", "bars30", "iv", "bidask"):
            for s in names:
                p = out / kind / f"{s}.json"
                have = read(p)
                if have and (kind != "bars30" or have["full"]):
                    continue
                try:
                    if kind == "bars30":
                        fill_bars30(feed, out, s, log)
                    else:
                        rows = [b for b in feed.bars(s, duration="4 Y", bar_size="1 day", what=DAILY[kind], rth=True) if day(b) >= START]
                        if not rows:
                            raise ValueError("no bars")
                        write(p, {"symbol": s, "what": DAILY[kind], "fetched": f"{datetime.now(ET):%Y-%m-%d %H:%M} ET", "bars": rows})
                        log(f"{kind} {s}: {len(rows)} bars, {day(rows[0])}..{day(rows[-1])}")
                except TimeoutError as e:
                    if str(e) == "until":
                        log(f"stopped at {until:%H:%M} ET after {feed.n} requests")
                        return bad
                    bad[f"{kind} {s}"] = f"TimeoutError: {e}"
                except Exception as e:            # noqa: BLE001 - one request never stops the rest
                    bad[f"{kind} {s}"] = f"{type(e).__name__}: {str(e)[:140]}"
                    log(f"{kind} {s}: FAILED {bad[f'{kind} {s}']}")
                    if "504" in str(e) or "connect" in str(e).lower():
                        feed.close()
                        feed.gw = None
                        time.sleep(60)
    finally:
        feed.close()
    log(f"done: {feed.n} requests, {len(bad)} failed")
    return bad


def update(out, log, names=NAMES, spacing=0.5, until=None):
    """The last sessions merged in, as fetch_extra.update does for the 523 (30-minute bars one session at a time). No request
    after `until`: the names left are said, and the next run's 5 days bring what this one missed."""
    import fetch_extra
    import paper
    feed, bad = Feed(until, spacing), {}
    exs = {}
    for r in paper.splits():
        exs.setdefault(r["symbol"], []).append(str(r["ex_date"]))
    try:
        for s in names:
            for kind in ("bars", "bars30", "iv", "bidask"):
                p = out / kind / f"{s}.json"
                doc = read(p)
                if feed.over():
                    bad[f"{kind} {s}"] = f"not asked for: past {until:%H:%M} ET"
                    continue
                if not doc:
                    bad[f"{kind} {s}"] = "not fetched yet"
                    continue
                try:
                    if kind == "bars30":
                        new = feed.bars(s, duration="5 D", bar_size="30 mins", what="TRADES", rth=True)
                        doc["bars"], _ = fetch_extra.merge_bars30(doc["bars"], new, exs.get(s, ()))
                    else:
                        new = feed.bars(s, duration="1 M", bar_size="1 day", what=DAILY[kind], rth=True)
                        have = {day(b): b["close"] for b in doc["bars"]}
                        if kind == "bars" and any(day(b) in have and abs(have[day(b)] / b["close"] - 1) > 0.0005 for b in new):
                            new = [b for b in feed.bars(s, duration="4 Y", bar_size="1 day", what=DAILY[kind], rth=True)
                                   if day(b) >= START]          # a dividend or a split re-based it
                        doc["bars"] = merged(doc["bars"], new)
                    write(p, doc)
                except Exception as e:            # noqa: BLE001
                    bad[f"{kind} {s}"] = f"{type(e).__name__}: {str(e)[:140]}"
    finally:
        feed.close()
    log(f"update: {feed.n} requests, {len(bad)} failed {dict(list(bad.items())[:3])}")
    return bad


def av(out, n, log, names=NAMES):
    """Alpha Vantage's per-quarter report dates, times and surprises for up to n names not held yet."""
    import fetch_av
    got = []
    for s in names:
        p = out / "av" / f"{s}.json"
        if p.exists() or len(got) >= n:
            continue
        try:
            text = fetch_av._call(function="EARNINGS", symbol=s)
            j = json.loads(text)
            if not j.get("quarterlyEarnings"):
                log(f"av {s}: no quarterly earnings")
                j["quarterlyEarnings"] = []
            write(p, j)
            got.append(s)
        except RuntimeError as e:                 # never the URL: the key is in it (fetch_av._call)
            log(f"av {s}: {e}")
            if "refused" in str(e):
                break
    log(f"av: {len(got)} fetched, {sum(not (out / 'av' / f'{s}.json').exists() for s in names)} to go")


def status(out, names=NAMES):
    for s in names:
        row = []
        for kind in ("bars", "bars30", "iv", "bidask"):
            d = read(out / kind / f"{s}.json")
            row.append(f"{kind} " + (f"{day(d['bars'][0])}..{day(d['bars'][-1])} {len({day(b) for b in d['bars']})}d" if d and d["bars"] else "-"))
        a = read(out / "av" / f"{s}.json")
        print(f"{s:5} " + "  ".join(row) + f"  av {len(a['quarterlyEarnings']) if a else '-'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "widen40"))
    ap.add_argument("--until", help="HH:MM ET: no request after it")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--av", type=int, default=0)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)

    def log(m):
        line = f"{datetime.now(ET):%Y-%m-%d %H:%M:%S} ET  {m}"
        print(line, flush=True)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "fetch.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    if a.status:
        status(out)
        return 0
    if a.av:
        av(out, a.av, log)
        return 0
    until = None
    if a.until:
        until = datetime.now(ET).replace(hour=int(a.until[:2]), minute=int(a.until[3:]), second=0, microsecond=0)
        until += timedelta(days=1) if until < datetime.now(ET) - timedelta(hours=12) else timedelta(0)
    if a.update:
        return 1 if update(out, log, until=until) else 0
    return 1 if fill(out, until, log) else 0


if __name__ == "__main__":
    sys.exit(main())
