"""Pre-market prices from 20:00 ET the evening before (premarket.window_start; the Trading Model Researcher's rule and
words, Mon 7 Dec 2026). Through 6 Dec a last trade counted only from 04:00 ET today. Since 6 Dec IBKR's extended
session starts at 21:00 ET the evening before, and Monday 7 Dec's 09:00 look printed "no pre-market trade" for HUM
(02:11), VIG (01:09) and LDOS (Sun 21:00), each with a trade in that window. The Researcher's table, then Monday's
21 real 09:00 blocks rebuilt from their look records (read only, from C:\\Claude\\Trader\\runs\\live\\2026-12-07)
against the blocks the models were shown. Offline; nothing under runs/ is written.

    python premarket_eve_test.py
"""
import json
import re
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import tws  # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("premarket_eve_test: no broker")


tws.Gateway = _no_broker
import premarket as pm  # noqa: E402

ET = ZoneInfo("America/New_York")
ok = []


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {detail}" if detail and not good else ""))


def utc(d, hms):
    """An IBKR last_time (UTC, '%Y-%m-%dT%H:%M:%SZ') for the ET wall time hms ('HH:MM' or 'HH:MM:SS') on day d."""
    t = datetime.strptime(hms, "%H:%M:%S" if hms.count(":") == 2 else "%H:%M").time()
    return datetime.combine(d, t, tzinfo=ET).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


SUN, MON, TUE, FRI = date(2026, 12, 6), date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 4)
row = lambda last, d, hms, close: {"symbol": "X", "last": last, "last_time": utc(d, hms), "close": close}

# ------------------------------------------------------------------------------------------------ the rule
check("window_start(Mon 7 Dec) is Sun 6 Dec 20:00:00 ET", pm.window_start(MON) == datetime(2026, 12, 6, 20, 0, tzinfo=ET))
check("window_start(Tue 8 Dec) is Mon 7 Dec 20:00:00 ET", pm.window_start(TUE) == datetime(2026, 12, 7, 20, 0, tzinfo=ET))
cases = [  # (label, row, today, want status, want printed time)
    ("today 08:45 (unchanged)", row(100.0, MON, "08:45", 99.0), MON, "trade", "08:45"),
    ("today 02:11 (was none)", row(434.48, MON, "02:11:59", 429.61), MON, "trade", "02:11"),
    ("today 00:00:00", row(10.0, MON, "00:00:00", 10.0), MON, "trade", "00:00"),
    ("today 03:59 (was none)", row(10.0, MON, "03:59", 10.0), MON, "trade", "03:59"),
    ("the day before at 21:00:18", row(142.0, SUN, "21:00:18", 140.67), MON, "trade", "Sun 6 Dec 21:00"),
    ("the day before at 20:00:00, the first counted moment", row(1.0, SUN, "20:00:00", 1.0), MON, "trade", "Sun 6 Dec 20:00"),
    ("the day before at 19:59:59", row(1.0, SUN, "19:59:59", 1.0), MON, "none", None),
    ("a Friday 16:00 last at a Monday look", row(1.0, FRI, "16:00", 1.0), MON, "none", None),
    ("a Friday 19:30 after-hours last at a Monday look", row(1.0, FRI, "19:30", 1.0), MON, "none", None),
    ("a Tuesday look with a Monday 21:30 trade", row(5.0, MON, "21:30", 5.0), TUE, "trade", "Mon 7 Dec 21:30"),
    ("a Tuesday look with a Monday 16:00 close print", row(5.0, MON, "16:00", 5.0), TUE, "none", None),
    ("a trade stamped 09:30:00 today (unknown, as now)", row(1.0, MON, "09:30:00", 1.0), MON, "unknown", None),
    ("a trade stamped 09:31 today (unknown, as now)", row(1.0, MON, "09:31", 1.0), MON, "unknown", None),
    ("a trade stamped tomorrow (unknown, as now)", row(1.0, TUE, "08:00", 1.0), MON, "unknown", None),
]
for label, r, today, want, shown in cases:
    st = pm.status(r, today)
    tt = pm.trade_today(r, today)
    good = st[0] == want and ((tt is not None) == (want == "trade"))
    if want == "trade":
        good = good and pm.when(st[2], today) == shown and tt[1] == st[2]
    check(f"status/trade_today: {label} -> {want}" + (f" '{shown}'" if shown else ""), good, (st, tt))
check("no_last unchanged: a read with no last and both a bid and an ask",
      pm.status({"symbol": "X", "bid": 1.0, "ask": 2.0}, MON) == ("no_last",))
check("unknown unchanged: an error, a timed-out row with no price, a row with no trade time",
      pm.status({"error": "x"}, MON) == ("unknown",) and pm.status({"timed_out": True}, MON) == ("unknown",)
      and pm.status({"last": 1.0}, MON) == ("unknown",) and pm.status({}, MON) == ("unknown",))
check("DST: Mon 15 Mar 2027 (clocks went forward Sun 14 Mar) counts from Sun 14 Mar 20:00 EDT (00:00 UTC), not 20:00 EST",
      pm.status({"last": 1.0, "last_time": "2027-03-15T00:00:00Z"}, date(2027, 3, 15))[0] == "trade"
      and pm.status({"last": 1.0, "last_time": "2027-03-14T23:59:59Z"}, date(2027, 3, 15)) == ("none",)
      and pm.window_start(date(2027, 3, 15)).utcoffset().total_seconds() == -4 * 3600
      and pm.when(pm.status({"last": 1.0, "last_time": "2027-03-15T00:00:00Z"}, date(2027, 3, 15))[2],
                  date(2027, 3, 15)) == "Sun 14 Mar 20:00")
check("upper end: 09:29:59 today is a trade, 09:30:00 is not",
      pm.status(row(1.0, MON, "09:29:59", 1.0), MON)[0] == "trade" and pm.trade_today(row(1.0, MON, "09:29:59", 1.0), MON)
      and pm.status(row(1.0, MON, "09:30:00", 1.0), MON) == ("unknown",))
check("month and year boundaries: a look on the 1st counts from the last day of the month before, with its own month",
      pm.window_start(date(2027, 2, 1)) == datetime(2027, 1, 31, 20, 0, tzinfo=ET)
      and pm.window_start(date(2027, 1, 1)) == datetime(2026, 12, 31, 20, 0, tzinfo=ET)
      and pm.when(pm.status(row(1.0, date(2027, 1, 31), "21:00", 1.0), date(2027, 2, 1))[2], date(2027, 2, 1)) == "Sun 31 Jan 21:00"
      and pm.when(pm.status(row(1.0, date(2026, 12, 31), "21:15", 1.0), date(2027, 1, 1))[2], date(2027, 1, 1)) == "Thu 31 Dec 21:15"
      and pm.status(row(1.0, date(2027, 1, 31), "19:59:59", 1.0), date(2027, 2, 1)) == ("none",))
check("DST: Mon 2 Nov 2026 (clocks went back Sun 1 Nov) counts from Sun 1 Nov 20:00 EST",
      pm.status(row(1.0, date(2026, 11, 1), "20:00", 1.0), date(2026, 11, 2))[0] == "trade"
      and pm.status(row(1.0, date(2026, 11, 1), "19:59:59", 1.0), date(2026, 11, 2)) == ("none",))

# ------------------------------------------------------------------------------------------------ the printed forms
R = {"HUM": {"symbol": "HUM", "last": 434.48, "last_time": utc(MON, "02:11:59"), "close": 429.61},
     "LDOS": {"symbol": "LDOS", "last": 142.0, "last_time": utc(SUN, "21:00:18"), "close": 140.67},
     "OLD": {"symbol": "OLD", "last": 7.0, "last_time": utc(FRI, "16:00"), "close": 7.0},
     "AAPL": {"symbol": "AAPL", "last": 347.08, "last_time": utc(MON, "08:45"), "close": 346.0}}
txt, rec = pm.block([{"symbol": "HUM", "quantity": 2, "ref": 429.61}, {"symbol": "LDOS", "quantity": 10, "ref": 140.67},
                     {"symbol": "OLD", "quantity": 1, "ref": 7.0}], 0.0, 2*429.61 + 1406.7 + 7.0, R, MON)
check("block: today's 02:11 trade prints as now, 'HUM 434.48 at 02:11, +1.1%'", "HUM 434.48 at 02:11, +1.1%;" in txt, txt)
check("block: the day before's trade prints its day, 'LDOS 142.00 at Sun 6 Dec 21:00, +0.9%'",
      "LDOS 142.00 at Sun 6 Dec 21:00, +0.9%;" in txt, txt)
check("block: a Friday 16:00 last says 'OLD no pre-market trade', and is the one name counted at its close",
      "OLD no pre-market trade." in txt and txt.endswith(pm.NONE_ONE) and rec["no_trade"] == 1, txt)
check("block: no bare weekday, no 'yesterday', no bare time for the earlier day's trade",
      "yesterday" not in txt.lower() and "at 21:00" not in txt and not re.search(r"at (Mon|Tue|Wed|Thu|Fri|Sat|Sun) \d\d:", txt), txt)
check("block: the record keeps last_time as read; an earlier day's trade also records its date",
      rec["names"]["LDOS"]["last_time"] == utc(SUN, "21:00:18") and rec["names"]["LDOS"]["date"] == "2026-12-06"
      and rec["names"]["LDOS"]["time"] == "21:00" and "date" not in rec["names"]["HUM"], rec["names"])
t_cost, _ = pm.block([{"symbol": "LDOS", "quantity": 10, "ref": 120.0, "at_cost": True}], 0.0, 1200.0, R, MON)
check("block: an at-cost row with an evening trade: the same time form, still no percentage",
      "LDOS 142.00 at Sun 6 Dec 21:00." in t_cost and "%" not in t_cost.split("At these prices")[0], t_cost)
t_tue, _ = pm.block([{"symbol": "Y", "quantity": 1, "ref": 5.0}], 0.0, 5.0,
                    {"Y": {"symbol": "Y", "last": 5.5, "last_time": utc(MON, "21:30"), "close": 5.0}}, TUE)
check("block: a Tuesday look with a Monday 21:30 trade, 'Y 5.50 at Mon 7 Dec 21:30, +10.0%'",
      "Y 5.50 at Mon 7 Dec 21:30, +10.0%." in t_tue, t_tue)
for s, h in (("SPY", "08:46"), ("QQQ", "08:45")):
    R[s] = {"symbol": s, "last": 100.0, "last_time": utc(MON, h), "close": 99.0}
R["SMH"] = {"symbol": "SMH", "last": 300.0, "last_time": utc(SUN, "21:05"), "close": 303.0}
il, irec = pm.index_line(R, MON)
check("index_line: a trade from the evening before carries its day, '(last trade Sun 6 Dec 21:05 ET)'",
      "SMH -1.0% from the last close (last trade Sun 6 Dec 21:05 ET)" in il and "(last trade 08:46 ET)" in il
      and irec["SMH"]["date"] == "2026-12-06", il)
check("index_line record: 'time' stays HH:MM for both; 'date' only on the earlier day's trade",
      irec["SMH"]["time"] == "21:05" and irec["SPY"]["time"] == "08:46" and "date" not in irec["SPY"]
      and "date" not in irec["QQQ"], irec)
R["SMH"] = {"symbol": "SMH", "last": 300.0, "last_time": utc(FRI, "19:00"), "close": 303.0}
il2, irec2 = pm.index_line(R, MON)
check("index_line: a name with no pre-market trade is left out, as now", "SMH" not in il2 and "SMH" not in irec2, il2)

# ------------------------------------------------------------------------------------------------ Monday's real looks
LIVE = Path(r"C:\Claude\Trader\runs\live\2026-12-07")
FIVE = {("cand2", "LDOS"), ("cand3b", "HUM"), ("cand3c-ml", "LDOS"), ("cand3d", "HUM"), ("cand3d", "VIG")}
KEYS = ("last", "last_time", "mark", "close", "bid", "ask", "error", "timed_out")
files = sorted(LIVE.glob("*-0900.json")) if LIVE.is_dir() else []
if not files:
    check("Monday's 09:00 records are readable (skipped: not on this machine)", True)
else:
    split = lambda b: {it.split(" ", 1)[0]: it for it in b[len(pm.BLOCK_HEAD):b.index(". At these prices")].split("; ")}
    n_blocks, changed, others_same, cand3d, no_trade_left = 0, set(), True, None, []
    for p in files:
        r = json.loads(p.read_text(encoding="utf-8"))
        st, sleeve = r["state"], p.name[:-len("-0900.json")]
        names = (st.get("premarket") or {}).get("names")
        if not names:
            continue
        rows = {s: {k: v[k] for k in KEYS if k in v} for s, v in names.items()}
        pos = [{"symbol": x["symbol"], "quantity": x["quantity"], "ref": x["close"] if x.get("close") else x["avg_cost"],
                "at_cost": bool(x.get("at_cost"))} for x in st["positions"]]
        shown = next((ln for ln in r["state_text"].splitlines() if ln.startswith(pm.BLOCK_HEAD)), None)
        new_txt, new_rec = pm.block(pos, st["cash"], st["value"], rows, MON)
        n_blocks += 1
        no_trade_left += [(sleeve, it) for it in new_txt.split("; ") if "no pre-market trade" in it]
        a, b = split(shown), split(new_txt)
        for s in a:
            if a[s] != b.get(s):
                changed.add((sleeve, s))
            elif (sleeve, s) in FIVE:
                others_same = False
        if sleeve == "cand3d":
            cand3d = (shown, new_txt, st["premarket"]["value"], new_rec["value"])
    check(f"Monday: {n_blocks} blocks rebuilt from the records; only the five rows changed",
          changed == FIVE and others_same and n_blocks == 21, sorted(changed - FIVE) or sorted(FIVE - changed))
    hum = "HUM 434.48 at 02:11, +1.1%"
    check("Monday cand3d: HUM and VIG now priced, 'HUM 434.48 at 02:11, +1.1%' and 'VIG 245.00 at 01:09, -0.2%'",
          cand3d and hum in cand3d[1] and "VIG 245.00 at 01:09, -0.2%" in cand3d[1], cand3d and cand3d[1][:400])
    check("Monday cand3d: the value moves by +$7.28 (2 x +4.87 on HUM, 6 x -0.41 on VIG) and the '2 positions' clause is gone",
          cand3d and abs(cand3d[3] - cand3d[2] - 7.28) < 0.005 and "2 positions have no pre-market price" in cand3d[0]
          and "no pre-market price" not in cand3d[1] and cand3d[1].endswith("from its value at the last close)."),
          cand3d and (cand3d[2], cand3d[3], cand3d[1][-200:]))
    check("Monday: no rebuilt block prints 'no pre-market trade' (all five had a trade in the window)",
          not no_trade_left, no_trade_left)
print(f"{sum(ok)}/{len(ok)} passed")
sys.exit(0 if all(ok) else 1)
