"""Known-answer test for risk_split.py: books that hold only SPY, only SMH, or SPY plus a planted gain, on made-up prices.

    python risk_split_test.py          (from any folder; everything it writes is in a temp folder)

A book of SPY (or of SMH, with the chip factor) earns nothing but the market, so the rest must be 0 however it trades; the
planted gain must come back whole. The same books go through the averaged closes risk_split.py used until Jan 2027, which must
fail, or the test proves nothing. SPY goes ex $2.34 on 18 Dec and SMH ex $1.24 on 21 Dec, and the books are paid them as the
desk pays them. Then what the ledgers can hold: an execution written twice, a sleeve that cannot be split, a share split, a
name with a space. The last case is a 13:00 close without that day's daily bar, as on 24 Dec's evening.
"""
import atexit
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import date, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = os.path.realpath(tempfile.mkdtemp(prefix="risk_split_test_"))
atexit.register(lambda: (os.chdir(HERE), shutil.rmtree(TMP, True)))
os.chdir(TMP)                                       # risk_split reads data/bars and data/bars30 under the current folder

BASE, FIRST, LAST = "20261127", "20261130", "20261223"
DIV = {"SPY": ("20261218", 2.34), "SMH": ("20261221", 1.24)}
HALF = {"20261127", "20261224"}
iso = lambda d: f"{d[:4]}-{d[4:6]}-{d[6:]}"
LOOKS = (570, 630, 690, 750, 810, 870, 930)
fails = []


def check(name, ok, detail=""):
    print(("pass  " if ok else "FAIL  ") + name + ("  " + detail if detail else ""))
    if not ok:
        fails.append(name)


def put(path, text):
    p = os.path.realpath(path)
    assert p.startswith(TMP + os.sep), p             # nothing is ever written outside the temp folder
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def prices():
    """{sym: {day: [(minute, open, close), ...]}} as traded, May to 24 Dec 2026: SPY a random walk, SMH 1.6 x SPY + its own."""
    rng, day, out, px = np.random.default_rng(18), date(2026, 5, 1), {"SPY": {}, "SMH": {}}, {"SPY": 700.0, "SMH": 380.0}
    while day <= date(2026, 12, 24):
        d = day.strftime("%Y%m%d")
        if day.weekday() < 5 and d != "20261126":
            for i in range(-1, 7 if d in HALF else 13):    # -1: the night, with the dividend out of the price at the open
                m, c = rng.normal(0, 0.004 if i < 0 else 0.0025), rng.normal(0, 0.008 if i < 0 else 0.004)
                for s, r in (("SPY", m), ("SMH", 1.6 * m + c)):
                    o = px[s]
                    px[s] = round(o * (1 + r) - (DIV[s][1] if i < 0 and d == DIV[s][0] else 0.0), 2)
                    if i >= 0:
                        out[s].setdefault(d, []).append((570 + 30 * i, o, px[s]))
        day += timedelta(days=1)
    return out


def write_bars(px, last):
    """data/bars30 as traded, data/bars through `last` with each dividend taken out of the prices before its ex-day."""
    for s, days in px.items():
        ex, amount = DIV[s]
        before = days[max(d for d in days if d < ex)][-1][2]
        f = lambda d: 1 - amount / before if d < ex and last >= ex else 1.0
        put(f"data/bars30/{s}.json", json.dumps({"bars": [
            {"date": f"{d} {m // 60:02d}:{m % 60:02d}:00 US/Eastern", "open": o, "close": c} for d in days for m, o, c in days[d]]}))
        put(f"data/bars/{s}.json", json.dumps({"bars": [
            {"date": d, "open": round(b[0][1] * f(d), 3), "close": round(b[-1][2] * f(d), 3)} for d, b in days.items() if d <= last]}))


PX = prices()
write_bars(PX, LAST)
import risk_split as rs                              # noqa: E402  (after the bars exist: it reads SPY's at import)


def trade(rule, sym, days, gain=0.0, late=None):
    """A sleeve that trades `sym` at the bars' own prices at each look, by `rule`; it is paid the ETF's dividend on what it
    held into the ex-day, and `gain` dollars a day are added by hand. late (day, shares): a buy at 17:30, after the record."""
    cash, q, n, rows, fills, owed = 30000.0, 0, 0, [], [], []

    def fill(d, m, dq, px):
        nonlocal cash, q, n
        cash, q, n = cash - dq * px, q + dq, n + 1
        fills.append(dict(sleeve="x", time=f"{d} {m // 60:02d}:{m % 60:02d}:00 US/Eastern", symbol=sym,
                          side="BOT" if dq > 0 else "SLD", shares=abs(dq), price=px, commission=0.0))
    for d in days:
        cash += q * DIV[sym][1] if d == DIV[sym][0] else 0.0
        for m in LOOKS:
            if m > rs.bars30("SPY")[d][-1][0] + 29:
                continue
            px = rs.price(sym, d, m)
            want = rule(m, q, rs.price("SPY", d, m) / rs.price("SPY", d, 570) - 1)
            dq = 0 if want is None else round(want * (cash + q * px) / px) - q
            if dq:
                fill(d, m, dq, px)
        cash += gain
        c = rs.close(sym, d)
        rows.append(dict(date=iso(d), sleeve="x", nav=cash + q * c, cash=cash, start_cash=30000.0, spy=rs.close("SPY", d),
                         positions={sym: q} if q else {}, marks={sym: c} if q else {}, fills=n))
        if late and late[0] == d:
            fill(d, 17 * 60 + 30, late[1], c)
    return rows, fills


def averaged(rows, base):
    """The rest, in points, as risk_split.py had it before: a day's exposure is the average of the books at the two closes."""
    part, last, pday, spy0 = 0.0, None, BASE, base
    for r in rows:
        day = r["date"].replace("-", "")
        bk = rs.book(r, day, pday)
        avg = bk if last is None else {k: (bk[k] + last[k]) / 2 for k in bk}
        spy_bar, smh_bar = (rs.closes(s)[day] / rs.closes(s)[pday] - 1 for s in ("SPY", "SMH"))
        part += avg["mkt"] * (r["spy"] / spy0 - 1) + avg["chip"] * (smh_bar - rs.loadings("SMH", pday)[3] * spy_bar)
        last, pday, spy0 = bk, day, r["spy"]
    return 100 * (rows[-1]["nav"] / 30000.0 - 1 - part)


RULES = {"buys and holds 3x": lambda m, q, mv: 3.0 if q == 0 else None,
         "sells 3x short and holds": lambda m, q, mv: -3.0 if q == 0 else None,
         "3x with the day's move from 10:30": lambda m, q, mv: None if m == 570 else (3.0 if mv > 0 else -3.0),
         "3x against the day's move from 10:30": lambda m, q, mv: None if m == 570 else (-3.0 if mv > 0 else 3.0),
         "closes at the open, buys 3x at 15:30": lambda m, q, mv: 0.0 if m == 570 else (3.0 if m == 930 else None)}
days = [d for d in rs.DAYS if FIRST <= d <= LAST]
base = rs.close("SPY", BASE)
got = {s: rs.etf_dividends(s) for s in ("SPY", "SMH")}
check("the ETFs' dividends, read from the files", all(list(got[s]) == [DIV[s][0]] and abs(got[s][DIV[s][0]] - DIV[s][1]) < 0.03
                                                     for s in got), f"{got}")
worst = off = 0.0
for name, rule in RULES.items():
    for sym in ("SPY", "SMH"):
        rows, fills = trade(rule, sym, days)
        r = rs.split(rows, fills, base, iso(BASE))["x"]
        o = rs.split(rows, fills, base, iso(BASE), etf_div=False)["x"]
        rest, without, old = (r["ret"] - r["two"]) / 300, (o["ret"] - o["two"]) / 300, averaged(rows, base)
        worst, off = max(worst, abs(old)), max(off, abs(without))
        check(f"{sym} only, {name}: the rest is 0", abs(rest) < 0.05,
              f"{rest:+.3f} points (without the ETFs' dividends {without:+.2f}, averaged closes {old:+.2f})")
check("the averaged closes fail the same books", worst > 5, f"worst {worst:.1f} points")
check("without the ETFs' dividends a book held over an ex-day is off by them", 0.5 < off < 2, f"worst {off:.2f} points")

rows, fills = trade(RULES["buys and holds 3x"], "SPY", days)
o = rs.split(rows, fills, base, iso(BASE), etf_div=False)["x"]
check("off, a long's rest is exactly the dividend it was paid", abs(o["ret"] - o["two"] - fills[0]["shares"] * 2.34) < 0.01,
      f"${o['ret'] - o['two']:.2f} of ${fills[0]['shares'] * 2.34:.2f}")
eve, ex = "20261217", "20261218"
flat = lambda m, q, mv: None
rows, fills = trade(flat, "SPY", days, late=(eve, 100))
r = rs.split(rows, fills, base, iso(BASE))["x"]
check("bought after the record on the eve of the ex-day: held into it, so its dividend counts", rows[-1]["positions"] == {"SPY": 100}
      and abs(r["ret"] - r["two"]) < 5, f"${r['ret'] - r['two']:+.2f} of the $234 it was paid")
exday = [d for d in days if d >= ex]
rows, fills = trade(RULES["buys and holds 3x"], "SPY", exday)
r, o = (rs.split(rows, fills, rs.close("SPY", eve), iso(eve), etf_div=x)["x"] for x in (True, False))
check("bought at the ex-day's open: no dividend either way", abs(r["ret"] - r["two"]) < 0.01 and r["two"] == o["two"],
      f"${r['ret'] - r['two']:+.2f}")

rows, fills = trade(RULES["3x with the day's move from 10:30"], "SPY", days, gain=50.0)
r = rs.split(rows, fills, base, iso(BASE))["x"]
check("a planted $50 a day comes back whole", abs(r["ret"] - r["two"] - 50 * len(days)) < 5, f"${r['ret'] - r['two']:.2f} of ${50 * len(days)}")
one = rs.split(rows, fills, base, iso(BASE), start=iso(days[-1]))["x"]
check("one day, from the record before it", abs(one["ret"] - one["two"] - 50) < 1, f"${one['ret'] - one['two']:.2f} of $50")
total = sum(p - part.get("two", 0.0) for _, p, part in r["days"])
check("the days add up to the span", abs(total - (r["ret"] - r["two"])) < 0.01)


def stops(rows, fills, word):
    try:
        rs.split(rows, fills, base, iso(BASE))
        return False
    except SystemExit as e:
        return word in str(e) and "no figure is given" in str(e)


broken = [dict(f) for f in fills]
broken[3]["shares"] += 1
check("a fill that does not fit the positions stops it", stops(rows, broken, "do not lead to"))
check("a record without marks (before 23 Nov 2026) stops it", stops([{k: v for k, v in r.items() if k != "marks"} for r in rows], fills, "no mark"))

# an execution written twice, as 24 of 23 Nov 2026 were (first without the commission): it counts once, in its first place, as last written
rows, fills = trade(RULES["3x with the day's move from 10:30"], "SPY", days)
fills = [{**f, "exec_id": f"e{i}", "commission": 1.25} for i, f in enumerate(fills)]
once = rs.split(rows, fills, base, iso(BASE))["x"]
twice, got = fills[:3] + [{**fills[3], "commission": None}] + fills[4:9] + [fills[3]] + fills[9:], None
with contextlib.suppress(SystemExit):
    got = rs.split(rows, twice, base, iso(BASE))["x"]
check("an execution written twice counts once, with the commission of its last record", got == once and abs(once["fees"] - 1.25 * len(fills)) < 1e-9,
      f"fees ${got and got['fees']} of ${1.25 * len(fills)}")

# a sleeve that cannot be split leaves the others alone; what is missing for all stops the run
other = lambda name, rs_, fs: ([{**r, "sleeve": name} for r in rs_], [{**f, "sleeve": name, "exec_id": f"{name}-{f['exec_id']}"} for f in fs])
nomark, wrong = other("nomark", [{**r, "marks": {}} for r in rows], fills), other("wrong", rows, fills[:3] + [{**fills[3], "shares": fills[3]["shares"] + 1}] + fills[4:])
novalue = other("novalue", [{**r, "nav": None if r is rows[2] else r["nav"]} for r in rows], fills)
mixed, mixed_f, left, got = nomark[0] + rows + wrong[0] + novalue[0], nomark[1] + fills + wrong[1] + novalue[1], {}, {}
with contextlib.suppress(SystemExit, TypeError):
    got = rs.split(mixed, mixed_f, base, iso(BASE), left=left)
check("three sleeves that cannot be split are named with their reasons, and the fourth is split as if alone",
      list(got) == ["x"] and got["x"] == once and sorted(left) == ["nomark", "novalue", "wrong"] and "SPY has no mark" in left["nomark"]
      and "do not lead to the recorded positions (SPY " in left["wrong"] and "has no value" in left["novalue"], f"{left}")
gone, left, why = rs.bars30("SPY").pop(days[3]), {}, ""
try:
    rs.split(mixed, mixed_f, base, iso(BASE), left=left)
except SystemExit as e:
    why = str(e)
rs.bars30("SPY")[days[3]] = gone
check("a day without SPY's 30-minute bars stops the run", f"no bars for {days[3]}" in why and "x" not in left, why)

# a share split: ABC trades at SMH's price until a split ex 10 Dec, at that price / the ratio from then on; data/bars has it re-based
to_eve = [d for d in days if d <= eve]
split_day = "20261210"


def split_book(ratio, n, extra=()):
    """The records and fills of n ABC bought on the first day, in whole shares after the split, the rest of a share in cash. extra:
    (day, minute, shares) of its other trades, in the shares of that moment; one after 16:00 is in the next day's record."""
    put("data/bars/ABC.json", json.dumps({"bars": [{**b, "open": b["open"] / ratio, "close": b["close"] / ratio}
                                                   for b in json.load(open("data/bars/SMH.json"))["bars"]]}))
    rs._bars.pop("ABC", None)
    rs._loadings.clear()
    cash, q, m, rows, fills, prev, done = 30000.0, 0, 1.0, [], [], None, 0
    todo = [(to_eve[0], 570, n), *extra]
    for d in to_eve:
        if d == split_day:
            whole = int(q * ratio + 1e-9)
            cash, q, m = cash + (q * ratio - whole) * rs.close("SMH", prev) / ratio, whole, ratio
        for day, minute, dq in todo:
            if day == d:
                px = rs.price("SMH", d, minute) / m
                cash, q = cash - dq * px, q + dq
                fills.append(dict(sleeve="x", exec_id=f"s{len(fills)}", time=f"{d} {minute // 60:02d}:{minute % 60:02d}:00 US/Eastern", symbol="ABC",
                                  side="BOT" if dq > 0 else "SLD", shares=abs(dq), price=px, commission=0.0))
                done += minute < 960
        c = rs.close("SMH", d) / m
        late = sum(dq for day, minute, dq in todo if day == d and minute >= 960)         # after the record: in the next one
        paid = sum(dq * rs.price("SMH", d, minute) / m for day, minute, dq in todo if day == d and minute >= 960)
        rows.append(dict(date=iso(d), sleeve="x", nav=cash + paid + (q - late) * c, cash=cash + paid, start_cash=30000.0, spy=rs.close("SPY", d),
                         positions={"ABC": q - late}, marks={"ABC": c}, fills=done))
        done, prev = len(fills), d
    return rows, fills


def split_of(rows, fills, sp):
    with contextlib.suppress(SystemExit, TypeError):
        return rs.split(rows, fills, base, iso(BASE), splits=sp)["x"]


same = lambda a, b, tol: a is not None and all(abs(a[k] - b[k]) < tol for k in ("ret", "net", "beta", "two")) and all(abs(a["avg"][k] - b["avg"][k]) < 1e-6 for k in a["avg"])
rows, fills = split_book(2, 200)
plain = [{**r, "positions": {"SMH": 200}, "marks": {"SMH": rs.close("SMH", r["date"].replace("-", ""))}} for r in rows]
want = rs.split(plain, [{**f, "symbol": "SMH"} for f in fills], base, iso(BASE))["x"]
got = split_of(rows, fills, [{"symbol": "ABC", "ex_date": split_day, "ratio": 2}])
check("a held name's 2-for-1: every figure as for the same book without a split", rows[-1]["positions"] == {"ABC": 400} and same(got, want, 1e-6),
      f"{got and [round(got[k], 6) for k in ('ret', 'net', 'beta', 'two')]}, {got and got['avg']}")
rows, fills = split_book(1.5, 11, [("20261209", 1050, 2), (split_day, 480, -4), (split_day, 630, 5)])
got = split_of(rows, fills, [{"symbol": "ABC", "ex_date": split_day, "ratio": 1.5}])
check("a 3-for-2 of 11 and 2 bought on its eve is 19 shares and cash for a half, before the first fill of the ex-date",
      [r["positions"]["ABC"] for r in rows if r["date"] in ("2026-12-09", "2026-12-10")] == [11, 20] and got is not None and abs(got["ret"] - got["two"]) < 5,
      f"rest ${got and round(got['ret'] - got['two'], 2)} on {[r['positions']['ABC'] for r in rows][6:10]}")
import paper                                         # noqa: E402  (its rule; paper opens no connection on import)
after = lambda q, ratio: rs.held_after({"ABC": q}, [], [{"symbol": "ABC", "ex_date": split_day, "ratio": ratio}], "20261209", split_day).get("ABC", 0)
check("whole shares after a split as paper.split_qty has them", all(after(q, r) == paper.split_qty(q, r)[0] for q in (1, 7, 25, 56, -7, -25)
                                                                  for r in (8, 3, 2, 1.5, 1.25, 0.1, 0.05, 1 / 3)))

put("data/bars/BRK_B.json", open("data/bars/SMH.json").read())
check("a name with a space has its bars under an underscore", rs.loading("BRK B", eve) == rs.loading("SMH", eve) != (1.0, 1.0, 0.0), f"{rs.loading('BRK B', eve)}")

rows, fills = trade(RULES["buys and holds 3x"], "SPY", days)
got = {}
for day in (iso(BASE), "2026-11-28", "2026-11-26", "2026-11-25"):
    with contextlib.suppress(ValueError):
        got[day] = rs.split(rows, fills, base, day)
check("a baseline date without a session is the last session before it", len(got) == 4 and got["2026-11-28"] == got[iso(BASE)] and got["2026-11-26"] == got["2026-11-25"],
      f"{list(got)}")

# the command line: the same arguments and columns as before; the fills are the ledger's, or an archived week's own
rows, fills = trade(RULES["buys and holds 3x"], "SPY", days)
fills = [{**f, "commission": 7.5} for f in fills]
lines = lambda x: "".join(json.dumps(r) + "\n" for r in x)
put("runs/live/daily.jsonl", lines(rows) + '{"date": "2026-12-24", "sle')          # the loop is writing the last row
put("runs/fills.jsonl", lines(fills))
put("runs/archive/w/daily.jsonl", lines(rows))
put("runs/archive/w/fills.jsonl", lines(fills))


def run(*args, cwd=TMP):
    p = subprocess.run([sys.executable, "-X", "utf8", "-B", os.path.join(HERE, "risk_split.py"), *args], cwd=cwd, capture_output=True, text=True)
    return p.stdout.splitlines(), p.stderr, p.returncode


args = ("runs/live/daily.jsonl", str(base), iso(BASE))
out, err, rc = run(*args)
ret = 100 * (rows[-1]["nav"] / 30000 - 1)
check("the command line prints the columns the decks read, and the fees in points after them",
      rc == 0 and out[1] == "sleeve return net beta chip vs_net vs_beta vs_spy_chips fees" and len(out) == 3 and out[2].split()[:2] == ["x", f"{ret:+.2f}%"]
      and len(out[2].split()) == 9 and out[2].split()[8] == f"{7.5 * len(fills) / 300:.2f}" == "0.03", f"{out[2:]} {err}")
check("vs_net, vs_beta and vs_spy_chips of a book of SPY are 0", [abs(float(v)) < 0.05 for v in out[2].split()[5:8]] == [True] * 3)
check("the line above it: points of starting cash, after commissions, from each fill's own time, and the ETFs' dividends through the last day",
      all(w in out[0] for w in ("points of starting cash", "after commissions", "each fill's own time", "dividends counted, ex-days through 2026-12-23",
                                "SPY 2026-12-18, SMH 2026-12-21")), out[0])
o = run(*args, "--no-etf-dividends")[0]
check("--no-etf-dividends leaves them out, and the line says so", [f"{x:.2f}" for x in map(float, o[2].split()[5:8])]
      == [f"{fills[0]['shares'] * 2.34 / 300:.2f}"] * 3 and "dividends not counted" in o[0], o[0])
put("runs/evening.jsonl", lines(r for r in rows if r["date"] <= iso(ex)))
write_bars(PX, eve)                                  # SPY's ex-day at 16:15: its daily bar comes at the next 07:30
o = run("runs/evening.jsonl", *args[1:])[0]
write_bars(PX, LAST)
check("on the evening of an ex-day the line stops at the day before", "ex-days through 2026-12-17 (in the span: none)" in o[0], o[0])
check("a first date to cover, and one sleeve's days", run(*args, iso(LAST), "--days", "x")[0][0].startswith("x, dollars")
      and len(run(*args, iso(LAST), "--days", "x")[0]) == 2 and len(run(*args, "--days", "x")[0]) == 1 + len(days))
put("runs/mixed.jsonl", lines(mixed))
put("runs/mixed_fills.jsonl", lines(mixed_f))
o, err, rc = run("runs/mixed.jsonl", *args[1:], "--fills", "runs/mixed_fills.jsonl")
check("the sleeves that can be split are printed, then one line for each left out, and the exit status is 1",
      rc == 1 and [x.split()[0] for x in o[2:]] == ["x", "left", "left", "left"] and o[3].startswith("left out: nomark ") and not err, f"{rc} {o[3:]} {err}")
o, err, rc = run("runs/mixed.jsonl", *args[1:], "--fills", "runs/mixed_fills.jsonl", "--days", "wrong")
check("--days of a sleeve left out says why; of another it prints", rc == 1 and not o and err.startswith("wrong ") and "do not lead" in err
      and run("runs/mixed.jsonl", *args[1:], "--fills", "runs/mixed_fills.jsonl", "--days", "x")[2] == 0, err.strip())
rows, fills = split_book(2, 200)
for folder in ("runs/archive/s", "runs/other"):
    put(f"{folder}/daily.jsonl", lines(rows))
    put(f"{folder}/fills.jsonl", lines(fills))
none = run("runs/other/daily.jsonl", *args[1:])
row = lambda ratio: {"symbol": "ABC", "ex_date": split_day, "ratio": ratio}
put("runs/splits.jsonl", lines([row(2), row(2)]))
put("runs/archive/s/splits.jsonl", lines([row(3)]))
got, beside = run("runs/other/daily.jsonl", *args[1:]), run("runs/archive/s/daily.jsonl", *args[1:])
check("splits are read from runs/splits.jsonl, a row written twice once, or from the file beside the fills",
      none[2] == 1 and "(ABC 200, recorded 400)" in none[0][2] and got[2] == 0 and len(got[0]) == 3 and "(ABC 600, recorded 400)" in beside[0][2],
      f"{none[0][2:]} {got[0][2:]} {beside[0][2:]}")
os.remove("runs/splits.jsonl")
os.remove("runs/fills.jsonl")
check("an archived week takes the fills beside it; --fills names others", run("runs/archive/w/daily.jsonl", *args[1:])[0] == out
      and run(*args, "--fills", "runs/archive/w/fills.jsonl")[0] == out and run(*args)[2] != 0)
o, err, rc = run(*args, cwd=os.path.join(TMP, "runs"))
check("from another folder it says where to run it", rc != 0 and not o and "run it from" in err, err.strip())

# a half day, 24 Dec, before its daily bar is in
rows, fills = trade(RULES["3x with the day's move from 10:30"], "SMH", ["20261224"])
rest = None
try:
    r = rs.split(rows, fills, rs.close("SPY", LAST), iso(LAST))["x"]
    rest = (r["ret"] - r["two"]) / 300
except Exception as e:
    print("  half day:", type(e).__name__, e)
check("a 13:00 close without the day's daily bar", rest is not None and abs(rest) < 0.05 and len(fills) > 0 and rs.DAYS[-1] == LAST
      and rs.bars30("SPY")["20261224"][-1][0] == 750, f"{rest}")
print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(bool(fails))
