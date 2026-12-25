"""Split each sleeve's week into market, chip and selection parts, for the decks' Risk assessment slide, counting a
position only while it was held.

    python risk_split.py runs/live/daily.jsonl 760.05 2026-10-23 [2026-11-02]
                         [--fills runs/fills.jsonl] [--days SLEEVE] [--no-etf-dividends]

Arguments: the daily records, the SPY baseline (the last session's close before the start) and its date (a date without a
session counts as the last session before it), and optionally the first date to cover. A sleeve's span starts at the later
of that date and its first row; it is measured from its own row on the date before (NAV and SPY), else from start_cash and
the baseline. So a sleeve that carries on across weeks (base-ml from 26 Oct) can be split for the current week only, beside
sleeves that started this week.
--fills: the fills ledger; without it, fills.jsonl beside the daily records (an archived week), else runs/fills.jsonl. Share
splits are read from splits.jsonl beside the fills, else runs/splits.jsonl.
--days: one sleeve day by day, in dollars. Read only, no connection; run it from C:\\Claude\\Trader (it reads data/bars and
data/bars30 under the current folder).
Printed: one line with the units and the ex-days of SPY and SMH counted; then per sleeve: return since start, average net
exposure, holdings beta (sum of weight x each name's beta to SPY) and chip tilt (loading on SMH beyond its own SPY beta), the
return minus the market part with every position at beta 1 (vs_net), at its own beta (vs_beta) and at its SPY and chip
loadings (vs_spy_chips), and the fees, already out of the return and of those three. Every loading is estimated on the
WINDOW sessions up to the previous close from data/bars, so it is point in time; names without bars count at beta 1, chip
tilt 0. Net, beta and chip are averages over the closes: how the books stood, not what they earned (net x SPY's move is not
the market part behind vs_net).

The market part of a day, in dollars (Jan 2027 build):
    the book carried in   shares x last mark  x loading x (factor at this record / factor at the last record - 1)
    each fill             signed shares x price x loading x (factor at this record / factor at the fill's own time - 1)
Until then a day's exposure was the average of the books at the previous close and at this one. The sleeves trade all day
and often in the day's direction, so a position opened after the market had moved was credited with half of a move it never
saw, and the rest, read as stock picks, fell by as much. Dollars add up over days, so there is nothing to compound: market
part + the rest = the change in value, and the rest holds stock picks, timing inside the half hour, the stocks' dividends
and the fees.

Factor prices are as traded: SPY at a record is the day's most common mark (each row has its own, read from 16:15 on, a few
cents apart; of a tie, the first row's; on a half day, from Jan 2027, its official close), everything else is the 30-minute
bars, a straight line from each bar's open to its close; before 09:30 the open, after the day's last bar its close. So a half
day needs nothing special, and the day's daily bar is not needed. SPY's and SMH's own dividends are part of their moves: the
desk's books pay a sleeve its dividends, so a book of SPY held over an ex-day has gained nothing beside the market. An
ex-day's dividend is seen once that day's daily bar is in (the next 07:30 refresh); a run the same evening leaves it out.

An execution counts once, at its first place in the ledger, in its last record (paper.sync_fills writes it again when its
commission comes late). A split of a held name changes its shares before the first fill of the ex-date or later, as in the
books (paper.split_qty); the dollars carried in, shares x mark, both from before, stay. A split of SPY or SMH, the factors,
is not handled.

A sleeve is left out if its fills do not lead from one record's positions to the next, or if a held name has no mark in the
record (only records from 23 Nov 2026 have marks). The others are printed, then one line for each left out with its reason,
and the exit status is 1.
"""
import collections
import json
import math
import os
import sys
from fractions import Fraction

import numpy as np

WINDOW = 120
_bars, _b30, _divs = {}, {}, {}


def closes(sym):
    if sym not in _bars:
        p = f"data/bars/{sym.replace(' ', '_')}.json"            # BRK B is in BRK_B.json, as carry_record.fname has it
        _bars[sym] = {b["date"]: b["close"] for b in json.load(open(p))["bars"]} if os.path.exists(p) else None
    return _bars[sym]


if closes("SPY") is None:
    raise SystemExit("no data/bars/SPY.json under the current folder: run it from C:\\Claude\\Trader")
DAYS = sorted(closes("SPY"))


def rets(sym, end):
    c = closes(sym)
    if c is None:
        return None
    i = DAYS.index(end)
    x = [c.get(d) for d in DAYS[i - WINDOW:i + 1]]
    return np.array([x[k] / x[k - 1] - 1 if x[k] and x[k - 1] else np.nan for k in range(1, len(x))])


_loadings = {}


def loadings(sym, end):
    """(beta to SPY, SPY loading and chip loading in the two-factor fit, SMH's own beta) through `end`."""
    if (sym, end) not in _loadings:
        out = None
        r, sp, sm = rets(sym, end), rets("SPY", end), rets("SMH", end)
        if r is not None:
            ok = ~np.isnan(sp) & ~np.isnan(sm)
            b_smh = np.cov(sp[ok], sm[ok])[0, 1] / np.var(sp[ok], ddof=1)
            chips = sm - b_smh * sp
            ok &= ~np.isnan(r)
            if ok.sum() >= 40:
                beta = np.cov(sp[ok], r[ok])[0, 1] / np.var(sp[ok], ddof=1)
                X = np.column_stack([np.ones(ok.sum()), sp[ok], chips[ok]])
                co = np.linalg.lstsq(X, r[ok], rcond=None)[0]
                out = (beta, co[1], co[2], b_smh)
        _loadings[(sym, end)] = out
    return _loadings[(sym, end)]


def loading(sym, prev):
    """(beta alone; SPY and chip loadings together) of a name through `prev`."""
    f = loadings(sym, prev) if closes(sym) else None
    return (1.0, 1.0, 0.0) if f is None else f[:3]


def book(row, day, prev):
    """How a record's book stood: net exposure, beta, SPY loading and chip tilt, as shares of its NAV."""
    nav = row["nav"]
    known = beta = mkt = chip = 0.0
    for sym, qty in (row["positions"] or {}).items():
        c = closes(sym)
        px = None
        if c:
            prior = [k for k in c if k <= day]
            px = c[max(prior)] if prior else None
        f = loadings(sym, prev) if px else None
        if f is None:
            continue
        w = qty * px / nav
        known += w
        beta += w * f[0]
        mkt += w * f[1]
        chip += w * f[2]
    net = (nav - row["cash"]) / nav
    rest = net - known                      # names without bars: beta 1, no chip tilt
    return {"net": net, "beta": beta + rest, "mkt": mkt + rest, "chip": chip}


def bars30(sym):
    """{day: [(minute the bar starts, open, close), ...]} from data/bars30, as traded."""
    if sym not in _b30:
        j = json.load(open(f"data/bars30/{sym}.json"))
        d = collections.defaultdict(list)
        for b in (j["bars"] if isinstance(j, dict) else j):
            d[b["date"][:8]].append((int(b["date"][9:11]) * 60 + int(b["date"][12:14]), b["open"], b["close"]))
        _b30[sym] = {k: sorted(v) for k, v in d.items()}
    return _b30[sym]


def price(sym, day, minute):
    """The factor's price at a minute of a day; the last bar's close after it (or on a day without bars, the day before's)."""
    days = bars30(sym)
    if day not in days:
        day, minute = max(k for k in days if k < day), 24 * 60
    bars = days[day]
    if minute <= bars[0][0]:
        return bars[0][1]
    for start, o, c in bars:
        if start <= minute < start + 30:
            return o + (c - o) * (minute - start) / 30
    return bars[-1][2]


def close(sym, day):
    if day not in bars30(sym):
        raise SystemExit(f"data/bars30/{sym}.json has no bars for {day}: the record's bar update has not run or failed")
    return price(sym, day, 24 * 60)


def etf_dividends(sym):
    """{ex-day: dollars a share} of a factor ETF. The daily file has dividends taken out of the prices before each ex-day
    and the 30-minute bars are as traded, so the ratio of their opens steps up at an ex-day; the step times the session
    before's as-traded open is the dividend."""
    if sym not in _divs:
        daily, traded = {b["date"]: b["open"] for b in json.load(open(f"data/bars/{sym}.json"))["bars"]}, bars30(sym)
        days = [d for d in sorted(traded) if d in daily]
        kept = {d: daily[d] / traded[d][0][1] for d in days}
        _divs[sym] = {b: (kept[b] - kept[a]) * traded[a][0][1] for a, b in zip(days, days[1:]) if kept[b] - kept[a] > 0.0008}
    return _divs[sym]


def factor_moves(day, spy_end, spy_from, at_day, minute, prev, etf_div=True):
    """(SPY's move, chips' move beyond their SPY beta) from a moment to this record. With the two ETFs' dividends of the
    ex-days after the moment's own: a fill on an ex-day is priced after the drop and needs none."""
    s0, h0 = price("SPY", at_day, minute), price("SMH", at_day, minute)
    ds, dh = (sum(x for ex, x in etf_dividends(sym).items() if at_day < ex <= day) if etf_div else 0.0 for sym in ("SPY", "SMH"))
    chips = (close("SMH", day) + dh) / h0 - 1 - loadings("SMH", prev)[3] * ((close("SPY", day) + ds) / s0 - 1)
    return (spy_end + ds) / (spy_from if spy_from else s0) - 1, chips


def last_session(date):
    """The last session on or before a date, YYYYMMDD: a baseline dated New Year's Day is 31 December's close."""
    got = [k for k in DAYS if k <= date.replace("-", "")]
    if not got:
        raise SystemExit(f"data/bars/SPY.json has no session on or before {date}")
    return got[-1]


def held_after(held, fills, splits, prev, day):
    """The positions after a day's fills. A split since the last record takes effect before the first fill of its ex-date or
    later: whole shares, toward zero, and the fraction is paid in cash (paper.split_qty)."""
    now, due = collections.Counter(held), [x for x in splits if prev < x["ex_date"] <= day]
    for f in sorted(fills, key=lambda f: f["time"]) + [None]:
        while due and (f is None or due[0]["ex_date"] <= f["time"][:8]):
            x = due.pop(0)
            if now[x["symbol"]]:
                now[x["symbol"]] = int(Fraction(now[x["symbol"]]) * Fraction(x["ratio"]).limit_denominator(1000))
        if f:
            now[f["symbol"]] += f["shares"] if f["side"] == "BOT" else -f["shares"]
    return {k: v for k, v in now.items() if v}


class LeftOut(SystemExit):
    """One sleeve cannot be split: the reason. The others can."""


def split(daily, fills, baseline, base_date, start=None, etf_div=True, splits=(), left=None):
    """{sleeve: {"from", "start", "ret", "net", "beta", "two", "fees", "avg", "days"}}; money figures in dollars. splits: the
    rows of splits.jsonl in ex-date order. left: a dict that takes the reason of each sleeve that cannot be split, {sleeve:
    why}, while the others go on; without it the first one stops the run."""
    rows, marks = {}, collections.defaultdict(list)
    for r in daily:
        rows[(r["date"], r["sleeve"])] = r             # the last row of a date and sleeve counts
    for (d, _), r in rows.items():
        marks[d].append(r["spy"])
    dates = sorted(marks)
    spy = {d: collections.Counter(marks[d]).most_common(1)[0][0] for d in dates}   # the value most rows give
    base_date = last_session(base_date)
    once = {}                                          # one row per execution: its first place (a record counted it there),
    for i, f in enumerate(fills):                      # its last record (the one with the commission); a row without an
        once[f.get("exec_id") or i] = f                # exec_id counts by itself
    by = collections.defaultdict(list)
    for f in once.values():
        by[f["sleeve"]].append(f)

    def stood(r, day, prev):
        """book(), with the record's shares in those of data/bars, which is re-based for every split since."""
        since = lambda k: math.prod(x["ratio"] for x in splits if x["symbol"] == k and x["ex_date"] > day)
        return book({**r, "positions": {k: v * since(k) for k, v in (r["positions"] or {}).items()}}, day, prev)

    def value(s, d):
        if rows[(d, s)]["nav"] is None:                # paper.book gives none while a held name has no mark
            raise LeftOut(f"{s} {d}: the record has no value; no figure is given")
        return rows[(d, s)]["nav"]

    def one(s):
        mine = [d for d in dates if (d, s) in rows]
        span = [d for d in mine if not start or d >= start]
        if not span:
            return None
        before = [d for d in mine if d < span[0]]
        if before:
            r0 = rows[(before[-1], s)]
            prev, nav, count, held, mark, spy0 = before[-1], value(s, before[-1]), r0["fills"], r0["positions"] or {}, r0.get("marks") or {}, spy[before[-1]]
        else:
            i = dates.index(span[0])
            prev, spy0 = (base_date, baseline) if i == 0 else (dates[i - 1], spy[dates[i - 1]])
            nav, count, held, mark = rows[(span[0], s)]["start_cash"], 0, {}, {}
        since = prev.replace("-", "")
        first, tot, avg, days, last_book = nav, collections.defaultdict(float), collections.defaultdict(float), [], None
        if before:
            last_book = stood(r0, since, max(k for k in DAYS if k < since))
        for d in span:
            r, end, day, p = rows[(d, s)], value(s, d), d.replace("-", ""), prev.replace("-", "")
            part = collections.defaultdict(float)

            def add(dollars, sym, moves):
                b, m, c = loading(sym, p)
                part["net"] += dollars * moves[0]
                part["beta"] += dollars * b * moves[0]
                part["two"] += dollars * (m * moves[0] + c * moves[1])

            carried = factor_moves(day, spy[d], spy0, p, 24 * 60, p, etf_div)
            for sym, n in held.items():
                if mark.get(sym) is None:
                    raise LeftOut(f"{s} {prev}: {sym} has no mark in the record; no figure is given")
                add(n * mark[sym], sym, carried)
            todays = by[s][count:r["fills"]]
            for f in todays:
                n = f["shares"] if f["side"] == "BOT" else -f["shares"]
                t = f["time"]
                minute = int(t[9:11]) * 60 + int(t[12:14]) + int(t[15:17]) / 60
                add(n * f["price"], f["symbol"], factor_moves(day, spy[d], None, t[:8], minute, p, etf_div))
                part["fees"] += f.get("commission") or 0.0
            now, want = held_after(held, todays, splits, p, day), {k: v for k, v in (r["positions"] or {}).items() if v}
            if now != want:
                off = [f"{k} {now.get(k, 0)}, recorded {want.get(k, 0)}" for k in sorted({*now, *want}) if now.get(k) != want.get(k)]
                raise LeftOut(f"{s} {d}: the fills do not lead to the recorded positions ({'; '.join(off[:3])}"
                              f"{'; ...' if off[3:] else ''}); no figure is given")
            bk = stood(r, day, p)                      # for the columns net, beta and chip
            for k in ("net", "beta", "chip"):
                avg[k] += bk[k] if last_book is None else (bk[k] + last_book[k]) / 2
            for k, v in part.items():
                tot[k] += v
            days.append((d, end - nav, dict(part)))
            prev, nav, count, held, mark, spy0, last_book = d, end, r["fills"], r["positions"] or {}, r.get("marks") or {}, spy[d], bk
        return {"from": since, "start": first, "ret": nav - first, "net": tot["net"], "beta": tot["beta"], "two": tot["two"],
                "fees": tot["fees"], "avg": {k: v / len(span) for k, v in avg.items()}, "days": days}

    out = {}
    for s in sorted({s for _, s in rows}):
        try:
            got = one(s)
        except (LeftOut, Exception) as e:              # noqa: BLE001 - what is missing for all (SystemExit) stops the run
            if left is None:
                raise
            left[s] = str(e) if isinstance(e, LeftOut) else f"{s}: {type(e).__name__}: {e}; no figure is given"
            continue
        if got:
            out[s] = got
    return out


def read(path):
    """The rows of a ledger; a last line the loop is still writing (no line end yet) is left out."""
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip() and x.endswith("\n")]


def share_splits(path):
    """The rows of splits.jsonl in ex-date order, each name and ex-date once, the first row (paper.splits)."""
    seen = {}
    for x in (json.loads(x) for x in open(path, encoding="utf-8") if x.strip()):
        ex = str(x["ex_date"]).replace("-", "")
        seen.setdefault((x["symbol"], ex), {**x, "ex_date": ex})
    return sorted(seen.values(), key=lambda x: x["ex_date"])


def units(res, last, etf_div):
    """The line above the table: what vs_ and fees are, and the ETFs' dividends in them. last: the last record's date."""
    iso = lambda d: f"{d[:4]}-{d[4:6]}-{d[6:]}"
    div = "SPY's and SMH's dividends not counted"
    if etf_div:                                        # an ex-day is seen where a daily bar and the 30-minute bars are in
        seen = min(max(d for d in closes(s) if d in bars30(s) and d <= last.replace("-", "")) for s in ("SPY", "SMH"))
        since = min((r["from"] for r in res.values()), default=seen)
        met = [f"{s} {iso(d)}" for s in ("SPY", "SMH") for d in sorted(etf_dividends(s)) if since < d <= seen]
        div = f"SPY's and SMH's dividends counted, ex-days through {iso(seen)} (in the span: {', '.join(met) or 'none'})"
    return ("points of starting cash (for a sleeve already running, of its value at the start), after commissions; "
            f"the market part counted from each fill's own time; {div}")


def main(argv):
    argv = list(argv)

    def option(name, default=None):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default
    etf_div = "--no-etf-dividends" not in argv
    argv = [a for a in argv if a != "--no-etf-dividends"]
    fills, one = option("--fills"), option("--days")
    beside = os.path.join(os.path.dirname(argv[0]), "fills.jsonl")
    fills = fills or (beside if os.path.exists(beside) else "runs/fills.jsonl")
    splits = next((p for p in (os.path.join(os.path.dirname(fills), "splits.jsonl"), "runs/splits.jsonl") if os.path.exists(p)), None)
    daily, left = read(argv[0]), {}
    res = split(daily, read(fills), float(argv[1]), argv[2], argv[3] if len(argv) > 3 else None, etf_div,
                share_splits(splits) if splits else (), left)
    if one:
        if one not in res:
            raise SystemExit(left.get(one, f"{one}: no record in the span"))
        r = res[one]
        print(f"{one}, dollars: day, result, market and chips part, the rest")
        for d, pnl, part in r["days"]:
            print(f"{d} {pnl:+10.2f} {part.get('two', 0.0):+10.2f} {pnl - part.get('two', 0.0):+10.2f}")
        return
    print(units(res, max((r["date"] for r in daily), default=argv[2]), etf_div))
    print("sleeve return net beta chip vs_net vs_beta vs_spy_chips fees")
    for s, r in res.items():
        pc = 100 / r["start"]
        a = r["avg"]
        print(f"{s} {r['ret'] * pc:+.2f}% {a['net']:.2f} {a['beta']:.2f} {a['chip']:.2f} "
              f"{(r['ret'] - r['net']) * pc:+.2f} {(r['ret'] - r['beta']) * pc:+.2f} {(r['ret'] - r['two']) * pc:+.2f} "
              f"{r['fees'] * pc:.2f}")
    for why in left.values():
        print(f"left out: {why}")
    if left:
        raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
