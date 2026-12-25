"""The results of a month's sleeves at their last_day (December 2026: Thu 24 Dec, a 13:00 close). A report: it reads the ledgers,
IBKR's daily closes and the open orders. It sends no order, cancels none and books nothing.

Clayton, Fri 11 Dec 2026: the sleeves are told to close their own positions, as their own job; the framework does not close
for them; and of what a sleeve leaves open: "No, leave them open". So a sleeve's final value is its cash and whatever it still
holds, at the last_day's official close, and nothing that happens after the last_day changes it.

    python month_final.py              # show. The first run, this or --go, reads the closes and the orders on client 11 and
                                       # saves them as closes_<DAY>.json and orders_<DAY>.json in runs/live, which then stay
    python month_final.py --go         # and write final_<month>.json there
    python month_final.py --unsynced   # when no fill sync ran on the last_day after 20:00 ET: go on, and say so in the file

Counted: the sleeve's fills through 20:00 ET of the last_day (a closing order marked outside_hours can fill after the close),
the dividends and splits with an ex-date through that day. Run it once that day's 16:15 record (which books its dividends) and
20:05 fill sync (or 23:50 late pass, which syncs too) have run: IBKR stops serving a day's executions after midnight. A later
run gives the same figures from the saved closes and orders. With none saved, the orders are as they are then (the file says
when), and the close of a name that has split since is refused: IBKR's history is re-based.
"""
import argparse
import collections
import json
import sys
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import paper

ET = paper.ET
WINDOW = 6                     # sessions through last_day in which a sleeve is told the end date (the Researcher's read) when its
                               # entry gives no "end_notice" (live.end_notice_of: sleeves.json, one number per sleeve)
DAY_ENDS = dtime(20, 0)        # ET: the end of after-hours trading
HOW = {
    "first_session": "the first trading session after the sleeve was set up (`start`); its first look was that day",
    "sessions": "trading sessions from first_session through last_day, both counted; for a dropped sleeve through the day it was dropped",
    "final_value": "cash plus the positions still open at last_day's official close: starting cash, every fill at its price through "
                   "20:00 ET that day, commissions, dividends and cash for a fraction of a share in a split (split_cash, when there "
                   "was any: what that cash was over the fraction's cost, in `realized`)",
    "return_pct": "final_value / start_cash - 1, in percent; not annualised",
    "realized": "the result of what was closed, dividends included, commissions off (average cost)",
    "fills": "fills of the sleeve's own orders",
    "closed_itself": "fills of the sleeve's own orders from `from` through last_day that reduced a position: their count and realized "
                     "result (commissions off); and the positions such a fill brought to flat or through it, at a gain or not, each "
                     "by the sum of its own reducing fills from `from` on",
    "left_open": "the positions the sleeve did not close: quantity by name, the value of the longs and of the shorts at the official "
                 "close, gross_x (longs plus shorts over final_value; null when that is not above zero), and their unrealized result there (average cost; closing them "
                 "would cost a commission and the spread, not counted)",
    "orders_left": "the sleeve's orders working at IBKR, or held at the desk, when they were read (orders_read_at): their count by "
                   "type, held_at_desk of them held (the desk sends one only for shares its entry has filled). no_position: those at "
                   "IBKR with no position behind them, a SELL in a symbol the sleeve is not long or a BUY in one it is not short, so a "
                   "fill would open or add to a position. beyond_position: names whose closing orders at IBKR add up to more than the "
                   "position, so filling them all would reverse it. Quantities are the orders' full size. null: they could not be read",
    "dropped": "a sleeve dropped from the lineup before the month's end: when, and the rows booked that day to close its book. Its "
               "value has been cash since",
}


# ------------------------------------------------------------------------------------------------ dates
def now_et():
    return datetime.now(ET)


def live_dir():
    return paper.RUNS / "live"


def orders_path(day):
    return live_dir() / f"orders_{day}.json"


def closes_path(day):
    return live_dir() / f"closes_{day}.json"


def final_path(day):
    return live_dir() / f"final_{datetime.strptime(day, '%Y%m%d'):%B}.json".lower()


def ending(day=None):
    """(DAY, [the sleeves whose last_day it is]): the one last_day in sleeves.json, or `day` (YYYYMMDD) when given."""
    by = collections.defaultdict(list)
    for n, m in paper.sleeves().items():
        if m.get("last_day"):
            by[str(m["last_day"]).replace("-", "")].append(n)
    if day is None:
        if len(by) != 1:
            sys.exit(f"sleeves.json has {len(by)} last_days {sorted(by)}: name one with --day")
        day = next(iter(by))
    if not by.get(day):
        sys.exit(f"no sleeve's last_day is {day}")
    return day, sorted(by[day])


def when(t):
    """IBKR's execution time as ET: an explicit zone as it is, a bare time the Gateway's UTC+8 (paper.et_date)."""
    p = str(t).split()
    z = ZoneInfo(p[2]) if len(p) >= 3 else timezone(timedelta(hours=8))
    return datetime.strptime(p[0] + " " + p[1], "%Y%m%d %H:%M:%S").replace(tzinfo=z).astimezone(ET)


def day_end(day):
    return datetime.combine(datetime.strptime(day, "%Y%m%d").date(), DAY_ENDS, tzinfo=ET)


def sessions(first, last):
    """Trading sessions from `first` through `last` (dates), both counted."""
    import live
    return sum(live.trading_day(first + timedelta(days=k)) for k in range((last - first).days + 1))


def first_session(start):
    """The session of the first look after `start` (ISO): that day's if it was set up before that day's close."""
    import live
    t = datetime.fromisoformat(start).astimezone(ET)
    d = t.date()
    while not live.trading_day(d) or (d == t.date() and t.time() >= dtime(*paper._close(d))):
        d += timedelta(days=1)
    return d


def first_told(day, sessions=WINDOW):
    """YYYYMMDD of the first of the `sessions` sessions through `day`: the day itself when a sleeve is told on it alone."""
    import live
    d, n = datetime.strptime(day, "%Y%m%d").date(), 1
    while n < sessions:
        d -= timedelta(days=1)
        n += live.trading_day(d)
    return f"{d:%Y%m%d}"


# ------------------------------------------------------------------------------------------------ the book at the day's end
def walk(sleeve, day):
    """The sleeve's book through the end of `day`, from its own fills, as paper.book counts it (average cost; commissions off):
    {cash, pos: {symbol: [quantity, average cost]}, rows, split: cash paid for split fractions over cost, dividends,
    commissions, missing: fills without a commission}. rows: [{fill, closed: shares it closed, realized, position: (symbol,
    its number), ends: the fill brought the position to flat or through it}]; a position runs from flat to flat or a flip."""
    cash, pos, rows, number = paper.sleeves()[sleeve]["start_cash"], {}, [], collections.Counter()
    pending, split, com_sum, missing = [r for r in paper.splits() if r["ex_date"] <= day], 0.0, 0.0, 0

    def split_through(d):
        nonlocal cash, split
        while pending and pending[0]["ex_date"] <= d:
            r = pending.pop(0)
            if r["symbol"] in pos:
                q, avg = pos[r["symbol"]]
                n, frac = paper.split_qty(q, r["ratio"])
                avg /= r["ratio"]
                px = r.get("cash_price") or avg
                cash += frac * px
                split += frac * (px - avg)
                pos[r["symbol"]] = [n, avg if n else 0.0]

    for f in paper.fills():
        if f.get("sleeve") != sleeve or when(f["time"]) > day_end(day):
            continue
        split_through(paper.et_date(f["time"]))
        qty = f["shares"] if f["side"] == "BOT" else -f["shares"]
        px, com = f["price"], f.get("commission")
        missing += com is None
        com = com or 0.0
        cash -= qty * px + com
        com_sum += com
        q, avg = pos.get(f["symbol"], [0, 0.0])
        which, real, closed, ends = (f["symbol"], number[f["symbol"]]), -com, 0, False
        if q == 0 or (q > 0) == (qty > 0):
            avg = (q * avg + qty * px) / (q + qty)
        else:
            closed = min(abs(qty), abs(q))
            real += closed * (1 if q > 0 else -1) * (px - avg)
            if abs(qty) > abs(q):
                avg = px
            if abs(qty) >= abs(q):
                ends = True
                number[f["symbol"]] += 1
        pos[f["symbol"]] = [q + qty, avg if q + qty else 0.0]
        rows.append({"fill": f, "closed": closed, "realized": real, "position": which, "ends": ends})
    split_through(day)
    div = sum(r["amount"] for r in paper.read(paper.DIVIDENDS) if r["sleeve"] == sleeve and r["ex_date"] <= day)
    return {"cash": cash + div, "pos": {s: p for s, p in pos.items() if p[0]}, "rows": rows, "split": split, "dividends": div,
            "commissions": com_sum, "missing": missing}


def book_gap(sleeve, day, w):
    """What the walk's cash and paper.book's differ by, the rows after `day` taken off the book; inf when a position differs.
    0 when a name held at the day's end has split since: the book is then in new shares and is not compared."""
    if any(r["ex_date"] > day and r["symbol"] in w["pos"] for r in paper.splits()):
        print(f"  {sleeve}: not compared with the desk's book, a name it held has split since {day}")
        return 0.0
    b, pos, cash = paper.book(sleeve), collections.Counter(), 0.0
    for s, p in b["positions"].items():
        pos[s] += p["quantity"]
    for f in paper.fills():
        if f.get("sleeve") == sleeve and when(f["time"]) > day_end(day):
            q = f["shares"] if f["side"] == "BOT" else -f["shares"]
            cash += q * f["price"] + (f.get("commission") or 0.0)
            pos[f["symbol"]] -= q
    if {s: q for s, q in pos.items() if q} != {s: q for s, (q, _) in w["pos"].items()}:
        return float("inf")
    div = sum(r["amount"] for r in paper.read(paper.DIVIDENDS) if r["sleeve"] == sleeve and r["ex_date"] > day)
    return b["cash"] + cash - div - w["cash"]


# ------------------------------------------------------------------------------------------------ the closes
def official(day, syms):
    """({symbol: the official close of `day`}, {symbol: why not read}): IBKR's daily TRADES bar of regular hours, read on
    client 11 and saved; a close already saved stays. Checked 11 Dec 2026 against a public source: 276 of 277 name-days
    (27 Nov, a half day, and 7-10 Dec) equal to the half cent, the other a cent apart; 20 of 20 read the same evening."""
    p = closes_path(day)
    have = json.loads(p.read_text(encoding="utf-8"))["close"] if p.exists() else {}
    need, bad = [s for s in syms if s not in have], {}
    if need:
        from tws import Gateway
        try:
            with Gateway("trader-research", timeout=60) as gw:
                for s in need:
                    try:
                        since = [f"{r['ratio']:g} on {r['ex_date']}" for r in paper.splits() if r["symbol"] == s and r["ex_date"] > day]
                        if since:
                            raise ValueError(f"split since ({', '.join(since)}), so IBKR's history is re-based: put {day}'s close as it "
                                             f"was into {p.name} by hand")
                        bar = {str(b["date"])[:8]: b["close"] for b in
                               gw.bars(s, duration="1 M", bar_size="1 day", what="TRADES", rth=True)}.get(day)
                        if not bar or bar <= 0:
                            raise ValueError(f"no bar for {day}")
                        have[s] = bar
                    except Exception as e:            # noqa: BLE001 - one symbol never stops the rest
                        bad[s] = f"{type(e).__name__}: {str(e)[:120]}"
        except Exception as e:                    # noqa: BLE001 - no connection, or it dropped: what was read is kept
            bad.update({s: f"{type(e).__name__}: {str(e)[:120]}" for s in need if s not in have and s not in bad})
        if not have:
            return have, bad
        p.write_text(json.dumps({"day": day, "read_at": f"{now_et():%Y-%m-%d %H:%M:%S} ET", "source": "IBKR daily TRADES bar, "
                                 "regular hours", "close": have}, indent=1), encoding="utf-8")
    return have, bad


def orders_left(day, names):
    """{"read_at", "orders": {sleeve: [{ref, symbol, action, quantity, type, tif, held}]}} as first read, or None when IBKR
    could not be read. Every client's open orders, read on client 11 (nothing is sent), and the desk's held exits."""
    p = orders_path(day)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    try:
        from tws import Gateway
        with Gateway("trader-research", timeout=60) as gw:
            rows = [o for o in gw.all_open_orders() if o.get("status") not in paper.DONE]
    except Exception as e:                        # noqa: BLE001 - the results don't depend on it
        print(f"  the open orders were not read: {type(e).__name__}: {str(e)[:150]}")
        return None
    keep = lambda o, held: {"ref": o["ref"], "symbol": o["symbol"], "action": o["action"], "quantity": o["quantity"],
                            "type": o.get("order_type"), "tif": o.get("tif"), "held": held}
    out = {"read_at": f"{now_et():%Y-%m-%d %H:%M:%S} ET",
           "orders": {n: [keep(o, False) for o in rows if paper.sleeve_of(o.get("ref")) == n]
                      + [keep(o, True) for o in paper.held_waiting(n).values()] for n in names}}
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def orders_entry(orders, pos):
    """The sleeve's orders by type, and what a fill of those at IBKR could do beyond closing a position (HOW["orders_left"])."""
    q = lambda o: pos.get(o["symbol"], [0])[0]
    sent = [o for o in orders if not o["held"]]
    closes = lambda o: q(o) * (1 if o["action"] == "SELL" else -1) > 0
    total = collections.Counter()
    for o in sent:
        if closes(o):
            total[(o["symbol"], o["action"], abs(q(o)))] += o["quantity"]
    return {"count": len(orders), "by_type": dict(sorted(collections.Counter(str(o["type"]) for o in orders).items())),
            "held_at_desk": len(orders) - len(sent),
            "no_position": [f"{o['action']} {o['quantity']:g} {o['symbol']} {o['type']}" for o in sent if not closes(o)],
            "beyond_position": [f"{s}: {a} orders for {n:g} against {h:g} held" for (s, a, h), n in sorted(total.items()) if n > h]}


# ------------------------------------------------------------------------------------------------ the results
def result_of(day, name, meta, close, since, left=None):
    """(the sleeve's entry, what it and paper.book differ by)."""
    w = walk(name, day)
    own = lambda x: not str(x["fill"]["exec_id"]).startswith("close-")      # not a row booked to close a dropped sleeve (9 Dec)
    total = lambda xs: round(sum(x["realized"] for x in xs), 2)
    mine = [x for x in w["rows"] if own(x) and x["closed"] and paper.et_date(x["fill"]["time"]) >= since]
    each = collections.Counter()
    for x in mine:
        each[x["position"]] += x["realized"]
    done = [each[x["position"]] for x in mine if x["ends"]]
    value = {sg: sum(q * close[s] for s, (q, _) in w["pos"].items() if q * sg > 0) for sg in (1, -1)}
    unreal = sum(q * (close[s] - avg) for s, (q, avg) in w["pos"].items())
    realized = sum(x["realized"] for x in w["rows"]) + w["split"] + w["dividends"]
    final = w["cash"] + value[1] + value[-1]
    drop = meta.get("dropped")
    d0 = first_session(meta["start"])
    d1 = datetime.fromisoformat(drop["at"]).astimezone(ET).date() if drop else datetime.strptime(day, "%Y%m%d").date()
    out = {"label": meta.get("label"), "model": meta.get("model_held") or meta["model"], "ml_tool": meta.get("ml_tool"),
           "start": meta["start"], "first_session": d0.isoformat(), "sessions": sessions(d0, d1),
           "start_cash": meta["start_cash"], "final_value": round(final, 2), "return_pct": round(100 * (final / meta["start_cash"] - 1), 4),
           "realized": round(realized, 2), "dividends": round(w["dividends"], 2), "commissions": round(w["commissions"], 2),
           "fills": sum(map(own, w["rows"])),
           "closed_itself": {"from": since, "fills": len(mine), "realized": total(mine),
                             "positions_gain": sum(v > 0 for v in done), "positions_not": sum(v <= 0 for v in done)},
           "left_open": {"count": len(w["pos"]), "long_value": round(value[1], 2), "short_value": round(value[-1], 2),
                         "gross_x": round((value[1] - value[-1]) / final, 4) if final > 0 else None,
                         "unrealized": round(unreal, 2), "positions": {s: q for s, (q, _) in sorted(w["pos"].items())}}}
    out["orders_left"] = orders_entry(left["orders"][name], w["pos"]) if left else None
    if abs(w["split"]) > 0.005:
        out["split_cash"] = round(w["split"], 2)
    if drop:
        rows = [x for x in w["rows"] if not own(x)]
        out["dropped"] = {"at": drop["at"], "rows": len(rows), "realized": total(rows)}
    gap = book_gap(name, day, w)
    return out, gap if abs(gap) > 0.01 else final - meta["start_cash"] - realized - unreal


def not_yet(day, unsynced=False):
    """Why the results of `day` can't be taken yet."""
    out, iso = [], f"{day[:4]}-{day[4:6]}-{day[6:]}"
    if now_et() < day_end(day):
        out.append(f"it is {now_et():%a %H:%M} ET: orders marked outside_hours can fill until {DAY_ENDS:%H:%M} ET of {iso}")
    p = live_dir() / "done.json"
    done = [tuple(x) for x in json.loads(p.read_text(encoding="utf-8"))] if p.exists() else []
    if not any((job == "record" and d >= iso) or (job == "refresh" and d > iso) for d, job in done):
        out.append(f"the 16:15 record of {iso} has not run: it books that day's dividends")
    if not unsynced and not any(job in ("sync", "late") and d == iso for d, job in done):     # no later job: after midnight IBKR no
        out.append(f"no fill sync has run on {iso} after 20:00 ET (the 20:05 sync, the 23:50 late pass). Past that midnight: check the "  # longer serves them
                   "account's positions against the books, then --unsynced")
    return out


def look_first(day, since):
    """Log lines a reader should see before trusting the figures: a dividend or split read that failed or was not booked since the
    end date was told, and the last position mismatch on or after the last day."""
    p = live_dir() / "live.log"
    out, mism = [], None
    for x in p.read_text(encoding="utf-8", errors="replace").splitlines() if p.exists() else ():
        d = x[:10].replace("-", "")
        if d >= since and ("dividends failed" in x or "SPLIT SUSPECTED" in x or ("dividends: " in x and ("failed" in x or "not booked" in x))
                           or ("splits: " in x and "failed" in x)):
            out.append(x)
        if d >= day and "POSITION MISMATCH" in x:
            mism = x
    return out + ([mism] if mism else [])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", help="YYYYMMDD; default: the one last_day in sleeves.json")
    ap.add_argument("--go", action="store_true", help="write final_<month>.json")
    ap.add_argument("--unsynced", action="store_true", help="no fill sync ran on the last_day after 20:00 ET: go on and say so")
    a = ap.parse_args(argv)
    day, names = ending(a.day)
    why = not_yet(day, a.unsynced)
    if final_path(day).exists() and (was := json.loads(final_path(day).read_text(encoding="utf-8"))["last_day"]) != day:
        why.append(f"{final_path(day).name} holds the results of {was}: move it first")
    for w in why:
        print("NOT YET:", w)
    if why:
        return 1
    books = {n: walk(n, day) for n in names}
    for n, w in books.items():
        if w["missing"]:
            why.append(f"{n}: {w['missing']} fills without a commission")
    close, bad = official(day, sorted({s for w in books.values() for s in w["pos"]} | {"SPY"}))
    why += [f"no official close for {s}: {w}" for s, w in bad.items()]
    import live
    sl, rows, left = paper.sleeves(), {}, None
    since = {n: first_told(day, live.end_notice_of(sl[n])) for n in names}
    if not why:
        left = orders_left(day, names)
        for n in names:
            rows[n], off = result_of(day, n, sl[n], close, since[n], left)
            if abs(off) > 0.01:
                why.append(f"{n}: the result and the book differ by {off:.2f}")
    for w in why:
        print("NOT WRITTEN:", w)
    if why:
        return 1
    for n, r in rows.items():
        o, c = r["left_open"], r["closed_itself"]
        print(f"{n:18} {r['start_cash']:>9,.0f} -> {r['final_value']:>11,.2f}  {r['return_pct']:>+8.2f}%   since {c['from']} closed itself "
              f"{c['realized']:>+10,.2f}; left open {o['count']} ({'-' if o['gross_x'] is None else format(o['gross_x'], '.2f')}x, {o['unrealized']:+,.2f})"
              + (f"; orders left {r['orders_left']['count']}, {len(r['orders_left']['no_position'])} with no position, "
                 f"{len(r['orders_left']['beyond_position'])} names beyond it" if r["orders_left"] else ""))
    for x in look_first(day, min(first_told(day), *since.values())):         # six sessions at least: a split that was not booked
                                                                             # is logged once, on its ex-date, told or not
        print("  look at this line of the log first:", x[:220])
    if a.go:
        final_path(day).write_text(json.dumps({"last_day": day, "written": paper.now_iso(), "spy_close": close.get("SPY"), "fields": HOW,
                                               "orders_read_at": left["read_at"] if left else None,
                                               "note": "no fill sync ran on last_day after 20:00 ET: a fill since the last sync may be missing"
                                               if a.unsynced else None,
                                               "sleeves": rows}, indent=1), encoding="utf-8")
        print("wrote", final_path(day))
    return 0


if __name__ == "__main__":
    sys.exit(main())
