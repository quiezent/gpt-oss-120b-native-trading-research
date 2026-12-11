"""Pre-market prices at a look before the 09:30 open (Week 8; Clayton, 26 Nov 2026, to Trader Training: both platform
upgrades "for Monday"). Facts only, each price with its trade time: IBKR's delayed quote, whose last trade and its time
(last_time, UTC) run about 15 minutes behind (the TWS Gateway Owner, 26 Nov: from about 04:15 ET for names that trade
before the open; before that a delayed quote shows only the last close; thin names may have no trade at 09:00).

Per sleeve, sleeves.json "premarket": true (live.premarket_of): a block after the positions table and one line after the
date line, at looks before 09:30 only. The words are the Trading Model Researcher's (runs/ml/research/week8_prep/
WORDS_DRAFT.md item 2): final as drafted (its message of Sun 29 Nov 12:16 ET).

The futures (ES, NQ) are quoted by contract dict (the Owner's README "Quotes", e11a33c), front quarterly month, and their
change is from their own prior close as IBKR reports it (the quote's close field). Plain snapshots, as the loop's in-session
quotes: with mark=True a row can come back with only the mark (NQ did three times on 27 Nov; the Owner's README "Quotes")."""
from datetime import date, datetime, time as dtime, timedelta, timezone
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
INDEX = ("SPY", "QQQ", "SMH")
FUTURES = (("ES", "S&P 500 futures"), ("NQ", "Nasdaq 100 futures"))
CHUNK = 80                 # under IBKR's 100 market data lines, as the loop's own snapshots (90)
ROLL_DAYS = 8              # roll to the next quarter this many days before the third Friday (Dec 2026 expires Fri 18 Dec)
OPEN = dtime(9, 30)
# A last trade counts as pre-market from 20:00:00 ET on the previous calendar day (the Trading Model Researcher, Mon 7 Dec
# 2026). Through 6 Dec this was 04:00 today; since then IBKR's extended session starts at 21:00 ET the evening before (the
# TWS Gateway Owner, 7 Dec, README "Bars" af3c80f), and Monday 7 Dec's 09:00 look printed "no pre-market trade" for HUM
# (02:11), VIG (01:09) and LDOS (Sun 21:00), each with a trade in that window: false. 20:00 is the end of IBKR's after-hours.
EVE = dtime(20, 0)


def window_start(today):
    """The first moment a last trade counts as pre-market for `today`: 20:00:00 ET on the previous calendar day."""
    return datetime.combine(today - timedelta(days=1), EVE, tzinfo=ET)


def when(t, today):
    """A trade time as printed: HH:MM for a trade dated today, whatever its hour; for an earlier day the form check_orders
    uses for an earlier-day trade (checks._quote_price), "Sun 6 Dec 21:00" (the Researcher, 7 Dec: never a bare time
    for another day's trade, no "yesterday", no bare weekday)."""
    return f"{t:%H:%M}" if t.date() == today else f"{t:%a} {t.day} {t:%b} {t:%H:%M}"


# The Researcher's words (WORDS_DRAFT.md item 2, final on 29 Nov), with one change the build makes true: every price carries
# its own trade time (the index line's draft gave a time on SPY only).
BLOCK_HEAD = "Pre-market, delayed about 15 minutes (last trade, its time ET, change from the last close): "
NO_TRADE = "{sym} no pre-market trade"                 # the quote's last trade is before window_start (20:00 ET the day before)
NO_QUOTE = "{sym} no pre-market quote"                 # the quote errored, timed out with no price, or came back empty
NO_LAST = "{sym} no last trade in its quote"            # read, no last, both a bid and an ask (the Researcher, 2 Dec 2026)
VALUE = "At these prices your sleeve is about {value} ({pct} from its value at the last close)"
NONE_ONE = "; 1 position has no pre-market price here and is counted at the price in your positions table."
NONE_MANY = "; {n} positions have no pre-market price here and are counted at the price in your positions table."
INDEX_HEAD = "Before the open (delayed): "
INDEX_REF = "from the last close"
FUT_REF = "from their prior close as IBKR reports it"


def third_friday(y, m):
    d = date(y, m, 1)
    d += timedelta(days=(4 - d.weekday()) % 7)        # the first Friday
    return d + timedelta(days=14)


def front_month(today):
    """'YYYYMM' of the quarterly future to quote on `today`: the first of Mar/Jun/Sep/Dec whose third Friday is more than
    ROLL_DAYS days away (so Dec 2026 until Thu 10 Dec, then Mar 2027)."""
    y, m = today.year, today.month
    for _ in range(6):
        q = ((m - 1) // 3 + 1) * 3                     # this quarter's month
        if q > 12:
            y, q = y + 1, q - 12
        if third_friday(y, q) - today > timedelta(days=ROLL_DAYS):
            return f"{y}{q:02d}"
        m = q + 1
        if m > 12:
            y, m = y + 1, 1
    raise ValueError(f"no front month for {today}")


def fut_key(sym):
    """The key of a future's row in fetch's result, never a stock symbol (ES is also Eversource's ticker; review)."""
    return "fut:" + sym


def future_contract(sym, today):
    return {"symbol": sym, "secType": "FUT", "exchange": "CME", "lastTradeDateOrContractMonth": front_month(today)}


def fetch(gw, symbols, today, futures=True):
    """{key: quote row} for `symbols` (snapshots, in chunks of CHUNK) and, with futures, fut_key("ES") and fut_key("NQ").
    Never raises: a failed chunk gives its keys {"error": ...}."""
    out = {}
    syms = sorted({str(s).upper() for s in symbols if s})
    for i in range(0, len(syms), CHUNK):
        part = syms[i:i + CHUNK]
        try:
            for s, r in zip(part, gw.quotes(part)):
                out[s] = r
        except Exception as e:                          # noqa: BLE001
            for s in part:
                out[s] = {"error": f"{type(e).__name__}: {str(e)[:80]}"}
    if futures:
        month = front_month(today)
        try:
            for (f, _), r in zip(FUTURES, gw.quotes([future_contract(f, today) for f, _ in FUTURES])):
                out[fut_key(f)] = {**r, "contract": month}
        except Exception as e:                          # noqa: BLE001
            for f, _ in FUTURES:
                out[fut_key(f)] = {"error": f"{type(e).__name__}: {str(e)[:80]}", "contract": month}
    return out


def trade_time(row):
    """The row's last trade time in ET (last_time is UTC, '%Y-%m-%dT%H:%M:%SZ'), or None."""
    t = (row or {}).get("last_time")
    try:
        return datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).astimezone(ET) if t else None
    except (TypeError, ValueError):
        return None


def status(row, today):
    """("trade", price, time ET) for a last trade from 20:00 ET on the previous calendar day (window_start) and before
    09:30 ET today; ("none",) when the quote's last trade is from before window_start (no pre-market trade);
    ("no_last",) when the row was read with no last but both a
    bid and an ask (2 Dec: through then it printed "no pre-market quote", false beside a live bid and ask); ("unknown",)
    when the row errored, came back empty or timed out with no price, has no trade time, or a trade time this rule cannot
    place (review: an unread quote is never "no trade"). A timed-out row with a price is read as any other (2 Dec)."""
    pos = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0
    if not row or row.get("error"):
        return ("unknown",)
    if row.get("timed_out") and not pos(row.get("last")):       # the read may have stopped before a last came
        return ("unknown",)
    if not pos(row.get("last")) and pos(row.get("bid")) and pos(row.get("ask")):
        return ("no_last",)
    px, t = row.get("last"), trade_time(row)
    if not isinstance(px, (int, float)) or isinstance(px, bool) or px <= 0 or t is None:
        return ("unknown",)
    start, open_ = window_start(today), datetime.combine(today, OPEN, tzinfo=ET)
    if start <= t < open_:
        return ("trade", float(px), t)
    if t < start:
        return ("none",)
    return ("unknown",)


def trade_today(row, today):
    """(price, time ET) of the row's last trade if it is pre-market for `today` (from window_start, 20:00 ET on the
    previous calendar day, to before 09:30 ET today); else None. The name is kept; the trade may be dated the day before."""
    if not row or row.get("error"):
        return None
    px, t = row.get("last"), trade_time(row)
    if not isinstance(px, (int, float)) or isinstance(px, bool) or px <= 0 or t is None:
        return None
    if not (window_start(today) <= t < datetime.combine(today, OPEN, tzinfo=ET)):
        return None
    return float(px), t


def _pct(x):
    return f"{100 * x:+.1f}%"


def block(positions, cash, value_close, rows, today):
    """(text, record) for the block after the positions table. positions: [{"symbol", "quantity", "ref", "at_cost"}] with
    ref the price the state valued the position at (its last close, or its average cost when at_cost: then no change is
    printed, as it would not be from the last close); cash and value_close as the state has them. "" when the sleeve holds
    nothing, or when no held name's quote could be read (a failed fetch prints nothing rather than a false "no trade")."""
    if not positions:
        return "", {}
    items, value, none_n, unknown_n, rec = [], float(cash), 0, 0, {}
    for p in positions:
        s, q, ref = p["symbol"], float(p["quantity"]), p.get("ref")
        st_ = status(rows.get(s), today)
        if st_[0] == "trade":
            _, px, t = st_
            items.append(f"{s} {px:.2f} at {when(t, today)}"
                         + (f", {_pct(px / ref - 1)}" if ref and not p.get("at_cost") else ""))
            value += q * px
            rec[s] = {"price": px, "time": t.strftime("%H:%M"), "ref": ref, "at_cost": bool(p.get("at_cost"))}
            if t.date() != today:
                rec[s]["date"] = t.strftime("%Y-%m-%d")      # 7 Dec: a trade from the evening before
        else:
            items.append((NO_TRADE if st_[0] == "none" else NO_LAST if st_[0] == "no_last" else NO_QUOTE).format(sym=s))
            none_n += 1
            unknown_n += st_[0] == "unknown"
            value += q * float(ref or 0.0)
            rec[s] = {"price": None, "ref": ref, "status": st_[0]}
        r = rows.get(s) or {}
        rec[s].update({k: r.get(k) for k in ("last", "last_time", "mark", "close", "bid", "ask", "error", "timed_out")
                       if r.get(k) is not None})
    if unknown_n == len(positions):
        return "", {"unavailable": True, "names": rec}
    text = BLOCK_HEAD + "; ".join(items) + ". "
    pct = _pct(value / value_close - 1) if value_close and value_close > 0 else "n/a"
    text += VALUE.format(value=f"${round(value, -2):,.0f}", pct=pct)
    text += (NONE_ONE if none_n == 1 else NONE_MANY.format(n=none_n) if none_n else ".")
    return text, {"value": round(value, 2), "value_close": value_close, "no_trade": none_n, "unknown": unknown_n,
                  "names": rec}


def index_line(rows, today):
    """(text, record) for the line after the date line: SPY, QQQ and SMH from their last close (IBKR's close field), each
    with its trade time; ES and NQ from their own prior close as IBKR reports it. "" when none has a trade today."""
    parts, rec = [], {}
    for s in INDEX:
        r, tr = rows.get(s) or {}, trade_today(rows.get(s), today)
        c = r.get("close")
        if tr and isinstance(c, (int, float)) and c > 0:
            parts.append(f"{s} {_pct(tr[0] / c - 1)} {INDEX_REF} (last trade {when(tr[1], today)} ET)")
            rec[s] = {"price": tr[0], "time": tr[1].strftime("%H:%M"), "close": c}
            if tr[1].date() != today:
                rec[s]["date"] = tr[1].strftime("%Y-%m-%d")
    futs = []
    for f, name in FUTURES:
        r = rows.get(fut_key(f)) or {}
        px, t, c = r.get("last"), trade_time(r), r.get("close")
        if (isinstance(px, (int, float)) and px > 0 and isinstance(c, (int, float)) and c > 0 and t is not None
                and t.date() == today):
            futs.append(f"{name} ({f}) {_pct(px / c - 1)} (last trade {t:%H:%M} ET)")
            rec[f] = {"price": px, "time": t.strftime("%H:%M"), "close": c, "contract": r.get("contract")}
    if futs:
        parts.append(" and ".join(futs) + " " + FUT_REF)
    return (INDEX_HEAD + "; ".join(parts) + "." if parts else ""), rec
