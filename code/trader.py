"""The trader: one decision per trading day, the same code in simulation and on the paper account.

Before each session the model sees its sleeve (cash, positions, open orders, what happened since its
last decision) and a market table built from daily bars through the previous close, and answers with
exactly one `submit` call: orders to place and order refs to cancel. Software places exactly what it
writes. SimWorld runs it on sim.Market; PaperWorld runs it on a sleeve of the IBKR paper account.
"""

import json
import math
import re
import sys
import time as _time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

import bars as barsmod
import close_only as co
import sim
import tools

ROOT = Path(__file__).resolve().parent
UNIVERSE_FILE = ROOT / "lists" / "universe523.txt"   # today's S&P members that were added by 2024-10-14 (survivor-biased) + ETFs, no leveraged/inverse/volatility ETFs
FIXED = ["SPY", "QQQ", "IWM", "DIA", "TLT", "GLD", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB", "XLRE", "XLC"]
TABLE_ROWS = 80
TYPES = ["MKT", "MOO", "LMT", "STP", "STP LMT", "TRAIL", "MOC", "LOC"]
CALL, RET = 200012, 200002

SYSTEM = """You manage a ${size:,} sleeve of an Interactive Brokers paper account that trades US stocks and ETFs. You decide everything: what to buy or sell short, how many shares, which order types and prices, and when to exit. Your orders go to the broker exactly as you write them; nobody reviews or changes them.

Each trading day before the open you see your sleeve and a market table built from daily bars through the previous close, and you answer with one submit call. Orders you place work from that day's open. DAY orders expire at the close; GTC orders work until they fill or you cancel them. To do nothing, submit empty lists.

How you are judged: the costed growth of the sleeve over rolling 10-session periods, compared with holding the same market exposure in SPY. Idle cash gives up the market's expected return, concentrated or very volatile books are charged for their risk, and commissions ($0.005 a share, minimum $1 an order) and slippage count. Missing an opportunity is as much an error as a bad trade.

Order types: MKT (at the open), MOO (in the opening auction), LMT (needs limit), STP (stop; needs stop), STP LMT (needs stop and limit), TRAIL (trailing stop; needs trail_percent), MOC and LOC (at the close; LOC needs limit). Short selling is allowed. Gross exposure may not exceed 2x the sleeve.

Market table columns: close = last close; r1, r5, r20, r60 = % change over 1, 5, 20 and 60 sessions; vol = daily volatility % over 20 sessions; off_hi = % below the 60-session high; beta = 60-session beta to SPY (a stock's is shrunk one third toward 1; an ETF's is not). Any symbol in the universe can be traded, not only those shown."""

# Live trading: a look every trading hour (and one before the open), with research tools.
SYSTEM_LIVE = """You manage a ${size:,} sleeve of an Interactive Brokers paper account that trades US stocks and ETFs. You decide everything: what to buy or sell short, how many shares, which order types and prices, and when to exit. Your orders go to the broker as you write them, with only the fields their order type uses; no person reviews or changes them, and a close_only order is handled as submit's description says.

You get a look every 30 minutes, from 09:00 ET (before the 09:30 open) to 15:30 ET. Each look shows your sleeve and a market table built from daily bars through the previous close; during the session the table also has delayed (about 15 minutes) last prices. Before deciding you may research with the tools you are given (quotes, price history and, where available, news and market scanners), then you call submit exactly once. Orders work from the moment you submit them (from the open, if you submit before it). DAY orders expire at the close; GTC orders work until they fill or you cancel them. To do nothing, submit empty lists.

Your target pace: about +{goal_pct}% a week, the pace of +200% a year. The sleeve is judged on its realized, costed results over days to months (after commissions of $0.005 a share, minimum $1 an order, and slippage), against holding cash and against holding SPY over the same time. Missing an opportunity is as much an error as a bad trade.

Order types: MKT (market), MOO (opening auction; only before the open: IBKR has cancelled every MOO a sleeve sent during the session, and none waited for the next day's open), LMT (needs limit), STP (stop; needs stop), STP LMT (needs stop and limit), TRAIL (trailing stop; needs trail_percent), MOC and LOC (at the close; LOC needs limit). The desk sends an order's limit only for LMT, STP LMT and LOC, and its stop only for STP and STP LMT; a limit or stop written on any other type, MOO and TRAIL included, is not sent with the order. Short selling is allowed. Gross exposure may not exceed 2x the sleeve.

Market table columns: close = last close; r1, r5, r20, r60 = % change over 1, 5, 20 and 60 sessions; vol = daily volatility % over 20 sessions; off_hi = % below the 60-session high; beta = 60-session beta to SPY (a stock's is shrunk one third toward 1; an ETF's is not); last and today (during the session) = delayed last price and its % change from the previous close. The table lists the index and sector ETFs, then the stocks with the most dollars traded, so it leans toward large technology companies; that is a ranking by trading volume, not a recommendation. Every sector is open to you, and any US stock or ETF can be traded, not only those shown.

How to decide: research first, then act.
1. Read today's market news (tape) and look at your positions.
2. Form your own hypothesis: what should move, in which direction, and why (for example a news event, an economic release, a rotation between sectors, a trend, or a price that looks wrong).
3. Test it with the scanner: choose the scan and, if useful, the industry that would find stocks fitting your hypothesis. Don't just take the top of the gainers list.
4. Check every candidate with news and quote; use stats for its volatility (to size the trade) and, before a short, whether shares can be borrowed; bars if the trend matters. Do not trade a symbol you have not checked in this look.
5. Call submit once. Each look starts fresh: only your sleeve, your open orders and the notes you write in submit carry over to the next look, so write down your thesis, plan and exit levels there."""

# Week 7 text (Mon 23 Nov 2026; the Trading Model Researcher's decisions of 20 Nov). The schedule sentence is built from
# the sleeve's cadence (15 or 30 minutes; sleeves.json "cadence") and the day's close (13:00 on a half day), so it is true
# on 27 Nov and for a 15-minute sleeve; a 30-minute sleeve on a full day reads SCHEDULE exactly as before. NEXT_LOOK (the
# Researcher's W1 sentence) follows it, and the range line (book_range) follows the open orders, each on a sleeve whose
# sleeves.json has "next_look": true / "range_line": true (text B, not a Claude sleeve; live.next_look_of, range_line_of).
SCHEDULE = "You get a look every 30 minutes, from 09:00 ET (before the 09:30 open) to 15:30 ET."
# Week 8 words: the Trading Model Researcher's final strings (its message of Sun 29 Nov 12:16 ET: LAST_LOOK_REST, WEEKEND_STEP
# and tools.OUTSIDE_DESC changed; the rest final as drafted). Each is behind a per-sleeve sleeves.json switch, off by default.
PREOPEN = "Orders you submit now work from the 09:30 open."     # live.py's pre-open date line, as it reads today
PREOPEN_OH = "Orders you submit now work from the 09:30 open; a LMT order marked outside_hours works at once."
DELAYED = "prices are delayed about 15 minutes."               # in live.py's in-session date line
OH_ANCHOR = "(at the close; LOC needs limit)."                 # the order-types sentence of the system text
OH_CLAUSE = "A LMT order may also be marked outside_hours to work before the open and after the close."
# act's note for a close_only LMT or stop not sent outside the session (co.outside_hours): the Trading Model Researcher's
# words of 5 Dec 2026. It gives the rule's own arithmetic, not a description of what is counted: room = max(0, |h| - c),
# co.room's figure for this order's groups beside the same legs (c is co.fits' count), and q the order's size; q > room.
CO_OUT_NOTE = ("and outside the {hours} ET session the close_only orders counted with it leave room for {room} of its {q} "
               "shares, ")
LAST_LOOK_FIRST = {"night": "This is your last look today.",
                   "weekend": "This is your last look today and the last before the weekend.",
                   "holiday": "This is your last look today and the last before a market holiday.",
                   "weekend and holiday": "This is your last look today and the last before the weekend and a market "
                                          "holiday."}
LAST_LOOK_REST = "After today's {close} ET close the regular session is closed until {next} 09:30 ET ({span}){next_look}."
LAST_LOOK_NEXT = "; your next look is at 09:00 ET that day"   # left off on a sleeve's last day (sleeves.json "last_day")
WEEKEND_WHAT = {"weekend": "the weekend", "holiday": "a market holiday",
                "weekend and holiday": "the weekend and a market holiday"}
WEEKEND_STEP = "this is your last look before {what}: decide the book you carry through the {span} the regular session is closed"
# December's end. Clayton, 30 Nov 2026: the sleeves are told "Thu 17 to Thu 24 Dec", "so the sleeve can prepare their trading
# strategy to close their positions for profit"; 11 Dec: "I asked the trading sleeve models to close their position", in the
# prompt, as the 3.0x limit is, not by software; and of what a sleeve leaves open: "No, leave them open".
# Clayton, 12 Dec, on the Researcher's draft: "Add take profit. The sleeve model needs to know its objective is to take profit
# and it has 5 working days to maximize the take profit window."
# END_TEXT: the Trading Model Researcher's final words of 12 Dec, one constant, its own system-text paragraph after the
# exposure-limit paragraph on the days live.end_told gives. Filled from the calendar and the sleeve's last_day: {day} "Thu 24
# Dec 2026"; {window} the told sessions before it, {last} that day itself, half or whole (end_text); {look} and {close} the
# sleeve's own last look that day and that day's close (24 Dec is a half day: 12:30 and 13:00, where the schedule sentence of
# 17-23 Dec says 15:30). The same on every told day.
END_TEXT = ("This sleeve runs until {day}, and your objective in the sessions that remain is to take profit. Its window for "
            "that is {window}{last}. Close its positions yourself by its last look that day, at {look} ET (the market "
            "closes at {close} ET that day): they are not closed for you, on that day or after, and your open orders are not "
            "cancelled because the sleeve has ended. Its final value is its cash plus any position it still holds, priced at "
            "that day's official close; fills in that day's after-hours trading count.")
COUNT_WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
LAST_DAY_LINE = "Today is this sleeve's last day."      # after the date line's day sentence at every look of last_day
# last_day's last look, in place of LAST_LOOK_FIRST's sentence, on every sleeve (last_look_line or not). The standing sentences
# that name a next look (the exposure limit's refusal, the notes') stay as they are: the Researcher's decision of 12 Dec.
LAST_LOOK_FINAL = "This is this sleeve's last look: no later look reports what becomes of the orders you submit now."
STEP5 = "(5) call submit, with notes for your next look."
STEP5_FINAL = "(5) call submit."      # a sleeve's last look of its last_day (the Researcher, 10 Dec): no next look
SYSTEM_BLOCKS = {}     # sleeves.json "system_block": a key here; the Researcher's words, after the exposure-limit paragraph
NEXT_LOOK = ("After the last look of a day, the next look is at 09:00 ET on the next trading day. If a price opens beyond a "
             "stop price, a STP or TRAIL order fills at the next traded price, not at its stop price; a STP LMT fills only at "
             "its limit or better, or not at all.")
CADENCES = (15, 30)


def end_text(last_day, close, before, cadence=30):
    """END_TEXT for a sleeve whose last_day is `last_day` (a date) that closes at `close` (a datetime.time), told on the sessions
    `before` it (dates, in order: live.told_before; none when it is told on last_day alone) and on last_day. Its last look is
    `cadence` minutes before the close, as schedule_clause has it; a close before 16:00 is a half session."""
    look = datetime.combine(last_day, close) - timedelta(minutes=cadence)
    short = lambda d: f"{d:%a} {d.day} {d:%b}"
    return END_TEXT.format(
        day=f"{short(last_day)} {last_day.year}", look=f"{look:%H:%M}", close=f"{close:%H:%M}",
        window=(f"the {COUNT_WORDS[len(before)]} sessions from {short(before[0])} to {short(before[-1])} and " if len(before) > 1
                else f"the session of {short(before[0])} and " if before else ""),
        last=f"the {'half ' if f'{close:%H:%M}' < '16:00' else ''}session of {short(last_day)}")


def schedule_clause(cadence=30, close=None):
    """SCHEDULE for a sleeve looking every `cadence` minutes on a day that closes at `close` (a datetime.time; None is
    16:00): its last look is `cadence` minutes before the close (live.py skips a look at or after it)."""
    if cadence not in CADENCES:
        raise ValueError(f"cadence {cadence!r}: one of {CADENCES}")
    c = close or datetime.strptime("16:00", "%H:%M").time()
    last = datetime.combine(date(2000, 1, 3), c) - timedelta(minutes=cadence)
    return SCHEDULE.replace("every 30 minutes", f"every {cadence} minutes").replace("to 15:30 ET", f"to {last:%H:%M} ET")


# The exit facts (Clayton, Sat 12 Dec 2026, on five desk changes for the sleeves' profit taking: "Yes, build these five for
# Wednesday"; the audit behind them: runs/analysis/profit_exits_20261212). What a sleeve reads about its own book when it
# decides an exit, each a figure the desk already had: the unit and the percent of cost of each open gain (gpt-oss read the
# bare dollars as a percent in about 100 of December's 1,214 looks), the current stop of a TRAIL (in the state dict, never
# printed) and the result so far. Facts only: no ranking, no remedy. live.py sets PaperWorld.EXIT_FACTS on every sleeve;
# False, the default, is the text as before, for replays and the simulator. The words are the Trading Model Researcher's
# final ones (Sat 12 Dec), with its rules for when each stays out: "% of avg_cost", since a SHORT's cost is its sale price;
# a TRAIL's stop as the broker reported it, true for a held one too ("-"); the three figures of the result always add.
POSITIONS_HEAD = "Positions (sym side shares avg_cost {last} unrealized$ (% of avg_cost) days_held):"
TRAIL_LINE = ("  (For a TRAIL, stop is its stop price as the broker reported it at this look's read of your orders, - when it "
              "reported none; trail% is its distance in percent.)")
RESULT_LINE = ("Of that {diff}: {real} realized (closed trades and dividends, after {comm} of commissions on {n}) and {open} "
               "unrealized on open positions.")


GOAL_PCT = 2.14   # Clayton, 17 Oct 2026: +200% a year (CAGR), so 3 ** (1/52) - 1 = 2.14% a week; each week runs Monday to Friday


def goal_date(today):
    """The week's last session: its Friday."""
    return today + timedelta(days=4 - today.weekday()) if today.weekday() <= 4 else today


KELLY = """Sizing by the Kelly rule: size each position from your edge and its risk, not from conviction alone. If you expect a position to earn mu over the time you plan to hold it (after costs), and its typical move over that time is sigma, the fraction of the sleeve that grows it fastest is about mu / sigma^2. The market table's vol is a daily figure: multiply it by the square root of the sessions you plan to hold. The stats tool's hist_vol and implied_vol are annualized: divide them by about 16 (the square root of 252) for a daily figure. For example, +0.2% expected over 5 sessions with a 5-session sigma of 5% gives 0.002/0.0025 = 0.8x the sleeve, and +0.4% gives 1.6x: a small error in mu is a large error in size. Betting more than twice the Kelly fraction loses money even when the edge is real, and half of it keeps about three quarters of the growth at half the risk. So:
- No edge, no position: if you can't say why mu is above zero after costs, the Kelly size is zero.
- Use a quarter to a half of the Kelly fraction, because your mu is an estimate.
- The sleeve's limits (2x gross, and the single-shock limit if your state shows one) cap the Kelly size too.
- Positions that move together are one bet: size a group of similar names (several chip stocks, or a sector ETF and its members) as one position, from the group's sigma.
- What you hold overnight carries the gap too: the table's vol is close to close, so it already includes gaps, but a stop doesn't limit a gap, so don't shrink sigma for a stop on a position you hold overnight.
- For each new position, write mu, sigma and the fraction you chose in your notes."""
PACE_END = "Missing an opportunity is as much an error as a bad trade.\n\nOrder types:"
KELLY_LIMITS = "- The sleeve's limits (2x gross, and the single-shock limit if your state shows one) cap the Kelly size too.\n"
# The gross-exposure term as the system prompt states it, and what replaces it for a sleeve with no software limit
# ("max_gross": null in sleeves.json; Clayton, 14 Nov 2026: "I prefer less intervention from the software framework or a
# hard limit unless IBKR restricts it").
GROSS_RULE = "Gross exposure may not exceed 2x the sleeve."
NO_GROSS_RULE = ("Software sets no limit on your exposure: IBKR's own margin rules apply, to the whole paper account that your "
                 "sleeve is part of, and an order IBKR refuses is reported at your next look.")


S1_NEWS, S1_NONE = "1. Read today's market news (tape) and look at your positions.", "1. Look at your positions and the market table."
S3_SCAN = "3. Test it with the scanner: choose the scan and, if useful, the industry that would find stocks fitting your hypothesis."
S3_ML = ("3. Test it with the scanner and the forecast tool (machine-learning forecasts; its description gives each model's "
         "out-of-sample track record, so weigh it accordingly): choose the scan and, if useful, the industry that would find "
         "stocks fitting your hypothesis.")
S4_NEWS, S4_NONE = "4. Check every candidate with news and quote;", "4. Check every candidate with quote;"
# ML4 (15 Nov 2026): its description gives one accuracy line a column and the full record only on request
# (forecast(track_record=true)), so S3_ML's "its description gives each model's out-of-sample track record" would be false
# for a sleeve on it. S3_ML itself is what ML2's and ML3's sleeves read and is in ML2's manifest: it does not change.
S3_ML4 = ("3. Test it with the scanner and the forecast tool (machine-learning forecasts): choose the scan and, if useful, the "
          "industry that would find stocks fitting your hypothesis.")
S3_BY_TOOL = {"ML4": S3_ML4, "ML5": S3_ML4}   # a sleeve's ml_tool -> its step 3; any other version reads S3_ML (ML5: ML4's)


def live_system(size, today, ml=False, news=True, kelly=False, max_gross=2.0, ml_tool=None, own_limit=None, cadence=30,
                close=None, next_look=False, outside_hours=False, block=None, end=None):
    """SYSTEM_LIVE for a sleeve of this size, with the target pace (Clayton, 24 Oct: a pace, not a weekly dollar goal
    with a deadline). ml: the sleeve has the forecast tool; news=False: the training simulator, which has no news;
    kelly: the Kelly sizing paragraph after the pace (Clayton, 9 Nov: "a kelly improved prompt"; sleeves.json
    "kelly_prompt"). It is guidance the model may weigh; nothing enforces it. max_gross: the sleeve's gross-exposure
    term (max_gross_of): 2.0 is the text as it always was, another number changes the figure, None says there is no
    software limit. ml_tool: the sleeve's forecast tool version (sleeves.json "ml_tool"); only ML4 changes step 3
    (S3_ML4), every other value reads S3_ML as before. own_limit: the sleeve's own exposure limit (own_limit_of; only with
    max_gross None): its term (own_limit.term) in place of NO_GROSS_RULE; None, the default, is the text as before.
    cadence and close (Week 7): the schedule sentence for the sleeve's cadence and the day's close (schedule_clause); 30
    and None are the text as before. next_look: NEXT_LOOK after it. outside_hours (Week 8): OH_CLAUSE in the order-types
    sentence; block (Week 8): a paragraph after the exposure-limit paragraph (SYSTEM_BLOCKS). end (December's end):
    end_text's paragraph, straight after the exposure-limit paragraph and before a block."""
    text = SYSTEM_LIVE
    assert text.count(SCHEDULE) == 1
    text = text.replace(SCHEDULE, schedule_clause(cadence, close) + (" " + NEXT_LOOK if next_look else ""))
    if kelly:
        assert text.count(PACE_END) == 1
        text = text.replace(PACE_END, PACE_END.replace("\n\nOrder types:", "\n\n" + KELLY + "\n\nOrder types:"))
    if max_gross != 2.0:
        assert text.count(GROSS_RULE) == 1
        text = text.replace(GROSS_RULE, NO_GROSS_RULE if max_gross is None
                            else GROSS_RULE.replace("2x", f"{max_gross:g}x"))
        if kelly:                           # the Kelly paragraph names the 2x limit too
            assert text.count(KELLY_LIMITS) == 1
            text = text.replace(KELLY_LIMITS, "" if max_gross is None
                                else KELLY_LIMITS.replace("2x", f"{max_gross:g}x"))
    if max_gross is None and own_limit:     # 18 Nov 2026 (Clayton: "Yes, text only"): the sleeve's own limit, told, not enforced
        import own_limit as _ol
        assert text.count(NO_GROSS_RULE) == 1
        text = text.replace(NO_GROSS_RULE, _ol.term(own_limit))
    if outside_hours:
        assert text.count(OH_ANCHOR) == 1
        text = text.replace(OH_ANCHOR, OH_ANCHOR + " " + OH_CLAUSE)
    if block or end:                        # after the exposure-limit paragraph, whichever form it has: end, then block
        if max_gross is None and own_limit:
            import own_limit as _ol
            lim = _ol.term(own_limit)
        else:
            lim = NO_GROSS_RULE if max_gross is None else GROSS_RULE.replace("2x", f"{max_gross:g}x")
        assert text.count(lim) == 1
        text = text.replace(lim, lim + "".join("\n\n" + x.strip() for x in (end, block) if x))
    if ml:
        assert text.count(S3_SCAN) == 1
        text = text.replace(S3_SCAN, S3_BY_TOOL.get(ml_tool, S3_ML))
    if not news:
        text = text.replace(S1_NEWS, S1_NONE).replace(S4_NEWS, S4_NONE)
    return text.replace("${size:,}", f"${size:,.0f}").replace("{goal_pct}", f"{GOAL_PCT:g}")


def goal_line(size, value, sessions_left=None, today=None):
    """The sleeve against its start: no dollar target, gap or deadline (Clayton, 24 Oct; week 2 sized from the gap),
    and the weekly reset stated as a fact (Clayton, 24 Oct: positions are still flattened every Monday).
    sessions_left is kept for callers and unused; today (a date or ISO string) dates the next reset."""
    line = f"Sleeve now {fmt_money(value)} ({100 * (value / size - 1):+.1f}% since its {fmt_money(size)} start)."
    if today is not None:
        t = date.fromisoformat(str(today)[:10]) if not isinstance(today, date) else today
        nxt = t + timedelta(days=7 - t.weekday())
        line += (f" All positions are closed at market at the open on Monday {nxt.day} {nxt:%B}, and the sleeve "
                 f"restarts at {fmt_money(size)}.")
    return line


def whole_dollars(x):
    """+$4,869 or -$1,108, to the dollar; the sign is x's own (-$0 for -0.4, as its percent is then signed too)."""
    return f"{'-' if x < 0 else '+'}${abs(x):,.0f}"


def result_line(size, st, log=None):
    """The exit facts' result line, after goal_line's sentence: the sleeve's gain since its start as realized (the ledger's:
    closed trades and dividends, less every commission) and unrealized on its open positions. The gain and the unrealized
    part are rounded to the dollar and the realized part is their difference, so the three add; it is left out, and logged,
    where the ledger's own realized figure is not within $1 of that (something else moved the value). None before the first
    fill, and for a state without the figures (older records)."""
    r = st.get("result")
    if not isinstance(r, dict) or not r.get("orders"):
        return None
    if any(p.get("at_cost") for p in st["positions"]):      # a position with no price: its gain is unknown, not zero
        (log or (lambda m: None))("result line left out: a position has no price")
        return None
    diff, opened, n = round(st["value"] - size), round(sum(p["unrealized"] for p in st["positions"])), r["orders"]
    real = diff - opened
    if not abs(r["realized"] - real) <= 1.0 + 1e-6:      # two roundings of up to $0.50 each
        (log or (lambda m: None))(f"result line left out: the ledger's realized {r['realized']:.2f} is not the value's {real}")
        return None
    return RESULT_LINE.format(diff=whole_dollars(diff), real=whole_dollars(real), open=whole_dollars(opened),
                              comm=f"${r['commissions']:,.0f}", n=f"{n:,} filled order" + ("" if n == 1 else "s"))


def live_steps(ml=False, news=True, probs=False, weekend=None, final=False):
    """The steps line of a live look. probs=True is the text through Fri 13 Nov 2026, which also asked for p_fill and
    p_win on every order (for replays of those looks). final (December's end): the sleeve's last look of its last_day,
    whose step 5 is STEP5_FINAL (text B; probs has no STEP5)."""
    s = LIVE_STEPS_PROBS if probs else LIVE_STEPS
    if ml:
        s = s.replace("with the scanner (choose", "with the forecast tool (machine-learning forecasts), the scanner (choose")
    if weekend and not final:               # Week 8: the step at the last look before a weekend or market holiday
        assert s.count(STEP5) == 1
        s = s.replace(STEP5, f"(5) {weekend}; (6) call submit, with notes for your next look.")
    if final and not probs:                 # December's end: no next look after this one
        assert s.count(STEP5) == 1
        s = s.replace(STEP5, STEP5_FINAL)
    if not news:
        s = s.replace("(1) call tape for market news; ", "(1) look at your positions; ").replace("call news, quote and stats", "call quote and stats")
    return s


def live_user(text, goal, memo=None, steps=None, after_notes=None):
    """The live look's user message: the steps, then the state with the goal line and the model's own notes
    from its last look after the date header. after_notes (Week 8, place_failed): lines right after those notes, above
    the sleeve's orders, positions and fills."""
    head, rest = text.split("\n", 1)
    if memo is not None:
        goal += (f"\nYour notes from your last look ({memo['when']}): " + (memo["notes"].strip() or "none.")
                 if memo else "\nYour notes from your last look: none yet.")
    for line in after_notes or []:
        goal += "\n" + line
    return (LIVE_STEPS if steps is None else steps) + head + "\n" + goal + "\n" + rest

# Put right before the state at every live look (prompt v2 in tooltest.py: base researched in 9 of 10 looks
# with it and 0 of 10 without; rl1 10 of 10 vs 0 of 10).
LIVE_STEPS = ("Before you submit: (1) call tape for market news; (2) decide your hypothesis: what should move, which way, and why; "
              "(3) find candidates that fit it with the scanner (choose the scan and industry that test it), the table and your positions; "
              "(4) call news, quote and stats for your candidates; (5) call submit, with notes for your next look.\n\n")
# Through Fri 13 Nov 2026 step 5 also asked for the order probabilities (Clayton, 14 Nov, on p_fill and p_win: "Remove").
LIVE_STEPS_PROBS = LIVE_STEPS.replace("with notes for your next look.", "with notes for your next look and your honest p_fill and "
                                      "p_win on every order.")

from tools import CLOSE_DESC, HELD_LINE, NOTES_DESC, OUTSIDE_DESC, P_FILL_DESC, P_WIN_DESC, PROBS_DESC, TRAIL_DESC   # shared with mcp_server.py

TOOL = {
    "name": "submit",
    "description": "Submit today's decision: orders to place and open orders to cancel. Call it exactly once. Empty lists mean no change.",
    "parameters": {
        "type": "object",
        "properties": {
            "place": {"type": "array", "description": "New orders.", "items": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "action": {"type": "string", "enum": ["BUY", "SELL"]},
                    "quantity": {"type": "integer", "description": "Whole shares."},
                    "type": {"type": "string", "enum": TYPES},
                    "limit": {"type": "number", "description": "Limit price, for LMT, STP LMT and LOC."},
                    "stop": {"type": "number", "description": "Stop price, for STP and STP LMT."},
                    "trail_percent": {"type": "number", "description": "Trailing distance in %, for TRAIL."},
                    "tif": {"type": "string", "enum": ["DAY", "GTC"]},
                    "p_fill": {"type": "number", "description": P_FILL_DESC},
                    "p_win": {"type": "number", "description": P_WIN_DESC},
                },
                "required": ["symbol", "action", "quantity", "type", "tif"],
            }},
            "cancel": {"type": "array", "description": "Refs of open orders to cancel.", "items": {"type": "string"}},
        },
        "required": ["place", "cancel"],
    },
}

# Live looks are stateless: only the sleeve, its orders and these notes carry over to the next look.
def tool_live(probs=False, outside=False):
    """The live submit form. From Mon 16 Nov 2026 it does not ask for p_fill and p_win (Clayton, 14 Nov: "Remove"; stated
    p_win was no better than a coin, Brier 0.275 against 0.248). probs=True is the form through Fri 13 Nov, for replays of
    those looks. An order that still carries the two fields is accepted as before: clean_order keeps them, they are
    logged, and they never reach the broker (models trained on the old form write them). The new form also states the
    trailing-stop unit (TRAIL_DESC), in the field and in the tool's own description, since the gpt-oss renderer drops an
    array item field's description (Clayton, 14 Nov: text B only; probs=True stays the form of fd95e2a)."""
    order = TOOL["parameters"]["properties"]["place"]
    fields = {k: v for k, v in order["items"]["properties"].items() if probs or k not in ("p_fill", "p_win")}
    if not probs:
        fields["trail_percent"] = {**fields["trail_percent"], "description": TRAIL_DESC}
        # close-only (Clayton, 17 Nov), text B only: in the field and in the tool's own description (the renderer drops
        # an array item field's description, as for TRAIL_DESC)
        fields["close_only"] = {"type": "boolean", "description": CLOSE_DESC}
        if outside:     # Week 8: a sleeve with sleeves.json "outside_hours" (live.submit_tool_of); in the field and the
            fields["outside_hours"] = {"type": "boolean", "description": OUTSIDE_DESC}   # tool's own description
    place = {**order, "items": {**order["items"], "properties": fields}}
    return {**TOOL, "description": "Submit this look's decision: orders to place, open orders to cancel, and notes for your next "
                                   "look. Call it exactly once. Empty lists mean no change."
                                   + (" " + PROBS_DESC if probs else " " + TRAIL_DESC + " " + CLOSE_DESC)
                                   + (" " + OUTSIDE_DESC if outside and not probs else ""),
            "parameters": {**TOOL["parameters"], "properties": {**TOOL["parameters"]["properties"], "place": place,
                                                                "notes": {"type": "string", "description": NOTES_DESC}}}}


TOOL_LIVE = tool_live()
TOOL_LIVE_PROBS = tool_live(probs=True)      # the form through Fri 13 Nov 2026
TOOL_LIVE_OH = tool_live(outside=True)       # Week 8: text B with the outside_hours field


ETFS_FILE = ROOT / "lists" / "etfs.txt"


def etfs():
    return {l.strip() for l in ETFS_FILE.read_text().splitlines() if l.strip()}


def universe():
    return [l.strip() for l in UNIVERSE_FILE.read_text().splitlines() if l.strip()]


# ---------------------------------------------------------------- market data and features
class Data:
    """Daily bars for the universe on one calendar, plus point-in-time features."""

    def __init__(self, symbols=None, last=None):
        self.symbols = symbols or universe()
        self.bars, dates = barsmod.load_market(self.symbols)
        spy = self.bars["SPY"]
        self.dates = [d for d in dates if d in spy and (last is None or d <= last)]
        self.ix = {d: i for i, d in enumerate(self.dates)}
        n = len(self.dates)
        self.sym = [s for s in self.symbols if s in self.bars]
        self.k = {s: j for j, s in enumerate(self.sym)}
        self.etf = etfs()
        f = lambda key: np.array([[self.bars[s].get(d, {}).get(key, np.nan) for d in self.dates] for s in self.sym], float)
        self.o, self.h, self.l, self.c, self.v = f("open"), f("high"), f("low"), f("close"), f("volume")
        with np.errstate(divide="ignore", invalid="ignore"):
            self.lr = np.diff(np.log(self.c), axis=1, prepend=np.nan)   # daily log return ending at session t

    _simbars = None

    def simbars(self):
        """{symbol: {date: bar}} for sim.Market, built once."""
        if self._simbars is None:
            self._simbars = {s: {self.dates[i]: {"open": self.o[j, i], "high": self.h[j, i], "low": self.l[j, i],
                                                 "close": self.c[j, i], "volume": self.v[j, i]}
                                 for i in range(len(self.dates)) if not np.isnan(self.c[j, i])}
                             for s, j in self.k.items()}
        return self._simbars

    def features(self, d):
        """Features for a decision before session d, from bars through d-1. Returns {symbol: dict}."""
        t = d - 1
        out = {}
        spy = self.lr[self.k["SPY"], t - 59:t + 1]
        sm = np.nanstd(spy, ddof=1)
        for s, j in self.k.items():
            c = self.c[j]
            if t < 60 or np.isnan(c[t]):
                continue
            def ch(n):
                return (c[t] / c[t - n] - 1) * 100 if not np.isnan(c[t - n]) else np.nan
            r = self.lr[j, t - 59:t + 1]
            ok = ~np.isnan(r) & ~np.isnan(spy)
            beta = resid = np.nan
            if ok.sum() >= 40:
                x, y = spy[ok], r[ok]
                vx = np.var(x, ddof=1)
                raw = np.cov(x, y, ddof=1)[0, 1] / vx if vx > 0 else np.nan
                resid = np.std(y - raw * x, ddof=1)
                # Blume shrinkage toward 1 for stocks (60-session betas are noisy); ETFs keep their raw beta
                # (bond, gold and currency ETFs have betas near 0, not near 1)
                beta = raw if s in self.etf else 2 / 3 * raw + 1 / 3
            hi60 = np.nanmax(self.h[j, t - 59:t + 1])
            dv = np.nanmean(c[t - 19:t + 1] * self.v[j, t - 19:t + 1])
            out[s] = {"close": c[t], "r1": ch(1), "r5": ch(5), "r20": ch(20), "r60": ch(60),
                      "vol": np.nanstd(self.lr[j, t - 19:t + 1], ddof=1) * 100, "off_hi": (1 - c[t] / hi60) * 100,
                      "beta": beta, "resid": resid, "dollar_vol": dv}
        return out, sm

    def resid_cov(self, d, symbols):
        """Daily covariance of 60-session residual returns (return minus raw beta x SPY) through d-1."""
        t = d - 1
        spy = self.lr[self.k["SPY"], t - 59:t + 1]
        res = []
        for s in symbols:
            r = self.lr[self.k[s], t - 59:t + 1] if s in self.k else np.full(60, np.nan)
            ok = ~np.isnan(r) & ~np.isnan(spy)
            if ok.sum() >= 40:
                x, y = spy[ok], r[ok]
                b = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
                e = np.full(60, np.nan)
                e[ok] = y - b * x
            else:
                e = np.full(60, np.nan)
            res.append(e)
        R = np.array(res)
        n = len(symbols)
        cov = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                ok = ~np.isnan(R[i]) & ~np.isnan(R[j])
                c = np.cov(R[i, ok], R[j, ok], ddof=1)[0, 1] if ok.sum() >= 40 else (0.02 ** 2 if i == j else 0.0)
                cov[i, j] = cov[j, i] = c
        return cov

    def table_rows(self, d, extra=()):
        feats, _ = self.features(d)
        ranked = sorted((s for s in feats if s not in FIXED), key=lambda s: -(feats[s]["dollar_vol"] or 0))
        rows = [s for s in FIXED if s in feats]
        rows += ranked[:TABLE_ROWS - len(rows)]
        rows += [s for s in extra if s in feats and s not in rows]
        return rows, feats

    def outside_features(self, d, syms):
        """vol and beta for symbols outside the universe (e.g. held scanner names and leveraged ETFs) from their own
        data/bars (refreshed each morning for held names), so the risk line and the beta-weighted exposure don't fall
        back to "unknown" and 1.0 exactly where risk is largest (week 2: base's UVXY book showed +2.00x, about -6.5x
        in fact). Raw beta, no shrinkage: these are mostly ETFs and small caps. Marked outside=True: no mark comes from
        here (PaperWorld keeps its own rule for those)."""
        t, out = d - 1, {}
        if t < 60 or "SPY" not in self.k:
            return out
        spy = self.lr[self.k["SPY"], t - 59:t + 1]
        for s in syms:
            if s in self.k:
                continue
            try:
                doc = barsmod.load(s) or {}
            except (OSError, ValueError):
                continue
            bars = {str(x.get("date", ""))[:8]: x.get("close") for x in doc.get("bars") or []}
            have = [k for k in bars if k <= self.dates[t]]
            if not have or max(have) < self.dates[t - 5]:            # no bar in the last 5 sessions: say nothing
                continue
            c = np.array([bars.get(k) if bars.get(k) else np.nan for k in self.dates[t - 60:t + 1]], dtype=float)
            lr = np.diff(np.log(c))
            r20 = lr[-20:]
            vol = np.nanstd(r20, ddof=1) * 100 if np.sum(~np.isnan(r20)) >= 15 else np.nan
            ok = ~np.isnan(lr) & ~np.isnan(spy)
            beta = np.nan
            if ok.sum() >= 40 and np.var(spy[ok], ddof=1) > 0:
                beta = np.cov(spy[ok], lr[ok], ddof=1)[0, 1] / np.var(spy[ok], ddof=1)
            out[s] = {"vol": vol, "beta": beta, "outside": True}
        return out

    def table(self, d, extra=(), live=None):
        """live: {symbol: delayed last price} during the session; adds 'last' and 'today' (% vs previous close)."""
        rows, feats = self.table_rows(d, extra)
        fmt = lambda v, p=1: "na" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{p}f}"
        lines = ["sym close r1 r5 r20 r60 vol off_hi beta" + (" last today" if live else "")]
        for s in rows:
            x = feats[s]
            line = (f"{s} {fmt(x['close'], 2)} {fmt(x['r1'])} {fmt(x['r5'])} {fmt(x['r20'])} {fmt(x['r60'])} "
                    f"{fmt(x['vol'])} {fmt(x['off_hi'])} {fmt(x['beta'], 2)}")
            if live:
                last = live.get(s)
                line += f" {fmt(last, 2)} {fmt((last / x['close'] - 1) * 100 if last else None)}"
            lines.append(line)
        return "\n".join(lines), feats

    next_date = None   # live: the date of the session about to trade (no bar for it yet)

    def iso(self, d):
        if d >= len(self.dates):
            return self.next_date
        s = self.dates[d]
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"


# ---------------------------------------------------------------- prompt, parsing
_tok = None


def tokenizer():
    global _tok
    if _tok is None:
        from tinker_cookbook.tokenizer_utils import get_tokenizer
        _tok = get_tokenizer("openai/gpt-oss-120b")
    return _tok


def render(state_text, size, decision_date, effort="low"):
    from tinker_cookbook.renderers.gpt_oss import GptOssRenderer
    r = GptOssRenderer(tokenizer(), use_system_prompt=True, reasoning_effort=effort, current_date=decision_date)
    msgs = r.create_conversation_prefix_with_tools([TOOL], SYSTEM.replace("${size:,}", f"${size:,.0f}"))
    msgs.append({"role": "user", "content": state_text})
    return r.build_generation_prompt(msgs)


# The content type may come as "<|constrain|>json" or as a plain " json" or " code": gpt-oss writes all three, and the plain
# forms were rejected as malformed until 2 Nov (103 of 122 malformed gpt-oss turns in weeks 2-3, every body valid JSON).
SEG = re.compile(r"^(?: to=(?P<r1>[^\s<]+))?<\|channel\|>(?P<ch>analysis|commentary|final)(?: to=(?P<r2>[^\s<]+))?"
                 r"(?:\s*<\|constrain\|>(?P<con>\w+)|\s+(?P<plain>json|code))?\s*<\|message\|>(?P<body>.*?)"
                 r"(?P<term><\|end\|>|<\|call\|>|<\|return\|>)$", re.S)


def parse(tokens, stop_reason):
    """(call_dict, None) or (None, error). The call must be one functions.submit call with valid JSON."""
    if str(stop_reason).split(".")[-1].lower() != "stop" or not tokens or tokens[-1] != CALL:
        return None, "no submit call (output ended without a tool call)"
    segs = tokenizer().decode(tokens).split("<|start|>assistant")
    for k, seg in enumerate(segs):
        m = SEG.match(seg)
        if not m or "<|" in m["body"]:
            return None, f"unparseable output segment {k}"
        rc = m["r1"] or m["r2"]
        if k < len(segs) - 1:
            if m["term"] != "<|end|>" or rc:
                return None, "a tool call or final answer before the end"
            continue
        if m["term"] != "<|call|>" or rc != "functions.submit":
            return None, f"call to {rc!r}, not functions.submit"
        try:
            call = json.loads(m["body"])
        except ValueError as e:
            return None, f"arguments are not valid JSON: {e}"
        if not isinstance(call, dict):
            return None, "arguments must be an object"
        call.setdefault("place", [])
        call.setdefault("cancel", [])
        if not isinstance(call["place"], list) or not isinstance(call["cancel"], list):
            return None, "place and cancel must be lists"
        return call, None
    return None, "empty output"


def analysis_text(tokens):
    t = tokenizer().decode(tokens)
    m = re.search(r"<\|channel\|>analysis<\|message\|>(.*?)<\|end\|>", t, re.S)
    return m.group(1) if m else ""


# ---------------------------------------------------------------- account text
def fmt_money(x):
    return f"${x:,.0f}" if abs(x) >= 100 else f"${x:,.2f}"


BARS_DIR = Path(__file__).resolve().parent / "data" / "bars"
_daily_cache = {}
STOP_TYPES = ("STP", "STP LMT", "TRAIL", "TRAIL LIMIT")


def _daily(sym):
    """{YYYYMMDD: (open, close)} from data/bars (ADJUSTED_LAST, so splits are already in), cached by the file's mtime."""
    p = BARS_DIR / f"{sym.replace(' ', '_')}.json"
    try:
        mt = p.stat().st_mtime
    except OSError:
        return {}
    hit = _daily_cache.get(sym)
    if hit and hit[0] == mt:
        return hit[1]
    doc = json.loads(p.read_text(encoding="utf-8"))
    out = {str(b.get("date", ""))[:8]: (b.get("open"), b.get("close")) for b in doc.get("bars") or []
           if b.get("close") and b.get("volume", 1)}       # SHAZ's zero-volume placeholders jumped 92.50 -> 1.85 -> 31.70
    _daily_cache[sym] = (mt, out)
    return out


def book_risk(st, before, sessions=250):
    """One line of facts on the whole book (Clayton, 8 Nov: week 4 was lost on one overnight gap, into 6 Nov, by books
    net short one sector at 1.7-2.1x gross and mostly without stops, which the per-position lines didn't add up). The
    positions as they are now are held fixed over the last `sessions` sessions before `before` (YYYYMMDD) and priced with
    each day's close-to-close and close-to-open moves, so the names' correlation counts. Plus the share of gross with no
    working stop. A fact, not advice: None with no positions. Callable on a stored look's "state" for replays."""
    pos = [p for p in st["positions"] if p["quantity"] and p.get("close")]
    if not pos or st["value"] <= 0:
        return None
    cal = sorted(x for x in _daily("SPY") if x < before)[-(sessions + 1):]
    if len(cal) < 21:
        return None
    day, gap, thin, stale, priced = np.zeros(len(cal) - 1), np.zeros(len(cal) - 1), [], [], 0
    for p in pos:
        b, n, have = _daily(p["symbol"]), p["quantity"] * p["close"], 0
        for i in range(1, len(cal)):
            prev, cur = b.get(cal[i - 1]), b.get(cal[i])
            if prev and cur and prev[1] and cur[0] and cur[1]:
                day[i - 1] += n * (cur[1] / prev[1] - 1)
                gap[i - 1] += n * (cur[0] / prev[1] - 1)
                have += 1
        priced += have > 0
        if b and have and cal[-1] not in b:     # bars that stop early count the latest sessions as no move (TQQQ ends 19 Oct)
            stale.append(f"{p['symbol']} (no bars after {max(x for x in b if x < cal[-1])})")
        elif have < 0.8 * (len(cal) - 1):
            thin.append(p["symbol"])
    if not priced:                              # no held name has any history: no figures rather than "$0"
        return None
    stops = {}
    for o in st.get("orders") or []:
        if o.get("type") in STOP_TYPES and not o.get("cancel_pending") and not o.get("held"):   # held: not at the broker
            stops[(o["symbol"], o["action"])] = stops.get((o["symbol"], o["action"]), 0) + abs(o["quantity"])
    gross = bare = 0.0
    for p in pos:
        q, v = abs(p["quantity"]), abs(p["quantity"]) * p["close"]
        cover = min(stops.get((p["symbol"], "SELL" if p["quantity"] > 0 else "BUY"), 0), q)
        gross, bare = gross + v, bare + v * (1 - cover / q)
    val = st["value"]
    lost = lambda x: f"{fmt_money(abs(min(x, 0.0)))} ({100 * abs(min(x, 0.0)) / val:.1f}% of the sleeve)"
    line = (f"The whole book, if held as it is: over the last {len(cal) - 1} sessions it would have lost {lost(day.min())} on its "
            f"worst day and {lost(gap.min())} on its worst overnight gap (close to next open); on 1 day in 20 it lost more than "
            f"{lost(float(np.percentile(day, 5)))}. {100 * bare / gross:.0f}% of its gross has no working stop, and a stop doesn't "
            f"limit a gap: it fills at the open price.")
    if thin:
        line += (f" ({', '.join(thin[:5])}{' and others' if len(thin) > 5 else ''} "
                 f"{'has' if len(thin) == 1 else 'have'} less history and count{'s' if len(thin) == 1 else ''} only where there is some.)")
    if stale:
        line += f" (Counted as unmoved since their last bar: {', '.join(stale[:5])}{' and others' if len(stale) > 5 else ''}.)"
    return line


def signed_money(x):
    return ("-" if x < 0 else "+") + fmt_money(abs(x))


def book_range(st, before, sessions=250, min_sessions=120):
    """The Researcher's range line (W1, 20 Nov 2026): the book as it is now, held fixed over the sessions of daily bars its
    names share (the last N sessions before `before`, YYYYMMDD, that every kept name has bars for without a gap; at most
    `sessions`), priced on each name's own bars: the range of its day
    (close to close) in dollars and % of the sleeve, and of its move from one close to the next open, in dollars. A name
    with fewer than `min_sessions` (120; the Researcher, 20 Nov) sessions of bars in the window, or whose bars stop before
    the window's last session, is left out and counted: every figure is from real bars (no beta fallback). None with
    nothing held, no value, or no name that can be priced. A fact, not advice."""
    pos = [p for p in st["positions"] if p["quantity"] and p.get("close")]
    val = st["value"]
    if not pos or val <= 0:
        return None
    cal = sorted(x for x in _daily("SPY") if x < before)[-(sessions + 1):]
    if len(cal) < 2:
        return None
    use, out = [], 0
    for p in pos:                          # each name's unbroken run of sessions with bars, back from the window's last
        b = _daily(p["symbol"])            # session; a gap ends it (review, 20 Nov: one missing bar must not drop that
        run = 0                            # session, e.g. 5 Nov's -4.4%, from the whole book's range)
        for i in range(len(cal) - 1, 0, -1):
            prev, cur = b.get(cal[i - 1]), b.get(cal[i])
            if not (prev and cur and prev[1] and cur[0] and cur[1]):
                break
            run += 1
        if run < min_sessions:
            out += 1
            continue
        use.append((p["quantity"] * p["close"], b, run))
    if not use:
        return None
    n_s = min(run for _, _, run in use)    # the sessions every kept name has: the last n_s of the window
    shared = list(range(len(cal) - n_s, len(cal)))
    day, gap = np.zeros(len(shared)), np.zeros(len(shared))
    for j, i in enumerate(shared):
        for n, b, _ in use:
            prev, cur = b[cal[i - 1]], b[cal[i]]
            day[j] += n * (cur[1] / prev[1] - 1)
            gap[j] += n * (cur[0] / prev[1] - 1)
    pct = lambda x: f"{100 * x / val:+.1f}%"
    lo, hi = float(day.min()), float(day.max())
    line = (f"Held as it is, over the last {len(shared)} sessions this book's day ranged from {signed_money(lo)} ({pct(lo)}) "
            f"to {signed_money(hi)} ({pct(hi)}), and its move from one close to the next open from "
            f"{signed_money(float(gap.min()))} to {signed_money(float(gap.max()))}")
    if out:
        line += f" ({out} {'name' if out == 1 else 'names'} without enough daily bars left out)"
    return line + "."


_rets_cache = {}


def _rets(sym):
    """{YYYYMMDD: close-to-close return} on the name's own bars (data/bars), as the Kelly audit's b2_books.rets."""
    b = _daily(sym)
    hit = _rets_cache.get(sym)
    if hit and hit[0] is b:
        return hit[1]
    ds = sorted(b)
    out = {ds[i]: b[ds[i]][1] / b[ds[i - 1]][1] - 1 for i in range(1, len(ds)) if b[ds[i - 1]][1]}
    _rets_cache[sym] = (b, out)
    return out


def _betas(sym, before):
    """(beta to SPY, beta to SMH) on the last 120 daily returns before `before` (YYYYMMDD) that SPY and SMH also have,
    as b2_books.betas; under 60 such returns, (1, 1) as its fallback."""
    r, m, s = _rets(sym), _rets("SPY"), _rets("SMH")
    days = sorted(x for x in r if x < before and x in m and x in s)[-120:]
    if len(days) < 60:
        return 1.0, 1.0
    i, mm, ss = (np.array([d[x] for x in days]) for d in (r, m, s))
    return float(np.cov(i, mm)[0, 1] / np.var(mm, ddof=1)), float(np.cov(i, ss)[0, 1] / np.var(ss, ddof=1))


def shock_losses(notional, nav, before):
    """The Kelly audit's six single shocks (b2_books.py; B1's 15% cap used them) as a loss share of NAV, positive = loss,
    for a book of signed dollar positions {symbol: dollars}: SPY -10%/+10% and SMH -11%/+11% through each name's
    120-session beta, the largest short +30% and the largest long -30%."""
    w = {s: v / nav for s, v in notional.items() if v}
    bm = bs = 0.0
    for s, x in w.items():
        b1, b2 = _betas(s, before)
        bm, bs = bm + x * b1, bs + x * b2
    longs, shorts = [x for x in w.values() if x > 0], [-x for x in w.values() if x < 0]
    return {"SPY falls 10%": 0.10 * bm, "SPY rises 10%": -0.10 * bm, "SMH falls 11%": 0.11 * bs, "SMH rises 11%": -0.11 * bs,
            "its largest short rises 30%": 0.30 * max(shorts, default=0.0), "its largest long falls 30%": 0.30 * max(longs, default=0.0)}


def shock_cap_of(meta):
    """A sleeve's "shock_cap" if it is a number in (0, 1), else None (a string or 15 would break act() or mean 1500%;
    live.py logs a malformed one at each look)."""
    v = meta.get("shock_cap")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < 1 else None


def max_gross_of(meta):
    """A sleeve's gross-exposure limit as a multiple of its value: 2.0 unless sleeves.json has "max_gross" (a sleeve term
    only Clayton sets). A number above 0 is the limit; null is no software limit, so only IBKR's own checks on the whole
    paper account can refuse an order. Anything else is malformed and keeps 2.0 (live.py logs it at each look)."""
    if "max_gross" not in meta:
        return 2.0
    v = meta["max_gross"]
    if v is None:
        return None
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else 2.0


def text_of(meta):
    """Which text a sleeve reads: "A" is the text of Sat 14 Nov 2026 (main fd95e2a: the order form with p_fill and p_win,
    no order echo, no cash clause, no account margin line, no check_orders tool), kept on one control sleeve by
    "text": "A" in sleeves.json; "B", the default, is the text from Mon 16 Nov. Clayton approved a second no-tool base
    twin for this A/B on 14 Nov. Changes that alter nothing a model reads go to both.
    The one agreed exception (frozen 15 Nov, monday_changes.md item e): three fixes that repair a malformed call go to both
    texts, so text A's tool results can differ from fd95e2a's for those calls only: agent.unwrap_args (a call wrapped in an
    {"name", "arguments"} envelope runs as the call it wraps), tools.article_ref (a bare or lower-case article id is given
    its provider and upper-cased) and tools.symbol_list ("symbols" given as one string is read as a list of names, not as
    letters). Why both: at fd95e2a those calls ran as garbage (no symbols, the letters of a ticker, a dead article id, or
    a submit rejected as malformed), which no text means to say; leaving the control on them would measure the bug, not
    text B. A well-formed call reads the same in both texts.
    A fourth (16 Nov 2026; the Trading Model Researcher's figures of 15 Nov): agent.gptoss_look's context reserve, for every
    gpt-oss sleeve, text A too. Within RESERVE (2,500) tokens of the 32,768-token context it opens the submit instead of a
    free turn and does not run a tool call whose result would leave less than the reserve (one line says so). A free
    turn that ends in a tool call and leaves less than SUBMIT_ROOM (1,500) is dropped, and the submit is opened at the
    prompt as it was before that turn; a tool's result is cut so that SUBMIT_ROOM is left for the decision. Why both:
    it acts only where a look would otherwise end with no decision ("context full") or with a decision short of room; a
    look whose room never falls under the reserve runs step for step as at fd95e2a.
    Not a text difference, but a change from Saturday's look: the research-call limit is a sleeve setting (max_calls_of),
    and Clayton set 15 on every sleeve from Mon 16 Nov, the text-A control included ("Every sleeve to 15", 15 Nov), so text
    A reads "(research call k of 15)" where fd95e2a read "of 12". Both texts run at the same limit. The forced-submit
    settings (live.forced_mode_of, final_line_of) are not set on the control: it keeps the plain opened submit and the old
    limit line, the Researcher's recommendation, which Clayton followed.
    A fifth that goes to both texts (17 Nov; Clayton, 16 Nov: "Yes, build it"): the missing-price re-ask (agent.gptoss_look,
    tools.missing_prices). A submit holding an order whose type needs a price field it lacks is answered once a look and
    the next submit is taken as written; it repairs a malformed call, as the first three do, and a submit with every price
    field reads and runs as at fd95e2a. IBKR's margin warning (margin_warning) is in text B's account line only: the
    control has no account line.
    A sixth that changes text A too (18 Nov 2026): the sleeve's own exposure limit (own_limit.py; sleeves.json "own_limit"),
    on the eight gpt-oss sleeves, the control included. Clayton, asked whether it should go live on those eight, the
    control named: "Yes, text only". The control gets the system term and the state's limit line (with the positions
    sentence when over); the account sentence and the order check's line are text B's, which alone has those parts.
    A seventh (18 Nov 2026, from the 10:30 look): the last fill line of each symbol in "Since your last decision" ends
    with the sleeve's position now (FILL_POSITION, fill_position_note), on all ten sleeves, the control included, and the
    limit line counts and names the resting orders that would open or add (own_limit.STATE_RESTING). The Researcher's
    decision: Clayton had answered its question about the control "Your decision. You're the trainer ...". Why: at 09:00
    the control and cand2 read Tuesday's covering fills as longs they did not hold.
    An eighth (from the first look of Thu 19 Nov 2026): the per-look limit pieces of the sixth and seventh come out of
    both texts (OWN_LIMIT_LOOK False): the state's limit line, the account sentence and the check's line. The system
    term and the fill-line note stay. Clayton, 18 Nov: "Don't decide for the trader model."; the Researcher's change.
    A ninth that goes to both texts (19 Nov), of the kind of the first three: a stop type spelled out ("STOP", "STOP
    LIMIT") is read as the tool's STP or STP LMT (tools.TYPE_NAMES), so its stop price reaches IBKR; at fd95e2a such an
    order went out with no stop price and IBKR refused it (cand1, 11:30 on 18 Nov). An order typed as listed runs as before."""
    return "A" if meta.get("text") == "A" else "B"


def own_limit_of(meta):
    """A sleeve's own exposure limit, as a multiple of its value, told to the model and never enforced (own_limit.py;
    Clayton, Wed 18 Nov 2026: "Yes, text only"): sleeves.json "own_limit", a number above 0, on a sleeve whose
    "max_gross" is null (no software limit). None otherwise: the sleeve reads the text it read before. A sleeve term
    only Clayton sets."""
    v = meta.get("own_limit")
    if "max_gross" not in meta or meta["max_gross"] is not None:
        return None
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < float("inf") else None


def own_limit_bad(meta):
    """Why a sleeve's "own_limit" is ignored, or None: there but not a number above 0, or on a sleeve with a software
    limit (max_gross not null)."""
    if "own_limit" not in meta or meta["own_limit"] is None:
        return None
    v = meta["own_limit"]
    if not (isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < float("inf")):
        return f"own_limit {v!r} is not a finite number above 0, so the sleeve reads no exposure limit"
    if "max_gross" not in meta or meta["max_gross"] is not None:
        return f"own_limit {v!r} is ignored: it applies only with max_gross null (no software limit)"
    return None


def max_gross_bad(meta):
    """True if the sleeve's "max_gross" is there but is neither null nor a number above 0."""
    v = meta.get("max_gross")
    return "max_gross" in meta and v is not None and not (isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0)


def max_calls_of(meta):
    """A sleeve's research-call limit for a look (agent.gptoss_look's max_calls): tools.MAX_CALLS (12) unless sleeves.json
    gives "max_calls", a whole number from 1 to tools.MAX_CALLS_TOP. Clayton, 15 Nov 2026, relayed by the Trading Model
    Researcher: "Yes lets go for 15 and pass the info to Trader Training to implement."; then to me, asked whether anything
    else moves to 15 (the text-A control and the Fable sleeves had stayed at 12): "Every sleeve to 15". A gpt-oss sleeve reads
    its limit only in the counter after each research call ("(research call 3 of 15)") and in the research-limit line; a
    Claude sleeve also in its system prompt ("at most 15 calls", agent.claude_look) and the MCP server counts to it
    (TRADER_MAX_CALLS). Anything malformed keeps tools.MAX_CALLS (live.py logs it at each look)."""
    return tools.MAX_CALLS if "max_calls" not in meta or max_calls_bad(meta) else meta["max_calls"]


def max_calls_bad(meta):
    """True if the sleeve's "max_calls" is there but is not a whole number from 1 to tools.MAX_CALLS_TOP."""
    if "max_calls" not in meta:
        return False
    v = meta["max_calls"]
    return not (isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= tools.MAX_CALLS_TOP)


def shock_rule(cap, st, before):
    """The state's line for a sleeve with a single-shock limit ("shock_cap" in sleeves.json, a sleeve term only Clayton
    sets): the rule, as PaperWorld.act applies it, and the book's worst shock now."""
    rule = (f"Single-shock limit ({100 * cap:g}% of the sleeve): an order that adds exposure is also rejected if the book after "
            f"it would lose more than {100 * cap:g}% of the sleeve in any one of these shocks, and more than it would before the "
            f"order: SPY falling or rising 10%, SMH falling or rising 11% (each name moving by its 120-session beta), its largest "
            f"short rising 30%, its largest long falling 30%. An order that only shrinks a position (without crossing zero) is "
            f"never rejected; one that crosses zero is checked.")
    if st["value"] <= 0 or not st["positions"]:
        return rule + " The book has no positions now." if st["value"] > 0 else rule
    loss = shock_losses({p["symbol"]: p["quantity"] * p["close"] for p in st["positions"]}, st["value"], before)
    name, worst = max(loss.items(), key=lambda kv: kv[1])
    return rule + f" Now the worst is {100 * max(worst, 0.0):.1f}% of the sleeve, if {name}."


def account_text(world, data, d, feats, header=None, live=None, book=False, cash_clause=False):
    st = world.state(d, feats, live) if live else world.state(d, feats)
    header = header or (f"Date: {data.iso(d)} ({date.fromisoformat(data.iso(d)).strftime('%A')}). "
                        f"Orders you submit now work from today's open.")
    line = shock = None
    if book:                                # a sleeve with "risk_line" in sleeves.json; a failure costs the line, not the look
        try:
            line = book_risk(st, data.iso(d).replace("-", ""))
        except Exception:                   # noqa: BLE001
            line = None
    cap = getattr(world, "SHOCK_CAP", None)
    if cap:                                 # the sleeve term is told whenever it applies; its figure may fail, the rule not
        try:
            shock = shock_rule(cap, st, data.iso(d).replace("-", ""))
        except Exception:                   # noqa: BLE001 - the rule alone, with no claim about the book
            shock = shock_rule(cap, dict(st, value=0.0), "")
    rng = None
    if getattr(world, "RANGE_LINE", False):   # Week 7, behind trader.RANGE_LINE (live.py sets it per sleeve); a failure
        try:                                  # costs the line, not the look
            rng = book_range(st, data.iso(d).replace("-", ""))
        except Exception as e:                # noqa: BLE001
            (getattr(world, "log", None) or (lambda m: print(m, file=sys.stderr)))(f"range line left out: {type(e).__name__}: {e}"[:300])
    account = getattr(world, "ACCOUNT", None) if getattr(world, "TEXT", "A") == "B" else None   # text B only (Clayton, 14 Nov)
    if account is not None:
        st["account"] = account             # kept in the look record's state, for replays
    return render_account(st, feats, header, live, getattr(world, "MAX_GROSS", None), book=line, shock=shock,
                          cash_clause=cash_clause, account=account, log=getattr(world, "log", None),
                          own_limit=look_limit(getattr(world, "OWN_LIMIT", None)),
                          fill_position=FILL_POSITION, range_line=rng, premarket=getattr(world, "PREMARKET", None),
                          limit15=getattr(world, "LIMIT15", None) if getattr(world, "TEXT", "A") == "B" else None,
                          exit_facts=bool(getattr(world, "EXIT_FACTS", False))), st


# Whether the sleeve's own exposure limit is worked out for it at each look: the state's limit line (own_limit.state_line,
# with its room, positions-by-size and resting-orders words), the sentence after the account line (account_sentence) and
# the last line of the check_orders answer (own_limit.check_block). False from Thu 19 Nov 2026: the limit is the system
# text's term alone (own_limit.term, unchanged), and the sleeve reads its own gross on the sleeve-value line. Clayton, 18
# Nov, to the Trading Model Researcher: "Don't decide for the trader model." and "The models need to trade themselves and
# you only adjust the system prompt to guide the boundaries such as margin this time. Don't interfere by trading with the
# 30 minutes look." On 18 Nov the over-limit line's positions by size, with a running total, led the five sleeves over
# their limit at 09:00 to close 28 of the 30 positions it named. The Researcher's one change for 19 Nov: keep the term,
# remove every per-look piece, add nothing in their place. True gives the text of 18 Nov (303b41c2) for replays.
OWN_LIMIT_LOOK = False


def look_limit(limit):
    """The own limit the look's state and check work out (render_account, checks.context): limit when OWN_LIMIT_LOOK is
    on, else None (the state and check as before 18 Nov). The system text's term (live_system) does not go through this."""
    return limit if OWN_LIMIT_LOOK else None


# Whether fill lines end with the sleeve's position now (fill_position_note), on every sleeve, text A and text B alike.
# The Researcher, 18 Nov (about 09:25 ET), after the 09:00 look, where base-90k and cand2 read Tuesday's covering fills
# ("filled BUY 100 NVDA ...") as longs and placed sells that would open shorts: "end every fill line with the position
# now, in words, after the ref" (about 10:00 ET: on the last fill line of each symbol only). About 09:45 ET, relaying
# Clayton ("Your decision. You're the trainer ..."): the text-A control gets it too, "build it for all ten sleeves", since
# the fact is about the sleeve's own book, not a rule. On from the 10:30 look of 18 Nov, after the Researcher's check of
# the built text on that day's records ("Both").
FILL_POSITION = True
_FILL = re.compile(r"^filled (?:BUY|SELL) \S+ (.+?) @ ")


def fill_position_note(event, held):
    """" (you now hold no NVDA)", " (you are now short 22 MU)" or " (you are now long 3 GLD)" for a fill line, from held
    ({symbol: shares}, the state's positions: after all the fills); "" for any other line."""
    m = _FILL.match(event)
    if not m:
        return ""
    s = m.group(1)
    q = held.get(s, 0)
    if not q:
        return f" (you now hold no {s})"
    return f" (you are now {'long' if q > 0 else 'short'} {abs(q)} {s})"     # as the positions table prints it


# The frozen wording of 15 Nov 2026 (monday_changes.md "FROZEN 15 Nov", item c): "your sleeve has spent more than its cash" is
# out, read as a push to hold back (Clayton, 15 Nov: "be careful to not let do nothing creep in").
CASH_NEGATIVE = " Negative cash is already subtracted in the sleeve value."
CASH_SHORTS = " Cash includes the proceeds of your short sales. Your short positions are subtracted in the sleeve value."


def cash_note(st):
    """Text B's clause after "(cash $C)." (Clayton, 14 Nov 2026; from 16 Nov): what a negative cash, or a cash above the
    sleeve's value (short proceeds), already means for the value. Empty otherwise."""
    return CASH_NEGATIVE if st["cash"] < 0 else CASH_SHORTS if st["cash"] > st["value"] else ""


_ET = ZoneInfo("America/New_York")


def _acct_num(a, k):
    try:
        v = a.get(k)
        return None if v is None or v == "" else float(v)
    except (TypeError, ValueError, AttributeError):
        return None


def account_line(info, st, live=None):
    """Text B's whole-account line (calculator_tools_spec_v2.md section 3, frozen 15 Nov 2026; Clayton, 14 Nov; from 16 Nov),
    after the sleeve-value line. info: {"account": gw.account()'s row or None if it was not read, "sleeves": the number in the
    sleeves file, "total": their values summed, "unheld": optional, live.unheld_gross()}, read once a look before the looks, so every sleeve sees the same figures
    and their time. Every figure is the whole paper account's, IBKR's own, labelled so; the sleeve's shares are its value
    (at delayed last prices, or the last close) and gross over the account's (IBKR's prices). No BuyingPower: it is the same
    fact as (equity with loan - initial margin) / 0.25, and as a bare dollar figure the one most likely read as the sleeve's.
    The SMA floor is equity with loan minus IBKR's RegTMargin (50% of gross), else minus half of gross."""
    a = (info or {}).get("account")
    if not isinstance(a, dict) or not a:
        return "Whole paper account: IBKR's figures were not read for this look."
    g = lambda k: _acct_num(a, k)
    money = lambda k, name: f"{name} not reported" if g(k) is None else f"{name} ${g(k):,.0f}"
    when = ""
    try:
        t = datetime.strptime(str(a.get("read_time")), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).astimezone(_ET)
        when = f" at {t:%H:%M:%S} ET"
    except (TypeError, ValueError):
        pass
    n, total = info.get("sleeves"), info.get("total")
    shared = (f"shared by the {n} sleeves" + (f", whose values total {fmt_money(total)}" if total is not None else "")
              if n else "shared by the sleeves")
    ewl, regt, gross, nl, sma, cushion = (g(k) for k in ("EquityWithLoanValue", "RegTMargin", "GrossPositionValue",
                                                          "NetLiquidation", "SMA", "Cushion"))
    floor = ewl - regt if ewl is not None and regt is not None else ewl - 0.5 * gross if ewl is not None and gross is not None else None
    sma_part = ("SMA not reported" if sma is None else f"SMA ${sma:,.0f}") + (
        f", never below equity with loan minus half of gross (${floor:,.0f} now)" if floor is not None else "")
    parts = [money("NetLiquidation", "net liquidation"), money("EquityWithLoanValue", "equity with loan"),
             money("InitMarginReq", "initial margin"), money("ExcessLiquidity", "excess liquidity"),
             "cushion not reported" if cushion is None else f"cushion {100 * cushion:.0f}%", sma_part, money("GrossPositionValue", "gross")]
    # 16 Nov 2026: positions the account lists that no sleeve's ledger holds (live.unheld_gross; the reset's residue), only
    # when there are some; otherwise the line is unchanged. 30 Nov (the Researcher's words): the figure is priced at the
    # look's marks, else at IBKR's average cost (unheld_gross), and IBKR's gross at its own prices, so "$U of the gross"
    # could exceed the gross (09:00, 30 Nov: $3,341 of $3,326, OGE 65 at its average cost); the clause claims no part of it
    unheld = info.get("unheld")
    if isinstance(unheld, (int, float)) and not isinstance(unheld, bool) and round(unheld) >= 1:
        parts[-1] += (f"; positions no sleeve holds total ${round(unheld):,.0f} gross, each at the price this look has for it "
                      "or, where it has none, at IBKR's average cost")
    line = f"Whole paper account ({shared}; IBKR's figures{when}): " + "; ".join(parts) + "."
    if nl and nl > 0:
        mine = sum(abs(p["quantity"]) * p["close"] for p in st.get("positions") or [])
        line += (f" Your sleeve's value ({'at delayed last prices' if live else 'at last close'}) is {100 * st['value'] / nl:.1f}% "
                 "of the account's net liquidation (at IBKR's prices)"
                 + (f"; its gross exposure is {100 * mine / gross:.1f}% of the account's gross." if gross and gross > 0 else "."))
        line += margin_warning(a, st, mine)
    return line


def margin_warning(a, st, mine):
    """IBKR's margin warning, relayed to the sleeves more levered than the whole account (Clayton, 16 Nov: "We need to relay
    the IBKR warning to the most levered sleeves, at least base-90k-b and cand2"; on Mon 16 Nov SMA was below zero for
    hours before the close (the loop logged it from 13:06 ET at least), IBKR refused cand1's order for margin between 15:00
    and 15:30, and at 15:51 ET IBKR closed positions in all ten sleeves). Shown when IBKR's figures put the account in IBKR's own danger zone, SMA below zero or excess liquidity
    under 10% of net liquidation, to a sleeve whose gross is a larger multiple of its value than the account's gross is of
    its net liquidation (on Mon 16 Nov at 15:30: base-90k-b 14.4x, cand2 8.3x, base-ml, base-90k-ml, cand2-ml and cand1,
    against 3.45x; the text-A control has no account line). A sleeve whose value is at or below zero with any gross is
    the most levered of all and gets it too. Facts only: IBKR's figures, its rule, the day it acted, and the two multiples.
    "" otherwise."""
    g = lambda k: _acct_num(a, k)
    nl, xl, sma, gross = g("NetLiquidation"), g("ExcessLiquidity"), g("SMA"), g("GrossPositionValue")
    value = st.get("value")
    if not nl or nl <= 0 or not gross or not isinstance(value, (int, float)) or not mine or mine <= 0:
        return ""
    danger = (sma is not None and sma < 0) or (xl is not None and xl < 0.10 * nl)
    acct_x = gross / nl
    mine_x = mine / value if value > 0 else None          # None: value at or below zero, the most levered of all
    if not danger or (mine_x is not None and mine_x <= acct_x):
        return ""
    # Clayton, Tue 17 Nov ~11:50 ET (the gpt-oss sleeves went on adding after the first wording): "Change the wording to
    # 'Your gross exposure is 7.2x its value; the your account's maximum is 2.9x its net liquidation.'" ("the your" read
    # as "your"). The 2.9x is the account's own gross over its net liquidation at IBKR's read, which he calls its maximum.
    own = (f"Your gross exposure is {mine_x:.1f}x its value" if mine_x is not None
           else f"Your gross exposure is ${mine:,.0f} with its value at or below zero")
    figs = "; ".join(x for x in (f"SMA ${sma:,.0f}" if sma is not None else "", f"excess liquidity ${xl:,.0f}" if xl is not None else "") if x)
    return (f" IBKR margin warning ({figs}): IBKR closes positions in this account, choosing which itself, when excess "
            "liquidity is below zero, and near the close (from 15:50 ET on a full trading day) when SMA is below zero; it did "
            f"so at 15:51 ET on Mon 16 Nov 2026, in every sleeve. {own}; your account's maximum is {acct_x:.1f}x its net "
            "liquidation.")


def gain_text(p):
    """An open gain in dollars and in percent of the shares at avg_cost, '+$124 (+11.9%)': a SHORT that fell shows a plus.
    The row as before ('+124') where avg_cost is 0 or not finite, and for a position held at cost because no price is known
    (at_cost): its gain is unknown, not zero."""
    u, cost = p["unrealized"], abs(p["quantity"]) * p["avg_cost"]
    if p.get("at_cost") or not (math.isfinite(cost) and cost > 0 and math.isfinite(u)):
        return f"{u:+,.0f}"
    return f"{whole_dollars(u)} ({'-' if u < 0 else '+'}{abs(100 * u / cost):.1f}%)"


def trail_level(o):
    """A TRAIL's stop as the broker reported it (state's trail_stop), in the stop column's own format; '-' where it gave none
    (a held order is not at the broker)."""
    v = o.get("trail_stop")
    return f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < 1e9 else "-"


def render_account(st, feats, header, live=None, max_gross=2.0, book=None, shock=None, cash_clause=False, account=None,
                   log=None, own_limit=None, fill_position=False, range_line=None, premarket=None, limit15=None,
                   exit_facts=False):
    """The account part of a look's state text from a state dict (world.state(): value, cash, gross, net, beta_net,
    positions, orders with cancel_pending, events). Callable on a stored look file's "state" for replays. book: the
    book_risk() line, shown after the per-position risk lines. shock: shock_rule()'s line, after the margin line.
    cash_clause: text B's cash_note() after the cash figure; False (the default) is the text through 14 Nov. account:
    text B's account_line() info, shown after the sleeve-value line; None (the default) is the text through 14 Nov.
    log: where a failure of the account line is reported (live.py's log, so it reaches live.log; review, 15 Nov), else
    stderr. own_limit: the sleeve's own exposure limit (own_limit_of; 18 Nov): its line (own_limit.state_line) straight
    after the sleeve-value line, and own_limit.ACCOUNT_SENTENCE at the end of the account line when that line carries
    figures; None, the default, is the text as before. fill_position: each fill line ends with the sleeve's position
    now (fill_position_note); False, the default, is the text as before. range_line: book_range()'s line, on its own line
    after the open orders (Week 7); None, the default, is the text as before. limit15: limit15.line()'s text (8 Dec), on
    its own line straight after the open orders, with or without any; None, the default, is the text as before. exit_facts
    (Wed 16 Dec): each open gain in dollars with its percent of cost, and a TRAIL's current stop with its percent; every
    column keeps its place. False, the default, is the text as before."""
    class _W:
        MAX_GROSS = max_gross
    world = _W
    lines = [header,
             f"Sleeve value {'now, at delayed last prices' if live else 'at last close'}: {fmt_money(st['value'])} (cash {fmt_money(st['cash'])})."
             + (cash_note(st) if cash_clause else "") +
             f" Gross exposure {st['gross']:.2f}x, net {st['net']:+.2f}x, beta-weighted {st['beta_net']:+.2f}x."]
    limit_shown = False
    if own_limit:                           # the sleeve's own limit, told and not enforced (Clayton, 18 Nov: "Yes, text only")
        try:                                # a failure costs the line, never the look (as the account line)
            import own_limit as _ol
            lines.append(_ol.state_line(st, own_limit, _ol.prices_of(feats, live), log))
            limit_shown = True
        except Exception as e:              # noqa: BLE001
            (log or (lambda m: print(m, file=sys.stderr)))(f"exposure-limit line left out: {type(e).__name__}: {e}"[:300])
    if account is not None:
        try:                                # a failure costs the line, never the look
            aline = account_line(account, st, live)
            if limit_shown and aline.startswith("Whole paper account ("):   # the line with IBKR's figures; the sentence
                import own_limit as _ol2                                    # points at the limit line, so only with it
                aline += _ol2.account_sentence(aline)
            lines.append(aline)
        except Exception as e:              # noqa: BLE001
            (log or (lambda m: print(m, file=sys.stderr)))(f"account line left out: {type(e).__name__}: {e}"[:300])
    if getattr(world, "MAX_GROSS", None):
        cap, used = world.MAX_GROSS * max(st["value"], 0.0), st["gross"] * max(st["value"], 0.0)
        rule = ("Orders in one submit are checked in turn, each as if the earlier ones had filled: an order that only "
                "shrinks a position (without crossing zero) is never rejected for margin; one that adds to a position or "
                "crosses zero is rejected if it would take gross exposure past the limit.")
        if st["value"] <= 0:
            lines.append(f"Buying power: none (the sleeve's value is not positive). {rule}")
        elif st["gross"] > world.MAX_GROSS:
            lines.append(f"Over the margin limit: gross exposure is {st['gross']:.2f}x the sleeve, above {world.MAX_GROSS:g}x. "
                         f"Orders that add exposure are rejected until you bring it under {world.MAX_GROSS:g}x. {rule}")
        else:
            lines.append(f"Buying power: ${cap - used:,.0f} of gross exposure left before the {world.MAX_GROSS:g}x limit "
                         f"(${used:,.0f} used of ${cap:,.0f}). {rule}")
    if shock:
        lines.append(shock)
    if st["positions"]:
        lines.append(POSITIONS_HEAD.format(last="last" if live else "close") if exit_facts else
                     f"Positions (sym side shares avg_cost {'last' if live else 'close'} unrealized days_held):")
        for p in st["positions"]:
            side = "LONG" if p["quantity"] > 0 else "SHORT"
            lines.append(f"  {p['symbol']} {side} {abs(p['quantity'])} {p['avg_cost']:.2f} {p['close']:.2f} "
                         + (gain_text(p) if exit_facts else f"{p['unrealized']:+,.0f}") + f" {p['days']}")
        lines.append("  (To close a LONG, SELL its shares; to close a SHORT, BUY them back.)")
        lines.append("Risk of each position (share of the sleeve; a one-sigma day move from the vol column, in dollars):")
        for p in st["positions"]:                      # Clayton, 24 Oct: dollars at risk, which week 2's models never computed
            v = abs(p["quantity"]) * p["close"]
            share = f"{100 * v / st['value']:.0f}% of the sleeve" if st["value"] > 0 else "sleeve value not positive"
            vol = (feats.get(p["symbol"]) or {}).get("vol")
            if vol is not None and math.isfinite(vol):
                loss = v * vol / 100
                risk = (f"a {vol:.1f}% move = {fmt_money(loss)}" +
                        (f" = {100 * loss / st['value']:.1f}% of the sleeve" if st["value"] > 0 else ""))
            else:
                risk = "volatility unknown"
            lines.append(f"  {p['symbol']} {'LONG' if p['quantity'] > 0 else 'SHORT'}: {share}; {risk}")
        if book:
            lines.append(book)
        pm = premarket                      # Week 8 ({"rows", "today"}, account_text passes the world's PREMARKET)
        if pm:                              # a failure costs the block, never the look
            try:
                import premarket as _pm
                ptext, prec = _pm.block([{"symbol": p["symbol"], "quantity": p["quantity"],
                                          "ref": p["close"] if p.get("close") else p["avg_cost"],
                                          "at_cost": bool(p.get("at_cost"))} for p in st["positions"]],
                                        st["cash"], st["value"], pm["rows"], pm["today"])
                if ptext:
                    lines.append(ptext)
                    st["premarket"] = prec
            except Exception as e:          # noqa: BLE001
                st["premarket"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    else:
        lines.append("Positions: none.")
    if st["orders"]:
        lines.append("Open orders (ref sym action qty type limit stop trail% tif status):")
        for o in st["orders"]:
            g = lambda k: "-" if o.get(k) in (None, 0) else f"{o[k]:g}"
            trail = exit_facts and o["type"] == "TRAIL"     # its stop now (IBKR's own level) and its percent with the sign
            stop = trail_level(o) if trail else g("stop")
            pct = g("trail_percent") + ("%" if trail and g("trail_percent") != "-" else "")
            lines.append(f"  {o['ref']} {o['symbol']} {o['action']} {o['quantity']} {o['type']} {g('limit')} {stop} "
                         f"{pct} {o['tif']} "
                         + ("held" if o.get("held") else "CANCEL-PENDING" if o.get("cancel_pending") else "working")
                         + (" close_only" if o.get("close_only") else "")
                         + (" outside_hours" if o.get("outside_hours") else "")
                         + (f" (waits for {', '.join(o['after'])})" if o.get("held") and o.get("after") else "")
                         + (f" (grows toward {co.fmt(float(o['grows_to']))} as {', '.join(o['after'])} fills)"
                            if o.get("grows_to") and o.get("after") else ""))
        if exit_facts and any(o["type"] == "TRAIL" for o in st["orders"]):
            lines.append(TRAIL_LINE)
        if any(o.get("held") for o in st["orders"]):   # close_only v2.1 (words: the Researcher's review)
            lines.append("  " + HELD_LINE)
        if any(o.get("cancel_pending") for o in st["orders"]):
            lines.append("  (CANCEL-PENDING: you already asked to cancel it and the broker has not confirmed yet. It can still "
                         "fill until it leaves this list. Cancelling it again does nothing.)")
            if any(o.get("cancel_pending") and o.get("close_only") for o in st["orders"]):   # 17 Nov: text B only (only it has
                lines.append("  (A close_only order can also be CANCEL-PENDING because the close_only check cancelled it.)")   # them)
    else:
        lines.append("Open orders: none.")
    if limit15:                             # IBKR's 15-order limit and the account's sides near it (limit15.py)
        lines.append(limit15)
    if range_line:
        lines.append(range_line)
    # gpt-oss adds listed fills to positions that already hold them: 13 of its 16 oversized exits, 26 Oct to 2 Nov ("increase from 20 to 40")
    held = " (your positions and cash above already include these fills)" if any(e.startswith("filled ") for e in st["events"]) else ""
    events = st["events"]
    if fill_position and events:            # the position now after each fill line (the Researcher, 18 Nov); a failure
        try:                                # costs the notes only, never the look (the review of 18 Nov)
            now = {p["symbol"]: p["quantity"] for p in st.get("positions") or []}
            last = {}                       # the last fill line of each symbol carries the note, so "now" is true where
            for i, e in enumerate(events):  # it stands (the Researcher, 18 Nov: on every line, cand1-ml's four AMD buys
                m = _FILL.match(e)          # each read "long 30 AMD")
                if m:
                    last[m.group(1)] = i
            marks = set(last.values())
            events = [e + fill_position_note(e, now) if i in marks else e for i, e in enumerate(events)]
        except Exception as e:              # noqa: BLE001
            events = st["events"]
            (log or (lambda m: print(m, file=sys.stderr)))(f"fill-position notes left out: {type(e).__name__}: {e}"[:300])
    lines.append(f"Since your last decision{held}: " + ("; ".join(events) if events else "nothing happened."))
    return "\n".join(lines)


def state_text(world, data, d, header=None, live=None, book=False, cash_clause=False):
    held = world.symbols_in_play()
    table, feats = data.table(d, extra=held, live=live)
    if hasattr(data, "outside_features"):
        feats = feats | data.outside_features(d, [s for s in held if s not in feats])
    acct, st = account_text(world, data, d, feats, header, live, book=book, cash_clause=cash_clause)
    label = (f"daily bars through the close of {data.iso(d - 1)}" +
             ("; last = delayed last price, today = % change from the previous close" if live else ""))
    return acct + f"\n\nMarket table ({label}):\n" + table, st, feats


def _num(x, name, integer=False):
    if x is None:
        return None, None
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None, f"{name} must be a number, not {x!r}"
    if not math.isfinite(x):
        return None, f"{name} must be finite"
    if integer:
        if float(x) != int(x):
            return None, f"{name} must be a whole number of shares"
        return int(x), None
    return float(x), None


def clean_order(o):
    """Normalize one model order to sim/broker fields; returns (fields, error). Nothing is changed beyond
    case and spacing, and a stop type spelled out read as the tool's own (tools.order_type: "STOP" is STP, "STOP
    LIMIT" and "STOP LMT" are STP LMT; 19 Nov): a missing or non-numeric field is an error, the same in simulation and
    live. p_fill and p_win pass through as floats in [0, 1], else None; they never cause an error and never reach the
    broker."""
    if not isinstance(o, dict):
        return None, "order is not an object"
    sym = str(o.get("symbol", "")).upper().strip()
    act = str(o.get("action", "")).upper()
    typ = tools.order_type(o.get("type", ""))
    tif = str(o.get("tif") or "DAY").upper()     # IBKR treats an order without a time-in-force as DAY
    q, err = _num(o.get("quantity"), "quantity", integer=True)
    if err or q is None:
        return None, f"{act} {sym}: " + (err or "quantity is required")
    out = {"symbol": sym, "action": act, "quantity": q, "type": typ, "tif": tif}
    for k in ("limit", "stop", "trail_percent"):
        v = o.get(k)
        if k == "trail_percent" and isinstance(v, str) and re.fullmatch(r"\s*\d+(\.\d+)?\s*%\s*", v):
            v = float(v.strip().rstrip("%"))     # "5%" as the state's TRAIL rows print it since 16 Dec: the same 5
        v, err = _num(v, k)
        if err:
            return None, f"{act} {sym}: {err}"
        out[k] = v
    out["p_fill"], out["p_win"] = prob(o.get("p_fill")), prob(o.get("p_win"))   # recorded and scored only; never an error
    co = o.get("close_only")                     # text B's flag (17 Nov): only an explicit true; never an error
    out["close_only"] = co is True or (isinstance(co, str) and co.strip().lower() == "true")
    oh = o.get("outside_hours")                  # Week 8: true or false only; LMT only, never with close_only
    if oh is not None and not isinstance(oh, bool) and not (isinstance(oh, str) and oh.strip().lower() in ("true", "false")):
        return None, f"{act} {sym}: outside_hours must be true or false, not {oh!r}"
    out["outside_hours"] = oh is True or (isinstance(oh, str) and oh.strip().lower() == "true")
    if out["outside_hours"] and typ != "LMT":
        return None, f"{act} {sym}: outside_hours applies to LMT orders only, not {typ or 'an order without a type'}"
    if out["outside_hours"] and out["close_only"]:
        return None, f"{act} {sym}: an order cannot be both close_only and outside_hours"
    return out, None


def broker_form(o):
    """(type, tif, limit, aux, extra fields) as PaperWorld.act sends a cleaned order to IBKR: a limit only for LMT, STP
    LMT and LOC, a stop only for STP and STP LMT, MOO as MKT with tif OPG, a TRAIL's percent as trailingPercent."""
    typ, tif, fields = o["type"], o["tif"], {}
    limit = o["limit"] if typ in ("LMT", "STP LMT", "LOC") else None
    aux = o["stop"] if typ in ("STP", "STP LMT") else None
    if typ == "MOO":
        typ, tif = "MKT", "OPG"
    if typ == "TRAIL" and o["trail_percent"] is not None:
        fields["trailingPercent"] = float(o["trail_percent"])
    if o.get("outside_hours"):                   # Week 8: IBKR's outsideRth (gw.place passes it by name)
        fields["outsideRth"] = True
    return typ, tif, limit, aux, fields


def quote_basis(q):
    """Which part of a quote row paper.mark takes: "last", else "mid" (both a bid and an ask), else "close"; "last" for
    no row (order_echo then has no price and writes nothing)."""
    q = q or {}
    if q.get("last"):
        return "last"
    if q.get("bid") and q.get("ask"):
        return "mid"
    return "close" if q.get("close") else "last"


def order_echo(o, price, value, held=0, basis="last"):
    """Text B's line for an order the broker accepted (Clayton, 14 Nov 2026; from 16 Nov; PaperWorld.act writes none for an
    order paper.place returned an error for, or with no status, or Cancelled, Inactive or ApiCancelled: that order has its
    refusal note), shown at the next look after the refusals: its size in dollars at the quote's mark and as a multiple of
    the sleeve's value at placement; for a TRAIL its trail in dollars; for an order on the closing side of a position
    (held: the shares before this submit) larger than it, the position's size. Facts only. None with no price or a sleeve value not above 0.
    basis: which part of the quote paper.mark priced it at (quote_basis): "last", "mid" or "close"; the Researcher's words of
    2 Dec 2026 for the last two (through 2 Dec every echo said "at the last price", false for a midpoint)."""
    if not price or not value or value <= 0:
        return None
    dollars = o["quantity"] * price
    at = {"mid": "the midpoint of the bid and ask", "close": "the last close"}.get(basis, "the last price")
    line = (f"{o['action']} {o['quantity']} {o['symbol']} {o['type']}: about ${dollars:,.0f} at {at}, "
            f"{dollars / value:.2f}x your sleeve's value")
    if o["type"] == "TRAIL" and o.get("trail_percent") is not None:
        line += f", trails ${price * o['trail_percent'] / 100:.2f} behind the price"
    closing = (o["action"] == "SELL" and held > 0) or (o["action"] == "BUY" and held < 0)
    if closing and o["quantity"] > abs(held):
        n = abs(held)
        line += f", your position is {int(n) if float(n).is_integer() else n} shares"     # the book keeps some as floats
    return line + "."


def prob(x):
    """A model's probability as a float if it is a number in [0, 1], else None."""
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 1 else None


# ---------------------------------------------------------------- worlds
class SimWorld:
    """A sleeve on sim.Market. The market's clock is the session about to trade."""

    MAX_GROSS = 2.0   # sim.Market's max_gross: shown to the model when the book is over it, as in live looks

    def __init__(self, data, d, cash, slippage_bps=2.0):
        self.data = data
        self.m = sim.Market(data.simbars(), data.dates, d, float(cash), slippage_bps=slippage_bps)
        self.start_cash = float(cash)
        self.opened = {}            # symbol -> session index when the position opened
        self.events = []
        self._seen_fills = 0
        self._n = 0

    def clone(self):
        import copy
        w = copy.copy(self)
        w.m = self.m.clone()
        w.opened = dict(self.opened)
        w.events = list(self.events)
        return w

    def symbols_in_play(self):
        return sorted(set(self.m.positions) | {o.symbol for o in self.m.open_orders()})

    def state(self, d, feats):
        m = self.m
        value = m.nav()
        pos = []
        gross = net = bnet = 0.0
        for s, (q, avg) in sorted(m.positions.items()):
            px = m.last(s)
            v = q * px
            gross += abs(v); net += v
            b = feats.get(s, {}).get("beta")
            bnet += v * (b if b is not None and not math.isnan(b) else 1.0)
            pos.append({"symbol": s, "quantity": int(q), "avg_cost": avg, "close": px, "unrealized": q * (px - avg),
                        "days": d - self.opened.get(s, d)})
        orders = [{"ref": o.ref, "symbol": o.symbol, "action": o.action, "quantity": int(o.quantity), "type": o.order_type,
                   "limit": o.limit, "stop": o.aux if o.order_type in ("STP", "STP LMT") else None,
                   "trail_percent": o.trailing_percent, "tif": o.tif} for o in m.open_orders()]
        ev, self.events = self.events, []
        return {"value": value, "cash": m.cash, "positions": pos, "orders": orders, "events": ev,
                "gross": gross / value if value > 0 else 0, "net": net / value if value > 0 else 0,
                "beta_net": bnet / value if value > 0 else 0}

    def act(self, call):
        notes = []
        for ref in call.get("cancel", []):
            if self.m.cancel(str(ref)) is None:
                notes.append(f"cancel {ref}: no such open order")
        for raw in call.get("place", []):
            o, err = clean_order(raw)
            if err:
                notes.append(f"order rejected: {err}")
                continue
            self._n += 1
            aux = o["stop"] if o["type"] in ("STP", "STP LMT") else None
            od = self.m.place(o["symbol"], o["action"], o["quantity"], o["type"], o["limit"], aux, o["tif"],
                              trailing_percent=o["trail_percent"], ref=f"o{self.m.session}-{self._n}")
            if od.status == "Rejected":
                notes.append(f"{o['action']} {o['quantity']} {o['symbol']} {o['type']} rejected: {od.message}")
        self.events.extend(notes)
        return notes

    def advance(self):
        """Trade one session; record fills, expiries and margin rejections as events for the next look."""
        before = {o.ref: o.status for o in self.m.orders}
        self.m.advance(1)
        d = self.m.session - 1
        for f in self.m.fills[self._seen_fills:]:
            side = "BUY" if f.side in ("BUY", "BOT") else "SELL"     # the same words as live (paper.events_since_last_look)
            self.events.append(f"filled {side} {f.shares:g} {f.symbol} @ {f.price:.2f} (commission ${f.commission:.2f}, ref {f.ref})")
            q = self.m.positions.get(f.symbol, [0])[0]
            if q and f.symbol not in self.opened:
                self.opened[f.symbol] = d
            if not q:
                self.opened.pop(f.symbol, None)
        self._seen_fills = len(self.m.fills)
        for o in self.m.orders:
            if before.get(o.ref) not in (None, "Expired", "Rejected", "Filled", "Cancelled") and o.status in ("Expired", "Rejected"):
                self.events.append(f"{o.status.lower()}: {o.ref} {o.action} {o.quantity:g} {o.symbol} {o.order_type}"
                                   + (f" ({o.message})" if o.message else ""))

    def liquidate(self):
        self.m.liquidate()
        return self.m.cash


class _PlaceRecorder:
    """PaperWorld.act's paper while it acts (Week 8, place_failed): everything is paper's, and each row paper.place
    returns is kept in the world's act_rows under the decided order act was placing then (act_at)."""

    def __init__(self, paper_mod, world):
        self._paper, self._world = paper_mod, world

    def __getattr__(self, a):
        return getattr(self._paper, a)

    def place(self, *a, **k):
        r = self._paper.place(*a, **k)
        self._world.act_rows.setdefault(self._world.act_at, []).append(r)
        return r


class PaperWorld:
    """A sleeve of the IBKR paper account through paper.py. Marks come from daily closes, or delayed last
    prices during the session."""

    def __init__(self, gw, sleeve, data):
        import paper
        self.paper, self.gw, self.sleeve, self.data = paper, gw, sleeve, data
        self.dry_run = False
        meta = paper.sleeves().get(sleeve) or {}
        self.SHOCK_CAP = shock_cap_of(meta)   # a sleeve term, set only by Clayton
        self.MAX_GROSS = max_gross_of(meta)   # the same: 2.0 unless Clayton set "max_gross"; None = no software limit
        self.OWN_LIMIT = own_limit_of(meta)   # the sleeve's own limit, told and never enforced (18 Nov); None = not told
        self.TEXT = text_of(meta)             # "B" adds the order echo to the next look's notes; "A" (the control) does not
        self.OUTSIDE_HOURS = meta.get("outside_hours") is True and self.TEXT == "B"   # Week 8 (live.outside_hours_of)

    log = None   # live.py sets its log(): a failure of a text-B feature in act() costs that feature and logs a line
    ACCOUNT = None   # live.py sets text B's account_line() info, read once a look (account_text shows it for text B only)
    OWN_LIMIT = None   # __init__ sets the sleeve's own_limit_of(meta)
    OUTSIDE_HOURS = False   # Week 8: live.py sets the sleeve's outside_hours_of(meta)
    PREMARKET = None   # Week 8: live.py sets {"rows", "today"} for a sleeve with "premarket" at a look before the open
    LIMIT15 = None     # 8 Dec: live.py sets the look's 15-order line (limit15.read), shown to text B sleeves
    EXIT_FACTS = False   # 16 Dec: live.py sets it on every sleeve (render_account's exit_facts; state's "result" for result_line)

    def symbols_in_play(self):
        b = self.paper.book(self.sleeve)
        return sorted(set(b["positions"]) | {o["symbol"] for o in self.paper.open_orders(self.gw, self.sleeve)})

    def state(self, d, feats, live=None):
        marks = {s: x["close"] for s, x in feats.items() if not x.get("outside")}
        last = self.data.dates[d - 1] if 0 < d <= len(self.data.dates) else None
        for s in self.paper.book(self.sleeve)["positions"]:   # held outside the universe: the last close from data/bars
            if s not in marks:                                 # (refreshed each morning for every held name), not cost
                try:
                    doc = barsmod.load(s) or {}
                except (OSError, ValueError):
                    doc = {}
                b0 = (doc.get("bars") or [{}])[-1]
                if b0.get("close") and b0.get("date") == last:
                    marks[s] = b0["close"]
        marks |= live or {}                                    # during the session: delayed last prices
        b = self.paper.book(self.sleeve, marks)
        value = b["cash"] + sum(p["quantity"] * (p["mark"] if p["mark"] is not None else p["avg_cost"])
                                for p in b["positions"].values())
        pos, gross, net, bnet = [], 0.0, 0.0, 0.0
        for s, p in sorted(b["positions"].items()):
            px = p["mark"] or p["avg_cost"]
            at_cost = not p["mark"]               # Week 8: the table shows its cost, not a close (premarket.block)
            v = p["quantity"] * px
            gross += abs(v); net += v
            beta = feats.get(s, {}).get("beta")
            bnet += v * (beta if beta is not None and not math.isnan(beta) else 1.0)
            op = (p.get("opened") or "")
            held = d - self.data.ix[op] if op in self.data.ix else 0
            pos.append({"symbol": s, "quantity": int(p["quantity"]), "avg_cost": p["avg_cost"], "close": px,
                        "unrealized": p.get("unrealized", 0.0), "days": held, **({"at_cost": True} if at_cost else {})})
        orders = []
        asked = self.paper.cancel_requested(self.sleeve)      # still open after our cancel: IBKR has not confirmed it
        sent = self.paper.placed_fields(self.sleeve)
        closers = self.paper.close_only_refs(self.sleeve)     # 17 Nov: shown as "close_only" after the status
        for o in self.paper.open_orders(self.gw, self.sleeve):
            orders.append({"ref": o["ref"], "symbol": o["symbol"], "action": o["action"], "quantity": o["quantity"],
                           "type": o["order_type"], "stop": o.get("aux"),
                           "trail_percent": (sent.get(o["ref"]) or {}).get("trailingPercent") if o["order_type"] == "TRAIL" else None,
                           # IBKR reports a lmtPrice (stop + 0.03) on plain STP orders; it is not a limit (23 Oct: Opus read
                           # its stops as STP LMT "on the wrong side"), so only order types with a limit show one
                           "limit": o.get("limit") if o["order_type"] in ("LMT", "STP LMT", "LOC") else None,
                           "tif": o.get("tif", "DAY"),
                           "cancel_pending": o.get("status") == "PendingCancel" or o["ref"] in asked,
                           **({"close_only": True} if o["ref"] in closers else {}),
                           **({"outside_hours": True} if (sent.get(o["ref"]) or {}).get("outsideRth") else {}),
                           # not shown in the text: for the limit line's resting figure (own_limit.resting_figure; 18 Nov),
                           # IBKR's own trail stop and what is left of a partly filled order, where the row has them
                           **({"trail_stop": o["trail_stop"]} if o["order_type"] == "TRAIL" and o.get("trail_stop") is not None else {}),
                           **({"remaining": o["remaining"]} if isinstance(o.get("remaining"), (int, float))
                              and not isinstance(o.get("remaining"), bool) else {})})
        if co.V2:                                              # close_only v2.1: held exits (not at the broker) and what a
            st_co = self.paper.co_state(self.sleeve)           # linked one grows toward, from the ledger
            left = {o["ref"]: float(o.get("remaining", o["quantity"]) or 0) for o in orders}
            rf_co = self.paper.ref_fills()
            for o in orders:
                row = st_co["held"].get(o["ref"])
                if row is not None and o["ref"] not in st_co["unlinked"] and not o["cancel_pending"]:
                    after = [e for e in (row["held"].get("after") or {}) if e in left]   # its entries still working
                    snaps = row["held"].get("after") or {}   # the entries' fills since the hold, as booked: the size
                    fe_now = sum(max(0.0, rf_co.get(e, 0.0) - float(snaps[e] or 0)) for e in snaps)   # the next check gives
                    top = min(float(row["quantity"]), max(float(o["quantity"]), fe_now) + sum(left[e] for e in after))
                    # no P: it comes once, when the entries have ended, not as they fill (the Researcher, 25 Nov); from the
                    # booked fills, not the broker size alone, which can lag them (the final review of 25 Nov)
                    if after and top > float(o["quantity"]):
                        o["grows_to"], o["after"] = top, after
            for ref, row in sorted(self.paper.held_waiting(self.sleeve, st_co).items(), key=lambda x: st_co["key"].get(x[0])):
                snaps = row["held"].get("after") or {}
                typ = "MOO" if row["order_type"] == "MKT" and row.get("tif") == "OPG" else row["order_type"]
                orders.append({"ref": ref, "symbol": row["symbol"], "action": row["action"], "quantity": row["quantity"],
                               "type": typ, "stop": row.get("aux"),
                               "trail_percent": (row.get("fields") or {}).get("trailingPercent") if typ == "TRAIL" else None,
                               "limit": row.get("limit") if typ in ("LMT", "STP LMT", "LOC") else None,
                               "tif": row.get("tif", "DAY"), "cancel_pending": False, "close_only": True, "held": True,
                               # its entries still working, and those that filled since the hold (their fills count)
                               "after": [e for e in snaps if e in left or rf_co.get(e, 0.0) > float(snaps[e] or 0) + co.EPS]})
        ev = self.paper.events_since_last_look(self.gw, self.sleeve, commit=not self.dry_run) + self.paper.take_notes(self.sleeve, commit=not self.dry_run)
        result = {}
        if self.EXIT_FACTS:                                    # result_line's figures: the book's own, and the orders that filled
            result["result"] = {"realized": b["realized"], "commissions": b["commissions"],
                                "orders": len({f.get("ref") or f.get("exec_id") for f in self.paper.fills()
                                               if f.get("sleeve") == self.sleeve})}
        return {"value": value, "cash": b["cash"], "positions": pos, "orders": orders, "events": ev, **result,
                "gross": gross / value if value else 0, "net": net / value if value else 0, "beta_net": bnet / value if value else 0}

    MAX_GROSS = 2.0   # each sleeve is its own margin account, as in sim.py: the paper account's margin is shared.
    #                   __init__ sets the sleeve's own term over this default (max_gross_of)

    def act(self, call):
        """Place a submit's cancels and orders (_act). Week 8, place_failed (29 Nov): on Fri 27 Nov two link drops made act
        raise at its quote read, after the cancels and before any order was tried, and the notes it had gathered were lost.
        So the notes gathered before a raise still go to the next look, and stay readable as act_notes (live.py records
        them), with act_stage, the step act was in. The exception is re-raised unchanged."""
        self.act_notes, self.act_stage, self._notes_added = [], "cancels", False
        self.act_at, self.act_rows, self.act_refused, self.act_order = None, {}, set(), []
        real = self.paper
        self.paper = _PlaceRecorder(real, self)     # each paper.place row, by the decided order act is placing
        try:
            return self._act(call, self.act_notes)
        except Exception:
            if self.act_notes and not self._notes_added:
                try:
                    real.add_notes(self.sleeve, self.act_notes)
                    self._notes_added = True
                except Exception:               # noqa: BLE001 - the notes are still in act_notes for the record
                    pass
            raise
        finally:
            self.paper = real

    def _ibkr_reasons(self, notes, bare):
        """IBKR's own text after a refusal it answered with a bare status (the Trading Model Researcher, 8 Dec 2026: act's
        bare "Inactive" carries IBKR's text verbatim when it is readable). 130 of the 195 Inactive placements from 30 Nov to
        8 Dec came back with no text, though IBKR's reason (its 201, the 15-order limit) arrives a moment after the status.
        So after the orders are placed, client 10's orders are read once and each such note gets its order's messages
        (IBKR's coded errors, "201: ...", and its own rejectReason and warningText; the Gateway puts no note of its own in
        an orders() row, the review of 8 Dec), else its completed status, after the status, as a refusal with text always
        had. A failed read, or no text yet, leaves the note as it was."""
        try:
            _time.sleep(1)
            rows = {x.get("ref"): x for x in self.gw.orders() if x.get("ref")}
        except Exception:                       # noqa: BLE001 - the reason is a fact we add when we can, never a failure
            return
        for i, ref, head in bare:
            x = rows.get(ref) or {}
            text = "; ".join(str(m) for m in (x.get("messages") or [])) or x.get("completed_status")
            if text:
                notes[i] = f"{head} {text}"

    def _act(self, call, notes):
        for ref in call.get("cancel", []):
            r = self.paper.cancel(self.gw, self.sleeve, str(ref))
            if r.get("error"):
                notes.append(f"cancel {ref}: {r['error']}")
        self.act_stage = "checks"
        orders = []
        for i, raw in enumerate(call.get("place", [])):
            o, err = clean_order(raw)
            if not err and o.get("outside_hours") and not getattr(self, "OUTSIDE_HOURS", False):
                err = f"{o['action']} {o['symbol']}: outside_hours is not part of this sleeve's order form"
            if err:
                notes.append(f"order rejected: {err}")
                self.act_refused.add(i)         # its note says why (place_failed leaves it out)
            else:
                orders.append(o)
                self.act_order.append(i)
        # close_only (Clayton, 17 Nov: "a flag the model sets on an order, so a stop it means as protective can never open a
        # new position"): the position is read as of now, with the fills since the look's state (cand2 at 12:00 that day:
        # its old stops filled during the look, and seven new stops then filled as opening buys). Only when the submit
        # holds such an order; if the fills cannot be read, those orders are not sent (their own condition can't be held).
        closers = [o for o in orders if o.get("close_only")]
        co_err, covered = None, {}              # covered: (symbol, side) -> close_only quantity still open at IBKR there
        self._co_unread = False                 # the open orders could not be read at act's start (no longer read off the
                                                # note's first words: the Researcher's notes of 1 Dec 2026)
        v2 = co.V2                              # close_only v2.1 (runs/analysis/close_only_v2/DESIGN.md): legs by group,
        legs, open_rows, placed = {}, [], []    # entries for held exits; off, the rule of 17-19 Nov word for word
        if closers:                             # (CANCEL-PENDING included), then plus what this submit sends. The open
            try:                                # orders are read before the fills (the review): one that fills between the
                if v2:                          # two reads counts twice, never not at all
                    open_rows, legs = self._co_legs()
                else:
                    for w in self.paper.close_only_working(self.gw, self.sleeve):
                        k = (w["symbol"], w["action"])
                        covered[k] = covered.get(k, 0.0) + self.paper._left(w)
            except Exception as e:              # noqa: BLE001 - the broker's orders or the ledger's close_only rows
                co_err = (f"your orders could not be read to check it" if v2 else     # the Researcher's notes, 1 Dec 2026,
                          f"your open orders could not be read to check it")          # on v2.1; v1's words unchanged
                co_err += f" ({type(e).__name__}: {str(e)[:120]})"
                self._co_unread = True
            if co_err is None:
                try:
                    self.paper.sync_fills(self.gw)
                except Exception as e:          # noqa: BLE001
                    co_err = ("your fills could not be brought up to date to check it" if v2
                              else "your fills could not be read to check it") + f" ({type(e).__name__}: {str(e)[:120]})"
        # Margin, as sim.py and IBKR apply it: an order that adds exposure is rejected if, filled at its limit or
        # stop (else the last price), it would take the sleeve's gross exposure above MAX_GROSS x its value. A sleeve
        # with MAX_GROSS None has no such check: its orders go to IBKR, whose refusal is noted below like any other.
        self.act_stage = "quotes"
        syms = sorted(set(self.paper.book(self.sleeve)["positions"]) | {o["symbol"] for o in orders})
        quotes = {q["symbol"]: q for q in self.gw.quotes(syms) if not q.get("error")} if syms else {}
        self.act_stage = "book"                  # the book read with marks: still no order tried
        px = {s: self.paper.mark(q) for s, q in quotes.items()}
        b = self.paper.book(self.sleeve, px)
        pos = {s: p["quantity"] for s, p in b["positions"].items()}
        mark = {s: (px.get(s) or p["avg_cost"]) for s, p in b["positions"].items()}
        nav = b["cash"] + sum(q * mark[s] for s, q in pos.items())
        held, echoes = dict(pos), []            # the book before this submit's orders, for the echo
        bare = []                               # refusals IBKR answered with a status and no text (_ibkr_reasons)
        now_pos, sent_syms = dict(pos), set()   # close_only: the position counting fills, re-read after an order in the
        self.act_stage = "placing"
        for k_o, o in enumerate(orders):        # same symbol was sent earlier in this submit (an entry and its stop)
            self.act_at = self.act_order[k_o]   # place_failed: the decided order (its index in call["place"]) now in hand
            s, q0 = o["symbol"], pos.get(o["symbol"], 0)
            if o.get("close_only") and v2:
                stop = self._co_order(o, s, notes, legs, open_rows, placed, co_err, now_pos, sent_syms, quotes)
                now_pos, open_rows, legs = self._co_now_pos, self._co_open, self._co_legs_now
                if stop:
                    continue                    # held or not sent (its note is in notes); else it goes on as below
            elif o.get("close_only"):
                tag = f"{o['action']} {o['quantity']} {s} {o['type']} (close_only) not sent"
                if co_err is None and s in sent_syms:
                    try:                        # a market entry usually fills within seconds: wait 2 s, then read the open
                        _time.sleep(2)          # close_only orders and the fills again, in that order (the recheck: cover
                        covered = {}            # read before the wait counted a close_only order that filled in it twice)
                        for w in self.paper.close_only_working(self.gw, self.sleeve):
                            k = (w["symbol"], w["action"])
                            covered[k] = covered.get(k, 0.0) + self.paper._left(w)
                        self.paper.sync_fills(self.gw)
                        now_pos = {k: v["quantity"] for k, v in self.paper.book(self.sleeve)["positions"].items()}
                        sent_syms.discard(s)
                    except Exception as e:      # noqa: BLE001
                        notes.append(f"{tag}: your fills could not be read to check it ({type(e).__name__}: {str(e)[:120]})")
                        continue
                h = now_pos.get(s, 0)
                closing = "BUY" if h < 0 else "SELL" if h > 0 else None
                c = covered.get((s, o["action"]), 0.0)
                if co_err is not None:
                    notes.append(f"{tag}: {co_err}")
                    continue
                if o["action"] != closing:
                    notes.append(f"{tag}: your position in {s} is {h:+g} counting fills so far, so it would "
                                 + ("open a position" if not h else "add to it"))
                    continue
                if o["quantity"] > abs(h) - c + 1e-9:
                    notes.append(f"{tag}: your position in {s} is {h:+g} counting fills so far, and your close_only orders "
                                 f"there already cover {c:g}, so it would close more than you hold")
                    continue
            q1 = q0 + (o["quantity"] if o["action"] == "BUY" else -o["quantity"])
            p = o["limit"] or o["stop"] or px.get(s) or mark.get(s)
            if p and self.MAX_GROSS and abs(q1) > abs(q0):
                gross = sum(abs(q) * mark.get(k, p) for k, q in pos.items() if k != s) + abs(q1) * p
                if gross > self.MAX_GROSS * max(nav, 0.0):
                    notes.append(f"{o['action']} {o['quantity']} {s} {o['type']} rejected: insufficient margin (gross exposure "
                                 f"would be {gross / nav if nav > 0 else float('inf'):.2f}x the sleeve, above the {self.MAX_GROSS:g}x limit)")
                    continue
            cap = getattr(self, "SHOCK_CAP", None)
            # The single-shock term, as the state's line states it: an add, or a flip through zero of any size, is checked;
            # a hedge that doesn't raise the worst shock passes however large the book's. The order's own name is priced
            # at the order's price on both sides, so a limit away from the mark can't make a hedge look worse.
            if p and cap and nav > 0 and (abs(q1) > abs(q0) or q0 * q1 < 0):
                try:
                    was = {k: q * (p if k == s else mark.get(k, p)) for k, q in pos.items()}
                    now = dict(was, **{s: q1 * p})
                    day = self.paper.et_today()
                    before = max(shock_losses(was, nav, day).values(), default=0.0)
                    name, after = max(shock_losses(now, nav, day).items(), key=lambda kv: kv[1])
                except Exception:                 # noqa: BLE001 - the check failing never blocks an order; the 2x term still holds
                    after = None
                    notes.append(f"{o['action']} {o['quantity']} {s}: the single-shock check failed, so it was not applied")
                if after is not None and after > cap and after > before + 1e-9:
                    notes.append(f"{o['action']} {o['quantity']} {s} {o['type']} rejected: the single-shock limit (if {name}, "
                                 f"the book after it would lose {100 * after:.1f}% of the sleeve, above the {100 * cap:g}% limit)")
                    continue
            pos[s] = q1
            if p:
                mark.setdefault(s, p)
            typ, tif, limit, aux, fields = broker_form(o)
            q = quotes.get(o["symbol"], {})              # arrival quote, logged for the execution model (wave C)
            arrival = {k: q.get(k) for k in ("bid", "ask", "last", "close", "last_time")} if q else None
            r = self.paper.place(self.gw, self.sleeve, o["symbol"], o["action"], o["quantity"], typ, limit, aux, tif,
                                 arrival=arrival, probs={"p_fill": o["p_fill"], "p_win": o["p_win"]},
                                 **({"close_only": True} if o.get("close_only") else {}), **fields)
            res = r.get("result") or {}
            msg = r.get("error") or "; ".join(res.get("messages", []) or [])
            status = res.get("status", "error" if r.get("error") else "?")
            refused = bool(r.get("error")) or status is None or status in ("Cancelled", "Inactive", "ApiCancelled")
            if not refused:                     # close_only (17 Nov): cover counts only what IBKR accepted; an accepted order
                sent_syms.add(o["symbol"])      # makes a later close_only order in its symbol read fills again
                if o.get("close_only") and v2:
                    legs.setdefault((o["symbol"], o["action"]), []).append(
                        {"ref": r.get("ref"), "rem": float(o["quantity"]), "groups": co.groups(o["type"], o["tif"]),
                         "span": co.span(o["type"], o["action"], o.get("limit"), o.get("stop"), tif=o["tif"]),
                         "pending": False, "key": ("~", len(placed))})
                elif o.get("close_only"):
                    covered[(o["symbol"], o["action"])] = covered.get((o["symbol"], o["action"]), 0.0) + o["quantity"]
                else:
                    placed.append((r.get("ref"), o))
            if refused:                         # None: an error before any status (so far always 321)
                notes.append(f"{o['action']} {o['quantity']} {o['symbol']} {o['type']}: {status or 'refused'} {msg}".strip())
                if not msg and r.get("ref") and status in ("Cancelled", "Inactive", "ApiCancelled"):
                    bare.append((len(notes) - 1, r["ref"], notes[-1]))
            # The echo only for an order the broker accepted, so it stays a fact about a real order; a refused one has its
            # refusal note above (review, 15 Nov).
            if not refused and getattr(self, "TEXT", "B") == "B":
                try:                            # a failure costs the echo, never the order or the look
                    e = order_echo(o, px.get(s), nav, held.get(s, 0), basis=quote_basis(quotes.get(s)))
                except Exception as ex:         # noqa: BLE001
                    e = None
                    (self.log or (lambda m: print(m, file=sys.stderr)))(
                        f"{self.sleeve}: order echo failed for {o['action']} {o['quantity']} {s}: {type(ex).__name__}: {ex}")
                if e:
                    echoes.append(e)
        self.act_at, self.act_stage = None, "notes"   # every decided order has been handled
        if bare:
            self._ibkr_reasons(notes, bare)
        notes += echoes                        # refusals keep their place; the echoes follow, in the order sent
        self.paper.add_notes(self.sleeve, notes)
        self._notes_added, self.act_stage = True, "after placing"
        # This submit's own orders may close a position its close_only orders were for, and no check runs during a look
        # (the recheck): when it sent anything and the sleeve has close_only orders open, wait 2 s, read fills, and cancel
        # those the position no longer covers (their note goes in with the rest). Never raises.
        if sent_syms or any(o.get("close_only") for o in orders):
            try:
                if v2:                          # v2.1: the check reads the orders, then the fills, itself (DESIGN C)
                    st = self.paper.co_state(self.sleeve)
                    if st["closers"] and (self.paper.held_waiting(self.sleeve, st) or self.paper.close_only_working(self.gw, self.sleeve)):
                        _time.sleep(2)
                        self.paper.close_only_check(self.gw, self.sleeve, log=self.log)
                elif self.paper.close_only_working(self.gw, self.sleeve):
                    _time.sleep(2)
                    self.paper.sync_fills(self.gw)
                    self.paper.close_only_excess(self.gw, self.sleeve, log=self.log)
            except Exception as e:              # noqa: BLE001
                (self.log or (lambda m: print(m, file=sys.stderr)))(f"{self.sleeve}: close_only check after placing failed: {e}")
        return notes

    # ---------------------------------------------------------------- close_only v2.1 (DESIGN A and B)
    def _co_legs(self):
        """(this sleeve's open orders at IBKR, {(symbol, action): close_only legs}) with each leg's rem, groups and
        whether its cancel is pending (it can still fill)."""
        open_rows = self.paper.open_orders(self.gw, self.sleeve)
        asked = self.paper.cancel_requested(self.sleeve)
        legs = {}
        for w in self.paper.close_only_working(self.gw, self.sleeve, open_rows=open_rows):
            legs.setdefault((w["symbol"], w["action"]), []).append(
                {"ref": w["ref"], "rem": self.paper._left(w), "groups": co.groups(w.get("order_type"), w.get("tif")),
                 "span": co.leg_span(w),
                 "pending": w.get("status") == "PendingCancel" or w["ref"] in asked, "key": ("", 0)})
        return open_rows, legs

    def _co_order(self, o, s, notes, legs, open_rows, placed, co_err, now_pos, sent_syms, quotes):
        """One close_only order under v2.1: True when it was held or not sent (its note added), False when it goes on to
        be placed. With an order earlier in this submit in the same symbol accepted, the 2-second re-read of 17 Nov runs
        first (its results are left in self._co_now_pos, _co_open and _co_legs_now for act)."""
        tag = f"{o['action']} {o['quantity']} {s} {o['type']}"
        self._co_now_pos, self._co_open, self._co_legs_now = now_pos, open_rows, legs
        unread = co_err is not None and getattr(self, "_co_unread", False)
        if co_err is None and s in sent_syms:
            try:                                # a market entry usually fills within seconds: wait 2 s, then read the open
                _time.sleep(2)                  # orders and the fills again, in that order (17 Nov's recheck)
                open_rows, legs = self._co_legs()
                self._co_open, self._co_legs_now = open_rows, legs
                self.paper.sync_fills(self.gw)
                now_pos = {k: v["quantity"] for k, v in self.paper.book(self.sleeve)["positions"].items()}
                self._co_now_pos = now_pos
                sent_syms.discard(s)            # only after a re-read that worked (the review of 20 Nov)
            except Exception as e:              # noqa: BLE001 - the orders, the fill sync or the book (the Researcher's words)
                co_err = (f"your orders, fills and position could not all be re-read, so it could not be checked "
                          f"({type(e).__name__}: {str(e)[:120]})")
        h = now_pos.get(s, 0)
        ents = self._co_entries(o, s, open_rows, placed, unread)
        holdable = ents and not co.is_auction(o["type"], o["tif"])
        if co_err is not None:                  # the orders or fills not read: held with no E or H (P 0; the third
            if holdable:                        # review of 25 Nov: H from an unsynced book could count another order)
                return self._co_hold(o, s, h, ents, notes, quotes, placed, exact=False)
            notes.append(f"{tag} (close_only) not sent: {co_err}")
            return True
        now = self.paper._now()
        ins = self.paper._session(now)
        grp = co.reach(o["type"], o["tif"], ins, o["action"], o.get("limit"), o.get("stop"))   # a Span outside (5 Dec)
        ok, why, c, g = co.fits(o["quantity"], h, o["action"], legs.get((s, o["action"]), []), grp)
        if ok:
            return False
        if holdable:
            return self._co_hold(o, s, h, ents, notes, quotes, placed)
        if why == "side":
            notes.append(f"{tag} (close_only) not sent: your position in {s} is {h:+g} counting fills so far, so it would "
                         + ("open a position" if not h else "add to it"))
        else:                                   # one wording for every group (the Researcher, 20 Nov: two labels were wrong)
            hrs = co.outside_hours(o["type"], ins, self.paper._close(now.date())) if c > co.EPS else None
            notes.append(f"{tag} (close_only) not sent: your position in {s} is {h:+g} counting fills so far, "
                         + ((CO_OUT_NOTE.format(hours=hrs, room=co.fmt(max(0.0, abs(h) - c)), q=co.fmt(o["quantity"]))
                             if hrs else
                             f"and your close_only orders there that could fill with it already cover {co.fmt(c)}, ")
                            if c > co.EPS else "")
                         + "so it would close more than you hold")
        return True

    def _co_entries(self, o, s, open_rows, placed, unread):
        """[(ref, 'BUY 100 SMH LMT')]: the sleeve's orders, not close_only, in s on the opposite action that are still
        working at IBKR (CANCEL-PENDING included), this submit's among them. unread: the open orders could not be read,
        so this submit's accepted entries stand in for them."""
        ea = "BUY" if o["action"] == "SELL" else "SELL"
        closers = self.paper.close_only_refs(self.sleeve)
        out = []
        if unread:
            for ref, e in placed:
                if e["symbol"] == s and e["action"] == ea and ref:
                    out.append((ref, f"{ref} {e['action']} {e['quantity']} {s} {e['type']}"))
            return out
        for w in open_rows:
            if w.get("symbol") == s and w.get("action") == ea and w.get("ref") not in closers:
                out.append((w["ref"], f"{w['ref']} {self.paper._desc(w)}"))
        return out

    def _co_hold(self, o, s, h, ents, notes, quotes, placed=(), exact=True):
        """Record o as a held exit (paper.place with held=...): nothing goes to the broker; the check releases it. Each
        entry's fills at the hold are its snapshot; an entry placed in this submit starts at 0, so the shares it filled
        during the 2-second re-read count for the exit (the review of 20 Nov: cand2's FIS of 17 Nov, 300 of 363)."""
        rf = self.paper.ref_fills()
        new = {ref for ref, _ in placed}
        typ, tif, limit, aux, fields = broker_form(o)
        q = quotes.get(s, {})
        arrival = {k: q.get(k) for k in ("bid", "ask", "last", "close", "last_time")} if q else None
        snap = {ref: (0.0 if ref in new else rf.get(ref, 0.0)) for ref, _ in ents}
        # E, what the entries had left to fill at the hold, fixed here (the Researcher's rule of 24 Nov 2026): each entry's
        # size at IBKR (this submit's from the model's order if IBKR's row is not read) less its snapshot; and H, the
        # shares held now on the exit's closing side less the entries' own fills since their snapshots (an entry of this
        # submit that filled during the 2-second re-read; the review of 25 Nov). Once its entries have ended, the check
        # adds P = min(quantity - E, H) for shares already held. An entry whose size is unknown leaves E out: P is 0.
        size = {w["ref"]: w.get("quantity") for w in (getattr(self, "_co_open", None) or []) if w.get("ref")}
        for ref, e in placed:
            if ref and size.get(ref) is None:
                size[ref] = e.get("quantity")
        try:
            left = sum(max(0.0, float(size[ref]) - float(snap[ref])) for ref in snap)
        except (KeyError, TypeError, ValueError):
            left = None
        own = sum(max(0.0, rf.get(ref, 0.0) - snap[ref]) for ref in snap)
        side = abs(float(h)) if (o["action"] == "BUY" and h < 0) or (o["action"] == "SELL" and h > 0) else 0.0
        had = max(0.0, side - own)
        held = {"after": snap, **({"left": left, "had": had} if left is not None and exact else {})}
        r = self.paper.place(self.gw, self.sleeve, s, o["action"], o["quantity"], typ, limit, aux, tif, arrival=arrival,
                             probs={"p_fill": o["p_fill"], "p_win": o["p_win"]}, close_only=True, held=held, **fields)
        notes.append(f"{o['action']} {o['quantity']} {s} {o['type']} (close_only) held as {r['ref']}: your position in {s} is "
                     f"{h:+g} counting fills so far; it waits for " + ", ".join(d for _, d in ents)
                     + ("" if exact else " (your orders or fills could not be read, so shares you already held are not "
                                         "counted for it)"))   # the Researcher's words, 25 Nov
        return True
