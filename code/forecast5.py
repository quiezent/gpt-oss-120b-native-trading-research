"""ML5.0 of the forecast tool: ML4.2 unchanged, plus one line about the sleeve's whole book (the Trading Model Researcher's
briefs of 30 Nov 2026, runs/ml/research/week8/ml5/BRIEF.md, BRIEF2.md and BRIEF3.md; the later wins). A new version
is a new module (ml_tools.py's docstring): forecast4.py and its files do not change, and every attribute the desk reads
from a tool module is forecast4's unless named here.

What is new:
  - run(..., book=None): with book None the text is forecast4.run's, byte for byte. With a book (book_of's dict) the first
    forecast table of a look ends with book_line(book) on its own line, after the last row and before the blank line and
    the track record; a call that returns no table, or the record alone, gets no line. With a book, the record served is
    this module's TRACK_RECORD (forecast4's plus the book bullet).
  - book_line(book): a pure function of the book and the daily bars (trader._daily, the desk's own reader of data/bars;
    no gateway, no clock, no network).
  - book_of(state, today, close_hhmm, next_open, look_hhmm): the book from a look's state (PaperWorld.state's dict),
    JSON-serialisable.
  - A failure anywhere in the book line costs the line, never the call: run returns forecast4's text (and forecast4's
    record) unchanged and reports the failure through LOG (one line).
The words are the Researcher's, in the constants below; do not reword them here.

Rules (BRIEF2's decisions): the history sentence prints whenever at least one name is kept and N is at least 120 (no
band); it names the window by its end ({end}, the window's last session); money is whole dollars always; a percentage
that rounds to zero prints 0.0% with no sign; the left-out share is unsigned, "under 0.1%" when it rounds to zero; a b
that rounds to zero prints BOOK_BETA_ZERO; BOOK_NEXT prints only when look_hhmm is given and is 09:30 or later (and
close_hhmm, next_open are given and the hours are above 0); no line when a held name is priced at cost; a figure that
is not finite is a failure (logged); the once-a-look slot is taken only when a line was inserted. DESC_MEASURED and
RECORD_MEASURED are appended only once DESC_MEASURED_FIGURES and BOOK_RECORD_FIGURES are filled (dicts of their fields).

BRIEF3's decisions (third pass; BRIEF3 wins where the briefs differ): a held position (non-zero quantity) whose close is
None, not a finite number or not above 0 is a failure (no line; run serves forecast4's text and LOG gets one line), not
a dropped name; when no held name is kept the line carries BOOK_NOHIST in the place of the history sentence (a line of
the head and BOOK_NOHIST alone is still made); a left-out share that rounds to 100.0% while a name is kept prints
"over 99.9%"; the left-out, record and measured words are BRIEF3's.

BRIEF4's decisions (fourth pass; BRIEF4 wins where the briefs differ): BOOK_RECORD's betas sentence names the shrunk set as
the stocks of the validated universe; when a name is kept but SPY's own bars lack a usable bar inside the window, it is a
failure (no line; run serves forecast4's text and LOG gets one line); a held position whose quantity is not a finite
number (None, NaN, a bool, a string) is a failure as an unpriced one is, and a quantity of exactly 0 is still skipped.

BRIEF5's decisions (fifth pass; BRIEF5 wins where the briefs differ): {q} is the volatility-scaled 5th percentile (eval/'s
E3, computed as eval/eval_ml5.py computes it): the EWMA (decay 0.94, mean zero) of the book's own nightly moves (% of value)
over its contiguous run of valid nights ending at the window's end (sessions before the look's date), initialised on the
mean square of the run's first 20 nights; each window night scaled by sigma_now / sigma_then; numpy.percentile 5 of the
scaled nights (at least 60 with a finite sigma above 0). When it cannot be computed the history sentence is BOOK_HIST_NOQ
(no 5th-percentile clause) and nothing is logged. The byte copy of the module before this change is
forecast5_d5ea6a73.py. The words BOOK_HIST, BOOK_HIST_NOQ, BOOK_RECORD, DESC_MEASURED, RECORD_MEASURED are BRIEF5's.

BRIEF6's decisions (sixth pass; BRIEF6 wins where the briefs differ; the byte copy before it is forecast5_df2d415e.py):
  - {q95}: numpy.percentile 95 of the same scaled nights, from the same call (_e3) that makes {q}.
  - earn_read(gw, text, book): which held names have an earnings release on ML4's night (forecast3._earn on the note
    events.note builds, the row made offline from the files events.live reads: the archive, events' own cached
    submissions copy and the Alpha Vantage snapshot, none dated after today; no gateway call, no network, no write).
    run calls it only when a line is about to be made and passes its result to book_line; "na" (no model, no ML4
    document, its night not starting today, or any exception) prints BOOK_EARN_NA and logs one line.
  - book_parts(book, earn=None), book_line(book, earn=None): None makes no earnings clause (every earlier caller); a
    reporting held name with a multiple m = forecast3.multiplier(M, kind, False)[1] other than 1 is named, and the two
    percentiles are given again on the book's run with that name's dollars times m on every night, unless a reporting
    name is left out of the history, the history is BOOK_HIST_NOQ or BOOK_NOHIST, or they cannot be computed.

BRIEF7's decisions (seventh pass; BRIEF7 wins where the briefs differ; the byte copy before it is forecast5_7eaf8a92.py):
  - the widened percentiles replace BRIEF6's scaling: for each reporting kept name i (multiple m_i), q5_i, q95_i are _e3 of
    _book_run on that name alone (window n); A2 = sum (m_i**2 - 1) * q5_i**2, B2 = sum (m_i**2 - 1) * q95_i**2;
    qe = q - (sqrt(q**2 + A2) - |q|), qe95 = q95 + (sqrt(q95**2 + B2) - |q95|) (eval/split/events_score.py's E5q, H5q),
    so qe <= q and qe95 >= q95 always. Also left out when a reporting kept name's own percentiles cannot be computed.

ML5.2 (Thu 10 Dec 2026; the byte copy before it is checks/frozen_earnnote_d123b94e/forecast5.py): earn_read also reads a
held stock outside the validated universe (_outside_stock): its kind is forecast3._earn on forecast._calendar_clause for
the book's today and look time on the same snapshot (_av_snapshot), so it reports ("earn", the calendar's multiple) exactly
when its forecast row's note would raise gap1 for the night. ML5.3 (the Researcher's specification of 10 Dec): the
stock test is forecast.outside_stock, shared with the row, and a cost-only row (a time cap, or too few traded
sessions) carries the same clause (forecast._cost_only_line), so ML5.2's known exception is gone; a cost-only row with
gap1 "na" still names the date. A name whose cost read failed has a "not covered (...)" row with no gap1 and no clause,
and the line still names it (the ML5.3 review; 0 such held names on the record). The widening is BRIEF7's, unchanged: it needs the name's own
daily bars (trader._daily, data/bars) with an unbroken run of 120 nights; an outside name without them is left out of the
history and the sentence then names it without the widened figures (as for any reporting name left out).

ML5.4 (from Thu 17 Dec 2026; the rules, backtests and decisions: week8/DECEMBER_PREREG.md, section "ML5.4"; the words:
week8/ml54/words.py, copied below unchanged; the byte copy before it is checks/frozen_dec_331359fb/forecast5.py). The book
may carry "last_day" (YYYY-MM-DD; live.book_for adds it on a day the sleeve's end is told, live.end_told, before its last
day). N is the number of sessions after the book's today through last_day on events.calendar()'s list (the module's own
session calendar, as forecast3.next_session reads it); today must be a session before last_day, and last_day a session.
  - T (toend_line): with 2 <= N <= 6, every forecast table of a call (not once a look) ends with TOEND_LINE, after the last
    row and before the book line. One item per row with a numeric vol20 above 0 (the vol20% column, found by the header),
    in row order; none for a "not covered" line, a cost-only row (its vol20 is na), a bond, credit or currency fund (its
    note carries bondfx's clause "bond, credit or currency fund", or its symbol is one of bondfx.GROUPS), a fund outside
    the validated universe (OUTSIDE_FUND_WORDS in its note) or a leveraged, inverse or volatility product
    (LEVERAGED_WORDS). Figures: q * vol20 / 100 / sqrt(252) * sqrt(N) * 100, formatted as the table's ± figures (round to
    2 decimals, then :g). TOEND_ITEM_EARN when the row's note gives an earnings date that falls, or may fall, between
    today's close and the last day's close (toend_earn_day; the third version of the words, 12 Dec).
  - B (in book_parts): with 2 <= N <= 6 and a name kept, BOOK_END (BOOK_END_NOQ without the scaled figures) after the
    next-open sentence; _to_end is week8/ml54/bt_book/book_to_end.py's book_to_end, lifted.
  - E (in book_parts, from earn_read's "ahead"): with N >= 1, BOOK_AHEAD after B (or after the next-open sentence), the
    held names whose row note (built as for tonight's read) matches forecast3.CAL or EST with a date later than the next
    session's open and on or before last_day; BOOK_AHEAD_NA when the read fails as tonight's does.
  - A failure in T, B or E costs that piece only (one LOG line), never the table, the book line or the call. Without a
    last_day every output is ML5.3's, except the description (DESC_END; DESC_SESSION_OLD replaced by DESC_SESSION_NEW)
    and the record (three bullets; RECORD_OLD_HALF replaced by RECORD_NEW_HALF), which run() now serves with or without
    a book (a sleeve's last day has none).
"""

import copy
import csv
import json
import math
import re
import sys
import threading
from datetime import date, datetime, time as dtime, timezone
from zoneinfo import ZoneInfo

import numpy as np

import forecast
import forecast3
import forecast4

VERSION = "ML5.4"                                 # recorded on looks, not shown to models (ML5.1, Thu 10 Dec 2026, a fix: forecast._flags
                                                  # names an Alpha Vantage calendar report on a stock outside the validated universe;
                                                  # ML5.2, Thu 10 Dec 2026: such a report with a time of day raises gap1 as for a
                                                  # validated name, and the book line's earnings sentence covers a held outside stock;
                                                  # ML5.3, Fri 11 Dec 2026, a fix: one stock test for the row and the book line, and
                                                  # an outside stock's cost-only row gets the calendar clause;
                                                  # ML5.4, from Thu 17 Dec 2026, three additions approved by Clayton (12 Dec):
                                                  # on a told day before the sleeve's last day (the book's last_day), a to_end
                                                  # line after each table, the book to the last day and the held names'
                                                  # earnings dates up to it in the book line; DECEMBER_PREREG.md, "ML5.4")
ET = ZoneInfo("America/New_York")
forecast.LOG = lambda msg: LOG(msg)              # ML5.1: forecast._flags's failed calendar reads go where this module's lines go

# ---------------------------------------------------------------- the words (the Researcher's; character for character)
BOOK_HEAD = "book (your whole sleeve as it is now; working orders are not counted):"
BOOK_BETA = ("beta-weighted net {b}x of its value: by its betas, each 1% SPY rises at the next open moves the sleeve by "
             "about {up} and each 1% it falls by about {down}.")
BOOK_BETA_ZERO = "beta-weighted net 0.00x of its value."
BOOK_HIST = ("With today's positions held fixed over the {n} nights up to the {end} open, its move from one close to the "
             "next open ranged from {lo} (after the {lo_date} close) to {hi} (after the {hi_date} close) of the "
             "sleeve{left}; scaled to its volatility of recent nights, its 5th-percentile night is {q} and its "
             "95th-percentile night {q95}; over the same {n} nights SPY's own close-to-open move ranged from {spy_lo} to "
             "{spy_hi}.")
BOOK_HIST_NOQ = ("With today's positions held fixed over the {n} nights up to the {end} open, its move from one close to "
                 "the next open ranged from {lo} (after the {lo_date} close) to {hi} (after the {hi_date} close) of the "
                 "sleeve{left}; over the same {n} nights SPY's own close-to-open move ranged from {spy_lo} to {spy_hi}.")
BOOK_NOHIST = ("No history: no name it holds has an unbroken run of 120 nights of daily bars up to the latest "
               "session.")
BOOK_LEFT_ONE = " (1 name, {share} of its gross, is left out: its daily bars are too few, have a gap or stop early)"
BOOK_LEFT_MANY = (" ({k} names, {share} of its gross, are left out: their daily bars are too few, have a gap or stop "
                  "early)")
BOOK_NEXT = "The next open is {next} 09:30 ET, {hours} hours after today's {close} ET close."
BOOK_DESC = ("When your sleeve holds positions, the first forecast table of a look can end with a book line: what a 1% "
             "move of SPY at the next open does to the whole sleeve by its betas, and how far the sleeve moved from one "
             "close to the next open with today's positions held fixed over past nights. It is arithmetic on the "
             "state's betas and history; it forecasts nothing.")
BOOK_EARN_ONE = "Earnings release dated between the {d0} close and the {d1} open: {names}, {share} of its gross"
BOOK_EARN_MANY = "Earnings releases dated between the {d0} close and the {d1} open: {names}, together {share} of its gross"
BOOK_EARN_Q_ONE = "; widened for the larger move gap1's multiple gives that name on such a night, the book's 5th-percentile night is {qe} and its 95th-percentile night {qe95}."
BOOK_EARN_Q_MANY = "; widened for the larger moves gap1's multiples give those names on such a night, the book's 5th-percentile night is {qe} and its 95th-percentile night {qe95}."
BOOK_EARN_END = "."
BOOK_EARN_NA = "Whether an earnings release of a name it holds is dated for tonight could not be read."
DESC_EARN = " When the earnings date this tool holds for a held name is today after the close or the next session before the open, the line names it and, where its history allows, gives the two percentiles again, widened for that name's larger move on such a night by gap1's multiple."
DESC_MEASURED = " Computed after the fact: in a rolling backtest ({bn} book-nights on {bnn} nights, each a recorded book held fixed on an earlier night) the book's move at the next open was below the line's 5th-percentile figure on {pr} of them, above its 95th-percentile figure on {ph} and below its worst past night on {pw}; on nights when SPY itself moved more than 1.5% either way from close to open it was below the 5th-percentile figure on {pbig}; on nights when a name of the book had an earnings release it was below the 5th-percentile figure on {pe} and above the 95th on {peh} without the widening, {pes} and {pesh} with it (gap1's multiple was fitted on most of those nights); over {n} sleeve-nights from {d0} to {d1} the sleeve's real move was below the 5th-percentile figure on {pq} and below the worst past night on {pl}."
RECORD_EARN = " The 95th-percentile night is computed as the 5th is. When the earnings date this tool holds for a held name is today after the close or the next session before the open (the Alpha Vantage calendar's date, whose accuracy was not measured, else, for a name of the validated universe, our own estimate of the date; it is read from the tool's files as last saved, so a filing since then can be missed; for a stock outside that universe the line uses only a calendar date with a time of day), the line names it and gives the two percentiles again, each moved outward. For each such name its own percentile night is computed as the book's is, for its position alone, and multiplied by the square root of m squared less one, m being the median multiple gap1 applies to such a night ({me} with a calendar date, {me1} with our estimate); the book's percentile is then moved outward by the amount that combining its size with these as the square root of the sum of their squares adds to that size, which treats the name's extra move as independent of the book's ordinary night. The widened figures are left out when such a name is among the names left out of the history or the percentiles cannot be computed."
RECORD_EVENTS = " The book's move was above the 95th-percentile figure on {ph} of the backtest's book-nights and on {rh} of the {n} sleeve-nights ({prh}). On the {en} book-nights of the backtest when a name of the book had an earnings release ({enn} nights; release times from SEC filings, and from the Alpha Vantage calendar for opens from 19 Oct 2026) the move was below the 5th-percentile figure on {pe} and above the 95th on {peh}; with the widening, on {pes} and {pesh}; where those names were 15% or more of the book's gross, {pe15} and {peh15} without the widening and {pes15} and {pesh15} with it. On those of them with the open from 19 Oct 2026 ({ena} book-nights on {enna} nights): {pea} below and {peah} above without the widening, {pesa} and {pesah} with it, against {pna} and {pnah} on that period's nights without a release. On the {rn} of the {n} sleeve-nights with such a release ({rnn} nights) the real move was below the 5th-percentile figure on {ra} without the widening and on {rb} with it, and the widened figure's quantile loss was {rql} times the other's: it was wider than those nights needed. gap1's multiple was fitted on nights up to the 6 Nov 2026 open, which are most of the backtest's, so the widened figures are partly in-sample. The widening was scored with the multiple for a calendar date only, on the nights the releases came; the smaller multiple for our own date estimate was not scored for the book."
BOOK_RECORD = "- book line: arithmetic on the sleeve's beta-weighted net, and the history of today's positions held fixed on each name's own daily bars (close to next open, up to 500 nights; a weekend or holiday counts as one night; a name without an unbroken run of at least 120 nights of bars up to the window's end is left out, and the line says so). The 5th-percentile night is taken from the past nights after scaling each by the book's volatility now over its volatility then (an exponentially weighted standard deviation of its nightly moves, decay 0.94; the first 20 nights of a book's history only start that measure and are not counted), so it widens after large recent nights and can lie beyond the worst night as printed. The betas are the state's: a 60-session beta to SPY for each name, shrunk one third toward 1 for a stock of the validated universe, unshrunk for an ETF and for a name outside it, and 1.0 where a name has none. It forecasts nothing: it does not say what the next open will be."
RECORD_MEASURED = " After the fact, in a rolling backtest of {bk} recorded books, each held fixed over earlier nights ({bn} book-nights on {bnn} nights, which overlap; names left out of the history are left out of the move), the book's move at the next open was below the 5th-percentile figure on {pr} and below the worst past night on {pw}; on the nights when SPY itself moved more than 1.5% either way from close to open it was below the 5th-percentile figure on {pbig}. On {n} sleeve-nights from {d0} to {d1} ({nn} distinct nights; no sleeve saw the line then) the sleeve's real move was below the 5th-percentile figure on {a} ({pa}) and below the worst past night on {c} ({pc}), the {c} after the closes of {dates}. With SPY's realised move, the beta arithmetic missed the book's move by {errb} of the sleeve at the median in the backtest (correlation {rb}; betas rebuilt from daily bars) and the real move by {err} on the {n} sleeve-nights (correlation {r}; {r0} on the {n0} of them before the {dcut} close)."
DESC_MEASURED_FIGURES = {'bn': '48,049', 'bnn': 279, 'pr': '5.3%', 'ph': '6.1%', 'pw': '0.3%', 'pbig': '36%', 'pe': '11.9%', 'peh': '14.7%', 'pes': '5.7%', 'pesh': '8.4%', 'n': 220, 'd0': '14 Oct', 'd1': '24 Nov 2026', 'pq': '9%', 'pl': '3%'}    # filled by fill_figures.py (track/track.json, eval/eval.json, eval/split/events.json, ml4_gap1_model.json)
RECORD_EARN_FIGURES = {'me': '6.4', 'me1': '2.7'}    # filled by fill_figures.py (track/track.json, eval/eval.json, eval/split/events.json, ml4_gap1_model.json)
RECORD_EVENTS_FIGURES = {'ph': '6.1%', 'rh': 10, 'n': 220, 'prh': '5%', 'en': '4,820', 'enn': 171, 'pe': '11.9%', 'peh': '14.7%', 'pes': '5.7%', 'pesh': '8.4%', 'pe15': '21.6%', 'peh15': '27.9%', 'pes15': '4.4%', 'pesh15': '9.6%', 'ena': '867', 'enna': 25, 'pea': '8.9%', 'peah': '27.3%', 'pesa': '6.0%', 'pesah': '19.4%', 'pna': '8.9%', 'pnah': '9.1%', 'rn': 54, 'rnn': 15, 'ra': 3, 'rb': 2, 'rql': '1.18'}    # filled by fill_figures.py (track/track.json, eval/eval.json, eval/split/events.json, ml4_gap1_model.json)
BOOK_RECORD_FIGURES = {'bk': 220, 'bn': '48,049', 'bnn': 279, 'pr': '5.3%', 'pw': '0.3%', 'pbig': '36%', 'n': 220, 'd0': '14 Oct', 'd1': '24 Nov 2026', 'nn': 28, 'a': 19, 'pa': '9%', 'c': 7, 'pc': '3%', 'dates': '5 Nov and 20 Nov 2026', 'errb': '0.4%', 'rb': '0.70', 'err': '0.8%', 'r': '0.87', 'r0': '0.41', 'n0': 181, 'dcut': '20 Nov'}    # filled by fill_figures.py (track/track.json, eval/eval.json, eval/split/events.json, ml4_gap1_model.json)

# ---------------------------------------------------------------- ML5.4's words (week8/ml54/words.py; character for character)
TOEND_LINE = (
    "to_end ±(10-90): the size of each symbol's move from today's close to the close of {last}, your sleeve's last day "
    "({n} sessions after today), up or down, median and 10-90% range, % of the price: {items}")
TOEND_ITEM = "{sym} {q50}({q10}-{q90})"
TOEND_ITEM_EARN = "{sym} {q50}({q10}-{q90}), not adjusted for the earnings date {day} in its note"
TOEND_Q = {2: (0.1088, 0.5949, 1.5992), 3: (0.1110, 0.6037, 1.6140), 4: (0.1129, 0.6088, 1.6056),
           5: (0.1136, 0.6125, 1.6059), 6: (0.1135, 0.6161, 1.6056)}
BOOK_END = (
    "Held fixed to the close of {last}, your sleeve's last day ({n} sessions after today): over the {w} windows of "
    "{n} sessions up to the {end} close, the sleeve's move with today's positions from one close to the close {n} "
    "sessions later ranged from {lo} (from the {lo_date} close) to {hi} (from the {hi_date} close) of the "
    "sleeve{left}; scaled to its volatility of recent days, its 5th-percentile window is {q} and its 95th-percentile "
    "window {q95}. The windows overlap, and the figures are not adjusted for an earnings date inside the {n} "
    "sessions.")
BOOK_END_NOQ = (
    "Held fixed to the close of {last}, your sleeve's last day ({n} sessions after today): over the {w} windows of "
    "{n} sessions up to the {end} close, the sleeve's move with today's positions from one close to the close {n} "
    "sessions later ranged from {lo} (from the {lo_date} close) to {hi} (from the {hi_date} close) of the "
    "sleeve{left}. The windows overlap, and the figures are not adjusted for an earnings date inside the {n} "
    "sessions.")
BOOK_AHEAD = ("Earnings dates of held names in this tool's notes, later than the {d1} open and on or before {last}: "
              "{items}.")
BOOK_AHEAD_ITEM = "{sym} {day} {when} ({src}), {share} of its gross"
BOOK_AHEAD_NA = "Whether a held name has an earnings date on or before its last day could not be read."
DESC_END = (
    " On the days your sleeve has been told its last day, up to two sessions before it, a forecast table also ends with "
    "a to_end line, the size of the move from today's close to the last day's close for each of its symbols that has "
    "that figure, and the book line adds how far the whole sleeve moved over as many sessions with today's positions "
    "held fixed. Up to the day before the last day the book line also lists earnings dates of held names later than "
    "the next session's open and on or before the last day, when this tool's note times the date before the open or after the close. On a "
    "half day (13:00 ET close), when the table is as of the close before it, a header line "
    "says how range1, next60 and rest_of_day are scaled to the short session.")
DESC_SESSION_OLD = "next60 and rest_of_day ±(10-90), 09:30-16:00 ET:"
DESC_SESSION_NEW = "next60 and rest_of_day ±(10-90), 09:30-16:00 ET (to 13:00 ET on a half day):"
RECORD_OLD_HALF = "ETFs and half-days were not validated."
RECORD_NEW_HALF = "ETFs were not validated; half days are in the half-day item below."
RECORD_TOEND = (
    "- to_end line: for a stock, or an ETF of the validated universe, whose note does not say bond, credit or currency "
    "fund: the 10th, 50th and 90th percentile of past moves over that many sessions, measured in units of vol20 as a "
    "daily figure times the square root of the number of sessions, times the vol20 printed in the row. A row whose "
    "note says bond, credit or currency fund, or marks an ETF outside the validated universe (the leveraged, inverse "
    "and volatility products are among those), gets no figure. Computed after the fact on the validated universe (every start day from 29 Aug 2025 to 8 Dec 2026, windows "
    "of 2 to 6 sessions without an earnings release, which overlap; in that test the scale was vol20 as of each close): "
    "the 10-90% range held 80.7% to 81.1% of moves, by horizon; 80.3% to 80.8% for the ETFs that get a figure; 78.3% "
    "for 40 stocks outside the "
    "validated universe, and 72.8% to 75.0% on their last 60 start days. On windows that held an earnings release it "
    "held 54% (2 sessions) to 69% (6 sessions), which is why a name whose note carries an earnings date that falls, or "
    "may fall, between today's close and the last day's close is marked not adjusted. A half day counts as one session.")
RECORD_BOOK_END = (
    "- book line, to the last day: the night sentence's method on closes. The sleeve's move over that many sessions "
    "with today's shares fixed, on each name's own daily bars; each past window is scaled by the book's volatility at"
    " the last close over its volatility at the window's start (the same exponentially weighted measure, on its daily"
    " close-to-close moves); nothing is adjusted for an earnings date inside the window. Computed after the fact, in "
    "a rolling backtest of 220 recorded books, each held fixed on earlier days (240,067 book-windows of 2 to 6 "
    "sessions on 279 start days, which overlap): the move was below the 5th-percentile figure on 5.3% and above the "
    "95th on 6.9%. For windows that started 2 to 6 sessions before the day a book was recorded it was above on 22.0%:"
    " a book is recorded after its names have moved. From the close of the day a book was recorded, held fixed, with "
    "the figure made at the close before as the tool makes it: below on 6.4% and above on 5.5% of 909 book-windows. A"
    " sleeve does not hold its book fixed. The earnings list gives, for each held name, the date this tool's note for"
    " that name carries, by the same read as tonight's sentence, when the date has a time of day before the open or "
    "after the close; an estimate marked overdue, timed during the session or dated on a closed day, and a calendar "
    "date without a time of day, are not listed. A half day counts as one session in the windows.")
RECORD_HALF = (
    "- half day: range1 times 0.55, the median of realised over forecast across the validated universe on 4 past half"
    " days (2,090 name-sessions; 0.549 before rounding). Computed after the fact, each half day scored with the "
    "factor from the other three (0.54 to 0.55): its 10-90% range held 82.6%, with 14.1% above and 3.3% below; "
    "unscaled it held 48.8%. In a row whose note says bond, credit or currency fund, or outside the validated "
    "universe, range1 is not scaled: on the one half day looked at, 27 Nov 2026, realised over printed ran from 0.58 "
    "to 1.09 for 8 such funds, and its median was 0.71 for 92 stocks outside the validated universe (scaled by 0.55 "
    "their range would have held 66.3%, with 33.7% above; unscaled it held 81.5%, with 18.5% below). On 3 past half "
    "days, each scored with the factor from the other two (0.55 to 0.57, and 0.77 to 0.79), rest_of_day, to 13:00 ET,"
    " held 84.2% (10,927 name-looks) and next60 held 81.9% to 87.1% at the looks from 10:00 to 11:30 ET, where it is "
    "given; the code uses 0.56 and 0.78, in every row. At the 12:00 ET look next60 held 51.7%, and at the 09:30 ET "
    "look, in a replay of 27 Nov 2026 with those factors, it printed above rest_of_day, which contains it, on 245 of "
    "521 names (on 282 before rounding). The intraday model was fitted on sessions after two of those three half "
    "days; on the third alone next60 held 81.5% over all its looks and rest_of_day 85.5%. absr1 is not scaled: on the"
    " one past half day with a record, the realised move was 0.70 of the printed figure at the median (518 names).")
TOEND_MIN, TOEND_MAX = 2, 6     # T and B print with 2 to 6 sessions after today through last_day (17-22 Dec 2026)
AHEAD_MIN = 1                   # E prints with 1 or more (17-23 Dec 2026)
BONDFX_WORDS = "bond, credit or currency fund"    # bondfx.clause's opening words: the row's vol20 is the bond and FX model's
COST_ONLY_WORDS = "; cost from live data (rough)"  # forecast._cost_only_line's words: a cost-only row (vol20 na)
# T's rows (words.py, under TOEND_Q), by the code's own classification and the row's own note words:
#  - a row of ML2's cache (the validated universe, lists/universe523.txt: S&P stocks and the ETFs of lists/etfs.txt, no
#    leveraged, inverse or volatility ETF) is a stock or an ETF of the validated universe; its vol20 is the pooled stock and
#    equity-ETF model's, except the 8 listed bond, credit and currency funds (bondfx.GROUPS, whose note opens with
#    BONDFX_WORDS): an item, those 8 aside;
#  - a row scored on request (outside the validated universe) is a fund when IBKR's contract type is ETF or ETN
#    (forecast._is_etf); forecast._flags then writes OUTSIDE_FUND_WORDS into its note, and for a leveraged, inverse or
#    volatility fund (bondfx.LEVERAGED on IBKR's long name) LEVERAGED_WORDS, for a bond, credit or currency fund
#    (bondfx.group) BONDFX_WORDS: no item for any of them. Any other scored row is a stock ("no 8-K earnings correction"):
#    an item.
OUTSIDE_FUND_WORDS = "outside the validated universe (an ETF"      # forecast._flags's words for an ETF or ETN outside it
LEVERAGED_WORDS = "leveraged, inverse or volatility product"       # forecast._flags's words for such a fund
# the earnings dates a row note prints (events.note's calendar and estimate forms; forecast._calendar_clause's outside forms)
NOTE_CAL = forecast3.CAL                                                  # (day, after close|before open)
NOTE_EST = re.compile(r"next earnings est\. (\d{4}-\d{2}-\d{2}) \(([^)]*)\)")    # (day, when | overdue | during session ...)
NOTE_OUT = re.compile(r"Alpha Vantage calendar: earnings (\d{4}-\d{2}-\d{2})(?: (after close|before open)|, time of day not given)")

SESSIONS = 500                  # nights at most (book_range's rule: the last 500 sessions before today)
MIN_SESSIONS = 120              # a name is kept only with an unbroken run of at least this many sessions
Q_PCT = 5                       # numpy.percentile(scaled nights, 5): "its 5th-percentile night is {q}"
Q_HI = 95                       # BRIEF6 item 6: numpy.percentile(scaled nights, 95) beside it: "{q95}"
EARN_WORDS = {"earn": "Alpha Vantage calendar", "earn_e1": "our estimate"}    # forecast3._earn's kinds, as gap1 names them
EW_DECAY = 0.94                 # BRIEF5: the EWMA's decay (eval/eval_ml5.py LAM)
EW_INIT = 20                    # the EWMA starts on the mean square of the run's first 20 nights (eval EW_INIT)
EW_MIN_SCALED = 60              # E3 needs at least this many window nights with a finite sigma above 0 (eval's rule)
OPEN_HHMM = "09:30"             # BOOK_NEXT prints only at a look at or after this (look_hhmm given)
SEEN_CAP = 512


def _log_default(msg):
    try:
        sys.stderr.write(f"forecast5: {msg}\n")
    except Exception:                                   # noqa: BLE001 - logging never costs the call
        pass


LOG = _log_default              # the desk may set it (one call per failure, one line, no newline)


# ---------------------------------------------------------------- the module's own description and record
def _filled(template, figures):
    """template.format(**figures), or None when figures is not a dict, a field is missing, or a brace is left."""
    if not isinstance(figures, dict) or not figures:
        return None
    try:
        s = template.format(**figures)
    except (KeyError, IndexError, ValueError, AttributeError, TypeError):
        return None
    return None if "{" in s or "}" in s else s


def description5(figures=None):
    """BOOK_DESC + DESC_EARN, plus DESC_MEASURED once its figures are filled (never with unfilled braces), then (ML5.4)
    DESC_END."""
    m = _filled(DESC_MEASURED, figures)
    return BOOK_DESC + DESC_EARN + (m or "") + DESC_END


def book_record(figures=None, earn_figures=None, events_figures=None):
    """The record's book bullet: BOOK_RECORD + RECORD_EARN + RECORD_MEASURED + RECORD_EVENTS, each of the three appended
    only once its figures are filled (never with braces)."""
    return BOOK_RECORD + "".join(_filled(t, f) or "" for t, f in ((RECORD_EARN, earn_figures),
                                                                   (RECORD_MEASURED, figures),
                                                                   (RECORD_EVENTS, events_figures)))


# ML5.4: in what ML5 serves, one older phrase of ML4's description and one older sentence of ML4's record are replaced
# (words.py); ML4's own module text (forecast4.DESCRIPTION, forecast4.TRACK_RECORD) is not edited. Each older string must
# occur exactly once in the text it is replaced in: a change of the older text stops the import here.
for _old, _text, _where in ((DESC_SESSION_OLD, forecast4.DESCRIPTION, "forecast4.DESCRIPTION"),
                            (RECORD_OLD_HALF, forecast4.TRACK_RECORD, "forecast4.TRACK_RECORD")):
    if _text.count(_old) != 1:                      # an assert that python -O cannot remove
        raise ImportError(f"ML5.4: {_old!r} occurs {_text.count(_old)} times in {_where}, not once")
DESCRIPTION5 = (forecast4.DESCRIPTION.replace(DESC_SESSION_OLD, DESC_SESSION_NEW) + " "
                + description5(DESC_MEASURED_FIGURES))
SPEC = {"name": forecast4.SPEC["name"], "description": DESCRIPTION5,
        "parameters": copy.deepcopy(forecast4.SPEC["parameters"])}
TRACK_RECORD = (forecast4.TRACK_RECORD.replace(RECORD_OLD_HALF, RECORD_NEW_HALF) + "\n"
                + book_record(BOOK_RECORD_FIGURES, RECORD_EARN_FIGURES, RECORD_EVENTS_FIGURES)
                + "\n" + RECORD_TOEND + "\n" + RECORD_BOOK_END + "\n" + RECORD_HALF)      # ML5.4: three bullets, one a line
compute = forecast4.compute


def __getattr__(name):
    """Every other attribute (direction_column, load_model, TRACK_REF, DIR_LINE ...) is forecast4's."""
    try:
        return getattr(forecast4, name)
    except AttributeError:
        raise AttributeError(f"module 'forecast5' has no attribute {name!r}") from None


# ---------------------------------------------------------------- helpers
def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _num(x):
    """A finite number as it is, else None (JSON-safe: no NaN, no infinity, no bool)."""
    return x if _finite(x) else None


def _day(x):
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    if isinstance(x, str) and re.fullmatch(r"\d{4}-\d\d-\d\d", x):
        return date.fromisoformat(x)
    raise ValueError(f"not a date YYYY-MM-DD: {x!r}")


def _pct(x):
    """One decimal and a sign; a figure that rounds to zero is 0.0% with no sign."""
    s = f"{x:+.1f}"
    return "0.0%" if s in ("+0.0", "-0.0") else s + "%"


def _share(x):
    """The left-out share (printed only while a name is kept, so it is below 100): unsigned, one decimal; under 0.1% when
    it rounds to zero, over 99.9% when it rounds to 100.0 (BRIEF3 item 7)."""
    s = f"{x:.1f}"
    if s in ("0.0", "-0.0"):
        return "under 0.1%"
    return "over 99.9%" if s == "100.0" else s + "%"


def _money(x):
    """Whole dollars always, with a sign: +$4,338, -$221, +$4 ($0 when it rounds to zero)."""
    body = f"{abs(x):,.0f}"
    if body == "0":
        return "$0"
    return ("-" if x < 0 else "+") + "$" + body


def _dmy(k):                                            # "20261120" -> "20 Nov 2026"
    d = date(int(k[:4]), int(k[4:6]), int(k[6:8]))
    return f"{d.day} {d:%b %Y}"


def _held(positions):
    """{symbol: signed dollars} of the positions with a non-zero quantity (quantity * close). A position whose quantity is
    exactly 0 is not held. A quantity that is not a finite number (None, NaN, infinite, a bool, a string) is a failure
    (BRIEF4 item 3), and a held position without a usable price (close None, not a finite number, or not above 0) is a
    failure, not a dropped name (BRIEF3 item 3): each raises, so run serves forecast4's text and logs one line.
    Malformed entries raise."""
    if not isinstance(positions, list):
        raise TypeError(f"book positions is not a list ({type(positions).__name__})")
    out = {}
    for p in positions:
        if not isinstance(p, dict):
            raise TypeError(f"a position is not a dict ({type(p).__name__})")
        s, q, c = p.get("symbol"), p.get("quantity"), p.get("close")
        if _finite(q) and q == 0:                       # a quantity of exactly 0 is not held
            continue
        if not _finite(q):                              # BRIEF4 item 3: a quantity that is not a finite number fails
            raise ValueError(f"{s!r}: quantity {q!r} is not a finite number")
        if not isinstance(s, str) or not s.strip():
            raise ValueError(f"a position has no symbol ({s!r})")
        if not _finite(c) or not c > 0:
            raise ValueError(f"{s}: held without a usable price (close {c!r})")
        if not math.isfinite(q * c) or not math.isfinite(out.get(s, 0.0) + q * c):
            raise ValueError(f"{s}: quantity * close is not finite")
        out[s] = out.get(s, 0.0) + q * c
    return {s: d for s, d in out.items() if d != 0}


def _beta(beta_net, value):
    if not _finite(beta_net):
        return None
    b = f"{beta_net:+.2f}"
    if b in ("+0.00", "-0.00"):
        return BOOK_BETA_ZERO
    up = beta_net * value * 0.01
    if not math.isfinite(up):
        raise ValueError(f"the dollars per 1% of SPY are not finite (b {beta_net!r}, value {value!r})")
    return BOOK_BETA.format(b=b, up=_money(up), down=_money(-up))


def _run_back(b, cal):
    """Sessions back from the window's last session with bars on both ends (book_range's test); a gap ends the run."""
    run = 0
    for i in range(len(cal) - 1, 0, -1):
        prev, cur = b.get(cal[i - 1]), b.get(cal[i])
        if not (prev and cur and prev[1] and cur[0] and cur[1]):
            break
        run += 1
    return run


def _book_run(kept, full, value):
    """The book's nightly moves (% of value) over its contiguous run of valid nights ending at full[-1] (every kept name
    with bars on both ends, book_range's test), oldest first. full: every SPY session before today."""
    xs = []
    for i in range(len(full) - 1, 0, -1):
        tot = 0.0
        for _, d, b, _ in kept:
            prev, cur = b.get(full[i - 1]), b.get(full[i])
            if not (prev and cur and prev[1] and cur[0] and cur[1]):
                return xs[::-1]
            tot += d * (cur[0] / prev[1] - 1)
        xs.append(100 * tot / value)
    return xs[::-1]


def _ewma_sigma(x):
    """sig[k] for k = 0..len(x): the EWMA standard deviation (decay EW_DECAY, mean zero) known before night k, from x[:k];
    NaN until EW_INIT nights are seen, then initialised on their mean square (eval_ml5.ewma_sig on one contiguous run).
    sig[len(x)] is the figure after the last night: sigma now."""
    sig2 = np.full(len(x) + 1, np.nan)
    v, buf = None, []
    for k in range(len(x)):
        if v is not None:
            sig2[k] = v
        if v is None:
            buf.append(x[k] ** 2)
            if len(buf) == EW_INIT:
                v = float(np.mean(buf))
        else:
            v = EW_DECAY * v + (1 - EW_DECAY) * x[k] ** 2
    if v is not None:
        sig2[len(x)] = v
    return np.sqrt(sig2)


def _e3(x, n):
    """E3 (BRIEF5): the window's last n nights of x (% of value) each scaled by sigma_now / sigma_then, then
    numpy.percentile Q_PCT and (BRIEF6 item 6) Q_HI of the same scaled nights: (q5, q95). None when fewer than
    EW_MIN_SCALED nights have a finite sigma above 0, or sigma now is not finite (the history sentence is then
    BOOK_HIST_NOQ)."""
    if len(x) < n:
        raise ValueError(f"the book's run ({len(x)} nights) is shorter than its window ({n})")
    sig = _ewma_sigma(np.asarray(x, float))
    h = np.asarray(x[len(x) - n:], float)
    ss = sig[len(x) - n:len(x)]
    st = sig[len(x)]
    ok = np.isfinite(ss) & (ss > 0)
    if ok.sum() < EW_MIN_SCALED or not np.isfinite(st):
        return None
    scaled = h[ok] * st / ss[ok]
    return float(np.percentile(scaled, Q_PCT)), float(np.percentile(scaled, Q_HI))


def _hist(held, value, today, em=None):
    """(sentence or None, facts). History on the desk's own reader (trader._daily on trader.BARS_DIR): only sessions
    before `today`. A missing bars folder or no SPY bars is a failure (raises). em (BRIEF6): {reporting held name:
    multiple}; facts["qe"] is then (q5, q95) widened as BRIEF7 decision 1 says (each reporting name's own percentile
    times sqrt(m^2 - 1), added in quadrature), or None when a reporting name is left out or a percentile cannot be computed."""
    import trader
    if not trader.BARS_DIR.is_dir():
        raise FileNotFoundError(f"no daily bars folder at {trader.BARS_DIR}")
    today_k = _day(today).strftime("%Y%m%d")
    spy = trader._daily("SPY")
    if not spy:
        raise FileNotFoundError("no SPY daily bars")
    cal = sorted(x for x in spy if x < today_k)[-(SESSIONS + 1):]
    full = sorted(x for x in spy if x < today_k)       # every session before today: the EWMA's run may start earlier
    gross = sum(abs(d) for d in held.values())
    kept, left = [], []
    for s, d in held.items():
        b = trader._daily(s) if len(cal) >= 2 else {}
        run = _run_back(b, cal) if len(cal) >= 2 else 0
        (kept if run >= MIN_SESSIONS else left).append((s, d, b, run))
    facts = {"kept": [s for s, *_ in kept], "left": [s for s, *_ in left], "gross": gross, "sessions": len(cal) - 1}
    if not kept:
        facts["why"] = "no name kept"
        return None, facts
    n = min(run for *_, run in kept)
    if n < MIN_SESSIONS:                                  # cannot happen (kept means run >= MIN_SESSIONS); kept as the rule
        facts["why"] = f"N {n} below {MIN_SESSIONS}"
        return None, facts
    idx = list(range(len(cal) - n, len(cal)))
    if _run_back(spy, cal) < n:                          # BRIEF4 item 2: a failure, not a line without its history
        raise ValueError(f"SPY lacks a usable bar in the window ({n} nights up to {cal[-1]})")
    nights = np.zeros(n)
    for j, i in enumerate(idx):
        for _, d, b, _ in kept:
            nights[j] += d * (b[cal[i]][0] / b[cal[i - 1]][1] - 1)
    spy_m = [100 * (spy[cal[i]][0] / spy[cal[i - 1]][1] - 1) for i in idx]
    if not np.all(np.isfinite(nights)):
        raise ValueError("a night of the history is not finite")
    jlo, jhi = int(np.argmin(nights)), int(np.argmax(nights))
    xrun = _book_run(kept, full, value)
    qq = _e3(xrun, n)                                     # BRIEF5: E3, in % of value; None -> BOOK_HIST_NOQ
    q_pct, q95_pct = (None, None) if qq is None else qq   # BRIEF6 item 6: the 95th from the same call
    q = None if q_pct is None else q_pct * value / 100
    q95 = None if q95_pct is None else q95_pct * value / 100
    k = len(left)
    share = 100 * sum(abs(d) for _, d, *_ in left) / gross if gross else 0.0
    lt = "" if not k else (BOOK_LEFT_ONE.format(share=_share(share)) if k == 1
                           else BOOK_LEFT_MANY.format(k=k, share=_share(share)))
    qe = None                                             # BRIEF7 decisions 1, 2: the widened percentiles (% of value)
    if em:
        rep_left = [s for s, *_ in left if s in em]
        facts["earn_left"] = rep_left
        if q_pct is not None and not rep_left:            # BRIEF7 decision 1: each name alone, added in quadrature
            a2 = b2 = 0.0
            for s, d, b, run in kept:
                if s not in em:
                    continue
                qi = _e3(_book_run([(s, d, b, run)], full, value), n)
                if qi is None:                            # BRIEF7 decision 2: its own percentiles cannot be computed
                    a2 = None
                    break
                a2 += (em[s] ** 2 - 1) * qi[0] ** 2
                b2 += (em[s] ** 2 - 1) * qi[1] ** 2
            if a2 is not None:
                qe = (q_pct - (math.sqrt(q_pct ** 2 + a2) - abs(q_pct)),
                      q95_pct + (math.sqrt(q95_pct ** 2 + b2) - abs(q95_pct)))
    facts.update(n=n, nights=nights.tolist(), lo=float(nights[jlo]), hi=float(nights[jhi]), q=q, q_pct=q_pct,
                 q95=q95, q95_pct=q95_pct, qe=qe,
                 run=len(xrun), lo_date=cal[idx[jlo] - 1], hi_date=cal[idx[jhi] - 1], end=cal[-1], spy=spy_m, share=share,
                 left_clause=lt)                          # ML5.4: B's {left} is this sentence's own clause
    with np.errstate(all="ignore"):                       # an overflow is caught by the finite check below, not warned
        pcts = [float(100 * nights[jlo] / value), float(100 * nights[jhi] / value),
                0.0 if q_pct is None else q_pct, share, min(spy_m), max(spy_m), 0.0 if q95_pct is None else q95_pct,
                0.0 if qe is None else qe[0], 0.0 if qe is None else qe[1]]
    if not all(math.isfinite(x) for x in pcts):
        raise ValueError("a percentage of the history is not finite")
    fields = dict(n=n, end=_dmy(cal[-1]), lo=_pct(pcts[0]), lo_date=_dmy(cal[idx[jlo] - 1]), hi=_pct(pcts[1]),
                  hi_date=_dmy(cal[idx[jhi] - 1]), left=lt, spy_lo=_pct(pcts[4]), spy_hi=_pct(pcts[5]))
    if q_pct is None:                                     # BRIEF5 item 2: no 5th-percentile clause, nothing logged
        facts["noq"] = True
        return BOOK_HIST_NOQ.format(**fields), facts
    return BOOK_HIST.format(q=_pct(pcts[2]), q95=_pct(pcts[6]), **fields), facts


def hours_to_open(today, close_hhmm, next_open):
    """Elapsed hours from `today` at close_hhmm ET to next_open 09:30 ET (a change of clocks counts)."""
    if not isinstance(close_hhmm, str) or not re.fullmatch(r"\d\d:\d\d", close_hhmm):
        raise ValueError(f"close_hhmm is not HH:MM: {close_hhmm!r}")
    a = datetime.combine(_day(today), dtime(int(close_hhmm[:2]), int(close_hhmm[3:])), tzinfo=ET)
    b = datetime.combine(_day(next_open), dtime(9, 30), tzinfo=ET)
    return round((b.astimezone(timezone.utc) - a.astimezone(timezone.utc)).total_seconds() / 3600, 4)


def _next(today, close_hhmm, next_open, look_hhmm=None):
    """BOOK_NEXT, or None. It needs the look's time: with look_hhmm missing it does not print (a wiring omission cannot
    print a false sentence); before 09:30 "the next open" is today's, not next_open's."""
    if look_hhmm is None:
        return None
    if not isinstance(look_hhmm, str) or not re.fullmatch(r"\d\d:\d\d", look_hhmm):
        raise ValueError(f"look_hhmm is not HH:MM: {look_hhmm!r}")
    if look_hhmm < OPEN_HHMM:
        return None
    if close_hhmm is None or next_open is None:
        return None
    h = hours_to_open(today, close_hhmm, next_open)
    if not h > 0:
        return None
    d = _day(next_open)
    return BOOK_NEXT.format(next=f"{d:%a} {d.day} {d:%b}", hours=f"{h:g}", close=close_hhmm)


# ---------------------------------------------------------------- BRIEF6: earnings releases of held names
def _dshort(x):
    """A night's date as BOOK_NEXT prints one: "Mon 30 Nov"."""
    d = _day(x)
    return f"{d:%a} {d.day} {d:%b}"


def _earn_mult(M, kind):
    """BRIEF6 item 2: the median multiple gap1 applies for `kind` (macro never used); 1 when it did not ship."""
    return float(forecast3.multiplier(M, kind, False)[1])


def _now_of(book):
    """The look's time (ET) from the book's today and look_hhmm; the clock when look_hhmm is not given."""
    lk = book.get("look_hhmm")
    if isinstance(lk, str) and re.fullmatch(r"\d\d:\d\d", lk):
        return datetime.combine(_day(book.get("today")), dtime(int(lk[:2]), int(lk[3:])), tzinfo=ET)
    return forecast3._now()


def _subs_cached(events, cik, day_k):
    """events' own cached copy of a company's submissions JSON (events.LIVE_DIR/<YYYYMMDD>/CIK<cik>.json, the newest
    folder not dated after day_k), read only: what events._submissions_live serves without fetching. None if none."""
    for q in sorted(events.LIVE_DIR.glob(f"*/CIK{int(cik):010d}.json"), reverse=True):
        if q.parent.name > day_k:
            continue
        try:
            return json.loads(q.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
    return None


def _av_snapshot(events, day_k):
    """events._confirmed_dates' reading of the newest Alpha Vantage calendar snapshot not dated after day_k."""
    files = sorted(p for p in (events.ROOT / "data" / "av" / "calendar").glob("*.csv") if p.stem <= day_k)
    out = {}
    if files:
        with open(files[-1], newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out.setdefault(r["symbol"].replace("-", " ").replace(".", " "), (r["reportDate"], r.get("timeOfTheDay", "")))
    return out


def _earn_row(events, ef, s, c, F, conf, now):
    """The fields events.note builds a note's earnings clause from, as events.live makes them for symbol s at `now`
    (_earn_info on the item-2.02 times, calendar_fields on the snapshot's row), from the archive (events.filings) and
    events' cached submissions copy; no fetch. Filing times after `now` are left out (a cached copy of a later look)."""
    nt = int(now.timestamp())
    today = now.astimezone(ET).strftime("%Y-%m-%d")
    arch = F.get(s, {"rows": [], "earn": np.array([], np.int64)})
    seen = {a for _, _, a in arch["rows"]}
    earn_t = [int(t) for t in arch["earn"]]
    j = _subs_cached(events, c["cik"], now.astimezone(ET).strftime("%Y%m%d"))
    if j is not None:
        rc = j.get("filings", {}).get("recent", {})
        conv = ef.fetch_convention(rc) or c.get("raw_convention")
        for k in range(len(rc.get("accessionNumber", []))):
            if rc["form"][k] not in ("8-K", "8-K/A") or rc["accessionNumber"][k] in seen:
                continue
            if rc["filingDate"][k] < "2026-09-01":
                continue
            its = {x.strip() for x in (rc.get("items", [""] * (k + 1))[k] or "").split(",") if x.strip()}
            if "2.02" in its:
                earn_t.append(int(ef.accepted_utc(rc, k, conv).timestamp()))
    earn_t = sorted({t for t in earn_t if t <= nt})
    row = {"symbol": s}
    row.update(events._earn_info(np.array(earn_t, np.int64), {}, nt))
    if s in conf and conf[s][0] >= today:
        row.update(events.calendar_fields(conf[s][0], conf[s][1], today, earn_t))
    return row


def _outside_stock(s, as_of):
    """Whether a held name that is not in ML2's cached document is read as a stock outside the validated universe
    (forecast._flags gives a calendar clause only to a stock). ML5.3: forecast.outside_stock, the one test the row and the
    book line share: the newest on-demand document dated on or before as_of, else the desk's ETF list and bondfx by
    symbol, else a stock (ML5.2 read the lists first, then as_of's document only)."""
    return forecast.outside_stock(s, as_of)


def earn_read(gw, text, book):
    """BRIEF6 decision 1: {"night": [d0, d1], "names": {held symbol: "earn" | "earn_e1"}} or {"na": reason}.
    as_of from forecast4's text (its first line, as forecast4._run reads it), sim = hasattr(gw, "forecast_provider");
    the night is forecast4._fc4(as_of, sim)["night"], and it must start on the book's today. A held name reports when
    forecast3._earn(events.note(row), night) gives a kind, row being _earn_row's; of the names in ML2's cached document
    for as_of (forecast.OUT/fc_<as_of>.json, forecast.run's covered names) only those in events' companies.json are
    read. ML5.2: a held name not in that document that _outside_stock counts as a stock reports when
    forecast3._earn(forecast._calendar_clause(name, today, now, snapshot), night) gives a kind; a row the clause cannot
    word costs that name only (one LOG line, not named; forecast._flags gives its row no clause either, so gap1 is not
    raised for it), never the other names' read; so does a name _outside_stock cannot test (one LOG line, not named). gw is
    never called; no network, no file written.
    ML5.4: when the book carries a last_day, the dict also has "ahead": {held symbol: [day, when, kind]} from the same
    notes (_ahead_add: a date forecast3.CAL or EST matches, later than the night[1] open, on or before last_day)."""
    try:
        first = text.split("\n", 1)[0] if isinstance(text, str) else ""
        if not first.startswith("as of the close of "):
            return {"na": "no as-of line in forecast4's text"}
        as_of = first[19:29].replace("-", "")
        sim = hasattr(gw, "forecast_provider")
        forecast4.load_model()
        fc = forecast4._fc4(as_of, sim)
        if fc is None:
            return {"na": "no ML4 forecasts for this close"}
        night = fc.get("night") or [None, None]
        today = _day(book.get("today")).isoformat()
        if not night[0] or night[0] != today:
            return {"na": f"ML4's night starts {night[0]}, not today {today}"}
        held = sorted({p.get("symbol") for p in book.get("positions") or [] if isinstance(p, dict)
                       and isinstance(p.get("symbol"), str) and _finite(p.get("quantity")) and p.get("quantity") != 0})
        import forecast
        rows = json.loads((forecast.OUT / f"fc_{as_of}.json").read_text(encoding="utf-8")).get("forecasts") or {}
        names = {}
        try:                                            # ML5.4: with a last day, each note's dates up to it too (E);
            last = _last_of(book)                       # a malformed one costs E only (book_parts logs it), never
        except Exception:                               # noqa: BLE001 - tonight's read
            last = None
        ahead = None if last is None else {}
        cov = [s for s in held if s in rows]
        out = []                                        # ML5.2: held stocks outside it
        for s in (s for s in held if s not in rows):
            try:
                if _outside_stock(s, as_of):
                    out.append(s)
            except Exception as e:                      # noqa: BLE001 - that name only, logged
                try:                                    # review of 10 Dec: a LOG that raises must not cost the others
                    LOG(f"earnings read: stock test off for {s} ({type(e).__name__}: {str(e)[:120]})".replace("\n", " "))
                except Exception:                       # noqa: BLE001
                    pass
        if cov or out:
            from ml_research import events
            now = _now_of(book)
            conf = _av_snapshot(events, now.astimezone(ET).strftime("%Y%m%d"))
        if cov:
            from ml_research import edgar_fetch as ef
            comp = json.loads((events.EDGAR / "companies.json").read_text())
            F = events.filings()
            for s in cov:
                if comp.get(s) is None:
                    continue
                note = events.note(_earn_row(events, ef, s, comp[s], F, conf, now))
                kind = forecast3._earn(note, night)
                if kind:
                    names[s] = kind
                if ahead is not None:                   # ML5.4 E: the same note
                    _ahead_add(ahead, s, note, night[1], last)
        for s in out:                                   # ML5.2: the clause forecast._flags gives the name's row
            try:
                note = forecast._calendar_clause(s, today, now, conf)
                kind = forecast3._earn(note, night)
            except Exception as e:                    # noqa: BLE001 - as forecast._flags: that name only, logged
                try:                                    # review of 10 Dec: a LOG that raises must not cost the others
                    LOG(f"earnings read: calendar clause off for {s} ({type(e).__name__}: {str(e)[:120]})".replace("\n", " "))
                except Exception:                       # noqa: BLE001
                    pass
                continue
            if kind:
                names[s] = kind
            if ahead is not None:                       # ML5.4 E: the same clause
                _ahead_add(ahead, s, note, night[1], last)
        res = {"night": [night[0], night[1]], "names": names}
        if ahead is not None:
            res["ahead"] = ahead
        return res
    except Exception as e:                              # noqa: BLE001 - the read is lost, never the line
        return {"na": f"{type(e).__name__}: {str(e)[:160]}"}


def _ahead_add(ahead, s, note, d1, last):
    """ML5.4 E: ahead[s] = [day, when, kind] for the earliest date in a held name's row note that forecast3.CAL ("earn",
    the Alpha Vantage calendar) or EST ("earn_e1", our estimate) matches, with a time of day, later than the d1 open (d1
    after close, or a day after d1) and on or before `last`. An estimate marked overdue or timed during the session, a
    calendar date without a time of day and the outside forms that end in forecast.AV_OUTSIDE match neither pattern."""
    hits = []
    for kind, rx in (("earn", forecast3.CAL), ("earn_e1", forecast3.EST)):
        for day, when in rx.findall(note or ""):
            if ((day == d1 and when == "after close") or day > d1) and day <= last:
                hits.append((day, kind != "earn", when, kind))
    if hits:
        day, _, when, kind = min(hits)
        ahead[s] = [day, when, kind]


def _earn_sentence(earn, held, em, kinds, hist, facts):
    """The earnings sentence (BRIEF6's joins) or None."""
    if not kinds:
        return None
    order = sorted(kinds, key=lambda s: (-abs(held[s]), s))
    gross = sum(abs(d) for d in held.values())
    # ML5.4 (review2 week [2]): every held name in the sum is the whole gross, "100%" (_share keeps "over 99.9%" for the
    # left-out clause, where a name is always kept)
    share = "100%" if set(order) == set(held) else _share(100 * sum(abs(held[s]) for s in order) / gross)
    nm =", ".join(f"{s} ({EARN_WORDS[kinds[s]]})" for s in order)
    one = len(order) == 1
    d0, d1 = (_dshort(x) for x in earn["night"])
    head = (BOOK_EARN_ONE if one else BOOK_EARN_MANY).format(d0=d0, d1=d1, names=nm, share=share)
    qe = (facts or {}).get("qe")
    if hist is not None and not (facts or {}).get("noq") and qe is not None and not (facts or {}).get("earn_left"):
        return head + (BOOK_EARN_Q_ONE if one else BOOK_EARN_Q_MANY).format(qe=_pct(qe[0]), qe95=_pct(qe[1]))
    return head + BOOK_EARN_END


def book_parts(book, earn=None):
    """{"line": str or None, "why": reason when None, "beta", "hist", "earn", "next": each sentence or None, "facts"}.
    earn (BRIEF6): None, no earnings clause; earn_read's dict otherwise."""
    if not isinstance(book, dict):
        return {"line": None, "why": "no book"}
    value = book.get("value")
    if not _finite(value) or value <= 0:
        return {"line": None, "why": "value not a finite number above 0"}
    held = _held(book.get("positions"))
    if not held:
        return {"line": None, "why": "no position with a non-zero quantity"}
    at_cost = sorted({p.get("symbol") for p in book["positions"] if p.get("at_cost") is True and p.get("symbol") in held})
    if at_cost:                                         # priced at cost, the book is not "as it is now"
        return {"line": None, "why": f"held at cost, no mark: {', '.join(at_cost)}"}
    beta = _beta(book.get("beta_net"), value)
    em, kinds, ena = {}, {}, None                       # BRIEF6: multiples and kinds of the reporting held names
    if earn is not None:
        try:
            if not isinstance(earn, dict) or "na" in earn:
                raise ValueError(str(earn.get("na") if isinstance(earn, dict) else earn))
            names = earn["names"]
            if len(earn["night"]) != 2 or not isinstance(names, dict):
                raise ValueError("an earnings read without its night or names")
            [_day(x) for x in earn["night"]]
            if names:
                M = forecast4.load_model()
                for s, kind in names.items():
                    if s in held and kind in EARN_WORDS:
                        m = _earn_mult(M, kind)
                        if m != 1 and math.isfinite(m):    # BRIEF6 item 2: a multiple that did not ship: not reporting
                            em[s], kinds[s] = m, kind
        except Exception as e:                          # noqa: BLE001 - the line keeps everything but the clause
            ena = f"{type(e).__name__}: {str(e)[:160]}"
            em, kinds = {}, {}
            if not (isinstance(earn, dict) and "na" in earn):   # earn_read's own "na" is logged by run
                try:
                    LOG(f"earnings clause failed ({ena})".replace("\n", " "))
                except Exception:                       # noqa: BLE001
                    pass
    hist, facts = _hist(held, value, book.get("today"), em or None)
    nohist = BOOK_NOHIST if hist is None and facts.get("why") == "no name kept" else None   # BRIEF3 item 4
    if beta is None and hist is None and nohist is None:
        return {"line": None, "why": "neither the beta sentence nor the history can be made", "facts": facts}
    es = BOOK_EARN_NA if ena is not None else (_earn_sentence(earn, held, em, kinds, hist, facts) if earn else None)
    nxt = _next(book.get("today"), book.get("close_hhmm"), book.get("next_open"), book.get("look_hhmm"))
    bend, ahead = _end_sentences(book, held, value, hist, facts, earn, ena)     # ML5.4 B and E (None without last_day)
    line = " ".join([BOOK_HEAD] + [x for x in (beta, hist or nohist, es, nxt, bend, ahead) if x])
    return {"line": line, "why": None, "beta": beta, "hist": hist, "nohist": nohist, "earn": es, "next": nxt,
            "end": bend, "ahead": ahead, "facts": facts}


def book_line(book, earn=None):
    """The book line (a str with no newline) or None. Pure: the book, the daily bars and (with earn) ML4's model file."""
    return book_parts(book, earn)["line"]


def book_of(state, today, close_hhmm=None, next_open=None, look_hhmm=None, last_day=None):
    """The book dict from a look's state (PaperWorld.state's dict; a look record's "state"). JSON-serialisable: numbers
    that are not finite (and bools) become None; `positions` that is not a list is passed as None (book_line then fails
    and logs). today, next_open: YYYY-MM-DD (a date is turned into its ISO string); close_hhmm: "16:00" or "13:00".
    look_hhmm: the look's ET time "HH:MM"; BOOK_NEXT prints only when it is given and is 09:30 or later. A position the
    state marks at_cost (no mark; priced at its average cost) is carried as at_cost True, and then no line is made.
    last_day (ML5.4): the sleeve's last day (a date or YYYY-MM-DD), given by live.book_for only on a day its end is told
    and before it; carried as "last_day" (ISO string) only when given, so a book without one is ML5.3's dict."""
    if not isinstance(state, dict):
        return None
    iso = lambda d: d.isoformat() if isinstance(d, date) else d
    pos = state.get("positions")
    positions = None
    if isinstance(pos, list):
        positions = [{"symbol": p.get("symbol") if isinstance(p.get("symbol"), str) else None,
                      "quantity": _num(p.get("quantity")), "close": _num(p.get("close")),
                      **({"at_cost": True} if p.get("at_cost") is True else {})} for p in pos if isinstance(p, dict)]
    return {"value": _num(state.get("value")), "positions": positions, "beta_net": _num(state.get("beta_net")),
            "today": iso(today), "close_hhmm": close_hhmm, "next_open": iso(next_open), "look_hhmm": look_hhmm,
            **({"last_day": iso(last_day)} if last_day is not None else {})}


# ---------------------------------------------------------------- ML5.4: the sleeve's last day (T, B, E)
def _log_once(msg):
    try:
        LOG(str(msg).replace("\n", " "))
    except Exception:                                   # noqa: BLE001 - logging never costs the call
        pass


def _last_of(book):
    """The book's last_day as YYYY-MM-DD, None when the book has none (no key, or None). Raises on a malformed one."""
    if not isinstance(book, dict) or book.get("last_day") is None:
        return None
    return _day(book["last_day"]).isoformat()


def n_after(today, last):
    """N: the sessions after `today` through `last` on events.calendar()'s list (the session calendar forecast3.next_session
    reads). None when today is not a session or is not before last. Raises when last is not a session of the list (the
    words name its close)."""
    import bisect
    from ml_research import events
    cal = events.calendar()[0]
    t, l = _day(today).isoformat(), _day(last).isoformat()
    j = bisect.bisect_left(cal, l)
    if j >= len(cal) or cal[j] != l:
        raise ValueError(f"last day {l} is not a session of the calendar")
    i = bisect.bisect_left(cal, t)
    if i >= len(cal) or cal[i] != t or not t < l:
        return None
    return j - i


def _syms(args):
    """The call's symbols as forecast.run reads them (upper case, stripped, first occurrence, at most MAX_SYMBOLS)."""
    syms = (args or {}).get("symbols") or []
    if isinstance(syms, str):
        syms = [syms]
    return list(dict.fromkeys(str(s).upper().strip() for s in syms if str(s).strip()))[:forecast.MAX_SYMBOLS]


def _tok_num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def toend_earn_day(note, today, last):
    """T's earnings mark (words.py, under TOEND_Q): the earliest earnings date the row's note prints, in any form it prints
    with a date (events.note's calendar form "next earnings D (after close|before open; Alpha Vantage calendar)" and
    estimate form "next earnings est. D (before open|during session|after close|closed day|overdue)";
    forecast._calendar_clause's outside forms "Alpha Vantage calendar: earnings D after close|before open ..." and "...
    earnings D, time of day not given ..."), that falls, or may fall, between today's close and the last day's close:
      a date of today ......... only when the note says after close, or gives no time of day
      a date between .......... always (a weekend or holiday date included)
      a date of the last day .. unless the note says after close
      an overdue or past date, a date after the last day: never.
    None when there is none."""
    note = note or ""
    dates = list(NOTE_CAL.findall(note)) + list(NOTE_EST.findall(note)) \
        + [(d, w or None) for d, w in NOTE_OUT.findall(note)]          # w None: the note gives no time of day
    ok = []
    for d, w in dates:
        if w == "overdue":
            continue
        if d == today:
            good = w == "after close" or w is None
        elif today < d < last:
            good = True
        elif d == last:
            good = w != "after close"
        else:                                           # a past date, or a date after the last day
            good = False
        if good:
            ok.append(d)
    return min(ok) if ok else None


def _fmt_pm(x):
    """As the table prints its ± figures (forecast.run's h and forecast3._num): rounded to 2 decimals, then :g."""
    return f"{round(x, 2):g}"


def toend_line(text, args, book):
    """T: TOEND_LINE for the table in `text`, or None (no last day, N outside 2-6, no header row, or no item)."""
    last = _last_of(book)
    if last is None:
        return None
    n = n_after(book.get("today"), last)
    if n is None or not TOEND_MIN <= n <= TOEND_MAX:
        return None
    lines = text.split("\n")
    ci = next((i for i, x in enumerate(lines) if x.startswith(HEADER)), None)
    if ci is None:
        return None
    k = lines[ci].split(" ").index("vol20%")            # the vol20 column (the symbol is the header's first token)
    from ml_research import bondfx
    today = _day(book.get("today")).isoformat()
    syms = _syms(args)
    q10, q50, q90 = TOEND_Q[n]
    items = []
    for x in lines[ci + 1:]:
        if x == "":                                     # the blank line before the record
            break
        s = max((s for s in syms if x == s or x.startswith(s + " ")), key=len, default=None)
        if s is None:
            continue
        rest = x[len(s) + 1:]
        if rest.startswith("not covered") or COST_ONLY_WORDS in rest or BONDFX_WORDS in rest or s in bondfx.GROUPS \
                or OUTSIDE_FUND_WORDS in rest or LEVERAGED_WORDS in rest:
            continue                                    # words.py: no item for these rows (see OUTSIDE_FUND_WORDS)
        toks = rest.split(" ")
        v = _tok_num(toks[k - 1]) if len(toks) >= k else None
        if v is None or not v > 0:
            continue
        sc = v / 100 / math.sqrt(252) * math.sqrt(n) * 100
        f = dict(sym=s, q50=_fmt_pm(q50 * sc), q10=_fmt_pm(q10 * sc), q90=_fmt_pm(q90 * sc))
        day = toend_earn_day(rest, today, last)
        items.append(TOEND_ITEM_EARN.format(day=day, **f) if day else TOEND_ITEM.format(**f))
    if not items:
        return None
    line = TOEND_LINE.format(last=_dshort(last), n=n, items="; ".join(items))
    if "\n" in line:
        raise ValueError("the to_end line has a newline")
    return line


def _toend_safe(text, args, book):
    """toend_line, or None with one LOG line when it fails (the line is lost, never the table)."""
    try:
        return toend_line(text, args, book)
    except Exception as e:                              # noqa: BLE001
        _log_once(f"to_end line failed ({type(e).__name__}: {str(e)[:200]})")
        return None


def _book_run_daily(kept, full, value):
    """The book's daily close-to-close moves (% of value) over its contiguous run ending at full[-1], oldest first
    (_book_run with the session's close in place of its open; bt_book/book_to_end.py's _book_run_daily)."""
    xs = []
    for i in range(len(full) - 1, 0, -1):
        tot = 0.0
        for _, d, b, _ in kept:
            prev, cur = b.get(full[i - 1]), b.get(full[i])
            if not (prev and cur and prev[1] and cur[0] and cur[1]):
                return xs[::-1]
            tot += d * (cur[1] / prev[1] - 1)
        xs.append(100 * tot / value)
    return xs[::-1]


def _to_end(positions, value, bars, sessions, last_close, n_ahead):
    """B's facts: week8/ml54/bt_book/book_to_end.py's book_to_end (the backtested reference), lifted; its _held, _run_back
    and _ewma_sigma are this module's own. move(j, N) = 100 / value * sum_i d_i * (C_i[j+N] / C_i[j] - 1) for every start
    j of the book's unbroken run with j + N <= last_close; lowest and highest plain windows (first on a tie); the 5th and
    95th percentile of the windows scaled by sigma at last_close over sigma at j (None below EW_MIN_SCALED)."""
    if not (_finite(value) and value > 0):
        raise ValueError(f"value {value!r} is not a finite number above 0")
    if not (isinstance(n_ahead, int) and not isinstance(n_ahead, bool) and n_ahead >= 1):
        raise ValueError(f"N {n_ahead!r} is not a whole number of sessions >= 1")
    last_close = str(last_close)
    held = _held(positions)
    full = sorted(s for s in set(sessions) if s <= last_close)
    if not full or full[-1] != last_close:
        raise ValueError(f"last close {last_close} is not a session")
    cal = full[-(SESSIONS + 1):]
    gross = sum(abs(d) for d in held.values())
    kept, left = [], []
    for s, d in sorted(held.items()):
        b = bars.get(s) or {}
        run = _run_back(b, cal) if len(cal) >= 2 else 0
        (kept if run >= MIN_SESSIONS else left).append((s, d, b, run))
    share = 100 * sum(abs(d) for _, d, *_ in left) / gross if gross else 0.0
    facts = {"N": n_ahead, "last_close": last_close, "value": value, "gross": gross,
             "kept": [s for s, *_ in kept], "left": [s for s, *_ in left], "left_share": share}
    if not held:
        facts["why"] = "no position held"
        return facts
    if not kept:
        facts["why"] = "no name kept"
        return facts
    n = min(run for *_, run in kept)
    if n < n_ahead:
        facts["why"] = f"run {n} shorter than N {n_ahead}"
        return facts
    i0 = len(cal) - 1 - n
    starts = list(range(i0, len(cal) - n_ahead))
    w = np.zeros(len(starts))
    for k, s in enumerate(starts):
        for _, d, b, _ in kept:
            w[k] += d * (b[cal[s + n_ahead]][1] / b[cal[s]][1] - 1)
    w = 100 * w / value
    if not np.all(np.isfinite(w)):
        raise ValueError("a window of the history is not finite")
    xrun = _book_run_daily(kept, full, value)
    sig = _ewma_sigma(np.asarray(xrun, float))
    off = len(xrun) - len(cal) + 1
    ss = np.array([sig[s + off] for s in starts])
    st = float(sig[len(xrun)])
    ok = np.isfinite(ss) & (ss > 0)
    jlo, jhi = int(np.argmin(w)), int(np.argmax(w))
    facts.update(n=n, n_windows=len(starts), run=len(xrun), first_start=cal[starts[0]], last_start=cal[starts[-1]],
                 lo=float(w[jlo]), lo_start=cal[starts[jlo]], lo_end=cal[starts[jlo] + n_ahead],
                 hi=float(w[jhi]), hi_start=cal[starts[jhi]], hi_end=cal[starts[jhi] + n_ahead],
                 q5_plain=float(np.percentile(w, Q_PCT)), q95_plain=float(np.percentile(w, Q_HI)),
                 sigma_now=st if math.isfinite(st) else None, n_scaled=int(ok.sum()), q5=None, q95=None)
    if ok.sum() >= EW_MIN_SCALED and math.isfinite(st):
        scaled = w[ok] * st / ss[ok]
        facts["q5"] = float(np.percentile(scaled, Q_PCT))
        facts["q95"] = float(np.percentile(scaled, Q_HI))
    else:
        facts["why_noq"] = f"{int(ok.sum())} windows with a sigma (need {EW_MIN_SCALED}); sigma now {st}"
    for k in ("lo", "hi", "q5", "q95", "q5_plain", "q95_plain"):
        facts[k + "_usd"] = None if facts[k] is None else facts[k] * value / 100
    return facts


def book_end_parts(book, n, last, hist_facts):
    """(B's sentence or None, _to_end's facts). On the night sentence's bars (trader._daily) and window end (the last
    session before today); its kept and left-out names must be the night sentence's (raises otherwise)."""
    import trader
    today_k = _day(book.get("today")).strftime("%Y%m%d")
    spy = trader._daily("SPY")
    sessions = [x for x in spy if x < today_k]
    if not sessions:
        raise ValueError("no SPY session before today")
    last_close = max(sessions)
    if last_close != hist_facts.get("end"):
        raise ValueError(f"the window ends {last_close}, the night sentence's {hist_facts.get('end')}")
    held = _held(book.get("positions"))
    bars = {s: trader._daily(s) for s in held}
    f = _to_end(book.get("positions"), book.get("value"), bars, sessions, last_close, n)
    if f.get("why"):
        return None, f
    if sorted(f["left"]) != sorted(hist_facts.get("left") or []) or sorted(f["kept"]) != sorted(hist_facts.get("kept") or []):
        raise ValueError("the names kept differ from the night sentence's")
    if not all(math.isfinite(x) for x in [f["lo"], f["hi"]] + ([f["q5"], f["q95"]] if f["q5"] is not None else [])):
        raise ValueError("a figure of the windows is not finite")
    fields = dict(last=_dshort(last), n=n, w=f["n_windows"], end=_dmy(f["last_close"]), lo=_pct(f["lo"]),
                  lo_date=_dmy(f["lo_start"]), hi=_pct(f["hi"]), hi_date=_dmy(f["hi_start"]),
                  left=hist_facts.get("left_clause", ""))
    if f["q5"] is None:
        return BOOK_END_NOQ.format(**fields), f
    return BOOK_END.format(q=_pct(f["q5"]), q95=_pct(f["q95"]), **fields), f


def ahead_sentence(earn, ena, held, last):
    """E: BOOK_AHEAD from earn_read's "ahead", BOOK_AHEAD_NA when the read failed as tonight's does (ena, or earn's "na"),
    None when no read was made (earn None) or no held name qualifies."""
    if earn is None:
        return None
    if ena is not None or not isinstance(earn, dict) or "na" in earn or not isinstance(earn.get("ahead"), dict):
        return BOOK_AHEAD_NA
    gross = sum(abs(d) for d in held.values())
    its = sorted((v[0], s, v[1], v[2]) for s, v in earn["ahead"].items() if s in held)
    if not its:
        return None
    items = "; ".join(BOOK_AHEAD_ITEM.format(sym=s, day=_dshort(day), when=when, src=EARN_WORDS[kind],     # "100%" when
                                             share="100%" if set(held) == {s} else _share(100 * abs(held[s]) / gross))  # it is
                      for day, s, when, kind in its)                                     # every held name (review2 week [2])
    return BOOK_AHEAD.format(d1=_dshort(earn["night"][1]), last=_dshort(last), items=items)


def _end_sentences(book, held, value, hist, facts, earn, ena):
    """(B, E) for book_parts: (None, None) without a last day. A failure costs that sentence only (one LOG line)."""
    try:
        last = _last_of(book)
        if last is None:
            return None, None
        n = n_after(book.get("today"), last)
    except Exception as e:                              # noqa: BLE001
        _log_once(f"last-day sentences failed ({type(e).__name__}: {str(e)[:200]})")
        return None, None
    if n is None:
        return None, None
    bend = ahead = None
    if TOEND_MIN <= n <= TOEND_MAX and hist is not None:
        try:
            bend = book_end_parts(book, n, last, facts)[0]
        except Exception as e:                          # noqa: BLE001
            _log_once(f"book to the last day failed ({type(e).__name__}: {str(e)[:200]})")
            bend = None
    if n >= AHEAD_MIN:
        try:
            ahead = ahead_sentence(earn, ena, held, last)
        except Exception as e:                          # noqa: BLE001
            _log_once(f"earnings dates to the last day failed ({type(e).__name__}: {str(e)[:200]})")
            ahead = None
    return bend, ahead


# ---------------------------------------------------------------- placement and the once-a-look set
HEADER = "sym close range1"
_BOOK_SEEN = {}                 # look key -> True once that look's first table was served (insertion order, capped)
_BOOK_LOCK = threading.Lock()


def has_table(text):
    return any(x.startswith(HEADER) for x in text.split("\n"))


def insert_line(text, line):
    """The table text with `line` after its last row: before the first blank line after the header row (the blank line
    before the track record), else at the end. None when there is no header row."""
    lines = text.split("\n")
    ci = next((i for i, x in enumerate(lines) if x.startswith(HEADER)), None)
    if ci is None:
        return None
    j = next((i for i in range(ci + 1, len(lines)) if lines[i] == ""), len(lines))
    lines.insert(j, line)
    return "\n".join(lines)


def _served(look):
    """True when a table of this look already got the line (look None: never)."""
    if look is None:
        return False
    with _BOOK_LOCK:
        return look in _BOOK_SEEN


def _take(look):
    """Take the look's slot (check and mark under one lock); False when another call took it first. It is called only
    once a line was made, so a failed or empty first line does not use up the look."""
    if look is None:
        return True
    with _BOOK_LOCK:
        if look in _BOOK_SEEN:
            return False
        _BOOK_SEEN[look] = True
        while len(_BOOK_SEEN) > SEEN_CAP:
            del _BOOK_SEEN[next(iter(_BOOK_SEEN))]
    return True


def _with_record(out):
    """forecast4's text with this version's record in place of forecast4's (the record alone, or after the rows)."""
    if out == forecast4.TRACK_RECORD:
        return TRACK_RECORD
    tail = "\n\n" + forecast4.TRACK_RECORD
    return out[:-len(tail)] + "\n\n" + TRACK_RECORD if out.endswith(tail) else out


# ---------------------------------------------------------------- the tool
def run(gw, args, sleeve_value=None, look=None, book=None):
    """The forecast tool, ML5.2: forecast4.run, plus the book line when `book` is given (see the module docstring).
    ML5.4: the record (track_record true) is this module's TRACK_RECORD whether or not a book is given."""
    out = forecast4.run(gw, args, sleeve_value=sleeve_value, look=look)
    if book is None:                                    # ML5.4: ML5's own record, book or no book (a sleeve's last day);
        return _with_record(out)                        # nothing else in the no-book output changes
    try:
        text = _with_record(out)
        if not has_table(text):
            return text
        tl = _toend_safe(text, args, book)              # ML5.4 T: every table of the call, before the book line
        if tl is not None:
            text = insert_line(text, tl) or text
            out = insert_line(out, tl) or out           # a lost book line below still leaves the to_end line
        if _served(look):
            return text
        earn = None                                     # BRIEF6 item 3: read only when a line is about to be made
        try:
            held_any = isinstance(book, dict) and bool(_held(book.get("positions")))
        except Exception:                               # noqa: BLE001 - book_line below fails and logs it
            held_any = False
        if held_any:
            earn = earn_read(gw, out, book)
            if "na" in earn:
                try:
                    LOG(f"earnings read failed ({earn['na']})".replace("\n", " "))
                except Exception:                       # noqa: BLE001
                    pass
        line = book_line(book, earn)
        if line is None:
            return text
        if "\n" in line:
            raise ValueError("the book line has a newline")
        new = insert_line(text, line)
        if new is None or not _take(look):
            return text
        return new
    except Exception as e:                              # noqa: BLE001 - the line is lost, never the call
        try:
            LOG(f"book line failed ({type(e).__name__}: {str(e)[:200]})".replace("\n", " "))
        except Exception:                               # noqa: BLE001
            pass
        try:                                            # ML5.4: ML5's own record here too (out may hold the to_end line)
            return _with_record(out)
        except Exception:                               # noqa: BLE001
            return out
