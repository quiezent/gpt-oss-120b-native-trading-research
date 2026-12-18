"""ML5.4: the words a trading model reads, character for character (the Researcher's; Sat 12 Dec 2026).

FOURTH VERSION, after Trader Training's review of the joined build (C:/Claude/Trader/runs/analysis/
profit_exits_20261212/review2.txt): the book's last-day sentence says it is not adjusted for an earnings date; a row
outside the validated universe keeps its full-session range1 on a half day, with the one measured ratio; the header
names which columns a bond-fund row keeps unscaled; three record figures follow the review's recomputation.
Before it, the THIRD VERSION (the second after the first build's verifiers, week8/ml54/verify_words and verify_regress; the third after
the fix round's verifier, week8/ml54/verify2: the bond-fund rule is stated by the note's own words, the description no
longer promises a to_end line for every table or every earnings date, the record names the factors its hold rates were
scored with and the ETFs that get a figure, and the header names the note's uncorrected figure). What changed from the first:
the half-day factors the code uses are the ones the line states (0.55, 0.78, 0.56); a bond, credit or currency fund's
range1 is not scaled; next60 on a half day is given only at the looks from 10:00 to 11:30 ET; the to_end earnings mark
covers only a date between today's close and the last day's close; no to_end figure for a fund outside the validated
universe or a leveraged, inverse or volatility product; the description and three record sentences are reworded; two
sentences of the older text that the half day makes false are replaced in what ML5 serves.

A build copies these constants unchanged. If a sentence can be false for an input the code can reach, the build
does not reword it: it reports the case. Figures in the record sentences come from week8/ml54/bt_*/ and verify_*/.

When each thing prints (the build's rule, not model text):
  half day .......... a look dated on a half day (live.HALF_DAYS; this month only Thu 24 Dec), when the table is as of
                      the close before that day.
  to_end line ....... every forecast table of a call, on a day the sleeve's end is told (live.end_told) with 2 to 6
                      sessions after today through its last day (17, 18, 21, 22 Dec 2026). Never on the last day, never
                      when 1 session is left (23 Dec), never without a last day.
  book, to the end .. the book line, on the same days as the to_end line.
  book, earnings .... the book line, on a told day before the last day (17 to 23 Dec 2026).
"""

# ------------------------------------------------------------------ H: the half day
# First line of a table on a half day, 09:30 to 12:59 ET, in place of "session ranges at the HH:MM look":
HALF_SESSION = "session ranges at the {hhmm} look, to the 13:00 ET close"
# Before 09:30 ET and from 13:00 ET on a half day the first line reads as on a full day outside the session
# ("session ranges from 09:30 ET"); the market line from 13:00 ET reads "market now: the session has closed".

# One header line, right after the "market now" line, on a half day.
# HALF_LINE when the table carries the next60 / rest_of_day columns, HALF_LINE_PRE when it does not
# (before 09:30 ET, from 13:00 ET, or when the session ranges could not be made).
HALF_LINE = (
    "half day: the market closes at 13:00 ET today. range1, the uncorrected range1 a note quotes, move$ and sleeve% "
    "are the full-session figures times {r1}, the median of realised over forecast across the validated universe on "
    "{r1_days} past half days; in a row whose note says bond, credit or currency fund, or outside the validated "
    "universe, these are not scaled (for stocks outside it, realised was {o1} of range1 at the median on the one half"
    " day measured). next60 and rest_of_day are the intraday model's figures times {n60} and {rod} in every row, the "
    "same measure on {s_days} past half days; rest_of_day runs to 13:00 ET, and next60 is given only at the looks "
    "from 10:00 to 11:30 ET. absr1 is not scaled: on the one past half day measured, the realised move was {a1} of it"
    " at the median.")
HALF_LINE_PRE = (
    "half day: the market closes at 13:00 ET today. range1, the uncorrected range1 a note quotes, move$ and sleeve% "
    "are the full-session figures times {r1}, the median of realised over forecast across the validated universe on "
    "{r1_days} past half days; in a row whose note says bond, credit or currency fund, or outside the validated "
    "universe, these are not scaled (for stocks outside it, realised was {o1} of range1 at the median on the one half"
    " day measured). absr1 is not scaled: on the one past half day measured, the realised move was {a1} of it at the "
    "median.")
HALF_FIGURES = {"r1": "0.55", "r1_days": 4, "n60": "0.78", "rod": "0.56", "s_days": 3, "a1": "0.70", "o1": "0.71"}
# The factors the code multiplies by ARE the stated ones (the fitted medians were 0.5489, 0.7818 and 0.5580:
# bt_half/part2_out.json, part3_out.json):
HALF_R1 = 0.55          # range1, its 10-90% range and the "uncorrected" range1 a correction note quotes (so move$ and
                        # sleeve% follow); NOT applied to a bond, credit or currency fund's row
HALF_N60 = 0.78         # next60 and its 10-90% range, at the half-hour slots 10:00, 10:30, 11:00 and 11:30 ET only;
                        # at the 09:30 slot and from the 12:00 slot next60 is printed as a missing figure
HALF_ROD = 0.56         # rest_of_day and its 10-90% range, slots 09:30 to 12:30 ET

# ------------------------------------------------------------------ T: each symbol's move to the last day
# One line after the table's last row (before the book line when there is one). {items} joined with "; ".
TOEND_LINE = (
    "to_end ±(10-90): the size of each symbol's move from today's close to the close of {last}, your sleeve's last day "
    "({n} sessions after today), up or down, median and 10-90% range, % of the price: {items}")
TOEND_ITEM = "{sym} {q50}({q10}-{q90})"
TOEND_ITEM_EARN = "{sym} {q50}({q10}-{q90}), not adjusted for the earnings date {day} in its note"
# figure = q(N) * vol20 / 100 / sqrt(252) * sqrt(N) * 100, vol20 the row's printed vol20%, N the sessions after today.
# q10, q50, q90 by N (bt_toend/toend_out.json, fitted on all windows to 10 Dec 2026):
TOEND_Q = {2: (0.1088, 0.5949, 1.5992), 3: (0.1110, 0.6037, 1.6140), 4: (0.1129, 0.6088, 1.6056),
           5: (0.1136, 0.6125, 1.6059), 6: (0.1135, 0.6161, 1.6056)}
# An item only for a stock (of the validated universe or outside it) or an ETF of the validated universe whose vol20
# comes from the stock and equity-ETF model. No item for: a row without vol20, a cost-only row, a "not covered" line, a
# bond, credit or currency fund, a fund outside the validated universe, a leveraged, inverse or volatility product.
# No line when no symbol has an item.
# TOEND_ITEM_EARN when the row's note carries an earnings date (any form the note prints with a date) that falls, or may
# fall, between today's close and the last day's close:
#   a date of today ......... only when the note says after close, or gives no time of day
#   a date between .......... always (a weekend or holiday date included)
#   a date of the last day .. unless the note says after close
#   an overdue or past date, a date after the last day: never. {day} is YYYY-MM-DD as the note prints it.

# ------------------------------------------------------------------ B: the book to the last day
# Appended to the book line after the "The next open is ..." sentence.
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
# {left}: the night sentence's own left-out clause (BOOK_LEFT_ONE / BOOK_LEFT_MANY), "" when no name is left out.
# No sentence when no name is kept or no window exists (the night sentence already says "No history").

# ------------------------------------------------------------------ E: earnings dates up to the last day
# Appended after BOOK_END (or after the next-open sentence on 23 Dec). {items} joined with "; ".
BOOK_AHEAD = ("Earnings dates of held names in this tool's notes, later than the {d1} open and on or before {last}: "
              "{items}.")
BOOK_AHEAD_ITEM = "{sym} {day} {when} ({src}), {share} of its gross"
BOOK_AHEAD_NA = "Whether a held name has an earnings date on or before its last day could not be read."
# {when}: the note's own words, "after close" or "before open". {src}: "Alpha Vantage calendar" or "our estimate".
# {day}, {d1}, {last}: as the next-open sentence prints a day ("Thu 17 Dec").
# Listed: a held name whose note carries a date with a time of day that the tool's two patterns match (the calendar
# form and the estimate form), when that date is later than the next session's open (the next session after close, or
# any later day) and on or before the last day. Nothing is printed when no name qualifies.

# ------------------------------------------------------------------ the tool's description (every look)
DESC_END = (
    " On the days your sleeve has been told its last day, up to two sessions before it, a forecast table also ends with "
    "a to_end line, the size of the move from today's close to the last day's close for each of its symbols that has "
    "that figure, and the book line adds how far the whole sleeve moved over as many sessions with today's positions "
    "held fixed. Up to the day before the last day the book line also lists earnings dates of held names later than "
    "the next session's open and on or before the last day, when this tool's note times the date before the open or after the close. On a "
    "half day (13:00 ET close), when the table is as of the close before it, a header line "
    "says how range1, next60 and rest_of_day are scaled to the short session.")
# In the description ML5 serves, this older phrase (it occurs once) is replaced; ML4's own text is not touched:
DESC_SESSION_OLD = "next60 and rest_of_day ±(10-90), 09:30-16:00 ET:"
DESC_SESSION_NEW = "next60 and rest_of_day ±(10-90), 09:30-16:00 ET (to 13:00 ET on a half day):"

# ------------------------------------------------------------------ the record (served on request, book or no book)
# In the record ML5 serves, this older sentence (it occurs once) is replaced; ML4's own text is not touched:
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
