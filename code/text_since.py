"""For the tests that compare today's system text byte for byte with an older commit's: what the Trading Model Researcher has
corrected in it since, each as (old string, new string). now(s) is the older text with all of them made, or None when one of the
old strings is not in it exactly once, so that any other difference still fails the test. A string that changes again changes here."""
CHANGES = [
    # 30 Nov 2026: both market-table legends say an ETF's beta is not shrunk
    ("beta = 60-session beta to SPY, shrunk one third toward 1",
     "beta = 60-session beta to SPY (a stock's is shrunk one third toward 1; an ETF's is not)"),
    # 23 Dec 2026, change C of WORDS_untold.md: an opening-auction order sent in the session; which types send a limit or a stop
    ("MOO (opening auction; only before the open), LMT (needs limit), STP (stop; needs stop), STP LMT (needs stop and "
     "limit), TRAIL (trailing stop; needs trail_percent), MOC and LOC (at the close; LOC needs limit). Short selling "
     "is allowed.",
     "MOO (opening auction; only before the open: IBKR has cancelled every MOO a sleeve sent during the session, and "
     "none waited for the next day's open), LMT (needs limit), STP (stop; needs stop), STP LMT (needs stop and "
     "limit), TRAIL (trailing stop; needs trail_percent), MOC and LOC (at the close; LOC needs limit). The desk sends "
     "an order's limit only for LMT, STP LMT and LOC, and its stop only for STP and STP LMT; a limit or stop written "
     "on any other type, MOO and TRAIL included, is not sent with the order. Short selling is allowed."),
    # 23 Dec 2026, change D: where orders go
    ("Your orders go to the broker exactly as you write them; nobody reviews or changes them.",
     "Your orders go to the broker as you write them, with only the fields their order type uses; no person reviews "
     "or changes them, and a close_only order is handled as submit's description says."),
]


def now(s):
    if not isinstance(s, str):
        return None
    for old, new in CHANGES:
        if s.count(old) != 1:
            return None
        s = s.replace(old, new)
    return s
