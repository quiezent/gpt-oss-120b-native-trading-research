"""ML5.4 item B, reference function for the build ($0; reads no file, no clock, no network).

book_to_end(positions, value, bars, sessions, last_close, n_ahead) -> the facts a sentence on the book's move to the
end date needs. No sentence wording here: the words are the Researcher's.

Mirrors the frozen forecast5 (week8/checks/frozen_dec_331359fb/forecast5.py) conventions:
  _held      positions -> {symbol: quantity * close}; a quantity of exactly 0 is not held; a non-finite quantity or a held
             position without a usable close raises (copied, not imported; book_to_end_test.py checks it against the frozen
             source).
  _run_back  a name's unbroken run, counted back from the last close over `cal` (the last SESSIONS + 1 sessions up to and
             including last_close): each step needs the previous close and the session's open and close (book_range's test).
             A name with a run of at least MIN_SESSIONS is kept, others are left out; n = the shortest kept run (<= 500).
  _ewma_sigma  EWMA standard deviation (decay 0.94, mean zero), started on the mean square of the run's first 20 moves,
             on the book's DAILY close-to-close moves (% of value) over the book's whole contiguous run of sessions up to
             last_close (every kept name valid by the same test), as _book_run does for nights. sig[k] is known before
             move k; sig[len] is sigma now (known at last_close).
  E3 rule    the scaled percentiles need at least EW_MIN_SCALED windows with a finite sigma above 0 and a finite sigma now.

The N-session figure (DECEMBER_PREREG.md, ML5.4 B; the brief's STEP 2):
  move(j, N) = 100 / value * sum_i d_i * (C_i[j+N] / C_i[j] - 1), a window starting at the close of session j.
  The run spans the closes cal[-1-n] .. cal[-1]; the window set is every start j in it with j + N <= last_close:
  n - N + 1 windows. A window is scaled by sigma now over sigma known at its start (the EWMA through the daily move
  into j's close). Candidate (a): numpy.percentile 5 and 95 of the scaled windows; candidate (b): of the plain windows.
  lowest and highest are of the plain windows, with the window's start and end dates (first occurrence on a tie).
"""

import math

import numpy as np

SESSIONS = 500
MIN_SESSIONS = 120
EW_DECAY = 0.94
EW_INIT = 20
EW_MIN_SCALED = 60
Q_LO, Q_HI = 5, 95


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _held(positions):
    """forecast5._held, copied: {symbol: signed dollars} (quantity * close), quantity exactly 0 not held."""
    if not isinstance(positions, list):
        raise TypeError(f"book positions is not a list ({type(positions).__name__})")
    out = {}
    for p in positions:
        if not isinstance(p, dict):
            raise TypeError(f"a position is not a dict ({type(p).__name__})")
        s, q, c = p.get("symbol"), p.get("quantity"), p.get("close")
        if _finite(q) and q == 0:
            continue
        if not _finite(q):
            raise ValueError(f"{s!r}: quantity {q!r} is not a finite number")
        if not isinstance(s, str) or not s.strip():
            raise ValueError(f"a position has no symbol ({s!r})")
        if not _finite(c) or not c > 0:
            raise ValueError(f"{s}: held without a usable price (close {c!r})")
        if not math.isfinite(q * c) or not math.isfinite(out.get(s, 0.0) + q * c):
            raise ValueError(f"{s}: quantity * close is not finite")
        out[s] = out.get(s, 0.0) + q * c
    return {s: d for s, d in out.items() if d != 0}


def _ok(prev, cur):
    """book_range's test for one step: the previous close, and the session's open and close."""
    return bool(prev and cur and prev[1] and cur[0] and cur[1])


def _run_back(b, cal):
    """forecast5._run_back, copied: steps back from cal[-1] with bars on both ends; a gap ends the run."""
    run = 0
    for i in range(len(cal) - 1, 0, -1):
        if not _ok(b.get(cal[i - 1]), b.get(cal[i])):
            break
        run += 1
    return run


def _book_run_daily(kept, full, value):
    """The book's daily close-to-close moves (% of value) over its contiguous run ending at full[-1], oldest first
    (forecast5._book_run with the session's close in place of its open)."""
    xs = []
    for i in range(len(full) - 1, 0, -1):
        tot = 0.0
        for _, d, b, _ in kept:
            prev, cur = b.get(full[i - 1]), b.get(full[i])
            if not _ok(prev, cur):
                return xs[::-1]
            tot += d * (cur[1] / prev[1] - 1)
        xs.append(100 * tot / value)
    return xs[::-1]


def _ewma_sigma(x):
    """forecast5._ewma_sigma, copied: sig[k] known before move k (from x[:k]); sig[len(x)] is sigma now."""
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


def book_to_end(positions, value, bars, sessions, last_close, n_ahead):
    """positions: the state's list of {symbol, quantity, close}; value: the sleeve's value (> 0); bars: {symbol:
    {YYYYMMDD: (open, close)}} (the desk's trader._daily shape); sessions: the market's sessions (SPY's dates, any
    order); last_close: YYYYMMDD, the last close before today; n_ahead: N, sessions to the end date (N counts today).
    Only sessions and bars on or before last_close are read. Returns a dict of facts (percentages are % of value;
    *_usd are dollars); facts["why"] says why there is no figure when there is none."""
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
    i0 = len(cal) - 1 - n                                   # the run's first close
    starts = list(range(i0, len(cal) - n_ahead))            # every start j with j + N <= last_close
    w = np.zeros(len(starts))
    for k, s in enumerate(starts):
        for _, d, b, _ in kept:
            w[k] += d * (b[cal[s + n_ahead]][1] / b[cal[s]][1] - 1)
    w = 100 * w / value
    if not np.all(np.isfinite(w)):
        raise ValueError("a window of the history is not finite")
    xrun = _book_run_daily(kept, full, value)
    sig = _ewma_sigma(np.asarray(xrun, float))
    # the daily move into cal[s + 1]'s close sits at xrun index len(xrun) - len(cal) + s + 1; sig there = known at s
    off = len(xrun) - len(cal) + 1
    ss = np.array([sig[s + off] for s in starts])
    st = float(sig[len(xrun)])
    ok = np.isfinite(ss) & (ss > 0)
    jlo, jhi = int(np.argmin(w)), int(np.argmax(w))
    facts.update(n=n, n_windows=len(starts), run=len(xrun), first_start=cal[starts[0]], last_start=cal[starts[-1]],
                 lo=float(w[jlo]), lo_start=cal[starts[jlo]], lo_end=cal[starts[jlo] + n_ahead],
                 hi=float(w[jhi]), hi_start=cal[starts[jhi]], hi_end=cal[starts[jhi] + n_ahead],
                 q5_plain=float(np.percentile(w, Q_LO)), q95_plain=float(np.percentile(w, Q_HI)),
                 sigma_now=st if math.isfinite(st) else None, n_scaled=int(ok.sum()), q5=None, q95=None)
    if ok.sum() >= EW_MIN_SCALED and math.isfinite(st):
        scaled = w[ok] * st / ss[ok]
        facts["q5"] = float(np.percentile(scaled, Q_LO))
        facts["q95"] = float(np.percentile(scaled, Q_HI))
    else:
        facts["why_noq"] = f"{int(ok.sum())} windows with a sigma (need {EW_MIN_SCALED}); sigma now {st}"
    for k in ("lo", "hi", "q5", "q95", "q5_plain", "q95_plain"):
        facts[k + "_usd"] = None if facts[k] is None else facts[k] * value / 100
    return facts
