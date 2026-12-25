"""Trade the paper account: every sleeve's model takes a look before the open and every hour of the session.

    python live.py                          # run until runs/live/STOP exists
    python live.py --look --dry-run         # one look now for every sleeve, place nothing
    python live.py --look --only opus       # one look now for one sleeve
    python live.py --job refresh|record|macro

Schedule (US Eastern, so DST is automatic): 07:30 refresh daily bars (it takes about 40 minutes; with an ML sleeve it then
starts warm_outside.py, which scores the forecast tool's outside names in the background until 08:55 and whose summary
the loop logs when it ends); a fill sync 3 minutes
before the Gateway's day ends (midnight UTC+8, its login time zone: 12:00 ET, 11:00 ET in winter); looks at 09:00 (before the
open) and every 30 minutes until 15:30; 16:15 record fills and each sleeve's day. At each look a model sees its
sleeve and the market table (with delayed last prices during the session), may research with the
tools in tools.py, then submits orders, which are placed exactly as written. gpt-oss models run on
Tinker (agent.gptoss_look); Claude models run through the Claude CLI with only those tools
(agent.claude_look), in a background thread while the gpt-oss looks run (their research uses client 11; their orders
are placed on client 10 afterwards). Every sleeve reasons at its model's maximum effort (sleeves.json "effort").
Completed jobs are remembered (done.json), so a restart never repeats a look.
Every look is logged in runs/live/<date>/<sleeve>-<HHMM>.json and summarized in runs/live/research.jsonl.

Start the loop detached from any Claude session (a session restart kills processes it started; that lost
the 16 Oct 08:15-11:00 jobs) and with a hidden console (without it Windows Terminal shows the loop's console, and
closing that window stops the loop; 26 Oct), e.g. from PowerShell:
    $si = New-CimInstance -ClassName Win32_ProcessStartup -Property @{ShowWindow = [uint16]0} -ClientOnly
    Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CurrentDirectory='C:\\Claude\\Trader'; ProcessStartupInformation=$si;
        CommandLine='cmd.exe /c ""C:\\Claude\\Trader\\.venv\\Scripts\\python.exe" live.py >> runs\\live\\live.out.log 2>> runs\\live\\live.err.log"'}
"""

import argparse
import collections
import concurrent.futures
import contextlib
import functools
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import weakref
from datetime import date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import tinker

import agent
import bars as barsmod
import checks
import close_only as co
import dividends
import inkling
import ml_tools
import paper
import limit15
import premarket
import rates
import regime
import tools
import trader

ROOT = Path(__file__).resolve().parent
LIVE = ROOT / "runs" / "live"
STOP = LIVE / "STOP"
HOLD = LIVE / "HOLD"   # while it exists, looks wait (not marked done) and place nothing; refresh/record run
# Present while a look runs, through its post-look fill sync (16 Nov 2026, for the re-open script, which refuses to write the
# ledger while it exists): the look's ISO time and this process's id. It changes nothing a model reads.
LOOKING = LIVE / "LOOKING"
LOOP = LIVE / "LOOP.json"     # {pid, code, looking, started} of the running loop, written when it starts
ET = ZoneInfo("America/New_York")
MCP_CLIENTS = ("trader-mcp-a", "trader-mcp-b", "trader-mcp-c", "trader-mcp-d")   # research clients 12-15, one Claude look on each
HOLD_MODEL = "hold"   # sleeves.json model of a sleeve waiting for an approved model: it gets no looks and stays in cash
PROJECT_ID = "51e502c3-a670-40ad-b14a-c9eb569d4363"
BASE = "openai/gpt-oss-120b"
HOLIDAYS = {"2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
            "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24"}
HALF_DAYS = {"2026-11-27", "2026-12-24", "2027-11-26"}   # NYSE closes at 13:00 ET
LOOK_TIMES = [(h, m) for h in range(9, 16) for m in (0, 30)]   # every 30 minutes, 09:00-15:30 (Clayton, 16 Oct)
# The quarter-hour looks (Clayton, 20 Nov 2026: "new base-30k-b change to 15 minutes cadence and add another base-30k. So 2
# base pair at 15 minutes cadence while the others stay at 30 minutes cadence"): 09:15, 09:45 ... 15:45, for the sleeves
# whose sleeves.json "cadence" is 15 only (cadence_of). Every sleeve, 15-minute ones too, looks at :00 and :30 as before.
QUARTER_TIMES = [(h, m) for h in range(9, 16) for m in (15, 45)]
JOBS = ([("refresh", (7, 30))]
        + [(f"look-{h:02d}{m:02d}", (h, m)) for h, m in sorted(LOOK_TIMES + QUARTER_TIMES)] + [("record", (16, 15))]
        + [("sync", (20, 5))])      # Week 8: the evening fill sync (evening_sync), after IBKR's after-hours trading ends
BOOK_JOBS = ("refresh", "record", "sync")   # no orders: a 2-hour window, retried every 5 minutes until one succeeds
WINDOW = timedelta(minutes=25)      # a look that can't start within 25 minutes of its time is skipped (looks are 30 minutes apart)
QUARTER_WINDOW = timedelta(minutes=8)    # a quarter-hour look starts by :23 or :53, so its 5-6 minutes end before the next
                                         # half-hour look (review, 20 Nov: at 12 a late one delayed every sleeve's next look)
LAST_START = timedelta(minutes=8)        # no look starts with less than this to the close: its orders would reach IBKR after
                                         # the close (a DAY order then works at the next open; review, 20 Nov)


def _sleeves_or_none(said):
    """paper.sleeves(), or None when sleeves.json can't be read (mid-write, or a bad edit): the loop never dies of it and
    says so at most once a minute (review, 20 Nov)."""
    try:
        return paper.sleeves()
    except Exception as e:                # noqa: BLE001
        now = time.time()
        if now - said.get("t", 0) > 60:
            said["t"] = now
            log(f"sleeves.json not read ({type(e).__name__}: {str(e)[:120]}); quarter-hour looks wait for it")
        return None
GPTOSS_LANES = 20                   # gpt-oss sleeves sampled side by side (Clayton, 11 Nov 2026: "they need to be [parallel]
                                    # because trading is time sensitive"; one after another, the 09:00 look's last sleeve
                                    # decided 21 minutes after its first). 10 until 20 Nov; the Inkling sleeves take lanes in
                                    # the same pool, so from Week 7 (17 such sleeves) up to 20 start together (review, 20 Nov)


def log(msg):
    LIVE.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now(ET):%Y-%m-%d %H:%M:%S} ET  {msg}"
    print(line, flush=True)
    with (LIVE / "live.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def reconcile(gw):
    """Log any difference between the account's positions and the sum of the sleeves' books (a fill lost or unattributed)."""
    want = collections.Counter()
    for name in paper.sleeves():
        for s, p in paper.book(name)["positions"].items():
            want[s] += p["quantity"]
    have = collections.Counter({p["symbol"]: p["quantity"] for p in gw.positions() if p.get("quantity")})
    diff = {s: (have[s], want[s]) for s in sorted(set(have) | set(want)) if have[s] != want[s]}
    if diff:
        log(f"POSITION MISMATCH (account, sleeves): {diff}")
        liquidations(gw)                    # did IBKR sell for margin? Such fills are in no sleeve's ledger
    return diff


def account_margin(gw):
    """Log the whole account's margin room after a look. From Mon 16 Nov 2026 software sets no limit on a sleeve's
    exposure (Clayton, 14 Nov), so IBKR's margin on the whole paper account is the only one, and the sleeves share it.
    The TWS Gateway Owner, 15 Nov: order entry needs 25% of long and 30% of short value in available funds for a liquid
    name, but IBKR adds a house margin that grows with the order's size in some stocks (what-ifs of 15 Nov: a NBIS short
    30% of value for 200 shares, 63% for 5,000, 83% for 15,000; NVDA, SPY and QQQ flat at 25 to 31% up to $3.7M). No fixed
    rate holds for every name and size: IBKR's own what-if figure and its 201 are the answer, so no rate is told to a
    model. With about $1.0M of equity one order of 35 to 40 times a $90,000 sleeve is accepted in SPY, QQQ or NVDA. From 15:50 ET
    IBKR checks Reg T (50%) through SMA and may liquidate on its own, and such fills never reach this client (reconcile
    is what shows them). SMA is IBKR's own figure (the framework reports it from c281628); it is never below equity with
    loan minus half of gross, which is shown beside it and used alone when SMA is not reported.
    A log line only: nothing is blocked, and Clayton's word of 15 Nov is to leave a breach to IBKR. Never raises."""
    try:
        a = gw.account()
        nl, gross, elv, xl = (float(a[k]) for k in ("NetLiquidation", "GrossPositionValue", "EquityWithLoanValue", "ExcessLiquidity"))
        floor = elv - 0.5 * gross
        sma = float(a["SMA"]) if a.get("SMA") is not None else None
        room = floor if sma is None else sma
        warn = nl > 0 and (room < 0.10 * nl or xl < 0.25 * nl)
        log(("ACCOUNT MARGIN WARNING: " if warn or nl <= 0 else "account margin: ") +
            f"net liquidation ${nl:,.0f}, gross ${gross:,.0f} ({gross / nl if nl > 0 else float('nan'):.2f}x), "
            f"available funds ${float(a['AvailableFunds']):,.0f}, excess liquidity ${xl:,.0f}, " +
            (f"Reg T room at the close at least ${floor:,.0f}" if sma is None
             else f"SMA ${sma:,.0f} (Reg T room at the close; never below ${floor:,.0f})"))
        return warn
    except Exception:                       # noqa: BLE001
        log("account margin not read: " + traceback.format_exc()[-200:])
        return None


_liquidations_seen = set()


def liquidations(gw, days=2):
    """IBKR's own liquidation fills of the last `days` days, each logged once. They never reach this client's own
    executions (IBKR sends them to the placing client only), so this reads every client's (the framework's
    executions(all_clients=True), c281628) and keeps the rows IBKR marks liquidation=1. Called when the account's
    positions and the sleeves' books differ. Nothing is booked here: the fills are told, for the books to be repaired.
    Never raises."""
    try:
        rows = [e for e in gw.executions(days=days, all_clients=True) if e.get("liquidation")]
    except Exception:                       # noqa: BLE001 - an older framework has no all_clients
        log("liquidation fills not read: " + traceback.format_exc()[-200:])
        return []
    for e in rows:
        if e.get("exec_id") not in _liquidations_seen:
            _liquidations_seen.add(e.get("exec_id"))
            log(f"IBKR LIQUIDATION: {e.get('side')} {e.get('shares')} {e.get('symbol')} @ {e.get('price')} at {e.get('time')} "
                f"(client {e.get('client_id')}, ref {e.get('ref')!r}, exec {e.get('exec_id')})")
    return rows


def trading_day(d):
    return d.weekday() < 5 and d.isoformat() not in HOLIDAYS


def close_time(d):
    return dtime(13, 0) if d.isoformat() in HALF_DAYS else dtime(16, 0)


def sessions_left(today):
    """Trading sessions from today through the goal date, both included."""
    n, d = 0, today
    while d <= trader.goal_date(today):
        n += trading_day(d)
        d += timedelta(days=1)
    return n


def gateway():
    """Client 10, behind Relinked: every call reconnects first if an earlier one left the session closed (8 Dec)."""
    from tws import Gateway
    return Relinked(Gateway("trader-training", timeout=30))


_whatif_off = []   # logged once a process when the framework has no what-ifs


def open_whatif():
    """(link, ok) for text B's check_orders at this look (calculator_tools_spec_v2.md; Clayton, 14 Nov). ok: the framework has
    the what-if methods, so the Claude sleeves' MCP servers can check on their own research clients. link: one shared
    checks.Link on client 17 ("trader-whatif") for the gpt-oss threads, or None. Without the methods the tool is off with one
    log line; a failed connection costs the gpt-oss sleeves' tool for this look and logs. Never raises."""
    try:
        from tws import Gateway
    except Exception:                       # noqa: BLE001
        Gateway = None
    if Gateway is None or not checks.supported(Gateway):
        if not _whatif_off:
            _whatif_off.append(1)
            log("check_orders off: the tws framework has no whatif_many/all_open_orders (the account line still shows)")
        return None, False
    try:
        return checks.Link(Gateway("trader-whatif", timeout=10)), True
    except Exception:                       # noqa: BLE001
        log("check_orders off for the gpt-oss sleeves this look: the what-if connection (trader-whatif, 17) failed: "
            + traceback.format_exc()[-200:])
        return None, True


def open_checkquote():
    """The checks' quote connection for this look (checks.QuoteCache.reader): client 20 "trader-checkquote", registered by
    the TWS Gateway Owner on 1 Dec 2026 for check quotes only (read-only; one connection a look; client 17 stays what-ifs
    only). None on any failure, with one log line: the checks then price from the look's own reads, else the look's price."""
    try:
        from tws import Gateway
        return Gateway("trader-checkquote", timeout=10)
    except Exception:                       # noqa: BLE001
        log("check quotes: the connection (trader-checkquote, 20) failed; checks price from the look's reads: "
            + traceback.format_exc()[-200:])
        return None


def read_account(link, gw):
    """account() for text B's account line, once a look: on the what-if link if it is open (its wait bounded at
    checks.READ_TIMEOUT, and reconnected once on GatewayError 504 or 1100 after the 05:00 ET restart, as the framework asks),
    else on client 10 (the same bound, under its lock, so it holds the other sleeves no longer; no reconnect of the look's
    own connection). The row, or None, logged. Never raises: a failure costs this look's account line only.
    link may be a checks.Link on client 10 itself (live.look passes the one it also reads positions() on)."""
    try:
        if link is not None and link.gw is not gw:
            return checks.read_account(link, log)
        return checks.read_account(link if link is not None else checks.Link(gw), log, reconnect=False)
    except Exception:                       # noqa: BLE001
        log("account line: IBKR's figures not read for this look: " + traceback.format_exc()[-200:])
        return None


HELD_TRIES = {}            # {(day, symbol): tries used}: a name IBKR has no bars for is asked for twice a day, not at every look


class _Quick:
    """bars() on `gw` with a timeout of its own, for a read before a look's states."""
    def __init__(self, gw, timeout):
        self.gw, self.timeout = gw, timeout

    def bars(self, *a, **k):
        return self.gw.bars(*a, **(k | {"timeout": self.timeout}))


def held_bars(gw, data, budget, timeout=20.0, before=False):
    """Daily bars for every name a sleeve holds outside the universe whose file in data/bars does not reach the last session.
    The 07:30 refresh reads them each morning, so a name first bought during the day had none until the next morning, and its
    beta counted as 1.0 in the state's beta-weighted figure (12 Dec 2026: 279 of December's 2,453 looks; on 8 Dec cand3c-ml,
    long an inverse fund, was told -1.68x where its bars give -2.66x). The risk line's "volatility unknown" and ML5's book line
    (its net, its dollar move, its nights, the name "left out") read the same file. After each look's fill sync, and (before=True) briefly
    before the next look's states for what filled in between. No name is begun after `budget` seconds, and a name takes at
    most two requests of `timeout`. A history read that times out raises and leaves the session up (tws _request: only the
    order and position reads drop it), and its late answer is thrown away by its number. Before a look nothing more: the first
    failure ends it, and a session that is down is left to the look's own relink. A name has two tries a day: an answer (bars,
    or an error) uses one, no answer in time half of one, and a lost link none, which ends the pass. Logs; never raises."""
    try:
        known, dates = getattr(data, "k", None), getattr(data, "dates", None)
        if known is None or not dates:
            return
        if before and not getattr(gw._gw if isinstance(gw, Relinked) else gw, "connected", True):
            return
        day, need = datetime.now(ET).date().isoformat(), []
        for s in sorted(set().union(*(paper.book(n)["positions"] for n in paper.sleeves())) - set(known)):
            try:
                have = (barsmod.load(s) or {}).get("bars") or []
            except (OSError, ValueError):
                have = []
            if not (have and str(have[-1].get("date", ""))[:8] >= dates[-1]) and HELD_TRIES.get((day, s), 0) < 2:
                need.append(s)
        if not need:
            return
        t0, got, bad = time.time(), [], {}
        for s in need:
            if time.time() - t0 > budget:
                break
            used, lost = 1, False
            try:
                barsmod.refresh(_Quick(gw, timeout), s)
                got.append(s)
            except Exception as e:                  # noqa: BLE001 - one name never costs the rest
                bad[s] = f"{type(e).__name__}: {str(e)[:80]}"
                lost = getattr(e, "code", None) in checks.CONN_CODES
                used = 0 if lost else 0.5 if "no reply" in str(e).lower() else 1
            HELD_TRIES[(day, s)] = HELD_TRIES.get((day, s), 0) + used
            if lost or (before and s in bad):
                break
        log(f"daily bars of names held outside the universe: {len(got)} read ({', '.join(got)}), {len(bad)} failed {bad or ''}, "
            f"{len(need) - len(got) - len(bad)} left, {time.time() - t0:.1f}s")
    except Exception:                               # noqa: BLE001
        log("daily bars of held names not read: " + traceback.format_exc()[-200:])


def look_marks(data, d, live, names):
    """The look's marks as trader.PaperWorld.state builds a sleeve's (30 Nov 2026: one rule for the account line's two
    figures, so "whose values total" is the sum of the values the sleeves are told and the clause's "the price this look
    has for it" is true): the table's close for a universe name; for each of `names` outside the universe, the last close
    in data/bars dated the last session (the morning's refresh); then the delayed last prices on top. A name with none is
    left out: its average cost is the caller's."""
    marks = {s: x["close"] for s, x in data.features(d)[0].items() if not x.get("outside")}
    dates = getattr(data, "dates", None)
    last = dates[d - 1] if dates is not None and 0 < d <= len(dates) else None
    for s in names:
        if s not in marks and last is not None:
            try:
                doc = barsmod.load(s) or {}
            except (OSError, ValueError):
                doc = {}
            b0 = (doc.get("bars") or [{}])[-1]
            if b0.get("close") and b0.get("date") == last:
                marks[s] = b0["close"]
    return marks | (live or {})


def unheld_gross(link, data, d, live, gw=None):
    """The dollars of the account's gross in positions no sleeve holds, for the account line (16 Nov 2026: the Gateway may
    still list names IBKR removed at the weekend's cash reset, 70 names and $775,595 of gross on 15 Nov, which no Week 6
    sleeve holds). positions() is read once a look on the account line's connection, with its 5 s bound and skip rule
    (checks.Link.read). Per symbol, the account's signed position A less the sleeves' ledgers' sum L: the part the ledgers
    do not explain is A - L when A is the same sign as L and larger, all of A when L is the other sign (or zero), else
    nothing. Valued as PaperWorld.state values a held name (30 Nov 2026, the review: the clause says "each at the price
    this look has for it or, where it has none, at IBKR's average cost"): the delayed last, else the table's close (a
    universe name), else the last close in data/bars dated the last session (a name outside the universe; the morning's
    refresh), else the row's average cost; summed in absolute value. None (one log line) when positions() or a ledger
    was not read: the clause is then left out.
    24 Nov 2026: with gw (client 10), the ledgers are summed twice: as they stand when positions() is read, and again after
    the fills IBKR has reported since are booked (paper.sync_fills); per symbol the smaller unexplained part counts. At
    09:30 the look syncs at 09:30:45 and reads the account about 35-85 s later, after every held name's quote; the fills in
    between were in positions() and in no ledger, so the clause counted the sleeves' own opening trades ($257,994 on 23 Nov,
    $8,686 on 24 Nov): the second sum explains those. A fill after positions() was read (a stop covering a short) would
    leave the second sum short of the account; the first sum explains that one. A position no sleeve holds is unexplained
    by both and counts in full when no sleeve trades that name in either window. Known limits (the review of 24 Nov): a
    sleeve's fill on such a name in either window can make one sum explain part of it, so the figure can be too low by
    up to that fill; and a fill toward the account's sign before the read with one against it after (in one sleeve or
    across sleeves) is still counted, up to the smaller of the two. Splitting the synced fills by execution time against
    the read would remove both. A failed sync leaves the clause out."""
    def held_now():
        held = {}
        for name in paper.sleeves():
            for s, p in paper.book(name)["positions"].items():
                held[s] = held.get(s, 0) + float(p["quantity"])
        return held

    def unexplained(a, h):
        return a - h if (a * h > 0 and abs(a) > abs(h)) else a if a * h <= 0 else 0.0

    try:
        rows = link.read("positions")
        acct, cost = {}, {}
        for r in rows or []:
            if r.get("quantity"):
                acct[r["symbol"]] = acct.get(r["symbol"], 0) + float(r["quantity"])
                cost.setdefault(r["symbol"], r.get("avg_cost"))
        before = after = held_now()
        if gw is not None:
            paper.sync_fills(gw)
            after = held_now()
        marks = look_marks(data, d, live, acct)   # as PaperWorld.state values a held name
        total = 0.0
        for s, a in acct.items():
            u1, u2 = unexplained(a, before.get(s, 0.0)), unexplained(a, after.get(s, 0.0))
            u = u1 if abs(u1) <= abs(u2) else u2       # both have a's sign (or are 0)
            if u:
                px = marks.get(s) if marks.get(s) is not None else cost.get(s)
                total += abs(u) * float(px)
        return total
    except Exception as e:                  # noqa: BLE001
        log(f"account line: positions no sleeve holds not computed ({type(e).__name__}: {str(e)[:150]})")
        return None


def settle_orders(rows, sleeve):
    """An orders() snapshot read before a fill sync, settled by the fills the sync then booked (24 Nov 2026, the review of
    catch_up): each of this sleeve's working rows whose booked fills reach its quantity is marked Filled (so
    paper.open_orders leaves it out); one partly filled has remaining set to its quantity less those fills (or IBKR's
    remaining, if that is smaller). Other sleeves' rows and rows IBKR already ended are left as they are. New dicts; the
    snapshot is not changed. A fill booked can't be undone, so this never hides an order that can still fill."""
    done = {"Filled", "Cancelled", "ApiCancelled", "Inactive"}
    booked = {}
    for f in paper.fills():
        if f.get("sleeve") == sleeve and f.get("ref"):
            booked[f["ref"]] = booked.get(f["ref"], 0.0) + float(f.get("shares") or 0)
    out = []
    for r in rows or []:
        q = booked.get(r.get("ref"), 0.0)
        if paper.sleeve_of(r.get("ref")) != sleeve or r.get("status") in done or q <= 0:
            out.append(r)
            continue
        total = float(r.get("quantity") or 0)
        if q >= total:
            out.append({**r, "status": "Filled"})
        else:
            left, rem = total - q, r.get("remaining")
            if isinstance(rem, (int, float)) and not isinstance(rem, bool):
                left = min(left, float(rem))
            out.append({**r, "remaining": left})
    return out


def catch_up_sleeve(gw, name, live=None, dry_run=False):
    """Just before a sleeve's state is built: reads IBKR's orders, then books the fills IBKR has reported since the
    last sync, then quotes this sleeve's held names the look has no mark for. Returns the orders rows, which the
    state is built from (build's orders: its open-orders list, its names in play and the orders IBKR ended in
    "Since your last decision"). Every sleeve, the first gpt-oss sleeve and the Claude sleeves included (24 Nov
    2026: at the 09:30 look on 23 Nov those two were built from the books as at the 09:30:45 sync, about 80 s
    before their states, while their orders were read live as each state was built, so base-90k-ml was shown 14
    shorts its stops had covered at the open, with no stop, and 4.11x gross for 2.94x, and covered them again;
    fable-ml was shown three positions it had closed). Orders first, then fills, the order close_only v2.1
    (DESIGN C) uses, so an order that fills between the two reads (a window that includes waiting for client
    10 behind other sleeves' research calls) is never shown as neither held nor working: once the sync has
    booked its fills, its snapshot row is settled from them (filled in full: shown filled, so not listed;
    partly: its remaining is what the booked fills leave). One that fills later (during the quotes or the
    build) shows as working with no fill yet, as it stood at the sync, and its fill reaches the next look. An
    error raises: it costs this sleeve's look, as a failed re-sync has since 11 Nov.

    25 Nov 2026 (the Researcher's choice of 24 Nov): with close_only v2.1 on and not in a dry run, this sleeve's
    close_only check runs between the fill sync and the settling (co_before_state), on those orders and fills, so
    the state shows each exit as it stands at the broker; if the check changed something at the broker, the orders
    are read and the fills synced again, in that order, and the state is built from that second read."""
    snap = gw.orders()
    paper.sync_fills(gw)
    snap = co_before_state(gw, name, snap, dry_run)
    snap = settle_orders(snap, name)
    if live is not None:            # the look's marks: held names it has none for are quoted now
        missing = sorted(set(paper.book(name)["positions"]) - set(live))
        for q in (gw.quotes(missing) if missing else []):
            m = None if q.get("error") else paper.mark(q)
            if m is not None:
                live[q["symbol"]] = m
    return snap


def co_before_state(gw, sleeve, rows, dry_run=False):
    """A sleeve's close_only check just before its state is built (25 Nov 2026; the Trading Model Researcher's choice of
    24 Nov), inside catch_up_sleeve: rows is IBKR's orders, read before the fill sync that has just run (DESIGN C's
    order). With close_only v2.1 off or in a dry run it does nothing and returns rows. Else the check runs on them, so
    the state shows each exit as it stands at the broker (23 Nov, 09:30: 14 held rows in 9 sleeves were shown "held
    (waits for <ref>)" beside entries already filled; 8 looks cancelled an exit and 4 placed one again). When it changed
    something at the broker (a release or a cancel sent; a raise or reduction confirmed, not yet confirmed, or met by an
    order that had ended), IBKR's orders are read again and the fills synced again, in that order, and those rows are
    returned for the state; else rows. A modify that sent nothing, or a held row cancelled or expired in the ledger, needs
    no new read. One pass (the third review of 25 Nov: a second pass read the orders before IBKR listed an unacknowledged
    release and sent a second exit into its room, and turned an unconfirmed reduction into a cancel within seconds); a
    fill that lands while the check waits for IBKR is booked by that sync and shows as it stood (an entry filled, its
    exit still held), and the next check (act's tail, the minute check) acts on it. The time is logged when the check
    changed something or took 2 s or more (it runs under the look's ledger lock, and IBKR's acknowledgement can take
    seconds). The check never raises (a failure is logged and the state is built as before); a failed read here raises,
    as catch_up_sleeve's own do."""
    if dry_run or not co.V2:
        return rows
    t0, moved = time.time(), []
    try:
        done = paper.close_only_check(gw, sleeve, log=log, fail_log=log, rows=rows, synced=True, place_ok=not HOLD.exists())
        moved = [d for d in done if d[0] in ("cancel", "release")
                 or (d[0] in ("grow", "reduce") and d[3] in (True, None, "gone"))]
    finally:
        secs = time.time() - t0
        if moved or secs >= 2:
            log(f"{sleeve}: close_only check before the state: {len(moved)} change(s), {secs:.1f}s")
    if not moved:
        return rows
    rows = gw.orders()
    paper.sync_fills(gw)
    return rows


class OrdersAt:
    """Client 10 with orders() answered from one snapshot (catch_up's, read before the fills are synced), for one sleeve's
    state build only (24 Nov 2026); every other call goes to the connection itself. build() puts the connection back on
    the world before it returns, so placing and close_only read IBKR's orders live."""

    def __init__(self, gw, rows):
        self._gw, self._rows = gw, list(rows or [])

    def orders(self):
        return [dict(r) for r in self._rows]

    def __getattr__(self, name):
        return getattr(self._gw, name)


def sleeves_total(data, d, live):
    """The sleeves' values summed, each from its ledger at the look's marks (look_marks, as each sleeve's own state values
    it: delayed last prices, else the table's close, else a name outside the universe at its bars close of the last
    session, else cost), for the account line's "whose values total". None (logged) if it fails."""
    try:
        names = set()
        for name in paper.sleeves():
            names |= set(paper.book(name)["positions"])
        marks = look_marks(data, d, live, names)
        total = 0.0
        for name in paper.sleeves():
            b = paper.book(name, marks)
            total += b["cash"] + sum(p["quantity"] * (p.get("mark") if p.get("mark") is not None else p["avg_cost"])
                                     for p in b["positions"].values())
        return total
    except Exception:                       # noqa: BLE001
        log("account line: the sleeves' total not computed: " + traceback.format_exc()[-200:])
        return None


def refresh():
    syms = trader.universe()
    held = set()
    for name in paper.sleeves():
        held |= set(paper.book(name)["positions"])
    try:                                                # names traded in the last days too: one sold yesterday still needs
        import carry_record                             # yesterday's bar for the record of its last carried night
        held |= carry_record.recent_names()
    except Exception:                                   # noqa: BLE001
        log("recent names for the bars refresh not read: " + traceback.format_exc()[-200:])
    bad = []
    with gateway() as gw:
        for s in sorted(set(syms) | held):
            try:
                barsmod.refresh(gw, s)
            except Exception as e:
                bad.append(f"{s}: {e}")
    log(f"refreshed bars for {len(set(syms) | held)} symbols; {len(bad)} failed {bad[:5]}")
    book_dividends()                                    # a missed record's dividends, before the first look
    try:                                                # each sleeve's carried book and what the open did to it, for the
        import carry_record                             # nights whose bars are in (carry_record.py; a record, read by no
        log(carry_record.update())                      # model). update() never raises; the import might.
    except Exception:                                   # noqa: BLE001
        log("carry record failed: " + traceback.format_exc()[-300:])
    try:                                                # every sleeve's rate line (rates.py); never fails the refresh
        r = rates.fetch()
        log(f"rates: target {r['target']} as of {r['target_as_of']}, 3-month bill {r['bill3m']} as of {r['bill3m_as_of']}")
    except Exception as e:                              # noqa: BLE001 - ml_research.fred redacts the key
        log(f"rates fetch failed ({type(e).__name__}); the line keeps the last figures until they are {rates.STALE_DAYS} days old")
    macro_check(datetime.now(ET))
    from ml_research import keys
    if not keys.get("SEC_CONTACT"):                     # www.sec.gov refuses a reader without a contact (22 Dec 2026)
        log("SEC_CONTACT is not set: a new filing's text can't be opened in a look (its items are shown); lists and forecasts are not affected")
    if any(m.get("ml") for m in paper.sleeves().values()):
        import fetch_extra                              # inputs of the ML arm's cost and market-vol forecasts
        with gateway() as gw:
            u = sorted(set(syms))
            bad = fetch_extra.update(gw, ["SPY"] + [x for x in u if x != "SPY"], "iv") + fetch_extra.update(gw, u, "bidask")
        log(f"refreshed implied vol and bid/ask history; {len(bad)} failed {bad[:3]}")
        compute_versions()
        warm_outside()                                  # in the background; never fails the refresh
        ml2_guard()
        try:                                            # earnings calendar + history (wave C); never fails the refresh
            import fetch_av
            r = fetch_av.daily(22)
            log(f"Alpha Vantage: calendar rows {r['calendar']}, history +{len(r['history'])}, {r['remaining']} to go, "
                f"{len(r['errors'])} errors {r['errors'][:2]}")
        except Exception as e:                          # noqa: BLE001
            log(f"Alpha Vantage capture failed: {type(e).__name__}")


COMPUTE_RETRY = {"day": None, "versions": [], "last": None}   # versions whose morning compute failed: compute_retry()


def compute_versions(only=None):
    """Each version in use writes its own cache, ML2 first. ML2 is computed whenever any version is in use, on a sleeve
    or not: ML3 and ML4 read ML2's file, and from Week 6 (16 Nov 2026) no sleeve is on ML2, so without this they would
    serve ML2's last file as stale. ML2's failure raises, so the refresh retries as it always has. Another version's is
    logged and goes on COMPUTE_RETRY, and the loop tries that version again alone (compute_retry): it never costs the
    other versions their forecasts, and one missing column (gap1) never re-runs the whole refresh. An unregistered
    version has no look anyway. only: just these versions (the retry). Returns the versions that failed."""
    used = ml_tools.in_use(paper.sleeves())
    order = ([ml_tools.DEFAULT] if used and ml_tools.DEFAULT not in used else []) + used
    if only is not None:
        order = [v for v in order if v in only]
    failed, ran = [], {}                    # ran: compute functions already run in this pass (ML5.0's is ML4.2's)
    for v in order:
        if v not in ml_tools.VERSIONS:
            log(f"no forecasts for {v}: not in ml_tools.VERSIONS")
            continue
        try:
            fn = ml_tools.module(v).compute
            if fn in ran:                   # one file serves both versions: computed once, said once
                log(f"forecasts for the ML arm ({ml_tools.module(v).VERSION}): {ran[fn]}'s file, computed above")
                continue
            as_of, fc = fn()
            ran[fn] = v
            log(f"forecasts for the ML arm ({ml_tools.module(v).VERSION}): as of {as_of}, {len(fc)} symbols")
        except Exception:                               # noqa: BLE001
            if v == ml_tools.DEFAULT:
                raise
            failed.append(v)
            log(f"{v} forecasts failed: " + traceback.format_exc()[-300:])
    if only is None:                                    # the morning's result; the retry keeps its own
        now = datetime.now(ET)
        COMPUTE_RETRY.update(day=now.date(), versions=failed, last=now)
    return failed


def compute_retry(now=None):
    """Try again, alone, each version whose compute failed at this morning's refresh: every 5 minutes until it succeeds
    or the day's last look time (15:45, a 15-minute sleeve's; 12:45 on a half day) has passed. The loop calls it between jobs, so never during a look; a compute
    takes seconds and a look reads a new file at its next call. Never raises. (16 Nov 2026: with every sleeve on ML4, a
    failed ML4 compute would have left gap1 "unavailable" all day with no second try; the Trading Model Researcher.)"""
    try:
        st = COMPUTE_RETRY
        now = now or datetime.now(ET)
        last = (datetime.combine(now.date(), close_time(now.date())) - timedelta(minutes=15)).time()
        if not st["versions"] or st["day"] != now.date() or now.time() >= last:
            return
        if st["last"] is not None and now - st["last"] < timedelta(minutes=5):
            return
        st["last"] = now
        log(f"forecasts: trying {', '.join(st['versions'])} again")
        st["versions"] = compute_versions(only=list(st["versions"]))
        log("forecasts: the retry succeeded" if not st["versions"] else f"forecasts: {', '.join(st['versions'])} still failing")
    except Exception:                                   # noqa: BLE001
        log("forecasts: the retry failed: " + traceback.format_exc()[-300:])


WARM = None     # the outside-name warm-up's process (warm_outside.py), so two never run at once
WARM_T = ""     # when it started, ET, as warm_outside.jsonl's "t": its own summary line is the one at or after it


def warm_outside(now=None, popen=subprocess.Popen):
    """Start warm_outside.py in the background once the forecasts are computed: before the first look it scores the
    names outside ML2's cached universe (recently asked, then the broad universe) with the look's own functions, so a
    look reads them at once instead of scoring them inside its time cap (Clayton, 9 Nov: "a major issue"; a fix for
    every ML sleeve, Base + ML2.2 included, 9 Nov 13:00 MYT). Only on a trading day with a sleeve that has the tool,
    never two at once; never blocks or raises."""
    global WARM, WARM_T
    try:
        now = now or datetime.now(ET)
        if not trading_day(now.date()) or not any(m.get("ml") and m.get("model") != HOLD_MODEL
                                                  for m in paper.sleeves().values()):
            return
        warm_poll()                                     # a run that has ended is logged first
        if WARM is not None:
            log(f"outside-name warm-up still running (pid {WARM.pid}); not started again")
            return
        LIVE.mkdir(parents=True, exist_ok=True)
        with open(LIVE / "warm_outside.out.log", "a", encoding="utf-8") as out:     # the child has its own handle
            out.write(f"=== {now:%Y-%m-%d %H:%M:%S} ET\n")
            out.flush()
            WARM_T = f"{now:%Y-%m-%d %H:%M:%S}"
            WARM = popen([sys.executable, str(ROOT / "warm_outside.py")], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        log(f"outside-name warm-up started (pid {WARM.pid}); per name in runs/live/warm_outside.jsonl")
    except Exception as e:                              # noqa: BLE001
        try:
            log(f"outside-name warm-up not started: {type(e).__name__}: {str(e)[:200]}")
        except Exception:                               # noqa: BLE001
            pass


def warm_poll():
    """Each loop pass, as macro_intraday polls its build: once the warm-up has ended, log its exit code and its summary
    line (stopped, names, ML2 rows kept). Never raises."""
    global WARM
    try:
        code = None if WARM is None else WARM.poll()
        if code is None:
            return
        WARM, s = None, None
        try:
            for ln in reversed((LIVE / "warm_outside.jsonl").read_text(encoding="utf-8").splitlines()):
                d = json.loads(ln) if '"summary"' in ln else {}
                if d.get("summary"):
                    s = d if str(d.get("t", "")) >= WARM_T else None
                    break
        except (OSError, ValueError, AttributeError):
            s = None
        log(f"outside-name warm-up ended (exit {code}): "
            + (f"stopped {s.get('stopped')}, {s.get('names')} names, {s.get('ml2_kept')} ML2 rows kept" if s
               else "no summary line from this run in runs/live/warm_outside.jsonl"))
    except Exception as e:                              # noqa: BLE001
        try:
            log(f"outside-name warm-up poll failed: {type(e).__name__}: {str(e)[:200]}")
        except Exception:                               # noqa: BLE001
            pass


WIDEN_UNTIL = "19:45"          # ET: the 40 names' update asks for nothing after this, however slow the Gateway was


def widen_update(popen=subprocess.Popen):
    """After the 16:15 record: widen_fetch.py --update in the background, the day's bars of the 40 outside names the Researcher
    refits with (data/widen40; 12 Dec). At the record, because 30-minute bars are kept as traded and IBKR revises them
    overnight. No live model reads the folder and nothing waits for it: its own process and client id, after the record's own
    requests, none after WIDEN_UNTIL (the 20:05 sync and the 23:50 pass ask for no history), and what goes wrong in it is in
    its own logs there (fetch.log; update.out.log for what it could not log). Never raises. Off while the folder is not there."""
    try:
        folder = ROOT / "data" / "widen40"
        if not (folder / "bars30").is_dir():
            return
        with open(folder / "update.out.log", "a", encoding="utf-8") as out:      # the child has its own handle
            p = popen([sys.executable, str(ROOT / "widen_fetch.py"), "--update", "--until", WIDEN_UNTIL], cwd=ROOT, stdout=out,
                      stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        log(f"the 40 outside names' bars: update started (pid {p.pid}); data/widen40/fetch.log")
    except Exception as e:                              # noqa: BLE001
        log(f"the 40 outside names' bars: update not started: {type(e).__name__}: {str(e)[:200]}")


def ml2_guard():
    """Logged, never blocking: an upgrade must not reach ML2 (ml_tools.changed_files)."""
    try:
        moved = ml_tools.changed_files()
        if moved:
            log(f"ML2 CHANGED since its manifest: {moved}")
    except Exception:                                   # noqa: BLE001
        log("ML2 guard failed: " + traceback.format_exc()[-300:])


def book_dividends(gw=None):
    """dividends.book with its result logged, on gw or a new client-10 connection; never raises (F6, Clayton 26 Oct)."""
    try:
        if gw is None:
            with gateway() as g:
                rows = dividends.book(g, log=log)
        else:
            rows = dividends.book(gw, log=log)
        log(f"dividends: {len(rows)} booked" + "".join(f"; {r['sleeve']} {r['symbol']} ex {r['ex_date']} {r['quantity']:+} x "
                                                      f"{r['per_share']} = {r['amount']:+.2f}" for r in rows))
    except Exception:                                   # noqa: BLE001
        log("dividends failed: " + traceback.format_exc()[-300:])


NOT_RUN = "context nearly full ("      # how agent.gptoss_look answers a call it did not run for lack of room


def research_summary(trace, call, table_rows):
    """What a look researched. A call the loop did not run for lack of room is no research and no check, and its symbols
    were not researched (16 Nov 2026: such a call came back with one line, not data); a dropped turn has no "tool" at all.
    A call answered with a limit text is counted as before."""
    ran = lambda t: not str(t.get("result", "")).startswith(NOT_RUN) and not (     # an Inkling reply's later call after
        t.get("tool") != "submit" and isinstance(t.get("not_run"), str))           # the line that opened the submit (20 Nov)
    not_run = sum(1 for t in trace if t.get("tool") and t["tool"] != "submit" and not ran(t))
    trace = [t for t in trace if ran(t)]
    calls = [t for t in trace if t.get("tool") and t["tool"] not in ("submit", "check_orders")]   # checks are not research (14 Nov)
    used = {}
    researched = set()
    for t in calls:
        used[t["tool"]] = used.get(t["tool"], 0) + 1
        researched |= set(tools.symbols_in(t["tool"], t.get("args")))
    traded = sorted({str(o.get("symbol", "")).upper().strip() for o in (call or {}).get("place", []) if isinstance(o, dict)})
    return {"research_calls": len(calls), "tools": used, "researched": sorted(researched), "traded": traded,
            "traded_researched": sorted(set(traded) & researched), "traded_not_in_table": sorted(set(traded) - set(table_rows)),
            "order_checks": sum(1 for t in trace if t.get("tool") == "check_orders"),
            "calls_not_run": not_run, "turns_dropped": sum(1 for t in trace if t.get("dropped"))}


MEMO = LIVE / "memo.json"   # each sleeve's own notes from its last look (submit's `notes`), shown at its next look


def load_memo(name):
    return paper._read_json(MEMO, {}).get(name, {})


NOTES_CAP = {"claude": 8000, "gpt-oss": 2000}   # characters kept for the next look. gpt-oss stays at the 2,000 it was
                                                # trained with; Opus, told its cap, was cut silently at 2,000 in week 2
                                                # (118 memos, a median 28% lost)


def save_memo(name, now, call, model=""):
    if not call:                      # no valid decision: the previous notes stay
        return
    cap = NOTES_CAP["claude" if str(model).startswith("claude-") else "gpt-oss"]
    d = paper._read_json(MEMO, {})
    d[name] = {"when": f"{now:%a %d %b %H:%M} ET", "notes": str(call.get("notes") or "")[:cap]}
    paper._write_json(MEMO, d, indent=1)


def effort(meta):
    """The sleeve's reasoning effort: each model's maximum unless sleeves.json says otherwise (Clayton, 18 Oct)."""
    return meta.get("effort") or ("max" if meta["model"].startswith("claude-") or inkling.is_inkling(meta["model"]) else "high")


def forced_mode_of(meta):
    """How a gpt-oss sleeve's opened submit is written (agent.gptoss_look's forced_mode): the sleeve's "forced_mode" if it is
    one of agent.FORCED_MODES, else agent.FORCED_MODE ("plain" until it is changed). Per sleeve because the Researcher's
    second forced-submit draw (15 Nov, preliminary) read base and the candidates differently, so the setting may differ
    by sleeve; no sleeve sets it until Clayton says which. None for a Claude sleeve (its submit is never opened for it)
    and for an Inkling sleeve (inkling.look names submit in tool_choice instead; 20 Nov)."""
    if str(meta.get("model", "")).startswith("claude-") or inkling.is_inkling(meta.get("model")):
        return None
    v = meta.get("forced_mode")
    return v if v in agent.FORCED_MODES else agent.FORCED_MODE


def final_line_of(meta):
    """Whether a gpt-oss sleeve's limit line that opens the submit states the facts (agent.gptoss_look's final_line): the
    sleeve's "final_line" if it is true or false, else agent.FINAL_LINE (off until it is changed). None for a Claude sleeve."""
    if str(meta.get("model", "")).startswith("claude-"):
        return None
    v = meta.get("final_line")
    return v if isinstance(v, bool) else agent.FINAL_LINE


def cadence_of(meta):
    """A sleeve's minutes between looks: sleeves.json "cadence" 15 (a gpt-oss or Inkling sleeve; it also gets the
    quarter-hour looks), else 30. A Claude sleeve stays at 30 (its CLI lanes are capped by WINDOW; switch_bad says so)."""
    v = meta.get("cadence")
    return 15 if v == 15 and not isinstance(v, bool) and not str(meta.get("model", "")).startswith("claude-") else 30


def quarter_sleeves(sleeves):
    """The sleeves a quarter-hour look runs: those at cadence 15."""
    return sorted(k for k, v in sleeves.items() if cadence_of(v) == 15)


def base_model_of(meta):
    """The base model a base-weight gpt-oss sleeve samples on: sleeves.json "base_model" if it names BASE or a variant of it
    ("openai/gpt-oss-120b:peft:131072"; the Trading Model Researcher, 20 Nov 2026, for the text-B base sleeves from Week 7
    on its decision of Sat 21 Nov), else BASE. None for a checkpoint (it runs on its own trained base), Claude or Inkling
    sleeve."""
    if str(meta.get("model", "")) not in ("base", BASE):
        return None
    v = meta.get("base_model")
    return v if isinstance(v, str) and (v == BASE or variant_context(v)) else BASE


def variant_context(name):
    """n for a base model named exactly "<BASE>:peft:<n>" with n a whole number from 32,768 to 1,048,576, else None."""
    m = re.fullmatch(re.escape(BASE) + r":peft:(\d+)", str(name or ""))
    n = int(m.group(1)) if m else None
    return n if n is not None and agent.CONTEXT <= n <= 1048576 else None


def trained_base_of(meta):
    """A checkpoint sleeve's trained base, for its context only: sleeves.json "base_model" naming a variant
    "<BASE>:peft:<n>" on a sleeve whose model is a checkpoint (tinker://...), else None. The sampler still loads the
    checkpoint by its path; this only tells the loop how much room the look has (the Trading Model Researcher, 30 Nov
    2026: a candidate trained on openai/gpt-oss-120b:peft:131072). The loop cannot check which base a checkpoint was
    trained on: naming 131,072 for a checkpoint of the 32,768 model would let a prompt pass 32,768 and lose the look."""
    m = str(meta.get("model", ""))
    if not m.startswith("tinker://"):
        return None
    v = meta.get("base_model")
    return v if isinstance(v, str) and variant_context(v) else None


SERVED_BASE = {}    # checkpoint path -> the base Tinker serves its sampler on (SamplingClient.get_base_model), per loop run
BASE_READ_SECS = 15.0   # the read's own bound: tinker 0.35.0's get_base_model() waits with no deadline (its retries can
                        # run 5 minutes or more), so a read with no answer by then costs the look this much, never more


def served_base(smp, secs=None):
    """smp.get_base_model() on a daemon thread, waited for at most secs (BASE_READ_SECS): its answer, or the error it
    raised, or TimeoutError. A read still running is left behind (a daemon thread holds no exit)."""
    box = {}

    def read():
        try:
            box["base"] = smp.get_base_model()
        except BaseException as e:          # noqa: BLE001 - handed to the caller
            box["error"] = e

    t = threading.Thread(target=read, name="served-base", daemon=True)
    t.start()
    t.join(BASE_READ_SECS if secs is None else secs)
    if t.is_alive():
        raise TimeoutError(f"no answer within {BASE_READ_SECS if secs is None else secs:g} s")
    if "error" in box:
        raise box["error"]
    return box.get("base")


def look_context(name, meta, smp):
    """(the look's context, the served base or None) for a gpt-oss sleeve with its sampling client smp. A checkpoint naming
    its trained base (trained_base_of) gets that variant's context only when Tinker serves the checkpoint's sampler on that
    base (smp.get_base_model(), read once per path per loop run, about a second, bounded by BASE_READ_SECS); otherwise
    agent.CONTEXT, with a log line
    (the review of 30 Nov: a checkpoint of the 32,768 model declared on 131,072 would ask for room its server does not
    have, and its looks would fail with nothing naming the cause). Any other sleeve: (context_of(meta), None), no call."""
    ctx = context_of(meta)
    declared = trained_base_of(meta)
    if declared is None:
        return ctx, None
    path = str(meta.get("model"))
    served = SERVED_BASE.get(path)
    if served is None:
        try:
            served = served_base(smp)
        except Exception as e:              # noqa: BLE001
            log(f"{name}: the checkpoint's base was not read ({type(e).__name__}: {str(e)[:150]}); this look has "
                f"{agent.CONTEXT:,} tokens of context")
            return agent.CONTEXT, None
        if isinstance(served, str) and served:
            SERVED_BASE[path] = served
    if served != declared:
        log(f"{name}: base_model {declared!r} is declared, but Tinker serves this checkpoint on {served!r}; this look has "
            f"{agent.CONTEXT:,} tokens of context")
        return agent.CONTEXT, served
    return ctx, served


def context_of(meta):
    """The look's context: an Inkling sleeve's (inkling.context_of); a base-weight gpt-oss sleeve on a variant named
    "<BASE>:peft:<n>", or a checkpoint sleeve whose trained base is one (trained_base_of), its "context" if a whole
    number up to n, else n; any other gpt-oss sleeve agent.CONTEXT (32,768); None for a Claude sleeve. A "context"
    without such a variant changes nothing (switch_bad says so)."""
    m = str(meta.get("model", ""))
    if m.startswith("claude-"):
        return None
    if inkling.is_inkling(m):
        return inkling.context_of(meta)
    n = variant_context(base_model_of(meta) or trained_base_of(meta))
    if not n:
        return agent.CONTEXT
    v = meta.get("context")
    return v if isinstance(v, int) and not isinstance(v, bool) and agent.MIN_ROOM < v <= n else n


def next_look_of(meta):
    """Whether the sleeve's system text has trader.NEXT_LOOK: sleeves.json "next_look" true on a text-B sleeve that is not a
    Claude sleeve (the Researcher, 20 Nov: per sleeve, so a sleeve can have a twin without it)."""
    return (meta.get("next_look") is True and trader.text_of(meta) == "B"
            and not str(meta.get("model", "")).startswith("claude-"))


def _b_gptoss_or_claude(meta, key):
    """sleeves.json `key` true on a text-B sleeve (Week 8's switches; the Claude sleeves too, unlike next_look)."""
    return meta.get(key) is True and trader.text_of(meta) == "B"


def outside_hours_of(meta):
    """Week 8: the sleeve's submit form has the outside_hours field (trader.TOOL_LIVE_OH; mcp_server with
    TRADER_OUTSIDE_HOURS), its system text the clause and its pre-open date line the sentence that makes it true."""
    return _b_gptoss_or_claude(meta, "outside_hours")


def premarket_of(meta):
    """Week 8: pre-market prices at looks before the open (premarket.py): the block after the positions table and the
    index line after the date line."""
    return _b_gptoss_or_claude(meta, "premarket")


def last_look_line_of(meta):
    """Week 8: the last look of a session says so in its date line (last_look_text)."""
    return _b_gptoss_or_claude(meta, "last_look_line")


def weekend_step_of(meta):
    """Week 8: the step in the steps line at the last look before a weekend or market holiday."""
    return _b_gptoss_or_claude(meta, "weekend_step")


def system_block_of(meta):
    """Week 8: the paragraph after the exposure-limit paragraph: trader.SYSTEM_BLOCKS[sleeves.json "system_block"] on a
    text-B sleeve; None if unset or unknown (switch_bad says so)."""
    k = meta.get("system_block")
    return trader.SYSTEM_BLOCKS.get(k) if isinstance(k, str) and trader.text_of(meta) == "B" else None


def submit_tool_of(meta):
    """The sleeve's submit form: text A's (with p_fill and p_win), text B's, or text B's with outside_hours."""
    return (trader.TOOL_LIVE_PROBS if trader.text_of(meta) == "A"
            else trader.TOOL_LIVE_OH if outside_hours_of(meta) else trader.TOOL_LIVE)


def next_session(d):
    """The trading day after `d` (weekends and HOLIDAYS skipped)."""
    n = d + timedelta(days=1)
    while not trading_day(n):
        n += timedelta(days=1)
    return n


def closed_span(d):
    """(next session, minutes from `d`'s close to its 09:30 open, kind): kind is "night", "weekend", "holiday" or
    "weekend and holiday" (a weekday holiday between them). Elapsed time, so a change of clocks counts."""
    from datetime import timezone as _utc
    nxt = next_session(d)
    a = datetime.combine(d, close_time(d), tzinfo=ET).astimezone(_utc.utc)
    b = datetime.combine(nxt, dtime(9, 30), tzinfo=ET).astimezone(_utc.utc)
    between = [d + timedelta(days=i) for i in range(1, (nxt - d).days)]
    wk, hol = any(x.weekday() >= 5 for x in between), any(x.weekday() < 5 for x in between)
    kind = "weekend and holiday" if wk and hol else "weekend" if wk else "holiday" if hol else "night"
    return nxt, int((b - a).total_seconds() // 60), kind


def span_text(minutes):
    h, m = divmod(int(minutes), 60)
    return f"{h} hours" + (f" {m} minutes" if m else "")


def is_last_look(now, cadence, d):
    """Whether the look that started at `now` (ET) is a `cadence`-minute sleeve's last of `d`'s session: its slot (the
    quarter hour it started in) is the close less one cadence (15:30 or 15:45; 12:30 or 12:45 on a half day)."""
    slot = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0)
    last = datetime.combine(d, close_time(d), tzinfo=ET) - timedelta(minutes=cadence)
    return trading_day(d) and slot.date() == d and slot.time() == last.time()


def last_look_text(d, next_look=True):
    """The last look's sentences (trader.LAST_LOOK_FIRST and LAST_LOOK_REST), every figure from the calendar. next_look
    False (the sleeve's last day) leaves off trader.LAST_LOOK_NEXT, "your next look is at 09:00 ET that day", and opens
    with trader.LAST_LOOK_FINAL in place of LAST_LOOK_FIRST's sentence (the Researcher, 10 Dec)."""
    nxt, minutes, kind = closed_span(d)
    return ((trader.LAST_LOOK_FIRST[kind] if next_look else trader.LAST_LOOK_FINAL) + " "
            + trader.LAST_LOOK_REST.format(close=close_time(d).strftime("%H:%M"), next=f"{nxt:%a} {nxt.day} {nxt:%b}",
                                         span=span_text(minutes), next_look=trader.LAST_LOOK_NEXT if next_look else ""))


def last_day_of(meta):
    """sleeves.json "last_day" (YYYY-MM-DD): the sleeve's last trading day (Clayton, 27 Nov: December runs to Thu 24 Dec),
    after which it has no look; None if absent or not a date."""
    v = meta.get("last_day")
    try:
        return date.fromisoformat(v) if isinstance(v, str) else None
    except ValueError:
        return None


# The exit facts of 16 Dec 2026 (trader.render_account's exit_facts, trader.result_line), on every sleeve (Clayton, Sat 12
# Dec: "Yes, build these five for Wednesday"). Rollback: TRADER_EXIT_FACTS=0 in the loop's environment.
EXIT_FACTS = os.environ.get("TRADER_EXIT_FACTS", "1") != "0"
# January 2027: the gpt-oss looks read a whole decision however it ends, ask once about an empty submit the loop opened, and keep
# the call of a turn too long to keep (agent.LOOK_FIXES). Rollback: TRADER_LOOK_FIXES=0 in the loop's environment.
LOOK_FIXES = os.environ.get("TRADER_LOOK_FIXES", "1") != "0"
END_NOTICE_SESSIONS = 6    # Clayton, 30 Nov 2026: the sleeves are told "Thu 17 to Thu 24 Dec", the six sessions through last_day


def end_notice_of(meta):
    """sleeves.json "end_notice": on how many sessions the sleeve is told its end, last_day counted (1: on that day alone; 2:
    from the session before). A whole number from 1 to 10; absent or anything else is END_NOTICE_SESSIONS (switch_bad says so)."""
    v = meta.get("end_notice")
    return v if type(v) is int and 1 <= v <= 10 else END_NOTICE_SESSIONS


def end_told(meta, d):
    """Whether the sleeve's system text carries trader.end_text on day d: d is on or before its last_day and fewer than
    end_notice_of sessions come after d through last_day (17 to 24 Dec 2026 for a last_day of 24 Dec and 6). False
    without a last_day."""
    ld = last_day_of(meta)
    if ld is None or d > ld:
        return False
    n, x = 0, d
    while x < ld:
        x += timedelta(days=1)
        n += trading_day(x)
    return n < end_notice_of(meta)


def told_before(last_day, sessions=None):
    """The sessions before `last_day` on which its sleeve is told of it (end_told), in order: 17, 18, 21, 22 and 23 Dec 2026 for
    24 Dec and `sessions` 6 (end_notice_of; None is END_NOTICE_SESSIONS); none for 1. The window trader.end_text names."""
    out, x = [], last_day
    while len(out) < (sessions or END_NOTICE_SESSIONS) - 1:
        x -= timedelta(days=1)
        if trading_day(x):
            out.append(x)
    return out[::-1]


def has_next_look(meta, d):
    """Whether the sleeve looks again after day d: not on or after its last_day."""
    ld = last_day_of(meta)
    return not (ld is not None and d >= ld)


def book_module(meta):
    """The sleeve's forecast module when it draws a book line (it has book_of: ML5), else None (no tool, ML2 to ML4)."""
    if not meta.get("ml"):
        return None
    mod = ml_tools.module(meta.get("ml_tool"))
    return mod if callable(getattr(mod, "book_of", None)) else None


def book_for(name, meta, st, d, close, at):
    """ML5 (Clayton, 30 Nov 2026: every ML sleeve): the book the forecast tool's book line is drawn from, for the look that
    started at `at` (its slot, ET) on day d with d's close `close` (a time). Built from the look's own state, after it is
    made. None on and after the sleeve's last_day (the sleeve's result is taken at that day's close, and the line describes the
    night after it: the Researcher, 12 Dec), and when book_of raises: a failure costs the line, never the look, and is
    logged. The module's own lost-line notes (forecast5.LOG) go to live.log too.
    ML5.4 (from Thu 17 Dec 2026): on a day the sleeve's end is told (end_told) and before its last_day, the book also
    carries "last_day" (YYYY-MM-DD), from which the tool prints the to_end line and the book line's last-day sentences;
    otherwise the key is absent (book_of is then called exactly as before)."""
    mod = book_module(meta)
    if mod is None:
        return None
    mod.LOG = lambda msg: log(f"forecast tool: {msg}")    # log is looked up at each call (tests rebind live.log)
    if not has_next_look(meta, d):
        return None
    try:                                    # a look run by hand on a day with no session has no "today's close": no
        ld = last_day_of(meta)              # look time, so the module leaves that sentence off
        told = ld is not None and d < ld and end_told(meta, d)
        return mod.book_of(st, d, close_hhmm=f"{close:%H:%M}", next_open=next_session(d),
                           look_hhmm=f"{at:%H:%M}" if trading_day(d) else None,
                           **({"last_day": ld.isoformat()} if told else {}))
    except Exception:                       # noqa: BLE001
        log(f"{name}: book line off for this look: " + traceback.format_exc()[-200:])
        return None


def weekend_text(d):
    """trader.WEEKEND_STEP for the last look before a weekend or market holiday; None before an ordinary night."""
    _, minutes, kind = closed_span(d)
    return None if kind == "night" else trader.WEEKEND_STEP.format(what=trader.WEEKEND_WHAT[kind], span=span_text(minutes))


def sleeve_header(header, meta, now, d, session):
    """The look's date line for one sleeve (Week 8): outside_hours's pre-open sentence, and the last look's line after
    "prices are delayed about 15 minutes." December's end: on the sleeve's last_day, trader.LAST_DAY_LINE after the
    day sentence ("Date: ... ET.") at every look, pre-open included. Other sleeves get `header` unchanged."""
    h = header                              # never raises: an anchor that is not there leaves the line as it is
    ld = last_day_of(meta)
    if ld is not None and d == ld and h.startswith("Date: ") and " ET. " in h:
        h = h.replace(" ET. ", " ET. " + trader.LAST_DAY_LINE + " ", 1)
    if not session and outside_hours_of(meta) and h.count(trader.PREOPEN) == 1:
        h = h.replace(trader.PREOPEN, trader.PREOPEN_OH)
    if (session and (last_look_line_of(meta) or (ld is not None and d == ld))        # last_day: every sleeve (the Researcher,
            and is_last_look(now, cadence_of(meta), d) and h.count(trader.DELAYED) == 1):    # 12 Dec), the switch off or on
        h = h.replace(trader.DELAYED, trader.DELAYED + " " + last_look_text(d, has_next_look(meta, d)))
    return h


def range_line_of(meta):
    """Whether the sleeve's state has the range line (trader.book_range): sleeves.json "range_line" true, the same sleeves."""
    return (meta.get("range_line") is True and trader.text_of(meta) == "B"
            and not str(meta.get("model", "")).startswith("claude-"))


def switch_bad(meta):
    """The sleeve's malformed forced-submit settings, as log text: a "forced_mode" not in agent.FORCED_MODES, a "final_line"
    that is not true or false, or either on a Claude sleeve (which has no opened submit). [] if none."""
    out, claude = [], str(meta.get("model", "")).startswith("claude-")
    if "cadence" in meta and cadence_of(meta) != meta["cadence"]:
        out.append(f"cadence {meta['cadence']!r} is not used; the sleeve looks every {cadence_of(meta)} minutes "
                   "(15 or 30; a Claude sleeve stays at 30)")
    for key, on in (("outside_hours", outside_hours_of), ("premarket", premarket_of), ("last_look_line", last_look_line_of),
                    ("weekend_step", weekend_step_of)):    # Week 8: text B, the Claude sleeves included
        if key in meta and bool(meta[key]) != on(meta):
            out.append(f"{key} {meta[key]!r} is not used: only true, on a text-B sleeve")
    if "last_day" in meta and last_day_of(meta) is None:
        out.append(f"last_day {meta['last_day']!r} is not used: a date as YYYY-MM-DD")
    elif last_day_of(meta) is not None and not trading_day(last_day_of(meta)):
        out.append(f"last_day {meta['last_day']!r} is not a trading day: the end-date text names it, but no look "
                   f"that day says it is the last")
    if "end_notice" in meta and end_notice_of(meta) != meta["end_notice"]:
        out.append(f"end_notice {meta['end_notice']!r} is not used: a whole number of sessions from 1 to 10; the sleeve is told "
                   f"its end on {END_NOTICE_SESSIONS}")
    if "system_block" in meta and system_block_of(meta) is None:
        out.append(f"system_block {meta['system_block']!r} is not used: a key of trader.SYSTEM_BLOCKS "
                   f"({sorted(trader.SYSTEM_BLOCKS) or 'none yet'}), on a text-B sleeve")
    for key, on in (("next_look", next_look_of), ("range_line", range_line_of)):
        if key in meta and bool(meta[key]) != on(meta):
            out.append(f"{key} {meta[key]!r} is not used: only true, on a text-B sleeve that is not a Claude sleeve")
    if inkling.is_inkling(meta.get("model")):   # an entry copied from a gpt-oss twin (the Researcher's read, 20 Nov)
        try:
            if inkling.effort_value(effort(meta)) < inkling.EFFORT:
                out.append(f"effort {meta.get('effort')!r} runs an Inkling sleeve at {inkling.effort_value(effort(meta))}, "
                           f"under its maximum {inkling.EFFORT}")
        except ValueError as e:
            out.append(f"effort: {e}")
        if not isinstance(meta.get("final_line"), bool):
            out.append(f"final_line is not set on an Inkling sleeve, so the default {agent.FINAL_LINE!r} applies")
    if "forced_mode" in meta and inkling.is_inkling(meta.get("model")):
        out.append(f"forced_mode {meta['forced_mode']!r} is ignored on an Inkling sleeve (its submit is opened by tool_choice)")
    if "base_model" in meta and base_model_of(meta) != meta["base_model"] and trained_base_of(meta) != meta["base_model"]:
        out.append(f"base_model {meta['base_model']!r} is ignored: only a base-weight gpt-oss sleeve takes one, naming {BASE} or a variant of it"
                   " (a checkpoint sleeve may name a variant as its trained base, for its context)")
    if "context" in meta and context_of(meta) != meta["context"]:
        out.append(f"context {meta['context']!r} is not used; the look's context is {context_of(meta)}")
    for key, good, want in (("forced_mode", lambda v: v in agent.FORCED_MODES, f"one of {list(agent.FORCED_MODES)}"),
                            ("final_line", lambda v: isinstance(v, bool), "true or false")):
        if key in meta and claude:
            out.append(f"{key} {meta[key]!r} is ignored on a Claude sleeve (its submit is never opened for it)")
        elif key in meta and not good(meta[key]):
            out.append(f"{key} {meta[key]!r} is not {want}, so the default "
                       f"{agent.FORCED_MODE if key == 'forced_mode' else agent.FINAL_LINE!r} applies")
    return out


def finish(now, name, *a, **k):
    try:                                # a failed record costs that record only: the chain goes on and the Claude orders are placed
        record_look(now, name, *a, **k)
    except Exception:                   # noqa: BLE001
        log(f"{name}: look record failed: " + traceback.format_exc()[-300:])


# ------------------------------------------------------------------ place_failed (Week 8, 29 Nov)
# Fri 27 Nov: two link drops made PaperWorld.act raise at its quote read, after the sleeve's cancels and before any order
# was tried. Six decisions (37 orders) were never placed, act's own notes were lost, and live.log said nothing.
# What can make act raise: paper.place and paper.cancel catch every broker error and write it as an error row, and act's
# other broker reads sit inside a try. So the link can make act raise only at its quote read (stage "quotes"), or on the
# Claude path at the connect or the world's setup before act; no order was tried then. Any other raise is a fault at the
# desk (a ledger write, a code error). act records which decided orders it refused with its own note, the rows paper.place
# returned for each decided order (act_rows, by index) and the one it was placing (act_at); gw.place and gw.cancel raise only
# before placeOrder and cancelOrder, so an error row was not sent, and a row whose wait ran out may have been.
# When act raises: the look record gets place_failed, live.log a line, and the next look that builds a state is told once,
# in its goal block right after its own notes (its orders, positions and fills are below the lines), in the Trading Model
# Researcher's words (27 and 29 Nov): the link's form for a link raise, the desk's form for any other.
PF_NONE = ("At your last look ({when}) the link to the broker failed before your orders were sent. None of these was placed, "
           "none is working and nothing filled from them: {orders}. Your notes from that look were written before the failure.")
PF_HEAD = "At your last look ({when}) the link to the broker failed part way."
PF_DESK_NONE = ("At your last look ({when}) a fault in the trading desk's software stopped your orders before any was sent. "
                "None of these was placed, none is working and nothing filled from them: {orders}. Your notes from that look "
                "were written before the fault.")
PF_DESK_HEAD = "At your last look ({when}) a fault in the trading desk's software stopped the placing of your orders part way."
PF_PART = "These orders were not sent: {orders}."
PF_OTHERS = "The others are in your orders and fills below."      # the link's form only (unreachable: see place_failed)
PF_MAY = "These may not have been sent: {orders}. Any that were sent are in your orders and fills below."   # the link's
# The desk's three forms, chosen by where act stopped, never by the counts (the Researcher's DESK_WORDS.md, 30 Nov): A, no
# order tried (PF_DESK_NONE); B, the placing (PF_DESK_HEAD); C, the notes write lost on both tries (PF_DESK_NOTES). B and C
# end with PF_DESK_TAIL, true of a sent, filled, refused, desk-refused and never-sent order alike.
PF_DESK_NOTES = ("At your last look ({when}) a fault in the trading desk's software came after it had handled every order you "
                 "decided, and the desk's own notes on that look were lost: if one of those orders was refused, the refusal "
                 "may not be shown below.")
PF_DESK_MAY = "These may not have been sent: {orders}."
PF_DESK_LOST = ("The desk's own notes on that look were lost: if an order you decided at that look was refused, the refusal "
                "may not be shown below.")   # form B when act's notes were lost too (the wrapper's write failed), after the
                                             # lists (the Researcher's words, 30 Nov: "those orders" would point at the lists)
PF_DESK_TAIL = ("Of the orders you decided at that look, one is working only if it is in your orders below, and one has filled "
                "only if its fill is listed below.")
# The cancel lines, both forms. Their tail holds also for a cancel of an order that had ended and been reported at an
# earlier look, which is shown nowhere below (the Researcher, 30 Nov: "that order is shown below as it stands now" was false).
PF_CANCEL_NOT = ("Your cancel of {ref}{order} did not reach the broker. If that order is still working, it is in your orders "
                 "below.")
PF_CANCEL_MAY = ("Your cancel of {ref}{order} was sent and not confirmed; it may not have reached the broker. If that order is "
                 "still working, it is in your orders below.")
PF_CANCEL_FLIGHT = ("Your cancel of {ref}{order} may not have been sent. If that order is still working, it is in your orders "
                    "below.")    # the desk's form: the cancel in flight when act raised at its cancels (no row; nothing tells
                                 # a raise before gw.cancel from one after it)
PF_CAP = 12                                 # orders listed, then "and {n} more"
PF_DONE = {"Cancelled", "ApiCancelled", "Inactive", "Filled", "PendingCancel"}   # a cancel that reached the broker
PF_ORDINARY = ("not an open order", "is not an order of this sleeve")             # a cancel refused as on any day (act's note)
PF_REFUSED = (None, "Cancelled", "Inactive", "ApiCancelled")    # act's own refusal test: its note says so; no line here
PF_UNACKED = ("", "?", "Unknown", "PendingSubmit", "ApiPending", "PreCancelled")   # no acknowledgement: may have been sent
PF_BEFORE = ("connect", "setup", "cancels", "checks", "quotes", "book")   # stages at which act had tried no order
PF_FILE = LIVE / "place_failed.json"        # {sleeve: [lines]}: shown once, at the sleeve's next look that builds a state


def _pf_link(err, stage):
    """Whether act's raise was the link to the broker: a GatewayError before any order was tried (the quote read, or the
    Claude path's connect or setup)."""
    return stage in ("quotes", "connect", "setup") and type(err).__name__ == "GatewayError"


def _pf_order_text(o):
    """An order as the sleeve wrote it: 'SELL 20 SNDK MKT', 'BUY 20 SNDK STP 72.50 GTC close_only'."""
    def num(v):
        try:
            return f"{float(v):.2f}"
        except (TypeError, ValueError):
            return str(v)
    try:
        typ = trader.tools.order_type(o.get("type", "")) or str(o.get("type") or "").upper()
    except Exception:                       # noqa: BLE001
        typ = str(o.get("type") or "").upper()
    parts = [str(o.get("action") or "").upper(), str(o.get("quantity", "")), str(o.get("symbol") or "").upper().strip(), typ]
    if typ in ("STP", "STP LMT") and o.get("stop") is not None:
        parts.append(num(o["stop"]))
    if typ in ("LMT", "STP LMT", "LOC") and o.get("limit") is not None:
        parts.append(num(o["limit"]))
    if typ == "TRAIL" and o.get("trail_percent") is not None:
        try:
            parts.append(f"{float(o['trail_percent']):g}%")
        except (TypeError, ValueError):
            parts.append(f"{o['trail_percent']}%")
    if o.get("tif"):
        parts.append(str(o["tif"]).upper())
    for flag in ("close_only", "outside_hours"):   # as bare words when the sleeve wrote them (the Researcher, 29 Nov)
        v = o.get(flag)
        if v is True or (isinstance(v, str) and v.strip().lower() == "true"):
            parts.append(flag)
    return " ".join(p for p in parts if p)


def _pf_list(items):
    more = len(items) - PF_CAP
    return "; ".join(items[:PF_CAP]) + (f"; and {more} more" if more > 0 else "")


def act_info(world):
    """What act recorded about its own steps (trader.PaperWorld.act), for place_failed; None without a world."""
    if world is None:
        return None
    return {"refused": set(getattr(world, "act_refused", ()) or ()), "rows": dict(getattr(world, "act_rows", {}) or {}),
            "at": getattr(world, "act_at", None), "order": list(getattr(world, "act_order", ()) or ()),
            "notes_added": bool(getattr(world, "_notes_added", False)),   # act's notes reached notes.json (either try)
            "notes": len(getattr(world, "act_notes", ()) or ())}


def _pf_row(r):
    """One placed row's sort: 'sent', 'not_sent' (an error row: raised before placeOrder), 'may_not' (no
    acknowledgement) or 'refused' (IBKR refused it; act's own note says so)."""
    if r.get("held"):
        return "sent"                       # held at the desk: it is in the sleeve's orders
    if r.get("error"):
        return "not_sent"
    res = r.get("result") or {}
    st = res.get("status", "?")
    if st in PF_REFUSED:
        return "refused"
    if st in PF_UNACKED or any(str(m).startswith("No acknowledgement") for m in res.get("messages") or []):
        return "may_not"
    return "sent"


def place_failed(name, call, mark, now, err, stage=None, act=None, rows=None):
    """Sort a submit whose act raised (see the block comment above) into the look record's place_failed, with the next
    look's lines. mark: paper.now_iso() just before act (cancels are read from orders.jsonl rows since it); act: act_info.
    Never raises: a failure here costs the lines, not the look."""
    try:
        link = _pf_link(err, stage)
        act = act or {}
        refused, act_rows, at, order = act.get("refused") or set(), act.get("rows") or {}, act.get("at"), act.get("order") or []
        pos = {i: n for n, i in enumerate(order)}
        place = (call or {}).get("place") or []
        before = stage in PF_BEFORE or stage is None    # act tried no order
        lost = bool(act.get("notes")) and not act.get("notes_added")   # act's notes reached neither write: its refusal
        not_sent, may_not, sent, by_desk, by_ibkr = [], [], 0, 0, 0     # notes are shown nowhere
        cut = False                 # act stopped before taking up every decided order: one at or after act_at has no row
        for i, o in enumerate(place):
            if i in refused and not (lost and before):  # refused at the desk with its own note (act_notes), a non-object
                by_desk += 1                            # item included; with the note lost and no order tried, it is
                continue                                # listed as not placed, which is true of it too
            try:
                text = _pf_order_text(o)
            except Exception:               # noqa: BLE001
                text = str(o)[:80]
            if before:
                not_sent.append(text)       # act tried no order
                continue
            rs = act_rows.get(i) or []
            if not rs:
                p, a = pos.get(i), pos.get(at)
                if a is not None and p == a:
                    may_not.append(text)    # the raise came inside its own place (the row's append): may have gone
                    cut = True
                elif a is not None and p is not None and p > a:
                    not_sent.append(text)   # after the raise: never tried
                    cut = True
                else:
                    by_desk += 1            # passed over by act's checks with its own note
                continue
            kind = _pf_row(rs[-1])
            if kind == "sent":
                sent += 1
            elif kind == "refused":
                by_ibkr += 1
            else:
                (not_sent if kind == "not_sent" else may_not).append(text)
        rows = rows if rows is not None else paper.read(paper.ORDERS)
        t0 = datetime.fromisoformat(mark)
        mine = [r for r in rows if r.get("sleeve") == name and r.get("time")]
        cancels = {}                        # ref -> its cancel rows since the mark, in order: act cancels once per listing
        for r in mine:
            if "cancel" in r and not r.get("by") and datetime.fromisoformat(r["time"]) >= t0:
                cancels.setdefault(str(r["cancel"]), []).append(r)
        parts, prior = {}, {}               # ref -> [action, quantity, symbol, type] as the broker last took it
        for r in mine:
            if "action" in r and r.get("ref"):
                parts[r["ref"]] = [r["action"], r.get("quantity"), r["symbol"], r.get("order_type")]
            elif r.get("release") in parts and r.get("quantity") is not None:
                ref = r["release"]          # paper.release writes a row before its call, then one with the answer
                if "result" not in r and not r.get("error"):
                    prior.setdefault(ref, parts[ref][1])
                    parts[ref][1] = r["quantity"]
                elif r.get("error") or (r.get("result") or {}).get("status") in PF_REFUSED:
                    parts[ref][1] = prior.pop(ref, parts[ref][1])   # refused or never sent: the size as before
                else:
                    prior.pop(ref, None)
                    parts[ref][1] = r["quantity"]
            elif r.get("modify") in parts and r.get("quantity") is not None and not r.get("error")                     and (r.get("result") or {}).get("modified") is True:
                parts[r["modify"]][1] = r["quantity"]
        c_not, c_may, c_flight, c_unknown, missing, c_seq = [], [], [], [], 0, []   # c_seq: the lines in the sleeve's order
        tries, used = {}, {}                # ref -> each listed try's outcome, in the listed order (act's order)
        for ref in (str(x) for x in ((call or {}).get("cancel") or [])):
            rs, k = cancels.get(ref) or [], used.get(ref, 0)
            if k < len(rs):                 # this try's own row (the review, 30 Nov: the first row judged every try)
                used[ref], r = k + 1, rs[k]
                if r.get("held"):
                    o = "done"
                elif r.get("error"):        # gw.cancel raises only before cancelOrder
                    o = "done" if any(x in str(r["error"]) for x in PF_ORDINARY) else "not"
                else:
                    o = "done" if (r.get("result") or {}).get("status") in PF_DONE else "may"   # sent, not confirmed
            else:                           # never tried, except the one in flight when act raised at its cancels
                missing += 1
                o = "flight" if stage == "cancels" and missing == 1 else "never"
            tries.setdefault(ref, []).append(o)
        for ref, os_ in tries.items():      # one line a ref (listed twice is one cancel), from its furthest try
            if "done" in os_:               # reached the broker, an ordinary refusal, or held: no line
                continue
            if "may" in os_:
                c_may.append(ref)
                c_seq.append((PF_CANCEL_MAY, ref))
            elif "flight" in os_:          # no row: it may or may not have gone
                c_flight.append(ref)
                c_seq.append((PF_CANCEL_FLIGHT, ref))
            elif "not" in os_ or ref in parts:   # an error before cancelOrder, or never tried on an order of this
                c_not.append(ref)           # sleeve's: it stands as it was
                c_seq.append((PF_CANCEL_NOT, ref))
            else:
                c_unknown.append(ref)       # never tried, not an order of this sleeve's in the ledger: no line
        g = lambda q: f"{q:g}" if isinstance(q, (int, float)) and not isinstance(q, bool) else str(q)
        desc = {ref: f"{a} {g(q)} {s} {t}" for ref, (a, q, s, t) in parts.items()}
        when = f"{now:%a %d %b %H:%M} ET"
        lists = lambda: ((" " + PF_PART.format(orders=_pf_list(not_sent)) if not_sent else "")
                         + (" " + PF_DESK_MAY.format(orders=_pf_list(may_not)) if may_not else ""))
        lines, form = [], None
        if link:                            # a link raise comes before any order is tried (_pf_link), so only PF_NONE
            if not_sent or may_not:         # prints; the part-way branch stays for safety
                if not sent and not may_not:
                    form, s = "link", PF_NONE.format(when=when, orders=_pf_list(not_sent))
                else:
                    form, s = "link part", PF_HEAD.format(when=when)
                    if not_sent:
                        s += " " + PF_PART.format(orders=_pf_list(not_sent))
                    if sent:
                        s += " " + PF_OTHERS
                    if may_not:
                        s += " " + PF_MAY.format(orders=_pf_list(may_not))
                lines.append(s)
        elif before:                        # A: no order tried; a submit of cancels only has no order line
            if not_sent:
                form = "A"
                lines.append(PF_DESK_NONE.format(when=when, orders=_pf_list(not_sent)))
        elif stage == "placing" and cut:   # B: act stopped before taking up every decided order (by where act stopped,
            form = "B"                      # never by the counts: DESK_WORDS.md; the review of 30 Nov)
            lines.append(PF_DESK_HEAD.format(when=when) + lists() + (" " + PF_DESK_LOST if lost else "")
                         + " " + PF_DESK_TAIL)
        elif stage in ("placing", "notes"):   # every decided order taken up (a row, or the desk's refusal): "part way" is
            if lost and place:              # not true. C when act's notes were lost on both tries with an order decided;
                form = "C"                  # else none: the kept notes tell each error (the Researcher, 30 Nov)
                lines.append(PF_DESK_NOTES.format(when=when) + lists() + " " + PF_DESK_TAIL)
        # any other stage ("after placing", the close_only recheck): every order handled and the notes kept: no order line
        lines += [tpl.format(ref=ref, order=f" ({desc[ref]})" if ref in desc else "") for tpl, ref in c_seq]
        return {"error": f"{type(err).__name__}: {str(err)[:200]}", "stage": stage, "link": link, "form": form,
                "decided": len(place), "sent": sent, "not_sent": not_sent, "may_not": may_not,   # for the Researcher's
                "refused_by_desk": by_desk, "refused_by_ibkr": by_ibkr, "notes_lost": lost,      # read first
                "cancels_not_reached": c_not, "cancels_unconfirmed": c_may, "cancels_in_flight": c_flight,
                "cancels_not_this_sleeves": c_unknown, "lines": lines}
    except Exception as e:                  # noqa: BLE001
        return {"error": f"{type(err).__name__}: {str(err)[:200]}", "stage": stage,
                "sort_failed": f"{type(e).__name__}: {str(e)[:200]}", "lines": []}


def pf_add(name, lines):
    """Keep place_failed lines for the sleeve's next look that builds a state."""
    if not lines:
        return
    d = paper._read_json(PF_FILE, {})
    d.setdefault(name, []).extend(lines)
    paper._write_json(PF_FILE, d, indent=1)


def pf_clear(name, lines):
    """Drop the lines a recorded look showed (each once), so they are shown once. Never raises."""
    try:
        d = paper._read_json(PF_FILE, {})
        left = list(d.get(name) or [])
        for x in lines or []:
            if x in left:
                left.remove(x)
        d[name] = left
        paper._write_json(PF_FILE, d, indent=1)
    except Exception:                       # noqa: BLE001 - a failure costs a second showing, never the record
        log(f"{name}: place_failed lines not cleared: " + traceback.format_exc()[-300:])


def pf_take(name, commit=True):
    """The sleeve's place_failed lines (commit: taken; the look build reads them with commit False, and record_look
    clears those it showed). Never raises: a failure costs the lines."""
    try:
        d = paper._read_json(PF_FILE, {})
        out = list(d.get(name) or [])
        if commit and out:
            d[name] = []
            paper._write_json(PF_FILE, d, indent=1)
        return out
    except Exception:                       # noqa: BLE001
        log(f"{name}: place_failed lines could not be read: " + traceback.format_exc()[-300:])
        return []


def place_failed_note(name, pf, dry_run=False):
    """live.log's line for a place_failed record, and its lines kept for the next look. Never raises."""
    try:
        if "sort_failed" in pf:
            log(f"{name}: placing failed ({pf['error']}) at {pf.get('stage')}; the orders could not be sorted ({pf['sort_failed']})")
        else:
            log(f"{name}: placing failed ({pf['error'][:120]}) at {pf.get('stage')}, {'the link' if pf['link'] else 'the desk'}: "
                f"{len(pf['not_sent'])} of {pf['decided']} orders not sent, {len(pf['may_not'])} may not have been sent, "
                f"{pf['sent']} sent; {len(pf['cancels_not_reached'])} cancels did not reach the broker, "
                f"{len(pf['cancels_unconfirmed'])} not confirmed, {len(pf.get('cancels_in_flight') or [])} in flight; "
                f"form {pf.get('form') or 'none'}{', act notes lost' if pf.get('notes_lost') else ''}")
    except Exception:                       # noqa: BLE001
        pass
    if not dry_run and pf.get("lines"):
        try:
            pf_add(name, pf["lines"])
        except Exception as e:              # noqa: BLE001 - the lines stay in the look record
            pf["lines_not_written"] = f"{type(e).__name__}: {str(e)[:200]}"
            try:
                log(f"{name}: place_failed lines not kept for the next look ({pf['lines_not_written']})")
            except Exception:               # noqa: BLE001
                pass


def words_of(words):
    """(system text hash, tool words hash) for the look record (the Researcher, 20 Nov: nothing in a record showed that twins
    read the same words): sha256 of the system text, inkling.words_sha of the tools offered; None for what is not given."""
    import hashlib
    system, offered = words if words else (None, None)
    return (hashlib.sha256(system.encode()).hexdigest()[:16] if isinstance(system, str) else None,
            inkling.words_sha(offered) if offered else None)


def record_look(now, name, meta, text, st, call, trace, notes, table_rows, dry_run, cost=None, secs=None, words=None,
                place_failed=None, look_context=None, served_base=None):
    if not dry_run:                     # first: later looks read these two, and the rest is only the record
        save_memo(name, now, call, meta["model"])
        if not call:                    # no decision, so the next look's "Since your last decision" must repeat what this one was told
            paper.add_notes(name, st["events"])
        if call and st.get("place_failed_lines"):   # Week 8: the lines this look showed are shown once, by a look that
            pf_clear(name, st["place_failed_lines"])   # decided: a look with no decision keeps them for the next one, as
                                                       # it keeps the memo and the events (the review and the Researcher, 30 Nov)
    out_dir = LIVE / now.date().isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    summ = research_summary(trace, call, table_rows)
    rec = {"time": now.isoformat(timespec="seconds"), "sleeve": name, "model": meta["model"], "effort": effort(meta),
           "seconds": secs, "state_text": text,
           "state": {k: v for k, v in st.items() if k != "events"}, "events": st["events"], "trace": trace, "call": call,
           "placed_notes": notes, "research": summ, "cost": cost, "dry_run": dry_run,
           "ml_tool": ml_tools.version_of(meta), "kelly_prompt": bool(meta.get("kelly_prompt")),
           "shock_cap": trader.shock_cap_of(meta), "max_gross": trader.max_gross_of(meta), "max_calls": trader.max_calls_of(meta),
           "forced_mode": forced_mode_of(meta), "final_line": final_line_of(meta), "own_limit": trader.own_limit_of(meta),
           "regime_line": bool(meta.get("regime_line")), "regime_text": regime.shown(text) if meta.get("regime_line") else None,
           "text": trader.text_of(meta), "base_model": base_model_of(meta),
           "context": look_context if look_context is not None else context_of(meta), "served_base": served_base,
           "trained_base": trained_base_of(meta),   # 30 Nov: with "context" and "served_base", a fallback is countable
           "cadence": cadence_of(meta), "next_look": next_look_of(meta), "range_line": range_line_of(meta),
           "exit_facts": EXIT_FACTS and "result" in st,   # 16 Dec: whether the state was built with them
           "look_fixes": LOOK_FIXES and forced_mode_of(meta) is not None,   # January: a gpt-oss look with agent.LOOK_FIXES' three
           "outside_hours": outside_hours_of(meta), "premarket": premarket_of(meta), "last_look_line": last_look_line_of(meta),
           "weekend_step": weekend_step_of(meta), "system_block": meta.get("system_block"),
           "system_sha": words_of(words)[0], "tools_sha": words_of(words)[1], "place_failed": place_failed}
    (out_dir / f"{name}-{now:%H%M}.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
    if not dry_run:
        paper.append(LIVE / "research.jsonl", {"time": rec["time"], "sleeve": name, "max_calls": rec["max_calls"],
                                               "forced_mode": rec["forced_mode"], "final_line": rec["final_line"],
                                               "own_limit": rec["own_limit"], **summ,
                                               "orders": len(call["place"]) if call else None,
                                               "notes_chars": len(str((call or {}).get("notes") or ""))})
    log(f"{name}: {'DRY RUN ' if dry_run else ''}"
        + (f"{len(call['place'])} orders, {len(call['cancel'])} cancels" if call else "no valid decision")
        + f"; research {summ['research_calls']} {summ['tools'] or ''}; traded {summ['traded']}"
        + (f"; {secs:.0f}s" if secs is not None else "")
        + (f"; notes {notes}" if notes else ""))


def pid_alive(pid):
    """True if process `pid` is running, without touching it: OpenProcess with PROCESS_QUERY_LIMITED_INFORMATION, then
    GetExitCodeProcess == STILL_ACTIVE (259); access denied counts as alive (the TWS Gateway Owner's review, 16 Nov 2026).
    Tests replace it."""
    import ctypes
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except PermissionError:
            return True
        except OSError:
            return False
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    h = k32.OpenProcess(0x1000, False, int(pid))
    if not h:
        return ctypes.get_last_error() == 5     # ERROR_ACCESS_DENIED: it exists
    try:
        code = ctypes.c_ulong()
        if not k32.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code)):
            return True                         # it exists; its state could not be read
        return code.value == 259
    finally:
        k32.CloseHandle(ctypes.c_void_p(h))


def own_marker():
    """This process's marker: LOOKING.<pid> beside LOOKING (each process its own file, so one process's look never
    replaces or removes another's: the TWS Gateway Owner's review, 16 Nov 2026)."""
    return LOOKING.with_name(f"{LOOKING.name}.{os.getpid()}")


def marker_files():
    """Every marker file beside LOOKING: the plain LOOKING (written by loops up to 23a7075) and each LOOKING.<pid>."""
    try:
        return sorted(p for p in LOOKING.parent.iterdir() if p.name == LOOKING.name
                      or (p.name.startswith(LOOKING.name + ".") and p.name[len(LOOKING.name) + 1:].isdigit()))
    except OSError:                         # no folder yet
        return []


def marker_pid(path=None):
    """(pid, text) of a marker file ("<ISO time> <pid>"; this process's own if none given); pid None if there is no
    marker or it names no pid."""
    try:
        text = (path or own_marker()).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:                         # none there (or unreadable: then treated as none)
        return None, None
    try:
        return int(text.split()[-1]), text
    except (ValueError, IndexError):
        return None, text


def begin_marker():
    """Write this process's marker (LOOKING.<pid>) for its look. Another process's marker is never read, replaced or
    removed. Never raises."""
    try:
        path = own_marker()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{datetime.now(ET).isoformat()} {os.getpid()}\n", encoding="utf-8")
    except Exception:                       # noqa: BLE001
        log("LOOKING marker not written: " + traceback.format_exc()[-200:])


def end_marker():
    """Remove this process's marker (LOOKING.<pid>), if there; never another process's. Never raises."""
    try:
        own_marker().unlink(missing_ok=True)
    except Exception:                       # noqa: BLE001
        log("LOOKING marker not removed: " + traceback.format_exc()[-200:])


def look(dry_run=False, only=None, marked=False):
    """One look for every sleeve (dry runs too), with this process's marker (LOOKING.<pid>) present from its start through
    its post-look fill sync. marked: loop() has already written it, before marking the look done. The marker is removed
    in a finally (only this process's own file); writing or removing it never fails a look."""
    if not marked:
        begin_marker()
    try:
        _look(dry_run, only)
    finally:
        end_marker()


_SLOT = {}   # Week 8 (review): the scheduled look's time, set by loop() just before the job and read once by _look


def _look(dry_run=False, only=None):
    slot = _SLOT.pop("slot", None)        # None for a look run by hand: its start time stands in
    now = datetime.now(ET)
    today = now.date()
    sleeves = {k: v for k, v in paper.sleeves().items() if not only or k in only}
    held = sorted(k for k, v in sleeves.items() if v.get("model") == HOLD_MODEL)
    if held:                                # Clayton, 24 Oct: a sleeve without an approved model stays in cash, no look
        log(f"no look for {', '.join(held)}: model '{HOLD_MODEL}' (no approved model yet); in cash")
        sleeves = {k: v for k, v in sleeves.items() if k not in held}
    ended = sorted(k for k, v in sleeves.items() if last_day_of(v) is not None and today > last_day_of(v))
    if ended:                               # December's end: the sleeve ends with its last_day (its book stays as it left it)
        log(f"no look for {', '.join(ended)}: past its last_day")
        sleeves = {k: v for k, v in sleeves.items() if k not in ended}
    ml2_guard()
    for k, v in sleeves.items():            # a malformed sleeve term is ignored by trader.shock_cap_of: say so at every look
        if "shock_cap" in v and trader.shock_cap_of(v) is None:
            log(f"{k}: shock_cap {v['shock_cap']!r} is not a number between 0 and 1, so no single-shock limit applies")
        if trader.max_gross_bad(v):         # the same for the gross term: a malformed one keeps the 2x limit
            log(f"{k}: max_gross {v['max_gross']!r} is neither null nor a number above 0, so the 2x limit applies")
        if trader.max_calls_bad(v):         # and for the research-call limit: a malformed one keeps tools.MAX_CALLS
            log(f"{k}: max_calls {v['max_calls']!r} is not a whole number from 1 to {tools.MAX_CALLS_TOP}, "
                f"so the limit is {tools.MAX_CALLS} research calls")
        for msg in switch_bad(v):           # and for the forced-submit settings: a malformed one keeps the module's default
            log(f"{k}: {msg}")
        if trader.own_limit_bad(v):         # and for the own exposure limit (18 Nov): an ignored one is said at every look
            log(f"{k}: {trader.own_limit_bad(v)}")
    no_tool = ml_tools.unknown(sleeves)
    if no_tool:                             # never another version's tool in its place
        log(f"NO LOOK for {', '.join(no_tool)}: ml_tool not in ml_tools.VERSIONS {sorted(ml_tools.VERSIONS)}")
        sleeves = {k: v for k, v in sleeves.items() if k not in no_tool}
    data = trader.Data(last=(today - timedelta(days=1)).strftime("%Y%m%d"))
    data.next_date = today.isoformat()
    d = len(data.dates)
    close = close_time(today)
    session = dtime(9, 30) <= now.time() < close
    day = f"Date: {today.isoformat()} ({today.strftime('%A')}), {now:%H:%M} ET."
    header = (f"{day} The market is open until {close:%H:%M} ET; {trader.DELAYED} Orders you submit now work immediately."
              if session else f"{day} Before the open. {trader.PREOPEN}")   # the constants sleeve_header replaces
    claude_jobs, gptoss_jobs, claude_out = [], [], {}
    try:
        rate_line = rates.line(now)                 # the same facts for every sleeve at this look
    except Exception:                               # noqa: BLE001 - a look never fails on it
        rate_line = ""
        log("rate line failed: " + traceback.format_exc()[-300:])

    def run_claude(lane):                   # week 4's four Claude sleeves run side by side, each lane's tool server on its
        start = time.time()                 # own client, so each decides on a fresh state. WINDOW caps each CLI; placing
        for name, meta, text, st, system, rows, sp in claude_jobs[lane::len(MCP_CLIENTS)]:   # also waits for the gpt-oss chain
            t0 = time.time()
            try:
                call, trace = agent.claude_look(meta["model"], system, text, sp, LIVE / today.isoformat() / f"{name}-{now:%H%M}",
                                                effort(meta), timeout=max(60, min(agent.CLAUDE_TIMEOUT,
                                                                                  start + WINDOW.total_seconds() - t0)),
                                                client=MCP_CLIENTS[lane], ml_tool=meta.get("ml_tool"),
                                                max_gross=trader.max_gross_of(meta), sleeve_value=st["value"],
                                                text=trader.text_of(meta), check_ctx=check_ctxs.get(name) if claude_checks else None,
                                                max_calls=trader.max_calls_of(meta), outside_hours=outside_hours_of(meta),
                                                book=st.get("book"))
            except Exception:
                call, trace = None, [{"error": traceback.format_exc()[-1500:]}]
            claude_out[name] = call, trace, time.time() - t0
            try:                            # ML5: the tool server's lost-line notes (agent.BOOK_LOG), into live.log
                bl = LIVE / today.isoformat() / f"{name}-{now:%H%M}" / agent.BOOK_LOG
                for line in (bl.read_text(encoding="utf-8").splitlines() if bl.exists() else []):
                    log(f"{name}: forecast tool: {line}")
            except Exception:               # noqa: BLE001
                pass

    workers = [threading.Thread(target=run_claude, args=(lane,), daemon=True) for lane in range(len(MCP_CLIENTS))]
    if session and now.time() < dtime(9, 31):   # the opening auction's fills are reported 09:30:05-09:30:20. On 6 Nov
        wait = (datetime.combine(today, dtime(9, 30, 45), tzinfo=ET) - datetime.now(ET)).total_seconds()   # base-ml's state
        if wait > 0:                            # was built at 09:30:11, its AMD stop filled at 09:30:19, and it bought 20 to
            time.sleep(wait)                    # cover a short already closed. A fact's timing, not a delay of a decision.
    check_ctxs, claude_checks = {}, False      # text B's check_orders context by sleeve; the Claude path's switch
    with gateway() as gw, contextlib.ExitStack() as whatif_hold:   # the what-if connection closes before client 10's
        co_rows = gw.orders() if co.V2 and not dry_run else None   # v2.1: the broker's orders before the look's sync
        paper.sync_fills(gw)
        reconcile(gw)
        if not dry_run:                     # close_only orders the position no longer covers (Clayton, 17 Nov): cancelled
            co_all(gw, sleeves, rows=co_rows)   # now, newest first, so this look's state shows it and the note says why
            held_bars(gw, data, budget=6, timeout=5, before=True)      # names bought since the last look's end
            relink(gw, "look", force=True)              # a cancel's open-orders lookup that timed out drops the session (relink)
        specs = tools.available(gw)
        at_slot = datetime.combine(today, slot, tzinfo=ET) if slot is not None else now   # the scheduled look (review)
        # Thu 3 Dec (checks.QUOTE_WORDS): the look's quote reads on client 10 are kept with their read time for the
        # checks' prices; detached when the look ends (registered first, so it runs after the what-if connections close)
        qcache = checks.QuoteCache() if checks.QUOTE_WORDS else None
        if qcache is not None:
            qcache.attach(gw)
            whatif_hold.callback(checks.QuoteCache.detach, gw)
        pm_rows = None                      # Week 8: pre-market prices, before the open, for sleeves with "premarket"
        if not session and any(premarket_of(m) for m in sleeves.values()):
            try:                            # a failure costs the pre-market lines, never the look
                names, t0 = set(premarket.INDEX), time.time()
                for name, m in sleeves.items():
                    if premarket_of(m):
                        names |= set(paper.book(name)["positions"])
                pm_rows = premarket.fetch(gw, names, today)
                log(f"pre-market quotes: {len(pm_rows)} rows, "
                    f"{sum(1 for r in pm_rows.values() if premarket.trade_today(r, today))} with a pre-market trade "
                    f"(from 20:00 ET the day before), "
                    f"futures {premarket.front_month(today)}, {time.time() - t0:.0f}s")
            except Exception:               # noqa: BLE001
                pm_rows = None
                log("pre-market quotes failed: " + traceback.format_exc()[-300:])
        live, qqq_quote = None, None
        if session:
            held = set()
            for name in (paper.sleeves() if only else sleeves):   # every sleeve's names, at a quarter look too: the account
                held |= set(paper.book(name)["positions"])        # line totals every sleeve (review, 20 Nov)
            rows, _ = data.table_rows(d, extra=sorted(held))
            syms = sorted(set(rows) | held)                 # held names outside the table too, else they show at cost;
            live = {}                                       # at most 90 snapshots at a time (IBKR's 100 market-data lines)
            for i in range(0, len(syms), 90):
                for q in gw.quotes(syms[i:i + 90]):
                    m = None if q.get("error") else paper.mark(q)
                    if m is not None:
                        live[q["symbol"]] = m
                    if q.get("symbol") == "QQQ" and not q.get("error"):
                        qqq_quote = q               # for the time of its last print (the regime line)
        regime_text = ""                    # market facts for sleeves with "regime_line" (candidate 2): the same line for
        if any(m.get("regime_line") for m in sleeves.values()):     # each of them at this look
            try:                            # a failure costs the line, never the look
                regime_text = regime.facts(gw, now, session, data.features(d)[0]["QQQ"]["close"], data.iso(d - 1),
                                           qqq_quote, log)
                if not rate_line:           # candidate 2's rows always have the Rates line before it
                    log("regime line: shown with no Rates line before it")
            except Exception:               # noqa: BLE001
                log("regime line left out: " + traceback.format_exc()[-300:])
        # Text B (Clayton, 14 Nov; calculator_tools_spec_v2.md): check_orders on one what-if connection (client 17) shared
        # by the gpt-oss threads, and the whole-account line from one account() read before the looks, so every sleeve
        # sees the same figures. Text A (the control) gets neither. A failure costs the feature and logs; the looks go on.
        link, acct_info, n_all = None, None, len(paper.sleeves())
        if any(trader.text_of(m) == "B" for m in sleeves.values()):
            link, claude_checks = open_whatif()
            if link is not None:
                whatif_hold.callback(link.gw.close)
                if qcache is not None:      # the checks' own reads: client 20, one connection a look (the Owner, 1 Dec)
                    qgw = open_checkquote()
                    if qgw is not None:
                        qcache.reader = qgw
                        whatif_hold.callback(qgw.close)
            acct_link = link if link is not None else checks.Link(gw)   # account() and positions() on one connection
            acct_info = {"account": read_account(acct_link, gw), "sleeves": n_all}
            if acct_info["account"] is not None:    # no line figures, no clause; a failure leaves the clause out
                acct_info["unheld"] = unheld_gross(acct_link, data, d, live, gw)   # books the fills since the look's sync
                if acct_info["unheld"] is None:     # Jan 2027 build: positions() was not read, and that sync comes after
                    try:                            # it; the total is shown all the same, so the fills are booked here
                        relink(gw, "look", force=True)      # (a failed read on client 10 itself drops its session)
                        paper.sync_fills(gw)
                    except Exception:               # noqa: BLE001 - the total then counts the fills booked so far
                        log("account line: the fills since the look's sync not booked for the total: " + traceback.format_exc()[-200:])
            acct_info["total"] = sleeves_total(data, d, live)   # after that sync (24 Nov), so the total counts them too

        # The 15-order line (8 Dec; the Trading Model Researcher's words of 7 Dec): one read of every client's open orders
        # on client 10, here, before any sleeve's state, so every sleeve of this look sees the same figures and the read's
        # own time. A failed read gives the line's "could not be read" ending and is logged; the look goes on.
        if limit15.fix_loaded():            # the Researcher's condition: only on a tws that drops a stray-ended read
            limit_text, limit_rec = limit15.read(gw, log, now=lambda: datetime.now(ET))
            relink(gw, "look", force=True)              # a read that timed out drops the session: the sleeves' states need it (relink)
        else:
            limit_text, limit_rec = None, {"held": "this process's tws has no drop-on-timeout fix (tws.gateway.UNTAGGED)"}
            log("15-order line held: this process's tws does not drop the session after an unanswered read")

        def build(name, meta, orders=None):
            world = trader.PaperWorld(gw if orders is None else OrdersAt(gw, orders), name, data)   # catch_up's orders
            world.dry_run, world.log = dry_run, log
            world.OWN_LIMIT = trader.own_limit_of(meta)     # the look-start settings, as the system text, check and record
            world.RANGE_LINE = range_line_of(meta)          # Week 7: the range line, sleeves.json "range_line"
            world.OUTSIDE_HOURS = outside_hours_of(meta)    # Week 8: the order field (act refuses it without the switch)
            world.LIMIT15 = limit_text                      # 8 Dec: the 15-order line, text B (trader.account_text)
            world.EXIT_FACTS = EXIT_FACTS                   # 16 Dec: gains in $ and % of cost, a TRAIL's stop, the result line
            hdr = sleeve_header(header, meta, at_slot, today, session)
            if pm_rows is not None and premarket_of(meta):
                missing = [s for s in paper.book(name)["positions"] if s not in pm_rows]
                if missing:                 # a name booked after the look's fetch (a fill at the catch-up)
                    pm_rows.update(premarket.fetch(gw, missing, today, futures=False))
                world.PREMARKET = {"rows": pm_rows, "today": today}
                iline, irec = premarket.index_line(pm_rows, today)
            if trader.text_of(meta) == "B":
                world.ACCOUNT = acct_info
            text, st, feats = trader.state_text(world, data, d, header=hdr, live=live, book=bool(meta.get("risk_line")),
                                                cash_clause=trader.text_of(meta) == "B")   # Clayton, 14 Nov: text B only
            if trader.text_of(meta) == "B":
                st["limit15"] = limit_rec                   # the read behind the 15-order line, for the record
            if trader.text_of(meta) == "B" and (link is not None or claude_checks):
                try:                        # a failure costs this sleeve's check tool, never the look
                    check_ctxs[name] = checks.context(st, feats, live, n_all, len(sleeves), sleeve=name,
                                                      own_limit=trader.look_limit(trader.own_limit_of(meta)),
                                                      marks=trader.own_limit_of(meta) is not None)
                    if qcache is not None and str(meta.get("model", "")).startswith("claude-"):
                        check_ctxs[name]["quote_rows"] = qcache.snapshot()   # its MCP process reads check.json, not the cache
                except Exception:           # noqa: BLE001
                    log(f"{name}: check_orders off for this look: " + traceback.format_exc()[-200:])
            ml = bool(meta.get("ml"))           # the ML arm: the same model plus the forecast tool (forecast.py)
            sp = specs + ([ml_tools.module(meta.get("ml_tool")).SPEC] if ml else [])
            if book_module(meta) is not None:   # ML5 (30 Nov): the forecast tool's book line, drawn from this state; the
                st["book"] = book_for(name, meta, st, today, close, at_slot)   # record's "state" keeps it
            # no today: the models aren't told of the Monday close; NAV counts cash and holdings (Clayton, 26 Oct)
            goal = trader.goal_line(meta["start_cash"], st["value"], sessions_left(today))
            if EXIT_FACTS:                  # 16 Dec: the result so far, in the goal line; a failure costs the sentence only
                try:
                    res = trader.result_line(meta["start_cash"], st, log=lambda m: log(f"{name}: {m}"))
                    goal += f" {res}" if res else ""
                except Exception as e:      # noqa: BLE001
                    log(f"{name}: result line left out: {type(e).__name__}: {e}"[:300])
            if pm_rows is not None and premarket_of(meta):
                st["premarket_index"] = irec
                if iline:                   # right after the date line (live_user puts the goal block there)
                    goal = iline + "\n" + goal
            goal += f"\n{rate_line}" if rate_line else ""
            if meta.get("regime_line") and regime_text:     # directly after the Rates line
                goal += f"\n{regime_text}"
            wk = (weekend_text(today) if session and weekend_step_of(meta) and has_next_look(meta, today)   # off on last_day
                  and is_last_look(at_slot, cadence_of(meta), today)
                  else None)
            st["place_failed_lines"] = pf_take(name, commit=False)   # Week 8: after its own notes; record_look clears them
            final = session and not has_next_look(meta, today) and is_last_look(at_slot, cadence_of(meta), today)
            text = trader.live_user(text, goal, load_memo(name), steps=trader.live_steps(ml, probs=trader.text_of(meta) == "A",
                                                                                          weekend=wk, final=final),
                                    after_notes=st["place_failed_lines"])
            rows, _ = data.table_rows(d, extra=world.symbols_in_play())
            system = trader.live_system(meta["start_cash"], today, ml=ml, ml_tool=meta.get("ml_tool"),
                                        kelly=bool(meta.get("kelly_prompt")), max_gross=trader.max_gross_of(meta),
                                        own_limit=trader.own_limit_of(meta), cadence=cadence_of(meta),
                                        close=close_time(today) if trader.text_of(meta) == "B" else None,
                                        next_look=next_look_of(meta), outside_hours=outside_hours_of(meta),
                                        block=system_block_of(meta),
                                        end=(trader.end_text(last_day_of(meta), close_time(last_day_of(meta)),
                                                             told_before(last_day_of(meta), end_notice_of(meta)), cadence_of(meta))
                                             if end_told(meta, today) else None))
            if end_told(meta, today):           # for the reads (the record's state; rendered nowhere a model reads)
                st["end_told"] = True
            world.gw = gw                   # orders() snapshot for the state only; act() and the rest on client 10 itself
            return world, text, st, system, rows, sp

        def catch_up(name):
            """catch_up_sleeve for this look: its client 10, its marks (live) and its dry_run."""
            return catch_up_sleeve(gw, name, live, dry_run)

        for name, meta in sleeves.items():
            if meta["model"].startswith("claude-"):
                try:                        # an error costs this sleeve's look only
                    relink(gw, name, force=True)
                    snap = catch_up(name)   # 24 Nov: the Claude sleeves' states are built here, before the threads
                    world, text, st, system, rows, sp = build(name, meta, snap)
                except Exception:
                    log(f"{name}: no look: " + traceback.format_exc()[-300:])
                    continue
                claude_jobs.append((name, meta, text, st, system, rows, sp))
            else:
                gptoss_jobs.append((name, meta))
        for w in workers:                   # the Claude looks run meanwhile; their orders are placed below, on client 10
            w.start()
        # The gpt-oss sleeves run side by side, one thread each (GPTOSS_LANES). They share client 10's connection (the tws
        # Gateway serializes each call itself) and the ledgers, which are read and rewritten whole (looks.json, notes.json,
        # memo.json) or appended (fills.jsonl, orders.jsonl). `ledger` is held to build a state, to place and to record.
        # `research` is held for each research call: it guards the tool modules' caches (tools, forecast, livenews,
        # events) and writes no ledger, so a slow call delays only other research, never a placement (tools.run gives up
        # on an SEC read after two tries, up to about a minute). The sampling overlaps. Order: never take `ledger` while
        # holding `research`.
        ledger, research = threading.RLock(), threading.Lock()
        service = None
        if gptoss_jobs:
            try:                            # one Tinker session per look, shared, as before: each ServiceClient keeps a
                trader.tokenizer()          # session (heartbeat, pools) that is never closed. The tokenizer is loaded
            except Exception:               # once, before the threads share it; a failure costs only the gpt-oss looks
                log("tokenizer load failed: " + traceback.format_exc()[-300:])
            service = tinker.ServiceClient(project_id=PROJECT_ID, user_metadata={"purpose": "live"})

        def run_gptoss(k, name, meta):
            try:                            # an error here costs this sleeve's look only: the rest go on, and the Claude
                with ledger:                # orders below are still placed. Each gpt-oss sleeve sees its book as of its
                    relink(gw, name, force=True)        # an earlier sleeve's failed read may have dropped the shared session
                    snap = catch_up(name)   # own state (at 09:30 the opening fills arrived after the state was built and
                    world, text, st, system, rows, sp = build(name, meta, snap)   # 7 orders were sent again); 24 Nov:
                                            # the first sleeve too (k 0), not only those after it
            except Exception:
                log(f"{name}: no look: " + traceback.format_exc()[-300:])
                return
            model, t0 = meta["model"], time.time()
            call, trace, prefill, sampled, notes = None, [], 0, 0, []
            act_mark, acted, pf = None, False, None   # place_failed (Week 8): set when act starts, and when it returns
            look_ctx, served = None, None   # 30 Nov: a checkpoint's declared trained base, checked (look_context)
            submit_tool = submit_tool_of(meta)
            offered = None                  # the tools this look offers, for the record's words hash (20 Nov)
            try:                            # an error ends this sleeve's look only; the rest and the Claude orders go on
                sampler = lambda svc, m=model: (svc.create_sampling_client(base_model=base_model_of(meta)) if m in ("base", BASE)
                                                else svc.create_sampling_client(model_path=m))
                renew = lambda: sampler(tinker.ServiceClient(project_id=PROJECT_ID, user_metadata={"purpose": "live"}))
                ctx = check_ctxs.get(name) if link is not None else None
                checker = ((lambda args, c=ctx: checks.check(link, args, c, log=lambda m: log(f"{name}: {m}"), quotes=qcache))
                           if ctx else None)
                if checker is not None:     # 18 Nov: agent._estimate allows for the check's exposure-limit line
                    checker.own_limit = ctx.get("own_limit")
                offered = sp + ([checks.spec_for(submit_tool)] if checker else []) + [submit_tool]
                if inkling.is_inkling(model):   # Inkling-Small through Tinker's OpenAI-compatible endpoint (20 Nov)
                    call, trace, prefill, sampled = inkling.look(
                        gw, system, text, sp, effort=effort(meta), ml_tool=meta.get("ml_tool"), lock=research,
                        submit_tool=submit_tool,
                        sleeve_value=st["value"], look_key=(name, now.isoformat()), checker=checker,
                        final_line=final_line_of(meta), max_calls=trader.max_calls_of(meta), model=model,
                        context=inkling.context_of(meta), book=st.get("book"))
                else:
                    smp = sampler(service)
                    look_ctx, served = look_context(name, meta, smp)
                    call, trace, prefill, sampled = agent.gptoss_look(smp, gw, system, text, today.isoformat(), sp,
                                                                      effort(meta), renew=renew, ml_tool=meta.get("ml_tool"),
                                                                      lock=research, sleeve_value=st["value"], look=(name, now.isoformat()),
                                                                      submit_tool=submit_tool, checker=checker,
                                                                      max_calls=trader.max_calls_of(meta),
                                                                      forced_mode=forced_mode_of(meta), final_line=final_line_of(meta),
                                                                      submit_room=agent.room_for(st), fixes=LOOK_FIXES,
                                                                      context=look_ctx, book=st.get("book"))
                if call and not dry_run:
                    with ledger:
                        relink(gw, name, force=True)    # the session may have dropped while this sleeve sampled
                        act_mark = paper.now_iso()
                        notes = world.act(call)
                        acted = True
            except Exception as e:
                if hasattr(e, "inkling_trace"):     # an Inkling look that raised keeps what it had done and paid for
                    trace, (prefill, sampled) = list(e.inkling_trace), e.inkling_cost
                trace = trace + [{"error": traceback.format_exc()[-1500:]}]
                if act_mark is not None and not acted:  # act raised: sort the decision and tell the next look (Week 8)
                    notes = list(getattr(world, "act_notes", None) or [])
                    try:                    # never costs the look record
                        with ledger:
                            pf = place_failed(name, call, act_mark, now, e, getattr(world, "act_stage", None), act_info(world))
                            place_failed_note(name, pf, dry_run)
                    except Exception:       # noqa: BLE001
                        log(f"{name}: place_failed failed: " + traceback.format_exc()[-300:])
            cost = {"prefill_tokens": prefill, "sampled_tokens": sampled}
            if inkling.is_inkling(model):   # the endpoint's own count of cached prompt tokens (the Researcher, 20 Nov)
                cost["cached_tokens"] = next((e["inkling"].get("cached_tokens") for e in reversed(trace)
                                              if isinstance(e, dict) and isinstance(e.get("inkling"), dict)), None)
            with ledger:
                finish(now, name, meta, text, st, call, trace, notes, rows, dry_run, cost=cost, secs=time.time() - t0,
                       words=(system, offered), look_context=look_ctx, served_base=served,
                       **({"place_failed": pf} if pf else {}))   # only on a raise

        if gptoss_jobs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(GPTOSS_LANES, len(gptoss_jobs))),
                                                       thread_name_prefix="gptoss") as pool:
                futs = [pool.submit(run_gptoss, k, name, meta) for k, (name, meta) in enumerate(gptoss_jobs)]
                _CO_GUARD["last"] = datetime.now(ET)    # the first check a minute in, after the sleeves built their states
                while co.V2 and not dry_run:        # close_only v2.1: the check about once a minute while the sleeves run
                    if not concurrent.futures.wait(futs, timeout=20).not_done:
                        break
                    relink(gw, "close_only check", force=True)
                    close_only_tick(gw, ledger, datetime.now(ET), dry_run)
                for (name, _), f in zip(gptoss_jobs, futs):
                    try:
                        f.result()
                    except Exception:       # noqa: BLE001 - run_gptoss catches its own; this is the last net
                        log(f"{name}: gpt-oss look thread failed: " + traceback.format_exc()[-300:])
    for w in workers:
        while co.V2 and not dry_run and w.is_alive():   # v2.1: the Claude lanes still run; client 10 is free now
            w.join(timeout=20)
            if w.is_alive():
                close_only_guard(datetime.now(ET))     # its own connection, once a minute in the session (never raises)
        w.join()
    for name, meta, text, st, system, rows, sp in claude_jobs:
        call, trace, secs = claude_out.get(name) or (None, [{"error": "the Claude look did not finish"}], None)
        notes, world, pf, acted, connected = [], None, None, False, False
        act_mark = paper.now_iso() if call and not dry_run else None    # place_failed (Week 8): the connect counts too
        try:
            with gateway() as gw:
                connected = True
                world = trader.PaperWorld(gw, name, data)
                world.dry_run, world.log = dry_run, log
                world.OUTSIDE_HOURS = outside_hours_of(meta)    # the look-start switch, as its form offered (review)
                notes = world.act(call) if call and not dry_run else []
                acted = True
        except Exception as e:
            trace = trace + [{"error": "placing: " + traceback.format_exc()[-1500:]}]
            if act_mark is not None and not acted:
                notes = list(getattr(world, "act_notes", None) or [])
                try:                        # never costs the record or the other Claude sleeves' placing
                    stage = ("connect" if not connected else "setup" if world is None
                             else getattr(world, "act_stage", None) or "setup")
                    pf = place_failed(name, call, act_mark, now, e, stage, act_info(world))
                    place_failed_note(name, pf, dry_run)
                except Exception:           # noqa: BLE001
                    log(f"{name}: place_failed failed: " + traceback.format_exc()[-300:])
        finish(now, name, meta, text, st, call, trace, notes, rows, dry_run, secs=secs, words=(system, None),   # system_sha, as
               **({"place_failed": pf} if pf else {}))     # the gpt-oss looks have it (the Researcher, 12 Dec); no tools_sha here
    if not dry_run:
        try:                                # record this look's fills now, not at the next look
            with gateway() as gw:
                time.sleep(5)
                co_rows = gw.orders() if co.V2 else None    # v2.1: the broker's orders before the sync
                paper.sync_fills(gw)
                reconcile(gw)
                co_all(gw, sleeves, rows=co_rows)   # and after the look's own fills (close_only, 17 Nov)
                account_margin(gw)
                held_bars(gw, data, budget=60)      # what this look bought, for the next look's beta (12 Dec)
        except Exception:
            log("post-look fill sync failed: " + traceback.format_exc()[-300:])


def half_day_closes(gw, day):
    """{symbol: the official close of `day`, a half day} of SPY and every name a sleeve holds: IBKR's daily bar of regular
    hours, as month_final.official reads it (Jan 2027 build). The record marks at quotes read from 16:15 on, which on a half
    day are after-hours prices over three hours past the 13:00 close (27 Nov 2026: SPY 730.80, closed at 728.32). A name
    whose bar was not read is left out, and logged: the record keeps its quote."""
    out, bad = {}, []
    for s in sorted({s for name in paper.sleeves() for s in paper.book(name)["positions"]} | {"SPY"}):
        try:
            out[s] = {str(b["date"])[:8]: b["close"] for b in gw.bars(s, duration="5 D", bar_size="1 day", what="TRADES", rth=True)
                      if b.get("close")}[day.replace("-", "")]
        except Exception as e:                      # noqa: BLE001 - one name never stops the record
            bad.append(f"{s} ({type(e).__name__})")
    if bad:
        log(f"record: no official close of {day} for {', '.join(bad)}: marked at the 16:15 quote")
    return out


def record():
    today = datetime.now(ET).date().isoformat()
    with gateway() as gw:
        paper.sync_fills(gw)
        reconcile(gw)
        book_dividends(gw)                            # today's ex-dates are in today's bars by now
        acct = gw.account()
        closes = half_day_closes(gw, today) if today in HALF_DAYS else {}
        rows = []
        for name, meta in paper.sleeves().items():
            b0 = paper.book(name)
            syms = sorted(set(b0["positions"]) | {"SPY"})
            quotes = {q["symbol"]: paper.mark(q) for q in gw.quotes(syms) if not q.get("error")}
            quotes |= {s: closes[s] for s in syms if s in closes}      # a half day: the 13:00 close, not an after-hours quote
            b = paper.book(name, quotes)
            rows.append({"date": today, "sleeve": name, "model": b["model"], "nav": b["nav"], "cash": b["cash"],
                         "start_cash": b["start_cash"], "realized": b["realized"], "unrealized": b["unrealized"],
                         "commissions": b["commissions"], "fills": b["fills"], "missing_commissions": b["missing_commissions"],
                         "positions": {s: p["quantity"] for s, p in b["positions"].items()},
                         "marks": {s: p["mark"] for s, p in b["positions"].items()},   # the price each name's value
                         # in nav used (None: unmarked, nav None), so a day split reconciles to the cent (the Researcher, 20 Nov)
                         "spy": quotes.get("SPY"),
                         "account_net_liquidation": acct.get("NetLiquidation"),
                         "ml_tool": ml_tools.version_of(meta)})
    if any(m.get("ml") for m in paper.sleeves().values()):     # today's 30-minute bars for the ML arm's intraday models,
        import fetch_extra                                     # with the 4 sessions before: IBKR revises its history
        stats = {}                                             # overnight, and a session a failed fetch missed is filled
        with gateway() as gw:                                  # (fetch_extra.merge_bars30; the Researcher's D-5, 21 Nov)
            bad = fetch_extra.update(gw, sorted(set(trader.universe())), "bars30", duration="5 D", stats=stats)
        log(fetch_extra.bars30_summary(stats, bad, datetime.now(ET).strftime("%Y%m%d")))
    for r in rows:
        paper.append(LIVE / "daily.jsonl", r)
        log(f"{r['sleeve']}: nav {r['nav']}, realized {r['realized']:.2f}, commissions {r['commissions']:.2f}, "
            f"positions {r['positions']}")
    widen_update()                                    # the Researcher's 40 outside names; read by no live model
    macro_rebuild()                                   # the forecast macro line and every sleeve's tape read it


MACRO_DATED = 45        # days: each of these reports comes monthly (GDP's estimates too), so one is always due within them


def macro_undated(sched, today):
    """The monthly reports a look's calendar line names that have no scheduled row within MACRO_DATED days of `today`."""
    end = (today + timedelta(days=MACRO_DATED)).isoformat()
    dated = {e["key"] for e in sched if today.isoformat() <= e["date"] <= end}
    return [k for k in ("nfp", "cpi", "pce", "gdp", "ppi", "retail", "jolts", "ism_mfg", "ism_services") if k not in dated]


def macro_disputed(cal):
    """The reports whose coming days FRED and the agency give differently (macro_fetch.disputed, saved in the calendar file)."""
    return "".join("; " + r["disputed"] for r in (cal["meta"].get("fred_report") or {}).values() if r.get("disputed"))


def macro_check(now, cal=None):
    """The 07:30 line on the calendar the day's looks read: when it was built, the reports without a coming date, and those on
    whose date FRED and the agency differ. A failed evening build leaves the old file, whose looks would say that no release is
    due (review, 22 Dec 2026). Never raises."""
    try:
        doc = json.loads((cal or MACRO_CAL).read_text(encoding="utf-8"))
        built = str(doc["meta"].get("built_et") or "")[:16]
        gone = macro_undated([e for e in doc["events"] if e.get("status") == "scheduled"], now.date())
        days = (now.date() - date.fromisoformat(built[:10])).days if built else None
        log(f"macro calendar in use: built {built.replace('T', ' ') or 'at an unknown time'} ET"
            + (f"; OLD: {days} days, the evening rebuilds failed or did not run" if days is None or days > 4 else "")
            + (f"; NO COMING DATE for {', '.join(gone)} in the next {MACRO_DATED} days" if gone else "") + macro_disputed(doc))
    except Exception as e:                              # noqa: BLE001
        log(f"macro calendar not read: {type(e).__name__}: {str(e)[:200]}; no look has a calendar line")


def macro_rebuild():
    """Rebuild data/macro/calendar.json (ml_research/macro_fetch.py, a few minutes) after the record, so the next
    day's forecast macro line and tape have today's first-release values and any schedule change, and keep tonight's
    scheduled rows as data/macro/schedule/<YYYYMMDD>.json (the schedule as known then; it can't be rebuilt later).
    Logs and never raises: the old calendar stays if the build fails."""
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, str(ROOT / "ml_research" / "macro_fetch.py")], cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=80 * 60)   # up to 35 of them waiting on build.lock
        if r.returncode:
            raise RuntimeError(f"exit {r.returncode}: {(r.stderr or r.stdout).strip()[-300:]}")
        cal = json.loads((ROOT / "data" / "macro" / "calendar.json").read_text(encoding="utf-8"))
        sched = [e for e in cal["events"] if e.get("status") == "scheduled"]
        out = ROOT / "data" / "macro" / "schedule" / f"{datetime.now(ET):%Y%m%d}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"built_et": cal["meta"].get("built_et"), "events": sched}, indent=1), encoding="utf-8")
        log(f"macro calendar rebuilt in {time.time() - t0:.0f}s: {len(cal['events'])} events, {len(sched)} scheduled "
            f"saved to {out.name}{macro_disputed(cal)}")
        gone = macro_undated(sched, datetime.now(ET).date())
        if gone:
            log(f"macro calendar: NO COMING DATE for {', '.join(gone)} in the next {MACRO_DATED} days: a look would be told that "
                f"none is due (macro_fetch.AGENCY_DATES takes the agencies' own dates while FRED lists none)")
    except Exception as e:                              # noqa: BLE001
        log(f"macro calendar rebuild failed after {time.time() - t0:.0f}s: {type(e).__name__}: {str(e)[:300]}")


MACRO_CAL = ROOT / "data" / "macro" / "calendar.json"
FRED_KEYS = {"cpi", "nfp", "gdp", "pce", "ppi", "retail", "jolts", "claims", "eci"}   # tier 1-2 releases valued from FRED


def macro_missing(now, cal=MACRO_CAL):
    """Today's FRED-valued releases at least 40 minutes past their time that calendar.json still has no value for."""
    try:
        ev = json.loads(cal.read_text(encoding="utf-8"))["events"]
    except (OSError, ValueError, KeyError):
        return []
    day = now.date().isoformat()
    out = set()
    for e in ev:
        try:
            if (e.get("date") == day and e.get("key") in FRED_KEYS and not e.get("first_release")
                    and now >= datetime.fromisoformat(e["datetime_et"]).astimezone(ET) + timedelta(minutes=40)):
                out.add(e["key"])
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(out)


def macro_busy(lock=ROOT / "data" / "macro" / "build.lock"):
    """Whether a macro build (ml_research/macro_fetch.build_lock) holds its lock now."""
    if not lock.exists():
        return False
    try:
        with open(lock, "a+") as f:
            f.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return False
    except OSError:
        return True


def macro_intraday(st, now=None, popen=subprocess.Popen):
    """ML2.2: on a release day, rebuild the calendar in the background once FRED has had time to post (from 40 minutes
    after the release, at most every 30 minutes, 6 tries, none started after 15:00 ET or while another build runs), so
    the forecast's macro line shows today's values that day, as the simulator does (value_delay_min=60). Before, a
    release's values reached the calendar only in an evening build. Never blocks a look and never raises; the evening
    rebuild is unchanged."""
    try:
        now = now or datetime.now(ET)
        p = st.get("proc")
        if p is not None and p.poll() is None:           # running: killed after 30 minutes, whatever the day
            if time.time() - st["t0"] > 30 * 60 and not st.get("killed"):
                p.kill()
                st["killed"] = True
                log("intraday macro rebuild killed after 30 minutes")
            return
        if p is not None:
            st["proc"] = None
            st["out"].close()
            still = macro_missing(now)
            log(f"intraday macro rebuild {st['n']} ended (exit {p.returncode}, {time.time() - st['t0']:.0f}s): "
                + (f"still no value for {', '.join(still)}" if still else "today's released values are in"))
        if st.get("day") != now.date():
            st.clear()
            st.update(day=now.date(), n=0, proc=None, last=None)
        if st["n"] >= 6 or now.time() >= dtime(15, 0) or (st["last"] and now - st["last"] < timedelta(minutes=30)):
            return
        keys = macro_missing(now)
        if not keys or macro_busy():
            return
        st.update(n=st["n"] + 1, last=now, t0=time.time(), killed=False)
        out = open(LIVE / "macro_intraday.log", "a", encoding="utf-8")
        try:
            out.write(f"=== {now:%Y-%m-%d %H:%M:%S} ET, try {st['n']}, for {', '.join(keys)}\n")
            out.flush()
            proc = popen([sys.executable, str(ROOT / "ml_research" / "macro_fetch.py")], cwd=ROOT, stdout=out,
                         stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            out.close()
            raise
        st.update(proc=proc, out=out)
        log(f"intraday macro rebuild {st['n']} started for {', '.join(keys)}")
    except Exception as e:                              # noqa: BLE001
        try:
            log(f"intraday macro rebuild error: {type(e).__name__}: {str(e)[:200]}")
        except Exception:                               # noqa: BLE001
            pass


def evening_sync():
    """Book the fills that came after the 16:15 record (Week 8, 29 Nov). A LMT DAY order marked outside_hours keeps working
    in IBKR's after-hours trading (to 20:00 ET; the Gateway Owner measured fills until 16:31:59 ET after Fri 27 Nov's 13:00
    close), and IBKR stops serving a day's executions after midnight ET (17 Nov, 25 Nov), so the next morning's syncs
    could miss them. Once after 20:00 ET (the job runs at 20:05, retried to 22:05) client 10's fills are synced. The day's
    record is not rerun: these fills reach the next look's state, and the carry record's outside-hours leg, from the
    ledger. A failure is logged by run_job and retried."""
    with gateway() as gw:
        n = paper.sync_fills(gw)
    log(f"evening fill sync: {n} new fills booked")


# The late pass (paper.late_pass; Tue 8 Dec 2026, the Trading Model Researcher's choice (a)). "late" runs at 23:50 ET on any
# evening when that day or the next is a trading day: Friday's endings then reach Monday's first look, and Sunday's, from
# IBKR's 21:00 ET session, reach Monday's. It starts by 23:56, so one try (two reads at the Gateway's 30 s timeout) ends
# before IBKR clears the day's completed orders and executions at 00:00 ET. "early" runs from 08:40 ET on any day that is or
# follows a trading day: after the Gateway's 05:00 restart, whose client-0 rows it reads. Its window runs to 09:25, the
# 09:00 look's own (WINDOW): late_tick runs before the day's jobs in each loop pass, so a refresh still running at 08:55
# delays it to just before the 09:00 look rather than losing it (the review of 8 Dec). Each is tried again every 2 minutes
# within its window until one try succeeds; a window that passes without one is logged once. Neither comes near 04:55-05:15.
LATE_JOBS = {"late": ("evening", dtime(23, 50), dtime(23, 56)), "early": ("morning", dtime(8, 40), dtime(9, 25))}
LATE_RETRY = timedelta(minutes=2)


def late_day(name, d):
    """Whether late pass job `name` runs on date d: "late" when d or the next day is a trading day, "early" when d or the
    day before is."""
    other = d + timedelta(days=1) if name == "late" else d - timedelta(days=1)
    return trading_day(d) or trading_day(other)


def late_due(name, now):
    """Whether late pass job `name` may start at `now` (ET): its day rule and its start window."""
    _, start, end = LATE_JOBS[name]
    return late_day(name, now.date()) and start <= now.time() < end


def late_job(kind):
    """One late pass on client 10's own connection (the loop's thread, never during a look). A failure is logged by run_job
    and tried again within the window."""
    with gateway() as gw:
        if kind == "morning" and not hasattr(gw, "unbound_orders"):     # tws before a1a4c97 (8 Dec): nothing to read
            log("late pass (morning) skipped: this process's tws has no unbound_orders")
            return
        row = paper.late_pass(gw, kind)
    n = sum(row["stashed"].values())
    log(f"late pass ({kind}): {row['rows']} orders read, {n} endings stashed for the next look"
        + (f" ({', '.join(f'{k} {v}' for k, v in sorted(row['stashed'].items()))})" if n else "")
        + (f"; {row['fills_booked']} new fills booked" if row["fills_booked"] is not None else ""))


_RELINK = threading.Lock()
RELINK_BACKOFF = 15.0     # s after a failed reconnect before a call tries again (a real outage: calls fail fast with 504)
_RELINK_FAILED = weakref.WeakKeyDictionary()   # Gateway -> time.monotonic() of its last failed reconnect; an entry goes
                                               # with its Gateway (the review of 8 Dec: keyed by id(), a new Gateway at a
                                               # freed one's address inherited its back-off)


def relink(gw, who, force=False):
    """Reconnect a client-10 Gateway whose session is down, once, before the next call. From tws 621578c (the TWS Gateway
    Owner, 8 Dec), a read of the open, all-open or completed orders or the positions that ends without its end message (a
    timeout) closes the session, and every later call raises 504 until gw.connect(), so a late answer can never complete a
    later read; a real link drop does the same. Without this, one failed read would cost every later step on that Gateway:
    a look's later sleeves, and in a close_only pass the later sleeves' held exits (noted as refused and never sent again)
    and cancels (marked tried). One thread reconnects; the others find it connected. After a failed reconnect none is tried
    for RELINK_BACKOFF s on that Gateway by a wrapped call, so a real outage costs each call its fast 504, not a 30 s
    handshake; force (the look's own points: its start, each sleeve's state and act, each close_only check) always tries,
    so one failed try never leaves a healthy Gateway unused (the review of 8 Dec). True when connected (or a Gateway that
    does not say); False, logged, when down and not reconnected. Never raises."""
    raw = gw._gw if isinstance(gw, Relinked) else gw    # a Relinked wrapper's Gateway (isinstance: an object that answers
                                                         # any attribute, as a test fake can, must not be unwrapped)
    try:
        if getattr(raw, "connected", True):
            return True
        with _RELINK:
            if getattr(raw, "connected", True):
                return True
            failed = _relink_failed(raw)
            if not force and failed is not None and time.monotonic() - failed < RELINK_BACKOFF:
                return False
            try:
                raw.connect()
            except Exception:
                _relink_mark(raw, time.monotonic())
                raise
            _relink_mark(raw, None)
        log(f"{who}: client 10's session was down; reconnected")
        return True
    except Exception as e:                  # noqa: BLE001
        log(f"{who}: client 10's session was down and did not reconnect ({type(e).__name__}: {str(e)[:160]})")
        return False


def _relink_failed(raw):
    try:
        return _RELINK_FAILED.get(raw)
    except TypeError:                       # not weak-referenceable: no back-off
        return None


def _relink_mark(raw, t):
    try:
        if t is None:
            _RELINK_FAILED.pop(raw, None)
        else:
            _RELINK_FAILED[raw] = t
    except TypeError:
        pass


class Relinked:
    """A client-10 Gateway whose every public method call first runs relink, so no call inherits a session that an earlier
    call (this thread's or another's) left closed (the relink review of 8 Dec, wf_6c62e91c-1a3: with six fixed points, one
    timed-out lookup in a close_only pass cost every later sleeve's held exit and cancel in that pass). A call that itself
    times out still fails as before. Attribute reads, writes and deletes go to the Gateway (checks.Link sets its timeout,
    QuoteCache attaches and detaches its quotes); connect and close are passed through as they are."""
    _PASS = ("connect", "close")

    def __init__(self, gw):
        object.__setattr__(self, "_gw", gw)

    def __getattr__(self, name):
        v = getattr(self._gw, name)
        if name.startswith("_") or name in self._PASS or not callable(v):
            return v
        gw = self._gw

        @functools.wraps(v)
        def call(*a, **k):
            relink(gw, f"{name}()")
            return v(*a, **k)
        return call

    def __setattr__(self, name, value):
        setattr(self._gw, name, value)

    def __delattr__(self, name):
        delattr(self._gw, name)

    def __enter__(self):
        self._gw.__enter__()
        return self

    def __exit__(self, *exc):
        return self._gw.__exit__(*exc)


def late_tick(now, done, tried):
    """The loop's late pass jobs at `now`: each one due (late_due), not done today and not tried in the last LATE_RETRY,
    runs once; a success is marked done (done.json), so a restart never runs it twice. A window this process saw open that
    passes without a success is logged once. Never raises (run_job)."""
    for name, (kind, _, end) in LATE_JOBS.items():
        key = (now.date().isoformat(), name)
        if key in done or not late_day(name, now.date()):
            continue
        if now.time() >= end:           # a miss is said once, and only by a process that saw the window open (a restart
            if (key, "seen") in tried and (key, "missed") not in tried:     # after it says nothing)
                tried[(key, "missed")] = now
                log(f"late pass ({kind}) not run in its window (to {end:%H:%M} ET): its endings wait for the next pass")
            continue
        tried.setdefault((key, "seen"), now)
        if not late_due(name, now) or now - tried.get(key, now - timedelta(hours=1)) < LATE_RETRY:
            continue
        tried[key] = now
        log(f"{name} starting")
        if run_job(name, late_job, kind):
            mark_done(done, key)


def run_job(name, fn, *a):
    try:
        fn(*a)
        return True
    except Exception:
        log(f"{name} FAILED:\n{traceback.format_exc()}")
        return False


DONE = LIVE / "done.json"   # jobs already run, so a restart never repeats a look


def load_done():
    return {tuple(x) for x in paper._read_json(DONE, [])}


def mark_done(done, key):
    # paper._write_json retries a refused write. Mon 23 Nov 2026: a file another process memory-maps (git hashing a
    # tracked, changed ledger) refuses an in-place write with OSError [Errno 22]; here that would stop the loop.
    done.add(key)
    try:
        paper._write_json(DONE, sorted([list(k) for k in done])[-400:])
    except OSError as e:                    # still refused after paper's retries: the key is kept in memory and goes
        log(f"done.json not written ({type(e).__name__}: {str(e)[:120]}); {key[1]} is kept in memory and reaches "
            f"the file with the next job")  # to disk with the next job; never stop the loop for it


def code_line(run=subprocess.run):
    """The code this loop runs, so a loop left on old code shows in live.log: git describe (with "-dirty" when the tree
    has uncommitted changes) and each registered ML tool's own VERSION."""
    try:
        r = run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True, timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        head = (r.stdout or "").strip() if r.returncode == 0 else ""
    except Exception:                                   # noqa: BLE001
        head = ""
    vs = []
    for name in sorted(ml_tools.VERSIONS):
        try:
            vs.append(f"{name} {ml_tools.module(name).VERSION}")
        except Exception as e:                          # noqa: BLE001
            vs.append(f"{name} unavailable ({type(e).__name__})")
    return f"code {head or 'unknown'}; ML tools: {', '.join(vs)}"


_CO_GUARD = {}


def guard_window(now, sleeves=None):
    """Whether the close_only check between looks runs at `now`: in the session; and, when a sleeve has outside_hours
    (Week 8: its LMT orders can fill before the open and after the close), 04:00 to 20:00 ET (17:00 on a half day), so a
    fill outside the session never leaves a close_only order its position no longer covers until the next look (review,
    26 Nov: a pre-market fill and a stale stop at the 09:30 opening print). A trading day only."""
    d = now.date()
    if not trading_day(d):
        return False
    try:
        sl = paper.sleeves() if sleeves is None else sleeves
        ext = any(outside_hours_of(m) for m in sl.values())
    except Exception:                       # noqa: BLE001 - an unreadable sleeves.json: the session hours
        ext = False
    if ext:
        return dtime(4, 0) <= now.time() < (dtime(17, 0) if d.isoformat() in HALF_DAYS else dtime(20, 0))
    return dtime(9, 30) <= now.time() < close_time(d)


def close_only_guard(now):
    """Close-only orders between looks (Clayton, 17 Nov: "a stop it means as protective can never open a new position";
    the review that day: checked only when sent and at each look, a close_only stop could still fill as an opening order
    after another order closed the position between looks). During the session, about once a minute, and only while some
    sleeve placed a close_only order in the last 10 days: sync client 10's fills and cancel the close_only orders each such
    sleeve's position no longer covers (paper.close_only_excess). It runs in the loop's own thread between jobs, so never
    during a look. A failure is logged once an hour and costs nothing else. The stamp (5 Dec: "at intervals of a minute or
    more") is when the check begins: everything from the call (reads, connection) is counted, and no file is read
    between the stamp and the check."""
    t0 = time.perf_counter()             # perf_counter: time.monotonic steps in ~15.6 ms on Windows (the re-check of 5 Dec)
    if not guard_window(now):
        return
    last = _CO_GUARD.get("last")
    if last is not None and (now - last).total_seconds() < 60:
        return
    _CO_GUARD["last"] = now
    try:
        sl = paper.sleeves()
        names = [n for n in paper.close_only_recent() if n in sl]
        if not names:
            return
        with gateway() as gw:
            at = now + timedelta(seconds=time.perf_counter() - t0)
            if not guard_window(at, sleeves=sl):     # connected after the window's end (5 Dec): no check; the lineup
                return                               # already read, so no read stalls between the stamp and the check
            _CO_GUARD["last"] = at               # when the check begins (5 Dec)
            if co.V2:                                 # v2.1 (DESIGN C): the broker's orders first, then the fills
                co_all(gw, names, fail_log=lambda m: _co_fail(now, m))
            else:
                paper.sync_fills(gw)
                for name in names:
                    paper.close_only_excess(gw, name, log=log, fail_log=lambda m: _co_fail(now, m))
    except Exception:                                 # noqa: BLE001
        _co_fail(now, "close_only guard failed: " + traceback.format_exc()[-300:])


def close_only_tick(gw, lock, now, dry_run=False):
    """The close_only check while a look runs (v2.1, DESIGN C; critique "fills-races" #8: a take-profit that fills during a
    look left its full-size stop working until the look ended): about once a minute in the session, on the look's own
    client-10 connection, under the look's ledger lock (the sleeves' state builds and acts take it too, so a check never
    runs inside one). Off with close_only.V2 off, in a dry run, and outside the session. Never raises."""
    t0 = time.perf_counter()                # everything from the call is counted in the stamp (5 Dec)
    if dry_run or not co.V2 or not guard_window(now):
        return
    last = _CO_GUARD.get("last")        # one stamp with the guard between looks (5 Dec: the tool text says "at intervals
    if last is not None and (now - last).total_seconds() < 60:      # of a minute or more")
        return
    _CO_GUARD["last"] = now
    try:
        sl = paper.sleeves()
        names = [n for n in paper.close_only_recent() if n in sl]
        if not names:
            return
        with lock:
            _CO_GUARD["last"] = now + timedelta(seconds=time.perf_counter() - t0)   # when it begins, after its reads and the
                                                                                # lock wait (5 Dec)
            co_all(gw, names, fail_log=lambda m: _co_fail(now, m))
    except Exception:                                 # noqa: BLE001
        _co_fail(now, "close_only check during the look failed: " + traceback.format_exc()[-300:])


def co_all(gw, names, fail_log=None, rows=None):
    """The close_only check for each sleeve in names. With close_only.V2 on: the broker's orders read once, then the
    fills synced once (DESIGN C's order), then each sleeve; rows: the caller read the orders before its own fill sync
    (look start and after the look), so neither is read again. Nothing is released or grown while HOLD exists (an
    account reset may be under way). Off: each sleeve's check as on 17-19 Nov (paper.close_only_check runs
    close_only_excess)."""
    if not co.V2:
        for name in names:
            paper.close_only_check(gw, name, log=log)
        return
    if rows is None:
        rows = gw.orders()
        paper.sync_fills(gw)
    place_ok = not HOLD.exists()
    for name in names:
        paper.close_only_check(gw, name, log=log, fail_log=fail_log, rows=rows, synced=True, place_ok=place_ok)


def _co_fail(now, msg):
    """A failure of the close_only guard, logged at most once an hour (it runs about once a minute)."""
    said = _CO_GUARD.get("said")
    if said is None or (now - said).total_seconds() > 3600:
        _CO_GUARD["said"] = now
        log(msg + " (logged at most once an hour)")


def loop():
    log(f"live loop started: {code_line()}")
    _CO_GUARD["last"] = datetime.now(ET)    # its first close_only check a minute in: the stamp lives in memory, and the last
                                            # loop's last check came before it exited (the re-check of 5 Dec, a restart)
    for path in marker_files():                       # no look runs yet in this process: a marker whose process is dead, is
        try:                                          # this process (a reused pid) or names none is stale; one of another
            pid, stale = marker_pid(path)             # live process (a dry run, another loop) is left alone
            if stale is None:                         # gone since the listing, or it can't be read
                if not path.exists():
                    continue
                stale = "not readable"
            if pid is not None and pid != os.getpid() and pid_alive(pid):
                log(f"LOOKING left in place: process {pid} is alive and looking ({path.name}: {stale[:80]})")
            elif pid is None and time.time() - path.stat().st_mtime < 60:      # a begin_marker may be writing it now
                log(f"LOOKING left in place: it names no pid but was written under a minute ago ({path.name}: {stale[:80]})")
            else:
                path.unlink(missing_ok=True)
                log(f"stale LOOKING marker removed ({stale[:80]}; {path.name})")
        except Exception:                             # noqa: BLE001
            log("stale LOOKING marker not removed: " + traceback.format_exc()[-200:])
    try:        # which loop is running, for scripts that write the ledger beside it (reopen_week6.py --orders; the TWS
        LOOP.write_text(json.dumps({"pid": os.getpid(), "code": code_line(), "looking": 2,     # Gateway Owner, 15 Nov):
                                    "started": datetime.now(ET).isoformat(timespec="seconds")}), encoding="utf-8")
    except Exception:                                 # "looking": 2 says this loop writes LOOKING.<pid> around every look
        log("LOOP.json not written: " + traceback.format_exc()[-200:])
    done = load_done()
    tried = {}                                        # refresh/record: last attempt, for retries
    held = set()
    mac = {}                                          # the intraday macro rebuild's state (ML2.2)
    sleeves_said = {}                                 # when an unreadable sleeves.json was last logged
    while not STOP.exists():
        late_tick(datetime.now(ET), done, tried)     # the late pass, on evenings and mornings around trading days
        now = datetime.now(ET)
        if trading_day(now.date()):
            for name, (h, m) in JOBS:
                key = (now.date().isoformat(), name)
                if key in done or (name.startswith("look-") and dtime(h, m) >= close_time(now.date())):
                    continue
                due = now.replace(hour=h, minute=m, second=0, microsecond=0)
                quarter = name.startswith("look-") and m in (15, 45)
                if name.startswith("look-") and datetime.combine(now.date(), close_time(now.date()), tzinfo=ET) - now < LAST_START:
                    continue                      # too near the close for a look to place its orders in the session
                if due <= now < due + (timedelta(hours=2) if name in BOOK_JOBS else QUARTER_WINDOW if quarter else WINDOW):
                    qs = None
                    if quarter:                   # read once, only when the look is due: the same list is checked and run
                        sl = _sleeves_or_none(sleeves_said)
                        qs = quarter_sleeves(sl) if sl is not None else None
                        if not qs:                # no 15-minute sleeve (or no readable file): nothing runs, never
                            continue              # look(only=[]), which is every sleeve
                    if name in BOOK_JOBS:                 # no orders: retry every 5 minutes until it succeeds
                        if now - tried.get(key, now - timedelta(hours=1)) < timedelta(minutes=5):
                            continue
                        tried[key] = now
                        log(f"{name} starting")
                        if run_job(name, {"refresh": refresh, "record": record, "sync": evening_sync}[name]):
                            mark_done(done, key)
                        continue
                    if HOLD.exists():             # e.g. an account reset in progress: the look runs if HOLD goes within its window
                        if key not in held:
                            held.add(key)
                            log(f"{name} held: {HOLD} exists; no look until it is removed")
                        continue
                    log(f"{name} starting")
                    begin_marker()                # LOOKING.<pid> first (16 Nov 2026, the TWS Gateway Owner's review): a
                    try:                          # script waiting for "not pending and no LOOKING" never finds the gap
                        mark_done(done, key)      # marked before running: a crash mid-look must not re-place orders
                        _SLOT["slot"] = dtime(h, m)   # the scheduled slot decides the last look (sleeve_header, weekend_text)
                        run_job(name, look, False, qs, True)     # the look keeps the marker and removes it at its end
                        _SLOT.pop("slot", None)
                    finally:                      # and if it never ran (mark_done or run_job failing), it goes here
                        end_marker()
                    break                         # a look took time: the next job is judged on a fresh clock (review, 20 Nov)
            macro_intraday(mac)
            compute_retry()                           # a version whose morning compute failed, again, alone (never raises)
            close_only_guard(datetime.now(ET))        # close_only orders between looks (never raises); the time it is
                                                      # called, not the pass's start, which a book job may have left
                                                      # minutes behind (the re-check of 5 Dec: 22 s apart after a refresh)
        warm_poll()                                   # logs the outside-name warm-up's summary once it ends
        try:                                          # no look runs here: this process's own marker, if end_marker could
            if own_marker().exists():                 # not remove it (another handle held it open, on Windows), goes now;
                end_marker()                          # else it would count as a running look until the next look ends
        except Exception:                             # noqa: BLE001
            pass
        time.sleep(20)
    log("STOP file found; live loop exiting")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--look", action="store_true", help="one look now")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--job", choices=["refresh", "record", "macro", "sync", "late", "early"])
    a = ap.parse_args()
    if a.job in LATE_JOBS:
        late_job(LATE_JOBS[a.job][0])
    elif a.job:
        {"refresh": refresh, "record": record, "macro": macro_rebuild, "sync": evening_sync}[a.job]()
    elif a.look:
        look(a.dry_run, a.only)
    else:
        loop()


if __name__ == "__main__":
    main()
