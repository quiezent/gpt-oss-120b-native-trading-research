"""check_orders: IBKR's what-if for the orders a text-B sleeve gives, before it submits (calculator_tools_spec_v2.md section 2,
frozen 15 Nov 2026; Clayton, 14 Nov: calculators "Go.", and "Ok, let's go with 3" checks a look, outside the 12 research calls).

Nothing is placed: the framework's whatif_many sets whatIf on every order and raises GatewayError if one ever lost it. Every
margin figure is the whole paper account's (the sleeves share one account), IBKR's own, at IBKR's own last price. The
order's value and the trail are computed here: with QUOTE_WORDS (Thu 3 Dec) from a quote the look read or the check reads
on its own connection (QuoteCache), else from the look's prices; with it off from the look's prices. No check blocks,
delays or changes an order: submit is unchanged, and PaperWorld.act runs no what-if.

Used by agent.gptoss_look (live.py hands it one shared client-17 connection, "trader-whatif", for a look) and by
mcp_server.py (the Claude sleeves' process runs its what-ifs on its own research client, 12 to 15: the Gateway Owner's
correction 6 and its README, so no second holder of 17 exists). The text-A control gets neither.
"""

import os
import threading
from datetime import datetime, timezone

import close_only as co
import tools
import trader

ET = tools.ET
MAX_CHECKS = 3          # Clayton, 14 Nov: 3 a look, not research calls
MAX_ORDERS = 20
WHATIF_TIMEOUT = 10.0   # s, whatif_many's own default

# The description shown to the model: the spec's text with the checker's frozen corrections of 15 Nov (facts only).
_CHECK_BODY = (
    "IBKR's what-if for the orders you give; nothing is placed. Give orders exactly as for submit. A check runs IBKR's what-if on at most the first 20 of them; a submit has no such limit. For each order: "
    "IBKR's own figures for the whole paper account if it filled (initial margin after, equity with loan after, commission or "
    "IBKR's range) and IBKR's error text when it gives one (201: IBKR would reject the order as the account stands at the check; any text after the code is IBKR's own reason, and its text 'a minimum of 15 orders working on either the buy or sell side' means its limit of 15 orders at the broker on one side of a symbol, counted over the whole account); "
    "the order's value as a multiple of your sleeve's value; what it does to your sleeve's position "
    # the Researcher's clause (WORDS_FINAL, 1 Dec 2026), with close_only v2.1 only: with the switch off the check says neither
    + ("(for a close_only order: whether your position covers it at the check, and any order it could be held for) "
       if co.V2 else "") +
    "and to the account's net position in that symbol (all sleeves together, with resting orders on the same side counted as filled, as IBKR "
    "counts them); for TRAIL, the trail in dollars. IBKR's what-if checks each order alone, and prices margin at its own last "
    "price, which can differ from your delayed quote. A check does not see your submit's cancels, which a submit sends before its orders: an order still at the broker at the check is in IBKR's count of 15 and among the resting orders the check counts, even one your submit would cancel. The all-orders line is computed here from IBKR's figures, not by IBKR, and "
    "leaves out orders that lower initial margin. From 15:50 ET IBKR requires SMA not to be negative: SMA falls by half the value "
    "of each opening trade, long or short, rises by half of each closing trade, and is never below equity with loan minus half "
    "of gross. IBKR's documented rule: when excess liquidity is below zero it can close positions in the account. It did so "
    "on this account at 15:51 ET on Mon 16 Nov 2026. ")
# The limit's sentences, the Trading Model Researcher's redraft of Mon 30 Nov 2026 evening (from agent.py's check branch and
# cap_text): through 261bf6f7 they read "Up to 3 calls a look; they are not research calls.", and in 34 of 1,106 recorded
# looks of 23-30 Nov (both of two readers agreeing) a gpt-oss sleeve read that as a limit on its research or on all its
# calls (in 7 it skipped research on it). What they say: at most MAX_CHECKS counted checks; at most MAX_TRIES check_orders
# calls run, whatever failed; a check never touches the research count. The first draft ("it does not limit your research
# calls") stayed out of 261bf6f7: calls past the limit end the look (the review of 30 Nov, wf_96ce4c52-2fb). The gpt-oss and
# Inkling looks share this form (spec_for); the Claude sleeves' MCP tool keeps the old words (CHECK_DESC_MCP), and so does
# CLAUDE_LINE: Fable did not misread them.
CHECK_DESC = _CHECK_BODY + ("check_orders: up to 3 checks a look are counted (a result says when a check did not count), and "
                            "no more than 4 check_orders calls are run in a look. A check_orders call is not a research call "
                            "and does not use one up.")
CHECK_DESC_MCP = _CHECK_BODY + "Up to 3 calls a look; they are not research calls."
# The sentence before "Up to 3 calls" read "It has not happened on this account." through aa3224c; IBKR liquidated at 15:51
# ET on Mon 16 Nov 2026 (book_liquidation.py), so it was no longer true (the review of 16 Nov evening): a fact corrected.
# submit's own words for its place field. Through 2382e0d this read "Orders to check, as for submit.", and gpt-oss took the
# phrase for a key: on 60 held-out looks base wrote its first check plain in 2 of 34 looks with that wording and in 37 of 37
# with this one, and did not check less (34 against 37 looks; the Trading Model Researcher, 15 Nov, models-w3 5fdbbfb). The
# tool's description already says "exactly as for submit". unwrap() stays: a trained model may still wrap.
PLACE_DESC = "New orders."
_place = trader.TOOL_LIVE["parameters"]["properties"]["place"]          # text B's order items, as submit's
CHECK_SPEC = {"name": "check_orders", "description": CHECK_DESC,
              "parameters": {"type": "object", "properties": {"place": {**_place, "description": PLACE_DESC}},
                             "required": ["place"]}}
# Week 8 (the Trading Model Researcher, Sun 29 Nov): "Give up to 20 orders exactly as for submit" was false for the
# outside_hours field, which an outside_hours sleeve's submit form (TOOL_LIVE_OH) has and CHECK_SPEC's items had not. The
# check already took the field (clean_order, whatif_args' outsideRth); now its form has it, with the field's own words.
_place_oh = trader.TOOL_LIVE_OH["parameters"]["properties"]["place"]
CHECK_SPEC_OH = {**CHECK_SPEC, "parameters": {"type": "object",
                                              "properties": {"place": {**_place_oh, "description": PLACE_DESC}},
                                              "required": ["place"]}}


def spec_for(submit_tool=None):
    """check_orders' form for a sleeve whose submit form is submit_tool: CHECK_SPEC_OH beside TOOL_LIVE_OH, else CHECK_SPEC."""
    return CHECK_SPEC_OH if submit_tool is not None and submit_tool == trader.TOOL_LIVE_OH else CHECK_SPEC
CLAUDE_LINE = "check_orders: IBKR's what-if, up to 3 calls a look, not research calls."   # the checker's sentence, 15 Nov
CAP_TEXT = f"check limit reached ({MAX_CHECKS} of {MAX_CHECKS}); no further check is run this look."
# Every call counts here, served or not (review, 15 Nov: with uncounted failures unbounded, a gpt-oss look could spend its
# step range on checks and end with no decision). A failed check still does not use one of the 3 (its text says so), but
# no more than MAX_TRIES calls a look are run; past that, the same limit, stated with the counts it has.
MAX_TRIES = MAX_CHECKS + 1


def cap_text(checked):
    """The reply to a check_orders call past the limit: CAP_TEXT after 3 counted checks, else the call limit with its counts."""
    return CAP_TEXT if checked >= MAX_CHECKS else (f"check limit reached ({MAX_TRIES} calls this look, {checked} of {MAX_CHECKS} "
                                                   "counted); no further check is run this look.")
EMPTY_TEXT = "No orders given; the account's figures above are all this check returns."
REFUSAL = "IBKR error 201 (what-if; nothing was placed): "
# The second line of a check whose call also names orders to cancel (the Trading Model Researcher's words, 23 Dec 2026). 30 Nov to
# 22 Dec: 258 of 1,000 gpt-oss looks with a check named some (368 of 1,359 calls), 233 of them then cancelled all of the last
# list, and the check passed over it without a word. The Claude sleeves' tool takes the orders only: no such list gets here.
CANCEL_LIST = "check_orders takes orders only: the cancel list in this call was not read, and it changes nothing this check counts."
# IBKR sends its price-band warning (about 70 words) with every limit-order what-if, whatever the size: one line a check
BAND_KEY = "away from the reference price"
BAND_HEAD = "IBKR's price-band notice, sent with every limit-order what-if (not about this order's size): "
DONE = ("Cancelled", "ApiCancelled", "Filled", "Inactive")
CONN_CODES = (504, 1100)  # the 05:00 ET restart and IBKR's own link: reconnect once (the Gateway Owner's correction 10)
# IBKR error 103, duplicate order id (Mon 16 Nov 2026, the Trading Model Researcher: 87 of 99 what-if rows at 09:00 and
# 09:30): the what-if was sent under an order id IBKR had already seen, so IBKR judged nothing about the order. It is a
# fault of the what-if connection's ids (the TWS Gateway Owner's framework), never an answer on the order. The orders that
# get it are sent once more (each what-if takes a new id); if every order sent still gets it, the check does not count and
# the model is told it is our fault; a single order that still gets it is marked so, and the rest of the check stands.
DUP_ID = 103
DUP_TEXT = ("error: IBKR's what-if could not be run for your orders: our what-if connection sent them under order ids IBKR "
            "had already seen (IBKR error 103, duplicate order id). This is a fault on our side, not IBKR's answer on your "
            "orders, which it has not judged; this check did not count.")
DUP_ROW = ("not checked: our what-if connection sent this order under an order id IBKR had already seen (IBKR error 103, "
           "duplicate order id); a fault on our side, not IBKR's answer on the order")


def supported(gw):
    """True if this framework (a Gateway or its class) has the what-if methods."""
    return all(callable(getattr(gw, m, None)) for m in ("whatif_many", "all_open_orders", "account", "positions"))


READ_TIMEOUT = 5.0     # s, for account(), positions() and all_open_orders() in a check (review, 15 Nov)


class _Skipped(Exception):
    """An account read left out: an earlier one in this look got no reply."""


class Link:
    """One what-if connection shared by every thread of a look (a second connection on one client id is refused, 326), and
    in an MCP process its research Gateway. whatif_many holds the framework's lock only while sending, so what-ifs overlap;
    account(), positions() and all_open_orders() hold it for their whole wait (the framework's own timeout: 10 s on 17,
    30 s on an MCP research client). So read() bounds those waits at READ_TIMEOUT, and after the first "no reply" to one of
    them it skips them for the rest of the look (a Link lives one look; in an MCP process, one look too): the check still
    runs and says which account facts it lacks, and a slow link holds a sleeve about READ_TIMEOUT + whatif_many's 10 s a
    check, and queues the other sleeves' reads behind it for at most READ_TIMEOUT. reconnect(): after the 05:00 ET Gateway
    restart, on GatewayError 504 or 1100, one thread reconnects (gw.connect()) and the others reuse it."""

    def __init__(self, gw):
        self.gw, self.gen, self._lock, self.slow = gw, 0, threading.Lock(), None

    def reconnect(self, gen):
        with self._lock:
            if self.gen == gen:
                self.gw.connect()
                self.gen += 1

    def read(self, name):
        """gw.<name>() with its wait bounded at READ_TIMEOUT; raises _Skipped once a read in this look got no reply. The
        framework reads its timeout per request, so it is lowered for this call under the framework's own lock (which the
        call takes anyway, so no other request on this connection sees the lower timeout)."""
        if self.slow:
            raise _Skipped(self.slow)
        lock = getattr(self.gw, "_lock", None)
        with (lock if lock is not None else self._lock):
            if self.slow:                   # another thread's read got no reply while this one waited
                raise _Skipped(self.slow)
            had = isinstance(getattr(self.gw, "timeout", None), (int, float))
            old = self.gw.timeout if had else None
            if had:
                self.gw.timeout = min(old, READ_TIMEOUT)
            try:
                return getattr(self.gw, name)()
            except Exception as e:          # noqa: BLE001 - re-raised; a no-reply marks the link slow for the look
                if _no_reply(e):
                    self.slow = f"{name}() gave no reply within {READ_TIMEOUT:g} s"
                raise
            finally:
                if had:
                    self.gw.timeout = old


def _no_reply(e):
    return isinstance(e, TimeoutError) or "No reply" in str(e)


def read_account(link, log=None, reconnect=True):
    """account() on the link for text B's account line (one read a look, before the looks): the row, or None (logged). On
    GatewayError 504 or 1100 (the 05:00 ET restart) it reconnects once and reads again, unless reconnect is False (live.py's
    fallback on client 10, whose connection is the look's own). Never raises."""
    say = log or (lambda m: None)
    for attempt in (0, 1):
        gen = link.gen
        try:
            a = link.read("account")
            if isinstance(a, dict) and a:
                return a
            say(f"account line: IBKR's figures not read for this look (account() gave {type(a).__name__})")
            return None
        except Exception as e:              # noqa: BLE001
            if attempt == 0 and reconnect and _conn(e):
                try:
                    link.reconnect(gen)
                    continue
                except Exception as e2:     # noqa: BLE001
                    e = e2
            say(f"account line: IBKR's figures not read for this look ({_gw_msg(e)})")
            return None
    return None


def context(st, feats, live, sleeves, looking, sleeve=None, own_limit=None, marks=False):
    """What a check needs from the look, built once with the sleeve's state: its value and positions (its ledger), the
    look's prices (the last close; with QUOTE_WORDS off, the look's delayed last during the session over it: with it on,
    the look-start quotes are QuoteCache rows, priced and worded by the check), the number of sleeves in
    the sleeves file and the number that look in this round. JSON-able, for the Claude path's file. sleeve and
    own_limit (trader.own_limit_of; 18 Nov): with a limit, the check's answer ends with the sleeve's own line
    (own_limit.check_block), which needs the state's gross and the sleeve's name for its resting orders. marks: held
    names the table and quotes lack are priced at the state's own mark ("position mark"), as with a limit; live.py sets
    it from 19 Nov for the sleeves with the term, whose order lines kept these prices when the limit line went (the
    review of 18 Nov evening: they came in with the limit, but they are a price fact, not a limit piece)."""
    prices = {s: [float(x["close"]), "last close"] for s, x in (feats or {}).items()
              if isinstance(x, dict) and isinstance(x.get("close"), (int, float)) and x["close"] == x["close"] and x["close"] > 0}
    if not QUOTE_WORDS:                     # with the quote words the look-start quotes are QuoteCache rows (cases a-c, f)
        prices.update({s: [float(p), "delayed last"] for s, p in (live or {}).items() if isinstance(p, (int, float)) and p > 0})
    out = {"value": float(st["value"]), "positions": {p["symbol"]: p["quantity"] for p in st.get("positions") or []},
           "prices": prices, "sleeves": int(sleeves), "looking": int(looking)}
    if sleeve:                              # the sleeve's ledger is read at the check for its position (3 Dec words)
        out["sleeve"] = sleeve
    if own_limit:
        out.update(own_limit=float(own_limit), gross=float(st["gross"]), sleeve=sleeve)
    if own_limit or marks:
        for p in st.get("positions") or []:  # the state's own marks for held names the table and quotes lack, so the
            c = p.get("close")              # check prices them as the before-figure does (the review of 18 Nov)
            if isinstance(c, (int, float)) and not isinstance(c, bool) and c == c and c > 0:
                out["prices"].setdefault(p["symbol"], [float(c), "position mark"])
    return out


def _limit_line(ctx, orders, resting):
    """The sleeve's own line for a check (own_limit.check_block), from the check's cleaned orders and the account's resting
    orders as read for this check (None if not read), of which only this sleeve's count. Off while trader.OWN_LIMIT_LOOK
    is False; it reads close_only by the rule of 17-19 Nov (own_limit.check_block), not v2.1's (close_only.py)."""
    import own_limit
    import paper
    mine = filled = None
    if resting is not None:
        mine = [x for x in resting if paper.sleeve_of(x.get("ref")) == ctx.get("sleeve")]
        refs = {x.get("ref") for x in mine}
        filled = {}                         # what a partly filled resting order has filled, by ref (the ledger's fills)
        for f in paper.fills():
            if f.get("ref") in refs:
                filled[f["ref"]] = filled.get(f["ref"], 0.0) + float(f.get("shares") or 0)
    try:
        co = set(paper.close_only_refs(ctx.get("sleeve")))
    except Exception:                       # noqa: BLE001 - an unreadable ledger: no order is taken as close_only
        co = set()
    return own_limit.check_block(ctx, [o for _, o in orders], mine, co, filled)


def whatif_args(o):
    """whatif_many's arguments for a cleaned order, mapped as PaperWorld.act maps it for paper.place: MOO is MKT with tif OPG;
    TRAIL carries trailingPercent; a limit only for LMT, STP LMT and LOC; a stop (aux) only for STP and STP LMT. The model's own
    keys (p_fill, p_win) are left out: a key that is not an ibapi Order field raises ValueError in the framework."""
    typ, tif, fields = o["type"], o["tif"], {}
    limit = o["limit"] if typ in ("LMT", "STP LMT", "LOC") else None
    aux = o["stop"] if typ in ("STP", "STP LMT") else None
    if typ == "MOO":
        typ, tif = "MKT", "OPG"
    if typ == "TRAIL" and o["trail_percent"] is not None:
        fields["trailingPercent"] = float(o["trail_percent"])
    if o.get("outside_hours"):                   # Week 8: as trader.broker_form sends it
        fields["outsideRth"] = True
    return {"symbol": o["symbol"], "action": o["action"], "quantity": o["quantity"], "order_type": typ, "limit": limit,
            "aux": aux, "tif": tif, **fields}


def _n(x):
    """A price or percent as the model would write it: 750, 712.12, 0.02."""
    return f"{float(x):.4f}".rstrip("0").rstrip(".")


def _usd(x):
    return "not given" if x is None else f"${x:,.0f}"


def _an(n):
    """The article before "<n>-share": an 18-share, an 8-share, an 11-share, an 800-share, a 1826-share."""
    s = str(int(n))
    lead = f"{int(n):,}".split(",")[0]
    return "an" if s[0] == "8" or lead in ("11", "18") else "a"


def _desc(o):
    t = o["type"]
    px = (f" {_n(o['limit'])}" if t in ("LMT", "LOC") and o["limit"] is not None else
          f" {_n(o['stop'])}" if t == "STP" and o["stop"] is not None else
          f" stop {_n(o['stop'])} limit {_n(o['limit'])}" if t == "STP LMT" and o["stop"] is not None and o["limit"] is not None else
          f" {_n(o['trail_percent'])}%" if t == "TRAIL" and o["trail_percent"] is not None else "")
    return f"{o['action']} {o['quantity']} {o['symbol']} {t}{px} {o['tif']}"


# ---------------------------------------------------------------- the check's price (Thu 3 Dec; the Researcher's cases a-g)
# An order with no limit and no stop (and the price a TRAIL's dollar trail is worked from) is valued from a quote by the
# placing echo's own rule, paper.mark (last, else the midpoint, else the close), with the basis and the quote's time on
# the line. The quote comes from QuoteCache: the look's own reads on client 10 (research quote and scanner, act, the
# look-start and pre-market reads) kept with their read time; a symbol with none at most FRESH_S old is read once a check
# on its own connection (client 20 "trader-checkquote", the TWS Gateway Owner, 1 Dec; a Claude sleeve's MCP client),
# bounded and never raising or reconnecting; else an older row (with its read time), else the look's price with the
# reason. TRADER_CHECK_QUOTES=0 keeps the look's prices as through 2 Dec (the label "delayed last" included).
QUOTE_WORDS = os.environ.get("TRADER_CHECK_QUOTES", "1") != "0"
FRESH_S = 120          # s: a row this old or less prints its trade time only (cases a-e); older ones add the read time (f)
READ_CAP = 10          # names a read (the Owner: about 8-10, under IBKR's 100 lines shared by every client)
QREAD_TIMEOUT = 8.0    # s, a read's own wait (gw.quotes timeout). Measured on client 11, Wed 2 Dec 08:43 ET (pre-open):
                       # 1 name 1.3 s, 5 names 4.2 s, 20 names 5.01 s; in session (Tue 09:53 ET) 5 in 1.75 s, 20 in 3.17 s
QLOCK_WAIT = 3.0       # s, the most a read waits for its connection's lock (a what-if on the MCP client holds it)


def _pos(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and x > 0


def _usable(r):
    """A row with a price paper.mark can use: no error, and a last, both a bid and an ask, or a close (a timed_out row
    with a price is an ordinary row; an empty one, as during a link loss, is not)."""
    return (isinstance(r, dict) and not r.get("error") and r.get("symbol")
            and (_pos(r.get("last")) or (_pos(r.get("bid")) and _pos(r.get("ask"))) or _pos(r.get("close"))))


class QuoteCache:
    """One look's quote rows by symbol, each with the time it was read (ET). Thread-safe. reader: the gateway a check reads
    its misses on (or a callable giving it), None for no reads. seed: {sym: row with "read" (ISO)} (the Claude path's
    check.json). off: why reads stopped for the rest of the look (a raise, or a read that timed out with no price)."""

    def __init__(self, reader=None, seed=None):
        self._rows, self._lock, self.reader, self.off = {}, threading.Lock(), reader, None
        for s, r in (seed or {}).items():
            try:
                at = datetime.fromisoformat(r["read"])
            except (KeyError, TypeError, ValueError):
                continue
            self.put({k: v for k, v in r.items() if k != "read"}, at)

    def put(self, r, at):
        """Keep r if usable. A timed-out row is kept only with a last and its trade time (a partial one may simply have
        stopped before a tick came: the review of 2 Dec), and never over a complete row."""
        if not _usable(r):
            return
        if r.get("timed_out") and not (_pos(r.get("last")) and r.get("last_time")):
            return
        with self._lock:
            old = self._rows.get(r["symbol"])
            if old is None or (old[1] <= at and not (r.get("timed_out") and not old[0].get("timed_out"))):
                self._rows[r["symbol"]] = (dict(r), at)

    def get(self, sym):
        with self._lock:
            return self._rows.get(sym)

    def wrap(self, quotes):
        """A gateway's quotes() that also keeps what it returns."""
        def f(symbols, *a, **k):
            out = quotes(symbols, *a, **k)
            at = datetime.now(ET)
            try:                            # rows come back in request order; only a plain stock symbol's row is kept:
                for req, r in zip(list(symbols), out or []):   # premarket's ES/NQ futures and regime's VIX index come back
                    if isinstance(req, str) and isinstance(r, dict) and str(r.get("symbol", "")).upper() == req.upper():
                        self.put(r, at)     # named "ES", "NQ", "VIX" (ES is also Eversource: the review of 2 Dec)
            except Exception:               # noqa: BLE001 - keeping a row never costs the caller its quotes
                pass
            return out
        f._qcache = self
        return f

    def attach(self, gw):
        """Keep every quotes() read on gw (an instance attribute over the class's method; detach removes it)."""
        if getattr(getattr(gw, "quotes", None), "_qcache", None) is not self:
            gw.quotes = self.wrap(type(gw).quotes.__get__(gw) if hasattr(type(gw), "quotes") else gw.quotes)
        return gw

    @staticmethod
    def detach(gw):
        if getattr(getattr(gw, "quotes", None), "_qcache", None) is not None:
            try:
                del gw.quotes
            except AttributeError:
                pass

    def snapshot(self):
        """{sym: row + "read"} (JSON-able) for a Claude sleeve's check.json."""
        with self._lock:
            return {s: dict(r, read=at.isoformat()) for s, (r, at) in self._rows.items()}

    def rows_for(self, syms, now):
        """{sym: (row, read_at, fresh)}: a row at most FRESH_S old; else, for the misses, one bounded read; else the
        newest older row. Never raises."""
        age = lambda at: (now - at).total_seconds()
        out, need = {}, []
        for s in dict.fromkeys(syms):
            g = self.get(s)
            if g and age(g[1]) <= FRESH_S:
                out[s] = (g[0], g[1], True)
            else:
                need.append(s)
        if need and self.reader is not None and self.off is None:
            try:
                self._read(need)
            except Exception as e:          # noqa: BLE001 - a read failure costs the fresh price only
                self.off = f"{type(e).__name__}: {str(e)[:120]}"
        for s in need:
            g = self.get(s)
            if g:
                out[s] = (g[0], g[1], age(g[1]) <= FRESH_S)
        return out

    def _read(self, syms):
        gw = self.reader() if callable(self.reader) and not hasattr(self.reader, "quotes") else self.reader
        lock = getattr(gw, "_lock", None)
        for i in range(0, len(syms), READ_CAP):
            part = syms[i:i + READ_CAP]
            got = lock.acquire(timeout=QLOCK_WAIT) if lock is not None else True
            if not got:                     # busy: these names keep their older row or the look's price this check
                return
            try:
                rows = gw.quotes(part, timeout=QREAD_TIMEOUT)
            except Exception as e:          # noqa: BLE001 - never a reconnect from here; reads stop for this look
                self.off = f"{type(e).__name__}: {str(e)[:120]}"
                return
            finally:
                if lock is not None:
                    lock.release()
            at = datetime.now(ET)
            for r in rows or []:
                self.put(r, at)
            if rows and all(isinstance(r, dict) and r.get("timed_out") and not _usable(r) for r in rows):
                self.off = "a read timed out with no price"
                return


def _t_et(row):
    t = (row or {}).get("last_time")
    try:
        return datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).astimezone(ET) if t else None
    except (TypeError, ValueError):
        return None


def _quote_price(row, at, fresh, now):
    """(price, words) from a quote row by paper.mark's rule, in the Researcher's words (2 Dec 2026): a, b, c a last
    trade by when it traded; d a midpoint; e the close; f the same with the read time when the row is older than FRESH_S."""
    rd = f"{at:%H:%M}"
    if _pos(row.get("last")):
        p, t = float(row["last"]), _t_et(row)
        if t is None:
            when = "the quote gives no trade time" if fresh else f"the quote, read {rd} ET, gives no trade time"
        else:
            when = (f"traded {t:%a} {t.day} {t:%b} {t:%H:%M} ET" if t.date() < now.date()
                    else f"traded {t:%H:%M} ET, before the open" if (t.hour, t.minute) < (9, 30)
                    else f"traded {t:%H:%M} ET")
            if not fresh:
                when += f"; quote read {rd} ET"
        return p, f"at the last trade {p:.2f} ({when})"
    if _pos(row.get("bid")) and _pos(row.get("ask")):
        b, a = float(row["bid"]), float(row["ask"])
        why = "the quote has no last trade" if fresh else f"the quote, read {rd} ET, has no last trade"
        return (b + a) / 2, f"at the midpoint of bid {b:.2f} and ask {a:.2f} ({why})"
    if _pos(row.get("close")):
        c = float(row["close"])
        why = ("the quote has no last trade and not both a bid and an ask" if fresh
               else f"the quote, read {rd} ET, has no last trade and not both a bid and an ask")
        return c, f"at the last close {c:.2f} ({why})"
    return None, None


def _price(o, ctx, q=None, tried=False, now=None):
    """(price, words) for the order's value: its limit, else its stop, else (QUOTE_WORDS) the check's quote row q, else
    the look's price for the symbol (with "(no quote could be read)" when the check tried to read one)."""
    a = whatif_args(o)
    if a["limit"] is not None:
        return a["limit"], "at its limit"
    if a["aux"] is not None:
        return a["aux"], "at its stop"
    if q is not None:
        p, words = _quote_price(q[0], q[1], q[2], now or datetime.now(ET))
        if p is not None:
            return p, words
    p = (ctx.get("prices") or {}).get(o["symbol"])
    if p:
        return float(p[0]), f"at the {p[1]} {float(p[0]):.2f}" + (" (no quote could be read)" if tried else "")
    return None, None


def _value(o, ctx, q=None, tried=False, now=None):
    """'value $X at ... = R.RRx your sleeve's value ($V)', and for TRAIL '; the trail is $T (P x t / 100)'."""
    p, words = _price(o, ctx, q, tried, now)
    v = ctx.get("value")
    if p is None:
        out = f"value not known (no price for {o['symbol']} in this look)"
    elif v is None or v <= 0:
        out = f"value ${o['quantity'] * p:,.0f} {words}; your sleeve's value is not positive ({trader.fmt_money(v or 0.0)})"
    else:
        out = f"value ${o['quantity'] * p:,.0f} {words} = {o['quantity'] * p / v:.2f}x your sleeve's value ({trader.fmt_money(v)})"
    if o["type"] == "TRAIL" and o["trail_percent"] is not None and p is not None:
        tp = o["trail_percent"]
        out += f"; the trail is ${p * tp / 100:.2f} ({p:.2f} x {_n(tp)} / 100)"
    return out


# A LMT already past the market (16 Dec 2026; Clayton, Sat 12 Dec: "Yes, build these five for Wednesday"): on 3, 4 and 7
# Dec two sleeves wrote 13 limits past the market as protection for shorts. Eight had a check, which valued each "at its
# limit" and said nothing of the price; 1 filled at once, 5 at the 09:30 open, IBKR cancelled 2 (202) and the desk rejected
# 5. The Trading Model Researcher's final words (Sat 12 Dec) and rule: a LMT only, strictly past the check's last trade, as
# both are printed; nothing at a midpoint, a close or the look's price, since the sentence names a trade.
# Its endings (the Researcher, 12 Dec, after the review found the first one false in two cases):
# - before 09:30 a limit not marked outside_hours waits for the open (8 of December's 8 filled at 09:30, none before);
# - a limit IBKR cancels as too far through gets the cap its messages state. In the session that cap is 2.94% past IBKR's own
#   price in all 14 messages on disk for stocks from $54 to $371 (22 Oct to 7 Dec), but 4.90% at $33 and 9.80% at $13; before
#   the open 5.88%, in all 3 messages of 2 Nov (the Gateway Owner, TWS-Gateway BACKGROUND.md). So the cap is named from
#   FAR_PRICE up only; a cheaper stock's limit 4.90% or more past (5.88% before the open) gets the first clause alone, and so
#   does one whose printed distance would not be above the cap.
PAST_HEAD = " Its limit {limit} is {side} {trade}"
PAST_NOW = {"BUY": ": a BUY limit above the market can fill as soon as it trades, at the market's price up to its limit.",
            "SELL": ": a SELL limit below the market can fill as soon as it trades, at the market's price down to its limit."}
PAST_OPEN = {"BUY": ": a BUY limit above the market can fill from the 09:30 ET open, at the market's price up to its limit.",
             "SELL": ": a SELL limit below the market can fill from the 09:30 ET open, at the market's price down to its limit."}
PAST_FAR = (", by {pct:.1f}%. For a stock at this price, IBKR cancels a limit priced more than {cap}% past its own current price "
            "{when} (the cap its cancel messages state), and its price can differ from the delayed trade shown.")
FAR_IN, FAR_PRE, FAR_CHEAP, FAR_PRICE = 2.94, 5.88, 4.90, 54.0


def _past(o, q=None, now=None):
    """The sentence for a LMT strictly past the last trade of the check's quote row q; "" for any other order, with no row, or
    with a row that has no last trade. {trade} is _quote_price's own words, 'the last trade 130.71 (traded ...)'."""
    if o["type"] != "LMT" or not _pos(o.get("limit")) or q is None or not _pos(q[0].get("last")):
        return ""
    import paper                        # lazy, as in _sleeve_lines
    now = now or datetime.now(ET)
    p, words = _quote_price(q[0], q[1], q[2], now)
    act, limit, shown = o["action"], o["limit"], round(p, 2)
    if not (limit > max(p, shown) if act == "BUY" else limit < min(p, shown)):      # strictly past, as both are printed
        return ""
    head = PAST_HEAD.format(limit=_n(limit), side="above" if act == "BUY" else "below", trade=words.removeprefix("at "))
    inside, pct = paper._session(now), 100 * abs(limit / p - 1)
    cap = FAR_IN if inside else FAR_PRE
    if pct > (cap if p >= FAR_PRICE else max(cap, FAR_CHEAP)) - 1e-9:
        if p < FAR_PRICE or round(pct, 1) <= cap:
            return head + "."
        return head + PAST_FAR.format(pct=pct, cap=f"{cap:.2f}", when="during the session" if inside else "before the open")
    return head + (PAST_NOW if inside or o.get("outside_hours") else PAST_OPEN)[act]


def _effect(q0, dq, ref):
    """What an order of signed size dq does to a position q0; ref(m, side) names the position ("your 60-share long")."""
    n, m = abs(dq), abs(q0)
    side = lambda q: "long" if q > 0 else "short"
    if q0 == 0:
        return f"opens {_an(n)} {n}-share {side(dq)}"
    if q0 * dq > 0:
        return f"adds {n} to {ref(m, side(q0))}"
    if n < m:
        return f"{'sells' if q0 > 0 else 'covers'} {n} of {ref(m, side(q0))}"
    if n == m:
        return f"closes {ref(m, side(q0))}"
    k = n - m
    return f"closes {ref(m, side(q0))} and opens {_an(k)} {k}-share {side(dq)}"


def _num(q):
    q = float(q)
    return int(q) if q.is_integer() else q


def _parts(o, q0):
    """({holds}, {effect}) of an order's sleeve sentence on position q0."""
    dq = o["quantity"] if o["action"] == "BUY" else -o["quantity"]
    holds = f"no {o['symbol']}" if q0 == 0 else f"{abs(q0)} {o['symbol']} {'long' if q0 > 0 else 'short'}"
    return holds, _effect(q0, dq, lambda m, s: f"your {m}-share {s}")


def _sleeve(o, ctx):
    holds, eff = _parts(o, _num((ctx.get("positions") or {}).get(o["symbol"], 0) or 0))
    return f"Your sleeve holds {holds}; if it fills, it {eff}."


# The Trading Model Researcher's final words for the sleeve sentences (Tue 1 Dec 2026, check_words/WORDS_FINAL.md; for the
# change set of Thu 3 Dec): one position for every sleeve sentence of a result, the sleeve's ledger read at the check (it is
# not synced, hence the head line's last clause), and for a close_only order (v2.1) whether that position covers it by
# close_only.fits, as PaperWorld._co_order works it out (legs, groups, cancel-pending legs; an earlier order in this list
# whose own line said it covers counts as a leg, as act counts one it sent), with the orders it could be held for. Nothing
# about what submit will do: its 2-second re-read, its cancels and its own reads come after the check.
# The Researcher's head line of 2 Dec (the verifier's note: a close_only line counts earlier covered exits in the list as
# legs and names earlier entries, so "takes its order alone" was not true of it): every sleeve sentence takes h at the
# check with no earlier order's fill applied; an earlier exit counted as a leg is an unfilled order, which agrees.
HEAD_POSITION = ("Your sleeve's positions below are the desk's record at this check, taken as if no order of this list had "
                 "filled; that record can be a recent fill behind the broker.")
CO_COVERS = "Your sleeve holds {holds}; close_only, and your position covers it at this check: if it fills, it {effect}."
CO_NOT = "Your sleeve holds {holds}; close_only, and your position does not cover it at this check"
CO_BESIDE = (" beside your other close_only orders there that could fill at the same moment (this check does not see your "
             "submit's cancels, which go before its orders)")
# A LMT or stop checked outside the session (co.outside_hours): the Trading Model Researcher's words of Fri 4 Dec 2026, in
# place of CO_BESIDE, whose "could fill at the same moment" was false for a buy limit under a buy stop (fable-ml, IBIT).
CO_BESIDE_OUT = (" beside your other close_only orders there that this check counts with it (the check is outside the {hours} "
                 "ET session; it does not see your submit's cancels, which go before its orders)")   # names no class of order
                 # (the Researcher, 5 Dec: three wordings that listed what is counted each named one wrongly)
CO_AUCTION = "; " + co.AUCTION_WORDS + " is not held"   # is_auction's cases (5 Dec), under both switches
CO_HELD_FOR = "; it could be held for "
CO_NONE = "; no order it could be held for is at the broker or earlier in this list"
CO_UNREAD = ("Your sleeve holds {holds}; close_only: this check's read of the broker failed, so it does not say whether your "
             "position covers it.")
# The broker read not made: checks.Link skips it once a read got no reply (Link.slow; the round's account read before the
# looks or an earlier check). The Researcher's words, 2 Dec 2026 (the build's review: C3's "failed" was false there).
CO_SKIPPED = ("Your sleeve holds {holds}; close_only: this check did not read your open orders (skipped after an earlier read "
              "got no reply), so it does not say whether your position covers it.")   # true also when another lane's timeout
                                            # marked the shared link slow after this check's account read (the second review)
# The ledger not read (a torn line, an unknown sleeve, no sleeve in the context): a close_only order no longer gets the
# sentence this change removes; the others keep theirs on the look's state (the Researcher, 2 Dec 2026).
CO_NO_LEDGER = ("Your sleeve held {holds} at the start of this look; close_only: this check could not read the desk's records, "
                "so it does not say whether your position covers it.")   # fills, sleeves or orders file (the Researcher, 2 Dec)


def _named(o):
    """'BUY 30 NVDA MOO': an order of this list as the model wrote it (action, size, symbol, type)."""
    import close_only as co
    return f"{o['action']} {co.fmt(float(o['quantity']))} {o['symbol']} {o['type']}"


def _sleeve_lines(ctx, place, orders, bad, resting, now, skipped=False):
    """({i: the sleeve sentence} for each checked order whose what-if was not malformed, whether the position is the
    ledger's, why the ledger was not read or None). orders: [(i, cleaned order)], i its 1-based place in the list; bad: the
    i whose what-if was refused as malformed (no sentence; neither an entry nor a leg); resting: the account's open orders
    as this check read them, None if that read failed or (skipped) was not made. Reads the ledger only (no sync, no write,
    no broker call). With the close_only switch off: the sentences of 1 Dec 2026 on the look's state, as before. If the
    ledger cannot be read: those sentences for the orders without close_only, CO_NO_LEDGER for the others, no head line."""
    import paper
    ledger, why = False, None               # (not 'return ..., False, ...': check_orders_test reads every such return
    if not co.V2:                           # as an uncounted check's) the rollback: today's result whole (the Researcher, 2 Dec)
        return {i: _sleeve(o, ctx) for i, o in orders if i not in bad}, ledger, why
    sleeve = ctx.get("sleeve")
    co_on = any(o.get("close_only") for _, o in orders)
    try:
        if not sleeve:
            raise ValueError("no sleeve in the check's context")
        pos = {s: _num(p["quantity"]) for s, p in paper.book(sleeve)["positions"].items()}
        if co_on:
            refs, asked, rf = paper.close_only_refs(sleeve), paper.cancel_requested(sleeve), paper.ref_fills()
    except Exception as e:                  # noqa: BLE001 - the look's state; no close_only sentence of 1 Dec
        state, why = ctx.get("positions") or {}, f"{type(e).__name__}: {str(e)[:120]}"
        return ({i: (CO_NO_LEDGER.format(holds=_parts(o, _num(state.get(o["symbol"], 0) or 0))[0]) if o.get("close_only")
                     else _sleeve(o, ctx)) for i, o in orders if i not in bad}, ledger, why)
    legs, ents = {}, {}                     # (symbol, action) -> close_only legs at the broker; -> entries there, named
    if co_on and resting is not None:
        for x in resting:
            ref = x.get("ref")
            if paper.sleeve_of(ref) != sleeve:
                continue
            pending = x.get("status") == "PendingCancel" or ref in asked
            k = (x["symbol"], x["action"])
            if ref in refs:                 # what it has left: its size less the ledger's fills (the read has no remaining)
                legs.setdefault(k, []).append({"ref": ref, "rem": max(0.0, float(x["quantity"]) - rf.get(ref, 0.0)),
                                               "groups": co.groups(x.get("order_type"), x.get("tif")),
                                               "span": co.leg_span(x),
                                               "pending": pending, "key": ("", 0)})
            else:
                ents.setdefault(k, []).append(f"{ref} {paper._desc(x)}" + (" (CANCEL-PENDING)" if pending else ""))
    rest = []                               # the whole list, past the 20th too, for "listed after it"
    for j, raw in enumerate(place, 1):
        o, err = trader.clean_order(raw)
        if not err and o["symbol"] and o["type"] and not o.get("close_only"):
            rest.append((j, o))
    in_session = paper._session(now)
    out, mine = {}, {}                      # mine: (symbol, action) -> legs of this list's earlier covered close_only orders
    for i, o in orders:
        if i in bad:
            continue
        holds, eff = _parts(o, pos.get(o["symbol"], 0))
        if not (o.get("close_only") and co_on):
            out[i] = f"Your sleeve holds {holds}; if it fills, it {eff}."
            continue
        if resting is None:
            out[i] = (CO_SKIPPED if skipped else CO_UNREAD).format(holds=holds)
            continue
        s, a = o["symbol"], o["action"]
        ea = "BUY" if a == "SELL" else "SELL"   # as PaperWorld._co_entries reads the other side
        ok, _why, c, _g = co.fits(float(o["quantity"]), pos.get(s, 0), a, legs.get((s, a), []) + mine.get((s, a), []),
                                  co.reach(o["type"], o["tif"], in_session, o["action"], o.get("limit"), o.get("stop")))
        if ok:
            out[i] = CO_COVERS.format(holds=holds, effect=eff)
            mine.setdefault((s, a), []).append({"ref": None, "rem": float(o["quantity"]), "groups": co.groups(o["type"], o["tif"]),
                                                "span": co.span(o["type"], o["action"], o.get("limit"), o.get("stop"),
                                                                tif=o["tif"]),
                                                "pending": False, "key": ("~", i)})
            continue
        t = CO_NOT.format(holds=holds)
        if c > co.EPS:
            hrs = co.outside_hours(o["type"], in_session, paper._close(now.date()))
            t += CO_BESIDE_OUT.format(hours=hrs) if hrs else CO_BESIDE
        named = ents.get((s, ea), []) + [f"order {j} of this list ({_named(e)})" for j, e in orders
                                         if j < i and j not in bad and not e.get("close_only") and e["symbol"] == s
                                         and e["action"] == ea]
        if co.is_auction(o["type"], o["tif"]):   # a MOO, MOC, LOC or MKT tif OPG: never held (act's own test, 5 Dec)
            t += CO_AUCTION
        elif named:
            t += CO_HELD_FOR + " and ".join(named)
        else:
            later = [f"order {j} ({_named(e)})" for j, e in rest if j > i and e["symbol"] == s and e["action"] == ea]
            t += CO_NONE + (f" ({' and '.join(later)} {'is' if len(later) == 1 else 'are'} listed after it)" if later else "")
        out[i] = t + "."
    ledger = True
    return out, ledger, why


def _account(o, held, resting):
    """The account's net position in the symbol (A), the shares in resting orders on the order's side (R), and what IBKR's
    what-if sees: E = A - R for a SELL, A + R for a BUY."""
    if held is None or resting is None:
        return "Account: IBKR's positions or resting orders were not read for this check."
    s, buy = o["symbol"], o["action"] == "BUY"
    a = _num(held.get(s, 0))
    r = _num(sum(x["quantity"] for x in resting if x["symbol"] == s and x["action"] == o["action"]))
    e = a + r if buy else a - r
    net = lambda q: f"net {abs(q)} {s} long" if q > 0 else f"net {abs(q)} {s} short" if q < 0 else f"no net {s} position"
    word = "buys" if buy else "sells"
    rest = f"no resting {s} {word}" if r == 0 else f"{r} shares in resting {s} {word}"
    seen = "" if r == 0 else f" (the resting {word} counted as filled: {net(e)})"
    dq = o["quantity"] if buy else -o["quantity"]
    return f"Account: {net(a)}, {rest}; to IBKR{seen} it {_effect(e, dq, lambda m, side: f'that {side}')}."


def _figures(r):
    return r.get("init_after") is not None or r.get("ewl_after") is not None


def _ibkr(r):
    """IBKR's own figures, commission, any warning other than the price band, and its error text verbatim."""
    ch = r.get("init_change")
    init = _usd(r.get("init_after")) + (f" (change -${-ch:,.2f})" if ch is not None and ch < 0 else "")
    lo, hi, c = r.get("min_commission"), r.get("max_commission"), r.get("commission")
    com = (f"commission ${c:,.2f}" if c is not None else f"commission ${lo:,.2f}-{hi:,.2f}" if lo is not None and hi is not None
           else f"commission ${lo if lo is not None else hi:,.2f}" if lo is not None or hi is not None else "no commission given")
    out = f"IBKR: initial margin after {init}; equity with loan after {_usd(r.get('ewl_after'))}; {com}."
    w = r.get("warning")
    if w and BAND_KEY not in w:
        out += f" IBKR's warning: {w}"
    return out + _error(r)


def _dup(r):
    """IBKR error 103 (duplicate order id) with no IBKR figures: IBKR judged nothing about the order (DUP_ID)."""
    return isinstance(r, dict) and "_bad" not in r and r.get("error_code") == DUP_ID and not _figures(r)


def _error(r):
    code, err = r.get("error_code"), r.get("error")
    if code == 201:
        return " " + REFUSAL + str(err or "")
    if code is not None:
        return f" IBKR error {code}: {err or ''}".rstrip()
    if err and err != "timeout":
        return f" IBKR error: {err}"
    return ""


def _acct_num(a, k):
    try:
        v = a.get(k)
        return None if v is None or v == "" else float(v)
    except (TypeError, ValueError, AttributeError):
        return None


def _gw_msg(e):
    """'GatewayError: Disconnected from IB Gateway' (the framework prefixes its message with the code)."""
    msg, code = str(e), getattr(e, "code", None)
    if code is not None and msg.startswith(f"{code}: "):
        msg = msg[len(f"{code}: "):]
    return f"{type(e).__name__}: {msg[:200]}"


def _conn(e):
    return getattr(e, "code", None) in CONN_CODES or "Disconnected" in str(e) or "Not connected" in str(e)


class _Lost(Exception):
    """The connection failed during a check (the check does not count)."""

    def __init__(self, e):
        super().__init__(str(e))
        self.e = e


def unwrap(args):
    """A check call wrapped under one key, repaired: with no "place" key and exactly one key, a value that is an object
    with "place" is the call, and a value that is a non-empty list of objects is the call's place. 16 Nov 2026, the gpt-oss
    dry looks: the first check of each was wrapped under the start of the place field's own description, as {"Orders to
    check": {"place": [...]}} (14 Nov) or {"Orders to check": [...]} (15 Nov, which cost that look a 1,760-token turn).
    23 Dec 2026: also with other keys beside it, when one key that says "new", "check" or "place" holds a non-empty list of
    objects: {"New orders": [...], "cancel": [refs]} got only an error in 30 calls from 30 Nov to 22 Dec, each one of the
    look's four tries. The other keys stay as they are. Nothing else is repaired (an inner object without "place", an empty
    list, a list of anything but objects, two lists of objects, orders to keep or to cancel).
    Both the gpt-oss path and the MCP path come through check(); the trace keeps the call as the model wrote it."""
    if isinstance(args, dict) and "place" not in args:
        inner = next(iter(args.values())) if len(args) == 1 else None
        if isinstance(inner, dict) and "place" in inner:
            return inner
        says = lambda k, *words: any(w in str(k).lower() for w in words)
        orders = [k for k, v in args.items() if isinstance(v, list) and v and all(isinstance(o, dict) for o in v)
                  and (says(k, "new", "check", "place") or not says(k, "cancel"))]
        if len(orders) == 1 and (len(args) == 1 or says(orders[0], "new", "check", "place")):
            return {"place" if k == orders[0] else k: v for k, v in args.items()}
    return args


def names_cancels(args):
    """Whether an unwrapped check call also names orders to cancel, under any key that speaks of cancels ("cancel" in 361
    recorded calls, "Cancel" in 6, "Refs to cancel" in 1)."""
    return any("cancel" in str(k).lower() and isinstance(v, list) and v for k, v in args.items())


def check(link, args, ctx, now=None, log=None, quotes=None):
    """One check_orders call: (text, counted, raw). raw holds IBKR's replies for the look's trace. Never raises: a failure
    costs that check only. A lost connection is reconnected once and the check run again; if it fails again the check does
    not count, as a failed research connection does not."""
    say = log or (lambda m: None)
    args = unwrap(args)
    place = args.get("place") if isinstance(args, dict) else None
    if not isinstance(place, list):
        return "error: give place, a list of orders as for submit; this check did not count.", False, None
    if link is None:
        return "error: the what-if connection is not open for this look; this check did not count.", False, None
    if not isinstance(ctx, dict):
        say("check_orders: no sleeve state for the check")
        return "error: your sleeve's state for the check was not read; this check did not count.", False, None
    for attempt in (0, 1):
        gen = link.gen
        try:
            text, counted, raw = _check(link, place, ctx, now, say, retry=attempt > 0, quotes=quotes)
            if counted and names_cancels(args):     # under the head: a result cut to fit keeps its first lines, and the
                text = text.replace("\n", "\n" + CANCEL_LIST + "\n", 1)      # sleeve's limit line stays the last one
            return text, counted, raw
        except _Lost as lost:
            e = lost.e
            if attempt == 0 and _conn(e):
                try:
                    link.reconnect(gen)
                    continue
                except Exception as e2:     # noqa: BLE001 - reported below as the connection failure
                    e = e2
            say(f"check_orders: the what-if connection failed: {_gw_msg(e)}")
            if "Refusing to send" in str(e):
                return f"error: IBKR's what-if was not sent ({_gw_msg(e)}); this check did not count.", False, {"error": _gw_msg(e)}
            return f"error: the what-if connection failed ({_gw_msg(e)}); this check did not count.", False, {"error": _gw_msg(e)}
        except Exception as e:              # noqa: BLE001 - a bug here costs this check only
            say(f"check_orders failed: {type(e).__name__}: {e}"[:300])
            return f"error: the order check failed ({type(e).__name__}: {str(e)[:200]}); this check did not count.", False, None
    return "error: the what-if connection failed; this check did not count.", False, None


def _check(link, place, ctx, now, say=None, retry=False, quotes=None):
    gw = link.gw
    now = now or datetime.now(ET)
    t = f"{now:%H:%M:%S}"
    head = (f"IBKR what-if at {t} ET; nothing was placed. Figures are for the whole paper account, which holds all "
            f"{ctx.get('sleeves')} sleeves; {ctx.get('looking')} of them look in this round, and orders the others send after "
            f"{t} are not in these figures.")
    raw = {"account": None, "whatif": []}
    try:
        acct = link.read("account")
        if not isinstance(acct, dict):
            raise TypeError(f"account() gave {type(acct).__name__}")
        raw["account"] = acct
    except Exception as e:                  # noqa: BLE001
        if _conn(e):
            raise _Lost(e)
        why = ("timeout" if _no_reply(e) else "skipped after a timeout earlier in this look" if isinstance(e, _Skipped)
               else type(e).__name__)
        acct, before = None, f"Account before: IBKR's account figures were not read ({why}); the all-orders line is not computed."
    if acct is not None:
        im, ewl = _acct_num(acct, "InitMarginReq"), _acct_num(acct, "EquityWithLoanValue")
        part = lambda k, name: f"{name} " + ("not reported" if _acct_num(acct, k) is None else f"${_acct_num(acct, k):,.0f}")
        before = "Account before (IBKR): " + "; ".join(part(k, n) for k, n in (
            ("NetLiquidation", "net liquidation"), ("EquityWithLoanValue", "equity with loan"), ("InitMarginReq", "initial margin"),
            ("ExcessLiquidity", "excess liquidity"), ("SMA", "SMA"), ("GrossPositionValue", "gross"))) + "."
    orders, lines = [], []
    for i, raw_o in enumerate(place[:MAX_ORDERS], 1):
        o, err = trader.clean_order(raw_o)
        if not err and not o["symbol"]:
            err = f"{o['action']} : symbol is required"
        if not err and not o["type"]:       # the framework's what-if would check it as MKT, but submit sends it with no type
            err = f"{o['action']} {o['symbol']}: type is required"   # and IBKR refuses it (321): not the same order (review)
        if err:
            lines.append((i, f"{i}. not checked: {err}"))
        else:
            orders.append((i, o))
    if not orders:                          # nothing sent to IBKR: no all-orders line (review, 15 Nov)
        out = [head, before] + [l for _, l in lines]
        if not place:
            out.append(EMPTY_TEXT)
        if len(place) > MAX_ORDERS:
            out.append(f"Orders after the {MAX_ORDERS}th were not checked ({len(place)} given).")
        return "\n".join(out), True, raw
    held = resting = None
    skipped = False                         # the reads were not made: an earlier read got no reply (Link.slow)
    try:
        held = {}
        for p in link.read("positions"):
            if p.get("quantity"):
                held[p["symbol"]] = held.get(p["symbol"], 0) + p["quantity"]
        resting = [x for x in link.read("all_open_orders") if x.get("status") not in DONE and x.get("symbol") and x.get("quantity")]
    except Exception as e:                  # noqa: BLE001
        if _conn(e):
            raise _Lost(e)
        held = resting = None
        # skipped: the reads were not made. Not on the retry after a lost connection: the first attempt's broker work
        # failed, and it may have read the open orders, so C3 ("failed") is the true one there (the third review, 2 Dec)
        skipped = isinstance(e, _Skipped) and not retry
    syms = {o["symbol"] for _, o in orders}
    raw["positions"] = {s: q for s, q in (held or {}).items() if s in syms}
    raw["resting"] = [x for x in resting or [] if x["symbol"] in syms]
    specs = [whatif_args(o) for _, o in orders]
    try:
        results = gw.whatif_many(specs, timeout=WHATIF_TIMEOUT)
    except ValueError:                      # a malformed order is refused before anything is sent: then one at a time,
        results = []                        # so it costs only itself
        for s in specs:
            try:
                results.append(gw.whatif_many([s], timeout=WHATIF_TIMEOUT)[0])
            except ValueError as e:
                results.append({"_bad": str(e)})
            except Exception as e:          # noqa: BLE001
                raise _Lost(e)
    except Exception as e:                  # noqa: BLE001 - GatewayError: a lost connection, or a what-if that lost its flag
        raise _Lost(e)
    dup = [k for k, r in enumerate(results) if _dup(r)]
    if dup:                                 # IBKR error 103: those orders once more, each under a new id
        raw["whatif_first"] = [dict(r) for r in results]
        try:
            again = gw.whatif_many([specs[k] for k in dup], timeout=WHATIF_TIMEOUT)
        except ValueError:                  # not expected (these orders were accepted for sending once already)
            again = None
        except Exception as e:              # noqa: BLE001
            raise _Lost(e)
        if isinstance(again, list) and len(again) == len(dup):
            for k, r in zip(dup, again):
                results[k] = r
    raw["whatif"] = results
    sent = [r for r in results if "_bad" not in r]
    if sent and all(_dup(r) for r in sent):
        return DUP_TEXT, False, raw
    band = None
    bad = {i for (i, _), r in zip(orders, results) if "_bad" in r}
    try:                                    # a failure here costs the new sentences only
        says, ledger, why = _sleeve_lines(ctx, place, orders, bad, resting, now, skipped)
    except Exception as e:                  # noqa: BLE001 - a fault in the code above: the 1 Dec sentence on the look's
        why = f"{type(e).__name__}: {str(e)[:120]}"   # state for an order without close_only; none for a close_only one
        says, ledger = {i: _sleeve(o, ctx) for i, o in orders if i not in bad and not o.get("close_only")}, False
    if why:                                 # countable: the log, and the result's raw for the record
        raw["sleeve_lines"] = f"look's state ({why})"
        (say or (lambda m: None))(f"check_orders: sleeve sentences on the look's state ({why})"[:300])
    qrows, tried = {}, False                # the check's quote rows (QUOTE_WORDS): after the what-ifs, whose failures decide
    if QUOTE_WORDS and quotes is not None:  # a reconnect; one bounded read of the names with no fresh row
        tried = True
        try:
            need = [o["symbol"] for _, o in orders if whatif_args(o)["limit"] is None and whatif_args(o)["aux"] is None]
            need += [o["symbol"] for _, o in orders if o["type"] == "LMT"]     # valued at its limit; its last trade is for
                                                                               # _past, so after the names a value needs
            qrows = quotes.rows_for(need, now) if need else {}
        except Exception as e:              # noqa: BLE001 - the look's prices, with the reason
            qrows = {}
            (say or (lambda m: None))(f"check_orders: quotes not read ({type(e).__name__}: {e})"[:300])
        if quotes.off:
            raw["quotes_off"] = quotes.off
    qv = lambda o: _value(o, ctx, qrows.get(o["symbol"]), tried, now) + "." + _past(o, qrows.get(o["symbol"]), now)
    co_say = lambda i, o: (" " + says[i] if co.V2 and o.get("close_only") and says.get(i) else "")   # what-if error lines
    sent_say = lambda i: (says[i] + " " if says.get(i) else "")
    shown = []                              # whether a printed line carries a sleeve sentence: the head line goes with it
    for (i, o), r in zip(orders, results):
        if "_bad" in r:
            lines.append((i, f"{i}. not checked: {r['_bad']}"))
            continue
        w = r.get("warning")
        if w and BAND_KEY in w and band is None:
            band = w.split(". ")[0].rstrip(".") + "."
        if r.get("error") == "timeout" and not _figures(r):
            lines.append((i, f"{i}. {_desc(o)}: {qv(o)} IBKR did not answer within {WHATIF_TIMEOUT:g} s: no IBKR figures "
                             "for this order, and it is not in the all-orders line." + co_say(i, o)))
            shown.append(bool(co_say(i, o)))
        elif _dup(r):
            lines.append((i, f"{i}. {_desc(o)}: {DUP_ROW}." + co_say(i, o)))
            shown.append(bool(co_say(i, o)))
        elif not _figures(r) and r.get("error_code") not in (None, 201):
            t = f"{i}. {_desc(o)}:{_error(r)}"
            lines.append((i, (t if not co_say(i, o) else t.rstrip().rstrip(".") + "." + co_say(i, o))))
            shown.append(bool(co_say(i, o)))
        else:
            lines.append((i, f"{i}. {_desc(o)}: {qv(o)} {sent_say(i)}{_account(o, held, resting)} {_ibkr(r)}"))
            shown.append(bool(sent_say(i)))
    out = ([head] + ([HEAD_POSITION] if ledger and any(shown) else []) + ([BAND_HEAD + band] if band else []) + [before]
           + [l for _, l in sorted(lines)])
    if len(place) > MAX_ORDERS:
        out.append(f"Orders after the {MAX_ORDERS}th were not checked ({len(place)} given).")
    out += _all_orders(acct, [r for r in results if "_bad" not in r])
    if ctx.get("own_limit"):                # 18 Nov (Clayton: "Yes, text only"): the sleeve's own limit, its last line
        try:                                # a failure costs the line, never the check
            rest = []                       # the line counts the whole list, as submit sends it, not only the 20 checked
            for raw_o in place[MAX_ORDERS:]:
                o, err = trader.clean_order(raw_o)
                if not err and o["symbol"] and o["type"]:
                    rest.append((0, o))
            out.append(_limit_line(ctx, orders + rest, resting))
        except Exception as e:              # noqa: BLE001
            raw["own_limit_error"] = f"{type(e).__name__}: {e}"[:300]
            (say or (lambda m: None))(f"check_orders: the sleeve's exposure-limit line left out: {raw['own_limit_error']}")
    return "\n".join(out), True, raw


def _all_orders(acct, results):
    """The gateway owner's formula: IM + the sum of (init_after - IM), EWL + the sum of (ewl_after - ewl_before), over orders
    whose IBKR initial margin after is above IM (a 201 counts). Left out, and counted in the line: every result without IBKR
    figures (a timeout, a refusal with no figures), and one with an error other than 201, labelled by its code (review, 15
    Nov). "The account's figures above stand" only when every order sent came back with figures and none raises initial
    margin. Not computed without account(); the caller gives no line when no order was sent."""
    if acct is None or not results:
        return []
    im, ewl = _acct_num(acct, "InitMarginReq"), _acct_num(acct, "EquityWithLoanValue")
    if im is None or ewl is None:
        return ["All orders: not computed (IBKR's account figures lack initial margin or equity with loan)."]
    counted, missing, coded = [], 0, {}
    for r in results:
        code = r.get("error_code")
        if not _figures(r):
            missing += 1
        elif code not in (None, 201):
            coded[code] = coded.get(code, 0) + 1
        elif r.get("init_after") is not None and r["init_after"] > im:
            counted.append(r)
    if missing == len(results):
        return ["All orders: not computed (no order came back with IBKR figures)."]
    line = "All orders, computed here (not by IBKR): "
    if counted:
        d_ewl = sum(((r["ewl_after"] - r["ewl_before"]) if r.get("ewl_after") is not None and r.get("ewl_before") is not None else
                     r.get("ewl_change") or 0.0) for r in counted)
        line += f"initial margin ${im + sum(r['init_after'] - im for r in counted):,.0f}; equity with loan ${ewl + d_ewl:,.0f}."
    elif missing or coded:
        line += "no order with IBKR figures raises initial margin."
    else:
        line += "no order raises initial margin, so the account's figures above stand."
    n = lambda k: f"{k} order{'s' if k > 1 else ''}"
    parts = ([f"{n(missing)} without IBKR figures"] if missing else []) + [f"{n(k)} with IBKR error {c}" for c, k in coded.items()]
    if parts:
        line += f" ({' and '.join(parts)} {'is' if missing + sum(coded.values()) == 1 else 'are'} not in this line)"
    return [line]
