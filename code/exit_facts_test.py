"""The exit facts of 16 Dec 2026 (Clayton, Sat 12 Dec: "Yes, build these five for Wednesday"): each open gain in dollars and
percent, a TRAIL's stop, the result line, check_orders' line for a limit past the last trade, the room a look keeps for its
decision, and comments in a call's JSON. Offline: temporary ledgers, fake gateways, scripted turns; runs/ is only read.

    python exit_facts_test.py
"""
import atexit
import json
import math
import re
import shutil
import sys
import tempfile
import time
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import tws  # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("exit_facts_test: no broker")


tws.Gateway = _no_broker
import agent  # noqa: E402
import checks  # noqa: E402
import paper  # noqa: E402
import tools  # noqa: E402
import trader  # noqa: E402

ok = []


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {str(detail)[:600]}" if detail != "" and not good else ""))


# ================================================================ the state's lines
P = lambda s, q, avg, px, d=2: {"symbol": s, "quantity": q, "avg_cost": avg, "close": px, "unrealized": q * (px - avg), "days": d}
O = lambda **k: {"ref": "tt-x-1", "symbol": "CVX", "action": "BUY", "quantity": 50, "type": "TRAIL", "stop": None, "limit": None,
                 "trail_percent": 5.0, "tif": "GTC", "cancel_pending": False, **k}
ST = {"value": 36138.0, "cash": 1.0, "gross": 1.0, "net": 0.0, "beta_net": 0.0, "events": [],
      "positions": [P("ALAB", 10, 104.2, 116.6), P("AMAT", -15, 300.62, 310.18, 1), P("NET", -10, 357.05, 325.31), P("TLT", 100, 81.99, 81.99, 0)],
      "orders": [O(trail_stop=208.9, close_only=True), O(ref="tt-x-2", symbol="AMD", action="SELL", trail_percent=2.5),
                 O(ref="tt-x-3", symbol="PANW", type="STP", stop=470, trail_percent=None, trail_stop=111.0)]}
old = trader.render_account(ST, {}, "h", {"X": 1.0}, None)
new = trader.render_account(ST, {}, "h", {"X": 1.0}, None, exit_facts=True)
a, b = old.split("\n"), new.split("\n")
check("off, the default: the header and rows as before", "Positions (sym side shares avg_cost last unrealized days_held):" in a and "  ALAB LONG 10 104.20 116.60 +124 2" in a
      and "  tt-x-1 CVX BUY 50 TRAIL - - 5 GTC working close_only" in a and trader.TRAIL_LINE not in a, old)
check("on: the Researcher's header and rows; a long up, a short that rose, a short that fell, no move",
      "Positions (sym side shares avg_cost last unrealized$ (% of avg_cost) days_held):" in b and "  ALAB LONG 10 104.20 116.60 +$124 (+11.9%) 2" in b
      and "  AMAT SHORT 15 300.62 310.18 -$143 (-3.2%) 1" in b and "  NET SHORT 10 357.05 325.31 +$317 (+8.9%) 2" in b
      and "  TLT LONG 100 81.99 81.99 +$0 (+0.0%) 0" in b, new)
check("on: a TRAIL's stop and its percent; '-' where the broker gave none; a STP row as before",
      "  tt-x-1 CVX BUY 50 TRAIL - 208.9 5% GTC working close_only" in b and "  tt-x-2 AMD SELL 50 TRAIL - - 2.5% GTC working" in b
      and "  tt-x-3 PANW BUY 50 STP - 470 - GTC working" in b, new)
check("the TRAIL line once, straight after the orders", b.count(trader.TRAIL_LINE) == 1 and b[b.index(trader.TRAIL_LINE) - 1].startswith("  tt-x-3"))
check("and not without a TRAIL", trader.TRAIL_LINE not in trader.render_account({**ST, "orders": ST["orders"][2:]}, {}, "h", {"X": 1.0}, None, exit_facts=True))
check("before the open the header says close", "avg_cost close unrealized$ (% of avg_cost) days_held" in trader.render_account(ST, {}, "h", None, None, exit_facts=True))
g = lambda **k: trader.gain_text({**P("X", 10, 100.0, 100.0), **k})
check("avg_cost 0 or not finite: the row as today", [g(avg_cost=0.0, unrealized=124.0), g(avg_cost=math.nan, unrealized=-35.2), g(avg_cost=math.inf, unrealized=1.0)] == ["+124", "-35", "+1"])
check("thousands, and one sign for both figures", [g(unrealized=12345.6), g(unrealized=-0.4), g(unrealized=0.0)] == ["+$12,346 (+1234.6%)", "-$0 (-0.0%)", "+$0 (+0.0%)"],
      [g(unrealized=12345.6), g(unrealized=-0.4), g(unrealized=0.0)])
check("a position with no price (held at cost): the row as today, and no result line (logged)", g(at_cost=True, unrealized=0.0) == "+0")
check("a gain that is not finite: the row as today", g(unrealized=math.nan) == "+nan")
one = lambda **k: trader.render_account({**ST, "orders": [O(**k)]}, {}, "h", {"X": 1.0}, None, exit_facts=True)
check("a TRAIL with no percent shows '-', never '-%'; a held one alone still gets the line", " TRAIL - 208.9 - GTC" in one(trail_percent=None, trail_stop=208.9)
      and trader.TRAIL_LINE in one(held=True) and " TRAIL - - 5% GTC held" in one(held=True), one(held=True))
tr = lambda v_: trader.clean_order({"symbol": "X", "action": "SELL", "quantity": 1, "type": "TRAIL", "trail_percent": v_, "tif": "GTC"})
check("a trail written as the row shows it, '5%', is the same 5; other strings stay refused", [tr(v_)[0]["trail_percent"] for v_ in ("5%", " 2.5 %", 5)] == [5.0, 2.5, 5.0]
      and all(tr(v_)[1] for v_ in ("5", "5% or 6%", "-5%", "%", "five")), [tr(v_) for v_ in ("5", "5% or 6%", "-5%")])
check("a stop that is no number is '-'", [trader.trail_level(O(trail_stop=v)) for v in (None, 0, -1, math.nan, 1.7976931348623157e308, True, "5")] == ["-"] * 7)

# every December look on disk: off is the text the sleeve read, on changes these lines only, and each figure is the state's
LIVE = Path("C:/Claude/Trader/runs/live")
LOOKS = [p for d in sorted(LIVE.glob("2026-1[12]-*")) if d.name >= "2026-11-30" for p in sorted(d.glob("*-[01][0-9][0-5]0.json"))] if LIVE.exists() else []
n = rows = trails = 0
bad = []
for p in LOOKS:
    rec = json.loads(p.read_text(encoding="utf-8"))
    st, text = rec.get("state") or {}, rec.get("state_text") or ""
    if not st.get("positions") or "Positions (sym side" not in text or rec.get("exit_facts"):
        continue
    n += 1
    st = {**st, "events": []}
    live = {"X": 1.0} if "avg_cost last" in text else None
    x, y = (trader.render_account(st, {}, "h", live, None, exit_facts=f).split("\n") for f in (False, True))
    if n % 7 == 0 and [l for l in x if re.match(r"  (tt-\S+ \S+ (BUY|SELL)|\S+ (LONG|SHORT) \d+ \d)", l) and l not in text]:
        bad.append((p.name, "off is not the text read"))
    y2 = [l for l in y if l != trader.TRAIL_LINE]
    if len(x) != len(y2):
        bad.append((p.name, "another line was added or lost")); continue
    pos, ords = {q["symbol"]: q for q in st["positions"]}, {o["ref"]: o for o in st["orders"]}
    for l, m in zip(x, y2):
        if l == m:
            continue
        r = re.match(r"  (\S.*?) (LONG|SHORT) (\d+) (\S+) (\S+) ([+-])\$([\d,]+) \(([+-])([\d.]+)%\) (-?\d+)$", m)
        t = re.match(r"  (tt-\S+) \S+ \S+ \S+ TRAIL - (\S+) ([\d.]+)% ", m)
        if r:
            rows += 1
            q = pos[r[1]]
            move = 100 * (q["close"] / q["avg_cost"] - 1) * (1 if r[2] == "LONG" else -1)
            if r[6] != r[8] or abs(float(r[9]) * (1 if r[8] == "+" else -1) - move) > 0.051 or abs(int(r[7].replace(",", "")) - abs(q["unrealized"])) > 0.51:
                bad.append((p.name, l, m))
        elif t:
            trails += 1
            o = ords[t[1]]
            if (t[2] != "-") != bool(o.get("trail_stop")) or (o.get("trail_stop") and abs(float(t[2]) / o["trail_stop"] - 1) > 1e-5) or float(t[3]) != o["trail_percent"]:
                bad.append((p.name, l, m))
        elif not l.startswith("Positions (sym side"):
            bad.append((p.name, l, m))
check(f"{n:,} December looks: only the header, {rows:,} position rows and {trails:,} TRAIL rows change, each to its state's own figures",
      not bad and (not LOOKS or (n > 2000 and rows > 50000 and trails > 15000)), (len(bad), bad[:3]))

# ================================================================ the result line
RES = lambda value, realized, com, k, pos=(), start=30000.0, log=None: trader.result_line(start, {"value": value, "positions": list(pos), "result": {"realized": realized, "commissions": com, "orders": k}}, log)
OPEN = lambda u: [{"unrealized": u}]
check("the Researcher's example", RES(36138.0, 4869.0, 492.0, 452, OPEN(1269.0)) == "Of that +$6,138: +$4,869 realized (closed trades and dividends, after $492 of commissions on 452 "
      "filled orders) and +$1,269 unrealized on open positions.", RES(36138.0, 4869.0, 492.0, 452, OPEN(1269.0)))
check("one order; a loss; no open position", RES(29994.0, -6.0, 1.0, 1) == "Of that -$6: -$6 realized (closed trades and dividends, after $1 of commissions on 1 filled order) and +$0 unrealized on open positions.",
      RES(29994.0, -6.0, 1.0, 1))
said = []
check("none before the first fill, for an older record, and where something else moved the value (logged)",
      RES(30000.0, 0.0, 0.0, 0) is None and trader.result_line(30000.0, {"value": 1.0, "positions": []}) is None
      and RES(36138.0, 4860.0, 492.0, 452, OPEN(1269.0), log=said.append) is None and len(said) == 1 and "4860.00" in said[0]
      and RES(36138.0, 4867.0, 492.0, 452, OPEN(1269.0)) is None
      and RES(36138.0, 4869.0, 492.0, 452, [{"unrealized": 1269.0}, {"unrealized": 0.0, "at_cost": True}], log=said.append) is None and "no price" in said[-1], said)
odd = []
for i in range(0, 1000, 7):
    for j in range(0, 1000, 13):
        re_, un = -300 + i / 1000, 120 + j / 1000
        t = RES(30000 + re_ + un, re_, 5.0, 3, OPEN(un))
        z = [int(v.replace("$", "").replace(",", "")) for v in re.findall(r"[+-]\$[\d,]+", t or "")]
        if t is None or z[0] != z[1] + z[2]:
            odd.append((re_, un, t))
check("rounding never drops the line, and the three figures always add", not odd, odd[:2])

# ================================================================ PaperWorld.state and the live goal line on the real ledgers (copies)
SRC = Path("C:/Claude/Trader/runs")
TMP = Path(tempfile.mkdtemp(prefix="exitfacts_"))
atexit.register(shutil.rmtree, TMP, True)
_base = paper.RUNS
for _n in [n_ for n_ in dir(paper) if isinstance(getattr(paper, n_), Path)]:
    setattr(paper, _n, TMP / getattr(paper, _n).relative_to(_base))
_out = [n_ for n_ in dir(paper) if isinstance(getattr(paper, n_), Path) and TMP not in getattr(paper, n_).parents and getattr(paper, n_) != TMP]
if _out:
    print(f"FAIL paths still outside the temporary folder: {_out}")
    sys.exit(1)
LEDGERS = SRC / "archive" / "december" if (SRC / "archive" / "december" / "fills.jsonl").exists() else SRC   # December's, once archived
if SRC.exists():
    for f in ("fills.jsonl", "orders.jsonl", "sleeves.json", "dividends.jsonl", "splits.jsonl", "looks.json", "notes.json", "late_endings.json"):
        if (LEDGERS / f).exists():
            shutil.copy(LEDGERS / f, TMP / f)
    # the books as they were when this was written, through 16 Dec: later ones were closed out, and too small for a room of their own
    for f, old in (("fills.jsonl", lambda r: paper.et_date(r["time"]) <= "20261216"), ("orders.jsonl", lambda r: r["time"] < "2026-12-17T05:00")):
        rows_ = [l for l in (TMP / f).read_text(encoding="utf-8").splitlines() if l.strip() and old(json.loads(l))]
        (TMP / f).write_text("\n".join(rows_) + "\n", encoding="utf-8")


class GW:
    def orders(self):
        return []


class Data:
    dates, ix = [], {}

    def iso(self, d):
        return "2026-12-11"


got = {}
for name, meta in (paper.sleeves().items() if SRC.exists() else ()):
    w = trader.PaperWorld(GW(), name, Data())
    w.dry_run = True
    marks = {s: p["avg_cost"] * 1.01 for s, p in paper.book(name)["positions"].items()}
    plain = w.state(0, {}, marks)
    w.EXIT_FACTS = True
    st = w.state(0, {}, marks)
    b = paper.book(name, marks)
    refs = {f["ref"] for f in paper.fills() if f.get("sleeve") == name}
    line = trader.result_line(meta["start_cash"], st)
    said_by = {}
    for on in (False, True):
        w.EXIT_FACTS = on
        t_ = trader.account_text(w, w.data, 0, {}, "h", marks)[0]
        said_by[on] = ("unrealized$ (% of avg_cost)" in t_, bool(re.search(r" [+-]\$[\d,]+ \([+-][\d.]+%\) -?\d+$", t_, re.M)))
    got[name] = (said_by == {False: (False, False), True: (True, bool(st["positions"]))} if st["positions"] else True) and ("result" not in plain and {k: v for k, v in st.items() if k != "result"} == plain
                 and st["result"] == {"realized": b["realized"], "commissions": b["commissions"], "orders": len(refs)}
                 and line is not None and f"on {len(refs):,} filled order" in line and f"${b['commissions']:,.0f} of commissions" in line
                 and abs(int(re.findall(r"[+-]\$[\d,]+", line)[1].replace("$", "").replace(",", "")) - b["realized"]) <= 1.0)
check(f"on copies of the ledgers: all {len(got)} sleeves' lines carry the book's own realized, commissions and filled orders; off, the state is as before",
      all(got.values()) and (not SRC.exists() or len(got) >= 10), {k: v for k, v in got.items() if not v})

import live  # noqa: E402

NAMES = ["fable-ml", "base-30k", "cand3b", "base-30k-ml-wknd"]
DAY = SRC / "live" / "2026-12-11"
MARK, ORD, SEEN, ROOMS, STS, LOGS = {}, [], {}, {}, {}, []


class LookGW(GW):
    def orders(self):
        return [dict(o) for o in ORD]

    def quotes(self, syms, **k):
        return [{"symbol": x, "last": MARK.get(x, 50.0), "close": MARK.get(x, 50.0)} for x in syms]

    def __getattr__(self, n_):
        return lambda *a, **k: []


class LookData(Data):
    dates, ix = ["20261211"], {"20261211": 0}

    def __init__(self, **k):
        pass

    def table_rows(self, d, extra=None):
        return sorted(extra or []), None

    def table(self, d, extra=None, live=None):
        return "TABLE", {x: {"close": MARK[x], "beta": 1.0, "vol": 2.0} for x in (extra or []) if x in MARK}

    def features(self, d):
        return ({"QQQ": {"close": 1.0}},)


class Svc:
    def __init__(self, **k):
        pass

    def create_sampling_client(self, **k):
        return object()


class Clock:
    def __getattr__(self, n_):
        return getattr(time, n_)

    def sleep(self, s_):
        pass


class CM:
    def __enter__(self):
        return LookGW()

    def __exit__(self, *a):
        return False


def whole_look(now, on):
    """live._look(dry_run=True) at `now` on the copied ledgers, up to the model: what each sleeve would have read."""
    class DT(live.datetime):
        @classmethod
        def now(cls, tz=None):
            return now
    for x in (SEEN, ROOMS, STS):
        x.clear()
    LOGS.clear()

    def spy_gpt(sc, gw, system, text_, *a, **k):
        SEEN[k["look"][0]], ROOMS[k["look"][0]] = text_, k.get("submit_room", "absent")
        return None, [], 0, 0

    def spy_claude(model, system, state_text, sp, workdir, effort_, **k):
        SEEN[Path(workdir).name.rsplit("-", 1)[0]] = state_text
        return None, []
    keep = {k: v_ for k, v_ in json.loads((TMP / "sleeves.json").read_text(encoding="utf-8")).items() if k in NAMES}
    pat = [(paper, "sleeves", lambda: keep), (paper, "sync_fills", lambda gw: None), (live, "gateway", lambda: CM()), (live, "reconcile", lambda gw: {}), (live, "ml2_guard", lambda: None),
           (live, "open_whatif", lambda: (None, False)), (live, "LOOKING", TMP / "LOOKING"), (live, "LIVE", TMP / "live"), (live, "log", LOGS.append), (live, "load_memo", lambda n_: {}),
           (live, "finish", lambda now_, name_, meta_, text_, st_, *a, **k: STS.__setitem__(name_, dict(st_))), (live.rates, "line", lambda now_: "Rates: x"), (live, "datetime", DT), (live, "time", Clock()),
           (live, "pf_take", lambda name_, commit=False: []), (live, "book_for", lambda *a, **k: None), (live.tinker, "ServiceClient", Svc), (tools, "available", lambda gw: [tools.SPECS[0]]),
           (agent, "gptoss_look", spy_gpt), (agent, "claude_look", spy_claude), (trader, "Data", LookData), (live, "look_context", lambda *a: (32768, None)), (live, "EXIT_FACTS", on)]
    old_ = [(m, a, getattr(m, a)) for m, a, _ in pat]
    for m, a, v_ in pat:
        setattr(m, a, v_)
    live._SLOT["slot"] = now.time().replace(second=0)
    try:
        live._look(dry_run=True, only=None)
    finally:
        live._SLOT.pop("slot", None)
        for m, a, v_ in old_:
            setattr(m, a, v_)


if DAY.exists():
    for s_ in NAMES:
        r_ = json.loads((DAY / f"{s_}-1530.json").read_text(encoding="utf-8"))["state"]
        MARK.update({p["symbol"]: p["close"] for p in r_["positions"]})
        ORD += [{"ref": o["ref"], "symbol": o["symbol"], "action": o["action"], "quantity": o["quantity"], "order_type": o["type"], "limit": o.get("limit"), "aux": o.get("stop"), "tif": o["tif"], "status": "Submitted",
                 "perm_id": o["ref"], "remaining": o.get("remaining", o["quantity"]), **({"trail_stop": o["trail_stop"]} if o.get("trail_stop") else {})} for o in r_["orders"] if not o.get("held")]
    for s_ in NAMES:                        # every position on the books has a price here
        for y_, p_ in paper.book(s_)["positions"].items():
            MARK.setdefault(y_, p_["avg_cost"])
    wrong, n_look = [], 0
    for d, h, m_ in ((16, 10, 0), (17, 9, 0), (24, 9, 0), (24, 12, 30)):
        for on in (True, False):
            whole_look(datetime(2026, 12, d, h, m_, 50, tzinfo=live.ET), on)
            for name in NAMES:
                t_ = SEEN.get(name, "")
                n_look += 1
                sees = [t_.count(" of commissions on ") == 1 and bool(re.search(r"^Sleeve now .* start\)\. Of that [+-]\$", t_, re.M)), "unrealized$ (% of avg_cost)" in t_]
                trail = any(" TRAIL " in l for l in t_.split("\n") if l.startswith("  tt-"))
                if sees != [on, on] or (trader.TRAIL_LINE in t_) != (on and trail) or ("result" in STS.get(name, {})) != on:
                    wrong.append((d, h, m_, on, name, sees, [l for l in LOGS if name in l][:2]))
                if name != "fable-ml" and ROOMS.get(name) != agent.room_for(STS[name]):
                    wrong.append((name, "room", ROOMS.get(name)))
    check(f"a whole look on copies of the ledgers, {n_look} sleeve looks on 16, 17 and 24 Dec: every sleeve, the Claude one too, reads the lines with the switch on and none with it off; "
          "each gpt-oss look gets its own room", not wrong and max(ROOMS.values()) > agent.SUBMIT_ROOM, wrong[:3])
check("the switch: on by default, off with TRADER_EXIT_FACTS=0; the record says whether the state was built with them",
      all(x in (ROOT / "live.py").read_text(encoding="utf-8") for x in ('EXIT_FACTS = os.environ.get("TRADER_EXIT_FACTS", "1") != "0"', '"exit_facts": EXIT_FACTS and "result" in st')))

# ================================================================ check_orders: a limit past the last trade
EARLY = datetime(2026, 12, 7, 9, 12, 30, tzinfo=checks.ET)
NOW = EARLY.replace(hour=11)
U = lambda d: d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def q(at=NOW, **k):
    return ({"symbol": "NVDA", **k}, at - timedelta(seconds=10), True)


def lastq(at=NOW, px=130.71):
    return q(at, last=px, last_time=U(at - timedelta(minutes=15, seconds=30)), bid=130.6, ask=130.8, close=129.0)


LAST = lastq()
LMT = lambda act="BUY", px=133.0, typ="LMT", **k: {"symbol": "NVDA", "action": act, "quantity": 10, "type": typ, "limit": px, "stop": None, "trail_percent": None, "tif": "DAY", "close_only": True, "outside_hours": False, **k}
BUYS = " Its limit 133 is above the last trade 130.71 (traded 10:57 ET): a BUY limit above the market can fill as soon as it trades, at the market's price up to its limit."
check("in the session, a BUY above the last trade", checks._past(LMT(), LAST, NOW) == BUYS, checks._past(LMT(), LAST, NOW))
check("a SELL below it", checks._past(LMT("SELL", 128.5), LAST, NOW) == " Its limit 128.5 is below the last trade 130.71 (traded 10:57 ET): a SELL limit below the market can fill as soon as "
      "it trades, at the market's price down to its limit.", checks._past(LMT("SELL", 128.5), LAST, NOW))
FIRST = " Its limit 133 is above the last trade 130.71 (traded 08:57 ET, before the open)"
AT_OPEN = FIRST + ": a BUY limit above the market can fill from the 09:30 ET open, at the market's price up to its limit."
check("before the open: from 09:30 for a limit that waits for it (both sides); as soon as it trades for one marked outside_hours", checks._past(LMT(), lastq(EARLY), EARLY) == AT_OPEN
      and checks._past(LMT("SELL", 128.5), lastq(EARLY), EARLY).endswith(": a SELL limit below the market can fill from the 09:30 ET open, at the market's price down to its limit.")
      and checks._past(LMT(outside_hours=True), lastq(EARLY), EARLY) == FIRST + BUYS[BUYS.index(": a BUY"):], checks._past(LMT(), lastq(EARLY), EARLY))
FAR = (", by 9.9%. For a stock at this price, IBKR cancels a limit priced more than 2.94% past its own current price during the session (the cap its cancel messages state), and its price can differ from "
       "the delayed trade shown.")
end = lambda act, px_, last_, at=NOW, **k: (lambda t_: "cap" if "IBKR cancels" in t_ else "open" if "09:30 ET open" in t_ else "now" if "as soon as it trades" in t_ else "first" if t_.endswith(").") else t_)(checks._past(LMT(act, px_, **k), lastq(at, last_), at))
check("too far through in the session: the cap, the distance, both sides", checks._past(LMT("SELL", 90.1), lastq(NOW, 100.0), NOW) == " Its limit 90.1 is below the last trade 100.00 (traded 10:57 ET)" + FAR
      and end("BUY", 110, 100.0) == "cap", checks._past(LMT("SELL", 90.1), lastq(NOW, 100.0), NOW))
check("at the cap: the whole sentence to 2.94%, the first clause alone where the printed distance would not be above it, then the cap",
      [end("BUY", v_, 100.0) for v_ in (102.93, 102.945, 102.96)] == ["now", "first", "cap"] and [end("SELL", v_, 100.0) for v_ in (97.07, 97.055, 97.04)] == ["now", "first", "cap"],
      [end("BUY", v_, 100.0) for v_ in (102.93, 102.945, 102.96)])
pre = checks._past(LMT(px=107), lastq(EARLY, 100.0), EARLY)
check("before the open the cap is 5.88%, and comes before the wait for 09:30", ", by 7.0%. For a stock at this price, IBKR cancels a limit priced more than 5.88% past its own current price before the open (the cap" in pre
      and [end("BUY", v_, 100.0, EARLY) for v_ in (105.8, 106)] == ["open", "cap"] and [end("BUY", v_, 100.0, EARLY, outside_hours=True) for v_ in (105.8, 106)] == ["now", "cap"], pre)
check("a cheaper stock's cap is wider: none is named under $54, and the far end says only where the limit is", [end("BUY", v_, 33.36) for v_ in (34.5, 34.9, 35.0, 40.0)] == ["now", "now", "first", "first"]
      and end("BUY", 53.99 * 1.04, 53.99) == "now" and end("BUY", 54.0 * 1.04, 54.0) == "cap" and end("BUY", 36.0, 33.36, EARLY) == "first", [end("BUY", v_, 33.36) for v_ in (34.5, 34.9, 35.0, 40.0)])
SEEN_CAPS = [("HPE", 54.26, 1), ("FISV", 58.06, -1), ("INTC", 66.12, 1), ("DOCN", 101.87, 1), ("LSCC", 107.99, -1), ("NVDA", 138.41, 1), ("CRM", 171.66, 1), ("NET", 273.39, -1), ("TSLA", 371.2, 1)]
check("every stock IBKR has cancelled at 2.94% gets the cap just past it", all(end("BUY" if d > 0 else "SELL", round(x * (1 + d * 0.0302), 2), x) == "cap" for _, x, d in SEEN_CAPS))
half = datetime(2026, 12, 24, 12, 45, tzinfo=checks.ET)
check("on 24 Dec the session ends at 13:00", end("BUY", 103.5, 100.0, half) == "cap" and end("BUY", 103.5, 100.0, half.replace(hour=13), outside_hours=True) == "now")
check("equal as printed: nothing (a last trade with a third decimal)", [checks._past(LMT(a_, l_), lastq(NOW, p_), NOW) for a_, l_, p_ in (("BUY", 39.33, 39.325), ("SELL", 130.71, 130.714), ("BUY", 130.71, 130.706))] == [""] * 3
      and end("BUY", 100.01, 100.0) == "now")
none = {"a BUY below": checks._past(LMT(px=120), LAST, NOW), "a SELL above": checks._past(LMT("SELL", 140), LAST, NOW), "at the trade": checks._past(LMT(px=130.71), LAST, NOW) + checks._past(LMT("SELL", 130.71), LAST, NOW),
        "STP LMT": checks._past(LMT(typ="STP LMT", stop=132.0), LAST, NOW), "LOC": checks._past(LMT(typ="LOC"), LAST, NOW), "MKT": checks._past(LMT(px=None, typ="MKT"), LAST, NOW),
        "no row": checks._past(LMT(), None, NOW), "a midpoint": checks._past(LMT(), q(bid=130.6, ask=130.8, close=129.0), NOW), "a close": checks._past(LMT(), q(close=129.0), NOW)}
check("nothing for any other order, strictly past only, and nothing without a last trade", not any(none.values()), {k: v for k, v in none.items() if v})
stale = ({"symbol": "NVDA", "last": 130.71, "last_time": U(datetime(2026, 12, 4, 15, 59, tzinfo=checks.ET))}, NOW - timedelta(minutes=9), False)
check("an older quote: the trade's day and the read time, the check's own words", "(traded Fri 4 Dec 15:59 ET; quote read 11:03 ET)" in checks._past(LMT(), stale, NOW), checks._past(LMT(), stale, NOW))


class Link:
    def __init__(self):
        self.gw = types.SimpleNamespace(whatif_many=lambda specs, timeout=None: [{"init_before": 1.0, "init_after": 1.0, "ewl_before": 5.0, "ewl_after": 5.0, "commission": 1.0} for _ in specs])

    def read(self, what):
        return {"account": {"NetLiquidation": 1e6, "EquityWithLoanValue": 1e6, "InitMarginReq": 1.0, "ExcessLiquidity": 1e6, "SMA": 1e6, "GrossPositionValue": 1.0}, "positions": [], "all_open_orders": []}[what]


class Quotes:
    off = None

    def __init__(self):
        self.asked = []

    def rows_for(self, syms, now):
        self.asked.append(list(syms))
        return {s: LAST for s in syms if s == "NVDA"}


CTX = {"value": 30000.0, "positions": {"NVDA": -10}, "prices": {"NVDA": [129.0, "last close"], "AMD": [400.0, "last close"]}, "sleeves": 10, "looking": 10}
Q = Quotes()
raw = [{"symbol": "NVDA", "action": "BUY", "quantity": 10, "type": "LMT", "limit": 133}, {"symbol": "NVDA", "action": "BUY", "quantity": 10, "type": "STP", "stop": 145},
       {"symbol": "AMD", "action": "BUY", "quantity": 1, "type": "LMT", "limit": 500}, {"symbol": "NVDA", "action": "BUY", "quantity": 10, "type": "MKT"},
       {"symbol": "TLT", "action": "SELL", "quantity": 10, "type": "LOC", "limit": 80}]
text, counted, _ = checks._check(Link(), raw, CTX, NOW, quotes=Q)
L = [l for l in text.split("\n") if re.match(r"\d\. ", l)]
check("in the check's answer: after the order's value, on the limit only; a name with no quote says nothing",
      counted and len(L) == 5 and "value $1,330 at its limit = 0.04x your sleeve's value ($30,000)." + BUYS + " Your sleeve holds" in L[0] and all("as soon as it trades" not in l for l in L[1:]), L)
check("the names a value needs are read first, then the limits'; not a stop's, nor a LOC's", Q.asked == [["NVDA", "NVDA", "AMD"]], Q.asked)
text0, _, _ = checks._check(Link(), raw, CTX, NOW, quotes=None)
check("with no quotes to read, the answer is as before", "as soon as it trades" not in text0 and "at its limit = 0.04x your sleeve's value ($30,000). Your sleeve holds" in text0, text0)

# ================================================================ room for the whole book
R = lambda n_, m_: agent.room_for({"positions": [0] * n_, "orders": [0] * m_})
check("the room: 50 a position, 20 an order, 600; never under SUBMIT_ROOM, at most 6,000", [R(0, 0), R(5, 10), R(18, 0), R(38, 15), R(51, 49), R(90, 90)] == [1500, 1500, 1500, 2800, 4130, 6000]
      and agent.room_for(None) == agent.SUBMIT_ROOM == 1500, [R(38, 15), R(51, 49)])
tok = trader.tokenizer()
enc = lambda s: list(tok.encode(s, add_special_tokens=False))
BOOK = [("NVDA", 20), ("AMAT", 15), ("CRWV", 120), ("SOXX", 12)]
CLOSE = json.dumps({"place": [{"symbol": BOOK[i % 4][0], "action": "BUY", "quantity": BOOK[i % 4][1], "type": "MKT", "tif": "DAY", "close_only": True} for i in range(38)],
                    "cancel": [f"tt-cand3b-ml-{i:010x}" for i in range(7, 22)], "notes": "Closing the whole book. " * 25}, indent=1)
size = len(enc(CLOSE)) + 1
check("a 38-position close with 15 cancels and long notes, written with line breaks, fits its room and not SUBMIT_ROOM", agent.SUBMIT_ROOM < size <= R(38, 15), size)

CTXN = 32768
SPEC = [{"name": "quote", "description": "q", "parameters": {"type": "object", "properties": {"symbols": {"type": "array", "items": {"type": "string"}}}}}]
OPENED = agent.SUBMIT_OPEN()
QCALL = '<|channel|>commentary to=functions.quote <|constrain|>json<|message|>{"symbols": ["A"]}<|call|>'


def look(room, result_tokens, final=CLOSE + "<|call|>", mode="reasoning"):
    """A look whose research fills the context; the rooms offered to the opened submit, and whether the final call was whole."""
    filler = " word" * result_tokens
    tools.run = lambda gw, name, args, ml_tool=None, sleeve_value=None, look=None: filler
    asked = []

    def sample_once(sc, renew, model_input, params, trace, step):
        prompt = model_input.to_ints()
        opened = prompt[-len(OPENED):] == OPENED
        think = prompt[-len(agent.ANALYSIS_OPEN()):] == agent.ANALYSIS_OPEN()
        out = enc("word " * 5000) if think else enc(final) if opened else enc(QCALL)
        if opened:
            asked.append(params.max_tokens)
        cut = out[:params.max_tokens]
        return types.SimpleNamespace(sequences=[types.SimpleNamespace(tokens=cut, stop_reason="stop" if cut == out else "length")]), sc
    agent.sample_once = sample_once
    call, trace, _, _ = agent.gptoss_look(None, types.SimpleNamespace(), "system", "state", "2026-12-24", SPEC, "high", max_calls=15, context=CTXN, forced_mode=mode, final_line=True, submit_room=room)
    return call, asked, trace


real_run, real_sample = tools.run, agent.sample_once
whole, first, short, floor, lost = 0, 0, 0, [], 0
for size_ in range(1900, 4100, 37):
    for mode_ in ("plain", "reasoning"):
        c1, a1, _ = look(R(38, 15), size_, mode=mode_)
        whole += c1 is not None and len(c1["place"]) == 38
        if mode_ == "plain":
            first += len(a1) == 1
            floor.append(min(a1))
            c0, a0, _ = look(None, size_, mode=mode_)
            short += len(a0) > 1 or c0 is None
    c0, a0, _ = look(None, size_)
    lost += c0 is None
check(f"crowded looks: the whole list is written in all {whole} (at the first opening in all {first} without a reasoning phase, least room {min(floor)}); without the room {short} of {first} were cut",
      whole == 2 * len(floor) and first == len(floor) and min(floor) >= R(38, 15) - 100 and short > 0, (whole, first, len(floor), min(floor), short))
same = [look(None, s_)[1] == look(1500, s_)[1] == look(900, s_)[1] for s_ in range(1900, 4100, 301)]
check("no room given, or one under SUBMIT_ROOM: the look as before", all(same))


class Sized:
    """The renderer, its first prompt N tokens long."""
    N = 0

    def __init__(self, *a, **k):
        pass

    def create_conversation_prefix_with_tools(self, *a):
        return []

    def build_generation_prompt(self, m):
        return types.SimpleNamespace(to_ints=lambda: [1000] * Sized.N)


def sized_look(left, turns, room, mode="plain", checker=None, result=" word" * 200):
    """A look with `left` tokens free at its first turn and these free turns; (call, [(kind, room offered)], tool runs)."""
    import tinker_cookbook.renderers.gpt_oss as G
    keep_, G.GptOssRenderer, Sized.N = G.GptOssRenderer, Sized, CTXN - left
    it, offered, ran = iter(turns), [], []

    def run_(gw, name, args, **k):
        ran.append(name)
        return result

    def sample_once(sc, renew, model_input, params, trace, step):
        pr = model_input.to_ints()
        kind_ = "think" if pr[-len(agent.ANALYSIS_OPEN()):] == agent.ANALYSIS_OPEN() else "opened" if pr[-len(OPENED):] == OPENED else "free"
        offered.append((kind_, params.max_tokens))
        out = enc("word " * 5000) if kind_ == "think" else enc(CLOSE + "<|call|>") if kind_ == "opened" else next(it, enc(QCALL))
        cut_ = out[:params.max_tokens]
        return types.SimpleNamespace(sequences=[types.SimpleNamespace(tokens=cut_, stop_reason="stop" if cut_ == out else "length")]), sc
    agent.sample_once, tools.run = sample_once, run_
    try:
        return agent.gptoss_look(None, types.SimpleNamespace(), "s", "u", "2026-12-24", SPEC, "high", max_calls=15, context=CTXN, forced_mode=mode, final_line=True, submit_room=room, checker=checker)[0], offered, ran
    finally:
        G.GptOssRenderer = keep_


THINK = lambda n_: enc("<|channel|>analysis<|message|>" + "word " * n_ + "<|end|><|start|>assistant")
CHECK = enc('<|channel|>commentary to=functions.check_orders <|constrain|>json<|message|>{"place": []}<|call|>')
NOPRICE = THINK(0) + enc('<|channel|>commentary to=functions.submit <|constrain|>json<|message|>' + json.dumps({"place": [{"symbol": "A", "action": "SELL", "quantity": 1, "type": "LMT"}], "cancel": [], "notes": "word " * 1500}) + "<|call|>")
KEPT = R(38, 15)
low = []
for left in range(2600, 9000, 97):
    for turns in ([enc(QCALL)] * 20, [THINK(1500) + enc(QCALL)] * 20, [CHECK] * 20, [enc(QCALL), NOPRICE], [NOPRICE]):
        c_, off_, _ = sized_look(left, turns, KEPT, checker=lambda v_: (" word" * 6000, True, None))
        low += [(left, off_)] if any(k_ == "opened" and r_ < min(KEPT, left) - 100 for k_, r_ in off_) else []
check("every way to the opened submit (a long result, a long check, a long turn, a re-asked price) leaves the book its room, less one line of the desk's", not low, (len(low), low[:2]))
c_, off_, ran_ = sized_look(3000, [enc(QCALL)] * 20, KEPT)
check("the research reserve is as it was: at 3,000 left a free turn is still offered", off_[0] == ("free", 3000), off_)
phase = {left: next((r_ for k_, r_ in sized_look(left, [enc(QCALL)] * 20, KEPT, mode="reasoning")[1] if k_ == "think"), None) for left in (2300, 2490, 2499)}
check(f"a book's room leaves the reasoning before an opened submit its {agent.MIN_REASON} tokens, where SUBMIT_ROOM would", set(phase.values()) == {agent.MIN_REASON}, phase)
tools.run, agent.sample_once = real_run, real_sample
est = lambda types_: agent._estimate("check_orders", {"place": [{"symbol": "A", "type": t_} for t_ in types_]})
check("a check's estimate allows for the limit line: 50 tokens a LMT, at most the 20 checked", est(["LMT", "MKT"]) - est(["MKT", "MKT"]) == agent.EST_LIMIT == 50 and est(["lmt"] * 30) == 300 + 20 * 160)
t1, b1 = agent._fit_text("quote", " word" * 5000, 4000, "(research call 1 of 15)", 2800)
t0, b0 = agent._fit_text("quote", " word" * 5000, 4000, "(research call 1 of 15)")
check("a long result is cut to leave the room, its count kept", 4000 - len(t1) - len(OPENED) >= 2800 and 4000 - len(t0) - len(OPENED) >= 1500 and len(t0) > len(t1) and b1.endswith("(research call 1 of 15)"), (len(t1), len(t0)))

# ================================================================ comments in a call's JSON
C = '{\n "place": [\n  // New short positions\n  {"symbol": "NVDA", "action": "SELL", "quantity": 5, "type": "MKT"},\n  /* and\n the rest */\n  {"symbol": "AMD", "action": "SELL", "quantity": 5, "type": "MKT"}\n  // {"symbol": "MU", "action": "SELL", "quantity": 9, "type": "MKT"}\n ],\n "cancel": [],\n "notes": "see https://x.y/z // keep /* this */ \\"too\\" //"\n}'
v = agent.loads(C)
check("a label on its own line is left out, an order commented out is not sent; text in quotes is not touched", [o["symbol"] for o in v["place"]] == ["NVDA", "AMD"] and v["notes"] == 'see https://x.y/z // keep /* this */ "too" //', v)
DRAFTS = ['{"place": [],\n "cancel": ["tt-a", // keep trailing XLU unchanged? Actually not needed; we need to decide\n "tt-b"], "notes": ""}',
          '{"place": [{"symbol": "XTL",  // placeholder? Actually we need a valid symbol ...\n "action": "SELL", "quantity": 40, "type": "MKT"}], "cancel": []}',
          '{"place": [{"symbol": "NVDA", "action": "SELL", "quantity": 5, "type": "MKT"}\n // ... and the same for the other 36\n ], "cancel": []}',
          '{"place": [\n // close everything\u2026\n ], "cancel": []}', '{"place": [{"symbol": "A", "action": "SELL", "quantity": 20, // or 10, to decide\n "type": "MKT"}], "cancel": []}',
          '{"place": [], "cancel": [] /* never closed\n}', '{"place": [\n // also close MU?\n {"symbol": "A", "action": "SELL", "quantity": 2, "type": "MKT"}], "cancel": []}']
read = []
for t in DRAFTS:
    try:
        read.append(agent.loads(t))
    except ValueError:
        pass
check("a draft stays refused: a comment beside a value, a question, an abbreviation, one left open", not read, read)
t0_ = time.time()
for t in ('{"a": "' + '\\"' * 50000, "/* " * 33000, '\\",' * 30000, "//" * 50000):
    try:
        agent.loads(t)
    except ValueError:
        pass
check("a degenerate 100,000-character call is refused in well under a second", time.time() - t0_ < 1.0, time.time() - t0_)
errs = []
for t in ("{bad", '{"a": 1,}', "// only", '{"a": "open', "{} {}"):
    try:
        agent.loads(t); errs.append(t)
    except ValueError as e:
        try:
            json.loads(t)
        except ValueError as e2:
            if str(e) != str(e2):
                errs.append((t, str(e), str(e2)))
check("what is not JSON stays refused, with the same words", not errs, errs)
kind = lambda t: agent.parse_any(enc(t), "stop", {"submit", "quote"})
check("a submit with comments is the decision at once", kind("<|channel|>commentary to=functions.submit <|constrain|>json<|message|>" + C + "<|call|>")[:2] == ("TOOL", "submit"))
check("a commented list under no key of the form is still malformed", kind('<|channel|>commentary to=functions.submit <|constrain|>json<|message|>{"orders": [] // x\n}<|call|>')[0] == "MALFORMED")
real, back = [], []
for p in LOOKS:
    raw_ = p.read_text(encoding="utf-8")
    if "bad JSON" not in raw_:
        continue
    for x in json.loads(raw_)["trace"]:
        if isinstance(x, dict) and "bad JSON" in str(x.get("error")):
            body = str(x.get("said")).split("<|message|>")[-1].split("<|call|>")[0]
            real.append(p.name)
            try:
                agent.loads(body); back.append(p.name)
            except ValueError:
                pass
check(f"December's {len(real)} calls refused for their JSON: {len(back)} are read now; cand3b-ml's undecided draft of 9 Dec 13:00 stays refused", not LOOKS or (len(real) >= 13 and len(back) == 6 and "cand3b-ml-1300.json" not in back), (real, back))
print(f"{sum(ok)} of {len(ok)} passed")
sys.exit(0 if all(ok) else 1)
