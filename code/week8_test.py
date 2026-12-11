"""Week 8's platform builds (Clayton, 26 Nov 2026, to Trader Training: "Both for Monday"), each behind a per-sleeve
sleeves.json switch that is off by default: (A) the outside_hours LMT order field, (B) pre-market prices at a look before
the open (premarket.py), (C) the Researcher's three text switches (last_look_line, weekend_step, system_block).
A sleeve with every switch off reads exactly what it read before. $0: no Gateway, no model.  python week8_test.py"""
import json
import os
import subprocess
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import close_only as co  # noqa: E402
import live  # noqa: E402
import paper  # noqa: E402
import premarket  # noqa: E402
import tools  # noqa: E402
import trader  # noqa: E402

co.V2 = True
trader._time.sleep = lambda s: None
ET = live.ET
ok = []


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + ("" if good else f"\n     {str(detail)[:900]}"))


B = {"model": "base", "start_cash": 30000.0, "start": "2026-11-23T09:00:00+00:00", "max_gross": None, "own_limit": 3.0,
     "forced_mode": "reasoning", "final_line": True}
ON = {**B, "outside_hours": True, "premarket": True, "last_look_line": True, "weekend_step": True}
A = {**ON, "text": "A"}
at = lambda d, t: datetime.combine(d, datetime.strptime(t, "%H:%M:%S").time(), tzinfo=ET)
FRI, TUE, WED = date(2026, 11, 27), date(2026, 11, 24), date(2026, 11, 25)

# ======================================================================================== the calendar (C)
cases = {TUE: (date(2026, 11, 25), 17 * 60 + 30, "night"), WED: (FRI, 41 * 60 + 30, "holiday"),
         FRI: (date(2026, 11, 30), 68 * 60 + 30, "weekend"),
         date(2026, 12, 24): (date(2026, 12, 28), 92 * 60 + 30, "weekend and holiday"),
         date(2027, 3, 12): (date(2027, 3, 15), 64 * 60 + 30, "weekend")}       # the clocks go forward on Sun 14 Mar 2027
for d, want in cases.items():
    check(f"closed_span({d}) = {want}", live.closed_span(d) == want, live.closed_span(d))
check("last_look_text, a half-day Friday: the weekend form, 13:00, Mon 30 Nov, 68 hours 30 minutes",
      live.last_look_text(FRI) == ("This is your last look today and the last before the weekend. After today's 13:00 ET close "
                                   "the regular session is closed until Mon 30 Nov 09:30 ET (68 hours 30 minutes); your next look is "
                                   "at 09:00 ET that day."), live.last_look_text(FRI))
check("last_look_text, an ordinary night", live.last_look_text(TUE).startswith(
    "This is your last look today. After today's 16:00 ET close the regular session is closed until Wed 25 Nov 09:30 ET "
    "(17 hours 30 minutes)"), live.last_look_text(TUE))
check("weekend_text: none before an ordinary night; the holiday form on 25 Nov", live.weekend_text(TUE) is None
      and live.weekend_text(WED) == ("this is your last look before a market holiday: decide the book you carry through the "
                                     "41 hours 30 minutes the regular session is closed"), live.weekend_text(WED))
for d, t, cad, want in ((TUE, "15:30:04", 30, True), (TUE, "15:44:59", 30, True), (TUE, "15:45:02", 15, True),
                        (TUE, "15:30:04", 15, False), (TUE, "15:00:00", 30, False), (FRI, "12:30:05", 30, True),
                        (FRI, "12:45:01", 15, True), (FRI, "15:30:04", 30, False), (date(2026, 11, 26), "15:30:00", 30, False)):
    check(f"is_last_look {d} {t} cadence {cad} = {want}", live.is_last_look(at(d, t), cad, d) == want)

# ======================================================================================== the date line (A, C)
pre = "Date: 2026-11-30 (Monday), 09:00 ET. Before the open. Orders you submit now work from the 09:30 open."
ses = ("Date: 2026-11-27 (Friday), 12:30 ET. The market is open until 13:00 ET; prices are delayed about 15 minutes. "
       "Orders you submit now work immediately.")
check("sleeve_header: every switch off, the date line as before (pre-open and last look)",
      live.sleeve_header(pre, B, at(date(2026, 11, 30), "09:00:05"), date(2026, 11, 30), False) == pre
      and live.sleeve_header(ses, B, at(FRI, "12:30:05"), FRI, True) == ses)
check("sleeve_header: outside_hours's pre-open sentence", live.sleeve_header(pre, ON, at(date(2026, 11, 30), "09:00:05"),
                                                                            date(2026, 11, 30), False)
      == pre.replace(trader.PREOPEN, trader.PREOPEN_OH))
h = live.sleeve_header(ses, ON, at(FRI, "12:30:05"), FRI, True)
check("sleeve_header: the last look's line right after 'prices are delayed about 15 minutes.'",
      h == ses.replace(trader.DELAYED, trader.DELAYED + " " + live.last_look_text(FRI)), h)
check("sleeve_header: not the last look (12:00), and a text-A sleeve, unchanged",
      live.sleeve_header(ses, ON, at(FRI, "12:00:05"), FRI, True) == ses
      and live.sleeve_header(ses, A, at(FRI, "12:30:05"), FRI, True) == ses
      and live.sleeve_header(pre, A, at(date(2026, 11, 30), "09:00:05"), date(2026, 11, 30), False) == pre)

# ======================================================================================== the system text and steps (A, C)
base_sys = trader.live_system(30000, "2026-11-30", ml=True, ml_tool="ML4", max_gross=None, own_limit=3.0)
check("live_system: the defaults give the text as before", base_sys == trader.live_system(
    30000, "2026-11-30", ml=True, ml_tool="ML4", max_gross=None, own_limit=3.0, outside_hours=False, block=None))
oh_sys = trader.live_system(30000, "2026-11-30", ml=True, ml_tool="ML4", max_gross=None, own_limit=3.0, outside_hours=True)
check("live_system outside_hours: the clause once, after the order types, nothing else changed",
      oh_sys.count(trader.OH_CLAUSE) == 1 and oh_sys.replace(" " + trader.OH_CLAUSE, "") == base_sys
      and oh_sys.index(trader.OH_CLAUSE) > oh_sys.index("LOC needs limit"), oh_sys[:300])
import own_limit as _ol  # noqa: E402
blk = "Preparing for a weekend: TEST BLOCK."
b_sys = trader.live_system(30000, "2026-11-30", ml=True, ml_tool="ML4", max_gross=None, own_limit=3.0, block=blk)
check("live_system block: a paragraph right after the exposure-limit paragraph (own limit 3x)",
      _ol.term(3.0) + "\n\n" + blk + "\n\nMarket table columns" in b_sys and b_sys.replace("\n\n" + blk, "") == base_sys)
f_sys = trader.live_system(30000, "2026-11-30", ml=True, ml_tool="ML4", max_gross=None, own_limit=None, block=blk)
check("live_system block: after the no-limit sentence on a sleeve with no own limit (fable-ml's form)",
      trader.NO_GROSS_RULE + "\n\n" + blk in f_sys)
st5 = trader.live_steps(True, weekend="this is your last look before the weekend: decide X")
check("live_steps weekend: (5) the step, (6) submit; without it, the steps as before",
      st5.endswith("(5) this is your last look before the weekend: decide X; (6) call submit, with notes for your next look.\n\n")
      and trader.live_steps(True) == trader.live_steps(True, weekend=None) and trader.STEP5 in trader.live_steps(True), st5[-200:])

# ======================================================================================== the order field (A)
props = lambda t: t["parameters"]["properties"]["place"]["items"]["properties"]
check("tool forms: TOOL_LIVE and TOOL_LIVE_PROBS have no outside_hours; TOOL_LIVE_OH has it in the field and the "
      "description", "outside_hours" not in json.dumps(trader.TOOL_LIVE) and "outside_hours" not in json.dumps(trader.TOOL_LIVE_PROBS)
      and props(trader.TOOL_LIVE_OH)["outside_hours"]["description"] == tools.OUTSIDE_DESC
      and trader.TOOL_LIVE_OH["description"].endswith(tools.OUTSIDE_DESC)
      and json.dumps(props(trader.TOOL_LIVE)) == json.dumps({k: v for k, v in props(trader.TOOL_LIVE_OH).items() if k != "outside_hours"}))
check("submit_tool_of: A, B, B with outside_hours", live.submit_tool_of(A) is trader.TOOL_LIVE_PROBS
      and live.submit_tool_of(B) is trader.TOOL_LIVE and live.submit_tool_of(ON) is trader.TOOL_LIVE_OH)
L = lambda **k: {"symbol": "X", "action": "BUY", "quantity": 10, "type": "LMT", "limit": 99.0, "tif": "DAY", **k}
o1, e1 = trader.clean_order(L(outside_hours=True))
o2, e2 = trader.clean_order(L(outside_hours="true"))
o3, e3 = trader.clean_order(L())
o4, e4 = trader.clean_order(L(outside_hours="yes"))
o5, e5b = trader.clean_order(L(outside_hours=False))
_, e6b = trader.clean_order(L(outside_hours=1))
check("clean_order: true (or 'true') sets it, false or absent does not; anything else ('yes', 1) is refused, never a silent false",
      not e1 and o1["outside_hours"] and not e2 and o2["outside_hours"] and not e3 and not o3["outside_hours"]
      and not e5b and not o5["outside_hours"] and e4 and "true or false" in e4 and e6b and "true or false" in e6b, (e4, e6b))
_, e5 = trader.clean_order(L(type="STP", stop=110.0, outside_hours=True))
_, e6 = trader.clean_order(L(outside_hours=True, close_only=True))
check("clean_order: refused on a non-LMT order and with close_only", e5 and "LMT orders only" in e5 and e6
      and "both close_only and outside_hours" in e6, (e5, e6))
check("broker_form: outsideRth only when marked", trader.broker_form(o1)[4] == {"outsideRth": True}
      and trader.broker_form(o3)[4] == {})

# ---- act and the state on the test harness's fake client 10 (close_only_v2_test.py's shape)
TMP = Path(tempfile.mkdtemp())
paper.RUNS, paper.FILLS, paper.ORDERS = TMP, TMP / "fills.jsonl", TMP / "orders.jsonl"
paper.SLEEVES, paper.LOOKS, paper.NOTES, paper.SPLITS = TMP / "sleeves.json", TMP / "looks.json", TMP / "notes.json", TMP / "splits.jsonl"
paper.ARCHIVE = TMP / "archive"
paper.SLEEVES.write_text(json.dumps({"cand2": {"start_cash": 90000.0, "start": "2026-11-16T11:00:00+00:00", "model": "x"}}))
CLOCK = [datetime(2026, 11, 30, 9, 0, 5, tzinfo=ET)]
paper._now = lambda: CLOCK[0]
paper.now_iso = lambda: CLOCK[0].astimezone(timezone.utc).isoformat(timespec="seconds")


class GW:
    def __init__(self):
        self.execs, self.open, self.placed = [], [], []

    def executions(self, days=7):
        return list(self.execs)

    def orders(self):
        return [dict(o) for o in self.open]

    def quotes(self, syms, mark=False):
        return [{"symbol": s, "last": 100.0, "bid": 99.9, "ask": 100.1, "close": 100.0} for s in syms]

    def place(self, symbol, action, quantity, order_type, limit=None, aux=None, tif="DAY", ref=None, **f):
        self.placed.append({"symbol": symbol, "action": action, "quantity": quantity, "order_type": order_type, "ref": ref,
                            "tif": tif, **f})
        self.open.append({"ref": ref, "symbol": symbol, "action": action, "quantity": quantity, "order_type": order_type,
                          "aux": aux, "limit": limit, "tif": tif, "status": "Submitted", "remaining": quantity, "filled": 0})
        return {"status": "Submitted", "messages": []}

    def cancel(self, ref=None):
        self.open = [o for o in self.open if o["ref"] != ref]
        return {"status": "Cancelled"}


def world(gw, oh):
    w = trader.PaperWorld.__new__(trader.PaperWorld)
    w.gw, w.sleeve, w.paper, w.dry_run, w.log = gw, "cand2", paper, False, None
    w.MAX_GROSS, w.SHOCK_CAP, w.TEXT, w.OUTSIDE_HOURS = None, None, "B", oh
    return w


gw = GW()
n = world(gw, False).act({"place": [L(outside_hours=True)], "cancel": []})
check("act: a sleeve without the switch has the order refused with a note, nothing sent",
      gw.placed == [] and any("outside_hours is not part of this sleeve's order form" in x for x in n), n)
gw = GW()
n = world(gw, True).act({"place": [L(outside_hours=True), L(symbol="Y")], "cancel": []})
check("act: with the switch the LMT goes with outsideRth True, the plain one without",
      len(gw.placed) == 2 and gw.placed[0].get("outsideRth") is True and "outsideRth" not in gw.placed[1], (gw.placed, n))
rows = [r for r in paper.read(paper.ORDERS) if r.get("action")]
check("the ledger row records outsideRth in its fields", rows[0]["fields"].get("outsideRth") is True
      and not rows[1]["fields"].get("outsideRth"), rows)
w = world(gw, True)
w.data = __import__("types").SimpleNamespace(dates=["20261127"], ix={})
st = w.state(1, {}, live={"X": 100.0, "Y": 100.0})
marked = {o["ref"]: o.get("outside_hours") for o in st["orders"]}
check("the state marks the outside_hours order, not the other", marked.get(gw.placed[0]["ref"]) is True
      and not marked.get(gw.placed[1]["ref"]), st["orders"])
olines = {l.split()[0]: l for l in trader.render_account(st, {}, "H", None, None).splitlines() if l.startswith("  tt-")}
check("the open-orders line says outside_hours after the status, on that order only",
      olines[gw.placed[0]["ref"]].endswith(" working outside_hours") and "outside_hours" not in olines[gw.placed[1]["ref"]],
      olines)
n = world(GW(), True).act({"place": [L(type="STP", stop=110.0, outside_hours=True)], "cancel": []})
check("act: a STP marked outside_hours is refused by clean_order's words", any("LMT orders only" in x for x in n), n)

# ======================================================================================== pre-market (B)
utc = lambda d, hm: datetime.combine(d, datetime.strptime(hm, "%H:%M").time(), tzinfo=ET).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
MON = date(2026, 11, 30)
R = {"NVDA": {"symbol": "NVDA", "last": 136.27, "last_time": utc(MON, "08:47"), "close": 125.53, "mark": 136.4},
     "AMD": {"symbol": "AMD", "last": 444.19, "last_time": utc(MON, "08:47"), "close": 424.0},
     "WSM": {"symbol": "WSM", "last": 180.0, "last_time": utc(FRI, "12:59"), "close": 180.0},
     "AXTI": {"symbol": "AXTI", "error": "200 no security"},
     "SPY": {"symbol": "SPY", "last": 735.0, "last_time": utc(MON, "08:46"), "close": 717.8},
     "QQQ": {"symbol": "QQQ", "last": 650.0, "last_time": utc(MON, "08:45"), "close": 630.0},
     "SMH": {"symbol": "SMH", "last": 400.0, "last_time": utc(FRI, "12:59"), "close": 400.0},
     premarket.fut_key("ES"): {"symbol": "ES", "last": 7000.0, "last_time": utc(MON, "08:50"), "close": 6830.0, "contract": "202612"},
     premarket.fut_key("NQ"): {"symbol": "NQ", "last": 25000.0, "last_time": utc(MON, "08:50"), "close": 24130.0, "contract": "202612"}}
check("trade_today: from 20:00 ET the day before to 09:30 today (7 Dec); Friday's, an error or a 09:30 trade is none",
      premarket.trade_today(R["NVDA"], MON)[0] == 136.27 and premarket.trade_today(R["WSM"], MON) is None
      and premarket.trade_today(R["AXTI"], MON) is None
      and premarket.trade_today({"last": 1.0, "last_time": utc(MON, "03:59")}, MON) is not None   # 04:00 until 7 Dec
      and premarket.trade_today({"last": 1.0, "last_time": utc(MON, "09:30")}, MON) is None
      and premarket.trade_today({"last": 1.0, "last_time": utc(MON, "04:00")}, MON) is not None
      and premarket.trade_today({"last": 1.0, "last_time": utc(FRI, "08:30")}, MON) is None)   # an earlier day's
pos = [{"symbol": "NVDA", "quantity": 100, "ref": 125.53}, {"symbol": "AMD", "quantity": -10, "ref": 424.0},
       {"symbol": "WSM", "quantity": 20, "ref": 180.0}]
cash = 10000.0
vclose = cash + 100 * 125.53 - 10 * 424.0 + 20 * 180.0
txt, rec = premarket.block(pos, cash, vclose, R, MON)
want_v = cash + 100 * 136.27 - 10 * 444.19 + 20 * 180.0
check("block: each price with its time and change, a name with no trade says so, the value at those prices",
      txt == (premarket.BLOCK_HEAD + "NVDA 136.27 at 08:47, +8.6%; AMD 444.19 at 08:47, +4.8%; WSM no pre-market trade. "
              + premarket.VALUE.format(value=f"${round(want_v, -2):,.0f}", pct=f"{100 * (want_v / vclose - 1):+.1f}%")
              + premarket.NONE_ONE) and rec["no_trade"] == 1 and rec["names"]["NVDA"]["mark"] == 136.4, (txt, rec))
txt2, _ = premarket.block([{"symbol": "NVDA", "quantity": 1, "ref": 125.53}], 0.0, 125.53, R, MON)
check("block: every name traded ends with a full stop, no count", txt2.endswith("from its value at the last close)."), txt2)
check("block: nothing held, no block", premarket.block([], 1.0, 1.0, R, MON) == ("", {}))
il, irec = premarket.index_line(R, MON)
check("index_line: SPY and QQQ with their own trade times, SMH (no trade today) left out, ES and NQ from their prior close",
      il == ("Before the open (delayed): SPY +2.4% from the last close (last trade 08:46 ET); QQQ +3.2% from the last close "
             "(last trade 08:45 ET); S&P 500 futures (ES) +2.5% (last trade 08:50 ET) and Nasdaq 100 futures (NQ) +3.6% "
             "(last trade 08:50 ET) from their prior close as IBKR reports it.") and "SMH" not in irec, il)
check("index_line: no data, no line", premarket.index_line({}, MON) == ("", {}))
for d, m in ((FRI, "202612"), (date(2026, 12, 9), "202612"), (date(2026, 12, 10), "202703"), (date(2027, 3, 11), "202706"),
             (date(2027, 12, 31), "202803")):
    check(f"front_month({d}) = {m}", premarket.front_month(d) == m, premarket.front_month(d))


class QGW:                                    # premarket.fetch: chunks, the futures by contract dict, a failed chunk
    def __init__(self, fail_at=None):
        self.calls, self.fail_at = [], fail_at

    def quotes(self, syms, mark=False):
        self.calls.append((list(syms), mark))
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise RuntimeError("1100 lost")
        return [{"symbol": s["symbol"] if isinstance(s, dict) else s, "last": 1.0} for s in syms]


q = QGW()
got = premarket.fetch(q, [f"S{i:03d}" for i in range(170)], MON)
check("fetch: 170 names in chunks of 80 as plain snapshots (no mark), then ES and NQ by contract dict", [len(c) for c, _ in q.calls] == [80, 80, 10, 2]
      and not any(m for _, m in q.calls) and q.calls[-1][0][0]["secType"] == "FUT" and q.calls[-1][0][0]["lastTradeDateOrContractMonth"] == "202612"
      and got[premarket.fut_key("ES")]["contract"] == "202612" and len(got) == 172, [len(c) for c, _ in q.calls])
q = QGW(fail_at=2)
got = premarket.fetch(q, [f"S{i:03d}" for i in range(170)], MON)
check("fetch: a failed chunk marks its names with the error and the rest still come", sum(1 for r in got.values() if r.get("error")) == 80
      and got["S000"]["last"] == 1.0 and got[premarket.fut_key("ES")]["last"] == 1.0)


class W:                                      # trader.account_text with the block: a world stub
    MAX_GROSS = SHOCK_CAP = ACCOUNT = OWN_LIMIT = None
    RANGE_LINE, TEXT = False, "B"

    def __init__(self, pm):
        self.PREMARKET = pm

    def state(self, d, feats, live=None):
        return {"value": vclose, "cash": cash, "gross": 1.0, "net": 0.5, "beta_net": 0.5, "orders": [], "events": [],
                "positions": [{"symbol": p["symbol"], "quantity": p["quantity"], "avg_cost": p["ref"], "close": p["ref"],
                               "unrealized": 0.0, "days": 1} for p in pos]}


data = __import__("types").SimpleNamespace(iso=lambda d: "2026-11-30")
t_on, st_on = trader.account_text(W({"rows": R, "today": MON}), data, 1, {}, header=pre)
t_off, st_off = trader.account_text(W(None), data, 1, {}, header=pre)
check("account_text: the block right after the positions, in the record too; without PREMARKET, the text as before",
      txt in t_on and t_on.replace("\n" + txt, "") == t_off and st_on.get("premarket", {}).get("no_trade") == 1
      and "premarket" not in st_off, t_on[-600:])

# ======================================================================================== the Claude route and switches
env = dict(os.environ, TRADER_SUBMIT_FILE=str(TMP / "s.json"), TRADER_LOG_FILE=str(TMP / "l.jsonl"), TRADER_TEXT="B")
prog = "import mcp_server, json; print(json.dumps(mcp_server.SUBMIT_DESC['B']))"
d0 = json.loads(subprocess.run([sys.executable, "-B", "-c", prog], cwd=ROOT, env={**env, "TRADER_OUTSIDE_HOURS": "0"},
                               capture_output=True, text=True, encoding="utf-8").stdout.strip().splitlines()[-1])
d1 = json.loads(subprocess.run([sys.executable, "-B", "-c", prog], cwd=ROOT, env={**env, "TRADER_OUTSIDE_HOURS": "1"},
                               capture_output=True, text=True, encoding="utf-8").stdout.strip().splitlines()[-1])
check("mcp_server: without TRADER_OUTSIDE_HOURS the submit description as before; with it the field and its words",
      "outside_hours" not in d0 and "outside_hours true|false}" in d1 and tools.OUTSIDE_DESC in d1
      and d1.replace(", outside_hours true|false", "").replace(" " + tools.OUTSIDE_DESC, "") == d0, (d0[-200:], d1[-300:]))
src = (ROOT / "agent.py").read_text(encoding="utf-8")
check("agent.claude_look passes TRADER_OUTSIDE_HOURS to the tool server", 'TRADER_OUTSIDE_HOURS="1" if outside_hours else "0"' in src
      and '"TRADER_OUTSIDE_HOURS")}}}}' in src)
check("switch_bad: a switch that is not true or false is named", any("premarket" in x for x in live.switch_bad({**B, "premarket": "yes"}))
      and not live.switch_bad(ON))
check("the switches: off by default, text-B only, the Claude sleeves included", not live.outside_hours_of(B)
      and live.premarket_of({**ON, "model": "claude-fable-5-2"}) and not live.premarket_of(A) and live.system_block_of(B) is None)


# ======================================================================================== the review's findings (26 Nov)
q = QGW()
got = premarket.fetch(q, ["ES", "NQ", "AAPL"], MON)
check("review: a held stock named ES (Eversource) keeps its own quote; the futures sit under fut:ES and fut:NQ",
      set(got) == {"ES", "NQ", "AAPL", "fut:ES", "fut:NQ"} and q.calls[0][0] == ["AAPL", "ES", "NQ"]
      and q.calls[1][0][0]["secType"] == "FUT", sorted(got))
R2 = {**R, "ES": {"symbol": "ES", "last": 95.0, "last_time": utc(MON, "08:40"), "close": 94.0}}
t2, r2 = premarket.block([{"symbol": "ES", "quantity": 10, "ref": 94.0}], 0.0, 940.0, R2, MON)
check("review: the ES stock's block line is from its own quote (+1.1%), not the future's", "ES 95.00 at 08:40, +1.1%" in t2, t2)
check("review: status: an errored, timed-out or timeless quote is unknown; a trade before 20:00 ET the day before is none",
      premarket.status(R["AXTI"], MON) == ("unknown",) and premarket.status({"last": 1.0, "timed_out": True}, MON) == ("unknown",)
      and premarket.status({"mark": 5.0}, MON) == ("unknown",) and premarket.status(R["WSM"], MON) == ("none",)
      and premarket.status(R["NVDA"], MON)[0] == "trade")
t3, r3 = premarket.block([{"symbol": "NVDA", "quantity": 1, "ref": 125.53}, {"symbol": "AXTI", "quantity": 5, "ref": 10.0}],
                         0.0, 175.53, R, MON)
check("review: an unread quote prints 'no pre-market quote', never 'no pre-market trade', and counts as no price here",
      "AXTI no pre-market quote" in t3 and "AXTI no pre-market trade" not in t3 and t3.endswith(premarket.NONE_ONE)
      and r3["unknown"] == 1, t3)
t4, r4 = premarket.block([{"symbol": "AXTI", "quantity": 5, "ref": 10.0}, {"symbol": "ZZZ", "quantity": 1, "ref": 1.0}],
                         0.0, 51.0, {"AXTI": {"error": "1100"}}, MON)
check("review: when no held name's quote could be read (a failed fetch), no block at all", t4 == "" and r4.get("unavailable"), t4)
t5, _ = premarket.block([{"symbol": "NVDA", "quantity": 1, "ref": 120.0, "at_cost": True}], 0.0, 120.0, R, MON)
check("review: a position the table shows at cost gets its price and time, no change 'from the last close'",
      "NVDA 136.27 at 08:47." in t5 and "%" not in t5.split("At these prices")[0], t5)
SL = {"x": {**B, "outside_hours": True}, "y": B}
check("review: guard_window: 04:00-20:00 (17:00 on a half day) when a sleeve has outside_hours, else the session; never on a "
      "holiday", live.guard_window(at(MON, "04:00:00"), SL) and live.guard_window(at(MON, "19:59:00"), SL)
      and not live.guard_window(at(MON, "20:00:00"), SL) and not live.guard_window(at(MON, "03:59:00"), SL)
      and live.guard_window(at(FRI, "16:59:00"), SL) and not live.guard_window(at(FRI, "17:00:00"), SL)
      and not live.guard_window(at(MON, "09:29:00"), {"y": B}) and live.guard_window(at(MON, "09:30:00"), {"y": B})
      and not live.guard_window(at(date(2026, 11, 26), "10:00:00"), SL))
src_live = (ROOT / "live.py").read_text(encoding="utf-8")
check("review: the guard and the in-look check both use guard_window", src_live.count("not guard_window(now)") == 2)
# the blocker: the Claude sleeve's placing world is a fresh PaperWorld(gw, name, data)
paper.SLEEVES.write_text(json.dumps({"cand2": {**ON, "model": "claude-fable-5-2"}}))
gw = GW()
pw = trader.PaperWorld(gw, "cand2", __import__("types").SimpleNamespace(dates=[], ix={}))
pw.dry_run, pw.log = False, None
n = pw.act({"place": [L(symbol="Z", outside_hours=True)], "cancel": []})
check("review (blocker): a world built as live.py builds the Claude sleeve's placing world carries the switch and sends outsideRth",
      pw.OUTSIDE_HOURS is True and len(gw.placed) == 1 and gw.placed[0].get("outsideRth") is True
      and not any("not part of this sleeve" in x for x in n), (pw.OUTSIDE_HOURS, gw.placed, n))
paper.SLEEVES.write_text(json.dumps({"cand2": {**B, "model": "claude-fable-5-2"}}))
gw = GW()
pw = trader.PaperWorld(gw, "cand2", __import__("types").SimpleNamespace(dates=[], ix={}))
n = pw.act({"place": [L(symbol="Z", outside_hours=True)], "cancel": []})
check("review (blocker): without the switch the same world refuses it", pw.OUTSIDE_HOURS is False and gw.placed == []
      and any("not part of this sleeve" in x for x in n), n)
check("review (blocker): live.py's Claude placing block sets the look-start switch",
      "world.OUTSIDE_HOURS = outside_hours_of(meta)    # the look-start switch" in src_live)
import checks  # noqa: E402
check("review: check_orders' what-if carries outsideRth as submit does", checks.whatif_args(o1).get("outsideRth") is True
      and "outsideRth" not in checks.whatif_args(o3))
check("review: switch_bad names an unknown system_block and the Week 8 switches with the right words",
      any("system_block 'nope' is not used" in x for x in live.switch_bad({**B, "system_block": "nope"}))
      and any("only true, on a text-B sleeve" in x for x in live.switch_bad({**B, "premarket": "yes"}))
      and not live.switch_bad({**{k: v for k, v in ON.items() if k not in ("forced_mode", "final_line")}, "model": "claude-fable-5-2"}))
check("review: sleeve_header never raises; an anchor that is not there leaves the line as it is",
      live.sleeve_header("Date: x. Something else.", ON, at(MON, "09:00:05"), MON, False) == "Date: x. Something else."
      and live.sleeve_header("Date: x.", ON, at(FRI, "12:30:05"), FRI, True) == "Date: x.")
check("review: the look's header is built from the constants sleeve_header replaces",
      "{trader.DELAYED} Orders you submit now work immediately." in src_live and 'Before the open. {trader.PREOPEN}' in src_live)
check("review: the scheduled slot reaches the look (loop sets _SLOT, _look reads it) and decides the last look",
      '_SLOT["slot"] = dtime(h, m)' in src_live and 'slot = _SLOT.pop("slot", None)' in src_live
      and "def _look(dry_run=False, only=None):" in src_live and "run_job(name, look, False, qs, True)" in src_live
      and "sleeve_header(header, meta, at_slot, today, session)" in src_live
      and "is_last_look(at_slot, cadence_of(meta), today)" in src_live)
check("review: the index line goes first in the goal block, so it follows the date line; the record keeps its rows",
      'goal = iline + "\\n" + goal' in src_live and 'st["premarket_index"] = irec' in src_live
      and trader.live_user("DATE\nREST", "INDEX\nGOAL").endswith("DATE\nINDEX\nGOAL\nREST"))
check("review: the look record carries the five switches", all(f'"{k}": ' in src_live for k in
                                                              ("outside_hours", "premarket", "last_look_line", "weekend_step", "system_block")))


# ======================================================================================== place_failed (29 Nov)
class GatewayError(Exception):
    pass


BROKEN = "1100: Connectivity between IBKR and Trader Workstation has been lost."


class QuoteFailGW(GW):                          # Fri 27 Nov: the drop hit act's quote read, after its cancels
    def quotes(self, syms, mark=False):
        raise GatewayError(BROKEN)


class AppendFailsAt:                            # a desk fault part way: the k-th order goes to the broker, then its row's
    def __init__(self, k):                      # append raises (the 23 Nov Errno 22), as paper.place can only raise
        self.k, self.n = k, 0

    def __getattr__(self, a):
        return getattr(paper, a)

    def place(self, gw, sleeve, symbol, action, quantity, *a, **kw):
        self.n += 1
        if self.n == self.k:
            gw.place(symbol, action, quantity, "MKT")
            raise OSError(22, "Invalid argument (test)")
        return paper.place(gw, sleeve, symbol, action, quantity, *a, **kw)


def pworld(gw, p=None):
    w = world(gw, True)
    if p is not None:
        w.paper = p
    return w


def run_act(w, call):
    mark = paper.now_iso()
    try:
        w.act(call)
        return mark, None
    except Exception as e:                      # noqa: BLE001
        return mark, e


logged = []
live.log = lambda m: logged.append(m)
live.PF_FILE = TMP / "place_failed.json"
SL = "cand2"
LOOK = datetime(2026, 11, 30, 11, 0, 0, tzinfo=ET)
paper.NOTES.write_text("{}")
# 1. the link at the quote read: nothing tried; the desk's own refusal is left out; the cancels as they went
CLOCK[0] = datetime(2026, 11, 30, 10, 0, 0, tzinfo=ET)
gw0 = QuoteFailGW()
paper.place(gw0, SL, "OLD", "BUY", 7, "STP", None, 50.0, "GTC")         # an order of the sleeve's, still working
old = [r for r in paper.read(paper.ORDERS) if r.get("symbol") == "OLD"][-1]["ref"]
CLOCK[0] = datetime(2026, 11, 30, 11, 5, 0, tzinfo=ET)
call1 = {"place": [{"symbol": "aaa", "action": "buy", "quantity": 10, "type": "MKT"},
                   {"symbol": "BBB", "action": "SELL", "quantity": 5, "type": "STP", "stop": 72.5, "tif": "GTC",
                    "close_only": True},
                   {"symbol": "ZZZ", "action": "BUY", "quantity": 1, "type": "MKT", "outside_hours": True},   # the desk refuses it
                   {"symbol": "CCC", "action": "BUY", "quantity": 3, "type": "LMT", "limit": 12.34, "tif": "DAY",
                    "outside_hours": "true"}],
         "cancel": [old, "tt-other-0123456789"]}
w1 = pworld(gw0)
mark1, e1 = run_act(w1, call1)
pf1 = live.place_failed(SL, call1, mark1, LOOK, e1, w1.act_stage, live.act_info(w1))
check("place_failed: act re-raises the quote read's error unchanged, at stage 'quotes', with the cancel's and the refusal's "
      "notes kept", isinstance(e1, GatewayError) and str(e1) == BROKEN and w1.act_stage == "quotes"
      and any("tt-other-0123456789" in x and "is not an order of this sleeve" in x for x in w1.act_notes)
      and any("outside_hours applies to LMT orders only" in x for x in w1.act_notes) and w1.act_refused == {2}, (w1.act_stage, w1.act_notes))
check("place_failed: act's notes gathered before the raise go to the next look (notes.json)",
      any("is not an order of this sleeve" in x for x in json.loads(paper.NOTES.read_text()).get(SL, [])))
check("place_failed: act's paper is its own again after the raise", w1.paper is paper)
want1 = live.PF_NONE.format(when="Mon 30 Nov 11:00 ET",
                            orders="BUY 10 AAA MKT; SELL 5 BBB STP 72.50 GTC close_only; BUY 3 CCC LMT 12.34 DAY outside_hours")
check("place_failed: the link -> the 'none of these was placed' line, each order as written; the desk's refusal, the reached "
      "cancel and the ordinary refusal get no line", pf1["lines"] == [want1] and pf1["link"] is True and pf1["sent"] == 0
      and pf1["refused_by_desk"] == 1 and not pf1["cancels_not_reached"] and not pf1["cancels_unconfirmed"]
      and pf1["decided"] == 4 and pf1["error"] == "GatewayError: " + BROKEN and pf1["stage"] == "quotes", pf1)
# 2. a desk fault part way: two sent, the third went and its row's append raised, two never tried
CLOCK[0] = datetime(2026, 11, 30, 11, 35, 0, tzinfo=ET)
gw2 = GW()
call2 = {"place": [{"symbol": s, "action": "BUY", "quantity": 1, "type": "MKT"} for s in ("P1", "P2", "P3", "P4", "P5")],
         "cancel": []}
w2 = pworld(gw2, AppendFailsAt(3))
mark2, e2 = run_act(w2, call2)
pf2 = live.place_failed(SL, call2, mark2, datetime(2026, 11, 30, 11, 30, tzinfo=ET), e2, w2.act_stage, live.act_info(w2))
want2 = (live.PF_DESK_HEAD.format(when="Mon 30 Nov 11:30 ET") + " " + live.PF_PART.format(orders="BUY 1 P4 MKT; BUY 1 P5 MKT")
         + " " + live.PF_DESK_MAY.format(orders="BUY 1 P3 MKT") + " " + live.PF_DESK_TAIL)
check("place_failed: a desk fault part way -> form B, shown; two sent, the one in flight 'may not have been sent', the two "
      "after it not sent; no note to lose", isinstance(e2, OSError) and len(gw2.placed) == 3 and pf2["sent"] == 2
      and pf2["link"] is False and pf2["lines"] == [want2] and pf2["form"] == "B" and pf2["notes_lost"] is False
      and pf2["stage"] == "placing", pf2)
# 2b. the book read with marks raises (a torn ledger line): still no order tried
class BookFailsAt2:
    def __init__(self):
        self.n = 0

    def __getattr__(self, a):
        return getattr(paper, a)

    def book(self, *a, **kw):
        self.n += 1
        if self.n == 2:
            raise ValueError("torn fills line (test)")
        return paper.book(*a, **kw)


CLOCK[0] = datetime(2026, 11, 30, 11, 40, 0, tzinfo=ET)
gwb = GW()
callb = {"place": [{"symbol": "Q1", "action": "BUY", "quantity": 1, "type": "MKT"}, {"symbol": "Q2", "action": "BUY", "quantity": 2,
                                                                                      "type": "MKT"}], "cancel": []}
wb = pworld(gwb, BookFailsAt2())
markb, eb = run_act(wb, callb)
pfb = live.place_failed(SL, callb, markb, LOOK, eb, wb.act_stage, live.act_info(wb))
check("place_failed: a raise at the book read is stage 'book': nothing tried, every order not sent (form A, shown)",
      isinstance(eb, ValueError) and wb.act_stage == "book" and gwb.placed == [] and pfb["not_sent"] == ["BUY 1 Q1 MKT", "BUY 2 Q2 MKT"]
      and pfb["form"] == "A" and pfb["lines"] == [live.PF_DESK_NONE.format(when="Mon 30 Nov 11:00 ET",
                                                                           orders="BUY 1 Q1 MKT; BUY 2 Q2 MKT")], pfb)


class NotesFail:                                # every order handled, then the notes.json write raises (both tries)
    def __getattr__(self, a):
        return getattr(paper, a)

    def add_notes(self, *a, **kw):
        raise OSError(22, "notes.json mapped (test)")


CLOCK[0] = datetime(2026, 11, 30, 11, 42, 0, tzinfo=ET)
gwn = GW()
wn = pworld(gwn, NotesFail())
markn, en = run_act(wn, {"place": [{"symbol": "N1", "action": "BUY", "quantity": 1, "type": "MKT"}], "cancel": []})
pfn = live.place_failed(SL, {"place": [{"symbol": "N1", "action": "BUY", "quantity": 1, "type": "MKT"}], "cancel": []}, markn, LOOK,
                        en, wn.act_stage, live.act_info(wn))
check("place_failed: the notes write failed on both tries after every order was handled -> form C, with no list (the order "
      "sent)", isinstance(en, OSError) and wn.act_stage == "notes" and len(gwn.placed) == 1 and pfn["sent"] == 1
      and not pfn["not_sent"] and not pfn["may_not"] and pfn["notes_lost"] is True and pfn["form"] == "C"
      and pfn["lines"] == [live.PF_DESK_NOTES.format(when="Mon 30 Nov 11:00 ET") + " " + live.PF_DESK_TAIL], pfn)


class NotesFailOnce:                            # the first notes.json write raises; the wrapper's retry works
    def __init__(self):
        self.n = 0

    def __getattr__(self, a):
        return getattr(paper, a)

    def add_notes(self, *a, **kw):
        self.n += 1
        if self.n == 1:
            raise OSError(22, "notes.json mapped once (test)")
        return paper.add_notes(*a, **kw)


class AppendFailsAtNotesFail(AppendFailsAt):    # the k-th order's row append raises, and so does every notes.json write
    def add_notes(self, *a, **kw):
        raise OSError(22, "notes.json mapped (test)")


CLOCK[0] = datetime(2026, 11, 30, 11, 43, 0, tzinfo=ET)
paper.NOTES.write_text("{}")
wn1 = pworld(GW(), NotesFailOnce())
calln1 = {"place": [{"symbol": "N2", "action": "BUY", "quantity": 1, "type": "MKT"}], "cancel": []}
markn1, en1 = run_act(wn1, calln1)
pfn1 = live.place_failed(SL, calln1, markn1, LOOK, en1, wn1.act_stage, live.act_info(wn1))
check("place_failed: the notes write failed once and the wrapper's retry wrote them -> nothing lost, no line",
      isinstance(en1, OSError) and wn1.act_stage == "notes" and wn1.paper.n == 2 and pfn1["notes_lost"] is False
      and pfn1["form"] is None and pfn1["lines"] == [] and json.loads(paper.NOTES.read_text()).get(SL), pfn1)
CLOCK[0] = datetime(2026, 11, 30, 11, 44, 0, tzinfo=ET)
call2r = {"place": [{"symbol": "R1", "action": "BUY", "quantity": 1, "type": "MKT"},
                    {"symbol": "R2", "action": "BUY", "quantity": 1, "type": "MKT", "outside_hours": True},   # the desk refuses it
                    {"symbol": "R3", "action": "BUY", "quantity": 1, "type": "MKT"}], "cancel": []}
want2r = (live.PF_DESK_HEAD.format(when="Mon 30 Nov 11:00 ET") + " " + live.PF_DESK_MAY.format(orders="BUY 1 R3 MKT"))
paper.NOTES.write_text("{}")
w2k = pworld(GW(), AppendFailsAt(2))
mark2k, e2k = run_act(w2k, call2r)
pf2k = live.place_failed(SL, call2r, mark2k, LOOK, e2k, w2k.act_stage, live.act_info(w2k))
check("place_failed: a raise in the placing keeps act's notes up to it (the desk's refusal) for the next look -> form B "
      "without the lost-notes sentence", isinstance(e2k, OSError) and w2k.act_stage == "placing" and w2k.act_refused == {1}
      and pf2k["notes_lost"] is False and pf2k["refused_by_desk"] == 1
      and any("outside_hours applies to LMT orders only" in x for x in json.loads(paper.NOTES.read_text()).get(SL, []))
      and pf2k["lines"] == [want2r + " " + live.PF_DESK_TAIL], (pf2k, json.loads(paper.NOTES.read_text())))
paper.NOTES.write_text("{}")
w2l = pworld(GW(), AppendFailsAtNotesFail(2))
mark2l, e2l = run_act(w2l, call2r)
pf2l = live.place_failed(SL, call2r, mark2l, LOOK, e2l, w2l.act_stage, live.act_info(w2l))
check("place_failed: a raise in the placing whose notes the wrapper could not write either -> form B with the lost-notes "
      "sentence (the desk's refusal is shown nowhere else)", isinstance(e2l, OSError) and w2l.act_stage == "placing"
      and pf2l["notes_lost"] is True and json.loads(paper.NOTES.read_text()).get(SL) is None
      and pf2l["lines"] == [want2r + " " + live.PF_DESK_LOST + " " + live.PF_DESK_TAIL], pf2l)
CLOCK[0] = datetime(2026, 11, 30, 11, 46, 0, tzinfo=ET)
call1l = {"place": [{"symbol": "L1", "action": "BUY", "quantity": 2, "type": "MKT"},
                    {"symbol": "L2", "action": "BUY", "quantity": 1, "type": "MKT", "outside_hours": True}], "cancel": []}
w1l = pworld(QuoteFailGW(), NotesFail())
mark1l, e1l = run_act(w1l, call1l)
pf1l = live.place_failed(SL, call1l, mark1l, LOOK, e1l, w1l.act_stage, live.act_info(w1l))
check("place_failed: the link at the quote read with act's notes lost too -> the desk's refusal is listed as not placed "
      "(its note is shown nowhere)", isinstance(e1l, GatewayError) and w1l.act_stage == "quotes" and pf1l["notes_lost"] is True
      and pf1l["link"] is True and pf1l["refused_by_desk"] == 0 and pf1l["form"] == "link"
      and pf1l["lines"] == [live.PF_NONE.format(when="Mon 30 Nov 11:00 ET", orders="BUY 2 L1 MKT; BUY 1 L2 MKT outside_hours")], pf1l)


class PlaceErrorOn(GW):                         # a gw.place error (the row's error) for one symbol
    def place(self, symbol, *a, **k):
        if symbol == "E":
            raise ValueError("Bad quantity (test)")
        return super().place(symbol, *a, **k)


CLOCK[0] = datetime(2026, 11, 30, 11, 45, 0, tzinfo=ET)
gw15 = PlaceErrorOn()
call15 = {"place": [{"symbol": "A", "action": "BUY", "quantity": 1, "type": "MKT"},
                    {"symbol": "BAD", "action": "BUY", "quantity": 1, "type": "STP", "stop": 5, "outside_hours": True},
                    {"symbol": "E", "action": "BUY", "quantity": 1, "type": "MKT"},
                    {"symbol": "B", "action": "BUY", "quantity": 1, "type": "MKT"},
                    {"symbol": "C", "action": "BUY", "quantity": 1, "type": "MKT"},
                    {"symbol": "D", "action": "BUY", "quantity": 1, "type": "MKT"}], "cancel": []}
w15 = pworld(gw15, AppendFailsAt(4))
mark15, e15 = run_act(w15, call15)
pf15 = live.place_failed(SL, call15, mark15, LOOK, e15, w15.act_stage, live.act_info(w15))
check("place_failed: act's index bookkeeping with a refused item before a part-way raise (sent A, B; E's error row; C in "
      "flight; D never tried)", isinstance(e15, OSError) and [x["symbol"] for x in gw15.placed] == ["A", "B", "C"]
      and w15.act_order == [0, 2, 3, 4, 5] and w15.act_at == 4 and sorted(w15.act_rows) == [0, 2, 3]
      and w15.act_rows[2][-1].get("error") and pf15["sent"] == 2 and pf15["refused_by_desk"] == 1
      and pf15["not_sent"] == ["BUY 1 E MKT", "BUY 1 D MKT"] and pf15["may_not"] == ["BUY 1 C MKT"], pf15)
# 3. the sort on act's own records: every kind of row
t0 = "2026-11-30T17:00:00+00:00"
R = lambda **k: {"time": t0, "sleeve": SL, **k}
row = lambda **k: {"time": t0, "sleeve": SL, "action": "BUY", **k}
place3 = [{"symbol": s, "action": "BUY", "quantity": q, "type": "MKT"} for s, q in (("A", 1), ("B", 2), ("C", 3), ("D", 4), ("E", 5))]
place3 += [{"symbol": "F", "action": "BUY", "quantity": 6, "type": "MKT"}, "BUY 7 G MKT"]
act3 = {"refused": {5}, "order": [0, 1, 2, 3, 4], "at": 3,
        "rows": {0: [row(ref="r-a", result={"status": "PreSubmitted"})],
                 1: [row(ref="r-b", error="ValueError: Bad quantity 'x'")],
                 2: [row(ref="r-c", result={"status": "Unknown", "messages": ["No acknowledgement within 30s"]})]}}
pf3 = live.place_failed(SL, {"place": place3, "cancel": []}, t0, LOOK, OSError(22, "x"), "placing", act3, rows=[])
want3 = (live.PF_DESK_HEAD.format(when="Mon 30 Nov 11:00 ET") + " " + live.PF_PART.format(orders="BUY 2 B MKT; BUY 5 E MKT")
         + " " + live.PF_DESK_MAY.format(orders="BUY 3 C MKT; BUY 4 D MKT") + " " + live.PF_DESK_TAIL)
check("place_failed: an error row is not sent (every gw error is before placeOrder); Unknown and the order in flight may not "
      "have been; after it, never tried; a desk refusal and a non-object item get no line, and cost no other line",
      pf3["sent"] == 1 and pf3["lines"] == [want3] and pf3["form"] == "B" and pf3["refused_by_desk"] == 2
      and "sort_failed" not in pf3, pf3)
act3b = {"refused": set(), "order": [0, 1, 2, 3], "at": None,
         "rows": {0: [row(ref="r-n", result={"status": None, "messages": ["201: refused"]})],
                  1: [row(ref="r-x", result={"status": "ApiCancelled", "messages": ["10328: Connection lost"]})],
                  2: [row(ref="r-h", held={"after": {}}, close_only=True)],
                  3: [row(ref="r-p", result={"status": "PendingSubmit", "messages": ["No acknowledgement within 30s; call find"]})]}}
pf3b = live.place_failed(SL, {"place": place3[:4], "cancel": []}, t0, LOOK, OSError(22, "x"), "after placing", act3b, rows=[])
check("place_failed: IBKR's refusals (status None, ApiCancelled) are counted, a held exit is sent, an unacknowledged "
      "PendingSubmit may not have been sent; at 'after placing' (notes written) no order line",
      pf3b["refused_by_ibkr"] == 2 and pf3b["sent"] == 1 and pf3b["may_not"] == ["BUY 4 D MKT"] and not pf3b["not_sent"]
      and pf3b["lines"] == [] and pf3b["form"] is None, pf3b)
pf3b2 = live.place_failed(SL, {"place": place3[:4], "cancel": []}, t0, LOOK, OSError(22, "x"), "placing", act3b, rows=[])
pf3b3 = live.place_failed(SL, {"place": place3[:4], "cancel": []}, t0, LOOK, OSError(22, "x"), "placing",
                          dict(act3b, notes=2, notes_added=False), rows=[])
check("place_failed: the same rows at the placing, every order taken up (each has a row): not 'part way' (the Researcher, "
      "30 Nov): no line with act's notes kept; with them lost, form C with the unacknowledged one listed",
      pf3b2["lines"] == [] and pf3b2["form"] is None and pf3b2["may_not"] == ["BUY 4 D MKT"]
      and pf3b3["form"] == "C" and pf3b3["lines"] == [live.PF_DESK_NOTES.format(when="Mon 30 Nov 11:00 ET") + " "
                                                      + live.PF_DESK_MAY.format(orders="BUY 4 D MKT") + " " + live.PF_DESK_TAIL],
      (pf3b2, pf3b3))
pf3c = live.place_failed(SL, {"place": place3[:2], "cancel": []}, t0, LOOK, OSError(22, "x"), "placing",
                         {"refused": set(), "order": [0, 1], "at": 0, "rows": {}}, rows=[])
check("place_failed: none sent and one may not have been -> form B, never form A's 'before any was sent'",
      pf3c["lines"] == [live.PF_DESK_HEAD.format(when="Mon 30 Nov 11:00 ET") + " " + live.PF_PART.format(orders="BUY 2 B MKT")
                        + " " + live.PF_DESK_MAY.format(orders="BUY 1 A MKT") + " " + live.PF_DESK_TAIL], pf3c)
pf3d = live.place_failed(SL, {"place": place3[:3], "cancel": []}, t0, LOOK, OSError(22, "x"), "placing",
                         {"refused": set(), "order": [0, 1, 2], "at": None,
                          "rows": {0: [row(ref="r-s", result={"status": "Submitted"})], 1: [row(ref="r-e2", error="ValueError: x")],
                                   2: [row(ref="r-q", result={"status": "ApiPending"})]}}, rows=[])
check("place_failed: one sent, one not, one unacknowledged (ApiPending with no message), every order with its row: sorted "
      "into both lists, and no line while act's notes are kept (not 'part way')",
      pf3d["lines"] == [] and pf3d["form"] is None and pf3d["not_sent"] == ["BUY 2 B MKT"] and pf3d["may_not"] == ["BUY 3 C MKT"],
      pf3d)
pf3e = live.place_failed(SL, {"place": place3[:2], "cancel": []}, t0, LOOK, OSError(22, "x"), "placing",
                         {"refused": set(), "order": [0, 1], "at": None,
                          "rows": {0: [row(ref="r-s2", result={"status": "Submitted"})], 1: [row(ref="r-e3", error="ValueError: x")]}},
                         rows=[])
check("place_failed: one sent, one not sent (an error row), both taken up: no line while act's notes (with the error) are "
      "kept; never form A's 'none of these was placed' nor B's 'part way'",
      pf3e["lines"] == [] and pf3e["form"] is None and pf3e["not_sent"] == ["BUY 2 B MKT"], pf3e)
# the review of 30 Nov (wf_d6751a70): A errors or goes unacknowledged, B is sent, then a fault after B's row (act_at = B)
for kind, rowA, lst in (("error", row(ref="r-ea", error="GatewayError: x"), live.PF_PART.format(orders="BUY 1 A MKT")),
                        ("unacknowledged", row(ref="r-ua", result={"status": "Unknown", "messages": ["No acknowledgement within 30s"]}),
                         live.PF_DESK_MAY.format(orders="BUY 1 A MKT"))):
    actR = {"refused": set(), "order": [0, 1], "at": 1, "rows": {0: [rowA], 1: [row(ref="r-sb", result={"status": "Submitted"})]}}
    kept = live.place_failed(SL, {"place": place3[:2], "cancel": []}, t0, LOOK, OSError(22, "x"), "placing",
                             dict(actR, notes=2, notes_added=True), rows=[])
    lostR = live.place_failed(SL, {"place": place3[:2], "cancel": []}, t0, LOOK, OSError(22, "x"), "placing",
                              dict(actR, notes=2, notes_added=False), rows=[])
    noted = live.place_failed(SL, {"place": place3[:2], "cancel": []}, t0, LOOK, OSError(22, "x"), "notes",
                              dict(actR, notes=2, notes_added=False), rows=[])
    check(f"place_failed (review, 30 Nov): A {kind}, B sent, a fault after B's row: no 'part way'; kept notes -> no line, "
          "lost -> form C with A listed, as at the notes stage",
          kept["lines"] == [] and kept["form"] is None and lostR["form"] == "C" and lostR["lines"] == noted["lines"]
          == [live.PF_DESK_NOTES.format(when="Mon 30 Nov 11:00 ET") + " " + lst + " " + live.PF_DESK_TAIL], (kept, lostR, noted))
# cancels: each listed try is judged by its own row, in order; one line a ref from its furthest try
ordX = R(ref="tt-x", action="SELL", quantity=5, symbol="J", order_type="STP")
ordY = R(ref="tt-y", action="SELL", quantity=3, symbol="K", order_type="LMT")
cerr = R(cancel="tt-x", error="GatewayError: No reply from IB Gateway to the open orders request within 30s")
cok = lambda ref: R(cancel=ref, result={"status": "Cancelled"})
cmay = R(cancel="tt-x", result={"status": "PreSubmitted"})
def pfc(cancel, rows_, stage):
    return live.place_failed(SL, {"place": [], "cancel": cancel}, t0, LOOK, OSError(22, "x"), stage,
                             {"refused": set(), "order": [], "at": None, "rows": {}}, rows=[ordX, ordY] + rows_)
ca = pfc(["tt-x", "tt-x"], [cerr, cok("tt-x")], "book")
cb = pfc(["tt-x", "tt-y", "tt-x"], [cerr, cok("tt-y")], "cancels")
cc = pfc(["tt-x", "tt-x"], [cerr, cerr], "book")
cd = pfc(["tt-x", "tt-x"], [cmay], "cancels")
ce = pfc(["tt-x", "tt-y"], [], "cancels")
dX = " (SELL 5 J STP)"
check("place_failed cancels (review, 30 Nov): [X, X], the first try an error before cancelOrder and the second confirmed: "
      "no line; [X, Y, X] with the second X in flight: X's in-flight line, not 'did not reach'; both tries errors: one "
      "'did not reach' line; sent unconfirmed then in flight: the unconfirmed line; the first of [X, Y] in flight, Y never tried",
      ca["lines"] == [] and ca["cancels_not_reached"] == []
      and cb["lines"] == [live.PF_CANCEL_FLIGHT.format(ref="tt-x", order=dX)] and cb["cancels_in_flight"] == ["tt-x"]
      and cb["cancels_not_reached"] == []
      and cc["lines"] == [live.PF_CANCEL_NOT.format(ref="tt-x", order=dX)]
      and cd["lines"] == [live.PF_CANCEL_MAY.format(ref="tt-x", order=dX)] and cd["cancels_in_flight"] == []
      and ce["lines"] == [live.PF_CANCEL_FLIGHT.format(ref="tt-x", order=dX),
                          live.PF_CANCEL_NOT.format(ref="tt-y", order=" (SELL 3 K LMT)")], (ca, cb, cc, cd, ce))
sent1 = {0: [row(ref="r-s3", result={"status": "Submitted"})]}
pfB0 = live.place_failed(SL, {"place": place3[:1], "cancel": []}, t0, LOOK, OSError(22, "x"), "placing",
                         {"refused": set(), "order": [0], "at": None, "rows": sent1, "notes": 1, "notes_added": True}, rows=[])
pfB1 = live.place_failed(SL, {"place": place3[:1], "cancel": []}, t0, LOOK, OSError(22, "x"), "placing",
                         {"refused": set(), "order": [0], "at": None, "rows": sent1, "notes": 1, "notes_added": False}, rows=[])
check("place_failed: at the placing with both lists empty (every decided order handled): no line when act's notes were "
      "written; with them lost, form C's line (B's 'part way' would not be true)", pfB0["lines"] == [] and pfB0["form"] is None
      and pfB1["lines"] == [live.PF_DESK_NOTES.format(when="Mon 30 Nov 11:00 ET") + " " + live.PF_DESK_TAIL] and pfB1["form"] == "C",
      (pfB0, pfB1))
rows2 = {0: [row(ref="r-s4", result={"status": "Submitted"})], 1: [row(ref="r-e4", error="ValueError: x")]}
pfC = {k: live.place_failed(SL, {"place": pl, "cancel": []}, t0, LOOK, OSError(22, "x"), "notes",
                            {"refused": set(), "order": list(range(len(pl))), "at": None, "rows": rows2, "notes": n,
                             "notes_added": added}, rows=[])
       for k, pl, n, added in (("kept", place3[:2], 2, True), ("lost", place3[:2], 2, False), ("none", place3[:2], 0, False),
                               ("cancels only", [], 2, False))}
check("place_failed: form C only with notes to write, both tries failed and an order decided; its lists as form B's",
      pfC["kept"]["lines"] == [] and pfC["none"]["lines"] == [] and pfC["cancels only"]["lines"] == []
      and pfC["lost"]["lines"] == [live.PF_DESK_NOTES.format(when="Mon 30 Nov 11:00 ET") + " "
                                   + live.PF_PART.format(orders="BUY 2 B MKT") + " " + live.PF_DESK_TAIL]
      and pfC["lost"]["form"] == "C", pfC)
pfA = {added: live.place_failed(SL, {"place": place3[:2], "cancel": []}, t0, LOOK, OSError(22, "x"), "book",
                                {"refused": {1}, "order": [], "at": None, "rows": {}, "notes": 1, "notes_added": added}, rows=[])
       for added in (True, False)}
check("place_failed: form A leaves out the desk's refusal while its note is kept, and lists it as not placed once the note "
      "is lost", pfA[True]["lines"] == [live.PF_DESK_NONE.format(when="Mon 30 Nov 11:00 ET", orders="BUY 1 A MKT")]
      and pfA[True]["refused_by_desk"] == 1 and pfA[False]["refused_by_desk"] == 0
      and pfA[False]["lines"] == [live.PF_DESK_NONE.format(when="Mon 30 Nov 11:00 ET", orders="BUY 1 A MKT; BUY 2 B MKT")], pfA)
check("place_failed: the desk's words and the cancel lines as the Researcher wrote them (DESK_WORDS.md, 30 Nov)",
      live.PF_DESK_NOTES == ("At your last look ({when}) a fault in the trading desk's software came after it had handled every "
                             "order you decided, and the desk's own notes on that look were lost: if one of those orders was "
                             "refused, the refusal may not be shown below.")
      and live.PF_DESK_TAIL == ("Of the orders you decided at that look, one is working only if it is in your orders below, and "
                                "one has filled only if its fill is listed below.")
      and live.PF_CANCEL_NOT == ("Your cancel of {ref}{order} did not reach the broker. If that order is still working, it is in "
                                 "your orders below.")
      and live.PF_CANCEL_MAY == ("Your cancel of {ref}{order} was sent and not confirmed; it may not have reached the broker. If "
                                 "that order is still working, it is in your orders below.")
      and live.PF_CANCEL_FLIGHT == ("Your cancel of {ref}{order} may not have been sent. If that order is still working, it is in "
                                    "your orders below.")
      and live.PF_DESK_NONE == ("At your last look ({when}) a fault in the trading desk's software stopped your orders before any "
                                "was sent. None of these was placed, none is working and nothing filled from them: {orders}. "
                                "Your notes from that look were written before the fault.")
      and live.PF_DESK_HEAD == ("At your last look ({when}) a fault in the trading desk's software stopped the placing of your "
                                "orders part way.")
      and live.PF_PART == "These orders were not sent: {orders}." and live.PF_DESK_MAY == "These may not have been sent: {orders}."
      and live.PF_DESK_LOST == ("The desk's own notes on that look were lost: if an order you decided at that look was refused, "
                                "the refusal may not be shown below."))
pf3f = live.place_failed(SL, {"place": [place3[0], "BUY 7 G MKT"], "cancel": []}, t0, LOOK,
                         GatewayError("502: Couldn't connect to IB Gateway"), "connect", None, rows=[])
check("place_failed: act never ran (a failed connect), so a non-object item is listed as written; nothing else told it",
      pf3f["lines"] == [live.PF_NONE.format(when="Mon 30 Nov 11:00 ET", orders="BUY 1 A MKT; BUY 7 G MKT")], pf3f)
# cancels: every kind of row, and each cancelled order's size as the broker last took it
crows = [R(ref="tt-cand2-aaaaaaaaa1", symbol="X1", action="SELL", quantity=8, order_type="STP", time="2026-11-30T15:00:00+00:00"),
         R(ref="tt-cand2-aaaaaaaaa2", symbol="X2", action="BUY", quantity=4, order_type="TRAIL", time="2026-11-30T15:00:00+00:00"),
         R(ref="tt-cand2-aaaaaaaaa5", symbol="X5", action="SELL", quantity=300, order_type="STP", time="2026-11-30T15:00:00+00:00"),
         R(ref="tt-cand2-aaaaaaaaa6", symbol="X6", action="SELL", quantity=100, order_type="STP", held={"after": {}},
           time="2026-11-30T15:00:00+00:00"),
         R(modify="tt-cand2-aaaaaaaaa2", quantity=3, time="2026-11-30T15:30:00+00:00", result={"status": "Submitted", "modified": True}),
         R(modify="tt-cand2-aaaaaaaaa5", quantity=200, time="2026-11-30T15:30:00+00:00", result={"status": "Submitted", "modified": False}),
         R(release="tt-cand2-aaaaaaaaa6", quantity=60, time="2026-11-30T15:40:00+00:00"),
         R(release="tt-cand2-aaaaaaaaa6", quantity=60, time="2026-11-30T15:40:01+00:00", result={"status": "PreSubmitted"}),
         R(ref="tt-cand2-aaaaaaaaa8", symbol="X8", action="SELL", quantity=100, order_type="STP", held={"after": {}},
           time="2026-11-30T15:00:00+00:00"),
         R(release="tt-cand2-aaaaaaaaa8", quantity=60, time="2026-11-30T15:40:00+00:00"),
         R(release="tt-cand2-aaaaaaaaa8", quantity=60, time="2026-11-30T15:40:01+00:00", result={"status": None}),
         R(ref="tt-cand2-aaaaaaaaa9", symbol="X9", action="SELL", quantity=100, order_type="STP", held={"after": {}},
           time="2026-11-30T15:00:00+00:00"),
         R(release="tt-cand2-aaaaaaaaa9", quantity=60, time="2026-11-30T15:40:00+00:00"),
         R(release="tt-cand2-aaaaaaaaa9", quantity=60, time="2026-11-30T15:40:01+00:00", error="GatewayError: " + BROKEN),
         R(cancel="tt-cand2-aaaaaaaaa8", error="GatewayError: " + BROKEN),
         R(cancel="tt-cand2-aaaaaaaaa9", error="GatewayError: " + BROKEN),
         R(cancel="tt-cand2-aaaaaaaaa1", by="close_only", result={"status": "Cancelled"}),   # the desk's own, first
         R(cancel="tt-cand2-aaaaaaaaa1", error="GatewayError: " + BROKEN),
         R(cancel="tt-cand2-aaaaaaaaa2", result={"status": "PreSubmitted", "messages": ["Cancel not confirmed within 30s"]}),
         R(cancel="tt-cand2-aaaaaaaaa3", result={"status": "Cancelled"}),
         R(cancel="tt-cand2-aaaaaaaaa4", error="GatewayError: Ref 'tt-cand2-aaaaaaaaa4' is not an open order of client trader-training"),
         R(cancel="tt-cand2-aaaaaaaaa5", error="GatewayError: No reply from IB Gateway to the open orders request within 30s"),
         R(cancel="tt-cand2-aaaaaaaaa6", error="GatewayError: Ref 'tt-cand2-aaaaaaaaa6' matches 2 open orders; cancel by order_id"),
         R(cancel="tt-cand2-aaaaaaaaa7", result={"status": "Cancelled"}, time="2026-11-30T16:00:00+00:00")]     # before the mark
crefs = [f"tt-cand2-aaaaaaaaa{i}" for i in range(1, 10)]
pfc = live.place_failed(SL, {"place": [], "cancel": crefs}, t0, LOOK, GatewayError(BROKEN), "quotes", {"order": []}, rows=crows)
wantc = [live.PF_CANCEL_NOT.format(ref="tt-cand2-aaaaaaaaa1", order=" (SELL 8 X1 STP)"),
         live.PF_CANCEL_MAY.format(ref="tt-cand2-aaaaaaaaa2", order=" (BUY 3 X2 TRAIL)"),
         live.PF_CANCEL_NOT.format(ref="tt-cand2-aaaaaaaaa5", order=" (SELL 300 X5 STP)"),
         live.PF_CANCEL_NOT.format(ref="tt-cand2-aaaaaaaaa6", order=" (SELL 60 X6 STP)"),
         live.PF_CANCEL_NOT.format(ref="tt-cand2-aaaaaaaaa8", order=" (SELL 100 X8 STP)"),
         live.PF_CANCEL_NOT.format(ref="tt-cand2-aaaaaaaaa9", order=" (SELL 100 X9 STP)")]   # in the sleeve's order
check("place_failed: every cancel error but the ordinary refusal did not reach the broker; an unconfirmed one may not have; "
      "a confirmed one and the desk's own get no line; a row before the mark is not counted; sizes after a confirmed modify "
      "and an accepted release, not a refused modify or a refused or failed release; a never-tried cancel of a ref the ledger "
      "has no order of this sleeve's for gets no line", pfc["lines"] == wantc
      and pfc["cancels_not_this_sleeves"] == ["tt-cand2-aaaaaaaaa7"], pfc["lines"])
pfk = live.place_failed(SL, {"place": [], "cancel": ["tt-cand2-k1", "tt-cand2-k2", "tt-cand2-k3"]}, t0, LOOK, OSError(22, "x"),
                        "cancels", {"order": []},
                        rows=[R(ref="tt-cand2-k2", symbol="K", action="BUY", quantity=1, order_type="STP", time="2026-11-30T15:00:00+00:00")])
check("place_failed: a raise in the cancels -> the one in flight 'may not have been sent', the next (an order of this "
      "sleeve's) did not reach the broker, and one the ledger has no order for gets no line; no order line",
      pfk["cancels_in_flight"] == ["tt-cand2-k1"] and pfk["cancels_unconfirmed"] == [] and pfk["cancels_not_reached"] == ["tt-cand2-k2"]
      and pfk["cancels_not_this_sleeves"] == ["tt-cand2-k3"] and pfk["form"] is None
      and pfk["lines"] == [live.PF_CANCEL_FLIGHT.format(ref="tt-cand2-k1", order=""),
                           live.PF_CANCEL_NOT.format(ref="tt-cand2-k2", order=" (BUY 1 K STP)")], pfk)
# the review of 30 Nov: a ref listed twice, the cancel lines' order around the one in flight, form A at the cancels and the
# checks, form C's second list, a cancels-only submit with act's notes lost
krows = [R(ref="tt-cand2-k0", symbol="J", action="SELL", quantity=5, order_type="STP", time="2026-11-30T15:00:00+00:00"),
         R(ref="tt-cand2-k2", symbol="K", action="BUY", quantity=1, order_type="STP", time="2026-11-30T15:00:00+00:00"),
         R(cancel="tt-cand2-k0", error="GatewayError: No reply from IB Gateway to the open orders request within 30s")]
pfk2 = live.place_failed(SL, {"place": [], "cancel": ["tt-cand2-k0", "tt-cand2-k1", "tt-cand2-k2", "tt-cand2-k1"]}, t0, LOOK,
                         OSError(22, "x"), "cancels", {"order": [], "notes": 1, "notes_added": False}, rows=krows)
check("place_failed: the cancel lines in the sleeve's order (an error row's, then the one in flight, then one never tried); "
      "a ref listed twice is one cancel; a cancels-only submit with act's notes lost has no order line",
      pfk2["lines"] == [live.PF_CANCEL_NOT.format(ref="tt-cand2-k0", order=" (SELL 5 J STP)"),
                        live.PF_CANCEL_FLIGHT.format(ref="tt-cand2-k1", order=""),
                        live.PF_CANCEL_NOT.format(ref="tt-cand2-k2", order=" (BUY 1 K STP)")]
      and pfk2["form"] is None and pfk2["cancels_in_flight"] == ["tt-cand2-k1"]
      and pfk2["cancels_not_reached"] == ["tt-cand2-k0", "tt-cand2-k2"], pfk2)
pfck = live.place_failed(SL, {"place": place3[:2], "cancel": []}, t0, LOOK, ValueError("x"), "checks",
                         {"refused": set(), "order": [], "at": None, "rows": {}, "notes": 0, "notes_added": False}, rows=[])
check("place_failed: a code fault at the checks -> form A over every order",
      pfck["form"] == "A" and pfck["lines"] == [live.PF_DESK_NONE.format(when="Mon 30 Nov 11:00 ET", orders="BUY 1 A MKT; BUY 2 B MKT")],
      pfck)
rowsC = {0: [row(ref="r-s5", result={"status": "Submitted"})],
         1: [row(ref="r-u5", result={"status": "PendingSubmit", "messages": ["No acknowledgement within 30s"]})]}
pfCm = live.place_failed(SL, {"place": place3[:2], "cancel": []}, t0, LOOK, OSError(22, "x"), "notes",
                         {"refused": set(), "order": [0, 1], "at": None, "rows": rowsC, "notes": 2, "notes_added": False}, rows=[])
check("place_failed: form C names an unacknowledged order in its 'may not have been sent' list",
      pfCm["lines"] == [live.PF_DESK_NOTES.format(when="Mon 30 Nov 11:00 ET") + " " + live.PF_DESK_MAY.format(orders="BUY 2 B MKT")
                        + " " + live.PF_DESK_TAIL], pfCm)


class CancelAppendFails:                        # the first cancel reaches the broker, then its row's append raises
    def __init__(self):
        self.n = 0

    def __getattr__(self, a):
        return getattr(paper, a)

    def cancel(self, gw, sleeve, ref, *a, **kw):
        self.n += 1
        if self.n == 1:
            gw.cancel(ref)
            raise OSError(22, "Invalid argument (test)")
        return paper.cancel(gw, sleeve, ref, *a, **kw)


CLOCK[0] = datetime(2026, 11, 30, 11, 47, 0, tzinfo=ET)
gwx = GW()
paper.place(gwx, SL, "OLD4", "BUY", 7, "STP", None, 50.0, "GTC")
paper.place(gwx, SL, "OLD5", "BUY", 7, "STP", None, 51.0, "GTC")
x4, x5 = (next(r["ref"] for r in reversed(paper.read(paper.ORDERS)) if r.get("symbol") == s) for s in ("OLD4", "OLD5"))
CLOCK[0] = datetime(2026, 11, 30, 11, 48, 0, tzinfo=ET)
callx = {"place": [{"symbol": "A4", "action": "BUY", "quantity": 1, "type": "MKT"}], "cancel": [x4, x4, x5]}
wx = pworld(gwx, CancelAppendFails())
markx, ex = run_act(wx, callx)
pfxx = live.place_failed(SL, callx, markx, LOOK, ex, wx.act_stage, live.act_info(wx))
check("place_failed: act raises in its cancels after the first reached the broker, the same ref listed twice -> form A, "
      "the one in flight once (never also 'did not reach'), the one never tried 'did not reach the broker'",
      isinstance(ex, OSError) and wx.act_stage == "cancels" and gwx.placed and len(gwx.placed) == 2
      and not any(o["ref"] == x4 for o in gwx.open) and pfxx["form"] == "A"
      and pfxx["lines"] == [live.PF_DESK_NONE.format(when="Mon 30 Nov 11:00 ET", orders="BUY 1 A4 MKT"),
                            live.PF_CANCEL_FLIGHT.format(ref=x4, order=" (BUY 7 OLD4 STP)"),
                            live.PF_CANCEL_NOT.format(ref=x5, order=" (BUY 7 OLD5 STP)")], pfxx)
pfx =live.place_failed(SL, {"place": place3[:2], "cancel": ["tt-cand2-c1"]}, t0, LOOK,
                        GatewayError("502: Couldn't connect to IB Gateway"), "connect", None,
                        rows=[R(ref="tt-cand2-c1", symbol="C1", action="SELL", quantity=5, order_type="STP", time="2026-11-30T15:00:00+00:00")])
check("place_failed: the Claude path's failed connect is the link: nothing tried, the cancel never sent",
      pfx["link"] is True and pfx["lines"] == [live.PF_NONE.format(when="Mon 30 Nov 11:00 ET", orders="BUY 1 A MKT; BUY 2 B MKT"),
                                               live.PF_CANCEL_NOT.format(ref="tt-cand2-c1", order=" (SELL 5 C1 STP)")], pfx)
pfo = live.place_failed(SL, {"place": place3[:2], "cancel": []}, t0, LOOK, OSError(22, "x"), "quotes", {"order": [0, 1]}, rows=[])
check("place_failed: a raise at the quote read that is not the broker's (a ledger read) gets the desk's words",
      pfo["link"] is False and pfo["form"] == "A"
      and pfo["lines"] == [live.PF_DESK_NONE.format(when="Mon 30 Nov 11:00 ET", orders="BUY 1 A MKT; BUY 2 B MKT")], pfo)
other = [R(sleeve="other", cancel="tt-cand2-aaaaaaaaa3", error="GatewayError: " + BROKEN)]
check("place_failed: another sleeve's rows are not counted",
      live.place_failed(SL, {"place": [], "cancel": ["tt-cand2-aaaaaaaaa3"]}, t0, LOOK, GatewayError(BROKEN), "quotes", {},
                        rows=other + crows)["lines"] == [])
many = live.place_failed(SL, {"place": [{"symbol": f"S{i:02d}", "action": "BUY", "quantity": 1, "type": "MKT"} for i in range(14)],
                              "cancel": []}, t0, LOOK, GatewayError(BROKEN), "quotes", {}, rows=[])
check("place_failed: at most 12 orders listed, then 'and {n} more'",
      many["lines"][0].count(" MKT") == 12 and "BUY 1 S11 MKT; and 2 more." in many["lines"][0] and "S12" not in many["lines"][0], many["lines"])
check("place_failed: a failure in the sort costs the lines, never the look",
      live.place_failed(SL, {"place": [], "cancel": ["x"]}, "not a time", LOOK, GatewayError(BROKEN), "quotes", {}, rows=crows)["lines"] == [])
# 4. kept once for the next look; the log line; a failed write costs the lines, never the look
live.PF_FILE.write_text("{}")
logged.clear()
live.place_failed_note(SL, pf3)
check("place_failed: a desk fault's lines are kept for the next look, and live.log says it was the desk, with the form",
      live.pf_take(SL, commit=False) == [want3] and logged and logged[-1] == (f"{SL}: placing failed (OSError: [Errno 22] x) at "
      "placing, the desk: 2 of 7 orders not sent, 2 may not have been sent, 1 sent; 0 cancels did not reach the broker, 0 not "
      "confirmed, 0 in flight; form B"), logged[-1:])
live.PF_FILE.write_text("{}")
live.place_failed_note(SL, pf1)
first, again = live.pf_take(SL, commit=False), live.pf_take(SL, commit=False)
live.pf_clear(SL, first)
check("place_failed: the link's lines are kept; a look's build reads them without taking them, and its record clears them",
      first == [want1] and again == [want1] and live.pf_take(SL, commit=False) == [], (first, again))
live.PF_FILE.write_text(json.dumps({SL: ["other line", want1, "a third"]}))
live.pf_clear(SL, [want1, "never there"])
check("place_failed: pf_clear drops only the lines shown, once each", live.pf_take(SL, commit=False) == ["other line", "a third"])
# 30 Nov (the review; the Researcher's ruling): a look with no decision keeps the lines it showed for the next deciding look
_svr, _kept = (live.LIVE, live.save_memo, paper.add_notes), []
live.LIVE, live.save_memo, paper.add_notes = TMP / "rec", (lambda *a, **k: None), (lambda *a, **k: None)
try:
    for _call in (None, {"place": [], "cancel": []}):
        live.PF_FILE.write_text(json.dumps({SL: [want1]}))
        live.record_look(LOOK, SL, {"model": "base", "start_cash": 30000.0}, "TEXT",
                         {"events": [], "place_failed_lines": [want1], "value": 30000.0}, _call, [], [], [], False)
        _kept.append(live.pf_take(SL, commit=False))
finally:
    live.LIVE, live.save_memo, paper.add_notes = _svr
check("place_failed: a look that made no decision keeps the lines it showed; a deciding look clears them",
      _kept[0] == [want1] and _kept[1] == [], _kept)
# 30 Nov (the Researcher): a checkpoint declaring its trained base that fell back to 32,768 says so in its record
_ck = {"model": "tinker://ck/sampler_weights/w", "base_model": "openai/gpt-oss-120b:peft:131072", "context": 131072,
       "start_cash": 30000.0}
live.LIVE, live.save_memo, paper.add_notes = TMP / "rec2", (lambda *a, **k: None), (lambda *a, **k: None)
try:
    for _nm, _lc, _sb in (("ckfb", live.agent.CONTEXT, "openai/gpt-oss-120b"), ("ckok", 131072, "openai/gpt-oss-120b:peft:131072"),
                          ("ckno", None, None)):
        live.record_look(LOOK, _nm, _ck, "TEXT", {"events": [], "value": 30000.0}, None, [], [], [], False,
                         **({"look_context": _lc, "served_base": _sb} if _lc is not None else {}))
    _recs = {n: json.loads((TMP / "rec2" / LOOK.date().isoformat() / f"{n}-{LOOK:%H%M}.json").read_text(encoding="utf-8"))
             for n in ("ckfb", "ckok", "ckno")}
finally:
    live.LIVE, live.save_memo, paper.add_notes = _svr
check("record: a checkpoint naming its trained base records it with the look's own context and the served base, so a "
      "fallback to 32,768 is countable (trained_base set, context 32,768); without a checked context, context_of's",
      [(_recs[n]["trained_base"], _recs[n]["context"], _recs[n]["served_base"]) for n in ("ckfb", "ckok", "ckno")]
      == [("openai/gpt-oss-120b:peft:131072", 32768, "openai/gpt-oss-120b"),
          ("openai/gpt-oss-120b:peft:131072", 131072, "openai/gpt-oss-120b:peft:131072"),
          ("openai/gpt-oss-120b:peft:131072", 131072, None)], _recs)
live.PF_FILE.write_text("{}")
live.PF_FILE.write_text("{}")
check("place_failed: live.log's line for the link", any(m.startswith(f"{SL}: placing failed (GatewayError: 1100") and " at quotes, "
      "the link: 3 of 4 orders not sent, 0 may not have been sent, 0 sent; 0 cancels did not reach the broker, 0 not confirmed"
      in m for m in logged), logged[-2:])
live.place_failed_note(SL, pf1, dry_run=True)
check("place_failed: a dry run keeps no lines", live.pf_take(SL) == [])
real_write = paper._write_json
paper._write_json = lambda *a, **k: (_ for _ in ()).throw(OSError(22, "mapped (test)"))
try:
    pfw = dict(pf1)
    live.place_failed_note(SL, pfw)
    wrote = True
except Exception:                               # noqa: BLE001
    wrote = False
finally:
    paper._write_json = real_write
check("place_failed: a lines write that fails is logged and recorded, never raised", wrote and "lines_not_written" in pfw
      and any("place_failed lines not kept for the next look" in m for m in logged), pfw.get("lines_not_written"))
u = trader.live_user("DATE\nREST", "GOAL", {"when": "Mon 30 Nov 11:00 ET", "notes": "mine"}, steps="", after_notes=["L1", "L2"])
check("place_failed: the lines sit right after the sleeve's own notes, above its orders and fills",
      u == "DATE\nGOAL\nYour notes from your last look (Mon 30 Nov 11:00 ET): mine\nL1\nL2\nREST", u)
src_live = (ROOT / "live.py").read_text(encoding="utf-8")
check("place_failed: both act call sites mark act's start, sort a raise in a try, and record it only then",
      src_live.count("act_mark = paper.now_iso()") == 2
      and src_live.count("act_mark = paper.now_iso() if call and not dry_run else None") == 1
      and src_live.count("place_failed(name, call, act_mark, now, e") == 2 and src_live.count("place_failed_note(name, pf, dry_run)") == 2
      and src_live.count('log(f"{name}: place_failed failed: "') == 2
      and src_live.count('**({"place_failed": pf} if pf else {})') == 2 and '"place_failed": place_failed}' in src_live)
check("place_failed: the record keeps act's notes on a raise; the build reads the lines without taking them; the record "
      "clears them (shown once)", src_live.count('notes = list(getattr(world, "act_notes", None) or [])') == 2
      and 'st["place_failed_lines"] = pf_take(name, commit=False)' in src_live and 'pf_clear(name, st["place_failed_lines"])' in src_live
      and 'after_notes=st["place_failed_lines"]' in src_live)
# ======================================================================================== last_day (29 Nov)
XMAS = date(2026, 12, 24)
check("last_day: the last look's sentence without 'your next look' on the sleeve's last day",
      live.last_look_text(XMAS, False).endswith("closed until Mon 28 Dec 09:30 ET (92 hours 30 minutes).")
      and "next look" not in live.last_look_text(XMAS, False) and live.last_look_text(XMAS).endswith("09:00 ET that day."),
      live.last_look_text(XMAS, False))
hdr = f"Date: Thu 24 Dec. {trader.DELAYED} Orders you submit now work immediately."
h_end = live.sleeve_header(hdr, {**ON, "last_day": "2026-12-24"}, at(XMAS, "12:30:05"), XMAS, True)
h_on = live.sleeve_header(hdr, ON, at(XMAS, "12:30:05"), XMAS, True)
check("last_day: sleeve_header leaves the clause off on the last day only", "next look" not in h_end and "next look" in h_on
      and live.has_next_look({"last_day": "2026-12-24"}, date(2026, 12, 23)) and not live.has_next_look({"last_day": "2026-12-24"}, XMAS),
      (h_end, h_on))
check("last_day: switch_bad names a last_day that is not a date; a good one passes",
      any("last_day '24 Dec' is not used" in x for x in live.switch_bad({**B, "last_day": "24 Dec"}))
      and not any("last_day" in x for x in live.switch_bad({**B, "last_day": "2026-12-24"})))
check("final words (29 Nov): the three strings the Researcher changed",
      "regular session is closed until" in trader.LAST_LOOK_REST and "the market is closed" not in trader.LAST_LOOK_REST
      and trader.WEEKEND_STEP.endswith("the regular session is closed") and "5.88%" in tools.OUTSIDE_DESC)
OH_DAY = ("A DAY order marked outside_hours does not end at the close: it keeps working in that day's after-hours trading, "
          "by IBKR's hours until 20:00 ET (earlier after a 13:00 close).")
_d_field = props(trader.TOOL_LIVE_OH)["outside_hours"]["description"]
check("final words (29 Nov 20:40 ET): the DAY sentence ends OUTSIDE_DESC after the trigger sentence, once, and so ends the "
      "field and the form's description (gpt-oss and Inkling); not in the plain form or the system text (text B's submit "
      "is checked above, built from tools.OUTSIDE_DESC)",
      tools.OUTSIDE_DESC.endswith("trigger only in the regular session. " + OH_DAY) and tools.OUTSIDE_DESC.count(OH_DAY) == 1
      and _d_field.endswith(OH_DAY) and trader.TOOL_LIVE_OH["description"].endswith(OH_DAY)
      and tools.OUTSIDE_DESC.startswith("outside_hours: true lets this LMT order also work outside the regular session")
      and OH_DAY not in trader.TOOL_LIVE["description"] and "OH_DAY" not in dir(trader)
      and OH_DAY not in trader.live_system(30000, date(2026, 11, 30), outside_hours=True), _d_field[-260:])

# ------------------------------------------------------------------ check_orders' form follows submit's (29 Nov)
import checks                                                       # noqa: E402
import inspect                                                      # noqa: E402
_ci = checks.CHECK_SPEC_OH["parameters"]["properties"]["place"]
_oi = trader.TOOL_LIVE_OH["parameters"]["properties"]["place"]
_pi = checks.CHECK_SPEC["parameters"]["properties"]["place"]
check("check_orders: an outside_hours sleeve's check form has submit's own order items (the outside_hours field with "
      "OUTSIDE_DESC); the plain form and every other word unchanged",
      _ci["items"] == _oi["items"] and _ci["description"] == checks.PLACE_DESC
      and _ci["items"]["properties"]["outside_hours"]["description"] == tools.OUTSIDE_DESC
      and "outside_hours" not in _pi["items"]["properties"]
      and _pi["items"] == trader.TOOL_LIVE["parameters"]["properties"]["place"]["items"]
      and checks.CHECK_SPEC_OH["name"] == "check_orders" and checks.CHECK_SPEC_OH["description"] == checks.CHECK_DESC
      and checks.CHECK_SPEC_OH["parameters"]["required"] == ["place"], _ci)
check("check_orders: spec_for gives the OH form beside TOOL_LIVE_OH (as submit_tool_of returns it), else CHECK_SPEC",
      checks.spec_for(live.submit_tool_of({**B, "outside_hours": True})) is checks.CHECK_SPEC_OH
      and checks.spec_for(live.submit_tool_of(B)) is checks.CHECK_SPEC and checks.spec_for(None) is checks.CHECK_SPEC
      and checks.spec_for(trader.TOOL_LIVE) is checks.CHECK_SPEC)
check("check_orders: the gpt-oss look, the Inkling look and the look record's tools_sha all take spec_for(submit_tool)",
      all("checks.spec_for(submit_tool)" in inspect.getsource(f) and "checks.CHECK_SPEC]" not in inspect.getsource(f)
          for f in (live.agent.gptoss_look, live.inkling._look, live._look)))
# ------------------------------------------------------------------ the evening fill sync (29 Nov)
check("evening sync: JOBS ends with the record at 16:15 and the sync at 20:05, both in the 2-hour, retried kind",
      live.JOBS[-2:] == [("record", (16, 15)), ("sync", (20, 5))] and set(live.BOOK_JOBS) == {"refresh", "record", "sync"})
calls, glog = [], []


class _FakeGwCtx:
    def __enter__(self):
        calls.append("enter")
        return "gw10"

    def __exit__(self, *a):
        calls.append("exit")
        return False


_sv = (live.gateway, live.paper.sync_fills, live.log)
try:
    live.gateway = lambda *a, **k: _FakeGwCtx()
    live.paper.sync_fills = lambda gw: calls.append(("sync", gw)) or 3
    live.log = lambda m: glog.append(m)
    live.evening_sync()
finally:
    live.gateway, live.paper.sync_fills, live.log = _sv
check("evening sync: one client-10 connection, one fill sync, the count logged",
      calls == ["enter", ("sync", "gw10"), "exit"] and glog == ["evening fill sync: 3 new fills booked"], (calls, glog))


class _NoBroker(Exception):
    pass


def _no_broker(*a, **k):                        # a slip in the job wiring must fail here, never reach the Gateway (the
    raise _NoBroker("drive_sync reached a real job (test)")   # review of 30 Nov: a mutant ran the real record on client 10)


def drive_sync(at, ticks, fail_first=False, fail_until=None, done=()):
    """loop() on a fake clock from `at` (20 s a sleep, STOP after `ticks`), with only the sync job; returns the
    times evening_sync ran and the done keys. fail_until: the sync raises while the clock is before it; done: done.json's
    keys at the loop's start (a restart). refresh, record, the looks and gateway() raise if the loop ever calls them."""
    tmpd = Path(tempfile.mkdtemp())
    clock = [at]

    class FakeDT(live.datetime):
        @classmethod
        def now(cls, tz=None):
            return clock[0]
    ran, done_keys, n = [], set(), [0]

    def fake_sync():
        ran.append(f"{clock[0]:%H:%M:%S}")
        if (fail_first and len(ran) == 1) or (fail_until is not None and clock[0] < fail_until):
            raise OSError(22, "fills.jsonl mapped (test)")

    def fake_sleep(sec):
        clock[0] = clock[0] + live.timedelta(seconds=20)
        n[0] += 1
        if n[0] >= ticks:
            (tmpd / "STOP").write_text("", encoding="utf-8")
    names = ("datetime", "load_done", "mark_done", "STOP", "LOOP", "HOLD", "code_line", "marker_files", "macro_intraday",
             "compute_retry", "close_only_guard", "warm_poll", "evening_sync", "log", "JOBS", "refresh", "record", "_look",
             "begin_marker", "end_marker", "gateway")
    saved = {k: getattr(live, k) for k in names}
    saved_sleep = live.time.sleep
    try:
        live.datetime, live.load_done = FakeDT, (lambda: set(done))
        live.refresh = live.record = live._look = live.begin_marker = live.end_marker = live.gateway = _no_broker
        live.mark_done = lambda done, key: (done.add(key), done_keys.add(key))
        live.STOP, live.LOOP, live.HOLD = tmpd / "STOP", tmpd / "LOOP.json", tmpd / "HOLD"
        live.code_line, live.marker_files = (lambda: "test"), (lambda: [])
        live.macro_intraday = live.compute_retry = live.close_only_guard = live.warm_poll = (lambda *a, **k: None)
        live.evening_sync, live.log = fake_sync, (lambda m: glog.append(m))
        live.JOBS = [j for j in saved["JOBS"] if j[0] == "sync"]
        live.time.sleep = fake_sleep
        live.loop()
    finally:
        for k, v in saved.items():
            setattr(live, k, v)
        live.time.sleep = saved_sleep
    return ran, done_keys


_d = lambda y, mo, dd, h, mi: live.datetime(y, mo, dd, h, mi, tzinfo=live.ET)
r1 = drive_sync(_d(2026, 11, 30, 20, 4), ticks=40)               # to 20:17:20, past two retry slots
r2 = drive_sync(_d(2026, 11, 30, 19, 50), ticks=6)
r3 = drive_sync(_d(2026, 12, 24, 20, 4), ticks=6)                 # the half day: after-hours ended at 17:00; 20:05 still syncs
r4 = drive_sync(_d(2026, 12, 5, 20, 4), ticks=6)                  # a Saturday
r5 = drive_sync(_d(2026, 11, 30, 20, 4), ticks=30, fail_first=True)
r6 = drive_sync(_d(2026, 11, 30, 22, 6), ticks=6)                 # past its window
r7 = drive_sync(_d(2026, 11, 30, 21, 0), ticks=3, done={("2026-11-30", "sync")})   # a restart after it ran
r8 = drive_sync(_d(2026, 11, 30, 21, 0), ticks=3)                 # a restart before it ran
r9 = drive_sync(_d(2026, 11, 30, 21, 30), ticks=3)
r10 = drive_sync(_d(2026, 11, 30, 22, 4), ticks=3)                # its window's last minutes
r11 = drive_sync(_d(2026, 11, 30, 20, 4), ticks=120, fail_until=_d(2026, 11, 30, 20, 35))   # the link down to 20:35
check("evening sync: the loop runs it once from 20:05 on a trading day (a half day too), marks it done, never before "
      "20:05, never on a weekend or after 22:05, and retries a failure 5 minutes later",
      r1 == (["20:05:00"], {("2026-11-30", "sync")}) and r2 == ([], set()) and r3[0] == ["20:05:00"] and r4 == ([], set())
      and r5[0] == ["20:05:00", "20:10:00"] and r5[1] == {("2026-11-30", "sync")} and r6 == ([], set()), (r1, r2, r3, r4, r5, r6))
check("evening sync: its window is the 2 hours to 22:05 (a restart at 21:00, 21:30 or 22:04 syncs; one after it ran does "
      "not); a link down to 20:35 is retried every 5 minutes until it succeeds",
      r7 == ([], set()) and r8 == (["21:00:00"], {("2026-11-30", "sync")}) and r9[0] == ["21:30:00"] and r10[0] == ["22:04:00"]
      and r11[0] == ["20:05:00", "20:10:00", "20:15:00", "20:20:00", "20:25:00", "20:30:00", "20:35:00"]
      and r11[1] == {("2026-11-30", "sync")}, (r7, r8, r9, r10, r11))

# ------------------------------------------------------------------ the beta legend (the Researcher, 30 Nov)
_beta = "beta = 60-session beta to SPY (a stock's is shrunk one third toward 1; an ETF's is not)"
_sys = trader.live_system(30000, date(2026, 11, 30), outside_hours=True)
check("beta legend: both market-table legends say an ETF's beta is not shrunk (Market.features keeps it raw), once each; "
      "the old clause is gone; a live system text carries it",
      _beta in trader.SYSTEM and "shrunk one third toward 1." not in trader.SYSTEM
      and open(trader.__file__, encoding="utf-8").read().count(_beta) == 2
      and "shrunk one third toward 1;" not in open(trader.__file__, encoding="utf-8").read().replace(_beta, "")
      and _sys.count(_beta) == 1, _sys[:300])

print("ALL OK" if all(ok) else f"FAILED ({ok.count(False)})")
sys.exit(0 if all(ok) else 1)
