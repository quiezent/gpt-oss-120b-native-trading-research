"""ML5's wiring (Clayton, 30 Nov 2026: every ML sleeve on ML5; WIRING.md's steps): the book reaches forecast5.run on the
gpt-oss, Inkling and Claude paths, and only there; ML2 to ML4 are never given one; the line is in the tool's result once
a look; live.book_for builds the book from the look's own state with the right times, and none on a sleeve's last_day;
a failure costs the line, never the look; one compute serves ML4 and ML5. forecast4.run is stubbed (a canned table), so
nothing here reads a model file or the network; the book line itself reads data/bars. tws.Gateway raises here."""

import json
import os
import sys
import tempfile
import types
import importlib.util
from datetime import date, datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import tws                                   # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("ml5_wiring_test: no broker")


tws.Gateway = _no_broker

import agent                                  # noqa: E402
import forecast4                              # noqa: E402
import forecast5                              # noqa: E402
import inkling                                # noqa: E402
import live                                   # noqa: E402
import ml_tools                               # noqa: E402
import paper                                  # noqa: E402
import tools                                  # noqa: E402
import trader                                 # noqa: E402

ET = ZoneInfo("America/New_York")
TMP = Path(tempfile.mkdtemp())
FAILS, N = [], [0]
LOGGED = []
live.log = lambda m: LOGGED.append(m)


def check(name, good, detail=""):
    N[0] += 1
    if not good:
        FAILS.append(name)
    print(("ok   " if good else "FAIL ") + name + (f": {str(detail)[:400]}" if detail and not good else ""))


# ---------------------------------------------------------------- a canned forecast4 result and a real book
CANNED = ("forecasts legend line\n\nsym close range1 range5 gap1\nAAPL 230.00 1.2% 3.1% 0.4%\nMSFT 480.00 1.0% 2.8% 0.3%"
          "\n\n" + forecast4.TRACK_RECORD)
# ML5.4 (build3): what ML5 serves for CANNED with no book: the same text with forecast5's record in place of forecast4's
CANNED_ML5 = CANNED[:-len("\n\n" + forecast4.TRACK_RECORD)] + "\n\n" + forecast5.TRACK_RECORD
F4_CALLS = []
_real_f4_run = forecast4.run


def f4_stub(gw, args, sleeve_value=None, look=None):
    F4_CALLS.append({"args": args, "sleeve_value": sleeve_value, "look": look})
    return CANNED


forecast4.run = f4_stub
D = date(2026, 11, 30)                          # a Monday
ST = {"value": 30000.0, "cash": 5000.0, "gross": 25000.0, "net": 25000.0, "beta_net": 26000.0, "orders": [], "events": [],
      "positions": [{"symbol": "AAPL", "quantity": 50, "avg_cost": 220.0, "close": 230.0, "unrealized": 500.0, "days": 3},
                    {"symbol": "MSFT", "quantity": 28, "avg_cost": 470.0, "close": 480.0, "unrealized": 280.0, "days": 2}]}
BOOK = forecast5.book_of(ST, D, close_hhmm="16:00", next_open=date(2026, 12, 1), look_hhmm="10:00")
PARTS = forecast5.book_parts(BOOK)
MARK = PARTS.get("hist")         # the history sentence: in the line whatever else a copy adds (an earnings sentence)
HEAD = forecast5.BOOK_HEAD
check("fixture: the book line's history sentence is made from this state and data/bars",
      isinstance(MARK, str) and "\n" not in MARK and isinstance(PARTS.get("beta"), str), PARTS)
check("fixture: the book is JSON (the record and the Claude path's file)", json.loads(json.dumps(BOOK)) == BOOK)
ARGS = {"symbols": ["AAPL", "MSFT"]}

# ---------------------------------------------------------------- 1. the registry and the system text
check("1. ML5 is forecast5, at its VERSION ML5.4", ml_tools.module("ML5") is forecast5
      and ml_tools.version_of({"ml": True, "ml_tool": "ML5"}) == "ML5.4")
check("1. an ML5 sleeve is no longer 'unknown' (it gets a look)",
      ml_tools.unknown({"a": {"ml": True, "ml_tool": "ML5"}, "b": {"ml": True, "ml_tool": "ML9"}}) == ["b"])
s4 = trader.live_system(30000, D, ml=True, ml_tool="ML4")
s5 = trader.live_system(30000, D, ml=True, ml_tool="ML5")
check("1. an ML5 sleeve's system text is an ML4 sleeve's (step 3 is S3_ML4), not S3_ML's", s5 == s4 and trader.S3_ML4 in s5
      and trader.S3_ML not in s5)
# ML5.4 (build3): ML5's description is forecast4's with its one DESC_SESSION_OLD phrase replaced by DESC_SESSION_NEW, then
# forecast5's own description text (description5: the book sentences and, since ML5.4, DESC_END); exact equality
check("1. ML5's SPEC is forecast4's description (DESC_SESSION_OLD replaced by DESC_SESSION_NEW, once) followed by forecast5's "
      "own description text (name and parameters unchanged)",
      forecast5.SPEC["name"] == "forecast" and forecast5.SPEC["parameters"] == forecast4.SPEC["parameters"]
      and forecast4.DESCRIPTION.count(forecast5.DESC_SESSION_OLD) == 1
      and forecast5.SPEC["description"] == (forecast4.DESCRIPTION.replace(forecast5.DESC_SESSION_OLD, forecast5.DESC_SESSION_NEW)
                                            + " " + forecast5.description5(forecast5.DESC_MEASURED_FIGURES))
      and forecast5.SPEC["description"] != forecast4.DESCRIPTION)

# ---------------------------------------------------------------- 2. tools.run passes a book only when there is one
F4_CALLS.clear()
out4 = tools.run(None, "forecast", ARGS, ml_tool="ML4", sleeve_value=30000.0, look=("x", "t1"))
check("2. ML4 through tools.run with no book: forecast4.run as before, no book argument", out4 == CANNED and len(F4_CALLS) == 1)
got = {}
fake = types.SimpleNamespace(VERSION="FAKE", run=lambda gw, args, sleeve_value=None, look=None: "fake ok")
real_module = ml_tools.module
ml_tools.module = lambda v=None: fake
try:
    o = tools.run(None, "forecast", ARGS, ml_tool="MLX", book=None)
finally:
    ml_tools.module = real_module
check("2. a module whose run has no book argument still works when book is None", o == "fake ok", o)
out5 = tools.run(None, "forecast", ARGS, ml_tool="ML5", sleeve_value=30000.0, look=("s", "t2"), book=BOOK)
check("2. ML5 with a book through tools.run: the line is in the result", MARK in out5 and out5.count(HEAD) == 1 and out5.startswith("forecasts legend"), out5[:300])
out5b = tools.run(None, "forecast", ARGS, ml_tool="ML5", sleeve_value=30000.0, look=("s", "t2"), book=BOOK)
check("2. the line is shown once a look (the second table of the same look has none)", MARK not in out5b and HEAD not in out5b, out5b[:200])
out5n = tools.run(None, "forecast", ARGS, ml_tool="ML5", sleeve_value=30000.0, look=("s", "t3"), book=None)
# ML5.4 (build3): with no book, forecast4's text with forecast4.TRACK_RECORD replaced by forecast5.TRACK_RECORD where the
# record is served, and byte for byte otherwise (a canned table without the record); exact equality both ways
_canned = CANNED
CANNED = _canned[:-len("\n\n" + forecast4.TRACK_RECORD)]          # the same table, no record served
try:
    out5n_norec = tools.run(None, "forecast", ARGS, ml_tool="ML5", sleeve_value=30000.0, look=("s", "t3b"), book=None)
finally:
    CANNED = _canned
check("2. ML5 with no book: forecast4's text with forecast5's record in place of forecast4's where the record is served, "
      "byte for byte otherwise",
      CANNED.endswith("\n\n" + forecast4.TRACK_RECORD)
      and out5n == CANNED_ML5 and out5n_norec == CANNED[:-len("\n\n" + forecast4.TRACK_RECORD)],
      (out5n[-200:], out5n_norec[-200:]))

# ---------------------------------------------------------------- 3. the gpt-oss path (agent.gptoss_look)


class FakeRenderer:
    def __init__(self, tok, **k):
        pass

    def create_conversation_prefix_with_tools(self, specs, system):
        return [{"role": "system", "content": system}]

    def build_generation_prompt(self, msgs):
        FakeRenderer.last = msgs
        return types.SimpleNamespace(to_ints=lambda: [1, 2, 3])


fake_tok = types.SimpleNamespace(decode=lambda t: "", encode=lambda s, add_special_tokens=False: [7])


def run_gptoss(script, **k):
    it = iter(script)
    rmod = types.ModuleType("tinker_cookbook.renderers.gpt_oss")
    rmod.GptOssRenderer = FakeRenderer
    patches = [(agent, "parse_any", lambda toks, stop, names: next(it)), (trader, "tokenizer", lambda: fake_tok),
               (agent, "sample_once", lambda sc, renew, mi, params, trace, step:
                (types.SimpleNamespace(sequences=[types.SimpleNamespace(tokens=[5], stop_reason="stop")]), sc))]
    saved = [(m, n, getattr(m, n)) for m, n, _ in patches]
    saved_r = sys.modules.get("tinker_cookbook.renderers.gpt_oss")
    for m, n, v in patches:
        setattr(m, n, v)
    sys.modules["tinker_cookbook.renderers.gpt_oss"] = rmod
    try:
        return agent.gptoss_look(None, None, s5, "STATE", D.isoformat(), [forecast5.SPEC], "high", **k)
    finally:
        for m, n, v in saved:
            setattr(m, n, v)
        if saved_r is None:
            sys.modules.pop("tinker_cookbook.renderers.gpt_oss", None)
        else:
            sys.modules["tinker_cookbook.renderers.gpt_oss"] = saved_r


FC = ("TOOL", "forecast", ARGS)
SUB = ("TOOL", "submit", {"place": [], "cancel": []})
call, trace, _, _ = run_gptoss([FC, FC, SUB], ml_tool="ML5", sleeve_value=30000.0, look=("base-30k-ml", "2026-11-30T10:00"),
                               book=BOOK)
tr = json.dumps(trace)
check("3. gpt-oss: an ML5 look's first forecast result has the book line, once", call is not None and tr.count(json.dumps(HEAD)[1:-1]) == 1 and json.dumps(MARK)[1:-1] in tr,
      tr[:500])
call, trace, _, _ = run_gptoss([FC, SUB], ml_tool="ML4", sleeve_value=30000.0, look=("cand3a-ml", "2026-11-30T10:00"))
check("3. gpt-oss: an ML4 look has no line (no book)", call is not None and json.dumps(HEAD)[1:-1] not in json.dumps(trace))
call, trace, _, _ = run_gptoss([FC, SUB], ml_tool="ML5", sleeve_value=30000.0, look=("base-30k-ml", "2026-11-30T10:30"))
check("3. gpt-oss: an ML5 look with book None (e.g. its last day) has no line",
      call is not None and json.dumps(HEAD)[1:-1] not in json.dumps(trace))

# ---------------------------------------------------------------- 4. the Inkling path (inkling.look)


class Fake:
    def __init__(self, replies):
        self.replies, self.bodies = list(replies), []

    def __call__(self, body):
        self.bodies.append(json.loads(json.dumps(body)))
        return self.replies.pop(0)


def rep(calls=(), pt=12000, ct=300):
    tc = []
    for name, args in calls:
        N[0] += 0
        tc.append({"id": f"call_{name}_{len(tc)}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}})
    return {"id": "resp", "choices": [{"message": {"role": "assistant", "content": None, "reasoning_content": "r",
                                                   "tool_calls": tc or None}, "finish_reason": "tool_calls" if tc else "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct,
                      "prompt_tokens_details": {"cached_tokens": 0}}}


inkling.WAITS = (0, 0)
seen_kw = []


def run_tool_spy(gw, name, args, **kw):
    seen_kw.append(sorted(kw))
    return tools.run(gw, name, args, **kw)


f = Fake([rep([("forecast", ARGS)]), rep([("submit", {"place": [], "cancel": [], "notes": "n"})])])
call, trace, _, _ = inkling.look(None, s5, "STATE", [forecast5.SPEC], ml_tool="ML5", sleeve_value=30000.0,
                                 look_key=("ink2-30k-ml", "2026-11-30T10:00"), send=f, run_tool=run_tool_spy, book=BOOK)
tool_msgs = [m["content"] for m in f.bodies[-1]["messages"] if m["role"] == "tool"]
check("4. Inkling: an ML5 look's forecast result has the book line", call is not None and tool_msgs and MARK in tool_msgs[0] and tool_msgs[0].count(HEAD) == 1,
      tool_msgs[:1])
check("4. Inkling: run_tool is given book only when there is one", seen_kw == [["book", "look", "ml_tool", "sleeve_value"]], seen_kw)
seen_kw.clear()
f = Fake([rep([("forecast", ARGS)]), rep([("submit", {"place": [], "cancel": [], "notes": "n"})])])
call, trace, _, _ = inkling.look(None, s4, "STATE", [forecast4.SPEC], ml_tool="ML4", sleeve_value=30000.0,
                                 look_key=("x-ml", "2026-11-30T10:00"), send=f, run_tool=run_tool_spy)
tool_msgs = [m["content"] for m in f.bodies[-1]["messages"] if m["role"] == "tool"]
check("4. Inkling: an ML4 look is as before (no book argument, no line)", seen_kw == [["look", "ml_tool", "sleeve_value"]]
      and tool_msgs and HEAD not in tool_msgs[0], seen_kw)

# ---------------------------------------------------------------- 5. the Claude path (agent.claude_look, mcp_server)
seen = {}
real_run, real_exe = agent.subprocess.run, agent.claude_exe
agent.subprocess.run = lambda cmd, **k: seen.update(env=k["env"]) or types.SimpleNamespace(returncode=0, stdout="", stderr="")
agent.claude_exe = lambda: str(TMP / "cli" / "claude.exe")
try:
    wd = TMP / "fable-ml-1000"
    agent.claude_look("claude-x", "sys", "state", [forecast5.SPEC], wd, "max", ml_tool="ML5", sleeve_value=30000.0, book=BOOK)
    env_cfg = json.loads((wd / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]["trader"]["env"]
    check("5. claude_look writes the book to book.json and names it in TRADER_BOOK_FILE (CLI env and mcp.json)",
          json.loads((wd / "book.json").read_text(encoding="utf-8")) == BOOK
          and env_cfg.get("TRADER_BOOK_FILE") == seen["env"].get("TRADER_BOOK_FILE") == str(wd / "book.json"), env_cfg)
    (wd / agent.BOOK_LOG).write_text("old\n", encoding="utf-8")
    agent.claude_look("claude-x", "sys", "state", [forecast4.SPEC], wd, "max", ml_tool="ML4", sleeve_value=30000.0)
    env_cfg = json.loads((wd / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]["trader"]["env"]
    check("5. without a book: TRADER_BOOK_FILE empty, and the last look's book.json and forecast5.log are gone",
          env_cfg.get("TRADER_BOOK_FILE") == "" and not (wd / "book.json").exists() and not (wd / agent.BOOK_LOG).exists(), env_cfg)
finally:
    agent.subprocess.run, agent.claude_exe = real_run, real_exe


class FakeServer:
    def __init__(self, name=None):
        self.tools = {}

    def tool(self, description=None):
        def deco(fn):
            self.tools[fn.__name__] = (description, fn)
            return fn
        return deco

    def run(self, *a):
        pass


fake_mcp = {"mcp": types.ModuleType("mcp"), "mcp.server": types.ModuleType("mcp.server"),
            "mcp.server.mcpserver": types.ModuleType("mcp.server.mcpserver")}
fake_mcp["mcp.server.mcpserver"].MCPServer = FakeServer


def mcp(n, **env):
    e = {"TRADER_SUBMIT_FILE": str(TMP / f"m{n}" / "submit.json"), "TRADER_LOG_FILE": str(TMP / f"m{n}" / "research.jsonl"),
         "TRADER_HAS_NEWS": "0", "TRADER_HAS_SCANNER": "0", "TRADER_HAS_STATS": "0", "TRADER_HAS_FORECAST": "1",
         "TRADER_ML_TOOL": "ML5", "TRADER_TEXT": "B", "TRADER_SLEEVE_VALUE": "30000", "TRADER_MAX_GROSS": "none",
         "TRADER_BOOK_FILE": ""} | env
    (TMP / f"m{n}").mkdir(parents=True, exist_ok=True)
    saved = {k: sys.modules.get(k) for k in fake_mcp}
    old_env = {k: os.environ.get(k) for k in e}
    sys.modules.update(fake_mcp)
    os.environ.update(e)
    try:
        spec = importlib.util.spec_from_file_location(f"mcp_ml5_{n}", ROOT / "mcp_server.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    mod._gw = object()
    return mod


real_log5 = forecast5.LOG
try:
    bf = TMP / "book_for_mcp.json"
    bf.write_text(json.dumps(BOOK), encoding="utf-8")
    m = mcp(1, TRADER_BOOK_FILE=str(bf))
    r1 = m.research("forecast", ARGS)
    r2 = m.research("forecast", ARGS)
    rows = [json.loads(x) for x in (TMP / "m1" / "research.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    check("5. MCP (ML5 with a book file): the first forecast result has the line, the second none", MARK in r1 and r1.count(HEAD) == 1 and HEAD not in r2, r1[:300])
    check("5. MCP: research.jsonl stays JSON lines (the trace claude_look reads)", len(rows) == 2 and rows[0]["tool"] == "forecast")
    check("5. MCP: the forecast tool's description is forecast5's, with track_record declared",
          m.server.tools["forecast"][0] == forecast5.SPEC["description"])
    m = mcp(2)
    r = m.research("forecast", ARGS)
    check("5. MCP: no TRADER_BOOK_FILE gives no book and no line (ML5.4: forecast5's record in place of forecast4's)",
          m.BOOK is None and HEAD not in r and r.startswith(CANNED_ML5))
    bad = TMP / "bad_book.json"
    bad.write_text("[1, 2]", encoding="utf-8")
    m = mcp(3, TRADER_BOOK_FILE=str(bad))
    r = m.research("forecast", ARGS)
    blog = (TMP / "m3" / "forecast5.log")
    check("5. MCP: a book file that is not a JSON object gives no line, and forecast5.log says so",
          m.BOOK is None and HEAD not in r and blog.exists() and "not a JSON object" in blog.read_text(encoding="utf-8"))
    m = mcp(4, TRADER_BOOK_FILE=str(TMP / "missing.json"))
    check("5. MCP: a missing book file gives no book and the server still starts",
          m.BOOK is None and "unreadable" in (TMP / "m4" / "forecast5.log").read_text(encoding="utf-8"))
    m = mcp(5, TRADER_ML_TOOL="ML4", TRADER_BOOK_FILE=str(bf))
    F4_CALLS.clear()
    r = m.research("forecast", ARGS)
    check("5. MCP on ML4 with a stray book file: tools.run's guard aside, ML4's run is never given it",
          not r.startswith("error") and HEAD not in r, r[:200])
finally:
    forecast5.LOG = real_log5

# ---------------------------------------------------------------- 6. live.book_for and book_module
M5 = {"ml": True, "ml_tool": "ML5", "model": "base", "last_day": "2026-12-24"}
at = datetime(2026, 11, 30, 10, 0, tzinfo=ET)
b = live.book_for("base-30k-ml", M5, ST, D, live.close_time(D), at)
check("6. book_for: the state's book, today's close, the next session and the look's slot time",
      b == forecast5.book_of(ST, D, close_hhmm="16:00", next_open=date(2026, 12, 1), look_hhmm="10:00"), b)
half = date(2026, 11, 27)
b = live.book_for("x", M5, ST, half, live.close_time(half), datetime(2026, 11, 27, 12, 30, tzinfo=ET))
check("6. book_for on a half day: close 13:00, the next open Mon 30 Nov",
      b["close_hhmm"] == "13:00" and b["next_open"] == "2026-11-30" and b["look_hhmm"] == "12:30", b)
b = live.book_for("x", M5, ST, D, live.close_time(D), datetime(2026, 11, 30, 9, 0, tzinfo=ET))
check("6. book_for at the 09:00 look: look_hhmm 09:00 (the module leaves the next-open sentence off before 09:30)",
      b["look_hhmm"] == "09:00" and forecast5.book_parts(b)["next"] is None, b)
sun = date(2026, 12, 6)
b = live.book_for("x", M5, ST, sun, live.close_time(sun), datetime(2026, 12, 6, 19, 35, tzinfo=ET))
check("6. book_for on a day with no session (a look run by hand on a Sunday or holiday): no look time, so no next-open sentence",
      b is not None and b["look_hhmm"] is None and forecast5.book_parts(b)["next"] is None, b)
last = date(2026, 12, 24)
check("6. book_for on the sleeve's last_day (and after): None (its book is closed that day)",
      live.book_for("x", M5, ST, last, live.close_time(last), datetime(2026, 12, 24, 12, 30, tzinfo=ET)) is None
      and live.book_for("x", M5, ST, date(2026, 12, 28), dtime(16, 0), datetime(2026, 12, 28, 10, 0, tzinfo=ET)) is None
      and live.book_for("x", M5, ST, date(2026, 12, 23), dtime(16, 0), datetime(2026, 12, 23, 15, 30, tzinfo=ET)) is not None)
check("6. book_module: None for ML4, for no tool and for ml false; forecast5 for ML5",
      live.book_module({"ml": True, "ml_tool": "ML4"}) is None and live.book_module({"ml": False, "ml_tool": "ML5"}) is None
      and live.book_module({}) is None and live.book_module(M5) is forecast5)
check("6. book_for for ML4: None", live.book_for("x", {"ml": True, "ml_tool": "ML4"}, ST, D, dtime(16, 0), at) is None)
real_bo = forecast5.book_of
forecast5.book_of = lambda *a, **k: 1 / 0
LOGGED.clear()
try:
    b = live.book_for("base-30k-ml", M5, ST, D, dtime(16, 0), at)
finally:
    forecast5.book_of = real_bo
check("6. book_of raising: None, and live.log says the line is off for this look",
      b is None and LOGGED and "base-30k-ml: book line off for this look" in LOGGED[-1], LOGGED[-1:])
LOGGED.clear()
forecast5.LOG("probe")
check("6. forecast5.LOG goes to live.log (looked up at each call)", LOGGED == ["forecast tool: probe"], LOGGED)
forecast5.LOG = real_log5

# ---------------------------------------------------------------- 7. the look record keeps the book in its state
real_live_dir = live.LIVE
live.LIVE = TMP / "live"
try:
    st = dict(ST, book=BOOK)
    now = datetime(2026, 11, 30, 10, 0, tzinfo=ET)
    live.record_look(now, "base-30k-ml", dict(M5, effort="high"), "STATE", st, None, [], [], [], True)
    rec = json.loads((TMP / "live" / "2026-11-30" / "base-30k-ml-1000.json").read_text(encoding="utf-8"))
    check("7. the look record's state has the book, so a line can be rebuilt", rec["state"]["book"] == BOOK
          and forecast5.book_parts(rec["state"]["book"])["hist"] == MARK and rec["ml_tool"] == "ML5.4")
finally:
    live.LIVE = real_live_dir

# ---------------------------------------------------------------- 8. live.py's own wiring (source)
src = (ROOT / "live.py").read_text(encoding="utf-8")
b0 = src.index("        def build(name, meta, orders=None):")
b1 = src.index("            return world, text, st, system, rows, sp", b0)
build_src = src[b0:b1]
check("8. build sets st['book'] from book_for for a sleeve whose module draws a book, after the state and the check context",
      'st["book"] = book_for(name, meta, st, today, close, at_slot)' in build_src
      and build_src.index("st[\"book\"] = book_for") > build_src.index("check_ctxs[name] = checks.context")
      and build_src.index("st[\"book\"] = book_for") > build_src.index("text, st, feats = trader.state_text"))
check("8. the three look calls pass book=st.get(\"book\")", src.count('book=st.get("book")') == 3
      and 'context=inkling.context_of(meta), book=st.get("book"))' in src
      and 'context=look_ctx, book=st.get("book"))' in src   # 30 Nov: the context as look_context checked it
      and 'outside_hours=outside_hours_of(meta),\n                                                book=st.get("book"))' in src)
check("8. text_ab_test's pin is intact", 'sleeve_value=st["value"], look=(name, now.isoformat())' in src)
check("8. the Claude path copies the tool server's forecast5.log into live.log", "agent.BOOK_LOG" in src)

# ---------------------------------------------------------------- 9. compute_versions: one compute for ML4 and ML5
import forecast as f2                          # noqa: E402
calls = []
real = (f2.compute, forecast4.compute, forecast5.compute, paper.sleeves)
f2.compute = lambda: calls.append("ML2") or ("20261127", {"SPY": 1})
shared = lambda: calls.append("ML4/5") or ("20261127", {"SPY": 1, "QQQ": 2})
forecast4.compute = forecast5.compute = shared
try:
    paper.sleeves = lambda: {"a": {"ml": True, "ml_tool": "ML4"}, "b": {"ml": True, "ml_tool": "ML5"}}
    LOGGED.clear()
    failed = live.compute_versions()
    check("9. ML4 and ML5 in use: the shared compute runs once, and the log says ML5 has ML4's file",
          calls == ["ML2", "ML4/5"] and failed == [] and any("ML5.4" in x and "computed above" in x for x in LOGGED), (calls, LOGGED))
    calls.clear()
    paper.sleeves = lambda: {"b": {"ml": True, "ml_tool": "ML5"}}
    LOGGED.clear()
    live.compute_versions()
    check("9. ML5 alone: ML2, then ML5's own compute, logged as ML5.4", calls == ["ML2", "ML4/5"]
          and any("forecasts for the ML arm (ML5.4): as of 20261127, 2 symbols" in x for x in LOGGED), LOGGED)
finally:
    f2.compute, forecast4.compute, forecast5.compute, paper.sleeves = real

forecast4.run = _real_f4_run
print(f"\n{N[0]} checks, {len(FAILS)} failed" + (": " + "; ".join(FAILS) if FAILS else ""))
print("ALL OK" if not FAILS else "FAILED")
sys.exit(1 if FAILS else 0)
