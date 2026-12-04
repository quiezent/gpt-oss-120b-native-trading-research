"""place_failed at live.look()'s two act call sites (Week 8, 29 Nov), on fakes (parallel_look_test.py's shape): no gateway,
no Tinker, no Claude CLI; the look's real record (record_look) writes into a temp folder, never the live ledgers.
- gpt-oss: one sleeve's act raises a GatewayError at its quote read; the other sleeves still place and are recorded; the
  failed sleeve's record gets place_failed and its notes; its line is kept, the next look shows it once after its own notes
  (live_user's after_notes) and its record clears it.
- Claude: one sleeve's placing world fails on the gateway (the link: stage setup), one's act raises at its book read (a desk fault:
  recorded, no line tonight); a third Claude sleeve still places.

    python pf_look_test.py
"""
import contextlib
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
import agent  # noqa: E402
import close_only as co  # noqa: E402
import live  # noqa: E402
import paper  # noqa: E402
import tools  # noqa: E402
import trader  # noqa: E402

THINK = "<|channel|>analysis<|message|>Reasoning.<|end|><|start|>assistant"
SUBMIT = THINK + ('<|channel|>commentary to=functions.submit <|constrain|>json<|message|>'
                  '{"place": [{"symbol": "A", "action": "BUY", "quantity": 1, "type": "MKT"}], "cancel": [], "notes": "n"}<|call|>')
CALL = {"place": [{"symbol": "A", "action": "BUY", "quantity": 1, "type": "MKT"}], "cancel": [], "notes": "n"}
ok, lines = [], []


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + ("" if good else f": {str(detail)[:700]}"))


class GatewayError(Exception):
    pass


class FakeGW:
    def __getattr__(self, name):
        return lambda *a, **k: []


CONNECT_FAILS = set()                       # Claude sleeves whose placing world cannot be set up (its 2nd world)
made = {}
gw_calls = []


@contextlib.contextmanager
def fake_gateway():
    gw_calls.append(1)
    yield FakeGW()


class FakeData:
    dates = ["20261110"]

    def __init__(self, **k):
        pass

    def table_rows(self, d, extra=None):
        return ["A"], None


RAISE = {"s1": "quotes", "c1": "book"}
placed, recorded, users = [], {}, []


class FakeWorld:
    def __init__(self, gw, name, data):
        made[name] = made.get(name, 0) + 1
        if name in CONNECT_FAILS and made[name] == 2:   # the placing world (the 1st is the state's): the gateway fails
            raise GatewayError("502: Couldn't connect to IB Gateway (test)")
        self.gw, self.name = gw, name

    def symbols_in_play(self):
        return []

    def act(self, call):
        stage = RAISE.get(self.name)
        if stage:                           # as trader.PaperWorld.act leaves itself when it raises before any order
            self.act_notes, self.act_stage = [f"cancel tt-{self.name}-x: GatewayError: 1100 (test)"], stage
            self.act_refused, self.act_rows, self.act_at, self.act_order = set(), {}, None, [0]
            if stage == "quotes":
                raise GatewayError("1100: Connectivity between IBKR and Trader Workstation has been lost.")
            raise ValueError("torn fills line (test)")
        placed.append(self.name)
        return ["placed"]


real_finish = live.finish


def spy_finish(now, name, meta, text, st, call, trace, notes, rows, dry_run, cost=None, secs=None, words=None, **k):
    recorded[name] = {"call": call, "notes": notes, "pf": k.get("place_failed"), "error": any("error" in t for t in trace),
                      "shown": list(st.get("place_failed_lines") or [])}
    real_finish(now, name, meta, text, st, call, trace, notes, rows, dry_run, cost=cost, secs=secs, words=words, **k)


class FakeSC:
    def __init__(self, name):
        self.name = name


class FakeService:
    def __init__(self, **k):
        pass

    def create_sampling_client(self, base_model=None, model_path=None):
        return FakeSC(model_path)


def fake_sample_once(sc, renew, model_input, params, trace, step):
    import types
    toks = list(trader.tokenizer().encode(SUBMIT, add_special_tokens=False))
    return types.SimpleNamespace(sequences=[types.SimpleNamespace(tokens=toks, stop_reason="stop")]), sc


TMP = Path(tempfile.mkdtemp())
MARKER = TMP / "LOOKING"
sleeves = {f"s{i}": {"model": f"m-s{i}", "start_cash": 30000} for i in range(3)}
sleeves.update({f"c{i}": {"model": "claude-fable-5-2", "start_cash": 30000} for i in range(3)})
patches = [
    (paper, "sleeves", lambda: sleeves), (paper, "sync_fills", lambda gw: None), (paper, "book", lambda *a, **k: {"positions": {}}),
    (paper, "ORDERS", TMP / "orders.jsonl"), (paper, "NOTES", TMP / "notes.json"),
    (live, "LIVE", TMP), (live, "MEMO", TMP / "memo.json"), (live, "PF_FILE", TMP / "place_failed.json"),
    (live, "gateway", fake_gateway), (live, "reconcile", lambda gw: {}), (live, "ml2_guard", lambda: None),
    (live, "open_whatif", lambda: (None, False)), (live, "LOOKING", MARKER), (live, "LOOP", TMP / "LOOP.json"),
    (live, "close_only_guard", lambda now: None), (live, "co_all", lambda gw, sleeves, rows=None: None),
    (live, "account_margin", lambda gw: None),
    (live, "finish", spy_finish), (live, "log", lambda m: lines.append(m)), (live, "load_memo", lambda n: {}),
    (live, "sessions_left", lambda t: 5), (live.ml_tools, "unknown", lambda s: []), (live.rates, "line", lambda now: ""),
    (live.tinker, "ServiceClient", FakeService), (tools, "available", lambda gw: []),
    (agent, "sample_once", fake_sample_once), (agent, "claude_look", lambda *a, **k: (dict(CALL), [{"step": 1}])),
    (trader, "Data", FakeData), (trader, "PaperWorld", FakeWorld),
    (trader, "state_text", lambda world, data, d, header=None, live=None, book=False, cash_clause=False:
        ("state", {"value": 30000, "events": []}, None)),
    (trader, "goal_line", lambda *a, **k: "goal"),
    (trader, "live_user", lambda *a, **k: users.append(list(k.get("after_notes") or [])) or "user"),
    (trader, "live_steps", lambda ml, **k: ""), (trader, "live_system", lambda *a, **k: "system"),
]
saved = [(m, a, getattr(m, a)) for m, a, _ in patches]
for m, a, v in patches:
    setattr(m, a, v)
co_v2 = co.V2
try:
    CONNECT_FAILS.add("c0")
    live.look(dry_run=False)
    kept = json.loads(live.PF_FILE.read_text(encoding="utf-8")) if live.PF_FILE.exists() else {}
    pf, pfc0, pfc1 = ((recorded.get(s) or {}).get("pf") or {} for s in ("s1", "c0", "c1"))
    check("the other sleeves still placed and were recorded, with no place_failed", sorted(placed) == ["c2", "s0", "s2"]
          and all(recorded.get(s) and recorded[s]["pf"] is None and recorded[s]["notes"] == ["placed"] for s in ("s0", "s2", "c2")),
          (placed, {k: v["pf"] for k, v in recorded.items()}))
    check("gpt-oss: the failed sleeve is recorded with its decision, act's notes and place_failed (the link, at quotes)",
          recorded.get("s1") and recorded["s1"]["call"] and recorded["s1"]["notes"] == ["cancel tt-s1-x: GatewayError: 1100 (test)"]
          and pf.get("link") is True and pf.get("stage") == "quotes" and pf.get("not_sent") == ["BUY 1 A MKT"]
          and recorded["s1"]["error"], recorded.get("s1"))
    check("Claude: a GatewayError setting up the placing world is the link (stage setup), recorded, its line kept",
          pfc0.get("link") is True and pfc0.get("stage") == "setup" and pfc0.get("not_sent") == ["BUY 1 A MKT"]
          and kept.get("c0") == pfc0.get("lines") and len(pfc0["lines"]) == 1, pfc0)
    check("Claude: a raise at the book read is a desk fault: recorded with act's notes, its form-A line kept",
          pfc1.get("link") is False and pfc1.get("stage") == "book" and pfc1.get("form") == "A" and len(pfc1.get("lines") or []) == 1
          and "a fault in the trading desk's software stopped your orders before any was sent" in pfc1["lines"][0]
          and recorded["c1"]["notes"] == ["cancel tt-c1-x: GatewayError: 1100 (test)"] and kept.get("c1") == pfc1["lines"], pfc1)
    check("gpt-oss: its line is kept for the next look, and live.log says so",
          kept.get("s1") == pf.get("lines") and len(pf["lines"]) == 1
          and "the link to the broker failed before your orders were sent" in pf["lines"][0]
          and any(m.startswith("s1: placing failed (GatewayError: 1100") and "the link" in m for m in lines), (kept, lines[-5:]))
    check("each look record was written in the temp folder", len(list(TMP.glob("*/*.json"))) == 6, list(TMP.glob("*/*")))
    users.clear()
    RAISE.clear()
    CONNECT_FAILS.clear()
    recorded.clear()
    live.look(dry_run=False)
    check("the next look shows each line once, after the sleeve's own notes, and its record clears it",
          recorded["s1"]["shown"] == pf["lines"] and recorded["c0"]["shown"] == pfc0["lines"]
          and recorded["c1"]["shown"] == pfc1["lines"] and all(not recorded[s]["shown"] for s in ("s0", "s2", "c2"))
          and sorted(map(tuple, users)) == sorted([tuple(pf["lines"]), tuple(pfc0["lines"]), tuple(pfc1["lines"])] + [()] * 3)
          and all(json.loads(live.PF_FILE.read_text(encoding="utf-8")).get(s) == [] for s in ("s1", "c0", "c1")),
          (users, recorded))
    users.clear()
    live.look(dry_run=False)
    check("a third look shows nothing", users == [[]] * 6, users)
finally:
    for m, a, v in saved:
        setattr(m, a, v)
    co.V2 = co_v2
print("ALL OK" if all(ok) else f"FAILED ({ok.count(False)})")
sys.exit(0 if all(ok) else 1)
