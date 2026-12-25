"""agent.LOOK_FIXES (22 Dec 2026, for January): a whole decision is read however its message ends, an empty submit the loop opened is
asked about once, and a turn too long to keep leaves its call. On scripted turns with the real tokenizer; switch off, every
request, trace and decision equal main f099a3db's. Offline (the gpt-oss tokenizer from the local cache; no gateway, no Tinker).

    python look_fixes_test.py
"""
import importlib.util
import json
import random
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import agent
import checks
import tools
import trader

ok = []
real_run, real_sample = tools.run, agent.sample_once


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {detail}" if detail and not good else ""))


def committed(rev):
    src = subprocess.run(["git", "show", f"{rev}:agent.py"], capture_output=True, text=True, encoding="utf-8",
                         cwd=Path(__file__).resolve().parent).stdout
    f = Path(tempfile.mkdtemp()) / f"agent_{rev}.py"
    f.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"agent_{rev}", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OLD = committed("f099a3db")
tok = trader.tokenizer()
enc = lambda s: list(tok.encode(s, add_special_tokens=False))
OPEN, A, GLUE, END = agent.SUBMIT_OPEN(), agent.ANALYSIS_OPEN(), agent.REASON_GLUE(), agent.END_TOKEN()
CTX = agent.CONTEXT
NAMES = {"submit", "check_orders", "quote", "news", "tape"}
check("the switch is off in the module", agent.LOOK_FIXES is False)

# ================================================================ 1. reading a decision
ORDER = {"symbol": "SPY", "action": "SELL", "quantity": 100, "type": "MKT", "tif": "DAY"}
SUB = {"place": [ORDER], "cancel": ["tt-x-1"], "notes": "plan"}
J = json.dumps(SUB, indent=2)
read = lambda text, whole=True, stop="stop": agent.parse_any(enc(text), stop, NAMES, whole=whole)
final = lambda body, term="<|return|>", ch="final": f"<|channel|>analysis<|message|>Thinking.<|end|><|start|>assistant<|channel|>{ch}<|message|>{body}{term}"

check("a final message that is the submit and ends in <|call|>: read as the submit; refused with the switch off (cand4, 8 Dec 15:30)",
      read(final(J, "<|call|>")) == ("TOOL", "submit", SUB)
      and read(final(J, "<|call|>"), False) == ("MALFORMED", None, "call to undeclared tool None"), read(final(J, "<|call|>")))
check("the same on the commentary channel, and with a <|constrain|>json header",
      read(final(J, "<|call|>", "commentary")) == ("TOOL", "submit", SUB)
      and read(f"<|channel|>commentary <|constrain|>json<|message|>{J}<|call|>") == ("TOOL", "submit", SUB))
check("<|call|> and only \"place\": it may be a check without its name, so it stays refused",
      read(final(json.dumps({"place": [ORDER]}), "<|call|>"))[0] == "MALFORMED")
check("<|return|> and only \"place\": the submit, as before", read(final(json.dumps({"place": [ORDER]}))) == ("TOOL", "submit", {"place": [ORDER]})
      == read(final(json.dumps({"place": [ORDER]})), False))
BESIDE = '{\n "place": [],\n "cancel": [\n  "tt-x-1",  // SPY SELL 30 STP (protective stop)\n  "tt-x-2"   /* QQQ stop */\n ],\n "notes": "see http://x"\n}'
WANT = {"place": [], "cancel": ["tt-x-1", "tt-x-2"], "notes": "see http://x"}
for how, text in (("a final message", final(BESIDE)), ("a final message ended by <|call|>", final(BESIDE, "<|call|>")),
                  ("a submit call", f"<|channel|>commentary to=functions.submit <|constrain|>json<|message|>{BESIDE}<|call|>")):
    check(f"labels beside values in {how}: read; not with the switch off", read(text) == ("TOOL", "submit", WANT) and read(text, False)[0] != "TOOL",
          read(text))
for c in ("// keep this? Actually no", "// SPY ... we need to decide", "// SPY…", "/* SPY? */"):
    t = f"<|channel|>commentary to=functions.submit <|constrain|>json<|message|>" + '{"place": [], "cancel": [\n"tt-x-1" ' + c + '\n], "notes": ""}<|call|>'
    check(f"a draft stays refused: {c!r}", read(t)[0] == "MALFORMED")
ASKS = '{\n "place": [\n  // No new orders for the longs.\n  // PDD? small loss, skip.\n  ' + json.dumps(ORDER) + '\n ],\n "cancel": [],\n "notes": "n"\n}'
WANT_A = {"place": [ORDER], "cancel": [], "notes": "n"}
lastly = lambda text, last=True: agent.parse_any(enc(text), "stop", NAMES, whole=True, last=last)
text = f"<|channel|>commentary to=functions.submit <|constrain|>json<|message|>{ASKS}<|call|>"
check("a question in a comment alone on its line, in a submit call: read on the look's last try only (cand3d-ml, 17 Dec 10:00)",
      lastly(text) == ("TOOL", "submit", WANT_A) and lastly(text, False)[0] != "TOOL" and read(text, False)[0] != "TOOL", lastly(text))
for c in ("// placeholder? maybe XBI", "/* keep? */"):
    check(f"beside a value a question refuses it on the last try too: {c}", lastly('<|channel|>commentary to=functions.submit <|constrain|>json<|message|>{"place": [], "cancel": [\n"tt-1" ' + c + '\n], "notes": ""}<|call|>')[0] == "MALFORMED")
check("and a \"...\" does wherever it stands", lastly('<|channel|>commentary to=functions.submit <|constrain|>json<|message|>{"place": [\n// ... the other stops\n], "cancel": [], "notes": ""}<|call|>')[0] == "MALFORMED")
for key, arg in (("name", "arguments"), ("function", "arguments"), ("call", "args")):
    for tool in ("quote", "functions.quote"):
        env = json.dumps({key: tool, arg: {"symbols": ["SPY"]}})
        got = [read(final(env, t, ch)) for t in ("<|call|>", "<|return|>") for ch in ("final", "commentary")]
        check(f"an envelope that names its tool ({key}, {arg}, {tool}): that tool's call, whichever token ends it",
              got == [("TOOL", "quote", {"symbols": ["SPY"]})] * 4, got)
check("an envelope with the submit inside: the submit; with a malformed one inside: refused",
      read(final(json.dumps({"name": "functions.submit", "arguments": SUB}))) == ("TOOL", "submit", SUB)
      and read(final(json.dumps({"name": "submit", "arguments": {"orders": []}})))[0] == "FINAL")
check("an envelope that names no tool of the look, or has a third key: not read",
      read(final(json.dumps({"name": "functions.buy", "arguments": {}}), "<|call|>"))[0] == "MALFORMED"
      and read(final(json.dumps({"name": "quote", "arguments": {}, "why": "x"})))[0] == "FINAL")
# the review of 22 Dec (66,475 recorded turns): what the first version read and should not have, or refused and should have read
CHAIN = "".join(f'<|channel|>commentary<|message|>{x}<|end|><|start|>assistant' for x in ('{"limit": 5}', '{"symbols": ["SPY"]}'))
for how, t in (("ending in the submit", CHAIN + final(json.dumps(SUB))), ("ending in the submit, <|call|>", CHAIN + final(json.dumps(SUB), "<|call|>")),
               ("ending in a research call", CHAIN + final(json.dumps({"name": "quote", "arguments": {"symbols": ["SPY"]}}), "<|call|>"))):
    check(f"a chain of calls that never ran, {how}: read as with the switch off (cand3d-ml, 16 Dec 10:00)", read(t) == read(t, False), read(t))
check("a call that names its tool after such a chain is that call, as before", read(CHAIN + '<|channel|>commentary to=functions.quote <|constrain|>json<|message|>{"symbols": ["SPY"]}<|call|>')
      == ("TOOL", "quote", {"symbols": ["SPY"]}))
CHECK = {"place": [ORDER], "cancel": ["tt-1"]}
check("a check that lost its name, with \"cancel\": refused, not sent as the decision", read(final(json.dumps(CHECK), "<|call|>"))[0] == "MALFORMED")
for k, v in (("tool_call", "check_orders"), ("action", "check_orders"), ("status", "draft"), ("dry_run", True), ("function_call", {"name": "check_orders"})):
    got = [read(final(json.dumps(d), "<|call|>", ch))[0] for d in ({k: v, **SUB}, {**SUB, k: v}) for ch in ("final", "commentary")]
    check(f"a form without a name that ends in <|call|> and says more than the submit's three keys ({k}): refused", got == ["MALFORMED"] * 4, got)
check("  one that names the submit is read", all(read(final(json.dumps({k: "submit", **SUB}), "<|call|>"))[:2] == ("TOOL", "submit") for k in ("name", "tool", "recipient_name")))
check("a form that names another tool beside its orders is no submit", all(read(final(json.dumps({"name": "check_orders", **CHECK, "notes": "x"}), e))[:2] != ("TOOL", "submit")
                                                                          for e in ("<|call|>",)))
for c in ("// optional", "// if short available", "// do not send", "// same for AMD and NVDA"):
    for w, b in (("beside an order", '{"place": [\n{"symbol": "SPY", "action": "BUY", "quantity": 10, "type": "MKT"} %s\n], "cancel": [], "notes": "n"}'),
                 ("beside a number", '{"place": [\n{"symbol": "SPY", "action": "BUY",\n"quantity": 10, %s\n"type": "MKT"}\n], "cancel": [], "notes": "n"}')):
        check(f"{c} {w}: refused, as with the switch off", read(final(b % c, "<|call|>"))[0] == "MALFORMED")
check("30000//600 is no number", read(final('{"place": [{"symbol": "SPY", "action": "BUY", "type": "MKT",\n"quantity": 30000//600\n}], "cancel": [], "notes": "n"}', "<|call|>"))[0] == "MALFORMED")
check("a label that names the order a ref stands for is read", read(final('{"place": [], "cancel": [\n"tt-1", // SELL 10 SPY STP\n"tt-2"  // BUY 5 QQQ\n], "notes": "n"}', "<|call|>"))
      == ("TOOL", "submit", {"place": [], "cancel": ["tt-1", "tt-2"], "notes": "n"}))
for c in ("// keep trailing XLU unchanged", "// keep this one", "// do not cancel", "// don't cancel", "// optional", "// if filled", "// leave it"):
    check(f"a ref its comment takes back is not cancelled: {c}", read(final('{"place": [], "cancel": [\n"tt-1", %s\n"tt-2"\n], "notes": "n"}' % c, "<|call|>"))[0] == "MALFORMED")
for lab in ("Do not submit this:", "Draft (not final):", "Example only:", "If CPI is hot:"):
    t = f"{lab}\n```json\n{json.dumps(SUB)}\n```"
    check(f"a heading that takes the decision back is asked again: {lab}", read(final(t))[0] == "FINAL" and read(final(t, "<|call|>"))[0] == "MALFORMED")
for k in ("tool", "recipient_name"):
    check(f"a check named under \"{k}\" is no submit; a submit named so is", read(final(json.dumps({k: "check_orders", **CHECK, "notes": "x"}), "<|call|>"))[0] == "MALFORMED"
          and read(final(json.dumps({k: "functions.submit", "arguments": SUB}), "<|call|>")) == ("TOOL", "submit", SUB))
for lab in ("**Submit order**", "**Orders submitted**"):
    t = f"{lab}\n\n```json\n{json.dumps(SUB)}\n```"
    check(f"{lab} and a code fence before a whole decision: read; refused with the switch off", read(final(t)) == ("TOOL", "submit", SUB) and read(final(t), False)[0] == "FINAL")
check("a longer sentence before it: not read", read(final(f"I think this is what I would do now:\n```json\n{json.dumps(SUB)}\n```"))[0] == "FINAL")
# the last review of 22 Dec: a heading must announce the decision, a form may name no other tool, a comment at a ref must name its order
UNDER = lambda lab: [final(b, e) for b in (f"{lab}\n\n```json\n{J}\n```", f"{lab}\n{J}") for e in ("<|return|>", "<|call|>")]
SENT, OLD_READ = ("TOOL", "submit", SUB), lambda t: OLD.parse_any(enc(t), "stop", NAMES)
labs = ("Submit", "**Submit**", "### Submit order:", "**Submit Orders**", "Submitted order", "**Submitted orders:**", "# Order submission", "Order submitted",
        "**Orders submitted:**", "order placed", "**Orders placed**")
got = [(lab, t[-60:]) for lab in labs for t in UNDER(lab) if not read(t) == lastly(t) == SENT]
check("a heading that announces the decision is read past, with a code fence or without, whichever token ends the message", not got, got[:3])
labs = ("**Check orders**", "check_orders:", "Orders to check:", "**Proposed orders**", "Rejected orders:", "Withdrawn orders:", "**Skip these**", "Orders for tomorrow:",
        "Wait for CPI, then:", "Draft:", "Not final:", "Do not send:", "Orders", "Submit?", "Submit later:", "Orders not submitted", "Submit order if hot")
got = [(lab, t[-60:]) for lab in labs for t in UNDER(lab) if "TOOL" in (read(t)[0], lastly(t)[0])]
check("any other heading is asked about, on the last try too", not got, got[:3])
FENCED = lambda word: [final(f"{lab}```{word}\n{J}\n```", e) for lab in ("", "**Submit**\n\n") for e in ("<|return|>", "<|call|>")]
got = [(w, t[-60:]) for w in ("", "json", " json", "JSON", "jsonc", "json5", "submit") for t in FENCED(w) if not read(t) == lastly(t) == SENT]
check("a code fence that names JSON, the submit or nothing is read past, under a heading or alone", not got, got[:3])
got = [(w, t[-60:]) for w in ("check_orders", " check_orders", "draft", "proposed", "text", "functions.check_orders", "json draft") for t in FENCED(w) if "TOOL" in (read(t)[0], lastly(t)[0])]
check("the orders in a fence that names anything else are asked about", not got, got[:3])
KEYS = ("tool", "name", "function", "call", "to", "recipient", "recipient_name", "tool_name", "function_name")
FORMS = {tool: [final(json.dumps({k: v, **SUB})) for k in KEYS for v in (tool, {"name": tool})] for tool in ("check_orders", "functions.quote", "submit", "functions.submit", "Submit")}
check("a form that names another tool beside its orders, under any key, is no submit, <|return|> or not; one that names the submit is",
      all(read(t)[0] == ("TOOL" if "ubmit" in tool else "FINAL") for tool, ts in FORMS.items() for t in ts), [(tool, read(t)[0], t[80:140]) for tool, ts in FORMS.items() for t in ts][:3])
FORMS["both"] = [final(json.dumps({a: "submit", b: "check_orders", **SUB})) for a in KEYS for b in KEYS if a != b]
check("  nor is one with two names of which one is another tool's", all(read(t)[0] == "FINAL" for t in FORMS["both"]))
texts = [t for lab in labs for t in UNDER(lab)] + sum(FORMS.values(), [])
bodies = [t[t.rindex("<|message|>") + 11:t.rindex("<|")] for t in texts]
got = [t[-90:] for t, b in zip(texts, bodies) if read(t, False) != OLD_READ(t) or agent.submit_in(b) != OLD.submit_in(b)]
check("with the switch off, and in submit_in as Inkling calls it, each of these is read as main reads it", not got and sum(map(bool, map(OLD.submit_in, bodies))) > 30, got[:3])
REFS = '{"place": [], %s"cancel": [\n"tt-1",%s\n%s"tt-2"%s\n%s], "notes": "n"}'
AT = {"beside": lambda c: ("", "", "", " " + c, ""), "beside the one before": lambda c: ("", " " + c, "", "", ""), "above": lambda c: ("", "", c + "\n", "", ""),
      "two lines above": lambda c: ("", "", c + "\n// NVDA stop\n", "", ""), "under the last": lambda c: ("", "", "", "", c + "\n"),
      "under a label beside the last": lambda c: ("", "", "", " // NVDA stop", c + "\n"), "over the list's key": lambda c: ("\n" + c + "\n", "", "", "", "")}
WAYS = (lambda b: f"<|channel|>commentary to=functions.submit <|constrain|>json<|message|>{b}<|call|>", final, lambda b: final(b, "<|call|>"))
at_ref = lambda c: [(where, how(REFS % f(c))) for where, f in AT.items() for how in WAYS]
BOTH = ("TOOL", "submit", {"place": [], "cancel": ["tt-1", "tt-2"], "notes": "n"})
HAS = {"tt-1": "NVDA", "tt-2": "NVDA"}                       # the look's open orders
knows = lambda text, last=False, orders=HAS: agent.parse_any(enc(text), "stop", NAMES, whole=True, last=last, orders=orders)
for c in ("// stop", "// old limit order", "// NVDA stop", "// NVDA trailing stop (no longer needed)", "// no longer needed", "// will be replaced",
          "/* entry, replaced by close order */", "// NVDA SELL 10 STP stop-loss @ $170.50", "// Cancel the old NVDA stop-buy at 170", "// exit order for NVDA",
          "// NVDA MOC", "// NVDA 15\u2010share trailing\u2011stop (5\u202f% trail)", "// Refs of open orders to cancel."):
    got = [(where, read(t)) for where, t in at_ref(c) if not read(t) == lastly(t) == knows(t) == BOTH]
    check(f"a comment that does no more than name the order is a label, wherever it stands at a ref: {c}", not got, got[:2])
for c in ("// hold", "// stays", "// kept", "// leaving this stop as is", "// skip", "// ignore", "// still needed", "// no need to cancel", "// when the exit fills",
          "// NVDA stop, same as before", "// XLU trailing: retain", "// maintain this order", "// NVDA stop remains", "// wait", "// cancel later", "// pending order",
          "// cancel once filled", "// cancel after CPI", "// might cancel", "// could cancel", "// we want this stop", "// we need this stop", "// no change to this order",
          "// NVDA stop, fine as is", "// do not cancel:", "/* keep NVDA */", "// HOLD", "// I would think so", "// the old one", "// x",
          "// NVDA stop good", "// trailing stop in force", "// NVDA stop: no action", "// stop order in place", "// NVDA stop in position", "// NVDA stop active",
          "// NVDA stop: valid", "// NVDA stop working", "// trailing stop protects the gain", "// cancel only on break of 170", "// cancel tomorrow", "// cancel at 15:30", "// exit at 15:30",
          "// cancel at 170", "// Cancel on 24", "// nothing to cancel", "// avoid cancelling NVDA stop", "// NVDA stop?", "// GOOD", "// VALID", "// NVDA stop GOOD",
          "// NVDA stop \u2713", "// 170", "// the", "//",
          "// cancel stop on exit", "// exit on 1/8", "// cancel order on day 5", "// NVDA stop will be replaced on 1/8", "// stop on", "// NVDA trailing stop on.",
          "// cancel no longer needed", "// no longer needed to cancel"):
    got = [(where, t[-90:]) for where, t in at_ref(c) if "TOOL" in (read(t)[0], lastly(t)[0], knows(t)[0], knows(t, True)[0])]
    check(f"any other comment at a ref: nothing is cancelled, the look is asked again: {c}", not got, got[:2])
got = [(where, knows(t)) for where, t in at_ref("// NVDA") if knows(t) != BOTH or "TOOL" in (read(t)[0], lastly(t)[0])]
check("the symbol alone names the order too, where the look's open orders are known", not got, got[:2])
for c in ("// TSLA stop", "// cancel the existing trailing-stop sell on CCL", "// stop LIVE", "// cancel order EOD", "// ON stop"):
    got = [(where, t[-90:]) for where, t in at_ref(c) if "TOOL" in (knows(t)[0], knows(t, True)[0]) or not read(t) == knows(t, orders={"tt-9": "NVDA"}) == BOTH]
    check(f"a word that is not its ref's own symbol is asked about; at a ref that is no open order the words alone decide: {c}", not got, got[:2])
TWO = {"tt-1": "NVDA", "tt-2": "BRK B"}
got = [knows(how(REFS % x), orders=TWO)[0] for x in (("", " // NVDA stop", "", " // BRK.B stop", ""), ("", "", "// BRK B stop\n", "", ""), ("\n// old NVDA order\n", "", "", "", "// BRK B\n"),
                                                   ("", " // BRK B stop", "", " // NVDA stop", ""), ("", "", "// NVDA stop\n", "", ""), ("", "", "", "", "// NVDA stop\n")) for how in WAYS]
check("each comment is held to its own ref: the one on its line, else the next, else the last; over the key, to any", [x == "TOOL" for x in got] == [True] * 9 + [False] * 9, got)
INSIDE = '{"name": "submit", "arguments": {"place": [], "cancel": ["tt-9"], "cancel": [\n"tt-1",\n// good stop\n"tt-2"\n], "notes": "n"}}'
check("also in an envelope, and in a second list", [x[0] for x in (read(final(INSIDE)), read(final(INSIDE.replace("good", "old"))))] == ["FINAL", "TOOL"])
check("a comment above anything else is read past in a submit call, as before", read(WAYS[0]('{"place": [\n// hold the rest\n%s\n],\n// keep SPY\n"cancel": [], "notes": "n"}' % json.dumps(ORDER)))
      == ("TOOL", "submit", {"place": [ORDER], "cancel": [], "notes": "n"})
      and read(WAYS[0]('{"cancel": [\n"tt-1"  // NVDA stop\n],\n// New orders: hold the rest\n"place": [],\n// Notes to yourself.\n"notes": "n"}'))
      == ("TOOL", "submit", {"cancel": ["tt-1"], "place": [], "notes": "n"}))
AWAY = '{%s"place": [\n%s' + json.dumps(ORDER) + ',\n%s' + json.dumps(ORDER) + '\n],\n"cancel": [\n"tt-1",  // NVDA stop\n"tt-2"\n],\n%s"notes": "n"%s}'
for c in ("// DRAFT - not final, check the prices first", "/* Do not send yet. */", "// optional: only if CPI is cool", "// keep the NVDA stop after all", "// New longs"):
    texts = [AWAY % tuple(("\n" + c + "\n" if k in (0, 4) else c + "\n") if i == k else "" for i in range(5)) for k in range(5)]
    got = [(k, e) for k, b in enumerate(texts) for e in ("<|return|>", "<|call|>") if "TOOL" in (knows(final(b, e))[0], knows(final(b, e), True)[0])]
    check(f"in a closing message a comment away from the refs is asked about, whatever it says and on the last try too, as before LOOK_FIXES: {c}",
          not got and all(OLD.parse_any(enc(final(b)), "stop", NAMES)[0] == "FINAL" for b in texts), got)

check("words around the JSON, two objects, a template: not read", all(read(final(b))[0] == "FINAL" for b in (
      "I would submit the following list of orders now:\n" + J, J + "\nThese orders cut the risk.", J + "\n" + J,
      json.dumps({"place": [{"symbol": "...", "action": "BUY"}], "cancel": [], "notes": "..."}))))
check("a call from the analysis channel, a cut answer, no JSON: as before", read(f"<|channel|>analysis<|message|>{J}<|call|>")[0] == "MALFORMED"
      and read(final(J, ""), stop="length")[0] == "MALFORMED" and read(final("I hold."))[0] == "FINAL" and read(final("I hold.", "<|call|>"))[0] == "MALFORMED")
slow = []                                                   # the look runs beside the other sleeves': no message may hold them up (the
for u in ("`", "``` ", "/", "// b\n", '"a" // b\n', '"', "{", "[", " ", "\n", "\\", "/*", "// stop\n", '"tt-1", // stop\n',      # verifier, 22 Dec: 31,000 backticks took 11.7 s)
          '"cancel": ', '"cancel": ["tt-1", // stop\n', '// stop\n"cancel": ["tt-1"], ', "cancel "):
    run = u * (31000 // len(u))
    for t in (run + J, run + " so: " + J, J + run, J + run + " so.", J[:-1] + ', "z": ' + run + "}", J[:-1] + ', "z": ' + run + " so }", run):
        t0 = time.perf_counter()
        got = agent.whole_call(t, {"submit", "quote", "check_orders"}, ended_call=True, last=True, orders=HAS)
        slow += [(u, round(time.perf_counter() - t0, 2))] * (time.perf_counter() - t0 > 1.0)
check("a message of 31,000 odd characters is read or refused in under a second", not slow, slow[:4])
check("without a submit in the look's tools a whole submit is not read", agent.parse_any(enc(final(J, "<|call|>")), "stop", {"quote"}, whole=True)[0] == "MALFORMED")

# ================================================================ 2. looks on scripted turns
FILLER, BASE_P = enc(" the")[0], []


class PromptR:                                              # the prompt as a list of n tokens
    def __init__(self, *a, **k):
        pass

    def create_conversation_prefix_with_tools(self, specs, system):
        return []

    def build_generation_prompt(self, msgs):
        return types.SimpleNamespace(to_ints=lambda: list(BASE_P))


rmod_saved = sys.modules.get("tinker_cookbook.renderers.gpt_oss")
pr = types.ModuleType("tinker_cookbook.renderers.gpt_oss")
pr.GptOssRenderer = PromptR
sys.modules["tinker_cookbook.renderers.gpt_oss"] = pr
SPEC = [{"name": "quote", "description": "q", "parameters": {"type": "object", "properties": {"symbols": {"type": "array", "items": {"type": "string"}}}}}]
lines = lambda n: "\n".join(["line of text"] * (n // 4))
call_of = lambda name, args: enc(f"<|channel|>commentary to=functions.{name} <|constrain|>json<|message|>" + json.dumps(args) + "<|call|>")
tail = lambda name, args: enc("<|end|><|start|>assistant") + call_of(name, args)
QUOTE_T, CHECK_T = tail("quote", {"symbols": ["SPY"]}), tail("check_orders", {"place": [ORDER]})
PAD_T = enc(" step" * 16000)[:16000]
body = lambda place, notes, cancel=(): enc(json.dumps({"place": place, "cancel": list(cancel), "notes": notes}) + "<|call|>")
DECISION, EMPTY, BAD = body([ORDER], "decided"), body([], "check the orders first"), enc("{bad<|call|>")
NO_PRICE = body([{**ORDER, "type": "STP"}], "no stop price")
REASON = enc("Sell SPY. Let me check the orders first.") + [END]
PROSE = enc("<|channel|>analysis<|message|>Reasoning.<|end|><|start|>assistant<|channel|>final<|message|>I would hold.<|return|>")


def sized(t, n):
    """A free turn of n tokens: reasoning, then the call t (which begins with the reasoning's <|end|>)."""
    return A + PAD_T[:max(0, n - len(A) - len(t))] + t


def fake(free, forced, reason, rec):
    its = {k: iter(v) for k, v in (("free", free), ("forced", forced), ("reason", reason))}
    dflt = {"free": PROSE, "forced": DECISION, "reason": REASON}

    def sample_once(sc, renew, model_input, params, trace, step):
        ints = list(model_input.to_ints())
        kind = "forced" if ints[-len(OPEN):] == OPEN else "reason" if ints[-len(A):] == A else "free"
        t = next(its[kind], dflt[kind])
        rec.append({"prompt": ints, "max": params.max_tokens, "seed": params.seed, "step": step, "kind": kind})
        t = t[:params.max_tokens]
        stop = "length" if len(t) >= params.max_tokens and t[-1] not in params.stop else "stop"
        return types.SimpleNamespace(sequences=[types.SimpleNamespace(tokens=t, stop_reason=stop)]), sc
    return sample_once


ran = []


def run(mod, n, free=(), forced=(), reason=(), checker=None, size=400, state="s", **kw):
    BASE_P[:] = [FILLER] * n
    rec = []
    ran.clear()
    tools.run = lambda gw, name, args, **k: ran.append(name) or lines(size)
    mod.sample_once = fake(list(free), list(forced), list(reason), rec)
    call, trace, prefill, sampled = mod.gptoss_look(None, None, "s", state, "2027-01-04", SPEC, "high", seed=5, checker=checker,
                                                    **{"forced_mode": "reasoning", "final_line": True, **kw})
    return call, trace, prefill, sampled, rec


on = lambda *a, **k: run(agent, *a, fixes=True, **k)
Q200 = sized(QUOTE_T, 200)
LIMIT = [Q200] * (tools.MAX_CALLS + 2)                      # the loop opens the submit at the call limit
said = lambda r: tok.decode(r["prompt"])
asks = lambda tr: [t for t in tr if t.get("reask") == "empty"]
ANSWER = agent.tool_result_tokens("submit", agent.EMPTY_ASK)

# ---------------------------------------------------------------- an empty submit the loop opened
c, tr, _, _, rec = on(8000, LIMIT, [EMPTY, DECISION])
P0 = rec[-4]["prompt"][:-len(A)]                            # the prompt when the submit was opened
turn = A + REASON[:-1] + GLUE + OPEN + EMPTY
check("empty, then orders: asked once, the turn kept whole, the submit opened again with reasoning first, and the orders are the decision",
      c["notes"] == "decided" and len(asks(tr)) == 1 and asks(tr)[0]["reasoning_kept"] is True and "tool" not in asks(tr)[0]
      and [r["kind"] for r in rec[-4:]] == ["reason", "forced", "reason", "forced"]
      and rec[-2]["prompt"] == P0 + turn[:-1] + [trader.CALL] + ANSWER + A and tr[-1]["tool"] == "submit", [r["kind"] for r in rec[-4:]])
check("the model reads the question as the submit's answer", said(rec[-2]).endswith(agent.EMPTY_ASK + "<|end|><|start|>assistant<|channel|>analysis<|message|>"))
c, tr, _, _, rec = on(8000, LIMIT, [EMPTY, EMPTY, DECISION])
check("empty twice: asked once, and the second is the decision", c == {"place": [], "cancel": [], "notes": "check the orders first"} and len(asks(tr)) == 1
      and tr[-1]["tool"] == "submit")
OWN_EMPTY = sized(tail("submit", {"place": [], "cancel": [], "notes": "hold"}), 200)
c, tr, *_ = on(8000, [OWN_EMPTY])
check("a sleeve's own empty submit is not asked about", c["notes"] == "hold" and not asks(tr) and len(tr) == 1)
c, tr, *_ = on(8000, LIMIT, [body([], "only cancels", ["tt-1"])])
check("an opened submit that only cancels is not asked about", c["cancel"] == ["tt-1"] and not asks(tr))
c, tr, _, _, rec = on(8000, LIMIT, [EMPTY, BAD, BAD, BAD])
check("three unusable tries after the question: the empty submit stands, and the trace says so", c["place"] == [] and tr[-1].get("fallback") == "reask")
c, tr, *_ = on(8000, LIMIT, [NO_PRICE, EMPTY, DECISION])
check("a look asks once: after the question about a price (\"the next submit is sent as written\") an empty submit stands",
      [t["reask"] for t in tr if t.get("reask")] == ["submit"] and c["notes"] == "check the orders first" and "sent as written" in tr[-2]["result"])
c, tr, *_ = on(8000, LIMIT, [EMPTY, NO_PRICE, DECISION])
check("a look asks once: after the question about an empty submit, one without a price is taken as written",
      [t["reask"] for t in tr if t.get("reask")] == ["empty"] and c["notes"] == "no stop price")
c, tr, _, _, rec = on(8000, LIMIT, [EMPTY, DECISION], forced_mode="plain")
check("without the reasoning phase it is asked too", c["notes"] == "decided" and len(asks(tr)) == 1 and [r["kind"] for r in rec[-2:]] == ["forced"] * 2)

# room: the submit is opened by the reserve (room under RESERVE), after a longer piece of reasoning
R_LONG = enc("Sell SPY. " * 80)[:300] + [END]
seen = set()
for n in range(CTX - 2499, CTX - 1500, 23):                 # every room from the reserve down to where the submit itself hardly fits
    c, tr, _, _, rec = on(n, [], [EMPTY, DECISION], [R_LONG, REASON])
    a = asks(tr)
    first = [r for r in rec if r["kind"] == "forced"][0]
    reasoned = any(r["kind"] == "reason" for r in rec[:2])
    whole = (A + R_LONG[:-1] + GLUE if reasoned else []) + OPEN + EMPTY
    if a:
        kept = whole if a[0]["reasoning_kept"] else OPEN + EMPTY
        nxt = rec[rec.index(first) + 1]["prompt"]
        base = [FILLER] * n + kept[:-1] + [trader.CALL] + ANSWER
        good = nxt[:len(base)] == base and CTX - len(base) - len(OPEN) >= agent.SUBMIT_ROOM and c["notes"] == "decided"
        seen.add("whole" if a[0]["reasoning_kept"] else "call alone")
    else:
        good = c["place"] == [] and CTX - n - len(OPEN + EMPTY) - len(ANSWER) - len(OPEN) < agent.SUBMIT_ROOM
        seen.add("not asked")
    if not good:
        check(f"room {CTX - n}: the kept turn, the room left and the decision", False, (bool(a), c))
check("over every room under the reserve: the whole turn, the call alone or no question, and always SUBMIT_ROOM left for the next submit",
      {"call alone", "not asked"} <= seen, seen)
seen2 = set()
for n in range(20000, CTX - 2499, 331):                     # and by the call limit, at every size of prompt
    c, tr, _, _, rec = on(n, [Q200] * 4, [EMPTY, DECISION], max_calls=1, size=40)
    seen2.add((bool(asks(tr)), c["notes"]))
check("opened at the call limit: asked and decided at every prompt size", seen2 == {(True, "decided")}, seen2)

# a large book: the empty turn's reasoning stays only where the book's own room (submit_room) is left after it, so a close of the
# whole book still fits into the next submit (the review of 22 Dec: with 1,500 left for a list of 2,545 tokens it was cut three times)
seen4, short = set(), []
for n in range(CTX - 5600, CTX - 2900, 61):
    c, tr, _, _, rec = on(n, [Q200] * 4, [EMPTY, DECISION], [R_LONG, REASON], max_calls=1, size=40, submit_room=2700)
    for a in asks(tr):
        nxt = rec[[r["kind"] for r in rec].index("forced") + 1]      # the request after the question: reasoning again, or the submit
        room = CTX - len(nxt["prompt"]) + (len(A) - len(OPEN) if nxt["kind"] == "reason" else 0)
        seen4.add(a["reasoning_kept"])
        if room < (2700 if a["reasoning_kept"] else agent.SUBMIT_ROOM) or c["notes"] != "decided":
            short.append((CTX - n, a["reasoning_kept"], room, c["notes"]))
check("a large book: the reasoning stays only with the book's own room left for the next submit", seen4 == {True, False} and not short, (seen4, short[:5]))

# ---------------------------------------------------------------- a turn too long to keep
n = CTX - 6000
LONG_T = sized(QUOTE_T, 5000)                               # leaves 1,000: under SUBMIT_ROOM
c, tr, _, _, rec = on(n, [LONG_T], [DECISION])
own = call_of("quote", {"symbols": ["SPY"]})
d = tr[0]
check("the call is kept without its reasoning, answered, not run and not counted, and the submit is opened",
      c["notes"] == "decided" and d["dropped"] == "quote" and d["kept_call"] is True and "tool" not in d and not ran
      and rec[1]["prompt"] == [FILLER] * n + own[:-1] + [trader.CALL] + agent.tool_result_tokens("quote", d["result"]) + A, d.get("result"))
check("what the model reads: that its reasoning is left out, the room, and that its next message is the submit",
      d["result"] == f"Your reasoning before that call was too long to keep and is not shown above. No research call is run: that turn left too little "
      f"room for it; {CTX - n - len(own)} tokens are left now. No more tool calls are run in this look. Your next message is the submit call.", d["result"])
c, tr, *_ = on(n, [sized(CHECK_T, 5000)], [DECISION], checker=lambda a: ("checked", True, None))
check("a check: its list stays in front of the model, and the line names the check", tr[0]["kept_call"] is True and "No check is run: that turn left too little room for it" in tr[0]["result"]
      and "check_orders included" in tr[0]["result"])
big = tail("check_orders", {"place": [ORDER] * 140})      # about 4,600 tokens: 1,400 left beside it
c, tr, _, _, rec = on(n, [sized(big, 5000)], [DECISION], checker=lambda a: ("checked", True, None))
c2, tr2, _, _, rec2 = run(agent, n, [sized(big, 5000)], [DECISION], checker=lambda a: ("checked", True, None))
check("a call too long to keep beside the decision: dropped whole, as before", "kept_call" not in tr[0] and (c, tr, rec) == (c2, tr2, rec2))
# the boundary: the call kept leaves exactly the decision's room after its answer and the opened submit, or one token less
own_len = len(call_of("check_orders", {"place": [ORDER] * 60}))
for spare, want in ((0, True), (-1, False)):
    for room_kept in (None, 2700):
        need = own_len + (room_kept or agent.SUBMIT_ROOM) + len(OPEN)
        guess = agent.tool_result_tokens("check_orders", f"{agent.REASON_LEFT_OUT} No check is run: that turn left too little room for it; 1600 tokens are left now. "
                                       f"N{agent.final_words(True, True)[1:]}")
        at = CTX - need - len(guess) - spare
        c, tr, _, _, rec = on(at, [sized(tail("check_orders", {"place": [ORDER] * 60}), CTX - at - 200)], [DECISION], submit_room=room_kept,
                              checker=lambda a: ("checked", True, None), forced_mode="plain")
        got = bool(tr[0].get("kept_call"))
        check(f"the kept call leaves {'exactly' if not spare else 'one token under'} {room_kept or agent.SUBMIT_ROOM} for the decision: "
              f"{'kept' if want else 'dropped whole'}", got is want and tr[0]["dropped"] == "check_orders" and c["notes"] == "decided"
              and (not want or CTX - len(rec[1]["prompt"]) == (room_kept or agent.SUBMIT_ROOM)), (got, CTX - len(rec[1]["prompt"])))
two = A + PAD_T[:4000] + enc("<|end|><|start|>assistant<|channel|>commentary<|message|>I look at SPY now.<|end|><|start|>assistant") + call_of("quote", {"symbols": ["SPY"]})
c, tr, _, _, rec = on(CTX - len(two) - 900, [two], [DECISION])
check("a turn of three parts (reasoning, a message, the call): only the call is kept", tr[0].get("kept_call") is True
      and rec[1]["prompt"][len(rec[0]["prompt"]):][:len(own)] == own[:-1] + [trader.CALL], tr[0].get("result"))
alone = call_of("check_orders", {"place": [ORDER] * 130})
c, tr, _, _, rec = on(CTX - len(alone) - 1000, [alone], [DECISION], checker=lambda a: ("checked", True, None))
check("a turn that is the call alone has no reasoning to leave out: dropped whole, as before", tr[0].get("dropped") == "check_orders" and "kept_call" not in tr[0])
summ = {"research_calls": 0, "calls_not_run": 0, "turns_dropped": 1}
import live  # noqa: E402  (reads its settings only)
got = live.research_summary([d, {"step": 1, "tool": "submit"}], {"place": [ORDER]}, [])
check("live.research_summary counts it as a dropped turn, not as research", {k: got[k] for k in summ} == summ, got)
check("live.py turns the three on, unless TRADER_LOOK_FIXES is 0", live.LOOK_FIXES is True)

# ---------------------------------------------------------------- a whole decision in a look
c, tr, *_ = on(8000, [Q200, enc(final(J, "<|call|>"))])
check("in a look: the refused form is the decision, with no second sample", c == SUB and [t.get("tool") for t in tr] == ["quote", "submit"])
c, tr, *_ = on(8000, [enc(final(json.dumps({"name": "functions.quote", "arguments": {"symbols": ["SPY"]}}), "<|call|>", "commentary")), enc(final(J))])
check("in a look: a research call in an envelope runs", ran == ["quote"] and c == SUB)

ASKS_CALL = enc(ASKS + "<|call|>")
c, tr, *_ = on(8000, [PROSE, PROSE], [ASKS_CALL])
check("in a look: the third and last try with a question among its comments is the decision", c == WANT_A and tr[-1]["tool"] == "submit")
c, tr, *_ = on(8000, LIMIT, [ASKS_CALL, DECISION])
check("in a look: with a try left it is asked for again", c["notes"] == "decided" and sum("error" in t for t in tr) == 1)

# which order a ref stands for is read from the look's own state, as trader.py writes it (cand3d-ml, 21 Dec 09:00: CCL's comment beside NTSK's ref)
stop = lambda ref, sym, **k: {"ref": ref, "symbol": sym, "action": "SELL", "quantity": 127, "type": "STP", "limit": None, "stop": 36.35, "trail_percent": None, "tif": "GTC",
                              "cancel_pending": False, **k}
STATE = trader.render_account({"value": 3e4, "cash": 3e4, "gross": 0.0, "net": 0.0, "beta_net": 0.0, "positions": [], "events": ["filled SELL 5 TLT @ 80 [tt-x-7]"], "orders": [
    stop("tt-x-1", "NTSK", type="TRAIL", stop=None, trail_percent=8.0, trail_stop=36.35), stop("tt-x-2", "CCL", action="BUY"), stop("tt-x-3", "BRK B", held=True, after=["tt-x-2"])]},
    {}, "h", {"X": 1.0}, None, exit_facts=True)
says = lambda c: sized(enc("<|end|><|start|>assistant<|channel|>final<|message|>" + '{"place": [], "cancel": [\n"tt-x-1"  // %s\n], "notes": "n"}<|return|>' % c), 200)
c, tr, *_ = on(8000, [says("cancel the existing trailing-stop sell on CCL"), says("NTSK trailing stop")], state=STATE)
check("in a look: a comment that names another order than its ref stands for is asked about, one that names its own is read",
      c["cancel"] == ["tt-x-1"] and [("error" in t, t.get("tool")) for t in tr] == [(True, None), (False, "submit")], tr)
check("  every open order's ref and symbol are found in the state", dict(agent._OPEN_ORDER.findall(STATE)) == {"tt-x-1": "NTSK", "tt-x-2": "CCL", "tt-x-3": "BRK B"}, STATE)

# the words: with the fixes on no line says that the submit ends the look, with them off every line does as before
ends = "Your next message is the submit call; it ends the look."
read_all = lambda tr: "\n".join(str(t.get("result")) for t in tr)
for fixes in (True, False):
    texts = [read_all(run(agent, 8000, LIMIT, [DECISION], fixes=fixes)[1]),                                                     # the research limit
             read_all(run(agent, 8000, [sized(CHECK_T, 200)] * 9, [DECISION], fixes=fixes, checker=lambda a: ("checked", True, None))[1]),   # the check limit
             read_all(run(agent, CTX - 3300, [sized(QUOTE_T, 200)], [DECISION], fixes=fixes)[1])]                                # context nearly full
    if fixes:
        texts.append(read_all(run(agent, CTX - 6000, [sized(QUOTE_T, 5000)], [DECISION], fixes=True)[1]))                       # a long turn's call
    check(f"the lines that open the submit, fixes {'on: they stop at the submit call' if fixes else 'off: as today'}",
          all(("Your next message is the submit call." in x) is fixes and (ends in x) is not fixes for x in texts), [x[-160:] for x in texts])

# ================================================================ 3. switch off: main's looks, step for step
rng, diff, kinds = random.Random(22), [], set()
POOL = [Q200, sized(QUOTE_T, 3000), sized(CHECK_T, 900), sized(big, 5200), PROSE, enc(final(J, "<|call|>")), enc(final(BESIDE)), enc(final(J)),
        sized(tail("submit", SUB), 700), OWN_EMPTY, enc("<|channel|>analysis<|message|>x"),
        sized(tail("submit", {"place": [{**ORDER, "type": "LMT"}], "cancel": [], "notes": "n"}), 300), PAD_T]
FORCED = [DECISION, EMPTY, BAD, NO_PRICE, body([], "c", ["tt-1"])]
for i in range(400):
    n = rng.choice((8000, 20000, 26000, 29500, 30500, 31200, 32000))
    free, forced = [rng.choice(POOL) for _ in range(24)], [rng.choice(FORCED) for _ in range(6)]
    kw = {"checker": rng.choice((None, lambda a: ("checked\n" + lines(300), True, None))), "forced_mode": rng.choice(("reasoning", "plain", "notes")),
          "size": rng.choice((40, 400, 2000)), "submit_room": rng.choice((None, 1500, 2700))}
    a, b = run(agent, n, free, forced, **kw), run(OLD, n, free, forced, **kw)
    kinds |= {t.get("reask") or ("dropped" if t.get("dropped") else t.get("tool") or "error") for t in a[1]}
    if a != b:
        diff.append(i)
check("400 random looks with the switch off: requests, trace, counts and decision equal main f099a3db's", not diff and {"submit", "dropped"} <= kinds, (diff[:5], kinds))
lost, long_, asked2 = [], 0, 0
for i in range(400):                                        # switch on: every look still ends, at most one question of each kind
    n = rng.choice((8000, 20000, 26000, 29500, 30500, 31200))
    free, forced = [rng.choice(POOL) for _ in range(30)], [rng.choice(FORCED[:2] + FORCED[3:]) for _ in range(8)]
    kw = {"checker": rng.choice((None, lambda a: ("checked\n" + lines(300), True, None))), "forced_mode": rng.choice(("reasoning", "plain")),
          "size": rng.choice((40, 400, 2000)), "submit_room": rng.choice((None, 1500, 2700))}
    c, tr, _, _, rec = on(n, free, forced, **kw)
    q = [t["reask"] for t in tr if t.get("reask")]
    asked2 += "empty" in q
    if c is None or len(q) > 1 or any("no submit within the step limit" in str(t.get("error")) for t in tr) or any(len(r["prompt"]) + r["max"] > CTX for r in rec):
        lost.append((i, q, tr[-1]))
check("400 random looks with the switch on: each ends in a decision, asks at most once and stays in the context", not lost and asked2 > 20,
      (len(lost), lost[:2], asked2))
worst = [Q200] * 15 + [sized(CHECK_T, 200)] * 6 + [Q200] * 4
for first in (NO_PRICE, EMPTY):
    c, tr, _, _, rec = on(8000, worst, [BAD, first, BAD, DECISION], checker=lambda a: ("checked", True, None), max_calls=15)
    check("the longest look (every research call, every check, both limits told, one question, two bad tries) still reaches its submit",
          c["notes"] == "decided" and len([t for t in tr if t.get("reask")]) == 1, tr[-1])

tools.run, agent.sample_once = real_run, real_sample
if rmod_saved is not None:
    sys.modules["tinker_cookbook.renderers.gpt_oss"] = rmod_saved
print(f"\n{sum(ok)} of {len(ok)} passed")
sys.exit(0 if all(ok) else 1)
