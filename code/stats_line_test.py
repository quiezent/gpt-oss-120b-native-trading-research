"""stats: the first MAX_STATS distinct symbols are shown and the rest are named on a last line (the Trading Model
Researcher's words, Tue 1 Dec 2026). A fake gateway only; nothing reaches IB Gateway. Run: python -B stats_line_test.py"""
import sys

import tools

ok = []


def check(name, cond, detail=""):
    ok.append(bool(cond))
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  [{detail}]"))


class GW:
    def __init__(self):
        self.asked = []

    def stats(self, syms):
        self.asked.append(list(syms))
        return [{"symbol": s, "hist_vol": 0.3, "implied_vol": 0.35, "low_13w": 1.0, "high_13w": 2.0, "low_52w": 0.5,
                 "high_52w": 3.0, "avg_volume": 1000.0, "borrow": "easy", "shortable_shares": 100.0} for s in syms]


CAND4 = ["NVDA", "AMD", "MU", "AAPL", "MSFT", "GOOGL", "META", "TSLA", "XLE", "XLU", "XLY", "XLI", "XLC", "XLE"]  # 1 Dec 09:00
gw = GW()
out = tools.run(gw, "stats", {"symbols": CAND4})
lines = out.split("\n")
check("cand4's 1 Dec call: the first 10 distinct are read and shown", gw.asked == [CAND4[:10]] and len(lines) == 12, (gw.asked, lines))
check("its last line names the three left out, once each, in the order given",
      lines[-1] == "stats shows 10 symbols a call; not shown: XLY, XLI, XLC.", lines[-1])

gw = GW()
out = tools.run(gw, "stats", {"symbols": ["tlt", "TLT ", "spy"]})
check("10 or fewer distinct: no last line, and a repeat is read once", gw.asked == [["TLT", "SPY"]]
      and "not shown" not in out and len(out.split("\n")) == 3, (gw.asked, out))

gw = GW()
syms = [f"S{i}" for i in range(10)]
out = tools.run(gw, "stats", {"symbols": syms + ["S3"]})
check("exactly 10 distinct with a repeat after them: all 10 shown, no last line", gw.asked == [syms] and "not shown" not in out,
      (gw.asked, out))

gw = GW()
out = tools.run(gw, "stats", {"symbols": ["S1", "S1"] + [f"S{i}" for i in range(2, 12)]})
check("a repeat inside the first entries no longer uses up a row: S1..S10 shown, S11 named",
      gw.asked == [[f"S{i}" for i in range(1, 11)]] and out.endswith("not shown: S11."), (gw.asked, out[-60:]))

gw = GW()
out = tools.run(gw, "stats", {"symbols": "amat, nvda"})
check("a string of symbols reads as before (symbol_list), with no last line", gw.asked == [["AMAT", "NVDA"]] and "not shown" not in out,
      (gw.asked, out))

check("no symbols: the error as before", tools.run(GW(), "stats", {"symbols": []}) == "error: give at least one symbol"
      and tools.run(GW(), "stats", {"symbols": ["", "  "]}) == "error: give at least one symbol")


class GWErr(GW):
    def stats(self, syms):
        self.asked.append(list(syms))
        return [{"symbol": s, "error": "200: No security definition"} for s in syms]


gw = GWErr()
out = tools.run(gw, "stats", {"symbols": [f"E{i}" for i in range(12)]})
check("error rows still print, and the last line follows them", out.split("\n")[1] == "E0 error: 200: No security definition"
      and out.endswith("not shown: E10, E11."), out)

# Entries split on commas, not spaces (the Researcher, 1 Dec): "AAPL, MSFT" as one list item is two symbols; "BRK B" is one.
gw = GW()
out = tools.run(gw, "stats", {"symbols": ["aapl, msft", "BRK B", "AAPL"]})
check("a list item with a comma is split, 'BRK B' is kept whole, and the repeat is dropped",
      gw.asked == [["AAPL", "MSFT", "BRK B"]] and "not shown" not in out, (gw.asked, out))
gw = GW()
out = tools.run(gw, "stats", {"symbols": [f"S{i}" for i in range(10)] + ["AAPL, S2", "MSFT"]})
check("past the tenth, a comma item names its own symbols and not one already shown",
      out.endswith("not shown: AAPL, MSFT.") and gw.asked == [[f"S{i}" for i in range(10)]], out[-60:])

# symbols_in('stats') counts only the symbols the result showed (the Researcher, 1 Dec): live.research_summary's
# 'researched' and week_read.returned_symbols no longer count a symbol named on the "not shown" line.
check("symbols_in('stats') is the shown symbols: cand4's call gives its first 10 distinct",
      tools.symbols_in("stats", {"symbols": CAND4}) == CAND4[:10], tools.symbols_in("stats", {"symbols": CAND4}))
check("symbols_in('stats'): a string, repeats, empties, commas and a number read as run() reads them",
      tools.symbols_in("stats", {"symbols": "amat nvda amat"}) == ["AMAT", "NVDA"]
      and tools.symbols_in("stats", {"symbols": ["", "aapl, msft", "AAPL"]}) == ["AAPL", "MSFT"]
      and tools.symbols_in("stats", {"symbols": 5}) == [] and tools.symbols_in("stats", {}) == [])
check("symbols_in for quote and forecast is unchanged (every entry as given)",
      tools.symbols_in("quote", {"symbols": ["a", "A", ""]}) == ["A", "A", ""]
      and tools.symbols_in("forecast", {"symbols": "AMAT"}) == ["AMAT"])
check("a bool or other non-list 'symbols' still gives run()'s error text as before",
      tools.run(GW(), "stats", {"symbols": True}).startswith("error:"), tools.run(GW(), "stats", {"symbols": True}))

gw = GW()
out = tools.run(gw, "stats", {"symbols": [f"S{i}" for i in range(9)] + ["A, B", "C"]})
check("a comma item straddling the tenth: A shown, B and C named", gw.asked == [[f"S{i}" for i in range(9)] + ["A"]]
      and out.endswith("not shown: B, C."), (gw.asked, out[-40:]))

# train4.researched (dormant; the review of 1 Dec) matched symbols by substring; symbols_in('stats') now gives only the
# shown ones, so the names on the last line are not counted, with the agent's counter line after it too (the trace's form).
# train4 imports tinker and the trainer modules, which only define.
import train4

res = tools.run(GW(), "stats", {"symbols": CAND4}) + "\n(research call 3 of 15)"
seen = train4.researched([{"tool": "stats", "args": {"symbols": CAND4}, "result": res}])
check("train4.researched counts the 10 shown and none of the three named as not shown",
      seen == set(CAND4[:10]) and not seen & {"XLY", "XLI", "XLC"}, sorted(seen))

print(f"{sum(ok)}/{len(ok)} ok")
sys.exit(0 if all(ok) else 1)
