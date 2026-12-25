"""The desk asks IBKR for its news by feed name (events.NEWS_PROVIDERS; 25 Dec 2026): a feed the account gains does not reach the
sleeves or the forecast tool by itself. Offline: a stand-in Gateway that answers as the framework does.

    python news_feeds_test.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
import tws  # noqa: E402


def _no_broker(*a, **k):
    raise RuntimeError("news_feeds_test: no broker")


tws.Gateway = _no_broker
import tools  # noqa: E402
from ml_research import events, livenews  # noqa: E402

ok = []


def check(name, good, detail=""):
    ok.append(bool(good))
    print(("ok   " if good else "FAIL ") + name + (f": {str(detail)[:500]}" if detail != "" and not good else ""))


ROWS = [{"time": f"2026-12-24T1{k}:00:00Z", "provider": p, "article_id": f"{p}${k}", "headline": f"{p} on MU", "meta": ""}
        for k, p in enumerate(("DJ-N", "BRFG", "DJ-RTA", "BRFUPDN", "DJNL", "DJ-N"))]


class Gw:                               # tws.Gateway.news's own signature
    asked = []

    def news(self, symbol, providers=None, limit=10, before=""):
        Gw.asked.append(providers)
        return [r for r in reversed(ROWS) if providers is None or r["provider"] in providers.split("+")][:limit]


livenews.edgar_rows = lambda sym, *a, **k: ([], [])
rows, note = livenews.news(Gw(), "MU", 10)
check("news: the three feeds, newest first, and no other", [r["provider"] for r in rows] == ["DJNL", "BRFUPDN", "BRFG"], rows)
text = tools.run(Gw(), "news", {"symbol": "MU"})
check("the sleeve's news tool prints no DJ-N and no DJ-RTA", "BRFG on MU" in text and "DJ-N" not in text and "DJ-RTA" not in text, text)
got, src = events._live_headlines(Gw(), "MU", [])
check("the forecast tool counts the same three", src == "gateway" and [g[1] for g in got] == ["DJNL", "BRFUPDN", "BRFG"], got)
check("every request names them", Gw.asked == ["BRFG+BRFUPDN+DJNL"] * 3, Gw.asked)
check("each named feed is one an article id is read for", set(events.NEWS_PROVIDERS.split("+")) <= tools.KNOWN_PROVIDERS)
print(f"{sum(ok)} of {len(ok)} checks pass")
sys.exit(0 if all(ok) else 1)
