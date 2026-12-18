"""ML5.4 H test harness (ml_research/ml54_harness, launched by ml54_half_test.py): runs one tree's forecast tools (ML2
forecast.run, ML3 forecast3.run, ML4 forecast4.run, ML5 forecast5.run with book None) on stubbed inputs and writes every
text to a JSON file. $0: no network, no broker, no model sampling. Adapted from the first ML5.4 build's half_runner.py.

    python -B half_runner.py <tree_root> <scenarios.json> <out.json> <scratch folder> [--no-half-days]

<scratch folder> is the test's tempfile.mkdtemp() folder (outside the tree); it holds the fixtures (fixtures/fc2_<as_of>,
copies of the live nightly caches the test makes there), the tools' scratch caches (scratch/) and tmp/.

Stubs (the same for every tree this runs):
  - socket connect / create_connection and subprocess.Popen raise (no network, no child process);
  - a write guard: open() in a writing mode, os.open for writing, os.replace/rename/remove/unlink/mkdir/rmdir raise
    unless the path (junctions resolved) is inside <scratch folder>; tempfile.tempdir -> <scratch folder>/tmp;
  - tws, tinker: modules whose every attribute raises (nothing can reach a broker or Tinker).
  - trader: a stand-in with etfs() and universe() read from C:/Claude/Trader/lists (read only); Data() raises.
  - live: a stand-in carrying only HOLIDAYS and HALF_DAYS, read with ast from the tree's own live.py
    (--no-half-days: HALF_DAYS empty, the bypass that gives the frozen base's unscaled half-day figures; test only);
    a scenario with "live_fail" true runs with sys.modules["live"] = None, so "import live" raises (fourth build).
  - the clock: sys.modules["datetime"] is a copy of datetime whose datetime.now() returns the scenario's ET time.
  - the gateway: FileGW serves 30-minute bars from C:/Claude/Trader/data/bars30 (or data/widen40/bars30) that had ended
    at the clock, plus the bar in progress cut to its opening print (open=high=low=close, volume 0), as IBKR's first tick
    of it shows; quotes, stats, details and daily bars raise.
  - ml_research.events.live (an EDGAR fetch) returns no 8-K rows, or the scenario's injected corrections (a list);
    ml_research.macro_feats.macro_today returns a fixed line; ml_research.cost.live (a gateway read) returns fixed cost rows.
  - ml_research.intraday.live is wrapped: its rows (unscaled, as the model gives them) are recorded per call ("intra").
  - paths: every module path that points into the tree's own runs/ or data/ is pointed at the live files read only
    (C:/Claude/Trader/...), except the caches the tools write: ML2's forecast folder is a fixture copy in
    <scratch folder>/fixtures, ML3's and ML4's on-demand gap1 folders and intraday.OUT are in <scratch folder>/scratch.
"""

import ast
import builtins
import copy
import datetime as _real_dt
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import types
import zoneinfo                                  # noqa: F401 - loaded before the clock stub
from pathlib import Path

import numpy as np                               # noqa: F401 - loaded before the clock stub

for _lib in ("pandas", "sklearn", "lightgbm", "scipy", "scipy.stats", "csv", "pickle"):   # C extensions read the real datetime
    try:
        __import__(_lib)
    except Exception:                            # noqa: BLE001
        pass

ET = zoneinfo.ZoneInfo("America/New_York")
LIVE = Path("C:/Claude/Trader")
BUILD = Path(sys.argv[4]).resolve()             # the scratch folder (the test's tempfile.mkdtemp()); writes go only here
assert BUILD.is_dir() and not (BUILD / "live.py").exists(), BUILD


# ---------------------------------------------------------------- guards
def _no(*a, **k):
    raise RuntimeError("blocked in the ML5.4 half runner")


socket.socket.connect = _no
socket.create_connection = _no
subprocess.Popen = _no


def _allowed(p):
    try:
        rp = Path(os.path.realpath(os.fspath(p)))
    except Exception:                            # noqa: BLE001
        return False
    return rp == BUILD or BUILD in rp.parents


_R = dict(open=builtins.open, os_open=os.open, replace=os.replace, rename=os.rename, remove=os.remove, unlink=os.unlink,
          mkdir=os.mkdir, rmdir=os.rmdir)


def _chk(p):
    if isinstance(p, int) or str(p).lower() in ("nul", os.devnull.lower()):
        return
    if not _allowed(p):
        raise PermissionError(f"ML5.4 half runner: write outside the scratch folder blocked: {p}")


def _g_open(file, mode="r", *a, **k):
    if any(c in str(mode) for c in "wax+"):
        _chk(file)
    return _R["open"](file, mode, *a, **k)


def _g_os_open(path, flags, *a, **k):
    if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC):
        _chk(path)
    return _R["os_open"](path, flags, *a, **k)


def _two(n):
    def f(a, b, *x, **k):
        _chk(a), _chk(b)
        return _R[n](a, b, *x, **k)
    return f


def _one(n):
    def f(a, *x, **k):
        _chk(a)
        return _R[n](a, *x, **k)
    return f


builtins.open = io.open = _g_open
os.open = _g_os_open
os.replace, os.rename = _two("replace"), _two("rename")
os.remove, os.unlink, os.mkdir, os.rmdir = _one("remove"), _one("unlink"), _one("mkdir"), _one("rmdir")
(BUILD / "tmp").mkdir(exist_ok=True)
tempfile.tempdir = str(BUILD / "tmp")


class _Refuse(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise RuntimeError(f"stub: {self.__name__}.{name} is refused in this harness")


sys.modules["tws"] = _Refuse("tws")
sys.modules["tinker"] = _Refuse("tinker")

_trader = types.ModuleType("trader")
_trader.etfs = lambda: {l.strip() for l in (LIVE / "lists" / "etfs.txt").read_text().splitlines() if l.strip()}
_trader.universe = lambda: [l.strip() for l in (LIVE / "lists" / "universe523.txt").read_text().splitlines() if l.strip()]


class _NoData:
    def __init__(self, *a, **k):
        raise RuntimeError("stub: trader.Data is refused in this harness")


_trader.Data = _NoData
sys.modules["trader"] = _trader

# ---------------------------------------------------------------- the clock
FIXED = [None]


class FakeDT(_real_dt.datetime):
    @classmethod
    def now(cls, tz=None):
        t = FIXED[0]
        if t is None:
            raise RuntimeError("stub clock not set")
        x = t.astimezone(tz) if tz is not None else t.astimezone(ET).replace(tzinfo=None)
        return cls(x.year, x.month, x.day, x.hour, x.minute, x.second, x.microsecond, tzinfo=x.tzinfo)

    @classmethod
    def utcnow(cls):
        return cls.now(_real_dt.timezone.utc).replace(tzinfo=None)

    @classmethod
    def today(cls):
        return cls.now()


_fake_dt = types.ModuleType("datetime")
_fake_dt.__dict__.update({k: getattr(_real_dt, k) for k in dir(_real_dt) if not k.startswith("__")})
_fake_dt.datetime = FakeDT
sys.modules["datetime"] = _fake_dt


# ---------------------------------------------------------------- the gateway
def _bars30(sym):
    for p in (LIVE / "data" / "bars30" / f"{sym.replace(' ', '_')}.json",
              LIVE / "data" / "widen40" / "bars30" / f"{sym.replace(' ', '_')}.json"):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))["bars"]
    raise RuntimeError(f"stub: no 30-minute bars on disk for {sym}")


class FileGW:
    """30-minute bars from files at the stubbed clock (ended bars, and the bar in progress cut to its opening print);
    every other request raises."""

    def __init__(self):
        self.calls = []

    def bars(self, symbol, duration="1 Y", bar_size="1 day", what="TRADES", rth=True, **kw):
        self.calls.append((symbol, duration, bar_size))
        if bar_size != "30 mins":
            raise RuntimeError(f"stub: bars {bar_size} refused")
        now = FIXED[0].astimezone(ET)
        today, nm = now.strftime("%Y%m%d"), now.hour * 60 + now.minute
        rows = _bars30(symbol)
        day = lambda b: str(b["date"])[:8]
        mn = lambda b: int(str(b["date"]).split()[1][:2]) * 60 + int(str(b["date"]).split()[1][3:5])
        todays = []
        for b in rows:
            if day(b) != today:
                continue
            if mn(b) + 30 <= nm:
                todays.append(dict(b))
            elif mn(b) <= nm:                       # in progress: its opening print only
                o = b["open"]
                todays.append(dict(b, high=o, low=o, close=o, volume=0))
        past_days = sorted({day(b) for b in rows if day(b) < today})
        if duration == "1 D":
            return todays
        if duration == "2 D":
            keep = set(past_days[-1:])
            return [dict(b) for b in rows if day(b) in keep] + todays
        if duration == "1 M":
            keep = set(past_days[-22:])
            return [dict(b) for b in rows if day(b) in keep]
        raise RuntimeError(f"stub: bars duration {duration} refused")

    def quotes(self, *a, **k):
        raise RuntimeError("stub: gateway.quotes refused")

    def stats(self, *a, **k):
        raise RuntimeError("stub: gateway.stats refused")

    def details(self, *a, **k):
        raise RuntimeError("stub: gateway.details refused")

    def __getattr__(self, name):            # anything else is absent (hasattr is False: forecast_provider, session_ranges)
        raise AttributeError(f"stub: gateway.{name} absent")


# ---------------------------------------------------------------- the tree
def _sets_from_live(tree):
    out = {}
    for node in ast.parse((tree / "live.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("HOLIDAYS", "HALF_DAYS"):
            out[node.targets[0].id] = set(ast.literal_eval(node.value))
    return out


def main():
    tree, scen_path, out_path = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3])
    no_half = "--no-half-days" in sys.argv
    label = out_path.stem
    sets = _sets_from_live(tree)
    _live = types.ModuleType("live")
    _live.HOLIDAYS = sets["HOLIDAYS"]
    _live.HALF_DAYS = set() if no_half else sets["HALF_DAYS"]
    sys.modules["live"] = _live
    sys.path.insert(0, str(tree))

    import forecast
    import forecast3 as f3
    import forecast4 as f4
    import forecast5 as f5
    from ml_research import bondfx, cost, edgar_fetch, events, intraday, macro_feats
    for m in (forecast, f3, f4, f5, intraday, events):
        assert Path(m.__file__).resolve().is_relative_to(tree), m.__file__

    research = LIVE / "runs" / "ml" / "research"
    f3.OUT = f4.OUT = LIVE / "runs" / "ml" / "forecast4"          # read only: ML4's nightly gap1 documents (ML3's format)
    f3.MODEL = research / "ml3_model_amend1.json"
    f4.MODEL = research / "ml4_gap1_model.json"
    f3.BARS, f3.BARS30, f3.MACRO = LIVE / "data" / "bars", LIVE / "data" / "bars30", LIVE / "data" / "macro" / "calendar.json"
    forecast.RES = research
    intraday.BARS30, intraday.IVDIR, intraday.DAILY = LIVE / "data" / "bars30", LIVE / "data" / "iv", LIVE / "data" / "bars"
    intraday.OUT = BUILD / "scratch" / "intraday_out"                # nothing of the live loop's is written: read-only model
    intraday.MODEL, intraday.CACHE = research / "intraday_model.pkl", research / "intraday_panel.npz"
    events.ROOT, events.OUT, events.EDGAR, events.NEWS = LIVE, research, LIVE / "data" / "edgar", LIVE / "data" / "news"
    events.LIVE_DIR = events.EDGAR / "live"
    edgar_fetch.ROOT, edgar_fetch.OUT = LIVE, LIVE / "data" / "edgar"
    edgar_fetch.get = _no
    bondfx.OUT = research
    macro_feats.macro_today = lambda *a, **k: "macro today (harness stub): no scheduled US macro releases."

    def cost_live(gw, symbols=None, notional=3000.0, **kw):
        out = []
        for s in symbols or []:
            o = cost.order_cost(100.0, max(1, round(notional / 100.0)), 5.0, 4.0, 6.5, 2.0e8, 0.02, 0.02)
            o.update(symbol=s, price=100.0)
            out.append(o)
        return {"orders": out}

    cost.live = cost_live
    real_intraday_live = intraday.live
    INTRA = []

    def intra_rec(gw, symbols=None, now=None, iv_hint=None, **kw):
        o = real_intraday_live(gw, symbols=symbols, now=now, iv_hint=iv_hint, **kw)
        for s, r in (o.get("rows") or {}).items():
            if isinstance(r, dict) and not r.get("error"):
                q = lambda lab: (r.get(f"{lab}_range_pct_10_50_90") or [None, None, None])
                INTRA.append([s, [r.get("next60_range_pct"), q("next60")[0], q("next60")[-1],
                                  r.get("rest_of_day_range_pct"), q("rest_of_day")[0], q("rest_of_day")[-1]]])
        return o

    scen = json.loads(scen_path.read_text(encoding="utf-8"))
    results = {}
    for sc in scen:
        FIXED[0] = _real_dt.datetime.fromisoformat(sc["now"]).replace(tzinfo=ET)
        as_of = sc["as_of"]
        fx = BUILD / "fixtures" / f"fc2_{as_of}"
        forecast.OUT, forecast.ONDEMAND = fx, fx / "ondemand"
        scratch = BUILD / "scratch" / label / sc["id"]
        if scratch.exists():
            shutil.rmtree(scratch)
        f3.ONDEMAND, f4.ONDEMAND = scratch / "f3_ondemand", scratch / "f4_ondemand"
        inject = sc.get("event")
        inject = [inject] if isinstance(inject, dict) else (inject or [])

        def ev_live(gw=None, symbols=None, now=None, base=None, **kw):
            rows = {}
            for e in inject:
                s = e["symbol"]
                if s in (symbols or []) and base and s in base:
                    b, k = base[s], e["mult"]
                    rows[s] = {"range1_event_pct": b["range1_pct"] * k, "range1_event_lo": b["range1_lo"] * k,
                               "range1_event_hi": b["range1_hi"] * k, "range1_shipped_pct": b["range1_pct"],
                               "range1_event_reason": e.get("reason", "a headline")}
            return {"rows": rows, "notes": []}

        events.live = ev_live
        intraday.live = intra_rec
        if sc.get("intraday_fail"):
            def boom(*a, **k):
                raise RuntimeError("harness: intraday model failed")
            intraday.live = boom
        res = {}
        # fourth build: "live_fail" makes "import live" raise ImportError for this scenario only (sys.modules entry None)
        sys.modules["live"] = None if sc.get("live_fail") else _live
        vers = sc.get("vers") or ["ML2", "ML3", "ML4", "ML5"]
        mods = {"ML2": forecast, "ML3": f3, "ML4": f4, "ML5": f5}
        for ver in vers:
            mod = mods[ver]
            for c in (forecast._MEMO, forecast._DATA, forecast._LEGEND_SEEN, f3._MEM, f4._MEM, f4._TR_SEEN,
                      intraday._GW_HISTORY, intraday._GW_FAILED):
                c.clear()
            logs = []
            forecast.LOG = logs.append
            f5.LOG = logs.append
            gw = FileGW()
            texts = []
            INTRA.clear()
            for _ in range(sc.get("calls", 1)):
                kw = dict(sleeve_value=sc.get("sleeve_value"), look=sc.get("look"))
                if ver == "ML5":
                    kw["book"] = None                   # a sleeve's last day: live.book_for gives None
                texts.append(mod.run(gw, copy.deepcopy(sc["args"]), **kw))
            res[ver] = {"texts": texts, "log": logs, "intra": {s: v for s, v in INTRA},
                        "gw_calls": sorted({f"{a}|{b}|{c}" for a, b, c in gw.calls})}
        results[sc["id"]] = res
        sys.modules["live"] = _live
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path} ({len(results)} scenarios)")


if __name__ == "__main__":
    main()
