"""ML5.4 test harness (items T, B, E; ml_research/ml54_harness, used by ml54_end_test.py and replay_c.py): the offline
stubs. $0: no network, no broker, no write outside the scratch folder the caller names (a tempfile.mkdtemp() folder).

setup(tree, scratch) does, in this process only:
  - socket.socket.connect, socket.create_connection -> raise (no network);
  - sys.modules["tws"] -> a stub module (Gateway raises; GatewayError a plain class): the real tws is never imported;
  - a write guard: builtins.open / io.open in a writing mode, os.open with a write flag, os.replace, os.rename,
    os.remove, os.unlink, os.mkdir, os.rmdir raise PermissionError unless the path (junctions resolved) is inside
    the scratch folder; tempfile.tempdir -> <scratch>/tmp;
  - sys.path[0] = tree; the tree's modules are imported from it (asserted);
  - read-only data paths, as week8/ml54/map_earn/map.py redirects them: events.ROOT, events.EDGAR, events.LIVE_DIR ->
    C:/Claude/Trader (data/edgar, data/edgar/live; data/av/calendar through events.ROOT); edgar_fetch.ROOT ->
    C:/Claude/Trader (trading_calendar reads data/bars/SPY.json); edgar_fetch.get -> raises; forecast.OUT, ONDEMAND ->
    C:/Claude/Trader/runs/ml/forecast(/ondemand); forecast4.OUT, ONDEMAND, MODEL -> C:/Claude/Trader/runs/ml/forecast4
    (/ondemand), C:/Claude/Trader/runs/ml/research/ml4_gap1_model.json; trader.BARS_DIR -> C:/Claude/Trader/data/bars;
    trader.ETFS_FILE -> C:/Claude/Trader/lists/etfs.txt. Nothing is written there (the guard refuses it);
  - the clock: set_now(dt) makes forecast3._now() and forecast._today_et() return dt (ET) and its date;
  - forecast5.LOG and forecast.LOG -> the list LOGS.
"""

import builtins
import io
import os
import socket
import sys
import tempfile
import types
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

SCRATCH = [None]                                           # the one folder writes may go to (set by setup)
LIVE = Path("C:/Claude/Trader")
ET = ZoneInfo("America/New_York")
LOGS = []
_NOW = [datetime(2026, 12, 11, 15, 30, tzinfo=ET)]


def _no_net(*a, **k):
    raise RuntimeError("network blocked (ml54 build harness)")


class _GatewayError(Exception):
    def __init__(self, msg="", code=None):
        super().__init__(msg)
        self.code = code


def _no_gateway(*a, **k):
    raise RuntimeError("tws.Gateway blocked (ml54 build harness)")


def _tws_stub():
    m = types.ModuleType("tws")
    m.Gateway, m.GatewayError = _no_gateway, _GatewayError
    m.load_clients = _no_gateway
    g = types.ModuleType("tws.gateway")
    g.Gateway, g.GatewayError = _no_gateway, _GatewayError
    m.gateway = g
    m.__path__ = []
    sys.modules["tws"], sys.modules["tws.gateway"] = m, g
    return m


def _allowed(p):
    try:
        rp = Path(os.path.realpath(os.fspath(p)))
    except Exception:                                       # noqa: BLE001
        return False
    here = SCRATCH[0]
    return here is not None and (rp == here or here in rp.parents)


_REAL = {}


def _guard():
    if _REAL:
        return
    _REAL.update(open=builtins.open, os_open=os.open, replace=os.replace, rename=os.rename, remove=os.remove,
                 unlink=os.unlink, mkdir=os.mkdir, rmdir=os.rmdir)

    def chk(p, what):
        if isinstance(p, int) or str(p).lower() in (os.devnull.lower(), "nul", "\\\\.\\nul"):
            return
        if not _allowed(p):
            raise PermissionError(f"ml54 harness: {what} outside the scratch folder blocked: {p}")

    def g_open(file, mode="r", *a, **k):
        if any(c in str(mode) for c in "wax+"):
            chk(file, "write")
        return _REAL["open"](file, mode, *a, **k)

    def g_os_open(path, flags, *a, **k):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC):
            chk(path, "os.open for writing")
        return _REAL["os_open"](path, flags, *a, **k)

    def two(name):
        def f(src, dst, *a, **k):
            chk(src, name)
            chk(dst, name)
            return _REAL[name](src, dst, *a, **k)
        return f

    def one(name):
        def f(p, *a, **k):
            chk(p, name)
            return _REAL[name](p, *a, **k)
        return f

    builtins.open = io.open = g_open
    os.open = g_os_open
    os.replace, os.rename = two("replace"), two("rename")
    os.remove, os.unlink, os.mkdir, os.rmdir = one("remove"), one("unlink"), one("mkdir"), one("rmdir")
    (SCRATCH[0] / "tmp").mkdir(exist_ok=True)
    tempfile.tempdir = str(SCRATCH[0] / "tmp")


def set_now(dt):
    _NOW[0] = dt


def setup(tree, scratch, data=True, clock=True, caches=True):
    """The stubs above; returns a namespace of the tree's modules. scratch: an existing folder outside the tree (the
    caller's tempfile.mkdtemp()), the only place writes may go. clock False leaves forecast3._now, forecast._today_et
    and the LOG functions as the tree has them."""
    tree = Path(tree).resolve()
    scratch = Path(scratch).resolve()
    assert scratch.is_dir() and scratch != tree and tree not in scratch.parents, (scratch, tree)
    if SCRATCH[0] is None:
        SCRATCH[0] = scratch
    assert SCRATCH[0] == scratch, (SCRATCH[0], scratch)
    socket.socket.connect = _no_net
    socket.create_connection = _no_net
    _tws_stub()
    _guard()
    sys.path.insert(0, str(tree))
    import forecast
    import forecast3
    import forecast4
    import forecast5
    import trader
    from ml_research import events, edgar_fetch as ef
    for mod in (forecast, forecast3, forecast4, forecast5, trader, events, ef):
        assert Path(mod.__file__).resolve().is_relative_to(tree), mod.__file__
    if data:
        events.ROOT, events.EDGAR = LIVE, LIVE / "data" / "edgar"
        events.LIVE_DIR = events.EDGAR / "live"
        ef.ROOT = LIVE
        trader.BARS_DIR = LIVE / "data" / "bars"
        trader.ETFS_FILE = LIVE / "lists" / "etfs.txt"
    if data and caches:
        forecast.OUT = LIVE / "runs" / "ml" / "forecast"
        forecast.ONDEMAND = forecast.OUT / "ondemand"
        forecast4.OUT = LIVE / "runs" / "ml" / "forecast4"
        forecast4.ONDEMAND = forecast4.OUT / "ondemand"
        forecast4.MODEL = LIVE / "runs" / "ml" / "research" / "ml4_gap1_model.json"
        trader.BARS_DIR = LIVE / "data" / "bars"
        trader.ETFS_FILE = LIVE / "lists" / "etfs.txt"
    ef.get = _no_net
    if not clock:
        return types.SimpleNamespace(forecast=forecast, forecast3=forecast3, forecast4=forecast4, forecast5=forecast5,
                                     trader=trader, events=events, ef=ef, tree=tree)
    forecast3._now = lambda: _NOW[0]
    forecast._today_et = lambda: _NOW[0].date()
    forecast5.LOG = lambda m: LOGS.append(m)
    forecast.LOG = lambda m: LOGS.append("forecast: " + m)
    return types.SimpleNamespace(forecast=forecast, forecast3=forecast3, forecast4=forecast4, forecast5=forecast5,
                                 trader=trader, events=events, ef=ef, tree=tree)


# ---------------------------------------------------------------- recorded forecast calls
BOOK_HEAD = "book (your whole sleeve as it is now; working orders are not counted):"


def f4_text_of(result, f4_record):
    """forecast4's text for a recorded forecast5 result: the "(research call k of N)" suffix, the book line and the
    record version (replaced by this tree's forecast4.TRACK_RECORD) taken off. None when the result was cut."""
    if not isinstance(result, str):
        return None
    lines = result.split("\n")
    if lines and lines[-1].startswith("(research call ") and lines[-1].endswith(")"):
        lines = lines[:-1]
    if any(x.startswith("[cut") for x in lines):
        return None
    lines = [x for x in lines if not x.startswith(BOOK_HEAD)]
    text = "\n".join(lines)
    i = text.find("\n\nForecast tool track record")
    if i >= 0:
        text = text[:i] + "\n\n" + f4_record
    elif text.startswith("Forecast tool track record"):
        text = f4_record
    return text
