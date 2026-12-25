"""carry_record on a small synthetic repo tree (ledgers, look records, bars) in a temporary folder. Offline.

    python carry_record_test.py
"""
import csv
import json
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import carry_record as C

DAYS = ["20261102", "20261103", "20261104", "20261105", "20261106", "20261109", "20261110"]


def check(name, ok, got=""):
    print(("ok   " if ok else "FAIL ") + name + (f": {got}" if got != "" else ""))
    return ok


def wj(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")


def wl(p, rows, tail=""):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows) + tail, encoding="utf-8")


def daily(root, sym, rows):
    wj(root / "data/bars" / C.fname(sym), {"symbol": sym, "what": "ADJUSTED_LAST",
       "bars": [{"date": d, "open": o, "high": max(o, c), "low": min(o, c), "close": c, "volume": 1000} for d, (o, c) in sorted(rows.items())]})


def bars30(root, sym, rows):
    b = []
    for d, (o, c) in sorted(rows.items()):
        b += [{"date": f"{d} 09:30:00 US/Eastern", "open": o, "close": o, "volume": 10},
              {"date": f"{d} 15:30:00 US/Eastern", "open": c, "close": c, "volume": 10}]
    wj(root / "data/bars30" / C.fname(sym), {"symbol": sym, "bars": b})


N = [0]


def fill(sleeve, sym, side, n, px, day, t="10:00:00"):
    N[0] += 1
    return {"exec_id": f"e{N[0]}", "sleeve": sleeve, "symbol": sym, "side": side, "shares": n, "price": px,
            "commission": 1.0, "ref": f"tt-{sleeve}-{N[0]:010x}", "time": f"{day} {t} US/Eastern"}


def look(root, day, stem, positions, hhmm):
    wj(root / "runs/live" / f"{day[:4]}-{day[4:6]}-{day[6:]}" / f"{stem}.json",
       {"time": f"{day[:4]}-{day[4:6]}-{day[6:]}T{hhmm[:2]}:{hhmm[2:]}:01-05:00", "state": {
           "value": 30000.0, "positions": [{"symbol": s, "quantity": q, "close": c} for s, q, c in positions]}})


def tree(root):
    """Two weeks. Sleeve a runs 2-10 Nov (archived week, then live: one run). Sleeve b restarts on Mon 9 Nov."""
    daily(root, "SPY", {d: (500.0 + i, 501.0 + i) for i, d in enumerate(DAYS)})
    bars30(root, "SPY", {d: (500.0 + i, 501.0 + i) for i, d in enumerate(DAYS)})
    # LNG: long carried 3->4 Nov (10 x (103 - 101) = +20) and over the weekend 6->9 Nov
    daily(root, "LNG", {"20261103": (100.0, 101.0), "20261104": (103.0, 104.0), "20261105": (104.0, 104.0),
                        "20261106": (104.0, 105.0), "20261109": (107.0, 106.0), "20261110": (106.0, 106.0)})
    bars30(root, "LNG", {"20261103": (100.0, 101.0), "20261104": (103.0, 104.0), "20261105": (104.0, 104.0),
                         "20261106": (104.0, 105.0), "20261109": (107.0, 106.0), "20261110": (106.0, 106.0)})
    # SHT: short 5 carried 3->4 Nov: -5 x (49 - 50.5) = +7.5
    daily(root, "SHT", {"20261103": (50.0, 50.5), "20261104": (49.0, 49.0)})
    bars30(root, "SHT", {"20261103": (50.0, 50.5), "20261104": (49.0, 49.0)})
    # DAY: opened and closed on 3 Nov, never carried
    daily(root, "DAY", {"20261103": (20.0, 20.0)})
    bars30(root, "DAY", {"20261103": (20.0, 20.0)})
    # SPL: 3-for-1 from 5 Nov. data/bars is split-adjusted (4 Nov close 100), the 30-minute bars of 4 Nov are not (297):
    # k = 3, raw close 300; 9 shares become 27 at 100; gap 27 x (99 - 100) = -27
    daily(root, "SPL", {"20261104": (99.0, 100.0), "20261105": (99.0, 98.0)})
    bars30(root, "SPL", {"20261104": (297.0, 300.0), "20261105": (99.0, 98.0)})
    # DIV: ex 5 Nov, 0.50 a share. data/bars before 5 Nov is dividend-adjusted by 0.99: raw close 4 Nov = 50.0;
    # gap 100 x (49.6 - 50.0) = -40; the 50.00 dividend is its own column
    daily(root, "DIV", {"20261104": (49.698, 49.5), "20261105": (49.6, 49.7)})
    bars30(root, "DIV", {"20261104": (50.2, 50.0), "20261105": (49.6, 49.7)})
    # NOB: no 30-minute bars at all, no arrival quote: k = 1, open from the daily bar, marked approximate: 10 x (31 - 30)
    daily(root, "NOB", {"20261104": (30.0, 30.0), "20261105": (31.0, 32.0)})
    # NOO: no bar on 6 Nov and no early fill: no open (gap 0, noopen); 6 Nov's close from the 9 Nov 09:00 look marks
    daily(root, "NOO", {"20261105": (20.0, 20.0)})
    # FRI: b's Friday book (restarted Monday): in no run
    daily(root, "FRI", {"20261106": (10.0, 10.0), "20261109": (12.0, 12.0)})
    bars30(root, "FRI", {"20261106": (10.0, 10.0), "20261109": (12.0, 12.0)})

    start1 = "2026-11-01T12:00:00+00:00"
    start2 = "2026-11-08T12:00:00+00:00"
    wk1 = [fill("a", "LNG", "BOT", 10, 100.0, "20261103"), fill("a", "SHT", "SLD", 5, 50.0, "20261103"),
           fill("a", "DAY", "BOT", 7, 20.0, "20261103", "11:00:00"), fill("a", "DAY", "SLD", 7, 20.0, "20261103", "14:00:00"),
           fill("a", "SHT", "BOT", 5, 49.0, "20261104"),
           fill("a", "SPL", "BOT", 9, 297.0, "20261104"), fill("a", "DIV", "BOT", 100, 50.0, "20261104"),
           fill("a", "NOB", "BOT", 10, 30.0, "20261104"),
           fill("a", "SPL", "SLD", 27, 98.0, "20261105"), fill("a", "DIV", "SLD", 100, 49.7, "20261105"),
           fill("a", "NOB", "SLD", 10, 32.0, "20261105"), fill("a", "NOO", "BOT", 5, 20.0, "20261105"),
           fill("a", "NOO", "SLD", 5, 21.0, "20261106", "10:15:00"),
           fill("b", "FRI", "BOT", 100, 10.0, "20261106")]
    arch = root / "runs/archive/week1"
    wj(arch / "sleeves.json", {"a": {"start_cash": 30000.0, "start": start1, "model": "base", "ml": True, "ml_tool": "ML2"},
                               "b": {"start_cash": 30000.0, "start": start1, "model": "base"}})
    wl(arch / "fills.jsonl", wk1)
    wl(arch / "daily.jsonl", [{"date": f"{d[:4]}-{d[4:6]}-{d[6:]}", "sleeve": s} for d in DAYS[:5] for s in "ab"])
    wl(arch / "dividends.jsonl", [{"sleeve": "a", "symbol": "DIV", "ex_date": "20261105", "quantity": 100, "per_share": 0.5,
                                   "amount": 50.0}])
    wj(root / "runs/sleeves.json", {"a": {"start_cash": 30000.0, "start": start1, "model": "base", "ml": True, "ml_tool": "ML2"},
                                    "b": {"start_cash": 30000.0, "start": start2, "model": "base"}})
    # the carried sleeve's rows stay in the live ledger too (reset_week --carry): the same exec_ids, booked once
    wl(root / "runs/fills.jsonl", [f for f in wk1 if f["sleeve"] == "a"] + [fill("a", "LNG", "SLD", 4, 106.5, "20261109")])
    wl(root / "runs/splits.jsonl", [{"symbol": "SPL", "ex_date": "20261105", "ratio": 3}])
    # look records: 3 Nov's last look agrees with the fills before it; 4 Nov's first look shows SHT wrong
    look(root, "20261103", "a-1530", [("LNG", 10, 101.0), ("SHT", -5, 50.5)], "1530")
    look(root, "20261104", "a-0900", [("LNG", 10, 101.0), ("SHT", -4, 50.5)], "0900")
    look(root, "20261109", "c-0900", [("NOO", 5, 20.5)], "0900")


def rows(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


ok = []
with tempfile.TemporaryDirectory() as d:
    root = Path(d) / "repo"
    tree(root)
    out = Path(d) / "carry"
    prow, nrow = C.record(root, out)
    P = {(r["sleeve"], r["D"], r["sym"]): r for r in prow}
    NT = {(r["sleeve"], r["D"]): r for r in nrow}
    g = lambda s, D, x: P[(s, D, x)]["pnl_gap"] if (s, D, x) in P else None
    ok += [check("a long carried 3->4 Nov: 10 x (103 - 101)", abs(g("a", "20261104", "LNG") - 20.0) < 1e-9, g("a", "20261104", "LNG")),
           check("a short carried 3->4 Nov: -5 x (49 - 50.5)", abs(g("a", "20261104", "SHT") - 7.5) < 1e-9, g("a", "20261104", "SHT")),
           check("the short's cover on 4 Nov is its session leg: -5 x (49 - 49) + 5 x (49 - 49)",
                 abs(P[("a", "20261104", "SHT")]["pnl_sess"]) < 1e-9 and P[("a", "20261104", "SHT")]["exited"] == -5),
           check("opened and closed the same day: not carried", ("a", "20261104", "DAY") not in P),
           check("the weekend night 6->9 Nov of a continuing run: 10 x (107 - 105), weekend",
                 abs(g("a", "20261109", "LNG") - 20.0) < 1e-9 and P[("a", "20261109", "LNG")]["weekend"] is True
                 and NT[("a", "20261109")]["weekend"] is True),
           check("a weekday night is not a weekend", P[("a", "20261104", "LNG")]["weekend"] is False),
           check("a split between P and D: 27 shares at 100, gap 27 x (99 - 100)",
                 P[("a", "20261105", "SPL")]["q"] == 27 and abs(P[("a", "20261105", "SPL")]["CP"] - 100.0) < 1e-9
                 and abs(g("a", "20261105", "SPL") + 27.0) < 1e-9, (P[("a", "20261105", "SPL")]["q"], g("a", "20261105", "SPL"))),
           check("a dividend on D: gap on unadjusted prices 100 x (49.6 - 50.0), the 50.00 in div_usd",
                 abs(g("a", "20261105", "DIV") + 40.0) < 1e-6 and abs(NT[("a", "20261105")]["div_usd"] - 50.0) < 1e-9,
                 (g("a", "20261105", "DIV"), NT[("a", "20261105")]["div_usd"])),
           check("no 30-minute bars: daily open, marked approximate",
                 abs(g("a", "20261105", "NOB") - 10.0) < 1e-9 and P[("a", "20261105", "NOB")]["approx_open"] is True
                 and P[("a", "20261105", "NOB")]["open_src"] == "daily_k" and NT[("a", "20261105")]["n_approx"] == 1
                 and abs(NT[("a", "20261105")]["approx_usd"] - 300.0) < 1e-9),
           check("an open from the 09:30 bar is not approximate", P[("a", "20261105", "DIV")]["approx_open"] is False),
           check("no open at all: gap 0, noopen, the close-to-close in the session leg",
                 g("a", "20261106", "NOO") == 0.0 and P[("a", "20261106", "NOO")]["noopen"] is True
                 and P[("a", "20261106", "NOO")]["approx_open"] is False and NT[("a", "20261106")]["n_noopen"] == 1
                 and abs(P[("a", "20261106", "NOO")]["pnl_sess"] - 5.0) < 1e-9, P.get(("a", "20261106", "NOO"))),
           check("a restarted sleeve's Friday book is in no run: no night into Monday for b",
                 ("b", "20261109") not in NT and not any(k[2] == "FRI" for k in P)),
           check("b's nights of its first week are recorded", ("b", "20261106") in NT and NT[("b", "20261106")]["positions"] == 0),
           check("one run for a across the archive and the live ledger", {r["run"] for r in nrow if r["sleeve"] == "a"} == {"a/W4"}
                 and NT[("a", "20261109")]["ml_tool"] == "ML2" and NT[("a", "20261109")]["fam"] == "base+tool"),
           check("duplicate exec_ids booked once: the weekend book is 10 LNG", P[("a", "20261109", "LNG")]["q"] == 10),
           check("the last look of 3 Nov agrees", NT[("a", "20261104")]["last_look_ok"] is True),
           check("the first look of 4 Nov differs (SHT -4 against -5)", NT[("a", "20261104")]["first_look_ok"] is False),
           check("no look file: no check", NT[("a", "20261105")]["first_look_ok"] is None)]
    n4 = NT[("a", "20261104")]
    # value at the close of 3 Nov: 30000 - 10 x 100 + 5 x 50 - 4 commissions (DAY in and out at 20) + 10 x 101 - 5 x 50.5
    v = 30000 - 1000 + 250 - 4.0 + 1010 - 252.5
    ok += [check("value at the close of P", abs(n4["value_P"] - v) < 1e-9, n4["value_P"]),
           check("gross, net and their multiples", abs(n4["gross_usd"] - 1262.5) < 1e-9 and abs(n4["net_usd"] - 757.5) < 1e-9
                 and abs(n4["gross_x"] - 1262.5 / v) < 1e-12 and abs(n4["net_x"] - 757.5 / v) < 1e-12),
           check("gap in $ and as % of value", abs(n4["gap_usd"] - 27.5) < 1e-9 and abs(n4["gap_pct"] - 100 * 27.5 / v) < 1e-12),
           check("no beta history: beta 1.0, so beta_net = net_x; chip 0", abs(n4["beta_net"] - n4["net_x"]) < 1e-12
                 and n4["chip_tilt"] == 0.0),
           check("top names by weight", n4["top5"].startswith("LNG L ") and "SHT S " in n4["top5"], n4["top5"]),
           check("no outside-hours fill: the leg and its counts are 0 on every night",
                 all(r["n_outside"] == 0 and r["outside_usd"] == 0 and r["outside_com_usd"] == 0 and r["n_outside_approx"] == 0
                     for r in nrow))]

    # files: re-running a night replaces its rows
    a1 = rows(out / "positions.csv")
    n1 = rows(out / "nights.csv")
    C.record(root, out, {"20261105"})
    C.record(root, out, {"20261105"})
    a2, n2 = rows(out / "positions.csv"), rows(out / "nights.csv")
    ok += [check("re-running a night replaces its rows", len(a2) == len(a1) and len(n2) == len(n1)
                 and sum(r["D"] == "20261105" for r in a2) == sum(r["D"] == "20261105" for r in a1), (len(a1), len(a2))),
           check("approx_open is a column of positions.csv", "approx_open" in a2[0] and a2[0]["approx_open"] in ("True", "False"))]

    # update(): only the nights not yet recorded, only once their bars are in
    out2 = Path(d) / "carry2"
    s1 = C.update("2026-11-05", root, out2)
    have = {r["D"] for r in rows(out2 / "nights.csv")}
    s2 = C.update("2026-11-05", root, out2)
    ok += [check("update records the nights up to the day", have == {"20261103", "20261104", "20261105"}, (s1, have)),
           check("update again: nothing new", s2.startswith("carry: nothing new"), s2)]
    spy30 = json.loads((root / "data/bars30/SPY.json").read_text())
    spy30["bars"] = [b for b in spy30["bars"] if b["date"][:8] < "20261106"]
    wj(root / "data/bars30/SPY.json", spy30)
    s3 = C.update("2026-11-06", root, out2)
    ok += [check("the night into 6 Nov waits for its 30-minute bars", "waiting for bars: 20261106" in s3
                 and "20261106" not in {r["D"] for r in rows(out2 / "nights.csv")}, s3)]

    # update() never raises
    half = root / "runs/fills.jsonl"
    half.write_text(half.read_text() + '{"exec_id": "e99", "time": "20261110 10:0', encoding="utf-8")
    s4 = C.update("2026-11-10", root, Path(d) / "carry3")
    ok += [check("a half-written fills line: nothing recorded, the line reported", s4.startswith("carry: nothing recorded; waiting")
                 and "unreadable" in s4 and not (Path(d) / "carry3" / "nights.csv").exists(), s4)]
    (root / "runs/sleeves.json").write_text('{"a": {"start_cash": 3', encoding="utf-8")
    s5 = C.update("2026-11-10", root, Path(d) / "carry4")
    s6 = C.update("2026-11-10", Path(d) / "nothing-here", Path(d) / "carry5")
    (root / "runs/sleeves.json").write_text(json.dumps({"a": {"start_cash": 30000.0, "start": "2026-11-01T12:00:00+00:00",
                                                              "model": "base"}}), encoding="utf-8")
    (root / "data/bars/SPY.json").write_text("", encoding="utf-8")
    s7 = C.update(None, root, Path(d) / "carry6")
    ok += [check("a half-written sleeves.json: a status, no exception", s5.startswith("carry: failed"), s5),
           check("no repo at all: a status, no exception", isinstance(s6, str) and s6.startswith("carry:"), s6),
           check("an empty SPY bar file: a status, no exception", s7 == "carry: no SPY daily bars; nothing recorded", s7)]

    def fresh(name):
        r = Path(d) / name
        tree(r)
        return r

    # labels come from each night's own day, not from the latest sleeves.json: a is held in the live sleeves.json
    # (model "hold", model_held "base") and its ml_tool there is now ML3
    r1 = fresh("labels")
    wj(r1 / "runs/sleeves.json", {"a": {"start_cash": 30000.0, "start": "2026-11-01T12:00:00+00:00", "model": "hold",
                                        "model_held": "base", "ml": True, "ml_tool": "ML3"},
                                  "b": {"start_cash": 30000.0, "start": "2026-11-08T12:00:00+00:00", "model": "base"}})
    wl(r1 / "runs/archive/week1/daily.jsonl", [{"date": f"{x[:4]}-{x[4:6]}-{x[6:]}", "sleeve": s, "model": "base",
                                                **({"ml_tool": "ML2.1"} if s == "a" and x == "20261104" else {})}
                                               for x in DAYS[:5] for s in "ab"])
    _, nr1 = C.record(r1, Path(d) / "carry-labels")
    A = {r["D"]: r for r in nr1 if r["sleeve"] == "a"}
    ok += [check("a held sleeve's nights keep their family (model_held)", {r["fam"] for r in A.values()} == {"base+tool"},
                 sorted({r["fam"] for r in A.values()})),
           check("ml_tool of an archived night: that week's sleeves.json", A["20261104"]["ml_tool"] == "ML2", A["20261104"]["ml_tool"]),
           check("ml_tool from P's daily record where it names one", A["20261105"]["ml_tool"] == "ML2.1", A["20261105"]["ml_tool"]),
           check("ml_tool of a night in the live week: the live sleeves.json", A["20261110"]["ml_tool"] == "ML3", A["20261110"]["ml_tool"])]

    # a missing ledger: nothing is recorded, and the status says which
    r2 = fresh("noledger")
    (r2 / "runs/sleeves.json").unlink()
    s8 = C.update("2026-11-10", r2, Path(d) / "carry-n1")
    r3 = fresh("noarchfills")
    (r3 / "runs/archive/week1/fills.jsonl").unlink()
    s9 = C.update("2026-11-10", r3, Path(d) / "carry-n2")
    ok += [check("no runs/sleeves.json: nothing recorded", "waiting for ledgers: live/sleeves.json" in s8
                 and not (Path(d) / "carry-n1" / "nights.csv").exists(), s8),
           check("no archived fills.jsonl: nothing recorded", "waiting for ledgers: week1/fills.jsonl" in s9
                 and not (Path(d) / "carry-n2" / "nights.csv").exists(), s9)]

    # a daily bar that comes a day late: the night is recorded at once, then re-recorded when the bar is in
    r4 = fresh("latebar")
    with (r4 / "runs/archive/week1/fills.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(fill("a", "NOX", "BOT", 10, 40.0, "20261104")) + "\n")
        f.write(json.dumps(fill("a", "NOX", "SLD", 10, 43.0, "20261105", "10:15:00")) + "\n")
    daily(r4, "NOX", {"20261104": (40.0, 40.0)})
    o4 = Path(d) / "carry-late"
    s10 = C.update("2026-11-05", r4, o4)
    x0 = [r for r in rows(o4 / "positions.csv") if r["sym"] == "NOX"]
    daily(r4, "NOX", {"20261104": (40.0, 40.0), "20261105": (42.0, 43.0)})
    s11 = C.update("2026-11-06", r4, o4)
    x1 = [r for r in rows(o4 / "positions.csv") if r["sym"] == "NOX"]
    ok += [check("a night with a missing daily bar: recorded, bars_ok False", len(x0) == 1 and x0[0]["bars_ok"] == "False"
                 and abs(float(x0[0]["pnl_gap"]) - 30.0) < 1e-9, (s10, x0)),
           check("the bar comes: the night is re-recorded from it, once", len(x1) == 1 and x1[0]["bars_ok"] == "True"
                 and abs(float(x1[0]["pnl_gap"]) - 20.0) < 1e-9 and "re-recorded for late daily bars: 20261105" in s11, (s11, x1)),
           check("the next update does not re-record it", "re-recorded" not in C.update("2026-11-06", r4, o4))]

    # archive sets in week order: week10 after week2, so week10's record of an exec_id wins
    r5 = fresh("order")
    (r5 / "runs/archive/week1").rename(r5 / "runs/archive/week2")
    w10 = r5 / "runs/archive/week10"
    first = json.loads((r5 / "runs/archive/week2/fills.jsonl").read_text().splitlines()[-1])     # b's: not in the live ledger
    wj(w10 / "sleeves.json", {"b": {"start_cash": 30000.0, "start": "2026-11-01T12:00:00+00:00", "model": "base"}})
    wl(w10 / "fills.jsonl", [{**first, "price": 99.0}])
    L5 = C.Ledgers(r5)
    ok += [check("archive sets in week order", [x[0] for x in L5.sets] == ["week2", "week10", "live"], [x[0] for x in L5.sets]),
           check("the later week's record of an exec_id wins", [f["price"] for f in L5.fills if f["exec_id"] == first["exec_id"]] == [99.0])]

    # look files of an unexpected shape are skipped, not fatal
    r6 = fresh("looks")
    wj(r6 / "runs/live/2026-11-09/z-0900.json", [1, 2, 3])
    wj(r6 / "runs/live/2026-11-06/a-0900.json", {"time": "2026-11-06T09:00:01-05:00", "state": {"positions": [{"quantity": 5}]}})
    s12 = C.update("2026-11-10", r6, Path(d) / "carry-looks")
    ok += [check("a look that is a JSON list, and a position with no symbol: recorded", s12.startswith("carry: recorded"), s12)]

    # recent_names: what live.refresh() adds to its bars refresh (16 Nov 2026), from every ledger set
    r7 = fresh("recent")
    wl(r7 / "runs/fills.jsonl", [fill("a", "NEWCO", "BOT", 5, 10.0, "20261112"), fill("a", "NEWCO", "SLD", 5, 11.0, "20261113"),
                                 fill("a", "OLDCO", "BOT", 5, 10.0, "20261020")])
    (r7 / "runs/archive/week5").mkdir(parents=True, exist_ok=True)
    wl(r7 / "runs/archive/week5/fills.jsonl", [fill("b", "ARCH", "BOT", 3, 20.0, "20261110")])
    got = C.recent_names(10, r7, "2026-11-16")
    ok += [check("recent_names: names with a fill in the last 10 days, the archives' too, not older ones",
                 {"NEWCO", "ARCH"} <= got and "OLDCO" not in got, sorted(got))]
    ok += [check("recent_names never raises: a folder that is not there gives an empty set",
                 C.recent_names(10, Path(d) / "no-such-root", "2026-11-16") == set())]
    wl(r7 / "runs/splits.jsonl", [{"symbol": "NEWCO", "ex_date": "20261113", "ratio": 3}, {"symbol": "NEWCO", "ex_date": "20261113", "ratio": 3}])
    ok += [check("a split row written twice is read once", len(C.Ledgers(r7).splits) == 1)]

    # outside-hours fills (Week 8; the Researcher's spec, 26 Nov). Night 3->4 Nov of a: SELL 4 LNG (held at the close) at
    # 17:30 on 3 Nov, BUY 20 NEW (a new name) at 07:10 on 4 Nov, sold in the session. Night 4->5 Nov: an MOC stamped 16:00:15
    # (no outsideRth: the session's) and an outsideRth LMT stamped 16:00:15 (outside). Weekend night 6->9 Nov: BUY 2 LNG on
    # Sunday at 20:00. b, restarted on Monday 9 Nov: SELL 100 FRI at 17:30 on Friday 6 Nov, in no run.
    r8 = fresh("outside")
    daily(r8, "NEW", {"20261104": (30.6, 31.0)})
    bars30(r8, "NEW", {"20261104": (30.6, 31.0)})
    for sym in ("MOC1", "OHL"):
        daily(r8, sym, {"20261104": (40.0, 40.0), "20261105": (41.0, 41.0)})
        bars30(r8, sym, {"20261104": (40.0, 40.0), "20261105": (41.0, 41.0)})
    x_lng = fill("a", "LNG", "SLD", 4, 101.5, "20261103", "17:30:00")
    x_new = fill("a", "NEW", "BOT", 20, 30.0, "20261104", "07:10:00")
    x_moc = fill("a", "MOC1", "BOT", 10, 40.0, "20261104", "16:00:15")
    x_ohl = fill("a", "OHL", "BOT", 10, 40.0, "20261104", "16:00:15")
    with (r8 / "runs/archive/week1/fills.jsonl").open("a", encoding="utf-8") as f:
        f.write("".join(json.dumps(x) + "\n" for x in [
            x_lng, x_new, fill("a", "NEW", "SLD", 20, 31.0, "20261104", "10:30:00"), x_moc, x_ohl,
            fill("a", "MOC1", "SLD", 10, 41.0, "20261105", "10:00:00"), fill("a", "OHL", "SLD", 10, 41.0, "20261105", "10:00:00"),
            fill("b", "FRI", "SLD", 100, 10.5, "20261106", "17:30:00")]))
    x_sun = fill("a", "LNG", "BOT", 2, 106.0, "20261108", "20:00:00")
    with (r8 / "runs/fills.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(x_sun) + "\n")
    wl(r8 / "runs/archive/week1/orders.jsonl", [
        {"time": "2026-11-04T20:00:00+00:00", "sleeve": "a", "ref": x_moc["ref"], "symbol": "MOC1", "action": "BUY",
         "quantity": 10, "order_type": "MOC", "limit": None, "tif": "DAY", "fields": {}},
        {"time": "2026-11-04T20:00:00+00:00", "sleeve": "a", "ref": x_ohl["ref"], "symbol": "OHL", "action": "BUY",
         "quantity": 10, "order_type": "LMT", "limit": 40.0, "tif": "DAY", "fields": {"outsideRth": True}}])
    look(r8, "20261104", "a-0900", [("LNG", 6, 101.0), ("SHT", -5, 50.5), ("NEW", 20, 30.0)], "0900")
    pr8, nr8 = C.record(r8, Path(d) / "carry-outside")
    P8 = {(r["sleeve"], r["D"], r["sym"]): r for r in pr8}
    N8 = {(r["sleeve"], r["D"]): r for r in nr8}

    # the sleeve's value from its fills alone, independent of carry_record: 30000 less what the kept fills cost, plus the
    # shares they leave on `day` (SPL's 3-for-1 from 5 Nov applied) at the given unadjusted prices
    by = {}
    for p in (r8 / "runs/archive/week1/fills.jsonl", r8 / "runs/fills.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            by[json.loads(line)["exec_id"]] = json.loads(line)
    fa = [x for x in by.values() if x["sleeve"] == "a"]
    dt = lambda x: (x["time"][:8], x["time"][9:17])

    def value(keep, day, prices):
        cash, q = 30000.0, {}
        for x in fa:
            if keep(x):
                n = x["shares"] if x["side"] == "BOT" else -x["shares"]
                cash -= n * x["price"] + x["commission"]
                q[x["symbol"]] = q.get(x["symbol"], 0) + n * (3 if x["symbol"] == "SPL" and dt(x)[0] < "20261105" <= day else 1)
        return cash + sum(n * prices[s] for s, n in q.items() if n)

    at_close = lambda P: (lambda x: dt(x) <= (P, "16:00:00") or (x["exec_id"] == x_moc["exec_id"] and dt(x)[0] <= P))
    at_open = lambda D: (lambda x: dt(x) < (D, "09:30:00"))
    v_c3 = value(at_close("20261103"), "20261103", {"LNG": 101.0, "SHT": 50.5})
    v_o4 = value(at_open("20261104"), "20261104", {"LNG": 103.0, "SHT": 49.0, "NEW": 30.6})
    v_c4 = value(at_close("20261104"), "20261104", {"LNG": 104.0, "SPL": 300.0, "DIV": 50.0, "NOB": 30.0, "MOC1": 40.0})
    v_o5 = value(at_open("20261105"), "20261105", {"LNG": 104.0, "SPL": 99.0, "DIV": 49.6, "NOB": 31.0, "MOC1": 41.0, "OHL": 41.0})
    v_c6 = value(at_close("20261106"), "20261106", {"LNG": 105.0})
    v_o9 = value(at_open("20261109"), "20261109", {"LNG": 107.0})
    o4, o5, o9 = N8[("a", "20261104")], N8[("a", "20261105")], N8[("a", "20261109")]
    lng4 = P8[("a", "20261104", "LNG")]
    ok += [check("outside-hours fills either side of midnight (17:30 SELL of a held name, 07:10 BUY of a new one): "
                 "gap + outside leg = value at the open - value at the close, to the cent",
                 abs(o4["gap_usd"] + o4["outside_usd"] - (v_o4 - v_c3)) < 0.005 and abs(o4["value_P"] - v_c3) < 0.005,
                 (o4["gap_usd"], o4["outside_usd"], v_o4 - v_c3)),
           check("the leg: -4 x (103 - 101.5) + 20 x (30.6 - 30.0), less 2 commissions; 2 fills, both opens exact",
                 o4["n_outside"] == 2 and abs(o4["outside_usd"] - 4.0) < 1e-9 and abs(o4["outside_com_usd"] - 2.0) < 1e-9
                 and o4["n_outside_approx"] == 0, (o4["n_outside"], o4["outside_usd"], o4["outside_com_usd"])),
           check("the gap leg is the book at the close: LNG 10 (not 6), the gap 27.5 and the value as without those fills",
                 lng4["q"] == 10 and abs(o4["gap_usd"] - 27.5) < 1e-9 and abs(o4["value_P"] - v) < 1e-9
                 and o4["positions"] == 2, (lng4["q"], o4["gap_usd"], o4["value_P"])),
           check("the session leg starts from the book at the open: 4 LNG exited, 10 x (104 - 103) - 4 x (104 - 103)",
                 lng4["exited"] == 4 and abs(lng4["pnl_sess"] - 6.0) < 1e-9 and P8[("a", "20261105", "LNG")]["q"] == 6,
                 (lng4["exited"], lng4["pnl_sess"])),
           check("a name bought outside hours and sold in the session is not carried",
                 ("a", "20261104", "NEW") not in P8 and ("a", "20261105", "NEW") not in P8),
           check("D's first look is checked against the close book plus the night's fills before it",
                 o4["first_look_ok"] is True, o4["first_look_ok"]),
           check("an MOC stamped 16:00:15 is in the close book; an outsideRth LMT stamped 16:00:15 is outside hours",
                 P8.get(("a", "20261105", "MOC1"), {}).get("q") == 10 and ("a", "20261105", "OHL") not in P8
                 and o5["n_outside"] == 1 and abs(o5["outside_usd"] - 9.0) < 1e-9, (o5["n_outside"], o5["outside_usd"])),
           check("the night across a split and a dividend: gap + outside leg = value at the open - value at the close",
                 abs(o5["gap_usd"] + o5["outside_usd"] - (v_o5 - v_c4)) < 0.005 and abs(o5["value_P"] - v_c4) < 0.005,
                 (o5["gap_usd"], o5["outside_usd"], v_o5 - v_c4)),
           check("a Sunday 20:00 fill is the weekend night's: 2 x (107 - 106) - 1, and the identity holds",
                 o9["n_outside"] == 1 and abs(o9["outside_usd"] - 1.0) < 1e-9 and abs(o9["gap_usd"] - 12.0) < 1e-9
                 and abs(o9["gap_usd"] + o9["outside_usd"] - (v_o9 - v_c6)) < 0.005, (o9["gap_usd"], o9["outside_usd"], v_o9 - v_c6)),
           check("a restarted sleeve's Friday 17:30 fill is in no run: b's new run starts at its cash",
                 ("b", "20261109") not in N8 and abs(N8[("b", "20261110")]["value_P"] - 30000.0) < 1e-9
                 and N8[("b", "20261110")]["n_outside"] == 0, N8[("b", "20261110")]["value_P"]),
           check("the new columns come after every existing one", C.NIGHT_COLS[-4:] == ["n_outside", "outside_usd", "outside_com_usd",
                 "n_outside_approx"] and rows(Path(d) / "carry-outside" / "nights.csv")[0]["n_outside"] in ("0", "1", "2"))]

    # a day factor from arrival closes across a split (SNDK, 8-for-1 ex 20 Nov 2026: no 30-minute bars, and the arrival
    # close dated the ex-date, 94.39, was IBKR's split-adjusted close of 19 Nov, so 19 Nov's k came out 0.9999, not 8).
    # SNK: 8-for-1 ex 5 Nov, data/bars split-adjusted (4 Nov close 99 = raw 792), no 30-minute bars. Arrival closes:
    # 804 on 4 Nov (raw close of 3 Nov), 99 on 5 Nov (4 Nov's close, split-adjusted), 97 on 6 Nov, 95 on 9 Nov.
    # 10 bought on 4 Nov at 808 are 80 at the open of 5 Nov: CP 792 / 8 = 99, gap 80 x (98 - 99) = -80.
    # NSP, no split: the arrival close of 5 Nov (50.5) against 4 Nov's 50: k = 1.01, as before; 10 x (51 x 1.01 - 50.5).
    # BAD: a split row with no ratio, ex 5 Nov: that day's arrival is not used; 6 Nov's still is.
    r9 = fresh("split-arrival")
    daily(r9, "SNK", {"20261103": (100.0, 100.5), "20261104": (101.0, 99.0), "20261105": (98.0, 97.0), "20261106": (96.0, 95.0)})
    daily(r9, "NSP", {"20261104": (50.0, 50.0), "20261105": (51.0, 52.0)})
    daily(r9, "BAD", {"20261104": (10.0, 10.0), "20261105": (10.0, 10.0), "20261106": (10.0, 10.0)})
    wl(r9 / "runs/splits.jsonl", [{"symbol": "SPL", "ex_date": "20261105", "ratio": 3}, {"symbol": "SNK", "ex_date": "20261105", "ratio": 8},
                                  {"symbol": "BAD", "ex_date": "20261105", "ratio": None}])
    arr = lambda sym, day, close: {"time": f"{day[:4]}-{day[4:6]}-{day[6:]}T15:00:00+00:00", "sleeve": "a", "ref": f"arr-{sym}-{day}",
                                   "symbol": sym, "action": "BUY", "quantity": 1, "order_type": "LMT", "limit": 1.0, "tif": "DAY",
                                   "fields": {}, "arrival": {"bid": close, "ask": close, "last": close, "close": close}}
    wl(r9 / "runs/orders.jsonl", [arr("SNK", "20261104", 804.0), arr("SNK", "20261105", 99.0), arr("SNK", "20261106", 97.0),
                                  arr("SNK", "20261109", 95.0), arr("NSP", "20261105", 50.5),
                                  arr("BAD", "20261105", 1.25), arr("BAD", "20261106", 10.0)])
    with (r9 / "runs/archive/week1/fills.jsonl").open("a", encoding="utf-8") as f:
        f.write("".join(json.dumps(x) + "\n" for x in [
            fill("a", "SNK", "BOT", 10, 808.0, "20261104"), fill("a", "SNK", "SLD", 80, 97.5, "20261105", "11:00:00"),
            fill("a", "NSP", "BOT", 10, 50.0, "20261104"), fill("a", "NSP", "SLD", 10, 52.0, "20261105", "11:00:00")]))
    L9 = C.Ledgers(r9)
    PR9 = C.Prices(L9, C.calendar_of(L9))
    for sym in ("SNK", "NSP", "BAD"):
        PR9._load(sym)
    pr9, _ = C.record(r9, Path(d) / "carry-split-arrival", {"20261105"})
    P9 = {(r["sleeve"], r["D"], r["sym"]): r for r in pr9}
    snk, nsp = P9.get(("a", "20261105", "SNK"), {}), P9.get(("a", "20261105", "NSP"), {})
    ok += [check("an arrival close dated a split's ex-date sets the session before's k with the ratio: 99 x 8 / 99 = 8",
                 PR9.ks["SNK"] == {"20261103": 8.0, "20261104": 8.0, "20261105": 1.0, "20261106": 1.0}
                 and PR9.flag["SNK"] == "k_from_arrival" and PR9.raw("SNK", "20261104")[1] == 792.0, sorted(PR9.ks["SNK"].items())),
           check("the night into the ex-date: 80 shares, close of P 792 / 8 = 99, gap 80 x (98 - 99) = -80",
                 snk.get("q") == 80 and abs(snk.get("CP", 0) - 99.0) < 1e-9 and abs(snk.get("pnl_gap", 0) + 80.0) < 1e-9
                 and snk.get("open_src") == "daily_k", (snk.get("q"), snk.get("CP"), snk.get("pnl_gap"))),
           check("a name with no split: k = arrival close / close of the session before, unchanged; gap 10 x (51.51 - 50.5)",
                 PR9.ks["NSP"] == {"20261104": 50.5 / 50.0} and abs(nsp.get("CP", 0) - 50.5) < 1e-9
                 and abs(nsp.get("pnl_gap", 0) - 10.0 * (51.0 * 50.5 / 50.0 - 50.5)) < 1e-9, (PR9.ks["NSP"], nsp.get("pnl_gap"))),
           check("a split row with no ratio: that arrival is not used, the next day's is",
                 PR9.ks["BAD"] == {"20261105": 1.0} and PR9._split_ratio("BAD", "20261104", "20261105") is None
                 and PR9._split_ratio("SNK", "20261105", "20261106") == 1.0, PR9.ks["BAD"])]

    # Jan 2027 build: the same split at recording time (SNDK, 8-for-1 ex Fri 20 Nov 2026). The night into the ex-date is recorded
    # at the refresh of the next trading day, when the ex-date's own k (from the next day's arrivals) is not there yet: 19
    # Nov's 8, borrowed for the 20th, opened it at 8 x 90 (-25,038.87 on base-90k-b's 40 short; +173.60 is right). SNX has
    # SNDK's shape: a short of 5 from 17 Nov, 40 from the 20th: -40 x (90 - 94.375) = +175. LTE's first arrival is after the
    # ex-date: its k of 1 is borrowed backwards, times 8. NBR, NBA and NBL have no bars at all: 19 Nov's close is the arrival's
    # and the 09:00 look's of the 20th, the arrival's alone and the look's alone, each split-adjusted: 24 x (91 - 94.5) = -84.
    # NSN has no split: today's figures, to the last bit.
    NOV = ["20261117", "20261118", "20261119", "20261120", "20261123", "20261124"]
    ADJ = dict(zip(NOV, [(101.25, 99.625), (100.625, 97.0), (101.5, 94.375), (90.0, 79.25), (98.5, 87.75), (82.75, 78.0)]))
    N18 = {"20261117": (40.1, 40.3), "20261118": (40.7, 41.1), "20261119": (41.3, 42.7), "20261120": (43.1, 43.3),
           "20261123": (43.9, 44.1), "20261124": (44.3, 44.7)}
    n18 = [fill("a", "SNX", "SLD", 5, 805.0, "20261117"), fill("a", "LTE", "SLD", 5, 805.0, "20261117"),
           fill("a", "NSN", "BOT", 7, 40.2, "20261117")] + [x for s in ("NBR", "NBA", "NBL") for x in (
               fill("a", s, "BOT", 3, 760.0, "20261119"), fill("a", s, "SLD", 4, 91.0, "20261120", "09:31:00"))]

    def at(name, last):
        """The tree as it stood once `last`'s daily bars were in: bars, look records and orders through `last`, no later."""
        r = Path(d) / name
        have = [x for x in NOV if x <= last]
        for put in (daily, bars30):
            put(r, "SPY", {x: (500.0 + i, 501.0 + i) for i, x in enumerate(NOV) if x in have})
        for sym, b in (("SNX", ADJ), ("LTE", ADJ), ("NSN", N18)):
            daily(r, sym, {x: b[x] for x in have})
        wj(r / "runs/sleeves.json", {"a": {"start_cash": 30000.0, "start": "2026-11-16T12:00:00+00:00", "model": "base"}})
        wl(r / "runs/fills.jsonl", n18)
        wl(r / "runs/splits.jsonl", [{"symbol": s, "ex_date": "20261120", "ratio": 8} for s in ("SNX", "LTE", "NBR", "NBA", "NBL")])
        wl(r / "runs/orders.jsonl", [arr(s, x, c) for s, x, c in (
            ("SNX", "20261118", 797.0), ("SNX", "20261119", 776.0), ("SNX", "20261120", 94.375), ("SNX", "20261123", 79.25),
            ("LTE", "20261123", 79.25), ("NBR", "20261120", 94.5), ("NBA", "20261120", 94.5), ("NSN", "20261119", 41.5),
            ("NSN", "20261124", 44.0)) if x <= last])
        look(r, "20261120", "a-0900", [("SNX", -40, 94.375), ("LTE", -40, 94.375), ("NBR", 24, 94.5), ("NBL", 24, 94.5), ("NSN", 7, 42.7)], "0900")
        out = Path(d) / f"carry-{name}"
        return C.update("2026-11-24", r, out), rows(out / "positions.csv"), rows(out / "nights.csv")

    s_rec, p_rec, n_rec = at("sndk-recording", "20261120")
    s_all, p_all, n_all = at("sndk-later", "20261124")
    till = lambda rs, *skip: [x for x in rs if x["D"] <= "20261120" and x.get("sym") not in skip]
    X = {(x["D"], x["sym"]): x for x in p_rec}
    f = lambda D, s, c: float(X[(D, s)][c])
    XL = {(x["D"], x["sym"]): x for x in p_all}
    ok += [check("the night into a split's ex-date, recorded at 07:30 of the next trading day: -40 x (90 - 94.375) = +175",
                 (f("20261120", "SNX", "q"), f("20261120", "SNX", "CP"), f("20261120", "SNX", "O"), f("20261120", "SNX", "C"),
                  f("20261120", "SNX", "pnl_gap")) == (-40, 94.375, 90.0, 79.25, 175.0), (s_rec, X[("20261120", "SNX")]["pnl_gap"])),
           check("the night before it, as traded: -5 x (812 - 776) = -180", f("20261119", "SNX", "pnl_gap") == -180.0
                 and f("20261119", "SNX", "CP") == 776.0, X[("20261119", "SNX")]["pnl_gap"]),
           check("recorded again when every later bar and order is there: the same rows, to the last character",
                 till(p_rec, "LTE", "NSN") == till(p_all, "LTE", "NSN") and len(till(p_rec, "LTE", "NSN")) == 6, (s_all, len(p_all))),
           check("the night after the ex-date, from its own k", float(XL[("20261123", "SNX")]["pnl_gap"]) == -40 * (98.5 - 79.25)),
           check("a k borrowed backwards over the ex-date is multiplied by the ratio: 19 Nov's close 94.375 x 8 / 8, gap +175",
                 (float(XL[("20261120", "LTE")]["CP"]), float(XL[("20261120", "LTE")]["pnl_gap"])) == (94.375, 175.0)
                 and float(XL[("20261119", "LTE")]["CP"]) == 776.0, XL[("20261120", "LTE")]["pnl_gap"]),
           check("no bars at all: the close before the ex-date from its arrival, its 09:00 look or both, un-adjusted: 24 x (91 - 94.5) = -84",
                 all((f("20261120", s, "q"), f("20261120", s, "CP"), f("20261120", s, "pnl_gap")) == (24, 94.5, -84.0)
                     and X[("20261120", s)]["close_src"] == "marks" for s in ("NBR", "NBA", "NBL")),
                 [(s, X[("20261120", s)]["CP"], X[("20261120", s)]["pnl_gap"]) for s in ("NBR", "NBA", "NBL")]),
           check("a name with no split borrows the nearest day's k as it is (18 Nov's 41.5 / 41.1), to the last bit",
                 X[("20261120", "NSN")]["CP"] == str(42.7 * (41.5 / 41.1)) and X[("20261120", "NSN")]["O"] == str(43.1 * (41.5 / 41.1)),
                 (X[("20261120", "NSN")]["CP"], X[("20261120", "NSN")]["O"]))]

    # Jan 2027 build: a dividend's ex-date for names without 30-minute bars (23 Nov to 21 Dec 2026: QYLD, BEP, AMKR, DVY, HDV, SPHB).
    # IBKR takes the dividend off the daily bars before the ex-date, and off the previous close it gives an order on it. RAW is what
    # traded, 0.50 a share ex Fri 20 Nov, 10 long from 17 Nov: into the ex-date 10 x (41.30 - 42.00) = -7.00, into the session
    # before it 10 x (41.20 - 41.00) = +2.00, both recorded the next morning and rebuilt later. DVA has an order every day; DVF only on
    # 19 Nov (its k is borrowed forwards over the ex-date), DVB only on 24 Nov (backwards), DVN none. DVM and DVL have no bars: 19 Nov's
    # close is the arrival's (41.50, less the dividend) and the 09:00 look's (42.00, as traded). DV3 has 30-minute bars: 19 Nov's k is
    # its open's, as before, to the last bit. DVS: 1.00 a share, booked after a 2-for-1 of 23 Nov, so per_share is 0.50 on 20 shares:
    # 10 x (82.60 - 84.00) = -14.00. SP0: 1 bought at 610, a 2-for-1 ex 20 Nov and no factor at all: 2 x (312 - 618 / 2) = +6.00.
    RAW = dict(zip(NOV, [(40.0, 40.4), (40.6, 41.0), (41.2, 42.0), (41.3, 41.1), (41.5, 41.9), (42.1, 42.3)]))
    RAWS = dict(zip(NOV, [(80.0, 80.8), (81.2, 82.0), (82.4, 84.0), (82.6, 82.2), (41.5, 41.9), (42.1, 42.3)]))
    RAW0 = dict(zip(NOV, [(610.0, 612.0), (614.0, 616.0), (617.0, 618.0), (312.0, 313.0), (314.0, 315.0), (316.0, 317.0)]))
    DVS = ("DVA", "DVF", "DVB", "DVN", "DV3")

    def ibkr(raw, last, *ex):
        """The daily bars through `last` as IBKR has them at the next 07:30. ex: (ex-date, split ratio, dividend a share held at the
        close before it): a split divides the bars before it from its morning on; a dividend, once the ex-date has closed, comes off
        the bar before it as a whole and off the earlier ones in proportion."""
        b, nxt = {x: raw[x] for x in raw if x <= last}, min((x for x in NOV if x > last), default=last)
        for e, m, x in ex:
            old = sorted(k for k in b if k < e <= nxt)
            for k in old:
                off = (lambda v: v - x if k == old[-1] else v * (1 - x / raw[old[-1]][1])) if e <= last else (lambda v: v)
                b[k] = tuple(off(v) / m for v in b[k])
        return b

    def dv_at(last):
        """{(D, name): row} of every night through `last`, from the files, orders and ledger rows there at the next 07:30."""
        r = Path(d) / f"dividend-{last}"
        for put in (daily, bars30):
            put(r, "SPY", {x: (500.0 + i, 501.0 + i) for i, x in enumerate(NOV) if x <= last})
        for s in DVS:
            daily(r, s, ibkr(RAW, last, ("20261120", 1, 0.5)))
        bars30(r, "DV3", {x: v for x, v in RAW.items() if x <= last})
        daily(r, "DVS", ibkr(RAWS, last, ("20261120", 1, 1.0), ("20261123", 2, 0.0)))
        daily(r, "SP0", ibkr(RAW0, last, ("20261120", 2, 0.0)))
        wj(r / "runs/sleeves.json", {"a": {"start_cash": 30000.0, "start": "2026-11-16T12:00:00+00:00", "model": "base"}})
        wl(r / "runs/fills.jsonl", [fill("a", s, "BOT", 10, 40.0, "20261117") for s in (*DVS, "DVS")] + [fill("a", "SP0", "BOT", 1, 610.0, "20261117")]
           + [x for s in ("DVM", "DVL") for x in (fill("a", s, "BOT", 10, 41.9, "20261119"), fill("a", s, "SLD", 4, 41.3, "20261120", "09:31:00")) if x["time"][:8] <= last])
        nxt = min((x for x in NOV if x > last), default=last)
        wl(r / "runs/splits.jsonl", [x for x in ({"symbol": "SP0", "ex_date": "20261120", "ratio": 2}, {"symbol": "DVS", "ex_date": "20261123", "ratio": 2})
                                     if x["ex_date"] <= nxt])
        wl(r / "runs/dividends.jsonl", [{"sleeve": "a", "symbol": s, "ex_date": "20261120", "quantity": 10, "per_share": 0.5, "amount": 5.0}
                                        for s in (*DVS, "DVM", "DVL") if last >= "20261120"]
           + [{"sleeve": "a", "symbol": "DVS", "ex_date": "20261120", "quantity": 10, "per_share": 0.5, "split_adjusted_quantity": 20, "amount": 10.0}
              for _ in range(last >= "20261120")])
        wl(r / "runs/orders.jsonl", [arr(s, x, c) for s, x, c in (
            ("DVA", "20261118", 40.4), ("DVA", "20261119", 41.0), ("DVA", "20261120", 41.5), ("DVA", "20261123", 41.1), ("DVA", "20261124", 41.9),
            ("DVF", "20261119", 41.0), ("DVB", "20261124", 41.9), ("DVM", "20261120", 41.5), ("DVS", "20261119", 82.0)) if x <= last])
        if last >= "20261120":
            look(r, "20261120", "a-0900", [("DVL", 10, 42.0)], "0900")
        out = Path(d) / f"carry-dividend-{last}"
        s = C.update("2026-11-24", r, out)
        return {(x["D"], x["sym"]): x for x in rows(out / "positions.csv")} if s.startswith("carry: recorded") else s

    V19, V20, V24 = dv_at("20261119"), dv_at("20261120"), dv_at("20261124")
    gaps = lambda V, D, names: {s: round(float(V[(D, s)]["pnl_gap"]), 9) for s in names}
    near = lambda V, D, names, x: all(abs(float(V[(D, s)]["pnl_gap"]) - x) < 1e-9 for s in names)
    no30 = DVS[:4]
    adj19 = ibkr(RAW, "20261124", ("20261120", 1, 0.5))["20261119"]
    ok += [check("the night into a dividend's ex-date, no 30-minute bars, recorded the next morning: -7.00, whether k is the day's own or borrowed",
                 near(V20, "20261120", no30, -7.0) and all(V20[("20261120", s)]["open_src"] == "daily_k" for s in no30), gaps(V20, "20261120", no30)),
           check("the same night rebuilt from later files and orders", near(V24, "20261120", no30, -7.0), gaps(V24, "20261120", no30)),
           check("the night into the session before the ex-date, recorded and rebuilt: +2.00, its open as it traded",
                 all(near(V, "20261119", no30, 2.0) and abs(float(V[("20261119", s)]["O"]) - 41.2) < 1e-9 for V in (V19, V20, V24) for s in no30),
                 [gaps(V, "20261119", no30) for V in (V19, V20, V24)]),
           check("no bars at all: 19 Nov's close is 42.00 from the arrival (the dividend added back) and from the look (as it is)",
                 all(float(V[("20261120", s)]["CP"]) == 42.0 and V[("20261120", s)]["close_src"] == "marks" for V in (V20, V24) for s in ("DVM", "DVL"))
                 and near(V20, "20261120", ("DVM", "DVL"), 10 * (41.3 - 42.0)), [V20[("20261120", s)]["CP"] for s in ("DVM", "DVL")]),
           check("a name with 30-minute bars keeps k = 09:30 bar / daily open and nothing else, to the last bit",
                 V24[("20261120", "DV3")]["CP"] == str(adj19[1] * (41.2 / adj19[0])) and V24[("20261119", "DV3")]["O"] == str(adj19[0] * (41.2 / adj19[0]))
                 and V24[("20261120", "DV3")]["open_src"] == "bars30", V24[("20261120", "DV3")]["CP"]),
           check("a dividend booked after a later split: per_share is put back on the shares held at the close before",
                 all(near(V, "20261120", ("DVS",), -14.0) for V in (V20, V24)) and near(V24, "20261123", ("DVS",), 20 * (41.5 - 41.1)),
                 [gaps(V, "20261120", ("DVS",)) for V in (V20, V24)]),
           check("no factor at all over a split: 2 x (312 - 309) = +6.00, and as traded before it: 617 - 616 = +1.00, also at 07:30 of the ex-date",
                 all(near(V, "20261120", ("SP0",), 6.0) and V[("20261120", "SP0")]["q"] == "2" for V in (V20, V24))
                 and all(near(V, "20261119", ("SP0",), 1.0) and float(V[("20261119", "SP0")]["CP"]) == 616.0 for V in (V19, V20, V24)),
                 [gaps(V20, "20261120", ("SP0",)), *(gaps(V, "20261119", ("SP0",)) for V in (V19, V20, V24))])]

    # BEP as it was: 0.392 a share ex 8 Dec 2026, the file's bars and the orders' arrival closes of the time. It traded at 34.49 at the
    # close of 4 Dec, 34.19 and 34.52 on the 7th and 34.22 at the open of the 8th; IBKR gave the 7th's close as 34.13 on the 8th, 34.128
    # rounded. 70 into the 7th: -21.00, and 60 into the 8th: -18.00 (rebuilt as -48.30 and +5.52 before).
    rb = Path(d) / "bep"
    DEC = {"20261203": (33.732542, 34.454253), "20261204": (34.513571, 34.098341), "20261207": (33.798, 34.128), "20261208": (34.22, 33.94), "20261209": (33.75, 34.12)}
    for put in (daily, bars30):
        put(rb, "SPY", {x: (500.0 + i, 501.0 + i) for i, x in enumerate(DEC)})
    daily(rb, "BEP", DEC)
    wj(rb / "runs/sleeves.json", {"a": {"start_cash": 30000.0, "start": "2026-11-30T00:35:00+00:00", "model": "base"}})
    wl(rb / "runs/fills.jsonl", [fill("a", "BEP", "BOT", 70, 34.9, "20261204"), fill("a", "BEP", "SLD", 10, 34.3, "20261207")])
    wl(rb / "runs/dividends.jsonl", [{"sleeve": "a", "symbol": "BEP", "ex_date": "20261208", "quantity": 60, "per_share": 0.392, "amount": 23.52}])
    wl(rb / "runs/orders.jsonl", [arr("BEP", x, c) for x, c in (("20261203", 34.51), ("20261204", 34.85), ("20261207", 34.49), ("20261208", 34.13))])
    PB = {x["D"]: x for x in C.record(rb, Path(d) / "carry-bep")[0]}
    ok += [check("BEP over its dividend, rebuilt: -21.00 into 7 Dec and -18.00 into the 8th, every price the cent it traded at",
                 all(abs(PB[D]["pnl_gap"] - x) < 1e-3 for D, x in (("20261207", -21.0), ("20261208", -18.0)))
                 and [round(PB["20261208"][c], 5) for c in ("CP", "O", "C")] == [34.52, 34.22, 33.94], [PB[D]["pnl_gap"] for D in ("20261207", "20261208")])]

    # Jan 2027 build: whole shares after a split, as the books. RVS: 1-for-10 ex 20 Nov, 4.00 at the close of the 19th, 41.00 at the
    # open of the 20th. b holds 25: 2 carried into the 20th and half a share paid in cash (20.00); the 2 are sold, and nothing is
    # carried on. c holds 25 and sells 5 at 17:30 on the 19th: 2 are left, and the gap leg (2.5 x (41 - 40)) and the outside leg
    # (-0.5 x (41 - 41) - 1) add up to the value at the open less the value at the close. d buys 5 at 17:30: none is left.
    r11 = Path(d) / "whole"
    RAWR = dict(zip(NOV, [(3.9, 3.9), (3.95, 3.95), (4.0, 4.0), (41.0, 42.0), (43.0, 43.5), (44.0, 44.0)]))
    for put in (daily, bars30):
        put(r11, "SPY", {x: (500.0 + i, 501.0 + i) for i, x in enumerate(NOV)})
    daily(r11, "RVS", ibkr(RAWR, "20261124", ("20261120", 0.1, 0.0)))
    bars30(r11, "RVS", RAWR)
    wj(r11 / "runs/sleeves.json", {s: {"start_cash": 30000.0, "start": "2026-11-16T12:00:00+00:00", "model": "base"} for s in "bcd"})
    wl(r11 / "runs/fills.jsonl", [fill("b", "RVS", "BOT", 25, 3.9, "20261117"), fill("b", "RVS", "SLD", 2, 42.5, "20261120", "11:00:00"),
                                  fill("c", "RVS", "BOT", 25, 3.9, "20261117"), fill("c", "RVS", "SLD", 5, 4.1, "20261119", "17:30:00"),
                                  fill("d", "RVS", "BOT", 5, 4.1, "20261119", "17:30:00")])
    wl(r11 / "runs/splits.jsonl", [{"symbol": "RVS", "ex_date": "20261120", "ratio": 0.1}])
    for s in "bc":
        look(r11, "20261120", f"{s}-0900", [("RVS", 2, 40.0)], "0900")
        look(r11, "20261120", f"{s}-1530", [("RVS", 2, 42.0)] if s == "c" else [], "1530")
    pr11, nr11 = C.record(r11, Path(d) / "carry-whole")
    P11, N11 = {(x["sleeve"], x["D"]): x for x in pr11}, {(x["sleeve"], x["D"]): x for x in nr11}
    v_b = 30000 - 25 * 3.9 - 1 + 0.5 * 40.0 + 2 * 42.5 - 1
    b20, c20, d20 = N11[("b", "20261120")], N11[("c", "20261120")], N11[("d", "20261120")]
    import paper                                       # its rule; paper opens no connection on import
    ok += [check("25 shares through a 1-for-10: 2 are carried, gap 2 x (41 - 40), and the first look of the ex-date agrees",
                 P11[("b", "20261120")]["q"] == 2 and abs(b20["gap_usd"] - 2.0) < 1e-9 and b20["first_look_ok"] is True, P11[("b", "20261120")]["q"]),
           check("the 2 are sold: nothing is carried on, the half share is cash at the close before, and the last look agrees",
                 ("b", "20261123") not in P11 and ("b", "20261124") not in P11 and abs(N11[("b", "20261123")]["value_P"] - v_b) < 1e-9
                 and N11[("b", "20261123")]["last_look_ok"] is True, (N11[("b", "20261123")]["positions"], N11[("b", "20261123")]["value_P"], v_b)),
           check("5 sold after the close on the eve go through the split with the 25: gap + outside leg = value at the open - value at the close",
                 abs(c20["gap_usd"] + c20["outside_usd"] - (5 * 4.1 - 1 + 2 * 41.0 - 25 * 4.0)) < 1e-9 and c20["first_look_ok"] is True
                 and P11[("c", "20261123")]["q"] == 2 and N11[("c", "20261123")]["last_look_ok"] is True, (c20["gap_usd"], c20["outside_usd"], P11[("c", "20261123")]["q"])),
           check("5 bought after the close on the eve leave no share to carry", not any(k[0] == "d" for k in P11) and abs(d20["outside_usd"] + 1.0) < 1e-9
                 and abs(N11[("d", "20261123")]["value_P"] - (30000 - 20.5 - 1 + 0.5 * 42.0)) < 1e-9, N11[("d", "20261123")]["value_P"]),
           check("split_qty is paper.split_qty", all(C.split_qty(q, r)[0] == paper.split_qty(q, r)[0] and abs(C.split_qty(q, r)[1] - paper.split_qty(q, r)[1]) < 1e-12
                                                     for q in (0, 1, 7, 25, 56, -7, -25) for r in (8, 3, 2, 1.5, 1.25, 0.1, 0.05, 1 / 3, 1 / 15)))]

    # the sessions: 09:30:00 to the close, both included; 13:00 on a half day, as live.HALF_DAYS
    import re
    import types
    live_half = re.search(r"^HALF_DAYS = (\{[^}]*\})", (C.ROOT / "live.py").read_text(encoding="utf-8"), re.M).group(1)
    nL, cal = types.SimpleNamespace(orders={}), ["20261125", "20261127", "20261130"]
    no = lambda dd, t: C.night_of(nL, {"d": dd, "t": t}, cal, set(cal))
    ok += [check("HALF_DAYS is live.HALF_DAYS", C.HALF_DAYS == {C.ymd(x) for x in eval(live_half)}, sorted(C.HALF_DAYS)),
           check("which night a fill is in: the close and the open in the session, 13:00 on a half day, a holiday's in the night",
                 no("20261125", "16:00:00") == ("20261125", False) and no("20261125", "16:00:01") == ("20261127", True)
                 and no("20261126", "12:00:00") == ("20261127", True) and no("20261127", "09:29:59") == ("20261127", True)
                 and no("20261127", "09:30:00") == ("20261127", False) and no("20261127", "13:00:00") == ("20261127", False)
                 and no("20261127", "13:30:00") == ("20261130", True) and no("20261130", "17:00:00") == (None, True))]

    # Jan 2027 build: a restart after a day's close (January's was planned for Thu 31 Dec, 17:10 ET; Fri 6 Nov stands in for it). The
    # old e holds 10 LNG from 3 Nov and sold 7 DAY short on the 5th; on the 6th its stop sells the LNG and nothing buys the DAY back.
    # The 6th is its last day, and the new e starts flat on Mon 9 Nov. h restarts at 12:00 on the 6th, in the session: its first day is
    # the 6th, as before, and the old h ends on the 5th.
    r12 = Path(d) / "evening"
    for put in (daily, bars30):
        for sym, x0 in (("SPY", 500.0), ("LNG", 100.0), ("DAY", 20.0)):
            put(r12, sym, {x: (x0 + i, x0 + i + 1) for i, x in enumerate(DAYS)})
    a12, m12 = r12 / "runs/archive/week1", {"start_cash": 30000.0, "start": "2026-11-01T12:00:00+00:00", "model": "base"}
    wj(a12 / "sleeves.json", {"e": m12, "h": m12})
    wl(a12 / "daily.jsonl", [{"date": f"{x[:4]}-{x[4:6]}-{x[6:]}", "sleeve": s} for x in DAYS[:5] for s in "eh"])
    wl(a12 / "fills.jsonl", [fill("e", "LNG", "BOT", 10, 101.0, "20261103"), fill("e", "DAY", "SLD", 7, 23.0, "20261105"),
                             fill("e", "LNG", "SLD", 10, 103.5, "20261106", "11:00:00"), fill("h", "LNG", "BOT", 10, 101.0, "20261103")])
    wj(r12 / "runs/sleeves.json", {"e": {**m12, "start": "2026-11-06T22:10:00+00:00"}, "h": {**m12, "start": "2026-11-06T17:00:00+00:00"}})
    wl(r12 / "runs/fills.jsonl", [fill("h", "LNG", "BOT", 3, 104.0, "20261106", "13:00:00")])
    pr12, nr12 = C.record(r12, Path(d) / "carry-evening")
    nights = lambda s: [(x["run"], x["D"][4:], x["positions"]) for x in nr12 if x["sleeve"] == s]
    e6 = {x["sym"]: (x["q"], x["exited"]) for x in pr12 if x["sleeve"] == "e" and x["D"] == "20261106"}
    # month_final's rule against this one, for a start at every half hour from 23 Nov to 4 Jan: weekends, holidays and half days
    live_off = re.search(r"^HOLIDAYS = (\{[^}]*\})", (C.ROOT / "live.py").read_text(encoding="utf-8"), re.M).group(1)
    trading = lambda x: x.weekday() < 5 and x.isoformat() not in eval(live_off)
    sys.modules["live"] = types.SimpleNamespace(trading_day=trading)     # all that month_final takes from it here
    import month_final
    hour = [datetime(2026, 11, 23, tzinfo=C.ET) + timedelta(minutes=30 * i) for i in range(43 * 48)]
    sess = sorted({f"{x:%Y%m%d}" for x in hour if trading(x.date())} | {"20270105"})
    odd = [x.isoformat() for x in hour if C.first_session(x.isoformat(), sess) != f"{month_final.first_session(x.isoformat()):%Y%m%d}"]
    ok += [check("restarted at 17:10: that day is the old run's last, with its stop and its short, and the new run starts flat on Monday",
                 nights("e") == [("e/W4", "1103", 0), ("e/W4", "1104", 1), ("e/W4", "1105", 1), ("e/W4", "1106", 2), ("e/W5", "1110", 0)]
                 and e6 == {"LNG": (10, 10), "DAY": (-7, 0)} and [x["value_P"] for x in nr12 if x["run"] == "e/W5"] == [30000.0], nights("e")),
           check("restarted in the session: that day is the new run's first, as before",
                 nights("h") == [("h/W4", "1103", 0), ("h/W4", "1104", 1), ("h/W4", "1105", 1), ("h/W4", "1109", 1), ("h/W4", "1110", 1)]
                 and [x["q"] for x in pr12 if x["sleeve"] == "h"] == [10, 10, 3, 3], nights("h")),
           check("a run's first day is month_final.first_session, for a start at every half hour from 23 Nov to 4 Jan", len(hour) == 2064 and not odd, odd[:3]),
           check("a start after the last daily bar: the day itself, or the next one once it has closed",
                 [C.first_session(x, ["20261230", "20261231"]) for x in ("2027-01-04T13:00:00+00:00", "2026-12-31T22:10:00+00:00", "2026-12-31T20:59:59+00:00")]
                 == ["20270104", "20270101", "20261231"])]
print("ALL OK" if all(ok) else "FAILED")
