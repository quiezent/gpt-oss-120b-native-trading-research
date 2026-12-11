"""Book the closing fills of the 11 sleeves dropped on Wed 9 Dec 2026 (Clayton: "You can implement the reduction of sleeve
asap"; "Now, close today"). The TWS Gateway Owner closed each symbol's net position with one MOC order on their own
client; those fills never reach client 10's sync. Each dropped sleeve closes its whole position in the symbol (as in
runs/live/cut_20261209.json, read after the cancels) at IBKR's volume-weighted price for the symbol, with a share of
IBKR's commission in proportion to its shares. Where dropped sleeves sit on both sides of a symbol, IBKR traded only the
net, and the rest crosses between those sleeves at the same price. A symbol is booked only if IBKR's net quantity equals
minus the sleeves' net and every sleeve's book still holds what the cut file says; any other symbol is listed, not booked.

Note at commit (Wed 9 Dec, after the session): Clayton then chose "Yes, close now", so the TWS Gateway Owner closed
the net positions with market orders (MKT, DAY, client 1, refs cutmkt-20261209-SYM), filled 12:12:42-12:14:12 ET, not at
the close. Words in this file and in the rows or fields it wrote that say "at the close" or "MOC" are as written then.

    python book_close.py --source <Owner's file>          # show; write nothing
    python book_close.py --source <Owner's file> --go     # append the fills to runs/fills.jsonl (once)
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Claude\Trader")
import paper  # noqa: E402

DAY = "20261209"
CUT = paper.RUNS / "live" / "cut_20261209.json"
OUT = paper.RUNS / "live" / "close_20261209_booked.json"


def signed(f):
    return f["shares"] if f["side"] in ("BOT", "BUY") else -f["shares"]


def plan(fills, cut, books):
    """-> (rows, booked {sym: summary}, refused {sym: why})."""
    by = collections.defaultdict(list)
    for f in fills:
        by[f["symbol"]].append(f)
    rows, booked, refused = [], {}, {}
    for sym in sorted(set(cut["net"]) | set(by)):
        net = cut["net"].get(sym, 0)
        fs = by.get(sym, [])
        traded = sum(signed(f) for f in fs)
        if traded != -net:
            refused[sym] = f"IBKR traded {traded:+g}, the dropped sleeves' net is {net:+g}"
            continue
        held = {s: p[sym] for s, p in cut["positions"].items() if p.get(sym)}
        moved = {s: q for s, q in held.items() if books.get(s, {}).get(sym, 0) != q}
        if moved:
            refused[sym] = f"books moved since the cut: {moved} vs now {[books.get(s, {}).get(sym, 0) for s in moved]}"
            continue
        shares = sum(f["shares"] for f in fs)
        vwap = sum(f["shares"] * f["price"] for f in fs) / shares
        com = sum(f.get("commission") or 0.0 for f in fs)
        gross = sum(abs(q) for q in held.values())
        when = max(f["time"] for f in fs)
        for s, q in sorted(held.items()):
            rows.append({"sleeve": s, "symbol": sym, "side": "SLD" if q > 0 else "BOT", "shares": abs(q), "price": vwap,
                         "commission": com * abs(q) / gross, "time": when, "crossed": len({q > 0 for q in held.values()}) > 1})
        booked[sym] = {"net": net, "ibkr_shares": shares, "vwap": round(vwap, 4), "commission": round(com, 4),
                       "sleeves": held}
    return rows, booked, refused


def fill_record(r, src):
    return {"exec_id": f"close-{DAY}-{r['symbol'].replace(' ', '_')}-{r['sleeve']}", "time": r["time"],
            "symbol": r["symbol"], "side": r["side"], "shares": r["shares"], "price": r["price"], "order_id": 0,
            "perm_id": None, "ref": f"close-{DAY}-{r['symbol']}", "exchange": "lineup close (" + str(src.get("order_type", "MOC")) + ")" + (", crossed" if r["crossed"] else ""),
            "client_id": src.get("client_id"), "liquidation": 0, "commission": r["commission"], "commission_currency": "USD",
            "sleeve": r["sleeve"], "synced": paper.now_iso(),
            "booked_by": "book_close.py (the lineup cut of Wed 9 Dec 2026: the dropped sleeves closed at the close)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    src = json.loads(Path(a.source).read_text(encoding="utf-8"))
    fills = src["fills"]
    cut = json.loads(CUT.read_text(encoding="utf-8"))
    if any(f["exec_id"].startswith(f"close-{DAY}-") for f in paper.fills()):
        sys.exit("already booked: runs/fills.jsonl holds close-20261209-* rows; nothing done")
    books = {s: {k: v["quantity"] for k, v in paper.book(s)["positions"].items()} for s in cut["positions"]}
    rows, booked, refused = plan(fills, cut, books)
    print(f"Owner's fills: {len(fills)} in {len({f['symbol'] for f in fills})} symbols; cut: {len(cut['net'])} symbols")
    print(f"booked symbols: {len(booked)}; rows: {len(rows)}; refused: {len(refused)}")
    for sym, why in refused.items():
        print("  NOT BOOKED", sym, why)
    print("crossed:", sorted({r["symbol"] for r in rows if r["crossed"]}))
    if not a.go:
        return
    if list((paper.RUNS / "live").glob("LOOKING*")):
        sys.exit("a look is running; rerun between looks")
    for r in rows:
        paper.append(paper.FILLS, fill_record(r, src))
    OUT.write_text(json.dumps({"source": a.source, "booked": booked, "refused": refused}, indent=1), encoding="utf-8")
    left = {s: {k: v["quantity"] for k, v in paper.book(s)["positions"].items() if v["quantity"]} for s in cut["positions"]}
    print("positions left in the dropped sleeves:", {s: p for s, p in left.items() if p})


if __name__ == "__main__":
    main()
