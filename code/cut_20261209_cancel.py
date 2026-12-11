"""Clayton, Wed 9 Dec 2026: the lineup cut ("You can implement the reduction of sleeve asap"; timing "Now, close today").
The 11 dropped sleeves (model 'hold' since 11:54 ET) lose every working order: cancelled at IBKR on client 10 with
paper.cancel (by "lineup cut"), so the full sides free up. Desk-held exits are cancelled in the ledger. Fills are synced
before and after, and each dropped sleeve's positions are written for the TWS Gateway Owner's closing orders at the close.
Runs only while the loop is stopped (client 10). Without --go: no connection, shows the lineup only.

Note at commit (Wed 9 Dec, after the session): Clayton then chose "Yes, close now", so the TWS Gateway Owner closed
the net positions with market orders (MKT, DAY, client 1, refs cutmkt-20261209-SYM), filled 12:12:42-12:14:12 ET, not at
the close. Words in this file and in the rows or fields it wrote that say "at the close" or "MOC" are as written then.
"""
import json
import subprocess
import sys
import time

sys.path.insert(0, r"C:\Claude\Trader")
import os
os.chdir(r"C:\Claude\Trader")
import paper  # noqa: E402

BY = "lineup cut (Clayton, Wed 9 Dec 2026)"
OUT = paper.RUNS / "live" / "cut_20261209.json"
DONE = {"Filled", "Cancelled", "ApiCancelled", "Inactive"}
sl = paper.sleeves()
drop = sorted(n for n, v in sl.items() if v.get("model") == "hold" and v.get("dropped"))
print("dropped:", len(drop), drop)
assert len(drop) == 11, drop
if "--go" not in sys.argv:
    sys.exit(0)
out = subprocess.run(["powershell", "-NoProfile", "-Command",
                      "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'live.py' } | "
                      "ForEach-Object ProcessId"], capture_output=True, text=True).stdout.split()
assert not out, f"live.py is running: {out}"
import live  # noqa: E402

rec = {"at": paper.now_iso(), "by": BY, "cancelled": [], "errors": [], "still_working": [], "positions": {}, "net": {}}
with live.gateway() as gw:
    paper.sync_fills(gw)
    rows = gw.orders()
    for o in rows:
        s = paper.sleeve_of(o.get("ref"))
        if s in drop and o.get("status") not in DONE:
            c = paper.cancel(gw, s, o["ref"], by=BY)
            (rec["errors"] if c.get("error") else rec["cancelled"]).append(
                {"sleeve": s, "ref": o["ref"], "symbol": o.get("symbol"), "action": o.get("action"),
                 "quantity": o.get("quantity"), "type": o.get("order_type"), "status_before": o.get("status"),
                 "result": c.get("result"), "error": c.get("error")})
    for s in drop:
        for ref in list(paper.held_waiting(s)):
            c = paper.cancel(gw, s, ref, by=BY)
            rec["cancelled"].append({"sleeve": s, "ref": ref, "held": True, "result": c.get("result")})
    time.sleep(5)
    rows2 = gw.orders()
    rec["still_working"] = [{"sleeve": paper.sleeve_of(o.get("ref")), "ref": o.get("ref"), "symbol": o.get("symbol"),
                             "status": o.get("status")} for o in rows2
                            if paper.sleeve_of(o.get("ref")) in drop and o.get("status") not in DONE]
    paper.sync_fills(gw)
for s in drop:
    rec["positions"][s] = {sym: p["quantity"] for sym, p in paper.book(s)["positions"].items() if p["quantity"]}
net = {}
for s, ps in rec["positions"].items():
    for sym, q in ps.items():
        net[sym] = net.get(sym, 0) + q
rec["net"] = {k: v for k, v in sorted(net.items())}
OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
live.log(f"lineup cut: {len(rec['cancelled'])} orders of the 11 dropped sleeves cancelled, {len(rec['errors'])} errors, "
         f"{len(rec['still_working'])} still working after 5 s; positions for the close in {OUT}")
print(f"cancelled {len(rec['cancelled'])}, errors {len(rec['errors'])}, still working {len(rec['still_working'])}")
print("positions:", sum(len(v) for v in rec["positions"].values()), "in", len(rec["net"]), "symbols;",
      sum(1 for v in rec["net"].values() if v == 0), "net to zero")
for e in rec["errors"][:5]:
    print("ERR", e)
for e in rec["still_working"][:10]:
    print("STILL", e)
