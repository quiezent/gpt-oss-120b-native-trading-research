"""What a month's sleeves still hold after their last look, wound up in one sitting, as on 9 Dec 2026: first every working order of
the sleeves is cancelled, then the TWS Gateway Owner closes the positions from their own client, then those closes are booked to
the sleeves. Only on Clayton's own word, which --word keeps in the record: his rule for December is "No, leave them open".

    python leftovers.py                                 # no connection: what each sleeve holds and the net, from the ledgers
    python leftovers.py --plan                          # the same as a file, for the Owner's dry run the day before
    python leftovers.py --cancel --word "<his words>"   # the loop stopped, in the session: cancel, make sure, write the list
    python leftovers.py --book <the Owner's file>       # show how the closes divide over the sleeves; writes nothing
    python leftovers.py --book <the Owner's file> --go  # book them, each once; run it again for what an earlier run left out

The orders go first because the closes come from another client, and a client cancels only its own orders: a stop left working on
a flat account opens a position nobody chose. From the cancels on, the positions have no stop, so the closes follow at once.
--cancel prints NOT YET and ends with status 1 while an order still works or the account does not hold what the sleeves hold.
Those symbols then stay out of the closes ("still_working", "account_differs") and the others go on (agreed with the Owner,
22 Dec; with more than five that differ nothing is sent until the cause is known). Once the closes are booked, --cancel again
lists what is left. When the connection breaks, the list has what was cancelled and "broke_off" but no "positions": --cancel must
be run again before anything is closed.

The list is runs/live/leftovers_<day>.json: "positions" {sleeve: {symbol: shares}} and "net" {symbol: shares}; --plan writes the
same into leftovers_plan_<day>.json, which --book never takes for it. The Owner's file is as on 9 Dec: {"client_id", "order_type",
"fills": [{symbol, side, shares, price, commission, exec_id, time}]}, and "marks" {symbol: price} for a symbol the sleeves hold
both ways to a net of zero: nothing of it trades at IBKR, and it is booked at that price. A symbol is booked once IBKR has traded
the sleeves' whole net in it, from a file with all its fills, an earlier day's too; a later file may hold every fill again, because
a booked row keeps the exec_ids it was made from ("made_from") and the shares of every sleeve in that booking ("parts").
"""
import argparse
import collections
import json
import subprocess
import sys
import time
from pathlib import Path

import live
import paper

WAIT_S = 45                              # how long the cancels may take to be confirmed


def running():
    """The pids of a live.py: it uses client 10, as the cancels do, and reads the ledgers."""
    return subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                           "Where-Object { $_.CommandLine -like '*live.py*' } | ForEach-Object ProcessId"], capture_output=True, text=True).stdout.split()


def holdings():
    """({sleeve: {symbol: shares}}, {symbol: net shares}) from the ledgers; a sleeve that holds nothing is left out."""
    held = {s: {k: p["quantity"] for k, p in paper.book(s)["positions"].items()} for s in paper.sleeves()}
    net = collections.Counter()
    for ps in held.values():
        net.update(ps)
    return {s: ps for s, ps in held.items() if ps}, {k: net[k] for k in sorted(net)}


def working(gw):
    """(the sleeves' orders not yet ended, this client's others): a cancel that is only asked for still counts as working."""
    rows = [o for o in gw.orders() if o.get("status") not in paper.DONE]
    names = paper.sleeves()
    return [o for o in rows if paper.sleeve_of(o.get("ref")) in names], [o for o in rows if paper.sleeve_of(o.get("ref")) not in names]


def why_not(now, any_time):
    """Why --cancel may not run now, or None."""
    if list(live.LIVE.glob("LOOKING*")):
        return "a look is running"
    if running():
        return "live.py is running: stop the loop first (runs/live/STOP)"
    today = now.strftime("%Y-%m-%d")
    on = [n for n, m in paper.sleeves().items() if m.get("model") != live.HOLD_MODEL and not (m.get("last_day") and m["last_day"] < today)]
    if on:
        return f"these sleeves still have looks to come: {on}"
    if not any_time and not (live.trading_day(now.date()) and "09:35" <= now.strftime("%H:%M") < live.close_time(now.date()).strftime("%H:%M")):
        return "the market is closed, so the positions would stand without their stops until it opens (--any-time to go on)"
    return None


def cancel_all(word, any_time=False):
    """Every working order of the sleeves cancelled and confirmed, the fills booked, the list written. 0, or 1 for NOT YET."""
    now = paper._now()
    no = why_not(now, any_time) if word.strip() else "--word is Clayton's own answer, word for word"
    if no:
        print("nothing done:", no)
        return 1
    day, by = now.strftime("%Y%m%d"), f"leftovers (Clayton: {word.strip()})"
    rec = {"at": paper.now_iso(), "by": by, "cancelled": [], "errors": []}
    try:
        with live.gateway() as gw:
            paper.sync_fills(gw)
            for o in working(gw)[0]:
                s = paper.sleeve_of(o["ref"])
                c = paper.cancel(gw, s, o["ref"], by=by)
                rec["errors" if c.get("error") else "cancelled"].append({"sleeve": s, "ref": o["ref"], **{k: o.get(k) for k in (
                    "symbol", "action", "quantity", "order_type", "limit", "aux", "status")}, **{k: c[k] for k in ("result", "error") if k in c}})
                if c.get("error"):
                    working(gw)                      # raises when it was the connection that failed, not this one cancel
            for s in paper.sleeves():                # exits the desk holds back never went to the broker
                for ref in list(paper.held_waiting(s)):
                    rec["cancelled"].append({"sleeve": s, "ref": ref, "held": True, "result": paper.cancel(gw, s, ref, by=by).get("result")})
            end = time.monotonic() + WAIT_S
            while (left := working(gw)[0]) and time.monotonic() < end:
                time.sleep(1)
            paper.sync_fills(gw)                     # what filled while the others were being cancelled
            rec["still_working"], rec["no_sleeve"] = ([{"sleeve": paper.sleeve_of(o.get("ref")), **{k: o.get(k) for k in (
                "ref", "symbol", "action", "quantity", "status")}} for o in os_] for os_ in (left, working(gw)[1]))
            account = {p["symbol"]: p["quantity"] for p in gw.positions() if p.get("quantity")}
    except Exception as e:                           # the connection, at any point: the cancels already sent stand
        rec["broke_off"] = f"{type(e).__name__}: {e}"
    else:
        rec["positions"], rec["net"] = holdings()
        rec["account_differs"] = {k: [account.get(k, 0), rec["net"].get(k, 0)] for k in sorted({*account, *rec["net"]})
                                  if account.get(k, 0) != rec["net"].get(k, 0)}
        still = {o["ref"] for o in left}             # an order that had ended by itself: its cancel is refused, and that is no failure
        rec["ended"], rec["errors"] = [x for x in rec["errors"] if x["ref"] not in still], [x for x in rec["errors"] if x["ref"] in still]
    out = live.LIVE / f"leftovers_{day}.json"
    if out.exists():                                 # a second run the same day: what the first one cancelled stays in the record
        rec["cancelled"] = list({x["ref"]: x for x in json.loads(out.read_text(encoding="utf-8"))["cancelled"] + rec["cancelled"]}.values())
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    if "broke_off" in rec:
        n, sure = len(rec["cancelled"]), sum((x["result"] or {}).get("status") in ("Cancelled", "ApiCancelled") for x in rec["cancelled"])
        done = f"{sure} orders are cancelled" + (f" and {n - sure} more asked for, not confirmed" if n > sure else "")
        live.log(f"leftovers: BROKE OFF, {rec['broke_off']}. " + (f"{done} (listed in {out}): their positions have no stop" if n else "No order is cancelled yet")
                 + ". Run --cancel again as soon as the connection is back, before anything is closed")
        return 1
    bad = [f"{len(rec[k])} {what}" for k, what in (("still_working", "orders still working"), ("errors", "cancels failed"),
                                                  ("no_sleeve", "orders of no sleeve on this client"),
                                                  ("account_differs", "symbols where the account and the sleeves differ (account, sleeves)")) if rec[k]]
    live.log(f"leftovers: {sum(x['ref'] not in still for x in rec['cancelled'])} orders cancelled"
             + (f", {len(rec['ended'])} had ended by themselves" if rec["ended"] else "")
             + f"; {sum(map(len, rec['positions'].values()))} positions of {len(rec['positions'])} sleeves in {len(rec['net'])} symbols to close, "
             f"listed in {out}" + (f"; NOT YET: {'; '.join(bad)}" if bad else ""))
    for k in ("still_working", "errors", "ended", "no_sleeve"):
        for x in rec[k]:
            print("  ", k, x)
    if rec["account_differs"]:
        print("   account_differs", rec["account_differs"])
    return 1 if bad else 0


def signed(f):
    return f["shares"] if f["side"] in ("BOT", "BUY") else -f["shares"]


def divide(src, listed, books, booked):
    """(rows, out): a sleeve's whole position in a symbol closes at IBKR's average price for the symbol, with its part of the
    commission by shares. A symbol is left out, with the reasons, unless IBKR traded exactly the sleeves' net, on one side and with
    every commission known, and each sleeve still holds what the list says. booked: the rows of earlier runs. The executions they
    were made from are left out, and a row that such a run did not get to write is made from one beside it."""
    used, sets, rows, out = set(), collections.defaultdict(dict), [], {}
    for r in booked:
        used.update(r["made_from"])
        sets[r["ref"]][r["sleeve"]] = r
    for there in sets.values():
        r = next(iter(there.values()))
        for s, q in r["parts"].items():
            if s in there:
                continue
            now = books.get(s, {}).get(r["symbol"], 0)   # no row of s: that run was stopped between two rows
            if now == q:
                rows.append({**r, "exec_id": f"{r['ref'].replace(' ', '_')}-{s}", "side": "SLD" if q > 0 else "BOT", "shares": abs(q),
                             "commission": r["commission"] * abs(q) / r["shares"], "sleeve": s})
            else:
                out[r["symbol"]] = f"an earlier run stopped before it booked {s}'s {q:+g}, and {s} holds {now:+g} now"
    flat = {(r["sleeve"], r["symbol"]) for r in booked if not books.get(r["sleeve"], {}).get(r["symbol"])} | {(r["sleeve"], r["symbol"]) for r in rows}
    by = collections.defaultdict(list)
    for f in {f["exec_id"]: f for f in src["fills"] if f["exec_id"] not in used}.values():
        by[f["symbol"]].append(f)
    last = max((f["time"] for f in src["fills"]), default=paper._now().strftime("%Y%m%d %H:%M:%S US/Eastern"))
    for sym in sorted(({k for ps in listed["positions"].values() for k in ps} | set(by)) - set(out)):
        due = {s: ps[sym] for s, ps in sorted(listed["positions"].items()) if ps.get(sym) and (s, sym) not in flat}
        fs, net = by.get(sym, []), sum(due.values())
        if not due and not fs:
            continue                                     # booked by an earlier run, and nothing of it traded since
        traded, shares = sum(map(signed, fs)), sum(f["shares"] for f in fs)
        price = sum(f["shares"] * f["price"] for f in fs) / shares if shares else (src.get("marks") or {}).get(sym)
        moved = {s: (q, books.get(s, {}).get(sym, 0)) for s, q in due.items() if books.get(s, {}).get(sym, 0) != q}
        why = []
        if moved:
            why.append(f"the books moved since the list (listed, now): {moved}")
        if traded != -net:                               # no quantity to trade: the file may lack a day, the account may never have held the net
            part = not moved and traded * net < 0 and abs(traded) < abs(net)
            why.append(f"IBKR traded {traded:+g}, the sleeves' net is {net:+g}"
                       + (": what the account still holds of it is left to trade, then give the file with all its fills" if part else ""))
        if len({signed(f) > 0 for f in fs}) > 1:
            why.append("it traded on both sides, so its average price is not the one the sleeves' shares closed at")
        if any(f.get("commission") is None for f in fs):
            why.append("the commission of a fill is missing: give the file again when it has come")
        if not why and not price:
            why.append("the sleeves net to zero, so nothing traded: give its price in the file's marks")
        if why:
            out[sym] = "; ".join(why)
            continue
        com, gross, both = sum(f["commission"] for f in fs), sum(map(abs, due.values())), len({q > 0 for q in due.values()}) > 1
        ref = f"close-{listed['day']}-{sym}"
        while ref in sets:                               # booked from a list of the same day before, and held again since
            ref += "-2"
        rows += [{"exec_id": f"{ref.replace(' ', '_')}-{s}", "time": max((f["time"] for f in fs), default=last), "symbol": sym, "side": "SLD" if q > 0 else "BOT",
                  "shares": abs(q), "price": price, "order_id": 0, "perm_id": None, "ref": ref,
                  "exchange": f"leftovers closed ({src.get('order_type', 'MKT')})" + (", crossed" if both else ""), "client_id": src.get("client_id"),
                  "liquidation": 0, "commission": com * abs(q) / gross, "commission_currency": "USD", "sleeve": s,
                  "made_from": [f["exec_id"] for f in fs], "parts": due} for s, q in due.items()]
    return rows, out


def book_closes(path, go):
    """The Owner's closes as the sleeves' fills. 0, or 1 while a position is left or a symbol could not be booked."""
    lists = sorted(live.LIVE.glob("leftovers_2*.json"))
    if not lists:
        print("nothing done: there is no runs/live/leftovers_<day>.json; --cancel writes it")
        return 1
    listed = {**json.loads(lists[-1].read_text(encoding="utf-8")), "day": lists[-1].stem.split("_")[1]}
    if "positions" not in listed:
        print(f"nothing done: {lists[-1].name} has no positions, because its --cancel broke off. Run --cancel again first")
        return 1
    books = {s: {k: p["quantity"] for k, p in paper.book(s)["positions"].items()} for s in paper.sleeves()}
    rows, out = divide(json.loads(Path(path).read_text(encoding="utf-8")), listed, books, [f for f in paper.fills() if f.get("booked_by") == "leftovers.py"])
    print(f"{lists[-1].name}: {len(rows)} rows for {len({r['symbol'] for r in rows})} symbols and {len({r['sleeve'] for r in rows})} sleeves, "
          f"commissions ${sum(r['commission'] for r in rows):,.2f}; left out: {len(out)}")
    for sym, why in out.items():
        print("   NOT BOOKED", sym, why)
    if go:
        if list(live.LIVE.glob("LOOKING*")):
            print("nothing booked: a look is running")
            return 1
        for r in rows:
            paper.append(paper.FILLS, {**r, "synced": paper.now_iso(), "booked_by": "leftovers.py"})
        live.log(f"leftovers: {len(rows)} closing rows booked from {path}; positions left in the sleeves: {holdings()[0] or 'none'}")
        return 1 if out or holdings()[0] else 0
    return 1 if out else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--cancel", action="store_true")
    ap.add_argument("--word", default="")
    ap.add_argument("--any-time", action="store_true")
    ap.add_argument("--book")
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args(argv)
    if a.cancel:
        return cancel_all(a.word, a.any_time)
    if a.book:
        return book_closes(a.book, a.go)
    held, net = holdings()
    for s, ps in held.items():
        print(f"{s:20} " + ", ".join(f"{k} {q:+g}" for k, q in sorted(ps.items())))
    print(f"{sum(map(len, held.values()))} positions of {len(held)} sleeves; the account's net: " + (", ".join(f"{k} {q:+g}" for k, q in net.items()) or "none"))
    if a.plan:
        out = live.LIVE / f"leftovers_plan_{paper._now():%Y%m%d}.json"
        out.write_text(json.dumps({"at": paper.now_iso(), "by": "a plan from the ledgers: nothing is cancelled, nothing may be closed on it",
                                   "positions": held, "net": net, "still_working": [], "account_differs": {}}, indent=1), encoding="utf-8")
        print("written:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
