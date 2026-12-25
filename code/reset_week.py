"""Start a new comparison week: flatten the paper account and restart every sleeve from cash.

Clayton, 17 Oct 2026: close all positions (the sleeves' and the unattributed leftovers), then start all six
sleeves (base, rl1, opus and their -ml arms) from $30,000 cash on Monday, with no positions, notes or history.

    python reset_week.py week1            # show the plan
    python reset_week.py week1 --go       # do it (client 10; not while a look is running)
    python reset_week.py week2 --rl rl4=tinker://.../sampler_weights/rl4-stepNNN --go    # week 3 (Clayton, 24 Oct)
    python reset_week.py week3 --carry base-ml --new runs/week4_sleeves.json --go           # week 4 (Clayton, 1 Nov)

Steps: cancel every open order of this client (the sleeves' GTC orders can rest over the weekend); move the week's
ledgers to runs/archive/<week>/; write the new sleeves. paper.sync_fills never re-books an archived execution.

Positions are not touched here: closing the account's holdings and the IBKR reset are the TWS Gateway Owner's
(Clayton, 26 Oct; the reset is on Monday before the open, the weekend being for analysis and training). Monday:
create runs/live/HOLD, run this after the Gateway's 05:00 ET restart, check that no open order is left, and tell the
Owner "reset" with Clayton's amount. The Owner closes every position pre-market from client 1 (refs
reset-YYYYMMDD-SYMBOL), resets, and says "go" once the Gateway shows the new cash and no positions; then remove HOLD.
No week-4 order goes in before the go.

For January 2027 (the review of 22 Dec): stop the loop first (it reads the ledgers and uses client 10 each minute of a trading
day), and run this on a day without a session, so no order can fill while it works. The orders are cancelled before anyone
closes a position: a stop left working on a flat account opens a position nobody chose. The new sleeves are read and checked
before anything is sent. Every ledger is copied, and the new sleeves stand in runs/sleeves_new.json, before the first ledger is
removed; that file takes the place of runs/sleeves.json at the end. When the connection breaks, nothing is archived: rerun --go.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import paper
from tws import Gateway

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
LEDGERS = [RUNS / "sleeves.json", RUNS / "fills.jsonl", RUNS / "orders.jsonl", RUNS / "looks.json", RUNS / "notes.json",
           RUNS / "late_endings.json",     # the late pass's stash (8 Dec 2026), {sleeve: [...]} like notes.json
           RUNS / "live" / "place_failed.json",   # live.PF_FILE, lines on failed orders, shown once at a sleeve's next look:
                                           # left live, an old week's would be read in the new one (Jan 2027 build)
           RUNS / "live" / "memo.json", RUNS / "live" / "daily.jsonl", RUNS / "live" / "research.jsonl",
           paper.DIVIDENDS]
START_CASH = 30000.0
NEW = {"base": "base", "opus": "claude-opus-5-5"}     # plus the RL sleeve from --rl name=sampler
EFFORT = {"base": "high", "opus": "max"}             # every sleeve at maximum effort (gpt-oss high, Opus max); RL: high


def carry_rows(f, carry):
    """Keep the carried sleeves' rows of one ledger in place (the whole file is already archived)."""
    if not f.exists() or f.name == "sleeves.json":
        return
    if f.suffix == ".jsonl":
        rows = [r for r in paper.read(f) if r.get("sleeve") in carry]
        f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    else:                                   # looks.json, notes.json, memo.json: {sleeve: ...}
        d = json.loads(f.read_text(encoding="utf-8"))
        f.write_text(json.dumps({k: v for k, v in d.items() if k in carry}, indent=1), encoding="utf-8")


def new_sleeves(path):
    """The --new file as {name: entry}. Stops here, before anything is sent or moved, when it can't be used."""
    try:
        new = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"--new {path} can't be read, nothing was done: {type(e).__name__}: {e}")
    if not isinstance(new, dict) or not new:
        raise SystemExit(f"--new {path} holds no sleeves, nothing was done")
    for name, m in new.items():
        try:
            good = isinstance(m, dict) and isinstance(m.get("model"), str) and float(m["start_cash"]) > 0
        except (KeyError, TypeError, ValueError):
            good = False
        if not good:
            raise SystemExit(f"--new {path}: {name} has no model or no start_cash above 0, nothing was done")
    return new


def drop(f, new=None):
    """Remove a ledger that is already archived, or put new in its place. Another process reading it makes Windows refuse for a
    moment: ten seconds."""
    for k in range(20):
        try:
            return new.replace(f) if new else f.unlink()
        except PermissionError:
            if k == 19:
                raise
            time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("week")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--rl", help="the RL sleeve as name=tinker sampler path, e.g. rl4=tinker://...; "
                    "name=hold starts it in cash with no looks until its model is set in sleeves.json (live.HOLD_MODEL)")
    ap.add_argument("--carry", nargs="*", default=[], help="sleeves that continue: their orders stay working and their "
                    "rows stay in the live ledgers (Clayton, 1 Nov: base-ml runs 4 weeks)")
    ap.add_argument("--new", help="the new sleeves as JSON {name: {start_cash, model, ml, effort, ml_tool, label}}, instead of --rl's "
                    "base/rl/opus pairs")
    a = ap.parse_args()
    if not (a.rl or a.new):
        ap.error("give --rl or --new")
    new = new_sleeves(a.new) if a.new else {}
    carry = set(a.carry)
    old = paper.sleeves()
    if carry - set(old):
        raise SystemExit(f"not a sleeve now: {sorted(carry - set(old))}")
    if carry & set(new):
        raise SystemExit(f"in --carry and in --new: {sorted(carry & set(new))}. A sleeve goes on or starts again; nothing was done")
    for s in sorted(carry):
        print(f"carried: {s}: last_day {old[s].get('last_day') or 'none'}")
    over = [s for s in sorted(carry) if old[s].get("last_day") and f"{old[s]['last_day']} 16:00" <= f"{paper._now():%Y-%m-%d %H:%M}"]
    if over:
        raise SystemExit(f"--carry {over}: the last_day has passed, so there is no look to come while the orders work on. Give a new "
                         "last_day in runs/sleeves.json or leave the sleeve out; nothing was done")
    dest = paper.ARCHIVE / a.week
    if dest.exists():
        raise SystemExit(f"{dest} exists")
    sent = 0
    try:
        with Gateway("trader-training", timeout=30) as gw:
            paper.sync_fills(gw)
            live = [o for o in gw.orders() if o.get("status") not in ("Filled", "Cancelled", "ApiCancelled", "Inactive")]
            kept = [o for o in live if paper.sleeve_of(o.get("ref")) in carry]
            live = [o for o in live if o not in kept]
            show = lambda os_: [(o.get("ref"), o.get("symbol"), o.get("action"), o.get("quantity"), o.get("order_type")) for o in os_]
            print(f"cancel {len(live)} open orders: {show(live)}")
            print(f"keep {len(kept)} open orders of {sorted(carry)}: {show(kept)}")
            held = {s: {k: p["quantity"] for k, p in paper.book(s)["positions"].items()} for s in old}
            print(f"sleeve positions at the reset (released by the TWS Gateway Owner, carried ones kept): {held}")
            for name, m in new.items():
                print(f"new: {name}: ${float(m['start_cash']):,.0f}, {m['model']}, " + ", ".join(
                    f"{k} {m[k]}" for k in ("ml_tool", "last_day", "end_notice", "label") if k in m))
            if not a.go:
                return
            for o in live:
                try:
                    r = gw.cancel(order_id=o["order_id"])
                    sent += 1
                except Exception as e:
                    if getattr(e, "reason", None) != "not_open":
                        raise
                    r = {"status": "had already ended"}         # by itself, since the list above: the check below decides
                print("  cancel", o.get("ref"), o.get("symbol"), "->", (r or {}).get("status", r))
            left = [o for o in gw.orders() if o.get("status") not in ("Filled", "Cancelled", "ApiCancelled", "Inactive")
                    and paper.sleeve_of(o.get("ref")) not in carry]
            if left:                        # a week-4 order still working would map into its sleeve's fresh book
                raise SystemExit(f"not archived: {len(left)} orders still open after the cancels: {show(left)}; rerun --go")
            paper.sync_fills(gw)            # an order that filled while the others were being cancelled is the old week's: the
                                            # next sync would book it into the new sleeve of the same name (review, 22 Dec)
    except Exception as e:                  # the connection: the cancels already sent stand, and a rerun sends the others
        raise SystemExit(f"nothing archived, {sent} cancels sent, then {type(e).__name__}: {e}; rerun" + (" --go" if a.go else ""))
    dest.mkdir(parents=True)
    files = [f for f in LEDGERS if f.exists()]
    for f in files:                         # all copies first: a refused one leaves the week as it was
        try:
            shutil.copy2(str(f), str(dest / f.name))
        except OSError as e:
            shutil.rmtree(dest)
            raise SystemExit(f"nothing archived, the orders are cancelled: {f.name} can't be copied ({e}); rerun --go")
    sl = {k: old[k] for k in old if k in carry}
    if a.new:
        for name, m in new.items():
            top = "max" if str(m.get("model", "")).startswith("thinkingmachines/Inkling") else "high"   # each model's
            sl[name] = {"ml": False, "effort": top, **m, "start_cash": float(m["start_cash"]), "start": paper.now_iso()}   # maximum
    else:
        rl_name, rl_model = a.rl.split("=", 1)
        for name, model in {"base": NEW["base"], rl_name: rl_model, "opus": NEW["opus"]}.items():   # last week's look order
            for arm in ("", "-ml"):
                sl[name + arm] = {"start_cash": START_CASH, "start": paper.now_iso(), "model": model, "ml": arm == "-ml",
                                  "effort": EFFORT.get(name, "high")}
    fresh = RUNS / "sleeves_new.json"
    try:
        fresh.write_text(json.dumps(sl, indent=1), encoding="utf-8")
    except OSError as e:
        shutil.rmtree(dest)
        raise SystemExit(f"nothing archived, the orders are cancelled: {fresh} can't be written ({e}); rerun --go")
    for f in files:
        if carry:                           # the week stays whole in the archive; the carried rows stay live too
            carry_rows(f, carry)
        elif f.name != "sleeves.json":      # that one last, below
            try:
                drop(f)
            except OSError as e:
                raise SystemExit(f"{dest} is complete, but {f} can't be removed ({e}). Stop what holds it, remove every ledger that "
                                 f"is in {dest} from runs, then rename {fresh}, which has the new sleeves, to sleeves.json")
    try:
        drop(RUNS / "sleeves.json", fresh)
    except OSError as e:
        raise SystemExit(f"{dest} is complete, but {fresh}, which has the new sleeves, can't take the place of sleeves.json ({e}). "
                         "Stop what holds it, then rename it")
    print(f"archived to {dest}; sleeves now: {list(sl)}")


if __name__ == "__main__":
    main()
