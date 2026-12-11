"""Clayton, Wed 9 Dec 2026 (to Trader Training): keep fable-ml, cand3d-ml, cand3b (3e), cand3b-ml (3e+ML), cand4, cand4-ml,
base-30k, base-30k-ml, base-30k-wknd, base-30k-ml-wknd; "You can implement the reduction of sleeve asap"; timing "Now, close
today". The 11 others get model 'hold' (live.HOLD_MODEL: no look; their own model kept in model_held) so no further look
runs them. Their orders are cancelled and positions closed separately. --go writes sleeves.json; otherwise shows.

Note at commit (Wed 9 Dec, after the session): Clayton then chose "Yes, close now", so the TWS Gateway Owner closed
the net positions with market orders (MKT, DAY, client 1, refs cutmkt-20261209-SYM), filled 12:12:42-12:14:12 ET, not at
the close. Words in this file and in the rows or fields it wrote that say "at the close" or "MOC" are as written then.
"""
import json, sys
sys.path.insert(0, r"C:\Claude\Trader")
import paper
KEEP = {"fable-ml", "cand3d-ml", "cand3b", "cand3b-ml", "cand4", "cand4-ml", "base-30k", "base-30k-ml", "base-30k-wknd",
        "base-30k-ml-wknd"}
s = paper.sleeves()
missing = KEEP - set(s)
assert not missing, missing
drop = sorted(set(s) - KEEP)
print(len(s), "sleeves;", len(KEEP), "kept;", len(drop), "dropped:", drop)
assert len(drop) == 11, drop
when = paper.now_iso()
for n in drop:
    e = s[n]
    assert e.get("model") != "hold", n
    e["model_held"], e["model"] = e["model"], "hold"
    e["dropped"] = {"at": when, "why": "Clayton, Wed 9 Dec 2026: fewer sleeves for IBKR's 15-order limit; closed at the close"}
if "--go" in sys.argv:
    paper._write_json(paper.SLEEVES, s, indent=1)
    t = paper.sleeves()
    print("written; hold now:", sorted(k for k, v in t.items() if v.get("model") == "hold"))
    print("looking:", sorted(k for k, v in t.items() if v.get("model") != "hold"))
