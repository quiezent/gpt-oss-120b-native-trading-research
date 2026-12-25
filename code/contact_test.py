"""Who the desk says it is when it reads a public site (22 Dec 2026): a plain client name; to the SEC alone, which asks automated
readers for a contact, also the user variable SEC_CONTACT, which Clayton sets himself. No address is written in a tracked script.
And how long a look waits for the SEC when it does not answer. No network, no Gateway; the variable's real value is never read here."""
import json
import re
import subprocess
import tempfile
import threading
import types
from datetime import datetime, timezone
from pathlib import Path

import ml_tools
import tools
from ml_research import edgar_fetch, events, keys, livenews, macro_fetch, simnews

ROOT = Path(__file__).resolve().parent
ok = True


def check(name, cond, got=""):
    global ok
    ok &= bool(cond)
    print(("ok   " if cond else "FAIL ") + name, "" if cond else got)


def sec_name(value):
    keys.get = lambda name: value if name == "SEC_CONTACT" else None
    edgar_fetch._local.__dict__.clear()
    return edgar_fetch.session().headers["User-Agent"]


real = keys.get
try:
    check("SEC: the plain name and the variable's contact", sec_name("someone at example") == f"{edgar_fetch.UA} someone at example")
    check("SEC: the plain name alone when the variable is not set", sec_name(None) == edgar_fetch.UA)
finally:
    keys.get = real
    edgar_fetch._local.__dict__.clear()
check("Kalshi and the Federal Reserve: the plain name alone", macro_fetch._session().headers["User-Agent"] == macro_fetch.UA)
check("neither plain name holds a person, a project or an address", all(re.fullmatch(r"market-[a-z]+/\d\.\d", x) for x in
      (edgar_fetch.UA, macro_fetch.UA)), (edgar_fetch.UA, macro_fetch.UA))
files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "*.py", "*.ps1", "*.sh", "*.cmd", "*.bat"], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8").stdout.split("\n")       # a script not yet added counts too
held = []
for f in (x for x in files if x):
    p = ROOT / f
    if p.exists():
        for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").split("\n"), 1):
            if re.search(r"[A-Za-z0-9._%+-]+(?:@|%40)[A-Za-z0-9-]+\.[A-Za-z]{2,}", line):
                held.append(f"{f}:{n}")
check(f"no address in the {sum(map(bool, files))} scripts", not held and any(files), held)

# ---------------------------------------------------------------- a refusal inside a look
naps, asked = [], []


class Answer:
    status_code, text, content = 403, "", b""


def tries(contact, look, code=403):
    naps.clear(), asked.clear()
    Answer.status_code = code
    keys.get = lambda name: contact if name == "SEC_CONTACT" else None
    edgar_fetch._local.__dict__.clear()
    edgar_fetch._DOWN.clear()
    edgar_fetch._local.s = type("S", (), {"get": staticmethod(lambda url, timeout: asked.append(timeout) or Answer)})
    if look:
        with edgar_fetch.in_look():
            got = edgar_fetch.get("https://example.invalid/x")
    else:
        got = edgar_fetch.get("https://example.invalid/x")
    return got, len(asked), sum(naps)


wait, sleep = edgar_fetch.LIM.wait, edgar_fetch.time.sleep
edgar_fetch.LIM.wait, edgar_fetch.time.sleep = (lambda: None), naps.append
try:
    check("no contact set: a 403 is not tried again, in a look or not", tries(None, True) == tries(None, False) == (None, 1, 0))
    check("inside a look a refusal costs two tries and five seconds", tries("c", True) == tries("c", True, 503) == (None, 2, 5), tries("c", True))
    check("the evening's readers wait a block out as before", tries("c", False) == (None, 7, 1230), tries("c", False))
finally:
    edgar_fetch.LIM.wait, edgar_fetch.time.sleep = wait, sleep
    keys.get = real
    edgar_fetch._local.__dict__.clear()
    edgar_fetch._DOWN.clear()

# ---------------------------------------------------------------- a look's research calls while the SEC does not answer
clock, asked = [0.0], []                    # the reader's time: sleeps and time-outs are added up, not waited
answer = {}                                 # site or page -> a status code, None (no answer in time), or what gives a 200's text
LISTS, PAGES = "data.sec.gov", "www.sec.gov"


class Site:
    def get(self, url, timeout):
        site = url.split("/")[2]
        asked.append(site)
        a = answer.get(url.split("/")[-1], answer.get(site, lambda: None))
        if a is None:
            clock[0] += timeout[1] if isinstance(timeout, tuple) else timeout
            raise edgar_fetch.requests.exceptions.ReadTimeout("no answer")
        text = callable(a) and a() or "{}"
        return types.SimpleNamespace(status_code=200 if callable(a) else a, text=text, content=text.encode())


def call(name, args):
    """One research call as each look makes it, in a thread of its own: (its text, requests, seconds)."""
    out, t0 = [], clock[0]
    asked.clear()
    t = threading.Thread(target=lambda: out.append(tools.run(types.SimpleNamespace(news=lambda sym, limit, providers=None: []), name, args)))
    t.start(), t.join()
    return out[0], len(asked), clock[0] - t0


def lists(gw, args, **k):                   # what forecast.run asks of the SEC: one list a name (events.live)
    notes = []
    for s in args["symbols"]:
        events._submissions_live(livenews._COMP[s]["cik"], datetime.now(timezone.utc), notes, s)
    return "; ".join(notes)


def later(s):
    clock[0] += s


tmp = Path(tempfile.mkdtemp())
acc = "0000000001-27-000001"
kept = [(m, a, getattr(m, a)) for m, a in ((edgar_fetch, "time"), (edgar_fetch, "session"), (edgar_fetch.LIM, "wait"), (events, "LIVE_DIR"),
        (livenews, "LIVE"), (livenews, "_COMP"), (simnews, "_ARCHIVE"), (ml_tools, "module"), (keys, "get"))]
try:
    edgar_fetch.time = types.SimpleNamespace(sleep=later, monotonic=lambda: clock[0])
    edgar_fetch.session, edgar_fetch.LIM.wait = Site, lambda: None
    events.LIVE_DIR = livenews.LIVE = tmp
    livenews._COMP = {s: {"cik": k} for k, s in enumerate("ABCDEFGH", 1)}
    simnews._ARCHIVE = simnews.Archive({}, {}, [], [], {}, tmp, tmp)
    ml_tools.module = lambda v=None: types.SimpleNamespace(run=lists)
    keys.get = lambda name: "c"
    (tmp / "20261221").mkdir()
    (tmp / "20261221" / "CIK0000000002.json").write_text("{}", encoding="utf-8")
    livenews._SEEN[acc] = {"t": 0, "symbols": ["A"], "form": "8-K", "name": "A", "cik": 1, "accessionNumber": acc, "items": ["2.02"],
                           "primaryDocument": "x.htm"}
    article = {"provider": "EDGAR", "article_id": acc}
    for a, secs in ((429, 5), (503, 5), (403, 5), (None, 45)):
        later(301)
        answer[LISTS] = answer[PAGES] = a
        got = [call("news", {"symbol": "A"}), call("forecast", {"symbols": list("ABCDEFGH")}), call("article", article), call("article", article)]
        check(f"the SEC {'is silent' if a is None else f'answers {a}'}: a look's first read of each site costs two tries, {secs} s; the next none, in any look",
              [g[1:] for g in got] == [(2, secs), (0, 0), (2, secs), (0, 0)], [g[1:] for g in got])
    check("  the news and the forecast say so, and which day's list they use", "A: EDGAR unreachable" in got[0][0]
          and "B: EDGAR unreachable, using 20261221's copy" in got[1][0] and got[1][0].count("EDGAR unreachable") == 8, got[:2])
    check("  the filing's text: said not to be read", all(g[0].endswith("\n\n" + livenews.NOT_READ) for g in got[2:]), got[2:])
    later(301)
    answer[LISTS] = 429
    call("news", {"symbol": "A"})
    answer.clear()
    later(299)
    n = [call("news", {"symbol": "C"})[1]]
    later(1)
    check("after five minutes the site is asked again", n + [call("forecast", {"symbols": list("CD")})[1]] == [0, 2], n)

    def refused():                          # another look's read of the site, while this one is under way
        answer[LISTS] = 429
        call("news", {"symbol": "A"})
        n.append(call("news", {"symbol": "A"})[1])
        answer.clear()
    answer[LISTS] = refused
    call("news", {"symbol": "E"})
    check("  and sooner when a look's read of it works", (n[1:], call("news", {"symbol": "F"})[1]) == ([0], 1), n)
    index = {f"{acc}-index.htm": lambda: '<table><tr><td>1</td><td>8-K</td><td><a href="/Archives/x.htm">x.htm</a></td><td>8-K</td><td>1</td></tr></table>'}
    for what, pages, reads in (("its index answers 404", {PAGES: 404}, 1), ("400", {PAGES: 400}, 1), ("410", {PAGES: 410}, 1), ("its document answers 404", {**index, PAGES: 404}, 2)):
        answer.clear(), answer.update(pages)
        got = [call("article", article), call("article", article)]
        check(f"a filing's page that is not there is an answer ({what}): nothing is remembered, and the text is said not to be read",
              [g[1:] for g in got] == [(reads, 0), (reads, 0)] and all(g[0].endswith("\n\n" + livenews.NOT_READ) for g in got), got)
    old = "\n\nNo press release or exhibit text is cached for this filing; the items above are what it covers."
    answer.clear()
    got = [call("article", article)]                                # an index that names no document
    livenews._SEEN[acc]["items"] = ["5.02"]
    got.append(call("article", article))                            # items whose text is never fetched
    livenews._SEEN[acc]["items"] = ["2.02"]
    check("a filing without a text to read says so as before", [g[1] for g in got] == [1, 0] and all(g[0].endswith(old) for g in got), got)
    answer.update(index)
    answer["x.htm"] = lambda: "<html><body><p>A reports a record quarter.</p></body></html>"
    got = call("article", article)
    check("  and one whose pages are read gives the text", got[0].endswith("\n\nA reports a record quarter."), got)
    answer[LISTS] = 429
    call("news", {"symbol": "G"})           # the site is left alone from here on, by the looks
    asked.clear()
    t0, _ = clock[0], edgar_fetch.get(f"https://{LISTS}/x")
    check("outside a look the seven tries are kept, whatever a look met", (len(asked), clock[0] - t0) == (7, 1230), (len(asked), clock[0] - t0))
    later(301)
    edgar_fetch.get(f"https://{LISTS}/x")
    answer.clear()
    check("  and what it meets stops no look", call("news", {"symbol": "H"})[1] == 1)
finally:
    for m, a, v in kept:
        setattr(m, a, v)
    livenews._SEEN.pop(acc, None)
    edgar_fetch._DOWN.clear()
print("ALL OK" if ok else "FAILED")
raise SystemExit(not ok)
