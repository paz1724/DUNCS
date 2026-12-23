"""Slide data for the decks' DoA Explorer section (2026-12-10).

    python deck/explorer/deck_data.py example          the runner must be up: python deck/gui/open_gui.py
    python deck/explorer/deck_data.py check <dir> [<dir2>]   once, from the checks' records in <dir> (and <dir2>)

example: MFOCUSS at a larger pair λ against its deployed row, on the bench's first scenes of every pair cell. It runs
through the explorer's own API, as the page does, so the Estimator tab shows the same run.
-> data/simulations/results/explorer_example.json

check: the self-test (run now), parity (parity.json), the MATLAB reference check (its compare script, rerun) and the
gui-check judges' verdicts, summarised. <dir> holds refcheck_agent/ and guicheck/ of the 2026-12-09 checks; <dir2> the
later rounds' J*/verdict.md (JUDGES_MORE: Task 67's guicheck67/).
-> data/simulations/results/explorer_check.json
"""
import json, os, re, subprocess, sys, time, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "data/simulations/results"
PORT = int(os.environ.get("EXPLORER_PORT", 8790))   # deck/gui/seed_server.py; another instance: EXPLORER_PORT
POLL_S = 2.0                                  # seconds between status polls of a running job
EX_ALG, EX_PARAM, EX_VALUE = "mfocuss", "pair_lambda", 1e-2   # the example's changed parameter (the MATLAB check's)
VENV_PY = ROOT / ".venv/Scripts/python.exe"
JUDGES = ("J", "J2", "J5", "J7", "J7b", "J8", "J8b")   # the gui-check verdicts, in round order (J8: Task 65)
JUDGES_MORE = ("J9", "J9b", "J9c", "J10", "J10b", "J11", "J11b")   # Task 67's rounds (the pilot designs), Task 69's (DU's layers), Task 70's (MFOCUSS tuned), in <dir2>
REFCHECKS = ("refcheck_agent", "refcheck7")    # the 12-09 and 12-10 MATLAB checks (one scene x one setup = a run)
NO_ACTION = ("none", "ok", "n/a", "match", "design", "known")   # a judge row with this severity needed no change
NO_ACTION_MARK = ("(match",)                  # ... nor one marked as matching, e.g. "cosmetic (match)" (Task 69's judges)


def api(name, **q):
    # 127.0.0.1, not localhost: urllib on Windows tries IPv6 ::1 first and waits ~2 s per call before falling back
    url = f"http://127.0.0.1:{PORT}/api/x/{name}?" + urllib.parse.urlencode(q)
    with urllib.request.urlopen(url, timeout=600) as r:
        return json.load(r)


def run(setup):
    st = api("run", setup=json.dumps(setup))
    while st["status"] in ("queued", "running"):
        time.sleep(POLL_S)
        st = api("status", id=st["id"])
    if st["status"] != "done":
        raise SystemExit(f"{setup['alg']}: {st['status']} {st.get('error')}")
    return st


def example():
    reg = api("registry")
    pairs = [c for c in reg["cells"] if not c.startswith("single|")]
    deployed = next(p["default"] for p in reg["algorithms"][EX_ALG]["params"] if p["name"] == EX_PARAM)
    a = run(dict(alg=EX_ALG, params={EX_PARAM: EX_VALUE}, cells=pairs))
    b = run(dict(alg=EX_ALG, cells=pairs))
    ra, rb = api("result", id=a["id"]), api("result", id=b["id"])
    cmp = api("compare", a=a["id"], b=b["id"])
    cells = {c: dict(changed=ra["cells"][c], deployed=rb["cells"][c], diff=cmp[c]) for c in pairs}
    n = {v: sum(d["diff"]["verdict"] == v for d in cells.values()) for v in ("beats", "ties", "trails")}
    out = dict(alg=EX_ALG, name=reg["algorithms"][EX_ALG]["name"], chosen=reg["chosen"], param=EX_PARAM, changed=EX_VALUE,
               deployed=deployed, ids=dict(changed=a["id"], deployed=b["id"]), n_per_cell=ra["setup"]["n"],
               first=ra["setup"]["first"], elapsed_s=a["elapsed_s"], verdicts=n, cells=cells)
    (RES / "explorer_example.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"example: {EX_PARAM} {EX_VALUE:g} vs {deployed:g}: {n}; {a['elapsed_s']} s")


def selftest():
    p = subprocess.run([str(VENV_PY), "-X", "utf8", str(ROOT / "deck/explorer/selftest.py"), "--port", str(PORT)],
                       capture_output=True,
                       text=True, encoding="utf-8", cwd=ROOT)
    lines = [l for l in p.stdout.splitlines() if re.match(r"(PASS|FAIL) +\w+ ", l)]
    k = re.search(r"katex_errors=(\d+) strings=(\d+)", p.stdout)
    return dict(passed=sum(l.startswith("PASS") for l in lines), checks=len(lines),
                verdict="PASS" if "SELFTEST PASS" in p.stdout else "FAIL",
                katex_errors=int(k[1]) if k else None, latex_strings=int(k[2]) if k else None)


def parity():
    p = json.loads((ROOT / "data/simulations/explorer/parity.json").read_text(encoding="utf-8"))
    a = p["algorithms"]
    return dict(verdict="PASS" if p["pass"] else "FAIL", algorithms=len(a), scenes=sum(v["scenes"] for v in a.values()),
                mismatches=sum(v["mismatches"] for v in a.values()),
                max_diff_deg=max(v["max_diff_deg"] for v in a.values()), tol_deg=p["tol_deg"],
                sensitivity_cases=len(p["sensitivity"]), restored=all(s["restored"] for s in p["sensitivity"]))


def reference(d):
    """Every MATLAB reference check in <dir> (REFCHECKS): its compare script rerun, rows "setup | cell | k/n | maxdiff"."""
    rows = []
    for f in REFCHECKS:
        p = subprocess.run([str(VENV_PY), "-X", "utf8", str(d / f / "compare.py")], capture_output=True,
                           text=True, encoding="utf-8", cwd=ROOT)
        r = re.findall(r"^(\S+) \| (\S+) \| (\d+)/(\d+) \| maxdiff (\S+)", p.stdout, re.M)
        if not r or "MISMATCH" in p.stdout:
            raise SystemExit(f"reference {f}: no rows, or a mismatch\n" + p.stdout[-800:] + p.stderr[-800:])
        rows += r
    return dict(verdict="MATCH" if all(r[2] == r[3] for r in rows) else "MISMATCH", checks=len(REFCHECKS),
                scene_runs=sum(int(r[3]) for r in rows), matched=sum(int(r[2]) for r in rows),
                cells=len({r[1] for r in rows}), max_diff_deg=max(float(r[4]) for r in rows),
                reference="deck/hof_ref_run.m (Hof cArray, MATLAB)")


def gui_check(d, d2=None):
    rounds = []
    for j, f in [(j, d / "guicheck" / j / "verdict.md") for j in JUDGES] + \
                [(j, Path(d2) / j / "verdict.md") for j in (JUDGES_MORE if d2 else ())]:
        t = f.read_text(encoding="utf-8")
        head = "\n".join(t.splitlines()[:5])         # the verdict line: the first line, or (J9) a line below it
        rows = [l for l in t.splitlines() if re.match(r"^\| *\d+ *\|", l)]
        sev = [l.rstrip(" |").split("|")[-1].strip() for l in rows]          # the table's last column
        r = dict(judge=j, verdict="PASS" if "PASS" in head else "FAIL", rows=len(rows),
                 findings=sum(not (s.startswith(NO_ACTION) or any(m in s for m in NO_ACTION_MARK)) for s in sev))
        m = re.search(r"(\d+) of (\d+) comparable", head)
        if m:
            r.update(matched=int(m[1]), comparable=int(m[2]))
        rounds.append(r)
    rec = lambda f: len(json.loads((d / "guicheck" / f).read_text(encoding="utf-8")))
    return dict(expected=rec("E/expected.json"), shown=rec("R/shown.json"), rounds=rounds)


def check(d, d2=None):
    d = Path(d)
    out = dict(date=time.strftime("%Y-%m-%d"), selftest=selftest(), parity=parity(), reference=reference(d),
               gui_check=gui_check(d, d2))
    (RES / "explorer_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    {"example": lambda: example(), "check": lambda: check(*sys.argv[2:4])}[sys.argv[1]]()
