"""Headless self-test of the DoA Explorer (Task 63, 2026-12-09). Needs the runner: python deck/gui/open_gui.py

    python deck/explorer/selftest.py [--port 8790]

Checks, each printed PASS/FAIL, then SELFTEST PASS/FAIL:
 1. registry: 16 algorithms (11 deployed, 5 pilot designs); every parameter's "where" (file:line) is a real line
    that names it
 2. blocks.json is the export of the current deck/build_algo_deck.py and deck/build_swincaps_deck.py (source hashes)
 3. candidates: each algorithm's per-cell GOSPA equals the bench table's (eval_150.json, index 4), the pilot designs'
    the pilot's bench run's (swincaps_pilot_bench.json), so the page's published numbers are theirs
 4. a preset opens at once and its per-cell GOSPA equals the bench table's; so for a pilot design (DoA-Swin-Tok)
 5. a fresh run with a changed parameter completes; its per-cell summary is the RMS of its own records
 6. the debug scene of a run gives the same final angles and GOSPA as the run's record of that scene
 6b. the same for a network (DoAFormer-Lite) on a pair cell: its forward pass runs on a server thread
 7. block figures: every algorithm's block figures exist (drawn live on the example scene, or the deck's own image);
    MUSIC's are all drawn live
 8. the page, in headless Edge: it starts, builds its tabs, and every LaTeX string of every algorithm (equations,
    bullets, pseudocode, symbols, the blocks' "on this scene" values) renders without a KaTeX error
"""
import argparse, json, re, subprocess, sys, tempfile, time, urllib.parse, urllib.request, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EDGE = Path(r"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
TOL = 0.006                       # GOSPA [deg]: the bench table rounds to 0.01, the summary to 0.001
RUN_TIMEOUT_S = 600
N_ALGS, N_PILOT = 16, 5             # the registry: 11 deployed (MFOCUSS tuned since 2026-12-22) and 5 pilot designs
EDGE_BUDGET_MS = 60000            # virtual time for the page to load, fetch and render
EDGE_WALL_S = 240                 # wall-clock cap on one headless Edge dump
FAILS = []


def edge_dom(url, budget_ms=EDGE_BUDGET_MS):
    """The page's DOM after budget_ms of virtual time, from headless Edge in a throw-away profile. Edge prints the DOM
    and then stays alive (its sign-in service), so wait for </html> in a file and kill the process tree."""
    tmp = Path(tempfile.mkdtemp(prefix="explorer_edge_"))
    out = tmp / "dom.html"
    with open(out, "w", encoding="utf-8") as f:
        p = subprocess.Popen([str(EDGE), "--headless=new", "--disable-gpu", "--no-first-run",
                              "--no-default-browser-check", f"--user-data-dir={tmp / 'profile'}",
                              f"--virtual-time-budget={budget_ms}", "--dump-dom", url],
                             stdout=f, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        t0 = time.time()
        while time.time() - t0 < EDGE_WALL_S and p.poll() is None and "</html>" not in out.read_text("utf-8", "ignore"):
            time.sleep(0.5)
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    return out.read_text("utf-8", "ignore")


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  -- ' + detail) if detail else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def api(port, name, **q):
    url = f"http://localhost:{port}/api/x/{name}?" + urllib.parse.urlencode(q)
    try:
        with urllib.request.urlopen(url, timeout=RUN_TIMEOUT_S) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:          # the server's {"error": ...} body, so a check FAILs instead of crashing
        return json.load(e)


def wait(port, jid):
    t0 = time.time()
    while time.time() - t0 < RUN_TIMEOUT_S:
        st = api(port, "status", id=jid)
        if st["status"] in ("done", "error", "stopped"):
            return st
        time.sleep(1)
    return {"status": "timeout"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    port = ap.parse_args().port
    reg = api(port, "registry")
    bench = json.loads((ROOT / "data/simulations/results/eval_150.json").read_text(encoding="utf-8"))["cells"]

    # 1
    bad = []
    for k, a in reg["algorithms"].items():
        for p in a["params"] + [q for r in a["refines"] for q in reg["refines"][r]["params"]]:
            f, ln = p["where"].rsplit(":", 1)
            line = (ROOT / f).read_text(encoding="utf-8").splitlines()[int(ln) - 1]
            key = p["name"].upper() if p["apply"] == "arg" and p["name"] in ("w_inc", "w_coh") else p["name"]
            names = {key, p["name"], "use_map" if p["name"] == "readout" else p["name"],
                     {"w_inc": "DU_PRIOR_W_INC", "w_coh": "DU_PRIOR_W_COH", "drop_edge": "REFINE_DROP_EDGE",
                      "interior": "REFINE_INTERIOR", "monotone": "REFINE_MONOTONE", "pair_lambda": "PAIR_LAMBDA",
                      "estimator": "LP_ESTIMATOR"}.get(p["name"], p["name"])}
            if not any(n in line for n in names):
                bad.append(f"{k}.{p['name']} -> {p['where']}: {line.strip()[:60]}")
    n_pil = sum(a["pilot"] for a in reg["algorithms"].values())
    check(f"1 registry: {N_ALGS} algorithms ({N_PILOT} pilot), every parameter's code line names it",
          len(reg["algorithms"]) == N_ALGS and n_pil == N_PILOT and not bad,
          "; ".join(bad[:3]) or f"{len(reg['algorithms'])} algorithms, {n_pil} pilot")

    # 2
    blocks = json.loads((ROOT / "deck/explorer/blocks.json").read_text(encoding="utf-8"))
    h = hashlib.sha1((ROOT / blocks["source"]).read_bytes()).hexdigest()[:12]
    h2 = hashlib.sha1((ROOT / blocks["source2"]).read_bytes()).hexdigest()[:12]
    ok2 = h == blocks["source_hash"] and h2 == blocks["source2_hash"]
    check("2 blocks.json matches deck/build_algo_deck.py and deck/build_swincaps_deck.py", ok2,
          "" if ok2 else "stale: run python deck/explorer/export_blocks.py")

    # 3
    worst = 0.0
    pil = json.loads((ROOT / "data/simulations/results/swincaps_pilot_bench.json").read_text(encoding="utf-8"))["cells"]
    for k, c in reg["candidates"].items():
        row = reg["algorithms"][k]["row"]
        for cell, g in c["cells"].items():
            ref = pil[cell][row] if reg["algorithms"][k]["pilot"] else bench[f"{cell}|{row}"][4]
            worst = max(worst, abs(g - ref))
    check("3 candidates' per-cell GOSPA = the bench table's", worst <= TOL, f"max diff {worst:.4f}")

    # 4
    cells = ["reuse15|Synth\u2192Synth", "single|Sim\u2192Sim"]
    st = api(port, "run", setup=json.dumps({"alg": "lite", "cells": cells, "first": 1, "n": 400}))
    st = wait(port, st["id"]) if st["status"] != "done" else st
    st4 = st["id"]
    res = api(port, "result", id=st["id"])
    d = max(abs(res["cells"][c]["gospa"] - bench[f"{c}|DoAFormer-Lite"][4]) for c in cells)
    stp = api(port, "run", setup=json.dumps({"alg": "swin_c", "cells": cells, "first": 1, "n": 400}))
    stp = wait(port, stp["id"]) if stp["status"] != "done" else stp
    resp = api(port, "result", id=stp["id"])
    pil4 = json.loads((ROOT / "data/simulations/results/swincaps_pilot_bench.json").read_text(encoding="utf-8"))["cells"]
    dp = max(abs(resp["cells"][c]["gospa"] - pil4[c]["DoA-Swin-Tok"]) for c in cells)
    check("4 a preset opens and equals the bench table (a pilot design: the pilot's)", res["preset"] and d <= TOL
          and resp["preset"] and dp <= TOL, f"preset {res['preset']}, max diff {d:.4f}; pilot {resp['preset']}, {dp:.4f}")

    # 5
    setup = {"alg": "music", "params": {"min_dist_doa_cluster_deg": 6.0}, "cells": ["multipath15|Synth\u2192Synth"], "first": 401, "n": 12}
    st = wait(port, api(port, "run", setup=json.dumps(setup))["id"])
    ok5 = st["status"] == "done"
    if ok5:
        res5 = api(port, "result", id=st["id"])
        c = setup["cells"][0]
        g = [r["gospa"] for r in res5["records"][c]]
        rms = (sum(v * v for v in g) / len(g)) ** 0.5
        ok5 = abs(rms - res5["cells"][c]["gospa"]) <= 1e-3 and not res5["deployed"] and len(g) == 12
    check("5 a fresh run with a changed parameter completes; summary = RMS of its records", ok5, st["status"])

    # 6
    if ok5:
        r = res5["records"][c][3]
        it = api(port, "item", id=st["id"], cell=c, i=r["i"])
        check("6 the debug scene = the run's record of it", it["est"] == r["est"] and abs(it["score"]["gospa"] - r["gospa"]) < 1e-9,
              f"item {it['est']} vs record {r['est']}")
    else:
        check("6 the debug scene = the run's record of it", False, "no run")
    # 6b: a network on a server thread (grad mode is per thread), on the preset of check 4
    c4 = cells[0]
    r4 = res["records"][c4][0]
    it = api(port, "item", id=st4, cell=c4, i=r4["i"])
    rp = resp["records"][c4][0]
    itp = api(port, "item", id=stp["id"], cell=c4, i=rp["i"])
    d6 = max(abs(a - b) for a, b in zip(itp.get("est") or [1e9], rp["est"])) if len(itp.get("est") or []) == len(rp["est"]) else 1e9
    check("6b a network's debug scene on a pair cell = its record (Lite; a pilot design within 2e-3 deg: GPU vs the "
          "pilot's CPU)", "error" not in it and it.get("est") == r4["est"] and "error" not in itp and d6 <= 2e-3,
          it.get("error") or itp.get("error") or f"Lite item {it.get('est')} vs {r4['est']}; DoA-Swin-Tok max diff {d6:.2e}")

    # 7
    algs = json.loads((ROOT / "deck/explorer/blocks.json").read_text(encoding="utf-8"))["algorithms"]
    live = total = 0
    bad = []
    for k in algs:                         # also warms the figure cache the page's check 8 reads
        bf = api(port, "blockfigs", alg=k)
        figs = bf.get("figs", {})
        bad += [f"{k}:{bf['error']}"] if "error" in bf else [f"{k}:{n}" for n, f in figs.items() if not (f["present"] or f.get("deck_url"))]
        live += sum(f["present"] for f in figs.values()); total += len(figs)
        if k == "music" and not all(f["present"] for f in figs.values()):
            bad.append("music: not every figure drawn live")
    check("7 every algorithm's block figures are drawn (live, or the deck's own)", not bad and total > 0,
          f"{live}/{total} live" + (f"; missing {bad}" if bad else ""))

    # 8
    out = edge_dom(f"http://localhost:{port}/#tab=flow&selftest=1")
    m = re.search(r"SELFTEST katex_errors=(\d+) strings=(\d+) tabs=(\d+)", out)
    title = re.search(r"<title>(.*?)</title>", out, re.S)
    check("8 the page starts and every LaTeX string renders", bool(m) and m.group(1) == "0" and int(m.group(2)) > 500,
          m.group(0) if m else f"title: {title.group(1) if title else '(no page)'}")
    print("SELFTEST " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)}: {', '.join(FAILS)})"), flush=True)
    return not FAILS


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
