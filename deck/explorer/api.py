"""HTTP routes of the DoA Explorer, served by deck/gui/seed_server.py (Task 63, 2026-12-09).

    /                      the explorer page (deck/explorer/index.html)
    /x/<file>              its static files (app.js, style.css, blocks.json, vendor/...)
    /x/fig/<key>/<n>.png   block figures drawn on a chosen scene (debug.block_figs)
    /x/deckfig/<n>.png     the algorithm deck's own figures (its example scenes)
    /api/x/registry        algorithms, parameters (from the code), scenarios, candidates
    /api/x/run?setup=JSON  start a run (or open it from the cache / the stored bench)
    /api/x/status?id=      progress
    /api/x/result?id=      per-scene records and per-cell summaries
    /api/x/stop?id=        stop a run
    /api/x/runs            every run on disk or in memory, with its summaries
    /api/x/compare?a=&b=   run a vs run b on the same scenes: paired bootstrap per cell
    /api/x/item?id=&cell=&i=   one scene, step by step (debug.item)
    /api/x/blockfigs?alg=[&id=&cell=&i=]   the deck's block figures on that scene (debug.block_figs)
"""
import json
from pathlib import Path

import torch

import deck.explorer.engine as X
import deck.explorer.debug as DBG

HERE = Path(__file__).resolve().parent
DECK_FIGS = X.ROOT / "data/simulations/Plots/algo"
CTYPE = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css",
         ".json": "application/json", ".png": "image/png", ".woff2": "font/woff2", ".woff": "font/woff",
         ".ttf": "font/ttf", ".svg": "image/svg+xml"}


def _file(base, rel):
    """A file under `base` only (no '..' escapes), with its content type."""
    p = (base / rel).resolve()
    if base.resolve() not in p.parents or not p.is_file() or p.suffix not in CTYPE:
        return 404, json.dumps({"error": f"not found: {rel}"}), "application/json"
    return 200, p.read_bytes(), CTYPE[p.suffix]


def _ok(obj):
    return 200, json.dumps(X.clean(obj), ensure_ascii=False), "application/json"


def runs():
    """Every run known (disk and memory): setup, state and per-cell summaries."""
    ids = {f.stem for f in X.RUNS.glob("*.json")} | set(X.JOBS)
    out = []
    for jid in sorted(ids):
        j = X.load(jid)
        st = j.state()
        cells = {c: X.cell_summary(r, X.E.SCEN[c.split("|")[0]][0]) for c, r in j.records.items() if r} \
            if st["status"] == "done" else {}
        out.append(dict(id=jid, setup=j.setup, state=st, deployed=X.is_deployed(j.setup), preset=X.is_preset(j.setup),
                        cells=cells))
    return out


@torch.no_grad()            # each request runs on its own server thread, where grad mode is on by default
def get(path, q):
    """(code, body, content type) for a GET under the explorer's routes."""
    if path in ("/", "/index.html"):
        return _file(HERE, "index.html")
    if path.startswith("/x/fig/"):
        return _file(DBG.FIGS, path[len("/x/fig/"):])
    if path.startswith("/x/deckfig/"):
        return _file(DECK_FIGS, path[len("/x/deckfig/"):])
    if path.startswith("/x/"):
        return _file(HERE, path[len("/x/"):])
    name = path[len("/api/x/"):]
    if name == "registry":
        return _ok(X.registry())
    if name == "run":                           # with the runner's full setup: the page labels a run before it ends
        st = X.start(json.loads(q["setup"]))
        return _ok(dict(st, setup=X.load(st["id"]).setup))
    if name == "status":
        return _ok(X.load(q["id"]).state())
    if name == "result":
        return _ok(X.result(q["id"]))
    if name == "stop":
        j = X.load(q["id"])
        j.stop = True
        return _ok(j.state())
    if name == "runs":
        return _ok(runs())
    if name == "compare":
        return _ok(X.compare(q["a"], q["b"]))
    if name == "item":
        return _ok(DBG.item(q["id"], q["cell"], int(q["i"])))
    if name == "blockfigs":
        return _ok(DBG.block_figs(q["alg"], q.get("cell"), int(q["i"]) if q.get("i") else None, q.get("id")))
    return 404, json.dumps({"error": f"no route {path}"}), "application/json"


def handles(path):
    return path in ("/", "/index.html") or path.startswith(("/x/", "/api/x/"))
