"""SubspaceNet's last stage per training domain (2026-12-07, Task 62, after the bench).

The bench (eval_150, 2026-12-07) shows the deployed row "SubspaceNet + ML refine" (eval_150.ssn_refine: the refine from
the net's and from MUSIC's angles, the better fit kept) trailing its own raw output in the three Sim->Sim pair cells,
where the DataSim-trained net reads echo-rich scenes the ML model (M plane waves) does not describe. The bench decides
nothing; this script decides on dev scenes (seeds + 500000) and confirms on held-out ones (+ 900000), with the bench's
cell recipe (net_optimum.scenes) and paired bootstrap (net_optimum._word).

Rule, fixed before the run: a training domain's SubspaceNet reports its raw angles instead of ssn_refine if, over the
dev cells of every column that uses that domain's net, raw trails neither ssn_refine nor MUSIC + ML refine in any cell,
and beats ssn_refine in at least one. Held-out must then show no cell where the adopted readout trails either.

    CUDA_VISIBLE_DEVICES=-1 python -X utf8 deck/ssn_domain_check.py [n_per_cell] [workers]
    -> data/simulations/results/ssn_domain_check.json
"""
import os, sys, json, time
if "SSN_DOM_ARGS" not in os.environ:            # the parent parses; spawned workers inherit it through the environment
    os.environ["SSN_DOM_ARGS"] = f"{sys.argv[1] if len(sys.argv) > 1 else 400} {sys.argv[2] if len(sys.argv) > 2 else 4}"
N_PER_CELL, WORKERS = map(int, os.environ["SSN_DOM_ARGS"].split())
os.environ.setdefault("NET_OPT_ARGS", f"dev {N_PER_CELL} {WORKERS}")   # net_optimum's argv, for its imports
sys.path.insert(0, r"c:/GitHub/DUNCS"); sys.path.insert(0, r"c:/GitHub/DUNCS/deck"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool
import net_optimum as NO

OUT = r"c:/GitHub/DUNCS/data/simulations/results/ssn_domain_check.json"
SETS = {"dev": 500000, "held": 900000}
RAW, TWO, MU = "SubspaceNet raw", "SubspaceNet + ML refine", "MUSIC + ML refine"
PAIRS_CMP = [(RAW, TWO), (RAW, MU), (TWO, MU)]
E = None


def _init():
    global E
    import deck.eval_150 as E_
    E = E_
    NO.E = E_


def _cell(args):
    from deck.doa_scenes import gospa_sets
    set_, scen, col, part, nparts = args
    NO.OFFSET, NO.NPC = SETS[set_], N_PER_CELL
    dom = next(c for c in E.COLUMNS if c[0] == col)[1]
    net = E.LEARNED[dom]["mus"]                     # the deployed checkpoint (music_150MHz_{dom}.pt)
    out = []
    for i, (gt, x, snr) in enumerate(NO.scenes(scen, col)):
        if i % nparts != part:
            continue
        M = len(gt)
        mu = E.classic_music(x, M)
        raw = E.md_(net, x, M)
        two = E.two_start(x, raw, mu, M)                # ssn_refine's stage itself, whatever SSN_REFINE_DOMS says
        est = {RAW: raw, TWO: E.drop_cone_edge(two, M) if E.REFINE_DROP_EDGE else two, MU: E.ml_refine_count(x, mu, M)}
        out.append((i, {k: float(gospa_sets(np.atleast_1d(v), gt)) for k, v in est.items()}))
    return set_, scen, col, out


def main():
    t0 = time.time()
    _init()
    jobs = [(st, s, c[0], k, WORKERS) for st in SETS for s in E.SCEN for c in E.COLUMNS for k in range(WORKERS)]
    with Pool(WORKERS, initializer=_init) as pool:
        res = pool.map(_cell, jobs, chunksize=1)
    per = {}
    for st, s, c, rows in res:
        per.setdefault((st, s, c), []).extend(rows)
    cells, words = {}, {}
    for (st, s, c), rows in per.items():
        rows.sort()
        g = {k: np.array([r[1][k] for r in rows]) for k in (RAW, TWO, MU)}
        key = f"{st}|{s}|{c}"
        cells[key] = {k: float(np.sqrt(np.mean(v ** 2))) for k, v in g.items()}
        words[key] = {f"{a} | {b}": NO._word(g[a], g[b]) for a, b in PAIRS_CMP}
    dom_cols = {d: [c[0] for c in E.COLUMNS if c[1] == d] for d in {c[1] for c in E.COLUMNS}}
    verdict = {}
    for d, cols in dom_cols.items():
        dev = [words[f"dev|{s}|{c}"] for s in E.SCEN for c in cols]
        held = [words[f"held|{s}|{c}"] for s in E.SCEN for c in cols]
        cnt = lambda ws, k, w: sum(x[k] == w for x in ws)
        adopt = (cnt(dev, f"{RAW} | {TWO}", "trails") == 0 and cnt(dev, f"{RAW} | {MU}", "trails") == 0
                 and cnt(dev, f"{RAW} | {TWO}", "beats") > 0)
        tally = lambda ws, k: {w: cnt(ws, k, w) for w in ("beats", "ties", "trails")}
        verdict[d] = {"columns": cols, "adopt_raw": adopt,
                      "dev": {f"{a} | {b}": tally(dev, f"{a} | {b}") for a, b in PAIRS_CMP},
                      "held": {f"{a} | {b}": tally(held, f"{a} | {b}") for a, b in PAIRS_CMP}}
        if adopt:
            verdict[d]["held_confirms"] = (cnt(held, f"{RAW} | {TWO}", "trails") == 0
                                           and cnt(held, f"{RAW} | {MU}", "trails") == 0)
    res = {"meta": {"n_per_cell": N_PER_CELL, "sets": SETS, "rule": __doc__.split("Rule, fixed before the run: ")[1]
                    .split("\n\n")[0].replace("\n", " "), "seconds": round(time.time() - t0)},
           "cells": cells, "words": words, "verdict": verdict}
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(verdict, indent=1, ensure_ascii=False))
    print("wrote", OUT, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
