"""MFOCUSS's lambda on two-source scenes, scanned below Hof's buckets (deck slide data, 2026-11-19).

Until 2026-11-19 the bench gave MFOCUSS on a pair Hof's smallest Lambda-stage bucket, 0.01 (deck/mf_lambda_check.py).
There MFOCUSS's own output still missed 38-44 % of multipath sources (MUSIC: 29-37 %): a partially coherent
pair's weaker eigen-direction is regularized away and one atom is kept. This scans lambda below the buckets,
with Hof's p, on DEV scenes (the bench recipe, seeds + lite_journey.DEV_OFFSET, never the bench), and scores
MFOCUSS's own output ("raw") and the bench's count-aware ML refinement of it ("refined"), beside MUSIC's.

The bench's pair lambda is the scanned value with the lowest mean raw RMS GOSPA over the dev pair cells. The raw
output is the one that tells lambdas apart: the refinement takes every seed to the same ML optimum.

    python deck/mf_pair_lambda_scan.py [workers]     -> data/simulations/results/mf_pair_lambda_scan.json
"""
import sys, os, json, time, warnings
warnings.filterwarnings("ignore")
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
sys.argv = [sys.argv[0]]                       # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool

OUT = r"c:/GitHub/DUNCS/data/simulations/results/mf_pair_lambda_scan.json"
COLS = ("Synth\u2192Synth", "Sim\u2192Sim")       # the two scene generators (Synth->Sim reuses Sim's scenes)
PAIRS = ("reuse15", "reuse25", "multipath15", "multipath25")
LAMBDAS = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4)        # 1e-2 = Hof's smallest bucket (the bench until 2026-11-19)
ROWS = ("raw", "refined")
E = None


def _init():
    global E
    import deck.eval_150 as E_
    E = E_


def _cell(args):
    """Per-scene (GOSPA, missed, sources) of every variant on one dev cell's share of scenes."""
    from deck.lite_journey import dev_scenes
    from deck.doa_scenes import gospa_sets, score_scene
    scen, col, part, nparts = args
    mf = E.HOF["mfocuss"]
    out = []
    for i, (gt, x) in enumerate(dev_scenes(scen, col)):
        if i % nparts != part:
            continue
        M = len(gt)
        est = {}
        d = E.classic_music(x, M)
        # the refinement as scanned (2026-11-19, before the bench dropped pair angles on the cone edge)
        est["MUSIC|raw"], est["MUSIC|refined"] = d, E.ml_refine_count(x, d, M, drop_edge=False)
        for lam in LAMBDAS:
            d = mf.mfocuss(x, M, *mf.schedules(lam))
            est[f"{lam:g}|raw"], est[f"{lam:g}|refined"] = d, E.ml_refine_count(x, d, M, drop_edge=False)
        out.append({k: (gospa_sets(v, gt), score_scene(v, gt)[1], len(gt)) for k, v in est.items()})
    return scen, col, out


def main():
    t0 = time.time()
    jobs = [(s, c, k, WORKERS) for s in PAIRS for c in COLS for k in range(WORKERS)]
    with Pool(WORKERS, initializer=_init) as pool:
        res = pool.map(_cell, jobs, chunksize=1)
    acc = {}
    for s, c, rows in res:
        for r in rows:
            for k, (g, nm, n) in r.items():
                a = acc.setdefault(f"{s}|{c}", {}).setdefault(k, [[], 0, 0])
                a[0].append(g); a[1] += nm; a[2] += n
    cells = {cell: {k: {"gospa": round(float(np.sqrt(np.mean(np.square(v[0])))), 3),
                        "md_pct": round(100 * v[1] / v[2], 1)} for k, v in d.items()} for cell, d in acc.items()}
    mean = {k: {row: round(float(np.mean([cells[c][f"{k}|{row}"]["gospa"] for c in cells])), 3) for row in ROWS}
            for k in ["MUSIC", *[f"{l:g}" for l in LAMBDAS]]}
    chosen = min(LAMBDAS, key=lambda l: mean[f"{l:g}"]["raw"])
    out = {"meta": {"n_per_cell": len(acc[next(iter(acc))]["MUSIC|raw"][0]), "lambdas": list(LAMBDAS), "p": "Hof's (0.01)",
                    "rule": "lowest mean raw RMS GOSPA over the dev pair cells", "chosen": chosen,
                    "previous": LAMBDAS[0], "cols": list(COLS), "pairs": list(PAIRS)},
           "mean": mean, "cells": cells}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for k, v in mean.items():
        print(f"{k:>7s}: mean raw {v['raw']:.3f}  refined {v['refined']:.3f}")
    _init()
    print(f"chosen lambda {chosen:g} | bench eval_150.PAIR_LAMBDA {E.PAIR_LAMBDA:g}"
          + ("" if chosen == E.PAIR_LAMBDA else "  <-- MISMATCH: update eval_150.PAIR_LAMBDA")
          + f" | SAVED {OUT} | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
