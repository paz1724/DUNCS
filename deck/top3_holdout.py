"""The implementation deck's top 3 on FRESH held-out scenes: DoAFormer-Lite, DoAFormer, DU-MFOCUSS + prior refine.

The bench (eval_150) is not fully clean for DoAFormer-Lite: its readout's form was shaped on bench scenes
(deck/lite_holdout.py). deck/lite_holdout.py re-checks Lite against the networks and ML-2D on fresh seeds; this
adds DU-MFOCUSS + prior refine, run exactly as eval_150.estimate runs it (DU's own output, the count-aware ML
refinement, then du_deploy: since 2026-11-23 its refinement with a prior), on the same held-out scenes
(lite_holdout.scenes: the bench recipe, seeds +900000).

    CUDA_VISIBLE_DEVICES=-1 python deck/top3_holdout.py  -> data/simulations/results/top3_holdout.json
"""
import sys, os, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.argv = [sys.argv[0], "400"]                 # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool

OUT = r"c:/GitHub/DUNCS/data/simulations/results/top3_holdout.json"
TOP = ["DoAFormer-Lite", "DoAFormer", "DU-MFOCUSS"]
PAIRS = [("DoAFormer-Lite", "DoAFormer"), ("DoAFormer-Lite", "DU-MFOCUSS"), ("DoAFormer", "DU-MFOCUSS")]
BOOT, BOOT_SEED, BOOT_CI = 2000, 0, (2.5, 97.5)  # the deck's paired bootstrap (build_deck._BOOT/_BOOT_SEED/_BOOT_CI)
WORKERS = 12
E = H = None


def init():
    global E, H
    import torch
    torch.set_num_threads(1)
    import deck.eval_150 as E_
    import deck.lite_holdout as H_
    E, H = E_, H_


def job(cell):
    """Per-scene GOSPA of the top 3 in one held-out cell."""
    import torch
    from deck.doa_scenes import gospa_sets
    s, c = cell
    dom = next(d for name, d, _ in E.COLUMNS if name == c)
    L = E.LEARNED[dom]
    sc = list(H.scenes(s, c))
    M = len(sc[0][0])
    est = {m: [] for m in TOP}
    with torch.no_grad():
        for gt, x in sc:
            est["DoAFormer-Lite"].append(E.md_(L["lite"], x, M))
            est["DoAFormer"].append(E.md_(L["dfm"], x, M))
            raw = L["du"](x, M)
            est["DU-MFOCUSS"].append(np.atleast_1d(E.du_deploy(x, raw, E.ml_refine_count(x, raw, M, drop_edge=False), M)[0]))
    g = {m: [float(gospa_sets(np.asarray(e)[np.isfinite(e)], gt)) for e, (gt, _) in zip(v, sc)] for m, v in est.items()}
    return f"{s}|{c}", g


def main():
    import deck.eval_150 as E_
    cells = [(s, c) for s in E_.SCEN for c, _, _ in E_.COLUMNS]
    with Pool(WORKERS, initializer=init) as p:
        res = dict(p.map(job, cells))
    rms = lambda v: np.sqrt(np.mean(np.square(v), axis=-1))
    out = {"meta": {"offset": 900000, "n_per_cell": 400, "boot": BOOT, "boot_seed": BOOT_SEED, "boot_ci": BOOT_CI,
                    "methods": TOP}, "cells": {}, "verdicts": {}}
    for k, g in res.items():
        out["cells"][k] = {m: round(float(rms(np.array(v))), 4) for m, v in g.items()}
        n = len(g[TOP[0]])
        idx = np.random.default_rng(BOOT_SEED).integers(0, n, (BOOT, n))
        for a, b in PAIRS:
            lo, hi = np.percentile(rms(np.array(g[a])[idx]) - rms(np.array(g[b])[idx]), BOOT_CI)
            w = "beats" if hi < 0 else "trails" if lo > 0 else "ties"
            out["verdicts"].setdefault(f"{a} vs {b}", {"beats": [], "ties": [], "trails": []})[w].append(k)
        print(k, out["cells"][k], flush=True)
    for pair, d in out["verdicts"].items():
        print(pair, {w: len(v) for w, v in d.items()}, flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("SAVED", OUT, flush=True)


if __name__ == "__main__":
    main()
