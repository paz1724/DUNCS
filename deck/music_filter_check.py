"""How many of Hof MUSIC's and ML's pair misses come from cArray's weak-peak filters (deck slide data).

Calc_DOA_MUSIC ends, like every cArray readout, in a filter that drops a peak below
min + powerRatioMinMaxTh * (max - min) of the LINEAR spectrum. On a MUSIC pseudo-spectrum the
minimum is ~0, so any peak more than 10*log10(powerRatioMinMaxTh) dB below the highest is dropped,
although a pseudo-spectrum peak's height is not a source power. This scores Hof MUSIC as the bench
runs it and with the filter off (powerRatioMinMaxTh = 0), on the same evaluation scenes.
Calc_DOA_ML compares its linear peaks with that threshold in dB, so its filter depends on the input's
absolute scale; ML is scored as the bench runs it, with the threshold in linear power (as its peaks),
and with the filter off.

    python deck/music_filter_check.py     -> data/simulations/results/music_filter.json
"""
import sys, json, copy, warnings
warnings.filterwarnings("ignore")
sys.argv = [sys.argv[0]]                      # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
import deck.eval_150 as E

OUT = r"c:/GitHub/DUNCS/data/simulations/results/music_filter.json"
PAIRS = ("reuse15", "reuse25", "multipath15", "multipath25")


def main():
    hof = E.HOF["music"]
    off = copy.copy(hof)
    off.power_ratio_min_max_th = 0.0
    ml_hof = E.HOF["ml"]
    ml_lin = copy.copy(ml_hof)
    ml_lin.ml_filter_as_hof = False
    ml_off = copy.copy(ml_lin)
    ml_off.power_ratio_min_max_th = 0.0
    out = {"threshold_db": round(10 * np.log10(hof.power_ratio_min_max_th), 2), "cells": {}, "ml_cells": {}}
    for scen in PAIRS:
        M = E.SCEN[scen][0]
        for cname, _, _ in E.COLUMNS:
            sc = [x for _, x, _ in E.cell_scenes(scen, cname)]
            short = lambda f: round(100 * float(np.mean([len(f(x, M)) < M for x in sc])), 1)
            out["cells"][f"{scen}|{cname}"] = {"short_hof": short(hof.music), "short_no_filter": short(off.music)}
            out["ml_cells"][f"{scen}|{cname}"] = {"short_hof": short(ml_hof.ml), "short_linear": short(ml_lin.ml),
                                                "short_no_filter": short(ml_off.ml)}
            print(f"{scen:12s} {cname:14s} MUSIC {out['cells'][f'{scen}|{cname}']}  ML {out['ml_cells'][f'{scen}|{cname}']}",
                  flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()
