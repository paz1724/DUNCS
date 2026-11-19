"""Hof MFOCUSS's lambda on two-source scenes: the deployed Lambda stage vs a fixed bucket (deck slide data).

Calc_DOA_Core's Lambda stage picks MFOCUSS's lambda per scene from eigEntropy alone (hof_doa.LAMBDA_BUCKETS,
LAMBDA_BUCKET_MEDIANS). On pairs it lands in the 0.2-0.99 buckets on most scenes, where MFOCUSS prunes to
one atom. This scores MFOCUSS on DEV scenes (the bench recipe, seeds + lite_journey.DEV_OFFSET, never the
bench) with the stage's pick and with fixed buckets. The bench's MFOCUSS row is the stage on one source and
eval_150.PAIR_LAMBDA on pairs, so its dev score is read off the first two. This is the 2026-10-29 record, which
chose Hof's smallest bucket for pairs; its candidates are pinned (CHOSEN_2026_10_29). The finer scan that moved
the pair lambda below the buckets on 2026-11-19 is deck/mf_pair_lambda_scan.py.

    python deck/mf_lambda_check.py     -> data/simulations/results/mf_lambda_check.json
"""
import sys, json, copy, warnings
warnings.filterwarnings("ignore")
sys.argv = [sys.argv[0]]                      # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
import deck.eval_150 as E
from src.methods_pack.hof_doa import LAMBDA_BUCKETS
from deck.lite_journey import dev_scenes, DEV_OFFSET, NDEV
from deck.doa_scenes import score_scene, gospa_sets

OUT = r"c:/GitHub/DUNCS/data/simulations/results/mf_lambda_check.json"
COLS = ("Synth\u2192Synth", "Sim\u2192Sim")       # the two scene generators (Synth->Sim reuses Sim's scenes)
CHOSEN_2026_10_29 = LAMBDA_BUCKETS[0]            # the pair lambda this check chose (eval_150.PAIR_LAMBDA until 2026-11-19)
FIXED = (CHOSEN_2026_10_29, 0.1)                 # fixed buckets scored besides the stage's pick


def score(f, sc):
    miss = ng = 0; e = []; g = []
    for gt, x in sc:
        d = f(x, len(gt))
        ee, nm, n, _ = score_scene(d, gt)
        miss += nm; ng += n; e += list(np.atleast_1d(ee)); g.append(gospa_sets(d, gt))
    return {"md_pct": round(100 * miss / ng, 1),
            "rms_detected": round(float(np.sqrt(np.mean(np.square(e)))), 2) if e else None,
            "gospa": round(float(np.sqrt(np.mean(np.square(g)))), 2)}


def main():
    stage = copy.copy(E.HOF["mfocuss"]); stage.pair_lambda = None       # Hof production: the stage for every count
    out = {"meta": {"dev_offset": DEV_OFFSET, "n_per_cell": NDEV, "pair_lambda": CHOSEN_2026_10_29,
                    "fixed": list(FIXED), "variants": ["stage"] + [f"fixed {l:g}" for l in FIXED] + ["bench"]},
           "cells": {}, "stage_lambda_hist": {}}
    for col in COLS:
        for scen in E.SCEN:
            sc = list(dev_scenes(scen, col)); M = len(sc[0][0])
            hist = {}

            def staged(x, M_):
                d = stage.mfocuss(x, M_)
                hist[stage.last_lambda] = hist.get(stage.last_lambda, 0) + 1
                return d
            r = {"stage": score(staged, sc)}
            for lam in FIXED:
                sch = stage.schedules(lam)
                r[f"fixed {lam:g}"] = score(lambda x, M_: stage.mfocuss(x, M_, *sch), sc)
            r["bench"] = r["stage"] if M == 1 else r[f"fixed {CHOSEN_2026_10_29:g}"]
            out["cells"][f"{scen}|{col}"] = r
            out["stage_lambda_hist"][f"{scen}|{col}"] = {f"{k:g}": v for k, v in sorted(hist.items())}
            print(f"{scen:12s} {col:14s} " + "  ".join(f"{k}: MD {v['md_pct']:5.1f} G {v['gospa']:5.2f}" for k, v in r.items()),
                  flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()
