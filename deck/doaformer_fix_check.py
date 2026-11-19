"""DoAFormer's single-source fix, step by step, re-measured on DEV scenes (deck slide data).

The bench reports DoAFormer's OWN output (refine_deg=0), but retrain_150 trained it with the class default
refine_deg=12, so validation (eval mode) scored the ML-refined output: on one source that is ML's peak,
whatever the network says, and the checkpoint was chosen blind to its single-source error. Each step's
checkpoint is scored here on dev scenes (the bench recipe, seeds + lite_journey.DEV_OFFSET, never the bench):
  before      the bench's model until 2026-10-29 (data/weights/pre_fullperf)
  raw_5k      validated on its raw output, 5000 training scenes
  single_5k   the same, single-source scenes only (diagnostic: how much the pairs pull it)
  raw_20k     validated on its raw output, 20000 scenes: the bench's model now

    python deck/doaformer_fix_check.py     -> data/simulations/results/doaformer_fix.json
"""
import sys, json, warnings
warnings.filterwarnings("ignore")
sys.argv = [sys.argv[0]]                      # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np, torch
import deck.eval_150 as E
from deck.lite_journey import dev_scenes, DEV_OFFSET, NDEV
from deck.doa_scenes import score_scene, gospa_sets

OUT = r"c:/GitHub/DUNCS/data/simulations/results/doaformer_fix.json"
COL = "Synth\u2192Synth"
STEPS = {"before": "pre_fullperf/doaformer_150MHz_synth.pt",
         "raw_5k": "fullperf_journey/doaformer_synth_rawval_n5000.pt",
         "single_5k": "fullperf_journey/doaformer_synth_rawval_singleonly_n5000.pt",
         "raw_20k": "doaformer_150MHz_synth.pt"}
SINGLE_ONLY = {"single_5k"}         # trained without pairs: scored on one source only
OUTWARD_MIN_DEG = 15.0              # the outward pull is read where the source is off broadside


def run(m, sc, M):
    X = torch.as_tensor(np.stack([x for _, x in sc]), dtype=torch.complex128, device=E.device)   # as the bench feeds it
    with torch.no_grad():
        return np.rad2deg(m(X, M)[0].cpu().numpy())


def score(est, sc):
    miss = ng = 0; e = []; g = []; pull = []
    for d, (gt, _) in zip(est, sc):
        ee, nm, n, _ = score_scene(d, gt)
        miss += nm; ng += n; e += list(np.atleast_1d(ee)); g.append(gospa_sets(d, gt))
        if len(gt) == 1 and abs(gt[0]) > OUTWARD_MIN_DEG:
            pull.append(float((d[0] - gt[0]) * np.sign(gt[0])))
    r = {"md_pct": round(100 * miss / ng, 1), "rms_detected": round(float(np.sqrt(np.mean(np.square(e)))), 2),
         "gospa": round(float(np.sqrt(np.mean(np.square(g)))), 2)}
    if pull:
        r["outward_pull_deg"] = round(float(np.mean(pull)), 2)
    return r


def main():
    models = {k: E.build("DoAFormer", E.DFP, f) for k, f in STEPS.items()}
    refined = E.build("DoAFormer", dict(E.DFP, refine_deg=E.REFINE_DEG), STEPS["before"])   # what validation saw
    out = {"meta": {"dev_offset": DEV_OFFSET, "n_per_cell": NDEV, "column": COL, "steps": list(STEPS),
                    "outward_min_deg": OUTWARD_MIN_DEG}, "cells": {}}
    for scen in E.SCEN:
        sc = list(dev_scenes(scen, COL)); M = len(sc[0][0])
        r = {k: score(run(m, sc, M), sc) for k, m in models.items() if M == 1 or k not in SINGLE_ONLY}
        if M == 1:
            r["before, ML-refined (what validation scored)"] = score(run(refined, sc, M), sc)
            r["ML"] = score([np.atleast_1d(E.HOF["ml"].ml(x, M)) for _, x in sc], sc)
        out["cells"][scen] = r
        print(scen, json.dumps(r), flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()
