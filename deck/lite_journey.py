"""DoAFormer-Lite's readout, built step by step, re-measured on a DEV set from the final checkpoints.

    python deck/lite_journey.py      -> data/simulations/results/lite_journey.json (read by build_deck.py)

Every step is the SAME trained network with a different readout, so the journey is reproducible
from the checkpoints and their tuning logs (data/weights/doaformerlite_150MHz_<dom>_tune.json):
  mu      the network's own estimates
  map_v1  the first MAP readout: +/-V1_WIN_DEG around each estimate, likelihood weight V1_BETA
  map_v2  one source searched over the whole cone at the tuned beta_single; each pair source kept
          inside kappa*sigma, at the single pair weight validation chose first
  final   the pair weight slid by the pair's estimated coherence (validation's second stage)
SubspaceNet-MUSIC and DoAFormer run on the same scenes, for reference. The dev set is the bench's
scene recipe with its seeds offset by DEV_OFFSET. The readout's form was first probed on bench scenes,
so the bench is not clean for Lite; deck/lite_holdout.py re-checks it on fresh held-out seeds.
"""
import sys, os, json
sys.argv = [sys.argv[0], "400"]                 # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np, torch
import deck.eval_150 as E
from deck.doa_scenes import gospa_sets, draw_angles, make_scene, POWER_IMBALANCE

OUT = r"c:/GitHub/DUNCS/data/simulations/results/lite_journey.json"
DEV_OFFSET = 500000             # added to the bench's per-scenario seed
NDEV = 200                      # scenes per cell
FAIL_DEG = 10.0                 # a scene with GOSPA at or above this is a gross failure
V1_WIN_DEG, V1_BETA = 6.0, 1.0  # the first readout: one window for every source, one weight
STEPS = ["mu", "map_v1", "map_v2", "final"]
BASELINES = {"SubspaceNet-MUSIC": "mus", "DoAFormer": "dfm"}


def dev_scenes(scen, col):
    M, gap, rho, imb = E.SCEN[scen]
    _, dom, datasim = next(c for c in E.COLUMNS if c[0] == col)
    rng = np.random.default_rng(E.SEEDS[scen] + DEV_OFFSET + (7919 if datasim else 0) + (104729 if dom == "datasim" else 0))
    for _ in range(NDEV):
        gt = draw_angles(rng, M, gap_deg=gap)
        pw = [float(rng.uniform(*POWER_IMBALANCE)), 1.0] if imb else None
        yield gt, make_scene(E.steer, gt, rng, T=E.T, rho=rho, powers=pw, datasim=datasim)[0]


def set_readout(m, step, final, tune):
    """Puts the model's readout into one journey step; `final` holds the checkpoint's own values."""
    m.use_map = step != "mu"
    if step == "map_v1":
        m.map_win_single = float(np.deg2rad(V1_WIN_DEG))
        vals = dict(map_beta_single=V1_BETA, map_beta_pair_inc=V1_BETA, map_beta_pair_coh=V1_BETA, map_kappa=float("inf"))
    elif step == "map_v2":
        m.map_win_single = final["win_single"]
        sh = tune["pair_shared"]["chosen"]
        vals = dict(map_beta_single=final["map_beta_single"], map_beta_pair_inc=sh["beta"],
                    map_beta_pair_coh=sh["beta"], map_kappa=sh["kappa"])
    else:
        m.map_win_single = final["win_single"]
        vals = {k: final[k] for k in ("map_beta_single", "map_beta_pair_inc", "map_beta_pair_coh", "map_kappa")}
    for k, v in vals.items():
        getattr(m, k).fill_(float(v))


def score(est, sc):
    g = np.array([gospa_sets(np.atleast_1d(e)[np.isfinite(np.atleast_1d(e))], gt) for e, (gt, _) in zip(est, sc)])
    return {"rms": round(float(np.sqrt(np.mean(g ** 2))), 3), "median": round(float(np.median(g)), 3),
            "fails": int((g >= FAIL_DEG).sum())}


def main():
    out = {"meta": {"dev_offset": DEV_OFFSET, "n_per_cell": NDEV, "fail_deg": FAIL_DEG, "steps": STEPS,
                    "v1": {"win_deg": V1_WIN_DEG, "beta": V1_BETA}, "tune": {}, "params": {}},
           "cells": {}}
    for dom in ("synth", "datasim"):
        m, L = E.LEARNED[dom]["lite"], E.LEARNED[dom]
        tune = json.load(open(f"c:/GitHub/DUNCS/data/weights/doaformerlite_150MHz_{dom}_tune.json", encoding="utf-8"))
        final = {k: float(getattr(m, k)) for k in ("map_beta_single", "map_beta_pair_inc", "map_beta_pair_coh", "map_kappa")}
        final["win_single"] = m.map_win_single
        out["meta"]["tune"][dom] = {"final": {k: v for k, v in final.items() if k != "win_single"},
                                    "pair_shared": tune["pair_shared"]["chosen"]}
        out["meta"]["params"] = {"DoAFormer-Lite": sum(p.numel() for p in m.parameters()),
                                 **{b: sum(p.numel() for p in L[k].parameters()) for b, k in BASELINES.items()}}
        for scen in E.SCEN:
            for col in [c[0] for c in E.COLUMNS if c[1] == dom]:
                sc = list(dev_scenes(scen, col)); M = len(sc[0][0])
                xb = torch.tensor(np.stack([x for _, x in sc]), dtype=torch.complex128, device=E.device)
                cell = {b: score([E.md_(L[k], x, M) for _, x in sc], sc) for b, k in BASELINES.items()}
                with torch.no_grad():
                    for step in STEPS:
                        set_readout(m, step, final, tune)
                        cell[step] = score(list(np.rad2deg(m(xb, M)[0].cpu().numpy())), sc)
                set_readout(m, "final", final, tune)
                out["cells"][f"{scen}|{col}"] = cell
                print(f"{scen:12s} {col:12s} " + "  ".join(f"{k}={v['rms']:.2f}" for k, v in cell.items()), flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"SAVED {OUT}", flush=True)


if __name__ == "__main__":
    main()
