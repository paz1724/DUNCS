"""DoAFormer-Lite on FRESH held-out scenes that no design, tuning or checkpoint choice ever saw.

    python deck/lite_holdout.py      -> data/simulations/results/lite_holdout.json (read by build_deck.py)

Why: the readout's FORM (a local joint-ML search, its +/-6 deg window, and the reasons for the sigma
prior and the coherence-aware weight) came from a probe on 200 bench scenes per cell. Only its four
tuned values came from validation. The bench (eval_150) is therefore not fully clean for Lite. These
scenes use the bench's recipe with seeds offset by HOLDOUT_OFFSET, which nothing else uses.

Also scores the control the bench lacks: DoAFormer + the same local joint-ML pair search Lite reads
out with, but no prior (+/-CONTROL_WIN_DEG, likelihood weight 1). It splits Lite's pair gain into the
readout's share and the network's share. "DoAFormer + ML refine" never moves a pair (its 60-deg guard).
"""
import sys, json
sys.argv = [sys.argv[0], "400"]                 # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np, torch
import deck.eval_150 as E
from deck.doa_scenes import gospa_sets, draw_angles, make_scene, POWER_IMBALANCE
from src.models_pack.doa_former_lite import map_joint_refine

OUT = r"c:/GitHub/DUNCS/data/simulations/results/lite_holdout.json"
HOLDOUT_OFFSET = 900000          # added to the bench's per-scenario seed (dev uses 500000)
N_SCENES = 400                   # per cell, as the bench
# The deck's own paired bootstrap (build_deck._BOOT/_BOOT_SEED/_BOOT_CI), so both tables on the slide follow
# one rule; each verdict is also re-drawn with STABILITY_SEEDS other seeds, and a cell whose verdict
# changes with the seed is marked unstable (its interval touches zero).
BOOT, BOOT_SEED, BOOT_CI = 2000, 0, (2.5, 97.5)
STABILITY_SEEDS = 20
CONTROL_WIN_DEG, CONTROL_BETA, CONTROL_SIGMA_RAD = 6.0, 1.0, 1e3   # no prior: sigma far wider than the window
LITE = "DoAFormer-Lite"
CONTROL = "DoAFormer + joint-ML pair search"
REFS = ["SubspaceNet-MUSIC", "DoAFormer", "DoAFormer + ML refine", "ML-2D (joint)", CONTROL]


def scenes(scen, col):
    M, gap, rho, imb = E.SCEN[scen]
    _, dom, datasim = next(c for c in E.COLUMNS if c[0] == col)
    rng = np.random.default_rng(E.SEEDS[scen] + HOLDOUT_OFFSET + (7919 if datasim else 0) + (104729 if dom == "datasim" else 0))
    for _ in range(N_SCENES):
        gt = draw_angles(rng, M, gap_deg=gap)
        pw = [float(rng.uniform(*POWER_IMBALANCE)), 1.0] if imb else None
        yield gt, make_scene(E.steer, gt, rng, T=E.T, rho=rho, powers=pw, datasim=datasim)[0]


def main():
    deg = lambda t: list(np.rad2deg(t.cpu().numpy()))
    out = {"meta": {"offset": HOLDOUT_OFFSET, "n_per_cell": N_SCENES, "boot": BOOT, "boot_seed": BOOT_SEED,
                    "boot_ci": BOOT_CI, "stability_seeds": STABILITY_SEEDS,
                    "control": {"win_deg": CONTROL_WIN_DEG, "beta": CONTROL_BETA}}, "cells": {}, "verdicts": {},
           "ci": {}, "unstable": {}}
    for scen in E.SCEN:
        for col, dom, _ in E.COLUMNS:
            L = E.LEARNED[dom]
            sc = list(scenes(scen, col)); M = len(sc[0][0])
            xs = [x for _, x in sc]
            xb = torch.tensor(np.stack(xs), dtype=torch.complex128, device=E.device)
            with torch.no_grad():
                est = {"SubspaceNet-MUSIC": deg(L["mus"](xb, M)[0]), "DoAFormer": deg(L["dfm"](xb, M)[0]),
                       LITE: deg(L["lite"](xb, M)[0])}
                est["DoAFormer + ML refine"] = E.ml_refine_many(xs, est["DoAFormer"])
                est["ML-2D (joint)"] = [E.ml2d_doa(x, M) for x in xs]
                lite = L["lite"]
                if M == 2:
                    mu = torch.tensor(np.deg2rad(np.stack(est["DoAFormer"])), dtype=torch.float64, device=E.device)
                    est[CONTROL] = deg(map_joint_refine(xb, mu, torch.full_like(mu, CONTROL_SIGMA_RAD), lite.map_A, lite.map_grid,
                                                        CONTROL_BETA, float(np.deg2rad(CONTROL_WIN_DEG)), lite.map_min_gap))
            g = {m: np.array([gospa_sets(np.atleast_1d(e)[np.isfinite(np.atleast_1d(e))], gt) for e, (gt, _) in zip(v, sc)])
                 for m, v in est.items()}
            rms = lambda v: np.sqrt(np.mean(v ** 2, axis=-1))
            idxs = [np.random.default_rng(BOOT_SEED + k).integers(0, N_SCENES, (BOOT, N_SCENES))
                    for k in range(STABILITY_SEEDS + 1)]
            cell = {m: round(float(rms(v)), 3) for m, v in g.items()}
            out["cells"][f"{scen}|{col}"] = cell
            for r in REFS:
                if r not in g:
                    continue
                cis = [np.percentile(rms(g[LITE][ix]) - rms(g[r][ix]), BOOT_CI) for ix in idxs]
                ws = ["better" if hi < 0 else "worse" if lo > 0 else "tie" for lo, hi in cis]
                out["verdicts"].setdefault(r, {"better": [], "tie": [], "worse": []})[ws[0]].append(f"{scen}|{col}")
                out.setdefault("ci", {}).setdefault(r, {})[f"{scen}|{col}"] = [round(float(v), 4) for v in cis[0]]
                if len(set(ws)) > 1:
                    out.setdefault("unstable", {}).setdefault(r, []).append(f"{scen}|{col}")
            print(f"{scen:12s} {col:12s} " + "  ".join(f"{m[:14]}={v:.2f}" for m, v in cell.items()), flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print({r: {k: len(v) for k, v in d.items()} for r, d in out["verdicts"].items()}, "unstable:", out["unstable"])
    print(f"SAVED {OUT}", flush=True)


if __name__ == "__main__":
    main()
