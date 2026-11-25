"""Figures and checks for the implementation deck (deck/build_impl_deck.py): the chosen algorithm, DoAFormer-Lite.

1. lite_scene.png / .json: what the chain does on two bench scenes of the Sim->Sim column (DataSim weights), one
   independent pair (reuse >= 15) and one coherent pair (multipath >= 15). Each is the first bench seed of its cell
   where Hof's ML (beamscan) does not separate the pair (fewer than 2 sources within HIT_DEG) and the readout ends
   closer to the truth than the network's own angles (summed absolute error): the figure explains the mechanism;
   accuracy claims come from the bench, not from it. It shows the beamscan's single lobe, the network's angle
   mu +/- sigma per source, the coherence rho and likelihood weight beta, and the readout's final angles.
2. data/simulations/results/impl_lite_repro.json: DoAFormer-Lite re-run on this machine's CPU over every bench scene,
   against the bench's stored angles (eval_150_traces.npz): the tolerance an implementation can be held to.

    CUDA_VISIBLE_DEVICES=-1 python deck/impl_figures.py
"""
import sys, os, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.argv = [sys.argv[0], "400"]                       # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import deck.eval_150 as E
from deck.doa_scenes import gospa_sets

OUT = r"c:/GitHub/DUNCS/data/simulations/Plots/impl"
REPRO = r"c:/GitHub/DUNCS/data/simulations/results/impl_lite_repro.json"
TRACES = r"c:/GitHub/DUNCS/data/simulations/results/eval_150_traces.npz"
LITE = "DoAFormer-Lite"
COL = "Sim→Sim"
PANELS = [("reuse15", "independent pair (reuse ≥ 15°)"), ("multipath15", "coherent pair (multipath ≥ 15°)")]
HIT_DEG = 5.0                    # a source counts as found within this distance
ZOOM_DEG = 22.0                  # plotted half-span around the pair's centre
LEVEL_FINAL, LEVEL_MU, Y_PAD = 0.7, 1.5, 2.2   # dB below the lowest plotted beamscan value: final angles, mu +/- sigma,
                                               # and the axis floor (the markers sit under the lobe, clear of it)
STYLE = dict(beam=("#0F6E5C", "o"), lite=("#643E0F", "p"), gt="#2D8A4E")   # the GUI's ML and Lite colours/markers
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(1)


def found(est, gt):
    return sum(np.min(np.abs(np.asarray(est) - g)) <= HIT_DEG for g in gt) if len(est) else 0


def err(est, gt):
    return float(np.sum(np.abs(np.sort(est) - np.sort(gt))))


def lite_parts(lite, x, M):
    """mu, sigma [deg], rho, beta and the final angles [deg] of one scene, by the model's own code."""
    xt = torch.tensor(x, dtype=torch.complex128)[None]
    with torch.no_grad():
        lite.use_map = False
        try:
            mu = lite(xt, M)[0]
        finally:
            lite.use_map = True
        sig = lite.last_sigma.clone()
        rho = lite.pair_coherence(xt, mu) if M == 2 else torch.zeros(1, dtype=torch.float64)
        lo, hi = (torch.log(b.clamp_min(lite.map_beta_floor)) for b in (lite.map_beta_pair_inc, lite.map_beta_pair_coh))
        beta = torch.exp(lo + (hi - lo) * rho)
    return (np.rad2deg(mu[0].numpy()), np.rad2deg(sig[0].numpy()), float(rho[0]), float(beta[0]),
            E.md_(lite, x, M))


def scene_figure():
    dom = next(d for name, d, _ in E.COLUMNS if name == COL)
    lite = E.LEARNED[dom]["lite"]
    grid = np.rad2deg(lite.map_grid.numpy())
    A = lite.map_A.numpy()
    fig, axes = plt.subplots(1, len(PANELS), figsize=(9.6, 3.5))
    info = {"column": COL, "weights": dom, "hit_deg": HIT_DEG, "panels": []}
    for ax, (scen, title) in zip(axes, PANELS):
        for i, (gt, x, snr) in enumerate(E.cell_scenes(scen, COL), 1):
            ml = E.ml_doa(x, 2)
            if found(ml, gt) < 2:
                mu, sig, rho, beta, fin = lite_parts(lite, x, 2)
                if found(fin, gt) == 2 and err(fin, gt) < err(mu, gt):
                    break
        R = x @ x.conj().T / x.shape[1]
        p = np.real(np.einsum("ng,nm,mg->g", A.conj(), R, A)) / np.sum(np.abs(A) ** 2, axis=0)
        db = 10 * np.log10(p / p.max())
        c0 = float(np.mean(gt))
        view = (grid >= c0 - ZOOM_DEG) & (grid <= c0 + ZOOM_DEG)
        col, mk = STYLE["beam"]
        lo = float(db[view].min())
        ax.plot(grid[view], db[view], color=col, lw=1.8, marker=mk, markevery=40, ms=5,
                label="beamscan (normalized), dB")
        for k, g in enumerate(gt):
            ax.axvline(g, color=STYLE["gt"], ls="--", lw=1.4, label="true angles" if k == 0 else None)
        col, mk = STYLE["lite"]
        ax.errorbar(mu, [lo - LEVEL_MU] * len(mu), xerr=sig, fmt=mk, ms=9, mfc="white", mec=col, ecolor=col, mew=1.6,
                    capsize=4, lw=1.4, label="network: angle μ ± spread σ")
        ax.plot(fin, [lo - LEVEL_FINAL] * len(fin), ls="none", marker=mk, ms=11, color=col, mec=col,
                label="readout: final angles")
        ax.set_title(f"{title}\nρ = {rho:.2f}  →  β = {beta:.2f}   (bench seed {i})", fontsize=10)
        ax.set_xlim(c0 - ZOOM_DEG, c0 + ZOOM_DEG); ax.set_ylim(lo - Y_PAD, 0.5)
        ax.set_xlabel("angle [deg]", fontsize=10)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.grid(alpha=0.25, lw=0.6)
        info["panels"].append({"scenario": scen, "seed": i, "gt": [float(g) for g in gt], "snr_db": float(snr),
                               "ml": [float(v) for v in ml], "mu": [float(v) for v in mu], "sigma": [float(v) for v in sig],
                               "rho": rho, "beta": beta, "final": [float(v) for v in fin]})
        print(scen, "seed", i, "gt", np.round(gt, 2), "ml", np.round(ml, 2), "mu", np.round(mu, 2), "sig",
              np.round(sig, 2), "rho", round(rho, 3), "beta", round(beta, 3), "final", np.round(fin, 2), flush=True)
    axes[0].set_ylabel("power re. its peak [dB]", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.5, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f"{OUT}/lite_scene.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    json.dump(info, open(f"{OUT}/lite_scene.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def reproducibility():
    """Every bench scene re-run here (CPU, one thread) against the stored angles."""
    tr = np.load(TRACES)
    out = {"device": f"CPU, {torch.get_num_threads()} thread(s)", "cells": {}}
    worst, n_all, n_diff = 0.0, 0, 0
    for scen in E.SCEN:
        for col, dom, _ in E.COLUMNS:
            ck = col.replace("→", "-to-")
            stored = tr[f"{scen}__{ck}____est__{LITE}"]
            lite = E.LEARNED[dom]["lite"]
            d, g_new, g_old = [], [], []
            for (gt, x, _), s in zip(E.cell_scenes(scen, col), stored):
                e, s = np.sort(E.md_(lite, x, len(gt))), np.sort(s[np.isfinite(s)])
                d.append(float(np.max(np.abs(e - s))) if len(e) == len(s) else float("inf"))
                g_new.append(gospa_sets(e, gt)); g_old.append(gospa_sets(s, gt))
            rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
            out["cells"][f"{scen}|{col}"] = {"n": len(d), "max_abs_diff_deg": max(d), "gospa_rerun": rms(g_new),
                                             "gospa_stored": rms(g_old)}
            worst = max(worst, max(d)); n_all += len(d); n_diff += sum(v > 1e-9 for v in d)
            print(scen, col, out["cells"][f"{scen}|{col}"], flush=True)
    out.update(scenes=n_all, scenes_not_bit_equal=n_diff, max_abs_diff_deg=worst,
               max_gospa_diff_deg=max(abs(v["gospa_rerun"] - v["gospa_stored"]) for v in out["cells"].values()))
    json.dump(out, open(REPRO, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("max |diff| deg:", worst, "| not bit-equal:", n_diff, "of", n_all, flush=True)


if __name__ == "__main__":
    scene_figure()
    reproducibility()
