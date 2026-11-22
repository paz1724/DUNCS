"""Figures for the implementation deck (deck/build_impl_deck.py), from one bench scene.

The scene: the first reuse >= 25 Synth->Synth bench seed where Hof's ML (beamscan) cannot separate the pair (it
finds fewer than two sources within 5 deg) while Hof's MFOCUSS finds both. It shows why a sparse method and the ML
refinement are needed on this small array.

    CUDA_VISIBLE_DEVICES=-1 python deck/impl_figures.py
        -> data/simulations/Plots/impl/spectra.png and spectra.json (the seed and the estimates)
"""
import sys, os, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.argv = [sys.argv[0], "400"]                       # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import deck.eval_150 as E

OUT = r"c:/GitHub/DUNCS/data/simulations/Plots/impl"
SCEN, COL = "reuse25", "Synth→Synth"
HIT_DEG = 5.0                    # a source counts as found within this distance
DB_FLOOR = -40.0                 # plotted floor [dB]
os.makedirs(OUT, exist_ok=True)


def found(est, gt):
    return sum(np.min(np.abs(np.asarray(est) - g)) <= HIT_DEG for g in gt) if len(est) else 0


for i, (gt, x, snr) in enumerate(E.cell_scenes(SCEN, COL), 1):
    ml = E.HOF["ml"].ml(x, 2)
    s_ml = E.HOF["ml"].last_spectrum.copy()
    mf = E.HOF["mfocuss"].mfocuss(x, 2)
    s_mf = E.HOF["mfocuss"].last_spectrum.copy()
    if found(ml, gt) < 2 and found(mf, gt) == 2:
        break
grid = E.HOF["ml"].last_grid
ref = E.ml_refine_count(x, mf, 2)
cone = np.abs(grid) <= E.FRONT[1]

fig, ax = plt.subplots(figsize=(8.6, 3.9))
for spec, lab, c, mk, filled, est in ((s_ml, "ML (beamscan) spectrum", "#1F6FC4", "o", True, ml),
                                      (s_mf, "MFOCUSS spectrum (sparse)", "#CF5C36", "D", False, mf)):
    y = np.maximum(spec - spec[cone].max(), DB_FLOOR)
    ax.plot(grid[cone], y[cone], color=c, lw=1.8, label=lab)
    yv = np.maximum(np.interp(est, grid, spec) - spec[cone].max(), DB_FLOOR + 1.5) if len(est) else []
    ax.plot(est, yv, ls="none", marker=mk, ms=10, color=c, mfc=c if filled else "white", mew=1.8,
            label=f"its estimates ({len(est)})")
for k, g in enumerate(gt):
    ax.axvline(g, color="#2D8A4E", ls="--", lw=1.4, label="true angles" if k == 0 else None)
ax.set_xlim(E.FRONT)
ax.set_ylim(DB_FLOOR - 2, 3)
ax.set_xlabel("angle [deg]"); ax.set_ylabel("power re. own peak [dB]")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(alpha=0.25, lw=0.6)
ax.legend(fontsize=8.5, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.42))
fig.savefig(f"{OUT}/spectra.png", dpi=200, bbox_inches="tight")
json.dump({"scenario": SCEN, "column": COL, "seed": i, "gt": [float(g) for g in gt], "snr_db": float(snr),
           "ml": [float(v) for v in ml], "mfocuss": [float(v) for v in mf], "mfocuss_refined": [float(v) for v in ref],
           "hit_deg": HIT_DEG}, open(f"{OUT}/spectra.json", "w"), indent=1)
print("seed", i, "gt", np.round(gt, 2), "ml", ml, "mfocuss", mf, "refined", ref)
