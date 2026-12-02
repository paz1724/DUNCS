"""Why DoAFormer gets better as a multipath pair turns coherent while ML-2D gets worse (2026-11-29, the user's status
list: "why is the doaFormer improves when the two are correlated (and the ML-2D is getting worse)").

The bench's multipath pair mixes the second path's waveform as s2 = rho * s1 + sqrt(1 - rho^2) * w, with no phase
between the paths (doa_scenes.make_scene). At rho -> 1 the scene is nearly x = (a1 + rho a2) s1: one wavefront whose
shape is a fixed function of the two angles, which a network trained on that generator can learn to invert. ML-2D fits
two free waveforms, so a nearly rank-one scene leaves it many pairs that fit about equally well. The hypothesis is tested
by replaying the bench's own Synth->Synth multipath scenes (every draw kept: angles, waveforms, phase noise, noise, SNR)
with the coherence set to rho and the second path given either the generator's 0-degree phase or a random phase.

    CUDA_VISIBLE_DEVICES=-1 python deck/coherence_phase_check.py
    -> data/simulations/results/coherence_phase_check.json, data/simulations/Plots/impl/coherence_phase_check.png
"""
import os, sys, json, time
for p in (r"c:/GitHub/DUNCS", r"c:/GitHub/DUNCS/deck", r"c:/GitHub/DUNCS/deck/gui"):
    sys.path.insert(0, p)
os.chdir(r"c:/GitHub/DUNCS")
sys.argv = sys.argv[:1]
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seed_server as S
import build_compact_deck as C
from doa_scenes import gospa_sets, RHO_PARTIAL
from ml2d_learned_check import crb_true

E = S.E
COL, DOM = "Synth→Synth", "synth"
CELLS = ("multipath15", "multipath25")
N_SCENES = 200
RHOS = (0.5, RHO_PARTIAL, 0.99)
PHASES = ("0° (the generator until 30 Nov)", "random (the generator since 30 Nov)")
PHASE_SEED = 20261129                  # the random path phases' stream
ROWS = ("ML-2D (joint)", "DoAFormer", "DoAFormer-Lite")
OUT = r"c:/GitHub/DUNCS/data/simulations/results/coherence_phase_check.json"
FIG = r"c:/GitHub/DUNCS/data/simulations/Plots/impl/coherence_phase_check.png"
REBUILD_TOL = 1e-9                     # the replay at the cell's own rho and phase must rebuild x to this
M = 2


def scenes(scen):
    """The cell's first N_SCENES scenes and their ingredients (make_scene's parts)."""
    plist = []
    out = [(np.asarray(gt, float), x, snr) for gt, x, snr in E.cell_scenes(scen, COL, n=N_SCENES, parts=plist)]
    return out, plist


def rebuild(gt_raw, pr, rho, phi):
    """x with the second path's waveform remixed: rho e^(j phi) s1 + sqrt(1 - rho^2) w (w: the scene's own, unmixed
    with the scene's own path phase: 0 before 2026-11-30, random since)."""
    s = np.array(pr["waves"])
    w = (s[1] - RHO_PARTIAL * np.exp(1j * pr.get("path_phase", 0.0)) * s[0]) / np.sqrt(1 - RHO_PARTIAL ** 2)
    s2 = rho * np.exp(1j * phi) * s[0] + np.sqrt(1 - rho ** 2) * w
    direct = S.ingr_direct(np.stack([s[0], s2]), gt_raw)
    return direct * pr["gain"] * pr["phase"] + pr["noise"], direct * pr["gain"]


def run_cell(scen):
    sc, plist = scenes(scen)
    L = E.LEARNED[DOM]
    rng = np.random.default_rng(PHASE_SEED)
    phis = rng.uniform(0, 2 * np.pi, len(sc))
    for (gt, x, _), pr in zip(sc, plist):                     # the replay is exact at the generator's own setting
        own = rebuild(gt, pr, RHO_PARTIAL, pr.get("path_phase", 0.0))[0]
        assert np.abs(own - x).max() < REBUILD_TOL, "the replay differs"
    res = {}
    for rho in RHOS:
        for ph in PHASES:
            g = {m: [] for m in ROWS}
            crb = []
            for k, ((gt, x, _), pr) in enumerate(zip(sc, plist)):
                xr, clean = rebuild(gt, pr, rho, 0.0 if ph == PHASES[0] else phis[k])
                est = {"ML-2D (joint)": E.ml2d_doa(xr, M), "DoAFormer": E.md_(L["dfm"], xr, M),
                       "DoAFormer-Lite": E.md_(L["lite"], xr, M)}
                for m, e in est.items():
                    e = np.atleast_1d(np.asarray(e, float))
                    g[m].append(gospa_sets(e[np.isfinite(e)], gt))
                crb.append(crb_true(clean, np.sort(gt)))
            res[f"{rho:g}|{ph}"] = dict(rho=rho, phase=ph, gospa={m: float(np.sqrt(np.mean(np.square(v)))) for m, v in g.items()},
                                        crb_median=float(np.median(crb)))
            print(scen, rho, ph, {m: round(v, 2) for m, v in res[f"{rho:g}|{ph}"]["gospa"].items()},
                  "crb median", round(res[f"{rho:g}|{ph}"]["crb_median"], 2), flush=True)
    return res


def figure(out):
    fig, axes = plt.subplots(1, len(CELLS), figsize=(13.0, 4.6), sharey=True)
    ls = {PHASES[0]: "-", PHASES[1]: "--"}
    for ax, scen in zip(axes, CELLS):
        r = out["cells"][scen]
        for m in ROWS:
            c, sh, filled = C.STYLE[m]
            for ph in PHASES:
                y = [r[f"{rho:g}|{ph}"]["gospa"][m] for rho in RHOS]
                ax.plot(RHOS, y, ls=ls[ph], marker=sh, color=c, mfc=c if ph == PHASES[0] else "white", ms=8, mew=1.6,
                        label=f"{C.shown(m)}, path phase {ph}")
        ax.set_title(f"{C.SCEN_LAB[scen]}, {COL}: {N_SCENES} bench scenes, replayed", fontsize=10.5)
        ax.set_xlabel("coherence ρ between the two paths (training: 0.9)", fontsize=9.5)
        ax.set_xticks(RHOS)
        C.style_ax(ax)
    axes[0].set_ylabel("GOSPA [deg], lower is better", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.5, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(FIG, dpi=130, bbox_inches="tight")


def main():
    t0 = time.time()
    out = dict(col=COL, n=N_SCENES, rhos=list(RHOS), phases=list(PHASES), cells={})
    for scen in CELLS:
        out["cells"][scen] = run_cell(scen)
        print(f"[{time.time() - t0:.0f} s]", flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    figure(out)
    print(f"wrote {OUT}\nwrote {FIG}\nDONE {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
