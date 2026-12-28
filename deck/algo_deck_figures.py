"""Figures for the algorithm deck (Task 62, 2026-12-07): every block of every bench algorithm, run on two bench scenes.

The user: "make also a presentation that shows the latest versions of all algorithms and explains exactly why we chose
each block of each algo ... a block diagram for each algorithm and a slide for each block that demonstrates with latex
equation and an example plot how the block works". Each plot here is a block's REAL intermediate output: the bench's
own functions (deck/eval_150.py, src/methods_pack/hof_doa.py, the deployed checkpoints) run on one stated scene. Where a
plot needs a quantity the code does not return (a MAP cost map, a layer's spectrum), it is recomputed with the code's
formula and the result is asserted against the code's own output.

Scenes (bench seeds, Synth->Synth, the synthetic checkpoints):
  SINGLE  single, the first scene with SNR 12-20 dB whose ML error is under 1 deg
  PAIR    multipath15, the scene nearest 20 dB where MUSIC (Hof raw) finds one of the two sources and MUSIC + ML refine,
          ML-2D and DU + prior refine each end within 3 deg of both: the blocks then show what each stage adds
Both are read off the bench's traces (data/simulations/results/eval_150_traces.npz) and rebuilt with eval_150.cell_scenes.

    CUDA_VISIBLE_DEVICES=-1 python deck/algo_deck_figures.py [classical|all]
    -> data/simulations/Plots/algo/*.png, data/simulations/results/algo_deck_figures.json
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
PART = sys.argv[1] if len(sys.argv) > 1 else "all"
sys.argv = [sys.argv[0], "400"]                    # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import deck.eval_150 as E
from src.methods_pack.hof_doa import bf_spectrum, eig_features, predict_lambda_rule, EPS as H_EPS
from deck.doa_scenes import gospa_sets

plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath,amssymb,bm}",
                     "font.size": 11, "axes.titlesize": 11, "legend.fontsize": 9, "axes.grid": True,
                     "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "axes.edgecolor": "#9c9c9c",
                     "axes.spines.top": False, "axes.spines.right": False})
PLOTS = r"c:/GitHub/DUNCS/data/simulations/Plots/algo"
OUT = r"c:/GitHub/DUNCS/data/simulations/results/algo_deck_figures.json"
TRACES = r"c:/GitHub/DUNCS/data/simulations/results/eval_150_traces.npz"
os.makedirs(PLOTS, exist_ok=True)
# The dataviz skill's validated categorical palette (light mode), fixed order; every series also has its own marker.
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#008a17", "#ee7fac", "#ec4647"]
MK = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, MUTED, CONE = "#1c2129", "#6b6b6b", "#f1f1f1"
FIG_W, FIG_H, DPI = 7.4, 4.1, 200
COL = E.COLUMNS[0][0]                              # Synth->Synth
DOM = E.COLUMNS[0][1]                              # its trained weights
SNR_SINGLE, SNR_PAIR, SNR_PAIR_TARGET = (12.0, 20.0), (15.0, 25.0), 20.0
HIT_DEG, SINGLE_HIT_DEG = 3.0, 1.0
VALS = {}                                          # figure name -> legend values (symbol -> text)
# A legend above the axes stays clear of any scene's peaks and truth lines (the explorer draws on any scene)
LEG_ABOVE = dict(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
END_LABEL_PAD = 1.25                               # a line-end label sits this factor above/below its line (log)
END_LABEL_X = 0.98                                 # ... and this far along the layer axis
RULE_BG_N = 300                                    # mf_2: the first single-source bench scenes drawn behind the rule
RULE_PAD = 1.15                                    # ... its x-axis runs this factor past the largest threshold / scene
RULE_NARROW = 0.2                                  # ... a region narrower than this share of the x-axis: label upright
LP_SWEEP = r"c:/GitHub/DUNCS/data/simulations/results/mf_lp_sweep_{dom}.npz"   # mft_2: the estimators' (lambda, p) grid
LOG_HEADROOM = 3.0                                 # y spans whole decades at least this factor past the values


def tex_deg(v):
    return rf"{v:.1f}^\circ"


def unit_max(v):
    """A value inside (0, 1), shown so that it never rounds to 1: 0.798, or 1 - 4e-04 near 1."""
    return f"{v:.3g}" if float(f"{v:.3g}") < 1 else f"1 - {1 - v:.1e}"


def save(fig, name, vals):
    fig.tight_layout()
    fig.savefig(f"{PLOTS}/{name}.png", dpi=DPI)
    plt.close(fig)
    VALS[name] = vals
    print("fig", name, flush=True)


def truth_lines(ax, gt, label=True):
    for i, t in enumerate(gt):
        ax.axvline(t, color=INK, ls="--", lw=1.1, label=r"truth $\theta^\ast$" if (label and i == 0) else None)


def cone(ax, lim=70.0, lo=-85.0, hi=85.0):
    ax.axvspan(lo, -lim, color=CONE, zorder=0)
    ax.axvspan(lim, hi, color=CONE, zorder=0)


def zoom_y(ax, floor=-25.0, pad=0.6, top=0.6):
    """y from just under the 5th percentile of the plotted profiles (inside the x-limits) to just above 0 dB: the
    lobes' tops stay readable."""
    x0, x1 = ax.get_xlim()
    ys = []
    for l in ax.get_lines():
        xd, yd = np.asarray(l.get_xdata(), float), np.asarray(l.get_ydata(), float)
        if len(xd) > 100:
            ys.append(yd[(xd >= x0) & (xd <= x1)])
    lo = np.nanpercentile(np.concatenate(ys), 5) - pad
    ax.set_ylim(max(floor, min(-1.0, lo)), top)


def peak_xlim(gt, peaks):
    """x limits round the truths that also keep every found peak on the axis."""
    return min(gt.min() - 35, np.min(peaks, initial=np.inf) - 8), max(gt.max() + 35, np.max(peaks, initial=-np.inf) + 8)


# ---------------------------------------------------------------- scenes
def pick_scenes():
    tr = np.load(TRACES)
    ck = COL.replace("\u2192", "-to-")
    key = lambda s, k: f"{s}__{ck}____{k}"
    est = lambda s, m: tr[key(s, f"est__{m}")]
    # SINGLE
    az, snr = tr[key("single", "az")], tr[key("single", "snr")]
    e = est("single", "ML (beamscan)")
    i_s = next(i for i in range(len(snr)) if SNR_SINGLE[0] <= snr[i] <= SNR_SINGLE[1]
               and np.all(np.abs(e[i] - az[i]) < SINGLE_HIT_DEG))
    # PAIR
    az, snr = tr[key("multipath15", "az")], tr[key("multipath15", "snr")]
    ok = lambda m, i: np.all(np.isfinite(est("multipath15", m)[i])) and np.all(
        np.abs(np.sort(est("multipath15", m)[i]) - np.sort(az[i])) < HIT_DEG)
    cand = [i for i in range(len(snr)) if SNR_PAIR[0] <= snr[i] <= SNR_PAIR[1]
            and np.sum(np.isfinite(est("multipath15", "MUSIC (Hof raw)")[i])) == 1
            and all(ok(m, i) for m in ("MUSIC (classical)", "ML-2D (joint)", "DU-MFOCUSS"))]
    i_p = min(cand, key=lambda i: abs(snr[i] - SNR_PAIR_TARGET))
    return i_s, i_p


def scene(scen, i):
    for k, (gt, x, snr) in enumerate(E.cell_scenes(scen, COL)):
        if k == i:
            return np.sort(np.asarray(gt, float)), x, float(snr)


# ---------------------------------------------------------------- shared: the count-aware ML refinement
def refine_fig(x, gt, seeds, M, name, who, drop_edge=True):
    """Block 'count-aware ML refinement' from this method's own seeds: the projected profile each angle climbed in the
    last sweep, the seed (hollow) and the result (filled)."""
    log = []
    est = E.ml_ap_doa(x, M, seeds=np.atleast_1d(np.asarray(seeds, float)), local=True, log=log)
    out = E.drop_cone_edge(est, M) if drop_edge else est
    ref = E.ml_refine_count(x, seeds, M, drop_edge=None if drop_edge else False)
    assert np.allclose(np.sort(out), np.sort(ref)), (name, out, ref)
    last = {}
    for r in log:                                   # the last profile per source index
        last[r["k"]] = r
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    seeds_s = np.sort(np.atleast_1d(seeds))
    for k, r in sorted(last.items()):
        f = r["f"] / np.max(r["f"])
        ax.plot(E.MG, np.where(f > 1e-9, 10 * np.log10(np.maximum(f, 1e-6)), np.nan), color=PAL[k], lw=1.6,
                marker=MK[k], ms=5, markevery=(50 * k, 100), label=rf"$f_{k + 1}(\theta)$, source {k + 1} with the other projected out")
    for j, s in enumerate(seeds_s):
        ax.plot([s], [0.3], MK[j], ms=9, mfc="white", mec=PAL[j], mew=1.8,
                label=(rf"seed from {who}" if j == 0 else None))
    for j, t in enumerate(np.sort(est)):
        ax.plot([t], [0.3], MK[j], ms=9, color=PAL[j], label=(r"refined $\hat\theta$" if j == 0 else None))
    truth_lines(ax, gt)
    ax.set_xlim(gt.min() - 30, gt.max() + 30); zoom_y(ax)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$f_m(\theta)/\max f_m$ [dB]")
    ax.legend(loc="lower center", ncol=2)
    added = M - min(len(seeds_s), M)
    save(fig, name, {r"\theta^\ast": ", ".join(tex_deg(t) for t in gt),
                     "seeds": ", ".join(tex_deg(t) for t in seeds_s) or "none",
                     r"\hat\theta": ", ".join(tex_deg(t) for t in np.sort(out)),
                     "added": str(added), "sweeps": str(max(r["sweep"] for r in log))})
    return np.sort(out)


# ---------------------------------------------------------------- 1. ML (beamscan)
def figs_ml(S, P):
    H = E.HOF["ml"]
    gt, x, snr = S
    s = bf_spectrum(x, H.Af); sd = 10 * np.log10(s / s.max())
    est = H.ml(x, 1)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ax.plot(H.az, sd, color=PAL[0], lw=1.6, label=r"$s(\theta)$, beamscan")
    truth_lines(ax, gt); ax.set_xlim(-85, 85); ax.set_ylim(-30, 2)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$s(\theta)/\max s$ [dB]"); ax.legend(loc="lower left")
    save(fig, "ml_1", {"SNR": f"{snr:.1f} dB", r"\theta^\ast": tex_deg(gt[0])})
    j = int(np.argmax(s))
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ax.plot(H.az, sd, color=PAL[0], lw=1.6, label=r"$s(\theta)$")
    ax.plot(H.az[[0, -1]], sd[[0, -1]], "X", ms=11, color=PAL[1], label=r"end atoms $\pm85^\circ$")
    ax.plot([H.az[j]], [sd[j]], "o", ms=9, color=PAL[2], label=rf"$\arg\max s = {H.az[j]:.1f}^\circ$: not an end atom")
    ax.set_xlim(-88, 88); ax.set_ylim(-30, 2)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$s(\theta)/\max s$ [dB]"); ax.legend(loc="lower left")
    save(fig, "ml_2", {r"\arg\max s": tex_deg(H.az[j]), "skip": "no"})
    # peaks: this single scene, and the pair scene (one lobe for two sources)
    gp, xp, snrp = P
    sp = bf_spectrum(xp, H.Af); spd = 10 * np.log10(sp / sp.max())
    estp = H.ml(xp, 2)
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, FIG_H), sharey=True)
    for ax, (sdx, g, e, ttl) in zip(axs, ((sd, gt, est, r"one source, $M=1$"), (spd, gp, estp, r"pair, $M=2$"))):
        cone(ax); ax.plot(H.az, sdx, color=PAL[0], lw=1.6)
        for k, t in enumerate(e):
            ax.plot([t], [sdx[np.argmin(np.abs(H.az - t))]], MK[k], ms=9, color=PAL[1], label=r"peak $\hat\theta$" if k == 0 else None)
        truth_lines(ax, g); ax.set_xlim(min(g) - 40, max(g) + 40); ax.set_ylim(-20, 2)
        ax.set_title(ttl + f", {len(e)} peak" + ("s" if len(e) != 1 else "")); ax.set_xlabel(r"$\theta$ [deg]")
    axs[0].set_ylabel(r"$s(\theta)/\max s$ [dB]"); axs[0].legend(loc="lower left")
    save(fig, "ml_3", {r"\hat\theta\ (M{=}1)": ", ".join(tex_deg(t) for t in est),
                       r"\hat\theta\ (M{=}2)": ", ".join(tex_deg(t) for t in estp) + f" ({len(estp)} of 2)",
                       r"\delta_{\min}": r"3^\circ"})
    th_lin = s.min() + H.power_ratio_min_max_th * (s.max() - s.min())
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ax.semilogy(H.az, s, color=PAL[0], lw=1.6, label=r"$s(\theta)$ (linear power)")
    ax.axhline(th_lin, color=PAL[2], lw=1.4, ls="-.", label=r"$s_{\min}+0.3(s_{\max}-s_{\min})$")
    ax.axhline(10 * np.log10(th_lin), color=PAL[1], lw=1.4, ls=":", label=r"the code's threshold $10\log_{10}(\cdot)$")
    ax.plot(est, s[np.searchsorted(H.az, est)], "o", ms=9, color=PAL[3], label=r"kept peak")
    ax.set_xlim(-85, 85); ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$s(\theta)$"); ax.legend(loc="lower left")
    save(fig, "ml_4", {r"s_{\max}": f"{s.max():.3g}", "threshold (code)": f"{10 * np.log10(th_lin):.3g}",
                       r"\hat\theta": ", ".join(tex_deg(t) for t in est)})


# ---------------------------------------------------------------- 2. ML-2D
def figs_ml2d(P):
    gt, x, snr = P
    R = x @ x.conj().T / x.shape[1]; trR = float(np.real(np.trace(R)))
    F = E.ml2d_criterion(x)
    U = 10 * np.log10(np.maximum(1 - F / trR, 1e-6))          # unexplained power tr[P_perp R]/tr R, dB
    est = E.ml2d_doa(x, 2)
    MG = E.MG
    up = np.triu(np.ones_like(F, bool), 1)
    Ud = np.where(up, U, np.nan)

    def heat(ax, Z, lim=None, cmap="viridis_r"):
        ext = [MG[0], MG[-1], MG[0], MG[-1]]
        im = ax.imshow(Z.T, origin="lower", extent=ext, cmap=cmap, aspect="auto")
        if lim:
            ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1])
        ax.set_xlabel(r"$\theta_1$ [deg]"); ax.set_ylabel(r"$\theta_2$ [deg]")
        return im

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    im = heat(ax, Ud); fig.colorbar(im, ax=ax, label=r"$\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]/\operatorname{tr}\hat{\mathbf R}$ [dB]")
    ax.plot([gt[0]], [gt[1]], "*", ms=14, color="white", mec=INK, label=r"truth $(\theta_1^\ast,\theta_2^\ast)$")
    ax.legend(loc="lower right")
    save(fig, "ml2d_1", {"SNR": f"{snr:.1f} dB", r"\theta^\ast": ", ".join(tex_deg(t) for t in gt), "grid": r"0.1^\circ, 1401"})
    lim = ((gt[0] - 12, gt[0] + 12), (gt[0] - 4, gt[1] + 12))
    mask = np.where(up & E._ML2D_PAIRS, 1.0, 0.0)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    heat(ax, mask, lim, cmap="Greys_r")
    ax.plot([gt[0]], [gt[1]], "*", ms=14, color=PAL[1], mec=INK, label=r"truth")
    ax.set_title(r"white: admissible $(\theta_1<\theta_2,\ \theta_2-\theta_1>3^\circ)$; dark: excluded")
    ax.legend(loc="lower right")
    save(fig, "ml2d_2", {r"\delta_{\min}": r"3^\circ", "admissible": f"{int(E._ML2D_PAIRS.sum()):,}"})
    Fp = np.pad(F, 1, constant_values=-np.inf)
    peak = (F >= Fp[:-2, 1:-1]) & (F >= Fp[2:, 1:-1]) & (F >= Fp[1:-1, :-2]) & (F >= Fp[1:-1, 2:])
    cand = E._ML2D_PAIRS & peak
    ci, cj = np.nonzero(cand)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    im = heat(ax, Ud, lim); fig.colorbar(im, ax=ax, label=r"[dB]")
    ax.plot(MG[ci], MG[cj], "o", ms=6, mfc="none", mec="white", mew=1.3, label=r"candidate peaks")
    ax.plot([gt[0]], [gt[1]], "*", ms=14, color=PAL[1], mec=INK, label=r"truth")
    ax.legend(loc="lower right")
    save(fig, "ml2d_3", {"candidates": f"{int(cand.sum()):,}"})
    lim2 = ((min(gt[0], est[0]) - 6, max(gt[0], est[0]) + 6), (min(gt[1], est[1]) - 6, max(gt[1], est[1]) + 6))
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    im = heat(ax, Ud, lim2); fig.colorbar(im, ax=ax, label=r"[dB]")
    ax.plot([gt[0]], [gt[1]], "*", ms=15, color=PAL[1], mec=INK, label=r"truth")
    ax.plot([est[0]], [est[1]], "o", ms=10, color=PAL[2], mec=INK, label=r"$\hat{\boldsymbol\theta}$ = best candidate")
    ax.legend(loc="lower right")
    i0, i1 = (np.argmin(np.abs(MG - t)) for t in est); g0, g1 = (np.argmin(np.abs(MG - t)) for t in gt)
    save(fig, "ml2d_4", {r"\hat{\boldsymbol\theta}": ", ".join(tex_deg(t) for t in est),
                         r"U(\hat{\boldsymbol\theta})": f"{U[i0, i1]:.2f} dB", r"U(\boldsymbol\theta^\ast)": f"{U[g0, g1]:.2f} dB"})
    return est


# ---------------------------------------------------------------- 3. ML-AP
def figs_mlap(P):
    gt, x, snr = P
    log = []
    est = E.ml_ap_doa(x, 2, log=log)
    adds = [r for r in log if r["step"] == "add"]
    sweeps = [r for r in log if r["step"] == "sweep"]
    nz = lambda f: np.where(f > 1e-9 * f.max(), 10 * np.log10(np.maximum(f / f.max(), 1e-6)), np.nan)      # NaN: 0/0 at a projected-out angle
    # 1: a projected profile vs plain beamscan
    r = sweeps[0]
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.plot(E.MG, nz(adds[0]["f"]), color=PAL[0], lw=1.6, marker=MK[0], ms=5, markevery=(0, 120), label=r"no angle projected out (beamscan)")
    ax.plot(E.MG, nz(r["f"]), color=PAL[1], lw=1.6, marker=MK[1], ms=5, markevery=(60, 120), label=rf"$f_{r['k'] + 1}$: ${r['others'][0]:.1f}^\circ$ projected out")
    truth_lines(ax, gt); ax.set_xlim(gt.min() - 35, gt.max() + 35); zoom_y(ax)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$f/\max f$ [dB]"); ax.legend(loc="lower center")
    save(fig, "mlap_1", {r"\bar{\boldsymbol\theta}": tex_deg(r["others"][0])})
    # 2: the pick rule on the second added angle
    r = adds[1]
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.plot(E.MG, nz(r["f"]), color=PAL[1], lw=1.6, label=r"$f_2(\theta)$")
    o = r["others"][0]
    ax.axvspan(o - 3, o + 3, color=PAL[7], alpha=0.18, label=r"$|\theta-\theta_1|\le3^\circ$: same source")
    ax.plot([r["to"]], [0.3], "o", ms=10, color=PAL[2], label=rf"pick ${r['to']:.1f}^\circ$")
    truth_lines(ax, gt); ax.set_xlim(gt.min() - 35, gt.max() + 35); zoom_y(ax)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$f_2/\max f_2$ [dB]"); ax.legend(loc="lower center")
    save(fig, "mlap_2", {r"\theta_1": tex_deg(o), r"\theta_2": tex_deg(r["to"])})
    # 3: sequential initialisation
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for k, r in enumerate(adds):
        ax.plot(E.MG, nz(r["f"]), color=PAL[k], lw=1.6, marker=MK[k], ms=5, markevery=(60 * k, 120), label=rf"add source {k + 1}")
        ax.plot([r["to"]], [0.3], MK[k], ms=10, color=PAL[k])
    truth_lines(ax, gt); ax.set_xlim(gt.min() - 35, gt.max() + 35); zoom_y(ax)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$f/\max f$ [dB]"); ax.legend(loc="lower center")
    save(fig, "mlap_3", {"init": ", ".join(tex_deg(r["to"]) for r in adds)})
    # 4: sweeps
    traj = {0: [adds[0]["to"]], 1: [adds[1]["to"]]}
    for r in sweeps:
        traj[r["k"]].append(r["to"])
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for k, v in traj.items():
        ax.plot(range(len(v)), v, "-" + MK[k], color=PAL[k], ms=8, lw=1.6, label=rf"$\theta_{k + 1}$")
    for t in gt:
        ax.axhline(t, color=INK, ls="--", lw=1.1)
    ax.set_xlabel(r"update (0 = initialisation)"); ax.set_ylabel(r"$\theta$ [deg]"); ax.legend()
    save(fig, "mlap_4", {"sweeps": str(max(r["sweep"] for r in sweeps)), r"\hat{\boldsymbol\theta}": ", ".join(tex_deg(t) for t in est)})
    return est


# ---------------------------------------------------------------- shared: the count-aware ML refinement, block by block
EDGE_SCEN = "multipath15"                          # the cell searched for a cone-edge example (Synth->Synth)
REF_ROWS = ("MUSIC (Hof raw)", "MFOCUSS (Hof raw)", "IAA (Hof raw)", "DU-MFOCUSS (raw)")   # the rows that seed it
PAIR_SCENS = ("reuse15", "reuse25", "multipath15", "multipath25")


def climb_path(p, j):
    """eval_150.climb, recording every grid index it walks through."""
    path = [j]
    while True:
        k = max((i for i in (j - 1, j + 1) if 0 <= i < len(p)), key=lambda i: p[i])
        if p[k] <= p[j]:
            return path
        j = k
        path.append(j)


def edge_scene():
    """The first EDGE_SCEN scene where MUSIC + ML refine reports one angle: the bench trace holds one finite estimate,
    and the same refinement without the edge drop leaves the other angle on the cone edge."""
    tr = np.load(TRACES); ck = COL.replace("→", "-to-")
    e = tr[f"{EDGE_SCEN}__{ck}____est__MUSIC (classical)"]
    raw = tr[f"{EDGE_SCEN}__{ck}____est__MUSIC (Hof raw)"]
    cand = [i for i in range(len(e)) if np.sum(np.isfinite(e[i])) == 1]
    for i, (gt, x, snr) in enumerate(E.cell_scenes(EDGE_SCEN, COL, max(cand) + 1)):
        if i in cand:
            r = raw[i][np.isfinite(raw[i])]
            full = E.ml_refine_count(x, r, 2, drop_edge=False)
            if np.any(np.isclose(np.abs(full), E.CONE_EDGE_DEG)):
                assert np.allclose(np.sort(E.ml_refine_count(x, r, 2)), np.sort(e[i][np.isfinite(e[i])]))
                return i, np.sort(np.asarray(gt, float)), x, float(snr), r, full
    raise RuntimeError("no cone-edge scene in " + EDGE_SCEN)


def figs_refine(P):
    gt, x, snr = P
    tr = np.load(TRACES)
    nz = lambda f: np.where(f > 1e-9 * f.max(), 10 * np.log10(np.maximum(f / f.max(), 1e-6)), np.nan)      # NaN: 0/0 at a projected-out angle
    # 1. seeds: how many angles each raw row hands the refinement, over the bench's pair scenes (all columns)
    cnt = {m: np.zeros(3) for m in REF_ROWS}
    for s in PAIR_SCENS:
        for c in E.COLUMNS:
            for m in REF_ROWS:
                n = np.sum(np.isfinite(tr[f"{s}__{c[0].replace(chr(0x2192), '-to-')}____est__{m}"]), axis=1)
                assert n.max() <= 2, (m, "more than M angles")
                for v in range(3):
                    cnt[m][v] += np.sum(n == v)
    lab = {m: m.split(" (")[0] for m in REF_ROWS}
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    bw = 0.26
    for v in range(3):
        ax.bar(np.arange(len(REF_ROWS)) + (v - 1) * bw, [100 * cnt[m][v] / cnt[m].sum() for m in REF_ROWS], bw * 0.92,
               color=PAL[v], hatch=["//", "..", ""][v], edgecolor="white", label=rf"{v} seed" + ("s" if v != 1 else ""))
    ax.set_xticks(range(len(REF_ROWS))); ax.set_xticklabels([lab[m] for m in REF_ROWS])
    ax.set_ylabel(r"pair scenes [\%]"); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.legend(loc="upper center", ncol=3)
    ax.set_title(rf"own outputs on the bench's {int(cnt[REF_ROWS[0]].sum()):,} pair scenes, $M=2$")
    save(fig, "ref_1", {lab[m]: rf"{100 * (cnt[m][0] + cnt[m][1]) / cnt[m].sum():.0f}\,\%" for m in REF_ROWS})
    # 2-4: the pair scene, seeded by MUSIC's own output (as the MUSIC + ML refine row is)
    seeds = np.sort(np.atleast_1d(E.HOF["music"].music(x, 2)))
    log = []
    est = E.ml_ap_doa(x, 2, seeds=seeds, local=True, log=log)
    assert np.allclose(np.sort(E.drop_cone_edge(est, 2)), np.sort(E.ml_refine_count(x, seeds, 2)))
    adds = [r for r in log if r["step"] == "add"]
    sweeps = [r for r in log if r["step"] == "sweep"]
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for r in adds:
        ax.plot(E.MG, nz(r["f"]), color=PAL[1], lw=1.6, label=r"$f_2(\theta)$: the seed projected out")
        o = r["others"][0]
        ax.axvspan(o - E.ML_MIN_PEAK_SEP_DEG, o + E.ML_MIN_PEAK_SEP_DEG, color=PAL[7], alpha=0.18,
                   label=r"within $\delta_{\min}$ of the seed")
        ax.plot([o], [0.3], "o", ms=10, mfc="white", mec=PAL[0], mew=1.8, label=rf"seed ${o:.1f}^\circ$ (MUSIC)")
        ax.plot([r["to"]], [0.3], "s", ms=10, color=PAL[1], label=rf"added ${r['to']:.1f}^\circ$")
    truth_lines(ax, gt); ax.set_xlim(gt.min() - 35, gt.max() + 35); zoom_y(ax)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$f_2/\max f_2$ [dB]"); ax.legend(loc="lower center", ncol=2)
    save(fig, "ref_2", {"seeds": ", ".join(tex_deg(t) for t in seeds), "added": ", ".join(tex_deg(r["to"]) for r in adds)})
    r = max((r for r in sweeps if r["sweep"] == 1), key=lambda r: abs(r["to"] - r["frm"]))
    j0 = int(np.argmin(np.abs(E.MG - r["frm"])))
    path = climb_path(r["f"], j0)
    assert path[-1] == E.climb(r["f"], j0) and np.isclose(E.MG[path[-1]], r["to"]), (r["to"], E.MG[path[-1]])
    fd = nz(r["f"])
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.plot(E.MG, fd, color=PAL[r["k"]], lw=1.6, label=rf"$f_{r['k'] + 1}(\theta)$, the other angle projected out")
    ax.plot(E.MG[path], fd[path], ".", ms=4, color=PAL[3], label=rf"climb: {len(path) - 1} grid steps uphill")
    ax.plot([r["frm"]], [fd[j0]], "o", ms=10, mfc="white", mec=INK, mew=1.8, label=rf"start ${r['frm']:.1f}^\circ$")
    ax.plot([r["to"]], [fd[path[-1]]], "D", ms=9, color=PAL[2], mec=INK, label=rf"lobe top ${r['to']:.1f}^\circ$")
    truth_lines(ax, gt)
    lo, hi = min(r["frm"], r["to"], gt.min()) - 12, max(r["frm"], r["to"], gt.max()) + 12
    ax.set_xlim(lo, hi); zoom_y(ax)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(rf"$f_{r['k'] + 1}/\max f_{r['k'] + 1}$ [dB]"); ax.legend(loc="lower center", ncol=2)
    save(fig, "ref_3", {"start": tex_deg(r["frm"]), "top": tex_deg(r["to"]), "steps": str(len(path) - 1)})
    traj = {k: [] for k in range(2)}
    th0 = [float(t) for t in seeds[:2]] + [a["to"] for a in adds]
    for k in range(2):
        traj[k].append(th0[k])
    for r in sweeps:
        traj[r["k"]].append(r["to"])
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for k, v in traj.items():
        ax.plot(range(len(v)), v, "-" + MK[k], color=PAL[k], ms=8, lw=1.6, label=rf"$\theta_{k + 1}$")
    for t in gt:
        ax.axhline(t, color=INK, ls="--", lw=1.1)
    ax.set_xlabel(r"sweep (0 = seeds and added angles)"); ax.set_ylabel(r"$\theta$ [deg]"); ax.legend()
    save(fig, "ref_4", {"sweeps": str(max(r["sweep"] for r in sweeps)),
                        r"\hat{\boldsymbol\theta}": ", ".join(tex_deg(t) for t in est)})
    # 5. the cone-edge drop, on the first bench scene where it fires
    i_e, ge, xe, snr_e, raw_e, full = edge_scene()
    loge = []
    est_e = E.ml_ap_doa(xe, 2, seeds=raw_e, local=True, log=loge)
    assert np.allclose(np.sort(est_e), np.sort(full))
    kept = E.drop_cone_edge(est_e, 2)
    k_edge = int(np.argmax(np.abs(est_e)))
    rk = [r for r in loge if r["k"] == k_edge][-1]
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ax.plot(E.MG, nz(rk["f"]), color=PAL[0], lw=1.6, label=r"$f_m(\theta)$: still rising at the cone edge")
    ax.plot([est_e[k_edge]], [0.3], "X", ms=12, color=PAL[7], label=rf"${est_e[k_edge]:.0f}^\circ$: on the edge, dropped")
    for t in kept:
        ax.plot([t], [0.3], "D", ms=9, color=PAL[2], mec=INK, label=rf"kept ${t:.1f}^\circ$")
    truth_lines(ax, ge); ax.set_xlim(-85, 85); zoom_y(ax)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$f_m/\max f_m$ [dB]"); ax.legend(loc="lower center", ncol=2)
    save(fig, "ref_5", {"scene": f"{EDGE_SCEN} seed {i_e + 1}, SNR {snr_e:.1f} dB",
                        r"\theta^\ast": ", ".join(tex_deg(t) for t in ge),
                        "refined": ", ".join(tex_deg(t) for t in np.sort(est_e)), "reported": ", ".join(tex_deg(t) for t in kept)})


# ---------------------------------------------------------------- 4. MUSIC + ML refine
def figs_music(P):
    gt, x, snr = P
    H = E.HOF["music"]
    R = x @ x.conj().T / x.shape[1]
    lam = np.sort(np.real(np.linalg.eigvalsh(R)))[::-1]
    raw = H.music(x, 2); X = H.last_spectrum
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.bar(np.arange(1, 6) - 0.0, lam / lam[0], color=[PAL[0]] * 2 + [PAL[1]] * 3, width=0.6)
    ax.set_yscale("log"); ax.set_xlabel(r"eigenvalue index $i$"); ax.set_ylabel(r"$\nu_i/\nu_1$")
    ax.set_xticks(range(1, 6)); ax.axvline(2.5, color=INK, ls="--", lw=1.1)
    ax.text(1.5, 1.3, r"signal ($M=2$)", ha="center"); ax.text(4, 1.3, r"noise: $\mathbf E_n$", ha="center")
    save(fig, "music_1", {"SNR": f"{snr:.1f} dB", r"\nu_i/\nu_1": ", ".join(f"{v:.2g}" for v in lam / lam[0])})
    s = bf_spectrum(x, H.Af)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ax.plot(H.az, X - X.max(), color=PAL[0], lw=1.6, marker=MK[0], ms=5, markevery=(0, 120), label=r"MUSIC $S_{\mathrm{MU}}(\theta)$")
    ax.plot(H.az, 10 * np.log10(s / s.max()), color=PAL[1], lw=1.4, ls="--", marker=MK[1], ms=5, markevery=(60, 120), label=r"beamscan $s(\theta)$")
    truth_lines(ax, gt); ax.set_xlim(-85, 85); ax.set_ylim(-30, 2)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"[dB, max $=0$]"); ax.legend(loc="lower left")
    save(fig, "music_2", {})
    valid = np.abs(H.az) <= H.cone_deg
    pk, doa = H._peaks(X[valid], valid, 2, H.min_dist)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ax.plot(H.az, X, color=PAL[0], lw=1.6, label=r"$S_{\mathrm{MU}}(\theta)$")
    ax.plot(doa, pk, "o", ms=9, color=PAL[1], label=rf"findpeaks, $M=2$, $\delta_{{\min}}=3^\circ$: {len(doa)} peak" + ("s" if len(doa) != 1 else ""))
    xl = peak_xlim(gt, doa)
    truth_lines(ax, gt); ax.set_xlim(*xl)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$S_{\mathrm{MU}}(\theta)$ [dB]"); ax.legend(loc="upper right")
    save(fig, "music_3", {"peaks": ", ".join(tex_deg(t) for t in doa)})
    Xp = 10 ** (X / 10)
    th = 10 * np.log10(np.min(Xp) + H.power_ratio_min_max_th * (np.max(Xp) - np.min(Xp)))
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ax.plot(H.az, X, color=PAL[0], lw=1.6, label=r"$S_{\mathrm{MU}}(\theta)$")
    ax.axhline(th, color=PAL[2], ls="-.", lw=1.4, label=r"weak-peak threshold (30\,\% of the range)")
    ax.plot(raw, X[np.searchsorted(H.az, raw)], "o", ms=9, color=PAL[1], label=r"MUSIC output (Hof raw)")
    truth_lines(ax, gt); ax.set_xlim(*xl)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$S_{\mathrm{MU}}(\theta)$ [dB]"); ax.legend(loc="lower center")
    save(fig, "music_4", {"threshold": f"{th:.1f} dB", "raw": ", ".join(tex_deg(t) for t in raw)})
    refine_fig(x, gt, raw, 2, "music_5", r"MUSIC")
    return raw


# ---------------------------------------------------------------- 5. MFOCUSS + ML refine
def mf_after(hof, x, lam, p, k):
    """MFOCUSS's power spectrum [dB] after k layers (mfocuss_core stopped at k: its own max_iters rule)."""
    old = hof.max_iters
    hof.max_iters = k
    try:
        s = bf_spectrum(x, hof.Af)
        X, cnt = hof.mfocuss_core(x, hof.Af, s / np.sqrt(np.sum(np.abs(s) ** 2)), lam, p)
    finally:
        hof.max_iters = old
    pw = np.abs(np.sum(np.abs(X) ** 2, axis=1) / X.shape[1]); pw[pw == 0] = H_EPS
    return 10 * np.log10(pw), cnt


def mf_layers_fig(hof, x, gt, lam, p, name, ref=None, ref_label=r"MFOCUSS, last layer"):
    raw = hof.mfocuss(x, 2, lam, p); final = hof.last_spectrum; K = hof.last_count
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ks = [k for k in (1, 3, 10) if k < K] + [K]
    for j, k in enumerate(ks):
        sp, _ = mf_after(hof, x, lam, p, k)
        if k == K:
            assert np.allclose(sp, final), "layer-K spectrum differs from mfocuss()"
        ax.plot(hof.az, np.maximum(sp - sp.max(), -120), color=PAL[j], lw=1.5, marker=MK[j], markevery=120, ms=6,
                label=rf"after layer {k}" + (" (stop)" if k == K else ""))
    if ref is not None:
        ax.plot(hof.az, np.maximum(ref - ref.max(), -120), color=INK, lw=1.0, ls=":", label=ref_label)
    truth_lines(ax, gt); ax.set_xlim(gt.min() - 35, gt.max() + 35); ax.set_ylim(-62, 3)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$\frac1T\sum_t|B_{gt}|^2$ [dB, max $=0$]"); ax.legend(loc="lower left")
    save(fig, name, {"layers run": str(K), r"\lambda_k": f"{lam[0]:.2g} (const.)" if np.allclose(lam[:K], lam[0]) else f"{lam[:K].min():.2g} .. {unit_max(lam[:K].max())}",
                     r"p_k": f"{p[0]:.2g} (const.)" if np.allclose(p[:K], p[0]) else f"{p[:K].min():.2g} .. {unit_max(p[:K].max())}"})
    return raw, final


def figs_mfocuss(S, P):
    gt, x, snr = P
    H = E.HOF["mfocuss"]
    s = bf_spectrum(x, H.Af); g0 = s / np.sqrt(np.sum(s ** 2))
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ax.plot(H.az, g0, color=PAL[0], lw=1.6, label=r"$\gamma^{(0)}_g = s_g/\lVert s\rVert_2$")
    truth_lines(ax, gt); ax.set_xlim(-85, 85)
    ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel(r"$\gamma^{(0)}_g$"); ax.legend(loc="upper left")
    save(fig, "mf_1", {"G": "1701", "SNR": f"{snr:.1f} dB"})
    gs, xs, snrs = S
    lam_s = H.lambda_opt(xs)
    lam, p = H.mfocuss_schedules(x, 2)
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))
    rv = rule_panel(axs[0], H, xs)
    assert np.isclose(rv["lam"], lam_s), "the rule panel's lambda differs from HofDOA.lambda_opt"
    axs[1].semilogy(np.arange(1, len(lam) + 1), lam, "-o", color=PAL[0], ms=4, markevery=5, label=r"$\lambda_k$")
    axs[1].semilogy(np.arange(1, len(p) + 1), p, "-s", color=PAL[1], ms=4, markevery=5, label=r"$p_k$")
    axs[1].set_xlabel(r"layer $k$"); axs[1].set_title(r"pair: fixed $\lambda_0=3\cdot10^{-4}$"); axs[1].legend()
    save(fig, "mf_2", {r"c_\nu (one source)": f"{rv['x']:.2f}", r"\delta_1 (one source)": f"{rv['y']:.2f}",
                       r"\lambda_0 (one source)": f"{lam_s:g}", r"\lambda_0 (pair)": f"{lam[0]:g}", r"p_k": f"{p[0]:g}",
                       "leaf shares": rv["shares"]})
    raw, final = mf_layers_fig(H, x, gt, lam, p, "mf_3")
    valid = np.abs(H.az) <= H.cone_deg
    pk, doa = H._peaks(final[valid], valid, 2, H.min_dist)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ax.plot(H.az, np.maximum(final, -160), color=PAL[0], lw=1.6, label=r"last-layer power")
    ax.axhline(H.mf_power_th_db, color=PAL[2], ls="-.", lw=1.4, label=r"$-120$ dB floor")
    ax.plot(doa, pk, "o", ms=9, color=PAL[1], label=r"peaks $\to$ MFOCUSS output")
    truth_lines(ax, gt); ax.set_xlim(gt.min() - 35, gt.max() + 35)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"[dB]"); ax.legend(loc="lower left")
    save(fig, "mf_4", {"raw": ", ".join(tex_deg(t) for t in raw)})
    refine_fig(x, gt, raw, 2, "mf_5", r"MFOCUSS")
    return raw, final


def rule_regions(rule, k, box, out):
    """The leaves of Hof's lambda_rule as boxes [x0, x1, y0, y1] in its two features' plane (x: features[0])."""
    if rule["feature"][k] < 0:
        out.append((box, rule["lambda"][k]))
        return out
    t, f = rule["threshold"][k], rule["feature"][k]
    lo, hi = (box[:1] + [t] + box[2:], [t] + box[1:]) if f == 0 else (box[:3] + [t], box[:2] + [t] + box[3:])
    rule_regions(rule, rule["left"][k], lo, out)       # x <= threshold goes left
    return rule_regions(rule, rule["right"][k], hi, out)


def rule_panel(ax, H, xs):
    """mf_2, left: Hof's lambda_rule over its two features, the bench's first RULE_BG_N single-source scenes, and the
    example scene. Returns the scene's features, its lambda and each leaf's share of the background scenes."""
    R = H.lambda_rule
    fx, fy = R["features"]
    bg = [eig_features(s[1]) for _, s in zip(range(RULE_BG_N), E.cell_scenes("single", COL))]
    bx, by = np.array([f[fx] for f in bg]), np.array([f[fy] for f in bg])
    fs = eig_features(xs)
    ts = [t for t, f in zip(R["threshold"], R["feature"]) if f == 0]
    xmax = RULE_PAD * max(np.percentile(bx, 99), fs[fx], *ts)
    ymin = 1.0 / xs.shape[0]                            # the dominance's floor: N equal eigenvalues
    regs = rule_regions(R, 0, [0.0, xmax, ymin, 1.0], [])
    lams = sorted({l for _, l in regs})
    for (x0, x1, y0, y1), l in regs:
        j = lams.index(l)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=PAL[j], alpha=0.14, edgecolor=MUTED, lw=0.8))
        narrow = (x1 - x0) < RULE_NARROW * xmax              # a strip too narrow for the label: write it upright
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, rf"$\lambda_0={l:g}$", ha="center", va="center", color=INK, fontsize=9,
                rotation=90 if narrow else 0)
    lam_bg = np.array([predict_lambda_rule(R, f) for f in bg])
    shares = ", ".join(f"{l:g}: {100 * np.mean(lam_bg == l):.0f} %" for l in lams[::-1])
    ax.plot(bx, by, ".", ms=3, color=MUTED, label=rf"single scenes (first {RULE_BG_N})")
    lam = H.lambda_opt(xs)
    ax.plot([fs[fx]], [fs[fy]], "*", ms=15, color=PAL[1], mec=INK, label=rf"this scene: $\lambda_0={lam:g}$")
    ax.set_xlim(0, xmax); ax.set_ylim(ymin, 1.0)
    ax.set_xlabel(r"noise-floor CV $c_\nu$"); ax.set_ylabel(r"dominance $\delta_1$")
    ax.set_title(r"one source: Hof's trained $\lambda$ rule"); ax.legend(loc="lower right", fontsize=8)
    return dict(x=fs[fx], y=fs[fy], lam=lam, shares=shares)


# ---------------------------------------------------------------- 6b. MFOCUSS tuned + ML refine (Task 70)
def lp_grid(dom):
    d = np.load(LP_SWEEP.format(dom=dom))
    return np.asarray(d["lam_grid"], float), np.asarray(d["p_grid"], float)


def logit(v):
    return np.log(v / (1 - v))


def figs_mft(S, P):
    gt, x, snr = P
    Ht = E.LEARNED[DOM]["mft"]                          # the deployed estimator (eval_150.LP_ESTIMATOR)
    kinds = {Ht.lp_estimator.kind: Ht}
    for k in E.LP_KINDS:
        if k not in kinds:
            kinds[k] = E.mfocuss_tuned(DOM, k)
    # mft_1: the scene's features
    f = Ht.scene_features(x)
    R = x @ x.conj().T / x.shape[1]
    R = R / np.max(np.abs(R))
    ev = np.sort(np.abs(np.linalg.eigvalsh(R)))[::-1]
    q = ev / ev.sum()
    assert np.isclose(q[0], f["topEigDominance"]) and np.isclose(np.std(ev[1:], ddof=1) / np.mean(ev[1:]), f["noiseFloorCV"])
    beam = np.sum(np.abs(Ht.Af.conj().T @ x) ** 2, axis=1) / x.shape[1]
    assert np.isclose(beam.max() / beam.mean(), f["peakBeamRatio"])
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))
    i = np.arange(1, len(q) + 1)
    axs[0].bar(i, q, color=PAL[0], width=0.6)
    m_t = q[1:].mean()                                  # c_nu = std / mean of these (the title)
    axs[0].axhline(m_t, xmin=0.25, color=PAL[1], ls="--", lw=1.3, label=r"mean of $i\ge2$")
    axs[0].set_yscale("log"); axs[0].set_xticks(i)
    axs[0].set_xlabel(r"eigenvalue $i$"); axs[0].set_ylabel(r"$\nu_i/\sum_j\nu_j$ (log)")
    axs[0].set_title(rf"$\delta_1={f['topEigDominance']:.2f}$, $c_\nu={f['noiseFloorCV']:.2f}$"); axs[0].legend(loc="upper right", fontsize=8)
    cone(axs[1]); axs[1].plot(Ht.az, beam / beam.mean(), color=PAL[0], lw=1.6, label=r"beam power / mean")
    axs[1].axhline(1.0, color=MUTED, ls=":", lw=1.2, label=r"mean $=1$")
    axs[1].plot([Ht.az[np.argmax(beam)]], [beam.max() / beam.mean()], "o", ms=8, color=PAL[1],
                label=rf"$\beta_{{\mathrm{{pk}}}}={f['peakBeamRatio']:.2f}$")
    truth_lines(axs[1], gt); axs[1].set_xlim(-85, 85)
    axs[1].set_xlabel(r"$\theta_g$ [deg]"); axs[1].set_ylabel(r"beam power / mean"); axs[1].legend(loc="upper right", fontsize=8)
    save(fig, "mft_1", {r"\delta_1": f"{f['topEigDominance']:.2f}", r"c_\nu": f"{f['noiseFloorCV']:.2f}",
                        r"\beta_{\mathrm{pk}}": f"{f['peakBeamRatio']:.2f}", "eigRatio [dB]": f"{f['eigRatio_dB']:.1f}",
                        "logCond": f"{f['logCond']:.1f}", "eigEntropy": f"{f['eigEntropy']:.2f}",
                        "secondEigRatio [dB]": f"{f['secondEigRatio_dB']:.1f}", "SNR": f"{snr:.1f} dB"})
    # mft_2: this scene's GOSPA over the estimators' grid, and what each estimator picks
    lg, pg = lp_grid(DOM)
    K = Ht.max_iters
    G = np.array([[gospa_sets(Ht.mfocuss(x, 2, np.full(K, l), np.full(K, pp)), gt) for pp in pg] for l in lg])
    ix = lambda l: np.interp(np.log10(l), np.log10(lg), np.arange(len(lg)))      # grid index (log lambda, logit p)
    iy = lambda pp: np.interp(logit(pp), logit(pg), np.arange(len(pg)))
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    im = ax.imshow(G.T, origin="lower", cmap="Blues", vmin=0, vmax=max(G.max(), 1e-9), aspect="auto")
    fig.colorbar(im, ax=ax, label=r"GOSPA [deg]")
    ax.set_xticks(range(len(lg))); ax.set_xticklabels([f"{l:g}" for l in lg], rotation=45, fontsize=8)
    ax.set_yticks(range(len(pg))); ax.set_yticklabels([f"{pp:g}" for pp in pg], fontsize=8)
    io_, jo = np.unravel_index(np.argmin(G), G.shape)
    ax.plot(io_, jo, "o", ms=13, mfc="none", mec=PAL[3], mew=2.2, label=rf"best on the grid: {G[io_, jo]:.2f}")
    mf = E.HOF["mfocuss"]; lm, pm = mf.mfocuss_schedules(x, 2)
    gm = gospa_sets(mf.mfocuss(x, 2), gt)
    ax.plot(ix(lm[0]), iy(pm[0]), "X", ms=11, color=PAL[2], mec=INK, label=rf"MFOCUSS's fixed pair: {gm:.2f}")
    picks = {}
    for j, (k, Hk) in enumerate(kinds.items()):
        lk, pk = Hk.mfocuss_schedules(x, 2)
        gk = gospa_sets(Hk.mfocuss(x, 2), gt)
        picks[k] = (lk[0], pk[0], gk)
        dep = r" (deployed)" if Hk is Ht else ""
        ax.plot(ix(lk[0]), iy(pk[0]), "s" if k == "tree" else "D", ms=10, color=PAL[1] if k == "tree" else PAL[4],
                mec=INK, label=rf"{k}{dep}: {gk:.2f}")
    ax.set_xlabel(r"$\lambda$ (log steps)"); ax.set_ylabel(r"$p$ (logit steps)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=8, title=r"GOSPA [deg] at",
              title_fontsize=8, frameon=False)
    l1, p1 = Ht.mfocuss_schedules(S[1], 1)
    save(fig, "mft_2", {**{rf"(\hat\lambda,\hat p)\ {k}": f"{v[0]:.2g}, {v[1]:.2g}" for k, v in picks.items()},
                        **{f"GOSPA {k}": f"{v[2]:.2f}" for k, v in picks.items()},
                        "GOSPA grid best": f"{G[io_, jo]:.2f}", "GOSPA MFOCUSS": f"{gm:.2f}",
                        r"(\hat\lambda,\hat p)\ one source": f"{l1[0]:.2g}, {p1[0]:.2g}",
                        "deployed": Ht.lp_estimator.kind})
    # mft_3..5: MFOCUSS's layers at the deployed pick, its peaks, the refinement
    lam, p = Ht.mfocuss_schedules(x, 2)
    mf_final, mf_spec = mf.mfocuss(x, 2), mf.last_spectrum
    raw, final = mf_layers_fig(Ht, x, gt, lam, p, "mft_3", ref=mf_spec)
    valid = np.abs(Ht.az) <= Ht.cone_deg
    pk, doa = Ht._peaks(final[valid], valid, 2, Ht.min_dist)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ax.plot(Ht.az, np.maximum(final, -160), color=PAL[0], lw=1.6, label=r"last-layer power")
    ax.axhline(Ht.mf_power_th_db, color=PAL[2], ls="-.", lw=1.4, label=r"$-120$ dB floor")
    ax.plot(doa, pk, "o", ms=9, color=PAL[1], label=r"peaks $\to$ MFOCUSS tuned output")
    ax.plot(mf_final, mf_spec[np.searchsorted(mf.az, mf_final)], "s", ms=9, mfc="white", mec=PAL[2], mew=1.8,
            label=r"MFOCUSS output, for comparison")
    truth_lines(ax, gt); ax.set_xlim(gt.min() - 35, gt.max() + 35)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"[dB]"); ax.legend(loc="lower left")
    save(fig, "mft_4", {"raw": ", ".join(tex_deg(t) for t in raw), "MFOCUSS": ", ".join(tex_deg(t) for t in mf_final)})
    refine_fig(x, gt, raw, 2, "mft_5", r"MFOCUSS tuned")
    return raw


# ---------------------------------------------------------------- 6. IAA + ML refine
def figs_iaa(P):
    gt, x, snr = P
    H = E.HOF["iaa"]
    s = bf_spectrum(x, H.Af); G = H.Af.shape[1]
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ax.plot(H.az, np.full(G, 1.0 / G), color=PAL[0], lw=1.6, marker=MK[0], ms=5, markevery=(0, 120), label=rf"$\eta^{{(0)}}_g=1/G$, $G={G}$")
    ax.plot(H.az, s / s.sum(), color=PAL[1], lw=1.3, ls="--", marker=MK[1], ms=5, markevery=(60, 120), label=r"beamscan (scaled), max not at $\pm85^\circ$")
    truth_lines(ax, gt); ax.set_xlim(-85, 85)
    ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel(r"power"); ax.legend(loc="upper left")
    save(fig, "iaa_1", {"G": str(G), "SNR": f"{snr:.1f} dB"})
    old = H.iaa_iters
    curves = {}
    try:
        for k in (1, 2, 5, old):
            H.iaa_iters = k
            raw_k = H.iaa(x, 2)
            curves[k] = (H.last_spectrum.copy(), H.last_iaa_iters)
    finally:
        H.iaa_iters = old
    raw = H.iaa(x, 2); X = H.last_spectrum
    assert np.allclose(X, curves[old][0])
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    for j, (k, (sp, run)) in enumerate(curves.items()):
        ax.plot(H.az, sp - sp.max(), color=PAL[j], lw=1.5, marker=MK[j], markevery=120, ms=6, label=rf"after pass {run}")
    truth_lines(ax, gt); ax.set_xlim(gt.min() - 35, gt.max() + 35); ax.set_ylim(-40, 3)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$\eta_g$ [dB, max $=0$]"); ax.legend(loc="lower left")
    save(fig, "iaa_2", {"passes": str(curves[old][1])})
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ax.plot(H.az, X, color=PAL[0], lw=1.6, marker=MK[0], ms=5, markevery=(0, 120), label=r"IAA $S_{\mathrm{IAA}}(\theta)$ (aligned)")
    ax.plot(H.az, 10 * np.log10(s), color=PAL[1], lw=1.3, ls="--", marker=MK[1], ms=5, markevery=(60, 120), label=r"beamscan $10\log_{10}s$")
    truth_lines(ax, gt); ax.set_xlim(-85, 85)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"[dB]"); ax.legend(loc="lower left")
    save(fig, "iaa_3", {})
    valid = np.abs(H.az) <= H.cone_deg
    pk, doa = H._peaks(X[valid], valid, 2, 0.0)
    Xp = 10 ** (X / 10)
    th = 10 * np.log10(np.min(Xp) + H.power_ratio_min_max_th * (np.max(Xp) - np.min(Xp)))
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ax.plot(H.az, X, color=PAL[0], lw=1.6, label=r"$S_{\mathrm{IAA}}(\theta)$")
    ax.plot(doa, pk, "o", ms=10, mfc="white", mec=PAL[1], mew=1.8, label=r"findpeaks, no min distance")
    ax.axhline(th, color=PAL[2], ls="-.", lw=1.4, label=r"weak-peak threshold")
    ax.plot(raw, X[np.searchsorted(H.az, raw)], "s", ms=8, color=PAL[3], label=r"after one-per-cluster: IAA output")
    truth_lines(ax, gt); ax.set_xlim(*peak_xlim(gt, doa))
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"[dB]"); ax.legend(loc="lower left")
    save(fig, "iaa_4", {"peaks": ", ".join(tex_deg(t) for t in doa), "raw": ", ".join(tex_deg(t) for t in raw)})
    refine_fig(x, gt, raw, 2, "iaa_5", r"IAA")
    return raw


# ---------------------------------------------------------------- 10. DU-MFOCUSS + prior refine
def figs_du(S, P):
    gt, x, snr = P
    du = E.LEARNED[DOM]["du"]
    H = du.hof
    lam0, p0 = H.mfocuss_schedules(x, 2)
    s = bf_spectrum(x, H.Af)
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))
    cone(axs[0]); axs[0].plot(H.az, s / np.sqrt(np.sum(s ** 2)), color=PAL[0], lw=1.6, label=r"$\gamma^{(0)}$")
    truth_lines(axs[0], gt); axs[0].set_xlim(-85, 85); axs[0].set_xlabel(r"$\theta_g$ [deg]")
    axs[0].set_ylabel(r"$\gamma^{(0)}_g$ (unit norm)"); axs[0].legend(**LEG_ABOVE)
    # the schedule: each line named at its end with its value, on whole decades (no legend to cover a line)
    K = len(lam0)
    lines = [(lam0, "-o", PAL[0], r"\lambda^0_k"), (p0, "-s", PAL[1], r"p^0_k")]
    for v, sty, col, sym in lines:
        axs[1].semilogy(np.arange(1, K + 1), v, sty, ms=4, markevery=5, color=col)
    hi = max(lines, key=lambda l: l[0][-1])[3]
    for v, sty, col, sym in lines:
        up = sym == hi
        axs[1].text(END_LABEL_X * K, v[-1] * (END_LABEL_PAD if up else 1 / END_LABEL_PAD),
                    rf"${sym} = {v[-1]:.2g}$", color=INK, ha="right", va="bottom" if up else "top")
    allv = np.concatenate([lam0, p0])
    dec = lambda v: np.round(np.log10(v), 9)       # 3e-4 / 3 must land on 1e-4, not just under it
    axs[1].set_ylim(10.0 ** np.floor(dec(allv.min() / LOG_HEADROOM)), 10.0 ** np.ceil(dec(allv.max() * LOG_HEADROOM)))
    axs[1].set_xlabel(r"layer $k$"); axs[1].set_ylabel(r"$\lambda^0_k,\ p^0_k$ (log)")
    axs[1].set_title(r"MFOCUSS tuned's $(\hat\lambda,\hat p)$ (pair)")
    save(fig, "du_1", {r"\lambda^0": f"{lam0[0]:g}", r"p^0": f"{p0[0]:g}", "SNR": f"{snr:.1f} dB"})
    # DU's schedule: MFOCUSS's own (lambda, p) shifted in log-odds, so both stay inside (0, 1) (bound dotted at 1)
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, FIG_H), sharex=True)
    base = {2: (lam0, p0), 1: H.mfocuss_schedules(S[1], 1)}        # one source: the anchor on the deck's single scene
    out = {}
    for j, M in enumerate((2, 1)):
        d_lam, d_p = du.shifts(M)
        out[M] = (du.bounded(base[M][0], d_lam), du.bounded(base[M][1], d_p))
        lab = "pair" if M == 2 else rf"one source ($\lambda^0={base[1][0][0]:.2g}$)"
        k = np.arange(1, len(d_lam) + 1)
        for a, v, v0 in ((axs[0], out[M][0], base[M][0]), (axs[1], out[M][1], base[M][1])):
            a.semilogy(k, v, "-" + MK[j], ms=5, markevery=5, color=PAL[j], label=lab)
            a.semilogy(k, v0, ":", lw=1.2, color=PAL[j])
    axs[0].set_title(r"$\lambda_k$ (dotted colour: $\lambda^0_k$)"); axs[1].set_title(r"$p_k$ (dotted colour: $p^0_k$)")
    for a in axs:
        a.set_xlabel(r"layer $k$"); a.axhline(1, color=INK, lw=1.0, ls=":"); a.legend(loc="lower left")
        a.text(0.98, 0.97, r"bound 1", transform=a.transAxes, ha="right", va="top", color=INK)
    lam2, p2 = out[2]
    save(fig, "du_2", {r"\lambda_k\ (pair)": f"{lam2.min():.2g} .. {unit_max(lam2.max())}",
                       r"p_k\ (pair)": f"{p2.min():.2g} .. {unit_max(p2.max())}", r"\Delta_{\max}": f"{du.s_max:g}",
                       "basis": f"{du.n_basis} cosines, K = {du.K}"})
    lam, p = du.schedules(x, 2)
    mft = E.LEARNED[DOM]["mft"]                                    # DU's special case: MFOCUSS tuned
    mf_final = mft.mfocuss(x, 2); mf_spec = mft.last_spectrum
    raw, final = mf_layers_fig(H, x, gt, lam, p, "du_3", ref=mf_spec, ref_label=r"MFOCUSS tuned, last layer")
    assert np.allclose(np.sort(raw), np.sort(du(x, 2)))
    valid = np.abs(H.az) <= H.cone_deg
    pk, doa = H._peaks(final[valid], valid, 2, H.min_dist)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H)); cone(ax)
    ax.plot(H.az, np.maximum(final, -160), color=PAL[0], lw=1.6, label=r"DU last-layer power")
    ax.plot(doa, pk, "o", ms=9, color=PAL[1], label=r"peaks $\to$ DU output (raw)")
    ax.plot(mf_final, mf_spec[np.searchsorted(H.az, mf_final)], "s", ms=9, mfc="white", mec=PAL[2], mew=1.8,
            label=r"MFOCUSS tuned output, for comparison")
    truth_lines(ax, gt); ax.set_xlim(gt.min() - 35, gt.max() + 35)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"[dB]"); ax.legend(loc="lower left")
    save(fig, "du_4", {"raw (DU)": ", ".join(tex_deg(t) for t in raw), "MFOCUSS tuned": ", ".join(tex_deg(t) for t in mf_final)})
    ref = refine_fig(x, gt, raw, 2, "du_5", r"DU", drop_edge=False)
    est, ev = E.du_deploy(x, raw, ref, 2)
    # the prior search's cost, as du_deploy builds it
    R = x @ x.conj().T / x.shape[1]; t = float(np.real(np.trace(R)))
    raw_s = np.sort(raw)
    i1 = np.flatnonzero(np.abs(E.MG - raw_s[0]) <= E.DU_PRIOR_WIN_DEG + E.DU_PRIOR_WIN_TOL)
    i2 = np.flatnonzero(np.abs(E.MG - raw_s[1]) <= E.DU_PRIOR_WIN_DEG + E.DU_PRIOR_WIN_TOL)
    a1, a2 = E.MG[i1][:, None], E.MG[i2][None, :]
    Lg = x.size * np.log(np.maximum(t - E.fit_pairs(E.A[:, i1], E.A[:, i2], R), E.DU_PRIOR_POWER_FLOOR * t))
    C = ev["w"] * Lg + (a1 - raw_s[0]) ** 2 + (a2 - raw_s[1]) ** 2
    C = np.where((a1 < a2) & E.apart(a1, a2), C, np.nan)
    C = C - np.nanmin(C)
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    im = ax.imshow(np.minimum(C, 60).T, origin="lower", extent=[a1.min(), a1.max(), a2.min(), a2.max()], cmap="viridis",
                   aspect="auto")
    fig.colorbar(im, ax=ax, label=r"cost $-$ min [deg$^2$], clipped at 60")
    ax.plot(*raw_s, "o", ms=10, mfc="white", mec=INK, mew=1.8, label=r"DU's own $\hat{\boldsymbol\theta}^{\mathrm{raw}}$")
    ax.plot(*np.sort(ref), "s", ms=10, color=PAL[1], mec=INK, label=r"plain ML refine")
    ax.plot(*np.sort(est), "D", ms=10, color=PAL[2], mec=INK, label=r"prior refine: deployed")
    ax.plot(*gt, "*", ms=15, color=PAL[3], mec=INK, label=r"truth")
    ax.set_xlabel(r"$\theta_1$ [deg]"); ax.set_ylabel(r"$\theta_2$ [deg]"); ax.legend(loc="lower right", fontsize=8)
    from deck.doa_scenes import gospa_sets
    save(fig, "du_6", {r"\rho": f"{ev['coh_refined']:.2f}", r"w(\rho)": f"{ev['w']:.0f} deg$^2$",
                       r"\hat{\boldsymbol\theta}": ", ".join(tex_deg(v) for v in np.sort(est)),
                       "GOSPA raw / ML refine / prior": f"{gospa_sets(raw, gt):.2f} / {gospa_sets(ref, gt):.2f} / {gospa_sets(est, gt):.2f}"})
    return raw, ref, est


# ---------------------------------------------------------------- 7. SubspaceNet + ML refine
TWO_SCENS = ("reuse15", "multipath15")             # cells searched for a two-start example (Synth->Synth)
TWO_MIN_APART_DEG = 1.0                            # the two climbs must end at least this far apart to show the choice
TWO_PAD_DEG = 10.0                                 # x-axis margin around every seed, climb and truth


def two_start_fig(name="ssn_6"):
    """Block 'Two-start ML refine' (eval_150.two_start / ssn_refine): the first bench scene in TWO_SCENS where the
    climbs from the network's and from MUSIC's angles end apart and MUSIC's fits better, so the block's choice shows.
    Both climbs, their seeds and the unexplained power of each; the kept one must be the bench's own estimate."""
    m = E.LEARNED[DOM]["mus"]
    tr = np.load(TRACES); ck = COL.replace("→", "-to-")
    for scen in TWO_SCENS:
        dep = tr[f"{scen}__{ck}____est__SubspaceNet-MUSIC"]
        for i, (gt, x, snr) in enumerate(E.cell_scenes(scen, COL, len(dep))):
            raw, mu = E.md_(m, x, 2), E.classic_music(x, 2)
            a = E.ml_refine_count(x, raw, 2, drop_edge=False)
            b = E.ml_refine_count(x, mu, 2, drop_edge=False)
            if len(a) == len(b) == 2 and np.max(np.abs(np.sort(a) - np.sort(b))) > TWO_MIN_APART_DEG and E.resid(x, b) < E.resid(x, a):
                out = E.ssn_refine(x, raw, mu, 2, DOM)
                assert np.allclose(np.sort(out), np.sort(dep[i][np.isfinite(dep[i])])), (scen, i, out, dep[i])
                break
        else:
            continue
        break
    else:
        raise RuntimeError("no two-start scene in " + ", ".join(TWO_SCENS))
    gt = np.sort(np.asarray(gt, float))
    H = E.HOF["ml"]
    s = bf_spectrum(x, H.Af); sd = 10 * np.log10(s / s.max())
    ra, rb = (100 * E.resid(x, v) ** 2 for v in (a, b))           # % of the snapshot power left unexplained
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.plot(H.az, sd, color="#888888", lw=1.2, label=r"$s(\theta)$, beamscan (background)")
    for v, col, mk, lab in ((raw, PAL[0], "v", "SubspaceNet's own angles"), (mu, PAL[1], "s", "MUSIC's angles")):
        ax.plot(np.sort(v), [0.3] * len(v), mk, ms=9, mfc="white", mec=col, mew=1.8, ls="none", label=lab)
    for v, col, mk, lab in ((a, PAL[0], "v", rf"climb from SubspaceNet: {ra:.1f}\,\% unexplained"),
                            (b, PAL[1], "s", rf"climb from MUSIC: {rb:.1f}\,\% unexplained (kept)")):
        ax.plot(np.sort(v), [-1.2] * len(v), mk, ms=9, color=col, ls="none", label=lab)
    truth_lines(ax, gt)
    every = np.concatenate([gt, np.atleast_1d(raw), np.atleast_1d(mu), a, b])      # every seed and climb in view
    ax.set_xlim(max(every.min() - TWO_PAD_DEG, -H.az.max()), min(every.max() + TWO_PAD_DEG, H.az.max())); zoom_y(ax)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$s(\theta)/\max s$ [dB]")
    ax.legend(loc="lower center", ncol=1, fontsize=8)
    save(fig, name, {"scene": f"{scen.replace('reuse', 'reuse ≥').replace('multipath', 'multipath ≥')}°, "
                              f"bench seed {i + 1}, SNR {float(snr):.1f} dB",
                     r"\theta^\ast": ", ".join(tex_deg(t) for t in gt),
                     r"\hat{\boldsymbol\theta}^{\mathrm{SN}}": ", ".join(tex_deg(t) for t in np.sort(raw)),
                     r"\hat{\boldsymbol\theta}^{\mathrm{MU}}": ", ".join(tex_deg(t) for t in np.sort(mu)),
                     "a": ", ".join(tex_deg(t) for t in np.sort(a)), "b": ", ".join(tex_deg(t) for t in np.sort(b)),
                     "ra": f"{ra:.1f}", "rb": f"{rb:.1f}", r"\hat\theta": ", ".join(tex_deg(t) for t in np.sort(out))})
    return np.sort(out)


def figs_subspacenet(P):
    gt, x, snr = P
    m = E.LEARNED[DOM]["mus"]
    X = torch.tensor(x, dtype=torch.complex128, device=E.device)[None]
    with torch.no_grad():
        rms = X.abs().pow(2).mean(dim=(-2, -1), keepdim=True).sqrt()
        Xn = X / torch.where(rms > 0, rms, torch.ones_like(rms))
        lag = m.pre_processing(Xn)                                       # [1, tau, 2N, N]
        h = lag
        for layer in (m.conv1, m.conv2, m.conv3, m.deconv2, m.deconv3):
            h = m.anti_rectifier(layer(h))
        Rx = m.deconv4(m.DropOut(h))
        V = Rx.view(Rx.size(0), Rx.size(2), Rx.size(3)); N = V.shape[-1]
        K = m.norm1(torch.complex(V[:, :N, :], V[:, N:, :]))
        Rz = m.get_learned_covariance(X)
        est = E.md_(m, x, 2)
        spec_z = m.diff_method.music_spectrum[0].cpu().numpy().copy()
        Rbar = (Xn @ Xn.conj().transpose(1, 2)) / Xn.shape[-1]
        Rb = Rbar / torch.diagonal(Rbar, dim1=1, dim2=2).sum(-1).real[:, None, None]
        m.diff_method(Rb.to(torch.complex128), 2)
        spec_r = m.diff_method.music_spectrum[0].cpu().numpy().copy()
    grid = np.rad2deg(m.diff_method.angels.cpu().numpy())
    r = float(m.residual_weight)
    L = lag[0].cpu().numpy(); n = L.shape[1] // 2
    fig, axs = plt.subplots(1, L.shape[0], figsize=(FIG_W, 2.3))
    for i, ax in enumerate(axs):
        ax.imshow(np.abs(L[i, :n] + 1j * L[i, n:]), cmap="viridis"); ax.set_title(rf"$|\mathbf R_{i}|$"); ax.axis("off")
    save(fig, "ssn_1", {r"\tau": str(L.shape[0]), "input": r"$\tau\times2N\times N = 7\times10\times5$"})
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, FIG_H * 0.8))
    Kn = K[0].cpu().numpy()
    for ax, (Z, ttl) in zip(axs, ((np.abs(Kn), r"$|\mathbf C|$ (CNN output, spectral-normalised)"),
                                  (np.angle(Kn), r"$\arg\mathbf C$ [rad]"))):
        im = ax.imshow(Z, cmap="viridis"); ax.set_title(ttl); fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_xticks(range(5)); ax.set_yticks(range(5))
    save(fig, "ssn_2", {r"\lVert\mathbf C\rVert_2": "1"})
    G = Kn.conj().T @ Kn + np.eye(N)
    Rzn = Rz[0].cpu().numpy(); Rbn = Rb[0].cpu().numpy()
    assert np.allclose(Rzn, Rbn + r * G / np.trace(G).real, atol=1e-6), "R_z recomputation"
    fig, axs = plt.subplots(1, 3, figsize=(FIG_W, FIG_H * 0.8))
    for ax, (Z, ttl) in zip(axs, ((Rbn, r"$|\bar{\mathbf R}|/\operatorname{tr}\bar{\mathbf R}$"),
                                  (r * G / np.trace(G).real, rf"$r\,|\mathbf C^H\mathbf C+\mathbf I|/\operatorname{{tr}}(\cdot)$, $r={r:.3f}$"),
                                  (Rzn, r"$|\mathbf R_z|$"))):
        im = ax.imshow(np.abs(Z), cmap="viridis", vmin=0, vmax=np.abs(Rzn).max()); ax.set_title(ttl)
        ax.set_xticks(range(5)); ax.set_yticks(range(5))
    fig.colorbar(im, ax=axs, fraction=0.03)
    ev_b = np.sort(np.linalg.eigvalsh(Rbn))[::-1]; ev_z = np.sort(np.linalg.eigvalsh(Rzn))[::-1]
    save(fig, "ssn_3", {"r": f"{r:.3f}", r"\nu_3/\nu_2\ (\bar R)": f"{ev_b[2] / ev_b[1]:.3f}",
                        r"\nu_3/\nu_2\ (R_z)": f"{ev_z[2] / ev_z[1]:.3f}"})
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.plot(grid, 20 * np.log10(spec_z / spec_z.max()), color=PAL[0], lw=1.6, marker=MK[0], ms=5, markevery=(0, 120), label=r"MUSIC on $\mathbf R_z$ (learned)")
    ax.plot(grid, 20 * np.log10(spec_r / spec_r.max()), color=PAL[1], lw=1.4, ls="--", marker=MK[1], ms=5, markevery=(60, 120), label=r"same readout on $\bar{\mathbf R}$")
    truth_lines(ax, gt); ax.set_xlim(*peak_xlim(gt, est)); ax.set_ylim(-30, 2)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"[dB, max $=0$]"); ax.legend(loc="lower center")
    save(fig, "ssn_4", {"grid": r"0.0625^\circ"})
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    sd = 20 * np.log10(spec_z / spec_z.max())
    ax.plot(grid, sd, color=PAL[0], lw=1.6, label=r"$S_{\mathrm{SN}}(\theta)$")
    for k, t in enumerate(np.sort(est)):
        ax.plot([t], [sd[np.argmin(np.abs(grid - t))]], MK[k], ms=10, color=PAL[1], label=r"two largest peaks $\ge8^\circ$ apart" if k == 0 else None)
    truth_lines(ax, gt); ax.set_xlim(*peak_xlim(gt, est)); ax.set_ylim(-30, 2)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"[dB]"); ax.legend(loc="lower center")
    save(fig, "ssn_5", {"raw": ", ".join(tex_deg(t) for t in np.sort(est))})
    return est


# ---------------------------------------------------------------- 8/9. DoAFormer (+ MAP) and DoAFormer-Lite
def figs_former(P, key, pre):
    gt, x, snr = P
    m = E.LEARNED[DOM][key].eval()
    X = torch.tensor(x, dtype=torch.complex128, device=E.device)[None]
    M = 2
    with torch.no_grad():
        Z = m._tokens(X)
        tok = m.input_norm(m.input_proj(Z)) + m.pos_embed.unsqueeze(0)
        h = tok
        for layer in m.encoder.layers[:-1]:
            h = layer(h)
        att = m.encoder.layers[-1].self_attn(h, h, h, need_weights=True, average_attn_weights=True)[1][0].cpu().numpy()
        memory = m.encoder(tok)
        q = m.query_embed[:M].unsqueeze(0)
        d = q; mus = []
        for layer in m.decoder.layers:
            d = layer(d, memory)
            mus.append(np.rad2deg((torch.tanh(m.angle_head(d).squeeze(-1)) * m.angle_scale)[0].cpu().numpy()))
        m.use_map = False
        mu = E.md_(m, x, M)
        sig = np.rad2deg(m.last_sigma[0].cpu().numpy())
        m.use_map = True
        est = E.md_(m, x, M)
        mu_r = torch.tensor(np.deg2rad(mu), dtype=torch.float64, device=E.device)[None]
        rho = float(m.pair_coherence(X, mu_r)[0])
    assert np.allclose(mus[-1], mu, atol=1e-6)
    n_par = sum(p.numel() for p in m.parameters())
    Zn = Z[0].cpu().numpy()
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    im = ax.imshow(Zn, cmap="RdBu_r", vmin=-np.abs(Zn).max(), vmax=np.abs(Zn).max(), aspect="auto")
    ax.set_yticks(range(13)); ax.set_yticklabels([rf"$\hat{{\mathbf R}}_{{{i + 1},:}}$" for i in range(5)] + [rf"$\mathbf x_{{{t + 1}}}$" for t in range(8)])
    ax.set_xticks(range(10)); ax.set_xticklabels([rf"Re$_{n + 1}$" for n in range(5)] + [rf"Im$_{n + 1}$" for n in range(5)], fontsize=8)
    fig.colorbar(im, ax=ax)
    save(fig, f"{pre}_1", {"tokens": r"13 \times 10", "SNR": f"{snr:.1f} dB"})
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    im = ax.imshow(att, cmap="viridis", aspect="auto")
    lab = [rf"$\hat{{\mathbf R}}_{i + 1}$" for i in range(5)] + [rf"$\mathbf x_{t + 1}$" for t in range(8)]
    ax.set_xticks(range(13)); ax.set_xticklabels(lab, fontsize=7); ax.set_yticks(range(13)); ax.set_yticklabels(lab, fontsize=7)
    ax.set_xlabel(r"key token"); ax.set_ylabel(r"query token"); fig.colorbar(im, ax=ax, label=r"attention weight")
    d_model = int(m.pos_embed.shape[1])
    save(fig, f"{pre}_2", {r"d": str(d_model), "layers": str(len(m.encoder.layers)), "weights": f"{n_par:,}"})
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for li, v in enumerate(mus):
        ax.plot(np.sort(v), [li + 1] * 2, MK[li], ms=9, color=PAL[li], label=rf"after decoder layer {li + 1}")
    ax.errorbar(np.sort(mu), [len(mus) + 1] * 2, xerr=sig[np.argsort(mu)], fmt="o", color=PAL[3], ms=9, capsize=5,
                label=r"$\mu_m\pm\sigma_m$ (final)")
    for t in gt:
        ax.axvline(t, color=INK, ls="--", lw=1.1)
    ax.set_yticks(range(1, len(mus) + 2)); ax.set_ylim(0.3, len(mus) + 1.7)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"stage"); ax.legend(loc="lower right")
    save(fig, f"{pre}_3", {r"\mu": ", ".join(tex_deg(t) for t in np.sort(mu)),
                           r"\sigma": ", ".join(rf"{s:.2f}^\circ" for s in sig[np.argsort(mu)])})
    bi, bc = float(m.map_beta_pair_inc), float(m.map_beta_pair_coh)
    floor = m.map_beta_floor
    rr = np.linspace(0, 1, 101)
    beta = np.exp((1 - rr) * np.log(max(bi, floor)) + rr * np.log(max(bc, floor)))
    b_scene = float(np.exp((1 - rho) * np.log(max(bi, floor)) + rho * np.log(max(bc, floor))))
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.semilogy(rr, beta, color=PAL[0], lw=1.8, label=r"$\beta(\rho)$")
    ax.plot([rho], [b_scene], "o", ms=10, color=PAL[1], label=rf"this scene: $\rho={rho:.2f}$, $\beta={b_scene:.2f}$")
    ax.set_xlabel(r"pair coherence $\rho$"); ax.set_ylabel(r"likelihood weight $\beta$"); ax.legend()
    save(fig, f"{pre}_4", {r"\beta_{\mathrm{inc}}": f"{bi:g}", r"\beta_{\mathrm{coh}}": f"{bc:g}", r"\rho": f"{rho:.2f}",
                           r"\beta": f"{b_scene:.2f}"})
    # the MAP cost in the pair window, map_joint_refine's formula
    grid = np.rad2deg(m.map_grid.cpu().numpy()); A = m.map_A.cpu().numpy()
    R = x @ x.conj().T / x.shape[1]; trR = float(np.real(np.trace(R)))
    win = np.rad2deg(m.map_win); kap = float(m.map_kappa); step = grid[1] - grid[0]
    mus_s = np.sort(mu); sig_s = np.maximum(sig[np.argsort(mu)], step)
    ii = [np.flatnonzero(np.abs(grid - c) <= win + 1e-9) for c in mus_s]
    a1, a2 = A[:, ii[0]], A[:, ii[1]]
    num = E.fit_pairs(a1, a2, R)
    t1, t2 = grid[ii[0]][:, None], grid[ii[1]][None, :]
    prior = (t1 - mus_s[0]) ** 2 / (2 * sig_s[0] ** 2) + (t2 - mus_s[1]) ** 2 / (2 * sig_s[1] ** 2)
    C = b_scene * x.size * np.log(np.maximum(trR - num, 1e-30)) + prior
    ok = (np.abs(t1 - mus_s[0]) <= kap * sig_s[0] + step / 2) & (np.abs(t2 - mus_s[1]) <= kap * sig_s[1] + step / 2) \
        & (np.abs(np.round((t1 - t2) / step)) >= max(1, round(np.rad2deg(m.map_min_gap) / step)))
    C = np.where(ok, C, np.nan); C = C - np.nanmin(C)
    j = np.unravel_index(np.nanargmin(C), C.shape)
    pick = np.array([t1[j[0], 0], t2[0, j[1]]])
    assert np.all(np.abs(np.sort(pick) - np.sort(est)) <= step + 1e-9), (pick, est)     # the code adds a sub-grid offset
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    im = ax.imshow(np.minimum(C, 60).T, origin="lower", extent=[t1.min(), t1.max(), t2.min(), t2.max()], cmap="viridis", aspect="auto")
    fig.colorbar(im, ax=ax, label=r"cost $-$ min, clipped at 60")
    ax.plot(*mus_s, "o", ms=10, mfc="white", mec=INK, mew=1.8, label=r"network $\boldsymbol\mu$")
    ax.plot(*np.sort(est), "D", ms=10, color=PAL[2], mec=INK, label=r"MAP $\hat{\boldsymbol\theta}$")
    if gt[0] >= t1.min() and gt[1] <= t2.max():
        ax.plot(*gt, "*", ms=15, color=PAL[3], mec=INK, label=r"truth")
    ax.set_xlabel(r"$\theta_1$ [deg]"); ax.set_ylabel(r"$\theta_2$ [deg]"); ax.legend(loc="lower right", fontsize=8)
    from deck.doa_scenes import gospa_sets
    save(fig, f"{pre}_5", {r"\hat{\boldsymbol\theta}": ", ".join(tex_deg(t) for t in np.sort(est)), "window": rf"\pm{win:.0f}^\circ",
                           r"\kappa": ("\\infty" if not np.isfinite(kap) else f"{kap:g}"),
                           "GOSPA network / MAP": f"{gospa_sets(mu, gt):.2f} / {gospa_sets(est, gt):.2f}"})
    return mu, est


def main():
    i_s, i_p = pick_scenes()
    S, P = scene("single", i_s), scene("multipath15", i_p)
    meta = {"single": {"cell": f"single|{COL}", "seed": i_s + 1, "snr_db": S[2], "gt": S[0].tolist()},
            "pair": {"cell": f"multipath15|{COL}", "seed": i_p + 1, "snr_db": P[2], "gt": P[0].tolist()}, "dom": DOM}
    print("scenes", meta, flush=True)
    est = {}
    figs_ml(S, P)
    est["ML-2D"] = figs_ml2d(P).tolist()
    est["ML-AP"] = figs_mlap(P).tolist()
    figs_refine(P)
    est["MUSIC raw"] = figs_music(P).tolist()
    est["MFOCUSS raw"] = figs_mfocuss(S, P)[0].tolist()
    est["MFOCUSS tuned raw"] = figs_mft(S, P).tolist()
    est["IAA raw"] = figs_iaa(P).tolist()
    du = figs_du(S, P)
    est["DU raw"], est["DU refined"], est["DU deployed"] = (np.asarray(v).tolist() for v in du)
    if PART == "all":
        est["SubspaceNet raw"] = figs_subspacenet(P).tolist()
        est["SubspaceNet two-start example"] = two_start_fig().tolist()
        est["DoAFormer mu"], est["DoAFormer"] = (np.asarray(v).tolist() for v in figs_former(P, "dfm", "dfm"))
        est["Lite mu"], est["Lite"] = (np.asarray(v).tolist() for v in figs_former(P, "lite", "lite"))
    json.dump({"meta": meta, "estimates": est, "values": VALS}, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("SAVED", OUT, flush=True)


if __name__ == "__main__":
    main()
