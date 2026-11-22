"""DF-error diagnostics: one panel per algorithm, three views of the same ensemble.

Every realization is one SEED. A seed draws a fresh source azimuth, a fresh SNR, and fresh
signals and noise. The carrier is fixed at 150 MHz and is never swept. Three figures per
scenario ask three different questions of that ensemble:

  df_cdf_<scen>.png      CDF of |DF error| -- what does the whole error distribution look like?
  df_az_<scen>.png       average DF error vs SOURCE AZIMUTH -- worse near the cone edge?
  df_snr_<scen>.png      average DF error vs SNR -- driven by the weak-signal seeds?

A single RMS cannot answer any of the three. It collapses the whole ensemble into one number
and hides where the error actually lives: which quantile it comes from, which azimuths, which
SNRs. The CDF in particular is exactly the curve MAP integrates, so it explains the MAP table.

Input is the npz written by deck/eval_150.py, so these are exactly the scenes the table scored.

Usage:  python deck/df_error_plots.py [traces.npz]
"""
import sys
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(r"C:/GitHub/DUNCS/data/simulations/results")
OUTDIR = Path(r"C:/GitHub/DUNCS/data/simulations/Plots")
NPZ = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "eval_150_traces.npz"
# the name each row is shown under (eval_150.ROW_LABEL), from the table of that same run
LABEL = json.loads(NPZ.with_name(NPZ.name.replace("_traces.npz", ".json")).read_text(encoding="utf-8"))["meta"].get("labels", {})

SCENARIOS = ["single", "reuse15", "reuse25", "multipath15", "multipath25"]
COLUMNS = ["Synth-to-Synth", "Synth-to-Sim", "Sim-to-Sim"]
COL_C = {"Synth-to-Synth": "#4C72B0", "Synth-to-Sim": "#DD8452", "Sim-to-Sim": "#55A868"}
# and a marker each, as in MATLAB's plots, so the columns never rest on colour alone (colour-blind readers)
COL_M = {"Synth-to-Synth": "o", "Synth-to-Sim": "s", "Sim-to-Sim": "^"}
CDF_MARKERS = 10                                  # markers spread along each CDF curve
METHODS = ["ML (beamscan)", "ML-2D (joint)", "MUSIC (classical)", "MFOCUSS",
           "IAA", "SubspaceNet-MUSIC", "DoAFormer", "DoAFormer-Lite", "DU-MFOCUSS"]
NCOL = 4
AZ_EDGES = np.arange(-70.0, 70.1, 14.0)        # 10 bins across the front cone
SNR_EDGES = np.arange(6.0, 30.01, 3.0)         # 8 bins across the drawn SNR range
CDF_BUDGET_DEG = 10.0                          # the MAP budget, the GOSPA cutoff and the detection
                                               # cap are all 10 deg; marked on every CDF panel
CDF_XMAX_CAP = 25.0                            # never stretch past this; a miss lands near 90 deg
CDF_XMAX_MIN = 12.0                            # always show the 10 deg marker with room to spare
CDF_PCTL = 95                                  # the x axis follows this percentile of the errors


def per_realization(a):
    """Collapse a stored [scenes, M] error block to one value per seed (mean over Tx sources)."""
    a = np.asarray(a, float)
    return a.mean(axis=1) if a.ndim > 1 else a


def binned(x, y, edges):
    """Mean of y inside each bin of x. Empty bins return NaN, so the line simply breaks."""
    idx = np.digitize(x, edges) - 1
    mid, val = [], []
    for b in range(len(edges) - 1):
        m = idx == b
        mid.append(0.5 * (edges[b] + edges[b + 1]))
        val.append(y[m].mean() if m.any() else np.nan)
    return np.array(mid), np.array(val)


def grid(nplots):
    nrow = int(np.ceil(nplots / NCOL))
    fig, axes = plt.subplots(nrow, NCOL, figsize=(15.0, 3.3 * nrow + 1.0), squeeze=False)
    return fig, axes, nrow


def finish(fig, axes, have, nrow, title, sub, out):
    for j in range(len(have), nrow * NCOL):
        axes[j // NCOL][j % NCOL].axis("off")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.text(0.5, 0.960, sub, ha="center", fontsize=9.5, style="italic", color="#444444")
    fig.tight_layout(rect=[0, 0.06, 1, 0.935])
    fig.savefig(out, dpi=120)
    plt.close(fig)


def ecdf(v):
    """Empirical CDF of v: the sorted values, and the fraction of samples at or below each."""
    v = np.sort(np.asarray(v, float).ravel())
    return v, np.arange(1, v.size + 1) / float(v.size)


def fig_cdf(data, scen, have, out):
    """CDF of |DF error| over EVERY source in EVERY seed -- one panel per algorithm.

    Read it as: "what share of sources did this method place to within x degrees?" The curve that
    climbs fastest and highest is the better method, and the whole distribution is visible rather
    than the single number an RMS would collapse it to.

    This is also the MAP curve. MAP is the area under it between 0 and CDF_BUDGET_DEG, divided by
    that budget, so the MAP table is just this figure integrated. A method whose curve flattens
    below 1.0 before the budget line is one that MISSES: those sources never enter the RMS, but
    they do cost MAP its area and GOSPA a flat c^p.
    """
    fig, axes, nrow = grid(len(have))
    # One shared x limit, so panels can be compared by eye rather than by reading each axis.
    # MEDIAN of the per-curve p95, not the max. One heavy-tailed method -- SPICE at low SNR runs a
    # p95 of ~15 deg where everything else sits near 4 -- would otherwise set the axis for all
    # eight panels and squash every curve into the leftmost fifth of its box.
    tail = [np.percentile(np.abs(np.asarray(data[f"{scen}__{c}__{m}"], float)), CDF_PCTL)
            for m in have for c in COLUMNS if f"{scen}__{c}__{m}" in data]
    xmax = float(np.clip(np.ceil(np.median(tail) if tail else CDF_XMAX_MIN),
                         CDF_XMAX_MIN, CDF_XMAX_CAP))
    nsrc = 0
    for i, m in enumerate(have):
        ax = axes[i // NCOL][i % NCOL]
        p90 = []
        for c in COLUMNS:
            k = f"{scen}__{c}__{m}"
            if k not in data:
                continue
            e = np.abs(np.asarray(data[k], float)).ravel()
            nsrc = max(nsrc, e.size)
            x, y = ecdf(e)
            # Start the step at (0, 0) so the curve reads as a distribution, not a floating line.
            ax.plot(np.concatenate(([0.0], x)), np.concatenate(([0.0], y)),
                    drawstyle="steps-post", lw=1.6, color=COL_C[c], marker=COL_M[c], ms=4.5, mfc="white",
                    markevery=max(1, len(x) // CDF_MARKERS), label=c if i == 0 else None)
            p90.append("%.1f" % np.percentile(e, 90))
        ax.axvline(CDF_BUDGET_DEG, color="#777777", ls="--", lw=0.9)
        ax.axhline(0.9, color="#BBBBBB", ls=":", lw=0.8)
        ax.set_title("%s   p90 %s" % (LABEL.get(m, m), " / ".join(p90)), fontsize=9.5, fontweight="bold")
        ax.set_xlabel("|DF error| [deg]", fontsize=8)
        if i % NCOL == 0:
            ax.set_ylabel("share of sources within x", fontsize=8)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8)
    finish(fig, axes, have, nrow,
           "CDF of |DF error|  -  %s  (all %d sources per curve, 150 MHz)" % (scen, nsrc),
           "y = share of sources placed to within x degrees   |   higher and further left is better   "
           "|   dashed line = the 10\u00b0 budget shared by MAP, GOSPA and the detection cap   |   "
           "MAP is the area under the curve up to that line", out)
    return nsrc


def fig_binned(data, scen, have, key, edges, xlabel, title, sub, out):
    fig, axes, nrow = grid(len(have))
    for i, m in enumerate(have):
        ax = axes[i // NCOL][i % NCOL]
        for c in COLUMNS:
            k = "%s__%s__%s" % (scen, c, m)
            mk = "%s__%s__%s" % (scen, c, key)
            if k not in data or mk not in data:
                continue
            err = np.asarray(data[k], float)
            meta = np.asarray(data[mk], float)
            if key == "__az":
                # one sample per SOURCE, placed at that source's own true azimuth
                x, y = meta.ravel(), err.ravel()
            else:
                # one SNR per seed, shared by every source in that seed
                reps = err.shape[1] if err.ndim > 1 else 1
                x, y = np.repeat(meta, reps), err.ravel()
            n = min(len(x), len(y))
            mid, val = binned(x[:n], y[:n], edges)
            ax.plot(mid, val, lw=1.7, marker=COL_M[c], ms=4, color=COL_C[c],
                    label=c if i == 0 else None)
        ax.set_title(LABEL.get(m, m), fontsize=9.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=8)
        if i % NCOL == 0:
            ax.set_ylabel("mean |DF error| [deg]", fontsize=8)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8)
    finish(fig, axes, have, nrow, title, sub, out)


def main():
    if not NPZ.exists():
        sys.exit("traces not found: %s  (run deck/eval_150.py first)" % NPZ)
    d = np.load(NPZ, allow_pickle=False)
    data = {k: d[k] for k in d.files}
    OUTDIR.mkdir(parents=True, exist_ok=True)
    has_meta = any(k.endswith("____az") for k in data)
    for scen in SCENARIOS:
        have = [m for m in METHODS if any("%s__%s__%s" % (scen, c, m) in data for c in COLUMNS)]
        if not have:
            print("skipped %s: no traces" % scen)
            continue
        n = fig_cdf(data, scen, have, OUTDIR / ("df_cdf_%s.png" % scen))
        print("wrote df_cdf_%s.png  (%d panels, %d sources per curve)" % (scen, len(have), n))
        if not has_meta:
            print("  no azimuth/SNR recorded -- rerun deck/eval_150.py for the binned views")
            continue
        fig_binned(data, scen, have, "__az", AZ_EDGES, "source azimuth [deg]",
                   "Average DF error vs source azimuth  -  %s  (150 MHz)" % scen,
                   "each point averages every source whose true azimuth falls in that bin   |   "
                   "a rise at the edges is the manifold, not the estimator",
                   OUTDIR / ("df_az_%s.png" % scen))
        fig_binned(data, scen, have, "__snr", SNR_EDGES, "per-source SNR [dB]",
                   "Average DF error vs SNR  -  %s  (150 MHz)" % scen,
                   "each point averages every seed whose drawn SNR falls in that bin   |   "
                   "SNR is drawn U(6,30) dB per seed",
                   OUTDIR / ("df_snr_%s.png" % scen))
        print("wrote df_az_%s.png and df_snr_%s.png" % (scen, scen))


if __name__ == "__main__":
    main()
