"""A hard seed (every row ends 6.9 deg or more off a truth), for the implementation deck (2026-11-25).

The user, from the GUI's Seed inspector on multipath >= 25 deg, Sim->Sim, seed 1: "what is |est-peak| column? and why
non of the algos cannot deal with this multipath?", then "update gui and presentation". The scene is the user's pick,
not a rule's. Every number comes from the GUI's own code: seed_server.run_seed (the Seed inspector's rows) and
seed_server.run_refine (the refinement view's "why"). Each row's errors are checked against the bench's stored ones.
  ml_refine_hard_seed_1.png  each row's start (the peak it read) and end (its estimate), the truths and ML-2D's pick
  ml_refine_hard_seed_2.png  (a) the fit over angle pairs: the truths and the end; (b) ML-2D's error on the scene, with
                             the echoes alone and with the receiver noise alone, against the scene's CRB
The user, then: "involve more plots and examples for your explanations for clarity" (2026-11-25). Four examples:
  ml_refine_hard_seed_3.png  |est - peak| read off three rows' own curves: a raw row, a refined row, DoAFormer-Lite
  ml_refine_hard_seed_4.png  one ingredient redrawn 300 times (seed_server.run_ingredients, the GUI's study):
                             (a) ML-2D's error, (b) MUSIC finds two peaks.
                             Seed 1's signal with fresh noise (as drawn, no echoes, more SNR), then fresh noise and a
                             fresh second waveform (rho = 0.9, rho = 0); seed 1's own draw marked
  ml_refine_hard_seed_5.png  (a) MUSIC (Hof raw) on seed 1's own noise draw: as drawn, the replay's one independent
                             waveform, +12 dB; (b) seed 1's noise kept, the second waveform redrawn: two peaks, by rho
  ml_refine_hard_seed_6.png  the cell's 400 seeds: ML-2D's and DoAFormer-Lite's error against the SNR, seed 1 marked

    CUDA_VISIBLE_DEVICES=-1 python deck/ml_refine_hard_seed.py
        -> data/simulations/Plots/impl/ml_refine_hard_seed_{1..6}.png, data/simulations/results/ml_refine_hard_seed.json
"""
import sys, os, json
sys.argv = [sys.argv[0]]                              # seed_server and eval_150 parse their own argv at import
for p in (r"c:/GitHub/DUNCS", r"c:/GitHub/DUNCS/deck", r"c:/GitHub/DUNCS/deck/gui"):
    sys.path.insert(0, p)
os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seed_server as S                               # the GUI's runner: imports deck.eval_150, builds every model
import build_compact_deck as C
from ml_refine_example import TRUTH_COLOR, NEUTRAL, SOURCE_STYLE, MAP_CMAP, RES_LABEL, PCT
from deck.doa_scenes import SNR_DB_RANGE

E = S.E
SCEN, COL, SEED = "multipath25", "Sim-to-Sim", 1      # the user's seed, as the GUI numbers it (1-based)
COL_DECK = "Sim→Sim"
GUI_DATA = r"c:/GitHub/DUNCS/deck/gui/doa_verify_data.json"
PLOTS = r"c:/GitHub/DUNCS/data/simulations/Plots/impl"
FIG = [f"{PLOTS}/ml_refine_hard_seed_{n}.png" for n in (1, 2, 3, 4, 5, 6)]
OUT = r"c:/GitHub/DUNCS/data/simulations/results/ml_refine_hard_seed.json"
# the deck's rows, top to bottom: each raw method above the row that refines it, then the exhaustive fit
ROWS = ["ML (beamscan)", "MUSIC (Hof raw)", "MUSIC (classical)", "MFOCUSS (Hof raw)", "MFOCUSS", "IAA (Hof raw)", "IAA",
        "DU-MFOCUSS (raw)", "DU-MFOCUSS", "SubspaceNet-MUSIC", "DoAFormer", "DoAFormer-Lite", "ML-2D (joint)"]
SCENE_ROW = "ML-2D (joint)"                           # the exhaustive fit: how hard the seed is, in the cell
START_COLOR = "#9A9A9A"                               # a row's start (the peak it read) and its move
MAP_SPAN_DEG = 10.0                                   # the fit map: this far either side of the truth and the end
MAP_LEVELS_PCT = (3.9, 4.0, 4.25, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 10.0)   # its contours [% of tr R]
MAP_LABELLED_PCT = (4.0, 4.5, 5.0)                     # ... and the ones labelled: around the end and the truths
SOURCE_DODGE = 0.12                                   # the error plot: each source this far off its row, up or down
X_PAD_DEG = 4.0                                       # figure 1's angle axis: this far beyond every angle drawn
CURVE_ROWS = ("MUSIC (Hof raw)", "MFOCUSS", "DoAFormer-Lite")   # figure 3: a raw row, a refined row, Lite
CURVE_FLOOR_DB = -30.0                                # ... each curve in dB re its top, down to this
CURVE_PAD_DEG = 10.0                                  # ... this far beyond every angle drawn
CURVE_Y_PAD = 0.08                                    # ... each panel's y range: this share of its span beyond it
NOISE_DRAWS = max(S.INGR_DRAWS)                       # figures 4-5: draws per row (the GUI's larger choice)
GROUP_GAP = 0.6                                       # figure 4: the gap between its row groups [rows]
GROUP_HEAD_DY = 0.6                                   # ... a group's heading this far above its first row [rows]
MUSIC_VARIANTS = (S.NOISE_ROW, S.REPLAY_WAVE, S.SNR_ROW.format(d=max(S.INGR_SNR_STEPS_DB)))   # figure 5a
MUSIC_LINES = (("#4E7A29", "-", "s"), ("#555555", "--", "o"), ("#9C6B00", ":", "D"))   # ... colour, line, peak marker
MUSIC_FLOOR_DB = -20.0                                # ... MUSIC's spectrum, down to this
SNR_BINS = 6                                          # figure 6: SNR_DB_RANGE cut into this many bins (the median line)
CELL_ROWS = ("ML-2D (joint)", "DoAFormer-Lite")       # ... its panels


def stored_errors():
    d = json.load(open(GUI_DATA, encoding="utf-8"))
    return d["errors"][SCEN][COL]


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def fig_rows(gt, seed, why, names):
    """Each row: its start (the peak it read, grey tick), its end (its estimate, the row's marker), the move between,
    and |est - peak| at the right; the truths and ML-2D's pick as vertical lines."""
    n = len(names)
    fig, ax = plt.subplots(figsize=(8.6, 0.36 * n + 1.3))
    angles = list(gt)
    for k, (m, lab) in enumerate(names):
        rec, y = seed["methods"][lab], k
        est = rec["est"]
        peaks = rec.get("peaks") or []
        moves = []
        for j, v in enumerate(est):
            p = peaks[j] if j < len(peaks) else None
            if p is not None and abs(p - v) > 0 and m in E.COUNT_REFINED:     # a refined row: its start, then a move
                ax.annotate("", (v, y), (p, y), arrowprops=dict(arrowstyle="->", color=START_COLOR, lw=1.3,
                                                               shrinkA=0, shrinkB=6))
            if p is not None:
                ax.plot([p], [y], ls="none", marker="|", ms=13, mew=2, color=START_COLOR)
                moves.append(abs(p - v))
            angles += [v] + ([p] if p is not None else [])
        c, shape, filled = C.STYLE[m]
        ax.plot(est, [y] * len(est), ls="none", marker=shape, ms=10, color=c, mfc=c if filled else "white", mec=c,
                mew=1.8)
        added = sum(p is None for p in peaks[:len(est)]) if peaks else 0
        off = moves and max(moves) > 0 and m not in E.COUNT_REFINED           # not a move: the estimate sits off its curve's peak
        txt = ("no spectrum" if not peaks else f"{max(moves):.2f}" + (", off its curve's peak" if off else "") if moves
               else "—") + (" + 1 added" if added == 1 else f" + {added} added" if added else "")
        ax.text(1.01, y, txt, transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=9.5)
    for t in gt:
        ax.axvline(t, color=TRUTH_COLOR, ls="--", lw=1.3)
    for t in why["ml2d"]:
        ax.axvline(t, color=C.STYLE[SCENE_ROW][0], ls=":", lw=1.3)
    ax.text(1.01, -0.9, "|est − peak| [°]", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=9.5,
            fontweight="bold")
    ax.set_yticks(range(n), [lab for _, lab in names], fontsize=10)
    ax.set_ylim(n - 0.4, -1.3)
    ax.set_xlim(min(angles) - X_PAD_DEG, max(angles) + X_PAD_DEG)
    ax.set_xlabel("angle [deg]", fontsize=10.5)
    h = [plt.Line2D([], [], color=TRUTH_COLOR, ls="--", lw=1.3, label="the true angles"),
         plt.Line2D([], [], color=C.STYLE[SCENE_ROW][0], ls=":", lw=1.3, label=r"ML-2D's pick: the best fit to $\hat{R}$"),
         plt.Line2D([], [], color=START_COLOR, ls="none", marker="|", ms=11, mew=2,
                    label="the row's nearest peak; a refined row's start"),
         plt.Line2D([], [], color=START_COLOR, lw=1.3, label="→ a refined row's move to its estimate")]
    ax.legend(handles=h, fontsize=9, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.tick_params(axis="x", labelsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG[0], dpi=C.DPI, bbox_inches="tight")
    plt.close(fig)


def fig_why(x, gt, why, crb):
    """(a) the fit over (angle 1, angle 2) near the truths and the end; (b) ML-2D's error per source on the scene,
    with the echoes alone and with the receiver noise alone, and the scene's CRB."""
    R = x @ x.conj().T / x.shape[1]
    F = E.ml2d_criterion(x)
    trR = float(np.real(np.trace(R)))
    end = why["ml2d"]
    s1 = np.abs(E.MG - (gt[0] + end[0]) / 2) <= abs(gt[0] - end[0]) / 2 + MAP_SPAN_DEG
    s2 = np.abs(E.MG - (gt[1] + end[1]) / 2) <= abs(gt[1] - end[1]) / 2 + MAP_SPAN_DEG
    U = PCT * (1 - F[np.ix_(s1, s2)].T / trR)          # rows: angle 2, columns: angle 1
    g1, g2 = E.MG[s1], E.MG[s2]
    fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1.0, 1.15]})
    lv = [v for v in MAP_LEVELS_PCT if U.min() < v < U.max()]
    cf = ax[0].contourf(g1, g2, np.clip(U, None, max(lv)), levels=[U.min()] + lv, cmap=MAP_CMAP, extend="max")
    cs = ax[0].contour(g1, g2, U, levels=lv, colors="white", linewidths=0.6)
    ax[0].clabel(cs, levels=[v for v in lv if v in MAP_LABELLED_PCT], fmt=lambda v: f"{v:g}%", fontsize=7.5)
    cb = fig.colorbar(cf, ax=ax[0], shrink=0.85)
    cb.set_label(RES_LABEL, fontsize=9.5)
    cb.ax.tick_params(labelsize=8.5)
    mc, mshape, _ = C.STYLE[SCENE_ROW]
    ax[0].plot([end[0]], [end[1]], ls="none", marker=mshape, ms=13, mew=2.4, color=mc,
               label=f"ML-2D's pick, where every ML-refined row ends: {why['eps_ml2d']:.2f}%")
    ax[0].plot([gt[0]], [gt[1]], ls="none", marker="P", ms=13, color=TRUTH_COLOR, mec="white", mew=0.9,
               label=f"the true angles: {why['eps_truth']:.2f}%")
    ax[0].set_xlabel(f"angle 1 [deg] (truth {gt[0]:.1f}°)", fontsize=10)
    ax[0].set_ylabel(f"angle 2 [deg] (truth {gt[1]:.1f}°)", fontsize=10)
    ax[0].set_aspect("equal")
    ax[0].tick_params(labelsize=9)
    ax[0].set_title("The fit: darker = less power unexplained", fontsize=11)
    ax[0].legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    parts = {"the scene": [abs(a - b) for a, b in zip(end, gt)],
             "the echoes alone (no receiver noise)": why["ml2d_parts"]["without the noise"]["errors"],
             "the receiver noise alone (no echoes)": why["ml2d_parts"]["without the echoes"]["errors"]}
    names = list(parts)
    y = np.arange(len(names))
    for si, (col, mk, ls) in enumerate(SOURCE_STYLE):
        ax[1].plot([parts[n][si] for n in names], y + (2 * si - 1) * SOURCE_DODGE, ls="none", marker=mk, ms=10, color=col,
                   label=f"source at {gt[si]:.1f}°")
        ax[1].axvline(crb[si], color=col, ls=ls, lw=1.4, label=f"its CRB in this scene, {crb[si]:.1f}°")
    ax[1].set_yticks(y, [f"ML-2D on {n}" for n in names], fontsize=9.5)
    ax[1].invert_yaxis()
    ax[1].set_xlim(0, max(max(crb), max(max(v) for v in parts.values())) * 1.12)
    ax[1].set_xlabel("error [deg]", fontsize=10)
    ax[1].set_title("ML-2D's error, one ingredient at a time", fontsize=11)
    for s_ in ("top", "right"):
        ax[1].spines[s_].set_visible(False)
    ax[1].grid(axis="x", alpha=0.25, lw=0.6)
    ax[1].tick_params(labelsize=9)
    ax[1].legend(fontsize=8.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.35, -0.16))
    fig.tight_layout(w_pad=3)
    fig.savefig(FIG[1], dpi=C.DPI, bbox_inches="tight")
    plt.close(fig)
    return parts


def deg_list(v):
    return ", ".join(f"{a:.1f}°" for a in v)


def level(grid, spec, a):
    """A curve's level [dB re its top] at angle a, on the display grid; the floor where it has none."""
    v = np.asarray([CURVE_FLOOR_DB if s_ is None else max(s_, CURVE_FLOOR_DB) for s_ in spec], float)
    return float(np.interp(a, grid, v))


def fig_curves(seed, gt, lite, x):
    """|est - peak| on three rows' own curves: a raw row's estimate is its peak; a refined row starts on its method's
    peaks and moves; DoAFormer-Lite's estimate sits off its likelihood's peak (its prior holds it there)."""
    grid = np.asarray(seed["grid"], float)
    fig, axs = plt.subplots(len(CURVE_ROWS), 1, figsize=(9.8, 2.45 * len(CURVE_ROWS) + 0.5), sharex=True)
    recs = {m: seed["methods"][C.shown(m)] for m in CURVE_ROWS}
    angles = list(gt) + [a for r in recs.values() for a in r["est"] + r["peaks"]]
    lo, hi = min(angles) - CURVE_PAD_DEG, max(angles) + CURVE_PAD_DEG
    out = {}
    for ax, m in zip(axs, CURVE_ROWS):
        lab, rec = C.shown(m), recs[m]
        c, shape, filled = C.STYLE[m]
        spec = rec["spec"]
        if m == "DoAFormer-Lite":     # its likelihood spans under 1 dB: the GUI's 0.01 dB display rounding would show
            g_, p_ = S.joint_profile(x, E.A, E.MG)       # as steps, so the same curve unrounded (seed_server.spectra's)
            spec = list(10 * np.log10(np.interp(grid, g_, p_, left=np.nan, right=np.nan) / np.max(p_)))
            spec = [None if not np.isfinite(v) else float(v) for v in spec]
        y = np.asarray([CURVE_FLOOR_DB if v is None else max(v, CURVE_FLOOR_DB) for v in spec], float)
        ax.plot(grid, y, color=c, lw=1.6)
        est, pk = rec["est"], rec["peaks"]
        moves = [abs(p - v) for p, v in zip(pk, est)]
        for p, v in zip(pk, est):
            ax.plot([p], [level(grid, spec, p)], ls="none", marker="|", ms=16, mew=2.2, color=START_COLOR)
            if m in E.COUNT_REFINED and abs(p - v) > 0:
                ax.annotate("", (v, level(grid, spec, v)), (p, level(grid, spec, p)),
                            arrowprops=dict(arrowstyle="->", color=START_COLOR, lw=1.4, shrinkA=2, shrinkB=7))
        if m == "DoAFormer-Lite":                         # the network's own estimate: the prior the MAP step starts from
            nw = lite["network"]                          # larger: it rings the MAP estimate it sits under
            ax.plot(nw, [level(grid, spec, v) for v in nw], ls="none", marker=shape, ms=17, color=c, mfc="white",
                    mec=c, mew=1.8)
        ax.plot(est, [level(grid, spec, v) for v in est], ls="none", marker=shape, ms=10, color=c,
                mfc=c if filled else "white", mec=c, mew=1.8)
        for t in gt:
            ax.axvline(t, color=TRUTH_COLOR, ls="--", lw=1.2)
        k = int(np.argmax(moves))
        if m in E.COUNT_REFINED:
            what = f"starts on its method's peaks; the larger move: {pk[k]:.1f}° → {est[k]:.1f}°"
        elif m == "DoAFormer-Lite":
            what = f"its curve is the ML likelihood; the estimate sits off its peak {pk[k]:.1f}°, at {est[k]:.1f}°"
        else:
            what = "its estimate is the peak it read"
        ax.set_title(f"{lab}: {what}.   |est − peak| = {max(moves):.2f}°", fontsize=10.5, loc="left")
        view = y[(grid >= lo) & (grid <= hi)]                # each curve on its own range: Lite's spans under 1 dB
        span = float(view.max() - view.min())
        ax.set_ylim(view.min() - CURVE_Y_PAD * span, view.max() + CURVE_Y_PAD * span)
        ax.set_ylabel("dB re its top", fontsize=9.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.grid(axis="x", alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=9)
        out[lab] = {"est": est, "peaks": pk, "moves": moves, "y_span_db": span}
    axs[-1].set_xlim(lo, hi)
    axs[-1].set_xlabel("angle [deg]", fontsize=10)
    lc, lshape, _ = C.STYLE["DoAFormer-Lite"]
    h = [plt.Line2D([], [], color=TRUTH_COLOR, ls="--", lw=1.2, label="the true angles"),
         plt.Line2D([], [], color=START_COLOR, ls="none", marker="|", ms=12, mew=2.2,
                    label="the peak each estimate is measured from"),
         plt.Line2D([], [], color=START_COLOR, lw=1.4, label="→ the refinement's move"),
         plt.Line2D([], [], color=lc, ls="none", marker=lshape, ms=9, mfc="white", mec=lc, mew=1.8,
                    label="Lite: the network's own estimate (its prior)")]
    axs[-1].legend(handles=h, fontsize=9, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    fig.tight_layout(h_pad=1.2)
    fig.savefig(FIG[2], dpi=C.DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_draws(study):
    """(a) ML-2D's error per row over its draws, seed 1's own draw marked; (b) how often MUSIC (Hof raw) finds two
    peaks on the same draws. The fresh-noise rows, then the fresh-noise-and-waveform rows."""
    groups = (("noise", "seed 1's signal kept, fresh noise"), ("noise+wave", "fresh noise and a fresh 2nd waveform"))
    ys, labels, heads, y = {}, [], [], 0.0
    for g, head in groups:
        heads.append((y - GROUP_HEAD_DY, head))
        for n, o in study.items():
            if o["group"] == g:
                ys[n] = y
                labels.append((y, n))
                y += 1.0
        y += GROUP_GAP
    fig, ax = plt.subplots(1, 2, figsize=(13.2, 4.9), sharey=True, gridspec_kw={"width_ratios": [1.35, 1.0]})
    mc = C.STYLE[SCENE_ROW][0]
    for n, y_ in ys.items():
        q = study[n]["pct"]
        lo, q1, md, q3, hi = (q[str(k)] for k in S.INGR_PCT)
        ax[0].plot([lo, hi], [y_, y_], color=mc, lw=1.4)
        ax[0].add_patch(plt.Rectangle((q1, y_ - 0.22), q3 - q1, 0.44, facecolor=mc, alpha=0.35, edgecolor=mc, lw=1.2))
        ax[0].plot([md, md], [y_ - 0.22, y_ + 0.22], color=mc, lw=2.6)
        ax[0].text(hi + 0.4, y_ - 0.08, f"median {md:.1f}°", va="center", ha="left", fontsize=9)
        if "seed_rms" in study[n]:
            ax[0].plot([study[n]["seed_rms"]], [y_], ls="none", marker="o", ms=9, mfc="white", mec=NEUTRAL, mew=2)
    a = study["as drawn"]
    mu_c, mu_s, mu_f = C.STYLE["MUSIC (Hof raw)"]
    for n, y_ in ys.items():
        o = study[n]
        v, (c0, c1) = 100 * o["music_two"], (100 * c for c in o["two_ci"])
        ax[1].plot([c0, c1], [y_, y_], color=mu_c, lw=1.4)
        ax[1].plot([v], [y_], ls="none", marker=mu_s, ms=10, mew=2, color=mu_c, mfc=mu_c if mu_f else "white", mec=mu_c)
        ax[1].text(c1 + 2.5, y_, f"{v:.0f}%", va="center", ha="left", fontsize=9.5)
    for a_ in ax:
        for yh, head in heads:
            a_.axhline(yh - GROUP_HEAD_DY, color=NEUTRAL, lw=0.5, alpha=0.4) if yh > 0 else None
    for yh, head in heads:
        ax[0].text(0.0, yh, head, va="center", ha="left", fontsize=9.5, style="italic", color=NEUTRAL)
    ax[0].set_yticks([y_ for y_, _ in labels], [n for _, n in labels], fontsize=10)
    ax[0].set_ylim(y - GROUP_GAP - 0.5, heads[0][0] - 0.5)
    ax[0].set_xlim(0, None)
    ax[0].set_xlabel("ML-2D's error, RMS over the two sources [deg]", fontsize=10)
    ax[0].set_title(f"ML-2D, {NOISE_DRAWS} draws per row", fontsize=11)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=mc, alpha=0.35, edgecolor=mc,
                       label=f"middle half of the draws; line: the {S.INGR_PCT[0]}th to {S.INGR_PCT[-1]}th percentile"),
         plt.Line2D([], [], ls="none", marker="o", ms=8, mfc="white", mec=NEUTRAL, mew=2,
                    label=f"seed 1's own noise draw (as drawn, {a['seed_rms']:.1f}°: "
                          f"{100 * a['below_seed']:.0f} % of the draws do better)")]
    ax[0].legend(handles=h, fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=1)
    ax[1].set_xlim(0, 115)
    ax[1].set_xlabel(f"share of the same draws [%], with its {100 * S.INGR_CI:.0f} % Wilson interval", fontsize=10)
    ax[1].set_title("MUSIC (Hof raw) finds two peaks", fontsize=11)
    for a_ in ax:
        for s_ in ("top", "right"):
            a_.spines[s_].set_visible(False)
        a_.grid(axis="x", alpha=0.25, lw=0.6)
        a_.tick_params(labelsize=9)
    fig.tight_layout(w_pad=3)
    fig.savefig(FIG[3], dpi=C.DPI, bbox_inches="tight")
    plt.close(fig)


def fig_music(study, seed_draw, gt):
    """(a) MUSIC (Hof raw) on seed 1's own noise draw: as drawn, with the replay's one independent waveform, more
    SNR; (b) seed 1's noise kept, the second waveform redrawn many times: how often MUSIC finds two peaks."""
    fig, ax = plt.subplots(1, 2, figsize=(13.4, 3.9), gridspec_kw={"width_ratios": [2.3, 1.0]})
    for name, (c, ls, mk_) in zip(MUSIC_VARIANTS, MUSIC_LINES):
        g, p = np.asarray(seed_draw[name]["grid"], float), np.asarray(seed_draw[name]["db"], float)
        inside = np.abs(g) <= E.FRONT[1]
        db = np.maximum(p - p[inside].max(), MUSIC_FLOOR_DB)
        est = seed_draw[name]["music"]
        extra = f" (its |ρ̂| = {seed_draw[name]['sample_rho']:.2f})" if "sample_rho" in seed_draw[name] else ""
        ax[0].plot(g[inside], db[inside], color=c, ls=ls, lw=1.7,
                   label=f"{name}{extra}: {len(est)} peak{'s' if len(est) > 1 else ''}, {deg_list(est)}")
        ax[0].plot(est, np.interp(est, g, db), ls="none", marker=mk_, ms=9, color=c, mfc="white", mec=c, mew=1.8)
    for t in gt:
        ax[0].axvline(t, color=TRUTH_COLOR, ls="--", lw=1.2)
    ax[0].plot([], [], color=TRUTH_COLOR, ls="--", lw=1.2, label="the true angles")
    ax[0].set_xlim(-E.FRONT[1], E.FRONT[1])
    ax[0].set_ylim(MUSIC_FLOOR_DB - 1, 2)
    ax[0].set_xlabel("angle [deg]", fontsize=10)
    ax[0].set_ylabel("MUSIC, dB re its top", fontsize=10)
    ax[0].set_title("MUSIC (Hof raw) on seed 1's own noise draw, told M = 2", fontsize=11)
    ax[0].legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    names = [n for n, o in study.items() if o["group"] == "wave"]
    mu_c, mu_s, mu_f = C.STYLE["MUSIC (Hof raw)"]
    for y_, n in enumerate(names):
        o = study[n]
        v, (c0, c1) = 100 * o["music_two_many"], (100 * c for c in o["two_ci_many"])
        ax[1].plot([c0, c1], [y_, y_], color=mu_c, lw=1.4)
        ax[1].plot([v], [y_], ls="none", marker=mu_s, ms=10, mew=2, color=mu_c, mfc=mu_c if mu_f else "white", mec=mu_c)
        ax[1].text(c1 + 3, y_, f"{v:.1f}%", va="center", ha="left", fontsize=9.5)
    ax[1].set_yticks(range(len(names)), [n.split(",")[0] for n in names], fontsize=10)
    ax[1].set_ylim(len(names) - 0.4, -0.6)
    ax[1].set_xlim(0, 100)
    ax[1].set_xlabel(f"share [%], {100 * S.INGR_CI:.0f} % Wilson interval", fontsize=10)
    ax[1].set_title(f"Seed 1's noise, {S.INGR_MUSIC_DRAWS} new 2nd waveforms:\nMUSIC finds two peaks", fontsize=11)
    for a_ in ax:
        for s_ in ("top", "right"):
            a_.spines[s_].set_visible(False)
        a_.grid(axis="x", alpha=0.25, lw=0.6)
        a_.tick_params(labelsize=9)
    fig.tight_layout(w_pad=3)
    fig.savefig(FIG[4], dpi=C.DPI, bbox_inches="tight")
    plt.close(fig)


def iaa_peaks():
    """IAA (Hof raw)'s last spectrum (seed 1's, read right after the seed's estimate): its peaks in the cone, in dB
    re its top, and Hof's weak-peak threshold on it (cArray: min + powerRatioMinMaxTh * (max - min), linear power)."""
    h = E.HOF["iaa"]
    g, X = np.asarray(h.last_grid, float), np.asarray(h.last_spectrum, float)
    o = np.argsort(g)
    g, X = g[o], X[o]
    Xp = 10 ** (X / 10)
    th = 10 * np.log10(np.min(Xp) + h.power_ratio_min_max_th * (np.max(Xp) - np.min(Xp)))
    ins = np.abs(g) <= h.cone_deg
    gi, Xi = g[ins], X[ins]
    pk = [k for k in range(1, len(gi) - 1) if Xi[k] >= Xi[k - 1] and Xi[k] >= Xi[k + 1]]
    top = float(X.max())
    return {"peaks": [[float(gi[k]), float(Xi[k] - top)] for k in pk], "weak_th_db": float(th - top)}


def cell_vs_snr(st):
    """Each cell seed's stored error (RMS over its sources) against its SNR, per CELL_ROWS method; seed 1 marked."""
    d = np.load(S.TRACES)
    snr = np.asarray(d[f"{SCEN}__{COL}____snr"], float).ravel()
    edges = np.linspace(*SNR_DB_RANGE, SNR_BINS + 1)
    b = np.clip(np.digitize(snr, edges) - 1, 0, SNR_BINS - 1)
    out = {"snr": snr.tolist(), "edges": edges.tolist(), "snr_below": int(np.sum(snr < snr[SEED - 1]))}
    for m in CELL_ROWS:
        r = np.asarray([rms(v) for v in st[C.shown(m)]])
        out[m] = {"rms": r.tolist(), "below": int(np.sum(r < r[SEED - 1])),
                  "bin_median": [float(np.median(r[b == k])) for k in range(SNR_BINS)],
                  "bin_n": [int(np.sum(b == k)) for k in range(SNR_BINS)]}
        k1 = b[SEED - 1]                                  # seed 1's own SNR bin
        out[m].update(bin_below=int(np.sum((b == k1) & (r < r[SEED - 1]))), bin_n_seed=int(np.sum(b == k1)), bin_seed=int(k1))
    return out


def fig_cell(cell):
    snr = np.asarray(cell["snr"])
    edges = np.asarray(cell["edges"])
    mid = (edges[:-1] + edges[1:]) / 2
    fig, axs = plt.subplots(1, len(CELL_ROWS), figsize=(12.6, 4.2), sharey=True)
    for ax, m in zip(axs, CELL_ROWS):
        c, shape, filled = C.STYLE[m]
        r = np.asarray(cell[m]["rms"])
        ax.plot(snr, r, ls="none", marker=shape, ms=4.5, color=c, alpha=0.45, mfc=c if filled else "none", mec=c)
        ax.plot(mid, cell[m]["bin_median"], color=NEUTRAL, lw=2, marker="o", ms=6, label="the median per bin")
        ax.plot([snr[SEED - 1]], [r[SEED - 1]], ls="none", marker=shape, ms=14, mew=2.4, color=c,
                mfc=c if filled else "white", mec=NEUTRAL if filled else c)
        ax.annotate(f"seed 1: worse than {cell[m]['below']} of {len(r)};\n{cell[m]['bin_below']} of "
                    f"{cell[m]['bin_n_seed']} in its SNR bin", (snr[SEED - 1], r[SEED - 1]),
                    (snr[SEED - 1] + 3, r[SEED - 1] * 2.2), fontsize=9.5,
                    arrowprops=dict(arrowstyle="-", color=NEUTRAL, lw=0.8))
        ax.set_yscale("log")
        ax.set_title(C.shown(m), fontsize=11)
        ax.set_xlabel("the seed's SNR [dB]", fontsize=10)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.grid(alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=9)
        ax.legend(fontsize=9, frameon=False, loc="upper right")
    axs[0].set_ylabel("error, RMS over the two sources [deg]", fontsize=10)
    fig.tight_layout(w_pad=2)
    fig.savefig(FIG[5], dpi=C.DPI, bbox_inches="tight")
    plt.close(fig)


def main():
    i = SEED - 1
    seed = S.run_seed(SCEN, COL, i)
    ref = S.run_refine(SCEN, COL, i)
    iaa = iaa_peaks()                                     # IAA's last spectrum is seed 1's here
    why, gt = ref["why"], ref["gt"]
    st = stored_errors()
    names = [(m, C.shown(m)) for m in ROWS]
    for m, lab in names:                                  # the GUI's ✓ same: the rerun reproduces the bench
        rec = seed["methods"][lab]
        assert np.allclose(sorted(rec["errs"]), sorted(st[lab][i]), atol=S.MATCH_TOL_DEG), (lab, rec["errs"], st[lab][i])
    assert all(t["bench_match"] for t in ref["rows"].values()), "a traced refinement differs from the bench"
    # figure 2 labels ML-2D's pick as where every ML-refined row ends: true on this seed, checked
    assert all(np.allclose(sorted(t["end"]), why["ml2d"]) for t in ref["rows"].values())
    plist = []
    for g_, x, snr_db in E.cell_scenes(SCEN, S.COLS[COL][0], SEED, parts=plist):
        pass
    assert np.allclose(np.sort(g_), gt) and abs(snr_db - ref["snr_db"]) < 1e-9
    fig_rows(gt, seed, why, names)
    parts = fig_why(x, gt, why, why["crb"])
    end_err = parts["the scene"]
    sc = [v for v in st[C.shown(SCENE_ROW)] if v]
    hard = {"rms": rms(st[C.shown(SCENE_ROW)][i]), "n": len(sc)}
    hard["below"] = sum(rms(v) < hard["rms"] for v in sc)
    rows = {}
    for m, lab in names:
        rec = seed["methods"][lab]
        pk = rec.get("peaks") or []
        mv = [abs(p - v) for p, v in zip(pk, rec["est"]) if p is not None]
        rows[lab] = {"est": rec["est"], "errs": rec["errs"], "peaks": pk, "moved": max(mv) if mv else None,
                     "added": sum(p is None for p in pk), "gospa_cell": C.g4(SCEN, COL_DECK, m)}
    ends = {lab + (" (always-refined candidate)" if t.get("deployed") else ""): t["end"] for lab, t in ref["rows"].items()}
    # DoAFormer-Lite: the network's own estimate (its MAP step off), the start its MAP step moves from
    lite = E.LEARNED[S.COLS[COL][1]]["lite"]
    lite.use_map = False
    try:
        mu = np.sort(np.atleast_1d(E.md_(lite, x, len(gt))).astype(float))
    finally:
        lite.use_map = True
    lite_map = np.sort(np.asarray(seed["methods"][C.shown("DoAFormer-Lite")]["est"], float))
    lite_out = {"network": [float(v) for v in mu], "map": [float(v) for v in lite_map],
                "map_move": float(np.max(np.abs(lite_map - mu)))}
    curves = fig_curves(seed, gt, lite_out, x)
    ingr = S.run_ingredients(SCEN, COL, i, draws=NOISE_DRAWS, music_draws=S.INGR_MUSIC_DRAWS)
    study, seed_draw, thr = ingr["rows"], ingr["seed_draw"], ingr["detect_deg"]
    assert np.allclose(ingr["gt"], gt) and ingr["M"] == len(gt)
    fig_draws(study)
    fig_music(study, seed_draw, gt)
    cell = cell_vs_snr(st)
    fig_cell(cell)
    out = {"scenario": SCEN, "column": COL_DECK, "seed": SEED, "truth": gt, "snr_db": ref["snr_db"],
           "n_elements": int(x.shape[0]), "snapshots": int(x.shape[1]), "rows": rows, "refined_ends": ends,
           "ml2d": why["ml2d"], "eps_truth": why["eps_truth"], "eps_ml2d": why["eps_ml2d"], "crb_deg": why["crb"],
           "end_errors": end_err, "crb_ratio": [e / c for e, c in zip(end_err, why["crb"])],
           "echoes_alone": parts["the echoes alone (no receiver noise)"],
           "noise_alone": parts["the receiver noise alone (no echoes)"],
           "coherence": why["coherence"], "echoes": why["echoes"], "hard": hard, "lite": lite_out,
           "cells_rows": {m: C.g4(SCEN, COL_DECK, m) for m in ("ML-2D (joint)", "DU-MFOCUSS", "DoAFormer-Lite")},
           "curves": curves, "detect_deg": thr, "noise_draws": NOISE_DRAWS, "snr_steps_db": list(S.INGR_SNR_STEPS_DB),
           "draw_study": study, "boot_ci": S.INGR_CI, "iaa": iaa,
           "seed_draw": {k: {kk: vv for kk, vv in v.items() if kk not in ("grid", "db")} for k, v in seed_draw.items()},
           "wave_music_draws": S.INGR_MUSIC_DRAWS,
           "cell": cell}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "echoes", "draw_study", "cell")}, ensure_ascii=False))
    for lab, r in rows.items():
        print(f"  {lab:28s} est {r['est']}  peaks {r['peaks']}  moved {r['moved']}  errs {[round(e, 3) for e in r['errs']]}")


if __name__ == "__main__":
    main()
