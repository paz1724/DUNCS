"""The count-aware ML refinement on one bench scene, every step, for the implementation deck (2026-11-23; every
update since 2026-11-24).

The user: "in the presentation explain about ml refine in detail and latex equations" (2026-11-23), then "I need more
explanations about the ml refine, make a more elaborate example with steps" (2026-11-24). The scene is chosen by a rule,
not by its outcome: the first scene of reuse >= 15 deg, Sim->Sim where Hof's MUSIC returns one angle for two sources.
Every update is the bench's own: eval_150.ml_ap_doa(..., log=[...]) with ml_refine_count's arguments, then the cone-edge
rule; the final angles are checked against ml_refine_count and the stored traces. The fit is the criterion's own
residual, the power the angles leave unexplained: eps = tr[P_perp R] / tr R = 1 - J / tr R (J = ml2d_criterion).
Steps: 1 seeds, 2 add a missing source, 3 sweeps (each angle climbs its f_k), 4 stop, 5 checks, 6 report.
  ml_refine_example_1.png  (a) step 1, MUSIC's one peak; (b) step 2, f with the seed projected out, and the beamscan.
  ml_refine_example_2.png  steps 3-4: eps over (angle 1, angle 2) and the path of the updates.
  ml_refine_example_3.png  (a) the end: each angle on its own f_k's lobe top; (b) eps of the start, the end, ML-2D
                           and the true angles.
Also recorded (2026-11-24, after a verifier's review): the updates where a climb stopped below a higher top beyond a
dip; the same refinement jumping to each f_k's global top (local=False); and why the end is not the truths -- ML-2D on
the scene without its echoes, without its noise, and on its direct paths only (make_scene's parts record), and the
scene's CRB (eval_150.crb_scene).

    CUDA_VISIBLE_DEVICES=-1 python deck/ml_refine_example.py
        -> data/simulations/Plots/impl/ml_refine_example_{1,2,3}.png, data/simulations/results/ml_refine_example.json
"""
import sys, os, json
sys.argv = [sys.argv[0], "400"]                       # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS"); sys.path.insert(0, r"c:/GitHub/DUNCS/deck")
os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import deck.eval_150 as E
import build_compact_deck as C
from doa_scenes import gospa_sets, GOSPA_C_DEG, SNR_REF_ELEMENT

SCEN, COL = "reuse15", "Sim→Sim"
RAW, REFINED, ML2D = "MUSIC (Hof raw)", "MUSIC (classical)", "ML-2D (joint)"
PLOTS = r"c:/GitHub/DUNCS/data/simulations/Plots/impl"
FIG = [f"{PLOTS}/ml_refine_example_{n}.png" for n in (1, 2, 3, 4, 5)]
OUT = r"c:/GitHub/DUNCS/data/simulations/results/ml_refine_example.json"
VIEW_PAD_DEG = 25.0                                   # 1-D plots: this far beyond the truths and estimates
MAP_PAD_DEG = 3.0                                     # the map: this far beyond the path and the truths
TRUTH_COLOR = "#2E7D32"
NEUTRAL = "#555555"                                   # curves that belong to no method (MUSIC's spectrum, the beamscan)
F_FLOOR_DB = -2.5                                     # f is drawn in dB re its top, down to this
SPEC_FLOOR_DB = -20.0                                 # MUSIC's spectrum, down to this
MAP_LEVELS_PCT = (4.9, 5.0, 5.25, 5.5, 6.0, 7.0, 8.0, 10.0, 15.0)   # contours of eps [% of tr R]
MAP_CMAP = "Blues_r"                                  # one hue: darker = less power unexplained
PATH_LABELS = 2                                       # the map labels sweep 1 and the sweeps that moved an angle furthest
PCT = 100.0
DOT_PAD = 0.12                                        # the fit dot plot's margins, as a share of the values' span
RES_LABEL = r"power left unexplained, % of tr$\,\hat{R}$"
LABEL_NEAR_DEG = 2.0                                  # a path label this close to the end point moves out of its way
CRAWL_PAD_DEG = 2.5                                   # the crawl figure's view: this far beyond its markers
MDB = 1000.0                                          # mdB per dB: the crawl figure's tops differ by thousandths of a dB
CRAWL_Y_MARGIN, CRAWL_Y_TOP = 1.3, 0.12               # its y-range: the lowest marker or dip x1.3, and 12 % of that above 0
PATH_FLOOR_DB = -25.0                                 # the paths figure: stems start here
SOURCE_STYLE = (("#8A2E5D", "^", "--"), ("#2E7D8C", "D", ":"))   # error dot plot: colour, marker, CRB line style


def profile(R, others):
    """ml_ap_doa's 1-D objective over the ML grid: a^H P R P a / a^H P a, the other angles projected out."""
    P = np.eye(R.shape[0])
    if len(others):
        B = np.stack([E.steer(t) for t in others], axis=1)
        P = P - B @ np.linalg.pinv(B)
    PA = P @ E.A
    return np.real(np.sum(PA.conj() * (R @ PA), axis=0)) / np.maximum(np.real(np.sum(E.A.conj() * PA, axis=0)), 1e-12)


def eps(R, angles):
    """The criterion's residual: the share of tr R that the angles' steering vectors leave unexplained, in %."""
    B = np.stack([E.steer(t) for t in angles], axis=1)
    J = np.real(np.trace(B @ np.linalg.pinv(B) @ R))
    return PCT * (1.0 - J / np.real(np.trace(R)))


def at(f, a):
    return f[np.argmin(np.abs(E.MG - a))]


def db(f):
    return 10 * np.log10(np.maximum(f / np.nanmax(f), 1e-12))


def masked(f, others):
    """f without its samples AT the projected-out angles: there aᴴP⊥a = 0 and f is 0/0 (the code clamps it to 0).
    Beside them f is finite and near its top: a second angle there would add almost as much power."""
    g = np.array(f, float)
    for t in others:
        g[np.isclose(E.MG, t)] = np.nan
    return g


def truth_lines(ax, gt):
    for t in gt:
        ax.axvline(t, color=TRUTH_COLOR, ls="--", lw=1.2)


def fig_start(gt, raw, spec, grid, f0, f_add, added, lo, hi):
    """(a) step 1: MUSIC's spectrum, its one peak = the seed; (b) step 2: f with the seed projected out."""
    c, shape, _ = C.STYLE[REFINED]
    rc, rshape, _ = C.STYLE[RAW]
    view = (E.MG >= lo) & (E.MG <= hi)
    fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.3))
    gv = (grid >= lo) & (grid <= hi)
    sdb = spec - spec[gv].max()                       # HofDOA keeps MUSIC's spectrum in dB already
    ax[0].plot(grid[gv], sdb[gv], color=NEUTRAL, lw=1.4, label="MUSIC spectrum (Hof's)")
    ax[0].plot(raw, np.interp(raw, grid, sdb), ls="none", marker=rshape, ms=11, mfc="white", mec=rc, mew=2,
               label=f"its one peak: the seed, {raw[0]:.1f}°")
    ax[0].set_ylim(SPEC_FLOOR_DB, 1.5)
    ax[0].set_ylabel("dB re its top", fontsize=10)
    ax[0].set_title("① Seed: told M = 2, MUSIC finds one peak", fontsize=11)
    ax[1].plot(E.MG[view], db(f0)[view], color=NEUTRAL, lw=1.2, ls=":", label="nothing projected out (the beamscan)")
    fa = masked(f_add, raw)
    ax[1].plot(E.MG[view], db(fa)[view], color=c, lw=1.6, label=f"f: the seed {raw[0]:.1f}° projected out")
    band = E.ML_MIN_PEAK_SEP_DEG
    ax[1].axvspan(raw[0] - band, raw[0] + band, color="#DDDDDD", alpha=0.7, lw=0,
                  label=f"within {band:g}° of the seed: the same source, excluded")
    ax[1].plot([added], [at(db(fa), added)], ls="none", marker=shape, ms=11, color=c, mfc=c, mec=c,
               label=f"f's top apart from it: added, {added:.1f}°")
    ax[1].set_ylim(F_FLOOR_DB, 0.45)
    ax[1].set_ylabel("dB re its top", fontsize=10)
    ax[1].set_title("② Add: project the seed out; f's top apart from it is the added angle", fontsize=11)
    for a in ax:
        truth_lines(a, gt)
        a.plot([], [], color=TRUTH_COLOR, ls="--", lw=1.2, label="the true angles")
        a.set_xlim(lo, hi)
        a.set_xlabel("angle [deg]", fontsize=10)
        C.style_ax(a)
        a.legend(fontsize=8.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout(w_pad=3)
    fig.savefig(FIG[0], dpi=C.DPI, bbox_inches="tight")
    plt.close(fig)


def fig_map(x, gt_pair, states, ml2d_pair, R):
    """Steps 3-4 on the criterion's map: eps over (angle 1, angle 2), the path of the updates, the truth and ML-2D.
    states: (label, angle 1, angle 2) after the start and after every update."""
    F = E.ml2d_criterion(x)
    trR = np.real(np.trace(R))
    p1 = [s[1] for s in states] + [gt_pair[0], ml2d_pair[0]]
    p2 = [s[2] for s in states] + [gt_pair[1], ml2d_pair[1]]
    s1 = (E.MG >= min(p1) - MAP_PAD_DEG) & (E.MG <= max(p1) + MAP_PAD_DEG)
    s2 = (E.MG >= min(p2) - MAP_PAD_DEG) & (E.MG <= max(p2) + MAP_PAD_DEG)
    U = PCT * (1 - F[np.ix_(s1, s2)].T / trR)        # rows: angle 2, columns: angle 1
    g1, g2 = E.MG[s1], E.MG[s2]
    c, shape, _ = C.STYLE[REFINED]
    rc, rshape, _ = C.STYLE[RAW]
    mc, mshape, _ = C.STYLE[ML2D]
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    lv = [v for v in MAP_LEVELS_PCT if U.min() < v < U.max()]
    cf = ax.contourf(g1, g2, np.clip(U, None, max(lv)), levels=[U.min()] + lv, cmap=MAP_CMAP, extend="max")
    cs = ax.contour(g1, g2, U, levels=lv, colors="white", linewidths=0.6)
    ax.clabel(cs, fmt=lambda v: f"{v:g}%", fontsize=7.5)
    cb = fig.colorbar(cf, ax=ax, shrink=0.85)
    cb.set_label(RES_LABEL, fontsize=9.5)
    cb.ax.tick_params(labelsize=8.5)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    a1, a2 = [s[1] for s in states], [s[2] for s in states]
    ax.plot(a1, a2, color=c, lw=1.6, marker=".", ms=6, label="each update: one angle moves")
    ax.plot(a1[:1], a2[:1], ls="none", marker=rshape, ms=11, mfc="white", mec=rc, mew=2,
            label="start: the seed and the added angle")
    ax.plot(a1[-1:], a2[-1:], ls="none", marker=shape, ms=11, color=c, label="end: the refined pair")
    ax.plot([ml2d_pair[0]], [ml2d_pair[1]], ls="none", marker=mshape, ms=13, mew=2.2, color=mc,
            label="ML-2D: the exhaustive search")
    ax.plot([gt_pair[0]], [gt_pair[1]], ls="none", marker="P", ms=12, color=TRUTH_COLOR, mec="white", mew=0.8,
            label="the true angles")
    end = states[-1][1:]
    for n, (lab, u, v) in enumerate(states):
        if not lab:
            continue
        if n == 0:
            off, ha = (-12, 8), "right"                  # start: up and left, away from the path
        elif n == len(states) - 1:
            off, ha = (10, -18), "left"                  # end: below and right
        elif np.hypot(u - end[0], v - end[1]) < LABEL_NEAR_DEG:
            off, ha = (-8, -16), "right"                 # next to the end: below and left, clear of its label
        else:
            off, ha = (8, 4), "left"
        ax.annotate(lab, (u, v), xytext=off, textcoords="offset points", ha=ha, fontsize=9, color="white",
                    fontweight="bold")
    ax.set_xlabel("angle 1: the seed's [deg]", fontsize=10)
    ax.set_ylabel("angle 2: the added one's [deg]", fontsize=10)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=9)
    ax.legend(fontsize=8.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.55, -0.11))
    fig.tight_layout()
    fig.savefig(FIG[1], dpi=C.DPI, bbox_inches="tight")
    plt.close(fig)


def fig_end(gt, fin, f_end, bars, lo, hi):
    """(a) the end: each angle's own f_k, the other projected out; (b) eps at each stage."""
    c, shape, _ = C.STYLE[REFINED]
    view = (E.MG >= lo) & (E.MG <= hi)
    fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.1), gridspec_kw={"width_ratios": [1.15, 1]})
    for m, (ls, mk) in enumerate((("-", shape), ("-.", "o"))):
        fm = db(masked(f_end[m], [fin[1 - m]]))
        ax[0].plot(E.MG[view], fm[view], color=c, lw=1.5, ls=ls)
        ax[0].plot([fin[m]], [at(fm, fin[m])], ls="none", marker=mk, ms=10, color=c, mfc=c, mec=c)
        ax[0].plot([], [], color=c, lw=1.5, ls=ls, marker=mk, ms=8,      # legend: the curve and its top's marker
                   label=f"f for angle {m + 1} (angle {2 - m} projected out); its top")
        ax[0].annotate(f"{fin[m]:.1f}°", (fin[m], at(fm, fin[m])), xytext=(0, 9), textcoords="offset points",
                       ha="center", fontsize=9)
    truth_lines(ax[0], gt)
    ax[0].plot([], [], color=TRUTH_COLOR, ls="--", lw=1.2, label="the true angles")
    ax[0].set_xlim(lo, hi)
    ax[0].set_ylim(F_FLOOR_DB, 0.6)
    ax[0].set_xlabel("angle [deg]", fontsize=10)
    ax[0].set_ylabel("dB re its top", fontsize=10)
    ax[0].set_title("The end: each angle sits on its own lobe's top", fontsize=11)
    ax[0].legend(fontsize=8.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    C.style_ax(ax[0])
    # a dot plot, not bars: the four values differ by tenths of a percent, so the axis does not start at zero
    y = np.arange(len(bars))
    vals = [v for _, v, _ in bars]
    for k, (lab, v, (col, shp, filled)) in enumerate(bars):
        ax[1].plot([v], [k], ls="none", marker=shp, ms=11, color=col, mfc=col if filled else "white", mec=col, mew=2)
        ax[1].annotate(f"{v:.2f}%", (v, k), xytext=(10, 0), textcoords="offset points", va="center", fontsize=9.5)
    ax[1].set_yticks(y, [lab for lab, _, _ in bars], fontsize=9.5)
    ax[1].invert_yaxis()
    span = max(vals) - min(vals)
    ax[1].set_xlim(min(vals) - DOT_PAD * span, max(vals) + 2 * DOT_PAD * span)
    ax[1].set_ylim(len(bars) - 0.5, -0.5)
    ax[1].set_xlabel(RES_LABEL + " (lower: a better fit)", fontsize=10)
    ax[1].set_title("How well each pair of angles fits the data", fontsize=11)
    for s in ("top", "right"):
        ax[1].spines[s].set_visible(False)
    ax[1].grid(axis="x", alpha=0.25, lw=0.6)
    ax[1].tick_params(labelsize=9)
    fig.tight_layout(w_pad=3)
    fig.savefig(FIG[2], dpi=C.DPI, bbox_inches="tight")
    plt.close(fig)


def fig_crawl(log, dips):
    """Why sweeps crawl: angle k's f in the sweep before the first dip, a dip sweep, and the sweep after the last one.
    In mdB re the window's top: the tops differ by thousandths of a dB."""
    k = dips[0]["angle"] - 1
    have = sorted({l["sweep"] for l in log if l["step"] == "sweep" and l["k"] == k})
    want = [dips[0]["sweep"] - 1, dips[len(dips) // 2]["sweep"], dips[-1]["sweep"] + 1]
    pick_s = list(dict.fromkeys(min(have, key=lambda h: abs(h - w)) for w in want))   # a dip on the first or last
                                                                                     # sweep: the nearest one logged
    ent = {l["sweep"]: l for l in log if l["step"] == "sweep" and l["k"] == k and l["sweep"] in pick_s}
    span = [a for s in pick_s for a in (ent[s]["frm"], ent[s]["to"])] + [d["higher_top"] for d in dips]
    view = (E.MG >= min(span) - CRAWL_PAD_DEG) & (E.MG <= max(span) + CRAWL_PAD_DEG)
    c, shape, _ = C.STYLE[REFINED]
    fig, axes = plt.subplots(1, len(pick_s), figsize=(12.6, 3.6), sharey=True, squeeze=False)
    axes = axes[0]
    lows = []
    for ax, s in zip(axes, pick_s):
        l = ent[s]
        f = masked(l["f"], l["others"])
        m = MDB * 10 * np.log10(f / np.nanmax(f[view]))
        ok = np.all([E.apart(E.MG, t) for t in l["others"]], axis=0)
        tops = [j for j in E.peaks(np.nan_to_num(f, nan=-np.inf)) if view[j] and ok[j]]
        ax.plot(E.MG[view], m[view], color=c, lw=1.6)
        ax.plot([l["frm"]], [at(m, l["frm"])], ls="none", marker="o", ms=9, mfc="white", mec=NEUTRAL, mew=1.8,
                label="where the angle starts this update")
        for j in tops:
            if not np.isclose(E.MG[j], l["to"]):
                ax.plot([E.MG[j]], [m[j]], ls="none", marker="D", ms=9, mfc="white", mec=c, mew=1.8,
                        label="another top: a climb does not reach it")
        ax.plot([l["to"]], [at(m, l["to"])], ls="none", marker=shape, ms=10, color=c, label="where the climb stops")
        ax.annotate("", (l["to"], at(m, l["to"])), (l["frm"], at(m, l["frm"])),
                    arrowprops=dict(arrowstyle="->", color=NEUTRAL, lw=1.2))
        best = max(tops, key=lambda j: m[j])
        verdict = ("the climb reaches the highest top" if np.isclose(E.MG[best], l["to"])
                   else "a higher top lies past a dip")
        ax.set_title(f"sweep {s}: angle {2 - k} held at {l['others'][0]:.1f}°\n{verdict}", fontsize=10.5)
        ax.set_xlabel(f"angle {k + 1} [deg]", fontsize=10)
        C.style_ax(ax)
        lows += [at(m, l["frm"])] + [float(np.nanmin(m[view][(E.MG[view] >= min(l["to"], E.MG[j])) &
                                                             (E.MG[view] <= max(l["to"], E.MG[j]))]))
                                    for j in tops]
    lo_y = CRAWL_Y_MARGIN * min(lows)
    axes[0].set_ylim(lo_y, -CRAWL_Y_TOP * lo_y)
    axes[0].set_ylabel("f [mdB re its top in view]", fontsize=10)
    h, lab = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh); lab.append(ll)
    fig.legend(h, lab, fontsize=9, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(w_pad=2)
    fig.savefig(FIG[3], dpi=C.DPI, bbox_inches="tight")
    plt.close(fig)
    return pick_s


def fig_truths(gt, direct_db, echoes, ml2d_parts, crb):
    """Why the end is not the truths: (a) the scene's paths, direct and echoes, as received at the reference element
    in dB re the strongest direct path; (b) ML-2D's error per source with each ingredient left out, and the scene's
    CRB for scale."""
    fig, ax = plt.subplots(1, 2, figsize=(12.6, 3.9), gridspec_kw={"width_ratios": [1.05, 1]})
    d_db = np.asarray(direct_db)
    ax[0].vlines(gt, PATH_FLOOR_DB, d_db, color=TRUTH_COLOR, lw=2)
    ax[0].plot(gt, d_db, ls="none", marker="P", ms=11, color=TRUTH_COLOR, mec="white", mew=0.8,
               label="direct paths: the true angles")
    ea = [e["angle"] for e in echoes]
    e_db = [e["rx_db_ref"] for e in echoes]
    ax[0].vlines(ea, PATH_FLOOR_DB, e_db, color=NEUTRAL, lw=1.4)
    ax[0].plot(ea, e_db, ls="none", marker="v", ms=9, color=NEUTRAL, label="echoes: not in the model")
    ax[0].set_xlim(-E.CONE_EDGE_DEG, E.CONE_EDGE_DEG)
    ax[0].set_ylim(PATH_FLOOR_DB, 3)
    ax[0].set_xlabel("angle [deg]", fontsize=10)
    ax[0].set_ylabel("received at the reference element\n[dB re the strongest path]", fontsize=10)
    ax[0].set_title("The scene's paths: two sources and their echoes", fontsize=11)
    ax[0].legend(fontsize=9, frameon=False, loc="upper right")
    C.style_ax(ax[0])
    names = list(ml2d_parts)
    y = np.arange(len(names))
    for si, (col, mk, ls) in enumerate(SOURCE_STYLE):
        ev = [ml2d_parts[n]["errors"][si] for n in names]
        ax[1].plot(ev, y, ls="none", marker=mk, ms=10, color=col, label=f"source at {gt[si]:.1f}°")
        ax[1].axvline(crb[si], color=col, ls=ls, lw=1.4, label=f"its CRB in this scene, {crb[si]:.1f}°")
    ax[1].set_yticks(y, [f"ML-2D, {n}" for n in names], fontsize=9.5)
    ax[1].invert_yaxis()
    ax[1].set_xlim(0, max(max(crb), max(max(v["errors"]) for v in ml2d_parts.values())) * 1.15)
    ax[1].set_xlabel("error [deg]", fontsize=10)
    ax[1].set_title("ML-2D's error with each ingredient left out", fontsize=11)
    for s_ in ("top", "right"):
        ax[1].spines[s_].set_visible(False)
    ax[1].grid(axis="x", alpha=0.25, lw=0.6)
    ax[1].tick_params(labelsize=9)
    ax[1].legend(fontsize=8.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.4, -0.16))
    fig.tight_layout(w_pad=3)
    fig.savefig(FIG[4], dpi=C.DPI, bbox_inches="tight")
    plt.close(fig)


def main():
    tr = np.load("data/simulations/results/eval_150_traces.npz")
    k = f"{SCEN}__{COL.replace('→', '-to-')}____"
    raw_tr = tr[k + "est__" + RAW]
    i = int(next(j for j in range(len(raw_tr)) if np.isfinite(raw_tr[j]).sum() < 2))
    plist = []                                                        # each scene's ingredients (make_scene parts)
    gt, x, snr = next(sc for j, sc in enumerate(E.cell_scenes(SCEN, COL, parts=plist)) if j == i)   # one by one
    parts = plist[i]
    gt = np.asarray(gt, float)
    M = len(gt)
    raw = np.sort(np.atleast_1d(E.classic_music(x, M)).astype(float))
    spec, grid = E.HOF["music"].last_spectrum, E.HOF["music"].last_grid
    assert np.allclose(raw, raw_tr[i][np.isfinite(raw_tr[i])]), "MUSIC's rerun differs from the bench"

    # the refinement, every update logged: ml_refine_count's own arguments
    log = []
    est = E.ml_ap_doa(x, M, seeds=raw, local=True, interior=E.REFINE_INTERIOR, monotone=E.REFINE_MONOTONE,
                      order=True, log=log)
    kept = E.drop_cone_edge(est, M) if E.REFINE_DROP_EDGE else est
    fin = np.sort(kept)
    assert np.allclose(fin, np.sort(E.ml_refine_count(x, raw, M))), "the logged run differs from ml_refine_count"
    assert np.allclose(fin, tr[k + "est__" + REFINED][i]), "the refinement's rerun differs from the bench"
    R = (x @ x.conj().T) / x.shape[1]

    # replay the log: the angles after every update, how each moved, and the fit
    th, updates = list(raw), []
    for n, l in enumerate(log, 1):
        if l["step"] == "add":
            th.append(l["to"])
            how = "added: f's top apart from the others"
        else:
            j0 = int(np.argmin(np.abs(E.MG - l["frm"])))
            top = float(E.MG[E.climb(l["f"], j0)])
            how = "climb" if np.isclose(top, l["to"]) else f"spacing jump (its lobe top {top:.1f}° is too close)"
            th[l["k"]] = l["to"]
        updates.append(dict(n=n, step=l["step"], sweep=l["sweep"], angle=l["k"] + 1, frm=l["frm"], to=l["to"],
                            how=how, angles=list(th), eps_pct=eps(R, th)))
    assert np.allclose(np.asarray(th), est), "the replayed log differs from the refinement's output"
    n_sweeps = max(u["sweep"] for u in updates)
    sweeps = []
    for s in range(n_sweeps + 1):
        us = [u for u in updates if u["sweep"] == s]
        a = us[-1]["angles"]
        sweeps.append(dict(sweep=s, angle1=a[0], angle2=a[1], spacing=abs(a[0] - a[1]), centre=(a[0] + a[1]) / 2,
                           eps_pct=us[-1]["eps_pct"],
                           moved=max((abs(u["to"] - u["frm"]) for u in us if u["frm"] is not None), default=None)))
    assert all(b["eps_pct"] <= a["eps_pct"] + 1e-12 for a, b in zip(updates, updates[1:])), "an update lowered the fit"

    # where a climb stopped on its own top while a higher top lay beyond a dip (the local rule's price)
    dips = []
    for l in log:
        if l["step"] != "sweep":
            continue
        p = l["f"]
        ok = np.all([E.apart(E.MG, t) for t in l["others"]], axis=0)
        jc = E.climb(p, int(np.argmin(np.abs(E.MG - l["frm"]))))
        jt = int(np.flatnonzero(ok)[np.argmax(p[ok])])
        if jt != jc and p[jt] > p[jc]:
            lo_, hi_ = sorted((jc, jt))
            drawn = ~np.any([np.isclose(E.MG, o) for o in l["others"]], axis=0)   # not AT a held angle (0/0 there)
            dips.append(dict(sweep=l["sweep"], angle=l["k"] + 1, climb_top=float(E.MG[jc]), higher_top=float(E.MG[jt]),
                             higher_by_db=float(10 * np.log10(p[jt] / p[jc])),
                             dip_db=float(10 * np.log10(p[lo_:hi_ + 1][drawn[lo_:hi_ + 1]].min() / p[jc]))))
    # the same refinement with each update jumping to f_k's global top apart from the others (local=False)
    log_g = []
    est_g = E.ml_ap_doa(x, M, seeds=raw, local=False, interior=E.REFINE_INTERIOR, monotone=E.REFINE_MONOTONE,
                        order=True, log=log_g)
    sw_g = [l for l in log_g if l["step"] == "sweep"]
    moved_g = [s for s in range(1, max(l["sweep"] for l in sw_g) + 1)
               if max(abs(l["to"] - l["frm"]) for l in sw_g if l["sweep"] == s) >= E.AP_TOL_DEG]
    global_top = dict(pair=np.sort(est_g).tolist(), same_pair=bool(np.allclose(np.sort(est_g), np.sort(est))),
                      last_move_sweep=moved_g[-1] if moved_g else 0, n_sweeps=max(l["sweep"] for l in sw_g))

    # why the end is not the truths: the scene's ingredients (make_scene parts), each left out in turn
    pr = parts
    variants = {"as on the bench": x,
                "without the echoes": pr["direct"] * pr["gain"] * pr["phase"] + pr["noise"],
                "without the noise": (pr["direct"] + pr["echo"]) * pr["gain"] * pr["phase"],
                "direct paths only": pr["direct"] * pr["gain"] * pr["phase"]}
    assert np.allclose(variants["without the noise"] + pr["noise"], x), "the scene's record does not rebuild x"
    ml2d_parts = {}
    for name, xv in variants.items():
        pv = np.sort(E.ml2d_doa(xv, M))
        ml2d_parts[name] = dict(pair=pv.tolist(), errors=np.abs(pv - np.sort(gt)).tolist())
    # each path's power as RECEIVED at the reference element (the bench's SNR convention), in dB re the strongest
    # direct path: a direct path's steering is scaled to |a_ref| = 1; an echo's by its source's |a_ref|, so the
    # recorded pattern's gain at the echo's angle enters (make_scene)
    pmax = float(np.max(pr["powers"]))
    g_ref = lambda a: float(np.abs(np.asarray(E.steer(a))[SNR_REF_ELEMENT]) ** 2)
    echoes = [dict(source=float(gt[si]), angle=float(a), amplitude=g,
                   set_db=float(20 * np.log10(g) - 10 * np.log10(pmax)),
                   rx_db_ref=float(10 * np.log10(g ** 2 * g_ref(a) / g_ref(gt[si]) / pmax)))
              for si, a, g in pr["echoes"]]
    direct_db = [float(10 * np.log10(v / pmax)) for v in pr["powers"]]
    crb = [float(v) for v in E.crb_scene(x, gt, M)]

    # the pairings: angle 1 is the seed's, angle 2 the added one's; each truth goes with the nearer final angle
    a_end = np.asarray(updates[-1]["angles"])
    gt_pair = [float(gt[np.argmin(np.abs(gt - a))]) for a in a_end]
    assert len(set(gt_pair)) == M, "the two final angles pair with one truth"
    ml2d = np.sort(E.ml2d_doa(x, M))
    ml2d_pair = [float(ml2d[np.argmin(np.abs(ml2d - a))]) for a in a_end]
    added = float(log[0]["to"])
    f0 = profile(R, [])
    f_add = log[0]["f"]
    last = [l for l in log if l["sweep"] == n_sweeps]
    f_end = [last[m]["f"] for m in range(M)]            # the last sweep's objectives: nothing moved in it

    lo = min(list(gt) + list(fin) + list(raw)) - VIEW_PAD_DEG
    hi = max(list(gt) + list(fin) + list(raw)) + VIEW_PAD_DEG
    fig_start(gt, raw, spec, grid, f0, f_add, added, lo, hi)
    moving = [s["sweep"] for s in sweeps[1:] if s["moved"] >= E.AP_TOL_DEG]
    stop = "no move" if sweeps[-1]["moved"] < E.AP_TOL_DEG else f"the {E.AP_MAX_ITER}-sweep cap"
    big = sorted(moving, key=lambda s: -sweeps[s]["moved"])[:PATH_LABELS]
    labels = {0: "start"}
    for s in sorted({moving[0], *big}):                 # the first sweep, and the ones that moved an angle furthest
        labels[max(n for n, u in enumerate(updates) if u["sweep"] == s)] = f"sweep {s}"   # the pair after it
    labels[len(updates) - 1] = "end"
    states = [(labels.get(n, ""), u["angles"][0], u["angles"][1]) for n, u in enumerate(updates)]
    fig_map(x, gt_pair, states, ml2d_pair, R)
    eps_seed, eps_start, eps_end = eps(R, raw), updates[0]["eps_pct"], updates[-1]["eps_pct"]
    eps_ml2d, eps_truth = eps(R, ml2d), eps(R, gt)
    bars = [(f"② start: {raw[0]:.1f}° and {added:.1f}°", eps_start, C.STYLE[RAW]),
            (f"④ end: {a_end[0]:.1f}° and {a_end[1]:.1f}°", eps_end, C.STYLE[REFINED]),
            ("ML-2D: the exhaustive search", eps_ml2d, C.STYLE[ML2D]),
            ("the true angles", eps_truth, (TRUTH_COLOR, "P", True))]
    fig_end(gt, a_end, f_end, bars, lo, hi)
    crawl_sweeps = fig_crawl(log, dips) if dips else []
    fig_truths(gt, direct_db, echoes, ml2d_parts, crb)

    near = lambda t: float(np.min(np.abs(fin - t)))
    t_found = float(gt[np.argmin(np.abs(gt - raw[0]))])          # the truth MUSIC's one angle belongs to
    t_miss = float(gt[np.argmax(np.abs(gt - raw[0]))])           # the one it missed
    res = dict(scenario=SCEN, column=COL, scene=i + 1, snr_db=float(np.max(snr)), n_elements=int(x.shape[0]),
               snapshots=int(x.shape[1]), truth=gt.tolist(), music=raw.tolist(), added=added,
               added_to_missed=abs(added - t_miss), refined=fin.tolist(), ml2d=ml2d.tolist(),
               same_as_ml2d=bool(np.allclose(fin, ml2d)),
               found_err_before=abs(float(raw[0]) - t_found), found_err_after=near(t_found), missed_err_after=near(t_miss),
               gospa_music=float(gospa_sets(raw, gt)), gospa_refined=float(gospa_sets(fin, gt)),
               gospa_c_deg=GOSPA_C_DEG, miss_cost_deg2=GOSPA_C_DEG ** 2 / 2,
               updates=[{kk: v for kk, v in u.items()} for u in updates], sweeps=sweeps, n_sweeps=n_sweeps,
               last_move_sweep=moving[-1], stopped_by=stop, dips=dips, global_top=global_top,
               echoes=echoes, echoes_between=int(sum(min(gt) < e["angle"] < max(gt) for e in echoes)),
               direct_db_re_strongest=direct_db, ml2d_parts=ml2d_parts, crb_deg=crb, crawl_sweeps=crawl_sweeps,
               n_climbs=sum(u["how"] == "climb" for u in updates), n_jumps=sum(u["how"].startswith("spacing") for u in updates),
               ap_tol_deg=E.AP_TOL_DEG, ap_max_sweeps=E.AP_MAX_ITER, min_sep_deg=E.ML_MIN_PEAK_SEP_DEG,
               cone_edge_deg=E.CONE_EDGE_DEG, on_edge=int(np.sum(np.isclose(np.abs(est), E.CONE_EDGE_DEG))),
               dropped=int(len(est) - len(kept)), beam_half_width_deg=E.BEAM_HALF_WIDTH_DEG,
               eps_pct=dict(seed=eps_seed, start=eps_start, end=eps_end, ml2d=eps_ml2d, truth=eps_truth),
               spacing=dict(start=sweeps[0]["spacing"], end=sweeps[-1]["spacing"], truth=float(abs(gt[1] - gt[0]))),
               centre=dict(start=sweeps[0]["centre"], end=sweeps[-1]["centre"], truth=float(np.mean(gt))),
               beamscan_top=float(E.MG[np.argmax(f0)]), beamscan_peaks=[float(E.MG[j]) for j in E.peaks(f0)],
               music_one_angle_scenes=int(sum(np.isfinite(r).sum() < M for r in raw_tr)), n=int(len(raw_tr)),
               rule=f"the first {SCEN} {COL} scene where {RAW} returns fewer than M angles")
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({kk: v for kk, v in res.items() if kk not in ("updates",)}, ensure_ascii=False))
    for u in updates:
        print(u["n"], u["step"], u["sweep"], u["angle"], u["frm"], "->", u["to"], u["how"], f"{u['eps_pct']:.4f}")


if __name__ == "__main__":
    main()
