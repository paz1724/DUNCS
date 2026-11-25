"""One seed every method misses, for the implementation deck (2026-11-25).

The user, from the GUI's Seed inspector on multipath >= 25 deg, Sim->Sim, seed 1: "what is |est-peak| column? and why
non of the algos cannot deal with this multipath?", then "update gui and presentation". The scene is the user's pick,
not a rule's. Every number comes from the GUI's own code: seed_server.run_seed (the Seed inspector's rows) and
seed_server.run_refine (the refinement view's "why"). Each row's errors are checked against the bench's stored ones.
  ml_refine_hard_seed_1.png  each row's start (the peak it read) and end (its estimate), the truths and ML-2D's pick
  ml_refine_hard_seed_2.png  (a) the fit over angle pairs: the truths and the end; (b) ML-2D's error on the scene, with
                             the echoes alone and with the receiver noise alone, against the scene's CRB

    CUDA_VISIBLE_DEVICES=-1 python deck/ml_refine_hard_seed.py
        -> data/simulations/Plots/impl/ml_refine_hard_seed_{1,2}.png, data/simulations/results/ml_refine_hard_seed.json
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

E = S.E
SCEN, COL, SEED = "multipath25", "Sim-to-Sim", 1      # the user's seed, as the GUI numbers it (1-based)
COL_DECK = "Sim→Sim"
GUI_DATA = r"c:/GitHub/DUNCS/deck/gui/doa_verify_data.json"
PLOTS = r"c:/GitHub/DUNCS/data/simulations/Plots/impl"
FIG = [f"{PLOTS}/ml_refine_hard_seed_{n}.png" for n in (1, 2)]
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


def main():
    i = SEED - 1
    seed = S.run_seed(SCEN, COL, i)
    ref = S.run_refine(SCEN, COL, i)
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
    out = {"scenario": SCEN, "column": COL_DECK, "seed": SEED, "truth": gt, "snr_db": ref["snr_db"],
           "n_elements": int(x.shape[0]), "snapshots": int(x.shape[1]), "rows": rows, "refined_ends": ends,
           "ml2d": why["ml2d"], "eps_truth": why["eps_truth"], "eps_ml2d": why["eps_ml2d"], "crb_deg": why["crb"],
           "end_errors": end_err, "crb_ratio": [e / c for e, c in zip(end_err, why["crb"])],
           "echoes_alone": parts["the echoes alone (no receiver noise)"],
           "noise_alone": parts["the receiver noise alone (no echoes)"],
           "coherence": why["coherence"], "echoes": why["echoes"], "hard": hard, "lite": lite_out,
           "cells_rows": {m: C.g4(SCEN, COL_DECK, m) for m in ("ML-2D (joint)", "DU-MFOCUSS", "DoAFormer-Lite")}}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "echoes")}, ensure_ascii=False))
    for lab, r in rows.items():
        print(f"  {lab:28s} est {r['est']}  peaks {r['peaks']}  moved {r['moved']}  errs {[round(e, 3) for e in r['errs']]}")


if __name__ == "__main__":
    main()
