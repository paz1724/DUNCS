"""DU-MFOCUSS's own output against its prior refine, on one bench scene (2026-11-29, the user: "explain what is the
procedure of the prior refine vs the regular du mfocuss").

The scene: in multipath >= 25, Sim->Sim, the one where MFOCUSS + ML refine trails DU + prior refine by the most GOSPA
(the bench's traces). There the ML fit itself prefers a wrong pair, so a plain ML refinement leaves the truth, and the
prior refine shows what it is for.
  (a) the ML fit over angle pairs: DU's own angles, and where its plain ML refinement would jump;
  (b) the prior search's cost inside its window: w * N T ln tr[P_perp R] + squared move, minus DU's own pair's.
Every row is rerun with the bench's own functions (eval_150 via the seed runner's import) and checked against the
bench's stored estimates before anything is drawn.

    CUDA_VISIBLE_DEVICES=-1 python deck/prior_refine_example.py
    -> data/simulations/Plots/impl/prior_refine_example.png, data/simulations/results/prior_refine_example.json
"""
import os, sys, json
for p in (r"c:/GitHub/DUNCS", r"c:/GitHub/DUNCS/deck", r"c:/GitHub/DUNCS/deck/gui"):
    sys.path.insert(0, p)
os.chdir(r"c:/GitHub/DUNCS")
sys.argv = sys.argv[:1]                       # the seed runner parses the command line when imported
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import seed_server as S                       # imports deck.eval_150 and builds every model
import build_compact_deck as C
from ml_refine_example import TRUTH_COLOR, MAP_CMAP, PCT
from doa_scenes import gospa_sets

E = S.E
SCEN, COL, COL_DECK = "multipath25", "Sim-to-Sim", "Sim→Sim"
DOM = "datasim"                               # the column's trained weights (eval_150.COLUMNS)
M = 2
FIG = r"c:/GitHub/DUNCS/data/simulations/Plots/impl/prior_refine_example.png"
OUT = r"c:/GitHub/DUNCS/data/simulations/results/prior_refine_example.json"
TR = r"c:/GitHub/DUNCS/data/simulations/results/eval_150_traces.npz"
MF_RAW, MF_REF, DU_RAW, DU_DEP, ML2D = "MFOCUSS (Hof raw)", "MFOCUSS", "DU-MFOCUSS (raw)", "DU-MFOCUSS", "ML-2D (joint)"
SPAN_PAD_DEG = 3.0                            # the maps reach this far beyond every angle and the window
UNEXPL_LEVELS = (1.15, 1.2, 1.3, 1.5, 2, 3, 5, 8)    # (a) contours [% of tr R]
COST_LEVELS = (-0.2, 0, 2, 5, 10, 20, 40, 70)        # (b) contours of the cost minus DU's own pair's [deg^2]
SAME_TOL_DEG = 1e-6                           # a rerun angle this close to the stored one is the same estimate
DPI = 130


def pick_seed(tr):
    """The cell's scene where MFOCUSS + ML refine trails DU + prior refine by the most GOSPA (0-based)."""
    gt = tr[f"{SCEN}__{COL}____az"]
    fin = lambda e: e[np.isfinite(e)]
    g = lambda m: np.array([gospa_sets(fin(e), t) for e, t in zip(tr[f"{SCEN}__{COL}____est__{m}"], gt)])
    return int(np.argmax(g(MF_REF) - g(DU_DEP)))


def rerun(i, tr):
    """The scene and every row the slide shows, by the bench's own functions; each checked against the traces."""
    gt, x, snr = None, None, None
    for gt, x, snr in E.cell_scenes(SCEN, S.COLS[COL][0], i + 1):
        pass                                   # cell_scenes yields scenes 1 .. i + 1: the last is scene i
    assert np.allclose(np.sort(gt), np.sort(tr[f"{SCEN}__{COL}____az"][i])), "the scene differs from the bench's"
    o = {MF_RAW: np.sort(E.HOF["mfocuss"].mfocuss(x, M))}
    o[MF_REF] = np.sort(E.ml_refine_count(x, o[MF_RAW], M))
    o[DU_RAW] = np.sort(E.LEARNED[DOM]["du"](x, M))
    du_ml = np.sort(E.ml_refine_count(x, o[DU_RAW], M, drop_edge=False))
    dep, ev = E.du_deploy(x, o[DU_RAW], du_ml, M)
    o[DU_DEP] = np.sort(dep)
    o[ML2D] = np.sort(E.ml2d_doa(x, M))
    for m, v in o.items():
        st = tr[f"{SCEN}__{COL}____est__{m}"][i]
        assert np.allclose(v, np.sort(st[np.isfinite(st)]), atol=SAME_TOL_DEG), (m, v, st)
    return np.sort(gt), x, float(snr), o, du_ml, ev


def numbers(gt, x, o, du_ml, ev):
    R = x @ x.conj().T / x.shape[1]
    trR = float(np.real(np.trace(R)))
    fit = lambda p: float(E.fit_pairs(E.steer(p[0])[:, None], E.steer(p[1])[:, None], R)[0, 0])
    L = lambda p: x.size * np.log(trR - fit(p))                 # N T ln tr[P_perp R]
    raw, w = o[DU_RAW], ev["w"]
    move2 = lambda p: float(np.sum((np.asarray(p) - raw) ** 2))
    gain = lambda p: float(L(raw) - L(p))                       # the fit gain over DU's own pair [nats]
    cost = lambda p: w * (L(p) - L(raw)) + move2(p)             # minus DU's own pair's cost
    unexpl = lambda p: PCT * (1 - fit(p) / trR)
    w_base = float(np.exp((1 - ev["coh_refined"]) * np.log(E.DU_PRIOR_W_INC) + ev["coh_refined"] * np.log(E.DU_PRIOR_W_COH)))
    return dict(
        scen=SCEN, col=COL_DECK, gt=gt.tolist(),
        rows={m: dict(est=v.tolist(), err=np.abs(v - gt).tolist(), gospa=gospa_sets(v, gt)) for m, v in o.items()},
        du_ml=du_ml.tolist(), du_ml_err=np.abs(du_ml - gt).tolist(), du_ml_is_ml2d=bool(np.allclose(du_ml, o[ML2D])),
        rho=ev["coh_refined"], w_base=w_base, echo_gap=ev["echo_gap"], echo=bool(ev["echo"]),
        echo_thr=E.DU_ECHO_GAP, echo_w=E.DU_ECHO_W, w=w, win_deg=E.DU_PRIOR_WIN_DEG, source=ev["source"],
        w_inc=E.DU_PRIOR_W_INC, w_coh=E.DU_PRIOR_W_COH,
        ml=dict(move=float(np.max(np.abs(du_ml - raw))), move2=move2(du_ml), gain=gain(du_ml), w_gain=w * gain(du_ml),
                cost=cost(du_ml)),
        pick=dict(move=float(np.max(np.abs(o[DU_DEP] - raw))), move2=move2(o[DU_DEP]), gain=gain(o[DU_DEP]),
                  w_gain=w * gain(o[DU_DEP]), cost=cost(o[DU_DEP])),
        unexpl=dict(truth=unexpl(gt), du_raw=unexpl(raw), du_ml=unexpl(du_ml), pick=unexpl(o[DU_DEP])))


def mark(ax, p, m, label, ms=11):
    c, sh, filled = C.STYLE[m]
    ax.plot([p[0]], [p[1]], ls="none", marker=sh, ms=ms, mew=2.2, color=c, mfc=c if filled else "white", label=label)


def figure(gt, x, o, du_ml, num):
    R = x @ x.conj().T / x.shape[1]
    trR = float(np.real(np.trace(R)))
    win = E.DU_PRIOR_WIN_DEG
    pts = np.array([gt, o[DU_RAW], du_ml, o[DU_DEP], o[DU_RAW] - win, o[DU_RAW] + win])
    lo1, hi1 = pts[:, 0].min() - SPAN_PAD_DEG, pts[:, 0].max() + SPAN_PAD_DEG
    lo2, hi2 = pts[:, 1].min() - SPAN_PAD_DEG, pts[:, 1].max() + SPAN_PAD_DEG
    s1, s2 = (E.MG >= lo1) & (E.MG <= hi1), (E.MG >= lo2) & (E.MG <= hi2)
    g1, g2 = E.MG[s1], E.MG[s2]
    fit = E.fit_pairs(E.A[:, s1], E.A[:, s2], R)
    U = PCT * (1 - fit / trR)
    raw, w = o[DU_RAW], num["w"]
    Lg = x.size * np.log(np.maximum(trR - fit, E.DU_PRIOR_POWER_FLOOR * trR))
    L_raw = x.size * np.log(trR - float(E.fit_pairs(E.steer(raw[0])[:, None], E.steer(raw[1])[:, None], R)[0, 0]))
    Cmap = w * (Lg - L_raw) + (g1[:, None] - raw[0]) ** 2 + (g2[None, :] - raw[1]) ** 2
    inwin = (np.abs(g1[:, None] - raw[0]) <= win) & (np.abs(g2[None, :] - raw[1]) <= win)
    fig, ax = plt.subplots(1, 2, figsize=(12.8, 5.6))
    lv = [v for v in UNEXPL_LEVELS if U.min() < v < U.max()]
    cf = ax[0].contourf(g1, g2, np.clip(U, None, max(lv)).T, levels=[U.min()] + lv, cmap=MAP_CMAP, extend="max")
    cs = ax[0].contour(g1, g2, U.T, levels=lv, colors="white", linewidths=0.6)
    ax[0].clabel(cs, fmt=lambda v: f"{v:g}%", fontsize=7.5)
    fig.colorbar(cf, ax=ax[0], shrink=0.8).set_label("power left unexplained, % of tr R̂", fontsize=9)
    Cw = np.where(inwin, Cmap, np.nan)
    lv2 = [v for v in COST_LEVELS if np.nanmin(Cw) < v < np.nanmax(Cw)]
    cf2 = ax[1].contourf(g1, g2, Cw.T, levels=[np.nanmin(Cw)] + lv2 + [np.nanmax(Cw)], cmap=MAP_CMAP)
    ax[1].contour(g1, g2, Cw.T, levels=lv2, colors="white", linewidths=0.6)
    fig.colorbar(cf2, ax=ax[1], shrink=0.8).set_label("cost minus DU's own pair's [deg²]", fontsize=9)
    ax[1].add_patch(Rectangle((raw[0] - win, raw[1] - win), 2 * win, 2 * win, fill=False, ls="--", lw=1.2,
                              color="#333333"))
    ax[1].text(raw[0], raw[1] - win - 0.4, f"±{win:g}° window around DU's angles", fontsize=8.5, ha="center",
               va="top")
    ml_lab = "DU + ML refine" + (" = ML-2D's pick" if num["du_ml_is_ml2d"] else "")
    for k, a in enumerate(ax):
        a.plot([gt[0]], [gt[1]], ls="none", marker="P", ms=14, color=TRUTH_COLOR, mec="white", mew=0.9,
               label=f"truth ({gt[0]:.1f}°, {gt[1]:.1f}°)" + (f": {num['unexpl']['truth']:.2f}% unexplained" if k == 0 else ""))
        mark(a, raw, DU_RAW, f"DU-MFOCUSS's own ({raw[0]:.1f}°, {raw[1]:.1f}°)"
             + (f": {num['unexpl']['du_raw']:.2f}%" if k == 0 else ": cost 0"))
        mark(a, du_ml, ML2D, f"{ml_lab} ({du_ml[0]:.1f}°, {du_ml[1]:.1f}°)"
             + (f": {num['unexpl']['du_ml']:.2f}%" if k == 0 else f": cost {num['ml']['cost']:+.0f}"))
        a.set_xlim(lo1, hi1); a.set_ylim(lo2, hi2); a.set_aspect("equal")
        a.set_xlabel("angle 1 [deg]", fontsize=10); a.set_ylabel("angle 2 [deg]", fontsize=10)
    ax[0].annotate("", xy=du_ml, xytext=raw, arrowprops=dict(arrowstyle="->", color="#333333", lw=1.6))
    mark(ax[1], o[DU_DEP], DU_DEP, f"+ prior refine ({o[DU_DEP][0]:.1f}°, {o[DU_DEP][1]:.1f}°): "
         f"cost {num['pick']['cost']:+.2f}", ms=8)
    ax[0].set_title("(a) The ML fit alone: the plain refinement jumps", fontsize=11)
    ax[1].set_title(f"(b) The prior search: w × fit + move², w = {w:.2f} deg²", fontsize=11)
    for a in ax:
        a.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(FIG, dpi=DPI, bbox_inches="tight")


def main():
    tr = np.load(TR)
    i = pick_seed(tr)
    gt, x, snr, o, du_ml, ev = rerun(i, tr)
    num = dict(seed=i + 1, snr_db=snr, **numbers(gt, x, o, du_ml, ev))
    figure(gt, x, o, du_ml, num)
    json.dump(num, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"seed {i + 1}: every row reproduces the bench's estimates\nwrote {FIG}\nwrote {OUT}")
    print(json.dumps({k: num[k] for k in ("gt", "w", "rho", "echo_gap", "source", "ml", "pick", "unexpl")}, indent=1))


if __name__ == "__main__":
    main()
