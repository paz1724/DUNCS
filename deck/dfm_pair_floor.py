"""DoAFormer's pair floor against the SNR, and what each refinement does to it (2026-12-03, Task 60's D8).

deck/dfm_pair_refine_check.py found it on whole cells: on pairs DoAFormer stays ~2 deg off at 30-40 dB, and the
count-aware ML refinement fixes that but trails DoAFormer in 5 of 6 bench pair cells. A cell's RMS is dominated by its
low-SNR scenes, so this script splits the SNR into bins. Synth->Synth, reuse25 and multipath15, the bench's own scene
stream replayed with the SNR drawn in each bin (eval_150.cell_scenes(snr_range=...)). Rows:
  DoAFormer                 raw; on pairs this IS the bench's "DoAFormer + ML refine" (the 60 deg guard skips them)
  local refine, no guard    the same local beamscan refine with the guard off (why the guard exists)
  count refine              the count-aware joint-ML refinement seeded by DoAFormer (eval_150.ml_refine_count)
  ML-2D, Lite               the joint ML search; DoAFormer-Lite, the chosen network
and the plug-in CRLB on GOSPA's scale (RMS bound x sqrt(M), as the long decks' GOSPA tables).
Also: DoAFormer's bias at the top SNR bin (gap and per-source offsets), two worked examples chosen by fixed rules,
and whether an eigenvalue SNR estimate could gate the refinement at the crossover.

    CUDA_VISIBLE_DEVICES=-1 python deck/dfm_pair_floor.py      (~11 min on the CPU)
    -> data/simulations/results/dfm_pair_floor.json (+ .npz, per scene)
       data/simulations/Plots/impl/dfm_pair_floor_snr.png, dfm_pair_floor_ex1.png, dfm_pair_floor_ex2.png
"""
import sys, os, time, json
sys.argv = [sys.argv[0], "400"]                                # eval_150 parses N at import
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import deck.eval_150 as E
import deck.shift_cells as S
from deck.doa_scenes import gospa_sets, SNR_DB_RANGE
from src.models_pack.parent_model import local_ml_refine

OUT = "data/simulations/results/dfm_pair_floor.json"
NPZ = "data/simulations/results/dfm_pair_floor.npz"
FIG_DIR = "data/simulations/Plots/impl"
COL = E.COLUMNS[0][0]                                          # Synth->Synth, where the generator is the whole story
SCENS = ("reuse25", "multipath15")                             # an independent and a coherent pair cell
BINS = ((6, 12), (12, 18), (18, 24), (24, 30), (30, 35), (35, 40))   # dB; the bench's range, then up to the shift cell's top
N_BIN = 300                                                    # scenes per bin
ROWS = ("DoAFormer", "local refine, no guard", "count refine", "ML-2D", "Lite")
GAP_BAND_DEG = 10.0                                            # the bias table's true-gap bands, from the cell's min gap
EX_LOSS_DEG = 1.0                                              # example 2: scenes the count refine worsens by more
EIG_GRID = 400                                                 # thresholds tried for the eigenvalue SNR gate
CRIT_STEP_DEG = 0.25                                           # the 2-D ML criterion's plotting grid
CRIT_PAD_DEG = 8.0                                             # its window beyond the truths and estimates
SPEC_STEP_DEG = 0.1                                            # the beamscan's plotting grid
# GUI colours (deck/archive/doa_verify/doa_verify.html METHOD_COLOR) and MATLAB-style markers: filled = the deployed row
STY = {"DoAFormer": ("#51A0AD", "o", False, "DoAFormer (= bench '+ ML refine' on pairs)"),
       "local refine, no guard": ("#8A2E5D", "^", False, "DoAFormer + local refine, 60° guard OFF"),
       "count refine": ("#3D5A98", "s", False, "DoAFormer + count-aware joint-ML refine"),
       "ML-2D": ("#B4531A", "d", False, "ML-2D (joint)"),
       "Lite": ("#643E0F", "p", True, "DoAFormer-Lite (chosen)")}
GT_COL = "#2D8A4E"
SCEN_TITLE = {"reuse25": "Independent pair, gap ≥ 25° (reuse25)",
              "multipath15": f"Coherent pair ρ = {E.SCEN['multipath15'][2]:g}, gap ≥ 15° (multipath15)"}


def bkey(scen, b):
    return f"{scen}|{b[0]}-{b[1]}"


def noguard(x, d):
    """DoAFormer's local beamscan refine (eval_150.ml_refine) with its min-separation guard off."""
    r = local_ml_refine(torch.tensor(x, dtype=torch.complex128, device=E.device)[None],
                        torch.tensor(np.deg2rad(d), dtype=torch.float64, device=E.device)[None],
                        E._RA, E._RG_T, E._RN2, float(np.deg2rad(E.REFINE_DEG)), None)
    return np.rad2deg(r[0].cpu().numpy()).ravel()


def rms(v):
    return float(np.sqrt(np.nanmean(np.square(v))))


def eig_snr_db(x, M):
    """SNR estimate from R's eigenvalues: (largest - noise) / noise, noise = mean of the N - M smallest."""
    ev = np.sort(np.linalg.eigvalsh(x @ x.conj().T / x.shape[1]))[::-1]
    noise = ev[M:].mean()
    return float(10 * np.log10(max(ev[0] - noise, 1e-12) / noise))


def sweep():
    L = E.LEARNED["synth"]
    res, Z = {}, {}
    for scen in SCENS:
        M = E.SCEN[scen][0]
        for b in BINS:
            t0, key = time.time(), bkey(scen, b)
            est = {k: [] for k in ROWS}; g = {k: [] for k in ROWS}
            crb, xs, gts, snrs = [], [], [], []
            for gt, x, snr in E.cell_scenes(scen, COL, n=N_BIN, snr_range=b):
                d = E.md_(L["dfm"], x, M)
                o = {"DoAFormer": d, "local refine, no guard": noguard(x, d),
                     "count refine": E.ml_refine_count(x, d, M), "ML-2D": E.ml2d_doa(x, M),
                     "Lite": E.md_(L["lite"], x, M)}
                for k in ROWS:
                    e = np.sort(np.atleast_1d(o[k]).astype(float))
                    est[k].append(np.pad(e, (0, M - len(e)), constant_values=np.nan)[:M])
                    g[k].append(gospa_sets(o[k], gt))
                c_ = E.crb_scene(x, gt, M)
                crb.append(float(np.sqrt(np.mean(c_ ** 2))) if np.all(np.isfinite(c_)) else np.nan)
                xs.append(x); gts.append(np.sort(gt)); snrs.append(snr)
            res[key] = {"rms": {k: rms(g[k]) for k in ROWS}, "crlb_gospa": rms(crb) * np.sqrt(M),
                        "n_crlb": int(np.isfinite(crb).sum()),
                        "word_vs_dfm": {k: S.word(g[k], g["DoAFormer"]) for k in ROWS if k != "DoAFormer"},
                        "lite_vs_count": S.word(g["Lite"], g["count refine"])}
            Z[f"{key}|x"], Z[f"{key}|gt"], Z[f"{key}|snr"] = np.array(xs), np.array(gts), np.array(snrs)
            for k in ROWS:
                Z[f"{key}|est|{k}"], Z[f"{key}|g|{k}"] = np.array(est[k]), np.array(g[k])
            print(key, f"{time.time() - t0:.0f}s", {k: round(v, 2) for k, v in res[key]["rms"].items()},
                  "CRLB", round(res[key]["crlb_gospa"], 2), res[key]["word_vs_dfm"], flush=True)
    return res, Z


def bias(Z):
    """DoAFormer, ML-2D and Lite at the top SNR bin: the gap's error, each source's offset (outward = +), the jitter."""
    out = {}
    for scen in SCENS:
        key = bkey(scen, BINS[-1])
        gt = Z[f"{key}|gt"]
        gap = gt[:, 1] - gt[:, 0]
        lo = E.SCEN[scen][1]
        bands = [(lo, lo + GAP_BAND_DEG), (lo + GAP_BAND_DEG, lo + 2 * GAP_BAND_DEG), (lo + 2 * GAP_BAND_DEG, 180.0)]
        out[scen] = {}
        for k in ("DoAFormer", "ML-2D", "Lite"):
            e = Z[f"{key}|est|{k}"]; err = e - gt
            ge = (e[:, 1] - e[:, 0]) - gap
            out_off = np.concatenate([-err[:, 0], err[:, 1]])           # outward offset of each source
            out[scen][k] = dict(
                gap_err_mean=float(np.nanmean(ge)), outward_mean=float(np.nanmean(out_off)),
                jitter_sd=float(np.nanstd(out_off)), rms_per_source=rms(err),
                by_gap=[dict(lo=a, hi=b_, n=int(((gap >= a) & (gap < b_)).sum()),
                             gap_err_mean=float(np.nanmean(ge[(gap >= a) & (gap < b_)])))
                        for a, b_ in bands if ((gap >= a) & (gap < b_)).any()])
    return out


def crossover(res):
    """Per cell: the lowest bin edge from which the count refine beats DoAFormer in every bin above."""
    out = {}
    for scen in SCENS:
        w = [res[bkey(scen, b)]["word_vs_dfm"]["count refine"] for b in BINS]
        i = len(BINS)
        while i > 0 and w[i - 1] == "beats":
            i -= 1
        out[scen] = BINS[i][0] if i < len(BINS) else None
    return out


def gate(Z, xo):
    """Can an eigenvalue SNR estimate find the crossover? Correlation and the best threshold's misclassification."""
    out = {}
    for scen in SCENS:
        M = E.SCEN[scen][0]
        snr = np.concatenate([Z[f"{bkey(scen, b)}|snr"] for b in BINS])
        est = np.array([eig_snr_db(x, M) for b in BINS for x in Z[f"{bkey(scen, b)}|x"]])
        th = np.linspace(est.min(), est.max(), EIG_GRID)
        mis = [np.mean((est > t) != (snr > xo[scen])) for t in th]
        out[scen] = dict(corr=float(np.corrcoef(snr, est)[0, 1]), split_db=xo[scen],
                         miscls_pct=float(100 * min(mis)), best_threshold_db=float(th[int(np.argmin(mis))]))
    return out


def examples(Z):
    """Example 1: the top bin of reuse25, DoAFormer's GOSPA nearest the bin median (a typical floor scene).
    Example 2: the lowest bin of multipath15, among scenes the count refine worsens by > EX_LOSS_DEG, the median loss."""
    k1 = bkey("reuse25", BINS[-1]); g = Z[f"{k1}|g|DoAFormer"]
    i1 = int(np.argmin(np.abs(g - np.median(g))))
    k2 = bkey("multipath15", BINS[0]); d = Z[f"{k2}|g|count refine"] - Z[f"{k2}|g|DoAFormer"]
    worse, better = np.where(d > EX_LOSS_DEG)[0], np.where(d < -EX_LOSS_DEG)[0]
    i2 = int(worse[np.argmin(np.abs(d[worse] - np.median(d[worse])))])
    ex = []
    for key, i, rule in ((k1, i1, f"DoAFormer's GOSPA nearest its bin median ({np.median(g):.2f}°)"),
                         (k2, i2, f"the median loss among the {len(worse)} of {len(d)} scenes the count refine "
                                  f"worsens by over {EX_LOSS_DEG:g}°")):
        ex.append(dict(key=key, i=i, rule=rule, snr=float(Z[f"{key}|snr"][i]), gt=Z[f"{key}|gt"][i].tolist(),
                       est={k: Z[f"{key}|est|{k}"][i].tolist() for k in ROWS},
                       gospa={k: float(Z[f"{key}|g|{k}"][i]) for k in ROWS}))
    ex[1].update(n_worse=int(len(worse)), n_better=int(len(better)), n=int(len(d)))
    return ex


def _mk(ax, x, y, k):
    c, m, f, lab = STY[k]
    ax.plot(x, y, color=c, marker=m, ms=8, mfc=c if f else "white", mec=c, mew=1.6, lw=1.8, label=lab)


def fig_snr(res):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
    xc = [0.5 * (a + b) for a, b in BINS]
    for ax, scen in zip(axs, SCENS):
        keys = [bkey(scen, b) for b in BINS]
        for k in STY:
            _mk(ax, xc, [res[q]["rms"][k] for q in keys], k)
        ax.plot(xc, [res[q]["crlb_gospa"] for q in keys], color="black", ls="--", lw=1.4, label="CRLB·√2 (plug-in)")
        ax.axvspan(*SNR_DB_RANGE, color="0.93", zorder=0)
        ax.text(SNR_DB_RANGE[1] - 0.5, 0.03, f"bench SNR range ({SNR_DB_RANGE[0]:g}–{SNR_DB_RANGE[1]:g} dB) ◂",
                transform=ax.get_xaxis_transform(), ha="right", va="bottom", fontsize=9, color="0.35")
        ax.set_yscale("log"); ax.set_xlabel(f"SNR bin centre [dB] ({N_BIN} scenes per bin)")
        ax.set_ylabel("RMS GOSPA [°]"); ax.set_title(SCEN_TITLE[scen], fontsize=11)
        ax.grid(True, which="both", color="0.88", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].legend(fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 0.06), frameon=False)
    fig.suptitle(f"DoAFormer's pair floor, and what each refinement does to it ({COL})", fontsize=12)
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/dfm_pair_floor_snr.png", dpi=110); plt.close(fig)


def _steer(g):
    return np.asarray(E.SM.steering_vec(np.deg2rad(g)))


def ml2_criterion(x, g):
    """tr(P_A R)/tr(R) for every pair (g_i, g_j): the fraction of the data the pair explains (ML-2D's objective)."""
    A = _steer(g); R = x @ x.conj().T / x.shape[1]
    n = np.sum(np.abs(A) ** 2, 0).real; Cg = A.conj().T @ A; Q = A.conj().T @ R @ A
    q = np.diag(Q).real
    num = n[None, :] * q[:, None] + n[:, None] * q[None, :] - 2 * np.real(Cg * Q.T)
    det = n[:, None] * n[None, :] - np.abs(Cg) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        F = num / det / np.trace(R).real
    F[det < 1e-9 * np.max(det)] = np.nan
    return F


def fig_example(Z, ex, path):
    key, i = ex["key"], ex["i"]
    x, gt = Z[f"{key}|x"][i], np.asarray(ex["gt"])
    est = {k: np.asarray(ex["est"][k]) for k in ROWS}
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    g = np.arange(-70, 70 + SPEC_STEP_DEG / 2, SPEC_STEP_DEG)
    A = _steer(g); R = x @ x.conj().T / x.shape[1]
    P = np.real(np.einsum("ng,nm,mg->g", A.conj(), R, A)) / np.sum(np.abs(A) ** 2, 0)
    ax = axs[0]
    ax.plot(g, 10 * np.log10(P / P.max()), color="0.25", lw=1.6, label="normalized beamscan (what the local refine climbs)")
    for t in gt:
        ax.axvline(t, color=GT_COL, lw=2, ls=":", zorder=1)
    for j, k in enumerate(ROWS):
        c, m, f, lab = STY[k]
        e = est[k][np.isfinite(est[k])]
        ax.plot(e, [-1.5 * (j + 1)] * len(e), ls="none", marker=m, ms=10, mfc=c if f else "white", mec=c, mew=1.8,
                label=f"{lab}: {', '.join(f'{v:.1f}' for v in e)}°  (GOSPA {ex['gospa'][k]:.2f})")
    ax.plot([], [], color=GT_COL, ls=":", lw=2, label=f"truth: {gt[0]:.1f}°, {gt[1]:.1f}°")
    ax.set_xlim(-70, 70); ax.set_ylim(-14, 0.5)
    ax.set_xlabel("angle [°]"); ax.set_ylabel("dB re peak")
    ax.set_title(f"{key.split('|')[0]}, SNR {ex['snr']:.1f} dB, scene {i} of its bin: {ex['rule']}", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="lower left", frameon=False)
    ax.grid(True, color="0.9", lw=0.6)
    allv = np.concatenate([gt] + [est[k][np.isfinite(est[k])] for k in ROWS])
    lo, hi = max(np.floor(allv.min() - CRIT_PAD_DEG), -70), min(np.ceil(allv.max() + CRIT_PAD_DEG), 70)
    gg = np.arange(lo, hi + CRIT_STEP_DEG / 2, CRIT_STEP_DEG)
    F = ml2_criterion(x, gg)
    F[np.tril_indices(len(gg))] = np.nan                       # theta1 < theta2 only
    ax = axs[1]
    im = ax.pcolormesh(gg, gg, F.T, cmap="Blues", shading="auto")
    plt.colorbar(im, ax=ax, label="tr(P_A R)/tr(R): fraction explained")
    for k in ROWS:
        c, m, f, lab = STY[k]
        e = np.sort(est[k][np.isfinite(est[k])])
        if len(e) == 2:
            ax.plot(e[0], e[1], marker=m, ms=10, mfc=c if f else "white", mec=c, mew=1.8, ls="none", label=k)
    ax.plot(gt[0], gt[1], marker="*", ms=20, color=GT_COL, mec="black", ls="none", label="truth", zorder=10, alpha=0.85)
    j = np.nanargmax(F)
    ex["criterion_max"] = [float(gg[j // len(gg)]), float(gg[j % len(gg)])]
    ax.plot(*ex["criterion_max"], marker="x", ms=10, color="black", mew=2, ls="none",
            label=f"criterion max ({CRIT_STEP_DEG:g}° grid)")
    ax.set_xlabel("θ₁ [°]"); ax.set_ylabel("θ₂ [°]")
    ax.set_title("joint ML criterion (what the count refine and ML-2D climb)", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower right", frameon=True)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def main():
    res, Z = sweep()
    xo = crossover(res)
    ex = examples(Z)
    os.makedirs(FIG_DIR, exist_ok=True)
    fig_snr(res)
    for n, e in enumerate(ex, 1):
        fig_example(Z, e, f"{FIG_DIR}/dfm_pair_floor_ex{n}.png")
    out = {"meta": dict(column=COL, scens=list(SCENS), bins=[list(b) for b in BINS], n_bin=N_BIN, rows=list(ROWS),
                        refine_min_sep_deg=E.REFINE_MIN_SEP_DEG, refine_deg=E.REFINE_DEG,
                        bench_snr_db=list(SNR_DB_RANGE), boot=[S.BOOT, S.BOOT_SEED, list(S.BOOT_CI)],
                        device="cpu" if not torch.cuda.is_available() else "cuda"),
           "bins": res, "crossover_db": xo, "bias_top_bin": bias(Z), "eig_gate": gate(Z, xo), "examples": ex}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    np.savez(NPZ, **Z)
    print("crossover", xo, "\ngate", out["eig_gate"], "\nSAVED", OUT)


if __name__ == "__main__":
    main()
