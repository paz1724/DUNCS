"""Why do the networks beat ML-2D on Synth->Synth, and why does the two-source CRLB sit above most rows? (2026-11-29,
the user: "ml-2d should be the best for synth->synth, but the doaformer is better than it, explain why and look for a
bug or overfitting"; "also why the crlb in 2 sources is worse that all the other algorithms")

On the bench's own Synth->Synth pair scenes (eval_150.cell_scenes, the same stream), with the stored estimates:
  1. ML-2D's search: its pick must fit the data at least as well as the best grid pair at the truth; a scene where the
     truth fits better is a search bug. And ML-2D on the scene's noise-free, phase-noise-free signal must return the
     truth to the grid's half step: a miss there is a steering mismatch between the generator and ML.
  2. Where ML-2D errs, does its pick fit better than the truth (the criterion prefers a wrong pair) or worse (a bug)?
  3. The CRLB: per scene, the bench's plug-in bound (eval_150.crb_scene) and the bound with the true noise power and
     the true waveforms; their RMS and median over the cell; every row's capped error against SNR, beside both.
  4. Overfitting to the generator: the same scenes with the pair's coherence moved off the training value (rho 0.5,
     0.99 instead of 0.9), and with the signal raised above the training SNR range; ML-2D, DoAFormer, DoAFormer-Lite.

    CUDA_VISIBLE_DEVICES=-1 python deck/ml2d_learned_check.py
    -> data/simulations/results/ml2d_learned_check.json, data/simulations/Plots/impl/ml2d_learned_check.png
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
from doa_scenes import gospa_sets, SNR_DB_RANGE, RHO_PARTIAL

E = S.E
COL, COL_KEY, DOM = "Synth→Synth", "Synth-to-Synth", "synth"
CELLS = ("reuse15", "reuse25", "multipath15", "multipath25")
ROWS = ("ML-2D (joint)", "DoAFormer", "DoAFormer-Lite", "MFOCUSS")
OUT = r"c:/GitHub/DUNCS/data/simulations/results/ml2d_learned_check.json"
FIG = r"c:/GitHub/DUNCS/data/simulations/Plots/impl/ml2d_learned_check.png"
TR = r"c:/GitHub/DUNCS/data/simulations/results/eval_150_traces.npz"
M = 2
CAP_DEG = 10.0                 # errors capped as GOSPA caps them, so one wild scene does not set a bin's RMS
FIT_TOL = 1e-9                 # relative: ML-2D's residual may exceed the truth's grid best by this much (rounding)
GRID_HALF = 0.05 + 1e-9        # half of ML's 0.1-deg grid step [deg]: a noise-free pick must sit this close
N_CLEAN = 100                  # noise-free ML-2D reruns per cell (each a full 2-D search)
SNR_BINS = 4                   # SNR_DB_RANGE cut into this many bins
SHIFT_N = 200                  # scenes per generator-shift test
SHIFT_RHO = (0.5, 0.99)        # the pair's coherence at test, against the training value RHO_PARTIAL
SHIFT_RHO_CELLS = ("multipath15", "multipath25")
SHIFT_SNR_DB = 10.0            # signal raised by this much: SNRs above the training range
SHIFT_SNR_CELLS = ("reuse25", "multipath25")
BIG_ERR_DEG = 5.0              # "ML-2D errs": its larger pair error above this


def errs(est, gt):
    """Per-truth errors after the bench's matching (eval_150's score_scene): unmatched truths 180 deg."""
    return np.asarray(E.score_scene(est, gt)[3], float)


def resid(R, ang):
    """Power left unexplained by the pair at these angles, as a share of tr R."""
    f = E.fit_pairs(E.steer(ang[0])[:, None], E.steer(ang[1])[:, None], R)[0, 0]
    return float(1 - f / np.real(np.trace(R)))


def grid_best_at(R, gt):
    """The lowest residual over the grid pairs around the truth (each angle's two neighbouring grid points)."""
    nb = lambda a: E.MG[np.argsort(np.abs(E.MG - a))[:2]]
    return min(resid(R, (a, b)) for a in nb(gt[0]) for b in nb(gt[1]) if a < b)


def crb_true(clean, gt):
    """The conditional CRB with the TRUE noise power (make_scene's noise is unit power) and the TRUE waveforms: those
    of the noise-free, phase-noise-free signal on the bench's steering, per source [deg]. As eval_150.crb_scene, with
    the plug-ins replaced."""
    Am = np.stack([E.steer(a) for a in gt], axis=1)
    d = 0.05
    D = np.stack([(E.steer(a + d) - E.steer(a - d)) / (2 * np.deg2rad(d)) for a in gt], axis=1)
    S_ = np.linalg.pinv(Am) @ clean
    Ps = S_ @ S_.conj().T / clean.shape[1]
    Pperp = np.eye(Am.shape[0]) - Am @ np.linalg.pinv(Am)
    F = 2.0 * clean.shape[1] * np.real((D.conj().T @ Pperp @ D) * Ps.T)
    return np.rad2deg(np.sqrt(np.abs(np.diag(np.linalg.inv(F)))))


def cell_check(scen, tr):
    plist = []
    scenes = list(E.cell_scenes(scen, COL, parts=plist))
    gt_tr = tr[f"{scen}__{COL_KEY}____az"]
    est = {m: tr[f"{scen}__{COL_KEY}____est__{m}"] for m in ROWS}
    rec = dict(snr=[], err={m: [] for m in ROWS}, crb_plug=[], crb_true=[], r_ml=[], r_gt=[], fail=0, wrong_pair=0,
               big=0, clean_err=[])
    for i, ((gt, x, snr), pr) in enumerate(zip(scenes, plist)):
        assert np.allclose(np.sort(gt), np.sort(gt_tr[i])), (scen, i)
        gt = np.sort(gt)
        R = x @ x.conj().T / x.shape[1]
        e_ml = est["ML-2D (joint)"][i]
        e_ml = np.sort(e_ml[np.isfinite(e_ml)])
        rec["snr"].append(float(snr))
        for m in ROWS:
            e = est[m][i]
            rec["err"][m].append(errs(e[np.isfinite(e)], gt).tolist())
        clean = pr["direct"] * pr["gain"]                     # no phase noise, no receiver noise
        rec["crb_plug"].append(E.crb_scene(x, gt, M).tolist())
        rec["crb_true"].append(crb_true(clean, gt).tolist())
        if len(e_ml) == M:
            r_ml, r_gt = resid(R, e_ml), grid_best_at(R, gt)
            rec["r_ml"].append(r_ml); rec["r_gt"].append(r_gt)
            rec["fail"] += r_ml > r_gt * (1 + FIT_TOL)
            if max(rec["err"]["ML-2D (joint)"][-1]) > BIG_ERR_DEG:
                rec["big"] += 1
                rec["wrong_pair"] += r_ml <= r_gt * (1 + FIT_TOL)
        if i < N_CLEAN:
            c_est = np.sort(E.ml2d_doa(clean, M))
            rec["clean_err"].append(float(np.max(np.abs(c_est - gt))) if len(c_est) == M else float("inf"))
    return rec


def shift_run(scen, n, rho=None, snr_up_db=0.0):
    """GOSPA per row on the cell's first n scenes, its pair's coherence set to rho and its signal raised."""
    plist = []
    out = {m: [] for m in ("ML-2D (joint)", "DoAFormer", "DoAFormer-Lite")}
    L = E.LEARNED[DOM]
    for (gt, x, snr), pr in zip(E.cell_scenes(scen, COL, n=n, parts=plist, rho=rho), plist):
        if snr_up_db:
            x = (x - pr["noise"]) * 10 ** (snr_up_db / 20) + pr["noise"]
        o = {"ML-2D (joint)": E.ml2d_doa(x, M), "DoAFormer": E.md_(L["dfm"], x, M),
             "DoAFormer-Lite": E.md_(L["lite"], x, M)}
        for m, e in o.items():
            e = np.atleast_1d(np.asarray(e, float))
            out[m].append(gospa_sets(e[np.isfinite(e)], gt))
    return {m: float(np.sqrt(np.mean(np.square(v)))) for m, v in out.items()}


def summarise(rec):
    snr = np.array(rec["snr"])
    edges = np.linspace(*SNR_DB_RANGE, SNR_BINS + 1)
    rms_c = lambda v: float(np.sqrt(np.mean(np.square(np.minimum(v, CAP_DEG))))) if len(v) else float("nan")
    out = dict(n=len(snr), search_fail=rec["fail"], big=rec["big"], big_wrong_pair=rec["wrong_pair"],
               clean_max_err=float(np.max(rec["clean_err"])), clean_n=len(rec["clean_err"]),
               crb_plug_rms=float(np.sqrt(np.mean(np.square(rec["crb_plug"])))),
               crb_plug_median=float(np.median(rec["crb_plug"])),
               crb_true_rms=float(np.sqrt(np.mean(np.square(rec["crb_true"])))),
               crb_true_median=float(np.median(rec["crb_true"])),
               rms_capped={m: rms_c(np.ravel(rec["err"][m])) for m in ROWS},
               median_err={m: float(np.median(np.ravel(rec["err"][m]))) for m in ROWS},
               bins=[])
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (snr >= lo) & (snr < hi) if hi < edges[-1] else (snr >= lo) & (snr <= hi)
        sel = lambda v: np.asarray(v)[k].ravel()
        out["bins"].append(dict(lo=float(lo), hi=float(hi), n=int(k.sum()),
                                crb_plug=float(np.sqrt(np.mean(np.square(sel(rec["crb_plug"]))))),
                                crb_true=float(np.sqrt(np.mean(np.square(sel(rec["crb_true"]))))),
                                rms_capped={m: rms_c(sel(rec["err"][m])) for m in ROWS}))
    return out


def figure(res):
    fig, axes = plt.subplots(1, len(CELLS), figsize=(16, 4.4), sharey=False)
    for ax, scen in zip(axes, CELLS):
        b = res["cells"][scen]["bins"]
        x = [(d["lo"] + d["hi"]) / 2 for d in b]
        for m in ROWS:
            C.mk(ax, x, [d["rms_capped"][m] for d in b], m, ls="-", lw=1.1)
        ax.plot(x, [d["crb_true"] for d in b], ls="--", color="#555555", marker="x", ms=7, lw=1.3,
                label="CRLB, true noise and waveforms")
        ax.plot(x, [d["crb_plug"] for d in b], ls=":", color="#999999", marker="+", ms=9, lw=1.3,
                label="CRLB, the bench's plug-in")
        ax.set_yscale("log"); ax.set_title(f"{C.SCEN_LAB[scen]}, {COL}", fontsize=10.5)
        ax.set_xlabel("SNR [dB], bin centre", fontsize=9.5); C.style_ax(ax)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].set_ylabel(f"RMS error per source [deg], capped at {CAP_DEG:g}°", fontsize=9.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9, ncol=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(FIG, dpi=130, bbox_inches="tight")


def main():
    t0 = time.time()
    tr = np.load(TR)
    res = dict(col=COL, cap_deg=CAP_DEG, big_err_deg=BIG_ERR_DEG, cells={}, shift={})
    for scen in CELLS:
        res["cells"][scen] = summarise(cell_check(scen, tr))
        c = res["cells"][scen]
        print(f"{scen}: search fails {c['search_fail']}, ML-2D big errors {c['big']} (criterion prefers the wrong pair "
              f"in {c['big_wrong_pair']}), noise-free max error {c['clean_max_err']:.3f} over {c['clean_n']}; CRB plug-in "
              f"rms/median {c['crb_plug_rms']:.2f}/{c['crb_plug_median']:.2f}, true {c['crb_true_rms']:.2f}/"
              f"{c['crb_true_median']:.2f}; rms capped {c['rms_capped']}  [{time.time() - t0:.0f} s]", flush=True)
    for scen in SHIFT_RHO_CELLS:
        res["shift"][scen] = {"rho": {f"{r:g}": shift_run(scen, SHIFT_N, rho=r) for r in (RHO_PARTIAL,) + SHIFT_RHO}}
        print(scen, "rho", res["shift"][scen]["rho"], f"[{time.time() - t0:.0f} s]", flush=True)
    for scen in SHIFT_SNR_CELLS:
        res["shift"].setdefault(scen, {})["snr"] = {"as drawn": shift_run(scen, SHIFT_N),
                                                    f"+{SHIFT_SNR_DB:g} dB": shift_run(scen, SHIFT_N,
                                                                                       snr_up_db=SHIFT_SNR_DB)}
        print(scen, "snr", res["shift"][scen]["snr"], f"[{time.time() - t0:.0f} s]", flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    figure(res)
    print(f"wrote {OUT}\nwrote {FIG}\nDONE {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
