"""Why MFOCUSS (Hof raw) trails: four suspects tested one at a time (2026-11-30, the user: "investigate why is mfocuss
raw is so bad and what are the algorithmic parameters").

Hof's MFOCUSS_Core (C:/GitHub/Hof/DOA1/Code/Classes/cArray.m, line 6043) solves each iteration with the factor
sqrt(s)/(s + sqrt(lambda)) on the singular values s of Phi*Gamma^(1/2), where the textbook regularized MFOCUSS (Cotter,
Rao, Engan, Kreutz-Delgado, IEEE TSP 53(7), 2005) uses s/(s^2 + lambda). On the same fresh Synth scenes as
deck/mfocuss_raw_check.py, a replica of the bench's MFOCUSS (checked equal to HofDOA.mfocuss on every scene) is run:
  * as on the bench;
  * with the textbook factor (its own lambda sweep: the two factors scale lambda differently);
  * with a uniform start for gamma instead of the beamscan;
  * with 200 iterations instead of 50 (and how often the 50-iteration cap is hit).
Also a worked example: one reuse >= 15 scene's spectrum at each iteration, Hof's factor and the textbook one, and the
two factors' curves.

    CUDA_VISIBLE_DEVICES=-1 python deck/mfocuss_variants_check.py
    -> data/simulations/results/mfocuss_variants_check.json,
       data/simulations/Plots/impl/mfocuss_iterations.png, mfocuss_factor.png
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
import mfocuss_raw_check as R               # its dev scenes and scoring (imports the seed runner and the bench)
from src.methods_pack.hof_doa import bf_spectrum, EPS

E = R.E
OUT = r"c:/GitHub/DUNCS/data/simulations/results/mfocuss_variants_check.json"
FIG_IT = r"c:/GitHub/DUNCS/data/simulations/Plots/impl/mfocuss_iterations.png"
FIG_FAC = r"c:/GitHub/DUNCS/data/simulations/Plots/impl/mfocuss_factor.png"
CELLS = R.CELLS
LONG_ITERS = 200                     # the "no cap" variant
TEXTBOOK_LAMS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)   # the textbook factor's own lambda sweep (pairs and one source)
SAME_TOL_DEG = 1e-9                  # the replica must return the bench's angles exactly
EXAMPLE_CELL = "reuse15"             # the worked example: this cell's dev scene whose pull is nearest the median
EXAMPLE_ITERS = (1, 2, 5, 10)        # ... its spectrum after these iterations, and at the end
DB_FLOOR = -60.0                     # the example's spectra, in dB re their peak, down to this


def core(mf, Y_in, Phi, gamma_init, lam, p, max_iters, textbook=False, log=None):
    """cArray.MFOCUSS_Core as hof_doa.HofDOA.mfocuss_core ports it, with a constant lambda and p; textbook=True swaps
    Hof's factor sqrt(s)/(s + sqrt(lambda)) for s/(s^2 + lambda). log: per iteration, the power of each atom."""
    normFactor = mf.nf_rms / np.sqrt(np.mean(np.abs(Y_in) ** 2))
    Y = Y_in * normFactor
    N, G = Phi.shape
    L = Y.shape[1]
    gamma = np.array(gamma_init, float)
    mu = np.zeros((G, L), complex)
    count = 0
    normY = np.linalg.norm(Y, "fro")
    dfro_prev = np.inf
    buf = np.full(mf.dfro_buffer_length, np.inf)
    index = gamma > mf.prune_gamma_th
    while True:
        index = gamma > mf.prune_gamma_th
        m = int(index.sum())
        g = np.sqrt(gamma[index])
        PhiG = Phi[:, index] * g[None, :]
        if m == 0 or not np.all(np.isfinite(PhiG)):
            break
        U, S, Vh = np.linalg.svd(PhiG, full_matrices=False)
        if textbook:
            fac = S / (S ** 2 + lam)
        else:
            dS = np.sqrt(S) if len(S) > 1 else S[:1]
            fac = dS / (dS ** 2 + np.sqrt(lam) + mf.svd_floor)
        Xi = g[:, None] * (Vh.conj().T @ (U[:, :min(N, m)] * fac[None, :]).conj().T)
        muGal = Xi @ Y
        muGal = muGal / np.linalg.norm(Phi[:, index] @ muGal, "fro") * normY
        mu_old = mu
        mu = np.zeros_like(mu_old)
        mu[index] = muGal
        gamma[index] = (np.sum(np.abs(muGal) ** 2, axis=1) / L) ** (1 - p / 2)
        count += 1
        if log is not None:
            log.append(np.sum(np.abs(mu) ** 2, axis=1) / L)
        if count >= max_iters:
            break
        with np.errstate(divide="ignore", invalid="ignore"):
            dfro = np.linalg.norm(mu_old - mu, "fro") / np.linalg.norm(mu_old, "fro")
            buf = np.concatenate([buf[1:], [abs(dfro - dfro_prev)]])
        if dfro < mf.epsilon and np.all(buf < mf.dfro_buffer_th):
            break
        dfro_prev = dfro
    X = np.zeros((G, L), complex)
    if index.any():
        X[index] = mu[index] / normFactor
    else:
        X[:] = np.nan
    return X, count


def run(mf, x, M, lam=None, p=None, max_iters=None, textbook=False, uniform=False, log=None):
    """HofDOA.mfocuss with core() in place of mfocuss_core: (angles, iterations used)."""
    if mf._skip_edge_ml(x):
        return np.array([]), 0
    lam_s, p_s = mf.mfocuss_schedules(x, M)
    lam = float(lam_s[0]) if lam is None else lam
    p = float(p_s[0]) if p is None else p
    s = bf_spectrum(x, mf.Af)
    gamma_init = np.full_like(s, 1.0 / np.sqrt(len(s))) if uniform else s / np.sqrt(np.sum(np.abs(s) ** 2))
    X, count = core(mf, x, mf.Af, gamma_init, lam, p, mf.max_iters if max_iters is None else max_iters, textbook, log)
    pw = np.abs(np.sum(np.abs(X) ** 2, axis=1) / X.shape[1])
    pw[pw == 0] = EPS
    spec = 10 * np.log10(pw)
    valid = np.abs(mf.az) <= mf.cone_deg
    pk, doa = mf._peaks(spec[valid], valid, M, mf.min_dist)
    if np.any(np.isin(doa, mf.az[[0, -1]])):
        return np.array([]), count
    return np.sort(doa[~(pk < mf.mf_power_th_db)]), count


def variants():
    v = {"as on the bench": {}, "uniform start for γ": dict(uniform=True),
         f"{LONG_ITERS} iterations": dict(max_iters=LONG_ITERS)}
    v.update({f"textbook factor, λ = {l:g}": dict(textbook=True, lam=l) for l in TEXTBOOK_LAMS})
    return v


def run_cell(scen):
    mf = E.HOF["mfocuss"]
    M = E.SCEN[scen][0]
    sc = R.dev_scenes(scen)
    V = variants()
    rows = {k: [] for k in V}
    iters = []
    for gt, x, _ in sc:
        for k, kw in V.items():
            est, n_it = run(mf, x, M, **kw)
            rows[k].append(R.score(est, gt))
            if k == "as on the bench":
                assert np.allclose(np.sort(est), np.sort(mf.mfocuss(x, M)), atol=SAME_TOL_DEG), "replica differs"
                iters.append(n_it)
    it = np.array(iters)
    return dict(M=M, rows={k: R.summary(v) for k, v in rows.items()},
                iters=dict(median=float(np.median(it)), at_cap=int(np.sum(it >= mf.max_iters)), n=len(it)))


def example():
    """The worked example: the EXAMPLE_CELL dev scene whose separation loss is nearest the cell's median."""
    mf = E.HOF["mfocuss"]
    sc = R.dev_scenes(EXAMPLE_CELL)
    M = E.SCEN[EXAMPLE_CELL][0]
    lost = []
    for gt, x, _ in sc:
        est, _ = run(mf, x, M)
        lost.append(R.score(est, gt)[3])
    lost = np.array(lost)
    k = int(np.nanargmin(np.abs(lost - np.nanmedian(lost))))
    gt, x, snr = sc[k]
    out = dict(cell=EXAMPLE_CELL, index=k, gt=gt.tolist(), snr_db=float(snr))
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), sharey=True)
    lam_tb = None
    for ax, (name, kw) in zip(axes, (("Hof's factor, as on the bench", {}),
                                     ("textbook factor", dict(textbook=True)))):
        if kw:
            lam_tb = min(TEXTBOOK_LAMS, key=lambda l: abs(np.log10(l) - np.log10(mf.pair_lambda)))
            kw = dict(kw, lam=lam_tb)
        log = []
        est, n_it = run(mf, x, M, log=log, **kw)
        s = bf_spectrum(x, mf.Af)
        curves = [("beamscan (γ's start)", s)] + [(f"iteration {i}", log[i - 1]) for i in EXAMPLE_ITERS if i <= len(log)]
        curves.append((f"iteration {len(log)} (the end)", log[-1]))
        shades = plt.cm.Blues(np.linspace(0.35, 1.0, len(curves)))
        for (lab, c), col in zip(curves, shades):
            c = np.maximum(10 * np.log10(np.maximum(c, EPS) / np.max(c)), DB_FLOOR)
            ax.plot(mf.az, c, color=col, lw=1.3, label=lab)
        for g in gt:
            ax.axvline(g, color="#2E7D32", ls="--", lw=1.2)
        for e in est:
            ax.plot([e], [0], ls="none", marker="D", ms=9, mfc="white", mew=2, color="#2E7D8C")
        ax.set_xlim(min(gt) - 25, max(gt) + 25)
        ax.set_title(f"{name}: peaks {', '.join(f'{e:.1f}°' for e in est)}", fontsize=10.5)
        ax.set_xlabel("angle [deg]; dashed: the truths", fontsize=9.5)
        ax.grid(alpha=0.3)
        out["hof" if not kw else "textbook"] = dict(est=est.tolist(), iters=n_it, lam=kw.get("lam", mf.pair_lambda))
    axes[0].set_ylabel("atom power [dB re its peak]", fontsize=10)
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_IT, dpi=130, bbox_inches="tight")
    # the two factors against the singular value, at the bench's pair lambda
    sv = np.logspace(-3, 2, 400)
    lam = mf.pair_lambda
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.loglog(sv, np.sqrt(sv) / (sv + np.sqrt(lam)), color="#2E7D8C", lw=1.8, label="Hof: √s / (s + √λ)")
    ax.loglog(sv, sv / (sv ** 2 + lam), color="#B4531A", lw=1.8, ls="--", label="textbook: s / (s² + λ)")
    ax.loglog(sv, 1 / sv, color="#999999", lw=1.0, ls=":", label="1/s: no regularization")
    ax.set_xlabel("singular value s of Φ Γ^½", fontsize=10); ax.set_ylabel("the solve's gain on that direction", fontsize=10)
    ax.set_title(f"λ = {lam:g} (the bench's pair λ)", fontsize=10.5)
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_FAC, dpi=130, bbox_inches="tight")
    return out


def main():
    t0 = time.time()
    out = dict(dev_seed=R.DEV_SEED, n=R.N_SCENES, long_iters=LONG_ITERS, textbook_lams=list(TEXTBOOK_LAMS),
               hof_line="C:/GitHub/Hof/DOA1/Code/Classes/cArray.m:6043", cells={})
    out["example"] = example()
    print("example", json.dumps(out["example"]), flush=True)
    for scen in CELLS:
        out["cells"][scen] = run_cell(scen)
        c = out["cells"][scen]
        print(scen, json.dumps({k: (round(v["gospa"], 2), round(v["md_pct"], 1), v["sep_lost_median"]) for k, v in c["rows"].items()},
                               ensure_ascii=False), c["iters"], f"[{time.time() - t0:.0f} s]", flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"wrote {OUT}\nDONE {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
