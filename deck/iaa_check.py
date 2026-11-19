"""Why Hof IAA misses single sources on this array, and that no IAA variant fixes it (deck slide data).

On single sources Hof IAA puts its peak 20-35 deg outward of the truth on ~5% of scenes, at low SNR. Its
port matches MATLAB scene for scene (hof_parity), so this asks whether the ALGORITHM does it here:
  1. IAA variants on DEV single-source scenes (the bench recipe, seeds + lite_journey.DEV_OFFSET): Hof's
     IAA, run to convergence, on a coarse grid, and textbook IAA with N noise atoms (B = [A, I], every
     column's power from IAA's own update; Yardibi et al., IEEE TAES 2010). ML is the reference.
  2. An ideal 5-element ULA at this array's spacing (d/lambda = IDEAL_SPACING[0]) and at half a wavelength:
     the same failure appears on the short ideal array and vanishes at lambda/2.

    python deck/iaa_check.py     -> data/simulations/results/iaa_check.json
"""
import sys, json, warnings
warnings.filterwarnings("ignore")
sys.argv = [sys.argv[0]]                      # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
import deck.eval_150 as E
from deck.lite_journey import dev_scenes, DEV_OFFSET, NDEV
from deck.doa_scenes import score_scene, gospa_sets
from src.methods_pack.hof_doa import HofDOA, bf_spectrum

OUT = r"c:/GitHub/DUNCS/data/simulations/results/iaa_check.json"
COL = "Synth\u2192Synth"
CONVERGED_ITERS = 300           # "run to convergence": Hof stops at sIAA.Niters = 10
COARSE_STEP = 20                # every 20th point of Hof's 0.1-deg grid: a 2-deg grid
NOISE_ATOM_ITERS = 30
IDEAL_N = 5
IDEAL_SPACING = (0.23, 0.5)     # d / lambda: this array (0.460 m at 150 MHz) and half a wavelength
IDEAL_POINTS = ((6.0, 7.0), (10.0, 6.5), (15.0, 10.0), (30.0, 20.0))   # (azimuth deg, per-element SNR dB)
IDEAL_DRAWS = 150
IDEAL_SEED = 1
MISS_DEG = 10.0                 # the bench's single-source miss threshold (score_scene cap)


def iaa_noise_atoms(h, x, M, iters=NOISE_ATOM_ITERS):
    """Textbook IAA with noise atoms: the dictionary gains the N identity columns."""
    A = h.Af; N, G = A.shape
    B = np.concatenate([A, np.eye(N)], axis=1)
    P = np.sum(np.abs(B.conj().T @ x) ** 2, 1)                    # periodogram start
    for _ in range(iters):
        Ri = np.linalg.inv((B * P) @ B.conj().T)
        s = (B.conj().T @ Ri @ x) / np.real(np.sum(B.conj() * (Ri @ B), 0))[:, None]
        P = np.sum(np.abs(s) ** 2, 1)
    X = 10 * np.log10(P[:G]); X = X - X.max() + np.max(10 * np.log10(bf_spectrum(x, A)))
    return h._read_db(X, M, 0.0)


def score(f, sc):
    miss = ng = 0; e = []; g = []; outward = []
    for gt, x in sc:
        d = f(x, len(gt))
        ee, nm, n, _ = score_scene(d, gt)
        miss += nm; ng += n; e += list(np.atleast_1d(ee)); g.append(gospa_sets(d, gt))
        if nm and len(d):                                         # where a missed source's peak went
            outward.append(float((d[0] - gt[0]) * np.sign(gt[0])))
    return {"md_pct": round(100 * miss / ng, 1), "rms_detected": round(float(np.sqrt(np.mean(np.square(e)))), 2),
            "gospa": round(float(np.sqrt(np.mean(np.square(g)))), 2),
            "miss_median_outward_deg": round(float(np.median(outward)), 1) if outward else None}


def ideal(spacing, rng):
    az = E.HOF_AZ
    ph = np.exp(2j * np.pi * spacing * np.arange(IDEAL_N)[:, None] * np.sin(np.deg2rad(az))[None, :])
    h = HofDOA(ph, az, E.FRONT[1])
    res = []
    for theta, snr in IDEAL_POINTS:
        a = ph[:, np.argmin(np.abs(az - theta))]
        bad = {"iaa": 0, "ml": 0}
        for _ in range(IDEAL_DRAWS):
            s = np.exp(2j * np.pi * rng.random(E.T))
            x = 10 ** (snr / 20) * a[:, None] * s[None, :] + \
                (rng.standard_normal((IDEAL_N, E.T)) + 1j * rng.standard_normal((IDEAL_N, E.T))) / np.sqrt(2)
            for k, f in (("iaa", h.iaa), ("ml", h.ml)):
                d = np.atleast_1d(f(x, 1))
                bad[k] += (np.min(np.abs(d - theta)) if d.size else np.inf) > MISS_DEG
        res.append(dict(az=theta, snr_db=snr, **{f"{k}_miss_pct": round(100 * v / IDEAL_DRAWS, 1) for k, v in bad.items()}))
        print(f"ideal d/lambda={spacing}: {res[-1]}", flush=True)
    return res


def main():
    h = E.HOF["iaa"]
    conv = HofDOA(E.HOF_PHASOR, E.HOF_AZ, E.FRONT[1], iaa_iters=CONVERGED_ITERS)
    coarse = HofDOA(E.HOF_PHASOR[:, ::COARSE_STEP], E.HOF_AZ[::COARSE_STEP], E.FRONT[1])
    sc = list(dev_scenes("single", COL))
    out = {"meta": {"dev_offset": DEV_OFFSET, "n": NDEV, "column": COL, "converged_iters": CONVERGED_ITERS,
                    "coarse_grid_deg": round(COARSE_STEP * float(E.HOF_AZ[1] - E.HOF_AZ[0]), 2),
                    "noise_atom_iters": NOISE_ATOM_ITERS, "ideal_n": IDEAL_N, "ideal_draws": IDEAL_DRAWS,
                    "miss_deg": MISS_DEG},
           "single_dev": {}, "ideal": {}}
    for name, f in (("Hof IAA", h.iaa), ("IAA to convergence", conv.iaa), ("IAA, coarse grid", coarse.iaa),
                    ("IAA + noise atoms", lambda x, M: iaa_noise_atoms(h, x, M)), ("ML", E.HOF["ml"].ml)):
        out["single_dev"][name] = score(f, sc)
        print(f"{name:20s} {out['single_dev'][name]}", flush=True)
    rng = np.random.default_rng(IDEAL_SEED)
    for sp in IDEAL_SPACING:
        out["ideal"][f"{sp:g}"] = ideal(sp, rng)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()
