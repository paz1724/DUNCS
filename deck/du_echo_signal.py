"""Echo signals for DU's prior refinement, on the DEV scenes of deck/du_prior_refine_own.py (2026-11-24).

The user (2026-11-24) chose "Find a better signal": on DataSim multipath the refinement moves DU's angles away from
the truth (the ML fit is biased by unmodelled echoes), while on reuse and on synthetic multipath it helps, and the
coherence at either angle set cannot tell these apart (du_prior_refine_own.json: no setting passes). Echoes leave
power outside the M-source subspace, so R's (M+1)-th eigenvalue stands above the noise eigenvalues. Per dev scene,
in du_prior_refine_own's row order (its jobs: seed, pairing, then worker slices sc[i::WORKERS]):
  lam    the eigenvalues of R = x x^H / T, descending;
  s_gap  lam[M] / mean(lam[M+1:]), the first eigenvalue past M sources against the rest (1 ~ noise only);
  s_res  sum(lam[M:]) / tr R, the share of power outside the M-dimensional signal subspace;
  mdl    the MDL source count (Wax-Kailath) from lam with T snapshots.
No DU, no MFOCUSS: the scenes only. Writes data/simulations/results/du_echo_signal.npz (aligned with
du_prior_refine_own_rows.pkl; kind, M and pairing are checked row by row).

    python deck/du_echo_signal.py [n_per_pairing_per_seed] [workers]
"""
import sys, os, pickle
N_PER = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
sys.argv = [sys.argv[0]]
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
import deck.du_refine_gate as G

ROWS = r"c:/GitHub/DUNCS/data/simulations/results/du_prior_refine_own_rows.pkl"
OUT = r"c:/GitHub/DUNCS/data/simulations/results/du_echo_signal.npz"


def mdl(lam, T):
    """Wax-Kailath MDL source count from descending eigenvalues."""
    N = len(lam)
    best, kbest = np.inf, 0
    for k in range(N):
        tail = lam[k:]
        g, a = np.exp(np.mean(np.log(np.maximum(tail, 1e-300)))), np.mean(tail)
        v = -T * (N - k) * np.log(g / a) + 0.5 * k * (2 * N - k) * np.log(T)
        if v < best:
            best, kbest = v, k
    return kbest


def main():
    G._init()
    rows = pickle.load(open(ROWS, "rb"))
    out = {k: [] for k in ("lam", "s_gap", "s_res", "mdl", "M")}
    n = 0
    for seed in G.DEV_SEEDS:
        for name, dom, datasim in G.PAIRINGS:
            sc = G._scenes(name, datasim, N_PER, seed)
            for i in range(WORKERS):
                for x, gt, kind in sc[i::WORKERS]:
                    r = rows[n]
                    M = len(gt)
                    assert (r["seed"], r["pairing"], r["kind"], r["M"]) == (seed, name, kind, M), (n, r["kind"], kind)
                    R = (x @ x.conj().T) / x.shape[1]
                    lam = np.sort(np.real(np.linalg.eigvalsh(R)))[::-1]
                    out["lam"].append(lam)
                    out["s_gap"].append(float(lam[M] / np.mean(lam[M + 1:])) if M + 1 < len(lam) else np.nan)
                    out["s_res"].append(float(np.sum(lam[M:]) / np.sum(lam)))
                    out["mdl"].append(mdl(lam, x.shape[1]))
                    out["M"].append(M)
                    n += 1
    assert n == len(rows), (n, len(rows))
    np.savez_compressed(OUT, **{k: np.asarray(v) for k, v in out.items()})
    print(f"{n} dev scenes aligned with the cached rows; SAVED {OUT}")


if __name__ == "__main__":
    main()
