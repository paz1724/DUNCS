"""DU-MFOCUSS's lambda and p against the user's bounds, 0 < lambda_k, p_k < 1 (2026-12-18).

For each training domain and regime, the schedule DU feeds MFOCUSS over all K layers and every lambda^0 the wrapped
MFOCUSS can start from (pairs: the pair lambda; one source: each Lambda-stage bucket), for:
  * "old": the factor form deployed until 2026-12-17 (data/weights/pre_bounds): lambda^0 e^{B th}, min(p^0 e^{B th}, 1);
  * "new": the deployed weights (src/models_pack/du_hof_mfocuss.py): sigmoid(logit v^0 + Delta).
Writes data/simulations/results/du_bounds_check.json, which the decks read.

    python deck/du_bounds_check.py
"""
import sys, json, types
from pathlib import Path
REPO = Path(r"C:/GitHub/DUNCS")
sys.path.insert(0, str(REPO))
import numpy as np
from src.models_pack.du_hof_mfocuss import DUHofMFOCUSS
from src.methods_pack.hof_doa import LAMBDA_BUCKETS

OUT = REPO / "data/simulations/results/du_bounds_check.json"
OLD = REPO / "data/weights/pre_bounds"
NEW = REPO / "data/weights"
P0 = 0.01                       # HofDOA's p_init = p_min_th: MFOCUSS's p in every layer
SMALL_P = 1e-4                  # "p near 0": the old schedule's layers below this
DRAWS, DRAW_SEED, DRAW_MAX = 2000, 7, 1e3   # random coefficient sets: |theta| up to DRAW_MAX x 10^{-3..0}


def stats(lam, p):
    """lam, p: [starts x K]. The ranges and how often each meets or breaks the bounds."""
    return dict(lam_min=float(lam.min()), lam_max=float(lam.max()), p_min=float(p.min()), p_max=float(p.max()),
                lam_ge1_share=float(np.mean(lam >= 1)), lam_le0=int(np.sum(lam <= 0)),
                p_eq1_layers=int(np.sum(np.all(p >= 1, axis=0))), p_ge1_share=float(np.mean(p >= 1)),
                p_small_layers=int(np.sum(np.all(p < SMALL_P, axis=0))),
                inside=bool(np.all((lam > 0) & (lam < 1) & (p > 0) & (p < 1))),
                one_minus_max=float(1 - max(lam.max(), p.max())))


def main():
    out = dict(small_p=SMALL_P, p0=P0, buckets=list(LAMBDA_BUCKETS), domains={})
    for d in ("synth", "datasim"):
        old = json.loads((OLD / f"du_hof_150MHz_{d}.json").read_text())
        new = json.loads((NEW / f"du_hof_150MHz_{d}.json").read_text())
        a = new["anchor"]
        hof = types.SimpleNamespace(max_iters=new["K"], pair_lambda=a["pair_lambda"], lambda_stage=a["lambda_stage"])
        du = DUHofMFOCUSS(hof, n_basis=new["n_basis"])
        du.theta = {int(m): np.asarray(v, float) for m, v in new["theta"].items()}
        du.s_max = float(new["s_max"])
        assert new.get("form") in du.FORMS, f"{d}: deployed weights are not in a bounded form {du.FORMS}"
        B = du.basis
        out["domains"][d] = {}
        for M, lam0s in ((1, LAMBDA_BUCKETS), (2, (a["pair_lambda"],))):
            th = np.asarray(old["theta"][str(M)], float)
            lo = np.array([l0 * np.exp(B @ th[0]) for l0 in lam0s])
            po = np.tile(np.minimum(P0 * np.exp(B @ th[1]), old["p_max"]), (len(lam0s), 1))
            s_l, s_p = du.shifts(M)
            ln = np.array([du.bounded(l0, s_l) for l0 in lam0s])
            pn = np.tile(du.bounded(P0, s_p), (len(lam0s), 1))
            out["domains"][d][str(M)] = dict(old=stats(lo, po), new=stats(ln, pn), K=du.K, starts=len(lam0s),
                                            s_max=du.s_max)
    # any coefficients stay inside: random draws, both regimes, every start lambda^0
    rng = np.random.default_rng(DRAW_SEED)
    lo, hi, bad = 1.0, 0.0, 0
    for _ in range(DRAWS):
        th = rng.uniform(-DRAW_MAX, DRAW_MAX, 2 * du.n_basis) * 10.0 ** rng.integers(-3, 1)
        for M, lam0s in ((1, LAMBDA_BUCKETS), (2, (a["pair_lambda"],))):
            s_l, s_p = du.shifts(M, th)
            v = np.concatenate([du.bounded(np.array(lam0s)[:, None], s_l[None, :]).ravel(), du.bounded(P0, s_p)])
            lo, hi, bad = min(lo, v.min()), max(hi, v.max()), bad + int(not np.all((v > 0) & (v < 1)))
    out["random_theta"] = dict(draws=DRAWS, max_abs=DRAW_MAX, violations=bad, min=float(lo), one_minus_max=float(1 - hi))
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"random theta: {DRAWS} draws, {bad} violations, min {lo:.2e}, 1 - max {1 - hi:.2e}")
    for d, r in out["domains"].items():
        for M, v in r.items():
            o, n = v["old"], v["new"]
            print(f"{d} M={M}: old lambda {o['lam_min']:.2g}..{o['lam_max']:.2g} (>=1: {100 * o['lam_ge1_share']:.0f} %), "
                  f"p {o['p_min']:.2g}..{o['p_max']:.2g} (=1 on {o['p_eq1_layers']} layers) | new lambda "
                  f"{n['lam_min']:.2g}..{n['lam_max']:.6g}, p {n['p_min']:.2g}..{n['p_max']:.6g}, inside {n['inside']}")
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
