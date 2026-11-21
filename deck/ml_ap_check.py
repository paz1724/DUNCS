"""How often alternating-projection ML (eval_150.ml_ap_doa) reaches the joint ML optimum.

On the first scenes of every pair cell, the exhaustive search scores EVERY pair of the same grid (Hof's
0.1-deg ML grid, eval_150.MG) with the same criterion, tr[(A^H A)^-1 A^H R_hat A], at Hof's peak spacing
(eval_150.apart). ML-2D also asks its pair to be a peak of the criterion; on these scenes the best apart pair
is one on 239 of 240 (2026-11-20). AP is a
coordinate ascent, so it can stop where no single angle improves. Writes
data/simulations/results/ml_ap_check.json for the deck.

    python deck/ml_ap_check.py [scenes_per_cell]
"""
import sys, os, json
N_PER_CELL = int(sys.argv[1]) if len(sys.argv) > 1 else 20
sys.argv = [sys.argv[0]]                       # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
import deck.eval_150 as E

OUT = r"c:/GitHub/DUNCS/data/simulations/results/ml_ap_check.json"
SAME_DEG = 1e-6                                # AP and exhaustive picked the same grid pair
MIN_SEP_DEG = E.ML_MIN_PEAK_SEP_DEG          # the joint searches' minimum gap: Hof's (eval_150.apart)


def main():
    same, dist, short = [], [], []
    for scen, (M, *_) in E.SCEN.items():
        if M != 2:
            continue
        for cname, _, _ in E.COLUMNS:
            for _, x, _ in E.cell_scenes(scen, cname, N_PER_CELL):
                F = E.ml2d_criterion(x, E.A)
                i, j = np.indices(F.shape)
                F = np.where((j > i) & E.apart(E.MG[i], E.MG[j]), F, -np.inf)
                b = np.unravel_index(np.argmax(F), F.shape)
                opt = np.sort(E.MG[list(b)])
                ap = np.sort(E.ml_ap_doa(x, 2))
                ia = sorted(int(np.argmin(np.abs(E.MG - a))) for a in ap)
                f_ap = F[ia[0], ia[1]] if np.isfinite(F[ia[0], ia[1]]) else E.ml2d_criterion(x, E.A)[ia[0], ia[1]]
                same.append(bool(np.max(np.abs(ap - opt)) < SAME_DEG))
                dist.append(float(np.max(np.abs(ap - opt))))
                short.append(float(1 - f_ap / F[b]))
    out = {"scenes": len(same), "min_sep_deg": MIN_SEP_DEG, "same_pct": round(100 * float(np.mean(same)), 1),
           "dist_p90_deg": round(float(np.percentile(dist, 90)), 2), "dist_max_deg": round(float(np.max(dist)), 2),
           "shortfall_p90": float(np.percentile(short, 90)), "shortfall_max": float(np.max(short))}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1), f"\nSAVED {OUT}")


if __name__ == "__main__":
    main()
