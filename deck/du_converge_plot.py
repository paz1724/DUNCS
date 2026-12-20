"""DU-MFOCUSS's lambda_k and p_k: the deployed cosine form against option B, the converging form (2026-12-18), and
MFOCUSS's own, per regime: the median over the same synthetic validation scenes as deck/du_layer_sweep.py.

The user (2026-12-18): "for one source at the end we will need lambda to be high, but for 2 sources we would want it
to converge to a small value"; then "implement option B with the penalty". Option B lost on pairs and was not adopted
(data/simulations/results/du_converge_compare_synth.json); this figure shows what it learned.

    python deck/du_converge_plot.py [n_scenes]      -> data/simulations/Plots/du_layer_sweep/forms_synth.png
"""
import sys
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200      # validation scenes per regime (pairs: equal per pair type)
sys.argv = [sys.argv[0]]
sys.path.insert(0, r"c:/GitHub/DUNCS")
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
import deck.train_du_hof as T
from src.models_pack.du_hof_mfocuss import DUHofMFOCUSS

W = Path(r"C:/GitHub/DUNCS/data/weights")
COS, CONV = W / "du_hof_150MHz_synth.json", W / "du_hof_150MHz_synth_converge.json"
OUT = Path(r"C:/GitHub/DUNCS/data/simulations/Plots/du_layer_sweep/forms_synth.png")
DU_COL, B_COL, MF_COL = "#8970CE", "#2E7D9A", "#9E2B2B"   # the Explorer's DU and MFOCUSS colours; option B


def scenes(VA, M):
    va = [s for s in VA if len(s[1]) == M]
    if M == 2:                                            # the same number of each pair type, as the sweep
        kinds = sorted({k for _, _, k in va})
        return [s for k in kinds for s in [t for t in va if t[2] == k][: N // len(kinds)]]
    return va[:N]


def main():
    E = T._load_bench()
    _, VA = T.build_sets(E)
    dus = {}
    for name, f in (("cos", COS), ("conv", CONV)):
        dus[name] = DUHofMFOCUSS(E.mfocuss_hof(), n_basis=T.N_BASIS)
        dus[name].load(str(f))
    picks = json.loads(CONV.with_name(CONV.stem + "_log.json").read_text())["regimes"]   # option B's pick per regime
    K = dus["cos"].hof.max_iters
    k = np.arange(1, K + 1)
    fig, axs = plt.subplots(2, 2, figsize=(14, 7.5), sharex=True, constrained_layout=True)
    for j, M in enumerate((1, 2)):
        va = scenes(VA, M)
        med = {n: np.median(np.array([du.schedules(x, M) for x, _, _ in va], float), axis=0) for n, du in dus.items()}
        med["mf"] = np.median(np.array([dus["cos"].hof.mfocuss_schedules(x, M) for x, _, _ in va], float), axis=0)
        for i, name in enumerate(("λ", "p")):
            ax = axs[i, j]
            ax.semilogy(k, med["cos"][i], "-h", color=DU_COL, ms=5, lw=1.8, label="deployed: cosine series")
            ax.semilogy(k, med["conv"][i], "-^", color=B_COL, mfc="white", ms=5, lw=1.8,
                        label="option B: start → end (not adopted)")
            ax.semilogy(k, med["mf"][i], ":D", color=MF_COL, mfc="white", ms=4, lw=1.2, label="MFOCUSS's own")
            ax.axhline(1, color="#222", ls=":", lw=1)
            ax.set_ylabel(f"{name}_k, median over scenes (log)")
            ax.grid(alpha=0.3)
            fell_back = not np.any(np.asarray(dus["conv"].theta[M]))   # no candidate qualified: B is MFOCUSS here
            if i == 0:
                ax.set_title(f"{'one source' if M == 1 else 'two sources'}: {len(va)} synthetic validation scenes"
                             + (f"\noption B's pick: {picks[str(M)]['pick']}, its line under MFOCUSS's" if fell_back
                                else ""), loc="left", fontsize=10)
            else:
                ax.set_xlabel("layer k (one MFOCUSS iteration)")
    axs[0, 0].legend(fontsize=9, loc="lower left")
    fig.suptitle("DU-MFOCUSS's λ_k and p_k: the deployed form against option B (dotted black: the bound 1)", fontsize=12)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110)
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
