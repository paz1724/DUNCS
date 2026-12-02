"""How alike two steering vectors are on this array, against their angular gap (2026-11-30: why MFOCUSS (Hof raw) trails).

A sparse solver such as MFOCUSS picks a few dictionary atoms (steering vectors) that explain the snapshots. When two
sources' atoms are nearly parallel, a sparse fit cannot tell one pair from another nearby: it pulls the two peaks
together, or fuses them. The cosine |a(t)^H a(t + gap)| / (|a(t)| |a(t + gap)|) on the bench's recorded steering, over
centres t inside the source cone, says how parallel they are.

    CUDA_VISIBLE_DEVICES=-1 python deck/steering_coherence.py
    -> data/simulations/results/steering_coherence.json, data/simulations/Plots/impl/steering_coherence.png
"""
import os, sys, json
for p in (r"c:/GitHub/DUNCS", r"c:/GitHub/DUNCS/deck", r"c:/GitHub/DUNCS/deck/gui"):
    sys.path.insert(0, p)
os.chdir(r"c:/GitHub/DUNCS")
sys.argv = sys.argv[:1]
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seed_server as S
from doa_scenes import SEP_MAX_DEG, draw_angles

E = S.E
OUT = r"c:/GitHub/DUNCS/data/simulations/results/steering_coherence.json"
FIG = r"c:/GitHub/DUNCS/data/simulations/Plots/impl/steering_coherence.png"
GAPS = np.arange(0.0, 60.0 + 0.5, 0.5)            # [deg]
CENTRE_STEP_DEG = 1.0
CENTRE_HI = 65.0 - SEP_MAX_DEG / 2                 # both angles stay inside the bench's source range
KEY_GAPS = (15.0, 25.0, 40.0)                      # the bench's minimum gaps and its widest


def cosine(a, b):
    return float(np.abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    centres = np.arange(-CENTRE_HI, CENTRE_HI + 1e-9, CENTRE_STEP_DEG)
    C = np.array([[cosine(E.steer(c - g / 2), E.steer(c + g / 2)) for c in centres] for g in GAPS])
    med, lo, hi = np.median(C, axis=1), np.percentile(C, 10, axis=1), np.percentile(C, 90, axis=1)
    at = {f"{g:g}": dict(median=float(med[np.argmin(np.abs(GAPS - g))]), p10=float(lo[np.argmin(np.abs(GAPS - g))]),
                         p90=float(hi[np.argmin(np.abs(GAPS - g))])) for g in KEY_GAPS}
    first_below = lambda v: float(GAPS[np.argmax(med < v)]) if np.any(med < v) else None
    res = dict(centre_range=[float(centres[0]), float(centres[-1])], at_gap=at,
               gap_below_0p9=first_below(0.9), gap_below_0p5=first_below(0.5))
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.fill_between(GAPS, lo, hi, color="#2E7D8C", alpha=0.2, label="10–90 % over the centres")
    ax.plot(GAPS, med, color="#2E7D8C", lw=1.8, label="median")
    for g, ls in zip(KEY_GAPS[:2], ("--", ":")):
        ax.axvline(g, color="#555555", ls=ls, lw=1.1, label=f"bench pairs ≥ {g:g}°")
    ax.set_xlabel("gap between the two angles [deg]", fontsize=10)
    ax.set_ylabel("|cos| between their steering vectors", fontsize=10)
    ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG, dpi=130, bbox_inches="tight")
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
