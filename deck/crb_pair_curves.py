"""Why the CRLB rises with a second source (2026-11-29, the user: "why the crlb gets worse when there is reuse?").

The bench's per-source bound (eval_150.crb_scene's deterministic CRB) on the bench's steering and scaling, with the
expected waveform covariance instead of one realization's:
    F = (2T / sigma^2) Re[(D^H P_perp D) * Ps^T],   CRB_m = sqrt([F^-1]_mm)
for one source, and for a pair against its separation and against the SNR:
  * reuse: independent waveforms, equal power, and with the weaker source at the bench's lowest power ratio;
  * multipath: waveforms correlated at the bench's rho, equal power.
P_perp removes the part of each source's angle derivative that the other source's steering vector can explain: on
this 0.92-wavelength aperture the two steering vectors are nearly parallel at 15-40 deg, so little is left.

    CUDA_VISIBLE_DEVICES=-1 python deck/crb_pair_curves.py
    -> data/simulations/results/crb_pair_curves.json, data/simulations/Plots/impl/crb_pair_curves.png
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
from doa_scenes import SNR_DB_RANGE, SNR_REF_ELEMENT, RHO_PARTIAL, POWER_IMBALANCE, SEP_MAX_DEG

E = S.E
OUT = r"c:/GitHub/DUNCS/data/simulations/results/crb_pair_curves.json"
FIG = r"c:/GitHub/DUNCS/data/simulations/Plots/impl/crb_pair_curves.png"
T = int(E.T)
CENTRE_DEG = 0.0                                   # the pair sits at centre -/+ separation / 2
SNR_MID_DB = float(np.mean(SNR_DB_RANGE))          # panel (a)'s SNR: the middle of the bench's draw
SEP_DEG = np.arange(4.0, SEP_MAX_DEG + 0.25, 0.25)  # panel (a)'s separations
SEP_B_DEG = 20.0                                   # panel (b)'s separation
SNR_DB = np.linspace(*SNR_DB_RANGE, 49)            # panel (b)'s SNRs
P_WEAK = POWER_IMBALANCE[0]                        # reuse's weakest draw of the weaker source's power
GAPS = (15.0, 25.0)                                # the bench's two minimum separations
DERIV_STEP_DEG = 0.05                              # as eval_150.crb_scene


def a_n(theta):
    """The steering vector as make_scene scales it: |a_ref| = 1."""
    a = np.asarray(E.steer(theta))
    return a / np.abs(a[SNR_REF_ELEMENT])


def crb(angles, powers, rho, snr_db):
    """Per-source deterministic CRB [deg]: unit noise, waveform covariance g^2 diag(sqrt p) [[1, rho], [rho, 1]]
    diag(sqrt p), g = SNR amplitude over the strongest source's power (make_scene's scaling)."""
    ang = np.atleast_1d(angles).astype(float)
    p = np.atleast_1d(powers).astype(float)
    g2 = 10 ** (snr_db / 10) / np.max(p)
    G = np.array([[1.0, rho], [rho, 1.0]])[:len(ang), :len(ang)]
    Ps = g2 * np.sqrt(np.outer(p, p)) * G
    A = np.stack([a_n(t) for t in ang], axis=1)
    D = np.stack([(a_n(t + DERIV_STEP_DEG) - a_n(t - DERIV_STEP_DEG)) / (2 * np.deg2rad(DERIV_STEP_DEG)) for t in ang],
                 axis=1)
    Pp = np.eye(A.shape[0]) - A @ np.linalg.pinv(A)
    F = 2.0 * T * np.real((D.conj().T @ Pp @ D) * Ps.T)
    return np.rad2deg(np.sqrt(np.diag(np.linalg.inv(F))))


def pair(sep, **kw):
    return crb([CENTRE_DEG - sep / 2, CENTRE_DEG + sep / 2], **kw)


CASES = {  # name: (powers of (first, second), rho, which source's bound to plot)
    "reuse, equal power": ((1.0, 1.0), 0.0, 0),
    f"reuse, weaker source at {P_WEAK:g}× power": ((P_WEAK, 1.0), 0.0, 0),
    f"multipath, ρ = {RHO_PARTIAL:g}": ((1.0, 1.0), RHO_PARTIAL, 0),
}
STYLE = {"one source": ("#333333", "-", "o"), "reuse, equal power": ("#1f77b4", "-", "s"),
         f"reuse, weaker source at {P_WEAK:g}× power": ("#2ca02c", "--", "^"),
         f"multipath, ρ = {RHO_PARTIAL:g}": ("#d95f02", "-.", "D")}
MARK_EVERY = 16                                    # a marker every this many points (shape, not colour alone)


def main():
    one_mid = float(crb([CENTRE_DEG], [1.0], 0.0, SNR_MID_DB)[0])
    a_curves = {n: [float(pair(s, powers=p, rho=r, snr_db=SNR_MID_DB)[k]) for s in SEP_DEG] for n, (p, r, k) in CASES.items()}
    b_curves = {"one source": [float(crb([CENTRE_DEG], [1.0], 0.0, x)[0]) for x in SNR_DB]}
    b_curves.update({n: [float(pair(SEP_B_DEG, powers=p, rho=r, snr_db=x)[k]) for x in SNR_DB]
                     for n, (p, r, k) in CASES.items()})
    at = lambda n, s: a_curves[n][int(np.argmin(np.abs(SEP_DEG - s)))]
    res = dict(T=T, centre_deg=CENTRE_DEG, snr_mid_db=SNR_MID_DB, one_source=one_mid,
               at_sep={n: {f"{s:g}": at(n, s) for s in GAPS + (SEP_MAX_DEG,)} for n in CASES},
               ratio_to_one={n: {f"{s:g}": at(n, s) / one_mid for s in GAPS + (SEP_MAX_DEG,)} for n in CASES},
               sep_b_deg=SEP_B_DEG, snr_db=SNR_DB.tolist(), b=b_curves,
               low_over_high={n: v[0] / v[-1] for n, v in b_curves.items()})
    fig, ax = plt.subplots(1, 2, figsize=(13.0, 4.8))
    ax[0].axhline(one_mid, color=STYLE["one source"][0], ls="-", lw=1.4, label="one source")
    for n, v in a_curves.items():
        c, ls, mk = STYLE[n]
        ax[0].plot(SEP_DEG, v, color=c, ls=ls, lw=1.6, marker=mk, markevery=MARK_EVERY, ms=6, mfc="white", label=n)
    for g in GAPS:
        ax[0].axvspan(g, SEP_MAX_DEG, color="#999999", alpha=0.08)
        ax[0].text(g + 0.3, ax[0].get_ylim()[0] if False else one_mid * 1.15, f"bench ≥{g:g}°", fontsize=8, color="#555555")
    ax[0].set_yscale("log"); ax[0].set_xlabel("pair separation [deg]", fontsize=10)
    ax[0].set_ylabel("CRLB per source [deg], log", fontsize=10)
    ax[0].set_title(f"(a) Against separation, SNR {SNR_MID_DB:g} dB, T = {T}", fontsize=11)
    for n, v in b_curves.items():
        c, ls, mk = STYLE[n]
        ax[1].plot(SNR_DB, v, color=c, ls=ls, lw=1.6, marker=mk, markevery=MARK_EVERY, ms=6, mfc="white", label=n)
    ax[1].set_yscale("log"); ax[1].set_xlabel("SNR per element [dB]", fontsize=10)
    ax[1].set_title(f"(b) Against SNR, pair {SEP_B_DEG:g}° apart", fontsize=11)
    for a in ax:
        a.grid(alpha=0.3, which="both")
        a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(FIG, dpi=130, bbox_inches="tight")
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("one_source", "at_sep", "ratio_to_one", "low_over_high")}, indent=1,
                     ensure_ascii=False))
    print(f"wrote {OUT}\nwrote {FIG}")


if __name__ == "__main__":
    main()
