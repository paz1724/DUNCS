"""GOSPA scoring and an SNR-split report, computed from the stored per-source traces.

WHY GOSPA RATHER THAN OSPA
--------------------------
OSPA (Schuhmacher 2008) normalizes by max(|X|,|Y|), so its value depends on how many sources
happen to be present and a cardinality error is smeared across the whole set. It answers "how
different are these two sets" rather than "how much did localization, missing and false alarms
each cost me".

GOSPA (Rahmathullah, Garcia-Fernandez, Svensson 2017) with alpha = 2 does decompose, exactly:

    GOSPA(c, p)^p = min over assignments [ sum d(x_i, y_j)^p  +  (c^p / 2) * (n_missed + n_false) ]

    localization   sum of assigned distances^p, only over pairs closer than the cutoff
    missed         (c^p / 2) each
    false          (c^p / 2) each

That is the single cost target asked for: RMS-like localization, MD and FA in ONE number, in
degrees, with the three parts recoverable separately. An estimate further than c from every truth
is not "a very large error"; the minimization prefers to call it one miss plus one false alarm,
which is what it physically is.

PARAMETERS CHOSEN HERE
    c = 10 deg   cutoff, matching the detection threshold cap and the MAP budget so all three
                 metrics share one notion of "close enough"
    p = 2        squared distances, so localization keeps its RMS character
    alpha = 2    the decomposable setting; any other value loses the split above

CLOSED FORM IN THIS HARNESS
Every method is handed the true source count, so |Y| = |X| and the Hungarian assignment already
stored in the traces is the optimal one. Under alpha = 2 an assigned pair beyond the cutoff costs
c^p (half miss, half false), so

    GOSPA^p = sum over sources of min(err_i^p, c^p)

which is computable from the per-source errors alone -- no re-run required.

A LIMIT WORTH STATING
Because the source count is GIVEN, a miss always forces a false alarm: the two terms are equal by
construction and FA carries no independent information. GOSPA only separates them once the model
order is estimated rather than supplied. Until then, treat the FA column as a restatement of MD.
"""
import json
from pathlib import Path
import numpy as np

RES = Path(r"C:/GitHub/DUNCS/data/simulations/results")
NPZ = RES / "eval_150_traces.npz"
JSON = RES / "eval_150.json"
GOSPA_C_DEG = 10.0
GOSPA_P = 2
LOW_SNR = (6.0, 10.0)
HIGH_SNR = (20.0, 30.0)
COLS = {"Synth\u2192Synth": "Synth-to-Synth", "Synth\u2192Sim": "Synth-to-Sim", "Sim\u2192Sim": "Sim-to-Sim"}
METHODS = ["ML (beamscan)", "ML-2D (joint)", "MUSIC (classical)", "MFOCUSS", "SPICE (IAA)",
           "SubspaceNet-MUSIC", "DoAFormer", "DU-MFOCUSS"]


def gospa(err, c=GOSPA_C_DEG, p=GOSPA_P):
    """GOSPA per scene, alpha = 2, from per-source errors [scenes, M]. Returns (total, loc, card)."""
    e = np.asarray(err, float)
    if e.ndim == 1:
        e = e[:, None]
    inside = e <= c
    loc = np.where(inside, e ** p, 0.0).sum(axis=1)
    n_bad = (~inside).sum(axis=1)
    card = n_bad * (c ** p)                       # (c^p/2) missed + (c^p/2) false
    return (loc + card) ** (1.0 / p), loc, card, n_bad


def cell(errs, snr, band=None):
    e = np.asarray(errs, float)
    if e.ndim == 1:
        e = e[:, None]
    if band is not None:
        m = (np.asarray(snr) >= band[0]) & (np.asarray(snr) <= band[1])
        if m.sum() == 0:
            return None
        e = e[m]
    tot, loc, card, n_bad = gospa(e)
    n_src = e.size
    return {"gospa": float(np.sqrt(np.mean(tot ** 2))),
            "loc": float(np.sqrt(loc.sum() / max(n_src - n_bad.sum(), 1))),
            "miss_pct": float(100 * n_bad.sum() / n_src),
            "map": float(100 * np.clip(1 - e / GOSPA_C_DEG, 0, 1).mean()),
            "n": int(e.shape[0])}


def main():
    z = np.load(NPZ, allow_pickle=False)
    d = json.loads(JSON.read_text(encoding="utf-8"))
    col = "Sim\u2192Sim"
    ckey = COLS[col]
    print("GOSPA (c=%g deg, p=%d, alpha=2) and MAP, split by SNR. Sim->Sim column, 400 seeds."
          % (GOSPA_C_DEG, GOSPA_P))
    print("GOSPA and loc are degrees, lower better. MAP is %%, higher better.")
    for sc in d["scenarios"]:
        snr = np.asarray(z["%s__%s____snr" % (sc, ckey)], float)
        print()
        print("=" * 104)
        print("%s" % sc.upper())
        print("%-20s | %-28s | %-28s | %s"
              % ("", "LOW SNR 6-10 dB", "HIGH SNR 20-30 dB", "ALL 6-30 dB"))
        print("%-20s | %8s %7s %6s %4s | %8s %7s %6s %4s | %8s %7s %6s"
              % ("method", "GOSPA", "loc", "miss%", "MAP", "GOSPA", "loc", "miss%", "MAP",
                 "GOSPA", "loc", "MAP"))
        for m in METHODS:
            k = "%s__%s__%s" % (sc, ckey, m)
            if k not in z.files:
                continue
            e = z[k]
            lo, hi, al = cell(e, snr, LOW_SNR), cell(e, snr, HIGH_SNR), cell(e, snr)
            f = lambda r: ("%8.2f %7.2f %5.0f%% %4.0f" % (r["gospa"], r["loc"], r["miss_pct"], r["map"])) if r else " " * 26
            print("%-20s | %s | %s | %8.2f %7.2f %5.0f"
                  % (m, f(lo), f(hi), al["gospa"], al["loc"], al["map"]))
        print("   seeds: low %d, high %d, all %d"
              % (cell(z["%s__%s__%s" % (sc, ckey, METHODS[0])], snr, LOW_SNR)["n"],
                 cell(z["%s__%s__%s" % (sc, ckey, METHODS[0])], snr, HIGH_SNR)["n"],
                 cell(z["%s__%s__%s" % (sc, ckey, METHODS[0])], snr)["n"]))


if __name__ == "__main__":
    main()
