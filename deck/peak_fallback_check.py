"""Before/after for the ML-beamscan and classical-MUSIC pair pickers (deck slide data).

Both pickers used to pad a pair with the top-M grid VALUES when the spectrum held fewer separated
peaks than sources: two neighbouring cells of ONE peak, 0.2 deg apart, i.e. a second source the
spectrum does not contain. cArray's findpeaks(..., 'NPeaks', M, 'MinPeakDistance', ...) returns UP TO
M peaks instead. This scores both pickers on the SAME evaluation scenes of every pair cell.

    python deck/peak_fallback_check.py     -> data/simulations/results/peak_fallback.json
"""
import sys, json, warnings
warnings.filterwarnings("ignore")
sys.argv = [sys.argv[0]]                      # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
from scipy.signal import find_peaks
import deck.eval_150 as E
from deck.doa_scenes import score_scene, gospa_sets

OUT = r"c:/GitHub/DUNCS/data/simulations/results/peak_fallback.json"
PAIRS = ("reuse15", "reuse25", "multipath15", "multipath25")


def ml_old(x, M):
    """ml_doa as it was: pad with the top-M grid values when fewer separated peaks exist."""
    p = E.beamscan(x)
    pk, _ = find_peaks(p)
    if len(pk) >= M:
        keep = []
        for i in pk[np.argsort(p[pk])[::-1]]:
            if all(abs(E.MG[i] - E.MG[j]) >= E.ML_MIN_PEAK_SEP_DEG for j in keep):
                keep.append(i)
            if len(keep) == M:
                break
        if len(keep) == M:
            return np.sort(E.MG[np.array(keep)])
    return np.sort(E.MG[np.argsort(p)[::-1][:M]])


def music_old(x, M):
    spec = E.music_spectrum(x, M)
    pk, _ = find_peaks(spec)
    if len(pk) >= M:
        return np.sort(E.MG[pk[np.argsort(spec[pk])[::-1][:M]]])
    return np.sort(E.MG[np.argsort(spec)[::-1][:M]])


TRACE_CLIP_DEG = 90.0                         # eval_150 clips per-source errors here for RMS (all)


def score(fn, scenes, M):
    g, miss, n, short, eall = [], 0, 0, 0, []
    for gt, x in scenes:
        est = fn(x, M)
        _, m_, ng, ea = score_scene(est, gt)
        miss += m_; n += ng; short += len(est) < M
        eall += list(np.clip(ea, 0, TRACE_CLIP_DEG))
        g.append(gospa_sets(est, gt))
    return {"gospa": round(float(np.sqrt(np.mean(np.square(g)))), 2), "md": round(100 * miss / n, 1),
            "rms_all": round(float(np.sqrt(np.mean(np.square(eall)))), 2),
            "short_pct": round(100 * short / len(scenes), 1)}


def main():
    out = {}
    for scen in PAIRS:
        M = E.SCEN[scen][0]
        for cname, _, _ in E.COLUMNS:
            sc = [(gt, x) for gt, x, _ in E.cell_scenes(scen, cname)]
            out[f"{scen}|{cname}"] = {"ML old": score(ml_old, sc, M), "ML new": score(E.ml_doa, sc, M),
                                      "MUSIC old": score(music_old, sc, M), "MUSIC new": score(E.classic_music, sc, M)}
            r = out[f"{scen}|{cname}"]
            print(f"{scen:12s} {cname:14s} ML GOSPA {r['ML old']['gospa']:.2f} -> {r['ML new']['gospa']:.2f} "
                  f"MD {r['ML old']['md']:.1f} -> {r['ML new']['md']:.1f} (short {r['ML new']['short_pct']:.0f} %) | "
                  f"MUSIC GOSPA {r['MUSIC old']['gospa']:.2f} -> {r['MUSIC new']['gospa']:.2f} "
                  f"MD {r['MUSIC old']['md']:.1f} -> {r['MUSIC new']['md']:.1f}", flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()
