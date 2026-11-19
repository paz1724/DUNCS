"""Our scene generator + Hof ports vs Hof's OWN MATLAB simulation, one source on an az x SNR grid.

    matlab -batch "cd('C:\\GitHub\\Hof\\DOA1'); addpath('C:\\GitHub\\DUNCS\\deck'); hof_sweep('<results>\\hof_sweep.mat', 200)"
    python deck/ref_check.py        -> data/simulations/results/ref_check.json (read by build_deck.py)

The reference is the code the user runs (Excel_core_wrapper("DOA") -> DOACore). deck/hof_sweep.m
runs Hof's own simulation; this script draws the same grid points from deck/doa_scenes.make_scene
and reads them with the bench's Hof ports, at the same protocol (one peak, the bench cone).
"before" is the generator as it was until 2026-10-26: complex-Gaussian waveforms, no phase noise,
and the older steering file (Steering\\ULA3\\SteeringData_Mid.mat, interpolated linearly).
Both sides are scored the bench's way (RMS of detections within HOF_TH_MD_DEG, empty outputs counted)
and Hof's way (dfMAE, empty outputs skipped).
"""
import sys, os, json, copy
sys.argv = [sys.argv[0], "400"]                 # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np, scipy.io as sio
import deck.eval_150 as E
import deck.doa_scenes as DS
from deck.doa_scenes import make_scene, hof_score_scene, HOF_TH_MD_DEG
from src.methods_pack.hof_doa import HofDOA
from src.system_model import SystemModel

SWEEP = r"c:/GitHub/DUNCS/data/simulations/results/hof_sweep.mat"
OUT = r"c:/GitHub/DUNCS/data/simulations/results/ref_check.json"
BENCH = {"before": r"c:/GitHub/DUNCS/data/simulations/results/eval_150_pre_hofgen",   # the last run on the old generator
         "after": r"c:/GitHub/DUNCS/data/simulations/results/eval_150"}
BENCH_METHODS = ["ML (beamscan)", "MUSIC (classical)", "MFOCUSS", "IAA"]
OLD_PATTERN = r"C:\GitHub\Hof\Auxiliary\Data\Steering\ULA3\SteeringData_Mid.mat"
N_TRIALS = 400                  # ours per grid point (Hof's: hof_sweep's nExp)
SEED = 20261026
METHODS = {"ML": "ml", "MFOCUSS": "mfocuss"}


def generator(before):
    """(steer, HofDOA) for the old or the current generator; the old one also restores its waveform."""
    if not before:
        return E.steer, HofDOA(E.HOF_PHASOR, E.HOF_AZ, E.FRONT[1])
    cfg = copy.deepcopy(E.cfg.system_model)
    cfg.antenna_pattern_file = OLD_PATTERN
    sm = SystemModel(cfg)
    st = lambda a: np.asarray(sm.steering_vec(float(np.deg2rad(a))))
    return st, HofDOA(np.asarray(sm.steering_vec(np.deg2rad(E.HOF_AZ))), E.HOF_AZ, E.FRONT[1])


def stats(preds, gt):
    """Bench-style RMS of detections + empty count, and Hof's dfMAE (empties skipped)."""
    e = np.array([np.nan if len(p) == 0 else float(np.min(np.abs(np.asarray(p) - gt))) for p in preds])
    det = np.isfinite(e) & (e <= HOF_TH_MD_DEG)
    h = np.array([hof_score_scene(p, [gt]) for p in preds], float)
    return dict(rms_det=float(np.sqrt(np.mean(e[det] ** 2))) if det.any() else None,
                empty=int(np.isnan(e).sum()), n=len(e),
                hof_dfmae=float(np.nanmean(h[:, 0])) if np.isfinite(h[:, 0]).any() else None)


def ours(az_list, snr_list, before):
    steer, h = generator(before)
    saved = DS.SNR_DB_RANGE, DS.CONSTANT_MODULUS, DS.PHASE_NOISE_DEG
    if before:
        DS.CONSTANT_MODULUS, DS.PHASE_NOISE_DEG = False, 0.0
    res = {}
    try:
        for snr in snr_list:
            DS.SNR_DB_RANGE = (float(snr), float(snr))          # make_scene draws the SNR from this range
            for az in az_list:
                rng = np.random.default_rng([SEED, int(snr), int(az) + 180])
                xs = [make_scene(steer, [float(az)], rng, T=E.T)[0] for _ in range(N_TRIALS)]
                for m, f in METHODS.items():
                    res[f"{m}|{az:g}|{snr:g}"] = stats([np.atleast_1d(getattr(h, f)(x, 1)) for x in xs], az)
    finally:
        DS.SNR_DB_RANGE, DS.CONSTANT_MODULUS, DS.PHASE_NOISE_DEG = saved
    return res


def bench(path):
    """Single-source bench cells, scored the bench's way (from the json) and Hof's way (from the traces)."""
    cells = json.load(open(path + ".json", encoding="utf-8"))["cells"]
    tr = np.load(path + "_traces.npz")
    out = {}
    for col, _, _ in E.COLUMNS:
        key = f"single__{col.replace(chr(8594), '-to-')}__"
        gt = tr[key + "__az"][:, 0]
        for m in BENCH_METHODS:
            # Hof's sweep runs Hof's own output: since 2026-11-01 the bench keeps it as the "(Hof raw)" row
            # and its MUSIC/MFOCUSS/IAA rows end in the count-aware ML refinement (eval_150.COUNT_REFINED).
            k = E.COUNT_REFINED.get(m, m)
            k = k if f"single|{col}|{k}" in cells else m
            est = tr[key + "__est__" + k]
            h = np.array([hof_score_scene(e[np.isfinite(e)], [g]) for e, g in zip(est, gt)], float)
            c = cells[f"single|{col}|{k}"]
            empty = np.where(~np.isfinite(est).any(axis=1))[0]
            out[f"{col}|{m}"] = dict(rms_det=c[0], rms_all=c[2], gospa=c[4], n=len(gt),
                                     hof_dfmae=float(np.nanmean(h[:, 0])), hof_skipped=int(np.isnan(h[:, 1]).sum()),
                                     empty_gt=[round(float(gt[i]), 2) for i in empty])
    return out


def main():
    R = sio.loadmat(SWEEP, squeeze_me=True)
    alg = np.array([str(a) for a in np.atleast_1d(R["alg"])]); az = np.asarray(R["az"], float)
    snr = np.asarray(R["snr"], float); D = np.asarray(R["DOA"], float)
    az_list, snr_list = sorted(set(az)), sorted(set(snr))
    ref = {}
    for m in METHODS:
        for a in az_list:
            for s in snr_list:
                sel = (alg == m) & (az == a) & (snr == s)
                ref[f"{m}|{a:g}|{s:g}"] = stats([d[np.isfinite(d)] for d in D[sel]], a)
    out = {"meta": {"n_ours": N_TRIALS, "n_ref": int(R["nExp"]), "az": az_list, "snr": snr_list,
                    "ref_phase_noise_deg": float(R["phaseNoise_deg"]), "cone_deg": float(R["cone"]),
                    "th_md_deg": HOF_TH_MD_DEG, "old_pattern": OLD_PATTERN}, "ref": ref}
    for tag, before in (("before", True), ("after", False)):
        mine = ours(az_list, snr_list, before)
        out[tag] = mine
        summ = {}
        for m in METHODS:
            keys = [k for k in ref if k.startswith(m + "|")]
            ratio = [mine[k]["rms_det"] / ref[k]["rms_det"] for k in keys]
            summ[m] = {"rms_ratio_median": float(np.median(ratio)), "rms_ratio_min": float(np.min(ratio)),
                       "rms_ratio_max": float(np.max(ratio)),
                       "empty_pct_ours": 100.0 * sum(mine[k]["empty"] for k in keys) / sum(mine[k]["n"] for k in keys),
                       "empty_pct_ref": 100.0 * sum(ref[k]["empty"] for k in keys) / sum(ref[k]["n"] for k in keys),
                       "hof_dfmae_ours": float(np.mean([mine[k]["hof_dfmae"] for k in keys])),
                       "hof_dfmae_ref": float(np.mean([ref[k]["hof_dfmae"] for k in keys]))}
        out[tag + "_summary"] = summ
        out["bench_" + tag] = bench(BENCH[tag])
        print(tag, json.dumps(summ, indent=1), flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print(f"SAVED {OUT}", flush=True)


if __name__ == "__main__":
    main()
