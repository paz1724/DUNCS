"""Validate src.utils.estimate_snr_db against the SNR labels, per label band (deck slide data).

The estimator reads the per-element SNR off the sample-covariance eigenvalues, with no knowledge
of the source angle. It is checked on two sets:
  * real DataSim instances, against their own SNR field (Hof's per-element, reference-element label);
  * our scene generator, where the label is exact by construction.
The per-element AVERAGE it measures differs from the reference-element label by
10log10(mean|a_n|^2 / |a_ref|^2), which is reported per band from the recorded manifold.

    python deck/snr_estimator_check.py      -> data/simulations/results/snr_estimator.json
"""
import sys, os, glob, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np, scipy.io as sio, torch
from src.config.simulation_config import load_simulation_config
from src.system_model import SystemModel
from src.utils import estimate_snr_db
import deck.doa_scenes as DS

REAL_DIR = r"C:/GitHub/DOA_AI_Data/DataSim"
OUT = r"c:/GitHub/DUNCS/data/simulations/results/snr_estimator.json"
N_REAL = 4000                                  # real single-source instances
N_OURS = 2000                                  # generator scenes, SNR label drawn uniformly
OURS_LABELS = (0.0, 45.0)                      # label range drawn for the generator check [dB]
CONE_DEG = 65.0
BANDS = [(5, 10), (10, 20), (20, 30), (30, 45), (45, 90)]
NO_CAP_DB = 200.0                              # validate the raw estimate; the cap is applied downstream
SEED = 11

cfg = load_simulation_config("src/config/subspaceNet.yaml"); cfg.system_model.M = 2
SM = SystemModel(cfg.system_model)
steer = lambda a: np.asarray(SM.steering_vec(float(np.deg2rad(a))))


def elem_offset_db(az):
    """Per-element AVERAGE SNR minus the reference-element label, for a source at az."""
    a = steer(az)
    return float(10 * np.log10(np.mean(np.abs(a) ** 2) / np.abs(a[DS.SNR_REF_ELEMENT]) ** 2))


def est(x):
    return float(estimate_snr_db(torch.as_tensor(x)[None], 1, cap_db=NO_CAP_DB)[0])


def by_band(lab, err, off):
    out = {}
    for lo, hi in BANDS:
        k = (lab >= lo) & (lab < hi)
        if k.any():
            out[f"{lo}-{hi}"] = {"n": int(k.sum()), "bias_db": round(float(np.median(err[k])), 2),
                                 "std_db": round(float(np.std(err[k])), 2),
                                 "elem_vs_ref_db": round(float(np.median(off[k])), 2)}
    return out


def main():
    files = sorted(glob.glob(os.path.join(REAL_DIR, "*.mat")))
    np.random.default_rng(SEED).shuffle(files)
    lab, err, off = [], [], []
    for f in files:
        try:
            t = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["sTrainingData"]
        except Exception:
            continue
        sg, az, snr = np.atleast_1d(t.inputSignal), np.atleast_1d(t.sGT.Az).astype(float), np.atleast_1d(t.SNR).astype(float)
        for i in range(min(len(sg), len(az))):
            x = np.asarray(sg[i]).astype(complex)
            if x.shape != (SM.params.N, SM.params.T) or abs(az[i]) > CONE_DEG:
                continue
            lab.append(snr[i]); err.append(est(x) - snr[i]); off.append(elem_offset_db(az[i]))
        if len(lab) >= N_REAL:
            break
    real = by_band(np.array(lab), np.array(err), np.array(off))

    rng = np.random.default_rng(SEED)
    lab, err, off = [], [], []
    for _ in range(N_OURS):
        s = float(rng.uniform(*OURS_LABELS)); az = float(rng.uniform(-CONE_DEG, CONE_DEG))
        DS.SNR_DB_RANGE = (s, s)
        x, _ = DS.make_scene(steer, [az], rng, T=int(SM.params.T))
        lab.append(s); err.append(est(x) - s); off.append(elem_offset_db(az))
    ours = by_band(np.array(lab), np.array(err), np.array(off))

    out = {"datasim": real, "ours": ours, "n_real": N_REAL, "n_ours": N_OURS}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    for name, d in (("real DataSim", real), ("our generator", ours)):
        print(name)
        for b, v in d.items():
            print(f"   {b:>6s} dB  n={v['n']:5d}  bias {v['bias_db']:+6.2f}  std {v['std_db']:5.2f}  (elem-vs-ref {v['elem_vs_ref_db']:+.2f})")
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()
