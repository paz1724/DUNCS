"""What does an SNR label mean? Measure it against GT on real DataSim and on our scene generator.

Hof cArray labels SNR PER ELEMENT at the reference element (bNormSteeringGainByRef, refElementInd
= 3). deck/doa_scenes.make_scene labelled WHOLE-ARRAY SNR until 2026-10-15, which put every scene
~7 dB below the MATLAB simulation at the same label. This script measures both conventions from
the data itself and writes the numbers the deck's "SNR convention" slide reads.

The realized ARRAY SNR is measured against the true azimuth, so no convention enters it:
    z = a_hat^H x,  sigma2 = ||P_perp x||^2 / ((N-1) T),  SNR_array = (mean|z|^2 - sigma2) / sigma2

    python deck/snr_convention_check.py        -> data/simulations/results/snr_convention.json
"""
import sys, os, glob, json, warnings
warnings.filterwarnings("ignore")
sys.argv = [sys.argv[0]]                      # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np, scipy.io as sio
import deck.eval_150 as E
import deck.doa_scenes as DS
from deck.doa_scenes import score_scene

REAL_DIR = r"C:/GitHub/DOA_AI_Data/DataSim"
OUT = r"c:/GitHub/DUNCS/data/simulations/results/snr_convention.json"
N_INST = 1500                                 # real single-source instances measured
CONE_DEG = 65.0                               # the front cone our scenes are drawn in
BANDS = [(0, 12), (12, 20), (20, 30), (30, 60)]   # SNR-label bands [dB]
N_GEN = 400                                   # generator scenes measured (the eval's single cell)
SEED_REAL, SEED_OURS = 0, 77


def array_snr_db(x, az):
    a = E.steer(az); a = a / np.linalg.norm(a)
    N, T = x.shape
    z = a.conj() @ x
    s2 = np.sum(np.abs((np.eye(N) - np.outer(a, a.conj())) @ x) ** 2) / ((N - 1) * T)
    return float(10 * np.log10(max(np.mean(np.abs(z) ** 2) - s2, 1e-12) / s2))


def load_real(n, seed):
    files = sorted(glob.glob(os.path.join(REAL_DIR, "*.mat")))
    np.random.default_rng(seed).shuffle(files)
    out = []
    for f in files:
        try:
            t = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["sTrainingData"]
        except Exception:
            continue
        sg, az, snr = np.atleast_1d(t.inputSignal), np.atleast_1d(t.sGT.Az).astype(float), np.atleast_1d(t.SNR).astype(float)
        for i in range(min(len(sg), len(az))):
            x = np.asarray(sg[i])
            if x.ndim == 2 and x.shape[0] == len(E.steer(0.0)) and abs(az[i]) <= CONE_DEG:
                out.append((x.astype(complex), float(az[i]), float(snr[i])))
                if len(out) >= n:
                    return out
    return out


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def main():
    # ---- 1. Real DataSim: realized array SNR vs label, per label band ----
    real = load_real(N_INST, SEED_REAL)
    lab = np.array([s for _, _, s in real])
    off = np.array([array_snr_db(x, az) - s for x, az, s in real])
    bands = {f"{lo}-{hi}": {"n": int(((lab >= lo) & (lab < hi)).sum()),
                            "median_db": round(float(np.median(off[(lab >= lo) & (lab < hi)])), 2)}
             for lo, hi in BANDS if ((lab >= lo) & (lab < hi)).any()}
    # ---- 2. What Hof's convention predicts: 10log10(||a||^2 / |a_ref|^2) over the cone ----
    th = np.linspace(-CONE_DEG, CONE_DEG, 131)
    g = np.array([10 * np.log10(np.sum(np.abs(E.steer(a)) ** 2) / np.abs(E.steer(a)[DS.SNR_REF_ELEMENT]) ** 2) for a in th])
    # ---- 3. Our generator (as it is NOW): realized array SNR vs label ----
    ours = [array_snr_db(x, gt[0]) - s for gt, x, s in E.cell_scenes("single", "Synth\u2192Synth", N_GEN)]
    # ---- 4. Accuracy at real DataSim's OWN azimuths and SNR labels: real vs our Sim generator ----
    rng = np.random.default_rng(SEED_OURS)
    e_real, e_ours = [], []
    for x, az, s in real:
        e_real.append(score_scene(E.ml_doa(x, 1), [az])[3][0])
        DS.SNR_DB_RANGE = (s, s)
        xs, _ = DS.make_scene(E.steer, [az], rng, T=E.T, datasim=True)
        e_ours.append(score_scene(E.ml_doa(xs, 1), [az])[3][0])
    e_real, e_ours = np.array(e_real), np.array(e_ours)
    lo30 = lab <= 30
    out = {"datasim_offset_by_band": bands,
           "datasim_offset_pooled_db": round(float(np.median(off)), 2),   # the number that hid the offset
           "datasim_share_ge30": round(float(np.mean(lab >= 30)), 3),
           "hof_prediction_db": {"median": round(float(np.median(g)), 2), "min": round(float(g.min()), 2),
                                 "max": round(float(g.max()), 2)},
           "ours_offset_db": {"median": round(float(np.median(ours)), 2),
                              "iqr": [round(float(np.percentile(ours, 25)), 2), round(float(np.percentile(ours, 75)), 2)]},
           "ml_rms_same_az_snr": {"real_all": round(rms(e_real), 2), "ours_all": round(rms(e_ours), 2),
                                  "real_le30": round(rms(e_real[lo30]), 2), "ours_le30": round(rms(e_ours[lo30]), 2),
                                  "n_all": int(len(e_real)), "n_le30": int(lo30.sum())},
           "ref_element": DS.SNR_REF_ELEMENT, "n_real": len(real)}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()
