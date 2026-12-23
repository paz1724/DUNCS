"""Evaluate on the REAL-PROPAGATION DataSim recordings, not on a synthetic stand-in.

deck/doa_scenes.py generates multipath from a parametric model. This script instead scores the
methods on C:/GitHub/DOA_AI_Data/DataSim -- the Hof data-simulator set the project calls "real
propagation from the other machine": 88,950 files, each holding ~17 single-source instances of a
[5 sensors x 8 snapshots] complex snapshot matrix with a ground-truth azimuth and its own SNR.
Nothing about the propagation, the SNR spread or the multipath is chosen by us here.

Azimuth convention is verified rather than assumed: the sign/offset that minimizes error is
reported for both polarities, so a convention mismatch shows up as a large constant bias instead
of silently inflating every method equally.
"""
import sys, os, glob, json, warnings
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch, scipy.io as sio, scipy.signal as sig
from src.config.simulation_config import load_simulation_config
from src.system_model import SystemModel
from src.models import ModelGenerator
from src.utils import device
from src.methods_pack.hof_doa import HofDOA, hof_azimuths
from deck.doa_scenes import FRONT_CONE_DEG
_argv, sys.argv = sys.argv, sys.argv[:1]     # eval_150 parses its own argv at import
import deck.eval_150 as E                    # the bench's count-aware ML refinement, on the same manifold
sys.argv = _argv

REAL_DIR = r"C:/GitHub/DOA_AI_Data/DataSim"
N_INST = int(os.environ.get("N_INST", 400))
CONE_DEG = 65.0                     # keep to the front cone the models were trained on

torch.set_grad_enabled(False)
cfg = load_simulation_config("src/config/subspaceNet.yaml"); cfg.system_model.M = 2
SM = SystemModel(cfg.system_model)
# Hof's classical estimators (exact cArray ports), on the recorded manifold, peaks in the bench cone
HOF_AZ = hof_azimuths()
HOF = HofDOA(np.asarray(SM.steering_vec(np.deg2rad(HOF_AZ))), HOF_AZ, FRONT_CONE_DEG)
MISS_ERR_DEG = 90.0                 # error charged when a method returns no estimate (the traces' clip)
# The deck's paired bootstrap (build_deck._BOOT/_BOOT_SEED/_BOOT_CI), for real-trained vs synth-trained DoAFormer
BOOT, BOOT_SEED, BOOT_CI = 2000, 0, (2.5, 97.5)


def load_instances(n_want, seed=0, file_ids=None):
    """Pull n_want single-source instances (x [5,8], az_deg, snr_db) from random files.
    file_ids, if a list, receives each instance's file index (instances of one file are correlated)."""
    files = sorted(glob.glob(os.path.join(REAL_DIR, "*.mat")))
    rng = np.random.default_rng(seed)
    rng.shuffle(files)
    out = []
    for k, f in enumerate(files):
        try:
            t = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["sTrainingData"]
        except Exception:
            continue
        sigs = np.atleast_1d(t.inputSignal)
        az = np.atleast_1d(t.sGT.Az).astype(float)
        snr = np.atleast_1d(t.SNR).astype(float)
        for i in range(min(len(sigs), len(az))):
            x = np.asarray(sigs[i])
            if x.ndim != 2 or x.shape[0] != SM.params.N:
                continue
            if abs(az[i]) > CONE_DEG:                 # outside the trained field of view
                continue
            out.append((x.astype(complex), float(az[i]), float(snr[i])))
            if file_ids is not None:
                file_ids.append(k)
            if len(out) >= n_want:
                return out
    return out


def build(mt, pr, wf=None):
    m = (ModelGenerator().set_model_type(mt).set_system_model(SM)
         .set_model_params(pr).set_model()).model.to(device).eval()
    if wf:
        p = "data/weights/" + wf
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        r = m.load_state_dict(torch.load(p, map_location=device), strict=False)
        if r.missing_keys:
            raise RuntimeError(f"{wf}: {len(r.missing_keys)} missing keys -> partially random model")
    return m


if __name__ == "__main__":
    fids = []
    inst = load_instances(N_INST, file_ids=fids)
    az = np.array([a for _, a, _ in inst]); snr = np.array([s for _, _, s in inst])
    print(f"loaded {len(inst)} real-propagation instances from {REAL_DIR}")
    print(f"  azimuth  {az.min():7.1f} .. {az.max():7.1f} deg   (front cone |az| <= {CONE_DEG})")
    print(f"  SNR      {snr.min():7.1f} .. {snr.max():7.1f} dB   median {np.median(snr):.1f}\n")

    mus = build("SubspaceNet", dict(tau=7, diff_method="music_1D"), "music_150MHz_synth.pt")
    DFP = dict(d_model=96, nhead=4, num_encoder_layers=3, num_decoder_layers=2,
               dim_feedforward=192, input_mode="both", refine_deg=0)     # its own output, no ML polish
    dfm = build("DoAFormer", DFP, "doaformer_150MHz_synth.pt")
    dfm_r = build("DoAFormer", DFP, "doaformer_150MHz_real.pt") if os.path.exists(
        "data/weights/doaformer_150MHz_real.pt") else None
    tt = lambda x: torch.tensor(x, dtype=torch.complex128, device=device)[None]
    one = lambda d: float(d[0]) if len(d) else np.nan            # a Hof readout may find no peak
    # MFOCUSS tuned (Task 70): the per-scene (lambda, p) estimator fitted on the synthetic domain, as the
    # synth-trained networks here
    MFT = HofDOA(np.asarray(SM.steering_vec(np.deg2rad(HOF_AZ))), HOF_AZ, FRONT_CONE_DEG,
                 lp_estimator=E.lp_load(E.LP_ESTIMATOR, "synth"))
    METH = {
        "ML (beamscan)":     lambda x: one(HOF.ml(x, 1)),
        # MUSIC, MFOCUSS and IAA end in the bench's count-aware ML refinement, as their bench rows do;
        # Hof's own output is the "(Hof raw)" row (eval_150.COUNT_REFINED)
        "MUSIC (classical)": lambda x: one(E.ml_refine_count(x, HOF.music(x, 1), 1)),
        "MFOCUSS":           lambda x: one(E.ml_refine_count(x, HOF.mfocuss(x, 1), 1)),
        "MFOCUSS tuned":     lambda x: one(E.ml_refine_count(x, MFT.mfocuss(x, 1), 1)),
        "IAA":               lambda x: one(E.ml_refine_count(x, HOF.iaa(x, 1), 1)),
        "MUSIC (Hof raw)":   lambda x: one(HOF.music(x, 1)),
        "MFOCUSS (Hof raw)": lambda x: one(HOF.mfocuss(x, 1)),
        "MFOCUSS tuned (raw)": lambda x: one(MFT.mfocuss(x, 1)),
        "IAA (Hof raw)":     lambda x: one(HOF.iaa(x, 1)),
        "SubspaceNet-MUSIC": lambda x: float(np.rad2deg(mus(tt(x), 1)[0].cpu().numpy().ravel()[0])),
        "DoAFormer (synth-tr)": lambda x: float(np.rad2deg(dfm(tt(x), 1)[0].cpu().numpy().ravel()[0])),
    }
    if dfm_r is not None:
        METH["DoAFormer (real-tr)"] = lambda x: float(np.rad2deg(dfm_r(tt(x), 1)[0].cpu().numpy().ravel()[0]))
    print(f"{'method':22s} {'RMS':>7s} {'median':>8s} {'p90':>7s} {'bias':>7s}   {'RMS(-az)':>9s}")
    res, errs = {}, {}
    for nm, fn in METH.items():
        est = np.array([fn(x) for x, _, _ in inst])
        miss = np.isnan(est)
        e = np.where(miss, MISS_ERR_DEG, est - az)    # signed, to expose a convention bias
        e2 = np.where(miss, MISS_ERR_DEG, est + az)   # if the azimuth sign convention were flipped
        errs[nm] = e
        res[nm] = {"rms": round(float(np.sqrt(np.mean(e ** 2))), 2), "median": round(float(np.median(np.abs(e))), 2),
                   "p90": round(float(np.percentile(np.abs(e), 90)), 2), "misses": int(miss.sum())}
        print(f"{nm:22s} {np.sqrt(np.mean(e**2)):7.2f} {np.median(np.abs(e)):8.2f} "
              f"{np.percentile(np.abs(e),90):7.2f} {np.mean(e):7.2f}   {np.sqrt(np.mean(e2**2)):9.2f}")
    # Hof's IAA stops on an ABSOLUTE tolerance (mean |dP|^2 < sIAA.tol), and the recordings carry raw
    # physical levels, so it stops after one pass. The IAA row above is IAA as coded; this also runs
    # it at unit RMS input, the scale of the synthetic bench, where it iterates.
    iaa_scale = {}
    for nm, scale in (("raw", lambda x: x), ("unit_rms", lambda x: x / np.sqrt(np.mean(np.abs(x) ** 2)))):
        est, its = [], []
        for x, _, _ in inst:
            est.append(one(HOF.iaa(scale(x), 1))); its.append(HOF.last_iaa_iters)
        est = np.array(est); e = np.where(np.isnan(est), MISS_ERR_DEG, est - az)
        iaa_scale[nm] = {"rms": round(float(np.sqrt(np.mean(e ** 2))), 2), "median": round(float(np.median(np.abs(e))), 2),
                         "iters_mean": round(float(np.mean(its)), 2), "misses": int(np.isnan(est).sum()),
                         "iters_hist": {int(k): int(v) for k, v in zip(*np.unique(its, return_counts=True))},
                         "max_passes": HOF.iaa_iters}
        print(f"IAA {nm:9s} RMS {iaa_scale[nm]['rms']:.2f}  median {iaa_scale[nm]['median']:.2f}  "
              f"iterations {iaa_scale[nm]['iters_mean']:.2f}")
    # Is the real-trained DoAFormer's lead over the synth-trained one more than resampling noise?
    # The 400 instances come from ~40 files, so resample whole files, not instances.
    rvs = {}
    if "DoAFormer (real-tr)" in errs:
        rms = lambda e: np.sqrt(np.mean(e ** 2))
        a, b = errs["DoAFormer (real-tr)"], errs["DoAFormer (synth-tr)"]
        fid = np.array(fids)
        groups = [np.flatnonzero(fid == u) for u in np.unique(fid)]
        brng = np.random.default_rng(BOOT_SEED)
        d = []
        for _ in range(BOOT):
            ix = np.concatenate([groups[g] for g in brng.integers(0, len(groups), len(groups))])
            d.append(rms(a[ix]) - rms(b[ix]))
        lo, hi = np.percentile(d, BOOT_CI)
        rvs = {"diff": round(float(rms(a) - rms(b)), 3), "ci": [round(float(lo), 3), round(float(hi), 3)],
               "resampled": "files", "n_files": len(groups)}
        print(f"DoAFormer real-tr - synth-tr RMS {rvs['diff']:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}] "
              f"({len(groups)} files resampled)")
    out = os.path.join(ROOT, "data/simulations/results/eval_real.json")    # read by the deck
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"n": len(inst), "methods": res, "iaa_scale": iaa_scale, "real_vs_synth": rvs}, f, indent=1)
    print(f"\nSAVED {out}\nDONE")
