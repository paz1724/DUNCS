"""DOA power-spectrum sanity plots for the performance tables.

Spectra: ML (beamscan) + classical MUSIC + MFOCUSS + IAA (Hof's cArray, ported exactly) +
SubspaceNet-MUSIC + DU-MFOCUSS, plus DoAFormer angle markers (its MAP readout draws no spectrum). Every one is
deck/eval_150's OWN estimator (synth-trained networks), so the figures show the same estimators on the
same scenarios that the tables score; each curve is the spectrum the estimate was read from. Each
scene's DF error is scored by doa_scenes.score_scene -- the tables' one-to-one matching -- as the mean
over its sources. Each scene -> its own .mat for the
MATLAB Plot_DOA renderer. Scenes: single, reuse-15, multipath-15 (rho=0.9), 2 realizations each."""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np, torch
from scipy.io import savemat
from src.config.simulation_config import load_simulation_config
from src.system_model import SystemModel
from src.utils import device
from deck.doa_scenes import make_scene, RHO_PARTIAL, score_scene
sys.argv = [sys.argv[0]]                 # eval_150 parses its own argv at import
import deck.eval_150 as E                # ML / MUSIC exactly as the tables read them out

torch.set_grad_enabled(False)
# Inside the repo (git-ignored data/), so the MATLAB renderer finds it on any machine with the same layout.
OUT = r"c:/GitHub/DUNCS/data/simulations/doa_mat"
os.makedirs(OUT, exist_ok=True)
GRID = np.round(np.arange(-90.0, 90.0 + 1e-6, 0.1), 4)
cfg = load_simulation_config("src/config/subspaceNet.yaml"); cfg.system_model.M = 2
SM = SystemModel(cfg.system_model)
def steer(a): return np.asarray(SM.steering_vec(float(np.deg2rad(a))))

def scene(angles_deg, coherent=False, powers=None, seed=0):
    """Scenes come from the CANONICAL generator, so the sanity plots show the same scenarios the
    performance tables score. In particular multipath is rho=0.9 PARTIAL coherence, not rho=1:
    at exactly rho=1 the source covariance is rank-1 (the two sources are the same signal), which
    is a degenerate special case no subspace or sparse method can resolve, and plotting it would
    show a failure of the scenario rather than of the algorithms."""
    x, _ = make_scene(steer, angles_deg, np.random.default_rng(seed), T=int(SM.params.T),
                      rho=RHO_PARTIAL if coherent else 0.0, powers=powers)
    return x

def to_grid(spec_lin, gdeg):
    o = np.argsort(gdeg); r = np.interp(GRID, np.asarray(gdeg)[o], np.asarray(spec_lin, float).ravel()[o], left=np.nan, right=np.nan)
    r = r / (np.nanmax(r) + 1e-30)
    with np.errstate(divide="ignore", invalid="ignore"): db = 10 * np.log10(np.clip(r, 1e-6, None))
    db[np.abs(GRID) > 70] = np.nan; return db

# The bench's own estimators: Hof's classical methods and the synth-trained networks.
L = E.LEARNED["synth"]
mus, dfm, du = L["mus"], L["dfm"], L["du"]
mg_deg = np.rad2deg(mus.diff_method.angels.detach().cpu().numpy())

def deg(t):
    return np.sort(np.rad2deg(np.asarray(t.detach().cpu().numpy(), float)).ravel())

def specs(x, M):
    """Each entry is (power spectrum on GRID, the method's OWN forward() angle readout).

    The markers are every model's real readout -- NOT peak-picked off the plotted curve -- so the
    DF errors in the legend are produced the same way the performance tables are.
    """
    xt = torch.tensor(x, dtype=torch.complex128, device=device)[None]
    # A Hof port keeps the dB spectrum it last read its estimates from; read it right after the call.
    hof = lambda h, est: (to_grid(10 ** (h.last_spectrum / 10), h.last_grid), np.sort(est))
    # MUSIC, MFOCUSS and IAA end in the count-aware ML refinement, as their table rows do: the curve is
    # the Hof spectrum that seeded it, the markers the refined angles (eval_150.ml_refine_count).
    ref = lambda h, raw, **kw: hof(h, E.ml_refine_count(x, raw, M, **kw))
    out = {"ML": hof(E.HOF["ml"], E.ml_doa(x, M)),
           "MUSIC_classical": ref(E.HOF["music"], E.classic_music(x, M)),
           "MFOCUSS": ref(E.HOF["mfocuss"], E.HOF["mfocuss"].mfocuss(x, M)),
           "IAA": ref(E.HOF["iaa"], E.HOF["iaa"].iaa(x, M))}
    mus_doa = deg(mus(xt, M)[0])                 # its spectrum is 1/||E_n^H a||: squared to power
    mus_psd = to_grid(mus.diff_method.music_spectrum.cpu().numpy().ravel() ** 2, mg_deg)
    # its row since 2026-12-07: the ML refine from its own angles and from MUSIC's, the better fit kept
    out["SubspaceNet_MUSIC"] = (mus_psd, np.sort(E.ssn_refine(x, mus_doa, E.classic_music(x, M), M, "synth")))
    raw = du(x, M)                               # DU's deployed row: the prior search near its own angles, with
    out["DU_MFOCUSS"] = hof(du, E.du_deploy(x, raw, E.ml_refine_count(x, raw, M, drop_edge=False), M)[0])   # all M refined
    out["DoAFormer"] = (np.full_like(GRID, np.nan), deg(dfm(xt, M)[0]))   # its MAP readout (eval): angle-only
    return out

# the .mat fields whose markers are a count-refined row's estimates -> that row's results-file name
REFINED_FIELD = {"MUSIC_classical": "MUSIC (classical)", "MFOCUSS": "MFOCUSS", "IAA": "IAA", "DU_MFOCUSS": "DU-MFOCUSS",
                 "SubspaceNet_MUSIC": "SubspaceNet-MUSIC"}
SCENES = [("single", [12.0], False, None, 1724), ("single", [-28.0], False, None, 2025),
          ("reuse15", [-20.0, -5.0], False, [0.7, 1.0], 1724), ("reuse15", [8.0, 25.0], False, [0.6, 1.0], 2025),
          ("multipath15", [-15.0, 3.0], True, None, 1724), ("multipath15", [18.0, 34.0], True, None, 2025)]
ri = {}
summary = {}                                                     # per-scene errors, for the deck's bullets
for case, gt, coh, pw, seed in SCENES:
    ri[case] = ri.get(case, 0) + 1; r = ri[case]; M = len(gt)
    x = scene(gt, coh, pw, seed); sp = specs(x, M); results = {}
    for k, (psd, ang) in sp.items():
        a = np.atleast_1d(ang)
        # the tables' scoring: one-to-one capped matching, an unmatched source at the 90-deg clip
        df = float(np.mean(np.clip(score_scene(a, gt)[3], 0, 90)))
        results[k] = dict(psd_dB=psd.astype(float), estimated_DoA=np.asarray(a, float), df_error=df)
    # each refined field's legend name (eval_150.ROW_LABEL): a MATLAB field name cannot hold it
    labels = {k: E.ROW_LABEL[REFINED_FIELD[k]] for k in results if k in REFINED_FIELD}
    savemat(os.path.join(OUT, f"results_{case}_r{r}.mat"), dict(angles=GRID.astype(float), anglesGT=np.asarray(gt, float),
                                                              results=results, labels=labels))
    print(f"wrote {case}_r{r} GT={gt} methods={list(results)}", flush=True)
    summary.setdefault(case, []).append({"gt": gt, "df_error": {k: round(v["df_error"], 2) for k, v in results.items()},
                                         "est": {k: [round(float(e), 2) for e in v["estimated_DoA"]] for k, v in results.items()}})
import json
with open(os.path.join(OUT, "doa_correct.json"), "w", encoding="utf-8") as f:   # read by deck/build_deck.py
    json.dump(summary, f, indent=1)
print("DONE", flush=True)
