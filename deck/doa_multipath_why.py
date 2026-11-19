"""Multipath -- 3 worked coherent scenes, with every method exactly as the tables score it.

Each figure overlays, on the SAME coherent pair (rho = 0.9, >= 25 deg apart), the spectrum each
method reads its angles from and the angles it returns:

  MUSIC (raw cov)        classical MUSIC on R_hat = x x^H / T: Hof's, via deck/eval_150.classic_music.
  SubspaceNet-MUSIC      MUSIC on the CNN's learned covariance: its own forward() readout.
  MFOCUSS / IAA          Hof's sparse recovery and its IAA (exact cArray ports), plotted on the
                         spectrum each one picks its peaks from.

The estimators are deck/eval_150's own model instances, and each scene's DF error is scored by
doa_scenes.score_scene -- the tables' one-to-one matching -- as the mean over its two sources. So
the figures show the same estimators, on the same kind of scene, that the multipath tables score.
Scenes come from deck/doa_scenes.py. Writes one .mat per scene for the MATLAB Plot_DOA renderer,
and mp_why.json for the deck's bullets.
"""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np, torch
from scipy.io import savemat
sys.argv = [sys.argv[0]]                 # eval_150 parses its own argv at import
import deck.eval_150 as E                # the tables' estimators and model instances
from deck.doa_scenes import make_scene, draw_angles, score_scene, RHO_PARTIAL

torch.set_grad_enabled(False)
# Inside the repo (git-ignored data/), so the MATLAB renderer finds it on any machine with the same layout.
OUT = r"c:/GitHub/DUNCS/data/simulations/doa_mp"
os.makedirs(OUT, exist_ok=True)
GRID = np.round(np.arange(-90.0, 90.0 + 1e-6, 0.1), 4)
N_SCENES, GAP_DEG, SEED = 3, 25.0, 5
TRACE_CLIP_DEG = 90.0                    # a source with no estimate scores at the tables' 90-deg clip


def to_grid(spec_lin, gdeg):
    o = np.argsort(gdeg)
    r = np.interp(GRID, np.asarray(gdeg)[o], np.asarray(spec_lin, float).ravel()[o], left=np.nan, right=np.nan)
    r = r / (np.nanmax(r) + 1e-30)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10 * np.log10(np.clip(r, 1e-6, None))
    db[np.abs(GRID) > 70] = np.nan
    return db


rad2deg = lambda t: np.rad2deg(np.asarray(t.detach().cpu().numpy(), float)).ravel()
mus = E.LEARNED["synth"]["mus"]
rng = np.random.default_rng(SEED)
summary = []                                                     # per-scene results, for the deck's bullets
for k in range(N_SCENES):
    gt = draw_angles(rng, 2, gap_deg=GAP_DEG)
    x, _ = make_scene(E.steer, gt, rng, T=E.T, rho=RHO_PARTIAL)
    xt = torch.tensor(x, dtype=torch.complex128, device=E.device)[None]
    hof = lambda h, est: (to_grid(10 ** (h.last_spectrum / 10), h.last_grid), np.sort(est))   # its last dB spectrum
    res = {"MUSIC_raw_cov": hof(E.HOF["music"], E.classic_music(x, 2))}
    est = np.sort(rad2deg(mus(xt, 2)[0]))                         # forward() leaves 1/||E_n^H a|| behind
    res["SubspaceNet_MUSIC_CNNcov"] = (to_grid(mus.diff_method.music_spectrum.detach().cpu().numpy().ravel() ** 2,
                                               rad2deg(mus.diff_method.angels)), est)
    res["MFOCUSS"] = hof(E.HOF["mfocuss"], E.HOF["mfocuss"].mfocuss(x, 2))
    res["IAA"] = hof(E.HOF["iaa"], E.HOF["iaa"].iaa(x, 2))
    out = {}
    for name, (psd, ang) in res.items():
        ang = np.atleast_1d(np.asarray(ang, float))
        out[name] = dict(psd_dB=psd.astype(float), estimated_DoA=ang,
                         df_error=float(np.mean(np.clip(score_scene(ang, gt)[3], 0, TRACE_CLIP_DEG))))
    savemat(os.path.join(OUT, f"results_mp_r{k+1}.mat"),
            dict(angles=GRID.astype(float), anglesGT=np.asarray(gt, float), results=out))
    print(f"scene {k+1}: GT={np.round(gt,1)} sep={gt[1]-gt[0]:.1f}deg  "
          + "  ".join(f"{n.split('_')[0]}={out[n]['df_error']:.2f}" for n in out), flush=True)
    summary.append({"gt": [round(float(g), 1) for g in gt],
                    "df_error": {n: round(out[n]["df_error"], 2) for n in out},
                    "est": {n: [round(float(v), 2) for v in out[n]["estimated_DoA"]] for n in out}})
with open(os.path.join(OUT, "mp_why.json"), "w", encoding="utf-8") as f:     # read by deck/build_deck.py
    json.dump({"gap_deg": GAP_DEG, "scenes": summary}, f, indent=1)
print("DONE", flush=True)
