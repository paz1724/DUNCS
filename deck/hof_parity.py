"""Check the bench's classical methods against Hof's MATLAB code, on the bench's own scenes.

src/methods_pack/hof_doa.py ports cArray's ML (DOA_BF), MUSIC (Calc_DOA_MUSIC), MFOCUSS
(MFOCUSS_Core) and IAA (Calc_DOA_IAA). This exports the first scenes of every eval_150 cell with
the exact steering matrix, runs deck/hof_ref_run.m (Hof's cArray, production defaults) on them in
MATLAB, and compares spectra and estimates. MUSIC is fed MATLAB's own MDL count, IAA reproduces
Hof's inverse (see HofDOA.iaa; a scene where MATLAB's round-off took Inv_chol's chol branch is
replayed on it and listed under "inv_chol_branch"), MFOCUSS runs with the Lambda stage (its lambda is
checked too) and as the bench runs it (the stage on one source, eval_150.PAIR_LAMBDA on a pair), and
DU-MFOCUSS is checked with zero schedule coefficients, where it must equal that bench MFOCUSS. It also measures how wide the OLD Python MFOCUSS (src/models_pack/mfocuss.py,
which the bench ran until 2026-10-20) drew one source: the symptom that exposed it. Writes
data/simulations/results/hof_parity.json for the deck.

    python deck/hof_parity.py [scenes_per_cell]          (needs MATLAB and C:/GitHub/Hof)
"""
import sys, os, json, subprocess, time
SCENES_PER_CELL = int(sys.argv[1]) if len(sys.argv) > 1 else 20
sys.argv = [sys.argv[0]]                       # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np, scipy.io as sio
import deck.eval_150 as E
from src.methods_pack.hof_doa import HofDOA, bf_spectrum
from src.models_pack.du_hof_mfocuss import DUHofMFOCUSS

WORK = r"c:/GitHub/DUNCS/data/simulations/hof_parity"     # git-ignored data/
OUT = r"c:/GitHub/DUNCS/data/simulations/results/hof_parity.json"
MATLAB = "matlab"
SUPPORT_DB = -150.0                 # MFOCUSS rows above this are its surviving atoms (the rest sit at eps)
REPLAY_DB = 1e-6                    # an IAA scene replayed on Inv_chol's chol branch must match this closely
WIDE_DB = -20.0                     # "wide": share of the cone's grid within this of the spectrum's peak
# The old Python MFOCUSS exactly as eval_150 configured it until 2026-10-20 (full-azimuth dictionary,
# 900 steps per 140 deg, peaks searched in the cone, 100 iterations).
OLD_MFOCUSS = dict(num_iterations=100, grid_range_deg=[-180.0, 180.0], peak_lim_deg=70.0,
                   grid_size=int(round(900 * 360 / 140)) + 1)


def export():
    X, M = [], []
    for scen in E.SCEN:
        for cname, _, _ in E.COLUMNS:
            for gt, x, _ in E.cell_scenes(scen, cname, SCENES_PER_CELL):
                X.append(x); M.append(len(gt))
    os.makedirs(WORK, exist_ok=True)
    sio.savemat(os.path.join(WORK, "in.mat"), dict(X=np.stack(X, axis=2), M=np.array(M, float),
                                                    az=E.HOF_AZ[None, :], Phasor=E.HOF_PHASOR,
                                                    coneDeg=float(E.FRONT[1]), pairLambda=float(E.PAIR_LAMBDA)))
    return np.stack(X, axis=0), np.array(M)


def run_matlab():
    cmd = f"cd('{os.path.dirname(os.path.abspath(__file__))}'); hof_ref_run('{WORK}/in.mat','{WORK}/out.mat')"
    subprocess.run([MATLAB, "-batch", cmd], check=True, stdout=subprocess.DEVNULL)
    return sio.loadmat(os.path.join(WORK, "out.mat"))


def doas(col):
    d = col[np.isfinite(col)]
    return np.sort(d)


def main():
    t0 = time.time()
    X, Ms = export()
    O = run_matlab()
    h = HofDOA(E.HOF_PHASOR, E.HOF_AZ, E.FRONT[1])
    hb = HofDOA(E.HOF_PHASOR, E.HOF_AZ, E.FRONT[1], iaa_hof_inverse=True)
    hm = E.mfocuss_hof()                                                 # the bench's MFOCUSS row
    du = DUHofMFOCUSS(E.mfocuss_hof())                                   # zero coefficients
    if not np.array_equal(h.az, O["focusAz"].ravel()):
        raise RuntimeError("focus grids differ")
    res = {k: {"est_mismatch": 0, "max_spec_diff_db": 0.0}
           for k in ("ML", "MUSIC", "MFOCUSS", "MFOCUSS (bench)", "IAA", "DU-MFOCUSS (untrained)")}
    res["MFOCUSS"].update(count_mismatch=0, support_mismatch=0, lambda_mismatch=0)
    res["MFOCUSS (bench)"].update(count_mismatch=0, support_mismatch=0)
    res["DU-MFOCUSS (untrained)"].update(support_mismatch=0)
    one_atom = {"fixed": 0, "prod": 0, "bench": 0, "fixed_pairs": 0, "prod_pairs": 0, "bench_pairs": 0}
    edge = {"scenes": 0, "mismatch": 0}     # Determine_skip_DOA (bSkipifEdgeML): MATLAB's decision vs the port's
    for k in range(len(Ms)):
        x, M = X[k], int(Ms[k])
        skip = bool(O["skip"][0, k])
        edge["scenes"] += skip
        edge["mismatch"] += skip != h._skip_edge_ml(x)
        if skip:
            # Hof's Calc_DF returned no DOA (the beamscan maximum is an end atom): every port must return none,
            # and there is no spectrum, count or lambda of a DF to compare
            for name, est in (("ML", h.ml(x, M)), ("MFOCUSS", h.mfocuss(x, M)), ("MFOCUSS (bench)", hm.mfocuss(x, M)),
                              ("DU-MFOCUSS (untrained)", du(x, M)), ("MUSIC", hb.music(x, M)), ("IAA", hb.iaa(x, M))):
                res[name]["est_mismatch"] += len(est) > 0
            continue
        s = bf_spectrum(x, h.Af)
        r = res["ML"]
        r["max_spec_diff_db"] = max(r["max_spec_diff_db"], float(np.max(np.abs(10 * np.log10(s / O["ml_X"][:, k])))))
        r["est_mismatch"] += not np.array_equal(h.ml(x, M), doas(O["ml_DOA"][:, k]))
        r = res["MFOCUSS"]
        r["est_mismatch"] += not np.array_equal(h.mfocuss(x, M), doas(O["mfp_DOA"][:, k]))
        r["lambda_mismatch"] += int(h.last_lambda != O["mfp_lambda"][0, k])
        r["count_mismatch"] += int(h.last_count != O["mfp_count"][0, k])
        sup, psup = h.last_spectrum > SUPPORT_DB, O["mfp_X"][:, k] > SUPPORT_DB
        if np.array_equal(sup, psup):
            r["max_spec_diff_db"] = max(r["max_spec_diff_db"], float(np.max(np.abs(h.last_spectrum[sup] - O["mfp_X"][sup, k]))))
        else:
            r["support_mismatch"] += 1
        rsup, bsup = O["mf_X"][:, k] > SUPPORT_DB, O["mfb_X"][:, k] > SUPPORT_DB
        for key, n_atoms in (("fixed", rsup.sum()), ("prod", psup.sum()), ("bench", bsup.sum())):
            one_atom[key] += int(n_atoms == 1)
            one_atom[key + "_pairs"] += int(n_atoms == 1 and M > 1)
        for name, m in (("MFOCUSS (bench)", hm), ("DU-MFOCUSS (untrained)", du)):
            r = res[name]
            r["est_mismatch"] += not np.array_equal(m(x, M) if m is du else m.mfocuss(x, M), doas(O["mfb_DOA"][:, k]))
            if name == "MFOCUSS (bench)":
                r["count_mismatch"] += int(hm.last_count != O["mfb_count"][0, k])
            if np.array_equal(m.last_spectrum > SUPPORT_DB, bsup):
                r["max_spec_diff_db"] = max(r["max_spec_diff_db"], float(np.max(np.abs(m.last_spectrum[bsup] - O["mfb_X"][bsup, k]))))
            else:
                r["support_mismatch"] += 1
        npth = int(O["mu_numPaths"][0, k])
        r = res["MUSIC"]
        r["est_mismatch"] += not np.array_equal(hb.music(x, npth), doas(O["mu_DOA"][:, k]))
        r["max_spec_diff_db"] = max(r["max_spec_diff_db"], float(np.max(np.abs(hb.last_spectrum - O["mu_X"][:, k]))))
        r = res["IAA"]
        est, spec = hb.iaa(x, M), hb.last_spectrum
        if not np.array_equal(est, doas(O["iaa_DOA"][:, k])) or np.max(np.abs(spec - O["iaa_X"][:, k])) > REPLAY_DB:
            # MATLAB may have taken Inv_chol's (wrong) chol branch on an iteration where its round-off left
            # R's diagonal exactly real and numpy's did not: replay each iteration on that branch.
            for it in range(hb.iaa_iters):
                e2 = hb.iaa(x, M, chol_iters=(it,))
                if np.array_equal(e2, doas(O["iaa_DOA"][:, k])) and np.max(np.abs(hb.last_spectrum - O["iaa_X"][:, k])) <= REPLAY_DB:
                    r.setdefault("inv_chol_branch", []).append([int(k), it])
                    est, spec = e2, hb.last_spectrum
                    break
        r["est_mismatch"] += not np.array_equal(est, doas(O["iaa_DOA"][:, k]))
        r["max_spec_diff_db"] = max(r["max_spec_diff_db"], float(np.max(np.abs(spec - O["iaa_X"][:, k]))))
    # ---- The symptom: how much of the cone the old Python MFOCUSS lit up for ONE source ----
    import torch
    old = E.build("MFOCUSS", OLD_MFOCUSS)
    cone = lambda g: np.abs(g) <= E.FRONT[1]
    wide_old, wide_hof = [], []
    for k in np.where(Ms == 1)[0]:
        with torch.no_grad():
            old(torch.tensor(X[k], dtype=torch.complex128, device=E.device)[None], 1)
        g = np.rad2deg(old.last_grid.cpu().numpy()); pw = old.last_spectrum[0].cpu().numpy() ** 2   # ||mu||^2
        c = cone(g); db = 10 * np.log10(np.maximum(pw[c], 1e-300) / pw[c].max())
        wide_old.append(float(np.mean(db > WIDE_DB)))
        h.mfocuss(X[k], 1)
        c = cone(h.az); db = h.last_spectrum[c] - h.last_spectrum[c].max()
        wide_hof.append(float(np.mean(db > WIDE_DB)))
    out = {"scenes": int(len(Ms)), "scenes_per_cell": SCENES_PER_CELL, "methods": res, "edge_skip": edge,
           "single_scenes": len(wide_old), "wide_db": WIDE_DB,
           "old_python_mfocuss_wide_share_median": float(np.median(wide_old)),
           "hof_mfocuss_wide_share_median": float(np.median(wide_hof)),
           "mfocuss_one_atom_scenes": one_atom["fixed"],            # at sMF.lambdaInit (the old bench)
           "mfocuss_one_atom_pair_scenes": one_atom["fixed_pairs"],
           "mfocuss_prod_one_atom_scenes": one_atom["prod"],        # with the Lambda stage (the bench now)
           "mfocuss_prod_one_atom_pair_scenes": one_atom["prod_pairs"],
           "mfocuss_bench_one_atom_pair_scenes": one_atom["bench_pairs"],   # the bench's pair lambda
           "pair_lambda": float(E.PAIR_LAMBDA),
           "pair_scenes": int(np.sum(Ms > 1)),
           "mfocuss_prod_lambda_hist": {f"{v:g}": int(c) for v, c in zip(*np.unique(O["mfp_lambda"].ravel(), return_counts=True))},
           "mdl_count_correct": int(np.sum(O["mu_numPaths"].ravel() == Ms)),
           "pass": all(r["est_mismatch"] == 0 for r in res.values()) and edge["mismatch"] == 0
                   and all(res["MFOCUSS"][key] == 0 for key in ("count_mismatch", "support_mismatch", "lambda_mismatch"))
                   and all(res[m].get(key, 0) == 0 for m in ("MFOCUSS (bench)", "DU-MFOCUSS (untrained)")
                           for key in ("count_mismatch", "support_mismatch"))}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))
    print(f"PARITY {'PASS' if out['pass'] else 'FAIL'} | SAVED {OUT} | {time.time() - t0:.0f} s", flush=True)
    return out["pass"]


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
