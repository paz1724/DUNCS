"""Training data for the per-scene MFOCUSS (lambda, p) estimators (Task 70, 2026-12-22).

For every training and validation scene of DU-MFOCUSS (train_du_hof.build_sets: retrain_150's generator, seeds and
mix; the first N_TR / N_VA scenes), MFOCUSS runs once per (lambda, p) of the grid below, both held constant over the
iterations (the convergence condition still ends the run). Each run is scored as the bench scores it: GOSPA
(doa_scenes.gospa_sets) and MAP (mean_angle_precision of score_scene's per-source errors). The scene's data features
(HofDOA.scene_features) and the outputs of Hof's own lambda choices (the rule with the pair lambda, and the retired
table) are stored too, for the comparison in mf_lp_fit.py.

Writes data/simulations/results/mf_lp_sweep_<domain>.npz.
Usage: python deck/mf_lp_sweep.py [--datasim] [--smoke]      (env LP_WORKERS: worker processes)
"""
import sys, os, time
os.environ["EVAL150_FITTING"] = "1"                        # eval_150: skip the tuned MFOCUSS and DU weights
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"                 # NumPy only; eval_150 loads its networks on the CPU
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                         # one BLAS thread per worker: the SVDs are 5 x m
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool

DATASIM = "--datasim" in sys.argv
SMOKE = "--smoke" in sys.argv
TAG = "datasim" if DATASIM else "synth"
OUT = f"data/simulations/results/mf_lp_sweep_{TAG}{'_smoke' if SMOKE else ''}.npz"
N_TR, N_VA = (60, 40) if SMOKE else (3000, 2000)           # prefixes of DU's training (5000) and validation (3000) sets
# The grid holds every lambda the bench used (Hof's rule leaves 0.99, 0.97, 0.02; the pair lambda 3e-4) and p from
# Hof's 0.01 to 0.95; both inside (0, 1), as DU-MFOCUSS's map requires.
LAM_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 0.97, 0.99)
P_GRID = (0.01, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95)
WORKERS = int(os.environ.get("LP_WORKERS", max(1, (os.cpu_count() or 2) - 4)))
CHUNK = 10                                                  # scenes per task

_W = {}


def _init(phasor, az, cone, pair_lambda):
    from src.methods_pack.hof_doa import HofDOA
    _W["mf"] = HofDOA(phasor, az, cone)
    _W["rule"] = HofDOA(phasor, az, cone, pair_lambda=pair_lambda)                     # the bench's Hof raw row
    _W["table"] = HofDOA(phasor, az, cone, pair_lambda=pair_lambda, lambda_model="threshold")   # before 2026-12-22


def _score(est, gt):
    from deck.doa_scenes import gospa_sets, score_scene, mean_angle_precision
    return gospa_sets(est, gt), mean_angle_precision(score_scene(est, gt)[3])


def _run(chunk):
    mf = _W["mf"]
    K = mf.max_iters
    out = []
    for x, gt in chunk:
        M = len(gt)
        f = mf.scene_features(x)
        G = np.empty((len(LAM_GRID), len(P_GRID))); A = np.empty_like(G)
        for i, lam in enumerate(LAM_GRID):
            for j, p in enumerate(P_GRID):
                G[i, j], A[i, j] = _score(mf.mfocuss(x, M, np.full(K, lam), np.full(K, p)), gt)
        hof = [(*_score(_W[k].mfocuss(x, M), gt), np.nan if _W[k].last_lambda is None else _W[k].last_lambda)
               for k in ("rule", "table")]                   # no lambda: Hof skipped the call (edge rule)
        out.append((f, G, A, hof))
    return out


def main():
    t0 = time.time()
    import deck.train_du_hof as TD
    E = TD._load_bench()
    TD.DATASIM, TD.N_TR, TD.N_VA = DATASIM, N_TR, N_VA
    TR, VA = TD.build_sets(E)
    scenes = [(x, gt) for x, gt, _ in TR + VA]
    kinds = np.array([k for *_, k in TR + VA])
    split = np.array(["tr"] * len(TR) + ["va"] * len(VA))
    print(f"lambda/p sweep | {TAG} | {len(TR)} train + {len(VA)} val scenes | {len(LAM_GRID)} x {len(P_GRID)} grid | "
          f"{WORKERS} workers", flush=True)
    chunks = [scenes[i:i + CHUNK] for i in range(0, len(scenes), CHUNK)]
    res = []
    with Pool(WORKERS, initializer=_init, initargs=(E.HOF_PHASOR, E.HOF_AZ, E.FRONT[1], E.PAIR_LAMBDA)) as pool:
        for k, r in enumerate(pool.imap(_run, chunks)):
            res += r
            if (k + 1) % max(1, len(chunks) // 20) == 0:
                print(f"  {len(res)}/{len(scenes)} scenes | {time.time() - t0:.0f} s", flush=True)
    names = list(res[0][0])
    np.savez_compressed(
        OUT, lam_grid=np.array(LAM_GRID), p_grid=np.array(P_GRID), feat_names=np.array(names),
        feats=np.array([[r[0][n] for n in names] for r in res]), M=np.array([len(gt) for _, gt in scenes]),
        kind=kinds, split=split, gospa=np.array([r[1] for r in res]), map=np.array([r[2] for r in res]),
        hof_rule=np.array([r[3][0] for r in res]), hof_table=np.array([r[3][1] for r in res]),
        gt=np.array([np.pad(gt, (0, 2 - len(gt)), constant_values=np.nan) for _, gt in scenes]),
        meta=np.array(f"domain {TAG}; scenes = train_du_hof.build_sets prefixes ({N_TR} train, {N_VA} val); "
                      f"hof_* columns = (GOSPA, MAP, lambda); pair lambda {E.PAIR_LAMBDA:g}"))
    print(f"wrote {OUT} | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
