"""Which lambda and p does each block of DU-MFOCUSS's layers want? (diagnostic, 2026-12-18)

The user (2026-12-18): "lambda and p are oscillating and then gets thrown to the bounds ... verify me with graphs or
images that show why we chose the value of each parameter in each iteration".
Start from DU's trained schedule. For one block of BLOCK layers, overwrite lambda_k (or p_k) with a fixed value from a
grid, keep every other layer as trained, run DU's own output (no refinement) on validation scenes and score GOSPA.
Also: the last END_LAYERS layers set to one value ("what should the end converge to").
Score = mean over scene types of RMS GOSPA / MFOCUSS's own RMS GOSPA (1 = MFOCUSS), as train_du_hof's raw row.
Scenes: deck/train_du_hof.py's synthetic validation set (build_sets), never the bench.

    python deck/du_layer_sweep.py <M> [weights.json] [n_scenes] [workers]
        -> data/simulations/results/du_layer_sweep_m<M>.json; figures: deck/du_layer_sweep_plot.py
"""
import sys, os, json, time
from multiprocessing import Pool
if len(sys.argv) > 1:                            # spawned workers get no argv: the parent passes it in the environment
    os.environ["LAYER_SWEEP_ARGS"] = json.dumps(sys.argv[1:])
_a = json.loads(os.environ["LAYER_SWEEP_ARGS"])
M = int(_a[0])
WFILE = _a[1] if len(_a) > 1 else r"C:/GitHub/DUNCS/data/weights/du_hof_150MHz_synth.json"
N = int(_a[2]) if len(_a) > 2 else 200                  # validation scenes (pairs: equal per pair type)
WORKERS = int(_a[3]) if len(_a) > 3 else 12
OUT = rf"C:/GitHub/DUNCS/data/simulations/results/du_layer_sweep_m{M}.json"
sys.argv = [sys.argv[0]]
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np

BLOCK, END_LAYERS = 5, 20                       # layers per swept block; layers set together at the end
LAM_GRID = [1e-8, 1e-6, 1e-4, 3e-4, 1e-2, 0.1, 0.5, 0.99, 1 - 1e-6]
P_GRID = [1e-8, 1e-5, 1e-3, 1e-2, 0.1, 0.3, 0.6, 0.9, 1 - 1e-6]
G = {}


def init():
    import deck.train_du_hof as T
    from src.models_pack.du_hof_mfocuss import DUHofMFOCUSS
    E = T._load_bench()
    _, VA = T.build_sets(E)
    va = [s for s in VA if len(s[1]) == M]
    if M == 2:                                   # the same number of each pair type
        kinds = sorted({k for _, _, k in va})
        va = [s for k in kinds for s in [t for t in va if t[2] == k][: N // len(kinds)]]
    else:
        va = va[:N]
    du = DUHofMFOCUSS(E.mfocuss_hof(), n_basis=T.N_BASIS)
    du.load(WFILE)
    G.update(du=du, va=va, sched=[du.schedules(x, M) for x, _, _ in va],
             base=[du.hof.mfocuss_schedules(x, M) for x, _, _ in va])


def run(cfg):
    """cfg = (which, k0, k1, value) or ("trained"|"mfocuss",): per-scene GOSPA of DU's own output."""
    from deck.doa_scenes import gospa_sets
    du, out = G["du"], []
    for (x, gt, kind), (lam, p), (lam0, p0) in zip(G["va"], G["sched"], G["base"]):
        lam, p = np.array(lam, float), np.array(p, float)
        if cfg[0] == "mfocuss":
            lam, p = np.array(lam0, float), np.array(p0, float)
        elif cfg[0] != "trained":
            which, k0, k1, v = cfg
            (lam if which == "lam" else p)[k0:k1] = v
        est = du.hof.mfocuss(x, M, lam_sched=lam, p_sched=p)
        out.append(gospa_sets(est, gt))
    return cfg, out


def main():
    init()
    kinds = [k for _, _, k in G["va"]]
    K = len(G["sched"][0][0])
    cfgs = [("trained",), ("mfocuss",)]
    cfgs += [(w, b, b + BLOCK, v) for w, grid in (("lam", LAM_GRID), ("p", P_GRID))
             for b in range(0, K, BLOCK) for v in grid]
    cfgs += [(w, K - END_LAYERS, K, v) for w, grid in (("lam", LAM_GRID), ("p", P_GRID)) for v in grid]
    t0 = time.time()
    with Pool(WORKERS, initializer=init) as pool:
        res = {}
        for i, (cfg, g) in enumerate(pool.imap_unordered(run, cfgs)):
            res[json.dumps(cfg)] = g
            if i % 20 == 0:
                print(f"{i + 1}/{len(cfgs)} {time.time() - t0:.0f} s", flush=True)
    lam_t = np.array([s[0] for s in G["sched"]]); p_t = np.array([s[1] for s in G["sched"]])
    lam_b = np.array([s[0] for s in G["base"]]); p_b = np.array([s[1] for s in G["base"]])
    json.dump(dict(M=M, weights=WFILE, n=len(kinds), kinds=kinds, K=K, block=BLOCK, end_layers=END_LAYERS,
                   lam_grid=LAM_GRID, p_grid=P_GRID, results=res,
                   trained=dict(lam_med=np.median(lam_t, 0).tolist(), p_med=np.median(p_t, 0).tolist(),
                                lam_q=np.percentile(lam_t, [10, 90], 0).tolist(), p_q=np.percentile(p_t, [10, 90], 0).tolist()),
                   mfocuss=dict(lam_med=np.median(lam_b, 0).tolist(), p_med=np.median(p_b, 0).tolist()),
                   seconds=round(time.time() - t0)), open(OUT, "w"))
    print("SAVED", OUT, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
