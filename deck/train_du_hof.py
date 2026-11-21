"""Train DU-MFOCUSS at 150 MHz: learn the per-layer factors on the MFOCUSS row's own (lambda, p).

The network is src/models_pack/du_hof_mfocuss.py wrapped around eval_150.mfocuss_hof(), the very HofDOA the
bench's MFOCUSS row runs on. Zero coefficients give factor 1 at every layer, so the untrained network IS that
MFOCUSS row: its own output ("raw") and, after the bench's count-aware ML refinement (eval_150.ml_refine_count),
its main row.

Its forward pass prunes atoms and reads hard peaks, so it has no useful gradient; the coefficients are
trained with CMA-ES, one set for single sources and one for pairs. The search scores BOTH rows the bench
reports for DU-MFOCUSS (raw and refined) on each scene type the bench scores (single; reuse15/25;
multipath15/25), as the ratio of RMS GOSPA to MFOCUSS's on the same scenes. It minimizes the mean ratio,
plus the largest ratio's excess over 1 (a type and row where it would lose to MFOCUSS).

The search starts from zero coefficients (MFOCUSS), or from an earlier DU's coefficients (re-expressed on
the anchor when they multiplied another lambda), whichever scores best on the training scenes, if below MFOCUSS. A generation's best (and the start itself) is kept
only if, on the VALIDATION scenes, it is no worse than MFOCUSS on every type and row, and better than the current
pick on the objective. Zero coefficients (MFOCUSS) always qualify, so the trained network is never worse than
MFOCUSS on any validation type.

Scenes are retrain_150's (same generator, seeds, mix and training size), so DU sees what the other learned
models were trained on; the validation set is larger, so each scene type has enough scenes to compare.

Usage:  python deck/train_du_hof.py [--datasim] [--smoke]
"""
import sys, os, json, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")       # NumPy only: keep the GPU free (eval_150 loads torch models)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                         # one BLAS thread per worker: the SVDs are 5 x m, and the
                                                           # WORKERS processes already fill the cores
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool

DATASIM = "--datasim" in sys.argv
SMOKE = "--smoke" in sys.argv
TAG = "datasim" if DATASIM else "synth"
SFX = "_smoke" if SMOKE else ""                            # a smoke run never overwrites trained weights
OUT = f"data/weights/du_hof_150MHz_{TAG}{SFX}.json"
LOG = f"data/weights/du_hof_150MHz_{TAG}{SFX}_log.json"
N_TR, N_VA = (400, 300) if SMOKE else (5000, 3000)        # retrain_150's training size; 3x its validation
TR_SEED, VA_SEED = 101, 202                                # retrain_150's seeds
SINGLE_FRAC, COH_FRAC = 0.34, 0.33                         # retrain_150's mix
TR_SUBSET = {1: 800, 2: 1200}                              # training scenes per objective call
# Earlier DUs as further starts, each used if it beats MFOCUSS and the other starts on training:
# (weights, the lambda their factors multiplied; None = this anchor, no shift).
#   2026-10-27: factors on a FIXED lambda 0.99, re-expressed on the anchor (the constant cosine term shifted by
#               log(0.99 / anchor)).
#   2026-11-19: factors on this anchor, trained against the ML refinement before it moved onto Hof's ML grid and
#               spacing (2026-11-20).
WARM = [(f"data/weights/pre_anchor/du_hof_150MHz_{TAG}.json", 0.99),
        (f"data/weights/pre_hofgrid/du_hof_150MHz_{TAG}.json", None)]
WARM_ANCHOR = {1: 0.01, 2: None}                           # the anchor a fixed-lambda DU is shifted to: the Lambda
                                                           # stage's usual pick on one source; None = the pair lambda
GENERATIONS = 2 if SMOKE else 60
VAL_EVERY = 1 if SMOKE else 5                              # validate the running best this often
SIGMA0 = 1.0                                               # initial CMA-ES step, in log-factor units
N_BASIS = 6                                                # cosine terms per factor series
WORKERS = max(1, (os.cpu_count() or 2) - 4)                # leave cores for the system and other jobs
ROWS = ("raw", "refined")                                  # DU-MFOCUSS (raw) and the DU-MFOCUSS main row

_W = {}


def _load_bench():
    argv, sys.argv = sys.argv, [sys.argv[0]]               # eval_150 parses its own argv at import
    try:
        import deck.eval_150 as E
    finally:
        sys.argv = argv
    return E


def _init_worker():
    from src.models_pack.du_hof_mfocuss import DUHofMFOCUSS
    E = _load_bench()
    _W["E"], _W["du"] = E, DUHofMFOCUSS(E.mfocuss_hof(), n_basis=N_BASIS)


def _score(args):
    """Per scene: (kind, GOSPA of DU's own output, GOSPA after the bench's refinement) under theta."""
    from deck.doa_scenes import gospa_sets
    theta, scenes = args
    E, du = _W["E"], _W["du"]
    out = []
    for x, gt, kind in scenes:
        raw = du(x, len(gt), theta)
        out.append((kind, gospa_sets(raw, gt), gospa_sets(E.ml_refine_count(x, raw, len(gt)), gt)))
    return out


def rms_by_kind(pool, theta, scenes, chunks):
    """{(kind, row): RMS GOSPA} over the scenes."""
    parts = pool.map(_score, [(theta, scenes[i::chunks]) for i in range(chunks)])
    acc = {}
    for kind, g_raw, g_ref in (r for p in parts for r in p):
        for row, g in zip(ROWS, (g_raw, g_ref)):
            acc.setdefault((kind, row), []).append(g)
    return {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in sorted(acc.items())}


def objective(rms, base):
    """Mean ratio to MFOCUSS over (type, row), plus the largest ratio's excess over 1. MFOCUSS itself scores 1."""
    r = np.array([rms[k] / base[k] for k in base])
    return float(np.mean(r) + max(0.0, np.max(r) - 1.0)), r


class CMAES:
    """Plain (mu/mu_w, lambda)-CMA-ES with rank-one and rank-mu updates (Hansen's tutorial defaults)."""

    def __init__(self, x0, sigma0, seed):
        n = len(x0)
        self.rng = np.random.default_rng(seed)
        self.n, self.m, self.sigma = n, np.array(x0, float), float(sigma0)
        self.lam = 4 + int(3 * np.log(n))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
        self.pc, self.ps, self.C = np.zeros(n), np.zeros(n), np.eye(n)
        self.gen = 0

    def ask(self):
        d, B = np.linalg.eigh(self.C)
        self._BD = B * np.sqrt(np.maximum(d, 1e-20))
        self._z = self.rng.standard_normal((self.lam, self.n))
        return self.m + self.sigma * self._z @ self._BD.T

    def tell(self, X, f):
        idx = np.argsort(f)[: self.mu]
        old = self.m
        self.m = self.w @ X[idx]
        y = (self.m - old) / self.sigma
        d, B = np.linalg.eigh(self.C)
        Cinvsqrt = B @ np.diag(1 / np.sqrt(np.maximum(d, 1e-20))) @ B.T
        self.gen += 1
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * Cinvsqrt @ y
        hsig = (np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chiN
                < 1.4 + 2 / (self.n + 1))
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * y
        Y = (X[idx] - old) / self.sigma
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (Y.T * self.w) @ Y)
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1))


def build_sets(E):
    """retrain_150.build_set (synthetic or DataSim scenes), as (x, gt_deg, kind); kind names the bench scenario."""
    from deck.doa_scenes import make_scene, draw_angles, RHO_PARTIAL, POWER_IMBALANCE

    def build_set(n, seed):
        rng = np.random.default_rng(seed); out = []
        for _ in range(n):
            u = rng.random()
            if u < SINGLE_FRAC:
                gt = draw_angles(rng, 1); rho, pw, kind = 0.0, None, "single"
            else:
                gap = 15.0 if rng.random() < 0.5 else 25.0
                gt = draw_angles(rng, 2, gap_deg=gap)
                coh = u > SINGLE_FRAC + COH_FRAC
                rho = RHO_PARTIAL if coh else 0.0
                pw = None if coh else [float(rng.uniform(*POWER_IMBALANCE)), 1.0]
                kind = f"{'multipath' if coh else 'reuse'}{gap:.0f}"
            x, _ = make_scene(E.steer, gt, rng, T=E.T, rho=rho, powers=pw, datasim=DATASIM)
            out.append((x, np.sort(gt), kind))
        return out

    return build_set(N_TR, TR_SEED), build_set(N_VA, VA_SEED)


def main():
    t0 = time.time()
    E = _load_bench()
    from src.models_pack.du_hof_mfocuss import DUHofMFOCUSS
    TR, VA = build_sets(E)
    print(f"DU-MFOCUSS | domain={TAG} | {len(TR)} train / {len(VA)} val | workers={WORKERS} | "
          f"MFOCUSS pair lambda {E.PAIR_LAMBDA:g}", flush=True)
    du = DUHofMFOCUSS(E.mfocuss_hof(), n_basis=N_BASIS)
    log = {"domain": TAG, "n_basis": N_BASIS, "pair_lambda": E.PAIR_LAMBDA, "rows": list(ROWS), "regimes": {},
           "ml_refine": {"grid_step_deg": round(float(E.MG[1] - E.MG[0]), 6),     # what the refined row's score ran on
                         "min_peak_sep_deg": E.ML_MIN_PEAK_SEP_DEG}}
    with Pool(WORKERS, initializer=_init_worker) as pool:
        for M in du.REGIMES:
            tr = [s for s in TR if (len(s[1]) == 1) == (M == 1)][: TR_SUBSET[M]]
            va = [s for s in VA if (len(s[1]) == 1) == (M == 1)]
            zero = np.zeros(2 * N_BASIS)
            base_tr, base_va = rms_by_kind(pool, zero, tr, WORKERS), rms_by_kind(pool, zero, va, WORKERS)
            print(f"M={M}: MFOCUSS (theta=0) train " + " ".join(f"{k}/{r} {v:.3f}" for (k, r), v in base_tr.items())
                  + " | val " + " ".join(f"{k}/{r} {v:.3f}" for (k, r), v in base_va.items()), flush=True)
            start, start_f, start_name = zero, 1.0, "MFOCUSS (theta = 0)"
            warm_f = {}
            for path, lam in WARM:
                if not os.path.exists(path):
                    continue
                warm = np.asarray(json.load(open(path))["theta"][str(M)], float).copy()
                if lam is not None:
                    warm[0, 0] += np.log(lam / (WARM_ANCHOR[M] or E.PAIR_LAMBDA))
                name = f"previous DU ({path.split('/')[-2]}{', re-anchored' if lam is not None else ''})"
                warm_f[name] = objective(rms_by_kind(pool, warm.ravel(), tr, WORKERS), base_tr)[0]
                print(f"M={M}: {name}: train objective {warm_f[name]:.4f}", flush=True)
                if warm_f[name] < start_f:
                    start, start_f, start_name = warm.ravel(), warm_f[name], name
            es = CMAES(start, SIGMA0, seed=1000 + M)
            best = {"f": 1.0, "theta": zero.copy(), "ratios": np.ones(len(base_va)), "gen": 0}
            # The start's own validation: a warm start is a candidate pick like any generation's best
            start_val, start_ratios = objective(rms_by_kind(pool, start, va, WORKERS), base_va)
            if np.all(start_ratios <= 1.0) and start_val < best["f"]:
                best = {"f": start_val, "theta": start.copy(), "ratios": start_ratios, "gen": 0}
            gen_best, gen_best_f = start.copy(), start_f
            hist = [{"gen": 0, "train": start_f, "val": start_val, "val_ratios": start_ratios.tolist(),
                     "val_ok": bool(np.all(start_ratios <= 1.0)), "val_measured": True,
                     "sigma": SIGMA0, "start": start_name, "warm_train": warm_f}]
            for gen in range(1, GENERATIONS + 1):
                X = es.ask()
                f = np.array([objective(rms_by_kind(pool, x, tr, WORKERS), base_tr)[0] for x in X])
                es.tell(X, f)
                if f.min() < gen_best_f:
                    gen_best_f, gen_best = float(f.min()), X[int(np.argmin(f))].copy()
                rec = {"gen": gen, "train": gen_best_f, "sigma": es.sigma}
                if gen % VAL_EVERY == 0 or gen == GENERATIONS:
                    fv, rv = objective(rms_by_kind(pool, gen_best, va, WORKERS), base_va)
                    rec.update(val=fv, val_ratios=rv.tolist(), val_ok=bool(np.all(rv <= 1.0)))
                    if rec["val_ok"] and fv < best["f"]:
                        best = {"f": fv, "theta": gen_best.copy(), "ratios": rv, "gen": gen}
                hist.append(rec)
                print(f"M={M} gen {gen:3d} | train {gen_best_f:.4f} | "
                      + (f"val {rec['val']:.4f} max ratio {max(rec['val_ratios']):.3f} "
                         f"{'ok' if rec['val_ok'] else 'LOSES a type'} (pick {best['f']:.4f} @ gen {best['gen']}) | "
                         if "val" in rec else "")
                      + f"sigma {es.sigma:.3f} | {time.time() - t0:.0f} s", flush=True)
            du.theta[M] = best["theta"].reshape(2, N_BASIS)
            f_lam, f_p = du.factors(M)
            val_rms = {f"{k}/{r}": v for (k, r), v in rms_by_kind(pool, best["theta"], va, WORKERS).items()}
            log["regimes"][str(M)] = {"mfocuss_train": {f"{k}/{r}": v for (k, r), v in base_tr.items()},
                                      "mfocuss_val": {f"{k}/{r}": v for (k, r), v in base_va.items()},
                                      "du_val": val_rms, "best_val_objective": best["f"], "best_gen": best["gen"],
                                      "best_val_ratios": dict(zip(val_rms, np.asarray(best["ratios"]).tolist())),
                                      "theta": best["theta"].tolist(), "lambda_factor": f_lam.tolist(),
                                      "p_factor": f_p.tolist(), "history": hist}
            du.save(OUT)
            json.dump(log, open(LOG, "w"), indent=1)
            print(f"M={M}: saved -> {OUT} | val objective 1 (MFOCUSS) -> {best['f']:.4f} | "
                  + " ".join(f"{k} {v:.3f} (MF {log['regimes'][str(M)]['mfocuss_val'][k]:.3f})" for k, v in val_rms.items()),
                  flush=True)
    print(f"DONE in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
