"""Train DU-MFOCUSS at 150 MHz: learn the per-layer shifts on the MFOCUSS row's own (lambda, p).

The network is src/models_pack/du_hof_mfocuss.py wrapped around eval_150.mfocuss_hof(), the very HofDOA the
bench's MFOCUSS row runs on. Zero coefficients give factor 1 at every layer, so the untrained network IS that
MFOCUSS row: its own output ("raw") and, after the bench's count-aware ML refinement (eval_150.ml_refine_count),
its main row.

Its forward pass prunes atoms and reads hard peaks, so it has no useful gradient; the coefficients are
trained with CMA-ES, one set for single sources and one for pairs. The search scores the rows the bench
reports for DU-MFOCUSS on each scene type the bench scores (single; reuse15/25; multipath15/25), as the ratio
of RMS GOSPA to MFOCUSS's on the same scenes: DU's own output ("raw", against MFOCUSS's own) and its deployed row
("gated", eval_150.du_deploy -- since 2026-11-23 the refinement with a prior; eval_150.du_gate before -- against
MFOCUSS + ML refine). It minimizes the mean ratio, plus the largest ratio's
excess over 1 (a type and row where it would lose to MFOCUSS). The always-refined row, which only the guard reads,
is scored too and must not trail MFOCUSS + ML refine on validation, but is not optimized.
Until 2026-11-22 the objective's second row was the always-refined one; the gate (tuned 2026-11-22) keeps DU's own
output on coherent-looking pairs, so the deployed row is now gated. One source always refines (gated = refined),
so its objective is unchanged and its coefficients were kept (RETRAIN) -- until 2026-12-18: the coefficients now
shift lambda and p in log-odds, inside (0, 1) (du_hof_mfocuss.py), so both regimes are retrained, warm-started from
the factor-form coefficients re-expressed in the new form (factor_theta_to_logodds).

The search starts from zero coefficients (MFOCUSS), or from an earlier DU's coefficients (re-expressed on
the anchor when they multiplied another lambda; then re-expressed in the bounded form), whichever scores best on the
training scenes, if below MFOCUSS. A generation's best (and the start itself) is kept
only if, on the VALIDATION scenes, it is no worse than MFOCUSS on every type and row, and better than the current
pick on the objective. "No worse" is exact for the raw and always-refined rows (ratio <= 1; zero coefficients,
MFOCUSS itself, always qualify) and, for the gated row, the bench's own test: no type trails MFOCUSS + ML refine by
a paired bootstrap of RMS GOSPA (95 %; build_deck._pair_word). If no candidate qualifies, zero coefficients (MFOCUSS)
are saved and the log says so; until 2026-12-18 the previous weights were kept, but those broke (0, 1).

Scenes are retrain_150's (same generator, seeds, mix and training size), so DU sees what the other learned
models were trained on; the validation set is larger, so each scene type has enough scenes to compare.

--converge (2026-12-18, the user's option B): the shifts in du_hof_mfocuss.py's "converge" form -- lambda and p each
move monotonically from a start to an end value (start, end, transition layer, width: 4 coefficients per variable)
-- trained with a penalty PENALTY * mean_k (Delta_k / Delta_max)^2 on the shifts (option A), so a layer whose value
the score does not care about stays at MFOCUSS's own. It writes du_hof_150MHz_<domain>_converge.json (the deployed
weights are not touched) and starts from zero coefficients or the deployed schedule fitted in this form.

--penalty (2026-12-18, option A alone): today's cosine form with the same penalty, started from the deployed
coefficients as well; writes du_hof_150MHz_<domain>_penalty.json. Option B lost to the cosine form on synthetic pairs
(du_converge_compare_synth.json): a monotone schedule cannot do what pairs need.

Usage:  python deck/train_du_hof.py [--datasim] [--smoke] [--converge | --penalty]   (env DU_WORKERS: worker processes)
"""
import sys, os, json, time
os.environ["EVAL150_FITTING"] = "1"                        # eval_150 imported to fit DU: it skips the DU weights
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
CONVERGE = "--converge" in sys.argv                        # option B (2026-12-18): the converge form, with the penalty
PENALIZE = CONVERGE or "--penalty" in sys.argv             # option A: the penalty on the shifts (cosine form unless B)
FORM = "converge" if CONVERGE else "logodds"
TAG = "datasim" if DATASIM else "synth"
SFX = ("_converge" if CONVERGE else "_penalty" if PENALIZE else "") + ("_smoke" if SMOKE else "")   # a smoke run never
                                                           # overwrites trained weights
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
#   2026-11-21: trained on Hof's ML grid against the always-refined row, before the gate (2026-11-22).
#   2026-12-02: the last factor-form DU (deployed until 2026-12-18), backed up in pre_bounds.
# All are factor-form files: each is re-expressed in the bounded log-odds form (factor_theta_to_logodds).
# Since 2026-12-22 (Task 70) DU's anchor is the tuned MFOCUSS's per-scene (lambda, p): these fixed-anchor
# re-expressions no longer apply, so WARM is empty; the last log-odds DU (backed up in pre_lp) is a start as it is.
WARM = []
LP_WARM = [f"data/weights/pre_lp/du_hof_150MHz_{TAG}.json"]
# The regimes not retrained keep the DEPLOYED coefficients, read here before this run overwrites them (until 2026-12-18
# also a regime where no candidate qualified; now that one gets zero coefficients). Until 2026-12-01 this was pre_dugate's file: a fallback then reverted DataSim's pairs to
# the 2026-11-22 set instead of the deployed one (the verifier of 2026-12-01).
KEEP_FROM = f"data/weights/du_hof_150MHz_{TAG}.json"
COS_FROM = f"data/weights/du_hof_150MHz_{TAG}.json"        # --converge: the cosine-form DU whose schedule is a start
PENALTY = 0.01 if PENALIZE else 0.0                        # --converge / --penalty: weight of mean_k (Delta_k / Delta_max)^2 (both
                                                           # variables) added to the objective: 0.01 per shift at its bound
WARM_ANCHOR = {1: 0.01, 2: None}                           # the anchor a fixed-lambda DU is shifted to: the Lambda
                                                           # stage's usual pick on one source; None = the pair lambda
GENERATIONS = 2 if SMOKE else 60
VAL_EVERY = 1 if SMOKE else 5                              # validate the running best this often
SIGMA0 = 1.0                                               # initial CMA-ES step, in series units (= log-odds near 0)
N_BASIS = 6                                                # cosine terms per factor series
WORKERS = int(os.environ.get("DU_WORKERS", max(1, (os.cpu_count() or 2) - 4)))   # leave cores for the system
ROWS = ("raw", "refined", "gated")                         # DU's own output, always refined (the guard's), deployed
OBJ_ROWS = ("raw", "gated")                                # the rows the bench shows for DU-MFOCUSS: optimized
BASE_ROW = {"raw": "raw", "refined": "refined", "gated": "refined"}   # MFOCUSS's row each is held against
RETRAIN = (1, 2)                                           # regimes trained: both, since the (0, 1) bounds (2026-12-18)
FIT_STARTS = (-2.0, 0.0, 2.0)                              # fit_shifts: transition-layer starts (logit of k / (K - 1))
BOOT, BOOT_SEED, BOOT_CI = 2000, 0, (2.5, 97.5)            # the deck's paired bootstrap (build_deck._pair_word)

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
    _W["E"], _W["du"] = E, DUHofMFOCUSS(E.mfocuss_tuned(TAG), n_basis=N_BASIS, form=FORM)   # Task 70: the tuned MFOCUSS


def _score(args):
    """Per scene: (kind, GOSPA per ROWS: DU's own output, always refined, and gated as the bench deploys it)."""
    from deck.doa_scenes import gospa_sets
    theta, scenes = args
    E, du = _W["E"], _W["du"]
    out = []
    for x, gt, kind in scenes:
        raw = du(x, len(gt), theta)
        ref = E.ml_refine_count(x, raw, len(gt), drop_edge=False)   # du_deploy's candidate: all M
        gated = E.du_deploy(x, raw, ref, len(gt))[0]
        out.append((kind, *(gospa_sets(e, gt) for e in (raw, ref, gated))))
    return out


def gospa_by_kind(pool, theta, scenes, chunks):
    """{(kind, row): per-scene GOSPA}, the scenes in one fixed order (so two thetas' arrays pair scene by scene)."""
    parts = pool.map(_score, [(theta, scenes[i::chunks]) for i in range(chunks)])
    acc = {}
    for kind, *gs in (r for p in parts for r in p):
        for row, g in zip(ROWS, gs):
            acc.setdefault((kind, row), []).append(g)
    return {k: np.asarray(v, float) for k, v in sorted(acc.items())}


def rms_of(g):
    return {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in g.items()}


def rms_by_kind(pool, theta, scenes, chunks):
    """{(kind, row): RMS GOSPA} over the scenes."""
    return rms_of(gospa_by_kind(pool, theta, scenes, chunks))


def trails(g, g_base, idx):
    """{(kind, row): True where the row trails MFOCUSS's (BASE_ROW)}: exact for raw and refined (ratio > 1), the
    paired bootstrap of RMS GOSPA for the gated row (idx: {kind: resample indices}, fixed across candidates)."""
    rms = lambda v: np.sqrt(np.mean(v ** 2, axis=-1))
    out = {}
    for (kind, row), v in g.items():
        b = g_base[(kind, BASE_ROW[row])]
        if row == "gated":
            out[(kind, row)] = bool(np.percentile(rms(v[idx[kind]]) - rms(b[idx[kind]]), BOOT_CI)[0] > 0)
        else:
            out[(kind, row)] = bool(rms(v) > rms(b))
    return out


def fit_shifts(du, target):
    """Coefficients of du's form whose shifts come closest (least squares over the layers) to target = (shift on lambda,
    shift on p), each from several transition starts; for a warm start."""
    from scipy.optimize import least_squares
    out = []
    for tgt in target:
        fits = [least_squares(lambda th: du.s_max * np.tanh(du.raw_shift(th) / du.s_max) - tgt,
                              np.r_[np.zeros(du.n_coef - 2), c0, 0.0] if du.form == "converge" else np.zeros(du.n_coef))
                for c0 in FIT_STARTS]
        out.append(min(fits, key=lambda r: r.cost).x)
    return np.array(out)


def objective(rms, base):
    """Over (type, row in OBJ_ROWS): the mean ratio to MFOCUSS's row (BASE_ROW), plus the largest ratio's excess
    over 1; MFOCUSS's own rows score 1. Also every (type, row)'s ratio, in sorted key order, for the validation check."""
    r = {k: rms[k] / base[(k[0], BASE_ROW[k[1]])] for k in sorted(rms)}
    o = np.array([v for k, v in r.items() if k[1] in OBJ_ROWS])
    return float(np.mean(o) + max(0.0, np.max(o) - 1.0)), np.array(list(r.values()))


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
    from src.models_pack.du_hof_mfocuss import DUHofMFOCUSS, factor_theta_to_logodds
    TR, VA = build_sets(E)
    print(f"DU-MFOCUSS | domain={TAG} | {len(TR)} train / {len(VA)} val | workers={WORKERS} | "
          f"MFOCUSS pair lambda {E.PAIR_LAMBDA:g}", flush=True)
    du = DUHofMFOCUSS(E.mfocuss_tuned(TAG), n_basis=N_BASIS, form=FORM)
    log = {"domain": TAG, "n_basis": N_BASIS, "pair_lambda": E.PAIR_LAMBDA, "rows": list(ROWS), "regimes": {},
           "anchor": du.anchor(),
           "ml_refine": {"grid_step_deg": round(float(E.MG[1] - E.MG[0]), 6),     # what the refined row's score ran on
                         "min_peak_sep_deg": E.ML_MIN_PEAK_SEP_DEG}}
    log["retrained"] = list(RETRAIN)
    log["objective_rows"], log["base_row"] = list(OBJ_ROWS), BASE_ROW
    log["form"], log["s_max"], log["penalty"] = du.form, du.s_max, PENALTY
    if any(M not in RETRAIN for M in du.REGIMES):
        kept = DUHofMFOCUSS(E.mfocuss_tuned(TAG), n_basis=N_BASIS)
        kept.load(KEEP_FROM)
        old_log = json.load(open(KEEP_FROM.replace(".json", "_log.json")))
    for M in du.REGIMES:
        if M not in RETRAIN:
            du.theta[M] = kept.theta[M].copy()
            log["regimes"][str(M)] = dict(old_log["regimes"][str(M)], kept_from=KEEP_FROM)
    with Pool(WORKERS, initializer=_init_worker) as pool:
        for M in RETRAIN:
            tr = [s for s in TR if (len(s[1]) == 1) == (M == 1)][: TR_SUBSET[M]]
            va = [s for s in VA if (len(s[1]) == 1) == (M == 1)]
            zero = np.zeros(2 * du.n_coef)
            pen = lambda th: PENALTY * float(np.mean(np.square(np.concatenate(du.shifts(M, th)) / du.s_max)))
            base_tr, g_base_va = rms_by_kind(pool, zero, tr, WORKERS), gospa_by_kind(pool, zero, va, WORKERS)
            base_va = rms_of(g_base_va)
            rng_b = np.random.default_rng(BOOT_SEED)
            idx = {k: rng_b.integers(0, len(v), (BOOT, len(v))) for (k, r), v in g_base_va.items() if r == "raw"}

            def validate(theta):
                """(objective, ratios, no row trails MFOCUSS's, the (type, row)s that trail) on the validation scenes."""
                g = gospa_by_kind(pool, theta, va, WORKERS)
                f, r = objective(rms_of(g), base_va)
                t = trails(g, g_base_va, idx)
                return f + pen(theta), r, not any(t.values()), sorted(f"{k}/{w}" for (k, w), v in t.items() if v)
            print(f"M={M}: MFOCUSS (theta=0) train " + " ".join(f"{k}/{r} {v:.3f}" for (k, r), v in base_tr.items())
                  + " | val " + " ".join(f"{k}/{r} {v:.3f}" for (k, r), v in base_va.items()), flush=True)
            start, start_f, start_name = zero, objective(base_tr, base_tr)[0], "MFOCUSS (theta = 0)"
            warm_f = {}
            if CONVERGE and os.path.exists(COS_FROM):          # the deployed cosine-form schedule, fitted monotone
                cos = DUHofMFOCUSS(E.mfocuss_tuned(TAG), n_basis=N_BASIS).load(COS_FROM)
                if cos.form == "logodds":
                    warm = fit_shifts(du, cos.shifts(M)).ravel()
                    name = "the deployed DU's schedule, fitted in the converge form"
                    warm_f[name] = objective(rms_by_kind(pool, warm, tr, WORKERS), base_tr)[0] + pen(warm)
                    print(f"M={M}: {name}: train objective {warm_f[name]:.4f}", flush=True)
                    if warm_f[name] < start_f:
                        start, start_f, start_name = warm, warm_f[name], name
            if PENALIZE and not CONVERGE and os.path.exists(COS_FROM):   # --penalty: the deployed coefficients as a start
                cos = DUHofMFOCUSS(E.mfocuss_tuned(TAG), n_basis=N_BASIS).load(COS_FROM)
                warm = cos.theta[M].ravel().copy()
                name = "the deployed DU (cosine form)"
                warm_f[name] = objective(rms_by_kind(pool, warm, tr, WORKERS), base_tr)[0] + pen(warm)
                print(f"M={M}: {name}: train objective {warm_f[name]:.4f}", flush=True)
                if warm_f[name] < start_f:
                    start, start_f, start_name = warm, warm_f[name], name
            for path in ([] if CONVERGE else LP_WARM):              # Task 70: the pre-estimator DU's shifts, as they are
                if not os.path.exists(path):
                    continue
                warm = np.asarray(json.load(open(path))["theta"][str(M)], float).ravel()
                name = f"previous DU's shifts ({path.split('/')[-2]}), on the tuned (lambda, p)"
                warm_f[name] = objective(rms_by_kind(pool, warm, tr, WORKERS), base_tr)[0]
                print(f"M={M}: {name}: train objective {warm_f[name]:.4f}", flush=True)
                if warm_f[name] < start_f:
                    start, start_f, start_name = warm, warm_f[name], name
            for path, lam in ([] if CONVERGE else WARM):
                if not os.path.exists(path):
                    continue
                old = json.load(open(path))
                warm = np.asarray(old["theta"][str(M)], float).copy()
                anchor = WARM_ANCHOR[M] or E.PAIR_LAMBDA
                if lam is not None:
                    warm[0, 0] += np.log(lam / anchor)
                warm = factor_theta_to_logodds(warm, du.basis, anchor, du.hof.p_init, du.s_max,
                                               old.get("p_max", 1.0))
                name = f"previous DU ({path.split('/')[-2]}{', re-anchored' if lam is not None else ''})"
                warm_f[name] = objective(rms_by_kind(pool, warm.ravel(), tr, WORKERS), base_tr)[0]
                print(f"M={M}: {name}: train objective {warm_f[name]:.4f}", flush=True)
                if warm_f[name] < start_f:
                    start, start_f, start_name = warm.ravel(), warm_f[name], name
            es = CMAES(start, SIGMA0, seed=1000 + M)
            f0, r0, ok0, t0_ = validate(zero)                       # theta = 0: MFOCUSS, its own refinement gated
            best = {"f": f0 if ok0 else np.inf, "theta": zero.copy(), "ratios": r0, "gen": 0, "name": "MFOCUSS (theta = 0)"}
            # The start's own validation: a warm start is a candidate pick like any generation's best
            start_val, start_ratios, start_ok, start_trails = validate(start)
            if start_ok and start_val < best["f"]:
                best = {"f": start_val, "theta": start.copy(), "ratios": start_ratios, "gen": 0, "name": start_name}
            gen_best, gen_best_f = start.copy(), start_f
            hist = [{"gen": 0, "train": start_f, "val": start_val, "val_ratios": start_ratios.tolist(),
                     "val_ok": start_ok, "val_trails": start_trails, "val_measured": True,
                     "zero_val": f0, "zero_ok": ok0, "zero_trails": t0_,
                     "sigma": SIGMA0, "start": start_name, "warm_train": warm_f}]
            for gen in range(1, GENERATIONS + 1):
                X = es.ask()
                f = np.array([objective(rms_by_kind(pool, x, tr, WORKERS), base_tr)[0] + pen(x) for x in X])
                es.tell(X, f)
                if f.min() < gen_best_f:
                    gen_best_f, gen_best = float(f.min()), X[int(np.argmin(f))].copy()
                rec = {"gen": gen, "train": gen_best_f, "sigma": es.sigma}
                if gen % VAL_EVERY == 0 or gen == GENERATIONS:
                    fv, rv, okv, tv = validate(gen_best)
                    rec.update(val=fv, val_ratios=rv.tolist(), val_ok=okv, val_trails=tv)
                    if okv and fv < best["f"]:
                        best = {"f": fv, "theta": gen_best.copy(), "ratios": rv, "gen": gen, "name": f"gen {gen}"}
                hist.append(rec)
                print(f"M={M} gen {gen:3d} | train {gen_best_f:.4f} | "
                      + (f"val {rec['val']:.4f} max ratio {max(rec['val_ratios']):.3f} "
                         f"{'ok' if rec['val_ok'] else 'LOSES a type'} (pick {best['f']:.4f} @ gen {best['gen']}) | "
                         if "val" in rec else "")
                      + f"sigma {es.sigma:.3f} | {time.time() - t0:.0f} s", flush=True)
            if not np.isfinite(best["f"]):                         # nothing qualified, MFOCUSS included: MFOCUSS
                best = {"f": float("nan"), "theta": zero.copy(), "ratios": r0, "gen": -1,
                        "name": "none qualified: MFOCUSS (theta = 0)"}
                print(f"M={M}: NO candidate qualified on validation; saved theta = 0 (MFOCUSS)", flush=True)
            du.theta[M] = best["theta"].reshape(2, du.n_coef)
            s_lam, s_p = du.shifts(M)
            val_rms = {f"{k}/{r}": v for (k, r), v in rms_by_kind(pool, best["theta"], va, WORKERS).items()}
            log["regimes"][str(M)] = {"mfocuss_train": {f"{k}/{r}": v for (k, r), v in base_tr.items()},
                                      "mfocuss_val": {f"{k}/{r}": v for (k, r), v in base_va.items()},
                                      "du_val": val_rms, "best_val_objective": best["f"], "best_gen": best["gen"],
                                      "penalty_at_pick": pen(best["theta"]),   # inside best_val_objective (--converge)
                                      "pick": best["name"],
                                      "best_val_ratios": dict(zip(val_rms, np.asarray(best["ratios"]).tolist())),
                                      "theta": best["theta"].tolist(), "lambda_shift": s_lam.tolist(),
                                      "p_shift": s_p.tolist(), "history": hist}
            du.save(OUT)
            json.dump(log, open(LOG, "w"), indent=1)
            print(f"M={M}: saved -> {OUT} | val objective 1 (MFOCUSS) -> {best['f']:.4f} | "
                  + " ".join(f"{k} {v:.3f} (MF {log['regimes'][str(M)]['mfocuss_val'][k]:.3f})" for k, v in val_rms.items()),
                  flush=True)
    print(f"DONE in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
