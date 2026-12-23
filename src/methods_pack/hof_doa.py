"""NumPy ports of Hof's cArray DOA code (C:/GitHub/Hof/DOA1/Code/Classes/cArray.m).

Each function mirrors one MATLAB routine line for line, in float64, so the bench runs the SAME
algorithm as the Hof engine. deck/hof_parity.py runs the MATLAB originals on the bench scenes and
checks these ports against them (spectra to machine precision, estimates exactly).

Defaults are Hof's production configuration, cArray.Define_default_excel_params_HH_DOA, plus the
two stages cArray.Calc_DOA_Core wraps around the DF in Excel_core_wrapper("DOA"): the Lambda stage
that picks MFOCUSS's lambda per scene (Hof's deployed lambda_rule since 2026-12-22; the retired eigEntropy
table before), and Filter_non_valid_DFs' one-peak-per-cluster rule. The
bench overrides only its protocol: the source count is known (numPeaks = M) and peaks are searched
inside its source cone (discardDfFOV = cone).
"""
import json
import os
import numpy as np

EPS = np.finfo(float).eps            # MATLAB eps: the power floor of Calc_power_spectrum
FOV_DEG = 180.0                      # sAlg.FOV_deg: Hof's steering grid spans +/- this
ANGLE_RES_DEG = 0.1                  # sAlg.angleRes_deg: its spacing
# Hof's Lambda estimator since 2026-11-23: cLambdaRegressor 'lambda_rule', a loss-aware tree on two eigen features
# (cLambdaRegressor.Evaluate_lambda_rule / Predict_lambda_rule). The file is a byte copy of Hof's deployed rule,
# Auxiliary/Data/Classifiers/CImplementationSpec/models_export/lambda_rule.json (trained 2026-11-23 14:27). The bench
# uses it since 2026-12-22 (the user: "take the lambda of hof and not the retired").
LAMBDA_RULE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hof_lambda_rule.json")
LAMBDA_MODELS = ("rule", "threshold")  # HofDOA(lambda_model=): Hof's lambda_rule, or the retired table below
# RETIRED (Hof, 2026-11-23): the old Lambda stage, cLambdaRegressor 'lambda_threshold' (bUseBestNonNNModel), from Hof's
# Auxiliary/Data/Classifiers/LambdaRegressor/Performance/nSamples_2400/FRB/Standalone/Regressor/
# lambda_threshold_summary.json: each lambda bucket and the median eigEntropy of its training scenes.
LAMBDA_BUCKETS = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
LAMBDA_BUCKET_MEDIANS = (0.2604295211224455, 0.40836004128265985, 0.5287518482881661, 0.47627354442395153,
                         0.45181772129251574, 0.503166078711526, 0.5937807031830659, 0.6091378855045061,
                         0.4644253033153536, 0.5888241466766958, 0.5374774633821274, 0.37959535426761304,
                         0.6810625795333811)


def hof_azimuths():
    """sSim.Azimuth_All: -FOV_deg:angleRes_deg:FOV_deg (rounded to the grid's own decimals)."""
    return np.round(np.arange(-FOV_DEG, FOV_DEG + ANGLE_RES_DEG / 2, ANGLE_RES_DEG), 1)


def matlab_azimuths():
    """The same grid as MATLAB's colon operator stores it, bit for bit: the first half a + k d, the
    second b - (n - k) d. Hof's peak gaps are taken on these values (a nominal 3.0 can be 2.99999...)."""
    n = int(round(2 * FOV_DEG / ANGLE_RES_DEG))
    k = np.arange(n + 1)
    return np.where(k <= n // 2, -FOV_DEG + k * ANGLE_RES_DEG, FOV_DEG - (n - k) * ANGLE_RES_DEG)


def eig_entropy(x):
    """cHofEstimator.Calc_MDL_AIC's eigEntropy: the entropy of the eigenvalue shares of x x^H / L,
    normalized by its largest entry."""
    R = (x @ x.conj().T) / x.shape[1]
    R = R / (np.max(np.abs(R)) + EPS)
    ev = np.sort(np.abs(np.linalg.eigvalsh(R)))[::-1]
    p = ev / np.sum(ev)
    return -np.sum(p * np.log(p + EPS))


def eig_features(x):
    """cHofEstimator.Calc_MDL_AIC's eigen features of R = x x^H / L, normalized by its largest entry (MATLAB
    order and formulas; std with N - 1, as MATLAB's std). Scale-free: they read the eigenvalue shape only."""
    R = (x @ x.conj().T) / x.shape[1]
    R = R / (np.max(np.abs(R)) + EPS)
    ev = np.sort(np.abs(np.linalg.eigvalsh(R)))[::-1]
    s = np.sum(ev)
    p = ev / s if s > 0 else np.full(len(ev), 1.0 / len(ev))
    tail = ev[1:]
    return {"eigRatio_dB": 10 * np.log10(ev[0] / (ev[1] if ev[1] > 0 else EPS)),
            "logCond": np.log(ev[0] / (ev[-1] if ev[-1] > 0 else EPS)),
            "eigEntropy": -np.sum(p * np.log(p + EPS)),
            "secondEigRatio_dB": 10 * np.log10(ev[1] / (ev[2] if len(ev) >= 3 and ev[2] > 0 else EPS)),
            "topEigDominance": ev[0] / s if s > 0 else 0.0,
            "noiseFloorCV": (np.std(tail, ddof=1) / np.mean(tail)) if len(ev) >= 3 and np.mean(tail) > 0 else 0.0}


def peak_beam_ratio(x, Af):
    """cHofEstimator.Compute_steering_features' peakBeamRatio: the largest beamformer output over its mean, on the
    focused unit-column steering matrix."""
    beam = np.sum(np.abs(Af.conj().T @ x) ** 2, axis=1) / x.shape[1]
    return float(np.max(beam) / max(np.mean(beam), EPS))


def load_lambda_rule(path=LAMBDA_RULE_FILE):
    """cLambdaRegressor.Load_lambda_rule: the tree (0-based children; feature -1 = leaf), its features, default."""
    d = json.load(open(path, encoding="utf-8"))
    t = d["tree"]
    hx = t.get("threshold_hex") or [""] * len(t["threshold"])     # the trained doubles exactly, as MATLAB reads them
    thr = [float(np.frombuffer(bytes.fromhex(h), ">f8")[0]) if h else (np.nan if v is None else float(v))
           for h, v in zip(hx, t["threshold"])]
    return {"features": list(d["features"]), "default": float(d["default_lambda"]),
            "feature": list(t["feature"]), "threshold": thr,
            "left": list(t["left"]), "right": list(t["right"]),
            "lambda": [np.nan if v is None else float(v) for v in t["lambda"]]}


def predict_lambda_rule(rule, feats):
    """cLambdaRegressor.Predict_lambda_rule: x(f) <= threshold goes left; a NaN feature on the path gives the
    default lambda."""
    k = 0
    while rule["feature"][k] >= 0:
        v = feats[rule["features"][rule["feature"][k]]]
        if np.isnan(v):
            return rule["default"]
        k = rule["left"][k] if v <= rule["threshold"][k] else rule["right"][k]
    return rule["lambda"][k]


def matlab_findpeaks(y, x, npeaks, min_peak_distance=0.0):
    """MATLAB findpeaks(y, x, 'SortStr','descend', 'NPeaks',n, 'MinPeakDistance',d) -> (pks, locs).

    A peak is a sample above both neighbours; the end samples never are; a plateau counts once,
    at its first sample. MinPeakDistance keeps the larger peak of any pair closer than d (in x
    units). The survivors are returned largest first, at most npeaks of them.
    """
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    # findLocalMaxima: bookend with NaN, keep the first of equal neighbours, then sign changes
    yt = np.concatenate([[np.nan], y, [np.nan]])
    it = np.arange(len(yt))
    fin = ~np.isnan(yt)
    neq = np.concatenate([[0], 1 + np.where((yt[:-1] != yt[1:]) & (fin[:-1] | fin[1:]))[0]])
    it = it[neq]
    with np.errstate(invalid="ignore"):
        s = np.sign(np.diff(yt[it]))
        imax = 1 + np.where(np.diff(s) < 0)[0]
    ipk = it[imax] - 1
    # findPeaksSeparatedByMoreThanMinPeakDistance: larger peaks first (MATLAB's sort is stable)
    if len(ipk) and min_peak_distance > 0:
        order = np.argsort(-y[ipk], kind="stable")
        locs = x[ipk][order]
        dele = np.zeros(len(locs), bool)
        for i in range(len(locs)):
            if not dele[i]:
                dele |= (locs >= locs[i] - min_peak_distance) & (locs <= locs[i] + min_peak_distance)
                dele[i] = False
        ipk = ipk[np.sort(order[~dele])]
    ipk = ipk[np.argsort(-y[ipk], kind="stable")][:npeaks]           # orderPeaks + keepAtMostNpPeaks
    return y[ipk], x[ipk]


def unit_norm_steering(phasor):
    """cArray.Get_all_steering_vectors: every column scaled to unit norm."""
    return phasor / np.sqrt(np.sum(np.abs(phasor) ** 2, axis=0))


def bf_spectrum(x, Af):
    """The ML (beamscan) spectrum of cArray.DOA_BF: s = mean_t |a^H y_t / L|^2 / mean ||a||^2."""
    L = x.shape[1]
    A_norm2 = np.mean(np.sum(np.abs(Af) ** 2, axis=0))
    return np.mean(np.abs(Af.conj().T @ (x / L)) ** 2 / A_norm2, axis=1)


class HofDOA:
    """Hof's ML (DOA_BF) and MFOCUSS (Calc_DOA_CS -> MFOCUSS -> MFOCUSS_Core) on one steering grid.

    Every keyword default is the HH_DOA production value. last_spectrum / last_grid keep the
    detection spectrum of the last call, in dB, for inspection.
    """

    def __init__(self, phasor, az_deg, cone_deg,
                 focus_az_bound=85.0,          # sAlg.focusAzBound: the dictionary spans +/- this
                 min_dist_doa_cluster_deg=3.0,  # sAlg.minDistDoaCluster_deg: findpeaks MinPeakDistance
                 power_ratio_min_max_th=0.3,   # sAlg.powerRatioMinMaxTh: ML weak-peak filter
                 mf_power_th_db=-120.0,        # sAlg.sMF.powerTh_dB: MFOCUSS weak-peak filter
                 lambda_init=0.99, lambda_growth_rate=0.0, lambda_max_th=0.99,
                 p_init=0.01, p_decay_rate=0.2, p_min_th=0.01,
                 epsilon=1e-2, max_iters=50,
                 nf_rms=15.0,                  # sNormFactor.nfRMS with nfMode "All"
                 prune_gamma_th_db=-150.0,     # sPruneGamma "Static": pgThMin_dB
                 dfro_buffer_length=3, dfro_buffer_th=1e-4,
                 svd_floor=1e-16,              # the guard in MFOCUSS_Core's U scaling
                 iaa_iters=10, iaa_tol=1e-6, iaa_lambda=0.0,   # sAlg.sIAA
                 iaa_hof_inverse=False,        # True: Hof's wrong Cholesky inverse (parity check only)
                 ml_filter_as_hof=True,        # False: ML's weak-peak threshold in linear power, like its peaks
                 lambda_stage=True,            # Calc_DOA_Core's Lambda stage; False: MFOCUSS at lambda_init
                 skip_if_edge_ml=True,         # sAlg.bSkipifEdgeML: Determine_skip_DOA returns no DOA when the
                                               # beamscan maximum is the dictionary's first or last atom
                 pair_lambda=None,             # lambda for M >= 2 sources instead of the Lambda stage's pick
                                               # (None: Hof production, the stage picks for every count)
                 lambda_model="rule",          # the Lambda stage's model: "rule" (Hof's lambda_rule, since
                                               # 2026-12-22) or "threshold" (the retired table, history scripts)
                 lambda_rule_file=LAMBDA_RULE_FILE,
                 lp_estimator=None,            # a per-scene (lambda, p) estimator (lp_estimator.py: .predict(feats, M)
                                               # -> (lambda, p)); set, it replaces pair_lambda and the stage on every
                                               # scene, and both stay constant over the iterations (Task 70)
                 lambda_buckets=LAMBDA_BUCKETS, lambda_bucket_medians=LAMBDA_BUCKET_MEDIANS):
        az_deg = np.asarray(az_deg, float)
        A = unit_norm_steering(np.asarray(phasor, complex))
        focus = (az_deg >= -focus_az_bound) & (az_deg <= focus_az_bound)
        self.Af, self.az = A[:, focus], az_deg[focus]
        self.az_matlab = matlab_azimuths()[np.round((self.az + FOV_DEG) / ANGLE_RES_DEG).astype(int)]
        self.cone_deg = float(cone_deg)
        self.min_dist = float(min_dist_doa_cluster_deg)
        self.power_ratio_min_max_th = float(power_ratio_min_max_th)
        self.mf_power_th_db = float(mf_power_th_db)
        self.lambda_init, self.lambda_growth_rate, self.lambda_max_th = lambda_init, lambda_growth_rate, lambda_max_th
        self.p_init, self.p_decay_rate, self.p_min_th = p_init, p_decay_rate, p_min_th
        self.epsilon, self.max_iters = epsilon, int(max_iters)
        self.nf_rms = float(nf_rms)
        self.prune_gamma_th = 10 ** (prune_gamma_th_db / 20)          # db2mag
        self.dfro_buffer_length, self.dfro_buffer_th = int(dfro_buffer_length), float(dfro_buffer_th)
        self.svd_floor = float(svd_floor)
        self.iaa_iters, self.iaa_tol, self.iaa_lambda = int(iaa_iters), float(iaa_tol), float(iaa_lambda)
        self.iaa_hof_inverse = bool(iaa_hof_inverse)
        self.ml_filter_as_hof = bool(ml_filter_as_hof)
        self.lambda_stage = bool(lambda_stage)
        self.skip_if_edge_ml = bool(skip_if_edge_ml)
        self.pair_lambda = None if pair_lambda is None else float(pair_lambda)
        if lambda_model not in LAMBDA_MODELS:
            raise ValueError(f"lambda_model {lambda_model!r} not in {LAMBDA_MODELS}")
        self.lambda_model = lambda_model
        self.lambda_rule = load_lambda_rule(lambda_rule_file) if lambda_model == "rule" else None
        self.lp_estimator = lp_estimator
        self.lambda_buckets = np.asarray(lambda_buckets, float)
        self.lambda_bucket_medians = np.asarray(lambda_bucket_medians, float)
        self.last_spectrum = self.last_grid = None
        self.last_count = self.last_lambda = self.last_p = None
        self.last_skipped = False

    def _peaks(self, y, valid, n, min_dist):
        """matlab_findpeaks over the cone, spaced on the azimuths as MATLAB stores them (az_matlab: a nominal 3.0
        gap can be 2.99999...) and reported on the rounded grid. Spacing on rounded values flipped the test at
        nominal 3.0 gaps: 2 of 6,000 bench scenes read other peaks than cArray (MATLAB agent, 2026-11-21)."""
        az_m = self.az_matlab[valid]
        pk, loc = matlab_findpeaks(y, az_m, n, min_dist)
        return pk, self.az[valid][np.searchsorted(az_m, loc)]

    # ---- ML: cArray.Calc_DOA_ML -> DOA_BF ----
    def _skip_edge_ml(self, x):
        """Calc_DOA_Core's Determine_skip_DOA (bSkipifEdgeML): True when the beamscan maximum is the
        dictionary's first or last atom, in which case Hof runs no DF and returns no DOA. last_skipped says
        which happened, so a viewer can tell this beamscan from the method's own spectrum."""
        self.last_skipped = False
        if not self.skip_if_edge_ml:
            return False
        s = bf_spectrum(x, self.Af)
        if np.argmax(s) not in (0, len(s) - 1):
            return False
        self.last_spectrum, self.last_grid = 10 * np.log10(s), self.az
        self.last_skipped = True
        return True

    def ml(self, x, M):
        """Hof ML estimate: the M largest beamscan peaks, at least min_dist apart, in the cone."""
        if self._skip_edge_ml(x):
            return np.array([])
        s = bf_spectrum(x, self.Af)
        valid = np.abs(self.az) <= self.cone_deg
        pk, doa = self._peaks(s[valid], valid, M, self.min_dist)
        # Weak-peak filter as cArray.Calc_DOA_ML writes it: the threshold is in dB but the peaks are
        # linear power, so whether it fires depends on the input's absolute scale (kept: it is the code).
        th = np.min(s) + self.power_ratio_min_max_th * (np.max(s) - np.min(s))
        th = 10 * np.log10(th) if self.ml_filter_as_hof else th
        self.last_spectrum, self.last_grid = 10 * np.log10(s), self.az
        return np.sort(doa[~(pk < th)])

    # ---- MFOCUSS: cArray.Calc_DOA_CS -> SparseRecovery_Reg_CS -> MFOCUSS -> MFOCUSS_Core ----
    def schedules(self, lambda_init=None):
        """Hof's per-iteration (lambda, p): iteration 1 uses the initial values, iteration c + 1 the
        values MFOCUSS_Core computes after c iterations. lambda_init overrides sMF.lambdaInit, as the
        Lambda stage does."""
        lam0 = self.lambda_init if lambda_init is None else lambda_init
        c = np.arange(self.max_iters)
        lam = self.lambda_max_th + (lam0 - self.lambda_max_th) * np.exp(-self.lambda_growth_rate * c)
        p = self.p_min_th + (self.p_init - self.p_min_th) * np.exp(-self.p_decay_rate * c)
        lam[0], p[0] = lam0, self.p_init
        return lam, p

    def scene_features(self, x):
        """The pre-DF features of one scene that change with the data: Calc_MDL_AIC's eigen features and the
        beamformer peak ratio (Hof's other Lambda features are fixed for one array at one frequency, or are the
        simulation's genie SNR)."""
        f = eig_features(x)
        f["peakBeamRatio"] = peak_beam_ratio(x, self.Af)
        return f

    def lambda_opt(self, x):
        """cArray.Classify_Lambda. lambda_model "rule": Hof's deployed lambda_rule
        (cLambdaRegressor.Evaluate_lambda_rule), a tree on noiseFloorCV and topEigDominance. "threshold": the
        retired 'lambda_threshold' table (Predict_lambda_threshold_rule), the bucket whose median eigEntropy is
        nearest the scene's. Neither reads the SNR or the source count."""
        if self.lambda_model == "rule":
            return float(predict_lambda_rule(self.lambda_rule, eig_features(x)))
        return float(self.lambda_buckets[np.argmin(np.abs(eig_entropy(x) - self.lambda_bucket_medians))])

    def mfocuss_core(self, Y_in, Phi, gamma_init, lam_sched=None, p_sched=None, trace=None):
        """cArray.MFOCUSS_Core in the HH_DOA configuration (muMode "Power", bNormMu, no optimize).

        lam_sched / p_sched give iteration k its own lambda and p (default: Hof's schedule). Returns
        X (G x L, the recovered rows at the input's scale, zeros where pruned) and the iteration count.
        trace: a list that receives, per iteration, the lambda and p it used, the atoms it kept, and its
        power spectrum (G, at the input's scale, 0 where pruned); None records nothing.
        """
        if lam_sched is None or p_sched is None:
            lam_h, p_h = self.schedules()
            lam_sched = lam_h if lam_sched is None else lam_sched
            p_sched = p_h if p_sched is None else p_sched
        normFactor = self.nf_rms / np.sqrt(np.mean(np.abs(Y_in) ** 2))   # Normalize_CS_Input "All"
        Y = Y_in * normFactor
        N, G = Phi.shape
        L = Y.shape[1]
        gamma = np.array(gamma_init, float)
        mu = np.zeros((G, L), complex)
        count, p, lam = 0, p_sched[0], lam_sched[0]
        normY = np.linalg.norm(Y, "fro")
        dfro_prev = np.inf
        buf = np.full(self.dfro_buffer_length, np.inf)
        while True:
            # Prune_gamma_and_update_phi
            index = gamma > self.prune_gamma_th
            m = int(index.sum())
            g = np.sqrt(gamma[index])
            PhiG = Phi[:, index] * g[None, :]
            if m == 0 or not np.all(np.isfinite(PhiG)):
                break
            U, S, Vh = np.linalg.svd(PhiG, full_matrices=False)
            dS = np.sqrt(S) if len(S) > 1 else S[:1]        # MATLAB: sqrt(diag(S)) unless S is 1x1
            U_scaled = U[:, :min(N, m)] * (dS / (dS ** 2 + np.sqrt(lam) + self.svd_floor))[None, :]
            Xi = g[:, None] * (Vh.conj().T @ U_scaled.conj().T)
            muGal = Xi @ Y
            muGal = muGal / np.linalg.norm(Phi[:, index] @ muGal, "fro") * normY      # bNormMu
            mu_old = mu
            mu = np.zeros_like(mu_old)
            mu[index] = muGal
            gamma[index] = (np.sum(np.abs(muGal) ** 2, axis=1) / L) ** (1 - p / 2)  # muMode "Power"
            if trace is not None:
                trace.append({"lam": float(lam), "p": float(p), "atoms": m,
                              "power": np.sum(np.abs(mu) ** 2, axis=1) / L / normFactor ** 2})
            count += 1
            if count >= self.max_iters:
                break
            # Stop_condition_mu_convergance
            with np.errstate(divide="ignore", invalid="ignore"):   # the first pass divides by 0, as in MATLAB
                dfro = np.linalg.norm(mu_old - mu, "fro") / np.linalg.norm(mu_old, "fro")
                buf = np.concatenate([buf[1:], [abs(dfro - dfro_prev)]])
            if dfro < self.epsilon and np.all(buf < self.dfro_buffer_th):
                break
            dfro_prev = dfro
            p, lam = p_sched[count], lam_sched[count]
        X = np.zeros((G, L), complex)
        if index.any():
            X[index] = mu[index] / normFactor
        else:
            X[:] = np.nan
        return X, count

    # ---- MUSIC: cArray.Calc_DOA_MUSIC -> Compute_MUSIC_spectrum ----
    def music(self, x, M):
        """Hof MUSIC with the source count given: 1/||E_n^H a||^2 from R = x x^H / L (no smoothing,
        as Hof runs MUSIC), its M largest peaks at least min_dist apart, then the weak-peak filter."""
        if self._skip_edge_ml(x):
            return np.array([])
        R = (x @ x.conj().T) / x.shape[1]
        d, E = np.linalg.eigh(R)
        En = E[:, np.argsort(d, kind="stable")[::-1]][:, M:]           # Calc_noise_subspace_En
        X = 10 * np.log10(1.0 / np.sum(np.abs(self.Af.conj().T @ En) ** 2, axis=1))
        X = X - np.max(X) + np.max(10 * np.log10(bf_spectrum(x, self.Af)))   # brought to the ML level
        return self._read_db(X, M, self.min_dist)

    # ---- IAA: cArray.Calc_DOA_IAA ----
    def iaa(self, x, M, chol_iters=()):
        """Hof IAA: uniform start (initByML false), iaa_iters weighted-LS passes with R = A P A^H +
        lambda I, stopping when mean |dP|^2 < iaa_tol; peaks with no minimum distance.

        R^-1 is cMath.Inv_chol's: pinv(R) whenever chol rejects R. MATLAB's chol rejects a matrix
        whose diagonal is not exactly real, which A*diag(P)*A' never is after round-off, so Hof's
        IAA effectively always inverts with pinv. Inv_chol's own chol branch returns Linv*Linv' (the
        inverse of L^H L, not of R = L L^H): iaa_hof_inverse=True takes that branch whenever numpy's
        R has a real diagonal, as MATLAB would; False always inverts correctly. MATLAB's round-off can
        leave a diagonal exactly real where numpy's is not: chol_iters forces the chol branch on those
        (0-based) iterations, to replay such a scene (hof_parity)."""
        if self._skip_edge_ml(x):
            return np.array([])
        Af = self.Af
        G, L = Af.shape[1], x.shape[1]
        P = np.ones(G) / G
        I = np.eye(Af.shape[0])
        for it in range(self.iaa_iters):
            R = Af @ np.diag(P) @ Af.conj().T + self.iaa_lambda * I
            Rinv = None
            if (self.iaa_hof_inverse and not np.any(np.imag(np.diag(R)))) or it in chol_iters:
                try:
                    Li = np.linalg.inv(np.linalg.cholesky(R))
                    Rinv = Li @ Li.conj().T
                except np.linalg.LinAlgError:
                    pass
            if Rinv is None:
                Rinv = np.linalg.pinv(R)
            W = np.diag(Af.conj().T @ Rinv @ Af) + self.iaa_lambda
            s = (Af.conj().T @ Rinv @ x) / W[:, None]
            P_new = np.real(np.sum(s * s.conj(), axis=1))                 # Energy_diag: diag(s*s')
            dist = np.mean(np.abs(P - P_new) ** 2)
            P = P_new
            if dist < self.iaa_tol:
                break
        self.last_iaa_iters = it + 1      # passes run: iaa_tol is absolute, so tiny input levels stop it early
        X = 10 * np.log10(np.abs(P))
        X = X - np.max(X) + np.max(10 * np.log10(bf_spectrum(x, self.Af)))
        return self._read_db(X, M, 0.0)

    def _read_db(self, X, M, min_dist):
        """findpeaks in the cone, then cArray's weak-peak filter on a dB spectrum: drop a peak below
        min + powerRatioMinMaxTh * (max - min) in linear power."""
        self.last_spectrum, self.last_grid = X, self.az
        valid = np.abs(self.az) <= self.cone_deg
        pk, doa = self._peaks(X[valid], valid, M, min_dist)
        Xp = 10 ** (X / 10)
        th_db = 10 * np.log10(np.min(Xp) + self.power_ratio_min_max_th * (np.max(Xp) - np.min(Xp)))
        return np.sort(self._one_per_cluster(doa[~(pk < th_db)]))

    def _one_per_cluster(self, doa):
        """cArray.Take_only_strongest_peak_of_doa_cluster (Filter_non_valid_DFs, sMF.bForceOneInCluster):
        walking the peaks strongest first, drop every other peak closer than minDistDoaCluster_deg.
        Only IAA's peak search allows such pairs; the others search with that MinPeakDistance."""
        m = self.az_matlab[np.searchsorted(self.az, doa)]
        keep = np.ones(len(doa), bool)
        for i in range(len(doa)):
            if keep[i]:
                d = np.abs(m - m[i])
                keep[(d < self.min_dist) & (d > 0)] = False
        return doa[keep]

    def mfocuss_schedules(self, x, M):
        """The per-iteration (lambda, p) mfocuss() runs on this scene when given none: the lp_estimator's
        (lambda, p) (if set; both constant over the iterations), else pair_lambda (if set) for a pair, else the
        Lambda stage's pick (if on), else sMF.lambdaInit. Sets last_lambda and last_p.
        DU-MFOCUSS scales exactly these, so its untrained forward is this MFOCUSS."""
        self.last_lambda = self.last_p = None
        if self.lp_estimator is not None:
            lam, p = self.lp_estimator.predict(self.scene_features(x), M)
            self.last_lambda, self.last_p = float(lam), float(p)
            return np.full(self.max_iters, self.last_lambda), np.full(self.max_iters, self.last_p)
        if M >= 2 and self.pair_lambda is not None:
            self.last_lambda = self.pair_lambda
        elif self.lambda_stage:
            self.last_lambda = self.lambda_opt(x)
            if self.lambda_model == "rule":
                # Classify_Lambda sets lambdaInit AND lambdaMaxTh (cArray.m, since 2026-11-23), so with lambdaGrowthRate
                # 0 the schedule stays exactly the rule's lambda
                lam, p = self.schedules(self.last_lambda)
                self.last_p = float(p[0])
                return np.full(self.max_iters, self.last_lambda), p
        lam, p = self.schedules(self.last_lambda)
        self.last_p = float(p[0])
        return lam, p

    def mfocuss(self, x, M, lam_sched=None, p_sched=None, trace=None):
        """Hof MFOCUSS estimate: gamma starts from the normalized ML spectrum, the recovered rows
        give the power spectrum, and its M largest peaks in the cone are the DOAs. With no schedules
        given, mfocuss_schedules picks them for this scene. trace: see mfocuss_core."""
        self.last_lambda = None
        if self._skip_edge_ml(x):
            return np.array([])
        if lam_sched is None and p_sched is None:
            lam_sched, p_sched = self.mfocuss_schedules(x, M)
        s = bf_spectrum(x, self.Af)
        gamma_init = s / np.sqrt(np.sum(np.abs(s) ** 2))               # Determine_gamma_init(initByML)
        X, self.last_count = self.mfocuss_core(x, self.Af, gamma_init, lam_sched, p_sched, trace)
        pw = np.abs(np.sum(np.abs(X) ** 2, axis=1) / X.shape[1])         # Calc_power_spectrum
        pw[pw == 0] = EPS
        spec = 10 * np.log10(pw)
        self.last_spectrum, self.last_grid = spec, self.az
        valid = np.abs(self.az) <= self.cone_deg
        pk, doa = self._peaks(spec[valid], valid, M, self.min_dist)
        # Post_process_DFs ("Peaks" edge rule: a DOA on the dictionary's end atom voids the call)
        if np.any(np.isin(doa, self.az[[0, -1]])):
            return np.array([])
        return np.sort(doa[~(pk < self.mf_power_th_db)])                # weak-peak filter
