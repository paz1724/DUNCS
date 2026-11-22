"""Final corrected evaluation at the TRUE 150 MHz carrier.

Closes the Aug-30 audit findings:
  * 150 MHz carrier (was silently 343 MHz = 2.3x the electrical aperture).
  * The classical methods are Hof's own (cArray.m): ML, MUSIC, MFOCUSS and IAA run as exact ports
    (src/methods_pack/hof_doa.py), checked against MATLAB on the bench scenes by deck/hof_parity.py.
    Only the bench's protocol is imposed on them: the true source count and the +/-70 search cone.
    The earlier Python "MFOCUSS" was not Hof's (RMS-1 input with Hof's lambda: ~225x the
    regularization, a beamformer), and "SPICE (IAA)" was a modified IAA with a local-ML polish.
  * Every row is the method's OWN output: no local-ML polish (it made DoAFormer equal ML). The polish
    is shown BESIDE the two methods that once ended in it, as the "+ ML refine" rows (REFINE_DEG).
    `python deck/eval_150.py 400 --add-refine` scores just those rows from a finished run's own
    stored estimates and merges them into its json and traces.
    `python deck/eval_150.py 400 --add-count` rescores the rows that end in the count-aware ML refinement
    (MUSIC, MFOCUSS, IAA, DU-MFOCUSS) and the guard the same way, from the run's own raw rows.
  * DoAFormer-Lite (src/models_pack/doa_former_lite.py): a ~40k-parameter DoAFormer that also reports
    its uncertainty, read out by a MAP search against the deterministic-ML likelihood (no learned
    weights; four settings tuned on validation). Its readout's form was shaped on bench scenes, so
    deck/lite_holdout.py re-checks it on fresh held-out seeds.
    `python deck/eval_150.py 400 --add DoAFormer-Lite` scores just that row into a finished run.
  * "Real" columns REMOVED. Their GT was drawn on the recorded manifold's own 3-deg interpolation
    nodes - the grid estimators' snapping lattice - which alone took MFOCUSS from 0.86 to 0.14 deg.
    With no accessible raw recordings there is no honest "Real" experiment; columns are now
    train-domain -> test-domain over synth / DataSim only.
  * Partial coherence rho=0.9 (rho=1 was a rank-1 degeneracy), detection threshold <= half the
    source separation, reproducible seeding, and RMS reported over ALL sources as well as detected.
"""
import sys, os, json, inspect, warnings
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np, torch
from src.config.simulation_config import load_simulation_config
from src.system_model import SystemModel
from src.models import ModelGenerator
from src.utils import device
from deck.doa_scenes import (make_scene, draw_angles, score_scene, RHO_PARTIAL, POWER_IMBALANCE,
                             mean_angle_precision, MAP_BUDGET_DEG, gospa_sets, GOSPA_C_DEG,
                             hof_score_scene)
from src.methods_pack.hof_doa import HofDOA, hof_azimuths
from src.models_pack.du_hof_mfocuss import DUHofMFOCUSS
from src.models_pack.doa_former import DoAFormer
from src.models_pack.parent_model import local_ml_refine

torch.set_grad_enabled(False)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
cfg = load_simulation_config("src/config/subspaceNet.yaml"); cfg.system_model.M = 2
SM = SystemModel(cfg.system_model); T = int(SM.params.T)
CARRIER = getattr(cfg.system_model, "carrier_freq_mhz", None)
steer = lambda a: np.asarray(SM.steering_vec(float(np.deg2rad(a))))
FRONT = [-70, 70]
# Hof's steering grid, on the same recorded manifold. One instance per method, so each keeps the
# spectrum it last read its estimate from (the GUI's seed runner plots them).
HOF_AZ = hof_azimuths()
HOF_PHASOR = np.asarray(SM.steering_vec(np.deg2rad(HOF_AZ)))
# Every ML search (ML-2D, ML-AP and the count-aware ML refinement) runs on Hof's own ML grid: its azimuths
# (sAlg.angleRes_deg) inside the source cone, the very values HofDOA.ml reads its peaks on. Until 2026-11-20
# it was a 0.2-deg grid (1 deg for ML-2D).
MG = HOF_AZ[np.abs(HOF_AZ) <= FRONT[1]]
A = np.stack([steer(t) for t in MG], axis=1); An2 = np.sum(np.abs(A) ** 2, axis=0)
CG = np.arange(FRONT[0], FRONT[1] + 1e-6, 1.0); BC = np.stack([steer(t) for t in CG], axis=1)
# MFOCUSS on a PAIR takes a fixed lambda, not the Lambda stage's pick: that stage reads only eigEntropy and
# puts most two-source scenes in the 0.2-0.99 buckets, where MFOCUSS prunes to one atom (2026-10-29). The
# stage's smallest bucket, 0.01, still fused most coherent pairs (multipath15: 44 % missed vs MUSIC's 29 %):
# their weaker eigen-direction is regularized away. Scanned on dev scenes down to 1e-4 (deck/mf_lambda_check.py),
# MFOCUSS's own pair error is lowest at 3e-4 (2026-11-19). The bench gives every method the count (numPeaks = M).
PAIR_LAMBDA = 3e-4


def mfocuss_hof():
    """A HofDOA that runs MFOCUSS as the bench does (pair_lambda on pairs, the Lambda stage on one source).
    The MFOCUSS row and DU-MFOCUSS are both built here, so DU's untrained forward IS the MFOCUSS row."""
    return HofDOA(HOF_PHASOR, HOF_AZ, FRONT[1], pair_lambda=PAIR_LAMBDA)


HOF = {k: mfocuss_hof() if k == "mfocuss" else HofDOA(HOF_PHASOR, HOF_AZ, FRONT[1])
       for k in ("ml", "music", "mfocuss", "iaa")}
# The ML searches report no two angles closer than Hof's ML does: sAlg.minDistDoaCluster_deg, as HofDOA reads
# it. Until 2026-11-20 ML-AP and the refinement had no such rule and ML-2D used 2 deg: their stored pair
# estimates held 525 with both angles within 3 deg (one source reported twice; deck/ml_hof_grid_check.py). Hof's
# rows held 6, all IAA's at exactly 3.0 deg: its one-peak-per-cluster rule drops only gaps below minDistDoaCluster_deg.
ML_MIN_PEAK_SEP_DEG = HOF["ml"].min_dist
SEP_TOL_DEG = 1e-6                   # grid values are rounded to 0.1 deg: a nominal 3.0-deg gap counts as 3.0

def beamscan(x):
    """Normalized beamscan power mean_t |a^H y_t|^2 / ||a||^2 over MG: ML's spectrum."""
    R = (x @ x.conj().T) / x.shape[1]
    return np.real(np.sum(A.conj() * (R @ A), axis=0)) / An2


def ml_doa(x, M):
    """ML as cArray runs it (Calc_DOA_ML -> DOA_BF): the M largest beamscan peaks, at least
    minDistDoaCluster_deg apart, on Hof's 0.1-deg grid -- see HofDOA.ml.

    This is a ONE-DIMENSIONAL spectral estimator, so it is bounded by the Rayleigh limit and
    cannot resolve close pairs -- unlike a multi-dimensional joint ML search over both angles,
    which is a different (and far stronger) estimator and is NOT what this project calls ML.
    """
    return HOF["ml"].ml(x, M)


def ml2d_doa(x, M):
    """DETERMINISTIC (conditional) ML -- a JOINT M-dimensional search, not M separate 1-D peaks.

        theta_hat = argmax_theta  tr[ (A^H A)^-1 A^H R_hat A ],   A = [a(theta_1) ... a(theta_M)]

    Concentrating the unknown waveforms out of the Gaussian likelihood leaves the projection of the
    sample covariance onto the M-source subspace; maximizing it is equivalent to minimizing the
    residual ||P_perp y||^2. For M = 1 this REDUCES to the normalized beamscan, so it differs from
    the classical matched filter only for M >= 2 -- where it fits BOTH sources at once instead of
    picking two peaks of a one-dimensional spectrum. That is why it is not bounded by the Rayleigh
    limit: it never asks whether the spectrum has two lobes, only which PAIR best explains R_hat.
    Cost is O(G^M) (exhaustive), so it is a benchmark rather than a real-time method. It searches Hof's ML
    grid MG for the best pair that is a PEAK of the criterion (no grid neighbour higher) and apart(), as Hof's
    peak search spaces peaks. Without the peak condition the best apart() pair often sat on the edge of the
    excluded band, 3.1 deg apart: one source reported twice (2026-11-20).
    """
    if M == 1:
        return ml_doa(x, 1)
    F = ml2d_criterion(x)
    Fp = np.pad(F, 1, constant_values=-np.inf)        # a grid end is no obstacle: the cone edge stays reportable
    peak = (F >= Fp[:-2, 1:-1]) & (F >= Fp[2:, 1:-1]) & (F >= Fp[1:-1, :-2]) & (F >= Fp[1:-1, 2:])
    cand = _ML2D_PAIRS & peak
    b = np.unravel_index(np.argmax(np.where(cand if cand.any() else _ML2D_PAIRS, F, -np.inf)), F.shape)
    return np.sort(MG[list(b)])


def apart(a, b):
    """True where angles a and b [deg] may both be reported: Hof's ML peak search (findpeaks MinPeakDistance)
    drops a peak within +/-ML_MIN_PEAK_SEP_DEG of a larger one, a nominal 3.0-deg gap included (deck/eval_150.py
    applies only this spacing to the ML searches, not findpeaks' other rules; see ml_ap_doa)."""
    return np.abs(np.asarray(a, float) - np.asarray(b, float)) > ML_MIN_PEAK_SEP_DEG + SEP_TOL_DEG


def peaks(p):
    """Indices of the local maxima of a 1-D objective p over MG: above the left neighbour and not below the right
    (a plateau counts at its first sample, as in findpeaks). Unlike findpeaks an end sample can be one: a
    source near the cone edge whose lobe top lies outside it keeps an estimate on the edge (no bench source is
    beyond +/-65 deg, so such an estimate is >= 5 deg off, but often within the detection threshold)."""
    q = np.concatenate([[-np.inf], p, [-np.inf]])
    return np.flatnonzero((q[1:-1] > q[:-2]) & (q[1:-1] >= q[2:]))


def ml2d_criterion(x, B=None):
    """tr[(A^H A)^-1 A^H R_hat A] for EVERY pair of dictionary angles (default: Hof's ML grid MG)."""
    B = A if B is None else B
    R = (x @ x.conj().T) / x.shape[1]
    BhRB = (B.conj().T @ R) @ B                        # a_i^H R a_j on the search grid
    BhB = B.conj().T @ B                               # a_i^H a_j  (Gram)
    gd = np.real(np.diag(BhB)); md = np.real(np.diag(BhRB))
    # tr(G^-1 M) for every 2x2 sub-problem, in closed form:
    #   = [ g_jj m_ii + g_ii m_jj - g_ij m_ji - g_ji m_ij ] / (g_ii g_jj - |g_ij|^2)
    num = md[:, None] * gd[None, :] + gd[:, None] * md[None, :] - BhB * BhRB.T - BhB.T * BhRB
    den = gd[:, None] * gd[None, :] - np.abs(BhB) ** 2
    return np.real(num) / (den + 1e-12)


# ML-2D's admissible pairs on MG (upper triangle, apart()): fixed by the grid, so built once.
_ML2D_PAIRS = np.triu(apart(MG[:, None], MG[None, :]), 1)
AP_MAX_ITER = 12                     # alternating-projection sweeps
AP_TOL_DEG = 0.01                    # stop when no angle moves more than this


def beam_half_width_deg():
    """Half-power half-width of the beamscan main lobe at broadside [deg], read off the recorded manifold."""
    a0 = steer(0.0)
    c = np.abs(A.conj().T @ a0) ** 2 / (An2 * np.real(a0.conj() @ a0))
    return float(np.min(MG[(MG > 0) & (c < 0.5)]))


BEAM_HALF_WIDTH_DEG = beam_half_width_deg()  # a pair closer than about this is one beamscan lobe


def climb(p, j):
    """Index of the local maximum of p reached by walking uphill from index j: the top of j's own lobe."""
    while True:
        k = max((i for i in (j - 1, j + 1) if 0 <= i < len(p)), key=lambda i: p[i])
        if p[k] <= p[j]:
            return j
        j = k


def ml_ap_doa(x, M, seeds=None, local=False):
    """ALTERNATING-PROJECTION ML (Ziskind & Wax, IEEE T-ASSP 36(10):1553-1560, 1988).

    Same criterion as the exhaustive joint ML, but maximized ONE angle at a time with the others
    projected out, which turns an O(G^M) search into O(n_iter * M * G) -- linear in the grid:

        theta_k <- argmax_theta [ a^H Pp R_hat Pp a ] / [ a^H Pp a ],
        Pp = I - A_bar (A_bar^H A_bar)^-1 A_bar^H      (A_bar = the OTHER M-1 steering vectors)

    Initialization is Ziskind-Wax's: add sources one at a time, each by a 1-D search with those
    already found projected out. AP is a coordinate ascent, so it stops where no SINGLE angle can
    improve: measured on 240 bench pair scenes against the exhaustive search on the same grid (Hof's 0.1 deg,
    same spacing rule; deck/ml_ap_check.py, 2026-11-20), it lands on the joint optimum on 59 % of them,
    within 0.6 deg on 90 %, and on a distant local maximum on the rest (up to 80 deg away). For M = 1 it is
    the ML beamscan.

    seeds: start from these angles (another method's estimates) instead of the sequential search; a
    source they lack is added by that same search, with the seeds projected out. local: each update
    climbs from the angle's current value to the top of its own lobe of the 1-D objective, instead of
    jumping to that objective's global maximum. A seed thus keeps the lobe it sits in, and no window
    is needed. This is the count-aware ML refinement (ml_refine_count) that ends the spectral methods.

    No two angles it reports are closer than Hof's ML reports peaks (apart()), and each is a peak of its own
    1-D objective (peaks()), as Hof's findpeaks spaces peaks. An angle whose lobe top lies within that distance
    of another angle is the same source, so it moves to the largest peak apart from the others. Where no peak
    is apart from them (rare: 14 of the bench's 33,600 refined/ML-AP/ML-2D pair estimates, 2026-11-20), Hof's
    findpeaks would report fewer than M; this count-aware search keeps the best apart angle. Taking the best
    apart() angle instead (2026-11-20, a few hours) put 270 pair estimates on the edge of the excluded band,
    3.1 deg from the other: one source reported twice. Hof's findpeaks also never reports a cone-edge sample;
    that rule is NOT copied: on the bench pair scenes it moved estimates sitting on the cone edge to other
    lobes and raised the refined rows' mean pair GOSPA, while ML-AP's fell (deck/ml_hof_grid_check.py ->
    ml_hof_grid.json). AP_MAX_ITER caps the sweeps: on coherent pairs many runs stop there before converging.
    """
    if M == 1 and seeds is None:
        return ml_doa(x, 1)
    N = x.shape[0]
    R = (x @ x.conj().T) / x.shape[1]
    I = np.eye(N)

    def profile(Pp):                                   # 1-D objective over the whole fine grid
        PA = Pp @ A
        num = np.real(np.sum(PA.conj() * (R @ PA), axis=0))
        den = np.maximum(np.real(np.sum(A.conj() * PA, axis=0)), 1e-12)
        return num / den

    def perp(angles):
        if not angles:
            return I
        Ab = np.stack([steer(t) for t in angles], axis=1)
        return I - Ab @ np.linalg.pinv(Ab)

    def pick(p, others, start=None):
        """Where one update moves an angle: the top of start's own lobe (local), or the objective's maximum.
        If that lies within Hof's spacing of another angle it is the same source, so the angle moves to the
        largest PEAK apart from the others, never to the edge of the excluded band. Only if no peak is apart
        from them: the best angle that is."""
        ok = np.ones(len(MG), bool)
        for t in others:
            ok &= apart(MG, t)
        j = climb(p, start) if start is not None else int(np.argmax(p))
        if ok[j]:
            return float(MG[j])
        pk = [i for i in peaks(p) if ok[i]]
        return float(MG[max(pk, key=lambda i: p[i])] if pk else MG[np.flatnonzero(ok)[np.argmax(p[ok])]])

    th = [] if seeds is None else [float(t) for t in np.sort(np.atleast_1d(seeds))[:M]]
    while len(th) < M:                                 # sequential initialization
        th.append(pick(profile(perp(th)), th))
    for _ in range(AP_MAX_ITER):                       # alternating refinement
        moved = 0.0
        for k in range(M):
            others = [th[j] for j in range(M) if j != k]
            new = pick(profile(perp(others)), others, int(np.argmin(np.abs(MG - th[k]))) if local else None)
            moved = max(moved, abs(new - th[k]))
            th[k] = new
        if moved < AP_TOL_DEG:
            break
    return np.sort(th)


def ml_refine_count(x, doa_deg, M):
    """A spectral method's estimates, ML-refined to exactly M angles (ml_ap_doa seeded by them).

    MUSIC, MFOCUSS and IAA read peaks off a 1-D spectrum. On this 0.92-wavelength aperture a pair
    15-25 deg apart is one lobe, so told M = 2 they often return ONE peak; and IAA's single peak sits
    off the beamscan's. The joint ML refinement fits the count it is told: each found peak climbs to the
    top of its own lobe of the ML criterion, and a missing source is added by projection, as
    sparse-then-parametric pipelines (RELAX) do. Climbing replaced a +/-half-beamwidth window
    (2026-11-01): from a false lobe the window stopped at its edge, where the climb reaches the source.
    """
    return ml_ap_doa(x, M, seeds=np.atleast_1d(np.asarray(doa_deg, float)), local=True)


# DU-MFOCUSS's deployed row refines only where its sources do not look coherent (2026-11-22). The refinement climbs
# the joint deterministic-ML criterion, whose optimum coherence biases: on the bench's multipath pairs it moved DU's
# own estimates away from the truth in every cell (Sim->Sim multipath >= 25: 3.92 -> 6.54 deg GOSPA), while on
# independent pairs and one source it helps. Signal and threshold from deck/du_refine_gate.py on four DEV scene sets
# (seeds 202, 303, 404, 505; never the bench): the lowest mean GOSPA ratio to MFOCUSS + ML refine with no scene type
# above it pooled, and none trailing it on any set alone. Until the evening of 2026-11-22: both coherences > 0.56,
# picked on one set by the bootstrap rule; on more scenes it cost independent pairs (reuse >= 25 trailed on 4 set
# types: |rho| > 0.56 by chance on ~7 % of independent pairs at T = 8).
DU_GATE_COHERENCE = 0.74
DU_REFINED_KEY = "_DU-MFOCUSS always refined"    # estimate()'s private keys: not rows (METHODS), but the guard
DU_GATE_KEY = "_DU-MFOCUSS gate"                 # and the seed runner read them


def coherence(x, ang):
    """|rho| of the least-squares source waveforms at these angles (largest pair); 0 for fewer than 2 angles."""
    ang = np.atleast_1d(np.asarray(ang, float))
    if len(ang) < 2:
        return 0.0
    At = np.stack([steer(a) for a in ang], axis=1)
    S = np.linalg.lstsq(At, x, rcond=None)[0]
    S = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-30)
    C = np.abs(S @ S.conj().T)
    return float(np.max(C[np.triu_indices(len(ang), 1)]))


def du_gate(x, raw, refined, M):
    """(DU-MFOCUSS's deployed estimate, the gate's evidence). DU's own output is kept when the source count is at
    least 2, DU returned that many angles, and the sources look coherent at the refined angles (|rho| >
    DU_GATE_COHERENCE); the refined estimate otherwise. One source always refines. coh_raw (at DU's own angles) is
    reported, not used."""
    raw = np.sort(np.atleast_1d(np.asarray(raw, float)))
    c_raw, c_ref = coherence(x, raw), coherence(x, refined)
    keep = bool(M >= 2 and len(raw) == M and c_ref > DU_GATE_COHERENCE)
    return (raw if keep else refined), dict(kept_raw=keep, coh_raw=c_raw, coh_refined=c_ref, threshold=DU_GATE_COHERENCE)


EIG_EPS = 1e-12                      # diagonal loading for the sample-covariance eigendecomposition

def music_spectrum(x, M):
    """Classical MUSIC pseudo-spectrum 1 / ||E_n^H a||^2 over MG, from the RAW sample covariance."""
    R = (x @ x.conj().T) / x.shape[1]
    R = R + EIG_EPS * np.trace(R).real / R.shape[0] * np.eye(R.shape[0])
    w, V = np.linalg.eigh(R)                       # ascending
    En = V[:, : R.shape[0] - M]                    # noise subspace
    proj = En.conj().T @ A                         # [N-M, G]
    return 1.0 / (np.sum(np.abs(proj) ** 2, axis=0) + 1e-30)


def classic_music(x, M):
    """CLASSICAL MUSIC as cArray runs it (Calc_DOA_MUSIC), given the source count: noise subspace of
    the RAW sample covariance, 1 / ||E_n^H a||^2 on Hof's grid, the M largest peaks at least
    minDistDoaCluster_deg apart, then Hof's weak-peak filter -- see HofDOA.music.
    """
    return HOF["music"].music(x, M)


def crb_scene(x, angles_deg, M):
    """Deterministic (conditional Stoica-Nehorai) CRB for THIS scene, in degrees per source.

    F = (2T/sigma^2) Re[(D^H P_perp_A D) (*) Ps^T],  CRB = diag(F^-1).
    sigma^2 and Ps are PLUG-IN estimates from the realized snapshots, so unmodeled multipath is
    charged to the noise term (a deliberately conservative bound on the DataSim columns) and the
    true partial coherence rho enters through Ps (rho->1 makes Ps singular and inflates the bound).
    """
    # ---- 1. Steering matrix and its ANGLE DERIVATIVE ----
    # D = da/dtheta is what the bound is really made of: it measures how fast the array response
    # moves as a source moves. Computed by central difference on the RECORDED manifold, because no
    # analytic derivative exists for a measured pattern.
    ang = np.atleast_1d(angles_deg).astype(float)
    Am = np.stack([steer(a) for a in ang], axis=1)                      # [N, M]
    d = 0.05
    D = np.stack([(steer(a + d) - steer(a - d)) / (2 * np.deg2rad(d)) for a in ang], axis=1)

    # ---- 2. Plug-in estimates from THIS realization ----
    # sigma^2 and Ps are estimated from the actual snapshots rather than assumed. Two consequences
    # that matter for reading the tables: unmodeled multipath lands in the residual and is charged
    # to sigma^2 (so the DataSim bound is deliberately conservative), and the TRUE coherence enters
    # through Ps -- as rho -> 1, Ps becomes singular and the bound correctly blows up.
    N_, Tn = x.shape
    Pinv = np.linalg.pinv(Am)
    S = Pinv @ x                                                        # LS source waveforms
    Pperp = np.eye(N_) - Am @ Pinv
    resid = Pperp @ x
    denom = max(Tn * (N_ - M), 1)
    sigma2 = float(np.sum(np.abs(resid) ** 2) / denom)
    Ps = (S @ S.conj().T) / Tn                                          # includes the true coherence

    # ---- 3. Fisher information, then invert ----
    # P_perp projects OUT the signal subspace, so only the component of the derivative that cannot
    # be confused with another source contributes information -- which is exactly why two close
    # sources bound each other so much worse than one source alone.
    Fim = (2.0 * Tn / max(sigma2, 1e-12)) * np.real((D.conj().T @ Pperp @ D) * Ps.T)
    try:
        crb = np.diag(np.linalg.inv(Fim))
    except np.linalg.LinAlgError:
        return np.full(M, np.nan)
    return np.rad2deg(np.sqrt(np.abs(crb)))


def build(mt, pr, wf=None):
    # ---- Build a model and load weights STRICTLY ----
    # Both guards below exist because a silently-partially-initialized network still produces
    # plausible-looking numbers, which is far worse than a crash: it publishes a random model as a
    # measured result. Missing file and missing keys both abort.
    m = (ModelGenerator().set_model_type(mt).set_system_model(SM).set_model_params(pr).set_model()).model.to(device).eval()
    if wf:
        p = "data/weights/" + wf
        if not os.path.exists(p):
            raise FileNotFoundError(p)                      # never silently score a random network
        r = m.load_state_dict(torch.load(p, map_location=device), strict=False)
        if r.missing_keys:
            raise RuntimeError(f"{wf}: {len(r.missing_keys)} MISSING keys -> partially random model")
    return m

# DU-MFOCUSS is the MFOCUSS row unrolled, with learned per-layer factors on that row's own (lambda, p), trained
# by deck/train_du_hof.py; zero coefficients make it the MFOCUSS row exactly. SubspaceNet and
# DoAFormer are the networks deck/retrain_150.py trains. DoAFormer reports its OWN output
# (refine_deg=0): its local-ML polish made it equal the ML row on every single-source scene.
MUP = dict(tau=7, diff_method="music_1D")
DFP = dict(d_model=96, nhead=4, num_encoder_layers=3, num_decoder_layers=2, dim_feedforward=192, input_mode="both",
           refine_deg=0)
LEARNED = {}
for dom in ("synth", "datasim"):
    wf = f"data/weights/du_hof_150MHz_{dom}.json"
    if not os.path.exists(wf):
        raise FileNotFoundError(wf)                         # never silently score an untrained DU
    LEARNED[dom] = dict(du=DUHofMFOCUSS(mfocuss_hof()).load(wf),
                        mus=build("SubspaceNet", MUP, f"music_150MHz_{dom}.pt"),
                        dfm=build("DoAFormer", DFP, f"doaformer_150MHz_{dom}.pt"),
                        lite=build("DoAFormerLite", {}, f"doaformerlite_150MHz_{dom}.pt"))
print(f"carrier={CARRIER} MHz | all checkpoints loaded strictly | N={N}", flush=True)

# ---- The local-ML refinement, as a row BESIDE each method that once ended in it ----
# local_ml_refine replaces an estimate by the normalized-beamscan peak within +/-refine_deg of it,
# only where no other estimate lies within refine_min_sep_deg. It runs on DoAFormer's own refine grid
# with DoAFormer's own defaults, so "DoAFormer + ML refine" is DoAFormer(refine_deg=REFINE_DEG) exactly.
_DFA = {k: p.default for k, p in inspect.signature(DoAFormer.__init__).parameters.items()}
REFINE_DEG, REFINE_MIN_SEP_DEG = float(_DFA["refine_deg"]), float(_DFA["refine_min_sep_deg"])
REFINED = {"DoAFormer + ML refine": "DoAFormer"}     # row -> the method it refines
# The classical spectral rows END in the count-aware ML refinement (ml_refine_count, since 2026-11-01);
# Hof's own output is kept beside each as a "(Hof raw)" reference row. DU-MFOCUSS ends in the same stage,
# so it still holds the (refined) MFOCUSS as its special case; its own output is "DU-MFOCUSS (raw)".
# row -> the output it refines.
COUNT_REFINED = {"MUSIC (classical)": "MUSIC (Hof raw)", "MFOCUSS": "MFOCUSS (Hof raw)", "IAA": "IAA (Hof raw)",
                 "DU-MFOCUSS": "DU-MFOCUSS (raw)"}
# The NAME each refined row is shown under (GUI, tables, plots), so its last stage is in its name: on the
# bench's one-source scenes all four climb to the beamscan top, ML's estimate, on 1,199 of 1,200 (2026-11-20;
# a seed in a side lobe climbs that lobe instead: IAA on 2 of 400 recordings). The keys stay the rows' names
# in the results files, where older runs and before/after slides use them too.
ROW_LABEL = {"MUSIC (classical)": "MUSIC + ML refine", "MFOCUSS": "MFOCUSS + ML refine",
             "IAA": "IAA + ML refine", "DU-MFOCUSS": "DU-MFOCUSS + gated refine"}   # DU: du_gate, since 2026-11-22
_RG = np.deg2rad(np.linspace(*map(float, SM.params.doa_range), int(_DFA["refine_grid"])))
_RG_T = torch.as_tensor(_RG, dtype=torch.float64, device=device)
_RA = torch.as_tensor(np.asarray(SM.steering_vec(_RG)), dtype=torch.complex128, device=device)
_RN2 = (_RA.conj() * _RA).sum(dim=0).real


def ml_refine(x, doa_deg, deg=REFINE_DEG):
    """One scene's estimates [deg] after local_ml_refine; deg = 0, or no estimate, leaves them as they are."""
    d = np.atleast_1d(np.asarray(doa_deg, float))
    if not deg or not len(d):
        return d
    r = local_ml_refine(torch.tensor(x, dtype=torch.complex128, device=device)[None],
                        torch.tensor(np.deg2rad(d), dtype=torch.float64, device=device)[None],
                        _RA, _RG_T, _RN2, float(np.deg2rad(deg)), float(np.deg2rad(REFINE_MIN_SEP_DEG)))
    return np.rad2deg(r[0].cpu().numpy()).ravel()


def ml_refine_many(xs, doas, deg=REFINE_DEG):
    """ml_refine over many scenes: scenes with the same estimate count share ONE batched call (each call
    costs ~25 ms of GPU launches, so a 400-scene cell took ~20 s one scene at a time)."""
    out = [np.atleast_1d(np.asarray(d, float)) for d in doas]
    if not deg:
        return out
    for n in sorted({len(d) for d in out if len(d)}):
        idx = [i for i, d in enumerate(out) if len(d) == n]
        r = local_ml_refine(torch.tensor(np.stack([xs[i] for i in idx]), dtype=torch.complex128, device=device),
                            torch.tensor(np.deg2rad(np.stack([out[i] for i in idx])), dtype=torch.float64, device=device),
                            _RA, _RG_T, _RN2, float(np.deg2rad(deg)), float(np.deg2rad(REFINE_MIN_SEP_DEG)))
        for i, v in zip(idx, np.rad2deg(r.cpu().numpy())):
            out[i] = v
    return out


def md_(m, x, M):
    return np.rad2deg(m(torch.tensor(x, dtype=torch.complex128, device=device)[None], M)[0].cpu().numpy()).ravel()
def resid(x, ang):
    if not len(np.atleast_1d(ang)):
        return 1.0                                       # no estimate explains none of x
    At = np.stack([steer(a) for a in np.atleast_1d(ang)], axis=1)
    S = np.linalg.lstsq(At, x, rcond=None)[0]
    return float(np.linalg.norm(x - At @ S) / (np.linalg.norm(x) + 1e-12))

METHODS = ["ML (beamscan)", "ML-2D (joint)", "ML-AP (alt. proj.)", "MUSIC (classical)", "MFOCUSS", "IAA",
           "SubspaceNet-MUSIC", "DoAFormer", "DoAFormer + ML refine", "DoAFormer-Lite", "DU-MFOCUSS",
           "DU-MFOCUSS-guarded", *COUNT_REFINED.values()]
def estimate(x, M, dom, refine_deg=REFINE_DEG):
    L = LEARNED[dom]
    o = {"ML (beamscan)": ml_doa(x, M), "ML-2D (joint)": ml2d_doa(x, M),
         "ML-AP (alt. proj.)": ml_ap_doa(x, M),
         "MUSIC (Hof raw)": classic_music(x, M),
         "MFOCUSS (Hof raw)": HOF["mfocuss"].mfocuss(x, M), "IAA (Hof raw)": HOF["iaa"].iaa(x, M),
         "SubspaceNet-MUSIC": md_(L["mus"], x, M), "DoAFormer": md_(L["dfm"], x, M),
         "DoAFormer-Lite": md_(L["lite"], x, M),
         "DU-MFOCUSS (raw)": L["du"](x, M)}
    for row, base in COUNT_REFINED.items():
        o[row] = ml_refine_count(x, o[base], M)
    du_ref = o[DU_REFINED_KEY] = o["DU-MFOCUSS"]          # the guard picks between the two REFINED rows, as before
    o["DU-MFOCUSS-guarded"] = du_ref if resid(x, du_ref) <= resid(x, o["MFOCUSS"]) else o["MFOCUSS"]
    o["DU-MFOCUSS"], o[DU_GATE_KEY] = du_gate(x, o["DU-MFOCUSS (raw)"], du_ref, M)
    for row, base in REFINED.items():
        o[row] = ml_refine(x, o[base], refine_deg)
    return o

# Rows that `--add NAME` can score into a finished run on their own (the rest of the run is untouched).
ADDABLE = {"DoAFormer-Lite": lambda x, M, dom: md_(LEARNED[dom]["lite"], x, M),
           "ML-2D (joint)": lambda x, M, dom: ml2d_doa(x, M), "ML-AP (alt. proj.)": lambda x, M, dom: ml_ap_doa(x, M),
           "MFOCUSS (Hof raw)": lambda x, M, dom: HOF["mfocuss"].mfocuss(x, M),
           "DU-MFOCUSS (raw)": lambda x, M, dom: LEARNED[dom]["du"](x, M)}

# scenario -> (n_src, gap, rho, power-imbalance)
SCEN = {"single":      (1, None, 0.0, False),
        "reuse15":     (2, 15.0, 0.0, True),
        "reuse25":     (2, 25.0, 0.0, True),
        "multipath15": (2, 15.0, RHO_PARTIAL, False),
        "multipath25": (2, 25.0, RHO_PARTIAL, False)}
COLUMNS = [("Synth\u2192Synth", "synth", False), ("Synth\u2192Sim", "synth", True), ("Sim\u2192Sim", "datasim", True)]
SEEDS = {"single": 1001, "reuse15": 1002, "reuse25": 1003, "multipath15": 1004, "multipath25": 1005}

# ---- Per-realization traces ----
# The table reports ONE pooled number per cell, which cannot show whether methods differ
# scene-by-scene or merely land on the same pooled value. Every per-scene error is therefore
# kept so the running average can be plotted against realization index (deck/df_error_plots.py):
# lines that lie ON TOP of each other are methods returning the SAME answer, not methods that
# happen to average alike. Costs nothing -- the errors are already computed for scoring.
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
ADD_REFINE = "--add-refine" in sys.argv     # score only the "+ ML refine" rows into an existing run
ADD = sys.argv[sys.argv.index("--add") + 1] if "--add" in sys.argv else None   # score only this row (ADDABLE)
ADD_COUNT = "--add-count" in sys.argv       # rescore only the COUNT_REFINED rows (and the guard) from the raw rows
RUN_NOTE = ("150 MHz; ML/MUSIC/MFOCUSS/IAA = Hof cArray ports (true M, +/-70 cone); "
            "each method's own output (no local-ML polish); rho=0.9 partial coherence; "
            "threshold <= half separation; RMS_all counts missed sources; reproducible seeds. "
            "'Real' columns removed (their GT sat on the manifold's own interpolation nodes). "
            "Estimates matched to truths on the CAPPED cost min(d, c)^p (GOSPA-optimal), not raw d. "
            "Scenes = Hof Generate_standalone_signal (constant modulus, 1 deg phase noise, the DOACore "
            "steering) since 2026-10-26. MFOCUSS: Hof's Lambda stage on one source, "
            "mfocuss_pair_lambda on pairs since 2026-10-29 (0.01 until 2026-11-19, then 3e-4). MUSIC, MFOCUSS and IAA "
            "end in the count-aware ML refinement (count_refined: seeded alternating-projection ML, each angle climbing its "
            "own lobe) since 2026-11-01, and so does "
            "DU-MFOCUSS; their own outputs are the '(Hof raw)' / '(raw)' rows. DU-MFOCUSS = learned per-layer "
            "factors on the MFOCUSS row's own (lambda, p) since 2026-11-19 (before: on a fixed lambda 0.99). "
            "ML-2D, ML-AP and the count-aware ML refinement search Hof's ML grid (0.1 deg) and report only PEAKS of "
            "their criterion, no two within Hof's minDistDoaCluster_deg (3 deg), since 2026-11-20 "
            "(before: a 0.2-deg grid, 1 deg for ML-2D; no spacing rule, 2 deg for ML-2D). "
            "DU-MFOCUSS's deployed row refines only where its sources do not look coherent (du_gate, |rho| <= "
            "DU_GATE_COHERENCE at the refined angles; tuned on dev scenes) since 2026-11-22 (until its evening: |rho| <= "
            "0.56 at its own or the refined angles); the guard still "
            "picks between the two always-refined rows.")


def cell_scenes(scen, cname, n=N):
    """Yield (gt, x, snr_db) for the first n realizations of one cell, in evaluation order.

    The ONLY source of evaluation scenes. The cell's generator is sequential, so realization i
    depends on every draw before it; the GUI's seed runner replays this same stream to rebuild
    seed i, which is what lets it check a rerun against the stored trace.
    """
    M, gap, rho, imb = SCEN[scen]
    _, dom, datasim = next(c for c in COLUMNS if c[0] == cname)
    rng = np.random.default_rng(SEEDS[scen] + (7919 if datasim else 0) + (104729 if dom == "datasim" else 0))
    for _ in range(n):
        gt = draw_angles(rng, M, gap_deg=gap)
        pw = [float(rng.uniform(*POWER_IMBALANCE)), 1.0] if imb else None
        x, snr_db = make_scene(steer, gt, rng, T=T, rho=rho, powers=pw, datasim=datasim)
        yield gt, x, snr_db


def main():
    jpath = f"data/simulations/results/eval_150{TAG}.json"
    tpath = f"data/simulations/results/eval_150{TAG}_traces.npz"
    npz = lambda k: k.replace("|", "__").replace("→", "-to-")   # npz member names: no "|" or arrow
    if ADD and ADD not in ADDABLE:
        raise SystemExit(f"--add takes one of {list(ADDABLE)}")
    if sum(map(bool, (ADD, ADD_COUNT, ADD_REFINE))) > 1:       # one would silently win over the others
        raise SystemExit("--add, --add-count and --add-refine rescore different rows: run them one at a time")
    only = (list(REFINED) if ADD_REFINE else [*COUNT_REFINED, "DU-MFOCUSS-guarded"] if ADD_COUNT
            else [ADD] if ADD else None)
    methods = only or METHODS
    if only:
        # Score ONLY the refined rows, from the finished run's own estimates of the methods they refine:
        # the same scenes, rebuilt from the same seeds, so nothing else in the run is recomputed.
        out = json.load(open(jpath, encoding="utf-8"))
        stored = dict(np.load(tpath))
        if out["meta"]["N"] != N:
            raise SystemExit(f"{jpath} holds N={out['meta']['N']}, not N={N}")
        cnt = out["meta"]["count_mismatch"]
        for k in [k for k in cnt if k.split("|")[-1] in only]:
            del cnt[k]                                  # rescored below
    else:
        out = {"meta": {"carrier_mhz": CARRIER, "N": N, "rho_partial": RHO_PARTIAL,
                        "note": RUN_NOTE,
                        "mfocuss_pair_lambda": PAIR_LAMBDA,
                        "count_refined": COUNT_REFINED, "beam_half_width_deg": BEAM_HALF_WIDTH_DEG,
                        "matching": "capped",
                        "cell_layout": ["rms_detected", "md_pct", "rms_all", "map_pct", "gospa",
                                        "hof_dfmae", "hof_md_pct", "hof_fa_pct", "hof_skipped"],
                        "count_mismatch": {}},     # scenes where a method returned != M estimates
               "scenarios": list(SCEN), "columns": [c[0] for c in COLUMNS], "cells": {}}
    out["meta"].update(refine_deg=REFINE_DEG, refine_min_sep_deg=REFINE_MIN_SEP_DEG,
                       refined=REFINED,            # the "+ ML refine" rows and the method each refines
                       labels=ROW_LABEL,           # the name each count-refined row is shown under
                       ml_grid_step_deg=round(float(MG[1] - MG[0]), 6), ml_min_peak_sep_deg=ML_MIN_PEAK_SEP_DEG,
                       du_gate_coherence=DU_GATE_COHERENCE)
    if ADD_COUNT:                                  # the rows it rescores describe themselves
        out["meta"].pop("ap_refine_win_deg", None)   # the window the hill-climb replaced
        out["meta"].update(note=RUN_NOTE, count_refined=COUNT_REFINED, beam_half_width_deg=BEAM_HALF_WIDTH_DEG)
    if ADD in ("ML-2D (joint)", "ML-AP (alt. proj.)"):     # their grid and spacing rule are in the note
        out["meta"].update(note=RUN_NOTE)
    if ADD in ("MFOCUSS (Hof raw)", "DU-MFOCUSS (raw)"):   # MFOCUSS's lambda policy, which DU-MFOCUSS scales
        out["meta"].update(note=RUN_NOTE, mfocuss_pair_lambda=PAIR_LAMBDA)
    traces = {}

    for scen, (M, *_) in SCEN.items():                # the rest of the spec is read by cell_scenes()
        for cname, dom, _ in COLUMNS:
            acc = {k: ([], [], 0, 0) for k in methods}; crbs = []
            maps = {k: [] for k in methods}      # per-scene MAP, averaged over the cell
            gos = {k: [] for k in methods}       # per-scene GOSPA, RMS-aggregated
            hofs = {k: [] for k in methods}      # per-scene Hof score (MAE, MD, FA), as DOA_serial keeps it
            for i, (gt, x, snr_db) in enumerate(cell_scenes(scen, cname)):
                if only:
                    raw = lambda m: (lambda v: v[np.isfinite(v)])(stored[npz(f"{scen}|{cname}|__est|{m}")][i])
                    est = {k: ml_refine(x, raw(REFINED[k])) if k in REFINED
                           else ml_refine_count(x, raw(COUNT_REFINED[k]), M) if k in COUNT_REFINED
                           else ADDABLE[k](x, M, dom) for k in only if k != "DU-MFOCUSS-guarded"}
                    if "DU-MFOCUSS-guarded" in only:              # as estimate() picks it, from the refined rows
                        est["DU-MFOCUSS-guarded"] = (est["DU-MFOCUSS"] if resid(x, est["DU-MFOCUSS"]) <= resid(x, est["MFOCUSS"])
                                                     else est["MFOCUSS"])
                    if "DU-MFOCUSS" in est:                       # as estimate() deploys it: gated, after the guard
                        est["DU-MFOCUSS"] = du_gate(x, raw("DU-MFOCUSS (raw)"), est["DU-MFOCUSS"], M)[0]
                    if np.max(np.abs(stored[npz(f"{scen}|{cname}|__snr")][i] - snr_db)) > 0:
                        raise SystemExit(f"{scen}|{cname} seed {i + 1} is not the stored scene")
                else:
                    # Record what the SEED actually drew. The error traces alone cannot say WHERE in
                    # the ensemble an error lives: a seed-average hides whether it concentrates at the
                    # cone edge or at low SNR. Carrier is fixed at 150 MHz and never swept.
                    traces.setdefault(f"{scen}|{cname}|__az", []).append(np.asarray(gt, float))
                    traces.setdefault(f"{scen}|{cname}|__snr", []).append(float(snr_db))
                    c_ = crb_scene(x, gt, M)
                    if np.all(np.isfinite(c_)):
                        crbs.append(float(np.sqrt(np.mean(c_ ** 2))))
                    est = estimate(x, M, dom)
                for k in methods:
                    e, miss, ng, eall = score_scene(est[k], gt)
                    a, b, c, d = acc[k]; acc[k] = (a + e, b + eall, c + miss, d + ng)
                    # PER-SOURCE errors for this scene, shape [M]. Stored per source rather than
                    # pre-aggregated so a consumer can average over the Tx sources itself (mean) or
                    # form an RMS -- the two differ on multi-source scenes, and collapsing here would
                    # have forced one choice on every downstream plot.
                    traces.setdefault(f"{scen}|{cname}|{k}", []).append(
                        np.clip(np.asarray(eall, float), 0, 90))
                    # The ESTIMATES too, NaN-padded to M. Equal errors do not imply equal estimates (a
                    # mirror image about the truth scores the same), so the seed runner checks both.
                    est_k = np.full(M, np.nan)
                    est_k[:len(np.atleast_1d(est[k]))] = np.sort(np.atleast_1d(est[k]).astype(float))[:M]
                    traces.setdefault(f"{scen}|{cname}|__est|{k}", []).append(est_k)
                    maps[k].append(mean_angle_precision(eall))
                    # From the SETS, so a short estimate list pays a miss (c^p/2), not miss + false.
                    gos[k].append(gospa_sets(est[k], gt))
                    hofs[k].append(hof_score_scene(est[k], gt))
                    if len(np.atleast_1d(est[k])) != M:
                        cnt = out["meta"]["count_mismatch"]
                        cnt[f"{scen}|{cname}|{k}"] = cnt.get(f"{scen}|{cname}|{k}", 0) + 1
            # Report the RMS of the per-scene bound: every estimator cell is an RMS over the same
            # scenes, so comparing them against the MEDIAN bound was apples-to-oranges and made the
            # efficient methods look 11% above the CRLB when they are within 3%.
            if not only:
                out["cells"][f"{scen}|{cname}|CRLB"] = [round(float(np.sqrt(np.mean(np.square(crbs)))), 2), None,
                                                       round(float(np.median(crbs)), 2)]
            for k in methods:
                e, eall, miss, ng = acc[k]
                rms_d = float(np.sqrt(np.mean(np.square(e)))) if e else float("nan")
                rms_a = float(np.sqrt(np.mean(np.square(np.clip(eall, 0, 90)))))
                # Hof's own summary (what Excel_core_wrapper("DOA") prints): an empty estimate list skips
                # the scene, the rest give dfMAE (mean over scenes), MD and FA; appended so [0..4] keep their meaning
                h = np.array(hofs[k], float)
                kept = np.isfinite(h[:, 1])
                hof_mae = float(np.nanmean(h[kept, 0])) if np.isfinite(h[kept, 0]).any() else float("nan")
                out["cells"][f"{scen}|{cname}|{k}"] = [round(rms_d, 2), round(100 * miss / max(ng, 1)),
                                                        round(rms_a, 2), round(100 * float(np.mean(maps[k])), 1),
                                                        round(float(np.sqrt(np.mean(np.square(gos[k])))), 2),
                                                        round(hof_mae, 3), round(100 * float(np.mean(h[kept, 1])), 2),
                                                        round(100 * float(np.mean(h[kept, 2])), 2), int((~kept).sum())]
            row = "  ".join(f"{k.split(' ')[0][:9]}={out['cells'][f'{scen}|{cname}|{k}'][0]:.1f}/{out['cells'][f'{scen}|{cname}|{k}'][1]}" for k in methods)
            print(f"{scen:12s} {cname:14s} {row}", flush=True)

    json.dump(out, open(jpath, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    # npz member names become zip entries, so strip "|" and the arrow out of the cell keys
    members = dict(stored) if only else {}
    members.update({npz(k): np.asarray(v) for k, v in traces.items()})
    np.savez_compressed(tpath, **members)
    print(f"\nSAVED {jpath}\nSAVED {tpath}\nDONE", flush=True)


if __name__ == "__main__":
    main()
