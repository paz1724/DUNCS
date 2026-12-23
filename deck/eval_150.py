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
from src.methods_pack.lp_estimator import load as lp_load, LP_KINDS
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
    """A HofDOA that runs MFOCUSS as the bench's Hof row does: pair_lambda on pairs, Hof's Lambda stage on one source
    (its deployed lambda_rule since 2026-12-22; the retired eigEntropy table before)."""
    return HofDOA(HOF_PHASOR, HOF_AZ, FRONT[1], pair_lambda=PAIR_LAMBDA)


# Task 70 (2026-12-22): "MFOCUSS tuned" picks lambda and p per scene with a fitted estimator (src/methods_pack/
# lp_estimator.py, deck/mf_lp_fit.py), both constant over the iterations; MFOCUSS's convergence condition still ends
# the run. LP_ESTIMATOR switches between the two estimators: "tree" (gridded: Hof's lambda_rule learner over
# (lambda, p) pairs) and "net" (gridless: a small network). Each training domain has its own fit, as the networks do.
# DU-MFOCUSS's per-layer shifts act on this MFOCUSS's (lambda, p), so its untrained forward IS the tuned row.
LP_ESTIMATOR = "net"            # the winner on the validation scenes (mf_lp_fit.json "winner")
DU_GUARD_FALLBACK = "MFOCUSS tuned"   # the guarded row's other candidate: DU's special case (MFOCUSS before 12-22)
if LP_ESTIMATOR not in LP_KINDS:
    raise ValueError(f"LP_ESTIMATOR {LP_ESTIMATOR!r} not in {LP_KINDS}")


def mfocuss_tuned(dom, kind=None):
    """A HofDOA running MFOCUSS with the (lambda, p) estimator fitted on domain dom ("synth" or "datasim")."""
    return HofDOA(HOF_PHASOR, HOF_AZ, FRONT[1], lp_estimator=lp_load(kind or LP_ESTIMATOR, dom))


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


def two_start(x, raw, mu, M):
    """The count-aware refinement (every angle kept) from a network's angles and from MUSIC's; the climb whose angles
    leave the least snapshot power unexplained (resid) is kept, the network's on a tie. SubspaceNet's last stage
    (2026-12-07): its r = 0 path is MUSIC, so MUSIC's refined pair, its classical special case, is always a candidate.
    On dev (deck/net_optimum.py, seeds + 500000) the plain refine from the net's angles alone trailed MUSIC + ML
    refine in 2 reuse cells; this one trails in none and beats it in 4 of 15 (held-out: 6 of 15)."""
    a, b = (ml_refine_count(x, np.atleast_1d(np.asarray(s, float)), M, drop_edge=False) for s in (raw, mu))
    return b if resid(x, b) < resid(x, a) else a


# The SubspaceNet nets whose row ends in the two-start refine (deck/ssn_domain_check.py, 2026-12-07). The DataSim-
# trained net reports its own angles: on dev its raw output trails neither the refine nor MUSIC + ML refine in any
# Sim->Sim cell and beats both on multipath >= 25 deg (held-out: no trails, two beats each), where the echoes break
# the ML model the refine fits. The synthetic-trained net's raw output trails the refine in 4 of 10 dev cells.
SSN_REFINE_DOMS = ("synth",)


def ssn_refine(x, raw, mu, M, dom):
    """SubspaceNet's deployed estimate for the net trained on `dom`: two_start, then the cone-edge drop every plain
    refined row has, for a domain in SSN_REFINE_DOMS; the net's own angles otherwise."""
    if dom not in SSN_REFINE_DOMS:
        return raw
    est = two_start(x, raw, mu, M)
    return drop_cone_edge(est, M) if REFINE_DROP_EDGE else est


def ml_ap_doa(x, M, seeds=None, local=False, interior=False, monotone=False, order=False, log=None):
    """ALTERNATING-PROJECTION ML (Ziskind & Wax, IEEE T-ASSP 36(10):1553-1560, 1988).

    Same criterion as the exhaustive joint ML, but maximized ONE angle at a time with the others
    projected out, which turns an O(G^M) search into O(n_iter * M * G) -- linear in the grid:

        theta_k <- argmax_theta [ a^H Pp R_hat Pp a ] / [ a^H Pp a ],
        Pp = I - A_bar (A_bar^H A_bar)^-1 A_bar^H      (A_bar = the OTHER M-1 steering vectors)

    Initialization is Ziskind-Wax's: add sources one at a time, each by a 1-D search with those
    already found projected out. AP is a coordinate ascent, so it stops where no SINGLE angle can
    improve: measured on 240 bench pair scenes against the exhaustive search on the same grid (Hof's 0.1 deg,
    same spacing rule; deck/ml_ap_check.py, 2026-12-07), it lands on the joint optimum on 77 % of them,
    within 0.11 deg on 90 %, and on a distant local maximum on the rest (up to 99 deg away). For M = 1 it is
    the ML beamscan.

    seeds: start from these angles (another method's estimates) instead of the sequential search; a
    source they lack is added by that same search, with the seeds projected out. local: each update
    climbs from the angle's current value to the top of its own lobe of the 1-D objective, instead of
    jumping to that objective's global maximum. A seed thus keeps the lobe it sits in, and no window
    is needed. This is the count-aware ML refinement (ml_refine_count) that ends the spectral methods.
    log: a list to which every update appends its record -- step ("add" or "sweep"), sweep, k, frm, to, others and
    f, the 1-D objective it read -- for deck/ml_refine_example.py's worked example (2026-11-24); None logs nothing.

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

    interior (2026-11-23, the count-aware refinement only): where an update PLACES an angle -- adding a missing
    source, or moving one whose lobe top is too close to another -- it takes the largest INTERIOR peak of the
    objective, as Hof's findpeaks would; an end sample is no peak, its lobe's top lies outside the cone. A climb
    may still end on the cone edge, so a source near it keeps its estimate (the rule applied to climbs too is
    the one that raised the refined rows' GOSPA, above). Before it, about 47 of each refined row's ~75 pair
    angles on the cone edge were more than 10 deg from any source: MUSIC's and IAA's mostly added there, MFOCUSS's
    mostly moved there. Only if no interior peak is apart from the others does the old rule decide. NOT ADOPTED:
    on 12,000 distinct dev scenes (deck/refine_edge_check.py -> refine_edge_check_interior.json; two of its three
    train/test pairings share test scenes, so a classical row's cell there counts once) every refined row's GOSPA
    rose (pair mean ratio MUSIC 1.008, MFOCUSS 1.006, IAA 1.004), 4 of their 24 distinct pair cells trailed, and
    MFOCUSS's far edge angles barely fell (90 -> 89):
    most come from climbs and additions, which ML-2D's global optimum shares.

    monotone (2026-11-23, the count-aware refinement only): a spacing jump -- the lobe top lies within Hof's
    spacing of another angle, so the angle moves to the largest peak apart -- is taken only if it does not lower
    the joint fit. With the other angles fixed the joint fit is a constant plus f_k (the identity above), so it
    compares f_k at the peak and at the angle's current value; the angle stays if that is apart and higher.
    Climbs and additions raise the fit by construction, so every update then does. NOT ADOPTED: on the same
    dev scenes it tied in every cell of every refined row (refine_edge_check_monotone.json), so it buys nothing.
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
        if monotone and start is not None and ok[start]:
            j = climb(p, start)
            if not ok[j]:                              # a spacing jump: only if it does not lower the fit
                pk = [i for i in peaks(p) if ok[i]]
                c = max(pk, key=lambda i: p[i]) if pk else np.flatnonzero(ok)[np.argmax(p[ok])]
                if p[c] < p[start]:
                    return float(MG[start])
        if interior:
            if start is not None:                      # a climb may end on the cone edge
                j = climb(p, start)
                if ok[j]:
                    return float(MG[j])
            pk = [i for i in peaks(p) if ok[i] and 0 < i < len(p) - 1]
            if pk:
                return float(MG[max(pk, key=lambda i: p[i])])
        j = climb(p, start) if start is not None else int(np.argmax(p))
        if ok[j]:
            return float(MG[j])
        pk = [i for i in peaks(p) if ok[i]]
        return float(MG[max(pk, key=lambda i: p[i])] if pk else MG[np.flatnonzero(ok)[np.argmax(p[ok])]])

    th = [] if seeds is None else [float(t) for t in np.sort(np.atleast_1d(seeds))[:M]]
    while len(th) < M:                                 # sequential initialization
        p = profile(perp(th))
        th.append(pick(p, th))
        if log is not None:
            log.append(dict(step="add", sweep=0, k=len(th) - 1, frm=None, to=th[-1], others=th[:-1], f=p))
    for s in range(AP_MAX_ITER):                       # alternating refinement
        moved = 0.0
        for k in range(M):
            others = [th[j] for j in range(M) if j != k]
            p = profile(perp(others))
            new = pick(p, others, int(np.argmin(np.abs(MG - th[k]))) if local else None)
            if log is not None:
                log.append(dict(step="sweep", sweep=s + 1, k=k, frm=th[k], to=new, others=others, f=p))
            moved = max(moved, abs(new - th[k]))
            th[k] = new
        if moved < AP_TOL_DEG:
            break
    return np.asarray(th) if order else np.sort(th)    # order: seed k's angle at k, added angles after them


REFINE_INTERIOR = False             # interior peaks only: not adopted on dev (ml_ap_doa, 2026-11-23)
REFINE_MONOTONE = False             # spacing jumps only if they keep the fit (ml_ap_doa, 2026-11-23)
REFINE_DROP_EDGE = True             # a pair angle on the cone edge is not reported (drop_cone_edge, 2026-11-23)
REFINE_KEEP_EDGE = ("DU-MFOCUSS",)  # rows whose refinement is a candidate of du_deploy's prior search: all M angles
CONE_EDGE_DEG = float(np.max(np.abs(MG)))


def drop_cone_edge(est, M):
    """The refined angles without those on the cone edge, for M >= 2 (2026-11-23). An end sample of MG is no peak
    for Hof's findpeaks: the objective still rises past the cone, so no source is located inside it. The refinement
    is then told M and reports fewer, as Hof's raw rows do. One source keeps its angle.

    Why (the user: "fix", 2026-11-23): each refined row left ~75 of the bench's 4,800 pair scenes with an angle on
    the +/-70 deg edge, ~47 of them over 10 deg from every source (no bench source lies beyond +/-65 deg); in
    29-33 of those 47 ML-2D's global optimum puts an angle on the same edge, so the ML criterion itself picks it and
    no refinement step removes it. Placing such angles on interior peaks instead (ml_ap_doa interior) raised GOSPA,
    and taking a spacing jump only if it keeps the fit (monotone) tied. Dropping it: on 12,000 distinct dev scenes
    (seeds 202-505, deck/refine_edge_check.py -> refine_edge_check_drop_edge.json) MUSIC, MFOCUSS and IAA beat the full
    refinement in 5 of 8 distinct pair cells each, DU's refined output in 6 of 12, and none trails, pooled or on a seed
    set alone. The cost: an angle on the edge near a real source (bench sources reach +/-65 deg) is dropped too. GOSPA
    charges a missed source c^2/2, an angle far from it c^2: a miss is the honest report of no source in the cone."""
    est = np.atleast_1d(np.asarray(est, float))
    return est if M < 2 else est[~np.isclose(np.abs(est), CONE_EDGE_DEG)]


def ml_refine_count(x, doa_deg, M, interior=None, monotone=None, drop_edge=None, order=False):
    """A spectral method's estimates, ML-refined to M angles (ml_ap_doa seeded by them); for pairs an angle left on
    the cone edge is then dropped (drop_cone_edge, since 2026-11-23; drop_edge=False keeps all M).
    order=True (the seed runner, 2026-11-24): the angles in ml_ap_doa's order -- the k-th sorted seed's angle at k, then
    the added ones -- so each estimate keeps the start it came from; the bench uses the sorted default.

    MUSIC, MFOCUSS and IAA read peaks off a 1-D spectrum. On this 0.92-wavelength aperture a pair
    15-25 deg apart is one lobe, so told M = 2 they often return ONE peak; and IAA's single peak sits
    off the beamscan's. The joint ML refinement fits the count it is told: each found peak climbs to the
    top of its own lobe of the ML criterion, and a missing source is added by projection, as
    sparse-then-parametric pipelines (RELAX) do. Climbing replaced a +/-half-beamwidth window
    (2026-11-01): from a false lobe the window stopped at its edge, where the climb reaches the source.
    """
    est = ml_ap_doa(x, M, seeds=np.atleast_1d(np.asarray(doa_deg, float)), local=True,
                    interior=REFINE_INTERIOR if interior is None else interior,
                    monotone=REFINE_MONOTONE if monotone is None else monotone, order=order)
    return drop_cone_edge(est, M) if (REFINE_DROP_EDGE if drop_edge is None else drop_edge) else est


# DU-MFOCUSS's deployed row refines only where its sources do not look coherent (2026-11-22). The refinement climbs
# the joint deterministic-ML criterion, whose optimum coherence biases: on the bench's multipath pairs it moved DU's
# own estimates away from the truth in every cell (Sim->Sim multipath >= 25: 3.92 -> 6.54 deg GOSPA), while on
# independent pairs and one source it helps. Signal and threshold from deck/du_refine_gate.py on four DEV scene sets
# (seeds 202, 303, 404, 505; never the bench): the lowest mean GOSPA ratio to MFOCUSS + ML refine with no scene type
# above it pooled, and none trailing it on any set alone. Until the evening of 2026-11-22: both coherences > 0.56,
# picked on one set by the bootstrap rule; on more scenes it cost independent pairs (reuse >= 25 trailed on 4 set
# types: |rho| > 0.56 by chance on ~7 % of independent pairs at T = 8). Until 2026-11-23: |rho| at the refined angles
# > 0.74 kept DU's own output. On the bench its multipath rows still sat above DU's own output in 6 of 6 cells (5
# trail, 1 ties by the paired bootstrap): where the refinement drifts, the waveforms at the drifted angles look
# incoherent, so that gate refined exactly those scenes (5.8 -> 10.3 deg RMS GOSPA). No single signal separates the
# cases (dev AUC 0.61-0.63).
# Since 2026-11-23 the gate is a MAP choice between DU's own angles and the refined ones: the refinement's
# log-likelihood gain, gain = N T ln(tr[P_perp R] at DU's angles / at the refined ones), must pay for its move,
#     keep DU's own output  iff  move^2 > w(rho) * gain,   w = exp((1 - rho) ln W_INC + rho ln W_COH)  [deg^2],
# rho = |rho| at the refined angles, move = the largest change of an angle. (A Gaussian prior of width sigma on DU's
# angles and a likelihood weight beta give w = 2 sigma^2 beta.) Dev mean ratio 0.860 (was 0.902); on the grids
# 10^(k/8) of deck/du_refine_gate.py.
DU_GATE_W_INC = 10 ** (29 / 8)   # w at rho = 0, ~4217 deg^2: on an independent-looking pair any real gain pays
DU_GATE_W_COH = 10 ** (-1 / 8)   # w at rho = 1, ~0.75 deg^2: on a coherent-looking pair a move needs a large gain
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
    least 2, DU returned that many angles, and the refinement's fit gain does not pay for its move (move^2 >
    w(rho) * gain, see DU_GATE_W_INC); the refined estimate otherwise. One source always refines. coh_raw (at DU's
    own angles) is reported, not used. As deck/du_refine_gate.py computes the signals."""
    raw = np.sort(np.atleast_1d(np.asarray(raw, float)))
    ref = np.sort(np.atleast_1d(np.asarray(refined, float)))
    c_raw, c_ref = coherence(x, raw), coherence(x, ref)
    move = float(np.max(np.abs(ref - raw))) if len(raw) == len(ref) and len(raw) else np.inf
    fit = (resid(x, ref) / max(resid(x, raw), 1e-12)) ** 2
    gain = x.size * float(np.log(1.0 / max(fit, 1e-12)))
    w = float(np.exp((1 - c_ref) * np.log(DU_GATE_W_INC) + c_ref * np.log(DU_GATE_W_COH)))
    keep = bool(M >= 2 and len(raw) == M and move ** 2 > w * gain)
    return (raw if keep else refined), dict(kept_raw=keep, coh_raw=c_raw, coh_refined=c_ref, move=move, gain=gain, w=w)


# Since the evening of 2026-11-23 the deployed row is DU's refinement with a PRIOR on its own angles (du_deploy, tuned
# by deck/du_prior_refine.py on the same dev scenes and rule). For a pair it picks
#     theta = argmin  w(rho) * N T ln tr[P_perp(theta) R]  +  sum_m (theta_m - raw_m)^2          [deg^2]
# over the pairs of the ML grid MG within +/- DU_PRIOR_WIN_DEG of DU's own angles (first below second, apart()), plus
# DU's own pair and its ML refinement; w as du_gate's, rho = |rho| at the refined angles. du_gate is its special case
# with no grid pairs (and the largest move in place of the summed squares). Dev mean ratio 0.830 (du_gate 0.860);
# worst type ratio to DU's own output 1.19 (du_gate 1.27). The pick sits at its rule's edge: reuse >= 25 Synth->Synth
# pooled ratio 0.9995 (a tie); +/- 4 deg scored 0.831 with 0.997 there. On a sixth of the dev scenes all three
# reuse >= 25 types sit near 1 (up to 1.007), as du_gate's do: the margin there is within sampling noise.
DU_PRIOR_WIN_DEG = 6.0             # search half-width around DU's own angles
# Re-tuned 2026-11-30 on the fixed generator (a random phase between multipath paths, echoes at their source's power;
# doa_scenes.RANDOM_PATH_PHASE / ECHO_SCALES_WITH_POWER), by deck/du_prior_refine.py on the same DEV scenes and rule:
# with a realistic path phase the ML fit is no longer biased on coherent pairs, so the prior is weaker there (w_coh 1
# -> 42 deg^2) and on independent ones the fit is weighed a little less (w_inc 2371 -> 133). Dev: no scene type above
# MFOCUSS + ML refine (12 of 15 beat, 3 tie; mean ratio 0.949), and none above DU's own output (worst 0.985). The
# values until then (10^(27/8), 10^(0/8)) trailed MFOCUSS + ML refine on the fixed generator's multipath dev scenes.
DU_PRIOR_W_INC = 10 ** (17 / 8)    # w at rho = 0, ~133 deg^2: an independent-looking pair mostly follows the likelihood
DU_PRIOR_W_COH = 10 ** (13 / 8)    # w at rho = 1, ~42 deg^2: a coherent-looking pair, a milder pull to DU's angles
DU_PRIOR_WIN_TOL = 1e-6            # grid angles are rounded to 0.1 deg: a window edge counts
DU_PRIOR_POWER_FLOOR = 1e-12       # tr[P_perp R] >= this * tr R (a perfect fit is not -inf)
DU_SAME_TOL_DEG = 1e-9             # an estimate this close to DU's own (or the refined) angles is that estimate
# Since 2026-11-24 the prior is stronger where the scene shows power outside the M-source subspace, as unmodelled
# echoes leave it (the user, on the GUI's multipath >= 15 Sim->Sim table: "du mfocuss is better without the refine";
# then "Find a better signal" and "Adopt it"). There the ML fit is biased, and the refinement moved DU's angles off the
# truth: on the bench DU + prior refine sat above DU's own output in the 4 DataSim multipath cells. Signal: R's
# (M+1)-th eigenvalue over the mean of the smaller ones (echo_gap; about 3 with noise only). Where it exceeds
# DU_ECHO_GAP, w is multiplied by DU_ECHO_W. Dev (deck/du_echo_rule.py on deck/du_prior_refine_own.py's 36,000 scenes,
# seeds 202-505, never the bench): no type above MFOCUSS + ML refine pooled, no seed set trailing it; mean ratio 0.824
# (0.830 before); above DU's own output only on DataSim multipath >= 15 (1.09 / 1.12; before 1.15 / 1.19, and >= 25
# 1.03 / 1.05). No setting tested is at or below both DU's own output and MFOCUSS + ML refine on every type
# (du_prior_refine_own.json): the rest of the loss sits on scenes whose echoes 8 snapshots cannot show.
DU_ECHO_GAP = 5.6                  # echo_gap above this: the scene shows power outside the M-source subspace
DU_ECHO_W = 10 ** (-5 / 8)         # ... and w is multiplied by this, ~0.237: a stronger prior on DU's own angles
# Off since 2026-11-30, on the fixed generator: the re-tuned prior (DU_PRIOR_W_*) is below DU's own output on every dev
# type already (worst ratio 0.985), the rule's reason; on top of it the adopted echo rule ties or trails (2 types),
# and the best echo rule found gains 0.2 % (deck/du_echo_rule.py: mean ratio 0.9472 vs 0.9490).
DU_ECHO_RULE = False


def echo_gap(x, M):
    """lam[M] / mean(lam[M+1:]) of R = x x^H / T, eigenvalues descending: the first eigenvalue past M sources against
    the rest (deck/du_echo_signal.py's s_gap); 0 when no eigenvalue is left past M + 1."""
    R = (x @ x.conj().T) / x.shape[1]
    lam = np.sort(np.real(np.linalg.eigvalsh(R)))[::-1]
    return float(lam[M] / np.mean(lam[M + 1:])) if M + 1 < len(lam) else 0.0


def fit_pairs(B1, B2, R):
    """tr[(A^H A)^-1 A^H R A] for A = [b1 b2], every column b1 of B1 against every b2 of B2 (ml2d_criterion's closed
    form)."""
    g1, g2 = np.sum(np.abs(B1) ** 2, axis=0), np.sum(np.abs(B2) ** 2, axis=0)
    m1 = np.real(np.sum(B1.conj() * (R @ B1), axis=0)); m2 = np.real(np.sum(B2.conj() * (R @ B2), axis=0))
    G12, M12 = B1.conj().T @ B2, B1.conj().T @ R @ B2
    num = m1[:, None] * g2[None, :] + g1[:, None] * m2[None, :] - 2 * np.real(np.conj(G12) * M12)
    return num / np.maximum(g1[:, None] * g2[None, :] - np.abs(G12) ** 2, 1e-12)


def prior_w(c_ref, w_inc=DU_PRIOR_W_INC, w_coh=DU_PRIOR_W_COH):
    """The prior search's weight on the fit: w_inc at coherence 0, w_coh at 1, geometric in between."""
    return float(np.exp((1 - c_ref) * np.log(w_inc) + c_ref * np.log(w_coh)))


def prior_pick(w, Lc, Dc):
    """The index of the candidate with the lowest w * L + move^2; on a tie, the smaller move."""
    return np.lexsort((Dc, w * Lc + Dc))[0]


def prior_candidates(x, raw, ref):
    """The prior search's candidates for a sorted pair raw and its sorted refinement ref: every grid pair within
    DU_PRIOR_WIN_DEG of raw, then raw, then ref. Returns (angles [K, 2], their L = N T ln tr[P_perp R], their
    squared move from raw)."""
    R = (x @ x.conj().T) / x.shape[1]
    t = float(np.real(np.trace(R)))
    L = lambda fit: x.size * np.log(np.maximum(t - fit, DU_PRIOR_POWER_FLOOR * t))
    i1 = np.flatnonzero(np.abs(MG - raw[0]) <= DU_PRIOR_WIN_DEG + DU_PRIOR_WIN_TOL)
    i2 = np.flatnonzero(np.abs(MG - raw[1]) <= DU_PRIOR_WIN_DEG + DU_PRIOR_WIN_TOL)
    a1, a2 = MG[i1][:, None], MG[i2][None, :]
    Lg = L(fit_pairs(A[:, i1], A[:, i2], R))
    ok = (a1 < a2) & apart(a1, a2)
    pair_L = lambda p: L(fit_pairs(steer(p[0])[:, None], steer(p[1])[:, None], R))[0, 0]
    ang = np.concatenate([np.stack([np.broadcast_to(a1, Lg.shape)[ok], np.broadcast_to(a2, Lg.shape)[ok]], axis=1),
                          raw[None], ref[None]])
    Lc = np.concatenate([Lg[ok], [pair_L(raw), pair_L(ref)]])
    Dc = np.sum((ang - raw) ** 2, axis=1)
    return ang, Lc, Dc


def du_deploy(x, raw, refined, M, w_inc=DU_PRIOR_W_INC, w_coh=DU_PRIOR_W_COH):
    """(DU-MFOCUSS's deployed estimate, its evidence): the refinement with a prior on DU's own angles (see
    DU_PRIOR_WIN_DEG). One source, or DU returning fewer than M angles: the ML refinement, as before. Evidence:
    source ("own", "refined", "near": a grid pair near DU's angles, or "one source" / "short"), the move from DU's own
    angles and the refinement's, the log-likelihood gain of each over DU's own pair, w and both coherences.
    w_inc, w_coh: the weights (DU's by default; another method's last stage may pass its own)."""
    raw = np.sort(np.atleast_1d(np.asarray(raw, float)))
    ref = np.sort(np.atleast_1d(np.asarray(refined, float)))
    c_raw, c_ref = coherence(x, raw), coherence(x, ref)
    ev = dict(coh_raw=c_raw, coh_refined=c_ref, win=DU_PRIOR_WIN_DEG)
    if M < 2 or len(raw) != M or len(ref) != M:
        return refined, dict(ev, source="one source" if M < 2 else "short", kept_raw=False)
    w = prior_w(c_ref, w_inc, w_coh)
    gap = echo_gap(x, M)
    if DU_ECHO_RULE and gap > DU_ECHO_GAP:             # echoes: a stronger prior on DU's own angles (off since 11-30)
        w *= DU_ECHO_W
    ang, Lc, Dc = prior_candidates(x, raw, ref)
    j = prior_pick(w, Lc, Dc)                          # the lowest cost; on a tie, the smaller move
    est = ang[j]
    same = lambda a, b: bool(np.max(np.abs(a - b)) <= DU_SAME_TOL_DEG)
    source = "own" if same(est, raw) else "refined" if same(est, ref) else "near"
    return est, dict(ev, source=source, kept_raw=source == "own", w=w, echo_gap=gap, echo=DU_ECHO_RULE and gap > DU_ECHO_GAP,
                     move=float(np.max(np.abs(est - raw))),
                     refined_move=float(np.max(np.abs(ref - raw))), gain=float(Lc[-2] - Lc[j]),
                     refined_gain=float(Lc[-2] - Lc[-1]))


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

# DU-MFOCUSS is the MFOCUSS row unrolled, with learned per-layer log-odds shifts on that row's own (lambda, p), both
# kept inside (0, 1) (since 2026-12-18), trained by deck/train_du_hof.py; zero coefficients make it the MFOCUSS row exactly. SubspaceNet, DoAFormer and
# DoAFormer-Lite are the networks deck/retrain_150.py trains.
# DoAFormer (since 2026-12-07): the DoAFormerLite class at DoAFormer's size (retrain_150 "doaformermap"): Lite's
# sigma head and MAP readout on DoAFormer's d_model 96, 3 + 2 layers, FFN 192, so the two differ only in size. Its
# network's own mu is the hidden "DoAFormer (raw)" row. Before, DoAFormer was a plain regression (DFP below, kept
# for the history scripts), with no likelihood readout: that, not its network, is why it trailed Lite.
MUP = dict(tau=7, diff_method="music_1D")
DFP = dict(d_model=96, nhead=4, num_encoder_layers=3, num_decoder_layers=2, dim_feedforward=192, input_mode="both",
           refine_deg=0)
DFMAP = dict(d_model=96, nhead=4, num_encoder_layers=3, num_decoder_layers=2, dim_feedforward=192, dropout=0.0)
LEARNED = {}
# The scripts that FIT what the bench loads (mf_lp_sweep, mf_lp_fit, train_du_hof) import it with EVAL150_FITTING=1:
# then the tuned MFOCUSS and DU-MFOCUSS are not built (their estimator or weights may not exist yet). A bench run
# never sets it.
FITTING = os.environ.get("EVAL150_FITTING") == "1"
for dom in ("synth", "datasim"):
    wf = f"data/weights/du_hof_150MHz_{dom}.json"
    if not FITTING and not os.path.exists(wf):
        raise FileNotFoundError(wf)                         # never silently score an untrained DU
    LEARNED[dom] = dict(du=None if FITTING else DUHofMFOCUSS(mfocuss_tuned(dom)).load(wf),
                        mft=None if FITTING else mfocuss_tuned(dom),
                        mus=build("SubspaceNet", MUP, f"music_150MHz_{dom}.pt"),
                        dfm=build("DoAFormerLite", DFMAP, f"doaformermap_150MHz_{dom}.pt"),
                        lite=build("DoAFormerLite", {}, f"doaformerlite_150MHz_{dom}.pt"))
print(f"carrier={CARRIER} MHz | all checkpoints loaded strictly | N={N}", flush=True)

# ---- The local-ML refinement, as a row BESIDE each method that once ended in it ----
# local_ml_refine replaces an estimate by the normalized-beamscan peak within +/-refine_deg of it,
# only where no other estimate lies within refine_min_sep_deg. It runs on the old DoAFormer's own refine grid
# with its own defaults. Until 2026-12-07 "DoAFormer + ML refine" was that DoAFormer(refine_deg=REFINE_DEG) exactly;
# since then it is the same polish on the new DoAFormer's network output ("DoAFormer (raw)").
_DFA = {k: p.default for k, p in inspect.signature(DoAFormer.__init__).parameters.items()}
REFINE_DEG, REFINE_MIN_SEP_DEG = float(_DFA["refine_deg"]), float(_DFA["refine_min_sep_deg"])
REFINED = {"DoAFormer + ML refine": "DoAFormer (raw)"}     # row -> the method it refines (its network's own mu)
# The classical spectral rows END in the count-aware ML refinement (ml_refine_count, since 2026-11-01);
# Hof's own output is kept beside each as a "(Hof raw)" reference row. DU-MFOCUSS ends in the same stage,
# so it still holds the (refined) MFOCUSS as its special case; its own output is "DU-MFOCUSS (raw)".
# row -> the output it refines.
COUNT_REFINED = {"MUSIC (classical)": "MUSIC (Hof raw)", "MFOCUSS": "MFOCUSS (Hof raw)", "IAA": "IAA (Hof raw)",
                 "MFOCUSS tuned": "MFOCUSS tuned (raw)", "DU-MFOCUSS": "DU-MFOCUSS (raw)"}   # tuned: 2026-12-22
# The NAME each refined row is shown under (GUI, tables, plots), so its last stage is in its name: on the
# bench's one-source scenes all four climb to the beamscan top, ML's estimate, on 1,199 of 1,200 (2026-11-20;
# a seed in a side lobe climbs that lobe instead: IAA on 2 of 400 recordings). The keys stay the rows' names
# in the results files, where older runs and before/after slides use them too.
ROW_LABEL = {"MUSIC (classical)": "MUSIC + ML refine", "MFOCUSS": "MFOCUSS + ML refine",
             "MFOCUSS tuned": "MFOCUSS tuned + ML refine",
             "IAA": "IAA + ML refine", "DU-MFOCUSS": "DU-MFOCUSS + prior refine",   # DU: du_deploy, since 2026-11-23
             "SubspaceNet-MUSIC": "SubspaceNet + ML refine"}                        # (+ gated refine, du_gate, before)
                                                                                     # SubspaceNet: ssn_refine, 2026-12-07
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


def md_raw(m, x, M):
    """A DoAFormerLite-class network's own mu, its MAP readout off (use_map False)."""
    m.use_map = False
    try:
        return md_(m, x, M)
    finally:
        m.use_map = True
def resid(x, ang):
    if not len(np.atleast_1d(ang)):
        return 1.0                                       # no estimate explains none of x
    At = np.stack([steer(a) for a in np.atleast_1d(ang)], axis=1)
    S = np.linalg.lstsq(At, x, rcond=None)[0]
    return float(np.linalg.norm(x - At @ S) / (np.linalg.norm(x) + 1e-12))

METHODS = ["ML (beamscan)", "ML-2D (joint)", "ML-AP (alt. proj.)", "MUSIC (classical)", "MFOCUSS", "MFOCUSS tuned", "IAA",
           "SubspaceNet-MUSIC", "SubspaceNet-MUSIC (raw)", "DoAFormer", "DoAFormer (raw)", "DoAFormer + ML refine",
           "DoAFormer-Lite", "DU-MFOCUSS", "DU-MFOCUSS-guarded", *COUNT_REFINED.values()]
def estimate(x, M, dom, refine_deg=REFINE_DEG):
    L = LEARNED[dom]
    o = {"ML (beamscan)": ml_doa(x, M), "ML-2D (joint)": ml2d_doa(x, M),
         "ML-AP (alt. proj.)": ml_ap_doa(x, M),
         "MUSIC (Hof raw)": classic_music(x, M),
         "MFOCUSS (Hof raw)": HOF["mfocuss"].mfocuss(x, M), "IAA (Hof raw)": HOF["iaa"].iaa(x, M),
         "SubspaceNet-MUSIC (raw)": md_(L["mus"], x, M), "DoAFormer": md_(L["dfm"], x, M),
         "DoAFormer (raw)": md_raw(L["dfm"], x, M),
         "DoAFormer-Lite": md_(L["lite"], x, M),
         "MFOCUSS tuned (raw)": L["mft"].mfocuss(x, M),
         "DU-MFOCUSS (raw)": L["du"](x, M)}
    for row, base in COUNT_REFINED.items():
        o[row] = ml_refine_count(x, o[base], M, drop_edge=False if row in REFINE_KEEP_EDGE else None)
    o["SubspaceNet-MUSIC"] = ssn_refine(x, o["SubspaceNet-MUSIC (raw)"], o["MUSIC (Hof raw)"], M, dom)  # 2026-12-07
    du_ref = o[DU_REFINED_KEY] = o["DU-MFOCUSS"]          # the guard picks between the two REFINED rows, as before
    # the guard falls back to DU's special case: MFOCUSS tuned since 2026-12-22 (the Hof-lambda MFOCUSS before)
    fb = o[DU_GUARD_FALLBACK]
    o["DU-MFOCUSS-guarded"] = du_ref if resid(x, du_ref) <= resid(x, fb) else fb
    o["DU-MFOCUSS"], o[DU_GATE_KEY] = du_deploy(x, o["DU-MFOCUSS (raw)"], du_ref, M)
    for row, base in REFINED.items():
        o[row] = ml_refine(x, o[base], refine_deg)
    return o

# Rows that `--add NAME` can score into a finished run on their own (the rest of the run is untouched).
ADDABLE = {"DoAFormer-Lite": lambda x, M, dom: md_(LEARNED[dom]["lite"], x, M),
           "ML-2D (joint)": lambda x, M, dom: ml2d_doa(x, M), "ML-AP (alt. proj.)": lambda x, M, dom: ml_ap_doa(x, M),
           "MFOCUSS (Hof raw)": lambda x, M, dom: HOF["mfocuss"].mfocuss(x, M),
           "MFOCUSS tuned (raw)": lambda x, M, dom: LEARNED[dom]["mft"].mfocuss(x, M),
           "DU-MFOCUSS (raw)": lambda x, M, dom: LEARNED[dom]["du"](x, M),
           # SubspaceNet's deployed row from the scenes, as estimate() runs it (2026-12-07: per-domain last stage)
           "SubspaceNet-MUSIC": lambda x, M, dom: ssn_refine(x, md_(LEARNED[dom]["mus"], x, M), classic_music(x, M), M,
                                                             dom)}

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
            "DU-MFOCUSS's deployed row is its refinement with a prior on its own angles (du_deploy: the MAP pair within "
            "+/- 6 deg of DU's angles, or DU's own pair, or its ML refinement, minimising w(|rho|) * N T ln tr[P_perp R] "
            "+ squared move; tuned on dev scenes) since the evening of 2026-11-23 (that afternoon: du_gate, a MAP choice "
            "between DU's own and the refined angles; 2026-11-22: where its sources do not look coherent, |rho| <= 0.74 "
            "at the refined angles; until that evening |rho| <= 0.56 at its own or the refined angles); the guard still "
            "picks between the two always-refined rows. Since the night of 2026-11-23 a pair angle that the count-aware "
            "refinement leaves on the +/-70 deg cone edge is not reported (drop_cone_edge; tested on dev scenes), so those "
            "rows may report fewer than M; DU-MFOCUSS's prior search still gets all M refined angles as its candidate. Since 2026-11-24 DU-MFOCUSS's prior is stronger (w x 10^(-5/8)) where R's (M+1)-th eigenvalue exceeds 5.6 times the mean of the smaller ones, a sign of unmodelled echoes (deck/du_echo_rule.py, tuned on dev scenes), until 2026-11-30. "
            "Since 2026-11-30 the scene generator draws a multipath pair's path phase at random (it was 0 deg) and an "
            "echo carries its own source's power; DoAFormer, DoAFormer-Lite and SubspaceNet were retrained on it "
            "(DU-MFOCUSS's training found no candidate that passed validation and kept its earlier weights); DU-MFOCUSS's "
            f"prior was re-tuned on dev scenes (w_inc {DU_PRIOR_W_INC:.0f}, w_coh {DU_PRIOR_W_COH:.0f} deg^2) and its echo "
            "rule turned off. On 2026-12-02 DU-MFOCUSS was retrained against its deployed row: the DataSim weights "
            "changed (Sim->Sim column), the Synth ones were kept; the prior's re-tune picked the same w; its angles on the "
            "cone edge stay reported (deck/du_edge_check.py, dev scenes). "
            "On 2026-12-07 (deck/net_optimum.py, dev then held-out scenes) all three networks were retrained on 20,000 "
            "scenes at their sizes: SubspaceNet with its residual starting at 0 (= MUSIC), and its row ends in the "
            "count-aware refinement from its own AND MUSIC's angles, the better fit kept (ssn_refine), its own output the "
            "'(raw)' row, for the synthetic-trained net only: the DataSim-trained net reports its own angles (deck/ssn_domain_check.py, SSN_REFINE_DOMS); DoAFormer is the DoAFormer-Lite class at DoAFormer's size (sigma head + MAP readout, dropout 0), "
            "its network's own output the '(raw)' row; DoAFormer-Lite's one-source readout keeps the ML peak unless "
            "another weight beats it on validation (paired bootstrap). "
            "Since 2026-12-22 (Task 70) MFOCUSS's one-source lambda is Hof's deployed lambda_rule (a loss-aware tree on "
            "noiseFloorCV and topEigDominance), not the retired eigEntropy table; 'MFOCUSS tuned' picks lambda and p per "
            "scene with a fitted estimator (meta lp_estimator: the gridded tree or the gridless net, deck/mf_lp_fit.py), "
            "both constant over the iterations; DU-MFOCUSS's per-layer shifts act on the tuned (lambda, p) and its guard "
            "falls back to MFOCUSS tuned.")


def cell_scenes(scen, cname, n=N, parts=None, rho=None, snr_range=None):
    """Yield (gt, x, snr_db) for the first n realizations of one cell, in evaluation order.

    The ONLY source of evaluation scenes. The cell's generator is sequential, so realization i
    depends on every draw before it; the GUI's seed runner replays this same stream to rebuild
    seed i, which is what lets it check a rerun against the stored trace.
    parts: a list; each scene appends make_scene's record of its ingredients (deck/ml_refine_example.py).
    rho: None = the cell's own coherence. Another value replays the same stream with the pair's waveforms mixed at
        that coherence instead (the GUI's ingredient study, 2026-11-25): make_scene's rho mixes the drawn waveforms, and
        the path phase is drawn whenever the cell draws it (draw_path_phase), so every other draw (angles, echoes, SNR,
        phase noise, noise) stays the same.
    snr_range: None = the generator's SNR_DB_RANGE. Another (low, high) dB replays the same stream with the SNR drawn
        there instead (one draw either way): the generator-shift cells (deck/shift_cells.py, 2026-12-02).
    """
    M, gap, rho_cell, imb = SCEN[scen]
    rho = rho_cell if rho is None else rho
    _, dom, datasim = next(c for c in COLUMNS if c[0] == cname)
    rng = np.random.default_rng(SEEDS[scen] + (7919 if datasim else 0) + (104729 if dom == "datasim" else 0))
    for _ in range(n):
        gt = draw_angles(rng, M, gap_deg=gap)
        pw = [float(rng.uniform(*POWER_IMBALANCE)), 1.0] if imb else None
        rec = None if parts is None else {}
        x, snr_db = make_scene(steer, gt, rng, T=T, rho=rho, powers=pw, datasim=datasim, parts=rec,
                               draw_path_phase=M > 1 and rho_cell > 0,      # the cell's own stream at any rho
                               snr_range=snr_range)
        if parts is not None:
            parts.append(rec)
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
                       du_deploy={"rule": "argmin w(rho) * N T ln tr[P_perp R] + squared move [deg^2], within win of "
                                          "DU's angles, or DU's own pair, or its ML refinement",
                                  "w_inc": DU_PRIOR_W_INC, "w_coh": DU_PRIOR_W_COH, "win_deg": DU_PRIOR_WIN_DEG,
                                  "echo_rule": DU_ECHO_RULE, "echo_gap": DU_ECHO_GAP, "echo_w": DU_ECHO_W},
                       refine_drop_edge={"on": REFINE_DROP_EDGE, "cone_edge_deg": CONE_EDGE_DEG,
                                         "keep_all_m": list(REFINE_KEEP_EDGE)},
                       # SubspaceNet's deployed row climbs (ssn_refine) only in these columns; elsewhere it is its
                       # net's own angles, i.e. its raw row (2026-12-07)
                       ssn_refine={"row": "SubspaceNet-MUSIC", "raw": "SubspaceNet-MUSIC (raw)",
                                   "columns": [c for c, dom, _ in COLUMNS if dom in SSN_REFINE_DOMS]})
    if ADD_COUNT:                                  # the rows it rescores describe themselves
        out["meta"].pop("ap_refine_win_deg", None)   # the window the hill-climb replaced
        out["meta"].pop("du_gate_coherence", None)   # the |rho| threshold the MAP gate replaced (2026-11-23)
        out["meta"].pop("du_gate", None)             # the MAP gate the prior refinement replaced (2026-11-23 evening)
        out["meta"].update(note=RUN_NOTE, count_refined=COUNT_REFINED, beam_half_width_deg=BEAM_HALF_WIDTH_DEG)
    if ADD in ("ML-2D (joint)", "ML-AP (alt. proj.)", "SubspaceNet-MUSIC"):   # their rules are in the note
        out["meta"].update(note=RUN_NOTE)
    if ADD in ("MFOCUSS (Hof raw)", "MFOCUSS tuned (raw)", "DU-MFOCUSS (raw)"):   # MFOCUSS's lambda/p policies
        out["meta"].update(note=RUN_NOTE, mfocuss_pair_lambda=PAIR_LAMBDA)
    if not only or ADD in ("MFOCUSS (Hof raw)", "MFOCUSS tuned (raw)", "DU-MFOCUSS (raw)"):
        out["meta"].update(mfocuss_lambda_model=HOF["mfocuss"].lambda_model,
                           lp_estimator={"kind": LP_ESTIMATOR, "files": {d: {"path": L["mft"].lp_estimator.path,
                                                                             "sha": L["mft"].lp_estimator.sha}
                                                                         for d, L in LEARNED.items()}})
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
                           else ml_refine_count(x, raw(COUNT_REFINED[k]), M,
                                                drop_edge=False if k in REFINE_KEEP_EDGE else None) if k in COUNT_REFINED
                           else ADDABLE[k](x, M, dom) for k in only if k != "DU-MFOCUSS-guarded"}
                    if "DU-MFOCUSS-guarded" in only:              # as estimate() picks it, from the refined rows
                        est["DU-MFOCUSS-guarded"] = (est["DU-MFOCUSS"] if resid(x, est["DU-MFOCUSS"])
                                                     <= resid(x, est[DU_GUARD_FALLBACK]) else est[DU_GUARD_FALLBACK])
                    if "DU-MFOCUSS" in est:                       # as estimate() deploys it: gated, after the guard
                        est["DU-MFOCUSS"] = du_deploy(x, raw("DU-MFOCUSS (raw)"), est["DU-MFOCUSS"], M)[0]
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
