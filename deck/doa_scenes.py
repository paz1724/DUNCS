"""Canonical scene generator + scorer for the DUNCS rebuilt evaluation.

Shared by BOTH training and evaluation so the two can never drift apart. Fixes several defects
found in the Aug-30 adversarial audit of the previous ad-hoc generators:

  * FREQUENCY  - the recorded manifold slice is now the configured carrier (150 MHz), not the
                 middle of the 136-550 MHz band (343 MHz), which had silently evaluated a 2.3x
                 larger electrical aperture (aperture/lambda 1.15 -> 2.63).
  * COHERENCE  - pairs use PARTIAL coherence rho (default 0.9). Using signal_nature="coherent"
                 gave rho = 1.0 exactly (both sources sharing ONE waveform), a rank-1 degeneracy:
                 toggling it alone moved SubspaceNet-MUSIC's miss-rate 71% -> 2%, so the old
                 "multipath" column measured that degeneracy rather than multipath.
  * MULTIPATH  - specular reflections at -20..-10 dB (amplitude 0.10-0.30) with the TOTAL
                 reflected power capped, instead of the unphysical -5 dB that made the composite
                 wavefront arrive off the direct-path ground truth (every estimator then agreed
                 on the same "wrong" answer).
  * RNG        - every random draw comes from an explicitly-seeded Generator passed in by the
                 caller. Nothing touches the global np.random state, so runs are reproducible.
  * POWERS     - per-source power imbalance is applied in BOTH training and evaluation.
"""
import numpy as np

# ---- signal / scene defaults (no magic numbers inline) ----
SNR_DB_RANGE = (6.0, 30.0)       # per-source SNR drawn per scene. Widened from (25,30) on
                                 # 2026-09-18. At 25-30 dB a single source is noise-limited
                                 # right at the CRLB, so every consistent estimator lands on
                                 # the same ML solution and the column cannot tell them apart:
                                 # measured, only 21-28% of each method's error was its own,
                                 # the rest was the shared noise realization. A 6 dB floor puts
                                 # seeds where estimators actually diverge. NOTE this is the
                                 # SHARED generator: training and evaluation both move, so every
                                 # learned checkpoint must be retrained or it is domain-mismatched.
SNR_REF_ELEMENT = 2              # the drawn SNR is PER ELEMENT, at this (0-based) reference element of
                                 # the main source: Hof cArray's convention (refElementInd = 3,
                                 # bNormSteeringGainByRef = true), where the steering vector is scaled
                                 # to |a_ref| = 1, the signal by db2mag(SNR), and the noise is unit power.
                                 # Our recorded manifold is stored unit-NORM (||a||^2 = 1), and until
                                 # 2026-10-15 the noise was set from ||a||^2, so the label was the
                                 # WHOLE-ARRAY SNR: every scene sat 10log10(||a||^2/|a_ref|^2) =
                                 # +6.3..+8.6 dB (median 7.1) below the MATLAB simulation at the same
                                 # label, and single-source errors read ~2.2x (= sqrt 5) too large.
                                 # Measured against GT on real DataSim, array SNR - label = +7.9 / +7.1
                                 # dB at labels 0-12 / 12-20 dB; our old scenes read -0.2 dB.
CONSTANT_MODULUS = True          # each waveform is exp(j 2 pi U), U ~ U(0,1) per snapshot: Hof cArray's
                                 # Generate_standalone_signal (and a DMR radio's constant envelope). It
                                 # was complex Gaussian until 2026-10-26, when the MATLAB reference check
                                 # (Hof's own simulation at the same az x SNR grid) found that alone made
                                 # ML ~14% worse and MFOCUSS's empty outputs ~2.4x more frequent.
PHASE_NOISE_DEG = 1.0            # per-element, per-snapshot phase noise on the signal part, as Hof adds
                                 # it: sSim.phaseNoise_deg = clip(f / 150 MHz, 1, 5) deg (Update_phase_noise).
RHO_PARTIAL = 0.9                # partial coherence for "multipath" pairs (rho=1 is degenerate)
RANDOM_PATH_PHASE = True         # since 2026-11-30: a multipath pair's second path arrives with a phase drawn
                                 # uniformly per scene, as a reflection over another path length does:
                                 # s2 = rho e^(j phi) s1 + sqrt(1 - rho^2) w. Until then phi was 0, the hard case
                                 # for ML, and the networks trained only on it (deck/coherence_phase_check.py:
                                 # with a random phase ML-2D beat both networks on multipath).
ECHO_SCALES_WITH_POWER = True    # since 2026-11-30: an echo's waveform carries its own source's power, so
                                 # DATASIM_POWER_BUDGET is relative to that direct path, as documented. Until
                                 # then the weaker reuse source's echoes were sum(g^2)/p over budget (up to -7 dB).
POWER_IMBALANCE = (0.3, 1.0)     # weaker source's power relative to the stronger one
DATASIM_GAIN = (0.10, 0.30)      # specular reflection AMPLITUDE = -20..-10 dB power
DATASIM_NREFL = (1, 3)           # inclusive number of reflections per source
DATASIM_SPREAD_DEG = 40.0        # reflection angular offset from its source
DATASIM_POWER_BUDGET = 0.06      # TOTAL reflected power across all echoes, relative to the direct
                                 # path (-12.2 dB). Was 0.30 (-5.2 dB), which NEVER BOUND: with
                                 # 1-3 echoes each drawn at -20..-10 dB power the sum can only
                                 # reach 0.27, so the 'cap' was inert and the realized total
                                 # averaged 0.087 (-10.6 dB) -- at the top of, and often above,
                                 # the -20..-10 dB band this module documents for a specular echo.
                                 # Calibrated instead against the REAL DataSim recordings these
                                 # scenes stand in for: 400 real single-source instances scored
                                 # 1.17-1.18 deg (ML / MUSIC / the old Python MFOCUSS, deck/eval_real.py;
                                 # Hof's MFOCUSS port, since 2026-10, reads 1.26).
                                 # Synthetic single-source beamscan RMS vs this budget
                                 # (800 scenes x 3 seeds, spread of the 3 seeds in brackets):
                                 #   0.30 -> 1.61   0.10 -> 1.41   0.08 -> 1.32
                                 #   0.06 -> 1.18 [1.18-1.21]      0.05 -> 1.09   0.04 -> 1.00
                                 # 0.06 reproduces the measured real-data error, so the synthetic
                                 # channel is no longer HARSHER than the recordings it emulates.
                                 # The echo error is irreducible for ANY estimator: with a ~50 deg
                                 # Rayleigh limit an echo <=40 deg away is inside the main lobe,
                                 # so it cannot be resolved away -- giving MUSIC the TRUE arrival
                                 # count made it WORSE (M=1 3.53 deg -> M=1+k 6.20), because
                                 # over-modelling at T=8 snapshots costs more than the bias it
                                 # removes. The only honest lever is the channel's own strength.
DATASIM_REFL_COHERENCE = 0.0     # correlation between an echo's waveform and its OWN direct path.
                                 # A specular echo travels a LONGER path, so it arrives delayed;
                                 # over the snapshot burst that delay decorrelates it and it acts
                                 # as an interferer (adds variance) rather than as part of one
                                 # wavefront. Reusing the direct waveform verbatim (=1.0) instead
                                 # makes direct+echo exactly rank-1 with an effective steering
                                 # vector a(th) + sum_k g_k e^{j phi_k} a(th_k) -- so the composite
                                 # genuinely ARRIVES off the ground truth, the direct path is not
                                 # identifiable even in principle, and every estimator returns the
                                 # same displaced answer. Measured on noiseless single-source
                                 # scenes, that displacement was 3.60 deg RMS, which is exactly the
                                 # 3.2-3.7 deg every method used to report on the DataSim columns.
                                 # Single-source DataSim RMS vs this value (400 scenes, beamscan):
                                 #   1.0 -> 3.39   0.7 -> 2.62   0.5 -> 2.19   0.3 -> 1.85   0 -> 1.57
SEP_MAX_DEG = 40.0               # pair separation ~ U(gap, SEP_MAX): the project's definition,
                                 # i.e. reuse>=15 is U(15,40) and reuse>=25 is U(25,40)
FRONT_CONE_DEG = 70.0            # |theta| <= 70 (the configured doa_range)
SIGNAL_BW_HZ = 10e3              # signal bandwidth, used ONLY to apply the propagation delay to
                                 # the signal envelope (see EXACT_DELAY). 10 kHz is this system's
                                 # operating bandwidth.
EXACT_DELAY = True               # keep s(t - tau) rather than the narrowband s(t). The carrier
                                 # phase was always exact (it comes from the recorded manifold);
                                 # this restores the ENVELOPE delay the narrowband model drops.
                                 # Measured at 10 kHz: mean |change| 0.00024 deg, 494/500 scenes
                                 # bit-identical, against a 1.06-1.78 deg CRLB. Kept for
                                 # correctness, not for accuracy; it only bites above ~1 MHz.
ELEMENT_SPACING_M = 0.460        # recovered from the recorded manifold's own phase slope at
                                 # 150 MHz (d/lambda = 0.230); tau_max = 4d/c = 6.14 ns
C_M_S = 299792458.0
EDGE_MARGIN_DEG = 2.0            # keep sources/reflections off the very cone edge


def draw_angles(rng, n_src, gap_deg=None, lo=-65.0, hi=65.0, sep_max=SEP_MAX_DEG):
    """Draw n_src angles (deg), continuous (never snapped to the manifold's 3-deg nodes).

    The previous 'Real' pool drew GT from exactly the recorded manifold's interpolation nodes,
    which is the grid estimators' own snapping lattice -> it handed them a free exact answer
    (MFOCUSS single RMS 0.86 -> 0.14 deg from that alone). Always draw continuously.

    SEPARATION follows the project definition: separation ~ U(gap_deg, SEP_MAX_DEG), so
    'reuse >= 15' is U(15, 40) and 'reuse >= 25' is U(25, 40). Both training and evaluation use it,
    so the two never drift apart.
    """
    if n_src == 1:
        return np.array([rng.uniform(lo, hi)])
    gap = float(gap_deg)
    sep = rng.uniform(gap, float(sep_max))       # U(gap, 40) -- the project's reuse definition
    a = rng.uniform(lo, hi - sep)
    return np.sort([a, a + sep])


def _apply_envelope_delay(A, s, angles_deg, bw_hz=SIGNAL_BW_HZ):
    """Sum the sources with the propagation delay kept on the ENVELOPE: x_n = sum_m A[n,m] s_m(t - tau_nm).

    The delay is applied as an exact phase ramp across the signal's own spectrum, so there is no
    interpolation error. A[n, m] still carries the carrier phase from the recorded manifold, which
    was already exact; only the envelope term is restored here.
    """
    N, M = A.shape
    T = s.shape[1]
    f = np.fft.fftfreq(T, d=1.0 / float(bw_hz))                  # baseband bins of the signal
    n_idx = np.arange(N)
    out = np.zeros((N, T), dtype=complex)
    for m in range(M):
        tau = n_idx * ELEMENT_SPACING_M * np.sin(np.deg2rad(angles_deg[m])) / C_M_S   # [N]
        Sf = np.fft.fft(s[m])                                     # [T]
        delayed = np.fft.ifft(Sf[None, :] * np.exp(-2j * np.pi * f[None, :] * tau[:, None]), axis=1)
        out += A[:, m:m + 1] * delayed
    return out


def make_scene(steer, angles_deg, rng, *, T=8, rho=0.0, powers=None, datasim=False,
               refl_coherence=DATASIM_REFL_COHERENCE, parts=None, draw_path_phase=None, snr_range=None):
    """Build one received snapshot matrix x [N, T] from explicit signals (no global RNG).

    Args:
        steer: callable(angle_deg) -> complex steering vector [N] on the RECORDED manifold.
        angles_deg: ground-truth source angles.
        rng: np.random.Generator (the ONLY randomness source).
        rho: 0 = independent sources; 0<rho<1 = partially coherent; 1 = rank-1 degenerate.
        powers: per-source linear power weights, or None for equal power.
        datasim: add calibrated specular multipath reflections.
        refl_coherence: correlation of each echo's waveform with its own direct path; see
            DATASIM_REFL_COHERENCE. 0 = delayed/decorrelated echo (default), 1 = zero-delay echo
            that fuses with the direct path into a single displaced wavefront.
        parts: a dict to fill with the scene's ingredients, for deck/ml_refine_example.py (2026-11-24):
            "echoes" [(source index, angle, amplitude)], "powers" (each direct path's), and "direct", "echo",
            "gain", "phase", "noise" with x = (direct + echo) * gain * phase + noise, and "waves", the direct paths'
            waveforms [M, T] (their coherence, for the GUI's refinement view, 2026-11-25), and "path_phase", the
            second path's phase in the coherent mix (0 when it has none). Recording draws nothing: x is the same.
            None records nothing.
        draw_path_phase: whether to draw the second path's phase; None = when the pair is mixed (M > 1, rho > 0).
            A replay of a coherent cell at another rho passes True, so its rng stream, and every other draw, stay
            the cell's own (eval_150.cell_scenes, 2026-12-01); at rho = 0 the drawn phase mixes nothing.
        snr_range: (low, high) dB the per-scene SNR is drawn from; None = SNR_DB_RANGE. One draw either way, so the
            rng stream, and every other draw, stay the same (the generator-shift cells and the wide-prior training,
            2026-12-02).
    Returns:
        x [N, T] complex, and the drawn SNR label in dB: per element, at the reference element of the
        main (strongest) source (see SNR_REF_ELEMENT).

    Scale and waveform follow Hof's Generate_standalone_signal: every source's steering is scaled to
    |a_ref| = 1, the signal part is db2mag(SNR) * A * s times the phase noise, and the noise is unit power.
    """
    angles_deg = np.atleast_1d(angles_deg).astype(float)
    M = len(angles_deg)
    A = np.stack([np.asarray(steer(a)) for a in angles_deg], axis=1)          # [N, M]
    N = A.shape[0]
    ref_gain = np.abs(A[SNR_REF_ELEMENT])                                     # [M]: Hof bNormSteeringGainByRef
    A = A / ref_gain

    def cn(shape):                                                            # unit-power complex normal
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)

    def wave(shape):                                                          # unit-power source waveform
        return np.exp(2j * np.pi * rng.random(shape)) if CONSTANT_MODULUS else cn(shape)

    s = wave((M, T))
    path_phase = 0.0
    draw = (M > 1 and rho > 0) if draw_path_phase is None else bool(draw_path_phase)
    phi = float(2 * np.pi * rng.random()) if draw and RANDOM_PATH_PHASE else 0.0   # the second path's own phase
    if M > 1 and rho > 0:                                                     # PARTIAL coherence
        path_phase = phi
        s[1] = rho * np.exp(1j * path_phase) * s[0] + np.sqrt(max(0.0, 1.0 - rho ** 2)) * s[1]
    p_src = np.ones(M) if powers is None else np.asarray(powers, float)       # each direct path's power
    if powers is not None:
        s = s * np.sqrt(p_src)[:, None]

    clean = _apply_envelope_delay(A, s, angles_deg) if EXACT_DELAY else A @ s
    direct, echo_sum, echoes = clean, np.zeros_like(clean), []               # parts' record only
    if datasim:                                                               # calibrated multipath
        for si, a in enumerate(angles_deg):
            k = int(rng.integers(DATASIM_NREFL[0], DATASIM_NREFL[1] + 1))
            g = rng.uniform(*DATASIM_GAIN, size=k)
            if (g ** 2).sum() > DATASIM_POWER_BUDGET:
                g = g * np.sqrt(DATASIM_POWER_BUDGET / (g ** 2).sum())
            for gm in g:
                lim = FRONT_CONE_DEG - EDGE_MARGIN_DEG
                ref = float(np.clip(a + rng.uniform(-DATASIM_SPREAD_DEG, DATASIM_SPREAD_DEG), -lim, lim))
                # Echo waveform: partially/fully decorrelated from its direct path (see
                # DATASIM_REFL_COHERENCE). This is what keeps the DIRECT path identifiable -- with
                # a verbatim copy the two fuse into one wavefront and the ground truth stops being
                # a property of the data at all.
                # its own part carries the source's power (ECHO_SCALES_WITH_POWER), as s[si] already does
                own = np.sqrt(p_src[si]) if ECHO_SCALES_WITH_POWER else 1.0
                s_ref = (refl_coherence * s[si:si + 1]
                         + np.sqrt(max(0.0, 1.0 - refl_coherence ** 2)) * own * wave((1, T)))
                # the echo shares its direct path's scale, so gm stays its amplitude relative to it
                echo = np.asarray(steer(ref))[:, None] / ref_gain[si]
                term = (gm * np.exp(2j * np.pi * rng.random()) * echo) * s_ref
                clean = clean + term
                if parts is not None:
                    echo_sum = echo_sum + term
                    echoes.append((si, ref, float(gm)))

    # ---- SNR: per element, at the reference element of the main source ----
    # Hof's convention (see SNR_REF_ELEMENT): signal db2mag(SNR) * A * s with |a_ref| = 1, unit noise.
    # The main source is the strongest one; the others keep their drawn power relative to it.
    snr_db = rng.uniform(*(SNR_DB_RANGE if snr_range is None else snr_range))
    p = np.ones(M) if powers is None else np.asarray(powers, float)
    signal = clean * 10 ** (snr_db / 20.0) / np.sqrt(np.max(p))
    phase = np.exp(1j * np.deg2rad(PHASE_NOISE_DEG) * rng.standard_normal((N, T)))
    signal = signal * phase
    noise = cn((N, T))
    if parts is not None:
        parts.update(echoes=echoes, direct=direct, echo=echo_sum, gain=10 ** (snr_db / 20.0) / np.sqrt(np.max(p)),
                     phase=phase, noise=noise, powers=p, waves=s, path_phase=path_phase)
    return signal + noise, snr_db


def detection_threshold(gt_deg, cap_deg=10.0):
    """Detection threshold: never more than HALF the true source separation.

    With a fixed 10-deg threshold a 15-deg pair that is completely unresolved (both estimates on
    the midpoint, 7.5 deg from each source) scored as TWO correct detections.
    """
    gt = np.atleast_1d(gt_deg)
    if len(gt) < 2:
        return cap_deg
    return float(min(cap_deg, 0.5 * np.min(np.diff(np.sort(gt)))))


MAP_BUDGET_DEG = 10.0            # angular error budget E for MAP; matches the detection cap so
                                 # the two metrics describe the same notion of "close enough"


def mean_angle_precision(errs_deg, budget_deg=MAP_BUDGET_DEG):
    """Normalized area under the precision curve, in [0, 1]. 1 = every source exact.

    The curve is: share of sources with error <= x, for x in [0, budget]. Its normalized integral
    reduces to mean(max(0, 1 - err/budget)), so no curve has to be built to score a run.
    Computed over EVERY source, missed ones included at their true error, which is what makes it
    impossible to improve by dropping the hard sources.
    """
    import numpy as _np
    e = _np.asarray(errs_deg, dtype=float).ravel()
    if e.size == 0:
        return 0.0
    return float(_np.clip(1.0 - e / float(budget_deg), 0.0, 1.0).mean())


GOSPA_C_DEG = 10.0               # GOSPA cutoff; same "close enough" as the detection cap and MAP
GOSPA_P = 2                      # squared distances, so localization keeps its RMS character


def gospa(errs_deg, c_deg=GOSPA_C_DEG, p=GOSPA_P):
    """GOSPA (alpha = 2) for one scene, in degrees. Lower is better.

        GOSPA^p = min over assignments [ sum d^p + (c^p / 2)(n_miss + n_false) ]

    Every method here is HANDED the true source count, so |estimates| = |truths|, and score_scene
    matches on the capped cost min(d, c)^p -- the assignment GOSPA minimizes over. Under alpha = 2
    an assigned pair beyond the cutoff costs c^p -- half miss, half false -- so the whole thing
    collapses to

        GOSPA^p = sum over sources of min(err^p, c^p)

    This form needs equal counts. gospa_sets() scores straight from the two sets and stays exact
    when a method returns fewer estimates than truths.

    Unlike RMS over DETECTED sources, this cannot be improved by missing the hard ones: a miss
    costs a fixed c^p rather than being dropped from the average. Unlike OSPA it does not divide by
    max(|X|,|Y|), so the value does not drift with how many sources happen to be present.

    Caveat worth repeating: with the source count supplied, a miss forces a false alarm, so the two
    terms are equal by construction. They only separate once model order is estimated.
    """
    import numpy as _np
    e = _np.asarray(errs_deg, dtype=float).ravel()
    if e.size == 0:
        return float(c_deg)
    return float((_np.minimum(e ** p, float(c_deg) ** p)).sum() ** (1.0 / p))


def gospa_sets(pred_deg, gt_deg, c_deg=GOSPA_C_DEG, p=GOSPA_P):
    """GOSPA (alpha = 2) for one scene, straight from the estimate and truth SETS, in degrees.

        GOSPA^p = min over assignments sum min(d, c)^p  +  (c^p / 2) * | |X| - |Y| |

    The cardinality term is what gospa(errs) cannot see. A truth left unmatched because a method
    returned too FEW estimates is a miss only, costing c^p/2. Its 180-deg sentinel in errs_all
    reads as a matched pair beyond c, costing c^p -- a miss AND a false alarm that never happened.
    """
    from scipy.optimize import linear_sum_assignment
    pred = np.atleast_1d(pred_deg).astype(float)
    gt = np.atleast_1d(gt_deg).astype(float)
    D = np.minimum(np.abs(gt[:, None] - pred[None, :]), c_deg) ** p
    loc = float(D[linear_sum_assignment(D)].sum()) if D.size else 0.0
    return float((loc + 0.5 * c_deg ** p * abs(len(gt) - len(pred))) ** (1.0 / p))


MATCH_TIEBREAK = 1e-6            # weight of the raw error in score_scene's matching cost: it only
                                 # orders assignments whose capped costs tie (e.g. both pairs beyond c)
UNMATCHED_ERR_DEG = 180.0        # error recorded for a source no estimate was matched to, whether the
                                 # list was short or EMPTY (an empty one used to score the 10-deg cap,
                                 # a short one 180: the same miss priced two ways). Traces clip it to 90.


def score_scene(pred_deg, gt_deg, cap_deg=10.0, p=GOSPA_P, tiebreak=MATCH_TIEBREAK):
    """Hungarian-match predictions to GT.

    Returns (errs_detected, n_missed, n_gt, errs_all) where errs_all keeps the true error of
    EVERY source (missed ones included). RMS over `errs_detected` alone is conditional on a
    method's own detection subset -- a method that misses its hard sources reports a smaller RMS
    -- so `errs_all` is what may be compared across methods.
    """
    # ---- 1. Detection threshold and the all-pairs error matrix ----
    # The threshold is HALF the source separation, so an estimate can only be credited to the
    # source it is genuinely closer to -- it is impossible for one estimate to "detect" both.
    from scipy.optimize import linear_sum_assignment
    pred = np.atleast_1d(pred_deg).astype(float)
    gt = np.atleast_1d(gt_deg).astype(float)
    thr = detection_threshold(gt, cap_deg)
    C = np.abs(gt[:, None] - pred[None, :])
    if C.shape[1] == 0:                                   # no estimate at all: the same gross-error sentinel
        return [], len(gt), len(gt), [UNMATCHED_ERR_DEG] * len(gt)   # as a source left unmatched below
    # ---- 2. Optimal one-to-one assignment ----
    # Hungarian rather than nearest-neighbour: greedy matching lets a single good estimate be
    # claimed by two ground-truth sources, which would hide a miss. One-to-one makes that
    # impossible, so a method that reports one source twice is scored as missing the other.
    # The cost is CAPPED at cap_deg (= GOSPA's c), which is the assignment GOSPA minimizes over.
    # The raw |d| it replaced always pairs in sorted order on a line, so one wild estimate beyond
    # the far truth stole the near estimate from the source it had located: truths {0, 15},
    # estimates {14.5, 60} scored two misses (GOSPA 14.14, MAP 0) instead of one (10.01, 47.5).
    ri, ci = linear_sum_assignment(np.minimum(C, cap_deg) ** p + tiebreak * C)
    errs_all = np.full(len(gt), np.nan)
    errs_all[ri] = C[ri, ci]
    errs_all = np.where(np.isnan(errs_all), UNMATCHED_ERR_DEG, errs_all)      # unmatched GT = gross error
    # ---- 3. Split into detected and missed ----
    # Both are returned because RMS over DETECTED sources alone is conditional on each method's own
    # detection subset: a method that misses its hard scenes reports a flatteringly small RMS. The
    # tables therefore always show RMS alongside MD%, and errs_all is what is comparable across
    # methods regardless of how many sources each one found.
    det = errs_all <= thr
    return errs_all[det].tolist(), int((~det).sum()), len(gt), errs_all.tolist()


HOF_TH_MD_DEG = 10.0             # Hof sAlg.thMD_deg: a DF within this of a truth is a detection


def hof_score_scene(pred_deg, gt_deg, th_md_deg=HOF_TH_MD_DEG):
    """Hof cArray's own per-experiment score, so the bench prints what Excel_core_wrapper("DOA") prints.

    Ports Calc_MD_FA (greedy: the closest remaining estimate-truth pair is taken first, and is a
    detection when within th_md_deg), Calc_mean_abs_error_DOA (mean over detected truths of the
    distance to the NEAREST detected estimate) and DOA_serial's rule that an EMPTY estimate list
    skips the experiment (NaN everywhere: it counts as neither an error nor a miss).
    Returns (mae_deg, md, fa); mae_deg is NaN when nothing was detected.
    """
    pred = np.atleast_1d(pred_deg).astype(float)
    pred = pred[np.isfinite(pred)]
    gt = np.atleast_1d(gt_deg).astype(float)
    if pred.size == 0:
        return np.nan, np.nan, np.nan
    err = np.abs(gt[:, None] - pred[None, :])
    dtct = np.full(len(gt), np.nan)
    while np.isfinite(err).any():
        j, i = np.unravel_index(np.nanargmin(err.T), err.T.shape)    # MATLAB min(E(:)): column-major ties
        if err[i, j] <= th_md_deg:
            dtct[i] = pred[j]
        err[i, :] = np.nan
        err[:, j] = np.nan
    n_dtct = int(np.isfinite(dtct).sum())
    assigned = np.where(np.isfinite(dtct), gt, np.nan)
    with np.errstate(invalid="ignore"):
        d = np.abs(dtct[None, :] - assigned[:, None])                # [truth, detection]
        nearest = np.nanmin(np.where(np.isfinite(d), d, np.inf), axis=1)
    nearest = nearest[np.isfinite(nearest)]
    mae = float(np.mean(nearest)) if nearest.size else np.nan
    return mae, 1.0 - n_dtct / len(gt), (len(pred) - n_dtct) / len(pred)
