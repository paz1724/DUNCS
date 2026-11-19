"""
DU-MFOCUSS: Deep-Unfolded Multiple-measurement FOCUSS for DoA estimation.

Unrolls the M-FOCUSS sparse-recovery iteration (Cotter et al., IEEE T-SP 2005)
into a fixed number of layers over an overcomplete angle-grid steering
dictionary, and learns the per-layer regularization weight (lambda_k) and the
lp-diversity exponent (p_k) end-to-end with the RMSPE criterion. The steering
dictionary is built from the system model's manifold (the recorded ULA3
manifold when an antenna pattern is loaded, the analytic ULA otherwise), so the
estimation manifold always matches the data-generation manifold.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models_pack.parent_model import ParentModel
from src.system_model import SystemModel
from src.metrics.criterions import set_criterions
from src.utils import device, estimate_snr_db
from src.models_pack.mfocuss import _unit_norm_cols


class DUMFOCUSS(ParentModel):
    """Deep-unfolded M-FOCUSS network with learned per-layer lambda and p."""

    def __init__(self, system_model: SystemModel, num_iterations: int = 10,
                 grid_size: int = 121, criterion: str = "rmspe",
                 grid_range_deg: float = None,
                 learn_calibration: bool = False,   # trainable N×N dictionary calibration C (init=I,
                 cal_reg_weight: float = 1e-3,       # so reduce-to-MFOCUSS holds); ||C-I||_F^2 kept small
                 angle_dependent_reg: bool = False,  # per-layer sparsity exponent p as a smooth learned
                 ang_n_basis: int = 8,               # function of grid ANGLE (cosine basis, init flat ->
                 ang_p_scale: float = 0.5,           # reduce-to-MFOCUSS); aimed at close-pair regions
                 ang_reg_weight: float = 1e-2,       # ||_ang_p||^2 penalty (stabilizes the profile)
                 lam_multi_scale: float = 0.02,    # FIXED pair lambda scale; used when pair_lam_kappa is None
                 pair_subspace: bool = True,       # M>=2: unfold on the data's M-dim signal subspace
                 pair_lam_kappa: float = 1.5,      # M>=2: lambda scale = kappa * estimated noise power
                 snr_feat_center: float = 18.0,  # centre/scale for the estimated-SNR hypernetwork
                 snr_feat_scale: float = 12.0,   # feature; U(6,30) dB maps to about [-1, 1]
                 p_min_multi: float = 0.75,   # lp-diversity FLOOR for M>=2. MFOCUSS uses 0.6; DU
                                              # wants a little more. Swept at INIT over 120 seeds
                                              # per cell, RMS_all/MD%, against MFOCUSS:
                                              #        reuse15   reuse25    mp15      mp25
                                              #  MF    24.0/49   21.1/42   20.9/40   20.6/46
                                              #  0.60  13.3/38   13.3/34   18.9/56   17.0/54
                                              #  0.75  15.4/36   14.0/32   15.5/35   13.6/39
                                              #  0.90  14.2/38   16.0/34   15.0/41   14.8/45
                                              #  1.00                      52.8/82   52.6/85
                                              # 0.75 beats MFOCUSS on BOTH metrics in all four,
                                              # and sits mid-plateau: 0.70-0.85 all work, while
                                              # 1.0 collapses. Picking 0.8 would have been one
                                              # step from that cliff.
                                              # p -> 0 drives the reweighting toward L0, which is
                                              # right for ONE source and wrong for a pair: at these
                                              # sub-Rayleigh separations the dictionary is nearly
                                              # collinear, so committing hard to one atom collapses
                                              # the pair. MFOCUSS took this floor in fa00e88 and
                                              # DU did not inherit it, which is why DU lost to the
                                              # method it unfolds -- measurably so AT INIT, before
                                              # any training: multipath-15 MD 74% for DU at init
                                              # against 45% for MFOCUSS on the same 150 scenes.
                 peak_lim_deg: float = None,
                 normalize_dict: bool = True,   # unit-norm atoms; see mfocuss._unit_norm_cols
                 use_mcp: bool = False,         # MCP de-bias term. OFF by default: the reweight
                                                # w *= (1 + m_k*rn) BOOSTS already-strong atoms (positive
                                                # feedback). Measured at 150 MHz it collapses the spectrum
                                                # onto a GRID-EDGE atom on ~3% of single-source scenes
                                                # (GT 62 deg -> pinned at the +70 deg edge), taking single
                                                # RMS 0.41 -> 1.37 while the MEDIAN is unchanged. Disabling
                                                # it improved DU on EVERY scenario.
                 eval_parabolic: bool = True,   # EVAL readout: hard peak + parabolic sub-grid refinement
                                                # instead of the wide training soft-argmax window.
                 snapshot_normalized_reweight: bool = True,   # T-invariant reweight (see below)
                 reweight_ref_snapshots: int = 1,   # DU LEARNS lambda per layer, so it needs no calibration
                                                   # anchor: ref=1 is the pure RMS-over-snapshots reweight
                                                   # (fully T-invariant) and is the convention these weights
                                                   # were trained under. Classical MFOCUSS uses ref=8 instead,
                                                   # because its FIXED lambda was calibrated at T=8 and the
                                                   # rescaling would otherwise over-regularize and merge pairs
                                                   # (measured: multipath MD 33% -> 75%).
                 fine_cols_per_180deg: int = 901,
                 p_init_floor: float = 0.01,
                 p_init_amp: float = 0.98,
                 p_init_decay: float = 0.27,
                 p_init_clamp_eps: float = 1e-3,
                 lam_init: float = 0.99,
                 lam_eps: float = 1e-5,
                 mcp_raw_init: float = -3.0,
                 temp_raw_init: float = -3.0,
                 temp_eps: float = 1e-3,
                 train_temp_floor: float = 0.3,
                 spectrum_loss_weight: float = 0.5,
                 spectrum_loss_sigma_deg: float = 1.0,
                 conv_kernel_halfwidth_deg: float = 4.0,
                 conv_kernel_min_cols: int = 2,
                 bce_clamp_eps: float = 1e-6,
                 ls_init_reg: float = 1e-6,
                 rms_clamp_eps: float = 1e-12,
                 reweight_floor: float = 1e-12,
                 rn_eps: float = 1e-9,
                 spectrum_norm_eps: float = 1e-9,
                 hyper_norm_eps: float = 1e-30,
                 hyper_log_eps: float = 1e-12,
                 pick_half_frac: float = 0.025,
                 pick_supp_frac: float = 0.03,
                 pick_min_cols: int = 1,
                 extend_p_decay: float = 0.2,
                 extend_p_target: float = 0.01,
                 refine_win_deg: float = 2.0,
                 eval_chunk: int = 256,
                 count_peak_thr: float = 0.5):
        """Initializes the DU-MFOCUSS model.

        Args:
            system_model (SystemModel): Array geometry and signal parameters.
            num_iterations (int): Number of unrolled M-FOCUSS layers (K).
            grid_size (int): Number of angle-grid columns in the steering dictionary.
            criterion (str): Training criterion name (e.g. "rmspe").
            grid_range_deg (float | [lo, hi]): If given, build the steering dictionary
                over this azimuth range instead of the system doa_range. A scalar v means
                the symmetric [-v, +v]; a 2-sequence gives an explicit [lo, hi] (e.g.
                [-180, 180] for full-azimuth recovery, matching classical MFOCUSS). A grid
                WIDER than the data cone keeps front-cone close pairs away from the grid
                boundary (cleaner recovery) and lets endfire / back-hemisphere sources be
                represented. The recorded ULA3 manifold's front/back asymmetry makes the
                full-azimuth dictionary well-posed (an ideal Vandermonde ULA could not).

        The remaining keyword args are hoisted numeric tunables / thresholds /
        epsilons; their defaults reproduce the historical hard-coded values
        exactly (see the constants block below for what each one controls).
        """
        super().__init__(system_model, criterion)
        self.criterion = set_criterions(criterion.lower())[0]
        self.num_iter = num_iterations
        self.grid_size = grid_size
        self.M = system_model.params.M

        # ---- Hoisted tunables / schedule constants / epsilons (defaults == historical literals) ----
        self.snr_feat_center = float(snr_feat_center)
        self.snr_feat_scale = float(snr_feat_scale)
        self.p_min_multi = float(p_min_multi)  # lp floor for >=2 sources (see forward)
        self.pair_subspace = bool(pair_subspace)   # same pair front-end as classical MFOCUSS (_spectrum,
        self.pair_lam_kappa = pair_lam_kappa       # steps 1a/1b), so DU at init still reduces to it
        self.lam_multi_scale = lam_multi_scale  # scale the learned lambda down for >=2 sources; 0.02 (sharper than
                                                # MFOCUSS's 0.05) selected on the real train split and better on
                                                # synthetic too (synth reuse 10->5%, multipath 16->9%, real 9->2% MD)
        # Peak-search limit (deg): suppress spurious spectral peaks in the grid-edge columns beyond the
        # trained/valid azimuth range. On real data the DataSim-trained (front-cone) unfolding leaks energy
        # into the untrained |theta|>~82 edge columns -> the greedy argmax lands there (44% of samples at
        # |a|>=88). Masking |theta|>peak_lim_deg before peak-picking recovers the true interior peak (44->8% MD).
        self.peak_lim_deg = peak_lim_deg
        self.eval_parabolic = eval_parabolic
        self.use_mcp = use_mcp
        self.snapshot_normalized_reweight = snapshot_normalized_reweight
        self.reweight_ref_snapshots = int(reweight_ref_snapshots)
        self.fine_cols_per_180deg = fine_cols_per_180deg    # fine-grid density (columns per 180 deg span)
        self.p_init_floor = p_init_floor                    # p-schedule init: floor + amp * exp(-decay * k)
        self.p_init_amp = p_init_amp
        self.p_init_decay = p_init_decay
        self.p_init_clamp_eps = p_init_clamp_eps            # clamp p_sched to [eps, 2 - eps]
        self.lam_init = lam_init                            # lambda init (matches Hof MFOCUSS lambda = 0.99)
        self.lam_eps = lam_eps                              # softplus offset: lambda_k = softplus(raw) + eps
        self.mcp_raw_init = mcp_raw_init                    # raw MCP init -> softplus ~ 0 (plain FOCUSS at init)
        self.temp_raw_init = temp_raw_init                  # raw readout temp init -> softplus(-3)+eps ~ 0.05
        self.temp_eps = temp_eps                            # readout temp = softplus(raw) + eps
        self.train_temp_floor = train_temp_floor            # train-time readout temperature floor
        self.spectrum_loss_weight = spectrum_loss_weight    # dense heat-map aux loss weight (see training_step)
        self.spectrum_loss_sigma_deg = spectrum_loss_sigma_deg  # Gaussian heat-map target sigma (deg)
        self.conv_kernel_halfwidth_deg = conv_kernel_halfwidth_deg  # "conv" aux-loss kernel half-width (deg)
        self.conv_kernel_min_cols = conv_kernel_min_cols    # "conv" kernel minimum half-width (columns)
        self.bce_clamp_eps = bce_clamp_eps                  # BCE input clamp to [eps, 1 - eps]
        self.ls_init_reg = ls_init_reg                      # least-squares init regularization (A A^H + reg I)
        self.rms_clamp_eps = rms_clamp_eps                  # RMS normalization clamp floor
        self.reweight_floor = reweight_floor                # FOCUSS reweight row-norm floor (matches MFOCUSS)
        self.rn_eps = rn_eps                                # MCP relative-magnitude normalization epsilon
        self.spectrum_norm_eps = spectrum_norm_eps          # spectrum max-normalization epsilon
        self.hyper_norm_eps = hyper_norm_eps                # hyper-feature norm-ratio denominator epsilon
        self.hyper_log_eps = hyper_log_eps                  # hyper-feature log10 argument epsilon
        self.pick_half_frac = pick_half_frac                # soft-argmax window half-width (fraction of G)
        self.pick_supp_frac = pick_supp_frac                # greedy peak suppression radius (fraction of G)
        self.pick_min_cols = pick_min_cols                  # minimum window/refine half-width (columns)
        self.extend_p_decay = extend_p_decay                # extension-tail Hof p-anneal decay rate
        self.extend_p_target = extend_p_target              # extension-tail p-anneal target
        self.refine_win_deg = refine_win_deg                # fine-grid local refine window (+/- deg)
        self.eval_chunk = eval_chunk                        # fine-grid pass chunk size (memory bound)
        self.count_peak_thr = count_peak_thr                # source-count local-max significance threshold

        self._lam_scale = 1.0

        # Overcomplete steering dictionary on the (recorded or analytic) manifold.
        # Source-adaptive grid: a COARSE grid (grid_size) for >=2 sources -- broader peaks
        # detect both close sources (a fine grid over-sparsifies and drops the weaker one),
        # and a FINE grid (grid_size_fine) for a single source -- sub-grid precision. The
        # learned per-layer lambda/p are grid-independent, so the same schedule drives both.
        if grid_range_deg is None:
            lo, hi = system_model.params.doa_range
        elif np.isscalar(grid_range_deg):
            lo, hi = -float(grid_range_deg), float(grid_range_deg)
        else:
            lo, hi = float(grid_range_deg[0]), float(grid_range_deg[1])
        grid_rad = np.deg2rad(np.linspace(lo, hi, grid_size))
        A = np.asarray(system_model.steering_vec(grid_rad))      # (N, G) coarse
        self.register_buffer("grid", torch.as_tensor(grid_rad, dtype=torch.float64))
        self.register_buffer("A", _unit_norm_cols(torch.as_tensor(A, dtype=torch.complex128),
                                                  normalize_dict))
        # Fine (single-source) grid: preserve angular density (~0.2 deg/col at the ±90 default)
        # across whatever range was requested, so full-azimuth grids stay well-resolved.
        self.grid_size_fine = max(int(grid_size), int(round(self.fine_cols_per_180deg * abs(hi - lo) / 180.0)))
        grid_rad_f = np.deg2rad(np.linspace(lo, hi, self.grid_size_fine))
        Af = np.asarray(system_model.steering_vec(grid_rad_f))   # (N, Gf) fine (single-source precision)
        self.register_buffer("grid_fine", torch.as_tensor(grid_rad_f, dtype=torch.float64))
        self.register_buffer("A_fine", _unit_norm_cols(torch.as_tensor(Af, dtype=torch.complex128),
                                                       normalize_dict))
        self._A_use = None          # active dictionary/grid (set per-forward by source count)
        self._grid_use = None
        self._p_floor_use = 0.0                # set per call in forward()
        self._src_use = 1                      # source count for the SNR feature; set in forward()

        # Learned per-layer parameters (reparameterized to valid ranges):
        #   lambda_k = softplus(raw_lambda_k) + eps  > 0   (regularization)
        #   p_k      = 2 * sigmoid(raw_p_k) in (0, 2)       (lp diversity)
        # Initialized to reproduce classical MFOCUSS (Hof annealing), INCLUDING its
        # source-adaptive lp floor (p_min_multi): lambda_k = 0.99
        # (constant) and p_k annealed 0.99 -> ~0.1 across the K layers. With the RMS
        # normalization + least-squares init in get_learned_covariance, untrained
        # DU-MFOCUSS *is* MFOCUSS (a strict special case: DU with a fixed schedule),
        # so end-to-end training can only improve on the classical baseline.
        ks = torch.arange(num_iterations, dtype=torch.float32)
        p_sched = (self.p_init_floor + self.p_init_amp * torch.exp(-self.p_init_decay * ks)
                   ).clamp(self.p_init_clamp_eps, 2.0 - self.p_init_clamp_eps)    # 0.99 -> ~0.1
        raw_p0 = torch.log((p_sched / 2.0) / (1.0 - p_sched / 2.0))               # invert 2*sigmoid
        lam0 = float(np.log(np.exp(self.lam_init) - 1.0))                         # invert softplus -> lambda~=0.99
        self._raw_lambda = nn.Parameter(torch.full((num_iterations,), lam0))
        self._raw_p = nn.Parameter(raw_p0)
        # MCP (minimax concave penalty) per-layer de-bias strength m_k = softplus(raw_mcp_k) >= 0.
        # The MCP term reduces FOCUSS's over-shrinkage of already-strong atoms by boosting their
        # reweight in proportion to the PREVIOUS iterate's relative magnitude (see the loop below).
        # Initialized at raw=-3 -> m_k ~= 0.05 (a <=5% de-bias at init): near-exact reduce-to-MFOCUSS,
        # but with a LIVE gradient (softplus'(-3)~0.05; the earlier -16 init had softplus'~1e-7 -> the
        # MCP was permanently frozen at 1e-7 and training could never wake it).
        self._raw_mcp = nn.Parameter(torch.full((num_iterations,), self.mcp_raw_init))
        # INPUT-ADAPTIVE hyper-parameters: per-layer corrections to (raw_lambda_k, raw_p_k, raw_mcp_k)
        # computed from the PREVIOUS iterate's state — [log residual ratio, row-sparsity ratio].
        # Zero-initialized: at init the corrections are exactly 0, so the reduce-to-MFOCUSS
        # equivalence is preserved; training learns data-dependent schedules (incl. the MCP) on top.
        # Three inputs now: residual ratio, row-sparsity, and the ESTIMATED SNR (see forward).
        # Still zero-initialized, so delta = 0 at init and the model stays bit-identical to
        # classical MFOCUSS -- adding the feature cannot break the containment property.
        self._hyper = nn.ModuleList([nn.Linear(3, 3) for _ in range(num_iterations)])
        for lin in self._hyper:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.adaptive_hyper = True
        # Readout temperature for the differentiable local soft-argmax peak picker
        # (init softplus(-3)+1e-3 ~= 0.05, matching the MFOCUSS peak picker).
        self._raw_temp = nn.Parameter(torch.tensor(self.temp_raw_init))
        self.spectrum_loss_mode = "bce"     # "bce" = Gaussian heat-map BCE; "conv" = convolutional
                                            # window matching: smooth BOTH spectrum and GT spikes with a
                                            # triangular kernel and L2-match — an angle offset between
                                            # peaks becomes an INTEGRAL of power difference (kernel
                                            # overlap), giving wide-basin, fully derivable gradients
        self._last_spectrum = None
        # Learnable dictionary calibration: A_cal = C @ A with C = _cal_re + j*_cal_im, init C = I_N.
        # Registered ONLY when enabled, so the default model's state_dict is byte-identical (old
        # weights strict-load). At init C = I -> A unchanged -> reduce-to-MFOCUSS preserved; a trained
        # C corrects the effective dictionary geometry (the trainable analog of DU-MFOCUSS-cal).
        self.learn_calibration = bool(learn_calibration)
        self.cal_reg_weight = cal_reg_weight
        if self.learn_calibration:
            self._cal_re = nn.Parameter(torch.eye(system_model.params.N))
            self._cal_im = nn.Parameter(torch.zeros(system_model.params.N, system_model.params.N))
        # Angle-dependent sparsity: p_eff(theta) = p_k + ang_p_scale * (coeffs_k . cos-basis(theta)),
        # a SMOOTH per-layer profile over grid angle (few coefficients -> generalizes; init 0 -> flat
        # -> reduce-to-MFOCUSS preserved). Lets the FOCUSS diversity vary by angular region.
        self.angle_dependent_reg = bool(angle_dependent_reg)
        self.ang_n_basis = int(ang_n_basis)
        self.ang_p_scale = ang_p_scale
        self.ang_reg_weight = ang_reg_weight
        if self.angle_dependent_reg:
            self._ang_p = nn.Parameter(torch.zeros(num_iterations, self.ang_n_basis))

    def get_model_params(self):
        """Returns a short string summarizing the model's hyper-parameters.

        Returns:
            str: String of the form "K=<num_iter>_grid=<grid_size>".
        """
        return f"K={self.num_iter}_grid={self.grid_size}"

    def get_learned_covariance(self, x: torch.Tensor) -> torch.Tensor:
        """Runs the unrolled M-FOCUSS layers and returns the recovered spectrum.

        Args:
            x (torch.Tensor): Input snapshots, shape [B, N, T].

        Returns:
            torch.Tensor: Normalized angular power spectrum, shape [B, G].
        """
        Y = x.to(torch.complex128)                                # [B, N, T]
        # Estimated SNR for the hypernetwork feature, computed on THIS call's snapshots. It has to
        # be derived here rather than once in forward(): the fine-grid pass calls this in
        # eval_chunk slices, so a batch-sized vector would not line up with the chunk-sized
        # residual and sparsity features. Computed once per call, not once per layer.
        snr_feat = ((estimate_snr_db(x, getattr(self, '_src_use', 1)).to(x.device)
                     - self.snr_feat_center) / self.snr_feat_scale).to(torch.float64)   # [B]
        A = self._A_use if self._A_use is not None else self.A    # [N, G] source-adaptive
        if getattr(self, "learn_calibration", False):
            C = (self._cal_re + 1j * self._cal_im).to(A.dtype).to(A.device)   # [N,N], init I
            A = C @ A                                                          # calibrated dictionary
        B = Y.shape[0]
        eye = torch.eye(A.shape[0], dtype=torch.complex128, device=Y.device)

        # ---- 1. Scale-normalize the input ----
        # RMS-normalize the input (match MFOCUSS): brings the signal to RMS=1 so the
        # learned regularization lambda operates at a signal-scale-independent point.
        rms = torch.sqrt(torch.mean(Y.abs() ** 2, dim=(1, 2), keepdim=True)).clamp_min(self.rms_clamp_eps)
        Y = Y / rms.to(torch.complex128)

        # ---- 1b. Pair front-end: the SAME steps as classical MFOCUSS._spectrum 1a/1b ----
        # Noise-adaptive lambda and signal-subspace reduction, in the same order, so DU at init still
        # reduces exactly to MFOCUSS. The noise estimate is divided by lam_init because the learned
        # per-layer factor starts AT lam_init: at init lambda = kappa * sigma2_hat, as in MFOCUSS.
        lam_scale = self._lam_scale
        src_use = int(getattr(self, "_src_use", 1))
        if src_use >= 2 and (self.pair_lam_kappa is not None or self.pair_subspace):
            if self.pair_lam_kappa is not None:
                Rh = torch.einsum("bnt,bmt->bnm", Y, Y.conj()) / Y.shape[2]
                s2 = torch.linalg.eigvalsh(Rh)[:, : Rh.shape[1] - src_use].mean(dim=1)
                lam_scale = self.pair_lam_kappa * s2 / self.lam_init                       # [B]
            if self.pair_subspace:
                Vh = torch.linalg.svd(Y, full_matrices=False)[2]
                Y = Y @ Vh[:, :src_use, :].conj().transpose(1, 2)                          # [B, N, M]
                Y = Y / torch.sqrt(torch.mean(Y.abs() ** 2, dim=(1, 2), keepdim=True)).clamp_min(self.rms_clamp_eps)

        # ---- 2. Minimum-norm least-squares start ----
        # Least-squares (min-norm) initialization: s0 = A^H (A A^H)^-1 Y (match MFOCUSS).
        AAh = A @ A.conj().t()
        s = torch.einsum("gn,bnt->bgt", A.conj().t(),
                         torch.linalg.solve(AAh + self.ls_init_reg * eye, Y))  # [B, G, T]

        # ---- 3. Optional angle-dependent p basis, and the iteration budget ----
        # Iteration budget parity with classical MFOCUSS (K=100): after the K learned layers,
        # optionally continue iterating with the LAST layer's learned (lambda, p, mcp), annealing p
        # down the same Hof tail (p -> 0.01). At init this reduces DU to MFOCUSS-(K+extend) — the
        # deployed MFOCUSS budget — so the learned model can only add on top, never lag on budget.
        use_ang = getattr(self, "angle_dependent_reg", False) and getattr(self, "_ang_gate", True)
        if use_ang:
            g_use = (self._grid_use if self._grid_use is not None else self.grid).to(Y.device)   # [G] rad
            g_norm = (g_use - g_use.amin()) / (g_use.amax() - g_use.amin() + self.rn_eps)         # [0,1]
            js = torch.arange(self.ang_n_basis, device=Y.device, dtype=torch.float64)
            ang_basis = torch.cos(np.pi * js[None, :] * g_norm[:, None])                          # [G, n_basis]
        extend = int(getattr(self, "extend_iters", 0))
        total_iters = self.num_iter + extend
        # ---- 4. The unrolled layers ----
        # This is the deep-unfolding core. Each pass k is one FOCUSS iteration, but its
        # (lambda_k, p_k, m_k) are LEARNED parameters rather than a fixed schedule -- that is the
        # entire difference from classical MFOCUSS, which runs the identical arithmetic with a
        # hand-set anneal. Every operation below stays differentiable so the DoA loss can reach
        # them through the readout.
        for k in range(total_iters):
            # 4a. Current row energy per grid angle (the FOCUSS state).
            kk = min(k, self.num_iter - 1)                        # extension reuses the last layer
            row_norm = torch.linalg.norm(s, dim=2)                # [B, G] real
            if getattr(self, 'snapshot_normalized_reweight', True):
                # Same T-scaling defect as classical MFOCUSS: ||.||_2 over snapshots grows as
                # sqrt(T) while lambda is fixed, so the regularizer vanishes relatively as T grows
                # (MFOCUSS measured 1.05x CRLB at T=8 but 13.8x/38x/41x at T=16/32/64).
                # RMS-over-snapshots makes the reweight T-invariant; T=8 behaviour is unchanged.
                row_norm = row_norm * np.sqrt(self.reweight_ref_snapshots / s.shape[2])

            # 4b. This layer's hyperparameters: either the plain learned per-layer values, or
            # those corrected by a small map of the current iterate's state (adaptive_hyper).
            if getattr(self, "adaptive_hyper", False):
                # Input-adaptive (lambda_k, p_k): correct the learned per-layer schedule by a
                # zero-initialized linear map of the PREVIOUS iterate's state. Features:
                #   f1 = log10(||Y - A s||_F / ||Y||_F)   residual ratio (fit quality)
                #   f2 = (||rn||_1/||rn||_2)/sqrt(G)      row-sparsity ratio in (0, 1]
                resid = Y - torch.einsum("ng,bgt->bnt", A, s)
                f1 = torch.log10(torch.linalg.norm(resid.reshape(B, -1), dim=1) /
                                 (torch.linalg.norm(Y.reshape(B, -1), dim=1) + self.hyper_norm_eps) + self.hyper_log_eps)
                f2 = (row_norm.sum(dim=1) / (torch.linalg.norm(row_norm, dim=1) + self.hyper_norm_eps)) / np.sqrt(A.shape[1])
                # f3 = estimated per-source SNR, scaled to O(1) so it cannot dominate the other
                # two features. The scene SNR is drawn U(6,30) dB, so (snr - 18) / 12 lands in
                # roughly [-1, 1]. Estimated from the snapshots, never the true value.
                f3 = snr_feat
                feat = torch.stack([f1, f2, f3], dim=1).to(torch.float32)                 # [B, 3]
                delta = self._hyper[kk](feat).to(torch.float64)                           # [B, 3]
                p_k = (2.0 * torch.sigmoid(self._raw_p[kk] + delta[:, 1])).unsqueeze(1)   # [B, 1]
                p_k = p_k.clamp_min(self._p_floor_use)        # source-adaptive lp floor
                lam_k = (F.softplus(self._raw_lambda[kk] + delta[:, 0]) + self.lam_eps) * lam_scale   # [B]
                m_k = F.softplus(self._raw_mcp[kk] + delta[:, 2]).unsqueeze(1)             # [B, 1] MCP de-bias
            else:
                p_k = (2.0 * torch.sigmoid(self._raw_p[kk])).clamp_min(self._p_floor_use)
                lam_k = (F.softplus(self._raw_lambda[kk]) + self.lam_eps) * lam_scale
                m_k = F.softplus(self._raw_mcp[kk])

            # 4c. Extension tail (k >= num_iter): keep iterating with the LAST learned layer while
            # annealing p down the classical Hof path, so DU gets the same iteration budget as the
            # deployed MFOCUSS and cannot win merely by running longer.
            if k >= self.num_iter:
                # Extension tail: continue the Hof p-anneal from the last layer's p. The TARGET is
                # source-adaptive, like the floor above -- the tail is 80 of the 100 iterations, so
                # annealing it to 0.01 for a pair silently undid the floor the learned layers had
                # just applied, and the pair collapsed anyway.
                target = max(self.extend_p_target, self._p_floor_use)
                decay = float(np.exp(-self.extend_p_decay * (k - self.num_iter + 1)))
                p_k = target + (p_k - target) * decay

            # FOCUSS reweight + learned MCP de-bias: the (1 + m_k*rn) factor boosts the reweight for
            # already-strong atoms (relative magnitude rn in [0,1] from the PREVIOUS iterate),
            # countering FOCUSS's over-shrinkage of large coefficients (the minimax-concave idea:
            # taper the penalty as a coefficient grows). m_k~0 at init -> factor ~1 -> classical FOCUSS.
            # 4d. Build the reweighting.
            rn = row_norm / (row_norm.amax(dim=1, keepdim=True) + self.rn_eps)   # [B, G] relative magnitude
            if use_ang:
                p_prof = (ang_basis @ self._ang_p[kk].to(torch.float64)).unsqueeze(0)    # [1, G], init 0
                p_g = (p_k + self.ang_p_scale * p_prof).clamp(1e-3, 2.0 - 1e-3)          # [B, G] angle-dependent p
            else:
                p_g = p_k
            if not getattr(self, "use_mcp", False):
                m_k = torch.zeros_like(m_k)      # MCP disabled -> plain FOCUSS reweighting
            w = (row_norm + self.reweight_floor) ** (1.0 - p_g / 2.0) * (1.0 + m_k * rn)   # floor matches MFOCUSS

            # 4e. Weighted regularized least squares, s = W (A W)^+ Y. Solved in the N x N sensor
            # space (N=5) rather than the G x G angle space -- same answer, far cheaper, and the
            # small solve is what keeps backprop through K layers affordable.
            AW = A.unsqueeze(0) * w.unsqueeze(1).to(torch.complex128)   # [B, N, G]
            gram = torch.einsum("bng,bmg->bnm", AW, AW.conj())    # [B, N, N]
            lam_b = lam_k if lam_k.dim() else lam_k.expand(B)     # per-sample lambda [B]
            reg = gram + lam_b.to(torch.complex128).view(-1, 1, 1) * eye   # [B, N, N]
            inv_Y = torch.linalg.solve(reg, Y)                    # [B, N, T]
            q = torch.einsum("bng,bnt->bgt", AW.conj(), inv_Y)    # [B, G, T]
            s = w.unsqueeze(2).to(torch.complex128) * q           # [B, G, T]

        # ---- 5. Collapse to an angular spectrum ----
        # Energy per grid angle across snapshots, peak-normalized. Cached because the training
        # auxiliary loss is computed on the spectrum itself, not only on the read-out angles.
        spectrum = torch.linalg.norm(s, dim=2)                    # [B, G] real power
        spectrum = spectrum / (spectrum.amax(dim=1, keepdim=True) + self.spectrum_norm_eps)
        self._last_spectrum = spectrum                            # for the training aux loss
        return spectrum

    def _soft_argmax(self, spectrum: torch.Tensor, source_number: int) -> torch.Tensor:
        """Differentiable peak picker: local soft-argmax around the top peaks.

        Args:
            spectrum (torch.Tensor): Normalized power spectrum, shape [B, G].
            source_number (int): Number of peaks (sources) to extract.

        Returns:
            torch.Tensor: Estimated angles in radians, shape [B, source_number].
        """
        # ---- 1. Window sizes and the LEARNED readout temperature ----
        # temp is a trained parameter: the network can decide how sharp its own peak readout is.
        # softplus keeps it positive without a hard constraint.
        B, G = spectrum.shape
        grid = self._grid_use if self._grid_use is not None else self.grid
        half = max(self.pick_min_cols, int(self.pick_half_frac * G))   # local soft-argmax window (~sub-min_gap)
        supp = max(half, int(self.pick_supp_frac * G))                 # suppression radius to separate sources
        temp = F.softplus(self._raw_temp) + self.temp_eps
        if self.training:
            # TRAIN-time temperature floor: at temp~0.05 the window softmax over the normalized
            # spectrum saturates (d(angle)/d(spectrum) ~ 0), so the RMSPE term supplied NO gradient
            # to (lambda_k, p_k, m_k). A 0.3 floor during training keeps the readout informative;
            # EVAL keeps the learned sharp temperature (readout accuracy unchanged).
            temp = torch.clamp(temp, min=self.train_temp_floor)
        # ---- 2. Locate the peaks (non-differentiable) ----
        grid_idx = torch.arange(G, device=spectrum.device)
        offsets = torch.arange(-half, half + 1, device=spectrum.device)
        # Greedy peak picking on a detached copy: take the argmax, suppress its
        # neighborhood, repeat — so the M peaks are distinct (topk alone could pick
        # adjacent cells of a single peak and miss a second source).
        work = spectrum.detach().clone()
        centers = []
        for _ in range(source_number):
            idx = work.argmax(dim=1)                                            # [B]
            centers.append(idx)
            mask = (grid_idx.unsqueeze(0) - idx.unsqueeze(1)).abs() <= supp      # [B, G]
            work = work.masked_fill(mask, float("-inf"))
        # ---- 3a. EVAL readout: hard peak + parabolic interpolation ----
        out = torch.zeros(B, source_number, dtype=torch.float64, device=spectrum.device)
        if (not self.training) and getattr(self, "eval_parabolic", True) and G >= 3:
            # EVAL readout: hard peak + 3-point parabolic sub-grid interpolation.
            # The training readout averages the spectrum over a +/-pick_half_frac*G window
            # (~+/-3.4 deg at G=901). That window is what makes the readout differentiable, but at
            # inference it drags the estimate whenever a secondary lobe falls inside it: measured on
            # single-source, DU matched MFOCUSS for 97% of scenes yet a 3.3% outlier tail (p99 6.7
            # deg) pushed RMS to 1.23 vs MFOCUSS 0.38. A hard peak plus the standard parabolic
            # refinement keeps sub-grid precision without averaging across neighbouring lobes.
            step = (grid[1] - grid[0]).to(torch.float64)
            for j, idx in enumerate(centers):
                c = idx.clamp(1, G - 2)
                y0 = torch.gather(spectrum, 1, (c - 1).unsqueeze(1)).squeeze(1).to(torch.float64)
                y1 = torch.gather(spectrum, 1, c.unsqueeze(1)).squeeze(1).to(torch.float64)
                y2 = torch.gather(spectrum, 1, (c + 1).unsqueeze(1)).squeeze(1).to(torch.float64)
                den = (y0 - 2.0 * y1 + y2)
                delta = torch.where(den.abs() > self.rn_eps, 0.5 * (y0 - y2) / den,
                                    torch.zeros_like(den))
                delta = delta.clamp(-1.0, 1.0)            # a valid interior peak lies within one cell
                out[:, j] = grid[c].to(torch.float64) + delta * step
            return out
        # ---- 3b. TRAIN readout: local soft-argmax ----
        # The gradient path. WHICH cell is the peak is a discrete choice with no gradient, so the
        # angle is instead a softmax-weighted average of the angles in a window around it: that is
        # differentiable in the spectrum values, which is how the loss reaches the unrolled
        # (lambda_k, p_k, m_k) parameters at all.
        for j, idx in enumerate(centers):
            win = (idx.unsqueeze(1) + offsets).clamp(0, G - 1)                   # [B, W]
            vals = torch.gather(spectrum, 1, win)                               # [B, W]
            angles_win = grid[win]                                              # [B, W]
            weights = torch.softmax(vals / temp, dim=1)
            out[:, j] = (weights * angles_win).sum(dim=1)
        return out

    def _estimate_count(self, spectrum: torch.Tensor) -> torch.Tensor:
        """Estimates the source count from the number of significant spectral peaks.

        Args:
            spectrum (torch.Tensor): Normalized power spectrum, shape [B, G].

        Returns:
            torch.Tensor: Estimated source count per sample, shape [B] (>= 1).
        """
        center = spectrum[:, 1:-1]
        left = spectrum[:, :-2]
        right = spectrum[:, 2:]
        peaks = (center > left) & (center >= right) & (center > self.count_peak_thr)
        return peaks.sum(dim=1).clamp(min=1).float()

    def forward(self, x: torch.Tensor, sources_num: int = None, phase: str = "train"):
        """Recovers the sparse spectrum and reads out the DoAs.

        Args:
            x (torch.Tensor): Input snapshots, shape [B, N, T].
            sources_num (int): Number of sources to estimate.
            phase (str): Unused; kept for interface compatibility.

        Returns:
            tuple: (doa_prediction [B, M], source_estimation [B], None).
        """
        src = int(sources_num) if sources_num is not None else self.M
        # Source-adaptive regularization: lower lambda for >=2 sources sharpens the spectrum so close
        # sources resolve (the learned single-source lambda over-smooths and merges them).
        self._lam_scale = 1.0 if src <= 1 else self.lam_multi_scale
        # Same split for the lp floor: L0-ward for one source, held off zero for a pair.
        self._p_floor_use = 0.0 if src <= 1 else self.p_min_multi
        self._src_use = src                    # read by get_learned_covariance for the SNR feature
        # Source-adaptive grid: FINE dictionary for a single source (sub-grid precision), COARSE for
        # >=2 sources (broader peaks detect both close sources; the fine grid over-sparsifies -> misses one).
        single = src <= 1
        self._ang_gate = not single    # angle-dependent p ON for >=2 sources only (no single-source bias)
        self._A_use = self.A_fine if single else self.A
        self._grid_use = self.grid_fine if single else self.grid
        spectrum = self.get_learned_covariance(x)
        if self.peak_lim_deg is not None:
            edge = (self._grid_use.abs() > np.deg2rad(self.peak_lim_deg)).unsqueeze(0)  # [1, G] grid-edge columns
            spectrum = spectrum.masked_fill(edge, 0.0)                                  # suppress spurious edge peaks
        self.last_spectrum, self.last_grid = spectrum, self._grid_use   # the DETECTION spectrum, for inspection
        doa_prediction = self._soft_argmax(spectrum, src)
        source_estimation = self._estimate_count(spectrum)
        if not single and getattr(self, "refine_pairs", True):
            # Coarse-detect -> FINE-refine: multi-source angles were read off the COARSE grid
            # (broad peaks, ~0.5 deg/col) -> quantization + peak-shape bias dominate the pair RMS.
            # Re-run the recovery on the FINE dictionary and take a local soft-argmax within a
            # small window around each coarse peak (detection unchanged; accuracy improves).
            self._A_use = self.A_fine
            self._grid_use = self.grid_fine
            spec_f = torch.cat([self.get_learned_covariance(x[i:i + self.eval_chunk])   # chunked: fine-grid pass
                                for i in range(0, x.shape[0], self.eval_chunk)])        # OOMs on 4 GB at B=3000
            # get_learned_covariance() caches _last_spectrum per CALL, so after a chunked loop it
            # holds only the FINAL chunk. training_step's dense spectrum auxiliary loss reads that
            # cache, so whenever the batch exceeded eval_chunk the aux loss was computed on a
            # fraction of the batch and silently mismatched the targets. Restore the full-batch
            # spectrum here. (Latent while eval_chunk=256 > batch=128 made the loop a single pass;
            # it surfaced as a 32-vs-128 shape error the moment eval_chunk was lowered.)
            self._last_spectrum = spec_f
            doa_prediction = self._refine_local(spec_f, doa_prediction)
        return doa_prediction, source_estimation, None

    def _refine_local(self, spec_f: torch.Tensor, doa: torch.Tensor, win_deg: float = None) -> torch.Tensor:
        """Local soft-argmax on the FINE grid within +/-win_deg of each detected angle.

        Gather-based window (like _soft_argmax) — NOT a -inf-masked softmax over the full
        grid: the CUDA float64 softmax kernel returns wrong normalization when ~99% of a
        row is -inf (weights summed to exact 1/2 or 1/3 on healthy inputs).
        """
        win_deg = self.refine_win_deg if win_deg is None else win_deg
        temp = F.softplus(self._raw_temp) + self.temp_eps
        if self.training:
            # TRAIN-time temperature floor: at temp~0.05 the window softmax over the normalized
            # spectrum saturates (d(angle)/d(spectrum) ~ 0), so the RMSPE term supplied NO gradient
            # to (lambda_k, p_k, m_k). A 0.3 floor during training keeps the readout informative;
            # EVAL keeps the learned sharp temperature (readout accuracy unchanged).
            temp = torch.clamp(temp, min=self.train_temp_floor)
        grid = self.grid_fine                                                     # [Gf]
        Gf = grid.numel()
        step = float(grid[1] - grid[0])
        K = max(self.pick_min_cols, int(round(np.deg2rad(win_deg) / step)))
        offsets = torch.arange(-K, K + 1, device=spec_f.device)
        out = doa.clone()
        eval_par = (not self.training) and getattr(self, "eval_parabolic", True) and Gf >= 3
        for j in range(doa.shape[1]):
            idx = torch.argmin((grid[None, :] - doa[:, j:j + 1]).abs(), dim=1)    # [B] nearest fine col
            win = (idx.unsqueeze(1) + offsets).clamp(0, Gf - 1)                   # [B, W]
            vals = torch.gather(spec_f, 1, win)                                   # [B, W]
            if eval_par:
                # EVAL: take the LOCAL PEAK inside the window, then parabolic sub-grid refinement
                # (same rationale as _soft_argmax: no averaging across a neighbouring lobe).
                c = torch.gather(win, 1, vals.argmax(dim=1, keepdim=True)).squeeze(1).clamp(1, Gf - 2)
                y0 = torch.gather(spec_f, 1, (c - 1).unsqueeze(1)).squeeze(1).to(torch.float64)
                y1 = torch.gather(spec_f, 1, c.unsqueeze(1)).squeeze(1).to(torch.float64)
                y2 = torch.gather(spec_f, 1, (c + 1).unsqueeze(1)).squeeze(1).to(torch.float64)
                den = (y0 - 2.0 * y1 + y2)
                d_ = torch.where(den.abs() > self.rn_eps, 0.5 * (y0 - y2) / den, torch.zeros_like(den)).clamp(-1.0, 1.0)
                out[:, j] = grid[c].to(torch.float64) + d_ * step
            else:
                w = torch.softmax(vals / temp, dim=1)
                out[:, j] = (w * grid[win]).sum(dim=1)
        return out

    def _count_accuracy(self, sources_num, source_estimation):
        """Counts how many estimated source counts match the true count.

        Args:
            sources_num: True number of sources (scalar tensor).
            source_estimation (torch.Tensor): Estimated counts per sample, shape [B].

        Returns:
            float: Number of correct source-count estimates in the batch.
        """
        if source_estimation is None:
            return 0
        return torch.sum(source_estimation == sources_num * torch.ones_like(source_estimation)).item()

    def training_step(self, batch):
        """Runs one training step: forward pass and RMSPE loss.

        Args:
            batch: A tuple of (x, sources_num, angles).

        Returns:
            tuple: (loss, acc, None) where loss is the RMSPE loss and acc is the
                source-count accuracy count.
        """
        x, sources_num, angles = self._prepare_batch(batch)
        doa_prediction, source_estimation, _ = self(x, sources_num)
        loss = self.criterion(doa_prediction, angles)
        # Dense spectrum heat-map auxiliary loss: the soft-argmax readout's window softmax is
        # SATURATED at the reduce-to-MFOCUSS init (measured total grad norm ~5e-15 — literally no
        # training signal; the flat loss curve). Supervising the normalized spectrum toward a
        # Gaussian bump at each GT angle gives dense, informative gradients to (lambda_k, p_k, m_k)
        # and the hyper net — sharpening peak contrast, which is exactly what detection needs.
        spec = getattr(self, "_last_spectrum", None)
        if self.training and spec is not None:
            grid = (self._grid_use if self._grid_use is not None else self.grid).to(spec.device)
            sig = np.deg2rad(self.spectrum_loss_sigma_deg)
            tgt = torch.zeros_like(spec)
            for j in range(angles.shape[1]):
                d = grid[None, :] - angles[:, j:j + 1].to(spec.device)
                tgt = torch.maximum(tgt, torch.exp(-0.5 * (d / sig) ** 2))
            if getattr(self, "spectrum_loss_mode", "bce") == "conv":
                # Convolutional window matching (user-proposed): K * S vs K * T with a triangular
                # window (~8 deg wide). Peak-position error -> overlapping-area difference, so the
                # gradient is informative even when predicted and true peaks do not overlap pointwise.
                step = float(grid[1] - grid[0])
                kh = max(self.conv_kernel_min_cols, int(round(np.deg2rad(self.conv_kernel_halfwidth_deg) / step)))
                ker = 1.0 - torch.arange(-kh, kh + 1, device=spec.device, dtype=spec.dtype).abs() / (kh + 1)
                ker = (ker / ker.sum()).view(1, 1, -1)
                tgt_d = torch.zeros_like(spec)
                idx = torch.argmin((grid[None, None, :] - angles.to(spec.device)[:, :, None]).abs(), dim=2)
                tgt_d.scatter_(1, idx, 1.0)
                Ss = F.conv1d(spec.unsqueeze(1), ker, padding=kh).squeeze(1)
                Ts = F.conv1d(tgt_d.unsqueeze(1), ker, padding=kh).squeeze(1)
                loss = loss + self.spectrum_loss_weight * ((Ss - Ts) ** 2).sum(dim=1).mean() * x.shape[0]
            else:
                loss = loss + self.spectrum_loss_weight * F.binary_cross_entropy(
                    spec.clamp(self.bce_clamp_eps, 1 - self.bce_clamp_eps), tgt.to(spec.dtype)) * x.shape[0]
        if getattr(self, "angle_dependent_reg", False):
            loss = loss + self.ang_reg_weight * self._ang_p.pow(2).sum() * x.shape[0]
        if getattr(self, "learn_calibration", False):
            C = (self._cal_re + 1j * self._cal_im)
            eyeC = torch.eye(C.shape[0], dtype=C.dtype, device=C.device)
            loss = loss + self.cal_reg_weight * (C - eyeC).abs().pow(2).sum() * x.shape[0]
        acc = self._count_accuracy(sources_num, source_estimation)
        return loss, acc, None

    @torch.no_grad()
    def validation_step(self, batch):
        """Runs one validation step: forward pass and RMSPE loss.

        Args:
            batch: A tuple of (x, sources_num, angles).

        Returns:
            tuple: (loss, acc) — RMSPE loss and source-count accuracy count.
        """
        x, sources_num, angles = self._prepare_batch(batch)
        doa_prediction, source_estimation, _ = self(x, sources_num)
        loss = self.criterion(doa_prediction, angles)
        acc = self._count_accuracy(sources_num, source_estimation)
        return loss, acc

    @torch.no_grad()
    def test_step(self, batch):
        """Runs one test step (delegates to validation_step).

        Args:
            batch: A tuple of (x, sources_num, angles).

        Returns:
            tuple: (loss, acc) as returned by validation_step.
        """
        return self.validation_step(batch)
