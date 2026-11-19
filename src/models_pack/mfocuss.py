"""
MFOCUSS: classical (non-learned) Multiple-measurement FOCUSS baseline for DoA.

This is the same M-FOCUSS sparse-recovery iteration used by DU-MFOCUSS, but with a
FIXED ANNEALING SCHEDULE for the lp-diversity p and the regularization lambda -- run
for a fixed number of iterations and NOT trained. Both are set by SOURCE COUNT rather
than learned: p decays 0.99 -> p_min (0.01 for one source, p_min_multi = 0.6 for a
pair) and lambda is held at 0.99 for one source, lam_multi = 0.02 for a pair. It serves as the classical baseline: comparing
DU-MFOCUSS against MFOCUSS isolates the benefit of *learning* lambda and p per
layer (the deep-unfolding gain), while comparing SubspaceNet / DoAFormer against
it measures the gain of the learned-feature approaches over classical sparse
recovery. The steering dictionary is the recorded manifold (steering_vec), so the
estimation manifold matches the data-generation manifold.
"""

import numpy as np
import torch

from src.models_pack.parent_model import ParentModel
from src.system_model import SystemModel
from src.metrics.criterions import set_criterions
from src.utils import device


def _unit_norm_cols(A: torch.Tensor, enable: bool = True) -> torch.Tensor:
    """Scale every dictionary atom to unit norm.

    Sparse recovery (FOCUSS/IRLS) assumes unit-norm atoms: otherwise the lp penalty is biased
    toward high-energy columns. On the RECORDED manifold that bias is not benign -- the pattern is
    linearly interpolated between 3-deg measured nodes, so |a(theta)| dips ~0.14% mid-cell (a chord
    across a curved manifold) and peaks exactly ON the nodes. Because the 150 MHz beam is ~50 deg
    wide the correlation peak is very flat, so even that 0.14% tilt drags the arg-max onto the
    nearest node: measured median distance of MFOCUSS/DU estimates to a 3-deg node was 0.044 deg,
    giving a hard 3/sqrt(12) = 0.87 deg accuracy floor. Normalizing removes it
    (single-source RMS 0.93 -> 0.40 deg, i.e. down to the CRLB of 0.36).
    """
    if not enable:
        return A
    return A / torch.linalg.norm(A, dim=0, keepdim=True).clamp_min(1e-30)


class MFOCUSS(ParentModel):
    """Classical M-FOCUSS sparse-recovery DoA baseline (annealed p, source-adaptive lambda; untrained)."""

    def __init__(self, system_model: SystemModel, num_iterations: int = 50,
                 grid_size: int = 121,
                 criterion: str = "rmspe", grid_range_deg=None,
                 normalize_dict: bool = True,   # unit-norm atoms; see _unit_norm_cols (0.87deg floor)
                 snapshot_normalized_reweight: bool = True,   # T-invariant reweight (see below)
                 reweight_ref_snapshots: int = 8,   # snapshot count the FIXED lambda was calibrated at.
                                                   # The reweight is anchored here, so behaviour at any T
                                                   # matches the calibrated T=8 operating point instead of
                                                   # drifting (||.||_2 grows as sqrt(T) while lambda is fixed,
                                                   # which cost 13.8x/38x/41x the CRLB at T=16/32/64).
                 p_init: float = 0.99, p_min: float = 0.01, p_decay: float = 0.2,
                 lam_init: float = 0.99, lam_max: float = 0.99, lam_growth: float = 0.2,
                 lam_multi: float = 0.02,    # FIXED pair lambda; used only when pair_lam_kappa is None
                 p_min_multi: float = 0.6,   # lp floor for M>=2; see forward() for why it differs
                 pair_subspace: bool = True,   # M>=2: run FOCUSS on the data's M-dim signal subspace
                 pair_lam_kappa: float = 1.5,  # M>=2: lambda = kappa * estimated noise power (None = lam_multi)
                 peak_lim_deg: float = None,   # pick peaks only inside |theta| <= this (grid may extend past it)

                 coarse_cols_per_180deg: int = 361,
                 pick_temp: float = 0.05,
                 pick_half_frac: float = 0.025,
                 pick_supp_frac: float = 0.03,
                 pick_local_maxima_only: bool = False,  # MEASURED WORSE -- see _pick; kept for the record

                 pick_min_cols: int = 1,
                 refine_win_deg: float = 2.0,
                 eval_chunk: int = 256,
                 ls_init_reg: float = 1e-6,
                 rms_clamp_eps: float = 1e-12,
                 reweight_floor: float = 1e-12,
                 spectrum_norm_eps: float = 1e-9,
                 count_peak_thr: float = 0.5):
        """Initializes the classical MFOCUSS baseline.

        Args:
            system_model (SystemModel): Array geometry and signal parameters.
            num_iterations (int): Number of M-FOCUSS iterations (fixed, not unrolled).
            grid_size (int): Number of angle-grid columns in the FINE (single-source)
                steering dictionary; the multi-source dictionary is COARSE (<=361 cols).
            criterion (str): Evaluation criterion name (e.g. "rmspe").
            grid_range_deg (float | [lo, hi]): Optional grid azimuth range override
                (scalar = symmetric); same semantics as DU-MFOCUSS.

        There is deliberately NO fixed `p` / `lam` argument. The operating point is the
        SCHEDULE: p decays from p_init toward p_min (p_min_multi when M >= 2) at rate
        p_decay, and lambda is held at lam_init (lam_multi when M >= 2). Dead `p=0.8,
        lam=0.05` arguments used to sit here -- every call site and mfocuss.yaml passed
        them, and they reached nothing but the checkpoint-name string, so the config
        advertised an operating point the algorithm never used (really p: 0.99 -> 0.6 and
        lambda = 0.02 for a pair). Removed rather than wired up: the annealed schedule is
        what the Hof reference defines.

        The remaining keyword args are hoisted numeric tunables / thresholds /
        epsilons; their defaults reproduce the historical hard-coded values
        exactly (see the constants block below for what each one controls).
        """
        super().__init__(system_model, criterion)
        self.criterion = set_criterions(criterion.lower())[0]
        self.num_iter = num_iterations
        self.grid_size = grid_size
        self.snapshot_normalized_reweight = snapshot_normalized_reweight
        self.reweight_ref_snapshots = int(reweight_ref_snapshots)

        # ---- Hoisted tunables / schedule constants / epsilons (defaults == historical literals) ----
        # Hof MFOCUSS_Original annealing schedule (cArray defaults): p anneals from
        # p_init toward p_min (rate p_decay); lambda stays at 0.99 (lam_init==lam_max).
        self.p_init, self.p_min, self.p_decay = p_init, p_min, p_decay
        self.lam_init, self.lam_max, self.lam_growth = lam_init, lam_max, lam_growth
        self.lam_multi = lam_multi   # low regularization for >=2 sources (0.02: sharper than the old 0.05 —
                                     # same value as DU's train-selected scale; better on synthetic too)
        self.p_min_multi = float(p_min_multi)   # lp-diversity floor for >=2 sources (see forward)
        self.pair_subspace = bool(pair_subspace)   # see _spectrum, step 1b
        self.pair_lam_kappa = pair_lam_kappa       # see _spectrum, step 1a
        self.peak_lim_deg = peak_lim_deg           # see _pick, step 2
        self.coarse_cols_per_180deg = coarse_cols_per_180deg  # coarse (M>=2) grid density cap (cols per 180 deg)
        self.pick_temp = pick_temp                  # peak-pick / refine local softmax temperature
        self.pick_half_frac = pick_half_frac        # peak-pick window half-width (fraction of G)
        self.pick_supp_frac = pick_supp_frac        # greedy peak suppression radius (fraction of G)
        self.pick_local_maxima_only = pick_local_maxima_only   # see _pick
        self.pick_min_cols = pick_min_cols          # minimum window/refine half-width (columns)
        self.refine_win_deg = refine_win_deg        # fine-grid local refine window (+/- deg)
        self.eval_chunk = eval_chunk                # fine-grid pass chunk size (memory bound)
        self.ls_init_reg = ls_init_reg              # least-squares init regularization (A A^H + reg I)
        self.rms_clamp_eps = rms_clamp_eps          # RMS normalization clamp floor
        self.reweight_floor = reweight_floor        # FOCUSS reweight row-norm floor
        self.spectrum_norm_eps = spectrum_norm_eps  # spectrum max-normalization epsilon
        self.count_peak_thr = count_peak_thr        # source-count local-max significance threshold

        self.M = system_model.params.M

        # Source-adaptive grid (backported from DU-MFOCUSS): COARSE grid for >=2 sources
        # (broad peaks detect BOTH close sources; a fine grid over-sparsifies and drops the
        # weaker one), FINE grid for a single source (sub-grid precision).
        if grid_range_deg is None:
            lo, hi = system_model.params.doa_range
        elif np.isscalar(grid_range_deg):
            lo, hi = -float(grid_range_deg), float(grid_range_deg)
        else:
            lo, hi = float(grid_range_deg[0]), float(grid_range_deg[1])
        gm = min(int(grid_size), int(round(self.coarse_cols_per_180deg * abs(hi - lo) / 180.0)))
        grid_rad = np.deg2rad(np.linspace(lo, hi, gm))
        A = np.asarray(system_model.steering_vec(grid_rad))      # (N, Gm) coarse (M>=2)
        self.register_buffer("grid", torch.as_tensor(grid_rad, dtype=torch.float64))
        self.register_buffer("A", _unit_norm_cols(torch.as_tensor(A, dtype=torch.complex128),
                                                  normalize_dict))
        grid_rad_f = np.deg2rad(np.linspace(lo, hi, grid_size))
        Af = np.asarray(system_model.steering_vec(grid_rad_f))   # (N, G) fine (M=1)
        self.register_buffer("grid_fine", torch.as_tensor(grid_rad_f, dtype=torch.float64))
        self.register_buffer("A_fine", _unit_norm_cols(torch.as_tensor(Af, dtype=torch.complex128),
                                                       normalize_dict))
        self._A_use = None
        self._grid_use = None

    def get_model_params(self):
        """Returns a short string summarizing the model's hyper-parameters.

        Returns:
            str: String of the form "K=<iters>_p=<p>_lam=<lam>".
        """
        # Reports the ACTUAL operating point (the schedule), not a fixed p/lam that
        # does not exist. Kept filename-safe: this feeds get_model_file_name().
        return (f"K={self.num_iter}_pinit={self.p_init}_pmin={self.p_min}"
                f"_pmulti={self.p_min_multi}_lam={self.lam_init}_lammulti={self.lam_multi}")

    def _spectrum(self, x: torch.Tensor, lam_const: float = None,
                  p_min: float = None, src: int = 1) -> torch.Tensor:
        """Runs M-FOCUSS (Hof "Original" MMV variant) and returns the spectrum.

        Faithful port of the Hof cArray.MFOCUSS_Original recovery: the input is
        RMS-normalized, the solution is initialized with the (min-norm) least-
        squares estimate, the lp-diversity exponent p is annealed from pInit
        toward pMinTh and the regularization lambda follows the same schedule
        (constant 0.99 with the Hof defaults). The per-iteration step is the
        weighted-pseudo-inverse update mu = W (Phi W)^+ Y, identical in form to
        the previous fixed-parameter version.

        Args:
            x (torch.Tensor): Input snapshots, shape [B, N, T].
            lam_const (float): If given, use this constant regularization instead of
                the Hof lambda schedule (set per source-count by forward: high lambda
                for a single source = precision, low lambda for >=2 = resolution).
            p_min (float): If given, overrides the lp-diversity floor (also set per
                source-count by forward; see p_min_multi).
            src (int): Source count; >= 2 enables the pair front-end (steps 1a, 1b).

        Returns:
            torch.Tensor: Normalized angular power spectrum, shape [B, G].
        """
        # ---- 1a/1b. Pair front-end (M >= 2 only; a single source is unchanged) ----
        # Measured over 400 scenes per cell, U(6,30) dB, against MUSIC on the same scenes. The old
        # pair path (fixed lambda 0.02, all 8 snapshots, +/-70 grid) missed 37 % / 36 % of reuse-15 /
        # reuse-25 sources where MUSIC missed 23 % / 16 %, and still 16 % / 11 % at 24-30 dB where
        # MUSIC missed 3 % / 0 %. Three separate causes; each fix below is one of them.
        if src >= 2 and (self.pair_lam_kappa is not None or self.pair_subspace):
            Yn = x.to(torch.complex128)
            Yn = Yn / torch.sqrt(torch.mean(Yn.abs() ** 2, dim=(1, 2), keepdim=True)).clamp_min(self.rms_clamp_eps)
            if self.pair_lam_kappa is not None:
                # 1a. NOISE-ADAPTIVE lambda. lambda weighs data fit against sparsity, so it has to
                # track the noise level. A fixed 0.02 over-fits noise at 6 dB (spurious atoms) and
                # over-smooths at 30 dB (the pair merges). lambda = kappa * sigma2_hat, where sigma2_hat
                # is the mean of the N-M smallest eigenvalues of the RMS-normalized sample covariance.
                Rh = torch.einsum("bnt,bmt->bnm", Yn, Yn.conj()) / Yn.shape[2]
                s2 = torch.linalg.eigvalsh(Rh)[:, : Rh.shape[1] - src].mean(dim=1)
                lam_const = (self.pair_lam_kappa * s2).to(torch.complex128)[:, None, None]   # [B, 1, 1]
            if self.pair_subspace:
                # 1b. SIGNAL-SUBSPACE reduction (the L1-SVD step of Malioutov et al., 2005). FOCUSS
                # otherwise fits all T noisy snapshots; projecting onto the M dominant right singular
                # vectors keeps the signal and drops T - M noise-only directions. With 1a: reuse-15
                # MD 37 -> 23 %, and 1b alone was worth 37 -> 28 %.
                Vh = torch.linalg.svd(Yn, full_matrices=False)[2]
                x = Yn @ Vh[:, :src, :].conj().transpose(1, 2)                                # [B, N, M]

        # ---- 1. Scale-normalize the input ----
        # lambda is a FIXED constant, so it only means the same thing if the data always
        # arrives at the same scale. Divide out the RMS so received power cannot change
        # the effective amount of regularization.
        Y = x.to(torch.complex128)
        rms = torch.sqrt(torch.mean(Y.abs() ** 2, dim=(1, 2), keepdim=True)).clamp_min(self.rms_clamp_eps)
        Y = Y / rms.to(torch.complex128)                        # bring signal to RMS = 1

        # ---- 2. Select the dictionary ----
        # forward() has already pointed _A_use at the fine (M=1) or coarse (M>=2) grid.
        A = self._A_use if self._A_use is not None else self.A  # source-adaptive dictionary
        N = A.shape[0]
        eye = torch.eye(N, dtype=torch.complex128, device=Y.device)

        # ---- 3. Minimum-norm least-squares start ----
        # FOCUSS is a reweighted iteration and needs a non-sparse seed to reweight FROM;
        # mu0 = A^H (A A^H)^-1 Y is the minimum-norm solution of A mu = Y.
        AAh = A @ A.conj().t()
        mu = torch.einsum("gn,bnt->bgt", A.conj().t(),
                          torch.linalg.solve(AAh + self.ls_init_reg * eye, Y))
        # ---- 4. Resolve the annealing schedule ----
        # Endpoints for this call: forward() overrides both per source count (high lambda /
        # p->0 for a single source, lam_multi / p_min_multi for a pair).
        li = self.lam_init if lam_const is None else lam_const
        lm = self.lam_max if lam_const is None else lam_const
        pmin = self.p_min if p_min is None else float(p_min)
        p, lam = self.p_init, li

        # ---- 5. Reweighted (IRLS/FOCUSS) iteration ----
        # Each pass: measure current row energy -> build the lp reweighting from it -> solve the
        # weighted regularized least squares -> anneal p (sparser) and lambda toward their floors.
        for it in range(1, self.num_iter + 1):
            # 5a. Row energy per grid angle: how much this atom currently explains.
            gamma = torch.linalg.norm(mu, dim=2)                # sqrt(sum_t |mu|^2)
            if self.snapshot_normalized_reweight:
                # ||.||_2 over snapshots grows as sqrt(T), so gram ~ w^2 ~ T^(1-p/2) while lambda is a
                # FIXED constant: the regularizer becomes relatively negligible as T grows and the
                # iteration destabilizes. Measured at 30 dB: T=8 -> 1.05x CRLB but T=16/32/64 ->
                # 12.7x / 36.6x / 43.4x. Using the RMS over snapshots makes the reweight T-invariant.
                gamma = gamma * np.sqrt(self.reweight_ref_snapshots / mu.shape[2])
            # 5b. lp reweighting: strong atoms get a larger weight, so the next solve favours
            # them. Smaller p = harsher preference = sparser answer.
            w = (gamma + self.reweight_floor) ** (1.0 - p / 2.0)

            # 5c. Weighted regularized least squares, mu = W (A W)^+ Y, solved in the N x N
            # sensor space (N=5) rather than the G x G angle space -- same answer, far cheaper.
            AW = A.unsqueeze(0) * w.unsqueeze(1).to(torch.complex128)
            gram = torch.einsum("bng,bmg->bnm", AW, AW.conj())
            lam_t = (lam if torch.is_tensor(lam)                 # per-sample [B,1,1] from step 1a
                     else torch.tensor(lam, dtype=torch.complex128, device=Y.device))
            q = torch.einsum("bng,bnt->bgt", AW.conj(), torch.linalg.solve(gram + lam_t * eye, Y))
            mu = w.unsqueeze(2).to(torch.complex128) * q

            # 5d. Anneal. p starts near 1 (well-behaved, L1-like) and decays toward its floor so
            # early passes locate the sources and later passes sharpen them.
            p = pmin + (self.p_init - pmin) * np.exp(-self.p_decay * it)
            lam = lm + (li - lm) * np.exp(-self.lam_growth * it)

        # ---- 6. Collapse to an angular spectrum ----
        # One value per grid angle = its energy across all snapshots, peak-normalized so the
        # readout thresholds mean the same thing at any input power.
        spectrum = torch.linalg.norm(mu, dim=2)
        return spectrum / (spectrum.amax(dim=1, keepdim=True) + self.spectrum_norm_eps)

    def _pick(self, spectrum: torch.Tensor, source_number: int) -> torch.Tensor:
        """Greedy multi-peak picker with local parabolic-style soft refinement.

        Args:
            spectrum (torch.Tensor): Normalized power spectrum, shape [B, G].
            source_number (int): Number of peaks (sources) to extract.

        Returns:
            torch.Tensor: Estimated angles in radians, shape [B, source_number].
        """
        # ---- 1. Window sizes ----
        # half = half-width of the soft-argmax window used for sub-grid accuracy.
        # supp = radius blanked after each pick so the next source cannot land on the same lobe.
        B, G = spectrum.shape
        grid = self._grid_use if self._grid_use is not None else self.grid
        half = max(self.pick_min_cols, int(self.pick_half_frac * G))
        supp = max(half, int(self.pick_supp_frac * G))
        grid_idx = torch.arange(G, device=spectrum.device)
        offsets = torch.arange(-half, half + 1, device=spectrum.device)

        # ---- 2. Candidate mask (disabled by default -- see the note below) ----
        # NOTE (falsified fix, kept OFF by default): restricting candidates to INTERIOR local
        # maxima looks obviously right -- a plain argmax can return a grid ENDPOINT, and in the
        # multipath sanity plots MFOCUSS's second estimate was visibly pinned at +/-70 deg when a
        # coherent pair merged. It MEASURED WORSE, so it is not enabled:
        #     reuse-15 MD 15.0 -> 26.8 %   reuse-25 10.5 -> 22.5 %
        #     multipath-15 32.0 -> 45.8 %  multipath-25 25.5 -> 44.2 %  (edge picks 20-32 % -> 0)
        # The reason is that the boundary atom is often a LEGITIMATE estimate: sources are drawn
        # out to +/-65 deg, the manifold compresses near the cone edge so a source at 63 deg can
        # genuinely peak at the boundary column, and the detection threshold (half the separation)
        # accepts it. Removing the endpoint therefore deletes real detections to avoid a smaller
        # number of spurious ones. Fixing this properly needs a grid that extends BEYOND the source
        # cone so edge effects fall outside it -- not a change to the picker.
        # Peak search limited to the source cone. The DICTIONARY may extend past it (the eval uses
        # the full azimuth) so that its last atom is not a boundary: a +/-70 grid ending at the cone
        # put 10-15 % of pair picks exactly ON +/-70, because the end atom absorbs everything arriving
        # from beyond it. Model the whole azimuth, search only where sources can be.
        if self.peak_lim_deg is not None:
            spectrum = spectrum.masked_fill((grid.abs() > np.deg2rad(self.peak_lim_deg)).unsqueeze(0), 0.0)
        neg = float("-inf")
        work_any = spectrum.clone()
        if self.pick_local_maxima_only and G >= 3:
            is_peak = torch.zeros_like(spectrum, dtype=torch.bool)
            is_peak[:, 1:-1] = ((spectrum[:, 1:-1] >= spectrum[:, :-2])
                                & (spectrum[:, 1:-1] >= spectrum[:, 2:]))
            work = spectrum.masked_fill(~is_peak, neg)
        else:
            work = work_any.clone()
        # ---- 3. Greedy peak selection ----
        # Take the strongest column, blank a +/-supp neighbourhood around it, repeat. The blanking
        # is what stops all M estimates piling onto one broad lobe. work_any is the unmasked
        # fallback for rows whose candidate set runs out.
        centers = []
        for _ in range(source_number):
            idx = work.argmax(dim=1)
            exhausted = torch.isinf(work.gather(1, idx.unsqueeze(1)).squeeze(1))
            idx = torch.where(exhausted, work_any.argmax(dim=1), idx)
            centers.append(idx)
            mask = (grid_idx.unsqueeze(0) - idx.unsqueeze(1)).abs() <= supp
            work = work.masked_fill(mask, neg)
            work_any = work_any.masked_fill(mask, neg)

        # ---- 4. Sub-grid refinement ----
        # A grid column is only accurate to half a cell, so take a softmax-weighted average of the
        # angles in a +/-half window around each peak. This interpolates BETWEEN columns and is
        # also differentiable, which is what DU-MFOCUSS needs to train through.
        out = torch.zeros(B, source_number, dtype=torch.float64, device=spectrum.device)
        for j, idx in enumerate(centers):
            win = (idx.unsqueeze(1) + offsets).clamp(0, G - 1)
            vals = torch.gather(spectrum, 1, win)
            ang = grid[win]
            w = torch.softmax(vals / self.pick_temp, dim=1)
            out[:, j] = (w * ang).sum(dim=1)
        return out

    def _estimate_count(self, spectrum: torch.Tensor) -> torch.Tensor:
        """Estimates the source count from significant spectral peaks.

        Args:
            spectrum (torch.Tensor): Normalized power spectrum, shape [B, G].

        Returns:
            torch.Tensor: Estimated source count per sample, shape [B] (>= 1).
        """
        # ---- Count significant interior local maxima ----
        # A column counts as a source if it beats both neighbours AND clears count_peak_thr of the
        # normalized peak -- the threshold is what separates real sources from spectral ripple.
        # Clamped to >= 1: reporting zero sources is never useful downstream.
        c = spectrum[:, 1:-1]
        peaks = (c > spectrum[:, :-2]) & (c >= spectrum[:, 2:]) & (c > self.count_peak_thr)
        return peaks.sum(dim=1).clamp(min=1).float()

    def forward(self, x: torch.Tensor, sources_num: int = None, phase: str = "test"):
        """Recovers the sparse spectrum and reads out the DoAs.

        Args:
            x (torch.Tensor): Input snapshots, shape [B, N, T].
            sources_num (int): Number of sources to estimate.
            phase (str): Unused; kept for interface compatibility.

        Returns:
            tuple: (doa_prediction [B, M], source_estimation [B], None).
        """
        # ---- 1. Source-adaptive operating point ----
        # Everything below keys off the source count: lambda, the lp floor and the grid are all
        # chosen differently for one source (maximize precision) than for a pair (maximize
        # separability). See each block for the measurement behind it.
        src = int(sources_num) if sources_num is not None else self.M
        # Source-adaptive regularization: a single source uses the Hof high-lambda schedule
        # (smooth -> precise); >=2 sources use a low constant lambda (sharp -> resolves close
        # sources instead of merging them into one peak and missing the other).
        lam_const = None if src <= 1 else self.lam_multi
        # Source-adaptive lp floor, for the same reason lambda is source-adaptive. p -> 0 drives the
        # reweighting toward L0 (winner-take-all), which is what a SINGLE source wants: measured
        # 0.42 deg at p_min=0.01 versus 2.74 deg at 0.6 -- on the 0.39 deg CRLB versus 6.5x off it.
        # For a PAIR it is the wrong objective, because the dictionary is nearly collinear at these
        # sub-Rayleigh separations (mutual coherence 0.30-0.87 against the mu < 1/3 that Lp recovery
        # needs), so committing hard to one atom collapses the pair. Keeping p away from 0 stays
        # closer to the better-behaved L1 problem. Measured over 200 scenes/scenario:
        #     multipath-15 6.04/32.0% -> 4.84/17.5%    multipath-25 5.50/25.5% -> 4.55/17.2%
        #     reuse-15     4.10/15.0% -> 4.18/13.2%    reuse-25     3.91/10.5% -> 3.89/ 8.2%
        # with single-source UNCHANGED at 0.42 deg because it keeps the p_min=0.01 branch.
        p_min_const = None if src <= 1 else self.p_min_multi
        # Source-adaptive grid (mirrors DU-MFOCUSS): fine for M=1, coarse for M>=2.
        single = src <= 1
        self._A_use = self.A_fine if single else self.A
        self._grid_use = self.grid_fine if single else self.grid
        # ---- 2. Recover and read out ----
        spectrum = self._spectrum(x, lam_const, p_min_const, src)
        self.last_spectrum, self.last_grid = spectrum, self._grid_use   # the DETECTION spectrum, for inspection
        doa = self._pick(spectrum, src)
        # ---- 3. Coarse-detect -> fine-refine (pairs only) ----
        if not single and getattr(self, "refine_pairs", True):
            # Coarse-detect -> FINE-refine (mirrors DU-MFOCUSS): re-run the recovery on the fine
            # dictionary and take a local soft-argmax around each coarse peak (accuracy only).
            self._A_use = self.A_fine
            self._grid_use = self.grid_fine
            spec_f = torch.cat([self._spectrum(x[i:i + self.eval_chunk], lam_const, p_min_const, src)  # chunked
                                for i in range(0, x.shape[0], self.eval_chunk)])      # OOMs on 4 GB at B=3000
            # Gather-based window (like _pick) — NOT a -inf-masked softmax over the full grid:
            # the CUDA float64 softmax kernel mis-normalizes when ~99% of a row is -inf.
            grid = self.grid_fine
            Gf = grid.numel()
            step = float(grid[1] - grid[0])
            K = max(self.pick_min_cols, int(round(np.deg2rad(self.refine_win_deg) / step)))
            offsets = torch.arange(-K, K + 1, device=spec_f.device)
            out = doa.clone()
            for j in range(doa.shape[1]):
                idx = torch.argmin((grid[None, :] - doa[:, j:j + 1]).abs(), dim=1)
                win = (idx.unsqueeze(1) + offsets).clamp(0, Gf - 1)
                vals = torch.gather(spec_f, 1, win)
                w = torch.softmax(vals / self.pick_temp, dim=1)
                out[:, j] = (w * grid[win]).sum(dim=1)
            doa = out
        # ---- 4. Return: angles, an independent source-count estimate, and no aux loss ----
        return doa, self._estimate_count(spectrum), None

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

    @torch.no_grad()
    def validation_step(self, batch):
        """Runs one evaluation step: forward pass and RMSPE loss.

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
