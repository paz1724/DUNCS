"""
DoAFormer-Lite: a ~40k-parameter DoAFormer that also reports its own uncertainty, read out by a
MAP search against the array's exact deterministic-ML likelihood. The readout learns no weights;
four settings (three likelihood weights and a window in sigma) are tuned on validation.

Why two parts. Measured on 200 BENCH scenes per cell with DoAFormer's stored bench estimates (this
probe shaped the readout, so the bench is not clean for Lite: deck/lite_holdout.py re-checks it on
fresh held-out scenes):
  * on one source the regression head reads ~1.3 deg (Synth->Synth), while the ML (beamscan) peak reaches ~0.8;
  * on separated incoherent pairs a LOCAL joint deterministic-ML search around the network's estimate
    cuts GOSPA 4.9 -> 3.4 (reuse15) and 5.3 -> 3.3 (reuse25): ML fits both sources at once;
  * on coherent multipath the same search HURTS once its window is wide (3.3 -> 4.6 at +/-6 deg),
    because there the learned estimate is better than the likelihood's optimum.
So the network supplies a prior N(mu, sigma^2) per source, trained by Gaussian NLL, and the readout
maximizes  beta * log-likelihood + log-prior  in a local window: where the network is sure (small
sigma) the estimate stays, where it is not the likelihood takes over.
"""

import numpy as np
import torch
import torch.nn as nn

from src.models_pack.doa_former import DoAFormer
from src.system_model import SystemModel

EPS = 1e-30          # guards logs and divisions against exact zeros (scale-free: inputs are not normalized)


def map_joint_refine(x, mu, sig, A, grid, beta, win_rad, min_gap_rad, kappa=float("inf"), center=None, sort=True,
                     grid0=None, step=None, eps=EPS):
    """MAP of the deterministic-ML likelihood and a Gaussian prior, searched locally on a fine grid.

        theta_hat = argmin_theta  beta * N T log tr[P_perp(theta) R]  +  sum_m (theta_m - mu_m)^2 / (2 sigma_m^2)

    N T log tr[P_perp R] is the negative concentrated log-likelihood of the deterministic signal
    model (waveforms and noise power concentrated out); it is valid for coherent sources. M = 1 is
    the normalized beamscan; M = 2 is the joint pair criterion in closed form.

    Args:
        x: snapshots [B, N, T] complex.  mu, sig: prior mean / std [B, M] (radians).
        A: dictionary [N, G] complex on `grid` [G] (radians, uniform).  beta: likelihood weight, scalar or [B].
        win_rad: half-window searched around mu.  min_gap_rad: smallest pair separation allowed, applied as a whole
            number of grid steps (round(min_gap_rad / step), at least 1), so it does not depend on float rounding.
        kappa: also confine each source to mu +/- kappa*sigma (the prior's credible region).
        center: where the windows sit [B, M] (default mu; the prior stays at mu).  sort: sort a pair.
        grid0, step: grid[0] and its spacing as Python floats; reading them off a GPU tensor stalls it.
        A sample with no admissible candidate keeps its window centre.
    Returns:
        Refined angles [B, M] (radians, float64).
    """
    B, N, T = x.shape
    M = mu.shape[1]
    x = x.to(torch.complex128)
    R = torch.einsum("bnt,bmt->bnm", x, x.conj()) / T
    trR = torch.einsum("bnn->b", R).real                                       # [B]
    grid0 = float(grid[0]) if grid0 is None else grid0
    step = float(grid[1] - grid[0]) if step is None else step
    K = int(round(win_rad / step))
    off = torch.arange(-K, K + 1, device=x.device)
    G = grid.shape[0]
    mu = mu.to(torch.float64)
    sig = sig.to(torch.float64).clamp_min(step)
    ctr = mu if center is None else center.to(torch.float64)
    idx = ((ctr - grid0) / step).round().long().unsqueeze(-1) + off             # [B, M, 2K+1]
    valid = (idx >= 0) & (idx < G)
    idx = idx.clamp(0, G - 1)
    th = grid.to(torch.float64)[idx]                                           # [B, M, 2K+1]
    valid &= (th - mu.unsqueeze(-1)).abs() <= kappa * sig.unsqueeze(-1) + step / 2
    prior = (th - mu.unsqueeze(-1)) ** 2 / (2 * sig.unsqueeze(-1) ** 2)
    a = A.T[idx]                                                               # [B, M, 2K+1, N]
    Ra = torch.einsum("bnm,bjkm->bjkn", R, a)                                  # R a
    g = (a.conj() * a).sum(-1).real                                            # ||a||^2   [B, M, 2K+1]
    m = (a.conj() * Ra).sum(-1).real                                           # a^H R a   [B, M, 2K+1]
    w = torch.as_tensor(beta, dtype=torch.float64, device=x.device).reshape(-1, *([1] * M)) * (N * T)
    if M == 1:
        cost = w * torch.log((trR[:, None] - m[:, 0] / g[:, 0].clamp_min(eps)).clamp_min(eps)) + prior[:, 0]
        cost = cost.masked_fill(~valid[:, 0], float("inf"))                   # [B, 2K+1]
        j = cost.argmin(dim=1)
        t = th[:, 0].gather(1, j[:, None]).squeeze(1) + _parabola(cost, j) * step
        return torch.where(torch.isfinite(cost.min(dim=1).values), t, ctr[:, 0])[:, None]
    # ---- M = 2: every (i, j) in the two windows, tr[(A^H A)^-1 A^H R A] in closed form ----
    g12 = torch.einsum("bin,bjn->bij", a[:, 0].conj(), a[:, 1])                # a_i^H a_j
    m12 = torch.einsum("bin,bjn->bij", a[:, 0].conj(), Ra[:, 1])               # a_i^H R a_j
    g1, g2, m1, m2 = g[:, 0, :, None], g[:, 1, None, :], m[:, 0, :, None], m[:, 1, None, :]
    num = m1 * g2 + g1 * m2 - 2 * (g12.conj() * m12).real
    den = (g1 * g2 - g12.abs() ** 2).clamp_min(eps)
    resid = (trR[:, None, None] - num / den).clamp_min(eps)
    cost = w * torch.log(resid) + prior[:, 0, :, None] + prior[:, 1, None, :]
    bad = ~(valid[:, 0, :, None] & valid[:, 1, None, :])
    # The gap on grid INDICES. Until 2026-11-23 it compared radians, and an exact min_gap pair passed or failed by
    # float rounding (at 0.2 deg: 1,377 of 1,399 grid pairs failed), depending on how the grid floats were built.
    gap_steps = max(1, int(round(min_gap_rad / step)))
    bad |= (idx[:, 0, :, None] - idx[:, 1, None, :]).abs() < gap_steps
    cost = cost.masked_fill(bad, float("inf"))                                 # [B, 2K+1, 2K+1]
    flat = cost.flatten(1).argmin(dim=1)
    i, j = flat // (2 * K + 1), flat % (2 * K + 1)
    bi = torch.arange(B, device=x.device)
    t1 = th[bi, 0, i] + _parabola(cost[bi, :, j], i) * step                    # 1-D parabola per axis
    t2 = th[bi, 1, j] + _parabola(cost[bi, i, :], j) * step
    out = torch.where(torch.isfinite(cost.flatten(1).min(dim=1).values)[:, None], torch.stack((t1, t2), dim=1), ctr)
    return torch.sort(out, dim=1).values if sort else out


def map_refine_c2f(x, mu, sig, A, grid, beta, win_rad, min_gap_rad, kappa=float("inf"), coarse=1, grid0=None, step=None):
    """map_joint_refine, coarse to fine: the window on every `coarse`-th grid angle first, then the full
    grid within one coarse step of that optimum. A pair costs ~(2W/c)^2 + (2c/f)^2 candidates instead
    of (2W/f)^2 (W window, c coarse step, f fine step): 25^2 + 11^2 vs 121^2 at 6 / 0.5 / 0.1 deg."""
    grid0 = float(grid[0]) if grid0 is None else grid0
    step = float(grid[1] - grid[0]) if step is None else step
    if coarse <= 1:
        return map_joint_refine(x, mu, sig, A, grid, beta, win_rad, min_gap_rad, kappa, grid0=grid0, step=step)
    c = map_joint_refine(x, mu, sig, A[:, ::coarse], grid[::coarse], beta, win_rad, min_gap_rad, kappa, sort=False,
                         grid0=grid0, step=coarse * step)
    return map_joint_refine(x, mu, sig, A, grid, beta, coarse * step, min_gap_rad, kappa, center=c, grid0=grid0, step=step)


def _parabola(c, j):
    """Sub-grid offset of the minimum of c [B, L] at index j [B], from its two neighbours, in steps.
    A minimum on the window's edge has no neighbour on one side, so it gets no offset."""
    L = c.shape[1]
    y0, y1, y2 = (c.gather(1, (j + d).clamp(0, L - 1)[:, None]).squeeze(1) for d in (-1, 0, 1))
    den = y0 - 2 * y1 + y2
    ok = (j > 0) & (j < L - 1) & torch.isfinite(y0) & torch.isfinite(y2) & (den > 0)
    return torch.where(ok, 0.5 * (y0 - y2) / torch.where(ok, den, torch.ones_like(den)),
                       torch.zeros_like(den)).clamp(-1.0, 1.0)


class DoAFormerLite(DoAFormer):
    """A ~40k-parameter DoAFormer whose source queries also emit sigma, read out by map_joint_refine."""

    def __init__(self, system_model: SystemModel, d_model: int = 32, nhead: int = 4,
                 num_encoder_layers: int = 3, num_decoder_layers: int = 1, dim_feedforward: int = 64,
                 dropout: float = 0.0,             # a small model on fresh scenes: nothing to regularize
                 criterion: str = "rmspe", input_mode: str = "both",
                 map_beta_single: float = 1.0,     # likelihood weight, one source  } the trained values are
                 map_beta_pair_inc: float = 1.0,   # likelihood weight, incoherent pair } tuned on validation
                 map_beta_pair_coh: float = 1.0,   # likelihood weight, coherent pair   }
                 map_beta_floor: float = 1e-3,     # beta is interpolated in log, so 0 stands for this
                 map_kappa: float = float("inf"),  # pairs: confine each source to mu +/- kappa*sigma (tuned)
                 map_win_deg: float = 6.0,         # pairs: half-window of the 2-D MAP search around each estimate
                 map_win_single_deg: float = 140.0,  # one source: 1-D search, cheap, so the whole cone
                 map_step_deg: float = 0.1,        # MAP search grid spacing
                 # Coarse-to-fine search (e.g. 0.5): same results on 95-100 % of dev scenes, 3-5x cheaper on a
                 # CPU in batches, but SLOWER on the GPU and for single scenes (twice the kernel launches).
                 # Off by default (= map_step_deg: one exhaustive pass), which is what the bench measured.
                 map_coarse_deg: float = 0.1,
                 map_min_gap_deg: float = 0.3,     # smallest pair separation the MAP search may return, in whole grid
                                                   # steps (3 x 0.1 deg). Was 0.2 in a float test that rejected 1,377
                                                   # of the 1,399 exact 0.2-deg pairs by rounding: 0.3 in effect
                 sigma_min_deg: float = 0.05,      # sigma head output range
                 sigma_max_deg: float = 30.0,
                 nll_weight: float = 1.0):         # weight of the sigma NLL against the angle loss
        super().__init__(system_model, d_model=d_model, nhead=nhead, num_encoder_layers=num_encoder_layers,
                         num_decoder_layers=num_decoder_layers, dim_feedforward=dim_feedforward,
                         dropout=dropout, criterion=criterion, input_mode=input_mode, refine_deg=0)
        self.sigma_head = nn.Linear(d_model, 1)
        self.log_sig_lo, self.log_sig_hi = float(np.log(np.deg2rad(sigma_min_deg))), float(np.log(np.deg2rad(sigma_max_deg)))
        self.nll_weight = nll_weight
        self.map_win = float(np.deg2rad(map_win_deg))
        self.map_win_single = float(np.deg2rad(map_win_single_deg))
        self.map_beta_floor = map_beta_floor
        self.map_min_gap = float(np.deg2rad(map_min_gap_deg))
        self.map_coarse = max(1, int(round(map_coarse_deg / map_step_deg)))   # in fine grid steps
        # The tuned readout travels with the checkpoint, so these are persistent buffers.
        for k, v in (("map_beta_single", map_beta_single), ("map_beta_pair_inc", map_beta_pair_inc), ("map_beta_pair_coh", map_beta_pair_coh), ("map_kappa", map_kappa)):
            self.register_buffer(k, torch.tensor(float(v), dtype=torch.float64))
        lo, hi = system_model.params.doa_range
        g = np.deg2rad(np.arange(float(lo), float(hi) + 1e-9, float(map_step_deg)))
        # Derived from the system model, not learned: kept out of the state_dict (as DoAFormer's refine grid).
        self.register_buffer("map_grid", torch.as_tensor(g, dtype=torch.float64), persistent=False)
        self.map_grid0, self.map_step = float(g[0]), float(g[1] - g[0])     # as floats: no GPU read per call
        self.register_buffer("map_A", torch.as_tensor(np.asarray(system_model.steering_vec(g)), dtype=torch.complex128),
                             persistent=False)
        self.use_map = True                # False: return the network's own mu (validation, ablation)
        self.last_sigma = None             # [B, M] radians, from the last decode

    def get_model_params(self):
        return f"lite_dmodel={self.pos_embed.shape[1]}_Q={self.Q}"

    def pair_coherence(self, x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        """|correlation| of the two sources' least-squares waveforms at the angles mu [B, 2], in [0, 1].

        P = (A^H A)^-1 A^H R A (A^H A)^-1 is the sample covariance of the sources fitted at mu, with A
        the recorded steering vectors at the nearest dictionary angles; rho = |P_12| / sqrt(P_11 P_22)."""
        x = x.to(torch.complex128)
        R = torch.einsum("bnt,bmt->bnm", x, x.conj()) / x.shape[-1]
        i = ((mu - self.map_grid0) / self.map_step).round().long().clamp(0, self.map_grid.shape[0] - 1)
        A = self.map_A.T[i].transpose(1, 2)                                     # [B, N, 2]
        # inv_ex does not raise: two estimates on one grid angle make A^H A singular, and that pair's
        # coherence is then undefined -- it counts as fully coherent, i.e. the network is trusted. Set explicitly
        # below: on 184 of the 1,401 grid angles inv_ex reports success there, and the old code gave rho = 0.
        Gi = torch.linalg.inv_ex(A.conj().transpose(1, 2) @ A)[0]
        P = Gi @ (A.conj().transpose(1, 2) @ R @ A) @ Gi
        d = P.diagonal(dim1=1, dim2=2).real.clamp_min(EPS)
        rho = P[:, 0, 1].abs() / torch.sqrt(d[:, 0] * d[:, 1])
        rho = torch.where(i[:, 0] == i[:, 1], torch.ones_like(rho), rho)
        return torch.nan_to_num(rho, nan=1.0, posinf=1.0).clamp(0.0, 1.0)

    def _decode(self, x: torch.Tensor, memory: torch.Tensor, M: int) -> torch.Tensor:
        """Decodes M queries into mu and sigma; in eval, returns the MAP readout of the two."""
        B = x.shape[0]
        decoded = self.decoder(self.query_embed[:M].unsqueeze(0).expand(B, -1, -1), memory)    # [B, M, d]
        mu = (torch.tanh(self.angle_head(decoded).squeeze(-1)) * self.angle_scale).to(torch.float64)
        # sigma through a squashed log, so it stays inside [sigma_min, sigma_max] with a live gradient
        u = torch.sigmoid(self.sigma_head(decoded).squeeze(-1)).to(torch.float64)
        self.last_sigma = torch.exp(self.log_sig_lo + (self.log_sig_hi - self.log_sig_lo) * u)
        if self.training or not self.use_map or M > 2:
            return mu
        if M == 1:
            return map_refine_c2f(x, mu, self.last_sigma, self.map_A, self.map_grid, self.map_beta_single,
                                  self.map_win_single, self.map_min_gap, coarse=self.map_coarse,
                                  grid0=self.map_grid0, step=self.map_step)
        # How far to trust the likelihood depends on how coherent the pair is: with coherent sources the
        # 2-source fit is ill-conditioned and the learned estimate is the better one (measured on synth).
        # The weight slides in log between the two tuned values by the pair's estimated coherence.
        rho = self.pair_coherence(x, mu)
        lo, hi = (torch.log(b.clamp_min(self.map_beta_floor)) for b in (self.map_beta_pair_inc, self.map_beta_pair_coh))
        beta = torch.exp(lo + (hi - lo) * rho)
        return map_refine_c2f(x, mu, self.last_sigma, self.map_A, self.map_grid, beta,
                              self.map_win, self.map_min_gap, self.map_kappa, coarse=self.map_coarse,
                              grid0=self.map_grid0, step=self.map_step)

    def training_step(self, batch):
        """Angle loss on mu (DoAFormer's RMSPE) + Gaussian NLL of sigma on the DETACHED residual + count CE.

        Detaching keeps the angle head trained exactly as DoAFormer's is; sigma only learns how far off
        mu tends to be, which is what the MAP readout needs. The residual uses the same matching
        (the permutation that best fits mu) for every source of a sample."""
        x, sources_num, angles = self._prepare_batch(batch)
        mu, source_estimation, count_logits = self(x, sources_num)
        loss = self.criterion(mu, angles)
        tgt = angles.to(torch.float64)
        if mu.shape[1] == 2:                                   # pick the better of the two pairings
            swap = ((mu - tgt) ** 2).sum(1) > ((mu - tgt.flip(1)) ** 2).sum(1)
            tgt = torch.where(swap[:, None], tgt.flip(1), tgt)
        r2 = (mu.detach() - tgt) ** 2
        sig = self.last_sigma
        nll = (torch.log(sig) + r2 / (2 * sig ** 2)).mean()
        target = torch.full((count_logits.shape[0],), int(sources_num) - 1, dtype=torch.long, device=count_logits.device)
        loss = loss + self.nll_weight * nll + self.count_loss(count_logits, target)
        return loss, self._count_accuracy(sources_num, source_estimation), None
