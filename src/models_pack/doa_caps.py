"""DoA-Caps: a DESIGN PROTOTYPE (2026-12-15), trained in the pilot (2026-12-15, retrain_150 doacaps).

The idea of the Asilomar 2026 talk "Deep Beamforming with Capsule Networks" (Alanko, Kuikka, Ollila, Vorobyov; no
public text yet), built on capsule networks with routing by agreement (Sabour, Frosst, Hinton, 2017, arXiv 1710.09829)
and fitted to this project. DoAFormer-Lite's tokens and encoder are kept; its decoder is replaced by capsules: every
token splits into primary capsules, each votes for every source capsule, and routing by agreement settles which
tokens describe which source. A source capsule's length says whether the source is there; its heads give the angle,
its uncertainty and beamformer weights that separate the source from its coherent echo (trained towards the
zero-forcing rows of the steering matrix's pseudo-inverse, where MVDR cancels itself). A physics decoder rebuilds the
covariance from the angles: CapsNet's reconstruction loss, made the array model.

Trained in the pilot by deck/retrain_150.py doacaps, one checkpoint per domain, its encoder warm-started from Lite's
(so it trains longer than Lite in all); doacaps --phys-weight 0 --suffix _phys0 is the physics-loss ablation. The
readout is DoAFormer-Lite's MAP search (map_readout), its settings tuned on validation per checkpoint
(<weights>_tune.json). The design deck (deck/build_swincaps_deck.py, data from deck/swincaps_data.py) counts its
weights, times it and draws its parts from this code.
"""
import numpy as np
import torch
import torch.nn as nn

from src.models_pack.doa_former_lite import DoAFormerLite
from src.models_pack.doa_swin import map_readout
from src.system_model import SystemModel

EPS = 1e-12          # guards the squash's division at a zero vector


def squash(s, dim=-1):
    """Sabour et al.'s squash: the direction kept, the length mapped to ||s||^2 / (1 + ||s||^2) < 1."""
    n2 = (s * s).sum(dim, keepdim=True)
    return n2 / (1 + n2) * s / torch.sqrt(n2 + EPS)


class DoACaps(DoAFormerLite):
    """Lite's tokens and encoder, then primary capsules, routing by agreement to source capsules, and their heads."""

    def __init__(self, system_model: SystemModel, d_model: int = 32, nhead: int = 4, num_encoder_layers: int = 3,
                 dim_feedforward: int = 64,
                 caps_per_token: int = 4,       # primary capsules per token
                 caps_dim: int = 8,             # values per primary capsule
                 n_src_caps: int = 2,           # source capsules: the most sources a scene holds
                 src_caps_dim: int = 16,        # values per source capsule
                 routing_iters: int = 3,        # Sabour et al.'s routing iterations
                 w_init_std: float = 0.1,       # the vote transforms' initial spread
                 presence_th: float = 0.5,      # a source capsule longer than this counts as a source (M unknown)
                 # training (the pilot, 2026-12-15): Sabour et al.'s margin loss on the capsule lengths, the w head's
                 # relative misfit to its zero-forcing target and the physics decoder's loss, each against the angle loss
                 margin_pos: float = 0.9, margin_neg: float = 0.1, margin_lambda: float = 0.5,
                 margin_weight: float = 1.0, w_weight: float = 1.0, phys_weight: float = 1.0,
                 **lite_kw):
        super().__init__(system_model, d_model=d_model, nhead=nhead, num_encoder_layers=num_encoder_layers,
                         num_decoder_layers=1, dim_feedforward=dim_feedforward, **lite_kw)
        # The capsules replace Lite's decoder, queries and heads: delete them so they hold no weights.
        del self.decoder, self.query_embed, self.angle_head, self.sigma_head, self.count_head
        n_tok = self.pos_embed.shape[0]
        self.n_prim, self.caps_dim, self.routing_iters, self.presence_th = n_tok * caps_per_token, caps_dim, routing_iters, presence_th
        self.primary = nn.Linear(d_model, caps_per_token * caps_dim)
        self.W = nn.Parameter(torch.randn(self.n_prim, n_src_caps, src_caps_dim, caps_dim) * w_init_std)
        self.angle_head = nn.Linear(src_caps_dim, 1)
        self.sigma_head = nn.Linear(src_caps_dim, 1)
        self.w_head = nn.Linear(src_caps_dim, 2 * self.N)      # complex beamformer weights, [Re | Im]
        self.last_caps = None
        self.margin = (margin_pos, margin_neg, margin_lambda)
        self.margin_weight, self.w_weight, self.phys_weight = margin_weight, w_weight, phys_weight

    def capsules(self, x):
        """Snapshots [B, N, T] -> source capsules v [B, J, src_caps_dim]; keeps the routing in last_caps."""
        B = x.shape[0]
        memory = self.encoder(self.input_norm(self.input_proj(self._tokens(x))) + self.pos_embed.unsqueeze(0))
        u = squash(self.primary(memory).reshape(B, self.n_prim, self.caps_dim))           # [B, I, caps_dim]
        uhat = torch.einsum("ijek,bik->bije", self.W, u)                                   # [B, I, J, src_caps_dim]
        b = torch.zeros(uhat.shape[:3], dtype=uhat.dtype, device=x.device)
        coupling = []
        for r in range(self.routing_iters):
            c = b.softmax(dim=2)                                                           # each capsule splits its vote
            v = squash((c.unsqueeze(-1) * uhat).sum(dim=1))                                # [B, J, src_caps_dim]
            coupling.append(c)
            if r < self.routing_iters - 1:
                b = b + (uhat * v.unsqueeze(1)).sum(-1)                                    # agreement raises the logit
        self.last_caps = dict(memory=memory, u=u, uhat=uhat, coupling=torch.stack(coupling, 1), v=v)
        return v

    def heads(self, v):
        """Per source capsule: presence ||v||, angle mu and sigma [rad], beamformer weights w [B, J, N] complex."""
        mu = (torch.tanh(self.angle_head(v).squeeze(-1)) * self.angle_scale).to(torch.float64)
        u = torch.sigmoid(self.sigma_head(v).squeeze(-1)).to(torch.float64)
        sig = torch.exp(self.log_sig_lo + (self.log_sig_hi - self.log_sig_lo) * u)
        wr = self.w_head(v)
        return v.norm(dim=-1), mu, sig, torch.complex(wr[..., :self.N], wr[..., self.N:])

    def forward(self, x, M):
        """Angles [B, M] (radians: the MAP readout in eval, the capsules' own in training), presence [B, J] and
        the M chosen capsules' beamformer weights [B, M, N]."""
        pres, mu, sig, w = self.heads(self.capsules(x))
        k = pres.argsort(dim=1, descending=True)[:, :M]                                    # the M longest capsules
        mu, sig = mu.gather(1, k), sig.gather(1, k)
        self.last_sigma = sig
        w = w.gather(1, k.unsqueeze(-1).expand(-1, -1, w.shape[-1]))
        if self.training or not self.use_map:
            return mu, pres, w
        return map_readout(self, x.to(torch.complex128), mu, sig), pres, w

    def steer(self, theta):
        """Steering vectors [B, N, M] at azimuths theta [B, M] (rad), linear between the readout grid's atoms, so a
        loss through them has a gradient in theta."""
        pos = ((theta - self.map_grid0) / self.map_step).clamp(0, self.map_grid.shape[0] - 1 - 1e-9)
        i0 = pos.floor().long()
        f = (pos - i0).unsqueeze(1)
        A = self.map_A
        return (1 - f) * A[:, i0].permute(1, 0, 2) + f * A[:, i0 + 1].permute(1, 0, 2)

    def physics_decoder(self, x, theta):
        """Training only: the covariance rebuilt from the angles, R_phys = P_A R P_A + eta I with
        eta = tr(P_A^perp R) / (N - M) (least-squares sources and noise at theta), and the loss
        ||R - R_phys||_F^2 / ||R||_F^2."""
        x = x.to(torch.complex128)
        R = torch.einsum("bnt,bmt->bnm", x, x.conj()) / x.shape[-1]
        A = self.steer(theta.to(torch.float64))
        PA = A @ torch.linalg.pinv(A)
        N, M = A.shape[1], A.shape[2]
        eye = torch.eye(N, dtype=R.dtype, device=R.device)
        eta = torch.einsum("bnn->b", (eye - PA) @ R).real / (N - M)
        Rp = PA @ R @ PA + eta[:, None, None] * eye
        loss = ((R - Rp).abs() ** 2).sum((1, 2)) / (R.abs() ** 2).sum((1, 2))
        return Rp, eta, loss


    def training_step(self, batch):
        """Lite's angle loss (RMSPE) and sigma NLL on the M longest capsules, plus the margin loss (those M long, the
        rest short), the w head against the zero-forcing weights at the matched true angles, and the physics loss at
        the capsules' own angles."""
        x, sources_num, angles = self._prepare_batch(batch)
        M = int(sources_num)
        pres, mu_a, sig_a, w_a = self.heads(self.capsules(x))
        k = pres.argsort(dim=1, descending=True)[:, :M]
        mu, sig = mu_a.gather(1, k), sig_a.gather(1, k)
        w = w_a.gather(1, k.unsqueeze(-1).expand(-1, -1, w_a.shape[-1]))
        loss = self.criterion(mu, angles)
        tgt = angles.to(torch.float64)
        if M == 2:                                              # the better of the two pairings, as Lite's NLL
            swap = ((mu - tgt) ** 2).sum(1) > ((mu - tgt.flip(1)) ** 2).sum(1)
            tgt = torch.where(swap[:, None], tgt.flip(1), tgt)
        nll = (torch.log(sig) + (mu.detach() - tgt) ** 2 / (2 * sig ** 2)).mean()
        mp, mn, lam = self.margin
        T = torch.zeros_like(pres).scatter_(1, k, 1.0)
        margin = (T * torch.relu(mp - pres) ** 2 + lam * (1 - T) * torch.relu(pres - mn) ** 2).sum(1).mean()
        wzf = torch.linalg.pinv(self.steer(tgt)).conj()                                   # [B, M, N]: row m = w_m
        w_loss = ((w.to(wzf.dtype) - wzf).abs() ** 2).sum((1, 2)) / (wzf.abs() ** 2).sum((1, 2))
        phys = self.physics_decoder(x, mu)[2]
        loss = (loss + self.nll_weight * nll + self.margin_weight * margin + self.w_weight * w_loss.mean()
                + self.phys_weight * phys.mean())
        return loss, 0, None

    @torch.no_grad()
    def validation_step(self, batch):
        x, sources_num, angles = self._prepare_batch(batch)
        return self.criterion(self(x, sources_num)[0], angles), 0


def zf_weights(A):
    """The w head's training target: w_m = conj(row m of A^+), so w_m^H a(theta_k) = 1 if k = m, else 0 (zero-forcing,
    the LCMV beamformer that passes its own source and nulls the other)."""
    return np.linalg.pinv(A).conj().T


def mvdr_weights(R, A, diag_load=1e-6):
    """MVDR towards each column of A: R^-1 a / (a^H R^-1 a), R loaded by diag_load I as cArray.Calc_DOA_MVDR's Rxx_fb
    (see doa_swin.mvdr_spectrum). On a coherent pair it keeps a(theta_m) at gain 1 but uses the echo to cancel its own
    source."""
    Ri = np.linalg.inv(R + diag_load * np.eye(R.shape[0]))
    RA = Ri @ A
    return RA / np.real(np.sum(A.conj() * RA, axis=0))[None]
