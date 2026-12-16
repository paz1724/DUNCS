"""DoA-Swin: a DESIGN PROTOTYPE (2026-12-15); DoASwinNet below trains it in the pilot (2026-12-15, retrain_150 doaswin).

The idea of the Asilomar 2026 talk "Shifted-Window Transformer-Based Direction-of-Arrival Estimation in Low-SNR
Regimes" (Linan, Ratnarajah; no public text yet), built on the Swin transformer (Liu et al., 2021, arXiv 2103.14030)
and fitted to this project's 5-element array. A 5x5 covariance fits inside one Swin window, where windowed attention is
plain global attention (what DoAFormer-Lite already does). So the windows run along the ANGLE axis instead: the input
is three classical spectra of the snapshots on one angle grid, the windows are angle bands, shifted windows let
neighbouring bands exchange information, and merging halves the angle resolution stage by stage.

Trained in the pilot by deck/retrain_150.py: doaswin (run 2), doaswincov (step B, cov_channels), doaswintok (step C,
cov_token) and doaswintok0 (step C without M, token_count=False), one checkpoint per domain. The readout is
DoAFormer-Lite's MAP search (map_readout), its settings tuned on validation per checkpoint (<weights>_tune.json).
The design deck (deck/build_swincaps_deck.py, data from deck/swincaps_data.py) counts its weights, times it, and draws
its masks, receptive fields and training targets from this code.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.methods_pack.hof_doa import bf_spectrum, unit_norm_steering
from src.models_pack.doa_former_lite import map_refine_c2f, DoAFormerLite
from src.models_pack.doa_former import _unit_fro
from src.models_pack.parent_model import ParentModel
from src.metrics.criterions import set_criterions


# ---------------------------------------------------------------- the input: three classical spectra
def inv_chol(R):
    """cMath.Inv_chol: inv(L)^H inv(L) from R = L L^H, pinv(R) when the Cholesky factorisation fails."""
    try:
        Li = np.linalg.inv(np.linalg.cholesky(R))
        return Li.conj().T @ Li
    except np.linalg.LinAlgError:
        return np.linalg.pinv(R)


def mvdr_spectrum(x, Af, diag_load=1e-6):
    """cArray.Calc_DOA_MVDR's power spectrum without smoothing (sAlg.bSmooth false): 1 / Re(a^H R^-1 a) on the
    unit-norm atoms Af. cArray inverts Rxx_fb = x x^H / L + diag_load I: cMath.Signal_And_Noise_Decomposition rebuilds
    it as Rss + Rnn with Rss loaded by 1e-6 I (MATLAB reference check, 2026-12-15: without it, 2e-5 dB apart)."""
    R = x @ x.conj().T / x.shape[1] + diag_load * np.eye(x.shape[0])
    return 1.0 / np.real(np.sum(Af.conj() * (inv_chol(R) @ Af), axis=0))


def music_spectrum(x, Af, M):
    """HofDOA.music's spectrum before its level shift: 1 / ||E_n^H a||^2, E_n the N - M weakest eigenvectors."""
    R = x @ x.conj().T / x.shape[1]
    d, E = np.linalg.eigh(R)
    En = E[:, np.argsort(d, kind="stable")[::-1]][:, M:]
    return 1.0 / np.sum(np.abs(Af.conj().T @ En) ** 2, axis=1)


def swin_input(x, M, Af, az_deg, n_pad, floor_db=30.0):
    """The network's input [4, G + n_pad]: beamscan, MVDR and MUSIC spectra in dB, each relative to its own peak,
    clipped at -floor_db and divided by floor_db (so in [-1, 0]), then sin(theta), so each bin knows its angle.
    The n_pad bins past the last angle (to a whole number of windows) hold the floor, -1, and their own sin(theta)."""
    rows = []
    for s in (bf_spectrum(x, Af), mvdr_spectrum(x, Af), music_spectrum(x, Af, M)):
        db = 10 * np.log10(s)
        rows.append(np.concatenate([np.maximum(db - db.max(), -floor_db) / floor_db, -np.ones(n_pad)]))
    step = float(az_deg[1] - az_deg[0])
    az = np.concatenate([az_deg, az_deg[-1] + step * np.arange(1, n_pad + 1)])
    rows.append(np.sin(np.deg2rad(az)))
    return np.stack(rows)


# ---------------------------------------------------------------- windows along the angle axis
def window_labels(L, window, shift):
    """Region of each position after the cyclic shift by `shift`: the last window then holds bins from both ends of
    the axis, which must not attend to each other (Swin's shifted-window mask, in one dimension)."""
    lab = np.zeros(L, int)
    if shift:
        lab[L - window:L - shift] = 1
        lab[L - shift:] = 2
    return lab


def window_mask(L, window, shift):
    """[L / window, window, window]: True where attention is blocked, per window of the (shifted) axis."""
    lab = window_labels(L, window, shift).reshape(-1, window)
    return lab[:, :, None] != lab[:, None, :]


def attention_reach(L, window, shift):
    """[L, L], in the axis' own order: True where position i can attend to position j in one block."""
    pos = np.roll(np.arange(L), -shift)              # after torch.roll(h, -shift), position p holds bin pos[p]
    lab = window_labels(L, window, shift)
    win = np.arange(L) // window
    reach = np.zeros((L, L), bool)
    reach[pos[:, None], pos[None, :]] = (win[:, None] == win[None, :]) & (lab[:, None] == lab[None, :])
    return reach


class WindowAttention(nn.Module):
    """Multi-head self-attention inside each window, with one learned bias per relative offset and head."""

    def __init__(self, dim, heads, window):
        super().__init__()
        self.heads, self.window = heads, window
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros(2 * window - 1, heads))
        i = torch.arange(window)
        self.register_buffer("rel_idx", i[:, None] - i[None, :] + window - 1, persistent=False)

    def forward(self, x, blocked=None, g=None):
        """x [B * n_windows, window, C]; blocked [n_windows, window, window] bool (shifted blocks only).
        g [B, C], the normed covariance token (step C): one more key and value in every window of its scene, with no
        position bias and never blocked."""
        Bw, W, C = x.shape
        q, k, v = self.qkv(x).reshape(Bw, W, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) * self.scale + self.rel_bias[self.rel_idx].permute(2, 0, 1)[None]
        if blocked is not None:
            nW = blocked.shape[0]
            att = att.view(Bw // nW, nW, self.heads, W, W).masked_fill(blocked[None, :, None], float("-inf"))
            att = att.view(Bw, self.heads, W, W)
        if g is not None:
            B = g.shape[0]
            kv = self.qkv(g)[:, C:].reshape(B, 2, self.heads, 1, C // self.heads).repeat_interleave(Bw // B, dim=0)
            att = torch.cat([att, (q @ kv[:, 0].transpose(-2, -1)) * self.scale], dim=-1)    # [Bw, heads, W, W + 1]
            v = torch.cat([v, kv[:, 1]], dim=2)
        return self.proj((att.softmax(-1) @ v).transpose(1, 2).reshape(Bw, W, C))

    def token_weights(self, g, h):
        """Step C: the token's attention over every token of the stage and itself, [B, heads, L + 1] (the last
        column is itself). g [B, C] and h [B, L, C], both normed."""
        B, L, C = h.shape
        d = C // self.heads
        q = self.qkv(g)[:, :C].reshape(B, self.heads, 1, d)
        k = self.qkv(torch.cat([h, g[:, None]], dim=1))[..., C:2 * C].reshape(B, L + 1, self.heads, d).transpose(1, 2)
        return ((q @ k.transpose(-2, -1)) * self.scale).softmax(-1).squeeze(2)

    def token_read(self, g, h):
        """Step C: what the token reads from every token of the stage and itself, [B, C], with this attention's own
        weights. g [B, C] and h [B, L, C], both normed."""
        B, L, C = h.shape
        v = self.qkv(torch.cat([h, g[:, None]], dim=1))[..., 2 * C:].reshape(B, L + 1, self.heads, C // self.heads)
        out = torch.einsum("bhl,blhd->bhd", self.token_weights(g, h), v)
        return self.proj(out.reshape(B, C))


class SwinBlock1D(nn.Module):
    """Pre-norm Swin block on an angle axis of L tokens: (shifted-)window attention, then a two-layer MLP."""

    def __init__(self, dim, heads, window, shift, mlp_ratio, L):
        super().__init__()
        self.window, self.shift = window, shift
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, heads, window)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim))
        self.register_buffer("blocked", torch.as_tensor(window_mask(L, window, shift)) if shift else None,
                             persistent=False)

    def forward(self, x, g=None):
        """x [B, L, C] -> x. With the covariance token g [B, C] (step C) -> (x, g): the windows read g and g reads
        every token of the stage, both from this block's input, with this block's own norms, attention and MLP."""
        B, L, C = x.shape
        h = self.norm1(x)
        gn = None if g is None else self.norm1(g)
        if g is not None:
            g = g + self.attn.token_read(gn, h)
        if self.shift:
            h = torch.roll(h, -self.shift, dims=1)
        h = self.attn(h.reshape(B * L // self.window, self.window, C), self.blocked, gn).reshape(B, L, C)
        if self.shift:
            h = torch.roll(h, self.shift, dims=1)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x if g is None else (x, g + self.mlp(self.norm2(g)))


class PatchMerge1D(nn.Module):
    """Neighbouring tokens 2k and 2k+1 concatenated, normalised and projected back to the width: half the tokens."""

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(2 * dim)
        self.reduce = nn.Linear(2 * dim, dim)

    def forward(self, x):
        B, L, C = x.shape
        return self.reduce(self.norm(x.reshape(B, L // 2, 2 * C)))


# ---------------------------------------------------------------- the network
class DoASwin(nn.Module):
    """Spectra in, per last-stage token a presence logit, an angle and an uncertainty out; M given picks the M
    tokens of highest presence and map_readout polishes their angles."""

    def __init__(self, n_bins=281, in_ch=4, dim=32, depths=(2, 2, 2), heads=4, window=8, mlp_ratio=2,
                 bin_deg=0.5,                   # input grid spacing
                 lo_deg=-70.0,                  # first bin's azimuth (the bench's search cone)
                 n_count=2,                     # count classes {1, 2}, as DoAFormer-Lite's head (unused: M is given)
                 offset_tokens=1.0,             # a token's angle may move this many token widths off its centre
                 min_sep_deg=3.0,               # picked tokens at least this far apart (Hof's minDistDoaCluster)
                 sigma_min_deg=0.05, sigma_max_deg=30.0,    # sigma head range, as DoAFormer-Lite's
                 cov_token_n=0,                 # step C: the array's N for a covariance token; 0 = no token
                 token_count=True):             # step C: the token also gets the one-hot of M (False: its ablation)
        super().__init__()
        self.global_token = cov_token_n > 0
        if self.global_token:                   # input: N^2 reals of the Hermitian covariance, then the one-hot of M
            self.token_embed = nn.Linear(cov_token_n ** 2 + (n_count if token_count else 0), dim)
            self.token_norm = nn.LayerNorm(dim)
        unit = window * 2 ** (len(depths) - 1)
        self.n_bins, self.window, self.bin_deg, self.lo_deg = n_bins, window, bin_deg, lo_deg
        self.L0 = -(-n_bins // unit) * unit          # padded to whole windows at every stage
        self.n_pad = self.L0 - n_bins
        self.embed = nn.Linear(in_ch, dim)
        self.embed_norm = nn.LayerNorm(dim)
        self.stages, self.merges, self.stage_len = nn.ModuleList(), nn.ModuleList(), []
        L = self.L0
        for s, depth in enumerate(depths):
            self.stage_len.append(L)
            self.stages.append(nn.ModuleList([SwinBlock1D(dim, heads, window, window // 2 if b % 2 else 0, mlp_ratio, L)
                                              for b in range(depth)]))
            if s < len(depths) - 1:
                self.merges.append(PatchMerge1D(dim))
                L //= 2
        self.bins_per_token = self.L0 // L
        self.tok_deg = bin_deg * self.bins_per_token
        self.norm = nn.LayerNorm(dim)
        self.presence_head = nn.Linear(dim, 1)
        self.offset_head = nn.Linear(dim, 1)
        self.sigma_head = nn.Linear(dim, 1)
        self.count_head = nn.Linear(dim, n_count)
        centre = lo_deg + bin_deg * (self.bins_per_token * np.arange(L) + (self.bins_per_token - 1) / 2)
        self.register_buffer("centre", torch.as_tensor(np.deg2rad(centre)), persistent=False)
        self.n_valid = int(np.sum(lo_deg + bin_deg * self.bins_per_token * np.arange(L) <= lo_deg + bin_deg * (n_bins - 1)))
        self.offset_rad = float(np.deg2rad(offset_tokens * self.tok_deg))
        self.min_sep_tok = max(1, int(np.ceil(min_sep_deg / self.tok_deg)))
        self.log_sig_lo, self.log_sig_hi = float(np.log(np.deg2rad(sigma_min_deg))), float(np.log(np.deg2rad(sigma_max_deg)))

    def forward(self, s, t=None):
        """s [B, in_ch, L0] (swin_input) -> presence logits, angles [rad], sigmas [rad] per last-stage token [B, L],
        and count logits [B, n_count]. t [B, N^2 + n_count]: the covariance token's input (step C), else None."""
        assert (t is not None) == self.global_token, "the covariance token's input goes with cov_token_n > 0"
        h = self.embed_norm(self.embed(s.transpose(1, 2)))
        g = self.token_norm(self.token_embed(t)) if self.global_token else None
        for k, blocks in enumerate(self.stages):
            for blk in blocks:
                if g is None:
                    h = blk(h)
                else:
                    h, g = blk(h, g)          # merging below leaves the token as it is
            if k < len(self.merges):
                h = self.merges[k](h)
        h = self.norm(h)
        pres = self.presence_head(h).squeeze(-1)
        mu = self.centre + self.offset_rad * torch.tanh(self.offset_head(h).squeeze(-1))
        sig = torch.exp(self.log_sig_lo + (self.log_sig_hi - self.log_sig_lo) * torch.sigmoid(self.sigma_head(h).squeeze(-1)))
        return pres, mu, sig, self.count_head(h.mean(dim=1))

    def propose(self, pres, mu, sig, M):
        """The M tokens of highest presence, at least min_sep_tok apart (greedy), among the tokens inside the cone:
        their angles and sigmas [B, M]."""
        p = pres.clone()
        p[:, self.n_valid:] = float("-inf")
        pick = []
        ar = torch.arange(p.shape[1], device=p.device)
        for _ in range(M):
            k = p.argmax(dim=1)
            pick.append(k)
            p = p.masked_fill((ar[None] - k[:, None]).abs() < self.min_sep_tok, float("-inf"))
        k = torch.stack(pick, dim=1)
        return mu.gather(1, k).double(), sig.gather(1, k).double()

    def targets(self, theta_deg):
        """Training targets on the last-stage tokens for one scene's true azimuths: presence 1 at the token whose band
        holds a true angle (else 0), that token's offset theta - centre [deg], and the count."""
        k = np.floor((np.asarray(theta_deg, float) - (self.lo_deg - self.bin_deg / 2)) / self.tok_deg).astype(int)
        pres = np.zeros(self.centre.shape[0])
        pres[k] = 1.0
        off = np.asarray(theta_deg, float) - np.rad2deg(self.centre.cpu().numpy()[k])
        return pres, k, off, len(k)


def receptive_field(model):
    """Per stage [L_s, L0]: which input bins can reach each of its tokens, through the windows and shifted windows
    (the norms and MLPs act per token; merging joins tokens 2k and 2k+1). With the covariance token (step C) every
    token also reads the token, which read every token of the block before."""
    dep = np.eye(model.L0, dtype=bool)
    gdep = np.zeros(model.L0, bool)                  # the bins the token depends on
    out = []
    for s, blocks in enumerate(model.stages):
        L = model.stage_len[s]
        for blk in blocks:
            new = (attention_reach(L, blk.window, blk.shift).astype(np.int64) @ dep.astype(np.int64)) > 0
            if getattr(model, "global_token", False):
                new |= gdep[None]
                gdep = gdep | dep.any(axis=0)
            dep = new
        out.append(dep.copy())
        if s < len(model.merges):
            dep = dep[0::2] | dep[1::2]
    return out


# ---------------------------------------------------------------- the readout, shared with DoAFormer-Lite
def map_readout(ro, x, mu, sig):
    """DoAFormerLite._decode's readout on another network's angles and sigmas [B, M] (radians): ro is a
    DoAFormerLite that holds the tuned readout (its likelihood weights, window, kappa and grid). More than two
    sources: the network's own angles, as Lite's _decode returns them."""
    if mu.shape[1] > 2:
        return mu
    if mu.shape[1] == 1:
        return map_refine_c2f(x, mu, sig, ro.map_A, ro.map_grid, ro.map_beta_single, ro.map_win_single, ro.map_min_gap,
                              coarse=ro.map_coarse, grid0=ro.map_grid0, step=ro.map_step)
    rho = ro.pair_coherence(x, mu)
    lo, hi = (torch.log(b.clamp_min(ro.map_beta_floor)) for b in (ro.map_beta_pair_inc, ro.map_beta_pair_coh))
    beta = torch.exp(lo + (hi - lo) * rho)
    return map_refine_c2f(x, mu, sig, ro.map_A, ro.map_grid, beta, ro.map_win, ro.map_min_gap, ro.map_kappa,
                          coarse=ro.map_coarse, grid0=ro.map_grid0, step=ro.map_step)


# ---------------------------------------------------------------- the pilot: DoA-Swin trained on snapshots
READOUT_TUNED = ("map_beta_single", "map_beta_pair_inc", "map_beta_pair_coh", "map_kappa")   # persistent, tuned
READOUT_FIXED = ("map_grid", "map_A")                                                         # from the system model
READOUT_FLOATS = ("map_win", "map_win_single", "map_beta_floor", "map_min_gap", "map_coarse", "map_grid0", "map_step")


def cov_channels_torch(x, Af, n_pad):
    """Pilot step B (2026-12-16): per angle bin the 2N real channels Re, Im of R_n a(theta), R_n = R / ||R||_F (Lite's
    _unit_fro) and a the unit-norm atom: x [B, N, T] complex128, Af [N, G] -> [B, 2N, G + n_pad] float64, zero on the
    padding bins. Any N bins' atoms span C^N, so the rows together carry the whole covariance, which the three spectra
    do not (why_swin: they show both sources of a pair on 42 % of multipath dev scenes, where Swin ~ Lite)."""
    R = _unit_fro(x @ x.conj().transpose(1, 2) / x.shape[-1])
    Ra = R @ Af                                                   # [B, N, G]
    ch = torch.cat([Ra.real, Ra.imag], dim=1)
    return torch.cat([ch, torch.zeros(ch.shape[0], ch.shape[1], n_pad, dtype=ch.dtype, device=ch.device)], dim=2)


def swin_spectra_torch(x, M, Af, n_pad, floor_db=30.0, diag_load=1e-6):
    """swin_input's three spectrum rows for a batch, in torch: x [B, N, T] complex128, Af [N, G] complex128 (unit-norm
    atoms) -> [B, 3, G + n_pad] float64. The same formulas as bf_spectrum, mvdr_spectrum (inv_chol: the Cholesky
    inverse, pinv where it fails) and music_spectrum; constant factors cancel against each row's own peak."""
    R = x @ x.conj().transpose(1, 2) / x.shape[-1]
    bf = torch.einsum("ng,bnm,mg->bg", Af.conj(), R, Af).real
    Rl = R + diag_load * torch.eye(R.shape[-1], dtype=R.dtype, device=R.device)
    L, info = torch.linalg.cholesky_ex(Rl)
    Ri = torch.cholesky_inverse(L)
    bad = info != 0
    if bool(bad.any()):
        Ri[bad] = torch.linalg.pinv(Rl[bad])
    mv = 1.0 / torch.einsum("ng,bnm,mg->bg", Af.conj(), Ri, Af).real
    _, E = torch.linalg.eigh(R)                                   # ascending: the N - M weakest come first
    En = E[:, :, :E.shape[-1] - M]
    mu = 1.0 / (torch.abs(torch.einsum("ng,bnk->bgk", Af.conj(), En)) ** 2).sum(-1)
    rows = []
    for s in (bf, mv, mu):
        db = 10 * torch.log10(s)
        db = torch.clamp(db - db.max(dim=1, keepdim=True).values, min=-floor_db) / floor_db
        rows.append(torch.cat([db, -torch.ones(db.shape[0], n_pad, dtype=db.dtype, device=db.device)], dim=1))
    return torch.stack(rows, dim=1)


class DoASwinNet(ParentModel):
    """DoA-Swin on snapshots, for training and the bench: the spectra (swin_input's, batched in torch), DoASwin, the
    proposal of M tokens and DoAFormer-Lite's MAP readout. The readout's tuned settings are persistent buffers, as in
    Lite, so deck/retrain_150.py tunes them on validation the same way.

    Training loss (the design deck's block 6): BCE of presence over the tokens inside the cone, plus Lite's angle loss
    (RMSPE) on the angles of the tokens that hold a true source, plus Lite's Gaussian NLL of their sigma on the detached
    angle error.

    The presence BCE is SUMMED over tokens and scenes, as Lite's angle loss is summed over scenes (pilot run 2). Run 1
    averaged it over all 70 x 128 token-scene terms, so the shared trunk barely learned where sources are: on synth
    validation pairs it picked the true tokens (within one) in only 70 % (independent) and 56 % (coherent) of scenes,
    with presence 0.40 / 0.24 at the true tokens below 0.55 / 0.37 at the best other one, while its angles on the
    scenes it picked right scored GOSPA 1.46 / 1.69 deg (Lite overall 2.53 / 2.67).

    Pilot step B (2026-12-16, retrain_150 doaswincov): cov_channels=True adds the covariance itself to the input
    (cov_channels_torch), the test of why run 2 trails Lite on pairs: its spectra often do not show both sources.

    Pilot step C (2026-12-16, retrain_150 doaswintok): cov_token=True adds one covariance token (token_input: R/||R||_F
    and M) that every window reads and that reads every token, in every block (SwinBlock1D): the test of whether B
    trails Lite because its windows see only part of the angle axis at once."""

    def __init__(self, system_model, criterion: str = "rmspe",
                 bce_weight: float = 1.0,       # presence BCE (summed over tokens and scenes) against the angle loss
                 bce_reduction: str = "sum",    # run 1 used "mean": the trunk ignored presence (see above)
                 nll_weight: float = 1.0,       # sigma NLL against the angle loss, as Lite's
                 floor_db: float = 30.0,        # swin_input's dB floor
                 diag_load: float = 1e-6,       # MVDR's loading, cArray's
                 readout_kw: dict = None,       # DoAFormerLite readout settings (its defaults if None)
                 cov_channels: bool = False,    # pilot step B (2026-12-16): add cov_channels_torch's 2N rows
                 cov_token: bool = False,       # pilot step C (2026-12-16): add the covariance token
                 token_count: bool = True,      # step C: M in the token too (False: the ablation, 2026-12-16)
                 **swin_kw):
        super().__init__(system_model, criterion)
        n_el = int(system_model.params.N)
        self.cov_channels = cov_channels
        if cov_channels:
            swin_kw = {**swin_kw, "in_ch": swin_kw.get("in_ch", 4) + 2 * n_el}
        self.cov_token, self.token_count = cov_token, token_count
        if cov_token:
            swin_kw = {**swin_kw, "cov_token_n": n_el, "token_count": token_count}
        self.net = DoASwin(**swin_kw)
        self.criterion = set_criterions(criterion.lower())[0]
        self.bce_weight, self.nll_weight, self.floor_db, self.diag_load = bce_weight, nll_weight, floor_db, diag_load
        self.bce_reduction = bce_reduction
        n = self.net
        az = n.lo_deg + n.bin_deg * np.arange(n.n_bins)
        Af = unit_norm_steering(np.asarray(system_model.steering_vec(np.deg2rad(az)), complex))
        assert Af.shape[0] == n_el, (Af.shape, n_el)
        self.register_buffer("Af", torch.as_tensor(Af, dtype=torch.complex128), persistent=False)
        az_pad = np.concatenate([az, az[-1] + n.bin_deg * np.arange(1, n.n_pad + 1)])
        self.register_buffer("sin_row", torch.as_tensor(np.sin(np.deg2rad(az_pad))), persistent=False)
        # Lite's readout, built by Lite's own constructor (its defaults, its grid): only its buffers are kept
        ro = DoAFormerLite(system_model, **(readout_kw or {}))
        for k in READOUT_TUNED:
            self.register_buffer(k, getattr(ro, k).detach().clone())
        for k in READOUT_FIXED:
            self.register_buffer(k, getattr(ro, k).detach().clone(), persistent=False)
        for k in READOUT_FLOATS:
            setattr(self, k, getattr(ro, k))
        self.use_map = True
        self.last_sigma = None

    pair_coherence = DoAFormerLite.pair_coherence        # reads only the readout's grid and dictionary

    def get_model_params(self):
        return f"swin_dim={self.net.embed.out_features}"

    def spectra(self, x, M):
        """The network's input [B, 4, L0] float32 from snapshots [B, N, T]; [B, 4 + 2N, L0] with cov_channels (step B:
        the covariance rows after the four of the design, so those keep their meaning)."""
        xc = x.to(torch.complex128)
        s = swin_spectra_torch(xc, M, self.Af, self.net.n_pad, self.floor_db, self.diag_load)
        sin = self.sin_row.to(s.dtype)[None, None].expand(s.shape[0], 1, -1)
        rows = [s, sin] + ([cov_channels_torch(xc, self.Af, self.net.n_pad)] if self.cov_channels else [])
        return torch.cat(rows, dim=1).float()

    def token_input(self, x, M):
        """Step C, the covariance token's input [B, N^2 + n_count] float32 from snapshots [B, N, T]: the diagonal of
        R/||R||_F, the real and imaginary parts of its upper triangle (N^2 reals hold the Hermitian R), the one-hot of M
        (left out with token_count=False)."""
        xc = x.to(torch.complex128)
        R = _unit_fro(xc @ xc.conj().transpose(1, 2) / xc.shape[-1])
        iu = torch.triu_indices(R.shape[1], R.shape[1], 1, device=R.device)
        up = R[:, iu[0], iu[1]]
        oh = F.one_hot(torch.full((R.shape[0],), M - 1, device=R.device), self.net.count_head.out_features)
        parts = [R.diagonal(dim1=1, dim2=2).real, up.real, up.imag] + ([oh.to(up.real.dtype)] if self.token_count else [])
        return torch.cat(parts, dim=1).float()

    def trunk(self, x, M):
        """DoASwin on snapshots x [B, N, T]: its spectra input, and the covariance token's with cov_token."""
        return self.net(self.spectra(x, M), self.token_input(x, M) if self.cov_token else None)

    def forward(self, x, sources_num=None, phase="train"):
        """Angles [B, M] (radians: the MAP readout in eval, the picked tokens' own in training) and the presence logits."""
        M = int(sources_num)
        pres, mu_t, sig_t, _ = self.trunk(x, M)
        mu, sig = self.net.propose(pres, mu_t, sig_t, M)
        self.last_sigma = sig
        if self.training or not self.use_map:
            return mu, pres
        return map_readout(self, x.to(torch.complex128), mu, sig), pres

    def target_tokens(self, theta):
        """DoASwin.targets' token index for each true angle theta [B, M] (radians), in torch, inside the cone."""
        n = self.net
        k = torch.floor((torch.rad2deg(theta) - (n.lo_deg - n.bin_deg / 2)) / n.tok_deg).long()
        return k.clamp(0, n.n_valid - 1)

    def training_step(self, batch):
        x, sources_num, angles = self._prepare_batch(batch)
        M = int(sources_num)
        pres, mu_t, sig_t, _ = self.trunk(x, M)
        k = self.target_tokens(angles.to(torch.float64))                                # [B, M]
        tgt = torch.zeros_like(pres).scatter_(1, k, 1.0)
        nv = self.net.n_valid
        bce = nn.functional.binary_cross_entropy_with_logits(pres[:, :nv], tgt[:, :nv], reduction=self.bce_reduction)
        mu, sig = mu_t.gather(1, k).double(), sig_t.gather(1, k).double()
        th = angles.to(torch.float64)
        loss = self.criterion(mu, th)
        nll = (torch.log(sig) + (mu.detach() - th) ** 2 / (2 * sig ** 2)).mean()
        return loss + self.bce_weight * bce + self.nll_weight * nll, 0, None

    @torch.no_grad()
    def validation_step(self, batch):
        x, sources_num, angles = self._prepare_batch(batch)
        return self.criterion(self(x, sources_num)[0], angles), 0
