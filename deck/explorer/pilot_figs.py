"""Block figures of the Swin/Caps pilot designs' algorithm tabs in the DoA Explorer (Task 67, 2026-12-17).

The user approved "trained figures": the design deck's block slides show the UNTRAINED prototypes
(deck/swincaps_data.py), so these figures redraw each block on the chosen pair scene with the TRAINED checkpoint of
the scene's domain (engine.NETS), through the networks' own code. Model-free pieces (the three spectra, the windows,
masks and receptive fields of the architecture, the truth's split of each token) come from deck/swincaps_data.py's
own functions. Every network number is asserted against the network's forward (its angles, its MAP pick, its
presence), so a plot cannot drift from what the run scores.

draw(alg, names, scene, folder) is called by debug.block_figs inside the runner's lock; names are the tab's figure
names (blocks.json). Pair scenes only: the caller picks a pair scene.
"""
import inspect

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

import deck.eval_150 as E
import deck.swincaps_data as SD
from deck.explorer import engine as X
from src.models_pack.doa_swin import DoASwin
from src.models_pack.doa_caps import squash, zf_weights, mvdr_weights

INK = "#1C2129"
C_BF, C_MV, C_MU, C_ZF, C_GT = "#1F4E79", "#C0392B", "#7D3C98", "#2D8A4E", "#555555"   # the network: its own colour
C_OUT = "#D5D8DC"          # MAP maps: the window outside the ±κσ box, where the MAP does not search
MK_EVERY = 100                      # one marker per 10 deg on the 0.1-deg grid (the deck's)
DPI = 150
TOL_DEG = 1e-6                      # a network's angles recomputed here against its forward [deg]
ZOOM_DEG = 12.0                     # zoomed plots: the truth +/- this
REFINE_DB = 1.0                     # Swin A's fit plot: dB below the peak shown (the 5-element beam is broad)
REFINE_MASK_DEG = 1.0               # ... masked around the other source, where a(theta)'s projection vanishes
BIN_DEG = inspect.signature(DoASwin.__init__).parameters["bin_deg"].default   # the Swin input grid [deg]
GAP_MIN = min(v[1] for v in E.SCEN.values() if v[0] == 2)    # the bench's smallest pair gap [deg]


# ---------------------------------------------------------------- the scene and the network's own outputs
def _xt(x):
    return torch.tensor(x, dtype=torch.complex128, device=E.device)[None]


def _sel():
    H = E.HOF["music"]
    return H, (np.abs(H.az) <= E.FRONT[1]) & np.isclose(np.round(H.az / BIN_DEG) * BIN_DEG, H.az)


def _arch(sc):
    """The Swin architecture's model-free data (windows, masks, receptive fields, token centres, the truth's
    targets, the input rows) on the scene and its low-SNR replay: swincaps_data._swin."""
    H, sel = _sel()
    return SD._swin(E, np, torch, sc, H, sel)


def _picks(n, pres, M):
    """DoASwin.propose's greedy pick, as indices (to mark the picked tokens)."""
    p = np.asarray(pres, float).copy()
    p[n.n_valid:] = -np.inf
    out = []
    for _ in range(M):
        k = int(np.argmax(p))
        out.append(k)
        p[np.abs(np.arange(len(p)) - k) < n.min_sep_tok] = -np.inf
    return np.array(out)


def swin_out(net, x, M):
    """The trained Swin's presence per last-stage token (probability), its per-token angle and sigma, and the M
    picked tokens' angles and sigmas [deg], asserted equal to the network's own angles (eval_150.md_raw)."""
    n = net.net
    with torch.no_grad():
        pres, mu_t, sig_t, _ = net.trunk(_xt(x), M)
    pres = pres[0].cpu().numpy().astype(float)
    k = _picks(n, pres, M)
    mu_t, sig_t = np.rad2deg(mu_t[0].cpu().numpy().astype(float)), np.rad2deg(sig_t[0].cpu().numpy().astype(float))
    mu = E.md_raw(net, x, M)
    assert np.allclose(mu_t[k], mu, atol=1e-4), (mu_t[k], mu)
    return dict(p=1 / (1 + np.exp(-pres)), mu_t=mu_t, sig_t=sig_t, k=k, mu=mu_t[k], sig=sig_t[k],
                centre=np.rad2deg(n.centre.cpu().numpy()), n_valid=n.n_valid)


def map_field(net, x, M):
    """The MAP readout's cost over the pair window around the network's two angles, map_joint_refine's formula (as
    deck/interview_deep_data._lite draws it for Lite), for any network holding Lite's readout buffers. Asserted to pick
    the network's own MAP estimate (eval_150.md_)."""
    mu = E.md_raw(net, x, M)
    sig = np.rad2deg(net.last_sigma[0].detach().cpu().numpy().astype(float)).ravel()
    est = E.md_(net, x, M)
    R = x @ x.conj().T / x.shape[1]
    with torch.no_grad():
        rho = float(net.pair_coherence(_xt(x), torch.tensor(np.deg2rad(mu), dtype=torch.float64, device=E.device)[None])[0])
    grid = np.rad2deg(net.map_grid.cpu().numpy())
    Am = net.map_A.cpu().numpy()
    step = float(grid[1] - grid[0])
    floor = net.map_beta_floor
    bi, bc = float(net.map_beta_pair_inc), float(net.map_beta_pair_coh)
    beta = float(np.exp((1 - rho) * np.log(max(bi, floor)) + rho * np.log(max(bc, floor))))
    trR = float(np.real(np.trace(R)))
    win, kap = float(np.rad2deg(net.map_win)), float(net.map_kappa)
    o = np.argsort(mu)
    mus, sigs = mu[o], np.maximum(sig[o], step)
    ii = [np.flatnonzero(np.abs(grid - c) <= win + 1e-9) for c in mus]
    num = E.fit_pairs(Am[:, ii[0]], Am[:, ii[1]], R)
    t1, t2 = grid[ii[0]][:, None], grid[ii[1]][None, :]
    fitL = x.size * np.log(np.maximum(trR - num, 1e-30))
    prior = (t1 - mus[0]) ** 2 / (2 * sigs[0] ** 2) + (t2 - mus[1]) ** 2 / (2 * sigs[1] ** 2)
    ok = (np.abs(t1 - mus[0]) <= kap * sigs[0] + step / 2) & (np.abs(t2 - mus[1]) <= kap * sigs[1] + step / 2) \
        & (np.abs(np.round((t1 - t2) / step)) >= max(1, round(np.rad2deg(net.map_min_gap) / step)))
    C = np.where(ok, beta * fitL + prior, np.nan)
    jj = np.unravel_index(np.nanargmin(C), C.shape)
    pick = np.array([t1[jj[0], 0], t2[0, jj[1]]])
    assert np.all(np.abs(np.sort(pick) - np.sort(est)) <= step + 1e-9), (pick, est)
    return dict(t1=t1[:, 0], t2=t2[0], C=C, mu=mus, sig=sig[o], pick=pick, est=np.sort(est), beta=beta, rho=rho,
                beta_inc=bi, beta_coh=bc, kappa=kap, win=win)


# ---------------------------------------------------------------- drawing helpers
def _save(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png", dpi=DPI)
    plt.close(fig)


def _truth(ax, gt, label=False):
    for j, t in enumerate(gt):
        ax.axvline(t, color=C_GT, ls="--", lw=1.0, label="truth" if label and j == 0 else None)


def _deg(v):
    return ", ".join(f"{a:.2f}°" for a in np.atleast_1d(v))


def _zoom(ax, gt):
    ax.set_xlim(min(gt) - ZOOM_DEG, max(gt) + ZOOM_DEG)


def _tok_centres(a, L):
    """Centre azimuths of a stage's L tokens [deg], and which start inside the cone (build_swincaps_deck's)."""
    bpt = a["L0"] // L
    return a["lo_deg"] + a["bin_deg"] * (bpt * np.arange(L) + (bpt - 1) / 2), bpt * np.arange(L) < a["n_bins"]


# ---------------------------------------------------------------- the figures, one per block
def f_spectra(c, folder, name):
    sp, gt = c["sp"], c["gt"]
    fl = c["arch"]["floor_db"]
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    for ax, k, ttl in zip(axs, ("hi", "lo"), (f"{c['snr']:.1f} dB (this scene)", f"{SD.LOW_SNR_DB:g} dB (same draws)")):
        s = sp[k]
        for key, col, mk, lab in (("bf", C_BF, "o", "beamscan"), ("mvdr", C_MV, "s", "MVDR"), ("music", C_MU, "^", "MUSIC")):
            ax.plot(s["az"], s[key], color=col, lw=1.4, marker=mk, markevery=MK_EVERY, ms=5, label=lab)
        _truth(ax, gt, label=k == "hi")
        ax.set_ylim(-fl - 5, 2); ax.set_xlim(-E.FRONT[1], E.FRONT[1])
        ax.set_title(ttl, fontsize=10); ax.set_xlabel("azimuth [deg]"); ax.grid(alpha=0.3)
    axs[0].set_ylabel("power below its peak [dB]")
    axs[0].legend(fontsize=8.5, loc="lower left", frameon=False)
    _save(fig, folder, name)
    return {"truth": _deg(gt), "SNR": f"{c['snr']:.1f} dB; replay {SD.LOW_SNR_DB:g} dB"}


def f_input(c, folder, name):
    a = c["arch"]
    fig, axs = plt.subplots(2, 1, figsize=(9.2, 3.8), sharex=True)
    rows = ["beamscan", "MVDR", "MUSIC", "sin(azimuth)"]
    for ax, k, ttl in zip(axs, ("hi", "lo"), (f"{c['snr']:.1f} dB", f"{SD.LOW_SNR_DB:g} dB")):
        im = ax.imshow(a["input"][k], aspect="auto", cmap="viridis", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_yticks(range(4)); ax.set_yticklabels(rows, fontsize=8)
        ax.axvline(a["n_bins"] - 0.5, color="white", lw=1.5, ls="--")
        ax.text(a["n_bins"] + 0.5, 1.5, "pad", color="white", fontsize=8, va="center")
        ax.set_title(ttl, fontsize=9.5, loc="left")
    xt = np.arange(0, a["L0"] + 1, 40)
    axs[1].set_xticks(xt); axs[1].set_xticklabels([f"{a['lo_deg'] + a['bin_deg'] * v:g}" for v in xt])
    axs[1].set_xlabel(f"bin (its azimuth in deg); {a['n_bins']} bins + {a['n_pad']} padding = {a['L0']}")
    fig.colorbar(im, ax=axs, shrink=0.8, label="network input")
    fig.savefig(folder / f"{name}.png", dpi=DPI, bbox_inches="tight"); plt.close(fig)
    return {"rows": "4 per bin (the design's input)", "bins": f"{a['n_bins']} + {a['n_pad']} padding"}


def _bins(ax, a, off, n, y0, h, cols=("#DCEAF8", "#F4E3C1")):
    W = a["window"]
    for w in range(n):
        lo = a["lo_deg"] + a["bin_deg"] * (w * W + off) - a["bin_deg"] / 2
        ax.add_patch(Rectangle((lo, y0), W * a["bin_deg"], h, color=cols[w % 2], lw=0, zorder=0))


def f_windows(c, folder, name):
    a, gt, fl = c["arch"], c["gt"], c["arch"]["floor_db"]
    W, L0 = a["window"], a["L0"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw=dict(width_ratios=[1.7, 1]))
    _bins(a1, a, 0, L0 // W, -fl - 5, fl + 7)
    a1.plot(c["sp"]["hi"]["az"], c["sp"]["hi"]["bf"], color=C_BF, lw=1.4, marker="o", markevery=MK_EVERY, ms=5, label="beamscan")
    _truth(a1, gt, label=True)
    lo_, hi_ = min(gt) - 8, max(gt) + 8
    a1.set_xlim(lo_, hi_); a1.set_ylim(-fl - 5, 2)
    a1.set_xlabel("azimuth [deg]"); a1.set_ylabel("power below peak [dB]")
    a1.set_title(f"windows of {W} bins = {W * a['bin_deg']:g}° (shaded)", fontsize=10)
    a1.legend(fontsize=8.5, frameon=False, loc="lower right")
    k0 = int(np.clip(np.round((lo_ - a["lo_deg"]) / a["bin_deg"]), 0, L0 - 6 * W))
    k0 -= k0 % W
    n = 6 * W
    a2.imshow(a["reach1"][k0:k0 + n, k0:k0 + n], cmap="Greys", interpolation="nearest")
    tk = np.arange(0, n + 1, W) - 0.5
    a2.set_xticks(tk); a2.set_yticks(tk)
    lab = [f"{a['lo_deg'] + a['bin_deg'] * (k0 + v + 0.5):g}" for v in tk]
    a2.set_xticklabels(lab, fontsize=7, rotation=90); a2.set_yticklabels(lab, fontsize=7)
    a2.set_title("may attend (black): one window", fontsize=10)
    a2.set_xlabel("key bin [deg]"); a2.set_ylabel("query bin [deg]")
    _save(fig, folder, name)
    return {"window": f"{W} bins = {W * a['bin_deg']:g}°", "truth": _deg(gt)}


def f_shifted(c, folder, name):
    a, gt = c["arch"], c["gt"]
    W, L0, SH, NB = a["window"], a["L0"], a["shift"], a["n_bins"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw=dict(width_ratios=[1.7, 1]))
    _bins(a1, a, 0, L0 // W, 1.1, 0.8)
    _bins(a1, a, -SH, L0 // W + 1, 0.1, 0.8, cols=("#E2F1E7", "#F6D5D1"))
    a1.text(-E.FRONT[1] - 0.5, 1.5, "W-MSA", ha="right", va="center", fontsize=9)
    a1.text(-E.FRONT[1] - 0.5, 0.5, "SW-MSA", ha="right", va="center", fontsize=9)
    _truth(a1, gt)
    a1.set_xlim(-E.FRONT[1] - 6, max(gt) + 10); a1.set_ylim(0, 2); a1.set_yticks([])
    a1.set_xlabel("azimuth [deg]")
    a1.set_title(f"windows, then windows shifted by {SH} bins (truth dashed)", fontsize=10)
    a2.imshow(a["mask_last"], cmap="Reds", vmin=0, vmax=1.4, interpolation="nearest")
    held = (np.arange(L0 - W, L0) + SH) % L0
    lab = [f"{a['lo_deg'] + a['bin_deg'] * b:g}" + ("*" if b >= NB else "") for b in held]
    a2.set_xticks(range(W)); a2.set_xticklabels(lab, fontsize=7, rotation=90)
    a2.set_yticks(range(W)); a2.set_yticklabels(lab, fontsize=7)
    a2.set_title("last shifted window: blocked (red)", fontsize=10)
    a2.set_xlabel("key bin [deg], * = padding"); a2.set_ylabel("query bin [deg]")
    _save(fig, folder, name)
    return {"shift": f"{SH} bins", "truth": _deg(gt)}


def f_merge(c, folder, name):
    a, gt = c["arch"], c["gt"]
    STL = a["stage_len"]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    st = np.arange(1, len(STL) + 1)
    lo, hi = [r["lo"] for r in a["rf_deg"]], [r["hi"] for r in a["rf_deg"]]
    ax.vlines(st, lo, hi, color=C_BF, lw=6, alpha=0.35)
    ax.plot(st, lo, color=C_BF, marker="v", ls="none", ms=8, label="receptive field, narrowest token")
    ax.plot(st, hi, color=C_BF, marker="^", ls="none", ms=8, label="receptive field, widest token")
    ax.plot(st, a["win_deg"], color=C_MV, marker="s", ls="none", ms=7, label="one window")
    gap = float(np.diff(np.sort(gt))[0])
    ax.axhline(gap, color=C_GT, ls="--", lw=1.1, label=f"this pair's gap ({gap:.1f}°)")
    ax.axhline(GAP_MIN, color=C_ZF, ls=":", lw=1.3, label=f"the bench's smallest gap ({GAP_MIN:g}°)")
    ax.set_xticks(st); ax.set_xticklabels([f"stage {s}\n{n} tokens of {a['bin_deg'] * a['L0'] / n:g}°" for s, n in zip(st, STL)])
    ax.set_ylabel("angle span [deg]"); ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _save(fig, folder, name)
    return {"stage 3 receptive field": f"{lo[-1]:.0f}–{hi[-1]:.0f}°", "pair gap": f"{gap:.1f}°"}


def f_heads(c, folder, name):
    """The trained heads on the scene: presence per last-stage token, the M picked tokens and their angles, against
    the truth's training targets."""
    o, a, gt = c["swin"], c["arch"], c["gt"]
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    ax2 = ax.twinx()
    ax2.plot(c["sp"]["hi"]["az"], c["sp"]["hi"]["bf"], color=C_BF, lw=1.0, alpha=0.45, marker="o", markevery=MK_EVERY,
             ms=4, label="beamscan (context)")
    ax2.set_ylabel("beamscan [dB]", color=C_BF); ax2.set_ylim(-a["floor_db"] - 5, 2)
    v = np.arange(o["n_valid"])
    ax.plot(o["centre"][v], o["p"][v], color=c["color"], marker="o", ms=4, lw=1.2, label=f"{c['name']}: presence π_k (trained)")
    k = a["tgt_k"]
    ax.plot(o["centre"][k], np.ones(len(k)), "D", color=C_ZF, ms=8, mfc="none", mew=1.8, label="target tokens (π* = 1)")
    ax.plot(o["mu"], o["p"][o["k"]], "v", color=INK, ms=9, label="picked tokens, at their μ")
    for m, s in zip(o["mu"], o["sig"]):
        ax.errorbar(m, 1.12, xerr=s, color=INK, capsize=3, lw=1.2)
    ax.text(min(gt) - ZOOM_DEG + 0.5, 1.15, "μ ± σ", fontsize=8)
    _truth(ax, gt, label=True)
    ax.set_ylim(-0.05, 1.25); _zoom(ax, gt)
    ax.set_xlabel("azimuth [deg]"); ax.set_ylabel("presence")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    _save(fig, folder, name)
    return {"truth": _deg(gt), "picked tokens": ", ".join(str(int(t) + 1) for t in o["k"]),
            "target tokens": ", ".join(str(int(t) + 1) for t in k), "μ": _deg(o["mu"]), "σ": _deg(o["sig"])}


def f_map(c, folder, name):
    L, gt = c["map"], c["gt"]
    C = L["C"] - np.nanmin(L["C"])
    fig, ax = plt.subplots(figsize=(5.8, 4.5))
    cs = ax.contourf(L["t2"], L["t1"], np.minimum(C, np.nanpercentile(C, 95)), levels=20, cmap="viridis_r")
    fig.colorbar(cs, ax=ax, label="MAP cost above its minimum")
    extra = []
    if np.isnan(C).any():   # κ finite: the MAP searches only within κσ of the proposal; the rest of the window stays grey
        ax.set_facecolor(C_OUT)
        extra = [Patch(color=C_OUT, label=f"not searched (beyond {L['kappa']:g}σ)")]
        ax.set_xlim(L["t2"][0], L["t2"][-1]); ax.set_ylim(L["t1"][0], L["t1"][-1])
    ax.plot(L["mu"][1], L["mu"][0], "o", mfc="none", mec="white", ms=10, mew=2, label="network proposal (hollow)")
    ax.plot(L["pick"][1], L["pick"][0], "o", color="#F4D03F", mec=INK, ms=9, label="MAP estimate (filled)")
    g = np.sort(gt)
    ax.plot(g[1], g[0], "x", color="#E74C3C", ms=10, mew=2.5, label="truth")
    ax.set_xlabel("second angle [deg]"); ax.set_ylabel("first angle [deg]")
    ax.legend(handles=ax.get_legend_handles_labels()[0] + extra, fontsize=8, loc="lower right", framealpha=0.85)
    ax.set_title(f"{c['name']}: σ = {L['sig'][0]:.2f}°, {L['sig'][1]:.2f}°; β = {L['beta']:.2f}", fontsize=10)
    _save(fig, folder, name)
    return {"μ": _deg(L["mu"]), "σ": _deg(L["sig"]), "MAP estimate": _deg(L["est"]), "truth": _deg(gt),
            "β": f"{L['beta']:.2f} (ρ = {L['rho']:.2f})", "κ": f"{L['kappa']:g}"}


def f_refine(c, folder, name):
    """Swin A's last stage: each angle's concentrated ML fit f_m (the other source held at its refined angle), with
    the network's start and the count-aware ML refine's result (eval_150.ml_refine_count) marked on the curves."""
    x, gt, M = c["x"], c["gt"], len(c["gt"])
    mu = np.sort(c["swin"]["mu"])
    est = np.sort(np.atleast_1d(E.ml_refine_count(x, c["swin"]["mu"], M)))
    R = x @ x.conj().T / x.shape[1]
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    if len(est) == M:
        for m, (col, mk) in enumerate(((C_BF, "o"), (C_MV, "s"))):
            a = np.asarray(E.steer(est[1 - m]))[:, None]
            P = np.eye(len(R)) - a @ a.conj().T / np.real(a.conj().T @ a)
            PA = P @ E.A
            f = np.real(np.sum(PA.conj() * (R @ PA), 0)) / np.maximum(np.real(np.sum(PA.conj() * PA, 0)), 1e-30)
            db = 10 * np.log10(f / f.max())
            db[np.abs(E.MG - est[1 - m]) < REFINE_MASK_DEG] = np.nan      # a(theta) ~ the other's: 0 / 0
            ax.plot(E.MG, db, color=col, lw=1.4, marker=mk, markevery=MK_EVERY // 4, ms=5,
                    label=f"f_{m + 1}(θ): source {m + 1}, the other held at {est[1 - m]:.2f}°")
            at = lambda t: float(np.interp(t, E.MG, np.nan_to_num(db, nan=-REFINE_DB)))
            ax.plot(mu[m], at(mu[m]), "v", color=col, ms=10, mfc="none", mew=2,
                    label="network angle (start)" if m == 0 else None)
            ax.plot(est[m], at(est[m]), "v", color=col, ms=10, mec=INK, label="after the ML refine" if m == 0 else None)
    _truth(ax, gt, label=True)
    _zoom(ax, gt); ax.set_ylim(-REFINE_DB, 0.3)
    ax.set_xlabel("azimuth [deg]"); ax.set_ylabel("fit below its peak [dB]"); ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title(f"concentrated ML fit per source (±{REFINE_MASK_DEG:g}° around the other source masked)", fontsize=10)
    _save(fig, folder, name)
    return {"start μ": _deg(mu), "refined": _deg(est), "truth": _deg(gt)}


def f_channels(c, folder, name):
    """Step B's input on the scene: the 2N covariance channels per bin, and the trained network's presence."""
    net, x, gt, M, a, o = c["net"], c["x"], c["gt"], len(c["gt"]), c["arch"], c["swin"]
    with torch.no_grad():
        s = net.spectra(_xt(x), M)[0].cpu().numpy()
    N = x.shape[0]
    ch = s[4:4 + 2 * N, :a["n_bins"]]
    az = a["lo_deg"] + a["bin_deg"] * np.arange(a["n_bins"])
    fig, (p, q) = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw=dict(width_ratios=[1, 1.15]))
    vmax = float(np.abs(ch).max())
    half = a["bin_deg"] / 2
    im = p.imshow(ch, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest",
                  extent=[az[0] - half, az[-1] + half, 2 * N - 0.5, -0.5])
    p.set_yticks(range(2 * N))
    p.set_yticklabels([f"Re {e + 1}" for e in range(N)] + [f"Im {e + 1}" for e in range(N)], fontsize=9)
    for t in gt:
        p.axvline(t, color="k", lw=1.2, ls="--")
    fig.colorbar(im, ax=p, pad=0.02, label="channel value")
    p.set_xlabel("azimuth [deg]"); p.set_ylabel("channel (part, element)")
    p.set_title(f"(a) The {2 * N} covariance channels", fontsize=11)
    v = np.arange(o["n_valid"])
    q.plot(o["centre"][v], o["p"][v], color=c["color"], marker="^", ms=4, lw=1.2, label=f"presence, {c['name']}")
    q.plot(o["mu"], o["p"][o["k"]], "v", color=INK, ms=9, label="picked tokens, at their μ")
    _truth(q, gt, label=True)
    q.set_xlim(p.get_xlim()); q.set_ylim(0, 1.1)
    q.set_xlabel("azimuth [deg]"); q.set_ylabel("presence"); q.grid(alpha=0.3)
    q.set_title("(b) Presence per token (trained)", fontsize=11)
    q.legend(fontsize=8, loc="upper right")
    _save(fig, folder, name)
    return {"channels": f"{2 * N} per bin", "truth": _deg(gt), "μ": _deg(o["mu"])}


def f_token_start(c, folder, name):
    net, x, M = c["net"], c["x"], len(c["gt"])
    with torch.no_grad():
        t = net.token_input(_xt(x), M)
        g0 = net.net.token_norm(net.net.token_embed(t))[0].cpu().numpy()
    t = t[0].cpu().numpy()
    N = x.shape[0]
    n2, nu = N * N, (N * N - N) // 2
    groups = (("diagonal", 0, N, "#1F4E79", ""), ("Re, above the diagonal", N, N + nu, "#2D8A4E", "//"),
              ("Im, above the diagonal", N + nu, n2, "#C0392B", ".."), ("one-hot of M", n2, len(t), "0.55", "xx"))
    fig, (p, q) = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw=dict(width_ratios=[1.2, 1]))
    for lab, i, j, col, hatch in groups:
        if j > i:
            p.bar(np.arange(i, j), t[i:j], color=col, hatch=hatch, edgecolor="0.3", lw=0.6, label=lab)
    p.axhline(0, color="0.3", lw=0.8)
    p.set_xlabel("token input index"); p.set_ylabel("value"); p.grid(alpha=0.3, axis="y")
    p.set_title(f"(a) The token's {len(t)} inputs", fontsize=11); p.legend(fontsize=8)
    q.bar(np.arange(len(g0)), g0, color=c["color"], hatch="\\\\", edgecolor="0.3", lw=0.6)
    q.axhline(0, color="0.3", lw=0.8)
    q.set_xlabel("feature index"); q.set_ylabel("value"); q.grid(alpha=0.3, axis="y")
    q.set_title(f"(b) The token before block 1 (trained): {len(g0)} values", fontsize=11)
    _save(fig, folder, name)
    return {"inputs": str(len(t)), "width": str(len(g0))}


def f_token_walk(c, folder, name):
    """The trained token block by block (swincaps_data._token_walk, asserted to end in the network's presence), with
    the network moved to the CPU for the walk (it reads its tensors as numpy) and back: the caller holds the runner's
    lock, so no run uses it meanwhile. (A deep copy fails: the system model holds the steering singleton.)"""
    net, x, gt, M, a = c["net"], c["x"], c["gt"], len(c["gt"]), c["arch"]
    dev = next(net.parameters()).device
    try:
        walk = SD._token_walk(np, torch, net.cpu(), torch.tensor(x, dtype=torch.complex128)[None], M)
    finally:
        net.to(dev)
    last = {}
    for r in walk:
        last[r["stage"]] = r
    fig, (p, q) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    r3 = last[max(last)]
    cen, ok = _tok_centres(a, r3["L"])
    p.plot(cen[ok], r3["reads"][:-1][ok], color=c["color"], marker="v", ms=4, lw=1.2, label="share on each token")
    p.axhline(1 / (r3["L"] + 1), color="0.4", ls=":", lw=1.2, label="an even share")
    _truth(p, gt, label=True)
    p.set_xlabel("azimuth [deg]"); p.set_ylabel("share of the token's attention"); p.grid(alpha=0.3)
    p.set_title(f"(a) What the token reads, last block\n(stage {max(last) + 1}; its own share {r3['reads'][-1]:.2f})", fontsize=11)
    p.legend(fontsize=8)
    for (k, r), mk in zip(sorted(last.items()), ("o", "s", "^")):
        cen, ok = _tok_centres(a, r["L"])
        q.plot(cen[ok], r["on_token"][ok], marker=mk, ms=3.5, lw=1.0, markevery=max(1, int(ok.sum()) // 36),
               label=f"stage {k + 1} ({r['L']} tokens)")
    _truth(q, gt)
    q.set_xlabel("azimuth [deg]"); q.set_ylabel("share of a token's attention on the token"); q.grid(alpha=0.3)
    q.set_title("(b) How much each token reads from the token,\neach stage's last block", fontsize=11)
    q.legend(fontsize=8)
    _save(fig, folder, name)
    return {"blocks": str(len(walk)), "token's own share, last block": f"{r3['reads'][-1]:.2f}", "truth": _deg(gt)}


# ---- DoA-Caps
def caps_out(net, x, M, gt, waves):
    """The trained DoA-Caps on the scene: its encoder output, capsules before and after the squash, the last routing
    iteration's coupling, the chosen source capsules' angles, sigmas and beamformers (asserted to be its own angles).
    gt sorted; waves [M, T] in the same (angle) order. The chosen capsules are kept in angle order too."""
    mu_net = E.md_raw(net, x, M)                        # fills last_caps (the MAP readout off)
    lc = net.last_caps
    with torch.no_grad():
        pres, mu, sig, w = net.heads(lc["v"])
        u_pre = net.primary(lc["memory"]).reshape(-1, net.n_prim, net.caps_dim).norm(dim=-1)[0].cpu().numpy()
    pres = pres[0].cpu().numpy()
    k = np.argsort(-pres)[:M]
    mu = np.rad2deg(mu[0].cpu().numpy())[k]
    assert np.allclose(mu, mu_net, atol=1e-4), (mu, mu_net)
    o = np.argsort(mu)                                            # the chosen capsules in angle order, as the truth
    k, mu = k[o], mu[o]
    memory = lc["memory"][0].cpu().numpy()
    n_tok = memory.shape[0]
    cpl = lc["coupling"][0, -1].cpu().numpy()                     # [I, J], the last iteration
    per_tok = cpl[:, k].reshape(n_tok, -1, M).mean(axis=1)        # each token's capsules' mean coupling to the M chosen
    # what routing should find: per token, each true path's share of its power (swincaps_data._caps' formula)
    A = np.stack([np.asarray(E.steer(t)) for t in gt], axis=1)
    T = x.shape[1]
    R = x @ x.conj().T / T
    Sls = np.linalg.pinv(A) @ x
    P = np.linalg.pinv(A) @ R @ np.linalg.pinv(A).conj().T
    cov = np.array([[np.linalg.norm(A[n, m] * (P @ A.conj().T)[m]) for m in range(M)] for n in range(A.shape[0])])
    snap = np.array([[np.linalg.norm(A[:, m] * Sls[m, t]) for m in range(M)] for t in range(T)])
    share = np.vstack([cov, snap])
    share = share / share.sum(axis=1, keepdims=True)
    W = {"MVDR": mvdr_weights(R, A), "zero-forcing": zf_weights(A), "trained w": w[0, k].cpu().numpy().T}
    pat = {n: 10 * np.log10(np.maximum(np.abs(Wx.conj().T @ E.A) ** 2, 1e-12)) for n, Wx in W.items()}
    corr = {}
    if waves is not None and len(waves) == M:
        S = np.asarray(waves)
        for n, Wx in W.items():
            y = Wx.conj().T @ x
            corr[n] = [float(np.abs(np.vdot(S[m], y[m])) / (np.linalg.norm(S[m]) * np.linalg.norm(y[m]) + 1e-30)) for m in range(M)]
    with torch.no_grad():
        phys = {}
        for lab, th in (("truth", np.sort(gt)), ("network angles", np.sort(mu))):
            Rp, eta, loss = net.physics_decoder(_xt(x), torch.tensor(np.deg2rad(th), device=E.device)[None])
            phys[lab] = dict(theta=th, Rp=Rp[0].cpu().numpy(), loss=float(loss[0]))
    sq = np.linspace(0, SD.SQUASH_MAX, SD.SQUASH_PTS)
    return dict(memory=memory, n_tok=n_tok, u_pre=u_pre, u_len=np.linalg.norm(lc["u"][0].cpu().numpy(), axis=-1),
                per_tok=per_tok, share=share, k=k, pres=pres, mu=mu, pat=pat, corr=corr, phys=phys, R=R,
                sq_in=sq, sq_out=squash(torch.tensor(sq)[:, None]).numpy()[:, 0], n_prim=net.n_prim)


def f_caps_enc(c, folder, name):
    o, N, T = c["caps"], c["x"].shape[0], c["x"].shape[1]
    m = o["memory"]
    v = np.abs(m).max()
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    im = ax.imshow(m, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")
    ax.set_yticks(range(o["n_tok"]))
    ax.set_yticklabels([f"cov row {n + 1}" for n in range(N)] + [f"snapshot {t + 1}" for t in range(T)], fontsize=7.5)
    ax.axhline(N - 0.5, color=INK, lw=1.2)
    ax.set_xlabel(f"feature (model width {m.shape[1]})")
    fig.colorbar(im, ax=ax, label="encoder output")
    ax.set_title("DoA-Caps' encoder output on the scene (trained; warm-started from Lite's)", fontsize=10)
    _save(fig, folder, name)
    return {"tokens": f"{o['n_tok']} ({N} covariance rows, {T} snapshots)", "width": str(m.shape[1])}


def f_caps_prim(c, folder, name):
    o, N = c["caps"], c["x"].shape[0]
    cpt = o["n_prim"] // o["n_tok"]
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    ax.plot(o["sq_in"], o["sq_out"], color=INK, lw=1.6, label="squash: length in → length out")
    ax.plot(o["sq_in"], np.ones_like(o["sq_in"]), color="#999999", ls=":", lw=1)
    nc = N * cpt
    ax.plot(o["u_pre"][:nc], o["u_len"][:nc], "o", color=C_BF, ms=6, label="capsules of covariance-row tokens")
    ax.plot(o["u_pre"][nc:], o["u_len"][nc:], "s", color=C_MV, ms=5, mfc="none", label="capsules of snapshot tokens")
    ax.set_xlabel("length before the squash"); ax.set_ylabel("capsule length")
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title(f"{o['n_prim']} primary capsules (trained projection)", fontsize=10)
    _save(fig, folder, name)
    return {"primary capsules": str(o["n_prim"]), "longest": f"{o['u_len'].max():.2f}"}


def f_caps_route(c, folder, name):
    """Routing on the scene: each token's capsules' coupling to the two chosen source capsules (trained), against each
    true path's share of the token's power (from the truth: what routing would ideally find)."""
    o, gt, N, T = c["caps"], np.sort(c["gt"]), c["x"].shape[0], c["x"].shape[1]
    x = np.arange(o["n_tok"])
    cp = o["per_tok"] / o["per_tok"].sum(axis=1, keepdims=True)
    fig, (p, q) = plt.subplots(2, 1, figsize=(8.6, 4.8), sharex=True)
    for ax, sh, ttl in ((p, o["share"], "ideal split from the truth"), (q, cp, "trained coupling, last routing iteration")):
        ax.bar(x, sh[:, 0], color="#AED6F1", edgecolor=INK, hatch="//", label=f"path / capsule 1 ({gt[0]:.1f}°)")
        ax.bar(x, sh[:, 1], bottom=sh[:, 0], color="#F5B7B1", edgecolor=INK, hatch="..", label=f"path / capsule 2 ({gt[1]:.1f}°)")
        ax.axvline(N - 0.5, color=INK, lw=1.2)
        ax.set_ylim(0, 1.25); ax.set_ylabel("share"); ax.set_title(ttl, fontsize=10, loc="left")
    p.legend(fontsize=8, frameon=False, loc="upper center", ncol=2)
    q.set_xticks(x); q.set_xticklabels([f"R{n + 1}" for n in range(N)] + [f"x{t + 1}" for t in range(T)], fontsize=8)
    q.set_xlabel("token (R = covariance row, x = snapshot)")
    _save(fig, folder, name)
    return {"capsule angles μ": _deg(np.sort(o["mu"])), "truth": _deg(gt)}


def f_caps_beams(c, folder, name):
    o, gt = c["caps"], np.sort(c["gt"])
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 4.3), sharey=True)
    for ax, key, col in zip(axs, ("MVDR", "zero-forcing", "trained w"), (C_MV, C_ZF, c["color"])):
        for j, (mk, ls) in enumerate((("o", "-"), ("s", "--"))):
            cr = o["corr"].get(key)
            ax.plot(E.MG, o["pat"][key][j], color=col, ls=ls, lw=1.3, marker=mk, markevery=MK_EVERY, ms=5,
                    mfc=col if j == 0 else "none", label=f"towards path {j + 1}" + (f": corr {cr[j]:.2f}" if cr else ""))
        _truth(ax, gt)
        ax.set_ylim(-40, max(float(np.max(v)) for v in o["pat"].values()) + 3); ax.set_xlim(-E.FRONT[1], E.FRONT[1])
        ax.set_title(key + (" (at the truth)" if key != "trained w" else " (the w head)"), fontsize=10)
        ax.set_xlabel("azimuth [deg]"); ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))   # below: off the nulls
    axs[0].set_ylabel("gain [dB]")
    _save(fig, folder, name)
    out = {"truth": _deg(gt)}
    for key, v in o["corr"].items():
        out[f"corr with the true waveforms, {key}"] = ", ".join(f"{a:.2f}" for a in v)
    return out


def f_caps_phys(c, folder, name):
    o = c["caps"]
    R, ph = o["R"], o["phys"]["network angles"]
    Rp = ph["Rp"]
    N = R.shape[0]
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.3))
    v = np.abs(R).max()
    for ax, M_, ttl in zip(axs, (R, Rp, R - Rp), ("sample covariance |R̂|", "rebuilt at the network's angles",
                                                    "residual |R̂ − R_phys|")):
        im = ax.imshow(np.abs(M_), cmap="magma", vmin=0, vmax=v, interpolation="nearest")
        ax.set_xticks(range(N)); ax.set_yticks(range(N))
        ax.set_xticklabels(range(1, N + 1)); ax.set_yticklabels(range(1, N + 1))
        ax.set_title(ttl, fontsize=9.5)
    fig.colorbar(im, ax=axs, shrink=0.85, label="magnitude")
    fig.savefig(folder / f"{name}.png", dpi=DPI, bbox_inches="tight"); plt.close(fig)
    return {"physics loss at the network's angles": f"{ph['loss']:.4f}",
            "physics loss at the truth": f"{o['phys']['truth']['loss']:.4f}", "network angles": _deg(ph["theta"])}


DRAW = {"sw_1": f_spectra, "sw_2": f_input, "sw_3": f_windows, "sw_4": f_shifted, "sw_5": f_merge, "sw_6": f_heads,
        "sw_7": f_map, "xa_refine": f_refine, "stepB_1": f_channels, "stepC_0": f_token_start, "stepC_1": f_token_walk,
        "cp_1": f_caps_enc, "cp_2": f_caps_prim, "cp_3": f_caps_route, "cp_4": f_caps_beams, "cp_5": f_caps_phys,
        "cp_6": f_map}


def draw(alg, names, scene, folder):
    """Draw the tab's figures (names) for algorithm alg on a pair scene: scene = dict(gt, x, snr, dom, cell, i, setup,
    parts). Returns {name: vals}. Names this function does not draw (none today) are left out."""
    gt, x, M, dom = np.sort(np.asarray(scene["gt"], float)), scene["x"], len(scene["gt"]), scene["dom"]
    assert M == 2, "pilot figures need a pair scene"
    a = X.ALGOS[alg]
    net = X.NETS[dom][a["net"]]
    c = dict(name=a["name"], color=a["color"], gt=gt, x=x, snr=scene["snr"], net=net)
    need = set(names)
    if need & {"sw_1", "sw_2", "sw_3", "sw_4", "sw_5", "sw_6", "stepB_1", "stepC_1", "xa_refine"}:
        lo = None
        for _, (g, xl, s) in X.scenes(scene["cell"], scene["i"], 1, [SD.LOW_SNR_DB, SD.LOW_SNR_DB], scene["setup"]["rho"]):
            assert np.allclose(np.sort(g), gt), "the low-SNR replay draws other angles"
            lo = dict(gt=np.sort(np.asarray(g, float)), x=xl, snr=float(s))
        sc = {"hi": dict(gt=gt, x=x, snr=scene["snr"]), "lo": lo}
        H, sel = _sel()
        c["sp"] = {k: SD._spectra(E, np, s["x"], M, H, sel) for k, s in sc.items()}
        c["arch"] = _arch(sc)
    if a["net"].startswith("swin"):
        c["swin"] = swin_out(net, x, M)
    if a["net"] == "caps":                              # the true waveforms, in the order of the sorted truth
        parts, waves = [], None
        for _, (g, _x, _s) in X.scenes(scene["cell"], scene["i"], 1, scene["setup"]["snr"], scene["setup"]["rho"], parts=parts):
            assert np.allclose(np.sort(g), gt)
            w = parts[-1].get("waves")
            waves = None if w is None or len(w) != M else np.asarray(w)[np.argsort(np.asarray(g, float))]
        c["caps"] = caps_out(net, x, M, gt, waves)
    if need & {"sw_7", "cp_6"}:
        c["map"] = map_field(net, x, M)
    out = {}
    for n in names:
        if n in DRAW:
            out[n] = DRAW[n](c, folder, n)
    return out
