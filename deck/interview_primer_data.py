"""Both interview decks: the real-run arrays behind the beginner primers (deck/interview_primer.py, Task 76).

Every array comes from the production code on the algorithm deck's own scenes (algo_deck_figures.pick_scenes): the
one-source scene and the multipath pair, with the synthetic weights. Where a primer re-derives a formula by hand, the
block asserts that its numbers reproduce what the production code returned. The primers also read the deep-dive
cache (interview_deep.pkl: MUSIC, DU, the refinement, Lite): run deck/interview_deep_data.py first.
Cache: data/simulations/results/interview_primer.pkl. Rebuild: python deck/interview_primer_data.py (CPU).
"""
import os
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "data/simulations/results/interview_primer.pkl"
TOL = 1e-9                        # equality of two float64 computations of one formula
TOL32 = 1e-5                      # ... when one side ran in float32 (the networks)
PHASE_ANGLES = (0.0, 20.0)        # azimuths [deg] whose steering phases the ML primer draws, besides the source's
BP_AT = 0.0                       # the beam pattern's look angle [deg] (broadside)
MFT_LAMBDAS = 12                  # lambda values of the tuned-MFOCUSS scan, log-spaced over MFT_LAM_RANGE
MFT_LAM_RANGE = (-5.0, -0.5)      # log10 lambda
N_LAGS_SHOWN = 4                  # SubspaceNet's lag covariances drawn: tau = 0 .. N_LAGS_SHOWN - 1
SWIN_RUN2 = "doaswin_150MHz_synth.pt"         # the pilot's DoA-Swin (run 2): the design the primer explains
SWIN_TOK = "doaswintok_150MHz_synth.pt"       # pilot step C: the covariance token (chosen Swin on dev)


def load():
    with open(CACHE, "rb") as f:
        return pickle.load(f)


def _close(a, b, tol=TOL):
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and float(np.max(np.abs(a - b), initial=0.0)) <= tol * max(1.0, float(np.max(np.abs(b), initial=0.0)))


def _ml(E, np, bf, x1, gt1, x2, gt2):
    """Beamscan: steering phases, per-snapshot beam outputs, the one-source least-squares residual, the beam pattern."""
    H = E.HOF["ml"]
    az, Af = H.az, H.Af
    T = x1.shape[1]
    nrm = np.linalg.norm(Af, axis=0)
    At = Af / nrm                                                   # unit-norm atoms
    y = At.conj().T @ x1                                            # [G, T]: steered sums per snapshot
    s_hand = np.mean(np.abs(y) ** 2, axis=1) / T ** 2               # = at^H R at / T^2 (the algo deck's block 1)
    R1 = x1 @ x1.conj().T / T
    assert _close(s_hand, np.real(np.einsum("ng,nm,mg->g", At.conj(), R1, At)) / T ** 2)
    s1 = bf(x1, Af)
    norm_spread = float(nrm.max() / nrm.min() - 1)
    assert _close(s1, s_hand, 1e-6), "bf_spectrum is not at^H R at / T^2 on this table"
    # one-source least squares: alpha_t = at^H x_t, residual = tr R - at^H R at (per snapshot, averaged)
    res = np.real(np.trace(R1)) - np.mean(np.abs(y) ** 2, axis=1)
    g = int(np.argmax(s1))
    al = y[g]                                                       # unit-norm atom: alpha_t = at^H x_t
    res_g = np.mean(np.sum(np.abs(x1 - np.outer(At[:, g], al)) ** 2, axis=0))
    assert abs(res_g - res[g]) <= TOL * max(1.0, res[g])
    ph = {}
    for t in PHASE_ANGLES + (float(gt1[0]),):
        a = np.asarray(E.steer(t))
        ph[t] = np.rad2deg(np.unwrap(np.angle(a / a[0])))
    look = int(np.argmin(np.abs(az - BP_AT)))
    bp = np.abs(At.conj().T @ At[:, look]) ** 2
    est1 = np.sort(np.atleast_1d(H.ml(x1, 1)))
    est2 = np.sort(np.atleast_1d(H.ml(x2, len(gt2))))
    return dict(az=az, s1=s1, y_pow=np.abs(y) ** 2 / T ** 2, res=res, R1=R1, ph=ph, bp=bp, bp_at=float(az[look]),
                s2=bf(x2, Af), est1=est1, est2=est2, norm_spread=norm_spread, g_peak=float(az[g]), T=T,
                al=al, trR=float(np.real(np.trace(R1))))


def _fit(E, np, R, angs):
    A = np.stack([np.asarray(E.steer(t)) for t in angs], axis=1)
    PA = A @ np.linalg.pinv(A)
    return float(np.real(np.trace(PA @ R)))


def _ml2d(E, np, x2, gt2, s_pair, az):
    """Joint fit: how much of tr R one angle explains vs two; ML-2D's pick."""
    R = x2 @ x2.conj().T / x2.shape[1]
    est = np.sort(np.atleast_1d(E.ml2d_doa(x2, len(gt2))))
    pk = float(az[int(np.argmax(s_pair))])
    return dict(trR=float(np.real(np.trace(R))), F1_peak=_fit(E, np, R, [pk]), F_truth=_fit(E, np, R, gt2),
                F_est=_fit(E, np, R, est), est=est, peak=pk)


def _mlap(E, np, x2, gt2):
    """ML-AP from scratch on the pair: every update (ml_ap_doa's own log) and the joint fit after it."""
    R = x2 @ x2.conj().T / x2.shape[1]
    log = []
    est = np.sort(np.atleast_1d(E.ml_ap_doa(x2, len(gt2), log=log)))
    rows = []
    for r in log:
        cur = [a for a in list(np.atleast_1d(r["others"])) + [r["to"]] if np.isfinite(a)]
        rows.append(dict(step=r["step"], sweep=r["sweep"], k=r["k"], frm=r["frm"], to=r["to"], F=_fit(E, np, R, cur),
                         n=len(cur)))
    assert np.allclose(np.sort([rows[-1]["to"]] + [a for a in np.atleast_1d(log[-1]["others"]) if np.isfinite(a)]), est)
    # the first source's profile (the beamscan) and the second's, with the first projected out
    a1 = np.asarray(E.steer(rows[0]["to"]))[:, None]
    Pp = np.eye(R.shape[0]) - a1 @ np.linalg.pinv(a1)
    num = np.real(np.einsum("ng,nm,mg->g", (Pp @ E.A).conj(), R, Pp @ E.A))
    den = np.real(np.sum(np.abs(Pp @ E.A) ** 2, axis=0))
    prof1 = np.real(np.einsum("ng,nm,mg->g", E.A.conj(), R, E.A)) / E.An2
    f2 = np.where(den > 1e-12 * den.max(), num / np.maximum(den, 1e-300), 0.0)
    return dict(rows=rows, est=est, grid=E.MG.copy(), prof1=prof1, f2=f2, first=float(rows[0]["to"]),
                trR=float(np.real(np.trace(R))))


def _mf(E, F, np, bf, x2, gt2):
    """MFOCUSS on the pair (its own lambda, p): the power after every layer, the kept atoms, and the weighted-ridge
    identity B = Gamma A^H (A Gamma A^H + lambda I)^-1 Y = (A^H A + lambda Gamma^-1)^-1 A^H Y on layer 1's kept atoms."""
    H = E.HOF["mfocuss"]
    M, T = len(gt2), x2.shape[1]
    lam, p = H.mfocuss_schedules(x2, M)
    raw = np.sort(np.atleast_1d(H.mfocuss(x2, M)))
    spec = H.last_spectrum.copy()
    K_run = H.last_count
    s = bf(x2, H.Af)
    g0 = s / np.sqrt(np.sum(s ** 2))
    pw, live = [], []
    old = H.max_iters
    try:
        for k in range(1, K_run + 1):
            H.max_iters = k
            Xk, _ = H.mfocuss_core(x2, H.Af, g0, lam, p)
            P = np.abs(np.sum(np.abs(Xk) ** 2, axis=1) / T)
            live.append(int(np.sum(P > 0)))
            P[P == 0] = F.H_EPS
            pw.append(10 * np.log10(P))
    finally:
        H.max_iters = old
    pw = np.array(pw)
    assert _close(pw[-1], spec)
    idx = g0 > H.prune_gamma_th
    Ak, gam = H.Af[:, idx], g0[idx]
    Y = x2 / np.sqrt(np.mean(np.abs(x2) ** 2))
    l0 = float(lam[0])
    B1 = (gam[:, None] * Ak.conj().T) @ np.linalg.solve(Ak @ (gam[:, None] * Ak.conj().T) + l0 * np.eye(Ak.shape[0]), Y)
    B2 = np.linalg.solve(Ak.conj().T @ Ak + l0 * np.diag(1 / gam), Ak.conj().T @ Y)
    assert _close(B1, B2, 1e-6), "weighted-ridge identity"
    # the plain minimum-norm answer (every weight 1, one solve): the smear sparsity has to undo
    Ad = H.Af / np.linalg.norm(H.Af, axis=0)
    Bmn = Ad.conj().T @ np.linalg.solve(Ad @ Ad.conj().T + l0 * np.eye(Ad.shape[0]), Y)
    return dict(az=H.az.copy(), lam=np.asarray(lam), p=np.asarray(p), raw=raw, spec=spec, pw=pw, live=live, K_run=K_run,
                g0=g0, m1=int(idx.sum()), G=H.Af.shape[1], mn=np.sum(np.abs(Bmn) ** 2, axis=1) / T, lam0=l0,
                ridge_err=float(np.max(np.abs(B1 - B2)) / np.max(np.abs(B2))), cone=H.cone_deg)


def _mft(E, np, DS, x2, gt2):
    """Tuned MFOCUSS on the pair: its (lambda, p) pick and GOSPA over a lambda scan at its p."""
    Ht, H = E.LEARNED["synth"]["mft"], E.HOF["mfocuss"]
    M = len(gt2)
    lt, pt = Ht.mfocuss_schedules(x2, M)
    lh, ph = H.mfocuss_schedules(x2, M)
    K = len(lt)
    lams = np.logspace(*MFT_LAM_RANGE, MFT_LAMBDAS)
    g = [DS.gospa_sets(np.atleast_1d(Ht.mfocuss(x2, M, np.full(K, l), np.full(K, pt[0]))), gt2) for l in lams]
    tr = []
    est_t = np.sort(np.atleast_1d(Ht.mfocuss(x2, M, trace=tr)))
    live = [int(np.sum(t["power"] > 0)) for t in tr]                  # non-zero rows per layer: DU's anchor, constant
    est_h = np.sort(np.atleast_1d(H.mfocuss(x2, M)))
    return dict(lams=lams, g=np.array(g), lam_t=float(lt[0]), p_t=float(pt[0]), lam_h=float(lh[0]), p_h=float(ph[0]),
                g_t=DS.gospa_sets(est_t, gt2), g_h=DS.gospa_sets(est_h, gt2), est_t=est_t, est_h=est_h,
                kind=Ht.lp_estimator.kind, live=live)


def _iaa(E, np, bf, x2, gt2):
    """IAA's power map after every pass (as interview_deep_data._iaa runs it), checked against HofDOA.iaa."""
    H = E.HOF["iaa"]
    M = len(gt2)
    raw = np.sort(np.atleast_1d(H.iaa(x2, M)))
    spec, passes = H.last_spectrum.copy(), H.last_iaa_iters
    Af, lam = H.Af, H.iaa_lambda
    G, I = Af.shape[1], np.eye(Af.shape[0])
    P, dist, maps = np.ones(G) / G, [], []
    ref = np.max(10 * np.log10(bf(x2, Af)))
    for _ in range(H.iaa_iters):
        R = Af @ np.diag(P) @ Af.conj().T + lam * I
        Ri = np.linalg.pinv(R)
        S = (Af.conj().T @ Ri @ x2) / (np.diag(Af.conj().T @ Ri @ Af) + lam)[:, None]
        Pn = np.real(np.sum(S * S.conj(), axis=1))
        dist.append(float(np.mean(np.abs(P - Pn) ** 2)))
        P = Pn
        db = 10 * np.log10(np.abs(P))
        maps.append(db - db.max() + ref)
        if dist[-1] < H.iaa_tol:
            break
    assert len(dist) == passes and _close(maps[-1], spec)
    return dict(az=H.az.copy(), maps=np.array(maps), dist=dist, passes=passes, tol=H.iaa_tol, lam=lam, raw=raw,
                s=10 * np.log10(bf(x2, Af)), iters=H.iaa_iters)


def _ssn(E, np, torch, DS, x2, gt2):
    """SubspaceNet's lag covariances (its own pre_processing), its estimate, and the two source orders' RMSPE."""
    m = E.LEARNED["synth"]["mus"]
    X = torch.tensor(x2, dtype=torch.complex128, device=E.device)[None]
    with torch.no_grad():
        rms = X.abs().pow(2).mean(dim=(-2, -1), keepdim=True).sqrt()
        h = m.pre_processing(X / rms)[0].cpu().numpy()                # [2 * lags, N, N] real/imag stacked (as stored)
    N, T = x2.shape
    Xb = x2 / np.sqrt(np.mean(np.abs(x2) ** 2))
    Y = Xb - Xb.mean(axis=1, keepdims=True)                           # centred per element, as pre_processing does
    mats = [Y[:, :T - tau] @ Y[:, tau:].conj().T / (T - tau - 1) for tau in range(N_LAGS_SHOWN)]
    assert all(_close(Mx, h[tau, :N] + 1j * h[tau, N:], TOL32) for tau, Mx in enumerate(mats)), "lags are not the network's"
    raw = np.sort(np.atleast_1d(E.md_(m, x2, len(gt2))))
    wrap = lambda e: (e + 90.0) % 180.0 - 90.0                        # the training loss folds errors modulo pi
    orders = [float(np.sqrt(np.mean(wrap(v - gt2) ** 2))) for v in (raw, raw[::-1])]
    r_, g_ = (torch.tensor(np.deg2rad(v.copy()))[None] for v in (raw, gt2))
    loss = m.criterion(r_, g_)
    loss = float(np.rad2deg(float(loss[0] if isinstance(loss, tuple) else loss)))
    assert abs(loss - min(orders)) < 1e-3, f"the model's own loss {loss} is not the cheaper order {orders}"
    return dict(h_shape=h.shape, lagabs=np.array([np.abs(Mx) for Mx in mats]), raw=raw, orders=orders, tau=m.tau, N=N,
                h0=h[0])


def _former(E, np, torch, m, x, M):
    """A DoAFormer-Lite-class network on one scene, layer by layer: tokens, layer-1 attention per head (its scores too),
    every decoder layer's cross-attention, the heads' mu and sigma; each step asserted against the model's own."""
    m = m.eval()
    Xt = torch.tensor(x, dtype=torch.complex128, device=E.device)[None]
    with torch.no_grad():
        Z = m._tokens(Xt)
        H0 = m.input_norm(m.input_proj(Z)) + m.pos_embed.unsqueeze(0)
        d = int(m.pos_embed.shape[1])
        lay = m.encoder.layers[0]
        sa = lay.self_attn
        nh = sa.num_heads
        dh = d // nh
        Wq, Wk, Wv = sa.in_proj_weight.split(d, dim=0)
        bq, bk, bv = sa.in_proj_bias.split(d, dim=0)
        Q, K, V = H0 @ Wq.T + bq, H0 @ Wk.T + bk, H0 @ Wv.T + bv
        sc = torch.stack([Q[0, :, i * dh:(i + 1) * dh] @ K[0, :, i * dh:(i + 1) * dh].T / np.sqrt(dh) for i in range(nh)])
        w = sa(H0, H0, H0, need_weights=True, average_attn_weights=False)[1][0]
        assert _close(torch.softmax(sc, dim=-1).cpu().numpy(), w.cpu().numpy(), TOL32)
        memory = m.encoder(H0)
        q = m.query_embed[:M].unsqueeze(0)
        t, cross = q, []
        for dl in m.decoder.layers:
            assert not dl.norm_first
            d1 = dl.norm1(t + dl.self_attn(t, t, t, need_weights=False)[0])
            ca, cw = dl.multihead_attn(d1, memory, memory, need_weights=True, average_attn_weights=False)
            d2 = dl.norm2(d1 + ca)
            t = dl.norm3(d2 + dl.linear2(dl.activation(dl.linear1(d2))))
            cross.append(cw[0].cpu().numpy())
        if m.decoder.norm is not None:
            t = m.decoder.norm(t)
        dec = m.decoder(q, memory)
        assert _close(t.cpu().numpy(), dec.cpu().numpy(), TOL32)
        mu = np.rad2deg((torch.tanh(m.angle_head(dec).squeeze(-1)[0].double()) * m.angle_scale).cpu().numpy())
        mu_net = E.md_raw(m, x, M)
        sig = np.rad2deg(m.last_sigma[0].cpu().numpy())
        assert _close(mu, mu_net, TOL32)
        est = np.sort(np.atleast_1d(E.md_(m, x, M)))
    return dict(Z=Z[0].cpu().numpy(), H0=H0[0].cpu().numpy(), Q=Q[0].cpu().numpy(), K=K[0].cpu().numpy(),
                V=V[0].cpu().numpy(), scores=sc.cpu().numpy(), att=w.cpu().numpy(), cross=cross, mu=mu, sig=sig, est=est,
                nh=nh, dh=dh, d=d, n_enc=len(m.encoder.layers), n_dec=len(m.decoder.layers),
                ffn=int(lay.linear1.out_features), n_par=int(sum(p.numel() for p in m.parameters())),
                scale_deg=float(np.rad2deg(m.angle_scale)))


def _swin(E, np, torch, x2, gt2):
    """DoA-Swin run 2 on the pair, block by block (DoASwin.forward's own order): its input, each stage-1 block's
    window attention (mean of heads, in angle order), the presence, angles and sigmas per last-stage token, its picks
    and MAP readout; the reach of each stage. Then step C's presence on the same scene."""
    from src.models_pack.doa_swin import receptive_field, attention_reach
    M = len(gt2)
    sw = E.build("DoASwin", {}, SWIN_RUN2).cpu().eval()
    n = sw.net
    X = torch.tensor(x2, dtype=torch.complex128)[None]
    att = []
    with torch.no_grad():
        s = sw.spectra(X, M)
        h = n.embed_norm(n.embed(s.transpose(1, 2)))
        for k, blocks in enumerate(n.stages):
            for b, blk in enumerate(blocks):
                if k == 0:
                    hn = blk.norm1(h)
                    a = blk.attn
                    L, C = hn.shape[1], hn.shape[2]
                    hw = torch.roll(hn, -blk.shift, dims=1) if blk.shift else hn
                    hw = hw.reshape(L // blk.window, blk.window, C)
                    q, kk, _ = a.qkv(hw).reshape(hw.shape[0], blk.window, 3, a.heads, C // a.heads).permute(2, 0, 3, 1, 4)
                    sc = (q @ kk.transpose(-2, -1)) * a.scale + a.rel_bias[a.rel_idx].permute(2, 0, 1)[None]
                    if blk.blocked is not None:
                        sc = sc.masked_fill(blk.blocked[:, None], float("-inf"))
                    w = sc.softmax(-1).mean(1).numpy()                      # [n_windows, W, W], shifted order
                    full = np.zeros((L, L))
                    pos = np.roll(np.arange(L), -blk.shift)                  # position p holds bin pos[p]
                    for j in range(L // blk.window):
                        sl = pos[j * blk.window:(j + 1) * blk.window]
                        full[np.ix_(sl, sl)] = w[j]
                    att.append(dict(shift=blk.shift, w=full))
                h = blk(h)
            if k < len(n.merges):
                h = n.merges[k](h)
        pres_l, mu_t, sig_t, _ = n(s)
        pres_w = n.presence_head(n.norm(h)).squeeze(-1)
        assert torch.allclose(pres_w, pres_l, atol=1e-6), "the walk is not the network's forward"
        pres = torch.sigmoid(pres_l)[0, :n.n_valid].numpy()
        mu_tok = np.rad2deg(mu_t[0, :n.n_valid].numpy())
        sig_tok = np.rad2deg(sig_t[0, :n.n_valid].numpy())
        mu_p, sig_p = n.propose(pres_l, mu_t, sig_t, M)
    picks = [int(np.argmin(np.abs(mu_tok - v))) for v in np.rad2deg(mu_p[0].numpy())]
    raw = np.sort(np.atleast_1d(E.md_raw(sw, x2, M)))
    est = np.sort(np.atleast_1d(E.md_(sw, x2, M)))
    assert np.allclose(np.sort(np.rad2deg(mu_p[0].numpy())), raw, atol=1e-6)
    tgt_pres, tgt_k, tgt_off, _ = n.targets(gt2)
    rf = receptive_field(n)
    valid = [np.arange(L) < -(-n.n_bins * L // n.L0) for L in n.stage_len]
    reach = [float(np.median(r[v].sum(axis=1)) * n.bin_deg) for r, v in zip(rf, valid)]
    st = E.build("DoASwin", {"cov_channels": True, "cov_token": True}, SWIN_TOK).cpu().eval()
    with torch.no_grad():
        pres_c = torch.sigmoid(st.trunk(X, M)[0])[0, :n.n_valid].numpy()
    est_c = np.sort(np.atleast_1d(E.md_(st, x2, M)))
    blocks = [b for stg in n.stages for b in stg]
    return dict(inp=s[0].numpy()[:, :n.n_bins], az=n.lo_deg + n.bin_deg * np.arange(n.n_bins), L0=n.L0, n_bins=n.n_bins,
                window=blocks[0].window, shift=blocks[1].shift, stage_len=list(n.stage_len), dim=n.embed.out_features,
                heads=blocks[0].attn.heads, depths=[len(stg) for stg in n.stages], att=att,
                tok=np.rad2deg(n.centre.numpy()[:n.n_valid]), pres=pres, mu_tok=mu_tok, sig_tok=sig_tok, picks=picks,
                raw=raw, est=est, tgt_k=np.asarray(tgt_k), tgt_pres=np.asarray(tgt_pres)[:n.n_valid], reach=reach,
                tok_deg=n.tok_deg, min_sep_tok=n.min_sep_tok, offset_deg=float(np.rad2deg(n.offset_rad)),
                n_par=int(sum(p.numel() for p in n.parameters())), pres_c=pres_c, est_c=est_c,
                n_par_c=int(sum(p.numel() for p in st.net.parameters())), floor_db=float(sw.floor_db),
                reach_win=attention_reach(n.L0, blocks[0].window, 0).sum(axis=1).max(),
                n_valid=n.n_valid)


def build():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")          # CPU: the same numbers on every machine
    sys.argv = [sys.argv[0], "all"]                              # algo_deck_figures and eval_150 read argv at import
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import json
    import numpy as np
    import torch
    import deck.algo_deck_figures as F
    import deck.doa_scenes as DS
    from src.methods_pack.hof_doa import bf_spectrum as bf
    E = F.E
    i_s, i_p = F.pick_scenes()
    meta = json.loads((REPO / "data/simulations/results/algo_deck_figures.json").read_text(encoding="utf-8"))["meta"]
    assert meta["pair"]["seed"] == i_p + 1 and meta["single"]["seed"] == i_s + 1, meta
    gt1, x1, snr1 = F.scene("single", i_s)
    gt2, x2, snr2 = F.scene("multipath15", i_p)
    D = dict(seed1=i_s + 1, seed2=i_p + 1, gt1=gt1, gt2=gt2, snr1=snr1, snr2=snr2, x1=x1, x2=x2, dom=F.DOM)
    D["ml"] = _ml(E, np, bf, x1, gt1, x2, gt2)
    D["ml2d"] = _ml2d(E, np, x2, gt2, D["ml"]["s2"], D["ml"]["az"])
    D["mlap"] = _mlap(E, np, x2, gt2)
    D["mf"] = _mf(E, F, np, bf, x2, gt2)
    D["mft"] = _mft(E, np, DS, x2, gt2)
    D["iaa"] = _iaa(E, np, bf, x2, gt2)
    D["ssn"] = _ssn(E, np, torch, DS, x2, gt2)
    D["dfm"] = _former(E, np, torch, E.LEARNED["synth"]["dfm"], x2, len(gt2))
    D["swin"] = _swin(E, np, torch, x2, gt2)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(D, f)
    print(f"interview primer data: seeds {D['seed1']}, {D['seed2']}; {CACHE}")


if __name__ == "__main__":
    build()
