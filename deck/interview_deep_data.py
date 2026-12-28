"""Full interview deck only: the real-run arrays behind the deep-dive slides (deck/interview_deep.py).

Every array comes from the production code on the algorithm deck's own scenes (algo_deck_figures.pick_scenes):
the multipath pair (multipath15, Synth->Synth) it shows block by block, with that network's synthetic weights.
A counterfactual (coherence, sigma calibration) redraws its ingredient over the cell's first N_DRAW scenes.
Each block asserts that its numbers reproduce what the production code returned.
Cache: data/simulations/results/interview_deep.pkl. Rebuild: python deck/interview_deep_data.py (CPU, about a minute).
"""
import os
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "data/simulations/results/interview_deep.pkl"
N_DRAW = 300                      # scenes per counterfactual: an ingredient is redrawn many times, never once
RHOS = (0.0, 0.9, 1.0)            # pair coherences the rank and MUSIC plots compare
SURF_STEP = 5                     # the likelihood surface reads every 5th angle of the ML grid
TOL = 1e-9                        # equality of two float64 computations of one formula
TOL32 = 1e-5                      # ... when one side ran in float32 (the network's tokens and layers)
TOL_ENV = 1e-3                    # the envelope delay's relative change of A S (doa_scenes.EXACT_DELAY)
TOL_LEMMA = 1e-6                  # IAA: the waveform estimate from Q_g against the one from R (inversion lemma)
TOL_SSN = 1e-6                    # SubspaceNet: R_z rebuilt from its parts (as algo_deck_figures checks it)
CELL, BOOT_ROWS = "multipath15", ("DoAFormer-Lite", "DoAFormer")


def drawn(f, y=None):
    """y (default f) without the samples AT a projected-out angle: there a^H P a = 0 and f is 0/0, which the code
    clamps to 0. Beside them f is finite and close to its top, so the drop is not real."""
    import numpy as np
    f = np.asarray(f, float)
    return np.where(f > 1e-9 * np.max(f), f if y is None else y, np.nan)


def load():
    with open(CACHE, "rb") as f:
        return pickle.load(f)


def _close(a, b, tol=TOL):
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and float(np.max(np.abs(a - b), initial=0.0)) <= tol * max(1.0, float(np.max(np.abs(b), initial=0.0)))


def _model(E, F, DS, np, i_p):
    """The pair scene's ingredients: x = g (A S) * Phi + noise, as make_scene records them."""
    parts = []
    for gt, x, snr in E.cell_scenes(CELL, F.COL, n=i_p + 1, parts=parts):
        pass
    rec = parts[-1]
    gt = np.asarray(gt, float)
    gt0, x0, _ = F.scene(CELL, i_p)
    assert np.array_equal(x, x0) and np.allclose(np.sort(gt), gt0)
    A = np.stack([np.asarray(E.steer(a)) for a in gt], axis=1)
    A = A / np.abs(A[DS.SNR_REF_ELEMENT])
    S = rec["waves"]
    AS = A @ S
    env = float(np.linalg.norm(rec["direct"] - AS) / np.linalg.norm(AS))
    assert env < TOL_ENV, env
    assert _close(x, (rec["direct"] + rec["echo"]) * rec["gain"] * rec["phase"] + rec["noise"])
    T = x.shape[1]
    R = x @ x.conj().T / T
    return dict(gt=gt, x=x, snr=float(snr), A=A, S=S, gain=float(rec["gain"]), phase=rec["phase"], noise=rec["noise"],
                direct=rec["direct"], env_change=env, R=R, ref_el=DS.SNR_REF_ELEMENT, phase_noise_deg=DS.PHASE_NOISE_DEG,
                rho_cell=float(E.SCEN[CELL][2]), path_phase=float(rec["path_phase"]))


def _music(E, F, np, bf, x, M):
    H = E.HOF["music"]
    raw = H.music(x, M)
    spec = H.last_spectrum.copy()
    R = x @ x.conj().T / x.shape[1]
    d, V = np.linalg.eigh(R)
    o = np.argsort(d, kind="stable")[::-1]
    nu, Ev = d[o], V[:, o]
    En = Ev[:, M:]
    terms = np.abs(H.Af.conj().T @ En) ** 2                       # [G, N - M]: |e_i^H a_g|^2
    s = bf(x, H.Af)
    S = 10 * np.log10(1.0 / terms.sum(axis=1))
    S = S - S.max() + np.max(10 * np.log10(s))
    assert _close(S, spec)
    assert _close(Ev @ np.diag(nu) @ Ev.conj().T, R)
    return dict(az=H.az.copy(), nu=nu, Ev=Ev, En=En, terms=terms, s=s, spec=spec, raw=np.asarray(raw), cone=H.cone_deg,
                min_dist=H.min_dist, wp=H.power_ratio_min_max_th, G=H.Af.shape[1])


def _du(E, F, np, bf, x, M):
    du = E.LEARNED[F.DOM]["du"]
    H = du.hof
    lam0, p0 = H.mfocuss_schedules(x, M)
    dl, dp = du.shifts(M)
    lam, p = du.schedules(x, M)
    raw = du(x, M)
    spec = H.last_spectrum.copy()
    K_run = H.last_count
    G, T = H.Af.shape[1], x.shape[1]
    s = bf(x, H.Af)
    g0 = s / np.sqrt(np.sum(s ** 2))
    # layer 1 by hand, as mfocuss_core runs it, then checked against the core stopped after one layer
    nf = H.nf_rms / np.sqrt(np.mean(np.abs(x) ** 2))
    Y = x * nf
    idx = g0 > H.prune_gamma_th
    gg = np.sqrt(g0[idx])
    PhiG = H.Af[:, idx] * gg[None, :]
    U, sv, Vh = np.linalg.svd(PhiG, full_matrices=False)
    dS = np.sqrt(sv)
    om = dS / (dS ** 2 + np.sqrt(lam[0]) + H.svd_floor)
    Xi = gg[:, None] * (Vh.conj().T @ (U * om[None, :]).conj().T)
    Bg = Xi @ Y
    pre = np.linalg.norm(H.Af[:, idx] @ Bg, "fro")
    Bg = Bg / pre * np.linalg.norm(Y, "fro")
    gam1 = np.zeros(G)
    gam1[idx] = (np.sum(np.abs(Bg) ** 2, axis=1) / T) ** (1 - p[0] / 2)
    B1 = np.zeros((G, T), complex)
    B1[idx] = Bg
    old = H.max_iters
    try:
        H.max_iters = 1
        X1, c1 = H.mfocuss_core(x, H.Af, g0, lam, p)
        assert c1 == 1 and _close(X1, B1 / nf)
        pw, live = [], []
        for k in range(1, K_run + 1):                               # the power after each layer (mf_after's loop)
            H.max_iters = k
            Xk, ck = H.mfocuss_core(x, H.Af, g0, lam, p)
            P = np.abs(np.sum(np.abs(Xk) ** 2, axis=1) / T)
            live.append(int(np.sum(P > 0)))
            P[P == 0] = F.H_EPS
            pw.append(10 * np.log10(P))
    finally:
        H.max_iters = old
    pw = np.array(pw)
    assert _close(pw[-1], spec)
    ref = E.ml_refine_count(x, raw, M, drop_edge=False)
    est, ev = E.du_deploy(x, raw, ref, M)
    ang, Lc, Dc = E.prior_candidates(x, np.sort(raw), np.sort(ref))
    j = E.prior_pick(ev["w"], Lc, Dc)
    assert np.allclose(ang[j], est)
    # the prior search's cost on its grid window, as du_deploy builds it (algo_deck_figures.figs_du)
    R = x @ x.conj().T / T
    t = float(np.real(np.trace(R)))
    rs = np.sort(raw)
    i1 = np.flatnonzero(np.abs(E.MG - rs[0]) <= E.DU_PRIOR_WIN_DEG + E.DU_PRIOR_WIN_TOL)
    i2 = np.flatnonzero(np.abs(E.MG - rs[1]) <= E.DU_PRIOR_WIN_DEG + E.DU_PRIOR_WIN_TOL)
    a1, a2 = E.MG[i1][:, None], E.MG[i2][None, :]
    Lg = x.size * np.log(np.maximum(t - E.fit_pairs(E.A[:, i1], E.A[:, i2], R), E.DU_PRIOR_POWER_FLOOR * t))
    ok = (a1 < a2) & E.apart(a1, a2)
    return dict(lam0=lam0, p0=p0, dl=dl, dp=dp, lam=lam, p=p, theta=du.theta[du.regime(M)].copy(), basis=du.basis.copy(),
                K=du.K, n_basis=du.n_basis, s_max=du.s_max, raw=np.sort(raw), spec=spec, K_run=K_run, s=s, g0=g0,
                nf=nf, nf_rms=H.nf_rms, idx=idx, m1=int(idx.sum()), U=U, sv=sv, om=om, Vh=Vh, B1=B1, gam1=gam1, pre=pre, pw=pw, live=live,
                svd_floor=H.svd_floor, prune=H.prune_gamma_th, Af=H.Af.copy(), az=H.az.copy(), ref=np.sort(ref),
                est=np.sort(est), w=ev["w"], coh=ev["coh_refined"], w_inc=E.DU_PRIOR_W_INC, w_coh=E.DU_PRIOR_W_COH,
                win=E.DU_PRIOR_WIN_DEG, t1=E.MG[i1], t2=E.MG[i2], Lg=Lg, ok=ok, NT=x.size)


def _refine(E, np, x, seeds, M):
    """The count-aware refinement from MUSIC's own angles, with ml_ap_doa's log of every update."""
    log = []
    th = E.ml_ap_doa(x, M, seeds=np.atleast_1d(seeds), local=True, interior=E.REFINE_INTERIOR,
                     monotone=E.REFINE_MONOTONE, log=log)
    assert np.allclose(th, E.ml_refine_count(x, seeds, M, drop_edge=False))
    R = x @ x.conj().T / x.shape[1]
    N = x.shape[0]

    def perp(angles):
        if not angles:
            return np.eye(N)
        Ab = np.stack([E.steer(t) for t in angles], axis=1)
        return np.eye(N) - Ab @ np.linalg.pinv(Ab)

    def fit(angles):                                            # tr[P_A R]: the joint fit of these angles
        return float(np.real(np.trace((np.eye(N) - perp(list(angles))) @ R)))

    steps, cur = [], [float(t) for t in np.sort(np.atleast_1d(seeds))[:M]]
    for e in log:
        Pp = perp(list(e["others"]))
        PA = Pp @ E.A
        num = np.real(np.sum(PA.conj() * (R @ PA), axis=0))
        den = np.maximum(np.real(np.sum(E.A.conj() * PA, axis=0)), 1e-12)
        assert _close(num / den, e["f"])
        if e["step"] == "add":
            cur.append(e["to"])
        else:
            cur[e["k"]] = e["to"]
        steps.append(dict(step=e["step"], sweep=e["sweep"], k=e["k"], frm=e["frm"], to=e["to"], others=list(e["others"]),
                          f=e["f"], num=num, den=den, Pp=Pp, fit=fit(cur), pair=list(cur)))
    return dict(seeds=np.atleast_1d(seeds), est=np.sort(th), steps=steps, grid=E.MG.copy(), max_iter=E.AP_MAX_ITER,
                tol=E.AP_TOL_DEG, fit_seed=fit(list(np.atleast_1d(seeds))))


def _lite(E, F, np, torch, x, M):
    m = E.LEARNED[F.DOM]["lite"].eval()
    T = x.shape[1]
    Xt = torch.tensor(x, dtype=torch.complex128, device=E.device)[None]
    out = {}
    with torch.no_grad():
        Z = m._tokens(Xt)
        R = x @ x.conj().T / T
        zR = np.concatenate([R.real, R.imag], axis=1) / np.linalg.norm(R, "fro")
        zX = np.concatenate([x.T.real, x.T.imag], axis=1) / np.linalg.norm(x, "fro")
        assert _close(Z[0].cpu().numpy(), np.vstack([zR, zX]), TOL32)
        lin = m.input_proj(Z)
        H0 = m.input_norm(lin) + m.pos_embed.unsqueeze(0)
        h, att, scores = H0, [], []
        nh = m.encoder.layers[0].self_attn.num_heads
        d = int(m.pos_embed.shape[1])
        dh = d // nh
        for layer in m.encoder.layers:
            sa = layer.self_attn
            Wq, Wk, Wv = sa.in_proj_weight.split(d, dim=0)
            bq, bk, bv = sa.in_proj_bias.split(d, dim=0)
            Q, K = h @ Wq.T + bq, h @ Wk.T + bk
            sc = torch.stack([Q[0, :, i * dh:(i + 1) * dh] @ K[0, :, i * dh:(i + 1) * dh].T / np.sqrt(dh) for i in range(nh)])
            w = sa(h, h, h, need_weights=True, average_attn_weights=False)[1][0]
            assert _close(torch.softmax(sc, dim=-1).cpu().numpy(), w.cpu().numpy(), TOL32)
            scores.append(sc.cpu().numpy())
            att.append(w.cpu().numpy())
            h = layer(h)
        memory = m.encoder(H0)
        assert _close(h.cpu().numpy(), memory.cpu().numpy(), TOL32)
        dl = m.decoder.layers[0]
        assert len(m.decoder.layers) == 1 and not dl.norm_first and not m.encoder.layers[0].norm_first
        q = m.query_embed[:M].unsqueeze(0)
        d1 = dl.norm1(q + dl.self_attn(q, q, q, need_weights=False)[0])
        ca, cw = dl.multihead_attn(d1, memory, memory, need_weights=True, average_attn_weights=False)
        d2 = dl.norm2(d1 + ca)
        d3 = dl.norm3(d2 + dl.linear2(dl.activation(dl.linear1(d2))))
        dec = m.decoder(q, memory)
        assert _close(d3.cpu().numpy(), dec.cpu().numpy(), TOL32)
        u_mu = m.angle_head(dec).squeeze(-1)[0].double()
        u_sig = m.sigma_head(dec).squeeze(-1)[0].double()
        mu = np.rad2deg((torch.tanh(u_mu) * m.angle_scale).cpu().numpy())
        sig = np.rad2deg(np.exp(m.log_sig_lo + (m.log_sig_hi - m.log_sig_lo) * torch.sigmoid(u_sig).cpu().numpy()))
        mu_net = E.md_raw(m, x, M)
        sig_net = np.rad2deg(m.last_sigma[0].cpu().numpy())
        assert _close(mu, mu_net, TOL32) and _close(sig, sig_net, TOL32)
        rho_net = float(m.pair_coherence(Xt, torch.tensor(np.deg2rad(mu), dtype=torch.float64, device=E.device)[None])[0])
        est = E.md_(m, x, M)
    grid = np.rad2deg(m.map_grid.cpu().numpy())
    Am = m.map_A.cpu().numpy()
    step = float(grid[1] - grid[0])
    i = np.clip(np.round((np.deg2rad(mu) - m.map_grid0) / m.map_step).astype(int), 0, len(grid) - 1)
    A = Am[:, i]
    Ap = np.linalg.inv(A.conj().T @ A) @ A.conj().T
    P = Ap @ R @ Ap.conj().T
    rho = float(np.abs(P[0, 1]) / np.sqrt(P[0, 0].real * P[1, 1].real))
    assert abs(rho - rho_net) <= TOL32
    floor = m.map_beta_floor
    bi, bc = float(m.map_beta_pair_inc), float(m.map_beta_pair_coh)
    beta = float(np.exp((1 - rho_net) * np.log(max(bi, floor)) + rho_net * np.log(max(bc, floor))))
    # the MAP cost in the pair window, map_joint_refine's formula (algo_deck_figures.figs_former)
    trR = float(np.real(np.trace(R)))
    win, kap = float(np.rad2deg(m.map_win)), float(m.map_kappa)
    o = np.argsort(mu)
    mus, sigs = mu[o], np.maximum(sig[o], step)
    ii = [np.flatnonzero(np.abs(grid - c) <= win + 1e-9) for c in mus]
    num = E.fit_pairs(Am[:, ii[0]], Am[:, ii[1]], R)
    t1, t2 = grid[ii[0]][:, None], grid[ii[1]][None, :]
    fitL = x.size * np.log(np.maximum(trR - num, 1e-30))
    prior = (t1 - mus[0]) ** 2 / (2 * sigs[0] ** 2) + (t2 - mus[1]) ** 2 / (2 * sigs[1] ** 2)
    ok = (np.abs(t1 - mus[0]) <= kap * sigs[0] + step / 2) & (np.abs(t2 - mus[1]) <= kap * sigs[1] + step / 2) \
        & (np.abs(np.round((t1 - t2) / step)) >= max(1, round(np.rad2deg(m.map_min_gap) / step)))
    C = np.where(ok, beta * fitL + prior, np.nan)
    jj = np.unravel_index(np.nanargmin(C), C.shape)
    pick = np.array([t1[jj[0], 0], t2[0, jj[1]]])
    assert np.all(np.abs(np.sort(pick) - np.sort(est)) <= step + 1e-9)
    lay = m.encoder.layers[0]
    out.update(Z=Z[0].cpu().numpy(), zR=zR, zX=zX, R=R, W_in=m.input_proj.weight.T.cpu().numpy(),
               b_in=m.input_proj.bias.cpu().numpy(), H0=H0[0].cpu().numpy(), pos=m.pos_embed.cpu().numpy(),
               scores=np.array(scores), att=np.array(att), memory=memory[0].cpu().numpy(), nh=nh, dh=dh, d=d,
               ffn=int(lay.linear1.out_features), n_enc=len(m.encoder.layers), n_dec=len(m.decoder.layers),
               q=q[0].cpu().numpy(), cross=cw[0].cpu().numpy(), dec=dec[0].cpu().numpy(), u_mu=u_mu.cpu().numpy(),
               u_sig=u_sig.cpu().numpy(), mu=mu, sig=sig, scale_deg=float(np.rad2deg(m.angle_scale)),
               sig_lo=float(np.rad2deg(np.exp(m.log_sig_lo))), sig_hi=float(np.rad2deg(np.exp(m.log_sig_hi))),
               grid=grid, step=step, i=i, A=A, Ap=Ap, P=P, rho=rho_net, beta=beta, beta_inc=bi, beta_coh=bc,
               floor=floor, win=win, kappa=kap, t1=t1[:, 0], t2=t2[0], fitL=fitL, prior=prior, ok=ok, pick=pick,
               est=np.sort(est), n_par=int(sum(p.numel() for p in m.parameters())), NT=x.size, trR=trR,
               min_gap=float(np.rad2deg(m.map_min_gap)))
    return out


def _iaa(E, np, bf, x, M):
    """IAA's passes on the pair scene, by hand with Hof's settings, checked against HofDOA.iaa. Then the inversion
    lemma that lets one inverse serve every atom, checked on the last pass's strongest atom."""
    H = E.HOF["iaa"]
    raw = H.iaa(x, M)
    spec, passes = H.last_spectrum.copy(), H.last_iaa_iters
    Af, lam = H.Af, H.iaa_lambda
    G, I = Af.shape[1], np.eye(Af.shape[0])
    P, dist, conds = np.ones(G) / G, [], []
    for _ in range(H.iaa_iters):
        R = Af @ np.diag(P) @ Af.conj().T + lam * I
        Ri = np.linalg.pinv(R)
        conds.append(float(np.linalg.cond(R)))
        S = (Af.conj().T @ Ri @ x) / (np.diag(Af.conj().T @ Ri @ Af) + lam)[:, None]
        Pn = np.real(np.sum(S * S.conj(), axis=1))
        dist.append(float(np.mean(np.abs(P - Pn) ** 2)))
        P_prev, P = P, Pn
        if dist[-1] < H.iaa_tol:
            break
    assert len(dist) == passes, (len(dist), passes)
    Sdb = 10 * np.log10(np.abs(P))
    Sdb = Sdb - Sdb.max() + np.max(10 * np.log10(bf(x, Af)))
    assert _close(Sdb, spec)
    g = int(np.argmax(P_prev))
    a = Af[:, g]
    R = Af @ np.diag(P_prev) @ Af.conj().T + lam * I
    Q = R - P_prev[g] * np.outer(a, a.conj())
    sq = (a.conj() @ np.linalg.solve(Q, x)) / (a.conj() @ np.linalg.solve(Q, a))
    Ri = np.linalg.pinv(R)
    sr = (a.conj() @ Ri @ x) / (a.conj() @ Ri @ a)
    lemma = float(np.max(np.abs(sq - sr)) / np.max(np.abs(sr)))
    assert lemma < TOL_LEMMA, lemma
    return dict(raw=np.asarray(raw), passes=passes, dist=dist, conds=conds, iters=H.iaa_iters, tol=H.iaa_tol, lam=lam,
                G=G, lemma=lemma, g_top=float(H.az[g]))


def _ssn(E, F, np, torch, x, M):
    """SubspaceNet's surrogate covariance on the pair scene, rebuilt from its parts (as algo_deck_figures does)."""
    m = E.LEARNED[F.DOM]["mus"]
    X = torch.tensor(x, dtype=torch.complex128, device=E.device)[None]
    with torch.no_grad():
        rms = X.abs().pow(2).mean(dim=(-2, -1), keepdim=True).sqrt()
        Xn = X / torch.where(rms > 0, rms, torch.ones_like(rms))
        h = m.pre_processing(Xn)
        for layer in (m.conv1, m.conv2, m.conv3, m.deconv2, m.deconv3):
            h = m.anti_rectifier(layer(h))
        Rx = m.deconv4(m.DropOut(h))
        V = Rx.view(Rx.size(0), Rx.size(2), Rx.size(3))
        N = V.shape[-1]
        C = m.norm1(torch.complex(V[:, :N, :], V[:, N:, :]))[0].cpu().numpy()
        Rz = m.get_learned_covariance(X)[0].cpu().numpy()
    Xb = Xn[0].cpu().numpy()
    Rb = Xb @ Xb.conj().T / Xb.shape[1]
    K = C.conj().T @ C + np.eye(N)
    r = float(m.residual_weight)
    assert np.allclose(Rz, Rb / np.trace(Rb).real + r * K / np.trace(K).real, atol=TOL_SSN), "R_z recomputation"
    ev = lambda Z: np.sort(np.linalg.eigvalsh(Z))[::-1]
    return dict(r=r, tr_Rb=float(np.trace(Rb).real), C_norm2=float(np.linalg.norm(C, 2)), K_min=float(ev(K)[-1]),
                ev_b=ev(Rb / np.trace(Rb).real), ev_z=ev(Rz), N=N)


def _gospa(DS, np, gt, sets):
    from scipy.optimize import linear_sum_assignment
    c, p = DS.GOSPA_C_DEG, DS.GOSPA_P
    out = {}
    for name, est in sets.items():
        est = np.sort(np.atleast_1d(est))
        Dm = np.minimum(np.abs(gt[:, None] - est[None, :]), c) ** p
        r, k = linear_sum_assignment(Dm)
        g = float((Dm[r, k].sum() + 0.5 * c ** p * abs(len(gt) - len(est))) ** (1 / p))
        assert abs(g - DS.gospa_sets(est, gt)) <= TOL
        out[name] = dict(est=est, D=Dm, rows=r, cols=k, gospa=g, miss=abs(len(gt) - len(est)))
    return dict(c=c, p=p, sets=out)


def _rank_music(E, F, np, DS, i_p, M):
    """Eigenvalues and MUSIC over the cell's first N_DRAW scenes at each coherence in RHOS, and the shown scene's
    MUSIC spectrum at each (cell_scenes keeps every other draw of the stream)."""
    H = E.HOF["music"]
    out = dict(rhos=RHOS, nu={}, g={}, spec={}, raw={})
    for r in RHOS:
        nus, gs = [], []
        for k, (gt, x, _) in enumerate(E.cell_scenes(CELL, F.COL, n=N_DRAW, rho=r)):
            R = x @ x.conj().T / x.shape[1]
            nu = np.sort(np.real(np.linalg.eigvalsh(R)))[::-1]
            nus.append(nu / nu[0])
            gs.append(DS.gospa_sets(H.music(x, M), np.sort(gt)))
            if k == i_p:
                out["spec"][r], out["raw"][r] = H.last_spectrum.copy(), np.asarray(H.music(x, M))
                if r == float(E.SCEN[CELL][2]):
                    assert np.array_equal(x, F.scene(CELL, i_p)[1])
        out["nu"][r], out["g"][r] = np.array(nus), np.array(gs)
    return out


def _surface(E, np, x, refine):
    R = x @ x.conj().T / x.shape[1]
    g = E.MG[::SURF_STEP]
    Ag = E.A[:, ::SURF_STEP]
    fit = E.fit_pairs(Ag, Ag, R)
    ok = (g[:, None] < g[None, :]) & E.apart(g[:, None], g[None, :])
    path = [refine["seeds"].tolist()] + [s["pair"] for s in refine["steps"]]
    return dict(grid=g, fit=fit, ok=ok, trR=float(np.real(np.trace(R))), path=path, step=float(g[1] - g[0]))


def _crb(E, np, x, gt, M):
    ang = np.sort(gt)
    Am = np.stack([E.steer(a) for a in ang], axis=1)
    dd = 0.05                                                    # crb_scene's central-difference step [deg]
    D = np.stack([(E.steer(a + dd) - E.steer(a - dd)) / (2 * np.deg2rad(dd)) for a in ang], axis=1)
    N, T = x.shape
    Pinv = np.linalg.pinv(Am)
    S = Pinv @ x
    Pp = np.eye(N) - Am @ Pinv
    s2 = float(np.sum(np.abs(Pp @ x) ** 2) / max(T * (N - M), 1))
    Ps = S @ S.conj().T / T
    G = D.conj().T @ Pp @ D
    J = (2.0 * T / s2) * np.real(G * Ps.T)
    crb = np.rad2deg(np.sqrt(np.abs(np.diag(np.linalg.inv(J)))))
    assert _close(crb, E.crb_scene(x, ang, M))
    return dict(ang=ang, A=Am, D=D, Pp=Pp, s2=s2, Ps=Ps, G=G, J=J, crb=crb, dd=dd)


def _sigma(E, F, np, M):
    """Lite's own mu and sigma over the cell's first N_DRAW scenes: the residual each sigma should track."""
    m = E.LEARNED[F.DOM]["lite"].eval()
    r, s = [], []
    for gt, x, _ in E.cell_scenes(CELL, F.COL, n=N_DRAW):
        mu = E.md_raw(m, x, M)
        sg = np.rad2deg(m.last_sigma[0].cpu().numpy())
        o = np.argsort(mu)
        r.append(mu[o] - np.sort(gt))
        s.append(sg[o])
    return dict(r=np.array(r), sig=np.array(s))


def _boot(DS, np):
    """The paired bootstrap of build_deck._pair_word (seed, draws and interval read from it by the builder)."""
    tr = np.load(REPO / "data/simulations/results/eval_150_traces.npz")
    ck = "Synth-to-Synth"
    gt = tr[f"{CELL}__{ck}____az"]
    g = {m: np.array([DS.gospa_sets(e[np.isfinite(e)], t) for e, t in zip(tr[f"{CELL}__{ck}____est__{m}"], gt)])
         for m in BOOT_ROWS}
    return dict(rows=BOOT_ROWS, g=g, n=len(gt))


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
    assert meta["pair"]["seed"] == i_p + 1 and meta["pair"]["cell"] == f"{CELL}|{F.COL}", meta
    D = dict(seed=i_p + 1, cell=CELL, col=F.COL, dom=F.DOM, N_DRAW=N_DRAW)
    D["model"] = _model(E, F, DS, np, i_p)
    x, gt = D["model"]["x"], np.sort(D["model"]["gt"])
    M = len(gt)
    D["music"] = _music(E, F, np, bf, x, M)
    D["du"] = _du(E, F, np, bf, x, M)
    D["refine"] = _refine(E, np, x, D["music"]["raw"], M)
    D["iaa"] = _iaa(E, np, bf, x, M)
    D["ssn"] = _ssn(E, F, np, torch, x, M)
    D["lite"] = _lite(E, F, np, torch, x, M)
    D["gospa"] = _gospa(DS, np, gt, {"Lite": D["lite"]["est"], "MUSIC raw": D["music"]["raw"]})
    D["rank"] = _rank_music(E, F, np, DS, i_p, M)
    D["surface"] = _surface(E, np, x, D["refine"])
    D["crb"] = _crb(E, np, x, gt, M)
    D["sigma"] = _sigma(E, F, np, M)
    D["boot"] = _boot(DS, np)
    D["ml_grid"] = dict(G=len(E.HOF["music"].az), lo=float(E.HOF["music"].az[0]), hi=float(E.HOF["music"].az[-1]),
                        cone=float(E.FRONT[1]), G_ml=len(E.MG))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(D, f)
    print(f"interview deep data: seed {D['seed']}, {CACHE}")


if __name__ == "__main__":
    build()
