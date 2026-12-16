"""The DoA-Swin / DoA-Caps design deck (deck/build_swincaps_deck.py): the real-run arrays behind its plots, and the
two untrained prototypes' sizes and run times.

Scene: the algorithm deck's pair (algo_deck_figures.pick_scenes: multipath15, Synth->Synth, its bench seed), and the
same draws replayed at LOW_SNR_DB (eval_150.cell_scenes' snr_range: one SNR draw either way, so angles, waveforms
and noise shape stay). Each block asserts its numbers against the production code where one exists.
Run times follow deck/net_cost.py's CPU protocol (its constants are read from its source).
Cache: data/simulations/results/swincaps_deck.pkl; MATLAB reference-check inputs: swincaps_refcheck.mat.
    python deck/swincaps_data.py          (CPU, about a minute)
"""
import ast
import inspect
import os
import pickle
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "data/simulations/results/swincaps_deck.pkl"
REFMAT = REPO / "data/simulations/results/swincaps_refcheck.mat"
CELL = "multipath15"
LOW_SNR_DB = 0.0                  # the low-SNR replay (the bench draws 6-30 dB): the regime the Swin talk targets
PROTO_SEED = 0                    # torch seed of the untrained prototypes' weights
SQUASH_MAX = 4.0                  # the squash plot's input lengths, 0 to this
SQUASH_PTS = 200
TOL = 1e-9
TOL32 = 1e-5
ENC_KEYS = ("input_proj.", "input_norm.", "pos_embed", "encoder.")   # Lite's tokens and encoder, which DoA-Caps reuses


def load():
    with open(CACHE, "rb") as f:
        return pickle.load(f)


def _close(a, b, tol=TOL):
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and float(np.max(np.abs(a - b), initial=0.0)) <= tol * max(1.0, float(np.max(np.abs(b), initial=0.0)))


def _net_cost_consts():
    """WARMUP, REPS, SCENES, COL and CPU_THREADS as deck/net_cost.py sets them (read from its source, not imported:
    it re-imports eval_150 under another name)."""
    tree = ast.parse((REPO / "deck/net_cost.py").read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            names = [t.id] if isinstance(t, ast.Name) else [e.id for e in t.elts] if isinstance(t, ast.Tuple) else []
            if set(names) & {"WARMUP", "REPS", "SCENES", "COL", "CPU_THREADS"}:
                v = ast.literal_eval(node.value)
                out.update(zip(names, v if len(names) > 1 else [v]))
    return out


def _scenes(E, F, np, i_p):
    """The pair scene at its own SNR and replayed at LOW_SNR_DB: x, truth, SNR and the path waveforms."""
    import deck.interview_deep_data as IDD
    import deck.doa_scenes as DS
    hi = IDD._model(E, F, DS, np, i_p)
    parts = []
    for gt, x, snr in E.cell_scenes(CELL, F.COL, n=i_p + 1, parts=parts, snr_range=(LOW_SNR_DB, LOW_SNR_DB)):
        pass
    rec = parts[-1]
    assert np.allclose(np.sort(gt), np.sort(hi["gt"])) and abs(snr - LOW_SNR_DB) < TOL
    assert np.allclose(rec["waves"], hi["S"])                       # the same waveforms, only the noise level moved
    lo = dict(gt=np.asarray(gt, float), x=x, snr=float(snr), S=rec["waves"])
    return dict(gt=np.sort(hi["gt"]), x=hi["x"], snr=hi["snr"], S=hi["S"], A=hi["A"]), lo


def _spectra(E, np, x, M, H, sel):
    """Beamscan, MVDR and MUSIC on Hof's grid inside the cone (dB, each to its own peak), and the network's input."""
    from src.methods_pack.hof_doa import bf_spectrum
    from src.models_pack.doa_swin import mvdr_spectrum, music_spectrum
    cone = np.abs(H.az) <= E.FRONT[1]
    Af = H.Af
    bf, mv, mu = bf_spectrum(x, Af), mvdr_spectrum(x, Af), music_spectrum(x, Af, M)
    H.music(x, M)                                                    # Hof's MUSIC: its spectrum, shifted to the ML level
    hof_mu = H.last_spectrum
    assert _close(10 * np.log10(mu) - np.max(10 * np.log10(mu)), hof_mu - np.max(hof_mu))
    R = x @ x.conj().T / x.shape[1]
    nu, Ev = np.linalg.eigh(R)
    load = inspect.signature(mvdr_spectrum).parameters["diag_load"].default
    assert _close(mv, 1.0 / np.sum(np.abs(Ev.conj().T @ Af) ** 2 / (nu[:, None] + load), axis=0))   # MVDR's eigen form
    db = lambda s: 10 * np.log10(s / np.max(s[cone]))
    return dict(az=H.az[cone], bf=db(bf)[cone], mvdr=db(mv)[cone], music=db(mu)[cone],
                raw=dict(az=H.az, bf=10 * np.log10(bf), mvdr=10 * np.log10(mv), music=10 * np.log10(mu)))


def _swin(E, np, torch, sc, H, sel):
    from src.models_pack.doa_swin import DoASwin, swin_input, window_mask, receptive_field, attention_reach
    torch.manual_seed(PROTO_SEED)
    sw = DoASwin().eval()
    D = inspect.signature(DoASwin.__init__).parameters
    floor_db = inspect.signature(swin_input).parameters["floor_db"].default
    assert int(sel.sum()) == sw.n_bins and np.isclose(H.az[sel][1] - H.az[sel][0], sw.bin_deg)
    assert np.isclose(H.az[sel][0], sw.lo_deg)
    inp = {k: swin_input(s["x"], len(s["gt"]), H.Af[:, sel], H.az[sel], sw.n_pad, floor_db) for k, s in sc.items()}
    rf = receptive_field(sw)
    span = lambda d: np.array([(np.flatnonzero(r).max() - np.flatnonzero(r).min() + 1) for r in d])
    valid = [np.arange(L) < -(-sw.n_bins * L // sw.L0) for L in sw.stage_len]     # tokens holding a real bin
    rf_deg = [dict(lo=float(span(d)[v].min() * sw.bin_deg), hi=float(span(d)[v].max() * sw.bin_deg)) for d, v in zip(rf, valid)]
    win_deg = [sw.window * sw.bin_deg * sw.L0 / L for L in sw.stage_len]
    pres, k, off, cnt = sw.targets(sc["hi"]["gt"])
    with torch.no_grad():
        p, mu, sig, c = sw(torch.tensor(inp["hi"], dtype=torch.float32)[None])
    blocks = [b for st in sw.stages for b in st]
    part = lambda mods: sum(p.numel() for m in mods for p in m.parameters())
    params = dict(total=part([sw]), embed=part([sw.embed, sw.embed_norm]), blocks=part(blocks), merges=part(sw.merges),
                  heads=part([sw.norm, sw.presence_head, sw.offset_head, sw.sigma_head, sw.count_head]),
                  block=part([blocks[0]]), attn=part([blocks[0].attn]), mlp=part([blocks[0].mlp]),
                  rel_bias=int(blocks[0].attn.rel_bias.numel()), merge=part([sw.merges[0]]))
    assert params["total"] == params["embed"] + params["blocks"] + params["merges"] + params["heads"]
    L0, W, sh = sw.L0, sw.window, blocks[1].shift
    return dict(params=params, L0=L0, n_bins=sw.n_bins, n_pad=sw.n_pad, stage_len=list(sw.stage_len), window=W, shift=sh,
                heads=blocks[0].attn.heads, dim=sw.embed.out_features, depths=[len(s) for s in sw.stages],
                mlp_ratio=blocks[0].mlp[0].out_features // sw.embed.out_features, bin_deg=sw.bin_deg, lo_deg=sw.lo_deg,
                tok_deg=sw.tok_deg, bins_per_token=sw.bins_per_token, n_valid=sw.n_valid, min_sep_tok=sw.min_sep_tok,
                offset_deg=float(np.rad2deg(sw.offset_rad)), floor_db=floor_db, n_count=sw.count_head.out_features,
                sig_range=(float(D["sigma_min_deg"].default), float(D["sigma_max_deg"].default)),
                input=inp, mask_last=window_mask(L0, W, sh)[-1], reach1=attention_reach(L0, W, 0),
                reach1s=attention_reach(L0, W, sh), rf_deg=rf_deg, win_deg=win_deg,
                n_windows=[L // W for L in sw.stage_len], centre=np.rad2deg(sw.centre.numpy()),
                tgt_pres=pres, tgt_k=k, tgt_off=off, tgt_count=cnt,
                untrained=dict(pres=p[0].numpy(), mu=np.rad2deg(mu[0].numpy()), sig=np.rad2deg(sig[0].numpy())))


def _caps(E, F, np, torch, sc, lite, lite_hi):
    from src.models_pack.doa_caps import DoACaps, squash, zf_weights, mvdr_weights
    torch.manual_seed(PROTO_SEED)
    cp = DoACaps(lite.system_model).eval()
    sd = {k: v for k, v in lite.state_dict().items() if k.startswith(ENC_KEYS) or k.startswith("map_")}
    res = cp.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys and all(not k.startswith(ENC_KEYS) for k in res.missing_keys), res
    s = sc["hi"]
    M = len(s["gt"])
    xt = torch.tensor(s["x"], dtype=torch.complex128)[None]
    with torch.no_grad():
        cp.use_map = False
        cp(xt, M)
        cp.use_map = True
    lc = {k: v[0].numpy() for k, v in cp.last_caps.items()}
    assert _close(lc["memory"], lite_hi["memory"], TOL32)            # Lite's own encoder output, token for token
    part = lambda mods: sum(p.numel() for m in mods for p in (m.parameters() if hasattr(m, "parameters") else [m]))
    enc = part([cp.input_proj, cp.input_norm, cp.encoder]) + cp.pos_embed.numel()
    params = dict(total=part([cp]), encoder=enc, primary=part([cp.primary]), W=int(cp.W.numel()),
                  heads=part([cp.angle_head, cp.sigma_head, cp.w_head]))
    assert params["total"] == params["encoder"] + params["primary"] + params["W"] + params["heads"]
    n_tok, d = lc["memory"].shape
    # What routing must learn: per token, the share of each true path in it (least-squares waveforms at the truth).
    x, A = s["x"], s["A"]
    T = x.shape[1]
    Sls = np.linalg.pinv(A) @ x                                     # [M, T]
    R = x @ x.conj().T / T
    P = np.linalg.pinv(A) @ R @ np.linalg.pinv(A).conj().T
    cov = np.array([[np.linalg.norm(A[n, m] * (P @ A.conj().T)[m]) for m in range(M)] for n in range(A.shape[0])])
    snap = np.array([[np.linalg.norm(A[:, m] * Sls[m, t]) for m in range(M)] for t in range(T)])
    share = np.vstack([cov, snap])
    share = share / share.sum(axis=1, keepdims=True)
    # Beamformers at the truth: MVDR vs zero-forcing (the w head's target), on the ML search grid's steering.
    At = np.stack([np.asarray(E.steer(t)) for t in s["gt"]], axis=1)
    beams = {}
    for key, sv in sc.items():
        Rk = sv["x"] @ sv["x"].conj().T / T
        Wm, Wz = mvdr_weights(Rk, At), zf_weights(At)
        pat = lambda Wx: 10 * np.log10(np.maximum(np.abs(Wx.conj().T @ E.A) ** 2, 1e-12))
        corr = lambda Wx: [float(np.abs(np.vdot(sv["S"][m], Wx[:, m].conj() @ sv["x"]))
                                 / (np.linalg.norm(sv["S"][m]) * np.linalg.norm(Wx[:, m].conj() @ sv["x"]))) for m in range(M)]
        assert _close(np.abs(Wz.conj().T @ At), np.eye(M), 1e-9) and _close(np.real(np.sum(Wm.conj() * At, 0)), np.ones(M), 1e-9)
        beams[key] = dict(mvdr=pat(Wm), zf=pat(Wz), corr_mvdr=corr(Wm), corr_zf=corr(Wz))
    # The physics decoder: R rebuilt at the truth, at Lite's network angles and at the beamscan's two peaks.
    angs = {"truth": s["gt"], "Lite network": np.sort(lite_hi["mu"]), "beamscan peaks": np.sort(E.HOF["ml"].ml(x, M))}
    phys = {}
    with torch.no_grad():
        for k, a in angs.items():
            if len(a) != M:
                continue
            Rp, eta, loss = cp.physics_decoder(xt, torch.tensor(np.deg2rad(a))[None])
            phys[k] = dict(theta=a, Rp=Rp[0].numpy(), eta=float(eta[0]), loss=float(loss[0]))
    Ai = np.stack([np.asarray(E.steer(t)) for t in s["gt"]], axis=1)          # exact steering: the interpolation's error
    PA = Ai @ np.linalg.pinv(Ai)
    Rx = PA @ R @ PA + np.real(np.trace((np.eye(len(R)) - PA) @ R)) / (len(R) - M) * np.eye(len(R))
    assert np.linalg.norm(Rx - phys["truth"]["Rp"]) / np.linalg.norm(Rx) < 1e-2
    sq = np.linspace(0, SQUASH_MAX, SQUASH_PTS)
    sqv = squash(torch.tensor(sq)[:, None]).numpy()[:, 0]
    D = inspect.signature(DoACaps.__init__).parameters
    return dict(params=params, n_tok=n_tok, d=d, n_prim=cp.n_prim, caps_dim=cp.caps_dim, caps_per_token=cp.n_prim // n_tok,
                n_src=cp.W.shape[1], src_dim=cp.W.shape[2], routing_iters=cp.routing_iters, presence_th=cp.presence_th,
                w_init_std=float(D["w_init_std"].default), memory=lc["memory"],
                u_len=np.linalg.norm(lc["u"], axis=-1), u_pre=np.linalg.norm(cp.primary(torch.tensor(lc["memory"])).detach().numpy()
                                                                      .reshape(cp.n_prim, cp.caps_dim), axis=-1),
                coupling=lc["coupling"], v_len=np.linalg.norm(lc["v"], axis=-1), share=share,
                sq_in=sq, sq_out=sqv, beams=beams, grid=E.MG.copy(), phys=phys, R=R, gt=s["gt"])


TRAINED = {"DoA-Swin (trained)": ("DoASwin", {}, "doaswin_150MHz_synth.pt"),    # the pilot's synth checkpoints, timed
           "DoA-Caps (trained)": ("DoACaps", {}, "doacaps_150MHz_synth.pt"),    # when they exist
           "DoA-Swin-Cov (trained)": ("DoASwin", {"cov_channels": True}, "doaswincov_150MHz_synth.pt"),   # step B
           "DoA-Swin-Tok (trained)": ("DoASwin", {"cov_channels": True, "cov_token": True},             # step C
                                      "doaswintok_150MHz_synth.pt")}
REFINED = ("DoA-Swin (trained)", "DoA-Swin-Cov (trained)")   # step A: their network angles, then eval_150.ml_refine_count


def _timing(E, np, torch, lite, H, sel):
    """Milliseconds per two-source scene, batch 1, one CPU thread, interleaved in alternating order (net_cost.py)."""
    from src.models_pack.doa_swin import DoASwin, swin_input, map_readout
    from src.models_pack.doa_caps import DoACaps
    nc = _net_cost_consts()
    torch.set_num_threads(nc["CPU_THREADS"])
    scen, M = next((s, m) for s, m in nc["SCENES"] if m == 2)
    torch.manual_seed(PROTO_SEED)
    sw, cp = DoASwin().eval(), DoACaps(lite.system_model).eval()
    cp.load_state_dict({k: v for k, v in lite.state_dict().items() if k.startswith(ENC_KEYS) or k.startswith("map_")},
                       strict=False)
    Af, az = H.Af[:, sel], H.az[sel]
    scenes = [(x, torch.tensor(x, dtype=torch.complex128)[None]) for _, x, _ in E.cell_scenes(scen, nc["COL"], n=nc["WARMUP"] + nc["REPS"])]

    def swin(x, xt, readout=True):
        s = torch.tensor(swin_input(x, M, Af, az, sw.n_pad), dtype=torch.float32)[None]
        mu, sig = sw.propose(*sw(s)[:3], M)
        return map_readout(lite, xt, mu, sig) if readout else mu

    def net_only(m, xt):
        m.use_map = False
        try:
            return m(xt, M)[0]
        finally:
            m.use_map = True
    run = {"DoAFormer-Lite": lambda x, xt: lite(xt, M)[0], "DoAFormer-Lite (network only)": lambda x, xt: net_only(lite, xt),
           "DoA-Swin": swin, "DoA-Swin (network only)": lambda x, xt: swin(x, xt, False),
           "DoA-Swin (spectra only)": lambda x, xt: swin_input(x, M, Af, az, sw.n_pad),
           "DoA-Caps": lambda x, xt: cp(xt, M)[0], "DoA-Caps (network only)": lambda x, xt: net_only(cp, xt)}
    # The pilot's trained checkpoints (2026-12-15), when they exist: their sigma sets the readout's window, so these are
    # the designs' real times. DoA-Swin trained computes its spectra in torch (DoASwinNet.spectra), the prototype in numpy.
    for name, (mt, pr, wf) in TRAINED.items():
        if os.path.exists(REPO / "data/weights" / wf):
            m = E.build(mt, pr, wf).cpu().eval()
            run[name] = lambda x, xt, m=m: m(xt, M)[0]
            run[name.replace(")", ", network only)")] = lambda x, xt, m=m: net_only(m, xt)
            if name in REFINED:
                run[name.replace(" (trained)", " + ML refine (trained)")] = \
                    lambda x, xt, m=m: E.ml_refine_count(x, np.rad2deg(net_only(m, xt).numpy()).ravel(), M)
    t = {k: [] for k in run}
    names = list(run)
    with torch.no_grad():
        for i, (x, xt) in enumerate(scenes):
            for k in (names if i % 2 == 0 else names[::-1]):
                t0 = time.perf_counter()
                run[k](x, xt)
                dt = time.perf_counter() - t0
                if i >= nc["WARMUP"]:
                    t[k].append(dt)
    return dict(ms={k: 1e3 * float(np.median(v)) for k, v in t.items()}, scenario=scen, threads=torch.get_num_threads(),
                reps=nc["REPS"], warmup=nc["WARMUP"])


WHY_CELL = ("multipath15", "Synth→Synth")      # why Swin trails (2026-12-16): the worked example's cell, dev set
SWIN_BAD_DEG, LITE_GOOD_DEG = 6.0, 2.0          # a clear case: Swin run 2's GOSPA above, Lite's below
PILOT_RES = REPO / "data/simulations/results"


def _token_walk(np, torch, st, X, M):
    """Step C's covariance token on one scene, block by block (DoASwin.forward's own order): per block the token's
    attention over the stage's tokens and itself (WindowAttention.token_weights, mean of heads) and each token's
    attention weight on the token (WindowAttention.forward's last column, recomputed here, mean of heads, in angle
    order). Asserted to end in the network's own presence."""
    net = st.net
    out = []
    with torch.no_grad():
        s, t = st.spectra(X, M), st.token_input(X, M)
        h = net.embed_norm(net.embed(s.transpose(1, 2)))
        g = net.token_norm(net.token_embed(t))
        for k, blocks in enumerate(net.stages):
            for b, blk in enumerate(blocks):
                hn, gn = blk.norm1(h), blk.norm1(g)
                a = blk.attn
                L, C = hn.shape[1], hn.shape[2]
                hw = torch.roll(hn, -blk.shift, dims=1) if blk.shift else hn
                hw = hw.reshape(L // blk.window, blk.window, C)
                q, kk, _ = a.qkv(hw).reshape(hw.shape[0], blk.window, 3, a.heads, C // a.heads).permute(2, 0, 3, 1, 4)
                att = (q @ kk.transpose(-2, -1)) * a.scale + a.rel_bias[a.rel_idx].permute(2, 0, 1)[None]
                if blk.blocked is not None:
                    att = att.masked_fill(blk.blocked[:, None], float("-inf"))
                kg = a.qkv(gn)[:, C:2 * C].reshape(1, a.heads, 1, C // a.heads)
                on_g = torch.cat([att, (q @ kg.transpose(-2, -1)) * a.scale], dim=-1).softmax(-1)[..., -1]
                on_g = on_g.mean(1).reshape(L)                       # [L] in the shifted order
                on_g = torch.roll(on_g, blk.shift) if blk.shift else on_g
                out.append(dict(stage=k, block=b, L=L, reads=a.token_weights(gn, hn)[0].mean(0).numpy(),
                                on_token=on_g.numpy()))
                h, g = blk(h, g)
            if k < len(net.merges):
                h = net.merges[k](h)
        pres = net.presence_head(net.norm(h)).squeeze(-1)
        assert torch.allclose(pres, net(s, t)[0], atol=1e-6), "the walk is not the network's forward"
    return out


def _why(E, np, torch):
    """Why DoA-Swin trails, and pilot step B (2026-12-16): one dev pair scene of WHY_CELL where none of Swin's input
    spectra shows both sources, Lite (readout and network) gets the pair right and Swin run 2 (both) does not, with
    GOSPA above SWIN_BAD_DEG (Swin) and below LITE_GOOD_DEG (Lite); the highest SNR of those. Its spectra, the
    covariance channels of step B, each Swin network's presence, and the rows' angles, asserted equal to the pilot's
    (deck/swincaps_pilot.py dev: run it first). None before the step-B checkpoints exist."""
    import json
    saved = sys.argv[:], os.environ.get("SWINCAPS_PILOT_ARGS")
    meta = json.loads((PILOT_RES / "swincaps_pilot_dev.json").read_text(encoding="utf-8"))["meta"]
    os.environ["SWINCAPS_PILOT_ARGS"] = f"dev {meta['n_per_cell']} 1"      # the pilot's dev stream, read at its import
    import deck.swincaps_pilot as P
    sys.argv = saved[0]
    if saved[1] is None:
        os.environ.pop("SWINCAPS_PILOT_ARGS")
    else:
        os.environ["SWINCAPS_PILOT_ARGS"] = saved[1]
    if not P.HAS_SWINC:
        return None
    P.E = E
    Z = np.load(PILOT_RES / "swincaps_pilot_dev.npz")
    key = "|".join(WHY_CELL)
    gt_all = Z[f"{key}|gt"]
    right = lambda row: np.array([P.right_pair(e[np.isfinite(e)], g) for e, g in zip(Z[f"{key}|est|{row}"], gt_all)])
    cand = (~Z[f"{key}|shown"] & right(P.LITE) & right(P.LITE + P.NO) & ~right(P.SWIN) & ~right(P.SWIN + P.NO)
            & (Z[f"{key}|{P.SWIN}"] > SWIN_BAD_DEG) & (Z[f"{key}|{P.LITE}"] < LITE_GOOD_DEG))
    snr = Z[f"{key}|snr"]
    i = int(np.flatnonzero(cand)[np.argmax(snr[cand])])
    gt, x, s = next(sc for j, sc in enumerate(P.scenes(*WHY_CELL)) if j == i)
    gt = np.sort(np.asarray(gt, float))
    assert np.allclose(gt, gt_all[i]) and abs(s - snr[i]) < TOL, "not the pilot's scene"
    M = len(gt)
    sw = E.build("DoASwin", {}, "doaswin_150MHz_synth.pt").cpu().eval()
    sc = E.build("DoASwin", {"cov_channels": True}, P.SWINC_WF.format(dom="synth")).cpu().eval()
    lite = E.LEARNED["synth"]["lite"]
    X = torch.tensor(x, dtype=torch.complex128)[None]
    n = sw.net
    with torch.no_grad():
        inp = sc.spectra(X, M)[0].double().numpy()
        pres = {r: torch.sigmoid(m.net(m.spectra(X, M))[0])[0, :n.n_valid].numpy() for r, m in ((P.SWIN, sw), (P.SWINC, sc))}
    est = {P.SWIN: E.md_(sw, x, M), P.SWIN + P.NO: E.md_raw(sw, x, M), P.SWINC: E.md_(sc, x, M),
           P.SWINC + P.NO: E.md_raw(sc, x, M), P.LITE: E.md_(lite, x, M)}
    est[P.SWINR] = E.ml_refine_count(x, est[P.SWIN + P.NO], M)
    est[P.SWINCR] = E.ml_refine_count(x, est[P.SWINC + P.NO], M)
    walk, params_tok, tok_in, g0 = None, None, None, None
    if P.HAS_SWINT:                                                 # step C on the same scene
        st = E.build("DoASwin", {"cov_channels": True, "cov_token": True}, P.SWINT_WF.format(dom="synth")).cpu().eval()
        est[P.SWINT], est[P.SWINT + P.NO] = E.md_(st, x, M), E.md_raw(st, x, M)
        with torch.no_grad():
            pres[P.SWINT] = torch.sigmoid(st.trunk(X, M)[0])[0, :n.n_valid].numpy()
        walk = _token_walk(np, torch, st, X, M)
        with torch.no_grad():                                       # the token's input and its start, g(0)
            tok_in = st.token_input(X, M)
            g0 = st.net.token_norm(st.net.token_embed(tok_in))[0].numpy()
            tok_in = tok_in[0].numpy()
        params_tok = sum(p.numel() for p in st.net.parameters())
    from src.models_pack.doa_swin import receptive_field            # how far a last-stage token sees [deg]
    reach = {}
    for r, m in ((P.SWINC, sc),) + (((P.SWINT, st),) if P.HAS_SWINT else ()):
        wd = receptive_field(m.net)[-1][:n.n_valid].sum(axis=1) * n.bin_deg
        reach[r] = [float(wd.min()), float(np.median(wd)), float(wd.max())]
    from src.models_pack.doa_swin import cov_channels_torch            # any N bins' channels give back R_n (float64)
    with torch.no_grad():
        ch = cov_channels_torch(X, sc.Af, n.n_pad)[0, :, :n.n_bins].numpy()
    N_el = x.shape[0]
    kk = np.linspace(0, n.n_bins - 1, N_el).astype(int)
    Rn = x @ x.conj().T / x.shape[1]
    Rn = Rn / np.linalg.norm(Rn)
    Ra = ch[:N_el, kk] + 1j * ch[N_el:, kk]
    rec_err = float(np.max(np.abs(Ra @ np.linalg.inv(sc.Af.numpy()[:, kk]) - Rn)))
    assert rec_err < 1e-9, rec_err
    for r, v in est.items():                                       # the same numbers as the pilot's dev run
        ref = Z[f"{key}|est|{r}"][i]
        assert np.allclose(np.sort(v), ref[np.isfinite(ref)], atol=1e-6), (r, v, ref)
    return dict(cell=WHY_CELL, i=i, snr=float(s), gt=gt, n_cand=int(cand.sum()), n_cell=len(cand),
                az=n.lo_deg + n.bin_deg * np.arange(n.n_bins), inp=inp[:, :n.n_bins], tok=np.rad2deg(n.centre.numpy()[:n.n_valid]),
                pres=pres, est={r: np.sort(v) for r, v in est.items()},
                params_cov=sum(p.numel() for p in sc.net.parameters()), rec_err=rec_err, rec_bins=kk,
                walk=walk, params_tok=params_tok, reach=reach, tok_in=tok_in, g0=g0)


def build():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")          # CPU: the same numbers on every machine
    sys.argv = [sys.argv[0], "all"]                              # algo_deck_figures and eval_150 read argv at import
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import numpy as np
    import torch
    import scipy.io
    import deck.algo_deck_figures as F
    import deck.interview_deep_data as IDD
    from src.models_pack.doa_swin import DoASwin
    E = F.E
    i_s, i_p = F.pick_scenes()
    hi, lo = _scenes(E, F, np, i_p)
    sc = {"hi": hi, "lo": lo}
    H = E.HOF["music"]
    bin_deg = inspect.signature(DoASwin.__init__).parameters["bin_deg"].default
    sel = (np.abs(H.az) <= E.FRONT[1]) & np.isclose(np.round(H.az / bin_deg) * bin_deg, H.az)
    M = len(hi["gt"])
    D = dict(seed=i_p + 1, cell=CELL, col=F.COL, low_snr=LOW_SNR_DB, snr=hi["snr"], gt=hi["gt"], cone=float(E.FRONT[1]))
    D["spec"] = {k: _spectra(E, np, s["x"], M, H, sel) for k, s in sc.items()}
    D["swin"] = _swin(E, np, torch, sc, H, sel)
    lite = E.LEARNED[F.DOM]["lite"].eval()
    D["lite"] = {k: IDD._lite(E, F, np, torch, s["x"], M) for k, s in sc.items()}
    D["caps"] = _caps(E, F, np, torch, sc, lite, D["lite"]["hi"])
    D["timing"] = _timing(E, np, torch, lite, H, sel)
    D["why"] = _why(E, np, torch)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(D, f)
    scipy.io.savemat(REFMAT, {"x_hi": hi["x"], "x_lo": lo["x"], "az": D["spec"]["hi"]["raw"]["az"], "M": float(M),
                              "gt": hi["gt"], "cone": D["cone"],
                              **{f"{s}_{k}_dB": D["spec"][k]["raw"][s] for s in ("bf", "mvdr", "music") for k in sc}})
    print(f"swincaps data: seed {D['seed']}, SNR {hi['snr']:.2f} / {LOW_SNR_DB:g} dB; Swin {D['swin']['params']['total']} "
          f"weights, Caps {D['caps']['params']['total']}; ms {D['timing']['ms']}")
    print(f"{CACHE}\n{REFMAT}")


if __name__ == "__main__":
    build()
