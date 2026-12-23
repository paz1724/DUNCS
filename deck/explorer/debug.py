"""One scene, step by step, for the DoA Explorer's debug panel and block demos (Task 63, 2026-12-09).

item(): replays one scene of a run (eval_150.cell_scenes, the run's SNR and coherence) and records what each stage of
the chain did to it, under the run's own setup: the scene's ingredients, the covariance's eigenvalues, the
algorithm's spectrum (or a network's mu, sigma and the likelihood it reads), its raw angles, the refinement's climb
(eval_150.ml_ap_doa's log) and the score. Nothing is re-implemented: every value comes from the bench's functions.

block_figs(): the algorithm deck's own block figures (deck/algo_deck_figures.py) drawn on a chosen scene, into a
cache folder, with each figure's legend values. The figure functions draw two-source blocks on a pair scene and the
one-source blocks on a single scene; the other kind comes from the deck's own example scene, and the reply says so.
"""
import json, hashlib
import numpy as np
import torch

import deck.explorer.engine as X
from src.methods_pack.hof_doa import EPS as HOF_EPS     # MFOCUSS reads a pruned atom as this power
E, D = X.E, X.D
DB_FLOOR = -40.0                       # spectra are shown in dB re. their maximum, clipped here
SPEC_DECIMALS = 3
LAYER_POOL_DEG = 0.5                   # the per-layer heat map: max over each bin of this width (Hof's grid is 0.1 deg)
LAYER_DECIMALS = 1                     # its dB values
LAYERED = ("du", "mfocuss", "mft")     # algorithms whose layers (MFOCUSS iterations) the debug panel shows
WEAK_PEAK_DB = -20.0                   # a layer's marked peak under this (dB re. its max) is called a weak side lobe
FIGS = X.OUT / "figs"
FIG_CODE = X.ROOT / "deck/algo_deck_figures.py"   # a change to the figure code redraws every cached block figure
DECK_VALS = X.ROOT / "data/simulations/results/algo_deck_figures.json"   # the deck's figures' legend values
FIG_FUNCS = {                          # algorithm -> (figure function name, the scenes it takes)
    "ml": ("figs_ml", "SP"), "ml2d": ("figs_ml2d", "P"), "mlap": ("figs_mlap", "P"), "ref": ("figs_refine", "P"),
    "music": ("figs_music", "P"), "mfocuss": ("figs_mfocuss", "SP"), "iaa": ("figs_iaa", "P"), "du": ("figs_du", "SP"), "mft": ("figs_mft", "SP"),
    "ssn": ("figs_subspacenet", "P"), "dfm": ("figs_former", "P"), "lite": ("figs_former", "P")}


def _db(p):
    p = np.asarray(p, float)
    d = 10 * np.log10(np.maximum(p, 1e-300) / np.max(p))
    return np.round(np.maximum(d, DB_FLOOR), SPEC_DECIMALS).tolist()


def _r(v, k=X.DECIMALS):
    return [round(float(t), k) for t in np.atleast_1d(np.asarray(v, float))]


def scene_of(setup, cell, i):
    """(gt, x, snr, parts) of scene i (1-based) of a cell under the run's scene options."""
    parts = []
    for k, (gt, x, snr) in X.scenes(cell, i, 1, setup["snr"], setup["rho"], parts=parts):
        return np.sort(np.asarray(gt, float)), x, float(snr), parts[-1]
    raise ValueError(f"no scene {i} in {cell}")


def spectrum(setup, x, M, dom):
    """The curve the algorithm read its angles from, right after raw_estimate() ran (inside applied())."""
    alg, L = setup["alg"], E.LEARNED[dom]
    hk = X.ALGOS[alg]["hof"]
    h = E.HOF[hk] if hk else L["du"].hof if alg == "du" else X.mft_hof(setup, dom) if alg == "mft" else None
    if h is not None and h.last_skipped:          # Hof's edge rule: no DF ran; last_spectrum is the beamscan
        return dict(kind="skipped", label="beamscan (no DF ran: Hof's edge rule)", grid=_r(h.last_grid, 2),
                    db=_db(10 ** (np.asarray(h.last_spectrum) / 10)),
                    edge=round(float(h.last_grid[int(np.argmax(h.last_spectrum))]), 2))
    if hk or alg == "mft":
        return dict(kind="spectrum", label=f"{X.ALGOS[alg]['name']} spectrum", grid=_r(h.last_grid, 2),
                    db=_db(10 ** (np.asarray(h.last_spectrum) / 10)))
    if alg == "du":
        return dict(kind="spectrum", label="DU-MFOCUSS spectrum (last layer)", grid=_r(L["du"].last_grid, 2),
                    db=_db(10 ** (np.asarray(L["du"].last_spectrum) / 10)))
    if alg == "ssn":
        dm = L["mus"].diff_method
        return dict(kind="spectrum", label="SubspaceNet's MUSIC spectrum (learned covariance)",
                    grid=_r(np.rad2deg(dm.angels.detach().cpu().numpy()).ravel(), 2),
                    db=_db(dm.music_spectrum.detach().cpu().numpy().reshape(-1) ** 2))
    return likelihood(x, M)                      # ML-2D, ML-AP and the networks' MAP read the ML fit


def layers(setup, x, M, dom, raw):
    """MFOCUSS's iterations on this scene (DU-MFOCUSS's layers): the lambda and p each used, the atoms it kept, and its
    spectrum, as HofDOA.mfocuss traces them (inside applied()). None for other algorithms and for a skipped scene."""
    alg = setup["alg"]
    if alg not in LAYERED:
        return None
    if alg == "du":
        du = E.LEARNED[dom]["du"]
        h = du.hof
        lam, p = du.schedules(x, M)
        base = h.mfocuss_schedules(x, M)                 # its anchor's schedule (MFOCUSS tuned's), which DU shifts
        run = lambda tr: du(x, M, trace=tr)
    elif alg == "mft":
        h = X.mft_hof(setup, dom)
        lam, p = h.mfocuss_schedules(x, M)
        base = None
        run = lambda tr: h.mfocuss(x, M, trace=tr)
    else:
        h = E.HOF["mfocuss"]
        lam, p = h.mfocuss_schedules(x, M)
        base = None
        run = lambda tr: h.mfocuss(x, M, trace=tr)
    tr = []
    est = np.sort(np.atleast_1d(np.asarray(run(tr), float)))
    if h.last_skipped:
        return None
    if not np.array_equal(est, np.sort(raw)):              # the traced run must be the run shown
        raise RuntimeError(f"traced {alg} gave {est}, the run {raw}")
    g = np.asarray(h.last_grid, float)
    w = max(1, int(round(LAYER_POOL_DEG / float(g[1] - g[0]))))
    n = len(g) // w * w
    valid = np.abs(g) <= h.cone_deg
    heat, above, peaks, peak_db = [], [], [], []
    for t in tr:
        pw = np.where(t["power"] > 0, t["power"], HOF_EPS)
        db = 10 * np.log10(pw / pw.max())
        heat.append(np.round(np.maximum(db[:n].reshape(-1, w).max(axis=1), DB_FLOOR), LAYER_DECIMALS).tolist())
        above.append(int(np.sum(db >= DB_FLOOR)))
        pk, loc = h._peaks(db[valid], valid, M, h.min_dist)
        peaks.append(_r(loc, 2))
        peak_db.append(_r(pk, LAYER_DECIMALS))
    sched = lambda l_, p_: dict(lam=[float(v) for v in l_], p=[float(v) for v in p_])
    return dict(K=len(lam), run=len(tr), sched=sched(lam, p), base=None if base is None else sched(*base),
                base_alg="mft" if alg == "du" and E.LEARNED[dom]["du"].hof.lp_estimator is not None else "mfocuss",
                estimator=setup["params"]["estimator"] if alg == "mft" else None,
                lam_used=[t["lam"] for t in tr], p_used=[t["p"] for t in tr],
                grid=_r(g[:n].reshape(-1, w).mean(axis=1), 2), heat=heat, atoms=[t["atoms"] for t in tr],
                above=above, peaks=peaks, peak_db=peak_db, weak_db=WEAK_PEAK_DB, G=len(g), floor=DB_FLOOR, bounds=[0.0, 1.0],
                form=E.LEARNED[dom]["du"].form if alg == "du" else None,
                s_max=E.LEARNED[dom]["du"].s_max if alg == "du" else None, mcp=False)


def likelihood(x, M):
    if M == 1:
        return dict(kind="likelihood", label="ML fit for one source (beamscan)", grid=_r(E.MG, 2), db=_db(E.beamscan(x)))
    g, p = X.HELPERS["joint_profile"](x, E.A, E.MG)
    return dict(kind="likelihood", label="joint ML fit, profiled over one angle", grid=_r(g, 2), db=_db(p))


def refine_trace(setup, x, raw, M, dom):
    """The refinement's climb, update by update (eval_150.ml_ap_doa's log), as the run's refinement runs it."""
    rf, rp = setup["refine"], setup["refine_params"]
    if rf == "deployed":
        rf = "two_start" if dom in E.SSN_REFINE_DOMS else "none"
    if rf == "none":
        return dict(kind="none")

    def climb(seeds, interior=False, monotone=False):
        log = []
        est = E.ml_ap_doa(x, M, seeds=np.atleast_1d(np.asarray(seeds, float)), local=True, interior=interior,
                          monotone=monotone, log=log)
        steps = [dict(step=s["step"], sweep=s["sweep"], k=int(s["k"]),
                      frm=None if s["frm"] is None else round(float(s["frm"]), 4), to=round(float(s["to"]), 4),
                      others=_r(s["others"], 4), f=_db(s["f"])) for s in log]
        return dict(seeds=_r(seeds), est=_r(est), steps=steps, resid=round(float(E.resid(x, est)), 6))

    if rf == "ml_refine":
        c = climb(raw, rp["interior"], rp["monotone"])
        return dict(kind=rf, grid=_r(E.MG, 2), climbs=[dict(c, start="the algorithm's angles")],
                    drop_edge=rp["drop_edge"], cone_edge=E.CONE_EDGE_DEG)
    if rf == "two_start":
        a, b = climb(raw), climb(E.classic_music(x, M))
        kept = 1 if b["resid"] < a["resid"] else 0
        return dict(kind=rf, grid=_r(E.MG, 2), climbs=[dict(a, start="the network's angles"),
                                                         dict(b, start="MUSIC's angles")], kept=kept,
                    drop_edge=rp.get("drop_edge", E.REFINE_DROP_EDGE), cone_edge=E.CONE_EDGE_DEG)
    if rf == "prior":
        c = climb(raw)
        ref = E.ml_refine_count(x, raw, M, drop_edge=False)
        est, ev = E.du_deploy(x, raw, ref, M, w_inc=rp["w_inc"], w_coh=rp["w_coh"])
        return dict(kind=rf, grid=_r(E.MG, 2), climbs=[dict(c, start="DU's angles")], picked=_r(est),
                    evidence=X.clean({k: v for k, v in ev.items()}), win=E.DU_PRIOR_WIN_DEG)
    raise ValueError(rf)


def item(jid, cell, i):
    """Everything the debug stepper shows for scene i of a cell of run jid."""
    j = X.load(jid)
    st = j.setup
    if cell not in st["cells"]:
        raise ValueError(f"run {jid} has no cell {cell}")
    M = E.SCEN[cell.split("|")[0]][0]
    dom = X.COLS[cell.split("|")[1]][1]
    gt, x, snr, parts = scene_of(st, cell, i)
    R = x @ x.conj().T / x.shape[1]
    eig = np.sort(np.real(np.linalg.eigvalsh(R)))[::-1]
    with X.LOCK:
        with X.applied(st, dom):
            raw = np.atleast_1d(np.asarray(X.raw_estimate(st, x, M, dom), float))
            spec = spectrum(st, x, M, dom)
            lay = layers(st, x, M, dom, raw)
            net = X.ALGOS[st["alg"]].get("net")
            if net:                                     # the network's own mu and sigma, and the curve MAP reads
                m = X.NETS[dom][net]
                mu = E.md_raw(m, x, M)
                sig = np.rad2deg(m.last_sigma[0].detach().cpu().numpy()).ravel()
                spec["mu"], spec["sigma"] = _r(mu), _r(sig)
                spec["readout"] = st["params"]["readout"]     # map: MAP maximises this fit; raw: the picks skip it
            est = np.atleast_1d(np.asarray(X.refine(st, x, raw, M, dom), float))
            ref = refine_trace(st, x, raw, M, dom)
    sc = X.score(est, gt, x, M)
    waves = parts.get("waves")
    coh = None
    if waves is not None and len(waves) == 2:
        w = np.asarray(waves)
        coh = round(float(np.abs(np.vdot(w[0], w[1])) / (np.linalg.norm(w[0]) * np.linalg.norm(w[1]) + 1e-30)), 4)
    echoes = [dict(src=int(s), angle=round(float(a), 3), amp=round(float(g), 4)) for s, a, g in parts.get("echoes", [])]
    return X.clean(dict(
        run=jid, cell=cell, i=i, M=M, dom=dom, alg=st["alg"], gt=_r(gt), snr=round(snr, 3),
        scene=dict(echoes=echoes, powers=_r(parts.get("powers", [])), coherence=coh,
                   path_phase_deg=round(float(np.rad2deg(parts.get("path_phase", 0.0))), 2),
                   datasim=X.COLS[cell.split("|")[1]][2]),
        eig=_r(eig, 9), beamscan=dict(grid=_r(E.MG, 2), db=_db(E.beamscan(x))),
        output=spec, layers=lay, raw=_r(raw), refine=ref, est=sc["est"], score=sc))


# ---------------------------------------------------------------- block figures
_AF = _AF_STAMP = None


def _af():
    global _AF, _AF_STAMP
    if _AF is None:
        _AF_STAMP = FIG_CODE.stat().st_mtime_ns   # the figure code this process draws with
        import deck.algo_deck_figures as AF       # matplotlib + LaTeX; imported on the first block demo
        _AF = AF
    return _AF


def _fig_stamp():
    """The loaded figure code's mtime, for the cache key: a server started before an edit never files its
    drawings under the edited code's key."""
    _af()
    return _AF_STAMP


def block_figs(alg, cell=None, i=None, jid=None):
    """The deck's block figures of `alg` on scene i of a cell (default: the deck's own example scenes), under run
    jid's setup if given (else the deployed one). Returns {figure name: {url, vals}} and which scenes were used."""
    AF = _af()
    if X.ALGOS.get(alg, {}).get("pilot"):
        return pilot_block_figs(alg, cell, i, jid)
    if alg not in FIG_FUNCS:
        raise ValueError(f"no block figures for {alg!r}")
    st = X.load(jid).setup if jid else X.normalize(dict(alg=alg if alg in X.ALGOS else "music"))
    i_s, i_p = AF.pick_scenes()
    ex_cell_s, ex_cell_p = f"single|{AF.COL}", f"multipath15|{AF.COL}"
    if cell is None:
        cell = ex_cell_p
        i = i_p + 1
    M = E.SCEN[cell.split("|")[0]][0]
    dom = X.COLS[cell.split("|")[1]][1]
    gt, x, snr, _ = scene_of(st, cell, i)
    item_scene = (gt, x, snr)
    if M == 2:
        P, S = item_scene, AF.scene("single", i_s)
        used = dict(pair=f"{cell} scene {i}", single=f"{ex_cell_s} scene {i_s + 1} (the deck's example)")
    else:
        S, P = item_scene, AF.scene("multipath15", i_p)
        used = dict(single=f"{cell} scene {i}", pair=f"{ex_cell_p} scene {i_p + 1} (the deck's example)")
    key = hashlib.sha1(json.dumps([alg, cell, i, X.run_id(st) if jid else "deployed", X.code_stamp(alg),
                                 _fig_stamp()]).encode()).hexdigest()[:12]
    folder = FIGS / key
    fn, takes = FIG_FUNCS[alg]
    names = [b["fig"] for b in json.loads((X.ROOT / "deck/explorer/blocks.json").read_text(encoding="utf-8"))
             ["algorithms"][alg]["blocks"] if b.get("fig")]
    meta = folder / "vals.json"
    if not meta.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with X.LOCK:
            old = AF.PLOTS, AF.DOM, dict(AF.VALS)
            AF.PLOTS, AF.DOM = str(folder), dom
            AF.VALS.clear()
            try:
                with X.applied(st, dom) if alg in X.ALGOS else _null():
                    f = getattr(AF, fn)
                    args = (S, P) if takes == "SP" else (P,)
                    if fn == "figs_former":
                        args = (P, alg, alg)
                    f(*args)
                vals = {k: v for k, v in AF.VALS.items()}
            finally:
                AF.PLOTS, AF.DOM = old[0], old[1]
                AF.VALS.clear(); AF.VALS.update(old[2])
        meta.write_text(json.dumps(X.clean(dict(vals=vals, used=used)), ensure_ascii=False), encoding="utf-8")
    m = json.loads(meta.read_text(encoding="utf-8"))
    deck_vals = json.loads(DECK_VALS.read_text(encoding="utf-8"))["values"] if DECK_VALS.exists() else {}
    # A block whose figure the function does not draw on this scene (SubspaceNet's two-start example searches its own
    # scene) shows the deck's figure, on the deck's example scene: deck_url, and the page says so.
    figs = {n: dict(url=f"/x/fig/{key}/{n}.png", vals=m["vals"].get(n, {}), present=(folder / f"{n}.png").exists(),
                    deck_url=f"/x/deckfig/{n}.png", deck_vals=deck_vals.get(n, {})) for n in names}
    return dict(alg=alg, cell=cell, i=i, used=m["used"], figs=figs)


PILOT_CODE = (X.ROOT / "deck/explorer/pilot_figs.py", X.ROOT / "deck/swincaps_data.py")   # a change redraws


def pilot_block_figs(alg, cell=None, i=None, jid=None):
    """A pilot design's tab (Task 67): every block figure drawn live with the TRAINED network of the scene's domain
    (deck/explorer/pilot_figs.py), on a pair scene: the chosen one, else the algorithm deck's example pair (also when a
    one-source scene is chosen: these figures need two sources)."""
    import deck.explorer.pilot_figs as PF
    AF = _af()
    _, i_p = AF.pick_scenes()
    st = X.load(jid).setup if jid else X.normalize(dict(alg=alg))
    asked = None if cell is None else f"{cell} scene {i}"
    if cell is None or E.SCEN[cell.split("|")[0]][0] != 2:
        cell, i, st = f"multipath15|{AF.COL}", i_p + 1, X.normalize(dict(alg=alg))
    dom = X.COLS[cell.split("|")[1]][1]
    gt, x, snr, parts = scene_of(st, cell, i)
    stamp = [f.stat().st_mtime_ns for f in PILOT_CODE]
    key = hashlib.sha1(json.dumps([alg, cell, i, X.run_id(st) if jid else "deployed", stamp,
                                   X.code_stamp(alg)]).encode()).hexdigest()[:12]
    folder = FIGS / key
    names = [b["fig"] for b in json.loads((X.ROOT / "deck/explorer/blocks.json").read_text(encoding="utf-8"))
             ["algorithms"][alg]["blocks"] if b.get("fig")]
    used = dict(pair=f"{cell} scene {i}" + (" (the deck's example)" if asked is None else "")
                + (f" (the deck's example: {asked} has one source, and these figures need two)"
                   if asked and asked != f"{cell} scene {i}" else ""))
    meta = folder / "vals.json"
    if not meta.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with X.LOCK:
            with X.applied(st, dom):
                import matplotlib.pyplot as plt
                with plt.rc_context({"text.usetex": False}):
                    vals = PF.draw(alg, names, dict(gt=gt, x=x, snr=snr, dom=dom, cell=cell, i=i, setup=st,
                                                    parts=parts), folder)
        meta.write_text(json.dumps(X.clean(dict(vals=vals, used=used)), ensure_ascii=False), encoding="utf-8")
    m = json.loads(meta.read_text(encoding="utf-8"))
    figs = {n: dict(url=f"/x/fig/{key}/{n}.png", vals=m["vals"].get(n, {}), present=(folder / f"{n}.png").exists(),
                    deck_url=None, deck_vals={}) for n in names}
    return dict(alg=alg, cell=cell, i=i, used=m["used"], figs=figs)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
