"""DU-MFOCUSS's refinement with a prior on DU's own angles, tuned on DEV scenes (never the bench), 2026-11-23.

The MAP gate (eval_150.du_gate) chooses between DU's own output and its ML refinement. On the bench it is still
above DU's own output in 4 of 6 multipath cells, and no gate of that kind can be at or below both MFOCUSS + ML
refine and DU's own output in every scene type (du_refine_gate.json, map_limit). A refinement with a prior can land
between the two. For a pair it picks

    theta = argmin  w(rho) * N T ln tr[P_perp(theta) R]  +  sum_m (theta_m - raw_m)^2          [deg^2]

over the pairs of Hof's ML grid (eval_150.MG, 0.1 deg) within +/- win of DU's own angles (raw), first angle below the
second and the two apart() (Hof's 3-deg spacing), plus DU's own pair and its ML refinement (eval_150.ml_refine_count),
so a source DU missed can still be reached. w = exp((1 - rho) ln w_inc + rho ln w_coh), rho = |rho| at the refined
angles ("coh_ref") or at DU's own ("coh"). A Gaussian prior of width sigma on DU's angles and a likelihood weight beta
give w = 2 sigma^2 beta. win = 0 leaves the two candidates of the MAP gate (with the summed squared move, not the
largest): the gate is this rule's special case. One source, and a DU output with fewer than M angles, refine as before.

For each scene and window only the candidates that win for SOME w are kept: the lower-left convex hull of
(N T ln tr[P_perp R], squared move). Choosing among them for any (w_inc, w_coh) is then a lookup, so the grids are
scanned whole. The pick follows deck/du_refine_gate.py's rule on the same dev scenes (its generator, seeds and
pairings): pooled, no type's RMS GOSPA above MFOCUSS + ML refine; alone, no seed set trailing it (paired bootstrap);
then the lowest mean ratio. Also reported: the worst type ratio to DU's own output, and the MAP gate on the same scenes.

    python deck/du_prior_refine.py [n_per_pairing_per_seed] [workers]   -> data/simulations/results/du_prior_refine.json
"""
import sys, os, json, time
N_PER = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
sys.argv = [sys.argv[0]]                                   # du_refine_gate and eval_150 parse their own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool
import deck.du_refine_gate as G                            # dev scenes, seeds, pairings, the selection rule

OUT = r"c:/GitHub/DUNCS/data/simulations/results/du_prior_refine.json"
WIN_GRID = (0.0, 1.0, 2.0, 4.0, 6.0)                       # search half-width around DU's own angles [deg]
W_INC_GRID = 10.0 ** (np.arange(0, 41) / 8)                # w at rho = 0 [deg^2]: 1 ... 1e5, as the MAP gate's grid
W_COH_GRID = 10.0 ** (np.arange(-24, 25) / 8)              # w at rho = 1 [deg^2]: 1e-3 ... 1e3
RHO_KEYS = ("coh_ref", "coh")                              # |rho| at the refined angles, or at DU's own
WIN_TOL = 1e-6                                             # grid angles are rounded to 0.1 deg: a window edge counts
POWER_FLOOR = 1e-12                                        # tr[P_perp R] >= this * tr R (a perfect fit is not -inf)
E = None


def _init():
    global E
    G._init()
    E = G.E


def lower_hull(L, D):
    """Indices of the candidates that minimise w * L + D for some w > 0 (the lower-left convex hull), D ascending."""
    o = np.lexsort((L, D))
    run = np.minimum.accumulate(L[o])
    par = o[L[o] < np.concatenate([[np.inf], run[:-1]])]  # Pareto: as the move grows, the residual must fall
    h = []
    for i in par[::-1]:                                    # L ascending: the monotone chain's lower hull
        while len(h) >= 2 and ((L[h[-1]] - L[h[-2]]) * (D[i] - D[h[-2]])
                               - (D[h[-1]] - D[h[-2]]) * (L[i] - L[h[-2]])) <= 0:
            h.pop()
        h.append(i)
    return h[::-1]


def hulls(x, raw, ref, gt):
    """Per window: the hull candidates' [N T ln tr[P_perp R], squared move, GOSPA]."""
    from deck.doa_scenes import gospa_sets
    R = (x @ x.conj().T) / x.shape[1]
    t = float(np.real(np.trace(R)))
    L = lambda fit: x.size * np.log(np.maximum(t - fit, POWER_FLOOR * t))
    w_max = max(WIN_GRID)
    i1 = np.flatnonzero(np.abs(E.MG - raw[0]) <= w_max + WIN_TOL)
    i2 = np.flatnonzero(np.abs(E.MG - raw[1]) <= w_max + WIN_TOL)
    a1, a2 = E.MG[i1][:, None], E.MG[i2][None, :]
    Lg = L(E.fit_pairs(E.A[:, i1], E.A[:, i2], R))
    ok = (a1 < a2) & E.apart(a1, a2)
    d1, d2 = np.broadcast_to(np.abs(a1 - raw[0]), Lg.shape), np.broadcast_to(np.abs(a2 - raw[1]), Lg.shape)
    pair = lambda a, b: L(E.fit_pairs(E.steer(a)[:, None], E.steer(b)[:, None], R))[0, 0]
    extra = [(raw, pair(*raw), 0.0), (ref, pair(*ref), float(np.sum((ref - raw) ** 2)))]
    out = {}
    for win in WIN_GRID:
        m = ok & (d1 <= win + WIN_TOL) & (d2 <= win + WIN_TOL)
        ang = np.stack([np.broadcast_to(a1, Lg.shape)[m], np.broadcast_to(a2, Lg.shape)[m]], axis=1)
        Lc = np.concatenate([Lg[m], [e[1] for e in extra]])
        Dc = np.concatenate([d1[m] ** 2 + d2[m] ** 2, [e[2] for e in extra]])
        ang = np.concatenate([ang, np.stack([e[0] for e in extra])])
        h = lower_hull(Lc, Dc)
        out[win] = np.array([[Lc[i], Dc[i], gospa_sets(ang[i], gt)] for i in h])
    return out


def _score(args):
    from deck.doa_scenes import gospa_sets
    seed, pairing, dom, scenes = args
    du = E.LEARNED[dom]["du"]
    out = []
    for x, gt, kind in scenes:
        M = len(gt)
        raw = np.sort(np.atleast_1d(du(x, M)).astype(float))
        ref = np.sort(np.atleast_1d(E.ml_refine_count(x, raw, M, drop_edge=False)).astype(float))
        # MFOCUSS + ML refine as tuned against (2026-11-23, before the bench dropped pair angles on the cone edge)
        mf = E.ml_refine_count(x, E.HOF["mfocuss"].mfocuss(x, M), M, drop_edge=False)
        r = dict(seed=seed, pairing=pairing, kind=kind, M=M, n_raw=len(raw), g_raw=float(gospa_sets(raw, gt)),
                 g_ref=float(gospa_sets(ref, gt)), g_mf=float(gospa_sets(mf, gt)),
                 g_gate=float(gospa_sets(E.du_gate(x, raw, ref, M)[0], gt)))
        if M >= 2 and len(raw) == M and len(ref) == M:
            r.update(coh=E.coherence(x, raw), coh_ref=E.coherence(x, ref), hull=hulls(x, raw, ref, gt))
        out.append(r)
    return out


def main():
    t0 = time.time()
    _init()
    jobs = []
    for seed in G.DEV_SEEDS:
        for name, dom, datasim in G.PAIRINGS:
            sc = G._scenes(name, datasim, N_PER, seed)
            jobs += [(seed, name, dom, sc[i::WORKERS]) for i in range(WORKERS)]
    with Pool(WORKERS, initializer=_init) as pool:
        rows = [r for part in pool.map(_score, jobs) for r in part]
    # the selection rule's bootstrap draws, built exactly as du_refine_gate.main builds them
    rng = np.random.default_rng(G.BOOT_SEED)
    boot, boot_each = {}, {}
    for k in sorted({(r["pairing"], r["kind"]) for r in rows}):
        idx = np.array([i for i, r in enumerate(rows) if (r["pairing"], r["kind"]) == k])
        boot[k] = (idx, np.array([rows[i]["g_mf"] for i in idx]), rng.integers(0, len(idx), (G.BOOT, len(idx))))
    for k in sorted({(r["seed"], r["pairing"], r["kind"]) for r in rows}):
        idx = np.array([i for i, r in enumerate(rows) if (r["seed"], r["pairing"], r["kind"]) == k])
        boot_each[k] = (idx, np.array([rows[i]["g_mf"] for i in idx]), rng.integers(0, len(idx), (G.BOOT, len(idx))))
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
    g_ref, g_raw = np.array([r["g_ref"] for r in rows]), np.array([r["g_raw"] for r in rows])
    hp = np.array([i for i, r in enumerate(rows) if "hull" in r])          # scenes the prior refinement decides
    K = max(len(rows[i]["hull"][w]) for i in hp for w in WIN_GRID)
    pad = lambda w, j, fill: np.array([np.concatenate([rows[i]["hull"][w][:, j],
                                                      np.full(K - len(rows[i]["hull"][w]), fill)]) for i in hp])
    H = {w: (pad(w, 0, 0.0), pad(w, 1, np.inf), pad(w, 2, np.nan)) for w in WIN_GRID}
    rho = {k: np.array([rows[i][k] for i in hp]) for k in RHO_KEYS}

    def gospa(key, win, wi, wc):
        w = np.exp((1 - rho[key]) * np.log(wi) + rho[key] * np.log(wc))
        Lh, Dh, Gh = H[win]
        g = g_ref.copy()
        g[hp] = Gh[np.arange(len(hp)), np.argmin(w[:, None] * Lh + Dh, axis=1)]
        return g
    ratio = lambda g: [rms(g[idx]) / rms(gm) for idx, gm, _ in boot.values()]
    to_own = lambda g: max(rms(g[idx]) / rms(g_raw[idx]) for idx, _, _ in boot.values())
    res = {"dev_seeds": list(G.DEV_SEEDS), "n_per_pairing": N_PER * len(G.DEV_SEEDS),
           "pairings": [p[0] for p in G.PAIRINGS], "max_ratio": G.MAX_RATIO, "win_grid": list(WIN_GRID),
           "hull_max_candidates": int(K), "settings": {}}
    for name, g in (("map_gate", np.array([r["g_gate"] for r in rows])), ("always_refine", g_ref), ("own", g_raw)):
        e = G.evaluate(rows, None, None, boot, boot_each, g=g)
        res[name] = dict(mean_ratio=e["mean_ratio"], no_cost=e["no_cost"], no_trail_each=e["no_trail_each"],
                         worst_ratio_to_own=to_own(g), ratios=e["ratios"])
    for key in RHO_KEYS:
        for win in WIN_GRID:
            cand = sorted((float(np.mean(v)), float(max(v)), wi, wc) for wi in W_INC_GRID for wc in W_COH_GRID
                          for v in [ratio(gospa(key, win, wi, wc))])
            best = None
            for mean, mx, wi, wc in cand:                  # the lowest-mean candidate that passes the strict rule
                if mx <= G.MAX_RATIO:
                    g = gospa(key, win, wi, wc)
                    e = G.evaluate(rows, None, None, boot, boot_each, g=g)
                    if e["no_trail_each"]:
                        best = dict(w_inc=float(wi), w_coh=float(wc), qualifies=True, mean_ratio=e["mean_ratio"],
                                    worst_ratio_to_own=to_own(g), ratios=e["ratios"], words=e["words"])
                        break
            res["settings"][f"{key}|{win:g}"] = best or dict(qualifies=False, mean_ratio=cand[0][0])
            print(f"{key} win {win:g}: " + (f"w_inc {best['w_inc']:.4g} w_coh {best['w_coh']:.4g} mean ratio "
                                             f"{best['mean_ratio']:.4f} worst to own {best['worst_ratio_to_own']:.3f}"
                                             if best else "none qualifies"), flush=True)
    ok = {k: v for k, v in res["settings"].items() if v["qualifies"]}
    res["picked"] = min(ok, key=lambda k: ok[k]["mean_ratio"]) if ok else None
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    print(json.dumps({"picked": res["picked"], "pick": ok.get(res["picked"]), "map_gate": res["map_gate"]["mean_ratio"],
                      "map_gate_worst_to_own": res["map_gate"]["worst_ratio_to_own"]}, indent=1, default=str)[:1500])
    print("SAVED", OUT, f"({res['seconds']} s)")


if __name__ == "__main__":
    main()
