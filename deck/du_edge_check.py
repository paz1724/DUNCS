"""DU-MFOCUSS's deployed pair angles on the +/-70 deg cone edge: keep them (the bench), drop them, or keep one only
when it explains enough power? Checked on DEV scenes only (2026-12-02, design D4, the user: "implement all").

The "+ ML refine" rows drop a pair angle the refinement leaves on the cone edge (eval_150.drop_cone_edge, since
2026-11-23). DU-MFOCUSS's prior search gets all M refined angles (REFINE_KEEP_EDGE) and its deployed row reports what
the search picks, edge angles included: on the bench of 2026-12-01, 11 pair estimates at +/-70 deg (GUI check, agent E).
Variants of the deployed row (eval_150.du_deploy), each against "keep":
  drop     eval_150.drop_cone_edge on the deployed angles;
  keep_if  an edge angle stays if the power it explains, its partner projected out, exceeds EDGE_KEEP_RATIO times the
           power its partner adds (deck/refine_edge_keep.py's R3, the detection option of 2026-11-24); else dropped.
           Two edge angles are both dropped.
Scenes: deck/du_refine_gate.py's generator, seeds (DEV_SEEDS) and pairings; pair scenes only (one source keeps its
angle). Rule, as deck/du_refine_gate.py's: per pairing x scene type the RMS GOSPA ratio to "keep" and the paired-
bootstrap word, pooled over the seed sets and per set; a variant is adopted only if no type trails, pooled or on a set
alone, and it beats somewhere pooled. Of two that qualify, the lower mean ratio.

    CUDA_VISIBLE_DEVICES=-1 python deck/du_edge_check.py [n_per_pairing_per_seed] [workers]
        -> data/simulations/results/du_edge_check.json
"""
import sys, os, json, time
N_PER = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
sys.argv = [sys.argv[0]]                                   # du_refine_gate and eval_150 parse their own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool
import deck.du_refine_gate as G
from deck.doa_scenes import GOSPA_C_DEG            # an edge angle within c of a source counts as its detection

OUT = r"c:/GitHub/DUNCS/data/simulations/results/du_edge_check.json"
VARIANTS = ("drop", "keep_if")
EDGE_KEEP_RATIO = 0.33          # keep_if: edge power over the partner's above this (refine_edge_keep R3, 2026-11-24)
POWER_FLOOR = 1e-12             # a partner that adds no power: the ratio's denominator floor
E = None


def _init():
    global E
    G._init()
    E = G.E


def _profile(R, others):
    """ml_ap_doa's 1-D objective over MG with the other angles projected out: a^H P R P a / a^H P a."""
    P = np.eye(R.shape[0])
    if len(others):
        B = np.stack([E.steer(t) for t in others], axis=1)
        P = P - B @ np.linalg.pinv(B)
    PA = P @ E.A
    return (np.real(np.sum(PA.conj() * (R @ PA), axis=0))
            / np.maximum(np.real(np.sum(E.A.conj() * PA, axis=0)), POWER_FLOOR))


def keep_if(x, dep, M):
    """The deployed angles, an edge angle kept only if it explains enough power against its partner."""
    on = dep[np.isclose(np.abs(dep), E.CONE_EDGE_DEG)]
    if len(on) != 1:
        return E.drop_cone_edge(dep, M), None
    R = (x @ x.conj().T) / x.shape[1]
    a = float(on[0]); part = [float(t) for t in dep if not np.isclose(t, a)]
    f_edge = float(_profile(R, part)[np.argmin(np.abs(E.MG - a))])
    fp = _profile(R, [a])
    f_part = float(np.max([fp[np.argmin(np.abs(E.MG - t))] for t in part])) if part else POWER_FLOOR
    s = f_edge / max(f_part, POWER_FLOOR)
    return (dep if s > EDGE_KEEP_RATIO else E.drop_cone_edge(dep, M)), s


def _score(args):
    from deck.doa_scenes import gospa_sets
    seed, pairing, dom, scenes = args
    du = E.LEARNED[dom]["du"]
    out = []
    for x, gt, kind in scenes:
        M = len(gt)
        if M < 2:
            continue
        raw = np.sort(np.atleast_1d(du(x, M)).astype(float))
        ref = np.sort(np.atleast_1d(E.ml_refine_count(x, raw, M, drop_edge=False)).astype(float))
        dep = np.sort(np.atleast_1d(E.du_deploy(x, raw, ref, M)[0]).astype(float))
        n_edge = int(np.sum(np.isclose(np.abs(dep), E.CONE_EDGE_DEG)))
        ki, s = keep_if(x, dep, M) if n_edge else (dep, None)
        out.append(dict(seed=seed, pairing=pairing, kind=kind, n_edge=n_edge, s=s,
                        d_src=(float(np.min(np.abs(gt[:, None] - dep[np.isclose(np.abs(dep), E.CONE_EDGE_DEG)][None])))
                               if n_edge else None),
                        g_keep=float(gospa_sets(dep, gt)), g_drop=float(gospa_sets(E.drop_cone_edge(dep, M), gt)),
                        g_keep_if=float(gospa_sets(ki, gt))))
    return out


def word(g, gk, bi):
    d = np.sqrt(np.mean(g[bi] ** 2, axis=1)) - np.sqrt(np.mean(gk[bi] ** 2, axis=1))
    lo, hi = np.percentile(d, G.BOOT_CI)
    return "beats" if hi < 0 else ("trails" if lo > 0 else "ties")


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
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
    rng = np.random.default_rng(G.BOOT_SEED)
    groups = {}
    for k in sorted({(r["pairing"], r["kind"]) for r in rows}):
        groups[k] = np.array([i for i, r in enumerate(rows) if (r["pairing"], r["kind"]) == k])
    for k in sorted({(r["seed"], r["pairing"], r["kind"]) for r in rows}):
        groups[k] = np.array([i for i, r in enumerate(rows) if (r["seed"], r["pairing"], r["kind"]) == k])
    draws = {k: rng.integers(0, len(idx), (G.BOOT, len(idx))) for k, idx in groups.items()}
    gk = np.array([r["g_keep"] for r in rows])
    res = {"meta": dict(n_per=N_PER, dev_seeds=list(G.DEV_SEEDS), edge_keep_ratio=EDGE_KEEP_RATIO,
                        cone_edge_deg=E.CONE_EDGE_DEG, pair_scenes=len(rows),
                        edge_scenes=int(sum(r["n_edge"] > 0 for r in rows)),
                        edge_within_c=int(sum(r["n_edge"] > 0 and r["d_src"] is not None and r["d_src"] < GOSPA_C_DEG
                                              for r in rows)), gospa_c_deg=GOSPA_C_DEG,
                        du_prior=dict(w_inc=E.DU_PRIOR_W_INC, w_coh=E.DU_PRIOR_W_COH, win=E.DU_PRIOR_WIN_DEG)),
           "variants": {}}
    for v in VARIANTS:
        g = np.array([r[f"g_{v}"] for r in rows])
        pooled = {f"{k[0]}|{k[1]}": dict(ratio=rms(g[idx]) / rms(gk[idx]), word=word(g[idx], gk[idx], draws[k]))
                  for k, idx in groups.items() if len(k) == 2}
        each = {f"{k[0]}|{k[1]}|{k[2]}": word(g[idx], gk[idx], draws[k]) for k, idx in groups.items() if len(k) == 3}
        trails = [k for k, w in pooled.items() if w["word"] == "trails"] + [k for k, w in each.items() if w == "trails"]
        beats = [k for k, w in pooled.items() if w["word"] == "beats"]
        res["variants"][v] = dict(pooled=pooled, trails=trails, beats=beats, qualifies=not trails and bool(beats),
                                  mean_ratio=float(np.mean([w["ratio"] for w in pooled.values()])),
                                  changed_scenes=int(np.sum(g != gk)))
        print(v, {k: res["variants"][v][k] for k in ("qualifies", "mean_ratio", "trails", "beats", "changed_scenes")},
              flush=True)
    ok = {v: r for v, r in res["variants"].items() if r["qualifies"]}
    res["adopted"] = min(ok, key=lambda v: ok[v]["mean_ratio"]) if ok else "keep"
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    print("edge scenes", res["meta"]["edge_scenes"], "of", res["meta"]["pair_scenes"], "| adopted:", res["adopted"])
    print("SAVED", OUT, f"({res['seconds']} s)")


if __name__ == "__main__":
    main()
