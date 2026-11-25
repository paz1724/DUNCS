"""When the ML refinement leaves a pair angle on the cone edge: drop it (the bench since 2026-11-23), or keep a
detection there? Checked on DEV scenes only (2026-11-24).

The user: "Test" (the idea offered after the edge drop: keep an edge angle when something says a source is near the
edge). The drop removes 28-30 real detections per refined row on the bench (sources 55-65 deg). Rules, each against
"drop" (R0):
  R1(W)  move the edge angle to the largest interior peak of its 1-D objective (partner projected out) within W deg
         of the edge, on its side, apart from the partner; with none there, drop. W in WINDOWS.
  R2(t)  keep the edge angle if the power it explains, f_k(edge) / tr R, exceeds t; else drop.
  R3(t)  keep it if f_k(edge) / f_partner (the power the partner adds, edge angle projected out) exceeds t; else drop.
  R4(W, t)  R1's move if an interior peak lies within W, else R2's keep-or-drop.
t runs over quantiles of the signal on the TUNING seeds' edge cases (QUANTILES), so the held-out check stays clean. Scenes: deck/du_refine_gate.py's generator, seeds and
pairings, each distinct scene set once (Synth->Sim tests on Sim->Sim's scenes: the classical rows are untrained).
Rows: MUSIC, MFOCUSS and IAA + ML refine (DU's deployed row keeps every refined angle, so it does not change).

Tuned on TUNE_SEEDS, checked on the others: per pairing x scene type, the RMS GOSPA ratio to R0 and the paired-
bootstrap word (build_deck._pair_word's rule), pooled and per seed set. A rule qualifies if it beats somewhere and
no type trails, pooled or on a set alone, on the tuning seeds; it is adopted only if it also trails nowhere on the
held-out seeds and beats somewhere there.

    python deck/refine_edge_keep.py [n_per_pairing_per_seed] [workers] [reuse]
        -> data/simulations/results/refine_edge_keep.json (+ refine_edge_keep_scenes.npz: the edge cases, "rows",
           and every row-scene, "all"; "reuse" rescores the rules from "all" without rerunning the scenes)
"""
import sys, os, json, time
N_PER = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
REUSE = len(sys.argv) > 3 and sys.argv[3] == "reuse"
sys.argv = [sys.argv[0]]
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool
import deck.du_refine_gate as G

OUT = r"c:/GitHub/DUNCS/data/simulations/results/refine_edge_keep.json"
OUT_NPZ = r"c:/GitHub/DUNCS/data/simulations/results/refine_edge_keep_scenes.npz"
ROWS = ("MUSIC", "MFOCUSS", "IAA")
TUNE_SEEDS = (202, 303)            # pick the rule here; 404 and 505 are held out
QUANTILES = np.round(np.arange(0.05, 0.951, 0.05), 2)   # thresholds t: these quantiles of a signal on the edge cases
NEAR_DEG = None                    # diagnostics only: GOSPA's c, the distance within which an angle is a detection
E = None
WINDOWS = None                     # set in _init: (half, full) beamscan half-width [deg]


def _init():
    global E, WINDOWS, NEAR_DEG
    from deck.doa_scenes import GOSPA_C_DEG
    G._init()
    E = G.E
    NEAR_DEG = GOSPA_C_DEG
    WINDOWS = (E.BEAM_HALF_WIDTH_DEG / 2, E.BEAM_HALF_WIDTH_DEG)


def _distinct_pairings():
    """One pairing per test domain: the generator draws scenes from the test domain only."""
    seen, out = set(), []
    for name, dom, datasim in G.PAIRINGS:
        if datasim not in seen:
            seen.add(datasim)
            out.append((name, dom, datasim))
    return out


def _profile(R, others):
    """ml_ap_doa's 1-D objective over MG with the other angles projected out: a^H P R P a / a^H P a."""
    P = np.eye(R.shape[0])
    if len(others):
        B = np.stack([E.steer(t) for t in others], axis=1)
        P = P - B @ np.linalg.pinv(B)
    PA = P @ E.A
    return (np.real(np.sum(PA.conj() * (R @ PA), axis=0))
            / np.maximum(np.real(np.sum(E.A.conj() * PA, axis=0)), 1e-12))


def _score(args):
    from deck.doa_scenes import gospa_sets
    seed, pairing, scenes = args
    edge = E.CONE_EDGE_DEG
    out = []
    for x, gt, kind in scenes:
        M = len(gt)
        R = (x @ x.conj().T) / x.shape[1]
        trR = float(np.real(np.trace(R)))
        seeds = {"MUSIC": E.classic_music(x, M), "MFOCUSS": E.HOF["mfocuss"].mfocuss(x, M), "IAA": E.HOF["iaa"].iaa(x, M)}
        for m in ROWS:
            full = np.sort(E.ml_refine_count(x, seeds[m], M, drop_edge=False))
            drop = E.drop_cone_edge(full, M)
            r = dict(seed=seed, pairing=pairing, kind=kind, row=m, M=M, g_drop=float(gospa_sets(drop, gt)), edge=False)
            on = full[np.isclose(np.abs(full), edge)] if M >= 2 else np.array([])
            if len(on) == 1:                     # two edge angles never occur on the bench; such a scene stays dropped
                a = float(on[0]); part = [float(t) for t in full if not np.isclose(t, a)]
                f = _profile(R, part)
                f_edge = float(f[np.argmin(np.abs(E.MG - a))])
                fp = _profile(R, [a])
                f_part = float(np.max([fp[np.argmin(np.abs(E.MG - t))] for t in part]))
                ok = np.ones(len(E.MG), bool)
                for t in part:
                    ok &= E.apart(E.MG, t)
                pk = [i for i in E.peaks(f) if ok[i] and 0 < i < len(f) - 1 and np.sign(E.MG[i]) == np.sign(a)]
                moves = {}
                for w in WINDOWS:
                    near = [i for i in pk if abs(E.MG[i]) >= edge - w]
                    moves[f"{w:g}"] = float(E.MG[max(near, key=lambda i: f[i])]) if near else None
                r.update(edge=True, a=a, part=part, s_trR=f_edge / trR, s_part=f_edge / max(f_part, 1e-12),
                         g_keep=float(gospa_sets(full, gt)),
                         g_move={w: (float(gospa_sets(np.sort(part + [v]), gt)) if v is not None else None)
                                 for w, v in moves.items()},
                         moved_to=moves, d_src=float(np.min(np.abs(np.asarray(gt) - a))))
                r.update(real=r["d_src"] < NEAR_DEG, helps=r["g_keep"] < r["g_drop"])
            out.append(r)
    return out


def main():
    t0 = time.time()
    _init()
    if REUSE:
        rows = [json.loads(x) for x in np.load(OUT_NPZ)["all"]]
    else:
        jobs = []
        for seed in G.DEV_SEEDS:
            for name, dom, datasim in _distinct_pairings():
                sc = G._scenes(name, datasim, N_PER, seed)
                jobs += [(seed, name, sc[i::WORKERS]) for i in range(WORKERS)]
        with Pool(WORKERS, initializer=_init) as pool:
            rows = [r for part in pool.map(_score, jobs) for r in part]
    ed = [r for r in rows if r["edge"]]
    print(f"{len(rows)} row-scenes, {len(ed)} with an edge angle ({sum(r['real'] for r in ed)} near a source)", flush=True)

    # the rules: each gives, per row-scene, its GOSPA (equal to the drop's where no edge angle)
    def rule_g(rule):
        kind_, w, t = rule
        g = []
        for r in rows:
            if not r["edge"]:
                g.append(r["g_drop"]); continue
            if kind_ in ("move", "move_or_trR") and r["g_move"][w] is not None:
                g.append(r["g_move"][w]); continue
            if kind_ == "move":
                g.append(r["g_drop"]); continue
            s = r["s_trR"] if kind_ in ("trR", "move_or_trR") else r["s_part"]
            g.append(r["g_keep"] if s > t else r["g_drop"])
        return np.array(g)
    sig = {k: np.array([r[k] for r in ed if r["seed"] in TUNE_SEEDS]) for k in ("s_trR", "s_part")}
    thr = {k: np.quantile(v, QUANTILES) for k, v in sig.items()}
    wk = [f"{w:g}" for w in WINDOWS]
    rules = ([("move", w, None) for w in wk] + [("trR", None, float(t)) for t in thr["s_trR"]]
             + [("part", None, float(t)) for t in thr["s_part"]]
             + [("move_or_trR", w, float(t)) for w in wk for t in thr["s_trR"]] + [("keep", None, -np.inf)])
    g0 = np.array([r["g_drop"] for r in rows])
    rng = np.random.default_rng(G.BOOT_SEED)
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))

    def groups(sel, keyf):
        g = {}
        for i, r in enumerate(rows):
            if sel(r):
                g.setdefault(keyf(r), []).append(i)
        return {k: np.array(v) for k, v in sorted(g.items())}
    pair = lambda r: r["M"] >= 2
    split = {"tune": lambda r: pair(r) and r["seed"] in TUNE_SEEDS, "held": lambda r: pair(r) and r["seed"] not in TUNE_SEEDS}
    pooled = {h: groups(f, lambda r: (r["row"], r["pairing"], r["kind"])) for h, f in split.items()}
    each = {h: groups(f, lambda r: (r["row"], r["seed"], r["pairing"], r["kind"])) for h, f in split.items()}
    draws = {(h, k): rng.integers(0, len(v), (G.BOOT, len(v))) for src in (pooled, each) for h, d in src.items()
             for k, v in d.items()}                       # the same draws for every rule

    def word(g, h, k, idx):
        bi = draws[(h, k)]
        lo, hi = np.percentile(np.sqrt(np.mean(g[idx][bi] ** 2, axis=1)) - np.sqrt(np.mean(g0[idx][bi] ** 2, axis=1)),
                               G.BOOT_CI)
        return rms(g[idx]) / max(rms(g0[idx]), 1e-12), ("beats" if hi < 0 else "trails" if lo > 0 else "ties")

    def judge(g, h):
        pw = {k: word(g, h, k, idx) for k, idx in pooled[h].items()}
        ew = {k: word(g, h, k, idx)[1] for k, idx in each[h].items()}
        return dict(mean_ratio=float(np.mean([v[0] for v in pw.values()])),
                    beats=sum(v[1] == "beats" for v in pw.values()), trails=sum(v[1] == "trails" for v in pw.values()),
                    trails_each=sum(w == "trails" for w in ew.values()), beats_each=sum(w == "beats" for w in ew.values()),
                    cells=len(pw), cells_each=len(ew),
                    words={"|".join(k): v[1] for k, v in pw.items()}, ratios={"|".join(k): round(v[0], 5) for k, v in pw.items()})
    res = {"dev_seeds": list(G.DEV_SEEDS), "tune_seeds": list(TUNE_SEEDS), "n_per_pairing_per_seed": N_PER,
           "pairings": [p[0] for p in _distinct_pairings()], "windows_deg": [float(w) for w in WINDOWS],
           "edge_cases": len(ed), "edge_cases_near_source": int(sum(r["real"] for r in ed)), "near_deg": NEAR_DEG,
           "edge_cases_keep_helps": int(sum(r["helps"] for r in ed)),
           "thresholds_from": "tune seeds' edge cases",
           "n_pair_row_scenes": int(sum(r["M"] >= 2 for r in rows)), "rules": {}}
    for rule in rules:
        g = rule_g(rule)
        key = f"{rule[0]}|{rule[1]}|{'' if rule[2] is None else f'{rule[2]:.4g}'}"
        res["rules"][key] = {h: judge(g, h) for h in split}
    qual = {k: v for k, v in res["rules"].items()
            if v["tune"]["beats"] and not v["tune"]["trails"] and not v["tune"]["trails_each"]}
    best = min(qual, key=lambda k: qual[k]["tune"]["mean_ratio"]) if qual else None
    res["picked"] = best
    if best:
        h = res["rules"][best]["held"]
        res["adopt"] = bool(not h["trails"] and not h["trails_each"] and h["beats"] > 0)
    else:
        res["adopt"] = False
    for k in sorted(res["rules"], key=lambda k: res["rules"][k]["tune"]["mean_ratio"])[:12]:
        v = res["rules"][k]
        print(f"{k:28s} tune {v['tune']['mean_ratio']:.4f} b{v['tune']['beats']} t{v['tune']['trails']}/{v['tune']['trails_each']}"
              f"  held {v['held']['mean_ratio']:.4f} b{v['held']['beats']} t{v['held']['trails']}/{v['held']['trails_each']}")
    print("picked", best, "adopt", res["adopt"])
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    np.savez_compressed(OUT_NPZ, rows=np.array([json.dumps(r) for r in ed]), all=np.array([json.dumps(r) for r in rows]))
    print("SAVED", OUT, f"({res['seconds']} s)")


if __name__ == "__main__":
    main()
