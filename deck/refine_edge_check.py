"""Fixes for the ML refinement's cone-edge angles (eval_150.ml_refine_count, 2026-11-23), checked on DEV scenes.

The user: "fix" (the refinement moving angles to the +/-70 deg cone edge). The bench's refinement ("old") against
each variant on deck/du_refine_gate.py's dev scenes (its generator, seeds and pairings; never the bench), for every
row that ends in the refinement: MUSIC, MFOCUSS and IAA + ML refine, DU's always-refined output, and DU's deployed
row (du_deploy, whose ML-refinement candidate changes). Per pairing x scene type, pooled and per seed set: the RMS
GOSPA ratio new / old and the paired-bootstrap word (build_deck._pair_word's rule). Also counted: pair angles on the
cone edge, those far from every source, and the scenes whose estimate changes. "adopt" in a JSON means only that no
type trails, pooled or on a set alone; a variant must also beat somewhere to be worth adopting (monotone ties).

The dev generator draws a pairing's scenes from its TEST domain only, so Synth->Sim and Sim->Sim share scenes: for the
classical rows (no training) those two cells are one. Count them once (12,000 distinct scenes at 1500 per seed).
refine_edge_check_interior.json was written by this script's first version (one variant, keys "old" / "new", no
"changed" or "beats_each"); its numbers are the same quantities.

Variants (ml_refine_count's switches):
  interior   adding or jumping only to interior peaks (1500 per seed: refine_edge_check_interior.json, not adopted)
  monotone   a spacing jump only if it keeps the joint fit
  drop_edge  a pair angle left on the cone edge is not reported (drop_cone_edge); DU's deployed row keeps the
             full refinement as its prior search's candidate, so it does not change

    python deck/refine_edge_check.py [n_per_pairing_per_seed] [workers] [variant,variant,...]
        -> data/simulations/results/refine_edge_check_<variant>.json, one per variant
"""
import sys, os, json, time
N_PER = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
VARIANTS = (sys.argv[3] if len(sys.argv) > 3 else "interior").split(",")
sys.argv = [sys.argv[0]]
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool
import deck.du_refine_gate as G

OFF = {"interior": False, "monotone": False, "drop_edge": False}   # the bench's refinement
assert all(v in OFF for v in VARIANTS), VARIANTS
OUT = r"c:/GitHub/DUNCS/data/simulations/results/refine_edge_check_{}.json"
EDGE_NEAR_DEG = 10.0               # an edge angle this close to a source near the edge is that source's estimate
EDGE_SRC_DEG = 55.0                # ... a source beyond this |angle| counts as near the edge
ROWS = ("MUSIC", "MFOCUSS", "IAA", "DU refined", "DU deployed")
E = None


def _init():
    global E
    G._init()
    E = G.E


def _score(args):
    from deck.doa_scenes import gospa_sets
    seed, pairing, dom, scenes, variants = args          # workers re-import this file without its argv
    edge = float(np.max(np.abs(E.MG)))
    out = []
    for x, gt, kind in scenes:
        M = len(gt)
        seeds = {"MUSIC": E.classic_music(x, M), "MFOCUSS": E.HOF["mfocuss"].mfocuss(x, M), "IAA": E.HOF["iaa"].iaa(x, M),
                 "DU refined": np.sort(np.atleast_1d(E.LEARNED[dom]["du"](x, M)).astype(float))}
        r = dict(seed=seed, pairing=pairing, kind=kind, M=M)
        old = None
        for ver, sw in [("old", OFF)] + [(v, {**OFF, v: True}) for v in variants]:
            if ver == "drop_edge":     # ml_refine_count's last step on the bench's output; DU's prior search keeps
                est = {m: np.sort(E.drop_cone_edge(old[m], M)) for m in seeds}   # the full refinement as its candidate
                est["DU deployed"] = old["DU deployed"]
            else:
                est = {m: np.sort(E.ml_refine_count(x, seeds[m], M, **sw)) for m in seeds}
                est["DU deployed"] = np.sort(np.atleast_1d(E.du_deploy(x, seeds["DU refined"], est["DU refined"], M)[0]))
            old = est if ver == "old" else old
            for m, e in est.items():
                r[f"{ver}|{m}"] = float(gospa_sets(e, gt))
                r[f"{ver}|{m}|est"] = e.tolist()
                on = e[np.abs(np.abs(e) - edge) < 1e-9] if M >= 2 else np.array([])
                legit = [np.any((np.abs(gt) > EDGE_SRC_DEG) & (np.abs(gt - a) < EDGE_NEAR_DEG)) for a in on]
                r[f"{ver}|{m}|edge"] = int(len(on))
                r[f"{ver}|{m}|edge_far"] = int(len(on) - sum(legit))
        out.append(r)
    return out


def main():
    t0 = time.time()
    _init()
    jobs = []
    for seed in G.DEV_SEEDS:
        for name, dom, datasim in G.PAIRINGS:
            sc = G._scenes(name, datasim, N_PER, seed)
            jobs += [(seed, name, dom, sc[i::WORKERS], VARIANTS) for i in range(WORKERS)]
    with Pool(WORKERS, initializer=_init) as pool:
        rows = [r for part in pool.map(_score, jobs) for r in part]
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))

    def groups(keyf):
        g = {}
        for i, r in enumerate(rows):
            g.setdefault(keyf(r), []).append(i)
        return {k: np.array(v) for k, v in sorted(g.items())}
    pooled = groups(lambda r: (r["pairing"], r["kind"]))
    each = groups(lambda r: (r["seed"], r["pairing"], r["kind"]))
    for var in VARIANTS:
        rng = np.random.default_rng(G.BOOT_SEED)          # the same draws for every variant
        draws = {k: rng.integers(0, len(v), (G.BOOT, len(v))) for k, v in {**pooled, **each}.items()}

        def word(m, k, idx):
            new, old = (np.array([rows[i][f"{v}|{m}"] for i in idx]) for v in (var, "old"))
            bi = draws[k]
            lo, hi = np.percentile(np.sqrt(np.mean(new[bi] ** 2, axis=1)) - np.sqrt(np.mean(old[bi] ** 2, axis=1)),
                                   G.BOOT_CI)
            return rms(new) / max(rms(old), 1e-12), ("beats" if hi < 0 else "trails" if lo > 0 else "ties")
        res = {"variant": var, "dev_seeds": list(G.DEV_SEEDS), "n_per_pairing": N_PER * len(G.DEV_SEEDS), "rows": {}}
        print(f"--- {var}")
        for m in ROWS:
            pw = {f"{k[0]}|{k[1]}": word(m, k, idx) for k, idx in pooled.items()}
            ew = {f"{k[0]}|{k[1]}|{k[2]}": word(m, k, idx)[1] for k, idx in each.items()}
            res["rows"][m] = dict(
                ratio={k: round(v[0], 5) for k, v in pw.items()}, words={k: v[1] for k, v in pw.items()},
                beats=sum(v[1] == "beats" for v in pw.values()), trails=sum(v[1] == "trails" for v in pw.values()),
                trails_each=[k for k, w in ew.items() if w == "trails"],
                beats_each=[k for k, w in ew.items() if w == "beats"],
                mean_ratio_pairs=float(np.mean([v[0] for k, v in pw.items() if "single" not in k])),
                edge={v: int(sum(r[f"{v}|{m}|edge"] for r in rows)) for v in ("old", var)},
                edge_far={v: int(sum(r[f"{v}|{m}|edge_far"] for r in rows)) for v in ("old", var)},
                changed=int(sum(r[f"old|{m}|est"] != r[f"{var}|{m}|est"] for r in rows)))
            e = res["rows"][m]
            print(f"{m:12s} changed {e['changed']:5d}; beats {e['beats']:2d} trails {e['trails']:2d} "
                  f"(sets trailing {len(e['trails_each'])}); pair mean ratio {e['mean_ratio_pairs']:.4f}; "
                  f"edge angles {e['edge']['old']} -> {e['edge'][var]}, far {e['edge_far']['old']} -> "
                  f"{e['edge_far'][var]}", flush=True)
        res["adopt"] = all(not e["trails"] and not e["trails_each"] for e in res["rows"].values())
        res["seconds"] = round(time.time() - t0)
        json.dump(res, open(OUT.format(var), "w", encoding="utf-8"), indent=1)
        print("ADOPT" if res["adopt"] else "DO NOT ADOPT", "SAVED", OUT.format(var), f"({res['seconds']} s)")


if __name__ == "__main__":
    main()
