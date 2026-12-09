"""Task 62 (2026-12-07): SubspaceNet's last stage -- DU-MFOCUSS's prior search with weights of its own, on DEV scenes.

The first dev runs (deck/net_optimum.py) found: the new SubspaceNet's own pairs beat MUSIC + ML refine in multipath,
but the plain refine climbs to the fit's pair and gives those gains back; with DU's prior weights it trails in reuse;
the refine started from BOTH the net's and MUSIC's angles (net_optimum.two_start, "refine2") never trails MUSIC + ML
refine and beats it in 4 of 15 cells. Here: du_deploy's prior search near the net's angles, its refinement the
two-start climb, over a grid of (w_inc, w_coh) on DU's own 1/8-decade grid. Each scene's candidates are built once
(eval_150.prior_candidates); each weight pair only re-picks (prior_w, prior_pick), checked against du_deploy itself.

Rule (fixed before the run): a weight pair qualifies if it trails MUSIC + ML refine in no cell; the qualifier with
the most cells beaten wins (the lower pair-mean RMS GOSPA on a tie). It replaces refine2 only if it beats
MUSIC + ML refine in more cells than refine2 does; the winner is then checked on held-out scenes (set=held).

    CUDA_VISIBLE_DEVICES=-1 python deck/ssn_prior_tune.py [dev|held] [n_per_cell] [workers] [k_inc,k_coh]
        -> data/simulations/results/ssn_prior_tune_<set>.json   (held: only the given weight pair, 10^(k/8))
"""
import os, sys, json, time
if "NET_OPT_ARGS" not in os.environ:            # net_optimum reads its set and sizes from here (spawned workers too)
    os.environ["NET_OPT_ARGS"] = " ".join([sys.argv[1] if len(sys.argv) > 1 else "dev",
                                           sys.argv[2] if len(sys.argv) > 2 else "400",
                                           sys.argv[3] if len(sys.argv) > 3 else "8"])
    os.environ["SSN_TUNE_K"] = sys.argv[4] if len(sys.argv) > 4 else ""
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
import deck.net_optimum as NO
from multiprocessing import Pool

SET, WORKERS = NO.SET, NO.WORKERS
OUT = rf"c:/GitHub/DUNCS/data/simulations/results/ssn_prior_tune_{SET}.json"
K_INC = (13, 17, 21, 25, 29, 33, 41)            # w = 10^(k/8): DU's grid; DU's own are k = 17 (inc) and 13 (coh)
K_COH = (1, 5, 9, 13, 17, 21)
GIVEN = os.environ.get("SSN_TUNE_K", "")
GRID = [tuple(map(int, GIVEN.split(",")))] if GIVEN else [(a, b) for a in K_INC for b in K_COH]
DU_K = (17, 13)
REF = "MUSIC + ML refine"


def _cell(args):
    from deck.doa_scenes import gospa_sets
    E = NO.E
    scen, col, part, nparts = args
    dom = next(c for c in E.COLUMNS if c[0] == col)[1]
    net = NO.MODELS[dom]["SubspaceNet new"]
    g = lambda v: float(gospa_sets(np.atleast_1d(v), gt))
    out = []
    for i, (gt, x, snr) in enumerate(NO.scenes(scen, col)):
        if i % nparts != part:
            continue
        M = len(gt)
        mu = E.classic_music(x, M)
        raw = np.atleast_1d(E.md_(net, x, M))
        two = NO.two_start(x, raw, mu, M)
        r = {REF: g(E.ml_refine_count(x, mu, M)), "refine2": g(E.drop_cone_edge(two, M) if E.REFINE_DROP_EDGE else two),
             "new": g(raw)}
        rs, ts = np.sort(raw), np.sort(np.atleast_1d(two))
        if M >= 2 and len(rs) == M and len(ts) == M:
            c = E.coherence(x, ts)
            ang, Lc, Dc = E.prior_candidates(x, rs, ts)
            for ki, kc in GRID:
                w = E.prior_w(c, 10 ** (ki / 8), 10 ** (kc / 8))
                r[f"{ki},{kc}"] = g(ang[E.prior_pick(w, Lc, Dc)])
            if i % 25 == 0 and DU_K in GRID:     # the re-pick is du_deploy's own choice (DU's weights)
                assert np.allclose(np.sort(ang[E.prior_pick(E.prior_w(c), Lc, Dc)]), np.sort(E.du_deploy(x, raw, two, M)[0]))
        else:                                    # one source, or a short count: du_deploy returns the refinement
            for ki, kc in GRID:
                r[f"{ki},{kc}"] = g(two)
        out.append({"i": i, "g": r})
    return scen, col, out


def main():
    t0 = time.time()
    NO._init()
    E = NO.E
    assert not E.DU_ECHO_RULE, "the re-pick ignores the echo rule (off since 2026-11-30)"
    jobs = [(s, c[0], k, WORKERS) for s in E.SCEN for c in E.COLUMNS for k in range(WORKERS)]
    with Pool(WORKERS, initializer=NO._init) as pool:
        res = pool.map(_cell, jobs, chunksize=1)
    per = {}
    for s, c, rows in res:
        per.setdefault(f"{s}|{c}", []).extend(rows)
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
    cells, words = {}, {}
    for cell, rows in per.items():
        rows.sort(key=lambda r: r["i"])
        G = {k: np.array([r["g"][k] for r in rows]) for k in rows[0]["g"]}
        cells[cell] = {k: round(rms(v), 3) for k, v in G.items()}
        words[cell] = {k: NO._word(G[k], G[REF]) for k in G if k != REF}
    pairs = [c for c in cells if not c.startswith("single")]
    summ = {}
    for k in words[pairs[0]]:
        ws = [words[c][k] for c in cells]
        summ[k] = dict(beats=ws.count("beats"), ties=ws.count("ties"), trails=ws.count("trails"),
                       pair_mean=round(float(np.mean([cells[c][k] for c in pairs])), 4))
    ok = [k for k in summ if "," in k and summ[k]["trails"] == 0]
    best = min(ok, key=lambda k: (-summ[k]["beats"], summ[k]["pair_mean"])) if ok else None
    adopt = bool(best) and summ[best]["beats"] > summ["refine2"]["beats"]
    out = dict(meta=dict(set=SET, n_per_cell=NO.NPC, grid=GRID, w="10^(k/8)", ref=REF, du_k=DU_K,
                         seconds=round(time.time() - t0)),
               cells=cells, words=words, summary=summ, best=best, adopt=adopt)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for k in ["refine2", "new", *sorted(ok, key=lambda k: (-summ[k]["beats"], summ[k]["pair_mean"]))[:8]]:
        print(f"{k:10s} vs {REF}: {summ[k]}")
    print("qualifiers", len(ok), "of", len(GRID), "| best", best, "| ADOPT" if adopt else "| keep refine2",
          f"SAVED {OUT} ({out['meta']['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
