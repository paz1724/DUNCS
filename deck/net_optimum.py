"""Task 62 (2026-12-07): the networks' candidates against the deployed rows, on DEV or HELD-OUT scenes, never the bench.

Candidates (each domain's checkpoint scores its own columns, as on the bench):
  SubspaceNet       deployed (11-30) and the new one (residual at 0 = MUSIC at the start, epoch-0 validation, 20k
                    scenes; music_150MHz_<dom>_dec07.pt), each raw and + the bench's count-aware ML refine
  DoAFormer-Lite    deployed (5k scenes) and the new one (20k; doaformerlite_150MHz_<dom>_dec07.pt)
  DoAFormer         deployed (its own regression, no likelihood readout) and DoAFormer + MAP (its own size, with
                    Lite's sigma head and MAP readout; doaformermap_150MHz_<dom>_dec07.pt), the latter also as its
                    network's own output (net only)
  MUSIC + ML refine the classical special case SubspaceNet must not trail
A checkpoint not trained yet is skipped. Scenes: the bench recipe (eval_150.SCEN / COLUMNS / SEEDS), seeds + OFFSET:
500000 = dev (lite_journey.DEV_OFFSET), 900000 = held-out (lite_holdout). Scores: RMS GOSPA per cell, per SNR bin,
and the deck's paired-bootstrap word (build_deck._pair_word: 2000 resamples, seed 0, 95 %) for the comparisons in
COMPARE. CPU by default (the GPU trains): CUDA_VISIBLE_DEVICES=-1.

    python deck/net_optimum.py [dev|held] [n_per_cell] [workers]   -> data/simulations/results/net_optimum_<set>.json
"""
import sys, os, json, time, warnings
warnings.filterwarnings("ignore")
if "NET_OPT_ARGS" not in os.environ:            # the parent parses; spawned workers inherit it through the environment
    os.environ["NET_OPT_ARGS"] = " ".join([sys.argv[1] if len(sys.argv) > 1 else "dev",
                                           sys.argv[2] if len(sys.argv) > 2 else "400",
                                           sys.argv[3] if len(sys.argv) > 3 else "8"])
SET, NPC, WORKERS = os.environ["NET_OPT_ARGS"].split()
NPC, WORKERS = int(NPC), int(WORKERS)
sys.argv = [sys.argv[0], "400"]                 # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool

OFFSET = {"dev": 500000, "held": 900000}[SET]
OUT = rf"c:/GitHub/DUNCS/data/simulations/results/net_optimum_{SET}.json"
SNR_EDGES = (6.0, 12.0, 18.0, 24.0, 30.0)       # the generator's SNR_DB_RANGE in 6-dB bins
BOOT, BOOT_SEED, BOOT_CI = 2000, 0, (2.5, 97.5)  # build_deck._pair_word's
DFMAP = dict(d_model=96, nhead=4, num_encoder_layers=3, num_decoder_layers=2, dim_feedforward=192)
NEW = "_dec07"
# (candidate, reference): the decisions of Task 62
COMPARE = [("SubspaceNet new + refine", "SubspaceNet deployed"), ("SubspaceNet new + refine", "MUSIC + ML refine"),
           ("SubspaceNet new", "SubspaceNet deployed"), ("SubspaceNet new + refine", "SubspaceNet new"),
           ("Lite new", "Lite deployed"),
           ("DoAFormer + MAP", "DoAFormer deployed"), ("DoAFormer + MAP net only", "DoAFormer deployed"),
           ("DoAFormer + MAP", "Lite new"), ("DoAFormer + MAP", "Lite deployed"),
           # 2026-12-07, after the first dev run: the plain refine trades SubspaceNet's multipath gains for the fit's
           # pair; DU's prior refine (eval_150.du_deploy, DU's own weights, unchanged) as SubspaceNet's last stage,
           # and the same stage on MUSIC (its classical special case)
           ("SubspaceNet new + prior", "MUSIC + ML refine"), ("SubspaceNet new + prior", "SubspaceNet new + refine"),
           ("SubspaceNet new + prior", "SubspaceNet new"), ("SubspaceNet new + prior", "MUSIC + prior"),
           ("MUSIC + prior", "MUSIC + ML refine"),
           # ... and the refine started from BOTH the net's and MUSIC's angles, the better-fitting climb kept (two):
           # MUSIC's refined pair, SubspaceNet's classical special case, is then always a candidate
           ("SubspaceNet new + refine2", "MUSIC + ML refine"), ("SubspaceNet new + prior2", "MUSIC + ML refine"),
           ("SubspaceNet new + prior2", "SubspaceNet new + prior"), ("SubspaceNet new + prior2", "SubspaceNet new"),
           ("SubspaceNet new + prior2", "SubspaceNet new + refine2"), ("SubspaceNet new + refine2", "SubspaceNet deployed"),
           ("SubspaceNet new + refine2", "SubspaceNet deployed + refine"),
           ("DoAFormer + MAP d0", "DoAFormer + MAP"), ("DoAFormer + MAP d0", "Lite new"),
           ("DoAFormer + MAP d0", "DoAFormer deployed"), ("DoAFormer + MAP d0 net only", "Lite new net only")]
E = MODELS = None


def _init():
    global E, MODELS
    import deck.eval_150 as E_
    E = E_
    MODELS = {}
    for dom in ("synth", "datasim"):
        L = E.LEARNED[dom]
        m = {"SubspaceNet deployed": L["mus"], "Lite deployed": L["lite"], "DoAFormer deployed": L["dfm"]}
        for name, (mt, pr, wf) in {"SubspaceNet new": ("SubspaceNet", E.MUP, f"music_150MHz_{dom}{NEW}.pt"),
                                   "Lite new": ("DoAFormerLite", {}, f"doaformerlite_150MHz_{dom}{NEW}.pt"),
                                   "DoAFormer + MAP": ("DoAFormerLite", DFMAP, f"doaformermap_150MHz_{dom}{NEW}.pt"),
                                   # dropout 0 (Lite's), so the two differ only in size (the first run kept 0.1)
                                   "DoAFormer + MAP d0": ("DoAFormerLite", DFMAP, f"doaformermap_150MHz_{dom}{NEW}d0.pt")
                                   }.items():
            if os.path.exists("data/weights/" + wf):
                m[name] = E.build(mt, pr, wf)
        MODELS[dom] = m


def scenes(scen, col):
    """The bench's cell recipe (eval_150.cell_scenes) on seeds + OFFSET; yields (gt, x, snr_db)."""
    from deck.doa_scenes import draw_angles, make_scene, POWER_IMBALANCE
    M, gap, rho, imb = E.SCEN[scen]
    _, dom, datasim = next(c for c in E.COLUMNS if c[0] == col)
    rng = np.random.default_rng(E.SEEDS[scen] + OFFSET + (7919 if datasim else 0) + (104729 if dom == "datasim" else 0))
    for _ in range(NPC):
        gt = draw_angles(rng, M, gap_deg=gap)
        pw = [float(rng.uniform(*POWER_IMBALANCE)), 1.0] if imb else None
        x, snr = make_scene(E.steer, gt, rng, T=E.T, rho=rho, powers=pw, datasim=datasim,
                            draw_path_phase=M > 1 and rho > 0)
        yield gt, x, snr


def prior(x, raw, M):
    """DU-MFOCUSS's last stage on another method's angles: the count-aware refinement with every angle kept (as
    DU's, eval_150.REFINE_KEEP_EDGE), then du_deploy's prior search near those angles."""
    raw = np.atleast_1d(np.asarray(raw, float))
    return E.du_deploy(x, raw, E.ml_refine_count(x, raw, M, drop_edge=False), M)[0]


def two_start(x, raw, mu, M):
    """eval_150.two_start (it was first written here, 2026-12-07): the refine from the net's and MUSIC's angles."""
    return E.two_start(x, raw, mu, M)


def _cell(args):
    from deck.doa_scenes import gospa_sets
    scen, col, part, nparts = args
    dom = next(c for c in E.COLUMNS if c[0] == col)[1]
    m = MODELS[dom]
    out = []
    for i, (gt, x, snr) in enumerate(scenes(scen, col)):
        if i % nparts != part:
            continue
        M = len(gt)
        mu = E.classic_music(x, M)
        est = {"MUSIC + ML refine": E.ml_refine_count(x, mu, M),
               "MUSIC + prior": prior(x, mu, M)}
        for name, net in m.items():
            if name.startswith(("DoAFormer + MAP", "Lite")):        # the Lite class: its net's own mu too
                net.use_map = False
                est[name + " net only"] = E.md_(net, x, M)
                net.use_map = True
            est[name] = E.md_(net, x, M)
            if name.startswith("SubspaceNet"):
                est[name + " + refine"] = E.ml_refine_count(x, est[name], M)
            if name == "SubspaceNet new":
                est[name + " + prior"] = prior(x, est[name], M)
                two = two_start(x, est[name], mu, M)
                est[name + " + refine2"] = E.drop_cone_edge(two, M) if E.REFINE_DROP_EDGE else two
                est[name + " + prior2"] = E.du_deploy(x, np.atleast_1d(est[name]), two, M)[0]
        out.append({"i": i, "snr": float(snr), "g": {k: float(gospa_sets(np.atleast_1d(v), gt)) for k, v in est.items()}})
    return scen, col, out


def _word(a, b):
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(a), (BOOT, len(a)))
    rms = lambda v: np.sqrt(np.mean(v ** 2, axis=-1))
    lo, hi = np.percentile(rms(a[idx]) - rms(b[idx]), BOOT_CI)
    return "beats" if hi < 0 else ("trails" if lo > 0 else "ties")


def main():
    t0 = time.time()
    _init()
    jobs = [(s, c[0], k, WORKERS) for s in E.SCEN for c in E.COLUMNS for k in range(WORKERS)]
    with Pool(WORKERS, initializer=_init) as pool:
        res = pool.map(_cell, jobs, chunksize=1)
    per = {}
    for s, c, rows in res:
        per.setdefault(f"{s}|{c}", []).extend(rows)
    rms = lambda v: round(float(np.sqrt(np.mean(np.square(v)))), 3)
    out = {"meta": {"set": SET, "offset": OFFSET, "n_per_cell": NPC, "snr_edges": SNR_EDGES, "compare": COMPARE,
                    "boot": [BOOT, BOOT_SEED, list(BOOT_CI)]}, "cells": {}, "snr": {}, "words": {}, "types": {}}
    for cell, rows in per.items():
        rows.sort(key=lambda r: r["i"])
        names = list(rows[0]["g"])
        G = {k: np.array([r["g"][k] for r in rows]) for k in names}
        snr = np.array([r["snr"] for r in rows])
        out["cells"][cell] = {k: rms(v) for k, v in G.items()}
        b = np.digitize(snr, SNR_EDGES[1:-1])
        out["snr"][cell] = {k: [rms(v[b == j]) if np.any(b == j) else None for j in range(len(SNR_EDGES) - 1)]
                            for k, v in G.items()}
        out["words"][cell] = {f"{a} | {r}": _word(G[a], G[r]) for a, r in COMPARE if a in G and r in G}
    for a, r in COMPARE:
        key = f"{a} | {r}"
        ws = [w[key] for w in out["words"].values() if key in w]
        for scen in E.SCEN:
            wt = [out["words"][c][key] for c in out["words"] if c.startswith(scen + "|") and key in out["words"][c]]
            out["types"].setdefault(key, {})[scen] = {w: wt.count(w) for w in ("beats", "ties", "trails")}
        out["types"].setdefault(key, {})["all"] = {w: ws.count(w) for w in ("beats", "ties", "trails")}
    out["meta"]["seconds"] = round(time.time() - t0)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for key, t in out["types"].items():
        print(f"{key:55s} all {t['all']}  " + "  ".join(f"{s}:{v['beats']}/{v['ties']}/{v['trails']}"
                                                         for s, v in t.items() if s != "all"))
    print(f"SAVED {OUT} ({out['meta']['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
