"""The Swin/Caps design pilot (2026-12-15): the trained DoA-Swin and DoA-Caps against the deployed networks.

Each design is trained by deck/retrain_150.py (doaswin / doacaps, Lite's recipe: 20,000 scenes, 100 epochs, its readout
tuned on validation) for each domain; each domain's checkpoint scores its own columns, as on the bench.

Rows: DoAFormer-Lite and DoAFormer (deployed), DoA-Swin, DoA-Caps, each also as its network's own output ("net only"),
and MUSIC + ML refine (the classical anchor). 2026-12-16: steps A (DoA-Swin + ML refine) and B (DoA-Swin-Cov, with
and without the ML refine), and per pair scene whether one of Swin's input spectra shows both sources. Sets: dev (seeds + 500000) and held (+ 900000), the bench recipe on fresh
seeds as deck/net_optimum.py; bench (eval_150.cell_scenes itself), scored only after dev and held-out, for the design
deck's comparison table. On the bench the deployed rows are checked against the bench's stored estimates
(eval_150_traces.npz). Scores: RMS GOSPA per cell and per SNR bin, the deck's paired-bootstrap word (build_deck._pair_word:
2000 resamples, seed 0, 95 %) for COMPARE, and DoA-Caps' routing entropy against the untrained prototype's.
CPU (the GPU trains): CUDA_VISIBLE_DEVICES=-1.

    python deck/swincaps_pilot.py [dev|held|bench] [n_per_cell] [workers]
        -> data/simulations/results/swincaps_pilot_<set>.json (+ .npz: per-scene GOSPA and estimates)
"""
import sys, os, json, time, warnings
warnings.filterwarnings("ignore")
if "SWINCAPS_PILOT_ARGS" not in os.environ:      # the parent parses; spawned workers inherit it through the environment
    os.environ["SWINCAPS_PILOT_ARGS"] = " ".join([sys.argv[1] if len(sys.argv) > 1 else "dev",
                                                  sys.argv[2] if len(sys.argv) > 2 else "400",
                                                  sys.argv[3] if len(sys.argv) > 3 else "8"])
SET, NPC, WORKERS = os.environ["SWINCAPS_PILOT_ARGS"].split()
NPC, WORKERS = int(NPC), int(WORKERS)
sys.argv = [sys.argv[0], "400"]                 # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool

OFFSET = {"dev": 500000, "held": 900000, "bench": 0}[SET]
RES = "c:/GitHub/DUNCS/data/simulations/results"
OUT = f"{RES}/swincaps_pilot_{SET}" + os.environ.get("SWINCAPS_PILOT_TAG", "")   # a tag keeps smoke runs apart
SNR_EDGES = (6.0, 12.0, 18.0, 24.0, 30.0)       # the generator's SNR_DB_RANGE in 6-dB bins (net_optimum's)
BOOT, BOOT_SEED, BOOT_CI = 2000, 0, (2.5, 97.5)  # build_deck._pair_word's
TRACE_TOL_DEG = 1e-3                             # a deployed row's estimate "matches" the bench trace within this
THREADS = 1                                      # torch threads per worker
LITE, DFM, SWIN, CAPS, MUS = "DoAFormer-Lite", "DoAFormer", "DoA-Swin", "DoA-Caps", "MUSIC + ML refine"
CAPS0 = "DoA-Caps no physics"          # the physics-loss ablation (retrain_150 doacaps --phys-weight 0 --suffix _phys0)
CAPS0_WF = "doacaps_150MHz_{dom}_phys0.pt"
HAS_CAPS0 = all(os.path.exists("c:/GitHub/DUNCS/data/weights/" + CAPS0_WF.format(dom=d)) for d in ("synth", "datasim"))
# Why Swin trails (2026-12-16) and the two steps the user approved ("Implement A and B and update the deck"):
#   A: Swin's network angles end in MUSIC's count-aware ML refine (eval_150.ml_refine_count), not Lite's MAP readout,
#      which searches only near the picks; B: Swin retrained with the covariance channels (retrain_150 doaswincov).
SWINR = "DoA-Swin + ML refine"                    # step A, on run 2's network
SWINC = "DoA-Swin-Cov"                            # step B, its MAP readout tuned on validation as Lite's
SWINCR = "DoA-Swin-Cov + ML refine"               # step B's network, then step A's readout
SWINC_WF = "doaswincov_150MHz_{dom}.pt"
HAS_SWINC = all(os.path.exists("c:/GitHub/DUNCS/data/weights/" + SWINC_WF.format(dom=d)) for d in ("synth", "datasim"))
# Step C (2026-12-16, "Implement C"): step B plus one covariance token that every window reads and that reads every
# token, in every block (retrain_150 doaswintok); the test of whether B's windows see too little of the angle axis.
SWINT = "DoA-Swin-Tok"
SWINT_WF = "doaswintok_150MHz_{dom}.pt"
HAS_SWINT = HAS_SWINC and all(os.path.exists("c:/GitHub/DUNCS/data/weights/" + SWINT_WF.format(dom=d))
                              for d in ("synth", "datasim"))
SWINT0 = "DoA-Swin-Tok no M"                     # step C's ablation (the design's rule: C beat B and trailed nowhere)
SWINT0_WF = "doaswintok0_150MHz_{dom}.pt"
HAS_SWINT0 = HAS_SWINT and all(os.path.exists("c:/GitHub/DUNCS/data/weights/" + SWINT0_WF.format(dom=d))
                               for d in ("synth", "datasim"))
TOL_DEG = 3.0          # "at a source" (Hof's 3-deg spacing): a right pair, and a spectrum showing both sources
NEAR_DEG = 10.0        # a wrong pick within this of a truth, outside the pair, is "near" (the step-C location split)
LOCALITY_GAIN = 0.05   # step C's rule (design, 2026-12-16): C's not-shown reuse right-pair share must rise this much
                       # over B's, with the paired bootstrap interval above 0, for "the windows see too little"
NETS = ((LITE, DFM, SWIN, CAPS) + ((CAPS0,) if HAS_CAPS0 else ()) + ((SWINC,) if HAS_SWINC else ())
        + ((SWINT,) if HAS_SWINT else ()) + ((SWINT0,) if HAS_SWINT0 else ()))
NO = " net only"
COMPARE = [(SWIN, LITE), (CAPS, LITE), (SWIN, DFM), (CAPS, DFM), (SWIN + NO, LITE + NO), (CAPS + NO, LITE + NO),
           (SWIN, MUS), (CAPS, MUS), (SWIN, SWIN + NO), (CAPS, CAPS + NO)]
if HAS_CAPS0:
    COMPARE += [(CAPS0, LITE), (CAPS0, CAPS), (CAPS0 + NO, LITE + NO), (CAPS0 + NO, CAPS + NO), (CAPS0, DFM)]
COMPARE += [(SWINR, LITE), (SWINR, MUS), (SWINR, SWIN), (LITE, MUS)]
if HAS_SWINC:
    COMPARE += [(SWINC, LITE), (SWINCR, LITE), (SWINC, SWIN), (SWINCR, SWINR), (SWINC, MUS), (SWINCR, MUS),
                (SWINCR, SWINC), (SWINC + NO, LITE + NO), (SWINC + NO, SWIN + NO), (SWINC, DFM), (SWINCR, DFM)]
if HAS_SWINT:
    COMPARE += [(SWINT, LITE), (SWINT, SWINC), (SWINT, MUS), (SWINT, DFM), (SWINT + NO, LITE + NO),
                (SWINT + NO, SWINC + NO)]
if HAS_SWINT0:
    COMPARE += [(SWINT0, SWINT), (SWINT0, SWINC), (SWINT0, LITE), (SWINT0 + NO, SWINT + NO)]
E = MODELS = PROTO = None


def _init():
    global E, MODELS, PROTO
    import torch
    torch.set_num_threads(THREADS)
    import deck.eval_150 as E_
    E = E_
    MODELS = {}
    for dom in ("synth", "datasim"):
        L = E.LEARNED[dom]
        MODELS[dom] = {LITE: L["lite"], DFM: L["dfm"],
                       SWIN: E.build("DoASwin", {}, f"doaswin_150MHz_{dom}.pt"),
                       CAPS: E.build("DoACaps", {}, f"doacaps_150MHz_{dom}.pt")}
        if HAS_CAPS0:
            MODELS[dom][CAPS0] = E.build("DoACaps", {}, CAPS0_WF.format(dom=dom))
        if HAS_SWINC:
            MODELS[dom][SWINC] = E.build("DoASwin", {"cov_channels": True}, SWINC_WF.format(dom=dom))
        if HAS_SWINT:
            MODELS[dom][SWINT] = E.build("DoASwin", {"cov_channels": True, "cov_token": True}, SWINT_WF.format(dom=dom))
        if HAS_SWINT0:
            MODELS[dom][SWINT0] = E.build("DoASwin", {"cov_channels": True, "cov_token": True, "token_count": False},
                                          SWINT0_WF.format(dom=dom))
    # the untrained prototype of the design deck (swincaps_data: seed PROTO_SEED, Lite's encoder), for the routing check
    import deck.swincaps_data as SD
    PROTO = {}
    for dom in ("synth", "datasim"):
        torch.manual_seed(SD.PROTO_SEED)
        p = E.build("DoACaps", {})
        sd = torch.load(f"data/weights/doaformerlite_150MHz_{dom}.pt", map_location="cpu")
        p.load_state_dict({k: v for k, v in sd.items() if k.startswith(SD.ENC_KEYS)}, strict=False)
        PROTO[dom] = p.eval()


def scenes(scen, col):
    """The bench's cell recipe on seeds + OFFSET (net_optimum.scenes); the bench set is eval_150.cell_scenes itself."""
    if SET == "bench":
        yield from E.cell_scenes(scen, col, n=NPC)
        return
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


def _entropy(m, x, M):
    """Mean entropy [nats] of the last routing pass' coupling c_ij over the source capsules j."""
    E.md_(m, x, M)
    c = m.last_caps["coupling"][:, -1].double().clamp_min(1e-12)
    return float(-(c * c.log()).sum(-1).mean())


def top2_peaks(p, lo, step):
    """The azimuths [deg] of a spectrum's two highest local maxima on its grid (lo, step), sorted."""
    i = np.flatnonzero((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:])) + 1
    i = i[np.argsort(p[i])[::-1][:2]]
    return np.sort(lo + step * i)


def right_pair(est, gt):
    """Both angles within TOL_DEG of distinct true ones (sorted order; the truths are >= 15 deg apart)."""
    est = np.sort(np.atleast_1d(np.asarray(est, float)))
    return bool(len(est) == len(gt) and np.all(np.abs(est - np.sort(gt)) <= TOL_DEG))


def where_wrong(est, gt):
    """None for a right pair. Else where the estimate farthest from every truth lies: "between" the truths (more than
    TOL_DEG inside both), "near" (within NEAR_DEG of a truth), "far"; "missing" when fewer angles than sources."""
    est, gt = np.atleast_1d(np.asarray(est, float)), np.sort(np.asarray(gt, float))
    if right_pair(est, gt):
        return None
    if len(est) < len(gt):
        return "missing"
    dd = np.array([np.min(np.abs(e - gt)) for e in est])
    x = est[np.argmax(dd)]
    if gt[0] + TOL_DEG < x < gt[-1] - TOL_DEG:
        return "between"
    return "near" if dd.max() <= NEAR_DEG else "far"


def shown(sw, x, gt):
    """Does any of Swin's three input spectra (DoASwinNet.spectra: beamscan, MVDR, MUSIC) show both sources, i.e.
    its two highest local maxima form a right pair? One source: None."""
    import torch
    if len(gt) < 2:
        return None
    n = sw.net
    with torch.no_grad():
        spec = sw.spectra(torch.tensor(x, dtype=torch.complex128)[None], len(gt))[0, :3, :n.n_bins].double().numpy()
    return any(right_pair(top2_peaks(s, n.lo_deg, n.bin_deg), gt) for s in spec)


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
        est = {MUS: E.ml_refine_count(x, E.classic_music(x, M), M)}
        for name in NETS:
            est[name] = E.md_(m[name], x, M)
            est[name + NO] = E.md_raw(m[name], x, M)
        est[SWINR] = E.ml_refine_count(x, est[SWIN + NO], M)                      # step A
        if HAS_SWINC:
            est[SWINCR] = E.ml_refine_count(x, est[SWINC + NO], M)                # step B's network, step A's readout
        ent = {"trained": _entropy(m[CAPS], x, M), "prototype": _entropy(PROTO[dom], x, M)}
        out.append({"i": i, "snr": float(snr), "gt": np.sort(np.asarray(gt, float)).tolist(),
                    "g": {k: float(gospa_sets(np.atleast_1d(v), gt)) for k, v in est.items()},
                    "est": {k: np.atleast_1d(v).astype(float).tolist() for k, v in est.items()}, "ent": ent,
                    "shown": shown(m[SWIN], x, gt)})
    return scen, col, out


def _word(a, b):
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(a), (BOOT, len(a)))
    rms = lambda v: np.sqrt(np.mean(v ** 2, axis=-1))
    lo, hi = np.percentile(rms(a[idx]) - rms(b[idx]), BOOT_CI)
    return "beats" if hi < 0 else ("trails" if lo > 0 else "ties")


def _trace_check(per):
    """Bench only: the deployed rows' estimates against the bench's stored ones (eval_150_traces.npz), per scene."""
    tr = np.load(f"{RES}/eval_150_traces.npz")
    chk = {}
    for cell, rows in per.items():
        s, c = cell.split("|")
        ck = c.replace("\u2192", "-to-")
        gt = tr[f"{s}__{ck}____az"]
        assert len(gt) >= len(rows)
        for r in rows:
            assert np.allclose(np.sort(gt[r["i"]][np.isfinite(gt[r["i"]])]), r["gt"]), (cell, r["i"])   # the same scene
        for name in (LITE, DFM, DFM + NO, MUS):                 # MUS: step A's readout is the bench's ML refine
            key = {LITE: LITE, DFM: DFM, DFM + NO: "DoAFormer (raw)", MUS: "MUSIC (classical)"}[name]
            ref = tr[f"{s}__{ck}____est__{key}"]
            d = [np.max(np.abs(np.sort(np.asarray(r["est"][name])) - np.sort(ref[r["i"]][np.isfinite(ref[r["i"]])])))
                 for r in rows]
            c_ = chk.setdefault(name, {"scenes": 0, "within_tol": 0, "max_deg": 0.0})
            c_["scenes"] += len(d)
            c_["within_tol"] += int(np.sum(np.asarray(d) <= TRACE_TOL_DEG))
            c_["max_deg"] = max(c_["max_deg"], float(np.max(d)))
    return chk


def main():
    t0 = time.time()
    _init()
    for scen in E.SCEN:                          # the replica of the bench stream is exact at offset 0
        for c in E.COLUMNS:
            if SET != "bench":
                a = next(iter(E.cell_scenes(scen, c[0], n=1)))
                globals()["OFFSET"], keep = 0, OFFSET
                b = next(iter(scenes(scen, c[0])))
                globals()["OFFSET"] = keep
                assert np.allclose(a[1], b[1]) and np.allclose(a[0], b[0]), (scen, c[0])
    jobs = [(s, c[0], k, WORKERS) for s in E.SCEN for c in E.COLUMNS for k in range(WORKERS)]
    with Pool(WORKERS, initializer=_init) as pool:
        res = pool.map(_cell, jobs, chunksize=1)
    per = {}
    for s, c, rows in res:
        per.setdefault(f"{s}|{c}", []).extend(rows)
    rms = lambda v: round(float(np.sqrt(np.mean(np.square(v)))), 3)
    out = {"meta": {"set": SET, "offset": OFFSET, "n_per_cell": NPC, "snr_edges": SNR_EDGES, "compare": COMPARE,
                    "boot": [BOOT, BOOT_SEED, list(BOOT_CI)], "rows": list(next(iter(per.values()))[0]["g"]),
                    "tol_deg": TOL_DEG, "near_deg": NEAR_DEG},
           "cells": {}, "snr": {}, "words": {}, "snr_words": {}, "types": {}, "entropy": {}}
    arrays = {}
    for cell, rows in per.items():
        rows.sort(key=lambda r: r["i"])
        names = list(rows[0]["g"])
        G = {k: np.array([r["g"][k] for r in rows]) for k in names}
        snr = np.array([r["snr"] for r in rows])
        for k, v in G.items():
            arrays[f"{cell}|{k}"] = v
        arrays[f"{cell}|snr"] = snr
        out["cells"][cell] = {k: rms(v) for k, v in G.items()}
        b = np.digitize(snr, SNR_EDGES[1:-1])
        out["snr"][cell] = {k: [rms(v[b == j]) if np.any(b == j) else None for j in range(len(SNR_EDGES) - 1)]
                            for k, v in G.items()}
        out["words"][cell] = {f"{a} | {r}": _word(G[a], G[r]) for a, r in COMPARE}
        out["snr_words"][cell] = {f"{a} | {r}": [_word(G[a][b == j], G[r][b == j]) if np.sum(b == j) > 1 else None
                                                 for j in range(len(SNR_EDGES) - 1)] for a, r in COMPARE[:4]}
        out["entropy"][cell] = {k: round(float(np.mean([r["ent"][k] for r in rows])), 4) for k in ("trained", "prototype")}
    for a, r in COMPARE:
        key = f"{a} | {r}"
        ws = [w[key] for w in out["words"].values()]
        for scen in E.SCEN:
            wt = [out["words"][c][key] for c in out["words"] if c.startswith(scen + "|")]
            out["types"].setdefault(key, {})[scen] = {w: wt.count(w) for w in ("beats", "ties", "trails")}
        out["types"][key]["all"] = {w: ws.count(w) for w in ("beats", "ties", "trails")}
    pad2 = lambda v: np.pad(np.sort(np.asarray(v, float)), (0, 2 - len(v)), constant_values=np.nan)
    for cell, rows in per.items():                # every row's estimates, the truth and "shown", on every set
        for name in rows[0]["est"]:
            arrays[f"{cell}|est|{name}"] = np.array([pad2(r["est"][name]) for r in rows])
        arrays[f"{cell}|gt"] = np.array([pad2(r["gt"]) for r in rows])
        if not cell.startswith("single"):
            arrays[f"{cell}|shown"] = np.array([r["shown"] for r in rows], bool)
    # right pair by "shown", pooled per scenario type (the why-Swin-trails split, 2026-12-16)
    out["split"] = {}
    for typ in ("reuse", "multipath"):
        cells = [c for c in per if c.startswith(typ)]
        sh = np.concatenate([arrays[f"{c}|shown"] for c in cells])
        out["split"][typ] = {"n": int(len(sh)), "share_shown": float(sh.mean())}
        for name in per[cells[0]][0]["est"]:
            rt = np.array([right_pair(r["est"][name], r["gt"]) for c in cells for r in per[c]])
            out["split"][typ][name] = {"shown": float(rt[sh].mean()), "not_shown": float(rt[~sh].mean())}
    # where the wrong pairs' estimates lie on the scenes no spectrum shows (step C's diagnostic, 2026-12-16)
    out["wrong_where"] = {}
    for typ in ("reuse", "multipath"):
        cells = [c for c in per if c.startswith(typ)]
        for name in per[cells[0]][0]["est"]:
            w = [where_wrong(r["est"][name], r["gt"]) for c in cells for r in per[c] if not r["shown"]]
            out["wrong_where"].setdefault(typ, {})[name] = {"n": len(w), "wrong": sum(v is not None for v in w),
                                                            **{k: w.count(k) for k in ("between", "near", "far", "missing")}}
    if HAS_SWINT:          # step C's rule: not-shown right-pair share, C minus B, paired bootstrap over those scenes
        out["split_diff"] = {"rows": [SWINT, SWINC], "gain": LOCALITY_GAIN}
        for typ in ("reuse", "multipath"):
            cells = [c for c in per if c.startswith(typ)]
            rows = [r for c in cells for r in per[c] if not r["shown"]]
            d = np.array([float(right_pair(r["est"][SWINT], r["gt"])) - float(right_pair(r["est"][SWINC], r["gt"]))
                          for r in rows])
            idx = np.random.default_rng(BOOT_SEED).integers(0, len(d), (BOOT, len(d)))
            lo, hi = np.percentile(d[idx].mean(axis=1), BOOT_CI)
            out["split_diff"][typ] = {"n": len(d), "diff": float(d.mean()), "ci": [float(lo), float(hi)],
                                      "met": bool(d.mean() >= LOCALITY_GAIN and lo > 0)}
    if SET == "bench":
        out["trace_check"] = _trace_check(per)
    out["meta"]["seconds"] = round(time.time() - t0)
    json.dump(out, open(OUT + ".json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    np.savez(OUT + ".npz", **arrays)
    for key, t in out["types"].items():
        print(f"{key:45s} all {t['all']}  " + "  ".join(f"{s}:{v['beats']}/{v['ties']}/{v['trails']}"
                                                         for s, v in t.items() if s != "all"))
    if SET == "bench":
        print("trace check:", out["trace_check"])
    print(f"SAVED {OUT}.json ({out['meta']['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
