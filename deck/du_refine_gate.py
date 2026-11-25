"""Tune DU-MFOCUSS's per-scene refinement gate on DEV scenes (never the bench), 2026-11-22.

The count-aware ML refinement (eval_150.ml_refine_count) climbs the joint deterministic-ML criterion. Its optimum
is biased for coherent sources: on the bench's multipath pairs it moved DU-MFOCUSS's own estimates away from the
truth in every cell (Sim->Sim multipath >=25: 3.92 -> 6.54 deg GOSPA). On independent (reuse) pairs and on one
source it helps (reuse >=15 Synth->Synth: 5.24 -> 3.49). The gate keeps DU's own output where its sources look
coherent, and refines elsewhere.

Run-time signals, each from DU's own output and its refinement only:
  coh         |rho|: the correlation of the two sources' least-squares waveforms at DU's own angles
  coh_ref     the same at the refined angles (accurate on independent sources, so chance correlation is lower)
  coh_min     the smaller of the two: both must look coherent
  move        how far the refinement moves DU's angles [deg] (largest move, angles paired in sorted order)
  fit         tr[P_perp R] at the refined angles over the same at DU's own: the share of DU's residual power the
              refinement leaves (near 1: the refinement gains little, so DU's angles already explain the data;
              small: DU's angles leave a source unexplained, e.g. both on one source of an independent pair)
  coh_and_fit two thresholds: keep DU's own output iff it looks coherent at its own angles AND the refinement
              gains little. Coherence alone cannot tell a coherent pair (keep) from DU's two angles on one source
              of an independent pair (refine): both look coherent at DU's angles. The fit gain can (2026-11-23).
  map         keep DU's own angles unless the refinement's fit gain pays for its move, as a MAP choice between the
              two: move^2 > w(rho) * gain, gain = N T ln(1 / fit) (the log-likelihood gain of the deterministic-ML
              fit), w = exp((1 - rho) ln w_inc + rho ln w_coh) [deg^2], rho = |rho| at the refined angles. A Gaussian
              prior of width sigma on DU's angles and a likelihood weight beta give w = 2 sigma^2 beta, so only w
              matters. Under coherence (small w_coh) a move needs a large fit gain.
The gate refines unless M >= 2, DU returned M angles, and the signal exceeds the threshold. One source always
refines (the refinement climbs to the ML peak, which DU's own output trails).

Dev scenes: retrain_150's generator and mix, as deck/train_du_hof.py builds them, on four seeds (DEV_SEEDS, none a
bench seed), in the bench's three train -> test pairings. Per pairing and scene type, gated DU is held against
MFOCUSS + ML refine. A threshold qualifies if, pooled over the four sets, no type's RMS GOSPA ratio to MFOCUSS + ML
refine exceeds MAX_RATIO, AND on each set alone no type trails by the bench's own test (a paired bootstrap of RMS
GOSPA, 95 %). If none does, the pooled bootstrap rule decides. Picked: the qualifying signal and threshold with the
lowest pooled mean ratio.

History. The first tuning (2026-11-22, one seed, 1,500 scenes per pairing) found no threshold with every ratio
<= 1 and picked by the bootstrap rule: coh_min > 0.56. That pick sat at the rule's edge: with 3,000 scenes per
pairing on seed 303, Synth->Synth reuse >= 25 trails at 0.56 (1.09); pooled with seed 404 it ties, at a 5 % cost;
and DU's training validation (retrain_150's seed 202) found it trailing (1.086). By chance |rho| > 0.56 for about 7 % of independent pairs at T = 8,
and there DU's own output is mostly the worse one. With the doubled dev set the strict rule has an answer, so it
is the rule again. (The previous result: du_refine_gate_pre_gate2.json.) Pooled over seeds 303 and 404 alone it
picked |rho| at the refined angles > 0.68, which still trailed on DU's own validation scenes (seed 202, reuse >= 25:
1.056): one sample's heavy tail. So a pick must now hold on every set alone as well, and seeds 202 and 505 joined.

2026-11-23: on the bench the 0.74 gate's multipath rows sat above DU's own output in 6 of 6 cells (5 trail, 1 ties
by the paired bootstrap); the scenes it refined there went from 5.8 to 10.3 deg RMS GOSPA. The refinement had drifted, and at drifted angles the waveforms look
incoherent, so the gate passed exactly those. The fit and map signals were added; the rule is unchanged. Alone or with
|rho|, the fit gain did not beat |rho| at the refined angles (dev mean ratio 0.977 and 0.940 vs 0.902): no single
signal separates the cases (AUC 0.61-0.63). The map rule weighs all three (fit gain, move, |rho|).
(The previous result: du_refine_gate_pre_fit.json.)

    python deck/du_refine_gate.py [n_per_pairing_per_seed] [workers]   -> data/simulations/results/du_refine_gate.json
"""
import sys, os, json, time
N_PER = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
sys.argv = [sys.argv[0]]                                   # eval_150 parses its own argv at import
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")       # NumPy rows only
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool

OUT = r"c:/GitHub/DUNCS/data/simulations/results/du_refine_gate.json"
ROWS_OUT = OUT.replace(".json", "_rows.json")
DEV_SEEDS = (202, 303, 404, 505)  # no bench seed. 202 is retrain_150's validation seed: its Synth->Synth scenes are
                                  # DU's validation scenes (train_du_hof.py), where the gate must hold too
MAX_RATIO = 1.0                   # the strict rule: no type's GOSPA above MFOCUSS + ML refine's
PREVIOUS_GATE = ("coh_min", 0.56)  # the first tuning's pick (2026-11-22), scored again on these scenes
SINGLE_FRAC, COH_FRAC = 0.34, 0.33                         # retrain_150's mix
PAIRINGS = (("Synth->Synth", "synth", False), ("Synth->Sim", "synth", True), ("Sim->Sim", "datasim", True))
COH_GRID = np.round(np.arange(0.0, 1.0001, 0.02), 2)       # |rho| thresholds; 1.0 = always refine (the old row)
MOVE_GRID = np.round(np.arange(0.0, 20.0001, 0.5), 1)      # move thresholds [deg]; 20 = refine nearly always
FIT_GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)       # fit thresholds; above 1 = always refine
PAIR_COH_GRID = np.round(np.arange(0.0, 1.0001, 0.04), 2)  # coh_and_fit: |rho| at DU's angles x FIT_GRID
W_INC_GRID = np.geomspace(1.0, 1e5, 41)                    # map: w at rho = 0 [deg^2] ...
W_COH_GRID = np.geomspace(1e-3, 1e3, 49)                   # ... and at rho = 1
BOOT, BOOT_SEED, BOOT_CI = 2000, 0, (2.5, 97.5)            # the deck's paired bootstrap (build_deck._pair_word)
E = None


def _init():
    global E
    import deck.eval_150 as E_
    E = E_


def _scenes(name, datasim, n, seed):
    from deck.doa_scenes import make_scene, draw_angles, RHO_PARTIAL, POWER_IMBALANCE
    rng = np.random.default_rng(seed + (7919 if datasim else 0))
    out = []
    for _ in range(n):
        u = rng.random()
        if u < SINGLE_FRAC:
            gt = draw_angles(rng, 1); rho, pw, kind = 0.0, None, "single"
        else:
            gap = 15.0 if rng.random() < 0.5 else 25.0
            gt = draw_angles(rng, 2, gap_deg=gap)
            coh = u > SINGLE_FRAC + COH_FRAC
            rho = RHO_PARTIAL if coh else 0.0
            pw = None if coh else [float(rng.uniform(*POWER_IMBALANCE)), 1.0]
            kind = f"{'multipath' if coh else 'reuse'}{gap:.0f}"
        x, _ = make_scene(E.steer, gt, rng, T=E.T, rho=rho, powers=pw, datasim=datasim)
        out.append((x, np.sort(gt), kind))
    return out


def _score(args):
    """Per scene: its set (seed), kind, M, GOSPA of DU own / DU refined / MFOCUSS refined, and the signals."""
    from deck.doa_scenes import gospa_sets
    seed, pairing, dom, scenes = args
    du = E.LEARNED[dom]["du"]
    out = []
    for x, gt, kind in scenes:
        M = len(gt)
        raw = np.sort(np.atleast_1d(du(x, M)).astype(float))
        ref = E.ml_refine_count(x, raw, M, drop_edge=False)   # DU's candidate keeps all M (REFINE_KEEP_EDGE)
        # MFOCUSS + ML refine as tuned against (2026-11-23, before the bench dropped pair angles on the cone edge)
        mf = E.ml_refine_count(x, E.HOF["mfocuss"].mfocuss(x, M), M, drop_edge=False)
        move = float(np.max(np.abs(np.sort(ref) - raw))) if len(raw) == len(ref) and len(raw) else np.inf
        c_raw, c_ref = E.coherence(x, raw), E.coherence(x, ref)
        fit = (E.resid(x, ref) / max(E.resid(x, raw), 1e-12)) ** 2       # resid = sqrt(tr[P_perp R] / tr R)
        gain = x.size * float(np.log(1.0 / max(fit, 1e-12)))             # N T ln(tr[P_perp R] raw / refined)
        out.append(dict(seed=seed, pairing=pairing, kind=kind, M=M, n_raw=len(raw), coh=c_raw, coh_ref=c_ref, coh_min=min(c_raw, c_ref),
                        move=move, fit=fit, gain=gain,
                        g_raw=float(gospa_sets(raw, gt)), g_ref=float(gospa_sets(ref, gt)), g_mf=float(gospa_sets(mf, gt))))
    return out


def evaluate(rows, signal, thr, boot, boot_each, keep=None, g=None):
    """Per pairing and type, pooled over the sets (boot: {type: (scene indices, MFOCUSS + ML refine GOSPA, bootstrap
    draws)}): the GOSPA ratio of gated DU to MFOCUSS + ML refine and the paired-bootstrap word; the mean ratio, whether
    no type trails, DU's training objective, and the share of scenes where DU's own output is kept. boot_each: the
    same per set (seed, pairing, type); trails_each lists the set types that trail. keep: an array of the scenes where
    the gate would keep DU's own output (else signal > thr decides). g: the deployed row's per-scene GOSPA itself, for
    a row that is not a choice between DU's own output and its refinement (deck/du_prior_refine.py)."""
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
    keep_raw = np.array([r["M"] >= 2 and r["n_raw"] == r["M"] and (keep[i] if keep is not None else r[signal] > thr)
                         for i, r in enumerate(rows)]) if g is None else None
    if g is None:
        g = np.where(keep_raw, [r["g_raw"] for r in rows], [r["g_ref"] for r in rows])

    def word(idx, gm, bi):
        d = np.sqrt(np.mean(g[idx][bi] ** 2, axis=1)) - np.sqrt(np.mean(gm[bi] ** 2, axis=1))
        lo, hi = np.percentile(d, BOOT_CI)
        return "beats" if hi < 0 else ("trails" if lo > 0 else "ties")
    ratios, words = {}, {}
    for key, (idx, gm, bi) in boot.items():
        name = f"{key[0]}|{key[1]}"
        ratios[name] = rms(g[idx]) / rms(gm)
        words[name] = word(idx, gm, bi)
    trails_each = [f"{k[0]}|{k[1]}|{k[2]}" for k, b in boot_each.items() if word(*b) == "trails"]
    v = np.array(list(ratios.values()))
    return dict(mean_ratio=float(np.mean(v)), objective=float(np.mean(v) + max(0.0, np.max(v) - 1.0)),
                no_trail="trails" not in words.values(), no_cost=bool(np.max(v) <= MAX_RATIO),
                no_trail_each=not trails_each, trails_each=trails_each, ratios=ratios, words=words,
                kept_raw_share=float(np.mean(keep_raw)) if keep_raw is not None else None)


def scan_2d(rows, boot, boot_each, grid_a, grid_b, vec):
    """A two-parameter gate over grid_a x grid_b by the same rule; vec(a, b) -> where it keeps DU's own output. The
    pooled ratios are cheap, the bootstraps are not: candidates are taken in order of pooled mean ratio, and the first
    that passes the strict rule is the pick (the lowest-mean qualifier, as the 1-D scans pick). None strict: the
    lowest-mean candidate with no pooled trail."""
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
    ok = np.array([r["M"] >= 2 and r["n_raw"] == r["M"] for r in rows])
    g_raw, g_ref = np.array([r["g_raw"] for r in rows]), np.array([r["g_ref"] for r in rows])
    cand = []
    for ia, x in enumerate(grid_a):
        for ib, y in enumerate(grid_b):
            g = np.where(ok & vec(x, y), g_raw, g_ref)
            v = [rms(g[idx]) / rms(gm) for idx, gm, _ in boot.values()]
            cand.append((float(np.mean(v)), float(max(v)), ia, ib))
    cand.sort()
    pick = lambda ia, ib, rule, q: dict(best_threshold=[float(grid_a[ia]), float(grid_b[ib])], qualifies=q, rule=rule,
                                        **evaluate(rows, None, None, boot, boot_each, keep=vec(grid_a[ia], grid_b[ib])))
    for mean, mx, ia, ib in cand:                      # strict: pooled cost-free and no set trailing
        if mx <= MAX_RATIO:
            e = evaluate(rows, None, None, boot, boot_each, keep=vec(grid_a[ia], grid_b[ib]))
            if e["no_trail_each"]:
                return pick(ia, ib, "no_cost", True)
    for mean, mx, ia, ib in cand:                      # else: no pooled trail
        if evaluate(rows, None, None, boot, boot_each, keep=vec(grid_a[ia], grid_b[ib]))["no_trail"]:
            return pick(ia, ib, "no_trail", True)
    return pick(cand[0][2], cand[0][3], "no_trail", False)


def main():
    t0 = time.time()
    _init()
    jobs = []
    for seed in DEV_SEEDS:
        for name, dom, datasim in PAIRINGS:
            sc = _scenes(name, datasim, N_PER, seed)
            jobs += [(seed, name, dom, sc[i::WORKERS]) for i in range(WORKERS)]
    with Pool(WORKERS, initializer=_init) as pool:
        rows = [r for part in pool.map(_score, jobs) for r in part]
    res = {"dev_seeds": list(DEV_SEEDS), "n_per_pairing": N_PER * len(DEV_SEEDS), "pairings": [p[0] for p in PAIRINGS],
           "max_ratio": MAX_RATIO, "signals": {}}
    rng = np.random.default_rng(BOOT_SEED)
    boot = {}
    for k in sorted({(r["pairing"], r["kind"]) for r in rows}):
        idx = np.array([i for i, r in enumerate(rows) if (r["pairing"], r["kind"]) == k])
        boot[k] = (idx, np.array([rows[i]["g_mf"] for i in idx]), rng.integers(0, len(idx), (BOOT, len(idx))))
    boot_each = {}
    for k in sorted({(r["seed"], r["pairing"], r["kind"]) for r in rows}):
        idx = np.array([i for i, r in enumerate(rows) if (r["seed"], r["pairing"], r["kind"]) == k])
        boot_each[k] = (idx, np.array([rows[i]["g_mf"] for i in idx]), rng.integers(0, len(idx), (BOOT, len(idx))))
    for signal, grid in (("coh", COH_GRID), ("coh_ref", COH_GRID), ("coh_min", COH_GRID), ("move", MOVE_GRID),
                         ("fit", FIT_GRID)):
        scan = [(float(t), evaluate(rows, signal, t, boot, boot_each)) for t in grid]
        strict = [sc for sc in scan if sc[1]["no_cost"] and sc[1]["no_trail_each"]]
        ok = strict or [sc for sc in scan if sc[1]["no_trail"]]
        best = min(ok or scan, key=lambda sc: sc[1]["mean_ratio"])
        res["signals"][signal] = dict(best_threshold=best[0], qualifies=bool(ok), rule="no_cost" if strict else "no_trail",
                                      **best[1],
                                      scan=[{"thr": t, "mean_ratio": round(e["mean_ratio"], 5), "no_trail": e["no_trail"],
                                             "no_cost": e["no_cost"], "no_trail_each": e["no_trail_each"],
                                             "max_ratio": round(max(e["ratios"].values()), 5)} for t, e in scan])
        print(f"{signal}: best threshold {best[0]} mean ratio {best[1]['mean_ratio']:.4f} no type trails: {best[1]['no_trail']} "
              f"kept raw on {100 * best[1]['kept_raw_share']:.1f}% of dev scenes", flush=True)
    a = {k: np.array([r[k] for r in rows], float) for k in ("coh", "coh_ref", "fit", "move", "gain")}
    w = lambda wi, wc: np.exp((1 - a["coh_ref"]) * np.log(wi) + a["coh_ref"] * np.log(wc))
    for name, ga, gb, vec in (("coh_and_fit", PAIR_COH_GRID, FIT_GRID, lambda c, f: (a["coh"] > c) & (a["fit"] > f)),
                              ("map", W_INC_GRID, W_COH_GRID, lambda wi, wc: a["move"] ** 2 > w(wi, wc) * a["gain"])):
        res["signals"][name] = best = scan_2d(rows, boot, boot_each, ga, gb, vec)
        print(f"{name}: best thresholds {best['best_threshold']} mean ratio {best['mean_ratio']:.4f} qualifies: "
              f"{best['qualifies']} kept raw on {100 * best['kept_raw_share']:.1f}% of dev scenes", flush=True)
    keep = ("mean_ratio", "no_trail", "no_cost", "no_trail_each", "trails_each", "ratios", "words")
    always = evaluate(rows, "coh", 1.01, boot, boot_each)            # above every |rho|: always refine (the old row)
    never = evaluate(rows, "coh", -1.0, boot, boot_each)             # never refine a pair
    res["always_refine"] = {k: always[k] for k in keep}
    res["never_refine_pairs"] = {k: never[k] for k in keep}
    res["previous_gate"] = {k: v for k, v in evaluate(rows, *PREVIOUS_GATE, boot, boot_each).items() if k in keep}
    # How far a two-way choice can go: over the map grids, the lowest worst-type GOSPA ratio to DU's OWN output among
    # settings with no type above MFOCUSS + ML refine (pooled), and how many settings keep every type at or below both.
    g_raw, g_ref = np.array([r["g_raw"] for r in rows]), np.array([r["g_ref"] for r in rows])
    full = np.array([r["M"] >= 2 and r["n_raw"] == r["M"] for r in rows])
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
    lim, both = np.inf, 0
    for wi in W_INC_GRID:
        for wc in W_COH_GRID:
            g = np.where(full & (a["move"] ** 2 > w(wi, wc) * a["gain"]), g_raw, g_ref)
            vm = max(rms(g[idx]) / rms(gm) for idx, gm, _ in boot.values())
            vr = max(rms(g[idx]) / rms(g_raw[idx]) for idx, _, _ in boot.values())
            if vm <= MAX_RATIO:
                lim, both = min(lim, vr), both + (vr <= MAX_RATIO)
    res["map_limit"] = dict(min_worst_ratio_to_own=lim, settings_at_or_below_both=int(both))
    # how well each signal alone picks the pair scenes where DU's own output is the better one (AUC; 0.5 = chance)
    pair = full & (g_raw != g_ref)
    y = (g_raw < g_ref)[pair]

    def auc(v):
        r = np.argsort(np.argsort(v[pair]))
        return float((r[y].mean() - (y.sum() - 1) / 2) / (~y).sum())
    res["auc_own_better"] = {k: round(auc(a[k]), 4) for k in ("coh", "coh_ref", "fit", "move")}
    rank = {"no_cost": 0, "no_trail": 1}
    res["picked"] = min(res["signals"], key=lambda k: (not res["signals"][k]["qualifies"], rank[res["signals"][k]["rule"]],
                                                       res["signals"][k]["mean_ratio"]))
    # how cleanly the coherence signal separates the scene types it is meant to tell apart
    res["coh_by_kind"] = {k: [round(float(np.percentile([r["coh"] for r in rows if r["kind"] == k and r["M"] == 2], q)), 3)
                              for q in (5, 50, 95)] for k in sorted({r["kind"] for r in rows if r["M"] == 2})}
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    json.dump(rows, open(ROWS_OUT, "w", encoding="utf-8"))          # per dev scene, for audit
    print(json.dumps({"picked": res["picked"], "threshold": res["signals"][res["picked"]]["best_threshold"],
                      "always_mean": res["always_refine"]["mean_ratio"], "coh_by_kind": res["coh_by_kind"]}, indent=1))
    print("SAVED", OUT, f"({res['seconds']} s)")


if __name__ == "__main__":
    main()
