"""DU-MFOCUSS's prior refinement re-tuned so it never trails DU's own output either (DEV scenes only), 2026-11-24.

The user (2026-11-24, on the GUI's multipath >= 15 Sim->Sim table): "du mfocuss is better without the refine". On the
bench DU-MFOCUSS + prior refine sits above DU's own output in the 4 multipath DataSim cells (multipath >= 15
Synth->Sim 5.58 vs 4.43 deg GOSPA). deck/du_prior_refine.py had tuned it on dev against MFOCUSS + ML refine only:
its pick trails DU's own output on every dev DataSim multipath type (worst 1.19x). The loss has two parts (bench
diagnosis, scratch dufix/diag.json): the full ML refinement, picked where it drifted (the drift makes the waveforms
at the drifted angles look incoherent, so w(rho at the refined angles) is large), and the +/-6 deg grid moves, which
on DataSim multipath help about as often as they hurt.

Same scenes, candidates and hull lookup as deck/du_prior_refine.py (imported), plus:
  rho = max(|rho| at DU's own angles, |rho| at the refined ones) ("coh_max"): a drift cannot make a pair look
        incoherent unless DU's own angles do too;
  the rule adds DU's own output to the comparators: pooled, no type's RMS GOSPA above DU's own; alone, no seed set
        trailing it (paired bootstrap, the same draws). Then the lowest mean ratio to MFOCUSS + ML refine.
The per-scene hulls are cached (OUT_NPZ), so the rule can be rescored without rerunning the scenes ("reuse").

    python deck/du_prior_refine_own.py [n_per_pairing_per_seed] [workers] [reuse]
        -> data/simulations/results/du_prior_refine_own.json (+ du_prior_refine_own_rows.pkl)
"""
import sys, os, json, time, pickle
N_PER = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
REUSE = len(sys.argv) > 3 and sys.argv[3] == "reuse"
sys.argv = [sys.argv[0], str(N_PER), str(WORKERS)]          # du_prior_refine reads these at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool
import deck.du_prior_refine as P
import deck.du_refine_gate as G

OUT = r"c:/GitHub/DUNCS/data/simulations/results/du_prior_refine_own.json"
OUT_ROWS = r"c:/GitHub/DUNCS/data/simulations/results/du_prior_refine_own_rows.pkl"
RHO_KEYS = ("coh_ref", "coh", "coh_max")


def main():
    t0 = time.time()
    if REUSE:
        rows = pickle.load(open(OUT_ROWS, "rb"))
    else:
        P._init()
        jobs = []
        for seed in G.DEV_SEEDS:
            for name, dom, datasim in G.PAIRINGS:
                sc = G._scenes(name, datasim, N_PER, seed)
                jobs += [(seed, name, dom, sc[i::WORKERS]) for i in range(WORKERS)]
        with Pool(WORKERS, initializer=P._init) as pool:
            rows = [r for part in pool.map(P._score, jobs) for r in part]
        pickle.dump(rows, open(OUT_ROWS, "wb"))
    for r in rows:
        if "coh" in r:
            r["coh_max"] = max(r["coh"], r["coh_ref"])
    rng = np.random.default_rng(G.BOOT_SEED)                # the draws du_prior_refine builds, in the same order
    boot, boot_each = {}, {}
    for k in sorted({(r["pairing"], r["kind"]) for r in rows}):
        idx = np.array([i for i, r in enumerate(rows) if (r["pairing"], r["kind"]) == k])
        boot[k] = (idx, np.array([rows[i]["g_mf"] for i in idx]), rng.integers(0, len(idx), (G.BOOT, len(idx))))
    for k in sorted({(r["seed"], r["pairing"], r["kind"]) for r in rows}):
        idx = np.array([i for i, r in enumerate(rows) if (r["seed"], r["pairing"], r["kind"]) == k])
        boot_each[k] = (idx, np.array([rows[i]["g_mf"] for i in idx]), rng.integers(0, len(idx), (G.BOOT, len(idx))))
    g_raw = np.array([r["g_raw"] for r in rows])
    own = lambda b: {k: (idx, g_raw[idx], bi) for k, (idx, _, bi) in b.items()}   # DU's own output as the comparator
    boot_own, boot_each_own = own(boot), own(boot_each)
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
    g_ref = np.array([r["g_ref"] for r in rows])
    hp = np.array([i for i, r in enumerate(rows) if "hull" in r])
    K = max(len(rows[i]["hull"][w]) for i in hp for w in P.WIN_GRID)
    pad = lambda w, j, fill: np.array([np.concatenate([rows[i]["hull"][w][:, j],
                                                      np.full(K - len(rows[i]["hull"][w]), fill)]) for i in hp])
    H = {w: (pad(w, 0, 0.0), pad(w, 1, np.inf), pad(w, 2, np.nan)) for w in P.WIN_GRID}
    rho = {k: np.array([rows[i][k] for i in hp]) for k in RHO_KEYS}

    def gospa(key, win, wi, wc):
        w = np.exp((1 - rho[key]) * np.log(wi) + rho[key] * np.log(wc))
        Lh, Dh, Gh = H[win]
        g = g_ref.copy()
        g[hp] = Gh[np.arange(len(hp)), np.argmin(w[:, None] * Lh + Dh, axis=1)]
        return g
    ratio_mf = lambda g: np.array([rms(g[idx]) / rms(gm) for idx, gm, _ in boot.values()])
    ratio_own = lambda g: np.array([rms(g[idx]) / rms(g_raw[idx]) for idx, _, _ in boot.values()])
    res = {"dev_seeds": list(G.DEV_SEEDS), "n_per_pairing": N_PER * len(G.DEV_SEEDS), "win_grid": list(P.WIN_GRID),
           "types": ["|".join(k) for k in boot], "settings": {}}
    cur = gospa("coh_ref", 6.0, 10 ** (27 / 8), 1.0)        # the deployed rule (eval_150.DU_PRIOR_*) on these scenes
    e_mf, e_own = G.evaluate(rows, None, None, boot, boot_each, g=cur), G.evaluate(rows, None, None, boot_own, boot_each_own, g=cur)
    res["current"] = dict(mean_ratio=e_mf["mean_ratio"], ratios_mf=e_mf["ratios"], ratios_own=e_own["ratios"],
                          words_own=e_own["words"], trails_each_own=e_own["trails_each"])
    res["own"] = dict(mean_ratio=G.evaluate(rows, None, None, boot, boot_each, g=g_raw)["mean_ratio"])
    print(f"current: mean ratio {e_mf['mean_ratio']:.4f}; worst to own {max(e_own['ratios'].values()):.3f}; "
          f"trails own in {sum(w == 'trails' for w in e_own['words'].values())} types", flush=True)
    for key in RHO_KEYS:
        for win in P.WIN_GRID:
            cand = []
            for wi in P.W_INC_GRID:
                for wc in P.W_COH_GRID:
                    g = gospa(key, win, wi, wc)
                    rm, ro = ratio_mf(g), ratio_own(g)
                    cand.append((float(np.mean(rm)), float(rm.max()), float(ro.max()), wi, wc))
            cand.sort()
            best = None
            for mean, mx_mf, mx_own, wi, wc in cand:       # the lowest mean that passes both strict rules
                if mx_mf <= G.MAX_RATIO and mx_own <= G.MAX_RATIO:
                    g = gospa(key, win, wi, wc)
                    a = G.evaluate(rows, None, None, boot, boot_each, g=g)
                    b = G.evaluate(rows, None, None, boot_own, boot_each_own, g=g)
                    if a["no_trail_each"] and b["no_trail_each"]:
                        best = dict(w_inc=float(wi), w_coh=float(wc), qualifies=True, mean_ratio=a["mean_ratio"],
                                    worst_ratio_to_own=float(max(b["ratios"].values())), ratios_mf=a["ratios"],
                                    ratios_own=b["ratios"], words_mf=a["words"], words_own=b["words"])
                        break
            pooled_ok = [c for c in cand if c[1] <= G.MAX_RATIO and c[2] <= G.MAX_RATIO]
            res["settings"][f"{key}|{win:g}"] = best or dict(qualifies=False, n_pooled_ok=len(pooled_ok),
                                                              best_pooled=pooled_ok[0][:3] if pooled_ok else None)
            print(f"{key} win {win:g}: " + (f"w_inc {best['w_inc']:.4g} w_coh {best['w_coh']:.4g} mean ratio "
                                             f"{best['mean_ratio']:.4f} worst to own {best['worst_ratio_to_own']:.3f}"
                                             if best else f"none qualifies ({len(pooled_ok)} pass pooled)"), flush=True)
    ok = {k: v for k, v in res["settings"].items() if v["qualifies"]}
    res["picked"] = min(ok, key=lambda k: ok[k]["mean_ratio"]) if ok else None
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    print("picked", res["picked"], ok.get(res["picked"], {}).get("mean_ratio"), "SAVED", OUT, f"({res['seconds']} s)")


if __name__ == "__main__":
    main()
