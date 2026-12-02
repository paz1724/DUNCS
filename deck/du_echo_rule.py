"""DU's prior refinement plus an echo signal, scored on DEV (cached rows; no rerun), 2026-11-24.

Inputs: du_prior_refine_own_rows.pkl (per dev scene: the hull candidates (N T ln tr[P_perp R], squared move, GOSPA)
per window, |rho| at DU's and at the refined angles, the GOSPA of DU's own, its refinement and MFOCUSS + ML refine)
and du_echo_signal.npz (the eigenvalue signals, aligned). Two rule families on top of a base prior setting:
  veto:  keep DU's own angles where signal > t and rho_x > rho_t (else the base rule);
  scale: w -> w * w_echo where signal > t (w_echo < 1: a stronger prior on DU's angles).
Base settings: the deployed one (coh_ref, +/-6 deg, w_inc 10^(27/8), w_coh 1) and the trade-off frontier's.
The rule (du_refine_gate's, extended by du_prior_refine_own): pooled, no type's RMS GOSPA above MFOCUSS + ML refine
NOR above DU's own output; alone, no seed set trailing either (paired bootstrap); then the lowest mean ratio to
MFOCUSS + ML refine.  -> data/simulations/results/du_echo_rule.json
"""
import sys, os, json, pickle, time
sys.argv = [sys.argv[0], "3000", "12"]
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
import deck.du_prior_refine as P
import deck.du_refine_gate as G

RES = r"c:/GitHub/DUNCS/data/simulations/results"
OUT = f"{RES}/du_echo_rule.json"
Q = np.round(np.arange(0.05, 0.951, 0.05), 2)            # signal thresholds: these quantiles over the pair scenes
RHO_T = np.round(np.arange(0.0, 0.951, 0.1), 2)          # coherence thresholds of the veto
W_ECHO = 10.0 ** (-np.arange(1, 25) / 8)                 # the scale family's prior strengthening
ADOPTED_GAP, ADOPTED_W = 5.6, 10 ** (-5 / 8)             # the adopted rule (eval_150.DU_ECHO_GAP / DU_ECHO_W)
SCALE_COH_RHO = ("coh", "coh_max")                       # scale_coh: the coherence it also asks for ...
SCALE_COH_RHO_T = (0.5, 0.6, 0.7, 0.8)                   # ... above these
BASES = {"deployed": ("coh_ref", 6.0, 10 ** (17 / 8), 10 ** (13 / 8)),   # eval_150.DU_PRIOR_*, re-tuned 2026-11-30
         "deployed until 2026-11-30": ("coh_ref", 6.0, 10 ** (27 / 8), 1.0),
         "own<=1.10": ("coh_ref", 4.0, 1333.521432163324, 0.31622776601683794),
         "own<=1.05": ("coh_ref", 2.0, 421.6965034285823, 0.4216965034285822)}


def main():
    t0 = time.time()
    rows = pickle.load(open(f"{RES}/du_prior_refine_own_rows.pkl", "rb"))
    sig = np.load(f"{RES}/du_echo_signal.npz")
    for i, r in enumerate(rows):
        if "coh" in r:
            r["coh_max"] = max(r["coh"], r["coh_ref"])
    g_raw, g_ref, g_mf = (np.array([r[k] for r in rows]) for k in ("g_raw", "g_ref", "g_mf"))
    hp = np.array([i for i, r in enumerate(rows) if "hull" in r])
    S = {"s_gap": sig["s_gap"][hp], "s_res": sig["s_res"][hp], "mdl_excess": (sig["mdl"] - sig["M"])[hp].astype(float)}
    rho = {k: np.array([rows[i][k] for i in hp]) for k in ("coh_ref", "coh", "coh_max")}
    K = max(len(rows[i]["hull"][w]) for i in hp for w in P.WIN_GRID)
    pad = lambda w, j, fill: np.array([np.concatenate([rows[i]["hull"][w][:, j],
                                                      np.full(K - len(rows[i]["hull"][w]), fill)]) for i in hp])
    H = {w: (pad(w, 0, 0.0), pad(w, 1, np.inf), pad(w, 2, np.nan)) for w in P.WIN_GRID}
    rng = np.random.default_rng(G.BOOT_SEED)
    boot, boot_each = {}, {}
    for k in sorted({(r["pairing"], r["kind"]) for r in rows}):
        idx = np.array([i for i, r in enumerate(rows) if (r["pairing"], r["kind"]) == k])
        boot[k] = (idx, g_mf[idx], rng.integers(0, len(idx), (G.BOOT, len(idx))))
    for k in sorted({(r["seed"], r["pairing"], r["kind"]) for r in rows}):
        idx = np.array([i for i, r in enumerate(rows) if (r["seed"], r["pairing"], r["kind"]) == k])
        boot_each[k] = (idx, g_mf[idx], rng.integers(0, len(idx), (G.BOOT, len(idx))))
    own = lambda b: {k: (idx, g_raw[idx], bi) for k, (idx, _, bi) in b.items()}
    boot_own, boot_each_own = own(boot), own(boot_each)
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
    tidx = [idx for idx, _, _ in boot.values()]

    def base_g(key, win, wi, wc, mult=None):
        w = np.exp((1 - rho[key]) * np.log(wi) + rho[key] * np.log(wc))
        if mult is not None:
            w = w * mult
        Lh, Dh, Gh = H[win]
        g = g_ref.copy()
        g[hp] = Gh[np.arange(len(hp)), np.argmin(w[:, None] * Lh + Dh, axis=1)]
        return g
    pooled = lambda g: (np.array([rms(g[i]) / rms(g_mf[i]) for i in tidx]), np.array([rms(g[i]) / rms(g_raw[i]) for i in tidx]))
    cands = []
    for bname, (key, win, wi, wc) in BASES.items():
        g0 = base_g(key, win, wi, wc)
        for sname, s in S.items():
            ths = np.unique(np.quantile(s, Q)) if sname != "mdl_excess" else np.array([0.5, 1.5])
            for t in ths:
                fire = s > t
                for rk in ("coh", "coh_max", "coh_ref"):
                    for rt in RHO_T:
                        g = g0.copy()
                        veto = fire & (rho[rk] > rt)
                        g[hp[veto]] = g_raw[hp[veto]]
                        rm, ro = pooled(g)
                        cands.append(dict(base=bname, family="veto", signal=sname, t=float(t), rho=rk, rho_t=float(rt),
                                          mean=float(rm.mean()), max_mf=float(rm.max()), max_own=float(ro.max()), g=None))
                for we in W_ECHO:
                    g = base_g(key, win, wi, wc, mult=np.where(fire, we, 1.0))
                    rm, ro = pooled(g)
                    cands.append(dict(base=bname, family="scale", signal=sname, t=float(t), w_echo=float(we),
                                      mean=float(rm.mean()), max_mf=float(rm.max()), max_own=float(ro.max())))
                # scale_coh: the stronger prior only where the pair ALSO looks coherent (echoes on a reuse pair are
                # left alone: there the refinement helps). On the deployed base only (the others trail on reuse).
                if bname == "deployed":
                    for rk in SCALE_COH_RHO:
                        for rt in SCALE_COH_RHO_T:
                            m = fire & (rho[rk] > rt)
                            for we in W_ECHO:
                                g = base_g(key, win, wi, wc, mult=np.where(m, we, 1.0))
                                rm, ro = pooled(g)
                                cands.append(dict(base=bname, family="scale_coh", signal=sname, t=float(t), rho=rk,
                                                  rho_t=float(rt), w_echo=float(we), mean=float(rm.mean()),
                                                  max_mf=float(rm.max()), max_own=float(ro.max())))
    print(f"{len(cands)} candidates scored pooled ({round(time.time() - t0)} s)", flush=True)
    ok = sorted([c for c in cands if c["max_mf"] <= G.MAX_RATIO and c["max_own"] <= G.MAX_RATIO], key=lambda c: c["mean"])
    print(f"{len(ok)} pass both pooled rules", flush=True)

    def regen(c):
        key, win, wi, wc = BASES[c["base"]]
        s = S[c["signal"]]
        fire = s > c["t"]
        if c["family"] == "veto":
            g = base_g(key, win, wi, wc)
            veto = fire & (rho[c["rho"]] > c["rho_t"])
            g[hp[veto]] = g_raw[hp[veto]]
            return g
        if c["family"] == "scale_coh":
            return base_g(key, win, wi, wc, mult=np.where(fire & (rho[c["rho"]] > c["rho_t"]), c["w_echo"], 1.0))
        return base_g(key, win, wi, wc, mult=np.where(fire, c["w_echo"], 1.0))
    picked = None
    for c in ok:                                        # the lowest mean that also passes both per-set bootstraps
        g = regen(c)
        a = G.evaluate(rows, None, None, boot, boot_each, g=g)
        b = G.evaluate(rows, None, None, boot_own, boot_each_own, g=g)
        if a["no_trail_each"] and b["no_trail_each"]:
            picked = dict(c, ratios_mf=a["ratios"], ratios_own=b["ratios"], words_mf=a["words"], words_own=b["words"],
                          fired_share=float(np.mean(S[c["signal"]] > c["t"])))
            break
    front, front_own = {}, {}
    for lim in (1.0, 1.02, 1.05):
        sub = [c for c in cands if c["max_own"] <= lim]
        front[str(lim)] = min(sub, key=lambda c: (c["max_mf"], c["mean"])) if sub else None
        sub = [c for c in cands if c["max_mf"] <= lim]           # the mirror: never above MFOCUSS + ML refine
        front_own[str(lim)] = min(sub, key=lambda c: (c["max_own"], c["mean"])) if sub else None
    # where the conflict binds: per type, the best and the deployed rule's ratios to both comparators
    dep = base_g(*BASES["deployed"])
    worst = lambda c: regen(c)
    res = {"n_candidates": len(cands), "n_pass_pooled": len(ok), "picked": picked, "best_pooled": ok[:10],
           "frontier_best_mf_given_own": front, "frontier_best_own_given_mf": front_own,
           "seconds": round(time.time() - t0)}
    for lim, c in front_own.items():
        if c:
            g = worst(c)
            c["types_own"] = {"|".join(k): round(rms(g[idx]) / rms(g_raw[idx]), 4) for k, (idx, _, _) in boot.items()}
            c["types_mf"] = {"|".join(k): round(rms(g[idx]) / rms(g_mf[idx]), 4) for k, (idx, _, _) in boot.items()}
        print(f"mf<={lim}: best max-to-own", json.dumps({k: v for k, v in (c or {}).items() if not k.startswith("types")}, default=float))
    if front_own.get("1.0"):
        print("   per type (to own / to MF):", {k: (front_own["1.0"]["types_own"][k], front_own["1.0"]["types_mf"][k])
                                               for k in front_own["1.0"]["types_own"]})
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, default=float)
    # the rule adopted on 2026-11-24 (eval_150.DU_ECHO_GAP / DU_ECHO_W): the mf<=1 frontier's pick at a round threshold
    ad = dict(base="deployed", family="scale", signal="s_gap", t=ADOPTED_GAP, w_echo=ADOPTED_W)
    g = regen(ad)
    g_dep = base_g(*BASES["deployed"])
    dep_b = lambda b: {k: (idx, g_dep[idx], bi) for k, (idx, _, bi) in b.items()}
    a = G.evaluate(rows, None, None, boot, boot_each, g=g)
    o = G.evaluate(rows, None, None, boot_own, boot_each_own, g=g)
    d = G.evaluate(rows, None, None, dep_b(boot), dep_b(boot_each), g=g)
    od = G.evaluate(rows, None, None, boot_own, boot_each_own, g=g_dep)
    fire = S["s_gap"] > ADOPTED_GAP
    kinds = sorted({(rows[i]["pairing"], rows[i]["kind"]) for i in hp})
    res["adopted"] = dict(ad, mean_ratio=a["mean_ratio"], no_cost=a["no_cost"], no_trail_each=a["no_trail_each"],
                          ratios_mf=a["ratios"], ratios_own=o["ratios"], words_own=o["words"], words_vs_deployed=d["words"],
                          deployed_mean_ratio=G.evaluate(rows, None, None, boot, boot_each, g=g_dep)["mean_ratio"],
                          deployed_ratios_own=od["ratios"], deployed_words_own=od["words"],
                          fires={f"{p}|{k}": float(np.mean([fire[j] for j, i in enumerate(hp)
                                                              if (rows[i]["pairing"], rows[i]["kind"]) == (p, k)])) for p, k in kinds},
                          s_gap_median={f"{p}|{k}": float(np.median([S["s_gap"][j] for j, i in enumerate(hp)
                                                                     if (rows[i]["pairing"], rows[i]["kind"]) == (p, k)])) for p, k in kinds})
    print("adopted:", json.dumps({k: res["adopted"][k] for k in ("t", "w_echo", "mean_ratio", "no_cost", "no_trail_each",
                                                                  "deployed_mean_ratio")}, default=float))
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, default=float)
    print("picked:", json.dumps({k: v for k, v in (picked or {}).items() if not k.startswith(("ratios", "words"))}, default=float))
    for lim, c in front.items():
        print(f"own<={lim}: best max-to-MF", json.dumps(c, default=float))
    print("SAVED", OUT, f"({res['seconds']} s)")


if __name__ == "__main__":
    main()
