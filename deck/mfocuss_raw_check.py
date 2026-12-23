"""MFOCUSS (Hof raw): the settings it runs with on the bench, and why it trails the refined rows (2026-11-29, the user:
"in mfocuss check what are the algorithmic parameters like p and lambda and maybe more parameters, that were chosen in
this run, and explain why the hof raw mfocuss is so bad and worse than the other algorithms").

On fresh Synth scenes (the bench's generator, seeds the bench, training and tuning never used), Hof's MFOCUSS as the
bench runs it, and with its lambda and p moved one at a time; the ML references beside it (the beamscan for one source,
MFOCUSS + ML refine and ML-2D for pairs). Per setting: GOSPA (RMS over the scenes), the missed share (the bench's
detection rule), and for pairs the separation the estimates lose (true gap minus estimated gap, scenes with two angles).

    CUDA_VISIBLE_DEVICES=-1 python deck/mfocuss_raw_check.py
    -> data/simulations/results/mfocuss_raw_check.json, data/simulations/Plots/impl/mfocuss_raw_check.png
"""
import os, sys, json, time
for p in (r"c:/GitHub/DUNCS", r"c:/GitHub/DUNCS/deck", r"c:/GitHub/DUNCS/deck/gui"):
    sys.path.insert(0, p)
os.chdir(r"c:/GitHub/DUNCS")
sys.argv = sys.argv[:1]
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seed_server as S
import build_compact_deck as C
from doa_scenes import gospa_sets, make_scene, draw_angles, POWER_IMBALANCE
from src.methods_pack.hof_doa import eig_features

E = S.E
DEV_SEED = 7301                        # fresh scenes: not the bench's (1001-1005), training (101, 202) or tuning (202-505)
N_SCENES = 150
CELLS = ("single", "reuse15", "multipath15")
LAMS = (1e-4, 3e-4, 1e-3, 1e-2, 1e-1, 0.99)     # fixed lambda, at the bench's p
PS = (0.01, 0.5, 1.0)                            # p, at the bench's lambda
OUT = r"c:/GitHub/DUNCS/data/simulations/results/mfocuss_raw_check.json"
FIG = r"c:/GitHub/DUNCS/data/simulations/Plots/impl/mfocuss_raw_check.png"
BENCH = "as on the bench"


def dev_scenes(scen):
    """N_SCENES Synth scenes of this scenario, drawn as eval_150.cell_scenes draws them, from DEV_SEED."""
    M, gap, rho, imb = E.SCEN[scen]
    rng = np.random.default_rng(DEV_SEED + E.SEEDS[scen])
    out = []
    for _ in range(N_SCENES):
        gt = draw_angles(rng, M, gap_deg=gap)
        pw = [float(rng.uniform(*POWER_IMBALANCE)), 1.0] if imb else None
        x, snr = make_scene(E.steer, gt, rng, T=E.T, rho=rho, powers=pw, datasim=False)
        out.append((np.sort(np.asarray(gt, float)), x, snr))
    return out


def score(est, gt):
    e = np.atleast_1d(np.asarray(est, float))
    e = e[np.isfinite(e)]
    errs_det, miss, ng, _ = E.score_scene(e, gt)
    lost = float(np.ptp(gt) - np.ptp(e)) if len(gt) == 2 and len(e) == 2 else np.nan
    return gospa_sets(e, gt), miss, ng, lost


def summary(rows):
    g, miss, ng, lost = (np.array([r[k] for r in rows], float) for k in range(4))
    return dict(gospa=float(np.sqrt(np.mean(g ** 2))), md_pct=float(100 * miss.sum() / ng.sum()),
                sep_lost_mean=float(np.nanmean(lost)) if np.isfinite(lost).any() else None,
                sep_lost_median=float(np.nanmedian(lost)) if np.isfinite(lost).any() else None,
                two_angles=int(np.isfinite(lost).sum()))


def rule_leaf(rule, feats):
    """The leaf of Hof's lambda_rule a scene reaches (HofDOA's predict_lambda_rule walk: x <= threshold goes left)."""
    k = 0
    while rule["feature"][k] >= 0:
        k = rule["left"][k] if feats[rule["features"][rule["feature"][k]]] <= rule["threshold"][k] else rule["right"][k]
    return k


def rule_leaves(rule):
    """Hof's lambda_rule as rows: the leaf's node, the conditions on its path, its lambda."""
    out = []

    def walk(k, conds):
        if rule["feature"][k] < 0:
            out.append({"node": k, "cond": conds, "lambda": rule["lambda"][k]})
            return
        f, t = rule["features"][rule["feature"][k]], rule["threshold"][k]
        walk(rule["left"][k], conds + [f"{f} ≤ {t:.3f}"])
        walk(rule["right"][k], conds + [f"{f} > {t:.3f}"])
    walk(0, [])
    return out


def run_cell(scen):
    mf = E.HOF["mfocuss"]
    M = E.SCEN[scen][0]
    sc = dev_scenes(scen)
    n_it = mf.max_iters
    const = lambda v: np.full(n_it, float(v))
    rows = {BENCH: [], **{f"λ = {l:g}": [] for l in LAMS}, **{f"p = {p:g}": [] for p in PS if p != mf.p_init}}
    refs = {"ML (beamscan)": []} if M == 1 else {"MFOCUSS + ML refine": [], "ML-2D (joint)": []}
    lam_used, raw_vs_ml, leaf_used = [], [], []
    for gt, x, _ in sc:
        lam_s, p_s = mf.mfocuss_schedules(x, M)
        lam_used.append(float(lam_s[0]))
        if M == 1 and mf.lambda_model == "rule":
            leaf_used.append(rule_leaf(mf.lambda_rule, eig_features(x)))
        raw = mf.mfocuss(x, M)
        rows[BENCH].append(score(raw, gt))
        for l in LAMS:
            rows[f"λ = {l:g}"].append(score(mf.mfocuss(x, M, lam_sched=const(l), p_sched=p_s), gt))
        for p in PS:
            if p != mf.p_init:
                rows[f"p = {p:g}"].append(score(mf.mfocuss(x, M, lam_sched=lam_s, p_sched=const(p)), gt))
        if M == 1:
            ml = E.ml_doa(x, 1)
            refs["ML (beamscan)"].append(score(ml, gt))
            if len(raw) and len(ml):
                raw_vs_ml.append(float(abs(raw[0] - ml[0])))
        else:
            refs["MFOCUSS + ML refine"].append(score(E.ml_refine_count(x, raw, M), gt))
            refs["ML-2D (joint)"].append(score(E.ml2d_doa(x, M), gt))
    out = dict(M=M, rows={k: summary(v) for k, v in rows.items()}, refs={k: summary(v) for k, v in refs.items()},
               lambda_used={f"{l:g}": int(np.sum(np.isclose(lam_used, l))) for l in sorted(set(lam_used))})
    if leaf_used:
        out["leaf_used"] = {str(k): int(np.sum(np.array(leaf_used) == k)) for k in sorted(set(leaf_used))}
    if raw_vs_ml:
        out["raw_vs_ml_median"] = float(np.median(raw_vs_ml))
        out["raw_vs_ml_p90"] = float(np.percentile(raw_vs_ml, 90))
        out["raw_equals_ml"] = float(np.mean(np.array(raw_vs_ml) < 0.05))
    return out


def settings():
    mf = E.HOF["mfocuss"]
    lam, p = mf.schedules(mf.lambda_init)
    return dict(pair_lambda=mf.pair_lambda, lambda_stage=mf.lambda_stage, lambda_model=mf.lambda_model,
                rule_leaves=rule_leaves(mf.lambda_rule) if mf.lambda_model == "rule" else None,
                lambda_growth_rate=mf.lambda_growth_rate, p_init=mf.p_init, p_decay_rate=mf.p_decay_rate,
                p_min_th=mf.p_min_th, p_constant=bool(np.allclose(p, p[0])), lambda_constant=bool(np.allclose(lam, lam[0])),
                max_iters=mf.max_iters, epsilon=mf.epsilon, nf_rms=mf.nf_rms, prune_gamma_th_db=20 * float(np.log10(mf.prune_gamma_th)),
                min_dist_deg=mf.min_dist, mf_power_th_db=mf.mf_power_th_db, grid_step_deg=float(np.round(np.median(np.diff(mf.az)), 3)),
                grid_span_deg=[float(mf.az.min()), float(mf.az.max())], cone_deg=float(mf.cone_deg), dict_size=int(mf.Af.shape[1]),
                gamma_init="beamscan (normalized)")


def figure(out):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    lam_keys = [f"λ = {l:g}" for l in LAMS]
    for ax, scen in zip(axes, CELLS):
        r = out["cells"][scen]
        ax.plot(range(len(LAMS)), [r["rows"][k]["gospa"] for k in lam_keys], color="#2E7D8C", marker="D", mfc="white",
                ms=8, mew=1.6, label="MFOCUSS, fixed λ (p = 0.01)")
        ax.axhline(r["rows"][BENCH]["gospa"], color="#2E7D8C", ls=":", lw=1.6, label="MFOCUSS as on the bench")
        for k, (name, v) in enumerate(r["refs"].items()):
            ax.axhline(v["gospa"], color=["#14201E", "#B4531A"][k], ls=["-", "--"][k], lw=1.4, label=name)
        ax.set_xticks(range(len(LAMS)), [f"{l:g}" for l in LAMS], fontsize=8.5)
        ax.set_xlabel("λ", fontsize=10); ax.set_title(f"{C.SCEN_LAB[scen]}, Synth, {N_SCENES} new scenes", fontsize=10.5)
        C.style_ax(ax)
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel("GOSPA [deg], lower is better", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG, dpi=130, bbox_inches="tight")


def main():
    t0 = time.time()
    out = dict(settings=settings(), dev_seed=DEV_SEED, n=N_SCENES, cells={})
    print(json.dumps(out["settings"], indent=1, ensure_ascii=False), flush=True)
    for scen in CELLS:
        out["cells"][scen] = run_cell(scen)
        c = out["cells"][scen]
        print(scen, json.dumps(c, ensure_ascii=False), f"[{time.time() - t0:.0f} s]", flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    figure(out)
    print(f"wrote {OUT}\nwrote {FIG}\nDONE {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
