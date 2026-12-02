"""Is the CRLB the lowest row of every bench cell, and where it is not, why? (2026-12-02, the user: "Check if the crlb is
the best, and if not then why"; fixes approved the same day.)

On the bench's own scenes (eval_150.cell_scenes, the same stream) and its stored estimates (eval_150_traces.npz):
  1. The bound per scene, eval_150.crb_scene (plug-in sigma^2 and Ps). Its RMS must equal the stored CRLB cell.
     Also the bound with the true noise power and the true direct-path waveforms (no echoes, no phase noise).
  2. Each row's per-scene GOSPA^2, scored from its estimates as the bench scores it (doa_scenes.gospa_sets), against
     the bound on GOSPA's scale, sum_m min(b_m, c)^2. A paired bootstrap of the mean difference over scenes says
     whether the row is significantly below the bound; overall and in each third of the drawn SNR.
  3. The gap shrinkage: the least-squares slope of a pair's estimated gap on its true gap (1 = no pull toward the
     training range), over scenes where both sources are within the GOSPA cutoff.
  4. How much the GOSPA cutoff and the plug-ins move the bound.

    CUDA_VISIBLE_DEVICES=-1 python deck/crlb_best_check.py
    -> data/simulations/results/crlb_best_check.json
"""
import os, sys, json, time
for p in (r"c:/GitHub/DUNCS", r"c:/GitHub/DUNCS/deck", r"c:/GitHub/DUNCS/deck/gui"):
    sys.path.insert(0, p)
os.chdir(r"c:/GitHub/DUNCS")
sys.argv = sys.argv[:1]
import numpy as np
import seed_server as S
from doa_scenes import GOSPA_C_DEG, gospa_sets

E = S.E
OUT = r"c:/GitHub/DUNCS/data/simulations/results/crlb_best_check.json"
TR = r"c:/GitHub/DUNCS/data/simulations/results/eval_150_traces.npz"
BENCH = r"c:/GitHub/DUNCS/data/simulations/results/eval_150.json"
N_BOOT = 2000                   # paired bootstrap draws, as the bench's beats/ties/trails words
BOOT_SEED = 0                   # one fresh generator per comparison, so no result depends on the order
CI_PCT = (2.5, 97.5)            # 95 % interval
N_SNR_PARTS = 3                 # each cell's scenes cut into SNR thirds
GAP_COL = "Synth→Synth"         # the gap slopes are reported on this column
GAP_ROWS = ("ML-2D (joint)", "DoAFormer", "DoAFormer-Lite")
GAP_MIN_SCENES = 20             # a slope needs at least this many scenes with both sources found
FD_STEP_DEG = 0.05              # central-difference step for the manifold derivative, as eval_150.crb_scene
STORED_TOL = 0.005              # the stored CRLB is rounded to 2 decimals


def npz(scen, col, suffix):
    return f"{scen}__{col.replace('→', '-to-')}__{suffix}"


def crb_true(clean, gt):
    """eval_150.crb_scene with the plug-ins replaced: unit noise power (make_scene's) and the true direct-path waveforms
    on the bench's steering, per source [deg]."""
    Am = np.stack([E.steer(a) for a in gt], axis=1)
    D = np.stack([(E.steer(a + FD_STEP_DEG) - E.steer(a - FD_STEP_DEG)) / (2 * np.deg2rad(FD_STEP_DEG)) for a in gt],
                 axis=1)
    S_ = np.linalg.pinv(Am) @ clean
    Ps = S_ @ S_.conj().T / clean.shape[1]
    Pp = np.eye(Am.shape[0]) - Am @ np.linalg.pinv(Am)
    F = 2.0 * clean.shape[1] * np.real((D.conj().T @ Pp @ D) * Ps.T)
    return np.rad2deg(np.sqrt(np.abs(np.diag(np.linalg.inv(F)))))


def paired(d):
    """Mean of d and its bootstrap CI over scenes."""
    rng = np.random.default_rng(BOOT_SEED)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    return [float(d.mean()), *map(float, np.percentile(bs, CI_PCT))]


def main():
    t0 = time.time()
    tr = np.load(TR)
    cells = json.load(open(BENCH, encoding="utf-8"))["cells"]
    rows = [m for m in dict.fromkeys(k.split("|")[2] for k in cells) if m != "CRLB"]
    C = GOSPA_C_DEG
    out = dict(gospa_c_deg=C, n_boot=N_BOOT, boot_seed=BOOT_SEED, ci_pct=list(CI_PCT), n_snr_parts=N_SNR_PARTS,
               gap_col=GAP_COL, cells={})
    for scen, (M, *_) in E.SCEN.items():
        for cname, dom, _ in E.COLUMNS:
            plist = []
            sc = list(E.cell_scenes(scen, cname, parts=plist))
            gt_tr = tr[npz(scen, cname, "__az")]
            snr = np.array([s_ for _, _, s_ in sc])
            bp, bt, gts = [], [], []
            for i, ((gt, x, _), pr) in enumerate(zip(sc, plist)):
                assert np.allclose(np.sort(gt), np.sort(gt_tr[i])), (scen, cname, i)
                bp.append(E.crb_scene(x, gt, M))
                bt.append(crb_true(pr["direct"] * pr["gain"], gt))
                gts.append(np.sort(gt))
            bp, bt = np.array(bp), np.array(bt)
            gaps = np.array([np.ptp(g) for g in gts])
            stored = cells[f"{scen}|{cname}|CRLB"][0]
            b_rms = float(np.sqrt(np.mean(bp ** 2)))
            assert abs(b_rms - stored) <= STORED_TOL, (scen, cname, b_rms, stored)
            g2_bound = np.sum(np.minimum(bp, C) ** 2, axis=1)        # the bound on GOSPA's scale, per scene
            parts = np.array_split(np.argsort(snr, kind="stable"), N_SNR_PARTS)
            rec = dict(M=M, crlb_stored=stored, crlb_rms=b_rms, crlb_true_rms=float(np.sqrt(np.mean(bt ** 2))),
                       bound_gospa=b_rms * np.sqrt(M), bound_gospa_capped=float(np.sqrt(np.mean(g2_bound))),
                       snr_parts_db=[[float(snr[p].min()), float(snr[p].max())] for p in parts],
                       bound_rms_by_part=[float(np.sqrt(np.mean(bp[p] ** 2))) for p in parts],
                       bound_true_rms_by_part=[float(np.sqrt(np.mean(bt[p] ** 2))) for p in parts], rows={})
            for m in rows:
                if npz(scen, cname, m) not in tr:
                    continue
                est = np.asarray(tr[npz(scen, cname, f"__est__{m}")], float)
                g2 = np.array([gospa_sets(e[np.isfinite(e)], g) ** 2 for e, g in zip(est, gts)])
                gos = float(np.sqrt(np.mean(g2)))
                assert abs(gos - cells[f"{scen}|{cname}|{m}"][4]) <= STORED_TOL, (scen, cname, m, gos)
                d = g2 - g2_bound
                r = dict(gospa=gos, d=paired(d), d_by_part=[paired(d[p]) for p in parts])
                if M > 1:
                    err = np.asarray(tr[npz(scen, cname, m)], float)
                    ok = np.all(np.isfinite(est), axis=1) & np.all(err < C, axis=1)
                    if ok.sum() >= GAP_MIN_SCENES:
                        slope, icpt = np.polyfit(gaps[ok], np.ptp(est[ok], axis=1), 1)
                        r.update(gap_slope=float(slope), gap_icpt=float(icpt), gap_n=int(ok.sum()))
                rec["rows"][m] = r
            out["cells"][f"{scen}|{cname}"] = rec
            below = [m for m, r in rec["rows"].items() if r["d"][2] < 0]
            print(f"{scen:12s} {cname:12s} CRLB {b_rms:.3f} (stored {stored})  on GOSPA's scale {rec['bound_gospa']:.2f}"
                  f"  below: {below}  [{time.time() - t0:.0f} s]", flush=True)

    # ---- summary the decks read ----
    pc = {k: v for k, v in out["cells"].items() if v["M"] > 1}
    count = lambda f: {m: [k for k, v in pc.items() if m in v["rows"] and f(v["rows"][m])] for m in rows}
    keep = lambda d: {m: ks for m, ks in d.items() if ks}
    ss = [v for k, v in pc.items() if k.endswith(f"|{GAP_COL}")]
    sim = [v for k, v in pc.items() if not k.endswith(f"|{GAP_COL}")]
    out["summary"] = dict(
        n_pair_cells=len(pc),
        below=keep(count(lambda r: r["d"][2] < 0)),
        below_top_third=keep(count(lambda r: r["d_by_part"][-1][2] < 0)),
        below_bottom_third=keep(count(lambda r: r["d_by_part"][0][2] < 0)),
        single_lowest=all(all(r["gospa"] > v["bound_gospa"] for r in v["rows"].values())
                          for v in out["cells"].values() if v["M"] == 1),
        gap_slope={m: [min(v["rows"][m]["gap_slope"] for v in ss), max(v["rows"][m]["gap_slope"] for v in ss)]
                   for m in GAP_ROWS},
        cap_change_max_pct=max(100 * (1 - v["bound_gospa_capped"] / v["bound_gospa"]) for v in pc.values()),
        true_vs_plugin_pct=[min(100 * (v["crlb_true_rms"] / v["crlb_rms"] - 1) for v in ss),
                            max(100 * (v["crlb_true_rms"] / v["crlb_rms"] - 1) for v in ss)],
        sim_top_plugin_over_true=[min(v["bound_rms_by_part"][-1] / v["bound_true_rms_by_part"][-1] for v in sim),
                                  max(v["bound_rms_by_part"][-1] / v["bound_true_rms_by_part"][-1] for v in sim)])
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(out["summary"], indent=1, ensure_ascii=False))
    print("SAVED", OUT, f"[{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
