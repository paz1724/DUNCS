"""Why DU-MFOCUSS ends in a prior refine, not the plain ML refine the classical rows end in (2026-12-07, the user:
"Explain in a dedicated slide the prior refine of the du mfocuss and why we need it, with an example plot").

On every bench cell, per scene: DU's own output (the bench's "DU-MFOCUSS (raw)" trace), its plain count-aware ML
refinement (recomputed: eval_150.ml_refine_count as estimate() calls it for DU, all M angles kept), and its prior
refine (du_deploy on those two). The prior refine is recomputed too and must equal the bench's "DU-MFOCUSS" trace on
every scene before anything is scored, so the recomputed ML refinement is the one the bench's prior search saw.
Bench scenes, read only: nothing here is tuned (the prior's w and window were tuned on dev scenes, du_prior_refine.py).

    CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 python -X utf8 deck/du_prior_why.py [workers]
    -> data/simulations/results/du_prior_why.json, data/simulations/Plots/du_prior_why.png
"""
import sys, os, json, time, warnings
warnings.filterwarnings("ignore")
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 4
sys.argv = [sys.argv[0], "400"]                 # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool

TR = "data/simulations/results/eval_150_traces.npz"
OUT = "data/simulations/results/du_prior_why.json"
FIG = "data/simulations/Plots/du_prior_why.png"
FIG_SIZE = (12.5, 2.9)          # [in] a full-width band along the bottom of the slide
RAW, DEP, MF = "DU-MFOCUSS (raw)", "DU-MFOCUSS", "MFOCUSS"
ROWS = {"raw": "DU's own output", "ml": "+ plain ML refine", "prior": "+ prior refine", "mf": "MFOCUSS + ML refine"}
SAME_TOL_DEG = 1e-6                             # the recomputed prior refine must equal the bench's to this
BOOT, BOOT_SEED, BOOT_CI = 2000, 0, (2.5, 97.5)  # build_deck._pair_word's
E = None


def _init():
    global E
    import deck.eval_150 as E_
    E = E_


def _npz(k):
    return k.replace("|", "__").replace("→", "-to-")


def _cell(args):
    from deck.doa_scenes import gospa_sets
    scen, col = args
    tr = np.load(TR)
    base = _npz(f"{scen}|{col}|")
    raw_t, dep_t, mf_t, az = tuple(tr[base + "__est__" + m] for m in (RAW, DEP, MF)) + (tr[base + "__az"],)
    fin = lambda e: e[np.isfinite(e)]
    rows, src = [], []
    for i, (gt, x, snr) in enumerate(E.cell_scenes(scen, col, len(az))):
        assert np.allclose(np.sort(gt), np.sort(fin(az[i]))), (scen, col, i, "scene differs from the bench's")
        M = len(gt)
        raw = np.sort(fin(raw_t[i]))
        ml = E.ml_refine_count(x, raw, M, drop_edge=False if "DU-MFOCUSS" in E.REFINE_KEEP_EDGE else None)
        dep, ev = E.du_deploy(x, raw, ml, M)
        st = np.sort(fin(dep_t[i]))
        assert len(st) == len(dep) and np.allclose(np.sort(dep), st, atol=SAME_TOL_DEG), (scen, col, i, dep, st)
        g = lambda v: float(gospa_sets(np.atleast_1d(v), gt))
        rows.append({"raw": g(raw), "ml": g(ml), "prior": g(st), "mf": g(fin(mf_t[i])), "snr": float(snr)})
        src.append(ev["source"])
    return scen, col, rows, src


def _word(a, b):
    """a vs b by the paired bootstrap of RMS GOSPA (build_deck._pair_word's rule)."""
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(a), (BOOT, len(a)))
    rms = lambda v: np.sqrt(np.mean(v ** 2, axis=-1))
    lo, hi = np.percentile(rms(a[idx]) - rms(b[idx]), BOOT_CI)
    return "beats" if hi < 0 else ("trails" if lo > 0 else "ties")


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import deck.build_compact_deck as C
    cells = [c for c in out["cells"] if not c.startswith("single")]
    lab = [c.split("|")[1] for c in cells]                              # the column under each cell
    groups = list(dict.fromkeys(c.split("|")[0] for c in cells))      # the scenario once per group of columns
    style = {"raw": C.STYLE["DU-MFOCUSS (raw)"], "ml": C.STYLE["ML-2D (joint)"], "prior": C.STYLE["DU-MFOCUSS"],
             "mf": C.STYLE["MFOCUSS"]}
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    xs = np.arange(len(cells))
    off = {"raw": -0.24, "ml": -0.08, "prior": 0.08, "mf": 0.24}
    for k in ("raw", "ml", "prior", "mf"):
        c, sh, filled = style[k]
        ax.plot(xs + off[k], [out["cells"][cl][k] for cl in cells], ls="none", marker=sh, ms=9, mew=1.8, color=c,
                mfc=c if filled else "white", label=ROWS[k] if k != "mf" else ROWS[k] + " (classical)")
    for j in range(len(cells) - 1):
        same = cells[j].split("|")[0] == cells[j + 1].split("|")[0]
        ax.axvline(j + 0.5, color="#eeeeee" if same else "#999999", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=10, rotation=0)
    ax.tick_params(axis="y", labelsize=10)
    for g in groups:
        j = [i for i, c in enumerate(cells) if c.startswith(g + "|")]
        ax.text(np.mean(j), -0.2, g.replace("multipath", "multipath ≥").replace("reuse", "reuse ≥") + "°",
                transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=12, fontweight="bold")
    ax.set_ylabel("RMS GOSPA [deg]", fontsize=11)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=11, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.tight_layout()
    fig.savefig(FIG, dpi=130, bbox_inches="tight")


def main():
    t0 = time.time()
    _init()
    jobs = [(s, c[0]) for s in E.SCEN for c in E.COLUMNS]
    with Pool(WORKERS, initializer=_init) as pool:
        res = pool.map(_cell, jobs, chunksize=1)
    rms = lambda v: round(float(np.sqrt(np.mean(np.square(v)))), 3)
    out = {"meta": {"traces": TR, "rows": ROWS, "boot": [BOOT, BOOT_SEED, list(BOOT_CI)],
                    "w_inc": E.DU_PRIOR_W_INC, "w_coh": E.DU_PRIOR_W_COH, "win_deg": E.DU_PRIOR_WIN_DEG,
                    "note": "every scene's recomputed prior refine equals the bench's DU-MFOCUSS trace"},
           "cells": {}, "words": {}, "source": {}, "worst": {}}
    for scen, col, rows, src in res:
        cell = f"{scen}|{col}"
        G = {k: np.array([r[k] for r in rows]) for k in ROWS}
        out["cells"][cell] = {k: rms(v) for k, v in G.items()}
        out["words"][cell] = {"prior vs raw": _word(G["prior"], G["raw"]), "prior vs ml": _word(G["prior"], G["ml"]),
                              "ml vs raw": _word(G["ml"], G["raw"]), "prior vs mf": _word(G["prior"], G["mf"])}
        out["source"][cell] = {s: src.count(s) for s in sorted(set(src))}
        d = G["ml"] - G["raw"]                  # where the plain refinement costs DU the most
        out["worst"][cell] = {"ml_minus_raw_max": round(float(d.max()), 2), "n_ml_worse_1deg": int(np.sum(d > 1.0)),
                              "n_ml_better_1deg": int(np.sum(d < -1.0))}
    out["meta"]["seconds"] = round(time.time() - t0)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    figure(out)
    for cell, v in out["cells"].items():
        print(f"{cell:28s} " + "  ".join(f"{k} {x:6.2f}" for k, x in v.items()) + "  " + str(out["words"][cell]))
    print(f"SAVED {OUT} {FIG} ({out['meta']['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
