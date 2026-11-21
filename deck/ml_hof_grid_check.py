"""What moving the bench's ML searches onto Hof's ML parameters did, one part at a time (deck slide data, 2026-11-20).

Until 2026-11-20, ML-AP and the count-aware ML refinement (eval_150.ml_refine_count) searched a 0.2-deg grid with no
minimum spacing between their angles. Hof's ML (cArray.Calc_DOA_ML: findpeaks on sAlg.angleRes_deg = 0.1 with
MinPeakDistance = sAlg.minDistDoaCluster_deg = 3) never reports two peaks that close. On the bench's pair scenes,
from the stored raw rows as seeds, this scores each refined row and ML-AP:
  before         the stored run before the change (eval_150_pre_hofgrid_traces.npz)
  grid           Hof's 0.1-deg grid, no spacing rule
  grid+spacing   and Hof's 3-deg spacing, an angle too close moving to the best angle apart (adopted for a few
                 hours on 2026-11-20: it parked 270 pair estimates on the excluded band's edge, 3.1 deg apart)
  spacing+peaks  the spacing applied to PEAKS of the objective (cone-edge samples allowed): what eval_150 runs
                 (checked equal to the new stored rows)
  +findpeaks     also findpeaks' rule that a cone-edge sample is never a peak (NOT adopted)
and counts, over every pair cell of both runs, the pair estimates with two angles within 3 deg, and at 3.1.

    python deck/ml_hof_grid_check.py [scenes_per_cell] [workers]   -> data/simulations/results/ml_hof_grid.json
"""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
N_PER_CELL = int(sys.argv[1]) if len(sys.argv) > 1 else 200
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
sys.argv = [sys.argv[0]]                       # eval_150 parses its own argv at import
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")       # NumPy only
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool

RES = r"c:/GitHub/DUNCS/data/simulations/results/"
OUT = RES + "ml_hof_grid.json"
NOW, PRE = RES + "eval_150_traces.npz", RES + "eval_150_pre_hofgrid_traces.npz"
V1 = RES + "eval_150_hofgrid_v1_traces.npz"    # the bench under 'grid+spacing', kept for its boundary pairs
SAME_DEG = 1e-9                                # a variant reproduces a stored estimate
VARIANTS = ("grid", "grid+spacing", "spacing+peaks", "+findpeaks")
ADOPTED = "spacing+peaks"
BOUNDARY_DEG = 0.1                             # one grid step past the spacing: the excluded band's edge
E = None


def _init():
    global E
    import deck.eval_150 as E_
    E = E_


def _pick_factory(variant):
    """The angle one AP update moves to, under each variant (eval_150.ml_ap_doa's pick is ADOPTED)."""
    from src.methods_pack.hof_doa import matlab_findpeaks

    def pick(p, others, start=None):
        ok = np.ones(len(E.MG), bool)
        if variant != "grid":
            for t in others:
                ok &= E.apart(E.MG, t)
        j = E.climb(p, start) if start is not None else int(np.argmax(p))
        if variant == "spacing+peaks":
            if ok[j]:
                return float(E.MG[j])
            pk = [int(i) for i in E.peaks(p) if ok[i]]
            if pk:
                return float(E.MG[max(pk, key=lambda i: p[i])])
        if variant == "+findpeaks":
            _, idx = matlab_findpeaks(p, np.arange(len(p)), len(p))          # local maxima, largest first
            pk = [int(i) for i in idx.astype(int) if ok[i]]
            if j in pk:
                return float(E.MG[j])
            if pk:
                return float(E.MG[pk[0]])
        return float(E.MG[j] if ok[j] else E.MG[np.flatnonzero(ok)[np.argmax(p[ok])]])
    return pick


def _ap(x, M, pick, seeds=None, local=False):
    """eval_150.ml_ap_doa with its update rule swapped for `pick` (same objective, init and stopping)."""
    R = (x @ x.conj().T) / x.shape[1]
    I = np.eye(x.shape[0])

    def profile(Pp):
        PA = Pp @ E.A
        return np.real(np.sum(PA.conj() * (R @ PA), axis=0)) / np.maximum(np.real(np.sum(E.A.conj() * PA, axis=0)), 1e-12)

    def perp(angles):
        if not angles:
            return I
        Ab = np.stack([E.steer(t) for t in angles], axis=1)
        return I - Ab @ np.linalg.pinv(Ab)

    th = [] if seeds is None else [float(t) for t in np.sort(np.atleast_1d(seeds))[:M]]
    while len(th) < M:
        th.append(pick(profile(perp(th)), th))
    for _ in range(E.AP_MAX_ITER):
        moved = 0.0
        for k in range(M):
            others = [th[j] for j in range(M) if j != k]
            new = pick(profile(perp(others)), others, int(np.argmin(np.abs(E.MG - th[k]))) if local else None)
            moved = max(moved, abs(new - th[k]))
            th[k] = new
        if moved < E.AP_TOL_DEG:
            break
    return np.sort(th)


def _cell(args):
    from deck.doa_scenes import gospa_sets, score_scene
    scen, col = args
    key = lambda m: f"{scen}__{col.replace(chr(8594), '-to-')}____est__{m}"
    now, pre = np.load(NOW), np.load(PRE)
    st = lambda z, m, i: (lambda v: v[np.isfinite(v)])(z[key(m)][i])
    rows = {**E.COUNT_REFINED, "ML-AP (alt. proj.)": None}
    picks = {v: _pick_factory(v) for v in VARIANTS}
    g, md, edge, diff = {}, {}, {}, {}
    for i, (gt, x, _) in enumerate(E.cell_scenes(scen, col, N_PER_CELL)):
        for r, base in rows.items():
            est = {"before": st(pre, r, i)}
            for v, f in picks.items():
                est[v] = _ap(x, 2, f) if base is None else _ap(x, 2, f, seeds=st(now, base, i), local=True)
            # the adopted variant must BE the bench's new row, estimate for estimate
            diff[r] = diff.get(r, 0) + int(np.max(np.abs(est[ADOPTED] - st(now, r, i))) > SAME_DEG)
            for v, e in est.items():
                g.setdefault(f"{v}|{r}", []).append(float(gospa_sets(e, gt)))
                md[f"{v}|{r}"] = md.get(f"{v}|{r}", 0) + int(score_scene(e, gt)[1])
                edge[f"{v}|{r}"] = edge.get(f"{v}|{r}", 0) + int(np.any(np.abs(np.abs(e) - E.FRONT[1]) < SAME_DEG))
    return f"{scen}|{col}", {"gospa": {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in g.items()},
                             "missed": md, "cone_edge": edge, "not_bench": diff}


def _close_pairs(path, extra=0.0):
    """{row: pair estimates with two angles within ML_MIN_PEAK_SEP_DEG + extra (nominal)} over every pair cell."""
    z = np.load(path)
    out = {}
    for k in z.files:
        scen, _, rest = k.partition("__")
        if E.SCEN.get(scen, (1,))[0] != 2 or "____est__" not in k:
            continue
        m = k.split("____est__")[1]
        e = np.asarray(z[k], float)
        out[m] = out.get(m, 0) + int(np.sum((np.abs(e[:, 1] - e[:, 0]) <= E.ML_MIN_PEAK_SEP_DEG + extra + E.SEP_TOL_DEG)
                                            & np.all(np.isfinite(e), axis=1)))
    return out


def main():
    _init()
    cells = [(s, c) for s, (M, *_) in E.SCEN.items() if M == 2 for c, _, _ in E.COLUMNS]
    with Pool(WORKERS, initializer=_init) as pool:
        res = dict(pool.map(_cell, cells))
    rows = [*E.COUNT_REFINED, "ML-AP (alt. proj.)"]
    variants = ("before", *VARIANTS)
    mean = {r: {v: round(float(np.mean([c["gospa"][f"{v}|{r}"] for c in res.values()])), 6) for v in variants} for r in rows}
    tot = lambda f: {r: {v: int(sum(c[f][f"{v}|{r}"] for c in res.values())) for v in variants} for r in rows}
    out = {"scenes_per_cell": N_PER_CELL, "cells": len(cells), "grid_step_deg": round(float(E.MG[1] - E.MG[0]), 6),
           "min_sep_deg": E.ML_MIN_PEAK_SEP_DEG, "labels": E.ROW_LABEL,
           "mean_pair_gospa": mean, "missed": tot("missed"), "cone_edge": tot("cone_edge"),
           "not_bench": {r: int(sum(c["not_bench"].get(r, 0) for c in res.values())) for r in rows},
           "adopted": ADOPTED, "close_pairs": {"before": _close_pairs(PRE), "now": _close_pairs(NOW)},
           "boundary_pairs": {"before": _close_pairs(PRE, BOUNDARY_DEG), "grid+spacing": _close_pairs(V1, BOUNDARY_DEG),
                              "now": _close_pairs(NOW, BOUNDARY_DEG)},
           "pair_estimates_per_row": E.N * len(cells), "per_cell": res}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("mean_pair_gospa", "not_bench", "close_pairs")}, indent=1, ensure_ascii=False))
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
