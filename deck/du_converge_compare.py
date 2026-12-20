"""Option B against the deployed DU-MFOCUSS, on the training's VALIDATION scenes (2026-12-18).

The user (2026-12-18) saw lambda_k and p_k swing between the bounds and asked for parameters that converge per
iteration. Option B (du_hof_mfocuss.py's "converge" form, trained by train_du_hof.py --converge with a penalty on the
shifts) is kept only if it is not worse: in neither regime does any scene type trail the deployed DU (the "logodds"
cosine form) on a row the bench shows (raw: DU's own output; gated: as deployed), by the paired bootstrap of RMS
GOSPA the trainer and the decks use. Then its weights replace the deployed ones (the cosine ones are kept in
data/weights/pre_converge/); otherwise the deployed ones stay.

    python deck/du_converge_compare.py [--datasim] [--adopt] [--smoke] [--penalty]
        (--smoke: train_du_hof's smoke weights; --penalty: option A, the cosine form trained with the penalty, as the
         candidate instead of B -> du_penalty_compare_<domain>.json, backup pre_penalty/)
        -> data/simulations/results/du_converge_compare_<domain>.json; --adopt applies the rule's verdict
"""
import sys, os, json, time, shutil
sys.path.insert(0, r"c:/GitHub/DUNCS")
import deck.train_du_hof as T                    # reads --datasim; chdirs to the repo; one BLAS thread per worker
import numpy as np
from multiprocessing import Pool

ADOPT = "--adopt" in sys.argv
CAND = "penalty" if "--penalty" in sys.argv else "converge"     # the candidate held against the deployed DU
COS = f"data/weights/du_hof_150MHz_{T.TAG}.json"               # deployed (cosine "logodds" form)
SM = "_smoke" if T.SMOKE else ""
CONV = f"data/weights/du_hof_150MHz_{T.TAG}_{CAND}{SM}.json"   # the candidate: option B, or option A (--penalty)
BACKUP = f"data/weights/pre_{CAND}"
OUT = f"data/simulations/results/du_{CAND}_compare_{T.TAG}{SM}.json"
ARMS = ("mfocuss", "cosine", "converge")                       # "converge" = the candidate, whichever it is
_W = {}


def _init():
    from src.models_pack.du_hof_mfocuss import DUHofMFOCUSS
    E = T._load_bench()
    cos = DUHofMFOCUSS(E.mfocuss_hof(), n_basis=T.N_BASIS).load(COS)
    conv = DUHofMFOCUSS(E.mfocuss_hof(), n_basis=T.N_BASIS).load(CONV)
    zero = DUHofMFOCUSS(E.mfocuss_hof(), n_basis=T.N_BASIS)            # zero coefficients: MFOCUSS
    _W.update(E=E, du={"mfocuss": zero, "cosine": cos, "converge": conv})


def _score(args):
    """Per scene: (kind, GOSPA of each row in T.ROWS) for one arm, as train_du_hof._score scores a candidate."""
    from deck.doa_scenes import gospa_sets
    arm, scenes = args
    E, du = _W["E"], _W["du"][arm]
    out = []
    for x, gt, kind in scenes:
        raw = du(x, len(gt))
        ref = E.ml_refine_count(x, raw, len(gt), drop_edge=False)
        gated = E.du_deploy(x, raw, ref, len(gt))[0]
        out.append((kind, *(gospa_sets(e, gt) for e in (raw, ref, gated))))
    return arm, out


def main():
    t0 = time.time()
    for f in (COS, CONV):
        if not os.path.exists(f):
            raise SystemExit(f"missing {f}")
    E = T._load_bench()
    _, VA = T.build_sets(E)
    rng = np.random.default_rng(T.BOOT_SEED)
    res = {"domain": T.TAG, "candidate": CAND, "cosine": COS, "converge": CONV, "n_val": len(VA), "rows": list(T.OBJ_ROWS),
           "boot": T.BOOT, "ci": list(T.BOOT_CI), "regimes": {}}
    with Pool(T.WORKERS, initializer=_init) as pool:
        for M in (1, 2):
            va = [s for s in VA if (len(s[1]) == 1) == (M == 1)]
            jobs = [(a, va[i::T.WORKERS]) for a in ARMS for i in range(T.WORKERS)]
            g = {a: {} for a in ARMS}
            for arm, part in pool.imap(_score, jobs):
                for kind, *gs in part:
                    for row, v in zip(T.ROWS, gs):
                        g[arm].setdefault((kind, row), []).append(v)
            g = {a: {k: np.asarray(v, float) for k, v in d.items()} for a, d in g.items()}
            rms = {a: T.rms_of(d) for a, d in g.items()}
            obj = {a: T.objective(rms[a], rms["mfocuss"])[0] for a in ("cosine", "converge")}
            cells = {}
            for (kind, row) in sorted(g["cosine"]):
                if row not in T.OBJ_ROWS:
                    continue
                a, b = g["converge"][(kind, row)], g["cosine"][(kind, row)]
                idx = rng.integers(0, len(a), (T.BOOT, len(a)))
                d = np.sqrt(np.mean(a[idx] ** 2, 1)) - np.sqrt(np.mean(b[idx] ** 2, 1))
                lo, hi = np.percentile(d, T.BOOT_CI)
                base = rms["mfocuss"][(kind, T.BASE_ROW[row])]
                cells[f"{kind}/{row}"] = dict(
                    n=len(a), mfocuss=base, cosine=rms["cosine"][(kind, row)], converge=rms["converge"][(kind, row)],
                    diff=float(np.sqrt(np.mean(a ** 2)) - np.sqrt(np.mean(b ** 2))), lo=float(lo), hi=float(hi),
                    verdict="beats" if hi < 0 else "trails" if lo > 0 else "ties")
            res["regimes"][str(M)] = dict(objective=obj, cells=cells,
                                          trails=[k for k, c in cells.items() if c["verdict"] == "trails"])
            print(f"M={M}: objective cosine {obj['cosine']:.4f} converge {obj['converge']:.4f} | "
                  + " ".join(f"{k} {c['cosine']:.3f}->{c['converge']:.3f} {c['verdict']}" for k, c in cells.items()),
                  flush=True)
    res["adopt_converge"] = not any(r["trails"] for r in res["regimes"].values())      # adopt the candidate
    res["seconds"] = round(time.time() - t0)
    if ADOPT and res["adopt_converge"] and not T.SMOKE:
        os.makedirs(BACKUP, exist_ok=True)
        for f in (COS, COS.replace(".json", "_log.json")):
            shutil.copy2(f, os.path.join(BACKUP, os.path.basename(f)))
        shutil.copy2(CONV, COS)
        shutil.copy2(CONV.replace(".json", "_log.json"), COS.replace(".json", "_log.json"))
        res["adopted"] = True
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"VERDICT {T.TAG}: {'adopt ' + CAND if res['adopt_converge'] else 'keep cosine'}"
          f"{' (applied)' if res.get('adopted') else ''} -> {OUT} | {res['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
