"""Parity of the DoA Explorer's runs with the bench, and each algorithm's time per scene (Task 63, 2026-12-09).

    python deck/explorer/parity.py            (env EXPLORER_PARITY_N: scenes per cell, default 20;
                                               EXPLORER_PARITY_SENS_ONLY=1: rerun part 2, keep part 1 and timing;
                                               EXPLORER_PARITY_ALGS=a,b: part 1 for these algorithms only, the
                                               others' rows and times kept from the last parity.json, timing.json)

1. Every algorithm at its deployed setting, RECOMPUTED (not read as a preset) on the first scenes of all 15 cells,
   must give the bench's stored estimates (eval_150_traces.npz) to MATCH_TOL_DEG: so a preset and a fresh run are the
   same thing, and the explorer runs the bench's own code path. The pilot designs (Task 67) against the pilot's own
   bench run (swincaps_pilot_bench.npz, computed on the CPU; the runner uses the GPU).
2. A changed parameter must change some estimates (the setting reaches the code), and afterwards the bench's state
   (HofDOA instances, module constants, network buffers) must be exactly as before (it is restored).
3. Writes data/simulations/explorer/timing.json (seconds per scene per algorithm) and parity.json.
"""
import os, sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.argv = [sys.argv[0]]                  # eval_150 reads its own argv (N, --tag) at import
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import numpy as np
import deck.explorer.engine as X
E = X.E

K = int(os.environ.get("EXPLORER_PARITY_N", "20"))
SENS_ONLY = os.environ.get("EXPLORER_PARITY_SENS_ONLY") == "1"
ONLY = [a for a in os.environ.get("EXPLORER_PARITY_ALGS", "").split(",") if a]
MATCH_TOL_DEG = 2e-3                      # as seed_server --verify: float noise passes, a one-step move does not
SENS_CELL = "multipath15|Synth→Synth"
SENS_N = 20
GEN_N = 40                                # scenes drawn per cell to time the generator (part 3)
SENSITIVITY = [                           # (alg, params, refine, refine_params): each must move some estimate,
                                          # against the same refinement at default parameters (none given: deployed)
    ("ml", {"power_ratio_min_max_th": 0.8}, None, None),
    ("mlap", {"AP_MAX_ITER": 1}, None, None),
    ("music", {"min_dist_doa_cluster_deg": 20.0}, "none", None),   # above the 15 deg pair: peaks must merge
    ("music", {}, "none", None),
    ("mfocuss", {"pair_lambda": 1e-2}, None, None),
    ("mft", {"estimator": next(k for k in X.LP_KINDS if k != E.LP_ESTIMATOR)}, None, None),   # the other estimator
    ("iaa", {"iaa_iters": 1}, None, None),
    ("du", {}, "prior", {"w_inc": 1e-3, "w_coh": 1e-3}),
    ("ssn", {}, "none", None),
    ("dfm", {"readout": "raw"}, None, None),
    ("lite", {"map_beta_pair_inc": 0.0, "map_beta_pair_coh": 0.0}, None, None),
    ("swin", {"readout": "raw"}, None, None),                      # the pilot designs (Task 67)
    ("swin_a", {}, "none", None),
    ("swin_b", {"map_beta_pair_inc": 0.0, "map_beta_pair_coh": 0.0}, None, None),
    ("swin_c", {"readout": "raw"}, None, None),
    ("caps", {"readout": "raw"}, None, None),
]


def state():
    """What a run may change and must restore: HofDOA objects, module constants, network buffers."""
    names = [s["name"] for specs in list(X.PARAMS.values()) + list(X.REFINE_SPEC.values()) for s in specs
             if s["apply"] == "global"]
    nets = {f"{d}.{k}.{b}": float(getattr(X.NETS[d][k], b).item())
            for d in X.NETS for k in X.NETS[d]
            for b in ("map_beta_single", "map_beta_pair_inc", "map_beta_pair_coh", "map_kappa")}
    nets.update({f"{d}.{k}.map_win": X.NETS[d][k].map_win for d in X.NETS for k in X.NETS[d]})
    nets.update({f"{d}.{k}.use_map": X.NETS[d][k].use_map for d in X.NETS for k in X.NETS[d]})
    return dict(hof={k: id(v) for k, v in E.HOF.items()}, glob={n: getattr(E, n) for n in names}, nets=nets)


def run(setup):
    j = X.Job(X.normalize(setup))
    j.run(persist=False)
    if j.status != "done":
        raise SystemExit(f"{setup['alg']}: {j.status} {j.error}")
    return j


def main():
    tr = X.traces()
    report, timing, bad = {"n_per_cell": K, "tol_deg": MATCH_TOL_DEG, "algorithms": {}}, {}, 0
    before = state()
    if SENS_ONLY:                         # part 1 as the last full run left it
        last = json.loads((X.OUT / "parity.json").read_text(encoding="utf-8"))
        report.update({k: last[k] for k in ("n_per_cell", "tol_deg", "algorithms")})
        timing = json.loads(X.TIMING.read_text(encoding="utf-8"))
        bad = sum(a["mismatches"] for a in report["algorithms"].values())
    elif ONLY:                            # part 1 for ONLY; the other algorithms' rows as the last full run left them
        last = json.loads((X.OUT / "parity.json").read_text(encoding="utf-8"))
        assert last["n_per_cell"] == K, f"the kept rows used {last['n_per_cell']} scenes per cell, not {K}"
        report["algorithms"] = {k: v for k, v in last["algorithms"].items() if k not in ONLY}
        timing = {k: v for k, v in json.loads(X.TIMING.read_text(encoding="utf-8")).items() if k not in ONLY}
        bad = sum(a["mismatches"] for a in report["algorithms"].values())
    for alg, a in ({} if SENS_ONLY else {k: v for k, v in X.ALGOS.items() if not ONLY or k in ONLY}).items():
        t0 = time.time()
        j = run(dict(alg=alg, cells=X.CELLS, first=1, n=K))
        worst, n_bad, ts, tw = 0.0, 0, {"pair": [], "single": []}, {"pair": [], "single": []}
        for cell, recs in j.records.items():
            stored = X.stored_est(alg, cell)
            for r in recs:
                s = np.sort(stored[r["i"] - 1][np.isfinite(stored[r["i"] - 1])])
                e = np.asarray(r["est"], float)
                d = float(np.max(np.abs(e - s))) if len(e) == len(s) and len(e) else (0.0 if len(e) == len(s) else np.inf)
                worst = max(worst, d)
                if d > MATCH_TOL_DEG:
                    n_bad += 1
                    print(f"  MISMATCH {alg} {cell} scene {r['i']}: run {e.tolist()} stored {s.tolist()}", flush=True)
                ts["single" if cell.startswith("single|") else "pair"].append(r["t"])
                tw["single" if cell.startswith("single|") else "pair"].append(r["wall"])
        # the estimator's own time per scene (the candidates' cost column), and a scene's full time in a run
        # (drawing it, estimating, scoring: the run-time estimate before Run)
        timing[alg] = {k: round(float(np.mean(v)), 4) for k, v in ts.items()}
        timing[alg]["wall"] = {k: round(float(np.mean(v)), 4) for k, v in tw.items()}
        report["algorithms"][alg] = dict(max_diff_deg=worst, mismatches=n_bad, scenes=sum(map(len, j.records.values())),
                                         wall_s=round(time.time() - t0, 1), s_per_scene=timing[alg])
        bad += n_bad
        print(f"{a['name']:22s} max |run - stored| {worst:.2e} deg  mismatches {n_bad:3d}  "
              f"s/scene pair {timing[alg]['pair']:.3f} single {timing[alg]['single']:.3f}", flush=True)
    if state() != before:
        raise SystemExit("FAIL: a deployed run changed the bench's state")
    # 2. sensitivity and restoration
    base = {}
    sens = []
    for alg, p, rf, rp in SENSITIVITY:
        if ONLY and alg not in ONLY:
            continue
        if alg not in base:
            base[alg] = run(dict(alg=alg, cells=[SENS_CELL], first=1, n=SENS_N)).records[SENS_CELL]
        ref = (base[alg] if not p else
               run(dict(alg=alg, refine=rf, refine_params=rp, cells=[SENS_CELL], first=1, n=SENS_N)).records[SENS_CELL])
        j = run(dict(alg=alg, params=p, refine=rf, refine_params=rp, cells=[SENS_CELL], first=1, n=SENS_N))
        moved = sum(a_["est"] != b_["est"] for a_, b_ in zip(ref, j.records[SENS_CELL]))
        again = run(dict(alg=alg, cells=[SENS_CELL], first=1, n=SENS_N)).records[SENS_CELL]
        same = all(a_["est"] == b_["est"] for a_, b_ in zip(base[alg], again))
        ok = moved > 0 and same and state() == before
        bad += not ok
        sens.append(dict(alg=alg, params=p, refine=rf, refine_params=rp, moved=moved, of=SENS_N, restored=same, ok=ok))
        print(f"sensitivity {alg:8s} {json.dumps(p or {}):45s} refine {rf}: {moved}/{SENS_N} scenes moved; "
              f"deployed rerun identical {same} -> {'ok' if ok else 'FAIL'}", flush=True)
    report["sensitivity"] = sens
    report["pass"] = bad == 0
    # 3. drawing one scene: a run from scene `first` draws the first - 1 scenes before it too (the cell's generator is
    # sequential), so the page's run-time estimate adds (first - 1) x this, per cell and per run it computes
    gen = {"pair": [], "single": []}
    for cell in X.CELLS:
        t0 = time.time()
        for _ in X.scenes(cell, 1, GEN_N):
            pass
        gen["single" if cell.startswith("single|") else "pair"].append((time.time() - t0) / GEN_N)
    timing["scene_gen"] = {k: round(float(np.mean(v)), 5) for k, v in gen.items()}
    print(f"drawing a scene: pair {timing['scene_gen']['pair']:.4f} s, single {timing['scene_gen']['single']:.4f} s",
          flush=True)
    X.OUT.mkdir(parents=True, exist_ok=True)
    X.TIMING.write_text(json.dumps(timing, indent=1), encoding="utf-8")
    (X.OUT / "parity.json").write_text(json.dumps(X.clean(report), indent=1), encoding="utf-8")
    print("PARITY " + ("PASS" if bad == 0 else f"FAIL ({bad})"), flush=True)
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
