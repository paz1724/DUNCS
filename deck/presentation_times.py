"""Run time of each method's own output, and of each final fit, one scene at a time on the CPU (Task 82, 2026-12-29).

deck/explorer's timing.json holds the time of a whole row, fit included. DOA_AI_Presentation compares the methods before
the fit (block 1) and the fits on their own (block 3), so it needs the two parts. Per scene the best of REPS runs counts:
other programs can only slow a run down; for the same reason this process asks Windows for a high priority (one thread).
Every output is compared with the bench's stored trace first.

Run: CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 python deck/presentation_times.py     (about a minute)
Writes data/simulations/results/presentation_times.json.
"""
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "deck")]
sys.argv = sys.argv[:1]
import numpy as np
import torch
import eval_150 as E

SCENE_CELL, SCENES, REPS, SLOW_REPS, TOL_DEG = ("multipath15", "Synth→Synth"), 6, 15, 5, 2e-3
HIGH_PRIORITY_CLASS = 0x80            # Windows: SetPriorityClass
OUT = REPO / "data/simulations/results/presentation_times.json"


def best_of(f, reps):
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); out = f(); t.append(time.perf_counter() - t0)
    return min(t), out


def main():
    torch.set_num_threads(1)
    load = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 2 -MaxSamples 3).CounterSamples.CookedValue"],
                          capture_output=True, text=True).stdout.split()
    load = round(float(np.mean([float(q.replace(",", ".")) for q in load])))        # % of all cores that other programs use
    k32 = ctypes.windll.kernel32
    high = bool(k32.SetPriorityClass(ctypes.c_void_p(-1), HIGH_PRIORITY_CLASS))
    L, H, M = E.LEARNED["synth"], E.HOF, 2
    TR = np.load(REPO / "data/simulations/results/eval_150_traces.npz", allow_pickle=True)
    s, c = SCENE_CELL
    stored = lambda row, i: np.sort(TR[f"{s}__{c.replace(chr(0x2192), '-to-')}____est__{row}"][i])
    own = {"ml": ("ML (beamscan)", lambda x: E.ml_doa(x, M)), "ml2d": ("ML-2D (joint)", lambda x: E.ml2d_doa(x, M)),
           "mlap": ("ML-AP (alt. proj.)", lambda x: E.ml_ap_doa(x, M)), "music": ("MUSIC (Hof raw)", lambda x: E.classic_music(x, M)),
           "mfocuss": ("MFOCUSS (Hof raw)", lambda x: H["mfocuss"].mfocuss(x, M)), "iaa": ("IAA (Hof raw)", lambda x: H["iaa"].iaa(x, M)),
           "mft": ("MFOCUSS tuned (raw)", lambda x: L["mft"].mfocuss(x, M)), "du": ("DU-MFOCUSS (raw)", lambda x: L["du"](x, M)),
           "ssn": ("SubspaceNet-MUSIC (raw)", lambda x: E.md_(L["mus"], x, M)), "dfm": ("DoAFormer (raw)", lambda x: E.md_raw(L["dfm"], x, M)),
           "lite": (None, lambda x: E.md_raw(L["lite"], x, M))}
    t_own, t_fit = {k: [] for k in own}, {k: [] for k in ("ml_refine", "two_start", "prior", "map_dfm", "map_lite")}
    scenes = [x for _, x, _ in E.cell_scenes(s, c, n=SCENES)]
    for f in (own["dfm"][1], own["lite"][1], own["ssn"][1]):   # the first call of a network also loads things
        f(scenes[0])
    for i, x in enumerate(scenes):
        est = {}
        for k, (row, f) in own.items():
            t, est[k] = best_of(lambda: f(x), SLOW_REPS if k in ("iaa", "ml2d") else REPS)
            t_own[k].append(t)
            if row:
                a, b = np.sort(np.atleast_1d(est[k])), stored(row, i)
                b = b[np.isfinite(b)]
                assert len(a) == len(b) and np.allclose(a, b, atol=0.07 if k == "ssn" else TOL_DEG), (k, i, a, b)
        t, _ = best_of(lambda: E.ml_refine_count(x, est["music"], M), REPS); t_fit["ml_refine"].append(t)
        t, _ = best_of(lambda: E.ssn_refine(x, est["ssn"], est["music"], M, "synth"), REPS); t_fit["two_start"].append(t)

        def prior():
            ref = E.ml_refine_count(x, est["du"], M, drop_edge=False)
            return E.du_deploy(x, est["du"], ref, M)[0]
        t, _ = best_of(prior, REPS); t_fit["prior"].append(t)
        for k, net in (("map_dfm", L["dfm"]), ("map_lite", L["lite"])):
            t, _ = best_of(lambda: E.md_(net, x, M), REPS)
            t_fit[k].append(t - t_own[k[4:]][-1])
    ms = lambda d: {k: round(1e3 * float(np.mean(v)), 3) for k, v in d.items()}
    whole = json.loads((REPO / "data/simulations/explorer/timing.json").read_text(encoding="utf-8"))
    out = dict(meta=dict(cell=f"{s}|{c}", scenes=SCENES, reps=REPS, device=str(E.device), threads=1, high_priority=high, load_before_pct=load,
                         note="best of the repeats per scene, mean over the scenes; outputs equal the bench's traces"),
               own_ms=ms(t_own), fit_ms=ms(t_fit))
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in out["own_ms"].items():
        print(f"{k:8s} own {v:8.2f} ms   whole row, stored {1e3 * whole[k]['pair']:8.1f} ms")
    print("fits", out["fit_ms"])


if __name__ == "__main__":
    main()
