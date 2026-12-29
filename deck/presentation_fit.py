"""Data for block 3 of DOA_AI_Presentation (Task 82, 2026-12-29): which final fit suits which first estimate?

fit   the plain ML refine started from the own angles of DoAFormer and DoAFormer-Lite, on every test cell. The bench holds
      only their MAP fit. Check: MUSIC's own angles go through the same call and must give the bench's stored MUSIC row.
hard  the clean pair scene where even the best method has the largest error (GOSPA), with every method's angles and the
      power that the truth and the joint search's pair leave unexplained.

python deck/presentation_fit.py            all jobs, one process per training -> test set and one for the hard scene
Writes data/simulations/results/presentation_fit_<job>.json (about two minutes, CPU).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
JOBS = ("0", "1", "2", "hard")

if __name__ == "__main__" and len(sys.argv) == 1:
    jobs = [subprocess.Popen([sys.executable, __file__, j]) for j in JOBS]
    raise SystemExit(max(j.wait() for j in jobs))
job = sys.argv[1]
sys.argv = sys.argv[:1]
sys.path[:0] = [str(REPO), str(REPO / "deck")]
os.environ["EVAL150_FITTING"] = "1"
import numpy as np
import eval_150 as E
from doa_scenes import gospa_sets

RES = REPO / "data/simulations/results"
SCENS, COLS = ("single", "reuse15", "reuse25", "multipath15", "multipath25"), ("Synth→Synth", "Synth→Sim", "Sim→Sim")
TR, OWN = np.load(RES / "eval_150_traces.npz", allow_pickle=True), np.load(RES / "presentation_own.npz", allow_pickle=True)
CELLS = json.loads((RES / "eval_150.json").read_text(encoding="utf-8"))["cells"]
key = lambda s, c, m: f"{s}__{c.replace('→', '-to-')}____est__{m}"
rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
fin = lambda v: np.asarray(v, float)[np.isfinite(v)]

if job == "hard":
    rows = [m for m in ("ML (beamscan)", "ML-2D (joint)", "ML-AP (alt. proj.)", "MUSIC (classical)", "MFOCUSS", "MFOCUSS tuned", "IAA", "DU-MFOCUSS", "SubspaceNet-MUSIC",
                        "DoAFormer", "DoAFormer-Lite")]
    best = (-1, None, None)
    for s in SCENS[1:]:
        az = TR[f"{s}__Synth-to-Synth____az"]
        g = np.array([[gospa_sets(fin(e), t) for e, t in zip(TR[key(s, COLS[0], m)], az)] for m in rows]).min(0)
        i = int(np.argmax(g))
        if g[i] > best[0]:
            best = (float(g[i]), s, i)
    g, s, i = best
    gt, x, _ = next(q for k, q in enumerate(E.cell_scenes(s, COLS[0])) if k == i)
    assert np.allclose(np.sort(gt), np.sort(TR[f"{s}__Synth-to-Synth____az"][i]))
    R = x @ x.conj().T / x.shape[1]

    def left(th):
        A = np.stack([E.steer(float(t)) for t in th], 1)
        return 100 * np.trace((np.eye(len(R)) - A @ np.linalg.pinv(A)) @ R).real / np.trace(R).real
    est = {m: sorted(fin(TR[key(s, COLS[0], m)][i]).tolist()) for m in rows}
    out = dict(scen=s, index=i, best_gospa=g, truth=sorted(map(float, gt)), snr_db=float(TR[f"{s}__Synth-to-Synth____snr"][i]), est=est,
               gospa={m: float(gospa_sets(np.array(v), gt)) for m, v in est.items()}, left_truth=left(gt), left_ml2d=left(est["ML-2D (joint)"]))
else:
    c, out = COLS[int(job)], {}
    for s in SCENS:
        src = {"MUSIC (Hof raw)": TR, "DoAFormer (raw)": TR, "DoAFormer-Lite (raw)": OWN}
        raw = {m: f[key(s, c, m)] for m, f in src.items()}
        g = {m: [] for m in raw}
        for i, (gt, x, _) in enumerate(E.cell_scenes(s, c)):
            for m in raw:
                g[m].append(gospa_sets(E.ml_refine_count(x, fin(raw[m][i]), len(gt)), gt))
        assert abs(rms(g["MUSIC (Hof raw)"]) - CELLS[f"{s}|{c}|MUSIC (classical)"][4]) < 0.006, (s, c, rms(g["MUSIC (Hof raw)"]))
        out |= {f"{s}|{c}|{m}": rms(v) for m, v in g.items()}
        print(s, c, {m: round(rms(v), 2) for m, v in g.items()}, flush=True)
(RES / f"presentation_fit_{job}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("done", job, out if job == "hard" else "", flush=True)
