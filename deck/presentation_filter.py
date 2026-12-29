"""Why MUSIC drops weak peaks although the number of sources is known (Task 82, 2026-12-29).

MUSIC with and without its weak-peak rule, on the four clean pair cells of the bench: GOSPA of its own angles and after the
ML refine, and the share of scenes with fewer than two angles. With the rule it must equal the bench's stored rows.

Run one cell:  python deck/presentation_filter.py reuse15      all four in parallel: python deck/presentation_filter.py
Writes data/simulations/results/presentation_filter_<cell>.json (about a minute per cell on the CPU).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CELLS, COL = ("reuse15", "reuse25", "multipath15", "multipath25"), "Synth→Synth"

if __name__ == "__main__" and len(sys.argv) == 1:
    jobs = [subprocess.Popen([sys.executable, __file__, c]) for c in CELLS]
    raise SystemExit(max(j.wait() for j in jobs))
cell = sys.argv[1]
sys.argv = sys.argv[:1]
sys.path[:0] = [str(REPO), str(REPO / "deck")]
os.environ["EVAL150_FITTING"] = "1"
import numpy as np
import eval_150 as E
from doa_scenes import gospa_sets
from src.methods_pack.hof_doa import HofDOA

rules = {"with": HofDOA(E.HOF_PHASOR, E.HOF_AZ, 70), "without": HofDOA(E.HOF_PHASOR, E.HOF_AZ, 70, power_ratio_min_max_th=-1e9)}
got = {k: dict(own=[], refined=[], short=0) for k in rules}
for gt, x, _ in E.cell_scenes(cell, COL):
    for k, h in rules.items():
        e = h.music(x, 2)
        got[k]["own"].append(gospa_sets(e, gt)); got[k]["refined"].append(gospa_sets(E.ml_refine_count(x, e, 2), gt))
        got[k]["short"] += len(e) < 2
rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
out = {k: dict(own=rms(v["own"]), refined=rms(v["refined"]), short_pct=100 * v["short"] / len(v["own"])) for k, v in got.items()}
st = json.loads((REPO / "data/simulations/results/eval_150.json").read_text(encoding="utf-8"))["cells"]
for k, row in (("own", "MUSIC (Hof raw)"), ("refined", "MUSIC (classical)")):
    assert abs(out["with"][k] - st[f"{cell}|{COL}|{row}"][4]) < 0.006, (cell, k, out["with"][k], st[f"{cell}|{COL}|{row}"][4])
(REPO / f"data/simulations/results/presentation_filter_{cell}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(cell, {k: {q: round(w, 2) for q, w in v.items()} for k, v in out.items()}, flush=True)
