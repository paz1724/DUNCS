"""Backfill MAP into eval_150.json from the stored per-source traces.

eval_150.py now computes MAP as it scores, but a full 400-seed rerun costs ~50 minutes and the
traces already hold every per-source error the metric needs. This recomputes MAP from them, so
the tables can carry it immediately; the next real run produces it directly and this becomes
unnecessary.

Verifies against the stored RMS_all before writing, so a mismatched npz cannot be backfilled
into the table silently.
"""
import json
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, r"C:/GitHub/DUNCS")
from deck.doa_scenes import mean_angle_precision, MAP_BUDGET_DEG

RES = Path(r"C:/GitHub/DUNCS/data/simulations/results")
JSON, NPZ = RES / "eval_150.json", RES / "eval_150_traces.npz"
COLS = {"Synth\u2192Synth": "Synth-to-Synth", "Synth\u2192Sim": "Synth-to-Sim", "Sim\u2192Sim": "Sim-to-Sim"}


def main():
    d = json.loads(JSON.read_text(encoding="utf-8"))
    z = np.load(NPZ, allow_pickle=False)
    done = skipped = bad = 0
    for sc in d["scenarios"]:
        for col in d["columns"]:
            for m in [k.split("|")[-1] for k in d["cells"] if k.startswith(f"{sc}|{col}|")]:
                if m == "CRLB":
                    continue
                key = f"{sc}__{COLS[col]}__{m}"
                cell = d["cells"][f"{sc}|{col}|{m}"]
                if key not in z.files:
                    skipped += 1
                    continue
                e = np.asarray(z[key], float)
                # guard: the traces must be the same run the table was written from
                rms_all = float(np.sqrt(np.mean(np.clip(e, 0, 90) ** 2)))
                if abs(rms_all - cell[2]) > 0.05:
                    print(f"  MISMATCH {key}: traces {rms_all:.2f} vs table {cell[2]:.2f} -- not backfilled")
                    bad += 1
                    continue
                d["cells"][f"{sc}|{col}|{m}"] = cell[:3] + [round(100 * mean_angle_precision(e), 1)]
                done += 1
    if bad:
        raise SystemExit(f"{bad} cells disagreed with the traces; nothing written")
    d["meta"]["map_budget_deg"] = MAP_BUDGET_DEG
    JSON.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"MAP backfilled into {done} cells ({skipped} had no trace), budget {MAP_BUDGET_DEG} deg")


if __name__ == "__main__":
    main()
