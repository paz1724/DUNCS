"""The CRLB per SNR bin for the interview deck's SNR trade-off slide (Task 75, 2026-12-26).

The bench stores one CRLB number per cell: the RMS over its scenes of each scene's CRB (eval_150.crb_scene). The SNR
slide needs it per SNR bin, so this replays every two-source cell's scenes with the bench's own generator
(eval_150.cell_scenes), checks each one against the stored trace (angles and SNR), recomputes the scene's CRB with the
bench's own function, and checks that the cell's RMS reproduces the stored CRLB row. No method runs here.

    python deck/interview_crb_bins.py   -> data/simulations/results/interview_crb_bins.json   (about a minute, CPU)
"""
import sys, json
from pathlib import Path
REPO = Path(r"C:/GitHub/DUNCS")
for _p in (str(REPO), str(REPO / "deck")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.argv = sys.argv[:1]                         # eval_150 parses the command line when imported
import numpy as np
import eval_150 as E
import doa_scenes as S

OUT = REPO / "data/simulations/results/interview_crb_bins.json"
TRACES = REPO / "data/simulations/results/eval_150_traces.npz"
CELLS = REPO / "data/simulations/results/eval_150.json"
COLS = ["Synth→Synth", "Sim→Sim"]               # the two test sets: clean, and with reflections
N_BINS = 4                                      # equal-width SNR bins over the drawn range, as the impl deck's SNR chart
CELL_TOL = 0.005                                # the stored CRLB row is rounded to 0.01 deg


def main():
    tr = np.load(TRACES, allow_pickle=True)
    cells = json.loads(CELLS.read_text(encoding="utf-8"))["cells"]
    edges = np.linspace(*S.SNR_DB_RANGE, N_BINS + 1)
    out = {"meta": {"edges_db": edges.tolist(), "cols": COLS, "unit": "deg, per-source CRB RMS over the bin's scenes",
                    "source": "eval_150.cell_scenes + eval_150.crb_scene, checked against eval_150_traces.npz"},
           "cells": {}}
    for scen, (M, *_) in E.SCEN.items():
        if M < 2:
            continue
        for col in COLS:
            ck = col.replace("→", "-to-")
            snr_st, az_st = tr[f"{scen}__{ck}____snr"], tr[f"{scen}__{ck}____az"]
            crb, snr = [], []
            for i, (gt, x, snr_db) in enumerate(E.cell_scenes(scen, col)):
                assert snr_db == snr_st[i] and np.array_equal(np.asarray(gt, float), np.asarray(az_st[i], float)), \
                    f"{scen}|{col} scene {i + 1} is not the stored scene"
                c_ = E.crb_scene(x, gt, M)
                crb.append(float(np.sqrt(np.mean(c_ ** 2))) if np.all(np.isfinite(c_)) else np.nan)
                snr.append(float(snr_db))
            crb, snr = np.array(crb), np.array(snr)
            ok = np.isfinite(crb)
            cell = float(np.sqrt(np.mean(crb[ok] ** 2)))
            stored = cells[f"{scen}|{col}|CRLB"][0]
            assert abs(cell - stored) <= CELL_TOL, f"{scen}|{col}: CRLB {cell:.3f} vs stored {stored}"
            b = np.clip(np.digitize(snr, edges) - 1, 0, N_BINS - 1)
            out["cells"][f"{scen}|{col}"] = {
                "crb_rms": [float(np.sqrt(np.mean(crb[ok & (b == k)] ** 2))) for k in range(N_BINS)],
                "n": [int(np.sum(ok & (b == k))) for k in range(N_BINS)], "cell": cell, "stored": stored}
            print(f"{scen}|{col}: cell {cell:.3f} (stored {stored}); per bin "
                  + ", ".join(f"{v:.2f}" for v in out["cells"][f"{scen}|{col}"]["crb_rms"]), flush=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()
