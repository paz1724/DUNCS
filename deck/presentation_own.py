"""The own output (before the final fit) of DoAFormer-Lite and DoA-Swin on the bench scenes (Task 82, 2026-12-29).

The bench stores a '(raw)' row for every method but these two; only their GOSPA before the fit is stored. The performance
slides of DOA_AI_Presentation also need RMS, MAP, missed sources and the angles. Same scenes, same scoring functions as
eval_150; the GOSPA of every cell must equal the stored one (interview_lite_ablate.json, swincaps_pilot_bench.json).

Run: CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 python deck/presentation_own.py     (about a minute)
Writes data/simulations/results/presentation_own.npz: est, errors, and cells = [RMS, MD %, RMS of all, MAP %, GOSPA].
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "deck")]
sys.argv = sys.argv[:1]
import numpy as np
import torch
import eval_150 as E
import doa_scenes as S

RES, TOL = REPO / "data/simulations/results", 0.006      # stored values are rounded or from single-scene runs
ROWS = {"DoAFormer-Lite (raw)": lambda dom: E.LEARNED[dom]["lite"], "DoA-Swin (raw)": lambda dom: SWIN[dom]}
SWIN = {dom: E.build("DoASwin", {}, f"doaswin_150MHz_{dom}.pt") for dom in E.LEARNED}


def main():
    torch.set_num_threads(2)
    lite = json.loads((RES / "interview_lite_ablate.json").read_text(encoding="utf-8"))["cells"]
    swin = json.loads((RES / "swincaps_pilot_bench.json").read_text(encoding="utf-8"))["cells"]
    TR = np.load(RES / "eval_150_traces.npz", allow_pickle=True)
    want = {"DoAFormer-Lite (raw)": lambda c: lite[c]["mu"], "DoA-Swin (raw)": lambda c: swin[c]["DoA-Swin net only"]}
    out = {}
    for scen, (M, *_) in E.SCEN.items():
        for col, dom, _ in E.COLUMNS:
            sc = list(E.cell_scenes(scen, col))
            ck = f"{scen}__{col.replace(chr(0x2192), '-to-')}"
            assert np.allclose([s[2] for s in sc], TR[f"{ck}____snr"]), ck
            X = torch.tensor(np.stack([s[1] for s in sc]), dtype=torch.complex128, device=E.device)
            for row, net in ROWS.items():
                m = net(dom); m.eval(); m.use_map = False
                with torch.no_grad():
                    est = np.sort(np.rad2deg(m(X, M)[0].cpu().numpy()).reshape(len(sc), M), 1)
                m.use_map = True
                e, eall, miss, maps, gos = [], [], 0, [], []
                for a, (gt, _, _) in zip(est, sc):
                    d, k, _, al = S.score_scene(a, gt)
                    e += d; eall.append(np.clip(al, 0, 90)); miss += k
                    maps.append(S.mean_angle_precision(al)); gos.append(S.gospa_sets(a, gt))
                rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
                cell = [rms(e), 100 * miss / (M * len(sc)), rms(eall), 100 * float(np.mean(maps)), rms(gos)]
                assert abs(cell[4] - want[row](f"{scen}|{col}")) < TOL, (ck, row, cell[4], want[row](f"{scen}|{col}"))
                out[f"{ck}____est__{row}"], out[f"{ck}__{row}"], out[f"cell|{scen}|{col}|{row}"] = est, np.array(eall), np.array(cell)
            print(ck, {r: np.round(out[f"cell|{scen}|{col}|{r}"], 2).tolist() for r in ROWS}, flush=True)
    np.savez_compressed(RES / "presentation_own.npz", **out)


if __name__ == "__main__":
    main()
