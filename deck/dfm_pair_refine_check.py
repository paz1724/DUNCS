"""DoAFormer's pair floor at high SNR, and whether the count-aware ML refinement removes it (2026-12-02; found by the
generator-shift cells, deck/shift_cells.py).

DoAFormer regresses its angles (no grid). Its own local ML refinement (local_ml_refine, the "DoAFormer + ML refine"
row) skips a source whose neighbour lies within refine_min_sep_deg (60 deg, above the ~50 deg Rayleigh limit), so on
the bench's pairs that row IS DoAFormer. At SNR 30-40 dB (shift cell reuse >= 25) DoAFormer stays ~2 deg off while
ML-2D and DoAFormer-Lite reach ~0.45 deg. This script runs DoAFormer's pair estimates through the count-aware ML
refinement the classical rows end in (eval_150.ml_refine_count) on that shift cell and on six bench pair cells, and
compares by the bench's paired bootstrap of RMS GOSPA (deck/shift_cells.word), each row against DoAFormer's own.

    python deck/dfm_pair_refine_check.py      -> data/simulations/results/dfm_pair_refine_check.json
"""
import sys, os, json
sys.argv = [sys.argv[0], "400"]                                # eval_150 parses N at import
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
import deck.eval_150 as E
import deck.shift_cells as S
from deck.doa_scenes import gospa_sets

OUT = "data/simulations/results/dfm_pair_refine_check.json"
BENCH_SCENS = ("reuse25", "multipath25", "multipath15")        # the bench's pair cells checked
BENCH_COLS = (E.COLUMNS[0], E.COLUMNS[2])                      # Synth->Synth and Sim->Sim
ROWS = ("DoAFormer", "DoAFormer + ML refine", "DoAFormer + count refine", "ML-2D", "Lite")


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def main():
    cells = [(f"shift: {k}", *S.scenes(k), "synth") for k in S.SHIFT if "SNR" in k]
    cells += [(f"{s}|{c}", s, E.cell_scenes(s, c), dom) for s in BENCH_SCENS for c, dom, _ in BENCH_COLS]
    out = {}
    for name, scen, it, dom in cells:
        M = E.SCEN[scen][0]
        g = {k: [] for k in ROWS}
        for gt, x, _ in it:
            d = E.md_(E.LEARNED[dom]["dfm"], x, M)
            g["DoAFormer"].append(gospa_sets(d, gt))
            g["DoAFormer + ML refine"].append(gospa_sets(E.ml_refine(x, d), gt))
            g["DoAFormer + count refine"].append(gospa_sets(E.ml_refine_count(x, d, M), gt))
            g["ML-2D"].append(gospa_sets(E.ml2d_doa(x, M), gt))
            g["Lite"].append(gospa_sets(E.md_(E.LEARNED[dom]["lite"], x, M), gt))
        out[name] = {k: dict(rms=round(rms(v), 3), word=S.word(v, g["DoAFormer"]) if k != "DoAFormer" else "")
                     for k, v in g.items()}
        print(name, {k: (v["rms"], v["word"]) for k, v in out[name].items()}, flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
