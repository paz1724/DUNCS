"""Generator-shift cells: the bench's scenes with the generator's two fixed values moved (2026-12-02, design D2, the
user: "implement all").

The learned models train on the bench's own generator: a coherent pair always at rho = RHO_PARTIAL (0.9), the SNR
always in SNR_DB_RANGE (6-30 dB). deck/ml2d_learned_check.py's shift test (2026-11-29, old generator) found that the
networks lean on both values. These cells measure it on the fixed generator. Each replays a bench cell's own scene
stream (eval_150.cell_scenes) with one value moved, so every other draw stays the bench cell's:
  multipath >= 15 / >= 25 at rho = SHIFT_RHOS (instead of 0.9);
  reuse >= 25 with the SNR drawn from SHIFT_SNR_DB (instead of 6-30 dB).
All in the Synth->Synth column (SHIFT_COL), the one where the generator is the whole story. They are not part of the
bench's ranking.

Two modes:
  python deck/shift_cells.py [N]
      every bench row on the shift cells -> data/simulations/results/shift_cells.json (+ _scenes.npz: per-scene GOSPA)
  python deck/shift_cells.py [N] --suffix _wide
      the networks only (DoAFormer, DoAFormer-Lite, SubspaceNet-MUSIC), the deployed checkpoints against those saved
      with the suffix (deck/retrain_150.py --wide), on the 15 bench cells and the shift cells
      -> data/simulations/results/shift_cells_nets_wide.json, with the adoption rule's verdict per network:
      no bench cell trails the deployed one, and on the shift cells none trails and their mean ratio is below 1.
Both compare by the bench's paired bootstrap of RMS GOSPA (build_deck._pair_word's draws and interval).
"""
import sys, os, json, time
N = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 400
SUFFIX = sys.argv[sys.argv.index("--suffix") + 1] if "--suffix" in sys.argv else None
sys.argv = [sys.argv[0], str(N)]                                # eval_150 parses N (and --tag) at import
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
import torch
import deck.eval_150 as E
from deck.doa_scenes import gospa_sets, score_scene, SNR_DB_RANGE

RES = "data/simulations/results"
SHIFT_COL = E.COLUMNS[0][0]                  # Synth->Synth
SHIFT_RHOS = (0.5, 0.99)                     # a coherent pair's rho, either side of the training value 0.9
SHIFT_SNR_DB = (30.0, 40.0)                  # the SNR range of the SNR cell: from the training ceiling to 10 dB above
SHIFT_SNR_SCEN = "reuse25"                   # as the 11-29 shift test (ML-2D 1.05 vs DoAFormer 2.84 deg there)
SHIFT = {**{f"{s}|rho {r:g}": (s, r, None) for s in ("multipath15", "multipath25") for r in SHIFT_RHOS},
         f"{SHIFT_SNR_SCEN}|SNR {SHIFT_SNR_DB[0]:g}-{SHIFT_SNR_DB[1]:g} dB": (SHIFT_SNR_SCEN, None, SHIFT_SNR_DB)}
NETS = {"DoAFormer": ("dfm", "DoAFormerLite", E.DFMAP, "doaformermap"),        # since 2026-12-07
        "DoAFormer-Lite": ("lite", "DoAFormerLite", {}, "doaformerlite"),
        "SubspaceNet-MUSIC": ("mus", "SubspaceNet", E.MUP, "music")}
REFS = ("ML-2D (joint)", "ML (beamscan)")    # the classical references each network is compared with
BOOT, BOOT_SEED, BOOT_CI = 2000, 0, (2.5, 97.5)   # the deck's paired bootstrap (build_deck._pair_word)
MAX_SHIFT_MEAN_RATIO = 1.0                   # adoption: the shift cells' mean GOSPA ratio (new / deployed) below this


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def word(a, b):
    """'beats', 'trails' or 'ties': per-scene GOSPA a against b on the same scenes, paired bootstrap of the RMS."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(a), (BOOT, len(a)))
    lo, hi = np.percentile(np.sqrt(np.mean(a[idx] ** 2, axis=1)) - np.sqrt(np.mean(b[idx] ** 2, axis=1)), BOOT_CI)
    return "beats" if hi < 0 else ("trails" if lo > 0 else "ties")


def scenes(cell):
    scen, rho, snr = SHIFT[cell]
    return scen, E.cell_scenes(scen, SHIFT_COL, rho=rho, snr_range=snr)


def all_rows():
    """Every bench row on the shift cells, with the deployed models."""
    out = {"meta": {"N": N, "column": SHIFT_COL, "rho_train": E.RHO_PARTIAL, "snr_train_db": list(SNR_DB_RANGE),
                    "cells": {k: dict(scen=v[0], rho=v[1], snr_db=v[2]) for k, v in SHIFT.items()},
                    "cell_layout": ["rms_detected", "md_pct", "gospa"], "boot": [BOOT, BOOT_SEED, list(BOOT_CI)]},
           "cells": {}, "words": {}, "bench": {}}
    npz = {}
    for cell in SHIFT:
        t0 = time.time()
        scen, it = scenes(cell)
        M = E.SCEN[scen][0]
        g = {k: [] for k in E.METHODS}; acc = {k: ([], 0, 0) for k in E.METHODS}; crb = []
        for gt, x, snr_db in it:
            c_ = E.crb_scene(x, gt, M)
            if np.all(np.isfinite(c_)):
                crb.append(float(np.sqrt(np.mean(c_ ** 2))))
            est = E.estimate(x, M, "synth")
            for k in E.METHODS:
                e, miss, ng, _ = score_scene(est[k], gt)
                a, b, c = acc[k]; acc[k] = (a + list(e), b + miss, c + ng)
                g[k].append(float(gospa_sets(est[k], gt)))
        out["cells"][cell] = {k: [round(rms(acc[k][0]), 2) if acc[k][0] else None,
                                  round(100 * acc[k][1] / max(acc[k][2], 1)), round(rms(g[k]), 2)] for k in E.METHODS}
        out["cells"][cell]["CRLB"] = [round(rms(crb), 2), None, round(float(np.median(crb)), 2)]
        out["words"][cell] = {f"{n} vs {r}": word(g[n], g[r]) for n in NETS for r in REFS}
        bench = json.load(open(f"{RES}/eval_150.json", encoding="utf-8"))["cells"]
        out["bench"][cell] = {k: bench[f"{scen}|{SHIFT_COL}|{k}"][4] for k in E.METHODS if f"{scen}|{SHIFT_COL}|{k}" in bench}
        for k in E.METHODS:
            npz[f"{cell}|{k}".replace("|", "__").replace(" ", "_")] = np.array(g[k])
        print(f"{cell:28s} " + "  ".join(f"{k.split(' ')[0][:10]}={out['cells'][cell][k][2]:.2f}"
                                         for k in ("ML-2D (joint)", "MFOCUSS", "DU-MFOCUSS", *NETS))
              + f"  ({time.time() - t0:.0f} s)", flush=True)
    json.dump(out, open(f"{RES}/shift_cells.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    np.savez_compressed(f"{RES}/shift_cells_scenes.npz", **npz)
    print(f"SAVED {RES}/shift_cells.json")


def nets_only(suffix):
    """The deployed networks against the suffix checkpoints, on the bench cells and the shift cells."""
    new = {dom: {n: E.build(mt, pr, f"{stem}_150MHz_{dom}{suffix}.pt") for n, (_, mt, pr, stem) in NETS.items()}
           for dom in ("synth", "datasim")}
    cells = [(f"{s}|{c}", s, E.cell_scenes(s, c), dom) for s in E.SCEN for c, dom, _ in E.COLUMNS]
    cells += [(f"shift: {k}", *scenes(k), "synth") for k in SHIFT]
    out = {"meta": {"N": N, "suffix": suffix, "boot": [BOOT, BOOT_SEED, list(BOOT_CI)],
                    "rule": "adopt iff no bench cell trails the deployed network, and on the shift cells none trails "
                            f"and their mean ratio (new / deployed) is below {MAX_SHIFT_MEAN_RATIO:g}"},
           "cells": {}, "verdict": {}}
    for name, scen, it, dom in cells:
        t0 = time.time()
        M = E.SCEN[scen][0]
        g = {(n, v): [] for n in NETS for v in ("deployed", "new")}
        with torch.no_grad():
            for gt, x, _ in it:
                for n, (key, *_r) in NETS.items():
                    g[(n, "deployed")].append(float(gospa_sets(E.md_(E.LEARNED[dom][key], x, M), gt)))
                    g[(n, "new")].append(float(gospa_sets(E.md_(new[dom][n], x, M), gt)))
        out["cells"][name] = {n: dict(deployed=round(rms(g[(n, "deployed")]), 3), new=round(rms(g[(n, "new")]), 3),
                                      ratio=round(rms(g[(n, "new")]) / max(rms(g[(n, "deployed")]), 1e-12), 4),
                                      word=word(g[(n, "new")], g[(n, "deployed")])) for n in NETS}
        print(f"{name:40s} " + "  ".join(f"{n[:12]} {v['deployed']:.2f}->{v['new']:.2f} {v['word']}"
                                         for n, v in out["cells"][name].items()) + f"  ({time.time() - t0:.0f} s)",
              flush=True)
    for n in NETS:
        bench = {k: v[n] for k, v in out["cells"].items() if not k.startswith("shift: ")}
        shift = {k: v[n] for k, v in out["cells"].items() if k.startswith("shift: ")}
        trails_bench = [k for k, v in bench.items() if v["word"] == "trails"]
        trails_shift = [k for k, v in shift.items() if v["word"] == "trails"]
        mean_shift = float(np.mean([v["ratio"] for v in shift.values()]))
        out["verdict"][n] = dict(adopt=not trails_bench and not trails_shift and mean_shift < MAX_SHIFT_MEAN_RATIO,
                                 trails_bench=trails_bench, trails_shift=trails_shift,
                                 beats_bench=[k for k, v in bench.items() if v["word"] == "beats"],
                                 beats_shift=[k for k, v in shift.items() if v["word"] == "beats"],
                                 mean_ratio_bench=float(np.mean([v["ratio"] for v in bench.values()])),
                                 mean_ratio_shift=mean_shift)
        print(n, out["verdict"][n], flush=True)
    path = f"{RES}/shift_cells_nets{suffix}.json"
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"SAVED {path}")


if __name__ == "__main__":
    nets_only(SUFFIX) if SUFFIX else all_rows()
