"""Source-count accuracy of the built-in estimators, on exactly the eval_150 scenes.

SubspaceNet-MUSIC and DoAFormer each carry a learned count head (forward(x, None) uses it). The
classical MDL test on the raw sample covariance is scored beside them as the reference: with
N = 5 sensors and T = 8 snapshots it is the reason SubspaceNet needed a learned head at all.
Writes data/simulations/results/count_150.json for the deck.

Usage:  python deck/eval_count.py [n_scenes]
"""
import sys, os, json
import numpy as np, torch

N_SCENES = int(sys.argv[1]) if len(sys.argv) > 1 else 400
OUT = r"C:/GitHub/DUNCS/data/simulations/results/count_150.json"

# The scenes come from eval_150.cell_scenes(), the evaluation's own stream, so they are exactly
# the scenes the tables scored. (This used to exec the top of eval_150.py and redraw them by hand.)
sys.argv = ["eval_150.py", str(N_SCENES)]
sys.path.insert(0, r"C:/GitHub/DUNCS")
import deck.eval_150 as E


def mdl_count(x):
    """Wax-Kailath MDL on the sample-covariance eigenvalues, hypotheses 1..N-1."""
    Nn, Tn = x.shape
    ev = np.sort(np.linalg.eigvalsh(x @ x.conj().T / Tn))[::-1]
    score = []
    for m in range(1, Nn):
        tail = ev[m:]
        ll = Tn * (Nn - m) * (np.log(tail.mean()) - np.mean(np.log(tail)))
        score.append(ll + 0.5 * m * (2 * Nn - m) * np.log(Tn))
    return 1 + int(np.argmin(score))


out = {"meta": {"n_scenes": N_SCENES, "methods": ["SubspaceNet-MUSIC", "DoAFormer", "MDL (raw cov)"],
                "scenarios": list(E.SCEN), "columns": [c[0] for c in E.COLUMNS]},
       "cells": {}}
for scen, (M, *_) in E.SCEN.items():
    for cname, dom, _ in E.COLUMNS:
        X = np.stack([x for _, x, _ in E.cell_scenes(scen, cname, N_SCENES)])
        xb = torch.tensor(X, dtype=torch.complex128, device=E.device)
        L = E.LEARNED[dom]
        with torch.no_grad():
            est = {"SubspaceNet-MUSIC": L["mus"].estimate_source_number(xb).cpu().numpy(),
                   "DoAFormer": L["dfm"](xb, None)[1].long().cpu().numpy()}
        est["MDL (raw cov)"] = np.array([mdl_count(x) for x in X])
        cell = {k: round(100.0 * float(np.mean(v == M)), 1) for k, v in est.items()}
        out["cells"][f"{scen}|{cname}"] = {"M": M, **cell}
        print(f"{scen:12s} {cname:14s} M={M}  " + "  ".join(f"{k}={v:5.1f}%" for k, v in cell.items()), flush=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
print(f"wrote {OUT}")
