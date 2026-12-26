"""What each DoAFormer-Lite block buys, on the bench's own scenes (Task 75, 2026-12-26; inference only, no retraining).

The interview deck's "Helps with" lines for Lite's decoder, coherence weight and MAP readout need today's weights; the
stored journey (lite_journey.json, 2026-10-29) predates the 11-30 generator fix and the retrains. Every bench cell is
replayed with the bench's generator (eval_150.cell_scenes, checked against the stored traces) and the deployed network
(eval_150.LEARNED) is run four ways:
  deployed     the bench row, as eval_150 runs it (checked against the stored estimates);
  mu           the network's own angles, its MAP readout off (use_map False): what the readout adds;
  beta_inc     coherent pairs weighted like incoherent ones (beta_pair_coh := beta_pair_inc): what the coherence weight adds;
  sigma_const  every sigma replaced by the cell's median sigma: what the learned uncertainty adds.
Scores: per-scene GOSPA (doa_scenes.gospa_sets), RMS over the cell's scenes, as the bench.

    python deck/interview_lite_ablate.py   -> data/simulations/results/interview_lite_ablate.json   (CPU)
"""
import sys, json
from pathlib import Path
REPO = Path(r"C:/GitHub/DUNCS")
for _p in (str(REPO), str(REPO / "deck")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.argv = sys.argv[:1]                         # eval_150 parses the command line when imported
import numpy as np
import torch
import eval_150 as E
import doa_scenes as S

OUT = REPO / "data/simulations/results/interview_lite_ablate.json"
TRACES = REPO / "data/simulations/results/eval_150_traces.npz"
ROW = "DoAFormer-Lite"
VARIANTS = ("deployed", "mu", "beta_inc", "sigma_const")
CELL_TOL = 0.02                                 # deployed vs the stored row, cell GOSPA [deg]: CPU here, GPU on the bench


class ConstHead(torch.nn.Module):
    """Stands in for the sigma head: one pre-sigmoid value, so every source gets the same sigma."""
    def __init__(self, u):
        super().__init__()
        self.u = float(u)

    def forward(self, d):
        return torch.full((*d.shape[:-1], 1), self.u, dtype=d.dtype, device=d.device)


def logit_for(m, sig):
    """The sigma head's output that gives this sigma (the model's squashed-log map, inverted)."""
    lo, hi = float(m.log_sig_lo), float(m.log_sig_hi)
    u = min(max((np.log(sig) - lo) / (hi - lo), 1e-6), 1 - 1e-6)
    return float(np.log(u / (1 - u)))


def run(m, x, M, variant):
    if variant == "deployed":
        return E.md_(m, x, M)
    if variant == "mu":
        return E.md_raw(m, x, M)
    if variant == "beta_inc":
        old = m.map_beta_pair_coh.clone()
        m.map_beta_pair_coh.copy_(m.map_beta_pair_inc)
        try:
            return E.md_(m, x, M)
        finally:
            m.map_beta_pair_coh.copy_(old)
    raise ValueError(variant)


def main():
    tr = np.load(TRACES, allow_pickle=True)
    out = {"meta": {"row": ROW, "variants": list(VARIANTS), "score": "GOSPA per scene, RMS over the cell",
                    "source": "eval_150.cell_scenes + eval_150.LEARNED (deployed checkpoints), CPU"}, "cells": {}}
    with torch.no_grad():
        for scen, (M, *_) in E.SCEN.items():
            for col, dom, _ in E.COLUMNS:
                ck = col.replace("→", "-to-")
                net = E.LEARNED[dom]["lite"]
                net.eval()
                gts, xs, sig = [], [], []
                g = {v: [] for v in VARIANTS}
                stored = []
                for i, (gt, x, snr_db) in enumerate(E.cell_scenes(scen, col)):
                    assert snr_db == tr[f"{scen}__{ck}____snr"][i], f"{scen}|{col} scene {i + 1} is not the stored scene"
                    gts.append(gt); xs.append(x)
                    for v in ("deployed", "mu") + (("beta_inc",) if M == 2 else ()):
                        e = run(net, x, M, v)
                        if v == "deployed":
                            sig += net.last_sigma.detach().cpu().numpy().ravel().tolist()
                        g[v].append(S.gospa_sets(e[np.isfinite(e)], gt))
                    se = tr[f"{scen}__{ck}____est__{ROW}"][i]
                    stored.append(S.gospa_sets(se[np.isfinite(se)], gt))
                sig_c = float(np.median(sig))                 # the cell's own median sigma [rad: the model's unit]
                head = net.sigma_head
                net.sigma_head = ConstHead(logit_for(net, sig_c))
                try:
                    for gt, x in zip(gts, xs):
                        e = E.md_(net, x, M)
                        g["sigma_const"].append(S.gospa_sets(e[np.isfinite(e)], gt))
                finally:
                    net.sigma_head = head
                rms = lambda a: float(np.sqrt(np.mean(np.square(a)))) if len(a) else None
                rec = {v: rms(g[v]) for v in VARIANTS}
                rec["stored"] = rms(stored)
                rec["sigma_c_deg"] = float(np.rad2deg(sig_c))
                rec["same_scene_pct"] = float(100 * np.mean(np.isclose(g["deployed"], stored, atol=1e-6)))
                assert abs(rec["deployed"] - rec["stored"]) <= CELL_TOL, f"{scen}|{col}: {rec}"
                out["cells"][f"{scen}|{col}"] = rec
                print(f"{scen}|{col}: " + ", ".join(f"{k} {v:.3f}" for k, v in rec.items() if v is not None), flush=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()
