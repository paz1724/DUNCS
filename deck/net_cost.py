"""Size and run time of the learned DoA networks, as the bench runs them (true M given).

    python deck/net_cost.py gpu                          # GPU timings
    CUDA_VISIBLE_DEVICES=-1 python deck/net_cost.py cpu  # CPU timings, one thread
Both merge into data/simulations/results/net_cost.json (read by build_deck.py).

Protocol (from the independent check of the first comparison): the models are interleaved scene by
scene with alternating order; batch 1 is the median over REPS scenes after WARMUP; batched is the
per-scene time of BATCH-scene calls, median over BATCH_CALLS calls. The CPU runs on ONE thread, which
is faster than many threads for networks this small. GPU peak memory is not reported: at these sizes
it is dominated by the cuBLAS workspace, not by the network. Weight memory is params x bytes.
"""
import sys, os, json, time
MODE = sys.argv[1]
sys.argv = [sys.argv[0], "400"]                 # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np, torch
import deck.eval_150 as E

OUT = r"c:/GitHub/DUNCS/data/simulations/results/net_cost.json"
WARMUP, REPS = 20, 200
BATCH, BATCH_CALLS = 64, 10
SCENES = [("single", 1), ("reuse15", 2)]
COL = "Synth→Synth"
CPU_THREADS = 1
CKPT = {"SubspaceNet-MUSIC": "music_150MHz_synth.pt", "DoAFormer": "doaformermap_150MHz_synth.pt",
        "DoAFormer-Lite": "doaformerlite_150MHz_synth.pt"}


def main():
    if MODE == "cpu":
        torch.set_num_threads(CPU_THREADS)
    dev = E.device
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    L = E.LEARNED["synth"]
    nets = {"SubspaceNet-MUSIC": L["mus"], "DoAFormer": L["dfm"], "DoAFormer-Lite": L["lite"]}
    run = {k: (lambda m: lambda xb, M: m(xb, M)[0])(m) for k, m in nets.items()}
    lite = nets["DoAFormer-Lite"]

    def lite_net(xb, M):                     # the network alone: its own mu, no MAP readout
        lite.use_map = False
        try:
            return lite(xb, M)[0]
        finally:
            lite.use_map = True
    run["DoAFormer-Lite (network only)"] = lite_net
    # DoAFormer + ML refine = DoAFormer, then the bench's own batched local-ML refinement
    run["DoAFormer + ML refine"] = lambda xb, M: E.ml_refine_many(list(xb.cpu().numpy()),
                                                                   list(np.rad2deg(L["dfm"](xb, M)[0].cpu().numpy())))
    res = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    res["params"] = {k: sum(p.numel() for p in m.parameters()) for k, m in nets.items()}
    res["weight_bytes"] = {k: sum(p.numel() * p.element_size() for p in m.parameters()) for k, m in nets.items()}
    res["ckpt_bytes"] = {k: os.path.getsize(f"c:/GitHub/DUNCS/data/weights/{f}") for k, f in CKPT.items()}
    t = {"device": torch.cuda.get_device_name(0) if dev.type == "cuda" else f"CPU, {torch.get_num_threads()} thread(s)",
         "ms_batch1": {}, "ms_per_scene_batched": {}}
    names = list(run)
    with torch.no_grad():
        for scen, M in SCENES:
            xs = [torch.tensor(x, dtype=torch.complex128, device=dev)[None]
                  for _, x, _ in E.cell_scenes(scen, COL, n=WARMUP + REPS)]
            ts = {k: [] for k in names}
            for i, x in enumerate(xs):
                for k in (names if i % 2 else names[::-1]):          # alternate the order every scene
                    sync(); t0 = time.perf_counter(); run[k](x, M); sync()
                    if i >= WARMUP:
                        ts[k].append(time.perf_counter() - t0)
            xb = torch.cat(xs[WARMUP:WARMUP + BATCH])
            tb = {k: [] for k in names}
            for c in range(BATCH_CALLS + 1):
                for k in (names if c % 2 else names[::-1]):
                    sync(); t0 = time.perf_counter(); run[k](xb, M); sync()
                    if c:
                        tb[k].append((time.perf_counter() - t0) / BATCH)
            for k in names:
                t["ms_batch1"].setdefault(k, {})[scen] = round(1e3 * float(np.median(ts[k])), 3)
                t["ms_per_scene_batched"].setdefault(k, {})[scen] = round(1e3 * float(np.median(tb[k])), 4)
    res[MODE] = t
    res["meta"] = {"batch": BATCH, "reps": REPS, "warmup": WARMUP, "batch_calls": BATCH_CALLS,
                   "scenes": {s: m for s, m in SCENES}, "column": COL, "cpu_threads": CPU_THREADS}
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
