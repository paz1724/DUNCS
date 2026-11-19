"""Why DoAFormer's single-source output drifted: retrain_150 trained the source counts in blocks.

Until 2026-10-27 retrain_150.batches() ran every single-source batch, then every pair batch, in
each epoch. This takes the synth DoAFormer trained that way (backed up under CHECK_CKPT), measures its
own single-source output (refine_deg = 0) on fresh scenes, then trains one pass of singles, one of
pairs and one of singles again at the learning rate of its selected epoch, measuring after each.
If the single-source bias follows the last group trained, the block order is the cause. The data,
model and optimizer are retrain_150's own: its setup code runs as is, up to the training loop.

    CUDA_VISIBLE_DEVICES=-1 python deck/batch_order_check.py   -> data/simulations/results/batch_order.json
"""
import sys, os, json
sys.argv = [sys.argv[0], "doaformer"]                 # retrain_150 reads the model from its argv
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np, torch

# Names below must not clash with retrain_150's globals: its setup code runs in this namespace.
CHECK_CKPT = r"c:/GitHub/DUNCS/data/weights/hofgen_grouped/doaformer_150MHz_synth.pt"
CHECK_OUT = r"c:/GitHub/DUNCS/data/simulations/results/batch_order.json"
N_TRAIN, N_DEV = 2000, 600              # scenes per pass / for the bias (retrain_150's mix)
TRAIN_SEED, DEV_SEED = 101, 303         # the training seed; a dev seed no training set used
TORCH_SEED = 0                          # dropout draws; the exact biases move ~0.5 deg with it, the pattern does not
SELECTED_EPOCH = 70                     # the epoch the grouped run kept (log: best val at ep 71)

src = open("deck/retrain_150.py", encoding="utf-8").read()
src = src[:src.index("\nbest, bsd = 1e9, None")]              # retrain_150's setup, up to its training loop
SETS_LINE = 'TR, VA = (build_set(N_TR, 101, "train") if not RETUNE else []), build_set(N_VA, 202, "val")'
assert src.count(SETS_LINE) == 1, "retrain_150's data line changed: this check would train on its own sets"
src = src.replace(SETS_LINE, f"TR, VA = build_set({N_TRAIN}, {TRAIN_SEED}, 'train'), build_set({N_DEV}, {DEV_SEED}, 'val')")
exec(compile(src, "retrain_150 setup", "exec"))
torch.manual_seed(TORCH_SEED)
model.load_state_dict(torch.load(CHECK_CKPT, map_location=device))
model.refine_deg = 0                                           # the network's own output
# The optimizer is retrain_150's AdamW, but fresh: the checkpoint holds no moment state.
for g in opt.param_groups:                                     # retrain_150's cosine schedule at that epoch
    g["lr"] = 1e-3 * 0.5 * (1 + np.cos(np.pi * SELECTED_EPOCH / EPOCHS))
singles = [d for d in VA if d[1] == 1]


def single_error():
    model.eval(); e = []
    with torch.no_grad():
        for x, sn, ang in batches(singles, BATCH, False, brng):
            e.append((model(x, 1)[0][:, 0] - ang[:, 0]).cpu().numpy())
    e = np.rad2deg(np.concatenate(e))
    return {"bias_deg": round(float(np.mean(e)), 2), "rms_deg": round(float(np.sqrt(np.mean(e ** 2))), 2)}


def one_pass(M):
    model.train()
    for x, sn, ang in batches([d for d in TR if d[1] == M], BATCH, True, brng):
        opt.zero_grad(); o = model.training_step((x, sn, ang)); loss = o[0] if isinstance(o, tuple) else o
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()


steps = [("checkpoint", single_error())]
for name, M in (("+ singles", 1), ("+ pairs", 2), ("+ singles again", 1)):
    one_pass(M)
    steps.append((name, single_error()))
    print(name, steps[-1][1], flush=True)
json.dump({"checkpoint": CHECK_CKPT, "n_dev_single": len(singles), "lr": opt.param_groups[0]["lr"],
           "steps": [{"after": n, **v} for n, v in steps]}, open(CHECK_OUT, "w", encoding="utf-8"), indent=1)
print(f"SAVED {CHECK_OUT}", flush=True)
