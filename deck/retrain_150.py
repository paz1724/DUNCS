"""Retrain every learned model at the TRUE 150 MHz carrier using the canonical scene generator.

All previous checkpoints were trained with the steering manifold silently sliced at mid-band
(343 MHz), a 2.3x larger electrical aperture, so they must be retrained. Scenes come from
deck/doa_scenes.py (partial coherence rho=0.9, calibrated -20..-10 dB multipath, explicit RNG).

Usage:  python deck/retrain_150.py <music|doaformer|doaformerlite|doaformermap|doaswin|doaswincov|doaswintok|doaswintok0|doacaps> [--datasim] [--smoke]
        all take --ntrain N, --epochs E and --suffix S (appended to the checkpoint name).
        doaformermap = DoAFormer's size with Lite's sigma head and MAP readout (2026-12-07).
        doaswin, doacaps = the Swin/Caps design pilot (2026-12-15) on Lite's recipe; doacaps starts from the deployed
        Lite's encoder of its own domain. doaswincov = pilot step B (2026-12-16): DoA-Swin with the covariance channels.
        doaswintok = pilot step C (2026-12-16): step B plus the covariance token; doaswintok0 = its ablation, no M in it.

DU-MFOCUSS is no longer trained here: the bench's DU is Hof's MFOCUSS_Core unrolled, trained by
deck/train_du_hof.py. "du" below still builds the old Python-MFOCUSS unfolding and is refused.
"""
import sys, os, copy, warnings
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np, torch
from src.config.simulation_config import load_simulation_config
from src.system_model import SystemModel
from src.models import ModelGenerator
from src.utils import device
from deck.doa_scenes import make_scene, draw_angles, RHO_PARTIAL, POWER_IMBALANCE

WHICH = (sys.argv[1] if len(sys.argv) > 1 else "music").lower()
if WHICH == "du":
    sys.exit("the bench's DU-MFOCUSS is trained by deck/train_du_hof.py (Hof's MFOCUSS_Core unrolled)")
DATASIM = "--datasim" in sys.argv
# --real trains on the REAL-PROPAGATION recordings (C:/GitHub/DOA_AI_Data/DataSim) instead of on
# scenes we generate.
#
# WHY IT EXISTS, AND WHY IT TURNED OUT NOT TO BE NEEDED. It was built to close an apparent
# sim-to-real gap: the synth-trained DoAFormer scored 0.44 deg on our own scenes yet 31.4 deg RMS
# on real data with 39.5 % gross errors, while ML/MUSIC stayed flat at ~1.1-1.3 deg on the SAME
# instances. That read as "manifold-consistent data, so the learned model is what fails".
#
# The real cause was an EVAL-PATH BUG, not a training-data gap: DoAFormer guarded its
# unit-Frobenius input normalization with an ABSOLUTE `+ 1e-6`, and the recordings carry physical
# levels (||R||_F spans 5e-12..5e-4), so on 88 % of instances the guard dominated the denominator
# and the covariance tokens arrived at ~1e-3 of unit scale. The network was reading near-zero
# tokens. The scale-invariant classical methods were untouched, which is exactly why the gap
# looked like a property of the learned model. See _unit_fro in src/models_pack/doa_former.py.
#
# With that fixed there was NO measurable sim-to-real gap on this dataset: synth-trained 1.18 deg
# vs real-trained 1.17 deg RMS (400 instances), both tying the best classical method -- with the
# local-ML polish on. Their own outputs (refine_deg 0, 2026-10-27, held-out files): synth-trained
# 1.75, real-trained 1.64, ML 1.17. The flag is kept because it works, but training on real data
# was never the lever.
REAL = "--real" in sys.argv
SMOKE = "--smoke" in sys.argv
# --count-head trains ONLY SubspaceNet's source-count head on top of the existing checkpoint and
# saves it back in place (the old file is kept as *_pre_count_head.pt). The head reads the raw
# sample covariance, never the CNN, so the DoA path and every published number are unchanged.
# The head is tiny, so it gets a larger training set than the full model.
COUNT_HEAD = "--count-head" in sys.argv
HEAD_EPOCHS, HEAD_LR, HEAD_WD, HEAD_N_TR = 200, 1e-3, 1e-4, 20000
# MUSIC soft-argmax half-window as a fraction of the grid. Training reads the spectrum out with a
# soft-argmax over +/-cell_size while EVAL takes hard peaks; at the 0.3 default that window is
# +/-42 deg, so for a 25-40 deg pair it spans BOTH sources and the training gradient is never
# forced to separate them. --cell runs the controlled A/B against the 0.3 checkpoint.
CELL = float(sys.argv[sys.argv.index("--cell") + 1]) if "--cell" in sys.argv else None
# DU was measured at ~1.7 HOURS per epoch: its fine-grid validation pass runs 1000 scenes in
# eval_chunk=32 slices EVERY epoch, which costs far more than the training pass itself.
# 80 epochs would have taken ~6 days. VAL_EVERY alone fixes that: it cuts DU from ~1.7 h to
# ~4 min per epoch, so the full 80-epoch schedule costs hours, not days. Shortening DU to 25
# epochs was tried on top of that and REVERTED -- it is undertrained there, and every pair
# cell got worse on Sim->Sim: reuse-15 MD 29 -> 40%, multipath-15 55 -> 81%, multipath-25
# 55 -> 85%, while single-source improved only because the channel calibration helped it.
# Cost of VAL_EVERY: the best-checkpoint can only be taken on a validated epoch, so the
# saved model may miss a better one in between.
EPOCHS = 3 if SMOKE else {"du": 80, "music": 60, "doaformer": 100, "doaformerlite": 100, "doaformermap": 100,
                           "doaswin": 100, "doaswincov": 100, "doaswintok": 100, "doaswintok0": 100, "doacaps": 100}[WHICH]
if "--epochs" in sys.argv:
    EPOCHS = int(sys.argv[sys.argv.index("--epochs") + 1])
VAL_EVERY = 1 if SMOKE else 5          # run the validation pass on 1 epoch in VAL_EVERY
# DoAFormer regresses angles directly (no model-based readout), so it gets 4x the scenes: at 5000 its
# own single-source RMS floored at ~1.2-1.5 deg on dev scenes, at 20000 it read 0.95 (2026-10-29).
# Since 2026-12-07 every network trains on 20000 (the user's call): Lite and SubspaceNet had been held to 5000.
N_TR_DEFAULT = 20000
N_TR, N_VA = (400, 200) if SMOKE else ((HEAD_N_TR if COUNT_HEAD else N_TR_DEFAULT), 1000)
if "--ntrain" in sys.argv:                  # the other networks were trained on 5000 scenes
    N_TR = int(sys.argv[sys.argv.index("--ntrain") + 1])
# --wide (2026-12-02, design D2): coherent pairs at a rho drawn from TRAIN_RHO_RANGE, and every scene's SNR drawn from
# TRAIN_SNR_DB_RANGE, instead of the bench generator's fixed rho (RHO_PARTIAL, 0.9) and its SNR_DB_RANGE (6-30 dB), so
# a network cannot lean on those two values (deck/ml2d_learned_check.py's shift test: at rho 0.5 DoAFormer got worse
# while ML-2D improved; 10 dB above the training range ML-2D scored 1.05 vs DoAFormer 2.84 deg). Validation is drawn
# the same way. Saved under "_wide" unless --suffix says otherwise, so the deployed checkpoints stay untouched.
WIDE = "--wide" in sys.argv
TRAIN_RHO_RANGE = (0.5, 0.99)       # coherent pairs' rho, uniform: the shift cells' two values are its ends
TRAIN_SNR_DB_RANGE = (6.0, 40.0)    # per-scene SNR, uniform: the bench's floor, 10 dB above its ceiling
SUFFIX = (sys.argv[sys.argv.index("--suffix") + 1] if "--suffix" in sys.argv else "_wide" if WIDE else "")
BATCH = 128
MAP_BETAS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 1e3)  # DoAFormer-Lite: likelihood weights tried on validation
MAP_KAPPAS = (1.0, 1.5, 2.0, 3.0, float("inf"))      # DoAFormer-Lite: pair windows (in sigma) tried on validation
MAP_BOOT, MAP_BOOT_SEED, MAP_BOOT_CI = 2000, 0, (2.5, 97.5)   # the deck's paired bootstrap (build_deck._pair_word)
DFMAP_DROPOUT = float(sys.argv[sys.argv.index("--dropout") + 1]) if "--dropout" in sys.argv else 0.0   # doaformermap
RETUNE = "--retune" in sys.argv     # doaformerlite: re-tune the MAP readout of the saved checkpoint, no training
SINGLE_FRAC, COH_FRAC = 0.34, 0.33          # 34% single / 33% independent pair / 33% coherent pair
TAG = "real" if REAL else ("datasim" if DATASIM else "synth")
OUT = (f"c:/GitHub/DUNCS/data/weights/{WHICH}_150MHz_{TAG}"
       + (f"_cell{CELL:g}" if CELL is not None else "") + SUFFIX
       + ("_smoke" if SMOKE else "") + ".pt")    # a smoke run never overwrites a trained checkpoint

cfg = load_simulation_config("src/config/subspaceNet.yaml"); cfg.system_model.M = 2
SM = SystemModel(cfg.system_model)
print(f"carrier = {getattr(cfg.system_model,'carrier_freq_mhz','?')} MHz | model={WHICH} "
      f"datasim={DATASIM} real={REAL} epochs={EPOCHS} wide={WIDE} out={OUT}", flush=True)
steer = lambda a: np.asarray(SM.steering_vec(float(np.deg2rad(a))))

REAL_DIR = r"C:/GitHub/DOA_AI_Data/DataSim"
REAL_VAL_FILES = 100     # of the pool's files, the ones validation draws from; training never sees them
_real_pool = None


def _load_real_pool(n_files=900):
    """Read single-source real instances, (x [N,T] complex, azimuth deg), split BY FILE into
    {"train", "val"}. Until 2026-10-29 both sets sampled one pool, and at 20000 training scenes the
    validation instances were ~97 % training instances, so the checkpoint was chosen on seen data."""
    import glob, scipy.io as sio
    global _real_pool
    if _real_pool is not None:
        return _real_pool
    files = sorted(glob.glob(os.path.join(REAL_DIR, "*.mat")))
    np.random.default_rng(0).shuffle(files)
    # eval_real.py scores the FRONT of this same seed-0 shuffle (its 400 instances, ~40 files). Until
    # 2026-10-27 the pool took the front too, so the real-trained DoAFormer was scored on its own
    # training files. Take the pool from the back: 88,950 files, so the two never share one.
    pool = {"train": [], "val": []}
    for k, f in enumerate(files[::-1][:n_files]):
        try:
            t = sio.loadmat(f, squeeze_me=True, struct_as_record=False)["sTrainingData"]
        except Exception:
            continue
        sg = np.atleast_1d(t.inputSignal); az = np.atleast_1d(t.sGT.Az).astype(float)
        for i in range(min(len(sg), len(az))):
            x = np.asarray(sg[i])
            if x.ndim == 2 and x.shape[0] == int(SM.params.N) and abs(az[i]) <= 65:
                x = x.astype(complex)
                x = x / (np.sqrt(np.mean(np.abs(x) ** 2)) + 1e-30)   # real levels span ~1e-12..1e-5
                pool["val" if k < REAL_VAL_FILES else "train"].append((x, float(az[i])))
    _real_pool = pool
    print(f"real pool: {len(pool['train'])} train / {len(pool['val'])} val single-source instances from "
          f"{min(n_files, len(files))} files ({REAL_VAL_FILES} for validation)", flush=True)
    return pool


def build_real_set(n, seed, split):
    """Dataset built ONLY from real recordings: real singles, and real PAIRS made by superposing
    two real instances at least 15 deg apart -- so the pair path is trained on real propagation
    too rather than reverting to synthetic scenes for half the batch."""
    pool = _load_real_pool()[split]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        if rng.random() < SINGLE_FRAC:
            x, a = pool[int(rng.integers(len(pool)))]
            out.append((torch.tensor(x, dtype=torch.complex128), 1, np.deg2rad(np.array([a]))))
        else:
            for _try in range(40):
                i, j = rng.integers(len(pool)), rng.integers(len(pool))
                a1, a2 = pool[i][1], pool[j][1]
                if abs(a1 - a2) >= 15.0:
                    break
            else:
                continue
            w = float(rng.uniform(*POWER_IMBALANCE))
            x = pool[i][0] * np.sqrt(w) * np.exp(2j * np.pi * rng.random()) + pool[j][0]
            gt = np.sort([a1, a2])
            out.append((torch.tensor(x, dtype=torch.complex128), 2, np.deg2rad(gt)))
    return out


def build_set(n, seed, split):
    if REAL:
        return build_real_set(n, seed, split)
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        u = rng.random()
        if u < SINGLE_FRAC:
            gt = draw_angles(rng, 1); rho, pw = 0.0, None
        else:
            gap = 15.0 if rng.random() < 0.5 else 25.0
            gt = draw_angles(rng, 2, gap_deg=gap)
            coh = u > SINGLE_FRAC + COH_FRAC
            rho = (float(rng.uniform(*TRAIN_RHO_RANGE)) if WIDE else RHO_PARTIAL) if coh else 0.0
            pw = None if coh else [float(rng.uniform(*POWER_IMBALANCE)), 1.0]
        x, _ = make_scene(steer, gt, rng, T=int(SM.params.T), rho=rho, powers=pw, datasim=DATASIM,
                          snr_range=TRAIN_SNR_DB_RANGE if WIDE else None)
        out.append((torch.tensor(x, dtype=torch.complex128), len(gt), np.deg2rad(np.sort(gt))))
    return out

TR, VA = (build_set(N_TR, 101, "train") if not RETUNE else []), build_set(N_VA, 202, "val")
print(f"built {len(TR)} train / {len(VA)} val", flush=True)

SPEC = {
    # Same pair front-end and dictionary as the fixed classical MFOCUSS, so DU still contains it:
    # full azimuth, peaks searched only inside the +/-70 cone, a 0.5-deg pair grid (361 cols per
    # 180 deg) and the old 0.16-deg fine spacing (900 steps per 140 deg). Measured at init on
    # validation seeds, a 0.16-deg pair grid cost reuse-15 MD 14 -> 26 %, and p_min_multi stays
    # 0.75 (0.6 cost 14 -> 21 %). pair_subspace / pair_lam_kappa are the class defaults.
    "du":        ("DUMFOCUSS", dict(num_iterations=20, grid_range_deg=[-180, 180],
                                    grid_size=int(round(361 * 360 / 180)),
                                    fine_cols_per_180deg=int(round(900 * 180 / 140)),
                                    eval_chunk=32,   # fine-grid validation pass is memory-bound; 256 OOMs here
                                    p_init_decay=0.2, peak_lim_deg=70.0, angle_dependent_reg=True)),
    # residual_weight_init 0 (2026-12-07): the untrained network is MUSIC on the sample covariance, and the epoch-0
    # validation below keeps that start if training never beats it.
    "music":     ("SubspaceNet", dict(tau=7, diff_method="music_1D", residual_weight_init=0.0)),
    # refine_deg=0: validation (eval mode) must score the RAW output the bench reports. With the
    # class default (12) every single-source validation estimate was snapped to the ML peak, so the
    # checkpoint was chosen blind to the network's own single-source error (bench: +1.1 deg outward).
    "doaformer": ("DoAFormer", dict(d_model=96, nhead=4, num_encoder_layers=3, num_decoder_layers=2,
                                    dim_feedforward=192, input_mode="both", refine_deg=0)),
    "doaformerlite": ("DoAFormerLite", dict()),        # its constructor defaults are the design
    # DoAFormer at its own size (d_model 96, 3 + 2 layers, FFN 192) with Lite's sigma head and MAP readout
    # (2026-12-07): the two then differ only in size. Before, DoAFormer had no likelihood readout at all (its local
    # refine skips sources < 60 deg apart), and that, not its network, is why it trailed Lite. Dropout is Lite's (0):
    # with DoAFormer's 0.1 the 20k run under-fitted (final train NLL -0.38, Lite's -0.90, at 0: -2.37; synth;
    # data/simulations/results/task62_train_record.json) and trailed Lite on dev.
    "doaformermap": ("DoAFormerLite", dict(d_model=96, nhead=4, num_encoder_layers=3, num_decoder_layers=2,
                                           dim_feedforward=192, dropout=DFMAP_DROPOUT)),
    # The Swin/Caps design pilot (2026-12-15): constructor defaults are the designs (deck/build_swincaps_deck.py)
    "doaswin":   ("DoASwin", dict()),
    # pilot step B (2026-12-16): the same with 2N covariance channels per angle bin (DoASwinNet cov_channels)
    "doaswincov": ("DoASwin", dict(cov_channels=True)),
    # pilot step C (2026-12-16): step B plus the covariance token (DoASwinNet cov_token)
    "doaswintok": ("DoASwin", dict(cov_channels=True, cov_token=True)),
    # step C's ablation (the design: run when C beats B in a dev pair cell and trails in none): the token without M
    "doaswintok0": ("DoASwin", dict(cov_channels=True, cov_token=True, token_count=False)),
    # --phys-weight W: the physics loss' weight (the ablation of 2026-12-15: DataSim scenes carry echoes the M-path
    # physics decoder cannot explain)
    "doacaps":   ("DoACaps", dict(**({"phys_weight": float(sys.argv[sys.argv.index("--phys-weight") + 1])}
                                     if "--phys-weight" in sys.argv else {}))),
}[WHICH]
model = (ModelGenerator().set_model_type(SPEC[0]).set_system_model(SM)
         .set_model_params(SPEC[1]).set_model()).model.to(device)
if WHICH == "du":
    model.extend_iters = 0                    # train K=20 layers; extension tail is eval-only
CAPS_WARM_KEYS = ("input_proj.", "input_norm.", "pos_embed", "encoder.")   # DoA-Caps keeps Lite's tokens and encoder
if WHICH == "doacaps" and not RETUNE:
    _lite = f"c:/GitHub/DUNCS/data/weights/doaformerlite_150MHz_{TAG}.pt"   # the deployed Lite of this domain
    _sd = {k: v for k, v in torch.load(_lite, map_location=device).items() if k.startswith(CAPS_WARM_KEYS)}
    _own = [k for k in model.state_dict() if k.startswith(CAPS_WARM_KEYS)]
    assert sorted(_sd) == sorted(_own), "Lite's encoder keys differ from DoA-Caps'"
    model.load_state_dict(_sd, strict=False)
    print(f"doacaps: encoder warm-started from {_lite} ({sum(v.numel() for v in _sd.values()):,} weights)", flush=True)
if CELL is not None:
    dm = model.diff_method
    dm.cell_size_frac = CELL
    dm.cell_size = max(1, int(dm.angels.shape[0] * CELL))
    print(f"MUSIC soft-argmax window = +/-{np.rad2deg(dm.cell_size * float(dm.angels[1]-dm.angels[0])):.2f} deg "
          f"({dm.cell_size} cells)", flush=True)

if COUNT_HEAD:
    assert WHICH == "music", "--count-head is for SubspaceNet; DoAFormer trains its count head jointly"
    import shutil
    model.load_state_dict(torch.load(OUT, map_location=device))      # strict, apart from the head
    model.eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    for p_ in model.count_head.parameters():
        p_.requires_grad_(True)
    hopt = torch.optim.AdamW(model.count_head.parameters(), lr=HEAD_LR, weight_decay=HEAD_WD)
    hsch = torch.optim.lr_scheduler.CosineAnnealingLR(hopt, T_max=HEAD_EPOCHS)
    hrng = np.random.default_rng(7)

    def head_pass(data, train):
        # Mixed batches: the head's input does not depend on the count, so unlike run() there is
        # no need to group by M -- and grouping would feed it one class at a time.
        idx = hrng.permutation(len(data)) if train else np.arange(len(data))
        tot = hit = 0.0
        for i in range(0, len(idx), BATCH):
            sub = [data[j] for j in idx[i:i + BATCH]]
            x = torch.stack([s[0] for s in sub]).to(device)
            y = torch.tensor([s[1] - 1 for s in sub], dtype=torch.long, device=device)
            with torch.set_grad_enabled(train):
                lg = model.count_logits(x)
                loss = model.count_loss(lg, y)
            if train:
                hopt.zero_grad(); loss.backward(); hopt.step()
            tot += float(loss) * len(sub); hit += float((lg.argmax(1) == y).sum())
        return tot / len(data), 100.0 * hit / len(data)

    best, bsd = 1e9, None
    for ep in range(HEAD_EPOCHS):
        tl, ta = head_pass(TR, True); hsch.step()
        vl, va = head_pass(VA, False)
        if vl < best:
            best, bsd = vl, copy.deepcopy(model.state_dict())
        if ep % 20 == 0 or ep == HEAD_EPOCHS - 1:
            print(f"head ep{ep+1:3d} train={tl:.4f}/{ta:.1f}% val={vl:.4f}/{va:.1f}% (best {best:.4f})", flush=True)
    shutil.copy(OUT, OUT.replace(".pt", "_pre_count_head.pt"))
    torch.save(bsd, OUT)
    print(f"saved {OUT}", flush=True)
    sys.exit(0)

def batches(data, bs, shuffle, rng):
    # A batch holds one source count, but training must not visit the counts in blocks: until
    # 2026-10-27 every epoch ran all single batches, then all pairs, and the shared first query
    # drifted with whichever came last (DoAFormer synth: single bias +3.7 deg at the checkpoint;
    # deck/batch_order_check.py measures it after a pass of each). shuffle also interleaves them.
    g1 = [d for d in data if d[1] == 1]; g2 = [d for d in data if d[1] == 2]
    chunks = []
    for g in (g1, g2):
        idx = np.arange(len(g))
        if shuffle: rng.shuffle(idx)
        chunks += [[g[j] for j in idx[i:i + bs]] for i in range(0, len(g), bs)]
    if shuffle:
        chunks = [chunks[k] for k in rng.permutation(len(chunks))]
    for sub in chunks:
        x = torch.stack([s[0] for s in sub]).to(device)
        ang = torch.tensor(np.stack([s[2] for s in sub]), dtype=torch.float64, device=device)
        yield x, torch.full((x.shape[0],), sub[0][1], dtype=torch.long, device=device), ang

opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
brng = np.random.default_rng(7)

def run(data, train):
    model.train() if train else model.eval(); tot = nb = 0
    for x, sn, ang in batches(data, BATCH, train, brng):
        if train:
            opt.zero_grad()
            o = model.training_step((x, sn, ang)); loss = o[0] if isinstance(o, tuple) else o
            try:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            except RuntimeError:
                opt.zero_grad(); continue
        else:
            with torch.no_grad():
                o = model.validation_step((x, sn, ang)); loss = o[0] if isinstance(o, tuple) else o
        tot += float(loss); nb += 1
    return tot / max(nb, 1)

best, bsd = 1e9, None
if RETUNE:
    r = model.load_state_dict(torch.load(OUT, map_location=device), strict=False)   # older files lack newer readout buffers
    print(f"retune {OUT}: missing {r.missing_keys} unexpected {r.unexpected_keys}", flush=True)
    bsd, best = copy.deepcopy(model.state_dict()), float("nan")
else:
    # Epoch 0 is validated too (2026-12-07): a network built to start at its classical special case (SubspaceNet,
    # residual_weight_init 0) then keeps that start if no trained epoch beats it on validation.
    best = run(VA, False); bsd = copy.deepcopy(model.state_dict())
    print(f"ep  0 (init) val={best:.4f}", flush=True)
for ep in range(0 if RETUNE else EPOCHS):
    tl = run(TR, True); sch.step()
    if ep % VAL_EVERY == 0 or ep == EPOCHS - 1:          # always validate the FIRST and LAST epoch
        vl = run(VA, False)
        if vl < best: best, bsd = vl, copy.deepcopy(model.state_dict())
        print(f"ep{ep+1:3d} train={tl:.4f} val={vl:.4f} (best {best:.4f})", flush=True)
    else:
        print(f"ep{ep+1:3d} train={tl:.4f}", flush=True)
if WHICH in ("doaformerlite", "doaformermap", "doaswin", "doaswincov", "doaswintok", "doaswintok0", "doacaps"):
    # The MAP readout is tuned on the VALIDATION set by the bench's own headline score (RMS of
    # per-scene GOSPA) and saved inside the checkpoint (persistent buffers): beta_single on the
    # one-source scenes, (beta_pair_inc, beta_pair_coh, kappa) on the pairs. Never on the bench.
    from deck.doa_scenes import gospa_sets
    model.load_state_dict(bsd); model.eval()
    def val_gospa(M, per=False):
        g = []
        for x, sn, ang in batches([d for d in VA if d[1] == M], BATCH, False, brng):
            with torch.no_grad():
                est = np.rad2deg(model(x, M)[0].cpu().numpy())
            g += [gospa_sets(e, t) for e, t in zip(est, np.rad2deg(ang.cpu().numpy()))]
        return np.asarray(g, float) if per else float(np.sqrt(np.mean(np.square(g))))
    model.use_map = False; mu1, mu2 = val_gospa(1), val_gospa(2); model.use_map = True
    s1, g1 = {}, {}
    for b in MAP_BETAS:
        model.map_beta_single.fill_(b); g1[b] = val_gospa(1, per=True)
        s1[b] = float(np.sqrt(np.mean(np.square(g1[b]))))
    b1 = min(s1, key=s1.get)
    # One source: the largest weight is the ML peak, the classical special case. A smaller weight is taken only if it
    # beats the ML peak on validation by the paired bootstrap (2026-12-07: the synth 20k Lite picked 4 over 1000 by
    # 0.751 vs 0.767 on 374 scenes, and trailed the ML peak on dev, 0.900 vs 0.868).
    b_ml = max(MAP_BETAS)
    if b1 != b_ml:
        idx = np.random.default_rng(MAP_BOOT_SEED).integers(0, len(g1[b1]), (MAP_BOOT, len(g1[b1])))
        rms = lambda v: np.sqrt(np.mean(v ** 2, axis=-1))
        hi = np.percentile(rms(g1[b1][idx]) - rms(g1[b_ml][idx]), MAP_BOOT_CI[1])
        if hi >= 0:
            print(f"beta_single {b1:g} does not beat the ML peak (beta {b_ml:g}) by the bootstrap: ML kept", flush=True)
            b1 = b_ml
    model.map_beta_single.fill_(b1)
    # Pairs, in two stages: one shared weight with the window kappa (logged for deck/lite_journey.py),
    # then the coherent / incoherent weights with kappa (the readout slides between them by the
    # pair's estimated coherence).
    s2 = {}
    for b in MAP_BETAS:
        for k in MAP_KAPPAS:
            model.map_beta_pair_inc.fill_(b); model.map_beta_pair_coh.fill_(b); model.map_kappa.fill_(k)
            s2[(b, k)] = val_gospa(2)
    b2, k2 = min(s2, key=s2.get)
    # Stage 2 searches the window too: with one shared weight the coherent pairs pick kappa, which
    # then boxes in the incoherent ones (measured on the DataSim dev set).
    s3 = {}
    for bi in MAP_BETAS:
        for bc in MAP_BETAS:
            for k in MAP_KAPPAS:
                model.map_beta_pair_inc.fill_(bi); model.map_beta_pair_coh.fill_(bc); model.map_kappa.fill_(k)
                s3[(bi, bc, k)] = val_gospa(2)
    bi, bc, k3 = min(s3, key=s3.get)
    model.map_beta_pair_inc.fill_(bi); model.map_beta_pair_coh.fill_(bc); model.map_kappa.fill_(k3)
    bsd = copy.deepcopy(model.state_dict())
    print(f"val GOSPA single: mu {mu1:.3f} | " + "  ".join(f"b={b:g}: {v:.3f}" for b, v in s1.items()) + f" -> beta_single={b1:g}", flush=True)
    print(f"val GOSPA pairs:  mu {mu2:.3f} | shared beta={b2:g}, kappa={k2:g}: {s2[(b2, k2)]:.3f} | "
          f"beta_inc={bi:g}, beta_coh={bc:g}, kappa={k3:g}: {s3[(bi, bc, k3)]:.3f}", flush=True)
    import json
    with open(OUT.replace(".pt", "_tune.json"), "w", encoding="utf-8") as f:   # read by deck/lite_journey.py
        json.dump({"n_val": {"single": sum(d[1] == 1 for d in VA), "pair": sum(d[1] == 2 for d in VA)},
                   "mu_only": {"single": mu1, "pair": mu2},
                   "beta_single": {"scores": {f"{b:g}": v for b, v in s1.items()}, "chosen": b1},
                   "pair_shared": {"scores": {f"{b:g}|{k:g}": v for (b, k), v in s2.items()},
                                   "chosen": {"beta": b2, "kappa": k2}},
                   "pair_split": {"scores": {f"{b:g}|{c:g}|{k:g}": v for (b, c, k), v in s3.items()},
                                  "chosen": {"beta_inc": bi, "beta_coh": bc, "kappa": k3}}}, f, indent=1)
torch.save(bsd, OUT)
print(f"SAVED {OUT} best-val={best:.4f}", flush=True)
print("DONE", flush=True)
