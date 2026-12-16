"""The Swin/Caps pilot's DoA-Swin diagnostic (2026-12-15): does it pick the right tokens, and how good are its angles?

Run 1 trailed Lite on validation (5.17 vs 2.28). This measures, per scene type, how often the M picked tokens are the
true ones (within one token), the presence at the true tokens against the best other token, and GOSPA of its network
and of its readout, overall and on the scenes it picked right; Lite (deployed, same domain) beside it. Scenes: the
training generator's recipe (retrain_150.build_set's draws: one source, independent pair, coherent pair) on seed SEED,
never the bench. Synthetic domain, CPU.

    python deck/swincaps_swin_diag.py [checkpoint ...]  -> data/simulations/results/swincaps_swin_diag.json (merged by name)
"""
import sys, os, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np, torch
from src.config.simulation_config import load_simulation_config
from src.system_model import SystemModel
from src.models import ModelGenerator
from deck.doa_scenes import make_scene, draw_angles, RHO_PARTIAL, POWER_IMBALANCE, gospa_sets

SEED = 202                     # retrain_150's validation seed (its own draws differ: this is a fresh set on that recipe)
N_PER = 300                    # scenes per type
GAPS = (15.0, 25.0)            # pairs: the gap drawn as in retrain_150.build_set
HIT_TOK = 1                    # a pick counts as right within this many tokens of the true one
OUT = "data/simulations/results/swincaps_swin_diag.json"
WFS = sys.argv[1:] or ["doaswin_150MHz_synth_run1.pt", "doaswin_150MHz_synth.pt"]

cfg = load_simulation_config("src/config/subspaceNet.yaml"); cfg.system_model.M = 2
SM = SystemModel(cfg.system_model)
steer = lambda a: np.asarray(SM.steering_vec(float(np.deg2rad(a))))
build = lambda mt: ModelGenerator().set_model_type(mt).set_system_model(SM).set_model_params({}).set_model().model.eval()
lite = build("DoAFormerLite")
lite.load_state_dict(torch.load("data/weights/doaformerlite_150MHz_synth.pt", map_location="cpu"), strict=False)


def scenes(kind):
    rng = np.random.default_rng(SEED + {"single": 0, "independent": 1, "coherent": 2}[kind])
    xs, gts, gaps = [], [], []
    for _ in range(N_PER):
        if kind == "single":
            gt = draw_angles(rng, 1); rho, pw, gap = 0.0, None, 0.0
        else:
            gap = GAPS[int(rng.random() >= 0.5)]
            gt = draw_angles(rng, 2, gap_deg=gap)
            rho, pw = (RHO_PARTIAL, None) if kind == "coherent" else (0.0, [float(rng.uniform(*POWER_IMBALANCE)), 1.0])
        x, _ = make_scene(steer, gt, rng, T=int(SM.params.T), rho=rho, powers=pw)
        xs.append(x); gts.append(np.sort(gt)); gaps.append(gap)
    return torch.tensor(np.stack(xs), dtype=torch.complex128), np.stack(gts), np.array(gaps)


def gospa(E, G, sel=None):
    sel = np.ones(len(G), bool) if sel is None else sel
    return float(np.sqrt(np.mean([gospa_sets(e, t) ** 2 for e, t, s in zip(E, G, sel) if s])))


def run(m, X, M):
    with torch.no_grad():
        m.use_map = False
        net = np.rad2deg(m(X, M)[0].numpy())
        m.use_map = True
        return net, np.rad2deg(m(X, M)[0].numpy())


out = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
data = {k: scenes(k) for k in ("single", "independent", "coherent")}
for wf in WFS:
    sw = build("DoASwin")
    r = sw.load_state_dict(torch.load("data/weights/" + wf, map_location="cpu"), strict=False)
    assert not r.missing_keys, r.missing_keys
    res = {}
    for kind, (X, G, gp) in data.items():
        M = G.shape[1]
        with torch.no_grad():
            pres, mu_t, sig_t, _ = sw.net(sw.spectra(X, M))
        k_true = sw.target_tokens(torch.deg2rad(torch.tensor(G))).numpy()
        p = pres.clone(); p[:, sw.net.n_valid:] = float("-inf")
        ar, pick = torch.arange(p.shape[1]), []
        for _ in range(M):                                     # DoASwin.propose's greedy pick, its token indices
            k = p.argmax(1); pick.append(k)
            p = p.masked_fill((ar[None] - k[:, None]).abs() < sw.net.min_sep_tok, float("-inf"))
        pick = torch.sort(torch.stack(pick, 1), 1).values.numpy()
        hit = (np.abs(pick - np.sort(k_true, 1)) <= HIT_TOK).all(1)
        other = torch.sigmoid(pres[:, :sw.net.n_valid]).scatter(1, torch.tensor(k_true), 0.0).max(1).values
        s_net, s_map = run(sw, X, M)
        l_net, l_map = run(lite, X, M)
        res[kind] = dict(n=len(G), hit=float(hit.mean()),
                         pres_true=float(torch.sigmoid(pres.gather(1, torch.tensor(k_true))).mean()),
                         pres_other=float(other.mean()),
                         swin_net=gospa(s_net, G), swin_map=gospa(s_map, G), lite_net=gospa(l_net, G), lite_map=gospa(l_map, G),
                         swin_net_hit=gospa(s_net, G, hit), swin_map_hit=gospa(s_map, G, hit),
                         lite_map_hit=gospa(l_map, G, hit),
                         hit_by_gap={f"{g:g}": float(hit[gp == g].mean()) for g in GAPS} if M > 1 else None,
                         swin_map_by_gap={f"{g:g}": gospa(s_map, G, gp == g) for g in GAPS} if M > 1 else None,
                         lite_map_by_gap={f"{g:g}": gospa(l_map, G, gp == g) for g in GAPS} if M > 1 else None)
        print(wf, kind, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[kind].items()}, flush=True)
    out[wf] = res
# Forward-backward averaging (the classic fix for coherent pairs on a ULA) needs a conjugate-symmetric manifold,
# a(theta) = e^{j phi} J a(theta)^*: measured here on the input grid, relative to ||a||, after the best common phase.
Jx = np.eye(int(SM.params.N))[::-1]
asym = []
for th in np.arange(sw.net.lo_deg, -sw.net.lo_deg + 1e-9, sw.net.bin_deg):
    a = np.asarray(SM.steering_vec(float(np.deg2rad(th)))).ravel()
    b = Jx @ a.conj()
    asym.append(np.linalg.norm(a - np.vdot(b, a) / abs(np.vdot(b, a)) * b) / np.linalg.norm(a))
out["meta"] = dict(seed=SEED, n_per=N_PER, hit_tok=HIT_TOK, lite="doaformerlite_150MHz_synth.pt",
                   fb_asym_median=float(np.median(asym)), fb_asym_max=float(np.max(asym)))
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
print("SAVED", OUT)
