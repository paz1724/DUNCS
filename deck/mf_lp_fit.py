"""Fit the two per-scene MFOCUSS (lambda, p) estimators of src/methods_pack/lp_estimator.py and compare them
(Task 70, 2026-12-22).

Data: mf_lp_sweep.py's GOSPA and MAP of every training / validation scene at every (lambda, p) of its grid.
Loss: squared GOSPA, so a mean over scenes is the bench's (RMS) GOSPA squared. Every scene type (single, reuse15,
reuse25, multipath15, multipath25) weighs the same within its regime, as each is one bench cell.

  tree (gridded):  Hof's lambda_rule learner (cLambdaRegressor.Train_lambda_rule; lf_policy.Tree of the 2026-11-23
                   study) with (lambda, p) pairs as the choices: splits on candidate quantile cuts cut the summed best
                   loss; a leaf takes its lowest mean loss, but keeps the regime's default (its best fixed pair) unless
                   a bootstrap of its scenes confirms the gain; ties go to the pair nearest the default. Depth is picked
                   on the validation scenes (the shallower on a tie).
  net (gridless):  per regime, features -> NET_HIDDEN tanh -> 2, mapped into the grid's box in (logit lambda, logit
                   p); trained by Adam on the bilinear interpolation of each scene's loss surface, starting at the
                   regime's default; the validation loss picks the step. It is then scored by running MFOCUSS at its
                   own (off-grid) outputs on the validation scenes, not by the interpolation.

Yardsticks on the validation scenes: Hof's lambda (the rule, and the retired table), the best fixed pair per regime,
k nearest neighbours (KNN_K, on the standardized features) and the per-scene best grid pair (an oracle: it reads the
truth).

Writes data/weights/mf_lp_{tree,net}_<domain>.json and data/simulations/results/mf_lp_fit.json.
Usage: python deck/mf_lp_fit.py [--smoke]
"""
import sys, os, json, time
os.environ["EVAL150_FITTING"] = "1"                        # eval_150: skip the tuned MFOCUSS and DU weights
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
import numpy as np
from multiprocessing import Pool

SMOKE = "--smoke" in sys.argv
SFX = "_smoke" if SMOKE else ""
DOMAINS = ("synth",) if SMOKE else ("synth", "datasim")     # the smoke sweep is synthetic only
SWEEP = "data/simulations/results/mf_lp_sweep_{}" + SFX + ".npz"
REPORT = f"data/simulations/results/mf_lp_fit{SFX}.json"
KINDS = ("single", "reuse15", "reuse25", "multipath15", "multipath25")
TREE_DEPTHS = (1, 2, 3, 4)
TREE_MIN_LEAF, TREE_N_CAND = (10, 10) if SMOKE else (60, 30)   # Hof's lambda_rule settings (minLeaf 60, nCand 30)
BOOT, BOOT_CONF, BOOT_SEED = 200, 0.9, 0                       # Hof's leaf gate (nBoot 200, bootConf 0.9, seed 0)
NET_HIDDEN = 16
NET_STEPS, NET_LR, NET_WD, NET_EVAL_EVERY, NET_SEED = (200 if SMOKE else 3000), 1e-2, 1e-4, 25, 0
NET_INIT_EDGE = 0.03          # the start sits this far (as a share of the box) inside an edge: a sigmoid AT the edge
                              # would have no gradient to leave it
Z_CLIP = 5.0                  # standardized features are clipped to +/- this (rare outliers)
KNN_K = 25
TIE_REL = 0.01                # the net is chosen unless the tree is better by more than this share (it is continuous,
                              # as DU-MFOCUSS's map)
WORKERS = int(os.environ.get("LP_WORKERS", max(1, (os.cpu_count() or 2) - 4)))


def logit(v):
    return np.log(v) - np.log1p(-v)


def kind_weights(kind):
    """Each scene type weighs the same (its scenes share 1)."""
    w = np.ones(len(kind))
    for k in np.unique(kind):
        w[kind == k] = 1.0 / np.sum(kind == k)
    return w / w.mean()


# ---------------------------------------------------------------- tree (gridded)
def cand_cuts(x, n_cand):
    """lf_policy.cand_cuts: midpoints between consecutive distinct sorted values at the k / n_cand positions."""
    xs = np.unique(x[~np.isnan(x)])
    m = len(xs)
    if m < 2:
        return np.array([])
    out = [0.5 * (xs[i - 1] + xs[i]) for i in ((k * m) // n_cand for k in range(1, n_cand)) if 1 <= i <= m - 1]
    return np.unique(np.array(out))


class PairTree:
    """lf_policy.Tree with (lambda, p) pairs (flattened grid index j) as the leaf choices."""

    def __init__(self, depth, shape, j_def):
        self.depth, self.shape, self.j_def = depth, shape, j_def
        ij = np.array(np.unravel_index(np.arange(np.prod(shape)), shape)).T
        self.dist = np.abs(ij - np.array(np.unravel_index(j_def, shape))).sum(1)   # grid steps from the default
        self.rng = np.random.default_rng(BOOT_SEED)

    def leaf(self, L, w):
        """lf_policy.leaf_lambda: the lowest weighted mean loss, gated by a bootstrap against the default."""
        m = (w[:, None] * L).sum(0) / w.sum()
        best = np.flatnonzero(np.isclose(m, m.min(), rtol=0, atol=1e-12))
        j = best[np.argmin(self.dist[best])]
        if j == self.j_def or m[self.j_def] - m[j] <= 0:
            return self.j_def
        idx = self.rng.integers(0, len(L), size=(BOOT, len(L)))
        ww = w[idx]
        d = (ww * (L[idx, self.j_def] - L[idx, j])).sum(1) / ww.sum(1)
        return j if (d > 0).mean() >= BOOT_CONF else self.j_def

    @staticmethod
    def cost(L, w):
        return ((w[:, None] * L).sum(0)).min()

    def grow(self, X, L, w, d=0):
        node = {"j": self.leaf(L, w), "n": len(L)}
        if d >= self.depth or len(L) < 2 * TREE_MIN_LEAF:
            return node
        base, best = self.cost(L, w), (0.0, None, None)
        for f in range(X.shape[1]):
            for c in cand_cuts(X[:, f], TREE_N_CAND):
                le = X[:, f] <= c
                if le.sum() < TREE_MIN_LEAF or (~le).sum() < TREE_MIN_LEAF:
                    continue
                v = base - self.cost(L[le], w[le]) - self.cost(L[~le], w[~le])
                if v > best[0]:
                    best = (v, f, c)
        if best[1] is None:
            return node
        _, f, c = best
        le = X[:, f] <= c
        return {**node, "f": f, "c": float(c), "L": self.grow(X[le], L[le], w[le], d + 1),
                "R": self.grow(X[~le], L[~le], w[~le], d + 1)}

    @staticmethod
    def flat(root):
        """Hof's lambda_rule arrays: feature (-1 = leaf), threshold, left, right, choice j, n."""
        out = {k: [] for k in ("feature", "threshold", "left", "right", "j", "n")}

        def add(nd):
            i = len(out["n"])
            for k in out:
                out[k].append(None)
            out["n"][i], out["j"][i] = nd["n"], int(nd["j"])
            if "f" in nd:
                out["feature"][i], out["threshold"][i] = int(nd["f"]), nd["c"]
                out["left"][i] = add(nd["L"])
                out["right"][i] = add(nd["R"])
            else:
                out["feature"][i], out["left"][i], out["right"][i] = -1, -1, -1
            return i
        add(root)
        return out

    @staticmethod
    def predict(flat, X):
        out = np.empty(len(X), int)
        for i, x in enumerate(X):
            k = 0
            while flat["feature"][k] >= 0:
                k = flat["left"][k] if x[flat["feature"][k]] <= flat["threshold"][k] else flat["right"][k]
            out[i] = flat["j"][k]
        return out


# ---------------------------------------------------------------- net (gridless)
def bilinear(S, ug, vg, u, v):
    """S [n, nu, nv] at (u[i], v[i]) per scene, bilinear on the (nonuniform) grid; u, v inside the grid's box."""
    import torch
    iu = torch.clamp(torch.searchsorted(ug, u.detach().contiguous()), 1, len(ug) - 1) - 1
    iv = torch.clamp(torch.searchsorted(vg, v.detach().contiguous()), 1, len(vg) - 1) - 1
    tu = (u - ug[iu]) / (ug[iu + 1] - ug[iu])
    tv = (v - vg[iv]) / (vg[iv + 1] - vg[iv])
    r = torch.arange(len(u))
    return ((1 - tu) * (1 - tv) * S[r, iu, iv] + tu * (1 - tv) * S[r, iu + 1, iv]
            + (1 - tu) * tv * S[r, iu, iv + 1] + tu * tv * S[r, iu + 1, iv + 1])


def fit_net(Xtr, Str, wtr, Xva, Sva, wva, ug, vg, start):
    """One regime's network; returns its weights (numpy) and the validation loss per evaluated step."""
    import torch
    torch.manual_seed(NET_SEED)
    mean, std = Xtr.mean(0), Xtr.std(0) + 1e-12
    Z = lambda X: torch.as_tensor(np.clip((X - mean) / std, -Z_CLIP, Z_CLIP), dtype=torch.float64)
    ztr, zva = Z(Xtr), Z(Xva)
    S_tr, S_va = (torch.as_tensor(S, dtype=torch.float64) for S in (Str, Sva))
    w_tr, w_va = (torch.as_tensor(w, dtype=torch.float64) for w in (wtr, wva))
    UG, VG = (torch.as_tensor(g, dtype=torch.float64) for g in (ug, vg))
    lo = torch.tensor([ug[0], vg[0]], dtype=torch.float64)
    hi = torch.tensor([ug[-1], vg[-1]], dtype=torch.float64)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], NET_HIDDEN), torch.nn.Tanh(),
                              torch.nn.Linear(NET_HIDDEN, 2)).double()
    frac = np.clip((np.array(start) - lo.numpy()) / (hi - lo).numpy(), NET_INIT_EDGE, 1 - NET_INIT_EDGE)
    with torch.no_grad():
        net[2].weight.zero_()
        net[2].bias.copy_(torch.as_tensor(logit(frac)))
    opt = torch.optim.Adam(net.parameters(), lr=NET_LR, weight_decay=NET_WD)

    def loss(z, S, w):
        uv = lo + (hi - lo) * torch.sigmoid(net(z))
        return (w * bilinear(S, UG, VG, uv[:, 0], uv[:, 1])).sum() / w.sum()
    best, hist = (np.inf, None, -1), []
    for step in range(NET_STEPS + 1):
        if step % NET_EVAL_EVERY == 0:
            with torch.no_grad():
                lv = float(loss(zva, S_va, w_va))
            hist.append((step, lv))
            if lv < best[0]:
                best = (lv, {k: v.detach().clone() for k, v in net.state_dict().items()}, step)
        if step == NET_STEPS:
            break
        opt.zero_grad()
        with torch.enable_grad():                          # eval_150 turns gradients off at import
            loss(ztr, S_tr, w_tr).backward()
        opt.step()
    sd = best[1]
    return {"mean": mean.tolist(), "std": std.tolist(), "W1": sd["0.weight"].numpy().tolist(),
            "b1": sd["0.bias"].numpy().tolist(), "W2": sd["2.weight"].numpy().tolist(),
            "b2": sd["2.bias"].numpy().tolist(), "lo": lo.numpy().tolist(), "hi": hi.numpy().tolist()}, best[2], hist


# ---------------------------------------------------------------- true scores of off-grid outputs
_W = {}


def _init(phasor, az, cone):
    from src.methods_pack.hof_doa import HofDOA
    _W["mf"] = HofDOA(phasor, az, cone)


def _run(args):
    from deck.doa_scenes import gospa_sets, score_scene, mean_angle_precision
    mf = _W["mf"]
    out = []
    for x, gt, lam, p in args:
        est = mf.mfocuss(x, len(gt), np.full(mf.max_iters, lam), np.full(mf.max_iters, p))
        out.append((gospa_sets(est, gt), mean_angle_precision(score_scene(est, gt)[3])))
    return out


def summary(g, a, kind, sel):
    """Per scene type: RMS GOSPA and mean MAP (%) over the selected scenes."""
    return {k: {"gospa": round(float(np.sqrt(np.mean(np.square(g[sel & (kind == k)])))), 4),
                "map_pct": round(100 * float(np.mean(a[sel & (kind == k)])), 3), "n": int(np.sum(sel & (kind == k)))}
            for k in KINDS if np.any(sel & (kind == k))}


def main():
    t0 = time.time()
    from src.methods_pack.lp_estimator import lp_file
    import deck.train_du_hof as TD
    E = TD._load_bench()
    rep = {"settings": {"tree_depths": TREE_DEPTHS, "tree_min_leaf": TREE_MIN_LEAF, "tree_n_cand": TREE_N_CAND,
                        "boot": BOOT, "boot_conf": BOOT_CONF, "net_hidden": NET_HIDDEN, "net_steps": NET_STEPS,
                        "net_lr": NET_LR, "net_wd": NET_WD, "knn_k": KNN_K, "tie_rel": TIE_REL,
                        "loss": "squared GOSPA (doa_scenes.gospa_sets), scene types weighted equally per regime"},
           "domains": {}}
    for dom in DOMAINS:
        d = np.load(SWEEP.format(dom), allow_pickle=False)
        lam_g, p_g, names = d["lam_grid"], d["p_grid"], [str(s) for s in d["feat_names"]]
        X, M, kind, split = d["feats"], d["M"], d["kind"].astype(str), d["split"].astype(str)
        G, A = d["gospa"], d["map"]
        shape = G.shape[1:]
        Lsq = (G ** 2).reshape(len(G), -1)
        Af = A.reshape(len(A), -1)
        ug, vg = logit(lam_g), logit(p_g)
        tr, va = split == "tr", split == "va"
        regime = np.where(M == 1, 1, 2)
        pick = {k: np.zeros(len(G), int) for k in ("fixed", "tree", "knn", "oracle")}
        net_lp = np.full((len(G), 2), np.nan)
        out = {"lam_grid": lam_g.tolist(), "p_grid": p_g.tolist(), "features": names, "regimes": {}}
        trees, nets = {}, {}
        for r in (1, 2):
            rtr, rva = tr & (regime == r), va & (regime == r)
            wtr, wva = kind_weights(kind[rtr]), kind_weights(kind[rva])
            mtr = (wtr[:, None] * Lsq[rtr]).sum(0) / wtr.sum()
            j_def = int(np.argmin(mtr))
            sel = regime == r
            pick["fixed"][sel] = j_def
            pick["oracle"][sel] = np.argmin(Lsq[sel], 1)
            # tree: depth on validation
            cands = []
            for depth in TREE_DEPTHS:
                t = PairTree(depth, shape, j_def)
                flat = t.flat(t.grow(X[rtr], Lsq[rtr], wtr))
                jv = t.predict(flat, X[rva])
                cands.append((float((wva * Lsq[rva][np.arange(rva.sum()), jv]).sum() / wva.sum()), depth, flat))
            vbest = min(c[0] for c in cands)
            lv, depth, flat = next(c for c in cands if c[0] <= vbest * (1 + 1e-12))   # the shallowest of the best
            pick["tree"][sel] = PairTree.predict(flat, X[sel])
            ij = [np.unravel_index(j, shape) for j in flat["j"]]
            trees[str(r)] = {"feature": flat["feature"], "threshold": flat["threshold"], "left": flat["left"],
                             "right": flat["right"], "lam": [float(lam_g[i]) for i, _ in ij],
                             "p": [float(p_g[j]) for _, j in ij], "n": flat["n"]}
            # kNN yardstick
            mu, sd = X[rtr].mean(0), X[rtr].std(0) + 1e-12
            Ztr, Zall = (X[rtr] - mu) / sd, (X[sel] - mu) / sd
            nn = np.argsort(((Zall[:, None, :] - Ztr[None, :, :]) ** 2).sum(-1), 1)[:, :KNN_K]
            pick["knn"][sel] = np.argmin(Lsq[rtr][nn].mean(1), 1)
            # net
            S = G.reshape(len(G), *shape) ** 2
            start = (ug[j_def // shape[1]], vg[j_def % shape[1]])
            w_net, step, hist = fit_net(X[rtr], S[rtr], wtr, X[rva], S[rva], wva, ug, vg, start)
            nets[str(r)] = w_net
            from src.methods_pack.lp_estimator import LpNet
            est = LpNet({"features": names, "z_clip": Z_CLIP, "nets": {str(r): w_net}})
            net_lp[sel] = [est.predict(dict(zip(names, x)), 1 if r == 1 else 2) for x in X[sel]]
            out["regimes"][str(r)] = {
                "default": {"lambda": float(lam_g[j_def // shape[1]]), "p": float(p_g[j_def % shape[1]])},
                "tree_depth": depth, "tree_val_loss_by_depth": {c[1]: round(c[0], 4) for c in cands},
                "net_best_step": step, "net_val_hist": [(s, round(v, 4)) for s, v in hist[:: max(1, len(hist) // 20)]]}
        # write the two estimators
        for kname, body in (("tree", {"trees": trees}), ("net", {"nets": nets, "z_clip": Z_CLIP})):
            path = lp_file(kname, dom).replace(".json", f"{SFX}.json")
            json.dump({"kind": kname, "domain": dom, "features": names, **body,
                       "trained": time.strftime("%Y-%m-%d %H:%M"), "sweep": SWEEP.format(dom),
                       "fit": "deck/mf_lp_fit.py"}, open(path, "w"), indent=1)
        # the net's TRUE score: MFOCUSS at its own outputs on the validation scenes
        TD.DATASIM, TD.N_TR, TD.N_VA = dom == "datasim", int(tr.sum()), int(va.sum())
        _, VA = TD.build_sets(E)
        assert all(np.allclose(np.sort(gt), d["gt"][tr.sum() + i][:len(gt)]) for i, (_, gt, _) in enumerate(VA))
        iva = np.flatnonzero(va)
        jobs = [(x, gt, *net_lp[i]) for (x, gt, _), i in zip(VA, iva)]
        with Pool(WORKERS, initializer=_init, initargs=(E.HOF_PHASOR, E.HOF_AZ, E.FRONT[1])) as pool:
            res = [r for ch in pool.map(_run, [jobs[i:i + 20] for i in range(0, len(jobs), 20)]) for r in ch]
        g_net, a_net = np.full(len(G), np.nan), np.full(len(G), np.nan)
        g_net[iva], a_net[iva] = np.array(res).T
        rows = {"Hof rule (bench's Hof raw)": (d["hof_rule"][:, 0], d["hof_rule"][:, 1]),
                "retired table": (d["hof_table"][:, 0], d["hof_table"][:, 1])}
        for k in ("fixed", "tree", "knn", "oracle"):
            rows[k] = (G.reshape(len(G), -1)[np.arange(len(G)), pick[k]], Af[np.arange(len(G)), pick[k]])
        rows["net"] = (g_net, a_net)
        out["val"] = {k: summary(g, a, kind, va) for k, (g, a) in rows.items()}
        out["net_lp_val"] = {"lambda_pct": np.percentile(net_lp[va, 0], [5, 50, 95]).round(5).tolist(),
                             "p_pct": np.percentile(net_lp[va, 1], [5, 50, 95]).round(4).tolist()}
        rep["domains"][dom] = out
        print(f"[{dom}] validation RMS GOSPA / MAP % ({time.time() - t0:.0f} s)", flush=True)
        for k, s in out["val"].items():
            print(f"  {k:28s} " + "  ".join(f"{kk} {v['gospa']:.2f}/{v['map_pct']:.1f}" for kk, v in s.items()),
                  flush=True)
    score = {k: float(np.mean([rep["domains"][dm]["val"][k][kk]["gospa"] for dm in DOMAINS for kk in KINDS
                               if kk in rep["domains"][dm]["val"][k]])) for k in ("tree", "net")}
    rep["mean_val_gospa"] = score
    rep["winner"] = "net" if score["net"] <= score["tree"] * (1 + TIE_REL) else "tree"
    json.dump(rep, open(REPORT, "w"), indent=1)
    print(f"mean validation GOSPA: tree {score['tree']:.3f}, net {score['net']:.3f} -> winner {rep['winner']} | "
          f"wrote {REPORT} | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
