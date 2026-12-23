"""Per-scene (lambda, p) estimators for MFOCUSS (Task 70, 2026-12-22).

Both read a scene's data features (HofDOA.scene_features: Hof's Lambda features that change with the data) and the
source count M, and return one lambda and one p, held constant over MFOCUSS's iterations (its convergence condition
still ends the run). Both are fitted (deck/mf_lp_fit.py) to the bench's metric: the lowest mean squared GOSPA
(doa_scenes.gospa_sets) over each scene's sweep of (lambda, p) on a grid (deck/mf_lp_sweep.py).

  "tree" (gridded):  Hof's loss-aware lambda_rule learner (cLambdaRegressor.Train_lambda_rule) with a (lambda, p)
                     pair as each leaf's choice: one small tree per regime; a leaf keeps the regime's best fixed pair
                     unless a bootstrap of its scenes confirms the gain. Its output is a grid point.
  "net"  (gridless): a small network per regime (features -> NET_HIDDEN tanh units -> 2 outputs), trained on each
                     scene's squared-GOSPA surface over the grid (bilinear in logit lambda, logit p). Its output is any
                     point of the grid's box, so lambda and p stay inside (0, 1).

A regime is one source (M = 1) or more (M >= 2), as DU-MFOCUSS's. HofDOA(lp_estimator=load(kind, domain)) runs
MFOCUSS with an estimator; eval_150.LP_ESTIMATOR switches between the two.
"""
import hashlib
import json
import numpy as np

LP_KINDS = ("tree", "net")
WEIGHTS_DIR = "data/weights"


def lp_file(kind, domain):
    """The fitted estimator of one kind for one training domain ("synth" or "datasim")."""
    return f"{WEIGHTS_DIR}/mf_lp_{kind}_{domain}.json"


def regime(M):
    return 1 if M == 1 else 2


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class LpTree:
    """The gridded estimator: per regime, a tree in Hof's lambda_rule format (0-based children, feature -1 = leaf,
    x <= threshold goes left) whose leaves hold a (lambda, p) pair."""

    def __init__(self, d):
        self.features = list(d["features"])
        self.trees = {int(m): t for m, t in d["trees"].items()}

    def predict(self, feats, M):
        t = self.trees[regime(M)]
        k = 0
        while t["feature"][k] >= 0:
            k = t["left"][k] if feats[self.features[t["feature"][k]]] <= t["threshold"][k] else t["right"][k]
        return t["lam"][k], t["p"][k]


class LpNet:
    """The gridless estimator: per regime, z = clip((f - mean) / std), h = tanh(W1 z + b1), o = W2 h + b2; then
    logit lambda = lo + (hi - lo) sigmoid(o_1) and logit p likewise, inside the training grid's box."""

    def __init__(self, d):
        self.features = list(d["features"])
        self.z_clip = float(d["z_clip"])
        self.nets = {int(m): {k: np.asarray(v, float) for k, v in n.items()} for m, n in d["nets"].items()}

    def predict(self, feats, M):
        n = self.nets[regime(M)]
        f = np.array([feats[k] for k in self.features], float)
        z = np.clip((f - n["mean"]) / n["std"], -self.z_clip, self.z_clip)
        o = n["W2"] @ np.tanh(n["W1"] @ z + n["b1"]) + n["b2"]
        u = n["lo"] + (n["hi"] - n["lo"]) * _sigmoid(o)              # (logit lambda, logit p)
        return float(_sigmoid(u[0])), float(_sigmoid(u[1]))


def load(kind, domain, path=None):
    """The fitted estimator of `kind` ("tree" or "net") for `domain`; .kind and .sha name the file it came from."""
    if kind not in LP_KINDS:
        raise ValueError(f"lp estimator {kind!r} not in {LP_KINDS}")
    path = path or lp_file(kind, domain)
    raw = open(path, "rb").read()
    d = json.loads(raw)
    if d.get("kind") != kind:
        raise ValueError(f"{path} holds a {d.get('kind')!r} estimator, not {kind!r}")
    est = (LpTree if kind == "tree" else LpNet)(d)
    est.kind, est.domain, est.path, est.sha = kind, domain, path, hashlib.sha256(raw).hexdigest()[:12]
    return est
