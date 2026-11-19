"""DU-MFOCUSS: the bench's MFOCUSS unrolled, with a learned factor on its lambda and p at every layer.

Each layer is one iteration of cArray.MFOCUSS_Core exactly as src/methods_pack/hof_doa.py ports it
(RMS-15 input, ML-spectrum gamma start, static pruning, the sqrt(S)/(S + sqrt(lambda)) update, mu
renormalization, the dfro stop rule), read out by the same peak search. The ONLY change is that
layer k multiplies the lambda and p that MFOCUSS itself would use on this scene (HofDOA.mfocuss_schedules:
the Lambda stage's pick for one source, the bench's pair lambda for two) by learned factors, separately
for one source and for a pair (the bench gives the count).

The factors are smooth in k: log(factor) is a cosine series in k with n_basis coefficients, for lambda
and for p. All coefficients zero gives factor 1 at every layer, so the untrained network IS the
MFOCUSS it wraps, bit for bit -- whichever lambda that MFOCUSS picks.

Training cannot use backpropagation: pruning removes atoms for good, and once one atom is left the
peak-normalized spectrum is one-hot, so every gradient is zero. The coefficients are trained instead
by a gradient-free evolution strategy on the bench's own error (deck/train_du_hof.py).
"""
import json
import numpy as np

from src.methods_pack.hof_doa import HofDOA


class DUHofMFOCUSS:
    """Unrolled MFOCUSS with learned per-layer factors on its (lambda, p), for M = 1 and M >= 2."""

    REGIMES = (1, 2)                  # schedule set used for one source / for two or more

    def __init__(self, hof: HofDOA, n_basis=6, p_max=1.0):
        self.hof = hof                # the MFOCUSS this network unrolls, configured as the bench runs it
        self.K = hof.max_iters
        self.n_basis = int(n_basis)
        self.p_max = float(p_max)     # FOCUSS's diversity measure is defined for p <= 1
        k = np.arange(self.K)
        self.basis = np.cos(np.pi * np.arange(self.n_basis)[None, :] * k[:, None] / max(self.K - 1, 1))
        self.theta = {m: np.zeros((2, self.n_basis)) for m in self.REGIMES}   # rows: log-lambda, log-p

    @staticmethod
    def regime(M):
        return 1 if M <= 1 else 2

    def factors(self, M, theta=None):
        """The learned per-layer factors on lambda and on p. theta = 0 gives 1 at every layer."""
        th = self.theta[self.regime(M)] if theta is None else np.asarray(theta, float).reshape(2, -1)
        return np.exp(self.basis @ th[0]), np.exp(self.basis @ th[1])

    def schedules(self, x, M, theta=None):
        """(lambda_k, p_k) for the K layers on scene x: MFOCUSS's own schedule times the factors."""
        lam0, p0 = self.hof.mfocuss_schedules(x, M)
        f_lam, f_p = self.factors(M, theta)
        return lam0 * f_lam, np.minimum(p0 * f_p, self.p_max)

    def __call__(self, x, M, theta=None):
        """DOAs (deg) of one scene x [N, L]; the spectrum stays on self.hof.last_spectrum."""
        lam, p = self.schedules(x, M, theta)
        return self.hof.mfocuss(x, M, lam, p)

    @property
    def last_spectrum(self):
        return self.hof.last_spectrum

    @property
    def last_grid(self):
        return self.hof.last_grid

    def anchor(self):
        """The lambda rule of the wrapped MFOCUSS: the learned factors are only valid on this rule."""
        return {"pair_lambda": self.hof.pair_lambda, "lambda_stage": self.hof.lambda_stage}

    def save(self, path):
        json.dump({"theta": {str(m): self.theta[m].tolist() for m in self.REGIMES},
                   "n_basis": self.n_basis, "p_max": self.p_max, "K": self.K, "anchor": self.anchor()},
                  open(path, "w"), indent=1)

    def load(self, path):
        d = json.load(open(path))
        if d["n_basis"] != self.n_basis or d["K"] != self.K:
            raise ValueError(f"{path}: schedule shape {d['K']}x{d['n_basis']} != {self.K}x{self.n_basis}")
        if d.get("anchor") != self.anchor():                 # factors trained on another lambda rule: retrain
            raise ValueError(f"{path}: trained on MFOCUSS lambda rule {d.get('anchor')}, "
                             f"this MFOCUSS uses {self.anchor()}")
        self.theta = {int(m): np.asarray(v, float) for m, v in d["theta"].items()}
        self.p_max = float(d["p_max"])
        return self
