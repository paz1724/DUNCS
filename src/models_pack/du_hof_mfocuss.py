"""DU-MFOCUSS: the bench's MFOCUSS unrolled, with a learned shift on its lambda and p at every layer.

Each layer is one iteration of cArray.MFOCUSS_Core exactly as src/methods_pack/hof_doa.py ports it
(RMS-15 input, ML-spectrum gamma start, static pruning, the sqrt(S)/(S + sqrt(lambda)) update, mu
renormalization, the dfro stop rule), read out by the same peak search. The ONLY change is that
layer k moves the lambda and p that MFOCUSS itself would use on this scene (HofDOA.mfocuss_schedules:
the Lambda stage's pick for one source, the bench's pair lambda for two) by learned shifts, separately
for one source and for a pair (the bench gives the count).

lambda and p are bounds-checked: both lie strictly inside (0, 1) at every layer (2026-12-18, the user's
rule). The shift acts on their log-odds: v_k = sigmoid(logit(v0_k) + s_k), computed as
v0 e^s / (1 + v0 (e^s - 1)), so v_k stays inside (0, 1) whatever s_k is, and s_k = 0 gives v0_k exactly.
s_k = S tanh(u_k / S) keeps |s_k| <= S (s_max), so v_k never rounds to 0 or 1 in float64.
Until 2026-12-17 the form was v_k = v0_k e^{u_k} (p capped at 1): lambda reached 1e15 and p sat on the cap.

u_k, for lambda and for p, comes in one of two forms (the weight file says which):
  "logodds"  a cosine series in k with n_basis coefficients (2026-12-18);
  "converge" a monotone move from a start to an end value: u_k = C (a + (b - a) sigmoid((k - c) / w)),
             c = (K - 1) sigmoid(c'), w = W e^{w'}, coefficients (a, b, c', w') (2026-12-18, the user's option B:
             each parameter converges to one value per regime instead of oscillating). C = conv_scale,
             W = conv_width.
All coefficients zero gives s = 0 at every layer, so the untrained network IS the MFOCUSS it wraps, bit for
bit -- whichever lambda that MFOCUSS picks.

Training cannot use backpropagation: pruning removes atoms for good, and once one atom is left the
peak-normalized spectrum is one-hot, so every gradient is zero. The coefficients are trained instead
by a gradient-free evolution strategy on the bench's own error (deck/train_du_hof.py).
"""
import json
import numpy as np
from scipy.special import expit

from src.methods_pack.hof_doa import HofDOA


class DUHofMFOCUSS:
    """Unrolled MFOCUSS with learned per-layer log-odds shifts on its (lambda, p), for M = 1 and M >= 2."""

    REGIMES = (1, 2)                  # schedule set used for one source / for two or more
    FORMS = ("logodds", "converge")   # the shift forms a weight file may hold (load() refuses any other)
    FORM = FORMS[0]                   # the default form
    CONV_COEFS = 4                    # converge form, per variable: start, end, transition layer, width

    def __init__(self, hof: HofDOA, n_basis=6, s_max=20.0, form=FORM, conv_scale=5.0, conv_width=5.0):
        self.hof = hof                # the MFOCUSS this network unrolls, configured as the bench runs it
        self.K = hof.max_iters
        self.n_basis = int(n_basis)
        self.s_max = float(s_max)     # |log-odds shift| bound: e^-20 keeps lambda, p >= ~1e-13 and <= 1 - ~1e-11
        self.conv_scale = float(conv_scale)   # converge form: log-odds shift per unit of its start / end coefficient
        self.conv_width = float(conv_width)   # converge form: transition width in layers at width coefficient 0
        k = np.arange(self.K)
        self.basis = np.cos(np.pi * np.arange(self.n_basis)[None, :] * k[:, None] / max(self.K - 1, 1))
        self.set_form(form)

    def set_form(self, form):
        if form not in self.FORMS:
            raise ValueError(f"unknown DU shift form {form!r}; known: {self.FORMS}")
        self.form = form
        self.theta = {m: np.zeros((2, self.n_coef)) for m in self.REGIMES}   # rows: lambda's, p's coefficients

    @property
    def n_coef(self):
        """Coefficients per variable (lambda or p) and regime."""
        return self.n_basis if self.form == "logodds" else self.CONV_COEFS

    def raw_shift(self, th):
        """u_k over the K layers for one variable's coefficients (before the tanh bound)."""
        if self.form == "logodds":
            return self.basis @ th
        a, b, c, w = th
        mid = (self.K - 1) * expit(c)
        return self.conv_scale * (a + (b - a) * expit((np.arange(self.K) - mid) / (self.conv_width * np.exp(w))))

    @staticmethod
    def regime(M):
        return 1 if M <= 1 else 2

    def shifts(self, M, theta=None):
        """The learned per-layer log-odds shifts on lambda and on p, each in [-s_max, s_max]. theta = 0 gives 0."""
        th = self.theta[self.regime(M)] if theta is None else np.asarray(theta, float).reshape(2, -1)
        return tuple(self.s_max * np.tanh(self.raw_shift(th[i]) / self.s_max) for i in (0, 1))

    @staticmethod
    def bounded(v0, s):
        """sigmoid(logit(v0) + s) for v0 in (0, 1): inside (0, 1) for any finite s, and exactly v0 at s = 0."""
        v0 = np.asarray(v0, float)
        if np.any(v0 <= 0) or np.any(v0 >= 1):
            raise ValueError(f"MFOCUSS's own schedule must lie inside (0, 1); got {v0.min():g} to {v0.max():g}")
        return v0 * np.exp(s) / (1.0 + v0 * np.expm1(s))

    def schedules(self, x, M, theta=None):
        """(lambda_k, p_k) for the K layers on scene x: MFOCUSS's own schedule, shifted in log-odds."""
        lam0, p0 = self.hof.mfocuss_schedules(x, M)
        s_lam, s_p = self.shifts(M, theta)
        return self.bounded(lam0, s_lam), self.bounded(p0, s_p)

    def __call__(self, x, M, theta=None, trace=None):
        """DOAs (deg) of one scene x [N, L]; the spectrum stays on self.hof.last_spectrum.
        trace: an empty list to receive the per-layer record (HofDOA.mfocuss), or None."""
        lam, p = self.schedules(x, M, theta)
        return self.hof.mfocuss(x, M, lam, p, trace=trace)

    @property
    def last_spectrum(self):
        return self.hof.last_spectrum

    @property
    def last_grid(self):
        return self.hof.last_grid

    def anchor(self):
        """The lambda rule of the wrapped MFOCUSS: the learned shifts are only valid on this rule. Since 2026-12-22 it
        also names the Lambda stage's model (unless it is the retired table, which older weights were trained on)
        and, when MFOCUSS reads a per-scene (lambda, p) estimator, that estimator's kind, domain and file hash."""
        a = {"pair_lambda": self.hof.pair_lambda, "lambda_stage": self.hof.lambda_stage}
        if self.hof.lambda_model != "threshold":
            a["lambda_model"] = self.hof.lambda_model
        lp = self.hof.lp_estimator
        if lp is not None:
            a["lp_estimator"] = {"kind": lp.kind, "domain": lp.domain, "sha": lp.sha}
        return a

    def save(self, path):
        json.dump({"theta": {str(m): self.theta[m].tolist() for m in self.REGIMES}, "form": self.form,
                   "n_basis": self.n_basis, "s_max": self.s_max, "K": self.K, "anchor": self.anchor(),
                   **({"conv_scale": self.conv_scale, "conv_width": self.conv_width} if self.form == "converge" else {})},
                  open(path, "w"), indent=1)

    def load(self, path):
        d = json.load(open(path))
        if d.get("form") not in self.FORMS:                  # the factor form (before 2026-12-18) broke (0, 1)
            raise ValueError(f"{path}: weights in the {d.get('form', 'factor')} form, this DU uses {self.FORMS}: "
                             f"convert them (factor_theta_to_logodds) or retrain")
        if d["n_basis"] != self.n_basis or d["K"] != self.K:
            raise ValueError(f"{path}: schedule shape {d['K']}x{d['n_basis']} != {self.K}x{self.n_basis}")
        self.set_form(d["form"])
        if self.form == "converge":
            self.conv_scale, self.conv_width = float(d["conv_scale"]), float(d["conv_width"])
        if d.get("anchor") != self.anchor():                 # shifts trained on another lambda rule: retrain
            raise ValueError(f"{path}: trained on MFOCUSS lambda rule {d.get('anchor')}, "
                             f"this MFOCUSS uses {self.anchor()}")
        self.theta = {int(m): np.asarray(v, float) for m, v in d["theta"].items()}
        self.s_max = float(d["s_max"])
        return self


def factor_theta_to_logodds(theta_old, basis, lam0, p0, s_max, p_max=1.0, clip=0.95):
    """Re-express a factor-form theta (lambda = lam0 e^{B th_lam}, p = min(p0 e^{B th_p}, p_max); before
    2026-12-18) in the bounded log-odds form, for a warm start. Each old schedule is pulled inside (0, 1);
    the new coefficients minimize the squared log-ratio of new to old values over the layers (the
    factor form's own scale), from the least-squares fit of the tanh-inverted log-odds shift (held to
    clip * s_max). lam0, p0: the reference schedule values the old factors multiplied."""
    from scipy.optimize import least_squares
    th = np.asarray(theta_old, float).reshape(2, -1)
    out = np.zeros_like(th)
    logit = lambda v: np.log(v) - np.log1p(-v)
    tiny = np.finfo(float).tiny
    for i, (v0, cap) in enumerate(((lam0, np.inf), (p0, p_max))):
        target = np.clip(np.minimum(v0 * np.exp(basis @ th[i]), cap), tiny, 1.0)
        s = np.clip(logit(np.minimum(target, 1 - 1e-15)) - logit(v0), -clip * s_max, clip * s_max)
        u0 = np.linalg.lstsq(basis, s_max * np.arctanh(s / s_max), rcond=None)[0]
        new = lambda u: DUHofMFOCUSS.bounded(v0, s_max * np.tanh(basis @ u / s_max))
        out[i] = least_squares(lambda u: np.log(new(u)) - np.log(target), u0).x
    return out
