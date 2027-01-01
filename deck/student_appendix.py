"""The student decks' derivations (Task 78, 2026-12-27): the full algebra behind the equation steps.

The user (2026-12-27): "if there is and equation step that is not straight foreward then put a button with hyperlink to an
appendix that shows the full mathematical derivation and explanations".

DER  key -> D(title, lines, picture, caption, check). part and then: a derivation on several slides; `then` is the next one. A line is (title, equation, explanation), or (topic, step number) for a
     step of student_steps that the main slide leaves out. check() computes both sides of the result on the deck's own
     scenes, asserts that they agree, and returns the rows of the slide's table.
SYM  the symbols that only these slides use
"""
import time
import numpy as np
import interview_primer as PR
import build_interview_deck as IV
import eval_150 as E
import student_figs as SF
from student_blocks import ONE, TWO

SYM = {
    "ap_ts": (r"t_{\mathrm s}", "time in seconds", "s"),
    "ap_fc": (r"f_{\mathrm c}", "frequency of the wave", "Hz"),
    "ap_c0": (r"c_0", "speed of light", "m/s"),
    "ap_dt": (r"\Delta t_n", "how much earlier the wave reaches antenna $n$", "s"),
    "ap_sn": (r"s_n(t_{\mathrm s})", "the wave at antenna $n$ against time", "--"),
    "ap_zero": (r"\theta_{\mathrm{zero}}", "first angle at which the beam pattern is zero", "deg"),
    "ap_Pnn": (r"P^{\perp}_{nn'}", r"entry of $\mathbf P_A^{\perp}$ for antennas $n$ and $n'$", "--"),
    "ap_new": (r"\theta^{\mathrm{new}}_m", r"angle of source $m$ after the update", "deg"),
    "ap_n": (r"\mathbf n(\theta)", "the new part, scaled to length one", "--"),
    "ap_Pnew": (r"\mathbf P_{\mathrm{new}}(\theta)", "keeps what all sources together explain", "--"),
    "ap_wg": (r"\varpi_g", r"softmax weight of grid angle $g$ near the peak", "--"),
    "ap_soft": (r"s_{\mathrm{soft}}", r"softness: 5\,\% of the peak's height", "--"),
    "ap_lL": (r"\lambda_{\mathrm L}", "Lagrange multiplier: a number that the condition fixes", "power"),
    "ap_JL": (r"J_{\mathrm L}(\mathbf w)", "output power with the condition added", "power"),
    "ap_Xi": (r"\boldsymbol\Xi", r"leftover divided by $\lambda_k$, $N\times T$", "--"),
    "ap_Jf": (r"J_{\mathrm{few}}(\mathbf B)", "misfit plus a price per active row", "--"),
    "ap_lf": (r"\lambda_{\mathrm f}", "price of one active row", "--"),
    "ap_nu": (r"\nu", r"an eigenvalue of $\mathbf R_\alpha$, still unknown", "power"),
    "ap_bq": (r"q_b(b_g)", r"cost of one entry $b_g$ of the answer", "--"),
    "ap_Yt": (r"Y_t", r"the fingerprint times the snapshot: $\mathbf a^H\mathbf x_t$", "--"),
    "ap_pr1": (r"\Pr(\mathbf x_t\mid\theta,\alpha_t)", "probability of this snapshot for this angle and signal", "--"),
    "ap_pha": (r"\phi_\alpha", r"phase of the signal $\alpha_t$", "rad"),
    "ap_phh": (r"\hat\phi_\alpha", "the best phase of the signal", "rad"),
    "ap_phY": (r"\phi_Y", r"phase of $Y_t$", "rad"),
    "ap_gn": (r"\hat\alpha^{(n)}_t", r"antenna $n$'s own guess of the signal", "--"),
    "ap_wn": (r"w_n", r"weight of antenna $n$'s guess; all add up to 1", "--"),
    "ap_dal1": (r"\delta\alpha_t", "how far another signal is from the best one", "--"),
}


def D(title, lines, fig, cap, check, part="", then=None):
    return dict(title=title, lines=lines, fig=fig, cap=cap, check=check, part=part, then=then)


def slides(d):
    """[(slide, the number of its first step)] of a derivation: one, or more when the steps do not fit."""
    out = [(d, 1)]
    while out[-1][0]["then"]:
        q, at = out[-1]
        out.append((q["then"], at + len(q["lines"])))
    return out


# ================================================================ the numeric checks
pc = lambda v, d=2: f"{100 * v:.{d}f} %"
deg = lambda v, d=1: f"{v:.{d}f}°".replace("-", "−")
num = lambda v, d=3: f"{v:.{d}f}".replace("-", "−")
same = lambda a, b, tol=1e-9: abs(a - b) <= tol * max(1.0, abs(a), abs(b))
cov = lambda x: x @ x.conj().T / x.shape[1]
unit = SF.unit


def tiny(v):
    """A rounding error, in words."""
    assert abs(v) < 1e-8, v
    return "0 (rounding error)"


def _two():
    x, z = PR.D["x2"], PR.D["mlap"]
    return x, cov(x), float(np.trace(cov(x)).real)


def _steer(ang):
    return np.stack([E.steer(t) for t in np.atleast_1d(ang)], 1)


def c_delay():
    t = PR.D["gt1"][0]
    w = 4 * SF.Q * np.sin(np.deg2rad(t))
    ph = PR.D["ml"]["ph"][min(PR.D["ml"]["ph"], key=lambda v: abs(v - t))][4]
    a, b = (360 * w) % 360, ph % 360
    assert min(abs(a - b), 360 - abs(a - b)) < 40, (a, b)
    return [["Antenna 5, wave from " + deg(t), "Value"], ["Path shorter by", f"{w:.2f} wavelengths"], ["Turn: 360° for each wavelength", f"{360 * w:.0f}°"],
            ["Without the full turns", f"{a:.0f}°"], ["In the table of the real array", f"{b:.0f}°"]]


def c_cov_phase():
    R, a = PR.D["ml"]["R1"], E.steer(PR.D["gt1"][0])
    f = lambda z: np.degrees(np.angle(z))
    rows = [["Antennas", "Measured", "Fingerprint"]]
    for n in range(1, 5):
        u, v = f(R[n, 0]), f(a[n] * np.conj(a[0]))
        assert abs((u - v + 180) % 360 - 180) < 25
        rows.append([f"{n + 1} and 1", f"{u:.0f}°".replace("-", "−"), f"{v:.0f}°".replace("-", "−")])
    return rows


def _ls():
    x, a = PR.D["x2"][:, 0], PR.DD["model"]["A"][:, 0]
    return x, a, np.vdot(a, x) / np.vdot(a, a).real, np.sum(np.abs(x) ** 2)


def _best(ang):
    """First snapshot of the one-source scene and one angle: |x|^2, |a|^2, Y, and the leftover of any signal."""
    x, a = PR.D["x1"][:, 0], E.steer(ang)
    return np.vdot(x, x).real, np.vdot(a, a).real, np.vdot(a, x), lambda v: float(np.sum(np.abs(x - a * v) ** 2)), x / a, np.abs(a) ** 2


def c_ls_parts():
    p, g, Y, J, _, _ = _best(PR.D["gt1"][0])
    y, ph = abs(Y), np.exp(1j * (np.angle(Y) + np.deg2rad(60)))
    a = float(num(p, 2)) - 2 * 5 * float(num(y, 2)) * 0.5 + float(num(g)) * 25
    assert same(J(5 * ph), p - 2 * 5 * y * np.cos(np.deg2rad(60)) + g * 25) and num(a, 1) == num(J(5 * ph), 1)
    return [["First snapshot, true angle", "Value"], ["Squared length of the snapshot", num(p, 2)], ["Squared length of the fingerprint", num(g)], ["Size of Y, step 5", num(y, 2)],
            ["Size 5, 60° off Y's phase: leftover", num(J(5 * ph), 1)], ["The same by steps 5 and 6", num(a, 1)]]


def c_ls_best():
    p, g, Y, J, _, _ = _best(PR.D["gt1"][0])
    y, al = abs(Y), Y / g
    size, phase = y / g, np.angle(Y)
    assert num(float(num(y, 2)) / float(num(g)), 2) == num(size, 2)
    r, f = np.linspace(0, 3 * size, 3001), np.linspace(-np.pi, np.pi, 3601)                # by trying: no signal beats it
    assert abs(r[np.argmin([J(v * np.exp(1j * phase)) for v in r])] - size) < 2e-3 * size
    assert all(abs(np.angle(np.exp(1j * (f[np.argmin([J(s * size * np.exp(1j * v)) for v in f])] - phase)))) < 3e-3 for s in (0.3, 1, 2))
    return [["First snapshot, true angle", "Value"], ["Best phase, step 8", deg(np.degrees(phase))], [f"Best size, step 9: {num(y, 2)} / {num(g)}", num(size, 2)],
            ["Leftover of the best signal", num(J(al), 1)], ["Size 10 % larger", num(J(1.1 * al), 1)], ["Phase turned by 20°", num(J(al * np.exp(1j * np.deg2rad(20))), 1)], ["No signal at all", num(J(0), 1)]]


def c_ls_why():
    rows = [["First snapshot", "True angle", "Guess 20°"], ["Phases of the guesses"], ["Their average: size"], ["Best signal: size"], ["Left over"], ["Share of the power"]]
    for t in (PR.D["gt1"][0], 20.0):
        p, g, Y, J, q, w = _best(t)
        al, f = Y / g, np.degrees(np.angle(q))
        for d in (0.3, -0.3, 0.3j, 1 + 2j):
            assert same(J(al + d), J(al) + g * abs(d) ** 2)
        assert same(np.sum(w / g), 1) and same(J(al), p - abs(Y) ** 2 / g) and np.ptp(f) < 180
        for r, v in zip(rows[1:], (f"{deg(f.min(), 0)} to {deg(f.max(), 0)}", num(abs(np.sum(w / g * q)), 2), num(abs(al), 2), num(J(al), 1), pc(J(al) / p, 1))):
            r.append(v)
    return rows


def c_proj():
    x, a, al, tot = _ls()
    P = np.outer(a, a.conj()) / np.vdot(a, a).real
    p, q = np.sum(np.abs(P @ x) ** 2) / tot, np.sum(np.abs(x - P @ x) ** 2) / tot
    assert np.allclose(P @ P, P) and same(p + q, 1)
    return [["First snapshot, first path", "Value"], ["Explained part", pc(p)], ["Leftover", pc(q)], ["Sum of the two", pc(p + q)], ["Projecting twice changes", tiny(np.abs(P @ P - P).max())]]


def c_loglik():
    z = PR.DD["model"]["noise"]
    N, T = z.shape
    eta = float(np.mean(np.abs(z) ** 2))
    a = -np.sum(np.log(np.exp(-np.abs(z) ** 2 / eta) / (np.pi * eta)))
    b = N * T * np.log(np.pi * eta) + np.sum(np.abs(z) ** 2) / eta
    assert same(a, b)
    return [[f"Noise of the {TWO}", "Value"], ["Number of noise values, N times T", f"{N * T}"], ["Sum of all −ln of the densities", num(a, 2)], ["By the formula at the end", num(b, 2)]]


def c_trace():
    x, R, tot = _two()
    A = _steer(PR.D["gt2"])
    Pp = np.eye(len(x)) - A @ np.linalg.pinv(A)
    a, b = np.mean(np.sum(np.abs(Pp @ x) ** 2, 0)), np.trace(Pp @ R).real
    assert same(a, b)
    return [[f"{TWO.capitalize()}, true angles", "Share of all power"], ["Average leftover, snapshot by snapshot", pc(a / tot, 3)], ["From the covariance in one go", pc(b / tot, 3)]]


def c_noise_ml():
    N, T, q = SF.noise_ml()
    e = np.linspace(0.5, 2, 30001) * q / N
    k = e[np.argmin(N * T * np.log(np.pi * e) + T * q / e)]
    assert abs(k / (q / N) - 1) < 1e-3
    return [[f"{ONE.capitalize()}, best angle", "Value"], ["Leftover power Q", num(q)], ["Q divided by the 5 antennas", num(q / N)], ["Noise power of least surprise, by trying", num(k)]]


def c_echo_new():
    s = PR.DD["model"]["S"]
    p = np.mean(np.abs(s) ** 2, 1)
    c = np.mean(s[1] * np.conj(s[0]))
    rho, h = abs(c) / np.sqrt(p[0] * p[1]), c / p[0]
    new = np.mean(np.abs(s[1] - h * s[0]) ** 2)
    assert same(new / p[1], 1 - rho ** 2)
    return [[f"Echo of the {TWO}", "Value"], ["Likeness, measured", num(rho)], ["Copy: likeness squared", pc(rho ** 2, 1)], ["New part by the formula", pc(1 - rho ** 2, 1)],
            ["New part, computed directly", pc(new / p[1], 1)]]


def c_grad(q=None):
    q = q or c_grad.toy
    ph, y = q["ph"], np.sin(q["th"])
    L = lambda w: np.mean((w * ph - y) ** 2)
    a, b = 2 * np.mean((0.1 * ph - y) * ph), (L(0.1 + 1e-5) - L(0.1 - 1e-5)) / 2e-5
    assert abs(a - b) < 1e-6
    return [["Toy training, weight 0.1, offset 0", "Slope"], ["By the formula", num(a, 4)], ["Loss change for a tiny change of the weight", num(b, 4)], ["Sign", "negative: raise the weight"]]


def c_beam_gain():
    t = PR.D["gt1"][0]
    g = lambda v: abs(np.vdot(unit(E.steer(v)), E.steer(t)))
    top = g(t)
    assert all(g(v) < top for v in (t - 40, t - 20, t + 10))
    return [["Source at " + deg(t), "Gain"], ["Largest possible: root of 5", num(np.sqrt(5), 2)], ["Aimed at the source; antennas hear less from the side", num(top, 2)], ["Aimed 20° away", num(g(t - 20), 2)], ["Aimed 40° away", num(g(t - 40), 2)]]


def c_beam_power():
    m, x = PR.D["ml"], PR.D["x1"]
    a = unit(E.steer(m["est1"][0]))
    p, q = np.mean(np.abs(a.conj() @ x) ** 2), np.vdot(a, cov(x) @ a).real
    assert same(p, q) and same(p / x.shape[1] ** 2, m["s1"].max(), 1e-6)
    return [[f"{ONE.capitalize()}, best angle", "Beam power"], ["Average over the 8 snapshots", num(p)], ["From the covariance", num(q)], ["Share of all power", pc(p / np.trace(cov(x)).real, 1)]]


def c_bp_width():
    z = np.degrees(np.arcsin(1 / (5 * SF.Q)))
    m = PR.D["ml"]
    az, b = m["az"], m["bp"] / m["bp"].max()
    i = np.argmin(abs(az))
    dip = az[i + np.argmax((b[i + 1:-1] < b[i:-2]) & (b[i + 1:-1] < b[i + 2:])) + 1]
    assert abs(dip - z) < 8, (dip, z)
    return [["Beam aimed at 0°, 5 antennas", "Angle"], ["First zero by the formula", deg(z)], ["First dip of the real array", deg(dip)], ["Our rule: wavelength over length", deg(IV.RAY)]]


def c_pair_ls():
    x, R, tot = _two()
    A = _steer(PR.D["ml2d"]["est"])
    al = np.linalg.solve(A.conj().T @ A, A.conj().T @ x)
    r = x - A @ al
    a = A / np.linalg.norm(A, axis=0)
    left = np.sum(np.abs(r) ** 2) / np.sum(np.abs(x) ** 2)
    return [[f"{TWO.capitalize()}, best pair", "Value"], ["Leftover along both fingerprints", tiny(np.abs(A.conj().T @ r).max())], ["Overlap of the two fingerprints", num(abs(np.vdot(a[:, 0], a[:, 1])), 2)],
            ["Power left over", pc(left)]]


def c_pair_power():
    x, R, tot = _two()
    A = _steer(PR.D["ml2d"]["est"])
    P = A @ np.linalg.pinv(A)
    a, b = np.mean(np.sum(np.abs(P @ x) ** 2, 0)) / tot, np.trace(P @ R).real / tot
    q = np.trace((np.eye(5) - P) @ R).real / tot
    assert same(a, b) and same(b + q, 1) and same(b, PR.D["ml2d"]["F_est"] / PR.D["ml2d"]["trR"], 1e-6)
    return [[f"{TWO.capitalize()}, best pair", "Share"], ["Explained, snapshot by snapshot", pc(a)], ["Explained, from the covariance", pc(b)], ["Unexplained", pc(q)], ["Explained plus unexplained", pc(b + q)]]


def c_remove():
    z = SF.ap_log()
    o, a = _steer(z[0]["to"]), E.steer(z[1]["to"])
    Pp = np.eye(5) - o @ np.linalg.pinv(o)
    c, s = SF.angle_parts()
    assert same(np.linalg.norm(Pp @ a) / np.linalg.norm(a), s)
    return [["Update 2: source 1 is removed", "Value"], ["Length along source 1's fingerprint", num(c)], ["Length of the new part", num(s)], ["Sum of their squares", num(c * c + s * s)],
            ["New part along source 1", tiny(abs(np.vdot(o[:, 0], Pp @ a)))]]


def c_extra():
    z, tr = SF.ap_log(), PR.D["mlap"]["trR"]
    t = [z[0]["to"], z[1]["to"]]
    f1, f2, both = SF.fit_share(t[:1]), 100 * z[1]["f"].max() / tr, SF.fit_share(t)
    assert same(f1 + f2, both, 1e-6)
    return [["Explained power", "Share"], [f"Source 1 alone, at {deg(t[0])}", f"{f1:.2f} %"], [f"Extra by source 2, at {deg(t[1])}", f"{f2:.2f} %"], ["Sum of the two", f"{f1 + f2:.2f} %"],
            ["Both, fitted together", f"{both:.2f} %"]]


def c_never_falls():
    r, tr = PR.D["mlap"]["rows"], PR.D["mlap"]["trR"]
    F = [100 * v["F"] / tr for v in r]
    assert all(b >= a - 1e-9 for a, b in zip(F, F[1:]))
    return [["Update", "New angle", "Explained"]] + [[f"{i}: source {v['k'] + 1}", deg(v["to"]), f"{f:.2f} %"] for i, (v, f) in enumerate(zip(r[:6], F), 1)]


def c_eig_power():
    x, R, tot = _two()
    nu, e = np.linalg.eigh(R)
    nu, e = nu[::-1], e[:, ::-1]
    p = np.mean(np.abs(e.conj().T @ x) ** 2, 1)
    assert np.allclose(p, nu) and same(nu.sum(), tot)
    return [[f"{TWO.capitalize()}", "Value"], ["First eigenvalue", num(nu[0], 1)], ["Power along its direction", num(p[0], 1)], ["All five eigenvalues added", num(nu.sum(), 1)], ["Total power", num(tot, 1)],
            ["First times second direction", tiny(abs(np.vdot(e[:, 0], e[:, 1])))]]


def c_noise_perp():
    m = PR.DD["model"]
    A, eta = m["A"], float(np.mean(np.abs(m["noise"]) ** 2))
    p = m["gain"] ** 2 * np.mean(np.abs(m["S"]) ** 2, 1)
    c = IV.RHO * np.sqrt(p[0] * p[1])
    nu, e = np.linalg.eigh(A @ np.array([[p[0], c], [c, p[1]]]) @ A.conj().T + eta * np.eye(5))
    En = e[:, :3]
    q = lambda t: np.linalg.norm(En.conj().T @ unit(E.steer(t))) ** 2
    qt = np.linalg.norm(En.conj().T @ unit(A[:, 0])) ** 2
    assert np.allclose(nu[:3], eta) and q(0) > 0.05
    return [["Ideal covariance of this scene", "Value"], ["Its three weakest eigenvalues", f"{nu[0]:.3f} each"], ["Noise power we put in", num(eta)], ["Noise part of path 1's fingerprint", tiny(qt)],
            ["Noise part of the fingerprint of 0°", num(q(0), 2)]]


def c_coh_ev():
    r = IV.RHO
    v = np.linalg.eigvalsh(np.array([[1, r], [r, 1]]))[::-1]
    assert np.allclose(v, [1 + r, 1 - r])
    return [[f"Two paths of power 1, likeness {r:g}", "Value"], ["Strong direction by the formula", num(1 + r, 2)], ["Weak direction by the formula", num(1 - r, 2)], ["Eigenvalues by computer", f"{v[0]:.2f} and {v[1]:.2f}"],
            ["Likeness 1: weak direction", "0.00"]]


def c_ridge():
    f = PR.D["mf"]
    half = lambda p: int(np.sum(p > p.max() / 2))
    a, b = half(f["mn"]), half(10 ** (f["pw"][-1] / 10))
    assert a > 5 * b
    q = f["pw"][-1]                                            # the last layer: both paths have a spike, one of them weaker
    top = sorted((q[i] for i in range(1, len(q) - 1) if q[i] >= q[i - 1] and q[i] > q[i + 1]), reverse=True)
    second = top[0] - top[1]
    return [[f"{TWO.capitalize()}: grid angles that hold", "Number"], ["over half the peak: plain fit", f"{a} of {f['G']:,}"], [f"the same after {f['K_run']} reweighted layers", f"{b} of {f['G']:,}"], ["second spike, below the highest", f"{second:.0f} dB"]]


def _solves():
    """Both routes to the weighted fit, on every 4th grid angle."""
    lam = 0.01
    x, Ad, gam, Bv = SF.first_solve(lam, 341)
    t0 = time.perf_counter()
    big = np.linalg.solve(Ad.conj().T @ Ad + lam * np.diag(1 / gam), Ad.conj().T @ x)
    return lam, x, Ad, gam, Bv, big, time.perf_counter() - t0


def c_wridge():
    lam, x, Ad, gam, Bv, _, _ = _solves()
    g = -Ad.conj().T @ (x - Ad @ Bv) + lam * Bv / gam[:, None]
    J = lambda M: np.sum(np.abs(x - Ad @ M) ** 2) + lam * np.sum(np.sum(np.abs(M) ** 2, 1) / gam)
    j = J(Bv)
    assert J(1.05 * Bv) > j and J(0.95 * Bv) > j and np.abs(g).max() < 1e-8 * np.abs(Ad.conj().T @ x).max()
    return [[f"{TWO.capitalize()}, price {lam:g}", "Cost, best = 1"], ["At the answer", "1.0000"], ["Answer made 5 % larger", num(J(1.05 * Bv) / j, 4)], ["Answer made 5 % smaller", num(J(0.95 * Bv) / j, 4)], ["Slope at the answer", "0 (rounding error)"]]


def c_svd_form():
    x, Ad, U, sv, lam, B, _ = SF.two_solves()                  # asserts that both forms agree
    keep = 100 * sv ** 2 / (sv ** 2 + lam)
    return [[f"First layer, {TWO}", "Value"], ["Strongest direction: kept", f"{keep[0]:.1f} %"], ["Weakest direction: kept", f"{keep[-1]:.1f} %"], ["Largest difference of the two forms", "0 (rounding error)"]]


def c_small_inv():
    lam, x, Ad, gam, Bv, big, _ = _solves()
    d = np.abs(big - Bv).max() / np.abs(Bv).max()
    Xi = (x - Ad @ big) / lam                                  # steps 2 and 3
    assert d < 1e-6 and np.allclose(gam[:, None] * (Ad.conj().T @ Xi), big) and np.allclose(((Ad * gam) @ Ad.conj().T + lam * np.eye(len(x))) @ Xi, x), d
    n = len(gam)
    return [[f"{TWO.capitalize()}, every 4th grid angle", "Value"], ["Size of the big system", f"{n} × {n}"], ["Size of the small matrix", "5 × 5"], ["Largest difference of the two answers", "0 (rounding error)"]]


def c_pnorm():
    f = lambda v, p: v ** p
    b, d, h = PR.D["x2"][0], PR.D["x2"][1], 1e-6               # step 2: the slope of |b|^p along any change d
    for p in (0.5, 0.01):
        a = (np.linalg.norm(b + h * d) ** p - np.linalg.norm(b - h * d) ** p) / (2 * h)
        assert same(a, p * np.linalg.norm(b) ** (p - 2) * np.vdot(b, d).real, 1e-6)
    return [["Strength of a row", "Cost, p = 2", "Cost, p = 0.01"]] + [[f"{v:g}", f"{f(v, 2):g}", f"{f(v, .01):.2f}"] for v in (0.01, 1, 100)] + [["A row with nothing", "0", "0"]]


def c_feats():
    from src.methods_pack import hof_doa
    x = PR.D["x2"]
    nu = np.linalg.eigvalsh(cov(x))[::-1]
    d = nu / nu.sum()
    f = hof_doa.eig_features(x)
    assert same(d[0], f["topEigDominance"], 1e-6) and same(np.std(nu[1:]) / np.mean(nu[1:]), f["noiseFloorCV"], 1e-6) or same(np.std(nu[1:], ddof=1) / np.mean(nu[1:]), f["noiseFloorCV"], 1e-6)
    r = lambda a, b: 10 * np.log10(a / b)
    return [[f"Feature of the {TWO}", "Value"], ["Share of the first eigenvalue", num(d[0], 2)], ["Spread of the others", num(f["noiseFloorCV"], 2)], ["Beamscan: peak over mean", num(hof_doa.peak_beam_ratio(x, PR.DD["du"]["Af"]), 2)],
            ["First over second eigenvalue", f"{r(nu[0], nu[1]):.1f} dB"], ["Second over third eigenvalue", f"{r(nu[1], nu[2]):.1f} dB"], ["ln of first over last", num(np.log(nu[0] / nu[-1]), 2)], ["Entropy of the shares", num(-np.sum(d * np.log(d)), 2)]]


def _iaa():
    """One grid angle of the second IAA pass: powers, its fingerprint, the covariances with and without it."""
    z = PR.D["iaa"]
    eta = 10 ** (z["maps"][0] / 10)
    Ad = np.stack([unit(E.steer(t)) for t in z["az"]], 1)
    g = int(np.argmax(eta))
    Rm = (Ad * eta) @ Ad.conj().T
    a = Ad[:, g]
    return PR.D["x2"], a, eta[g], Rm, Rm - eta[g] * np.outer(a, a.conj())


def c_wls():
    x, a, e, Rm, Rn = _iaa()
    W = np.linalg.inv(Rn)
    al = a.conj() @ W @ x / np.vdot(a, W @ a).real
    J = lambda q: np.sum(np.real(np.einsum("nt,nm,mt->t", (x - np.outer(a, q)).conj(), W, x - np.outer(a, q))))
    assert J(al) < J(al * 1.05) and J(al) < J(al * 0.95)
    s = abs(a.conj() @ W @ (x - np.outer(a, al))).max() / abs(a.conj() @ W @ x).max()
    return [["Strongest angle, second pass", "Cost, best = 1"], ["At the best signal", "1.0000"], ["Signal 5 % larger", num(J(al * 1.05) / J(al), 4)], ["Signal 5 % smaller", num(J(al * 0.95) / J(al), 4)], ["Slope at the best signal", tiny(s)]]


def c_one_inv():
    x, a, e, Rm, Rn = _iaa()
    f = lambda R: a.conj() @ np.linalg.inv(R) @ x[:, 0] / np.vdot(a, np.linalg.inv(R) @ a)
    p, q = f(Rn), f(Rm)
    assert same(abs(p), abs(q), 1e-6)
    n = lambda v: f"{abs(v):.4f}"
    return [["Strongest angle, first snapshot", "Fitted size"], ["With the covariance without this angle", n(p)], ["With the full covariance", n(q)], ["Inverses needed for all angles", "1,701 against 1"]]


def c_ista():
    x = PR.D["x2"][:, 0]
    x = x / np.linalg.norm(x)
    Ad = np.stack([unit(E.steer(t)) for t in PR.D["mf"]["az"][::10]], 1)
    lam, eps = 0.05, 1 / np.linalg.norm(Ad, 2) ** 2
    J = lambda b: 0.5 * np.sum(np.abs(x - Ad @ b) ** 2) + lam * np.sum(np.abs(b))
    b = np.zeros(Ad.shape[1], complex)
    g = np.random.default_rng(0)
    for _ in range(50):                                        # step 1: the bowl touches at b0 and lies above elsewhere
        b0, v = (g.standard_normal((2, len(b))) + 1j * g.standard_normal((2, len(b)))) * .1
        q0 = b0 + eps * Ad.conj().T @ (x - Ad @ b0)
        bowl = lambda z: np.sum(np.abs(z - q0) ** 2) / (2 * eps)
        fit = lambda z: 0.5 * np.sum(np.abs(x - Ad @ z) ** 2)
        assert fit(v) <= bowl(v) + fit(b0) - bowl(b0) + 1e-9
    out, last = [["Iterations, first snapshot", "Cost", "Entries left"]], None
    for k in range(3001):
        if k in (0, 1, 10, 100, 3000):
            out.append([f"{k:,}", f"{J(b):.3f}", f"{int(np.sum(np.abs(b) > 0))}"])
        c = J(b)
        assert last is None or c <= last + 1e-12
        last = c
        q = b + eps * Ad.conj().T @ (x - Ad @ b)
        b = np.where(np.abs(q) > eps * lam, q * (1 - eps * lam / np.maximum(np.abs(q), 1e-300)), 0)
    return out


def c_logit():
    u = PR.DD["du"]
    sg = lambda v: 1 / (1 + np.exp(-v))
    out = [["Layer", "Start λ", "Shift", "New λ"]]
    for k in (0, 9, 24, 49):
        l0, d = u["lam0"][k], u["dl"][k]
        v = sg(np.log(l0 / (1 - l0)) + d)
        assert same(v, u["lam"][k], 1e-6), (v, u["lam"][k])
        out.append([f"{k + 1}", f"{l0:.2g}", num(d, 2), f"{v:.2g}"])
    return out


def c_valid():
    d = PR.DD["ssn"]
    M = np.array([[0.6, -1.3], [0.4, -0.5]])
    lo = np.linalg.eigvalsh((M + M.T) / 2)[0]
    v = np.linalg.eigvalsh(M.T @ M + np.eye(2))[0]
    assert v >= 1 and lo < 0 and d["K_min"] >= 1
    return [["Least power in any direction", "Value"], ["Small example, raw matrix", num(lo, 2)], ["Small example, legal form", num(v, 2)], [f"Our network on the {TWO}, legal form", num(d["K_min"], 4)]]


def c_soft_peak():
    az, s, w, m, pk = SF.soft_peak()
    f = lambda q: float((lambda u: u @ az / u.sum())(np.exp((q - q.max()) / 0.05)))
    j = int(np.argmin(abs(az - pk - 2)))
    fx = lambda q: float((lambda u: u @ az / u.sum())(np.exp((q - s.max()) / 0.05)))
    d = np.zeros_like(s); d[j] = 1e-6
    a, b = (fx(s + d) - fx(s - d)) / 2e-6, w[j] * (az[j] - m) / 0.05
    assert abs(a - b) < 1e-4 * max(1, abs(b)) and same(f(s), m, 1e-6)
    return [[f"MUSIC's peak, {TWO}", "Value"], ["Hard peak", deg(pk)], ["Soft peak", deg(m)], ["Slope for 2° right of the peak: formula", num(b, 2)], ["The same by a tiny change", num(a, 2)]]


def c_softmax():
    z = PR.D["dfm"]
    s, dh = z["att"][0][0], z["dh"]
    g = np.random.default_rng(0)
    q = np.sum(g.standard_normal((20000, dh)) * g.standard_normal((20000, dh)), 1)
    assert same(float(s.sum()), 1, 1e-5) and abs(np.std(q) / np.sqrt(dh) - 1) < 0.03
    return [["Token 1, and random vectors", "Value"], ["Its 13 shares added", num(float(s.sum()), 3)], ["Its largest share", pc(float(s.max()), 1)], [f"Typical size of a dot product of {dh} numbers", num(float(np.std(q)), 2)], ["The root we divide by", num(np.sqrt(dh), 2)]]


def c_sigma_best():
    f = lambda s, r=2.0: np.log(s) + r * r / (2 * s * s)
    s = np.linspace(0.5, 8, 7501)
    assert abs(s[np.argmin(f(s))] - 2) < 2e-3
    return [["Stated doubt, the miss is 2°", "Loss"]] + [[f"{v:g}°", num(f(v), 2)] for v in (1, 2, 4)] + [["Lowest, found by trying", f"at {s[np.argmin(f(s))]:.2f}°"]]


def c_bayes():
    z, (x, R, tot) = PR.D["dfm"], _two()
    N, T = x.shape
    mu, sg = np.sort(z["mu"]), z["sig"][np.argsort(z["mu"])]

    def parts(t):
        A = _steer(t)
        q = np.trace((np.eye(N) - A @ np.linalg.pinv(A)) @ R).real
        return N * T * np.log(q), float(np.sum((t - mu) ** 2 / (2 * sg ** 2))), q
    a, b = parts(np.sort(z["est"])), parts(mu)
    e = lambda p: -N * T * np.log(np.pi * p[2] / N) - N * T - p[1]
    assert same(e(a) - e(b), (b[0] + b[1]) - (a[0] + a[1]), 1e-9) and a[0] < b[0]
    return [["Final angles against the guess", "Difference"], ["Price of the data", num(a[0] - b[0], 2)], ["Price of leaving the guess", "+" + num(a[1] - b[1], 2)], ["Both, with β = 1", num(a[0] + a[1] - b[0] - b[1], 2)], ["−ln of the belief, computed directly", num(-(e(a) - e(b)), 2)]]


def c_att_cost():
    w = PR.D["swin"]
    L, d, W = w["L0"], w["dim"], w["window"]
    f = lambda v: f"{v:,}"
    return [[f"{L} tokens, {d} numbers each", "Multiply-adds"], ["Four learned matrices", f(4 * L * d * d)], ["Scores and averages, all pairs", f(2 * L * L * d)], ["Scores and averages, windows of 8", f(2 * L * W * d)],
            ["Whole layer: all pairs", f(4 * L * d * d + 2 * L * L * d)], ["Whole layer: windows", f(4 * L * d * d + 2 * L * W * d)]]


def c_mvdr():
    az, Ad, R, a, w = SF.mvdr_beam()
    P = lambda v: np.vdot(v, R @ v).real
    p, q, f = P(a), P(w), 1 / np.vdot(a, np.linalg.solve(R, a)).real
    g = np.random.default_rng(0)
    for _ in range(200):
        d = g.standard_normal(5) + 1j * g.standard_normal(5)
        assert P(w + d - a * np.vdot(a, d)) >= q - 1e-9
    assert same(q, f) and np.allclose(R @ w, q * a) and same(np.vdot(w, a).real, 1)      # steps 3 to 5: the multiplier is the power
    return [[f"Beam aimed at 0°, {TWO}", "Output power"], ["Beamscan's weights", num(p, 2)], ["MVDR weights", num(q, 2)], ["By the formula of the spectrum", num(f, 2)], ["200 other allowed beams", "all higher"]]


def c_reach():
    w = PR.D["swin"]
    out, r, t = [["Stage", "Token width", "Adds", "Sees"]], 0, 0.5
    for i in range(3):
        r += 2 * w["window"] * t
        assert same(r, w["reach"][i])
        out.append([f"{i + 1}", f"{t:g}°", f"{2 * w['window'] * t:.0f}°", f"{r:.0f}°"])
        t *= 2
    return out


def c_bce():
    return [["The token states", "Source there", "No source"]] + [[pc(p, 0), num(-np.log(p), 2), num(-np.log(1 - p), 2)] for p in (0.1, 0.5, 0.9)]


# ================================================================ the derivations
a_, aH = r"\mathbf a", r"\mathbf a^H"
DER = {
    "delay": D("Why a delay is only a phase turn", [
        ("The wave at antenna 1 swings very fast", r"$s_1(t_{\mathrm s}):=\alpha_t\,e^{j2\pi f_{\mathrm c}t_{\mathrm s}}$", "The arrow turns once per period of the wave. The signal itself changes much more slowly."),
        ("The wave reaches antenna n earlier", r"$\displaystyle\Delta t_n:=\frac{d_n(\theta)}{c_0},\qquad s_n(t_{\mathrm s})=s_1(t_{\mathrm s}+\Delta t_n)$", "The path is shorter. Path divided by speed gives time."),
        ("The signal cannot change in so short a time", r"$s_n(t_{\mathrm s})\approx\alpha_t\,e^{j2\pi f_{\mathrm c}(t_{\mathrm s}+\Delta t_n)}=s_1(t_{\mathrm s})\,e^{j2\pi f_{\mathrm c}\Delta t_n}$", "So we keep the same signal value. Only the fast turning has moved on. This is the narrowband rule."),
        ("Write the turn with the wavelength", r"$\displaystyle\Lambda:=\frac{c_0}{f_{\mathrm c}}\ \Rightarrow\ 2\pi f_{\mathrm c}\,\Delta t_n=2\pi\,\frac{d_n(\theta)}{\Lambda}=\omega_n(\theta)$", "The wave travels one wavelength per period. That gives the formula on the slide.")],
        "x_wave", "The wave at three antennas, from 20° (the formula).", c_delay),
    "cov_phase": D("Why the covariance keeps the angle's phases", [
        ("Put the model in for both antennas", r"$x_{n,t}\,\overline{x_{n',t}}=\big(a_n\alpha_t+\varepsilon_{n,t}\big)\,\overline{\big(a_{n'}\alpha_t+\varepsilon_{n',t}\big)}$", "Both antennas hear the same signal, each with its own phase and noise. We leave out (θ) here."),
        ("Multiply out: four products", r"$=a_n\overline{a_{n'}}\,|\alpha_t|^2+a_n\alpha_t\,\overline{\varepsilon_{n',t}}+\varepsilon_{n,t}\,\overline{a_{n'}\alpha_t}+\varepsilon_{n,t}\,\overline{\varepsilon_{n',t}}$", "Only the first product has no noise in it."),
        ("basics.cov", 2),
        ("The average removes the mixed products", r"$\hat R_{nn'}\approx\mathcal E_1\,e^{j\omega_{nn'}}\ $ for $n\ne n'$, $\qquad\hat R_{nn}\approx\mathcal E_1+\eta$", "Noise has a random phase, so its products average out. Only noise times itself stays, on the diagonal.")],
        "x_covph", f"Phases against antenna 1, {ONE}.", c_cov_phase),
    "ls_best": D("Why this is the best signal", [
        ("Fix one angle: which signal is the best one?", r"$\hat\alpha_t:=\arg\max_{\alpha_t}\ \Pr(\mathbf x_t\mid\theta,\alpha_t)$", "One source. The best signal makes the snapshot most probable. Every angle gets its own best signal."),
        ("Gaussian noise: most probable means least left over", r"$\Pr(\mathbf x_t\mid\theta,\alpha_t)=\tfrac{1}{(\pi\eta)^N}\,e^{-J_t/\eta},\quad J_t:=\lVert\mathbf x_t-\mathbf a\,\alpha_t\rVert^2\quad\Rightarrow\quad\hat\alpha_t=\arg\min_{\alpha_t}J_t$", "If the guess is right, the leftover is noise, and small noise is more probable. Here a means a(θ)."),
        ("Each snapshot can be solved alone", r"$\min_{\boldsymbol\alpha}\ \sum_tJ_t=\sum_t\ \min_{\alpha_t}J_t$", "Each leftover holds only its own signal. Changing one signal leaves the other snapshots as they are."),
        ("Multiply the squared length out", r"$J_t=(\mathbf x_t-\mathbf a\,\alpha_t)^H(\mathbf x_t-\mathbf a\,\alpha_t)=\mathbf x_t^H\mathbf x_t-\alpha_t\,\mathbf x_t^H\mathbf a-\overline{\alpha_t}\,\mathbf a^H\mathbf x_t+|\alpha_t|^2\,\mathbf a^H\mathbf a$", "A squared length is the vector's raised H times the vector. Two brackets give four products."),
        ("Name the product in the middle", r"$Y_t:=\mathbf a^H\mathbf x_t\quad\Rightarrow\quad J_t=\lVert\mathbf x_t\rVert^2-\alpha_t\,\overline{Y_t}-\overline{\alpha_t}\,Y_t+\lVert\mathbf a\rVert^2\,|\alpha_t|^2$", "It says how much of the snapshot looks like the fingerprint. Swapping the two vectors gives its conjugate."),
        ("Write both complex numbers as size and phase", r"$\alpha_t=|\alpha_t|\,e^{j\phi_\alpha},\ \ Y_t=|Y_t|\,e^{j\phi_Y}\quad\Rightarrow\quad\alpha_t\,\overline{Y_t}+\overline{\alpha_t}\,Y_t=2\,|\alpha_t|\,|Y_t|\cos(\phi_\alpha-\phi_Y)$", "A number plus its conjugate is twice its real part. So the two middle products become one cosine.")],
        "x_lsparts", "The parts of step 5 for signals with the phase of Y. Their sum, the leftover, falls first and then rises.", c_ls_parts,
        part="what 'best' means", then=D("Why this is the best signal", [
        ("Two real unknowns are left: the signal's size and phase", r"$J_t=\lVert\mathbf x_t\rVert^2-2\,|\alpha_t|\,|Y_t|\cos(\phi_\alpha-\phi_Y)+\lVert\mathbf a\rVert^2\,|\alpha_t|^2$", "Step 6 put into step 5. Only the part in the middle holds the phase."),
        ("The best phase: the largest cosine", r"$\hat\phi_\alpha:=\phi_Y\quad\Rightarrow\quad\cos(\hat\phi_\alpha-\phi_Y)=1\quad\Rightarrow\quad J_t=\lVert\mathbf x_t\rVert^2-2\,|\alpha_t|\,|Y_t|+\lVert\mathbf a\rVert^2\,|\alpha_t|^2$", "The cosine is taken off, so we want its largest value: one. That holds for every size."),
        ("The best size: where the slope is zero", r"$\displaystyle\frac{\partial J_t}{\partial|\alpha_t|}=-2\,|Y_t|+2\,\lVert\mathbf a\rVert^2\,|\alpha_t|=0\quad\Rightarrow\quad|\hat\alpha_t|=\frac{|Y_t|}{\lVert\mathbf a\rVert^2}$", "Against the size, the leftover is a parabola. At its lowest point it is flat."),
        ("It is the lowest point, not the highest", r"$\displaystyle\frac{\partial^2J_t}{\partial|\alpha_t|^2}=2\,\lVert\mathbf a\rVert^2>0$", "The slope only grows, so the parabola opens upward. Its one flat point is its lowest point."),
        ("Put size and phase together", r"$\displaystyle\hat\alpha_t=|\hat\alpha_t|\,e^{j\hat\phi_\alpha}=\frac{|Y_t|\,e^{j\phi_Y}}{\lVert\mathbf a\rVert^2}=\frac{\mathbf a^H\mathbf x_t}{\lVert\mathbf a\rVert^2}$", "If the fingerprint is scaled to length one, as in the beamscan, the denominator is one.")],
        "x_bestsig", "Left: turn the phase, at the best size. Right: change the size, at the best phase.", c_ls_best, part="find it", then=D("Why this is the best signal", [
        ("Each antenna makes its own guess", r"$\displaystyle\hat\alpha^{(n)}_t:=\frac{x_{n,t}}{a_n}=\alpha_t+\frac{\varepsilon_{n,t}}{a_n}$", "One source, true angle: antenna n hears the signal times its entry of a. Dividing undoes that."),
        ("The best signal is the average of these guesses", r"$\displaystyle\hat\alpha_t=\frac{1}{\lVert\mathbf a\rVert^2}\sum_n\overline{a_n}\,x_{n,t}=\sum_nw_n\,\hat\alpha^{(n)}_t,\qquad w_n:=\frac{|a_n|^2}{\lVert\mathbf a\rVert^2}$", "The weights add up to one. An antenna with a larger entry of a counts more."),
        ("Nothing of the fingerprint stays in the leftover", r"$\mathbf r_t:=\mathbf x_t-\mathbf a\,\hat\alpha_t\quad\Rightarrow\quad\mathbf a^H\mathbf r_t=Y_t-\lVert\mathbf a\rVert^2\,\hat\alpha_t=0$", "Zero by step 11: leftover and fingerprint are at right angles. The main slides start from this line."),
        ("Any other signal is worse: a second proof", r"$\lVert\mathbf x_t-\mathbf a\,(\hat\alpha_t+\delta\alpha_t)\rVert^2=\lVert\mathbf r_t-\mathbf a\,\delta\alpha_t\rVert^2=\lVert\mathbf r_t\rVert^2+\lVert\mathbf a\rVert^2\,|\delta\alpha_t|^2$", "The mixed products are zero by step 14. So every change of the signal adds power."),
        ("What the best signal leaves over", r"$\displaystyle J^{\min}_t:=\lVert\mathbf r_t\rVert^2=\lVert\mathbf x_t\rVert^2-\frac{|Y_t|^2}{\lVert\mathbf a\rVert^2}$", "Put the best size into step 8. It is the whole power minus the explained power.")],
        "x_guesses", "The five antennas' guesses, first snapshot. At 20° they disagree, so more is left over.", c_ls_why, part="why it makes sense"))),
    "proj": D("What a projector does", [
        ("Projecting twice changes nothing more", r"$\displaystyle\mathbf P_A\mathbf P_A=\frac{\mathbf a\,(\mathbf a^H\mathbf a)\,\mathbf a^H}{\lVert\mathbf a\rVert^4}=\frac{\mathbf a\,\mathbf a^H}{\lVert\mathbf a\rVert^2}=\mathbf P_A$", "The bracket in the middle is a number: the squared length. It cancels. We write a for a(θ)."),
        ("The two parts are at right angles", r"$(\mathbf P_A\mathbf x_t)^H\,\mathbf P_A^{\perp}\mathbf x_t=\mathbf x_t^H\,\mathbf P_A(\mathbf I-\mathbf P_A)\,\mathbf x_t=\mathbf x_t^H(\mathbf P_A-\mathbf P_A)\,\mathbf x_t=0$", "A projector equals its own conjugate transpose. Then use the first line."),
        ("So the squares add, as in Pythagoras", r"$\lVert\mathbf x_t\rVert^2=\lVert\mathbf P_A\mathbf x_t+\mathbf P_A^{\perp}\mathbf x_t\rVert^2=\lVert\mathbf P_A\mathbf x_t\rVert^2+\lVert\mathbf P_A^{\perp}\mathbf x_t\rVert^2$", "The mixed products are zero, by the second line."),
        ("The same holds for several fingerprints", r"$\mathbf P_A=\mathbf A(\mathbf A^H\mathbf A)^{-1}\mathbf A^H\ \Rightarrow\ \mathbf P_A\mathbf P_A=\mathbf A(\mathbf A^H\mathbf A)^{-1}(\mathbf A^H\mathbf A)(\mathbf A^H\mathbf A)^{-1}\mathbf A^H=\mathbf P_A$", "A matrix times its inverse is the identity, so the middle disappears.")],
        "x_ls", f"First snapshot of the {TWO}, first path only. To scale.", c_proj),
    "loglik": D("From a product of densities to a sum", [
        ("The logarithm turns a product into a sum", r"$\displaystyle-\ln\Pr(\mathbf X\mid\boldsymbol\theta,\boldsymbol\alpha,\eta)=-\ln\prod_{n,t}\Pr(\varepsilon_{n,t})=-\sum_{n,t}\ln\Pr(\varepsilon_{n,t})$", "The rule ln(ab) = ln a + ln b, used again and again."),
        ("Put the bell curve in", r"$\displaystyle-\ln\Pr(\varepsilon_{n,t})=-\ln\Big(\frac1{\pi\eta}\,e^{-|\varepsilon_{n,t}|^2/\eta}\Big)=\ln(\pi\eta)+\frac{|\varepsilon_{n,t}|^2}{\eta}$", "The logarithm undoes the exponential."),
        ("The first part is the same for every entry", r"$\sum_{n,t}\ln(\pi\eta)=NT\ln(\pi\eta)$", "There are N antennas times T snapshots."),
        ("Collect the second part snapshot by snapshot", r"$\displaystyle\sum_{n}|\varepsilon_{n,t}|^2=\lVert\boldsymbol\varepsilon_t\rVert^2=\lVert\mathbf x_t-\mathbf A\boldsymbol\alpha_t\rVert^2$", "Squared sizes added over the antennas are a squared length. Noise is what the guess leaves over."),
        ("Add both parts", r"$\displaystyle-\ln\Pr(\mathbf X\mid\boldsymbol\theta,\boldsymbol\alpha,\eta)=NT\ln(\pi\eta)+\frac1\eta\sum_t\lVert\mathbf x_t-\mathbf A\boldsymbol\alpha_t\rVert^2$", "The noise power is the same in every snapshot, so it stands in front of the sum.")],
        "x_surprise", "The surprise of one noise value (the formula).", c_loglik),
    "trace": D("The trace rule: from snapshots to the covariance", [
        ("Projecting twice changes nothing more", r"$J^{\min}_t=\lVert\mathbf P_A^{\perp}\mathbf x_t\rVert^2=\mathbf x_t^H\mathbf P_A^{\perp H}\mathbf P_A^{\perp}\mathbf x_t=\mathbf x_t^H\mathbf P_A^{\perp}\mathbf x_t$", "The matrix equals its own conjugate transpose, and applied twice it is the same."),
        ("Write the product as a double sum", r"$\displaystyle\mathbf x_t^H\mathbf P_A^{\perp}\mathbf x_t=\sum_{n}\sum_{n'}\overline{x_{n,t}}\,P^{\perp}_{nn'}\,x_{n',t}=\sum_{n}\sum_{n'}P^{\perp}_{nn'}\,x_{n',t}\,\overline{x_{n,t}}$", "Plain numbers may change places."),
        ("Name the snapshot's own small matrix", r"$\mathbf S_t:=\mathbf x_t\mathbf x_t^H$, $\quad$ its entry in row $n'$, column $n$ is $\ x_{n',t}\,\overline{x_{n,t}}$", "These are the last two factors of the double sum."),
        ("The double sum is a trace", r"$\displaystyle J^{\min}_t=\sum_n\Big(\sum_{n'}P^{\perp}_{nn'}\,x_{n',t}\,\overline{x_{n,t}}\Big)=\sum_n\big[\mathbf P_A^{\perp}\mathbf S_t\big]_{nn}=\operatorname{tr}[\mathbf P_A^{\perp}\mathbf S_t]$", "The inner sum is a matrix product, row times column. The outer sum adds up its diagonal."),
        ("Average: the covariance appears", r"$\displaystyle\frac1T\sum_t\operatorname{tr}[\mathbf P_A^{\perp}\mathbf S_t]=\operatorname{tr}\Big[\mathbf P_A^{\perp}\,\frac1T\sum_t\mathbf S_t\Big]=\operatorname{tr}[\mathbf P_A^{\perp}\hat{\mathbf R}]=Q(\boldsymbol\theta)$", "The first matrix is the same for all snapshots, so it can stay outside the average.")],
        "st_lik", f"What this number decides: the most likely angle, {ONE}.", c_trace),
    "noise_ml": D("The best noise power, put back in", [
        ("Put the best signals in", r"$\displaystyle\mathcal U=NT\ln(\pi\eta)+\frac1\eta\sum_tJ^{\min}_t=NT\ln(\pi\eta)+\frac{T\,Q(\boldsymbol\theta)}{\eta}$", "Each snapshot leaves its smallest leftover. Their sum is T times the average leftover Q."),
        ("Set the slope in η to zero", r"$\displaystyle\frac{\partial\,\mathcal U}{\partial\eta}=\frac{NT}{\eta}-\frac{T\,Q(\boldsymbol\theta)}{\eta^2}=0$", "A small η makes the first part small and the second one large. In between lies the best value."),
        ("Solve for the noise power", r"$\displaystyle N\,\eta=Q(\boldsymbol\theta)\ \Rightarrow\ \hat\eta=\frac{Q(\boldsymbol\theta)}{N}$", "Multiply by the squared noise power and divide by T. The result is the leftover per antenna."),
        ("Put it back in", r"$\displaystyle\mathcal U_{\min}(\boldsymbol\theta)=NT\ln\frac{\pi\,Q(\boldsymbol\theta)}{N}+NT=NT\ln Q(\boldsymbol\theta)+\text{const}$", "The second part becomes NT. All numbers without an angle go into the constant.")],
        "x_noiseml", f"The {ONE} at its best angle.", c_noise_ml),
    "echo_new": D("How much of an echo is a copy?", [
        ("Find the copy factor", r"$\displaystyle\frac1T\sum_t\big(\alpha_{2,t}-h\,\alpha_{1,t}\big)\,\overline{\alpha_{1,t}}=c_{12}-h\,\mathcal E_1=0\ \Rightarrow\ h=\frac{c_{12}}{\mathcal E_1}$", "What stays after the copy is taken out must have nothing in common with path 1."),
        ("Write it with the likeness", r"$\displaystyle c_{12}=\hat\varrho\,\sqrt{\mathcal E_1\mathcal E_2}\;e^{j\psi}\ \Rightarrow\ h=\hat\varrho\,\sqrt{\mathcal E_2/\mathcal E_1}\;e^{j\psi}$", "This is the definition of the likeness, solved for the average product."),
        ("The powers of the two parts add", r"$\mathcal E_2=|h|^2\,\mathcal E_1+\mathcal E_{\mathrm{new}}=\hat\varrho^{\,2}\,\mathcal E_2+\mathcal E_{\mathrm{new}}$", "Copy and new part are unrelated, so their mixed products average to zero."),
        ("basics.echo", 4)],
        "st_echo", f"Both signals of the {TWO}, after turning the echo back.", c_echo_new),
    "grad": D("The slope of the loss", [
        ("One example first: the chain rule", r"$\displaystyle\frac{\partial\,e_b^2}{\partial w_1}=2\,e_b\,\frac{\partial\,e_b}{\partial w_1}$", "The outer function is a square. Its slope is two times the inside, times the slope of the inside."),
        ("How the miss reacts to the weight", r"$\displaystyle e_b=w_1\phi_b+w_0-\sin\theta_b\ \Rightarrow\ \frac{\partial\,e_b}{\partial w_1}=\phi_b,\qquad\frac{\partial\,e_b}{\partial w_0}=1$", "The true angle does not depend on the weights, so its slope is zero."),
        ("basics.train", 4),
        ("The offset works in the same way", r"$\displaystyle\partial\mathcal L/\partial w_0=\frac2{N_b}\sum_be_b,\qquad w_0\ \leftarrow\ w_0-\epsilon_{\mathrm{lr}}\;\partial\mathcal L/\partial w_0$", "In a large network, the chain rule runs through all layers. This is called backpropagation.")],
        "st_train", "The toy run that these numbers come from.", c_grad),
    "beam_gain": D("What a beam hears from the source", [
        ("ml.steer", 3),
        ("On an ideal line, every antenna adds one arrow", r"$\displaystyle G_{\mathrm b}(\theta)=\frac1{\sqrt N}\sum_{n=1}^{N}e^{\,j(n-1)(\phi(\theta^\ast)-\phi(\theta))}$", "Undoing the phases of θ leaves the difference between the two phase steps."),
        ("At the source, all arrows point the same way", r"$\theta=\theta^\ast\ \Rightarrow\ G_{\mathrm b}(\theta^\ast)=\frac1{\sqrt N}\,(1+1+\cdots+1)=\sqrt N$", "All exponents are zero, so we add N ones."),
        ("Elsewhere they turn and partly cancel", r"$|G_{\mathrm b}(\theta)|<\sqrt N\quad$ if $\ \phi(\theta)\ne\phi(\theta^\ast)$", "Arrows in different directions never add up to their full length. The right picture above shows it.")],
        "x_align", f"The arrows of one snapshot, {ONE}, with noise. Left: at the source. Right: 40° away.", c_beam_gain),
    "beam_power": D("From the beam's output to the covariance", [
        ("A squared size is a number times its conjugate", r"$|y_t(\theta)|^2=y_t(\theta)\,\overline{y_t(\theta)}=\big(\tilde{\mathbf a}^H\mathbf x_t\big)\big(\mathbf x_t^H\tilde{\mathbf a}\big)$", "The conjugate of the output is the same product, laid down. We write ã for ã(θ)."),
        ("Average over the snapshots", r"$\displaystyle\frac1T\sum_t|y_t(\theta)|^2=\frac1T\sum_t\tilde{\mathbf a}^H\,\mathbf x_t\,\mathbf x_t^H\,\tilde{\mathbf a}$", "The brackets may go: matrix products can be grouped as we like."),
        ("The fingerprint does not depend on the snapshot", r"$\displaystyle=\tilde{\mathbf a}^H\Big(\frac1T\sum_t\mathbf x_t\,\mathbf x_t^H\Big)\tilde{\mathbf a}=\tilde{\mathbf a}^H\hat{\mathbf R}\,\tilde{\mathbf a}=P_{\mathrm b}(\theta)$", "So it can stay outside the sum. Inside we find the covariance."),
        ("Why this is useful", r"$\hat{\mathbf R}$: $\ N\times N$, computed once, $\qquad\tilde{\mathbf a}$: a new one for every angle", "The scan needs the recording only once. After that, one small product per angle is enough.")],
        "ml_snap", f"Each snapshot's beam power, and their mean, {ONE}.", c_beam_power),
    "bp_width": D("Where the width of the beam comes from", [
        ("ml.width", 3),
        ("Aim an ideal line straight ahead", r"$\displaystyle\mathrm{BP}(\theta;0)=\Big|\frac1N\sum_{n=1}^{N}e^{\,j(n-1)\phi(\theta)}\Big|^2$", "The fingerprint of 0° has no phases. So we add the N arrows of θ and divide by their number."),
        ("The arrows cancel when they fill one full circle", r"$\displaystyle N\,\phi(\theta_{\mathrm{zero}})=2\pi\ \Rightarrow\ \sin\theta_{\mathrm{zero}}=\frac{\Lambda}{N\Delta}$", "Then the N arrows point evenly in all directions, and their sum is zero."),
        ("Our rule of thumb", r"$\displaystyle\theta_{\mathrm{Ray}}=\frac{\Lambda}{L}=\frac{\Lambda}{(N-1)\,\Delta}\ \approx\ \theta_{\mathrm{zero}}$", "A simpler formula: no sine, and the array's length instead of N times the spacing. The table shows how close it is.")],
        "x_aper", "Beams of ideal lines (the formula).", c_bp_width),
    "pair_ls": D("Least squares with two fingerprints", [
        ("ml2d.fit", 2),
        ("At the best fit, nothing is left along either one", r"$\mathbf a(\theta_1)^H\mathbf r_t=0,\quad\mathbf a(\theta_2)^H\mathbf r_t=0\quad\Leftrightarrow\quad\mathbf A^H\mathbf r_t=\mathbf 0$", "Otherwise a little more of that fingerprint would make the leftover smaller."),
        ("Put the leftover in", r"$\mathbf A^H(\mathbf x_t-\mathbf A\boldsymbol\alpha_t)=\mathbf 0\ \Rightarrow\ (\mathbf A^H\mathbf A)\,\boldsymbol\alpha_t=\mathbf A^H\mathbf x_t$", "Two equations for the two unknown signals."),
        ("The small matrix in detail", r"$\mathbf A^H\mathbf A=\begin{bmatrix}\lVert\mathbf a(\theta_1)\rVert^2&\mathbf a(\theta_1)^H\mathbf a(\theta_2)\\\mathbf a(\theta_2)^H\mathbf a(\theta_1)&\lVert\mathbf a(\theta_2)\rVert^2\end{bmatrix}$", "Lengths on the diagonal, overlap beside it. For equal angles both rows agree, and no inverse exists."),
        ("Solve", r"$\hat{\boldsymbol\alpha}_t=(\mathbf A^H\mathbf A)^{-1}\mathbf A^H\mathbf x_t$", "This is why we keep a least spacing between the two angles.")],
        "x_plane", "A drawing: the leftover stands at right angles to the plane.", c_pair_ls),
    "pair_power": D("Explained power from the covariance", [
        ("Squared length of the explained part", r"$\lVert\mathbf P_A\mathbf x_t\rVert^2=\mathbf x_t^H\mathbf P_A^H\mathbf P_A\,\mathbf x_t=\mathbf x_t^H\mathbf P_A\,\mathbf x_t$", "A projector equals its conjugate transpose, and applied twice it is the same."),
        ("The trace rule", r"$\mathbf x_t^H\mathbf P_A\,\mathbf x_t=\operatorname{tr}[\mathbf P_A\,\mathbf x_t\mathbf x_t^H]$", "Inside a trace, the first factor may move to the end."),
        ("Average over the snapshots", r"$\displaystyle F(\theta_1,\theta_2)=\frac1T\sum_t\operatorname{tr}[\mathbf P_A\,\mathbf x_t\mathbf x_t^H]=\operatorname{tr}[\mathbf P_A\hat{\mathbf R}]$", "The projector is the same for all snapshots. The average is the covariance."),
        ("ml2d.fit", 6)],
        "ml2d_bars", f"Unexplained power, {TWO}.", c_pair_power),
    "remove": D("Why this matrix removes the other sources", [
        ("Apply it to the other sources", r"$\mathbf P^{\perp}_{\bar m}\mathbf A_{\bar m}=\mathbf A_{\bar m}-\mathbf A_{\bar m}(\mathbf A_{\bar m}^H\mathbf A_{\bar m})^{-1}(\mathbf A_{\bar m}^H\mathbf A_{\bar m})=\mathbf A_{\bar m}-\mathbf A_{\bar m}=\mathbf 0$", "A matrix times its inverse is the identity. So nothing of the other sources gets through."),
        ("Apply it to a new fingerprint", r"$\displaystyle\mathbf a^{\perp}(\theta)=\mathbf a(\theta)-\mathbf a(\theta_1)\,\frac{\mathbf a(\theta_1)^H\mathbf a(\theta)}{\lVert\mathbf a(\theta_1)\rVert^2}$", "Written for one other source, at angle 1. We subtract the shadow on its fingerprint."),
        ("What is left stands at right angles", r"$\displaystyle\mathbf a(\theta_1)^H\mathbf a^{\perp}(\theta)=\mathbf a(\theta_1)^H\mathbf a(\theta)-\lVert\mathbf a(\theta_1)\rVert^2\,\frac{\mathbf a(\theta_1)^H\mathbf a(\theta)}{\lVert\mathbf a(\theta_1)\rVert^2}=0$", "The squared length cancels, and both parts are equal."),
        ("The two parts add up to the whole", r"$\lVert\mathbf a(\theta)\rVert^2=\lVert\mathbf P_{A_{\bar m}}\mathbf a(\theta)\rVert^2+\lVert\mathbf a^{\perp}(\theta)\rVert^2$", "Pythagoras again. A fingerprint close to the other source has only a short new part.")],
        "x_geo", f"The two fingerprints of update 2, {TWO}. To scale.", c_remove),
    "extra": D("The explained power grows by exactly the extra power", [
        ("Split the fingerprint into two parts", r"$\mathbf a(\theta)=\mathbf P_{A_{\bar m}}\mathbf a(\theta)+\mathbf a^{\perp}(\theta)$", "The first part is already covered by the others. Only the second part is new."),
        ("Give the new part length one", r"$\mathbf n(\theta):=\mathbf a^{\perp}(\theta)\,/\,\lVert\mathbf a^{\perp}(\theta)\rVert$", "It is at right angles to all the other fingerprints."),
        ("Right angles: the projectors add", r"$\mathbf P_{\mathrm{new}}(\theta):=\mathbf P_{A_{\bar m}}+\mathbf n(\theta)\,\mathbf n(\theta)^H$", "It keeps what the others explain, plus everything along the new direction."),
        ("Turn the trace of the new part into a number", r"$\operatorname{tr}[\mathbf n\,\mathbf n^H\hat{\mathbf R}]=\mathbf n^H\hat{\mathbf R}\,\mathbf n=f_m(\theta)$", "The trace rule, then insert the new part. We write n for n(θ)."),
        ("mlap.proj", 4)],
        "x_f2", f"Update 2 on the {TWO}: the extra power of source 2.", c_extra),
    "never_falls": D("Why a move to the highest point never lowers the fit", [
        ("Explained power before the update", r"$F_u=\operatorname{tr}[\mathbf P_{A_{\bar m}}\hat{\mathbf R}]+f_m(\theta_m)$", "What the others explain, plus what source m adds at its present angle."),
        ("The update takes the highest point", r"$\theta^{\mathrm{new}}_m:=\arg\max_\theta f_m(\theta)\ \Rightarrow\ f_m(\theta^{\mathrm{new}}_m)\ \ge\ f_m(\theta_m)$", "The present angle is one of the choices. So the best one cannot be worse."),
        ("Explained power after the update", r"$F_{u+1}=\operatorname{tr}[\mathbf P_{A_{\bar m}}\hat{\mathbf R}]+f_m(\theta^{\mathrm{new}}_m)\ \ge\ F_u$", "The others did not move, so their part is the same. Exception: if the 3° rule forces a jump to another hill, the fit can drop."),
        ("It cannot grow for ever", r"$F_u\ \le\ \operatorname{tr}\hat{\mathbf R}=P_{\mathrm{tot}}$", "No fit explains more than all the power. Values that rise below a ceiling must settle.")],
        "mlap_F", f"Unexplained power after every update, {TWO}.", c_never_falls),
    "eig_power": D("Eigenvalues are powers, eigenvectors are at right angles", [
        ("music.eig", 2),
        ("Multiply the eigenvalue equation from the left", r"$\mathbf e_i^H\hat{\mathbf R}\,\mathbf e_i=\nu_i\,\mathbf e_i^H\mathbf e_i=\nu_i$", "The eigenvector has length one."),
        ("Put the average in", r"$\displaystyle\nu_i=\mathbf e_i^H\Big(\frac1T\sum_t\mathbf x_t\mathbf x_t^H\Big)\mathbf e_i=\frac1T\sum_t|\mathbf e_i^H\mathbf x_t|^2=\frac1T\sum_t|y_{i,t}|^2$", "So the eigenvalue is the average power along this direction."),
        ("Two of them are at right angles", r"$\nu_1\,\mathbf e_2^H\mathbf e_1=\mathbf e_2^H\hat{\mathbf R}\,\mathbf e_1=\nu_2\,\mathbf e_2^H\mathbf e_1\ \Rightarrow\ (\nu_1-\nu_2)\,\mathbf e_2^H\mathbf e_1=0$", "The matrix may act to the right or to the left. For different eigenvalues, the product must be zero."),
        ("Together they hold all the power", r"$\nu_1+\cdots+\nu_N=\operatorname{tr}\hat{\mathbf R}=P_{\mathrm{tot}}$", "The directions share the total power among them.")],
        "music_eig", f"Eigenvalues of the {TWO}.", c_eig_power),
    "noise_perp": D("Why the noise directions touch no source", [
        ("music.noise", 1),
        ("Count the directions", r"$\operatorname{rank}\big(\mathbf A\mathbf R_\alpha\mathbf A^H\big)=M\ \Rightarrow\ N-M$ of its eigenvalues are zero $\ \Rightarrow\ N-M$ eigenvalues of $\mathbf R$ equal $\eta$", "True for different angles, and signals that are not perfect copies. Adding η·I adds η to every eigenvalue."),
        ("Take one of these eigenvectors", r"$\mathbf R\,\mathbf e_i=\eta\,\mathbf e_i\ \Rightarrow\ \mathbf A\mathbf R_\alpha\mathbf A^H\mathbf e_i+\eta\,\mathbf e_i=\eta\,\mathbf e_i\ \Rightarrow\ \mathbf A\mathbf R_\alpha\mathbf A^H\mathbf e_i=\mathbf 0$", "Put the first line in. The noise term stands on both sides and cancels."),
        ("Multiply from the left by the same eigenvector", r"$\big(\mathbf A^H\mathbf e_i\big)^H\,\mathbf R_\alpha\,\big(\mathbf A^H\mathbf e_i\big)=0\ \Rightarrow\ \mathbf A^H\mathbf e_i=\mathbf 0$", "The signals' matrix gives every other vector a positive power. So the bracket itself must be zero."),
        ("So the noise directions miss every fingerprint", r"$\mathbf E_n=[\mathbf e_{M+1}\,\cdots\,\mathbf e_N]\ \Rightarrow\ \mathbf a(\theta_m)^H\mathbf E_n=\mathbf 0$ $\ $ for every source $m$", "This holds for each of these eigenvectors. With real data it is only nearly zero.")],
        "x_perp", "A drawing: a noise direction and the plane of the sources.", c_noise_perp),
    "coh_ev": D("The two eigenvalues of the signals' matrix", [
        ("An eigenvalue makes the determinant zero", r"$\det(\mathbf R_\alpha-\nu\,\mathbf I)=(\mathcal E_1-\nu)^2-|c_{12}|^2=0$", "Two equally strong paths. The determinant of a 2 by 2 matrix: diagonal product minus the other product."),
        ("Take the root: two answers", r"$\mathcal E_1-\nu=\pm|c_{12}|\ \Rightarrow\ \nu_{+}=\mathcal E_1+|c_{12}|,\qquad\nu_{-}=\mathcal E_1-|c_{12}|$", "The root may be positive or negative. So there are two eigenvalues."),
        ("Put the likeness in", r"$|c_{12}|=\varrho\,\mathcal E_1\ \Rightarrow\ \nu_{+}=\mathcal E_1(1+\varrho),\quad\nu_{-}=\mathcal E_1(1-\varrho)$", "These are powers in the signals' matrix. In the data, the fingerprints change the values, but not how many there are."),
        ("music.coh", 4)],
        "x_cohev", "Both eigenvalues against the likeness (the formula).", c_coh_ev),
    "ridge": D("The plain fit, and why it smears", [
        ("mfocuss.dict", 5),
        ("Set its slope to zero", r"$\tilde{\mathbf A}^H(\mathbf X-\tilde{\mathbf A}\mathbf B_{\mathrm r})=\lambda_k\,\mathbf B_{\mathrm r}$", "The misfit pulls one way, the price the other. At the best answer both are equal."),
        ("Name the scaled leftover", r"$\boldsymbol\Xi:=(\mathbf X-\tilde{\mathbf A}\mathbf B_{\mathrm r})/\lambda_k\ \Rightarrow\ \mathbf B_{\mathrm r}=\tilde{\mathbf A}^H\boldsymbol\Xi$", "This is step 2, divided by the price. The whole answer comes from this small matrix."),
        ("Put the answer back into the leftover", r"$\lambda_k\boldsymbol\Xi=\mathbf X-\tilde{\mathbf A}\tilde{\mathbf A}^H\boldsymbol\Xi\ \Rightarrow\ \big(\tilde{\mathbf A}\tilde{\mathbf A}^H+\lambda_k\mathbf I\big)\,\boldsymbol\Xi=\mathbf X$", "Only an N by N matrix has to be inverted now. Step 3 then gives the answer."),
        ("mfocuss.dict", 6)],
        "mf_mn", f"Row powers, {TWO}: the plain fit, and MFOCUSS's last layer.", c_ridge),
    "wridge": D("The weighted fit: set the slope to zero", [
        ("Write the price with a matrix", r"$\displaystyle\sum_gc_g\lVert\mathbf B_{g,:}\rVert^2=\lambda_k\operatorname{tr}\big[\mathbf B^H\boldsymbol\Gamma^{-1}\mathbf B\big]$", "The inverse of a diagonal matrix holds one over each weight."),
        ("Slope of the misfit", r"$-\tilde{\mathbf A}^H\big(\mathbf X-\tilde{\mathbf A}\mathbf B\big)$", "Fingerprints times leftover: it is zero when nothing is left along any column. (A common factor 2 is dropped.)"),
        ("Slope of the price", r"$\lambda_k\,\boldsymbol\Gamma^{-1}\mathbf B$", "Each row, times its own price. Again without the factor 2."),
        ("mfocuss.solve", 3)],
        "x_price", f"Start weights and prices, {TWO}.", c_wridge),
    "small_inv": D("A small matrix solves the big system", [
        ("The big system from before", r"$\tilde{\mathbf A}^H(\mathbf X-\tilde{\mathbf A}\mathbf B)=\lambda_k\boldsymbol\Gamma^{-1}\mathbf B$", "1,701 unknowns per snapshot, one for every grid angle."),
        ("Name the scaled leftover", r"$\boldsymbol\Xi:=(\mathbf X-\tilde{\mathbf A}\mathbf B)/\lambda_k\ \Rightarrow\ \mathbf B=\boldsymbol\Gamma\tilde{\mathbf A}^H\boldsymbol\Xi$", "Divide step 1 by the price and multiply by the weights. So N numbers per snapshot build the answer."),
        ("Put the answer back into the leftover", r"$\lambda_k\boldsymbol\Xi=\mathbf X-\tilde{\mathbf A}\boldsymbol\Gamma\tilde{\mathbf A}^H\boldsymbol\Xi\ \Rightarrow\ \big(\tilde{\mathbf A}\boldsymbol\Gamma\tilde{\mathbf A}^H+\lambda_k\mathbf I\big)\,\boldsymbol\Xi=\mathbf X$", "Sort the terms. This is a small system: only N unknowns per snapshot."),
        ("Solve the small system: this is the answer", r"$\mathbf M_\gamma:=\tilde{\mathbf A}\boldsymbol\Gamma\tilde{\mathbf A}^H+\lambda_k\mathbf I\ \Rightarrow\ \boldsymbol\Xi=\mathbf M_\gamma^{-1}\mathbf X\ \Rightarrow\ \mathbf B=\boldsymbol\Gamma\tilde{\mathbf A}^H\,\mathbf M_\gamma^{-1}\,\mathbf X$", "Put it into step 2. This is the textbook formula of the slide.")],
        "x_dict", f"The sizes: few antennas, many angles. {TWO.capitalize()}, coarse grid.", c_small_inv),
    "svd_form": D("The same answer, one direction at a time", [
        ("Put the directions into the small matrix", r"$\mathbf M_\gamma=\tilde{\mathbf A}\boldsymbol\Gamma\tilde{\mathbf A}^H+\lambda_k\mathbf I=\mathbf U_\gamma\operatorname{diag}(\varsigma_i^2)\,\mathbf U_\gamma^H+\lambda_k\mathbf I$", "Use the split of the slide twice. The turn V meets its own reverse, and both cancel."),
        ("The price adds to every direction alike", r"$\mathbf M_\gamma=\mathbf U_\gamma\operatorname{diag}(\varsigma_i^2+\lambda_k)\,\mathbf U_\gamma^H$", "Five directions fill the whole space of five antennas. So U times its reverse is the unit matrix."),
        ("Now the inverse is easy", r"$\mathbf M_\gamma^{-1}=\mathbf U_\gamma\operatorname{diag}\Big(\dfrac{1}{\varsigma_i^2+\lambda_k}\Big)\,\mathbf U_\gamma^H$", "Turn, divide each direction by its own number, and turn back."),
        ("Split the matrix in front in the same way", r"$\boldsymbol\Gamma\tilde{\mathbf A}^H=\boldsymbol\Gamma^{1/2}\big(\tilde{\mathbf A}\boldsymbol\Gamma^{1/2}\big)^H=\boldsymbol\Gamma^{1/2}\,\mathbf V_\gamma\operatorname{diag}(\varsigma_i)\,\mathbf U_\gamma^H$", "The weights are positive numbers, so their roots exist."),
        ("Multiply: one factor per direction is left", r"$\mathbf B=\boldsymbol\Gamma\tilde{\mathbf A}^H\,\mathbf M_\gamma^{-1}\,\mathbf X=\boldsymbol\Gamma^{1/2}\,\mathbf V_\gamma\operatorname{diag}\Big(\dfrac{\varsigma_i}{\varsigma_i^2+\lambda_k}\Big)\,\mathbf U_\gamma^H\mathbf X$", "The inner turns cancel again. This is the textbook answer of the slide.")],
        "x_gain", f"The fit keeps ς²/(ς²+λ) of a direction: its factor, times ς. Points: the five directions, {TWO}.", c_svd_form),
    "pnorm": D("From 'few rows' to the new weights", [
        ("Ask for a good fit with few rows", r"$\displaystyle J_{\mathrm{few}}(\mathbf B):=\lVert\mathbf X-\tilde{\mathbf A}\mathbf B\rVert_F^2+\lambda_{\mathrm f}\sum_g\lVert\mathbf B_{g,:}\rVert^{\,p_k}$", "With a tiny exponent, each active row costs about one. See the table."),
        ("The slope of one row's price", r"$\lambda_{\mathrm f}\lVert\mathbf B_{g,:}\rVert^{\,p_k}$ $\ $ has the slope $\ \ p_k\,\lambda_{\mathrm f}\,\lVert\mathbf B_{g,:}\rVert^{\,p_k-2}\;\mathbf B_{g,:}$", "The chain rule, as for a plain power. The slope points along the row itself."),
        ("Set the slope of the whole cost to zero", r"$\tilde{\mathbf A}^H(\mathbf X-\tilde{\mathbf A}\mathbf B)=\tfrac{p_k}{2}\,\lambda_{\mathrm f}\operatorname{diag}\big(\lVert\mathbf B_{g,:}\rVert^{\,p_k-2}\big)\,\mathbf B$", "The slope of the misfit carries a factor of two. We divided by it."),
        ("Compare with the weighted fit", r"$\displaystyle\frac{\lambda_k}{\gamma_g}=\tfrac{p_k}{2}\,\lambda_{\mathrm f}\,\lVert\mathbf B_{g,:}\rVert^{\,p_k-2}\ \Rightarrow\ \gamma_g\propto\lVert\mathbf B_{g,:}\rVert^{\,2-p_k}$", "Both have the same left side. So this is a weighted fit whose weights depend on B."),
        ("Take the rows of the last layer", r"$\gamma_g:=E_g^{\,1-p_k/2},\qquad E_g=\lVert\mathbf B_{g,:}\rVert^2/T$", "The square root of the power is the length. Constant factors only act like another price λ.")],
        "x_pnorm", "What a row costs for four exponents (the formula).", c_pnorm),
    "feats": D("The features in detail", [
        ("mft.net", 2),
        ("mft.net", 3),
        ("mft.net", 4),
        ("Ratios in decibels", r"$\operatorname{dB}(\nu_1/\nu_2),\quad\operatorname{dB}(\nu_2/\nu_3),\quad\ln(\nu_1/\nu_N)$", "How far the strongest directions stand above the next ones. All features are ratios, so loudness cancels.")],
        "st_feat", f"Eigenvalue shares, and the beamscan's peak and mean, {TWO}.", c_feats),
    "wls": D("Why the inverse covariance: the others are Gaussian noise", [
        ("What this angle does not explain", r"$\mathbf r_{g,t}:=\mathbf x_t-\tilde{\mathbf a}_g\,\alpha_{g,t}$, $\quad$ with the covariance $\mathbf R_{\eta,\bar g}$", "It holds the signals of all other angles. We treat them as noise."),
        ("The bell curve of such noise", r"$\Pr(\mathbf x_t\mid\alpha_{g,t})\ \propto\ \exp\big(-\mathbf r_{g,t}^H\,\mathbf R_{\eta,\bar g}^{-1}\,\mathbf r_{g,t}\big)$", "For plain noise the matrix is η·I, and this is the bell curve that we know."),
        ("Most probable means least J", r"$\arg\max\Pr(\mathbf x_t\mid\alpha_{g,t})=\arg\min J_g,\qquad J_g:=\mathbf r_{g,t}^H\,\mathbf R_{\eta,\bar g}^{-1}\,\mathbf r_{g,t}$", "Take the logarithm; the minus turns max into min. Directions where the others are strong count less."),
        ("Set the slope to zero", r"$\tilde{\mathbf a}_g^H\,\mathbf R_{\eta,\bar g}^{-1}\,\big(\mathbf x_t-\tilde{\mathbf a}_g\,\hat\alpha_{g,t}\big)=0$", "As in plain least squares: nothing is left along the fingerprint, now with the inverse in between."),
        ("Solve for the signal", r"$\displaystyle\hat\alpha_{g,t}=\frac{\tilde{\mathbf a}_g^H\,\mathbf R_{\eta,\bar g}^{-1}\,\mathbf x_t}{\tilde{\mathbf a}_g^H\,\mathbf R_{\eta,\bar g}^{-1}\,\tilde{\mathbf a}_g}$", "The next derivation shows that the full covariance gives the same answer.")],
        "x_iaaw", f"What a fit at 0° lets through, {TWO}.", c_wls),
    "one_inv": D("One inverse serves every angle", [
        ("Add the angle back", r"$\mathbf R_\eta=\mathbf R_{\eta,\bar g}+\eta_g\,\tilde{\mathbf a}_g\tilde{\mathbf a}_g^H$", "This is how the covariance without angle g was made."),
        ("Multiply from the left", r"$\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\,\mathbf R_\eta=\tilde{\mathbf a}_g^H+\eta_g\,\big(\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\tilde{\mathbf a}_g\big)\,\tilde{\mathbf a}_g^H$", "The bracket is one number. So the right side is a number times the fingerprint, laid down."),
        ("Collect this number", r"$\displaystyle\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\,\mathbf R_\eta=\frac{1}{q_g}\,\tilde{\mathbf a}_g^H,\qquad q_g:=\frac{1}{1+\eta_g\,\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\tilde{\mathbf a}_g}$", "We only give the factor a name."),
        ("Multiply from the right by the full inverse", r"$\tilde{\mathbf a}_g^H\mathbf R_\eta^{-1}=q_g\,\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}$", "The full covariance cancels on the left side. So the two inverses differ by one factor only."),
        ("The factor cancels in the fraction", r"$\displaystyle\frac{\tilde{\mathbf a}_g^H\mathbf R_\eta^{-1}\mathbf x_t}{\tilde{\mathbf a}_g^H\mathbf R_\eta^{-1}\tilde{\mathbf a}_g}=\frac{q_g\,\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\mathbf x_t}{q_g\,\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\tilde{\mathbf a}_g}=\hat\alpha_{g,t}$", "So one inverse of the full covariance is enough for all 1,701 angles.")],
        "iaa_idea", f"The power map after some passes, {TWO}.", c_one_inv),
    "ista": D("The step and the bend", [
        ("Replace the misfit by a simple bowl above it", r"$\displaystyle\tfrac12\lVert\mathbf x_t-\tilde{\mathbf A}\mathbf b\rVert^2\ \le\ \frac{1}{2\epsilon_{\mathrm s}}\big\lVert\mathbf b-\hat{\mathbf b}^{(k)}\big\rVert^2+\text{const},\quad\hat{\mathbf b}^{(k)}=\mathbf b^{(k)}+\epsilon_{\mathrm s}\tilde{\mathbf A}^H\big(\mathbf x_t-\tilde{\mathbf A}\mathbf b^{(k)}\big)$", "Both agree at the last answer, in value and slope. The bowl lies above if the step size is small."),
        ("Add the price: every entry has its own cost", r"$q_b(b_g):=\tfrac12\,|b_g-\hat b_g|^2+\epsilon_{\mathrm s}\lambda_{\mathrm s}\,|b_g|$", "In the bowl the entries do not mix. We multiplied the cost by the step size."),
        ("If the entry is not zero, set the slope to zero", r"$\displaystyle b_g-\hat b_g+\epsilon_{\mathrm s}\lambda_{\mathrm s}\,\frac{b_g}{|b_g|}=0\ \Rightarrow\ |b_g|=|\hat b_g|-\epsilon_{\mathrm s}\lambda_{\mathrm s}$", "The entry keeps its direction and becomes shorter by a fixed amount."),
        ("If that would be negative, zero is best", r"$|\hat b_g|\le\epsilon_{\mathrm s}\lambda_{\mathrm s}\ \Rightarrow\ b_g=0$", "Small entries disappear. Both cases together are the bend of the slide.")],
        "st_soft", "The bend: input entry against output entry (the formula).", c_ista),
    "logit": D("Why the shifted settings stay between 0 and 1", [
        ("du.learn", 2),
        ("The sigmoid is the way back", r"$\displaystyle\operatorname{sigmoid}(u_k)=\frac{1}{1+e^{-u_k}}=\frac{1}{1+(1-\lambda^0_k)/\lambda^0_k}=\lambda^0_k$", "Put the logarithm in. Without a shift we get the start value back."),
        ("With a shift", r"$\displaystyle\lambda_k=\operatorname{sigmoid}\big(u_k+\Delta^{\lambda}_k\big)=\frac{\lambda^0_k\,e^{\Delta^{\lambda}_k}}{(1-\lambda^0_k)+\lambda^0_k\,e^{\Delta^{\lambda}_k}}$", "The numerator is one part of the denominator. So the result is always between zero and one."),
        ("For a small start value", r"$\lambda_k\approx\lambda^0_k\,e^{\Delta^{\lambda}_k}$", "While the price is small, the shift multiplies it. A shift of 0.7 doubles it, −0.7 halves it.")],
        "du_idea", f"Start values and learned values, {TWO}.", c_logit),
    "valid": D("Why the repaired matrix is always a covariance", [
        ("It equals its own conjugate transpose", r"$\mathbf C_{+}^H=(\mathbf C^H\mathbf C+\mathbf I)^H=\mathbf C^H\mathbf C+\mathbf I=\mathbf C_{+}$", "Laying a product down swaps the factors. Here that gives the same product."),
        ("ssn.surrogate", 3),
        ("So its eigenvalues are at least one", r"$q_{\mathbf u}\ge\lVert\mathbf u\rVert^2\ \Rightarrow$ every eigenvalue of $\mathbf C_{+}$ is $\ge1$", "Take an eigenvector of length one for u: the power along it is its eigenvalue."),
        ("The measured covariance has the same property", r"$\displaystyle\mathbf u^H\bar{\mathbf R}\,\mathbf u=\frac1T\sum_t|\mathbf u^H\bar{\mathbf x}_t|^2\ \ge\ 0$", "A sum of two such matrices with positive shares has it too. So MUSIC can always read the mix.")],
        "x_psd", "A small example with 2 by 2 matrices.", c_valid),
    "soft_peak": D("A slope through the peak", [
        ("Weights from the spectrum", r"$\displaystyle\varpi_g:=\frac{e^{\,S_{\mathrm{MU}}(\theta_g)/s_{\mathrm{soft}}}}{\sum_{g'}e^{\,S_{\mathrm{MU}}(\theta_{g'})/s_{\mathrm{soft}}}},\qquad\tilde\theta_m=\sum_g\varpi_g\,\theta_g$", "The softmax of the slide, written out. Angles near the peak get nearly all the weight."),
        ("How each weight reacts to one spectrum value", r"$\displaystyle\frac{\partial\varpi_g}{\partial S_{\mathrm{MU}}(\theta_g)}=\frac{\varpi_g\,(1-\varpi_g)}{s_{\mathrm{soft}}},\qquad\frac{\partial\varpi_{g'}}{\partial S_{\mathrm{MU}}(\theta_g)}=-\frac{\varpi_{g'}\,\varpi_g}{s_{\mathrm{soft}}}$ $\ $ for $g'\ne g$", "The quotient rule. The weight of this angle grows; all others shrink, because the sum stays one."),
        ("Add up over all weights: how the soft peak reacts", r"$\displaystyle\frac{\partial\tilde\theta_m}{\partial S_{\mathrm{MU}}(\theta_g)}=\sum_{g'}\theta_{g'}\frac{\partial\varpi_{g'}}{\partial S_{\mathrm{MU}}(\theta_g)}=\frac{\varpi_g\,(\theta_g-\tilde\theta_m)}{s_{\mathrm{soft}}}$", "More power on the right side pulls the soft peak to the right. This is the slope that training needs."),
        ("What training does with it", r"$\mathcal L_{\mathrm{angle}}\ \to\ \tilde\theta_m\ \to\ S_{\mathrm{MU}}\ \to\ \mathbf E_n\ \to\ \mathbf R_z\ \to\ \mathbf C$", "The chain rule carries the slope back, step by step, to the network's weights.")],
        "x_soft", f"MUSIC's peak read softly, {TWO}. These formulas treat the softness as fixed.", c_soft_peak),
    "softmax": D("Softmax, and why we divide by a root", [
        ("Shares are positive and add up to one", r"$\displaystyle\sum_{n'}\mathcal A_{nn'}=\frac{\sum_{n'}e^{\,e_{nn'}}}{\sum_{n''}e^{\,e_{nn''}}}=1$", "An exponential is never negative. Numerator and denominator add the same numbers."),
        ("Only differences between scores matter", r"$\displaystyle\frac{\mathcal A_{nn'}}{\mathcal A_{nn''}}=e^{\,e_{nn'}-e_{nn''}}$", "One point more means about 2.7 times the share. Ten points more means nearly everything."),
        ("A dot product is a sum of many products", r"$\mathbf q_n^T\mathbf k_{n'}$: $\ d_h$ products, each of size about one $\ \Rightarrow\ $ typical size $\sqrt{d_h}$", "For unrelated numbers the squares add, not the sizes. This is the same rule as for noise."),
        ("So the root brings the scores back to size one", r"$e_{nn'}=\mathbf q_n^T\mathbf k_{n'}\,/\,\sqrt{d_h}$", "Otherwise one share would often take nearly everything, and training would hardly find a slope.")],
        "x_attv", "A drawing: one question, three labels.", c_softmax),
    "sigma_best": D("Why the loss teaches an honest doubt", [
        ("Describe the misses by a bell curve", r"$\displaystyle\Pr(r_m)=\frac{1}{\sqrt{2\pi}\,\sigma_m}\,e^{-r_m^2/(2\sigma_m^2)}$", "The network states how wide the curve is. That width is its doubt."),
        ("Take minus the logarithm", r"$\displaystyle-\ln\Pr(r_m)=\ln\sigma_m+\frac{r_m^2}{2\sigma_m^2}+\tfrac12\ln(2\pi)$", "The last part is a constant. The rest is the loss for the doubt."),
        ("lite.sigma", 4),
        ("Both kinds of lies cost", r"$\sigma_m\ll|r_m|$: the second part explodes; $\quad\sigma_m\gg|r_m|$: the first part grows", "Being too sure is punished hard, being too careful a little. Over many scenes the honest value wins.")],
        "x_nll", "The loss for two misses (the formula).", c_sigma_best),
    "bayes": D("From beliefs to prices", [
        ("The most probable angles, by Bayes' rule", r"$\hat{\boldsymbol\theta}=\arg\max\ \Pr(\boldsymbol\theta\mid\mathbf X)=\arg\max\ \Pr(\mathbf X\mid\boldsymbol\theta)\,\Pr(\boldsymbol\theta)$", "How well the angles fit the data, times the belief before. The denominator holds no angle."),
        ("Minus the logarithm: max becomes min, the product a sum", r"$\hat{\boldsymbol\theta}=\arg\min\big[-\ln\Pr(\mathbf X\mid\boldsymbol\theta)-\ln\Pr(\boldsymbol\theta)\big]$", "The largest belief becomes the lowest price."),
        ("The data's part: best signals and noise power put in", r"$\displaystyle-\ln\max_{\boldsymbol\alpha,\,\eta}\Pr(\mathbf X\mid\boldsymbol\theta,\boldsymbol\alpha,\eta)=NT\ln\operatorname{tr}[\mathbf P_A^{\perp}\hat{\mathbf R}]+\text{const}=C_{\mathrm{data}}(\boldsymbol\theta)+\text{const}$", "The power that the angles leave unexplained ({lik})."),
        ("The network's part: one bell curve per source", r"$-\ln\Pr(\boldsymbol\theta)=\sum_m(\theta_m-\mu_m)^2/(2\sigma_m^2)+\text{const}=C_{\mathrm{net}}(\boldsymbol\theta)+\text{const}$", "The logarithm undoes the exponential. A sure angle has a steep price."),
        ("Add them", r"$C(\boldsymbol\theta)=\beta\,C_{\mathrm{data}}(\boldsymbol\theta)+C_{\mathrm{net}}(\boldsymbol\theta),\qquad\hat{\boldsymbol\theta}=\arg\min\ C(\boldsymbol\theta)$", "Bayes says β = 1. We tune it, because the network's belief already comes from the same data.")],
        "x_prices_dfm", f"Moving source 2 only, {TWO}, with β = 1.", c_bayes),
    "att_cost": D("Counting the work of attention", [
        ("One learned matrix, applied to one token", r"$d$ outputs, each a sum of $d$ products $\ \Rightarrow\ d^2$ multiply-adds", "A matrix with d rows and d columns, times a vector."),
        ("Four matrices, all tokens", r"$4\times L_{\mathrm t}\times d^2=4L_{\mathrm t}d^2$", "Questions, labels, contents, and one matrix that mixes the heads at the end."),
        ("All scores, then all averages", r"$L_{\mathrm t}\times L_{\mathrm t}\times d$ for the scores, the same for the averages: $\ 2L_{\mathrm t}^2d$", "Each token meets each token, and each meeting costs d multiply-adds."),
        ("With windows", r"$L_{\mathrm t}\times L_w\times d$ for each of the two: $\ 2L_{\mathrm t}L_w\,d$", "Each token meets only the tokens of its window. The square is gone.")],
        "x_who", "A drawing with 24 tokens: blue pairs are compared.", c_att_cost),
    "mvdr": D("The best weights, by Lagrange's method", [
        ("Least power, with the wanted angle kept", r"$\displaystyle\min_{\mathbf w}\ \mathbf w^H\hat{\mathbf R}\,\mathbf w\quad$ under the condition $\quad\mathbf w^H\tilde{\mathbf a}(\theta)=1$", "Without the condition, the beam with no weights at all would win."),
        ("Add the condition to the cost", r"$J_{\mathrm L}(\mathbf w):=\mathbf w^H\hat{\mathbf R}\,\mathbf w-2\operatorname{Re}\big[\lambda_{\mathrm L}\,\big(\mathbf w^H\tilde{\mathbf a}(\theta)-1\big)\big]$", "Lagrange's method. The new term is zero for every allowed beam, so it changes nothing there."),
        ("Set the slope to zero", r"$\hat{\mathbf R}\,\mathbf w-\lambda_{\mathrm L}\,\tilde{\mathbf a}(\theta)=\mathbf 0\ \Rightarrow\ \mathbf w=\lambda_{\mathrm L}\,\hat{\mathbf R}^{-1}\tilde{\mathbf a}(\theta)$", "The power is a bowl and never negative. So the one flat point is its lowest point."),
        ("The condition fixes the multiplier", r"$\displaystyle\mathbf w^H\tilde{\mathbf a}(\theta)=\lambda_{\mathrm L}\,\tilde{\mathbf a}(\theta)^H\hat{\mathbf R}^{-1}\tilde{\mathbf a}(\theta)=1\ \Rightarrow\ \lambda_{\mathrm L}=\frac{1}{\tilde{\mathbf a}(\theta)^H\hat{\mathbf R}^{-1}\tilde{\mathbf a}(\theta)}$", "Put step 3 into the condition. The denominator is a positive number, so the multiplier is real."),
        ("Put it in: the best beam and its power", r"$\displaystyle\mathbf w_{\mathrm{MV}}=\frac{\hat{\mathbf R}^{-1}\tilde{\mathbf a}(\theta)}{\tilde{\mathbf a}(\theta)^H\hat{\mathbf R}^{-1}\tilde{\mathbf a}(\theta)},\qquad P(\mathbf w_{\mathrm{MV}})=\mathbf w_{\mathrm{MV}}^H\big(\lambda_{\mathrm L}\,\tilde{\mathbf a}(\theta)\big)=\lambda_{\mathrm L}$", "In the power, matrix and inverse cancel. Then use the condition once more.")],
        "x_mvdr", f"Two beams aimed at 0°, {TWO}.", c_mvdr),
    "reach": D("How far one token can see", [
        ("One window", r"$L_w\,w_{\mathrm{tok}}=8\times0.5^\circ=4^\circ$", "Eight tokens of half a degree each."),
        ("Then a shifted window", r"$R_{\mathrm{see}}=2L_w\,w_{\mathrm{tok}}=8^\circ$", "It joins two old windows. Its tokens already know what each of these held, so the view doubles."),
        ("After a merge, a token is twice as wide", r"$w_{\mathrm{tok}}\leftarrow2\,w_{\mathrm{tok}},\quad$ then $\quad R_{\mathrm{see}}\leftarrow R_{\mathrm{see}}+2L_w\,w_{\mathrm{tok}}$", "The next stage adds the same two windows, but they cover twice the angle."),
        ("Three stages", r"$8^\circ\ \to\ 8^\circ+16^\circ=24^\circ\ \to\ 24^\circ+32^\circ=56^\circ$", "These are the widest views; some tokens see less. A window always holds eight tokens.")],
        "x_tree", "A drawing: two tokens become one, twice.", c_reach),
    "bce": D("The loss for yes or no", [
        ("Probability of the right answer", r"$\mathrm{pres}(\bar\theta)\ $ if a source is there, $\qquad1-\mathrm{pres}(\bar\theta)\ $ if not", "The token states how likely a source is. We ask how much it believed in the truth."),
        ("Both cases in one formula", r"$\mathrm{pres}(\bar\theta)^{\,\mathrm{tgt}(\bar\theta)}\,\big(1-\mathrm{pres}(\bar\theta)\big)^{1-\mathrm{tgt}(\bar\theta)}$", "The target is one or zero. A power of zero gives one, so only the right factor stays."),
        ("Minus the logarithm turns it into a loss", r"$-\mathrm{tgt}(\bar\theta)\ln\mathrm{pres}(\bar\theta)-\big(1-\mathrm{tgt}(\bar\theta)\big)\ln\big(1-\mathrm{pres}(\bar\theta)\big)$", "It says how surprised the token is by the truth."),
        ("Add all tokens", r"$\displaystyle\mathcal L_{\mathrm{BCE}}=-\sum_{\bar\theta}\big[\cdots\big]$", "The tokens answer independently, so their probabilities multiply and their logarithms add.")],
        "x_bce", "The loss of one token (the formula).", c_bce),
}
