"""The student decks' derivations (Task 78, 2026-12-27): the full algebra behind the equation steps.

The user (2026-12-27): "if there is and equation step that is not straight foreward then put a button with hyperlink to an
appendix that shows the full mathematical derivation and explanations".

DER  key -> D(title, lines, picture, caption, check). A line is (title, equation, explanation), or (topic, step number) for a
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
    "ap_dw": (r"\mathbf w_{\Delta}", "difference of a beam to the MVDR beam", "--"),
    "ap_bq": (r"q_b(b_g)", r"cost of one entry $b_g$ of the answer", "--"),
}


def D(title, lines, fig, cap, check):
    return dict(title=title, lines=lines, fig=fig, cap=cap, check=check)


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


def c_ls_best():
    x, a, al, tot = _ls()
    r = x - a * al
    J, f = np.sum(np.abs(r) ** 2) / tot, 1 - abs(np.vdot(a, x)) ** 2 / np.vdot(a, a).real / tot
    worse = min(np.sum(np.abs(x - a * al * q) ** 2) / tot for q in (0.9, 1.1, np.exp(0.2j)))
    assert same(J, f) and worse > J
    return [["First snapshot, first path", "Share of its power"], ["Leftover, computed directly", pc(J)], ["Leftover by the formula of step 2", pc(f)],
            ["Leftover with a signal 10 % too large", pc(np.sum(np.abs(x - a * al * 1.1) ** 2) / tot)], ["Leftover along the fingerprint", tiny(abs(np.vdot(a, r)) / tot)]]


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
    return [[f"{ONE.capitalize()}, best angle", "Value"], ["Leftover power Q", num(q)], ["Q divided by the 5 antennas", num(q / N)], ["Least surprise, found by trying", num(k)]]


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
    return [[f"{TWO.capitalize()}: grid angles that hold", "Number"], ["over half the peak: plain fit", f"{a} of {f['G']:,}"], [f"the same after {f['K_run']} reweighted layers", f"{b} of {f['G']:,}"], ["true paths", "2"]]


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


def c_small_inv():
    lam, x, Ad, gam, Bv, big, _ = _solves()
    d = np.abs(big - Bv).max() / np.abs(Bv).max()
    assert d < 1e-6, d
    n = len(gam)
    return [[f"{TWO.capitalize()}, every 4th grid angle", "Value"], ["Unknowns of the big system", f"{n} × {n}"], ["Size of the small matrix", "5 × 5"], ["Largest difference of the two answers", "0 (rounding error)"]]


def c_pnorm():
    f = lambda v, p: v ** p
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
    assert same(q, f)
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
        ("Write the squared leftover out", r"$J_t=\lVert\mathbf x_t-\mathbf a\,\alpha_t\rVert^2=\lVert\mathbf x_t\rVert^2-\alpha_t\,\mathbf x_t^H\mathbf a-\overline{\alpha_t}\,\mathbf a^H\mathbf x_t+\lVert\mathbf a\rVert^2|\alpha_t|^2$", "Multiply out, as with real numbers. We write a for a(θ) here."),
        ("Complete the square", r"$\displaystyle J_t=\lVert\mathbf a\rVert^2\,|\alpha_t-\hat\alpha_t|^2+\lVert\mathbf x_t\rVert^2-\frac{|\mathbf a^H\mathbf x_t|^2}{\lVert\mathbf a\rVert^2},\qquad\hat\alpha_t:=\frac{\mathbf a^H\mathbf x_t}{\lVert\mathbf a\rVert^2}$", "Multiply this out again and you get the first line back."),
        ("Only one part depends on the signal", r"$\lVert\mathbf a\rVert^2\,|\alpha_t-\hat\alpha_t|^2\ \ge\ 0$, $\quad$ and it is $0$ only for $\alpha_t=\hat\alpha_t$", "A squared size is never negative. So this value of the signal gives the smallest leftover."),
        ("What the leftover then looks like", r"$\mathbf a^H\mathbf r_t=\mathbf a^H\mathbf x_t-\lVert\mathbf a\rVert^2\,\hat\alpha_t=0$", "Nothing of it points along the fingerprint: it stands at right angles. The slides use this as a shortcut.")],
        "st_ls", f"First snapshot of the {TWO}, first path only.", c_ls_best),
    "proj": D("What a projector does", [
        ("Projecting twice changes nothing more", r"$\displaystyle\mathbf P_A\mathbf P_A=\frac{\mathbf a\,(\mathbf a^H\mathbf a)\,\mathbf a^H}{\lVert\mathbf a\rVert^4}=\frac{\mathbf a\,\mathbf a^H}{\lVert\mathbf a\rVert^2}=\mathbf P_A$", "The bracket in the middle is a number: the squared length. It cancels. We write a for a(θ)."),
        ("The two parts are at right angles", r"$(\mathbf P_A\mathbf x_t)^H\,\mathbf P_A^{\perp}\mathbf x_t=\mathbf x_t^H\,\mathbf P_A(\mathbf I-\mathbf P_A)\,\mathbf x_t=\mathbf x_t^H(\mathbf P_A-\mathbf P_A)\,\mathbf x_t=0$", "A projector equals its own conjugate transpose. Then use the first line."),
        ("So the squares add, as in Pythagoras", r"$\lVert\mathbf x_t\rVert^2=\lVert\mathbf P_A\mathbf x_t+\mathbf P_A^{\perp}\mathbf x_t\rVert^2=\lVert\mathbf P_A\mathbf x_t\rVert^2+\lVert\mathbf P_A^{\perp}\mathbf x_t\rVert^2$", "The mixed products are zero, by the second line."),
        ("The same holds for several fingerprints", r"$\mathbf P_A=\mathbf A(\mathbf A^H\mathbf A)^{-1}\mathbf A^H\ \Rightarrow\ \mathbf P_A\mathbf P_A=\mathbf A(\mathbf A^H\mathbf A)^{-1}(\mathbf A^H\mathbf A)(\mathbf A^H\mathbf A)^{-1}\mathbf A^H=\mathbf P_A$", "A matrix times its inverse is the identity, so the middle disappears.")],
        "x_ls", f"First snapshot of the {TWO}, first path only. To scale.", c_proj),
    "loglik": D("From a product of densities to a sum", [
        ("The logarithm turns a product into a sum", r"$\displaystyle-\ln\Pr(\mathbf X\mid\boldsymbol\theta)=-\ln\prod_{n,t}\Pr(\varepsilon_{n,t})=-\sum_{n,t}\ln\Pr(\varepsilon_{n,t})$", "The rule ln(ab) = ln a + ln b, used again and again."),
        ("Put the bell curve in", r"$\displaystyle-\ln\Pr(\varepsilon_{n,t})=-\ln\Big(\frac1{\pi\eta}\,e^{-|\varepsilon_{n,t}|^2/\eta}\Big)=\ln(\pi\eta)+\frac{|\varepsilon_{n,t}|^2}{\eta}$", "The logarithm undoes the exponential."),
        ("The first part is the same for every entry", r"$\displaystyle\sum_{n,t}\ln(\pi\eta)=NT\ln(\pi\eta)$", "There are N antennas times T snapshots."),
        ("Collect the second part snapshot by snapshot", r"$\displaystyle\sum_{n}|\varepsilon_{n,t}|^2=\lVert\boldsymbol\varepsilon_t\rVert^2=\lVert\mathbf x_t-\mathbf A\boldsymbol\alpha_t\rVert^2$", "Squared sizes added over the antennas are a squared length. Noise is what the guess leaves over.")],
        "x_surprise", "The surprise of one noise value (the formula).", c_loglik),
    "trace": D("The trace rule: from snapshots to the covariance", [
        ("Projecting twice changes nothing more", r"$\lVert\mathbf P_A^{\perp}\mathbf x_t\rVert^2=\mathbf x_t^H\mathbf P_A^{\perp H}\mathbf P_A^{\perp}\mathbf x_t=\mathbf x_t^H\mathbf P_A^{\perp}\mathbf x_t$", "The matrix equals its own conjugate transpose, and applied twice it is the same."),
        ("Write the product as a double sum", r"$\displaystyle\mathbf x_t^H\mathbf P_A^{\perp}\mathbf x_t=\sum_{n}\sum_{n'}\overline{x_{n,t}}\,P^{\perp}_{nn'}\,x_{n',t}=\sum_{n}\sum_{n'}P^{\perp}_{nn'}\,x_{n',t}\,\overline{x_{n,t}}$", "Plain numbers may change places. The last two factors are one entry of the snapshot's own small matrix."),
        ("basics.lik", 4),
        ("Average: the covariance appears", r"$\displaystyle\frac1T\sum_t\operatorname{tr}[\mathbf P_A^{\perp}\mathbf S_t]=\operatorname{tr}\Big[\mathbf P_A^{\perp}\,\frac1T\sum_t\mathbf S_t\Big]=\operatorname{tr}[\mathbf P_A^{\perp}\hat{\mathbf R}]=Q(\boldsymbol\theta)$", "The first matrix is the same for all snapshots, so it can stay outside the average.")],
        "st_lik", f"What this number decides: the most likely angle, {ONE}.", c_trace),
    "noise_ml": D("The best noise power, put back in", [
        ("What depends on the noise power?", r"$\displaystyle\mathcal U(\boldsymbol\theta)=NT\ln(\pi\eta)+\frac{T\,Q(\boldsymbol\theta)}{\eta}$", "A small noise power makes the first part small, but the second one large."),
        ("basics.lik", 6),
        ("The slope in detail", r"$\displaystyle\frac{NT}{\eta}-\frac{T\,Q(\boldsymbol\theta)}{\eta^2}=0\quad\Rightarrow\quad N\,\eta=Q(\boldsymbol\theta)$", "Multiply by the squared noise power and divide by T."),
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
        ("music.noise", 3),
        ("Apply the ideal covariance to such a direction", r"$\mathbf R\,\mathbf e_\perp=\mathbf A\mathbf R_\alpha\,(\mathbf A^H\mathbf e_\perp)+\eta\,\mathbf I\,\mathbf e_\perp=\mathbf 0+\eta\,\mathbf e_\perp$", "The bracket is zero by the line before. Only the noise is left: an eigenvector with eigenvalue η."),
        ("music.noise", 5),
        ("So the weakest eigenvectors are the noise", r"$\nu_1\ge\nu_2>\eta=\nu_3=\nu_4=\nu_5$", "Two sources, five antennas. With real data the last three are only nearly equal.")],
        "x_perp", "A drawing: a noise direction and the plane of the sources.", c_noise_perp),
    "coh_ev": D("The two eigenvalues of two alike paths", [
        ("An eigenvalue makes the determinant zero", r"$\det(\mathbf R_\alpha-\nu_{+}\mathbf I)=(\mathcal E_1-\nu_{+})^2-|c_{12}|^2=0$", "Two equally strong paths. The determinant of a 2 by 2 matrix: diagonal product minus the other product."),
        ("Take the root: two answers", r"$\mathcal E_1-\nu_{+}=-|c_{12}|\ \Rightarrow\ \nu_{+}=\mathcal E_1+|c_{12}|,\qquad\mathcal E_1-\nu_{-}=|c_{12}|\ \Rightarrow\ \nu_{-}=\mathcal E_1-|c_{12}|$", "The root may be positive or negative."),
        ("Put the likeness in", r"$|c_{12}|=\varrho\,\mathcal E_1\ \Rightarrow\ \nu_{+}=\mathcal E_1(1+\varrho),\quad\nu_{-}=\mathcal E_1(1-\varrho)$", "For equally strong paths, the average product is the likeness times the power."),
        ("music.coh", 4)],
        "x_cohev", "Both eigenvalues against the likeness (the formula).", c_coh_ev),
    "ridge": D("The plain fit, and why it smears", [
        ("mfocuss.dict", 5),
        ("Its slope is zero at the best answer", r"$-\tilde{\mathbf A}^H(\mathbf X-\tilde{\mathbf A}\mathbf B_{\mathrm r})+\lambda_k\mathbf B_{\mathrm r}=\mathbf 0\ \Rightarrow\ \big(\tilde{\mathbf A}^H\tilde{\mathbf A}+\lambda_k\mathbf I\big)\mathbf B_{\mathrm r}=\tilde{\mathbf A}^H\mathbf X$", "Misfit pulls one way, price the other. At the best answer both are equal."),
        ("mfocuss.dict", 6),
        ("Why it smears", r"$\mathbf B_{\mathrm r}=\tilde{\mathbf A}^H\,\big(\cdots\big)$: $\quad$ row $g$ is $\ \tilde{\mathbf a}_g^H\big(\cdots\big)$", "Neighbouring angles have nearly the same fingerprint, so their rows are nearly the same too.")],
        "mf_mn", f"Row powers, {TWO}: the plain fit, and MFOCUSS's last layer.", c_ridge),
    "wridge": D("The weighted fit: set the slope to zero", [
        ("Write the price with a matrix", r"$\displaystyle\sum_gc_g\lVert\mathbf B_{g,:}\rVert^2=\lambda_k\operatorname{tr}\big[\mathbf B^H\boldsymbol\Gamma^{-1}\mathbf B\big]$", "The inverse of a diagonal matrix holds one over each weight."),
        ("Slope of the misfit", r"$-\tilde{\mathbf A}^H\big(\mathbf X-\tilde{\mathbf A}\mathbf B\big)$", "Fingerprints times leftover: it is zero when nothing is left along any column. (A common factor 2 is dropped.)"),
        ("Slope of the price", r"$\lambda_k\,\boldsymbol\Gamma^{-1}\mathbf B$", "Each row, times its own price. Again without the factor 2."),
        ("mfocuss.solve", 3)],
        "x_price", f"Start weights and prices, {TWO}.", c_wridge),
    "small_inv": D("A small matrix solves the big system", [
        ("Try this answer in the big system", r"$\mathbf B=\boldsymbol\Gamma\tilde{\mathbf A}^H\mathbf M_\gamma^{-1}\mathbf X,\qquad\mathbf M_\gamma=\tilde{\mathbf A}\boldsymbol\Gamma\tilde{\mathbf A}^H+\lambda_k\mathbf I$", "We show that it solves the system of the derivation before."),
        ("Multiply out the left side", r"$\big(\tilde{\mathbf A}^H\tilde{\mathbf A}+\lambda_k\boldsymbol\Gamma^{-1}\big)\,\boldsymbol\Gamma\tilde{\mathbf A}^H=\tilde{\mathbf A}^H\tilde{\mathbf A}\boldsymbol\Gamma\tilde{\mathbf A}^H+\lambda_k\tilde{\mathbf A}^H$", "In the second product, the weights and their inverse cancel."),
        ("Take the common factor out", r"$=\tilde{\mathbf A}^H\big(\tilde{\mathbf A}\boldsymbol\Gamma\tilde{\mathbf A}^H+\lambda_k\mathbf I\big)=\tilde{\mathbf A}^H\mathbf M_\gamma$", "The small matrix appears."),
        ("Put the rest of the answer behind it", r"$\big(\tilde{\mathbf A}^H\tilde{\mathbf A}+\lambda_k\boldsymbol\Gamma^{-1}\big)\,\mathbf B=\tilde{\mathbf A}^H\mathbf M_\gamma\,\mathbf M_\gamma^{-1}\mathbf X=\tilde{\mathbf A}^H\mathbf X$", "This is the right side of the big system. So the answer is correct.")],
        "x_dict", f"The sizes: few antennas, many angles. {TWO.capitalize()}, coarse grid.", c_small_inv),
    "pnorm": D("From 'few rows' to the new weights", [
        ("Why a tiny exponent counts rows", r"$p_k\to0:\qquad\lVert\mathbf B_{g,:}\rVert^{\,p_k}\to1\ $ for every active row, $\quad0$ for an empty row", "Any positive number to the power of nearly zero is nearly one. See the table."),
        ("mfocuss.reweight", 2),
        ("Write one over the price with the row's power", r"$\displaystyle\frac1{c^\star_g}=\lVert\mathbf B_{g,:}\rVert^{\,2-p_k}=\big(\lVert\mathbf B_{g,:}\rVert^2\big)^{1-p_k/2}=(T\,E_g)^{1-p_k/2}$", "The row's average power is its squared length, divided by the number of snapshots."),
        ("Drop the constant", r"$\gamma_g:=E_g^{\,1-p_k/2}$", "The factor with T is the same for all rows. It only acts like another price λ.")],
        "x_pnorm", "What a row costs for four exponents (the formula).", c_pnorm),
    "feats": D("The features in detail", [
        ("mft.net", 2),
        ("mft.net", 3),
        ("mft.net", 4),
        ("Ratios in decibels", r"$\operatorname{dB}(\nu_1/\nu_2),\quad\operatorname{dB}(\nu_2/\nu_3),\quad\ln(\nu_1/\nu_N)$", "How far the strongest directions stand above the next ones. All features are ratios, so loudness cancels.")],
        "st_feat", f"Eigenvalue shares, and the beamscan's peak and mean, {TWO}.", c_feats),
    "wls": D("Least squares with a fair ruler", [
        ("iaa.fit", 3),
        ("iaa.fit", 4),
        ("Set the slope to zero", r"$\tilde{\mathbf a}_g^H\,\mathbf R_{\eta,\bar g}^{-1}\,\big(\mathbf x_t-\tilde{\mathbf a}_g\,\hat\alpha_{g,t}\big)=0$", "As in plain least squares: nothing is left along the fingerprint, now measured with the new ruler."),
        ("Solve for the signal", r"$\displaystyle\hat\alpha_{g,t}=\frac{\tilde{\mathbf a}_g^H\,\mathbf R_{\eta,\bar g}^{-1}\,\mathbf x_t}{\tilde{\mathbf a}_g^H\,\mathbf R_{\eta,\bar g}^{-1}\,\tilde{\mathbf a}_g}$", "The slide uses the full covariance instead. The next derivation shows that the answer is the same.")],
        "x_iaaw", f"What a fit at 0° lets through, {TWO}.", c_wls),
    "one_inv": D("One inverse serves every angle", [
        ("Add the angle back", r"$\mathbf R_\eta=\mathbf R_{\eta,\bar g}+\eta_g\,\tilde{\mathbf a}_g\tilde{\mathbf a}_g^H$", "This is how the covariance without angle g was made."),
        ("Multiply from the left", r"$\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\,\mathbf R_\eta=\tilde{\mathbf a}_g^H+\eta_g\,\big(\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\tilde{\mathbf a}_g\big)\,\tilde{\mathbf a}_g^H$", "The bracket is one number. So the right side is a number times the fingerprint, laid down."),
        ("iaa.fit", 6),
        ("The factor cancels in the fraction", r"$\displaystyle\frac{\tilde{\mathbf a}_g^H\mathbf R_\eta^{-1}\mathbf x_t}{\tilde{\mathbf a}_g^H\mathbf R_\eta^{-1}\tilde{\mathbf a}_g}=\frac{q_g\,\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\mathbf x_t}{q_g\,\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\tilde{\mathbf a}_g}=\hat\alpha_{g,t}$", "So one inverse of the full covariance is enough for all 1,701 angles.")],
        "iaa_idea", f"The power map after some passes, {TWO}.", c_one_inv),
    "ista": D("The step and the bend", [
        ("The slope of the misfit", r"$\displaystyle\tfrac12\lVert\mathbf x_t-\tilde{\mathbf A}\mathbf b\rVert^2$ $\quad$ has the slope $\quad-\tilde{\mathbf A}^H(\mathbf x_t-\tilde{\mathbf A}\mathbf b)=-\tilde{\mathbf A}^H\mathbf r^{(k)}$", "Walking against the slope lowers the misfit. That is the step of the slide."),
        ("After that step, each entry settles its own price", r"$q_b(b_g):=\tfrac12\,|b_g-\hat b_g|^2+\epsilon_{\mathrm s}\lambda_{\mathrm s}\,|b_g|$", "It should stay close to the step's value, but every size costs. This is the second part of the cost."),
        ("For a positive entry, set the slope to zero", r"$b_g-\hat b_g+\epsilon_{\mathrm s}\lambda_{\mathrm s}=0\ \Rightarrow\ b_g=\hat b_g-\epsilon_{\mathrm s}\lambda_{\mathrm s}$", "The entry shrinks by a fixed amount."),
        ("If that would be negative, zero is best", r"$|\hat b_g|\le\epsilon_{\mathrm s}\lambda_{\mathrm s}\ \Rightarrow\ b_g=0$", "Small entries disappear. Negative or complex entries shrink in the same way and keep their direction.")],
        "st_soft", "The bend: input entry against output entry (the formula).", c_ista),
    "logit": D("Why the shifted settings stay between 0 and 1", [
        ("du.learn", 2),
        ("The sigmoid is the way back", r"$\displaystyle\operatorname{sigmoid}(u_k)=\frac{1}{1+e^{-u_k}}=\frac{1}{1+(1-\lambda^0_k)/\lambda^0_k}=\lambda^0_k$", "Put the logarithm in. Without a shift we get the start value back."),
        ("With a shift", r"$\displaystyle\lambda_k=\operatorname{sigmoid}\big(u_k+\Delta^{\lambda}_k\big)=\frac{\lambda^0_k\,e^{\Delta^{\lambda}_k}}{(1-\lambda^0_k)+\lambda^0_k\,e^{\Delta^{\lambda}_k}}$", "The numerator is one part of the denominator. So the result is always between zero and one."),
        ("For a small start value", r"$\lambda_k\approx\lambda^0_k\,e^{\Delta^{\lambda}_k}$", "The shift multiplies the price. A shift of 0.7 doubles it, and −0.7 halves it.")],
        "du_idea", f"Start values and learned values, {TWO}.", c_logit),
    "valid": D("Why the repaired matrix is always a covariance", [
        ("It equals its own conjugate transpose", r"$\mathbf C_{+}^H=(\mathbf C^H\mathbf C+\mathbf I)^H=\mathbf C^H\mathbf C+\mathbf I=\mathbf C_{+}$", "Laying a product down swaps the factors. Here that gives the same product."),
        ("ssn.surrogate", 3),
        ("So its eigenvalues are at least one", r"$q_{\mathbf u}\ge\lVert\mathbf u\rVert^2\ \Rightarrow$ every eigenvalue of $\mathbf C_{+}$ is $\ge1$", "Take an eigenvector of length one for u: the power along it is its eigenvalue."),
        ("The measured covariance has the same property", r"$\displaystyle\mathbf u^H\bar{\mathbf R}\,\mathbf u=\frac1T\sum_t|\mathbf u^H\bar{\mathbf x}_t|^2\ \ge\ 0$", "A sum of two such matrices with positive shares has it too. So MUSIC can always read the mix.")],
        "x_psd", "A small example with 2 by 2 matrices.", c_valid),
    "soft_peak": D("A slope through the peak", [
        ("Weights from the spectrum", r"$\displaystyle\varpi_g:=\frac{e^{\,S_{\mathrm{MU}}(\theta_g)/s_{\mathrm{soft}}}}{\sum_{g'}e^{\,S_{\mathrm{MU}}(\theta_{g'})/s_{\mathrm{soft}}}},\qquad\tilde\theta_m=\sum_g\varpi_g\,\theta_g$", "The softmax of the slide, written out. Angles near the peak get nearly all the weight."),
        ("How a weight reacts to its own spectrum value", r"$\displaystyle\frac{\partial\varpi_g}{\partial S_{\mathrm{MU}}(\theta_g)}=\frac{\varpi_g(1-\varpi_g)}{s_{\mathrm{soft}}}$", "The quotient rule. All other weights shrink a little, because the sum stays one."),
        ("How the soft peak reacts", r"$\displaystyle\frac{\partial\tilde\theta_m}{\partial S_{\mathrm{MU}}(\theta_g)}=\frac{\varpi_g\,(\theta_g-\tilde\theta_m)}{s_{\mathrm{soft}}}$", "More power on the right side pulls the soft peak to the right. This is the slope that training needs."),
        ("What training does with it", r"$\mathcal L_{\mathrm{angle}}\ \to\ \tilde\theta_m\ \to\ S_{\mathrm{MU}}\ \to\ \mathbf E_n\ \to\ \mathbf R_z\ \to\ \mathbf C$", "The chain rule carries the slope back, step by step, to the network's weights.")],
        "x_soft", f"MUSIC's peak read softly, {TWO}. The slopes treat the softness as fixed.", c_soft_peak),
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
        ("Bayes' rule", r"$\displaystyle\Pr(\boldsymbol\theta\mid\mathbf X)\ \propto\ \Pr(\mathbf X\mid\boldsymbol\theta)\,\Pr(\boldsymbol\theta)$", "New belief: how well the angles fit the data, times what we believed before."),
        ("Minus the logarithm: a product becomes a sum", r"$-\ln\Pr(\boldsymbol\theta\mid\mathbf X)=-\ln\Pr(\mathbf X\mid\boldsymbol\theta)-\ln\Pr(\boldsymbol\theta)+\text{const}$", "The largest belief becomes the lowest price."),
        ("The data's part: the likelihood ({lik})", r"$-\ln\Pr(\mathbf X\mid\boldsymbol\theta)=NT\ln\operatorname{tr}[\mathbf P_A^{\perp}\hat{\mathbf R}]+\text{const}=C_{\mathrm{data}}(\boldsymbol\theta)+\text{const}$", "The power that the angles leave unexplained, with the best signals and noise power put in."),
        ("The network's part: one bell curve per source", r"$\displaystyle-\ln\Pr(\boldsymbol\theta)=\sum_m\frac{(\theta_m-\mu_m)^2}{2\sigma_m^2}+\text{const}=C_{\mathrm{net}}(\boldsymbol\theta)+\text{const}$", "The logarithm undoes the exponential. A sure angle has a steep price."),
        ("Add them", r"$C(\boldsymbol\theta)=\beta\,C_{\mathrm{data}}(\boldsymbol\theta)+C_{\mathrm{net}}(\boldsymbol\theta)$", "Bayes says β = 1. We tune it, because the network's belief already comes from the same data.")],
        "x_prices_dfm", f"Moving source 2 only, {TWO}, with β = 1.", c_bayes),
    "att_cost": D("Counting the work of attention", [
        ("One learned matrix, applied to one token", r"$d$ outputs, each a sum of $d$ products $\ \Rightarrow\ d^2$ multiply-adds", "A matrix with d rows and d columns, times a vector."),
        ("Four matrices, all tokens", r"$4\times L_{\mathrm t}\times d^2=4L_{\mathrm t}d^2$", "Questions, labels, contents, and one matrix that mixes the heads at the end."),
        ("All scores, then all averages", r"$L_{\mathrm t}\times L_{\mathrm t}\times d$ for the scores, the same for the averages: $\ 2L_{\mathrm t}^2d$", "Each token meets each token, and each meeting costs d multiply-adds."),
        ("With windows", r"$L_{\mathrm t}\times L_w\times d$ for each of the two: $\ 2L_{\mathrm t}L_w\,d$", "Each token meets only the tokens of its window. The square is gone.")],
        "x_who", "A drawing with 24 tokens: blue pairs are compared.", c_att_cost),
    "mvdr": D("Why these weights are the best", [
        ("Write any allowed beam as MVDR plus a rest", r"$\mathbf w=\mathbf w_{\mathrm{MV}}+\mathbf w_{\Delta},\qquad\mathbf w_{\Delta}^H\tilde{\mathbf a}(\theta)=0$", "Both beams pass the wanted angle with strength one. So the rest passes nothing of it."),
        ("Power of the sum", r"$P(\mathbf w)=P(\mathbf w_{\mathrm{MV}})+\mathbf w_{\Delta}^H\hat{\mathbf R}\,\mathbf w_{\Delta}+2\operatorname{Re}\big(\mathbf w_{\Delta}^H\hat{\mathbf R}\,\mathbf w_{\mathrm{MV}}\big)$", "Multiply out, as for (a + b) squared."),
        ("The mixed part is zero", r"$\displaystyle\mathbf w_{\Delta}^H\hat{\mathbf R}\,\mathbf w_{\mathrm{MV}}=\frac{\mathbf w_{\Delta}^H\,\hat{\mathbf R}\hat{\mathbf R}^{-1}\,\tilde{\mathbf a}(\theta)}{\tilde{\mathbf a}(\theta)^H\hat{\mathbf R}^{-1}\tilde{\mathbf a}(\theta)}=\frac{\mathbf w_{\Delta}^H\tilde{\mathbf a}(\theta)}{\tilde{\mathbf a}(\theta)^H\hat{\mathbf R}^{-1}\tilde{\mathbf a}(\theta)}=0$", "Matrix and inverse cancel. Then use the first line."),
        ("Any other beam is louder", r"$P(\mathbf w)=P(\mathbf w_{\mathrm{MV}})+\mathbf w_{\Delta}^H\hat{\mathbf R}\,\mathbf w_{\Delta}\ \ge\ P(\mathbf w_{\mathrm{MV}})$", "The last part is a power, so it is never negative. MVDR gives the least power.")],
        "x_mvdr", f"Two beams aimed at 0°, {TWO}.", c_mvdr),
    "reach": D("How far one token can see", [
        ("One window", r"$L_w\,w_{\mathrm{tok}}=8\times0.5^\circ=4^\circ$", "Eight tokens of half a degree each."),
        ("Then a shifted window", r"$R_{\mathrm{see}}=2L_w\,w_{\mathrm{tok}}=8^\circ$", "The tokens at the window's end already know their neighbours beyond the border. The view doubles."),
        ("After a merge, a token is twice as wide", r"$w_{\mathrm{tok}}\leftarrow2\,w_{\mathrm{tok}}\ \Rightarrow\ R_{\mathrm{see}}\leftarrow R_{\mathrm{see}}+2L_w\,w_{\mathrm{tok}}$", "The next stage adds the same two windows, but they cover twice the angle."),
        ("Three stages", r"$8^\circ\ \to\ 8^\circ+16^\circ=24^\circ\ \to\ 24^\circ+32^\circ=56^\circ$", "The view grows fast, while a window always holds eight tokens.")],
        "x_tree", "A drawing: two tokens become one, twice.", c_reach),
    "bce": D("The loss for yes or no", [
        ("Probability of the right answer", r"$\mathrm{pres}(\bar\theta)\ $ if a source is there, $\qquad1-\mathrm{pres}(\bar\theta)\ $ if not", "The token states how likely a source is. We ask how much it believed in the truth."),
        ("Both cases in one formula", r"$\mathrm{pres}(\bar\theta)^{\,\mathrm{tgt}(\bar\theta)}\,\big(1-\mathrm{pres}(\bar\theta)\big)^{1-\mathrm{tgt}(\bar\theta)}$", "The target is one or zero. A power of zero gives one, so only the right factor stays."),
        ("Minus the logarithm turns it into a loss", r"$-\mathrm{tgt}(\bar\theta)\ln\mathrm{pres}(\bar\theta)-\big(1-\mathrm{tgt}(\bar\theta)\big)\ln\big(1-\mathrm{pres}(\bar\theta)\big)$", "It says how surprised the token is by the truth."),
        ("Add all tokens", r"$\displaystyle\mathcal L_{\mathrm{BCE}}=-\sum_{\bar\theta}\big[\cdots\big]$", "The tokens answer independently, so their probabilities multiply and their logarithms add.")],
        "x_bce", "The loss of one token (the formula).", c_bce),
}
