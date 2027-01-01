"""The student decks' own pictures (Task 78, 2026-12-27): a second picture for every step slide, and the row of real-run
pictures under every block diagram.

The user (2026-12-27): "you should draw block diagram and explain each block"; "also add more drawings of examples so it
will be more clear".

x_*    one picture per step slide or derivation. DRAWN names the ones that are drawings, not data; their captions say so.
bd_*   the block diagrams' rows: panel i belongs to block i (student_blocks.BLOCKS), all from the deck's scenes.
Everything goes through interview_primer._save, so the texts are sanitized and enter the slides' legends.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, Polygon
import interview_primer as PR
import build_interview_deck as IV
import build_algo_deck as A
import eval_150 as E

PAL, MK, GRAY, INK = PR.PAL, PR.MK, PR.GRAY, PR.INK
W, H = 4.3, 2.05                                     # a picture of the right column, as drawn [in]
ROW_W, ROW_H = 12.5, 2.05                            # the row under a block diagram [in]
SMALL = 8                                            # type size of labels inside a drawing [pt]
FLOOR = -30.0                                        # dB axes of the new plots
rad = np.deg2rad
Q = IV.SP / IV.WL                                    # antenna spacing in wavelengths
ideal = lambda t, n=5: np.exp(2j * np.pi * Q * np.sin(rad(t)) * np.arange(n))
unit = lambda v: v / np.linalg.norm(v)
dg = lambda v: rf"${v:.1f}^\circ$"
db = lambda v: np.maximum(10 * np.log10(np.maximum(np.asarray(v, float) / np.max(v), 1e-30)), FLOOR)


def ax1(h=H, w=W):
    return plt.subplots(figsize=(w, h))


def arrow(ax, p, q, col=INK, lw=1.8, style="-|>", **kw):
    ax.annotate("", xy=q, xytext=p, annotation_clip=False, arrowprops=dict(arrowstyle=style, color=col, lw=lw, shrinkA=0, shrinkB=0, **kw))


def box(ax, x, y, w, h, s, col, fs=SMALL, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fill, ec=col, lw=1.4))
    ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=fs)


def blank(ax, x, y):
    ax.set_xlim(*x); ax.set_ylim(*y); ax.axis("off")


def fit_share(ang):
    """Share of the two-path scene's power that these angles explain [%]."""
    x = PR.D["x2"]
    A = np.stack([E.steer(t) for t in ang], 1)
    R = x @ x.conj().T / x.shape[1]
    return 100 * np.trace(A @ np.linalg.pinv(A) @ R).real / np.trace(R).real


def ap_log():
    """The alternating projection's own updates on the two-path scene, with the curve that each one read."""
    log = []
    est = E.ml_ap_doa(PR.D["x2"], 2, log=log)
    assert np.allclose(np.sort(est), np.sort(PR.D["mlap"]["est"]))
    return log


# ================================================================ basics
def x_path():
    n = np.arange(1, 6)
    fig, ax = ax1()
    for i, t in enumerate((0, 20, 50)):
        ax.plot(n, (n - 1) * Q * np.sin(rad(t)), "-" + MK[i], color=PAL[i], ms=6, lw=1.4, label=rf"$\theta={t}^\circ$")
    ax.set_xticks(n); ax.set_xlabel(r"antenna $n$"); ax.set_ylabel("shorter path\n[wavelengths]"); ax.legend(loc="upper left")
    PR._save(fig, "x_path")


def x_turn():
    fig, ax = ax1()
    a, b = rad(25), rad(95)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color=GRAY, lw=0.7, ls=":")
    arrow(ax, (0, 0), (np.cos(a), np.sin(a)), PAL[0], 2.4); arrow(ax, (0, 0), (np.cos(b), np.sin(b)), PAL[1], 2.4)
    s = np.linspace(a, b, 30)
    ax.plot(0.45 * np.cos(s), 0.45 * np.sin(s), color=INK, lw=1.2)
    ax.text(0.33, 0.52, r"$\omega$", fontsize=11)
    ax.text(1.03, 0.45, r"$\alpha_t$: before the delay", color=PAL[0], fontsize=9, va="center")
    ax.text(0.02, 1.13, r"$z_t$: after it, same length", color=PAL[1], fontsize=9, ha="left", va="center")
    ax.plot([-1.15, 1.15], [0, 0], color=GRAY, lw=0.6); ax.plot([0, 0], [-0.3, 1.1], color=GRAY, lw=0.6)
    ax.set_aspect("equal"); blank(ax, (-1.2, 2.5), (-0.35, 1.25))
    PR._save(fig, "x_turn")


def x_wave():
    t = np.linspace(0, 2, 300)
    fig, ax = ax1()
    for n in range(3):
        w = 2 * np.pi * Q * np.sin(rad(20)) * n
        ax.plot(t, np.cos(2 * np.pi * t + w) - 2.4 * n, color=PAL[n], lw=1.6)
        c = 1 - w / (2 * np.pi)
        ax.plot(c, 1 - 2.4 * n, MK[n], color=PAL[n], ms=7)
        ax.text(2.04, -2.4 * n, f"antenna {n + 1}", color=PAL[n], fontsize=9, va="center")
    ax.axvline(1, color=GRAY, ls=":", lw=1)
    ax.set_yticks([]); ax.set_xlim(0, 2.65); ax.set_xticks([0, 0.5, 1, 1.5, 2]); ax.set_ylim(-6.2, 1.5)
    ax.set_xlabel("time [periods of the wave]")
    PR._save(fig, "x_wave")


def x_outer():
    m = PR.DD["model"]
    S = m["gain"] * m["S"]
    parts = [(m["A"], r"$\mathbf A$", 2), (S, r"$\boldsymbol\alpha_t$ in columns", 8), (m["x"] - m["A"] @ S, r"$\boldsymbol\varepsilon_t$", 8), (m["x"], r"$\mathbf X$", 8)]
    fig, ax = plt.subplots(1, 4, figsize=(W, 1.55), gridspec_kw=dict(width_ratios=[2.6, 8, 8, 8]))
    v = np.abs(m["x"].real).max()
    for a, (M, t, _) in zip(ax, parts):
        a.imshow(M.real, cmap="RdBu_r", aspect="auto", vmin=-(1.3 if M is m["A"] else v), vmax=1.3 if M is m["A"] else v)
        a.set_title(t, fontsize=9); a.set_xticks([]); a.set_yticks([])
    for a, s in zip(ax, (r"$\times$", "$+$", "$=$")):
        a.text(1.23 if a is ax[0] else 1.07, 0.5, s, transform=a.transAxes, ha="center", va="center", fontsize=11)
    PR._save(fig, "x_outer")


def x_db():
    r = np.logspace(-1, 3, 60)
    fig, ax = ax1()
    ax.semilogx(r, 10 * np.log10(r), color=PAL[0], lw=1.6)
    for i, (v, s) in enumerate(((0.5, "one half: $-3$ dB"), (1, "equal: 0 dB"), (10, "ten times: 10 dB"), (100, "hundred times: 20 dB"))):
        ax.plot(v, 10 * np.log10(v), MK[i], color=PAL[1], ms=7)
        ax.text(v * 1.4, 10 * np.log10(v) - 1.5, s, fontsize=8, va="top")
    ax.set_xlim(0.1, 2e4); ax.set_ylim(-12, 31); ax.set_xlabel("ratio of two powers"); ax.set_ylabel("in decibels [dB]")
    PR._save(fig, "x_db")


def x_covph():
    R, t = PR.D["ml"]["R1"], PR.D["gt1"][0]
    a = E.steer(t)
    n = np.arange(2, 6)
    fig, ax = ax1()
    ax.plot(n, [np.degrees(np.angle(a[i - 1] * np.conj(a[0]))) for i in n], MK[1], mfc="white", mec=PAL[1], mew=2, ms=12, label="the fingerprint's phase")
    ax.plot(n, [np.degrees(np.angle(R[i - 1, 0])) for i in n], MK[0], color=PAL[0], ms=6, label=r"measured: phase in $\hat{\mathbf R}$")
    ax.set_xticks(n); ax.set_xlim(1.6, 5.4); ax.set_ylim(-200, 480); ax.set_yticks([-180, 0, 180])
    ax.set_xlabel(r"antenna $n$, compared with antenna 1"); ax.set_ylabel("phase [deg]"); ax.legend(loc="upper left")
    PR._save(fig, "x_covph")


def _ls_parts():
    x, a = PR.D["x2"][:, 0], PR.DD["model"]["A"][:, 0]
    p = a * np.vdot(a, x) / np.vdot(a, a).real
    return np.linalg.norm(p) / np.linalg.norm(x), np.linalg.norm(x - p) / np.linalg.norm(x)


def x_ls():
    c, s = _ls_parts()
    fig, ax = ax1()
    arrow(ax, (0, 0), (1.18, 0), PAL[0]); arrow(ax, (0, 0), (c, s), INK, 2.2); arrow(ax, (0, 0), (c, 0), PAL[2], 2.6); arrow(ax, (c, 0), (c, s), PAL[1], 2.2)
    ax.plot([c - .05, c - .05, c], [0, .05, .05], color=GRAY, lw=1)
    ax.text(c * .45, s * .62, r"snapshot $\mathbf x_t$", fontsize=9, ha="right")
    ax.text(c * .5, -.03, r"explained: $\mathbf P_A\mathbf x_t$", color=PAL[2], fontsize=9, ha="center", va="top")
    ax.text(c + .03, s * .55, "leftover:\n" + r"$\mathbf P_A^{\perp}\mathbf x_t$", color=PAL[1], fontsize=9, va="center")
    ax.text(1.2, 0, r"$\mathbf a(\theta)$", color=PAL[0], fontsize=9, va="center")
    ax.set_aspect("equal"); blank(ax, (-.05, 1.5), (-.17, s + .06))
    PR._save(fig, "x_ls")


def _best_signal(ang):
    """First snapshot of the one-source scene, one angle: |x|^2, |a|^2, Y, the leftover of any signal, the antennas' guesses."""
    x, a = PR.D["x1"][:, 0], E.steer(ang)
    return np.vdot(x, x).real, np.vdot(a, a).real, np.vdot(a, x), lambda v: float(np.sum(np.abs(x - a * v) ** 2)), x / a


def x_lsparts():
    p, g, Y, J, _ = _best_signal(PR.D["gt1"][0])
    y = abs(Y)
    v = np.linspace(0, 2 * y / g, 41)
    e = np.array([J(q * Y / y) for q in v])
    assert np.allclose(e, p - 2 * v * y + g * v ** 2)
    fig, ax = ax1()
    for q, col, m, t in ((g * v ** 2, PAL[2], "s", r"$\lVert\mathbf a\rVert^2|\alpha_t|^2$"), (p + 0 * v, GRAY, "^", r"$\lVert\mathbf x_t\rVert^2$"),
                         (-2 * v * y, PAL[1], "v", r"$-\alpha_t\overline{Y_t}-\overline{\alpha_t}Y_t$"), (e, PAL[0], "o", r"their sum: $J_t$")):
        ax.plot(v, q, color=col, marker=m, markevery=5, ms=4, lw=2.2 if m == "o" else 1.3, label=t)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_ylim(-1250, 2300); ax.set_yticks([-1000, 0, 1000]); ax.set_xlabel(r"size of the signal, $|\alpha_t|$"); ax.set_ylabel("power"); ax.legend(loc="upper center", ncol=2)
    PR._save(fig, "x_lsparts")


def x_bestsig():
    """The leftover while the signal's phase turns (at the best size) and while its size changes (at the best phase)."""
    p, g, Y, J, _ = _best_signal(PR.D["gt1"][0])
    al = Y / g
    f, v = np.linspace(-180, 180, 73), np.linspace(0, 2 * abs(al), 41)
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.95))
    for a, q, e, b, s in ((ax[0], f, [J(al * np.exp(1j * rad(t))) for t in f], 0, r"phase: $\phi_\alpha-\phi_Y$ [deg]"), (ax[1], v, [J(t * al / abs(al)) for t in v], abs(al), r"size: $|\alpha_t|$")):
        a.plot(q, e, "-o", color=PAL[0], ms=3.5, lw=1.5, markevery=6 if b == 0 else 5)
        a.plot([b], [J(al)], "D", color=PAL[1], ms=8, label="the best")
        a.set_ylim(-0.06 * max(e), 1.38 * max(e)); a.set_xlabel(s); a.legend(loc="upper center")
    ax[0].set_xticks([-180, 0, 180]); ax[0].set_ylabel(r"leftover $J_t$")
    fig.tight_layout(w_pad=0.8)
    PR._save(fig, "x_bestsig")


def x_guesses():
    """Each antenna's own guess of the signal, and their weighted average, at the true angle and at a wrong one."""
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.15))
    for a, t, s in zip(ax, (PR.D["gt1"][0], 20.0), ("true angle", "guess")):
        p, g, Y, J, q = _best_signal(t)
        al = Y / g
        for z in q:
            a.plot([0, z.real], [0, z.imag], color=PAL[0], lw=1)
        a.plot(q.real, q.imag, "o", color=PAL[0], ms=5, mfc="none", mew=1.4, label="antennas")
        a.plot([0, al.real], [0, al.imag], color=PAL[1], lw=2)
        a.plot([al.real], [al.imag], "D", color=PAL[1], ms=7, label="average")
        a.plot([0], [0], "+", color=INK, ms=7)
        a.set_title(rf"{s} ${t:.1f}^\circ$: left over ${100 * J(al) / p:.1f}\,\%$", fontsize=8.5)
        a.set_aspect("equal"); a.set_xlim(-12, 12); a.set_ylim(-13, 8); a.set_xticks([-10, 0, 10]); a.set_yticks([-10, 0]); a.set_xlabel("real part")
    ax[0].set_ylabel("imaginary part"); ax[0].legend(loc="upper center", ncol=2, fontsize=7.5, columnspacing=0.8, handletextpad=0.3)
    fig.tight_layout(w_pad=0.6)
    PR._save(fig, "x_guesses")


def x_bell():
    m = PR.DD["model"]
    z = np.abs(m["noise"]).ravel()
    eta = np.mean(z ** 2)
    r = np.linspace(0, 2.8, 100)
    fig, ax = ax1()
    b = np.arange(0, 2.9, 0.4)
    ax.hist(z / np.sqrt(eta), bins=b, color=PAL[0], edgecolor=INK, hatch="//", alpha=0.85, label=f"the scene's {z.size} noise values")
    ax.plot(r, z.size * 0.4 * 2 * r * np.exp(-r ** 2), color=PAL[1], lw=2, marker=MK[1], markevery=12, ms=5, label="what the formula predicts")
    ax.set_ylim(0, 24); ax.set_xlabel("size of the noise, 1 = its RMS value"); ax.set_ylabel("how many"); ax.legend(loc="upper right")
    PR._save(fig, "x_bell")


def x_surprise():
    r = np.linspace(0, 3, 61)
    fig, ax = ax1()
    ax.plot(r, r ** 2 + np.log(np.pi), color=PAL[0], lw=1.8, marker=MK[0], markevery=10, ms=5)
    for i, (v, s) in enumerate(((0.5, "common, little surprise"), (2.6, "rare, a big surprise"))):
        ax.plot(v, v ** 2 + np.log(np.pi), MK[3], color=PAL[1], ms=9)
        ax.annotate(s, (v, v ** 2 + np.log(np.pi)), xytext=(0.35, 3.6) if i == 0 else (0.75, 7.6), fontsize=8.5, arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.set_xlabel("size of one noise value, 1 = its RMS value"); ax.set_ylabel(r"$-\ln\Pr(\varepsilon_{n,t})$")
    PR._save(fig, "x_surprise")


def noise_ml():
    """Best angle of the one-source scene: (N, T, leftover power Q there)."""
    m, x = PR.D["ml"], PR.D["x1"]
    return (*x.shape, float(np.min(m["res"])))


def x_noiseml():
    N, T, q = noise_ml()
    e = np.linspace(0.25, 4, 120) * q / N
    u = N * T * np.log(np.pi * e) + T * q / e
    fig, ax = ax1()
    ax.plot(e / (q / N), u - u.min(), color=PAL[0], lw=1.8, marker=MK[0], markevery=15, ms=5)
    ax.plot(1, 0, "D", color=PAL[1], ms=9, label=r"lowest at $\hat\eta=Q/N$")
    ax.set_xlabel(r"noise power tried, as a multiple of $Q/N$"); ax.set_ylabel("surprise above\nits least value"); ax.legend(loc="upper center")
    PR._save(fig, "x_noiseml")


def x_echo():
    """Where an echo comes from (a drawing)."""
    fig, ax = ax1()
    ax.add_patch(Rectangle((0, 1.62), 4, 0.16, fc="#d8dce2", ec=GRAY, hatch="///"))
    ax.text(3.95, 1.86, "a wall", fontsize=8.5, ha="right", va="bottom", color=GRAY)
    s, r = np.array([0.35, 0.95]), np.array([3.4, 0.25])
    m = np.array([1.75, 1.62])
    ax.plot(*s, "*", color=INK, ms=14); ax.text(0.35, 0.62, "source", fontsize=8.5, ha="center")
    arrow(ax, s + [.12, -.03], r + [-.12, .06], PAL[0], 2); arrow(ax, s + [.1, .06], m, PAL[1], 2); arrow(ax, m, r + [-.02, .16], PAL[1], 2)
    ax.text(1.5, 0.48, "path 1: direct", color=PAL[0], fontsize=9, ha="center"); ax.text(2.75, 1.22, "path 2: the echo", color=PAL[1], fontsize=9, ha="left")
    for i in range(5):
        ax.plot(3.08 + 0.17 * i, 0.12, "^", color=INK, ms=6)
    ax.text(3.42, -0.14, "antennas", fontsize=8.5, ha="center")
    blank(ax, (0, 4.3), (-0.2, 2.1))
    PR._save(fig, "x_echo")


def x_neuron(q):
    fig, ax = ax1()
    ax.plot(q["ph"], np.sin(q["th"]), ".", color=PAL[0], ms=4, label="one example")
    v = np.array([-1.0, 1.0]) * np.abs(q["ph"]).max()
    ax.plot(v, q["w1"] * v + q["w0"], color=PAL[1], lw=2, marker=MK[1], ms=6, label="the trained neuron")
    ax.set_xlabel(r"input: phase step $\phi_b$ [rad]"); ax.set_ylabel(r"$\sin\theta_b$"); ax.legend(loc="upper left")
    PR._save(fig, "x_neuron")


def x_fine():
    g = PR.DD["gospa"]
    c = g["c"]
    fig, ax = ax1()
    for i, k in enumerate(("Lite", "MUSIC raw")):
        z = g["sets"][k]
        e = np.sort(z["D"][z["rows"], z["cols"]])
        left = 0
        for j, v in enumerate(e):
            ax.barh(1 - i, v, left=left, color=PAL[j], edgecolor=INK, hatch=("//", "..")[j], label=("squared error, one source", "squared error, the other")[j] if i == 0 else None)
            left += v
        if z["miss"]:
            ax.barh(1 - i, c * c / 2, left=left, color=PAL[1], edgecolor=INK, hatch="xx", label="fine for the miss")
            left += c * c / 2
        ax.text(left + 1.5, 1 - i, rf"root: ${np.sqrt(left):.1f}^\circ$", va="center", fontsize=9)
    ax.set_yticks([1, 0]); ax.set_yticklabels(["finds\nboth", "finds\none"]); ax.set_xlim(0, 92); ax.set_ylim(-0.6, 2.35)
    ax.set_xlabel("what goes under the root [squared degrees]"); ax.legend(loc="upper right", fontsize=7.5)
    PR._save(fig, "x_fine")


def x_map():
    m = IV.S.MAP_BUDGET_DEG
    e = np.array([0, m, 1.6 * m])
    fig, ax = ax1()
    ax.plot(e, 100 * np.maximum(1 - e / m, 0), "-o", color=PAL[0], lw=2, ms=6)
    ax.plot(m / 2, 50, "D", color=PAL[1], ms=8); ax.text(m / 2 * 1.08, 53, "halfway: half the points", fontsize=8.5)
    ax.set_ylim(0, 108); ax.set_xlabel("error of one source [deg]"); ax.set_ylabel(r"its points [\%]")
    PR._save(fig, "x_map")


def x_rms():
    """RMS against the mean: one large error counts more (example numbers)."""
    e = [1, 1, 1, 5]
    fig, ax = ax1()
    ax.bar(range(1, 5), e, color=PAL[0], edgecolor=INK, hatch="//", width=0.6)
    ax.axhline(np.mean(e), color=PAL[2], ls="--", lw=1.6); ax.text(0.45, np.mean(e) - .1, f"plain mean: {np.mean(e):.1f}", color=PAL[2], fontsize=9, va="top")
    r = np.sqrt(np.mean(np.square(e)))
    ax.axhline(r, color=PAL[1], lw=1.8); ax.text(0.45, r + 0.1, f"RMS: {r:.1f}", color=PAL[1], fontsize=9, va="bottom")
    ax.set_xticks(range(1, 5)); ax.set_xlim(0.4, 4.6); ax.set_ylim(0, 5.6); ax.set_xlabel("source found"); ax.set_ylabel("error [deg]")
    PR._save(fig, "x_rms")


# ================================================================ beamscan, joint ML
def _chain(ax, t, i, x):
    """The five antennas' numbers after undoing the phases of angle t, one arrow after the other."""
    v = np.conj(E.steer(t)) * x
    v = v * np.exp(-1j * np.angle(v[0])) / np.linalg.norm(x)
    p = np.r_[0, np.cumsum(v)]
    for a, b in zip(p[:-1], p[1:]):
        arrow(ax, (a.real, a.imag), (b.real, b.imag), PAL[i], 1.8)
    ax.plot([0, p[-1].real], [0, p[-1].imag], ls="--", color=GRAY, lw=1.2)
    ax.plot(p.real, p.imag, alpha=0)                     # arrows do not set the limits
    return p


def x_align():
    x, t = PR.D["x1"][:, 0], PR.D["ml"]["est1"][0]
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.9), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for a, (v, s, i) in zip(ax, ((t, "aimed at the source", 0), (t - 40, r"aimed $40^\circ$ away", 1))):
        p = _chain(a, v, i, x)
        a.set_title(f"{s}\nsum: {abs(p[-1]):.1f}", fontsize=9); a.set_aspect("equal"); a.margins(0.14); a.axis("off")
    PR._save(fig, "x_align")


def one_source_fit():
    """Every grid angle on the one-source scene: (angles, scaled fingerprints, leftover J_min, best-fitting noise power)."""
    x, az = PR.D["x1"], PR.D["ml"]["az"]
    Ad = np.stack([unit(E.steer(t)) for t in az], 1)
    J = np.sum(np.abs(x) ** 2) - np.sum(np.abs(Ad.conj().T @ x) ** 2, 1)
    return az, Ad, J, J.min() / x.size


def x_post():
    """The probability of every grid angle: flat prior, best signals, best-fitting noise power."""
    az, _, J, eta = one_source_fit()
    p = np.exp(-(J - J.min()) / eta)
    p *= 100 / p.sum()
    k = int(np.argmax(p))
    assert az[k] == PR.D["ml"]["est1"][0]
    fig, ax = ax1()
    ax.fill_between(az, 0, p, color=PAL[0], alpha=0.25, lw=0)
    ax.plot(az, p, color=PAL[0], lw=1.6)
    ax.plot([az[k]], [p[k]], "D", color=PAL[1], ms=8, label=rf"most probable: ${az[k]:.1f}^\circ$")
    ax.axvline(PR.D["gt1"][0], color=GRAY, ls="--", lw=1.2, label="the truth")
    ax.set_xlim(az[k] - 4, az[k] + 4); ax.set_ylim(0, 1.45 * p[k]); ax.set_xlabel(r"angle $\theta$ [deg]"); ax.set_ylabel(r"probability [\%]")
    ax.legend(loc="upper center", ncol=2)
    PR._save(fig, "x_post")


def x_bellfit():
    """What the best angle leaves over: the shares of its values, and the bell curve of Gaussian noise of that power."""
    x = PR.D["x1"]
    az, Ad, J, eta = one_source_fit()
    a = Ad[:, int(np.argmin(J))]
    r = x - np.outer(a, a.conj() @ x)
    v = np.concatenate([r.real.ravel(), r.imag.ravel()])
    u = np.linspace(-3, 3, 121)
    fig, ax = ax1()
    ax.hist(v, bins=np.arange(-3, 3.1, .5), density=True, color=PAL[0], alpha=.45, edgecolor=INK, hatch="//", label="what the best angle leaves")
    ax.plot(u, np.exp(-u ** 2 / eta) / np.sqrt(np.pi * eta), color=PAL[1], lw=1.8, marker=MK[1], markevery=15, ms=5, label="bell curve of noise")
    ax.set_ylim(0, 1.7 * max(np.histogram(v, np.arange(-3, 3.1, .5), density=True)[0].max(), 1 / np.sqrt(np.pi * eta)))
    ax.set_xlabel("real or imaginary part of one value"); ax.set_ylabel("how often"); ax.legend(loc="upper center", ncol=2, fontsize=8)
    PR._save(fig, "x_bellfit")


def x_mirror():
    """The logarithm of the likelihood and the least-squares cost, both divided by the noise power and set to zero at the best angle."""
    az, _, J, eta = one_source_fit()
    k, c = int(np.argmin(J)), (J - J.min()) / eta
    fig, ax = ax1()
    ax.plot(az, c, color=PAL[1], lw=1.6, marker=MK[1], markevery=170, ms=5, label=r"$+J/\eta$: look for the lowest point")
    ax.plot(az, -c, color=PAL[0], lw=1.6, marker=MK[0], markevery=170, ms=5, label=r"$-J/\eta$: look for the highest point")
    ax.plot([az[k]], [0], "D", color=INK, ms=7)
    ax.axvline(az[k], color=INK, ls=":", lw=1.2)
    ax.set_xlim(-85, 85); ax.set_ylim(-1.1 * c.max(), 2.3 * c.max()); ax.set_xlabel(r"angle $\theta$ [deg]"); ax.set_ylabel("against the best"); ax.legend(loc="upper center", ncol=1, fontsize=8)
    PR._save(fig, "x_mirror")


def x_leftover():
    """What the best angle and a wrong one leave over, entry by entry, against the size of the noise."""
    x = PR.D["x1"]
    az, Ad, J, eta = one_source_fit()
    left = lambda k: (x - np.outer(Ad[:, k], Ad[:, k].conj() @ x)).ravel()
    k, w = int(np.argmin(J)), int(np.argmin(np.abs(az - 20)))
    a, b = left(k), left(w)
    assert np.isclose(np.mean(np.abs(a) ** 2), eta) and np.sum(np.abs(b) ** 2) > 10 * np.sum(np.abs(a) ** 2)
    fig, ax = ax1()
    ax.plot(b.real, b.imag, "s", color=PAL[1], ms=5, mfc="none", mew=1.3, label=rf"guess ${az[w]:.0f}^\circ$")
    ax.plot(a.real, a.imag, "o", color=PAL[0], ms=2.5, label=rf"best angle ${az[k]:.1f}^\circ$")
    ax.add_patch(Circle((0, 0), 2 * np.sqrt(eta), fc="none", ec=INK, ls="--", lw=1.6, zorder=5))
    r = 1.1 * np.abs(b).max()
    ax.set_aspect("equal"); ax.set_ylim(-r, r); ax.set_xlim(-r, 3.4 * r); ax.set_xticks([-10, 0, 10]); ax.set_xlabel("real part"); ax.set_ylabel("imaginary part")
    ax.legend(loc="upper right"); ax.text(1.25 * r, -.75 * r, "dashed: twice the\nsize of the noise", fontsize=8.5, va="center")
    PR._save(fig, "x_leftover")


def x_minmax():
    """Beam power and leftover against the angle: the two shares of the received power."""
    az, _, J, _ = one_source_fit()
    tot = np.sum(np.abs(PR.D["x1"]) ** 2)
    k = int(np.argmin(J))
    fig, ax = ax1()
    ax.plot(az, 100 * (1 - J / tot), color=PAL[0], lw=1.6, marker=MK[0], markevery=170, ms=5, label=r"beam power $T\,P_{\mathrm b}(\theta)$")
    ax.plot(az, 100 * J / tot, color=PAL[1], lw=1.6, marker=MK[1], markevery=170, ms=5, label=r"leftover $J_{\min}(\theta)$")
    ax.axvline(az[k], color=INK, ls=":", lw=1.4)
    ax.text(-40, 50, "highest and lowest\nat the same angle", ha="center", va="center", fontsize=8.5)
    ax.set_xlim(-85, 85); ax.set_ylim(0, 150); ax.set_yticks([0, 50, 100]); ax.set_xlabel(r"angle $\theta$ [deg]"); ax.set_ylabel(r"share of the power [\%]"); ax.legend(loc="upper center", ncol=2)
    PR._save(fig, "x_minmax")


def x_share():
    m = PR.D["ml"]
    t = [-30.0, 20.0, m["est1"][0]]
    s = [100 * m["T"] ** 2 * m["s1"][np.argmin(abs(m["az"] - v))] / m["trR"] for v in t]
    fig, ax = ax1()
    ax.bar(range(3), s, color=PAL[0], edgecolor=INK, hatch="//", width=0.55, label="explained by the beam")
    ax.bar(range(3), [100 - v for v in s], bottom=s, color=PAL[1], edgecolor=INK, hatch="..", width=0.55, label="left over")
    for i, v in enumerate(s):
        ax.text(i, v / 2 if v > 25 else v + 6, rf"{v:.0f}\,\%", ha="center", va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_xticks(range(3)); ax.set_xticklabels([rf"guess ${v:.0f}^\circ$" for v in t[:2]] + [rf"best: ${t[2]:.1f}^\circ$"])
    ax.set_ylim(0, 150); ax.set_yticks([0, 50, 100]); ax.set_ylabel(r"share of the power [\%]"); ax.legend(loc="upper center", ncol=2)
    PR._save(fig, "x_share")


def x_aper():
    t = np.linspace(-80, 80, 641)
    fig, ax = ax1()
    for i, n in enumerate((3, 5, 10)):
        p = [abs(np.vdot(ideal(v, n), ideal(0, n))) ** 2 / n ** 2 for v in t]
        ax.plot(t, p, color=PAL[i], lw=1.6, marker=MK[i], markevery=40, ms=5, label=f"{n} antennas")
    ax.set_xlim(-80, 80); ax.set_ylim(0, 1.05); ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel("likeness to $0^\\circ$"); ax.legend(loc="upper right")
    PR._save(fig, "x_aper")


def _plane(ax, name):
    """A plane seen from the side, in oblique view (a drawing)."""
    ax.add_patch(Polygon([(0, 0), (2.6, 0), (3.5, 0.8), (0.9, 0.8)], closed=True, fc="#e8f1fc", ec=PAL[0], lw=1))
    ax.text(3.48, 0.86, name, fontsize=8.5, color=PAL[0], ha="right", va="bottom")
    o = np.array([0.95, 0.3])
    arrow(ax, o, o + [1.3, -0.12], PAL[0]); arrow(ax, o, o + [0.72, 0.38], PAL[0])
    ax.text(*(o + [1.33, -0.14]), r"$\mathbf a(\theta_1)$", fontsize=9, va="center"); ax.text(*(o + [0.62, 0.36]), r"$\mathbf a(\theta_2)$", fontsize=9, ha="right", va="center")
    return o


def x_plane():
    fig, ax = ax1()
    o = _plane(ax, "all mixes of the two fingerprints")
    s, x = o + [1.5, 0.2], o + [1.5, 1.35]
    arrow(ax, o, x, INK, 2.2); arrow(ax, o, s, PAL[2], 2.2); arrow(ax, s, x, PAL[1], 2)
    ax.text(*(x + [-.75, -.35]), r"snapshot $\mathbf x_t$", fontsize=9, ha="right"); ax.text(*(s + [.08, .85]), "leftover:\nat right angles", color=PAL[1], fontsize=8.5, va="center")
    ax.text(*(s + [.05, 0]), r"$\mathbf P_A\mathbf x_t$", color=PAL[2], fontsize=9, va="center")
    ax.set_aspect("equal"); blank(ax, (-0.1, 4.1), (-0.05, 1.75))
    PR._save(fig, "x_plane")


def x_pairs():
    g = np.arange(-70, 71, 10)
    a, b = np.meshgrid(g, g)
    ok = b > a
    fig, ax = ax1()
    ax.plot(a[ok], b[ok], "o", color=PAL[0], ms=3.5, label="a pair to try"); ax.plot(a[a == b], b[a == b], "x", color=PAL[1], ms=5, label="same angle twice: skipped")
    ax.plot(a[b < a], b[b < a], ".", color="#c5cad2", ms=3, label="the same pairs again")
    ax.set_xlabel(r"$\theta_1$ [deg]"); ax.set_ylabel(r"$\theta_2$ [deg]"); ax.set_aspect("equal"); ax.set_xticks([-70, 0, 70]); ax.set_yticks([-70, 0, 70])
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    PR._save(fig, "x_pairs")


# ================================================================ alternating projection, refine
def angle_parts():
    """Length shares of source 2's fingerprint: along source 1's, and the new part (two-path scene, first two adds)."""
    z = ap_log()
    a, b = unit(E.steer(z[0]["to"])), unit(E.steer(z[1]["to"]))
    c = abs(np.vdot(a, b))
    return c, np.sqrt(1 - c * c)


def x_geo():
    c, s = angle_parts()
    fig, ax = ax1()
    arrow(ax, (0, 0), (1.12, 0), PAL[0], 2.2); arrow(ax, (0, 0), (c, s), INK, 2.2); arrow(ax, (c, 0), (c, s), PAL[1], 2.2); arrow(ax, (0, 0), (c, 0), GRAY, 1.4)
    ax.plot([c - .05, c - .05, c], [0, .05, .05], color=GRAY, lw=1)
    ax.text(1.13, -0.02, "the other source's\nfingerprint", color=PAL[0], fontsize=8.5, va="center"); ax.text(c * .42, s * .62, r"$\mathbf a(\theta)$", fontsize=11, ha="right")
    ax.text(c + .03, s * .5, r"$\mathbf a^{\perp}(\theta)$: the new part", color=PAL[1], fontsize=9.5, va="center")
    ax.text(c * .5, -.09, "already covered", color=GRAY, fontsize=8.5, ha="center", va="center")
    ax.set_aspect("equal"); blank(ax, (-.03, 1.66), (-.16, s + .08))
    PR._save(fig, "x_geo")


def _upd(ax, r, tr, title="", small=False, old=True):
    """One update of the alternating search: the curve it reads, the removed source, the old and the new angle."""
    c, G = PAL[r["k"]], E.MG
    y = 100 * r["f"] / tr
    j = np.argmin(abs(G - r["to"]))
    ax.plot(G, PR.DDM.drawn(y), color=c, lw=1.7, marker=MK[r["k"]], markevery=90, ms=4)
    if old != "only":
        ax.plot(r["to"], y[j], "v", ms=9, color=c, mec="k", zorder=5)
    if r["frm"] is not None and old:
        if old == "only":
            i = np.argmin(abs(G - r["frm"])); ax.plot(r["frm"], y[i], "o", ms=8, mfc="white", mec="k", zorder=5)
        else:
            ax.annotate("", (r["to"], y[j] * 1.14), (r["frm"], y[j] * 1.14), arrowprops=dict(arrowstyle="->", lw=1.6, color="k"))
    for o in r["others"]:
        ax.axvline(o, color=PAL[1 - r["k"]], lw=4, alpha=0.35)
    for t in PR.D["gt2"]:
        ax.axvline(t, color=GRAY, ls="--", lw=1)
    ax.set_xlim(-85, 5); ax.set_ylim(0, y.max() * 1.32); ax.set_title(title, fontsize=9); ax.set_xlabel(r"$\theta$ [deg]")
    return y[j]


def x_f2():
    z, tr = ap_log(), PR.D["mlap"]["trR"]
    fig, ax = ax1()
    top = _upd(ax, z[1], tr)
    ax.text(z[0]["to"] + 1.5, top * .27, "source 1:\nremoved", color=PAL[0], fontsize=8.5, va="center"); ax.text(z[1]["to"] + 6, top * 1.12, rf"$\theta_2\leftarrow{z[1]['to']:.1f}^\circ$", fontsize=9)
    ax.set_ylabel(r"$f_2(\theta)$ [\% of all power]")
    PR._save(fig, "x_f2")


def _moves(ax, rows):
    for k in (0, 1):
        u = [i for i, r in enumerate(rows, 1) if r["k"] == k]
        ax.plot(u, [rows[i - 1]["to"] for i in u], "-" + MK[k], color=PAL[k], ms=5, lw=1.5, label=f"source {k + 1}")
    for i, t in enumerate(PR.D["gt2"]):
        ax.axhline(t, color=GRAY, ls="--", lw=1, label="truth" if i == 0 else None)
    ax.set_xlabel("update"); ax.set_xticks(range(1, len(rows) + 1))


def x_moves():
    fig, ax = ax1()
    _moves(ax, PR.D["mlap"]["rows"])
    ax.set_ylim(-68, -20); ax.set_ylabel("angle [deg]"); ax.legend(loc="upper right", ncol=3)
    PR._save(fig, "x_moves")


def x_jump():
    """Two hills and a seed (a drawing)."""
    t = np.linspace(-60, 60, 400)
    f = lambda v: 0.72 * np.exp(-((v + 25) / 13) ** 2) + np.exp(-((v - 28) / 11) ** 2) + 0.05
    fig, ax = ax1()
    ax.plot(t, f(t), color=PAL[0], lw=1.8)
    ax.plot(-37, f(-37), "o", ms=9, mfc="white", mec=PAL[1], mew=2); ax.text(-39, f(-37) + .06, "seed", ha="right", fontsize=9)
    for v in np.linspace(-37, -27, 5)[1:]:
        ax.plot(v, f(v), ".", color=INK, ms=5)
    ax.plot(-25, f(-25), "v", ms=9, color=PAL[2], mec=INK); ax.text(-29, f(-25) + .09, "climb:\nits own top", ha="center", fontsize=8.5, va="bottom")
    ax.annotate("", (24, 1.05), (-22, .78), arrowprops=dict(arrowstyle="->", color=PAL[7], lw=1.6, ls="--", connectionstyle="arc3,rad=-0.25"))
    ax.text(41, 1.02, "jump: another\nhill, maybe false", fontsize=8.5, color=PAL[7], va="center", ha="left")
    ax.set_xlim(-60, 88); ax.set_ylim(0, 1.32); ax.set_yticks([]); ax.set_xticks([]); ax.set_xlabel("angle"); ax.set_ylabel("fit")
    PR._save(fig, "x_jump")


# ================================================================ MUSIC
def x_cloud():
    """The eigenvectors of a cloud of points (a drawing with 300 random points)."""
    g = np.random.default_rng(1)
    c, s = np.cos(rad(32)), np.sin(rad(32))
    p = np.array([[c, -s], [s, c]]) @ (g.standard_normal((2, 300)) * np.array([[2.2], [0.55]]))
    v, e = np.linalg.eigh(p @ p.T / 300)
    fig, ax = ax1()
    ax.plot(*p, ".", color="#9aa4b2", ms=3)
    for i, k in enumerate((1, 0)):
        q = e[:, k] * np.sign(e[0, k]) * 2 * np.sqrt(v[k])
        arrow(ax, (0, 0), q, PAL[1 - i], 2.6)
        ax.text(*(q * (1.1 if i == 0 else 1.55) + ([0, .3] if i == 0 else [0, 0])), rf"$\mathbf e_{i + 1}$: " + ("most power" if i == 0 else "least power"), color=PAL[1 - i], fontsize=9, ha="left", va="center")
    ax.set_aspect("equal"); ax.set_xlim(-6.5, 9.5); ax.set_ylim(-3.6, 4.0); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("antenna 1"); ax.set_ylabel("antenna 2")
    PR._save(fig, "x_cloud")


def x_perp():
    fig, ax = ax1()
    o = _plane(ax, "source directions")
    arrow(ax, o, o + [0, 1.25], PAL[1], 2.4); ax.text(*(o + [.07, 1.15]), r"$\mathbf e_i$: a noise direction", color=PAL[1], fontsize=9, va="center")
    ax.plot([o[0], o[0] + .12, o[0] + .12], [o[1] + .12, o[1] + .11, o[1] - .01], color=GRAY, lw=1)
    ax.text(o[0] + .22, o[1] + .78, "right angles to both\nfingerprints: no signal here", fontsize=8.5, va="center")
    ax.set_aspect("equal"); blank(ax, (-0.1, 4.1), (-0.05, 1.7))
    PR._save(fig, "x_perp")


def x_cohev():
    r = np.linspace(0, 1, 41)
    fig, ax = ax1()
    ax.plot(r, 1 + r, color=PAL[0], lw=1.8, marker=MK[0], markevery=8, ms=5, label=r"$\nu_{+}$: strong direction")
    ax.plot(r, 1 - r, color=PAL[1], lw=1.8, marker=MK[1], markevery=8, ms=5, label=r"$\nu_{-}$: weak direction")
    ax.axvline(IV.RHO, color=GRAY, ls="--", lw=1); ax.text(IV.RHO - .02, 1.05, "this scene", rotation=90, ha="right", va="center", fontsize=8.5)
    ax.set_xlabel(r"likeness of the two paths $\varrho$"); ax.set_ylabel("power, one path = 1"); ax.set_ylim(0, 2.9); ax.legend(loc="upper left")
    PR._save(fig, "x_cohev")


# ================================================================ MFOCUSS
def x_dict():
    """Data = dictionary times a matrix with few active rows (the scene's own fingerprints, coarse grid)."""
    t = np.arange(-84, 85, 4.0)
    Ad = np.stack([unit(E.steer(v)) for v in t], 1).real
    m = PR.DD["model"]
    Bm = np.zeros((len(t), 8))
    for i, v in enumerate(m["gt"]):
        Bm[np.argmin(abs(t - v))] = m["S"][i].real
    fig = plt.figure(figsize=(W, 1.95))
    for (x, y, w, h), M, s in (((.09, .36, .12, .3), m["x"].real, r"$\mathbf X$"), ((.29, .36, .42, .3), Ad, r"$\tilde{\mathbf A}$: one column per angle"), ((.79, .03, .1, .84), Bm, r"$\mathbf B$")):
        a = fig.add_axes((x, y, w, h))
        v = np.abs(M).max()
        a.imshow(M, cmap="RdBu_r", aspect="auto", vmin=-v, vmax=v, interpolation="nearest"); a.set_title(s, fontsize=9); a.set_xticks([]); a.set_yticks([])
        if M is Bm:
            for g in np.flatnonzero(np.abs(Bm).sum(1)):
                a.annotate("path", (7.6, g), xytext=(9.4, g), fontsize=8, va="center", annotation_clip=False, arrowprops=dict(arrowstyle="->", lw=0.8))
    fig.text(.25, .5, "$=$", ha="center", va="center", fontsize=12); fig.text(.75, .5, r"$\times$", ha="center", va="center", fontsize=12)
    fig.tight_layout = lambda *a, **k: None
    PR._save(fig, "x_dict")


def x_price():
    f = PR.D["mf"]
    fig, ax = ax1()
    g = f["g0"] / f["g0"].max()
    ax.semilogy(f["az"], g, color=PAL[0], lw=1.7, marker=MK[0], markevery=170, ms=5, label=r"weight $\gamma_g$")
    ax.semilogy(f["az"], g.min() / g, color=PAL[1], lw=1.7, marker=MK[1], markevery=170, ms=5, label=r"price $c_g=\lambda_k/\gamma_g$")
    PR._truth(ax, PR.D["gt2"], label=False)
    ax.set_xlim(-85, 85); ax.set_ylim(top=40); ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel("largest = 1"); ax.legend(loc="upper center", ncol=2)
    PR._save(fig, "x_price")


def x_pnorm():
    v = np.linspace(0, 3, 301)
    fig, ax = ax1()
    for i, p in enumerate((2, 1, 0.3, 0.01)):
        ax.plot(v[1:], v[1:] ** p, color=PAL[i], lw=1.7, marker=MK[i], markevery=45, ms=5, label=rf"$p_k={p:g}$")
    ax.set_ylim(0, 3); ax.set_xlabel("strength of one row"); ax.set_ylabel("what it costs"); ax.legend(loc="upper left", ncol=2)
    PR._save(fig, "x_pnorm")


def first_solve(lam, G=None):
    """The weighted fit of the slide on the two-path scene, start weights from the beamscan: (data, dictionary, weights,
    answer)."""
    f = PR.D["mf"]
    x = PR.D["x2"] * PR.DD["du"]["nf_rms"] / np.sqrt(np.mean(np.abs(PR.D["x2"]) ** 2))
    step = 1 if G is None else max(1, f["G"] // G)
    Ad = np.stack([unit(E.steer(t)) for t in f["az"][::step]], 1)
    s = np.mean(np.abs(Ad.conj().T @ x) ** 2, axis=1)
    gam = s / np.linalg.norm(s)
    M = (Ad * gam) @ Ad.conj().T + lam * np.eye(len(x))
    return x, Ad, gam, (Ad.conj().T * gam[:, None]) @ np.linalg.solve(M, x)


def two_solves():
    """MFOCUSS's first layer on the two-path scene by the textbook factor and by our code's (the slide's equations): (data,
    singular values, price, textbook rows, code rows). The code's rows must be the ones the method itself computes."""
    f, nf = PR.D["mf"], PR.DD["du"]["nf_rms"]
    lam = float(f["lam"][0])
    x, Ad, gam, B = first_solve(lam)
    U, sv, Vh = np.linalg.svd(Ad * np.sqrt(gam), full_matrices=False)
    rows = lambda gain: np.sqrt(gam)[:, None] * ((Vh.conj().T * gain) @ U.conj().T @ x)
    B0 = rows(np.sqrt(sv) / (sv + np.sqrt(lam)))
    code = B0 * np.linalg.norm(x) / np.linalg.norm(Ad @ B0)
    scale = nf ** 2 / np.mean(np.abs(PR.D["x2"]) ** 2)
    assert np.allclose(rows(sv / (sv ** 2 + lam)), B, atol=1e-6 * np.abs(B).max())
    assert np.allclose(10 * np.log10(np.mean(np.abs(code) ** 2, 1) / scale), f["pw"][0], atol=1e-6)
    return x, Ad, U, sv, lam, B, code


def x_keep():
    """How much of each direction of the data the two fits keep."""
    x, Ad, U, sv, lam, B, code = two_solves()
    size = lambda M: np.linalg.norm(U.conj().T @ M, axis=1)
    keep = [100 * size(Ad @ M) / size(x) for M in (B, code)]
    fig, ax = ax1()
    for i, (v, t, h) in enumerate(zip(keep, ("textbook", "our code"), ("//", ".."))):
        ax.bar(np.arange(1, 6) + .4 * i - .2, v, width=.36, color=PAL[i], edgecolor=INK, hatch=h, label=t)
    ax.set_ylim(0, 150); ax.set_yticks([0, 50, 100]); ax.set_xlabel(r"direction $i$, strongest first"); ax.set_ylabel(r"kept by the fit [\%]"); ax.legend(loc="upper center", ncol=2)
    PR._save(fig, "x_keep")


def x_gain():
    """The share of a direction that the textbook fit keeps, against its singular value; dots: the five directions of the scene."""
    _, _, _, sv, lam, _, _ = two_solves()
    keep = lambda v, q: 100 * v ** 2 / (v ** 2 + q)
    v = np.logspace(np.log10(sv.min()) - 2, np.log10(sv.max()) + .3, 200)
    fig, ax = ax1()
    for i, q in enumerate((lam, 1000 * lam)):
        ax.semilogx(v, keep(v, q), color=PAL[i], lw=1.7, ls=("-", "--")[i], label=rf"$\lambda_k={q:.1g}$")
        ax.plot(sv, keep(sv, q), MK[i], color=PAL[i], ms=7)
    ax.set_ylim(0, 145); ax.set_yticks([0, 50, 100]); ax.set_xlabel(r"singular value $\varsigma_i$"); ax.set_ylabel(r"kept by the fit [\%]"); ax.legend(loc="upper center", ncol=2)
    PR._save(fig, "x_gain")


def x_solve2():
    """The first layer's row powers by both solves."""
    f = PR.D["mf"]
    _, _, _, _, _, B, code = two_solves()
    fig, ax = ax1()
    for i, (M, t) in enumerate(((B, "textbook"), (code, "our code"))):
        ax.plot(f["az"], db(np.sum(np.abs(M) ** 2, 1)), color=PAL[i], lw=1.6, marker=MK[i], markevery=170, ms=5, label=t)
    PR._truth(ax, PR.D["gt2"], label=False)
    ax.set_xlim(-85, 85); ax.set_ylim(-30, 9); ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel("row power [dB]"); ax.legend(loc="upper center", ncol=2)
    PR._save(fig, "x_solve2")


def x_three():
    """MFOCUSS's last layer on the two-path scene, at its tuned exponent, for a price that is too low, the tuned one, and
    one that is too high."""
    t, x, h = PR.D["mft"], PR.D["x2"], E.LEARNED["synth"]["mft"]
    K = len(h.mfocuss_schedules(x, 2)[0])
    fig, ax = plt.subplots(1, 3, figsize=(W, H), sharey=True)
    for a, lam, s in zip(ax, (1e-5, t["lam_t"], 1.0), ("too low", "tuned", "too high")):
        tr = []
        h.mfocuss(x, 2, np.full(K, lam), np.full(K, t["p_t"]), trace=tr)
        pw = tr[-1]["power"]; on = np.flatnonzero(pw > 0)
        a.vlines(h.az[on], -50, 10 * np.log10(pw[on] / pw.max()), color=PAL[0], lw=2)
        a.plot(h.az[on], 10 * np.log10(pw[on] / pw.max()), MK[0], color=PAL[0], ms=5)
        for g in PR.D["gt2"]:
            a.axvline(g, color=GRAY, ls="--", lw=1)
        a.set_xlim(-95, 95); a.set_ylim(-50, 6); a.set_xticks([-60, 0, 60]); a.set_title(f"{s}: {len(on)} row" + "s" * (len(on) > 1), fontsize=9)
        a.set_xlabel(r"$\theta_g$ [deg]")
    ax[0].set_ylabel("row power [dB]")
    PR._save(fig, "x_three")


def _net(ax, sizes, labels):
    pos = []
    for i, n in enumerate(sizes):
        y = np.linspace(-1, 1, n) * min(1, n / 9)
        pos.append([(1.3 * i, v) for v in y])
    for a, b in zip(pos[:-1], pos[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#c5cad2", lw=0.5, zorder=1)
    for i, c in enumerate(pos):
        for p in c:
            ax.add_patch(Circle(p, 0.055, fc=PAL[i], ec=INK, lw=0.6, zorder=2))
        ax.text(1.3 * i, -1.25, labels[i], ha="center", va="top", fontsize=8.5)
    ax.set_aspect("equal")
    return pos


def x_net():
    fig, ax = ax1()
    pos = _net(ax, (7, 16, 2), ("7 features", "16 neurons", "2 settings"))
    for p, s in zip(pos[2], (r"$\hat p$", r"$\hat\lambda$")):
        ax.text(p[0] + .13, p[1], s, fontsize=11, va="center")
    blank(ax, (-0.7, 3.4), (-1.65, 1.1))
    PR._save(fig, "x_net")


# ================================================================ IAA
def iaa_filter(tg=0.0):
    """The weighted fit's own beam at one angle, with the powers after the first pass: (angles, its response, the plain
    beam's response)."""
    z = PR.D["iaa"]
    eta = 10 ** (z["maps"][0] / 10)
    Ad = np.stack([unit(E.steer(t)) for t in z["az"]], 1)
    Ri = np.linalg.inv((Ad * eta) @ Ad.conj().T)
    a = Ad[:, np.argmin(abs(z["az"] - tg))]
    w = Ri @ a / np.vdot(a, Ri @ a).real
    return z["az"], np.abs(w.conj() @ Ad) ** 2, np.abs(a.conj() @ Ad) ** 2


def x_iaaw():
    az, w, b = iaa_filter()
    fig, ax = ax1()
    ax.plot(az, np.maximum(10 * np.log10(b), 2 * FLOOR), color=PAL[0], lw=1.6, marker=MK[0], markevery=150, ms=5, label="plain beam")
    ax.plot(az, np.maximum(10 * np.log10(w), 2 * FLOOR), color=PAL[1], lw=1.6, marker=MK[1], markevery=150, ms=5, label="weighted fit")
    PR._truth(ax, PR.D["gt2"], label=False)
    ax.set_xlim(-85, 85); ax.set_ylim(-31, 14); ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel("lets through [dB]"); ax.legend(loc="upper right", ncol=2)
    PR._save(fig, "x_iaaw")


def x_iaahw():
    z = PR.D["iaa"]
    fig, ax = ax1()
    for i, (k, s) in enumerate(((0, "after pass 1"), (len(z["maps"]) - 1, f"after pass {len(z['maps'])}"))):
        v = 10 ** (z["maps"][k] / 10)
        v = v / v.max()
        ax.plot(z["az"], v, color=PAL[i], lw=1.6, marker=MK[i], markevery=70, ms=4, label=s)
    ax.axhline(0.5, color=GRAY, ls=":", lw=1.2); ax.text(18, 0.52, "half power", fontsize=8.5, color=GRAY, va="bottom", ha="right")
    PR._truth(ax, PR.D["gt2"], label=False)
    ax.set_xlim(-85, 20); ax.set_ylim(0, 1.45); ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel("power, peak = 1"); ax.legend(loc="upper right", ncol=2)
    PR._save(fig, "x_iaahw")


# ================================================================ DU-MFOCUSS
def x_unroll():
    """A loop, and the same loop as a chain of layers (a drawing)."""
    fig, ax = ax1()
    box(ax, .25, 1.35, .95, .4, "one pass", PAL[0], 9)
    ax.annotate("", (.35, 1.8), (1.1, 1.8), arrowprops=dict(arrowstyle="->", color=INK, lw=1.4, connectionstyle="arc3,rad=0.9"))
    ax.text(1.5, 1.55, "MFOCUSS: one pass, again and again,\nalways the same settings", fontsize=8.5, va="center")
    for i, s in enumerate(("layer 1", "layer 2", r"layer $K$")):
        x = .1 + 1.4 * i + (.25 if i == 2 else 0)
        box(ax, x, .35, .85, .4, s, PAL[1], 9)
        ax.text(x + .42, .24, rf"$\lambda_{'1' if i == 0 else '2' if i == 1 else 'K'},\ p_{'1' if i == 0 else '2' if i == 1 else 'K'}$", ha="center", va="top", fontsize=9)
        if i < 2:
            arrow(ax, (x + .88, .55), (x + (1.38 if i == 0 else 1.0), .55), INK, 1.3)
    ax.text(2.66, .55, r"$\cdots$", ha="center", va="center", fontsize=11); arrow(ax, (2.8, .55), (3.12, .55), INK, 1.3)
    ax.text(.1, .9, "unrolled: every layer has settings of its own", fontsize=8.5)
    blank(ax, (0, 4.2), (-.1, 2.15))
    PR._save(fig, "x_unroll")


def x_lista():
    """One ISTA iteration drawn as a network layer (a drawing)."""
    fig, ax = ax1()
    box(ax, .75, 1.25, .75, .42, r"$\times\mathbf W_{\mathrm t}$", PAL[0], 10); box(ax, .75, .25, .75, .42, r"$\times\mathbf W_{\mathrm e}$", PAL[0], 10)
    ax.add_patch(Circle((2.05, .97), .15, fc="white", ec=INK, lw=1.3)); ax.text(2.05, .97, "$+$", ha="center", va="center")
    ax.add_patch(FancyBboxPatch((2.5, .7), .7, .55, boxstyle="round,pad=0.02", fc="white", ec=PAL[1], lw=1.4))
    ax.plot([2.56, 2.75, 2.95, 3.14], [.78, .97, .97, 1.16], color=PAL[1], lw=2)
    ax.text(2.85, .6, "the bend", ha="center", va="top", fontsize=8.5)
    ax.text(.05, 1.46, r"$\mathbf b^{(k)}$", va="center", fontsize=10); ax.text(.05, .46, r"$\mathbf x_t$", va="center", fontsize=10); ax.text(3.6, .97, r"$\mathbf b^{(k+1)}$", va="center", fontsize=10)
    arrow(ax, (.45, 1.46), (.72, 1.46), INK, 1.2); arrow(ax, (.35, .46), (.72, .46), INK, 1.2); arrow(ax, (1.53, 1.44), (1.95, 1.09), INK, 1.2)
    arrow(ax, (1.53, .48), (1.95, .86), INK, 1.2); arrow(ax, (2.21, .97), (2.47, .97), INK, 1.2); arrow(ax, (3.23, .97), (3.56, .97), INK, 1.2)
    blank(ax, (0, 4.3), (.1, 1.85))
    PR._save(fig, "x_lista")


def x_show():
    """How many of the pair scenes show both sources in a spectrum (the pilot's development scenes)."""
    d = A.J("swincaps_pilot_dev.json")["split"]
    fig, ax = ax1()
    for i, k in enumerate(("reuse", "multipath")):
        v = 100 * d[k]["share_shown"]
        ax.barh(1 - i, v, height=.55, color=PAL[0], edgecolor=INK, hatch="//", label="both hills" if i == 0 else None)
        ax.barh(1 - i, 100 - v, left=v, height=.55, color="white", edgecolor=INK, hatch="..", label="one hill" if i == 0 else None)
        ax.text(v / 2, 1 - i, rf"{v:.0f}\,\%", ha="center", va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=1.5))
        ax.text(50 + v / 2, 1 - i, rf"{100 - v:.0f}\,\%", ha="center", va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_yticks([1, 0]); ax.set_yticklabels(["two unrelated\nsources", "a path and\nits echo"]); ax.set_xlim(0, 100); ax.set_ylim(-.5, 2.1)
    ax.set_xlabel(r"share of the scenes [\%]"); ax.legend(loc="upper center", ncol=2, fontsize=8)
    PR._save(fig, "x_show")


def x_logit():
    """The shifted settings: the sigmoid maps any number into (0, 1). Dots: the deck's own learned layers."""
    u = PR.DD["du"]
    v = np.linspace(-12, 8, 300)
    sg = lambda q: 1 / (1 + np.exp(-q))
    lg = lambda q: np.log(q / (1 - q))
    fig, ax = ax1()
    ax.plot(v, sg(v), color=GRAY, lw=1.5, label="sigmoid")
    k = np.arange(0, len(u["lam"]), 7)
    ax.plot(lg(u["lam0"][k]), u["lam0"][k], MK[0], color=PAL[0], ms=7, mfc="none", label=r"start $\lambda^0_k$")
    ax.plot(lg(u["lam"][k]), u["lam"][k], MK[1], color=PAL[1], ms=5, label=r"learned $\lambda_k$")
    ax.axhline(0, color=INK, lw=.8, ls=":"); ax.axhline(1, color=INK, lw=.8, ls=":")
    ax.set_xlabel("any number, before the sigmoid"); ax.set_ylabel("setting"); ax.legend(loc="upper left")
    PR._save(fig, "x_logit")


def x_cos():
    u = PR.DD["du"]
    k = np.arange(1, len(u["dl"]) + 1)
    fig, ax = ax1()
    ax.plot(k, u["dl"], color=PAL[0], lw=1.8, marker=MK[0], markevery=6, ms=5, label=r"shift for $\lambda_k$"); ax.plot(k, u["dp"], color=PAL[1], lw=1.8, marker=MK[1], markevery=6, ms=5, label=r"shift for $p_k$")
    ax.axhline(0, color=GRAY, lw=1, ls="--")
    lo, hi = min(u["dl"].min(), u["dp"].min(), 0), max(u["dl"].max(), u["dp"].max(), 0)
    ax.set_ylim(lo - .1 * (hi - lo), hi + .45 * (hi - lo)); ax.set_xlabel(r"layer $k$"); ax.set_ylabel("learned shift"); ax.legend(loc="upper right", ncol=2)
    PR._save(fig, "x_cos")


def x_es():
    """Search by trial: a cloud of tries moves downhill (a drawing)."""
    g = np.random.default_rng(3)
    fig, ax = ax1()
    X, Y = np.meshgrid(np.linspace(0, 4, 200), np.linspace(0, 2, 100))
    z = np.floor(3 * np.hypot((X - 3.1) / 1.6, (Y - 1.0)))
    ax.imshow(z, extent=(0, 4, 0, 2), origin="lower", cmap="Blues", alpha=.55, aspect="auto")
    for i, (c, s) in enumerate((((.7, .5), "first tries"), ((1.9, .85), "next"), ((3.05, 1.0), "last"))):
        p = np.clip(np.array(c) + g.standard_normal((9, 2)) * (.26 - .07 * i), .12, None)
        ax.plot(*p.T, MK[i], color=PAL[(1, 2, 7)[i]], ms=5, mec=INK, mew=.4)
        ax.text(c[0], c[1] - .58 + .05 * i, s, ha="center", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=.6, alpha=.8))
    arrow(ax, (1.05, .62), (1.5, .75), INK, 1.4); arrow(ax, (2.3, .9), (2.7, .97), INK, 1.4)
    ax.set_xlim(0, 4); ax.set_ylim(0, 2); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("one learned number"); ax.set_ylabel("another one")
    PR._save(fig, "x_es")


def xi_kinds():
    """DU-MFOCUSS's two-source GOSPA over MFOCUSS tuned's, per kind of test scene, before and after their refines."""
    C = IV.C
    g = lambda m, s: float(np.mean([C.g4(s, c, m) for c in IV.CO]))
    return [(s, g(C.RAW[IV.DU], s) / g(C.RAW[IV.MFT], s), g(IV.DU, s) / g(IV.MFT, s)) for s in IV.PAIRS]


def x_xi():
    q = xi_kinds()
    fig, ax = ax1()
    y = np.arange(len(q))
    ax.bar(y - .2, [v[1] for v in q], .38, color=PAL[0], hatch="//", edgecolor=INK, label="own angles"); ax.bar(y + .2, [v[2] for v in q], .38, color=PAL[1], hatch="..", edgecolor=INK, label="after the refine")
    ax.axhline(1, color=INK, lw=1.2)
    name = lambda s: ("echo" if "multi" in s or "coh" in s and "incoh" not in s else "unrelated") + "\n" + "".join(c for c in s if c.isdigit()) + r"$^\circ$ apart"
    ax.set_xticks(y); ax.set_xticklabels([name(v[0]) for v in q], fontsize=8); ax.set_ylim(0.8, 1.14); ax.set_ylabel("error ratio\n(below 1: better)"); ax.legend(loc="upper right", ncol=2)
    PR._save(fig, "x_xi")


# ================================================================ SubspaceNet
def x_shift():
    """Snapshots against a shifted copy (a drawing)."""
    fig, ax = ax1()
    for r, (y, off) in enumerate(((1.25, 0), (.45, 2))):
        for i in range(8 - off):
            c = i + 1 + off
            ax.add_patch(Rectangle((.55 + .43 * i, y), .37, .34, fc="#e8f1fc" if r == 0 else "#fdeee4", ec=PAL[r], lw=1.2)); ax.text(.735 + .43 * i, y + .17, rf"$t={c}$" if i == 0 else rf"${c}$", ha="center", va="center", fontsize=7.5)
            if r and i < 6:
                arrow(ax, (.735 + .43 * i, .82), (.735 + .43 * i, 1.22), GRAY, 1, "<->")
    ax.text(.55, 1.7, "the snapshots", fontsize=8.5, color=PAL[0]); ax.text(.55, .38, r"the same, $\ell=2$ steps later", fontsize=8.5, color=PAL[1], va="top")
    ax.text(3.2, .62, "multiply the pairs,\nthen average", fontsize=8.5, va="center")
    blank(ax, (.4, 4.5), (.05, 1.95))
    PR._save(fig, "x_shift")


def x_psd():
    """Power along every direction for a raw matrix and for its legal form (a small example)."""
    M = np.array([[0.6, -1.3], [0.4, -0.5]])
    t = np.linspace(0, 180, 181)
    u = np.stack([np.cos(rad(t)), np.sin(rad(t))])
    fig, ax = ax1()
    ax.plot(t, np.einsum("it,ij,jt->t", u, M, u), color=PAL[0], lw=1.7, marker=MK[0], markevery=25, ms=5, label=r"raw matrix $\mathbf C$")
    ax.plot(t, np.sum((M @ u) ** 2, 0) + 1, color=PAL[1], lw=1.7, marker=MK[1], markevery=25, ms=5, label=r"legal form $\mathbf C_{+}$")
    ax.axhline(0, color=INK, lw=1); ax.axhspan(-1.6, 0, color=PAL[7], alpha=.12); ax.text(4, -1.45, "negative power: impossible", fontsize=8.5, va="bottom")
    ax.set_xlim(0, 180); ax.set_ylim(-1.6, 5.2); ax.set_xlabel(r"direction of $\mathbf u$ [deg]"); ax.set_ylabel("power along it"); ax.legend(loc="upper right", ncol=2)
    PR._save(fig, "x_psd")


def soft_peak():
    """MUSIC's peak on the two-path scene, read softly: (angles near it, spectrum, weights, average angle, peak angle)."""
    mu = PR.DD["music"]
    s = 10 ** (mu["spec"] / 10)
    g = int(np.argmin(abs(mu["az"] - mu["raw"][0])))
    j = slice(g - 40, g + 41)
    w = np.exp((s[j] - s[j].max()) / (0.05 * s[j].max()))
    w /= w.sum()
    return mu["az"][j], s[j] / s[j].max(), w, float(w @ mu["az"][j]), float(mu["az"][g])


def x_soft():
    az, s, w, m, pk = soft_peak()
    fig, ax = ax1()
    ax.plot(az, s, color=PAL[0], lw=1.7, marker=MK[0], markevery=10, ms=5, label="MUSIC spectrum, peak = 1")
    ax.plot(az, w / w.max(), color=PAL[1], lw=1.5, marker=MK[1], markevery=5, ms=4, label="softmax weight, largest = 1")
    ax.axvline(m, color=INK, ls="--", lw=1.2); ax.text(m, 1.16, rf"$\tilde\theta_m={m:.1f}^\circ$", fontsize=9, ha="center", bbox=dict(fc="white", ec="none", pad=1))
    ax.set_ylim(0, 1.95); ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel("value"); ax.legend(loc="upper center", ncol=1)
    PR._save(fig, "x_soft")


# ================================================================ DoAFormer
def x_tok():
    """How the two tables become one list of tokens (the scene's own numbers, sizes only)."""
    x = PR.D["x2"]
    R = np.abs(x @ x.conj().T)
    fig, ax = ax1()
    def table(M, x0, y0, s, hl):
        v = M / M.max()
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.add_patch(Rectangle((x0 + s * j, y0 - s * (i + 1)), s, s, fc=plt.cm.Blues(.15 + .7 * v[i, j]), ec="white", lw=.5))
        i, j, h, w = hl
        ax.add_patch(Rectangle((x0 + s * j, y0 - s * (i + h)), s * w, s * h, fc="none", ec=PAL[1], lw=2))
    table(R, .1, 1.85, .14, (0, 0, 1, 5)); table(np.abs(x), .1, .85, .14, (0, 2, 5, 1))
    ax.text(.1, 1.9, r"$\hat{\mathbf R}$: a row is a token", fontsize=8.5, va="bottom"); ax.text(.1, .9, r"$\mathbf X$: a column is a token", fontsize=8.5, va="bottom")
    for i in range(13):
        y = 1.88 - .137 * i
        ax.add_patch(Rectangle((2.75, y - .11), 1.0, .11, fc="#e8f1fc" if i < 5 else "#fdeee4", ec=PAL[0] if i < 5 else PAL[1], lw=.9))
        ax.text(3.82, y - .055, f"{i + 1}", fontsize=6.5, va="center")
    arrow(ax, (.85, 1.78), (2.7, 1.83), PAL[1], 1.4); arrow(ax, (1.27, .5), (2.7, .87), PAL[1], 1.4)
    ax.text(2.75, 1.93, "13 tokens", fontsize=8.5, va="bottom")
    blank(ax, (0, 4.2), (.05, 2.15))
    PR._save(fig, "x_tok")


def x_attv():
    """A question and three labels as arrows (a drawing)."""
    q, K = np.array([1.0, .35]), np.array([[.95, .55], [.2, .95], [-.75, .4]])
    e = 3 * K @ q
    a = np.exp(e) / np.exp(e).sum()
    fig, ax = ax1()
    arrow(ax, (0, 0), q * 1.15, INK, 2.6); ax.text(1.2, .36, "question", fontsize=9, va="center")
    for i, k in enumerate(K):
        arrow(ax, (0, 0), k, PAL[i], 2)
        ax.text(*(k + ([.05, .08] if i < 2 else [-.05, .1])), f"label {i + 1}", color=PAL[i], fontsize=9, ha="left" if i < 2 else "center", va="bottom")
    for i, v in enumerate(a):
        ax.add_patch(Rectangle((2.05, .82 - .36 * i), 1.3 * v, .22, fc=PAL[i], ec=INK, lw=.7)); ax.text(2.1 + 1.3 * v, .93 - .36 * i, rf"share {100 * v:.0f}\,\%", fontsize=8.5, va="center")
    blank(ax, (-1.1, 4.05), (-.12, 1.3))
    PR._save(fig, "x_attv")


def x_enc():
    """One encoder layer (a drawing)."""
    fig, ax = ax1()
    xs = [.55, 1.75, 2.35, 3.25]
    box(ax, .62, .75, .72, .5, "attention", PAL[0], 8.5); box(ax, 2.38, .75, .72, .5, "small\nnetwork", PAL[1], 8.5)
    for x in (1.68, 3.44):
        ax.add_patch(Circle((x, 1.0), .12, fc="white", ec=INK, lw=1.2)); ax.text(x, 1.0, "$+$", ha="center", va="center", fontsize=9)
    for p, q in ((.2, .58), (1.38, 1.55), (1.82, 2.34), (3.14, 3.31), (3.58, 3.95)):
        arrow(ax, (p, 1.0), (q, 1.0), INK, 1.2)
    for a, b in ((.38, 1.68), (2.08, 3.44)):
        ax.plot([a, a, b], [1.0, 1.55, 1.55], color=PAL[2], lw=1.6); arrow(ax, (b, 1.55), (b, 1.13), PAL[2], 1.6)
        ax.text((a + b) / 2, 1.6, "the old token is kept", fontsize=8.5, ha="center", va="bottom", color=PAL[2])
    ax.text(.1, .8, r"$\mathbf H_0$", fontsize=10, va="top"); ax.text(1.98, .68, r"$\mathbf H'$", fontsize=10, va="top", ha="center"); ax.text(3.85, .8, r"$\mathbf H''$", fontsize=10, va="top")
    ax.text(.98, .68, "tokens mix", fontsize=8.5, ha="center", va="top"); ax.text(2.74, .68, "each token alone", fontsize=8.5, ha="center", va="top")
    blank(ax, (0, 4.15), (.4, 1.85))
    PR._save(fig, "x_enc")


def x_declayer():
    """One decoder layer (a drawing)."""
    fig, ax = ax1()
    for i, (t, c) in enumerate((("the questions\nsee each other", PAL[0]), ("they collect\nevidence", PAL[1]), ("a small network\nrefines each", PAL[2]))):
        box(ax, .62 + 1.22 * i, .75, .98, .5, t, c, 8)
        if i < 2:
            arrow(ax, (1.64 + 1.22 * i, 1), (1.8 + 1.22 * i, 1), INK, 1.3)
    ax.text(.18, 1, "ques-\ntions", ha="center", va="center", fontsize=8.5); arrow(ax, (.4, 1), (.58, 1), INK, 1.3)
    arrow(ax, (4.08, 1), (4.32, 1), INK, 1.3)
    ax.text(2.33, .1, "tokens from the encoder", ha="center", va="center", fontsize=8.5); arrow(ax, (2.33, .24), (2.33, .7), INK, 1.3)
    ax.annotate("", (.75, 1.35), (3.9, 1.35), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2, connectionstyle="arc3,rad=0.16"))
    ax.text(2.33, 1.82, "once more, with other weights", ha="center", va="center", fontsize=8.5)
    blank(ax, (0, 4.35), (-.05, 1.95))
    PR._save(fig, "x_declayer")


def x_dfmbell():
    """What the two outputs mean on the two-path scene: a bell curve per source."""
    z = PR.D["dfm"]
    u = np.linspace(-85, -15, 1401)
    fig, ax = ax1()
    top = 0
    q = [(float(m), float(w)) for m, w in zip(np.ravel(z["mu"]), np.ravel(z["sig"]))]
    for i, (m, w) in enumerate(q):
        v = np.exp(-(u - m) ** 2 / (2 * w * w)) / (w * np.sqrt(2 * np.pi))
        top = max(top, v.max())
        ax.plot(u, v, color=PAL[i], lw=1.7, ls=("-", "--")[i]); ax.fill_between(u, 0, v, color=PAL[i], alpha=.25, lw=0)
        left = m == min(m for m, _ in q)                          # the labels stand outside, clear of the dashed lines
        ax.text(m - 3 * w if left else max(m + 2 * w, max(PR.D["gt2"]) + 1.5), .75 * v.max(), rf"$\mu_{i + 1}={m:.1f}^\circ$" + "\n" + rf"$\sigma_{i + 1}={w:.1f}^\circ$", ha="right" if left else "left", va="center", fontsize=8.5)
    PR._truth(ax, PR.D["gt2"], label=False)
    ax.set_xlim(-85, -15); ax.set_ylim(0, 1.1 * top); ax.set_xlabel(r"angle $\theta$ [deg]"); ax.set_ylabel("belief")
    PR._save(fig, "x_dfmbell")


def x_outs():
    z, l = PR.D["dfm"], PR.DD["lite"]
    c, lo, hi = z["scale_deg"], l["sig_lo"], l["sig_hi"]
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.95))
    v, u = np.linspace(-3, 3, 100), np.linspace(0, 1, 100)
    ax[0].plot(v, c * np.tanh(v), color=PAL[0], lw=1.7); ax[0].plot(np.arctanh(z["mu"] / c), z["mu"], "o", color=PAL[1], ms=7)
    ax[0].set_xlabel("weighted sum"); ax[0].set_title(r"angle $\mu_m$ [deg]", fontsize=9); ax[0].set_yticks([-70, 0, 70])
    ax[1].semilogy(u, lo * (hi / lo) ** u, color=PAL[0], lw=1.7); ax[1].plot(np.log(z["sig"] / lo) / np.log(hi / lo), z["sig"], "o", color=PAL[1], ms=7)
    ax[1].set_xlabel(r"$u_m$"); ax[1].set_title(r"doubt $\sigma_m$ [deg]", fontsize=9)
    PR._save(fig, "x_outs")


def x_nll():
    s = np.linspace(0.3, 10, 300)
    fig, ax = ax1()
    for i, r in enumerate((1, 3)):
        ax.plot(s, np.log(s) + r * r / (2 * s * s), color=PAL[i], lw=1.7, marker=MK[i], markevery=35, ms=5, label=rf"the miss is ${r}^\circ$")
        ax.plot(r, np.log(r) + .5, "D", color=PAL[i], ms=9, mec=INK)
    ax.set_ylim(0, 4); ax.set_xlim(0, 10); ax.set_xlabel(r"$\sigma_m$ that the network states [deg]"); ax.set_ylabel("loss"); ax.legend(loc="upper right", title="diamond: the lowest point", title_fontsize=8)
    PR._save(fig, "x_nll")


def price_cut(mu, sig):
    """Prices of moving source 2 on the two-path scene, source 1 at the joint fit's angle: (angles, data, network)."""
    x = PR.D["x2"]
    N, T = x.shape
    R = x @ x.conj().T / T
    m = np.sort(mu)
    s = np.asarray(sig)[np.argsort(mu)]
    t = np.arange(-55, -19.9, 0.25)
    q = []
    for v in t:
        A = np.stack([E.steer(m[0]), E.steer(v)], 1)
        q.append(np.trace((np.eye(N) - A @ np.linalg.pinv(A)) @ R).real)
    return t, N * T * np.log(np.array(q)), (t - m[1]) ** 2 / (2 * s[1] ** 2)


def x_climb():
    """The refine's last round (as interview_primer.fig_ref_climb), zoomed to the hilltops."""
    r = PR.DD["refine"]
    fig, ax = ax1()
    for i, q in enumerate([q for q in r["steps"] if q["step"] == "sweep"][-2:]):
        f = np.asarray(q["f"], float)
        ax.plot(r["grid"], PR.DDM.drawn(f, 10 * np.log10(np.maximum(f, 1e-30) / f.max())), color=PAL[i], lw=1.6, marker=MK[i], markevery=20, ms=4, label=rf"$f_{{{q['k'] + 1}}}(\theta)$, the other angle fixed")
        ax.plot(q["to"], 10 * np.log10(np.interp(q["to"], r["grid"], f) / f.max()), MK[i], ms=10, color=PAL[i], mec=INK)
    PR._truth(ax, PR.D["gt2"]); ax.set_xlim(-70, -25); ax.set_ylim(-.8, .45)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel("[dB below own peak]"); ax.legend(loc="upper center", ncol=2, fontsize=7)
    PR._save(fig, "x_climb")


def x_wrho():
    u = PR.DD["du"]
    r = np.linspace(0, 1, 50)
    fig, ax = ax1()
    ax.plot(r, u["w_inc"] ** (1 - r) * u["w_coh"] ** r, color=PAL[0], lw=1.8)
    ax.plot(0, u["w_inc"], MK[1], color=PAL[1], ms=8, label=r"$W_{\mathrm{inc}}$: unrelated signals"); ax.plot(1, u["w_coh"], MK[2], color=PAL[2], ms=8, label=r"$W_{\mathrm{coh}}$: full copies")
    ax.plot(u["coh"], u["w"], "D", color=INK, ms=8, label="this scene")
    ax.set_ylim(0, 150); ax.set_xlabel(r"likeness $\rho$ of the two fitted signals"); ax.set_ylabel(r"$w(\rho)$ [deg$^2$]"); ax.legend(loc="lower left")
    PR._save(fig, "x_wrho")


def x_dumap():
    """DU-MFOCUSS's second search: the cost of every allowed pair near its own angles (eval_150.du_deploy)."""
    u = PR.DD["du"]
    raw, ref, est = (np.sort(u[k]) for k in ("raw", "ref", "est"))
    t1, t2 = np.asarray(u["t1"], float), np.asarray(u["t2"], float)
    c = np.where(u["ok"], u["w"] * u["Lg"] + (t1[:, None] - raw[0]) ** 2 + (t2[None, :] - raw[1]) ** 2, np.nan)
    i, j = np.unravel_index(np.nanargmin(c), c.shape)
    assert abs(t1[i] - est[0]) < .11 and abs(t2[j] - est[1]) < .11, (t1[i], t2[j], est)
    fig, ax = ax1()
    im = ax.imshow((c - np.nanmin(c)).T, origin="lower", aspect="auto", cmap="viridis_r", extent=[t1[0], t1[-1], t2[0], t2[-1]], vmax=400)
    fig.colorbar(im, ax=ax, label="cost above its\nminimum [deg$^2$]", extend="max")
    gt = PR.D["gt2"]
    ax.plot(*raw, "o", ms=9, mfc="none", mec=PAL[1], mew=2, label="the network's own"); ax.plot(*ref, "^", ms=8, color="white", mec=INK, label="refined")
    ax.plot(*est, "s", ms=8, color=PAL[2], mec=INK, label="answer"); ax.plot(*gt, "*", ms=12, color="white", mec=INK, label="truth")
    ax.set_xlabel(r"$\theta_1$ [deg]"); ax.set_ylabel(r"$\theta_2$ [deg]"); ax.legend(loc="upper left", fontsize=6.5, ncol=2)
    PR._save(fig, "x_dumap")


def _prices(name, mu, sig):
    t, d, n = price_cut(mu, sig)
    d, c = d - d.min(), None
    fig, ax = ax1()
    for i, (v, s) in enumerate(((d, r"$C_{\mathrm{data}}$: the data"), (n, r"$C_{\mathrm{net}}$: the network"), (d + n - (d + n).min(), "both together"))):
        ax.plot(t, v, color=(PAL[0], PAL[1], INK)[i], lw=2.2 if i == 2 else 1.5, marker=MK[i], markevery=16, ms=5, label=s)
    ax.axvline(PR.D["gt2"][1], color=GRAY, ls="--", lw=1.1)
    top = 40
    ax.set_ylim(-1, top); ax.set_xlim(t[0], t[-1]); ax.set_xlabel(r"$\theta_2$ [deg]"); ax.set_ylabel("price above\nits least value"); ax.legend(loc="upper center")
    PR._save(fig, name)


def x_prices_dfm():
    _prices("x_prices_dfm", PR.D["dfm"]["mu"], PR.D["dfm"]["sig"])


def x_prices_lite():
    _prices("x_prices_lite", PR.DD["lite"]["mu"], PR.DD["lite"]["sig"])


def x_sbell():
    r = np.linspace(-9, 9, 200)
    fig, ax = ax1()
    for i, s in enumerate((1, 3)):
        ax.plot(r, np.exp(-r ** 2 / (2 * s * s)) / (np.sqrt(2 * np.pi) * s), color=PAL[i], lw=1.7, marker=MK[i], markevery=18, ms=5, label=rf"$\sigma_m={s}^\circ$")
    ax.axvline(4, color=INK, ls="--", lw=1.2); ax.text(4.3, .25, "a miss of $4^\\circ$: nearly\nimpossible for blue,\nnormal for orange", fontsize=8, va="center"); ax.set_xlim(-9.5, 12.5)
    ax.set_xlabel(r"miss $r_m$ [deg]"); ax.set_ylabel(r"$\Pr(r_m)$"); ax.set_ylim(0, .52); ax.legend(loc="upper left")
    PR._save(fig, "x_sbell")


def x_beta():
    l = PR.DD["lite"]
    r = np.linspace(0, 1, 50)
    fig, ax = ax1()
    ax.plot(r, l["beta_inc"] ** (1 - r) * l["beta_coh"] ** r, color=PAL[0], lw=1.8)
    ax.plot(0, l["beta_inc"], MK[1], color=PAL[1], ms=8, label=r"$\beta_{\mathrm{inc}}$: unrelated signals"); ax.plot(1, l["beta_coh"], MK[2], color=PAL[2], ms=8, label=r"$\beta_{\mathrm{coh}}$: full copies")
    ax.plot(l["rho"], l["beta"], "D", color=INK, ms=8, label="this scene")
    ax.set_ylim(0, 1.75); ax.set_xlabel(r"likeness $\rho$ of the two fitted signals"); ax.set_ylabel(r"$\beta$"); ax.legend(loc="upper left")
    PR._save(fig, "x_beta")


# ================================================================ DoA-Swin
def x_who():
    """Which token may look at which (a drawing with 24 tokens)."""
    n, w = 24, 8
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.0))
    m = (np.arange(n)[:, None] // w == np.arange(n)[None] // w).astype(float)
    for a, M, s in ((ax[0], np.ones((n, n)), f"every token: {n * n} scores"), (ax[1], m, f"windows of 8: {int(m.sum())}")):
        a.imshow(M, cmap="Blues", vmin=0, vmax=1.6, extent=(.5, n + .5, n + .5, .5)); a.set_title(s, fontsize=8.5); a.set_xlabel("token that answers"); a.set_xticks([1, 8, 16, 24]); a.set_yticks([1, 8, 16, 24])
    ax[0].set_ylabel("token that asks")
    PR._save(fig, "x_who")


def mvdr_beam(tg=0.0):
    """Two beams aimed at tg on the two-path scene: (angles, plain weights' response, MVDR weights' response)."""
    x = PR.D["x2"]
    R = x @ x.conj().T / x.shape[1]
    az = PR.D["ml"]["az"]
    Ad = np.stack([unit(E.steer(t)) for t in az], 1)
    a = unit(E.steer(tg))
    w = np.linalg.solve(R, a) / np.vdot(a, np.linalg.solve(R, a)).real
    return az, Ad, R, a, w


def x_mvdr():
    az, Ad, R, a, w = mvdr_beam()
    fig, ax = ax1()
    for i, (v, s) in enumerate(((a, "beamscan's weights"), (w, "MVDR weights"))):
        ax.plot(az, np.maximum(20 * np.log10(np.abs(v.conj() @ Ad)), 2 * FLOOR), color=PAL[i], lw=1.6, marker=MK[i], markevery=150, ms=5, label=s)
    PR._truth(ax, PR.D["gt2"], label=False)
    ax.set_xlim(-85, 85); ax.set_ylim(-31, 14); ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel("lets through [dB]"); ax.legend(loc="upper right", ncol=2)
    PR._save(fig, "x_mvdr")


def x_mvsp():
    az, Ad, R, a, w = mvdr_beam()
    s = np.einsum("ng,nm,mg->g", Ad.conj(), R, Ad).real
    v = 1 / np.einsum("ng,nm,mg->g", Ad.conj(), np.linalg.inv(R), Ad).real
    fig, ax = ax1()
    for i, (q, l) in enumerate(((s, r"beamscan $s(\theta)$"), (v, r"MVDR $s_{\mathrm{MV}}(\theta)$"))):
        ax.plot(az, db(q), color=PAL[i], lw=1.6, marker=MK[i], markevery=120, ms=5, label=l)
    PR._truth(ax, PR.D["gt2"], label=False)
    ax.set_xlim(-85, 40); ax.set_ylim(-26, 12); ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel("[dB below own peak]"); ax.legend(loc="upper right", ncol=2)
    PR._save(fig, "x_mvsp")


def _strip(ax, y, n, off, col, x0=.1, w=.155, h=.24, ids=None):
    for i in range(n):
        ax.add_patch(Rectangle((x0 + w * i, y), w, h, fc="#e8f1fc" if ((i + off) // 8) % 2 == 0 else "#fdeee4", ec="white", lw=.8))
        if ids is not None:
            ax.text(x0 + w * (i + .5), y + h / 2, f"{ids[i]}", fontsize=6, ha="center", va="center")
    for i in range(n + 1):
        if (i + off) % 8 == 0 or i in (0, n):
            ax.plot([x0 + w * i] * 2, [y - .03, y + h + .03], color=col, lw=1.6)


def x_bins():
    """One bin's four numbers become one token (the scene's own values at the first path)."""
    w = PR.D["swin"]
    j = int(np.argmin(abs(w["az"] - PR.D["gt2"][0])))
    fig, ax = ax1()
    im = w["inp"][:, j - 12:j + 13]
    ax.imshow(im, extent=(.75, 3.0, .35, 1.65), aspect="auto", cmap="viridis", vmin=-1, vmax=0.1)
    ax.add_patch(Rectangle((.75 + 2.25 * 12 / 25, .35), 2.25 / 25, 1.3, fc="none", ec=PAL[7], lw=2))
    for i, s in enumerate(("beamscan", "MVDR", "MUSIC", r"$\sin\theta$")):
        ax.text(.7, 1.65 - .325 * (i + .5), s, ha="right", va="center", fontsize=8)
    ax.text(1.87, 1.7, r"bins near the first path", ha="center", va="bottom", fontsize=8.5)
    for i in range(4):
        ax.text(3.75, 1.65 - .325 * (i + .5), f"${im[i, 12] + 0.0:.2f}$".replace("-0.00", "0.00"), ha="center", va="center", fontsize=9)
    ax.add_patch(Rectangle((3.48, .35), .54, 1.3, fc="none", ec=PAL[7], lw=2)); arrow(ax, (3.05, 1.0), (3.45, 1.0), PAL[7], 1.4)
    ax.text(3.75, .3, "one token", ha="center", va="top", fontsize=8.5)
    blank(ax, (0, 4.2), (.05, 1.95))
    PR._save(fig, "x_bins")


def x_win():
    """A token reads its own window only (a drawing)."""
    fig, ax = ax1()
    _strip(ax, .6, 24, 0, INK)
    x = lambda i: .1 + .155 * (i + .5)
    for j in range(8, 16):
        if j != 11:
            ax.annotate("", (x(j), .86), (x(11), .86), arrowprops=dict(arrowstyle="->", color=PAL[1], lw=1.1, connectionstyle=f"arc3,rad={-.55 if j > 11 else .55}"))
    ax.plot(x(11), .72, "o", color=PAL[1], ms=6); ax.text(x(11), 1.5, "this token reads its 8 neighbours", ha="center", fontsize=8.5)
    for i in range(3):
        ax.text(x(3.5 + 8 * i), .5, f"window {i + 1}", ha="center", va="top", fontsize=8.5)
    ax.text(x(-.5), .22, "nothing passes the thick lines", fontsize=8.5, va="center")
    blank(ax, (0, 4.0), (.05, 1.75))
    PR._save(fig, "x_win")


def x_roll():
    """Windows, shifted windows, and the same by rolling the tokens (a drawing with 24 tokens)."""
    fig, ax = ax1()
    ids = np.arange(1, 25)
    _strip(ax, 1.55, 24, 0, INK, ids=ids); _strip(ax, .9, 24, 4, INK, ids=ids); _strip(ax, .25, 24, 0, INK, ids=np.roll(ids, -4))
    for y, s in ((1.84, "first block: windows"), (1.19, "second block: moved by half a window"), (.54, "the same by a circular shift")):
        ax.text(.1, y, s, fontsize=8.5, va="bottom")
    ax.annotate("", (.1 + .155 * 20, .2), (.1 + .155 * 24, .2), arrowprops=dict(arrowstyle="<->", color=PAL[7], lw=1.3)); ax.text(3.8, .13, "false neighbours: mask", fontsize=8.5, color=PAL[7], ha="right", va="top")
    blank(ax, (0, 3.95), (-.05, 2.05))
    PR._save(fig, "x_roll")


def x_tree():
    """Two tokens become one, stage by stage (a drawing)."""
    fig, ax = ax1()
    for s, (n, y) in enumerate(((16, .3), (8, .95), (4, 1.6))):
        w = 3.2 / n
        for i in range(n):
            ax.add_patch(Rectangle((.05 + w * i, y), w, .24, fc=PAL[s], alpha=.35, ec=INK, lw=.8))
            if s < 2:
                arrow(ax, (.05 + w * (i + .5), y + .26), (.05 + 2 * w * (i // 2 + .5), y + .63), GRAY, .8, "->")
        ax.text(3.32, y + .12, (r"$0.5^\circ$ each", r"$1^\circ$ each", r"$2^\circ$ each")[s], fontsize=8.5, va="center")
    ax.text(.05, .24, "stage 1", fontsize=8.5, va="top")
    blank(ax, (0, 4.05), (.02, 1.95))
    PR._save(fig, "x_tree")


def x_bce():
    p = np.linspace(.01, .99, 99)
    fig, ax = ax1()
    ax.plot(p, -np.log(p), color=PAL[0], lw=1.7, marker=MK[0], markevery=14, ms=5, label="a source is there"); ax.plot(p, -np.log(1 - p), color=PAL[1], lw=1.7, marker=MK[1], markevery=14, ms=5, label="no source there")
    ax.set_ylim(0, 5.6); ax.set_xlabel("probability that the token states"); ax.set_ylabel("loss of this token"); ax.legend(loc="upper center")
    PR._save(fig, "x_bce")


def x_swerr():
    w, gt = PR.D["swin"], np.sort(PR.D["gt2"])
    e = [np.abs(np.sort(w[k]) - gt) for k in ("raw", "est")]
    fig, ax = ax1()
    for i, (v, s) in enumerate(zip(e, ("the tokens' own angles", "after the readout"))):
        b = ax.bar(np.arange(2) + (-.2, .2)[i], v, .38, color=PAL[i], hatch=("//", "..")[i], edgecolor=INK, label=s)
        for r, q in zip(b, v):
            ax.text(r.get_x() + .19, q, f"{q:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["source 1", "source 2"]); ax.set_ylim(0, 1.6 * max(map(max, e))); ax.set_ylabel("error [deg]"); ax.legend(loc="upper right")
    PR._save(fig, "x_swerr")


def x_kplus():
    """One extra choice per window (a drawing)."""
    fig, ax = ax1()
    s = .17
    for i in range(8):
        for j in range(9):
            ax.add_patch(Rectangle((.55 + s * j + (.12 if j == 8 else 0), 1.62 - s * i), s, s, fc="#cfe2f8" if j < 8 else "#fbd3bb", ec="white", lw=.8))
    ax.text(.55 + 4 * s, 1.84, "8 tokens of the window", ha="center", va="bottom", fontsize=8.5); ax.text(.42, 1.1, "8 questions", rotation=90, ha="center", va="center", fontsize=8.5)
    ax.annotate("the extra token:\nit knows the\nwhole covariance", (.55 + 8.5 * s + .14, 1.0), xytext=(2.6, 1.05), fontsize=8.5, va="center", arrowprops=dict(arrowstyle="->", color=PAL[1], lw=1.3))
    blank(ax, (.2, 4.1), (.35, 2.05))
    PR._save(fig, "x_kplus")


# ================================================================ the block diagrams' rows
def _row(n):
    fig, ax = plt.subplots(1, n, figsize=(ROW_W, ROW_H))
    for a in np.atleast_1d(ax):
        a.tick_params(labelsize=7)
    return fig, np.atleast_1d(ax)


def _curve(a, x, y, i=0, t=True, xl=(-85, 85), yl=None, step=170):
    a.plot(x, y, color=PAL[i], lw=1.5, marker=MK[i], markevery=step, ms=4)
    if t:
        PR._truth(a, PR.D["gt2"], label=False)
    a.set_xlim(*xl); a.set_xlabel(r"$\theta$ [deg]", fontsize=8)
    if yl:
        a.set_ylim(*yl)


def _img(a, M, cmap="viridis", **k):
    a.imshow(M, cmap=cmap, aspect="auto", interpolation="nearest", **k); a.set_xticks([]); a.set_yticks([])


def _ends(a, est, lab=None):
    """Final angles as triangles against the truth."""
    a.plot(est, [.45] * len(est), "v", ms=9, color=PAL[2], mec=INK); PR._truth(a, PR.D["gt2"], label=False)
    a.set_ylim(0, 1); a.set_yticks([]); a.set_xlim(-75, -20); a.set_xlabel(r"$\theta$ [deg]", fontsize=8)
    for t in np.atleast_1d(est):
        a.text(t, .62, dg(t), ha="center", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=1))


def _names(ax, titles):
    for a, t in zip(ax, titles):
        a.set_title(t, fontsize=9)


def bd_ml():
    m, x = PR.D["ml"], PR.D["x1"][:, 0]
    fig, ax = _row(4)
    p = _chain(ax[0], m["est1"][0], 0, x); ax[0].set_aspect("equal"); ax[0].margins(.2); ax[0].axis("off")
    y = m["s1"] / m["s1"].max()
    for a in ax[1:]:
        _curve(a, m["az"], y, t=False, yl=(0, 1.25)); PR._truth(a, PR.D["gt1"], label=False)
    for v in ((-85, -78), (78, 85)):
        ax[2].axvspan(*v, color=PAL[7], alpha=.3)
    ax[3].plot(m["est1"], [1.02], "v", ms=9, color=PAL[2], mec=INK); ax[3].text(m["est1"][0] - 6, 1.08, dg(m["est1"][0]), fontsize=9, ha="right")
    _names(ax, ["five arrows, lined up and added", "beam power against the angle", "highest at an end? then no answer", "the highest peak"])
    PR._save(fig, "bd_ml")


def bd_ml2d():
    s, e = PR.DD["surface"], PR.D["ml2d"]["est"]
    g, F, ok = s["grid"], s["fit"], s["ok"]
    z = 10 * np.log10(np.where(ok, (s["trR"] - F) / s["trR"], np.nan))
    f = np.where(ok, F, -np.inf)
    top = ok.copy()
    for d, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
        top &= f >= np.roll(f, d, axis)
    i, j = np.nonzero(top)
    fig, ax = _row(4)
    k = dict(origin="lower", extent=[g[0], g[-1], g[0], g[-1]], aspect="auto")
    for q, a in enumerate(ax):
        a.imshow(np.where(ok, 1.0, 0).T if q == 1 else z.T, cmap="Blues" if q == 1 else "viridis_r", **k)
        a.set_xlabel(r"$\theta_1$ [deg]", fontsize=8)
    ax[0].set_ylabel(r"$\theta_2$ [deg]", fontsize=8)
    ax[1].text(-35, 35, "valid", ha="center", color="white", fontsize=10); ax[1].text(30, -35, "skipped", ha="center", fontsize=10)
    ax[2].plot(g[i], g[j], "s", ms=6, mfc="none", mec=PAL[1], mew=1.6)
    ax[3].plot(e[0], e[1], "s", ms=8, mfc="none", mec=PAL[1], mew=2); ax[3].plot(*PR.D["gt2"], "*", ms=11, color="white", mec=INK); ax[3].set_xlim(-75, -20); ax[3].set_ylim(-60, -5)
    _names(ax, ["bright: little left unexplained", "pairs that may compete", f"tops of hills: {len(i)}", f"best pair {dg(e[0])}, {dg(e[1])}"])
    PR._save(fig, "bd_ml2d")


def bd_mlap():
    z, tr = ap_log(), PR.D["mlap"]["trR"]
    fig, ax = _row(5)
    _upd(ax[0], z[0], tr, rf"highest hill: {dg(z[0]['to'])}"); _upd(ax[1], z[1], tr, rf"source 1 removed: {dg(z[1]['to'])}")
    _upd(ax[2], z[2], tr, r"$m=1$: source 2 removed", old="only"); _upd(ax[3], z[2], tr, rf"$m=1$ moves: {dg(z[2]['frm'])} $\to$ {dg(z[2]['to'])}")
    _moves(ax[4], PR.D["mlap"]["rows"]); ax[4].set_ylim(-67, -24); ax[4].set_title("both angles settle", fontsize=9); ax[4].legend(loc="upper right", fontsize=7, ncol=2)
    ax[0].set_ylabel(r"$f_m(\theta)$ [\% of all]", fontsize=8)
    PR._save(fig, "bd_mlap")


def bd_ref():
    r, mu, tr = PR.DD["refine"], PR.DD["music"], PR.D["mlap"]["trR"]
    st = r["steps"]
    fig, ax = _row(5)
    _curve(ax[0], mu["az"], np.maximum(mu["spec"] - mu["spec"].max(), FLOOR), xl=(-85, 5), yl=(-30, 6), step=120); ax[0].plot(r["seeds"], [0] * len(r["seeds"]), "o", ms=9, mfc="white", mec=PAL[1], mew=2)
    _upd(ax[1], st[0], tr); _upd(ax[2], next(s for s in st if s["step"] == "sweep"), tr)
    rows = [dict(k=0, to=r["seeds"][0])] + st
    _moves(ax[3], rows); ax[3].set_ylim(-67, -24); ax[3].legend(loc="upper right", fontsize=7, ncol=2)
    _ends(ax[4], r["est"]); ax[4].set_xlim(-85, 5); ax[4].axvspan(-85, -70, color=PAL[7], alpha=.25); ax[4].text(-77.5, .85, "out", ha="center", fontsize=8)
    n = next(s for s in st if s["step"] == "sweep")
    _names(ax, [f"MUSIC's one peak: {dg(r['seeds'][0])}", f"seed removed: adds {dg(st[0]['to'])}", f"source 1: {dg(n['frm'])} $\\to$ {dg(n['to'])}", "round after round", "both inside: kept"])
    PR._save(fig, "bd_ref")


def bd_music():
    mu, r = PR.DD["music"], PR.DD["refine"]
    fig, ax = _row(5)
    _img(ax[0], np.abs(PR.DD["model"]["R"]), vmin=0)
    n = len(mu["nu"])
    b = ax[1].bar(range(1, n + 1), mu["nu"], color=[PAL[1]] * 2 + [PAL[0]] * (n - 2), edgecolor=INK)
    for q, h in zip(b, ["xx"] * 2 + ["//"] * (n - 2)):
        q.set_hatch(h)
    ax[1].set_yscale("log"); ax[1].set_xlabel("direction, strongest first", fontsize=8)
    y = np.maximum(mu["spec"] - mu["spec"].max(), FLOOR)
    for a in ax[2:4]:
        _curve(a, mu["az"], y, yl=(-30, 7))
    ax[3].plot(mu["raw"], [0] * len(mu["raw"]), "v", ms=9, color=PAL[1], mec=INK); ax[3].set_xlim(-85, 5)
    _ends(ax[4], r["est"])
    _names(ax, ["size of its entries", "power: 2 signal, 3 noise", "the spectrum in dB", f"one peak only: {dg(mu['raw'][0])}", "both paths, after the refine"])
    PR._save(fig, "bd_music")


def bd_mfocuss():
    f = PR.D["mf"]
    fig, ax = _row(5)
    Ad = np.stack([unit(E.steer(t)) for t in f["az"][::10]], 1)
    ax[0].imshow(np.angle(Ad * np.exp(-1j * np.angle(Ad[:1]))), cmap="twilight", aspect="auto", extent=(-85, 85, 5.5, .5), interpolation="nearest"); ax[0].set_xlabel("one column per angle [deg]", fontsize=8); ax[0].set_ylabel("antenna", fontsize=8)
    _curve(ax[1], f["az"], f["g0"] / f["g0"].max(), yl=(0, 1.15))
    lin = lambda k: 10 ** ((f["pw"][k] - f["pw"][k].max()) / 10)
    _curve(ax[2], f["az"], lin(0), yl=(0, 1.15)); _curve(ax[3], f["az"], lin(4), yl=(0, 1.15)); _curve(ax[4], f["az"], lin(len(f["pw"]) - 1), yl=(0, 1.35), xl=(-80, -20))
    ax[4].plot(f["raw"], [1.1] * len(f["raw"]), "v", ms=9, color=PAL[2], mec=INK)
    _names(ax, ["phases of the columns", "start: the beamscan", "row powers after layer 1", "after layer 5", f"after layer {len(f['pw'])}: {dg(f['raw'][0])}, {dg(f['raw'][1])}"])
    PR._save(fig, "bd_mfocuss")


def bd_mft():
    t, nu = PR.D["mft"], PR.DD["music"]["nu"]
    fig, ax = _row(4)
    ax[0].bar(range(1, 6), nu / nu.sum(), color=PAL[0], hatch="//", edgecolor=INK); ax[0].set_yscale("log"); ax[0].set_xlabel("direction, strongest first", fontsize=8)
    ax[1].plot(t["lam_h"], t["p_h"], "s", ms=9, mfc="white", mec=PAL[2], mew=2, label="one fixed setting"); ax[1].plot(t["lam_t"], t["p_t"], "D", ms=9, color=PAL[1], mec=INK, label="picked for this scene")
    ax[1].set_xscale("log"); ax[1].set_xlim(1e-4, 1e-2); ax[1].set_ylim(-.05, .55); ax[1].set_xlabel(r"$\hat\lambda$", fontsize=8); ax[1].set_ylabel(r"$\hat p$", fontsize=8); ax[1].legend(loc="upper left", fontsize=7.5)
    ax[2].semilogy(range(1, len(t["live"]) + 1), t["live"], "-o", ms=3, color=PAL[0]); ax[2].set_xlabel("layer", fontsize=8)
    _ends(ax[3], t["est_t"])
    _names(ax, ["one feature: shares of the power", "the network's two outputs", "rows still alive", "the angles found"])
    PR._save(fig, "bd_mft")


def bd_iaa():
    z, x = PR.D["iaa"], PR.D["x2"]
    Ad = np.stack([unit(E.steer(t)) for t in z["az"]], 1)
    fig, ax = _row(5)
    _curve(ax[0], z["az"], np.full(len(z["az"]), 1.0), yl=(0, 2), t=False)
    R0 = Ad @ Ad.conj().T / len(z["az"])
    _img(ax[1], np.abs(R0), vmin=0)
    g = int(np.argmax(z["maps"][0]))
    a, Ri = Ad[:, g], np.linalg.inv(R0)
    al = a.conj() @ Ri @ x / np.vdot(a, Ri @ a).real
    ax[2].bar(range(1, 9), np.abs(al), color=PAL[0], hatch="//", edgecolor=INK); ax[2].set_xlabel("snapshot", fontsize=8)
    for i, k in enumerate((0, len(z["maps"]) - 1)):
        v = 10 ** ((z["maps"][k] - z["maps"][k].max()) / 10)
        for a in ax[3:5]:
            if a is ax[3] or i:
                _curve(a, z["az"], v, i, yl=(0, 1.35), xl=(-85, 5), step=80)
    ax[4].plot(z["raw"], [1.08] * len(z["raw"]), "v", ms=9, color=PAL[2], mec=INK)
    _names(ax, ["the same power everywhere", "its covariance, sizes", f"signal fitted at {dg(z['az'][g])}", f"after pass 1 and {len(z['maps'])}", f"one group: {dg(z['raw'][0])}"])
    PR._save(fig, "bd_iaa")


def bd_du():
    u = PR.DD["du"]
    k = np.arange(1, len(u["lam"]) + 1)
    fig, ax = _row(5)
    for a, (l, p) in ((ax[0], ("lam0", "p0")), (ax[1], ("lam", "p"))):
        a.semilogy(k, u[l], color=PAL[0], lw=1.6, marker=MK[0], markevery=8, ms=4, label=r"$\lambda_k$"); a.semilogy(k, u[p], color=PAL[1], lw=1.6, marker=MK[1], markevery=8, ms=4, label=r"$p_k$")
        a.set_ylim(min(u["lam"].min(), u["lam0"].min()) / 2, 3); a.set_xlabel("layer", fontsize=8); a.legend(loc="center right", fontsize=8)
    ax[2].semilogy(range(1, len(u["live"]) + 1), u["live"], "-o", ms=3, color=PAL[0]); ax[2].set_xlabel("layer", fontsize=8)
    v = u["pw"][-1]
    _curve(ax[3], u["az"], np.maximum(v - v.max(), -60), yl=(-60, 12), xl=(-75, -20), step=60); ax[3].plot(u["raw"], [3] * len(u["raw"]), "v", ms=8, color=PAL[1], mec=INK)
    _ends(ax[4], u["est"])
    _names(ax, ["from MFOCUSS tuned: flat", "after the learned shifts", "rows still alive", f"row power [dB]: {dg(np.sort(u['raw'])[0])}, {dg(np.sort(u['raw'])[1])}", "after the refine"])
    PR._save(fig, "bd_du")


def ssn_refined():
    """SubspaceNet's angles after the ML refine from two starts, the better fit kept."""
    x = PR.D["x2"]
    c = [np.sort(E.ml_ap_doa(x, 2, seeds=np.asarray(s, float), local=True)) for s in (PR.D["ssn"]["raw"], PR.DD["music"]["raw"])]
    return max(c, key=fit_share)


def bd_ssn():
    s, d = PR.D["ssn"], PR.DD["ssn"]
    fig, ax = _row(5)
    _img(ax[0], np.concatenate([np.pad(v, ((0, 0), (0, 1)), constant_values=np.nan) for v in s["lagabs"][:3]], 1), vmin=0)
    a = ax[1]
    for i, h in enumerate((1.5, 1.05, .6, .6, 1.05, 1.5)):
        a.add_patch(Rectangle((.15 + .45 * i, 1 - h / 2), .3, h, fc="#cfe2f8" if i < 3 else "#fbd3bb", ec=INK, lw=.9))
    blank(a, (0, 2.95), (0, 2))
    i = np.arange(1, 6)
    ax[2].semilogy(i, d["ev_b"], "-o", color=PAL[0], ms=5, label="measured"); ax[2].semilogy(i, d["ev_z"] / np.sum(d["ev_z"]), "-s", color=PAL[1], ms=5, label="repaired"); ax[2].legend(loc="upper right", fontsize=7.5); ax[2].set_xlabel("direction, strongest first", fontsize=8)
    raw = np.sort(s["raw"])
    _ends(ax[3], raw); ax[3].set_xlim(min(-75, raw.min() - 12), max(-20, raw.max() + 12)); _ends(ax[4], ssn_refined())
    _names(ax, ["lags 0, 1 and 2, sizes", "squeeze, then expand", "power along each direction", "its own angles", "after the refine"])
    PR._save(fig, "bd_ssn")


def _ms(a, mu, sig):
    for i, j in enumerate(np.argsort(mu)):
        a.errorbar(mu[j], .5, xerr=sig[j], fmt=MK[i], color=PAL[i], ms=8, capsize=4); a.text(mu[j], .68, dg(mu[j]), ha="center", fontsize=8.5)
    PR._truth(a, PR.D["gt2"], label=False); a.set_ylim(0, 1); a.set_yticks([]); a.set_xlim(-75, -20); a.set_xlabel(r"$\theta$ [deg]", fontsize=8)


def bd_dfm():
    z = PR.D["dfm"]
    fig, ax = _row(5)
    v = np.abs(z["Z"]).max()
    _img(ax[0], z["Z"], "RdBu_r", vmin=-v, vmax=v); ax[0].set_ylabel("13 tokens", fontsize=8); ax[0].set_xlabel("10 numbers each", fontsize=8)
    _img(ax[1], z["att"][0], vmin=0); ax[1].set_ylabel("asks", fontsize=8); ax[1].set_xlabel("answers", fontsize=8)
    _img(ax[2], z["cross"][-1].mean(0), vmin=0); ax[2].set_ylabel("2 sources ask", fontsize=8); ax[2].set_xlabel("13 tokens answer", fontsize=8)
    _ms(ax[3], z["mu"], z["sig"]); _ends(ax[4], np.sort(z["est"]))
    _names(ax, ["the input table", "who listens to whom", "where each source looks", "angle and doubt", "final angles"])
    PR._save(fig, "bd_dfm")


def bd_lite():
    l = PR.DD["lite"]
    fig, ax = _row(3)
    _img(ax[0], l["att"][0, 0], vmin=0); ax[0].set_ylabel("token asks", fontsize=8); ax[0].set_xlabel("token answers", fontsize=8)
    _ms(ax[1], l["mu"], l["sig"]); _ends(ax[2], np.sort(l["est"]))
    _names(ax, ["attention, first layer, first head", "the network's angles and doubts", "after the readout"])
    PR._save(fig, "bd_lite")


def bd_swin():
    w = PR.D["swin"]
    fig, ax = _row(7)
    for i in range(3):
        ax[0].plot(w["az"], w["inp"][i], color=PAL[i], lw=1.2, marker=MK[i], markevery=35, ms=3, label=("beamscan", "MVDR", "MUSIC")[i])
    ax[0].set_ylim(-.95, .75); ax[0].legend(loc="upper right", fontsize=6.5); ax[0].set_xlabel(r"$\theta$ [deg]", fontsize=8)
    _img(ax[1], w["inp"][:, 40:72], vmin=-1, vmax=.1); ax[1].set_xlabel("32 bins, 4 numbers each", fontsize=8)
    for a, k in ((ax[2], 0), (ax[3], 1)):
        _img(a, w["att"][k]["w"][40:72, 40:72], vmin=0)
    ax[4].bar((1, 2, 3), w["stage_len"], color=PAL[0], hatch="//", edgecolor=INK); ax[4].set_xlabel("stage", fontsize=8); ax[4].set_xticks([1, 2, 3])
    ax[5].plot(w["tok"], w["pres"], "-o", ms=2.5, lw=1.1, color=PAL[0]); PR._truth(ax[5], PR.D["gt2"], label=False); ax[5].set_xlabel(r"$\theta$ [deg]", fontsize=8); ax[5].set_ylim(0, 1)
    _ends(ax[6], np.sort(w["est"])); ax[6].set_xlim(-85, -15)
    _names(ax, ["three spectra", "the strip", "inside windows", "shifted windows", "tokens per stage", "a source here?", "final angles"])
    PR._save(fig, "bd_swin")


FIGS = [x_path, x_turn, x_wave, x_outer, x_db, x_covph, x_ls, x_lsparts, x_bestsig, x_guesses, x_bell, x_surprise, x_noiseml, x_echo, x_fine, x_map, x_rms, x_align, x_post, x_bellfit, x_mirror, x_leftover, x_minmax, x_share, x_aper,
        x_plane, x_pairs, x_geo, x_f2, x_moves, x_jump, x_cloud, x_perp, x_cohev, x_dict, x_price, x_keep, x_gain, x_solve2, x_pnorm, x_three, x_net, x_iaaw, x_iaahw,
        x_climb, x_wrho, x_dumap, x_unroll, x_lista, x_logit, x_show, x_cos, x_es, x_xi, x_shift, x_psd, x_soft, x_tok, x_attv, x_enc, x_declayer, x_outs, x_dfmbell, x_nll, x_prices_dfm, x_prices_lite, x_sbell,
        x_beta, x_who, x_mvdr, x_mvsp, x_bins, x_win, x_roll, x_tree, x_bce, x_swerr, x_kplus,
        bd_ml, bd_ml2d, bd_mlap, bd_ref, bd_music, bd_mfocuss, bd_mft, bd_iaa, bd_du, bd_ssn, bd_dfm, bd_lite, bd_swin]     # x_neuron needs the toy run


def draw():
    for f in FIGS:
        with plt.rc_context(PR.RC):
            f()
