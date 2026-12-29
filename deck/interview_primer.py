"""Beginner primers for every algorithm of the interview decks (Task 76, 2026-12-26). Both variants.

The user (2026-12-26): "summarize it in a way that even a basic EE student who knows algebra and the basic neural
networks will understand what is the flow of DOA Swin and the purpose in each step ... with full equation derivation
and block diagrams and plots and explanation ... this should be in the interview presentations. Do the same process to
each one of the algorithms." Approved with the papers recommended in the design (Swin: Liu et al. 2021, arXiv
2103.14030; the others: their classic papers, or our own code where no paper exists).

Each Part 2 section opens with its primer, numbered <section>.P1, .P2, ...: the paper and its idea (with a picture),
the flow in plain words (boxes, the purpose of each, the data on the arrows), one slide per step (a derivation line
by line, its purpose, what breaks without it, a plot from the real run), a worked example with the scene's own
numbers, and the paper's claims against our bench. DoA-Swin (2.14, tried and dropped) is the primer alone, plus its
pseudocode. Arrays: deck/interview_primer_data.py (interview_primer.pkl) and the deep-dive cache (interview_deep.pkl).
Every symbol shown is in the slide's legend; a symbol keeps one meaning deck-wide (init asserts it).
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import interview_primer_data as PD
import interview_deep_data as DDM
import interview_sizes as ZS

IV = A = B = C = None              # the builder module, the algorithm deck, the base deck, the compact deck (init)
D = DD = FIGD = None               # the primer data, the deep-dive data, the figure folder (init)
SPECS = {}                         # section key -> its primer
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#008a17", "#ee7fac", "#ec4647"]
MK = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, GRAY = "#1C2129", "#5B6370"
RC = {"font.size": 10, "axes.titlesize": 10, "legend.fontsize": 8, "axes.grid": False}
FIG_W, FIG_H = 4.6, 3.0
FIG_DPI = 200
FIG_MAX_H = 3.25                   # a step slide's plot height at most [in]
STEP_PT = 15                       # derivation lines
BUL = 13                           # bullets
GAP = 0.11                         # between derivation lines
PAPER_PT = 14
PURPOSE_PT = 11                    # the flow slide's purpose lines
ZOOM = 25.0                        # plots of the pair scene show the truths +- this [deg]
DB_FLOOR = -40.0                   # dB plots: values below this are drawn at it
MARK_EVERY = 60                    # one marker per this many grid points on the 0.1-deg spectra


# ================================================================ symbols (new keys only; one meaning each, deck-wide)
def _syms():
    z = DD["music"]
    N, T, G = D["x2"].shape[0], D["x2"].shape[1], D["mf"]["G"]
    mat = lambda r, c, a, b: r"$%s\times %s=%d\times%d$" % (r, c, a, b)
    S, OP = ZS.SCALAR, ZS.OP
    sw = D["swin"]
    return {
        "Gc": (r"G_{\mathrm{ML}}", "number of grid angles inside the cone", "--", S),
        # beamscan
        "pr_y": (r"y_t(\theta)", r"beam output at snapshot $t$: $\tilde{\mathbf a}(\theta)^H\mathbf x_t$", "--", S),
        "pr_res": (r"\mathcal R(\theta)", r"power the one-source fit leaves unexplained, per snapshot", "power", S),
        "pr_a1": (r"\alpha_t", r"waveform of the one source at snapshot $t$", "--", S),
        "pr_ahat": (r"\hat\alpha_t", r"least-squares waveform of one source at snapshot $t$", "--", S),
        "pr_BP": (r"\mathrm{BP}(\theta;\theta_0)", r"beam pattern $|\tilde{\mathbf a}(\theta)^H\tilde{\mathbf a}(\theta_0)|^2$:"
                  r" 1 at $\theta=\theta_0$", "--", S),
        "pr_th0": (r"\theta_0", "look angle of a beam pattern", "deg", S),
        # eigen, trace, softmax, sigmoid (the same text as the Full deck's deep-dive keys, so one meaning)
        "pr_Es": (r"\mathbf E_s", r"signal eigenvectors: the $M$ of largest eigenvalue", "--", mat("N", "M", N, 2)),
        "pr_tr": (r"\operatorname{tr}", "trace: the sum of the diagonal", "--", OP),
        "pr_sm": (r"\operatorname{softmax}", r"$e^{z_i}/\sum_j e^{z_j}$ along a row: positive weights that sum to 1", "--", OP),
        "pr_sigm": (r"\operatorname{sigmoid}", r"$1/(1+e^{-u})$: maps any number into $(0,1)$", "--", OP),
        "pr_Rnot": (r"\mathbf R_{\eta,\bar g}", r"$\mathbf R_\eta$ without atom $g$: what atom $g$ sees as interference", "--",
                    mat("N", "N", N, N)),
        "pr_agt": (r"\alpha_{g,t}", r"waveform of atom $g$ at snapshot $t$ (unknown)", "--", S),
        "pr_ahg": (r"\hat\alpha_{g,t}", r"waveform estimate of atom $g$ at snapshot $t$", "--", S),
        # sparse recovery and unfolding
        "pr_Jp": (r"\mathcal J_p(\mathbf B)", r"diversity $\sum_g\lVert\mathbf B_{g,:}\rVert^{p}$: small when few rows are non-zero",
                  "--", S),
        "pr_bk": (r"\mathbf b^{(k)}", r"sparse estimate after iteration $k$ (one snapshot)", "--", mat("G", "1", G, 1)),
        "pr_We": (r"\mathbf W_{\mathrm e},\ \mathbf W_{\mathrm t}", "LISTA's learned input and feedback matrices", "--",
                  r"$G\times N$, $G\times G$"),
        "pr_Sk": (r"\mathcal S_k", r"soft threshold of iteration $k$: shrinks each entry toward 0", "--", OP),
        "pr_es": (r"\epsilon_{\mathrm s}", "gradient step size of ISTA", "--", S),
        # subspace net
        "pr_uv": (r"\mathbf u", r"any complex vector of length $N$ (in a proof)", "--", mat("N", "1", N, 1)),
        # attention (DoAFormer, Swin)
        "pr_tok": (r"R_n,\ x_t", r"token names in the plots: covariance row $n$; snapshot $t$", "--", "one token each"),
        "pr_nn": (r"n,\ n'", "token indices: a query token and a key token", "--", S),
        "pr_qkv": (r"\mathbf q_n,\ \mathbf k_{n'},\ \mathbf v_{n'}", r"query of token $n$; key and value of token $n'$", "--",
                   r"$d_h\times1$ each"),
        "pr_hn": (r"\mathbf h_n", r"embedded token $n$ (step 2), as a column", "--", mat("d", "1", D["dfm"]["d"], 1)),
        "pr_e": (r"e_{nn'}", r"score: how well key $n'$ matches query $n$", "--", S),
        "pr_A": (r"\mathcal A_{nn'}", r"attention weight of token $n$ on token $n'$; each row sums to 1", "--", S),
        "pr_o": (r"\mathbf o_n", r"attention output of token $n$: a weighted average of values", "--", r"$d_h\times1$"),
        "pr_post": (r"\Pr(\boldsymbol\theta\mid\mathbf X)", "posterior: probability of the angles given the data", "--", S),
        "pr_lik": (r"\Pr(\mathbf X\mid\boldsymbol\theta)", "likelihood of the data for these angles", "--", S),
        "pr_prior": (r"\Pr(\boldsymbol\theta)", r"prior from the network: Gaussian around $\mu_m$, width $\sigma_m$", "--", S),
        # DoA-Swin
        "pr_Lt": (r"L_{\mathrm t}", "tokens along the angle axis in one stage", "tokens", S),
        "pr_Lw": (r"L_w", "window length", "tokens", r"$%d$" % sw["window"]),
        "pr_cost": (r"\operatorname{cost}", "multiply-adds of one attention layer", "--", OP),
        "pr_sMV": (r"s_{\mathrm{MV}}(\theta)", "MVDR (Capon) power spectrum", "power", S),
        "pr_sbar": (r"\bar s_1,\ \bar s_2,\ \bar s_3", r"beamscan, MVDR, MUSIC in dB below their peak, clipped at $-%g$, over %g"
                    % (sw["floor_db"], sw["floor_db"]), "--", r"$1\times%d$ each" % sw["n_bins"]),
        "pr_QKV": (r"\mathbf Q,\ \mathbf K,\ \mathbf V", "queries, keys and values of one window and head: a row per token",
                   "--", r"$L_w\times d_h$ each"),
        "pr_brel": (r"\mathbf b_{\mathrm{rel}}", "learned bias per relative offset and head, added to the scores", "--",
                    r"$(2L_w-1)\times1$"),
        "pr_Msh": (r"\mathbf M_{\mathrm{sh}}", r"shift mask: $0$ inside one region, $-\infty$ across regions", "--",
                   r"$L_w\times L_w$"),
        "pr_roll": (r"\operatorname{roll}", "cyclic shift of the tokens by half a window", "--", OP),
        "pr_WMSA": (r"\operatorname{W\text{-}MSA},\ \operatorname{SW\text{-}MSA}", "attention within windows; within shifted windows",
                    "--", OP),
        "pr_Phi": (r"\boldsymbol\Phi^{(l)},\ \hat{\boldsymbol\Phi}^{(l)}", r"token features after block $l$; after its attention half",
                   "--", r"$L_{\mathrm t}\times d$"),
        "pr_l": (r"l", "block index", "--", S),
        "pr_Wm": (r"\mathbf W_{\mathrm m}", r"merge projection: two neighbours' $2d$ values to $d$", "--", mat("d", "2d", sw["dim"], 2 * sw["dim"])),
        "pr_thb": (r"\bar\theta", "centre azimuth of a last-stage token", "deg", S),
        "pr_pres": (r"\mathrm{pres}(\bar\theta)", r"presence: probability that the token at $\bar\theta$ holds a source", "--", S),
        "pr_off": (r"\mathrm{off}(\bar\theta)", r"offset of the source from the token's centre", "deg", S),
        "pr_musb": (r"\mu(\bar\theta),\ \sigma(\bar\theta)", r"angle and uncertainty the token at $\bar\theta$ proposes", "deg", S),
        "pr_bce": (r"\mathcal L_{\mathrm{BCE}}", "binary cross-entropy of the presence against its 0/1 target", "--", S),
        "pr_gtok": (r"\mathbf g", r"step C's covariance token: one extra row that every window reads", "--", r"$1\times d$"),
    }


def _check_meanings(keys):
    """One TeX symbol, one meaning: every primer key against every key of the deck's table."""
    by = {}
    for k, v in A.SYM.items():
        by.setdefault(v[0].replace(" ", ""), set()).add(v[1])
    bad = {k: by[A.SYM[k][0].replace(" ", "")] for k in keys if len(by[A.SYM[k][0].replace(" ", "")]) > 1}
    assert not bad, f"primer: one TeX symbol with several meanings: {bad}"


# ================================================================ figures (from the cached real runs)
def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGD / f"{name}.png", dpi=FIG_DPI)
    plt.close(fig)


def _ax(w=FIG_W, h=FIG_H):
    return plt.subplots(figsize=(w, h))


def _truth(ax, gt, label=True):
    for i, t in enumerate(np.atleast_1d(gt)):
        ax.axvline(t, color=GRAY, ls="--", lw=1.1, label=r"truth $\theta^\ast$" if (label and i == 0) else None)


def _db(v):
    v = np.asarray(v, float)
    return np.maximum(10 * np.log10(np.maximum(v / v.max(), 1e-30)), DB_FLOOR)


def _zoom(ax, gt):
    ax.set_xlim(max(-85, np.min(gt) - ZOOM), min(85, np.max(gt) + ZOOM))


def fig_ml_idea():
    m = D["ml"]
    fig, ax = _ax()
    ax.plot(m["az"], _db(m["s1"]), color=PAL[0], lw=1.6, marker=MK[0], markevery=MARK_EVERY, ms=5, label=r"$s(\theta)$")
    _truth(ax, D["gt1"])
    ax.plot(m["est1"], [0] * len(m["est1"]), "v", color=PAL[1], ms=9, label=r"peak $\to\hat\theta_m$")
    ax.set_xlim(-85, 85); ax.set_ylim(DB_FLOOR + 20, 2)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$s(\theta)$ [dB below peak]"); ax.legend(loc="lower left")
    _save(fig, "ml_idea")


def fig_ml_phase():
    m = D["ml"]
    n = np.arange(1, len(next(iter(m["ph"].values()))) + 1)
    fig, ax = _ax()
    q = IV.SP / IV.WL
    for i, (t, ph) in enumerate(m["ph"].items()):
        ideal = 360 * q * np.sin(np.deg2rad(t)) * (n - 1)
        ax.plot(n, ph, marker=MK[i], color=PAL[i], lw=1.4, ms=7, label=rf"table, $\theta={t:.1f}^\circ$")
        ax.plot(n, ideal, ls="--", marker=MK[i], mfc="white", color=PAL[i], lw=1.0, ms=6,
                label=rf"ideal ramp, $\theta={t:.1f}^\circ$")
    ax.set_xticks(n); ax.set_xlabel(r"element $n$"); ax.set_ylabel(r"phase of $a_n(\theta)$ vs element 1 [deg]")
    ax.legend(loc="upper left", fontsize=7)
    _save(fig, "ml_phase")


def fig_ml_snap():
    m = D["ml"]
    fig, ax = _ax()
    ref = m["s1"].max()
    for t in range(m["y_pow"].shape[1]):
        ax.plot(m["az"], np.maximum(10 * np.log10(m["y_pow"][:, t] / ref), DB_FLOOR), color=PAL[0], lw=0.6, alpha=0.45,
                label=r"$|y_t(\theta)|^2/T^2$, one per snapshot" if t == 0 else None)
    ax.plot(m["az"], _db(m["s1"]), color=PAL[1], lw=2.0, marker=MK[1], markevery=MARK_EVERY, ms=5,
            label=r"their mean $s(\theta)$")
    _truth(ax, D["gt1"])
    ax.set_xlim(-85, 85); ax.set_ylim(DB_FLOOR + 15, 6)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel("[dB below the peak of the mean]"); ax.legend(loc="lower left")
    _save(fig, "ml_snap")


def fig_ml_resid():
    m = D["ml"]
    tr = m["trR"]
    fig, ax = _ax()
    ax.plot(m["az"], m["T"] ** 2 * m["s1"] / tr, color=PAL[0], lw=1.6, marker=MK[0], markevery=MARK_EVERY, ms=5,
            label=r"explained: $T^2 s(\theta)/\operatorname{tr}\hat{\mathbf R}$")
    ax.plot(m["az"], m["res"] / tr, color=PAL[1], lw=1.6, marker=MK[1], markevery=MARK_EVERY, ms=5,
            label=r"unexplained: $\mathcal R(\theta)/\operatorname{tr}\hat{\mathbf R}$")
    _truth(ax, D["gt1"])
    ax.set_xlim(-85, 85); ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"share of the received power"); ax.legend(loc="center left")
    _save(fig, "ml_resid")


def fig_ml_bp():
    m = D["ml"]
    fig, ax = _ax()
    ax.plot(m["az"], _db(m["bp"]), color=PAL[0], lw=1.6, marker=MK[0], markevery=MARK_EVERY, ms=5,
            label=rf"$\mathrm{{BP}}(\theta;\theta_0)$, $\theta_0={m['bp_at'] + 0.0:.0f}^\circ$")
    ax.plot(m["az"], _db(m["s2"]), color=PAL[1], lw=1.6, marker=MK[1], markevery=MARK_EVERY, ms=5,
            label=r"$s(\theta)$, two sources")
    _truth(ax, D["gt2"])
    ax.axhline(-3, color=PAL[2], ls=":", lw=1.2, label=r"$-3$ dB")
    ax.set_xlim(-85, 85); ax.set_ylim(-25, 2)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel("[dB below peak]"); ax.legend(loc="lower center", fontsize=7)
    _save(fig, "ml_bp")


def _surface(ax, mark_path=None):
    s = DD["surface"]
    g, fit, ok = s["grid"], s["fit"], s["ok"]
    Rres = np.where(ok, (s["trR"] - fit) / s["trR"], np.nan)
    im = ax.imshow(10 * np.log10(Rres.T), origin="lower", extent=[g[0], g[-1], g[0], g[-1]], cmap="viridis_r",
                   aspect="auto", vmin=-25, vmax=0)
    plt.colorbar(im, ax=ax, label=r"$1-F/\operatorname{tr}\hat{\mathbf R}$ [dB]")
    gt = D["gt2"]
    ax.plot(gt[0], gt[1], "*", ms=14, color="white", mec=INK, label=r"truth $(\theta^\ast_1,\theta^\ast_2)$")
    if mark_path is not None:
        p = np.array(mark_path)
        ax.plot(p[:, 0], p[:, 1], "-o", color=PAL[1], ms=5, lw=1.4, label="path of the updates")
    ax.set_xlabel(r"$\theta_1$ [deg]"); ax.set_ylabel(r"$\theta_2$ [deg]")


def fig_ml2d_idea():
    fig, ax = _ax(h=3.3)
    _surface(ax)
    e = D["ml2d"]["est"]
    ax.plot(e[0], e[1], "s", ms=8, mfc="none", mec=PAL[1], mew=2, label=r"best pair $\hat{\boldsymbol\theta}$")
    ax.set_xlim(-80, -10); ax.set_ylim(-60, 10); ax.legend(loc="upper left", fontsize=7)
    _save(fig, "ml2d_idea")


def fig_ml2d_bars():
    z = D["ml2d"]
    labels = ["one angle\n(beamscan peak)", "two angles\n(truth)", "two angles\n(ML-2D)"]
    vals = [1 - z["F1_peak"] / z["trR"], 1 - z["F_truth"] / z["trR"], 1 - z["F_est"] / z["trR"]]
    fig, ax = _ax()
    bars = ax.bar(labels, [100 * v for v in vals], color=[PAL[0], PAL[2], PAL[1]], edgecolor=INK)
    for b, h in zip(bars, ["//", "..", "xx"]):
        b.set_hatch(h)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, 100 * v, rf"{100 * v:.2f}\,\%", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel(r"unexplained power $1-F/\operatorname{tr}\hat{\mathbf R}$ [\%]")
    _save(fig, "ml2d_bars")


def fig_ml2d_cost():
    rows = [("ML (beamscan)", IV.ms(IV.ML_BS)), ("ML-AP", 1e3 * IV.TIMING["mlap"]["pair"]), ("ML-2D", IV.ms(IV.ML_2D))]
    fig, ax = _ax()
    bars = ax.bar([r[0] for r in rows], [r[1] for r in rows], color=[PAL[0], PAL[2], PAL[1]], edgecolor=INK)
    for b, h in zip(bars, ["//", "..", "xx"]):
        b.set_hatch(h)
    for b, (_, v) in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f} ms", ha="center", va="bottom", fontsize=9)
    ax.set_yscale("log"); ax.set_ylabel("time per two-source scene [ms]")
    _save(fig, "ml2d_cost")


def fig_mlap_idea():
    rows = D["mlap"]["rows"]
    path, cur = [], {}
    for r in rows:
        cur[r["k"]] = r["to"]
        if len(cur) == 2:
            path.append([cur[0], cur[1]])
    fig, ax = _ax(h=3.3)
    _surface(ax, mark_path=path)
    ax.set_xlim(-80, -10); ax.set_ylim(-60, 10); ax.legend(loc="upper left", fontsize=7)
    _save(fig, "mlap_idea")


def fig_mlap_proj():
    z = D["mlap"]
    fig, ax = _ax()
    ax.plot(z["grid"], _db(z["prof1"]), color=PAL[0], lw=1.6, marker=MK[0], markevery=MARK_EVERY, ms=5,
            label=r"source 1: $s(\theta)$")
    ax.plot(z["grid"], DDM.drawn(z["f2"], _db(z["f2"])), color=PAL[1], lw=1.6, marker=MK[1], markevery=MARK_EVERY, ms=5,
            label=r"source 2: $f_2(\theta)$, source 1 projected out")
    ax.axvline(z["first"], color=PAL[0], lw=2.0, alpha=0.5, label=rf"source 1 placed at ${z['first']:.1f}^\circ$")
    _truth(ax, D["gt2"])
    ax.set_xlim(-70, 70); ax.set_ylim(-25, 2)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel("[dB below own peak]"); ax.legend(loc="lower left", fontsize=7)
    _save(fig, "mlap_proj")


def fig_mlap_F():
    z = D["mlap"]
    F = np.array([r["F"] for r in z["rows"]]) / z["trR"]
    fig, ax = _ax()
    ax.plot(np.arange(1, len(F) + 1), 100 * (1 - F), "-o", color=PAL[0], ms=6, lw=1.6)
    for i, r in enumerate(z["rows"]):
        if r["step"] == "add" or r["sweep"] != z["rows"][i - 1]["sweep"]:          # a sweep's name stands at its first update
            ax.annotate("add" if r["step"] == "add" else f"sweep {r['sweep']}", (i + 1, 100 * (1 - F[i])), fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
    ax.margins(x=0.1, y=0.15); ax.set_yscale("log"); ax.set_xlabel("update"); ax.set_ylabel(r"unexplained $1-F/\operatorname{tr}\hat{\mathbf R}$ [\%]")
    _save(fig, "mlap_F")


def fig_ref_idea():
    mu, r = DD["music"], DD["refine"]
    fig, ax = _ax()
    ax.plot(mu["az"], np.maximum(mu["spec"] - mu["spec"].max(), DB_FLOOR), color=PAL[0], lw=1.6, marker=MK[0],
            markevery=MARK_EVERY, ms=5, label="MUSIC spectrum")
    ax.plot(r["seeds"], [0] * len(r["seeds"]), "o", ms=9, mfc="white", mec=PAL[1], mew=2, label="seed (MUSIC's peak)")
    ax.plot(r["est"], [-2] * len(r["est"]), "v", ms=9, color=PAL[2], label=r"refined $\hat\theta_m$")
    _truth(ax, D["gt2"]); _zoom(ax, D["gt2"]); ax.set_ylim(-30, 3)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel("[dB below peak]"); ax.legend(loc="lower left", fontsize=7)
    _save(fig, "ref_idea")


def fig_ref_climb():
    r = DD["refine"]
    last = [s for s in r["steps"] if s["step"] == "sweep"][-2:]
    fig, ax = _ax()
    for i, s in enumerate(last):
        f = np.asarray(s["f"], float)
        ax.plot(r["grid"], DDM.drawn(f, _db(f)), color=PAL[i], lw=1.5, marker=MK[i], markevery=MARK_EVERY, ms=5,
                label=rf"$f_{{{s['k'] + 1}}}(\theta)$, the other angle fixed")
        ax.plot(s["to"], 0, MK[i], ms=10, color=PAL[i], mec=INK)
    _truth(ax, D["gt2"]); ax.set_xlim(-70, 70); ax.set_ylim(-25, 2)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel("[dB below own peak]"); ax.legend(loc="lower left", fontsize=7)
    _save(fig, "ref_climb")


def fig_music_idea():
    mu = DD["music"]
    fig, ax = _ax()
    ax.plot(mu["az"], _db(mu["s"]), color=PAL[0], lw=1.6, marker=MK[0], markevery=MARK_EVERY, ms=5, label=r"beamscan $s(\theta)$")
    ax.plot(mu["az"], np.maximum(mu["spec"] - mu["spec"].max(), DB_FLOOR), color=PAL[1], lw=1.6, marker=MK[1],
            markevery=MARK_EVERY, ms=5, label=r"MUSIC $S_{\mathrm{MU}}(\theta)$")
    _truth(ax, D["gt2"]); ax.set_xlim(-85, 85); ax.set_ylim(-30, 2)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel("[dB below own peak]"); ax.legend(loc="lower left")
    _save(fig, "music_idea")


def fig_music_eig():
    nu = DD["music"]["nu"]
    M = len(D["gt2"])
    fig, ax = _ax()
    bars = ax.bar(np.arange(1, len(nu) + 1), nu, color=[PAL[1]] * M + [PAL[0]] * (len(nu) - M), edgecolor=INK)
    for b, h in zip(bars, ["xx"] * M + ["//"] * (len(nu) - M)):
        b.set_hatch(h)
    ax.set_yscale("log"); ax.set_xlabel(r"index $i$ (largest first)"); ax.set_ylabel(r"eigenvalue $\nu_i$")
    ax.bar([0], [0], color=PAL[1], hatch="xx", edgecolor=INK, label=rf"signal: $i\le M={M}$")
    ax.bar([0], [0], color=PAL[0], hatch="//", edgecolor=INK, label=r"noise: $i>M$")
    ax.set_xlim(0.4, len(nu) + 0.6); ax.legend(loc="upper right")
    _save(fig, "music_eig")


def fig_music_terms():
    mu = DD["music"]
    M = len(D["gt2"])
    terms = mu["terms"]
    fig, ax = _ax()
    for i in range(terms.shape[1]):
        ax.plot(mu["az"], terms[:, i], color=PAL[i], lw=1.1, marker=MK[i], markevery=MARK_EVERY, ms=4,
                label=rf"$|\mathbf e_{{{M + i + 1}}}^H\tilde{{\mathbf a}}(\theta)|^2$")
    ax.plot(mu["az"], terms.sum(axis=1), color=INK, lw=2.0, marker=MK[5], markevery=MARK_EVERY, ms=5,
            label=r"sum $=\lVert\mathbf E_n^H\tilde{\mathbf a}(\theta)\rVert^2$")
    _truth(ax, D["gt2"]); ax.set_yscale("log"); ax.set_xlim(-85, 85)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel("projection onto noise eigenvectors"); ax.legend(loc="lower right", fontsize=7)
    _save(fig, "music_terms")


def fig_music_coh():
    rk, mu = DD["rank"], DD["music"]
    fig, ax = _ax()
    for i, r in enumerate(rk["rhos"]):
        s = rk["spec"][r]
        ax.plot(mu["az"], np.maximum(s - s.max(), DB_FLOOR), color=PAL[i], lw=1.5, marker=MK[i], markevery=MARK_EVERY, ms=5,
                label=rf"$\varrho={r:g}$")
    _truth(ax, D["gt2"]); _zoom(ax, D["gt2"]); ax.set_ylim(-30, 2)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$S_{\mathrm{MU}}(\theta)$ [dB below peak]"); ax.legend(loc="lower left")
    _save(fig, "music_coh")


def fig_mf_idea():
    f = D["mf"]
    pw = f["pw"]
    sel = (f["az"] >= D["gt2"].min() - ZOOM) & (f["az"] <= D["gt2"].max() + ZOOM)
    fig, ax = _ax(h=3.2)
    im = ax.imshow(np.maximum(pw[:, sel] - pw.max(axis=1, keepdims=True), -60), aspect="auto", origin="lower",
                   extent=[f["az"][sel][0], f["az"][sel][-1], 0.5, len(pw) + 0.5], cmap="viridis")
    plt.colorbar(im, ax=ax, label=r"row power $\lVert\mathbf B_{g,:}\rVert^2/T$ [dB below layer peak]")
    for t in D["gt2"]:
        ax.axvline(t, color="white", ls="--", lw=1.1)
    ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel(r"layer $k$")
    _save(fig, "mf_idea")


def fig_mf_mn():
    f = D["mf"]
    fig, ax = _ax()
    ax.plot(f["az"], _db(f["mn"]), color=PAL[0], lw=1.6, marker=MK[0], markevery=MARK_EVERY, ms=5,
            label="one ridge solve (every weight 1)")
    last = 10 ** (f["pw"][-1] / 10)
    ax.plot(f["az"], _db(last), color=PAL[1], lw=1.6, marker=MK[1], markevery=MARK_EVERY, ms=5,
            label=rf"after {f['K_run']} reweighted layers")
    _truth(ax, D["gt2"]); ax.set_xlim(-85, 85); ax.set_ylim(DB_FLOOR, 2)
    ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel("row power [dB below peak]"); ax.legend(loc="lower left", fontsize=7)
    _save(fig, "mf_mn")


def fig_mf_live():
    f, du = D["mf"], DD["du"]
    fig, ax = _ax()
    ax.plot(np.arange(1, len(f["live"]) + 1), f["live"], "-o", color=PAL[0], ms=4, lw=1.4,
            label=rf"MFOCUSS: $\lambda_k={f['lam'][0]:.1g}$, $p_k={f['p'][0]:g}$")
    ax.axhline(len(D["gt2"]), color=GRAY, ls="--", lw=1.0, label=r"$M$ sources")
    ax.set_yscale("log"); ax.set_xlabel(r"layer $k$"); ax.set_ylabel("atoms still non-zero"); ax.legend(loc="upper right")
    _save(fig, "mf_live")


def fig_mf_layers():
    f = D["mf"]
    fig, ax = _ax()
    ks = [0, 2, 9, len(f["pw"]) - 1]
    for i, k in enumerate(ks):
        p = f["pw"][k]
        ax.plot(f["az"], np.maximum(p - p.max(), -60), color=PAL[i], lw=1.3, marker=MK[i], markevery=MARK_EVERY, ms=4,
                label=rf"layer $k={k + 1}$")
    _truth(ax, D["gt2"]); _zoom(ax, D["gt2"]); ax.set_ylim(-60, 3)
    ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel(r"$\lVert\mathbf B_{g,:}\rVert^2/T$ [dB below peak]")
    ax.legend(loc="lower left", fontsize=7)
    _save(fig, "mf_layers")


def fig_mft_scan():
    t = D["mft"]
    fig, ax = _ax()
    ax.plot(t["lams"], t["g"], "-o", color=PAL[0], ms=5, lw=1.5, label=rf"GOSPA at $p_k={t['p_t']:.2f}$")
    ax.plot(t["lam_t"], t["g_t"], "D", ms=10, color=PAL[1], mec=INK, label=rf"tuned pick $\lambda_k={t['lam_t']:.2g}$")
    ax.plot(t["lam_h"], t["g_h"], "s", ms=10, mfc="white", mec=PAL[2], mew=2,
            label=rf"fixed pair rule $\lambda_k={t['lam_h']:.1g}$, $p_k={t['p_h']:g}$")
    ax.set_xscale("log"); ax.set_xlabel(r"$\lambda_k$ (same in every layer)"); ax.set_ylabel("GOSPA on this scene [deg]")
    ax.legend(loc="upper left", fontsize=7)
    _save(fig, "mft_scan")


def fig_iaa_idea():
    z = D["iaa"]
    fig, ax = _ax()
    ax.plot(z["az"], np.maximum(z["s"] - z["s"].max(), DB_FLOOR), color=GRAY, lw=1.4, ls=":", label=r"beamscan $s(\theta)$")
    for i, k in enumerate([0, 1, 4, len(z["maps"]) - 1]):
        mp = z["maps"][k]
        ax.plot(z["az"], np.maximum(mp - mp.max(), DB_FLOOR), color=PAL[i], lw=1.4, marker=MK[i], markevery=MARK_EVERY, ms=4,
                label=f"after pass {k + 1}")
    _truth(ax, D["gt2"]); _zoom(ax, D["gt2"]); ax.set_ylim(-30, 2)
    ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel(r"$\eta_g$ [dB below peak]"); ax.legend(loc="lower left", fontsize=7)
    _save(fig, "iaa_idea")


def fig_iaa_dist():
    z = D["iaa"]
    fig, ax = _ax()
    ax.plot(np.arange(1, len(z["dist"]) + 1), z["dist"], "-s", color=PAL[0], ms=6, lw=1.5, label=r"mean $|\Delta\eta_g|^2$")
    ax.axhline(z["tol"], color=PAL[1], ls="--", lw=1.2, label=r"stop below $%s$" % _sci(D["iaa"]["tol"]))
    ax.set_yscale("log"); ax.set_xlabel("pass"); ax.set_ylabel(r"change of the power map"); ax.legend(loc="upper right")
    _save(fig, "iaa_dist")


def fig_du_idea():
    u = DD["du"]
    k = np.arange(1, len(u["lam"]) + 1)
    fig, ax = _ax()
    ax.plot(k, u["lam0"], ls="--", marker=MK[0], mfc="white", markevery=5, color=PAL[0], lw=1.2, label=r"$\lambda^0_k$ (anchor)")
    ax.plot(k, u["lam"], marker=MK[0], markevery=5, color=PAL[0], lw=1.8, label=r"$\lambda_k$ learned")
    ax.plot(k, u["p0"], ls="--", marker=MK[1], mfc="white", markevery=5, color=PAL[1], lw=1.2, label=r"$p^0_k$ (anchor)")
    ax.plot(k, u["p"], marker=MK[1], markevery=5, color=PAL[1], lw=1.8, label=r"$p_k$ learned")
    ax.set_yscale("log"); ax.set_xlabel(r"layer $k$"); ax.set_ylabel(r"value (inside $(0,1)$)"); ax.legend(loc="lower right", fontsize=7)
    _save(fig, "du_idea")


def fig_du_live():
    f, u = D["mft"], DD["du"]                       # MFOCUSS tuned's constant lambda, p: DU with every shift at zero
    fig, ax = _ax()
    ax.plot(np.arange(1, len(f["live"]) + 1), f["live"], "-o", color=PAL[0], ms=4, lw=1.3, label=r"MFOCUSS tuned (DU's anchor)")
    ax.plot(np.arange(1, len(u["live"]) + 1), u["live"], "-s", color=PAL[1], ms=4, lw=1.3, label="DU (learned schedule)")
    ax.axhline(len(D["gt2"]), color=GRAY, ls="--", lw=1.0, label=r"$M$ sources")
    ax.set_yscale("log"); ax.set_xlabel(r"layer $k$"); ax.set_ylabel("atoms still non-zero"); ax.set_ylim(top=6e4); ax.legend(loc="upper right")   # headroom: the key must not cover a curve
    _save(fig, "du_live")


def fig_ssn_idea():
    s = DD["ssn"]
    i = np.arange(1, len(s["ev_b"]) + 1)
    fig, ax = _ax()
    ax.plot(i, s["ev_b"], "-o", color=PAL[0], ms=7, lw=1.5, label=r"sample $\bar{\mathbf R}$ (trace 1)")
    ax.plot(i, s["ev_z"] / np.sum(s["ev_z"]), "-s", color=PAL[1], ms=7, lw=1.5, label=r"surrogate $\mathbf R_z$ (trace 1)")
    ax.set_yscale("log"); ax.set_xticks(i); ax.set_xlabel(r"index $i$"); ax.set_ylabel(r"eigenvalue (the $i$-th largest)")
    ax.legend(loc="upper right")
    _save(fig, "ssn_idea")


def fig_ssn_lags():
    s = D["ssn"]
    n = s["lagabs"].shape[0]
    fig, axs = plt.subplots(1, n, figsize=(FIG_W, 1.6))
    vmax = s["lagabs"].max()
    for t, ax in enumerate(axs):
        ax.imshow(s["lagabs"][t], cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title(rf"$|\mathbf R_\ell|$, $\ell={t}$", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    _save(fig, "ssn_lags")


def fig_ssn_perm():
    s = D["ssn"]
    fig, ax = _ax()
    lab = [r"order 1: $(\hat\theta_1,\hat\theta_2)$", r"order 2: $(\hat\theta_2,\hat\theta_1)$"]
    bars = ax.bar(lab, s["orders"], color=[PAL[0], PAL[1]], edgecolor=INK)
    for b, h in zip(bars, ["//", "xx"]):
        b.set_hatch(h)
    for b, v in zip(bars, s["orders"]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom")
    ax.set_ylim(0, 1.1 * max(s["orders"])); ax.set_ylabel(r"RMSPE of the raw angles [deg]")
    _save(fig, "ssn_perm")


def _tok_labels(N, T):
    return [rf"$R_{{{n}}}$" for n in range(1, N + 1)] + [rf"$x_{{{t}}}$" for t in range(1, T + 1)]


def fig_dfm_idea():
    z = D["dfm"]
    N, T = D["x2"].shape
    cw = z["cross"][-1].mean(axis=0)
    fig, ax = _ax(h=2.4)
    im = ax.imshow(cw, cmap="viridis", aspect="auto", vmin=0)
    plt.colorbar(im, ax=ax, label=r"$\mathcal A_{nn'}$")
    ax.set_yticks(range(cw.shape[0])); ax.set_yticklabels([rf"query $m={m + 1}$" for m in range(cw.shape[0])])
    ax.set_xticks(range(N + T)); ax.set_xticklabels(_tok_labels(N, T), rotation=90, fontsize=7)
    ax.set_xlabel("token")
    _save(fig, "dfm_idea")


def fig_dfm_att():
    z = D["dfm"]
    N, T = D["x2"].shape
    w = z["att"][0]
    fig, ax = _ax(h=3.3)
    im = ax.imshow(w, cmap="viridis", vmin=0)
    plt.colorbar(im, ax=ax, label=r"$\mathcal A_{nn'}$ (head 1, layer 1)")
    ax.set_xticks(range(N + T)); ax.set_xticklabels(_tok_labels(N, T), rotation=90, fontsize=7)
    ax.set_yticks(range(N + T)); ax.set_yticklabels(_tok_labels(N, T), fontsize=7)
    ax.set_xlabel(r"key token $n'$"); ax.set_ylabel(r"query token $n$")
    _save(fig, "dfm_att")


def fig_dfm_softmax():
    z = D["dfm"]
    N, T = D["x2"].shape
    e, a = z["scores"][0][0], z["att"][0][0]
    x = np.arange(N + T)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.4, 2.3), sharex=True)
    a1.bar(x, e, color=PAL[0], edgecolor=INK, hatch="//"); a1.set_ylabel(r"score $e_{1n'}$")
    a2.bar(x, a, color=PAL[1], edgecolor=INK, hatch="xx"); a2.set_ylabel(r"weight $\mathcal A_{1n'}$")
    a2.set_xticks(x); a2.set_xticklabels(_tok_labels(N, T), rotation=90, fontsize=8)
    a2.set_xlabel(r"key token $n'$ (query: token 1)")
    _save(fig, "dfm_softmax")


def fig_dfm_tokens():
    z = D["dfm"]
    N, T = D["x2"].shape
    fig, ax = _ax(h=3.0)
    im = ax.imshow(z["Z"], cmap="RdBu_r", aspect="auto", vmin=-np.abs(z["Z"]).max(), vmax=np.abs(z["Z"]).max())
    plt.colorbar(im, ax=ax, label="value")
    ax.set_yticks(range(N + T)); ax.set_yticklabels(_tok_labels(N, T), fontsize=7)
    ax.set_xticks(range(2 * N)); ax.set_xticklabels([rf"Re {i + 1}" for i in range(N)] + [rf"Im {i + 1}" for i in range(N)],
                                                     rotation=90, fontsize=7)
    ax.set_ylabel(r"token $\mathbf z_n$")
    _save(fig, "dfm_tokens")


def _mu_sig(ax, mu, sig, est, gt, lab):
    o = np.argsort(mu)
    for i, j in enumerate(o):
        ax.errorbar(mu[j], 1, xerr=sig[j], fmt="o", color=PAL[i], ms=8, capsize=4,
                    label=rf"network $\mu_m\pm\sigma_m$" if i == 0 else None)
    ax.plot(est, [0.5] * len(est), "v", ms=10, color=PAL[2], mec=INK, label=lab)
    _truth(ax, gt)
    ax.set_ylim(0, 2.0); ax.set_yticks([]); _zoom(ax, gt); ax.set_xlabel(r"$\theta$ [deg]")
    ax.legend(loc="upper left", fontsize=7)


def fig_dfm_dec():
    z = D["dfm"]
    fig, ax = _ax(h=2.2)
    _mu_sig(ax, z["mu"], z["sig"], z["est"], D["gt2"], r"MAP readout $\hat\theta_m$")
    _save(fig, "dfm_dec")


def fig_dfm_loss():
    z = D["dfm"]
    gt = D["gt2"]
    mu = np.sort(z["mu"])
    o = [float(np.sqrt(np.mean((mu - gt) ** 2))), float(np.sqrt(np.mean((mu[::-1] - gt) ** 2)))]
    fig, ax = _ax()
    bars = ax.bar([r"$\Pi$: $\mu_1\to\theta^\ast_1$", r"$\Pi$: $\mu_1\to\theta^\ast_2$"], o, color=[PAL[0], PAL[1]], edgecolor=INK)
    for b, h in zip(bars, ["//", "xx"]):
        b.set_hatch(h)
    for b, v in zip(bars, o):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom")
    ax.set_ylim(0, 1.1 * max(o)); ax.set_ylabel(r"RMSPE of $\mu_m$ [deg]")
    _save(fig, "dfm_loss")


def fig_lite_idea():
    l = DD["lite"]
    C_ = np.where(l["ok"], l["beta"] * l["fitL"] + l["prior"], np.nan)
    fig, ax = _ax(h=3.3)
    im = ax.imshow((C_ - np.nanmin(C_)).T, origin="lower", aspect="auto", cmap="viridis_r",
                   extent=[l["t1"][0], l["t1"][-1], l["t2"][0], l["t2"][-1]])
    plt.colorbar(im, ax=ax, label="MAP cost above its minimum")
    gt = D["gt2"]
    ax.plot(gt[0], gt[1], "*", ms=14, color="white", mec=INK, label=r"truth")
    mu = np.sort(l["mu"])
    ax.plot(mu[0], mu[1], "o", ms=9, mfc="none", mec=PAL[1], mew=2, label=r"network $(\mu_1,\mu_2)$")
    ax.plot(l["pick"][0], l["pick"][1], "s", ms=8, color=PAL[2], mec=INK, label=r"MAP pick $\hat{\boldsymbol\theta}$")
    ax.set_xlabel(r"$\theta_1$ [deg]"); ax.set_ylabel(r"$\theta_2$ [deg]"); ax.legend(loc="upper left", fontsize=7)
    _save(fig, "lite_idea")


def fig_lite_sigma():
    s = DD["sigma"]
    r, sg = np.abs(s["r"]).ravel(), s["sig"].ravel()
    fig, ax = _ax()
    ax.plot(sg, r, "o", ms=3, mfc="none", color=PAL[0], alpha=0.6, label=r"one source of one scene")
    lim = [0, np.percentile(np.r_[sg, r], 99)]
    ax.plot(lim, lim, "--", color=PAL[1], lw=1.2, label=r"$|\mu_m-\theta^\ast_m|=\sigma_m$")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel(r"$\sigma_m$ [deg]"); ax.set_ylabel(r"$|\mu_m-\theta^\ast_m|$ [deg]")
    ax.legend(loc="upper left")
    _save(fig, "lite_sigma")


def fig_lite_read():
    l = DD["lite"]
    fig, ax = _ax(h=2.2)
    _mu_sig(ax, l["mu"], l["sig"], l["est"], D["gt2"], r"MAP readout $\hat\theta_m$")
    _save(fig, "lite_read")


def _win_shade(ax, az, W, off=0, alpha=0.10):
    step = az[1] - az[0]
    edges = az[0] - step / 2 + step * (np.arange(0, len(az) + W, W) + off)
    for i in range(0, len(edges) - 1, 2):
        ax.axvspan(edges[i], edges[i + 1], color=PAL[3], alpha=alpha, lw=0)


def fig_swin_idea():
    w = D["swin"]
    fig, ax = _ax()
    _win_shade(ax, w["az"], w["window"])
    for i, lab in enumerate([r"$\bar s_1$ beamscan", r"$\bar s_2$ MVDR", r"$\bar s_3$ MUSIC"]):
        ax.plot(w["az"], w["inp"][i], color=PAL[i], lw=1.4, marker=MK[i], markevery=12, ms=4, label=lab)
    _truth(ax, D["gt2"])
    ax.set_xlim(D["gt2"].min() - 12, D["gt2"].max() + 12); ax.set_ylim(-1.05, 0.08)
    ax.set_xlabel(r"$\theta$ [deg]  (shaded: every other window of $L_w=%d$ bins)" % w["window"])
    ax.set_ylabel("input value"); ax.legend(loc="lower left", fontsize=7)
    _save(fig, "swin_idea")


def fig_swin_cost():
    w = D["swin"]
    L = np.logspace(1, 4, 60)
    d, W = w["dim"], w["window"]
    glob = 4 * L * d ** 2 + 2 * L ** 2 * d
    win = 4 * L * d ** 2 + 2 * W * L * d
    fig, ax = _ax()
    ax.plot(L, glob, color=PAL[1], lw=1.8, marker=MK[1], markevery=8, ms=5, label=r"global: $4L_{\mathrm t}d^2+2L_{\mathrm t}^2d$")
    ax.plot(L, win, color=PAL[0], lw=1.8, marker=MK[0], markevery=8, ms=5, label=r"windows: $4L_{\mathrm t}d^2+2L_wL_{\mathrm t}d$")
    ax.axvline(w["L0"], color=GRAY, ls="--", lw=1.1, label=rf"our first stage, $L_{{\mathrm t}}={w['L0']}$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"tokens $L_{\mathrm t}$"); ax.set_ylabel("multiply-adds")
    ax.legend(loc="upper left", fontsize=7)
    _save(fig, "swin_cost")


def fig_swin_input():
    w = D["swin"]
    fig, ax = _ax()
    labs = [r"$\bar s_1$ beamscan", r"$\bar s_2$ MVDR", r"$\bar s_3$ MUSIC", r"$\sin\theta$"]
    for i, lab in enumerate(labs):
        ax.plot(w["az"], w["inp"][i], color=PAL[i], lw=1.4, marker=MK[i], markevery=20, ms=4, label=lab)
    _truth(ax, D["gt2"]); ax.set_xlim(-72, 72)
    ax.set_xlabel(r"$\theta$ [deg] (one bin per $%g^\circ$)" % (w["az"][1] - w["az"][0])); ax.set_ylabel("channel value")
    ax.legend(loc="upper left", fontsize=7)
    _save(fig, "swin_input")


def _att_zoom(ax, k, title):
    w = D["swin"]
    az = w["az"]
    sel = np.flatnonzero((az >= D["gt2"][0] - 6) & (az <= D["gt2"][0] + 6))
    M_ = w["att"][k]["w"][np.ix_(sel, sel)]
    im = ax.imshow(M_, cmap="viridis", vmin=0, extent=[az[sel[0]], az[sel[-1]], az[sel[-1]], az[sel[0]]])
    ax.set_title(title, fontsize=9); ax.set_xlabel(r"key bin $\theta$ [deg]")
    return im


def fig_swin_watt():
    fig, ax = _ax(h=3.1)
    im = _att_zoom(ax, 0, r"block 1: $\operatorname{W\text{-}MSA}$ (mean of heads)")
    ax.set_ylabel(r"query bin $\theta$ [deg]")
    plt.colorbar(im, ax=ax, label="attention weight")
    _save(fig, "swin_watt")


def fig_swin_shift():
    fig, ax = _ax(h=3.1)
    im = _att_zoom(ax, 1, r"block 2: $\operatorname{SW\text{-}MSA}$, windows shifted")
    ax.set_ylabel(r"query bin $\theta$ [deg]")
    plt.colorbar(im, ax=ax, label="attention weight")
    _save(fig, "swin_shift")


def fig_swin_merge():
    w = D["swin"]
    fig, ax = _ax()
    st = np.arange(1, len(w["reach"]) + 1)
    bars = ax.bar(st, w["reach"], color=[PAL[0], PAL[2], PAL[1]], edgecolor=INK)
    for b, h in zip(bars, ["//", "..", "xx"]):
        b.set_hatch(h)
    for b, v, L in zip(bars, w["reach"], w["stage_len"]):
        ax.text(b.get_x() + b.get_width() / 2, v, rf"{v:.0f}$^\circ$" + "\n" + rf"$L_{{\mathrm t}}={L}$", ha="center",
                va="bottom", fontsize=8)
    ax.set_xticks(st); ax.set_xlabel("stage"); ax.set_ylabel(r"how far one token sees [deg]")
    ax.set_ylim(0, max(w["reach"]) * 1.35)
    _save(fig, "swin_merge")


def fig_swin_pres():
    w = D["swin"]
    fig, ax = _ax()
    ax.plot(w["tok"], w["pres"], "-o", color=PAL[0], ms=4, lw=1.3, label=r"$\mathrm{pres}(\bar\theta)$ (run 2)")
    ax.plot(w["tok"][w["tgt_k"]], [1.0] * len(w["tgt_k"]), "s", ms=9, mfc="white", mec=PAL[2], mew=2,
            label="training target: 1 here, 0 elsewhere")
    ax.plot(w["tok"][w["picks"]], w["pres"][w["picks"]], "D", ms=9, color=PAL[1], mec=INK, label=r"the $M$ picked tokens")
    _truth(ax, D["gt2"]); _zoom(ax, D["gt2"]); ax.set_ylim(0, 1.1)
    ax.set_xlabel(r"token centre $\bar\theta$ [deg]"); ax.set_ylabel("presence"); ax.legend(loc="center right", fontsize=7)
    _save(fig, "swin_pres")


def fig_swin_read():
    w = D["swin"]
    fig, ax = _ax(h=2.2)
    _mu_sig(ax, w["mu_tok"][w["picks"]], w["sig_tok"][w["picks"]], w["est"], D["gt2"], r"MAP readout $\hat\theta_m$")
    _save(fig, "swin_read")


def fig_swin_tok():
    w = D["swin"]
    fig, ax = _ax()
    ax.plot(w["tok"], w["pres"], "-o", color=PAL[0], ms=4, lw=1.3, label=r"run 2: spectra only")
    ax.plot(w["tok"], w["pres_c"], "-s", color=PAL[1], ms=4, lw=1.3, label=r"step C: plus covariance channels, token $\mathbf g$")
    _truth(ax, D["gt2"]); _zoom(ax, D["gt2"]); ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"token centre $\bar\theta$ [deg]"); ax.set_ylabel(r"$\mathrm{pres}(\bar\theta)$"); ax.legend(loc="upper right", fontsize=7)
    _save(fig, "swin_tok")


FIGS = [fig_ml_idea, fig_ml_phase, fig_ml_snap, fig_ml_resid, fig_ml_bp, fig_ml2d_idea, fig_ml2d_bars, fig_ml2d_cost,
        fig_mlap_idea, fig_mlap_proj, fig_mlap_F, fig_ref_idea, fig_ref_climb, fig_music_idea, fig_music_eig,
        fig_music_terms, fig_music_coh, fig_mf_idea, fig_mf_mn, fig_mf_live, fig_mf_layers, fig_mft_scan, fig_iaa_idea,
        fig_iaa_dist, fig_du_idea, fig_du_live, fig_ssn_idea, fig_ssn_lags, fig_ssn_perm, fig_dfm_idea, fig_dfm_att,
        fig_dfm_softmax, fig_dfm_tokens, fig_dfm_dec, fig_dfm_loss, fig_lite_idea, fig_lite_sigma, fig_lite_read,
        fig_swin_idea, fig_swin_cost, fig_swin_input, fig_swin_watt, fig_swin_shift, fig_swin_merge, fig_swin_pres,
        fig_swin_read, fig_swin_tok]


# ================================================================ content
deg = lambda v: f"{v:.1f}°"
degs = lambda vs: ", ".join(deg(v) for v in np.atleast_1d(vs))
UP = lambda s: s[0].upper() + s[1:]             # a scene name that starts a sentence
SCN1 = lambda: f"one-source scene (seed {D['seed1']}, {D['snr1']:.1f} dB)"
SCN2 = lambda: f"two-path scene (seed {D['seed2']}, {D['snr2']:.1f} dB)"


def st(title, lines, purpose, without, fig, cap, syms, extra=()):
    return dict(title=title, lines=lines, purpose=purpose, without=without, fig=fig, cap=cap, syms=syms, extra=list(extra))


def _sci(v):
    """A number as LaTeX powers of ten: 1e-06 -> 10^{-6}, 9e-11 -> 9\\times10^{-11}."""
    m, e = f"{v:.0e}".split("e")
    return (r"10^{%d}" if m == "1" else m + r"\times10^{%d}") % int(e)


def _half_width(az, v):
    """The width of the highest peak at half its power [deg]; v is in dB."""
    i = int(np.argmax(v))
    below = np.flatnonzero(np.asarray(v) <= v[i] - 10 * np.log10(2))
    return float(az[below[below > i].min()] - az[below[below < i].max()])


def _specs():
    I = IV.I
    pair, single, ms = IV.pair, IV.single, IV.ms
    g2 = IV.g2
    gt1, gt2 = D["gt1"], D["gt2"]
    N, T = D["x2"].shape
    M2 = len(gt2)
    ml, z2, ap, mf, mft, iaa = D["ml"], D["ml2d"], D["mlap"], D["mf"], D["mft"], D["iaa"]
    mu, du, rf, lt, ss = DD["music"], DD["du"], DD["refine"], DD["lite"], D["ssn"]
    dfm, sw = D["dfm"], D["swin"]
    apchk = A.J("ml_ap_check.json")
    q = IV._tried_counts()
    errs = lambda est: " and ".join(deg(v) for v in np.abs(np.sort(est) - gt2))       # per-source error, pair scene
    P = {}

    # ---------------------------------------------------------------- 2.1 ML (beamscan)
    P["ml"] = dict(
        paper=[("Paper:", "Bartlett (1948) steered a beam and measured its power."),
               ("Then:", "Stoica and Nehorai (1989): for one source, the beam's peak is the ML estimate."),
               ("Problem:", "find the angle of one plane wave from five noisy antennas."),
               ("Idea:", "try every angle: line the phases up, add, measure the power. The strongest angle wins."),
               ("We kept:", f"the exact one-source ML on a {IV.GRID:g}° grid, with the array's own response table."),
               ("Legacy code adds:", "no answer if the scan peaks at the grid's end; a weak-peak filter.")],
        idea=("ml_idea", f"Beamscan of the {SCN1()}.", ["s", "theta", "that", "tstar"]),
        flow=[("Steer and sum", "line up the five phases for one angle, then add them"),
              ("Power per angle", "average the squared sum over the snapshots"),
              ("Skip the ends", "no answer if the maximum is at the grid's end"),
              ("Pick M peaks", "one peak per source, a least spacing apart"),
              ("Weak-peak filter", "meant to ignore peaks far below the strongest")],
        arrows=[r"$y_t(\theta)$", r"$s(\theta)$", r"$s(\theta)$", r"$\hat\theta_m$"],
        io=(r"$\mathbf X$, $N\times T=%d\times%d$" % (N, T), r"$\hat{\boldsymbol\theta}$, up to $M$ angles"),
        flow_syms=["X", "N", "T", "M", "pr_y", "s", "theta", "that", "thatv"],
        steps=[
            st("A delay is a phase",
               [r"\textbf{1. Path.} For $\theta>0$ the path to element $n$ is $(n-1)\Delta\sin\theta$ shorter: it hears the wave earlier.",
                r"\textbf{2. Phase.} A path of one wavelength $\Lambda$ turns the phase once: $2\pi$.",
                r"\textbf{3. So} element $n$ leads by $(n-1)\phi(\theta)$, with $\displaystyle\phi(\theta)=2\pi\frac{\Delta}{\Lambda}\sin\theta$.",
                r"\textbf{4. Steering vector.} $a_n(\theta)=e^{j(n-1)\phi(\theta)}$; stack them: $\mathbf a(\theta)$, $N\times1$.",
                r"\textbf{5. Snapshot.} $\mathbf x_t=\mathbf a(\theta)\,\alpha_t+\boldsymbol\varepsilon_t$: one waveform, phased per element.",
                r"\textbf{6. Real array.} Element patterns bend the ramp; the code reads $\mathbf a(\theta)$ from a table."],
               "the model that ties phases across the array to the angle.",
               "nothing links the data to the angle; no method can start.",
               "ml_phase", "Phase of the table's steering vector against element 1; dashed: the ideal ramp of step 4.",
               ["nel", "Dl", "theta", "Lw", "pic", "phi", "an", "j", "a", "N", "xt", "pr_a1", "epsv"]),
            st("Steer and sum: the beamformer",
               [r"\textbf{1. Steer.} Unit-norm weights $\tilde{\mathbf a}(\theta)=\mathbf a(\theta)/\lVert\mathbf a(\theta)\rVert$.",
                r"\textbf{2. Sum.} $y_t(\theta)=\tilde{\mathbf a}(\theta)^H\mathbf x_t$: each element's phase undone, then added.",
                r"\textbf{3. At the source,} $y_t=\lVert\mathbf a\rVert\,\alpha_t+$noise: all $N$ copies add in phase.",
                r"\textbf{4. Elsewhere} the phases disagree and the copies partly cancel.",
                r"\textbf{5. Power.} $\displaystyle\frac1T\sum_t|y_t(\theta)|^2=\tilde{\mathbf a}^H\Big(\frac1T\sum_t\mathbf x_t\mathbf x_t^H\Big)\tilde{\mathbf a}"
                r"=\tilde{\mathbf a}^H\hat{\mathbf R}\,\tilde{\mathbf a}$",
                r"\textbf{6. The code} divides by $T^2$ too: $s(\theta)=\tilde{\mathbf a}^H\hat{\mathbf R}\tilde{\mathbf a}/T^2$; the peak stays."],
               "one number per angle: the power a beam aimed there collects.",
               "N phases per snapshot, but no score to compare angles.",
               "ml_snap", f"Each snapshot's beam power and their mean, {SCN1()}.",
               ["at", "a", "pr_y", "pr_a1", "xt", "T", "R", "s", "theta", "tstar", "herm", "N"]),
            st("Why the peak is the ML answer",
               [r"\textbf{1. White Gaussian noise:} the most likely $\theta$ minimises $\sum_t\lVert\mathbf x_t-\tilde{\mathbf a}\,\hat\alpha_t\rVert^2$.",
                r"\textbf{2. Best waveform} for a fixed $\theta$ (least squares): $\hat\alpha_t=\tilde{\mathbf a}^H\mathbf x_t=y_t(\theta)$.",
                r"\textbf{3. Pythagoras:} $\lVert\mathbf x_t\rVert^2=|y_t|^2+\lVert\mathbf x_t-\tilde{\mathbf a}\,y_t\rVert^2$.",
                r"\textbf{4. Average:} $\mathcal R(\theta)=\operatorname{tr}\hat{\mathbf R}-\tilde{\mathbf a}^H\hat{\mathbf R}\tilde{\mathbf a}$.",
                r"\textbf{5. The first term} does not depend on $\theta$: minimum $\mathcal R$ $=$ maximum $s(\theta)$.",
                r"\textbf{6. Hence} the beamscan peak is the one-source ML estimate."],
               "it shows the simple beam is optimal for one source in white noise.",
               "the beamscan would be a heuristic with no guarantee.",
               "ml_resid", f"Explained and unexplained shares of the power: they add to 1. {UP(SCN1())}.",
               ["xt", "at", "pr_ahat", "pr_y", "pr_res", "pr_tr", "R", "s", "theta", "tstar", "T", "herm"]),
            st("The beamwidth limits close pairs",
               [r"\textbf{1. One source, no noise:} $\hat{\mathbf R}\propto\mathbf a(\theta^\ast)\mathbf a(\theta^\ast)^H$.",
                r"\textbf{2. Then} $s(\theta)\propto|\tilde{\mathbf a}(\theta)^H\tilde{\mathbf a}(\theta^\ast)|^2=\mathrm{BP}(\theta;\theta^\ast)$.",
                r"\textbf{3. Cauchy--Schwarz:} $\mathrm{BP}\le1$, equal only at $\theta=\theta^\ast$: the peak marks the source.",
                r"\textbf{4. Main lobe:} about $\theta_{\mathrm{Ray}}\approx\Lambda/L$ wide; here $%.0f^\circ$." % IV.RAY,
                r"\textbf{5. Two sources} closer than that: their lobes merge into one peak.",
                r"\textbf{6. On this pair} the beamscan shows one peak at $%.1f^\circ$." % ml["est2"][0]],
               "explains why one-angle methods miss close pairs.",
               "you would expect the beamscan to split any pair.",
               "ml_bp", f"Beam pattern at broadside, and the beamscan of the {SCN2()}.",
               ["R", "a", "at", "tstar", "s", "pr_BP", "pr_th0", "thR", "Lw", "L", "theta", "herm"])],
        example=dict(
            rows=[["Quantity", "Value", "Meaning"],
                  ["Snapshots, elements", f"{T}, {N}", "the data: 8 columns of 5 numbers"],
                  ["Total power (trace)", f"{ml['trR']:.1f}", "sum of the element powers"],
                  ["Peak of the beamscan", deg(ml["est1"][0]), f"truth {degs(gt1)}"],
                  ["Explained at the peak", f"{100 * T ** 2 * ml['s1'].max() / ml['trR']:.1f} %", "share one source explains"],
                  ["Explained at 0°", f"{100 * T ** 2 * ml['s1'][np.argmin(np.abs(ml['az']))] / ml['trR']:.1f} %",
                   "a wrong angle explains less"],
                  ["Error", f"{abs(ml['est1'][0] - gt1[0]):.2f}°", "from noise and the 0.1° grid"]],
            notes=[("Read:", "the explained share is largest at the source."),
                   ("Grid:", f"{IV.N_GRID:,} angles inside the cone, 0.1° apart."),
                   ("Pair scene:", f"one peak at {deg(ml['est2'][0])} for two sources {degs(gt2)}.")]),
        verdict=dict(
            rows=[["The source says", "Our bench shows"],
                  ["Exact ML for one source in white noise", f"one-source GOSPA {single(IV.ML_BS):.2f}°; best row {min(single(m) for m in I.ROWS):.2f}°"],
                  ["Resolution about one beamwidth", f"two-source GOSPA {pair(IV.ML_BS):.2f}°: pairs merge"],
                  ["Cheap: one pass over the grid", f"{ms(IV.ML_BS):.1f} ms per two-source scene"]],
            remember=["A delay across the array is a phase ramp.",
                      "Beam power is the one-source likelihood: its peak is the ML answer.",
                      "Pairs inside one beamwidth merge: the next methods fix that."]),
    )

    # ---------------------------------------------------------------- 2.2 ML-2D
    P["ml2d"] = dict(
        paper=[("Paper:", "Ziskind and Wax (1988); Stoica and Nehorai (1990): deterministic ML for several sources."),
               ("Problem:", "two sources inside one beam give one merged peak."),
               ("Idea:", "fit both angles together: the pair whose two steering vectors explain the most power."),
               ("We kept:", "the exact joint fit on every grid pair."),
               ("We changed:", "pairs closer than a least spacing are skipped; only local maxima of the fit compete.")],
        idea=("ml2d_idea", f"Unexplained power over all pairs, {SCN2()}.", ["F", "pr_tr", "R", "tstar", "thatv", "theta"]),
        flow=[("Fit every pair", "two steering vectors, least squares, all grid pairs"),
              ("Keep valid pairs", "both angles inside the cone and apart"),
              ("Local peaks", "only true local maxima of the fit"),
              ("Best pair", "the largest fit wins")],
        arrows=[r"$F(\theta_1,\theta_2)$", None, None],
        io=(r"$\mathbf X$, $N\times T=%d\times%d$" % (N, T), r"$\hat{\boldsymbol\theta}$, $M=2$ angles"),
        flow_syms=["X", "N", "T", "M", "F", "thatv", "theta"],
        steps=[
            st("Fit two steering vectors at once",
               [r"\textbf{1. Model:} $\mathbf x_t=\mathbf A\boldsymbol\alpha_t+\boldsymbol\varepsilon_t$, $\mathbf A=[\mathbf a(\theta_1)\ \mathbf a(\theta_2)]$, $N\times2$.",
                r"\textbf{2. Least squares:} set the gradient of $\lVert\mathbf x_t-\mathbf A\boldsymbol\alpha_t\rVert^2$ to zero.",
                r"\textbf{3. Normal equations:} $\mathbf A^H\mathbf A\,\hat{\boldsymbol\alpha}_t=\mathbf A^H\mathbf x_t\Rightarrow\hat{\boldsymbol\alpha}_t=\mathbf A^{+}\mathbf x_t$.",
                r"\textbf{4. Fitted part:} $\mathbf A\hat{\boldsymbol\alpha}_t=\mathbf P_A\mathbf x_t$; the rest is $\mathbf P_A^\perp\mathbf x_t$.",
                r"\textbf{5. Average residual:} $\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]=\operatorname{tr}\hat{\mathbf R}-F(\theta_1,\theta_2)$.",
                r"\textbf{6. ML pair:} $\hat{\boldsymbol\theta}=\arg\max F(\theta_1,\theta_2)$, $F=\operatorname{tr}[\mathbf P_A\hat{\mathbf R}]$."],
               "two angles share the work: each explains what the other cannot.",
               "a pair inside one beam stays one peak.",
               "ml2d_bars", f"Unexplained power: one angle vs two, {SCN2()}.",
               ["xt", "A", "a", "al", "epsv", "Apinv", "PA", "Pp", "pr_tr", "R", "F", "thatv", "theta", "N", "herm"]),
            st("The cost of searching every pair",
               [r"\textbf{1. Grid:} $%s$ angles in the cone, $%s^\circ$ apart." % (f"{IV.N_GRID:,}".replace(",", "{,}"), f"{IV.GRID:g}"),
                r"\textbf{2. Pairs:} $%s$ with $\theta_1<\theta_2$; each needs $F$." % f"{IV.N_PAIRS2D:,}".replace(",", "{,}"),
                r"\textbf{3. Each $F$:} a $2\times2$ solve and products with $\hat{\mathbf R}$.",
                r"\textbf{4. Three sources} would need about $G_{\mathrm{ML}}^3/6$ triples: the search explodes.",
                r"\textbf{5. Why still useful:} it is the reference the faster methods try to match."],
               "the global optimum, whatever the starting point.",
               "no reference for what a perfect search would give.",
               "ml2d_cost", "Time per two-source scene on the bench (explorer parity run).",
               ["F", "theta", "R", "Gc"])],
        example=dict(
            rows=[["Angles tried", "Explained power", "Unexplained"],
                  [f"one: beamscan peak {deg(z2['peak'])}", f"{100 * z2['F1_peak'] / z2['trR']:.2f} %", f"{100 * (1 - z2['F1_peak'] / z2['trR']):.2f} %"],
                  [f"two: truth {degs(gt2)}", f"{100 * z2['F_truth'] / z2['trR']:.2f} %", f"{100 * (1 - z2['F_truth'] / z2['trR']):.2f} %"],
                  [f"two: ML-2D {degs(z2['est'])}", f"{100 * z2['F_est'] / z2['trR']:.2f} %", f"{100 * (1 - z2['F_est'] / z2['trR']):.2f} %"]],
            notes=[("Read:", f"two angles cut the unexplained power {(1 - z2['F1_peak'] / z2['trR']) / (1 - z2['F_est'] / z2['trR']):.0f}-fold."),
                   ("Noise:", "the ML pair explains slightly more than the truth itself."),
                   ("Error:", f"{np.sqrt(np.mean((z2['est'] - gt2) ** 2)):.2f}° RMS on this scene.")]),
        verdict=dict(
            rows=[["The source says", "Our bench shows"],
                  ["Deterministic ML resolves sources inside one beam", f"two-source GOSPA {pair(IV.ML_2D):.2f}° (beamscan {pair(IV.ML_BS):.2f}°)"],
                  ["Cost grows as the grid size to the power of the source count", f"{ms(IV.ML_2D):.0f} ms per pair scene, {ms(IV.ML_2D) / ms(IV.LITE):.0f}× Lite"],
                  ["Works with coherent sources", f"rank {I.rank_txt(IV.ML_2D)} of {len(I.RANK)}"]],
            remember=["Fit all sources together: the projector does it.",
                      "The joint fit resolves pairs one beam cannot.",
                      "Exhaustive search is the price; ML-AP and Lite avoid it."]),
    )

    # ---------------------------------------------------------------- 2.3 ML-AP
    P["mlap"] = dict(
        paper=[("Paper:", "Ziskind and Wax (1988): ML by alternating projection."),
               ("Problem:", "the joint search tries every combination of grid angles."),
               ("Idea:", "improve one angle at a time, the others held fixed and projected out."),
               ("We kept:", "their start (add sources one by one) and their sweeps."),
               ("We changed:", "a least spacing between angles; a cap on the sweeps.")],
        idea=("mlap_idea", f"The updates on the unexplained-power map, {SCN2()}.", ["F", "pr_tr", "R", "tstar", "theta"]),
        flow=[("Add sources", "each by a 1-D search, earlier ones projected out"),
              ("Sweep", "re-fit each angle, the others fixed"),
              ("Stop", "when no angle moves")],
        arrows=[r"$\boldsymbol\theta$", r"$\hat{\boldsymbol\theta}$"],
        io=(r"$\mathbf X$, $N\times T$", r"$\hat{\boldsymbol\theta}$, $M$ angles"),
        flow_syms=["X", "N", "T", "M", "thv", "thatv"],
        steps=[
            st("Project out the other source",
               [r"\textbf{1. Fix} all angles but $m$: their vectors form $\mathbf A_{\bar m}$.",
                r"\textbf{2. Remove} what they explain: $\mathbf P^{\perp}_{\bar m}\mathbf x_t$, with $\mathbf P^{\perp}_{\bar m}=\mathbf I-\mathbf P_{A_{\bar m}}$.",
                r"\textbf{3. Add} $\mathbf a(\theta)$: the fit grows by $\displaystyle f_m(\theta)=\frac{\mathbf a^H\mathbf P^{\perp}_{\bar m}\hat{\mathbf R}\,\mathbf P^{\perp}_{\bar m}\mathbf a}{\mathbf a^H\mathbf P^{\perp}_{\bar m}\mathbf a}$.",
                r"\textbf{4. This is} a beamscan of the cleaned data: a 1-D search.",
                r"\textbf{5. Update:} $\theta_m\leftarrow\arg\max_\theta f_m(\theta)$; then the next $m$."],
               "a cheap 1-D search that still respects the joint fit.",
               "the second source hides under the first one's lobe.",
               "mlap_proj", f"Source 2's profile before and after projecting source 1 out, {SCN2()}.",
               ["Abar", "Pm", "PAm", "xt", "Id", "a", "fm", "R", "theta", "tstar", "m", "herm", "s"]),
            st("A move to the top never lowers the fit",
               [r"\textbf{1. An update} maximises $F$ over one angle, so $F$ rises or stays.",
                r"\textbf{2. $F\le\operatorname{tr}\hat{\mathbf R}$:} a rising, bounded sequence converges.",
                r"\textbf{3. Coordinate ascent} stops where no single angle can improve.",
                r"\textbf{4. That may be} a local optimum: two angles may need to move together.",
                r"\textbf{5. Measured:} it reaches the joint optimum on $%.0f\,\%%$ of %d bench pair scenes." % (apchk["same_pct"], apchk["scenes"]),
                r"\textbf{6. One exception:} a spacing jump to a lower peak lowers $F$."],
               "a guarantee of progress at 1-D cost per step.",
               "no reason to trust the cheap search.",
               "mlap_F", f"Unexplained power after every update, {SCN2()}.",
               ["F", "pr_tr", "R"])],
        example=dict(
            rows=[["Update", "Angle moved", "From", "To", "Unexplained"]] +
                 [[r["step"] if r["step"] == "add" else f"sweep {r['sweep']}", f"source {r['k'] + 1}",
                   "-" if r["frm"] is None else deg(r["frm"]), deg(r["to"]), f"{100 * (1 - r['F'] / ap['trR']):.3f} %"]
                  for r in ap["rows"]],
            notes=[("Read:", f"two adds, then sweeps; it stops at {degs(ap['est'])}."),
                   ("Same as:", f"ML-2D's pair {degs(z2['est'])} on this scene."),
                   ("Truth:", degs(gt2) + ".")]),
        verdict=dict(
            rows=[["The source says", "Our bench shows"],
                  ["Same criterion as joint ML, 1-D searches", f"two-source GOSPA {pair('ML-AP (alt. proj.)'):.2f}° (ML-2D {pair(IV.ML_2D):.2f}°)"],
                  ["Converges to a local maximum", f"joint optimum on {apchk['same_pct']:.0f} % of {apchk['scenes']} scenes"],
                  ["Linear in the grid", f"{1e3 * IV.TIMING['mlap']['pair']:.1f} ms vs ML-2D {ms(IV.ML_2D):.0f} ms per pair scene"]],
            remember=["One angle at a time, the others projected out.",
                      "Each update raises the fit, apart from rare spacing jumps.",
                      "It can stop at a local optimum: a good start matters."]),
    )

    # ---------------------------------------------------------------- 2.4 ML refine (ours)
    raw_mu, ref_mu = g2(IV.RAW_OF[IV.MUSIC_ROW]), pair(IV.MUSIC_ROW)
    P["ref"] = dict(
        paper=[("Source:", "our own stage, built on Ziskind and Wax's alternating projection."),
               ("Problem:", "spectral methods put peaks slightly off, or miss a merged source."),
               ("Idea:", "start ML-AP from their angles; climb only to the top of each angle's own lobe."),
               ("Used by:", "MUSIC, MFOCUSS, MFOCUSS tuned, IAA, SubspaceNet and DU."),
               ("Choice:", "angles that end on the cone's edge are dropped.")],
        idea=("ref_idea", f"MUSIC's one peak, then the refined pair, {SCN2()}.", ["that", "theta", "tstar"]),
        flow=[("Seeds", "another method's angles"),
              ("Add missing", "1-D search with the seeds projected out"),
              ("Climb", "each angle to its own lobe's top"),
              ("Sweep", "repeat until no angle moves"),
              ("Edge drop", "no answer on the cone's edge")],
        arrows=[r"$\boldsymbol\theta$", r"$\boldsymbol\theta$", r"$\boldsymbol\theta$", r"$\hat{\boldsymbol\theta}$"],
        io=(r"$\mathbf X$ and seed angles", r"$\hat{\boldsymbol\theta}$, up to $M$ angles"),
        flow_syms=["X", "M", "thv", "thatv"],
        steps=[
            st("Climb, do not jump",
               [r"\textbf{1. Same profile} as ML-AP: $f_m(\theta)$, the other angles projected out.",
                r"\textbf{2. ML-AP jumps} to the global maximum of $f_m$: any lobe.",
                r"\textbf{3. The refine climbs} from $\theta_m$ to the nearest local maximum: its own lobe.",
                r"\textbf{4. So} the seed chooses the lobe; the likelihood places the angle in it.",
                r"\textbf{5. Sweeps} alternate over $m$ until no angle moves (as ML-AP)."],
               "keeps the seed's choice of lobe, fixes its position.",
               "a wrong lobe could win and undo a good seed.",
               "ref_climb", f"Last sweep's profiles and the climbed angles, {SCN2()}.",
               ["fm", "theta", "m", "tstar"])],
        example=dict(
            rows=[["Update", "Angle", "From", "To"]] +
                 [["add" if s["step"] == "add" else "sweep", f"source {s['k'] + 1}", "-" if s["frm"] is None else deg(s["frm"]),
                   deg(s["to"])] for s in rf["steps"]],
            notes=[("Seed:", f"MUSIC found one peak, {degs(rf['seeds'])}."),
                   ("Result:", f"{degs(rf['est'])}; truth {degs(gt2)}."),
                   ("Same as:", "the joint ML pair on this scene.")]),
        verdict=dict(
            rows=[["Expected", "Our bench shows"],
                  ["Fixes off-peak and merged pairs", f"MUSIC two-source GOSPA {raw_mu:.2f}° raw, {ref_mu:.2f}° refined"],
                  ["Keeps each seed's lobe", "a seed in the right lobe stays there"],
                  ["Cheap: local climbs", f"{IV.N_GRID:,} angles per profile, a few sweeps"]],
            remember=["Seeds pick the lobes; the joint fit places the angles.",
                      "Climb, do not jump: only the 3° rule moves a seed away.",
                      "It ends six of our methods."]),
    )

    # ---------------------------------------------------------------- 2.5 MUSIC
    nu = mu["nu"]
    P["music"] = dict(
        paper=[("Paper:", "Schmidt (1986), 'Multiple emitter location and signal parameter estimation'."),
               ("Problem:", "resolve sources closer than a beamwidth, without a joint search."),
               ("Idea:", "the covariance's eigenvectors split into signal and noise parts; sources are orthogonal to the noise part."),
               ("We kept:", "the noise-subspace spectrum and its peaks."),
               ("Legacy code adds:", "edge skip and weak-peak filter. We add the ML refine."),
               ("Source count:", "given here, as to every method; the legacy code estimates it from the eigenvalues.")],
        idea=("music_idea", f"Beamscan vs MUSIC on the {SCN2()}.", ["s", "SMU", "theta", "tstar"]),
        flow=[("Covariance", "average the snapshots' outer products"),
              ("Eigenvectors", "split into signal and noise directions"),
              ("Spectrum", "large where the steering vector misses the noise part"),
              ("Peaks", "the M largest, spaced"),
              ("ML refine", "fix positions, add a missing source")],
        arrows=[r"$\hat{\mathbf R}$", r"$\mathbf E_n$", r"$S_{\mathrm{MU}}(\theta)$", r"$\hat\theta_m$"],
        io=(r"$\mathbf X$, $N\times T$", r"$\hat{\boldsymbol\theta}$, $M$ angles"),
        flow_syms=["X", "N", "T", "M", "R", "En", "SMU", "theta", "that", "thatv"],
        steps=[
            st("Background: eigenvectors",
               [r"\textbf{1. Definition:} $\hat{\mathbf R}\mathbf e_i=\nu_i\mathbf e_i$: a direction the matrix only stretches.",
                r"\textbf{2. Hermitian} ($\hat{\mathbf R}^H=\hat{\mathbf R}$): every $\nu_i$ is real and the $\mathbf e_i$ are orthonormal.",
                r"\textbf{3. Power along} $\mathbf e_i$: $\mathbf e_i^H\hat{\mathbf R}\mathbf e_i=\nu_i\ge0$.",
                r"\textbf{4. Rebuild:} $\hat{\mathbf R}=\sum_i\nu_i\,\mathbf e_i\mathbf e_i^H$, largest first.",
                r"\textbf{5. Here:} $\nu_i=%s$." % (",\ ".join(f"{v:.3g}" for v in nu))],
               "a rotation of the data into independent power directions.",
               "no way to tell signal directions from noise ones.",
               "music_eig", f"Eigenvalues of the sample covariance, {SCN2()}.",
               ["R", "e", "nu", "i", "M", "herm"]),
            st("Sources are orthogonal to the noise subspace",
               [r"\textbf{1. True covariance:} $\mathbf R=\mathbf A\mathbf R_\alpha\mathbf A^H+\eta\,\mathbf I$.",
                r"\textbf{2. Take} $\mathbf e_i$ with $\mathbf A^H\mathbf e_i=\mathbf 0$: $N-M$ such directions exist.",
                r"\textbf{3. Then} $\mathbf R\mathbf e_i=\mathbf A\mathbf R_\alpha(\mathbf A^H\mathbf e_i)+\eta\,\mathbf e_i=\eta\,\mathbf e_i$: eigenvalue $\eta$.",
                r"\textbf{4. The other $M$} eigenvalues exceed $\eta$ (if $\mathbf R_\alpha$ has full rank); they span $\mathbf E_s$.",
                r"\textbf{5. So the noise eigenvectors} satisfy $\mathbf a(\theta_m)^H\mathbf E_n=\mathbf 0$ for every source $m$.",
                r"\textbf{6. Spectrum:} $S_{\mathrm{MU}}(\theta)=1/\lVert\mathbf E_n^H\tilde{\mathbf a}(\theta)\rVert^2$, peaks at the sources."],
               "sharp peaks without a joint search over pairs.",
               "only the beamscan's wide lobes remain.",
               "music_terms", f"Steering vector's projection on each noise eigenvector, {SCN2()}.",
               ["Rtrue", "A", "Ra", "etan", "Id", "e", "N", "M", "pr_Es", "En", "a", "at", "SMU", "m", "theta", "tstar", "herm"]),
            st("Coherent paths break the rank",
               [r"\textbf{1. Two paths:} $\mathbf R_\alpha=\begin{bmatrix}\mathcal E_1&\varrho\sqrt{\mathcal E_1\mathcal E_2}e^{-j\psi}\\"
                r"\varrho\sqrt{\mathcal E_1\mathcal E_2}e^{j\psi}&\mathcal E_2\end{bmatrix}$.",
                r"\textbf{2. Determinant:} $\mathcal E_1\mathcal E_2(1-\varrho^2)\to0$ as $\varrho\to1$: rank 1.",
                r"\textbf{3. Then} only one eigenvalue rises above $\eta$; $\mathbf E_n$ eats one signal direction.",
                r"\textbf{4. Equal powers:} $\mathbf R_\alpha$ has eigenvalues $\mathcal E_1(1\pm\varrho)$; at $\varrho=%g$, a ratio of $%.0f$." % (IV.RHO, (1 + IV.RHO) / (1 - IV.RHO)),
                r"\textbf{5. With $T=%d$} snapshots the weak direction sinks toward the noise." % T,
                r"\textbf{6. Remedy here:} the ML refine adds the missing source."],
               "explains when MUSIC fails and why it ends in the refine.",
               "MUSIC's misses on echoes would look like bugs.",
               "music_coh", f"MUSIC on the same scene at three path correlations.",
               ["Ra", "E12", "vrho", "psi", "j", "etan", "En", "T", "SMU", "theta", "tstar"])],
        example=dict(
            rows=[["Quantity", "Value", "Meaning"],
                  ["Eigenvalues", ", ".join(f"{v:.3g}" for v in nu), "two signal, three noise"],
                  ["Signal-to-noise gap", f"{nu[M2 - 1] / nu[M2]:.1f}×", "second vs third eigenvalue"],
                  ["MUSIC peaks", degs(mu["raw"]), f"truth {degs(gt2)}"],
                  ["After ML refine", degs(rf["est"]), "the missing source added"]],
            notes=[("Read:", f"the echo leaves the second eigenvalue {nu[0] / nu[1]:.0f}× below the first."),
                   ("So:", "MUSIC shows one peak; the refine finds the pair."),
                   ("Coherence:", f"this scene's path correlation is {IV.RHO:g}.")]),
        verdict=dict(
            rows=[["The paper says", "Our bench shows"],
                  ["Resolves sources inside one beamwidth", f"two-source GOSPA {g2(IV.RAW_OF[IV.MUSIC_ROW]):.2f}° raw"],
                  ["Needs fewer sources than elements, incoherent", "echoes (correlation 0.9) hide a source"],
                  ["Consistent with many snapshots", f"we have {T}; with the refine: {pair(IV.MUSIC_ROW):.2f}°"]],
            remember=["Noise eigenvectors are orthogonal to the true steering vectors.",
                      "Coherent echoes collapse the signal subspace.",
                      "MUSIC finds lobes; the ML refine places the angles."]),
    )

    # ---------------------------------------------------------------- 2.6 MFOCUSS
    P["mfocuss"] = dict(
        paper=[("Papers:", "Gorodnitsky and Rao (1997): FOCUSS. Cotter, Rao, Engan, Kreutz-Delgado (2005): M-FOCUSS for many snapshots."),
               ("Problem:", "write the data with every grid angle; only a few of them are real."),
               ("Idea:", "solve a weighted least squares again and again; reweighting drives most rows to zero."),
               ("We kept:", "the legacy code's exact iteration, pruning and stop rule."),
               ("We changed:", "a pair regularisation chosen on validation; then our ML refine.")],
        idea=("mf_idea", f"Row power per layer: the smear sharpens into a few rows. {UP(SCN2())}.", ["Bg", "T", "thg", "k"]),
        flow=[("Dictionary", "every grid angle is a candidate column"),
              ("Start weights", "from the beamscan"),
              ("Weighted solve", "a small ridge-like solve"),
              ("Reweight", "big rows grow, small rows die"),
              ("Peaks", "the M strongest rows")],
        arrows=[r"$\tilde{\mathbf A}$", r"$\gamma_g$", r"$\mathbf B$", r"$S_{\mathrm{MF}}(\theta_g)$"],
        io=(r"$\mathbf X$, $N\times T$", r"$\hat{\boldsymbol\theta}$, $M$ angles"),
        flow_syms=["X", "N", "T", "M", "Ad", "gamma", "Bm", "SMF", "thg", "thatv"],
        steps=[
            st("Angles as a dictionary",
               [r"\textbf{1. Every grid angle} is a column: $\tilde{\mathbf A}=[\tilde{\mathbf a}_1\cdots\tilde{\mathbf a}_G]$, $N\times G$.",
                r"\textbf{2. Model:} $\mathbf X=\tilde{\mathbf A}\mathbf B+$noise; row $\mathbf B_{g,:}$ is atom $g$'s waveform.",
                r"\textbf{3. Only $M$ rows} are non-zero: $\mathbf B$ is row-sparse.",
                r"\textbf{4. Equations per snapshot:} $N=%d$; unknowns: $G=%s$. Infinitely many fits." % (N, f"{mf['G']:,}".replace(",", "{,}")),
                r"\textbf{5. Ridge answer:} $\mathbf B=\tilde{\mathbf A}^H(\tilde{\mathbf A}\tilde{\mathbf A}^H+\lambda_k\mathbf I)^{-1}\mathbf X$: smeared over all rows.",
                r"\textbf{6. Wanted:} the fit with the fewest non-zero rows."],
               "turns angle finding into picking a few dictionary columns.",
               "no equation that says 'few sources'.",
               "mf_mn", f"One ridge solve (smeared) vs the reweighted layers (sparse), {SCN2()}.",
               ["Ad", "ag", "N", "G", "X", "Bm", "Bg", "g", "M", "lam", "Id", "thg", "tstar", "herm"]),
            st("The weighted ridge solve",
               [r"\textbf{1. Cost:} $\lVert\mathbf X-\tilde{\mathbf A}\mathbf B\rVert_F^2+\lambda_k\sum_g\lVert\mathbf B_{g,:}\rVert^2/\gamma_g$.",
                r"\textbf{2. Large $\gamma_g$:} row $g$ is cheap. Small $\gamma_g$: it is pushed to zero.",
                r"\textbf{3. Gradient zero:} $(\tilde{\mathbf A}^H\tilde{\mathbf A}+\lambda_k\boldsymbol\Gamma^{-1})\mathbf B=\tilde{\mathbf A}^H\mathbf X$, $\boldsymbol\Gamma=\operatorname{diag}(\gamma_g)$.",
                r"\textbf{4. Matrix identity:} $\mathbf B=\boldsymbol\Gamma\tilde{\mathbf A}^H(\tilde{\mathbf A}\boldsymbol\Gamma\tilde{\mathbf A}^H+\lambda_k\mathbf I)^{-1}\mathbf X$.",
                r"\textbf{5. Only an $N\times N$} inverse, not $G\times G$.",
                r"\textbf{6. The code} runs a square-root version of this filter (derived after block 2.6.3).",
                r"\textbf{7. It then rescales} $\mathbf B$ so that $\lVert\tilde{\mathbf A}\mathbf B\rVert_F=\lVert\mathbf X\rVert_F$."],
               "a fast solve whose weights say which angles may carry power.",
               f"a {mf['G']:,} by {mf['G']:,} inverse per layer.",
               "mf_layers", f"Row power after layers 1, 3, 10 and the last, {SCN2()}.",
               ["X", "Ad", "Bm", "fro", "lam", "k", "Bg", "gamma", "g", "Gam", "Id", "N", "G", "thg", "tstar", "herm", "T"]),
            st("Reweighting makes it sparse",
               [r"\textbf{1. Update:} $\gamma_g\leftarrow\big(\lVert\mathbf B_{g,:}\rVert^2/T\big)^{1-p_k/2}$ from this layer's rows.",
                r"\textbf{2. With $p_k<2$,} weak rows get a smaller weight, so they shrink further.",
                r"\textbf{3. Rich get richer:} a few rows keep all the power.",
                r"\textbf{4. Textbook view:} passes lower the fit plus $\lambda_k\mathcal J_p(\mathbf B)$, which favours few rows.",
                r"\textbf{5. Here} $p_k=%g$, $\lambda_k=%.1g$; rows alive: $%s\to%d$ in $%d$ layers." % (mf["p"][0], mf["lam"][0], f"{mf['live'][0]:,}".replace(",", "{,}"), mf["live"][-1], mf["K_run"])],
               "focuses the power on a few angles: super-resolution.",
               "the smeared ridge answer, no sharper than the beamscan.",
               "mf_live", f"Non-zero rows per layer, {SCN2()}.",
               ["gamma", "g", "Bg", "T", "p", "pr_Jp", "Bm", "lam", "k", "M"])],
        example=dict(
            rows=[["Quantity", "Value", "Meaning"],
                  ["Grid atoms", f"{mf['G']:,}", "candidate angles"],
                  [r"Regularisation, exponent", f"{mf['lam'][0]:.1g}, {mf['p'][0]:g}", "this pair's λ and p"],
                  ["Layers run", f"{mf['K_run']}", "until the change is small"],
                  ["Rows alive at the end", f"{mf['live'][-1]}", f"for {M2} sources"],
                  ["Peaks (raw)", degs(mf["raw"]), f"truth {degs(gt2)}"]],
            notes=[("Read:", "the reweighting kills almost every row."),
                   ("Then:", "the two strongest rows give the angles."),
                   ("Refine:", "the ML refine polishes them.")],
            syms=["lam", "p", "k"]),
        verdict=dict(
            rows=[["The papers say", "Our bench shows"],
                  ["Sparse rows recovered from few measurements", f"two-source GOSPA {g2(IV.RAW):.2f}° raw"],
                  ["Several snapshots help (M-FOCUSS)", f"{T} snapshots shared by every row"],
                  ["Needs a good regularisation", f"with ML refine: {pair(IV.BASE):.2f}°; tuned version: section {IV.SEC_NO['mft']}"]],
            remember=["Every grid angle is a candidate column.",
                      "Weighted ridge plus reweighting gives few non-zero rows.",
                      "λ and p decide what survives."],
            syms=["lam", "p", "k"]),
    )

    # ---------------------------------------------------------------- 2.7 MFOCUSS tuned
    P["mft"] = dict(
        paper=[("Source:", "our own: a small estimator picks MFOCUSS's λ and p for each scene."),
               ("Problem:", "one fixed λ and p cannot suit every SNR and every echo."),
               ("Idea:", "measure a few scene features; a tiny network maps them to λ and p."),
               ("Trained on:", "the GOSPA of MFOCUSS over a grid of λ and p, on training scenes."),
               ("Kept:", "MFOCUSS itself, unchanged, then our ML refine.")],
        idea=("mft_scan", f"GOSPA over λ at the tuned p on the {SCN2()}.", ["lam", "p", "k"]),
        flow=[("Scene features", "eigenvalue shares, noise floor, beam peakiness"),
              ("Estimator", "a tiny network to λ and p"),
              ("MFOCUSS layers", "as 2.6, at the picked values"),
              ("Peaks", "the M strongest rows")],
        arrows=["features", r"$\hat\lambda,\ \hat p$", r"$S_{\mathrm{MF}}(\theta_g)$"],
        io=(r"$\mathbf X$, $N\times T$", r"$\hat{\boldsymbol\theta}$, $M$ angles"),
        flow_syms=["X", "N", "T", "M", "lphat", "SMF", "thg", "thatv"],
        steps=[
            st("Why λ and p matter",
               [r"\textbf{1. Small $\lambda_k$:} the fit term wins; noise is fitted with extra rows.",
                r"\textbf{2. Large $\lambda_k$:} the weight term wins; true rows are shrunk too.",
                r"\textbf{3. Small $p_k$:} stronger push to few rows; $p_k$ near 1: gentler.",
                r"\textbf{4. The best pair} moves with SNR, spacing and echoes.",
                r"\textbf{5. Estimator:} a tiny network maps scene features to $\hat\lambda,\hat p$, both inside $(0,1)$."],
               "the right sparsity for each scene.",
               "one compromise setting for all scenes.",
               "mft_scan", f"GOSPA vs λ at p = {mft['p_t']:.2f}, {SCN2()}.",
               ["lam", "p", "k", "lphat"])],
        example=dict(
            rows=[["Setting", "λ", "p", "Angles", "GOSPA"],
                  ["fixed pair rule", f"{mft['lam_h']:.1g}", f"{mft['p_h']:g}", degs(mft["est_h"]), f"{mft['g_h']:.2f}°"],
                  ["tuned estimator", f"{mft['lam_t']:.2g}", f"{mft['p_t']:.2f}", degs(mft["est_t"]), f"{mft['g_t']:.2f}°"]],
            notes=[("Read:", "both settings find the pair here."),
                   ("On this scene:", "the fixed rule is slightly better; the bench averages decide."),
                   ("Truth:", degs(gt2) + ".")],
            syms=["lphat", "lam", "p", "k"]),
        verdict=dict(
            rows=[["Expected", "Our bench shows"],
                  ["Per-scene λ, p beat one fixed pair", f"two-source GOSPA {g2('MFOCUSS tuned (raw)'):.2f}° raw vs {g2(IV.RAW):.2f}°"],
                  ["Then the ML refine", f"{pair(IV.MFT):.2f}° vs MFOCUSS {pair(IV.BASE):.2f}°"],
                  ["A small estimator", "seven features in, two numbers out"]],
            remember=["λ trades fit against sparsity; p sets how hard.",
                      "The best values change from scene to scene.",
                      "A tiny network picks them from scene features."],
            syms=["lam", "p", "k"]),
    )

    # ---------------------------------------------------------------- 2.8 IAA
    P["iaa"] = dict(
        paper=[("Paper:", "Yardibi, Li, Stoica, Xue, Baggeroer (2010): the iterative adaptive approach."),
               ("Problem:", "the beamscan smears; adaptive beams need many more snapshots than eight."),
               ("Idea:", "estimate each angle's power by weighted least squares; the weights come from the current powers."),
               ("We kept:", "the legacy code's passes and stop rule."),
               ("Legacy code adds:", "one angle per peak cluster. We add the ML refine.")],
        idea=("iaa_idea", f"Power map after passes 1, 2, 5 and the last, {SCN2()}.", ["eta", "s", "thg", "theta", "tstar"]),
        flow=[("Uniform start", "every angle gets the same power"),
              ("Model covariance", "what the current powers predict"),
              ("Per-angle fit", "weighted least squares for each angle"),
              ("New powers", "add up the fitted waveforms' power"),
              ("Peaks", "repeat, then one angle per cluster")],
        arrows=[r"$\eta_g$", r"$\mathbf R_\eta$", r"$\hat\alpha_{g,t}$", r"$\eta_g$"],
        io=(r"$\mathbf X$, $N\times T$", r"$\hat{\boldsymbol\theta}$, up to $M$ angles"),
        flow_syms=["X", "N", "T", "M", "eta", "Reta", "pr_ahg", "thatv", "g"],
        steps=[
            st("Weighted least squares for one angle",
               [r"\textbf{1. Split:} $\mathbf x_t=\tilde{\mathbf a}_g\alpha_{g,t}+$(other angles and noise), with covariance $\mathbf R_{\eta,\bar g}$.",
                r"\textbf{2. Weighted fit:} minimise $(\mathbf x_t-\tilde{\mathbf a}_g\alpha_{g,t})^H\mathbf R_{\eta,\bar g}^{-1}(\mathbf x_t-\tilde{\mathbf a}_g\alpha_{g,t})$.",
                r"\textbf{3. Solution:} $\displaystyle\hat\alpha_{g,t}=\frac{\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\mathbf x_t}{\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\tilde{\mathbf a}_g}$.",
                r"\textbf{4. Inversion lemma:} the same $\hat\alpha_{g,t}$ with $\mathbf R_\eta^{-1}$: one inverse for all $g$.",
                r"\textbf{5. New power:} $\eta_g\leftarrow\sum_t|\hat\alpha_{g,t}|^2$; $\mathbf R_\eta=\tilde{\mathbf A}\operatorname{diag}(\eta_g)\tilde{\mathbf A}^H$.",
                r"\textbf{6. The paper} divides by $T$; a common factor cancels in $\hat\alpha_{g,t}$."],
               "each angle is fitted while the others' interference is weighted down.",
               "strong sources leak into every other angle's estimate.",
               "iaa_idea", f"The power map sharpens pass by pass, {SCN2()}.",
               ["xt", "ag", "pr_agt", "pr_ahg", "pr_Rnot", "Reta", "eta", "Ad", "g", "T", "s", "theta", "thg", "tstar", "herm"]),
            st("Iterate until the map settles",
               [r"\textbf{1. Pass:} powers $\to\mathbf R_\eta\to$ fits $\to$ new powers.",
                r"\textbf{2. Change:} $\Delta\eta_g$, the move of each power in one pass.",
                r"\textbf{3. Stop} when the mean $|\Delta\eta_g|^2$ falls below $%s$, or after %d passes." % (_sci(iaa["tol"]), iaa["iters"]),
                r"\textbf{4. Here:} %d passes%s; the peak's half-power width falls from $%.0f^\circ$ to $%.0f^\circ$." % (
                    iaa["passes"], " (the cap)" if iaa["passes"] == iaa["iters"] else "",
                    _half_width(iaa["az"], iaa["maps"][0]), _half_width(iaa["az"], iaa["maps"][-1])),
                r"\textbf{5. No hyper-parameters} and no loading: works with few snapshots."],
               "turns a rough map into a sharper one without tuning.",
               "the first pass is only a beamscan-like map.",
               "iaa_dist", f"Change of the power map per pass, {SCN2()}.",
               ["Reta", "eta", "deta", "g"])],
        example=dict(
            rows=[["Pass", "Mean squared change"]] + [[f"{k + 1}", f"{v:.3g}"] for k, v in enumerate(iaa["dist"])],
            notes=[("Read:", "the change falls by orders of magnitude."),
                   ("Peaks:", f"IAA alone gives {degs(iaa['raw'])}: the pair still merges here."),
                   ("Refine:", "the ML refine adds the second source.")]),
        verdict=dict(
            rows=[["The paper says", "Our bench shows"],
                  ["Works with few snapshots, even one", f"{T} snapshots; two-source GOSPA {g2(IV.RAW_OF[IV.IAA]):.2f}° raw"],
                  ["Handles coherent sources", f"with the ML refine {pair(IV.IAA):.2f}°"],
                  ["No user parameters", "none here: no diagonal loading either"]],
            remember=["Each angle: a weighted fit that downweights the others.",
                      "One inverse serves every angle (inversion lemma).",
                      "Passes sharpen the map; peaks can still merge."]),
    )

    # ---------------------------------------------------------------- 2.10 DU
    P["du"] = dict(
        paper=[("Papers:", "Gregor and LeCun (2010): LISTA. Monga, Li, Eldar (2021): algorithm unrolling."),
               ("Problem:", "iterative solvers need many iterations and hand-set parameters."),
               ("Idea:", "unroll the iterations into layers; learn each layer's parameters from data."),
               ("We kept:", "MFOCUSS's own layer, exactly; only λ and p change per layer."),
               ("We changed:", "learned shifts; trained without gradients (pruning kills them).")],
        idea=("du_idea", "Anchor and learned λ, p per layer (synthetic weights, two sources).", ["lam0", "lam", "p", "k"]),
        flow=[("Anchor", "MFOCUSS tuned's λ, p for this scene"),
              ("Learned shifts", "move λ and p in every layer"),
              ("Unrolled layers", f"up to {du['K']} MFOCUSS iterations as layers"),
              ("Peaks", "the M strongest rows"),
              ("Refine", "ML refine, then a prior search")],
        arrows=[r"$\lambda^0_k,\ p^0_k$", r"$\lambda_k,\ p_k$", r"$\mathbf B$", r"$\hat{\boldsymbol\theta}^{\mathrm{raw}}$"],
        io=(r"$\mathbf X$, $N\times T$", r"$\hat{\boldsymbol\theta}$, $M$ angles"),
        flow_syms=["X", "N", "T", "M", "lam0", "lam", "p", "k", "Bm", "thraw", "thatv"],
        steps=[
            st("From iteration to layer",
               [r"\textbf{1. ISTA} (sparse fit): $\mathbf b^{(k+1)}=\mathcal S_k\big(\mathbf b^{(k)}+\epsilon_{\mathrm s}\tilde{\mathbf A}^H(\mathbf x_t-\tilde{\mathbf A}\mathbf b^{(k)})\big)$.",
                r"\textbf{2. Regroup:} $\mathbf b^{(k+1)}=\mathcal S_k\big((\mathbf I-\epsilon_{\mathrm s}\tilde{\mathbf A}^H\tilde{\mathbf A})\mathbf b^{(k)}+\epsilon_{\mathrm s}\tilde{\mathbf A}^H\mathbf x_t\big)$.",
                r"\textbf{3. LISTA:} $\mathbf b^{(k+1)}=\mathcal S_k\big(\mathbf W_{\mathrm t}\mathbf b^{(k)}+\mathbf W_{\mathrm e}\mathbf x_t\big)$; $\mathbf W_{\mathrm t},\mathbf W_{\mathrm e},\mathcal S_k$ learned.",
                r"\textbf{4. At most $K$} layers: a network that starts as the algorithm.",
                r"\textbf{5. Ours:} MFOCUSS's layer unchanged; learn only $\lambda_k,p_k$ per layer."],
               "keep the physics in every layer; learn only what the designer guessed.",
               "a black-box network with far more weights and less trust.",
               "du_live", f"Non-zero rows per layer: constant anchor vs learned schedule, {SCN2()}.",
               ["pr_bk", "pr_Sk", "pr_es", "Ad", "xt", "Id", "pr_We", "k", "K", "lam", "p", "M", "herm"]),
            st("What is learned, and how",
               [r"\textbf{1. Anchor:} $\lambda^0_k,p^0_k$, MFOCUSS tuned's pick for this scene.",
                r"\textbf{2. Shift in log-odds:} $\lambda_k=\operatorname{sigmoid}(\operatorname{logit}\lambda^0_k+\Delta^\lambda_k)$; $p_k$ alike.",
                r"\textbf{3. Bounded:} $|\Delta_k|\le\Delta_{\max}$ limits each move; the sigmoid keeps $\lambda_k,p_k$ inside $(0,1)$.",
                r"\textbf{4. All shifts zero} $\Rightarrow$ exactly MFOCUSS tuned: a safe start.",
                r"\textbf{5. Learned numbers:} %d in all, a smooth curve over $k$ per regime." % IV.I.DU_PARAMS,
                r"\textbf{6. Training:} pruning makes gradients zero, so an evolution strategy searches the shifts."],
               "few, bounded, interpretable parameters on top of a proven algorithm.",
               "one fixed λ and p for all 50 layers.",
               "du_idea", "Anchor and learned schedules, two-source regime.",
               ["lam0", "lam", "p", "k", "dlam", "dmax", "logit", "pr_sigm"])],
        example=dict(
            rows=[["Layer k", "λ anchor", "λ learned", "p anchor", "p learned", "rows alive"]] +
                 [[f"{k + 1}", f"{du['lam0'][k]:.2g}", f"{du['lam'][k]:.2g}", f"{du['p0'][k]:.2g}", f"{du['p'][k]:.3g}",
                   f"{du['live'][k]:,}" if k < len(du["live"]) else "-"] for k in (0, 4, 9, 19, 29, 49) if k < len(du["lam"])],
            notes=[("Read:", "λ and p swing from layer to layer; the anchor stays constant."),
                   ("Raw angles:", f"{degs(du['raw'])}; deployed {degs(du['est'])}."),
                   ("Truth:", degs(gt2) + ".")],
            syms=["lam0", "lam", "p", "k"]),
        verdict=dict(
            rows=[["The papers say", "Our bench shows"],
                  ["Unrolled nets need fewer layers and parameters", f"{IV.I.DU_PARAMS} learned numbers"],
                  ["Better than the algorithm it unrolls", f"two-source GOSPA {pair(IV.DU):.2f}° vs MFOCUSS tuned {pair(IV.MFT):.2f}°"],
                  ["Interpretable layers", "each layer is still an MFOCUSS step"]],
            remember=["Unrolling: iterations become layers with learnable knobs.",
                      "We learn only λ and p shifts: safe, bounded, few.",
                      "No gradients through pruning: a search trains it."],
            syms=["lam", "p", "k"]),
    )

    # ---------------------------------------------------------------- 2.11 SubspaceNet
    P["ssn"] = dict(
        paper=[("Paper:", "Shmuel, Merkofer, Revach, van Sloun, Shlezinger (2023), arxiv.org/abs/2306.02271."),
               ("Problem:", "MUSIC fails on coherent sources and few snapshots: the covariance is wrong for it."),
               ("Idea:", "a CNN learns a surrogate covariance from lagged covariances; MUSIC then reads it."),
               ("We kept:", "lags, the CNN autoencoder, a positive semidefinite surrogate, MUSIC."),
               ("We changed:", "the surrogate mixes the sample covariance in. Our synthetic-trained net also ends in a two-start ML refine.")],
        idea=("ssn_idea", f"Eigenvalues before and after the network, {SCN2()}.", ["Rb", "Rz", "i"]),
        flow=[("Lag covariances", "the snapshots against shifted copies"),
              ("CNN", "an encoder-decoder over the lags"),
              ("Surrogate", "Hermitian, positive semidefinite by construction"),
              ("MUSIC", "noise subspace of the surrogate"),
              ("Refine", "two-start ML refine; synthetic-trained net only")],
        arrows=[r"$\mathbf R_\ell$", r"$\mathbf C$", r"$\mathbf R_z$", r"$\hat\theta_m$"],
        io=(r"$\mathbf X$, $N\times T$", r"$\hat{\boldsymbol\theta}$, $M$ angles"),
        flow_syms=["X", "N", "T", "M", "Ri", "ell", "Cn", "Rz", "that", "thatv"],
        steps=[
            st("Lags: more views of the same data",
               [r"\textbf{1. Scale and centre:} $\bar{\mathbf X}$ has unit mean power; $\mathbf y_t$ is its snapshot minus the time mean.",
                r"\textbf{2. Lag $\ell$:} $\displaystyle\mathbf R_\ell=\frac{1}{T-\ell-1}\sum_{t=1}^{T-\ell}\mathbf y_t\mathbf y_{t+\ell}^H$ (the paper's Eq. 13, centred; it divides by $T-\ell$).",
                r"\textbf{3. $\ell=0$} is the centred covariance; $\ell>0$ adds time structure.",
                r"\textbf{4. Input:} $\tau=%d$ lags, real and imaginary parts stacked: $%d\times%d\times%d$." % (ss["tau"], *ss["h_shape"]),
                r"\textbf{5. Its size} does not depend on $T$: one network for any snapshot count."],
               "gives the network more evidence than one covariance.",
               "the network sees only the matrix MUSIC already fails on.",
               "ssn_lags", f"Magnitudes of the first lag covariances, {SCN2()}.",
               ["Xb", "Y", "Ri", "ell", "T", "tau", "herm", "N"]),
            st("A surrogate that is always valid",
               [r"\textbf{1. The CNN outputs} $\mathbf C$, an $N\times N$ complex matrix.",
                r"\textbf{2. Make it valid:} $\mathbf C^H\mathbf C+\mathbf I$, the same idea as the paper's Eq. 15.",
                r"\textbf{3. Positive:} for any $\mathbf u\ne\mathbf 0$, $\mathbf u^H(\mathbf C^H\mathbf C+\mathbf I)\mathbf u=\lVert\mathbf C\mathbf u\rVert^2+\lVert\mathbf u\rVert^2>0$.",
                r"\textbf{4. Ours mixes:} $\mathbf R_z=\bar{\mathbf R}/\operatorname{tr}\bar{\mathbf R}+r\,(\mathbf C^H\mathbf C+\mathbf I)/\operatorname{tr}(\mathbf C^H\mathbf C+\mathbf I)$.",
                r"\textbf{5. Learned} $r=%.2f$: the network adds structure, the data stay." % DD["ssn"]["r"],
                r"\textbf{6. MUSIC} then reads the noise subspace of $\mathbf R_z$."],
               "any output is a legal covariance, so MUSIC never breaks.",
               "a raw network output may not be Hermitian or positive.",
               "ssn_idea", f"Eigenvalues of the sample and surrogate covariances, {SCN2()}.",
               ["Cn", "N", "pr_uv", "Id", "Rz", "Rb", "pr_tr", "r", "i", "herm"]),
            st("Training through MUSIC",
               [r"\textbf{1. Loss:} the angle error after MUSIC, so the surrogate is judged by its angles.",
                r"\textbf{2. Order:} the network's angles have no labels; try both assignments $\Pi$.",
                r"\textbf{3. RMSPE:} $\displaystyle\mathcal L_{\mathrm{angle}}=\min_{\Pi}\Big(\frac1M\sum_m(\hat\theta_{\Pi(m)}-\theta^\ast_m)^2\Big)^{1/2}$, errors folded into $\pm90^\circ$.",
                r"\textbf{4. Gradients} pass through a differentiable MUSIC (our 1-D version; the paper: root-MUSIC).",
                r"\textbf{5. Here} the raw angles are $%s$: one source missed; the refine repairs it." % ",\ ".join(f"{v:.1f}^\\circ" for v in ss["raw"])],
               "trains the covariance for what MUSIC needs, not for copying the sample one.",
               "a surrogate close to the data but no better for MUSIC.",
               "ssn_perm", f"RMSPE of the raw angles in both source orders, errors folded, {SCN2()}.",
               ["Lang", "Pi", "M", "that", "tstar", "m"])],
        example=dict(
            rows=[["Quantity", "Value", "Meaning"],
                  ["Sample eigenvalues (trace 1)", ", ".join(f"{v:.3g}" for v in DD["ssn"]["ev_b"]), "one direction dominates"],
                  ["Surrogate eigenvalues (trace 1)", ", ".join(f"{v / DD['ssn']['ev_z'].sum():.3g}" for v in DD["ssn"]["ev_z"]), "noise floor lifted"],
                  ["Learned weight r", f"{DD['ssn']['r']:.2f}", "share of the network term"],
                  ["Raw angles", degs(ss["raw"]), f"truth {degs(gt2)}"]],
            notes=[("Read:", "the surrogate flattens the noise floor MUSIC needs."),
                   ("Here:", "the raw pair has one wrong angle."),
                   ("Refine:", "the two-start ML refine fixes it.")],
            syms=["r"]),
        verdict=dict(
            rows=[["The paper says", "Our bench shows"],
                  ["Coherent pairs, MUSIC: 9.47° alone, 2.11° with SubspaceNet (8 elements, 100 snapshots, 10 dB)",
                   f"two-source GOSPA {g2(IV.RAW_OF[IV.SSN]):.2f}° raw (5 elements, 8 snapshots)"],
                  ["Coherent pairs, root-MUSIC: 12.48° alone, 0.20° with SubspaceNet", "not run: we read the surrogate with MUSIC"],
                  ["Works with any subspace method", f"MUSIC, then the ML refine (synthetic-trained net only): {pair(IV.SSN):.2f}° over both nets"],
                  ["Small network", f"{IV.W_SSN:,} weights"]],
            remember=["Learn the covariance, keep MUSIC.",
                      "A matrix times its own conjugate transpose, plus identity, is always a valid covariance.",
                      "With 5 elements and 8 snapshots the gain shrinks."]),
    )

    # ---------------------------------------------------------------- 2.12 DoAFormer
    P["dfm"] = dict(
        paper=[("Papers:", "Vaswani et al. (2017): the transformer. Carion et al. (2020): DETR, set prediction."),
               ("Problem:", "searches over angles are slow; we want angles in one forward pass."),
               ("Idea:", "tokens from the data; attention mixes them; learned queries each output one angle."),
               ("We kept:", "encoder, decoder with queries, a loss over the best source order."),
               ("We changed:", "an uncertainty per angle, and a MAP readout on the likelihood.")],
        idea=("dfm_idea", f"Decoder: where each source query looks (last layer, mean of heads), {SCN2()}.", ["pr_A", "pr_nn", "pr_tok", "m"]),
        flow=[("Tokens", "covariance rows and snapshots"),
              ("Encoder", "self-attention mixes the tokens"),
              ("Decoder", "one learned query per source"),
              ("Heads", "an angle and an uncertainty each"),
              ("MAP readout", "the likelihood polishes the angles")],
        arrows=[r"$\mathbf Z$", r"$\mathbf H$", r"$\mathbf d_m$", r"$\mu_m,\ \sigma_m$"],
        io=(r"$\mathbf X$, $N\times T$", r"$\hat{\boldsymbol\theta}$, $M$ angles"),
        flow_syms=["X", "N", "T", "M", "Z", "Hm", "dm", "mu", "sig", "thatv"],
        steps=[
            st("Attention from scratch",
               [r"\textbf{1. Each token} gives a query, a key and a value: $\mathbf q_n=\mathbf W_Q^T\mathbf h_n$, $\mathbf k_{n'}=\mathbf W_K^T\mathbf h_{n'}$, $\mathbf v_{n'}=\mathbf W_V^T\mathbf h_{n'}$.",
                r"\textbf{2. Score:} $e_{nn'}=\mathbf q_n^T\mathbf k_{n'}/\sqrt{d_h}$: how well key $n'$ answers query $n$.",
                r"\textbf{3. Weights:} $\mathcal A_{nn'}=\operatorname{softmax}_{n'}(e_{nn'})=e^{e_{nn'}}/\sum_{n''}e^{e_{nn''}}$.",
                r"\textbf{4. Output:} $\mathbf o_n=\sum_{n'}\mathcal A_{nn'}\mathbf v_{n'}$: a weighted average of values.",
                r"\textbf{5. Heads:} %d in parallel, each $d_h=%d$ wide; their outputs are joined, then mixed." % (dfm["nh"], dfm["dh"]),
                r"\textbf{6. $\sqrt{d_h}$} keeps the scores from growing with the width."],
               "every token can borrow from the tokens most relevant to it.",
               "each token sees only itself: no mixing of elements and snapshots.",
               "dfm_softmax", f"Token 1's scores and weights, head 1, layer 1, {SCN2()}.",
               ["pr_qkv", "Wqkv", "pr_hn", "pr_nn", "pr_tok", "pr_e", "dh", "pr_A", "pr_sm", "pr_o", "transp"]),
            st("Tokens from the array",
               [r"\textbf{1. Covariance rows:} $\hat{\mathbf R}/\lVert\hat{\mathbf R}\rVert_F$, row $n$ is token $n$ ($N=%d$)." % N,
                r"\textbf{2. Snapshots:} $\mathbf x_t/\lVert\mathbf X\rVert_F$, snapshot $t$ is token $N+t$ ($T=%d$)." % T,
                r"\textbf{3. Complex to real:} $\mathbf z_n=[\operatorname{Re}\ \operatorname{Im}]$, $2N=%d$ values." % (2 * N),
                r"\textbf{4. Scale-free:} dividing by the norm removes the signal level.",
                r"\textbf{5. Embed:} a linear map to width $d=%d$, plus a learned position per token." % dfm["d"]],
               "puts the array's data in the form attention expects.",
               "the network would have to learn the signal level too.",
               "dfm_tokens", f"The {N + T} tokens of the {SCN2()}.",
               ["R", "fro", "N", "nel", "xt", "X", "T", "zn", "pr_tok", "Z", "d", "Win", "Ppos"]),
            st("Encoder: attention plus a small MLP",
               [r"\textbf{1. Layer:} $\mathbf H'=\operatorname{LN}(\mathbf H+\operatorname{MHA}(\mathbf H))$.",
                r"\textbf{2. Then:} $\operatorname{LN}(\mathbf H'+\operatorname{FFN}(\mathbf H'))$, the same MLP on every token.",
                r"\textbf{3. Residual} ($\mathbf H+\dots$): each layer only adds a correction; training stays stable.",
                r"\textbf{4. LN} rescales each token to zero mean, unit spread.",
                r"\textbf{5. Here:} %d layers, %d heads, MLP width %d." % (dfm["n_enc"], dfm["nh"], dfm["ffn"])],
               "mixes covariance and snapshot evidence over several rounds.",
               "one round of attention cannot combine evidence deeply.",
               "dfm_att", f"Layer-1 attention of head 1, {SCN2()}.",
               ["Hm", "LN", "MHA", "FFN", "pr_A", "pr_nn", "pr_tok"]),
            st("Decoder: one learned query per source",
               [r"\textbf{1. DETR's idea:} learned query vectors $\mathbf q_m$, one per source slot.",
                r"\textbf{2. Cross-attention:} each query attends over the encoder's tokens $\mathbf H$.",
                r"\textbf{3. Output} $\mathbf d_m$ per query, then two small heads.",
                r"\textbf{4. Angle:} $\mu_m$ squashed by $\tanh$ into the cone.",
                r"\textbf{5. Uncertainty:} $\sigma_m$ between $\sigma_{\mathrm{lo}}$ and $\sigma_{\mathrm{hi}}$.",
                r"\textbf{6. No peak search:} the angles come out directly."],
               "one forward pass gives M angles and how sure each is.",
               "a spectrum and a peak search would be needed again.",
               "dfm_dec", f"Network angles with their uncertainties, and the MAP readout, {SCN2()}.",
               ["qm", "Hm", "dm", "mu", "sig", "vh", "sl", "M", "m", "theta", "tstar", "that"]),
            st("Training: the best source order",
               [r"\textbf{1. Set prediction:} the queries' order is arbitrary.",
                r"\textbf{2. DETR:} match predictions to truths first (Hungarian), then score.",
                r"\textbf{3. Two sources:} only 2 orders; take the cheaper one.",
                r"\textbf{4. Loss:} $\displaystyle\mathcal L_{\mathrm{angle}}=\min_\Pi\Big(\frac1M\sum_m(\mu_{\Pi(m)}-\theta^\ast_m)^2\Big)^{1/2}$, errors folded into $\pm90^\circ$.",
                r"\textbf{5. Plus} $\mathcal L_{\mathrm{NLL}}$ for $\sigma_m$ (section %s) and a count loss." % IV.SEC_NO["lite"]],
               "no penalty for listing the sources in another order.",
               "the network would chase an arbitrary label order.",
               "dfm_loss", f"The two orders' RMSPE for the network's angles, {SCN2()}.",
               ["Lang", "Pi", "mu", "tstar", "M", "m", "LNLL", "sig"])],
        example=dict(
            rows=[["Quantity", "Value"],
                  ["Tokens", f"{N + T} ({N} covariance rows, {T} snapshots)"],
                  ["Width, heads, layers", f"{dfm['d']}, {dfm['nh']}, {dfm['n_enc']} encoder + {dfm['n_dec']} decoder"],
                  ["Weights", f"{dfm['n_par']:,}"],
                  ["Network angles", degs(dfm["mu"]) + f" (± {', '.join(f'{s:.1f}' for s in dfm['sig'])}°)"],
                  ["After MAP readout", degs(dfm["est"])],
                  ["Truth", degs(gt2)]],
            notes=[("Read:", f"the network alone is {errs(dfm['mu'])} off."),
                   ("Then:", "the MAP readout moves them using the likelihood."),
                   (f"Section {IV.SEC_NO['lite']}:", "the same design, 11× smaller.")]),
        verdict=dict(
            rows=[["The papers say", "Our bench shows"],
                  ["Attention models long-range relations (Vaswani)", f"two-source GOSPA {pair(IV.DFM):.2f}°; rank {I.rank_txt(IV.DFM)} of {len(I.RANK)}"],
                  ["Set prediction removes post-processing (DETR)", "no peak search; a MAP polish only"],
                  ["Large models need much data", f"{dfm['n_par']:,} weights; Lite has {IV.I.N_LEARNED:,}"]],
            remember=["Attention: scores, softmax, weighted average.",
                      "Learned queries output one source each.",
                      "Train with the best source order."]),
    )

    # ---------------------------------------------------------------- 2.13 Lite
    P["lite"] = dict(
        paper=[("Source:", "our own: DoAFormer shrunk to fit a small memory, plus a physics readout."),
               ("Problem:", "a small network places angles a little off; the physics knows better."),
               ("Idea:", "the network says roughly where and how sure; the likelihood places the angle."),
               ("Built on:", "DoAFormer (2.12) and deterministic ML (Part 1)."),
               ("Chosen:", "near DoAFormer's error at a fraction of its memory.")],
        idea=("lite_idea", f"MAP cost around the network's angles, {SCN2()}.", ["mu", "thatv", "theta"]),
        flow=[("Small DoAFormer", "tokens, encoder, decoder, 40k weights"),
              ("Angle and σ", "where, and how sure"),
              ("MAP readout", "likelihood plus the network's prior")],
        arrows=[r"$\mu_m,\ \sigma_m$", r"$\hat{\boldsymbol\theta}$"],
        io=(r"$\mathbf X$, $N\times T$", r"$\hat{\boldsymbol\theta}$, $M$ angles"),
        flow_syms=["X", "N", "T", "M", "mu", "sig", "thatv"],
        steps=[
            st("The network learns its own uncertainty",
               [r"\textbf{1. Model the error} as Gaussian: $\theta^\ast_m\sim\mathcal N(\mu_m,\sigma_m^2)$.",
                r"\textbf{2. Negative log-likelihood:} $\displaystyle\frac{(\theta^\ast_m-\mu_m)^2}{2\sigma_m^2}+\ln\sigma_m+$const.",
                r"\textbf{3. Minimise over $\sigma_m$:} derivative zero at $\sigma_m=|\theta^\ast_m-\mu_m|$.",
                r"\textbf{4. So} $\mathcal L_{\mathrm{NLL}}$ teaches $\sigma_m$ to match the error it tends to make.",
                r"\textbf{5. Stop-gradient} on $\mu_m$ there: the angle is trained by $\mathcal L_{\mathrm{angle}}$ alone."],
               "the readout needs to know how far to trust each angle.",
               "a fixed search window, too wide or too narrow.",
               "lite_sigma", f"Error against σ, {len(DD['sigma']['r'])} multipath scenes: a loose match. The largest errors are cut off.",
               ["tstar", "Ngauss", "mu", "sig", "LNLL", "Lang", "m"]),
            st("MAP: the physics places the angle",
               [r"\textbf{1. Bayes:} $\Pr(\boldsymbol\theta\mid\mathbf X)\propto\Pr(\mathbf X\mid\boldsymbol\theta)\,\Pr(\boldsymbol\theta)$.",
                r"\textbf{2. Likelihood} (Part 1): $-\ln\Pr(\mathbf X\mid\boldsymbol\theta)=NT\ln\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]+$const.",
                r"\textbf{3. Prior} from the network: $-\ln\Pr(\boldsymbol\theta)=\sum_m(\theta_m-\mu_m)^2/(2\sigma_m^2)+$const.",
                r"\textbf{4. Cost:} $\beta\,NT\ln\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]+\sum_m(\theta_m-\mu_m)^2/(2\sigma_m^2)$.",
                r"\textbf{5. $\beta$} weighs the likelihood; tuned on validation (here $%.2f$)." % lt["beta"],
                r"\textbf{6. Pairs} search within $\kappa\sigma_m$ of $\mu_m$, at most $\pm%.0f^\circ$; one source searches the whole cone." % lt["win"]],
               "the network picks the lobe, the likelihood places the angle.",
               "the network's small offsets stay in the answer.",
               "lite_read", f"Network angles ± σ and the MAP pick, {SCN2()}.",
               ["pr_post", "pr_lik", "pr_prior", "thv", "X", "N", "T", "Pp", "R", "pr_tr", "mu", "sig", "beta", "kap", "m", "that", "tstar", "theta"])],
        example=dict(
            rows=[["Quantity", "Value"],
                  ["Weights", f"{lt['n_par']:,}"],
                  ["Network angles", degs(lt["mu"]) + f" (± {', '.join(f'{s:.1f}' for s in lt['sig'])}°)"],
                  ["Likelihood weight β", f"{lt['beta']:.2f}"],
                  ["MAP pick", degs(lt["est"])],
                  ["Truth", degs(gt2)]],
            notes=[("Read:", f"the network is {errs(lt['mu'])} off; the MAP pick {errs(lt['est'])}."),
                   ("Why:", "the likelihood knows the array exactly."),
                   ("Memory:", f"{IV.kb(lt['n_par']):.0f} kB of weights.")],
            syms=["beta"]),
        verdict=dict(
            rows=[["Expected", "Our bench shows"],
                  ["Near DoAFormer with far fewer weights", f"{pair(IV.LITE):.2f}° vs {pair(IV.DFM):.2f}° two-source GOSPA"],
                  ["Fast enough", f"{ms(IV.LITE):.1f} ms per pair scene"],
                  ["Small memory", f"{lt['n_par']:,} weights, {IV.kb(lt['n_par']):.0f} kB"]],
            remember=["A Gaussian likelihood teaches σ the network's own error.",
                      "MAP = likelihood × the network's prior.",
                      "The network picks the lobe; the physics places the angle."],
            syms=["sig", "m"]),
    )

    # ---------------------------------------------------------------- 2.14 DoA-Swin (tried, dropped)
    from swincaps_data import load as _sdload
    TM = _sdload()["timing"]["ms"]
    t_ratio = TM["DoA-Swin (trained)"] / TM["DoAFormer-Lite"]
    pil = {s: json.loads((IV.RES / f"swincaps_pilot_{s}.json").read_text(encoding="utf-8")) for s in ("dev",)}
    spl = pil["dev"]["split"]
    sw_q, tok_q = q["swin"], q["tok"]
    L0, W = sw["L0"], sw["window"]
    P["swin"] = dict(
        paper=[("Paper:", "Liu et al. (2021), Swin Transformer, arxiv.org/abs/2103.14030: attention inside shifted windows."),
               ("Also:", "an Asilomar 2026 talk (Linan, Ratnarajah) applies shifted windows to DoA at low SNR; no public text."),
               ("Problem:", "global attention costs grow with the token count squared."),
               ("Idea:", "attend only inside windows; shift them every other block; merge tokens stage by stage."),
               ("Ours:", "the windows run along the angle axis over three classical spectra.")],
        idea=("swin_idea", f"The input spectra near the pair, windows shaded, {SCN2()}.", ["pr_sbar", "pr_Lw", "theta", "tstar"]),
        flow=[("Spectra", "three spectra and sin θ on one grid"),
              ("Embed", "each bin to a token"),
              ("Window attention", "inside windows of 8 bins"),
              ("Shifted windows", "windows moved by half"),
              ("Merge", "pairs of tokens become one"),
              ("Heads", "presence, offset, σ per token"),
              ("Readout", "pick M tokens, MAP polish")],
        arrows=[r"$4\times%d$" % L0, r"$\boldsymbol\Phi^{(0)}$", None, None, r"$\times3$ stages", r"$\mathrm{pres}(\bar\theta)$"],
        io=(r"$\mathbf X$, $N\times T$", r"$\hat{\boldsymbol\theta}$, $M$ angles"),
        flow_syms=["X", "N", "T", "M", "theta", "pr_Phi", "pr_pres", "pr_thb", "pr_musb", "thatv"],
        steps=[
            st("Why windows: the cost of attention",
               [r"\textbf{1. Global attention:} every token scores every token: $L_{\mathrm t}^2$ scores.",
                r"\textbf{2. Swin's Eq. 1, in 1-D:} $\operatorname{cost}=4L_{\mathrm t}d^2+2L_{\mathrm t}^2d$.",
                r"\textbf{3. Windows of $L_w$:} each token scores only $L_w$ others.",
                r"\textbf{4. Swin's Eq. 2:} $\operatorname{cost}=4L_{\mathrm t}d^2+2L_wL_{\mathrm t}d$: linear in $L_{\mathrm t}$.",
                r"\textbf{5. Here:} $L_{\mathrm t}=%d$ bins, $L_w=%d$, $d=%d$: scores cut %d-fold." % (L0, W, sw["dim"], L0 // W),
                r"\textbf{6. Price:} a token cannot see past its window, until shifts and merges."],
               "long angle axes at a cost that grows only linearly.",
               "a fine angle grid would make attention too costly.",
               "swin_cost", "Multiply-adds of one attention layer, global vs windowed.",
               ["pr_Lt", "pr_cost", "d", "pr_Lw"]),
            st("The input: three spectra on one grid",
               [r"\textbf{1. Beamscan} $s(\theta)$, \textbf{MVDR} $s_{\mathrm{MV}}(\theta)$, \textbf{MUSIC} $S_{\mathrm{MU}}(\theta)$ on %d bins." % sw["n_bins"],
                r"\textbf{2. Each in dB} below its own peak, clipped at $-%g$, divided by %g: values in $[-1,0]$." % (sw["floor_db"], sw["floor_db"]),
                r"\textbf{3. Fourth channel:} $\sin\theta$, so each bin knows where it is.",
                r"\textbf{4. Why three:} they fail differently: wide lobes, few snapshots, coherence.",
                r"\textbf{5. Padded} to $%d$ bins: a whole number of windows." % L0],
               "turns the array data into an image-like strip the windows can scan.",
               "one spectrum's blind spot becomes the network's blind spot.",
               "swin_input", f"The four input channels, {SCN2()}.",
               ["s", "pr_sMV", "SMU", "pr_sbar", "theta", "tstar"]),
            st("Window attention with a position bias",
               [r"\textbf{1. Windows:} the $L_{\mathrm t}$ tokens split into blocks of $L_w=%d$." % W,
                r"\textbf{2. Inside one window:} $\mathbf Q,\mathbf K,\mathbf V$ from the tokens, per head.",
                r"\textbf{3. Swin's Eq. 4:} $\operatorname{softmax}\big(\mathbf Q\mathbf K^T/\sqrt{d_h}+\mathbf b_{\mathrm{rel}}\big)\mathbf V$.",
                r"\textbf{4. $\mathbf b_{\mathrm{rel}}$:} one learned number per relative offset: nearness matters.",
                r"\textbf{5. Block:} $\hat{\boldsymbol\Phi}^{(l)}=\operatorname{W\text{-}MSA}(\operatorname{LN}\boldsymbol\Phi^{(l-1)})+\boldsymbol\Phi^{(l-1)}$, then $\operatorname{FFN}$ with a residual.",
                r"\textbf{6. Same formula} as section %s, only restricted to the window." % IV.SEC_NO["dfm"]],
               "neighbouring angle bins compare their spectra.",
               "each bin would decide alone, from its own values.",
               "swin_watt", f"Trained attention near the first source: square blocks = windows. {UP(SCN2())}.",
               ["pr_Lt", "pr_Lw", "pr_QKV", "pr_sm", "dh", "pr_brel", "pr_Phi", "pr_l", "pr_WMSA", "LN", "FFN", "transp", "theta"]),
            st("Shifted windows connect the blocks",
               [r"\textbf{1. Problem:} two bins on either side of a window edge never meet.",
                r"\textbf{2. Every second block} moves the windows by $L_w/2$: Swin's Eq. 3 alternates W-MSA and SW-MSA.",
                r"\textbf{3. Trick:} $\operatorname{roll}$ the tokens by $L_w/2$, use the same windows, roll back.",
                r"\textbf{4. The last window} then mixes both ends of the axis: $\mathbf M_{\mathrm{sh}}$ blocks those pairs.",
                r"\textbf{5. Two blocks:} each token reaches up to $2$ windows; stages widen it further."],
               "information crosses window edges at no extra cost.",
               "each window stays an island; sources at an edge are split.",
               "swin_shift", f"Trained attention of block 2: the blocks sit half a window over. {UP(SCN2())}.",
               ["pr_Lw", "pr_roll", "pr_Msh", "pr_WMSA", "theta"]),
            st("Merging: a coarser, wider view",
               [r"\textbf{1. Merge:} join each pair of neighbouring tokens: $2d$ values.",
                r"\textbf{2. Project:} $\mathbf W_{\mathrm m}$ maps them back to $d$ (Swin joins four and doubles the width).",
                r"\textbf{3. Tokens halve} each stage: $%s$." % r"\to".join(str(v) for v in sw["stage_len"]),
                r"\textbf{4. Windows keep $L_w$} tokens, so each window covers twice the angle.",
                r"\textbf{5. Reach:} a token sees about $%s$ degrees, stage by stage." % r",\ ".join(f"{v:.0f}" for v in sw["reach"])],
               "a hierarchy: fine detail first, wide context later.",
               "a token never sees a source more than one window away.",
               "swin_merge", "How far one token sees, per stage (median over the axis).",
               ["pr_Wm", "d", "pr_Lw", "pr_Lt"]),
            st("Heads and training targets",
               [r"\textbf{1. Each last-stage token} (centre $\bar\theta$, $%g^\circ$ wide) gives three numbers." % sw["tok_deg"],
                r"\textbf{2. Presence:} $\mathrm{pres}(\bar\theta)=\operatorname{sigmoid}(\cdot)$, the chance a source is inside.",
                r"\textbf{3. Angle:} $\mu(\bar\theta)=\bar\theta+\mathrm{off}(\bar\theta)$, offset up to $\pm%g^\circ$; and $\sigma(\bar\theta)$." % sw["offset_deg"],
                r"\textbf{4. Targets:} presence 1 at the token holding a truth, 0 elsewhere.",
                r"\textbf{5. Loss:} $\mathcal L_{\mathrm{angle}}+\mathcal L_{\mathrm{NLL}}$ at the true tokens, plus $\mathcal L_{\mathrm{BCE}}$ over all, weighted."],
               "turns the strip of tokens into 'is a source here, and where exactly'.",
               "no way to read angles out of token features.",
               "swin_pres", f"Presence per token after training (run 2), targets and picks, {SCN2()}.",
               ["pr_thb", "pr_pres", "pr_sigm", "pr_musb", "pr_off", "pr_bce", "Lang", "LNLL", "M", "tstar"]),
            st("Reading out the angles",
               [r"\textbf{1. Pick} the $M$ tokens of highest presence, at least %d tokens apart." % sw["min_sep_tok"],
                r"\textbf{2. Their} $\mu(\bar\theta)$ and $\sigma(\bar\theta)$ become $\mu_m,\sigma_m$.",
                r"\textbf{3. MAP readout} as Lite (2.13): likelihood plus the Gaussian prior.",
                r"\textbf{4. Here:} picks at $%s$; MAP gives $%s$." % (r",\ ".join(f"{v:.1f}^\\circ" for v in sw["raw"]), r",\ ".join(f"{v:.1f}^\\circ" for v in sw["est"])),
                r"\textbf{5. Weak point:} if the spectra show one lobe, the wrong token may win."],
               "angles and their trust from token scores.",
               "a peak search over the presence would be needed.",
               "swin_read", f"Picked tokens' angles ± σ and the MAP pick, {SCN2()}.",
               ["M", "pr_musb", "pr_thb", "mu", "sig", "m", "that", "tstar", "theta"]),
            st("Step C: a covariance token",
               [r"\textbf{1. Diagnosis:} on dev, the spectra show both sources on only $%.0f\,\%%$ of multipath scenes." % (100 * spl["multipath"]["share_shown"]),
                r"\textbf{2. Lite reads $\hat{\mathbf R}$ itself;} Swin saw only spectra.",
                r"\textbf{3. Fix, per bin:} real and imaginary parts of $\hat{\mathbf R}\,\tilde{\mathbf a}(\theta)/\lVert\hat{\mathbf R}\rVert_F$: $2N=%d$ more channels." % (2 * N),
                r"\textbf{4. Fix, for all:} a token $\mathbf g$ from $\hat{\mathbf R}/\lVert\hat{\mathbf R}\rVert_F$ and $M$. Each window reads $\mathbf g$; $\mathbf g$ reads all tokens.",
                r"\textbf{5. Cost:} $%s$ more weights ($%s$ in all)." % (f"{sw['n_par_c'] - sw['n_par']:,}".replace(",", "{,}"), f"{sw['n_par_c']:,}".replace(",", "{,}")),
                r"\textbf{6. Result:} closer to Lite, still behind on every split."],
               "gives the windows the covariance evidence the spectra lose.",
               "pairs no spectrum shows stay invisible to the network.",
               "swin_tok", f"Presence without and with the covariance inputs, {SCN2()}.",
               ["R", "at", "fro", "N", "M", "pr_gtok", "pr_pres", "pr_thb", "theta", "tstar"])],
        pseudo=[(r"$\bar s_1,\bar s_2,\bar s_3,\sin\theta\leftarrow$ spectra of $\mathbf X$ on the grid, padded to $%d$ bins" % L0,
                 "the image-like input strip", "1", "DoASwinNet.spectra"),
                (r"$\boldsymbol\Phi^{(0)}\leftarrow\operatorname{LN}(\text{linear}(\text{bin channels}))$", "one token per bin", "2",
                 "DoASwin.embed, embed_norm"),
                (r"\textbf{for} stage $=1..3$:", "fine to coarse", "3--5", "DoASwin.forward"),
                (r"\quad block 1: $\operatorname{W\text{-}MSA}$ + $\operatorname{FFN}$, residuals", "mix within windows", "3", "SwinBlock1D (shift 0)"),
                (r"\quad block 2: $\operatorname{roll}$, $\operatorname{SW\text{-}MSA}$ with $\mathbf M_{\mathrm{sh}}$, roll back, $\operatorname{FFN}$",
                 "cross window edges", "4", "SwinBlock1D (shift 4)"),
                (r"\quad \textbf{if} not last: merge neighbours, $\mathbf W_{\mathrm m}$", "halve tokens, widen reach", "5", "PatchMerge1D"),
                (r"$\mathrm{pres},\mu,\sigma\leftarrow$ heads on each last-stage token", "where sources may be", "6",
                 "presence_head, offset_head, sigma_head"),
                (r"pick $M$ tokens of highest $\mathrm{pres}$, spaced", "one token per source", "7", "DoASwin.propose"),
                (r"$\hat{\boldsymbol\theta}\leftarrow$ MAP readout near $\mu_m$ within $\kappa\sigma_m$", "physics places the angles", "7",
                 "map_readout")],
        pseudo_syms=["X", "pr_sbar", "theta", "pr_Phi", "LN", "pr_WMSA", "FFN", "pr_roll", "pr_Msh", "pr_Wm", "pr_pres",
                     "M", "mu", "sig", "thatv", "kap", "m"],
        example=dict(
            rows=[["Quantity", "Value"],
                  ["Bins, window, shift", f"{L0}, {W}, {sw['shift']}"],
                  ["Tokens per stage", " → ".join(str(v) for v in sw["stage_len"])],
                  ["Width, heads, blocks", f"{sw['dim']}, {sw['heads']}, {'+'.join(str(v) for v in sw['depths'])}"],
                  ["Weights (run 2; step C)", f"{sw['n_par']:,}; {sw['n_par_c']:,}"],
                  ["Picked tokens' angles", degs(sw["raw"])],
                  ["MAP readout (run 2; step C)", f"{degs(sw['est'])}; {degs(sw['est_c'])}"],
                  ["Truth", degs(gt2)]],
            notes=[("Read:", "the presence peaks are weak and wide on this echo pair."),
                   ("MAP:", "the likelihood pulls run 2's picks to the truth here."),
                   ("Not always:", "a wrong pick sends the MAP search to the wrong lobe.")]),
        verdict=dict(
            rows=[["The sources say", "Our pilot shows"],
                  ["Swin: linear cost, state of the art on images (87.3 % ImageNet top-1)",
                   f"trails Lite in {sw_q['dev'][0][2]} of {sw_q['dev'][1]} pair cells (dev), "
                   f"{sw_q['held'][0][2]} of {sw_q['held'][1]} (held-out)"],
                  ["Talk: shifted windows help at low SNR", "not seen at 6–12 dB on our array; no unshifted control was run"],
                  ["Step C: covariance token", f"still trails Lite in {tok_q['held'][0][2]} of {tok_q['held'][1]} held-out cells"],
                  ["Run time", f"{t_ratio:.2f}× Lite's time"]],
            remember=["Windows make attention linear in length; shifts and merges widen the view.",
                      "On a 5-element array the spectra hide close pairs.",
                      "So the windows see too little: dropped after step C."]),
    )
    return P


# ================================================================ slides
def init(iv):
    """After the deck's own symbol check (and, in Full, the deep dives' init): load the data, add the primer symbols
    (their sizes too, in Full), check one meaning per symbol, draw every figure, build the content."""
    global IV, A, B, C, D, DD, FIGD, SPECS
    IV, A, B, C = iv, iv.A, iv.B, iv.C
    D, DD = PD.load(), DDM.load()
    assert D["seed2"] == DD["seed"] and np.allclose(D["gt2"], np.sort(DD["model"]["gt"])), "primer and deep data disagree"
    syms = _syms()
    for k, (tex, mean, unit, size) in syms.items():
        assert k not in A.SYM, k
        A.SYM[k] = (tex, mean, unit)
        if iv.DEEP:
            iv.DEEP.SZ[k] = size
    _check_meanings(list(syms))
    FIGD = iv.FIGD / "primer"
    FIGD.mkdir(parents=True, exist_ok=True)
    for fn in FIGS:
        with plt.rc_context(RC):
            fn()
    SPECS = _specs()
    for key, P in SPECS.items():
        used = set(P["flow_syms"]) | set(P["idea"][2]) | {k for s in P["steps"] for k in s["syms"]} | set(P.get("pseudo_syms", []))
        used |= set(P["example"].get("syms", [])) | set(P["verdict"].get("syms", []))
        missing = sorted(k for k in used if k not in A.SYM)
        assert not missing, f"primer {key}: no legend entry for {missing}"
        named = sorted(k for k in used if any(w in A.SYM[k][1] for w in IV.FORBIDDEN))
        assert not named, f"primer {key}: legend meanings name internal tools: {named}"
        _check_meanings(sorted(used))


def _set_widths(key):
    """Full legends give Lite's widths; from the DoAFormer section's first slide to its last they give DoAFormer's."""
    if IV.DEEP:
        net = D["dfm"] if key == "dfm" else DD["lite"]
        IV.DEEP.SZ.update(ZS.network(*D["x2"].shape, net["d"], net["dh"]))


def _new(no, j, title, theme, sub):
    sl = IV.new(f"{no}.P{j} {title}", theme, sub, part="P")
    return sl


def _figure(sl, name, cap, x, y, w, hmax):
    from PIL import Image
    png = FIGD / f"{name}.png"
    with Image.open(png) as im:
        asp = im.size[1] / im.size[0]
    ph = min(w * asp, hmax)
    pw = ph / asp
    sl.shapes.add_picture(str(png), IV.Inches(x + (w - pw) / 2), IV.Inches(y), IV.Inches(pw), IV.Inches(ph))
    A.text(sl, x, y + ph + 0.02, w, 0.42, cap, size=A.CAP_PT, color=A.COL_SUB)
    return y + ph + 0.45


def _notes(sl, s):
    A.notes(sl, s + "\nData: deck/interview_primer_data.py (interview_primer.pkl) and the deep-dive cache; "
            "figures: deck/interview_primer.py.")


def paper_slide(no, j, n, theme, name, P):
    sl = _new(no, j, "The paper and its idea", theme, f"{name} · primer {j} of {n}")
    A.bullets(sl, IV.LX, IV.TOP, IV.LW, 4.2, P["paper"], size=PAPER_PT)
    yb = IV.TOP + A.bul_need(IV.LW, P["paper"], PAPER_PT) + 0.15
    fig, cap, syms = P["idea"]
    yr = _figure(sl, fig, cap, IV.RX, IV.TOP, IV.RW, FIG_MAX_H)
    IV.legend_in(sl, syms, [(IV.LX, yb, IV.LW, IV.BOTTOM - yb), (IV.RX, yr, IV.RW, IV.BOTTOM - yr)])
    _notes(sl, "Say the problem first, then the one idea, then what we kept and changed.")
    return sl


def flow_slide(no, j, n, theme, name, P):
    sl = _new(no, j, "The flow in plain words", theme, f"{name} · primer {j} of {n} · the purpose under each box")
    col = B.THEMES[theme][1]
    labels = [f"{i + 1}\n{b}" for i, (b, _) in enumerate(P["flow"])]
    pos = IV.chain(sl, labels, P["arrows"], col, y=1.3, h=0.95, size=12 if len(labels) > 5 else 13)
    for (bx, bw), (_, purpose) in zip(pos, P["flow"]):
        A.text(sl, bx - 0.05, 2.75, bw + 0.1, 1.2, purpose, size=PURPOSE_PT)
    inp, out = P["io"]
    A.text(sl, IV.LX, 4.0, 1.0, 0.35, "In:", size=BUL, bold=True)
    A.place(sl, A.tex_png(inp, 14), IV.LX + 0.55, 4.0, 5.6, what="primer flow in")
    A.text(sl, IV.LX, 4.45, 1.0, 0.35, "Out:", size=BUL, bold=True)
    A.place(sl, A.tex_png(out, 14), IV.LX + 0.55, 4.45, 5.6, what="primer flow out")
    IV.legend_in(sl, P["flow_syms"], [(IV.LX, 5.0, 12.5, IV.BOTTOM - 5.0), (6.6, 4.0, 6.3, IV.BOTTOM - 4.0)])
    _notes(sl, "Walk left to right: say each box's purpose, not its formula.")
    return sl


def step_slide(no, j, n, theme, name, k, s):
    sl = _new(no, j, f"Step {k}: {s['title']}", theme, f"{name} · primer {j} of {n}")
    y = IV.eq_lines(sl, s["lines"], IV.LX, IV.TOP, IV.LW, pt=STEP_PT, gap=GAP, what=f"primer {no} step {k}")
    items = [("Purpose:", s["purpose"]), ("Without it:", s["without"])] + s["extra"]
    A.bullets(sl, IV.LX, y + 0.04, IV.LW, IV.BOTTOM - y - 0.04, items, size=BUL)
    yb = y + 0.04 + A.bul_need(IV.LW, items, BUL) + 0.1
    yr = _figure(sl, s["fig"], s["cap"], IV.RX, IV.TOP, IV.RW, FIG_MAX_H)
    IV.legend_in(sl, s["syms"], [(IV.LX, yb, IV.LW, IV.BOTTOM - yb), (IV.RX, yr, IV.RW, IV.BOTTOM - yr)])
    _notes(sl, f"Plot: interview_primer.fig_{s['fig']}. Derive each line aloud; every symbol is in the legend.")
    return sl


def example_slide(no, j, n, theme, name, P):
    sl = _new(no, j, "Worked example: the scene's own numbers", theme, f"{name} · primer {j} of {n}")
    ex = P["example"]
    rows = ex["rows"]
    ncol = len(rows[0])
    w = 8.0
    col_w = [w / ncol] * ncol if ncol != 3 else [2.9, 2.6, 2.5]
    C.table(sl, IV.LX, IV.TOP, w, rows, col_w, size=12 if len(rows) < 10 else 11)
    A.bullets(sl, 8.7, IV.TOP, 4.3, 4.5, ex["notes"], size=BUL)
    if ex.get("syms"):
        yl = IV.TOP + A.bul_need(4.3, ex["notes"], BUL) + 0.2
        IV.legend_in(sl, ex["syms"], [(8.7, yl, 4.3, IV.BOTTOM - yl)])
    _notes(sl, "Numbers from the real run on the stated scene; read them left to right.")
    return sl


def pseudo(no, theme, name, P):
    alg = dict(name=name, theme=theme, key=f"primer_{no}", pseudo=P["pseudo"], pseudo_syms=P["pseudo_syms"])
    n0 = len(B.prs.slides)
    A.pseudo_slides(no, alg)
    for k in range(n0 + 1, len(B.prs.slides) + 1):
        IV.PART_OF.append((k, "P"))


def verdict_slide(no, j, n, theme, name, P):
    sl = _new(no, j, "The paper's claims against our bench", theme, f"{name} · primer {j} of {n}")
    v = P["verdict"]
    C.table(sl, IV.LX, IV.TOP, 12.5, v["rows"], [6.0, 6.5], size=13)
    y = IV.TOP + 0.42 * len(v["rows"]) + 0.5
    A.text(sl, IV.LX, y, 3.0, 0.35, "Remember:", size=BUL + 1, bold=True)
    A.bullets(sl, IV.LX, y + 0.4, 12.5, IV.BOTTOM - y - 0.4, v["remember"], size=BUL + 1)
    if v.get("syms"):
        yl = y + 0.4 + A.bul_need(12.5, v["remember"], BUL + 1) + 0.15
        IV.legend_in(sl, v["syms"], [(IV.LX, yl, 12.5, IV.BOTTOM - yl)])
    _notes(sl, "Claims from the paper; numbers from the bench (eval_150, two-source means over 12 cells).")
    return sl


def section(no, key, name, theme):
    """All primer slides of one section, before its expert slides."""
    _set_widths(key)
    P = SPECS[key]
    n = 2 + len(P["steps"]) + 2
    j = 1
    first = paper_slide(no, j, n, theme, name, P)
    j += 1
    flow_slide(no, j, n, theme, name, P)
    for k, s in enumerate(P["steps"], 1):
        j += 1
        step_slide(no, j, n, theme, name, k, s)
    j += 1
    example_slide(no, j, n, theme, name, P)
    if P.get("pseudo"):
        pseudo(no, theme, name, P)
    j += 1
    verdict_slide(no, j, n, theme, name, P)
    return first
