"""Design deck: DoA-Swin and DoA-Caps, two networks after the Asilomar 2026 talks (2026-12-15).

The user: "First create a presentation for the design of these two algorithms. Block diagram like the other
presentations you made. We would like to get a comparison table that compares these algorithms with the already
implemented algorithms and tradeoff".

Structure (the design-presentation skill, through build_algo_deck's own slide kinds): per design a block diagram,
one slide per block (LaTeX equations, a plot from a real run, legend, bullets), then the pseudocode; then the
comparison with the bench rows, the trade-offs and the pilot plan; then the pilot's results (2026-12-15, the user:
"Run them and update the comparison tables so we can get a hint on whether they are good"). The block slides show the
untrained prototypes (src/models_pack/doa_swin.py, doa_caps.py); the comparison and pilot slides the trained checkpoints
(deck/retrain_150.py doaswin / doacaps), scored by deck/swincaps_pilot.py on dev, held-out and the bench.
Every number is read at build time: the prototypes and plots from deck/swincaps_data.py's cache (run it first),
the bench rows from build_impl_deck (eval_150.json), timing.json, net_cost.json and the training record.

    python deck/swincaps_pilot.py dev|held|bench (after the trainings), then
    python deck/swincaps_data.py && python deck/build_swincaps_deck.py
    -> G:/My Drive/DOA_AI/DOA_AI_Design_SwinCaps.pptx
"""
import sys, re, json
from pathlib import Path
REPO = Path(r"C:/GitHub/DUNCS")
for p in (str(REPO), str(REPO / "deck")):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pptx import Presentation
from pptx.util import Inches
import build_algo_deck as A          # LaTeX renderer, legends, symbol table, the three slide kinds
import build_impl_deck as I          # the bench ranking and its rows
import build_compact_deck as C
import build_deck as B
import pptx_runs
import swincaps_data as SD

OUT = Path(r"G:/My Drive/DOA_AI/DOA_AI_Design_SwinCaps.pptx")
FIGD = REPO / "data/simulations/Plots/swincaps"
FIGD.mkdir(parents=True, exist_ok=True)
D = SD.load()
SW, CP, SP, LT, TM = D["swin"], D["caps"], D["spec"], D["lite"], D["timing"]
TIMING = json.loads((REPO / "data/simulations/explorer/timing.json").read_text(encoding="utf-8"))
TR62 = json.loads((REPO / "data/simulations/results/task62_train_record.json").read_text(encoding="utf-8"))
N_TRAIN, N_VAL = (int(v.replace(",", "")) for v in re.search(r"([\d,]+) train / ([\d,]+) val", TR62["note"]).groups())
EPOCHS = TR62["runs"]["Lite synth"]["epochs"]
assert A.META["pair"]["seed"] == D["seed"], (A.META["pair"], D["seed"])
N_EL, T_SN = I.N_EL, I.T_SNAP
M2 = len(D["gt"])
LOW = D["low_snr"]
SWIN_PY, CAPS_PY, LITE_PY, DATA_PY = ("src/models_pack/doa_swin.py", "src/models_pack/doa_caps.py",
                                      "src/models_pack/doa_former_lite.py", "deck/swincaps_data.py")
A.FIGS = FIGD                        # block_slide reads its plots from here
A.FG = f"deck/build_swincaps_deck.py (arrays: {DATA_PY})"
DEG = lambda v: rf"{v:.1f}^\circ"
CHOSEN_TH = {"swin": "DUNCS", "caps": "SubspaceNet"}

# ---------------------------------------------------------------- names, rows and costs of the bench
LITE, DFM, DU, SSN, RAW = I.LITE, I.DFM, I.DU, "SubspaceNet-MUSIC", I.RAW_MF
SWIN, CAPS = "DoA-Swin (pilot)", "DoA-Caps (pilot)"
# Pilot steps A and B (2026-12-16, the user: "Implement A and B and update the deck"): A = Swin's network angles, then
# MUSIC's ML refine; B = Swin retrained with the covariance channels, with Lite's MAP readout or with A's.
SWIN_A, SWIN_B0, SWIN_BR = "DoA-Swin + ML refine (A)", "DoA-Swin-Cov (B)", "DoA-Swin-Cov + ML refine (B)"
# Pilot step C (2026-12-16, the user: "Implement C"): step B plus one covariance token that every window reads and
# that reads every token, in every block; the test of whether B's windows see too little of the angle axis.
SWIN_C = "DoA-Swin-Tok (C)"
SWIN_C0 = "DoA-Swin-Tok, no M (C ablation)"      # the design's follow-up: the token without M (not a bench candidate)
SWIN_VARS = (SWIN, SWIN_A, SWIN_B0, SWIN_BR, SWIN_C)
DESIGNS = SWIN_VARS + (CAPS,)
SHORT = {SWIN: "Swin", SWIN_A: "Swin A", SWIN_B0: "Swin B", SWIN_BR: "Swin B + refine", SWIN_C: "Swin C", CAPS: "Caps",
         SWIN_C0: "Swin C, no M"}
TKEY = {I.ML_BS: "ml", I.ML_2D: "ml2d", "MUSIC (classical)": "music", I.BASE: "mfocuss", "IAA": "iaa", DU: "du",
        SSN: "ssn", DFM: "dfm", LITE: "lite"}
WEIGHTS = {LITE: I.N_LEARNED, DFM: I.DF_PARAMS, SSN: I.COST["params"][SSN], DU: I.DU_PARAMS,
           SWIN: SW["params"]["total"], CAPS: CP["params"]["total"]}
assert WEIGHTS[LITE] == I.COST["params"][LITE]
ms_bench = lambda m: 1e3 * TIMING[TKEY[m]]["pair"]
# A design's time on the bench rows' scale: Lite's bench time x the design / Lite ratio measured in one run.
# The trained pilot checkpoints' times (their sigma sets the readout window); swincaps_data times them when they exist.
TRAINED_MS = {SWIN: TM["ms"]["DoA-Swin (trained)"], CAPS: TM["ms"]["DoA-Caps (trained)"]}
RATIO = {m: v / TM["ms"]["DoAFormer-Lite"] for m, v in TRAINED_MS.items()}
ms_row = lambda m: RATIO[m] * ms_bench(LITE) if m in RATIO else ms_bench(m) if m in TKEY else None
NAME = lambda m: m if m in DESIGNS else C.shown(m)
kb = lambda n: 4 * n / 1e3
mem = lambda n: "none" if not n else (f"{kb(n):.1f} kB" if kb(n) < 1e3 else f"{kb(n) / 1e3:.2f} MB")

# ---------------------------------------------------------------- symbols this deck adds (one meaning each, deck-wide)
# build_algo_deck's "k" (MFOCUSS layer) does not appear here: this deck gives it its own meaning.
L0, NB, NP, W, SH = SW["L0"], SW["n_bins"], SW["n_pad"], SW["window"], SW["shift"]
DM, NH = SW["dim"], SW["heads"]
STL = SW["stage_len"]
NTOK, DE, NPRIM, CPT, CD, NS, SDIM, RIT = CP["n_tok"], CP["d"], CP["n_prim"], CP["caps_per_token"], CP["caps_dim"], \
    CP["n_src"], CP["src_dim"], CP["routing_iters"]
FL = SW["floor_db"]
OVERRIDE = {"k": ("k", "token index along the angle axis (of the current stage)", "--")}
NEW_SYM = {
    "Th5": (r"\Theta_{0.5}", rf"input grid: ${SW['lo_deg']:g}^\circ$ to ${-SW['lo_deg']:g}^\circ$ in ${SW['bin_deg']:g}^\circ$ "
            rf"steps, {NB} bins", "--"),
    "sMV": (r"s_{\mathrm{MV}}(\theta)", "MVDR (Capon) power spectrum", "power"),
    "sMU": (r"s_{\mathrm{MU}}(\theta)", r"MUSIC power spectrum", "power"),
    "sbar": (r"\bar s,\ \bar s_{\mathrm{MV}},\ \bar s_{\mathrm{MU}}", rf"the spectra in dB below their own peak, clipped at "
             rf"$-{FL:g}$, divided by {FL:g}", "--"),
    "thk": (r"\theta_k", r"azimuth of input bin $k$", "deg"),
    "F0": (r"\mathbf F^{(0)}", rf"embedded tokens: one row per bin, ${L0}\times{DM}$", "--"),
    "Fcur": (r"\mathbf F", "the current stage's token features, one row per token", "--"),
    "Fw": (r"\mathbf F_w", r"the rows of $\mathbf F$ in one window", "--"),
    "Fst": (r"\mathbf F^{(1)},\,\mathbf F^{(2)},\,\mathbf F^{(3)}", "token features after stages 1, 2 and 3",
            "--"),
    "fk": (r"\mathbf f_k", r"row $k$ of the current features: token $k$", "--"),
    "We": (r"\mathbf W_{\mathrm e}", r"bin embedding: a bin's inputs to width $d$", "--"),
    "Lw": (r"L_w", "window length", "tokens"),
    "QKV": (r"\mathbf Q,\,\mathbf K,\,\mathbf V", "queries, keys and values of one window and head", "--"),
    "dh": (r"d_h", "width of one attention head", "--"),
    "brel": (r"\mathbf b_{\mathrm{rel}}", r"learned bias per relative offset and head, added to the scores", "--"),
    "WMSA": (r"\operatorname{W\text{-}MSA},\ \operatorname{SW\text{-}MSA}", "multi-head attention within windows; within shifted windows", "--"),
    "roll": (r"\operatorname{roll}_{L_w/2}", "cyclic shift of the tokens by half a window", "--"),
    "Om": (r"\boldsymbol\Omega", r"shift mask: $0$ within one region, $-\infty$ across regions", "--"),
    "Wm": (r"\mathbf W_{\mathrm m}", r"merge projection, $2d$ to $d$", "--"),
    "thbar": (r"\bar\theta_k", r"centre azimuth of last-stage token $k$", "deg"),
    "pik": (r"\pi_k", r"presence: probability that token $k$ holds a source", "--"),
    "muk": (r"\mu_k,\ \sigma_k", r"angle and uncertainty proposed by token $k$", "deg"),
    "om3": (r"\boldsymbol\omega_\pi,\,\boldsymbol\omega_\delta,\,\boldsymbol\omega_\sigma", "presence, offset and uncertainty head weights", "--"),
    "tgt": (r"\pi^\ast_k,\ \delta^\ast_k", r"targets: 1 at the token holding a true angle, else 0; its offset $\theta^\ast-\bar\theta_k$", "--"),
    "loss": (r"\mathcal L,\ \operatorname{BCE}", "training loss; binary cross-entropy", "--"),
    "fns": (r"\tanh,\ \operatorname{sigmoid},\ \operatorname{softmax}", "standard squashing functions", "--"),
    "hn": (r"\mathbf h_n", r"row $n$ of $\mathbf H$: token $n$ after the encoder", "--"),
    "ui": (r"\mathbf u_i", rf"primary capsule $i$: {CD} values", "--"),
    "Wp": (r"\mathbf W_{\mathrm p}", rf"primary-capsule projection, ${DE}\to{CPT}\times{CD}$", "--"),
    "sq": (r"\operatorname{squash}", r"scales a vector's length to $\lVert\mathbf y\rVert^2/(1+\lVert\mathbf y\rVert^2)$, below 1", "--"),
    "yv": (r"\mathbf y", "any vector the squash acts on", "--"),
    "nrm": (r"\lVert\cdot\rVert", "Euclidean length of a vector", "--"),
    "uh": (r"\hat{\mathbf u}_{j|i}", r"capsule $i$'s vote for source capsule $j$", "--"),
    "Wij": (r"\mathbf W_{ij}", rf"learned ${SDIM}\times{CD}$ vote transform", "--"),
    "bij": (r"b_{ij}", "routing logit: the agreement summed so far", "--"),
    "cij": (r"c_{ij}", r"coupling: the share of capsule $i$'s vote sent to $j$", "--"),
    "sj": (r"\mathbf s_j", r"coupled sum of the votes for $j$", "--"),
    "vj": (r"\mathbf v_j", rf"source capsule $j$: {SDIM} values; its length is the presence", "--"),
    "ij": (r"i,\ j", rf"primary capsule ($1..{NPRIM}$); source capsule ($1..{NS}$)", "--"),
    "omc": (r"\boldsymbol\omega_\mu,\,\boldsymbol\omega_\sigma", "angle and uncertainty head weights", "--"),
    "Ww": (r"\mathbf W_w", rf"beamformer head: {SDIM} values to $N$ complex weights", "--"),
    "wj": (r"\mathbf w_j", r"source $j$'s beamformer weights", "--"),
    "wzf": (r"\mathbf w^{\mathrm{ZF}}_m", r"zero-forcing weights: row $m$ of $\mathbf A^{+}$, conjugated", "--"),
    "wmv": (r"\mathbf w^{\mathrm{MV}}_m", r"MVDR weights towards $\theta^\ast_m$", "--"),
    "Ap": (r"\mathbf A^{+}", r"pseudo-inverse $(\mathbf A^H\mathbf A)^{-1}\mathbf A^H$", "--"),
    "Rph": (r"\mathbf R_{\mathrm{phys}}(\boldsymbol\theta)", "covariance rebuilt from the angles", "--"),
    "etah": (r"\hat\eta", "noise power the angles leave unexplained, per element", "power"),
    "Lph": (r"\mathcal L_{\mathrm{phys}}", "physics loss: relative misfit of the rebuilt covariance", "--"),
    "Id": (r"\mathbf I", "identity matrix", "--"),
    "cor": (r"\operatorname{corr}_m", r"$|$correlation$|$ of a beamformer's output with path $m$'s true waveform", "--"),
    "Jn": (r"J", "source capsules: the most sources a scene holds", "--"),
    "muv": (r"\boldsymbol\mu", r"the proposed angles $(\mu_1,\dots,\mu_M)$", "deg"),
    "Attn": (r"\operatorname{Attn}", "attention output of one window and head", "--"),
    # pilot steps A and B (2026-12-16)
    "Rn": (r"\mathbf R_n", r"$\hat{\mathbf R}$ scaled to unit Frobenius norm (as Lite's tokens)", "--"),
    "ck": (r"\mathbf c(\theta_k)", r"step B's covariance channels of bin $k$: $2N$ real values", "--"),
    "ReIm": (r"\operatorname{Re},\ \operatorname{Im}", "real and imaginary part", "--"),
    "kn": (r"k_1,\dots,k_N", r"any $N$ distinct input bins", "--"),
    # pilot step C (2026-12-16)
    "gtok": (r"\mathbf g", r"step C's covariance token: one row of width $d$, read by every window", "--"),
    "g0": (r"\mathbf g^{(0)}", "the token before the first block", "--"),
    "Wg": (r"\mathbf W_{\mathrm g}", r"token embedding: $N^2+2$ inputs to width $d$", "--"),
    "vech": (r"\operatorname{vec}_{\mathrm h}\mathbf R_n", r"$\mathbf R_n$ as $N^2$ reals: its diagonal, then Re and Im "
             r"above it", "--"),
    "oM": (r"\mathbf o_M", r"one-hot of the source count $M$ (two classes)", "--"),
    "kvg": (r"\mathbf q_g,\ \mathbf k_g,\ \mathbf v_g", r"the token's query, key and value: the block's own projections "
            r"of $\operatorname{LN}\mathbf g$", "--"),
    "KVa": (r"\mathbf K_{\mathrm{all}},\ \mathbf V_{\mathrm{all}}", "keys and values of every token of the stage", "--"),
    "agk": (r"\alpha_{g\to k}", r"share of the token's attention on token $k$", "--"),
    "akg": (r"\alpha_{k\to g}", r"share of token $k$'s attention on the token", "--"),
}
_tex = {v[0] for v in A.SYM.values()}
assert not [k for k, v in NEW_SYM.items() if k in A.SYM or v[0] in _tex], "a new symbol reuses an existing key or symbol"
A.SYM.update(NEW_SYM)
A.SYM.update(OVERRIDE)


# ================================================================ figures (from the cached real runs)
INK = "#1C2129"
C_BF, C_MV, C_MU, C_ZF, C_GT = "#1F4E79", "#C0392B", "#7D3C98", "#2D8A4E", "#555555"
MK_EVERY = 100                                     # one marker per 10 deg on the 0.1-deg grid


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGD / f"{name}.png", dpi=200)
    plt.close(fig)


def truth(ax, gt=None):
    for t in (D["gt"] if gt is None else gt):
        ax.axvline(t, color=C_GT, ls="--", lw=1.0)


def fig_sw1():
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    for ax, k, ttl in zip(axs, ("hi", "lo"), (f"{D['snr']:.0f} dB (the bench scene)", f"{LOW:g} dB (same draws)")):
        s = SP[k]
        for key, col, mk, lab in (("bf", C_BF, "o", "beamscan"), ("mvdr", C_MV, "s", "MVDR"), ("music", C_MU, "^", "MUSIC")):
            ax.plot(s["az"], s[key], color=col, lw=1.4, marker=mk, markevery=MK_EVERY, ms=5, label=lab)
        truth(ax)
        ax.set_ylim(-FL - 5, 2); ax.set_xlim(-D["cone"], D["cone"])
        ax.set_title(ttl, fontsize=10); ax.set_xlabel("azimuth [deg]"); ax.grid(alpha=0.3)
    axs[0].set_ylabel("power below its peak [dB]")
    axs[0].legend(fontsize=8.5, loc="lower left", frameon=False)
    save(fig, "sw_1")


def fig_sw2():
    fig, axs = plt.subplots(2, 1, figsize=(9.2, 3.6), sharex=True)
    rows = ["beamscan", "MVDR", "MUSIC", "sin(azimuth)"]
    for ax, k, ttl in zip(axs, ("hi", "lo"), (f"{D['snr']:.0f} dB", f"{LOW:g} dB")):
        im = ax.imshow(SW["input"][k], aspect="auto", cmap="viridis", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_yticks(range(4)); ax.set_yticklabels(rows, fontsize=8)
        ax.axvline(NB - 0.5, color="white", lw=1.5, ls="--")
        ax.text(NB + 0.5, 1.5, "pad", color="white", fontsize=8, va="center")
        ax.set_title(ttl, fontsize=9.5, loc="left")
    xt = np.arange(0, L0 + 1, 40)
    axs[1].set_xticks(xt); axs[1].set_xticklabels([f"{SW['lo_deg'] + SW['bin_deg'] * v:g}" for v in xt])
    axs[1].set_xlabel(f"bin (its azimuth in deg); {NB} bins + {NP} padding = {L0}")
    fig.colorbar(im, ax=axs, shrink=0.8, label="network input")
    fig.savefig(FIGD / "sw_2.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def _bins(ax, off, n, y0, h, cols=("#DCEAF8", "#F4E3C1")):
    for w in range(n):
        a = SW["lo_deg"] + SW["bin_deg"] * (w * W + off) - SW["bin_deg"] / 2
        ax.add_patch(Rectangle((a, y0), W * SW["bin_deg"], h, color=cols[w % 2], lw=0, zorder=0))


def fig_sw3():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw=dict(width_ratios=[1.7, 1]))
    _bins(a1, 0, L0 // W, -FL - 5, FL + 7)
    a1.plot(SP["hi"]["az"], SP["hi"]["bf"], color=C_BF, lw=1.4, marker="o", markevery=MK_EVERY, ms=5, label="beamscan")
    truth(a1)
    lo_, hi_ = D["gt"].min() - 8, D["gt"].max() + 8
    a1.set_xlim(lo_, hi_); a1.set_ylim(-FL - 5, 2)
    a1.set_xlabel("azimuth [deg]"); a1.set_ylabel("power below peak [dB]")
    a1.set_title(f"windows of {W} bins = {W * SW['bin_deg']:g}° (shaded)", fontsize=10)
    a1.legend(fontsize=8.5, frameon=False, loc="lower right")
    k0 = int(np.round((lo_ - SW["lo_deg"]) / SW["bin_deg"]))
    k0 -= k0 % W
    n = 6 * W
    a2.imshow(SW["reach1"][k0:k0 + n, k0:k0 + n], cmap="Greys", interpolation="nearest")
    tk = np.arange(0, n + 1, W) - 0.5
    a2.set_xticks(tk); a2.set_yticks(tk)
    a2.set_xticklabels([f"{SW['lo_deg'] + SW['bin_deg'] * (k0 + v + 0.5):g}" for v in tk], fontsize=7, rotation=90)
    a2.set_yticklabels([f"{SW['lo_deg'] + SW['bin_deg'] * (k0 + v + 0.5):g}" for v in tk], fontsize=7)
    a2.set_title("may attend (black): one window", fontsize=10)
    a2.set_xlabel("key bin [deg]"); a2.set_ylabel("query bin [deg]")
    save(fig, "sw_3")


def fig_sw4():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw=dict(width_ratios=[1.7, 1]))
    _bins(a1, 0, L0 // W, 1.1, 0.8)
    _bins(a1, -SH, L0 // W + 1, 0.1, 0.8, cols=("#E2F1E7", "#F6D5D1"))
    a1.text(-D["cone"] - 0.5, 1.5, "W-MSA", ha="right", va="center", fontsize=9)
    a1.text(-D["cone"] - 0.5, 0.5, "SW-MSA", ha="right", va="center", fontsize=9)
    truth(a1)
    a1.set_xlim(-D["cone"] - 6, D["gt"].max() + 10); a1.set_ylim(0, 2); a1.set_yticks([])
    a1.set_xlabel("azimuth [deg]")
    a1.set_title(f"windows, then windows shifted by {SH} bins", fontsize=10)
    m = SW["mask_last"]
    a2.imshow(m, cmap="Reds", vmin=0, vmax=1.4, interpolation="nearest")
    held = (np.arange(L0 - W, L0) + SH) % L0                 # the bins the last window holds after the roll
    lab = [f"{SW['lo_deg'] + SW['bin_deg'] * b:g}" + ("*" if b >= NB else "") for b in held]
    a2.set_xticks(range(W)); a2.set_xticklabels(lab, fontsize=7, rotation=90)
    a2.set_yticks(range(W)); a2.set_yticklabels(lab, fontsize=7)
    a2.set_title("last shifted window: blocked (red)", fontsize=10)
    a2.set_xlabel("key bin [deg], * = padding"); a2.set_ylabel("query bin [deg]")
    save(fig, "sw_4")


def fig_sw5():
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    st = np.arange(1, len(STL) + 1)
    lo = [r["lo"] for r in SW["rf_deg"]]
    hi = [r["hi"] for r in SW["rf_deg"]]
    ax.vlines(st, lo, hi, color=C_BF, lw=6, alpha=0.35)
    ax.plot(st, lo, color=C_BF, marker="v", ls="none", ms=8, label="receptive field, narrowest token")
    ax.plot(st, hi, color=C_BF, marker="^", ls="none", ms=8, label="receptive field, widest token")
    ax.plot(st, SW["win_deg"], color=C_MV, marker="s", ls="none", ms=7, label="one window")
    gap = float(np.diff(D["gt"])[0])
    ax.axhline(gap, color=C_GT, ls="--", lw=1.1, label=f"this pair's gap ({gap:.1f}°)")
    ax.axhline(min(I.GAPS), color=C_ZF, ls=":", lw=1.3, label=f"the bench's smallest gap ({min(I.GAPS):g}°)")
    ax.set_xticks(st); ax.set_xticklabels([f"stage {s}\n{n} tokens of {SW['bin_deg'] * L0 / n:g}°" for s, n in zip(st, STL)])
    ax.set_ylabel("angle span [deg]"); ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, "sw_5")


def fig_sw6():
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    ax2 = ax.twinx()
    ax2.plot(SP["hi"]["az"], SP["hi"]["bf"], color=C_BF, lw=1.0, alpha=0.5, marker="o", markevery=MK_EVERY, ms=4,
             label="beamscan (context)")
    ax2.set_ylabel("beamscan [dB]", color=C_BF); ax2.set_ylim(-FL - 5, 2)
    c = SW["centre"][:SW["n_valid"]]
    ax.plot(c, np.zeros_like(c), "|", color="#999999", ms=8, label="token centres (2° apart)")
    k = SW["tgt_k"]
    ax.stem(SW["centre"][k], SW["tgt_pres"][k], linefmt="#2D8A4E", markerfmt="D", basefmt=" ", label="presence target 1")
    for kk, o, t in zip(k, SW["tgt_off"], D["gt"]):
        ax.annotate("", xy=(t, 1.08), xytext=(SW["centre"][kk], 1.08), arrowprops=dict(arrowstyle="->", color=C_MV))
        ax.text(SW["centre"][kk], 1.14, f"offset {o:+.2f}°", ha="center", fontsize=8, color=C_MV)
    truth(ax)
    ax.set_ylim(-0.1, 1.3); ax.set_xlim(D["gt"].min() - 12, D["gt"].max() + 12)
    ax.set_xlabel("azimuth [deg]"); ax.set_ylabel("presence target")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, frameon=False, loc="center right")
    save(fig, "sw_6")


def fig_map(k, name):
    """The MAP readout's cost on the pair window: Lite's proposal (the readout is shared), scene k."""
    L = LT[k]
    Cst = np.where(L["ok"], L["beta"] * L["fitL"] + L["prior"], np.nan)
    Cst = Cst - np.nanmin(Cst)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    t1, t2 = L["t1"], L["t2"]
    cs = ax.contourf(t2, t1, np.minimum(Cst, np.nanpercentile(Cst, 95)), levels=20, cmap="viridis_r")
    fig.colorbar(cs, ax=ax, label="MAP cost above its minimum")
    mus = np.sort(L["mu"])
    ax.plot(mus[1], mus[0], "o", mfc="none", mec="white", ms=10, mew=2, label="network proposal (hollow)")
    ax.plot(L["pick"][1], L["pick"][0], "o", color="#F4D03F", mec=INK, ms=9, label="MAP estimate (filled)")
    ax.plot(D["gt"][1], D["gt"][0], "x", color="#E74C3C", ms=10, mew=2.5, label="truth")
    ax.set_xlabel("second angle [deg]"); ax.set_ylabel("first angle [deg]")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.85)
    ax.set_title(f"{'%.0f' % D['snr'] if k == 'hi' else '%g' % LOW} dB: σ = {np.sort(L['sig'])[0]:.2f}°, "
                 f"{np.sort(L['sig'])[1]:.2f}°; β = {L['beta']:.2f}", fontsize=10)
    save(fig, name)


def fig_cp1():
    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    m = CP["memory"]
    v = np.abs(m).max()
    im = ax.imshow(m, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")
    ax.set_yticks(range(NTOK))
    ax.set_yticklabels([f"cov row {n + 1}" for n in range(N_EL)] + [f"snapshot {t + 1}" for t in range(T_SN)], fontsize=7.5)
    ax.axhline(N_EL - 0.5, color=INK, lw=1.2)
    ax.set_xlabel(f"feature (model width {DE})")
    fig.colorbar(im, ax=ax, label="encoder output")
    ax.set_title("Lite's encoder output on the scene (trained weights)", fontsize=10)
    save(fig, "cp_1")


def fig_cp2():
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    ax.plot(CP["sq_in"], CP["sq_out"], color=INK, lw=1.6, label="squash: length in → length out")
    ax.plot(CP["sq_in"], np.ones_like(CP["sq_in"]), color="#999999", ls=":", lw=1)
    pre, post = CP["u_pre"], CP["u_len"]
    nc = N_EL * CPT
    ax.plot(pre[:nc], post[:nc], "o", color=C_BF, ms=6, label="capsules of covariance-row tokens")
    ax.plot(pre[nc:], post[nc:], "s", color=C_MV, ms=5, mfc="none", label="capsules of snapshot tokens")
    ax.set_xlabel("length before the squash"); ax.set_ylabel("capsule length")
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title(f"{NPRIM} primary capsules: Lite's encoder, untrained projection", fontsize=10)
    save(fig, "cp_2")


def fig_cp3():
    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    sh = CP["share"]
    x = np.arange(NTOK)
    ax.bar(x, sh[:, 0], color="#AED6F1", edgecolor=INK, hatch="//", label=f"path 1 ({D['gt'][0]:.1f}°)")
    ax.bar(x, sh[:, 1], bottom=sh[:, 0], color="#F5B7B1", edgecolor=INK, hatch="..", label=f"path 2 ({D['gt'][1]:.1f}°)")
    ax.axvline(N_EL - 0.5, color=INK, lw=1.2)
    ax.set_xticks(x); ax.set_xticklabels([f"R{n + 1}" for n in range(N_EL)] + [f"x{t + 1}" for t in range(T_SN)], fontsize=8)
    ax.set_xlabel("token (R = covariance row, x = snapshot)"); ax.set_ylabel("share of the token's power")
    ax.set_ylim(0, 1.18)
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2)
    ax.set_title("An ideal split of each token between the two paths, from the truth", fontsize=10)
    save(fig, "cp_3")


def fig_cp4():
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    b = CP["beams"]["hi"]
    g = CP["grid"]
    for ax, key, col, ttl, cr in ((axs[0], "mvdr", C_MV, "MVDR towards each path", b["corr_mvdr"]),
                                  (axs[1], "zf", C_ZF, "zero-forcing (the w head's target)", b["corr_zf"])):
        for m, (mk, ls) in enumerate((("o", "-"), ("s", "--"))):
            ax.plot(g, b[key][m], color=col, ls=ls, lw=1.3, marker=mk, markevery=MK_EVERY, ms=5,
                    mfc=col if m == 0 else "none", label=f"towards path {m + 1}: corr {cr[m]:.2f}")
        truth(ax)
        ax.set_ylim(-40, max(np.max(b["mvdr"]), np.max(b["zf"])) + 3); ax.set_xlim(-D["cone"], D["cone"])
        ax.set_title(ttl, fontsize=10); ax.set_xlabel("azimuth [deg]"); ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False, loc="lower left")
    axs[0].set_ylabel("gain [dB]")
    save(fig, "cp_4")


def fig_cp5():
    ph = CP["phys"]
    R, Rp = CP["R"], ph["truth"]["Rp"]
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.3))
    v = np.abs(R).max()
    for ax, M_, ttl in zip(axs, (R, Rp, R - Rp), ("sample covariance |R̂|", "rebuilt at the truth |R_phys|",
                                                    "residual |R̂ − R_phys|")):
        im = ax.imshow(np.abs(M_), cmap="magma", vmin=0, vmax=v, interpolation="nearest")
        ax.set_xticks(range(N_EL)); ax.set_yticks(range(N_EL))
        ax.set_xticklabels(range(1, N_EL + 1)); ax.set_yticklabels(range(1, N_EL + 1))
        ax.set_title(ttl, fontsize=9.5)
    fig.colorbar(im, ax=axs, shrink=0.85, label="magnitude")
    fig.savefig(FIGD / "cp_5.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def figures():
    with plt.rc_context({"text.usetex": False}):
        fig_sw1(); fig_sw2(); fig_sw3(); fig_sw4(); fig_sw5(); fig_sw6()
        fig_map("hi", "sw_7"); fig_map("lo", "cp_6")
        fig_pilot(); fig_why(); fig_step_a(); fig_step_b_in(); fig_step_b(); fig_where(); fig_step_c_start(); fig_step_c_tok(); fig_step_c()
        fig_cp1(); fig_cp2(); fig_cp3(); fig_cp4(); fig_cp5()


# ================================================================ the two designs, block by block
def loc(rel, name):
    return A.loc(rel, name)


SCENE_HI = A.scene_txt("pair")
SCENE_BOTH = SCENE_HI + f". Right: the same draws at {LOW:g} dB"
SCENE_LO = SCENE_HI.replace(f"SNR {A.META['pair']['snr_db']:.1f} dB", f"SNR replayed at {LOW:g} dB")
UNTRAINED = "Plot: the untrained prototype; trained results: the pilot slides."
MAP_EQS = [r"$\displaystyle \hat{\boldsymbol\theta}=\arg\min_{\boldsymbol\theta}\ \beta\,NT\ln\operatorname{tr}"
           r"\big[\mathbf P_A^\perp(\boldsymbol\theta)\hat{\mathbf R}\big]+\sum_m\frac{(\theta_m-\mu_m)^2}{2\sigma_m^2}$",
           r"$\beta=\beta_{\mathrm{inc}}^{\,1-\rho}\beta_{\mathrm{coh}}^{\,\rho}$; grid $0.1^\circ$, "
           r"$|\theta_m-\mu_m|\le\min(6^\circ,\kappa\sigma_m)$"]
MAP_SYMS = ["thatv", "beta", "N", "T", "Pp", "R", "thv", "mu", "sig", "bb", "rho", "kap"]


def map_ex(k):
    L = LT[k]
    return {"thatv": ", ".join(DEG(v) for v in L["est"]), "mu": ", ".join(DEG(v) for v in np.sort(L["mu"])),
            "sig": ", ".join(rf"{v:.2f}^\circ" for v in L["sig"][np.argsort(L["mu"])]), "beta": f"{L['beta']:.2f}",
            "rho": f"{L['rho']:.2f}", "bb": f"{L['beta_inc']:g}, {L['beta_coh']:g}", "kap": f"{L['kappa']:g}",
            "N": str(N_EL), "T": str(T_SN), "R": rf"${N_EL}\times{N_EL}$"}


def swin_alg():
    rf3 = SW["rf_deg"][-1]
    p = SW["params"]
    tw = SW["bin_deg"] * L0 / STL[-1]
    blk_why_cost = f"Cost grows with the window, not the grid: {L0 // W} windows of {W}×{W} scores."
    return dict(
        name="DoA-Swin", theme=CHOSEN_TH["swin"], key="swin",
        sub="Shifted windows along the angle axis of three classical spectra; Lite's MAP readout",
        inp=A.IN_X, out=r"$\hat{\boldsymbol\theta}$ \small($M$)",
        intro=[("What:", "a 1-D Swin transformer over three classical spectra on one angle grid."),
               ("Readout:", "Lite's MAP search on the angles of the M strongest tokens."),
               ("Size:", f"{p['total']:,} weights ({p['total'] / WEIGHTS[LITE]:.1f}× Lite); untrained prototype.")],
        diag_syms=["X", "N", "T", "M", "Th5", "Fst", "pik", "muk", "thatv"],
        diag_ex={"X": rf"${N_EL}\times{T_SN}$", "N": str(N_EL), "T": str(T_SN), "M": str(M2), "Th5": f"{NB} bins",
                 "Fst": f"{STL[0]}, {STL[1]}, {STL[2]} rows × {DM}"},
        notes=f"Prototype: DoASwin ({loc(SWIN_PY, 'DoASwin')}); input swin_input ({loc(SWIN_PY, 'swin_input')}); "
              f"readout map_readout ({loc(SWIN_PY, 'map_readout')}). Talk: Asilomar 2026 WA2a.1 (no public text); "
              "Swin: Liu et al. 2021, arXiv 2103.14030.",
        blocks=[
            dict(title="Spectra", arrow=rf"$3\times{NB}$", fig="sw_1", scene=SCENE_BOTH,
                 eqs=[r"$\displaystyle s(\theta)\propto\tilde{\mathbf a}^H(\theta)\,\hat{\mathbf R}\,\tilde{\mathbf a}(\theta),\qquad "
                      r"s_{\mathrm{MV}}(\theta)=\frac{1}{\tilde{\mathbf a}^H(\theta)\,\hat{\mathbf R}^{-1}\,\tilde{\mathbf a}(\theta)}$",
                      r"$\displaystyle s_{\mathrm{MU}}(\theta)=\frac{1}{\lVert\mathbf E_n^H\tilde{\mathbf a}(\theta)\rVert^2},\qquad"
                      r"\theta\in\Theta_{0.5}$"],
                 does="computes three classical spectra of the snapshots on one angle grid.",
                 io=f"the snapshots in; three spectra of {NB} bins out.",
                 why=["Each fails differently: beamscan blurs pairs, MVDR cancels coherent ones, MUSIC needs rank.",
                      "The network can learn which spectrum to trust, and where."],
                 syms=["s", "sMV", "sMU", "at", "R", "En", "Th5", "theta"],
                 ex={"Th5": f"{NB} bins", "R": rf"${N_EL}\times{N_EL}$", "En": rf"${N_EL}\times{N_EL - M2}$"},
                 note="The same formulas as Hof cArray: DOA_BF (beamscan), Calc_DOA_MVDR (no smoothing), MUSIC with M given. "
                      "A separate agent compared both scenes' spectra with cArray (reference check).",
                 code=f"swin_input ({loc(SWIN_PY, 'swin_input')}), mvdr_spectrum ({loc(SWIN_PY, 'mvdr_spectrum')}), "
                      f"music_spectrum ({loc(SWIN_PY, 'music_spectrum')})"),
            dict(title="Embed bins", arrow=rf"$\mathbf F^{{(0)}}$, ${L0}\times{DM}$", fig="sw_2", scene=SCENE_BOTH,
                 eqs=[rf"$\displaystyle \bar s(\theta)=\tfrac{{1}}{{{FL:g}}}\max\!\big(10\log_{{10}}[s(\theta)/\max s],\,-{FL:g}\big)$; "
                      r"so for $s_{\mathrm{MV}}$, $s_{\mathrm{MU}}$",
                      r"$\displaystyle \mathbf f_k=\operatorname{LN}\big(\mathbf W_{\mathrm e}\,[\bar s\ \ \bar s_{\mathrm{MV}}\ \ "
                      rf"\bar s_{{\mathrm{{MU}}}}\ \ \sin\theta_k]^T\big),\quad k=1,\dots,{L0}$"],
                 does="turns each bin's three spectrum values and its angle into one token.",
                 io=f"four rows of {L0} values in; {L0} tokens of width {DM} out.",
                 why=["Each spectrum is scaled to its own peak: only shapes matter, not power.",
                      f"sin θ tells each token its angle: {SW['params']['embed']} weights instead of a {L0}×{DM} table."],
                 syms=["sbar", "s", "sMV", "sMU", "fk", "F0", "We", "LN", "thk", "k", "d"],
                 ex={"d": str(DM), "F0": rf"${L0}\times{DM}$", "We": rf"${DM}\times4$", "k": f"1 to {L0}"},
                 note=f"Padding: {NP} bins past +70° hold the floor (-1) so every stage has whole windows; their tokens are "
                      "never picked.",
                 code=f"swin_input ({loc(SWIN_PY, 'swin_input')}), DoASwin.embed ({loc(SWIN_PY, 'DoASwin')})"),
            dict(title="Local windows", arrow=r"$\mathbf F$", fig="sw_3", scene=SCENE_HI,
                 eqs=[r"$\displaystyle \operatorname{Attn}(\mathbf F_w)=\operatorname{softmax}\!\Big(\frac{\mathbf Q\mathbf K^T}"
                      r"{\sqrt{d_h}}+\mathbf b_{\mathrm{rel}}\Big)\mathbf V$, per window of $L_w$ tokens",
                      r"$\displaystyle \mathbf F\leftarrow\mathbf F+\operatorname{W\text{-}MSA}(\operatorname{LN}\mathbf F),\qquad"
                      r"\mathbf F\leftarrow\mathbf F+\operatorname{FFN}(\operatorname{LN}\mathbf F)$"],
                 does=f"lets each token attend only to the {W} tokens of its window.",
                 io=f"{L0} tokens in; {L0} tokens out, each mixed within its window.",
                 why=[blk_why_cost, "The relative bias is shift-invariant; the sin θ input adds the absolute angle."],
                 syms=["Attn", "Fcur", "Fw", "QKV", "dh", "brel", "Lw", "WMSA", "LN", "FFN", "fns"],
                 ex={"Lw": str(W), "dh": str(DM // NH), "brel": rf"${2 * W - 1}\times{NH}$"},
                 note=f"{NH} heads; pre-norm blocks; FFN width {SW['mlp_ratio']}d with GELU.",
                 code=f"WindowAttention ({loc(SWIN_PY, 'WindowAttention')}), SwinBlock1D ({loc(SWIN_PY, 'SwinBlock1D')})"),
            dict(title="Shifted windows", arrow=r"$\mathbf F$", fig="sw_4", scene=SCENE_HI,
                 eqs=[r"$\displaystyle \mathbf F\leftarrow\mathbf F+\operatorname{roll}^{-1}_{L_w/2}\Big(\operatorname{SW\text{-}MSA}"
                      r"\big(\operatorname{roll}_{L_w/2}(\operatorname{LN}\mathbf F)\big)\Big)$",
                      r"$\displaystyle \operatorname{softmax}\!\Big(\frac{\mathbf Q\mathbf K^T}{\sqrt{d_h}}+\mathbf b_{\mathrm{rel}}"
                      r"+\boldsymbol\Omega\Big)\mathbf V$; $\boldsymbol\Omega$: $0$ within a region, $-\infty$ across"],
                 does="repeats window attention on windows shifted by half a window.",
                 io=f"{L0} tokens in; {L0} tokens out.",
                 why=["Without the shift, a lobe cut by a window edge is never seen whole.",
                      "The mask keeps the wrapped ends, padding and −70°, apart."],
                 syms=["Fcur", "roll", "WMSA", "LN", "QKV", "dh", "brel", "Om", "Lw", "fns"],
                 ex={"roll": f"{SH} tokens", "Om": rf"${W}\times{W}$ per window"},
                 note="The cyclic roll is undone after the block; only the last window holds bins of two regions.",
                 code=f"window_mask ({loc(SWIN_PY, 'window_mask')}), SwinBlock1D.forward ({loc(SWIN_PY, 'SwinBlock1D')})"),
            dict(title="Merging", arrow=rf"$\mathbf F^{{(3)}}$, ${STL[-1]}\times{DM}$", fig="sw_5", scene=SCENE_HI,
                 eqs=[r"$\displaystyle \mathbf F^{(2)}_{k}=\mathbf W_{\mathrm m}\operatorname{LN}\big[\mathbf F^{(1)}_{2k-1};\ "
                      r"\mathbf F^{(1)}_{2k}\big]$, likewise $\mathbf F^{(3)}$ from $\mathbf F^{(2)}$",
                      rf"tokens ${STL[0]}\to{STL[1]}\to{STL[2]}$; token width "
                      + r"$\to$".join(rf"${SW['bin_deg'] * L0 / n:g}^\circ$" for n in STL)
                      + "; window " + r"$\to$".join(rf"${w:g}^\circ$" for w in SW["win_deg"])],
                 does="joins neighbouring tokens: half the tokens, each twice as wide.",
                 io=f"{STL[0]} tokens in; {STL[-1]} tokens of {tw:g}° out, after two merges.",
                 why=[f"Stage 3 tokens see {rf3['lo']:.0f}–{rf3['hi']:.0f}°: both paths of a {min(I.GAPS):g}° pair fit.",
                      "Each merge halves the tokens, so the cost falls as the view widens."],
                 syms=["Fst", "Wm", "LN", "k", "d"],
                 ex={"Wm": rf"${DM}\times{2 * DM}$", "Fst": f"{STL[0]}, {STL[1]}, {STL[2]} rows"},
                 note="The receptive field is computed from the code: the blocks' attention masks composed, merges joined "
                      "(receptive_field). The plot shows its narrowest and widest token per stage, inside the cone.",
                 code=f"PatchMerge1D ({loc(SWIN_PY, 'PatchMerge1D')}), receptive_field ({loc(SWIN_PY, 'receptive_field')})"),
            dict(title="Heads", arrow=r"$\mu_m,\ \sigma_m$", fig="sw_6", scene=SCENE_HI,
                 eqs=[r"$\displaystyle \pi_k=\operatorname{sigmoid}(\boldsymbol\omega_\pi^T\mathbf f_k),\quad"
                      rf"\mu_k=\bar\theta_k+{SW['offset_deg']:g}^\circ\tanh(\boldsymbol\omega_\delta^T\mathbf f_k),\quad"
                      r"\sigma_k\ \text{from}\ \boldsymbol\omega_\sigma^T\mathbf f_k\ \text{as in Lite}$",
                      r"$\displaystyle \mathcal L=\operatorname{BCE}(\pi_k,\pi^\ast_k)+\text{angle loss}(\mu_k)+"
                      r"\text{NLL}(\sigma_k)$ at the tokens with $\pi^\ast_k=1$",
                      rf"$M$ given: the $M$ tokens of highest $\pi_k$, at least ${SW['min_sep_tok'] * tw:g}^\circ$ apart, "
                      r"give $\mu_m,\sigma_m$"],
                 does="per last-stage token: presence, an angle offset and an uncertainty.",
                 io=f"{STL[-1]} tokens in; M angles and uncertainties out.",
                 why=["A presence map serves one source or two; the bench gives M.",
                      "σ feeds the same MAP readout as Lite."],
                 syms=["pik", "fk", "om3", "muk", "thbar", "tgt", "loss", "fns", "M", "mu", "sig"],
                 ex={"thbar": f"{SW['n_valid']} tokens, {tw:g}° apart",
                     "tgt": "tokens " + ", ".join(str(k + 1) for k in SW["tgt_k"]) + "; "
                            + ", ".join(rf"${o:+.2f}^\circ$" for o in SW["tgt_off"]), "M": str(M2)},
                 note="NLL: Lite's Gaussian negative log-likelihood of sigma on the detached angle error. The plot shows "
                      "the targets the truth gives this scene.",
                 code=f"DoASwin.forward / propose / targets ({loc(SWIN_PY, 'DoASwin')})"),
            dict(title="MAP readout", arrow=r"$\hat{\boldsymbol\theta}$", fig="sw_7", scene=SCENE_HI,
                 eqs=MAP_EQS,
                 does="polishes the proposed angles with the exact likelihood, within their uncertainty.",
                 io="the snapshots, M angles and uncertainties in; M angles out.",
                 why=["Shared with Lite: no new code; its four settings are tuned on validation, per checkpoint.",
                      f"The plot uses Lite's proposal. {UNTRAINED}"],
                 syms=MAP_SYMS, ex=map_ex("hi"),
                 note="map_readout reproduces DoAFormerLite._decode's readout exactly on Lite's own angles (checked). "
                      f"Here the second truth sits near the window's edge: Lite's mu is {abs(np.sort(LT['hi']['mu'])[1] - D['gt'][1]):.1f} "
                      "deg off, the window +/-6 deg.",
                 code=f"map_readout ({loc(SWIN_PY, 'map_readout')}), map_joint_refine ({loc(LITE_PY, 'map_joint_refine')})"),
        ],
        pseudo=[(r"$s,\ s_{\mathrm{MV}},\ s_{\mathrm{MU}}\leftarrow$ spectra of $\hat{\mathbf R}$ on $\Theta_{0.5}$",
                 "three views of the scene", 1, "swin_input"),
                (r"$\mathbf F\leftarrow\operatorname{LN}(\mathbf W_{\mathrm e}[\bar s;\bar s_{\mathrm{MV}};\bar s_{\mathrm{MU}};\sin\theta_k])$",
                 "one token per bin", 2, "DoASwin.embed"),
                (r"\textbf{for} stage $=1,2,3$:", "", "3--5", "DoASwin.forward"),
                (r"\quad $\mathbf F\leftarrow\mathbf F+\operatorname{W\text{-}MSA}(\operatorname{LN}\mathbf F)$; "
                 r"$\mathbf F\leftarrow\mathbf F+\operatorname{FFN}(\operatorname{LN}\mathbf F)$", "mix within windows", 3, "SwinBlock1D, shift 0"),
                (r"\quad $\mathbf F\leftarrow\mathbf F+\operatorname{roll}^{-1}(\operatorname{SW\text{-}MSA}(\operatorname{roll}"
                 r"(\operatorname{LN}\mathbf F)))$; FFN", "mix across window edges", 4, f"SwinBlock1D, shift {SH}"),
                (r"\quad \textbf{if} stage $<3$: merge token pairs", "widen the view", 5, "PatchMerge1D"),
                (r"$\pi_k,\ \mu_k,\ \sigma_k\leftarrow$ heads on $\mathbf F^{(3)}$", "where, and how sure", 6, "DoASwin.forward"),
                (r"the $M$ tokens of highest $\pi_k$, spaced; their $\mu_m,\sigma_m$", "the proposal", 6, "DoASwin.propose"),
                (r"$\hat{\boldsymbol\theta}\leftarrow$ MAP readout near $\boldsymbol\mu$ (Lite's)", "polish with the likelihood", 7,
                 "map_readout"),
                (r"\textbf{return} $\operatorname{sort}(\hat{\boldsymbol\theta})$", "the estimates", 7, "map_joint_refine")],
        pseudo_syms=["s", "sMV", "sMU", "R", "Th5", "Fcur", "We", "sbar", "thk", "LN", "WMSA", "FFN", "roll", "pik", "muk",
                     "M", "mu", "sig", "muv", "thatv", "thv", "k"])


def caps_alg():
    p = CP["params"]
    b = CP["beams"]["hi"]
    ph = CP["phys"]
    ph_txt = "; ".join(f"{k} {v['loss']:.2g}" for k, v in ph.items())
    return dict(
        name="DoA-Caps", theme=CHOSEN_TH["caps"], key="caps",
        sub="Lite's encoder, capsules routed by agreement to the sources, beamformer weights; Lite's MAP readout",
        inp=A.IN_X, out=r"$\hat{\boldsymbol\theta}$ \small($M$)",
        intro=[("What:", "Lite's encoder; its decoder replaced by capsules routed by agreement."),
               ("Heads:", "presence, angle, uncertainty and beamformer weights per source capsule."),
               ("Size:", f"{p['total']:,} weights ({p['total'] / WEIGHTS[LITE]:.2f}× Lite); "
                         f"{p['encoder']:,} reused from Lite; untrained prototype.")],
        diag_syms=["X", "N", "T", "M", "Hm", "ui", "vj", "Jn", "thatv"],
        diag_ex={"X": rf"${N_EL}\times{T_SN}$", "N": str(N_EL), "T": str(T_SN), "M": str(M2),
                 "Hm": rf"${NTOK}\times{DE}$", "ui": f"{NPRIM} of {CD}", "vj": f"{NS} of {SDIM}", "Jn": str(NS)},
        notes=f"Prototype: DoACaps ({loc(CAPS_PY, 'DoACaps')}), a DoAFormerLite with its decoder and heads deleted. Talk: "
              "Asilomar 2026 WA2b.2 (no public text); capsules: Sabour, Frosst, Hinton 2017, arXiv 1710.09829.",
        blocks=[
            dict(title="Tokens and encoder", arrow=rf"$\mathbf H$, ${NTOK}\times{DE}$", fig="cp_1", scene=SCENE_HI,
                 eqs=[r"$\displaystyle \mathbf z_n=\frac{[\operatorname{Re}\hat{\mathbf R}_{n,:}\ \ \operatorname{Im}\hat{\mathbf R}_{n,:}]}"
                      r"{\lVert\hat{\mathbf R}\rVert_F},\ n\le N;\qquad \mathbf z_{N+t}=\frac{[\operatorname{Re}\mathbf x_t^T\ \ "
                      r"\operatorname{Im}\mathbf x_t^T]}{\lVert\mathbf X\rVert_F}$",
                      r"$\displaystyle \mathbf H=\operatorname{Encoder}\big(\operatorname{LN}(\mathbf Z\mathbf W_{\mathrm{in}})+"
                      r"\mathbf P_{\mathrm{pos}}\big),\qquad \mathbf h_n=\mathbf H_{n,:}$"],
                 does="Lite's tokens and encoder, with their trained weights.",
                 io=f"the snapshots in; {NTOK} encoded tokens of width {DE} out.",
                 why=[f"Reuses {p['encoder']:,} trained weights: features that already locate sources.",
                      "Only the decoder changes, so a pilot isolates the capsules' effect."],
                 syms=["zn", "R", "xt", "X", "fro", "N", "T", "Z", "Hm", "hn", "Win", "LN", "Ppos"],
                 ex={"Hm": rf"${NTOK}\times{DE}$", "N": str(N_EL), "T": str(T_SN), "Z": rf"${NTOK}\times{2 * N_EL}$"},
                 note="The prototype's encoder output equals the deployed Lite's on this scene (checked to float32 precision).",
                 code=f"DoAFormer._tokens / encoder, DoACaps.capsules ({loc(CAPS_PY, 'DoACaps')})"),
            dict(title="Primary capsules", arrow=rf"$\mathbf u_i$, ${NPRIM}\times{CD}$", fig="cp_2", scene=SCENE_HI,
                 eqs=[rf"$\displaystyle [\mathbf u_{{{CPT}n-{CPT - 1}}}\ \cdots\ \mathbf u_{{{CPT}n}}]="
                      rf"\operatorname{{squash}}\big(\mathbf W_{{\mathrm p}}\mathbf h_n\big),\quad n=1,\dots,{NTOK}$",
                      r"$\displaystyle \operatorname{squash}(\mathbf y)=\frac{\lVert\mathbf y\rVert^2}{1+\lVert\mathbf y\rVert^2}"
                      r"\,\frac{\mathbf y}{\lVert\mathbf y\rVert}$"],
                 does=f"splits each token into {CPT} capsules of {CD} values, each squashed below length 1.",
                 io=f"{NTOK} tokens in; {NPRIM} primary capsules out.",
                 why=["A capsule's length says that something is there; its direction says what.",
                      "The squash keeps lengths below 1, so a length reads as a probability."],
                 syms=["ui", "Wp", "hn", "sq", "yv", "nrm"],
                 ex={"ui": f"{NPRIM} × {CD}", "Wp": rf"${CPT * CD}\times{DE}$"},
                 note="The plotted capsules use Lite's trained encoder and the prototype's untrained projection (seed "
                      f"{SD.PROTO_SEED}).",
                 code=f"squash ({loc(CAPS_PY, 'squash')}), DoACaps.capsules ({loc(CAPS_PY, 'DoACaps')})"),
            dict(title="Routing by agreement", arrow=rf"$\mathbf v_j$, ${NS}\times{SDIM}$", fig="cp_3", scene=SCENE_HI,
                 eqs=[r"$\displaystyle \hat{\mathbf u}_{j|i}=\mathbf W_{ij}\mathbf u_i,\qquad c_{ij}=\operatorname{softmax}_j(b_{ij}),"
                      r"\qquad \mathbf s_j=\sum_i c_{ij}\hat{\mathbf u}_{j|i}$",
                      r"$\displaystyle \mathbf v_j=\operatorname{squash}(\mathbf s_j),\qquad b_{ij}\leftarrow b_{ij}+"
                      rf"\hat{{\mathbf u}}_{{j|i}}^T\mathbf v_j$; start $b_{{ij}}=0$; {RIT} passes"],
                 does="each capsule votes for each source; votes that agree gain weight.",
                 io=f"{NPRIM} capsules in; {NS} source capsules of {SDIM} values out.",
                 why=["Coherent paths share every token: routing can split a token between them.",
                      "The plot: the split an ideal routing would find, from the truth."],
                 syms=["uh", "Wij", "ui", "cij", "bij", "sj", "vj", "sq", "ij", "Jn", "fns"],
                 ex={"Wij": rf"${SDIM}\times{CD}$, {NPRIM}·{NS} of them", "Jn": str(NS)},
                 note="Ideal split per token: covariance row n, |a_n(theta_m)| ||(P A^H)_m|| shared over m; snapshot t, "
                      "||a(theta_m) s_m(t)|| shared over m; least-squares waveforms at the true angles. Not a training target.",
                 code=f"DoACaps.capsules ({loc(CAPS_PY, 'DoACaps')}); shares: _caps ({loc(DATA_PY, '_caps')})"),
            dict(title="Source capsules and heads", arrow=r"$\mu_m,\ \sigma_m,\ \mathbf w_m$", fig="cp_4", scene=SCENE_HI,
                 eqs=[r"$\displaystyle \lVert\mathbf v_j\rVert,\qquad \mu_j=70^\circ\tanh(\boldsymbol\omega_\mu^T\mathbf v_j),"
                      r"\qquad \sigma_j\ \text{from}\ \boldsymbol\omega_\sigma^T\mathbf v_j,\qquad \mathbf w_j=\mathbf W_w\mathbf v_j$",
                      r"$\displaystyle \text{target}\ \mathbf w^{\mathrm{ZF}}_m=\big[(\mathbf A^{+})_{m,:}\big]^H:\ "
                      r"\mathbf w^{\mathrm{ZF}\,H}_m\mathbf a(\theta^\ast)=1$ at path $m$, $0$ at the other path",
                      r"$\displaystyle \text{vs MVDR:}\ \mathbf w^{\mathrm{MV}}_m=\frac{\hat{\mathbf R}^{-1}\mathbf a(\theta^\ast_m)}"
                      r"{\mathbf a^H(\theta^\ast_m)\hat{\mathbf R}^{-1}\mathbf a(\theta^\ast_m)}$"],
                 does="reads presence, angle, uncertainty and beamformer weights from each source capsule.",
                 io=f"{NS} source capsules in; the M longest give angles, uncertainties and weights.",
                 why=[f"MVDR keeps its path at gain 1, yet the echo cancels it. Corr {b['corr_mvdr'][0]:.2f}, "
                      f"{b['corr_mvdr'][1]:.2f}; ZF {b['corr_zf'][0]:.2f}, {b['corr_zf'][1]:.2f}.",
                      "The ZF target nulls the other path: each output is one path's waveform."],
                 syms=["vj", "nrm", "mu", "sig", "omc", "Ww", "wj", "wzf", "Ap", "A", "a", "tstar", "wmv", "R", "cor"],
                 ex={"cor": f"MVDR {b['corr_mvdr'][0]:.2f}, {b['corr_mvdr'][1]:.2f}; ZF {b['corr_zf'][0]:.2f}, "
                            f"{b['corr_zf'][1]:.2f}", "tstar": A.gt_txt("pair"), "Ww": rf"$2N\times{SDIM}$"},
                 note="Both beamformers at the true angles, on this scene's covariance; corr against the generator's own "
                      "path waveforms. The w head is not trained yet: the plot shows its target and the classical alternative.",
                 code=f"DoACaps.heads ({loc(CAPS_PY, 'DoACaps')}), zf_weights ({loc(CAPS_PY, 'zf_weights')}), "
                      f"mvdr_weights ({loc(CAPS_PY, 'mvdr_weights')})"),
            dict(title="Physics decoder", arrow=r"$\mathcal L_{\mathrm{phys}}$", fig="cp_5", scene=SCENE_HI,
                 eqs=[r"$\displaystyle \mathbf R_{\mathrm{phys}}(\boldsymbol\theta)=\mathbf P_A\hat{\mathbf R}\mathbf P_A+\hat\eta\,"
                      r"\mathbf I,\qquad \hat\eta=\frac{\operatorname{tr}(\mathbf P_A^\perp\hat{\mathbf R})}{N-M}$",
                      r"$\displaystyle \mathcal L_{\mathrm{phys}}=\frac{\lVert\hat{\mathbf R}-\mathbf R_{\mathrm{phys}}(\boldsymbol\mu)"
                      r"\rVert_F^2}{\lVert\hat{\mathbf R}\rVert_F^2}$, training only"],
                 does="rebuilds the covariance from the proposed angles: CapsNet's reconstruction, as the array model.",
                 io="the snapshots and M angles in; a loss out, in training only.",
                 why=["Wrong angles leave power unexplained, so the loss rises away from the truth.",
                      "It has no weights: physics in training, no cost at inference."],
                 syms=["Rph", "PA", "Pp", "A", "R", "etah", "Id", "N", "M", "Lph", "fro", "muv", "thv"],
                 ex={"Lph": ph_txt, "etah": f"{ph['truth']['eta']:.3g} at the truth", "N": str(N_EL), "M": str(M2)},
                 note="Steering interpolated linearly between the readout grid's atoms, so the loss has a gradient in mu. "
                      "The loss at the truth is not 0: noise and phase noise stay.",
                 code=f"DoACaps.physics_decoder ({loc(CAPS_PY, 'DoACaps')})"),
            dict(title="MAP readout", arrow=r"$\hat{\boldsymbol\theta}$", fig="cp_6", scene=SCENE_LO,
                 eqs=MAP_EQS,
                 does="polishes the proposed angles with the exact likelihood, within their uncertainty.",
                 io="the snapshots, M angles and uncertainties in; M angles out.",
                 why=[f"At {LOW:g} dB the pair looks less coherent: ρ {LT['hi']['rho']:.2f} → {LT['lo']['rho']:.2f}. "
                      f"So β falls: {LT['hi']['beta']:.2f} → {LT['lo']['beta']:.2f}.",
                      f"The plot uses Lite's proposal. {UNTRAINED}"],
                 syms=MAP_SYMS, ex=map_ex("lo"),
                 note="The same readout as DoA-Swin's block 7, here on the low-SNR replay.",
                 code=f"map_readout ({loc(SWIN_PY, 'map_readout')}), map_joint_refine ({loc(LITE_PY, 'map_joint_refine')})"),
        ],
        pseudo=[(r"$\mathbf Z\leftarrow$ tokens; $\mathbf H\leftarrow$ Lite's encoder", "features per token", 1, "_tokens, encoder"),
                (rf"$\mathbf u_i\leftarrow\operatorname{{squash}}$ of $\mathbf W_{{\mathrm p}}\mathbf h_n$, {CPT} per token",
                 "primary capsules", 2, "capsules"),
                (r"$\hat{\mathbf u}_{j|i}\leftarrow\mathbf W_{ij}\mathbf u_i$; $b_{ij}\leftarrow0$", "votes", 3, "capsules"),
                (rf"\textbf{{repeat}} {RIT}$\times$: $c_{{ij}}\leftarrow\operatorname{{softmax}}_j b_{{ij}}$; "
                 r"$\mathbf v_j\leftarrow\operatorname{squash}(\sum_i c_{ij}\hat{\mathbf u}_{j|i})$; $b_{ij}\mathrel{+}=\hat{\mathbf u}_{j|i}^T\mathbf v_j$",
                 "routing by agreement", 3, "capsules"),
                (r"$\lVert\mathbf v_j\rVert$, $\mu_j$, $\sigma_j$, $\mathbf w_j\leftarrow$ heads", "presence, angle, weights", 4, "heads"),
                (r"keep the $M$ longest capsules: $\mu_m,\sigma_m,\mathbf w_m$", "the proposal", 4, "forward"),
                (r"training: $+\,\mathcal L_{\mathrm{phys}}(\boldsymbol\mu)$, $+\,\lVert\mathbf w_m-\mathbf w^{\mathrm{ZF}}_m\rVert^2$",
                 "physics and beamformer targets", 5, "physics_decoder, zf_weights"),
                (r"$\hat{\boldsymbol\theta}\leftarrow$ MAP readout near $\boldsymbol\mu$ (Lite's)", "polish with the likelihood", 6,
                 "map_readout"),
                (r"\textbf{return} $\operatorname{sort}(\hat{\boldsymbol\theta})$; waveforms $\mathbf w_m^H\mathbf X$",
                 "estimates and separated paths", 6, "forward")],
        pseudo_syms=["Z", "Hm", "hn", "ui", "Wp", "uh", "Wij", "bij", "cij", "vj", "sq", "nrm", "mu", "sig", "wj", "wzf", "M",
                     "Lph", "muv", "thatv", "thv", "X"])


# ================================================================ opening, comparison and closing slides
def s_title():
    sl = B.prs.slides.add_slide(B.prs.slide_layouts[6])
    A.text(sl, 0.8, 2.1, 11.7, 1.0, "DoA-Swin and DoA-Caps: two network designs", size=34, bold=True,
           color=B.THEMES["Overview"][0])
    A.text(sl, 0.8, 3.2, 11.7, 0.6, "Ideas from two Asilomar 2026 talks, fitted to our 5-element array, compared with "
           "the bench", size=18, color=A.COL_SUB)
    A.text(sl, 0.8, 4.3, 11.7, 1.4, f"Design deck and pilot: both trained on Lite's recipe, scored on dev, held-out and the bench · scene: bench seed {D['seed']} "
           f"(multipath ≥15°) · data: {DATA_PY} · built by deck/build_swincaps_deck.py", size=13, color=A.COL_SUB)


N_PILOT_LAST = 26          # the pilot's last slide minus the two sections' slides (main asserts the total)


def s_agenda(n_sw, n_cp):
    sl = A.slide("Agenda", "Overview", "Each design: block diagram → one slide per block → pseudocode")
    rows = [["Part", "What", "Slides"],
            ["Context", "Sources, where each idea fits", "3–4"],
            ["S. DoA-Swin", "Shifted windows over three spectra", f"{5}–{4 + n_sw}"],
            ["C. DoA-Caps", "Capsules routed to the sources", f"{5 + n_sw}–{4 + n_sw + n_cp}"],
            ["Comparison", "Properties, measured bench, trade-offs", f"{5 + n_sw + n_cp}–{7 + n_sw + n_cp}"],
            ["Pilot", "Plan, training, Swin's fix, Caps' ablation, why Swin trails, steps A to C, dev, held-out, "
                      "claims, verdict", f"{8 + n_sw + n_cp}–{N_PILOT_LAST + n_sw + n_cp}"],
            ["Explorer", "The pilot designs in the DoA Explorer",
             f"{N_PILOT_LAST + 1 + n_sw + n_cp}–{N_PILOT_LAST + N_EXPLORER + n_sw + n_cp}"],
            ["Summary", "", f"{N_PILOT_LAST + N_EXPLORER + 1 + n_sw + n_cp}"]]
    C.table(sl, 0.8, 1.3, 11.7, rows, [2.6, 7.3, 1.8], size=15, head_fill=B.THEMES["Overview"][0])
    A.bullets(sl, 0.8, 5.0, 11.7, 2.0, [
        "Every plot runs the code on one bench scene; every number is read from the code or results.",
        "Block slides show the untrained prototypes; comparison and pilot slides the trained networks."], size=14)
    A.notes(sl, "Slide numbers are computed from the sections' slide counts.")


def s_sources():
    sl = A.slide("Sources: two talks, no papers yet", "Overview", "Asilomar Conference on Signals, Systems, and Computers, "
                 "2026 (60th), Pacific Grove")
    A.bullets(sl, A.LX, A.TOP + 0.1, 6.2, 5.9, [
        ("Talk 1:", "“Shifted-Window Transformer-Based Direction-of-Arrival Estimation in Low-SNR Regimes”."),
        ("", "A. Linan, T. Ratnarajah, San Diego State University; session WA2a.1."),
        ("Talk 2:", "“Deep Beamforming with Capsule Networks”."),
        ("", "J. Alanko, J. Kuikka, E. Ollila, S. A. Vorobyov, Aalto University; session WA2b.2."),
        ("Status:", "neither text is public yet: no preprint, not in IEEE Xplore."),
        ("So:", "these designs rest on the methods the titles name, fitted to our problem.")], size=14)
    A.bullets(sl, A.RX, A.TOP + 0.1, A.RW, 5.9, [
        ("Swin:", "Liu et al., “Swin Transformer: hierarchical vision transformer using shifted windows”, 2021."),
        ("Capsules:", "Sabour, Frosst, Hinton, “Dynamic routing between capsules”, 2017."),
        ("Closest public work:", "Qin et al., IET Communications 2026: Swin for coherent sources on a ULA."),
        ("Our numbers:", "the bench (eval_150), its ranking, timing.json, net_cost.json."),
        ("Not claimed:", "the talks' own results; ours come after a pilot.")], size=14)
    A.notes(sl, "Program: AS26_AdvanceProgram_v006.pdf (asilomarsscconf.org). Swin: arXiv 2103.14030. Capsules: arXiv "
                "1710.09829. Qin et al.: IET Communications 2026 (DOA-SwinT); its full text was not reachable.")


def s_fit():
    sl = A.slide("Where each idea fits", "Overview", "Both keep Lite's MAP readout; bold boxes are new")
    col = B.THEMES["Overview"][1]
    rows = [("Lite (deployed)", ["Snapshots", f"{NTOK} tokens", "Encoder", "Decoder: 2 queries", "MAP readout"], set()),
            ("DoA-Swin", ["Snapshots", f"3 spectra, {NB} bins", "Swin: 3 stages", "Presence map", "MAP readout"], {1, 2, 3}),
            ("DoA-Caps", ["Snapshots", f"{NTOK} tokens", "Encoder (Lite's)", "Capsules + routing", "MAP readout"], {3})]
    y = A.TOP + 0.15
    for name, boxes, new in rows:
        A.text(sl, 0.3, y + 0.18, 1.9, 0.5, name, size=13, bold=True)
        x0, bw, gap = 2.25, 1.85, 0.35
        for i, t in enumerate(boxes):
            th = CHOSEN_TH["swin" if name == "DoA-Swin" else "caps"] if i in new else "Overview"
            B._box(sl, x0 + i * (bw + gap), y, bw, 0.75, t, B.THEMES[th][1], size=12, bold=i in new)
            if i < len(boxes) - 1:
                B._arrow(sl, x0 + i * (bw + gap) + bw + 0.02, y + 0.375, x0 + (i + 1) * (bw + gap) - 0.02, y + 0.375, col)
        y += 1.1
    A.bullets(sl, A.LX, y + 0.1, 12.4, 7.3 - y - 0.1, [
        ("Bold boxes:", "what each design changes; the rest is Lite's code."),
        ("Why not Swin on the covariance:", f"a {N_EL}×{N_EL} matrix fits in one 7×7 Swin window."),
        ("", "Attention in one window is plain global attention: what Lite already does."),
        ("So:", f"the windows run along the angle axis: {NB} bins, where locality means nearby angles."),
        ("Capsules:", "replace Lite's decoder, the part that assigns tokens to sources.")], size=14)
    A.notes(sl, "Swin's default window is 7 (Liu et al. 2021). A 5x5 input gives ceil(5/7)^2 = 1 window.")


QUAL = {  # per row: kind, uncertainty out, how it handles a coherent pair (the property the two talks target)
    I.ML_BS: ("classical", "no", "one lobe can hold both paths"),
    I.ML_2D: ("classical, joint", "no", "exact joint fit; slowest search"),
    "MUSIC (classical)": ("classical + ML refine", "no", "rank loss; the refine recovers"),
    I.BASE: ("classical + ML refine", "no", "sparse fit; no rank needed"),
    "IAA": ("classical + ML refine", "no", "no rank needed; iterative"),
    DU: ("unfolded MFOCUSS + prior refine", "no", "learned MFOCUSS schedule"),
    "MFOCUSS tuned": ("classical + ML refine", "no", "sparse fit at a per-scene λ, p"),   # Task 70
    SSN: ("network + MUSIC + ML refine", "no", "learned covariance restores rank"),
    DFM: ("network + likelihood", "yes", "prior plus the exact fit"),
    LITE: ("network + likelihood", "yes", "prior plus the exact fit"),
    RAW: ("classical, the baseline", "no", "sparse fit, no refine"),
    SWIN: ("network + likelihood", "yes", "spectra in; prior plus the exact fit"),
    CAPS: ("network + likelihood", "yes", "routing splits paths; ZF weights"),
}

# ---------------------------------------------------------------- the pilot (2026-12-15): trained, dev, held-out, bench
# The user (2026-12-15): "Run them and update the comparison tables so we can get a hint on whether they are good".
# Each design trained by deck/retrain_150.py (doaswin / doacaps) on Lite's recipe in both domains; scored by
# deck/swincaps_pilot.py on dev (+500000), held-out (+900000) and, last, the bench's own scenes.
RES = REPO / "data/simulations/results"
PKEY = {SWIN: "DoA-Swin", CAPS: "DoA-Caps", LITE: "DoAFormer-Lite", DFM: "DoAFormer",
        "DoA-Caps no physics": "DoA-Caps no physics", SWIN_A: "DoA-Swin + ML refine", SWIN_B0: "DoA-Swin-Cov",
        SWIN_BR: "DoA-Swin-Cov + ML refine", SWIN_C: "DoA-Swin-Tok", SWIN_C0: "DoA-Swin-Tok no M",
        "MUSIC (classical)": "MUSIC + ML refine"}
SETS = ("dev", "held", "bench")
SET_TXT = {"dev": "dev scenes (seeds + 500,000)", "held": "held-out scenes (seeds + 900,000)", "bench": "the bench"}
PIL = {s: json.loads((RES / f"swincaps_pilot_{s}.json").read_text(encoding="utf-8")) for s in SETS}
PNZ = {s: np.load(RES / f"swincaps_pilot_{s}.npz") for s in SETS}
DOMS = ("synth", "datasim")
WFILE = {SWIN: "doaswin", CAPS: "doacaps", LITE: "doaformerlite", SWIN_B0: "doaswincov", SWIN_C: "doaswintok",
         SWIN_C0: "doaswintok0"}
TUNE = {(m, d): json.loads((REPO / f"data/weights/{w}_150MHz_{d}_tune.json").read_text(encoding="utf-8"))
        for m, w in WFILE.items() for d in DOMS}
LOGD = RES / "swincaps_pilot_logs"
LITE_BEST = {d: TR62["runs"][f"Lite {d}"]["best_val"] for d in DOMS}
CELLS = [(s, c) for s in C.SCEN for c in C.COLS]
PAIR_CELLS = [(s, c) for s, c in CELLS if s != "single"]
NO = " net only"
assert PIL["dev"]["meta"]["n_per_cell"] == PIL["held"]["meta"]["n_per_cell"]
for s_ in SETS:
    assert set(PIL[s_]["cells"]) == {f"{s}|{c}" for s, c in CELLS}, s_


def val_curve(path):
    """Validated epochs and their validation scores from a retrain_150 log (epoch 0 = the start)."""
    ep, val = [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m0 = re.match(r"ep\s+0 \(init\) val=([\d.]+)", line)
        m1 = re.match(r"ep\s*(\d+) train=[-\d.]+ val=([\d.]+)", line)
        if m0:
            ep.append(0); val.append(float(m0.group(1)))
        elif m1:
            ep.append(int(m1.group(1))); val.append(float(m1.group(2)))
    best = float(re.search(r"best-val=([\d.]+)", path.read_text(encoding="utf-8", errors="replace")).group(1))
    assert np.isclose(best, min(val)), (path, best, min(val))
    return np.array(ep), np.array(val), best


CURVES = {(m, d): val_curve(LOGD / f"{WFILE[m]}{'' if d == 'synth' else '_--datasim'}.log") for m in (SWIN, CAPS, SWIN_B0, SWIN_C, SWIN_C0)
          for d in DOMS}


pk = lambda m: PKEY[m[:-len(NO)]] + NO if m.endswith(NO) else PKEY.get(m, m)    # the deck's row -> the pilot's


def pcell(st, m, s, c):
    """A row's RMS GOSPA in one cell of a pilot set [deg]."""
    return PIL[st]["cells"][f"{s}|{c}"][pk(m)]


def pword(st, a, b, s, c):
    return PIL[st]["words"][f"{s}|{c}"][f"{pk(a)} | {pk(b)}"]


def pcount(st, a, b, cells):
    w = [pword(st, a, b, s, c) for s, c in cells]
    return {k: w.count(k) for k in ("beats", "ties", "trails")}


btt = lambda d: f"{d['beats']} / {d['ties']} / {d['trails']}"

# ---- the audit (2026-12-17): which pair words move with the bootstrap seed (the deck states seed B._BOOT_SEED)
SEED_CHECK = range(B._BOOT_SEED + 1, B._BOOT_SEED + 6)


def pcount_seed(st, a, b, cells, seed):
    """pcount with another bootstrap seed: the pilot's _word on its per-scene GOSPA (npz), its rng drawn per cell."""
    rms = lambda v: np.sqrt(np.mean(v ** 2, axis=-1))
    w = {"beats": 0, "ties": 0, "trails": 0}
    for s, c in cells:
        x, y = PNZ[st][f"{s}|{c}|{pk(a)}"], PNZ[st][f"{s}|{c}|{pk(b)}"]
        idx = np.random.default_rng(seed).integers(0, len(x), (B._BOOT, len(x)))
        lo, hi = np.percentile(rms(x[idx]) - rms(y[idx]), B._BOOT_CI)
        w["beats" if hi < 0 else ("trails" if lo > 0 else "ties")] += 1
    return w


def seed_txt(pairs, sets=("dev", "held")):
    """Notes text: the pair words that other bootstrap seeds move, as 'seed 0 -> the other counts'."""
    moved = []
    for a, b in pairs:
        for st in sets:
            base = pcount(st, a, b, PAIR_CELLS)
            assert pcount_seed(st, a, b, PAIR_CELLS, B._BOOT_SEED) == base, (st, a, b)   # same words as the pilot
            other = sorted({btt(pcount_seed(st, a, b, PAIR_CELLS, sd)) for sd in SEED_CHECK} - {btt(base)})
            if other:
                lab = lambda m: "MUSIC + ML refine" if m == MUSR else m      # the bench's row name for it
                moved.append(f"{lab(a)} vs {lab(b)}, {st}: {btt(base)} -> {', '.join(other)}")
    head = (f"Bootstrap seeds {SEED_CHECK[0]}-{SEED_CHECK[-1]} (the deck: seed {B._BOOT_SEED}): ")
    return head + ("; ".join(moved) + ". Counts: beats / ties / trails." if moved else "every count here holds.")


def train_run_txt():
    """Notes text: one training run per design, so the only spread proxy is the C ablation's gap to C."""
    mp = lambda m: float(np.mean([pcell("dev", m, s, c) for s, c in PAIR_CELLS]))
    return (f"One training run per design: no training-seed spread. Proxy: the C ablation differs from C by "
            f"{mp(SWIN_C0) - mp(SWIN_C):+.2f} deg in mean dev pair GOSPA; C - B is {mp(SWIN_C) - mp(SWIN_B0):+.2f} deg.")

# ---- steps A and B: which readout B keeps, and which Swin variant goes to the bench, decided on dev only
# (the rule: fewest dev pair cells trailing Lite, then the lower mean dev pair GOSPA)
dev_key = lambda m: (pcount("dev", m, LITE, PAIR_CELLS)["trails"], float(np.mean([pcell("dev", m, s, c) for s, c in PAIR_CELLS])))
SWIN_B = min((SWIN_B0, SWIN_BR), key=dev_key)
SWIN_BEST = min(SWIN_VARS, key=dev_key)
BENCH_DESIGNS = (SWIN, SWIN_A, SWIN_B, SWIN_C, CAPS)
WEIGHTS.update({SWIN_A: WEIGHTS[SWIN], SWIN_B0: D["why"]["params_cov"], SWIN_BR: D["why"]["params_cov"],
                SWIN_C: D["why"]["params_tok"]})
_tm_b = {SWIN_B0: "DoA-Swin-Cov (trained)", SWIN_BR: "DoA-Swin-Cov + ML refine (trained)"}
TRAINED_MS.update({SWIN_A: TM["ms"]["DoA-Swin + ML refine (trained)"], SWIN_B: TM["ms"][_tm_b[SWIN_B]],
                   SWIN_C: TM["ms"]["DoA-Swin-Tok (trained)"]})
RATIO.update({m: TRAINED_MS[m] / TM["ms"]["DoAFormer-Lite"] for m in (SWIN_A, SWIN_B, SWIN_C)})
QUAL[SWIN_C] = ("network + likelihood", "yes", "covariance in, one global token; prior plus the exact fit")
QUAL[SWIN_A] = ("network + ML refine", "no", "spectra in; the refine climbs, re-adds")
QUAL[SWIN_B] = (("network + likelihood", "yes", "covariance in; prior plus the exact fit") if SWIN_B == SWIN_B0 else
                ("network + ML refine", "no", "covariance in; the refine climbs, re-adds"))

# ---- the bench, the designs added: per-scene GOSPA from the pilot's bench run, the rest from the bench's traces
G_ALL = dict(I.G_SCENES)
for m in BENCH_DESIGNS:
    for s, c in CELLS:
        g = PNZ["bench"][f"{s}|{c}|{PKEY[m]}"]
        assert len(g) == len(G_ALL[s, c, LITE]), (m, s, c)
        G_ALL[s, c, m] = g
for s, c in CELLS:      # the pilot's bench run reproduces the bench's deployed rows (and the traces their json cells)
    for m in (LITE, DFM):
        assert abs(pcell("bench", m, s, c) - C.g4(s, c, m)) <= 0.011, (m, s, c, pcell("bench", m, s, c), C.g4(s, c, m))
cell_rms = lambda m, s, c: float(np.sqrt(np.mean(G_ALL[s, c, m] ** 2)))
g_cell = lambda m, s, c: cell_rms(m, s, c) if m in BENCH_DESIGNS else C.g4(s, c, m)
pair_all = lambda m: float(np.mean([g_cell(m, s, c) for s, c in PAIR_CELLS]))
single_all = lambda m: float(np.mean([g_cell(m, "single", c) for c in C.COLS]))
mp_all = lambda m: float(np.mean([g_cell(m, s, c) for s in ("multipath15", "multipath25") for c in C.COLS]))
s2s_all = lambda m: float(np.mean([g_cell(m, s, "Synth→Sim") for s in C.PAIRS]))


def rank_rows(rows, seed):
    """build_impl_deck.ranking on any rows: every row against every other in all 15 cells by the bench's paired
    bootstrap, cells won and lost, ordered by won minus lost (equal: the lower mean pair GOSPA first)."""
    won, lost = dict.fromkeys(rows, 0), dict.fromkeys(rows, 0)
    rms = lambda v: np.sqrt(np.mean(v ** 2, axis=-1))
    for s, c in CELLS:
        n = len(G_ALL[s, c, rows[0]])
        idx = np.random.default_rng(seed).integers(0, n, (B._BOOT, n))
        r = {m: rms(G_ALL[s, c, m][idx]) for m in rows}
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                lo, hi = np.percentile(r[a] - r[b], B._BOOT_CI)
                if hi < 0:
                    won[a] += 1; lost[b] += 1
                elif lo > 0:
                    won[b] += 1; lost[a] += 1
    return sorted(rows, key=lambda m: (lost[m] - won[m], pair_all(m))), won, lost


_r0 = rank_rows(list(I.ROWS), B._BOOT_SEED)
assert _r0[0] == list(I.RANK_WL) and _r0[1] == I.WON and _r0[2] == I.LOST, "rank_rows does not reproduce the bench ranking"
ROWS_EXT = list(I.ROWS) + list(BENCH_DESIGNS)
RANK_ALL, WON_ALL, LOST_ALL = rank_rows(ROWS_EXT, B._BOOT_SEED)
_ORD = [RANK_ALL] + [rank_rows(ROWS_EXT, sd)[0] for sd in range(B._BOOT_SEED + 1, B._BOOT_SEED + 1 + I.RANK_SEEDS)]
RANGE_ALL = {m: (min(o.index(m) for o in _ORD) + 1, max(o.index(m) for o in _ORD) + 1) for m in ROWS_EXT}

# ---- go / no-go (the pilot slide's rule): no trailing pair cell against Lite on dev and on held-out, memory within 2x
MEM_CAP = 2.0
GO = {}
for m in DESIGNS:
    dv, hd = pcount("dev", m, LITE, PAIR_CELLS), pcount("held", m, LITE, PAIR_CELLS)
    GO[m] = dict(dev=dv, held=hd, mem=WEIGHTS[m] / WEIGHTS[LITE],
                 go=dv["trails"] == 0 and hd["trails"] == 0 and WEIGHTS[m] <= MEM_CAP * WEIGHTS[LITE])
VERDICT = lambda m: "GO" if GO[m]["go"] else "NO-GO"


def snr_curve(m, cells, st="dev"):
    """RMS GOSPA per SNR bin over the scenes of these cells, one pilot set [deg]."""
    edges = PIL[st]["meta"]["snr_edges"]
    out = []
    for j in range(len(edges) - 1):
        v = np.concatenate([PNZ[st][f"{s}|{c}|{PKEY[m]}"][np.digitize(PNZ[st][f"{s}|{c}|snr"], edges[1:-1]) == j]
                            for s, c in cells])
        out.append(float(np.sqrt(np.mean(v ** 2))))
    return out


MP_CELLS = [(s, c) for s, c in PAIR_CELLS if s.startswith("multipath")]


def fig_pilot():
    """pl_1: validation score per validated epoch (both designs, both domains) against Lite's best;
    pl_2: GOSPA by SNR bin on dev scenes, all pair cells and the multipath cells."""
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    sty = {SWIN: dict(color="#1f77b4", marker="o"), CAPS: dict(color="#d62728", marker="s")}
    for ax, d in zip(axs, DOMS):
        for m in (SWIN, CAPS):
            ep, v, best = CURVES[m, d]
            ax.semilogy(ep, v, ms=5, lw=1.4, label=f"{m.split()[0]} (best {best:.2f})", **sty[m])
        ax.axhline(LITE_BEST[d], color="0.3", ls="--", lw=1.2)
        ax.plot([EPOCHS * 0.5], [LITE_BEST[d]], marker="D", color="0.3", ms=6, ls="none",
                label=f"Lite's best ({LITE_BEST[d]:.2f})")
        ax.set_title(f"trained on {'synthetic' if d == 'synth' else 'DataSim'} scenes", fontsize=11)
        ax.set_xlabel("epoch"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=9)
    axs[0].set_ylabel("validation score (lower is better)")
    fig.tight_layout(); save(fig, "pl_1")

    edges = PIL["dev"]["meta"]["snr_edges"]
    mids = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]
    sty2 = {LITE: dict(color="0.25", marker="D"), DFM: dict(color="#9467bd", marker="^"),
            SWIN: dict(color="#1f77b4", marker="o"), CAPS: dict(color="#d62728", marker="s"),
            SWIN_BEST: dict(color="#1f77b4", marker="o", mfc="none", mew=1.6, ls="--")}
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.8), sharey=True)
    for ax, (ttl, cells) in zip(axs, (("all pair cells", PAIR_CELLS), ("multipath cells", MP_CELLS))):
        for m in dict.fromkeys((LITE, DFM, SWIN, SWIN_BEST, CAPS)):
            ax.plot(mids, snr_curve(m, cells), ms=6, lw=1.4, label=NAME(m), **sty2[m])
        ax.set_title(f"{ttl}, dev scenes", fontsize=11); ax.set_xlabel("SNR bin centre [dB]")
        ax.set_xticks(mids); ax.grid(alpha=0.3); ax.legend(fontsize=9)
    axs[0].set_ylabel("GOSPA, RMS over the bin's scenes [deg]")
    fig.tight_layout(); save(fig, "pl_2")


def s_pilot_train():
    sl = A.slide("Pilot 1: training on Lite's recipe", "Final",
                 f"{N_TRAIN:,} scenes, {N_VAL:,} for validation, {EPOCHS} epochs, both domains; the same validation set as Lite")
    A.place(sl, FIGD / "pl_1.png", 0.3, 1.15, 7.4, 4.6, "pl_1")
    hdr = ["Row", "Trained on", "Best val.", "Weight, 1 source", "Weight, incoh. pair", "Weight, coh. pair", "Window ×σ"]
    rows = [hdr]
    for m in (LITE, SWIN, CAPS):
        for d in DOMS:
            t = TUNE[m, d]
            ch = t["pair_split"]["chosen"]
            best = LITE_BEST[d] if m == LITE else CURVES[m, d][2]
            rows.append([NAME(m) if m != LITE else "Lite", "synthetic" if d == "synth" else "DataSim", f"{best:.2f}",
                         f"{t['beta_single']['chosen']:g}", f"{ch['beta_inc']:g}", f"{ch['beta_coh']:g}", f"{ch['kappa']:g}"])
    C.table(sl, 7.85, 1.2, 5.25, [[r[0].split()[0], r[1], r[2], r[3], r[4], r[5], r[6]] for r in rows],
            [0.85, 0.85, 0.6, 0.7, 0.75, 0.75, 0.75], size=10, head_fill=B.THEMES["Final"][0])
    A.bullets(sl, 7.85, 3.5, 5.25, 3.7, [
        ("Score:", "the one Lite's checkpoint was chosen by: angle error after the readout."),
        ("Readout:", "its weights tuned on validation, as Lite's; σ is the network's uncertainty."),
        ("Caps:", "starts from Lite's trained encoder, so its first score is already low.")], size=12)
    A.notes(sl, "Logs: data/simulations/results/swincaps_pilot_logs; tuning: data/weights/{doaswin,doacaps}_150MHz_<dom>_tune.json; "
                "Lite's best: task62_train_record.json. Validation: retrain_150 build_set(1000, seed 202), RMSPE summed per "
                "batch of 128 after the MAP readout at its default weights, every 5th epoch.")


def s_pilot_cells(st):
    sl = A.slide(f"Pilot {2 if st == 'dev' else 3}: {SET_TXT[st]}", "Final",
                 "GOSPA [deg] per cell; each row coloured on its own; words: the deck's paired bootstrap vs Lite")
    cols = (LITE, DFM, SWIN, SWIN_A, SWIN_B, SWIN_C, CAPS)
    rows = [["Scenario", "Train → test", "Lite", "DoAFormer", "Swin", "Swin A", "Swin B", "Swin C", "Caps",
             f"{SHORT[SWIN_BEST]} vs Lite", "Caps vs Lite"]]
    for s, c in CELLS:
        rows.append([C.SCEN_LAB[s], c, *(f"{pcell(st, m, s, c):.2f}" for m in cols),
                     pword(st, SWIN_BEST, LITE, s, c), pword(st, CAPS, LITE, s, c)])
    t = C.table(sl, 0.4, 1.1, 12.5, rows, [1.6, 1.35, 0.85, 1.1, 0.85, 0.9, 0.9, 0.9, 0.85, 1.6, 1.6], size=11,
                head_fill=B.THEMES["Final"][0])
    nc = 2 + len(cols)
    for i in range(1, len(rows)):
        I.heat(t, [(i, j) for j in range(2, nc)], [float(rows[i][j]) for j in range(2, nc)])
    cnt = {m: btt(pcount(st, m, LITE, CELLS)) for m in (SWIN, SWIN_A, SWIN_B, SWIN_C, CAPS)}
    A.text(sl, 0.45, 6.6, 12.4, 0.7, f"Over the {len(CELLS)} cells (beats / ties / trails Lite): Swin {cnt[SWIN]}; Swin A "
           f"{cnt[SWIN_A]}; Swin B {cnt[SWIN_B]}; Swin C {cnt[SWIN_C]}; Caps {cnt[CAPS]}. {PIL[st]['meta']['n_per_cell']} "
           f"scenes per cell. A: ML refine readout; B: {NAME(SWIN_B)}, readout chosen on dev; C: B + covariance token.",
           size=11, color=A.COL_SUB)
    A.notes(sl, f"Source: swincaps_pilot_{st}.json (deck/swincaps_pilot.py {st}). Bootstrap: 2000 resamples, seed 0, 95 %.")


def s_pilot_claims():
    sl = A.slide("Pilot 4: the talks' claims, checked", "Final",
                 "DoA-Swin: low SNR; DoA-Caps: coherent multipath — dev scenes, by SNR bin")
    A.place(sl, FIGD / "pl_2.png", 0.3, 1.15, 7.6, 6.1, "pl_2")
    edges = PIL["dev"]["meta"]["snr_edges"]
    low = f"{edges[0]:g}–{edges[1]:g} dB"
    sw_low = [PIL["dev"]["snr_words"][f"{s}|{c}"][f"{pk(SWIN)} | {pk(LITE)}"][0] for s, c in CELLS]
    sw_low = {k: sw_low.count(k) for k in ("beats", "ties", "trails")}
    mpc = [(s, c) for s, c in PAIR_CELLS if s.startswith("multipath")]
    cp_mp = {st: pcount(st, CAPS, LITE, mpc) for st in ("dev", "held")}
    ent = {k: float(np.mean([PIL["dev"]["entropy"][f"{s}|{c}"][k] for s, c in mpc])) for k in ("trained", "prototype")}
    lo_sw, lo_li = snr_curve(SWIN, PAIR_CELLS)[0], snr_curve(LITE, PAIR_CELLS)[0]
    A.bullets(sl, 8.1, 1.2, 5.0, 6.0, [
        ("Swin, lowest bin", f"({low}), vs Lite per cell: {btt(sw_low)} (beats / ties / trails)."),
        ("", f"There Swin's pairs score {lo_sw:.1f}° ({SHORT[SWIN_BEST]}: {snr_curve(SWIN_BEST, PAIR_CELLS)[0]:.1f}°), "
             f"Lite's {lo_li:.1f}°."),
        ("", "The low-SNR claim does not carry over."),
        ("Caps, multipath cells", f"vs Lite: dev {btt(cp_mp['dev'])}, held-out {btt(cp_mp['held'])}."),
        ("Routing:", f"mean coupling entropy {ent['trained']:.2f} nats trained, {ent['prototype']:.2f} untrained "
                     f"(ln 2 = {np.log(2):.2f}: an even split)."),
        ("", "So the trained routing still splits most votes almost evenly."),
        ("Not checked:", "the w head's separated waveforms; the pilot scores angles only.")], size=13)
    A.notes(sl, "Bins: the generator's SNR range in 6-dB bins (swincaps_pilot SNR_EDGES). Per-bin words: the paired bootstrap "
                "per cell on that bin's scenes. Entropy: the last routing pass' c_ij over the source capsules, mean over "
                "tokens' capsules and scenes; untrained = the design deck's prototype (seed 0) with Lite's encoder.")


def s_pilot_verdict():
    sl = A.slide("Pilot verdict: go / no-go", "Final", "Rule: no pair cell trails Lite on dev or held-out; weights within "
                 f"{MEM_CAP:g}× Lite's")
    cols = BENCH_DESIGNS
    rows = [["Check", *(SHORT[m] for m in cols)],
            [f"Dev pairs vs Lite ({len(PAIR_CELLS)} cells)", *(btt(GO[m]["dev"]) for m in cols)],
            [f"Held-out pairs vs Lite ({len(PAIR_CELLS)} cells)", *(btt(GO[m]["held"]) for m in cols)],
            [f"Weights vs Lite (cap {MEM_CAP:g}×)", *(f"{GO[m]['mem']:.2f}×" for m in cols)],
            ["Bench rank (after held-out)", *(rank_txt_all(m) + f" of {len(ROWS_EXT)}" for m in cols)],
            ["Verdict", *(VERDICT(m) for m in cols)]]
    C.table(sl, 0.4, 1.2, 12.5, rows, [3.5] + [9.0 / len(cols)] * len(cols), size=15, head_fill=B.THEMES["Final"][0])
    A.bullets(sl, A.LX, 3.75, 12.4, 3.6, WHY, size=14)
    A.notes(sl, f"Counts: beats / ties / trails Lite. Bench rank: the bench ranking with the {len(BENCH_DESIGNS)} design rows "
                f"added (Comparison 2). Swin A: run 2's network + ML refine; Swin B: {NAME(SWIN_B)}, its readout chosen on dev; "
                "Swin C: step B plus the covariance token (Pilot 1h-1m). "
                + seed_txt([(m, LITE) for m in cols]) + " " + train_run_txt())


DIAG = json.loads((RES / "swincaps_swin_diag.json").read_text(encoding="utf-8"))
RUN1, RUN2 = "doaswin_150MHz_synth_run1.pt", "doaswin_150MHz_synth.pt"
SWIN_RUN1 = val_curve(LOGD / "doaswin_run1.log")


def s_pilot_swin_fix():
    """The journey (feedback: document progress in the deck): Swin run 1 trailed; the cause; the fix; run 2."""
    sl = A.slide("Pilot 1b: DoA-Swin, run 1 → run 2", "Final",
                 "Run 1 trailed Lite: wrong tokens, not wrong angles; the presence loss was too weak")
    kinds = ("single", "independent", "coherent")
    lab = {"single": "one source", "independent": "independent pair", "coherent": "coherent pair"}
    rows = [["Scenes", "Right tokens, run 1", "Right tokens, run 2", "Presence: true / best other, run 1",
             "GOSPA run 1", "GOSPA run 2", "GOSPA Lite"]]
    for k in kinds:
        a, b = DIAG[RUN1][k], DIAG[RUN2][k]
        rows.append([lab[k], f"{100 * a['hit']:.0f} %", f"{100 * b['hit']:.0f} %",
                     f"{a['pres_true']:.2f} / {a['pres_other']:.2f}", f"{a['swin_map']:.2f}", f"{b['swin_map']:.2f}",
                     f"{a['lite_map']:.2f}"])
    t = C.table(sl, 0.4, 1.15, 12.5, rows, [1.9, 1.55, 1.55, 2.4, 1.7, 1.7, 1.7], size=12, head_fill=B.THEMES["Final"][0])
    for i in range(1, len(rows)):
        I.heat(t, [(i, 4), (i, 5), (i, 6)], [float(rows[i][j]) for j in (4, 5, 6)])
    a, c = DIAG[RUN1]["independent"], DIAG[RUN1]["coherent"]
    A.bullets(sl, A.LX, 2.75, 12.4, 4.5, [
        ("Step 1, run 1:", f"best validation score {SWIN_RUN1[2]:.2f}, Lite's {LITE_BEST['synth']:.2f}."),
        ("Consideration:", f"on scenes it picked right its angles were good: GOSPA {a['swin_map_hit']:.2f} / "
                           f"{c['swin_map_hit']:.2f} (Lite there {a['lite_map_hit']:.2f} / {c['lite_map_hit']:.2f})."),
        ("Cause:", "the presence loss was averaged over every token of the batch; the angle loss is summed."),
        ("", "So the shared layers barely learned where sources are."),
        ("Step 2, fix:", "presence loss summed over tokens and scenes; same recipe otherwise."),
        ("Result, run 2:", f"best validation score {CURVES[SWIN, 'synth'][2]:.2f}; coherent pairs still miss most."),
        ("Next lever:", "forward-backward averaging decorrelates coherent pairs, on a symmetric array."),
        ("", f"Rejected: our measured array is {100 * DIAG['meta']['fb_asym_median']:.0f} % (median) from conjugate "
             "symmetry.")], size=13)
    A.notes(sl, f"deck/swincaps_swin_diag.py: {DIAG['meta']['n_per']} scenes per type on the training recipe, seed "
                f"{DIAG['meta']['seed']} (the validation seed, another draw order: not held-out); right = every pick within {DIAG['meta']['hit_tok']} token of a true one; GOSPA after "
                "the MAP readout, Lite deployed synth. Run 1: doaswin_150MHz_synth_run1.pt, log doaswin_run1.log. Fix: "
                "DoASwinNet bce_reduction 'sum' (src/models_pack/doa_swin.py).")


CAPS0 = "DoA-Caps no physics"        # the physics-loss ablation (retrain_150 doacaps --phys-weight 0 --suffix _phys0)
TUNE0 = {d: json.loads((REPO / f"data/weights/doacaps_150MHz_{d}_phys0_tune.json").read_text(encoding="utf-8")) for d in DOMS}
SIM_COL = "Sim→Sim"                   # the DataSim-trained checkpoint's own column


def s_pilot_caps_ablation():
    """The journey: Caps trailed Lite in the DataSim-trained column; was the physics loss to blame? (no)"""
    sl = A.slide("Pilot 1c: DoA-Caps, is the physics loss to blame?", "Final",
                 "Were Caps' DataSim-trained losses the physics loss? DataSim scenes carry echoes the M-path decoder cannot "
                 "explain")
    w = lambda a, b, cells: btt(pcount("dev", a, b, cells))
    sim_cells = [(s_, c) for s_, c in PAIR_CELLS if c == SIM_COL]
    rows = [["", "With physics loss (the design)", "Without physics loss"],
            [f"Dev pair cells vs Lite ({len(PAIR_CELLS)})", w(CAPS, LITE, PAIR_CELLS), w(CAPS0, LITE, PAIR_CELLS)],
            [f"… of them {SIM_COL} ({len(sim_cells)})", w(CAPS, LITE, sim_cells), w(CAPS0, LITE, sim_cells)],
            ["Without vs with, dev, all cells", "--", w(CAPS0, CAPS, CELLS)]]
    for d in DOMS:
        rows.append([f"Validation pairs after the readout, {'synthetic' if d == 'synth' else 'DataSim'}",
                     f"{TUNE[CAPS, d]['pair_split']['scores'][_split_key(TUNE[CAPS, d])]:.2f}",
                     f"{TUNE0[d]['pair_split']['scores'][_split_key(TUNE0[d])]:.2f}"])
    C.table(sl, 0.4, 1.2, 12.5, rows, [5.3, 3.6, 3.6], size=14, head_fill=B.THEMES["Final"][0])
    A.bullets(sl, A.LX, 3.45, 12.4, 3.8, [
        ("Hypothesis:", "the physics loss fits echo power, so it pulls the angles off the truth."),
        ("Test:", "the same recipe with the physics loss off, both domains, decided on dev only."),
        ("Result:", "the same cells trail; validation is no better. The hypothesis is rejected."),
        ("Kept:", "the design, physics loss on; the cause of the DataSim gap stays open.")], size=14)
    A.notes(sl, "Counts: beats / ties / trails Lite (paired bootstrap per cell, dev). Validation: retrain_150's tuning log "
                "(the chosen split readout's score). Checkpoints: doacaps_150MHz_<dom>_phys0.pt.")


def _split_key(t):
    c = t["pair_split"]["chosen"]
    return f"{c['beta_inc']:g}|{c['beta_coh']:g}|{c['kappa']:g}"


# ---------------------------------------------------------------- why Swin trails, steps A and B (2026-12-16)
# The user, after the why-analysis: "Implement A and B and update the deck". Journey slides (feedback: document
# progress in the deck): the cause, step A (readout), step B (input, then training and the split), the choice on dev.
WHY_D = D["why"]
SPLIT = PIL["dev"]["split"]
TOL_DEG = PIL["dev"]["meta"]["tol_deg"]
MUSR = "MUSIC (classical)"            # the bench's MUSIC + ML refine row (C.shown's name)
TYPES = ("reuse", "multipath")
C_SW, C_SWB, C_LI, C_MUS, C_SWC = "#1f77b4", "#2ca02c", "0.25", "#8A2E5D", "#D35400"
SPEC_ROWS = (("beamscan", "v", "#0F6E5C"), ("MVDR", "^", "#B4531A"), ("MUSIC", "s", "#8A2E5D"))
STY = {SWIN: dict(color=C_SW, marker="o"), SWIN_A: dict(color=C_SW, marker="o", mfc="none", mew=1.8),
       SWIN_B0: dict(color=C_SWB, marker="^"), SWIN_BR: dict(color=C_SWB, marker="^", mfc="none", mew=1.8),
       LITE: dict(color=C_LI, marker="D"), MUSR: dict(color=C_MUS, marker="s"), SWIN_C: dict(color=C_SWC, marker="v"),
       SWIN_C0: dict(color=C_SWC, marker="v", mfc="none", mew=1.8, ls="--")}
LAB = {SWIN: "DoA-Swin, run 2 (MAP readout)", SWIN_A: "Swin A: run 2 + ML refine", SWIN_B0: "Swin B: covariance in, MAP readout",
       SWIN_BR: "Swin B + ML refine", LITE: "DoAFormer-Lite", MUSR: "MUSIC + ML refine",
       SWIN_C: "Swin C: B + covariance token", SWIN_C0: "Swin C without M (ablation)"}
NPC_DEV = PIL["dev"]["meta"]["n_per_cell"]
DEV_TXT = f"dev scenes (seeds + 500,000), {NPC_DEV} per cell"
pct = lambda v: f"{100 * v:.0f} %"
split_v = lambda typ, m, k: SPLIT[typ][pk(m)][k]
cells_lab = [f"{C.SCEN_LAB[s]}\n{c}" for s, c in PAIR_CELLS]
mean_dev = lambda m: float(np.mean([pcell("dev", m, s, c) for s, c in PAIR_CELLS]))


def _split_plot(ax, rows):
    """Right-pair share by 'shown' (one of Swin's input spectra shows both sources), dev pairs, per scenario type."""
    for j, typ in enumerate(TYPES):
        for k, m in enumerate(rows):
            xs = np.array([0, 1]) + 3 * j + (k - (len(rows) - 1) / 2) * 0.16
            ax.plot(xs, [split_v(typ, m, "shown"), split_v(typ, m, "not_shown")], ms=8, lw=1.2,
                    label=LAB[m] if j == 0 else None, **STY[m])
        ax.text(3 * j + 0.5, 1.03, f"shown on {pct(SPLIT[typ]['share_shown'])}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks([0, 1, 3, 4])
    ax.set_xticklabels([f"{t}:\n{w}" for t in TYPES for w in ("shown", "not shown")])
    ax.set_ylabel(f"share of scenes: both angles within {TOL_DEG:g}°")
    ax.set_ylim(0, 1.12); ax.grid(alpha=0.3)


def _example(ax, rows, ys):
    """The worked example's truth and the rows' angles, as markers at heights ys."""
    for t in WHY_D["gt"]:
        ax.axvline(t, color="k", lw=1.4, ls="--")
    for m, y in zip(rows, ys):
        e = WHY_D["est"][pk(m)]
        ax.plot(e, [y] * len(e), ls="none", ms=10, label=f"{LAB[m]}: angles", **STY[m])
    ax.plot([], [], color="k", ls="--", label="true angles")
    ax.set_xlim(WHY_D["gt"].min() - 35, min(WHY_D["gt"].max() + 35, -SW["lo_deg"] + 2))


def fig_why():
    """why_1: (a) right pair by 'shown' (run 2, Lite, MUSIC + ML refine); (b) the worked example, run 2's input."""
    w = WHY_D
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw=dict(width_ratios=[1, 1.3]))
    _split_plot(a, [MUSR, SWIN, LITE])
    a.set_title(f"(a) Right pair, by: does a Swin input spectrum show both?\n(dev, {SPLIT['multipath']['n']:,} pair "
                "scenes per type)", fontsize=11)
    a.legend(loc="lower left", fontsize=9)
    for k, (lab, mk, c) in enumerate(SPEC_ROWS):
        b.plot(w["az"], w["inp"][k], color=c, marker=mk, markevery=20, ms=5, lw=1.2, label=f"input: {lab}")
    _example(b, [SWIN, LITE], (0.15, 0.06))
    b2 = b.twinx()
    b2.plot(w["tok"], w["pres"][pk(SWIN)], color=C_SW, marker="o", ms=4, ls=":", mfc="none", label="Swin presence, per token")
    b2.set_ylim(0, 1.05); b2.set_ylabel("Swin presence")
    b.set_ylim(-1.05, 0.22); b.set_xlabel("azimuth [deg]"); b.set_ylabel(f"spectrum: dB below its peak, / {FL:g}")
    b.set_title(f"(b) Dev scene {w['i']}: multipath ≥15°, Synth→Synth, SNR {w['snr']:.1f} dB:\none lobe in every spectrum",
                fontsize=11)
    h1, l1 = b.get_legend_handles_labels(); h2, l2 = b2.get_legend_handles_labels()
    b.legend(h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(1.12, 0.5), fontsize=8.5)
    save(fig, "why_1")


def fig_step_a():
    """stepA_1: GOSPA per dev pair cell: run 2 (MAP readout), A (ML refine), MUSIC + ML refine, Lite."""
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    rows = [SWIN, SWIN_A, MUSR, LITE]
    for k, m in enumerate(rows):
        ax.plot(np.arange(len(PAIR_CELLS)) + (k - 1.5) * 0.12, [pcell("dev", m, s, c) for s, c in PAIR_CELLS],
                ls="none", ms=8, label=LAB[m], **STY[m])
    ax.set_xticks(range(len(PAIR_CELLS))); ax.set_xticklabels(cells_lab, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel(f"GOSPA [deg], RMS over {NPC_DEV} dev scenes"); ax.grid(alpha=0.3); ax.legend(fontsize=9)
    save(fig, "stepA_1")


def fig_step_b_in():
    """stepB_1: the worked example's 2N covariance channels; presence of run 2 and B; the angles."""
    w = WHY_D
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ch = w["inp"][4:4 + 2 * N_EL]
    vmax = float(np.abs(ch).max())
    half = SW["bin_deg"] / 2
    im = a.imshow(ch, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest",
                  extent=[w["az"][0] - half, w["az"][-1] + half, 2 * N_EL - 0.5, -0.5])
    a.set_yticks(range(2 * N_EL))
    a.set_yticklabels([f"Re {e + 1}" for e in range(N_EL)] + [f"Im {e + 1}" for e in range(N_EL)], fontsize=9)
    for t in w["gt"]:
        a.axvline(t, color="k", lw=1.2, ls="--")
    fig.colorbar(im, ax=a, pad=0.02, label="channel value")
    a.set_xlabel("azimuth [deg]"); a.set_ylabel("channel (part, element)")
    a.set_title(f"(a) The {2 * N_EL} covariance channels", fontsize=11)
    for m, mk in ((SWIN, "o"), (SWIN_B0, "^")):
        b.plot(w["tok"], w["pres"][pk(m)], color=STY[m]["color"], marker=mk, ms=4, ls=":" if m == SWIN else "-",
               mfc="none" if m == SWIN else STY[m]["color"], label=f"presence, {SHORT[m]}")
    _example(b, [SWIN, SWIN_B, LITE], (1.17, 1.10, 1.03))
    b.set_xlim(a.get_xlim())
    b.set_ylim(0, 1.22); b.set_ylabel("presence"); b.set_xlabel("azimuth [deg]"); b.grid(alpha=0.3)
    b.set_title("(b) Presence per token, and the angles", fontsize=11)
    h, l = b.get_legend_handles_labels()
    b.legend(h, [x.replace(": covariance in, MAP readout", "").replace(", run 2 (MAP readout)", " run 2") for x in l],
             fontsize=7.5, loc="center left", bbox_to_anchor=(0.0, 0.55))
    save(fig, "stepB_1")


def fig_step_b():
    """stepB_2: validation per epoch, run 2 vs B (each domain), Lite's best; the right-pair split with B."""
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    for ax, d in zip(axs[:2], DOMS):
        for m in (SWIN, SWIN_B0):
            ep, v, best = CURVES[m, d]
            ax.semilogy(ep, v, ms=5, lw=1.3, label=f"{'run 2' if m == SWIN else 'B'} (best {best:.2f})", **STY[m])
        ax.axhline(LITE_BEST[d], color="0.3", ls="--", lw=1.2)
        ax.plot([EPOCHS * 0.5], [LITE_BEST[d]], marker="D", color="0.3", ms=6, ls="none", label=f"Lite's best ({LITE_BEST[d]:.2f})")
        ax.set_title(f"Validation, trained on {'synthetic' if d == 'synth' else 'DataSim'} scenes", fontsize=11)
        ax.set_xlabel("epoch"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=9)
    axs[0].set_ylabel("validation score (lower is better)")
    _split_plot(axs[2], [SWIN, SWIN_B, LITE])
    axs[2].set_title("Right pair, by: does a spectrum show both? (dev)", fontsize=11)
    axs[2].legend(loc="lower left", fontsize=8.5)
    save(fig, "stepB_2")


def step_slide(title, sub, blk):
    """A pilot step as a block slide (build_algo_deck's layout: equations, bullets, plot, symbol legend)."""
    orig = A.slide
    A.slide = lambda t, th, s=None: orig(title, "Final", sub)
    try:
        return A.block_slide("S", dict(name="DoA-Swin", theme="Final", key="swin", blocks=[blk]), 0)
    finally:
        A.slide = orig


def s_pilot_why():
    sl = A.slide("Pilot 1d: why DoA-Swin trails on pairs", "Final",
                 "Its input often does not show both sources; its readout cannot recover a wrong pick")
    A.place(sl, FIGD / "why_1.png", 0.35, 1.1, 12.6, 4.75, "why_1")
    mp, ru = SPLIT["multipath"], SPLIT["reuse"]
    tm = pcount("dev", SWIN, MUSR, PAIR_CELLS)
    A.bullets(sl, A.LX, 5.9, 12.4, 1.5, [
        ("Shown:", f"a Swin input spectrum shows both sources on {pct(mp['share_shown'])} of multipath, "
                   f"{pct(ru['share_shown'])} of reuse dev pairs."),
        ("Then", f"Swin ≈ Lite on multipath ({split_v('multipath', SWIN, 'shown'):.2f} vs "
                 f"{split_v('multipath', LITE, 'shown'):.2f}); otherwise {split_v('multipath', SWIN, 'not_shown'):.2f} vs "
                 f"{split_v('multipath', LITE, 'not_shown'):.2f}. Lite reads the covariance itself."),
        ("Readout:", f"Lite's MAP search stays near Swin's picks. Swin trails MUSIC + ML refine in {tm['trails']} of "
                     f"{len(PAIR_CELLS)} dev pair cells.")], size=13)
    A.notes(sl, f"Shown: the spectrum's two highest local maxima within {TOL_DEG:g} deg of distinct true angles "
                "(swincaps_pilot.shown, on DoASwinNet.spectra). Right pair: both angles within the same tolerance. Example: "
                f"swincaps_data._why: no spectrum shows the pair, Lite right, Swin run 2 wrong (GOSPA > {SD.SWIN_BAD_DEG:g} vs "
                f"< {SD.LITE_GOOD_DEG:g} deg); the highest SNR of {WHY_D['n_cand']} such scenes out of {WHY_D['n_cell']}. "
                "The split is correlational; step B tests it.")


def blk_step_a():
    """The block of s_pilot_step_a (also exported to the DoA Explorer's tabs)."""
    va = pcount("dev", SWIN_A, MUSR, PAIR_CELLS)
    return dict(title="Step A: ML refine readout", fig="stepA_1", scene=f"The {len(PAIR_CELLS)} pair cells, {DEV_TXT}",
               eqs=[r"$\displaystyle \hat{\boldsymbol\theta}=\operatorname{ml\_refine\_count}(\mathbf X,\boldsymbol\mu,M)$,"
                    r" seeded by Swin's network angles $\boldsymbol\mu$",
                    r"$\displaystyle f_m(\theta)=\frac{\mathbf a^H\mathbf P^{\perp}_{\bar m}\hat{\mathbf R}\,\mathbf P^{\perp}_{\bar m}"
                    r"\mathbf a}{\mathbf a^H\mathbf P^{\perp}_{\bar m}\mathbf a}$",
                    r"each $\theta_m$ climbs $f_m$; a merged source is added at the best peak of $f_m$",
                    r"was: the MAP search, $|\theta_m-\mu_m|\le\kappa\sigma_m$ only (block S.7)"],
               does="ends Swin's row in MUSIC's ML refinement, started from Swin's network angles.",
               io="Swin's M network angles in; M angles out, less a pair angle left on the ±70° edge.",
               why=["The MAP search moves each pick by at most κσ: a wrong pick stays wrong.",
                    f"The refine climbs whole lobes. Dev pairs vs MUSIC + ML refine: {btt(va)}."],
               syms=["thatv", "mlrc", "X", "muv", "M", "fm", "a", "Pm", "R", "theta", "m", "kap", "sig", "mu"],
               ex={"M": "2", "muv": "run 2's network angles"},
               note="The same call as the bench's MUSIC row: on the bench, the pilot's MUSIC + ML refine equals the "
                    "bench traces' MUSIC row on every scene (trace check). No retraining: run 2's network. "
                    + seed_txt([(SWIN_A, MUSR)]),
               code=f"eval_150.ml_refine_count ({loc('deck/eval_150.py', 'ml_refine_count')}); swincaps_pilot._cell, row SWINR")


def s_pilot_step_a():
    step_slide("Pilot 1e: step A, the ML refine readout", "DoA-Swin pilot · no retraining", blk_step_a())


def blk_step_b_in():
    """The block of s_pilot_step_b_in (also exported to the DoA Explorer's tabs)."""
    w = WHY_D
    ne = 2 * N_EL
    return dict(title="Step B: covariance channels", fig="stepB_1",
               scene=f"Dev scene {w['i']}: multipath ≥15°, Synth→Synth, SNR {w['snr']:.1f} dB; truth "
                     + ", ".join(f"{t:.1f}°" for t in w["gt"]),
               eqs=[r"$\displaystyle \mathbf R_n=\hat{\mathbf R}/\lVert\hat{\mathbf R}\rVert_F$, the covariance at unit "
                    r"Frobenius norm",
                    r"$\displaystyle \mathbf c(\theta_k)="
                    r"\begin{bmatrix}\operatorname{Re}\big(\mathbf R_n\tilde{\mathbf a}(\theta_k)\big)\\ \operatorname{Im}\big("
                    r"\mathbf R_n\tilde{\mathbf a}(\theta_k)\big)\end{bmatrix}\in\mathbb R^{2N}$",
                    r"$\displaystyle \mathbf f_k=\operatorname{LN}\big(\mathbf W_{\mathrm e}\,[\bar s\ \ \bar s_{\mathrm{MV}}\ \ "
                    r"\bar s_{\mathrm{MU}}\ \ \sin\theta_k\ \ \mathbf c(\theta_k)^T]^T\big)$",
                    r"$\displaystyle \mathbf R_n=\big[\mathbf R_n\tilde{\mathbf a}(\theta_{k_1})\cdots\mathbf R_n\tilde{\mathbf a}"
                    r"(\theta_{k_N})\big]\big[\tilde{\mathbf a}(\theta_{k_1})\cdots\tilde{\mathbf a}(\theta_{k_N})\big]^{-1}$"],
               does=f"adds the normalised covariance to every bin's input: {ne} more values per bin.",
               io=f"the snapshots in; {4 + ne} rows of {L0} values out (the design: 4).",
               why=[f"The spectra show both sources on only {pct(SPLIT['multipath']['share_shown'])} of multipath dev pairs.",
                    "Any N bins carry the whole covariance, which Lite reads directly."],
               syms=["Rn", "R", "fro", "ck", "ReIm", "at", "thk", "k", "N", "fk", "LN", "We", "sbar", "kn"],
               ex={"N": str(N_EL), "Rn": rf"${N_EL}\times{N_EL}$", "ck": f"{ne} values per bin",
                   "We": rf"${DM}\times{4 + ne}$", "k": f"1 to {L0}", "kn": f"5 spread bins: error {w['rec_err']:.0e}"},
               note="The design's four rows come first, so they keep their meaning; the padding bins hold zeros. Same "
                    f"recipe as run 2 otherwise ({N_TRAIN:,} scenes, {EPOCHS} epochs, both domains); "
                    f"{w['params_cov']:,} weights.",
               code=f"cov_channels_torch ({loc(SWIN_PY, 'cov_channels_torch')}), DoASwinNet.spectra "
                    f"({loc(SWIN_PY, 'DoASwinNet')}); deck/retrain_150.py doaswincov [--datasim]")


def s_pilot_step_b_in():
    step_slide("Pilot 1f: step B, the covariance as input", "DoA-Swin pilot · retrained", blk_step_b_in())


def s_pilot_step_b():
    sl = A.slide("Pilot 1g: step B, training and the scenes the spectra miss", "Final",
                 "Validation per epoch; right pairs where no input spectrum shows both sources")
    A.place(sl, FIGD / "stepB_2.png", 0.3, 1.1, 12.7, 4.3, "stepB_2")
    b, r2, li = (split_v("multipath", m, "not_shown") for m in (SWIN_B, SWIN, LITE))
    bs, r2s, lis = (split_v("multipath", m, "shown") for m in (SWIN_B, SWIN, LITE))
    A.bullets(sl, A.LX, 5.55, 12.4, 1.8, [
        ("Training:", f"best validation {CURVES[SWIN_B0, 'synth'][2]:.2f} synthetic, {CURVES[SWIN_B0, 'datasim'][2]:.2f} "
                      f"DataSim; run 2 {CURVES[SWIN, 'synth'][2]:.2f}, {CURVES[SWIN, 'datasim'][2]:.2f}; Lite "
                      f"{LITE_BEST['synth']:.2f}, {LITE_BEST['datasim']:.2f}."),
        ("Not shown,", f"multipath: B right on {b:.2f} of scenes, run 2 {r2:.2f}, Lite {li:.2f}."),
        ("Not shown,", f"reuse: B {split_v('reuse', SWIN_B, 'not_shown'):.2f}, run 2 "
                       f"{split_v('reuse', SWIN, 'not_shown'):.2f}, Lite {split_v('reuse', LITE, 'not_shown'):.2f}: "
                       "no gain on independent pairs."),
        ("Shown,", f"multipath: B {bs:.2f}, run 2 {r2s:.2f}, Lite {lis:.2f}.")], size=13)
    A.notes(sl, f"Logs: swincaps_pilot_logs/doaswincov*.log; tuning: data/weights/doaswincov_150MHz_<dom>_tune.json. "
                f"B here: {NAME(SWIN_B)} (its readout chosen on dev, Pilot 1n). Split: swincaps_pilot_dev.json 'split'.")


# ---------------------------------------------------------------- step C (2026-12-16, the user: "Implement C")
# Journey: where B's wrong pairs go wrong (the design's diagnostic), the network with the token (diagram, block,
# pseudocode), then training and the rule fixed before the run.
WW = PIL["dev"]["wrong_where"]
NEAR = PIL["dev"]["meta"]["near_deg"]
REACH = WHY_D["reach"]
SDIFF = PIL["dev"]["split_diff"]
assert SDIFF["rows"] == [pk(SWIN_C), pk(SWIN_B0)], SDIFF["rows"]
LOC_MET = SDIFF["reuse"]["met"]                  # the rule: C's not-shown reuse right-pair share up by GAIN, interval > 0
SHORT_W = {SWIN: "Swin run 2", SWIN_B: "Swin B", SWIN_C: "Swin C", LITE: "Lite"}
WHERE = (("right pair", "right", "white", ""), ("wrong: a pick between the truths", "between", "#C0392B", "//"),
         (f"wrong: a pick within {NEAR:g}° of a truth, outside", "near", "#E67E22", ".."),
         (f"wrong: a pick farther than {NEAR:g}°, or missing", "far", "#7F8C8D", "xx"))


def ww(typ, m, k, of="all"):
    """Share of the dev pair scenes no input spectrum shows (of="all") or of the wrong pairs (of="wrong")."""
    d = WW[typ][pk(m)]
    v = d["n"] - d["wrong"] if k == "right" else d[k] + (d["missing"] if k == "far" else 0)
    return v / (d["n"] if of == "all" else d["wrong"])


def fig_where():
    """where_1: where the wrong pairs' farthest pick lies, dev scenes no input spectrum shows (run 2, B, Lite)."""
    rows = [SWIN, SWIN_B, LITE]
    fig, ax = plt.subplots(figsize=(9.0, 6.6))
    ys, labs, y = [], [], 0.0
    for typ in TYPES:
        for m in rows:
            left = 0.0
            for lab, key, col, hatch in WHERE:
                v = ww(typ, m, key)
                ax.barh(y, v, left=left, color=col, hatch=hatch, edgecolor="0.3", lw=0.6, label=lab if not ys else None)
                left += v
            labs.append(f"{typ}: {SHORT_W[m]}")
            ys.append(y)
            y += 1
        y += 0.6
    ax.set_yticks(ys); ax.set_yticklabels(labs); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.grid(alpha=0.3, axis="x")
    ax.set_xlabel(f"share of the dev pair scenes no input spectrum shows ({WW['reuse'][pk(SWIN)]['n']:,} reuse, "
                  f"{WW['multipath'][pk(SWIN)]['n']:,} multipath)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9)
    save(fig, "where_1")


def _tok_centres(L):
    """Centre azimuths of a stage's L tokens [deg], and which of them start inside the cone."""
    bpt = L0 // L
    return SW["lo_deg"] + SW["bin_deg"] * (bpt * np.arange(L) + (bpt - 1) / 2), bpt * np.arange(L) < NB


def fig_step_c_tok():
    """stepC_1: the worked example through the trained C: (a) what the token reads in the last block; (b) how much each
    token reads from the token, in each stage's last block."""
    w = WHY_D
    last = {}
    for r in w["walk"]:
        last[r["stage"]] = r                          # the walk is in block order: the last one per stage stays
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    r3 = last[max(last)]
    cen, ok = _tok_centres(r3["L"])
    a.plot(cen[ok], r3["reads"][:-1][ok], color=C_SWC, marker="v", ms=4, lw=1.2, label="share on each token")
    a.axhline(1 / (r3["L"] + 1), color="0.4", ls=":", lw=1.2, label="an even share")
    for t in w["gt"]:
        a.axvline(t, color="k", lw=1.2, ls="--")
    a.plot([], [], color="k", ls="--", label="true angles")
    a.set_xlabel("azimuth [deg]"); a.set_ylabel("share of the token's attention"); a.grid(alpha=0.3)
    a.set_title(f"(a) What the token reads, last block\n(stage {max(last) + 1}; its own share {r3['reads'][-1]:.2f})",
                fontsize=11)
    a.legend(fontsize=8)
    for (k, r), mk in zip(sorted(last.items()), ("o", "s", "^")):
        cen, ok = _tok_centres(r["L"])
        b.plot(cen[ok], r["on_token"][ok], marker=mk, ms=3.5, lw=1.0, markevery=max(1, int(ok.sum()) // 36),
               label=f"stage {k + 1} ({r['L']} tokens)")
    for t in w["gt"]:
        b.axvline(t, color="k", lw=1.2, ls="--")
    b.set_xlabel("azimuth [deg]"); b.set_ylabel("share of a token's attention on the token"); b.grid(alpha=0.3)
    b.set_title("(b) How much each token reads from the token,\neach stage's last block", fontsize=11)
    b.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "stepC_1")


def fig_step_c():
    """stepC_2: validation per epoch, B vs C (each domain), Lite's best; the right-pair split with C."""
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    for ax, d in zip(axs[:2], DOMS):
        for m in (SWIN_B0, SWIN_C, SWIN_C0):
            ep, v, best = CURVES[m, d]
            ax.semilogy(ep, v, ms=5, lw=1.3, label=f"{SHORT[m]} (best {best:.2f})", **STY[m])
        ax.axhline(LITE_BEST[d], color="0.3", ls="--", lw=1.2)
        ax.plot([EPOCHS * 0.5], [LITE_BEST[d]], marker="D", color="0.3", ms=6, ls="none", label=f"Lite's best ({LITE_BEST[d]:.2f})")
        ax.set_title(f"Validation, trained on {'synthetic' if d == 'synth' else 'DataSim'} scenes", fontsize=11)
        ax.set_xlabel("epoch"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=9)
    axs[0].set_ylabel("validation score (lower is better)")
    _split_plot(axs[2], [SWIN_B, SWIN_C, SWIN_C0, LITE])
    axs[2].set_title("Right pair, by: does a spectrum show both? (dev)", fontsize=11)
    axs[2].legend(loc="lower left", fontsize=8.5)
    save(fig, "stepC_2")


def s_pilot_c_where():
    sl = A.slide("Pilot 1h: where Swin B's wrong pairs go wrong", "Final",
                 "Dev pair scenes no input spectrum shows: the wrong pair's farthest pick")
    A.place(sl, FIGD / "where_1.png", 0.3, 1.1, 7.6, 6.2, "where_1")
    rb = REACH[pk(SWIN_B0)]
    A.bullets(sl, 8.1, 1.2, 5.0, 6.0, [
        ("Reuse:", f"{pct(ww('reuse', SWIN_B, 'between', 'wrong'))} of B's wrong pairs have a pick between the truths."),
        ("", f"{pct(ww('reuse', SWIN_B, 'near', 'wrong'))} have one within {NEAR:g}° outside; "
             f"{pct(ww('reuse', SWIN_B, 'far', 'wrong'))} miss farther."),
        ("Lite", f"errs the same way, less often: wrong on {pct(1 - ww('reuse', LITE, 'right'))} of these reuse scenes, "
                 f"B on {pct(1 - ww('reuse', SWIN_B, 'right'))}."),
        ("Reach:", f"a last-stage token of B already sees {rb[1]:.0f}° (median; {rb[0]:.0f}° to {rb[2]:.0f}°)."),
        ("", "The pairs here sit ≥15° or ≥25° apart: within that reach."),
        ("Prediction,", "made before step C ran: a global token gains little on reuse."),
        ("Rule:", f"C must lift B's reuse share by {SDIFF['gain']:g}, its bootstrap interval above 0.")], size=13)
    A.notes(sl, f"Data: swincaps_pilot_dev.json 'wrong_where' (swincaps_pilot.where_wrong): per wrong pair, the estimate "
                f"farthest from every truth; between = more than {TOL_DEG:g} deg inside both truths; near = within {NEAR:g} deg "
                "of a truth. Reach: receptive_field of B's network, last stage, tokens inside the cone (swincaps_data._why). "
                "The design (2026-12-16) quoted these shares before C was trained.")


def swin_c_alg():
    """Swin C for the deck's diagram and pseudocode helpers: block 1 = step B's input (Pilot 1f), block 2 = the six
    blocks with the token (new), blocks 3, 4 = the design's heads and readout (S.6, S.7)."""
    w = WHY_D
    return dict(
        name="DoA-Swin-Tok", theme="Final", key="swinc",
        sub="Step C: step B's network with one covariance token in every block",
        inp=A.IN_X, out=r"$\hat{\boldsymbol\theta}$ \small($M$)",
        intro=[("What:", "Swin B with one more row, the covariance token, in all six blocks."),
               ("New:", "block 2 only; it also takes the covariance and the count M."),
               ("Unchanged:", "block 1 (Pilot 1f), the heads (S.6) and the readout (S.7)."),
               ("Size:", f"{w['params_tok']:,} weights: {w['params_tok'] - w['params_cov']:,} more than B.")],
        diag_syms=["X", "N", "T", "M", "F0", "Fst", "mu", "sig", "thatv"],
        diag_ex={"X": rf"${N_EL}\times{T_SN}$", "N": str(N_EL), "T": str(T_SN), "M": str(M2),
                 "F0": rf"${L0}\times{DM}$", "Fst": rf"{STL[-1]} rows × {DM} (stage 3)"},
        notes=f"DoASwinNet(cov_channels=True, cov_token=True) ({loc(SWIN_PY, 'DoASwinNet')}); trained by deck/retrain_150.py "
              "doaswintok [--datasim]; checkpoints data/weights/doaswintok_150MHz_<dom>.pt.",
        blocks=[dict(title="Step B: covariance channels", arrow=rf"$\mathbf F^{{(0)}}$, ${L0}\times{DM}$"),
                dict(title="Covariance token", arrow=rf"$\mathbf F^{{(3)}}$, ${STL[-1]}\times{DM}$"),
                dict(title="Heads", arrow=r"$\mu_m,\ \sigma_m$"),
                dict(title="MAP readout", arrow=r"$\hat{\boldsymbol\theta}$")],
        pseudo=[(r"$\mathbf F\leftarrow\operatorname{LN}(\mathbf W_{\mathrm e}[\bar s;\bar s_{\mathrm{MV}};\bar s_{\mathrm{MU}};"
                 r"\sin\theta_k;\mathbf c(\theta_k)])$", "one token per bin, the covariance in", 1,
                 "DoASwinNet.spectra, DoASwin.embed"),
                (r"$\mathbf g\leftarrow\operatorname{LN}(\mathbf W_{\mathrm g}[\operatorname{vec}_{\mathrm h}\mathbf R_n;\mathbf o_M])$",
                 "the whole covariance and the count, one row", 2, "DoASwinNet.token_input, DoASwin.token_embed"),
                (r"\textbf{for} stage $=1,2,3$; \textbf{for} shift $=0,\ L_w/2$:", "", 2, "DoASwin.forward"),
                (r"\quad $\mathbf F\leftarrow\mathbf F+\operatorname{W\text{-}MSA}$ (or SW-MSA) with $\mathbf k_g,\mathbf v_g$ "
                 r"added to each window; FFN", "every window reads the token", 2, "WindowAttention.forward(g)"),
                (r"\quad $\mathbf g\leftarrow\mathbf g+$ attention of $\mathbf q_g$ on $\mathbf K_{\mathrm{all}},\mathbf k_g$; FFN",
                 "the token reads every token", 2, "WindowAttention.token_read"),
                (r"\quad both read the block's input; \textbf{if} stage $<3$: merge token pairs, keep $\mathbf g$",
                 "one exchange per block; widen the view", 2, "SwinBlock1D.forward, PatchMerge1D"),
                (r"$\pi_k,\ \mu_k,\ \sigma_k\leftarrow$ heads on $\mathbf F^{(3)}$; the $M$ tokens of highest $\pi_k$",
                 "where, and how sure", 3, "DoASwin.forward, DoASwin.propose"),
                (r"$\hat{\boldsymbol\theta}\leftarrow$ MAP readout near $\boldsymbol\mu$ (Lite's)", "polish with the likelihood",
                 4, "map_readout")],
        pseudo_syms=["Fcur", "LN", "We", "sbar", "thk", "ck", "gtok", "Wg", "vech", "Rn", "R", "oM", "Lw", "WMSA", "kvg", "KVa",
                     "FFN", "Fst", "pik", "muk", "M", "N", "d", "k", "thatv", "muv"])


def _titled(title, sub, fn, *args):
    """Run a build_algo_deck slide helper under this deck's own title and subtitle."""
    orig = A.slide
    A.slide = lambda t, th, s=None: orig(title, "Final", sub)
    try:
        return fn(*args)
    finally:
        A.slide = orig


def s_pilot_c_diagram():
    _titled("Pilot 1i: step C, Swin with a covariance token", "DoA-Swin pilot · block diagram", A.diagram_slide, "C",
            swin_c_alg())


def fig_step_c_start():
    """stepC_0: the worked example's token input (the Hermitian R_n's N^2 reals, then the one-hot of M) and g(0)."""
    w = WHY_D
    t, g0 = w["tok_in"], w["g0"]
    n2 = N_EL * N_EL
    nu = (n2 - N_EL) // 2
    groups = (("diagonal", 0, N_EL, "#1F4E79", ""), ("Re, above the diagonal", N_EL, N_EL + nu, "#2D8A4E", "//"),
              ("Im, above the diagonal", N_EL + nu, n2, "#C0392B", ".."), ("one-hot of M", n2, len(t), "0.55", "xx"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw=dict(width_ratios=[1.2, 1]))
    for lab, i, j, col, hatch in groups:
        a.bar(np.arange(i, j), t[i:j], color=col, hatch=hatch, edgecolor="0.3", lw=0.6, label=lab)
    a.axhline(0, color="0.3", lw=0.8)
    a.set_xlabel("token input index"); a.set_ylabel("value"); a.grid(alpha=0.3, axis="y")
    a.set_title(f"(a) The token's {len(t)} inputs", fontsize=11); a.legend(fontsize=8)
    b.bar(np.arange(len(g0)), g0, color=C_SWC, hatch="\\\\", edgecolor="0.3", lw=0.6)
    b.axhline(0, color="0.3", lw=0.8)
    b.set_xlabel("feature index"); b.set_ylabel("value"); b.grid(alpha=0.3, axis="y")
    b.set_title(f"(b) The token before block 1: {len(g0)} values", fontsize=11)
    fig.tight_layout()
    save(fig, "stepC_0")


def _scene_c():
    w = WHY_D
    return (f"Dev scene {w['i']}: multipath ≥15°, Synth→Synth, SNR {w['snr']:.1f} dB; truth "
            + ", ".join(f"{t:.1f}°" for t in w["gt"]) + "; Swin C trained on synthetic scenes")


def blk_step_c_start():
    """The block of s_pilot_step_c_start (also exported to the DoA Explorer's tabs)."""
    w = WHY_D
    return dict(title="Covariance token (1 of 2): its start", fig="stepC_0", scene=_scene_c(),
               eqs=[r"$\displaystyle \mathbf g^{(0)}=\operatorname{LN}\Big(\mathbf W_{\mathrm g}\begin{bmatrix}"
                    r"\operatorname{vec}_{\mathrm h}\mathbf R_n\\ \mathbf o_M\end{bmatrix}\Big)$, one row of width $d$",
                    r"$\operatorname{vec}_{\mathrm h}\mathbf R_n$: first $(\mathbf R_n)_{11},\dots,(\mathbf R_n)_{NN}$,",
                    r"then $\operatorname{Re}(\mathbf R_n)_{12},\dots,\operatorname{Re}(\mathbf R_n)_{N-1,N}$, then the same "
                    r"for $\operatorname{Im}$"],
               does="builds one row from the whole covariance and the source count.",
               io="the snapshots and M in; one row of width d out.",
               why=[f"{N_EL ** 2} reals hold the Hermitian covariance exactly; the token holds it once, for every window.",
                    "Otherwise M reaches the network only through the MUSIC spectrum; the ablation drops it."],
               syms=["g0", "Wg", "vech", "Rn", "oM", "M", "N", "LN", "d", "ReIm"],
               ex={"g0": rf"$1\times{DM}$", "Wg": rf"${DM}\times{N_EL ** 2 + 2}$", "vech": f"{N_EL ** 2} values",
                   "oM": "(0, 1) for M = 2", "N": str(N_EL), "d": str(DM), "M": str(M2)},
               note=f"Same recipe as B ({N_TRAIN:,} scenes, {EPOCHS} epochs, both domains); {w['params_tok']:,} weights, "
                    f"{w['params_tok'] - w['params_cov']:,} more than B (the token embedding and its norm).",
               code=f"DoASwinNet.token_input ({loc(SWIN_PY, 'DoASwinNet')}); DoASwin.token_embed, token_norm "
                    f"({loc(SWIN_PY, 'DoASwin')}); deck/retrain_150.py doaswintok [--datasim]")


def s_pilot_step_c_start():
    step_slide("Pilot 1j: step C, the covariance token (1 of 2)", "DoA-Swin pilot · retrained", blk_step_c_start())


def blk_step_c_tok():
    """The block of s_pilot_step_c_tok (also exported to the DoA Explorer's tabs)."""
    w = WHY_D
    rb = REACH[pk(SWIN_B0)]
    assert REACH[pk(SWIN_C)][0] == L0 * SW["bin_deg"], REACH[pk(SWIN_C)]     # every input bin, padding included
    return dict(title="Covariance token (2 of 2): the exchange", fig="stepC_1", scene=_scene_c(),
               eqs=[r"$\displaystyle \operatorname{Attn}(\mathbf F_w)=\operatorname{softmax}\!\Big(\frac{\mathbf Q\,[\mathbf K;\,"
                    r"\mathbf k_g]^T}{\sqrt{d_h}}+[\mathbf b_{\mathrm{rel}}+\boldsymbol\Omega,\ 0]\Big)\begin{bmatrix}\mathbf V\\ "
                    r"\mathbf v_g\end{bmatrix}$",
                    r"$\displaystyle \mathbf g\leftarrow\mathbf g+\operatorname{softmax}\!\Big(\frac{\mathbf q_g\,[\mathbf K_"
                    r"{\mathrm{all}};\,\mathbf k_g]^T}{\sqrt{d_h}}\Big)\begin{bmatrix}\mathbf V_{\mathrm{all}}\\ \mathbf v_g"
                    r"\end{bmatrix},\quad \mathbf g\leftarrow\mathbf g+\operatorname{FFN}(\operatorname{LN}\mathbf g)$",
                    r"$\alpha_{k\to g}$: the last weight of token $k$'s softmax; $\alpha_{g\to k}$: the token's weight on $k$"],
               does="lets every window read the token, and the token read every token, in all six blocks.",
               io="the tokens and the token in; both out, one exchange per block.",
               why=[f"B's last-stage tokens see {rb[1]:.0f}° (median); with the token, all {L0} input bins after two blocks.",
                    "It reuses each block's weights; only the token's start is new."],
               syms=["gtok", "Attn", "Fw", "QKV", "kvg", "KVa", "dh", "brel", "Om", "FFN", "LN", "fns", "agk", "akg", "k"],
               ex={"dh": str(DM // NH), "gtok": rf"$1\times{DM}$"},
               note="Heads joined and projected as in W-MSA (the block's own projection). Both updates read the block's input. "
                    "Merging leaves the token as it is. Plot: swincaps_data._token_walk, asserted to end in the network's "
                    "own presence.",
               code=f"WindowAttention.forward, token_read, token_weights ({loc(SWIN_PY, 'WindowAttention')}), SwinBlock1D.forward "
                    f"({loc(SWIN_PY, 'SwinBlock1D')}); deck/retrain_150.py doaswintok [--datasim]")


def s_pilot_step_c_tok():
    step_slide("Pilot 1k: step C, the covariance token (2 of 2)", "DoA-Swin pilot · retrained", blk_step_c_tok())


def s_pilot_c_pseudo():
    _titled("Pilot 1l: step C, pseudocode", "Numbered in the code's own order; purpose and block beside each step",
            A.pseudo_slides, "C", swin_c_alg())


def s_pilot_step_c():
    sl = A.slide("Pilot 1m: step C, training and the scenes the spectra miss", "Final",
                 "Validation per epoch; right pairs where no input spectrum shows both sources")
    A.place(sl, FIGD / "stepC_2.png", 0.3, 1.1, 12.7, 4.3, "stepC_2")
    sd = SDIFF["reuse"]
    c, b = split_v("reuse", SWIN_C, "not_shown"), split_v("reuse", SWIN_B0, "not_shown")
    A.bullets(sl, A.LX, 5.5, 12.4, 1.9, [
        ("Training:", f"best validation {CURVES[SWIN_C, 'synth'][2]:.2f} synthetic, {CURVES[SWIN_C, 'datasim'][2]:.2f} DataSim; "
                      f"B {CURVES[SWIN_B0, 'synth'][2]:.2f}, {CURVES[SWIN_B0, 'datasim'][2]:.2f}."),
        ("Rule,", f"reuse not shown: C right on {c:.2f}, B {b:.2f}; difference {sd['diff']:+.2f} "
                  f"[{sd['ci'][0]:+.2f}, {sd['ci'][1]:+.2f}]. " + ("Met: my prediction of little gain was wrong."
                                                                     if sd["met"] else "Not met, as predicted.")),
        ("Multipath,", f"not shown: C {split_v('multipath', SWIN_C, 'not_shown'):.2f}, B "
                       f"{split_v('multipath', SWIN_B0, 'not_shown'):.2f}, Lite {split_v('multipath', LITE, 'not_shown'):.2f}; "
                       f"difference {SDIFF['multipath']['diff']:+.2f} [{SDIFF['multipath']['ci'][0]:+.2f}, "
                       f"{SDIFF['multipath']['ci'][1]:+.2f}], " + ("above the bar too." if SDIFF["multipath"]["met"] else
                                                               f"under the {SDIFF['gain']:g} bar.")),
        ("Dev pairs:", f"C vs B {btt(pcount('dev', SWIN_C, SWIN_B0, PAIR_CELLS))}; vs Lite dev "
                       f"{btt(pcount('dev', SWIN_C, LITE, PAIR_CELLS))}, held-out {btt(pcount('held', SWIN_C, LITE, PAIR_CELLS))}."),
        ("Without M:", f"the ablation vs C, dev pairs {btt(pcount('dev', SWIN_C0, SWIN_C, PAIR_CELLS))}, held-out "
                       f"{btt(pcount('held', SWIN_C0, SWIN_C, PAIR_CELLS))}; its reuse not shown "
                       f"{split_v('reuse', SWIN_C0, 'not_shown'):.2f}."),
        ("So:", "the reuse gain holds without M: it comes from the token itself, not from M."
                if split_v("reuse", SWIN_C0, "not_shown") - b >= SDIFF["gain"] else
                "without M the reuse gain shrinks: M carries part of it.")],
              size=12)
    A.notes(sl, "Logs: swincaps_pilot_logs/doaswintok*.log; tuning: data/weights/doaswintok_150MHz_<dom>_tune.json. Rule "
                "(fixed in the design, before the run): swincaps_pilot_dev.json 'split_diff', a paired bootstrap over the reuse "
                "dev scenes no spectrum shows (2000 resamples, seed 0, 95 %). Counts: beats / ties / trails. "
                + seed_txt([(SWIN_C, SWIN_B0), (SWIN_C0, SWIN_C)]) + " " + train_run_txt())


def s_pilot_choice():
    sl = A.slide("Pilot 1n: steps A to C, which Swin goes on", "Final",
                 "Decided on dev pairs only; held-out and the bench are reported, not used")
    rows = [["Variant", "Changes", "Dev vs Lite", "Held-out vs Lite", "Dev vs MUSIC + ML refine", "Mean dev pair GOSPA"]]
    chg = {SWIN: "the design (run 2)", SWIN_A: "readout: ML refine", SWIN_B0: "input: + covariance",
           SWIN_BR: "input + readout", SWIN_C: "input + covariance token"}
    for m in SWIN_VARS:
        rows.append([SHORT[m] + (" (chosen)" if m == SWIN_BEST else ""), chg[m], btt(pcount("dev", m, LITE, PAIR_CELLS)),
                     btt(pcount("held", m, LITE, PAIR_CELLS)), btt(pcount("dev", m, MUSR, PAIR_CELLS)), f"{mean_dev(m):.2f}"])
    rows.append(["Lite", "the reference", "--", "--", btt(pcount("dev", LITE, MUSR, PAIR_CELLS)), f"{mean_dev(LITE):.2f}"])
    heat_table(sl, 0.4, 1.15, 12.5, rows, [2.3, 2.4, 1.85, 1.95, 2.3, 1.7], [(5, True, 2)], size=13,
               head_fill=B.THEMES["Final"][0])
    g = GO[SWIN_BEST]
    verdict = ("passes the go rule: no pair cell trails Lite on dev or held-out." if g["go"] else
               f"still trails Lite in {g['dev']['trails']} dev and {g['held']['trails']} held-out pair cells: "
               f"{VERDICT(SWIN_BEST)}.")
    A.bullets(sl, A.LX, 3.85, 12.4, 3.4, [
        ("Rule:", "fewest dev pair cells trailing Lite, then the lower mean dev pair GOSPA."),
        ("B's readout:", f"the MAP search kept. B + ML refine vs B, dev pairs: "
                         f"{btt(pcount('dev', SWIN_BR, SWIN_B0, PAIR_CELLS))}." if SWIN_B == SWIN_B0 else
                         f"the ML refine. B + ML refine vs B, dev pairs: {btt(pcount('dev', SWIN_BR, SWIN_B0, PAIR_CELLS))}."),
        ("Chosen:", f"{NAME(SWIN_BEST)}; it {verdict}"),
        ("Counts:", f"beats / ties / trails over the {len(PAIR_CELLS)} pair cells, {NPC_DEV} scenes each.")], size=14)
    A.notes(sl, "Words: the deck's paired bootstrap per cell (2000 resamples, seed 0, 95 %). Dev: swincaps_pilot_dev.json; "
                "held-out: swincaps_pilot_held.json. The bench rows (Comparison 1, 2) are Swin, Swin A, Swin B and Swin C.")


rank_txt_all = lambda m: f"{RANGE_ALL[m][0]}" if RANGE_ALL[m][0] == RANGE_ALL[m][1] else f"{RANGE_ALL[m][0]}–{RANGE_ALL[m][1]}"

# Why, per design (the verdict slide), each from the pilot's data
_sim_pairs = [(s_, c) for s_, c in PAIR_CELLS if c == "Sim→Sim"]
_syn_mp = [(s_, c) for s_, c in MP_CELLS if c != "Sim→Sim"]
_tr = lambda st, cells: pcount(st, CAPS, LITE, cells)["trails"]
_gap = lambda m: mean_dev(m) - mean_dev(LITE)
CLOSED = 1 - _gap(SWIN_BEST) / _gap(SWIN)        # share of run 2's dev pair gap to Lite the chosen variant closes
WHY = [("Swin:", f"the covariance input (step B) lowers its mean dev pair GOSPA from {mean_dev(SWIN):.2f}° to "
                 f"{mean_dev(SWIN_B0):.2f}°."),
       ("", f"Lite scores {mean_dev(LITE):.2f}°. {SHORT[SWIN_BEST]} still trails in {GO[SWIN_BEST]['dev']['trails']} of "
            f"{len(PAIR_CELLS)} dev and {GO[SWIN_BEST]['held']['trails']} held-out pair cells."),
       ("", f"On reuse pairs that no spectrum shows, B gains nothing: right on {split_v('reuse', SWIN_B, 'not_shown'):.2f}, "
            f"run 2 {split_v('reuse', SWIN, 'not_shown'):.2f}, Lite {split_v('reuse', LITE, 'not_shown'):.2f}."),
       ("", f"The covariance token (step C): reuse right {split_v('reuse', SWIN_C, 'not_shown'):.2f} where not shown; "
            f"the rule is {'met' if LOC_MET else 'not met'}."),
       ("Caps:", f"of its trailing pair cells, {_tr('dev', _sim_pairs)} of {_tr('dev', PAIR_CELLS)} (dev) and "
                 f"{_tr('held', _sim_pairs)} of {_tr('held', PAIR_CELLS)} (held-out) are DataSim-trained."),
       ("", f"Its network alone beats Lite's on synthetic-trained multipath: dev "
            f"{btt(pcount('dev', CAPS + NO, LITE + NO, _syn_mp))}, held-out {btt(pcount('held', CAPS + NO, LITE + NO, _syn_mp))}."),
       ("Bench:", f"Caps ranks {rank_txt_all(CAPS)}, next to Lite ({rank_txt_all(LITE)}). Swin C {rank_txt_all(SWIN_C)}, "
                  f"Swin B {rank_txt_all(SWIN_B)}, Swin A {rank_txt_all(SWIN_A)}, Swin {rank_txt_all(SWIN)} of {len(ROWS_EXT)}."),
       ("Hint:", f"Caps is a near-tie with Lite, not a gain. {SHORT[SWIN_BEST]} closes {100 * CLOSED:.0f} % of Swin's "
                 f"gap to Lite, not all.")]


ROWS_ALL = RANK_ALL                  # every row in the bench's rank order, the designs placed where they rank
assert set(QUAL) == set(ROWS_ALL), set(QUAL) ^ set(ROWS_ALL)


def heat_table(sl, x, y, w, rows, col_w, heat_cols, size=11, head_fill=None):
    t = C.table(sl, x, y, w, rows, col_w, size=size, head_fill=head_fill)
    for j, low_good, digits in heat_cols:
        cells, vals = [], []
        for i in range(1, len(rows)):
            try:
                vals.append(float(str(rows[i][j]).replace("≈", "").replace(",", "").split()[0]))
                cells.append((i, j))
            except ValueError:
                pass
        if cells:
            I.heat(t, cells, vals, low_good=low_good, digits=digits)
    return t


def s_cmp_props():
    sl = A.slide("Comparison 1: what each algorithm is and costs", "Results",
                 f"Every row in bench rank order, the {len(BENCH_DESIGNS)} trained design rows included")
    rows = [["Algorithm", "Kind", "Learned weights", "Memory", "ms per pair", "Uncertainty", "Coherent pair: how"]]
    for m in ROWS_ALL:
        k, u, how = QUAL[m]
        t = ms_row(m)
        rows.append([NAME(m), k, f"{WEIGHTS[m]:,}" if m in WEIGHTS else "none", mem(WEIGHTS.get(m, 0)),
                     ("≈ " if m in RATIO else "") + (f"{t:.1f}" if t is not None else "--"), u, how])
    heat_table(sl, 0.3, 1.1, 12.75, rows, [2.75, 2.45, 1.3, 1.05, 1.05, 1.15, 3.0], [(4, True, 1)], size=12,
               head_fill=B.THEMES["Results"][0])
    A.text(sl, 0.35, 6.75, 12.6, 0.6, f"ms: one pair scene at a time, this laptop (timing.json). Designs: Lite's time × the "
           f"design/Lite ratio measured in one run (" + ", ".join(f"{SHORT[m]} {RATIO[m]:.2f}×" for m in BENCH_DESIGNS)
           + "). Memory: float32 weights.", size=10, color=A.COL_SUB)
    A.notes(sl, f"Weights: net_cost.json, build_impl_deck (Lite, DoAFormer, DU), prototypes (swincaps_data). Ratios: "
                f"{DATA_PY} _timing, net_cost.py's protocol: CPU, {TM['threads']} thread, batch 1, median of {TM['reps']} "
                f"{TM['scenario']} scenes, the designs' trained synth checkpoints (their sigma sets the readout window). "
                f"Measured ms there: " + ", ".join(f"{k} {v:.2f}" for k, v in TM["ms"].items()))


def s_cmp_bench():
    sl = A.slide("Comparison 2: measured on the bench", "Results",
                 f"GOSPA [deg], means over cells; won / lost: cells summed over every other row, {len(C.SCEN) * len(C.COLS)} each")
    rows = [["Algorithm", "Rank", "Won / lost", "Two sources", "One source", "Multipath", "Synth→Sim"]]
    for m in RANK_ALL:
        rows.append([NAME(m), rank_txt_all(m), f"{WON_ALL[m]} / {LOST_ALL[m]}",
                     f"{pair_all(m):.2f}", f"{single_all(m):.2f}", f"{mp_all(m):.2f}", f"{s2s_all(m):.2f}"])
    heat_table(sl, 0.4, 1.1, 12.5, rows, [3.0, 1.1, 1.6, 1.7, 1.6, 1.6, 1.9], [(3, True, 2), (4, True, 2), (5, True, 2),
                                                                                (6, True, 2)],
               size=11, head_fill=B.THEMES["Results"][0])
    A.text(sl, 0.45, 6.55, 12.4, 0.8, f"Rank: by cells won − lost; a range = its spread over {I.RANK_SEEDS + 1} bootstrap "
           f"draws. Two sources: the {len(C.PAIRS) * len(C.COLS)} pair cells. Synth→Sim: trained on clean scenes, tested on "
           f"scenes with reflections (pairs). The designs: trained in the pilot, scored here after dev and held-out.", size=10,
           color=A.COL_SUB)
    A.notes(sl, "Source: eval_150.json and its traces via build_impl_deck; the designs' per-scene GOSPA from "
                "swincaps_pilot_bench.npz (deck/swincaps_pilot.py bench), whose run reproduces the deployed Lite and DoAFormer "
                f"cells (asserted, 0.01). Adding the {len(BENCH_DESIGNS)} design rows adds their cells to every row's won / lost. Trace check: "
                f"{PIL['bench']['trace_check']}.")


def s_tradeoffs():
    sl = A.slide("Trade-offs against Lite", "Results", "What each design could gain, what it costs, and what could fail")
    pw, cw = SW["params"]["total"], CP["params"]["total"]
    rows = [["", "DoA-Swin", "DoA-Caps"],
            ["Could gain", "Physics in the input: MVDR and MUSIC sharpen pairs at high SNR.\nA presence map: any count, "
                           "local in angle.",
             "Routing assigns tokens to paths: aimed at coherent pairs.\nThe w head separates each path's waveform."],
            ["Weights", f"{pw:,}: {pw / WEIGHTS[LITE]:.2f}× Lite ({mem(pw)})", f"{cw:,}: {cw / WEIGHTS[LITE]:.2f}× Lite "
                                                                              f"({mem(cw)})"],
            ["Run time", f"{RATIO[SWIN]:.2f}× Lite: spectra {TM['ms']['DoA-Swin (spectra only)']:.2f} ms, "
                         f"{sum(SW['depths'])} blocks, readout", f"{RATIO[CAPS]:.2f}× Lite: {RIT} routing passes replace "
                                                                 f"the decoder"],
            ["Training", f"From scratch, Lite's recipe: {N_TRAIN:,} scenes, {EPOCHS} epochs.",
             f"Encoder warm-started from Lite ({CP['params']['encoder']:,} weights); same recipe."],
            ["Main risk", "At low SNR all three spectra blur together; the input then adds little.\n"
                          f"Tokens are {SW['tok_deg']:g}° wide: the offset head must be exact.",
             "Routing is known to train slowly and unstably.\nTwo capsules fix the count at two at most."],
            ["Keeps", "Lite's MAP readout and its σ: the likelihood still corrects the network.",
             "Lite's tokens, encoder and MAP readout: a clean ablation of the decoder."],
            ["Pilot", f"{VERDICT(SWIN_BEST)} ({SHORT[SWIN_BEST]}, chosen on dev): dev pairs vs Lite "
                      f"{btt(GO[SWIN_BEST]['dev'])}, held-out {btt(GO[SWIN_BEST]['held'])}.",
             f"{VERDICT(CAPS)}: dev pairs vs Lite {btt(GO[CAPS]['dev'])}, held-out {btt(GO[CAPS]['held'])}."]]
    rows = [[c.replace("\n", " ") for c in r] for r in rows]          # C.table sizes only a cell's first paragraph
    C.table(sl, 0.4, 1.1, 12.5, rows, [1.6, 5.45, 5.45], size=14, head_fill=B.THEMES["Results"][0])
    A.notes(sl, "Weights: swincaps_data (prototypes, equal to the trained). Times: the trained synth checkpoints. Recipe: "
                "task62_train_record.json (Lite synth). Pilot counts: beats / ties / trails Lite over the pair cells.")


def s_pilot():
    sl = A.slide("Pilot plan and go / no-go", "Final", "Dev scenes only; the bench is touched once, at the end")
    A.bullets(sl, A.LX, A.TOP + 0.1, 6.2, 6.0, [
        ("1. Train:", f"each design on Lite's recipe: {N_TRAIN:,} synthetic scenes, {N_VAL:,} for validation, "
                      f"{EPOCHS} epochs."),
        ("2. Tune:", "the readout's four settings on validation scenes, as Lite's were."),
        ("3. Dev check:", "paired bootstrap against Lite on the dev pairs."),
        ("4. Held-out:", "fresh seeds, the same test; only then the bench."),
        ("Go:", "ties or beats Lite on dev and held-out pairs, within 2× its memory."),
        ("No-go:", "trails Lite on dev: stop, and report why.")], size=15)
    B._add_card(sl, 6.9, A.TOP + 0.05, 6.0, 6.1, line=C.C_ACC("Final"))
    A.text(sl, 7.1, A.TOP + 0.15, 5.6, 0.45, "What each pilot must show", size=16, bold=True, color=C.C_ACC("Final"))
    A.bullets(sl, 7.1, A.TOP + 0.7, 5.6, 5.3, [
        ("DoA-Swin:", "gains in the lowest SNR bins, the talk's claim."),
        ("", f"Check: the bench's SNR bins, {I.SNR_BINS} from the drawn range."),
        ("DoA-Caps:", "gains on the multipath cells, where routing should help."),
        ("", "Check: coupling entropy falls as training runs; waveforms correlate."),
        ("Both:", "the same verification as every bench row:"),
        ("", "reference check, self-verify, the GUI check before any commit.")], size=14)
    A.notes(sl, "Dev seeds: +500000; held-out: +900000 (Lite's protocol). Go/no-go and the 2x memory cap are proposals "
                "for the user to confirm.")


# ---- Task 67 (2026-12-17): the pilot designs in the DoA Explorer. Screenshots: deck/explorer/shots.py (views
# cand_pilots, alg_pilot); numbers: the Explorer's candidates.json and explorer_check.json (deck/explorer/deck_data.py)
N_EXPLORER = 2              # the Explorer slides between the verdict and the summary
X_CAND = REPO / "data/simulations/explorer/candidates.json"
X_PILOT = {"swin": SWIN, "swin_a": SWIN_A, "swin_b": SWIN_B0, "swin_c": SWIN_C, "caps": CAPS}   # Explorer key -> row
X_ROUNDS = ("J9", "J9b", "J9c")    # Task 67's gui-check rounds in explorer_check.json


def s_explorer_rank():
    """The Estimator tab's Candidates card with the pilot designs ranked with the bench (the toggle ticked)."""
    cand = json.loads(X_CAND.read_text(encoding="utf-8"))["algs"]
    assert set(X_PILOT) <= set(cand), sorted(set(X_PILOT) - set(cand))
    n_all = len(cand)                  # the Explorer's bench algorithms and the pilot designs
    n_bench, rivals = n_all - len(X_PILOT), n_all - 1
    order = sorted(cand, key=lambda k: (cand[k]["lost_all"] - cand[k]["won_all"], cand[k]["pair"][0]))
    rk = lambda k: order.index(k) + 1
    best = min(X_PILOT, key=rk)
    sl = A.slide("Explorer — the pilot designs next to the bench", "Final",
                 f"The Estimator tab's Candidates card: all {n_all} ranked together")
    w, h = B._x_shot(sl, "cand_pilots", 0.4, 1.2, w=7.4, h=6.0, marks=["#c-rankall", f"#cand tr[data-k={best}]"])
    x = 0.4 + w + 0.3
    A.bullets(sl, x, 1.2, B.SLIDE_W - 0.4 - x, 5.9, [
        f"The {len(X_PILOT)} pilot designs join the Explorer's {n_bench} bench algorithms.",
        f"① Ticked: all {n_all} ranked together. Unticked: the bench's own ranking.",
        "Unticked, the pilot designs read \"unranked\", listed after the bench rows.",
        f"② {SHORT[X_PILOT[best]]}: {cand[best]['won_all']} cells won, {cand[best]['lost_all']} lost, "
        f"against {rivals} rivals.",
        f"Ranks of {n_all}, by won minus lost: " + ", ".join(f"{SHORT[X_PILOT[k]]} {rk(k)}"
                                                     for k in sorted(X_PILOT, key=rk)) + ".",
        "Their stored rows: this pilot's bench run, scenes 1–400 in every cell.",
    ], size=14)
    A.notes(sl, f"Screenshot: deck/explorer/shots.py view cand_pilots. Counts: {X_CAND.relative_to(REPO)} (won_all, "
                f"lost_all: the bench's paired bootstrap, seed 0, in all 15 cells). The Explorer's {n_bench} bench rows hold "
                "ML-AP, not raw MFOCUSS, so its counts differ from this deck's ranking table; the pilot ranks agree.")
    return sl


def s_explorer_tab():
    """A pilot design's own tab: its block diagram and one block's demo, drawn with the trained network."""
    from explorer.shots import PILOT_TAB, PILOT_BLK
    algs = json.loads(B._X_BLOCKS.read_text(encoding="utf-8"))["algorithms"]
    chk = B._x_json(B._X_CHK)
    ex = B._x_json(B._X_FIGS)["meta"]["pair"]
    rounds = {r["judge"]: r for r in chk["gui_check"]["rounds"]}
    a = algs[PILOT_TAB]
    nb = sum(len(algs[k]["blocks"]) for k in X_PILOT)
    sl = A.slide("Explorer — each pilot design as clickable blocks", "Final",
                 "The Blocks button of a candidate row opens the design's own tab")
    w, h = B._x_shot(sl, "alg_pilot", 0.4, 1.2, h=6.0, marks=[".diagram", ".demo"])
    x = 0.4 + w + 0.4
    A.bullets(sl, x, 1.2, B.SLIDE_W - 0.4 - x, 5.9, [
        f"{len(X_PILOT)} tabs, {nb} blocks: this deck's diagrams, blocks and pseudocode.",
        "① The block diagram: click any block.",
        "② Its demo: equations, a legend with this scene's values, and its figure.",
        "Figures drawn live, with the trained network of the scene's domain.",
        f"No scene chosen: this deck's example, {B._x_cell(ex['cell'])} scene {ex['seed']}.",
        f"Shown: {a['name']}, block {PILOT_BLK}, {a['blocks'][PILOT_BLK - 1]['title']}.",
        "gui-check: " + "; ".join(f"round {j[1:]} {rounds[j]['verdict']}" for j in X_ROUNDS)
        + f". Self-test {chk['selftest']['verdict']}.",
    ], size=14)
    A.notes(sl, "Screenshot: deck/explorer/shots.py view alg_pilot. Figures: deck/explorer/pilot_figs.py through "
                "debug.pilot_block_figs; blocks: deck/explorer/export_blocks.py from this deck's block functions. "
                f"Checks: {B._X_CHK.name} (deck/explorer/deck_data.py check).")
    return sl


def s_summary():
    sl = A.slide("Summary", "Final", "Two designs, one shared readout, a pilot on Lite's recipe")
    A.bullets(sl, A.LX, A.TOP + 0.15, 12.4, 6.0, [
        ("DoA-Swin:", f"windows along the angle axis of three spectra; {SW['params']['total']:,} weights, "
                      f"{RATIO[SWIN]:.2f}× Lite's time."),
        ("DoA-Caps:", f"Lite's encoder with capsules routed to the paths; {CP['params']['total']:,} weights, "
                      f"{RATIO[CAPS]:.2f}× Lite's time."),
        ("Shared:", "Lite's MAP readout: the likelihood polishes each network's angles."),
        ("Bench today:", f"{NAME(I.RANK[0])} ranks first; Lite was chosen for its memory."),
        ("Pilot:", f"DoA-Swin {VERDICT(SWIN_BEST)}, even with steps A to C; DoA-Caps {VERDICT(CAPS)}."),
        ("Bench, all added:", f"Caps ranks {rank_txt_all(CAPS)}; Swin C {rank_txt_all(SWIN_C)}, Swin B "
                              f"{rank_txt_all(SWIN_B)}, Swin A {rank_txt_all(SWIN_A)}, Swin {rank_txt_all(SWIN)} of "
                              f"{len(ROWS_EXT)}."),
        ("Hint:", f"Caps ties Lite at its size and time, with no gain. {SHORT[SWIN_BEST]} closes {100 * CLOSED:.0f} % of "
                  "Swin's gap."),
        ("Open:", "why Caps' DataSim-trained network trails Lite's; " +
                  ("whether more global exchange closes Swin's rest." if LOC_MET else
                   "Swin picking the pair jointly, as Lite's decoder does."))], size=17)
    A.notes(sl, "Every number on this slide is read from swincaps_data and build_impl_deck at build time.")


# ---------------------------------------------------------------- build
def main():
    figures()
    algs = [("S", swin_alg()), ("C", caps_alg())]
    B.prs = Presentation()
    B.prs.slide_width, B.prs.slide_height = Inches(B.SLIDE_W), Inches(B.SLIDE_H)
    s_title()
    s_agenda(*[len(a["blocks"]) + 2 for _, a in algs])
    s_sources(); s_fit()
    for no, alg in algs:
        A.diagram_slide(no, alg)
        for i in range(len(alg["blocks"])):
            A.block_slide(no, alg, i)
        A.pseudo_slides(no, alg)
        print(f"section {no} {alg['name']}: {len(alg['blocks'])} blocks", flush=True)
    s_cmp_props(); s_cmp_bench(); s_tradeoffs(); s_pilot()
    s_pilot_train(); s_pilot_swin_fix(); s_pilot_caps_ablation()
    s_pilot_why(); s_pilot_step_a(); s_pilot_step_b_in(); s_pilot_step_b()
    s_pilot_c_where(); s_pilot_c_diagram(); s_pilot_step_c_start(); s_pilot_step_c_tok(); s_pilot_c_pseudo(); s_pilot_step_c(); s_pilot_choice()
    s_pilot_cells("dev"); s_pilot_cells("held"); s_pilot_claims(); s_pilot_verdict(); s_explorer_rank(); s_explorer_tab(); s_summary()
    n_sec = sum(len(a["blocks"]) + 2 for _, a in algs)
    assert len(B.prs.slides) == N_PILOT_LAST + N_EXPLORER + 1 + n_sec, (len(B.prs.slides), N_PILOT_LAST + N_EXPLORER + 1 + n_sec)
    lock = OUT.parent / f"~${OUT.name}"
    out = FIGD / "preview.pptx" if lock.exists() else OUT
    pptx_runs.run_level_fonts(B.prs)   # every viewer: paragraph defaults onto the runs
    B.prs.save(out)
    print(f"SAVED {out} ({len(B.prs.slides)} slides)")
    for s in A.SCALE_LOG:
        print("LAYOUT", s)


if __name__ == "__main__":
    main()
