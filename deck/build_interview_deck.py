"""The interview study deck (2026-12-11).

The user (2026-12-11, typos fixed): "Create a designated efficient presentation for studying to a job interview in a
way that it will cover all the details I need to know when I present this problem and suggested solutions and the
trade offs and why I chose the chosen algo and the block diagrams that I will draw and the purpose of each block
diagram and all the required equation derivation in latex." The design was approved the same day with its defaults:
a 15-minute talk plus a whiteboard; generic names outside Part C (no internal code or data-set names on the slides
shown to an interviewer); DoAFormer-Lite, DU-MFOCUSS, MUSIC and the ML refinement in full, the others as cards.

Parts: A the talk, B the whiteboard kit, C five algorithms block by block (build_algo_deck's own slides),
D derivations, E trade-offs, F questions and answers, G cheat sheet. Every number is read at build time from the
bench files: build_impl_deck's ranking (eval_150.json and its traces), top3_holdout.json, net_cost.json,
du_params.json, the explorer's timing.json and the Lite checkpoint. Equations, arrow labels and legends are LaTeX
(matplotlib usetex) through build_algo_deck's renderer; every slide that shows a symbol carries its legend.

Two variants (the user, 2026-12-12: "We need two versions as well: sanitized and full"). Full is this deck as
designed: internal names in Part C, the talk script and code references in the notes. Sanitized has the same slides
and numbers with every string passed through deck/sanitize.py (internal names, carrier, metres, paths), no notes, and
plots redrawn with sanitized text; a leak check over slide text, tables, notes, equation sources, plot text and file
properties stops the build on any hit.

    python deck/build_interview_deck.py [full|san]   -> G:/My Drive/DOA_AI/DOA_AI_Interview_{Full,Sanitized}.pptx
    (no argument: both, one process each; Sanitized needs python deck/sanitize.py figs after any plot change)
"""
import sys, json, datetime
from pathlib import Path
REPO = Path(r"C:/GitHub/DUNCS")
for _p in (str(REPO), str(REPO / "deck")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
VARIANTS = {"full": "Full", "san": "Sanitized"}
VARIANT = sys.argv[1] if len(sys.argv) > 1 else None        # None: build both, one process each
assert VARIANT in (None, *VARIANTS), f"variant: {' | '.join(VARIANTS)}"
SAN = VARIANT == "san"
sys.argv = sys.argv[:1]                                     # eval_150 parses the command line when imported
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import build_algo_deck as A          # LaTeX renderer, legends, symbol table, the block-by-block sections
import build_impl_deck as I          # the bench ranking, head-to-heads, held-out verdicts, network sizes
import build_compact_deck as C
import build_deck as B
import pptx_runs
import doa_scenes as S
import sanitize as Z                 # the sanitized variant's replacements, leak check and redrawn plots

OUT = Path(rf"G:/My Drive/DOA_AI/DOA_AI_Interview_{VARIANTS.get(VARIANT, 'Full')}.pptx")
FIGD = REPO / "data/simulations/Plots/interview" / ("san" if SAN else "")
FIGD.mkdir(parents=True, exist_ok=True)
TIMING = json.loads((REPO / "data/simulations/explorer/timing.json").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- layout [in] and type sizes [pt]
STEP_PT = 16                     # derivation steps
EQ_PT = 20                       # a talk slide's equations
ARROW_PT = 13                    # arrow labels in the whiteboard diagrams
LEG_MEANING_CM = 4.6             # legend meaning column on the narrow layouts
LX, LW = 0.4, 7.75               # derivation slides: steps (left)
RX, RW = 8.4, 4.55               # ... and talk track + legend (right)
TOP, BOTTOM = 1.12, 7.38
NAV = (11.95, 0.13, 1.2, 0.36)   # the "Agenda" link in the title bar
CARD_W, CARD_H = 6.15, 2.0       # question cards
FORBIDDEN = ("Hof", "DataSim", "Mitvah")   # internal names: Part C only (the approved default)

# ---------------------------------------------------------------- names shown outside Part C
GENERIC = [("MFOCUSS (Hof raw)", "MFOCUSS (legacy, raw)"), ("Hof's", "the legacy"), ("Hof", "legacy"),
           ("DataSim", "high-fidelity sim")]


def gen(s):
    for a, b in GENERIC:
        s = s.replace(a, b)
    return s


NAME = lambda m: gen(C.shown(m))

# ---------------------------------------------------------------- facts read from the code and the results
SC, CO, PAIRS = C.SCEN, C.COLS, C.PAIRS
LITE, DFM, DU, BASE, RAW = I.LITE, I.DFM, I.DU, I.BASE, I.RAW_MF
ML_BS, ML_2D, MUSIC_ROW, SSN, IAA = I.ML_BS, I.ML_2D, "MUSIC (classical)", "SubspaceNet-MUSIC", "IAA"
MFT = "MFOCUSS tuned"
pair, single = I.mean_pair, I.mean_single
N_EL, T_SN = I.N_EL, I.T_SNAP
WL, SP, AP = I.WAVELEN, S.ELEMENT_SPACING_M, I.APERTURE
RAY = float(np.rad2deg(WL / AP))
SNR_LO, SNR_HI = S.SNR_DB_RANGE
RHO = S.RHO_PARTIAL
GAP_LO, SEP_HI = min(I.GAPS), S.SEP_MAX_DEG
CONE = I.DOA_HI
GC = S.GOSPA_C_DEG
NSC = C.META["N"]
NCELL = len(SC) * len(CO)
ARR_DB = 10 * np.log10(N_EL)                   # array SNR minus per-element SNR, for N equal elements
GRID = I.GRID_STEP
N_GRID = int(round(2 * CONE / GRID)) + 1       # one-source search points within the cone
N_PAIRS2D = N_GRID * (N_GRID - 1) // 2
TKEY = {ML_BS: "ml", ML_2D: "ml2d", MUSIC_ROW: "music", BASE: "mfocuss", MFT: "mft", IAA: "iaa", DU: "du", SSN: "ssn",
        DFM: "dfm", LITE: "lite"}
ms = lambda m, k="pair": 1e3 * TIMING[TKEY[m]][k]          # explorer parity run: seconds per scene -> ms
W_SSN = I.COST["params"][SSN]
WEIGHTS = {LITE: I.N_LEARNED, DFM: I.DF_PARAMS, SSN: W_SSN, DU: I.DU_PARAMS}
kb = lambda n: 4 * n / 1e3                                  # float32
NET_CPU = I.COST["cpu"]["ms_batch1"]["DoAFormer-Lite (network only)"]["reuse15"]
LITE_CPU = I.COST["cpu"]["ms_batch1"]["DoAFormer-Lite"]["reuse15"]          # same device as NET_CPU
BETA = {k: float(I._SD[f"map_{k}"].flatten()[0]) for k in ("beta_single", "beta_pair_inc", "beta_pair_coh", "kappa")}
N_BASIS = I.DUH_D["n_basis"]
N_REG = len(I.DUHofMFOCUSS.REGIMES)
assert N_BASIS * 2 * N_REG == I.DU_PARAMS, "DU's learned-number count no longer matches basis x shifts x regimes"
MAX_IT = I.HOF_D["max_iters"]
h2h = lambda a, b: I.H2H[(a, b)]                            # [beats, ties, trails] of 15 cells
hold = lambda a, b: [len(I.HOLD["verdicts"][f"{a} vs {b}"][w]) for w in ("beats", "ties", "trails")]
TRAIL_CELLS = [(s, c) for s in SC for c in CO if B._pair_word(s, c, LITE, DFM) == "trails"]
LOST_TO = {b: h2h(LITE, b)[2] for b in I.ROWS if b != LITE and h2h(LITE, b)[2]}
BOUND_1 = [I.bound("single", c) for c in CO]
mp_mean = lambda m: float(np.mean([C.g4(s, c, m) for s in ("multipath15", "multipath25") for c in CO]))
col_pair = lambda m, c: float(np.mean([C.g4(s, c, m) for s in PAIRS]))
p_map = lambda m: I.mean_pair_of(m, I.MAP_SLOT)          # two-source means: MAP [%], RMS of the detected [deg], MD [%]
p_rms = lambda m: I.mean_pair_of(m, I.RMS_SLOT)
p_md = lambda m: I.mean_pair_of(m, I.MD_SLOT)
N_PAIR_CELLS = len(PAIRS) * len(CO)
CLASSICAL = [ML_BS, ML_2D, MUSIC_ROW, BASE, IAA]
BEST_CL = min(CLASSICAL, key=pair)
CELL_TXT = lambda s, c: f"{C.SCEN_LAB[s]}, {c}"
W3 = None                                      # measured -3 dB beamwidth [deg], set by main()

# ---------------------------------------------------------------- symbols this deck adds (one meaning each, deck-wide)
# Four keys of build_algo_deck's table are given this deck's meaning: c, eta, ell (none of them appears in the four
# Part C sections, which _check_symbols asserts) and new keys for the rest.
NEW_SYM = {
    "al": (r"\boldsymbol\alpha_t", r"source waveforms at snapshot $t$, $M\times1$", "--"),
    "epsv": (r"\boldsymbol\varepsilon_t", r"noise at snapshot $t$, white, $N\times1$", "--"),
    "eta": (r"\eta", "noise power per element", "power"),
    "Rtrue": (r"\mathbf R", r"true covariance $\mathbb E[\mathbf x_t\mathbf x_t^H]$", "--"),
    "Ra": (r"\mathbf R_\alpha", r"source covariance $\mathbb E[\boldsymbol\alpha_t\boldsymbol\alpha_t^H]$", "--"),
    "Id": (r"\mathbf I", "identity matrix", "--"),
    "Ex": (r"\mathbb E", "expectation", "--"),
    "Lw": (r"\Lambda", "carrier wavelength", "m"),
    "Dl": (r"\Delta", "element spacing", "m"),
    "L": ("L", r"aperture $(N-1)\Delta$", "m"),
    "phi": (r"\phi(\theta)", "phase step between neighbouring elements", "rad"),
    "nel": ("n", r"element index $1,\dots,N$ (a token index in Lite's tokens)", "--"),
    "an": (r"a_n(\theta)", r"element $n$ of $\mathbf a(\theta)$ for an ideal line array", "--"),
    "j": ("j", r"imaginary unit, $j^2=-1$", "--"),
    "pic": (r"\pi", r"the constant $3.14159\ldots$", "--"),
    "thR": (r"\theta_{\mathrm{Ray}}", "Rayleigh resolution: about one beamwidth", "rad"),
    "E12": (r"\mathcal E_1,\,\mathcal E_2", "powers of the two sources", "power"),
    "psi": (r"\psi", "phase between the two paths", "rad"),
    "ell": (r"\ell", r"log-likelihood of $\mathbf X$ (as a function of $\boldsymbol\theta$ once concentrated)", "--"),
    "Apinv": (r"\mathbf A^{+}", r"pseudo-inverse $(\mathbf A^H\mathbf A)^{-1}\mathbf A^H$", "--"),
    "CN": (r"\mathcal{CN}", "circular complex Gaussian distribution", "--"),
    "Ngauss": (r"\mathcal N", "Gaussian distribution (real)", "--"),
    "Abar": (r"\mathbf A_{\bar m}", r"steering vectors of all angles but $m$", "--"),
    "PAm": (r"\mathbf P_{A_{\bar m}}", r"projector onto the columns of $\mathbf A_{\bar m}$", "--"),
    "zeta": (r"\boldsymbol\zeta", r"factor of a rank-1 source covariance, $\mathbf R_\alpha=\boldsymbol\zeta\boldsymbol\zeta^H$", "--"),
    "J": (r"\mathbf J", "Fisher information matrix", "--"),
    "Adot": (r"\dot{\mathbf A}", r"derivatives $[\partial\mathbf a/\partial\theta]$ at the true angles", r"1/rad"),
    "had": (r"\odot", "element-wise (Hadamard) product", "--"),
    "CRB": (r"\operatorname{CRB}(\theta_m)", r"Cram\'er--Rao bound on source $m$'s error variance", r"rad$^2$"),
    "Gam": (r"\boldsymbol\Gamma", r"$\operatorname{diag}(\gamma_g)$", "--"),
    "Bg": (r"\mathbf B_{g,:}", r"row $g$ of $\mathbf B$: atom $g$'s waveform", "--"),
    "lamp": (r"\lambda'", r"$\lambda_kp_k/2$: the ridge weight after differentiating", "--"),
    "Wqkv": (r"\mathbf W_Q,\mathbf W_K,\mathbf W_V", "query, key and value projections of one head", "--"),
    "dh": (r"d_h", r"width of one attention head, $d/4$", "--"),
    "rm": (r"r_m", r"angle residual $\operatorname{sg}(\mu_m)-\theta^\ast_m$", "deg"),
    "sg": (r"\operatorname{sg}", "stop-gradient (detach)", "--"),
    "LNLL": (r"\mathcal L_{\mathrm{NLL}}", r"Gaussian negative log-likelihood that trains $\sigma_m$", "--"),
    "Lang": (r"\mathcal L_{\mathrm{angle}}", r"angle loss on $\mu_m$ (RMSPE, best source order)", "--"),
    "Lcnt": (r"\mathcal L_{\mathrm{count}}", r"source-count loss; that head is unused ($M$ is given)", "--"),
    "c": ("c", "GOSPA cut-off: an error counts at most $c$", "deg"),
    "Pi": (r"\Pi", "assignment of estimates to true sources", "--"),
    "Mhat": (r"\hat M", "number of angles returned", "--"),
    "calG": (r"\mathcal G_1,\,\mathcal G_2", "RMS GOSPA of the two compared methods over a cell's scenes", "deg"),
    "star": (r"(\cdot)^\star", "the same quantity on one bootstrap resample", "--"),
    "err": (r"\mathrm{err}_m", "angle error of source $m$ after one-to-one matching", "deg"),
    "calS": (r"\mathcal S", "all sources of a cell's scenes", "--"),
    "calD": (r"\mathcal D", "the detected sources: error within the cap and within half the pair's gap", "--"),
    "cmap": (r"c_{\mathrm{MAP}}", "MAP's error budget: an error at or above it scores 0", "deg"),
    "Pab": (r"P_{12},\,P_{11},\,P_{22}", r"entries of $\mathbf P$", "power"),
    "herm": (r"(\cdot)^H", "conjugate transpose", "--"),
    "transp": (r"(\cdot)^T", "transpose (not the snapshot count)", "--"),
    "vrho": (r"\varrho", r"true correlation of the two path waveforms (%g in multipath scenes)" % RHO, "--"),
}
A.SYM.update(NEW_SYM)
PART_C = [("C1", "lite"), ("C2", "du"), ("C3", "music"), ("C4", "ref"), ("C5", "mft")]
OVERRIDDEN = ("c", "eta", "ell")

# ---------------------------------------------------------------- slide registry and links
ANCH = {}                        # key -> slide
DEEP = None                      # the Full deck's deep dives (interview_deep), set by main
LINKS = []                       # (shape, key): resolved once every slide exists
PART_OF = []                     # (slide index, part letter) for the name scan


def link(sl, x, y, w, h, text, key, col, size=11, fill=None, bold=False):
    sh = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill or B.COL_CARD_BG
    sh.line.color.rgb = col; sh.line.width = Pt(1.5); sh.shadow.inherit = False
    tf = sh.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06); tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.alignment = PP_ALIGN.CENTER
        p.font.size = Pt(size); p.font.color.rgb = B.COL_TEXT; p.font.bold = bold and i == 0
    LINKS.append((sh, key))
    return sh


def new(title, theme, sub=None, part=None, key=None):
    sl = A.slide(title, theme, sub)
    link(sl, *NAV, "◀ Agenda", "agenda", C.C_ACC(theme), size=11)
    if key:
        ANCH[key] = sl
    PART_OF.append((len(B.prs.slides), part))
    return sl


def eq_lines(sl, lines, x, y, w, pt=STEP_PT, gap=0.13, what="equation"):
    for s in lines:
        _, h = A.place(sl, A.tex_png(s, pt), x, y, w, what=what)
        y += h + gap
    return y


def legend_in(sl, keys, regions, meaning_cm=LEG_MEANING_CM):
    """The legend's rows over the free regions [(x, y, w, h)]: one region or split over two, largest scale wins.
    In the Full deck a legend that would shrink below MIN_SCALE continues on the next slide (interview_deep.spill)."""
    regions = [r for r in regions if r[3] >= A.LEG_MIN_REGION]

    def fit(ks, regions=regions):
        tries = [[r] for r in regions] + ([regions[:2]] if len(regions) >= 2 else [])
        best = (0.0, [])
        for regs in tries:
            for mc in (DEEP.meaning_widths(regs, meaning_cm) if DEEP else (meaning_cm,)):
                s, parts = A.legend_split(ks, {}, regs, meaning_cm=mc, ex_col=False)
                if s > best[0] + 1e-9:
                    best = (s, parts)
        return best
    best = fit(keys)
    if DEEP and best[1] and best[0] < A.MIN_SCALE:
        return DEEP.spill(sl, keys, {}, lambda ks: fit(ks, DEEP.short(regions)), best[0], meaning_cm=meaning_cm,
                          ex_col=False)
    if not best[1]:
        A.SCALE_LOG.append(f"slide {len(B.prs.slides)}: legend has no room ({len(keys)} rows)")
        return
    if best[0] < A.MIN_SCALE:
        A.SCALE_LOG.append(f"slide {len(B.prs.slides)}: legend scaled to {best[0]:.2f}")
    A.place_legend(sl, best[1])


def tex_label(sl, s, cx, y, maxw, pt=ARROW_PT):
    """A LaTeX label centred on cx."""
    png = A.tex_png(s, pt)
    w, _ = A.tex_size(png)
    w = min(w, maxw)
    A.place(sl, png, cx - w / 2, y, maxw, what="label")


def chain(sl, labels, arrows, col, y=1.35, h=1.0, x0=0.45, x1=12.9, gap=0.55, size=13, arrow_y=None):
    """Boxes left to right joined by arrows; arrows[i] (LaTeX or None) labels the arrow after box i."""
    n = len(labels)
    bw = (x1 - x0 - gap * (n - 1)) / n
    for i, lab in enumerate(labels):
        bx = x0 + i * (bw + gap)
        B._box(sl, bx, y, bw, h, lab, col, size=size, bold=True)
        if i < n - 1:
            B._arrow(sl, bx + bw + 0.02, y + h / 2, bx + bw + gap - 0.02, y + h / 2, col)
            if arrows and arrows[i]:
                tex_label(sl, arrows[i], bx + bw + gap / 2, (arrow_y or y + h + 0.06), bw + gap)
    return [(x0 + i * (bw + gap), bw) for i in range(n)]


def heat_table(sl, x, y, w, rows, col_w, heat_cols, size=12, head_fill=None, row_h=None):
    t = C.table(sl, x, y, w, rows, col_w, size=size, head_fill=head_fill)
    for j, low_good, digits in heat_cols:
        cells, vals = [], []
        for i in range(1, len(rows)):
            try:
                vals.append(float(str(rows[i][j]).split()[0].replace("°", "").replace(",", "")))
                cells.append((i, j))
            except ValueError:
                pass
        if cells:
            I.heat(t, cells, vals, low_good=low_good, digits=digits)
    if row_h:
        for i in range(len(rows)):
            t.rows[i].height = Inches(row_h)
    return t


# ---------------------------------------------------------------- figures (run on the code and stored results)
def fig_beam():
    """The measured array's beam towards broadside: |a(0)^H a(θ)|² normalised, with two example pairs marked."""
    import eval_150 as E
    th = np.round(np.arange(-85.0, 85.0 + 1e-9, 0.1), 1)
    a0 = E.steer(0.0)
    Am = np.stack([E.steer(t) for t in th], 1)
    b = np.abs(a0.conj() @ Am) ** 2 / (np.linalg.norm(a0) ** 2 * np.sum(np.abs(Am) ** 2, 0))
    bdb = 10 * np.log10(np.maximum(b, 1e-12))
    i0 = int(np.argmin(np.abs(th)))
    lo = i0
    while lo > 0 and bdb[lo] > -3:
        lo -= 1
    hi = i0
    while hi < len(th) - 1 and bdb[hi] > -3:
        hi += 1
    w3 = float(th[hi] - th[lo])
    with plt.rc_context({"text.usetex": False}):
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        ax.plot(th, bdb, color="#1F4E79", lw=1.8, marker="o", markevery=100, ms=5, label="beam steered to 0°")
        for (g, colr, mk) in ((GAP_LO, "#C0392B", "v"), (SEP_HI, "#7D3C98", "^")):
            for t in (-g / 2, g / 2):
                ax.axvline(t, color=colr, ls="--", lw=1.1)
            ax.plot([-g / 2, g / 2], [-0.6, -0.6], color=colr, marker=mk, ms=7, lw=0,
                    label=f"a pair {g:g}° apart")
        ax.axhline(-3, color="#888888", lw=0.9, ls=":")
        ax.text(th[hi] + 2, -3.6, f"−3 dB width {w3:.0f}°", fontsize=9, color="#555555")
        ax.set_xlim(-85, 85); ax.set_ylim(-15, 1)
        ax.set_xlabel("azimuth [deg]"); ax.set_ylabel("beam power [dB]")
        ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc="lower center", frameon=False, ncol=3)
        fig.tight_layout()
        out = FIGD / "beam.png"
        fig.savefig(out, dpi=200); plt.close(fig)
    return out, w3


COST_YTICKS = [3, 4, 5, 6, 8, 10, 12]          # the run-time panel's GOSPA ticks [deg] (log axis)
LABEL_AT = {ML_BS: (8, 0, "left"), MUSIC_ROW: (0, 11, "center"), LITE: (-9, 0, "right"), DFM: (9, -3, "left"),
            SSN: (-9, -9, "right"), BASE: (0, 11, "center"), DU: (0, -12, "center"), ML_2D: (0, 11, "center"),
            IAA: (-6, -12, "right")}           # label offsets [pt] in the run-time panel: the 4.1-4.4 deg cluster


def fig_cost():
    """Accuracy against cost: pair GOSPA vs time per scene (all deployed rows) and vs learned memory (the four learned)."""
    rows = [m for m in C.DEPLOYED]
    tx = {m: ms(m) for m in rows}
    gy = {m: pair(m) for m in rows}
    order = sorted(rows, key=lambda m: tx[m])
    front, best = [], np.inf
    for m in order:
        if gy[m] < best:
            front.append(m); best = gy[m]
    with plt.rc_context({"text.usetex": False}):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 4.4))
        for m in rows:
            C.mk(a1, [tx[m]], [gy[m]], m, ls="none")
            dx, dy, ha = LABEL_AT.get(m, (6, 4, "left"))
            a1.annotate(NAME(m), (tx[m], gy[m]), textcoords="offset points", xytext=(dx, dy), fontsize=8, ha=ha,
                        va="center")
        fl, = a1.plot([tx[m] for m in front], [gy[m] for m in front], color="#999999", lw=1, ls="--", zorder=0,
                      label="Pareto front")
        a1.set_xscale("log"); a1.set_yscale("log")
        a1.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(COST_YTICKS))
        a1.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        a1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a1.set_xlabel("time per two-source scene [ms], one at a time"); a1.set_ylabel("two-source GOSPA [deg], mean of 12 cells")
        a1.set_title(f"Accuracy vs run time (all {len(rows)})", fontsize=10.5)
        a1.grid(alpha=0.3, which="both"); a1.legend(handles=[fl], fontsize=8, frameon=False, loc="upper right")
        for m in (DU, SSN, LITE, DFM):
            C.mk(a2, [kb(WEIGHTS[m])], [gy[m]], m, ls="none")
            ha = "left" if m == DU else "right"
            a2.annotate(f"{NAME(m)}\n{WEIGHTS[m]:,} weights", (kb(WEIGHTS[m]), gy[m]), textcoords="offset points",
                        xytext=(8 if ha == "left" else -8, 0), fontsize=8, ha=ha, va="center")
        hl = a2.axhline(gy[BEST_CL], color="#999999", ls=":", lw=1.2, label=f"best classical: {NAME(BEST_CL)}")
        a2.set_xscale("log")
        a2.set_xlabel("learned memory [kB], float32"); a2.set_ylabel("two-source GOSPA [deg]")
        a2.set_title("Accuracy vs memory (learned methods)", fontsize=10.5)
        a2.grid(alpha=0.3, which="both"); a2.legend(handles=[hl], fontsize=8, frameon=False, loc="center right")
        a2.set_xlim(0.02, 5e3)
        fig.tight_layout()
        out = FIGD / "cost.png"
        fig.savefig(out, dpi=200); plt.close(fig)
    (FIGD / "cost.json").write_text(json.dumps({"ms_pair": tx, "pair_gospa": gy, "front": front,
                                                "weights": WEIGHTS}, indent=1), encoding="utf-8")
    return out, front


# ================================================================ title and agenda
def s_title():
    sl = B.prs.slides.add_slide(B.prs.slide_layouts[6])
    PART_OF.append((len(B.prs.slides), "title"))
    A.text(sl, 0.8, 2.0, 11.7, 1.0, "DoA estimation on a small array", size=38, bold=True, color=B.THEMES["Overview"][0])
    A.text(sl, 0.8, 3.1, 11.7, 0.6, "Interview prep: the problem, the options, the trade-offs, the choice", size=20,
           color=A.COL_SUB)
    A.text(sl, 0.8, 4.0, 11.7, 1.2, "Part A is the talk. Parts B–G are for study.\n"
           f"Every number is read from the bench files at build time ({datetime.date.today():%d %b %Y})."
           + ("" if SAN else "\nFull version: internal names and code references; the talk script is in the notes."
              "\nDeep dives: every equation in steps, with sizes, purposes and real-run plots."),
           size=14, color=A.COL_SUB)
    A.notes(sl, "Built by deck/build_interview_deck.py. Part C reuses deck/build_algo_deck.py's slides.")


PARTS = [("A", "The 15-minute talk", "The slides you present" + ("" if SAN else ", with a spoken script in the notes"),
          "Overview"),
         ("B", "Whiteboard kit", "Six diagrams to draw: purpose, order, what to say", "Background"),
         ("C", "Algorithms, block by block", "Lite, DU-MFOCUSS, MUSIC, ML refinement, MFOCUSS tuned: plots, LaTeX, pseudocode",
          "SubspaceNet"),
         ("D", "Derivations", "Twelve derivations, step by step, each with a trap question", "DUNCS"),
         ("E", "Trade-offs and the choice", "Decision table, why not the others, what I dropped, a hard scene", "Results"),
         ("F", "Questions and answers", "Likely questions with short answers", "Final"),
         ("G", "Cheat sheet", "Numbers to memorise; ten things to remember", "Code")]


def s_agenda():
    sl = A.slide("Agenda: how to use this deck", "Overview", "Click a part to jump to it; every slide links back here")
    ANCH["agenda"] = sl
    PART_OF.append((len(B.prs.slides), "agenda"))
    for k, (p, name, what, theme) in enumerate(PARTS):
        y = 1.2 + k * 0.84
        if p == "F":
            what = f"{sum(len(c) for _, c in qa_cards())} likely questions with short answers"
        link(sl, 0.5, y, 4.2, 0.68, f"{p}.  {name}", p, C.C_ACC(theme), size=15, bold=True)
        A.text(sl, 4.9, y + 0.12, 4.3, 0.6, what, size=13, color=A.COL_SUB)
    A.bullets(sl, 9.4, 1.2, 3.6, 6.0, [
        ("Week before:", "read D, then drill F aloud."),
        ("Draw:", "each B diagram from memory, timed: 60 s each."),
        ("Day before:", "G, then A aloud twice with a timer."),
        ("In the room:", "start with B1, then talk through A.")]
        + ([] if SAN else [("Names:", "A, B, D–G use generic names. C keeps internal names: study only.")]), size=14)
    A.notes(sl, "Part C's slides come from the block-by-block deck unchanged, so they name internal code and data sets.")


# ================================================================ Part A: the talk
def a_pitch():
    sl = new("A1. The pitch, in one minute", "Overview", "Say this first; every later slide backs one line",
             part="A", key="A")
    rel = h2h(LITE, DFM)
    rb = h2h(LITE, RAW)
    A.bullets(sl, 0.6, 1.25, 12.1, 5.9, [
        ("Task:", f"find 1–2 source directions from {T_SN} snapshots of a {N_EL}-element array."),
        ("Hard:", f"every pair is closer than the {W3:.0f}° beam. Multipath pairs share one waveform."),
        ("Approach:", f"{I.N_ALG} algorithms, classical to neural, on one {NCELL * NSC:,}-scene bench."),
        ("Choice:", f"DoAFormer-Lite: a {I.N_LEARNED:,}-weight transformer, then a likelihood search."),
        ("Result:", f"it ties the most accurate model in {rel[1]} of {NCELL} cells. It has "
                    f"{I.DF_PARAMS / I.N_LEARNED:.0f}× fewer weights."),
        ("Versus the legacy baseline:", f"better in {rb[0]} of {NCELL} cells. Two-source error "
                                        f"{pair(RAW):.2f}° → {pair(LITE):.2f}°."),
        ("Method:", "paired statistics, held-out seeds, and exact ports of the reference code.")], size=19)
    A.notes(sl, "Script (60 s): I estimate the directions of one or two radio sources with a five-element array and "
                "eight snapshots. The array is small, so two sources usually sit inside one beam, and multipath makes "
                "them coherent. I compared classical, unfolded and neural estimators on one bench. I chose a small "
                "transformer that proposes angles with uncertainties, then a likelihood search polishes them. "
                f"It ties the most accurate model in {rel[1]} of {NCELL} cells with "
                f"{I.DF_PARAMS / I.N_LEARNED:.0f} times fewer weights. Sources: build_impl_deck ranking (eval_150.json).")


def a_problem():
    sl = new("A2. The problem", "Overview", "Direction of arrival from a short burst on a small array", part="A")
    acc = C.C_ACC("Background")
    for k in range(N_EL):
        B._box(sl, 1.0 + k * 1.05, 5.3, 0.55, 0.45, f"{k + 1}", acc, size=11, bold=True)
    A.text(sl, 0.7, 5.85, 5.8, 0.4, f"{N_EL} elements, {SP:.2f} m apart: {SP / WL:.2f} wavelengths", size=12,
           color=A.COL_SUB, align=PP_ALIGN.CENTER)
    B._arrow(sl, 0.6, 1.7, 2.4, 5.1, B.COL_OK); A.text(sl, 0.2, 1.3, 2.2, 0.4, "source 1", size=13, color=B.COL_OK, bold=True)
    B._arrow(sl, 6.2, 1.6, 4.4, 5.1, B.COL_WARN); A.text(sl, 5.3, 1.2, 2.2, 0.4, "source 2", size=13, color=B.COL_WARN, bold=True)
    A.text(sl, 2.2, 3.3, 3.0, 0.5, "estimate both angles", size=15, bold=True, align=PP_ALIGN.CENTER)
    A.bullets(sl, 7.2, 1.25, 5.8, 6.0, [
        ("Carrier:", f"150 MHz, wavelength {WL:.2f} m. Aperture {AP:.2f} m = {AP / WL:.2f} wavelengths."),
        ("Data:", f"{T_SN} snapshots per scene; SNR {SNR_LO:g}–{SNR_HI:g} dB per element."),
        ("Sources:", f"one or two, drawn within ±{I.ANG_HI:g}°, searched within ±{CONE:g}°. The count is given."),
        ("Pairs:", f"{GAP_LO:g}–{SEP_HI:g}° apart. Reuse: independent; multipath: correlation {RHO:g}."),
        ("Steering:", "a measured table per angle, not a formula."),
        ("Sim scenes:", "add weak unmodelled reflections to every source."),
        ("Goal:", "lowest angle error; small enough to implement.")], size=15)
    A.notes(sl, "Script: the array is short compared with the wavelength. That sets everything that follows. "
                "Say the numbers once: 5 elements, 8 snapshots, pairs 15 to 40 degrees apart. Source: doa_scenes "
                "constants and the subspaceNet.yaml config, read by build_impl_deck.")


def a_hard(beam_png, w3):
    sl = new("A3. Why it is hard", "Overview", "Four reasons; the beam plot shows the first", part="A")
    acc = C.C_ACC("Overview")
    cards = [("Resolution", f"Beam: {W3:.0f}° at −3 dB; Rayleigh limit ≈ {RAY:.0f}°. Every pair "
                            f"({GAP_LO:g}–{SEP_HI:g}°) sits inside one beam."),
             ("Coherence", f"Multipath paths share one waveform (correlation {RHO:g}). The second signal "
                           "direction nearly vanishes."),
             ("Few snapshots", f"{T_SN} snapshots on {N_EL} elements: the covariance estimate is noisy."),
             ("Model gaps", "Measured steering and unmodelled echoes. Trained models must transfer across data.")]
    for k, (h, t) in enumerate(cards):
        x, y = 0.4 + (k % 2) * 3.2, 1.2 + (k // 2) * 2.75
        B._add_card(sl, x, y, 3.0, 2.55, line=acc)
        A.text(sl, x + 0.12, y + 0.08, 2.76, 0.45, h, size=16, bold=True, color=acc)
        A.text(sl, x + 0.12, y + 0.6, 2.76, 1.9, t, size=13)
    sl.shapes.add_picture(str(beam_png), Inches(6.75), Inches(1.2), Inches(6.2))
    A.text(sl, 6.75, 4.95, 6.2, 1.2, f"The measured array's beam towards 0°: −3 dB width {w3:.0f}°. "
           f"A {GAP_LO:g}° and a {SEP_HI:g}° pair both fall inside it. Resolution must come from the model.",
           size=13, color=A.COL_SUB)
    A.notes(sl, f"Plot: deck/build_interview_deck.fig_beam on eval_150.steer (the bench's measured steering). "
                f"Rayleigh estimate wavelength/aperture = {WL:.2f}/{AP:.2f} rad = {RAY:.1f} deg. Script: name the four "
                "reasons, then point at the plot: both pairs are inside one beam.")


def a_model():
    sl = new("A4. The signal model", "Overview", "Every method sees the same snapshot matrix and is told the count",
             part="A")
    y = eq_lines(sl, [r"$\mathbf x_t=\mathbf A(\boldsymbol\theta)\,\boldsymbol\alpha_t+\boldsymbol\varepsilon_t,\qquad t=1,\dots,T$",
                      r"$\mathbf A(\boldsymbol\theta)=[\,\mathbf a(\theta_1)\ \cdots\ \mathbf a(\theta_M)\,]$",
                      r"$\mathbf R=\mathbf A\mathbf R_\alpha\mathbf A^H+\eta\,\mathbf I,\qquad"
                      r"\displaystyle\hat{\mathbf R}=\frac1T\sum_{t=1}^{T}\mathbf x_t\mathbf x_t^H$"],
                 0.5, 1.25, 7.4, pt=EQ_PT, gap=0.3)
    items = [("Unknown:", "the angles. Nuisance: the waveforms and the noise power."),
             ("Steering:", "read from the measured table, not computed."),
             ("Coherent pair:", f"the source covariance is nearly rank 1 (correlation {RHO:g})."),
             ("Output:", "exactly as many angles as sources.")]
    A.bullets(sl, 0.5, y + 0.2, 7.4, BOTTOM - y - 0.2, items, size=15)
    legend_in(sl, ["xt", "A", "thv", "al", "epsv", "a", "theta", "M", "T", "N", "Rtrue", "Ra", "eta", "Id", "R", "herm"],
              [(8.2, 1.2, 4.8, 6.1)])
    A.notes(sl, "Script: write x = A alpha + noise on the board. Point out that A comes from a table. "
                "Derivation D1 has the full story.")


def a_families():
    sl = new("A5. The options: three families", "Overview", "One input, three ways to read angles out", part="A")
    acc = C.C_ACC("Overview")
    B._box(sl, 0.4, 3.0, 1.7, 1.2, f"snapshots\n{N_EL} × {T_SN}", B.COL_TEXT, size=13, bold=True)
    fam = [("Classical", "beamscan · MUSIC · MFOCUSS\nIAA · joint ML (2-D)", B.THEMES["Overview"][1], 1.2),
           ("Unfolded", "DU-MFOCUSS: MFOCUSS with\na learned λ, p schedule", B.THEMES["DUNCS"][1], 3.0),
           ("Neural", "SubspaceNet (covariance)\nDoAFormer, DoAFormer-Lite", B.THEMES["SubspaceNet"][1], 4.8)]
    for h, d, c, y in fam:
        B._arrow(sl, 2.15, 3.6, 2.85, y + 0.55, c)
        B._box(sl, 2.9, y, 3.7, 1.1, f"{h}\n{d}", c, size=12)
    reads = [("ML refinement\n(fit M angles)", B.THEMES["Overview"][1], 1.2),
             ("prior search\nnear DU's angles", B.THEMES["DUNCS"][1], 3.0),
             ("MUSIC + refine, or\nMAP search with σ", B.THEMES["SubspaceNet"][1], 4.8)]
    for t, c, y in reads:
        B._arrow(sl, 6.65, y + 0.55, 7.25, y + 0.55, c)
        B._box(sl, 7.3, y, 2.8, 1.1, t, c, size=12)
        B._arrow(sl, 10.15, y + 0.55, 10.75, 3.6, c)
    B._box(sl, 10.8, 3.0, 2.1, 1.2, "M angles", B.COL_TEXT, size=14, bold=True)
    A.bullets(sl, 0.5, 6.15, 7.2, 1.2, [
        "Every classical spectrum ends in the same ML refinement: close pairs share one lobe.",
        "σ is the network's own uncertainty per angle (Part C1)."], size=13)
    legend_in(sl, ["lam", "p", "M", "sig"], [(7.9, 5.95, 5.1, 1.43)], meaning_cm=5.6)
    A.notes(sl, "Script: three families. Classical needs no training. Unfolded keeps an algorithm and learns a few "
                "numbers. Neural learns the mapping. All end with a likelihood-based readout. λ and p are MFOCUSS's "
                "regularisation and diversity exponent (Part D7).")


def a_bench():
    sl = new("A6. How I compared them", "Overview",
             f"One bench: {NCELL} cells × {NSC} scenes, the same scenes for every algorithm", part="A")
    acc = C.C_ACC("Results")
    x0, y0, cw, ch, g = 2.2, 1.75, 1.35, 0.5, 0.1
    for j, col in enumerate(CO):
        A.text(sl, x0 + j * (cw + g), y0 - 0.45, cw, 0.4, col, size=12, bold=True, align=PP_ALIGN.CENTER)
    for i, s in enumerate(SC):
        A.text(sl, 0.3, y0 + i * (ch + g) + 0.08, 1.85, ch, C.SCEN_LAB[s], size=12, bold=True, align=PP_ALIGN.RIGHT)
        for j in range(len(CO)):
            B._box(sl, x0 + j * (cw + g), y0 + i * (ch + g), cw, ch, f"{NSC} scenes", acc, size=10)
    A.text(sl, 0.4, 4.8, 6.4, 0.75, "Columns: training data → test data. Synth: clean model. "
           "Sim: adds unmodelled reflections.", size=12, color=A.COL_SUB)
    y = eq_lines(sl, [r"$\displaystyle\mathrm{GOSPA}=\Big(\min_{\Pi}\sum_{m}\min\big(|\hat\theta_{\Pi(m)}-\theta^\ast_m|,c\big)^2"
                      r"+\frac{c^2}{2}|M-\hat M|\Big)^{1/2}$"], 6.9, 1.25, 6.1, pt=17)
    items = [
        ("Score:", f"GOSPA per scene; cap c = {GC:g}°; a missing angle costs {GC / np.sqrt(2):.1f}°."),
        ("Cell:", f"RMS over its {NSC} scenes."),
        ("Verdict:", f"paired bootstrap, {B._BOOT:,} resamples, 95 %: beats, ties or trails."),
        ("Also shown:", f"MAP %, a precision score, not the MAP readout: the mean of max(0, 1 − error/{S.MAP_BUDGET_DEG:g}°). "
                        "RMS of the detected sources. MD %: the share not detected."),
        ("Rank:", "two-source GOSPA mean, lower first."),
        ("Honesty:", f"tuning on dev seeds; top 3 re-run on held-out seeds (+{I.HOLD['meta']['offset']:,}).")]
    A.bullets(sl, 6.9, y + 0.1, 6.1, 3.2, items, size=13)
    yr = y + 0.1 + A.bul_need(6.1, items, 13) + 0.1
    legend_in(sl, ["Pi", "m", "that", "tstar", "c", "M", "Mhat"], [(0.4, 5.6, 6.3, 1.75), (6.9, yr, 6.1, BOTTOM - yr)],
              meaning_cm=5.6)
    A.notes(sl, "Script: same scenes for everyone, so differences are paired. A tie is a real outcome. "
                "Derivation D12 has the bootstrap. Source: build_impl_deck.s_bench's facts.")


def a_rank():
    sl = new("A7. Results: the ranking", "Overview",
             f"Two sources: means over {N_PAIR_CELLS} cells; one source: GOSPA over {len(CO)}; green = best, red = worst",
             part="A")
    rows = [["#", "Algorithm", "Family", "GOSPA °", "MAP %", "RMS °", "MD %", "One source"]]
    for m in I.RANK:
        rows.append([I.rank_txt(m), NAME(m), gen(I.KIND[m]), f"{pair(m):.2f}", f"{p_map(m):.1f}", f"{p_rms(m):.2f}",
                     f"{p_md(m):.1f}", f"{single(m):.2f}°"])
    heat_table(sl, 0.5, 1.2, 12.3, rows, [0.5, 3.2, 3.0, 1.05, 0.95, 0.95, 0.9, 1.75],
               [(3, True, 2), (4, False, 1), (5, True, 2), (6, True, 1), (7, True, 2)], size=13,
               head_fill=B.THEMES["Results"][0])
    A.bullets(sl, 0.6, 5.0, 12.2, 2.2, [
        f"{NAME(I.RANK[0])}: lowest two-source GOSPA, {pair(I.RANK[0]):.2f}°; MAP {p_map(I.RANK[0]):.1f} %.",
        f"DoAFormer-Lite: {pair(LITE):.2f}°, {pair(LITE) - pair(I.RANK[0]):.2f}° behind; MAP {p_map(LITE):.1f} %.",
        f"One source: every refined row is within {max(single(m) for m in C.DEPLOYED) - min(single(m) for m in C.DEPLOYED):.2f}° "
        "of the others. Pairs decide the ranking.",
        "GOSPA, RMS and MD: lower is better. MAP: higher is better."], size=14)
    A.notes(sl, "Script: two sources is where methods differ. Read the top three, then the baseline at the bottom. "
                "Source: eval_150.json cells via build_impl_deck (mean_pair, mean_pair_of); order: two-source GOSPA.")


def a_cost(cost_png, front):
    sl = new("A8. Accuracy against cost", "Overview", "Lower-left is better; the dashed line is the Pareto front",
             part="A")
    sl.shapes.add_picture(str(cost_png), Inches(0.4), Inches(1.15), Inches(12.5))
    A.bullets(sl, 0.6, 6.0, 12.2, 1.3, [
        f"Pareto front (time vs error): {', '.join(NAME(m) for m in front)}.",
        f"Lite: {ms(LITE):.1f} ms per scene, {kb(I.N_LEARNED):.0f} kB. DoAFormer: {ms(DFM):.1f} ms, "
        f"{kb(I.DF_PARAMS) / 1e3:.2f} MB.",
        "Times: one scene at a time in the Explorer's runner on this laptop; not the one-CPU-thread times."], size=14)
    A.notes(sl, "Times: deck/explorer/parity.py, one scene at a time on this laptop (timing.json), the deployed "
                "setting. Weights: net_cost.json and du_params.json. Script: the choice sits on both fronts.")


def a_lite():
    sl = new("A9. The chosen design: DoAFormer-Lite", "Overview", "A small transformer proposes; a likelihood search decides",
             part="A")
    col = C.C_ACC("SubspaceNet")
    chain(sl, ["Tokens", f"Encoder\n{I.N_ENC} layers, d = {I.D}", f"Decoder\n{I.N_DEC} layer, M queries",
               "Heads\nangle + spread", "MAP search\nfit + prior"],
          [r"$\mathbf Z$", r"$\mathbf H$", r"$\mathbf d_m$", r"$\mu_m,\ \sigma_m$", None], col, y=1.25, h=1.05,
          x0=1.6, x1=11.6, gap=0.55)
    tex_label(sl, r"$\mathbf X$", 1.0, 1.55, 1.0, pt=18); B._arrow(sl, 1.2, 1.78, 1.58, 1.78, col)
    B._arrow(sl, 11.62, 1.78, 12.0, 1.78, col); tex_label(sl, r"$\hat{\boldsymbol\theta}$", 12.45, 1.55, 0.8, pt=18)
    A.bullets(sl, 0.5, 2.9, 7.0, 4.4, [
        ("Tokens:", f"{N_EL} covariance rows + {T_SN} snapshots, real and imaginary parts."),
        ("Network:", f"{I.N_LEARNED:,} weights ({kb(I.N_LEARNED):.0f} kB)."),
        ("Output:", "per source, an angle and its uncertainty."),
        ("Readout:", "the likelihood fit, kept near the network's angles."),
        ("Why it works:", "the network picks the right lobe. The fit places the angle.")], size=15)
    legend_in(sl, ["X", "Z", "Hm", "d", "dm", "M", "mu", "sig", "thatv"], [(7.8, 2.85, 5.2, 4.45)])
    A.notes(sl, "Script: draw this as B3. Five blocks. Stress that the uncertainty is learned and used. "
                "Part C1 has each block with its plot and equations.")


def a_map(lite5):
    sl = new("A10. The key idea: propose, then fit", "Overview", "The MAP readout trades the fit against the network",
             part="A")
    y = eq_lines(sl, [r"$\displaystyle\hat{\boldsymbol\theta}=\arg\min_{\boldsymbol\theta}\ \beta NT\ln\operatorname{tr}"
                      r"\big[\mathbf P_A^\perp(\boldsymbol\theta)\hat{\mathbf R}\big]+\sum_m\frac{(\theta_m-\mu_m)^2}{2\sigma_m^2}$"],
                 0.4, 1.2, 6.6, pt=18)
    A.bullets(sl, 0.4, y + 0.15, 6.5, 3.2, [
        ("First term:", "the concentrated likelihood (D3). Small when the angles explain the data."),
        ("Second term:", "a Gaussian prior from the network (D10)."),
        ("Weight:", f"set from the pair's coherence; one source: {BETA['beta_single']:g} (the fit dominates)."),
        ("Search:", f"{GRID:g}° grid, a few σ around each proposed angle.")], size=14)
    from PIL import Image
    with Image.open(lite5) as im:
        asp = im.size[1] / im.size[0]
    pw = 6.0
    sl.shapes.add_picture(str(lite5), Inches(7.0), Inches(1.15), Inches(pw), Inches(pw * asp))
    A.text(sl, 7.0, 1.2 + pw * asp, 6.0, 0.5, A.scene_txt("pair"), size=11, color=A.COL_SUB)
    legend_in(sl, ["thatv", "thv", "beta", "N", "T", "Pp", "R", "mu", "sig", "m"],
              [(0.4, y + 3.3, 6.5, BOTTOM - y - 3.3), (7.0, 1.75 + pw * asp, 6.0, BOTTOM - 1.75 - pw * asp)])
    A.notes(sl, "Plot: deck/algo_deck_figures.py -> lite_5.png (the MAP readout on the stated bench scene). "
                "Script: the network alone is close; the fit alone can pick a wrong lobe; together they are best.")


def a_why():
    sl = new("A11. Why DoAFormer-Lite", "Overview",
             f"DoAFormer is a little more accurate; Lite is {I.DF_PARAMS / I.N_LEARNED:.0f}× smaller", part="A")
    rows = [["Algorithm", "GOSPA °", "MAP %", "RMS °", "MD %", "One source", "Weights", "Memory", "ms / scene"]]
    for m in (LITE, DFM, DU, BASE, RAW):
        w = WEIGHTS.get(m)
        rows.append([NAME(m), f"{pair(m):.2f}", f"{p_map(m):.1f}", f"{p_rms(m):.2f}", f"{p_md(m):.1f}", f"{single(m):.2f}°",
                     f"{w:,}" if w else "none", (f"{kb(w):.1f} kB" if w and kb(w) < 1e3 else f"{kb(w) / 1e3:.2f} MB") if w else "--",
                     f"{ms(m):.1f}" if m in TKEY else "--"])
    heat_table(sl, 0.5, 1.2, 12.3, rows, [3.0, 1.05, 0.95, 0.95, 0.9, 1.35, 1.25, 1.3, 1.55],
               [(1, True, 2), (2, False, 1), (3, True, 2), (4, True, 1), (5, True, 2)], size=13,
               head_fill=B.THEMES["Results"][0])
    b, t, tr = h2h(LITE, DFM)
    hb, ht, htr = hold(LITE, DFM)
    cells = [("", f"{CELL_TXT(s, c)}: {C.g4(s, c, LITE):.2f}° vs {C.g4(s, c, DFM):.2f}°.") for s, c in TRAIL_CELLS]
    bu = h2h(LITE, DU)
    A.bullets(sl, 0.6, 3.5, 12.2, 3.8, [
        ("Versus DoAFormer:", f"beats {b}, ties {t}, trails {tr} of {NCELL} cells."),
        ("Where it trails:", "nowhere." if not cells else f"{len(cells)} cells:")] + cells + [
        ("Held-out seeds:", f"beats {hb}, ties {ht}, trails {htr}."),
        ("Versus DU-MFOCUSS:", f"beats {bu[0]}, ties {bu[1]}, trails {bu[2]}."),
        ("Cost:", f"{I.DF_PARAMS / I.N_LEARNED:.0f}× fewer weights; similar run time (one scene at a time in the Explorer's runner)."),
        ("Decision:", "memory matters for the implementation. The accuracy given up is small and local.")], size=14)
    A.notes(sl, "Script: be honest that DoAFormer ranks first. Then give the cost argument. Source: build_impl_deck "
                "H2H and top3_holdout.json. Cells listed are the bench's paired-bootstrap 'trails' cells.")


def a_validation():
    sl = new("A12. How I know it is right", "Overview", "Five problems found on the way, and their fixes", part="A")
    rows = [["Problem", "How it showed", "Fix", "Lesson"],
            [f"SNR defined per array, not per element ({ARR_DB:.1f} dB apart)", "one-source error far above the reference's",
             "use the reference's per-element SNR", "match definitions before comparing numbers"],
            ["Baselines could be weak re-implementations", "a reference comparison", "exact ports of the reference MATLAB",
             "a baseline must be the reference itself"],
            ["A tuning probe ran on test scenes", "an independent check flagged the leak", "fresh held-out seeds; claims re-confirmed",
             "design on dev, confirm on held-out"],
            ["Simulator gave every path the same phase", "a network leaned on it", "random path phase; retrain all",
             "networks exploit any shortcut"],
            ["A learned model trailed its classical special case", "head-to-head with its own baseline",
             "start it at the classical (zero = MFOCUSS)", "a generalisation must never lose to its special case"]]
    C.table(sl, 0.4, 1.2, 12.5, rows, [3.4, 2.9, 3.0, 3.2], size=12, head_fill=B.THEMES["Final"][0])
    A.notes(sl, "Script: pick two rows: the SNR definition and the held-out seeds. These show rigour. "
                f"The array SNR exceeds the per-element SNR by 10 log10 N = {ARR_DB:.1f} dB for {N_EL} equal elements.")


def a_limits():
    sl = new("A13. Limits and next steps", "Overview", "Say these before you are asked", part="A")
    lite_gap = col_pair(LITE, "Synth→Sim") - col_pair(LITE, "Sim→Sim")
    A.bullets(sl, 0.6, 1.25, 6.0, 6.0, [
        ("Count given:", "a real system must estimate the number of sources first."),
        ("Domain gap:", f"synthetic training, sim test: Lite's two-source error moves {lite_gap:+.2f}° vs sim training."),
        ("Below the CRLB:", f"Lite is under it in {I.below_txt(LITE)} two-source cells. Its prior is biased."),
        ("Trails DoAFormer:", f"in {len(TRAIL_CELLS)} cells."),
        ("One source:", "every refined method is equal. No gain is left there.")], size=15)
    B._add_card(sl, 6.9, 1.25, 6.0, 5.8, line=C.C_ACC("Final"))
    A.text(sl, 7.1, 1.35, 5.6, 0.45, "Next steps", size=17, bold=True, color=C.C_ACC("Final"))
    A.bullets(sl, 7.1, 1.9, 5.6, 5.0, [
        "Add a source-count estimator; score detection and angles jointly.",
        "Test on real recordings, not only simulated scenes.",
        "Port the network and search to fixed point; measure the error.",
        "Train with sim data mixed in to close the domain gap."], size=15)
    A.notes(sl, "Script: limits first, then what you would do next. 'Below the CRLB' needs D6's explanation.")


def a_takeaways():
    sl = new("A14. Three takeaways", "Overview", "End the talk here", part="A")
    A.bullets(sl, 0.8, 1.5, 11.8, 5.5, [
        ("1.", "A small array needs model-based super-resolution. The likelihood is the right final judge."),
        ("2.", "A network is best used to propose: angle plus uncertainty, then the fit decides."),
        ("3.", "Fair comparison wins arguments: same scenes, paired tests, exact baselines, held-out seeds.")], size=22)
    A.notes(sl, "Script: three sentences. Then stop and invite questions.")


# ================================================================ Part B: whiteboard kit
def b_cols(sl, purpose, order, say, follow, keys):
    A.bullets(sl, 0.4, 3.75, 4.1, 3.6, [("Purpose:", purpose)] + [("Draw:" if i == 0 else "", o) for i, o in enumerate(order)],
              size=13)
    A.bullets(sl, 4.65, 3.75, 4.1, 3.6, [("Say:" if i == 0 else "", s) for i, s in enumerate(say)]
              + [("Follow-up:", follow)], size=13)
    if keys:
        legend_in(sl, keys, [(8.95, 3.7, 4.05, 3.65)])


def b_system():
    sl = new("B1. The system, end to end", "Background", "Draw first: frames the whole talk in 30 s", part="B", key="B")
    col = C.C_ACC("Background")
    chain(sl, ["Sources\n1 or 2", f"Array\n{N_EL} elements", "Snapshots", "Covariance", "Estimator\n(told M)",
               "Angles", "Score\nGOSPA"],
          [None, None, r"$\mathbf X$, $N\times T$", r"$\hat{\mathbf R}$, $N\times N$", r"$\hat{\boldsymbol\theta}$", None],
          col, y=1.3, h=1.1, gap=0.5)
    b_cols(sl, "shows the data path and where each method plugs in.",
           ["seven boxes, left to right.", "label the arrows with sizes."],
           ["The array is small: resolution must come from the model.",
            "Every method gets the same X and the count M."],
           "why give M? It isolates angle accuracy from detection.",
           ["X", "N", "T", "R", "thatv", "M"])
    A.notes(sl, "Draw in about 30 s. Talk while drawing; do not turn your back for long.")


def b_families():
    sl = new("B2. The three families", "Background", "Shows you surveyed the options before choosing", part="B")
    col = C.C_ACC("Background")
    B._box(sl, 0.4, 1.6, 1.3, 1.0, "X", B.COL_TEXT, size=16, bold=True)
    rows = [("Classical spectrum", "ML refinement", 1.0), ("Unfolded MFOCUSS", "prior search", 2.0),
            ("Network: μ and σ", "MAP search", 3.0)]
    for name, readout, y in rows:
        B._arrow(sl, 1.75, 2.1, 2.55, y + 0.35, col)
        B._box(sl, 2.6, y, 3.6, 0.7, name, col, size=13, bold=True)
        B._arrow(sl, 6.25, y + 0.35, 6.85, y + 0.35, col)
        B._box(sl, 6.9, y, 3.0, 0.7, readout, col, size=13)
        B._arrow(sl, 9.95, y + 0.35, 10.75, 2.1, col)
    B._box(sl, 10.8, 1.6, 2.1, 1.0, "θ̂: M angles", B.COL_TEXT, size=14, bold=True)
    b_cols(sl, "places every algorithm on one map.",
           ["input left, output right.", "three rows, each with its readout."],
           ["All three end with a likelihood fit.",
            "They differ in what proposes the angles."],
           "which needs training data? Rows two and three.",
           ["X", "mu", "sig", "thatv", "M"])
    A.notes(sl, "Draw in about 45 s. Mention one example per row.")


def b_lite():
    sl = new("B3. DoAFormer-Lite", "Background", "The chosen algorithm: draw it in 60 s", part="B")
    col = C.C_ACC("Background")
    chain(sl, ["Tokens", "Encoder", "Decoder\nM queries", "Heads", "MAP search"],
          [r"$\mathbf Z$, $13\times2N$", r"$\mathbf H$, $13\times d$", r"$\mathbf d_m$", r"$\mu_m,\ \sigma_m$"],
          col, y=1.3, h=1.0, x0=1.5, x1=11.7, gap=0.7)
    tex_label(sl, r"$\mathbf X$", 0.95, 1.55, 1.0, pt=18); B._arrow(sl, 1.15, 1.8, 1.48, 1.8, col)
    B._arrow(sl, 11.72, 1.8, 12.1, 1.8, col); tex_label(sl, r"$\hat{\boldsymbol\theta}$", 12.5, 1.55, 0.8, pt=18)
    b_cols(sl, "the chosen design and where its accuracy comes from.",
           ["five boxes.", "write μ, σ on the heads' arrow.", "add the MAP formula under the last box."],
           [f"Tokens: {N_EL} covariance rows and {T_SN} snapshots.",
            "Each source gets a query: an angle and a spread.",
            "The search keeps the fit near the proposal."],
           "why not the network alone? The fit removes its bias.",
           ["X", "Z", "N", "Hm", "d", "dm", "M", "mu", "sig", "thatv"])
    A.notes(sl, "Draw in about 60 s. Then write the MAP cost from A10 under the last box.")


def b_du():
    sl = new("B4. Deep unfolding: DU-MFOCUSS", "Background", "Shows the unfolding idea: an algorithm becomes a network",
             part="B")
    col = C.C_ACC("Background")
    xs = chain(sl, ["Start\nbeamscan", "Layer 1", "Layer 2", "⋯", "Layer K", "Peaks", "Refine +\nprior search"],
               [r"$\gamma^{(0)}_g$", r"$\mathbf B$", None, None, r"$\mathbf B$", r"$\hat{\boldsymbol\theta}^{\mathrm{raw}}$"],
               col, y=2.1, h=0.95, x0=0.9, x1=12.2, gap=0.5, size=12)
    tex_label(sl, r"$\mathbf X$", 0.55, 2.35, 0.6, pt=16); B._arrow(sl, 0.7, 2.57, 0.88, 2.57, col)
    B._box(sl, xs[1][0], 1.0, xs[4][0] + xs[4][1] - xs[1][0], 0.6, f"learned λ, p shifts: {I.DU_PARAMS} numbers", col, size=12)
    for i in (1, 2, 4):
        B._arrow(sl, xs[i][0] + xs[i][1] / 2, 1.62, xs[i][0] + xs[i][1] / 2, 2.08, col)
    tex_label(sl, r"$(\lambda_k,\,p_k)$", xs[2][0] + xs[2][1] + 0.25, 1.65, 1.6, pt=12)
    b_cols(sl, "explain unfolding with an algorithm you can name.",
           ["X, start, a row of layers.", "the learned box on top, arrows down.", "peaks, then the readout."],
           ["Each layer is one MFOCUSS iteration.",
            "Zero shifts = MFOCUSS exactly: it starts at the baseline.",
            "Trained by CMA-ES: peak picking has no gradient."],
           "why not backprop? Pruning and hard peaks break gradients.",
           ["X", "gamma", "Bm", "k", "K", "lam", "p", "thraw"])
    A.notes(sl, f"K = {I.K_DU} layers. Learned numbers: {N_BASIS} cosine coefficients x 2 shifts (λ, p) x {N_REG} regimes "
                f"= {I.DU_PARAMS} (du_params.json). Training: the DU training script (CMA-ES).")


def b_eval():
    sl = new("B5. The evaluation pipeline", "Background", "Shows the comparison was fair and the claims hold", part="B")
    col = C.C_ACC("Background")
    B._box(sl, 0.4, 1.3, 2.0, 1.4, "Scene generator\nsynth | sim", col, size=12, bold=True)
    splits = [("train", 1.0), ("dev: tuning", 1.55), ("held-out seeds", 2.1), (f"bench: {NCELL} × {NSC}", 2.65)]
    for t, y in splits:
        B._arrow(sl, 2.45, 2.0, 2.95, y + 0.2, col)
        B._box(sl, 3.0, y, 2.3, 0.45, t, col, size=11)
    chain(sl, [f"{I.N_ALG} algorithms\n+ baseline", "GOSPA\nper scene", "paired\nbootstrap", "GOSPA, MAP,\nRMS, MD table"], None, col,
          y=1.5, h=1.0, x0=5.9, x1=12.9, gap=0.5, size=12)
    B._arrow(sl, 5.35, 2.85, 5.88, 2.0, col)
    b_cols(sl, "shows why the numbers can be trusted.",
           ["generator, four splits.", "then the scoring chain."],
           ["Design and tuning never touch the bench.",
            "Every algorithm sees the same scenes: paired tests.",
            "The top 3 re-run on fresh held-out seeds."],
           "what is a tie? The 95 % interval of the difference spans zero.",
           [])
    A.notes(sl, "Draw in about 45 s. The generator and its splits are where leaks happen; say how you avoided one.")


# ---------------------------------------------------------------- facts read from the training script and stored studies
HARD_OLD = REPO / "data/simulations/results/pre_gen1130/ml_refine_hard_seed.json"   # the scene before the 11-30 fix
HARD_NEW = REPO / "data/simulations/results/ml_refine_hard_seed.json"               # the same seed, today's generator
GOLDEN = REPO / "regress/golden/golden.json"                                         # the nightly regression's golden


def _train_recipe():
    """The networks' training settings, read from deck/retrain_150.py's source: importing it would train."""
    import ast
    import inspect
    from src.models_pack.doa_former_lite import DoAFormerLite
    tree = ast.parse((REPO / "deck/retrain_150.py").read_text(encoding="utf-8"))
    lit, r = {}, {}
    for nd in tree.body:
        if not isinstance(nd, ast.Assign):
            continue
        t = nd.targets[0]
        names = [t.id] if isinstance(t, ast.Name) else [e.id for e in getattr(t, "elts", []) if isinstance(e, ast.Name)]
        v = nd.value.orelse if isinstance(nd.value, ast.IfExp) else nd.value      # the non-smoke branch
        if names == ["EPOCHS"]:
            r["epochs"] = ast.literal_eval(v.value)["doaformerlite"]
        elif names == ["N_TR", "N_VA"]:
            r["n_val"] = ast.literal_eval(v.elts[1])
        elif names == ["opt"]:
            r["opt"] = v.func.attr
            r.update({k.arg: ast.literal_eval(k.value) for k in v.keywords})
        elif names == ["sch"]:
            r["sched"] = v.func.attr
        else:
            try:
                val = ast.literal_eval(v)
            except (ValueError, TypeError, SyntaxError):
                continue
            if len(names) == 1:
                lit[names[0]] = val
            elif isinstance(val, tuple) and len(val) == len(names):
                lit.update(zip(names, val))
    clip = next(c for c in ast.walk(tree) if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "clip_grad_norm_")
    r.update(n_train=lit["N_TR_DEFAULT"], batch=lit["BATCH"], single=lit["SINGLE_FRAC"], coh=lit["COH_FRAC"],
             wide_rho=lit["TRAIN_RHO_RANGE"], wide_snr=lit["TRAIN_SNR_DB_RANGE"], clip=ast.literal_eval(clip.args[1]),
             nll_w=inspect.signature(DoAFormerLite.__init__).parameters["nll_weight"].default)
    return r


def b_train():
    tr = _train_recipe()
    sl = new("B6. Training the networks", "Background", "Data, batches, losses, schedule: the recipe behind every net",
             part="B")
    col = C.C_ACC("Background")
    chain(sl, ["Scene\ngenerator", f"{tr['n_train']:,} train\n{tr['n_val']:,} validation", "batches of\none count",
               "network", "loss", "best validation\ncheckpoint", "readout tuned\non validation"], None, col,
          y=1.45, h=1.1, x0=0.4, x1=12.9, gap=0.35, size=11)
    pct = lambda f: f"{100 * f:.0f} %"
    b_cols(sl, "shows the training is clean and repeatable.",
           ["the chain, left to right.", "then the mix under the first box."],
           [f"Mix: {pct(tr['single'])} one source, {pct(1 - tr['single'] - tr['coh'])} independent pairs, "
            f"{pct(tr['coh'])} coherent pairs (correlation {RHO:g}); SNR {SNR_LO:g}–{SNR_HI:g} dB.",
            "Loss: angle error in the best source order, plus the spread's Gaussian NLL on the detached residual, "
            "plus the count's cross-entropy.",
            f"{tr['opt']}, learning rate {tr['lr']:g}, weight decay {tr['weight_decay']:g}, cosine schedule; batch "
            f"{tr['batch']}, {tr['epochs']} epochs, gradient clip {tr['clip']:g}.",
            "The readout's likelihood weights are tuned on the validation scenes only; the bench never."],
           "why one count per batch? The decoder holds one query per source. Both counts are shuffled together "
           "every epoch.",
           [])
    A.notes(sl, f"Read from deck/retrain_150.py (N_TR_DEFAULT, N_VA, SINGLE_FRAC, COH_FRAC, BATCH, EPOCHS, the {tr['opt']} "
                f"and {tr['sched']} lines, clip_grad_norm_) and DoAFormerLite's nll_weight default ({tr['nll_w']:g}). "
                "The sim-domain weights use the same recipe on scenes with added echoes (the sim-domain switch).")


def fig_hard():
    """The hard scene: the truth and each method's estimates on one angle axis (stored results, no rerun)."""
    d = json.loads(HARD_OLD.read_text(encoding="utf-8"))
    rows = [("ML-2D (joint)", "ML-2D, joint search", "s"), ("MUSIC + ML refine", "MUSIC + ML refine", "o"),
            ("MFOCUSS + ML refine", "MFOCUSS + ML refine", "D"), ("IAA + ML refine", "IAA + ML refine", "v"),
            ("DU-MFOCUSS + prior refine", "DU-MFOCUSS + prior refine", "^"),
            ("SubspaceNet-MUSIC", "SubspaceNet + MUSIC", "P"), ("DoAFormer", "DoAFormer", "X"),
            ("DoAFormer-Lite", "DoAFormer-Lite", "*")]
    with plt.rc_context({"text.usetex": False}):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for t in d["truth"]:
            ax.axvline(t, color="#1C2129", ls="--", lw=1.2)
        for k, (key, lab, mk) in enumerate(rows):
            est = d["rows"][key]["est"]
            ax.plot(est, [k] * len(est), lw=0, marker=mk, ms=8, color="#1F4E79" if k < 5 else "#7D3C98",
                    markerfacecolor="white" if k >= 5 else None, label=None)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(-60, 0); ax.set_xlabel("azimuth [deg]")
        for t in d["truth"]:   # on a white patch, so the dashed line does not cross the word
            ax.text(t, -0.9, "truth", ha="center", va="center", fontsize=9, zorder=3,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.set_ylim(len(rows) - 0.5, -1.3)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        out = FIGD / "hard_scene.png"
        fig.savefig(out, dpi=200); plt.close(fig)
    return out, d


def _tried_counts():
    """E6's counts, read from the pilots' result files (never typed)."""
    R = REPO / "data/simulations/results"
    rd = lambda f: json.loads((R / f).read_text(encoding="utf-8"))
    def vs_lite(split, row):   # (beats, ties, trails) over the pair cells of one Swin/Caps pilot split
        w = [c[f"{row} | DoAFormer-Lite"] for k, c in rd(f"swincaps_pilot_{split}.json")["words"].items()
             if not k.startswith("single")]
        return tuple(w.count(x) for x in ("beats", "ties", "trails")), len(w)
    def edge(var):             # pooled words over pair cells; a classical row's Synth->Sim cell shares Sim->Sim's scenes
        n = {"beats": 0, "ties": 0, "trails": 0}
        for row, r in rd(f"refine_edge_check_{var}.json")["rows"].items():
            for k, w in r["words"].items():
                if k.endswith("single") or (row in ("MUSIC", "MFOCUSS", "IAA") and k.startswith("Synth->Sim|")):
                    continue
                n[w] += 1
        return n, sum(n.values())
    wide = rd("shift_cells_nets_wide.json")["verdict"]
    nw = sorted(len(v["trails_bench"]) for v in wide.values())
    auc = rd("du_refine_gate.json")["auc_own_better"].values()
    return dict(swin={s: vs_lite(s, "DoA-Swin") for s in ("dev", "held", "bench")},
                caps={s: vs_lite(s, "DoA-Caps") for s in ("dev", "held", "bench")},
                tok={s: vs_lite(s, "DoA-Swin-Tok") for s in ("dev", "held", "bench")},
                interior=edge("interior"), monotone=edge("monotone"),
                wide=(nw[0], nw[-1]), wide_each={k: len(v["trails_bench"]) for k, v in wide.items()},
                auc=(min(auc), max(auc)))


def e_tried():
    tr = _train_recipe()
    q = _tried_counts()
    sw_t = min(q["swin"][s][0][2] for s in q["swin"]); n_pair = q["swin"]["bench"][1]
    (cb_b, cb_t, cb_r), _ = q["caps"]["bench"]; (_, ch_t, ch_r), _ = q["caps"]["held"]
    (_, tk_t, tk_r), _ = q["tok"]["held"]
    ni, nin = q["interior"]; nm, nmn = q["monotone"]
    sl = new("E6. What I tried and dropped", "Results", "Each idea, its result, and why it went", part="E")
    rows = [["Idea", "What it was", "Result", "Decision"],
            ["Swin-style windows", "attention inside angle windows",
             f"trails Lite in {sw_t} of {n_pair} pair cells, on every split", "dropped"],
            ["Capsule routing", "Lite's encoder plus routing",
             f"bench: ties Lite in {cb_t} of {n_pair}; held-out: trails in {ch_r} of {n_pair}",
             "dropped: no gain for a new step"],
            ["Covariance token", "the covariance as an extra token for Swin",
             f"held-out: still trails Lite in {tk_r} of {n_pair} (Swin: {q['swin']['held'][0][2]})",
             "pilot stopped"],
            ["Wider training ranges", f"correlation {tr['wide_rho'][0]:g}–{tr['wide_rho'][1]:g}, "
             f"SNR {tr['wide_snr'][0]:g}–{tr['wide_snr'][1]:g} dB",
             f"trails the deployed nets in {q['wide'][0]}–{q['wide'][1]} of {NCELL} cells", "kept the bench ranges"],
            ["Gates for DU", "coherence or fit tests choose DU's output",
             f"AUC {q['auc'][0]:.2f}–{q['auc'][1]:.2f}: near chance at 8 snapshots", "a prior refine instead"],
            ["Refine rules at the cone edge", "interior peaks only; monotone moves",
             f"interior: trails in {ni['trails']} of {nin} pair cells; monotone: ties {nm['ties']}, "
             f"beats {nm['beats']} of {nmn}", "the drop-edge rule kept"]]
    C.table(sl, 0.4, 1.2, 12.5, rows, [2.6, 3.4, 4.2, 2.3], size=12, head_fill=B.THEMES["Results"][0])
    A.bullets(sl, 0.4, 5.75, 12.5, 1.4, [
        ("Say:", "every idea had a measured result and a stated reason to stop."),
        ("Follow-up:", "why stop the pilots? Lite already led; they could only tie it.")], size=14)
    fmt = lambda d: " ".join(f"{k} {v[0][0]}/{v[0][1]}/{v[0][2]}" for k, v in d.items())
    A.notes(sl, "Sources (beats/ties/trails vs Lite over pair cells): swincaps_pilot_{dev,held,bench}.json: "
                f"Swin {fmt(q['swin'])}; Caps {fmt(q['caps'])}; Swin-Tok (step C) {fmt(q['tok'])}; "
                "pilot stopped by the user 2026-12-21 (tasks.md Task 67). Wide nets: shift_cells_nets_wide.json, "
                f"bench cells trailing: {q['wide_each']}. Gates: du_refine_gate.json auc_own_better. Edge rules: "
                "refine_edge_check_{interior,monotone}.json, pooled words; MUSIC/MFOCUSS/IAA skip Synth->Sim "
                "(it shares Sim->Sim's scenes).")


def e_fails(hard_png, d):
    new_d = json.loads(HARD_NEW.read_text(encoding="utf-8"))
    sl = new("E7. When it fails: one hard scene", "Results", "Every method misses it, and the data say why", part="E")
    sl.shapes.add_picture(str(hard_png), Inches(0.4), Inches(1.2), Inches(6.4))
    e1, e2 = d["end_errors"]
    r1, r2 = d["crb_ratio"]
    A.bullets(sl, 7.0, 1.2, 5.9, 6.0, [
        ("Scene:", f"multipath ≥25°, sim data, SNR {d['snr_db']:.1f} dB, correlation {d['coherence']['rho']:g}, "
                   f"{d['snapshots']} snapshots."),
        ("Fit:", f"the truth leaves {d['eps_truth']:.2f} % of the power unexplained; ML-2D's pair "
                 f"leaves {d['eps_ml2d']:.2f} %."),
        ("So:", "the data favour a wrong pair. Every likelihood method lands near it."),
        ("ML-2D's error:", f"{e1:.1f}° and {e2:.1f}°: {r1:.2f}× and {r2:.2f}× the CRB. No method could do much better."),
        ("Today:", f"the same seed on today's generator: truth {new_d['eps_truth']:.2f} %, ML-2D's pair "
                   f"{new_d['eps_ml2d']:.2f} %; ML-2D errors {new_d['end_errors'][0]:.1f}° and "
                   f"{new_d['end_errors'][1]:.1f}°."),
        ("Answer:", "it fails when noise and echoes make a wrong pair fit better: low SNR, coherent paths.")], size=14)
    A.text(sl, 0.4, 5.55, 6.4, 0.9, "Dashed: the two true angles. Filled: classical rows; hollow: learned rows. "
           "Scene from the generator before its 11-30 path-phase fix.", size=11, color=A.COL_SUB)
    A.notes(sl, f"Data: {HARD_OLD.relative_to(REPO).as_posix()} (rows, eps_truth, eps_ml2d, end_errors, crb_ratio) and "
                f"{HARD_NEW.relative_to(REPO).as_posix()}; computed by deck/ml_refine_hard_seed.py.")


# ================================================================ Part C: five algorithms, block by block
def c_intro():
    sl = new("C. Five algorithms, block by block", "SubspaceNet",
             "Diagram, one slide per block (real plot, LaTeX, legend), then pseudocode", part="C", key="C")
    for k, (no, key) in enumerate(PART_C):
        alg = A.ALGS[key]
        link(sl, 0.6, 1.3 + k * 1.05, 6.2, 0.85, f"{no}.  {alg['name']}", no, C.C_ACC(alg["theme"]), size=15, bold=True)
    A.bullets(sl, 7.2, 1.3, 5.7, 5.8, [
        ("Source:", "the block-by-block deck's own slides, built from the same code."),
        ("Scenes:", "plots run the real code on one stated bench scene.")]
        + ([] if SAN else [("Names:", "these slides keep internal code names. Study them; do not show them.")])
        + [("Others:", "the other algorithms are cards in Part E.")], size=15)
    A.notes(sl, "Slides from deck/build_algo_deck.py (diagram_slide, block_slide, pseudo_slides).")


def c_sections():
    lite = A.ALGS["lite"]["blocks"][3]
    stale = [k for k, w in enumerate(lite["why"]) if "trusted more" in w]
    if stale:                       # the tuned values say the opposite for the deployed weights: state them instead
        lite["why"][stale[0]] = (f"tuned on validation: β goes from {BETA['beta_pair_inc']:g} (incoherent) to "
                                 f"{BETA['beta_pair_coh']:g} (coherent), synthetic weights.")
    for no, key in PART_C:
        alg = A.ALGS[key]
        alg["key"] = key
        ANCH[no] = A.diagram_slide(no, alg)
        PART_OF.append((len(B.prs.slides), "C"))
        for i in range(len(alg["blocks"])):
            A.block_slide(no, alg, i)
            PART_OF.append((len(B.prs.slides), "C"))
            if DEEP:
                DEEP.after(f"{key}{i + 1}")
        n0 = len(B.prs.slides)
        A.pseudo_slides(no, alg)
        for k in range(n0 + 1, len(B.prs.slides) + 1):
            PART_OF.append((k, "C"))
        if key == "du":                     # the block-by-block deck's "why the prior refine" slide
            A.du_why_slide()
            PART_OF.append((len(B.prs.slides), "C"))


# ================================================================ Part D: derivations
DERIV = []


def d(key, title, sub, steps, say, trap, syms):
    DERIV.append(dict(key=key, title=title, sub=sub, steps=steps, say=say, trap=trap, syms=syms))


def build_derivations():
    rb = h2h(DU, BASE)
    d("D1", "D1. The narrowband array model", "From a plane wave to the snapshot model and its covariance",
      [r"\textbf{1. Path.} Element $n$ is $(n-1)\Delta\sin\theta$ farther along the wavefront.",
       r"\textbf{2. Narrowband: a delay is a phase.} $a_n(\theta)=e^{-j(n-1)\phi(\theta)},\quad"
       r"\displaystyle\phi(\theta)=2\pi\frac{\Delta}{\Lambda}\sin\theta$",
       r"\textbf{3. Snapshots.} $\mathbf x_t=\mathbf A(\boldsymbol\theta)\,\boldsymbol\alpha_t+\boldsymbol\varepsilon_t,\quad t=1,\dots,T$",
       r"\textbf{4. Covariance.} $\mathbf R=\mathbb E[\mathbf x_t\mathbf x_t^H]=\mathbf A\mathbf R_\alpha\mathbf A^H+\eta\,\mathbf I$",
       r"\textbf{5. Estimate.} $\displaystyle\hat{\mathbf R}=\frac1T\sum_{t=1}^{T}\mathbf x_t\mathbf x_t^H$",
       r"\textbf{6. This array.} $\Delta/\Lambda=%.2f<\tfrac12$: no grating lobes. $\mathbf a(\theta)$ is a measured table." % (SP / WL)],
      ["Write the model first: every method starts from it.",
       "The measured table holds element patterns and coupling.",
       "Unknown: the angles. Nuisance: the waveforms and the noise power."],
      ("Why is spacing under half a wavelength good?", "No grating lobes: each steering vector is unique. The price: a small aperture."),
      ["nel", "Dl", "theta", "an", "j", "phi", "pic", "Lw", "xt", "A", "thv", "al", "epsv", "T", "Rtrue", "Ex", "Ra",
       "eta", "Id", "R", "a", "herm"])
    d("D2", "D2. Resolution and rank", "Why these pairs need super-resolution, and what coherence does",
      [r"\textbf{1. Beamwidth.} $\displaystyle\theta_{\mathrm{Ray}}\approx\frac{\Lambda}{L\cos\theta},\quad L=(N-1)\Delta$",
       r"\textbf{2. Here.} $\Lambda/L=%.2f$ rad $=%.0f^\circ$ at broadside. Pairs are $%g$--$%g^\circ$ apart." % (WL / AP, RAY, GAP_LO, SEP_HI),
       r"\textbf{3. Two paths.} $\mathbf R_\alpha=\begin{bmatrix}\mathcal E_1&\varrho\sqrt{\mathcal E_1\mathcal E_2}\,e^{-j\psi}\\"
       r"\varrho\sqrt{\mathcal E_1\mathcal E_2}\,e^{j\psi}&\mathcal E_2\end{bmatrix}$",
       r"\textbf{4. Determinant.} $\det\mathbf R_\alpha=\mathcal E_1\mathcal E_2(1-\varrho^2)\to0$ as $\varrho\to1$.",
       r"\textbf{5. Equal powers.} Eigenvalues $\mathcal E_1(1\pm\varrho)$: at $\varrho=%g$, $%.1f\,\mathcal E_1$ and $%.1f\,\mathcal E_1$." % (RHO, 1 + RHO, 1 - RHO),
       r"\textbf{6. Snapshots.} $\operatorname{rank}\hat{\mathbf R}\le\min(N,T)$; $T=%d$ leaves $\hat{\mathbf R}$ noisy at low SNR." % T_SN],
      [f"Measured beam: {W3:.0f}° at −3 dB (A3). No aperture splits these pairs.",
       f"Coherence leaves the second direction {(1 + RHO) / (1 - RHO):.0f}× weaker than the first.",
       "Fits that model both angles (ML) do not need full rank."],
      ("Why not spatial smoothing?", "It needs identical shifted subarrays. Five elements leave too little aperture for that."),
      ["thR", "Lw", "L", "N", "Dl", "theta", "Ra", "E12", "vrho", "j", "psi", "R", "T"])
    d("D3", "D3. Deterministic ML and the concentrated likelihood", "The criterion behind ML-2D, the refinement and Lite's readout",
      [r"\textbf{1. Model.} $\mathbf x_t\sim\mathcal{CN}(\mathbf A\boldsymbol\alpha_t,\ \eta\mathbf I)$; the waveforms $\boldsymbol\alpha_t$ are unknown constants.",
       r"\textbf{2. Neg.\ log-likelihood.} $\displaystyle-\ell=NT\ln\eta+\frac1\eta\sum_{t}\lVert\mathbf x_t-\mathbf A\boldsymbol\alpha_t\rVert^2+\mathrm{const}$",
       r"\textbf{3. Waveforms.} $\hat{\boldsymbol\alpha}_t=\mathbf A^{+}\mathbf x_t\ \Rightarrow\ "
       r"\sum_t\lVert\mathbf P_A^\perp\mathbf x_t\rVert^2=T\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]$",
       r"\textbf{4. Noise.} $\partial(-\ell)/\partial\eta=0\ \Rightarrow\ \hat\eta=\tfrac1N\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]$",
       r"\textbf{5. Concentrated.} $-\ell(\boldsymbol\theta)=NT\ln\operatorname{tr}[\mathbf P_A^\perp(\boldsymbol\theta)\hat{\mathbf R}]+\mathrm{const}$",
       r"\textbf{6. ML.} $\hat{\boldsymbol\theta}=\arg\min_{\boldsymbol\theta}\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]"
       r"=\arg\max_{\boldsymbol\theta}\operatorname{tr}[\mathbf P_A\hat{\mathbf R}]$",
       r"\textbf{7. One source,} $\mathbf A=\mathbf a$: $\displaystyle\operatorname{tr}[\mathbf P_A\hat{\mathbf R}]=\frac{\mathbf a^H\hat{\mathbf R}\mathbf a}{\mathbf a^H\mathbf a}=s(\theta)$: the beamscan."],
      ["Step 5 is the term Lite's MAP readout uses.",
       "Nothing here needs a full-rank source covariance: ML survives coherence.",
       "Cost: an M-dimensional search. The beamscan is the M = 1 case."],
      ("Why not run the joint ML everywhere?", f"{ms(ML_2D):.0f} ms per pair scene, {ms(ML_2D) / ms(LITE):.0f}× Lite's. "
                                               f"With no prior a wrong lobe can win; it ranks {I.rank_txt(ML_2D)}."),
      ["xt", "CN", "A", "al", "eta", "Id", "ell", "N", "T", "Apinv", "Pp", "PA", "R", "thv", "thatv", "a", "s", "herm"])
    d("D4", "D4. Alternating projection", "Why a 1-D search per source raises the joint fit",
      [r"\textbf{1. Split.} $\mathbf A=[\,\mathbf A_{\bar m}\ \ \mathbf a(\theta)\,]$: all angles but $m$ held fixed.",
       r"\textbf{2. Projector update.} $\displaystyle\mathbf P_{[\mathbf A_{\bar m}\,\mathbf a]}=\mathbf P_{A_{\bar m}}"
       r"+\frac{\mathbf P^\perp_{\bar m}\mathbf a\mathbf a^H\mathbf P^\perp_{\bar m}}{\mathbf a^H\mathbf P^\perp_{\bar m}\mathbf a}$",
       r"\textbf{3. Trace with $\hat{\mathbf R}$.} $\operatorname{tr}[\mathbf P_{[\mathbf A_{\bar m}\,\mathbf a]}\hat{\mathbf R}]"
       r"=\operatorname{tr}[\mathbf P_{A_{\bar m}}\hat{\mathbf R}]+f_m(\theta)$",
       r"\textbf{4. 1-D fit.} $\displaystyle f_m(\theta)=\frac{\mathbf a^H\mathbf P^\perp_{\bar m}\hat{\mathbf R}\,\mathbf P^\perp_{\bar m}\mathbf a}"
       r"{\mathbf a^H\mathbf P^\perp_{\bar m}\mathbf a}$",
       r"\textbf{5. Sweep.} Maximise $f_m$ over $\theta$ for each $m$ in turn; repeat until no angle moves.",
       r"\textbf{6. Cost.} %s points per source per sweep, against %s pairs on a 2-D grid." % tuple(f"{v:,}".replace(",", "{,}") for v in (N_GRID, N_PAIRS2D))],
      ["Each step is a 1-D search, yet the joint fit never drops.",
       "It climbs to a local maximum: the seeds decide which one.",
       "The count-aware refinement adds a missing source at the best projected-out peak."],
      ("Does it find the global ML?", "Not guaranteed: a climb never crosses a dip. Good seeds matter."),
      ["A", "Abar", "a", "theta", "m", "PAm", "Pm", "R", "fm", "M", "herm"])
    d("D5", "D5. MUSIC, and why coherence breaks it", "The subspace argument and its rank assumption",
      [r"\textbf{1. Eigen-split.} As $T\to\infty$, $\hat{\mathbf R}\to\mathbf R=\mathbf A\mathbf R_\alpha\mathbf A^H+\eta\mathbf I$, eigen-pairs $(\nu_i,\mathbf e_i)$.",
       r"\textbf{2. Noise vectors.} $\mathbf R\mathbf e_i=\eta\mathbf e_i\ (i>M)\Rightarrow\mathbf A\mathbf R_\alpha\mathbf A^H\mathbf e_i=\mathbf 0"
       r"\Rightarrow\mathbf A^H\mathbf E_n=\mathbf 0$",
       r"\textbf{3. Spectrum.} $\displaystyle S^{\mathrm{lin}}(\theta)\propto\frac{1}{\lVert\mathbf E_n^H\mathbf a(\theta)\rVert^2}$: it peaks at the true angles.",
       r"\textbf{4. Needs} $\operatorname{rank}\mathbf R_\alpha=M$ (step 2's last arrow) and $\mathbf A$ of full column rank.",
       r"\textbf{5. Coherent} ($\varrho\to1$): $\mathbf R_\alpha=\boldsymbol\zeta\boldsymbol\zeta^H$; the signal space is $\operatorname{span}\{\mathbf A\boldsymbol\zeta\}$, one vector.",
       r"\textbf{6. Then} $\mathbf E_n^H\mathbf a(\theta_m)\neq\mathbf 0$: peaks move or merge. Here MUSIC ends in the ML refinement."],
      [f"MUSIC is fast: {ms(MUSIC_ROW):.1f} ms per pair scene with the refinement.",
       "It super-resolves independent sources when the subspace is accurate.",
       f"Its row: two-source error {pair(MUSIC_ROW):.2f}°, rank {I.rank_txt(MUSIC_ROW)}."],
      ("How many snapshots does MUSIC need?", f"Enough for accurate noise eigenvectors. With T = {T_SN} they scatter at low SNR."),
      ["R", "Rtrue", "A", "Ra", "eta", "Id", "nu", "e", "i", "M", "En", "Slin", "a", "theta", "vrho", "zeta", "T", "m",
       "herm"])
    d("D6", "D6. The Cramér–Rao bound", "The deterministic CRB the bench reports per scene",
      [r"\textbf{1. Fisher information.} $\displaystyle\mathbf J=\frac{2T}{\eta}\operatorname{Re}\big[(\dot{\mathbf A}^H\mathbf P_A^\perp\dot{\mathbf A})\odot\mathbf P^T\big]$",
       r"\textbf{2. Bound.} $\operatorname{CRB}(\theta_m)=[\mathbf J^{-1}]_{mm}$, for any unbiased estimator.",
       r"\textbf{3. Plug-ins per scene.} $\mathbf P=\mathbf A^{+}\hat{\mathbf R}\mathbf A^{+H}$,\ "
       r"$\displaystyle\hat\eta=\frac{\lVert\mathbf P_A^\perp\mathbf X\rVert_F^2}{T(N-M)}$",
       r"\textbf{4. Derivative} $\dot{\mathbf A}$: central difference on the measured table, $\pm0.05^\circ$.",
       r"\textbf{5. Close pairs.} $\mathbf P_A^\perp$ removes what the other source explains: $\mathbf J$ nears singular.",
       r"\textbf{6. Coherence.} $\varrho\to1$ makes $\mathbf P$ singular, and the CRB grows.",
       r"\textbf{7. Scale.} Two-source GOSPA adds both errors: compare it with $\sqrt{M}$ times the per-source CRB."],
      [f"One source: every refined row ≈ {single(LITE):.2f}°; CRB {min(BOUND_1):.2f}–{max(BOUND_1):.2f}°.",
       f"Lite is below the two-source CRB in {I.below_txt(LITE)} cells.",
       "Below the CRB is not a bug: the prior is biased; errors are capped."],
      ("Your method beats the CRB. Is it broken?", "No. The CRB binds only unbiased estimators; a learned prior is biased. GOSPA also caps errors."),
      ["J", "T", "eta", "Adot", "Pp", "had", "Pls", "CRB", "m", "Apinv", "R", "X", "fro", "N", "M", "vrho", "herm",
       "transp"])
    d("D7", "D7. MFOCUSS: re-weighted sparse recovery", "From a row-sparse cost to the update the reference code runs",
      [r"\textbf{1. Cost.} $\displaystyle\min_{\mathbf B}\ \lVert\tilde{\mathbf A}\mathbf B-\mathbf X\rVert_F^2+\lambda_k\sum_{g}\lVert\mathbf B_{g,:}\rVert_2^{\,p_k}$",
       r"\textbf{2. Stationary point.} $\tilde{\mathbf A}^H(\tilde{\mathbf A}\mathbf B-\mathbf X)+\lambda'\boldsymbol\Gamma^{-1}\mathbf B=\mathbf 0,\quad"
       r"\gamma_g=\lVert\mathbf B_{g,:}\rVert_2^{\,2-p_k}$",
       r"\textbf{3. Push-through identity.} $\mathbf B=\boldsymbol\Gamma\tilde{\mathbf A}^H(\tilde{\mathbf A}\boldsymbol\Gamma\tilde{\mathbf A}^H+\lambda'\mathbf I)^{-1}\mathbf X$",
       r"\textbf{4. SVD,} $\mathbf D=\boldsymbol\Gamma^{1/2}$, $\tilde{\mathbf A}\mathbf D=\mathbf U\operatorname{diag}(\varsigma_i)\mathbf V^H$: "
       r"$\displaystyle\mathbf B=\mathbf D\mathbf V\operatorname{diag}\Big(\frac{\varsigma_i}{\varsigma_i^2+\lambda'}\Big)\mathbf U^H\mathbf X$",
       r"\textbf{5. Reference code} (ported exactly): $\displaystyle\omega_i=\frac{\sqrt{\varsigma_i}}{\varsigma_i+\sqrt{\lambda_k}}$, "
       r"step 4's filter on $\sqrt{\varsigma_i}$, $\sqrt{\lambda_k}$.",
       r"\textbf{6. Rescale} (code): $\mathbf B\leftarrow\mathbf B\,\lVert\mathbf X\rVert_F/\lVert\tilde{\mathbf A}\mathbf B\rVert_F$, after scaling the input.",
       r"\textbf{7. Re-weight.} $\gamma_g\leftarrow\big(\tfrac1T\lVert\mathbf B_{g,:}\rVert_2^2\big)^{1-p_k/2}$; repeat: weak atoms fade, peaks remain."],
      ["MFOCUSS is ridge regression on a grid, re-weighted each pass.",
       f"Up to {MAX_IT} passes; λ is the main tuning knob.",
       "DU-MFOCUSS learns a per-layer schedule for λ and p (D8)."],
      ("What does p control?", "p near 0 approaches counting active rows: sparsest. p = 1 is the convex group lasso."),
      ["Ad", "Bm", "X", "fro", "lam", "p", "k", "g", "Bg", "lamp", "Gam", "gamma", "Dg", "UV", "vs", "i", "om", "T", "Id",
       "herm"])
    d("D8", "D8. Deep unfolding: DU-MFOCUSS", "Iterations become layers; a few numbers are learned",
      [r"\textbf{1. Unroll.} One MFOCUSS iteration = one layer; $K=%d$ layers in a row." % I.K_DU,
       r"\textbf{2. Learned shift.} $\displaystyle\Delta^{\lambda}_k=\Delta_{\max}\tanh\Big(\tfrac{1}{\Delta_{\max}}\sum_{b=0}^{%d}\vartheta^{\lambda}_b\cos\frac{\pi bk}{K-1}\Big)$; the same form for $\Delta^p_k$." % (N_BASIS - 1),
       r"\textbf{3. Apply.} $\operatorname{logit}\lambda_k=\operatorname{logit}\lambda^0_k+\Delta^{\lambda}_k$, $p_k$ likewise: both stay inside $(0,1)$.",
       r"\textbf{4. Zero start.} $\vartheta=0\Rightarrow\Delta=0\Rightarrow$ exactly MFOCUSS: DU starts at its baseline.",
       r"\textbf{5. Size.} %d coefficients $\times$ 2 shifts $\times$ %d regimes $=%d$ numbers." % (N_BASIS, N_REG, I.DU_PARAMS),
       r"\textbf{6. Training.} Pruning and peak picking give no useful gradient: CMA-ES searches $\vartheta$.",
       r"\textbf{7. Objective.} Mean RMS-GOSPA ratio to MFOCUSS, plus the largest ratio's excess over 1."],
      ["Unfolding keeps the algorithm: every layer is still an MFOCUSS step.",
       f"Against MFOCUSS: beats {rb[0]}, ties {rb[1]}, trails {rb[2]} of {NCELL} cells.",
       "A candidate is kept only if it trails MFOCUSS nowhere on validation."],
      ("Why a cosine basis?", f"A smooth schedule over {I.K_DU} layers from {N_BASIS} numbers per shift: little to overfit."),
      ["k", "K", "lam", "p", "lam0", "dlam", "dmax", "logit", "vth", "pic"])
    d("D9", "D9. The transformer (1 of 2): tokens and encoder", "From the snapshots to the encoder's memory",
      [r"\textbf{1. Tokens.} $\displaystyle\mathbf z_n=\frac{[\operatorname{Re}\hat{\mathbf R}_{n,:}\ \operatorname{Im}\hat{\mathbf R}_{n,:}]}{\lVert\hat{\mathbf R}\rVert_F},\ n\le N;\quad"
       r"\mathbf z_{N+t}=\frac{[\operatorname{Re}\mathbf x_t^T\ \operatorname{Im}\mathbf x_t^T]}{\lVert\mathbf X\rVert_F}$",
       r"\textbf{2. Embed.} $\mathbf H\leftarrow\operatorname{LN}(\mathbf Z\mathbf W_{\mathrm{in}})+\mathbf P_{\mathrm{pos}}$",
       r"\textbf{3. One head.} $\displaystyle\operatorname{softmax}\Big(\frac{(\mathbf H\mathbf W_Q)(\mathbf H\mathbf W_K)^T}{\sqrt{d_h}}\Big)\mathbf H\mathbf W_V$",
       r"\textbf{4. Encoder layer.} $\mathbf H\leftarrow\operatorname{LN}(\mathbf H+\operatorname{MHA}(\mathbf H)),\ \ \mathbf H\leftarrow\operatorname{LN}(\mathbf H+\operatorname{FFN}(\mathbf H))$"],
      ["Covariance rows give second order; snapshots keep the phases.",
       "Position embeddings: sensor identity matters on a measured array.",
       "Each token is normalised: the network never sees absolute power."],
      ("Why a transformer for 13 tokens?", "One layer relates every sensor and snapshot pair. With d = 32 it stays small."),
      ["zn", "nel", "R", "xt", "X", "fro", "N", "T", "Hm", "Z", "Win", "Ppos", "LN", "Wqkv", "dh", "MHA", "FFN", "d",
       "transp"])
    d("D9b", "D9. The transformer (2 of 2): decoder and heads", "One query per source; an angle and its spread",
      [r"\textbf{5. Decoder.} $[\mathbf d_1\cdots\mathbf d_M]=\operatorname{Decoder}([\mathbf q_1\cdots\mathbf q_M],\mathbf H)$: one learned query per source.",
       r"\textbf{6. Heads.} $\mu_m=%g^\circ\tanh(\mathbf v^T\mathbf d_m),\ \ \sigma_m=\sigma_{\mathrm{lo}}"
       r"\big(\sigma_{\mathrm{hi}}/\sigma_{\mathrm{lo}}\big)^{\operatorname{sigmoid}(\mathbf v_\sigma^T\mathbf d_m)}$" % CONE,
       r"\textbf{7. Size.} $d=%d$; %d encoder + %d decoder layers: %s weights." % (I.D, I.N_ENC, I.N_DEC, f"{I.N_LEARNED:,}".replace(",", "{,}"))],
      ["tanh keeps every angle inside the cone.",
       "σ moves on a log scale between its limits: it spans orders of magnitude.",
       "Output order: the angle loss takes the best source order."],
      ("How do you match outputs to true sources?", "The loss takes the best assignment (RMSPE over orders). Outputs are sorted at the end."),
      ["dm", "qm", "Hm", "M", "mu", "sig", "vh", "sl", "m", "d", "transp"])
    d("D10", "D10. Training the uncertainty σ", "A Gaussian NLL on the detached residual",
      [r"\textbf{1. Error model.} $\theta^\ast_m\mid\mathbf X\ \sim\ \mathcal N(\mu_m,\sigma_m^2)$",
       r"\textbf{2. Loss.} $\displaystyle\mathcal L_{\mathrm{NLL}}=\ln\sigma_m+\frac{r_m^2}{2\sigma_m^2},\qquad r_m=\operatorname{sg}(\mu_m)-\theta^\ast_m$",
       r"\textbf{3. Minimiser.} $\displaystyle\frac{\partial\mathcal L_{\mathrm{NLL}}}{\partial\sigma_m}=\frac1{\sigma_m}-\frac{r_m^2}{\sigma_m^3}=0"
       r"\ \Rightarrow\ \sigma_m^2=r_m^2$",
       r"\textbf{4. Over the data.} $\sigma_m^2(\mathbf X)\to\mathbb E[r_m^2\mid\mathbf X]$: the expected squared error for this input.",
       r"\textbf{5. Total.} $\mathcal L=\mathcal L_{\mathrm{angle}}(\boldsymbol\mu)+\mathcal L_{\mathrm{NLL}}+\mathcal L_{\mathrm{count}}$ (set weights).",
       r"\textbf{6. Why} $\operatorname{sg}$: the NLL's gradient on $\mu_m$ is scaled by $1/\sigma_m^2$; hard scenes would count less.",
       r"\textbf{7. Range.} $\sigma_{\mathrm{lo}}\le\sigma_m\le\sigma_{\mathrm{hi}}$ by the head's form (D9, step 6)."],
      ["σ becomes the prior's width in the MAP search (D11).",
       "Calibrated σ = the right trust for each scene.",
       "The count head exists but is unused: the count is given."],
      ("Why not dropout or ensembles for uncertainty?", "One forward pass and no extra weights. The NLL ties σ to the actual error."),
      ["tstar", "X", "Ngauss", "mu", "sig", "LNLL", "rm", "sg", "Ex", "Lang", "Lcnt", "sl", "m"])
    d("D11", "D11. The MAP readout", "Bayes with a tempered likelihood: the network's prior meets the fit",
      [r"\textbf{1. Posterior.} $\ln p(\boldsymbol\theta\mid\mathbf X)=\beta\,\ell(\boldsymbol\theta)+\sum_m\ln\mathcal N(\theta_m;\mu_m,\sigma_m^2)+\mathrm{const}$".replace(
          r"\ln p(\boldsymbol\theta\mid\mathbf X)", r"\ln(\mathrm{posterior})"),
       r"\textbf{2. Likelihood} (D3, step 5): $\ell(\boldsymbol\theta)=-NT\ln\operatorname{tr}[\mathbf P_A^\perp(\boldsymbol\theta)\hat{\mathbf R}]+\mathrm{const}$",
       r"\textbf{3. MAP.} $\displaystyle\hat{\boldsymbol\theta}=\arg\min_{\boldsymbol\theta}\ \beta NT\ln\operatorname{tr}\big[\mathbf P_A^\perp\hat{\mathbf R}\big]"
       r"+\sum_m\frac{(\theta_m-\mu_m)^2}{2\sigma_m^2}$",
       r"\textbf{4. Limits.} $\beta\to\infty$: ML near $\boldsymbol\mu$. \ $\beta\to0$: the network's $\boldsymbol\mu$.",
       r"\textbf{5. Coherence.} $\mathbf P=\mathbf A^{+}\hat{\mathbf R}\mathbf A^{+H}$ at $\boldsymbol\mu$,\ $\rho=|P_{12}|/\sqrt{P_{11}P_{22}}$,\ "
       r"$\beta=\beta_{\mathrm{inc}}^{\,1-\rho}\beta_{\mathrm{coh}}^{\,\rho}$",
       r"\textbf{6. Search.} $%g^\circ$ grid, $|\theta_m-\mu_m|\le\min(6^\circ,\kappa\sigma_m)$; one source: the whole cone." % GRID,
       r"\textbf{7. Tuned on validation} (synthetic weights): $\beta_{\mathrm{single}}=%g$, $\beta_{\mathrm{inc}}=%g$, "
       r"$\beta_{\mathrm{coh}}=%g$, $\kappa=%g$." % (BETA["beta_single"], BETA["beta_pair_inc"], BETA["beta_pair_coh"], BETA["kappa"])],
      ["The network picks the lobe; the likelihood places the angle.",
       ("Here β rises with coherence: coherent-looking pairs lean on the fit more." if BETA["beta_pair_coh"] > BETA["beta_pair_inc"]
        else "Here β falls with coherence: coherent-looking pairs lean on the network more."),
       "β's direction came from validation, not theory."],
      ("Is this just ML with extra steps?", f"Joint ML alone: {pair(ML_2D):.2f}° two-source error. Lite: {pair(LITE):.2f}°. "
                                            "The prior stops wrong-lobe picks."),
      ["beta", "ell", "thv", "X", "Ngauss", "mu", "sig", "N", "T", "Pp", "R", "thatv", "Pls", "Apinv", "rho", "Pab", "bb",
       "bs", "kap", "m", "herm"])
    lite_dfm = h2h(LITE, DFM)
    d("D12", "D12. The scores and the paired bootstrap", "How a cell is scored and ranked, and how two methods are compared",
      [r"\textbf{1. GOSPA.} $\displaystyle\mathrm{GOSPA}=\Big(\min_{\Pi}\sum_{m}\min\big(|\hat\theta_{\Pi(m)}-\theta^\ast_m|,c\big)^2"
       r"+\frac{c^2}{2}|M-\hat M|\Big)^{1/2}$",
       r"\textbf{2. A missing angle} costs $c/\sqrt2=%.1f^\circ$; here $c=%g^\circ$." % (GC / np.sqrt(2), GC),
       r"\textbf{3. Cell score.} $\displaystyle\mathcal G_1=\Big(\frac{1}{%d}\sum_{\mathrm{scenes}}\mathrm{GOSPA}^2\Big)^{1/2}$ for method 1; $\mathcal G_2$ alike." % NSC,
       r"\textbf{4. Paired resample.} Draw %d scene indices with replacement, the same for both methods; %s times." % (NSC, f"{B._BOOT:,}".replace(",", "{,}")),
       r"\textbf{5. Verdict.} 95\,\% interval of $\mathcal G^\star_1-\mathcal G^\star_2$: below 0 beats, above 0 trails, else ties.",
       r"\textbf{6. Rank.} The mean of a method's $\mathcal G_1$ over the %d two-source cells; lower first." % N_PAIR_CELLS,
       r"\textbf{7. MAP.} $\displaystyle\mathrm{MAP}=\frac{1}{|\mathcal S|}\sum_{m\in\mathcal S}\max\Big(0,\,1-\frac{\mathrm{err}_m}"
       r"{c_{\mathrm{MAP}}}\Big)$, $c_{\mathrm{MAP}}=%g^\circ$; higher is better." % S.MAP_BUDGET_DEG,
       r"\textbf{8. RMS, MD.} $\displaystyle\mathrm{RMS}=\Big(\frac{1}{|\mathcal D|}\sum_{m\in\mathcal D}\mathrm{err}_m^2\Big)^{1/2},"
       r"\quad\mathrm{MD}=1-\frac{|\mathcal D|}{|\mathcal S|}$"],
      ["Pairing removes scene difficulty from the comparison.",
       f"A tie is a real outcome: {lite_dfm[1]} of {NCELL} for Lite vs DoAFormer.",
       "The top 3 were re-run on held-out seeds.",
       "MAP, RMS and MD sit beside GOSPA; they never set the rank."],
      ("Why not mean ± standard deviation?", "Scenes are shared, so a paired test is more sensitive. Capped errors are not Gaussian."),
      ["Pi", "m", "that", "tstar", "c", "M", "Mhat", "calG", "star", "err", "calS", "calD", "cmap"])


def d_map():
    sl = new("D. Derivations: what each one proves", "DUNCS", "Click a row's number to jump", part="D", key="D")
    used = {"D1": "every method", "D2": "why it is hard", "D3": "ML-2D, refinement, Lite", "D4": "the refinement",
            "D5": "MUSIC, SubspaceNet", "D6": "the CRLB row", "D7": "MFOCUSS, DU", "D8": "DU-MFOCUSS",
            "D9": "DoAFormer, Lite (2 slides)", "D10": "Lite's σ", "D11": "Lite, DoAFormer, DU's prior", "D12": "every table"}
    for k, dv in enumerate([dv for dv in DERIV if not dv["key"].endswith("b")]):
        x, y = (0.5, 1.2 + k * 0.5) if k < 6 else (6.85, 1.2 + (k - 6) * 0.5)
        link(sl, x, y, 0.75, 0.4, dv["key"], dv["key"], C.C_ACC("DUNCS"), size=12, bold=True)
        A.text(sl, x + 0.85, y + 0.02, 5.2, 0.42, f"{dv['title'].split('. ', 1)[1].split(' (1 of')[0]}: {used[dv['key']]}", size=13)
    A.bullets(sl, 0.5, 4.5, 12.3, 2.8, [
        ("Each slide:", "steps on the left; what to say and a trap question on the right."),
        ("Practice:", "cover the steps and re-derive them on paper."),
        ("Symbols:", "one meaning per symbol in the whole deck; each slide has its legend.")], size=15)
    A.notes(sl, "Equations are checked against the code: the bench's CRB function (D6), the MFOCUSS port's SVD step "
                "(D7 step 5), the Lite model (D9-D11), the bench ranking (D12).")


def d_slide(dv):
    sl = new(dv["title"], "DUNCS", dv["sub"], part="D", key=dv["key"])
    y = eq_lines(sl, dv["steps"], LX, TOP, LW, pt=STEP_PT, gap=0.16, what=dv["key"])
    items = [("Say:" if i == 0 else "", s) for i, s in enumerate(dv["say"])] + [("Trap:", dv["trap"][0]), ("Answer:", dv["trap"][1])]
    A.bullets(sl, RX, TOP, RW, 3.6, items, size=12)
    yr = TOP + A.bul_need(RW, items, 12) + 0.1
    legend_in(sl, dv["syms"], [(LX, y + 0.1, LW, BOTTOM - y - 0.1), (RX, yr, RW, BOTTOM - yr)])
    A.notes(sl, "Re-derive these steps from memory, then say the right column aloud.")


# ================================================================ Part E: trade-offs
def e_table():
    sl = new("E1. The decision table", "Results", "Every algorithm on the criteria that decided; green = best",
             part="E", key="E")
    rows = [["Algorithm", "Family", "Two src", "One src", "Multipath", "Synth→Sim", "MAP %", "RMS °", "MD %", "ms/scene",
             "Learned"]]
    for m in I.RANK:
        w = WEIGHTS.get(m)
        rows.append([NAME(m), gen(I.KIND[m]), f"{pair(m):.2f}", f"{single(m):.2f}", f"{mp_mean(m):.2f}",
                     f"{col_pair(m, 'Synth→Sim'):.2f}", f"{p_map(m):.1f}", f"{p_rms(m):.2f}", f"{p_md(m):.1f}",
                     f"{ms(m):.1f}" if m in TKEY else "--",
                     ("none" if not w else f"{kb(w):.1f} kB" if kb(w) < 1e3 else f"{kb(w) / 1e3:.2f} MB")])
    heat_table(sl, 0.35, 1.15, 12.6, rows, [2.45, 2.35, 0.8, 0.8, 1.0, 1.05, 0.8, 0.8, 0.75, 0.9, 0.9],
               [(2, True, 2), (3, True, 2), (4, True, 2), (5, True, 2), (6, False, 1), (7, True, 2), (8, True, 1),
                (9, True, 1)], size=11,
               head_fill=B.THEMES["Results"][0])
    A.bullets(sl, 0.5, 5.35, 12.3, 1.9, [
        "Errors: GOSPA in degrees, means over cells. Multipath: both separations, all columns.",
        "MAP, RMS, MD: two-source means. MAP: higher is better; the rest: lower.",
        "Synth→Sim: trained on clean scenes, tested on scenes with reflections (two sources).",
        "Time: one scene at a time, this laptop, deployed setting. Learned: float32 weights."], size=13)
    A.notes(sl, "Sources: eval_150.json via build_impl_deck; timing.json (deck/explorer/parity.py); net_cost.json.")


def e_where():
    sl = new("E2. Where the top 3 win", "Results", f"Per scenario and column, with the CRLB reference; {NSC} scenes per point",
             part="E")
    with plt.rc_context({"text.usetex": False}):
        png = I.chart_top3()
    sl.shapes.add_picture(str(png), Inches(0.3), Inches(1.15), Inches(8.9))
    tb = h2h(DFM, DU)
    A.bullets(sl, 9.4, 1.2, 3.6, 6.0, [
        "One source: all three equal.",
        f"Pairs: the two transformers lead; DoAFormer beats DU in {tb[0]} of {NCELL}.",
        f"Lite trails DoAFormer in {len(TRAIL_CELLS)} cells.",
        "Dashed: CRLB × √M, a reference on GOSPA's scale (D6)."], size=14)
    A.notes(sl, "Chart: build_impl_deck.chart_top3 (the implementation deck's figure).")


WHY_NOT = [
    (DFM, "most accurate: GOSPA {pair:.2f}°, MAP {map:.1f} %", "{mem} of weights; {ratio:.0f}× Lite", "ties Lite in {tie} of 15; memory decided"),
    (DU, "{w} learned numbers; {du_vs_mft}", "two sources {pair:.2f}° vs Lite {lite:.2f}°", "Lite beats it in {lb} of 15 cells"),
    (SSN, "learned covariance, then MUSIC + refinement", "misses {md:.1f} % of sources; {pair:.2f}°", "Lite beats it in {lb} of 15 cells"),
    (MFT, "no training; λ and p set per scene", "a (λ, p) estimator to fit; {pair:.2f}°", "Lite beats it in {lb} of 15 cells"),
    (BASE, "no training; sparse spectrum", "regularisation tuning; {pair:.2f}°", "Lite beats it in {lb} of 15 cells"),
    (ML_2D, "exact joint ML", "{ms:.0f} ms per scene; no prior", "Lite beats it in {lb} of 15 cells"),
    (IAA, "no hyper-parameters", "{ms:.0f} ms per scene; {pair:.2f}°", "Lite beats it in {lb} of 15 cells"),
    (MUSIC_ROW, "fastest subspace method: {ms:.1f} ms", "coherence breaks the subspace", "Lite beats it in {lb} of 15 cells"),
    (ML_BS, "fastest: {ms:.1f} ms", "one lobe holds both sources: {pair:.2f}°", "Lite beats it in {lb} of 15 cells"),
    (RAW, "the legacy baseline", "no refinement: {pair:.2f}°", "Lite beats it in {lb} of 15 cells"),
]


def e_whynot():
    vals = []
    for m, best, cost, why in WHY_NOT:
        w = WEIGHTS.get(m, 0)
        kw = dict(map=p_map(m), md=p_md(m), mem=(f"{kb(w) / 1e3:.2f} MB" if w and kb(w) >= 1e3 else f"{kb(w):.1f} kB"),
                  ratio=(w / I.N_LEARNED if w else 0), tie=h2h(LITE, m)[1], w=w, pair=pair(m), lite=pair(LITE),
                  lb=h2h(LITE, m)[0], ms=(ms(m) if m in TKEY else float("nan")),
                  du_vs_mft=("never trails MFOCUSS tuned" if not h2h(DU, MFT)[2]
                             else f"trails MFOCUSS tuned in {h2h(DU, MFT)[2]} of 15"))
        vals.append([NAME(m), best.format(**kw), cost.format(**kw), why.format(**kw)])
    for k, part in enumerate((vals[:5], vals[5:])):
        sl = new(f"E{3 + k}. Why not the others ({k + 1} of 2)", "Results", "Best at, costs, and why it was not chosen",
                 part="E")
        C.table(sl, 0.4, 1.2, 12.5, [["Algorithm", "Best at", "Costs", "Why not chosen"]] + part, [3.0, 3.4, 3.1, 3.0],
                size=13, head_fill=B.THEMES["Results"][0])
        A.notes(sl, "Every number is computed: head-to-heads from build_impl_deck.H2H, times from timing.json.")


def e_rule():
    sl = new("E5. How I decided", "Results", "Criteria in order; the rule that picked Lite", part="E")
    A.bullets(sl, 0.6, 1.25, 6.0, 6.0, [
        ("1. Accuracy:", "two-source GOSPA; MAP, RMS and MD beside it."),
        ("2. Robustness:", "held-out seeds; the Synth→Sim column."),
        ("3. Memory:", "weights the target must store."),
        ("4. Run time:", "per scene, the search included."),
        ("5. Risk:", "simple operations: matrix products, softmax, a small grid search.")], size=16)
    B._add_card(sl, 6.9, 1.25, 6.0, 5.9, line=C.C_ACC("Results"))
    A.text(sl, 7.1, 1.35, 5.6, 0.45, "The rule", size=17, bold=True, color=C.C_ACC("Results"))
    A.bullets(sl, 7.1, 1.9, 5.6, 5.1, [
        "Take the top tier: rows that lose only to the leader.",
        "Within it, take the smallest model.",
        f"Lite loses only to DoAFormer, in {len(TRAIL_CELLS)} cells." if set(LOST_TO) == {DFM}
        else f"Lite loses to: {', '.join(NAME(b) for b in LOST_TO)}.",
        f"Lite is {I.DF_PARAMS / I.N_LEARNED:.0f}× smaller: so Lite."], size=15)
    A.notes(sl, "Say the rule before the answer: it shows a principled decision, not a preference.")


# ================================================================ Part F: questions and answers
def qa_cards():
    lite_gap = col_pair(LITE, "Synth→Sim") - col_pair(LITE, "Sim→Sim")
    rec = _train_recipe()
    gold = json.loads(GOLDEN.read_text(encoding="utf-8"))
    gold_cells = len(gold["cells"])
    b, t, tr = h2h(LITE, DFM)
    return [
        ("Fundamentals", [
            ("What limits resolution here?", [f"Aperture {AP / WL:.2f} wavelengths: −3 dB beam {W3:.0f}°.",
                                               "Pairs need model-based super-resolution."]),
            ("Why does MUSIC fail on multipath?", ["Coherent paths make the source covariance rank-deficient.",
                                                   "The steering vectors leave the signal subspace (D5)."]),
            ("ML versus MUSIC?", ["ML fits the data directly and survives coherence. It costs a search.",
                                  "MUSIC is fast but needs full rank and good subspaces."]),
            ("What is the CRB? Can you beat it?", ["A floor on unbiased error variance.",
                                                    "Biased estimators, like a learned prior, can go below it."]),
            ("Why do snapshots matter?", [f"With {T_SN} snapshots the covariance is noisy.",
                                          "Eigenvectors scatter at low SNR; ML uses all data."]),
            ("Why is the measured steering important?", ["Element patterns and coupling break the ideal formula.",
                                                          "All methods use the table: no model mismatch."])]),
        ("Design choices", [
            ("Why give the count to every method?", ["It isolates angle accuracy from detection.",
                                                      "Count estimation is a separate, open stage."]),
            ("Why GOSPA?", ["One number for error and misses.", f"Errors capped at {GC:g}°; a missing angle costs {GC / np.sqrt(2):.1f}°."]),
            ("How did you avoid tuning on the test set?", ["Tuning on separate dev seeds; the bench untouched.",
                                                            "Top 3 re-run on fresh held-out seeds."]),
            ("How do you know the baselines are right?", ["Exact ports of the reference MATLAB code.",
                                                           "Parity checked scene by scene."]),
            ("Why Lite and not DoAFormer?", [f"Ties {t}, trails {tr} of {NCELL} cells.",
                                             f"{I.DF_PARAMS / I.N_LEARNED:.0f}× fewer weights: {kb(I.N_LEARNED):.0f} kB."]),
            ("Why not the joint ML everywhere?", [f"{ms(ML_2D):.0f} ms per scene: {ms(ML_2D) / ms(LITE):.0f}× Lite.",
                                                  f"No prior: ranks {I.rank_txt(ML_2D)}."])]),
        ("Learning", [
            ("What does the network add over ML?", ["A prior that picks the right lobe.",
                                                    "The fit then places the angle within its spread."]),
            ("How is the spread trained?", ["Gaussian NLL on the detached residual.",
                                             "Its square tends to the expected squared error (D10)."]),
            ("Why detach the residual?", ["The NLL's gradient on the angle scales by one over the variance.",
                                           "Hard scenes would count less."]),
            ("Why a transformer?", [f"Attention over {N_EL + T_SN} sensor and snapshot tokens.",
                                    f"Width {I.D} keeps it at {kb(I.N_LEARNED):.0f} kB."]),
            ("What is deep unfolding?", ["Iterations become layers with learned parameters.",
                                         f"DU-MFOCUSS: {I.DU_PARAMS} numbers on MFOCUSS tuned's schedule."]),
            ("Synthetic-to-sim gap?", [f"Lite, trained synthetic, tested sim: {lite_gap:+.2f}° vs sim-trained.",
                                        "Mixing sim data into training is the next step."])]),
        ("Engineering and you", [
            ("Run time?", [f"One CPU thread: {LITE_CPU:.1f} ms per two-source scene, search included.",
                           f"The network alone: {NET_CPU:.1f} ms; the search is the rest."]),
            ("Memory?", [f"{I.N_LEARNED:,} float32 weights = {kb(I.N_LEARNED):.0f} kB.",
                         f"DoAFormer: {kb(I.DF_PARAMS) / 1e3:.2f} MB."]),
            ("How would you port it?", ["Network: matrix products, LayerNorm, softmax.",
                                        "Search: a small grid with closed-form 2 × 2 projections."]),
            ("Hardest bug?", [f"SNR per array vs per element: {ARR_DB:.1f} dB apart.",
                              "Found by matching the reference's numbers."]),
            ("A mistake you made?", ["A design probe used test scenes.", "I added held-out seeds and re-confirmed every claim."]),
            ("What next?", ["Source-count estimation and real recordings.", "A fixed-point port with an error budget."])]),
        ("Curveballs", [
            ("More than two sources?", ["Retrain: the decoder has one query per source.",
                                        "The local search grows with the count."]),
            ("What if the array drifts out of calibration?", ["The measured table absorbs static errors only.",
                                                              "Recalibrate, or train on perturbed tables."]),
            ("Wideband signals?", ["The model assumes a delay is a phase: narrowband.",
                                   "Wideband: split into frequency bins, or model the delays."]),
            ("Why not classify on an angle grid?", ["Grid classes cap resolution at the grid step.",
                                                    "Angles plus the fit give sub-grid estimates."]),
            ("How would you estimate the count?", ["Eigenvalue tests such as MDL, or the network's unused count head.",
                                                   "Then score detection and angles together."]),
            ("Why is one source equal for all methods?", [f"Every refined row ends at the ML peak: ≈ {single(LITE):.2f}°.",
                                                          "So pairs decide the ranking."])]),
        ("In depth", [
            ("How did you train it?", [f"{rec['n_train']:,} generated scenes; {rec['opt']}, {rec['epochs']} epochs.",
                                       "Angle loss in the best order, plus the spread's NLL (B6)."]),
            ("What else did you try?", ["Swin-style windows trailed Lite; capsules mostly tied it.",
                                        "Wider ranges and gates gave nothing (E6)."]),
            ("When does it fail?", ["When noise and echoes make a wrong pair fit better.",
                                    "Then every likelihood method lands there, near the CRB (E7)."]),
            ("Did you test on real recordings?", ["Early field data found a bug: no frequency input across the band.",
                                                  "Fixed then; today's models are not re-scored on it yet."]),
            ("Why not ESPRIT or root-MUSIC?", ["Both need the ideal array: shift invariance, polynomial roots.",
                                               "The measured table breaks it: ~10° phase, ~13 % gain spread."]),
            ("How do you stop regressions?", [f"A golden run: {len(gold['rows'])} algorithms × {gold_cells} cells, "
                                              "re-run nightly.",
                                              "Any changed estimate fails unless registered first as intended."])]),
    ]


def qa_slide(k, title, cards):
    sl = new(f"F{k}. {title}", "Final", "Answer aloud first; then check the card", part="F",
             key="F" if k == 1 else None)
    acc = C.C_ACC("Final")
    for i, (q, ans) in enumerate(cards):
        x, y = (0.4, 6.75)[i % 2], 1.15 + (i // 2) * 2.08
        B._add_card(sl, x, y, CARD_W, CARD_H - 0.1, line=acc)
        A.text(sl, x + 0.15, y + 0.06, CARD_W - 0.3, 0.45, q, size=14, bold=True, color=acc)
        A.bullets(sl, x + 0.15, y + 0.55, CARD_W - 0.3, CARD_H - 0.7, ans, size=13)
    A.notes(sl, "Cover the cards; answer each aloud in under 30 s.")


# ================================================================ Part G: cheat sheet
def g_numbers():
    sl = new("G1. Numbers to memorise", "Code", "All read from the bench files at build time", part="G", key="G")
    setup = [["Setup", "Value"],
             ["Array", f"{N_EL} elements, " + (f"{SP / WL:.2f} wavelengths apart" if SAN else f"{SP:.2f} m apart")],
             ["Carrier", "VHF"] if SAN else ["Carrier, wavelength", f"150 MHz, {WL:.2f} m"],
             ["Aperture, beam", f"{AP / WL:.2f} wavelengths; beam {W3:.0f}° (−3 dB)"],
             ["Snapshots, SNR", f"{T_SN}; {SNR_LO:g}–{SNR_HI:g} dB per element"],
             ["Pairs", f"{GAP_LO:g}–{SEP_HI:g}° apart; multipath correlation {RHO:g}"],
             ["Bench", f"{NCELL} cells × {NSC} scenes = {NCELL * NSC:,}"],
             ["Scoring", f"GOSPA, cap {GC:g}°; bootstrap {B._BOOT:,}, 95 %"]]
    res = [["Result", "Value"],
           ["Lite, two sources", f"{pair(LITE):.2f}°"],
           ["DoAFormer", f"{pair(DFM):.2f}°"],
           ["DU-MFOCUSS", f"{pair(DU):.2f}°"],
           [NAME(BASE), f"{pair(BASE):.2f}°"],
           [NAME(RAW), f"{pair(RAW):.2f}°"],
           ["One source, refined rows", f"≈ {single(LITE):.2f}°"],
           ["Lite size", f"{I.N_LEARNED:,} weights, {kb(I.N_LEARNED):.0f} kB"],
           ["DoAFormer size", f"{I.DF_PARAMS:,} weights, {kb(I.DF_PARAMS) / 1e3:.2f} MB"],
           ["Lite time", f"{ms(LITE):.1f} ms / scene"],
           ["Lite vs DoAFormer", "beats {0}, ties {1}, trails {2}".format(*h2h(LITE, DFM))]]
    C.table(sl, 0.4, 1.2, 6.1, setup, [2.3, 3.8], size=13, head_fill=B.THEMES["Code"][0])
    C.table(sl, 6.8, 1.2, 6.1, res, [2.9, 3.2], size=13, head_fill=B.THEMES["Code"][0])
    A.notes(sl, "Memorise the left table first: interviewers probe the setup more than the results.")


def g_ten():
    sl = new("G2. If you remember only ten things", "Code", "Read this last, the morning of the interview", part="G")
    A.bullets(sl, 0.6, 1.2, 12.2, 6.1, [
        ("1.", f"Small array: −3 dB beam {W3:.0f}°; pairs are {GAP_LO:g}–{SEP_HI:g}° apart."),
        ("2.", "Coherent multipath starves the second signal eigenvalue: MUSIC suffers, ML does not."),
        ("3.", "Deterministic ML minimises the power left off the steering vectors. Lite's readout uses its log."),
        ("4.", "The network proposes an angle and a spread. The MAP search fits within that spread."),
        ("5.", "The spread is trained by a Gaussian NLL on the detached residual."),
        ("6.", f"DU-MFOCUSS: {I.DU_PARAMS} learned numbers, CMA-ES, starts as MFOCUSS tuned."),
        ("7.", f"Ranking by two-source GOSPA: DoAFormer {pair(DFM):.2f}°, Lite {pair(LITE):.2f}°."),
        ("8.", f"Lite ties DoAFormer in {h2h(LITE, DFM)[1]} of {NCELL} cells with {I.DF_PARAMS / I.N_LEARNED:.0f}× fewer weights."),
        ("9.", "Below the CRB is possible: the prior is biased, errors are capped."),
        ("10.", "Rigour: exact reference ports, paired bootstrap, held-out seeds.")], size=17)
    A.notes(sl, "Ten sentences. If you can say each without looking, you are ready.")


# ================================================================ checks and build
def _check_symbols():
    """The keys this deck redefines must not appear in the reused Part C sections."""
    for _, key in PART_C:
        a = A.ALGS[key]
        ks = set(a["diag_syms"]) | set(a["pseudo_syms"])
        for b in a["blocks"]:
            ks |= set(b["syms"])
        clash = ks & set(OVERRIDDEN)
        assert not clash, f"section {key} shows {clash}, which this deck redefines"
    for dv in DERIV:
        missing = [k for k in dv["syms"] if k not in A.SYM]
        assert not missing, f"{dv['key']}: no legend entry for {missing}"


def _scan_names(prs):
    bad = []
    part = dict(PART_OF)
    for i, sl in enumerate(prs.slides, 1):
        if part.get(i) == "C":
            continue
        if sl.has_notes_slide:
            nt = sl.notes_slide.notes_text_frame.text
            for w in FORBIDDEN:
                if w.lower() in nt.lower():
                    bad.append((i, f"notes: {w}", nt[:60]))
        for sh in sl.shapes:
            if sh.has_text_frame:
                txt = sh.text_frame.text
            elif sh.has_table:
                txt = " ".join(c.text for r in sh.table.rows for c in r.cells)
            else:
                continue
            for w in FORBIDDEN:
                if w in txt:
                    bad.append((i, w, txt[:60]))
    return bad


SAN_TEXT = []                    # every equation source and plot string this process draws (sanitized variant)
SAN_PNG = set()                  # the equation images rendered from sanitized sources


def _san_setup():
    """Before anything is drawn: sanitize equations and plot text, read the redrawn plots, refuse any other image."""
    Z.check_fresh()
    Z.hook_text(SAN_TEXT)
    tex = A.tex_png

    def tex_png(s, pt):
        s = Z.san(s)
        SAN_TEXT.append(s)
        png = tex(s, pt)
        SAN_PNG.add(Path(png).resolve())
        return png
    A.tex_png = tex_png
    A.FIGS = Z.JOBS["algo"][1]
    B._DU_WHY_FIG, B._PRX_FIG = Z.JOBS["duwhy"][1], Z.JOBS["prx"][1]
    C.FIG = Z.SAN_PLOTS / "compact"
    C.FIG.mkdir(parents=True, exist_ok=True)
    from pptx.shapes.shapetree import SlideShapes
    add = SlideShapes.add_picture

    def add_picture(self, image_file, *a, **k):
        p = Path(image_file).resolve()
        ok = p in SAN_PNG or Z.SAN_PLOTS.resolve() in p.parents or FIGD.resolve() in p.parents
        assert ok, f"sanitized deck: image not redrawn with sanitized text: {p}"
        return add(self, image_file, *a, **k)
    SlideShapes.add_picture = add_picture


def _frames(shapes):
    for sh in shapes:
        if sh.shape_type == 6:                       # a group
            yield from _frames(sh.shapes)
        elif sh.has_text_frame:
            yield sh.text_frame
        elif getattr(sh, "has_table", False) and sh.has_table:
            for r in sh.table.rows:
                for c in r.cells:
                    yield c.text_frame


def _san_pass(prs):
    """Sanitize every text run, clear the notes and the file properties; return the leak check's hits."""
    items = []
    for i, sl in enumerate(prs.slides, 1):
        for tf in _frames(sl.shapes):
            for p in tf.paragraphs:
                for r in p.runs:
                    r.text = Z.san(r.text)
                items.append((f"slide {i}", p.text))
        if sl.has_notes_slide:
            sl.notes_slide.notes_text_frame.text = ""
            items.append((f"slide {i} notes", sl.notes_slide.notes_text_frame.text))
    cp = prs.core_properties
    cp.author = cp.last_modified_by = cp.comments = cp.title = cp.subject = cp.keywords = ""
    items += [("properties", str(getattr(cp, k) or "")) for k in ("author", "last_modified_by", "comments", "title",
                                                                    "subject", "keywords", "category")]
    items += [("equation or plot text", t) for t in SAN_TEXT] + Z.image_text()
    notes_ref = [w for w, t in items if "in the notes" in t]
    assert not notes_ref, f"sanitized deck has no notes, yet these slides point to them: {notes_ref}"
    return Z.leaks(items), len(items)


def main():
    if VARIANT is None:
        import subprocess
        for v in VARIANTS:
            subprocess.run([sys.executable, __file__, v], check=True)
        return
    if SAN:
        _san_setup()
    B.prs = Presentation()
    B.prs.slide_width, B.prs.slide_height = Inches(B.SLIDE_W), Inches(B.SLIDE_H)
    global W3
    beam_png, w3 = fig_beam()
    W3 = w3
    cost_png, front = fig_cost()
    A.build_algs()
    build_derivations()
    _check_symbols()
    if not SAN:
        global DEEP
        import interview_deep as DEEP
        DEEP.init(sys.modules[__name__])
    s_title(); s_agenda()
    mark = (lambda name: DEEP.mark(name, B.prs.slides[-1])) if DEEP else (lambda name: None)
    a_pitch(); a_problem(); a_hard(beam_png, w3); a_model(); mark("model"); a_families(); a_bench(); mark("bench"); a_rank()
    a_cost(cost_png, front); a_lite(); a_map(A.FIGS / "lite_5.png"); mark("map"); a_why(); a_validation(); a_limits()
    a_takeaways()
    b_system(); b_families(); b_lite(); b_du(); b_eval(); b_train()
    c_intro(); c_sections()
    d_map()
    for dv in DERIV:
        d_slide(dv)
        if DEEP:
            DEEP.after(dv["key"])
    e_table(); e_where(); e_whynot(); e_rule(); e_tried()
    hard_png, hard = fig_hard()
    e_fails(hard_png, hard)
    for k, (title, cards) in enumerate(qa_cards(), 1):
        qa_slide(k, title, cards)
    g_numbers(); g_ten()
    if DEEP:
        DEEP.finish()
    for sh, key in LINKS:
        sh.click_action.target_slide = ANCH[key]
    bad = _scan_names(B.prs)
    assert not bad, f"internal names outside Part C: {bad}"
    if SAN:
        hits, n = _san_pass(B.prs)
        for h in hits[:200]:
            print("LEAK %s  /%s/  ...%s..." % h)
        assert not hits, f"sanitized deck: {len(hits)} leak hits"
        print(f"leak check: {n} strings, 0 hits")
    out = OUT
    if (OUT.parent / f"~${OUT.name}").exists():
        out = REPO / f"data/simulations/Plots/interview/{OUT.stem}_preview.pptx"
        print(f"{OUT.name} is open in PowerPoint: writing {out}")
    pptx_runs.run_level_fonts(B.prs)   # every viewer: paragraph defaults onto the runs
    B.prs.save(out)
    print(f"SAVED {out} ({len(B.prs.slides)} slides); beam -3 dB width {w3:.1f} deg; Pareto front {front}")
    for s in A.SCALE_LOG:
        print("LAYOUT", s)


if __name__ == "__main__":
    main()
