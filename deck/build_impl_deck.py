"""The implementation deck (2026-11-22): the DoA algorithms for an implementation team new to the project.

At most 17 slides, each a drawing, an equation, a table or pseudo-code plus short bullets. It covers what to build
(the deployed chain: MFOCUSS with DU-MFOCUSS's learned schedule, the count-aware ML refinement, the coherence gate),
the classical and learned methods it is compared with, what accuracy to expect, the compute budget, how to test an
implementation against the reference code, and the pitfalls. Settings are read from the code (Hof's defaults from
HofDOA's signature, the bench's constants from deck/eval_150.py) and numbers from data/simulations/results, never
typed.

    python deck/impl_figures.py        (the spectrum figure; once per bench change)
    python deck/build_impl_deck.py     -> G:/My Drive/DOA_AI/DOA_Algorithms_for_Implementation.pptx
"""
import sys, re, json, inspect, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
import build_deck as B
import build_compact_deck as C
import doa_scenes as S
from src.methods_pack.hof_doa import HofDOA, hof_azimuths, LAMBDA_BUCKETS
from src.models_pack.du_hof_mfocuss import DUHofMFOCUSS

OUT = Path(r"G:/My Drive/DOA_AI/DOA_Algorithms_for_Implementation.pptx")
FIG = Path(r"C:/GitHub/DUNCS/data/simulations/Plots/impl")
FIG.mkdir(parents=True, exist_ok=True)
REPO = Path(r"C:/GitHub/DUNCS")
MAX_SLIDES = 17
CODE_FONT = "Consolas"
FOOT_SIZE = 10

# ---- settings, read from the code ----
HOF = {k: p.default for k, p in inspect.signature(HofDOA.__init__).parameters.items() if p.default is not p.empty}
_E_SRC = (REPO / "deck/eval_150.py").read_text(encoding="utf-8")


def _const(name):
    """A module-level constant of deck/eval_150.py, as its source assigns it."""
    m = re.search(rf"^{name}\s*=\s*([^#\n]+)", _E_SRC, re.M)
    return eval(m.group(1).strip())


PAIR_LAMBDA, AP_MAX_ITER, AP_TOL_DEG = _const("PAIR_LAMBDA"), _const("AP_MAX_ITER"), _const("AP_TOL_DEG")
CONE = _const("FRONT")[1]
GATE_CODE = _const("DU_GATE_COHERENCE")
GATE = C.META.get("du_gate_coherence")
GATE_TXT = f"{GATE:g}" if GATE == GATE_CODE else f"[stale: results {GATE}, code {GATE_CODE}]"
AZ = hof_azimuths()
N_DICT = int(np.sum(np.abs(AZ) <= HOF["focus_az_bound"]))
N_CONE = int(np.sum(np.abs(AZ) <= CONE))
STEP = float(AZ[1] - AZ[0])
WAVELEN = S.C_M_S / (150e6)
N_EL = 5
T_SNAP = int(re.search(r"^\s*T:\s*(\d+)", (REPO / "src/config/subspaceNet.yaml").read_text(encoding="utf-8"), re.M).group(1))
DU_PARAMS = C.J("du_params.json")["synth"]["learned_params"]
APERTURE = (N_EL - 1) * S.ELEMENT_SPACING_M
_ST = __import__("scipy.io", fromlist=["loadmat"]).loadmat(str(REPO / "data/simulations/steering/ULA3_Mid_hof.mat"),
                                                           squeeze_me=True, struct_as_record=False)["sSteering"]
ST_SHAPE = _ST.A.shape
ST_STEPS = sorted(set(np.round(np.diff(np.asarray(_ST.phi, float)), 4)))
ST_FINE_SPAN = float(np.max(np.abs(np.asarray(_ST.phi, float)[1:][np.isclose(np.diff(np.asarray(_ST.phi, float)), ST_STEPS[0])])))
PRUNE_MAG = 10 ** (HOF["prune_gamma_th_db"] / 20)          # MATLAB db2mag: the threshold is on γ itself
DUW = {d: json.loads((REPO / f"data/weights/du_hof_150MHz_{d}.json").read_text()) for d in ("synth", "datasim")}
K = DUW["synth"]["K"]
NB = DUW["synth"]["n_basis"]
GATE_TUNE = C.J("du_refine_gate.json")
COST = C.J("net_cost.json")
PARITY = C.J("hof_parity.json")
DU, BASE, LITE = C.DU, C.BASE, "DoAFormer-Lite"
shown = C.shown
acc = C.C_ACC


CODE_LINE = 1.3                  # code line height, in font sizes
CODE_PAD = 0.35                  # card padding [in]


def ln(stmt, comment="", col=38):
    """One pseudo-code line, its comment aligned at column col."""
    return f"{stmt:<{col}}# {comment}" if comment else stmt


def code(sl, x, y, w, h, text, size=13):
    """Pseudo-code on a light card, monospace; the card is no taller than its lines need."""
    h = min(h, CODE_PAD + len(text.split("\n")) * size * CODE_LINE / 72)
    B._add_card(sl, x, y, w, h, fill=B.COL_CARD_BG2)
    B._add_text(sl, x + 0.2, y + 0.12, w - 0.4, h - 0.24, text, size=size, name=CODE_FONT)


def du_factors(d, M):
    """DU-MFOCUSS's per-layer factors on lambda and p, by the model's own code (no MFOCUSS needed for them)."""
    du = DUHofMFOCUSS(types.SimpleNamespace(max_iters=K), n_basis=NB)
    du.theta = {int(m): np.asarray(v, float) for m, v in DUW[d]["theta"].items()}
    return du.factors(M)


# ---------------------------------------------------------------- charts
def chart_du():
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), sharex=True)
    k = np.arange(1, K + 1)
    style = {("synth", 1): ("#1F6FC4", "o", True), ("synth", 2): ("#1F6FC4", "s", False),
             ("datasim", 1): ("#CF5C36", "^", True), ("datasim", 2): ("#CF5C36", "D", False)}
    for (d, M), (c, mk, filled) in style.items():
        fl, fp = du_factors(d, M)
        lab = f"{'synthetic' if d == 'synth' else 'DataSim'} weights, {'one source' if M == 1 else 'pairs'}"
        for ax, f in zip(axes, (fl, fp)):
            ax.semilogy(k, f, color=c, lw=1.6, marker=mk, markevery=7, ms=6, mfc=c if filled else "white", mew=1.4, label=lab)
    for ax, t in zip(axes, ("factor on λ", "factor on p")):
        ax.axhline(1, color="#888888", lw=1, ls="--")
        ax.set_title(t, fontsize=11); ax.set_xlabel("iteration (layer) k", fontsize=10)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.grid(alpha=0.25, lw=0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.5, ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.16))
    return C.save(fig, "impl_du_factors.png")


def chart_results():
    rows = ["ML (beamscan)", BASE, DU, LITE]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True)
    x = np.arange(len(C.SCEN))
    off = np.linspace(-0.24, 0.24, len(rows))
    for ax, col in zip(axes, (C.COLS[0], C.COLS[-1])):
        for j, m in enumerate(rows):
            C.mk(ax, x + off[j], [C.g4(s, col, m) for s in C.SCEN], m)
        ax.plot(x, [C.CELLS[f"{s}|{col}|CRLB"][0] for s in C.SCEN], ls="--", color="#999999", lw=1.3, label="CRLB (bound)")
        ax.set_xticks(x, [C.SCEN_LAB[s].replace(" ", "\n", 1).replace("multipath", "multi-\npath") for s in C.SCEN],
                      fontsize=8)
        ax.set_title(col, fontsize=10.5)
        C.style_ax(ax)
    axes[0].set_ylabel("GOSPA [deg], lower is better", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.5, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.22))
    return C.save(fig, "impl_results.png")


# ---------------------------------------------------------------- slides
def s_title():
    sl = B.prs.slides.add_slide(B.prs.slide_layouts[6])
    bg = sl.shapes.add_shape(1, 0, 0, B.prs.slide_width, B.prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = B.THEMES["Overview"][0]; bg.line.fill.background()
    white, pale = RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xDD, 0xE8, 0xF5)
    B._add_text(sl, 0.8, 2.2, 11.7, 1.0, "Direction-of-arrival algorithms", size=40, bold=True, color=white)
    B._add_text(sl, 0.8, 3.25, 11.7, 0.6, "What to implement, step by step", size=24, color=pale)
    B._add_text(sl, 0.8, 4.2, 11.7, 0.5, f"{N_EL}-element array · 150 MHz · {T_SNAP} snapshots · one or two sources · "
                "for the implementation team", size=16, color=pale)


def s_build():
    sl = C.slide("What you will build", "Overview", "One short burst in, the source angles out")
    a = acc("Overview")
    xs, bw = C.flow(sl, 0.4, 1.5, 12.5, 1.25, ["snapshots x\n5 × 8, and M", "MFOCUSS with\nDU's schedule",
                                               "M strongest\npeaks", "count-aware\nML refinement", "coherence\ngate",
                                               "M angles"], a, size=13)
    B._add_card(sl, 0.4, 3.2, 6.05, 1.55, fill=B.COL_CARD_BG)
    C.label(sl, 0.55, 3.25, 5.8, 0.45, "Baseline: Hof's MFOCUSS + ML refine", size=15, color=B.COL_TEXT, bold=True)
    C.label(sl, 0.55, 3.7, 5.8, 0.95, "DU factors = 1 (plain MFOCUSS)\nalways refine", size=13)
    B._add_card(sl, 6.85, 3.2, 6.05, 1.55, fill=B.COL_CARD_BG)
    C.label(sl, 7.0, 3.25, 5.8, 0.45, "Improved: DU-MFOCUSS + gated refine", size=15, color=B.THEMES["DUNCS"][0], bold=True)
    C.label(sl, 7.0, 3.7, 5.8, 0.95, f"learned factors: a {K}-step table per source count\nrefine unless the paths look coherent",
            size=13)
    C.pts(sl, 0.6, 5.05, 12.2, 2.0, [
        "Small linear algebra on a 5 × 8 complex matrix",
        "No neural network in this chain",
        "M, the number of sources, is an input",
        "MATLAB-checked: classical blocks, DU's schedule, the gate rule",
        "Refinement: Python reference code only",
    ], size=15)


def s_model():
    sl = C.slide("The signal model", "Background", "Each snapshot is the array's response to the sources plus noise")
    a = acc("Background")
    for k in range(N_EL):
        C.box(sl, 0.9 + k * 1.05, 5.3, 0.55, 0.45, f"{k + 1}", a, size=11, bold=True)
    C.label(sl, 0.7, 5.85, 5.5, 0.4, f"spacing {S.ELEMENT_SPACING_M:.2f} m = {S.ELEMENT_SPACING_M / WAVELEN:.2f} λ; "
            f"aperture {APERTURE / WAVELEN:.2f} λ", size=12)
    C.arrow(sl, 0.5, 1.7, 2.3, 5.1, B.COL_OK); C.label(sl, 0.1, 1.3, 2.0, 0.4, "source 1, θ₁", size=12, color=B.COL_OK, bold=True)
    C.arrow(sl, 6.1, 1.6, 4.3, 5.1, B.COL_WARN); C.label(sl, 5.2, 1.2, 2.2, 0.4, "source 2, θ₂", size=12, color=B.COL_WARN, bold=True)
    B._eq(sl, r"x_t = A(\theta)\,s_t + n_t,\quad t=1\ldots T", 7.2, 1.3, h=0.5)
    B._eq(sl, r"A(\theta)=[\,a(\theta_1)\;\; a(\theta_2)\,]", 7.2, 1.95, h=0.45)
    C.pts(sl, 7.1, 2.7, 5.9, 4.3, [
        f"λ = {WAVELEN:.2f} m at 150 MHz: a small array",
        "a(θ): a recorded steering table, not a formula",
        f"Table used: ±{hof_azimuths()[-1]:g}° in {STEP:g}° steps",
        f"Sources searched within ±{CONE:g}°",
        f"SNR {S.SNR_DB_RANGE[0]:g}–{S.SNR_DB_RANGE[1]:g} dB per element",
        "Reuse: two independent sources",
        f"Multipath: two paths, waveform correlation ρ = {S.RHO_PARTIAL:g}",
    ], size=15)


def s_io():
    sl = C.slide("Inputs, outputs and fixed settings", "Background", "Everything the chain needs, in one table")
    rows = [["Item", "Value"],
            ["Input x", f"complex {N_EL} × T (elements × snapshots); T = {T_SNAP} in all tests"],
            ["Input M", "number of sources: 1 or 2 (given, not estimated)"],
            ["Steering table", f"{N_EL} × {len(AZ):,} complex: the file's {STEP:g}° nodes, each column scaled to unit norm"],
            ["Dictionary (all Hof methods)", f"the table's columns within ±{HOF['focus_az_bound']:g}°: {N_DICT:,} atoms"],
            ["Search cone", f"peaks only within ±{CONE:g}° ({N_CONE:,} grid angles)"],
            ["Grid step", f"{STEP:g}°"],
            ["Minimum peak distance", f"{HOF['min_dist_doa_cluster_deg']:g}°"],
            ["Output", "M angles in degrees, sorted (Hof's raw methods may return fewer)"],
            ["Steering file", f"ULA3_Mid_hof.mat (Hof's DOACore steering): {ST_SHAPE[0]} × {ST_SHAPE[1]:,}, "
                              f"{ST_STEPS[0]:g}° steps within ±{ST_FINE_SPAN:.0f}°, {ST_STEPS[-1]:g}° beyond"]]
    C.table(sl, 0.6, 1.3, 12.1, rows, [3.6, 8.5], size=15, head_fill=B.THEMES["Background"][0])


def s_beamscan():
    sl = C.slide("Building block 1: beamscan spectrum and peak picking", "Overview",
                 "The classical ML spectrum, and how Hof's methods read angles off a spectrum")
    sp = json.loads((FIG / "spectra.json").read_text())
    B._eq(sl, r"s(\theta)\;\propto\; a(\theta)^H\hat R\,a(\theta),\qquad \hat R=\frac{1}{T}\sum_t x_t x_t^H", 0.5, 1.25, h=0.55)
    C.pic(sl, str(FIG / "spectra.png"), 0.4, 2.0, w=7.4)
    C.label(sl, 0.4, 6.75, 7.4, 0.4, f"bench scene: {C.SCEN_LAB[sp['scenario']]}, {sp['column']}, seed {sp['seed']}: "
            "the beamscan merges the pair into one lobe", size=11)
    C.pts(sl, 8.1, 1.35, 4.95, 5.7, [
        "Peak = above both neighbours",
        "End samples are never peaks",
        "A plateau counts once, at its start",
        f"Within {HOF['min_dist_doa_cluster_deg']:g}°: keep the larger peak",
        "Keep the M largest, inside the cone",
        "Then a weak-peak filter, per method (slide 17)",
        "Close pairs: one lobe → MFOCUSS",
    ], size=15)


def s_mfocuss():
    sl = C.slide("Building block 2: MFOCUSS, step by step", "Overview",
                 "Sparse recovery: re-weight the dictionary until only a few atoms carry power")
    code(sl, 0.4, 1.25, 7.9, 5.75,
         ln(f"Y  = x · {HOF['nf_rms']:g} / rms(x)", "normalize") + "\n"
         + ln("γ  = s / ‖s‖", "start: beamscan") + "\n"
         f"for k = 1 … {HOF['max_iters']}:\n"
         + ln(f"    keep atoms with γ > {PRUNE_MAG:.1e}", "prune") + "\n"
         "    U, σ, V = svd( Φ[:,keep] · diag(√γ) )\n"
         "    W  = diag(√γ) · V · diag(√σ/(σ+√λ_k)) · Uᴴ\n"
         "    μ  = W · Y,  scaled so ‖Φμ‖ = ‖Y‖\n"
         + ln("    γ  = mean_t |μ|² ^ (1 − p_k/2)", "per atom") + "\n"
         f"    stop if ‖μ−μ_old‖/‖μ_old‖ < {HOF['epsilon']:g}\n"
         f"        and steady for {HOF['dfro_buffer_length']} steps\n"
         "P(θ) = 10·log10( mean_t |μ(θ)|² )\n"
         "angles = M peaks of P inside the cone", size=16)
    C.pts(sl, 8.6, 1.35, 4.45, 5.6, [
        "Φ: the dictionary (unit-norm columns)",
        "λ_k: regularization",
        "p_k: sparsity (small p = sparser)",
        "Few atoms survive: sharp peaks",
        f"Weak-peak filter: drop peaks < {HOF['mf_power_th_db']:g} dB",
        "Port: hof_doa.HofDOA.mfocuss_core",
    ], size=15)


def s_settings():
    sl = C.slide("MFOCUSS settings: λ and p", "Overview", "Constant over the iterations; λ depends on the scene")
    a = acc("Overview")
    C.box(sl, 0.5, 1.5, 2.2, 1.0, "scene x, M", B.COL_TEXT, size=14, bold=True)
    C.box(sl, 3.4, 1.0, 4.4, 1.0, f"M = 1: Lambda stage\neigen-entropy of R̂ → nearest of {len(LAMBDA_BUCKETS)} buckets", a, size=13)
    C.box(sl, 3.4, 2.3, 4.4, 1.0, f"M = 2: fixed\nλ = {PAIR_LAMBDA:g}", a, size=13)
    C.arrow(sl, 2.75, 1.9, 3.35, 1.5, a); C.arrow(sl, 2.75, 2.1, 3.35, 2.8, a)
    C.box(sl, 8.5, 1.5, 4.3, 1.0, f"λ ∈ {{{LAMBDA_BUCKETS[0]:g} … {LAMBDA_BUCKETS[-1]:g}}} or {PAIR_LAMBDA:g}", B.COL_TEXT, size=14)
    C.arrow(sl, 7.85, 1.5, 8.45, 1.9, a); C.arrow(sl, 7.85, 2.8, 8.45, 2.1, a)
    rows = [["Setting", "Value", "Note"],
            ["p", f"{HOF['p_init']:g}", f"start = floor ({HOF['p_min_th']:g}): constant"],
            ["λ over iterations", "constant", f"growth rate {HOF['lambda_growth_rate']:g}"],
            ["Max iterations", f"{HOF['max_iters']}", "the DU network's layers"],
            ["Prune threshold", f"γ > {PRUNE_MAG:.1e}", f"db2mag({HOF['prune_gamma_th_db']:g} dB); dropped for good"],
            ["Input scaling", f"RMS {HOF['nf_rms']:g}", "undone on the output"],
            ["Stop rule", f"ε = {HOF['epsilon']:g}", f"plus {HOF['dfro_buffer_length']} steady steps (< {HOF['dfro_buffer_th']:g})"]]
    C.table(sl, 0.5, 3.75, 8.2, rows, [2.4, 1.8, 4.0], size=14, head_fill=B.THEMES["Overview"][0])
    C.pts(sl, 9.0, 3.8, 4.0, 3.2, [
        "Pairs: the stage's λ is too large",
        "MFOCUSS then keeps one atom",
        f"λ = {PAIR_LAMBDA:g}: lowest pair error on dev scenes",
    ], size=14)


def s_refine():
    sl = C.slide("Building block 3: the count-aware ML refinement", "Overview",
                 "Turns a method's peaks into exactly M angles at the joint ML optimum")
    B._eq(sl, r"f_k(\theta)=\frac{a(\theta)^H P^{\perp}\hat R\,P^{\perp}a(\theta)}{a(\theta)^H P^{\perp}a(\theta)},\qquad "
              r"P^{\perp}=I-\bar A\bar A^{+}", 0.5, 1.25, h=0.62)
    C.label(sl, 0.5, 1.9, 7.6, 0.4, "Ā: the steering vectors of the OTHER angles", size=12)
    code(sl, 0.4, 2.45, 7.7, 4.55,
         "θ = sorted peaks of the method (≤ M)\n"
         + ln("while len(θ) < M:", "missing source", 38) + "\n"
         "    add argmax f over the grid, others fixed\n"
         f"repeat ≤ {AP_MAX_ITER} sweeps:\n"
         "    for each angle k:\n"
         + ln("        climb f_k uphill from θ_k", "own lobe", 38) + "\n"
         f"        if within {HOF['min_dist_doa_cluster_deg']:g}° of another angle:\n"
         "            take the largest peak of f_k\n"
         "            apart from the others\n"
         f"    stop when no angle moves > {AP_TOL_DEG:g}°", size=16)
    C.pts(sl, 8.4, 1.35, 4.65, 5.6, [
        f"Grid: {STEP:g}° within ±{CONE:g}° ({N_CONE:,} angles)",
        "M = 1: climbs the beamscan lobe",
        "Always returns exactly M angles",
        "Helps independent sources",
        "Biased on coherent multipath → the gate",
        "Code: eval_150.ml_refine_count",
    ], size=15)


def s_du():
    sl = C.slide("DU-MFOCUSS: MFOCUSS with a learned schedule", "DUNCS",
                 "The same loop; each iteration k scales MFOCUSS's own λ and p by a learned factor")
    B._eq(sl, r"\lambda_k=\lambda_{\mathrm{MF}}\,f_\lambda[k],\quad p_k=\min(p_{\mathrm{MF}}\,f_p[k],\,1),\quad "
              r"f[k]=\exp\Big(\sum_{j=0}^{" + str(NB - 1) + r"} c_j\cos\frac{\pi j(k-1)}{K-1}\Big),\ k=1\ldots K", 0.5, 1.25,
          h=0.62)
    C.pic(sl, chart_du(), 0.4, 2.1, w=7.6)
    allf = np.concatenate([np.concatenate(du_factors(d, M)) for d in DUW for M in (1, 2)])
    f_lo, f_hi = allf.min(), allf.max()
    C.pts(sl, 8.3, 2.0, 4.75, 5.0, [
        f"K = {K} iterations (layers)",
        f"{2 * NB} coefficients per source count: {DU_PARAMS} in all",
        f"Ship it as a table: 4 × {K} factors",
        "All coefficients 0: exactly MFOCUSS",
        "Trained offline; nothing learns at run time",
        "Two weight sets: synthetic, DataSim",
        f"Factors span {f_lo:.1e} … {f_hi:.1e}: keep float64; p capped at 1",
        "data/weights/du_hof_150MHz_*.json",
    ], size=14)


def s_gate():
    sl = C.slide("The coherence gate", "DUNCS", "Keep DU's own angles when the two paths carry one waveform")
    a = acc("DUNCS")
    B._eq(sl, r"\hat S=A(\theta_{\mathrm{ref}})^{+}x,\qquad \rho=\frac{|\hat s_1\hat s_2^H|}{\|\hat s_1\|\,\|\hat s_2\|}",
          0.5, 1.3, h=0.62)
    C.box(sl, 0.5, 2.4, 3.0, 1.1, "DU's own angles\nand refined angles", B.COL_TEXT, size=13)
    C.box(sl, 4.1, 2.4, 3.6, 1.1, f"M ≥ 2, DU gave M angles,\nand ρ > {GATE_TXT}?", a, size=13, bold=True)
    C.arrow(sl, 3.55, 2.95, 4.05, 2.95, a)
    C.box(sl, 8.5, 1.9, 4.3, 0.9, "yes → DU's own angles", B.COL_OK, size=14, bold=True)
    C.box(sl, 8.5, 3.2, 4.3, 0.9, "no → the refined angles", B.THEMES["Overview"][0], size=14, bold=True)
    C.arrow(sl, 7.75, 2.75, 8.45, 2.35, B.COL_OK); C.arrow(sl, 7.75, 3.15, 8.45, 3.65, B.THEMES["Overview"][0])
    n_dev = 2 * GATE_TUNE["n_per_pairing"]              # synthetic + DataSim scenes; the 3 pairings share the DataSim ones
    C.pts(sl, 0.6, 4.4, 12.2, 2.6, [
        "ρ: correlation of the two least-squares waveforms",
        "Coherent paths bias the ML refinement; DU's own output is better there",
        "One source: always the refined angle",
        f"Tuned offline on {n_dev:,} dev scenes in {len(GATE_TUNE['dev_seeds'])} sets, never the test bench",
        "Code: eval_150.coherence and eval_150.du_gate",
    ], size=15)


def s_code():
    sl = C.slide("The whole chain in pseudo-code", "Code", "Baseline and improved differ in two places (marked ◀)")
    code(sl, 0.4, 1.25, 12.5, 5.0,
         f"def doa(x, M):                                   # x: {N_EL} × {T_SNAP} complex, M: 1 or 2\n"
         f"    lam, p = mfocuss_setting(x, M)               # M=2: λ={PAIR_LAMBDA:g};  M=1: Lambda stage;  p={HOF['p_init']:g}\n"
         "    r = 1 if M == 1 else 2\n"
         "    lam_k = lam * F_LAM[r]                       # ◀ DU: 50 factors (baseline: all 1)\n"
         "    p_k   = minimum(p * F_P[r], 1)\n"
         "    own   = mfocuss(x, M, lam_k, p_k)            # ≤ M peaks, inside the cone\n"
         "    ref   = ml_refine_count(x, own, M)           # exactly M angles\n"
         f"    if M >= 2 and len(own) == M and coherence(x, ref) > {GATE_TXT}:\n"
         "        return own                               # ◀ gate (baseline: never)\n"
         "    return ref", size=16)
    C.pts(sl, 0.6, 5.0, 12.2, 1.8, [
        f"Hof's rule inside mfocuss(): a beamscan maximum on the dictionary edge (±{HOF['focus_az_bound']:g}°) gives no angle",
        "F_LAM, F_P: the DU tables (previous slides); coherence(): the gate's ρ",
    ], size=15)


def s_others():
    sl = C.slide("Other methods in the comparison", "Overview", "Not in the chain to build; listed so the results read")
    rows = [["Method", "What it computes", "Note"],
            ["ML (beamscan)", "M largest peaks of a(θ)ᴴR̂a(θ)", "one lobe for close pairs"],
            ["MUSIC", "peaks of 1 / ‖E_nᴴ a(θ)‖², E_n = noise eigenvectors of R̂", "needs M; suffers on coherent pairs"],
            ["IAA", f"iterative weighted least squares, ≤ {HOF['iaa_iters']} passes",
             f"peaks without spacing, then one per {HOF['min_dist_doa_cluster_deg']:g}° cluster"],
            ["ML-2D (joint)", "max over all angle pairs of tr[(AᴴA)⁻¹AᴴR̂A]", "exhaustive: a benchmark"],
            ["SubspaceNet", "learned covariance, then MUSIC", "a neural network"],
            ["DoAFormer-Lite", "transformer + ML-likelihood readout (next slide)", "a neural network"]]
    C.table(sl, 0.5, 1.3, 12.3, rows, [2.4, 6.4, 3.5], size=15, head_fill=B.THEMES["Overview"][0])
    C.pts(sl, 0.6, 4.9, 12.2, 2.0, [
        "In the tests, MUSIC, MFOCUSS and IAA end in the same ML refinement; ML is shown as is",
        "Classical ports: src/methods_pack/hof_doa.py",
    ], size=15)


def s_lite():
    sl = C.slide("A learned alternative: DoAFormer-Lite", "SubspaceNet", "Optional: needs a neural-network runtime")
    a = acc("SubspaceNet")
    C.flow(sl, 0.4, 1.4, 12.5, 1.3, ["13 tokens:\n5 covariance rows\n+ 8 snapshots", "transformer\n3 encoder layers\nd = 32, 4 heads",
                                     "M source queries\n→ angle μ, spread σ", "MAP search:\nML likelihood\n+ prior N(μ, σ²)",
                                     "M angles"], a, size=13)
    cpu, gpu = COST["cpu"]["ms_batch1"][LITE], COST["gpu"]["ms_per_scene_batched"][LITE]
    C.pts(sl, 0.6, 3.1, 7.0, 3.9, [
        f"{COST['params'][LITE]:,} parameters ({COST['weight_bytes'][LITE] / 1e3:.0f} kB)",
        f"CPU, one thread, one scene: {cpu['single']:.1f} ms (one source), {cpu['reuse15']:.1f} ms (pair)",
        f"Laptop GPU, batched: {gpu['single']:.2f}–{gpu['reuse15']:.2f} ms per scene",
        "Sure network (small σ): its angle stays",
        "Unsure: the likelihood decides",
    ], size=15)
    mean = lambda m: np.mean([C.g4(s, c, m) for s in C.PAIRS for c in C.COLS])
    best = min(C.DEPLOYED, key=mean)
    C.pts(sl, 7.9, 3.1, 5.1, 3.9, [
        f"Pairs, mean GOSPA: {mean(LITE):.2f}°" + (" (best in the tests)" if best == LITE else f" ({shown(best)}: {mean(best):.2f}°)"),
        "Trained per domain",
        "Code: src/models_pack/doa_former_lite.py",
    ], size=15)


def s_results():
    sl = C.slide("What accuracy to expect", "Results", f"{C.META['N']} test scenes per cell; lower GOSPA is better")
    C.pic(sl, chart_results(), 0.3, 1.2, w=8.3)
    b, t, l = C.words(DU, BASE)
    mean = lambda m: np.mean([C.g4(s, c, m) for s in C.PAIRS for c in C.COLS])
    C.pts(sl, 8.8, 1.3, 4.25, 5.7, [
        f"GOSPA: error with a {S.GOSPA_C_DEG:g}° cap; a miss costs {S.GOSPA_C_DEG / np.sqrt(2):.1f}°",
        f"DU vs baseline, 15 cells: beats {b}, ties {t}, trails {l}",
        f"Pairs, mean: baseline {mean(BASE):.2f}°, DU {mean(DU):.2f}°",
        f"DoAFormer-Lite: {mean(LITE):.2f}°",
        C.single_txt(),
        "Multipath pairs are the hard case",
    ], size=14)


def s_cost():
    sl = C.slide("Compute budget per scene", "Results", "Operation counts from the code (no timing claims)")
    rows = [["Step", "Main work", "Sizes"],
            ["Beamscan", "aᴴR̂a for every atom", f"{N_DICT:,} atoms × 5 × 5"],
            ["Lambda stage (M = 1)", "eigenvalues of R̂", "5 × 5"],
            ["MFOCUSS / DU", f"≤ {HOF['max_iters']} iterations: SVD + products", f"5 × m, m ≤ {N_DICT:,} surviving atoms"],
            ["Peak picking", "one pass over the cone", f"{N_CONE:,} angles"],
            ["ML refinement", f"≤ {AP_MAX_ITER} sweeps × M objective scans", f"{N_CONE:,} angles, 5 × 5 projections"],
            ["Gate", "least squares + one correlation", "5 × 2 and 2 × 8"],
            ["Memory", "steering table, DU tables, Lambda-stage table",
             f"5 × {N_DICT:,} complex; 4 × {K} real; 2 × {len(LAMBDA_BUCKETS)} real"]]
    C.table(sl, 0.5, 1.3, 12.3, rows, [2.8, 5.0, 4.5], size=15, head_fill=B.THEMES["Results"][0])
    C.pts(sl, 0.6, 5.0, 12.2, 1.9, [
        "Stored data: the three tables above, nothing else",
        "Use float64: the Python reference gives MATLAB's angles exactly",
    ], size=15)


def s_verify():
    sl = C.slide("How to check your implementation", "Final", "Same scenes in, same angles out")
    a = acc("Final")
    C.box(sl, 0.5, 1.4, 3.4, 1.1, "test scenes\nreproducible from seeds", B.COL_TEXT, size=13)
    C.box(sl, 4.7, 0.95, 3.6, 0.95, "your implementation", a, size=14, bold=True)
    C.box(sl, 4.7, 2.15, 3.6, 0.95, "reference (Python)", B.THEMES["Overview"][0], size=14, bold=True)
    C.arrow(sl, 3.95, 1.8, 4.65, 1.45, a); C.arrow(sl, 3.95, 2.1, 4.65, 2.6, a)
    C.box(sl, 9.1, 1.4, 3.7, 1.1, "compare angles\nscene by scene", B.COL_OK, size=14, bold=True)
    C.arrow(sl, 8.35, 1.45, 9.05, 1.8, a); C.arrow(sl, 8.35, 2.6, 9.05, 2.1, a)
    m = PARITY["methods"]
    mism = sum(m[k]["est_mismatch"] for k in ("ML", "MUSIC", "MFOCUSS", "IAA"))
    worst = max(m[k]["max_spec_diff_db"] for k in ("ML", "MUSIC", "MFOCUSS", "IAA"))
    C.pts(sl, 0.6, 3.5, 12.2, 3.5, [
        "Scenes: deck/eval_150.py, cell_scenes(scenario, column)",
        f"Expected angles: eval_150_traces.npz, every method, {C.META['N']} scenes × 15 cells",
        f"Python vs Hof's MATLAB: {mism} angle mismatches on {PARITY['scenes']} scenes (ML, MUSIC, MFOCUSS, IAA)",
        f"Spectra agree within {worst:.0e} dB",
        f"Pass: the same angles on the {STEP:g}° grid, scene by scene",
        "Viewer: deck/gui shows each scene's spectra and angles",
    ], size=15)


def s_pitfalls():
    sl = C.slide("Pitfalls", "Final", "Details that change the angles")
    rows = [["Pitfall", "Do this"],
            ["Peak spacing test", f"compare gaps on MATLAB's grid values: a nominal {HOF['min_dist_doa_cluster_deg']:g}° gap can be 2.99999…"],
            ["findpeaks details", "plateau counts once; end samples are never peaks; larger peak wins"],
            ["Weak-peak filters", f"MUSIC, IAA: linear min + {HOF['power_ratio_min_max_th']:g}·(max − min); ML: same threshold "
                                   f"in dB against linear peaks (Hof's code, keep it); MFOCUSS: absolute {HOF['mf_power_th_db']:g} dB"],
            ["Input scale", "MFOCUSS's and ML's weak-peak filters depend on it: tests use unit noise power per element"],
            ["Cone edge", f"the refinement may return ±{CONE:g}° itself (findpeaks never would): kept on purpose"],
            ["Edge rule", f"beamscan maximum on the dictionary edge (±{HOF['focus_az_bound']:g}°) → no angle at all"],
            ["Pair λ", f"use {PAIR_LAMBDA:g}, not the Lambda stage"],
            ["Gate order", "refine first, then test ρ at the refined angles"],
            ["Source count", "M is an input; this chain does not estimate it"],
            ["Precision", "float64 throughout"]]
    C.table(sl, 0.5, 1.3, 12.3, rows, [3.0, 9.3], size=15, head_fill=B.THEMES["Final"][0])


SLIDES = [s_title, s_build, s_model, s_io, s_beamscan, s_mfocuss, s_settings, s_refine, s_du, s_gate, s_code, s_others,
          s_lite, s_results, s_cost, s_verify, s_pitfalls]


def main():
    assert len(SLIDES) <= MAX_SLIDES
    B.prs = Presentation()
    B.prs.slide_width, B.prs.slide_height = Inches(B.SLIDE_W), Inches(B.SLIDE_H)
    for f in SLIDES:
        f()
    n = len(B.prs.slides)
    for i, sl in enumerate(B.prs.slides, 1):
        if i > 1:
            B._add_text(sl, 12.3, 7.1, 0.9, 0.3, f"{i} / {n}", size=FOOT_SIZE, color=B.COL_SUB, align=PP_ALIGN.RIGHT)
    B.prs.save(str(OUT))
    print(f"Wrote {OUT}\nSlides: {n}" + ("" if GATE == GATE_CODE else f"\nWARNING: gate {GATE_TXT}"))


if __name__ == "__main__":
    main()
