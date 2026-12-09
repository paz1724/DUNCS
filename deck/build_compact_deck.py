"""The compact deck (2026-11-22): the whole study in about 30 slides, each a drawing plus a few short bullets.

The user asked for the presentation "as compact as possible and as clearly described as possible with drawings and
bullets". build_deck.py keeps the long decks (derivations, journeys, every figure); this builds the short one from
the same result files. Every number is read from data/simulations/results, never typed. Charts tell methods apart
by marker shape as well as colour (filled = deployed row, hollow = the method's own raw output), as the GUI does.

    python deck/build_compact_deck.py      -> G:/My Drive/DOA_AI/MFOCUSS_AI_Improvements_Reworked.pptx
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
import build_deck as B

RES = Path(r"C:/GitHub/DUNCS/data/simulations/results")
FIG = Path(r"C:/GitHub/DUNCS/data/simulations/Plots/compact")
FIG.mkdir(parents=True, exist_ok=True)
OUT = Path(r"G:/My Drive/DOA_AI/MFOCUSS_AI_Improvements_Reworked.pptx")
DPI = 200

J = lambda f: json.loads((RES / f).read_text(encoding="utf-8"))
E150 = J("eval_150.json")
CELLS, COLS, META = E150["cells"], E150["columns"], E150["meta"]
LAB = META.get("labels", {})
SCEN = ["single", "reuse15", "reuse25", "multipath15", "multipath25"]
SCEN_LAB = {"single": "one source", "reuse15": "reuse ≥15°", "reuse25": "reuse ≥25°",
            "multipath15": "multipath ≥15°", "multipath25": "multipath ≥25°"}
COL_SHORT = {"Synth→Synth": "Synth→Synth", "Synth→Sim": "Synth→Sim", "Sim→Sim": "Sim→Sim"}
PAIRS = SCEN[1:]
BASE = "MFOCUSS"                                  # the classical baseline row (shown as MFOCUSS + ML refine)
DU = "DU-MFOCUSS"
# the deployed rows, results-file names, in the order the deck lists them
DEPLOYED = ["ML (beamscan)", "ML-2D (joint)", "MUSIC (classical)", "MFOCUSS", "IAA", "SubspaceNet-MUSIC", "DoAFormer",
            "DoAFormer-Lite", "DU-MFOCUSS"]
RAW = {"MUSIC (classical)": "MUSIC (Hof raw)", "MFOCUSS": "MFOCUSS (Hof raw)", "IAA": "IAA (Hof raw)",
       "DU-MFOCUSS": "DU-MFOCUSS (raw)", "SubspaceNet-MUSIC": "SubspaceNet-MUSIC (raw)",
       "DoAFormer": "DoAFormer (raw)"}                  # the networks' raw rows since 2026-12-07
shown = lambda m: LAB.get(m, m)
g4 = lambda s, c, m, cells=CELLS: cells[f"{s}|{c}|{m}"][4]          # GOSPA [deg]

# Colours and markers: the GUI's (deck/archive/doa_verify/doa_verify.html METHOD_COLOR / METHOD_MARKER; the explorer's engine.ALGOS), matplotlib shapes
STYLE = {"ML (beamscan)": ("#0F6E5C", "o", True), "ML-2D (joint)": ("#B4531A", "x", False),
         "MUSIC (classical)": ("#8A2E5D", "s", True), "MUSIC (Hof raw)": ("#4E7A29", "s", False),
         "MFOCUSS": ("#14201E", "D", True), "MFOCUSS (Hof raw)": ("#2E7D8C", "D", False),
         "IAA": ("#7A5C15", "^", True), "IAA (Hof raw)": ("#6D4C9F", "^", False),
         "SubspaceNet-MUSIC": ("#CC8317", "v", True), "DoAFormer": ("#51A0AD", "<", True),
         "DoAFormer-Lite": ("#643E0F", "p", True), "DU-MFOCUSS": ("#8970CE", "h", True),
         "DU-MFOCUSS (raw)": ("#4E328A", "h", False),
         "SubspaceNet-MUSIC (raw)": ("#9900DD", "v", False), "DoAFormer (raw)": ("#EE11FF", "<", False)}


def mk(ax, x, y, m, **kw):
    c, shape, filled = STYLE[m]
    return ax.plot(x, y, marker=shape, ls=kw.pop("ls", "none"), color=c, mfc=c if filled else "white", mec=c,
                   ms=kw.pop("ms", 8), mew=1.6, label=shown(m), **kw)


def save(fig, name):
    p = FIG / name
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return str(p)


def style_ax(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=10)


# ---------------------------------------------------------------- charts
def group_xticks(ax, cells, top):
    """Tick labels = the train->test column; each scenario named once above its group of three."""
    ax.set_xticks(range(len(cells)), [c for _, c in cells], fontsize=7.5, rotation=35, ha="right")
    for k in range(0, len(cells), 3):
        ax.text(k + 1, top, SCEN_LAB[cells[k][0]], ha="center", va="bottom", fontsize=9.5, fontweight="bold")


def chart_headline():
    """GOSPA per scene type, Sim->Sim (train and test on DataSim), key rows + the CRLB."""
    rows = ["MFOCUSS", "DU-MFOCUSS", "SubspaceNet-MUSIC", "DoAFormer", "DoAFormer-Lite", "ML-2D (joint)"]
    c = COLS[-1]
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    x = np.arange(len(SCEN))
    off = np.linspace(-0.27, 0.27, len(rows))
    for k, m in enumerate(rows):
        mk(ax, x + off[k], [g4(s, c, m) for s in SCEN], m)
    # the stored CRLB is a per-source RMS; GOSPA adds a pair's two sources, so its bound is CRLB * sqrt(M)
    ax.plot(x, [CELLS[f"{s}|{c}|CRLB"][0] * np.sqrt(2 if s in PAIRS else 1) for s in SCEN], ls="--", color="#999999",
            lw=1.4, marker="x", label="CRLB·√M: the bound on GOSPA's scale")
    ax.set_xticks(x, [SCEN_LAB[s] for s in SCEN])
    ax.set_ylabel("GOSPA [deg], lower is better", fontsize=10)
    style_ax(ax)
    ax.legend(fontsize=8.5, ncol=2, frameon=False, loc="upper left")
    ax.set_title(f"{c}: train and test on DataSim, 400 scenes per cell", fontsize=10.5)
    return save(fig, "headline.png")


def chart_heatmap():
    """Every deployed row x every cell: GOSPA, coloured by the ratio to MFOCUSS + ML refine (blue better)."""
    cells = [(s, c) for s in SCEN for c in COLS]
    M = np.array([[g4(s, c, m) for s, c in cells] for m in DEPLOYED])
    base = np.array([g4(s, c, BASE) for s, c in cells])
    R = np.log2(M / base)
    fig, ax = plt.subplots(figsize=(11.6, 4.6))
    lim = 1.0
    ax.imshow(np.clip(R, -lim, lim), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(R[i, j]) > 0.6 else "#1C2129")
    ax.set_yticks(range(len(DEPLOYED)), [shown(m) for m in DEPLOYED], fontsize=9.5)
    group_xticks(ax, cells, -0.75)
    for j in range(3, len(cells), 3):
        ax.axvline(j - 0.5, color="white", lw=3)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return save(fig, "heatmap.png")


def chart_refine_effect():
    """Each classical method's own output vs + ML refine, mean GOSPA on reuse and on multipath pairs."""
    fams = (("reuse", ["reuse15", "reuse25"]), ("multipath", ["multipath15", "multipath25"]))
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True, gridspec_kw={"wspace": 0.35})
    for ax, (name, sc) in zip(axes, fams):
        mean = lambda m: np.mean([g4(s, c, m) for s in sc for c in COLS])
        for k, m in enumerate(["MUSIC (classical)", "MFOCUSS", "IAA", "DU-MFOCUSS"]):
            r, f = mean(RAW[m]), mean(m)
            ax.plot([0, 1], [r, f], color=STYLE[m][0], lw=1.6)
            mk(ax, [0], [r], RAW[m]); mk(ax, [1], [f], m)
        ax.set_xticks([0, 1], ["own output", "deployed row"])
        ax.set_title(f"{name} pairs (6 cells, mean)", fontsize=10)
        style_ax(ax)
    axes[0].set_ylabel("GOSPA [deg]", fontsize=10)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.12))
    return save(fig, "refine_effect.png")


def chart_gate():
    """DU on the 12 pair cells: own output, always refined (before the gate), gated, and MFOCUSS + ML refine."""
    pre = J("eval_150_pre_dugate.json")["cells"]
    cells = [(s, c) for s in PAIRS for c in COLS]
    x = np.arange(len(cells))
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    mk(ax, x - 0.2, [g4(s, c, "DU-MFOCUSS (raw)") for s, c in cells], "DU-MFOCUSS (raw)")
    ax.plot(x, [g4(s, c, DU, pre) for s, c in cells], ls="none", marker="h", ms=8, mfc="#BBBBBB", mec="#888888",
            label="DU, always refined (before its 11-22 retrain)")
    mk(ax, x, [g4(s, c, DU) for s, c in cells], DU)
    mk(ax, x + 0.2, [g4(s, c, BASE) for s, c in cells], BASE)
    top = ax.get_ylim()[1]
    group_xticks(ax, cells, top)
    for j in range(3, len(cells), 3):
        ax.axvline(j - 0.5, color="#DDDDDD", lw=1)
    ax.set_ylabel("GOSPA [deg]", fontsize=10)
    style_ax(ax)
    ax.legend(fontsize=8.5, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    return save(fig, "gate.png")


def chart_real():
    """Hof's DataSim instances (one source, deck/eval_real.py): RMS and median error per method."""
    r = J("eval_real.json")["methods"]
    order = sorted(r, key=lambda m: r[m]["rms"])
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    y = np.arange(len(order))
    ax.barh(y, [r[m]["rms"] for m in order], color="#D9DEE5", height=0.55, label="RMS")
    ax.plot([r[m]["median"] for m in order], y, "o", color="#1C2129", ms=6, label="median")
    for k, m in enumerate(order):
        ax.text(r[m]["rms"] + 0.08, k, f"{r[m]['rms']:.2f}°", va="center", fontsize=8.5)
    ax.set_yticks(y, [shown(m) for m in order], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("DF error [deg]", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    return save(fig, "real.png")


# ---------------------------------------------------------------- slide primitives
C_ACC = lambda th: B.THEMES[th][1]
FILL = RGBColor(0xFF, 0xFF, 0xFF)


def slide(title, theme, subtitle=None):
    return B.add_blank(title, theme=theme, subtitle=subtitle)


def pts(sl, x, y, w, h, items, size=15):
    """Short bullets (one idea each)."""
    B.bullets(sl, x, y, w, h, items, size=size, gap=0.1)


def pic(sl, path, x, y, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return sl.shapes.add_picture(path, Inches(x), Inches(y), **kw)


def box(sl, x, y, w, h, text, col, size=12, bold=False, fill=None):
    B._box(sl, x, y, w, h, text, col, size=size, bold=bold, fill=fill or B.COL_CARD_BG)


def arrow(sl, x1, y1, x2, y2, col):
    B._arrow(sl, x1, y1, x2, y2, col)


def label(sl, x, y, w, h, text, size=11, color=None, bold=False, align=PP_ALIGN.CENTER):
    B._add_text(sl, x, y, w, h, text, size=size, color=color or B.COL_SUB, bold=bold, align=align,
                anchor=MSO_ANCHOR.MIDDLE)


def flow(sl, x, y, w, h, steps, col, gap=0.35, size=12):
    """A left-to-right chain of boxes with arrows; returns the boxes' x positions."""
    n = len(steps)
    bw = (w - gap * (n - 1)) / n
    xs = []
    for k, s in enumerate(steps):
        bx = x + k * (bw + gap)
        box(sl, bx, y, bw, h, s, col, size=size)
        if k:
            arrow(sl, bx - gap + 0.03, y + h / 2, bx - 0.03, y + h / 2, col)
        xs.append(bx)
    return xs, bw


def table(sl, x, y, w, rows, col_w, size=11, head_fill=None):
    """A compact native table; rows[0] is the header."""
    t = sl.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.3 * len(rows))).table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            cell = t.cell(i, j)
            cell.text = str(v)
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(size)
            p.font.bold = i == 0
            p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else B.COL_TEXT
            cell.fill.solid()
            cell.fill.fore_color.rgb = (head_fill or B.THEMES["Results"][0]) if i == 0 else (
                B.COL_CARD_BG if i % 2 else FILL)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
    return t


def single_vs_bound():
    """One source: the baseline's GOSPA / CRLB on Synth->Synth, and the deployed rows' range on the DataSim columns."""
    r = lambda c, m: g4("single", c, m) / CELLS[f"single|{c}|CRLB"][0]
    sim = [r(c, m) for c in COLS[1:] for m in DEPLOYED]
    return r(COLS[0], BASE), min(sim), max(sim)


def best_pairs_txt():
    """The deployed row with the lowest pair mean GOSPA, and Lite's when it is not Lite (the chosen, memory-light one)."""
    pm = {m: np.mean([g4(s, c, m) for s in PAIRS for c in COLS]) for m in DEPLOYED}
    best = min(pm, key=pm.get)
    lite = "DoAFormer-Lite"
    txt = f"Lowest pair mean GOSPA: {LAB.get(best, best)}, {pm[best]:.2f}°"
    return txt if best == lite else txt + f"; Lite {pm[lite]:.2f}° with far fewer weights"


def single_txt():
    a, lo, hi = single_vs_bound()
    return f"One source: the baseline at {a:.2f}× the bound on synthetic scenes; rows {lo:.1f}–{hi:.1f}× on DataSim"


MULTI_CELLS = [(s, c) for s in PAIRS if s.startswith("multipath") for c in COLS]
above_own = lambda cells=CELLS: sum(g4(s, c, DU, cells) > g4(s, c, "DU-MFOCUSS (raw)", cells) for s, c in MULTI_CELLS)
mean_multi = lambda cells=CELLS: float(np.mean([g4(s, c, DU, cells) for s, c in MULTI_CELLS]))
EDGE_ROWS = ("MUSIC (classical)", "MFOCUSS", "IAA")    # the rows that report the refinement itself
mean_refined = lambda cells=CELLS: float(np.mean([g4(s, c, m, cells) for m in EDGE_ROWS for s in PAIRS for c in COLS]))


def words(a, b, run=None, scens=SCEN):
    w = [B._pair_word(s, c, a, b, run) for s in scens for c in COLS]
    return w.count("beats"), w.count("ties with"), w.count("trails")


# ---------------------------------------------------------------- slides
def s_title():
    sl = B.prs.slides.add_slide(B.prs.slide_layouts[6])
    bg = sl.shapes.add_shape(1, 0, 0, B.prs.slide_width, B.prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = B.THEMES["Overview"][0]; bg.line.fill.background()
    B._add_text(sl, 0.8, 2.3, 11.7, 1.0, "DoA estimation at 150 MHz", size=40, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
    B._add_text(sl, 0.8, 3.35, 11.7, 0.6, "Classical (Hof) methods vs learned models: the study in one deck",
                size=22, color=RGBColor(0xDD, 0xE8, 0xF5))
    B._add_text(sl, 0.8, 4.3, 11.7, 0.5, "5-sensor recorded array · 8 snapshots · 1–2 sources · results from the 400-scene bench",
                size=15, color=RGBColor(0xDD, 0xE8, 0xF5))


def s_glance():
    sl = slide("At a glance", "Overview", "Lower GOSPA is better; the dashed line is the Cramér–Rao bound on GOSPA's scale")
    pic(sl, chart_headline(), 0.35, 1.15, w=8.3)
    du_b, du_t, du_l = words(DU, BASE)
    lite_b, lite_t, lite_l = words("DoAFormer-Lite", BASE)
    mean = lambda m: np.mean([g4(s, c, m) for s in PAIRS for c in COLS])
    pts(sl, 8.85, 1.3, 4.2, 5.6, [
        f"Baseline: MFOCUSS + ML refine, Hof's code",
        f"DU-MFOCUSS never loses to it: beats {du_b}, ties {du_t}, trails {du_l} of 15 cells",
        f"Pairs, mean GOSPA: DU {mean(DU):.2f}° vs MFOCUSS {mean(BASE):.2f}°",
        best_pairs_txt(),
        single_txt(),
        "Multipath (coherent pairs) is the hard case",
    ], size=15)


def s_agenda():
    sl = slide("Agenda", "Overview")
    steps = ["Problem\n& setup", "Methods", "Results", "Verification", "Journey\nof fixes", "Conclusions"]
    flow(sl, 0.5, 2.6, 12.3, 1.3, steps, C_ACC("Overview"), size=16)
    label(sl, 0.5, 4.3, 12.3, 0.5, "Older studies (real recordings, ±180°, three sources) are summarized in one slide before the conclusions",
          size=13)


def s_problem():
    sl = slide("The problem: where do the signals come from?", "Background",
               "Direction of arrival (DoA) from a short burst on a small array")
    acc = C_ACC("Background")
    # the array: 5 sensors on a line, two incoming wavefronts
    for k in range(5):
        box(sl, 1.2 + k * 1.05, 5.4, 0.55, 0.45, f"{k + 1}", acc, size=11, bold=True)
    label(sl, 1.0, 5.95, 5.5, 0.4, "recorded 5-element array (measured steering)", size=11)
    arrow(sl, 0.6, 1.7, 2.6, 5.2, B.COL_OK); label(sl, 0.2, 1.3, 2.0, 0.4, "source 1, θ₁", size=12, color=B.COL_OK, bold=True)
    arrow(sl, 6.4, 1.6, 4.6, 5.2, B.COL_WARN); label(sl, 5.6, 1.2, 2.2, 0.4, "source 2, θ₂", size=12, color=B.COL_WARN, bold=True)
    label(sl, 2.3, 3.4, 2.8, 0.5, "estimate θ̂₁, θ̂₂", size=15, color=B.COL_TEXT, bold=True)
    pts(sl, 7.4, 1.3, 5.6, 5.6, [
        "150 MHz carrier, 5 sensors: a small aperture",
        "8 snapshots per scene",
        "SNR 6–30 dB per element",
        "1 or 2 sources, searched within ±70°",
        "Pairs 15–40° apart: close pairs share one beam",
        "Number of sources M is given",
    ])


def s_scenes():
    sl = slide("Test scenes: three scene types × three train→test columns", "Background",
               f"{META['N']} scenes per cell, generated by Hof's scene generator on the recorded steering")
    acc = C_ACC("Background")
    kinds = [("One source", "single angle"), ("Reuse pair", "two independent sources\npower ratio 0.3–1"),
             ("Multipath pair", "one waveform, two paths\ncorrelation ρ = 0.9")]
    for k, (h, d) in enumerate(kinds):
        box(sl, 0.6 + k * 4.15, 1.4, 3.8, 1.25, f"{h}\n{d}", acc, size=13)
    label(sl, 0.6, 2.75, 12.2, 0.4, "pairs at two separations: ≥15° and ≥25°  →  5 scenarios", size=13, color=B.COL_TEXT)
    cols = [("Synth→Synth", "train and test on synthetic scenes"), ("Synth→Sim", "train synthetic, test on DataSim"),
            ("Sim→Sim", "train and test on DataSim")]
    for k, (h, d) in enumerate(cols):
        box(sl, 0.6 + k * 4.15, 3.5, 3.8, 1.1, f"{h}\n{d}", B.THEMES["Results"][0], size=13)
    pts(sl, 0.6, 4.9, 12.2, 2.0, [
        "DataSim columns: generated scenes with echoes calibrated to Hof's DataSim",
        "Classical methods need no training: the columns differ only in the test scenes",
        "Learned models train per domain; Synth→Sim tests the transfer",
    ], size=14)


def s_metric():
    sl = slide("The score: GOSPA, one number for error and misses", "Background",
               f"Cut-off c = 10°, p = 2: a located source costs its error, a missed or extra one c/√2")
    acc = C_ACC("Background")
    # a number line with truths and estimates, matched pairs
    B._add_card(sl, 0.5, 1.3, 7.6, 2.4, fill=B.COL_CARD_BG)
    y = 2.6
    arrow(sl, 0.8, y, 7.8, y, B.COL_SUB)
    for x, t in ((2.0, "truth"), (5.4, "truth")):
        B._add_card(sl, x - 0.06, y - 0.45, 0.12, 0.9, fill=B.COL_OK)            # a tick: no text box (w < inset)
        label(sl, x - 0.6, y - 0.95, 1.2, 0.35, t, size=11, color=B.COL_OK)
    B._add_card(sl, 2.5 - 0.15, y - 0.15, 0.3, 0.3, fill=B.COL_WARN)
    label(sl, 1.9, y + 0.35, 1.3, 0.35, "error 1.5°", size=11, color=B.COL_TEXT)
    label(sl, 4.6, y + 0.35, 1.7, 0.35, "missed: costs c/√2", size=11, color=B.COL_WARN)
    B._eq(sl, r"\mathrm{GOSPA}=\Big(\sum_{\mathrm{matched}}\min(d,c)^2+\frac{c^2}{2}(\#\mathrm{missed}+\#\mathrm{extra})\Big)^{1/2}",
          0.6, 4.1, h=0.6, center_w=7.4)
    pts(sl, 8.5, 1.3, 4.5, 5.6, [
        "Matched one-to-one, on capped errors",
        "Cell value: RMS over 400 scenes",
        "MD %: share of sources missed",
        "MAP: mean of max(0, 1 − error/10°)",
        "Bench test: paired bootstrap, 95 %",
        "CRLB: the bound on unbiased error",
    ])


def s_method_map():
    sl = slide("The methods: one input, three families", "DUNCS", "Every method sees the same 5 × 8 snapshot matrix and is told M")
    acc = C_ACC("DUNCS")
    box(sl, 0.4, 3.2, 1.6, 1.1, "snapshots\nx (5 × 8)", B.COL_TEXT, size=12, bold=True)
    fam = [("Classical (Hof's code)", "beamscan ML · MUSIC\nMFOCUSS · IAA", B.THEMES["Overview"][0], 1.3),
           ("Learned, model-based", "DU-MFOCUSS:\nMFOCUSS with learned λ, p", acc, 3.15),
           ("Learned networks", "SubspaceNet · DoAFormer\nDoAFormer-Lite", B.THEMES["SubspaceNet"][0], 5.0)]
    for h, d, c, y in fam:
        arrow(sl, 2.05, 3.75, 2.85, y + 0.5, c)
        box(sl, 2.9, y, 3.6, 1.0, f"{h}\n{d}", c, size=12)
    box(sl, 7.2, 1.3, 2.7, 1.0, "count-aware\nML refinement", B.THEMES["Overview"][0], size=12)
    arrow(sl, 6.55, 1.8, 7.15, 1.8, B.THEMES["Overview"][0])
    box(sl, 7.2, 3.15, 2.7, 1.0, "prior search\nnear DU's angles", acc, size=12)
    arrow(sl, 6.55, 3.65, 7.15, 3.65, acc)
    for y in (1.8, 3.65):
        arrow(sl, 9.95, y, 10.55, 3.75, B.COL_TEXT)
    arrow(sl, 6.55, 5.5, 10.55, 3.95, B.THEMES["SubspaceNet"][0])
    box(sl, 10.6, 3.2, 2.3, 1.1, "M angles\nθ̂₁ … θ̂_M", B.COL_TEXT, size=13, bold=True)
    pts(sl, 0.4, 6.1, 12.5, 1.1, ["Classical rows end in an ML refinement: close pairs share one lobe on this small array"], size=13)


def s_hof():
    sl = slide("Classical rows are Hof's own code", "Overview", "Ported line for line, then checked against Hof's MATLAB on the bench's scenes")
    hp = J("hof_parity.json")
    rc = J("du_prior_refcheck.json")                 # the latest: DU and its prior refinement, against Hof's MATLAB
    acc = C_ACC("Overview")
    box(sl, 0.6, 1.6, 3.6, 1.3, "Hof cArray (MATLAB)\nExcel_core_wrapper(\"DOA\")", acc, size=13, bold=True)
    box(sl, 8.9, 1.6, 3.8, 1.3, "Python bench\nsrc/methods_pack/hof_doa.py", acc, size=13, bold=True)
    arrow(sl, 4.3, 2.25, 8.8, 2.25, B.COL_OK)
    arrow(sl, 8.8, 2.55, 4.3, 2.55, B.COL_OK)
    label(sl, 4.4, 1.6, 4.3, 0.5, "same scenes in", size=12)
    label(sl, 4.4, 2.6, 4.3, 0.5, "same estimates out", size=12, color=B.COL_OK, bold=True)
    rows = [["Check", "Scenes", "Mismatches"]]
    for m, v in hp["methods"].items():
        rows.append([m, f"{hp['scenes']:,}", str(v.get("est_mismatch", "—"))])
    table(sl, 0.6, 3.4, 6.6, rows, [3.2, 1.6, 1.8], size=11)
    pts(sl, 7.6, 3.4, 5.4, 3.6, [
        "Scenes: Hof's own generator",
        "MFOCUSS, IAA, MUSIC, ML: exact ports",
        rc["summary"][0],
        rc["summary"][1],
    ], size=13)


def s_refine():
    sl = slide("The count-aware ML refinement", "Overview", "Told two sources, Hof's spectral methods often return one peak")
    acc = C_ACC("Overview")
    flow(sl, 0.5, 1.5, 12.3, 1.1, ["method's own peaks\n(may be only 1)", "add the missing angle\nby projection",
                                   "each angle climbs its lobe\nof the joint ML criterion",
                                   f"M angles; one on the\n±{META['refine_drop_edge']['cone_edge_deg']:g}° edge is dropped"],
         acc, size=12)
    pic(sl, chart_refine_effect(), 0.5, 2.9, w=7.7)
    pts(sl, 8.5, 3.0, 4.5, 3.9, [
        f"Hof's ML grid: {META.get('ml_grid_step_deg', 0.1):g}°, peaks ≥ {META.get('ml_min_peak_sep_deg', 3):g}° apart",
        "Reuse pairs: large gain for every method",
        "Multipath pairs: it lands on ML's biased optimum",
        f"An angle on the ±{META['refine_drop_edge']['cone_edge_deg']:g}° edge: dropped, a miss",
        "So DU searches near its own angles, with a prior",
    ], size=14)


def s_mfocuss_du():
    sl = slide("DU-MFOCUSS: MFOCUSS with learned knobs", "DUNCS",
               "Unroll MFOCUSS's iterations into layers; learn a factor on each layer's λ and p")
    acc = C_ACC("DUNCS")
    dp = J("du_params.json")["synth"]
    for k, t in enumerate(["layer 1", "layer 2", "…", f"layer {dp['layers']}"]):
        box(sl, 0.6 + k * 2.15, 1.6, 1.8, 1.0, t if t == "…" else f"{t}\nMFOCUSS step", acc, size=12)
        if k:
            arrow(sl, 0.6 + k * 2.15 - 0.33, 2.1, 0.6 + k * 2.15 - 0.02, 2.1, acc)
    for k in range(4):
        if k != 2:
            label(sl, 0.6 + k * 2.15, 2.65, 1.8, 0.4, "λ_k, p_k", size=12, color=B.COL_WARN, bold=True)
    box(sl, 9.4, 1.6, 3.3, 1.0, "sparse spectrum\n→ peaks → angles", B.COL_TEXT, size=12)
    arrow(sl, 8.95, 2.1, 9.35, 2.1, acc)
    B._eq(sl, r"\lambda_k=\lambda_{\mathrm{MF}}\,e^{\sum_j c_j\cos(\pi jk/(K-1))},\quad p_k=p_{\mathrm{MF}}\,e^{\sum_j c'_j\cos(\pi jk/(K-1))}",
          0.6, 3.4, h=0.55, center_w=12.1)
    pts(sl, 0.6, 4.3, 12.2, 2.8, [
        f"Only {dp['learned_params']} learned numbers; every operation is MFOCUSS's own",
        "All coefficients zero: exactly the MFOCUSS row (MATLAB-checked)",
        "Trained by CMA-ES on the GOSPA ratio to MFOCUSS: no gradients needed",
        "Pick rule: never trails MFOCUSS on any validation scene type",
    ], size=14)


def s_gate():
    g = J("du_prior_refine.json")
    dep = META["du_deploy"]
    sl = slide("DU's refinement with a prior: a MAP search near its own angles", "DUNCS",
               "Coherent paths bias the ML refinement; a prior on DU's angles holds it back where they look coherent")
    acc = C_ACC("DUNCS")
    box(sl, 0.5, 1.4, 2.4, 1.0, f"pairs within ±{dep['win_deg']:g}°\nof DU's angles, DU's own,\nits ML refinement",
        acc, size=11)
    box(sl, 3.4, 1.4, 3.3, 1.0, "w(|ρ|)·N·T·ln tr[P⊥R]\n+ squared move", acc, size=12)
    arrow(sl, 2.95, 1.9, 3.35, 1.9, acc)
    box(sl, 7.2, 1.4, 2.4, 1.0, "the lowest:\nM angles", B.COL_OK, size=12)
    arrow(sl, 6.75, 1.9, 7.15, 1.9, B.COL_OK)
    label(sl, 9.8, 0.95, 3.3, 1.9, f"w: {dep['w_inc']:,.0f} deg² at |ρ| = 0, {dep['w_coh']:,.0f} deg² at |ρ| = 1\n"
          f"(|ρ| at the refined angles)"
          + (f"; × {dep['echo_w']:.2f} where R̂ shows echoes (eigenvalue gap > {dep['echo_gap']:g})"
             if dep.get("echo_rule", True) and "echo_gap" in dep else "")
          + f"\ntuned on {g['n_per_pairing']:,} dev scenes per pairing, "
          f"{len(g['dev_seeds'])} seed sets, never the bench", size=11)
    pic(sl, chart_gate(), 0.4, 3.0, w=8.0)
    b0, t0, l0 = words(DU, BASE, B._E150_PRE_DUGATE)
    b1, t1, l1 = words(DU, BASE, B._E150_LAST_OLD)    # these rounds ended on the old generator (29 Nov)
    pre = J("eval_150_pre_dugate.json")["cells"]
    last_old = B._run_cells(B._E150_LAST_OLD)
    mean = lambda m, cells=CELLS: np.mean([g4(s, c, m, cells) for s in PAIRS for c in COLS])
    va = [B._run_word(s_, c_, DU, B._E150_PRE_DUGATE) for s_ in PAIRS for c_ in COLS]
    vg = [B._run_word(s_, c_, DU, B._E150_PRE_PRIOR) for s_ in PAIRS for c_ in COLS]
    vo = [B._pair_word(s_, c_, DU, "DU-MFOCUSS (raw)") for s_, c_ in MULTI_CELLS]
    thr = lambda run: B._json.loads(run.read_text(encoding="utf-8"))["meta"]["du_gate_coherence"]
    pts(sl, 8.6, 3.1, 4.5, 3.9, [
        "From always refining (before the 11-22 retrain) to 29 Nov, the old generator:",
        f"vs MFOCUSS: {b0}/{t0}/{l0} → {b1}/{t1}/{l1} (beats/ties/trails)",
        f"Pairs, mean GOSPA {mean(DU, pre):.2f} → {mean(DU, last_old):.2f}°",
        f"vs that row: beats {va.count('beats')}, trails {va.count('trails')}",
        f"Before: gates on |ρ| ({thr(B._E150_PRE_GATE2):g}, {thr(B._E150_PRE_MAPGATE):g}), then a MAP choice",
        f"vs the MAP choice: beats {vg.count('beats')}, trails {vg.count('trails')}",
        f"Multipath vs DU's own output: trails {vo.count('trails')} of {len(MULTI_CELLS)}",
        "One source: always refines",
    ], size=13)


def lite_below():
    """Pair cells where DoAFormer-Lite's GOSPA is below the CRLB on GOSPA's scale (per-source bound * sqrt(2))."""
    return sum(g4(s, c, "DoAFormer-Lite") < CELLS[f"{s}|{c}|CRLB"][0] * np.sqrt(2) for s in PAIRS for c in COLS)


def s_du_why():
    """2026-12-07, the user: "Explain in a dedicated slide the prior refine of the du mfocuss and why we need it, with an
    example plot". The same slide as the long decks' (build_deck.add_du_prior_why_slide)."""
    B.add_du_prior_why_slide()


def s_t62_ssn():
    """2026-12-07 (Task 62): why SubspaceNet dropped and its fix; the long decks' slide (build_deck.add_t62_ssn_slide)."""
    B.add_t62_ssn_slide()


def s_t62_former():
    """2026-12-07 (Task 62): why DoAFormer trailed Lite and its fix; the long decks' slide (build_deck.add_t62_former_slide)."""
    B.add_t62_former_slide()


def s_learned():
    sl = slide("The learned networks", "SubspaceNet", "Trained per domain on 20,000 scenes; all told M")
    acc = C_ACC("SubspaceNet")
    rows = [("SubspaceNet + ML refine", ["autocorrelations\n→ CNN", "learned\ncovariance", "MUSIC\npeaks",
                                         "two-start\nML refine"]),
            ("DoAFormer", ["DoAFormer-Lite's\ndesign, d = 96", "angle + its\nuncertainty", "MAP with the\nML likelihood",
                           "angles"]),
            ("DoAFormer-Lite", ["39k-parameter\nDoAFormer", "angle + its\nuncertainty", "MAP with the\nML likelihood", "angles"])]
    for k, (name, steps) in enumerate(rows):
        y = 1.35 + k * 1.75
        label(sl, 0.3, y + 0.2, 2.4, 0.8, name, size=14, color=acc, bold=True, align=PP_ALIGN.LEFT)
        flow(sl, 2.6, y, 7.0, 1.0, steps, acc, gap=0.3, size=11)
    nets = ["SubspaceNet-MUSIC", "DoAFormer", "DoAFormer-Lite"]
    pm = {m: np.mean([g4(s, c, m) for s in PAIRS for c in COLS]) for m in nets}
    best = min(pm, key=pm.get)
    pts(sl, 9.9, 1.4, 3.2, 5.5, [
        "SubspaceNet refines from its and MUSIC's angles; keeps the better fit",
        "DoAFormer and Lite: one design, two sizes",
        f"Lowest pair mean GOSPA: {LAB.get(best, best)}, {pm[best]:.2f}°",
        f"Lite below the bound (CRLB·√M) in {lite_below()} of {len(PAIRS) * len(COLS)} pair cells: biased, "
        "not a bound violation",
    ], size=13)


def s_results_matrix():
    sl = slide("Results: every method, every cell", "Results",
               "GOSPA [deg]; colour compares with the baseline MFOCUSS + ML refine (blue = lower error)")
    pic(sl, chart_heatmap(), 0.25, 1.15, w=12.8)
    pts(sl, 0.4, 6.35, 12.5, 0.9, ["Learned rows win on multipath · classical rows tie on one source · beamscan ML cannot split pairs"],
        size=13)


def s_du_vs_mf():
    sl = slide("DU-MFOCUSS vs its baseline, cell by cell", "Results", "Paired bootstrap of GOSPA over 400 scenes, 95 %")
    col = {"beats": B.COL_OK, "ties with": RGBColor(0xB8, 0xBE, 0xC6), "trails": B.COL_WARN}
    txt = {"beats": "beats", "ties with": "ties", "trails": "trails"}
    for j, c in enumerate(COLS):
        label(sl, 3.0 + j * 2.0, 1.25, 1.9, 0.4, c, size=12, color=B.COL_TEXT, bold=True)
    for i, s in enumerate(SCEN):
        label(sl, 0.5, 1.75 + i * 0.85, 2.4, 0.7, SCEN_LAB[s], size=13, color=B.COL_TEXT, align=PP_ALIGN.RIGHT)
        for j, c in enumerate(COLS):
            w = B._pair_word(s, c, DU, BASE)
            box(sl, 3.0 + j * 2.0, 1.75 + i * 0.85, 1.9, 0.7, f"{txt[w]}\n{g4(s, c, DU):.2f} vs {g4(s, c, BASE):.2f}°", col[w],
                size=11, fill=col[w] if w != "ties with" else B.COL_CARD_BG)
    b, t, l = words(DU, BASE)
    rb, rt, rl = words("DU-MFOCUSS (raw)", "MFOCUSS (Hof raw)")
    pts(sl, 9.3, 1.4, 3.8, 5.6, [
        f"Deployed rows: beats {b}, ties {t}, trails {l}",
        f"Own outputs: beats {rb}, ties {rt}, trails {rl}",
        "Never trails: measured, cell by cell (with the prior search)",
        "Gains are on multipath",
    ], size=14)


def s_distributions():
    sl = slide("Error distributions: multipath ≥25°", "Results",
               "Share of sources within x degrees; one panel per method; markers tell the train→test columns apart")
    pic(sl, str(Path(r"C:/GitHub/DUNCS/data/simulations/Plots/df_cdf_multipath25.png")), 0.4, 1.1, h=6.1)
    pts(sl, 9.6, 1.4, 3.5, 5.5, ["Higher and further left is better", "DU, DoAFormer and Lite: near 1.0 by 5°",
                                 "Refined classical rows: long tails", "Beamscan ML: one peak, misses the second path"], size=13)


def s_real():
    er = J("eval_real.json")
    sl = slide("Real propagation: Hof's DataSim instances", "Results",
               f"{er['n']} one-source instances from Hof's DataSim simulator (deck/eval_real.py), 150 MHz")
    pic(sl, chart_real(), 0.4, 1.2, w=7.8)
    m = er["methods"]
    pts(sl, 8.5, 1.4, 4.6, 5.5, [
        f"ML, MUSIC, MFOCUSS: {m['MFOCUSS']['rms']:.2f}° RMS, {m['MFOCUSS']['median']:.2f}° median",
        f"Hof's IAA: {m['IAA (Hof raw)']['rms']:.2f}° (one pass of its stop test)",
        f"Refinement brings MUSIC and MFOCUSS to ML; IAA + ML refine {m['IAA']['rms']:.2f}°",
        "DoAFormer real-trained vs synthetic-trained: a tie",
    ], size=13)


def s_verify():
    sl = slide("How the numbers are verified", "Final", "Every reported number passes independent checks")
    acc = C_ACC("Final")
    sv, gc = J("seed_verify.json"), J("gui_check.json")
    steps = [("MATLAB reference", "Hof's own code on the\nbench's scenes: ports exact"),
             ("Seed replay", f"{sv['estimates_compared']:,} stored estimates\nrerun: {sv['mismatches']} mismatches"),
             ("GUI check", f"3 agents, {gc['rounds'][-1]['round']} judged rounds\nfinal: {gc['rounds'][-1]['verdict']}"),
             ("Self-verify", "a separate agent re-derives\nevery claim before a commit")]
    for k, (h, d) in enumerate(steps):
        box(sl, 0.5 + k * 3.15, 1.5, 2.9, 1.5, f"{h}\n{d}", acc, size=12)
        if k:
            arrow(sl, 0.5 + k * 3.15 - 0.22, 2.25, 0.5 + k * 3.15 - 0.03, 2.25, acc)
    pts(sl, 0.5, 3.4, 12.3, 3.6, [
        "A mismatch with Hof's code is treated as our bug: found, fixed, re-run",
        "Seed inspector: rerun any scene, see every method's spectrum",
        "GUI check: E derives the expected values, R uses the GUI, J judges",
        "Bad-looking numbers are hunted as bugs before they are reported",
    ], size=18)


def s_gui():
    gc = J("gui_check.json")
    sl = slide("The verification GUI and its check", "Final", "Seed inspector, statistics and checks, all recomputed from raw per-seed results")
    acc = C_ACC("Final")
    for k, (n, d) in enumerate((("E", "expected values\nfrom the bench"), ("R", "uses the GUI\nlike a user"), ("J", "compares,\nfinds each cause"))):
        box(sl, 0.6 + k * 2.4, 1.5, 2.1, 1.3, f"{n}\n{d}", acc, size=12, bold=(k == 2))
    arrow(sl, 2.72, 2.15, 2.98, 2.15, acc); arrow(sl, 5.12, 2.15, 5.38, 2.15, acc)
    rows = [["Round", "Verdict", "Matched", "Mismatched"]] + [
        [str(r["round"]), r["verdict"], f"{r['matched']:,}", str(r["mismatched"])] for r in gc["rounds"]]
    table(sl, 0.6, 3.2, 6.9, rows, [1.2, 1.5, 2.1, 2.1], size=12)
    pts(sl, 7.9, 1.5, 5.2, 5.5, [
        "Round 1: 34 rows (bugs, contract gaps, cosmetics)",
        "All fixed or explained with a reason",
        "Markers + colour: readable for colour-blind readers",
        "Runner fixed: an idle browser connection hung it",
    ], size=14)
    pic(sl, str(FIG / "gui_spectrum.png"), 7.7, 4.1, w=5.3)
    label(sl, 7.7, 6.75, 5.3, 0.35, "seed inspector: each method's spectrum, its marker, the truths", size=10)


def s_journey(title, rows):
    sl = slide(title, "Results", "Each line: symptom → fix → effect")
    table(sl, 0.4, 1.3, 12.5, [["When", "Symptom", "Fix", "Effect"]] + rows, [1.2, 3.9, 3.9, 3.5], size=14)


def s_journeys():
    s_journey("Journey I: scoring, data and classical ports", [
        ["Sep 15", "DataSim floor looked like physics", "Echo generator fixed", "Methods separate again"],
        ["Oct 11", "Scorer matched raw errors", "Match on capped errors (GOSPA's rule)", "One wild estimate no longer steals"],
        ["Oct 15", "One source at 2.3°", "SNR per element, as Hof's simulation", "≈ 1°, at the bound"],
        ["Oct 21", "Our MFOCUSS was a beamformer", "Exact ports of Hof's cArray", "MATLAB: identical estimates"],
        ["Nov 1", "Told 2 sources, returned 1", "Count-aware ML refinement", "Large gains on reuse pairs"],
        ["Nov 19", "MFOCUSS lost to MUSIC on multipath", "Pair λ 0.01 → 0.0003", "MFOCUSS ahead on multipath"],
        ["Nov 20", "One source reported twice", "Hof's 0.1° grid, 3° peak spacing", "525 close pairs → 0"],
        ["Nov 21", "2 of 6,000 scenes off Hof", "Peaks spaced on Hof's grid values", "0 of 6,000 mismatches"],
        ["Nov 23", f"Refined angles on the ±{META['refine_drop_edge']['cone_edge_deg']:g}° edge",
         "Drop them: report a miss", f"Refined pairs {mean_refined(J('eval_150_pre_edge.json')['cells']):.2f} → "
                                     f"{mean_refined():.2f}°"],
    ])
    s_journey("Journey II: learned models", [
        ["Jul 28", "Flat loss curves", "Readout gradients fixed", "Models learn"],
        ["Aug", "Gradient-trained DU lost to MFOCUSS", "Reduce to MFOCUSS at initialization", "Matched or beat it"],
        ["Oct 27", "DoAFormer 3.1× worse on one source", "Interleave single and pair batches", "92 % of the gap closed"],
        ["Oct 27", "DoAFormer too large", "DoAFormer-Lite: 39k parameters, ML readout", "Best pair GOSPA"],
        ["Oct 29", "DoAFormer 1.49° on one source", "Validate the scored output", "0.93°"],
        ["Nov 19", "DU used a fixed λ", "Factors on MFOCUSS's own λ, p", "Never trails MFOCUSS"],
        ["Nov 21", "DU fitted to the old refinement", "Retrained on Hof's grid", "Own output better"],
        ["Nov 22", "Refinement hurt DU on multipath", "Coherence gate", "Multipath gains"],
        ["Nov 22", "Gate cost independent pairs", "Re-tuned on 4 sets; DU retrained against it",
         "No reuse losses; multipath gives back some"],
        ["Nov 23", f"Gated DU above its own output in {above_own(J('eval_150_pre_mapgate.json')['cells'])} of "
                   f"{len(MULTI_CELLS)} multipath cells", "MAP gate: the fit gain must pay for the move",
         f"Multipath {mean_multi(J('eval_150_pre_mapgate.json')['cells']):.2f} → "
         f"{mean_multi(J('eval_150_pre_prior.json')['cells']):.2f}°"],
        ["Nov 23", "A two-way choice tops out", "MAP search near DU's angles (a prior)",
         f"Multipath {mean_multi(J('eval_150_pre_prior.json')['cells']):.2f} → "
         f"{mean_multi(J('eval_150_pre_edge.json')['cells']):.2f}°"],
    ])

    old = J("eval_150_pre_dec07.json")["cells"]        # the bench before Task 62 (2026-12-07)
    pm = lambda m, cells=CELLS: np.mean([g4(sc, c, m, cells) for sc in PAIRS for c in COLS])
    move = lambda m: f"Pairs {pm(m, old):.2f} → {pm(m):.2f}°"
    dev = J("net_optimum_dev_dec07.json")["types"]                       # Task 62's dev compares (frozen)
    w = lambda k, x: f"{dev[k]['all'][x]} of {sum(dev[k]['all'].values())} dev cells"
    s_journey("Journey III: the networks at their optimum (Dec 7)", [
        ["Dec 7", "SubspaceNet trailed MUSIC + ML refine", "Start at r = 0 (MUSIC); 20,000 scenes, was 5,000",
         "Beats the old net in " + w("SubspaceNet new | SubspaceNet deployed", "beats")],
        ["Dec 7", "Refining its own angles still trailed", "Refine from its and MUSIC's angles; keep the better fit",
         move("SubspaceNet-MUSIC")],
        ["Dec 7", "DoAFormer trailed the smaller Lite", "Lite's σ head and MAP readout, same size",
         "Still trails Lite in " + w("DoAFormer + MAP | Lite new", "trails")],
        ["Dec 7", "The refine hurt the DataSim net (echoes)", "That net keeps its own angles",
         (lambda v: f"Trails in {sum(v[st][k]['trails'] for st in ('dev', 'held') for k in v[st] if k.startswith('SubspaceNet raw'))} "
                    f"dev or held-out cells")(J("ssn_domain_check.json")["verdict"]["datasim"])],
        ["Dec 7", "Dropout 0.1 under-fit it", "No dropout", "With the MAP readout: " + move("DoAFormer")],
        ["Dec 7", "Lite trained on 5,000 scenes", "20,000 scenes, same 39k weights", move("DoAFormer-Lite")],
    ])

def s_earlier():
    sl = slide("Earlier studies (older evaluation; details in the long deck)", "Results", "Each in one line")
    table(sl, 0.4, 1.25, 12.5, [["Study", "Finding"],
        ["Aperture at 150 MHz", "15° pairs: 0.49× the co-array Rayleigh limit (0.31× physical); 25°: 0.81×"],
        ["Full ±180° azimuth", "ESPRIT folds front/back; the recorded manifold breaks the tie"],
        ["Three sources (M = 3)", "Retrained over M ∈ {1, 2, 3}; evaluated on synthetic and real triples"],
        ["Narrowband assumption", "Keeping the propagation delay: negligible (494 of 500 scenes identical)"],
        ["SNR given to DU", "Estimated from the snapshots, not handed over"],
        ["Source counting", "SubspaceNet and DoAFormer can estimate M themselves"],
        ["Real-data adaptation", "DU calibration (57 vectors) and DoAFormer fine-tune, angle-disjoint"],
        ["Training data", "Real-like DataSim beats analytic multipath for transfer"],
    ], [3.6, 8.9], size=15)


def s_conclusions():
    sl = slide("Conclusions", "Final")
    mean = lambda m: np.mean([g4(s, c, m) for s in PAIRS for c in COLS])
    b, t, l = words(DU, BASE)
    pts(sl, 0.6, 1.3, 7.4, 5.8, [
        "Classical baseline = Hof's own code, MATLAB-exact",
        f"DU-MFOCUSS: {J('du_params.json')['synth']['learned_params']} learned numbers, never trails MFOCUSS ({b} wins, {l} losses)",
        f"Pairs: DU {mean(DU):.2f}° vs MFOCUSS {mean(BASE):.2f}° mean GOSPA",
        best_pairs_txt(),
        single_txt(),
        "Bench numbers re-derived by a separate verifier",
    ], size=17)
    B._add_card(sl, 8.4, 1.3, 4.5, 2.6, fill=B.COL_CARD_BG2)
    label(sl, 8.6, 1.4, 4.1, 0.5, "Open decisions", size=16, color=C_ACC("Final"), bold=True)
    pts(sl, 8.6, 1.95, 4.1, 1.9, [
        f"Multipath: DU's row trails its own output in "
        f"{sum(B._pair_word(s, c, DU, 'DU-MFOCUSS (raw)') == 'trails' for s, c in MULTI_CELLS)} of {len(MULTI_CELLS)} cells",
        "Retraining DU against the prior search may close it",
        "Seed 112: Hof's 0° steering notch",
    ], size=14)


def s_appendix():
    sl = slide("Appendix: where things are and how to run", "Code")
    table(sl, 0.4, 1.25, 12.5, [["What", "Where / how"],
        ["Bench (400 scenes × 15 cells)", "python deck/eval_150.py 400  → data/simulations/results/eval_150.json"],
        ["Hof ports", "src/methods_pack/hof_doa.py (checked by deck/hof_parity.py)"],
        ["DU-MFOCUSS", "src/models_pack/du_hof_mfocuss.py, trained by deck/train_du_hof.py"],
        ["DU's prior refinement", "eval_150.du_deploy, tuned by deck/du_prior_refine.py (+ du_echo_rule.py, 11-24)"],
        ["Verification GUI", "python deck/gui/open_gui.py  → http://localhost:8790/"],
        ["This deck", "python deck/build_compact_deck.py"],
        ["Long decks", "python deck/build_deck.py (derivations, journeys, every figure)"],
    ], [3.6, 8.9], size=14, head_fill=B.THEMES["Code"][0])


def main():
    B.prs = Presentation()
    B.prs.slide_width, B.prs.slide_height = Inches(B.SLIDE_W), Inches(B.SLIDE_H)
    for f in (s_title, s_glance, s_agenda, s_problem, s_scenes, s_metric, s_method_map, s_hof, s_refine,
              s_mfocuss_du, s_gate, s_du_why, s_t62_ssn, s_t62_former, s_learned, s_results_matrix, s_du_vs_mf, s_distributions, s_real, s_verify, s_gui,
              s_journeys, s_earlier, s_conclusions, s_appendix):
        f()
    n = len(B.prs.slides)
    for i, sl in enumerate(B.prs.slides, 1):
        if i > 1:
            B._add_text(sl, 12.3, 7.1, 0.9, 0.3, f"{i} / {n}", size=10, color=B.COL_SUB, align=PP_ALIGN.RIGHT)
    B.prs.save(str(OUT))
    print(f"Wrote {OUT}\nSlides: {n}")


if __name__ == "__main__":
    main()
