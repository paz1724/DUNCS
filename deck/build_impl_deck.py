"""The implementation deck (2026-11-23): every algorithm in every scenario, the top 3, and why the chosen one.

The user (2026-11-23), first: "update the presentation by showing the top 3 algorithms you compared between and the
chosen algorithm will have its implementation for the implementation team"; then (typos fixed): "instead of showing
the whole implementation of the doa former, show the performance table of all the scenarios. single, reuse multipath
15 25 for all the algorithms and in the end show a table of the best doa former, du mfocuss, mfocuss and ml and explain
the advantages of the chosen alg over all the other algs". At most 17 slides, each a drawing or a table plus short
bullets:
  * slides 2-3: the task, and how the nine algorithms were tested;
  * slides 4-6: GOSPA of all nine in every scenario, one slide per train -> test column;
  * slides 7-9: the head-to-head ranking, how the top 3 work, the top 3's accuracy and the choice;
  * slides 10-12: the chosen DoAFormer-Lite against DU-MFOCUSS, MFOCUSS and both MLs in every cell; why it does better
    than each of the other eight; its advantages and limits.
Then (typos fixed): "add the latex equations of each algo and the comparison table and few examples of plots to describe
the performace of all the algos together, to the final presentation. now it can be 24 slides". Now, at most 24:
  * after the bench: each algorithm's equations (7 slides, read from the code's own settings) and all nine side by side;
  * after the performance tables: four plots of all nine together (GOSPA by scenario, per-scene spread, SNR, two
    example scenes).
Then (2026-11-29): "in the presentation i want also the rms and md in addition to the gospa": each GOSPA table (the
three columns and the closing table) is followed by the same table scored as RMS over the detected sources and MD.
Then (2026-11-29): "explain what is the procedure of the prior refine vs the regular du mfocuss / add to all the tables
the baseline mfocuss / add explanation for the doaformer lite vs the doaformer and what is the purpose and change in the
lite version / the numbers in all the tables should be in color where the lower the number it will be more green and
higher is more red, mid is yellow": three slides on DU's prior refine after its equations (deck/prior_refine_example.py
draws the worked example), one on Lite against DoAFormer after Lite's equations, Hof's MFOCUSS as is (no refinement) as
a row of every algorithm table and of the ranking, and every table's numbers on a green-yellow-red scale.
Then (2026-11-29): "add to each of the deep learning algorithms what is the memory size of the networks" (a slide after
the side-by-side table, and the table's "Learned" column), and "add the tasks list also to the presentation in a
section at the end of tasks and date of today" (read from tasks.md: every task with a Date line).
Numbers come from data/simulations/results, never typed. The ranking is computed here (the bench's paired bootstrap,
build_deck._pair_word); the build stops if its top 3 are not the three these slides describe.

    CUDA_VISIBLE_DEVICES=-1 python deck/top3_holdout.py     (the top 3 on fresh held-out scenes)
    python deck/build_impl_deck.py     -> G:/My Drive/DOA_AI/DOA_Algorithms_for_Implementation.pptx
"""
import sys, re, json, math, inspect, datetime, functools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, r"c:/GitHub/DUNCS")
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.dml import MSO_LINE
import build_deck as B
import pptx_runs
import build_compact_deck as C
import doa_scenes as S
from src.methods_pack.hof_doa import HofDOA
from src.models_pack.du_hof_mfocuss import DUHofMFOCUSS
from src.models_pack.doa_former_lite import DoAFormerLite
from src.methods_pack.music import MUSIC

OUT = Path(r"G:/My Drive/DOA_AI/DOA_Algorithms_for_Implementation.pptx")
REPO = Path(r"C:/GitHub/DUNCS")
TOP_N = 3
RANK_SEEDS = 20                  # the won/lost order is re-drawn with bootstrap seeds 1..RANK_SEEDS (the Swin/Caps deck's ranges)
FOOT_SIZE = 10
HILITE = RGBColor(0xE2, 0xF1, 0xE7)   # the top 3's rows; the chosen algorithm's row or column
LITE, DFM, DU, BASE = "DoAFormer-Lite", "DoAFormer", C.DU, C.BASE
ML_BS, ML_2D = "ML (beamscan)", "ML-2D (joint)"
EXPECTED_TOP = [DFM, LITE, DU]   # the three these slides describe (2026-12-07: DoAFormer, now the Lite design at its
                                 # size with the MAP readout, ranks first; DU third)
FIRST = DFM                      # the bench's first by two-source GOSPA
CHOSEN = LITE                    # chosen for memory: ties FIRST in most cells with ~11x fewer weights (2026-12-07)
RAW_MF = C.RAW[BASE]             # "MFOCUSS (Hof raw)": the baseline, Hof's MFOCUSS as is, with no refinement
ROWS = C.DEPLOYED + [RAW_MF]     # every algorithm table's rows and the ranking's (2026-11-29, the user: "add to all the
                                 # tables the baseline mfocuss")
N_ALG = len(C.DEPLOYED)          # the algorithms compared; the baseline comes on top
FINAL = [CHOSEN, DFM, DU, BASE, RAW_MF, ML_BS, ML_2D]   # the closing table: both DoAFormers (2026-12-09, the user: Lite
                                                        # chosen, "we want to see both in the tables"), DU-MFOCUSS, MFOCUSS (refined
                                                        # and the baseline) and both MLs
BASELINE_NOTE = f"{RAW_MF}: the baseline, Hof's MFOCUSS as is, with no refinement"
# Every table's numbers on Excel's three-colour scale (2026-11-29, the user: "lower ... more green and higher is more
# red, mid is yellow"): the best value green, the median yellow, the worst red, linear in value between them
HEAT_GOOD, HEAT_MID, HEAT_BAD = (0x63, 0xBE, 0x7B), (0xFF, 0xEB, 0x84), (0xF8, 0x69, 0x6B)
SHOWN_STEP = 0.01                # the tables show GOSPA to 2 decimals [deg]
FINAL_ROW_H = 0.27               # the closing table's body rows [in]: its 18 rows fit above the note
# RMS and MD next to GOSPA (2026-11-29, the user: "in the presentation i want also the rms and md in addition to the
# gospa"): the bench's own cell slots (eval_150.py's cell_layout), shown on one extra slide after each GOSPA table
RMS_SLOT, MD_SLOT = 0, 1         # [0] RMS over the detected sources [deg], [1] MD, the share of sources missed [%]
MAP_SLOT = 3                     # [3] MAP, the mean of max(0, 1 - error/budget) over all sources [%]
DET_CAP = inspect.signature(S.score_scene).parameters["cap_deg"].default   # detected: within min(cap, half the gap)
RMS_MD = ("RMS°", "MD %")        # each scenario's (or algorithm's) two sub-columns
ALG_W = 3.3                      # the per-column RMS/MD table's algorithm column [in]
FINAL_LEAD_W = (1.4, 1.25)       # the closing RMS/MD table's scenario and train -> test columns [in]
FINAL_CRLB_W = 0.75              # ... and its CRLB column [in]
FINAL_W = (1.5, 1.3, 1.2, 1.0)   # the closing GOSPA table: scenario, train -> test, each algorithm, CRLB [in]
KIND = {LITE: "network + likelihood", DFM: "network + likelihood", DU: "unfolded MFOCUSS",
        "SubspaceNet-MUSIC": "network + MUSIC + ML refine",
        "MFOCUSS": "classical", "MFOCUSS tuned": "classical, per-scene (λ, p)", ML_2D: "classical, joint", "IAA": "classical",
        "MUSIC (classical)": "classical", ML_BS: "classical", RAW_MF: "classical, the baseline"}

# ---- settings, read from the code and the checkpoints ----
_CFG = (REPO / "src/config/subspaceNet.yaml").read_text(encoding="utf-8")
T_SNAP = int(re.search(r"^\s*T:\s*(\d+)", _CFG, re.M).group(1))
N_EL = int(re.search(r"^\s*N:\s*(\d+)", _CFG, re.M).group(1))
DOA_LO, DOA_HI = map(float, re.search(r"^\s*doa_range:\s*\[([^\]]+)\]", _CFG, re.M).group(1).split(","))
_E_SRC = (REPO / "deck/eval_150.py").read_text(encoding="utf-8")
C_COLS = __import__("ast").literal_eval(re.search(r"^COLUMNS\s*=\s*(\[.*\])", _E_SRC, re.M).group(1))
GAPS = sorted({float(g) for g in re.findall(r'"\w+":\s*\(2, ([\d.]+),', _E_SRC)})
M_OF = {k: int(v) for k, v in re.findall(r'"(\w+)":\s*\((\d), ', _E_SRC)}   # sources per scenario (eval_150.SCEN)
assert "du_deploy" in C.META, "the bench predates DU's prior refinement (2026-11-23): rescore it (eval_150.py 400 --add-count)"
ANG_HI = inspect.signature(S.draw_angles).parameters["hi"].default
SET_NAME = {"synth": "synthetic", "datasim": "DataSim"}
COL_TXT = {c: f"trained on {SET_NAME[d]} scenes, tested on {SET_NAME['datasim' if sim else 'synth']} scenes"
           for c, d, sim in C_COLS}                  # eval_150.COLUMNS: (column, weight set, tested on DataSim)
_SD = torch.load(REPO / "data/weights/doaformerlite_150MHz_synth.pt", map_location="cpu")
N_LEARNED = sum(v.numel() for k, v in _SD.items() if v.dtype.is_floating_point and not k.startswith("map_"))
D = _SD["pos_embed"].shape[1]
_layers = lambda sd, part: len({k.split(".")[2] for k in sd if k.startswith(f"{part}.layers.")})
N_ENC, N_DEC = _layers(_SD, "encoder"), _layers(_SD, "decoder")
_DF = torch.load(REPO / "data/weights/doaformermap_150MHz_synth.pt", map_location="cpu")   # since 2026-12-07
DF_D, DF_ENC, DF_DEC = _DF["pos_embed"].shape[1], _layers(_DF, "encoder"), _layers(_DF, "decoder")
DF_PARAMS = sum(v.numel() for k, v in _DF.items() if v.dtype.is_floating_point and not k.startswith("map_"))
WAVELEN = S.C_M_S / 150e6
APERTURE = (N_EL - 1) * S.ELEMENT_SPACING_M
DUW = json.loads((REPO / "data/weights/du_hof_150MHz_synth.json").read_text())
K_DU = DUW["K"]
DU_PARAMS = C.J("du_params.json")["synth"]["learned_params"]
COST = C.J("net_cost.json")
HOLD = C.J("top3_holdout.json")
TR = np.load(C.RES / "eval_150_traces.npz")
shown = C.shown
acc = C.C_ACC
kb = lambda n_float32: 4 * n_float32 / 1e3


def bound(s, c):
    """The CRLB on GOSPA's scale: the stored cell is a per-source RMS; GOSPA adds the M sources, so b * sqrt(M)."""
    return C.CELLS[f"{s}|{c}|CRLB"][0] * np.sqrt(M_OF[s])


def mean_pair(m):
    return float(np.mean([C.g4(s, c, m) for s in C.PAIRS for c in C.COLS]))


def mean_single(m):
    return float(np.mean([C.g4("single", c, m) for c in C.COLS]))


@functools.lru_cache(maxsize=None)
def md_exact(s, c, m):
    """A cell's MD [%] recounted from the bench's stored estimates by its own score_scene: the cell table keeps
    MD only to a whole percent, too coarse for a mean shown to 0.1 (checked against the table below)."""
    ck = c.replace("→", "-to-")
    miss = ng = 0
    for e, t in zip(TR[f"{s}__{ck}____est__{m}"], TR[f"{s}__{ck}____az"]):
        _, mi, n, _ = S.score_scene(e[np.isfinite(e)], t)
        miss += mi; ng += n
    return 100 * miss / max(ng, 1)


def mean_pair_of(m, slot):
    """An algorithm's mean of one cell field (RMS_SLOT, MD_SLOT or MAP_SLOT) over the two-source cells; MD from
    md_exact."""
    f = md_exact if slot == MD_SLOT else (lambda s, c, m: C.CELLS[f"{s}|{c}|{m}"][slot])
    return float(np.mean([f(s, c, m) for s in C.PAIRS for c in C.COLS]))


def gospa_table():
    """Per-scene GOSPA of every deployed row in every cell, from the bench's stored estimates (as _pair_word reads them)."""
    tr = TR
    out = {}
    for s in C.SCEN:
        for c in C.COLS:
            ck = c.replace("→", "-to-")
            gt = tr[f"{s}__{ck}____az"]
            for m in ROWS:
                out[s, c, m] = np.array([S.gospa_sets(e[np.isfinite(e)], t)
                                         for e, t in zip(tr[f"{s}__{ck}____est__{m}"], gt)])
    return out


def ranking(seed, G):
    """Every deployed row against every other in all 15 cells by the bench's paired bootstrap (build_deck._pair_word's
    rule, drawn with this seed): cells won and lost per row, head-to-head [beats, ties, trails] per ordered pair, and the
    order by won minus lost (equal: the lower mean pair GOSPA first)."""
    rows = ROWS
    won, lost, h2h = dict.fromkeys(rows, 0), dict.fromkeys(rows, 0), {}
    rms = lambda v: np.sqrt(np.mean(v ** 2, axis=-1))
    for s in C.SCEN:
        for c in C.COLS:
            n = len(G[s, c, rows[0]])
            idx = np.random.default_rng(seed).integers(0, n, (B._BOOT, n))
            r = {m: rms(G[s, c, m][idx]) for m in rows}
            for i, a in enumerate(rows):
                for b in rows[i + 1:]:
                    lo, hi = np.percentile(r[a] - r[b], B._BOOT_CI)
                    k = 0 if hi < 0 else 2 if lo > 0 else 1                 # a beats, ties, trails b
                    h2h.setdefault((a, b), [0, 0, 0])[k] += 1
                    h2h.setdefault((b, a), [0, 0, 0])[2 - k] += 1
    for (a, b), (bt, _, tr_) in h2h.items():
        won[a] += bt; lost[a] += tr_
    return sorted(rows, key=lambda m: (lost[m] - won[m], mean_pair(m))), won, lost, h2h


G_SCENES = gospa_table()
assert all(round(md_exact(s, c, m)) == C.CELLS[f"{s}|{c}|{m}"][MD_SLOT] for s in C.PAIRS for c in C.COLS for m in ROWS), \
    "md_exact does not reproduce the bench's MD cells"
RANK_WL, WON, LOST, H2H = ranking(B._BOOT_SEED, G_SCENES)   # head-to-head verdicts; won/lost for the Swin/Caps and
                                                           # progress decks
RANK = sorted(ROWS, key=lambda m: (mean_pair(m), mean_single(m)))   # the slides' order: two-source GOSPA, lower first
                                                                    # (2026-12-25, the user: won/lost was unclear)
for _a in EXPECTED_TOP:                     # the same verdicts as the bench's own _pair_word, on the rows the slides name
    for _b in ROWS:
        if _a != _b:
            _w = [B._pair_word(s, c, _a, _b) for s in C.SCEN for c in C.COLS]
            assert H2H[_a, _b] == [_w.count("beats"), _w.count("ties with"), _w.count("trails")], (_a, _b)
ORDERS = [RANK_WL] + [ranking(sd, G_SCENES)[0] for sd in range(B._BOOT_SEED + 1, B._BOOT_SEED + 1 + RANK_SEEDS)]
RANGE = {m: (min(o.index(m) for o in ORDERS) + 1, max(o.index(m) for o in ORDERS) + 1) for m in ROWS}
TOP = RANK[:TOP_N]
assert TOP[0] == FIRST and set(TOP) == set(EXPECTED_TOP), f"the bench's top {TOP_N} is now {TOP}"
assert all(o[0] == FIRST and set(o[:TOP_N]) == set(EXPECTED_TOP) for o in ORDERS), \
    "the winner or the top-3 set depends on the bootstrap seed: revisit these slides"
rank_txt = lambda m: f"{RANK.index(m) + 1}"


def trails_txt(m):
    """The rows m trails in some bench cell (paired bootstrap), and in how many cells."""
    tr = {b: H2H[m, b][2] for b in ROWS if b != m and H2H[m, b][2]}
    return ("Trails no algorithm in any bench cell" if not tr else
            "Trails only " + ", ".join(f"{shown(b)}, in {n} of {len(C.SCEN) * len(C.COLS)} cells" for b, n in tr.items()))


def hold_count(a, b, word):
    return len(HOLD["verdicts"][f"{a} vs {b}"][word])


# ---------------------------------------------------------------- chart
def chart_top3():
    fig, axes = plt.subplots(1, len(C.COLS), figsize=(10.4, 5.0), sharey=True)
    x = np.arange(len(C.SCEN))
    off = np.linspace(-0.16, 0.16, len(TOP))
    for ax, col in zip(axes, C.COLS):
        for j, m in enumerate(TOP):
            C.mk(ax, x + off[j], [C.g4(s, col, m) for s in C.SCEN], m, ls="-", lw=1.1)
        ax.plot(x, [bound(s, col) for s in C.SCEN], ls="--", color="#999999", lw=1.3, marker="x",
                ms=6, label="CRLB·√M: the reference on GOSPA's scale")
        ax.set_xticks(x, [C.SCEN_LAB[s].replace(" ", "\n", 1).replace("multipath", "multi-\npath") for s in C.SCEN],
                      fontsize=8)
        ax.set_title(col, fontsize=10.5)
        C.style_ax(ax)
    axes[0].set_ylabel("GOSPA [deg], lower is better", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.1))
    return C.save(fig, "impl_top3.png")


def chart_lite_dfm():
    """DoAFormer and DoAFormer-Lite, GOSPA per scenario: one panel per train -> test column, stacked."""
    fig, axes = plt.subplots(len(C.COLS), 1, figsize=(5.6, 6.6), sharex=True, sharey=True)
    x = np.arange(len(C.SCEN))
    for ax, col in zip(axes, C.COLS):
        for m in (DFM, LITE):
            C.mk(ax, x, [C.g4(s, col, m) for s in C.SCEN], m, ls="-", lw=1.1)
        ax.plot(x, [bound(s, col) for s in C.SCEN], ls="--", color="#999999", lw=1.3, marker="x", ms=6,
                label="CRLB·√M (reference)")
        ax.set_title(col, fontsize=10)
        C.style_ax(ax)
    axes[-1].set_xticks(x, [C.SCEN_LAB[s].replace(" ", "\n", 1) for s in C.SCEN], fontsize=8.5)
    axes[len(axes) // 2].set_ylabel("GOSPA [deg], lower is better", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    return C.save(fig, "impl_lite_vs_dfm.png")


# ---------------------------------------------------------------- part 1: the comparison
def s_title():
    sl = B.prs.slides.add_slide(B.prs.slide_layouts[6])
    bg = sl.shapes.add_shape(1, 0, 0, B.prs.slide_width, B.prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = B.THEMES["Overview"][0]; bg.line.fill.background()
    white, pale = RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xDD, 0xE8, 0xF5)
    B._add_text(sl, 0.8, 2.2, 11.7, 1.0, "Direction-of-arrival algorithms", size=40, bold=True, color=white)
    B._add_text(sl, 0.8, 3.25, 11.7, 0.6, f"{len(C.DEPLOYED)} algorithms: how each works, every scenario, the top {TOP_N}, and the choice", size=24, color=pale)
    B._add_text(sl, 0.8, 4.2, 11.7, 0.5, f"{N_EL}-element array · 150 MHz · {T_SNAP} snapshots · one or two sources · "
                "for the implementation team", size=16, color=pale)


def s_task():
    sl = C.slide("The task and the signal model", "Background",
                 f"Given x ({N_EL} × {T_SNAP} complex) and the source count M, return M angles")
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
        f"Sources within ±{DOA_HI:g}°; tests draw them within ±{ANG_HI:g}°",
        f"SNR {S.SNR_DB_RANGE[0]:g}–{S.SNR_DB_RANGE[1]:g} dB per element",
        f"Pairs {GAPS[0]:g}–{S.SEP_MAX_DEG:g}° or {GAPS[1]:g}–{S.SEP_MAX_DEG:g}° apart",
        f"Reuse: two independent sources; the weaker at {S.POWER_IMBALANCE[0]:g}–{S.POWER_IMBALANCE[1]:g}× power",
        f"Multipath: two paths, waveform correlation ρ = {S.RHO_PARTIAL:g}",
    ], size=15)


def s_bench():
    n = C.META["N"]
    sl = C.slide("How the algorithms were compared", "Results",
                 f"One test bench: {len(C.SCEN) * len(C.COLS)} cells of {n} scenes, the same for every algorithm")
    a = acc("Results")
    x0, y0, cw, ch, g = 2.45, 1.85, 1.45, 0.62, 0.12
    for j, col in enumerate(C.COLS):
        C.label(sl, x0 + j * (cw + g), y0 - 0.5, cw, 0.4, col, size=12, color=B.COL_TEXT, bold=True)
    for i, s in enumerate(C.SCEN):
        C.label(sl, 0.2, y0 + i * (ch + g), 2.15, ch, C.SCEN_LAB[s], size=12, color=B.COL_TEXT, bold=True,
                align=PP_ALIGN.RIGHT)
        for j in range(len(C.COLS)):
            C.box(sl, x0 + j * (cw + g), y0 + i * (ch + g), cw, ch, f"{n} scenes", a, size=11)
    budget_db = 10 * np.log10(S.DATASIM_POWER_BUDGET)
    C.label(sl, 0.3, 5.65, 6.8, 0.9, "Columns: training data → test data.\n"
            f"Sim: each source adds {S.DATASIM_NREFL[0]}–{S.DATASIM_NREFL[1]} weak reflections "
            f"(at most {budget_db:.0f} dB in total).", size=11, align=PP_ALIGN.LEFT)
    B._eq_scaled(sl, r"d=\left(\min_{\pi}\sum_{i}\min(|\hat{\theta}_i-\theta_{\pi(i)}|,c)^2+\frac{c^2}{2}\,|M-\hat{M}|\right)^{1/2}",
                 7.3, 1.25, w_max=5.6, h_max=0.75, scale=EQ_SCALE, font=EQ_FONT)
    C.pts(sl, 7.3, 2.15, 5.7, 4.85, [
        f"{N_ALG} algorithms: classical, unfolded and neural; and Hof's MFOCUSS as is, the baseline",
        "Every algorithm is told M",
        f"GOSPA: each angle error capped at {S.GOSPA_C_DEG:g}°; a missing angle costs {S.GOSPA_C_DEG / np.sqrt(2):.1f}°",
        "Pairs: GOSPA adds both sources' squared errors (per source: GOSPA/√2)",
        "Lower GOSPA is better",
        f"Also shown: MAP, the mean of max(0, 1 − error/{S.MAP_BUDGET_DEG:g}°), higher is better; "
        "RMS over the detected sources; MD, the share not detected",
        f"Per cell, a paired bootstrap ({B._BOOT:,} resamples): beats, ties or trails",
        "Rank: two-source GOSPA, lower first",
    ], size=15)


def s_rank():
    sl = C.slide(f"Ranking of the {N_ALG} algorithms and the MFOCUSS baseline", "Results",
                 f"By two-source GOSPA, lower first; the top {TOP_N} are compared next")
    pm = {k: (lambda m, k=k: mean_pair_of(m, k)) for k in (MAP_SLOT, RMS_SLOT, MD_SLOT)}
    rows = [["#", "Algorithm", "Kind", "GOSPA°", "MAP %", "RMS°", "MD %", "One source"]]
    for m in RANK:
        rows.append([rank_txt(m), shown(m), KIND[m], f"{mean_pair(m):.2f}", f"{pm[MAP_SLOT](m):.1f}",
                     f"{pm[RMS_SLOT](m):.2f}", f"{pm[MD_SLOT](m):.1f}", f"{mean_single(m):.2f}"])
    t = C.table(sl, 0.5, 1.25, 12.3, rows, [0.5, 3.1, 2.9, 1.15, 1.0, 1.0, 1.0, 1.65], size=14,
                head_fill=B.THEMES["Results"][0])
    for i in range(1, TOP_N + 1):
        hilite(t, i, range(3))
        for j in range(len(rows[0])):
            t.cell(i, j).text_frame.paragraphs[0].font.bold = True
    body = range(1, len(rows))
    for j, (f, good, dg) in enumerate(((mean_pair, True, 2), (pm[MAP_SLOT], False, 1), (pm[RMS_SLOT], True, 2),
                                       (pm[MD_SLOT], True, 1), (mean_single, True, 2)), 3):
        heat(t, [(i, j) for i in body], [f(m) for m in RANK], low_good=good, digits=dg)
    C.pts(sl, 0.6, 5.0, 12.2, 2.2, [
        f"GOSPA, MAP, RMS, MD: means over the {len(C.PAIRS) * len(C.COLS)} two-source cells; "
        f"one source: GOSPA over its {len(C.COLS)} cells",
        f"GOSPA: errors capped at {S.GOSPA_C_DEG:g}°; a missing angle costs {S.GOSPA_C_DEG / np.sqrt(2):.1f}°",
        f"MAP: the mean of max(0, 1 − error/{S.MAP_BUDGET_DEG:g}°) over all sources; higher is better",
        f"RMS: over the detected sources; MD: the share not detected (error over min({DET_CAP:g}°, half the gap))",
        BASELINE_NOTE], size=14)


def s_top3():
    sl = C.slide(f"The top {TOP_N}: how each works", "SubspaceNet", "All three are told M; two of them are neural networks")
    a = acc("SubspaceNet")
    rows = [(LITE, ["x → 13 tokens", f"transformer\n{N_ENC} + {N_DEC} layers, d = {D}", "per source:\nangle μ, spread σ",
                    "MAP search:\nlikelihood + prior", "M angles"],
             f"{N_LEARNED:,} weights\n({kb(N_LEARNED):.0f} kB)\nnetwork + search"),
            (DFM, ["x → 13 tokens", f"transformer\n{DF_ENC} + {DF_DEC} layers, d = {DF_D}",
                   "per source:\nangle μ, spread σ", "MAP search:\nlikelihood + prior", "M angles"],
             f"{DF_PARAMS:,} weights\n({kb(DF_PARAMS) / 1e3:.1f} MB)\nnetwork + search"),
            (DU, ["x", f"MFOCUSS, up to {K_DU}\niterations; learned\nshifts on λ, p in (0, 1)", "ML refinement\nto exactly M angles",
                  f"MAP search\nwithin ±{C.META['du_deploy']['win_deg']:g}°, prior\non DU's angles", "M angles"],
             f"{DU_PARAMS} learned numbers\nno network")]
    rows.sort(key=lambda r: RANK.index(r[0]))                # in rank order, as slide 7 ranks them
    for k, (m, steps, note) in enumerate(rows):
        y = 1.35 + k * 1.85
        C.label(sl, 0.25, y, 2.5, 1.2, f"#{rank_txt(m)}  {shown(m)}", size=14, color=a, bold=True, align=PP_ALIGN.LEFT)
        C.flow(sl, 2.8, y, 7.7, 1.2, steps, a, gap=0.3, size=11)
        C.label(sl, 10.7, y, 2.4, 1.2, note, size=12, color=B.COL_TEXT, align=PP_ALIGN.LEFT)


def s_choice():
    sl = C.slide(f"Top {TOP_N}: accuracy, and the choice", "Results",
                 f"{C.META['N']} test scenes per point; lower GOSPA is better")
    C.pic(sl, chart_top3(), 0.25, 1.2, w=8.75)
    B._add_card(sl, 9.2, 1.25, 3.9, 0.7, fill=B.COL_CARD_BG2)
    C.label(sl, 9.3, 1.28, 3.7, 0.64, f"Chosen: {shown(CHOSEN)}", size=18, color=B.COL_OK, bold=True)
    b1, t1, tr1 = H2H[(CHOSEN, DFM)]
    b2, t2, _ = H2H[(CHOSEN, DU)]
    h1, h2 = hold_count(CHOSEN, DFM, "beats"), hold_count(CHOSEN, DU, "beats")
    ht1, ht2 = hold_count(CHOSEN, DFM, "ties"), hold_count(CHOSEN, DU, "ties")
    h_trail = hold_count(CHOSEN, DFM, "trails") + hold_count(CHOSEN, DU, "trails")
    C.pts(sl, 9.2, 2.1, 3.95, 4.95, [
        f"{shown(DFM)} ranks first: {DF_PARAMS / N_LEARNED:.0f}× the weights for {tr1} better cells"
        if FIRST != CHOSEN else "Ranks first by two-source GOSPA",
        f"Against {shown(DFM)}: beats {b1}, ties {t1}, trails {tr1} of 15 cells "
        f"(held-out: beats {h1}, ties {ht1}, trails {hold_count(CHOSEN, DFM, 'trails')})",
        f"Beats {shown(DU)} in {b2}, ties {t2} (held-out: {h2}, ties {ht2})",
        trails_txt(CHOSEN)
        + ("; neither of the two held-out" if not h_trail else ""),
        f"Pairs: {mean_pair(CHOSEN):.2f}° vs {mean_pair(DFM):.2f}° and {mean_pair(DU):.2f}°",
        f"One source: {mean_single(CHOSEN):.2f}°, {mean_single(DFM):.2f}°, {mean_single(DU):.2f}°",
        f"{DF_PARAMS / N_LEARNED:.0f}× fewer weights than {shown(DFM)}",
        f"Below the CRLB in {below_txt(CHOSEN)} pair cells. The CRLB assumes unbiased, uncapped errors; "
        "a learned prior is biased",
    ], size=13)
    C.label(sl, 0.3, 6.6, 8.7, 0.4, f"Held-out: {HOLD['meta']['n_per_cell'] * len(HOLD['cells']):,} scenes from other "
            f"seeds (+{HOLD['meta']['offset']:,}), used by no design or tuning script (deck/top3_holdout.py)", size=11)


# ---------------------------------------------------------------- part 2: every algorithm, every scenario; the choice
PAIR_CELLS = [(s, c) for s in C.PAIRS for c in C.COLS]


def few_angles(m, s, c):
    """Scenes of cell (s, c) where row m returned fewer angles than there are sources (the bench's traces)."""
    return int(sum(np.isfinite(e).sum() < M_OF[s] for e in TR[f"{s}__{c.replace('→', '-to-')}____est__{m}"]))


def below(m):
    """Two-source cells where row m's GOSPA is under CRLB * sqrt(M)."""
    return sum(C.g4(s, c, m) < bound(s, c) for s, c in PAIR_CELLS)


def below_txt(m):
    """'n of 12', and how many of those lie under the bound by less than the tables' last digit."""
    close = sum(0 < bound(s, c) - C.g4(s, c, m) < SHOWN_STEP for s, c in PAIR_CELLS)
    return f"{below(m)} of {len(PAIR_CELLS)}" + (f" ({close} by under {SHOWN_STEP:g}°)" if close else "")


def span(v):
    lo, hi = min(v), max(v)
    return f"{lo:.2f}°" if f"{lo:.2f}" == f"{hi:.2f}" else f"{lo:.2f}–{hi:.2f}°"


def bold_lowest(t, i, j0, vals):
    """Bold row i's lowest value(s) as shown (2 decimals), in columns j0, j0 + 1, ..."""
    r2 = [round(v, 2) for v in vals]
    for j, v in enumerate(r2):
        t.cell(i, j0 + j).text_frame.paragraphs[0].font.bold = v == min(r2)


def heat_rgb(v, lo, mid, hi):
    """Excel's three-colour scale: lo green, mid yellow, hi red, linear in value between them."""
    if hi <= lo:
        return RGBColor(*HEAT_GOOD)                          # all equal: every one is the best
    if v <= mid:
        a, b, f = HEAT_GOOD, HEAT_MID, (v - lo) / (mid - lo) if mid > lo else 0.0
    else:
        a, b, f = HEAT_MID, HEAT_BAD, (v - mid) / (hi - mid) if hi > mid else 1.0
    return RGBColor(*(round(x + (y - x) * f) for x, y in zip(a, b)))


def heat(t, cells, vals, low_good=True, digits=2):
    """Fill the table cells [(row, col)] by their values as shown (rounded to digits): the best green, the median
    yellow, the worst red. low_good=False where more is better (MAP)."""
    v = np.round(np.asarray(vals, float), digits) * (1 if low_good else -1)
    lo, mid, hi = float(v.min()), float(np.median(v)), float(v.max())
    for (i, j), x in zip(cells, v):
        cell = t.cell(i, j)
        cell.fill.solid(); cell.fill.fore_color.rgb = heat_rgb(float(x), lo, mid, hi)


def hilite(t, i, cols):
    """The chosen (or top) row's label cells: their numbers carry the heat scale."""
    for j in cols:
        cell = t.cell(i, j)
        cell.fill.solid(); cell.fill.fore_color.rgb = HILITE


rms_of = lambda s, c, m: C.CELLS[f"{s}|{c}|{m}"][RMS_SLOT]
md_of = lambda s, c, m: C.CELLS[f"{s}|{c}|{m}"][MD_SLOT]
crlb_of = lambda s, c: C.CELLS[f"{s}|{c}|CRLB"][0]        # per source: RMS's scale (GOSPA's is this * sqrt(M))
RMS_MD_NOTE = (f"Detected: within {DET_CAP:g}° of its truth and within half the pair's gap, matched one to one. "
               "RMS leaves the missed sources out, so read it with MD.")
pct_span = lambda v: f"{min(v):.0f} %" if f"{min(v):.0f}" == f"{max(v):.0f}" else f"{min(v):.0f}–{max(v):.0f} %"


def head_row(t, i):
    """Style table row i as a header, as C.table styles row 0."""
    for j in range(len(t.columns)):
        cell = t.cell(i, j)
        cell.fill.solid(); cell.fill.fore_color.rgb = B.THEMES["Results"][0]
        p = cell.text_frame.paragraphs[0]
        p.font.bold = True; p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)


def rms_md_table(sl, x, y, w, lead, groups, tail, body, col_w, size, subs=RMS_MD):
    """A table with a two-row header: each group (a scenario or an algorithm) spans its sub-columns (RMS and MD by
    default); the lead and tail columns' names span both header rows. Returns the table; the body starts at row 2."""
    top = list(lead) + [g if k == 0 else "" for g in groups for k in range(len(subs))] + list(tail)
    sub = [""] * len(lead) + list(subs) * len(groups) + [""] * len(tail)
    t = C.table(sl, x, y, w, [top, sub] + body, col_w, size=size, head_fill=B.THEMES["Results"][0])
    head_row(t, 1)
    for j in list(range(len(lead))) + list(range(len(top) - len(tail), len(top))):
        t.cell(0, j).merge(t.cell(1, j))
        t.cell(0, j).vertical_anchor = MSO_ANCHOR.MIDDLE
    for k in range(len(groups)):
        j = len(lead) + k * len(subs)
        t.cell(0, j).merge(t.cell(0, j + len(subs) - 1))
        t.cell(0, j).text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    return t


def bold_lowest_rms_md(t, i, j0, rms, md):
    """Bold row i's lowest RMS and lowest MD (as shown) among the groups starting at column j0."""
    for k, v in enumerate((rms, md)):
        shown_v = [round(x, 2) for x in v]
        for g, x in enumerate(shown_v):
            t.cell(i, j0 + g * len(RMS_MD) + k).text_frame.paragraphs[0].font.bold = x == min(shown_v)


def s_perf(col):
    sl = C.slide(f"All {N_ALG} algorithms and the baseline, every scenario: {col}", "Results",
                 f"GOSPA [deg], {C.META['N']} scenes per scenario; lower is better (green); bold = lowest in its column")
    rows = [["Algorithm"] + [C.SCEN_LAB[s] for s in C.SCEN]]
    rows += [[shown(m)] + [f"{C.g4(s, col, m):.2f}" for s in C.SCEN] for m in RANK]
    rows.append(["CRLB·√M (reference)"] + [f"{bound(s, col):.2f}" for s in C.SCEN])
    t = C.table(sl, 0.5, 1.25, 12.3, rows, [3.8] + [8.5 / len(C.SCEN)] * len(C.SCEN), size=14,
                head_fill=B.THEMES["Results"][0])
    for j, s in enumerate(C.SCEN, 1):                       # bold the lowest of each column; colour it
        r2 = [round(C.g4(s, col, m), 2) for m in RANK]
        for i, v in enumerate(r2, 1):
            t.cell(i, j).text_frame.paragraphs[0].font.bold = v == min(r2)
        heat(t, [(i, j) for i in range(1, len(RANK) + 1)], r2)
    hilite(t, RANK.index(CHOSEN) + 1, [0])
    for j in range(len(rows[0])):
        p = t.cell(len(rows) - 1, j).text_frame.paragraphs[0]
        p.font.italic = True; p.font.color.rgb = B.COL_SUB
    one = {m: C.g4("single", col, m) for m in RANK}
    worst = max(one, key=one.get)
    n_low = sum(round(C.g4(s, col, CHOSEN), 2) == min(round(C.g4(s, col, m), 2) for m in RANK) for s in C.PAIRS)
    fa = [few_angles(ML_BS, s, col) for s in C.PAIRS]
    C.pts(sl, 0.6, 5.3, 12.2, 1.45, [
        f"{col}: {COL_TXT[col]}; the classical rows are not trained",
        f"{shown(CHOSEN)}: lowest in " + (f"all {n_low}" if n_low == len(C.PAIRS) else f"{n_low} of {len(C.PAIRS)}")
        + " two-source scenarios",
        f"One source: {span([v for m, v in one.items() if m != worst])} for all but {shown(worst)}, at {one[worst]:.2f}°",
        f"{shown(ML_BS)}: {span([C.g4(s, col, ML_BS) for s in C.PAIRS])} on two sources; fewer than 2 angles in "
        f"{min(fa)}–{max(fa)} of {C.META['N']} scenes",
    ], size=14)
    C.label(sl, 0.5, 6.75, 11.6, 0.35, "CRLB·√M: a reference on GOSPA's scale (M sources); it binds only unbiased estimators"
            f". {BASELINE_NOTE}.", size=11, align=PP_ALIGN.LEFT)


def s_perf_rms_md(col):
    """The GOSPA table's companion: the same rows and scenes, scored as RMS over the detected sources and MD."""
    sl = C.slide(f"All {N_ALG} algorithms and the baseline, every scenario: {col}, RMS and MD", "Results",
                 f"RMS [deg] over the detected sources, MD [%] of the sources missed; {C.META['N']} scenes per "
                 "scenario; lower is better (green); bold = lowest in its column")
    body = [[shown(m)] + [v for s in C.SCEN for v in (f"{rms_of(s, col, m):.2f}", f"{md_of(s, col, m):.0f}")]
            for m in RANK]
    body.append(["CRLB (reference)"] + [v for s in C.SCEN for v in (f"{crlb_of(s, col):.2f}", "—")])
    n_sub = len(RMS_MD) * len(C.SCEN)
    t = rms_md_table(sl, 0.5, 1.25, 12.3, ["Algorithm"], [C.SCEN_LAB[s] for s in C.SCEN], [], body,
                     [ALG_W] + [(12.3 - ALG_W) / n_sub] * n_sub, size=13)
    h0 = 2                                                    # the body's first row
    for j, s in enumerate(C.SCEN):                            # bold the lowest of each sub-column, as shown
        for k, f in enumerate((lambda m: round(rms_of(s, col, m), 2), lambda m: md_of(s, col, m))):
            v = [f(m) for m in RANK]
            for i, x in enumerate(v):
                t.cell(h0 + i, 1 + len(RMS_MD) * j + k).text_frame.paragraphs[0].font.bold = x == min(v)
            heat(t, [(h0 + i, 1 + len(RMS_MD) * j + k) for i in range(len(RANK))], v)
    hilite(t, h0 + RANK.index(CHOSEN), [0])
    for j in range(len(t.columns)):
        p = t.cell(h0 + len(RANK), j).text_frame.paragraphs[0]
        p.font.italic = True; p.font.color.rgb = B.COL_SUB
    low = sum(round(rms_of(s, col, CHOSEN), 2) == min(round(rms_of(s, col, m), 2) for m in RANK) for s in C.PAIRS)
    md_c = [md_of(s, col, CHOSEN) for s in C.PAIRS]
    md_ml = [md_of(s, col, ML_BS) for s in C.PAIRS]
    under = sum(rms_of(s, col, m) < crlb_of(s, col) for s in C.PAIRS for m in RANK)
    C.pts(sl, 0.6, 5.4, 12.2, 1.35, [
        f"{shown(CHOSEN)}: lowest RMS in " + (f"all {low}" if low == len(C.PAIRS) else f"{low} of {len(C.PAIRS)}")
        + f" two-source scenarios, missing {pct_span(md_c)} of the sources",
        f"{shown(ML_BS)} misses {pct_span(md_ml)} of the sources in pairs: its RMS covers only the rest",
        # 2026-11-29 verifier: skipped misses alone cannot explain Lite under the bound at MD 0 %; its prior can
        f"{under} of {len(RANK) * len(C.PAIRS)} two-source RMS values sit under the CRLB. RMS skips the misses; "
        "the CRLB covers only unbiased estimators, and a learned prior is biased",
    ], size=14)
    C.label(sl, 0.5, 6.75, 11.6, 0.4, f"{RMS_MD_NOTE} {BASELINE_NOTE}.", size=11, align=PP_ALIGN.LEFT)


def s_final():
    sl = C.slide(f"{shown(CHOSEN)} and {shown(DFM)} against DU-MFOCUSS, MFOCUSS, the baseline and ML", "Results",
                 f"GOSPA [deg] in every cell; lower is better (green); bold = lowest of the {len(FINAL)}")
    rows = [["Scenario", "Train → test"] + [shown(m) + (" (chosen)" if m == CHOSEN else "") for m in FINAL]
            + ["CRLB·√M"]]
    vals = []
    for s in C.SCEN:
        for k, c in enumerate(C.COLS):
            vals.append([C.g4(s, c, m) for m in FINAL])
            rows.append([C.SCEN_LAB[s] if k == 0 else "", c] + [f"{v:.2f}" for v in vals[-1]] + [f"{bound(s, c):.2f}"])
    for name, f, scens in (("Two sources, mean", mean_pair, C.PAIRS), ("One source, mean", mean_single, ["single"])):
        vals.append([f(m) for m in FINAL])
        rows.append([name, ""] + [f"{v:.2f}" for v in vals[-1]]
                    + [f"{np.mean([bound(s, c) for s in scens for c in C.COLS]):.2f}"])
    t = C.table(sl, 0.5, 1.2, 12.3, rows, list(FINAL_W[:2]) + [FINAL_W[2]] * len(FINAL) + [FINAL_W[3]], size=12,
                head_fill=B.THEMES["Results"][0])
    for i in range(1, len(rows)):
        t.rows[i].height = Inches(FINAL_ROW_H)
        bold_lowest(t, i, 2, vals[i - 1])
        heat(t, [(i, 2 + j) for j in range(len(FINAL))], vals[i - 1])
    for k in range(len(C.SCEN)):                             # one scenario label per block of columns
        r = 1 + k * len(C.COLS)
        t.cell(r, 0).merge(t.cell(r + len(C.COLS) - 1, 0))
        t.cell(r, 0).vertical_anchor = MSO_ANCHOR.MIDDLE
    for r in (len(rows) - 2, len(rows) - 1):
        t.cell(r, 0).merge(t.cell(r, 1))
        t.cell(r, 0).text_frame.paragraphs[0].font.bold = True
    b1, t1, tr1 = H2H[CHOSEN, DFM]
    C.label(sl, 0.5, 6.45, 11.6, 0.6, f"{shown(CHOSEN)}: the memory-light DoAFormer (against {shown(DFM)}: beats {b1}, "
            f"ties {t1}, trails {tr1} of 15 cells, with {DF_PARAMS / N_LEARNED:.0f}× fewer weights). {BASELINE_NOTE}.\n"
            f"ML: Hof's beamscan ML, and the joint search over both angles (ML-2D).",
            size=12, align=PP_ALIGN.LEFT)


def s_final_rms_md():
    """The closing table's companion: the same five rows and cells, scored as RMS over the detected sources and MD."""
    sl = C.slide(f"{shown(CHOSEN)} and {shown(DFM)} against DU-MFOCUSS, MFOCUSS, the baseline and ML: RMS and MD",
                 "Results",
                 f"RMS [deg] over the detected sources, MD [%] of the sources missed; lower is better (green); "
                 f"bold = lowest of the {len(FINAL)}")
    body, vals = [], []
    for s in C.SCEN:
        for k, c in enumerate(C.COLS):
            vals.append(([rms_of(s, c, m) for m in FINAL], [md_of(s, c, m) for m in FINAL]))
            body.append([C.SCEN_LAB[s] if k == 0 else "", c]
                        + [v for r, d in zip(*vals[-1]) for v in (f"{r:.2f}", f"{d:.0f}")] + [f"{crlb_of(s, c):.2f}"])
    for name, scens in (("Two sources, mean", C.PAIRS), ("One source, mean", ["single"])):
        mean = lambda f: [float(np.mean([f(s, c, m) for s in scens for c in C.COLS])) for m in FINAL]
        vals.append((mean(rms_of), mean(md_of)))
        body.append([name, ""] + [v for r, d in zip(*vals[-1]) for v in (f"{r:.2f}", f"{d:.0f}")]
                    + [f"{np.mean([crlb_of(s, c) for s in scens for c in C.COLS]):.2f}"])
    n_sub = len(RMS_MD) * len(FINAL)
    sub_w = (12.3 - sum(FINAL_LEAD_W) - FINAL_CRLB_W) / n_sub
    t = rms_md_table(sl, 0.5, 1.2, 12.3, ["Scenario", "Train → test"],
                     [shown(m) + (" (chosen)" if m == CHOSEN else "") for m in FINAL], ["CRLB"], body,
                     list(FINAL_LEAD_W) + [sub_w] * n_sub + [FINAL_CRLB_W], size=11)
    h0, j0 = 2, len(FINAL_LEAD_W)                             # the body's first row and the first algorithm's column
    for i in range(h0, h0 + len(body)):
        t.rows[i].height = Inches(FINAL_ROW_H)
        bold_lowest_rms_md(t, i, j0, *vals[i - h0])
        for k, (v, dg) in enumerate(zip(vals[i - h0], (2, 0))):
            heat(t, [(i, j0 + len(RMS_MD) * g + k) for g in range(len(FINAL))], v, digits=dg)
    for k in range(len(C.SCEN)):                             # one scenario label per block of columns
        r = h0 + k * len(C.COLS)
        t.cell(r, 0).merge(t.cell(r + len(C.COLS) - 1, 0))
        t.cell(r, 0).vertical_anchor = MSO_ANCHOR.MIDDLE
    for r in (h0 + len(body) - 2, h0 + len(body) - 1):
        t.cell(r, 0).merge(t.cell(r, 1))
        t.cell(r, 0).text_frame.paragraphs[0].font.bold = True
    C.label(sl, 0.5, 6.6, 11.6, 0.45, f"{RMS_MD_NOTE} {BASELINE_NOTE}.", size=11, align=PP_ALIGN.LEFT)


def s_why():
    sl = C.slide(f"Why {shown(CHOSEN)}: against each of the other {N_ALG - 1} and the baseline", "Final",
                 f"Verdicts over the 15 cells by the paired bootstrap; its own two-source mean: "
                 f"{mean_pair(CHOSEN):.2f}°")
    refined = [m for m in C.DEPLOYED if m in C.META["count_refined"] and m != DU]
    near = lambda m: max(abs(C.g4(s, c, m) - C.g4(s, c, ML_2D)) for s, c in PAIR_CELLS)
    fa = [few_angles(ML_BS, s, c) for s, c in PAIR_CELLS]
    why = {DFM: f"The same design and MAP readout; {DF_PARAMS / N_LEARNED:.0f}× the weights. Lite keeps memory low",
           DU: f"{DU_PARAMS} learned numbers tune MFOCUSS; no learned prior on the angles",
           "SubspaceNet-MUSIC": "MUSIC on a learned covariance, then an ML refine; no learned prior on the angles",
           ML_2D: f"The same fit, but no prior and a global search; below the CRLB in {below_txt(ML_2D)} cells",
           ML_BS: f"A 1-D beam scan: fewer than 2 angles in {min(fa)}–{max(fa)} of {C.META['N']} two-source scenes",
           RAW_MF: f"Its own peaks, no likelihood check; its ML refine alone cuts the pair mean to {mean_pair(BASE):.2f}°",
           **{m: f"Its peaks seed an ML refine; it ends within {near(m):.2f}° of ML-2D's GOSPA" for m in refined}}
    others = [m for m in RANK if m != CHOSEN]
    rows = [["Against", "Chosen beats / ties / trails", "Its two-source mean", "Why the chosen"]]
    rows += [[shown(m), " / ".join(map(str, H2H[CHOSEN, m])), f"{mean_pair(m):.2f}°", why[m]] for m in others]
    t = C.table(sl, 0.4, 1.25, 12.5, rows, [2.9, 1.75, 1.45, 6.4], size=13, head_fill=B.THEMES["Final"][0])
    heat(t, [(i, 2) for i in range(1, len(rows))], [mean_pair(m) for m in others])
    n_ties = sum(H2H[CHOSEN, m][1] for m in others)
    n_one = sum(B._pair_word("single", c, CHOSEN, m) == "ties with" for c in C.COLS for m in others)
    C.pts(sl, 0.6, 4.95, 12.2, 1.9, [
        f"Ties: {n_one} of {n_ties} are one-source cells, where most rows reach the same error",
        f"{shown(CHOSEN)}'s search: ML-2D's fit, weighted by β, plus the network's prior (μ, σ), near μ",
        "Trails: none, against any of them, in any cell" if not any(H2H[CHOSEN, m][2] for m in others)
        else f"Trails: {sum(H2H[CHOSEN, m][2] for m in others)} cells",
    ], size=14)


def s_advantages():
    sl = C.slide(f"Why {shown(CHOSEN)}: advantages and limits", "Final",
                 "The network says where to look; the exact likelihood decides")
    a = acc("Final")
    xs, bw = C.flow(sl, 0.4, 1.3, 12.5, 1.0, [f"x ({N_EL} × {T_SNAP}), and M", "network, per source:\nangle μ, spread σ",
                                              "MAP search:\nlikelihood + prior", "M angles"], a, size=13)
    C.label(sl, xs[1], 2.35, bw, 0.35, "learned from training scenes", size=11)
    C.label(sl, xs[2], 2.35, bw, 0.35, "ML-2D's fit, weighted by β", size=11)
    n_low = sum(round(C.g4(s, c, CHOSEN), 2) == min(round(C.g4(s, c, m), 2) for m in ROWS) for s, c in PAIR_CELLS)
    classical = [m for m in C.DEPLOYED if KIND[m].startswith("classical")]
    one_ties = all(B._pair_word("single", c, CHOSEN, m) == "ties with" for c in C.COLS for m in classical)
    multi = [s for s in C.PAIRS if s.startswith("multipath")]
    mp = lambda m: np.mean([C.g4(s, c, m) for s in multi for c in C.COLS])
    h1, h2 = hold_count(CHOSEN, DFM, "beats"), hold_count(CHOSEN, DU, "beats")
    h_trail = hold_count(CHOSEN, DFM, "trails") + hold_count(CHOSEN, DU, "trails")
    cpu = COST["cpu"]["ms_batch1"]
    B._add_text(sl, 0.5, 2.85, 7.6, 0.4, "Advantages", size=17, bold=True, color=B.COL_OK)
    C.pts(sl, 0.5, 3.3, 7.6, 3.7, [
        f"Lowest GOSPA in {n_low} of {len(PAIR_CELLS)} two-source cells, among all {N_ALG} and the baseline",
        trails_txt(CHOSEN),
        "One source: ties every classical row" if one_ties else "One source: see the tables",
        f"Multipath, mean: {mp(CHOSEN):.2f}°; {shown(DU)} {mp(DU):.2f}°, {shown(BASE)} {mp(BASE):.2f}°, "
        f"{shown(ML_2D)} {mp(ML_2D):.2f}°",
        f"Held-out scenes, never tuned on: beats {shown(DFM)} in {h1}, {shown(DU)} in {h2} of 15"
        + ("; trails neither" if not h_trail else ""),
        f"{N_LEARNED:,} weights ({kb(N_LEARNED):.0f} kB): {DF_PARAMS / N_LEARNED:.0f}× fewer than {shown(DFM)}",
    ], size=14)
    B._add_text(sl, 8.5, 2.85, 4.5, 0.4, "Limits", size=17, bold=True, color=B.COL_WARN)
    C.pts(sl, 8.5, 3.3, 4.5, 3.7, [
        f"Learned: 1–{max(M_OF.values())} sources, T = {T_SNAP} snapshots; outside that, retrain",
        f"Below the CRLB in {below_txt(CHOSEN)} two-source cells: the CRLB assumes unbiased, uncapped errors",
        f"CPU, one thread, per scene: {cpu[CHOSEN]['single']:.1f} / {cpu[CHOSEN]['reuse15']:.1f} ms "
        f"(one / two sources); {shown(DFM)} {cpu[DFM]['single']:.1f} / {cpu[DFM]['reuse15']:.1f} ms",
        "M must be given, as for every algorithm here",
        *([f"Trails {shown(DFM)} in {H2H[CHOSEN, DFM][2]} of 15 cells: the price of "
           f"{DF_PARAMS / N_LEARNED:.0f}× fewer weights"] if H2H[CHOSEN, DFM][2] else []),
    ], size=14)


# ---------------------------------------------------------------- part 1b: each algorithm's equations
HOF_D = {k: p.default for k, p in inspect.signature(HofDOA.__init__).parameters.items() if p.default is not p.empty}
DUH_D = {k: p.default for k, p in inspect.signature(DUHofMFOCUSS.__init__).parameters.items() if p.default is not p.empty}
LD = {k: p.default for k, p in inspect.signature(DoAFormerLite.__init__).parameters.items() if p.default is not p.empty}
READOUT = {d: {k: float(torch.load(REPO / f"data/weights/doaformerlite_150MHz_{d}.pt", map_location="cpu")[k])
               for k in ("map_beta_single", "map_beta_pair_inc", "map_beta_pair_coh", "map_kappa")}
           for d in SET_NAME}
READOUT_DFM = {d: {k: float(torch.load(REPO / f"data/weights/doaformermap_150MHz_{d}.pt", map_location="cpu")[k])
                   for k in ("map_beta_pair_inc", "map_beta_pair_coh", "map_kappa")} for d in SET_NAME}
TAU = int(re.search(r"^\s*tau:\s*(\d+)", _CFG, re.M).group(1))            # SubspaceNet's autocorrelation lags
AP_SWEEPS = int(re.search(r"^AP_MAX_ITER\s*=\s*(\d+)", _E_SRC, re.M).group(1))
EDGE_DEG = C.META["refine_drop_edge"]["cone_edge_deg"]   # the refinement drops pair angles on this edge
AP_TOL = float(re.search(r"^AP_TOL_DEG\s*=\s*([\d.]+)", _E_SRC, re.M).group(1))
MIN_SEP = C.META["ml_min_peak_sep_deg"]
GRID_STEP = C.META["ml_grid_step_deg"]
DEP = C.META["du_deploy"]
ECHO_ON = DEP.get("echo_rule", True)                  # DU's echo rule (off since 2026-11-30, the fixed generator)
PAIR_LAMBDA = C.META["mfocuss_pair_lambda"]
_SSN = {d: torch.load(REPO / f"data/weights/music_150MHz_{d}.pt", map_location="cpu") for d in SET_NAME}
SSN_WR = {d: float(sd["residual_weight"]) for d, sd in _SSN.items()}          # SubspaceNet's learned residual weight
head_n = lambda sd: sum(v.numel() for k, v in sd.items() if k.startswith("count_head") and v.dtype.is_floating_point)
SSN_SEP = inspect.signature(MUSIC.__init__).parameters["peak_min_sep_deg"].default   # its MUSIC's peak spacing
EQ_FONT, EQ_SCALE = 20, 1.0      # every equation rendered at this font, placed at this share of its natural size
EQ_W, EQ_ZONE_H = 8.0, 0.72       # an equation's zone [in]: only one too big for it is shrunk further
NOTES_X, NOTES_W = 8.85, 4.2      # the notes column [in]
EQ_THEME = "Background"


NOTES_BOTTOM = 6.95               # the last block's notes may run down to here [in]


def eq_block(sl, y, name, eqs, notes, last=False):
    """One algorithm: its name, its equations stacked on the left at one common scale, short notes on the right.
    last: the slide's final block, whose notes may run down to NOTES_BOTTOM."""
    a = acc(EQ_THEME)
    C.label(sl, 0.45, y, 7.9, 0.36, name, size=16, color=a, bold=True, align=PP_ALIGN.LEFT)
    yy = y + 0.44
    for e in eqs:
        B._eq_scaled(sl, e, 0.6, yy, w_max=EQ_W, h_max=EQ_ZONE_H, scale=EQ_SCALE, font=EQ_FONT)
        yy += EQ_ZONE_H + 0.1
    C.pts(sl, NOTES_X, y + 0.05, NOTES_W, (NOTES_BOTTOM - y) if last else max(yy - y, 1.3), notes, size=13)
    return yy


def s_eq_refine():
    sl = C.slide("The ML refinement (+ ML refine): M angles that fit the data", EQ_THEME,
                 "It ends MUSIC, MFOCUSS and IAA, and is one of DU's candidates (eval_150.ml_refine_count)")
    y = eq_block(sl, 1.2, "The criterion: deterministic ML",
                 [r"\hat{\theta}=\arg\max_{\theta}\ \mathrm{tr}[P_{A}\hat{R}]=\arg\min_{\theta}\ \mathrm{tr}[P_{A}^{\perp}\hat{R}],"
                  r"\quad P_{A}=A(A^{H}A)^{-1}A^{H},\quad \hat{R}=\frac{1}{T}\sum_{t}x_t x_t^{H}"],
                 ["The waveforms are fitted by least squares and drop out",
                  "The same criterion as ML-2D: the power the M angles explain"])
    y = eq_block(sl, y + 0.12, "One angle at a time: alternating projection",
                 [r"\mathrm{tr}[P_{[A_{-k}\ a(\theta)]}\hat{R}]=\mathrm{tr}[P_{A_{-k}}\hat{R}]+f_k(\theta)",
                  r"f_k(\theta)=\frac{a^{H}P_{-k}^{\perp}\hat{R}P_{-k}^{\perp}a}{a^{H}P_{-k}^{\perp}a},\quad "
                  r"P_{-k}^{\perp}=I-A_{-k}A_{-k}^{+}"],
                 ["A₋ₖ: the other angles' steering vectors, held fixed",
                  "f_k: the power a source at θ adds to them",
                  "Each climb raises the joint fit (Ziskind and Wax, 1988); a spacing jump may lower it"])
    eq_block(sl, y + 0.12, "Update, seeds and stop",
             [r"\theta_k\leftarrow\mathrm{climb}_{f_k}(\theta_k),\qquad "
              r"\theta_{new}=\arg\max_{\theta}\,f(\theta)\ \ \mathrm{(found\ angles\ projected\ out)}"],
             ["Seeds: method's peaks; θ_new adds a missing one",
              "Climb: θₖ stays on its own lobe",
              f"Within {MIN_SEP:g}° of another: the best peak apart",
              f"Stop: no move ≥ {AP_TOL:g}°, or {AP_SWEEPS} sweeps",
              f"Pairs: drop an angle on ±{EDGE_DEG:g}° (DU keeps it)",
              "One source: climb the beamscan's lobe"], last=True)
    C.label(sl, 0.45, 6.3, 8.2, 0.75, REFINE_REFS, size=9.5, align=PP_ALIGN.LEFT)


# The ML refinement's sources (2026-11-29, the user's status list: "ml-refined - add reference to algo")
REFINE_REFS = ("References. Deterministic ML: P. Stoica, A. Nehorai, \"MUSIC, maximum likelihood, and Cramér–Rao bound\", "
               "IEEE Trans. ASSP 37(5):720–741, 1989.  Alternating projection: I. Ziskind, M. Wax, \"Maximum likelihood "
               "localization of multiple sources by alternating projection\", IEEE Trans. ASSP 36(10):1553–1560, 1988.  "
               "Peaks, then a parametric fit (RELAX): J. Li, P. Stoica, \"Efficient mixed-spectrum estimation with "
               "applications to target feature extraction\", IEEE Trans. SP 44(2):281–295, 1996.")


# The worked example (deck/ml_refine_example.py; three slides since 2026-11-24, the user: "I need more explanations
# about the ml refine, make a more elaborate example with steps"). Every number comes from its JSON.
REX = C.J("ml_refine_example.json")
REX_FIG = [REPO / f"data/simulations/Plots/impl/ml_refine_example_{n}.png" for n in (1, 2, 3, 4, 5)]
REX_STEPS = ["① Seeds: the method's peaks", "② Add a missing source by projection",
             "③ Sweep: each angle climbs its own fₖ",
             f"④ Stop: no move ≥ {AP_TOL:g}°, or {AP_SWEEPS} sweeps",
             f"⑤ Pairs: drop an angle left on ±{EDGE_DEG:g}°", "⑥ Report the angles"]
STEP_Y, STEP_H, STEP_GAP = 1.1, 0.52, 0.26      # the step strip [in]
STEP_ON = RGBColor(0xDC, 0xEA, 0xF8)            # a step the slide shows: its fill
STEP_OFF = RGBColor(0xBB, 0xBB, 0xBB)           # the other steps' border, and the arrows
REX_ROW_H = 0.26                                # the sweep table's rows [in]
REX_TOP = STEP_Y + STEP_H + 0.12                # the content below the strip
deg_list = lambda v: " and ".join(f"{a:.1f}°" for a in v)


def refine_steps(sl, active):
    """The refinement's six steps as a strip across the slide; the ones this slide shows are highlighted."""
    n, x0, w = len(REX_STEPS), 0.45, 12.45
    bw = (w - STEP_GAP * (n - 1)) / n
    for k, s in enumerate(REX_STEPS):
        on = k + 1 in active
        bx = x0 + k * (bw + STEP_GAP)
        B._box(sl, bx, STEP_Y, bw, STEP_H, s, acc(EQ_THEME) if on else STEP_OFF, size=10.5, bold=on,
               fill=STEP_ON if on else B.COL_CARD_BG)
        if k:
            C.arrow(sl, bx - STEP_GAP + 0.03, STEP_Y + STEP_H / 2, bx - 0.03, STEP_Y + STEP_H / 2, STEP_OFF)


def pic_box(sl, path, x, y, w, h):
    """A picture scaled to fit w x h, at the box's top, centred across it."""
    from PIL import Image
    with Image.open(path) as im:
        pw, ph = im.size
    k = min(w / pw, h / ph)
    C.pic(sl, str(path), x + (w - pw * k) / 2, y, w=pw * k)
    return y + ph * k


REX_N = 5                                       # the worked example's slides


def rex_title(n, what):
    return f"ML refinement, worked example {n}/{REX_N}: {what}"


def s_refine_ex1():
    r = REX
    sl = C.slide(rex_title(1, "the seed and the added source"), EQ_THEME,
                 f"{C.SCEN_LAB[r['scenario']]}, {r['column']}, scene {r['scene']}: {r['n_elements']} elements, "
                 f"{r['snapshots']} snapshots, {r['snr_db']:.0f} dB; the first scene where Hof's MUSIC returns one angle")
    refine_steps(sl, {1, 2})
    y = pic_box(sl, REX_FIG[0], 0.45, REX_TOP, 12.45, 3.75)
    e = r["eps_pct"]
    C.pts(sl, 0.6, y + 0.08, 12.2, 7.2 - y, [
        f"Truths {deg_list(r['truth'])}, {r['spacing']['truth']:.1f}° apart: one beamscan lobe (dotted, top "
        f"{r['beamscan_top']:.1f}°) covers both",
        f"① Told M = 2, MUSIC returns one peak, {deg_list(r['music'])}: that is the seed",
        f"② f(θ) is the power a source at θ would add, with the seed projected out. Its top more than "
        f"{r['min_sep_deg']:g}° from the seed is {r['added']:.1f}°: the added angle",
        f"Fit: the share of the power the angles leave unexplained, tr[P⊥R] / tr R (R: the sample covariance)",
        f"The seed alone leaves {e['seed']:.1f}% unexplained; the seed and the added angle {e['start']:.2f}%",
    ], size=13)


def s_refine_ex2():
    r = REX
    sw, e = r["sweeps"], r["eps_pct"]
    sl = C.slide(rex_title(2, "the sweeps"), EQ_THEME,
                 "③ Each angle in turn climbs its own fₖ, the other angle held fixed; ④ stop when no angle moves")
    refine_steps(sl, {3, 4})
    pic_box(sl, REX_FIG[1], 0.3, REX_TOP, 5.3, 7.25 - REX_TOP)
    t1, t2 = (min(r["truth"], key=lambda t: abs(t - sw[-1][a])) for a in ("angle1", "angle2"))
    rows = [["Sweep", "Angle 1 [°]", "Angle 2 [°]", "Spacing [°]", "Centre [°]", "Unexplained [%]", "Largest move [°]"]]
    rows += [["start (②)" if s["sweep"] == 0 else str(s["sweep"]), f"{s['angle1']:.1f}", f"{s['angle2']:.1f}",
              f"{s['spacing']:.1f}", f"{s['centre']:.2f}", f"{s['eps_pct']:.3f}",
              "—" if s["moved"] is None else f"{s['moved']:.1f}"] for s in sw]
    rows.append(["the truths", f"{t1:.1f}", f"{t2:.1f}", f"{r['spacing']['truth']:.1f}", f"{r['centre']['truth']:.2f}",
                 f"{e['truth']:.3f}", "—"])
    tb = C.table(sl, 5.75, REX_TOP + 0.05, 7.2, rows, [0.95, 0.95, 0.95, 0.95, 0.95, 1.2, 1.25], size=10.5,
                 head_fill=acc(EQ_THEME))
    for row in tb.rows:
        row.height = Inches(REX_ROW_H)
    cen = [s["centre"] for s in sw]
    y_txt = REX_TOP + 0.15 + REX_ROW_H * len(rows)
    C.pts(sl, 5.75, y_txt, 7.2, 7.25 - y_txt, [
        "Each update moves one angle: the path runs in horizontal and vertical steps",
        f"Each climb goes uphill on fₖ: the unexplained power never rises, {e['start']:.3f} → {e['end']:.3f}%",
        f"The path runs diagonally: centre within {min(cen):.2f}…{max(cen):.2f}°; "
        f"spacing {r['spacing']['start']:.1f} → {r['spacing']['end']:.1f}°",
        f"④ Sweep {r['n_sweeps']} moves no angle by {r['ap_tol_deg']:g}° or more: stop. "
        f"The cap is {r['ap_max_sweeps']} sweeps",
    ], size=13)


def s_refine_ex3():
    r = REX
    dp, gtop, sw = r["dips"], r["global_top"], r["sweeps"]
    assert dp, "the example scene has no dip: drop this slide"
    k, after = dp[0]["angle"], dp[-1]["sweep"] + 1
    gone = after < len(sw)                       # the dip is gone before the last sweep (else it stays to the end)
    small = [s["moved"] for s in sw[1:after]]
    sl = C.slide(rex_title(3, "why the sweeps crawl"), EQ_THEME,
                 f"③ in detail: angle {k}'s fₖ in sweeps {', '.join(map(str, r['crawl_sweeps']))}, "
                 "in thousandths of a dB (mdB)")
    refine_steps(sl, {3})
    y = pic_box(sl, REX_FIG[3], 0.45, REX_TOP, 12.45, 3.3) + 0.08     # shorter: six bullets below it
    C.pts(sl, 0.6, y, 12.2, 7.25 - y, [
        f"Sweeps 1–{after - 1} move each angle only {min(small):.1f}–{max(small):.1f}°: the table's small steps",
        f"From sweep {dp[0]['sweep']}, angle {k}'s fₖ has a higher top near {dp[-1]['higher_top']:.1f}°. "
        f"A dip of {min(-d['dip_db'] for d in dp) * 1000:.2f}–{max(-d['dip_db'] for d in dp) * 1000:.2f} mdB "
        "lies before it",
        "A climb stops at the first top it reaches: it never crosses a dip",
        (f"In sweep {after} the dip is gone: angle {k} climbs {sw[after]['moved']:.1f}° in one update" if gone else
         f"The dip stays to the last sweep: angle {k} stops at {dp[-1]['climb_top']:.1f}°, "
         f"{dp[-1]['higher_by_db'] * 1000:.2f} mdB below that top"),
        "Why climb, then? Each update starts where the angle is, so a seed keeps its own lobe",
        "Jumping to fₖ's global top instead ends at "
        + ("the same pair" if gtop["same_pair"] else deg_list(gtop["pair"]))
        + f". Its last move comes in sweep {gtop['last_move_sweep']}; the climb's in sweep {r['last_move_sweep']}",
    ], size=13)


def s_refine_ex4():
    r = REX
    sl = C.slide(rex_title(4, "the edge rule and the result"), EQ_THEME,
                 f"⑤ A pair angle left on the ±{r['cone_edge_deg']:g}° cone edge is dropped; ⑥ report the angles")
    refine_steps(sl, {5, 6})
    y = pic_box(sl, REX_FIG[2], 0.45, REX_TOP, 12.45, 3.75) + 0.08
    on = "Neither angle is" if r["on_edge"] == 0 else f"{r['on_edge']} angle(s)"
    C.pts(sl, 0.6, y, 12.2, 7.25 - y, [
        f"⑤ {on} on the ±{r['cone_edge_deg']:g}° edge: "
        + ("none is dropped" if r["dropped"] == 0 else f"{r['dropped']} dropped"),
        f"⑥ Reported: {deg_list(r['refined'])}"
        + (", the same pair as ML-2D's exhaustive search" if r["same_as_ml2d"] else ""),
        (f"GOSPA {r['gospa_music']:.2f} → {r['gospa_refined']:.2f}°: MUSIC's missed source had cost "
         f"c²/2 = {r['miss_cost_deg2']:g} deg²" if r["gospa_refined"] < r["gospa_music"] else
         f"GOSPA {r['gospa_music']:.2f} → {r['gospa_refined']:.2f}°, worse: an angle over c/√2 = "
         f"{r['gospa_c_deg'] / np.sqrt(2):.1f}° off costs more than a miss (c²/2 = {r['miss_cost_deg2']:g} deg²)"),
        f"The seed's angle drifts {r['found_err_before']:.1f}° → {r['found_err_after']:.1f}° from its truth; "
        f"the added one ends {r['missed_err_after']:.1f}° off",
        f"Not needed here: a lobe top within {r['min_sep_deg']:g}° of another angle → the best peak apart",
    ], size=13)


def err_rms(parts, key):
    """RMS over sources of ML-2D's errors on the scene without one ingredient."""
    v = parts[key]["errors"]
    return (sum(e * e for e in v) / len(v)) ** 0.5


def moves_most(noise_alone, echoes_alone):
    """Which ingredient moves ML-2D's pair more, by RMS (the noise alone: no echoes; the echoes alone: no noise),
    with its verb."""
    return "noise moves" if noise_alone > echoes_alone else "echoes move"


def s_refine_ex5():
    r = REX
    e, mp = r["eps_pct"], r["ml2d_parts"]
    err = lambda key: " and ".join(f"{v:.1f}°" for v in mp[key]["errors"])
    between = [a["angle"] for a in r["echoes"] if min(r["truth"]) < a["angle"] < max(r["truth"])]
    down = [-a["rx_db_ref"] for a in r["echoes"]]
    sl = C.slide(rex_title(5, "why the result is not the truths"), EQ_THEME,
                 "The data favour the result: this scene's echoes and noise move the best fit")
    refine_steps(sl, {6})
    y = pic_box(sl, REX_FIG[4], 0.45, REX_TOP, 12.45, 3.75) + 0.08
    C.pts(sl, 0.6, y, 12.2, 7.25 - y, [
        f"The truths leave {e['truth']:.2f}% of the power unexplained; the result {e['end']:.2f}%",
        f"The scene has {len(r['echoes'])} unmodelled echoes, {min(down):.0f}–{max(down):.0f} dB below the strongest path"
        + (f". One, at {between[0]:.1f}°, lies between the truths" if len(between) == 1 else
           f". {len(between)} lie between the truths" if between else ""),
        f"ML-2D without the echoes ends {err('without the echoes')} off; without the noise, "
        f"{err('without the noise')}",
        f"So, on this scene, the {moves_most(err_rms(mp, 'without the echoes'), err_rms(mp, 'without the noise'))} "
        "the best fit most" + ("; the search finds that best fit" if r["same_as_ml2d"] else ""),
        f"For scale: this scene's CRB is {r['crb_deg'][0]:.1f}° and {r['crb_deg'][1]:.1f}° per source. "
        "It counts the echoes as noise",
    ], size=13)


# One seed every method misses (deck/ml_refine_hard_seed.py; 2026-11-25, the user, from the GUI: "what is |est-peak|
# column? and why non of the algos cannot deal with this multipath?", then "update gui and presentation").
WEIGHTS = REPO / "data/weights"
CKPT = {LITE: "doaformerlite_150MHz_{d}.pt", DFM: "doaformermap_150MHz_{d}.pt", "SubspaceNet-MUSIC": "music_150MHz_{d}.pt",
        DU: "du_hof_150MHz_{d}.json"}      # each learned model's stored weights, per training set
FLOAT_BYTES = 4                            # a learned number in float32
TASKS_MD = REPO / "tasks.md"
TASKS_FROM = 41                            # the closing section lists the tasks from here on (those with a Date line)
TASKS_PER_SLIDE = 14
TASK_FILL = {"Done": HEAT_GOOD, "Done, not committed": HEAT_MID, "In progress": HEAT_BAD}   # by the status's start
PRX = C.J("prior_refine_example.json")          # deck/prior_refine_example.py: DU's prior refine on one scene
PRX_FIG = REPO / "data/simulations/Plots/impl/prior_refine_example.png"
DU_RAW = C.RAW[DU]                              # "DU-MFOCUSS (raw)": DU's own output, before the prior refine
PROC_SUBS = ("own", "+ prior")                  # the procedure slide's table: DU's own output, and its prior refine
PRE = "pre_gen1130"                              # the results and figures before the generator fix (2026-11-30)
PRE_DU = "pre_dec02"                             # DU's weights and logs of the generator-fix retrain (2026-11-30),
                                                 # backed up before the retrain of 2026-12-02
# The hard seed is the scene the user picked in the GUI on 2026-11-25. The fixed generator draws another scene as
# seed 1, so slides 1-6 keep that scene (the backup of its results and figures); slide 7 shows the new seed 1.
HS = C.J(f"{PRE}/ml_refine_hard_seed.json")
HS_FIG = [REPO / f"data/simulations/results/{PRE}/plots_impl/ml_refine_hard_seed_{n}.png" for n in (1, 2, 3, 4, 5, 6)]
HS_NEW = C.J("ml_refine_hard_seed.json")         # deck/ml_refine_hard_seed.py on the fixed generator
HS_NEW_FIG = REPO / "data/simulations/Plots/impl/ml_refine_hard_seed_1.png"
HS_N = 7                                        # its slides
HS_BEFORE = "the generator before 30 Nov"
# The user, after the first two: "involve more plots and examples for your explanations for clarity" (2026-11-25).
# Slides 1 and 4-6 are those examples; their rows are seed_server.run_ingredients' (the GUI's study).
HS_AS, HS_NOECHO = "as drawn", "no echoes"                       # ml_refine_hard_seed.draw_study's rows
HS_NEW_WAVE, HS_SEED_NOISE = "new waveform", "this seed's noise"   # ... the redrawn-waveform rows, by rho
HS_REPLAY = "ρ = 0, the replay's waveform"                        # ... and seed_draw's one-waveform variant
HS_MIDDLE = (0.25, 0.75)    # "typical": inside the middle half of its peers (figure 4's box); outside: "unusual"
hs_key = lambda rho, what: f"ρ = {rho:g}, {what}"


def typical(frac):
    return "typical" if HS_MIDDLE[0] <= frac <= HS_MIDDLE[1] else "unusual"


def hs_title(n, what):
    return f"A hard seed ({n}/{HS_N}): {what}"


def hs_subtitle(h):
    return (f"{C.SCEN_LAB[h['scenario']]}, {h['column']}, seed {h['seed']}, picked in the GUI on 25 Nov "
            f"({HS_BEFORE}). {h['n_elements']} elements, {h['snapshots']} snapshots, {h['snr_db']:.1f} dB. "
            f"Truths {deg_list(h['truth'])}.")


def hs_slide_no(fn):
    return SLIDES.index(fn) + 1


def s_hard_curves():
    h, cv = HS, HS["curves"]
    sl = C.slide(hs_title(1, "what |est − peak| measures"), EQ_THEME, hs_subtitle(h))
    pic_box(sl, HS_FIG[2], 0.3, 1.15, 8.1, 6.05)
    mu, mf, lt = cv[C.shown("MUSIC (Hof raw)")], cv[C.shown("MFOCUSS")], cv[C.shown("DoAFormer-Lite")]
    assert max(mu["moves"]) == 0, "MUSIC's estimate is no longer its peak"
    C.pts(sl, 8.6, 1.25, 4.45, 5.9, [
        "Each panel: one row's own curve, its peaks (grey ticks) and its estimates",
        f"MUSIC (Hof raw): its estimate, {deg_list(mu['est'])}, is its peak. So |est − peak| = 0",
        f"MFOCUSS + ML refine starts on MFOCUSS's peaks, {deg_list(mf['peaks'])}",
        f"The refinement moves them to {deg_list(mf['est'])}: moves of "
        f"{' and '.join(f'{v:.2f}°' for v in mf['moves'])}. The column shows the larger",
        f"DoAFormer-Lite's curve is the ML likelihood. It peaks at {deg_list(lt['peaks'])}",
        f"Lite reports {deg_list(lt['est'])}: {' and '.join(f'{v:.2f}°' for v in lt['moves'])} off. "
        "Its prior holds it there",
        f"Its MAP step moved the network's own estimate only {h['lite']['map_move']:.2f}°",
        f"That likelihood varies only {lt['y_span_db']:.2f} dB over this view",
        "So the column is a move for refined rows, and a gap for Lite",
    ], size=12.5)


def s_hard_seed1():
    h, rw = HS, HS["rows"]
    sl = C.slide(hs_title(2, "what each row did"), EQ_THEME, hs_subtitle(h))
    pic_box(sl, HS_FIG[0], 0.3, 1.15, 8.1, 6.05)
    mf, mu, lt = rw[C.shown("MFOCUSS")], rw[C.shown("MUSIC (classical)")], rw[C.shown("DoAFormer-Lite")]
    near = {C.shown(m): max(abs(a - b) for a, b in zip(sorted(rw[C.shown(m)]["est"]), h["ml2d"]))
            for m in ("DU-MFOCUSS", "DoAFormer-Lite")}
    worst = min(max(r["errs"]) for r in rw.values())
    k = max((j for j, p in enumerate(mf["peaks"]) if p is not None), key=lambda j: abs(mf["peaks"][j] - mf["est"][j]))
    found = sum(len(r["errs"]) == len(h["truth"]) and max(r["errs"]) <= h["detect_deg"] for r in rw.values())
    iaa_est = rw[C.shown("IAA (Hof raw)")]["est"]
    iaa_rest = [pk for pk in h["iaa"]["peaks"] if all(abs(pk[0] - a) > 0.05 for a in iaa_est)]
    assert len(iaa_rest) == 1 and iaa_rest[0][1] < h["iaa"]["weak_th_db"], "IAA's dropped peak changed"
    iaa2 = iaa_rest[0]
    C.pts(sl, 8.6, 1.25, 4.45, 5.9, [
        f"Moved, |est − peak|: how far a row's estimate lies from the peak it read "
        f"(slide {hs_slide_no(s_hard_curves)})",
        f"MFOCUSS + ML refine moved {mf['moved']:.1f}°: {mf['peaks'][k]:.1f}° → {mf['est'][k]:.1f}°",
        f"MUSIC's curve has one peak. IAA's has two: {iaa2[0]:.1f}° ({iaa2[1]:.1f} dB) falls below "
        f"Hof's weak-peak cut ({h['iaa']['weak_th_db']:.1f} dB)",
        "Each returns one angle; the refinement adds the second by projection",
        f"All three ML-refined rows end at ML-2D's pick, {deg_list(h['ml2d'])}",
        f"DU + prior refine and DoAFormer-Lite land within {max(near.values()):.1f}° of it",
        f"Lite's {lt['moved']:.2f} is its gap to its likelihood's peak, not a move",       # its likelihood: on the ML grid
        f"Its MAP step moves the network's own estimate only {h['lite']['map_move']:.2f}°",
        f"Every row ends {math.floor(worst * 10) / 10:.1f}° or more off a truth",      # rounded down: still true
        f"By the bench's {h['detect_deg']:g}° rule, {found} of {len(rw)} rows still find both truths",
    ], size=12.5)
    assert mu["added"] == 1 and rw[C.shown("IAA")]["added"] == 1, "the 'one peak each' bullet no longer holds"


def s_hard_seed2():
    h = HS
    sl = C.slide(hs_title(3, "why"), EQ_THEME, "The data favour a wrong pair; the paths are nearly coherent")
    y = pic_box(sl, HS_FIG[1], 0.45, 1.15, 12.45, 3.5) + 0.1
    rms = lambda v: (sum(e * e for e in v) / len(v)) ** 0.5
    noise, echo = rms(h["noise_alone"]), rms(h["echoes_alone"])
    cause = (f"On this seed, the {moves_most(noise, echo)} the pair most "
             f"(RMS {max(noise, echo):.1f}° vs {min(noise, echo):.1f}°)")
    deg2 = lambda v: " and ".join(f"{e:.1f}°" for e in v)
    co, cr, hd = h["coherence"], h["cells_rows"], h["hard"]
    fit = (f"The true angles leave {h['eps_truth']:.2f}%: the fit itself prefers the wrong pair"
           if h["eps_ml2d"] < h["eps_truth"] else f"The true angles leave {h['eps_truth']:.2f}%")
    C.pts(sl, 0.6, y, 6.0, 7.25 - y, [
        f"ML-2D's pick, where every ML-refined row ends, leaves {h['eps_ml2d']:.2f}% of the power unexplained",
        fit,
        f"The two paths' waveforms correlate |ρ̂| = {co['sample']:.2f} over {co['snapshots']} snapshots. "
        f"The scene draws ρ = {co['rho']:g}",
        # was "So the sample covariance holds nearly one signal, and MUSIC reads one peak": slide 5/6 now tests
        # that on seed 1's noise over thousands of waveforms (it holds), after one waveform had seemed to refute it
        f"Which ingredient makes the scene hard: slides {hs_slide_no(s_hard_draws)}–{hs_slide_no(s_hard_cell)} test it",
    ], size=12.5)
    C.pts(sl, 6.85, y, 6.1, 7.25 - y, [
        f"Echoes alone (no receiver noise): ML-2D ends {deg2(h['echoes_alone'])} off",
        f"Receiver noise alone (no echoes): {deg2(h['noise_alone'])} off",
        cause,
        f"CRB {deg2(h['crb_deg'])}: the end's errors are {' and '.join(f'{r:.2f}' for r in h['crb_ratio'])} CRB",
        f"A hard seed: ML-2D's error is above {hd['below']} of the cell's {hd['n']} seeds",
        f"Over all {hd['n']} seeds, GOSPA: Lite {cr['DoAFormer-Lite']:.2f}°, DU + prior refine "
        f"{cr['DU-MFOCUSS']:.2f}°, ML-2D {cr['ML-2D (joint)']:.2f}°",
    ], size=12.5)


def s_hard_draws():
    h, ds, c = HS, HS["draw_study"], HS["cell"]
    rho = h["coherence"]["rho"]
    a, ne = ds[HS_AS], ds[HS_NOECHO]
    snr = [(d, ds[f"+{d:g} dB SNR"]) for d in h["snr_steps_db"]]
    w9, w0 = ds[hs_key(rho, HS_NEW_WAVE)], ds[hs_key(0, HS_NEW_WAVE)]
    med = lambda v: v["pct"]["50"]
    two = lambda v: f"{100 * v['music_two']:.0f} %"
    k, e = c["ML-2D (joint)"]["bin_seed"], c["edges"]
    sl = C.slide(hs_title(4, "what makes the scene hard"), EQ_THEME,
                 f"One ingredient redrawn {h['noise_draws']} times; each change judged by a {100 * h['boot_ci']:.0f} % "
                 "paired bootstrap")
    y = pic_box(sl, HS_FIG[3], 0.45, 1.15, 12.45, 3.6) + 0.1
    # the verdicts the conclusion reads, checked on the bootstrap
    more_snr = all(v["median_verdict"] == "lower" for _, v in snr)
    indep = w0["median_verdict"] == "lower"
    no_echo = "easier" if ne["median_verdict"] == "lower" else "no easier"   # "harder" held on one noise seed only
    assert more_snr and indep and ne["median_verdict"] != "lower", "the verdicts changed: rewrite the conclusion"
    C.pts(sl, 0.6, y, 6.0, 7.25 - y, [
        f"Seed 1's signal, fresh noise: ML-2D's median is {med(a):.1f}°",
        f"Seed 1's own draw, {a['seed_rms']:.1f}°, is {typical(a['below_seed'])} for this signal: "
        f"{100 * a['below_seed']:.0f} % do better",
        f"The cell's seeds at {e[k]:g}–{e[k + 1]:g} dB, seed 1's bin: median {c['ML-2D (joint)']['bin_median'][k]:.1f}°",
        f"MUSIC finds two peaks on {two(a)} of these draws",
    ], size=12.5)
    C.pts(sl, 6.85, y, 6.1, 7.25 - y, [
        "; ".join(f"+{d:g} dB: median {med(v):.1f}°" for d, v in snr)
        + ". Two MUSIC peaks: " + ", ".join(two(v) for _, v in snr),
        f"No echoes: median {med(ne):.1f}°, two peaks {two(ne)}. Without them it is {no_echo}",
        f"A new 2nd waveform each draw: median {med(w9):.1f}° at ρ = {rho:g}, {med(w0):.1f}° at ρ = 0",
        f"Two MUSIC peaks: {two(w9)} at ρ = {rho:g}, {two(w0)} at ρ = 0",
        "So on this scene, low SNR and near-coherent paths make it hard; the echoes do not",
    ], size=12.5)


def s_hard_music():
    h, ds, sd = HS, HS["draw_study"], HS["seed_draw"]
    rho = h["coherence"]["rho"]
    b9, b0 = ds[hs_key(rho, HS_SEED_NOISE)], ds[hs_key(0, HS_SEED_NOISE)]
    hi_d = max(h["snr_steps_db"])
    hi, rep = sd[f"+{hi_d:g} dB SNR"], sd[HS_REPLAY]
    lower = [f"+{d:g} dB" for d in h["snr_steps_db"] if d < hi_d]
    med = lambda v: v["pct"]["50"]
    one = lambda v: f"{len(v['music'])} peak{'s' if len(v['music']) > 1 else ''}, at {deg_list(v['music'])}"
    sl = C.slide(hs_title(5, "MUSIC on seed 1's own noise"), EQ_THEME,
                 f"Does near-coherence keep MUSIC at one peak here? First one waveform, then {h['wave_music_draws']}")
    y = pic_box(sl, HS_FIG[4], 0.45, 1.15, 12.45, 3.5) + 0.1
    assert len(hi["music"]) == 2 and all(len(v["music"]) == 1 for n, v in sd.items() if v is not hi), "the peaks changed"
    assert b0["two_verdict"] == "higher", "independent waveforms no longer split MUSIC's peak more often"
    assert b0["two_ci_many"][0] > b9["two_ci_many"][1], "the many-waveform rates overlap"
    share = lambda v, d: f"{100 * v['music_two_many']:.{d}f} % [{100 * v['two_ci_many'][0]:.{d}f}, {100 * v['two_ci_many'][1]:.{d}f}]"
    ml_word = {"within the noise": "coherence barely moves it", "higher": "independent waveforms do not help it",
               "lower": "independent waveforms help it too"}[b0["median_verdict"]]
    C.pts(sl, 0.6, y, 6.0, 7.25 - y, [
        f"As drawn: {one(sd[HS_AS])}",
        f"+{hi_d:g} dB: {one(hi)}. " + (f"{', '.join(lower)} still reads one" if lower else ""),
        f"The replay's one independent waveform (|ρ̂| = {rep['sample_rho']:.2f}): still {one(rep)}",
        f"ML-2D's median on this noise: {med(b9):.1f}° at ρ = {rho:g}, {med(b0):.1f}° at ρ = 0: {ml_word}",
    ], size=12.5)
    C.pts(sl, 6.85, y, 6.1, 7.25 - y, [
        "First claim: near-coherence keeps MUSIC at one peak here",
        "Then that one ρ = 0 waveform seemed to refute it",
        f"Seed 1's noise, {b0['n_many']} new waveforms: two peaks on {share(b0, 0)} at ρ = 0; "
        f"{share(b9, 1)} at ρ = {rho:g}",
        "So the first claim holds: on this noise, coherence keeps MUSIC at one peak",
        f"Yet {100 * (1 - b0['music_two_many']):.0f} % of independent waveforms read one peak too: the SNR is low",
        "Lesson: one redrawn waveform is an anecdote. Redraw it many times",
    ], size=12.5)


def s_hard_cell():
    h, c = HS, HS["cell"]
    ml, lt = c["ML-2D (joint)"], c["DoAFormer-Lite"]
    e = c["edges"]
    n = len(c["snr"])
    rest = lt["bin_median"][1:]
    frac = lambda v: v["bin_below"] / v["bin_n_seed"]
    sl = C.slide(hs_title(6, "the cell's 400 seeds"), EQ_THEME,
                 f"Each dot: one seed of {C.SCEN_LAB[h['scenario']]}, {h['column']}: its stored error against its SNR")
    y = pic_box(sl, HS_FIG[5], 0.45, 1.15, 12.45, 3.5) + 0.1
    assert ml["bin_median"][0] == max(ml["bin_median"]) and lt["bin_median"][0] == max(lt["bin_median"]), \
        "the lowest SNR bin is no longer the worst"
    assert ml["bin_seed"] == lt["bin_seed"]
    C.pts(sl, 0.6, y, 6.0, 7.25 - y, [
        f"ML-2D's median: {ml['bin_median'][0]:.1f}° at {e[0]:g}–{e[1]:g} dB, "
        f"{ml['bin_median'][-1]:.1f}° at {e[-2]:g}–{e[-1]:g} dB",
        f"DoAFormer-Lite's: {lt['bin_median'][0]:.1f}° at {e[0]:g}–{e[1]:g} dB, "
        f"{min(rest):.1f}–{max(rest):.1f}° above",
        "Both medians are highest in the lowest SNR bin",
    ], size=12.5)
    C.pts(sl, 6.85, y, 6.1, 7.25 - y, [
        f"Seed 1 has {h['snr_db']:.1f} dB: only {c['snr_below']} of the {n} seeds have less",
        f"ML-2D: worse than {ml['below']} of {n} seeds; {ml['bin_below']} of {ml['bin_n_seed']} in its bin",
        f"Lite: worse than {lt['below']} of {n}; {lt['bin_below']} of {lt['bin_n_seed']} in its bin",
        f"So ML-2D's error is {typical(frac(ml))} of its SNR; Lite's is {typical(frac(lt))} even for its SNR",
    ], size=12.5)


def s_hard_after():
    """Seed 1 of the same cell on the fixed generator (2026-11-30): another scene, every row's result."""
    h, rw = HS_NEW, HS_NEW["rows"]
    sl = C.slide(hs_title(HS_N, "seed 1 after the fix"), EQ_THEME,
                 f"{C.SCEN_LAB[h['scenario']]}, {h['column']}, seed {h['seed']} on the fixed generator: another scene. "
                 f"{h['snr_db']:.1f} dB. Truths {deg_list(h['truth'])}.")
    pic_box(sl, HS_NEW_FIG, 0.3, 1.15, 8.1, 6.05)
    found = [m for m, r in rw.items() if len(r["errs"]) == len(h["truth"]) and max(r["errs"]) <= h["detect_deg"]]
    best = min(rw, key=lambda m: max(rw[m]["errs"]))
    refined = [m for m, v in h["refined_ends"].items() if np.allclose(v, h["ml2d"])]
    assert h["eps_truth"] > h["eps_ml2d"], "the truths now fit better than ML-2D's pick: rewrite that bullet"
    C.pts(sl, 8.6, 1.25, 4.45, 5.9, [
        f"Slides 1–{HS_N - 1}: the scene of 25 Nov. The generator now draws another one as seed 1",
        f"By the bench's {h['detect_deg']:g}° rule, {len(found)} of {len(rw)} rows find both truths",
        f"{len(refined)} refined rows end at ML-2D's pick, {deg_list(h['ml2d'])}: "
        f"{' and '.join(f'{v:.1f}°' for v in rw[ML_2D]['errs'])} off",
        f"Closest: {best}, {' and '.join(f'{v:.1f}°' for v in rw[best]['errs'])} off",
        f"The truths fit worse than ML-2D's pick: {h['eps_truth']:.2f}% vs {h['eps_ml2d']:.2f}% unexplained",
        f"This seed's CRB: {' and '.join(f'{v:.1f}°' for v in h['crb_deg'])} per source",
    ], size=12.5)


def s_eq_ml():
    sl = C.slide("ML (beamscan) and ML-2D (joint)", EQ_THEME, "Hof's ML reads peaks of one spectrum; ML-2D fits both angles at once")
    y = eq_block(sl, 1.2, shown(ML_BS), [r"P_{BF}(\theta)=\frac{a(\theta)^{H}\hat{R}\,a(\theta)}{\|a(\theta)\|^{2}}"],
                 [f"The M largest peaks more than {MIN_SEP:g}° apart, read within ±{DOA_HI:g}°",
                  "One lobe holds a close pair: often fewer than M peaks"])
    eq_block(sl, y + 0.35, shown(ML_2D),
             [r"\hat{\theta}=\arg\max_{\theta_1<\theta_2}\ \mathrm{tr}\left[(A^{H}A)^{-1}A^{H}\hat{R}A\right],\quad A=[a(\theta_1)\ a(\theta_2)]"],
             [f"Every pair of the {GRID_STEP:g}° grid; a peak of the criterion, more than {MIN_SEP:g}° apart",
              "Equals min tr[P⊥R̂]: the residual power", "One source: the beamscan's top"])


def s_eq_music_iaa():
    sl = C.slide("MUSIC and IAA (each + ML refine)", EQ_THEME, "Two spectra from Hof's code; both end in the ML refinement")
    y = eq_block(sl, 1.2, shown("MUSIC (classical)"),
                 [r"\hat{R}=E\Lambda E^{H},\quad P_{MU}(\theta)=\frac{1}{\|E_n^{H}a(\theta)\|^{2}}"],
                 ["Eₙ: the N − M eigenvectors with the smallest eigenvalues",
                  f"M largest peaks more than {MIN_SEP:g}° apart; then the ML refinement"])
    eq_block(sl, y + 0.35, shown("IAA"),
             [r"R=A\,\mathrm{diag}(p)\,A^{H},\quad s_k=\frac{a_k^{H}R^{-1}X}{a_k^{H}R^{-1}a_k},\quad p_k\leftarrow\|s_k\|^{2}"],
             [f"Uniform start; ≤ {HOF_D['iaa_iters']} passes", "P_IAA = p over the grid: its M largest peaks, "
              "one per cluster", "Then the ML refinement"])
    C.label(sl, 0.45, 6.55, 12.3, 0.4, "Both, and ML on slide 5: Hof's weak-peak filter and edge rules also apply "
            "(src/methods_pack/hof_doa.py)", size=11, align=PP_ALIGN.LEFT)


def s_eq_mfocuss_du():
    sl = C.slide("MFOCUSS and DU-MFOCUSS", EQ_THEME,
                 "Hof's re-weighted sparse recovery; DU's learned shifts on its λ and p, inside (0, 1), and its prior search")
    y = eq_block(sl, 1.2, shown(BASE),
                 [r"\tilde{A}=A\,\Gamma^{1/2}=U\,\mathrm{diag}(\sigma)\,V^{H},\quad "
                  r"\mu=\Gamma^{1/2}V\,\mathrm{diag}\left(\frac{\sigma_i^{1/2}}{\sigma_i+\sqrt{\lambda}}\right)U^{H}X",
                  r"\gamma_i\leftarrow\left(\frac{1}{T}\|\mu_i\|^{2}\right)^{1-p/2},\quad \Gamma=\mathrm{diag}(\gamma)"],
                 [f"Up to {HOF_D['max_iters']} iterations; γ starts from the beamscan",
                  f"X scaled to RMS {HOF_D['nf_rms']:g}; μ rescaled so ‖Aμ‖_F = ‖X‖_F; atoms with γ ≤ "
                  f"{HOF_D['prune_gamma_th_db']:g} dB pruned",
                  f"λ: Hof's lambda_rule (one source), {PAIR_LAMBDA:g} (pairs); p = {HOF_D['p_init']:g}",
                  "M largest peaks of ‖μᵢ‖²; then the ML refinement"])
    y = eq_block(sl, y + 0.12, shown(DU),
                 [r"\lambda_k=\sigma\left(\mathrm{logit}\,\lambda^{0}_k+\Delta^{\lambda}_k\right),\quad "
                  r"p_k=\sigma\left(\mathrm{logit}\,p^{0}_k+\Delta^{p}_k\right)",
                  r"\Delta_k=\Delta_{\max}\tanh\left(\tfrac{1}{\Delta_{\max}}\sum_{j}\theta_{j}\cos(\pi jk/(K-1))\right)"],
                 [f"K = {K_DU} unrolled iterations; j = 0 … {DUH_D['n_basis'] - 1}; λ⁰, p⁰: MFOCUSS's own",
                  f"Δ_max = {DUH_D['s_max']:g}: λ_k and p_k stay strictly inside (0, 1)",
                  f"θ: {DU_PARAMS // len(DUHofMFOCUSS.REGIMES)} numbers per regime (one source, pairs), {DU_PARAMS} in all",
                  "θ = 0 is MFOCUSS itself"])
    eq_block(sl, y + 0.12, "DU's last step: a MAP search near its own angles (pairs)",
             [r"\hat{\theta}=\arg\min_{\theta}\ w\,NT\,\ln\mathrm{tr}[P^{\perp}(\theta)\hat{R}]+\sum_{m}(\theta_m-\theta_m^{DU})^{2}",
              r"w=\exp\left((1-\rho)\ln w_{inc}+\rho\ln w_{coh}\right)"
              + (r"\cdot\left(k_{e}\ \mathrm{if}\ \lambda_{M+1}>g\,\overline{\lambda}_{>M+1}\right)" if ECHO_ON else "")],
             [f"θ: pairs within ±{DEP['win_deg']:g}° of DU's angles, DU's own pair, or its ML refinement",
              f"w_inc = {DEP['w_inc']:,.0f} deg², w_coh = {DEP['w_coh']:,.0f} deg²; ρ at the refined angles",
              "Coherent-looking pair: a move must buy a large fit gain",
              (f"Echoes (R̂'s eigenvalue {'M+1'} over the mean of the rest > g = {DEP['echo_gap']:g}): "
               f"w × k_e = {DEP['echo_w']:.3f}" if ECHO_ON else "Re-tuned on the fixed generator (30 Nov); the echo rule is off"),
              "One source: the ML refinement"])
    link_box(sl, 9.6, 0.68, 3.4, 0.4, "MFOCUSS, block by block ▶", s_mf_diagram, acc(EQ_THEME), size=11)


def s_du_procedure():
    sl = C.slide(f"{shown(DU)}: the procedure", EQ_THEME,
                 "DU's own output first; the prior refine then checks it against the data, and may move it only a little")
    a = acc(EQ_THEME)
    C.label(sl, 0.35, 1.2, 12.6, 0.35, "DU-MFOCUSS, its own output", size=14, color=a, bold=True, align=PP_ALIGN.LEFT)
    C.flow(sl, 0.4, 1.6, 12.5, 0.8, [f"x ({N_EL} × {T_SNAP}), and M", f"MFOCUSS, {K_DU} iterations,\nlearned λₖ, pₖ",
                                     "the M largest\npeaks of ‖μᵢ‖²", "θ_DU: DU's own angles"], a, size=12)
    C.label(sl, 0.35, 2.55, 12.6, 0.35, "+ prior refine: two sources, DU gave two angles", size=14, color=a, bold=True,
            align=PP_ALIGN.LEFT)
    C.flow(sl, 0.4, 2.95, 12.5, 1.05, ["θ_DU", "① ML refine θ_DU:\neach angle climbs\nits lobe → θ_ML",
                                       (f"② weight w from ρ̂\nat θ_ML; × {DEP['echo_w']:.2f}\nif echoes show" if ECHO_ON
                                        else "② weight w from\nρ̂, the waveforms'\ncoherence at θ_ML"),
                                       f"③ candidates: pairs\nwithin ±{DEP['win_deg']:g}° of θ_DU,\nθ_DU and θ_ML",
                                       "④ keep the lowest\nw · fit + move²"], a, size=11)
    words = {s_: [B._pair_word(s_, c, DU, DU_RAW) for c in C.COLS] for s_ in C.SCEN}
    allw = sum(words.values(), [])
    C.pts(sl, 0.4, 4.25, 6.3, 2.8, [
        f"Large w (ρ̂ → 0: {DEP['w_inc']:,.0f} deg²): the fit decides, as an ML refine would",
        f"Small w (ρ̂ → 1: {DEP['w_coh']:,.0f} deg²): a move must buy a large fit gain",
        (f"Echoes (eigenvalue gap > {DEP['echo_gap']:g}): w × {DEP['echo_w']:.3f}, a stronger pull to θ_DU" if ECHO_ON
         else "w re-tuned on the fixed generator's dev scenes (30 Nov); the echo rule is off"),
        "One source, or DU gave fewer angles: θ_ML",
        f"Over the 15 cells it beats DU's own output in {allw.count('beats')}, ties {allw.count('ties with')}, "
        f"trails {allw.count('trails')}",
    ], size=13)
    body = [[C.SCEN_LAB[s_]] + [f"{C.g4(s_, c, m):.2f}" for c in C.COLS for m in (DU_RAW, DU)] for s_ in C.SCEN]
    t = rms_md_table(sl, 6.9, 4.3, 6.0, ["GOSPA [deg]"], list(C.COLS), [], body,
                     [1.5] + [4.5 / (2 * len(C.COLS))] * (2 * len(C.COLS)), size=12, subs=PROC_SUBS)
    for i, s_ in enumerate(C.SCEN, 2):
        for k, c in enumerate(C.COLS):
            v = [C.g4(s_, c, m) for m in (DU_RAW, DU)]
            heat(t, [(i, 1 + 2 * k), (i, 2 + 2 * k)], v)
            bold_lowest(t, i, 1 + 2 * k, v)
    C.label(sl, 6.9, 6.6, 6.0, 0.4, f"own: {DU_RAW}; + prior: {shown(DU)}. Equations: slide "
            f"{SLIDES.index(s_eq_mfocuss_du) + 1}", size=11, align=PP_ALIGN.LEFT)


def s_du_example():
    h = PRX
    sl = C.slide(f"{shown(DU)}, worked example: {C.SCEN_LAB[h['scen']]}, {h['col']}, seed {h['seed']}", EQ_THEME,
                 f"Truths {deg_list(h['gt'])}; the cell's scene where MFOCUSS + ML refine trails DU's prior refine most")
    y = pic_box(sl, PRX_FIG, 0.3, 1.15, 12.7, 5.15)
    u = h["unexpl"]
    assert u["du_ml"] < u["truth"], "the fit no longer prefers the wrong pair on this scene"
    C.pts(sl, 0.5, y + 0.05, 12.4, 7.1 - y - 0.05, [
        f"(a) The fit prefers a wrong pair: {u['du_ml']:.2f} % unexplained, against {u['truth']:.2f} % at the truth. "
        "A plain ML refine jumps there",
        "(b) The prior search keeps DU's angles: that jump costs far more than it gains",
    ], size=13)


def s_du_calc():
    h, r = PRX, PRX["rows"]
    sl = C.slide(f"{shown(DU)}, worked example: the arithmetic", EQ_THEME,
                 f"Seed {h['seed']}: cost = Σ move² − w × fit gain, both against DU's own pair; the lowest wins")
    cands = [("DU's own, θ_DU", r[DU_RAW]["est"], r[DU_RAW]["err"], {"move2": 0.0, "w_gain": 0.0, "cost": 0.0}),
             ("ML refine, θ_ML" + (" (= ML-2D)" if h["du_ml_is_ml2d"] else ""), h["du_ml"], h["du_ml_err"], h["ml"]),
             ("+ prior refine: the pick", r[DU]["est"], r[DU]["err"], h["pick"])]
    rows = [["Candidate", "Angles", "Errors", "Σ move² [deg²]", "w × fit gain", "Cost"]]
    rows += [[n, deg_list(e), deg_list(er), f"{v['move2']:.2f}", f"{v['w_gain']:.2f}", f"{v['cost']:+.2f}"]
             for n, e, er, v in cands]
    t = C.table(sl, 0.5, 1.3, 12.3, rows, [3.3, 2.0, 1.9, 1.75, 1.75, 1.6], size=14, head_fill=B.THEMES["Results"][0])
    body = range(1, len(rows))
    heat(t, [(i, 2) for i in body], [max(er) for _, _, er, _ in cands])
    heat(t, [(i, 3) for i in body], [v["move2"] for *_, v in cands])
    heat(t, [(i, 4) for i in body], [v["w_gain"] for *_, v in cands], low_good=False)
    heat(t, [(i, 5) for i in body], [v["cost"] for *_, v in cands])
    pick_cost = h["pick"]["cost"]
    assert pick_cost == min(v["cost"] for *_, v in cands), "the pick is not the lowest-cost candidate"
    mf = r["MFOCUSS"]
    C.pts(sl, 0.6, 3.2, 12.2, 3.8, [
        f"ρ̂ = {h['rho']:.2f} at θ_ML: w = {h['w_base']:.2f} deg², closer to the coherent end",
        *([f"Echo gap {h['echo_gap']:.1f} > {h['echo_thr']:g}: w × {h['echo_w']:.3f} = {h['w']:.2f} deg²" if h["echo"]
           else f"Echo gap {h['echo_gap']:.1f} ≤ {h['echo_thr']:g}: w stays {h['w']:.2f} deg²"] if ECHO_ON else []),
        f"The jump to θ_ML gains {h['ml']['w_gain']:.1f} but moves {h['ml']['move2']:.0f} deg²: cost "
        f"{h['ml']['cost']:+.0f}",
        f"The pick moves {h['pick']['move']:.1f}° for a gain of {h['pick']['w_gain']:.2f}: cost {pick_cost:+.2f}, "
        "the lowest",
        f"Its errors: {deg_list(r[DU]['err'])}. DU's own: {deg_list(r[DU_RAW]['err'])}",
        f"MFOCUSS + ML refine ends at {deg_list(mf['est'])}: {max(mf['err']):.1f}° off, next to ML-2D's pick",
    ], size=14)
    C.label(sl, 0.5, 6.75, 12.0, 0.35, "Fit gain: N·T·ln of the residual power at DU's pair over the candidate's "
            "(eval_150.du_deploy); deck/prior_refine_example.py reruns the scene", size=11, align=PP_ALIGN.LEFT)


def s_t62_former():
    """2026-12-07 (Task 62): why DoAFormer trailed Lite and its fix; the long decks' slide (build_deck.add_t62_former_slide)."""
    B.add_t62_former_slide()


def s_du_why():
    """2026-12-07, the user: "Explain in a dedicated slide the prior refine of the du mfocuss and why we need it, with an
    example plot". The same slide as the long decks' (build_deck.add_du_prior_why_slide)."""
    B.add_du_prior_why_slide()


# ---------------------------------------------------------------- MFOCUSS (Hof's), block by block (2026-11-30, the user:
# "investigate why is mfocuss raw is so bad and what are the algorithmic parameters, update the presentation with slides
# that describe in block diagram and details with latex and parameters describe and purpose and values chosen").
# deck/mfocuss_raw_check.py (settings, the lambda and p sweeps), deck/mfocuss_variants_check.py (the suspects, the
# worked example), deck/steering_coherence.py (how alike nearby steering vectors are).
MFV = C.J("mfocuss_variants_check.json")
STC = C.J("steering_coherence.json")
MF_FIG = {k: REPO / f"data/simulations/Plots/impl/{k}.png" for k in ("mfocuss_iterations", "mfocuss_factor",
                                                                     "steering_coherence")}
MF_BENCH = "as on the bench"
MF_REF = ("Cotter, Rao, Engan, Kreutz-Delgado, \"Sparse solutions to linear inverse problems with multiple measurement "
          "vectors\", IEEE Trans. SP 53(7):2477–2488, 2005. Hof's MFOCUSS_Core: cArray.m.")


def mf_detail(k, name, purpose, eqs, items, fig=None, narrow=False, wide=False):
    return dfm_detail(k, name, purpose, eqs, items, fig=fig, model="MFOCUSS", back=s_mf_diagram, narrow=narrow, wide=wide)


def s_mf_diagram():
    st = MFR["settings"]
    sl = C.slide("MFOCUSS (Hof's), block by block (click a block)", EQ_THEME,
                 f"Sparse recovery on a {st['grid_step_deg']:g}° dictionary of recorded steering vectors; the values "
                 "as the bench runs it")
    a, gray = acc(EQ_THEME), B.COL_SUB
    yA, yB, yC, h = 1.35, 3.25, 5.3, 1.1
    xA = [0.3, 2.75, 5.95, 9.35]
    wA = [2.1, 2.85, 3.05, 3.6]
    link_box(sl, xA[0], yA, wA[0], h, f"Input\nx: {N_EL} × {T_SNAP}, and M", s_mf_input, a)
    link_box(sl, xA[1], yA, wA[1], h, f"1 · Edge check, scale\nY = X · {st['nf_rms']:g} / rms(X)", s_mf_input, a)
    link_box(sl, xA[2], yA, wA[2], h, f"2 · λ\npairs {st['pair_lambda']:g}; one source:\nHof's lambda_rule", s_mf_lambda, a)
    link_box(sl, xA[3], yA, wA[3], h, "3 · γ's start\nthe beamscan, normalized", s_mf_start, a)
    for k in range(3):
        C.arrow(sl, xA[k] + wA[k] + 0.03, yA + h / 2, xA[k + 1] - 0.03, yA + h / 2, a)
    B._add_card(sl, 0.2, yB - 0.32, 12.95, h + 0.75, fill=B.COL_CARD_BG2, line=a)
    C.label(sl, 0.3, yB - 0.32, 12.7, 0.3, f"Iterate, at most {st['max_iters']} times", size=10, color=a, bold=True)
    xB = [0.35, 3.55, 6.85, 10.05]
    wB = [2.9, 3.0, 2.9, 2.95]
    link_box(sl, xB[0], yB, wB[0], h, f"4 · Prune, weighted SVD\nkeep γ > {st['prune_gamma_th_db']:g} dB;\nΦΓ^½ = U S Vᴴ",
             s_mf_svd, a)
    link_box(sl, xB[1], yB, wB[1], h, "5 · Regularized solve\nμ = Γ^½ V diag(√s/(s+√λ)) Uᴴ Y", s_mf_solve, a)
    link_box(sl, xB[2], yB, wB[2], h, f"6 · γ update\nγ = (‖μᵢ‖²/T)^(1−p/2), p = {st['p_init']:g}", s_mf_update, a)
    link_box(sl, xB[3], yB, wB[3], h, f"7 · Stop?\nchange < {st['epsilon']:g}, or {st['max_iters']}", s_mf_stop, a)
    for k in range(3):
        C.arrow(sl, xB[k] + wB[k] + 0.03, yB + h / 2, xB[k + 1] - 0.03, yB + h / 2, a)
    C.arrow(sl, xB[3] + wB[3] / 2, yB + h + 0.2, xB[0] + wB[0] / 2, yB + h + 0.2, a)
    C.label(sl, 5.0, yB + h + 0.18, 3.5, 0.25, "not yet: repeat", size=9.5, color=a)
    C.arrow(sl, xA[3] + wA[3] / 2, yA + h + 0.03, xB[0] + wB[0] / 2, yB - 0.03, a)
    xC = [0.3, 3.85, 7.3]
    wC = [3.25, 3.15, 2.4]
    link_box(sl, xC[0], yC, wC[0], h, f"8 · Spectrum, peaks\nthe M largest of ‖Xᵢ‖², within ±{st['cone_deg']:g}°,\n"
             f"≥ {st['min_dist_deg']:g}° apart", s_mf_peaks, a)
    link_box(sl, xC[1], yC, wC[1], h, f"9 · Filters\nweak peaks ({st['mf_power_th_db']:g} dB);\nend atom: never reached",
             s_mf_filters, a)
    link_box(sl, xC[2], yC, wC[2], h, "Output\nM angles on the grid", s_mf_peaks, a)
    for k in range(2):
        C.arrow(sl, xC[k] + wC[k] + 0.03, yC + h / 2, xC[k + 1] - 0.03, yC + h / 2, a)
    C.arrow(sl, xB[3] + wB[3] / 2, yB + h + 0.42, xC[0] + wC[0] / 2, yC - 0.03, a)
    link_box(sl, 9.95, yC - 0.05, 3.1, 0.38, "Its settings ▶", s_mf_raw, gray, size=10, dashed=True)
    link_box(sl, 9.95, yC + 0.39, 3.1, 0.38, "Why it trails ▶", s_mf_why, gray, size=10, dashed=True)
    link_box(sl, 9.95, yC + 0.83, 3.1, 0.38, "The suspects tested ▶", s_mf_variants, gray, size=10, dashed=True)
    C.label(sl, 0.3, 6.6, 12.7, 0.45, MF_REF + " In slide show, a click opens the block's slide.", size=9.5,
            align=PP_ALIGN.LEFT)


def s_mf_input():
    st = MFR["settings"]
    mf_detail(1, "input, edge check, scaling", "Bring every scene to one scale; skip a source beyond the dictionary",
              [r"s(\theta)=\frac{1}{T}\sum_{t}\frac{|a(\theta)^{H}x_t/T|^{2}}{\overline{\|a\|^{2}}}:\ \ \mathrm{no\ estimate\ if}\ "
               r"\arg\max_{\theta}s\ \mathrm{is\ an\ end\ atom}",
               r"Y=X\cdot\frac{n_f}{\sqrt{\overline{|X|^{2}}}},\quad n_f=" + f"{st['nf_rms']:g}"],
              [f"Dictionary: {st['dict_size']:,} unit-norm recorded steering vectors, {st['grid_step_deg']:g}° apart, "
               f"±{st['grid_span_deg'][1]:g}°",
               "Edge check: a beamscan maximum on the end atom means a source beyond the dictionary (Hof's bSkipifEdgeML)",
               f"Scaling to RMS {st['nf_rms']:g} (Hof's default): λ then means the same at any signal level",
               "No learned numbers; Hof's production values (cArray HH_DOA defaults)"])


def one_source_side(one):
    """Whether the one-source lambda the rule picks most is below, at or above the best fixed lambda (new scenes)."""
    best = min((k for k in one["rows"] if k.startswith("λ")), key=lambda k: one["rows"][k]["gospa"])
    top = float(max(one["lambda_used"], key=one["lambda_used"].get))
    b = float(best.split("= ")[1])
    return best, ("too small" if top < b else "too large" if top > b else "right")


def s_mf_lambda():
    st, one = MFR["settings"], MFR["cells"]["single"]
    best, side = one_source_side(one)
    sl = mf_detail(2, "λ, the regularization", "How far the solve trusts the data against the sparsity", [
        r"\lambda=" + f"{st['pair_lambda']:g}" + r"\ \ \mathrm{(pairs)};\qquad \lambda=\mathrm{rule}(c_\nu,\delta_1)"
        r"\ \ \mathrm{(one\ source)}",
        r"c_\nu=\frac{\mathrm{std}(e_2,\dots,e_N)}{\mathrm{mean}(e_2,\dots,e_N)},\qquad \delta_1=\frac{e_1}{\sum_j e_j},"
        r"\ \ e_i:\ \mathrm{eigenvalues\ of}\ \hat{R}"],
        ["Small λ: fit the data closely, noise included; large λ: smooth, and pairs fuse",
         f"Pairs: {st['pair_lambda']:g}, scanned on dev scenes (2026-11-19)",
         f"One source: Hof's lambda_rule (deployed 2026-11-23), a tree on c_ν and δ₁; right: its "
         f"{len(st['rule_leaves'])} leaves and their use on {sum(one['leaf_used'].values())} new scenes",
         f"{side.capitalize()} here: GOSPA {one['rows'][MF_BENCH]['gospa']:.2f}°, against "
         f"{one['rows'][best]['gospa']:.2f}° at the best fixed λ ({best})",
         "Constant over the iterations (growth rate 0)"], narrow=True)
    sym = {"noiseFloorCV": "c_ν", "topEigDominance": "δ₁"}
    cond = lambda cs: ", ".join(c.replace(c.split(" ")[0], sym.get(c.split(" ")[0], c.split(" ")[0]), 1) for c in cs)
    rows = [["leaf: path", "λ", "picked"]] + [[cond(l["cond"]), f"{l['lambda']:g}", str(one["leaf_used"].get(str(l["node"]), 0))]
                                             for l in st["rule_leaves"]]
    t = C.table(sl, 8.2, 1.2, 4.6, rows, [2.6, 0.9, 1.1], size=10, head_fill=B.THEMES["Results"][0])
    heat(t, [(i, 2) for i in range(1, len(rows))], [int(r[2]) for r in rows[1:]], low_good=False, digits=0)


def s_mf_start():
    c = MFV["cells"]
    d = max(abs(c[s]["rows"]["uniform start for γ"]["gospa"] - c[s]["rows"][MF_BENCH]["gospa"]) for s in c)
    mf_detail(3, "γ's start: the beamscan", "Start the weights where the energy is",
              [r"\gamma^{(0)}=\frac{s}{\|s\|_2},\qquad s\ \mathrm{the\ beamscan\ of\ block\ 1}"],
              ["γᵢ: atom i's weight, its current power estimate",
               "A close pair shows one broad beamscan lobe, between the sources (block 6's lightest curve)",
               f"A uniform start changes GOSPA by at most {d:.2f}° on the new scenes: not the cause",
               "Hof's setting (initByML)"])


def s_mf_svd():
    st = MFR["settings"]
    mf_detail(4, "prune and weighted SVD", "Drop dead atoms; weight the rest by their power", [
        r"\mathcal{I}=\{i:\ \gamma_i>10^{" + f"{st['prune_gamma_th_db']:g}" + r"/20}\},\qquad "
        r"\tilde{\Phi}=\Phi_{\mathcal{I}}\Gamma_{\mathcal{I}}^{1/2}=U\,\mathrm{diag}(s)\,V^{H}"],
        [f"Prune at {st['prune_gamma_th_db']:g} dB (Hof's default): an atom whose weight died stays out",
         "Γ = diag(γ): each atom's column scaled by its weight",
         f"Φ has {N_EL} rows (elements), so at most {N_EL} singular values s",
         "The SVD makes the regularized solve of block 5 cheap"])


def s_mf_solve():
    ex = MFV["example"]
    c = MFV["cells"]
    tb = {s: min((k for k in c[s]["rows"] if k.startswith("textbook")), key=lambda k: c[s]["rows"][k]["gospa"]) for s in c}
    mf_detail(5, "regularized solve", "Fit the snapshots by the weighted atoms, damped by λ", [
        r"\mathrm{Hof:}\ \ \mu_{\mathcal{I}}=\Gamma_{\mathcal{I}}^{1/2}V\,\mathrm{diag}\left(\frac{\sqrt{s_j}}{s_j+\sqrt{\lambda}}\right)U^{H}Y",
        r"\mathrm{textbook:}\ \ \mu_{\mathcal{I}}=\Gamma_{\mathcal{I}}^{1/2}V\,\mathrm{diag}\left(\frac{s_j}{s_j^{2}+\lambda}\right)U^{H}Y",
        r"\mu\leftarrow\mu\,\frac{\|Y\|_F}{\|\Phi\mu\|_F}"],
        [f"Hof's code ({MFV['hof_line'].split('/')[-1]}) uses √s/(s + √λ); Cotter et al. (2005) use s/(s² + λ)",
         "Right: the two gains per singular direction, at the bench's pair λ",
         "Swapping in the textbook gain removes the pull but misses more; best per scenario: "
         + "; ".join(f"{C.SCEN_LAB[s]} {c[s]['rows'][tb[s]]['gospa']:.2f}° vs {c[s]['rows'][MF_BENCH]['gospa']:.2f}°" for s in c),
         "μ is rescaled so the fit carries the data's energy (bNormMu)"], MF_FIG["mfocuss_factor"])


def s_mf_update():
    ex, pr = MFV["example"], MFR["cells"]["reuse15"]
    mf_detail(6, "γ update and p", "Re-weight: strong atoms keep their power, weak ones fade", [
        r"\gamma_i\leftarrow\left(\frac{1}{T}\|\mu_i\|^{2}\right)^{1-p/2},\qquad p=" + f"{MFR['settings']['p_init']:g}"],
        [f"p = {MFR['settings']['p_init']:g}, constant (Hof's default): close to ℓ₀, a few atoms",
         f"Below, a reuse ≥15° scene (truths {deg_list(ex['gt'])}): one broad lobe sharpens into two spikes, at "
         f"{deg_list(ex['hof']['est'])}: both pulled inwards",
         f"Over {MFR['n']} new scenes the pair loses a median {pr['rows'][MF_BENCH]['sep_lost_median']:.1f}° of its gap",
         f"p = 0.5 removes most of that pull, yet scores {pr['rows']['p = 0.5']['gospa']:.2f}° (bench "
         f"{pr['rows'][MF_BENCH]['gospa']:.2f}°)"], MF_FIG["mfocuss_iterations"], wide=True)


def s_mf_stop():
    st, c = MFR["settings"], MFV["cells"]
    long_k = f"{MFV['long_iters']} iterations"
    d = max(abs(c[s]["rows"][long_k]["gospa"] - c[s]["rows"][MF_BENCH]["gospa"]) for s in c)
    mf_detail(7, "stop rule", "Stop once μ stops moving", [
        r"\frac{\|\mu-\mu_{old}\|_F}{\|\mu_{old}\|_F}<" + f"{st['epsilon']:g}" + r"\ \ \mathrm{and\ settled\ over\ "
        + f"{HOF_D['dfro_buffer_length']}" + r"\ iterations},\ \ \mathrm{or}\ " + f"{st['max_iters']}" + r"\ \mathrm{iterations}"],
        [f"Settled: the change of that ratio below {HOF_D['dfro_buffer_th']:g} for the last {HOF_D['dfro_buffer_length']} "
         "iterations (Hof's defaults)",
         "Median iterations used: " + ", ".join(f"{C.SCEN_LAB[s]} {c[s]['iters']['median']:.0f}" for s in c),
         f"The {st['max_iters']} cap is hit in " + ", ".join(f"{c[s]['iters']['at_cap']}" for s in c)
         + f" of {MFV['n']} scenes",
         f"With {MFV['long_iters']} iterations GOSPA moves at most {d:.2f}°: the cap is not the cause"])


def s_mf_peaks():
    st, g = MFR["settings"], STC["at_gap"]
    mf_detail(8, "spectrum and peaks", "Read the angles off the sparse spectrum", [
        r"P_i=\frac{1}{T}\|X_i\|^{2},\quad X=\mu/c:\qquad \hat{\theta}=\mathrm{the}\ M\ \mathrm{largest\ peaks\ of}\ P",
        r"\mathrm{within}\ \pm" + f"{st['cone_deg']:g}" + r"^{\circ},\ \ \mathrm{at\ least}\ " + f"{st['min_dist_deg']:g}"
        + r"^{\circ}\ \mathrm{apart}"],
        [f"Peaks are atoms: the angles are on the {st['grid_step_deg']:g}° grid, with no fit between atoms",
         f"Right: steering vectors {GAPS[0]:g}° apart are |cos| {g[f'{GAPS[0]:g}']['median']:.2f} alike, "
         f"{GAPS[1]:g}° apart {g[f'{GAPS[1]:g}']['median']:.2f} (median)",
         "So a fit with few atoms barely tells a pair from a nearby one: the spikes settle near, not on, the truths",
         "MFOCUSS + ML refine climbs the likelihood from these peaks"], MF_FIG["steering_coherence"])


def s_mf_filters():
    st = MFR["settings"]
    mf_detail(9, "filters", "Drop numerical dust, and calls at the dictionary's edge", [
        r"\mathrm{keep}\ \hat{\theta}_m\ \mathrm{if}\ 10\log_{10}P(\hat{\theta}_m)\geq" + f"{st['mf_power_th_db']:g}"
        + r"\ \mathrm{dB};\qquad \mathrm{none\ if\ a\ peak\ is\ an\ end\ atom}"],
        [f"{st['mf_power_th_db']:g} dB: Hof's default (sMF.powerTh_dB)",
         "A peak on the dictionary's end atom voids the call (Hof's Post_process_DFs)",
         f"Here it never fires: peaks are read within ±{st['cone_deg']:g}°, the end atoms are at ±{st['grid_span_deg'][1]:g}°",
         "A dropped weak peak can leave fewer than M angles: it counts as a miss"])


def s_mf_variants():
    c, r = MFV["cells"], MFR["cells"]
    scens = list(c)
    keys = [MF_BENCH, "uniform start for γ", f"{MFV['long_iters']} iterations"] + \
           [k for k in c[scens[0]]["rows"] if k.startswith("textbook")]
    refs = [("ML (beamscan)", "single"), ("MFOCUSS + ML refine", None), (ML_2D, None)]
    sl = C.slide("MFOCUSS (Hof raw): the suspects tested", "Results",
                 f"GOSPA [deg] on {MFV['n']} new Synth scenes per scenario (seeds no other script used); lower is better")
    rows = [["Variant"] + [C.SCEN_LAB[s] for s in scens]]
    vals = []
    for k in keys:
        v = [c[s]["rows"][k]["gospa"] for s in scens]
        vals.append(v)
        rows.append([k] + [f"{x:.2f}" for x in v])
    for name, only in refs:
        v = [r[s]["refs"].get(name, {}).get("gospa") for s in scens]
        rows.append([f"reference: {name if name != ML_2D else shown(ML_2D)}"] + [f"{x:.2f}" if x is not None else "—" for x in v])
    t = C.table(sl, 0.4, 1.2, 7.6, rows, [3.4] + [1.4] * len(scens), size=11, head_fill=B.THEMES["Results"][0])
    for j in range(len(scens)):
        heat(t, [(i, 1 + j) for i in range(1, len(keys) + 1)], [v[j] for v in vals])
    pic_box(sl, MF_FIG["steering_coherence"], 8.2, 1.2, 4.9, 3.4)
    g = STC["at_gap"]
    d_start = max(abs(c[s]["rows"]["uniform start for γ"]["gospa"] - c[s]["rows"][MF_BENCH]["gospa"]) for s in scens)
    d_long = max(abs(c[s]["rows"][f"{MFV['long_iters']} iterations"]["gospa"] - c[s]["rows"][MF_BENCH]["gospa"]) for s in scens)
    C.pts(sl, 0.5, 5.15, 12.4, 1.9, [
        f"The start and the iteration cap move GOSPA by at most {max(d_start, d_long):.2f}°: not the cause",
        "Hof's √s/(s + √λ) is not either: the textbook gain removes the pull but misses more, and no λ suits all three",
        f"The cause is the array: steering vectors {GAPS[0]:g}° apart are |cos| {g[f'{GAPS[0]:g}']['median']:.2f} alike "
        f"({GAPS[1]:g}°: {g[f'{GAPS[1]:g}']['median']:.2f}); a few atoms cannot pin such a pair",
        "The ML refine from the same peaks reaches ML-2D: the peaks say where to look, the likelihood says where exactly",
    ], size=13)


def s_eq_nets():
    sl = C.slide("SubspaceNet-MUSIC and DoAFormer", EQ_THEME, "Two neural networks: one rebuilds the covariance, one outputs the angles")
    y = eq_block(sl, 1.2, "SubspaceNet-MUSIC",
                 [r"\hat{R}_{\tau}=\frac{1}{T-\tau-1}\sum_{t}(x_t-\bar{x})(x_{t+\tau}-\bar{x})^{H},\quad \tau=0\ldots" + str(TAU - 1),
                  r"\tilde{R}=\frac{\hat{R}}{\mathrm{tr}\,\hat{R}}+w_r\,\frac{K^{H}K+I}{\mathrm{tr}(K^{H}K+I)},\quad "
                  r"K=\frac{f_{\phi}(\hat{R}_0\ldots\hat{R}_{" + str(TAU - 1) + r"})}{\|f_{\phi}(\cdot)\|_2}"],
                 [f"f_φ: a CNN on the {TAU} lag covariances [Re | Im]; ‖·‖₂ its largest singular value",
                  f"w_r learned: {SSN_WR['synth']:.2f} (synthetic), {SSN_WR['datasim']:.2f} (DataSim)",
                  f"MUSIC on R̃: the M largest peaks, ≥ {SSN_SEP:g}° apart",
                  "Synthetic-trained net: then the ML refine from its peaks and from MUSIC's, the better fit kept",
                  f"{COST['params']['SubspaceNet-MUSIC']:,} weights ({head_n(_SSN['synth']):,} in an unused count head)"])
    eq_block(sl, y + 0.2, shown(DFM),
             [r"e=\mathrm{Enc}(\mathrm{LN}(XW_{in}+b)+P),\quad q=\mathrm{Dec}(Q_{1:M},e),\quad "
              r"\mu_m=" + f"{DOA_HI:g}" + r"^{\circ}\tanh(w_{\mu}^{T}q_m+b_{\mu}),\ \sigma_m\ \mathrm{as\ Lite's}"],
             [f"Tokens: R̂'s rows and the snapshots, [Re | Im]",
              f"Transformer: {DF_ENC} + {DF_DEC} layers, d = {DF_D}; {DF_PARAMS:,} weights ({head_n(_DF)} unused)",
              f"Then {shown(LITE)}'s MAP readout: the likelihood fit near μ, within σ"])
    link_box(sl, 9.6, 6.55, 3.4, 0.45, f"{shown(DFM)}: the idea, block by block ▶", s_dfm_idea, acc(EQ_THEME), size=12)


# ---------------------------------------------------------------- DoAFormer, block by block (2026-11-29, the user:
# "add the doa former very detailed block diagram to the presentation and each block should be a hyperlink to another
# slide that explains the block in detail and latex equations and purpose and plot of example if needed").
# deck/doaformer_blocks.py runs the bench's model block by hand on one typical scene and counts each block's weights.
DFB = C.J("doaformer_blocks.json")
DFB_FIG = {k: REPO / f"data/simulations/Plots/impl/dfm_block_{k}.png" for k in ("tokens", "pos", "enc", "dec", "head")}
LINKS = []                     # (shape, slide function): main() points each shape at its slide once all exist
SLIDE_OF = {}                  # slide function -> its slide, filled by main()
DFB_LINK_SIZE = 11             # a diagram block's text [pt]
assert DFB["params"]["total"] == DF_PARAMS, "doaformer_blocks.json is not of the deck's DoAFormer checkpoint"


def link_box(sl, x, y, w, h, text, target, col, size=DFB_LINK_SIZE, dashed=False, fill=None):
    """A rounded box whose first line is bold; clicking it (slide show) jumps to the target slide function's slide."""
    sh = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill or B.COL_CARD_BG
    sh.line.color.rgb = col; sh.line.width = Pt(1.6)
    if dashed:
        sh.line.dash_style = MSO_LINE.DASH
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.06); tf.margin_top = tf.margin_bottom = Inches(0.02)
    for k, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = line
        r.font.size = Pt(size + (1 if k == 0 else 0)); r.font.bold = k == 0; r.font.color.rgb = B.COL_TEXT
    LINKS.append((sh, target))
    return sh


def dfm_detail(k, name, purpose, eqs, items, fig=None, wide=False, model=None, back=None, narrow=False):
    """One block's slide: its equations and notes on the left, the example's plot on the right, a link back.
    wide: a wide plot (one panel per layer) goes across the bottom, the notes beside the equations.
    model / back: the slide title's model and the diagram to link back to (default DoAFormer's); narrow: keep the
    right half free (for a table) even without a plot."""
    back = s_dfm_diagram if back is None else back
    sl = C.slide(f"{model or shown(DFM)} block {k}: {name}", EQ_THEME, purpose)
    w = 6.7 if fig or narrow else 12.3
    y = 1.2
    for e in eqs:
        B._eq_scaled(sl, e, 0.5, y, w_max=w, h_max=EQ_ZONE_H, scale=EQ_SCALE, font=EQ_FONT)
        y += EQ_ZONE_H + 0.08
    if fig and wide:
        C.pts(sl, 7.35, 1.2, 5.75, y - 1.2, items, size=12)
        pic_box(sl, fig, 0.4, y + 0.1, 12.5, 6.85 - y - 0.1)
    else:
        C.pts(sl, 0.5, y + 0.1, w, 6.85 - y - 0.1, items, size=13)
    if fig and not wide:
        pic_box(sl, fig, 7.35, 1.15, 5.75, 5.7)
    link_box(sl, 0.35, 6.95, 2.1, 0.38, "◀ block diagram", back, acc(EQ_THEME), size=10)
    return sl


def s_dfm_idea():
    """DoAFormer at a high level, before its block diagram (2026-11-29, the user's status list: "Add block diagram and
    high level algo explanation to doaFormer")."""
    h, p, t = DFB, DFB["params"], DFB["train"]
    sl = C.slide(f"{shown(DFM)}: the idea", EQ_THEME,
                 "A transformer proposes each angle and its spread; a MAP search fits them to the data")
    a = acc(EQ_THEME)
    C.flow(sl, 0.4, 1.35, 12.5, 1.15, [f"x: {h['T']} snapshots\nof {h['N']} elements",
                                       f"{h['n_tok']} tokens: the {h['N']}\ncovariance rows and\nthe {h['T']} snapshots",
                                       f"Encoder, {h['n_enc']} layers:\nevery token reads\nevery other",
                                       f"Decoder, {h['n_dec']} layers:\none learned slot per\nsource reads the scene",
                                       f"Each slot → μ, σ;\nMAP readout:\nthe angles"], a, size=12)
    C.pts(sl, 0.5, 2.85, 7.6, 4.1, [
        f"Learned from {t['n_train']:,} labelled synthetic scenes (one model per training set)",
        f"{p['total']:,} weights; one forward pass per scene",
        "Self-attention lets the covariance rows and the snapshots inform each other",
        "Set prediction, as in DETR: the order of the outputs does not matter",
        "Strength: it learns the scenes it was trained on, including what ML does not model",
        "The MAP readout checks the angles against the data, as Lite's does",
        f"{shown(LITE)} is the same design, {DF_PARAMS / N_LEARNED:.0f}× smaller",
    ], size=14)
    link_box(sl, 8.6, 3.0, 4.3, 0.9, "The block diagram ▶\nevery block, with its equations", s_dfm_diagram, a, size=12)
    link_box(sl, 8.6, 4.15, 4.3, 0.9, f"{shown(LITE)} vs {shown(DFM)} ▶\nwhat changed, and why", s_lite_vs_dfm, a,
             size=12)
    C.label(sl, 8.6, 5.3, 4.3, 0.9, "Transformer: A. Vaswani et al., \"Attention is all you need\", NeurIPS 2017. "
            "Set prediction: N. Carion et al., \"End-to-end object detection with transformers\" (DETR), ECCV 2020.",
            size=9.5, align=PP_ALIGN.LEFT)


def s_dfm_diagram():
    p, h = DFB["params"], DFB
    sl = C.slide(f"{shown(DFM)}: the block diagram (click a block)", EQ_THEME,
                 f"{p['total']:,} weights; d = {h['d']}, {h['heads']} heads; {h['n_enc']} encoder and {h['n_dec']} "
                 f"decoder layers; one forward pass, then the MAP search")
    a, gray = acc(EQ_THEME), B.COL_SUB
    yA, hA, yB, hB = 1.45, 1.25, 3.85, 1.25
    xs = [0.3, 2.3, 4.55, 6.8]
    ws = [1.65, 1.95, 1.95, 1.8]
    link_box(sl, xs[0], yA, ws[0], hA, f"Input\nx: {h['N']} × {h['T']} complex\nand M", s_dfm_tokens, a)
    link_box(sl, xs[1], yA, ws[1], hA, f"1 · Tokens\n{h['N']} R̂ rows + {h['T']} snapshots\n[Re | Im], "
             f"{h['n_tok']} × {2 * h['N']}", s_dfm_tokens, a)
    link_box(sl, xs[2], yA, ws[2], hA, f"2 · Projection + LN\n{2 * h['N']} → {h['d']} per token\n"
             f"{p['input_proj'] + p['input_norm']:,} weights", s_dfm_embed, a)
    link_box(sl, xs[3], yA, ws[3], hA, f"3 · + Position\nvectors p_i\n{p['pos_embed']:,} weights", s_dfm_pos, a)
    # the encoder: a frame of its two sub-blocks, repeated n_enc times
    ex, ew = 8.95, 4.1
    B._add_card(sl, ex - 0.1, yA - 0.3, ew + 0.2, hA + 0.55, fill=B.COL_CARD_BG2, line=a)
    C.label(sl, ex, yA - 0.3, ew, 0.3, f"Encoder layer × {h['n_enc']}: {p['encoder']:,} weights", size=10, color=a,
            bold=True)
    link_box(sl, ex, yA + 0.05, 1.95, hA - 0.1, f"4 · Self-attention\n{h['heads']} heads, d_k = {h['d_k']}\n"
             f"{p['enc_attn']:,} weights", s_dfm_attn, a)
    link_box(sl, ex + 2.15, yA + 0.05, 1.95, hA - 0.1, f"5 · FFN + Add & LN\n{h['d']} → {h['ffn']} → {h['d']}\n"
             f"{p['enc_ffn'] + p['enc_norm']:,} weights", s_dfm_ffn, a)
    for k in range(3):
        C.arrow(sl, xs[k] + ws[k] + 0.03, yA + hA / 2, xs[k + 1] - 0.03, yA + hA / 2, a)
    C.arrow(sl, xs[3] + ws[3] + 0.03, yA + hA / 2, ex - 0.13, yA + hA / 2, a)
    C.arrow(sl, ex + 1.95 + 0.02, yA + hA / 2, ex + 2.13, yA + hA / 2, a)
    C.label(sl, ex, yA + hA + 0.27, ew, 0.3, f"memory E: {h['n_tok']} × {h['d']}", size=11, color=B.COL_TEXT, bold=True)
    # row B: queries -> decoder (reads E) -> angle head -> angles
    qx, dx, hx, ox = 0.3, 2.75, 7.75, 10.35
    link_box(sl, qx, yB, 2.1, hB, f"6 · Source queries\nq_1 … q_M, learned\n{p['query_embed']:,} weights", s_dfm_queries, a)
    B._add_card(sl, dx - 0.1, yB - 0.3, 4.75, hB + 0.55, fill=B.COL_CARD_BG2, line=a)
    C.label(sl, dx, yB - 0.3, 4.55, 0.3, f"Decoder layer × {h['n_dec']}: {p['decoder']:,} weights", size=10, color=a,
            bold=True)
    link_box(sl, dx, yB + 0.05, 4.55, hB - 0.1, f"7 · Query self-attention → cross-attention to E → FFN\n"
             f"each with Add & LN; {p['decoder_layer']:,} weights per layer", s_dfm_dec, a)
    link_box(sl, hx, yB, 2.25, hB, f"8 · Angle and σ heads\nμ = {h['theta_max_deg']:g}° · tanh(wᵀz + b)\n"
             f"{p['angle_head'] + p['sigma_head']} weights", s_dfm_head, a)
    link_box(sl, ox, yB, 2.65, hB, "Output\nMAP readout of μ, σ ▶", s_eq_lite, a)
    C.arrow(sl, qx + 2.1 + 0.03, yB + hB / 2, dx - 0.13, yB + hB / 2, a)
    C.arrow(sl, dx + 4.55 + 0.13, yB + hB / 2, hx - 0.03, yB + hB / 2, a)
    C.arrow(sl, hx + 2.25 + 0.03, yB + hB / 2, ox - 0.03, yB + hB / 2, a)
    C.arrow(sl, ex + ew / 2, yA + hA + 0.57, dx + 3.6, yB - 0.32, a)        # E feeds every decoder layer
    # side paths: the count head (trained, unused) and the training loss; Lite's additions
    link_box(sl, 0.3, 5.65, 3.1, 0.8, f"9 · Count head (unused: M is given)\n{p['count_head']} weights",
             s_dfm_count, gray, dashed=True)
    link_box(sl, 3.65, 5.65, 3.4, 0.8, "10 · Training: RMSPE + count CE\nset loss, best matching", s_dfm_loss, gray,
             dashed=True)
    link_box(sl, 7.3, 5.65, 2.75, 0.8, f"{shown(LITE)}: same σ head and MAP,\nsmaller network ▶", s_eq_lite, gray,
             dashed=True)
    link_box(sl, 10.3, 5.65, 2.7, 0.8, f"{shown(LITE)} vs {shown(DFM)} ▶", s_lite_vs_dfm, gray, dashed=True)
    C.label(sl, 0.3, 6.6, 12.7, 0.35, f"Weights per block from the checkpoint; the blocks add up to {p['total']:,}. "
            "Dashed: not on the test path. In slide show, a click opens the block's slide; each has a link back.",
            size=10.5, align=PP_ALIGN.LEFT)


def dfm_example():
    h = DFB
    return (f"Example: {C.SCEN_LAB[h['scen']]}, {h['col']}, seed {h['seed']} (its GOSPA at the cell median); truths "
            f"{deg_list(h['gt'])}, SNR {h['snr_db']:.0f} dB")


def s_dfm_tokens():
    h = DFB
    dfm_detail(1, "input and tokens", f"Turn the complex {h['N']} × {h['T']} snapshots into {h['n_tok']} real tokens",
               [r"\hat{R}=\frac{1}{T}XX^{H},\quad \tilde{R}=\frac{\hat{R}}{\|\hat{R}\|_F},\quad "
                r"\tilde{X}=\frac{X^{T}}{\|X\|_F}",
                r"t_n=[\,\mathrm{Re}\,\tilde{R}_{n,:}\ \ \mathrm{Im}\,\tilde{R}_{n,:}\,]\in\mathbb{R}^{2N},\quad n=1\ldots N",
                r"t_{N+k}=[\,\mathrm{Re}\,\tilde{X}_{k,:}\ \ \mathrm{Im}\,\tilde{X}_{k,:}\,]\in\mathbb{R}^{2N},\quad k=1\ldots T"],
               [f"{h['N']} covariance rows: the spatial statistics, whatever the snapshot order",
                f"{h['T']} snapshot tokens: each snapshot's own phases, which R̂ averages away",
                "Unit Frobenius scaling: the same input scale at any signal level",
                f"Output: {h['n_tok']} tokens × {2 * h['N']} numbers; no learned weights",
                dfm_example()], DFB_FIG["tokens"])


def s_dfm_embed():
    h, p = DFB, DFB["params"]
    dfm_detail(2, "projection and LayerNorm", f"Lift every token from {2 * h['N']} numbers to d = {h['d']} features",
               [r"u_i=W_{in}\,t_i+b_{in},\quad W_{in}\in\mathbb{R}^{d\times 2N}",
                r"\mathrm{LN}(u)=\gamma\odot\frac{u-\bar{u}}{\sqrt{\mathrm{var}(u)+\epsilon}}+\beta,\quad "
                r"e_i^{(0)}=\mathrm{LN}(u_i)+p_i"],
               [f"One W_in for all {h['n_tok']} tokens: {p['input_proj']:,} weights (W_in and b_in)",
                f"LayerNorm: each token to zero mean and unit variance, then a learned scale γ and shift β "
                f"({p['input_norm']} weights)",
                "Why: the transformer works in d dimensions; LN keeps every token's scale alike",
                f"p_i, the token's position vector, is added next (block 3)",
                f"Output: {h['n_tok']} × {h['d']}"])


def s_dfm_pos():
    h, p = DFB, DFB["params"]
    P = _DF["pos_embed"].numpy()
    Pn = P / np.linalg.norm(P, axis=1, keepdims=True)
    Cs = Pn @ Pn.T
    N_ = h["N"]
    off = lambda Mx: float(np.mean(Mx[~np.eye(len(Mx), dtype=bool)]))
    rows, snaps = off(Cs[:N_, :N_]), off(Cs[N_:, N_:])
    dfm_detail(3, "position vectors", "Tell the network which sensor row or snapshot each token is",
               [r"e_i^{(0)}=\mathrm{LN}(W_{in}t_i+b_{in})+p_i,\quad p_i\in\mathbb{R}^{d},\ i=1\ldots N+T"],
               ["Attention ignores order: without p_i the tokens would be an unordered set",
                f"{h['n_tok']} learned vectors of {h['d']}: {p['pos_embed']:,} weights",
                f"Right, learned: the covariance rows get distinct vectors (mean cosine {rows:.2f})",
                f"The {h['T']} snapshot vectors are nearly equal (mean cosine {snaps:.2f}): they mark a token as "
                "a snapshot more than which one, fitting scenes whose snapshots are interchangeable"], DFB_FIG["pos"])


def s_dfm_attn():
    h, p = DFB, DFB["params"]
    dfm_detail(4, "encoder self-attention", "Every token reads every other token, weighted by learned relevance",
               [r"\mathrm{head}_j=\mathrm{softmax}\left(\frac{(EW_j^{Q})(EW_j^{K})^{\top}}{\sqrt{d_k}}\right)EW_j^{V},"
                r"\quad d_k=\frac{d}{H}",
                r"\mathrm{MHSA}(E)=[\,\mathrm{head}_1\ \cdots\ \mathrm{head}_H\,]\,W^{O}"],
               [f"H = {h['heads']} heads of d_k = {h['d_k']}: {h['heads']} ways to compare tokens",
                f"W^Q, W^K, W^V, W^O, biases: {p['enc_attn']:,} weights per layer",
                "Each row of weights sums to 1 (softmax)",
                "Below: the example, mean of the heads; row = token updated, column = token read",
                "So covariance rows and snapshots exchange information"], DFB_FIG["enc"], wide=True)


def s_dfm_ffn():
    h, p = DFB, DFB["params"]
    dfm_detail(5, "encoder feed-forward, residuals, LayerNorm", "Transform each token on its own, keeping its input",
               [r"E'=\mathrm{LN}_1\left(E+\mathrm{MHSA}(E)\right)",
                r"E''=\mathrm{LN}_2\left(E'+W_2\,\mathrm{ReLU}(W_1E'+b_1)+b_2\right),\quad W_1\in\mathbb{R}^{d_{ff}\times d}"],
               [f"FFN: {h['d']} → {h['ffn']} → {h['d']} per token, {h['activation']}: {p['enc_ffn']:,} weights per layer",
                f"The residual adds keep the input; two LayerNorms ({p['enc_norm']} weights) after them (post-norm)",
                f"Dropout {h['dropout']:g} in training only",
                f"{h['n_enc']} layers of the same shape, each with its own weights: {p['encoder']:,} in all",
                f"Output: the memory E, {h['n_tok']} × {h['d']}, read by every decoder layer"])


def s_dfm_queries():
    h, p = DFB, DFB["params"]
    dfm_detail(6, "source queries", "One learned slot per source; each becomes one angle",
               [r"Z^{(0)}=[\,q_1\ \cdots\ q_M\,]^{\top},\quad q_m\in\mathbb{R}^{d}\ \mathrm{learned}"],
               [f"A bank of {h['q_bank']} queries ({p['query_embed']} weights); the first M are decoded, as M is given",
                "Set prediction, as in DETR: no query is tied to a fixed angle or source",
                "The decoder turns each query into one source's features (block 7)",
                "No grid and no peak search: the angle is regressed (block 8)"])


def s_dfm_dec():
    h, p = DFB, DFB["params"]
    cs = DFB["cross_cov_share"]                             # per layer, per query: its weight on the covariance rows
    pct = lambda q: " and ".join(f"{100 * cs[k][q]:.0f} %" for k in range(h["n_dec"]))
    dfm_detail(7, "decoder", "The queries look at each other, then read the measurement",
               [r"Z'=\mathrm{LN}_1\left(Z+\mathrm{MHSA}(Z)\right)",
                r"Z''=\mathrm{LN}_2\left(Z'+\mathrm{MHA}(Z',E,E)\right)",
                r"\mathrm{MHA}(Z',E,E)=[\,\ldots\ \mathrm{softmax}\left(\frac{Z'W_j^{Q}(EW_j^{K})^{\top}}{\sqrt{d_k}}\right)"
                r"EW_j^{V}\ \ldots\,]\,W^{O}",
                r"Z'''=\mathrm{LN}_3\left(Z''+\mathrm{FFN}(Z'')\right)"],
               [f"Self-attention ({p['dec_self']:,}): the queries share what each holds, so the two do not both take the same source",
                f"Cross-attention ({p['dec_cross']:,}): queries from Z', keys and values from the memory E",
                f"FFN ({p['dec_ffn']:,}) and three LayerNorms ({p['dec_norm']}); {h['n_dec']} layers, {p['decoder']:,} in all",
                "Right: the example's cross-attention, mean of the heads. Weight on the covariance rows, layers 1 and "
                f"2: query 1 {pct(0)}; query 2 {pct(1)}"],
               DFB_FIG["dec"])


def s_dfm_head():
    h, p = DFB, DFB["params"]
    lo, hi = h["sigma_range_deg"]
    dfm_detail(8, "angle and σ heads", f"Give each source an angle μ inside ±{h['theta_max_deg']:g}° and a spread σ",
               [r"\mu_m=\theta_{max}\tanh\left(w_{\mu}^{\top}z_m+b_{\mu}\right),\quad \theta_{max}="
                + f"{h['theta_max_deg']:g}" + r"^{\circ}",
                r"\sigma_m=\exp\left(\ln\sigma_{lo}+(\ln\sigma_{hi}-\ln\sigma_{lo})\,\mathrm{sigmoid}(w_{\sigma}^{\top}z_m"
                r"+b_{\sigma})\right)"],
               [f"{p['angle_head'] + p['sigma_head']} weights; tanh keeps μ inside the cone; σ in {lo:g}–{hi:g}°",
                f"Example: μ {deg_list(h['out_deg'])}, σ {deg_list(h['sigma_deg'])}; truths {deg_list(h['gt'])}",
                f"{shown(LITE)}'s MAP readout then gives {deg_list(h['map_deg'])}",
                f"GOSPA {h['gospa_mu']:.2f}° from μ, {h['gospa']:.2f}° after MAP; the cell's median {h['cell_median_gospa']:.2f}°"],
               DFB_FIG["head"])


def s_dfm_count():
    h, p = DFB, DFB["params"]
    dfm_detail(9, "count head (trained, unused here)", "Estimate how many sources there are",
               [r"\pi=\mathrm{softmax}\left(W_c\,\frac{1}{n}\sum_{i}e_i+b_c\right),\quad \hat{M}=1+\arg\max_k\,\pi_k"],
               [f"Reads the memory averaged over the {h['n_tok']} tokens; {p['count_head']} weights",
                "Trained with cross-entropy on the true count",
                "On the bench every algorithm is told M, so this head is not used",
                f"Example: p(M = 2) = {h['count_p'][1]:.4f}"])


def s_dfm_loss():
    h, t = DFB, DFB["train"]
    dfm_detail(10, "training", "A set loss on μ, and a likelihood that teaches σ",
               [r"\mathcal{L}_{RMSPE}=\min_{\sigma}\sqrt{\frac{1}{M}\sum_{m}\left[\left(\hat{\theta}_{\sigma(m)}-\theta_m+"
                r"\frac{\pi}{2}\right)\,\mathrm{mod}\,\pi-\frac{\pi}{2}\right]^{2}}",
                r"\mathcal{L}=\mathcal{L}_{RMSPE}+w\,\overline{\ln\sigma_m+\frac{r_m^{2}}{2\sigma_m^{2}}}+\mathrm{CE}(\pi,M),\quad "
                r"r_m=\mathrm{sg}(\mu_m)-\theta_m"],
               ["σ: every order of the outputs; the best counts, since query order is free",
                f"sg: no gradient to μ through the NLL, so σ only learns μ's spread; w = {h['nll_weight']:g}",
                "Errors wrapped modulo π, as the loss code does",
                f"{t['n_train']:,} training scenes: {100 * t['single_frac']:.0f} % one source, "
                f"{100 * t['coh_frac']:.0f} % independent pairs, {100 * (1 - t['single_frac'] - t['coh_frac']):.0f} % "
                "coherent pairs",
                f"Up to {t['epochs']} epochs, batch {t['batch']}; AdamW, learning rate {t['lr']:g}, weight decay "
                f"{t['weight_decay']:g}, cosine schedule; gradient clip {t['clip']:g}; dropout {t['dropout']:g}; "
                "the best validated epoch is kept",
                f"Coherent: ρ = {S.RHO_PARTIAL:g}. The bench uses two models: synthetic- and DataSim-trained"])


def s_eq_lite():
    sl = C.slide(f"{shown(CHOSEN)}: a small network plus the exact likelihood", EQ_THEME,
                 "The network gives each source an angle and a spread; a MAP search refines them")
    y = eq_block(sl, 1.2, "Network (as DoAFormer, smaller) and its two heads",
                 [r"\mu_m=" + f"{DOA_HI:g}" + r"^{\circ}\tanh(w_{\mu}^{T}q_m+b_{\mu}),\quad "
                  r"\sigma_m=\exp\left(\ln\sigma_{lo}+(\ln\sigma_{hi}-\ln\sigma_{lo})\,\mathrm{sigmoid}(w_{\sigma}^{T}q_m+b_{\sigma})\right)"],
                 [f"{N_ENC} + {N_DEC} layers, d = {D}; {N_LEARNED:,} weights ({head_n(_SD)} unused)",
                  f"σ in {LD['sigma_min_deg']:g}–{LD['sigma_max_deg']:g}°"])
    eq_block(sl, y + 0.2, "MAP search",
             [r"\hat{\theta}=\arg\min_{\theta}\ \beta\,NT\,\ln\mathrm{tr}[P^{\perp}(\theta)\hat{R}]+\sum_{m}\frac{(\theta_m-\mu_m)^{2}}{2\sigma_m^{2}}",
              r"\beta=\exp\left((1-\rho)\ln\beta_{inc}+\rho\ln\beta_{coh}\right),\quad \rho=\frac{|P_{12}|}{\sqrt{P_{11}P_{22}}}"],
             [f"One source: the whole {LD['map_step_deg']:g}° grid, β₁",
              "ρ: the two fitted waveforms' correlation at μ (P: their covariance)",
              f"Pairs: ±{LD['map_win_deg']:g}° around μ, and within {READOUT['synth']['map_kappa']:g}σ "
              f"(DataSim: {READOUT['datasim']['map_kappa']:g}σ), "
              f"≥ {LD['map_min_gap_deg']:g}° apart",
              f"σ ≥ {LD['map_step_deg']:g}°; a parabola refines the grid pick by at most one step",
              f"β₁, β_inc, β_coh: {', '.join(f'{v:g}' for v in list(READOUT['synth'].values())[:3])} (synthetic), "
              f"{', '.join(f'{v:g}' for v in list(READOUT['datasim'].values())[:3])} (DataSim)"])


def fmt_bytes(b):
    return f"{b:,.0f} B" if b < 1e3 else f"{b / 1e3:,.0f} kB" if b < 1e6 else f"{b / 1e6:.2f} MB"


def learned_n():
    """Each learned model's learned numbers: the network weights (Lite without its readout settings), DU's factors."""
    return {LITE: N_LEARNED, DFM: DF_PARAMS, "SubspaceNet-MUSIC": COST["params"]["SubspaceNet-MUSIC"], DU: DU_PARAMS}


def chart_memory(n):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ms = sorted(n, key=n.get)
    y = np.arange(len(ms))
    for k, m in enumerate(ms):
        c, shape, filled = C.STYLE[m]
        ax.barh(k, n[m] * FLOAT_BYTES, color=c, height=0.55)
        ax.text(n[m] * FLOAT_BYTES * 1.15, k, fmt_bytes(n[m] * FLOAT_BYTES), va="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_yticks(y, [shown(m) for m in ms], fontsize=9)
    ax.set_xlim(right=max(n.values()) * FLOAT_BYTES * 8)
    ax.set_xlabel("memory of the learned numbers, float32 [bytes], log scale", fontsize=9)
    C.style_ax(ax)
    fig.tight_layout()
    return C.save(fig, "impl_memory.png")


def s_memory():
    n = learned_n()
    ms = sorted(n, key=n.get, reverse=True)
    size = {m: {d: (WEIGHTS / CKPT[m].format(d=d)).stat().st_size for d in SET_NAME} for m in ms}
    sl = C.slide("The AI models: parameters and memory", "Results",
                 f"Learned parameters, and their memory at {FLOAT_BYTES} bytes each (float32); the stored files beside them")
    note = {LITE: f"+ {len(READOUT['synth'])} readout settings (β, κ)",
            DFM: f"{head_n(_DF):,} of them in an unused count head; + {len(READOUT['synth'])} readout settings",
            "SubspaceNet-MUSIC": f"{head_n(_SSN['synth']):,} of them in an unused count head",
            DU: "shifts on MFOCUSS's λ and p; a text file"}
    rows = [["Model", "Parameters", "Memory (float32)", "File: " + " / ".join(SET_NAME[d] for d in SET_NAME), "Note"]]
    rows += [[shown(m), f"{n[m]:,}", fmt_bytes(n[m] * FLOAT_BYTES),
              " / ".join(fmt_bytes(size[m][d]) for d in SET_NAME), note[m]] for m in ms]
    t = C.table(sl, 0.4, 1.25, 12.5, rows, [2.9, 1.7, 1.7, 2.6, 3.6], size=13, head_fill=B.THEMES["Results"][0])
    heat(t, [(i, 1) for i in range(1, len(rows))], [n[m] for m in ms], digits=0)
    heat(t, [(i, 2) for i in range(1, len(rows))], [n[m] for m in ms], digits=0)
    C.pic(sl, chart_memory(n), 0.5, 3.45, w=6.4)
    C.pts(sl, 7.2, 3.6, 5.8, 3.4, [
        f"{shown(DFM)}: {DF_PARAMS / N_LEARNED:.0f}× {shown(LITE)}'s memory",
        f"{shown(LITE)} and SubspaceNet: similar size ({fmt_bytes(N_LEARNED * FLOAT_BYTES)}, "
        f"{fmt_bytes(n['SubspaceNet-MUSIC'] * FLOAT_BYTES)})",
        f"{shown(DU)}: {DU_PARAMS} numbers; the rest is MFOCUSS itself",
        "All four also search a steering table at run time, as the classical methods do",
        "A file is larger than its numbers: each stored tensor adds a header",
    ], size=13)


def s_tasks_title():
    sl = B.prs.slides.add_slide(B.prs.slide_layouts[6])
    bg = sl.shapes.add_shape(1, 0, 0, B.prs.slide_width, B.prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = B.THEMES["Overview"][0]; bg.line.fill.background()
    white, pale = RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xDD, 0xE8, 0xF5)
    n = len(TASKS)
    B._add_text(sl, 0.8, 2.6, 11.7, 1.0, "Tasks", size=40, bold=True, color=white)
    B._add_text(sl, 0.8, 3.65, 11.7, 0.6, f"{datetime.date.today():%d %B %Y}", size=24, color=pale)
    n_sub = sum(len(t["subtasks"]) for t in TASKS)
    B._add_text(sl, 0.8, 4.4, 11.7, 0.5, f"The {n} tasks since {TASKS[0]['date']:%d %B %Y}, from tasks.md: "
                f"{sum(t['status'].startswith('Done') for t in TASKS)} done, "
                f"{sum(t['status'].startswith('In progress') for t in TASKS)} in progress"
                + (f"; {n_sub} subtasks" if n_sub else ""), size=16, color=pale)


def read_tasks():
    """tasks.md's tasks from TASKS_FROM on: number, title, date, status, and subtasks ("- `[x]` text" lines)."""
    md = TASKS_MD.read_text(encoding="utf-8")
    out = []
    for m in re.finditer(r"^## Task (\d+): (.+?)\n(.*?)(?=^## |\Z)", md, re.M | re.S):
        k, title, body = int(m.group(1)), m.group(2).strip(), m.group(3)
        d, st = re.search(r"^Date: (\S+)", body, re.M), re.search(r"^Status: (.+)$", body, re.M)
        if k >= TASKS_FROM and d and st:
            subs = [(mark == "x", text.strip()) for mark, text in re.findall(r"^- `\[([x ])\]` (.+)$", body, re.M)]
            out.append(dict(n=k, title=title, date=datetime.date.fromisoformat(d.group(1)), status=st.group(1).strip(),
                            subtasks=subs))
    assert out and [t["n"] for t in out] == list(range(TASKS_FROM, TASKS_FROM + len(out))), "tasks.md: a task is missing"
    return out


TASKS = read_tasks()
fill_of = lambda status: max((k for k in TASK_FILL if status.startswith(k)), key=len)
# one table row per task, then one per subtask (numbered n.j, coloured as its task when done, red when open)
TASK_ROWS = [r for t in TASKS for r in
             [[str(t["n"]), f"{t['date']:%d %b}", t["title"], t["status"], fill_of(t["status"])]]
             + [[f"{t['n']}.{j}", "", f"·  {text}", "done" if done else "open",
                 fill_of(t["status"]) if done else "In progress"] for j, (done, text) in enumerate(t["subtasks"], 1)]]


def s_tasks(part):
    n_parts = -(-len(TASK_ROWS) // TASKS_PER_SLIDE)
    per = -(-len(TASK_ROWS) // n_parts)                     # the rows spread evenly over the slides
    chunk = TASK_ROWS[part * per:(part + 1) * per]
    sl = C.slide(f"Tasks ({part + 1}/{n_parts}), {datetime.date.today():%d %b %Y}", "Overview",
                 "From tasks.md; green: done; yellow: done, not committed; red: in progress or open")
    rows = [["#", "Date", "Task", "Status"]] + [r[:4] for r in chunk]
    tb = C.table(sl, 0.4, 1.2, 12.5, rows, [0.65, 0.9, 7.0, 3.95], size=11, head_fill=B.THEMES["Overview"][0])
    for i, r in enumerate(chunk, 1):
        cell = tb.cell(i, 3)
        cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(*TASK_FILL[r[4]])


def s_lite_vs_dfm():
    sl = C.slide(f"{shown(LITE)} vs {shown(DFM)}: what changed, and why", EQ_THEME,
                 f"One design at two sizes: what {DF_PARAMS / N_LEARNED:.0f}× the weights buy")
    cpu = COST["cpu"]["ms_batch1"]
    b1, t1, tr1 = H2H[LITE, DFM]
    rows = [["", shown(DFM), shown(LITE)],
            ["Transformer", f"{DF_ENC} + {DF_DEC} layers, d = {DF_D}", f"{N_ENC} + {N_DEC} layers, d = {D}"],
            ["Weights", f"{DF_PARAMS:,} ({kb(DF_PARAMS) / 1e3:.1f} MB)", f"{N_LEARNED:,} ({kb(N_LEARNED):.0f} kB)"],
            ["Per source, the network gives", "an angle μ and a spread σ", "the same"],
            ["Training loss", "RMSPE + Gaussian NLL of σ", "the same"],
            ["Final angles", "MAP search: fit + prior N(μ, σ²)", "the same"],
            ["CPU, 1 thread, 1 scene: 1 / 2 sources", f"{cpu[DFM]['single']:.1f} / {cpu[DFM]['reuse15']:.1f} ms",
             f"{cpu[LITE]['single']:.1f} / {cpu[LITE]['reuse15']:.1f} ms"],
            ["GOSPA, two sources (mean)", f"{mean_pair(DFM):.2f}°", f"{mean_pair(LITE):.2f}°"],
            ["GOSPA, one source (mean)", f"{mean_single(DFM):.2f}°", f"{mean_single(LITE):.2f}°"],
            ["Over the 15 cells", "", f"beats in {b1}, ties {t1}, trails {tr1}"]]
    t = C.table(sl, 0.35, 1.2, 7.4, rows, [2.6, 2.3, 2.5], size=12, head_fill=B.THEMES["Results"][0])
    heat(t, [(2, 1), (2, 2)], [DF_PARAMS, N_LEARNED], digits=0)
    heat(t, [(6, 1), (6, 2)], [cpu[DFM]["reuse15"], cpu[LITE]["reuse15"]], digits=1)
    heat(t, [(7, 1), (7, 2)], [mean_pair(DFM), mean_pair(LITE)])
    heat(t, [(8, 1), (8, 2)], [mean_single(DFM), mean_single(LITE)])
    pic_box(sl, chart_lite_dfm(), 7.95, 1.15, 5.15, 5.9)
    C.pts(sl, 0.45, 5.1, 7.4, 1.95, [
        f"Same tokens and transformer, {DF_PARAMS / N_LEARNED:.0f}× fewer weights "
        f"(SubspaceNet: {COST['params']['SubspaceNet-MUSIC']:,})",
        "Both: μ and σ per source; a MAP search fits the angles near μ",
        f"{shown(DFM)} trains without dropout: with 0.1 it under-fit",
        "Lite's β, the fit's weight: " + "; ".join(
            f"{SET_NAME[d]} {READOUT[d]['map_beta_pair_inc']:g}"
            + (f" → {READOUT[d]['map_beta_pair_coh']:g} as a pair turns coherent"
               if READOUT[d]['map_beta_pair_coh'] != READOUT[d]['map_beta_pair_inc'] else "")
            for d in SET_NAME),
        f"{shown(DFM)}'s: " + "; ".join(
            f"{SET_NAME[d]} {READOUT_DFM[d]['map_beta_pair_inc']:g}"
            + (f" → {READOUT_DFM[d]['map_beta_pair_coh']:g}"
               if READOUT_DFM[d]['map_beta_pair_coh'] != READOUT_DFM[d]['map_beta_pair_inc'] else "")
            + f", within {READOUT_DFM[d]['map_kappa']:g}σ" for d in SET_NAME),
    ], size=13)


LAST_STEP = {RAW_MF: "MFOCUSS peaks, no refine", ML_BS: "peaks of the beamscan", ML_2D: "joint search, both angles", "MUSIC (classical)": "ML refinement",
             BASE: "ML refinement", "MFOCUSS tuned": "ML refinement", "IAA": "ML refinement", "SubspaceNet-MUSIC": "ML refine from two starts (synthetic net); own peaks (DataSim net)",
             DFM: "MAP search, network prior", LITE: "MAP search, network prior", DU: "MAP search, prior on DU's angles"}


def s_compare():
    sl = C.slide(f"All {N_ALG} algorithms and the baseline side by side", "Results",
                 "What each learns and how it ends; GOSPA means over the 12 two-source and 3 one-source cells")
    ln = learned_n()
    learned = {m: f"{ln[m]:,} " + ("numbers" if m == DU else "weights") + f" ({fmt_bytes(ln[m] * FLOAT_BYTES)})"
               for m in ln}
    rows = [["#", "Algorithm", "Kind", "Learned", "Last step", "Two sources", "One source"]]
    rows += [[rank_txt(m), shown(m), KIND[m], learned.get(m, "nothing"), LAST_STEP[m], f"{mean_pair(m):.2f}°",
              f"{mean_single(m):.2f}°"] for m in RANK]
    t = C.table(sl, 0.4, 1.25, 12.5, rows, [0.6, 2.85, 2.05, 2.5, 2.35, 1.1, 1.05], size=13,
                head_fill=B.THEMES["Results"][0])
    hilite(t, RANK.index(CHOSEN) + 1, range(5))
    for j, f in ((5, mean_pair), (6, mean_single)):
        heat(t, [(i, j) for i in range(1, len(rows))], [f(m) for m in RANK])
    C.pts(sl, 0.6, 5.55, 12.2, 1.45, [
        "Every algorithm is told the source count M",
        "The classical rows learn nothing; their columns differ only in the test scenes",
        f"Rank: two-source GOSPA, lower first (slide {SLIDES.index(s_rank) + 1}). "
        f"{BASELINE_NOTE}",
    ], size=14)


# ---------------------------------------------------------------- part 2b: plots of all the algorithms together
PLOT_Y, PLOT_H, PLOT_W = 1.12, 5.1, 12.7   # a plot's top, and the box it must fit [in]; its caption sits below
CAPTION_Y = PLOT_Y + PLOT_H + 0.12


def series_style(ax):
    C.style_ax(ax)
    return ax


def pic_fit(sl, path):
    """A plot scaled to fit PLOT_W x PLOT_H, centred."""
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    k = min(PLOT_W / w, PLOT_H / h)
    C.pic(sl, path, (B.SLIDE_W - w * k) / 2, PLOT_Y, w=w * k)


def chart_all_scen():
    fig, axes = plt.subplots(1, len(C.COLS), figsize=(12.6, 4.6), sharey=True)
    x = np.arange(len(C.SCEN))
    for ax, col in zip(axes, C.COLS):
        for m in RANK:
            C.mk(ax, x, [C.g4(s, col, m) for s in C.SCEN], m, ls="-", lw=1.0, ms=7)
        ax.plot(x, [bound(s, col) for s in C.SCEN], ls="--", color="#999999", lw=1.2, marker="x", ms=6,
                label="CRLB·√M (reference)")
        ax.set_yscale("log")
        ax.set_xticks(x, [C.SCEN_LAB[s].replace(" ", "\n", 1).replace("multipath", "multi-\npath") for s in C.SCEN],
                      fontsize=8)
        ax.set_title(col, fontsize=10.5)
        series_style(ax)
    axes[0].set_ylabel("GOSPA [deg], log scale; lower is better", fontsize=10)
    for ax in axes:
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.5, ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.16))
    return C.save(fig, "impl_all_scen.png")


def s_plot_scen():
    sl = C.slide(f"All {N_ALG} algorithms and the baseline: GOSPA in every scenario", "Results",
                 f"{C.META['N']} scenes per point; lower is better; dashed: the CRLB, a reference that binds only unbiased estimators")
    pic_fit(sl, chart_all_scen())
    worst = max(RANK, key=mean_pair)
    C.pts(sl, 0.6, CAPTION_Y, 12.2, 0.7, [
        f"{shown(CHOSEN)}: lowest in every two-source point; {shown(worst)}: highest, it seldom returns two angles",
    ], size=13)


CDF_CELLS = [("reuse15", "Sim→Sim"), ("multipath15", "Sim→Sim")]
CDF_MARKS = 8                      # markers per curve, so each curve keeps its shape marker


def chart_cdf():
    fig, axes = plt.subplots(1, len(CDF_CELLS), figsize=(12.6, 4.5), sharey=True)
    for ax, (s, col) in zip(axes, CDF_CELLS):
        for m in RANK:
            v = np.sort(G_SCENES[s, col, m])
            f = np.arange(1, len(v) + 1) / len(v)
            C.mk(ax, v, f, m, ls="-", lw=1.1, ms=6, markevery=max(1, len(v) // CDF_MARKS))
        ax.set_title(f"{C.SCEN_LAB[s]}, {col}", fontsize=10.5)
        ax.set_xlabel("GOSPA of a scene [deg]", fontsize=10)
        series_style(ax)
    axes[0].set_ylabel("share of scenes at or below", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.5, ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.17))
    return C.save(fig, "impl_cdf.png")


def s_plot_cdf():
    sl = C.slide("All algorithms: the spread over the scenes", "Results",
                 f"Per-scene GOSPA, {C.META['N']} scenes per curve; further left and higher is better")
    pic_fit(sl, chart_cdf())
    s, col = CDF_CELLS[-1]
    med = lambda m: float(np.median(G_SCENES[s, col, m]))
    C.pts(sl, 0.6, CAPTION_Y, 12.2, 0.7, [
        f"{C.SCEN_LAB[s]}, {col}: median scene {med(CHOSEN):.2f}° for {shown(CHOSEN)}, {med(DU):.2f}° for "
        f"{shown(DU)}, {med(BASE):.2f}° for {shown(BASE)}",
    ], size=13)


SNR_COL = "Sim→Sim"
SNR_BINS = 4                       # equal-width SNR bins over the drawn range
SNR_GROUPS = [("one source", ["single"]), ("two sources (reuse and multipath)", list(C.PAIRS))]


def snr_table():
    """{group name: {row: RMS GOSPA per SNR bin}}, and the bin edges."""
    ck = SNR_COL.replace("→", "-to-")
    edges = np.linspace(*S.SNR_DB_RANGE, SNR_BINS + 1)
    out = {}
    for name, scens in SNR_GROUPS:
        snr = np.concatenate([TR[f"{s}__{ck}____snr"] for s in scens])
        b = np.clip(np.digitize(snr, edges) - 1, 0, SNR_BINS - 1)
        out[name] = {m: np.array([np.sqrt(np.mean(np.concatenate([G_SCENES[s, SNR_COL, m] for s in scens])[b == k] ** 2))
                                  for k in range(SNR_BINS)]) for m in RANK}
    return out, edges


def chart_snr():
    tab, edges = snr_table()
    mids = (edges[:-1] + edges[1:]) / 2
    fig, axes = plt.subplots(1, len(SNR_GROUPS), figsize=(12.6, 4.5))
    for ax, (name, _) in zip(axes, SNR_GROUPS):
        for m in RANK:
            C.mk(ax, mids, tab[name][m], m, ls="-", lw=1.1, ms=7)
        ax.set_title(f"{name}, {SNR_COL}", fontsize=10.5)
        ax.set_xlabel("SNR per element [dB], bins", fontsize=10)
        ax.set_xticks(mids, [f"{lo:g}–{hi:g}" for lo, hi in zip(edges[:-1], edges[1:])], fontsize=9)
        series_style(ax)
    axes[0].set_ylabel("GOSPA [deg], RMS in the bin", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.5, ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.17))
    return C.save(fig, "impl_snr.png")


def s_plot_snr():
    sl = C.slide("All algorithms: error against SNR", "Results",
                 f"{SNR_COL}: scenes grouped into {SNR_BINS} equal-width SNR bins; lower is better")
    pic_fit(sl, chart_snr())
    tab, _ = snr_table()
    one, two = (tab[name] for name, _ in SNR_GROUPS)
    low2 = sum(two[CHOSEN][k] <= min(v[k] for v in two.values()) for k in range(SNR_BINS))
    hi1 = max(RANK, key=lambda m: np.mean(one[m]))
    C.pts(sl, 0.6, CAPTION_Y, 12.2, 0.7, [
        f"Two sources: {shown(CHOSEN)} lowest in {low2} of {SNR_BINS} bins; one source: {shown(hi1)} highest on average",
    ], size=13)


EX_CELLS = [("reuse15", "Sim→Sim"), ("multipath15", "Sim→Sim")]
EX_PAD_DEG = 8.0                   # angle axis margin around the truths and estimates


def ex_scene(s, col):
    """A typical scene: the one whose baseline (MFOCUSS + ML refine) GOSPA is nearest the cell's median."""
    g = G_SCENES[s, col, BASE]
    return int(np.argmin(np.abs(g - np.median(g))))


def chart_examples():
    fig, axes = plt.subplots(1, len(EX_CELLS), figsize=(12.6, 4.8))
    for ax, (s, col) in zip(axes, EX_CELLS):
        ck, i = col.replace("→", "-to-"), ex_scene(s, col)
        gt = TR[f"{s}__{ck}____az"][i]
        allv = list(gt)
        for r, m in enumerate(RANK):
            e = TR[f"{s}__{ck}____est__{m}"][i]
            e = e[np.isfinite(e)]
            allv += list(e)
            c, shape, filled = C.STYLE[m]
            ax.plot(e, np.full(len(e), r), ls="none", marker=shape, ms=9, color=c, mfc=c if filled else "white", mec=c,
                    mew=1.6)
            ax.text(1.01, r, f"{G_SCENES[s, col, m][i]:.1f}°", transform=ax.get_yaxis_transform(), va="center",
                    fontsize=8.5, color="#444444")
        for t in gt:
            ax.axvline(t, color=f"#{B.COL_OK}", ls="--", lw=1.2)
        ax.set_yticks(range(len(RANK)), [shown(m) for m in RANK], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(min(allv) - EX_PAD_DEG, max(allv) + EX_PAD_DEG)
        ax.set_xlabel("angle [deg]; dashed: the true angles", fontsize=10)
        ax.set_title(f"{C.SCEN_LAB[s]}, {col}, scene {i + 1}", fontsize=10.5)
        C.style_ax(ax)
        ax.grid(axis="x", alpha=0.25, lw=0.6)
    fig.tight_layout(w_pad=6)
    return C.save(fig, "impl_examples.png")


def s_plot_examples():
    sl = C.slide("All algorithms on two example scenes", "Results",
                 "Each algorithm's angles (markers) against the truth (dashed); right: that scene's GOSPA")
    pic_fit(sl, chart_examples())
    C.pts(sl, 0.6, CAPTION_Y, 12.2, 0.7, [
        f"A typical scene: the one where {shown(BASE)}'s GOSPA is nearest its cell median",
    ], size=13)


# ---------------------------------------------------------------- Synth→Synth: the networks against ML-2D and the
# bound (2026-11-29, the user's status list: "find out why doaFormer is better than the ML 2D when we have 2 targets",
# "why is the doaFormer improves when the two are correlated (and the ML-2D is getting worse)", "why is it better than
# CRLB 2-emmiters"); MFOCUSS as Hof runs it ("explain why the hof raw mfocuss is so bad").
SS = "Synth→Synth"
MLC = C.J("ml2d_learned_check.json")             # deck/ml2d_learned_check.py
CPC = C.J("crb_pair_curves.json")                # deck/crb_pair_curves.py
COH = C.J("coherence_phase_check.json")          # deck/coherence_phase_check.py
MFR = C.J("mfocuss_raw_check.json")              # deck/mfocuss_raw_check.py
CBC = C.J("crlb_best_check.json")                # deck/crlb_best_check.py (2026-12-02, "check if the crlb is the best")
DFF = C.J("dfm_pair_floor.json")                 # deck/dfm_pair_floor.py (2026-12-03, D8: DoAFormer's pair floor per SNR)
LEARNED = ("DoAFormer", "DU-MFOCUSS", "SubspaceNet")   # name prefixes of the trained rows; any other row is classical
SS_FIG = {k: REPO / f"data/simulations/Plots/impl/{k}.png"
          for k in ("ml2d_learned_check", "crb_pair_curves", "coherence_phase_check", "mfocuss_raw_check",
                    "dfm_pair_floor_snr", "dfm_pair_floor_ex1", "dfm_pair_floor_ex2")}
SS_TOP_H = 3.65                                  # a slide's figure across the top [in]; the bullets below it


def s_ss_ml2d():
    c = MLC["cells"]
    n_all = sum(v["n"] for v in c.values())
    fails = sum(v["search_fail"] for v in c.values())
    big, wrong = sum(v["big"] for v in c.values()), sum(v["big_wrong_pair"] for v in c.values())
    clean = max(v["clean_max_err"] for v in c.values())
    b = c["reuse15"]["bins"]
    mid = b[1]
    hi = [x for x in b if x["lo"] >= b[2]["lo"]]
    sl = C.slide(f"{SS}: why the networks beat ML-2D on two sources", "Results",
                 "Each row's error per source against the SNR, with the CRLB reference; the bench's own scenes")
    y = pic_box(sl, SS_FIG["ml2d_learned_check"], 0.3, 1.1, 12.7, SS_TOP_H)
    C.pts(sl, 0.5, y + 0.1, 12.3, 7.05 - y - 0.1, [
        f"No bug in ML-2D: its pick fits at least as well as the truth in {n_all - fails:,} of {n_all:,} pair scenes; "
        f"the {fails} others meet Hof's {MIN_SEP:g}° spacing rule. Noise-free, it returns the truth within {clean:.2f}°",
        f"Its big misses (over {MLC['big_err_deg']:g}°) are the fit's own best pair: the truth fits worse in {wrong} of "
        f"{big}. With {T_SNAP} snapshots and a {APERTURE / WAVELEN:.2f} λ aperture, noise moves ML's optimum",
        f"The networks learned the generator: angles, gaps, ρ = {S.RHO_PARTIAL:g}, powers, SNR. ML-2D uses none of it",
        f"Reuse ≥15°, per SNR bin: ML-2D sits on the CRB at the true parameters ({mid['rms_capped'][ML_2D]:.2f}° vs "
        f"{mid['crb_true']:.2f}° at "
        f"{mid['lo']:.0f}–{mid['hi']:.0f} dB); {shown(DFM)} stays near "
        f"{np.mean([x['rms_capped'][DFM] for x in hi]):.1f}° from {hi[0]['lo']:.0f} dB on",
        f"Errors capped at {MLC['cap_deg']:g}°. deck/ml2d_learned_check.py; generator shifts: next slide",
    ], size=13)


def s_ss_crlb():
    c, one = CPC, CPC["one_source"]
    rk = list(c["at_sep"])                       # equal power, weaker source, multipath
    g0 = f"{GAPS[0]:g}"
    sl = C.slide("Why the learned rows go below the two-source CRLB", "Results",
                 f"The CRLB per source against the pair's gap and the SNR (T = {c['T']}, the bench's steering)")
    y = pic_box(sl, SS_FIG["crb_pair_curves"], 0.3, 1.1, 12.7, SS_TOP_H)
    # Who goes below the bound, when, and why (deck/crlb_best_check.py, 2026-12-02): rows scored as the tables score
    # them (GOSPA) against the bound on GOSPA's scale, a paired bootstrap over each cell's scenes.
    sm = CBC["summary"]
    assert all(m.startswith(LEARNED) for m in sm["below"]), \
        f"a classical row is below the CRLB: {sm['below']}"
    listed = lambda d: ", ".join(f"{shown(m)} {len(v)}" for m, v in sorted(d.items(), key=lambda kv: -len(kv[1]))
                                 if m in ROWS)
    pair = [v for v in CBC["cells"].values() if v["M"] > 1]
    top = (min(v["snr_parts_db"][-1][0] for v in pair), max(v["snr_parts_db"][-1][1] for v in pair))
    nets = [sm["gap_slope"][m] for m in (DFM, LITE)]
    C.pts(sl, 0.5, y + 0.1, 12.3, 7.05 - y - 0.1, [
        "The CRLB binds unbiased estimators that know only the data model; the networks are biased, and know the generator",
        f"Below the CRLB·√2 reference on GOSPA's scale (paired test), of {sm['n_pair_cells']} pair cells: "
        f"{listed(sm['below'])}. No classical row",
        f"Only at low SNR. Top SNR third ({top[0]:.0f}–{top[1]:.0f} dB): "
        + (f"{listed(sm['below_top_third'])}" if sm["below_top_third"] else "no row below it in any cell")
        + f". Bottom third: {listed(sm['below_bottom_third'])}",
        f"The bias: the networks pull a pair's gap toward the training range. Gap slope "
        f"{min(n[0] for n in nets):.2f}–{max(n[1] for n in nets):.2f} on {CBC['gap_col']}; "
        f"{shown(ML_2D)} {sm['gap_slope'][ML_2D][0]:.2f}–{sm['gap_slope'][ML_2D][1]:.2f}",
        f"Not the cause: GOSPA's {CBC['gospa_c_deg']:g}° cap moves the CRLB reference by {sm['cap_change_max_pct']:.0f} % at most. "
        f"True noise and waveforms raise it by {sm['true_vs_plugin_pct'][1]:.0f} % at most",
        f"A second source shares the information: at {c['snr_mid_db']:g} dB, one source {one:.2f}°; a pair {g0}° apart "
        f"{c['at_sep'][rk[0]][g0]:.2f}° (×{c['ratio_to_one'][rk[0]][g0]:.0f}); its weaker at {S.POWER_IMBALANCE[0]:g}× power "
        f"×{c['ratio_to_one'][rk[1]][g0]:.0f}; coherent ×{c['ratio_to_one'][rk[2]][g0]:.0f}",
    ], size=13)


_du_pick = lambda d: json.loads((REPO / f"data/weights/{PRE_DU}/du_hof_150MHz_{d}_log.json").read_text())["regimes"]["2"]["pick"]
_du_w = lambda folder, d: json.loads((REPO / f"data/weights/{folder}/du_hof_150MHz_{d}.json").read_text())
DU_KEPT = [SET_NAME[d] for d in ("synth", "datasim")    # DU's pair training kept an earlier file (train_du_hof.py:
           if _du_pick(d).startswith("none qualified")]  # "none qualified: kept <file>")
# ... but on 30 Nov the trainer's fallback was a fixed older file, not the deployed one (fixed 1 Dec): where the kept
# file differs from the weights deployed before (the PRE backup), the domain fell back. set name -> the file's folder.
DU_FELL_BACK = {SET_NAME[d]: _du_pick(d).split("/")[-2] for d in ("synth", "datasim")
                if SET_NAME[d] in DU_KEPT and _du_w(PRE_DU, d) != _du_w(PRE, d)}
GEN_RUN = C.J(f"{PRE_DU}/eval_150.json")         # the bench of 1 Dec: the generator-fix round's own result
COH_OLD = C.J(f"{PRE}/coherence_phase_check.json")
E150_OLD = C.J(f"{PRE}/eval_150.json")
COH_FIG_OLD = REPO / f"data/simulations/results/{PRE}/plots_impl/coherence_phase_check.png"


def s_ss_coherence():
    """The finding of 2026-11-29, on the generator and networks of then (kept from the backup)."""
    c = COH_OLD["cells"]
    ph0, phr = COH_OLD["phases"]
    rho_tr = S.RHO_PARTIAL
    r_hi = max(COH_OLD["rhos"])
    g = lambda scen, rho, ph, m: c[scen][f"{rho:g}|{ph}"]["gospa"][m]
    scen = "multipath25"
    sl = C.slide(f"{SS}: why {shown(DFM)} improved as the paths correlated (29 Nov, before the fix)", "Results",
                 f"The bench's own multipath scenes replayed at other coherences, with the generator's 0° path phase and "
                 f"a random one ({COH_OLD['n']} scenes per point); the networks of then")
    y = pic_box(sl, COH_FIG_OLD, 0.3, 1.1, 12.7, SS_TOP_H)
    d_dfm = g(scen, rho_tr, phr, DFM) - g(scen, rho_tr, ph0, DFM)
    d_ml = g(scen, rho_tr, phr, ML_2D) - g(scen, rho_tr, ph0, ML_2D)
    C.pts(sl, 0.5, y + 0.1, 12.3, 7.05 - y - 0.1, [
        "The generator mixes the second path as s₂ = ρ s₁ + √(1 − ρ²) w, with no phase between the paths. "
        "As ρ → 1 the scene is one wavefront, (a(θ₁) + ρ a(θ₂)) s₁, whose shape fixes both angles",
        f"{shown(DFM)} learned to invert that shape: {g(scen, rho_tr, ph0, DFM):.2f}° → {g(scen, r_hi, ph0, DFM):.2f}° "
        f"from ρ = {rho_tr:g} to {r_hi:g} ({C.SCEN_LAB[scen]}). ML-2D fits two free waveforms; a nearly rank-one "
        f"scene fits many pairs: {g(scen, rho_tr, ph0, ML_2D):.2f}° → {g(scen, r_hi, ph0, ML_2D):.2f}°",
        f"Give the paths a random phase: at ρ = {rho_tr:g}, {shown(DFM)} "
        f"{g(scen, rho_tr, ph0, DFM):.2f}° → {g(scen, rho_tr, phr, DFM):.2f}° ({d_dfm:+.2f}°); ML-2D "
        f"{g(scen, rho_tr, ph0, ML_2D):.2f}° → {g(scen, rho_tr, phr, ML_2D):.2f}° ({d_ml:+.2f}°); {shown(LITE)} "
        f"{g(scen, rho_tr, ph0, LITE):.2f}° → {g(scen, rho_tr, phr, LITE):.2f}°. The CRLB falls too (median "
        f"{c[scen][f'{rho_tr:g}|{ph0}']['crb_median']:.2f}° → {c[scen][f'{rho_tr:g}|{phr}']['crb_median']:.2f}°): "
        "the 0° phase is the hard case for ML",
        "So the networks' multipath edge depended on the generator's 0° path phase. The generator now draws it at "
        "random, and every network was retrained on it (30 Nov): next slide",
    ], size=13)


def s_ss_coherence_after():
    """The same test on the fixed generator, with the networks retrained on it (2026-11-30)."""
    c = COH["cells"]
    ph0, phr = COH["phases"]                     # 0 deg (the old generator), random (the generator now)
    rho_tr = S.RHO_PARTIAL
    g = lambda scen, rho, ph, m: c[scen][f"{rho:g}|{ph}"]["gospa"][m]
    sl = C.slide(f"{SS}: the paths' coherence after the fix (30 Nov)", "Results",
                 f"The same test: the networks retrained on random path phases, the bench's new scenes ({COH['n']} per "
                 "point)")
    y = pic_box(sl, SS_FIG["coherence_phase_check"], 0.3, 1.1, 12.7, SS_TOP_H)
    best = lambda scen, ph: min((ML_2D, DFM, LITE), key=lambda m: g(scen, rho_tr, ph, m))
    C.pts(sl, 0.5, y + 0.1, 12.3, 7.05 - y - 0.1, [
        *[f"{C.SCEN_LAB[s]}, ρ = {rho_tr:g}, {lab}: ML-2D {g(s, rho_tr, ph, ML_2D):.2f}°, "
          f"{shown(DFM)} {g(s, rho_tr, ph, DFM):.2f}°, {shown(LITE)} {g(s, rho_tr, ph, LITE):.2f}°"
          for ph, lab in ((phr, "random phase (now)"), (ph0, "0° phase (before)")) for s in c],
        "Lowest at the random phase: " + ", ".join(f"{C.SCEN_LAB[s]} {shown(best(s, phr))}" for s in c),
        "deck/coherence_phase_check.py, on the generator and networks of 30 Nov",
    ], size=13)


SHIFT = C.J("shift_cells.json")                  # deck/shift_cells.py: the generator's rho or SNR range moved
SHIFT_WIDE = C.J("shift_cells_nets_wide.json")   # deck/shift_cells.py --suffix _wide: networks trained wider
DFM_PAIR = C.J("dfm_pair_refine_check.json")     # deck/dfm_pair_refine_check.py: DoAFormer's pair floor
SHIFT_ROWS = [ML_2D, BASE, DU, DFM, LITE, "SubspaceNet-MUSIC"]
SHIFT_NETS = [DFM, LITE, "SubspaceNet-MUSIC"]
DFM_COUNT_ROW = "DoAFormer + count refine"       # dfm_pair_refine_check's row: DoAFormer + the count-aware ML refine


def s_ss_shift():
    """2026-12-02 (D2): the networks off the generator's training values; then trained wider (not adopted)."""
    m = SHIFT["meta"]
    lab = lambda k: (f"{C.SCEN_LAB[k.split('|')[0]]}, " + k.split("|")[1].replace("rho", "ρ"))
    sl = C.slide(f"{SS}: the networks off their training values", "Results",
                 f"The bench's own scenes with one value moved: ρ (trained at {m['rho_train']:g}) or the SNR (trained "
                 f"{m['snr_train_db'][0]:g}–{m['snr_train_db'][1]:g} dB); {m['N']} scenes per cell. "
                 "Table: the 7 Dec networks; the wider-trained test is of 2 Dec")
    rows = [["GOSPA [deg]"] + [shown(r) for r in SHIFT_ROWS] + ["CRLB·√M"]]     # the bound on GOSPA's scale (Task 61)
    vals = []
    for k, c in SHIFT["cells"].items():
        v = [c[r][2] for r in SHIFT_ROWS]
        vals.append(v)
        rows.append([lab(k)] + [f"{x:.2f}" for x in v] + [f"{c['CRLB'][0] * np.sqrt(M_OF[k.split('|')[0]]):.2f}"])
    t = C.table(sl, 0.35, 1.2, 12.6, rows, [2.6] + [1.35] * len(SHIFT_ROWS) + [1.3], size=11,
                head_fill=B.THEMES["Results"][0])
    for i, v in enumerate(vals, 1):
        heat(t, [(i, 1 + j) for j in range(len(SHIFT_ROWS))], v)
    n = len(SHIFT["words"])
    tr = {r: [k for k, w in SHIFT["words"].items() if w[f"{r} vs {ML_2D}"] == "trails"] for r in SHIFT_NETS}
    v = SHIFT_WIDE["verdict"]
    n_bench = sum(not k.startswith("shift: ") for k in SHIFT_WIDE["cells"])
    hi = next(k for k in DFM_PAIR if k.startswith("shift: "))
    bc = [k for k in DFM_PAIR if not k.startswith("shift: ")]
    worse = sum(DFM_PAIR[k][DFM_COUNT_ROW]["word"] == "trails" for k in bc)
    rho_w, snr_w = (B._module_literal(B._RETRAIN_PY, k) for k in ("TRAIN_RHO_RANGE", "TRAIN_SNR_DB_RANGE"))
    C.pts(sl, 0.5, 4.05, 12.3, 3.0, [
        "Against ML-2D (paired bootstrap): " + "; ".join(
            f"{shown(r)} trails on " + (f"{len(t_)} of {n}" if len(t_) > 1 else (lab(t_[0].replace('shift: ', ''))
                                                                              if t_ else "none")) for r, t_ in tr.items()),
        f"Trained on ρ ~ U({rho_w[0]:g}, {rho_w[1]:g}), SNR {snr_w[0]:g}–{snr_w[1]:g} dB: " + "; ".join(
            f"{shown(r)} {v[r]['mean_ratio_shift']:.2f}× here, {len(v[r]['trails_bench'])} of {n_bench} bench cells "
            "worse" for r in SHIFT_NETS)
        + (". None adopted (the rule: no bench or shift cell worse, shift mean below "
           f"{B._module_literal(B._SHIFT_PY, 'MAX_SHIFT_MEAN_RATIO'):g}×)" if not any(v[r]["adopt"] for r in SHIFT_NETS)
           else ""),
        f"Before 7 Dec, {shown(DFM)} at high SNR stayed {DFM_PAIR[hi][DFM]['rms']:.2f}°: no grid, and its "
        f"refine skipped close pairs. The count-aware ML refine got {DFM_PAIR[hi][DFM_COUNT_ROW]['rms']:.2f}° there, "
        f"but was worse in {worse} of {len(bc)} bench pair cells (next slides). Since 7 Dec it ends in Lite's MAP "
        f"readout: GOSPA {SHIFT['cells'][hi.replace('shift: ', '')][DFM][2]:.2f}° in that cell",
        f"{shown(LITE)}, the chosen algorithm: " + ("never trails ML-2D here" if not tr[LITE] else
                                                   f"trails ML-2D on {len(tr[LITE])} of {n}")
        + f"; at high SNR {DFM_PAIR[hi]['Lite']['rms']:.2f}° (ML-2D {DFM_PAIR[hi]['ML-2D']['rms']:.2f}°)",
    ], size=13)


# DoAFormer's pair floor per SNR bin (deck/dfm_pair_floor.py, 2026-12-03): the D8 decision, "do as you recommend".
DFF_COUNT, DFF_NOGUARD = "count refine", "local refine, no guard"   # dfm_pair_floor's row names
LITE_ROW, ML_ROW = "Lite", "ML-2D"                                   # (its names for DoAFormer-Lite and ML-2D)
DFF_SCEN = {"reuse25": "reuse ≥25", "multipath15": "multipath ≥15"}
DFF_EX_LOSS = B._module_literal(REPO / "deck/dfm_pair_floor.py", "EX_LOSS_DEG")   # example 2's "worsens by over"


def _dff_span(vals, fmt=".1f"):
    lo, hi = min(vals), max(vals)
    return f"{lo:{fmt}}" if f"{lo:{fmt}}" == f"{hi:{fmt}}" else f"{lo:{fmt}}–{hi:{fmt}}"


def s_ss_dfm_floor():
    m, bins = DFF["meta"], DFF["bins"]
    sc = m["scens"]
    top = f"{m['bins'][-1][0]}-{m['bins'][-1][1]}"
    at = lambda s, row: bins[f"{s}|{top}"]["rms"][row]
    bt = DFF["bias_top_bin"]
    xo = DFF["crossover_db"]
    ng = [v["rms"][DFF_NOGUARD] for v in bins.values()]
    lw = [v["lite_vs_count"] for v in bins.values()]
    lite_words = (f"beats or ties that refine in all {len(lw)} bins" if "trails" not in lw else
                  f"beats that refine in {lw.count('beats')}, ties in {lw.count('ties')}, trails in "
                  f"{lw.count('trails')} of {len(lw)} bins")
    both = " and ".join(f"{at(s, DFM):.2f}° ({DFF_SCEN[s]})" for s in sc)
    bw = {bins[f"{s}|{a}-{b}"]["word_vs_dfm"][DFF_COUNT] for s in sc for a, b in m["bins"] if a < xo[s]}
    below = " or ".join(w for w in ("ties", "trails") if w in bw) or "beats"
    sl = C.slide(f"{SS}: DoAFormer's pair floor before 7 Dec — why it stayed (3 Dec)", "Results",
                 f"RMS GOSPA per SNR bin, {m['n_bin']} scenes each: the bench's scenes with the SNR drawn in the bin. "
                 "Superseded on 7 Dec: DoAFormer now ends in Lite's MAP readout")
    y = pic_box(sl, SS_FIG["dfm_pair_floor_snr"], 0.3, 1.1, 12.7, SS_TOP_H)
    C.pts(sl, 0.5, y + 0.1, 12.3, 7.05 - y - 0.1, [
        f"At {m['bins'][-1][0]}–{m['bins'][-1][1]} dB {shown(DFM)} reads {both}. "
        f"{shown(LITE)} reads {' and '.join(f'{at(s, LITE_ROW):.2f}°' for s in sc)}; "
        f"ML-2D {' and '.join(f'{at(s, ML_ROW):.2f}°' for s in sc)}",
        f"Cause 1: it regresses angles, with no grid. At that SNR each source sits "
        f"{_dff_span([bt[s][DFM]['outward_mean'] for s in sc])}° too far out. "
        f"Its scatter there is {_dff_span([bt[s][DFM]['jitter_sd'] for s in sc])}°; ML-2D's is "
        f"{_dff_span([bt[s][ML_ROW]['jitter_sd'] for s in sc])}°",
        f"Cause 2: its refine runs only {m['refine_min_sep_deg']:g}° from the other source. Bench pairs are "
        f"{GAPS[0]:g}–{S.SEP_MAX_DEG:g}° apart, so it never runs. "
        f"Guard off, both slide onto one lobe: {_dff_span(ng, '.0f')}°",
        f"The count-aware joint-ML refine beats {shown(DFM)} from {_dff_span(list(xo.values()), 'g')} dB up. "
        f"Below that it {below}: it climbs to the likelihood's top, which noise moves",
        f"Decision (3 Dec): no change to {shown(DFM)}. {shown(LITE)}, the chosen network, {lite_words}",
    ], size=13)


def s_ss_dfm_ex(n):
    ex = DFF["examples"][n]
    scen = ex["key"].split("|")[0]
    gt, e, g = ex["gt"], ex["est"], ex["gospa"]
    pair = lambda v: f"{v[0]:.1f}°, {v[1]:.1f}°"
    off = [abs(a - b) for a, b in zip(ex["criterion_max"], gt)]
    peak = f"The joint criterion peaks {off[0]:.1f}° and {off[1]:.1f}° from the two truths"
    sl = C.slide(f"{SS}: " + ("DoAFormer's floor in one scene" if n == 0 else "where the joint-ML refine loses")
                 + f" ({DFF_SCEN[scen]}, {ex['snr']:.1f} dB)", "Results",
                 "Left: the beamscan, with each row's angles. Right: the joint ML criterion over the pair "
                 "(the scene's selection rule is in the figure's title)")
    y = pic_box(sl, SS_FIG[f"dfm_pair_floor_ex{n + 1}"], 0.3, 1.1, 12.7, SS_TOP_H + 0.5)
    out = e[DFM][0] < gt[0] and e[DFM][1] > gt[1]
    items = [f"Truth {pair(gt)}. {shown(DFM)}: {pair(e[DFM])}, GOSPA {g[DFM]:.2f}"
             + (": both sources pushed outward" if out else "")]
    if n == 0:
        items += [f"Both sources sit in one beamscan lobe. Guard off, the local refine pulls them together: "
                  f"{pair(e[DFF_NOGUARD])}, GOSPA {g[DFF_NOGUARD]:.2f}",
                  f"{peak}. The count refine and ML-2D reach it: "
                  f"GOSPA {g[DFF_COUNT]:.2f} and {g['ML-2D']:.2f}. {shown(LITE)}: {g['Lite']:.2f}"]
    else:
        gate = DFF["eig_gate"]
        items += [f"{peak}. The count refine climbs there: "
                  f"GOSPA {g[DFF_COUNT]:.2f}; ML-2D {g['ML-2D']:.2f}. {shown(LITE)}: {g['Lite']:.2f}",
                  f"In this bin the refine worsens {ex['n_worse']} of {ex['n']} scenes by over {DFF_EX_LOSS:g}°, "
                  f"and improves {ex['n_better']}. {shown(DFM)}'s prior keeps it nearer the truth",
                  f"An SNR gate could refine only above {_dff_span(list(DFF['crossover_db'].values()), 'g')} dB. "
                  f"An eigenvalue SNR estimate finds that split with "
                  f"{_dff_span([v['miscls_pct'] for v in gate.values()], '.0f')} % of scenes on the wrong side. "
                  f"Not built: {shown(LITE)} already follows the CRLB"]
    C.pts(sl, 0.5, y + 0.1, 12.3, 7.05 - y - 0.1, items, size=13)


def s_gen_fix():
    """What changed on 2026-11-30: the generator, the retraining, DU's re-tune; old against new bench GOSPA."""
    rows_m = [LITE, DFM, DU, BASE, ML_2D, "SubspaceNet-MUSIC"]
    old = lambda s, c, m: E150_OLD["cells"][f"{s}|{c}|{m}"][4]
    new = lambda s, c, m: GEN_RUN["cells"][f"{s}|{c}|{m}"][4]     # that round's bench (1 Dec), before DU's 2 Dec retrain
    sl = C.slide("What changed on 30 Nov: the scene generator", "Results",
                 "Every number in this deck is from the fixed generator, and the networks retrained on it")
    rows = [["GOSPA [deg]: before → 1 Dec bench", "Cell"] + [shown(m) for m in rows_m]]
    vals = []
    for s in C.PAIRS:
        for k, c in enumerate(C.COLS):
            v_old = [old(s, c, m) for m in rows_m]
            v_new = [new(s, c, m) for m in rows_m]
            vals.append(v_new)
            rows.append([C.SCEN_LAB[s] if k == 0 else "", c]
                        + [f"{a:.2f} → {b:.2f}" for a, b in zip(v_old, v_new)])
    t = C.table(sl, 0.35, 1.2, 12.6, rows, [1.6, 1.4] + [1.6] * len(rows_m), size=10,
                head_fill=B.THEMES["Results"][0])
    for i, v in enumerate(vals, 1):
        t.rows[i].height = Inches(FINAL_ROW_H)
        heat(t, [(i, 2 + j) for j in range(len(rows_m))], v)      # colour: the new values, per row
    for k in range(len(C.PAIRS)):
        r = 1 + k * len(C.COLS)
        t.cell(r, 0).merge(t.cell(r + len(C.COLS) - 1, 0))
        t.cell(r, 0).vertical_anchor = MSO_ANCHOR.MIDDLE
    mp = [s for s in C.PAIRS if s.startswith("multipath")]
    mp_mean = lambda f, m: np.mean([f(s, c, m) for s in mp for c in C.COLS])
    shift = lambda m: f"{shown(m)} {mp_mean(old, m):.2f} → {mp_mean(new, m):.2f}"
    one = lambda f, m: np.mean([f("single", c, m) for c in C.COLS])
    d_one = max(abs(old("single", c, m) - new("single", c, m)) for m in rows_m if m != DFM for c in C.COLS)
    C.pts(sl, 0.45, 5.0, 12.4, 2.2, [
        "Generator: a multipath pair's second path now has a random phase (it was 0°, the hard case for ML)",
        "An echo now carries its own source's power",
        "Retrained on it: DoAFormer, DoAFormer-Lite (and its readout), SubspaceNet"
        + ("" if DU_KEPT else f", {DU}"),
        *([f"{DU}'s pair training found no candidate that passed validation: it kept an earlier file"
           + ("" if not DU_FELL_BACK else "; " + ", ".join(
               f"{k} fell back to the trainer's old default (data/weights/{v}), not its deployed weights"
               for k, v in DU_FELL_BACK.items()) + " (fixed 1 Dec; retrained 2 Dec)")]
          if DU_KEPT else []),
        f"DU's prior refine re-tuned on dev scenes: w_inc {E150_OLD['meta']['du_deploy']['w_inc']:,.0f} → "
        f"{DEP['w_inc']:,.0f}, w_coh {E150_OLD['meta']['du_deploy']['w_coh']:g} → {DEP['w_coh']:,.0f} deg²; "
        + ("the echo rule kept" if ECHO_ON else "the echo rule off"),
        f"Multipath, mean of {len(mp) * len(C.COLS)} cells: {shift(ML_2D)}, {shift(BASE)}",
        f"The networks no longer gain from the 0° phase: {shift(LITE)}, {shift(DFM)}",
        f"One source: retrained {shown(DFM)}'s mean {one(old, DFM):.2f} → {one(new, DFM):.2f}; "
        + (f"the others within {d_one:.2f}° per cell" if d_one >= SHOWN_STEP / 2 else "the others unchanged"),
    ], size=12)


def s_mf_raw():
    st, cs = MFR["settings"], MFR["cells"]
    one = cs["single"]
    n_one = sum(one["lambda_used"].values())
    leaf_lams = ", ".join(sorted({f"{l['lambda']:g}" for l in st["rule_leaves"]}, key=float))
    lam_top = max(one["lambda_used"], key=one["lambda_used"].get)
    sl = C.slide(f"{C.shown(RAW_MF)}: its settings in this run", "Results",
                 "Hof's MFOCUSS as the bench runs it (eval_150.mfocuss_hof, src/methods_pack/hof_doa.py)")
    rows = [["Setting", "Value in this run", "Note"],
            ["λ, two sources", f"{st['pair_lambda']:g}, fixed", "the lowest pair error on dev scenes (2026-11-19)"],
            ["λ, one source", "Hof's lambda_rule", f"a tree on c_ν, δ₁ → one of {len(st['rule_leaves'])} leaves, λ "
             f"{leaf_lams}; {lam_top} in {one['lambda_used'][lam_top]} "
             f"of {n_one} new scenes"],
            ["λ over the iterations", "constant" if st["lambda_constant"] else "scheduled", f"growth rate {st['lambda_growth_rate']:g}"],
            ["p", f"{st['p_init']:g}" + (", constant" if st["p_constant"] else ""), "γ ← (‖μᵢ‖²/T)^(1−p/2): close to ℓ₀"],
            ["Iterations", f"≤ {st['max_iters']}", f"stop when the relative change of μ is below {st['epsilon']:g} and "
             "has settled over the last 3 iterations"],
            ["Dictionary", f"{st['grid_step_deg']:g}° grid, ±{st['grid_span_deg'][1]:g}°", f"{st['dict_size']:,} unit-norm "
             f"recorded steering vectors; peaks within ±{st['cone_deg']:g}°"],
            ["Start, scale, prune", f"γ from the {st['gamma_init']}", f"input scaled to RMS {st['nf_rms']:g}; γ below "
             f"{st['prune_gamma_th_db']:g} dB pruned"],
            ["Peaks", f"the M largest of ‖μᵢ‖², ≥ {st['min_dist_deg']:g}° apart", f"weak-peak filter {st['mf_power_th_db']:g} dB; "
             "a peak (or the beamscan's maximum) on the dictionary's end: no estimate"]]
    C.table(sl, 0.4, 1.2, 12.5, rows, [2.3, 3.6, 6.6], size=12, head_fill=B.THEMES["Results"][0])
    C.pts(sl, 0.5, 5.0, 12.3, 1.95, [
        "Hof's production values (cArray HH_DOA defaults) except λ on pairs; DU-MFOCUSS learns shifts on λ and p, inside (0, 1)",
        "MFOCUSS + ML refine starts from these peaks; DU-MFOCUSS from its own",
        "Why it trails: next slide",
    ], size=13)


def s_mf_why():
    cs = MFR["cells"]
    one, pr, mp = cs["single"], cs["reuse15"], cs["multipath15"]
    bench = "as on the bench"
    lam_keys = [k for k in one["rows"] if k.startswith("λ")]
    best_one = min(lam_keys, key=lambda k: one["rows"][k]["gospa"])
    lam_top = max(one["lambda_used"], key=one["lambda_used"].get)
    sl = C.slide(f"{C.shown(RAW_MF)}: why it trails", "Results",
                 f"{MFR['n']} new Synth scenes per scenario (seeds no other script used); λ moved with p = 0.01; "
                 "the ML references beside it")
    y = pic_box(sl, SS_FIG["mfocuss_raw_check"], 0.3, 1.1, 12.7, SS_TOP_H)
    ref2 = lambda c, m: c["refs"][m]["gospa"]
    lam_max = f"λ = {max(float(k.split('= ')[1]) for k in lam_keys):g}"
    p_half = "p = 0.5"
    row = lambda c, k: c["rows"][k]
    C.pts(sl, 0.5, y + 0.1, 12.3, 7.05 - y - 0.1, [
        f"One source: the lambda_rule picks λ = {lam_top} in {one['lambda_used'][lam_top]} of {MFR['n']} scenes, "
        f"{one_source_side(one)[1]} here: GOSPA {row(one, bench)['gospa']:.2f}° vs the beamscan's {ref2(one, 'ML (beamscan)'):.2f}°, its peak a "
        f"median {one['raw_vs_ml_median']:.1f}° off the beamscan's. {best_one} gives {row(one, best_one)['gospa']:.2f}°",
        f"Pairs, λ = {MFR['settings']['pair_lambda']:g}: the two peaks are pulled together, losing a median "
        f"{row(pr, bench)['sep_lost_median']:.1f}° (reuse ≥15°) and {row(mp, bench)['sep_lost_median']:.1f}° (multipath "
        f"≥15°) of their gap; {row(pr, bench)['md_pct']:.0f} % and {row(mp, bench)['md_pct']:.0f} % of sources missed",
        f"No λ fixes both: a larger λ fuses the pair ({lam_max}: {row(pr, lam_max)['md_pct']:.0f} % and "
        f"{row(mp, lam_max)['md_pct']:.0f} % missed). {p_half} removes most of the pull on reuse (median "
        f"{row(pr, p_half)['sep_lost_median']:.1f}°) and half on multipath ({row(mp, p_half)['sep_lost_median']:.1f}°), "
        f"yet scores {row(pr, p_half)['gospa']:.2f}° and {row(mp, p_half)['gospa']:.2f}°",
        f"From the same peaks the ML refine reaches {ref2(pr, 'MFOCUSS + ML refine'):.2f}° and "
        f"{ref2(mp, 'MFOCUSS + ML refine'):.2f}° (ML-2D {ref2(pr, ML_2D):.2f}°, {ref2(mp, ML_2D):.2f}°): MFOCUSS finds "
        "where to look; the likelihood fit gives the angles",
    ], size=13)


SLIDES = [s_title, s_task, s_bench, s_gen_fix,
          s_eq_refine, s_refine_ex1, s_refine_ex2, s_refine_ex3, s_refine_ex4, s_refine_ex5,
          s_hard_curves, s_hard_seed1, s_hard_seed2, s_hard_draws, s_hard_music, s_hard_cell, s_hard_after,
          s_eq_ml, s_eq_music_iaa, s_eq_mfocuss_du,
          s_mf_diagram, s_mf_input, s_mf_lambda, s_mf_start, s_mf_svd, s_mf_solve, s_mf_update, s_mf_stop, s_mf_peaks,
          s_mf_filters, s_mf_raw, s_mf_why, s_mf_variants,
          s_du_procedure, s_du_example, s_du_calc, s_du_why, s_t62_former, s_eq_nets,
          s_dfm_idea, s_dfm_diagram, s_dfm_tokens, s_dfm_embed, s_dfm_pos, s_dfm_attn, s_dfm_ffn, s_dfm_queries, s_dfm_dec,
          s_dfm_head, s_dfm_count, s_dfm_loss, s_eq_lite,
          s_lite_vs_dfm, s_compare, s_memory,
          *[f for c in C.COLS for f in (lambda c=c: s_perf(c), lambda c=c: s_perf_rms_md(c))],
          s_plot_scen, s_plot_cdf, s_plot_snr, s_plot_examples,
          s_ss_ml2d, s_ss_coherence, s_ss_coherence_after, s_ss_shift,
          s_ss_dfm_floor, *[lambda n=n: s_ss_dfm_ex(n) for n in range(len(DFF["examples"]))], s_ss_crlb,
          s_rank, s_top3, s_choice, s_final, s_final_rms_md, s_why, s_advantages,
          s_tasks_title, *[lambda k=k: s_tasks(k) for k in range(-(-len(TASK_ROWS) // TASKS_PER_SLIDE))],
          B.add_explorer_slide]                       # check any algorithm yourself: the DoA Explorer (12-10)


def main():
    B.prs = Presentation()
    B.prs.slide_width, B.prs.slide_height = Inches(B.SLIDE_W), Inches(B.SLIDE_H)
    for f in SLIDES:
        f()
        SLIDE_OF[f] = B.prs.slides[len(B.prs.slides) - 1]       # every slide function adds exactly one slide
    assert len(B.prs.slides) == len(SLIDES), "a slide function added more or fewer than one slide"
    for sh, f in LINKS:                                          # the diagram's blocks and the links back
        sh.click_action.target_slide = SLIDE_OF[f]
    n = len(B.prs.slides)
    for i, sl in enumerate(B.prs.slides, 1):
        if i > 1:
            col = pptx_runs.readable(sl, 12.75, 7.25, B.COL_SUB, B.COL_SUB_ON_DARK)   # light on dark dividers
            B._add_text(sl, 12.3, 7.1, 0.9, 0.3, f"{i} / {n}", size=FOOT_SIZE, color=col, align=PP_ALIGN.RIGHT)
    pptx_runs.run_level_fonts(B.prs)   # every viewer: paragraph defaults onto the runs
    B.prs.save(str(OUT))
    print(f"Wrote {OUT}\nSlides: {n}\nRank: " + ", ".join(f"{shown(m)} {mean_pair(m):.2f}°" for m in RANK))


if __name__ == "__main__":
    main()
