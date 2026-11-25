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
Numbers come from data/simulations/results, never typed. The ranking is computed here (the bench's paired bootstrap,
build_deck._pair_word); the build stops if its top 3 are not the three these slides describe.

    CUDA_VISIBLE_DEVICES=-1 python deck/top3_holdout.py     (the top 3 on fresh held-out scenes)
    python deck/build_impl_deck.py     -> G:/My Drive/DOA_AI/DOA_Algorithms_for_Implementation.pptx
"""
import sys, re, json, math, inspect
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
from pptx.util import Inches
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
import build_deck as B
import build_compact_deck as C
import doa_scenes as S
from src.methods_pack.hof_doa import HofDOA
from src.models_pack.du_hof_mfocuss import DUHofMFOCUSS
from src.models_pack.doa_former_lite import DoAFormerLite
from src.methods_pack.music import MUSIC

OUT = Path(r"G:/My Drive/DOA_AI/DOA_Algorithms_for_Implementation.pptx")
REPO = Path(r"C:/GitHub/DUNCS")
TOP_N = 3
RANK_SEEDS = 20                  # the ranking is re-drawn with bootstrap seeds 1..RANK_SEEDS: a rank that moves shows as a range
FOOT_SIZE = 10
HILITE = RGBColor(0xE2, 0xF1, 0xE7)   # the top 3's rows; the chosen algorithm's row or column
LITE, DFM, DU, BASE = "DoAFormer-Lite", "DoAFormer", C.DU, C.BASE
ML_BS, ML_2D = "ML (beamscan)", "ML-2D (joint)"
EXPECTED_TOP = [LITE, DU, DFM]   # the three these slides describe (since the MAP gate, 2026-11-23, DU ranks 2nd)
CHOSEN = LITE
FINAL = [CHOSEN, DU, BASE, ML_BS, ML_2D]   # the closing table: the best DoAFormer, DU-MFOCUSS, MFOCUSS and both MLs
SHOWN_STEP = 0.01                # the tables show GOSPA to 2 decimals [deg]
FINAL_ROW_H = 0.27               # the closing table's body rows [in]: its 18 rows fit above the note
KIND = {LITE: "network + likelihood", DFM: "network", DU: "unfolded MFOCUSS", "SubspaceNet-MUSIC": "network + MUSIC",
        "MFOCUSS": "classical", ML_2D: "classical, joint", "IAA": "classical",
        "MUSIC (classical)": "classical", ML_BS: "classical"}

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
_DF = torch.load(REPO / "data/weights/doaformer_150MHz_synth.pt", map_location="cpu")
DF_D, DF_ENC, DF_DEC = _DF["pos_embed"].shape[1], _layers(_DF, "encoder"), _layers(_DF, "decoder")
DF_PARAMS = sum(v.numel() for v in _DF.values() if v.dtype.is_floating_point)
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


def gospa_table():
    """Per-scene GOSPA of every deployed row in every cell, from the bench's stored estimates (as _pair_word reads them)."""
    tr = TR
    out = {}
    for s in C.SCEN:
        for c in C.COLS:
            ck = c.replace("→", "-to-")
            gt = tr[f"{s}__{ck}____az"]
            for m in C.DEPLOYED:
                out[s, c, m] = np.array([S.gospa_sets(e[np.isfinite(e)], t)
                                         for e, t in zip(tr[f"{s}__{ck}____est__{m}"], gt)])
    return out


def ranking(seed, G):
    """Every deployed row against every other in all 15 cells by the bench's paired bootstrap (build_deck._pair_word's
    rule, drawn with this seed): cells won and lost per row, head-to-head [beats, ties, trails] per ordered pair, and the
    order by won minus lost (equal: the lower mean pair GOSPA first)."""
    rows = C.DEPLOYED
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
RANK, WON, LOST, H2H = ranking(B._BOOT_SEED, G_SCENES)
for _a in EXPECTED_TOP:                     # the same verdicts as the bench's own _pair_word, on the rows the slides name
    for _b in C.DEPLOYED:
        if _a != _b:
            _w = [B._pair_word(s, c, _a, _b) for s in C.SCEN for c in C.COLS]
            assert H2H[_a, _b] == [_w.count("beats"), _w.count("ties with"), _w.count("trails")], (_a, _b)
ORDERS = [RANK] + [ranking(sd, G_SCENES)[0] for sd in range(B._BOOT_SEED + 1, B._BOOT_SEED + 1 + RANK_SEEDS)]
RANGE = {m: (min(o.index(m) for o in ORDERS) + 1, max(o.index(m) for o in ORDERS) + 1) for m in C.DEPLOYED}
TOP = RANK[:TOP_N]
assert TOP[0] == CHOSEN and set(TOP) == set(EXPECTED_TOP), f"the bench's top {TOP_N} is now {TOP}"
assert all(o[0] == CHOSEN and set(o[:TOP_N]) == set(EXPECTED_TOP) for o in ORDERS), \
    "the winner or the top-3 set depends on the bootstrap seed: revisit these slides"
rank_txt = lambda m: f"{RANGE[m][0]}" if RANGE[m][0] == RANGE[m][1] else f"{RANGE[m][0]}–{RANGE[m][1]}"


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
                ms=6, label="CRLB·√M: the bound on GOSPA's scale")
        ax.set_xticks(x, [C.SCEN_LAB[s].replace(" ", "\n", 1).replace("multipath", "multi-\npath") for s in C.SCEN],
                      fontsize=8)
        ax.set_title(col, fontsize=10.5)
        C.style_ax(ax)
    axes[0].set_ylabel("GOSPA [deg], lower is better", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.1))
    return C.save(fig, "impl_top3.png")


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
        f"{len(C.DEPLOYED)} algorithms: classical, unfolded and neural networks",
        "Every algorithm is told M",
        f"GOSPA: each angle error capped at {S.GOSPA_C_DEG:g}°; a missing angle costs {S.GOSPA_C_DEG / np.sqrt(2):.1f}°",
        "Pairs: GOSPA adds both sources' squared errors (per source: GOSPA/√2)",
        "Lower GOSPA is better",
        f"Per cell, a paired bootstrap ({B._BOOT:,} resamples): beats, ties or trails",
        f"Rank: cells won minus cells lost against the other {len(C.DEPLOYED) - 1}",
    ], size=15)


def s_rank():
    sl = C.slide(f"Ranking of the {len(C.DEPLOYED)} algorithms", "Results",
                 f"Head-to-head over the 15 cells; the top {TOP_N} are compared next")
    n_opp = len(C.DEPLOYED) - 1
    n_cmp = n_opp * len(C.SCEN) * len(C.COLS)
    rows = [["#", "Algorithm", "Kind", f"Won (of {n_cmp})", f"Lost (of {n_cmp})", "Pairs: mean GOSPA", "One source"]]
    for m in RANK:
        rows.append([rank_txt(m), shown(m), KIND[m], WON[m], LOST[m], f"{mean_pair(m):.2f}°", f"{mean_single(m):.2f}°"])
    t = C.table(sl, 0.5, 1.25, 12.3, rows, [0.5, 3.4, 2.6, 1.3, 1.3, 2.0, 1.2], size=14,
                head_fill=B.THEMES["Results"][0])
    for i in range(1, TOP_N + 1):
        for j in range(len(rows[0])):
            cell = t.cell(i, j)
            cell.fill.solid(); cell.fill.fore_color.rgb = HILITE
            cell.text_frame.paragraphs[0].font.bold = True
    third = RANK[TOP_N - 1]
    items = [f"Won / lost: cell verdicts against the {n_opp} others ({n_opp} × 15 = {n_cmp} per row)",
             "A tie: the bootstrap's 95 % interval spans zero",
             f"A range such as 2–3: the order changes with the bootstrap's random seed ({len(ORDERS)} seeds)",
             "Equal won − lost: the lower two-source mean ranks first",
             f"#1 and the top {TOP_N} are the same for every seed"]
    for m in RANK[TOP_N:]:
        if mean_pair(m) < mean_pair(third):
            items.append(f"{shown(m)}: lower pair mean than {shown(third)} ({mean_pair(m):.2f}° vs "
                         f"{mean_pair(third):.2f}°), but it loses {LOST[m]} cells to {LOST[third]} (bootstrap seed "
                         f"{B._BOOT_SEED})")
    C.pts(sl, 0.6, 4.6, 12.2, 2.4, items, size=14)


def s_top3():
    sl = C.slide(f"The top {TOP_N}: how each works", "SubspaceNet", "All three are told M; two of them are neural networks")
    a = acc("SubspaceNet")
    rows = [(LITE, ["x → 13 tokens", f"transformer\n{N_ENC} + {N_DEC} layers, d = {D}", "per source:\nangle μ, spread σ",
                    "MAP search:\nlikelihood + prior", "M angles"],
             f"{N_LEARNED:,} weights\n({kb(N_LEARNED):.0f} kB)\nnetwork + search"),
            (DFM, ["x → 13 tokens", f"transformer\n{DF_ENC} + {DF_DEC} layers, d = {DF_D}", "per source:\nan angle",
                   "M angles"],
             f"{DF_PARAMS:,} weights\n({kb(DF_PARAMS) / 1e3:.1f} MB)\nnetwork only"),
            (DU, ["x", f"MFOCUSS, up to {K_DU}\niterations; learned\nfactors on λ, p", "ML refinement\nto exactly M angles",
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
    b1, t1, _ = H2H[(CHOSEN, DFM)]
    b2, t2, _ = H2H[(CHOSEN, DU)]
    h1, h2 = hold_count(CHOSEN, DFM, "beats"), hold_count(CHOSEN, DU, "beats")
    ht1, ht2 = hold_count(CHOSEN, DFM, "ties"), hold_count(CHOSEN, DU, "ties")
    h_trail = hold_count(CHOSEN, DFM, "trails") + hold_count(CHOSEN, DU, "trails")
    C.pts(sl, 9.2, 2.1, 3.95, 4.95, [
        f"Beats {shown(DFM)} in {b1} of 15 cells, ties {t1} (held-out: {h1}, ties {ht1})",
        f"Beats {shown(DU)} in {b2}, ties {t2} (held-out: {h2}, ties {ht2})",
        ("Trails no algorithm in any bench cell" if LOST[CHOSEN] == 0 else f"Trails in {LOST[CHOSEN]} cell comparisons")
        + ("; neither of the two held-out" if not h_trail else ""),
        f"Pairs: {mean_pair(CHOSEN):.2f}° vs {mean_pair(DFM):.2f}° and {mean_pair(DU):.2f}°",
        f"One source: {mean_single(CHOSEN):.2f}°, {mean_single(DFM):.2f}°, {mean_single(DU):.2f}°",
        f"{DF_PARAMS / N_LEARNED:.0f}× fewer weights than {shown(DFM)}",
        f"Below the bound in {below_txt(CHOSEN)} pair cells. The bound assumes unbiased, uncapped errors; "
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


def s_perf(col):
    sl = C.slide(f"All {len(C.DEPLOYED)} algorithms, every scenario: {col}", "Results",
                 f"GOSPA [deg], {C.META['N']} scenes per scenario; lower is better; bold = lowest in its column")
    rows = [["Algorithm"] + [C.SCEN_LAB[s] for s in C.SCEN]]
    rows += [[shown(m)] + [f"{C.g4(s, col, m):.2f}" for s in C.SCEN] for m in RANK]
    rows.append(["CRLB·√M (bound)"] + [f"{bound(s, col):.2f}" for s in C.SCEN])
    t = C.table(sl, 0.5, 1.25, 12.3, rows, [3.8] + [8.5 / len(C.SCEN)] * len(C.SCEN), size=14,
                head_fill=B.THEMES["Results"][0])
    for j, s in enumerate(C.SCEN, 1):                       # bold the lowest of each column
        r2 = [round(C.g4(s, col, m), 2) for m in RANK]
        for i, v in enumerate(r2, 1):
            t.cell(i, j).text_frame.paragraphs[0].font.bold = v == min(r2)
    for j in range(len(rows[0])):
        cell = t.cell(RANK.index(CHOSEN) + 1, j)
        cell.fill.solid(); cell.fill.fore_color.rgb = HILITE
        p = t.cell(len(rows) - 1, j).text_frame.paragraphs[0]
        p.font.italic = True; p.font.color.rgb = B.COL_SUB
    one = {m: C.g4("single", col, m) for m in RANK}
    worst = max(one, key=one.get)
    n_low = sum(round(C.g4(s, col, CHOSEN), 2) == min(round(C.g4(s, col, m), 2) for m in RANK) for s in C.PAIRS)
    fa = [few_angles(ML_BS, s, col) for s in C.PAIRS]
    C.pts(sl, 0.6, 4.95, 12.2, 1.75, [
        f"{col}: {COL_TXT[col]}; the classical rows are not trained",
        f"{shown(CHOSEN)}: lowest in " + (f"all {n_low}" if n_low == len(C.PAIRS) else f"{n_low} of {len(C.PAIRS)}")
        + " two-source scenarios",
        f"One source: {span([v for m, v in one.items() if m != worst])} for all but {shown(worst)} ({one[worst]:.2f}°)",
        f"{shown(ML_BS)}: {span([C.g4(s, col, ML_BS) for s in C.PAIRS])} on two sources; fewer than 2 angles in "
        f"{min(fa)}–{max(fa)} of {C.META['N']} scenes",
    ], size=14)
    C.label(sl, 0.5, 6.7, 11.6, 0.35, "CRLB·√M: the Cramér–Rao bound for unbiased estimators, on GOSPA's scale "
            "(M sources)", size=11, align=PP_ALIGN.LEFT)


def s_final():
    sl = C.slide(f"{shown(CHOSEN)} against DU-MFOCUSS, MFOCUSS and ML", "Results",
                 f"GOSPA [deg] in every cell; bold = lowest of the {len(FINAL)}; lower is better")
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
    t = C.table(sl, 0.5, 1.2, 12.3, rows, [1.75, 1.45] + [1.6] * len(FINAL) + [1.1], size=12,
                head_fill=B.THEMES["Results"][0])
    for i in range(1, len(rows)):
        t.rows[i].height = Inches(FINAL_ROW_H)
        bold_lowest(t, i, 2, vals[i - 1])
        cell = t.cell(i, 2 + FINAL.index(CHOSEN))
        cell.fill.solid(); cell.fill.fore_color.rgb = HILITE
    for k in range(len(C.SCEN)):                             # one scenario label per block of columns
        r = 1 + k * len(C.COLS)
        t.cell(r, 0).merge(t.cell(r + len(C.COLS) - 1, 0))
        t.cell(r, 0).vertical_anchor = MSO_ANCHOR.MIDDLE
    for r in (len(rows) - 2, len(rows) - 1):
        t.cell(r, 0).merge(t.cell(r, 1))
        t.cell(r, 0).text_frame.paragraphs[0].font.bold = True
    b1, t1, _ = H2H[CHOSEN, DFM]
    C.label(sl, 0.5, 6.45, 11.6, 0.6, f"{shown(CHOSEN)}: the better DoAFormer (beats {shown(DFM)} in {b1} of 15 cells, "
            f"ties {t1}).\nML: Hof's beamscan ML, and the joint search over both angles (ML-2D).", size=12,
            align=PP_ALIGN.LEFT)


def s_why():
    sl = C.slide(f"Why {shown(CHOSEN)}: against each of the other {len(C.DEPLOYED) - 1}", "Final",
                 f"Verdicts over the 15 cells by the paired bootstrap; its own two-source mean: "
                 f"{mean_pair(CHOSEN):.2f}°")
    refined = [m for m in C.DEPLOYED if m in C.META["count_refined"] and m != DU]
    near = lambda m: max(abs(C.g4(s, c, m) - C.g4(s, c, ML_2D)) for s, c in PAIR_CELLS)
    fa = [few_angles(ML_BS, s, c) for s, c in PAIR_CELLS]
    why = {DFM: f"Angles from the network alone, no likelihood check; {DF_PARAMS / N_LEARNED:.0f}× the weights",
           DU: f"{DU_PARAMS} learned numbers tune MFOCUSS; no learned prior on the angles",
           "SubspaceNet-MUSIC": "A network rebuilds the covariance; MUSIC picks the peaks; no likelihood check",
           ML_2D: f"The same fit, but no prior and a global search; below the bound in {below_txt(ML_2D)} cells",
           ML_BS: f"A 1-D beam scan: fewer than 2 angles in {min(fa)}–{max(fa)} of {C.META['N']} two-source scenes",
           **{m: f"Its peaks seed an ML refine; it ends within {near(m):.2f}° of ML-2D's GOSPA" for m in refined}}
    others = [m for m in RANK if m != CHOSEN]
    rows = [["Against", "Chosen beats / ties / trails", "Its two-source mean", "Why the chosen does better"]]
    rows += [[shown(m), " / ".join(map(str, H2H[CHOSEN, m])), f"{mean_pair(m):.2f}°", why[m]] for m in others]
    C.table(sl, 0.4, 1.25, 12.5, rows, [2.9, 1.75, 1.45, 6.4], size=13, head_fill=B.THEMES["Final"][0])
    n_ties = sum(H2H[CHOSEN, m][1] for m in others)
    n_one = sum(B._pair_word("single", c, CHOSEN, m) == "ties with" for c in C.COLS for m in others)
    C.pts(sl, 0.6, 4.45, 12.2, 1.9, [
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
    n_low = sum(round(C.g4(s, c, CHOSEN), 2) == min(round(C.g4(s, c, m), 2) for m in C.DEPLOYED) for s, c in PAIR_CELLS)
    classical = [m for m in C.DEPLOYED if KIND[m].startswith("classical")]
    one_ties = all(B._pair_word("single", c, CHOSEN, m) == "ties with" for c in C.COLS for m in classical)
    multi = [s for s in C.PAIRS if s.startswith("multipath")]
    mp = lambda m: np.mean([C.g4(s, c, m) for s in multi for c in C.COLS])
    h1, h2 = hold_count(CHOSEN, DFM, "beats"), hold_count(CHOSEN, DU, "beats")
    h_trail = hold_count(CHOSEN, DFM, "trails") + hold_count(CHOSEN, DU, "trails")
    cpu = COST["cpu"]["ms_batch1"]
    B._add_text(sl, 0.5, 2.85, 7.6, 0.4, "Advantages", size=17, bold=True, color=B.COL_OK)
    C.pts(sl, 0.5, 3.3, 7.6, 3.7, [
        f"Lowest GOSPA in {n_low} of {len(PAIR_CELLS)} two-source cells, among all {len(C.DEPLOYED)}",
        f"Trails none of the other {len(C.DEPLOYED) - 1} in any of the 15 cells" if LOST[CHOSEN] == 0
        else f"Trails in {LOST[CHOSEN]} cell comparisons",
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
        f"Below the bound in {below_txt(CHOSEN)} two-source cells: the bound assumes unbiased, uncapped errors",
        f"CPU, one thread, per scene: {cpu[CHOSEN]['single']:.1f} / {cpu[CHOSEN]['reuse15']:.1f} ms "
        f"(one / two sources); {shown(DFM)} {cpu[DFM]['single']:.1f} / {cpu[DFM]['reuse15']:.1f} ms",
        "M must be given, as for every algorithm here",
    ], size=14)


# ---------------------------------------------------------------- part 1b: each algorithm's equations
HOF_D = {k: p.default for k, p in inspect.signature(HofDOA.__init__).parameters.items() if p.default is not p.empty}
DUH_D = {k: p.default for k, p in inspect.signature(DUHofMFOCUSS.__init__).parameters.items() if p.default is not p.empty}
LD = {k: p.default for k, p in inspect.signature(DoAFormerLite.__init__).parameters.items() if p.default is not p.empty}
READOUT = {d: {k: float(torch.load(REPO / f"data/weights/doaformerlite_150MHz_{d}.pt", map_location="cpu")[k])
               for k in ("map_beta_single", "map_beta_pair_inc", "map_beta_pair_coh", "map_kappa")}
           for d in SET_NAME}
TAU = int(re.search(r"^\s*tau:\s*(\d+)", _CFG, re.M).group(1))            # SubspaceNet's autocorrelation lags
AP_SWEEPS = int(re.search(r"^AP_MAX_ITER\s*=\s*(\d+)", _E_SRC, re.M).group(1))
EDGE_DEG = C.META["refine_drop_edge"]["cone_edge_deg"]   # the refinement drops pair angles on this edge
AP_TOL = float(re.search(r"^AP_TOL_DEG\s*=\s*([\d.]+)", _E_SRC, re.M).group(1))
MIN_SEP = C.META["ml_min_peak_sep_deg"]
GRID_STEP = C.META["ml_grid_step_deg"]
DEP = C.META["du_deploy"]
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
        f"In sweep {after} the dip is gone: angle {k} climbs {sw[after]['moved']:.1f}° in one update",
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
        f"GOSPA {r['gospa_music']:.2f} → {r['gospa_refined']:.2f}°: MUSIC's missed source had cost "
        f"c²/2 = {r['miss_cost_deg2']:g} deg²",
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
HS = C.J("ml_refine_hard_seed.json")
HS_FIG = [REPO / f"data/simulations/Plots/impl/ml_refine_hard_seed_{n}.png" for n in (1, 2)]
HS_N = 2                                        # its slides


def hs_title(n, what):
    return f"A seed every method misses ({n}/{HS_N}): {what}"


def hs_subtitle(h):
    return (f"{C.SCEN_LAB[h['scenario']]}, {h['column']}, seed {h['seed']}, picked in the GUI. {h['n_elements']} "
            f"elements, {h['snapshots']} snapshots, {h['snr_db']:.1f} dB. Truths {deg_list(h['truth'])}.")


def s_hard_seed1():
    h, rw = HS, HS["rows"]
    sl = C.slide(hs_title(1, "what each row did"), EQ_THEME, hs_subtitle(h))
    pic_box(sl, HS_FIG[0], 0.3, 1.15, 8.1, 6.05)
    mf, mu, lt = rw[C.shown("MFOCUSS")], rw[C.shown("MUSIC (classical)")], rw[C.shown("DoAFormer-Lite")]
    near = {C.shown(m): max(abs(a - b) for a, b in zip(sorted(rw[C.shown(m)]["est"]), h["ml2d"]))
            for m in ("DU-MFOCUSS", "DoAFormer-Lite")}
    worst = min(max(r["errs"]) for r in rw.values())
    k = max((j for j, p in enumerate(mf["peaks"]) if p is not None), key=lambda j: abs(mf["peaks"][j] - mf["est"][j]))
    C.pts(sl, 8.6, 1.25, 4.45, 5.9, [
        "Moved, |est − peak|: how far a row's estimate lies from the peak it read",
        "A plain spectral row reads its estimate off a peak: 0",
        "A refined row: how far the refinement moved it",
        f"MFOCUSS + ML refine moved {mf['moved']:.1f}°: {mf['peaks'][k]:.1f}° → {mf['est'][k]:.1f}°",
        f"MUSIC and IAA read one peak each. The refinement adds the second angle by projection",
        f"All three ML-refined rows end at ML-2D's pick, {deg_list(h['ml2d'])}",
        f"DU + prior refine and DoAFormer-Lite land within {max(near.values()):.1f}° of it",
        f"Lite's {lt['moved']:.2f} is its gap to its likelihood's peak, not a move",       # its likelihood: on the ML grid
        f"Its MAP step moves the network's own estimate only {h['lite']['map_move']:.2f}°",
        f"Every row misses a truth by {math.floor(worst * 10) / 10:.1f}° or more",      # rounded down: still true
    ], size=12.5)
    assert mu["added"] == 1 and rw[C.shown("IAA")]["added"] == 1, "the 'one peak each' bullet no longer holds"


def s_hard_seed2():
    h = HS
    sl = C.slide(hs_title(2, "why"), EQ_THEME, "The data favour a wrong pair; the paths are nearly coherent")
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
        "So the sample covariance holds nearly one signal, and MUSIC reads one peak",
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
                 "Hof's re-weighted sparse recovery; DU's learned factors on its λ and p, and its prior search")
    y = eq_block(sl, 1.2, shown(BASE),
                 [r"\tilde{A}=A\,\Gamma^{1/2}=U\,\mathrm{diag}(\sigma)\,V^{H},\quad "
                  r"\mu=\Gamma^{1/2}V\,\mathrm{diag}\left(\frac{\sigma_i^{1/2}}{\sigma_i+\sqrt{\lambda}}\right)U^{H}X",
                  r"\gamma_i\leftarrow\left(\frac{1}{T}\|\mu_i\|^{2}\right)^{1-p/2},\quad \Gamma=\mathrm{diag}(\gamma)"],
                 [f"Up to {HOF_D['max_iters']} iterations; γ starts from the beamscan",
                  f"X scaled to RMS {HOF_D['nf_rms']:g}; μ rescaled so ‖Aμ‖_F = ‖X‖_F; atoms with γ ≤ "
                  f"{HOF_D['prune_gamma_th_db']:g} dB pruned",
                  f"λ: Hof's Lambda stage (one source), {PAIR_LAMBDA:g} (pairs); p = {HOF_D['p_init']:g}",
                  "M largest peaks of ‖μᵢ‖²; then the ML refinement"])
    y = eq_block(sl, y + 0.12, shown(DU),
                 [r"\lambda_k=\lambda\,e^{\sum_{j}\theta_{\lambda j}\cos(\pi jk/(K-1))},\quad "
                  r"p_k=\min\left(p\,e^{\sum_{j}\theta_{pj}\cos(\pi jk/(K-1))},\,1\right)"],
                 [f"K = {K_DU} unrolled iterations; j = 0 … {DUH_D['n_basis'] - 1}",
                  f"θ: {DU_PARAMS // len(DUHofMFOCUSS.REGIMES)} numbers per regime (one source, pairs), {DU_PARAMS} in all",
                  "θ = 0 is MFOCUSS itself"])
    eq_block(sl, y + 0.12, "DU's last step: a MAP search near its own angles (pairs)",
             [r"\hat{\theta}=\arg\min_{\theta}\ w\,NT\,\ln\mathrm{tr}[P^{\perp}(\theta)\hat{R}]+\sum_{m}(\theta_m-\theta_m^{DU})^{2}",
              r"w=\exp\left((1-\rho)\ln w_{inc}+\rho\ln w_{coh}\right)\cdot\left(k_{e}\ \mathrm{if}\ \lambda_{M+1}>g\,"
              r"\overline{\lambda}_{>M+1}\right)"],
             [f"θ: pairs within ±{DEP['win_deg']:g}° of DU's angles, DU's own pair, or its ML refinement",
              f"w_inc = {DEP['w_inc']:,.0f} deg², w_coh = {DEP['w_coh']:g} deg²; ρ at the refined angles",
              "Coherent-looking pair: a move must buy a large fit gain",
              (f"Echoes (R̂'s eigenvalue {'M+1'} over the mean of the rest > g = {DEP['echo_gap']:g}): "
               f"w × k_e = {DEP['echo_w']:.3f}" if "echo_gap" in DEP else ""),
              "One source: the ML refinement"])


def s_eq_nets():
    sl = C.slide("SubspaceNet-MUSIC and DoAFormer", EQ_THEME, "Two neural networks: one rebuilds the covariance, one outputs the angles")
    y = eq_block(sl, 1.2, "SubspaceNet-MUSIC",
                 [r"\hat{R}_{\tau}=\frac{1}{T-\tau-1}\sum_{t}(x_t-\bar{x})(x_{t+\tau}-\bar{x})^{H},\quad \tau=0\ldots" + str(TAU - 1),
                  r"\tilde{R}=\frac{\hat{R}}{\mathrm{tr}\,\hat{R}}+w_r\,\frac{K^{H}K+I}{\mathrm{tr}(K^{H}K+I)},\quad "
                  r"K=\frac{f_{\phi}(\hat{R}_0\ldots\hat{R}_{" + str(TAU - 1) + r"})}{\|f_{\phi}(\cdot)\|_2}"],
                 [f"f_φ: a CNN on the {TAU} lag covariances [Re | Im]; ‖·‖₂ its largest singular value",
                  f"w_r learned: {SSN_WR['synth']:.2f} (synthetic), {SSN_WR['datasim']:.2f} (DataSim)",
                  f"MUSIC on R̃: the M largest peaks, ≥ {SSN_SEP:g}° apart; no ML refinement",
                  f"{COST['params']['SubspaceNet-MUSIC']:,} weights ({head_n(_SSN['synth']):,} in an unused count head)"])
    eq_block(sl, y + 0.2, shown(DFM),
             [r"e=\mathrm{Enc}(\mathrm{LN}(XW_{in}+b)+P),\quad q=\mathrm{Dec}(Q_{1:M},e),\quad "
              r"\hat{\theta}_m=" + f"{DOA_HI:g}" + r"^{\circ}\tanh(w^{T}q_m+b)"],
             [f"Tokens: R̂'s rows and the snapshots, [Re | Im]",
              f"Transformer: {DF_ENC} + {DF_DEC} layers, d = {DF_D}; {DF_PARAMS:,} weights ({head_n(_DF)} unused)",
              "The angles come straight from the network"])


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
              f"Pairs: ±{LD['map_win_deg']:g}° around μ (DataSim: also within {READOUT['datasim']['map_kappa']:g}σ), "
              f"≥ {LD['map_min_gap_deg']:g}° apart",
              f"σ ≥ {LD['map_step_deg']:g}°; a parabola refines the grid pick by at most one step",
              f"β₁, β_inc, β_coh: {', '.join(f'{v:g}' for v in list(READOUT['synth'].values())[:3])} (synthetic), "
              f"{', '.join(f'{v:g}' for v in list(READOUT['datasim'].values())[:3])} (DataSim)"])


LAST_STEP = {ML_BS: "peaks of the beamscan", ML_2D: "joint search, both angles", "MUSIC (classical)": "ML refinement",
             BASE: "ML refinement", "IAA": "ML refinement", "SubspaceNet-MUSIC": "MUSIC peaks",
             DFM: "the network's angles", LITE: "MAP search, network prior", DU: "MAP search, prior on DU's angles"}


def s_compare():
    sl = C.slide(f"All {len(C.DEPLOYED)} algorithms side by side", "Results",
                 "What each learns and how it ends; GOSPA means over the 12 two-source and 3 one-source cells")
    learned = {LITE: f"{N_LEARNED:,} weights", DFM: f"{DF_PARAMS:,} weights", DU: f"{DU_PARAMS} numbers",
               "SubspaceNet-MUSIC": f"{COST['params']['SubspaceNet-MUSIC']:,} weights"}
    rows = [["#", "Algorithm", "Kind", "Learned", "Last step", "Two sources", "One source"]]
    rows += [[rank_txt(m), shown(m), KIND[m], learned.get(m, "nothing"), LAST_STEP[m], f"{mean_pair(m):.2f}°",
              f"{mean_single(m):.2f}°"] for m in RANK]
    t = C.table(sl, 0.4, 1.25, 12.5, rows, [0.6, 3.1, 2.3, 1.7, 2.6, 1.15, 1.05], size=13,
                head_fill=B.THEMES["Results"][0])
    for j in range(len(rows[0])):
        cell = t.cell(RANK.index(CHOSEN) + 1, j)
        cell.fill.solid(); cell.fill.fore_color.rgb = HILITE
    C.pts(sl, 0.6, 5.2, 12.2, 1.8, [
        "Every algorithm is told the source count M",
        "The classical rows learn nothing; their columns differ only in the test scenes",
        f"Rank: cells won minus lost against the other {len(C.DEPLOYED) - 1} (slide {SLIDES.index(s_rank) + 1})",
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
                label="CRLB·√M (bound)")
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
    sl = C.slide(f"All {len(C.DEPLOYED)} algorithms: GOSPA in every scenario", "Results",
                 f"{C.META['N']} scenes per point; lower is better; dashed: the bound for unbiased estimators")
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


SLIDES = [s_title, s_task, s_bench,
          s_eq_refine, s_refine_ex1, s_refine_ex2, s_refine_ex3, s_refine_ex4, s_refine_ex5, s_hard_seed1, s_hard_seed2,
          s_eq_ml, s_eq_music_iaa, s_eq_mfocuss_du, s_eq_nets, s_eq_lite, s_compare,
          *[lambda c=c: s_perf(c) for c in C.COLS], s_plot_scen, s_plot_cdf, s_plot_snr, s_plot_examples,
          s_rank, s_top3, s_choice, s_final, s_why, s_advantages]


def main():
    B.prs = Presentation()
    B.prs.slide_width, B.prs.slide_height = Inches(B.SLIDE_W), Inches(B.SLIDE_H)
    for f in SLIDES:
        f()
    n = len(B.prs.slides)
    for i, sl in enumerate(B.prs.slides, 1):
        if i > 1:
            B._add_text(sl, 12.3, 7.1, 0.9, 0.3, f"{i} / {n}", size=FOOT_SIZE, color=B.COL_SUB, align=PP_ALIGN.RIGHT)
    B.prs.save(str(OUT))
    print(f"Wrote {OUT}\nSlides: {n}\nRank: " + ", ".join(f"{shown(m)} {WON[m]}/{LOST[m]}" for m in RANK))


if __name__ == "__main__":
    main()
