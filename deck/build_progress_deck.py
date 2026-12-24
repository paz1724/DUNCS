"""The progress deck (2026-12-17): one dated batch of slides per major progress.

The user (2026-12-17): "summarize in a progress presentation the bottom line, the considerations that led you to the
bottom line, performance comparison tables and the date of today. And from now on each major progress you will wrap up
in a batch of slides in this presentation. Make it easy and clear to follow."

Layout:
  * front, always current: the title (the newest batch's date), how to read (the batch list), the newest bottom line;
  * then every batch in date order: a divider, its bottom line (the newest batch's is the front one), its
    considerations, its tables, its open items.
Each batch's numbers are computed once, from the code that makes the other decks' numbers, and frozen in
data/simulations/results/progress/<date>.json: a later retrain never changes an old batch. Its slides read only that
file. To add a batch: write data_<date>() (the numbers), bottom_<date>() and oneline_<date>() (the bottom line) and its
slide functions, append it to BATCHES; never edit an older batch.

    python deck/build_progress_deck.py     -> G:/My Drive/DOA_AI/DOA_AI_Progress.pptx
"""
import sys, json, re, subprocess, datetime
from pathlib import Path
REPO = Path(r"C:/GitHub/DUNCS")
for p in (str(REPO), str(REPO / "deck")):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
import build_deck as B
import pptx_runs
import build_compact_deck as C

OUT = Path(r"G:/My Drive/DOA_AI/DOA_AI_Progress.pptx")
RES = REPO / "data/simulations/results"
SNAP = RES / "progress"                       # one frozen file of numbers per batch
FIGD = REPO / "data/simulations/Plots/progress"
FOOT_SIZE = 10
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
# The three parts of a batch, each in its own colour (the title bar and the How-to-read key)
PART = {"bottom": ("Bottom line", "Final", "what we conclude"),
        "consider": ("Considerations", "Overview", "why we concluded it"),
        "tables": ("Tables", "Results", "the numbers behind it")}
# Every table's numbers on Excel's three-colour scale (as the implementation deck): best green, median yellow, worst red
HEAT_GOOD, HEAT_MID, HEAT_BAD = (0x63, 0xBE, 0x7B), (0xFF, 0xEB, 0x84), (0xF8, 0x69, 0x6B)
pretty = lambda iso: datetime.date.fromisoformat(iso).strftime("%-d %B %Y" if sys.platform != "win32" else "%#d %B %Y")
short = lambda iso: datetime.date.fromisoformat(iso).strftime("%-d %b %Y" if sys.platform != "win32" else "%#d %b %Y")


# ---------------------------------------------------------------- drawing helpers (fixed sizes: never shrink)
def bl(sl, x, y, w, h, items, size=16, gap=6, color=None):
    """Bullets; an item is a string or (bold head, text)."""
    tf = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    for k, it in enumerate(items):
        head, txt = it if isinstance(it, tuple) else (None, it)
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        for t, bold in (("•  " + (head + " " if head else ""), True), (txt, False)):
            r = p.add_run(); r.text = t
            r.font.size, r.font.bold = Pt(size), bold
            r.font.color.rgb = color or B.COL_TEXT


def heat(t, cells, vals, low_good=True, digits=2):
    """Fill the table cells [(row, col)] by their values as shown: the best green, the median yellow, the worst red."""
    v = np.round(np.asarray(vals, float), digits) * (1 if low_good else -1)
    lo, mid, hi = float(v.min()), float(np.median(v)), float(v.max())
    for (i, j), x in zip(cells, v):
        if hi <= lo:
            rgb = HEAT_GOOD
        elif x <= mid:
            f = (x - lo) / (mid - lo) if mid > lo else 0.0
            rgb = tuple(round(a + (b - a) * f) for a, b in zip(HEAT_GOOD, HEAT_MID))
        else:
            f = (x - mid) / (hi - mid) if hi > mid else 1.0
            rgb = tuple(round(a + (b - a) * f) for a, b in zip(HEAT_MID, HEAT_BAD))
        c = t.cell(i, j); c.fill.solid(); c.fill.fore_color.rgb = RGBColor(*rgb)


def bold_lowest(t, i, j0, vals):
    r2 = [round(v, 2) for v in vals]
    for j, v in enumerate(r2):
        t.cell(i, j0 + j).text_frame.paragraphs[0].font.bold = v == min(r2)


def center(t, cols, rows):
    for i in rows:
        for j in cols:
            t.cell(i, j).text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER


def part_slide(b, part, title, k=None, n=None):
    name, theme, _ = PART[part]
    sub = f"{short(b['date'])}  ·  {name}" + (f" {k} of {n}" if k else "")
    return C.slide(title, theme, sub)


def tile(sl, x, y, w, h, big, small, col):
    B._add_card(sl, x, y, w, h, fill=B.COL_CARD_BG, line=col)
    B._add_text(sl, x, y + 0.1, w, h * 0.55, big, size=36, bold=True, color=col, align=PP_ALIGN.CENTER,
                anchor=MSO_ANCHOR.MIDDLE)
    B._add_text(sl, x + 0.1, y + h * 0.58, w - 0.2, h * 0.38, small, size=14, color=B.COL_TEXT,
                align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.TOP)


def git_head():
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()


# ================================================================ batch 1: 17 Dec 2026, where we stand
def data_1217():
    """The numbers, from the code that makes them for the implementation and Swin/Caps decks."""
    import build_swincaps_deck as SC          # imports build_impl_deck: the bench ranking, its rows and cells
    I = SC.I
    S = I.S
    sh = C.shown
    rows = list(I.RANK_WL)
    cls = [m for m in rows if "classical" in I.KIND[m]]
    best_cls = min(cls, key=I.mean_pair)
    ms = I.COST["cpu"]["ms_batch1"]
    chk = json.loads((RES / "explorer_check.json").read_text(encoding="utf-8"))
    cand = json.loads((REPO / "data/simulations/explorer/candidates.json").read_text(encoding="utf-8"))
    pair_dev = lambda m: float(np.mean([SC.pcell("dev", m, s, c) for s, c in SC.PAIR_CELLS]))
    lite_dfm = I.H2H[I.CHOSEN, I.DFM]
    single_bound = float(np.mean([I.bound("single", c) for c in C.COLS]))
    return dict(
        date="2026-12-17", commit=git_head(),
        setup=dict(n_el=I.N_EL, t_snap=I.T_SNAP, n_scenes=len(I.G_SCENES[C.SCEN[0], C.COLS[0], rows[0]]),
                   scen=[C.SCEN_LAB[s] for s in C.SCEN], cols=list(C.COLS), col_txt=[I.COL_TXT[c] for c in C.COLS],
                   gaps=[g for g in I.GAPS], boot=B._BOOT, ci=list(B._BOOT_CI), seeds=len(I.ORDERS),
                   gospa_c=S.GOSPA_C_DEG, top3_stable=all(I.RANGE[m][1] <= I.TOP_N for m in I.TOP)),
        rank=[dict(name=sh(m), kind=I.KIND[m], won=I.WON[m], lost=I.LOST[m], lo=I.RANGE[m][0], hi=I.RANGE[m][1],
                   pair=I.mean_pair(m), single=I.mean_single(m), weights=SC.WEIGHTS.get(m),
                   chosen=m == I.CHOSEN, baseline=m == I.RAW_MF) for m in rows],
        n_cmp=(len(rows) - 1) * len(C.SCEN) * len(C.COLS),
        lite=dict(name=sh(I.CHOSEN), weights=I.N_LEARNED, kb=I.kb(I.N_LEARNED), ms_pair=ms[I.CHOSEN]["reuse15"],
                  ms_single=ms[I.CHOSEN]["single"], pair=I.mean_pair(I.CHOSEN), single=I.mean_single(I.CHOSEN)),
        dfm=dict(name=sh(I.DFM), weights=I.DF_PARAMS, kb=I.kb(I.DF_PARAMS), ms_pair=ms[I.DFM]["reuse15"],
                 ms_single=ms[I.DFM]["single"], pair=I.mean_pair(I.DFM), single=I.mean_single(I.DFM),
                 won=I.WON[I.DFM], lost=I.LOST[I.DFM]),
        lite_vs_dfm=dict(beats=lite_dfm[0], ties=lite_dfm[1], trails=lite_dfm[2]),
        cost_note=dict(device=I.COST["cpu"]["device"], column=I.COST["meta"]["column"]),
        best_classical=dict(name=sh(best_cls), pair=I.mean_pair(best_cls), single=I.mean_single(best_cls)),
        single_bound=single_bound,
        cells=dict(algs=[sh(m) for m in I.FINAL], chosen=sh(I.CHOSEN),
                   rows=[[C.SCEN_LAB[s], c, [C.g4(s, c, m) for m in I.FINAL], float(I.bound(s, c))]
                         for s in C.SCEN for c in C.COLS],
                   mean_pair=[I.mean_pair(m) for m in I.FINAL],
                   mean_pair_bound=float(np.mean([I.bound(s, c) for s in C.PAIRS for c in C.COLS])),
                   mean_single=[I.mean_single(m) for m in I.FINAL], mean_single_bound=single_bound),
        pilots=dict(
            mem_cap=SC.MEM_CAP, n_pair_cells=len(SC.PAIR_CELLS),
            designs=[dict(short=SC.SHORT[m], name=SC.PKEY[m], dev=SC.GO[m]["dev"], held=SC.GO[m]["held"],
                          bench=SC.pcount("bench", m, I.LITE, SC.PAIR_CELLS), mem=SC.GO[m]["mem"],
                          go=bool(SC.GO[m]["go"]), weights=SC.WEIGHTS[m], pair_dev=pair_dev(m))
                     for m in SC.BENCH_DESIGNS],
            lite_pair_dev=pair_dev(I.LITE),
            bench=dict(cols=[sh(I.CHOSEN), sh(I.DFM)] + [SC.SHORT[m] for m in SC.BENCH_DESIGNS],
                       scen=[C.SCEN_LAB[s] for s in C.SCEN],
                       vals=[[float(np.mean([SC.g_cell(m, s, c) for c in C.COLS]))
                              for m in (I.CHOSEN, I.DFM) + tuple(SC.BENCH_DESIGNS)] for s in C.SCEN],
                       pair=[SC.pair_all(m) for m in (I.CHOSEN, I.DFM) + tuple(SC.BENCH_DESIGNS)])),
        explorer=dict(n_algs=len(cand["algs"]), parity=chk["parity"]["verdict"], parity_algs=chk["parity"]["algorithms"],
                      selftest=f"{chk['selftest']['passed']} of {chk['selftest']['checks']}",
                      selftest_ok=chk["selftest"]["verdict"] == "PASS",
                      reference=chk["reference"]["verdict"],
                      rounds=[(r["judge"], r["verdict"]) for r in chk["gui_check"]["rounds"]]),
    )


def _swin_gap(d):
    """Share of DoA-Swin's dev gap to Lite that Swin C closes (mean dev pair GOSPA)."""
    p = {x["short"]: x["pair_dev"] for x in d["pilots"]["designs"]}
    return (p["Swin"] - p["Swin C"]) / (p["Swin"] - d["pilots"]["lite_pair_dev"])


def bottom_1217(d):
    L, F, v = d["lite"], d["dfm"], d["lite_vs_dfm"]
    nc = len(d["setup"]["scen"]) * len(d["setup"]["cols"])
    caps = next(x for x in d["pilots"]["designs"] if x["short"] == "Caps")
    others = [x for x in d["pilots"]["designs"] if x["short"] != "Caps"]
    assert all(x[st]["trails"] > caps[st]["trails"] for x in others for st in ("dev", "held")), "Caps is not the closest"
    ex = d["explorer"]
    one = [r["single"] for r in d["rank"] if not r["baseline"]]           # the baseline (Hof raw) is not deployed
    gui = [r[1] for r in ex["rounds"] if r[0].startswith("J9")]          # Task 67's gui-check rounds
    assert ex["parity"] == "PASS" and ex["selftest_ok"] and gui and set(gui) == {"PASS"}, "an Explorer check failed"
    return [
        ("Deploy DoAFormer-Lite", f"Against DoAFormer it beats {v['beats']}, ties {v['ties']}, trails {v['trails']} "
                                  f"of {nc} cells. "
                                  f"It needs {F['weights'] / L['weights']:.0f}× fewer weights."),
        ("DoAFormer is the most accurate", f"It ranks first: {F['won']} cell verdicts won, {F['lost']} lost, "
                                           f"of {d['n_cmp']}."),
        ("Learned beats classical on two sources", f"Mean GOSPA: Lite {L['pair']:.2f}°, DoAFormer {F['pair']:.2f}°. "
                                                   f"Best classical, {d['best_classical']['name']}: "
                                                   f"{d['best_classical']['pair']:.2f}°."),
        ("One source: the methods tie", f"Every deployed algorithm: {min(one):.2f}–{max(one):.2f}° mean GOSPA. "
                                        f"The bound: {d['single_bound']:.2f}°."),
        ("The Swin/Caps pilots stop", f"Caps comes closest, but trails Lite in {caps['dev']['trails']} dev "
                                      f"and {caps['held']['trails']} held-out pair cells. Every Swin trails more."),
        ("The Explorer checks every number", f"All {ex['n_algs']} algorithms run in the browser. Parity, "
                                             f"self-test and {len(gui)} GUI checks: PASS."),
    ]


def oneline_1217(d):
    return "Deploy DoAFormer-Lite; DoAFormer ranks first; the Swin/Caps pilots stop"


def s_compare_1217(b, d):
    st = d["setup"]
    nc = len(st["scen"]) * len(st["cols"])
    sl = part_slide(b, "consider", "How we compare the algorithms", 1, 4)
    C.flow(sl, 0.4, 1.25, 12.5, 1.0, [
        f"{st['n_scenes']} scenes per cell",
        f"{nc} cells: {len(st['scen'])} scenarios × {len(st['cols'])} train → test",
        "GOSPA per scene, RMS per cell",
        f"Paired bootstrap, {st['boot']:,} resamples",
        "Each pair of algorithms: beats, ties or trails",
        "Rank by cells won − lost"], B.THEMES["Overview"][0], gap=0.3, size=14)
    what = {"one source": "one source",
            **{f"reuse ≥{g:g}°": f"two independent sources, at least {g:g}° apart" for g in st["gaps"]},
            **{f"multipath ≥{g:g}°": f"a source and its echo, at least {g:g}° apart" for g in st["gaps"]}}
    t = C.table(sl, 0.4, 2.6, 6.1, [["Scenario", "Scene"]] + [[s, what[s]] for s in st["scen"]], [1.8, 4.3], size=14,
                head_fill=B.THEMES["Overview"][0])
    C.table(sl, 6.8, 2.6, 6.1, [["Train → test", "Meaning"]] + [[c, x] for c, x in zip(st["cols"], st["col_txt"])],
            [1.6, 4.5], size=14, head_fill=B.THEMES["Overview"][0])
    bl(sl, 0.5, 4.95, 12.3, 2.2, [
        ("GOSPA:", f"each source's angle error, capped at {st['gospa_c']:g}°; a missed or extra source costs a fixed "
                   "penalty. Lower is better."),
        ("Tie:", f"the bootstrap's {st['ci'][1] - st['ci'][0]:g} % interval of the difference spans zero."),
        ("Stable:", f"re-drawn with {st['seeds']} bootstrap seeds, the top 3 stay the top 3." if st["top3_stable"]
         else f"re-drawn with {st['seeds']} bootstrap seeds, the top 3 change: see Table 1's ranges.")], size=16)


TIMELINE_1217 = [   # dates and changes from tasks.md and the long deck's journey slides; effects in words only
    ["15 Oct", "One source far above the CRLB", "SNR per element, as Hof's simulation", "One source at the CRLB"],
    ["21–26 Oct", "Our classical methods were not Hof's", "Exact ports of Hof's code; MATLAB check",
     "Same estimates as MATLAB"],
    ["1 Nov", "Told two sources, methods returned one", "Count-aware ML refinement", "Large gains on reuse pairs"],
    ["19 Nov", "DU-MFOCUSS could trail MFOCUSS", "DU scales MFOCUSS's own λ and p", "Never trails MFOCUSS"],
    ["30 Nov", "Every echo had the same path phase", "Random path phase; echo power follows its source",
     "Networks retrained; the ranking held"],
    ["7 Dec", "DoAFormer trailed the smaller Lite", "Lite's σ head and MAP readout, at DoAFormer's size",
     "DoAFormer ranks first"],
    ["9 Dec", "Two DoAFormers, one to build", "Weigh accuracy against memory", "Lite chosen"],
    ["9–17 Dec", "Results hard to check by hand", "The DoA Explorer, checked by three agents",
     "Any algorithm, any scene, in the browser"],
    ["15–16 Dec", "Two new designs from Asilomar 2026 talks", "Piloted against Lite: dev, held-out, then the bench",
     "Caps ties, Swin trails: both stop"],
]


def s_timeline_1217(b, d):
    sl = part_slide(b, "consider", "What moved the numbers", 2, 4)
    t = C.table(sl, 0.4, 1.2, 12.5, [["When", "What was wrong", "What we changed", "Effect"]] + TIMELINE_1217,
                [1.35, 3.75, 4.0, 3.4], size=14, head_fill=B.THEMES["Overview"][0])
    for i in range(1, len(TIMELINE_1217) + 1):
        t.rows[i].height = Inches(0.5)
        t.cell(i, 0).text_frame.paragraphs[0].font.bold = True
    C.label(sl, 0.4, 6.75, 12.5, 0.35, "Each fix was checked before the next step. Details: the long deck's journey "
            "slides and tasks.md.", size=13, align=PP_ALIGN.LEFT)


def fig_lite_dfm_1217(d):
    """Weights and time per two-source scene: Lite against DoAFormer (bars, hatched by model, values on the bars)."""
    L, F = d["lite"], d["dfm"]
    names = [L["name"], F["name"]]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.6))
    for ax, vals, ttl, fmt in ((axs[0], [L["weights"] / 1e3, F["weights"] / 1e3], "Learned weights [thousands]", "{:.1f}k"),
                               (axs[1], [L["ms_pair"], F["ms_pair"]],
                                f"Time per two-source scene [ms]", "{:.2f} ms")):
        bars = ax.bar(names, vals, color=["#2D8A4E", "#44526E"], width=0.55)
        bars[1].set_hatch("//"); bars[1].set_edgecolor("white")
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=12)
        ax.set_title(ttl, fontsize=12); ax.set_ylim(0, max(vals) * 1.2)
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=11)
    fig.tight_layout()
    FIGD.mkdir(parents=True, exist_ok=True)
    out = FIGD / f"{d['date']}_lite_dfm.png"
    fig.savefig(out, dpi=200); plt.close(fig)
    return out


def s_lite_1217(b, d):
    L, F, v = d["lite"], d["dfm"], d["lite_vs_dfm"]
    nc = len(d["setup"]["scen"]) * len(d["setup"]["cols"])
    sl = part_slide(b, "consider", "Why DoAFormer-Lite, not DoAFormer", 3, 4)
    C.label(sl, 0.5, 1.15, 5.6, 0.4, f"Lite against DoAFormer, cell by cell ({nc} cells)", size=15, bold=True,
            color=B.COL_TEXT, align=PP_ALIGN.LEFT)
    for k, (n, word, col) in enumerate(((v["beats"], "beats", B.COL_OK), (v["ties"], "ties", B.THEMES["Overview"][0]),
                                        (v["trails"], "trails", B.COL_WARN))):
        tile(sl, 0.5 + k * 1.9, 1.65, 1.7, 1.5, str(n), f"cells Lite {word}", col)
    C.pic(sl, str(fig_lite_dfm_1217(d)), 6.4, 1.1, w=6.5)
    bl(sl, 0.5, 3.5, 5.7, 3.6, [
        ("Same design:", "DoAFormer is Lite's design at a larger size, with the same readout."),
        ("Accuracy:", f"two sources {L['pair']:.2f}° against {F['pair']:.2f}°; one source {L['single']:.2f}° "
                      f"against {F['single']:.2f}° (mean GOSPA)."),
        ("Memory:", f"{L['kb']:.0f} KB against {F['kb']:.0f} KB of weights (float32)."),
        ("Decision:", "the small loss buys a much smaller network to implement.")], size=16)
    C.label(sl, 6.4, 4.85, 6.5, 0.5, f"Time: {d['cost_note']['device'].replace('1 thread(s)', '1 thread')}, one scene at a time, "
            f"{d['cost_note']['column']}.", size=12, align=PP_ALIGN.LEFT)


def s_pilots_1217(b, d):
    P = d["pilots"]
    sl = part_slide(b, "consider", "Why the Swin/Caps pilots stop", 4, 4)
    B._add_card(sl, 0.4, 1.15, 12.5, 0.75, fill=B.COL_CARD_BG2)
    C.label(sl, 0.6, 1.2, 12.1, 0.65, f"Go only if: no pair cell trails Lite on dev scenes, none on held-out scenes, "
            f"and weights within {P['mem_cap']:g}× Lite's.", size=17, bold=True, color=B.COL_TEXT, align=PP_ALIGN.LEFT)
    btt = lambda x: f"{x['beats']} / {x['ties']} / {x['trails']}"
    D = P["designs"]
    rows = [["Against Lite (beats / ties / trails)"] + [x["short"] for x in D],
            [f"Dev pair cells ({P['n_pair_cells']})"] + [btt(x["dev"]) for x in D],
            [f"Held-out pair cells ({P['n_pair_cells']})"] + [btt(x["held"]) for x in D],
            ["Weights against Lite's"] + [f"{x['mem']:.2f}×" for x in D],
            ["Verdict"] + ["go" if x["go"] else "stop" for x in D]]
    t = C.table(sl, 0.4, 2.15, 12.5, rows, [3.5] + [9.0 / len(D)] * len(D), size=15, head_fill=B.THEMES["Overview"][0])
    center(t, range(1, len(D) + 1), range(len(rows)))
    for j, x in enumerate(D, 1):
        t.cell(len(rows) - 1, j).text_frame.paragraphs[0].font.bold = True
        t.cell(len(rows) - 1, j).text_frame.paragraphs[0].font.color.rgb = B.COL_OK if x["go"] else B.COL_WARN
    bl(sl, 0.5, 4.35, 12.3, 2.9, [
        ("Swin:", "a window transformer over the angle spectra."),
        ("Swin A, B, C:", "Swin plus ML refine; the covariance as input; plus one covariance token."),
        ("Caps:", "Lite's encoder plus capsule routing."),
        ("Swin C", f"closes {_swin_gap(d) * 100:.0f} % of Swin's dev gap to Lite, but still trails."),
        ("Caps", "comes closest: on dev it ties Lite in {ties} of {n} pair cells, but trails in {trails}.".format(
            n=P["n_pair_cells"], **next(x for x in D if x["short"] == "Caps")["dev"]))], size=16)


def s_rank_1217(b, d):
    R = d["rank"]
    nc = len(d["setup"]["scen"]) * len(d["setup"]["cols"])
    sl = part_slide(b, "tables", f"Table 1: ranking over the {nc} cells", 1, 3)
    rows = [["#", "Algorithm", "Kind", f"Won (of {d['n_cmp']})", "Lost",
             "Two sources: mean GOSPA", "One source", "Learned weights"]]
    for r in R:
        rk = f"{r['lo']}" if r["lo"] == r["hi"] else f"{r['lo']}–{r['hi']}"
        rows.append([rk, r["name"] + (" (chosen)" if r["chosen"] else ""), r["kind"], r["won"], r["lost"],
                     f"{r['pair']:.2f}°", f"{r['single']:.2f}°", f"{r['weights']:,}" if r["weights"] else "—"])
    t = C.table(sl, 0.4, 1.2, 12.5, rows, [0.6, 3.1, 2.6, 1.3, 0.9, 1.6, 1.2, 1.2], size=14,
                head_fill=B.THEMES["Results"][0])
    body = range(1, len(rows))
    center(t, range(3, 8), range(len(rows)))
    for j, (k, good, dg) in enumerate((("won", False, 0), ("lost", True, 0), ("pair", True, 2), ("single", True, 2)), 3):
        heat(t, [(i, j) for i in body], [r[k] for r in R], low_good=good, digits=dg)
    for i, r in enumerate(R, 1):
        if r["chosen"]:
            for j in range(3):
                t.cell(i, j).text_frame.paragraphs[0].font.bold = True
    n_opp = len(R) - 1
    C.label(sl, 0.4, 6.55, 12.5, 0.6, f"Won / lost: cell verdicts against the {n_opp} others ({n_opp} × {nc} per row). "
            f"#: the range over {d['setup']['seeds']} bootstrap seeds. Green best, red worst.", size=13,
            align=PP_ALIGN.LEFT)


def s_cells_1217(b, d):
    T = d["cells"]
    sl = part_slide(b, "tables", "Table 2: GOSPA in every cell [deg]", 2, 3)
    rows = [["Scenario", "Train → test"] + [a + (" (chosen)" if a == T["chosen"] else "") for a in T["algs"]]
            + ["Bound (CRLB·√M)"]]
    vals = []
    for k, (s, c, v, bd) in enumerate(T["rows"]):
        vals.append(v)
        rows.append([s if k % len(d["setup"]["cols"]) == 0 else "", c] + [f"{x:.2f}" for x in v] + [f"{bd:.2f}"])
    for name, v, bd in (("Two sources, mean", T["mean_pair"], T["mean_pair_bound"]),
                        ("One source, mean", T["mean_single"], T["mean_single_bound"])):
        vals.append(v)
        rows.append([name, ""] + [f"{x:.2f}" for x in v] + [f"{bd:.2f}"])
    na = len(T["algs"])
    t = C.table(sl, 0.4, 1.15, 12.5, rows, [1.5, 1.3] + [8.6 / na] * na + [1.1], size=12,
                head_fill=B.THEMES["Results"][0])
    center(t, range(2, na + 3), range(len(rows)))
    for i in range(1, len(rows)):
        t.rows[i].height = Inches(0.27)
        bold_lowest(t, i, 2, vals[i - 1])
        heat(t, [(i, 2 + j) for j in range(na)], vals[i - 1])
    nc = len(d["setup"]["cols"])
    for k in range(len(d["setup"]["scen"])):
        r = 1 + k * nc
        t.cell(r, 0).merge(t.cell(r + nc - 1, 0))
        t.cell(r, 0).vertical_anchor = MSO_ANCHOR.MIDDLE
    for r in (len(rows) - 2, len(rows) - 1):
        t.cell(r, 0).merge(t.cell(r, 1))
        t.cell(r, 0).text_frame.paragraphs[0].font.bold = True
    C.label(sl, 0.4, 6.35, 12.5, 0.7, "Each row: green lowest, red highest; bold = lowest. MFOCUSS (Hof raw): the "
            "baseline, Hof's MFOCUSS with no refinement.\nBelow the CRLB? It binds unbiased estimators only; trained "
            "rows lean on their training scenes (the implementation deck's CRLB slide).", size=12, align=PP_ALIGN.LEFT)


def s_pilot_bench_1217(b, d):
    P = d["pilots"]["bench"]
    D = d["pilots"]["designs"]
    sl = part_slide(b, "tables", "Table 3: the Swin/Caps pilots on the bench", 3, 3)
    rows = [["Scenario (mean of 3 columns)"] + P["cols"]]
    vals = P["vals"] + [P["pair"]]
    for s, v in zip(P["scen"] + ["Two sources, mean"], vals):
        rows.append([s] + [f"{x:.2f}°" for x in v])
    btt = lambda x: f"{x['beats']}/{x['ties']}/{x['trails']}"
    rows.append(["Bench pair cells vs Lite (beats/ties/trails)", "—", "—"] + [btt(x["bench"]) for x in D])
    t = C.table(sl, 0.4, 1.2, 12.5, rows, [3.1] + [9.4 / len(P["cols"])] * len(P["cols"]), size=14,
                head_fill=B.THEMES["Results"][0])
    center(t, range(1, len(P["cols"]) + 1), range(len(rows)))
    for i, v in enumerate(vals, 1):
        bold_lowest(t, i, 1, v)
        heat(t, [(i, j) for j in range(1, len(v) + 1)], v)
    t.cell(len(vals), 0).text_frame.paragraphs[0].font.bold = True
    bl(sl, 0.5, 4.85, 12.3, 2.3, [
        ("Lite and DoAFormer:", "the deployed bench rows. Pilots: each design's own bench run, the same scenes."),
        ("Swin, Swin A, B, C:", "the Swin design and its three follow-up steps; Caps: the capsule design."),
        ("One source:", (lambda v: f"every row {min(v):.2f}°" if round(min(v), 2) == round(max(v), 2) else
                         f"{min(v):.2f}–{max(v):.2f}°")(P["vals"][0]) + "; each ends in a likelihood search."),
        ("Each row:", "green lowest, red highest; bold = lowest.")], size=15)


def s_open_1217(b, d):
    sl = part_slide(b, "bottom", "Open items and where to look", None, None)
    bl(sl, 0.5, 1.2, 6.2, 5.5, [
        ("Timing:", "re-time the five pilots on a quiet machine; another program held the CPU."),
        ("DoA-Swin:", f"pick the pair jointly, or mix more globally; step C closes {_swin_gap(d) * 100:.0f} % of the gap."),
        ("DoA-Caps:", "find why its DataSim-trained network trails Lite's."),
        ("Next batch:", "after the next major progress.")], size=17)
    C.table(sl, 7.0, 1.2, 5.9, [["Deeper", "Where"],
                                ["Implementation", "DOA_Algorithms_for_Implementation.pptx"],
                                ["Block by block", "DOA_Algorithms_Block_by_Block.pptx"],
                                ["Swin/Caps pilots", "DOA_AI_Design_SwinCaps.pptx"],
                                ["DoA Explorer", "python deck/gui/open_gui.py"]], [1.9, 4.0], size=13,
            head_fill=B.THEMES["Final"][0])
    C.label(sl, 7.0, 3.0, 5.9, 0.4, "The decks are in G:/My Drive/DOA_AI.", size=12, align=PP_ALIGN.LEFT)



# ================================================================ batch 2: 20 Dec 2026, DU-MFOCUSS's lambda and p
WEIGHTS = REPO / "data/weights"
PRE_BOUNDS = "pre_bounds"                      # backups of 12-02..17: weights and bench (data/.../pre_bounds)
DU_ROWS = ("DU-MFOCUSS", "DU-MFOCUSS (raw)")   # DU's deployed row and its own output
DU_MF_OF = {"DU-MFOCUSS": "MFOCUSS", "DU-MFOCUSS (raw)": "MFOCUSS (Hof raw)"}   # the MFOCUSS row each is held against
GUI_ROUNDS_1220 = "J10"                        # this batch's gui-check judges: J10, J10b, ...


def data_1220():
    """The numbers: the bounds check, the training logs, the per-block sweep, options B and A, the bench's DU rows
    against the 2 Dec run, and the checks."""
    import du_layer_sweep_plot as SP
    import build_impl_deck as I                # the array and snapshot count, as batch 1 records them
    bc = json.loads((RES / "du_bounds_check.json").read_text(encoding="utf-8"))
    log = lambda dom, folder=None: json.loads(((WEIGHTS / folder) if folder else WEIGHTS).joinpath(
        f"du_hof_150MHz_{dom}_log.json").read_text(encoding="utf-8"))
    obj = lambda lg: {M: lg["regimes"][M]["best_val_objective"] for M in ("1", "2")}
    old_run, new_run = RES / PRE_BOUNDS / "eval_150.json", RES / "eval_150.json"
    old_c, new_c = B._run_cells(old_run), B._run_cells(new_run)
    cols = json.loads(new_run.read_text(encoding="utf-8"))["columns"]
    cells = []
    for sc in C.SCEN:
        for col in cols:
            k = lambda m: f"{sc}|{col}|{m}"
            cells.append(dict(scen=C.SCEN_LAB[sc], col=col, **{
                f"{r}|{t}": c[k(r)][4] for r in DU_ROWS + tuple(DU_MF_OF.values()) for t, c in (("old", old_c), ("new", new_c))},
                vs_old={r: B._run_word(sc, col, r, old_run, new_run) for r in DU_ROWS},
                vs_mf={r: B._pair_word(sc, col, r, DU_MF_OF[r]) for r in DU_ROWS},
                vs_mf_old={r: B._pair_word(sc, col, r, DU_MF_OF[r], run=old_run) for r in DU_ROWS}))
    cmp_ = json.loads((RES / "du_converge_compare_synth.json").read_text(encoding="utf-8"))
    pen = json.loads((WEIGHTS / "du_hof_150MHz_synth_penalty_log.json").read_text(encoding="utf-8"))
    ref = json.loads((RES / "du_bounds_refcheck.json").read_text(encoding="utf-8"))
    chk = json.loads((RES / "explorer_check.json").read_text(encoding="utf-8"))
    rounds = [(r["judge"], r["verdict"]) for r in chk["gui_check"]["rounds"] if r["judge"].startswith(GUI_ROUNDS_1220)]
    shot = REPO / "data/simulations/Plots/explorer/du_layers_a.png"
    FIGD.mkdir(parents=True, exist_ok=True)
    (FIGD / "2026-12-20_du_layers_a.png").write_bytes(shot.read_bytes())       # frozen with the batch
    return dict(
        date="2026-12-20", commit=git_head(), setup=dict(n_el=I.N_EL, t_snap=I.T_SNAP),
        bounds=dict(domains=bc["domains"], random=bc["random_theta"]),
        train={dom: dict(old=obj(log(dom, PRE_BOUNDS)), new=obj(log(dom))) for dom in ("synth", "datasim")},
        sweep={M: SP.summary(RES / f"du_layer_sweep_m{M}.json") for M in (1, 2)},
        sweep_counts={M: SP.counts(SP.summary(RES / f"du_layer_sweep_m{M}.json")) for M in (1, 2)},
        options=dict(objective={M: cmp_["regimes"][M]["objective"] for M in ("1", "2")},
                     trails={M: cmp_["regimes"][M]["trails"] for M in ("1", "2")}, n_val=cmp_["n_val"],
                     penalty=pen["penalty"], penalty_obj=obj(pen),
                     penalty_gen={M: pen["regimes"][M]["best_gen"] for M in ("1", "2")}),
        bench=dict(cells=cells, cols=cols, boot=B._BOOT),
        checks=dict(refcheck=ref["summary"], ref_verdict=ref["verdict"], gui=rounds,
                    seed_verify=json.loads((RES / "seed_verify.json").read_text(encoding="utf-8"))["pass"],
                    hof_parity=json.loads((RES / "hof_parity.json").read_text(encoding="utf-8"))["pass"]),
    )


def _range_1220(d):
    """The new schedules' extremes over every domain, regime and start value."""
    n = [v["new"] for r in d["bounds"]["domains"].values() for v in r.values()]
    o = [v["old"] for r in d["bounds"]["domains"].values() for v in r.values()]
    return dict(lo=min(min(v["lam_min"], v["p_min"]) for v in n), hi=min(v["one_minus_max"] for v in n),
                inside=all(v["inside"] for v in n), old_lam=max(v["lam_max"] for v in o),
                old_p1=max(v["p_eq1_layers"] for v in o))


def _tally_1220(d, key, row):
    w = [c[key][row] for c in d["bench"]["cells"]]
    return dict(beats=w.count("beats"), ties=w.count("ties with"), trails=w.count("trails"))


def _mean_1220(d, row, t, pairs=True):
    v = [c[f"{row}|{t}"] for c in d["bench"]["cells"] if (c["scen"] != C.SCEN_LAB["single"]) == pairs]
    return float(np.mean(v))


def bottom_1220(d):
    r = _range_1220(d)
    assert r["inside"], "a schedule left (0, 1)"
    vo, vm = _tally_1220(d, "vs_old", "DU-MFOCUSS"), _tally_1220(d, "vs_mf", "DU-MFOCUSS")
    nc = len(d["bench"]["cells"])
    cnt = d["sweep_counts"]
    n_blk = sum(sum(cnt[M]["blocks"].values()) for M in ("1", "2"))
    better = sum(cnt[M]["blocks"]["better"] for M in ("1", "2"))
    o = d["options"]["objective"]
    gui = [v for _, v in d["checks"]["gui"]]
    return [
        ("λ and p now stay inside (0, 1)", f"Every layer, regime and domain: from {r['lo']:.0e} to 1 − {r['hi']:.0e}. "
                                           f"Before: λ up to {r['old_lam']:.0e}; p = 1 on up to {r['old_p1']} layers."),
        ("DU on the bench, against 2 Dec", f"Deployed row: beats {vo['beats']}, ties {vo['ties']}, trails {vo['trails']} "
                                           f"of {nc} cells. Pairs, mean GOSPA: {_mean_1220(d, 'DU-MFOCUSS', 'old'):.2f} → "
                                           f"{_mean_1220(d, 'DU-MFOCUSS', 'new'):.2f}°."),
        ("DU still beats MFOCUSS", f"Against MFOCUSS + ML refine it beats {vm['beats']}, ties {vm['ties']}, "
                                   f"trails {vm['trails']} of {nc} cells."),
        ("Each λ, p value is chosen", f"Of {n_blk} single-block changes, {better} beat the trained schedule. "
                                      "The swings are where the score wants them."),
        ("A converging schedule loses on pairs", f"Option B: {o['2']['converge']:.3f} vs {o['2']['cosine']:.3f} on pairs "
                                                 "(× MFOCUSS). A penalty changed nothing. Kept today's form."),
        ("Checked", f"MATLAB: {d['checks']['refcheck']} Explorer: {len(gui)} GUI check round"
                    f"{'s' if len(gui) > 1 else ''}, last {gui[-1] if gui else 'none'}."),
    ]


def oneline_1220(d):
    return "DU's λ and p stay inside (0, 1); each value is chosen; a converging schedule loses"


def s_bounds_1220(b, d):
    sl = part_slide(b, "consider", "What was wrong, and the fix", 1, 4)
    r = _range_1220(d)
    rows = [["Domain", "Sources", "2 Dec: λ max", "2 Dec: p = 1 on", "Now: λ", "Now: p"]]
    lab = {"synth": "Synthetic", "datasim": "DataSim"}
    for dom, reg in d["bounds"]["domains"].items():
        for M, v in reg.items():
            o, n = v["old"], v["new"]
            rows.append([lab[dom], "one" if M == "1" else "two", f"{o['lam_max']:.1e}", f"{o['p_eq1_layers']} layers",
                         f"{n['lam_min']:.0e} – {n['lam_max']:.2g}", f"{n['p_min']:.0e} – {n['p_max']:.4g}"])
    t = C.table(sl, 0.4, 1.2, 7.6, rows, [1.3, 1.0, 1.4, 1.4, 1.25, 1.25], size=13, head_fill=B.THEMES["Overview"][0])
    center(t, range(1, 6), range(len(rows)))
    rt = d["bounds"]["random"]
    tr = d["train"]
    bl(sl, 8.3, 1.2, 4.7, 5.6, [
        ("The rule:", "0 < λ_k < 1 and 0 < p_k < 1 in every layer (the user, 18 Dec)."),
        ("Before:", "λ_k = λ⁰·e^(series), no ceiling; p_k clipped at 1."),
        ("Now:", "logit v_k = logit v⁰_k + Δ_k, with |Δ_k| ≤ 20. Zero coefficients give MFOCUSS exactly."),
        ("Proof:", f"{rt['draws']:,} random coefficient sets, {rt['violations']} outside (0, 1)."),
        ("Retrained:", "validation × MFOCUSS, one / two sources: synthetic "
                       f"{tr['synth']['new']['1']:.3f} / {tr['synth']['new']['2']:.3f}; DataSim "
                       f"{tr['datasim']['new']['1']:.3f} / {tr['datasim']['new']['2']:.3f}.")], size=15)
    C.label(sl, 0.4, 4.6, 7.6, 0.8, f"λ, p over every layer and every start value λ⁰ the wrapped MFOCUSS can take. "
            f"Now everything is inside (0, 1): {'yes' if r['inside'] else 'NO'}.", size=12, align=PP_ALIGN.LEFT)


def fig_sweep_1220(d):
    """The pair regime's per-block sweep (lambda left, p right), drawn from the frozen summary."""
    import du_layer_sweep_plot as SP
    s = d["sweep"]["2"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")   # tall rows: 1e-4 and 3e-4 labels apart
    for ax, w in zip(axs, ("lam", "p")):
        pc = SP.heat(s, ax, w, f"two sources: {SP.SYM[w]} of ONE block replaced (% vs DU as trained)", fs=6.5)
    fig.colorbar(pc, ax=axs, shrink=0.85, label="score change [%] (blue = better)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc="outside lower center", ncol=2, frameon=False)   # off the cells' numbers
    out = FIGD / f"{d['date']}_sweep_pairs.png"
    fig.savefig(out, dpi=170); plt.close(fig)
    return out


def s_sweep_1220(b, d):
    sl = part_slide(b, "consider", "Why each value: one block of layers at a time", 2, 4)
    C.pic(sl, str(fig_sweep_1220(d)), 0.85, 1.05, w=11.6)
    cnt = d["sweep_counts"]
    tx = lambda M: (lambda c: f"{c['better']} better, {c['worse']} worse, {c['tie']} tie")(cnt[M]["blocks"])
    bl(sl, 0.5, 5.8, 12.3, 1.4, [
        ("Test:", f"set λ or p of one block of 5 layers to a value; keep the rest; {d['sweep']['2']['n']} validation scenes."),
        ("Result:", f"two sources {tx('2')}; one source {tx('1')}. No change beats the trained schedule."),
        ("Pairs:", "a small λ in the last layers hurts; p must stay large in layers 6–20.")], size=14, gap=3)


def fig_end_1220(d):
    import du_layer_sweep_plot as SP
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9), constrained_layout=True)
    for ax, w in zip(axs, ("lam", "p")):
        SP.end_curve([(d["sweep"]["1"], "o"), (d["sweep"]["2"], "s")], ax, w)
    out = FIGD / f"{d['date']}_sweep_end.png"
    fig.savefig(out, dpi=170); plt.close(fig)
    return out


def s_converge_1220(b, d):
    sl = part_slide(b, "consider", "A converging schedule: tried, not adopted", 3, 4)
    C.pic(sl, str(fig_end_1220(d)), 0.35, 1.1, w=8.2)
    O = d["options"]
    rows = [["Validation × MFOCUSS", "One source", "Two sources"],
            ["Today's form"] + [f"{O['objective'][M]['cosine']:.3f}" for M in ("1", "2")],
            ["Option B: start → end"] + [f"{O['objective'][M]['converge']:.3f}" for M in ("1", "2")],
            [f"Option A: + penalty {O['penalty']:g}"] + [f"{O['penalty_obj'][M]:.3f}" for M in ("1", "2")]]
    t = C.table(sl, 8.8, 1.2, 4.2, rows, [2.0, 1.1, 1.1], size=13, head_fill=B.THEMES["Overview"][0])
    center(t, (1, 2), range(len(rows)))
    for j, M in enumerate(("1", "2"), 1):
        heat(t, [(i, j) for i in (1, 2, 3)], [O["objective"][M]["cosine"], O["objective"][M]["converge"],
                                              O["penalty_obj"][M]], digits=3)
    bl(sl, 0.5, 4.75, 12.3, 2.4, [
        ("The idea:", "λ high at the end for one source, small for two; converge, do not oscillate."),
        ("Left:", "the last 20 layers set to one value. For pairs, no constant end beats the trained schedule; "
                  "a small end λ is worse than MFOCUSS."),
        ("Option B:", f"no pair schedule beat MFOCUSS, so it fell back to MFOCUSS; trails on "
                      f"{len(O['trails']['2'])} pair rows."),
        ("Option A:", f"the penalty kept today's schedule (generation {O['penalty_gen']['1']} and {O['penalty_gen']['2']}). "
                      "Decision: keep today's form.")], size=14, gap=3)


def s_explorer_1220(b, d):
    sl = part_slide(b, "consider", "See it in the Explorer: MFOCUSS's layers", 4, 4)
    C.pic(sl, str(FIGD / "2026-12-20_du_layers_a.png"), 0.35, 1.1, w=8.3)
    bl(sl, 8.9, 1.2, 4.1, 5.8, [
        ("Where:", "Estimator tab, DU-MFOCUSS or MFOCUSS, step Output."),
        ("a:", "λ_k and p_k per layer, on log axes."),
        ("b:", "the spectrum per layer, peaks marked; weak side lobes flagged."),
        ("c:", "atoms kept per layer: how sparse it gets."),
        ("d:", "the last layer as stems."),
        ("Also:", "an edge-skipped scene shows its beamscan in grey, labelled skipped.")], size=15)


def s_bench_1220(b, d):
    T = d["bench"]
    sl = part_slide(b, "tables", "Table 1: DU's rows on the bench, 2 Dec → today [GOSPA, deg]", 1, 1)
    sym = {"beats": "▼", "ties with": "=", "trails": "▲"}
    rows = [["Scenario", "Train → test", "DU + prior refine", "vs 2 Dec", "DU's own output", "vs 2 Dec",
             "MFOCUSS + ML refine", "DU vs MFOCUSS"]]
    vals = []
    for k, c in enumerate(T["cells"]):
        rows.append([c["scen"] if k % len(T["cols"]) == 0 else "", c["col"],
                     f"{c['DU-MFOCUSS|old']:.2f} → {c['DU-MFOCUSS|new']:.2f}", sym[c["vs_old"]["DU-MFOCUSS"]],
                     f"{c['DU-MFOCUSS (raw)|old']:.2f} → {c['DU-MFOCUSS (raw)|new']:.2f}", sym[c["vs_old"]["DU-MFOCUSS (raw)"]],
                     f"{c['MFOCUSS|new']:.2f}", c["vs_mf"]["DU-MFOCUSS"].replace(" with", "")])
        vals.append(c)
    t = C.table(sl, 0.4, 1.15, 12.5, rows, [1.6, 1.4, 1.9, 1.0, 1.9, 1.0, 1.8, 1.9], size=12,
                head_fill=B.THEMES["Results"][0])
    center(t, range(2, 8), range(len(rows)))
    for i, c in enumerate(vals, 1):
        t.rows[i].height = Inches(0.3)
        for j, r in ((3, "DU-MFOCUSS"), (5, "DU-MFOCUSS (raw)")):
            f = t.cell(i, j).text_frame.paragraphs[0].font
            f.bold = c["vs_old"][r] != "ties with"
            f.color.rgb = B.COL_OK if c["vs_old"][r] == "beats" else B.COL_WARN if c["vs_old"][r] == "trails" else B.COL_TEXT
        f = t.cell(i, 7).text_frame.paragraphs[0].font
        f.bold = c["vs_mf"]["DU-MFOCUSS"] != "ties with"
        f.color.rgb = B.COL_OK if c["vs_mf"]["DU-MFOCUSS"] == "beats" else B.COL_WARN if c["vs_mf"]["DU-MFOCUSS"] == "trails" else B.COL_TEXT
    nc = len(T["cols"])
    for k in range(len(T["cells"]) // nc):
        r = 1 + k * nc
        t.cell(r, 0).merge(t.cell(r + nc - 1, 0))
        t.cell(r, 0).vertical_anchor = MSO_ANCHOR.MIDDLE
    lam1 = max(r["1"]["old"]["lam_max"] for r in d["bounds"]["domains"].values())
    C.label(sl, 0.4, 6.45, 12.5, 0.8, f"▼ lower (better) than on 2 Dec, = tie, ▲ higher: paired bootstrap, "
            f"{T['boot']:,} resamples, 95 %. Same 400 scenes per cell. MFOCUSS + ML refine: today's run.\n"
            f"One source, DU's own output: the 2 Dec DU used λ up to {lam1:.0e}, which makes MFOCUSS a beamscan. "
            f"Inside (0, 1) it cannot; the deployed row ends in the ML refine.", size=12, align=PP_ALIGN.LEFT)


def s_open_1220(b, d):
    sl = part_slide(b, "bottom", "Open items and where to look", None, None)
    bl(sl, 0.5, 1.2, 6.2, 5.5, [
        ("Timing:", "re-time the five Swin/Caps pilots on a quiet machine."),
        ("DU's form:", "the user chose today's form (20 Dec); option B's code stays, off."),
        ("Next batch:", "after the next major progress.")], size=17)
    C.table(sl, 7.0, 1.2, 5.9, [["Deeper", "Where"],
                                ["Why each λ, p", "long deck: the four slides after the (0, 1) slide"],
                                ["Per-layer views", "DoA Explorer, step Output a–d"],
                                ["Scripts", "deck/du_layer_sweep.py, deck/du_converge_compare.py"]], [1.9, 4.0], size=13,
            head_fill=B.THEMES["Final"][0])


# ================================================================ batch 3: 22 Dec 2026, MFOCUSS's lambda and p per scene
PRE_LP = RES / "eval_150_pre_lp.json"          # the bench before Task 70; its traces sit beside it
LP_ROWS_1222 = {"Hof rule (bench's Hof raw)": "Hof's rule", "retired table": "retired table",
                "fixed": "best fixed pair", "tree": "tree (gridded)", "net": "net (gridless)",
                "oracle": "per-scene best"}
LP_ORACLE_1222 = "oracle"                      # a floor, not a choice: kept out of the colour scale
LP_SCEN_1222 = ("single", "reuse15", "reuse25", "multipath15", "multipath25")
NOW_ROWS_1222 = ("MFOCUSS", "MFOCUSS tuned", "DU-MFOCUSS", "MFOCUSS (Hof raw)", "MFOCUSS tuned (raw)", "DU-MFOCUSS (raw)")
BEFORE_ROWS_1222 = ("MFOCUSS", "DU-MFOCUSS", "MFOCUSS (Hof raw)", "DU-MFOCUSS (raw)")
GUI_ROUNDS_1222 = "J11"                        # this batch's gui-check judges: J11, J11b, ...
ALGO_FIGS_1222 = ("mf_2", "mft_2")             # the algorithm deck's rule and (lambda, p) map, frozen with the batch
GUI_SHOTS_1222 = ("mft_layers_a", "du_layers_a")   # Explorer shots (deck/explorer/shots.py): tuned vs DU per layer
SHOT_W_1222, SHOT_GAP_1222 = 7.9, 0.1          # the two shots, stacked [in]
REGRESS_DIR = REPO / "data/regress"
REGRESS_GOLDEN = REPO / "regress/golden/golden.json"


def data_1222():
    """The numbers: the estimators' validation table, the rule's leaves, DU's training, the bench's MFOCUSS rows
    against the 20 Dec run, the regression's state, and the checks."""
    import build_impl_deck as I
    fit = json.loads((RES / "mf_lp_fit.json").read_text(encoding="utf-8"))
    new_run = RES / "eval_150.json"
    run = json.loads(new_run.read_text(encoding="utf-8"))
    cols = run["columns"]
    old_c, new_c = B._run_cells(PRE_LP), B._run_cells(new_run)
    cells = []
    for sc in C.SCEN:
        for col in cols:
            k = lambda m: f"{sc}|{col}|{m}"
            cells.append(dict(
                scen=C.SCEN_LAB[sc], col=col,
                now={r: new_c[k(r)][4] for r in NOW_ROWS_1222},
                before={r: old_c[k(r)][4] for r in BEFORE_ROWS_1222},
                vs_before={r: B._run_word(sc, col, r, PRE_LP, new_run) for r in BEFORE_ROWS_1222},
                tuned_vs_mf=B._pair_word(sc, col, "MFOCUSS tuned", "MFOCUSS"),
                du_vs_tuned=B._pair_word(sc, col, "DU-MFOCUSS", "MFOCUSS tuned"),
                du_vs_mf=B._pair_word(sc, col, "DU-MFOCUSS", "MFOCUSS")))
    log = lambda dom: json.loads((WEIGHTS / f"du_hof_150MHz_{dom}_log.json").read_text(encoding="utf-8"))
    obj = lambda lg: {M: lg["regimes"][M]["best_val_objective"] for M in ("1", "2")}
    raw = json.loads((RES / "mfocuss_raw_check.json").read_text(encoding="utf-8"))
    ref = json.loads((RES / "mf_lp_refcheck.json").read_text(encoding="utf-8"))
    chk = json.loads((RES / "explorer_check.json").read_text(encoding="utf-8"))
    rounds = [(r["judge"], r["verdict"]) for r in chk["gui_check"]["rounds"] if r["judge"].startswith(GUI_ROUNDS_1222)]
    FIGD.mkdir(parents=True, exist_ok=True)
    for f in ALGO_FIGS_1222:                    # frozen with the batch
        (FIGD / f"2026-12-22_{f}.png").write_bytes((REPO / f"data/simulations/Plots/algo/{f}.png").read_bytes())
    for f in GUI_SHOTS_1222:
        (FIGD / f"2026-12-22_{f}.png").write_bytes((REPO / f"data/simulations/Plots/explorer/{f}.png").read_bytes())
    hist = (REGRESS_DIR / "history.csv").read_text(encoding="utf-8").strip().splitlines()
    doms = ("synth", "datasim")
    fd = fit["domains"]
    return dict(
        date="2026-12-22", commit=git_head(), setup=dict(n_el=I.N_EL, t_snap=I.T_SNAP),
        fit=dict(val={dom: {r: {s: fd[dom]["val"][r][s] for s in LP_SCEN_1222} for r in LP_ROWS_1222} for dom in doms},
                 mean=fit["mean_val_gospa"], winner=fit["winner"], settings=fit["settings"],
                 tree_depth={dom: {M: fd[dom]["regimes"][M]["tree_depth"] for M in ("1", "2")} for dom in doms},
                 grid=dict(lam=fd["synth"]["lam_grid"], p=fd["synth"]["p_grid"]),
                 features=fd["synth"]["features"]),
        estimator=run["meta"]["lp_estimator"]["kind"], lambda_model=run["meta"]["mfocuss_lambda_model"],
        rule=dict(leaves=raw["settings"]["rule_leaves"], used=raw["cells"]["single"].get("leaf_used", {})),
        train={dom: obj(log(dom)) for dom in doms},
        lever=json.loads((RES / "du_single_lever.json").read_text(encoding="utf-8"))["val_objective"],
        bench=dict(cells=cells, cols=cols, boot=B._BOOT),
        regress=dict(last=hist[-1].split(",")[1] if len(hist) > 1 else None, golden=REGRESS_GOLDEN.exists()),
        checks=dict(refcheck=ref["summary"], ref_verdict=ref["verdict"], gui=rounds,
                    seed_verify=json.loads((RES / "seed_verify.json").read_text(encoding="utf-8"))["pass"],
                    hof_parity=json.loads((RES / "hof_parity.json").read_text(encoding="utf-8"))["pass"]),
    )


def _tally_1222(d, key):
    w = [c[key] for c in d["bench"]["cells"]]
    return dict(beats=w.count("beats"), ties=w.count("ties with"), trails=w.count("trails"))


def _mean_1222(d, side, row, pairs=True):
    v = [c[side][row] for c in d["bench"]["cells"] if (c["scen"] != C.SCEN_LAB["single"]) == pairs]
    return float(np.mean(v))


def _one_1222(d, row, dom):
    return d["fit"]["val"][dom][row]["single"]["gospa"]


def bottom_1222(d):
    HOF, TAB = "Hof rule (bench's Hof raw)", "retired table"
    tm, dt, dm = (_tally_1222(d, k) for k in ("tuned_vs_mf", "du_vs_tuned", "du_vs_mf"))
    nc = len(d["bench"]["cells"])
    m = d["fit"]["mean"]
    gui = [v for _, v in d["checks"]["gui"]]
    return [
        ("One source: Hof's rule, not the table",
         f"Validation GOSPA, one source: synthetic {_one_1222(d, TAB, 'synth'):.2f} → {_one_1222(d, HOF, 'synth'):.2f}°, "
         f"DataSim {_one_1222(d, TAB, 'datasim'):.2f} → {_one_1222(d, HOF, 'datasim'):.2f}°."),
        ("Two estimators, one switch",
         f"Tree (gridded) and net (gridless) pick λ and p per scene. Mean validation GOSPA: tree {m['tree']:.2f}°, "
         f"net {m['net']:.2f}°. Deployed: the {d['estimator']}."),
        ("MFOCUSS tuned on the bench",
         f"Against MFOCUSS + ML refine: beats {tm['beats']}, ties {tm['ties']}, trails {tm['trails']} of {nc} cells. "
         f"Pairs, mean GOSPA {_mean_1222(d, 'now', 'MFOCUSS'):.2f} → {_mean_1222(d, 'now', 'MFOCUSS tuned'):.2f}°."),
        ("DU starts from the tuned pair",
         f"Against MFOCUSS tuned: beats {dt['beats']}, ties {dt['ties']}, trails {dt['trails']} of {nc} cells. "
         f"Against MFOCUSS: beats {dm['beats']}, trails {dm['trails']}."),
        ("A nightly regression check",
         "120 bench scenes, every row, each night. "
         + ("Golden stored." if d["regress"]["golden"] else "The golden waits for your approval.")),
        ("Checked", f"MATLAB reference: {d['checks']['ref_verdict']}"
                    + (lambda m: f", {m[1]} scenes" if m else "")(re.search(r"(\d+ of \d+)", d['checks']['refcheck']))
                    + f". Explorer: {len(gui)} GUI check round{'s' if len(gui) != 1 else ''}, last {gui[-1] if gui else 'none'}."),
    ]


def oneline_1222(d):
    return "Hof's rule for one source; λ and p per scene; DU on top; a nightly regression"


def flow_1222(sl, x, y, w, h, gap, boxes, col):
    """Boxes left to right, joined by arrows: (title, text) each."""
    for k, (head, txt) in enumerate(boxes):
        bx = x + k * (w + gap)
        B._add_card(sl, bx, y, w, h, fill=B.COL_CARD_BG, line=col)
        B._add_text(sl, bx + 0.1, y + 0.08, w - 0.2, 0.4, head, size=15, bold=True, color=col, align=PP_ALIGN.CENTER)
        B._add_text(sl, bx + 0.1, y + 0.5, w - 0.2, h - 0.55, txt, size=13, color=B.COL_TEXT, align=PP_ALIGN.CENTER)
        if k:
            B._arrow(sl, bx - gap + 0.04, y + h / 2, bx - 0.04, y + h / 2, col)


def s_rule_1222(b, d):
    sl = part_slide(b, "consider", "One source: Hof's λ rule replaces the table", 1, 5)
    C.pic(sl, str(FIGD / "2026-12-22_mf_2.png"), 0.35, 1.1, w=7.6)
    sym = {"noiseFloorCV": "c_ν", "topEigDominance": "δ₁"}
    cond = lambda cs: ", ".join(sym.get(c.split(" ")[0], c.split(" ")[0]) + c[len(c.split(" ")[0]):] for c in cs)
    R = d["rule"]
    rows = [["Leaf: path", "λ", "Picked"]] + [[cond(l["cond"]), f"{l['lambda']:g}", str(R["used"].get(str(l["node"]), 0))]
                                            for l in R["leaves"]]
    t = C.table(sl, 8.2, 1.2, 4.8, rows, [3.1, 0.8, 0.9], size=12, head_fill=B.THEMES["Overview"][0])
    center(t, (1, 2), range(len(rows)))
    HOF, TAB = "Hof rule (bench's Hof raw)", "retired table"
    bl(sl, 8.2, 3.6, 4.8, 3.4, [
        ("Was:", "the retired λ table."),
        ("Now:", "Hof's deployed lambda_rule, a byte copy of Hof's file."),
        ("Picked:", f"leaf use on {sum(R['used'].values())} new one-source scenes."),
        ("Pairs:", "unchanged; the rule is for one source."),
        ("Validation:", f"synthetic {_one_1222(d, TAB, 'synth'):.2f} → {_one_1222(d, HOF, 'synth'):.2f}°; "
                        f"DataSim {_one_1222(d, TAB, 'datasim'):.2f} → {_one_1222(d, HOF, 'datasim'):.2f}°.")],
       size=14, gap=3)


def s_estimators_1222(b, d):
    sl = part_slide(b, "consider", "λ and p per scene: two estimators, one switch", 2, 5)
    C.pic(sl, str(FIGD / "2026-12-22_mft_2.png"), 0.35, 1.1, w=7.6)
    F = d["fit"]
    st = F["settings"]
    bl(sl, 8.2, 1.2, 4.8, 5.8, [
        ("Input:", f"{len(F['features'])} features of the scene's covariance and beam, and the source count."),
        ("Tree (gridded):", "Hof's rule learner; each leaf picks one grid pair."),
        ("Net (gridless):", f"{st['net_hidden']} tanh units; λ, p anywhere in the grid's box."),
        ("Fitted to:", "the lowest mean squared GOSPA, as the bench scores."),
        ("Grid:", f"{len(F['grid']['lam'])} λ × {len(F['grid']['p'])} p, swept per scene."),
        ("Switch:", f"eval_150.LP_ESTIMATOR; deployed: the {d['estimator']}."),
        ("Held:", "λ, p constant over iterations; convergence still ends the run.")], size=14, gap=3)
    C.label(sl, 0.35, 5.45, 7.6, 0.6, "Left: one scene's GOSPA over the grid; the best cell, MFOCUSS's pair, "
            "and the two estimators' picks.", size=12, align=PP_ALIGN.LEFT)


def s_du_1222(b, d):
    sl = part_slide(b, "consider", "DU-MFOCUSS now starts from MFOCUSS tuned", 3, 5)
    col = B.THEMES["Overview"][0]
    flow_1222(sl, 0.4, 1.3, 2.85, 1.55, 0.35, [
        ("1. Scene", "covariance R̂, beam, source count"),
        ("2. Estimator", f"the {d['estimator']} picks λ̂, p̂"),
        ("3. DU layers", "v_k = σ(logit v̂ + 20·tanh(u_k/20))"),
        ("4. Refine", "the deployed row's ML refinement")], col)
    rows = [["Validation × MFOCUSS tuned", "One source", "Two sources"]]
    lab = {"synth": "Synthetic", "datasim": "DataSim"}
    for dom, o in d["train"].items():
        rows.append([lab[dom]] + [f"{o[M]:.3f}" for M in ("1", "2")])
    t = C.table(sl, 0.4, 3.3, 6.0, rows, [2.8, 1.6, 1.6], size=14, head_fill=col)
    center(t, (1, 2), range(len(rows)))
    dt = _tally_1222(d, "du_vs_tuned")
    bl(sl, 6.8, 3.3, 6.2, 3.8, [
        ("Anchor:", "zero coefficients give MFOCUSS tuned exactly."),
        ("Before:", "the anchor was MFOCUSS with Hof's λ, p schedule."),
        ("Training:", "CMA-ES, warm-started from the 20 Dec DU."),
        ("Below 1:", "DU beats its anchor on validation."),
        ("Bench:", f"beats {dt['beats']}, ties {dt['ties']}, trails {dt['trails']} against MFOCUSS tuned."),
        ("One source:", "DU's own output ties its anchor. A start from the old DU's schedule "
                        f"scored {d['lever']['reanchored_synth']:.3f} vs {d['lever']['first_pass']['synth']:.3f} "
                        "(synthetic); not adopted.")],
       size=15, gap=3)


def s_explorer_1222(b, d):
    from PIL import Image
    sl = part_slide(b, "consider", "See it in the Explorer: tuned λ, p and DU's layers", 4, 5)
    y = 1.1
    for f in GUI_SHOTS_1222:
        path = FIGD / f"2026-12-22_{f}.png"
        C.pic(sl, str(path), 0.35, y, w=SHOT_W_1222)
        with Image.open(path) as im:
            y += SHOT_W_1222 * im.height / im.width + SHOT_GAP_1222
    gui = d["checks"]["gui"]
    x = 0.35 + SHOT_W_1222 + 0.3
    bl(sl, x, 1.2, B.SLIDE_W - 0.4 - x, 5.9, [
        ("Where:", "Estimator tab, step Output, sub-step a."),
        ("Top:", "MFOCUSS tuned: one λ̂ and one p̂ in every layer."),
        ("Bottom:", "DU-MFOCUSS moves λ_k, p_k; dotted, hollow ✧: its anchor."),
        ("Switches:", "estimator tree or net; MFOCUSS's λ model rule or threshold."),
        ("Checked:", ", ".join(f"{j} {v}" for j, v in gui) + " (gui-check rounds).")], size=15, gap=3)


def s_regress_1222(b, d):
    sl = part_slide(b, "consider", "A nightly regression check", 5, 5)
    col = B.THEMES["Overview"][0]
    flow_1222(sl, 0.4, 1.3, 2.85, 1.55, 0.35, [
        ("1. You approve", "the repo is good: store the golden"),
        ("2. Golden", "120 bench scenes, every row"),
        ("3. Each night", "the same scenes, 02:30, on the CPU"),
        ("4. Compare", "estimates, GOSPA, MAP, inputs")], col)
    rows = [["Verdict", "Meaning"], ["PASS", "nothing changed"],
            ["INTENDED", "only registered rows changed; shows what each did"],
            ["UNEXPECTED", "another row changed: a mistake to find"],
            ["NO_GOLDEN", "no golden stored yet"], ["ERROR", "the run crashed"]]
    C.table(sl, 0.4, 3.3, 7.0, rows, [1.9, 5.1], size=14, head_fill=col)
    rg = d["regress"]
    bl(sl, 7.8, 3.3, 5.2, 3.8, [
        ("Designed change:", "register its rows first (regress.py intend)."),
        ("Report:", "data/regress/LATEST.md, one line per night in history.csv."),
        ("Now:", ("golden stored" if rg["golden"] else "the golden waits for your approval")
                 + (f"; last run {rg['last']}." if rg["last"] else ".")),
        ("Nightly task:", "installed after the golden.")], size=15, gap=3)


def s_fit_1222(b, d):
    sl = part_slide(b, "tables", "Table 1: choosing λ and p, validation scenes [GOSPA, deg]", 1, 2)
    F = d["fit"]
    lab = {"synth": "Synthetic", "datasim": "DataSim"}
    for k, dom in enumerate(("synth", "datasim")):
        x = 0.4 + k * 6.35
        rows = [[lab[dom]] + [C.SCEN_LAB[s] for s in LP_SCEN_1222]]
        keep = [r for r in LP_ROWS_1222 if r != LP_ORACLE_1222]
        for r in LP_ROWS_1222:
            rows.append([LP_ROWS_1222[r]] + [f"{F['val'][dom][r][s]['gospa']:.2f}" for s in LP_SCEN_1222])
        t = C.table(sl, x, 1.2, 6.1, rows, [1.6, 0.9, 0.9, 0.9, 0.9, 0.9], size=12, head_fill=B.THEMES["Results"][0])
        center(t, range(1, 6), range(len(rows)))
        for j, s in enumerate(LP_SCEN_1222, 1):
            ii = [i for i, r in enumerate(LP_ROWS_1222, 1) if r != LP_ORACLE_1222]
            v = [round(F["val"][dom][r][s]["gospa"], 2) for r in keep]
            heat(t, [(i, j) for i in ii], v)
            for i, x in zip(ii, v):                 # the column's lowest choice in bold
                t.cell(i, j).text_frame.paragraphs[0].font.bold = x == min(v)
    n = F["val"]["synth"]["net"]
    C.label(sl, 0.4, 4.0, 12.5, 1.2,
            "Validation scenes: held out of the fit; " + ", ".join(f"{C.SCEN_LAB[s]} {n[s]['n']}" for s in LP_SCEN_1222)
            + " (synthetic). Colour: best green, worst red, per column; per-scene best is a floor, not a choice.\n"
            f"Mean over both domains' scene types: tree {F['mean']['tree']:.2f}°, net {F['mean']['net']:.2f}°; "
            f"the net wins unless the tree is better by more than {F['settings']['tie_rel']:.0%}.",
            size=12, align=PP_ALIGN.LEFT)


def s_bench_1222(b, d):
    T = d["bench"]
    sl = part_slide(b, "tables", "Table 2: the bench's MFOCUSS rows, 20 Dec → today [GOSPA, deg]", 2, 2)
    sym = {"beats": "▼", "ties with": "=", "trails": "▲"}
    word = lambda w: w.replace(" with", "")
    rows = [["Scenario", "Train → test", "MFOCUSS + ML refine", "", "MFOCUSS tuned + ML refine", "vs MFOCUSS",
             "DU-MFOCUSS", "", "DU vs tuned"]]
    for k, c in enumerate(T["cells"]):
        rows.append([c["scen"] if k % len(T["cols"]) == 0 else "", c["col"],
                     f"{c['before']['MFOCUSS']:.2f} → {c['now']['MFOCUSS']:.2f}", sym[c["vs_before"]["MFOCUSS"]],
                     f"{c['now']['MFOCUSS tuned']:.2f}", word(c["tuned_vs_mf"]),
                     f"{c['before']['DU-MFOCUSS']:.2f} → {c['now']['DU-MFOCUSS']:.2f}", sym[c["vs_before"]["DU-MFOCUSS"]],
                     word(c["du_vs_tuned"])])
    t = C.table(sl, 0.4, 1.15, 12.5, rows, [1.5, 1.4, 1.9, 0.5, 1.9, 1.3, 1.9, 0.5, 1.6], size=12,
                head_fill=B.THEMES["Results"][0])
    center(t, range(2, 9), range(len(rows)))
    paint = lambda cell, w: (setattr(cell.text_frame.paragraphs[0].font, "bold", w != "ties with"),
                             setattr(cell.text_frame.paragraphs[0].font.color, "rgb",
                                     B.COL_OK if w == "beats" else B.COL_WARN if w == "trails" else B.COL_TEXT))
    for i, c in enumerate(T["cells"], 1):
        t.rows[i].height = Inches(0.3)
        paint(t.cell(i, 3), c["vs_before"]["MFOCUSS"])
        paint(t.cell(i, 5), c["tuned_vs_mf"])
        paint(t.cell(i, 7), c["vs_before"]["DU-MFOCUSS"])
        paint(t.cell(i, 8), c["du_vs_tuned"])
    nc = len(T["cols"])
    for k in range(len(T["cells"]) // nc):
        r = 1 + k * nc
        t.cell(r, 0).merge(t.cell(r + nc - 1, 0))
        t.cell(r, 0).vertical_anchor = MSO_ANCHOR.MIDDLE
    C.label(sl, 0.4, 6.45, 12.5, 0.8, f"▼ lower (better) than on 20 Dec, = tie, ▲ higher; beats / ties / trails: "
            f"paired bootstrap, {T['boot']:,} resamples, 95 %. Same 400 scenes per cell.\n"
            "MFOCUSS's own output changed on one source only (Hof's rule replaced the table): "
            + ", ".join(f"{c['before']['MFOCUSS (Hof raw)']:.2f} → {c['now']['MFOCUSS (Hof raw)']:.2f}°"
                        for c in T["cells"][:nc])
            + ". The ML refinement then ends at the same fit.", size=12, align=PP_ALIGN.LEFT)


def s_open_1222(b, d):
    sl = part_slide(b, "bottom", "Open items and where to look", None, None)
    bl(sl, 0.5, 1.2, 6.2, 5.5, [
        ("Golden:", "store it once you approve the repo."),
        ("Nightly:", "install the task after the golden."),
        ("Next batch:", "after the next major progress.")], size=17)
    C.table(sl, 7.0, 1.2, 5.9, [["Deeper", "Where"],
                                ["The rule, the estimators", "algorithm deck: MFOCUSS, MFOCUSS tuned"],
                                ["Per scene", "DoA Explorer: MFOCUSS tuned, step Output"],
                                ["Scripts", "deck/mf_lp_sweep.py, deck/mf_lp_fit.py"],
                                ["Regression", "regress/README.md"]], [1.9, 4.0], size=13,
            head_fill=B.THEMES["Final"][0])


BATCHES = [dict(date="2026-12-17", title="Where we stand", data=data_1217, bottom=bottom_1217, oneline=oneline_1217,
                slides=[s_compare_1217, s_timeline_1217, s_lite_1217, s_pilots_1217,
                        s_rank_1217, s_cells_1217, s_pilot_bench_1217, s_open_1217]),
           dict(date="2026-12-20", title="DU-MFOCUSS: λ and p inside (0, 1)", data=data_1220, bottom=bottom_1220,
                oneline=oneline_1220,
                slides=[s_bounds_1220, s_sweep_1220, s_converge_1220, s_explorer_1220, s_bench_1220, s_open_1220]),
           dict(date="2026-12-22", title="MFOCUSS: λ and p per scene", data=data_1222, bottom=bottom_1222,
                oneline=oneline_1222,
                slides=[s_rule_1222, s_estimators_1222, s_du_1222, s_explorer_1222, s_regress_1222, s_fit_1222, s_bench_1222,
                        s_open_1222])]


# ---------------------------------------------------------------- front slides and the batch frame
def snapshot(b):
    """The batch's numbers: computed once, then read from its frozen file."""
    f = SNAP / f"{b['date']}.json"
    if not f.exists():
        SNAP.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(b["data"](), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"FROZE {f}")
    return json.loads(f.read_text(encoding="utf-8"))


def s_title(b, d):
    sl = B.prs.slides.add_slide(B.prs.slide_layouts[6])
    bg = sl.shapes.add_shape(1, 0, 0, B.prs.slide_width, B.prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = B.THEMES["Overview"][0]; bg.line.fill.background()
    light = RGBColor(0xDD, 0xE8, 0xF5)
    B._add_text(sl, 0.8, 2.2, 11.7, 1.0, "DoA AI: progress", size=44, bold=True, color=WHITE)
    B._add_text(sl, 0.8, 3.3, 11.7, 0.6, "The bottom line, how we got there, and the numbers", size=24, color=light)
    B._add_text(sl, 0.8, 4.3, 11.7, 0.5, pretty(b["date"]), size=22, bold=True, color=WHITE)
    st = d["setup"]
    B._add_text(sl, 0.8, 5.0, 11.7, 0.5, f"{st['n_el']}-element array · {st['t_snap']} snapshots · one or two sources · "
                f"{len(BATCHES)} batch{'es' if len(BATCHES) > 1 else ''} so far", size=16, color=light)


def s_howto(spans, snaps):
    sl = C.slide("How to read this deck", "Overview", "One batch of slides per major progress, in date order")
    for k, key in enumerate(("bottom", "consider", "tables")):
        name, theme, what = PART[key]
        x = 0.4 + k * 4.2
        B._add_card(sl, x, 1.2, 4.0, 1.25, fill=B.COL_CARD_BG, line=B.THEMES[theme][0])
        bar = sl.shapes.add_shape(1, Inches(x), Inches(1.2), Inches(0.18), Inches(1.25))
        bar.fill.solid(); bar.fill.fore_color.rgb = B.THEMES[theme][0]; bar.line.fill.background()
        B._add_text(sl, x + 0.35, 1.3, 3.5, 0.5, f"{k + 1}. {name}", size=20, bold=True, color=B.THEMES[theme][0])
        B._add_text(sl, x + 0.35, 1.85, 3.5, 0.5, what, size=16, color=B.COL_TEXT)
    rows = [["Date", "Batch", "Slides", "Bottom line in one line"]]
    for b, (a, z) in zip(BATCHES, spans):
        rows.append([pretty(b["date"]), b["title"], f"{a}–{z}", b["oneline"](snaps[b["date"]])])
    C.table(sl, 0.4, 2.8, 12.5, rows, [1.9, 2.4, 1.1, 7.1], size=15, head_fill=B.THEMES["Overview"][0])
    bl(sl, 0.5, 4.4, 12.3, 2.7, [
        ("Colour:", "each slide's title bar shows its part; the line below the title names the batch's date."),
        ("Front:", "slide 3 is always the newest bottom line."),
        ("Frozen:", "an old batch keeps the numbers of its date; a newer batch shows what changed."),
        ("GOSPA:", "angle error in degrees, with misses counted; lower is better.")], size=17)


def s_bottom(b, d, front):
    title = "Bottom line now" if front else "Bottom line"
    sl = part_slide(b, "bottom", title)
    items = b["bottom"](d)
    col = B.THEMES["Final"][0]
    ncol, w, h = 2, 6.1, 1.6
    for k, (head, txt) in enumerate(items):
        x, y = 0.4 + (k % ncol) * (w + 0.3), 1.2 + (k // ncol) * (h + 0.2)
        B._add_card(sl, x, y, w, h, fill=B.COL_CARD_BG, line=col)
        B._add_text(sl, x + 0.15, y + 0.1, 0.6, 0.6, str(k + 1), size=28, bold=True, color=col,
                    align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        B._add_text(sl, x + 0.85, y + 0.12, w - 1.0, 0.45, head, size=19, bold=True, color=B.COL_TEXT)
        B._add_text(sl, x + 0.85, y + 0.6, w - 1.0, h - 0.7, txt, size=15, color=B.COL_TEXT)


def s_divider(b, k, n_slides, front_bottom):
    sl = B.prs.slides.add_slide(B.prs.slide_layouts[6])
    bg = sl.shapes.add_shape(1, 0, 0, B.prs.slide_width, B.prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = B.THEMES["Results"][0]; bg.line.fill.background()
    B._add_text(sl, 0.8, 2.2, 11.7, 0.6, f"Batch {k}", size=22, color=RGBColor(0xDD, 0xE8, 0xF5))
    B._add_text(sl, 0.8, 2.8, 11.7, 1.0, pretty(b["date"]), size=44, bold=True, color=WHITE)
    B._add_text(sl, 0.8, 3.9, 11.7, 0.6, b["title"], size=26, color=WHITE)
    parts = ", ".join(f"{v} {PART[p][0].lower()}" for p, v in n_slides.items() if v)
    B._add_text(sl, 0.8, 4.8, 11.7, 0.5, f"{parts}" + (f"; its bottom line is slide {front_bottom}." if front_bottom else "."),
                size=16, color=RGBColor(0xDD, 0xE8, 0xF5))


def main():
    snaps = {b["date"]: snapshot(b) for b in BATCHES}
    new = BATCHES[-1]
    FRONT = 3                                                  # title, how to read, bottom line now
    spans, n = [], FRONT
    for b in BATCHES:                                          # each batch: divider, (bottom line), its slides
        size = 1 + (0 if b is new else 1) + len(b["slides"])
        spans.append((n + 1, n + size)); n += size
    B.prs = Presentation()
    B.prs.slide_width, B.prs.slide_height = Inches(B.SLIDE_W), Inches(B.SLIDE_H)
    s_title(new, snaps[new["date"]])
    s_howto(spans, snaps)
    s_bottom(new, snaps[new["date"]], front=True)
    for k, b in enumerate(BATCHES, 1):
        d = snaps[b["date"]]
        kinds = [f.__name__ for f in b["slides"]]
        n_slides = {"consider": sum(1 for f in b["slides"] if f in CONSIDER),
                    "tables": sum(1 for f in b["slides"] if f in TABLES)}
        s_divider(b, k, n_slides, 3 if b is new else None)
        if b is not new:
            s_bottom(b, d, front=False)
        for f in b["slides"]:
            f(b, d)
        assert len(B.prs.slides) == spans[k - 1][1], (kinds, len(B.prs.slides), spans[k - 1])
    total = len(B.prs.slides)
    for i, sl in enumerate(B.prs.slides, 1):
        if i > 1:
            col = pptx_runs.readable(sl, 12.75, 7.25, B.COL_SUB, B.COL_SUB_ON_DARK)   # light on dark dividers
            B._add_text(sl, 12.3, 7.1, 0.9, 0.3, f"{i} / {total}", size=FOOT_SIZE, color=col, align=PP_ALIGN.RIGHT)
    FIGD.mkdir(parents=True, exist_ok=True)
    out = OUT
    pptx_runs.run_level_fonts(B.prs)   # every viewer: paragraph defaults onto the runs
    try:                                                       # a stale ~$ lock file is not a lock: try the deck itself
        B.prs.save(str(out))
    except PermissionError:                                    # open in PowerPoint: leave it, save a preview
        out = FIGD / "preview.pptx"
        B.prs.save(str(out))
    print(f"SAVED {out} ({total} slides)")


CONSIDER = {s_compare_1217, s_timeline_1217, s_lite_1217, s_pilots_1217,
            s_bounds_1220, s_sweep_1220, s_converge_1220, s_explorer_1220,
            s_rule_1222, s_estimators_1222, s_du_1222, s_explorer_1222, s_regress_1222}
TABLES = {s_rank_1217, s_cells_1217, s_pilot_bench_1217, s_bench_1220, s_fit_1222, s_bench_1222}

if __name__ == "__main__":
    main()
