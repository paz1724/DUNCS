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
import sys, json, subprocess, datetime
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
    rows = list(I.RANK)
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
    ["15 Oct", "One source far above the bound", "SNR per element, as Hof's simulation", "One source at the bound"],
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
            "baseline, Hof's MFOCUSS with no refinement.\nBelow the bound? It binds unbiased estimators only; trained "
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


BATCHES = [dict(date="2026-12-17", title="Where we stand", data=data_1217, bottom=bottom_1217, oneline=oneline_1217,
                slides=[s_compare_1217, s_timeline_1217, s_lite_1217, s_pilots_1217,
                        s_rank_1217, s_cells_1217, s_pilot_bench_1217, s_open_1217])]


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
            B._add_text(sl, 12.3, 7.1, 0.9, 0.3, f"{i} / {total}", size=FOOT_SIZE, color=B.COL_SUB, align=PP_ALIGN.RIGHT)
    lock = OUT.parent / f"~${OUT.name}"
    out = FIGD / "preview.pptx" if lock.exists() else OUT
    FIGD.mkdir(parents=True, exist_ok=True)
    B.prs.save(str(out))
    print(f"SAVED {out} ({total} slides)")


CONSIDER = {s_compare_1217, s_timeline_1217, s_lite_1217, s_pilots_1217}
TABLES = {s_rank_1217, s_cells_1217, s_pilot_bench_1217}

if __name__ == "__main__":
    main()
