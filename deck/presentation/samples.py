"""Sample slides for DOA_AI_Presentation, on the student deck's machinery. Writes only into the scratch folder."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "c:/GitHub/DUNCS/deck"); sys.path.insert(0, "c:/GitHub/DUNCS")
sys.argv = ["samples", "self"]
import build_student_deck as D
import numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE
HERE = Path(__file__).parent
A, B, C, I, IV, SA, PR = D.A, D.B, D.C, D.I, D.IV, D.SA, D.PR
E = SA.E
D.VARIANT = "pres_samples"
S = D.setup(); print("setup", flush=True)
BASICS, STEPS, STEPS_OF = D.content(S); print("content", flush=True)
_btn = D.button
D.button = lambda sl, x, y, w, h, text, key=None, **k: _btn(sl, x, y, w, h, "◀ Map" if text == "◀ Agenda" else text, "map" if key == "agenda" else key, **k)
_draw, _place = D.draw_lines, A.place
def boxed(sl, steps, y, yb, what, more=None):
    """The steps, with a frame around the last equation: the block's result."""
    at = []
    def rec(s, png, x, y0, *a, **k):
        r = _place(s, png, x, y0, *a, **k); at.append((x, y0, *r)); return r
    A.place = rec
    out = _draw(sl, steps, y, yb, what, more)
    A.place = _place
    x, y0, w, h = at[-1]
    fr = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x - 0.09), Inches(y0 - 0.04), Inches(w + 0.18), Inches(h + 0.06))
    fr.name = "Result"; fr.fill.background(); fr.line.color.rgb = B.RGBColor(0xC0, 0x39, 0x2B) if hasattr(B, "RGBColor") else D.RGBColor(0xC0, 0x39, 0x2B)
    fr.line.width = Pt(2.25); fr.shadow.inherit = False
    return out
SCN = [("single", "One source"), ("reuse15", "Two sources, 15° or more"), ("reuse25", "Two sources, 25° or more"),
       ("multipath15", "Two paths, 15° or more"), ("multipath25", "Two paths, 25° or more")]
COLS = [c[0] for c in E.COLUMNS]
RAW = IV.RAW_OF[IV.MUSIC_ROW]
g = lambda s, m, k: float(np.mean([C.CELLS[f"{s}|{c}|{m}"][k] for c in COLS]))
SL = dict(rms=0, md=1, map=3, gospa=4)
TR = np.load("c:/GitHub/DUNCS/data/simulations/results/eval_150_traces.npz", allow_pickle=True)
key = lambda s, c, m, e="": f"{s}__{c.replace(chr(0x2192), '-to-')}__{e}{m}"
def found(s, m):
    """Per scene of all three test sets: how many sources were found (the bench's rule), checked against the stored misses."""
    out = []
    for c in COLS:
        er, az = TR[key(s, c, m)], TR[key(s, c, "", "__az")] if key(s, c, "", "__az") in TR.files else TR[f"{s}__{c.replace(chr(0x2192), '-to-')}____az"]
        th = np.full(len(er), 10.0) if az.shape[1] == 1 else np.minimum(10.0, 0.5 * np.abs(np.diff(np.sort(az, 1), axis=1))[:, 0])
        ok = np.abs(np.nan_to_num(er, nan=180.0)) <= th[:, None]
        assert abs(100 * (1 - ok.mean()) - C.CELLS[f"{s}|{c}|{m}"][1]) < 0.51, (s, c, 100 * (1 - ok.mean()), C.CELLS[f"{s}|{c}|{m}"][1])
        out.append(ok.sum(1))
    return np.concatenate(out)

# ---------------------------------------------------------------- figures
def fig_map():
    x = PR.D["x2"]; gt = [-62.1, -39.0]
    H = E.HOF["music"]; raw = H.music(x, 2); fm = np.asarray(H.last_grid), np.asarray(H.last_spectrum)
    F, U = E.mfocuss_hof(), E.mfocuss_tuned("synth"); a1 = F.mfocuss(x, 2); f1 = np.asarray(F.last_grid), np.asarray(F.last_spectrum)
    a2 = U.mfocuss(x, 2); f2 = np.asarray(U.last_grid), np.asarray(U.last_spectrum)
    fit = E.ml_refine_count(x, raw, 2)
    print("map scene: MUSIC", raw, "fixed", a1, "tuned", a2, "fit", fit)
    with plt.rc_context({"font.size": 9, "text.usetex": False}):
        fig, ax = plt.subplots(1, 3, figsize=(10.4, 2.25))
        ax[0].plot(fm[0], fm[1] - fm[1].max(), color="#257de0", marker="o", markevery=90, ms=4); ax[0].set_ylim(-14, 1.5)
        for q in raw: ax[0].plot([q], [np.interp(q, *fm) - fm[1].max()], "v", color="#C0392B", ms=9)
        from scipy.signal import find_peaks
        for (gr, sp), col, mk, lab, dx in ((f1, "#f47230", "s", "one fixed setting", -.25), (f2, "#7A3FB5", "*", "setting fitted to the scene", .25)):
            y = np.nan_to_num(sp - np.nanmax(sp), nan=-300.0, neginf=-300.0); k = [i for i in find_peaks(np.r_[-400, y, -400])[0] - 1 if y[i] > -60]
            print(lab, [(round(float(gr[i]), 1), round(float(y[i]), 1)) for i in k])
            ax[1].vlines(gr[k] + dx, -60, y[k], color=col, lw=1.6); ax[1].plot(gr[k] + dx, y[k], mk, color=col, ms=8 if mk == "*" else 6, label=lab)
        ax[1].set_ylim(-60, 25); ax[1].legend(fontsize=7.5, loc="upper right")
        for j, q in enumerate(gt): ax[2].plot([q, q], [0, 4], ls="--", color="#444444", lw=1)
        for j, q in enumerate(raw): ax[2].plot([q], [2.2], "v", color="#C0392B", ms=10, label="first estimate" if j == 0 else None)
        for j, q in enumerate(fit): ax[2].plot([q], [0.8], "o", color="#1E8449", ms=10, label="after the fit" if j == 0 else None)
        ax[2].set_ylim(0, 4); ax[2].set_yticks([]); ax[2].legend(fontsize=7.5, loc="upper right")
        for a in ax:
            a.set_xlabel("angle [deg]"); a.grid(alpha=.3); a.set_xlim(-85, 85)
            if a is not ax[2]:
                a.set_ylabel("[dB]")
                for q in gt: a.axvline(q, ls="--", color="#444444", lw=1)
        ax[2].set_xlim(-78, -18); ax[1].set_xlim(-78, -18)
        fig.tight_layout(w_pad=2.2); p = IV.FIGD / "pres_map.png"; fig.savefig(p, dpi=200); plt.close(fig)
    return p
def fig_scatter(m):
    from scipy.optimize import linear_sum_assignment as lsa
    with plt.rc_context({"font.size": 10, "text.usetex": False}):
        fig, ax = plt.subplots(figsize=(4.7, 4.1))
        ax.plot([-75, 75], [-75, 75], color="#888888", lw=1)
        for s, lab, col, mk in (("single", "one source", "#257de0", "o"), ("reuse15", "two sources", "#f47230", "s"), ("multipath15", "two paths", "#00875a", "^")):
            c = COLS[0]; est, az = TR[key(s, c, m, "__est__")], TR[f"{s}__{c.replace(chr(0x2192), '-to-')}____az"]
            X, Y = [], []
            for e, t in zip(est[:150], az[:150]):
                e = e[np.isfinite(e)]
                if len(e):
                    i, j = lsa(np.abs(t[:, None] - e[None])); X += list(t[i]); Y += list(e[j])
            ax.plot(X, Y, mk, color=col, ms=5, mfc="none" if mk != "o" else col, mew=1.1, ls="none", label=lab, alpha=.8)
        ax.set_xlim(-72, 72); ax.set_ylim(-72, 72); ax.set_aspect("equal"); ax.grid(alpha=.3)
        ax.set_xlabel("true angle [deg]"); ax.set_ylabel("MUSIC's angle [deg]"); ax.legend(fontsize=8.5, loc="upper left")
        fig.tight_layout(); p = IV.FIGD / "pres_scatter.png"; fig.savefig(p, dpi=200); plt.close(fig)
    return p
def fig_found(m):
    M = []
    for s, _ in SCN[1:]:
        f = found(s, m); M.append([100 * np.mean(f == k) for k in (2, 1, 0)])
    M = np.array(M)
    with plt.rc_context({"font.size": 10, "text.usetex": False}):
        fig, ax = plt.subplots(figsize=(6.3, 2.15)); ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(3), ["both found", "one found", "none found"]); ax.set_yticks(range(4), [n.replace(" or more", "+") for _, n in SCN[1:]]); ax.xaxis.tick_top()
        for i in range(4):
            for j in range(3): ax.text(j, i, f"{M[i, j]:.0f} %", ha="center", va="center", color="white" if M[i, j] > 55 else "#1C2129", fontsize=11)
        fig.tight_layout(); p = IV.FIGD / "pres_found.png"; fig.savefig(p, dpi=200); plt.close(fig)
    return p, M

def pic(sl, p, x, y, w):
    from PIL import Image
    with Image.open(p) as im: h = w * im.size[1] / im.size[0]
    sl.shapes.add_picture(str(p), Inches(x), Inches(y), Inches(w), Inches(h)); return h

# ---------------------------------------------------------------- slides
def s_map():
    D.CUR.update(no="", name="The system map", theme="Overview", key="basics")
    sl = D.new("From one short recording to the angles: click a block to open it", no="", key="map")
    blue, ora, gre = (B.THEMES[k][0] for k in ("Background", "Results", "Final"))
    y, h = 1.45, 0.95
    A.text(sl, 0.4, y + 0.1, 1.9, 0.8, "Recording X,\nnumber of sources M", size=13)
    _btn(sl, 2.75, y, 3.0, h, "1  First estimate", "first", col=blue, on=True, pt=18)
    _btn(sl, 7.0, y, 3.0, h, "3  Final fit", "fit", col=gre, on=True, pt=18)
    _btn(sl, 2.75, 3.05, 3.0, 0.7, "2  The settings λ and p", "lp", col=ora, on=True, pt=15)
    A.text(sl, 11.25, y + 0.29, 1.8, 0.5, "Final angles", size=15, bold=True)
    for a, b in (((2.2, y + h / 2), (2.72, y + h / 2)), ((5.8, y + h / 2), (6.97, y + h / 2)), ((10.05, y + h / 2), (11.2, y + h / 2)), ((4.25, 3.03), (4.25, 2.43))):
        B._arrow(sl, *a, *b, blue)
    A.text(sl, 5.72, y + 0.5, 1.35, 0.3, "start angles", size=11, color=A.COL_SUB)
    A.text(sl, 2.75, 2.45, 1.4, 0.3, "10 methods", size=12, color=A.COL_SUB)
    A.text(sl, 7.0, 2.45, 3.4, 0.3, "4 ways to finish", size=12, color=A.COL_SUB)
    A.text(sl, 5.9, 3.2, 3.2, 0.4, "only for the MFOCUSS family", size=12, color=A.COL_SUB)
    hh = pic(sl, fig_map(), 0.5, 3.95, 10.2)
    A.text(sl, 1.2, 3.95 + hh - 0.02, 3.2, 0.3, "Block 1: MUSIC sees one peak, not two", size=11, color=A.COL_SUB)
    A.text(sl, 4.6, 3.95 + hh - 0.02, 3.2, 0.3, "Block 2: MFOCUSS with two settings", size=11, color=A.COL_SUB)
    A.text(sl, 7.9, 3.95 + hh - 0.02, 3.2, 0.3, "Block 3: the fit finds both sources", size=11, color=A.COL_SUB)
    for i, (t, k) in enumerate((("Contents", "toc"), ("The problem", "problem"), ("Results and choice", "result"), ("Appendix", "app"))):
        _btn(sl, 11.0, 3.95 + 0.52 * i, 2.0, 0.42, t, k, col=blue, pt=12)
    A.bullets(sl, 0.4, 6.42, 12.4, 1.0, [("Our choice:", "DoAFormer-Lite for block 1, and the MAP fit for block 3. It does not need block 2."),
                                        ("Plots:", "one real two-path scene. Dashed lines show the true angles.")], size=14)
def s_first():
    D.CUR.update(no="1", name="First estimate", theme="Background", c=0)
    sl = D.new("The methods we compared: click one to open it", key="first")
    fam = [("Search the angles directly", [("Beamscan", ""), ("Joint ML search", ""), ("Alternating projection", "")], "steer beams, or fit every pair"),
           ("Draw a sharper map", [("MUSIC", ""), ("MFOCUSS", ""), ("IAA", "")], "then read the highest peaks"),
           ("Learn from examples", [("DU-MFOCUSS", ""), ("SubspaceNet", ""), ("DoAFormer", ""), ("DoAFormer-Lite", ""), ("DoA-Swin (dropped)", "")], "a network proposes the angles")]
    ID = {"Beamscan": "ml", "Joint ML search": "ml2d", "Alternating projection": "mlap", "MUSIC": "music", "MFOCUSS": "mfocuss", "IAA": "iaa", "DU-MFOCUSS": "du",
          "SubspaceNet": "ssn", "DoAFormer": "dfm", "DoAFormer-Lite": "lite", "DoA-Swin (dropped)": "swin"}
    for i, (t, ms, w) in enumerate(fam):
        y = 1.35 + 1.6 * i
        A.text(sl, 0.4, y, 3.2, 0.4, t, size=17, bold=True, color=B.THEMES["Background"][0]); A.text(sl, 0.4, y + 0.38, 3.2, 0.4, w, size=13, color=A.COL_SUB)
        for j, (n, _) in enumerate(ms):
            _btn(sl, 3.7 + 1.87 * j, y, 1.75, 0.62, n, None, col=B.THEMES["Background"][0], on=n == "DoAFormer-Lite", pt=13)
            one = D.TX.ONE_LINE.get(ID[n]); print(n, "|", one)
            if one: D.para(sl, 3.66 + 1.87 * j, y + 0.65, 1.86, 0.75, one, 11.5, A.COL_SUB)
    _btn(sl, 3.7, 6.2, 3.6, 0.6, "Which is best? The scores ▸", "trade", col=B.THEMES["Results"][0], pt=14)
    _btn(sl, 7.5, 6.2, 4.2, 0.6, "Cost, memory and effort ▸", "trade", col=B.THEMES["Results"][0], pt=14)
def s_step():
    D.CUR.update(no="3.1", name=D.NAME_OF["ref"][0], theme="Final", c=2, key="ref"); D.blocks_txt = lambda on, f=D.blocks_txt: f(on).replace("Block", "Part")
    D.draw_lines = boxed
    n0 = len(B.prs.slides)
    p = next(q for _, q in STEPS["ref"] if q["id"] == "climb")
    D.topic_slides("ref", p, S["ref"])
    D.draw_lines = _draw
def s_perf():
    m = RAW
    D.CUR.update(no="1.4", name="MUSIC", theme="Background", c=6, key="music")
    sl = D.new("Performance: what MUSIC finds on its own", key="perf")
    rows = [["Test scenes", "GOSPA °", "MAP score %", "RMS °", "Missed %"]] + [[n, *(f"{g(s, m, SL[k]):.{d}f}" for k, d in (("gospa", 2), ("map", 0), ("rms", 2), ("md", 0)))] for s, n in SCN]
    IV.heat_table(sl, 0.4, 1.25, 7.7, rows, [3.0, 1.1, 1.4, 1.0, 1.2], [(1, True, 2), (2, False, 0), (3, True, 2), (4, True, 0)], size=13, head_fill=B.THEMES["Results"][0])
    p, M = fig_found(m)
    A.text(sl, 0.32, 3.5, 7.7, 0.32, "How many of the two sources did it find?", size=15, bold=True, color=B.THEMES["Background"][0])
    h = pic(sl, p, 0.5, 3.82, 6.9)
    A.bullets(sl, 0.35, 3.82 + h + 0.02, 7.9, 1.25, [("Good:", "one source, and independent sources far apart."),
              ("Weak:", f"two paths. It finds both in only {M[2, 0]:.0f} to {M[3, 0]:.0f} % of these scenes."),
              ("Next:", "the final fit (block 3) adds the missing sources.")], size=14)
    h2 = pic(sl, fig_scatter(m), 8.35, 1.2, 4.75)
    D.para(sl, 8.4, 1.2 + h2 + 0.02, 4.7, 0.5, "150 scenes of each kind. A perfect angle lies on the gray line.", 12, A.COL_SUB)
    A.bullets(sl, 8.35, 6.0, 4.75, 1.3, [("Read:", "GOSPA, RMS and Missed: lower is better."), ("RMS", "counts only the sources it found.")], size=13)
    print("found matrix", M.round(1).tolist())
def s_trade():
    D.CUR.update(no="1", name="First estimate", theme="Results", c=20, key="basics")
    sl = D.new("Which method is best? Accuracy, cost and effort", key="trade")
    raw = {m: (IV.g2(IV.RAW_OF[m]) if m in IV.RAW_OF else IV.pair(m)) for m in I.RANK}; raw[IV.LITE] = IV.la2("mu")
    fx = {IV.ML_BS: r"$GNT$", IV.ML_2D: r"$G^2N$", IV.MUSIC_ROW: r"$GN^2+N^3$", IV.BASE: r"$K\,GN^2$", IV.MFT: r"$K\,GN^2$", IV.IAA: r"$K\,G^2N$",
          IV.DU: r"$K\,GN^2$", IV.SSN: r"network $+\;GN^2+N^3$", IV.DFM: "network only", IV.LITE: "network only"}
    note = {IV.ML_BS: "merges close sources", IV.ML_2D: "slow: tries every pair", IV.MUSIC_ROW: "fails on two paths", IV.BASE: "one fixed setting for all scenes",
            IV.MFT: "needs its small network", IV.IAA: "slowest as coded, wide peaks", IV.DU: "needs training and MFOCUSS", IV.SSN: "needs training and a peak search",
            IV.DFM: "largest memory", IV.LITE: "needs the final fit"}
    order = sorted((m for m in I.RANK if m in IV.TKEY), key=raw.get); W = [0.5, 2.35, 1.3, 1.25, 1.35, 2.35, 1.2, 2.3]
    rows = [["#", "Method", "GOSPA °", "Time ms", "Memory kB", "Work grows with", "Training", "Main weakness"]]
    for i, m in enumerate(order, 1):
        kb = IV.kb(IV.WEIGHTS[m]) if m in IV.WEIGHTS else (IV.kb(324) if m == IV.MFT else None)
        rows.append([str(i), IV.NAME(m).split(" + ")[0], f"{raw[m]:.2f}", f"{IV.ms(m):.1f}", "–" if kb is None else f"{kb:.1f}", "", "yes" if m in (*IV.WEIGHTS, IV.MFT) else "no", note[m]])
    t = IV.heat_table(sl, 0.35, 1.2, 12.6, rows, W, [(2, True, 2), (3, True, 1)], size=12, head_fill=B.THEMES["Results"][0], row_h=0.42)
    for i, m in enumerate(order, 1): _place(sl, A.tex_png(fx[m], 12), 0.35 + sum(W[:5]) + 0.1, 1.2 + 0.42 * i + 0.1, W[5] - 0.15)
    y = D.legend(sl, ["N", "T", "G", "K"], n=2, what="trade")
    A.bullets(sl, 0.35, 5.88, 12.5, y - 5.9, [("Score:", "two sources, average of 12 test settings, before the final fit."), ("Time:", "one scene, with the final fit included.")], size=13)
    print("raw", {IV.NAME(m): round(raw[m], 2) for m in order})
for f in (s_map, s_first, s_step, s_perf, s_trade):
    try: f(); print(f.__name__, len(B.prs.slides), flush=True)
    except Exception:
        import traceback; traceback.print_exc(file=sys.stdout); D.draw_lines, A.place = _draw, _place
for sh, k in IV.LINKS:
    if k in IV.ANCH and IV.ANCH[k] is not None:
        try: sh.click_action.target_slide = IV.ANCH[k]
        except Exception as e: print("link", k, e)
hits, n = IV._san_pass(B.prs); print("leaks", len(hits), hits[:5])
B.prs.save(HERE / "samples.pptx"); print("SAVED", len(B.prs.slides)); [print("LAYOUT", q) for q in D.NOFIT[-8:]]
