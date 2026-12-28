"""Full interview deck only: the deep dives after the equation slides.

Two kinds of slide, each right after its parent (the pitch's three equation slides link to theirs):
  steps: the equation in numbered steps. The size of each term is in gray at its bottom right, the step's purpose on the right,
         and a gray where-line names each new symbol: meaning [size; units; value in this scene].
  form:  how the step's matrices and maps are formed, plotted from the real run (interview_deep_data.py).
Numbers come from the data, never typed; sizes from interview_sizes.py. The builder calls init(), then after(key) after
each parent slide, then finish() before it resolves its links.
"""
import hashlib
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.texmanager import TexManager
from PIL import Image
from pptx.util import Inches

import interview_deep_data as DD
import interview_sizes as ZS

IV = A = B = None                 # the builder module, the algorithm deck, the base deck (init)
D = DIM = SZ = None               # the real-run data, its sizes, the Size text per symbol
FIGD = None
GRAY = "5B6370"                   # sizes and where-lines
EQ_PT, WHERE_PT, PURP_PT, FEQ_PT, FBUL_PT = 15, 10.5, 12, 13, 12
LCOL_X, LCOL_W = 0.4, 7.95        # steps: equation and where-line
PCOL_X, PCOL_W = 8.6, 4.35        # steps: purpose
ROW_GAP = 0.16
FIG_X, FIG_W, FIG_H = 0.35, 8.25, 5.2      # form: the figure (in), at FIG_DPI
FR_X, FR_W = 8.8, 4.2             # form: the right column
FIG_DPI = 200
CM = 2.54
CLIP = 60.0                       # cost surfaces: values above min + CLIP are drawn at CLIP
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#008a17", "#ee7fac", "#ec4647"]
MK = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK = "#1C2129"
RC = {"font.size": 10, "axes.titlesize": 10, "legend.fontsize": 8, "axes.grid": False}
SPECS = {}                        # parent key -> [deep-dive specs]
DONE = {}                         # deep-dive id -> its first slide
MARKS = {}                        # Part A slide name -> slide, for the forward links
A_LINKS = {"model": "dd_D1_steps", "bench": "dd_D12_steps", "map": "dd_lite5_steps"}
LINK_BOX = (9.35, 0.13, 2.45, 0.36)   # "Deep dive" link in the title bar, left of the Agenda link

# symbols only the deep dives show: key -> (tex, meaning, units, size)
DEEP_SYM = {}


def _deep_syms():
    z = DIM
    N, T, M, G, d, dh = z["N"], z["T"], z["M"], z["G"], z["d"], z["dh"]
    mat = lambda rs, cs, r, c: r"$%s\times %s=%d\times%d$" % (rs, cs, r, c)
    S = ZS.SCALAR
    return {
        "dp_alpha": (r"\boldsymbol\alpha", r"source waveforms, column $t$ is $\boldsymbol\alpha_t$", "--", mat("M", "T", M, T)),
        "dp_alpha2": (r"\boldsymbol\alpha'_{2,:}", "the second path's own waveform, before the mix", "--", mat("1", "T", 1, T)),
        "dp_eps": (r"\boldsymbol\varepsilon", r"noise, column $t$ is $\boldsymbol\varepsilon_t$; unit power", "--", mat("N", "T", N, T)),
        "dp_Xi": (r"\boldsymbol\Psi", r"phase noise $e^{j\xi_{nt}}$ per element and snapshot", "--", mat("N", "T", N, T)),
        "dp_snr": (r"\mathrm{SNR}", r"per-element signal-to-noise ratio of the main source", "dB", S),
        "dp_Rn": (r"\check{\mathbf R}", r"$\hat{\mathbf R}/\lVert\hat{\mathbf R}\rVert_F$", "--", mat("N", "N", N, N)),
        "dp_Xn": (r"\check{\mathbf X}", r"$\mathbf X/\lVert\mathbf X\rVert_F$", "--", mat("N", "T", N, T)),
        "dp_H0": (r"\mathbf H_0", "embedded tokens, before the first encoder layer", "--", mat("(N{+}T)", "d", N + T, d)),
        "dp_bin": (r"\mathbf b_{\mathrm{in}}", "bias of the input projection", "--", mat("d", "1", d, 1)),
        "dp_QKV": (r"\mathbf Q_h,\mathbf K_h,\mathbf V_h", r"queries, keys and values of head $h$", "--", mat("(N{+}T)", "d_h", N + T, dh) + " each"),
        "dp_h": (r"h", "attention head", "--", r"index $1..%d$" % z["nh"]),
        "dp_Lh": (r"\mathbf L_h", r"attention logits of head $h$", "--", mat("(N{+}T)", "(N{+}T)", N + T, N + T)),
        "dp_Ah": (r"\mathcal A_h", r"attention weights of head $h$: each row of $\mathbf L_h$ through a softmax", "--",
                  mat("(N{+}T)", "(N{+}T)", N + T, N + T)),
        "dp_WO": (r"\mathbf W_O", "output projection that mixes the heads", "--", mat("d", "d", d, d)),
        "dp_Axh": (r"\mathcal A^{\times}_h", r"decoder cross-attention of head $h$: each query over the tokens", "--",
                   mat("M", "(N{+}T)", M, N + T)),
        "dp_u": (r"u_m,\ u^\sigma_m", r"angle and uncertainty head outputs before squashing", "--", S + " per source"),
        "dp_v0": (r"v_0", "bias of the angle head", "--", S),
        "dp_sm": (r"\operatorname{softmax}", r"$e^{z_i}/\sum_j e^{z_j}$ along a row: positive weights that sum to 1", "--", ZS.OP),
        "dp_sigm": (r"\operatorname{sigmoid}", r"$1/(1+e^{-u})$: maps any number into $(0,1)$", "--", ZS.OP),
        "dp_tr": (r"\operatorname{tr}", "trace: the sum of the diagonal", "--", ZS.OP),
        "dp_diag": (r"\operatorname{diag}", "a diagonal matrix from a vector", "--", ZS.OP),
        "dp_abar": (r"\overline{\lVert\tilde{\mathbf a}\rVert^2}", "mean atom energy over the dictionary", "--", S),
        "dp_Bcos": (r"\mathcal B", r"cosine basis: entry $(k,b)$ is $\cos\frac{\pi b(k-1)}{K-1}$", "--", mat("K", "%d" % z["nb"], z["K"], z["nb"])),
        "dp_b": (r"b", "cosine-basis index", "--", r"index $0..%d$" % (z["nb"] - 1)),
        "dp_chi": (r"\chi", "input scale: sets the snapshots' RMS to the code's level", "--", S),
        "dp_crms": (r"c_{\mathrm{rms}}", "the code's fixed input RMS level", "--", S),
        "dp_Y": (r"\mathbf Y", r"scaled snapshots $\chi\mathbf X$", "--", mat("N", "T", N, T)),
        "dp_I": (r"\mathcal I_k", r"kept atoms in layer $k$: weight above $\gamma_{\mathrm{th}}$", "--", r"$m_k\le G$ atoms"),
        "dp_gth": (r"\gamma_{\mathrm{th}}", "prune threshold on a weight", "--", S),
        "dp_mk": (r"m_k", r"number of kept atoms in layer $k$", "--", S),
        "dp_E": (r"\mathbf E", "all eigenvectors as columns, largest eigenvalue first", "--", mat("N", "N", N, N)),
        "dp_Es": (r"\mathbf E_s", r"signal eigenvectors: the $M$ of largest eigenvalue", "--", mat("N", "M", N, M)),
        "dp_tau": (r"\tau_{\mathrm{wp}}", "weak-peak threshold", "dB", S),
        "dp_th0": (r"\boldsymbol\theta^{(0)}", "the refinement's starting angles", "deg", r"$\le M=%d$ angles" % M),
        "dp_F": (r"F(\boldsymbol\theta)", r"joint fit $\operatorname{tr}[\mathbf P_A\hat{\mathbf R}]$ of the current angles", "power", S),
        "dp_C": (r"\boldsymbol\Omega", r"capped squared errors: entry $(m,\hat m)$ for truth $m$ and estimate $\hat m$", r"deg$^2$",
                 r"$M\times\hat M$"),
        "dp_mh": (r"\hat m", "index of an estimate", "--", r"index $1..\hat M$"),
        "dp_eta_h": (r"\hat\eta", "noise power estimated from the residual", "power", S),
        "dp_G": (r"\mathbf G", r"$\dot{\mathbf A}^H\mathbf P_A^\perp\dot{\mathbf A}$: derivative energy no other source explains",
                 "1/rad$^2$", mat("M", "M", M, M)),
        "dp_Nb": (r"N_{\mathrm b}", "bootstrap resamples", "--", S),
        "dp_cell": (r"\mathcal G", "RMS GOSPA over a cell's scenes", "deg", S),
        "dp_G12": (r"\mathcal G^\star_1,\ \mathcal G^\star_2", r"$\mathcal G$ on one resample: DoAFormer-Lite (1), DoAFormer (2)",
                   "deg", S),
        "dp_Rrow": (r"\check{\mathbf R}_n", r"row $n$ of $\check{\mathbf R}$: token $n$", "--", mat("1", "N", 1, N)),
        "dp_xc": (r"\check{\mathbf x}_t", r"column $t$ of $\check{\mathbf X}$: token $N+t$", "--", mat("N", "1", N, 1)),
        "dp_succ": (r"\succeq", "matrix order: the left side minus the right is positive semidefinite", "--", ZS.OP),
        "dp_Rnot": (r"\mathbf R_{\eta,\bar g}", r"$\mathbf R_\eta$ without atom $g$: what atom $g$ sees as interference", "--",
                    mat("N", "N", N, N)),
        "dp_ahat": (r"\hat\alpha_{g,t}", r"waveform estimate of atom $g$ at snapshot $t$", "--", S),
    }


# --------------------------------------------------------------------------- #
#                               setup and text                                #
# --------------------------------------------------------------------------- #
def init(iv):
    """Load the data, add the deep symbols and their sizes, and draw every figure."""
    global IV, A, B, D, DIM, SZ, FIGD, DEEP_SYM
    IV, A, B = iv, iv.A, iv.B
    D = DD.load()
    DIM = ZS.dims(D)
    SZ = ZS.sizes(D)
    DEEP_SYM = _deep_syms()
    for k, (tex, mean, unit, size) in DEEP_SYM.items():
        assert k not in A.SYM, k
        A.SYM[k] = (tex, mean, unit)
        SZ[k] = size
    by_tex = {}
    for k, (tex, mean, _) in A.SYM.items():                      # one meaning per symbol, deck-wide
        t = tex.replace(" ", "")
        assert k not in DEEP_SYM or t not in by_tex, (k, by_tex.get(t))
        by_tex.setdefault(t, k)
    plt.rcParams["text.latex.preamble"] += r"\usepackage{xcolor}"
    A.legend_tex = legend_tex_sized                                # every legend of the Full deck gains a Size column
    global _SLIDE, _LEGEND, _TEX_PNG
    _TEX_PNG, A.tex_png = A.tex_png, _tex_png                      # gray sizes and where-lines render gray
    _SLIDE, _LEGEND = A.slide, A.legend
    A.slide, A.legend = _slide, _legend                            # a legend too tall continues on the next slide
    A.LEGEND_SPILL = block_spill                                   # ... on the algorithm block slides too (Task 75)
    FIGD = IV.REPO / "data/simulations/Plots/interview/deep"
    FIGD.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGS.items():
        with plt.rc_context(RC):
            fn(FIGD / f"{name}.png")
    for spec in _specs():
        SPECS.setdefault(spec["parent"], []).append(spec)


XROT_N = 8                        # more x tick labels than this (named ones) are drawn vertical
SIZE_CM = 2.6                     # the legends' Size column at most; the meaning column gives up the same width
TEX_PAD_IN = 0.03                 # build_algo_deck.tex_png's pad_inches, on each side of a rendered image
SIZE_PAD_CM = 0.05                # slack on the measured Size text, so no entry wraps by rounding
NOTE_H = 0.32                     # room kept under a legend that continues on the next slide
NOTE_PT = 11
CONT_W = 6.1                      # a continuation slide's legend columns: two side by side
PENDING = []                      # legends that continue on the next slide: dicts made by _spill
SIZE_FONT = r"\small"            # the Size column's type, one step below the legend's
MEANING_TRY_CM = (0.0, 1.5, 3.0)  # Full legend_in: meaning widths tried, this far below the region's width


def size_cm(keys):
    """Natural width of these rows' Size text (cm), at most SIZE_CM: the column is no wider than its text."""
    s = r"\begin{tabular}{@{}l@{}}" + r" \\ ".join(r"{%s %s}" % (SIZE_FONT, SZ[k]) for k in keys) + r"\end{tabular}"
    w, _ = A.tex_size(A.tex_png(s, A.LEG_PT))
    return min(SIZE_CM, round((w - 2 * TEX_PAD_IN) * 2.54 + SIZE_PAD_CM, 2))


def legend_tex_sized(keys, ex, meaning_cm=6.6, ex_cm=3.4, ex_col=True):
    """build_algo_deck.legend_tex with a Size column after the meaning (Full deck only)."""
    scm = size_cm(keys)
    mcm = round(max(A.LEG_MIN_MEANING_CM, meaning_cm - scm), 1)
    p = lambda w: r">{\raggedright\arraybackslash}p{%scm}" % w
    cols = r">{$}l<{$} " + p(mcm) + " " + p(scm) + " l" + (" " + p(ex_cm) if ex_col else "")
    head = (r"\begin{tabular}{%s}" % cols + r"\textbf{Symbol} & \textbf{Meaning} & \textbf{Size} & \textbf{Units}"
            + (r" & \textbf{In the example}" if ex_col else "") + r" \\ \hline ")
    rows = []
    for k in keys:
        sym, mean, unit = A.SYM[k]
        rows.append(r"%s & %s & {%s %s} & %s" % (sym, mean, SIZE_FONT, SZ[k], unit)
                    + (r" & %s" % A.mval(ex.get(k, "--")) if ex_col else "") + r" \\ ")
    return head + " ".join(rows) + r"\end{tabular}"


# ----------------------------------------------------- legends that continue on the next slide
# The Size column makes some legends taller. One that would shrink below MIN_SCALE keeps the rows that
# fit at MIN_SCALE or more; the rest go to a "symbols (continued)" slide made right after it.
def meaning_widths(regs, meaning_cm):
    """Meaning-column widths to try for a legend over regs: the caller's, and ones that fill the narrowest region."""
    w = min(r[2] for r in regs) * 2.54 - A.LEG_FIXED_CM
    return sorted({meaning_cm} | {round(w - d, 1) for d in MEANING_TRY_CM if w - d >= A.LEG_MIN_MEANING_CM})


def short(regions):
    """The regions NOTE_H lower: room for the 'continues' note under whichever part ends lowest."""
    return [(*r[:3], r[3] - NOTE_H) for r in regions]


def spill(sl, keys, ex, fit, scale, **kw):
    """fit(rows) -> (scale, [(png, region)]) on this slide's regions, shortened by NOTE_H. Places the longest
    head of the rows that reads at MIN_SCALE or more, notes it, and queues the rest for the next slide."""
    top = min(len(keys) - 1, int(len(keys) * scale / A.MIN_SCALE) + 2)
    n = next(n for n in range(top, 0, -1) if fit(keys[:n])[0] >= A.MIN_SCALE)
    bottom = None
    for png, (x, y, w, h) in fit(keys[:n])[1]:
        pw, ph = A.place(sl, png, x, y, w, h, what="legend")
        if bottom is None or y + ph > bottom[1]:
            bottom = (x, y + ph + 0.04, w)
    A.text(sl, bottom[0], bottom[1], bottom[2], NOTE_H, "Symbols continue on the next slide ▶",
           size=NOTE_PT, color=A.COL_SUB)
    PENDING.append(dict(at=len(B.prs.slides), keys=keys[n:], ex=ex, kw=kw, title=TITLE[0], theme=TITLE[1],
                        sub=TITLE[2]))


def block_spill(sl, keys, ex, regions):
    """build_algo_deck.block_slide's legend over its regions, continuing on the next slide rather than shrinking below
    MIN_SCALE (the Size column widens it). A region too low for a legend part once the note's room is kept is left out."""
    regs = [r for r in short(regions) if r[3] >= A.LEG_MIN_REGION] or short(regions)[-1:]
    spill(sl, keys, ex, lambda ks: A.legend_split(ks, ex, regs), A.legend_split(keys, ex, regions)[0])


def flush():
    """Make the queued continuation slide: the parent's title, its remaining rows in two columns."""
    while PENDING:
        p = PENDING.pop(0)
        part = dict(IV.PART_OF)[p["at"]]
        sl = IV.new(p["title"] + " (symbols, continued)", p["theme"], p["sub"], part)
        mcm = max(A.LEG_MIN_MEANING_CM, CONT_W * 2.54 - A.LEG_FIXED_CM - (p["kw"].get("ex_cm", 3.4)
                                                                          if p["kw"].get("ex_col", True) else 0))
        kw = dict(p["kw"], meaning_cm=round(mcm, 1))
        H = IV.BOTTOM - IV.TOP - 0.1
        tries = [[(IV.LX, IV.TOP + 0.05, CONT_W, H)],
                 [(IV.LX, IV.TOP + 0.05, CONT_W, H), (IV.LX + CONT_W + A.LEG_GAP, IV.TOP + 0.05, CONT_W, H)]]
        s, parts = max((A.legend_split(p["keys"], p["ex"], r, **kw) for r in tries if len(r) <= len(p["keys"])),
                       key=lambda t: t[0])
        assert s >= A.MIN_SCALE, (p["title"], s)
        A.place_legend(sl, parts)
        A.notes(sl, "Legend continued from the previous slide (Full deck only, deck/interview_deep.py spill).")


TITLE = [None, None, None]        # the slide being built: title, theme, subtitle (for its continuation)


def _slide(title, theme, subtitle=None):
    """build_algo_deck.slide, after making any queued continuation slide."""
    flush()
    TITLE[:] = [title, theme, subtitle]
    return _SLIDE(title, theme, subtitle)


def _legend(sl, keys, ex, x, y, maxw, maxh, **kw):
    """build_algo_deck.legend (one picture), continuing on the next slide rather than shrinking below MIN_SCALE."""
    w, h = A.tex_size(A.tex_png(A.legend_tex(keys, ex, **kw), A.LEG_PT))
    if min(1.0, maxw / w, maxh / h) >= A.MIN_SCALE:
        return _LEGEND(sl, keys, ex, x, y, maxw, maxh, **kw)

    def fit(ks):
        png = A.tex_png(A.legend_tex(ks, ex, **kw), A.LEG_PT)
        pw, ph = A.tex_size(png)
        return min(1.0, maxw / pw, (maxh - NOTE_H) / ph), [(png, (x, y, maxw, maxh - NOTE_H))]
    spill(sl, keys, ex, fit, min(maxw / w, maxh / h), **kw)


def gs(s):
    """Gray LaTeX."""
    return r"\textcolor[HTML]{%s}{%s}" % (GRAY, s)


def U(tex, size):
    """A term with its size in gray at its bottom right; the braces keep the term's own sub- and superscripts.
    The empty {} stops TeX unpacking a lone accent with a subscript (hat-alpha_t) into a double subscript."""
    return r"{%s{}}_{\,%s}" % (tex, gs(size))


def _tex_png(s, pt):
    """build_algo_deck.tex_png that keeps TeX colour: its Agg figure keeps only dvipng's alpha, so gray came out black.
    Coloured text uses matplotlib's own dvipng image of the same DVI, padded as tex_png pads."""
    if r"\textcolor" not in s:
        return _TEX_PNG(s, pt)
    key = hashlib.md5(f"{s}|{pt}|{A.TEX_DPI}|rgba".encode()).hexdigest()[:16]
    out = A.TEX / f"c_{key}.png"
    if not out.exists():
        src = TexManager.make_png(r"\textcolor[HTML]{%s}{%s}" % (INK.lstrip("#"), s), pt, A.TEX_DPI)   # tex_png's ink
        pad = round(TEX_PAD_IN * A.TEX_DPI)
        with Image.open(src) as im:
            im = im.convert("RGBA")
            page = Image.new("RGBA", (im.width + 2 * pad, im.height + 2 * pad), (0, 0, 0, 0))
            page.paste(im, (pad, pad))
        page.save(out)
    return out


def sz(r, c):
    return r"%s\times%s" % (r, c)


def dg(v, n=1):
    return (r"%%.%df^\circ" % n) % v


def dgs(vs, n=1):
    return ", ".join(dg(v, n) for v in np.atleast_1d(vs))


def where(keys, ex, width_in):
    items = []
    for k in keys:
        tex, mean, unit = A.SYM[k]
        bits = [SZ[k]] + ([unit] if unit not in ("--", "") else []) + ([r"here " + A.mval(ex[k])] if k in ex else [])
        items.append(r"$%s$: %s [%s]" % (tex, mean, "; ".join(bits)))
    return r"\parbox{%.2fcm}{\raggedright %s}" % (width_in * CM, gs(r"where " + r"; \ ".join(items)))


def para(s, width_in):
    return r"\parbox{%.2fcm}{\raggedright %s}" % (width_in * CM, s)


def _h(png):
    return A.tex_size(png)[1]


# --------------------------------------------------------------------------- #
#                                   slides                                    #
# --------------------------------------------------------------------------- #
def after(parent):
    for spec in SPECS.get(parent, []):
        (steps_slides if spec["kind"] == "steps" else form_slide)(spec)


def _new(spec, title):
    sl = IV.new(title, spec["theme"], spec["sub"], part=spec["part"], key=None)
    DONE.setdefault(spec["id"], sl)
    IV.ANCH.setdefault(spec["id"], sl)
    return sl


def steps_slides(spec):
    rows = []
    for k, st in enumerate(spec["steps"], 1):
        if st.get("eq"):
            head = A.tex_png(r"\textbf{%d.}\ \ $\displaystyle %s$" % (k, st["eq"]), EQ_PT)
        else:
            head = A.tex_png(para(r"\textbf{%d.}\ \ %s" % (k, st["txt"]), LCOL_W), EQ_PT - 2)
        keys = list(dict.fromkeys(st["keys"] + st.get("uses", [])))
        wh = A.tex_png(where(keys, st.get("ex", {}), LCOL_W), WHERE_PT) if keys else None   # page break: an upper bound
        pu = A.tex_png(para(st["why"], PCOL_W), PURP_PT)
        hl = min(_h(head), 2.0) + (_h(wh) + 0.04 if wh else 0.0)
        rows.append((head, (keys, st.get("ex", {})), pu, max(hl, _h(pu))))
    pages, cur, y = [], [], IV.TOP + 0.05
    for r in rows:
        if cur and y + r[3] > IV.BOTTOM:
            pages.append(cur)
            cur, y = [], IV.TOP + 0.05
        cur.append(r)
        y += r[3] + ROW_GAP
    pages.append(cur)
    for j, page in enumerate(pages):
        ttl = spec["title"] + (f" ({j + 1} of {len(pages)})" if len(pages) > 1 else "")
        sl = _new(spec, ttl)
        y = IV.TOP + 0.05
        seen = set()                                                   # symbols already defined on this page
        for head, (keys, ex), pu, h in page:
            _, hh = A.place(sl, head, LCOL_X, y, LCOL_W, what=spec["id"])
            new = [k for k in keys if k not in seen]
            seen.update(new)
            if new:
                wh = A.tex_png(where(new, ex, LCOL_W), WHERE_PT)
                A.place(sl, wh, LCOL_X + 0.25, y + hh + 0.04, LCOL_W - 0.25, what=spec["id"] + " where")
            A.place(sl, pu, PCOL_X, y, PCOL_W, what=spec["id"] + " purpose")
            y += h + ROW_GAP
        if y - ROW_GAP > IV.BOTTOM + 0.05:                           # y carries one row gap past the last row
            A.SCALE_LOG.append(f"slide {len(B.prs.slides)} {spec['id']}: steps run to {y - ROW_GAP:.2f} in")
        A.notes(sl, spec["notes"])


def form_slide(spec):
    sl = _new(spec, spec["title"])
    png = FIGD / f"{spec['fig']}.png"
    w, h = A.tex_size(png)
    w, h = w * A.TEX_DPI / FIG_DPI, h * A.TEX_DPI / FIG_DPI
    f = min(1.0, FIG_W / w, (IV.BOTTOM - IV.TOP - 0.5) / h)
    sl.shapes.add_picture(str(png), Inches(FIG_X), Inches(IV.TOP + 0.02), Inches(w * f), Inches(h * f))
    ycap = IV.TOP + 0.04 + h * f
    A.text(sl, FIG_X, ycap, FIG_W, 0.4, spec["caption"], size=A.CAP_PT, color=A.COL_SUB)
    y = IV.TOP + 0.02
    A.bullets(sl, FR_X, y, FR_W, 3.0, spec["bullets"], size=FBUL_PT)
    y += A.bul_need(FR_W, spec["bullets"], FBUL_PT) + 0.08
    for eq in spec["eqs"]:
        _, hh = A.place(sl, A.tex_png(r"$\displaystyle %s$" % eq, FEQ_PT), FR_X, y, FR_W, what=spec["id"])
        y += hh + 0.08
    wh = A.tex_png(where(spec["keys"], spec.get("ex", {}), FR_W), WHERE_PT)
    if y + _h(wh) <= IV.BOTTOM:
        A.place(sl, wh, FR_X, y, FR_W, what=spec["id"] + " where")
    else:                                                          # no room on the right: under the caption
        wl = A.tex_png(where(spec["keys"], spec.get("ex", {}), FIG_W), WHERE_PT)
        yl = ycap + 0.38
        if yl + _h(wl) > IV.BOTTOM + 0.05:
            A.SCALE_LOG.append(f"slide {len(B.prs.slides)} {spec['id']}: where-lines run to {yl + _h(wl):.2f} in")
        A.place(sl, wl, FIG_X, yl, FIG_W, what=spec["id"] + " where")
    A.notes(sl, spec["notes"])


def mark(name, sl):
    MARKS[name] = sl


def finish():
    """Part A's equation slides link forward to their deep dives; every deep dive must exist once."""
    flush()
    for name, key in A_LINKS.items():
        IV.link(MARKS[name], *LINK_BOX, "Deep dive ▶", key, B.THEMES["Overview"][0], size=11)
    missing = [s["id"] for ss in SPECS.values() for s in ss if s["id"] not in DONE]
    assert not missing, f"deep dives never placed: {missing}"


# --------------------------------------------------------------------------- #
#                                  figures                                    #
# --------------------------------------------------------------------------- #
def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)


def _heat(ax, M, title, cmap="viridis", ann=False, fmt="%.2f", vmin=None, vmax=None, xl=None, yl=None, xt=None, yt=None,
          cb=True, sym=False, ann_size=7):
    if sym:
        v = float(np.max(np.abs(M)))
        vmin, vmax, cmap = -v, v, "RdBu_r"
    im = ax.imshow(M, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title)
    if ann:
        lo, hi = im.get_clim()
        for (i, j), v in np.ndenumerate(M):
            dark = (v - lo) / max(hi - lo, 1e-12)
            ax.text(j, i, fmt % v, ha="center", va="center", fontsize=ann_size,
                    color="white" if (dark < 0.45 if not sym else abs(dark - 0.5) > 0.3) else INK)
    ax.set_xticks(range(M.shape[1]) if xt is None else xt[0])
    ax.set_yticks(range(M.shape[0]) if yt is None else yt[0])
    labs = [str(i + 1) for i in range(M.shape[1])] if xt is None else xt[1]
    ax.set_xticklabels(labs, fontsize=7, rotation=90 if len(labs) > XROT_N and xt is not None else 0)
    ax.set_yticklabels([str(i + 1) for i in range(M.shape[0])] if yt is None else yt[1], fontsize=7)
    if xl:
        ax.set_xlabel(xl)
    if yl:
        ax.set_ylabel(yl)
    if cb:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    return im


def _truth(ax, gt):
    for i, t in enumerate(gt):
        ax.axvline(t, color=INK, ls="--", lw=1.0, label=r"truth" if i == 0 else None)


def _tok_labels():
    N, T = DIM["N"], DIM["T"]
    return [rf"$\check{{\mathbf R}}_{{{n + 1}}}$" for n in range(N)] + [rf"$\check{{\mathbf x}}_{{{t + 1}}}$" for t in range(T)]


def fig_model(path):
    m = D["model"]
    A_, S, x, R = m["A"], m["S"], m["x"], m["R"]
    fig, axs = plt.subplots(2, 4, figsize=(FIG_W, FIG_H))
    N, M = A_.shape
    _heat(axs[0, 0], np.rad2deg(np.angle(A_)), r"$\angle\mathbf A$ [deg], $%d\times%d$" % (N, M), cmap="twilight",
          vmin=-180, vmax=180, ann=True, fmt="%.0f", xl=r"source $m$", yl=r"element $n$")
    _heat(axs[0, 1], np.rad2deg(np.angle(S)), r"$\angle\boldsymbol\alpha$ [deg], $%d\times%d$" % S.shape, cmap="twilight",
          vmin=-180, vmax=180, xl=r"snapshot $t$", yl=r"source $m$")
    _heat(axs[0, 2], np.real(10 ** (m["snr"] / 20) * A_ @ S), r"Re$[10^{\mathrm{SNR}/20}\mathbf A\boldsymbol\alpha]$",
          sym=True, xl=r"$t$", yl=r"$n$")
    _heat(axs[0, 3], np.rad2deg(np.angle(m["phase"])), r"$\angle\boldsymbol\Psi$ [deg]", sym=True, xl=r"$t$", yl=r"$n$")
    _heat(axs[1, 0], np.real(m["noise"]), r"Re$\,\boldsymbol\varepsilon$", sym=True, xl=r"$t$", yl=r"$n$")
    _heat(axs[1, 1], np.real(x), r"Re$\,\mathbf X$, $%d\times%d$" % x.shape, sym=True, xl=r"$t$", yl=r"$n$")
    _heat(axs[1, 2], np.abs(R), r"$|\hat{\mathbf R}|$, $%d\times%d$" % R.shape, ann=True, fmt="%.0f", ann_size=6,
          xl=r"$n'$", yl=r"$n$")
    ax = axs[1, 3]
    n = np.arange(1, N + 1)
    for k in range(M):
        ph = np.unwrap(np.angle(A_[:, k] / A_[0, k]))
        ideal = (n - 1) * 2 * np.pi * (IV.SP / IV.WL) * np.sin(np.deg2rad(m["gt"][k]))
        ax.plot(n, np.rad2deg(ph), MK[k] + "-", color=PAL[k], ms=6, label=rf"table, ${dg(m['gt'][k])}$")
        ax.plot(n, np.rad2deg(ideal), MK[k], mfc="white", mec=PAL[k], ls=":", color=PAL[k], ms=6,
                label=rf"ideal line, ${dg(m['gt'][k])}$")
    ax.set_xlabel(r"element $n$"); ax.set_ylabel(r"phase of $a_n/a_1$ [deg]"); ax.set_xticks(n)
    ax.legend(fontsize=6, loc="best"); ax.set_title(r"$\angle a_n(\theta)$: table vs ideal")
    _save(fig, path)


def fig_tokens(path):
    L = D["lite"]
    N, T = DIM["N"], DIM["T"]
    zR, zX = L["zR"], L["zX"]
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    g = fig.add_gridspec(2, 4, height_ratios=[1, 1.35])
    for j, (M, ttl, yl) in enumerate([(zR[:, :N], r"Re $\check{\mathbf R}$ $(%d\times%d)$" % (N, N), r"row $n$"),
                                       (zR[:, N:], r"Im $\check{\mathbf R}$", None),
                                       (zX[:, :N], r"Re $\check{\mathbf X}^T$ $(%d\times%d)$" % (T, N), r"snapshot $t$"),
                                       (zX[:, N:], r"Im $\check{\mathbf X}^T$", None)]):
        _heat(fig.add_subplot(g[0, j]), M, ttl, sym=True, yl=yl, cb=False, xl=r"element")
    ax = fig.add_subplot(g[1, :])
    Z = L["Z"]
    _heat(ax, Z.T, r"$\mathbf Z^T$: %d tokens (columns) $\times$ %d features (rows)" % Z.shape, sym=True,
          xt=(range(Z.shape[0]), _tok_labels()), yt=(range(2 * N), [rf"Re$_{i + 1}$" for i in range(N)] + [rf"Im$_{i + 1}$" for i in range(N)]))
    ax.axvline(N - 0.5, color=INK, lw=1.5); ax.axhline(N - 0.5, color=INK, lw=1.0, ls=":")
    _save(fig, path)


def fig_encoder(path):
    L = D["lite"]
    lab = _tok_labels()
    tk = (range(len(lab)), lab)
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    g = fig.add_gridspec(2, 4)
    _heat(fig.add_subplot(g[0, :2]), L["H0"], r"$\mathbf H_0$ $(%d\times%d)$" % L["H0"].shape, sym=True,
          yt=tk, xt=(range(0, L["d"], 4), [str(i + 1) for i in range(0, L["d"], 4)]), xl=r"feature")
    _heat(fig.add_subplot(g[0, 2]), L["scores"][0, 0], r"$\mathbf L_1$, layer 1", sym=True, xt=tk, yt=tk, cb=False)
    _heat(fig.add_subplot(g[0, 3]), L["att"][0, 0], r"$\mathcal A_1$, layer 1", vmin=0, xt=tk, yt=tk)
    for l in range(min(3, L["n_enc"])):
        _heat(fig.add_subplot(g[1, l]), L["att"][l].mean(axis=0), r"mean over heads, layer %d" % (l + 1), vmin=0, xt=tk, yt=tk,
              cb=(l == 2), xl=r"key", yl=(r"query" if l == 0 else None))
    _heat(fig.add_subplot(g[1, 3]), L["memory"], r"memory $\mathbf H$", sym=True, yt=tk,
          xt=(range(0, L["d"], 8), [str(i + 1) for i in range(0, L["d"], 8)]), cb=False)
    _save(fig, path)


def fig_decoder(path):
    L = D["lite"]
    lab = _tok_labels()
    fig, axs = plt.subplots(2, 2, figsize=(FIG_W, FIG_H))
    for m in range(DIM["M"]):
        _heat(axs[0, m], L["cross"][:, m, :], r"$\mathcal A^{\times}_h$, query of source %d" % (m + 1), vmin=0,
              xt=(range(len(lab)), lab), yt=(range(L["nh"]), [str(h + 1) for h in range(L["nh"])]), yl=r"head $h$")
    u = np.linspace(-3, 3, 301)
    ax = axs[1, 0]
    ax.plot(u, L["scale_deg"] * np.tanh(u), color=PAL[0], lw=1.6, label=r"$\mu=%g^\circ\tanh(u)$" % round(L["scale_deg"]))
    for m in range(DIM["M"]):
        ax.plot(L["u_mu"][m], L["mu"][m], MK[m + 1], ms=9, color=PAL[m + 1], label=rf"source {m + 1}: $\mu={dg(L['mu'][m])}$")
    ax.set_xlabel(r"$u_m$"); ax.set_ylabel(r"$\mu_m$ [deg]"); ax.legend(fontsize=7); ax.grid(True, color="#e3e3e3")
    ax = axs[1, 1]
    lo, hi = L["sig_lo"], L["sig_hi"]
    sg = lambda v: lo * (hi / lo) ** (1 / (1 + np.exp(-v)))
    ax.semilogy(u, sg(u), color=PAL[0], lw=1.6, label=r"$\sigma(u^\sigma)$")
    for m in range(DIM["M"]):
        ax.semilogy(L["u_sig"][m], L["sig"][m], MK[m + 1], ms=9, color=PAL[m + 1], label=rf"source {m + 1}: $\sigma={dg(L['sig'][m], 2)}$")
    ax.axhline(lo, color=INK, ls=":", lw=0.9); ax.axhline(hi, color=INK, ls=":", lw=0.9)
    ax.set_xlabel(r"$u^\sigma_m$"); ax.set_ylabel(r"$\sigma_m$ [deg]"); ax.legend(fontsize=7); ax.grid(True, color="#e3e3e3")
    _save(fig, path)


def fig_coh(path):
    L = D["lite"]
    fig, axs = plt.subplots(1, 4, figsize=(FIG_W, FIG_H * 0.62), gridspec_kw={"width_ratios": [1.0, 1.6, 1.0, 1.5]})
    _heat(axs[0], np.rad2deg(np.angle(L["A"])), r"$\angle\mathbf A(\boldsymbol\mu)$ [deg]", cmap="twilight", vmin=-180,
          vmax=180, ann=True, fmt="%.0f", cb=False, xl=r"$m$", yl=r"$n$")
    _heat(axs[1], np.abs(L["Ap"]), r"$|\mathbf A^{+}|$ $(%d\times%d)$" % L["Ap"].shape, ann=True, fmt="%.2f", cb=False,
          xl=r"$n$", yl=r"$m$")
    _heat(axs[2], np.abs(L["P"]), r"$|\mathbf P|$ $(2\times2)$", ann=True, fmt="%.0f", cb=False, xl=r"$m'$", yl=r"$m$")
    ax = axs[3]
    rr = np.linspace(0, 1, 101)
    fl = L["floor"]
    beta = np.exp((1 - rr) * np.log(max(L["beta_inc"], fl)) + rr * np.log(max(L["beta_coh"], fl)))
    ax.semilogy(rr, beta, color=PAL[0], lw=1.6, label=r"$\beta(\rho)$")
    ax.plot(L["rho"], L["beta"], "o", ms=9, color=PAL[1], label=r"$\rho=%.2f$, $\beta=%.2f$" % (L["rho"], L["beta"]))
    ax.set_xlabel(r"$\rho$"); ax.set_ylabel(r"$\beta$"); ax.legend(fontsize=7); ax.grid(True, color="#e3e3e3")
    _save(fig, path)


def _surf3(path, t1, t2, terms, titles, marks, gt):
    fig, axs = plt.subplots(1, 3, figsize=(FIG_W, FIG_H * 0.62), sharey=True)
    ext = [t1.min(), t1.max(), t2.min(), t2.max()]
    for ax, Ct, ttl in zip(axs, terms, titles):
        C = Ct - np.nanmin(Ct)
        im = ax.imshow(np.minimum(C, CLIP).T, origin="lower", extent=ext, aspect="auto", cmap="viridis")
        ax.set_title(ttl); ax.set_xlabel(r"$\theta_1$ [deg]")
        for (pt, mk, lab, col) in marks:
            hollow = mk == "o"
            ax.plot(*pt, mk, ms=9, mfc="white" if hollow else col, mec=INK, mew=1.4, label=lab)
        if ext[0] <= gt[0] <= ext[1] and ext[2] <= gt[1] <= ext[3]:
            ax.plot(*gt, "*", ms=13, color=PAL[3], mec=INK, label=r"truth")
    axs[0].set_ylabel(r"$\theta_2$ [deg]")
    plt.colorbar(im, ax=axs[2], fraction=0.05, pad=0.03, label=r"$-$ min, clipped at %d" % CLIP)
    axs[2].legend(fontsize=6, loc="lower right")
    _save(fig, path)


def fig_map(path):
    L = D["lite"]
    ok = L["ok"]
    fit = np.where(ok, L["beta"] * L["fitL"], np.nan)
    pr = np.where(ok, L["prior"], np.nan)
    _surf3(path, L["t1"], L["t2"], [fit, pr, fit + pr],
           [r"$\beta NT\ln\mathrm{tr}[\mathbf P_A^\perp\hat{\mathbf R}]$", r"$\sum_m(\theta_m-\mu_m)^2/2\sigma_m^2$", r"sum: MAP cost"],
           [(np.sort(L["mu"]), "o", r"network $\boldsymbol\mu$", PAL[0]), (L["pick"], "D", r"grid minimum", PAL[2])],
           np.sort(D["model"]["gt"]))


def fig_prior(path):
    u = D["du"]
    a1, a2 = u["t1"][:, None], u["t2"][None, :]
    ok = u["ok"]
    fit = np.where(ok, u["w"] * u["Lg"], np.nan)
    mv = np.where(ok, (a1 - u["raw"][0]) ** 2 + (a2 - u["raw"][1]) ** 2, np.nan)
    _surf3(path, u["t1"], u["t2"], [fit, mv, fit + mv],
           [r"$w(\rho)\,NT\ln\mathrm{tr}[\mathbf P_A^\perp\hat{\mathbf R}]$", r"$\sum_m(\theta_m-\hat\theta^{\mathrm{raw}}_m)^2$",
            r"sum: prior-refine cost"],
           [(u["raw"], "o", r"DU's own", PAL[0]), (u["ref"], "s", r"plain ML refine", PAL[1]), (u["est"], "D", r"deployed", PAL[2])],
           np.sort(D["model"]["gt"]))


def fig_dict(path):
    u = D["du"]
    x = D["model"]["x"]
    Af, az = u["Af"], u["az"]
    T = x.shape[1]
    pt = np.abs(Af.conj().T @ (x / T)) ** 2 / np.mean(np.sum(np.abs(Af) ** 2, axis=0))
    assert np.allclose(pt.mean(axis=1), u["s"])
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    g = fig.add_gridspec(2, 2, height_ratios=[0.8, 1])
    ax = fig.add_subplot(g[0, :])
    im = ax.imshow(np.rad2deg(np.angle(Af / Af[:1])), aspect="auto", cmap="twilight", vmin=-180, vmax=180,
                   extent=[az[0], az[-1], Af.shape[0] + 0.5, 0.5], interpolation="nearest")
    ax.set_title(r"$\angle(\tilde{\mathbf a}_g/\tilde a_{1,g})$ [deg]: the dictionary $\tilde{\mathbf A}$, $%d\times%d$" % Af.shape)
    ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel(r"element $n$"); plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    ax = fig.add_subplot(g[1, 0])
    for t in range(T):
        ax.plot(az, pt[:, t], color=PAL[0], lw=0.6, alpha=0.5, label=r"one snapshot $t$" if t == 0 else None)
    ax.plot(az, u["s"], color=PAL[1], lw=1.8, marker="s", markevery=150, ms=5, label=r"mean: $s(\theta_g)$")
    _truth(ax, D["model"]["gt"]); ax.set_xlabel(r"$\theta_g$ [deg]"); ax.legend(fontsize=7); ax.set_title(r"beamscan per snapshot")
    ax = fig.add_subplot(g[1, 1])
    ax.plot(az, u["g0"], color=PAL[2], lw=1.6, marker="o", markevery=150, ms=5, label=r"$\gamma^{(0)}_g=s/\lVert s\rVert_2$")
    _truth(ax, D["model"]["gt"]); ax.set_xlabel(r"$\theta_g$ [deg]"); ax.legend(fontsize=7); ax.set_title(r"start weights")
    _save(fig, path)


def fig_factors(path):
    u = D["du"]
    K, nb = u["K"], u["n_basis"]
    k = np.arange(1, K + 1)
    fig, axs = plt.subplots(2, 2, figsize=(FIG_W, FIG_H))
    ax = axs[0, 0]
    for b in range(nb):
        ax.plot(k, u["basis"][:, b], "-" + MK[b], color=PAL[b], ms=4, markevery=7, label=rf"$b={b}$")
    ax.set_xlabel(r"layer $k$"); ax.set_title(r"$\mathcal B$: columns $\cos\frac{\pi b(k-1)}{K-1}$"); ax.legend(fontsize=6, ncol=2)
    ax = axs[0, 1]
    w = 0.38
    ax.bar(np.arange(nb) - w / 2, u["theta"][0], w, color=PAL[0], hatch="//", label=r"$\vartheta^\lambda_b$")
    ax.bar(np.arange(nb) + w / 2, u["theta"][1], w, color=PAL[1], label=r"$\vartheta^p_b$")
    ax.axhline(0, color=INK, lw=0.8); ax.set_xticks(range(nb)); ax.set_xlabel(r"$b$"); ax.legend(fontsize=7)
    ax.set_title(r"learned coefficients (pair)")
    ax = axs[1, 0]
    ax.plot(k, u["dl"], "-o", color=PAL[0], ms=4, markevery=5, label=r"$\Delta^\lambda_k$")
    ax.plot(k, u["dp"], "-s", color=PAL[1], ms=4, markevery=5, label=r"$\Delta^p_k$")
    for v in (-u["s_max"], 0, u["s_max"]):
        ax.axhline(v, color=INK, lw=0.8, ls=":")
    ax.set_xlabel(r"layer $k$"); ax.legend(fontsize=7)
    ax.set_title(r"$\Delta_{\max}\tanh(\mathcal B\boldsymbol\vartheta/\Delta_{\max})$, bounds $\pm\Delta_{\max}$ dotted")
    ax = axs[1, 1]
    ax.semilogy(k, u["lam0"], ":o", color=PAL[0], mfc="white", ms=4, markevery=5, label=r"$\lambda^0_k$")
    ax.semilogy(k, u["lam"], "-o", color=PAL[0], ms=4, markevery=5, label=r"$\lambda_k$")
    ax.semilogy(k, u["p0"], ":s", color=PAL[1], mfc="white", ms=4, markevery=5, label=r"$p^0_k$")
    ax.semilogy(k, u["p"], "-s", color=PAL[1], ms=4, markevery=5, label=r"$p_k$")
    ax.axhline(1, color=INK, lw=0.8, ls=":")
    ax.set_xlabel(r"layer $k$"); ax.legend(fontsize=7, ncol=2); ax.set_title(r"schedule: MFOCUSS's (hollow), DU's; bound 1 dotted")
    _save(fig, path)


def fig_layer(path):
    u = D["du"]
    az, gt = u["az"], np.sort(D["model"]["gt"])
    lo, hi = gt.min() - 35, gt.max() + 35
    sel = (az >= lo) & (az <= hi)
    fig, axs = plt.subplots(2, 3, figsize=(FIG_W, FIG_H))
    ax = axs[0, 0]
    ax.semilogy(az, np.maximum(u["g0"], 1e-12), color=PAL[0], lw=1.2, label=r"$\gamma^{(0)}_g$")
    ax.semilogy(az, np.maximum(u["gam1"], 1e-12), color=PAL[1], lw=1.4, marker="s", markevery=150, ms=4, label=r"$\gamma^{(1)}_g$")
    ax.axhline(u["prune"], color=INK, ls=":", lw=0.9, label=r"$\gamma_{\mathrm{th}}$")
    ax.set_xlabel(r"$\theta_g$ [deg]"); ax.legend(fontsize=6); ax.set_title(r"weights before / after layer 1")
    ax = axs[0, 1]
    i = np.arange(1, len(u["sv"]) + 1)
    w = 0.38
    ax.bar(i - w / 2, u["sv"], w, color=PAL[0], hatch="//", label=r"$\varsigma_i$")
    ax.bar(i + w / 2, u["om"], w, color=PAL[2], label=r"$\omega_i$")
    ax.set_yscale("log"); ax.set_xticks(i); ax.set_xlabel(r"$i$"); ax.legend(fontsize=7); ax.set_title(r"layer 1: SVD and filter")
    _heat(axs[0, 2], np.abs(u["U"]), r"$|\mathbf U|$, $%d\times%d$" % u["U"].shape, ann=True, fmt="%.2f", cb=False,
          xl=r"$i$", yl=r"$n$", ann_size=6)
    ax = axs[1, 0]
    B1 = np.abs(u["B1"][sel])
    im = ax.imshow(B1.T, aspect="auto", cmap="viridis", extent=[lo, hi, B1.shape[1] + 0.5, 0.5], interpolation="nearest")
    ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel(r"$t$"); ax.set_title(r"$|\mathbf B|$ after layer 1 (rows $g$)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax = axs[1, 1]
    pw = np.maximum(u["pw"][:, sel], -60 + u["pw"].max())
    im = ax.imshow(pw, aspect="auto", cmap="viridis", origin="lower",
                   extent=[lo, hi, 0.5, len(u["pw"]) + 0.5], interpolation="nearest")
    for t in gt:
        ax.axvline(t, color="white", ls="--", lw=0.9)
    ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel(r"layer $k$"); ax.set_title(r"$S_{\mathrm{MF}}$ after each layer [dB]")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax = axs[1, 2]
    ax.semilogy(np.arange(1, len(u["live"]) + 1), u["live"], "-o", color=PAL[4], ms=4, markevery=4)
    ax.set_xlabel(r"layer $k$"); ax.set_ylabel(r"$m_k$"); ax.set_title(r"kept atoms per layer")
    _save(fig, path)


def fig_eig(path):
    mu, R = D["music"], D["model"]["R"]
    M = DIM["M"]
    fig, axs = plt.subplots(2, 3, figsize=(FIG_W, FIG_H))
    _heat(axs[0, 0], np.abs(R), r"$|\hat{\mathbf R}|$", ann=True, fmt="%.0f", cb=False, ann_size=6)
    _heat(axs[0, 1], np.rad2deg(np.angle(R)), r"$\angle\hat{\mathbf R}$ [deg]", cmap="twilight", vmin=-180, vmax=180,
          ann=True, fmt="%.0f", cb=False, ann_size=6)
    ax = axs[0, 2]
    i = np.arange(1, len(mu["nu"]) + 1)
    ax.bar(i, mu["nu"] / mu["nu"][0], color=[PAL[0]] * M + [PAL[1]] * (len(i) - M), width=0.6)
    for j in range(len(i)):
        if j >= M:
            ax.patches[j].set_hatch("//")
    ax.set_yscale("log"); ax.axvline(M + 0.5, color=INK, ls="--", lw=1); ax.set_xticks(i)
    ax.set_xlabel(r"$i$"); ax.set_title(r"$\nu_i/\nu_1$ (hatched: noise)")
    _heat(axs[1, 0], np.abs(mu["Ev"]), r"$|\mathbf E|$: $\mathbf E_s$ | $\mathbf E_n$", ann=True, fmt="%.2f", cb=False,
          xl=r"$i$", yl=r"$n$", ann_size=6)
    axs[1, 0].axvline(M - 0.5, color="white", lw=2)
    Pn = mu["En"] @ mu["En"].conj().T
    Ps = mu["Ev"][:, :M] @ mu["Ev"][:, :M].conj().T
    _heat(axs[1, 1], np.abs(Ps), r"$|\mathbf E_s\mathbf E_s^H|$", ann=True, fmt="%.2f", cb=False, ann_size=6)
    _heat(axs[1, 2], np.abs(Pn), r"$|\mathbf E_n\mathbf E_n^H|$", ann=True, fmt="%.2f", cb=False, ann_size=6)
    _save(fig, path)


def fig_music_terms(path):
    mu = D["music"]
    az, gt = mu["az"], np.sort(D["model"]["gt"])
    M = DIM["M"]
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, FIG_H * 0.7))
    ax = axs[0]
    for j in range(mu["terms"].shape[1]):
        ax.plot(az, 10 * np.log10(mu["terms"][:, j]), color=PAL[j], lw=1.2, marker=MK[j], markevery=140, ms=5,
                label=rf"$|\mathbf e_{{{M + j + 1}}}^H\tilde{{\mathbf a}}_g|^2$")
    ax.plot(az, 10 * np.log10(mu["terms"].sum(axis=1)), color=INK, lw=1.8, marker="D", ms=5, markevery=(70, 140), label=r"sum: $\lVert\mathbf E_n^H\tilde{\mathbf a}_g\rVert^2$")
    _truth(ax, gt); ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel(r"[dB]"); ax.legend(fontsize=6); ax.set_ylim(-45, 3)
    ax.set_title(r"noise-subspace leakage, term by term")
    ax = axs[1]
    ax.plot(az, mu["spec"], color=PAL[0], lw=1.6, marker=MK[0], ms=5, markevery=(0, 140), label=r"$S_{\mathrm{MU}}(\theta_g)$")
    ax.plot(az, 10 * np.log10(mu["s"]), color=PAL[1], lw=1.2, ls="--", marker=MK[1], ms=5, markevery=(70, 140), label=r"$10\log_{10}s(\theta_g)$")
    ax.plot(mu["raw"], mu["spec"][np.searchsorted(az, mu["raw"])], "o", ms=9, color=PAL[2], label=r"MUSIC's peak")
    _truth(ax, gt); ax.set_xlabel(r"$\theta_g$ [deg]"); ax.set_ylabel(r"[dB]"); ax.legend(fontsize=6)
    ax.set_ylim(mu["spec"].max() - 35, mu["spec"].max() + 3); ax.set_title(r"inverted and shifted")
    _save(fig, path)


def fig_project(path):
    r = D["refine"]
    st = r["steps"][0]
    assert st["step"] == "add"
    g, gt = r["grid"], np.sort(D["model"]["gt"])
    fig, axs = plt.subplots(1, 3, figsize=(FIG_W, FIG_H * 0.66), gridspec_kw={"width_ratios": [1.0, 1.4, 1.4]})
    _heat(axs[0], np.abs(st["Pp"]), r"$|\mathbf P^\perp_{\bar m}|$, seed $%s$" % dgs(st["others"]), ann=True, fmt="%.2f",
          cb=False, ann_size=6)
    ax = axs[1]
    ax.plot(g, st["num"] / st["num"].max(), color=PAL[0], lw=1.4, marker="o", markevery=120, ms=5,
            label=r"$\mathbf a^H\mathbf P^\perp\hat{\mathbf R}\mathbf P^\perp\mathbf a$")
    ax.plot(g, st["den"] / st["den"].max(), color=PAL[1], lw=1.4, marker="s", markevery=120, ms=5, label=r"$\mathbf a^H\mathbf P^\perp\mathbf a$")
    _truth(ax, gt); ax.axvline(st["others"][0], color=PAL[4], lw=1.2, ls="-.", label=r"seed")
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_title(r"numerator, denominator (max $=1$)"); ax.legend(fontsize=6)
    ax = axs[2]
    ax.plot(g, DD.drawn(st["f"]), color=PAL[2], lw=1.6, label=r"$f_m(\theta)$")
    ax.plot(st["to"], st["f"][np.argmin(np.abs(g - st["to"]))], "D", ms=9, color=PAL[3], mec=INK, label=rf"added: ${dg(st['to'])}$")
    _truth(ax, gt); ax.axvline(st["others"][0], color=PAL[4], lw=1.2, ls="-.")
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_title(r"their ratio: the 1-D fit"); ax.legend(fontsize=6)
    _save(fig, path)


def fig_sweeps(path):
    r = D["refine"]
    g, gt = r["grid"], np.sort(D["model"]["gt"])
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, FIG_H * 0.7))
    ax = axs[0]
    sw = [s for s in r["steps"] if s["step"] == "sweep"]
    for j, s in enumerate(sw):
        lab = rf"sweep {s['sweep']}, $m={s['k'] + 1}$"
        ax.plot(g, DD.drawn(s["f"]), color=PAL[j % len(PAL)], lw=1.0, marker=MK[j % len(MK)], markevery=140, ms=4, label=lab)
        ax.plot(s["frm"], s["f"][np.argmin(np.abs(g - s["frm"]))], MK[j % len(MK)], mfc="white", mec=PAL[j % len(PAL)], ms=8)
        ax.plot(s["to"], s["f"][np.argmin(np.abs(g - s["to"]))], MK[j % len(MK)], color=PAL[j % len(PAL)], mec=INK, ms=8)
    _truth(ax, gt); ax.set_xlim(gt.min() - 25, gt.max() + 25)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$f_m(\theta)$"); ax.legend(fontsize=5, ncol=2)
    ax.set_title(r"each update's 1-D fit: start hollow, end filled")
    ax = axs[1]
    fits = [r["fit_seed"]] + [s["fit"] for s in r["steps"]]
    labs = [r"seed"] + [(r"add" if s["step"] == "add" else rf"s{s['sweep']}m{s['k'] + 1}") for s in r["steps"]]
    ax.plot(range(len(fits)), fits, "-o", color=PAL[0], ms=6)
    ax.set_xticks(range(len(fits))); ax.set_xticklabels(labs, fontsize=7, rotation=45)
    ax.set_ylabel(r"$F=\mathrm{tr}[\mathbf P_A\hat{\mathbf R}]$"); ax.set_title(r"joint fit after each update")
    ax.grid(True, color="#e3e3e3")
    _save(fig, path)


def fig_rank(path):
    rk = D["rank"]
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, FIG_H * 0.7))
    ax = axs[0]
    i = np.arange(1, DIM["N"] + 1)
    for j, r in enumerate(rk["rhos"]):
        v = rk["nu"][r]
        q = np.percentile(v, [25, 50, 75], axis=0)
        ax.errorbar(i + (j - 1) * 0.12, q[1], yerr=[q[1] - q[0], q[2] - q[1]], fmt=MK[j] + "-", color=PAL[j], ms=6,
                    capsize=3, label=rf"$\varrho={r:g}$")
    ax.set_yscale("log"); ax.set_xticks(i); ax.set_xlabel(r"$i$"); ax.set_ylabel(r"$\nu_i/\nu_1$ (median, quartiles)")
    ax.legend(fontsize=7); ax.set_title(rf"{D['N_DRAW']} scenes per $\varrho$"); ax.grid(True, color="#e3e3e3")
    ax = axs[1]
    for j, r in enumerate(rk["rhos"]):
        v = np.sort(rk["nu"][r][:, 1])
        ax.semilogx(v, np.arange(1, len(v) + 1) / len(v), "-" + MK[j], color=PAL[j], ms=4, markevery=30,
                    label=rf"$\varrho={r:g}$: median {np.median(v):.3f}")
    ax.set_xlabel(r"$\nu_2/\nu_1$"); ax.set_ylabel(r"fraction of scenes $\le$"); ax.legend(fontsize=7)
    ax.set_title(r"the second eigenvalue collapses"); ax.grid(True, color="#e3e3e3")
    _save(fig, path)


def fig_surface(path):
    s = D["surface"]
    g = s["grid"]
    F = np.where(s["ok"], s["fit"] / s["trR"], np.nan)
    gt = np.sort(D["model"]["gt"])
    j = np.unravel_index(np.nanargmax(F), F.shape)
    path_ = np.array([p for p in s["path"] if len(p) == 2], float)
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, FIG_H * 0.72))
    for ax, zoom in zip(axs, (False, True)):
        im = ax.imshow(F.T, origin="lower", extent=[g[0], g[-1], g[0], g[-1]], aspect="auto", cmap="viridis")
        ax.plot(g[j[0]], g[j[1]], "D", ms=9, color=PAL[2], mec=INK, label=r"maximum (0.5$^\circ$ grid)")
        ax.plot(*gt, "*", ms=13, color=PAL[3], mec=INK, label=r"truth")
        ax.plot(path_[:, 0], path_[:, 1], "-o", color="white", mec=INK, ms=5, lw=1.2, label=r"alternating projection")
        ax.set_xlabel(r"$\theta_1$ [deg]"); ax.set_ylabel(r"$\theta_2$ [deg]")
        if zoom:
            ax.set_xlim(gt[0] - 10, gt[0] + 10); ax.set_ylim(gt[1] - 10, gt[1] + 10)
            ax.set_title(r"zoom: the climb from MUSIC's seed")
        else:
            ax.set_title(r"$\mathrm{tr}[\mathbf P_A\hat{\mathbf R}]/\mathrm{tr}\hat{\mathbf R}$, $\theta_1<\theta_2$")
            ax.legend(fontsize=6, loc="lower right")
    plt.colorbar(im, ax=axs[1], fraction=0.05, pad=0.03)
    _save(fig, path)


def fig_music_rho(path):
    rk, mu = D["rank"], D["music"]
    az, gt = mu["az"], np.sort(D["model"]["gt"])
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, FIG_H * 0.7))
    ax = axs[0]
    for j, r in enumerate(rk["rhos"]):
        sp = rk["spec"][r]
        ax.plot(az, sp - sp.max(), color=PAL[j], lw=1.3, marker=MK[j], markevery=110, ms=5, label=rf"$\varrho={r:g}$")
    _truth(ax, gt); ax.set_xlim(gt.min() - 30, gt.max() + 30); ax.set_ylim(-30, 2)
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel(r"$S_{\mathrm{MU}}$ [dB, max $=0$]"); ax.legend(fontsize=7)
    ax.set_title(r"this scene, replayed at each $\varrho$")
    ax = axs[1]
    for j, r in enumerate(rk["rhos"]):
        v = np.sort(rk["g"][r])
        rms = float(np.sqrt(np.mean(v ** 2)))
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), "-" + MK[j], color=PAL[j], ms=4, markevery=30,
                label=rf"$\varrho={r:g}$: RMS {rms:.1f}$^\circ$")
    ax.set_xlabel(r"MUSIC's GOSPA [deg]"); ax.set_ylabel(r"fraction of scenes $\le$"); ax.legend(fontsize=7)
    ax.set_title(rf"{D['N_DRAW']} scenes per $\varrho$"); ax.grid(True, color="#e3e3e3")
    _save(fig, path)


def fig_fisher(path):
    c = D["crb"]
    fig, axs = plt.subplots(2, 3, figsize=(FIG_W, FIG_H))
    _heat(axs[0, 0], np.abs(c["D"]), r"$|\dot{\mathbf A}|$ [1/rad]", ann=True, fmt="%.2f", cb=False, xl=r"$m$", yl=r"$n$")
    _heat(axs[0, 1], np.abs(c["Pp"] @ c["D"]), r"$|\mathbf P_A^\perp\dot{\mathbf A}|$", ann=True, fmt="%.2f", cb=False,
          xl=r"$m$", yl=r"$n$")
    _heat(axs[0, 2], np.abs(c["G"]), r"$|\mathbf G|$", ann=True, fmt="%.2f", cb=False)
    _heat(axs[1, 0], np.abs(c["Ps"].T), r"$|\mathbf P^T|$", ann=True, fmt="%.0f", cb=False)
    _heat(axs[1, 1], c["J"], r"$\mathbf J$", ann=True, fmt="%.0f", cb=False)
    ax = axs[1, 2]
    m = np.arange(1, len(c["crb"]) + 1)
    ax.bar(m, c["crb"], color=PAL[0], width=0.5)
    for k, v in zip(m, c["crb"]):
        ax.text(k, v, rf"${dg(v, 2)}$", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(m); ax.set_xlabel(r"source $m$"); ax.set_title(r"$\sqrt{\mathrm{CRB}(\theta_m)}$ [deg]")
    _save(fig, path)


def fig_sigma(path):
    L, s = D["lite"], D["sigma"]
    gt = np.sort(D["model"]["gt"])
    o = np.argsort(L["mu"])
    r = L["mu"][o] - gt
    sg = L["sig"][o]
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, FIG_H * 0.7))
    ax = axs[0]
    sig = np.logspace(-1.3, 1.5, 300)
    for m in range(len(r)):
        nll = np.log(sig) + r[m] ** 2 / (2 * sig ** 2)
        ax.semilogx(sig, nll, color=PAL[m], lw=1.5, label=rf"source {m + 1}: $r={dg(r[m])}$")
        ax.plot(abs(r[m]), np.log(abs(r[m])) + 0.5, "v", ms=8, color=PAL[m], mfc="white", label=r"minimum, $\sigma=|r|$" if m == 0 else None)
        ax.plot(sg[m], np.log(sg[m]) + r[m] ** 2 / (2 * sg[m] ** 2), MK[m + 1], ms=9, color=PAL[m], mec=INK,
                label=rf"network $\sigma={dg(sg[m], 2)}$")
    ax.set_ylim(-2.5, 6); ax.set_xlabel(r"$\sigma$ [deg]"); ax.set_ylabel(r"$\mathcal L_{\mathrm{NLL}}$"); ax.legend(fontsize=6)
    ax.set_title(r"this scene: the loss per source"); ax.grid(True, color="#e3e3e3")
    ax = axs[1]
    rr, ss = np.abs(s["r"]).ravel(), s["sig"].ravel()
    ax.loglog(ss, rr, ".", color=PAL[0], alpha=0.35, ms=4, label=r"one source of one scene")
    q = np.quantile(ss, np.linspace(0, 1, 7))
    b = np.clip(np.searchsorted(q, ss, side="right") - 1, 0, len(q) - 2)
    xs = [np.sqrt(np.mean(ss[b == k] ** 2)) for k in range(len(q) - 1)]
    ys = [np.sqrt(np.mean(rr[b == k] ** 2)) for k in range(len(q) - 1)]
    ax.loglog(xs, ys, "s-", color=PAL[1], ms=8, mec=INK, label=r"RMS $r$ per $\sigma$ sixth")
    lim = [min(ss.min(), rr[rr > 0].min()), max(ss.max(), rr.max())]
    ax.loglog(lim, lim, ":", color=INK, label=r"calibrated: RMS $r=\sigma$")
    ax.set_xlabel(r"network $\sigma_m$ [deg]"); ax.set_ylabel(r"$|r_m|$ [deg]"); ax.legend(fontsize=6)
    ax.set_title(rf"{D['N_DRAW']} scenes of this cell")
    _save(fig, path)


def boot():
    """build_deck._pair_word's paired bootstrap for the shown cell, Lite against DoAFormer."""
    b = D["boot"]
    ga, gb = (b["g"][m] for m in b["rows"])
    idx = np.random.default_rng(B._BOOT_SEED).integers(0, b["n"], (B._BOOT, b["n"]))
    rms = lambda v: np.sqrt(np.mean(v ** 2, axis=-1))
    diff = rms(ga[idx]) - rms(gb[idx])
    lo, hi = np.percentile(diff, B._BOOT_CI)
    word = "beats" if hi < 0 else ("trails" if lo > 0 else "ties with")
    assert word == B._pair_word(D["cell"], D["col"], *b["rows"]), word
    return dict(diff=diff, lo=float(lo), hi=float(hi), word=word, ga=float(rms(ga)), gb=float(rms(gb)))


def fig_gospa(path):
    G = D["gospa"]
    bt = boot()
    gt = np.sort(D["model"]["gt"])
    fig, axs = plt.subplots(1, 3, figsize=(FIG_W, FIG_H * 0.66), gridspec_kw={"width_ratios": [1, 0.8, 1.6]})
    for ax, name in zip(axs[:2], ("Lite", "MUSIC raw")):
        s = G["sets"][name]
        lab = (r"Lite" if name == "Lite" else r"MUSIC, raw")
        _heat(ax, s["D"], rf"{lab}: GOSPA ${dg(s['gospa'], 2)}$", ann=True, fmt="%.1f", cb=False,
              xt=(range(len(s["est"])), [rf"${dg(v)}$" for v in s["est"]]), yt=(range(len(gt)), [rf"${dg(v)}$" for v in gt]),
              xl=r"estimate $\hat m$", yl=(r"truth $m$" if name == "Lite" else None), vmin=0, vmax=G["c"] ** G["p"])
        for i, j in zip(s["rows"], s["cols"]):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=PAL[1], lw=2.5))
    ax = axs[2]
    ax.hist(bt["diff"], bins=40, color=PAL[0], alpha=0.85)
    ax.axvline(0, color=INK, lw=1.2)
    for v in (bt["lo"], bt["hi"]):
        ax.axvline(v, color=PAL[1], ls="--", lw=1.4)
    ax.set_xlabel(r"$\mathcal G^\star_{\mathrm{Lite}}-\mathcal G^\star_{\mathrm{DoAFormer}}$ [deg]")
    ax.set_title(rf"{B._BOOT} paired resamples: Lite {bt['word']} DoAFormer")
    _save(fig, path)


FIGS = {"model": fig_model, "tokens": fig_tokens, "encoder": fig_encoder, "decoder": fig_decoder, "coh": fig_coh,
        "map": fig_map, "prior": fig_prior, "dict": fig_dict, "factors": fig_factors, "layer": fig_layer, "eig": fig_eig,
        "music_terms": fig_music_terms, "project": fig_project, "sweeps": fig_sweeps, "rank": fig_rank,
        "surface": fig_surface, "music_rho": fig_music_rho, "fisher": fig_fisher, "sigma": fig_sigma, "gospa": fig_gospa}


# --------------------------------------------------------------------------- #
#                                  content                                    #
# --------------------------------------------------------------------------- #
def _scene():
    m = D["model"]
    return (f"Scene: two-path pair (ϱ = {m['rho_cell']:g}), synthetic, seed {D['seed']}, SNR {m['snr']:.1f} dB; "
            f"truth {', '.join(f'{t:.1f}°' for t in np.sort(m['gt']))}.")


CODE_ROOT = Path(__file__).resolve().parents[1]      # the repo: code references are relative to it
CODE_REF = re.compile(r"([A-Za-z_][\w.]*) \((?:([\w/]+\.py))?:(\d+)\)")   # "name (file:line)" or "name (:line)"


def _code_lines(code):
    """Each 'name (file:line)' and 'name (:line)' of a code reference, with the line read from the source now: typed
    by hand they went stale when the files grew (2026-12-20)."""
    cur = [None]

    def fix(m):
        name, f = m[1], m[2] or cur[0]
        cur[0] = f
        short = name.split(".")[-1]
        lines = (CODE_ROOT / f).read_text(encoding="utf-8").splitlines()
        defs = [i for i, l in enumerate(lines, 1) if re.search(rf"^\s*(def|class)\s+{re.escape(short)}\b", l)]
        hit = defs or [i for i, l in enumerate(lines, 1) if re.search(rf"^\s*{re.escape(short)}\s*=", l)]
        if not hit:
            raise KeyError(f"{name}: no definition in {f}")
        return f"{name} ({m[2] or ''}:{min(hit, key=lambda i: abs(i - int(m[3])))})"   # several: the nearest
    return CODE_REF.sub(fix, code)


def _notes(code, data):
    code = _code_lines(code)
    return (f"Code: {code}\nData: deck/interview_deep_data.py ({data}), cached in data/simulations/results/interview_deep.pkl; "
            f"each array is asserted equal to the production code's.\n{_scene()}")


# Symbols a step shows that its own where-line does not introduce. Each step's where-line lists these and its
# keys, less those already defined higher on the same slide page: every symbol on a page is defined on it.
USES = {
    "lite2": {1: ["Z", "transp"], 3: ["dp_QKV", "dh", "transp"], 5: ["dp_Ah", "dp_QKV", "Hm"], 6: ["Hm", "LN", "MHA"],
              7: ["Hm"]},
    "lite3": {1: ["transp"], 2: ["qm", "LN", "MHA", "transp"], 3: ["dm", "Wqkv", "dh", "dp_sm", "transp"],
              4: ["dm", "LN", "FFN"], 5: ["dm", "transp"]},
    "lite4": {2: ["A", "herm"], 3: ["Apinv", "herm"], 4: ["Pls"], 5: ["rho"]},
    "lite5": {1: ["m"], 2: ["A", "herm"], 3: ["Pp", "PA"], 4: ["Pp", "R", "dp_tr", "thv"], 5: ["M", "thv"],
              6: ["mu", "sig", "thv", "m"], 7: ["thv"]},
    "du1": {2: ["T", "herm", "ag"], 3: ["s", "g"]},
    "du2": {1: ["pic"], 2: ["dp_Bcos"], 3: ["dlam"], 4: ["vth", "dlam", "lam", "p", "lam0"]},
    "du3": {1: ["X"], 2: ["gamma", "g"], 3: ["Ad", "dp_I", "Dg", "dp_diag", "herm"], 4: ["vs", "lam"],
            5: ["Dg", "UV", "om", "herm", "dp_Y", "dp_I"], 6: ["Bm", "dp_Y", "Ad", "dp_I"], 7: ["Bm", "T"], 8: ["lam", "p"]},
    "du4": {1: ["dp_chi", "T"]},
    "du6": {1: ["thv", "m"], 2: ["rho", "N", "T", "R", "thv"], 4: ["thraw", "thv"], 5: ["Cset"]},
    "music1": {1: ["herm"], 2: ["nu", "N"], 3: ["N"], 4: ["En", "dp_Es", "herm"]},
    "music2": {1: ["herm"], 2: ["En", "ag", "M", "N", "herm"], 3: ["En", "ag", "herm"], 4: ["g", "thg"]},
    "ref2": {1: ["a"], 2: ["Id", "Abar"], 3: ["Pm", "R", "herm", "theta"], 4: ["fm"]},
    "ref4": {1: ["fm", "thv"], 2: ["R", "dp_tr", "fm", "thv"]},
    "D1": {5: ["X", "A", "dp_alpha", "dp_eps"], 6: ["dp_alpha", "j"], 7: ["xt", "herm", "A"], 8: ["xt", "herm", "T"]},
    "D2": {3: ["Ra", "E12", "vrho"], 4: ["Ra", "E12", "vrho"], 5: ["N"]},
    "D3": {1: ["xt", "A", "al", "Id"], 2: ["N", "T", "etan", "xt", "A", "al"], 3: ["al", "xt"], 4: ["xt", "R", "T"],
           5: ["etan", "N", "Pp", "R", "dp_tr"], 6: ["llik", "N", "T", "Pp", "R", "dp_tr"], 7: ["R", "thv", "dp_tr"],
           8: ["R", "herm", "M", "theta", "PA"]},
    "D4": {1: ["A", "theta"], 2: ["a", "herm"], 3: ["R", "dp_tr"], 4: ["a", "Pm", "R", "herm", "fm"], 5: ["m", "M"]},
    "D5": {1: ["A", "Ra", "herm", "etan", "Id", "i"], 2: ["Rtrue", "e", "etan", "i", "M", "A", "herm"],
           3: ["En", "a", "herm", "theta"], 4: ["Ra", "herm"], 5: ["En", "a", "herm", "thv"]},
    "D6": {1: ["a", "theta", "thv"], 2: ["Apinv", "R", "herm", "Pp", "X", "fro", "T", "N", "M"], 3: ["Adot", "herm"],
           4: ["T", "dp_eta_h", "dp_G", "Pls"], 5: ["J", "thv", "m"], 6: ["Pp", "Adot", "Pls"]},
    "D7": {1: ["fro", "g", "k"], 2: ["Ad", "herm", "Bm", "X"], 3: ["Gam", "Ad", "herm", "lamp", "X"],
           4: ["i", "herm", "lamp", "X"], 5: ["vs", "lam"], 6: ["gamma", "Bg", "T", "p"]},
    "D10": {1: ["X", "mu", "sig"], 2: ["sig", "mu", "tstar"], 3: ["sig", "rm", "LNLL"], 4: ["sig", "X", "rm"],
            5: ["mu", "LNLL"], 6: ["sg", "mu", "sig"]},
    "D11": {1: ["thv", "mu", "sig"], 2: ["llik", "N", "T", "dp_tr", "thv"], 3: ["beta", "N", "T", "Pp", "R", "dp_tr", "mu", "sig"],
            4: ["beta", "mu"], 5: ["beta"]},
    "D12": {2: ["dp_C"], 3: ["cG", "M", "Mhat"], 5: ["dp_C"], 6: ["dp_cell"]},
    "ml1": {1: ["dp_tr"], 2: ["herm"], 3: ["herm", "dp_tr", "R"], 4: ["R", "herm"], 5: ["s", "g", "thg"]},
    "iaa2": {1: ["dp_diag", "herm", "G"], 2: ["eta", "herm", "g"], 3: ["dp_Rnot", "herm", "T"], 4: ["Reta", "dp_Rnot", "herm"],
             5: ["eta", "T", "dp_ahat"], 6: ["eta", "G", "g"]},
    "ssn3": {1: ["X", "N", "T", "herm", "dp_tr", "nel"], 2: ["herm", "Id"], 3: ["Rb", "dp_tr", "herm", "Id"], 4: ["Rz", "r", "dp_tr"],
             5: ["R", "Rz", "dp_tr"]},
}
# Symbols a "how it forms" slide shows (figure ticks, titles) beyond its listed ones.
FORM_USES = {"lite1": ["dp_Rrow", "dp_xc"], "lite2": ["dp_Rrow", "dp_xc"], "lite3": ["dp_Rrow", "dp_xc"],
             "D1": ["an"], "D12": ["dp_G12"]}


def _apply_uses(out):
    """USES and FORM_USES into the specs; every key must be a legend symbol."""
    for sp in out:
        pid = sp["id"].split("_")[1]
        if sp["kind"] == "steps":
            for k, keys in USES.get(pid, {}).items():
                sp["steps"][k - 1]["uses"] = list(keys)
        else:
            sp["keys"] += [k for k in FORM_USES.get(pid, []) if k not in sp["keys"]]
    bad = sorted({k for ks in [*[k for u in USES.values() for k in u.values()], *FORM_USES.values()] for k in ks
                  if k not in A.SYM})
    assert not bad, f"USES keys with no symbol: {bad}"
    return out


def _st(eq=None, why="", keys=(), ex=None, txt=None):
    return dict(eq=eq, txt=txt, why=why, keys=list(keys), ex=ex or {})


def _steps(pid, parent, part, theme, title, steps, code, data, sub=None):
    return dict(id=f"dd_{pid}_steps", parent=parent, kind="steps", part=part, theme=theme,
                title=f"{title}: step by step",
                sub=sub or "Each step: sizes in gray at each term's bottom right, its purpose on the right, new symbols below it",
                steps=steps, notes=_notes(code, data))


def _form(pid, parent, part, theme, title, fig, bullets, eqs, keys, code, data, ex=None, sub=None):
    return dict(id=f"dd_{pid}_form", parent=parent, kind="form", part=part, theme=theme, title=f"{title}: how it forms",
                sub=sub or "The real run, plotted matrix by matrix", fig=fig, caption=_scene(), bullets=bullets, eqs=eqs,
                keys=list(keys), ex=ex or {}, notes=_notes(code, data))


def _specs():
    z = DIM
    N, T, M, G, d, dh, nh = z["N"], z["T"], z["M"], z["G"], z["d"], z["dh"], z["nh"]
    NN, NT, TN, N1, NM, MT, M1, MM, MN = (sz(N, N), sz(N, T), sz(T, N), sz(N, 1), sz(N, M), sz(M, T), sz(M, 1), sz(M, M), sz(M, N))
    TOK, TD = sz(N + T, 2 * N), sz(N + T, d)
    mo, mu_, du, rf, L, cr = D["model"], D["music"], D["du"], D["refine"], D["lite"], D["crb"]
    gt = np.sort(mo["gt"])
    th = lambda a: r"$%s$" % dgs(a)
    lite_t, du_t, mu_t, rf_t = (A.ALGS[k]["theme"] for k in ("lite", "du", "music", "ref"))
    trR = float(np.real(np.trace(mo["R"])))
    out = []

    # ----------------------------------------------------------------- C1: Lite
    out.append(_steps("lite1", "lite1", "C", lite_t, "C1.1 Tokens", [
        _st(U(r"\hat{\mathbf R}", NN) + r"=\frac1T\," + U(r"\mathbf X", NT) + r"\;" + U(r"\mathbf X^H", TN),
            r"Second-order statistics of the scene. Hermitian, so its rows hold all of it.", ["R", "X", "T", "herm"],
            {"T": str(T)}),
        _st(U(r"\check{\mathbf R}", NN) + r"=\frac{\hat{\mathbf R}}{\lVert\hat{\mathbf R}\rVert_F},\qquad" + U(r"\check{\mathbf X}", NT)
            + r"=\frac{\mathbf X}{\lVert\mathbf X\rVert_F}",
            r"Unit Frobenius norm: the network sees the pattern, never the absolute power.", ["dp_Rn", "dp_Xn", "fro"],
            {"fro": r"$\lVert\hat{\mathbf R}\rVert_F=%.0f$, $\lVert\mathbf X\rVert_F=%.0f$" % (np.linalg.norm(mo["R"]), np.linalg.norm(mo["x"]))}),
        _st(U(r"\mathbf z_n", sz(1, 2 * N)) + r"=[\operatorname{Re}\check{\mathbf R}_{n,:}\ \ \operatorname{Im}\check{\mathbf R}_{n,:}],\quad n=1..N",
            r"One token per sensor row. Real and imaginary parts side by side: the network is real.", ["zn", "nel", "N"]),
        _st(U(r"\mathbf z_{N+t}", sz(1, 2 * N)) + r"=[\operatorname{Re}\check{\mathbf X}_{:,t}^T\ \ \operatorname{Im}\check{\mathbf X}_{:,t}^T],\quad t=1..T",
            r"One token per snapshot. It keeps the phases the covariance averages away.", ["transp"]),
        _st(U(r"\mathbf Z", TOK) + r"=[\mathbf z_1;\ \dots;\ \mathbf z_{N+T}]",
            r"$N+T=%d$ tokens of $2N=%d$ numbers: the network's whole input." % (N + T, 2 * N), ["Z"]),
    ], "DoAFormer._tokens (src/models_pack/doa_former.py:127), in float32", "_lite"))
    out.append(_form("lite1", "lite1", "C", lite_t, "C1.1 Tokens", "tokens",
                     [("Top:", "real and imaginary parts of the normalised covariance and snapshots."),
                      ("Bottom:", "the tokens as columns: 1–5 covariance rows, 6–13 snapshots."),
                      ("Read:", "the covariance tokens are smooth; the snapshot tokens carry each phase.")],
                     [r"\mathbf Z=[\operatorname{Re}\,|\,\operatorname{Im}]\begin{bmatrix}\check{\mathbf R}\\ \check{\mathbf X}^T\end{bmatrix}"],
                     ["Z", "dp_Rn", "dp_Xn", "transp"], "DoAFormer._tokens (src/models_pack/doa_former.py:127)", "_lite",
                     ex={"Z": r"$%d\times%d$" % L["Z"].shape}))

    out.append(_steps("lite2", "lite2", "C", lite_t, "C1.2 Transformer encoder", [
        _st(U(r"\mathbf H_0", TD) + r"=\operatorname{LN}\big(" + U(r"\mathbf Z", TOK) + r"\;" + U(r"\mathbf W_{\mathrm{in}}", sz(2 * N, d))
            + r"+\mathbf 1\mathbf b_{\mathrm{in}}^T\big)+" + U(r"\mathbf P_{\mathrm{pos}}", TD),
            r"Lift each token to width $d$. The position row says which sensor or snapshot it is.",
            ["dp_H0", "Win", "dp_bin", "LN", "Ppos", "d"], {"d": str(d)}),
        _st(U(r"\mathbf Q_h", sz(N + T, dh)) + r"=\mathbf H" + U(r"\mathbf W_{Q,h}", sz(d, dh))
            + r",\ \ \mathbf K_h=\mathbf H\mathbf W_{K,h},\ \ \mathbf V_h=\mathbf H\mathbf W_{V,h}",
            r"Each of the %d heads asks its own question (Q), indexes (K) and reads content (V). Each adds a bias." % nh,
            ["dp_QKV", "Wqkv", "dp_h", "Hm", "dh"], {"dh": str(dh)}),
        _st(U(r"\mathbf L_h", sz(N + T, N + T)) + r"=\frac{\mathbf Q_h\mathbf K_h^T}{\sqrt{d_h}}",
            r"Every token scores every token. $\sqrt{d_h}$ keeps the scores near one.", ["dp_Lh"]),
        _st(U(r"\mathcal A_h", sz(N + T, N + T)) + r"=\operatorname{softmax}_{\mathrm{row}}(\mathbf L_h)",
            r"Each row becomes weights that sum to 1: how much a token reads from each other one.", ["dp_Ah", "dp_sm"]),
        _st(U(r"\operatorname{MHA}(\mathbf H)", TD) + r"=[\mathcal A_1\mathbf V_1\ \cdots\ \mathcal A_{%d}\mathbf V_{%d}]\," % (nh, nh)
            + U(r"\mathbf W_O", sz(d, d)),
            r"The heads' reads side by side, mixed back to width $d$.", ["MHA", "dp_WO"]),
        _st(r"\mathbf H\leftarrow\operatorname{LN}\big(\mathbf H+\operatorname{MHA}(\mathbf H)\big),\ \ "
            r"\mathbf H\leftarrow\operatorname{LN}\big(\mathbf H+\operatorname{FFN}(\mathbf H)\big)",
            r"Residual plus normalisation: each layer is a correction. FFN: $%d\to%d\to%d$ per token, ReLU." % (d, L["ffn"], d),
            ["FFN"]),
        _st(txt=r"%d such layers. Their output $\mathbf H$ (%s) is the memory the decoder reads." % (L["n_enc"], "$" + TD + "$"),
            why=r"No dropout at inference: the same input gives the same memory."),
    ], "DoAFormer.forward (src/models_pack/doa_former.py:158): input_proj, input_norm, pos_embed, encoder", "_lite"))
    out.append(_form("lite2", "lite2", "C", lite_t, "C1.2 Transformer encoder", "encoder",
                     [("Top:", "the embedded tokens, then layer 1's logits and weights for head 1."),
                      ("Bottom:", "each layer's weights, averaged over the heads, then the memory."),
                      ("Read:", "rows sum to 1; bright cells are what a token reads.")],
                     [r"\mathcal A_h=\operatorname{softmax}_{\mathrm{row}}\Big(\frac{\mathbf Q_h\mathbf K_h^T}{\sqrt{d_h}}\Big)"],
                     ["dp_H0", "dp_Lh", "dp_Ah", "dp_QKV", "Hm", "dh"],
                     "DoAFormer.forward (src/models_pack/doa_former.py:158); nn.MultiheadAttention weights per head", "_lite",
                     ex={"dh": str(dh)}))

    out.append(_steps("lite3", "lite3", "C", lite_t, "C1.3 Decoder: angle and uncertainty", [
        _st(U(r"[\mathbf q_1\ \mathbf q_2]^T", sz(M, d)),
            r"One learned query per source. The count $M$ is given, so $M$ queries run.", ["qm", "M"], {"M": str(M)}),
        _st(r"[\mathbf d_1\ \mathbf d_2]^T\leftarrow\operatorname{LN}\big([\mathbf q_1\ \mathbf q_2]^T+\operatorname{MHA}(\cdot)\big)",
            r"The queries first see each other, so two need not chase one source.", ["dm"]),
        _st(U(r"\mathcal A^{\times}_h", sz(M, N + T)) + r"=\operatorname{softmax}_{\mathrm{row}}\Big(\frac{(\mathbf d\mathbf W_{Q,h})"
            r"(\mathbf H\mathbf W_{K,h})^T}{\sqrt{d_h}}\Big)",
            r"Cross-attention: each source's query reads the %d-token memory." % (N + T), ["dp_Axh", "Hm"]),
        _st(U(r"\mathbf d_m", sz(d, 1)) + r"\leftarrow\operatorname{LN}(\mathbf d_m+\text{read}),\ \ "
            r"\mathbf d_m\leftarrow\operatorname{LN}\big(\mathbf d_m+\operatorname{FFN}(\mathbf d_m)\big)",
            r"%d decoder layer: $\mathbf d_m$ now sums up source $m$." % L["n_dec"], ["m"]),
        _st(r"u_m=" + U(r"\mathbf v^T", sz(1, d)) + r"\;" + U(r"\mathbf d_m", sz(d, 1)) + r"+v_0,\qquad\mu_m=%g^\circ\tanh(u_m)" % round(L["scale_deg"]),
            r"tanh keeps every angle inside the $\pm%g^\circ$ cone." % round(L["scale_deg"]), ["dp_u", "vh", "dp_v0", "mu"],
            {"dp_u": r"$u=%s$" % ", ".join("%.2f" % v for v in L["u_mu"]), "mu": th(L["mu"])}),
        _st(r"\sigma_m=\sigma_{\mathrm{lo}}\Big(\frac{\sigma_{\mathrm{hi}}}{\sigma_{\mathrm{lo}}}\Big)^{\operatorname{sigmoid}(u^\sigma_m)}",
            r"A log scale between $%s$ and $%s$: $\sigma$ spans orders of magnitude." % (dg(L["sig_lo"], 2), dg(L["sig_hi"], 0)),
            ["sig", "sl", "dp_sigm"], {"sig": r"$%s$ (from $u^\sigma=%s$)" % (dgs(L["sig"], 2), ", ".join("%.2f" % v for v in L["u_sig"]))}),
    ], "DoAFormerLite._decode (src/models_pack/doa_former_lite.py:199); decoder layer post-norm", "_lite"))
    out.append(_form("lite3", "lite3", "C", lite_t, "C1.3 Decoder: angle and uncertainty", "decoder",
                     [("Top:", "where each source's query reads, per head; columns are the tokens."),
                      ("Bottom left:", "tanh maps the angle head's output into the cone."),
                      ("Bottom right:", "the uncertainty head on a log scale, between its limits.")],
                     [r"\mu_m=%g^\circ\tanh(u_m)" % round(L["scale_deg"])],
                     ["dp_Axh", "dp_u", "mu", "sig", "sl"], "DoAFormerLite._decode (src/models_pack/doa_former_lite.py:199)",
                     "_lite", ex={"mu": th(L["mu"]), "sig": r"$%s$" % dgs(L["sig"], 2)}))

    P = L["P"]
    out.append(_steps("lite4", "lite4", "C", lite_t, "C1.4 Pair coherence → likelihood weight", [
        _st(U(r"\mathbf A(\boldsymbol\mu)", NM) + r"=[\mathbf a(\mu_1)\ \mathbf a(\mu_2)]",
            r"The steering vectors at the network's angles, on the nearest $%g^\circ$ grid angle." % L["step"],
            ["A", "a", "mu"], {"mu": th(L["mu"])}),
        _st(U(r"\mathbf A^{+}", MN) + r"=(" + U(r"\mathbf A^H\mathbf A", MM) + r")^{-1}\mathbf A^H",
            r"Least-squares unmixing: snapshots in, the two waveforms out.", ["Apinv"]),
        _st(U(r"\mathbf P", MM) + r"=\mathbf A^{+}" + U(r"\hat{\mathbf R}", NN) + r"\mathbf A^{+H}",
            r"The fitted waveforms' covariance: powers on the diagonal, their correlation off it.", ["Pls", "R"],
            {"Pls": r"$|P_{11}|=%.0f$, $|P_{22}|=%.0f$, $|P_{12}|=%.0f$" % (abs(P[0, 0]), abs(P[1, 1]), abs(P[0, 1]))}),
        _st(r"\rho=\frac{|P_{12}|}{\sqrt{P_{11}P_{22}}}",
            r"0 for independent waveforms, 1 when one path echoes the other.", ["rho", "Pab"], {"rho": "%.2f" % L["rho"]}),
        _st(r"\beta=\beta_{\mathrm{inc}}^{\,1-\rho}\,\beta_{\mathrm{coh}}^{\,\rho}",
            r"A geometric blend of two tuned weights: $\beta$ sets the fit's say in the readout.", ["beta", "bb"],
            {"beta": "%.2f" % L["beta"], "bb": "%g, %g" % (L["beta_inc"], L["beta_coh"])}),
    ], "DoAFormerLite.pair_coherence (src/models_pack/doa_former_lite.py:180), _decode (:199)", "_lite"))
    out.append(_form("lite4", "lite4", "C", lite_t, "C1.4 Pair coherence → likelihood weight", "coh",
                     [("Left:", "the steering phases at the network's two angles."),
                      ("Middle:", "the unmixing matrix and the fitted source covariance."),
                      ("Right:", "this scene's coherence on the tuned β curve.")],
                     [r"\rho=\frac{|P_{12}|}{\sqrt{P_{11}P_{22}}}"], ["A", "Apinv", "Pls", "rho", "beta", "Pab"],
                     "DoAFormerLite.pair_coherence (src/models_pack/doa_former_lite.py:180)", "_lite",
                     ex={"rho": "%.2f" % L["rho"], "beta": "%.2f" % L["beta"]}))

    nwin = int(round(2 * L["win"] / L["step"])) + 1
    out.append(_steps("lite5", "lite5", "C", lite_t, "C1.5 MAP readout", [
        _st(U(r"\mathbf A(\boldsymbol\theta)", NM) + r",\quad\theta_m\in\{%g^\circ,\ %g^\circ,\ \dots,\ %g^\circ\}" % (L["grid"][0], round(L["grid"][1], 1), round(L["grid"][-1])),
            r"A candidate pair from the $%g^\circ$ grid of %s angles." % (L["step"], f"{len(L['grid']):,}"), ["A", "thv"]),
        _st(U(r"\mathbf P_A", NN) + r"=\mathbf A(\mathbf A^H\mathbf A)^{-1}\mathbf A^H,\quad" + U(r"\mathbf P_A^\perp", NN) + r"=\mathbf I-\mathbf P_A",
            r"Projectors onto the pair's two steering vectors, and away from them.", ["PA", "Pp", "Id"]),
        _st(r"\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]=\operatorname{tr}\hat{\mathbf R}-\operatorname{tr}[\mathbf P_A\hat{\mathbf R}]",
            r"Snapshot power the pair leaves unexplained. The code fits every pair in closed form.", ["dp_tr", "R"],
            {"R": r"$\operatorname{tr}\hat{\mathbf R}=%.0f$" % trR}),
        _st(r"\beta\,NT\ln\operatorname{tr}[\mathbf P_A^\perp(\boldsymbol\theta)\hat{\mathbf R}]",
            r"The concentrated negative log-likelihood (slide %s), over $NT=%d$ samples, tempered by $\beta$." % (IV.ref("D3"), N * T),
            ["beta", "N", "T"], {"beta": "%.2f" % L["beta"]}),
        _st(r"+\sum_{m=1}^{M}\frac{(\theta_m-\mu_m)^2}{2\sigma_m^2}",
            r"The network's Gaussian prior: a quadratic pull toward $\mu_m$, weaker when $\sigma_m$ is large.", ["mu", "sig", "m"],
            {"mu": th(L["mu"]), "sig": r"$%s$" % dgs(L["sig"], 2)}),
        _st(r"|\theta_m-\mu_m|\le\min(%g^\circ,\kappa\sigma_m),\quad|\theta_1-\theta_2|\ge%g^\circ" % (L["win"], L["min_gap"]),
            r"Search only near the network: at most $%d\times%d$ pairs." % (nwin, nwin), ["kap"], {"kap": "%g" % L["kappa"]}),
        _st(r"\hat{\boldsymbol\theta}=\arg\min_{\boldsymbol\theta}(\text{fit}+\text{prior}),\ \text{then a parabola per angle}",
            r"The lowest-cost pair, refined below the grid step.", ["thatv"], {"thatv": th(L["est"])}),
    ], "map_refine_c2f (src/models_pack/doa_former_lite.py:104), map_joint_refine (:29); E.fit_pairs closed form", "_lite"))
    out.append(_form("lite5", "lite5", "C", lite_t, "C1.5 MAP readout", "map",
                     [("Left:", "the fit term alone: its valley runs along a ridge of near-equal pairs."),
                      ("Middle:", "the prior alone: an ellipse around the network's angles."),
                      ("Right:", "their sum picks one point of the valley near the network.")],
                     [r"\beta NT\ln\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]+\sum_m\frac{(\theta_m-\mu_m)^2}{2\sigma_m^2}"],
                     ["beta", "N", "T", "Pp", "R", "mu", "sig", "thatv", "dp_tr"],
                     "map_joint_refine (src/models_pack/doa_former_lite.py:29), as algo_deck_figures.figs_former", "_lite",
                     ex={"thatv": th(L["est"]), "beta": "%.2f" % L["beta"]}))

    # ----------------------------------------------------------------- C2: DU
    az = du["az"]
    out.append(_steps("du1", "du1", "C", du_t, "C2.1 MFOCUSS front end", [
        _st(U(r"\tilde{\mathbf A}", sz(N, G)) + r"=[\tilde{\mathbf a}_1\ \cdots\ \tilde{\mathbf a}_G],\quad\theta_g=%g^\circ..%g^\circ" % (az[0], az[-1]),
            r"The dictionary: one steering vector every $%g^\circ$." % round(az[1] - az[0], 2), ["Ad", "ag", "G", "g", "thg"],
            {"G": f"{G:,}".replace(",", "{,}")}),
        _st(U(r"s(\theta_g)", "1") + r"=\frac1T\sum_{t=1}^{T}\frac{|\tilde{\mathbf a}_g^H\mathbf x_t/T|^2}{\overline{\lVert\tilde{\mathbf a}\rVert^2}}",
            r"Beamscan power per atom: the snapshot energy each direction collects (the code's scaling).",
            ["s", "xt", "dp_abar"]),
        _st(r"\gamma^{(0)}_g=\frac{s(\theta_g)}{\lVert s\rVert_2}",
            r"Start weights: the beamscan scaled to unit norm, one per atom.", ["gamma"]),
        _st(U(r"\lambda^0_k,\ p^0_k", r"%d\ \mathrm{each}" % du["K"]) + r",\quad k=1..K",
            r"MFOCUSS's own schedule for this scene: DU's starting point.", ["lam0", "k", "K"],
            {"lam0": "%g, %g (constant)" % (du["lam0"][0], du["p0"][0]) if np.allclose(du["lam0"], du["lam0"][0]) else "%g, %g" % (du["lam0"][0], du["p0"][0]),
             "K": str(du["K"])}),
    ], "HofDOA.mfocuss_schedules (src/methods_pack/hof_doa.py:344); bf_spectrum (src/methods_pack/hof_doa.py:89)", "_du"))
    out.append(_form("du1", "du1", "C", du_t, "C2.1 MFOCUSS front end", "dict",
                     [("Top:", "the dictionary's phases: each column is one direction."),
                      ("Bottom left:", "each snapshot's beamscan, and their mean."),
                      ("Bottom right:", "the mean, scaled: MFOCUSS's start weights.")],
                     [r"\gamma^{(0)}_g=\frac{s(\theta_g)}{\lVert s\rVert_2}"], ["Ad", "ag", "s", "gamma", "thg"],
                     "bf_spectrum (src/methods_pack/hof_doa.py:89)", "_du"))

    out.append(_steps("du2", "du2", "C", du_t, "C2.2 Learned layer shifts", [
        _st(U(r"\mathcal B", sz(du["K"], du["n_basis"])) + r",\quad\mathcal B_{kb}=\cos\frac{\pi b(k-1)}{K-1}",
            r"%d smooth cosines over %d layers. The code counts layers from 0." % (du["n_basis"], du["K"]),
            ["dp_Bcos", "dp_b", "k", "K"]),
        _st(U(r"\boldsymbol\Delta^{\lambda}", sz(du["K"], 1)) + r"=\Delta_{\max}\tanh\big(\mathcal B\,"
            + U(r"\boldsymbol\vartheta^{\lambda}", sz(du["n_basis"], 1)) + r"/\Delta_{\max}\big)"
            + r",\quad\boldsymbol\Delta^{p}\ \text{likewise}",
            r"A smooth log-odds shift per layer from %d numbers per shift; one set per regime." % du["n_basis"],
            ["dlam", "dmax", "vth"],
            {"vth": r"$\vartheta^\lambda_0=%.2f$, $\vartheta^p_0=%.2f$" % (du["theta"][0][0], du["theta"][1][0]),
             "dmax": "%g" % du["s_max"]}),
        _st(r"\operatorname{logit}\lambda_k=\operatorname{logit}\lambda^0_k+\Delta^{\lambda}_k,\qquad"
            r"\operatorname{logit}p_k=\operatorname{logit}p^0_k+\Delta^{p}_k",
            r"Shift MFOCUSS's schedule in log-odds: $\lambda_k$ and $p_k$ stay strictly inside $(0,1)$.",
            ["lam", "p", "lam0", "logit"],
            {"lam": "%.2g .. %.2g" % (du["lam"].min(), du["lam"].max()), "p": "%.2g .. %.2g" % (du["p"].min(), du["p"].max())}),
        _st(txt=r"$\boldsymbol\vartheta=\mathbf 0\Rightarrow\Delta^\lambda_k=\Delta^p_k=0$: $\lambda_k=\lambda^0_k$, $p_k=p^0_k$ in every layer.",
            why=r"DU starts exactly at MFOCUSS, its classical special case."),
    ], "DUHofMFOCUSS.shifts (src/models_pack/du_hof_mfocuss.py:78), bounded (:84), schedules (:91)", "_du"))
    out.append(_form("du2", "du2", "C", du_t, "C2.2 Learned layer shifts", "factors",
                     [("Top:", "the six basis columns and the learned coefficients."),
                      ("Bottom left:", "the bounded shifts: one log-odds shift per layer."),
                      ("Bottom right:", "MFOCUSS's schedule (hollow) and DU's (filled), below 1.")],
                     [r"\Delta^{\lambda}_k=\Delta_{\max}\tanh\big((\mathcal B\boldsymbol\vartheta^{\lambda})_k/\Delta_{\max}\big)"],
                     ["dp_Bcos", "vth", "dlam", "dmax", "lam0", "lam", "p", "k"],
                     "DUHofMFOCUSS.shifts (src/models_pack/du_hof_mfocuss.py:78)", "_du"))

    out.append(_steps("du3", "du3", "C", du_t, "C2.3 Unrolled MFOCUSS layers", [
        _st(U(r"\mathbf Y", NT) + r"=\chi\,\mathbf X,\quad\chi=\frac{c_{\mathrm{rms}}}{\mathrm{rms}(\mathbf X)}",
            r"A fixed input scale, so $\lambda$ means the same in every scene.", ["dp_Y", "dp_chi", "dp_crms"],
            {"dp_chi": "%.3g" % du["nf"], "dp_crms": "%g" % du["nf_rms"]}),
        _st(r"\mathcal I_k=\{g:\gamma_g>\gamma_{\mathrm{th}}\},\quad" + U(r"\mathbf D", r"m_k\times m_k") + r"=\operatorname{diag}(\sqrt{\gamma_g})_{g\in\mathcal I_k}",
            r"Prune dead atoms; weight the live ones by their root weight.", ["dp_I", "dp_gth", "dp_mk", "Dg", "dp_diag"],
            {"dp_mk": r"$m_1=%d$, then %s" % (du["m1"], ", ".join(str(v) for v in du["live"][1:4])),
             "dp_gth": r"$10^{%.1f}$" % np.log10(du["prune"])}),
        _st(U(r"\tilde{\mathbf A}_{\mathcal I}\mathbf D", r"%d\times m_k" % N) + r"=" + U(r"\mathbf U", NN)
            + r"\operatorname{diag}(\varsigma_i)\," + U(r"\mathbf V^H", r"%d\times m_k" % N),
            r"Thin SVD: at most $N=%d$ singular values, whatever the atom count." % N, ["UV", "vs", "i"]),
        _st(r"\omega_i=\frac{\sqrt{\varsigma_i}}{\varsigma_i+\sqrt{\lambda_k}}",
            r"The reference code's filter: a ridge on $\sqrt{\varsigma_i}$ that damps weak directions.", ["om", "lam"],
            {"om": ", ".join("%.2g" % v for v in du["om"]), "lam": "%.2g" % du["lam"][0]}),
        _st(U(r"\mathbf B_{\mathcal I}", r"m_k\times%d" % T) + r"=\mathbf D\mathbf V\operatorname{diag}(\omega_i)\mathbf U^H\mathbf Y",
            r"Each live atom's waveform estimate: a ridge regression on the grid.", ["Bm"]),
        _st(r"\mathbf B_{\mathcal I}\leftarrow\mathbf B_{\mathcal I}\,\frac{\lVert\mathbf Y\rVert_F}{\lVert\tilde{\mathbf A}_{\mathcal I}\mathbf B_{\mathcal I}\rVert_F}",
            r"Rescale so the model carries the input's energy.", ["fro"]),
        _st(r"\gamma_g\leftarrow\Big(\frac1T\sum_{t}|B_{gt}|^2\Big)^{1-p_k/2}",
            r"New weights from each atom's power: strong atoms grow, weak ones fade.", ["gamma", "p"]),
        _st(txt=r"Repeat, layer $k+1$ with $(\lambda_{k+1},p_{k+1})$: here all %d layers run." % du["K_run"],
            why=r"The code also stops early once $\mathbf B$ stops changing."),
    ], "HofDOA.mfocuss_core (src/methods_pack/hof_doa.py:207); layer 1 rebuilt by hand and asserted equal", "_du"))
    out.append(_form("du3", "du3", "C", du_t, "C2.3 Unrolled MFOCUSS layers", "layer",
                     [("Top:", "layer 1: weights before and after, the SVD and its filter, and U."),
                      ("Bottom left:", "the waveform estimate per atom after layer 1."),
                      ("Bottom middle:", "MFOCUSS power after each layer."),
                      ("Bottom right:", "kept atoms per layer: they die until a few remain.")],
                     [r"\mathbf B_{\mathcal I}=\mathbf D\mathbf V\operatorname{diag}(\omega_i)\mathbf U^H\mathbf Y"],
                     ["gamma", "dp_gth", "vs", "om", "UV", "Bm", "SMF", "dp_mk"],
                     "HofDOA.mfocuss_core (src/methods_pack/hof_doa.py:207)", "_du",
                     ex={"dp_mk": ", ".join(str(v) for v in du["live"][-3:]) + " (last layers)"}))

    out.append(_steps("du4", "du4", "C", du_t, "C2.4 Power spectrum + peaks", [
        _st(U(r"S_{\mathrm{MF}}(\theta_g)", r"%s\ \mathrm{values}" % f"{G:,}".replace(",", "{,}")) + r"=10\log_{10}\Big(\frac{1}{\chi^2T}\sum_{t}|B_{gt}|^2\Big)",
            r"Each atom's power after the last layer, in dB, back at the input's scale.", ["SMF", "Bm"]),
        _st(r"\operatorname{findpeaks}_M^{\,\delta_{\min}}\big(S_{\mathrm{MF}}:|\theta_g|\le%g^\circ\big)" % mu_["cone"],
            r"The $M$ largest local maxima in the cone, at least $\delta_{\min}$ apart.", ["fp", "dmin", "thraw"],
            {"dmin": dg(mu_["min_dist"], 0), "thraw": th(du["raw"])}),
    ], "HofDOA.mfocuss (src/methods_pack/hof_doa.py:355)", "_du"))

    w0 = du
    out.append(_steps("du6", "du6", "C", du_t, "C2.6 Prior refine", [
        _st(r"\mathcal C=\{(\theta_1,\theta_2):\theta_2-\theta_1>\delta_{\min},\ |\theta_m-\hat\theta^{\mathrm{raw}}_m|\le%g^\circ\}\cup\{\hat{\boldsymbol\theta}^{\mathrm{raw}},\hat{\boldsymbol\theta}^{\mathrm{ref}}\}" % w0["win"],
            r"Grid pairs near DU's own angles, plus its pair and the plain refinement.", ["Cset", "thraw", "thref", "dmin"],
            {"thraw": th(w0["raw"]), "thref": th(w0["ref"])}),
        _st(r"w(\rho)\," + U(r"NT", str(w0["NT"])) + r"\ln\operatorname{tr}[\mathbf P_A^\perp(\boldsymbol\theta)\hat{\mathbf R}]",
            r"The fit: the concentrated ML cost of each candidate, weighted.", ["w", "Pp", "dp_tr"]),
        _st(r"w(\rho)=W_{\mathrm{inc}}^{\,1-\rho}W_{\mathrm{coh}}^{\,\rho},\quad\rho\ \text{at}\ \hat{\boldsymbol\theta}^{\mathrm{ref}}",
            r"A coherent-looking pair gets a smaller $w$: moving costs relatively more.", ["WW", "rho"],
            {"WW": "%.0f, %.0f" % (w0["w_inc"], w0["w_coh"]), "rho": "%.2f" % w0["coh"], "w": "%.0f" % w0["w"]}),
        _st(r"+\sum_m\big(\theta_m-\hat\theta^{\mathrm{raw}}_m\big)^2",
            r"The prior: each degree moved from DU's own angle costs its square.", ["m"]),
        _st(r"\hat{\boldsymbol\theta}=\arg\min_{\boldsymbol\theta\in\mathcal C}(\cdot)",
            r"The lowest cost; on a tie, the smaller move.", ["thatv"], {"thatv": th(w0["est"])}),
    ], "du_deploy (deck/eval_150.py:515), prior_candidates, prior_pick, fit_pairs (:475), coherence (:400)", "_du"))
    out.append(_form("du6", "du6", "C", du_t, "C2.6 Prior refine", "prior",
                     [("Left:", "the weighted fit: a valley through near-equal pairs."),
                      ("Middle:", "the squared move from DU's own pair."),
                      ("Right:", "the sum: the deployed pair sits between the two.")],
                     [r"w(\rho)NT\ln\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]+\sum_m(\theta_m-\hat\theta^{\mathrm{raw}}_m)^2"],
                     ["w", "N", "T", "Pp", "R", "thraw", "thref", "thatv"], "du_deploy (deck/eval_150.py:515)", "_du",
                     ex={"w": "%.0f" % w0["w"]}))

    # ----------------------------------------------------------------- C3: MUSIC
    nu = mu_["nu"] / mu_["nu"][0]
    out.append(_steps("music1", "music1", "C", mu_t, "C3.1 Noise subspace", [
        _st(U(r"\hat{\mathbf R}", NN) + r"=" + U(r"\mathbf E", NN) + r"\operatorname{diag}(\nu_1,\dots,\nu_N)\,\mathbf E^H",
            r"Hermitian, so real eigenvalues and orthonormal eigenvectors.", ["R", "dp_E", "nu", "dp_diag"]),
        _st(r"\nu_1\ge\nu_2\ge\dots\ge\nu_N",
            r"Largest first. Here the second is only %.0f\,\%% of the first: coherence." % (100 * nu[1]), ["i"],
            {"i": "1..%d" % N}),
        _st(U(r"\mathbf E_s", NM) + r"=[\mathbf e_1\ \cdots\ \mathbf e_M],\qquad" + U(r"\mathbf E_n", sz(N, N - M)) + r"=[\mathbf e_{M+1}\ \cdots\ \mathbf e_N]",
            r"Split after the first $M$ columns: signal and noise subspaces.", ["dp_Es", "En", "e", "M"]),
        _st(U(r"\mathbf E_n\mathbf E_n^H", NN) + r"=\mathbf I-\mathbf E_s\mathbf E_s^H",
            r"The projector onto the noise subspace: MUSIC measures every direction against it.", ["Id"]),
    ], "HofDOA.music (src/methods_pack/hof_doa.py:269): eigh, Calc_noise_subspace_En", "_music"))
    out.append(_form("music1", "music1", "C", mu_t, "C3.1 Noise subspace", "eig",
                     [("Top:", "the covariance's magnitude and phase, and its sorted eigenvalues."),
                      ("Bottom:", "the eigenvectors, then the two projectors."),
                      ("Read:", "one large eigenvalue: the coherent pair fills one direction.")],
                     [r"\mathbf E_s\mathbf E_s^H+\mathbf E_n\mathbf E_n^H=\mathbf I"], ["R", "nu", "dp_E", "dp_Es", "En", "Id"],
                     "HofDOA.music (src/methods_pack/hof_doa.py:269)", "_music",
                     ex={"nu": ", ".join("%.2g" % v for v in nu) + r" ($\times\nu_1$)"}))

    out.append(_steps("music2", "music2", "C", mu_t, "C3.2 MUSIC spectrum", [
        _st(U(r"\mathbf E_n^H\tilde{\mathbf a}_g", sz(N - M, 1)),
            r"How much of atom $g$ lies in the noise subspace.", ["En", "ag"]),
        _st(r"\lVert\mathbf E_n^H\tilde{\mathbf a}_g\rVert^2=\sum_{i=M+1}^{N}|\mathbf e_i^H\tilde{\mathbf a}_g|^2",
            r"%d terms per atom; a true direction makes every one small." % (N - M), ["e", "i"]),
        _st(r"10\log_{10}\frac{1}{\lVert\mathbf E_n^H\tilde{\mathbf a}_g\rVert^2}",
            r"Invert: small leakage becomes a tall peak.", []),
        _st(U(r"S_{\mathrm{MU}}(\theta_g)", r"%s\ \mathrm{values}" % f"{G:,}".replace(",", "{,}")) + r"=(\cdot)-\max_g(\cdot)+\max_g10\log_{10}s(\theta_g)",
            r"Shifted to the beamscan's peak level, as the reference code does. The shape is unchanged.", ["SMU", "s"]),
    ], "HofDOA.music (src/methods_pack/hof_doa.py:269)", "_music"))
    out.append(_form("music2", "music2", "C", mu_t, "C3.2 MUSIC spectrum", "music_terms",
                     [("Left:", "each noise eigenvector's leakage over the grid, and their sum."),
                      ("Right:", "the inverse in dB, shifted: one peak between the two sources."),
                      ("Why:", "coherence merges the pair into one signal direction.")],
                     [r"S^{\mathrm{lin}}\propto\frac{1}{\sum_{i>M}|\mathbf e_i^H\tilde{\mathbf a}_g|^2}"], ["e", "ag", "En", "SMU", "s", "Slin"],
                     "HofDOA.music (src/methods_pack/hof_doa.py:269)", "_music", ex={"SMU": "peak " + th(mu_["raw"])}))

    out.append(_steps("music3", "music3", "C", mu_t, "C3.3 Edge-skip + peak search", [
        _st(r"\text{report nothing if }\arg\max_g s(\theta_g)\in\{1,G\}",
            r"A beamscan maximum on the dictionary's edge means no source in view.", ["s", "g", "G"]),
        _st(r"\{\hat\theta_m\}=\operatorname{findpeaks}_{M}^{\,\delta_{\min}}\big(S_{\mathrm{MU}}:\ |\theta_g|\le%g^\circ\big)" % mu_["cone"],
            r"At most $M$ local maxima in the cone, largest first, $\delta_{\min}$ apart.", ["fp", "that", "dmin", "SMU"],
            {"dmin": dg(mu_["min_dist"], 0)}),
    ], "HofDOA._skip_edge_ml (src/methods_pack/hof_doa.py:161), _read_db (:322)", "_music"))

    S = mu_["spec"]
    Sl = 10 ** (S / 10)
    tau = 10 * np.log10(Sl.min() + mu_["wp"] * (Sl.max() - Sl.min()))
    out.append(_steps("music4", "music4", "C", mu_t, "C3.4 Weak-peak filter", [
        _st(U(r"S^{\mathrm{lin}}", r"%s\ \mathrm{values}" % f"{G:,}".replace(",", "{,}")) + r"=10^{S_{\mathrm{MU}}/10}",
            r"Back to linear power.", ["Slin"]),
        _st(r"\tau_{\mathrm{wp}}=10\log_{10}\big(S^{\mathrm{lin}}_{\min}+%g\,(S^{\mathrm{lin}}_{\max}-S^{\mathrm{lin}}_{\min})\big)" % mu_["wp"],
            r"%.0f\,\%% of the spectrum's range, in dB." % (100 * mu_["wp"]), ["dp_tau"], {"dp_tau": "%.1f dB" % tau}),
        _st(r"\text{drop }\hat\theta_m\ \text{if}\ S_{\mathrm{MU}}(\hat\theta_m)<\tau_{\mathrm{wp}}",
            r"Weak peaks are noise. MUSIC's output here: one angle.", ["that"], {"that": th(mu_["raw"])}),
    ], "HofDOA._read_db (src/methods_pack/hof_doa.py:322)", "_music"))

    # ----------------------------------------------------------------- C4: the ML refinement
    add = rf["steps"][0]
    sweeps = [s for s in rf["steps"] if s["step"] == "sweep"]
    out.append(_steps("ref1", "ref1", "C", rf_t, "C4.1 Seeds", [
        _st(U(r"\boldsymbol\theta^{(0)}", r"\le%d\times1" % M) + r"=\operatorname{sort}(\text{the method's angles})_{1:M}",
            r"Start from the method's own angles, at most $M$ of them.", ["dp_th0", "M"], {"dp_th0": "MUSIC's " + th(rf["seeds"])}),
    ], "ml_ap_doa (deck/eval_150.py:209): th = sorted(seeds)[:M]", "_refine"))
    out.append(_steps("ref2", "ref2", "C", rf_t, "C4.2 Add missing sources", [
        _st(U(r"\mathbf A_{\bar m}", sz(N, len(add["others"]))) + r"=[\mathbf a(%s)]" % dgs(add["others"]),
            r"The angles found so far: here MUSIC's one seed.", ["Abar"]),
        _st(U(r"\mathbf P^\perp_{\bar m}", NN) + r"=\mathbf I-\mathbf A_{\bar m}\mathbf A_{\bar m}^{+}",
            r"Remove what the found source explains.", ["Pm", "Apinv"]),
        _st(r"f_m(\theta)=\frac{" + U(r"\mathbf a^H", sz(1, N)) + r"\mathbf P^\perp_{\bar m}\hat{\mathbf R}\mathbf P^\perp_{\bar m}" + U(r"\mathbf a", N1)
            + r"}{\mathbf a^H\mathbf P^\perp_{\bar m}\mathbf a}",
            r"Power a new source at $\theta$ would add: the 1-D fit of slide %s." % IV.ref("D4"), ["fm", "a"]),
        _st(r"\theta_{\mathrm{new}}=\operatorname{pick}(f_m)",
            r"The best peak at least $\delta_{\min}$ from the found angles: here %s." % th(add["to"]), ["pick", "dmin"]),
    ], "ml_ap_doa (deck/eval_150.py:209): while len(th) < M, profile(perp(th)), pick", "_refine"))
    out.append(_form("ref2", "ref2", "C", rf_t, "C4.2 Add missing sources", "project",
                     [("Left:", "the projector that removes the seed's direction."),
                      ("Middle:", "numerator and denominator of the 1-D fit."),
                      ("Right:", "their ratio: the second source appears at its peak.")],
                     [r"f_m(\theta)=\frac{\mathbf a^H\mathbf P^\perp_{\bar m}\hat{\mathbf R}\mathbf P^\perp_{\bar m}\mathbf a}{\mathbf a^H\mathbf P^\perp_{\bar m}\mathbf a}"],
                     ["Pm", "a", "R", "fm"], "ml_ap_doa (deck/eval_150.py:209), profile/perp", "_refine",
                     ex={"fm": "peak " + th(add["to"])}))
    first = sweeps[0]
    out.append(_steps("ref3", "ref3", "C", rf_t, "C4.3 Climb to the lobe top", [
        _st(r"g\leftarrow\arg\max_{g'\in\{g-1,\,g+1\}}f_m(\theta_{g'})",
            r"Look one grid step to each side.", ["fm", "g"]),
        _st(r"\text{move while }f_m(\theta_{g'})>f_m(\theta_g)",
            r"Stop at the top of the angle's own lobe: a seed keeps its lobe.", ["theta"],
            {"theta": r"$%s\to%s$" % (dg(first["frm"]), dg(first["to"]))}),
    ], "climb (deck/eval_150.py:174)", "_refine"))
    out.append(_steps("ref4", "ref4", "C", rf_t, "C4.4 Alternating sweeps", [
        _st(r"\text{for }m=1..M:\ \ \mathbf P^\perp_{\bar m}\text{ from the other angles},\ \ \theta_m\leftarrow\operatorname{climb}(f_m,\theta_m)",
            r"Each angle climbs its own lobe, the others projected out.", ["climb", "Pm", "m"]),
        _st(U(r"F(\boldsymbol\theta)", "1") + r"=\operatorname{tr}[\mathbf P_A\hat{\mathbf R}]=\operatorname{tr}[\mathbf P_{A_{\bar m}}\hat{\mathbf R}]+f_m(\theta_m)",
            r"A climb never lowers the joint fit; a spacing jump can (slide %s)." % IV.ref("D4"), ["dp_F", "PA", "PAm"],
            {"dp_F": "%.1f $\\to$ %.1f" % (rf["steps"][0]["fit"], rf["steps"][-1]["fit"])}),
        _st(txt=r"Stop when no angle moves %g$^\circ$, or after %d sweeps." % (rf["tol"], rf["max_iter"]),
            why=r"Here %d sweeps; the result %s." % (max(s["sweep"] for s in sweeps), th(rf["est"]))),
    ], "ml_ap_doa (deck/eval_150.py:209), local=True", "_refine"))
    out.append(_form("ref4", "ref4", "C", rf_t, "C4.4 Alternating sweeps", "sweeps",
                     [("Left:", "each update's 1-D fit: where the angle started and ended."),
                      ("Right:", "the joint fit after each update; here it never falls."),
                      ("Read:", "after the first sweep the angles barely move.")],
                     [r"F=\operatorname{tr}[\mathbf P_{A_{\bar m}}\hat{\mathbf R}]+f_m(\theta_m)"], ["fm", "dp_F", "PAm", "R"],
                     "ml_ap_doa (deck/eval_150.py:209) log of every update", "_refine", ex={"dp_F": "%.1f" % rf["steps"][-1]["fit"]}))
    out.append(_steps("ref5", "ref5", "C", rf_t, "C4.5 Cone-edge drop", [
        _st(r"M\ge2:\ \text{drop }\hat\theta_m\ \text{if}\ |\hat\theta_m|=%g^\circ" % D["ml_grid"]["cone"],
            r"An end sample is no peak: that lobe's top lies outside the cone.", ["that", "M"]),
    ], "drop_cone_edge (deck/eval_150.py:339)", "_refine"))

    # ----------------------------------------------------------------- Task 75: beamscan, IAA passes, SubspaceNet surrogate
    ml_t, iaa_t, ssn_t = (A.ALGS[k]["theme"] for k in ("ml", "iaa", "ssn"))
    Gs = f"{G:,}".replace(",", "{,}")
    sci = lambda v: r"%.1f\times10^{%d}" % (v / 10 ** np.floor(np.log10(v)), np.floor(np.log10(v)))
    g_bf = int(np.argmax(mu_["s"]))
    out.append(_steps("ml1", "ml1", "C", ml_t, "%s.1 Beamscan spectrum" % IV.SEC_NO["ml"], [
        _st(r"\hat{\boldsymbol\theta}=\arg\max_{\boldsymbol\theta}\operatorname{tr}[" + U(r"\mathbf P_A(\boldsymbol\theta)", NN)
            + U(r"\hat{\mathbf R}", NN) + r"]",
            r"The concentrated ML of slide %s, for any number of sources." % IV.ref("D3"), ["thv", "PA", "R"]),
        _st(r"M=1:\quad" + U(r"\mathbf P_A", NN) + r"=\frac{\mathbf a\mathbf a^H}{\mathbf a^H\mathbf a}",
            r"One source: the projector onto one steering vector.", ["a", "M"]),
        _st(r"\operatorname{tr}[\mathbf P_A\hat{\mathbf R}]=\frac{\mathbf a^H\hat{\mathbf R}\,\mathbf a}{\mathbf a^H\mathbf a}="
            + U(r"\tilde{\mathbf a}(\theta)^H", sz(1, N)) + r"\hat{\mathbf R}\,\tilde{\mathbf a}(\theta)",
            r"A rank-one trace is one quadratic form: the power a unit-norm beam collects.", ["at"]),
        _st(U(r"s(\theta_g)", "1") + r"=\frac{\tilde{\mathbf a}_g^H\hat{\mathbf R}\,\tilde{\mathbf a}_g}{T^2},\quad g=1..G",
            r"On the dictionary's unit-norm atoms. The code's $1/T^2$ is one constant: the peaks stay.",
            ["s", "ag", "thg", "g", "G", "T"], {"G": Gs}),
        _st(r"\hat\theta=\arg\max_{\theta_g}s(\theta_g)",
            r"One source: the top atom. Here %s, between the truths %s. For $M\ge2$ the code reads $M$ peaks "
            r"(block 3), not the joint ML (section %s)." % (th(mu_["az"][g_bf]), th(gt), IV.SEC_NO["ml2d"]), ["that"]),
    ], "bf_spectrum (src/methods_pack/hof_doa.py:147), called by HofDOA.ml (src/methods_pack/hof_doa.py:300)", "_music"))

    ia = D["iaa"]
    assert ia["lam"] == 0.0                                  # the slide says: no loading, no noise term
    out.append(_steps("iaa2", "iaa2", "C", iaa_t, "%s.2 IAA passes" % IV.SEC_NO["iaa"], [
        _st(U(r"\mathbf R_\eta", NN) + r"=" + U(r"\tilde{\mathbf A}", sz(N, G)) + r"\operatorname{diag}(\eta_1,\dots,\eta_G)\,\tilde{\mathbf A}^H",
            r"The covariance the current powers predict. Hof's loading is 0: no noise term.", ["Reta", "Ad", "eta"]),
        _st(U(r"\mathbf R_{\eta,\bar g}", NN) + r"=\mathbf R_\eta-\eta_g\tilde{\mathbf a}_g\tilde{\mathbf a}_g^H",
            r"What atom $g$ sees as interference: every other atom's power.", ["dp_Rnot", "ag"]),
        _st(U(r"\hat\alpha_{g,t}", "1") + r"=\frac{\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\mathbf x_t}"
            r"{\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\tilde{\mathbf a}_g}",
            r"Weighted least squares for atom $g$: the other lobes are down-weighted, not ignored.", ["dp_ahat", "xt"]),
        _st(r"\frac{\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}}{\tilde{\mathbf a}_g^H\mathbf R_{\eta,\bar g}^{-1}\tilde{\mathbf a}_g}"
            r"=\frac{\tilde{\mathbf a}_g^H\mathbf R_\eta^{-1}}{\tilde{\mathbf a}_g^H\mathbf R_\eta^{-1}\tilde{\mathbf a}_g}",
            r"Matrix inversion lemma: one inverse serves all $G$ atoms. Here the sides differ by $%s$; "
            r"the code's pseudo-inverse is the inverse ($\mathbf R_\eta$'s condition number peaks at $\approx%s$)."
            % (sci(ia["lemma"]), sci(max(ia["conds"]))),
            []),
        _st(r"\eta_g\leftarrow\sum_{t=1}^{T}|\hat\alpha_{g,t}|^2",
            r"The new power: the waveform estimate's energy, summed over snapshots (no $1/T$).", []),
        _st(r"\text{stop if }\frac1G\sum_g|\Delta\eta_g|^2<%s,\ \text{at most %d passes}" % (sci(ia["tol"]), ia["iters"]),
            (r"Here all %d passes ran" % ia["passes"] if ia["passes"] == ia["iters"] else r"Here it stopped after %d passes" % ia["passes"])
            + r": the last change was $%s$. The threshold is absolute: it depends on the input's power." % sci(ia["dist"][-1]),
            ["deta"]),
    ], "HofDOA.iaa (src/methods_pack/hof_doa.py:362)", "_iaa"))

    sn = D["ssn"]
    out.append(_steps("ssn3", "ssn3", "C", ssn_t, "%s.3 Surrogate covariance" % IV.SEC_NO["ssn"], [
        _st(U(r"\bar{\mathbf X}", NT) + r"=\frac{\mathbf X}{\sqrt{\operatorname{mean}_{n,t}|X_{nt}|^2}},\quad"
            + U(r"\bar{\mathbf R}", NN) + r"=\tfrac1T\bar{\mathbf X}\bar{\mathbf X}^H",
            r"Unit mean power, so $\operatorname{tr}\bar{\mathbf R}=N$ at any input level (here %g)." % sn["tr_Rb"], ["Xb", "Rb"]),
        _st(r"\mathbf C^H\mathbf C+\mathbf I\succeq\mathbf I",
            r"Hermitian, every eigenvalue at least 1, whatever the CNN outputs. Here the smallest is %.4f." % sn["K_min"],
            ["Cn", "Id", "dp_succ"]),
        _st(U(r"\mathbf R_z", NN) + r"=\frac{\bar{\mathbf R}}{\operatorname{tr}\bar{\mathbf R}}+r\,\frac{\mathbf C^H\mathbf C+\mathbf I}"
            r"{\operatorname{tr}(\mathbf C^H\mathbf C+\mathbf I)}",
            r"Two unit-trace terms; the learned $r$ weights the CNN's.", ["Rz", "r"], {"r": "%.3f" % sn["r"]}),
        _st(r"\operatorname{tr}\mathbf R_z=1+r,\qquad\text{the CNN term's share}=\frac{r}{1+r}",
            r"Here %.0f\,\%% of $\mathbf R_z$'s trace is the CNN's." % (100 * sn["r"] / (1 + sn["r"])), []),
        _st(r"r=0:\ \mathbf R_z=\hat{\mathbf R}/\operatorname{tr}\hat{\mathbf R}",
            r"The same eigenvectors as $\hat{\mathbf R}$: at $r=0$ the network is MUSIC. Training starts there.", []),
    ], "SubspaceNet.get_learned_covariance (src/models_pack/subspacenet.py:159); gram_diagonal_overload (src/utils.py:272)", "_ssn"))

    # ----------------------------------------------------------------- Part D companions
    th_ = "DUNCS"
    phi1 = 2 * np.pi * (IV.SP / IV.WL) * np.sin(np.deg2rad(gt[0]))
    out.append(_steps("D1", "D1", "D", th_, "D1. The array model", [
        _st(r"(n-1)\,\Delta\sin\theta", r"For $\theta>0$ element $n$'s path is this much shorter: it hears the wave earlier.", ["nel", "Dl", "theta"]),
        _st(U(r"a_n(\theta)", "1") + r"=e^{j(n-1)\phi(\theta)},\quad\phi(\theta)=2\pi\frac{\Delta}{\Lambda}\sin\theta",
            r"Narrowband: a delay is a phase. The bench reads $\mathbf a(\theta)$ from a measured table.",
            ["an", "j", "phi", "pic", "Lw"], {"phi": r"$%.2f$ rad at $%s$" % (phi1, dg(gt[0]))}),
        _st(U(r"\mathbf x_t", N1) + r"=" + U(r"\mathbf A(\boldsymbol\theta)", NM) + r"\;" + U(r"\boldsymbol\alpha_t", M1) + r"+" + U(r"\boldsymbol\varepsilon_t", N1),
            r"One snapshot: each source's waveform times its steering vector, plus noise.", ["xt", "A", "al", "epsv", "thv"],
            {"thv": th(gt)}),
        _st(U(r"\mathbf X", NT) + r"=" + U(r"\mathbf A", NM) + r"\;" + U(r"\boldsymbol\alpha", MT) + r"+" + U(r"\boldsymbol\varepsilon", NT),
            r"All $T$ snapshots at once, one column each.", ["X", "dp_alpha", "dp_eps", "T"], {"T": str(T)}),
        _st(r"\mathbf X=10^{\mathrm{SNR}/20}\,(\mathbf A\boldsymbol\alpha)\odot\boldsymbol\Psi+\boldsymbol\varepsilon",
            r"The bench's generator adds %g$^\circ$ phase noise per element and snapshot: a model mismatch." % mo["phase_noise_deg"],
            ["dp_snr", "dp_Xi", "had"], {"dp_snr": "%.1f dB" % mo["snr"]}),
        _st(r"\boldsymbol\alpha_{2,:}=\varrho\,e^{j\psi}\boldsymbol\alpha_{1,:}+\sqrt{1-\varrho^2}\,\boldsymbol\alpha'_{2,:}",
            r"Multipath: the second path repeats the first one's waveform.", ["vrho", "psi", "dp_alpha2"],
            {"vrho": "%g" % mo["rho_cell"], "psi": r"$%.2f$ rad ($%.0f^\circ$)" % (mo["path_phase"], np.rad2deg(mo["path_phase"]))}),
        _st(U(r"\mathbf R", NN) + r"=\mathbb E[\mathbf x_t\mathbf x_t^H]=\mathbf A" + U(r"\mathbf R_\alpha", MM) + r"\mathbf A^H+\eta\,\mathbf I",
            r"The signal part has rank at most $M$; the noise adds $\eta$ to the diagonal.", ["Rtrue", "Ex", "Ra", "etan", "Id"]),
        _st(U(r"\hat{\mathbf R}", NN) + r"=\frac1T\sum_{t=1}^{T}\mathbf x_t\mathbf x_t^H",
            r"What every method reads: the estimate from $T$ snapshots.", ["R"], {"R": r"$\operatorname{tr}\hat{\mathbf R}=%.0f$" % trR}),
    ], "doa_scenes.make_scene (deck/doa_scenes.py:157); the record its parts argument returns", "_model"))
    out.append(_form("D1", "D1", "D", th_, "D1. The array model", "model",
                     [("Top:", "steering phases, waveforms, the clean signal and the phase noise."),
                      ("Bottom:", "noise, the snapshots, and their covariance."),
                      ("Right end:", "the table's phase across the array against an ideal line array.")],
                     [r"\mathbf X=10^{\mathrm{SNR}/20}(\mathbf A\boldsymbol\alpha)\odot\boldsymbol\Psi+\boldsymbol\varepsilon"],
                     ["A", "dp_alpha", "dp_Xi", "dp_eps", "X", "R", "dp_snr"], "doa_scenes.make_scene (deck/doa_scenes.py:157)", "_model",
                     ex={"dp_snr": "%.1f dB" % mo["snr"]}))

    ray = np.rad2deg(IV.WL / IV.AP)
    out.append(_steps("D2", "D2", "D", th_, "D2. Resolution and rank", [
        _st(r"\theta_{\mathrm{Ray}}\approx\frac{\Lambda}{L\cos\theta},\quad L=(N-1)\Delta",
            r"About one beamwidth: two sources closer than this look like one lobe.", ["thR", "Lw", "L", "N", "Dl", "theta"],
            {"thR": r"$%.0f^\circ$ at broadside" % ray}),
        _st(U(r"\mathbf R_\alpha", MM) + r"=\begin{bmatrix}\mathcal E_1&\varrho\sqrt{\mathcal E_1\mathcal E_2}\,e^{-j\psi}\\ "
            r"\varrho\sqrt{\mathcal E_1\mathcal E_2}\,e^{j\psi}&\mathcal E_2\end{bmatrix}",
            r"Source powers on the diagonal, their correlation off it.", ["Ra", "E12", "vrho", "psi", "j"]),
        _st(r"\det\mathbf R_\alpha=\mathcal E_1\mathcal E_2(1-\varrho^2)",
            r"At $\varrho=1$ the determinant vanishes: the pair fills one direction.", []),
        _st(r"\mathrm{eig}(\mathbf R_\alpha)=\mathcal E_1(1\pm\varrho)\quad(\mathcal E_1=\mathcal E_2)",
            r"At $\varrho=%g$ the weaker direction is $%.0f\times$ weaker." % (mo["rho_cell"], (1 + mo["rho_cell"]) / (1 - mo["rho_cell"])), []),
        _st(r"\operatorname{rank}\hat{\mathbf R}\le\min(N,T)=%d" % min(N, T),
            r"$T=%d$ snapshots: the estimate is noisy, most at low SNR." % T, ["R", "T"]),
    ], "the bench's generator at three coherences, eval_150.cell_scenes(rho=...)", "_rank_music"))
    out.append(_form("D2", "D2", "D", th_, "D2. Resolution and rank", "rank",
                     [("Left:", "sorted eigenvalues over %d scenes per coherence." % D["N_DRAW"]),
                      ("Right:", "the second eigenvalue: it falls by orders of magnitude as ϱ → 1."),
                      ("Why it matters:", "MUSIC needs that second direction; ML does not.")],
                     [r"\mathrm{eig}(\mathbf R_\alpha)=\mathcal E_1(1\pm\varrho)"], ["nu", "i", "vrho"],
                     "eval_150.cell_scenes(rho=...) replays the cell at each coherence", "_rank_music",
                     sub="Each coherence redrawn over the cell's first %d scenes; every other draw kept" % D["N_DRAW"]))

    s_ = D["surface"]
    Fn = np.where(s_["ok"], s_["fit"], np.nan)
    jm = np.unravel_index(np.nanargmax(Fn), Fn.shape)
    out.append(_steps("D3", "D3", "D", th_, "D3. Deterministic ML", [
        _st(U(r"\mathbf x_t", N1) + r"\sim\mathcal{CN}(\mathbf A\boldsymbol\alpha_t,\ \eta\mathbf I)",
            r"Noise is white and Gaussian; the waveforms are unknown constants.", ["CN", "etan"]),
        _st(r"-\ell_{\mathbf X}=NT\ln\eta+\frac1\eta\sum_{t=1}^{T}\lVert\mathbf x_t-\mathbf A\boldsymbol\alpha_t\rVert^2+\mathrm{const}",
            r"The negative log-likelihood of all $NT=%d$ complex samples." % (N * T), ["llik"]),
        _st(U(r"\hat{\boldsymbol\alpha}_t", M1) + r"=" + U(r"\mathbf A^{+}", MN) + r"\;" + U(r"\mathbf x_t", N1),
            r"Best waveforms for given angles: least squares.", ["Apinv"]),
        _st(r"\sum_t\lVert\mathbf P_A^\perp\mathbf x_t\rVert^2=T\operatorname{tr}[" + U(r"\mathbf P_A^\perp", NN) + r"\hat{\mathbf R}]",
            r"What remains is the residual power.", ["Pp", "dp_tr"]),
        _st(r"\hat\eta=\tfrac1N\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]",
            r"Best noise power: the residual per element.", []),
        _st(r"-\ell_{\mathbf X}(\boldsymbol\theta)=NT\ln\operatorname{tr}[\mathbf P_A^\perp(\boldsymbol\theta)\hat{\mathbf R}]+\mathrm{const}",
            r"Only the angles remain: the concentrated likelihood.", ["thv"]),
        _st(r"\hat{\boldsymbol\theta}=\arg\max_{\boldsymbol\theta}\operatorname{tr}[" + U(r"\mathbf P_A", NN) + r"\hat{\mathbf R}]",
            r"Fit as much power as possible. The surface's maximum here:", ["PA", "thatv"],
            {"thatv": r"$%s$ ($%g^\circ$ grid)" % (dgs([s_["grid"][jm[0]], s_["grid"][jm[1]]]), s_["step"])}),
        _st(r"M=1:\ \operatorname{tr}[\mathbf P_a\hat{\mathbf R}]=\frac{\mathbf a^H\hat{\mathbf R}\mathbf a}{\mathbf a^H\mathbf a}=T^2\,s(\theta)",
            r"One source: the beamscan.", ["a", "s"]),
    ], "ml2d_criterion (deck/eval_150.py:144), fit_pairs (:475)", "_surface"))
    out.append(_form("D3", "D3", "D", th_, "D3. Deterministic ML", "surface",
                     [("Left:", "the fraction of power each pair explains, over the cone."),
                      ("Right:", "zoom: the alternating climb from MUSIC's seed (slide %s) to the top." % IV.ref("D4")),
                      ("Read:", "a ridge of near-equal pairs: why a prior or good seeds help.")],
                     [r"\operatorname{tr}[\mathbf P_A\hat{\mathbf R}]/\operatorname{tr}\hat{\mathbf R}"], ["PA", "R", "thv", "dp_tr"],
                     "fit_pairs (deck/eval_150.py:475) on every %s-degree pair; ml_ap_doa log for the path" % s_["step"], "_surface"))

    out.append(_steps("D4", "D4", "D", th_, "D4. Alternating projection", [
        _st(U(r"\mathbf A", NM) + r"=[" + U(r"\mathbf A_{\bar m}", sz(N, M - 1)) + r"\ \ " + U(r"\mathbf a(\theta)", N1) + r"]",
            r"Hold all angles but one fixed.", ["Abar", "a", "m"]),
        _st(U(r"\mathbf P_{[\mathbf A_{\bar m}\,\mathbf a]}", NN) + r"=\mathbf P_{A_{\bar m}}+\frac{\mathbf P^\perp_{\bar m}\mathbf a\mathbf a^H\mathbf P^\perp_{\bar m}}{\mathbf a^H\mathbf P^\perp_{\bar m}\mathbf a}",
            r"Adding a column adds its part orthogonal to the others.", ["PAm", "Pm"]),
        _st(r"\operatorname{tr}[\mathbf P_{[\mathbf A_{\bar m}\,\mathbf a]}\hat{\mathbf R}]=\operatorname{tr}[\mathbf P_{A_{\bar m}}\hat{\mathbf R}]+f_m(\theta)",
            r"The joint fit is a constant plus a 1-D function.", ["fm"]),
        _st(r"f_m(\theta)=\frac{\mathbf a^H\mathbf P^\perp_{\bar m}\hat{\mathbf R}\,\mathbf P^\perp_{\bar m}\mathbf a}{\mathbf a^H\mathbf P^\perp_{\bar m}\mathbf a}",
            r"Maximise it over $\theta$ alone: a 1-D search.", []),
        _st(txt=r"Sweep $m=1..M$ in turn; repeat until no angle moves.",
            why=r"A move to the top never lowers the fit; a spacing jump can. Path: slide %s." % IV.ref("D3")),
        _st(txt=r"%s points per source per sweep, against %s pairs on a 2-D grid." % tuple(f"{v:,}".replace(",", "{,}") for v in (IV.N_GRID, IV.N_PAIRS2D)),
            why=r"Linear in the grid instead of quadratic."),
    ], "ml_ap_doa (deck/eval_150.py:209)", "_refine"))

    out.append(_steps("D5", "D5", "D", th_, "D5. MUSIC and coherence", [
        _st(U(r"\mathbf R", NN) + r"=\mathbf A\mathbf R_\alpha\mathbf A^H+\eta\mathbf I,\quad(\nu_i,\mathbf e_i)",
            r"The true covariance and its eigenpairs.", ["Rtrue", "nu", "e"]),
        _st(r"\mathbf R\mathbf e_i=\eta\mathbf e_i\ (i>M)\Rightarrow\mathbf A\mathbf R_\alpha\mathbf A^H\mathbf e_i=\mathbf 0\Rightarrow"
            + U(r"\mathbf A^H\mathbf E_n", sz(M, N - M)) + r"=\mathbf 0",
            r"Noise eigenvectors are orthogonal to every true steering vector, if $\mathbf R_\alpha$ is full rank.", ["En", "Ra"]),
        _st(r"S^{\mathrm{lin}}(\theta)\propto\frac{1}{\lVert\mathbf E_n^H\mathbf a(\theta)\rVert^2}",
            r"So the inverse leakage peaks at the true angles.", ["Slin"]),
        _st(r"\varrho\to1:\ " + U(r"\mathbf R_\alpha", MM) + r"=" + U(r"\boldsymbol\zeta", M1) + r"\boldsymbol\zeta^H",
            r"Coherent: the signal space shrinks to one vector, $\mathbf A\boldsymbol\zeta$.", ["zeta", "vrho"]),
        _st(r"\mathbf E_n^H\mathbf a(\theta_m)\neq\mathbf 0",
            r"Then the peaks move or merge. Right plot: %d scenes per coherence." % D["N_DRAW"], []),
    ], "MUSIC as the bench runs it, at three coherences over the cell's scenes", "_rank_music"))
    out.append(_form("D5", "D5", "D", th_, "D5. MUSIC and coherence", "music_rho",
                     [("Left:", "this scene's MUSIC spectrum with the pair mixed at each coherence."),
                      ("Right:", "MUSIC's error over %d scenes per coherence." % D["N_DRAW"]),
                      ("Read:", "the two peaks merge as ϱ → 1; the error grows.")],
                     [r"S^{\mathrm{lin}}\propto1/\lVert\mathbf E_n^H\mathbf a(\theta)\rVert^2"], ["SMU", "vrho", "En", "a"],
                     "eval_150.cell_scenes(rho=...); MUSIC as the bench runs it", "_rank_music",
                     sub="The coherence redrawn over the cell's first %d scenes; every other draw kept" % D["N_DRAW"]))

    out.append(_steps("D6", "D6", "D", th_, "D6. The Cramér–Rao bound", [
        _st(U(r"\dot{\mathbf A}", NM) + r"=\Big[\frac{\partial\mathbf a}{\partial\theta}(\theta_1)\ \ \frac{\partial\mathbf a}{\partial\theta}(\theta_2)\Big]",
            r"How fast the array response moves: central differences on the table, $\pm%g^\circ$." % cr["dd"], ["Adot"]),
        _st(U(r"\mathbf P", MM) + r"=\mathbf A^{+}\hat{\mathbf R}\mathbf A^{+H},\quad" + U(r"\hat\eta", "1")
            + r"=\frac{\lVert\mathbf P_A^\perp\mathbf X\rVert_F^2}{T(N-M)}",
            r"Plug-ins from this scene: source covariance and noise power.", ["Pls", "dp_eta_h"], {"dp_eta_h": "%.2f" % cr["s2"]}),
        _st(U(r"\mathbf G", MM) + r"=\dot{\mathbf A}^H\mathbf P_A^\perp\dot{\mathbf A}",
            r"Derivative energy the other source cannot explain.", ["dp_G", "Pp"]),
        _st(U(r"\mathbf J", MM) + r"=\frac{2T}{\hat\eta}\operatorname{Re}\big[\mathbf G\odot\mathbf P^T\big]",
            r"Fisher information: more power, more snapshots, more information.", ["J", "had", "transp"],
            {"J": r"diagonal %.0f, %.0f" % (cr["J"][0, 0], cr["J"][1, 1])}),
        _st(r"\operatorname{CRB}(\theta_m)=[\mathbf J^{-1}]_{mm}",
            r"The variance floor for an unbiased estimator; its root in degrees here:", ["CRB"], {"CRB": r"$\sqrt{\cdot}=%s$" % dgs(cr["crb"], 2)}),
        _st(txt=r"Close pairs: $\mathbf P_A^\perp$ removes most of $\dot{\mathbf A}$. Coherence: $\mathbf P$ turns singular.",
            why=r"Both inflate the CRB."),
    ], "crb_scene (deck/eval_150.py:562), rebuilt step by step and asserted equal", "_crb"))
    out.append(_form("D6", "D6", "D", th_, "D6. The Cramér–Rao bound", "fisher",
                     [("Top:", "the derivatives, what survives the projection, and their energy."),
                      ("Bottom:", "the source covariance, the Fisher matrix, and the CRB."),
                      ("Read:", "coupling |J₁₂|/√(J₁₁J₂₂) = %.2f: the pair shares some information." % (
                          abs(cr["J"][0, 1]) / np.sqrt(cr["J"][0, 0] * cr["J"][1, 1])))],
                     [r"\mathbf J=\frac{2T}{\hat\eta}\operatorname{Re}[\mathbf G\odot\mathbf P^T]"],
                     ["Adot", "Pp", "dp_G", "Pls", "J", "CRB"], "crb_scene (deck/eval_150.py:562)", "_crb",
                     ex={"CRB": r"$\sqrt{\cdot}=%s$" % dgs(cr["crb"], 2)}))

    out.append(_steps("D7", "D7", "D", th_, "D7. MFOCUSS", [
        _st(r"\min_{\mathbf B}\ \lVert" + U(r"\tilde{\mathbf A}", sz(N, G)) + r"\;" + U(r"\mathbf B", sz(G, T)) + r"-" + U(r"\mathbf X", NT)
            + r"\rVert_F^2+\lambda_k\sum_{g}\lVert\mathbf B_{g,:}\rVert_2^{\,p_k}",
            r"Fit the snapshots with few active atoms: a row-sparse cost.", ["Ad", "Bm", "X", "lam", "p", "Bg"]),
        _st(r"\tilde{\mathbf A}^H(\tilde{\mathbf A}\mathbf B-\mathbf X)+\lambda'" + U(r"\boldsymbol\Gamma^{-1}", sz(G, G)) + r"\mathbf B=\mathbf 0",
            r"Set the gradient to zero; $\gamma_g=\lVert\mathbf B_{g,:}\rVert_2^{2-p_k}$.", ["lamp", "Gam", "gamma"]),
        _st(r"\mathbf B=\boldsymbol\Gamma\tilde{\mathbf A}^H(" + U(r"\tilde{\mathbf A}\boldsymbol\Gamma\tilde{\mathbf A}^H+\lambda'\mathbf I", NN) + r")^{-1}\mathbf X",
            r"Push-through: a $%d\times%d$ inverse instead of $%s\times%s$." % (N, N, f"{G:,}".replace(",", "{,}"), f"{G:,}".replace(",", "{,}")), ["Id"]),
        _st(r"\mathbf B=\mathbf D\mathbf V\operatorname{diag}\Big(\frac{\varsigma_i}{\varsigma_i^2+\lambda'}\Big)\mathbf U^H\mathbf X",
            r"The same through the SVD of $\tilde{\mathbf A}\mathbf D$.", ["Dg", "UV", "vs"]),
        _st(r"\omega_i=\frac{\sqrt{\varsigma_i}}{\varsigma_i+\sqrt{\lambda_k}}",
            r"The reference code's form: step 4's filter on $\sqrt{\varsigma_i}$ and $\sqrt{\lambda_k}$.", ["om"]),
        _st(r"\gamma_g\leftarrow\big(\tfrac1T\lVert\mathbf B_{g,:}\rVert_2^2\big)^{1-p_k/2}",
            r"Re-weight and repeat: weak atoms fade, peaks remain. The $1/T$ only rescales; $\lambda'$ absorbs it.", []),
    ], "mfocuss_core: the reference code's MFOCUSS, ported exactly", "_du"))
    out.append(_steps("D8", "D8", "D", th_, "D8. Deep unfolding", [
        _st(txt=r"One MFOCUSS iteration is one layer: $K=%d$ layers." % du["K"], why=r"The algorithm stays; only its schedule learns."),
        _st(U(r"\boldsymbol\Delta^{\lambda}", sz(du["K"], 1)) + r"=\Delta_{\max}\tanh\big("
            + U(r"\mathcal B", sz(du["K"], du["n_basis"])) + r"\;" + U(r"\boldsymbol\vartheta^{\lambda}", sz(du["n_basis"], 1))
            + r"/\Delta_{\max}\big)",
            r"A smooth, bounded per-layer shift from %d numbers. Plots: slide %s.2." % (du["n_basis"], IV.SEC_NO["du"]), ["dlam", "dmax", "dp_Bcos", "vth"]),
        _st(r"\operatorname{logit}\lambda_k=\operatorname{logit}\lambda^0_k+\Delta^{\lambda}_k,\quad p_k\ \text{likewise}",
            r"Shift MFOCUSS's own schedule; $\lambda_k,p_k$ stay inside $(0,1)$.", ["lam", "p", "lam0", "logit"]),
        _st(r"\boldsymbol\vartheta=\mathbf 0\Rightarrow\boldsymbol\Delta=\mathbf 0", r"DU starts exactly at MFOCUSS.", []),
        _st(txt=r"$%d\times2\times%d=%d$ learned numbers." % (IV.N_BASIS, IV.N_REG, IV.I.DU_PARAMS),
            why=r"Coefficients, times two shifts, times the regimes (one source, pair)."),
        _st(txt=r"CMA-ES searches $\boldsymbol\vartheta$: peak picking gives no gradient.",
            why=r"Objective: mean RMS-GOSPA ratio to MFOCUSS, plus the worst ratio's excess."),
    ], "the DU model's shifts(), bounded() and schedules() (src/models_pack)", "_du"))
    out.append(_steps("D9", "D9", "D", th_, "D9. Tokens and encoder", [
        _st(U(r"\mathbf Z", TOK) + r"=[\operatorname{Re}\,|\,\operatorname{Im}]\begin{bmatrix}\check{\mathbf R}\\ \check{\mathbf X}^T\end{bmatrix}",
            r"%d covariance rows and %d snapshots, real and imaginary parts. Plots: slide %s.1." % (N, T, IV.SEC_NO["lite"]), ["Z", "dp_Rn", "dp_Xn"]),
        _st(U(r"\mathbf H", TD) + r"\leftarrow\operatorname{LN}(\mathbf Z\mathbf W_{\mathrm{in}})+\mathbf P_{\mathrm{pos}}",
            r"Lift to width $d=%d$; tag each token's position." % d, ["Hm", "Win", "Ppos", "LN"]),
        _st(r"\operatorname{softmax}\Big(\frac{" + U(r"(\mathbf H\mathbf W_Q)", sz(N + T, dh)) + r"(\mathbf H\mathbf W_K)^T}{\sqrt{d_h}}\Big)\mathbf H\mathbf W_V",
            r"One head: every token reads every token. %d heads of width %d. Plots: slide %s.2." % (nh, dh, IV.SEC_NO["lite"]), ["Wqkv", "dh", "dp_sm"]),
        _st(r"\mathbf H\leftarrow\operatorname{LN}(\mathbf H+\operatorname{MHA}(\mathbf H)),\ \ \mathbf H\leftarrow\operatorname{LN}(\mathbf H+\operatorname{FFN}(\mathbf H))",
            r"%d encoder layers, each a residual correction." % L["n_enc"], ["MHA", "FFN"]),
    ], "DoAFormer._tokens / forward (src/models_pack/doa_former.py:127, :158)", "_lite"))
    out.append(_steps("D9b", "D9b", "D", th_, "D9. Decoder and heads", [
        _st(U(r"[\mathbf d_1\ \mathbf d_2]^T", sz(M, d)) + r"=\operatorname{Decoder}(" + U(r"[\mathbf q_1\ \mathbf q_2]^T", sz(M, d)) + r",\ " + U(r"\mathbf H", TD) + r")",
            r"One learned query per source reads the memory. Plots: slide %s.3." % IV.SEC_NO["lite"], ["dm", "qm", "Hm"]),
        _st(r"\mu_m=%g^\circ\tanh(\mathbf v^T\mathbf d_m+v_0)" % round(L["scale_deg"]),
            r"The angle, inside the cone.", ["mu", "vh", "dp_v0"], {"mu": th(L["mu"])}),
        _st(r"\sigma_m=\sigma_{\mathrm{lo}}(\sigma_{\mathrm{hi}}/\sigma_{\mathrm{lo}})^{\operatorname{sigmoid}(\mathbf v_\sigma^T\mathbf d_m)}",
            r"Its uncertainty, on a log scale.", ["sig", "sl"], {"sig": r"$%s$" % dgs(L["sig"], 2)}),
        _st(txt=r"$d=%d$; %d encoder + %d decoder layers: %s weights." % (d, L["n_enc"], L["n_dec"], f"{L['n_par']:,}".replace(",", "{,}")),
            why=r"Small enough for the memory budget."),
    ], "DoAFormerLite._decode (src/models_pack/doa_former_lite.py:199)", "_lite"))

    rr = L["mu"][np.argsort(L["mu"])] - gt
    out.append(_steps("D10", "D10", "D", th_, "D10. Training σ", [
        _st(r"\theta^\ast_m\mid\mathbf X\sim\mathcal N(\mu_m,\sigma_m^2)",
            r"Model the error as Gaussian, with a width per source and scene.", ["tstar", "Ngauss"]),
        _st(r"\mathcal L_{\mathrm{NLL}}=\ln\sigma_m+\frac{r_m^2}{2\sigma_m^2},\quad r_m=\operatorname{sg}(\mu_m)-\theta^\ast_m",
            r"Its negative log-likelihood, on the detached residual.", ["LNLL", "rm", "sg"], {"rm": th(rr)}),
        _st(r"\frac{\partial\mathcal L_{\mathrm{NLL}}}{\partial\sigma_m}=\frac1{\sigma_m}-\frac{r_m^2}{\sigma_m^3}=0\Rightarrow\sigma_m=|r_m|",
            r"For one residual the best $\sigma$ is its size.", []),
        _st(r"\sigma_m^2(\mathbf X)\to\mathbb E[r_m^2\mid\mathbf X]",
            r"Over the data: the expected squared error for this input. Right plot checks it.", ["Ex"]),
        _st(r"\mathcal L=\mathcal L_{\mathrm{angle}}(\boldsymbol\mu)+\mathcal L_{\mathrm{NLL}}+\mathcal L_{\mathrm{count}}",
            r"The total loss. The count term trains the count head, not shown here.", ["Lang", "Lcnt"]),
        _st(txt=r"$\operatorname{sg}$: without it the NLL scales $\mu_m$'s gradient by $1/\sigma_m^2$.",
            why=r"Hard scenes would count less."),
    ], "DoAFormerLite.training_step (src/models_pack/doa_former_lite.py:223)", "_sigma"))
    out.append(_form("D10", "D10", "D", th_, "D10. Training σ", "sigma",
                     [("Left:", "this scene's loss against σ: lowest at the residual's size."),
                      ("Right:", "%d scenes: does the RMS residual follow σ?" % D["N_DRAW"]),
                      ("Read:", "points scatter; the binned RMS shows how well σ tracks.")],
                     [r"\mathcal L_{\mathrm{NLL}}=\ln\sigma_m+\frac{r_m^2}{2\sigma_m^2}"], ["LNLL", "sig", "rm"],
                     "DoAFormerLite net only (use_map False) over the cell's first scenes", "_sigma",
                     sub="Lite's own σ over the cell's first %d scenes" % D["N_DRAW"]))

    out.append(_steps("D11", "D11", "D", th_, "D11. The MAP readout", [
        _st(r"\ln(\mathrm{posterior})=\beta\,\ell_{\mathbf X}(\boldsymbol\theta)+\sum_m\ln\mathcal N(\theta_m;\mu_m,\sigma_m^2)+\mathrm{const}",
            r"Bayes with a tempered likelihood: the network is the prior.", ["beta", "llik", "Ngauss"]),
        _st(r"\ell_{\mathbf X}(\boldsymbol\theta)=-NT\ln\operatorname{tr}[\mathbf P_A^\perp(\boldsymbol\theta)" + U(r"\hat{\mathbf R}", NN) + r"]",
            r"The concentrated likelihood of slide %s." % IV.ref("D3"), ["Pp", "R"]),
        _st(r"\hat{\boldsymbol\theta}=\arg\min\ \beta NT\ln\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]+\sum_m\frac{(\theta_m-\mu_m)^2}{2\sigma_m^2}",
            r"The readout. Its terms are plotted on slide %s.5." % IV.SEC_NO["lite"], ["thatv"], {"thatv": th(L["est"])}),
        _st(r"\beta\to\infty:\ \text{ML near }\boldsymbol\mu;\qquad\beta\to0:\ \boldsymbol\mu",
            r"$\beta$ moves the answer between the fit and the network.", []),
        _st(r"\beta=\beta_{\mathrm{inc}}^{\,1-\rho}\beta_{\mathrm{coh}}^{\,\rho}",
            r"Set by the pair's coherence (slide %s.4)." % IV.SEC_NO["lite"], ["bb", "rho"], {"rho": "%.2f" % L["rho"]}),
    ], "map_joint_refine (src/models_pack/doa_former_lite.py:29)", "_lite"))

    gs_ = D["gospa"]
    bt = boot()
    out.append(_steps("D12", "D12", "D", th_, "D12. GOSPA and the bootstrap", [
        _st(U(r"\boldsymbol\Omega", r"M\times\hat M") + r",\quad \Omega_{m\hat m}=\min\big(|\theta^\ast_m-\hat\theta_{\hat m}|,\,c_{\mathrm G}\big)^2",
            r"Every truth against every estimate, capped at $c_{\mathrm G}$.", ["dp_C", "dp_mh", "cG", "tstar", "Mhat"], {"cG": dg(gs_["c"], 0)}),
        _st(r"\min_{\Pi}\sum_{m}\Omega_{m\Pi(m)}",
            r"The best matching of estimates to truths.", ["Pi"]),
        _st(r"+\frac{c_{\mathrm G}^2}{2}\,|M-\hat M|",
            r"Each missing or extra angle costs half of $c_{\mathrm G}^2$.", []),
        _st(r"\mathrm{GOSPA}=(\cdot)^{1/2}",
            r"Back to degrees. Here: Lite %s; MUSIC, raw, %s (one angle)." % (th(gs_["sets"]["Lite"]["gospa"]), th(gs_["sets"]["MUSIC raw"]["gospa"])), []),
        _st(r"\mathcal G=\Big(\frac{1}{%d}\sum_{\mathrm{scenes}}\mathrm{GOSPA}^2\Big)^{1/2}" % D["boot"]["n"],
            r"A cell's score: RMS over its scenes.", ["dp_cell"]),
        _st(r"\mathcal G^\star_1-\mathcal G^\star_2,\quad N_{\mathrm b}=%s\ \text{paired resamples}" % f"{B._BOOT:,}".replace(",", "{,}"),
            r"Same scene draws for both methods; the 95\,\%% interval decides. Here: Lite %s DoAFormer." % bt["word"],
            ["star", "dp_G12", "dp_Nb"]),
    ], "doa_scenes.gospa_sets (deck/doa_scenes.py:320); build_deck._pair_word, rebuilt and asserted equal", "_gospa, _boot"))
    out.append(_form("D12", "D12", "D", th_, "D12. GOSPA and the bootstrap", "gospa",
                     [("Left:", "Lite's capped costs; boxes mark the matching."),
                      ("Middle:", "MUSIC's single angle: one match and one miss."),
                      ("Right:", "the paired bootstrap for this cell, Lite against DoAFormer.")],
                     [r"\mathrm{GOSPA}=\Big(\min_\Pi\sum_m\Omega_{m\Pi(m)}+\frac{c_{\mathrm G}^2}{2}|M-\hat M|\Big)^{1/2}"],
                     ["dp_C", "cG", "Pi", "dp_cell", "star"], "gospa_sets (deck/doa_scenes.py:320); build_deck._pair_word", "_gospa, _boot",
                     ex={"cG": dg(gs_["c"], 0)},
                     sub="One scene's matching, then the cell's %s scenes resampled" % D["boot"]["n"]))
    return _apply_uses(out)
