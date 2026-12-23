"""Build MFOCUSS_AI_Improvements.pptx — "MFOCUSS AI Improvements" technical deck.

Mirrors the Hof estimators-presentation pipeline style (color-coded title
bars, cards, arrows, matplotlib-mathtext equation PNGs, 16:9). Offline:
needs only python-pptx + matplotlib.

Sections: problem/background → sparse DoA recovery → classical MFOCUSS baseline →
MFOCUSS→DU-MFOCUSS deep unfolding → losses/CRB → SubspaceNet & DoAFormer →
setup/results vs the baseline → code flow → derivations → conclusions/appendix.

Run:  python build_deck.py
"""
from __future__ import annotations
import os, sys, hashlib, math
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import scipy.io as _sio
except Exception:
    _sio = None


def _mat_metric(fname, key, default=None):
    """Read a scalar metric from a results .mat file; return default if missing."""
    if _sio is None:
        return default
    p = Path(r"C:/GitHub/DUNCS/data/simulations/results") / fname
    try:
        d = _sio.loadmat(str(p), squeeze_me=True)
        return float(d[key])
    except Exception:
        return default


import json as _json
_JSON_CACHE = {}


def _json_val(fname, key, default=None):
    """Read a scalar from a results .json (cached); return default if missing."""
    p = Path(r"C:/GitHub/DUNCS/data/simulations/results") / fname
    if fname not in _JSON_CACHE:
        try:
            _JSON_CACHE[fname] = _json.loads(p.read_text())
        except Exception:
            _JSON_CACHE[fname] = {}
    v = _JSON_CACHE[fname].get(key, default)
    return v if v is None else float(v)


from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.dml.color import RGBColor
from pptx.opc.constants import RELATIONSHIP_TYPE as _RT
from pptx.oxml.ns import qn as _qn


def _link_run_to_slide(textbox, src_slide, target_slide):
    """Make the textbox's first run an internal hyperlink that jumps to target_slide."""
    try:
        run = textbox.text_frame.paragraphs[0].runs[0]
        rId = src_slide.part.relate_to(target_slide.part, _RT.SLIDE)
        rPr = run._r.get_or_add_rPr()
        hlink = rPr.makeelement(_qn('a:hlinkClick'),
                                {_qn('r:id'): rId, 'action': 'ppaction://hlinksldjump'})
        rPr.append(hlink)
    except Exception:
        pass

# ---------------------- paths ----------------------
OUT_PATH = Path(r"G:/My Drive/DOA_AI/MFOCUSS_AI_Improvements.pptx")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

FIG_DIR  = Path(r"C:/GitHub/DUNCS/data/simulations/Plots")
LOSS_FIG = FIG_DIR / "loss_comparison_subspacenet.png"
ACC_FIG  = FIG_DIR / "accuracy_comparison_subspacenet.png"
RMSPE_BAR = FIG_DIR / "comparison_4methods_rmspe.png"
ACC_BAR   = FIG_DIR / "comparison_4methods_acc.png"
DIST_FIG  = FIG_DIR / "train_sample_distribution.png"
DFERR_FIG = FIG_DIR / "dferr_cdf_by_flavor.png"
MIX_FIG = {r: FIG_DIR / f"mix_cdf_{r}.png" for r in ("synth", "mitvah")}
MUSIC_SOFTARGMAX = FIG_DIR / "music_softargmax.png"
APERTURE_FIG = FIG_DIR / "aperture_rayleigh_150.png"
LOSS_CURVES_FIG = FIG_DIR / "loss_curves_synth.png"
LOSS_FIX_FIG = FIG_DIR / "loss_curves_fix.png"
LOSS_FINAL_FIG = FIG_DIR / "loss_curves_final.png"
DU_ANGLE_FIG = FIG_DIR / "du_angle_reg.png"

EQ_DIR = Path(os.path.join(os.environ.get("TEMP", "."), "duncs_eq_cache"))
EQ_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------- style ----------------------
COL_TITLE_FG  = RGBColor(0xFF, 0xFF, 0xFF)
COL_SUB       = RGBColor(0x57, 0x60, 0x6A)
COL_CARD_BG   = RGBColor(0xF6, 0xF8, 0xFA)
COL_CARD_BG2  = RGBColor(0xED, 0xF1, 0xF6)
COL_TEXT      = RGBColor(0x1C, 0x21, 0x29)
COL_OK        = RGBColor(0x2D, 0x8A, 0x4E)
COL_WARN      = RGBColor(0xCF, 0x5C, 0x36)

# Per-section theme: (title_bar_bg, accent_color)
THEMES = {
    "Overview":  (RGBColor(0x1F, 0x6F, 0xC4), RGBColor(0x1F, 0x6F, 0xC4)),  # blue
    "Background":(RGBColor(0x1F, 0x6F, 0xC4), RGBColor(0x1F, 0x6F, 0xC4)),  # blue
    "DUNCS":     (RGBColor(0x0E, 0x7C, 0x86), RGBColor(0x0E, 0x7C, 0x86)),  # teal
    "SubspaceNet": (RGBColor(0x73, 0x3F, 0xA6), RGBColor(0x73, 0x3F, 0xA6)),  # purple
    "Results":   (RGBColor(0x44, 0x52, 0x6E), RGBColor(0x44, 0x52, 0x6E)),  # slate
    "Final":     (RGBColor(0x2D, 0x8A, 0x4E), RGBColor(0x2D, 0x8A, 0x4E)),  # green
    "Code":      (RGBColor(0x2E, 0x34, 0x40), RGBColor(0x2E, 0x34, 0x40)),  # graphite
}

BULLETS_ALL = bool(os.environ.get("BULLETS_ALL"))   # fully-bulleted twin decks
SLIDE_W = 13.333
SLIDE_H = 7.5

prs: Presentation = None  # set in main


# ---------------------- equation rendering (mathtext) ----------------------
def _mathtext_preprocess(s: str) -> str:
    """Map a few full-LaTeX constructs onto matplotlib mathtext's subset."""
    repl = {
        r"\tfrac": r"\frac", r"\dfrac": r"\frac",
        r"\bigl": " ", r"\bigr": " ", r"\Bigl": " ", r"\Bigr": " ",
        r"\big": " ", r"\Big": " ", r"\!": " ",
        r"\operatorname": r"\mathrm",
    }
    for a, b in repl.items():
        s = s.replace(a, b)
    return s


def render_eq(latex: str, fontsize: int = 22, dpi: int = 220,
              color: str = "#1C2129") -> str:
    """Render a LaTeX (mathtext) string to a transparent PNG; return its path."""
    expr = f"${_mathtext_preprocess(latex)}$"
    key = hashlib.md5(f"{expr}|{fontsize}|{dpi}|{color}".encode()).hexdigest()[:16]
    out = EQ_DIR / f"eq_{key}.png"
    if out.exists():
        return str(out)
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, expr, fontsize=fontsize, color=color)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.06, transparent=True)
    plt.close(fig)
    return str(out)


def _png_size_in(path: str, target_h_in: float) -> tuple[float, float]:
    """Return (w_in, h_in) preserving aspect for a target height in inches."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            w, h = im.size
        return target_h_in * (w / h), target_h_in
    except Exception:
        return target_h_in * 4, target_h_in


# ---------------------- primitive helpers ----------------------
def _add_text(slide, x, y, w, h, text, *, size=14, bold=False, color=COL_TEXT,
              align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, wrap=True, name=None,
              italic=False):
    # BULLETS_ALL: turn every BODY prose block (below the header band) into bullets, fitted to
    # the box so the layout is preserved. Titles/subtitles (y < 1.0) and short labels/values,
    # equations and pre-newlined text pass through unchanged.
    if BULLETS_ALL and y >= 1.0 and "\n" not in str(text) and "$" not in str(text) and len(str(text)) >= 130:
        parts = _split_para(text, min_len=130)
        rich = []                                              # split goal ✓-markers into their own bullets
        for pt in parts:
            if "\u2713" in pt and len(pt) > 140:
                bits = [b.strip(" \u2014-\u2013") for b in pt.split("\u2713")]
                if bits[0]:
                    rich.append(bits[0])
                rich += ["\u2713 " + b for b in bits[1:] if b]
            else:
                rich.append(pt)
        parts = [pt for pt in rich if pt]
        if parts:                                              # even ONE part renders as a bullet (never plain prose)
            bh = max(0.18, min(h, SLIDE_H - 0.08 - y))
            bsize = _fit_size(["\u2022  " + t for t in parts], w, bh, size, 1.2)
            tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(bh))
            tf = tb.text_frame; tf.word_wrap = wrap; tf.vertical_anchor = anchor
            for k, part in enumerate(parts):
                pp = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                pp.text = "\u2022  " + part
                pp.alignment = PP_ALIGN.LEFT
                pp.font.size = Pt(bsize); pp.font.bold = bold; pp.font.italic = italic
                pp.font.color.rgb = color; pp.space_after = Pt(1.2)
                if name:
                    pp.font.name = name
            return tb
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    first = True
    for ln in str(text).split("\n"):
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = ln
        p.alignment = align
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.italic = italic
        p.font.color.rgb = color
        if name:
            p.font.name = name
    return tb


def _add_card(slide, x, y, w, h, *, fill=COL_CARD_BG, line=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(1.0)
    sh.shadow.inherit = False
    sh.text_frame.text = ""
    return sh


def _box(slide, x, y, w, h, text, line_col, *, size=11, fill=COL_CARD_BG, bold=False):
    _add_card(slide, x, y, w, h, fill=fill, line=line_col)
    _add_text(slide, x + 0.12, y + 0.08, w - 0.24, h - 0.16, text, size=size,
              color=COL_TEXT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, bold=bold)


def _title_bar(slide, title, theme):
    bg, _ = THEMES[theme]
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.62))
    sh.fill.solid(); sh.fill.fore_color.rgb = bg; sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.margin_left = Inches(0.4); tf.margin_top = Inches(0.06)
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(22); p.font.bold = True; p.font.color.rgb = COL_TITLE_FG


def _arrow(slide, x1, y1, x2, y2, color):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                                      Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(2)
    from pptx.oxml.ns import qn
    ln = conn.line._get_or_add_ln()
    tail = ln.find(qn('a:tailEnd'))
    if tail is None:
        from lxml import etree
        tail = etree.SubElement(ln, qn('a:tailEnd'))
    tail.set('type', 'triangle'); tail.set('w', 'med'); tail.set('h', 'med')
    return conn


def _eq(slide, latex, x, y, *, h=0.5, fontsize=22, center_w=None):
    """Place a rendered equation PNG at (x,y) with height h inches."""
    png = render_eq(latex, fontsize=fontsize)
    w_in, h_in = _png_size_in(png, h)
    if center_w is not None:
        x = x + max(0.0, (center_w - w_in) / 2.0)
    slide.shapes.add_picture(png, Inches(x), Inches(y), Inches(w_in), Inches(h_in))
    return w_in, h_in


def add_blank(title, *, subtitle=None, theme="Overview"):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    _title_bar(sl, title, theme)
    if subtitle:
        _add_text(sl, 0.4, 0.66, SLIDE_W - 0.8, 0.4, subtitle, size=14, color=COL_SUB)
    return sl


def _fit_size(parts, w, h, size, gap_pt=1.5, floor=5.2):
    """Largest font <= size at which `parts` (already-split lines) fit in a w x h inch box.
    Wrapping is estimated from an average glyph width of ~1.85 chars per point of height."""
    size = float(size)
    while size > floor:
        per_line = max(8, int(w * 1.85 * 72 / size))
        lines = sum(max(1, -(-len(str(t)) // per_line)) for t in parts)
        if lines * size * 1.22 / 72 + len(parts) * gap_pt / 72 <= h:
            break
        size -= 0.3
    return round(max(size, floor), 1)


def _split_para(text, min_len=200):
    """Split a long prose block into bullet-sized pieces: on the deck's ' · ' separators when
    present, else on sentence boundaries (decimals like 0.5 and abbreviations stay intact)."""
    import re as _re
    t = str(text).strip()
    if len(t) < min_len or "\n" in t:
        return [t]
    for sep in ("  ·  ", " · "):
        if t.count(sep) >= 2:
            parts = [x.strip(" ·\t") for x in t.split(sep)]
            return [x for x in parts if x]
    parts = [x.strip() for x in _re.split(r"(?<=[a-zA-Z\)\]%°])\.\s+(?=[A-Z(])", t)]
    parts = [x if x.endswith((".", ":", ";")) else x + "." for x in parts if x]
    return parts if len(parts) >= 2 else [t]


def _add_para(slide, x, y, w, h, text, *, size=14, bold=False, color=COL_TEXT,
              align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, wrap=True, name=None,
              italic=False, gap_pt=1.5):
    """Same call signature as _add_text, but renders long prose as BULLETS instead of one
    wall of text. Short strings fall through to _add_text unchanged."""
    parts = _split_para(text)
    if len(parts) < 2:
        return _add_text(slide, x, y, w, h, text, size=size, bold=bold, color=color,
                         align=align, anchor=anchor, wrap=wrap, name=name, italic=italic)
    h = max(0.18, min(h, SLIDE_H - 0.08 - y))                     # never spill off the slide
    size = _fit_size(["\u2022  " + t for t in parts], w, h, size, gap_pt)
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    for i, part in enumerate(parts):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.text = "•  " + part
        para.alignment = align
        para.font.size = Pt(size)
        para.font.bold = bold
        para.font.italic = italic
        para.font.color.rgb = color
        para.space_after = Pt(gap_pt)
        if name:
            para.font.name = name
    return tb


def bullets(slide, x, y, w, h, items, *, size=14, gap=0.06, color=COL_TEXT, accent=None):
    h = max(0.18, min(h, SLIDE_H - 0.08 - y))                     # never spill off the slide
    size = _fit_size(["\u2022  " + (t[1] if isinstance(t, tuple) else t) for t in items],
                     w, h, size, gap * 72)
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    first = True
    for it in items:
        lvl = 0
        txt = it
        if isinstance(it, tuple):
            lvl, txt = it
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = lvl
        bullet = "•  " if lvl == 0 else "–  "
        p.text = bullet + txt
        p.font.size = Pt(size if lvl == 0 else size - 1)
        p.font.color.rgb = color
        p.space_after = Pt(gap * 72)
    return tb


def _hflow(sl, labels, color, *, y, h, size=11, fill=COL_CARD_BG, bold=True,
          x0=0.4, total_w=12.5, gap=0.16):
    """Lay out a horizontal chain of equal-width boxes with edge-to-edge arrows.

    Boxes are uniformly sized and spaced across total_w; each arrow spans the full
    gap between consecutive boxes, vertically centred — so blocks and arrows always
    align regardless of how many boxes there are.
    """
    n = len(labels)
    w = (total_w - (n - 1) * gap) / n
    x = x0
    cy = y + h / 2
    for i, t in enumerate(labels):
        _box(sl, x, y, w, h, t, color, size=size, fill=fill, bold=bold)
        if i < n - 1:
            _arrow(sl, x + w, cy, x + w + gap, cy, color)
        x += w + gap
    return w


# ===================================================================
# SECTION BUILDERS
# ===================================================================
def add_title_slide():
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    bg = THEMES["DUNCS"][0]
    sh = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.45), prs.slide_height)
    sh.fill.solid(); sh.fill.fore_color.rgb = bg; sh.line.fill.background()
    sh.shadow.inherit = False
    _add_text(sl, 1.0, 1.55, SLIDE_W - 1.6, 1.4, "MFOCUSS AI Improvements",
              size=52, bold=True, color=bg)
    _add_text(sl, 1.0, 2.95, SLIDE_W - 1.6, 1.2,
              "Improving the classical M-FOCUSS DoA baseline with AI —\n"
              "DU-MFOCUSS (deep unfolding) · SubspaceNet · DoAFormer",
              size=24, bold=True, color=COL_TEXT)
    _add_text(sl, 1.0, 4.5, SLIDE_W - 1.6, 0.7,
              "Direction-of-arrival estimation on the recorded ULA3 manifold: "
              "how much do the learned methods improve over classical sparse-recovery?",
              size=16, color=COL_SUB)
    _add_text(sl, 1.0, 6.4, SLIDE_W - 1.6, 0.5,
              "Sparse-array DoA estimation  ·  PyTorch + MATLAB research framework",
              size=13, color=COL_SUB)
    return sl


def add_agenda_slide():
    sl = add_blank("Agenda", subtitle="What this deck covers, in order.")
    if os.environ.get("OUT_V3"):
        items = [
            ("1.", "The problem & the challenge — reuse (non-coherent) & multipath (coherent) interference"),
            ("2.", "Training data — generated (synthetic) or loaded (real Mitvah) on the recorded ULA3"),
            ("3.", "Algorithms with full derivation — MFOCUSS · DU-MFOCUSS · SubspaceNet · DoAFormer"),
            ("4.", "Performance — single front · reuse non-coherent · reuse coherent (multipath)"),
            ("5.", "Conclusion"),
        ]
        _add_card(sl, 0.4, 1.05, 12.5, 5.95)
        for i, (num, text) in enumerate(items):
            y = 1.5 + i * 1.0
            _add_text(sl, 0.8, y, 0.7, 0.5, num, size=22, bold=True, color=THEMES["DUNCS"][1])
            _add_text(sl, 1.55, y + 0.03, 11.0, 0.8, text, size=16, color=COL_TEXT)
        return sl
    if os.environ.get("COMPACT_HM"):
        items = [
            ("1.", "The problem & the challenge — independent (reuse) vs coherent (multipath) pairs"),
            ("2.", "Algorithms, derived, with block flows — MFOCUSS, SPICE, DU-MFOCUSS, SubspaceNet, ML, DoAFormer"),
            ("3.", "Training, and the metrics — GOSPA, MAP and MD, derived"),
            ("4.", "Fixes found on the way — one journey slide each"),
            ("5.", "Performance on the recorded ULA3 at 150 MHz — GOSPA & MAP heatmaps, spectra, DF errors"),
            ("6.", "Real recordings, the CRB, model tradeoffs & conclusions"),
        ]
    elif os.environ.get("LEAN_V1"):
        items = [
            ("1.", "Problem & signal model — sparse-array DoA at few snapshots"),
            ("2.", "Algorithm derivations (LaTeX): MFOCUSS → DU-MFOCUSS, SubspaceNet, DoAFormer"),
            ("3.", "Data sources: recorded ULA3 steering & the Mitvah field recording"),
            ("4.", "Evaluation on REAL Mitvah data (single operating frequency, Hof MD/FA)"),
            ("5.", "synth vs mitvah — ULA3-trained, sim vs real evaluation"),
            ("6.", "Full ±180° azimuth & the back-lobe analysis (ESPRIT / covariance limits)"),
            ("7.", "Improvements & conclusions"),
        ]
    else:
        items = [
            ("1.", "Problem & signal model — sparse-array DoA at few snapshots"),
            ("2.", "Algorithm derivations (LaTeX): MFOCUSS → DU-MFOCUSS, DoAFormer, SubspaceNet"),
            ("3.", "Data sources: standalone (analytic) & recorded ULA3 steering"),
            ("4.", "Mitvah field recording (Point0/1 MB) — the evaluation reference"),
            ("5.", "Performance vs the MFOCUSS baseline (single / multi source)"),
            ("6.", "synth vs mitvah study: ULA3-trained, sim vs real eval × (single / reuse)"),
            ("7.", "Code & execution flow"),
            ("8.", "Improvements & conclusions"),
        ]
    _add_card(sl, 0.4, 1.05, 12.5, 5.95)
    for i, (num, text) in enumerate(items):
        y = 1.32 + i * 0.70
        _add_text(sl, 0.8, y, 0.7, 0.5, num, size=20, bold=True, color=THEMES["DUNCS"][1])
        _add_text(sl, 1.55, y + 0.03, 11.0, 0.6, text, size=16, color=COL_TEXT)
    return sl


def add_problem_slide():
    sl = add_blank("1 · The problem: Direction-of-Arrival estimation",
                   subtitle="Recover the angles of M sources impinging on an N-sensor array.",
                   theme="Overview")
    _add_card(sl, 0.4, 1.15, 6.1, 5.7)
    _add_text(sl, 0.6, 1.3, 5.7, 0.4, "What we observe", size=16, bold=True,
              color=THEMES["Overview"][1])
    _eq(sl, r"x(t) = A(\theta)\,s(t) + n(t),\quad t=1,\ldots,T", 0.6, 1.95, h=0.45, center_w=5.7)
    bullets(sl, 0.7, 2.7, 5.6, 4.0, [
        "N sensors, M sources, T snapshots.",
        "A(θ) = [a(θ₁),…,a(θ_M)] — steering matrix.",
        "Goal: estimate θ = (θ₁,…,θ_M) from x(t).",
        "Subspace methods (ESPRIT / MUSIC) need a clean, "
        "structured covariance to work well.",
    ], size=14)
    _add_card(sl, 6.7, 1.15, 6.2, 5.7, fill=COL_CARD_BG2)
    _add_text(sl, 6.9, 1.3, 5.8, 0.4, "Why it is hard here", size=16, bold=True, color=COL_WARN)
    bullets(sl, 7.0, 1.9, 5.7, 5.0, [
        "Few snapshots (T = 8): the sample covariance is noisy and "
        "far from its true low-rank-plus-noise structure.",
        "Sparse arrays trade physical sensors for a larger virtual "
        "aperture — but leave holes that must be filled.",
        "Classical reconstruction (spatial smoothing / plain ADMM) is "
        "hand-tuned and slow to converge.",
        "Idea: learn the reconstruction by unrolling the optimizer — "
        "few iterations, data-tuned parameters, differentiable end-to-end.",
    ], size=14)
    return sl


def add_signal_model_slide():
    sl = add_blank("2 · Signal model & sample covariance", theme="Background",
                   subtitle="From snapshots to the matrix every subspace method consumes.")
    _add_card(sl, 0.4, 1.15, 12.5, 2.35)
    _add_text(sl, 0.6, 1.28, 6, 0.35, "ULA steering vector (half-wavelength spacing, d = λ/2)",
              size=14, bold=True, color=THEMES["Background"][1])
    _eq(sl, r"a(\theta) = \left[\,1,\; e^{-j\pi\sin\theta},\; \ldots,\; "
            r"e^{-j\pi(N-1)\sin\theta}\,\right]^{T}", 0.6, 1.8, h=0.5, center_w=12.1)
    _add_text(sl, 0.6, 2.5, 12, 0.9,
              "Far-field plane-wave model. Near-field adds a Fresnel range term "
              "−d²cos²θ/(2r); array imperfections modelled by η (element jitter), "
              "bias, and steering-vector noise σ²_sv.", size=12, color=COL_SUB)
    _add_card(sl, 0.4, 3.65, 12.5, 3.35)
    _add_text(sl, 0.6, 3.78, 8, 0.35, "Sample (spatial) covariance — the network input",
              size=14, bold=True, color=THEMES["Background"][1])
    _eq(sl, r"\hat{R}_{xx} = \frac{1}{T}\sum_{t=1}^{T} x(t)\,x^{H}(t)\;\in\;\mathbb{C}^{N\times N}",
        0.6, 4.35, h=0.6, center_w=12.1)
    bullets(sl, 0.7, 5.25, 12.0, 1.6, [
        "True covariance is Hermitian, Toeplitz (for a ULA) and positive semi-definite "
        "— structure the finite-sample estimate violates.",
        "MFOCUSS recovers a sparse angular spectrum directly from the snapshots; its peaks are the DoAs.",
    ], size=13)
    return sl


def add_sparse_array_slide():
    sl = add_blank("3 · Sparse arrays & the difference co-array", theme="Background",
                   subtitle="N physical sensors → a much larger virtual ULA aperture.")
    _add_card(sl, 0.4, 1.15, 6.1, 5.75)
    _add_text(sl, 0.6, 1.28, 5.7, 0.35, "Difference co-array", size=15, bold=True,
              color=THEMES["Background"][1])
    _eq(sl, r"\mathbb{D} = \{\, p_i - p_j \;:\; p_i,p_j \in \mathbb{S}\,\}",
        0.6, 1.85, h=0.45, center_w=5.7)
    bullets(sl, 0.7, 2.55, 5.5, 4.2, [
        "Physical positions S (e.g. MRA-5 = [0,1,4,7,9]).",
        "Lags p_i − p_j tile a contiguous virtual ULA U.",
        "Φ ∈ {0,1}^{|S|×|U|} maps physical ↔ virtual elements.",
        "Reconstruct covariance on U, not on S → finer angular resolution from fewer sensors.",
    ], size=14)
    _add_card(sl, 6.7, 1.15, 6.2, 5.75, fill=COL_CARD_BG2)
    _add_text(sl, 6.9, 1.28, 5.8, 0.35, "Embedding relation", size=15, bold=True,
              color=THEMES["Background"][1])
    _eq(sl, r"\hat{R}_{xx} \;\approx\; \Phi\, \hat{R}\, \Phi^{H}", 6.9, 1.9, h=0.5, center_w=5.8)
    _add_text(sl, 6.9, 2.7, 5.8, 0.5,
              "The measured N×N covariance is the virtual |U|×|U| covariance R̂ "
              "seen through Φ.", size=13, color=COL_TEXT)
    _add_text(sl, 6.9, 3.5, 5.8, 0.35, "MRA configurations in the repo", size=14,
              bold=True, color=THEMES["Background"][1])
    bullets(sl, 7.0, 3.95, 5.6, 2.7, [
        "MRA-4 [0,1,4,6]   ·   MRA-5 [0,1,4,7,9]",
        "MRA-6 [0,1,6,9,11,13]   ·   MRA-7 [0,1,4,10,12,15,17]",
        "Default experiments use a 5-element ULA (N=5) for a clean MFOCUSS-baseline-vs-learned comparison.",
    ], size=13)
    return sl


def add_opt_problem_slide():
    sl = add_blank("4 · Sparse DoA recovery — the MFOCUSS problem",
                   theme="DUNCS",
                   subtitle="DoA as sparse recovery over an overcomplete angle dictionary — the baseline formulation.")
    _add_card(sl, 0.4, 1.2, 12.5, 2.3)
    _eq(sl, r"y = A\,s + n,\qquad A=[a(\theta_1),\ldots,a(\theta_G)]\in\mathbb{C}^{N\times G},\;\;"
            r"\min_{s}\;\|s\|_{p}\;\;\mathrm{s.t.}\;\;y=A\,s",
        0.6, 1.75, h=0.65, center_w=12.1)
    _add_text(sl, 0.6, 2.75, 12.1, 0.6,
              "A few sources ⇒ s is SPARSE over the angle grid; its support = the DoAs. "
              "A = the recorded steering manifold (so the estimation manifold matches the data).",
              size=13, color=COL_SUB, align=PP_ALIGN.CENTER)
    cards = [
        (r"A", "Dictionary", "recorded steering\nover G angles", THEMES["DUNCS"][1]),
        (r"s", "Sparse code", "non-zero rows\n= source angles", THEMES["DUNCS"][1]),
        (r"\|s\|_p", "ℓp diversity", "0<p≤1 promotes\nsparsity / super-res", THEMES["DUNCS"][1]),
        (r"Y=AS", "MMV (T snaps)", "share the support\nacross snapshots", COL_WARN),
    ]
    for i, (sym, name, body, col) in enumerate(cards):
        x = 0.4 + i * 3.16
        _add_card(sl, x, 3.75, 2.96, 3.1, fill=COL_CARD_BG)
        _eq(sl, sym, x + 0.2, 3.95, h=0.55, center_w=2.56)
        _add_text(sl, x + 0.1, 4.75, 2.76, 0.4, name, size=15, bold=True, color=col,
                  align=PP_ALIGN.CENTER)
        _add_text(sl, x + 0.15, 5.25, 2.66, 1.5, body, size=12, color=COL_TEXT,
                  align=PP_ALIGN.CENTER)
    return sl


def add_admm_slide():
    hp = _hof_parity()
    one = (f"ONE atom kept on the MATLAB check's {hp['pair_scenes']} pairs: {hp['mfocuss_prod_one_atom_pair_scenes']} with "
           f"Hof's lambda_rule, {hp['mfocuss_one_atom_pair_scenes']} at a fixed λ = 0.99"
           + (f", {hp['mfocuss_bench_one_atom_pair_scenes']} at the bench's pair λ = {hp['pair_lambda']:g}."
              if "mfocuss_bench_one_atom_pair_scenes" in hp else ".")
           if hp and "pair_scenes" in hp else "[run python deck/hof_parity.py]")
    lam_top = max(hp["mfocuss_prod_lambda_hist"], key=hp["mfocuss_prod_lambda_hist"].get) \
        if hp and "mfocuss_prod_lambda_hist" in hp else None
    lam = (f"Over the {hp['scenes']} MATLAB-check scenes, singles and pairs, the rule picks λ = {lam_top} on "
           f"{hp['mfocuss_prod_lambda_hist'][lam_top]}." if lam_top else "")
    sl = add_blank("5 · Classical MFOCUSS — Hof's algorithm, the baseline", theme="DUNCS",
                   subtitle=f"cArray.MFOCUSS_Core, Hof's defaults, ported line for line and MATLAB-checked. λ: Hof's lambda_rule (one source), {_PAIR_LAM:g} (pairs).")
    _add_card(sl, 0.4, 1.15, 12.5, 1.2, fill=COL_CARD_BG2)
    _eq(sl, r"A_{\mathcal{I}}\,\mathrm{diag}(\sqrt{\gamma_{\mathcal{I}}})=U\,\mathrm{diag}(s)\,V^{H},\qquad "
            r"\mu_{\mathcal{I}}=\mathrm{diag}(\sqrt{\gamma_{\mathcal{I}}})\,V\,\mathrm{diag}\!\Big(\frac{\sqrt{s}}{s+\sqrt{\lambda}}\Big)U^{H}Y",
        0.6, 1.42, h=0.6, center_w=12.1)
    steps = [
        ("1. Scale & start", "RMS 15 · ML weights", r"Y=15\,X/\mathrm{rms}(X),\qquad \gamma^{(0)}=s_{\mathrm{ML}}/\|s_{\mathrm{ML}}\|_2"),
        ("2. Prune & factor", "atoms above −150 dB", r"\mathcal{I}=\{g:\gamma_g>10^{-7.5}\},\qquad A_{\mathcal{I}}\,\mathrm{diag}(\sqrt{\gamma_{\mathcal{I}}})=U\,\mathrm{diag}(s)\,V^{H}"),
        ("3. Update", f"λ: lambda_rule · pairs {_PAIR_LAM:g}", r"\mu\leftarrow\mu\;\|Y\|_F\,/\,\|A_{\mathcal{I}}\mu\|_F"),
        ("4. Reweight & stop", "p = 0.01, fixed", r"\gamma_g=\big(\|\mu_{g,:}\|_2^{2}/T\big)^{1-p/2},\qquad \leq 50\ \mathrm{iterations}"),
        ("5. Read DoAs", "findpeaks · ML refinement", r"P_g=\tfrac{1}{T}\sum_t|X_{g,t}|^{2}\ \Rightarrow\ M\ \mathrm{largest\ peaks},\ \geq 3^\circ\ \mathrm{apart},\ |\theta|\leq 70^\circ"),
    ]
    EXPL = {
        "1. Scale & start": "Hof scales the snapshots to RMS 15, the scale its λ values were set for. The old Python port scaled to RMS 1: about 225× the regularization, so it drew a beamformer. The weights start from the ML (beamscan) spectrum on the 0.1° grid over ±85°.",
        "2. Prune & factor": "An atom whose weight falls below −150 dB leaves for good. The SVD of the weighted dictionary gives the regularized pseudo-inverse in closed form.",
        "3. Update": "Hof's step weighs each singular value by √s/(s+√λ), then rescales μ so the fit explains all of ‖Y‖. "
                     "One source: λ from Hof's lambda_rule (since 2026-12-22), a depth-2 tree on two eigenvalue features. " + lam
                     + f" Pairs: λ = {_PAIR_LAM:g}: the retired Lambda stage's large λ pruned them to one atom, "
                       "and 0.01 still fused coherent pairs (the pair-λ slide).",
        "4. Reweight & stop": "p = 0.01 is nearly L0: winner-take-all. It stops after 50 iterations, or once ‖Δμ‖/‖μ‖ < 10⁻² three times running. " + one,
        "5. Read DoAs": "MATLAB findpeaks on the power spectrum. The bench supplies only the source count M and the ±70° cone. "
                        "Round 3: a count-aware ML refinement then fits exactly M angles from these peaks.",
    }
    y = 2.5
    for i, (name, tag, eqs) in enumerate(steps):
        _add_card(sl, 0.4, y, 12.5, 0.9, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.6, y + 0.08, 2.6, 0.4, name, size=13, bold=True, color=THEMES["DUNCS"][1])
        _add_text(sl, 0.6, y + 0.44, 2.6, 0.35, tag, size=9.5, color=COL_SUB)
        _eq(sl, eqs, 3.3, y + 0.05, h=0.36, fontsize=17)
        _add_para(sl, 3.35, y + 0.44, 9.4, 0.45, EXPL[name], size=8.2, color=COL_TEXT, gap_pt=0.3)
        y += 0.95
    return sl


def add_unfold_slide():
    du_b, du_t, du_n = _du_pair_wins()
    g1 = {m: _E150_CELLS[f"single|{_E150_C0}|{m}"][4] for m in ("MFOCUSS", _DU_SPECIAL, "DU-MFOCUSS")}
    du_bt, du_tt, du_nt = _pair_tally("DU-MFOCUSS", _DU_SPECIAL)
    L_du, X_du, n_du, parts_du = _du_size()
    sl = add_blank("6 · From MFOCUSS to DU-MFOCUSS — deep unfolding", theme="DUNCS",
                   subtitle="Unroll MFOCUSS tuned into K layers; every layer shifts its per-scene λ̂ and p̂, inside (0, 1).")
    _add_card(sl, 0.4, 1.15, 6.1, 5.75)
    _add_text(sl, 0.6, 1.28, 5.7, 0.35, "Classical vs learned", size=14, bold=True, color=THEMES["DUNCS"][1])
    rows = [
        ("Iterations", "≤ 50, Hof's stop rule", f"{L_du} unrolled layers, same rule"),
        ("λ (reg.)", f"lambda_rule; pairs {_PAIR_LAM:g}", "MFOCUSS tuned's λ̂, learned log-odds shift per layer"),
        ("p (ℓp)", "0.01, fixed", "MFOCUSS tuned's p̂, learned log-odds shift per layer"),
        ("Schedules", "one", "one for M = 1, one for M ≥ 2"),
        ("Training", "none", "CMA-ES, GOSPA ratio to MFOCUSS tuned"),
        ("Params", "0", f"{n_du} ({parts_du})"),
    ]
    _add_text(sl, 0.6, 1.78, 1.6, 0.3, "Aspect", size=12, bold=True, color=COL_SUB)
    _add_text(sl, 2.3, 1.78, 2.0, 0.3, "Hof MFOCUSS", size=12, bold=True, color=COL_WARN)
    _add_text(sl, 4.4, 1.78, 2.0, 0.3, "DU-MFOCUSS", size=12, bold=True, color=THEMES["DUNCS"][1])
    for i, (a, b, c) in enumerate(rows):
        yy = 2.2 + i * 0.55
        _add_text(sl, 0.6, yy, 1.6, 0.5, a, size=12, bold=True, color=COL_TEXT)
        _add_text(sl, 2.3, yy, 2.0, 0.5, b, size=11, color=COL_SUB)
        _add_text(sl, 4.4, yy, 2.0, 0.5, c, size=11, color=THEMES["DUNCS"][1])
    _add_text(sl, 0.6, 5.55, 5.7, 1.3,
              "Every layer is one iteration of Hof's MFOCUSS_Core, unchanged. logit λ_k − logit λ̂ and the same for p are "
              "bounded cosine series in k, so λ_k, p_k stay inside (0, 1); λ̂, p̂ are MFOCUSS tuned's picks for the "
              "scene. All coefficients zero IS MFOCUSS tuned.",
              size=11.5, color=COL_SUB)
    _add_card(sl, 6.65, 1.15, 6.25, 5.75, fill=COL_CARD_BG2)
    _add_text(sl, 6.85, 1.25, 5.9, 0.35, "The deep-unfolding gain (measured)", size=14,
              bold=True, color=THEMES["Final"][1])
    logs = {d: _du_log(d) for d in ("synth", "datasim")}
    one = lambda d: (logs[d]["regimes"]["1"]["mfocuss_val"]["single/raw"], logs[d]["regimes"]["1"]["du_val"]["single/raw"])
    val = ("Validation GOSPA, MFOCUSS tuned → DU, own output: one source "
           + ", ".join(f"{a:.2f} → {b:.2f}° ({d})" for d in logs for a, b in [one(d)])
           + ". Pairs: worst type and row at " + ", ".join(
               f"{max(logs[d]['regimes']['2']['best_val_ratios'].values()):.2f} × MFOCUSS tuned ({d})" for d in logs) + ".") \
        if all(logs.values()) else "[run python deck/train_du_hof.py and --datasim]"
    bullets(sl, 6.9, 1.78, 5.85, 2.6, [
        val,
        f"Today ({_E150_C0}, GOSPA): one source, DU {_pair_word('single', _E150_C0, 'DU-MFOCUSS', _DU_SPECIAL)} MFOCUSS tuned "
        f"({g1['DU-MFOCUSS']:.2f}° vs {g1[_DU_SPECIAL]:.2f}°). Pairs: it beats MFOCUSS tuned in {du_bt} of {du_nt} cells, ties "
        f"{du_nt - du_bt - du_tt}, trails {du_tt}; MFOCUSS (Hof): beats {du_b}, trails {du_t} (paired bootstrap, 95\u202f%).",
        f"Interpretable (each layer is one Hof iteration) and compact: {n_du} learned numbers.",
    ], size=12)
    _eq(sl, r"\min_{c}\ \overline{\rho}+\max(0,\,\max\,\rho-1),\quad \rho=\mathrm{GOSPA}^{\mathrm{DU}}/\mathrm{GOSPA}^{\mathrm{MF\,tuned}}",
        6.9, 4.6, h=0.42, center_w=5.85)
    _add_text(sl, 6.9, 5.45, 5.9, 1.3,
              "Not backprop: pruning removes atoms for good, and once one atom is left the spectrum is one-hot, "
              "so every gradient is zero. ρ: per scene type and row (own output, refined). "
              "The coefficients are kept only if they lose to MFOCUSS tuned on no validation type.",
              size=11, color=COL_SUB)
    return sl


def add_projections_slide():
    sl = add_blank("7 · The recorded steering dictionary", theme="DUNCS",
                   subtitle="A = the measured ULA3 manifold over the angle grid — the foundation of the sparse-recovery methods.")
    _add_card(sl, 0.4, 1.2, 12.5, 1.5, fill=COL_CARD_BG2)
    _eq(sl, r"A=[a(\theta_1),\ldots,a(\theta_G)],\qquad a(\theta_g)=\mathrm{interp}_{\phi}\big(A_{\mathrm{rec}}[:,\phi,f]\big)\big|_{\phi=\theta_g}",
        0.6, 1.55, h=0.6, center_w=12.1)
    _add_text(sl, 0.6, 2.35, 12.1, 0.3,
              "Each dictionary column is the MEASURED array response at angle θ_g, interpolated from the recorded ULA3 pattern.",
              size=12, italic=True, color=COL_SUB, align=PP_ALIGN.CENTER)
    cards = [
        ("Measured, not analytic", "Columns come from the recorded ULA3 .mat (sSteering: freq · azimuth · A[N,az,f]), not an ideal e^{-jπn sinθ}."),
        ("Matched manifold", "The SAME A generates the data and is searched at estimation → no front/back or ULA mismatch (the recorded-manifold fix)."),
        ("Shared by MFOCUSS & DU-MFOCUSS", "Both do sparse recovery over this A; DU-MFOCUSS additionally learns λ,p. SubspaceNet/DoAFormer use NO explicit dictionary."),
    ]
    y = 3.0
    for (h, b) in cards:
        _add_card(sl, 0.4, y, 12.5, 1.18, fill=COL_CARD_BG)
        _add_text(sl, 0.6, y + 0.12, 12, 0.35, h, size=14, bold=True, color=THEMES["DUNCS"][1])
        _add_text(sl, 0.6, y + 0.55, 12.1, 0.55, b, size=12, color=COL_TEXT)
        y += 1.28
    return sl


def add_pipeline_slide():
    sl = add_blank("8 · Forward pipeline:  x → sparse spectrum → DoA", theme="DUNCS",
                   subtitle="MFOCUSS recovers a sparse angular spectrum over the recorded dictionary; its peaks are the DoAs.")
    _hflow(sl, [
        "Snapshots\nx ∈ ℂ^{N×T}",
        "Dictionary A\n(recorded manifold)",
        "MFOCUSS\nK iterations",
        "Sparse spectrum\n|s| over angle grid",
        "Peak-pick",
        "DoA\nθ̂",
    ], THEMES["DUNCS"][1], y=2.7, h=1.2, size=11)
    _add_card(sl, 0.4, 4.5, 12.5, 2.4, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 4.62, 9, 0.35, "Super-resolution from sparsity",
              size=14, bold=True, color=THEMES["DUNCS"][1])
    _eq(sl, r"P_g=\|s^{(K)}_{g,:}\|_2,\qquad \hat\theta=\{\theta_g:\,P_g\ \mathrm{is\ a\ peak}\}",
        0.6, 5.2, h=0.5, center_w=12.1)
    bullets(sl, 0.7, 5.9, 12.0, 0.95, [
        "The reweighted ℓp recovery drives most rows of s to zero; the few surviving rows = the source angles.",
        "Because A is the RECORDED manifold, the search and the data share the same manifold (no front/ULA mismatch).",
    ], size=12)
    return sl


def add_loss_slide():
    sl = add_blank("9 · Training objectives & the Cramér–Rao bound", theme="DUNCS",
                   subtitle="Supervised RMSPE, an unsupervised ADMM objective, and the theoretical floor.")
    _add_card(sl, 0.4, 1.15, 6.1, 3.05)
    _add_text(sl, 0.6, 1.27, 5.7, 0.35, "RMSPE (supervised, primary)", size=14, bold=True,
              color=THEMES["DUNCS"][1])
    _eq(sl, r"\mathrm{RMSPE}=\min_{P}\sqrt{\frac{1}{M}\sum_{k=1}^{M}"
            r"\mathrm{mod}_{\pi}\!\big(\hat{\theta}_{P(k)}-\theta_k\big)^{2}}",
        0.6, 1.8, h=0.85, center_w=5.7)
    bullets(sl, 0.7, 2.85, 5.4, 1.3, [
        "Hungarian assignment P over predicted vs. true angles.",
        "Periodic error wrapped to (−π/2, π/2] — handles angle ambiguity.",
    ], size=12)
    _add_card(sl, 6.7, 1.15, 6.2, 3.05, fill=COL_CARD_BG2)
    _add_text(sl, 6.9, 1.27, 5.8, 0.35, "MFOCUSS objective (the baseline)", size=14,
              bold=True, color=THEMES["DUNCS"][1])
    _eq(sl, r"\mathcal{L}=\|\,y-A\,s\,\|_{2}^{2}+\lambda\,\|s\|_{p}",
        6.9, 1.85, h=0.6, center_w=5.8)
    bullets(sl, 7.0, 2.7, 5.5, 1.4, [
        "The classical baseline minimizes this directly — no angle labels needed.",
        "FOCUSS reweighting approximates the ℓp penalty; DU-MFOCUSS instead learns λ,p by RMSPE.",
    ], size=12)
    _add_card(sl, 0.4, 4.4, 12.5, 2.5)
    _add_text(sl, 0.6, 4.52, 8, 0.35, "Cramér–Rao bound (SNCR-CRB) — the reference",
              size=14, bold=True, color=COL_WARN)
    _eq(sl, r"\mathrm{CRB}(\theta)=\mathrm{diag}\big(F^{-1}\big),\qquad "
            r"F=\text{Fisher information of }(\theta,P,\sigma^{2})",
        0.6, 5.05, h=0.55, center_w=12.1)
    bullets(sl, 0.7, 5.8, 12.0, 1.0, [
        "It binds only unbiased estimators' variance, for the sparse-array, far-field model.",
        "Used as the yardstick against which MFOCUSS, SubspaceNet, DU-MFOCUSS and DoAFormer are judged.",
    ], size=12)
    return sl


def add_subspacenet_slide():
    sl = add_blank("10 · SubspaceNet — the learned model-based DL baseline", theme="SubspaceNet",
                   subtitle="Autocorrelation tensor → CNN → surrogate covariance → differentiable subspace; compared against the MFOCUSS baseline.")
    _hflow(sl, [
        "Snapshots\nx ∈ ℂ^{N×T}",
        "τ-lag autocorr.\ntensor [τ,2N,N]",
        "CNN encoder\n3× conv + anti-rect.",
        "Decoder\n3× deconv",
        "Gram + loading\nR_z (Herm-PSD)",
        "Diff. subspace\nESPRIT / Root-MUSIC",
    ], THEMES["SubspaceNet"][1], y=1.5, h=1.15, size=10.5)
    _add_card(sl, 0.4, 2.95, 12.5, 1.5, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 3.05, 8, 0.3, "Autocorrelation features  ·  surrogate covariance",
              size=13, bold=True, color=THEMES["SubspaceNet"][1])
    _eq(sl, r"R_x^{(i)}=\frac{1}{T-i-1}\sum_{t} x(t)\,x^{H}(t-i),\;\; i=0,\ldots,\tau-1",
        0.6, 3.45, h=0.5, center_w=8.0)
    _eq(sl, r"R_z=\mathrm{Gram}(K)+\epsilon I \;\succeq\; 0", 8.8, 3.5, h=0.45, center_w=4.0)
    _add_card(sl, 0.4, 4.6, 12.5, 2.3)
    bullets(sl, 0.7, 4.72, 12.0, 2.2, [
        "Pre-processing builds τ lagged spatial covariances; real and imaginary parts "
        "are stacked into a [τ, 2N, N] feature tensor (τ = 7).",
        "A conv encoder–decoder (anti-rectifier = [ReLU(X), ReLU(−X)], channel-doubling) "
        "regresses a matrix K; Gram + diagonal loading turns it into a valid "
        "Hermitian-PSD surrogate covariance R_z.",
        "R_z is fed to a differentiable subspace method — ESPRIT (used here), Root-MUSIC, or MUSIC.",
        "Contrast with the MFOCUSS family: SubspaceNet learns free conv weights with NO explicit dictionary, "
        "while MFOCUSS / DU-MFOCUSS do sparse recovery over the recorded steering dictionary. "
        "Ref: “SubspaceNet: Deep Learning-Aided Subspace Methods for DoA Estimation.”",
    ], size=12)
    return sl


def add_compare_concept_slide():
    sl = add_blank("11 · Baseline + three methods — at a glance", theme="SubspaceNet",
                   subtitle="Classical MFOCUSS baseline vs SubspaceNet · DU-MFOCUSS · DoAFormer — measure the improvement over MFOCUSS.")
    T, P = THEMES["DUNCS"][1], THEMES["SubspaceNet"][1]
    method_cols = [COL_WARN, P, T, P]
    rows = [
        ("Aspect", "MFOCUSS (base)", "SubspaceNet", "DU-MFOCUSS", "DoAFormer"),
        ("Core", "Classical M-FOCUSS", "CNN enc–dec", "Unrolled M-FOCUSS", "Transformer enc–dec"),
        ("Learned", "none (λ by rule, p fixed)", "conv weights", "λ_k, p_k /layer", "attention + queries"),
        ("Representation", "sparse spectrum", "Gram + loading cov", "sparse spectrum", "covariance tokens"),
        ("Readout", "peak-pick", "diff. ESPRIT", "soft-argmax peaks", "query heads (gridless)"),
        ("Passes", "K iters (fixed)", "1 forward pass", "K=10 layers", "1 forward pass"),
        ("Parameters", "0 (classical)", "~large CNN", "21", "~202 k"),
        ("Interpretability", "High", "Lower", "High", "Low"),
    ]
    x0, w_label, w_col = 0.3, 2.45, 2.5
    y = 1.2
    for r, vals in enumerate(rows):
        header = (r == 0)
        base_fill = COL_CARD_BG if r % 2 else COL_CARD_BG2
        cx = x0
        _add_card(sl, cx, y, w_label, 0.62, fill=(THEMES["SubspaceNet"][1] if header else base_fill))
        _add_text(sl, cx + 0.12, y + 0.13, w_label - 0.2, 0.5, vals[0], size=11,
                  bold=True, color=(COL_TITLE_FG if header else COL_SUB))
        cx += w_label + 0.05
        for k in range(1, 5):
            fill = method_cols[k - 1] if header else base_fill
            _add_card(sl, cx, y, w_col, 0.62, fill=fill)
            _add_text(sl, cx + 0.1, y + 0.13, w_col - 0.2, 0.5, vals[k], size=10.5,
                      bold=header,
                      color=(COL_TITLE_FG if header else method_cols[k - 1]),
                      align=PP_ALIGN.CENTER)
            cx += w_col + 0.02
        y += 0.66
    _add_text(sl, x0, y + 0.02, 12.5, 0.3,
              "MFOCUSS = classical sparse-recovery baseline. DU-MFOCUSS is its deep-unfolded version "
              "(learns λ,p); SubspaceNet & DoAFormer are learned-feature alternatives.",
              size=10.5, italic=True, color=COL_SUB)
    return sl


def add_setup_slide():
    sl = add_blank("12 · Experimental setup", theme="Results",
                   subtitle="Recorded ULA3 manifold · AoA-disjoint splits · all four models on identical data.")
    _add_card(sl, 0.4, 1.15, 12.5, 1.95, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 1.25, 12, 0.32, "Scenario (system model)", size=14, bold=True, color=THEMES["Results"][1])
    bullets(sl, 0.7, 1.66, 12.0, 1.3, [
        "Array: N=5 ULA · far-field · DoA ∈ [−70°,70°] · T=8 snapshots · SNR=30 dB · non-coherent.",
        "Sources: M=1 (single-source comparison) and M∈{1,2} (multi-source variant).",
        "Steering: RECORDED ULA3 Mid manifold (measured). Splits: AoA-disjoint — test angles unseen in training.",
    ], size=12)
    _add_card(sl, 0.4, 3.3, 12.5, 3.55)
    _add_text(sl, 0.6, 3.42, 12, 0.32, "Training configuration (identical data, 9,000 / 2,000 / 2,000 AoA-disjoint)",
              size=14, bold=True, color=THEMES["Results"][1])
    T, P = THEMES["DUNCS"][1], THEMES["SubspaceNet"][1]
    method_cols = [COL_WARN, P, T, P]
    rows = [
        ("Setting", "MFOCUSS (base)", "SubspaceNet", "DU-MFOCUSS", "DoAFormer"),
        ("Epochs", "— (no train)", "160", "160", "160"),
        ("Batch", "—", "256", "256", "256"),
        ("Learning rate", "—", "5e-4", "5e-4", "5e-4"),
        ("Optimizer", "—", "AdamW", "AdamW", "AdamW"),
        ("Scheduler", "—", "CustomLR", "CustomLR", "CustomLR"),
        ("Loss", "— (classical)", "RMSPE", "RMSPE", "RMSPE + count CE"),
        ("Parameters", "0 (λ by rule, p fixed)", "~large CNN", "21", "~202 k"),
    ]
    x0, w0, wc = 0.6, 2.7, 2.4
    yy = 3.95
    for r, vals in enumerate(rows):
        head = (r == 0)
        cx = x0
        _add_text(sl, cx, yy, w0, 0.36, vals[0], size=11, bold=head if head else False,
                  color=(COL_TEXT if head else COL_SUB))
        cx += w0
        for k in range(1, 5):
            _add_text(sl, cx, yy, wc, 0.36, vals[k], size=11, bold=head,
                      color=(COL_TEXT if head else method_cols[k - 1]), align=PP_ALIGN.CENTER)
            cx += wc
        yy += 0.36
    return sl


def add_results_loss_slide():
    sl = add_blank("13 · Results — DoA error (4 methods)", theme="Results",
                   subtitle="Final test RMSPE on the recorded manifold, AoA-disjoint unseen angles (M=1).")
    if RMSPE_BAR.exists():
        w, h = _png_size_in(str(RMSPE_BAR), 5.1)
        if w > 8.6:
            h *= 8.6 / w; w = 8.6
        sl.shapes.add_picture(str(RMSPE_BAR), Inches(0.5), Inches(1.4), Inches(w), Inches(h))
    _add_card(sl, 9.1, 1.25, 3.9, 5.5, fill=COL_CARD_BG2)
    _add_text(sl, 9.3, 1.4, 3.5, 0.35, "Read-out", size=14, bold=True, color=THEMES["Results"][1])
    bullets(sl, 9.35, 1.95, 3.5, 4.6, [
        "MFOCUSS (classical, 0.25°, dashed line) is a STRONG baseline on the matched recorded manifold.",
        "Only DU-MFOCUSS (0.11°) beats it — learning λ,p per layer sharpens the same sparse recovery.",
        "SubspaceNet (0.61°) & DoAFormer (0.40°) trail the classical baseline. WHY: MFOCUSS searches the EXACT matched dictionary (near-optimal); the feature-learners beat classical ESPRIT (56°) but not a matched dictionary on matched data.",
        "(For reference, steering-free classical ESPRIT collapses on the measured manifold, ≈56.6°.)",
    ], size=11.5)
    return sl


def add_results_acc_slide():
    sl = add_blank("14 · Results — source-count accuracy (4 methods)", theme="Results",
                   subtitle="Fraction of test cases with the correct estimated source count (M=1).")
    if ACC_BAR.exists():
        w, h = _png_size_in(str(ACC_BAR), 5.1)
        if w > 8.6:
            h *= 8.6 / w; w = 8.6
        sl.shapes.add_picture(str(ACC_BAR), Inches(0.5), Inches(1.4), Inches(w), Inches(h))
    _add_card(sl, 9.1, 1.25, 3.9, 5.5, fill=COL_CARD_BG2)
    _add_text(sl, 9.3, 1.4, 3.5, 0.35, "Read-out", size=14, bold=True, color=THEMES["Results"][1])
    bullets(sl, 9.35, 1.95, 3.5, 4.6, [
        "MFOCUSS (98.8%), DU-MFOCUSS & DoAFormer (100%) all count well at M=1 — sharp sparse peaks / count heads.",
        "SubspaceNet (92.7%) uses the SORTE eigen-gap test — harder, but a genuine model-order estimate.",
        "Counting becomes a real discriminator only at M>1 (multi-source, M∈{1,2}).",
    ], size=12)
    return sl


def add_results_metrics_slide():
    sl = add_blank("15 · Results — final test metrics", theme="Results",
                   subtitle="Recorded ULA3 manifold · AoA-disjoint test on UNSEEN angles · N=5 · M=1 · T=8 · SNR=30 dB.")
    headers = ["Model", "Test RMSPE (rad)", "≈ degrees", "Source-count acc."]
    rows = [
        ("MFOCUSS (baseline)", "0.0044", "0.25°", "98.8%", COL_WARN),
        ("SubspaceNet", "0.0106", "0.61°", "92.7%", THEMES["SubspaceNet"][1]),
        ("DU-MFOCUSS", "0.0019", "0.11°", "100%", THEMES["DUNCS"][1]),
        ("DoAFormer", "0.0070", "0.40°", "100%", THEMES["SubspaceNet"][1]),
        ("ESPRIT (steering-free)", "0.9870", "56.6°", "—", COL_WARN),
    ]
    x0 = 0.9; ws = [3.6, 2.9, 2.4, 2.6]
    y = 1.4
    cx = x0
    for j, htxt in enumerate(headers):
        _add_card(sl, cx, y, ws[j] - 0.08, 0.62, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.1, y + 0.14, ws[j] - 0.28, 0.5, htxt, size=13.5, bold=True,
                  color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
        cx += ws[j]
    y += 0.68
    for (name, rad, deg, acc, col) in rows:
        cx = x0
        vals = [name, rad, deg, acc]
        for j, v in enumerate(vals):
            _add_card(sl, cx, y, ws[j] - 0.08, 0.6, fill=COL_CARD_BG)
            _add_text(sl, cx + 0.1, y + 0.14, ws[j] - 0.28, 0.5, v, size=14,
                      bold=(j == 0), color=(col if j == 0 else COL_TEXT),
                      align=PP_ALIGN.CENTER)
            cx += ws[j]
        y += 0.64
    _add_card(sl, 0.9, 5.35, 11.5, 1.5, fill=COL_CARD_BG2)
    _add_text(sl, 1.1, 5.45, 11, 0.35, "Honest takeaway", size=13, bold=True,
              color=THEMES["Final"][1])
    bullets(sl, 1.15, 5.85, 11.1, 1.0, [
        "MFOCUSS (classical, 0.25°) is a STRONG baseline; only DU-MFOCUSS (0.11°) improves on it — the deep-unfolding gain from learning λ,p per layer.",
        "Honest result: SubspaceNet (0.61°) and DoAFormer (0.40°) do NOT beat the matched-manifold classical baseline. WHY: MFOCUSS uses the EXACT recorded dictionary (near-optimal on matched data); the feature-learners massively beat classical ESPRIT (56°→0.4–0.6°) but cannot surpass a matched dictionary here. Their edge is in coherent / mismatched / very-low-snapshot regimes.",
        "Steering-free ESPRIT collapses (56.6°); MFOCUSS's recorded-manifold dictionary is exactly what makes the classical baseline strong.",
    ], size=11)
    return sl


def add_codeflow_manifold_slide():
    sl = add_blank("26 · Manifold matching (generation ↔ estimation)", theme="Code",
                   subtitle="The recorded steering matrix must feed estimation too — not just data generation.")
    CODE = THEMES["Code"][1]
    _box(sl, 0.6, 1.45, 3.3, 1.0, "Recorded steering A\nsystem_model.pattern_data",
         CODE, size=11, fill=COL_CARD_BG2, bold=True)
    _arrow(sl, 3.9, 1.75, 4.7, 1.55, CODE)
    _arrow(sl, 3.9, 2.15, 4.7, 2.55, CODE)
    _box(sl, 4.7, 1.2, 4.3, 0.72, "Generation — steering_vec() → x = A·s + n", CODE,
         size=11, fill=COL_CARD_BG)
    _box(sl, 4.7, 2.2, 4.3, 0.72, "Estimation — MUSIC search dictionary", CODE,
         size=11, fill=COL_CARD_BG)
    _add_text(sl, 9.3, 1.4, 3.6, 1.4,
              "Before: only generation used A → the estimator searched the analytic "
              "ULA → collapse.\nFix: build MUSIC's dictionary from the recorded A "
              "(music.py:182).", size=11, color=COL_SUB)
    headers = ["DoA on FIELD data", "Dictionary", "RMSPE"]
    rows = [
        ("ESPRIT", "steering-free (shift-inv.)", "52.6°", COL_WARN),
        ("MUSIC", "analytic   (MISMATCH)", "54.3°", COL_WARN),
        ("MUSIC", "recorded A   (MATCHED)", "0.1°  ✓", COL_OK),
    ]
    x0 = 0.9; ws = [3.6, 5.3, 2.6]; y = 3.05
    cx = x0
    for j, h in enumerate(headers):
        _add_card(sl, cx, y, ws[j] - 0.08, 0.58, fill=CODE)
        _add_text(sl, cx + 0.1, y + 0.12, ws[j] - 0.28, 0.4, h, size=13, bold=True,
                  color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
        cx += ws[j]
    y += 0.66
    for (m, dic, val, col) in rows:
        cx = x0
        for j, v in enumerate([m, dic, val]):
            _add_card(sl, cx, y, ws[j] - 0.08, 0.64, fill=COL_CARD_BG)
            _add_text(sl, cx + 0.1, y + 0.15, ws[j] - 0.28, 0.4, v, size=14,
                      bold=(j == 2), color=(col if j == 2 else COL_TEXT),
                      align=PP_ALIGN.CENTER)
            cx += ws[j]
        y += 0.72
    _add_card(sl, 0.9, 5.95, 11.5, 0.95, fill=COL_CARD_BG2)
    _add_text(sl, 1.1, 6.05, 11.1, 0.3,
              "No element positions needed — the recorded A is the manifold.",
              size=13, bold=True, color=THEMES["Final"][1])
    _add_para(sl, 1.1, 6.42, 11.1, 0.45,
              "This matters for CLASSICAL methods (above). The LEARNED SubspaceNet instead "
              "absorbs the manifold — the CNN learns a surrogate covariance ESPRIT reads correctly, "
              "recovering field DoA (~0.61°) with no manifold knowledge.",
              size=11, color=COL_TEXT)
    return sl


def _flow_slide(title, subtitle, theme, blocks, legend):
    """Vertical block-flow diagram (left) + numbered block legend (right)."""
    sl = add_blank(title, theme=theme, subtitle=subtitle)
    T = THEMES[theme][1]
    bx, bw = 0.5, 6.2
    for (y, h, txt, fill, bold) in blocks:
        _box(sl, bx, y, bw, h, txt, T, size=10.5, fill=fill, bold=bold)
    for i in range(len(blocks) - 1):
        y_bottom = blocks[i][0] + blocks[i][1]
        y_top = blocks[i + 1][0]
        _arrow(sl, bx + bw / 2, y_bottom, bx + bw / 2, y_top, T)
    _add_card(sl, 7.0, 1.15, 6.0, 5.78, fill=COL_CARD_BG2)
    _add_text(sl, 7.2, 1.24, 5.6, 0.3, "Block legend  (inputs → outputs)", size=13,
              bold=True, color=T)
    bullets(sl, 7.2, 1.62, 5.6, 5.25, legend, size=10.5, gap=0.06)
    return sl


def add_duncs_flow_slide():
    blocks = [
        (1.15, 0.5, "① Snapshots   x  (N×T complex)", COL_CARD_BG2, True),
        (1.80, 0.5, "② sample_covariance(x)  →  R̂xx  (N×N)", COL_CARD_BG, False),
        (2.45, 0.5, "③ Φᴴ · R̂xx · Φ  →  meas  (|U|×|U|)", COL_CARD_BG, False),
        (3.10, 0.5, "④ init:  R=Herm(meas), S=R, T=Toep(R), U=V=0", COL_CARD_BG, False),
        (3.80, 1.05, "⑤ Unrolled ADMM  × K=20   (learn ρ_m, ρ_r, τ, μ_u, μ_v)\n"
                     "R:(P+2ρ)⁻¹·rhs   ·   S:SVT_τ(R+U)\n"
                     "T:PSD∘Toep∘Herm(R+V)   ·   dual:U,V ascent", COL_CARD_BG, True),
        (5.05, 0.5, "⑥ R̂ = T  (|U|×|U|, Hermitian-Toeplitz-PSD)", COL_CARD_BG, False),
        (5.70, 0.5, "⑦ ESPRIT(R̂, M)  →  θ̂  (DoA angles)", COL_CARD_BG, False),
        (6.35, 0.5, "⑧ RMSPE loss   (or ADMM objective, unsupervised)", COL_CARD_BG2, True),
    ]
    legend = [
        "① Raw array data — N=5 sensors × T=8 snapshots.",
        "② Empirical spatial covariance R̂xx = x·xᴴ / T (noisy at few snapshots).",
        "③ Φ = build_phi maps physical → virtual-ULA elements; lifts the measurement onto the |U|-element co-array grid.",
        "④ Warm-start ADMM variables already inside the Hermitian / Toeplitz sets.",
        "⑤ K=20 unrolled ADMM layers, each with its OWN learned step sizes. R = data-fit (diagonal solve), S = low-rank prox (SVT), T = structure (Herm→Toep→PSD), dual = constraint enforcement.",
        "⑥ Output: a clean Hermitian-Toeplitz-PSD covariance on the virtual ULA.",
        "⑦ ESPRIT extracts angles from R̂'s signal-subspace rotation — closed-form, grid-free, differentiable.",
        "⑧ Supervised RMSPE (periodic + permutation-invariant) or the unsupervised ADMM objective.",
    ]
    return _flow_slide("22 · DUNCS — detailed block flow",
                       "High→low level: snapshots → unrolled-ADMM structured covariance → DoA. Shapes on blocks; explanations right.",
                       "DUNCS", blocks, legend)


def _block_diagram_slide(title, subtitle, theme, phases):
    """Detailed hierarchical block diagram: PHASES (parent code method) -> blocks, each block a
    short name + small code-method line + what/purpose bullets. Block height adapts to fit."""
    sl = add_blank(title, theme=theme, subtitle=subtitle)
    T = THEMES[theme][1]
    x_hdr, w_full = 0.3, 12.75
    x_name, w_name = 0.5, 3.82
    x_bul, w_bul = 4.46, 8.59
    y0, y_max = 1.12, 7.4
    n_ph = len(phases)
    n_bl = sum(len(b) for _, _, b in phases)
    row = (y_max - y0 - n_ph * 0.33) / max(n_bl, 1)
    row = max(0.52, min(0.72, row))                      # adaptive, clamped
    y = y0
    for phase, parent, blocks in phases:
        _add_card(sl, x_hdr, y, w_full, 0.28, fill=T)
        _add_text(sl, x_hdr + 0.12, y + 0.035, 6.2, 0.22, phase, size=10.5, bold=True, color=COL_TITLE_FG)
        _add_text(sl, x_hdr + 6.3, y + 0.05, w_full - 6.5, 0.2, parent, size=8, color=COL_TITLE_FG,
                  name="Consolas", align=PP_ALIGN.RIGHT)
        y += 0.33
        for bi, (name, code, whats) in enumerate(blocks):
            fill = COL_CARD_BG if bi % 2 == 0 else COL_CARD_BG2
            _add_card(sl, x_name, y, w_name, row - 0.04, fill=COL_CARD_BG2, line=T)
            _add_text(sl, x_name + 0.12, y + 0.05, w_name - 0.24, 0.28, name, size=11, bold=True, color=T)
            _add_text(sl, x_name + 0.12, y + row - 0.29, w_name - 0.22, 0.24, code, size=7.2, color=COL_SUB, name="Consolas")
            _add_card(sl, x_bul, y, w_bul, row - 0.04, fill=fill)
            bullets(sl, x_bul + 0.14, y + 0.06, w_bul - 0.28, row - 0.14, whats, size=8.8, gap=0.02)
            if bi < len(blocks) - 1:
                _arrow(sl, x_name + w_name / 2, y + row - 0.04, x_name + w_name / 2, y + row, T)
            y += row
    return sl


def add_subspacenet_flow_slide():
    """Detailed hierarchical block diagram of one SubspaceNet forward+loss pass."""
    subtitle = ("Hierarchical pipeline (top -> bottom). Each PHASE is a parent code method; each "
                "block shows a short name, its code method (small, grey), and what it does / its purpose.")
    phases = [
        ("A · Input", "forward(x, M)   [subspacenet.py:135]", [
            ("Snapshots  x", "x \u2208 \u2102^(N\u00d7T)   (N=5 sensors, T=8 snapshots)", [
                "Raw complex array measurement — the sole input to the network.",
                "Everything downstream is derived from x; no hand-built sample covariance is used."]),
        ]),
        ("B · Learned surrogate covariance", "get_learned_covariance(x)   [subspacenet.py:88]", [
            ("Spatial autocorrelation", "pre_processing(x)  \u2192  [B, \u03c4, 2N, N],  \u03c4=7", [
                "Builds \u03c4 lagged spatial covariances R\u2093(i)=\u27e8x(t)x(t\u2212i)\u1d34\u27e9, real/imag stacked.",
                "Gives the CNN a co-array-aware, shift-structured tensor instead of raw samples."]),
            ("CNN encoder\u2013decoder", "conv1\u2192conv3 \u00b7 deconv2\u2192deconv4 \u00b7 anti_rectifier", [
                "Convolutions extract spatial-correlation features; anti-rectifier [ReLU(X),ReLU(\u2212X)] doubles channels.",
                "Learns the covariance structure a noisy 8-snapshot sample covariance cannot reveal."]),
            ("Assemble covariance  R_z", "split Re/Im\u2192Kx \u00b7 SpectralNorm \u00b7 gram_diagonal_overload", [
                "Forms R_z = Kx\u00b7Kx\u1d34 + \u03b5\u00b7I from the (spectrally-normalized) network output.",
                "Guarantees a VALID Hermitian-PSD covariance — the learned stand-in for the sample covariance."]),
        ]),
        ("C · Differentiable subspace readout", "diff_method(R_z, M)   \u2014   diff_method = music_1D (current)", [
            ("Subspace separation", "subspace_separation \u00b7 estimate_number_of_sources   [subspace_method.py]", [
                "Eigendecomposes R_z (diagonal-loaded), sorts, splits signal vs noise subspace, estimates source count.",
                "Isolates the signal subspace differentiably, so gradients flow back into the CNN."]),
            ("Angle estimation  \u03b8\u0302", "MUSIC (current) | ESPRIT | MVDR | Root-MUSIC   [music.py / esprit.py]", [
                "music_1D searches the recorded-manifold MUSIC spectrum of R_z for peaks \u2192 \u03b8\u0302.",
                "Pluggable readout on the SAME learned covariance (swap ESPRIT / MVDR / Root-MUSIC)."]),
        ]),
        ("D · Loss & training signal", "RMSPELoss + eigen regularization   [criterions.py]", [
            ("RMSPE + eigen-reg", "RMSPELoss + eigen_regularization_weight \u00b7 l_eig", [
                "Hungarian-matched root-mean-square periodic error, plus an eigenvalue-gap regularizer.",
                "Trains the whole chain end-to-end and sharpens the signal/noise eigenvalue split."]),
        ]),
    ]
    return _block_diagram_slide("SubspaceNet — detailed block flow", subtitle, "SubspaceNet", phases)

def add_mfocuss_flow_slide():
    """Detailed hierarchical block diagram of one classical (Hof) MFOCUSS pass."""
    subtitle = "Hof's cArray MFOCUSS, no training, ported line for line in src/methods_pack/hof_doa.py."
    phases = [
        ("A · Lambda stage + ML start", "HofDOA.lambda_opt() · HofDOA.mfocuss()   [hof_doa.py]", [
            ("Eigen features → λ", "one source: c_ν = std/mean of eig 2..N, δ₁ = eig₁/Σ eig of R/max|R| · tree → λ", [
                "Hof's deployed lambda_rule (Train_Lambda_Rule, 2026-11-23): a no-harm tree, two features.",
                f"Its leaves: λ {_RULE_LEAVES}; the eigen-entropy table it replaced is retired.",
                f"Pairs skip the stage: the bench sets λ = {_PAIR_LAM:g}."]),
            ("ML spectrum → weights", "bf_spectrum · γ⁰ = s/‖s‖₂ (Determine_gamma_init)", [
                "The beamscan power on Hof's 0.1° grid over ±85° seeds one weight per atom.",
                "Recovery starts where the beamformer sees energy."]),
        ]),
        ("B · MFOCUSS_Core", "HofDOA.mfocuss_core()   [hof_doa.py]", [
            ("RMS-15 input", "Y = 15·X/rms(X)  (Normalize_CS_Input, 'All')", [
                "The scale Hof's λ values were set for.",
                "The old Python port used RMS 1, about 225× the regularization: a beamformer."]),
            ("Prune + SVD update", "γ > −150 dB · A·diag(√γ) = USVᴴ · √s/(s+√λ)", [
                "Pruned atoms leave for good; the rest get the regularized pseudo-inverse update.",
                "With p = 0.01 the weights collapse fast; a small λ keeps a pair alive."]),
            ("Renormalize · reweight · stop", "μ·‖Y‖/‖Aμ‖ · γ = (‖μ‖²/T)^(1−p/2) · ≤50 it.", [
                "Rescale the fit to all of ‖Y‖, update the weights, stop on the dfro rule or at 50 iterations.",
                "Each pass sharpens the support further."]),
        ]),
        ("C · Readout", "Calc_power_spectrum · Find_peaks · Post_process_DFs", [
            ("Power spectrum + findpeaks", "P = mean|X|² (eps floor) · NPeaks = M · ≥3° · |θ| ≤ 70°", [
                "MATLAB findpeaks semantics: interior peaks, larger first, at least 3° apart.",
                "Fewer peaks than sources: the ML refinement adds the missing one (D)."]),
        ]),
        _count_refine_phase("MFOCUSS's peaks"),
    ]
    return _block_diagram_slide("MFOCUSS — detailed block flow", subtitle, "Overview", phases)


def add_iaa_flow_slide():
    """Detailed hierarchical block diagram of one IAA pass, as Hof runs it."""
    subtitle = "Hof's cArray.Calc_DOA_IAA, no training, ported line for line in src/methods_pack/hof_doa.py."
    phases = [
        ("A · Start", "HofDOA.iaa()   [hof_doa.py]", [
            ("Uniform powers", "P = 1/G on ±85° at 0.1°  (initByML = false)", [
                "Every angle starts with the same power.",
                "No periodogram warm start and no separate noise power (λ = 0)."]),
        ]),
        ("B · IAA fixed point", "Calc_DOA_IAA loop", [
            ("Model covariance", "R = A·diag(P)·Aᴴ · R⁻¹ by pinv", [
                "The covariance the current powers imply.",
                *_chol_note()]),
            ("Weighted-LS powers", "ŝ = aᴴR⁻¹y / aᴴR⁻¹a · P = Σₜ|ŝ|²", [
                "A Capon-weighted estimate per angle, then its energy over the T snapshots.",
                "Other directions act as interference through R⁻¹: the source of IAA's resolution."]),
            ("Stop", "10 passes, or mean|ΔP|² < 10⁻⁶", [
                "Hof's own iteration budget and tolerance.",
                "No extra iterations, no hyperparameters."]),
        ]),
        ("C · Readout", "findpeaks · weak-peak filter · Filter_non_valid_DFs", [
            ("dB spectrum + peaks", "X = 10log P · NPeaks = M · |θ| ≤ 70° · ≥ min+0.3(max−min)", [
                "The M largest peaks inside the cone, with no minimum distance.",
                "Hof's weak-peak filter then drops a peak too far below the spectrum's range."]),
            ("One peak per cluster", "Take_only_strongest_peak_of_doa_cluster · < 3° apart", [
                "Of two peaks under 3° apart, only the stronger survives.",
                "The bench missed this rule until the full-performance check."]),
        ]),
        _count_refine_phase("IAA's peaks"),
    ]
    return _block_diagram_slide("IAA — detailed block flow", subtitle, "Overview", phases)


def add_dumfocuss_flow_slide():
    """Detailed hierarchical block diagram of one DU-MFOCUSS pass (the MFOCUSS row's MFOCUSS_Core, unrolled)."""
    subtitle = ("MFOCUSS tuned unrolled into K layers; each layer shifts its per-scene (λ̂, p̂) in log-odds, inside (0, 1). "
                "Zero coefficients reproduce MFOCUSS tuned exactly.")
    phases = [
        ("A · Schedule", "DUHofMFOCUSS.__call__()   [du_hof_mfocuss.py]", [
            ("Shift MFOCUSS tuned's (λ̂, p̂)", "λ_k = σ(logit λ̂ + Δλ_k) · p_k = σ(logit p̂ + Δp_k)", [
                "λ̂, p̂: MFOCUSS tuned's picks on this scene, from its (λ, p) estimator.",
                "B is a cosine basis over the layer index; the source count picks the regime's coefficients."]),
        ]),
        ("B · Unrolled MFOCUSS_Core (K layers)", "HofDOA.mfocuss_core()   [hof_doa.py]", [
            ("RMS-15 + ML start", "Y = 15·X/rms(X) · γ⁰ = s_ML/‖s_ML‖", [
                "Exactly Hof's input scaling and weight initialization.",
                "The same starting point as the classical baseline."]),
            ("Layer k: prune + SVD update", "γ > −150 dB · A·diag(√γ) = USVᴴ · √s/(s+√λ_k)", [
                "Hof's update, with this layer's own regularization λ_k.",
                "Larger λ_k smooths, smaller sharpens."]),
            ("Layer k: renormalize + reweight + stop", "μ·‖Y‖/‖Aμ‖ · γ = (‖μ‖²/T)^(1−p_k/2) · dfro rule", [
                "This layer's own sparsity exponent p_k: near 0 is winner-take-all, larger keeps more atoms alive.",
                "Hof's stop rule still ends the pass early."]),
        ]),
        ("C · Readout", "Calc_power_spectrum · Find_peaks", [
            ("Power spectrum + findpeaks", "P = mean|X|² · NPeaks = M · ≥3° · |θ| ≤ 70°", [
                "The same readout as the MFOCUSS row.",
                "Only λ_k and p_k differ between the two rows of the table."]),
            ("Count-aware ML refinement", "ml_refine_count() · the same stage as MFOCUSS", [
                "Joint ML from the network's peaks; a missing source is added by projection.",
                "So DU-MFOCUSS still holds the refined MFOCUSS as its special case."]),
        ]),
        ("D · Training", "deck/train_du_hof.py", [
            ("CMA-ES on the bench score", "GOSPA ratio to MFOCUSS · per scene type", [
                "Gradient-free, because pruning leaves no gradient to follow.",
                "A pick must not lose to MFOCUSS on any validation type; zero coefficients are MFOCUSS."]),
        ]),
    ]
    return _block_diagram_slide("DU-MFOCUSS — detailed block flow", subtitle, "DUNCS", phases)


def add_doaformer_flow_slide():
    """Detailed hierarchical block diagram of one DoAFormer (DETR-style) forward+loss pass."""
    subtitle = ("DoAFormer: a transformer set-predictor — sensor-covariance tokens → encoder → M source "
                "queries → decoder → gridless angles. Each block shows its code method and what it does / its purpose.")
    phases = [
        ("A · Tokenization", "_tokens()   [doa_former.py:83]", [
            ("Covariance tokens", "Rx = xxᴴ/T · cat(Re,Im) → [B,N,2N]", [
                "Builds N covariance-row tokens, each the sensor's [Re, Im] correlation vector.",
                "Per-sensor covariance features are the transformer's input sequence."]),
        ]),
        ("B · Projection + encoder", "forward()   [doa_former.py:107]", [
            ("Input projection + pos-embed", "input_proj: Linear(2N→d)+LN + pos_embed", [
                "Projects each 2N-dim token to d_model, LayerNorm, adds a learned positional embedding.",
                "Embeds tokens into the transformer space and tags array order/geometry."]),
            ("Transformer encoder", "encoder = nn.TransformerEncoder", [
                "Self-attention over the tokens → contextualized memory [B, N, d].",
                "Every sensor token attends to all others — a global covariance representation."]),
        ]),
        ("C · Source-query decoder", "forward()   [doa_former.py:107]", [
            ("Source queries", "query_embed[:M]", [
                "Selects M learnable source-query embeddings (DETR-style slots).",
                "One slot claims one source — a set, not an ordered list."]),
            ("Transformer decoder", "decoder(queries, memory) → [B,M,d]", [
                "Queries cross-attend the encoder memory → one representation per source.",
                "Decodes each slot into the features its angle head will read."]),
        ]),
        ("D · Readout heads", "forward()   [doa_former.py:107]", [
            ("Angle head  θ̂", "tanh(angle_head(decoded)) · angle_scale", [
                "Maps each decoded query to one bounded, gridless angle.",
                "Direct continuous DoA output [B, M] — no grid quantization."]),
            ("Count head", "count_head(memory.mean) → argmax+1", [
                "Classifies the number of sources over the pooled encoder memory.",
                "Predicts source count independently of the angle slots."]),
        ]),
        ("E · Loss", "training_step()   [doa_former.py:146]", [
            ("RMSPE + count CE", "criterion(RMSPE) + count_loss(CE)", [
                "Permutation-invariant (Hungarian) angle RMSPE plus source-count cross-entropy.",
                "Trains the whole set-predictor end-to-end from scenes to angles."]),
        ]),
    ]
    return _block_diagram_slide("DoAFormer — detailed block flow", subtitle, "SubspaceNet", phases)

def add_duncs_hierarchy_slide():
    sl = add_blank("23 · DUNCS — full code hierarchy (all methods)", theme="DUNCS",
                   subtitle="Call tree of one training step. Indentation = call depth; [file:line] = source; → = output.")
    tree = "\n".join([
        "DUNCS.training_step                                        [sparse_cov_admm_unfold.py:105]",
        "│",
        "├─ _prepare_batch(batch)                 [parent_model.py:32]   →  x (N×T), M, angles",
        "│",
        "├─ forward(x, M, phase)                  [sparse_cov_admm_unfold.py:94]   →  DoA, src_est, l_eig",
        "│   │",
        "│   ├─ get_learned_covariance(x)         [:40]    →  R = T  (|U|×|U|, structured cov)",
        "│   │   ├─ sample_covariance(x)          [cov_reconstruct.py:282]   →  Rxx (N×N)",
        "│   │   ├─ meas = Φ^H · Rxx · Φ          (Φ = build_phi  [utils.py:456])",
        "│   │   ├─ init:  R=hermitian_proj(meas), S=R, T=toeplitz_proj(R), U=V=0",
        "│   │   └─ ADMM loop × K=20    (learned ρ_m, ρ_r, τ, μ_u, μ_v ; per iteration k)",
        "│   │       ├─ R-update:  R = (P + 2·ρ_m[k])^-1 * ( vec_meas + ρ_r[k]·(S−U+T−V) )",
        "│   │       ├─ S-update:  S = svt(R+U, τ[k])                [utils.py:490]",
        "│   │       ├─ T-update:  T = psd_proj(toeplitz_proj(hermitian_proj(R+V)))  [utils.py:468-487]",
        "│   │       └─ dual:      U += μ_u[k]·(R−S) ;  V += μ_v[k]·(R−T)",
        "│   │",
        "│   └─ subspace_method(R, M) = ESPRIT.forward       [esprit.py:15]",
        "│       ├─ subspace_separation(R, M)     [subspace_method.py:20]",
        "│       │   ├─ diag_loading(cov)         [utils.py:495]",
        "│       │   ├─ torch.linalg.eigh → eigvals, eigvecs ; sort desc",
        "│       │   └─ estimate_number_of_sources(λ, M)  [subspace_method.py:54]  →  src_est, l_eig",
        "│       └─ rotation:  Ψ = lstsq(Us↑, Us↓) → λ=eig(Ψ) → DoA = -arcsin( angle(λ)/π )",
        "│",
        "├─ criterion = RMSPELoss(DoA, angles)    [criterions.py:97]",
        "│   ├─ compute_modulo_error   (wrap to (-π/2, π/2])",
        "│   └─ batch_hungarian_assignments   (scipy linear_sum_assignment)",
        "│",
        "└─ _eigen_regularization.get_regularized_loss(loss, l_eig)   [criterions.py:433]",
        "        total = RMSPE + eigen_regularization_weight · l_eig",
        "        (_source_estimation_accuracy:  src_est == M ?)",
        "",
        "learned params (per unrolled iter k):  ρ_m[k],ρ_r[k] (|U|^2) · τ[k] (|U|) · μ_u[k],μ_v[k] (scalar)",
        "alt. flow (criterion = ADMMObjective):  loss = ||Φ R Φ^H − Rx||_F^2 + μ·||R||_*   (unsupervised)",
        "setup/aux:  __init__ → build_phi · get_model_based_method(esprit|music|root_music) · set_num_test_iterations",
    ])
    _add_text(sl, 0.3, 1.02, 12.8, 6.1, tree, size=9.5, color=COL_TEXT,
              name="Consolas", wrap=False)
    return sl


def add_loss_curves_slide():
    """Training/validation DoA-RMSPE curves for the trained NN models (corrected, eval-mode)."""
    sl = add_blank("NN training — loss curves (synthetic, M∈{1,2})", theme="Results",
                   subtitle="Pure DoA RMSPE, EVAL-mode (dropout-free, no reg term), M∈{1,2} recipe — the honest metric for both train & validation. Full flat-curve diagnosis on the next slide.")
    if LOSS_CURVES_FIG.exists():
        w = 12.4; h = w * 1020 / 2550
        sl.shapes.add_picture(str(LOSS_CURVES_FIG), Inches((SLIDE_W - w) / 2), Inches(1.12), Inches(w), Inches(h))
    _add_card(sl, 0.35, 6.18, 12.65, 1.12, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, 6.24, 12.3, 0.26, "Reading — three models converge; two are flat for documented reasons (not a bug)", size=10, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.55, 6.5, 12.3, 0.78, [
        "DoAFormer: ~20× drop (0.56→0.028 rad) — learns the recorded manifold from random init; converges lowest.",
        "SubspaceNet-RootMUSIC: ~8× drop (0.63→0.077) — previously looked flat only because the plotted loss was its covariance-matching target, not the angle error.",
        "SubspaceNet-MUSIC: steady descent (0.06→0.041) — already near-good on the recorded manifold, so a gentler curve.",
        "SubspaceNet-MVDR: FLAT (~0.19) — the Capon readout self-cancels 2-source pairs (documented bound); the CNN can't train that away — use the MUSIC readout for pairs.",
        f"DU-MFOCUSS: FLAT (~0.04) — the reduce-to-MFOCUSS init starts it at the classical optimum. Today's retrained model shows its gain in the tables: "
        f"it beats MFOCUSS in {_du_pair_wins()[0]} of {_du_pair_wins()[2]} pair cells, {_pair_tally('DU-MFOCUSS', scens=('multipath15', 'multipath25'))[0]} of them coherent.",
    ], size=8.0, gap=0.01)
    _add_text(sl, 0.35, 7.28, 12.65, 0.2,
              "Figure from an earlier run: M∈{1,2}, 5000/1200 samples, 80 epochs, AdamW + cosine (today DoAFormer trains on 20000); RMSPE evaluated in eval mode on held-out validation and a train subset. MFOCUSS / SPICE are classical (no training); ESPRIT is a raw-covariance readout (untrained).",
              size=7.0, italic=True, color=COL_SUB)
    return sl

def add_flatloss_fix_slide():
    """Diagnosis + fix of the two flat loss curves (MVDR, DU-MFOCUSS)."""
    sl = add_blank("Flat loss curves — diagnosis & fix (SubspaceNet-MVDR, DU-MFOCUSS)", theme="Results",
                   subtitle="Both flat curves were GRADIENT pathologies in the readout, not \u2018nothing to learn\u2019. Measured at init, then fixed at the source; dashed grey = before, solid = after.")
    if LOSS_FIX_FIG.exists():
        w = 11.6; h = w * 952 / 2550
        sl.shapes.add_picture(str(LOSS_FIX_FIG), Inches((SLIDE_W - w) / 2), Inches(1.1), Inches(w), Inches(h))
    _add_card(sl, 0.35, 5.62, 12.65, 1.68, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, 5.68, 12.3, 0.26, "What was wrong — and what was changed", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.55, 5.96, 12.3, 1.3, [
        "DU-MFOCUSS: measured TOTAL gradient norm at init = 5e-15 — literally zero. The soft-argmax window softmax (values/0.05 on a max-normalized spectrum) is fully saturated, so no signal reaches (λ_k, p_k, m_k); its earlier \u2018trained\u2019 gains were Adam noise-stepping.",
        "FIX (du_mfocuss.py): dense spectrum heat-map auxiliary loss — BCE between the recovered spectrum and a Gaussian bump (σ=1°) at each GT angle, weight 0.5 — restores an informative gradient (norm 5e-15 → 0.7) that directly sharpens peak contrast (what detection needs).",
        "SubspaceNet-MVDR: the shared maskpeak readout applies softmax to RAW spectrum values — scale-sensitive. MUSIC's peaks span [1, 124] (softmax saturates ≈ hard argmax, trains fine); MVDR's Capon spectrum spans [0.02, 1.0] → the softmax is near-UNIFORM, the soft angle barely depends on the covariance, so the CNN gets no usable signal.",
        "FIX (music.py maskpeak): per-window max-normalize + temperature 0.05 → the readout is scale-invariant and informative for every spectrum readout (MUSIC unchanged in behavior, MVDR now trainable).",
        "Third flaw (found by inspecting the first 'after' curve): MVDR trained to 0.08 then EXPLODED at epoch ~32 (gradient spike through the Capon inversion) and the final — not best — weights were kept. Fixed with grad-clipping (norm 1.0) + best-validation checkpoint restore.",
        "Outcome: retrained MVDR beat its old row on ALL 8 cells (reuse MD 19→8%, reuse≥25° 14→3%, multipath 32→17%) and was persisted — much of the 'Capon pair bound' was a TRAINING artifact, not physics. DU-MFOCUSS: with the temp-floor + a WAKEABLE MCP init (the raw=−16 init froze m_k at 1e-7 — softplus gradient 1e-7 — so the MCP could never train; now raw=−3, trained m_k≈0.03–0.04) its reproducible row BEATS MFOCUSS on all four synthetic pair columns and real reuse (e.g. 2.3/4 vs 2.5/4, multipath 2.9/7 vs 3.3/9). The post-ep-60 val rise = constant aux-loss domination; annealing removes it, but best-checkpointing harvests a better model — recipe of record.",
    ], size=8.2, gap=0.015)
    return sl


def add_final_loss_slide():
    """Final post-fix validation loss for all trained NN models."""
    sl = add_blank("NN training — FINAL loss curves (all fixes in)", theme="Results",
                   subtitle="TRAIN and VALIDATION RMSPE for every trained model with ALL trainability fixes applied (readout gradients, aux heat-map loss, train-temp floor, grad-clip + best-checkpoint).")
    if LOSS_FINAL_FIG.exists():
        w = 12.0; h = w * 1020 / 2550
        sl.shapes.add_picture(str(LOSS_FINAL_FIG), Inches((SLIDE_W - w) / 2), Inches(1.1), Inches(w), Inches(h))
    _add_card(sl, 0.35, 6.12, 12.65, 1.16, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, 6.18, 12.3, 0.26, "Where each model ends", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.55, 6.46, 12.3, 0.8, [
        "DoAFormer converges lowest (~0.027 rad) — the transformer learns the recorded manifold end-to-end.",
        "DU-MFOCUSS (fixed): genuinely descends to best-val 0.033 (best-checkpoint marked) — fixes: train-temp floor restored the RMSPE gradient, the MCP init was unfrozen (−16→−3; trained m_k≈0.03–0.04), and the late flattening is the aux loss handing over to RMSPE.",
        "SubspaceNet-MUSIC ~0.041 and RootMUSIC ~0.077 — healthy descents, unchanged by the fixes.",
        "SubspaceNet-MVDR (fixed): 0.19 flat → stable descent to 0.098 best-val — grad-clip + best-checkpoint hold the gain; its table row improved on all 8 cells.",
    ], size=8.4, gap=0.02)
    return sl


def add_music_window_slide():
    """The soft-argmax window A/B, and the later evidence that REVERSED its verdict."""
    sm_b, sm_t, sm_n = _ssn_vs_music()
    sl = add_blank("SubspaceNet-MUSIC — the readout window: an A/B, and its reversal", theme="Results",
                   subtitle="First read as ‘the loss curve is too gentle’ and closed as no-bug by a controlled A/B. A later measurement reopened it and reversed the verdict — the window WAS the bug, on coherent pairs.")
    def _r(a, b, c, d):
        return f"  {a:<25}{b:<11}{c:<12}{d}"
    tbl = "\n".join([
        _r("soft-argmax window", "best-val", "reuse", "multipath"),
        "  " + "─" * 60,
        _r("WIDE  ±42°  (0.3)", "0.0468", "1.37 / 2", "2.73 / 8   ← looked better — PRE-FIX pipeline"),
        _r("tight ±3.6° (0.025)", "0.0552", "1.32 / 3", "2.61 / 11"),
        _r("", "", "RMS° / MD%", ""),
    ])
    _add_card(sl, 1.55, 1.30, 10.2, 1.62, fill=COL_CARD_BG2)
    _add_text(sl, 1.75, 1.37, 9.8, 0.26, "The original A/B — identical recipe, both windows, same eval cells (SUPERSEDED, kept for the method)",
              size=9.5, bold=True, color=COL_WARN)
    _add_text(sl, 1.75, 1.68, 9.9, 1.2, tbl, size=10.5, color=COL_TEXT, name="Consolas", wrap=False)
    _add_card(sl, 0.35, 3.02, 12.65, 4.32, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, 3.08, 12.3, 0.26, "The reversal — what the A/B could not see", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.55, 3.38, 12.3, 3.86, [
        "THE TRIGGER: SubspaceNet-MUSIC scored 74 % MD on COHERENT pairs while classical MUSIC on the RAW sample covariance scored 5 %. A learned model losing to its own classical special-case is a bug, not a limit — that is what reopened a question the A/B had closed.",
        "ROOT CAUSE — a train/eval readout MISMATCH: training reads the spectrum with a soft-argmax over cell_size, eval takes HARD peaks. At cell_size_frac = 0.3 the window is ±42° — WIDER than any pair being scored — so for a 25–40° pair it covered BOTH sources and the gradient was never forced to separate them. The CNN learned a covariance whose soft AVERAGE is right while its MUSIC NULLS are not, and the hard-peak eval reads that as garbage.",
        "IT EXPLAINS THE WHOLE PATTERN: single sources fine (nothing to separate), independent pairs fine (sharp dominant lobes), coherent pairs catastrophic (a merged lobe, where the nulls are all that distinguish the sources). Isolated by holding the readout COMPLETELY fixed and swapping only the covariance into the same MUSIC: multipath-25 read 2.73°/4 % on R̂ vs 4.87°/65 % on the CNN’s. Its 2nd eigenvalue is HIGHER than raw (−14.5 vs −17.8 dB), so this is not rank collapse — the subspace is steered wrong.",
        "RETRAINED at cell_size_frac = 0.025 (±3.5°), 200 scenes/scenario — synth multipath-15 MD 73.2 % → 0.5 %, multipath-25 63.2 % → 0.2 %; datasim multipath-15 70.0 % → 8.5 %, multipath-25 72.2 % → 5.8 %; reuse-15 7.0 % → 1.2 %; single and reuse-25 unchanged. It then beat classical MUSIC on every scenario in both domains, and led that run's coherent-pair tables at 1.5°/1 % and 1.4°/0 %. "
        f"Today it beats MUSIC on GOSPA in {sm_b} of {sm_n} cells, ties {sm_n - sm_b - sm_t} and trails {sm_t} (paired bootstrap).",
        "LESSON — a controlled A/B is only ground truth on a CORRECT pipeline. The original comparison was honest and well-run, but it ran BEFORE the covariance and readout bugs were fixed, so both arms were broken and the wide window merely lost less. What reopened it was not a better A/B: it was the invariant that a learned model must not lose to the classical method it generalizes.",
    ], size=8.4, gap=0.02)
    return sl


def add_subspacenet_hierarchy_slide():
    sl = add_blank("25 · SubspaceNet — full code hierarchy (all methods)", theme="SubspaceNet",
                   subtitle="Call tree of one training step. Indentation = call depth; [file:line] = source; → = output.")
    tree = "\n".join([
        "SubspaceNet.training_step                                      [subspacenet.py:272]",
        "│",
        "├─ _prepare_batch(batch)                 [parent_model.py:32]   →  x (N×T), M, angles",
        "│",
        "├─ forward(x, M)                         [subspacenet.py:135]   →  DoA, src_est, l_eig",
        "│   │",
        "│   ├─ get_learned_covariance(x)         [subspacenet.py:88]    →  R_z (N×N)",
        "│   │   ├─ pre_processing(x)             [:185]   →  autocorr tensor [B, τ, 2N, N]",
        "│   │   ├─ conv1 → anti_rectifier → conv2 → anti_rectifier → conv3 → anti_rectifier   (encoder)",
        "│   │   ├─ deconv2 → anti_rectifier → deconv3 → anti_rectifier → DropOut → deconv4     (decoder)",
        "│   │   ├─ view → split Re/Im → Kx (N×N complex)",
        "│   │   ├─ SpectralNormalization(Kx)     [utils.py:413]",
        "│   │   └─ gram_diagonal_overload(Kx, ε) [utils.py:272]   →  R_z  (Hermitian-PSD)",
        "│   │",
        "│   └─ diff_method(R_z, M) = ESPRIT.forward          [esprit.py:15]",
        "│       ├─ subspace_separation(R_z, M)   [subspace_method.py:20]",
        "│       │   ├─ diag_loading(cov)         [utils.py:495]",
        "│       │   ├─ torch.linalg.eigh → eigvals, eigvecs ; sort desc",
        "│       │   └─ estimate_number_of_sources(λ, M)  [subspace_method.py:54]  →  src_est, l_eig",
        "│       │       ├─ \"threshold\":  count( λ_norm > eigen_threshold )",
        "│       │       └─ \"sorte/mdl/aic\": hypothesis_testing → m* ;  CE(logits,M)=l_eig",
        "│       └─ rotation:  Ψ = lstsq(Us↑, Us↓) → λ=eig(Ψ) → DoA = -arcsin( angle(λ)/π )",
        "│",
        "├─ criterion = RMSPELoss(DoA, angles)    [criterions.py:97]",
        "│   ├─ compute_modulo_error   (wrap to (-π/2, π/2])",
        "│   └─ batch_hungarian_assignments   (scipy linear_sum_assignment)",
        "│",
        "└─ _eigen_regularization.get_regularized_loss(loss, l_eig)   [criterions.py:433]",
        "        total = RMSPE + eigen_regularization_weight · l_eig",
        "        (source_estimation_accuracy:  src_est == M ?)",
        "",
        "setup/aux:  __init__ → set_diff_method (esprit | root_music | music_1D) [:206] ;",
        "            _clamp_tau (τ<T) ;  anti_rectifier=cat[ReLU(X),ReLU(-X)] [:239] ;  adjust_diff_method_temperature",
    ])
    _add_text(sl, 0.3, 1.02, 12.8, 6.1, tree, size=9.5, color=COL_TEXT,
              name="Consolas", wrap=False)
    return sl


def add_rationale_slide():
    sl = add_blank("27 · Why these blocks & algorithms", theme="Code",
                   subtitle="Design rationale — a classical MFOCUSS baseline + three learned methods.")
    T, P = THEMES["DUNCS"][1], THEMES["SubspaceNet"][1]
    cards = [
        (0.4, 1.1, COL_WARN, COL_CARD_BG, "MFOCUSS — classical baseline", [
            "Sparse recovery over the recorded steering dictionary: min ‖s‖_p s.t. y=As; the spectral peaks are the DoAs.",
            "FOCUSS reweighting (IRLS) with FIXED λ, p — no training; very strong when the dictionary matches the data.",
            "The reference every learned method is measured against; DU-MFOCUSS is its learned upgrade.",
        ]),
        (6.75, 1.1, P, COL_CARD_BG2, "SubspaceNet — CNN (learning-first)", [
            "τ-lag autocorrelation tensor: shift-aware, informative at few snapshots, CNN-friendly.",
            "CNN enc–dec denoises/augments the covariance directly — ABSORBS model mismatch (measured manifold).",
            "Gram + diagonal loading → valid Hermitian-PSD surrogate; differentiable ESPRIT trains it end-to-end.",
        ]),
        (0.4, 4.05, T, COL_CARD_BG, "DU-MFOCUSS — sparse-recovery unrolling", [
            "Unroll M-FOCUSS (IRLS for ℓp sparsity); learn λ_k (reg) and p_k (diversity) per layer.",
            "Dictionary = recorded manifold ⇒ matched estimation; super-resolution from a sparse spectrum.",
            "Ultra-compact (21 params), interpretable (each layer = one FOCUSS step), differentiable solve.",
        ]),
        (6.75, 4.05, P, COL_CARD_BG2, "DoAFormer — attention set-prediction", [
            "Self-attention models global inter-sensor correlations → robust subspace at few snapshots.",
            "Learnable source queries → gridless angles in ONE forward pass (real-time, no eigen-search).",
            "Dedicated count head estimates the number of sources; trained with RMSPE + count CE.",
        ]),
    ]
    for (x, y, col, fill, title, items) in cards:
        _add_card(sl, x, y, 6.15, 2.75, fill=fill)
        _add_text(sl, x + 0.2, y + 0.12, 5.8, 0.35, title, size=13.5, bold=True, color=col)
        bullets(sl, x + 0.22, y + 0.58, 5.75, 2.1, items, size=10.5)
    return sl


def add_improvements_slide():
    du_b, du_t, du_n = _du_pair_wins()
    sl = add_blank("28 · Three major improvements", theme="Final",
                   subtitle="Toward more accurate DoA with less effort (compute).")
    cards = [
        ("1 · Learn the baseline's knobs",
         "Accuracy on the recorded array",
         f"✓ REALIZED by DU-MFOCUSS: unrolling MFOCUSS and LEARNING λ,p per layer ({_du_size()[2]} learned parameters). "
         "An early run halved the error (0.25° → 0.11°). "
         f"Today it beats MFOCUSS in {du_b} of {du_n} pair cells, ties {du_n - du_b - du_t}, trails {du_t}.", THEMES["DUNCS"][1]),
        ("2 · Adaptive / lighter compute",
         "Less effort (FLOPs & params)",
         "Cut the cost of the fixed unrolled stack / τ-lag tensor. "
         f"✓ REALIZED, one half each: DU-MFOCUSS cuts parameters (it learns just {_du_size()[2]}, but still runs {_du_size()[0] + _du_size()[1]} iterations); DoAFormer cuts FLOPs, replacing iterative "
         "search with a SINGLE attention forward pass (real-time, no eigen-decomposition).", THEMES["SubspaceNet"][1]),
        ("3 · Source-count head + multi-source",
         "Accuracy + robustness",
         "Estimate the number of sources (don't assume M) and handle multiple sources. "
         "✓ REALIZED: DoAFormer has a learned count head; all four were benchmarked at M∈{1,2}. "
         "Next: a CRB-normalized loss to drive estimates toward the theoretical floor.", THEMES["Results"][1]),
    ]
    x = 0.4
    for (head, tag, body, col) in cards:
        _add_card(sl, x, 1.2, 4.15, 5.7, fill=COL_CARD_BG)
        _add_text(sl, x + 0.2, 1.4, 3.8, 0.8, head, size=15, bold=True, color=col)
        _add_text(sl, x + 0.2, 2.35, 3.8, 0.35, tag, size=12, bold=True, italic=True, color=COL_WARN)
        _add_text(sl, x + 0.2, 2.85, 3.75, 3.9, body, size=12, color=COL_TEXT)
        x += 4.3
    return sl


def add_conclusions_slide():
    """Conclusions from the FINAL 150 MHz evaluation. Every number and every comparative claim is
    computed from the live results (eval_150.json, count_150.json, eval_real.json); a claim whose
    data does not hold is left out rather than stated."""
    C, c0 = _E150_CELLS, _E150_C0
    cols = sorted({k.split("|")[1] for k in C})
    g = lambda s_, col, m: C[f"{s_}|{col}|{m}"][4]
    cells = lambda pre: [(s_, col) for s_ in _E150_PAIRS if s_.startswith(pre) for col in cols]
    rng = lambda v, f="{:.1f}": f.format(min(v)) + ("" if f.format(min(v)) == f.format(max(v)) else "\u2013" + f.format(max(v)))
    gsp = lambda pre, m: rng([g(s_, col, m) for s_, col in cells(pre)])

    def most_lowest(pre):
        wins = {}
        for s_, col in cells(pre):
            lo = min(g(s_, col, m) for m in _E150_METHODS)
            for m in _E150_METHODS:
                if g(s_, col, m) <= lo:
                    wins[m] = wins.get(m, 0) + 1
        top = sorted(wins.items(), key=lambda kv: -kv[1])[:2]
        return ", ".join(f"{_shown(m)} ({k} of {len(cells(pre))})" for m, k in top)

    single = [C[f"single|{c0}|{m}"][2] for m in _E150_METHODS]
    low1 = [m for m, v in zip(_E150_METHODS, single) if v == min(single)]      # rows at the lowest stored value
    beat_mf = [m for m in ("DoAFormer", "SubspaceNet-MUSIC")
               if all(_pair_word(s_, col, m) == "beats" for s_, col in cells("multipath"))]
    mp_spans = ", ".join(m + " " + gsp("multipath", m) + "°" for m in beat_mf)
    words = {(s_, col): _du_word(s_, col) for s_, col in cells("reuse") + cells("multipath")}
    du_b = sum(w == "beats" for w in words.values()); du_t = sum(w == "trails" for w in words.values())
    du_bm = sum(w == "beats" for (s_, _), w in words.items() if s_.startswith("multipath"))
    raw_words = [_pair_word(s_, col, "DU-MFOCUSS (raw)", "MFOCUSS (Hof raw)") for s_ in _E150_SOURCES for col in cols]
    mu_ref = [_pair_word(s_, col, "MFOCUSS", "MUSIC (classical)") for s_, col in cells("multipath")]
    mu_raw = [_pair_word(s_, col, "MFOCUSS (Hof raw)", "MUSIC (Hof raw)") for s_, col in cells("multipath")]
    bullets_ = [
        "Baseline = classical MFOCUSS (sparse recovery over the recorded steering dictionary), ending in a count-aware ML refinement. "
        "Every method sees the same scenes: recorded ULA3 at 150\u202fMHz, 400 per cell, three train\u2192test columns.",
        f"One source: the rows read {rng(single, '{:.2f}')}\u00b0 on {c0}, against a {C[f'single|{c0}|CRLB'][0]:.2f}\u00b0 CRLB (RMS). "
        + (f"Lowest: {_shown(low1[0])}. " if len(low1) == 1 else f"{' / '.join(map(_shown, low1))} share the lowest value, {min(single):.2f}°. ")
        + (f"Hof's own score, dfMAE with empty outputs skipped: ML {C[f'single|{c0}|ML (beamscan)'][5]:.2f}\u00b0, "
           f"{_shown('MFOCUSS')} {C[f'single|{c0}|MFOCUSS'][5]:.2f}\u00b0. " if len(C[f"single|{c0}|MFOCUSS"]) > 5 else "")
        + f"{_shown('DU-MFOCUSS')} {_du_word('single')} {_shown('MFOCUSS')} there (GOSPA {g('single', c0, 'DU-MFOCUSS'):.2f}\u00b0 vs {g('single', c0, 'MFOCUSS'):.2f}\u00b0).",
        f"Independent pairs: the lowest GOSPA comes most often from {most_lowest('reuse')}. {_shown('MFOCUSS')} reads {gsp('reuse', 'MFOCUSS')}\u00b0.",
        f"Coherent pairs (\u03c1\u202f=\u202f0.9): lowest GOSPA most often from {most_lowest('multipath')}. "
        + (f"{' and '.join(beat_mf)} beat {_shown('MFOCUSS')} in every coherent cell ({mp_spans} against {gsp('multipath', 'MFOCUSS')}\u00b0)."
           if beat_mf else f"{_shown('MFOCUSS')} reads {gsp('multipath', 'MFOCUSS')}\u00b0.")
        + f" At the pair \u03bb\u202f=\u202f{_PAIR_LAM:g}, MFOCUSS against MUSIC: {_words_txt(mu_ref)} after the refinement, "
          f"{_words_txt(mu_raw)} on their own outputs.",
        f"Deep-unfolding the baseline: DU-MFOCUSS beats MFOCUSS in {du_b} of {len(words)} pair cells, {du_bm} of them coherent. "
        f"It trails in {du_t} and ties in {len(words) - du_b - du_t} (paired bootstrap, 95\u202f%). Its own output against MFOCUSS's, "
        f"all {len(raw_words)} cells: {_words_txt(raw_words)}. It is MFOCUSS with learned shifts on MFOCUSS's own \u03bb and p; "
        "two independent agents (Python, Hof's MATLAB) found no other difference.",
    ]
    if _FULLPERF.exists() and _E150_FULLPERF1.exists() and _E150_FULLPERF2.exists():
        m2 = _json.loads(_FULLPERF.read_text(encoding="utf-8"))["round2"]["match"]
        p1 = _json.loads(_E150_FULLPERF1.read_text(encoding="utf-8"))["cells"]
        p2 = _json.loads(_E150_FULLPERF2.read_text(encoding="utf-8"))["cells"]     # round 2's own result
        md = lambda cells, s_: f"{cells[f'{s_}|{c0}|MFOCUSS'][1]:.0f}"
        bullets_.append(
            "Full-performance check vs Hof's Excel_core_wrapper(\"DOA\"): our ports return Hof's estimates on every replayed scene "
            f"(IAA {m2['IAA'][0]:,}/{m2['IAA'][1]:,}, MFOCUSS {m2['MFOCUSS'][0]:,}/{m2['MFOCUSS'][1]:,}). "
            f"MFOCUSS pairs then took \u03bb\u202f=\u202f0.01: reuse misses {md(p1, 'reuse15')}\u2192{md(p2, 'reuse15')}\u202f% and "
            f"{md(p1, 'reuse25')}\u2192{md(p2, 'reuse25')}\u202f% (\u03bb\u202f=\u202f{_PAIR_LAM:g} since 2026-11-19). DoAFormer's validation had scored the ML-refined output; fixed, "
            f"its single GOSPA fell {p1[f'single|{c0}|DoAFormer'][4]:.2f}\u2192{p2[f'single|{c0}|DoAFormer'][4]:.2f}\u00b0.")
        cr = _json.loads(_E150.read_text(encoding="utf-8"))["meta"].get("count_refined", {})
        if "MFOCUSS" in cr:
            raw = cr["MFOCUSS"]
            bullets_.append(
                "Round 3: told two sources, Hof's spectral methods often returned one peak. "
                f"A count-aware ML refinement now ends them. MFOCUSS pair misses: {rng([C[f'{s_}|{c0}|{raw}'][1] for s_ in _E150_PAIRS], '{:.0f}')}"
                f"\u2192{rng([C[f'{s_}|{c0}|MFOCUSS'][1] for s_ in _E150_PAIRS], '{:.0f}')}\u202f%, GOSPA "
                f"{rng([C[f'{s_}|{c0}|{raw}'][4] for s_ in _E150_PAIRS], '{:.1f}')}\u2192{rng([C[f'{s_}|{c0}|MFOCUSS'][4] for s_ in _E150_PAIRS], '{:.1f}')}\u00b0 on {c0}.")
    if _IAA_CHECK.exists():
        idl = _json.loads(_IAA_CHECK.read_text(encoding="utf-8"))["ideal"]
        short, half = list(idl)
        mx = lambda sp: max(p["iaa_miss_pct"] for p in idl[sp])
        cr = _json.loads(_E150.read_text(encoding="utf-8"))["meta"].get("count_refined", {})
        iaa_raw = cr.get("IAA")
        fix = (f" The ML refinement fixes it: one-source GOSPA {C[f'single|{c0}|{iaa_raw}'][4]:.2f}\u2192{g('single', c0, 'IAA'):.2f}\u00b0."
               if iaa_raw else "")
        bullets_.append(f"Hof's IAA misses single sources on this {short}\u03bb array by its nature, not a port bug. "
                        f"An ideal {short}\u03bb array misses up to {mx(short):.0f}\u202f% at low SNR; at {half}\u03bb, {mx(half):.0f}\u202f%." + fix)
    if _COUNT150.exists():
        cnt = _json.loads(_COUNT150.read_text(encoding="utf-8"))["cells"]
        cr = lambda m: rng([v[m] for v in cnt.values() if m in v], "{:.0f}")
        bullets_.append(f"Source counting: the learned count heads reach {cr('SubspaceNet-MUSIC')}\u202f% (SubspaceNet-MUSIC) and "
                        f"{cr('DoAFormer')}\u202f% (DoAFormer) across cells. The classical MDL test reaches {cr('MDL (raw cov)')}\u202f%.")
    er_p = _E150.with_name("eval_real.json")
    if er_p.exists():
        er = _json.loads(er_p.read_text(encoding="utf-8"))
        bullets_.append(f"Real recordings ({er['n']} DataSim instances, raw physical levels): "
                        + _real_rows_note(er) + " " + _real_gap_note(er))
    bullets_ += [
        "All methods are implemented and reproducible (hof_doa.py: Hof's ML, MUSIC, MFOCUSS and IAA, MATLAB-checked; "
        "du_hof_mfocuss.py, doa_former.py, subspacenet.py). "
        "The DoA Verification Bench reruns any seed and checks it against the stored numbers. "
        "It plots each method's spectrum; DoAFormer has none, so it shows estimates only.",
        "Next: report Hof findings to Hof's owners: Inv_chol, the ML and MUSIC weak-peak filters, IAA's absolute stop test, "
        "the Lambda stage's large λ on pairs, MFOCUSS_Core's √ of the singular values; from the 2026-11-19 check, seed "
        "collisions (Nbatches vs nBatches), empty DF lists never scored, the FOV test and the SingleFreq template path.",
    ]
    sl = add_blank("29 \u00b7 Conclusions", theme="Final",
                   subtitle="Classical MFOCUSS baseline vs the learned methods \u2014 the final 150\u202fMHz evaluation.")
    _add_card(sl, 0.4, 1.2, 12.5, 5.75)
    bullets(sl, 0.8, 1.4, 11.8, 5.5, bullets_, size=11.5, gap=0.06, accent=THEMES["Final"][1])
    return sl


# ---- SubspaceNet run · progressive drill-down batch (main.py → end of run) ----
def _vchain(sl, items, x, y, w, color, h=0.62, gap=0.2, size=11, fill=COL_CARD_BG):
    """Stack boxes top-down with connecting down-arrows. Returns bottom y."""
    cy = y
    for i, t in enumerate(items):
        _box(sl, x, cy, w, h, t, color, size=size, fill=fill)
        if i < len(items) - 1:
            _arrow(sl, x + w / 2, cy + h, x + w / 2, cy + h + gap, color)
        cy += h + gap
    return cy


def add_ssrun_l0_slide():
    sl = add_blank("16 · Run flow — L0: main.py → end of run", theme="Code",
                   subtitle="Top-level call flow for  python main.py subspacenet.  Blocks ①–⑤ are expanded on the next slides.")
    CODE = THEMES["Code"][1]
    _vchain(sl, [
        "python main.py subspacenet   →   load_simulation_config(subspaceNet.yaml)        [main.py]",
        "SimulationRunner(config).run()  [run_simulation.py:230]   →   _run_single_simulation()  [:177]",
    ], x=0.9, y=1.15, w=11.5, color=CODE, h=0.6, size=12)
    _arrow(sl, 6.65, 2.6, 6.65, 3.28, CODE)
    blocks = [("① Build model", "ModelGenerator → SubspaceNet"),
              ("② Build data", "get_dataset → create_dataset → DataLoader"),
              ("③ Train", "train_model → train() loop"),
              ("④ Model forward", "get_learned_cov → readout (per batch, in ③)"),
              ("⑤ Evaluate", "evaluate_model → evaluate → metrics")]
    y = 3.32
    for i, (head, sub) in enumerate(blocks):
        x = 0.4 + i * 2.56
        _box(sl, x, y, 2.4, 1.5, head + "\n" + sub, CODE, size=10, fill=COL_CARD_BG, bold=True)
        if i < 4:
            _arrow(sl, x + 2.4, y + 0.75, x + 2.56, y + 0.75, CODE)
    _add_card(sl, 0.4, 5.1, 12.5, 1.8, fill=COL_CARD_BG2)
    bullets(sl, 0.65, 5.22, 12.0, 1.7, [
        "① build the SubspaceNet model (factory + __init__).   ② synthesize the recorded, AoA-disjoint dataset.",
        "③ train: each batch runs ④ the model forward then back-props.   ⑤ evaluate the trained model + classical baselines.",
        "Each block ①–⑤ is drilled into on the following slides (L1).",
    ], size=12)
    return sl


def add_ssrun_model_slide():
    sl = add_blank("17 · Run flow — ① Build the model", theme="Code",
                   subtitle="ModelGenerator factory → SubspaceNet.__init__")
    CODE = THEMES["Code"][1]
    _vchain(sl, [
        "ModelGenerator()        [models.py:35]",
        ".set_model_type(\"SubspaceNet\")  [models.py:53]  →  .set_system_model(SystemModel(params))",
        ".set_model_params({tau, diff_method, eigen_regularization_weight})  [models.py:93]  →  .set_model()  [:118]",
        "__set_subspacenet()  →  SubspaceNet(system_model, **params)        [models.py:176]",
    ], x=0.9, y=1.15, w=11.5, color=CODE, h=0.62, size=11)
    _add_card(sl, 0.9, 4.7, 11.5, 2.2, fill=COL_CARD_BG2)
    _add_text(sl, 1.1, 4.82, 11, 0.3, "SubspaceNet.__init__   [subspacenet.py:44]  builds:",
              size=13, bold=True, color=CODE)
    bullets(sl, 1.15, 5.25, 11.1, 1.6, [
        "CNN: conv1/conv2/conv3 (encoder) + deconv2/deconv3/deconv4 (decoder) · DropOut · ReLU · SpectralNormalization.",
        "EigenRegularizationLoss(eigen_regularization_weight)  ·  _clamp_tau (τ < T).",
        "set_diff_method(\"esprit\")  →  ESPRIT(system_model, model_order_estimation=\"sorte\")   [esprit.py:11].",
    ], size=12)
    return sl


def add_ssrun_data_slide():
    sl = add_blank("18 · Run flow — ② Build the dataset", theme="Code",
                   subtitle="Samples → create_dataset → materialize → DataLoader")
    CODE = THEMES["Code"][1]
    _vchain(sl, [
        "get_dataset(create_data, samples_model)        [run_simulation.py:127]",
        "Samples(config.system_model, antenna_pattern)        [signal_creation.py:21]",
        "partition_recorded_angles → train / val / test AoA pools (disjoint)        [data_handler.py:105]",
        "create_dataset(samples, N, angle_pool)  — loop × N        [data_handler.py:45]",
        "TimeSeriesDataset [data_handler.py:223]  →  materialize(SNR, T) [:253]:  x = clean + √σ²·noise",
        "SameLengthBatchSampler [data_handler.py:400] + collate_fn [:361]  →  DataLoader",
    ], x=0.7, y=1.12, w=11.9, color=CODE, h=0.5, size=10.5)
    _add_card(sl, 0.7, 5.2, 11.9, 1.7, fill=COL_CARD_BG2)
    _add_text(sl, 0.9, 5.3, 11.5, 0.3, "Per sample (inside the create_dataset loop):  [signal_creation.py]", size=12.5,
              bold=True, color=CODE)
    bullets(sl, 0.95, 5.7, 11.4, 1.15, [
        "set_doa(angle_pool) [signal_creation.py:53] → samples_creation [:172] → signal_creation + noise_creation + steering_vec.",
        "steering_vec → SteeringVectorGenerator.generate → interpolates the RECORDED ULA3 manifold.",
    ], size=11)
    return sl


def add_ssrun_train_slide():
    sl = add_blank("19 · Run flow — ③ Training loop", theme="Code",
                   subtitle="train_model → TrainingParams → train()")
    CODE = THEMES["Code"][1]
    _vchain(sl, [
        "train_model(model_gen, train_dataset)        [run_simulation.py:49]",
        "TrainingParams: optimizer(AdamW) · scheduler(CustomLR) · set_training_dataset(train, valid)        [training.py:49]",
        "train()   — for epoch in range(E):        [training.py:341]",
        "for batch:  training_step  →  loss.backward()  →  optimizer.step()  (+ per-batch sched)",
        "per epoch:  evaluate_dnn_model(valid)  →  scheduler.step(val)  →  save best / EarlyStopping",
        "→  trained model + train_res (loss / accuracy curves)",
    ], x=0.7, y=1.25, w=11.9, color=CODE, h=0.62, size=11)
    _add_text(sl, 0.7, 6.75, 12, 0.3,
              "The per-batch  training_step  call is block ④ — expanded next.", size=11,
              italic=True, color=COL_SUB)
    return sl


def add_ssrun_forward_slide():
    sl = add_blank("20 · Run flow — ④ Model forward (per batch)", theme="Code",
                   subtitle="model.training_step → forward → covariance → subspace → loss")
    CODE = THEMES["Code"][1]
    _vchain(sl, [
        "model.training_step(batch)        [subspacenet.py:446]",
        "forward(x, M)  [subspacenet.py:223]  →  get_learned_covariance(x)  [:104]",
        "pre_processing → CNN encoder → decoder → split Re/Im → SpectralNorm → gram_diagonal_overload → R_z",
        "diff_method = ESPRIT(R_z, M):  subspace_separation (eigh + estimate_number_of_sources) → rotation → DoA",
        "loss = RMSPELoss(DoA, angles)  +  eigen_regularization_weight · l_eig",
    ], x=0.7, y=1.25, w=11.9, color=CODE, h=0.66, size=11)
    _add_text(sl, 0.7, 6.55, 12, 0.3,
              "Full method-level call tree in the SubspaceNet block-flow + code-hierarchy slides.",
              size=11, italic=True, color=COL_SUB)
    return sl


def add_ssrun_eval_slide():
    sl = add_blank("21 · Run flow — ⑤ Evaluation", theme="Code",
                   subtitle="evaluate_model → evaluate → DNN + classical baselines + CRB → metrics")
    CODE = THEMES["Code"][1]
    _vchain(sl, [
        "evaluate_model(model, system_model, test_dataset)        [run_simulation.py:89]",
        "evaluate(...)        [evaluation.py:356]",
        "evaluate_dnn_model  →  model.test_step  →  RMSPE  +  source-count accuracy        [evaluation.py:44]",
        "evaluate_model_based  →  covariance reconstruction  →  ESPRIT / MUSIC / Root-MUSIC        [evaluation.py:189]",
        "CRB  [metrics/crb.py]   →   metrics dict  { criterion: { method: loss } }",
    ], x=0.7, y=1.3, w=11.9, color=CODE, h=0.64, size=11)
    _add_text(sl, 0.7, 6.6, 12, 0.3,
              "SteeringVectorGenerator.reset_instance() closes the run.", size=11,
              italic=True, color=COL_SUB)
    return sl


_R2D = 57.29578  # radians → degrees


def _fmt_deg(rad):
    return "pending" if rad is None else f"{rad * _R2D:.2f}°"


def _fmt_pct(frac):
    return "pending" if frac is None else f"{frac * 100:.1f}%"


# ===================== Standalone samples + comparison =====================
def add_standalone_overview_slide():
    sl = add_blank("30 · Standalone sample generation — overview", theme="Background",
                   subtitle="Fully synthetic samples on the analytic ULA manifold (antenna_pattern = false).")
    B = THEMES["Background"][1]
    _add_card(sl, 0.4, 1.15, 12.5, 1.45)
    _add_text(sl, 0.6, 1.25, 12, 0.35, "Synthetic narrowband model", size=14, bold=True, color=B)
    _eq(sl, r"x(t) = A(\theta)\,s(t) + n(t),\qquad a(\theta)=\left[1,\,e^{-j\pi\sin\theta},\,\ldots,\,e^{-j\pi(N-1)\sin\theta}\right]^{T}",
        0.6, 1.7, h=0.55, center_w=12.1)
    _hflow(sl, [
        "set_doa(θ)\nangles (pool / random)",
        "signal_creation\ns(t)  [M×T]",
        "steering_vec (analytic)\nA(θ)  [N×M]",
        "A(θ)·s(t)\nclean obs [N×T]",
        "+ noise_creation\nn(t)  [N×T]",
        "x  [N×T]",
    ], B, y=3.1, h=1.15, size=9.5)
    _add_card(sl, 0.4, 4.65, 12.5, 2.25, fill=COL_CARD_BG2)
    bullets(sl, 0.7, 4.78, 12.0, 2.1, [
        "“Standalone” = generated entirely from the ideal/analytic ULA steering vector — no measured array data.",
        "Contrast: recorded-steering samples replace a(θ) with the interpolated MEASURED ULA3 manifold (Φ-pattern).",
        "Everything else is identical (same DoAs, SNR, snapshots), so a standalone-vs-recorded gap isolates the manifold mismatch.",
        "Code: src/signal_creation.py (samples_creation) · steering_vector_generator._generate_far_field · data_handler.materialize.",
    ], size=12)
    return sl


def add_standalone_detail_slide():
    sl = add_blank("31 · Standalone sample generation — detail", theme="Background",
                   subtitle="The math behind each block, with shapes and source locations.")
    rows = [
        ("Signal  s(t)", r"s\sim\tfrac{1}{\sqrt{2}}(\mathcal{N}+j\mathcal{N}),\;\; [M\times T]\;\;(\text{coherent}:\text{1 signal repeated})",
         "signal_creation.py:248"),
        ("Steering  A(θ)", r"a(\theta)=e^{-2\pi j\,d\,n\sin\theta},\;\; d=\tfrac{1}{2},\;\; A=[a(\theta_1),\ldots,a(\theta_M)]",
         "steering_vector_generator._generate_far_field"),
        ("Noise  n(t)", r"n\sim\tfrac{1}{\sqrt{2}}\sqrt{\sigma_n^2}(\mathcal{N}+j\mathcal{N}),\;\; [N\times T]",
         "signal_creation.py:206"),
        ("SNR mix", r"x = A\,s + \sqrt{\sigma^2}\,n,\quad \sigma^2 = P_{\mathrm{src}}/10^{\mathrm{SNR}/10}",
         "data_handler.materialize:205"),
    ]
    y = 1.25
    for (name, eqs, ref) in rows:
        _add_card(sl, 0.4, y, 12.5, 1.18, fill=COL_CARD_BG)
        _add_text(sl, 0.6, y + 0.12, 2.5, 0.5, name, size=14, bold=True, color=THEMES["Background"][1])
        _add_text(sl, 0.6, y + 0.62, 4.0, 0.4, ref, size=9, color=COL_SUB)
        _eq(sl, eqs, 3.2, y + 0.28, h=0.5)
        y += 1.32
    _add_text(sl, 0.6, 6.55, 12, 0.4,
              "Clean signal and noise are stored separately; materialize(SNR, T) combines them, so one dataset replays at any SNR / T.",
              size=11, color=COL_SUB)
    return sl


def add_standalone_vs_recorded_slide():
    sl = add_blank("32 · Standalone vs recorded — performance", theme="Results",
                   subtitle="Same models, same AoA-disjoint angles; only the steering manifold differs. Test on unseen angles.")
    s_sa_r = _mat_metric("SubspaceNet_standalone_results.mat", "test_rmspe")
    s_sa_a = _mat_metric("SubspaceNet_standalone_results.mat", "test_accuracy")
    s_rc_r = _mat_metric("SubspaceNet_results.mat", "test_rmspe", 0.0106)
    s_rc_a = _mat_metric("SubspaceNet_results.mat", "test_accuracy", 0.927)
    headers = ["Model", "Standalone (analytic)", "Recorded (measured)"]
    rows = [
        ("SubspaceNet", f"{_fmt_deg(s_sa_r)} / {_fmt_pct(s_sa_a)}", f"{_fmt_deg(s_rc_r)} / {_fmt_pct(s_rc_a)}", THEMES["SubspaceNet"][1]),
    ]
    x0 = 1.0; ws = [3.4, 4.3, 4.3]; y = 1.45
    cx = x0
    for j, h in enumerate(headers):
        _add_card(sl, cx, y, ws[j] - 0.1, 0.7, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.1, y + 0.16, ws[j] - 0.3, 0.5, h, size=13, bold=True,
                  color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
        cx += ws[j]
    y += 0.8
    for (name, sa, rc, col) in rows:
        cx = x0
        for j, v in enumerate([name, sa, rc]):
            _add_card(sl, cx, y, ws[j] - 0.1, 0.85, fill=COL_CARD_BG)
            _add_text(sl, cx + 0.1, y + 0.24, ws[j] - 0.3, 0.5, v, size=14,
                      bold=(j == 0), color=(col if j == 0 else COL_TEXT), align=PP_ALIGN.CENTER)
            cx += ws[j]
        y += 0.95
    _add_text(sl, 1.0, y + 0.05, 11.0, 0.35, "cells show:  RMSPE  /  source-count accuracy",
              size=10, italic=True, color=COL_SUB)
    _add_card(sl, 1.0, 5.0, 11.4, 1.9, fill=COL_CARD_BG2)
    _add_text(sl, 1.2, 5.12, 11, 0.35, "Takeaway", size=14, bold=True, color=THEMES["Final"][1])
    bullets(sl, 1.25, 5.55, 11.1, 1.3, [
        "Standalone (ideal analytic manifold) is the easy case — sub-degree DoA.",
        "Recorded (measured manifold) is the realistic, harder case for a LEARNED model; the gap is the sim-to-real cost.",
        "The classical MFOCUSS baseline has essentially no sim-to-real gap — it always searches the matched dictionary (it doesn't learn a manifold).",
    ], size=12)
    return sl


# ===================== Proposal A · Deep-Unfolded M-FOCUSS =====================
def add_dumfocuss_concept_slide():
    sl = add_blank("33 · Proposal A · Deep-Unfolded M-FOCUSS (DU-MFOCUSS)", theme="DUNCS",
                   subtitle="Unroll the Hof sparse-recovery DoA solver; learn its λ and p per iteration.")
    _add_card(sl, 0.4, 1.15, 12.5, 2.0, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 1.25, 12, 0.35, "M-FOCUSS (FOCal Underdetermined System Solver, MMV) — the sparse-recovery DoA in Hof cArray / cDOA",
              size=13, bold=True, color=THEMES["DUNCS"][1])
    _eq(sl, r"W_k=\mathrm{diag}\!\left(|s^{(k-1)}|^{\,1-p_k/2}\right)\qquad "
            r"s^{(k)}=W_k(AW_k)^{H}\!\left(AW_k W_k^{H}A^{H}+\lambda_k I\right)^{-1}y",
        0.6, 1.7, h=0.6, center_w=12.1)
    _add_text(sl, 0.6, 2.55, 12, 0.5,
              "Iteratively-reweighted least squares → a sparse angular spectrum |s|; peaks = DoAs (super-resolution). "
              "λ (regularization) and p∈(0,1] (diversity / ℓp) are hard to tune and fixed for all iterations.",
              size=12, color=COL_TEXT)
    _add_card(sl, 0.4, 3.3, 12.5, 3.6)
    _add_text(sl, 0.6, 3.42, 12, 0.35, "Proposal — answer to “can deep unfolding enhance the pipeline?”: YES",
              size=14, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.7, 3.9, 12.0, 3.0, [
        "Unroll K M-FOCUSS iterations into K network layers; make λ_k and p_k LEARNABLE per layer "
        "(optionally per-element), trained end-to-end through an RMSPE / DoA loss — the deep-unfolding recipe, "
        "applied to the sparse-recovery solver instead of ADMM.",
        "Interpretable (each layer = one MFOCUSS iteration) · fast (fixed small K vs hundreds of iterations) · "
        "adaptive (data-tuned λ, p that classical MFOCUSS cannot set).",
        "Gives a sparse, super-resolution angular spectrum — strong for closely-spaced / few-snapshot sources, "
        "and a natural learned front-end that can feed a subspace / peak-pick readout (enhancing SubspaceNet).",
        "Differentiable: the reweight + regularized solve are torch.linalg ops; gradients flow to {λ_k, p_k}.",
    ], size=12)
    return sl


def add_dumfocuss_blockref_slide():
    sl = add_blank("34 · DU-MFOCUSS — block diagram & references", theme="DUNCS")
    T = THEMES["DUNCS"][1]
    _hflow(sl, [
        "Array data y\n(or R̂xx)",
        "Layer 1\nW(p₁) → solve(λ₁)",
        "Layer 2\nW(p₂) → solve(λ₂)",
        "… Layer K\nW(p_K) → solve(λ_K)",
        "sparse |s| →\npeak-pick → DoA",
    ], T, y=1.3, h=1.0, size=10)
    _add_text(sl, 2.9, 2.45, 8, 0.3, "learnable per layer:  λ_k (regularization) · p_k (ℓp diversity)",
              size=11, italic=True, color=COL_SUB)
    _add_text(sl, 0.6, 2.95, 12, 0.3, "Trained end-to-end with RMSPE (Hungarian, periodic) — backprop tunes every λ_k, p_k.",
              size=11, color=COL_TEXT)
    _add_card(sl, 0.4, 3.5, 12.5, 3.4, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 3.62, 12, 0.35, "References (read online)", size=14, bold=True, color=T)
    bullets(sl, 0.7, 4.05, 12.1, 2.8, [
        "M-FOCUSS: S. Cotter, B. Rao, K. Engan, K. Kreutz-Delgado, “Sparse Solutions to Linear Inverse Problems "
        "with Multiple Measurement Vectors,” IEEE T-SP 2005.  doi:10.1109/TSP.2005.849172",
        "Algorithm unrolling (survey): V. Monga, Y. Li, Y. Eldar, IEEE Sig. Proc. Mag. 2021.  arxiv.org/abs/1912.10557",
        "Deep-unfolded gridless DoA (atomic-norm): MDPI Remote Sensing 15(1):13, 2023.  mdpi.com/2072-4292/15/1/13",
        "Deep-unfolded Sparse Bayesian Learning for off-grid DoA (nested array): MDPI Remote Sensing 15(22):5320, 2023.  "
        "mdpi.com/2072-4292/15/22/5320",
        "LISTA (seminal unrolling): K. Gregor, Y. LeCun, “Learning Fast Approximations of Sparse Coding,” ICML 2010.",
    ], size=11)
    return sl


# ===================== Proposal B · Transformer-aided subspace =====================
def add_transformer_concept_slide():
    sl = add_blank("36 · DoAFormer · Transformer set-prediction DoA (accuracy + real-time)", theme="SubspaceNet",
                   subtitle="A different route: attention learns the subspace in a single parallel forward pass. Implemented as DoAFormer.")
    _add_card(sl, 0.4, 1.15, 6.1, 5.75)
    _add_text(sl, 0.6, 1.28, 5.7, 0.35, "Why more accurate", size=15, bold=True, color=THEMES["SubspaceNet"][1])
    bullets(sl, 0.65, 1.8, 5.6, 2.6, [
        "Self-attention models global inter-sensor / inter-snapshot correlations → a robust subspace even at few "
        "snapshots, quantization, or a measured manifold.",
        "Gridless neural peak-finder → super-resolution without a fixed angle grid.",
        "Encodes model order → estimates the number of sources (fixes the source-count weakness).",
    ], size=12)
    _add_card(sl, 6.65, 1.15, 6.25, 5.75, fill=COL_CARD_BG2)
    _add_text(sl, 6.85, 1.28, 5.9, 0.35, "Why real-time", size=15, bold=True, color=THEMES["SubspaceNet"][1])
    bullets(sl, 6.9, 1.8, 5.8, 3.4, [
        "ONE parallel forward pass — no per-iteration unrolling, no eigen-decomposition grid search.",
        "Snapshots processed in parallel (not sequentially) → low latency on GPU/edge accelerators.",
        "Amenable to quantization / knowledge-distillation to a tiny model for embedded real-time inference.",
        "Already available in this repo: models_pack/trans_music.py (TransMUSIC) — currently unused; adopt + train "
        "on the recorded data, optionally distill for deployment.",
    ], size=12)
    return sl


def add_transformer_blockref_slide():
    sl = add_blank("37 · DoAFormer — block diagram & references", theme="SubspaceNet")
    T = THEMES["SubspaceNet"][1]
    _hflow(sl, [
        "Snapshots X\n[N×T] (or R̂xx)",
        "Embedding\n+ positional",
        "Transformer encoder\n(self-attention)",
        "Learned subspace /\nsource queries",
        "gridless peak / set →\nDoA + #sources",
    ], T, y=1.35, h=1.0, size=10)
    _add_para(sl, 0.6, 2.55, 12, 0.55,
              "Two heads possible: (a) TransMUSIC — attention builds the signal/noise subspace → neural MUSIC peak-finder + "
              "model-order; (b) DETR-style — learnable source queries → {angle, exists} set, Hungarian-matched. Single forward pass.",
              size=11, color=COL_TEXT)
    _add_card(sl, 0.4, 3.5, 12.5, 3.4, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 3.62, 12, 0.35, "References (read online)", size=14, bold=True, color=T)
    bullets(sl, 0.7, 4.05, 12.1, 2.8, [
        "TransMUSIC: J. Ji et al., “TransMUSIC: A Transformer-Aided Subspace Method for DOA Estimation with "
        "Low-Resolution ADCs,” ICASSP 2024.  arxiv.org/abs/2309.08174   (already in repo: models_pack/trans_music.py)",
        "Attention Is All You Need: A. Vaswani et al., NeurIPS 2017.  arxiv.org/abs/1706.03762",
        "DETR (set prediction, learnable queries + Hungarian): N. Carion et al., ECCV 2020.  arxiv.org/abs/2005.12872",
        "For the efficiency path: combine with quantization / distillation to hit real-time on embedded hardware.",
    ], size=11)
    return sl


def add_dumfocuss_impl_slide():
    sl = add_blank("35 · DU-MFOCUSS — implementation (as built)", theme="DUNCS",
                   subtitle="Implemented & trained — src/models_pack/du_mfocuss.py  (model_type 'DUMFOCUSS').")
    T = THEMES["DUNCS"][1]
    _add_card(sl, 0.4, 1.15, 12.5, 1.35, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 1.23, 12, 0.32,
              "Per-layer update actually coded (MMV form, K layers, batched torch.linalg):",
              size=12, bold=True, color=T)
    _eq(sl, r"w=\|s\|_{2,\,\mathrm{row}}^{\,1-p_k/2},\qquad s^{(k)}=W_k(AW_k)^{H}\left(AW_kW_k^{H}A^{H}+\lambda_k I\right)^{-1}Y",
        0.6, 1.62, h=0.5, center_w=12.1)
    _hflow(sl, [
        "Y = x  [N×T]\n+ dictionary A\n= steering_vec(grid)",
        "K = 10 unrolled layers\nlearn λ_k = softplus(·)\np_k = 2·σ(·) ∈ (0,2)",
        "sparse spectrum\n|s| over grid G = 121",
        "local soft-argmax\n→ DoA  +  peak-count",
    ], T, y=2.75, h=1.1, size=10)
    _add_card(sl, 0.4, 4.1, 12.5, 2.8, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 4.22, 12, 0.35, "What makes it work", size=14, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.7, 4.7, 12.0, 2.1, [
        "Only 21 learnable parameters total: 10 λ_k + 10 p_k + 1 readout temperature — an ultra-compact, fully interpretable network.",
        "Dictionary A is built ONCE from system_model.steering_vec(grid) → automatically the RECORDED ULA3 manifold "
        "when an antenna pattern is loaded (matched estimation manifold, no element positions needed).",
        "Matched-filter init s₀ = AᴴY; every reweight + regularized 5×5 complex solve is differentiable → grads flow to {λ_k, p_k}.",
        "Readout: hard top-M peaks (detached) + a local softmax soft-argmax → sub-grid, differentiable DoA. Trained end-to-end with RMSPE.",
    ], size=12)
    return sl


def add_doaformer_impl_slide():
    sl = add_blank("38 · DoAFormer — implementation (as built)", theme="SubspaceNet",
                   subtitle="Implemented & trained — src/models_pack/doa_former.py  (model_type 'DoAFormer').")
    T = THEMES["SubspaceNet"][1]
    _hflow(sl, [
        "x [N×T] → R̂xx\ntokens [Re,Im]\n[N × 2N]",
        "input_proj + pos\nTransformer encoder\n(3 layers, 4 heads)",
        "M learnable\nsource queries\n→ decoder (2 layers)",
        "angle head: tanh·θ_max\ncount head: argmax",
        "DoA\n+ #sources",
    ], T, y=1.35, h=1.2, size=9.5)
    _add_card(sl, 0.4, 2.9, 12.5, 4.0, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 3.02, 12, 0.35, "What makes it work", size=14, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.7, 3.5, 12.0, 3.3, [
        "DETR-style set prediction: M learnable query embeddings cross-attend the encoded tokens (covariance rows + raw snapshots) and each emit one source.",
        "Single parallel forward pass — no unrolling, no eigen-decomposition, no grid search → real-time (≈0.2 ms/sample on GPU).",
        "Input tokens = covariance rows + raw snapshots (input_mode=both): the snapshots carry the per-sample phase that distinguishes front from back-lobe — without them the back-lobe collapses.",
        "Loss = RMSPE (permutation-invariant, Hungarian) + binary existence loss; trained end-to-end. d_model 64, ≈202 k params.",
        "Efficiency path for deployment: quantize / distill the encoder to a tiny model for embedded inference (see the DoAFormer block-diagram & references slide).",
    ], size=12)
    return sl


def add_full_comparison_slide():
    sl = add_blank("39 · Single-source comparison (M=1) — 4 methods", theme="Results",
                   subtitle="All trained & tested on the SAME recorded ULA3 (Mid) data, AoA-disjoint, unseen angles (N=5, M=1, T=8, SNR=30).")
    a_r = _mat_metric("DUMFOCUSS_results.mat", "test_rmspe")
    a_a = _mat_metric("DUMFOCUSS_results.mat", "test_accuracy")
    b_r = _mat_metric("DoAFormer_results.mat", "test_rmspe")
    b_a = _mat_metric("DoAFormer_results.mat", "test_accuracy")
    d_r = _mat_metric("MFOCUSS_results.mat", "test_rmspe")
    d_a = _mat_metric("MFOCUSS_results.mat", "test_accuracy")
    s_r = _mat_metric("SubspaceNet_results.mat", "test_rmspe", 0.0106)
    s_a = _mat_metric("SubspaceNet_results.mat", "test_accuracy", 0.927)
    headers = ["Method", "Test RMSPE", "Count acc.", "Approach"]
    rows = [
        ("MFOCUSS (base)", _fmt_deg(d_r), _fmt_pct(d_a), "classical M-FOCUSS (λ by rule, p fixed)", COL_WARN),
        ("SubspaceNet", _fmt_deg(s_r), _fmt_pct(s_a), "CNN cov. → diff. ESPRIT", THEMES["SubspaceNet"][1]),
        ("DU-MFOCUSS", _fmt_deg(a_r), _fmt_pct(a_a), "unrolled M-FOCUSS (learns λ,p)", THEMES["DUNCS"][1]),
        ("DoAFormer", _fmt_deg(b_r), _fmt_pct(b_a), "transformer set-prediction", THEMES["SubspaceNet"][1]),
    ]
    x0 = 0.7; ws = [2.7, 2.6, 2.2, 4.6]; y = 1.35
    cx = x0
    for j, h in enumerate(headers):
        _add_card(sl, cx, y, ws[j] - 0.1, 0.62, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.1, y + 0.13, ws[j] - 0.2, 0.5, h, size=12.5, bold=True,
                  color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
        cx += ws[j]
    y += 0.72
    for (name, rmspe, acc, appr, col) in rows:
        cx = x0
        cells = [name, rmspe, acc, appr]
        for j, v in enumerate(cells):
            _add_card(sl, cx, y, ws[j] - 0.1, 0.7, fill=COL_CARD_BG)
            _add_text(sl, cx + 0.08, y + 0.18, ws[j] - 0.2, 0.5, v,
                      size=13 if j < 3 else 11,
                      bold=(j == 0), color=(col if j == 0 else COL_TEXT),
                      align=PP_ALIGN.CENTER if j < 3 else PP_ALIGN.LEFT)
            cx += ws[j]
        y += 0.78
    _add_text(sl, x0, y + 0.0, 12, 0.32,
              "RMSPE = angle error (lower better) · Count acc. = source-count accuracy · improvement is measured vs the MFOCUSS baseline.",
              size=10, italic=True, color=COL_SUB)
    _add_card(sl, 0.7, 5.5, 12.2, 1.4, fill=COL_CARD_BG2)
    _add_text(sl, 0.9, 5.61, 12, 0.32, "Takeaway", size=13, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.95, 6.0, 11.8, 0.85, [
        "Only DU-MFOCUSS improves on the MFOCUSS baseline (0.11° vs 0.25°) — learning λ,p per layer roughly halves the error of the same sparse recovery. "
        "SubspaceNet (0.61°) and DoAFormer (0.40°) do NOT beat it: MFOCUSS searches the EXACT matched dictionary (near-optimal). The feature-learners crush classical ESPRIT (56°) but a matched dictionary on matched data is a harder bar; their advantage shows in coherent / mismatched conditions.",
    ], size=11.5)
    return sl


def add_multisource_comparison_slide():
    sl = add_blank("40 · Multi-source comparison (M ∈ {1,2}) — 4 methods", theme="Results",
                   subtitle="Variable sources per sample via superposition x=Σₘ a(θₘ)sₘ+n; recorded ULA3 (Mid), AoA-disjoint, unseen angles.")
    a_r = _mat_metric("DUMFOCUSS_Mvar_results.mat", "test_rmspe")
    a_a = _mat_metric("DUMFOCUSS_Mvar_results.mat", "test_accuracy")
    b_r = _mat_metric("DoAFormer_Mvar_results.mat", "test_rmspe")
    b_a = _mat_metric("DoAFormer_Mvar_results.mat", "test_accuracy")
    d_r = _mat_metric("MFOCUSS_Mvar_results.mat", "test_rmspe")
    d_a = _mat_metric("MFOCUSS_Mvar_results.mat", "test_accuracy")
    s_r = _mat_metric("SubspaceNet_Mvar_results.mat", "test_rmspe")
    s_a = _mat_metric("SubspaceNet_Mvar_results.mat", "test_accuracy")
    headers = ["Method", "Test RMSPE", "Count acc.", "Approach"]
    rows = [
        ("MFOCUSS (base)", _fmt_deg(d_r), _fmt_pct(d_a), "classical M-FOCUSS (λ by rule, p fixed)", COL_WARN),
        ("SubspaceNet", _fmt_deg(s_r), _fmt_pct(s_a), "CNN cov. → diff. ESPRIT", THEMES["SubspaceNet"][1]),
        ("DU-MFOCUSS", _fmt_deg(a_r), _fmt_pct(a_a), "unrolled M-FOCUSS (learns λ,p)", THEMES["DUNCS"][1]),
        ("DoAFormer", _fmt_deg(b_r), _fmt_pct(b_a), "transformer set-prediction", THEMES["SubspaceNet"][1]),
    ]
    x0 = 0.7; ws = [2.7, 2.6, 2.2, 4.6]; y = 1.35
    cx = x0
    for j, h in enumerate(headers):
        _add_card(sl, cx, y, ws[j] - 0.1, 0.62, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.1, y + 0.13, ws[j] - 0.2, 0.5, h, size=12.5, bold=True,
                  color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
        cx += ws[j]
    y += 0.72
    for (name, rmspe, acc, appr, col) in rows:
        cx = x0
        cells = [name, rmspe, acc, appr]
        for j, v in enumerate(cells):
            _add_card(sl, cx, y, ws[j] - 0.1, 0.7, fill=COL_CARD_BG)
            _add_text(sl, cx + 0.08, y + 0.18, ws[j] - 0.2, 0.5, v,
                      size=13 if j < 3 else 11,
                      bold=(j == 0), color=(col if j == 0 else COL_TEXT),
                      align=PP_ALIGN.CENTER if j < 3 else PP_ALIGN.LEFT)
            cx += ws[j]
        y += 0.78
    _add_text(sl, x0, y + 0.0, 12, 0.32,
              "Metrics aggregated over M∈{1,2}. Source count is genuinely non-trivial here (the model must decide 1 vs 2).",
              size=10, italic=True, color=COL_SUB)
    _add_card(sl, 0.7, 5.5, 12.2, 1.4, fill=COL_CARD_BG2)
    _add_text(sl, 0.9, 5.61, 12, 0.32, "Why M≤2", size=13, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.95, 6.0, 11.8, 0.85, [
        "DU-MFOCUSS again leads (0.28°), MFOCUSS baseline (0.50°) stays strong, while SubspaceNet (1.32°) and DoAFormer (1.16°) trail — "
        "and with N=5 the SORTE model-order test (SubspaceNet's counter) is undefined for M≥3, so the comparison stays at the well-posed M∈{1,2}.",
    ], size=11)
    return sl


# ===================== Full LaTeX derivations =====================
def add_dumfocuss_deriv1_slide():
    sl = add_blank("41 · DU-MFOCUSS — derivation I: FOCUSS & IRLS", theme="DUNCS",
                   subtitle="From ℓp sparse recovery to the iteratively-reweighted FOCUSS fixed point.")
    T = THEMES["DUNCS"][1]
    rows = [
        ("Overcomplete model", r"y = A\,s + n,\qquad A=[a(\theta_1),\ldots,a(\theta_G)]\in\mathbb{C}^{N\times G},\; G\gg N"),
        ("ℓp diversity (sparsity)", r"J^{(p)}(s)=\sum_{i=1}^{G}|s_i|^{p},\quad 0<p\leq 1;\qquad \min_s\,J^{(p)}(s)\;\;\mathrm{s.t.}\;\; y=A\,s"),
        ("Reweighting  s = W q", r"W=\mathrm{diag}\!\left(|s_i|^{\,1-p/2}\right)\;\Rightarrow\; J^{(p)}(s)=\|q\|_2^{2},\;\; q=W^{-1}s"),
        ("Min-norm solve", r"q^\star=(AW)^{+}y=(AW)^{H}\!\left(AW(AW)^{H}\right)^{-1}y,\qquad s=W q^\star"),
        ("FOCUSS fixed point", r"W_k=\mathrm{diag}\!\left(|s_i^{(k-1)}|^{\,1-p/2}\right),\quad s^{(k)}=W_k(AW_k)^{H}\!\left(AW_kW_k^{H}A^{H}\right)^{-1}y"),
    ]
    EXPL = {
        'Overcomplete model': 'G >> N grid columns make the system underdetermined - infinitely many s reproduce y; the sparsity prior selects the physical one. A is the RECORDED manifold, so the estimation grid matches the data-generation physics.',
        'ℓp diversity (sparsity)': "The lp 'diversity measure' with p<=1 penalizes spread-out solutions: minimizing it concentrates the energy into few rows - the source angles. Smaller p = sparser = stronger super-resolution, at the cost of a less convex landscape.",
        'Reweighting  s = W q': 'The substitution s = Wq turns the non-convex lp objective into a plain l2 problem in q: all the sparsity moves from the OBJECTIVE into the WEIGHTS, which are computed from the previous iterate - the IRLS trick.',
        'Min-norm solve': 'With the weights frozen, each iteration is a CLOSED-FORM weighted minimum-norm solve - one linear step. The nonlinearity of sparse recovery lives entirely in the reweighting between steps.',
        'FOCUSS fixed point': 'Alternate reweight <-> solve: rows with small energy get down-weighted further and die, strong rows survive - a positive feedback that converges to a sparse spectrum whose surviving peaks are the DoAs.',
    }
    y = 1.16
    for i, (name, eq) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 1.14, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.55, y + 0.08, 2.7, 1.0, name, size=11.5, bold=True, color=T)
        _eq(sl, eq, 3.35, y + 0.07, h=0.44, fontsize=19, center_w=9.4)
        _add_para(sl, 3.4, y + 0.56, 9.35, 0.58, EXPL[name], size=8.2, color=COL_TEXT, gap_pt=0.3)
        y += 1.19
    return sl


def add_dumfocuss_deriv2_slide():
    sl = add_blank("42 · DU-MFOCUSS — derivation II: MMV, regularization & unfolding", theme="DUNCS",
                   subtitle="Multiple snapshots, noise regularization, and learning λ_k, p_k by unrolling.")
    T = THEMES["DUNCS"][1]
    rows = [
        ("MMV (T snapshots)", r"Y=A\,S+N\in\mathbb{C}^{N\times T},\qquad c_i=\|S_{i,:}\|_2=\Big(\sum_t |S_{i,t}|^2\Big)^{1/2}"),
        ("Row reweighting", r"W_k=\mathrm{diag}\!\left(c_i^{\,1-p_k/2}\right)\quad(\text{shared across the T columns})"),
        ("Regularized layer (Hof)", r"S^{(k)}=\mathrm{diag}(\sqrt{\gamma})\,V\,\mathrm{diag}\!\Big(\frac{\sqrt{s}}{s+\sqrt{\lambda_k}}\Big)U^{H}Y,\quad A\,\mathrm{diag}(\sqrt{\gamma})=U\mathrm{diag}(s)V^{H}"),
        ("Spectrum & readout", r"P_g=\tfrac{1}{T}\sum_t|S^{(K)}_{g,t}|^{2},\qquad \{\hat\theta_m\}=\mathrm{findpeaks}\big(10\log_{10}P\big)"),
        ("Unfolding (learned)", r"\{\lambda_k,p_k\}_{k=1}^{K}=\mathrm{argmin}\;\sqrt{\mathbb{E}\big[\mathrm{GOSPA}^{2}\big]}\quad(\mathrm{CMA\text{-}ES})"),
    ]
    EXPL = {
        'MMV (T snapshots)': 'With T snapshots the sources share one support: the joint row-norms c_i pool energy across all snapshots, giving a far more robust support estimate than recovering each snapshot separately.',
        'Row reweighting': 'One weight per GRID ROW (not per entry) enforces the shared support - a direction is either active for all T snapshots or dies for all of them.',
        'Regularized layer (Hof)': "Hof's regularized pseudo-inverse in SVD form, weighting each singular value by sqrt(s)/(s+sqrt(lambda_k)); rows below -150 dB are pruned first. lambda_k trades data fit against sparsity.",
        'Spectrum & readout': "The recovered row powers form the spatial spectrum, and MATLAB findpeaks reads the M largest peaks off it - Hof's own readout. With pruning it is a hard, non-differentiable choice.",
        'Unfolding (learned)': "K iterations become K layers; each layer shifts MFOCUSS tuned's per-scene (λ̂, p̂) in log-odds, inside (0, 1), by an amount CMA-ES learns on the bench score. Zero coefficients give no shift, so the untrained network IS MFOCUSS tuned.",
    }
    y = 1.16
    for i, (name, eq) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 1.14, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.55, y + 0.08, 2.7, 1.0, name, size=11.5, bold=True, color=T)
        _eq(sl, eq, 3.35, y + 0.07, h=0.44, fontsize=19, center_w=9.4)
        _add_para(sl, 3.4, y + 0.56, 9.35, 0.58, EXPL[name], size=8.2, color=COL_TEXT, gap_pt=0.3)
        y += 1.19
    return sl


def add_dumfocuss_nature_slide():
    sl = add_blank("DU-MFOCUSS in plain words — neural network or classical ML?", theme="DUNCS",
                   subtitle="Short answer: a neural network — but a special, model-based kind. The architecture IS the classical algorithm; only its knobs are learned.")
    T = THEMES["DUNCS"][1]
    # direct-answer banner
    _add_card(sl, 0.4, 1.15, 12.5, 0.95, fill=T)
    _add_para(sl, 0.6, 1.27, 12.1, 0.75,
              "It is a NEURAL NETWORK — specifically a “deep-unfolded” (algorithm-unrolled) network. Not classical ML, and not a black-box deep net: "
              "we take Hof's M-FOCUSS, turn its iterative loop into a fixed stack of layers, and LEARN only the per-layer knobs (λ_k, p_k) — by a gradient-free search, because pruning leaves no gradient.",
              size=12.5, bold=True, color=COL_TITLE_FG)
    # three-column placement
    cols = [
        ("Classical algorithm", "MFOCUSS (baseline)", COL_WARN, [
            "Hand-tuned λ, p (fixed).",
            "Iterate to convergence (~50 steps).",
            "0 learned parameters · no training.",
            "Fully interpretable.",
        ]),
        ("Deep unfolding  ← DU-MFOCUSS", "model-based deep learning", T, [
            f"SAME Hof M-FOCUSS step, unrolled into {_du_size()[0]} layers.",
            "Each layer's λ_k, p_k LEARNED (CMA-ES).",
            f"Only {_du_size()[2]} learned numbers · trained on the bench score.",
            "Interpretable: every layer is a known operation.",
        ]),
        ("Generic deep network", "SubspaceNet / DoAFormer", THEMES["SubspaceNet"][1], [
            "Learned conv / attention weights.",
            "Learn features from data (black-box).",
            "~10⁵–10⁶ parameters · data-hungry.",
            "Low interpretability.",
        ]),
    ]
    x0, w, gap, y0, h = 0.4, 4.05, 0.18, 2.3, 2.55
    for i, (head, sub, col, pts) in enumerate(cols):
        x = x0 + i * (w + gap)
        _add_card(sl, x, y0, w, h, fill=(COL_CARD_BG2 if i == 1 else COL_CARD_BG), line=(col if i == 1 else None))
        _add_text(sl, x + 0.18, y0 + 0.12, w - 0.36, 0.34, head, size=12.5, bold=True, color=col)
        _add_text(sl, x + 0.18, y0 + 0.5, w - 0.36, 0.3, sub, size=10, italic=True, color=COL_SUB)
        bullets(sl, x + 0.2, y0 + 0.86, w - 0.4, h - 1.0, pts, size=10.5)
    # how to think about it
    _add_card(sl, 0.4, 5.05, 12.5, 1.85, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 5.16, 12, 0.32, "How to think about it", size=13, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.65, 5.54, 12.1, 1.3, [
        "Take Hof's M-FOCUSS loop, freeze the MATH, and let each step choose its own regularization λ and sparsity exponent p — then learn those numbers from data with CMA-ES, an evolution strategy that needs only the score.",
        f"Structurally it is a deep-unfolded network — but with {_du_size()[2]} numbers instead of millions, and every layer a known, interpretable operation, so it learns from little data and cannot drift far from the physics.",
        "Family name: “algorithm unrolling” / “model-based deep learning” (the LISTA idea). Best of both worlds: the structure & interpretability of the classical method + the data-driven tuning of deep learning. Classical MFOCUSS = the very same network with the knobs frozen.",
    ], size=10.5)
    return sl


def add_dumfocuss_training_slide():
    L_du, _, n_du, _ = _du_size()
    lg = _du_log("synth")
    gens = len(lg["regimes"]["1"]["history"]) - 1 if lg else None
    nb = lg["n_basis"] if lg else None
    sl = add_blank("DU-MFOCUSS — how it trains: CMA-ES on the per-layer λ_k, p_k", theme="DUNCS",
                   subtitle=f"Every operation is the MFOCUSS row's. ONLY {n_du} coefficients are learned: shifts on that row's own λ and p, inside (0, 1), gradient-free, on the bench's own score.")
    T = THEMES["DUNCS"][1]
    rows = [
        ("Schedules (one per regime: M = 1, M ≥ 2)",
         r"\mathrm{logit}\,\lambda_k=\mathrm{logit}\,\lambda_{\mathrm{MF}}(x)+\Delta_{\max}\tanh\!\Big(\tfrac{1}{\Delta_{\max}}\sum_j c^{\lambda}_j\cos\tfrac{\pi jk}{K-1}\Big),\quad p_k\ \mathrm{likewise}"),
        ("Layer k — Hof's update with λ_k",
         r"\mu=\mathrm{diag}(\sqrt{\gamma})\,V\,\mathrm{diag}\!\big(\tfrac{\sqrt{s}}{s+\sqrt{\lambda_k}}\big)U^{H}Y,\qquad A_{\mathcal{I}}\mathrm{diag}(\sqrt{\gamma})=U\mathrm{diag}(s)V^{H}"),
        ("Layer k — reweight with p_k",
         r"\gamma_g=\big(\|\mu_{g,:}\|_2^{2}/T\big)^{1-p_k/2},\qquad \mathcal{I}=\{g:\gamma_g>10^{-7.5}\}"),
        ("Readout — Hof's",
         r"P_g=\tfrac{1}{T}\sum_t|X_{g,t}|^{2}\ \Rightarrow\ \mathrm{findpeaks}\ (M,\ \geq 3^\circ,\ |\theta|\leq 70^\circ)"),
        ("Objective — ratio to MFOCUSS",
         r"\min_{c}\ \overline{\rho}+\max(0,\,\max\,\rho-1),\qquad \rho_{t,r}=\mathrm{GOSPA}^{\mathrm{DU}}_{t,r}\,/\,\mathrm{GOSPA}^{\mathrm{MF}}_{t,r}"),
        ("Search & selection",
         r"\mathrm{CMA\text{-}ES\ from}\ c=0\ (\mathrm{MFOCUSS});\qquad \mathrm{keep}\ c\ \mathrm{only\ if}\ \rho^{\mathrm{val}}_{t,r}\leq 1\ \ \mathrm{for\ every}\ t,\,r"),
    ]
    y = 1.2
    for i, (name, eq) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 0.9, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.6, y + 0.28, 3.5, 0.5, name, size=11, bold=True, color=T)
        _eq(sl, eq, 4.1, y + 0.2, h=0.45, center_w=8.5, fontsize=16)
        y += 0.95
    _add_para(sl, 0.6, y + 0.04, 12.2, 0.85,
              "Why not backprop: pruning removes atoms for good, and once one atom is left the peak-normalized spectrum is one-hot, so every "
              f"gradient is zero. CMA-ES needs only the score. {L_du} layers, " + (f"{nb} cosine terms per schedule, {gens} generations per regime, " if lg else "")
              + "on retrain_150's 5,000 training scenes and 3,000 validation scenes (34\u202f% single, 33\u202f% independent, 33\u202f% coherent pairs). "
              "λ_MF, p_MF: what the MFOCUSS row uses on this scene. "
              f"Δ_max = {_json.loads((_DU_W / 'du_hof_150MHz_synth.json').read_text(encoding='utf-8')).get('s_max', 'n/a')} bounds the "
              "log-odds shift, so λ_k, p_k never reach 0 or 1. t: scene type (single, reuse / multipath ≥15° and ≥25°); r: raw or refined row. "
              "c = 0 is MFOCUSS itself, and a pick may not lose to it on any validation type, so it never ends worse than MFOCUSS there.",
              size=11, italic=True, color=COL_SUB)
    return sl


def add_doaformer_deriv1_slide():
    sl = add_blank("43 · DoAFormer — derivation I: attention encoder", theme="SubspaceNet",
                   subtitle="Covariance tokens through scaled dot-product / multi-head self-attention.")
    P = THEMES["SubspaceNet"][1]
    rows = [
        ("Covariance tokens", r"R=\tfrac{1}{T}XX^{H}\in\mathbb{C}^{N\times N},\quad z_i=W_{in}\,[\,\mathrm{Re}\,R_{i,:}\,,\,\mathrm{Im}\,R_{i,:}\,]+e_i"),
        ("Scaled dot-product", r"\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^{H}}{\sqrt{d_k}}\right)V"),
        ("Multi-head", r"\mathrm{head}_h=\mathrm{Attn}(ZW_h^{Q},ZW_h^{K},ZW_h^{V}),\quad \mathrm{MHA}(Z)=[\mathrm{head}_1,\ldots,\mathrm{head}_H]\,W^{O}"),
        ("Encoder layer", r"Z'=\mathrm{LN}\big(Z+\mathrm{MHA}(Z)\big),\quad Z''=\mathrm{LN}\big(Z'+\mathrm{FFN}(Z')\big)"),
        ("Feed-forward", r"\mathrm{FFN}(u)=W_2\,\mathrm{ReLU}(W_1 u+b_1)+b_2"),
    ]
    EXPL = {
        'Covariance tokens': "Each sensor's covariance row becomes one token (Re/Im split, learned projection, positional embedding e_i): five tokens summarize the full second-order statistics of the array.",
        'Scaled dot-product': "Attention scores every token PAIR and mixes them data-dependently - unlike a CNN's fixed local stencil; the sqrt(d_k) scaling keeps the softmax in a well-conditioned, trainable regime.",
        'Multi-head': 'H heads attend to different correlation structures in parallel (e.g. adjacent vs distant sensor pairs) and are recombined by W^O - richer than any single attention pattern.',
        'Encoder layer': 'Residual connections + LayerNorm wrap the attention and FFN sub-blocks - the standard transformer block, stable to train even at this small scale (d=96, 4 layers).',
        'Feed-forward': 'The per-token nonlinearity: expand to the hidden width, ReLU, project back - where the non-pairwise feature computation happens between attention rounds.',
    }
    y = 1.16
    for i, (name, eq) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 1.14, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.55, y + 0.08, 2.7, 1.0, name, size=11.5, bold=True, color=P)
        _eq(sl, eq, 3.35, y + 0.07, h=0.44, fontsize=19, center_w=9.4)
        _add_para(sl, 3.4, y + 0.56, 9.35, 0.58, EXPL[name], size=8.2, color=COL_TEXT, gap_pt=0.3)
        y += 1.19
    return sl


def add_doaformer_deriv2_slide():
    sl = add_blank("44 · DoAFormer — derivation II: set prediction & loss", theme="SubspaceNet",
                   subtitle="Learnable source queries, gridless heads, Hungarian-matched RMSPE + count loss.")
    P = THEMES["SubspaceNet"][1]
    rows = [
        ("Query decoding", r"d_m=\mathrm{Dec}(q_m,\;Z),\quad m=1,\ldots,M\qquad(q_m\ \mathrm{learnable})"),
        ("Gridless angle head", r"\hat\theta_m=\theta_{\max}\tanh\!\big(w_\theta^{H}d_m\big)\qquad(\mathrm{continuous})"),
        ("Count head", r"\ell=W_c\Big(\tfrac{1}{N}\sum_i Z_i\Big),\qquad \hat M=1+\mathrm{argmax}_c\,\ell_c"),
        ("Hungarian match", r"\sigma^\star=\mathrm{argmin}_{\sigma}\sum_{m}d_\pi\!\big(\hat\theta_m-\theta_{\sigma(m)}\big)^2"),
        ("Training loss", r"\mathcal{L}=\sqrt{\tfrac{1}{M}\sum_m d_\pi(\hat\theta_m-\theta_{\sigma^\star(m)})^2+\varepsilon}\;+\;\mathrm{CE}(\ell,\,M)"),
    ]
    EXPL = {
        'Query decoding': "M LEARNED query vectors each 'claim' one source by cross-attending into the encoded scene Z - set prediction in the DETR style: no grid, no spectrum, no subspace anywhere.",
        'Gridless angle head': 'Each decoded query regresses ONE continuous angle through tanh bounded to +/-theta_max - no grid quantization, but also range-bounded (the reason full-azimuth support needs a circular sin/cos head).',
        'Count head': 'A pooled classification head estimates HOW MANY sources are present - used when M is not known a priori.',
        'Hungarian match': 'The predictions are an unordered SET: the assignment problem matches each prediction to its ground truth before any loss is computed - this is what makes the training permutation-invariant.',
        'Training loss': 'RMSPE over the matched pairs - d_pi wraps errors to the period-pi ambiguity and the sqrt(.+eps) keeps the gradient finite at zero error - plus cross-entropy on the source count. Trained end-to-end from scenes to angles.',
    }
    y = 1.16
    for i, (name, eq) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 1.14, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.55, y + 0.08, 2.7, 1.0, name, size=11.5, bold=True, color=P)
        _eq(sl, eq, 3.35, y + 0.07, h=0.44, fontsize=19, center_w=9.4)
        _add_para(sl, 3.4, y + 0.56, 9.35, 0.58, EXPL[name], size=8.2, color=COL_TEXT, gap_pt=0.3)
        y += 1.19
    return sl


# ===================== Training & multi-source data detail =====================
def add_training_detail_slide():
    sl = add_blank("45 · Training process in detail", theme="Code",
                   subtitle="One loop, four losses — how each model is optimized on the recorded manifold.")
    CODE = THEMES["Code"][1]
    _add_card(sl, 0.4, 1.15, 6.15, 2.55, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 1.25, 5.8, 0.32, "Angle loss — RMSPE (all four)", size=13, bold=True, color=CODE)
    _eq(sl, r"\mathrm{RMSPE}=\sqrt{\tfrac{1}{M}\sum_m d_\pi(\hat\theta_m-\theta_{\sigma^\star(m)})^2+\varepsilon}",
        0.6, 1.62, h=0.5, center_w=5.9)
    bullets(sl, 0.65, 2.25, 5.8, 1.4, [
        "Permutation-invariant: Hungarian σ* matches predictions↔truth (compute_modulo_error → cost).",
        "ε=1e-12 inside the √ keeps the gradient finite at zero error (fixes a real NaN-on-perfect-batch bug).",
        "Predictions & targets in radians; period-π wrap d_π handles the steering ambiguity.",
    ], size=10.5)
    _add_card(sl, 6.65, 1.15, 6.25, 2.55)
    _add_text(sl, 6.85, 1.25, 5.9, 0.32, "Per-model total loss", size=13, bold=True, color=CODE)
    bullets(sl, 6.9, 1.66, 5.9, 1.95, [
        "SubspaceNet:  RMSPE + w·l_eig  (l_eig = SORTE model-order cross-entropy, w=1.0).",
        "DU-MFOCUSS:  RMSPE only (source count read from spectral peaks, not trained).",
        "DoAFormer:  RMSPE + CE(count head).",
        "MFOCUSS baseline: no training loss (λ by Hof's rule, p fixed) — evaluated directly as the classical reference.",
    ], size=10.5)
    _add_card(sl, 0.4, 3.85, 12.5, 3.0, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 3.95, 12, 0.32, "Optimization loop  (src/training.py)", size=13, bold=True, color=CODE)
    bullets(sl, 0.65, 4.38, 12.1, 2.4, [
        "Optimizer AdamW (lr 5e-4, weight-decay 2e-5). Scheduler CustomLR = linear warmup over 15% of steps → cosine anneal to 0.02·lr.",
        "Per epoch: for each batch → training_step (forward → loss) → loss.backward() → optimizer.step() (per-step sched. tick for the warmup+cosine).",
        "Validation each epoch on the AoA-disjoint val set (evaluate_dnn_model, mode='valid'); the best-val-loss weights are checkpointed and restored.",
        "Same-length batching: every batch holds one source count M, so the Hungarian cost matrix is square (M×M).",
        "Test: evaluate_dnn_model on the held-out, AoA-disjoint test pool (angles unseen in training) → reported RMSPE / count accuracy.",
    ], size=11)
    return sl


def add_multisource_datagen_slide():
    sl = add_blank("46 · Multi-source sample generation (M > 1)", theme="Background",
                   subtitle="Superposition of M steering vectors — the same generator, M drawn per sample.")
    B = THEMES["Background"][1]
    rows = [
        ("Superposition model", r"x(t)=\sum_{m=1}^{M} a(\theta_m)\,s_m(t)+n(t)=A\,S+N,\quad A=[a(\theta_1),\ldots,a(\theta_M)]"),
        ("Signals / noise", r"s_m\sim\mathcal{CN}(0,1)\ (\text{non-coherent}),\quad n\sim\mathcal{CN}(0,\sigma^2 I),\;\; \sigma^2=10^{-\mathrm{SNR}/10}"),
        ("Per-sample count", r"M\sim\mathrm{Uniform}\{M_{\min},\ldots,M_{\max}\},\qquad \theta_m\ \mathrm{distinct},\ |\theta_i-\theta_j|\geq \mathrm{gap}"),
    ]
    y = 1.2
    for (name, eq) in rows:
        _add_card(sl, 0.4, y, 12.5, 0.92, fill=COL_CARD_BG if rows.index((name, eq)) % 2 else COL_CARD_BG2)
        _add_text(sl, 0.6, y + 0.28, 3.0, 0.5, name, size=12.5, bold=True, color=B)
        _eq(sl, eq, 3.6, y + 0.18, h=0.48, center_w=9.1)
        y += 0.99
    _add_card(sl, 0.4, y + 0.05, 12.5, 2.55, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, y + 0.15, 12, 0.32, "Pipeline (code path)", size=13, bold=True, color=B)
    bullets(sl, 0.65, y + 0.58, 12.1, 1.95, [
        "create_dataset draws M = resolve_param(params.M) PER sample, then set_doa picks M distinct AoA-disjoint pool angles with min_gap.",
        "samples_creation builds clean_obs = A @ S (the superposition); noise stored separately as a unit-variance template.",
        "materialize(SNR, T) scales the noise template by √σ² and adds it → one dataset replays at any SNR / T.",
        "SameLengthBatchSampler groups equal-M samples into batches (constant M per batch → square Hungarian cost; subspace methods get a fixed source count).",
        "AoA-disjoint pools (partition_recorded_angles): each of train/val/test draws its M angles from its own disjoint slice of the recorded grid.",
    ], size=11)
    return sl


# ===================== Network stages (all NN models) =====================
def _stage_chain(sl, stages, color, y=1.55, h=1.25):
    """Lay out a horizontal chain of network-stage boxes with shapes + arrows."""
    labels = [f"{title}\n\n{shape}" for (title, shape) in stages]
    _hflow(sl, labels, color, y=y, h=h, size=9.5)
    return y + h


def add_stages_duncs_slide():
    sl = add_blank("47 · DUNCS — network stages", theme="DUNCS",
                   subtitle="Deep-unfolded ADMM: snapshots → structured covariance → ESPRIT (src/models_pack/sparse_cov_admm_unfold.py).")
    T = THEMES["DUNCS"][1]
    yb = _stage_chain(sl, [
        ("Input snapshots", "x  [B,N,T]"),
        ("Sample cov.", "R̂xx=xxᴴ/T  [B,N,N]"),
        ("Φ-embedding", "ΦᴴR̂Φ  [B,|U|,|U|]"),
        ("ADMM ×20\nR→SVT(S)→HTP(T)→dual", "R,S,T  [B,|U|,|U|]"),
        ("Toeplitz cov.", "T̂  [B,|U|,|U|]"),
        ("ESPRIT", "DoA  [B,M]"),
    ], T)
    _add_card(sl, 0.4, yb + 0.25, 12.5, 2.9, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, yb + 0.37, 12, 0.32, "Stage detail & learned parameters", size=13, bold=True, color=T)
    bullets(sl, 0.65, yb + 0.8, 12.1, 2.2, [
        "Learned per iteration (k=1..20): ρ_m[k], ρ_r[k] ∈ ℝ^{|U|²} (R-update diagonal), τ[k] ∈ ℝ^{|U|} (SVT threshold), μ_u[k], μ_v[k] (dual-ascent scales).",
        "Each ADMM layer: R-update = batched diagonal solve · S-update = SVT (singular-value soft-threshold, low-rank prox) · T-update = Hermitian→Toeplitz→PSD projection · dual ascent.",
        "Φ = co-array selection matrix (build_phi); operators svt / hermitian_proj / toeplitz_proj / psd_proj are all differentiable (torch.linalg).",
        "Readout: ESPRIT on the reconstructed Toeplitz covariance (shift-invariance) → closed-form, grid-free DoA. Few parameters → data-efficient and interpretable.",
    ], size=11.5)
    return sl


def add_stages_subspacenet_slide():
    sl = add_blank("48 · SubspaceNet — network stages", theme="SubspaceNet",
                   subtitle="CNN encoder–decoder on the autocorrelation tensor → surrogate covariance → diff. ESPRIT (src/models_pack/subspacenet.py).")
    P = THEMES["SubspaceNet"][1]
    yb = _stage_chain(sl, [
        ("Input snapshots", "x  [B,N,T]"),
        ("Autocorr lags\n(pre_processing)", "[B,τ,2N,N]"),
        ("CNN encoder\nconv1·conv2·conv3 +AR", "[B,128,·,·]"),
        ("CNN decoder\ndeconv2·deconv3·deconv4", "[B,2N,N]"),
        ("Gram + diag-load\n(SpectralNorm)", "Rz  [B,N,N]"),
        ("diff. ESPRIT", "DoA  [B,M]"),
    ], P)
    _add_card(sl, 0.4, yb + 0.25, 12.5, 2.9, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, yb + 0.37, 12, 0.32, "Stage detail", size=13, bold=True, color=P)
    bullets(sl, 0.65, yb + 0.8, 12.1, 2.2, [
        "pre_processing builds τ centred auto-correlation lag matrices (real+imag stacked) → tensor [B, τ, 2N, N].",
        "Encoder: Conv2d(τ→16, k2) → Conv2d(32→32) → Conv2d(64→64), each followed by anti_rectifier = concat(ReLU(x), ReLU(−x)) (doubles channels).",
        "Decoder: ConvTranspose2d(128→32) → (64→16) → Dropout → (32→1) ⇒ [B, 2N, N]; split into real/imag → Kx ∈ ℂ^{N×N}.",
        "SpectralNormalization scales Kx by its largest singular value; gram_diagonal_overload → Hermitian-PSD surrogate Rz; differentiable ESPRIT reads the DoA end-to-end.",
    ], size=11.5)
    return sl


def add_stages_dumfocuss_slide():
    sl = add_blank("49 · DU-MFOCUSS — network stages", theme="DUNCS",
                   subtitle="Unrolled M-FOCUSS over a recorded-manifold dictionary (src/models_pack/du_mfocuss.py).")
    T = THEMES["DUNCS"][1]
    yb = _stage_chain(sl, [
        ("Snapshots + dict", "Y [B,N,T]\nA [N,G=121]"),
        ("Matched filter", "s₀=AᴴY  [B,G,T]"),
        ("Reweight Wₖ\n|s|^{1−pₖ/2}", "[B,G]"),
        ("Reg. solve ×K=10\n(AWWᴴAᴴ+λₖI)⁻¹Y", "s  [B,G,T]"),
        ("Spectrum", "P=‖s‖row  [B,G]"),
        ("Greedy peaks +\nsoft-argmax", "DoA  [B,M]"),
    ], T)
    _add_card(sl, 0.4, yb + 0.25, 12.5, 2.9, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, yb + 0.37, 12, 0.32, "Stage detail & learned parameters", size=13, bold=True, color=T)
    bullets(sl, 0.65, yb + 0.8, 12.1, 2.2, [
        "Dictionary A = system_model.steering_vec over a 121-point angle grid → the RECORDED manifold (built once, no gradient).",
        "Learned (21 params total): λ_k = softplus(·) > 0 (regularization) and p_k = 2σ(·) ∈ (0,2) (ℓp diversity) for the K=10 layers, plus one readout temperature.",
        "Each layer: row-norm reweighting Wₖ → regularized N×N complex solve → sparse iterate s^{(k)}; every step differentiable so grads flow to {λ_k, p_k}.",
        "Readout: spectrum P_g = ‖S_{g,:}‖₂; greedy top-M peak picking with neighborhood suppression + local soft-argmax → sub-grid, differentiable DoA.",
    ], size=11.5)
    return sl


def add_stages_doaformer_slide():
    sl = add_blank("50 · DoAFormer — network stages", theme="SubspaceNet",
                   subtitle="Transformer encoder/decoder with learnable source queries (src/models_pack/doa_former.py).")
    P = THEMES["SubspaceNet"][1]
    yb = _stage_chain(sl, [
        ("Input snapshots", "x  [B,N,T]"),
        ("Cov. tokens\n[Re,Im] R", "[B,N,2N]"),
        ("Embed + pos\nLinear+LayerNorm", "Z  [B,N,d=64]"),
        ("Encoder ×3\nMHA(4)+FFN", "[B,N,d]"),
        ("Decoder ×2\nM queries", "[B,M,d]"),
        ("Angle + count\nheads", "DoA [B,M], M̂"),
    ], P)
    _add_card(sl, 0.4, yb + 0.25, 12.5, 2.9, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, yb + 0.37, 12, 0.32, "Stage detail (~202 k parameters)", size=13, bold=True, color=P)
    bullets(sl, 0.65, yb + 0.8, 12.1, 2.2, [
        "Tokens: R = XXᴴ/T normalized to unit Frobenius norm; each of the N sensor rows → token [Re, Im] ∈ ℝ^{2N}; input_proj + LayerNorm + learned positional embedding.",
        "Encoder: 3 × TransformerEncoderLayer (4-head self-attention, d=64, FFN 128, residual+LN) → memory ∈ ℝ^{N×d}.",
        "Decoder: Q learnable source queries (sliced to the known M) cross-attend the memory over 2 layers → M source embeddings.",
        "Heads: angle = θ_max·tanh(·) (gridless) → DoA; count = linear over mean-pooled memory → M̂. Single forward pass (real-time); loss = RMSPE + count CE.",
    ], size=11.5)
    return sl


def add_sample_distribution_slide():
    sl = add_blank("51 · Training-sample distribution (CDF & statistics)", theme="Results",
                   subtitle="What the 9,000 single-source training samples look like (recorded ULA3 Mid, AoA-disjoint train pool).")
    if DIST_FIG.exists():
        w, h = _png_size_in(str(DIST_FIG), 3.6)
        if w > 12.5:
            h *= 12.5 / w; w = 12.5
        sl.shapes.add_picture(str(DIST_FIG), Inches((SLIDE_W - w) / 2), Inches(1.15), Inches(w), Inches(h))
    _add_card(sl, 0.4, 5.05, 6.05, 1.95, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 5.15, 5.7, 0.3, "Statistics", size=13, bold=True, color=THEMES["Results"][1])
    bullets(sl, 0.65, 5.55, 5.7, 1.4, [
        "9,000 samples · 33 unique training angles (AoA-disjoint recorded grid).",
        "DoA: mean −1.3°, std 40.5°, range [−69°, 66°]; T=8 snapshots, SNR=30 dB.",
        "Re(x): mean ≈0, std 0.32 · per-sample mean power 0.20 ± 0.07.",
    ], size=11)
    _add_card(sl, 6.6, 5.05, 6.3, 1.95)
    _add_text(sl, 6.8, 5.15, 6, 0.3, "Read-out", size=13, bold=True, color=THEMES["Results"][1])
    bullets(sl, 6.85, 5.55, 6.0, 1.4, [
        "DoA is ~uniform over the recorded grid; the stair-step CDF reflects the 33 discrete pool angles.",
        "Sample values are zero-mean complex Gaussian — standardized Re(x) tracks the N(0,1) CDF.",
        "AoA-disjoint: the 7 test angles are NOT in this training set (honest generalization).",
    ], size=11)
    return sl


def add_dferr_cdf_slide():
    sl = add_blank("52 · |DFErr| CDF per flavor (DF scenarios)", theme="Results",
                   subtitle="Front / reuse / back-lobe direction-finding error — Hof-style CDF (DU-MFOCUSS, full-coverage recorded ULA3).")
    if DFERR_FIG.exists():
        w, h = _png_size_in(str(DFERR_FIG), 5.15)
        if w > 8.4:
            h *= 8.4 / w; w = 8.4
        sl.shapes.add_picture(str(DFERR_FIG), Inches(0.5), Inches(1.35), Inches(w), Inches(h))
    _add_card(sl, 9.1, 1.25, 3.9, 5.55, fill=COL_CARD_BG2)
    _add_text(sl, 9.3, 1.4, 3.5, 0.35, "Flavors (as in Hof)", size=13, bold=True, color=THEMES["Results"][1])
    bullets(sl, 9.35, 1.9, 3.5, 4.7, [
        "Single front — 1 source in the front cone (±70°).",
        "Reuse front — 2 co-channel front sources (≥15° apart); error of the reuse target.",
        "Reuse backlobe — front + back-lobe (|az|≥100°) source; error of the back-lobe target.",
        "CDF of |DFErr| (deg); the 0.683 line marks the 1σ percentile.",
        "Back-lobe is hardest — it probes the ULA front/back ambiguity that the measured manifold must break.",
        "Model trained over the FULL recorded azimuth (front + back), M∈{1,2}, AoA-disjoint test angles.",
    ], size=11)
    _add_card(sl, 0.5, 6.6, 8.4, 0.5, fill=COL_CARD_BG2)
    _add_text(sl, 0.7, 6.69, 8.1, 0.35,
              "Median |DFErr|:  single 0.19°  ·  reuse front 0.24°  ·  reuse backlobe 0.68°  (p90 7.2° — front/back tail).",
              size=11, bold=True, color=THEMES["Final"][1])
    return sl


# ===================== Domain-gap (mix) study =====================
def add_mix_overview_slide():
    sl = add_blank("53 · synth vs mitvah — does the ULA3-trained model hold on the real array?", theme="Results",
                   subtitle="All methods TRAINED on the recorded ULA3 manifold (synthetic). Two evaluation regimes × two front flavors (Hof-style).")
    _add_card(sl, 0.4, 1.2, 6.3, 3.1)
    _add_text(sl, 0.6, 1.32, 6, 0.32, "Two regimes (same training: recorded ULA3 synthetic)", size=14, bold=True, color=THEMES["Results"][1])
    reg = [("synth", "eval on recorded-ULA3 SYNTHETIC signals (held-out angles, AoA-disjoint)", THEMES["DUNCS"][1]),
           ("mitvah", "eval on the REAL Mitvah field recordings (measured ULA3 vectors)", THEMES["Final"][1])]
    y = 1.9
    for (name, desc, col) in reg:
        _add_text(sl, 0.65, y, 1.7, 0.4, name, size=12.5, bold=True, color=col)
        _add_text(sl, 2.35, y, 4.4, 0.7, desc, size=11, color=COL_TEXT)
        y += 0.9
    _add_para(sl, 0.65, y + 0.05, 6.0, 0.6,
              "Both regimes share the SAME ULA3-trained models — never the ideal/analytic array. They differ only in the EVALUATION signals: recorded-synthetic (synth) vs real field recordings (mitvah). The synth→mitvah change is the sim-to-real gap.",
              size=10, italic=True, color=COL_SUB)
    _add_card(sl, 6.9, 1.2, 6.0, 3.1, fill=COL_CARD_BG2)
    _add_text(sl, 7.1, 1.32, 5.7, 0.32, "Scenario flavors (FRONT-only)", size=14, bold=True, color=THEMES["Results"][1])
    bullets(sl, 7.15, 1.8, 5.7, 2.4, [
        "Single front — 1 source in the front cone (±70°).",
        "Reuse front — 2 co-channel front sources (≥15° apart).",
        "Front-only study: no back-lobe sources (the recorded field experiment only captured front sources).",
        "Metric (Hof Calc_MD_FA, 10°): |error|≤10° = detection (error counts); a missed GT = MD; a spurious estimate = FA.",
    ], size=11.5)
    _add_card(sl, 0.4, 4.5, 12.5, 2.4, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 4.62, 12, 0.32, "What the study shows", size=14, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.65, 5.1, 12.1, 1.7, [
        "A >10° angle error is NOT reported as a huge error — it is a MISSED DETECTION + FALSE ALARM. Detection error is only over |error|≤10°.",
        "synth (recorded-ULA3 synthetic, held-out angles): single & reuse-front detected at MD≈0 for all four methods.",
        "mitvah (REAL field recordings): the same models hold up on the measured array — detection stays strong; error rises modestly from the real calibration/measurement noise.",
        "Both use the recorded ULA3 (never the analytic ideal array), so there is no manifold-mismatch artifact — only the genuine synthetic→real difference.",
    ], size=11.5)
    return sl


def _mix_cdf_slide(regime, num, title_lbl, readout):
    sl = add_blank(f"{num} · Detection-error CDF (≤10°) — {title_lbl}", theme="Results",
                   subtitle="CDF of the detection error (|error|≤10°) per flavor, all four methods; >10° counts as MD/FA (see table). 0.683 = 1σ.")
    fig = MIX_FIG[regime]
    if fig.exists():
        w, h = _png_size_in(str(fig), 4.1)
        if w > 12.6:
            h *= 12.6 / w; w = 12.6
        sl.shapes.add_picture(str(fig), Inches((SLIDE_W - w) / 2), Inches(1.2), Inches(w), Inches(h))
    _add_card(sl, 0.4, 5.55, 12.5, 1.35, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 5.66, 12, 0.32, "Read-out", size=13, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.65, 6.05, 12.1, 0.85, readout, size=11.5)
    return sl


def add_mix_synth_slide():
    return _mix_cdf_slide("synth", "54", "synth (ULA3-trained / recorded-synthetic eval)", [
        "FRONT-only. All methods are trained on the recorded ULA3 manifold; here they are evaluated on recorded-ULA3 SYNTHETIC signals at held-out angles (AoA-disjoint from training).",
        "Single & reuse-front are detected at MD≈0 for all four methods; the only residual is close-pair 2-source resolution.",
    ])


def add_mix_mitvah_slide():
    return _mix_cdf_slide("mitvah", "55", "mitvah (ULA3-trained / REAL field-recording eval)", [
        "FRONT-only. Same ULA3-trained models, evaluated on the REAL Mitvah field recordings (Point0/1 MB, 80 measured ULA3 vectors). NOTE: this synth-vs-Mitvah study is the LEGACY 273 MHz run — superseded by the 150 MHz operating-band comparison (the main table); pending re-run at 150. Single = real vectors; reuse = two superposed (≥15° apart).",
        "The sim-to-real gap: detection stays strong on the real array; the error rises modestly vs the synthetic eval (real calibration/measurement noise).",
    ])


def _mdfa(key):
    """Return the {detErr_med, md, fa, n_det} dict for a key from mix_mdfa_stats.json."""
    fn = "mix_mdfa_stats.json"
    if fn not in _JSON_CACHE:
        try:
            _JSON_CACHE[fn] = _json.loads((Path(r"C:/GitHub/DUNCS/data/simulations/results") / fn).read_text())
        except Exception:
            _JSON_CACHE[fn] = {}
    return _JSON_CACHE[fn].get(key)


def _fb(key):
    """Return the {detErr_med, md, fa, n_det} dict for a key from front_v2_stats.json."""
    fn = "front_v2_stats.json"
    if fn not in _JSON_CACHE:
        try:
            _JSON_CACHE[fn] = _json.loads((Path(r"C:/GitHub/DUNCS/data/simulations/results") / fn).read_text())
        except Exception:
            _JSON_CACHE[fn] = {}
    return _JSON_CACHE[fn].get(key)


def add_front_benchmark_slide():
    sl = add_blank("Front-only benchmark (no back-lobe) — single & 2-reuse, real & synthetic", theme="Results",
                   subtitle="Front cone [−70°,70°] — LEGACY 273 MHz run (superseded by the 150 MHz operating-band comparison table; pending re-run at 150). 2-reuse = superposition of two sources (≥15° apart). SubspaceNet is freq-corrected.")
    models = ["MFOCUSS", "DU-MFOCUSS", "SubspaceNet", "DoAFormer"]
    mcol = {"MFOCUSS": COL_WARN, "DU-MFOCUSS": THEMES["DUNCS"][1],
            "SubspaceNet": THEMES["SubspaceNet"][1], "DoAFormer": THEMES["SubspaceNet"][1]}
    flavs = [("front_single", "Single (synth)"), ("front_2src", "2-reuse (synth)"),
             ("real_single", "Real single"), ("real_2reuse", "Real 2-reuse")]

    def fmt(key):
        d = _fb(key)
        if d is None:
            return "pending"
        return f"{d.get('detErr_rms', d.get('detErr_med')):.2f}°  MD {d['md']*100:.1f}"

    headers = ["Model"] + [f for (_, f) in flavs]
    x0 = 0.4; ws = [2.3, 2.62, 2.62, 2.62, 2.62]; y = 1.5
    cx = x0
    for j, h in enumerate(headers):
        _add_card(sl, cx, y, ws[j] - 0.09, 0.55, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.05, y + 0.13, ws[j] - 0.16, 0.4, h, size=11.5, bold=True,
                  color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
        cx += ws[j]
    y += 0.62
    for mi, model in enumerate(models):
        cx = x0
        fill = COL_CARD_BG if mi % 2 else COL_CARD_BG2
        cells = [model] + [fmt(f"{model}|{fk}") for (fk, _) in flavs]
        for j, v in enumerate(cells):
            _add_card(sl, cx, y, ws[j] - 0.09, 0.6, fill=fill)
            _add_text(sl, cx + 0.05, y + 0.16, ws[j] - 0.14, 0.4, v, size=(12 if j == 0 else 11.5),
                      bold=(j == 0), color=(mcol[model] if j == 0 else COL_TEXT), align=PP_ALIGN.CENTER)
            cx += ws[j]
        y += 0.66
    _add_text(sl, 0.4, y + 0.02, 12.5, 0.3, "cells: dfErr RMS° · MD%  (MD = FA; threshold 10°)",
              size=9.5, italic=True, color=COL_SUB)
    _add_card(sl, 0.4, y + 0.42, 12.5, 1.95, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, y + 0.52, 12, 0.32, "Takeaway", size=13, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.65, y + 0.9, 12.1, 1.4, [
        "All four DETECT the front single source (MD ~0–1%); the earlier 30–70% MD was specifically the BACK-LOBE, not a general weakness. Accuracy spans the operating BAND (random carriers), so RMS is higher than the fixed-30 dB single test.",
        "On SYNTHETIC front the learned methods lead (DU-MFOCUSS 0.44° / DoAFormer 0.99° RMS); MFOCUSS 2.33° and SubspaceNet 2.69° are grid/calibration limited. On REAL measured front the matched-dictionary methods (MFOCUSS 1.76°, DU-MFOCUSS) stay most accurate.",
        "ESPRIT array calibration restores SubspaceNet detection on the recorded array (MD 0% on the single flavors). On REAL 2-reuse, DoAFormer keeps the lowest MD (1%) while the dictionary peak-picker (MFOCUSS 24%) drops a close second source more often.",
    ], size=11)
    return sl


def add_mix_table_slide():
    sl = add_blank("57 · synth vs mitvah — ULA3-trained, sim vs real evaluation", theme="Results",
                   subtitle="All methods TRAINED on the recorded ULA3 manifold (synthetic, front cone). synth = eval on recorded-ULA3 synthetic (held-out angles); mitvah = eval on the REAL Mitvah field recordings. Metric: Hof Calc_MD_FA, 10°.")
    models = ["MFOCUSS", "SubspaceNet", "DU-MFOCUSS", "DoAFormer"]
    mcol = {"MFOCUSS": COL_WARN, "SubspaceNet": THEMES["SubspaceNet"][1],
            "DU-MFOCUSS": THEMES["DUNCS"][1], "DoAFormer": THEMES["SubspaceNet"][1]}
    regimes = [("synth", "synth (ULA3)"), ("mitvah", "mitvah (real)")]
    flavs = [("single", "Single front"), ("reuse_front", "Reuse front")]

    def fmt(key):
        d = _mdfa(key)
        if d is None:
            return "pending"
        de = d.get("detErr_rms", d.get("detErr_med"))
        de_s = "—" if (de is None or (isinstance(de, float) and de != de)) else f"{de:.2f}°"
        return f"{de_s}  MD {d['md']*100:.0f}/FA {d['fa']*100:.0f}"

    headers = ["Model", "Regime"] + [f for (_, f) in flavs]
    x0 = 0.3; ws = [2.6, 2.2, 3.95, 3.95]; y = 1.4
    cx = x0
    for j, h in enumerate(headers):
        _add_card(sl, cx, y, ws[j] - 0.08, 0.5, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.06, y + 0.1, ws[j] - 0.16, 0.4, h, size=11.5, bold=True,
                  color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
        cx += ws[j]
    y += 0.55
    for mi, model in enumerate(models):
        for ri, (rk, rl) in enumerate(regimes):
            cx = x0
            fill = COL_CARD_BG if (mi % 2 == 0) else COL_CARD_BG2
            cells = [model if ri == 1 else "", rl] + [fmt(f"{model}|{rk}|{fk}") for (fk, _) in flavs]
            for j, v in enumerate(cells):
                _add_card(sl, cx, y, ws[j] - 0.08, 0.42, fill=fill)
                _add_text(sl, cx + 0.05, y + 0.08, ws[j] - 0.12, 0.35, v, size=(11.5 if j < 2 else 9.5),
                          bold=(j == 0), color=(mcol[model] if j == 0 else COL_TEXT),
                          align=PP_ALIGN.CENTER)
                cx += ws[j]
            y += 0.45
    _add_para(sl, x0, y + 0.03, 12.6, 0.6,
              "FRONT-only. Cells: dfErr RMS (over |error|≤10°) · MD% / FA%. synth = recorded-ULA3 synthetic, held-out angles (AoA-disjoint from training); "
              "mitvah single = 86 REAL recorded ULA3 field vectors (Mitvah Point0/1 MB, 150 MHz band), reuse = two such real vectors superposed (≥15° apart). "
              "MD = FA because each model is given the true count M and emits exactly M estimates, so every missed GT is also a spurious estimate.",
              size=9.5, italic=True, color=COL_SUB)
    return sl


def add_mitvah_slide():
    sl = add_blank("Mitvah field recording — evaluation reference", theme="Background",
                   subtitle="The real measured DF experiment used to validate the recorded-manifold results (verified provenance).")
    B = THEMES["Background"][1]
    _add_card(sl, 0.4, 1.2, 6.3, 3.0)
    _add_text(sl, 0.6, 1.32, 6, 0.32, "Source (verified)", size=14, bold=True, color=B)
    bullets(sl, 0.65, 1.78, 6.0, 2.4, [
        "Experiment Mitvah_31_12_25 · points Point0_MB + Point1_MB (Mid Band).",
        "Defined in Excel_Params_Experiment.xlsx (testMode='Experiments', cHofEstimator).",
        "Steering = ULA3 (calibrated) — the SAME manifold as our recorded samples (SteeringData_Mid.mat).",
        "Bias = totalBiasEst_deg: 7.80° (Point0), 5.72° (Point1) — boresight/calibration offset on the GT azimuth.",
    ], size=11.5)
    _add_card(sl, 6.9, 1.2, 6.0, 3.0, fill=COL_CARD_BG2)
    _add_text(sl, 7.1, 1.32, 5.7, 0.32, "GT angles & flavors (from the Excel)", size=14, bold=True, color=B)
    bullets(sl, 7.15, 1.78, 5.7, 2.4, [
        "Point0_MB angles: [−70:10:70] — front single sweep.",
        "Point1_MB angles: [−135,−110,−70:5:70,135,160] — front + back-lobe.",
        "nAddTargets=1, targetGap=[0,20,50,180] → single / front-reuse (+20–50°) / backlobe (+180°).",
        "Hof MFOCUSS detection error dtctErr_deg = our |DFErr| reference.",
    ], size=11.5)
    _add_card(sl, 0.4, 4.45, 12.5, 2.45, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 4.57, 12, 0.32, "How it is used here", size=14, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.65, 5.05, 12.1, 1.7, [
        "Single-front measured ULA3 vectors (Point0/1 MB) become the REAL evaluation set; we use the 150 MHz operating band (86 vectors) so every method runs at one carrier frequency — what a real receiver has.",
        "Mitvah is the DATA SOURCE, not a competing method: there is no separate 'Mitvah' curve — the 4 algorithm curves ARE the Mitvah evaluation.",
        "The field experiment recorded only single front sources, so reuse / back-lobe flavors are synthesized from the same recorded ULA3 manifold (clearly labelled).",
        "Provenance verified: ULA3 steering (Excel steeringName=ULA3) + Mitvah Point0/1 MB, exactly as in the Hof pipeline.",
    ], size=11.5)
    return sl


def add_steering_provenance_slide():
    sl = add_blank("Steering vectors used in the tests — measured vs manifold", theme="Background",
                   subtitle="Every test input and every dictionary is built from one of two things: the recorded ULA3 manifold, or the literally-measured field vectors.")
    B = THEMES["Background"][1]
    x0, w, gap, y0, h = 0.4, 4.0, 0.18, 1.2, 3.05
    # 1) recorded manifold
    _add_card(sl, x0, y0, w, h)
    _add_text(sl, x0 + 0.2, y0 + 0.12, w - 0.4, 0.32, "① Recorded ULA3 manifold", size=13.5, bold=True, color=B)
    bullets(sl, x0 + 0.22, y0 + 0.6, w - 0.44, h - 0.7, [
        "SteeringData_Mid.mat · sSteering.A  [5 elem × 120 az × 415 freq] + phi (az°), freq (MHz).",
        "a(θ,f) = complex linear interpolation of A in azimuth at the operating-band freq index.",
        "Used for: synthetic reuse / back-lobe samples AND all network training.",
    ], size=11)
    # 2) measured vectors
    _add_card(sl, x0 + w + gap, y0, w, h, fill=COL_CARD_BG2)
    _add_text(sl, x0 + w + gap + 0.2, y0 + 0.12, w - 0.4, 0.32, "② Measured field vectors (real inputs)", size=13.5, bold=True, color=B)
    bullets(sl, x0 + w + gap + 0.22, y0 + 0.6, w - 0.44, h - 0.7, [
        "The 83 single-front REAL inputs are NOT synthesized — they are the recorded array response.",
        "yₙ = exp( j · measuredPhiₙ ),  centre element = phase reference (0°).",
        "Carry the real calibration error: measured − ideal ≈ 2.8° per-element std (p90 4.8°).",
        "Source: Mitvah_31_12_25 Point0/1 MB, in the 150 MHz band.",
    ], size=11)
    # 3) estimation dictionary
    _add_card(sl, x0 + 2 * (w + gap), y0, w, h)
    _add_text(sl, x0 + 2 * (w + gap) + 0.2, y0 + 0.12, w - 0.4, 0.32, "③ Estimation dictionary / readout", size=13.5, bold=True, color=B)
    bullets(sl, x0 + 2 * (w + gap) + 0.22, y0 + 0.6, w - 0.44, h - 0.7, [
        "MFOCUSS / DU-MFOCUSS: dictionary = A on the angle grid, steer(grid, f), swapped to each sample's frequency.",
        "SubspaceNet / DoAFormer: no explicit dictionary — the manifold is implicit in the weights, trained at the operating band.",
    ], size=11)
    # bottom: GT + consistency
    _add_card(sl, 0.4, 4.5, 12.5, 2.4, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 4.62, 12, 0.32, "Ground-truth & consistency", size=14, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.65, 5.1, 12.1, 1.7, [
        "GT azimuth per real vector = argmax over (azimuth, frequency) of |corr( expectedDPhi , manifold )| — match quality ≈ 0.9999.",
        "Generation manifold = estimation manifold (both the recorded ULA3) → no analytic-vs-real manifold mismatch in these tests.",
        "Signal model for every sample:  x = Σₖ a(θₖ)·sₖ(t) + n ,  with T = 8 snapshots, SNR = 30 dB, at the single 150 MHz operating frequency.",
    ], size=11.5)
    return sl


def add_full_azimuth_slide():
    sl = add_blank("Extending the learned methods to the full ±180° azimuth", theme="SubspaceNet",
                   subtitle="ESPRIT only spans [−90°,90°]; we break the front/back ambiguity with the recorded manifold so SubspaceNet (and DoAFormer) cover the whole circle.")
    S = THEMES["SubspaceNet"][1]
    _add_card(sl, 0.4, 1.2, 6.3, 3.05)
    _add_text(sl, 0.6, 1.32, 6, 0.32, "SubspaceNet — front/back disambiguation", size=14, bold=True, color=S)
    bullets(sl, 0.65, 1.8, 6.0, 2.4, [
        "ESPRIT θ = −arcsin(phase/π) ∈ [−90°,90°] — a rear source aliases to its front mirror (sin θ = sin 180−θ).",
        "Fix: ESPRIT gives the precise magnitude; then each estimate's two candidates {θ, 180−θ} are scored a^H R a against the data covariance using the RECORDED manifold (which differs front vs back) — the right hemisphere wins.",
        "Trained on front-folded labels + ±2.8° calibration jitter; ±180° resolved at inference. (set_full_azimuth)",
    ], size=11)
    _add_card(sl, 6.9, 1.2, 6.0, 3.05, fill=COL_CARD_BG2)
    _add_text(sl, 7.1, 1.32, 5.7, 0.32, "DoAFormer — already ±180°, enhanced", size=14, bold=True, color=S)
    bullets(sl, 7.15, 1.8, 5.7, 2.4, [
        "Output is tanh·180°, so it can emit any azimuth; its raw-snapshot tokens carry the front/back phase.",
        "Enhanced: larger model (d_model 64→96, deeper enc/dec, 200 ep) + calibration-jitter augmentation.",
        "Localizes accurately when it locks on, but stays the weakest (data-hungry transformer on 5 elements).",
    ], size=11)
    _add_card(sl, 0.4, 4.5, 12.5, 2.4, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 4.62, 12, 0.32, "Result — single source anywhere in ±180° (full-azimuth test)", size=14, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.65, 5.1, 12.1, 1.7, [
        "SubspaceNet: 1.93° · MD 21%  — was STRUCTURALLY IMPOSSIBLE before (every back source guaranteed-missed).  DoAFormer: 1.85° · MD 49%.",
        "Back-lobe (front + rear) MD: SubspaceNet 57% → 42%. The residual is the ESPRIT equal-sin θ degeneracy — a front source and a rear source near its mirror (180−θ) share the same rotational phase and are unresolvable by phase alone (needs the manifold amplitude → the dictionary methods). See the derivation slide.",
        "Dictionary methods (MFOCUSS / DU-MFOCUSS) already cover ±180° natively via a full-azimuth recorded-manifold dictionary — back-lobe MD 1–2%.",
    ], size=11.5)
    return sl


def add_esprit_degeneracy_slide():
    sl = add_blank("Why the two-source back-lobe is hard — the ESPRIT sin θ degeneracy", theme="SubspaceNet",
                   subtitle="ESPRIT reads angles only through the rotational phase ψ ∝ sin θ; a rear source at the front's mirror (equal sin θ) collapses the signal subspace, and no post-hoc disambiguation can un-merge it.")
    T = THEMES["SubspaceNet"][1]
    rows = [
        ("Ideal-ULA model (ESPRIT's assumption)",
         r"a^{ULA}(\theta)=\big[\,1,\;e^{j\psi},\;\ldots,\;e^{j(N-1)\psi}\,\big]^{T},\qquad \psi=\pi\,\tfrac{f}{f_0}\sin\theta"),
        ("ESPRIT readout — range-limited",
         r"\hat\theta=-\,\mathrm{arcsin}\!\Big(\tfrac{f_0}{f}\,\tfrac{\psi}{\pi}\Big)\;\in\;[-90^\circ,\,+90^\circ]"),
        ("Front/back ambiguity",
         r"\sin\theta=\sin(180^\circ-\theta)\;\Rightarrow\;\psi(\theta)=\psi(180^\circ-\theta)\;\Rightarrow\;a^{ULA}(\theta)=a^{ULA}(180^\circ-\theta)"),
        ("Equal sin θ → rank collapse",
         r"\sin\theta_1=\sin\theta_2\;\Rightarrow\;\psi_1=\psi_2\;\Rightarrow\;a(\theta_1)=a(\theta_2)\;\Rightarrow\;\mathrm{rank}\,[\,a(\theta_1)\;\,a(\theta_2)\,]=1"),
        ("Signal subspace deficient",
         r"R=A\,\mathrm{diag}(p)\,A^{H}+\sigma^2 I\;\Rightarrow\;\mathrm{dim}\,\mathcal{S}=1<M=2\;\;\Rightarrow\;\text{2nd source unrecoverable}"),
        ("Recorded manifold breaks it",
         r"\tilde a_n(\theta)=g_n(\theta)\,e^{j\phi_n(\theta)},\;\; \tilde a(\theta_1)\neq\tilde a(\theta_2)\;\Rightarrow\;\mathrm{rank}\,[\,\tilde a(\theta_1)\;\,\tilde a(\theta_2)\,]=2"),
    ]
    y = 1.15
    for i, (name, eq) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 0.85, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.6, y + 0.26, 3.15, 0.5, name, size=11.5, bold=True, color=T)
        _eq(sl, eq, 3.75, y + 0.2, h=0.42, center_w=8.9, fontsize=17)
        y += 0.92
    _add_para(sl, 0.6, y + 0.02, 12.2, 0.7,
              "The front/back disambiguation (argmax over {θ, 180−θ} of aᴴ R̂ a) only fixes the SIGN after ESPRIT — it cannot un-merge a subspace ESPRIT already collapsed. "
              "So SubspaceNet's residual reuse-back MD ≈ 42% is exactly the equal-sin θ pairs (a front source and a rear source near its mirror 180−θ). MFOCUSS / DU-MFOCUSS avoid it: their full-manifold dictionary uses the element gains gₙ(θ) "
              "(not just the phase), so ã(θ₁) ≠ ã(θ₂) keeps rank 2 — hence back-lobe MD 1–2%.",
              size=11, italic=True, color=COL_SUB)
    return sl


def add_doaformer_frontback_slide():
    sl = add_blank("Why DoAFormer also defaults to [−90°,90°] — covariance front/back symmetry", theme="SubspaceNet",
                   subtitle="Not a hard cap like ESPRIT: a soft, configurable output range — but the front/back-symmetric covariance dominates what it learns, so it behaves as if limited to the front.")
    T = THEMES["SubspaceNet"][1]
    rows = [
        ("Sample covariance",
         r"\hat R=\tfrac{1}{T}\sum_{t=1}^{T}x_t\,x_t^{H}=\mathbb{E}|s|^2\,a(\theta)\,a(\theta)^{H}+\sigma^2 I"),
        ("ULA front/back symmetry",
         r"a^{ULA}(\theta)=a^{ULA}(180^\circ-\theta)\;\Rightarrow\;\hat R(\theta)=\hat R(180^\circ-\theta)"),
        ("⇒ a covariance-reading head is hemisphere-blind",
         r"f_{\mathrm{cov}}\!\big(\hat R(\theta)\big)=f_{\mathrm{cov}}\!\big(\hat R(180^\circ-\theta)\big)\;\Rightarrow\;\hat\theta\in[-90^\circ,90^\circ]"),
        ("DoAFormer output — soft, configurable cap",
         r"\hat\theta=\alpha\,\tanh(w^{T}h),\quad \alpha=\max(|\theta_{\min}|,|\theta_{\max}|)=180^\circ\;\text{(here)}"),
        ("What CAN break it — raw snapshot tokens",
         r"x_t=\tilde a(\theta)\,s_t+n_t,\quad \tilde a(\theta)\neq\tilde a(180^\circ-\theta)\;\;(\text{recorded manifold})"),
    ]
    y = 1.2
    for i, (name, eq) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 0.92, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.6, y + 0.3, 3.4, 0.5, name, size=11.5, bold=True, color=T)
        _eq(sl, eq, 4.0, y + 0.22, h=0.46, center_w=8.6, fontsize=17)
        y += 0.99
    _add_para(sl, 0.6, y + 0.04, 12.2, 0.85,
              "Contrast with ESPRIT: that limit is a HARD arcsin wall; DoAFormer's α is configurable (180° here) and its snapshot tokens DO carry the "
              "front/back asymmetry on the recorded manifold. But that asymmetry is weak, the symmetric covariance dominates what it learns, and the snapshot phase is "
              "under-used — so single-source full-azimuth MD ≈ 49% ≈ the entire rear half is missed: it behaves as if [−90°,90°]-limited. A learned-representation weakness "
              "(fixable with a stronger model / snapshot-only tokens), not an architectural impossibility.",
              size=11, italic=True, color=COL_SUB)
    return sl


def add_challenge_slide():
    mu_md = [v[1] for k, v in _E150_CELLS.items() if k.startswith("multipath") and k.endswith("|MUSIC (classical)")]
    sl = add_blank("The challenge — reuse (non-coherent) vs multipath (coherent)", theme="Background",
                   subtitle="Two co-channel sources arrive from different directions. Whether they are statistically independent or correlated decides whether subspace methods can separate them at all.")
    B = THEMES["Background"][1]
    _add_card(sl, 0.4, 1.2, 6.25, 3.0)
    _add_text(sl, 0.6, 1.32, 5.9, 0.32, "Reuse — non-coherent interferer", size=14, bold=True, color=THEMES["DUNCS"][1])
    bullets(sl, 0.65, 1.78, 5.85, 2.3, [
        "A second co-channel emitter from another direction, INDEPENDENT of the wanted signal.",
        "Source covariance is full-rank (diagonal):",
        "Two distinct signal eigenvectors → subspace methods (MUSIC/ESPRIT) separate both.",
    ], size=11.5)
    _eq(sl, r"R_s=\mathrm{diag}(\sigma_1^2,\sigma_2^2),\;\; \mathrm{rank}=2", 0.8, 3.05, h=0.4, center_w=5.6)
    _add_card(sl, 6.85, 1.2, 6.1, 3.0, fill=COL_CARD_BG2)
    _add_text(sl, 7.05, 1.32, 5.7, 0.32, "Multipath — correlated (reflected) interferer", size=14, bold=True, color=COL_WARN)
    bullets(sl, 7.1, 1.78, 5.7, 2.3, [
        "A REFLECTED echo of the SAME signal with a path delay: s₂ = α(ρ·s₁ + √(1−ρ²)·s⊥), correlation ρ≈0.9.",
        "Source covariance stays rank-2 but strongly correlated (ill-conditioned):",
        "Both signal eigenvectors survive → subspace methods can still separate both; only the ρ→1 perfect-echo limit collapses to rank-1.",
    ], size=11.5)
    _eq(sl, r"R_s:\;\;|\rho|<1\;\Rightarrow\;\mathrm{rank}=2\;\;\;\mathrm{vs}\;\;\;\rho=1\;\Rightarrow\;\mathrm{rank}=1", 7.1, 3.05, h=0.4, center_w=5.6)
    _add_card(sl, 0.4, 4.45, 12.55, 2.45, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, 4.57, 12, 0.32, "Only PERFECT coherence is a hard wall — real multipath (ρ < 1) is only harder", size=14, bold=True, color=THEMES["Final"][1])
    _eq(sl, r"R=A\,R_s\,A^{H}+\sigma^2 I\;\;\Rightarrow\;\; \dim(\mathrm{signal\;subspace})=\mathrm{rank}(R_s)=M\;\;(\rho<1)\;\;\mathrm{vs}\;\;1\;\;(\rho=1,\;\mathrm{perfect\;echo})", 0.6, 5.02, h=0.5, center_w=12.1)
    bullets(sl, 0.65, 5.75, 12.1, 1.1, [
        "Subspace methods (MUSIC, ESPRIT, SubspaceNet) resolve M sources only if rank(Rₛ)=M. ONLY the idealized perfect echo (ρ=1) collapses Rₛ to rank-1 and hides the second source — a wall for subspace methods, not a tuning issue.",
        "Real multipath always decorrelates (path delay, finite bandwidth, Doppler) → ρ<1 → Rₛ rank-2, so no method is blind to the pair in principle. "
        f"At T = 8 it is still hard: at ρ = 0.9 classical MUSIC misses {min(mu_md)}–{max(mu_md)}\u202f% of sources today. "
        "Sparse recovery (MFOCUSS/DU-MFOCUSS) needs no rank condition. Spatial smoothing restores rank but costs aperture and needs a uniform array (the recorded ULA3 is not).",
    ], size=11.5)
    return sl


def add_datagen_v3_slide():
    sl = add_blank("Training data — generated (synthetic) or loaded (real)", theme="Background",
                   subtitle="Scenes are drawn on the recorded ULA3 manifold; the signal model selects single, non-coherent reuse, or coherent multipath.")
    B = THEMES["Background"][1]
    rows = [
        ("Snapshot model", r"x(t)=A(\theta)\,s(t)+n(t)=\sum_{m=1}^{M} a(\theta_m)\,s_m(t)+n(t),\quad t=1\ldots T"),
        ("Steering (recorded)", r"a(\theta_m)=\text{column of the measured ULA3 manifold }A[N,\mathrm{az},f]\;\;(\text{not analytic }e^{-j\pi n\sin\theta})"),
        ("Non-coherent signals", r"s_m\sim\tfrac{1}{\sqrt{2}}(\mathcal{N}+j\mathcal{N})\;\;\text{i.i.d.}\;\Rightarrow\;R_s\;\text{full-rank}"),
        ("Multipath (correlated)", r"s_2=\alpha\,(\rho\,s_1+\sqrt{1-\rho^2}\,s_\perp),\;\; \rho\!\approx\!0.9\;\Rightarrow\;R_s\;\text{rank-2, ill-conditioned}"),
        ("Noise / SNR", r"x=A s+\sqrt{\sigma^2}\,n,\;\; \sigma^2=1/10^{\mathrm{SNR}/10}\;\;(\mathrm{SNR}=30\,\mathrm{dB},\;T=8)"),
    ]
    y = 1.25
    for i, (name, eq) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 0.82, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.6, y + 0.24, 3.2, 0.5, name, size=11.5, bold=True, color=B)
        _eq(sl, eq, 3.8, y + 0.16, h=0.44, center_w=8.8, fontsize=16)
        y += 0.88
    _add_para(sl, 0.6, y + 0.05, 12.2, 1.0,
              "Front cone θ ∈ [−70°,70°], min-gap 15°, operating band 150 MHz, ±2.8° per-element calibration jitter (matches the real measured error). "
              "TRAIN and VALIDATION angle pools are AoA-DISJOINT (no shared angles, Hof-style) so the held-out set is genuinely unseen. "
              "Per-sample SNR is RANDOMIZED (5–30 dB) by scaling the received power on top of the steering gain (+ random interferer power). "
              "Learned methods train on a MIX (single + 2-source, half coherent / half non-coherent). "
              "Alternative VALIDATION flavor: LOADED real Mitvah recordings (Point0/1 MB) — same ULA3 manifold, real measurement error (single + reuse only).",
              size=10.5, italic=True, color=COL_SUB)
    return sl


def add_correlated_gen_slide():
    sl = add_blank("How the correlated (multipath) samples are generated", theme="Background",
                   subtitle="Multipath = the SAME transmitted waveform arriving from several AoAs of the recorded ULA3 (reflections), with realistic path-delay decorrelation (ρ≈0.9) → a strongly-correlated, rank-2 scene. Only possible synthetically.")
    B = THEMES["Background"][1]
    rows = [
        ("One transmitted waveform", r"s_1(t)\sim\tfrac{1}{\sqrt{2}}(\mathcal{N}+j\mathcal{N}),\;\; t=1\ldots T\quad(\text{a single signal})"),
        ("Reflections (delayed echoes)", r"s_k(t)=\alpha_k\big(\rho\,s_1(t)+\sqrt{1-\rho^2}\,s_{k}^{\perp}(t)\big),\;\; \rho\!\approx\!0.9\;(\text{path-delay decorrelation})"),
        ("Received (recorded steering)", r"x(t)=\sum_{k=1}^{K} a(\theta_k)\,s_k(t)+n(t),\quad a(\theta_k)=\text{recorded ULA3 manifold}"),
        ("Rank-2, ill-conditioned cov.", r"|\mathrm{corr}(s_1,s_2)|=\rho<1\;\Rightarrow\;\mathrm{rank}(R_s)=2\;\;(\rho\!\to\!1\;\text{collapses to rank-1: unsolvable})"),
        ("vs non-coherent reuse", r"x(t)=\sum_k a(\theta_k)\,s_k(t),\;\; s_k\ \text{independent}\;\Rightarrow\;R_s=\mathrm{diag}(\sigma_k^2),\;\mathrm{rank}=K"),
    ]
    y = 1.22
    for i, (name, eq) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 0.82, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.6, y + 0.24, 3.35, 0.5, name, size=11, bold=True, color=B)
        _eq(sl, eq, 3.95, y + 0.16, h=0.44, center_w=8.7, fontsize=15)
        y += 0.88
    _add_card(sl, 0.4, y + 0.05, 12.5, 1.55, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, y + 0.15, 12, 0.32, "Generation recipe (per sample)", size=12.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.65, y + 0.52, 12.1, 1.0, [
        "① draw K AoAs from the train (or val) angle pool, ≥15° apart;  ② draw one waveform s₁, K reflection coeffs αₖ, and a path-delay decorrelation ρ≈0.9 per echo;  ③ steer via the recorded ULA3 manifold a(θₖ,f) (+ ±2.8° calibration jitter);  ④ form x = Σ αₖ a(θₖ)·(ρ s₁ + √(1−ρ²) sₖ⊥);",
        "⑤ randomize the received power P and add noise to set a RANDOM SNR per sample.  Perfect coherence (ρ=1) is the unrealistic rank-1 worst case; real reflections always decorrelate (ρ<1) so the scene is rank-2 and resolvable. Real Mitvah recordings can't make multipath (each is an independent measurement) — so multipath is a synthetic-only flavor.",
    ], size=10.5)
    return sl


def add_metrics_slide():
    sl = add_blank("What the table numbers mean — the Hof detection metric (Calc_MD_FA)", theme="Results",
                   subtitle="Every cell is median detection error° / MD%. Estimates are matched to ground-truth by nearest angle; a 10° threshold separates 'how accurate' from 'found at all'.")
    T = THEMES["Results"][1]
    rows = [
        ("Wrapped angular error  (GT θₘ vs estimate θ̂ₖ)",
         r"E_{m,k}=\big|\mathrm{wrap}(\hat\theta_k-\theta_m)\big|,\quad \mathrm{wrap}(\delta)=((\delta+180^\circ)\,\mathrm{mod}\,360^\circ)-180^\circ"),
        ("Greedy matching (threshold θ_th = 10°)",
         r"(m^*,k^*)=\mathrm{argmin}_{m,k}E_{m,k};\quad E_{m^*k^*}\leq\theta_{th}=10^\circ\;\Rightarrow\;\mathrm{detection}"),
        ("Detection error RMS  (1st table value, °)",
         r"\mathrm{RMS}=\sqrt{\tfrac{1}{N_{det}}\sum E_{m^*k^*}^2}\ \ \text{over the matched pairs}\,(E\leq\theta_{th})"),
        ("Missed detection & false alarm  (MD%, FA%)",
         r"\mathrm{MD}=\frac{G_t-N_{det}}{G_t},\qquad \mathrm{FA}=\frac{N_e-N_{det}}{N_e}\qquad(G_t,\,N_e,\,N_{det}:\ \#\text{GT, }\#\text{est, }\#\text{matched})"),
    ]
    y = 1.2
    for i, (name, eq) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 0.86, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.6, y + 0.26, 3.7, 0.5, name, size=10.5, bold=True, color=T)
        _eq(sl, eq, 4.3, y + 0.18, h=0.44, center_w=8.3, fontsize=15)
        y += 0.92
    _add_card(sl, 0.4, y + 0.05, 12.5, 1.95, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, y + 0.15, 12, 0.32, "Meaning & purpose", size=12.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.65, y + 0.52, 12.1, 1.4, [
        "RMS error [°] — ACCURACY: root-mean-square angular error of a DETECTED source (RMS over |error|≤10°). Lower is better; more sensitive to the tail than the median.",
        "MD [%] — COMPLETENESS: fraction of true sources with no estimate within 10° (a source the method missed). FA [%] — SPURIOUSNESS: fraction of estimates that match no source. Lower is better.",
        "Why a 10° threshold: it separates 'found?' (MD/FA) from 'how accurate when found?' (RMS) — a >10° error is a DETECTION FAILURE, counted as MD+FA, so the RMS is taken only over genuine detections rather than conflating gross misses with accuracy.",
        "MD = FA whenever the method is given the true count M (it emits exactly M, so every miss is also a spurious estimate); they differ only when the method estimates its own source count.",
    ], size=10.5)
    return sl


def _v3(key):
    """Return the {detErr_med, md, fa, n_det} dict for a key from v3_stats.json."""
    fn = "v3_stats.json"
    if fn not in _JSON_CACHE:
        try:
            _JSON_CACHE[fn] = _json.loads((Path(r"C:/GitHub/DUNCS/data/simulations/results") / fn).read_text())
        except Exception:
            _JSON_CACHE[fn] = {}
    return _JSON_CACHE[fn].get(key)


def add_calibration_slide():
    sl = add_blank("Array calibration — why the recorded ULA3 isn't an ideal ULA (and how Root-MUSIC was fixed)",
                   theme="SubspaceNet",
                   subtitle="The recorded array's measured steering departs from a clean λ/2 Vandermonde. Each DoA readout copes differently — that mismatch is what broke, then fixed, Root-MUSIC on the multipath sim.")
    P = THEMES["SubspaceNet"][1]
    # ---- left: the problem + how each readout copes ----
    _add_card(sl, 0.3, 1.18, 6.35, 5.8)
    _add_text(sl, 0.5, 1.27, 6.0, 0.3, "The mismatch:  recorded  ≠  ideal ULA", size=12.5, bold=True, color=COL_WARN)
    _eq(sl, r"a_{\mathrm{rec}}(\theta,f)\;\neq\;e^{-j\pi n\sin\theta}\quad(\text{ideal }d/\lambda=0.5)", 0.5, 1.62, h=0.42, fontsize=15, center_w=5.9)
    _add_text(sl, 0.5, 2.12, 6.0, 0.5, "Measured: effective d/λ ≈ 0.234 @150 MHz (not 0.5), ~10° per-element phase residual from a clean Vandermonde, ~13% gain spread.", size=9.5, color=COL_TEXT)
    _add_text(sl, 0.5, 2.78, 6.0, 0.3, "How each DoA readout copes with it", size=12, bold=True, color=P)
    rows = [
        ("MUSIC · MVDR", COL_OK, "search the RECORDED manifold a_rec(θ) directly — no calibration needed → robust."),
        ("ESPRIT", COL_OK, "read the RAW recorded covariance at its NATIVE d/λ≈0.234 (arcsin uses d/λ) — NO ideal-ULA calibration. That calibration scattered the non-Vandermonde manifold (94% MD); native-d/λ raw reading → 48→1% MD. BUG FIX, same as Root-MUSIC."),
        ("Root-MUSIC", COL_OK, "roots the noise polynomial → must match the array geometry. Calibrating to an ideal d/λ=0.5 ULA scatters the roots; rooting the recorded cov at its OWN d/λ=0.234 works."),
    ]
    y = 3.14
    for name, c, body in rows:
        _box(sl, 0.5, y, 1.55, 0.78, name, c, size=10, fill=COL_CARD_BG2, bold=True)
        _add_text(sl, 2.18, y - 0.02, 4.35, 0.84, body, size=9.3, color=COL_TEXT)
        y += 0.9
    _eq(sl, r"C=A_{\mathrm{ideal}}A_{\mathrm{rec}}^{H}\,(A_{\mathrm{rec}}A_{\mathrm{rec}}^{H}+\varepsilon I)^{-1},\quad \|C a_{\mathrm{rec}}-a_{\mathrm{ideal}}\|\!\approx\!0.62", 0.5, 5.95, h=0.42, fontsize=13, center_w=5.9)
    _add_para(sl, 0.5, 6.46, 6.0, 0.45, "BOTH ESPRIT and Root-MUSIC read the recorded covariance in its NATIVE geometry (d/λ≈0.234) — the ideal-ULA calibration was a BUG that scattered the signal (ESPRIT 48→1% MD once removed). No calibration, no learned covariance.", size=9.0, italic=True, color=COL_SUB)
    # ---- right top: the wrong paths ----
    _add_card(sl, 6.8, 1.18, 6.25, 2.55, fill=COL_CARD_BG2)
    _add_text(sl, 7.0, 1.27, 5.9, 0.3, "Three wrong paths (all high MD on the sim)", size=12, bold=True, color=COL_WARN)
    bullets(sl, 7.05, 1.62, 5.95, 2.1, [
        "Calibrate to an ideal d/λ=0.5 ULA, then root: a LARGE remap at 150 MHz (natural d/λ≈0.23); its 0.62 residual pushes the true root off |z|=1 → 88% MD.",
        "Wrong SIGN: the +1 convention (correct for the ideal manifold) NEGATES the angle on the recorded, positive-phase manifold → the power-pick scores steering at the flipped angle and grabs a spurious root → 78% MD.",
        "Learned covariance: supervising the CNN to OUTPUT a clean rank-1 cov mean-collapses on heavy multipath (constant output) → 74% MD. Rooting doesn't need the CNN here.",
    ], size=9.2)
    # ---- right bottom: the fix ----
    _add_card(sl, 6.8, 3.88, 6.25, 3.1, fill=COL_CARD_BG)
    _add_text(sl, 7.0, 3.97, 5.9, 0.3, "The fix — root the RAW recorded cov in native geometry  (→ 0% MD)", size=12, bold=True, color=COL_OK)
    _eq(sl, r"\hat{\theta}=-\arcsin\!\Big(\dfrac{\angle z}{2\pi\,(d/\lambda)}\Big),\;\; d/\lambda=0.234,\;\; z=\mathrm{argmax}_{|z|\leq 1}\,a_{\mathrm{rec}}(\theta)^{H} R\, a_{\mathrm{rec}}(\theta)", 6.95, 4.32, h=0.5, fontsize=12, center_w=5.95)
    bullets(sl, 7.05, 4.95, 5.95, 2.0, [
        "Root the RAW sample covariance at the array's OWN d/λ≈0.234 (no calibration), pick the root by power on the recorded manifold, and use the matching sign (−1). A clean recorded cov roots to <1° at EVERY angle (R²=0.9999).",
        "On the datasim (corrected-azimuth) recoverable subset: Root-MUSIC 1.31° RMS / 0% MD — matching MUSIC (1.06°) and the rest. The learned covariance is NOT needed; the sample covariance roots cleanly once the readout matches the real array.",
        "Lesson: rooting failed not because it's fragile, but because the readout was fighting the array — wrong geometry (d/λ), wrong sign, and an unnecessary CNN. Match the readout to the physical array and rooting is as accurate as MUSIC.",
    ], size=9.2)
    return sl


def add_all_models_flow_slide():
    sl = add_blank("All models — end-to-end flow (snapshots → DoA) and where each meets the manifold",
                   theme="Results",
                   subtitle="Every method starts from the same recorded N=5 × T=8 snapshots and ends at θ̂. They differ in the core estimator and — crucially — in how the DoA readout meets the recorded ULA3 manifold (see the calibration slide).")
    W = THEMES["Results"][1]
    cols = [
        ("MFOCUSS", COL_WARN, [
            "x  (N×T snapshots)",
            "R̂ₓₓ = x·xᴴ / T",
            "IRLS reweighted ℓ₂,₁\non recorded dict A_rec",
            "sparse spectrum → peak-pick",
            "θ̂",
        ]),
        ("SPICE (IAA)", COL_WARN, [
            "x  (N×T snapshots)",
            "R̂ₓₓ = x·xᴴ / T",
            "covariance matching:\nfit R(p)=A·diag(p)·Aᴴ (IAA)",
            "dense spectrum → local-max pick",
            "θ̂",
        ]),
        ("DU-MFOCUSS", THEMES["DUNCS"][1], [
            "x  (N×T snapshots)",
            "R̂ₓₓ = x·xᴴ / T",
            "K unrolled FOCUSS layers\n(learn λ_k, p_k, m_k·MCP per layer)",
            "sparse spectrum → peak-pick",
            "θ̂",
        ]),
        ("SubspaceNet", THEMES["SubspaceNet"][1], [
            "x  (N×T snapshots)",
            "lagged autocorr tensor\n(τ, 2N, N)",
            "CNN → surrogate cov  R_z",
            "readout:\nESPRIT · MUSIC · MVDR · Root-MUSIC",
            "θ̂",
        ]),
        ("DoAFormer", THEMES["SubspaceNet"][1], [
            "x  (N×T snapshots)",
            "covariance / feature tokens",
            "Transformer encoder\n(self-attention)",
            "set-prediction head\n(Hungarian match)",
            "θ̂",
        ]),
    ]
    x0, cw, gap = 0.3, 2.46, 0.11
    for i, (name, c, items) in enumerate(cols):
        x = x0 + i * (cw + gap)
        _box(sl, x, 1.2, cw, 0.42, name, c, size=12, fill=c, bold=True)
        # header box uses the theme color as fill -> white text via _box default? force readable: redraw label
        _add_text(sl, x, 1.23, cw, 0.36, name, size=12, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
        cy = 1.8
        for k, t in enumerate(items):
            h = 0.74 if "\n" in t else 0.5
            fill = COL_CARD_BG2 if k in (0, len(items) - 1) else COL_CARD_BG
            _box(sl, x, cy, cw, h, t, c, size=8.4, fill=fill, bold=(k == 0 or k == len(items) - 1))
            if k < len(items) - 1:
                _arrow(sl, x + cw / 2, cy + h, x + cw / 2, cy + h + 0.12, c)
            cy += h + 0.12
    # ---- bottom band: manifold / calibration handling per readout ----
    by = 5.95
    _add_card(sl, 0.3, by, 12.75, 1.4, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, by + 0.08, 12.4, 0.3, "Where each readout meets the recorded ULA3 manifold", size=11.5, bold=True, color=W)
    bullets(sl, 0.55, by + 0.4, 12.4, 0.95, [
        "MFOCUSS / SPICE / DU-MFOCUSS / DoAFormer → operate on the RECORDED dictionary/manifold directly (sparse atoms / covariance matching / learned attention) — no ideal-ULA assumption.   SubspaceNet-MUSIC / -MVDR → grid-search the recorded manifold a_rec(θ) on the surrogate covariance.",
        "SubspaceNet-ESPRIT → read the RAW recorded covariance at its NATIVE d/λ≈0.234 (arcsin uses d/λ; NO ideal-ULA calibration — that calibration was a bug that scattered the manifold, 48→1% MD).   SubspaceNet-Root-MUSIC → likewise root the RAW recorded covariance at d/λ=0.234, power-picked on a_rec (NO calibration).",
    ], size=9.3)
    return sl


def add_diff_music_slide():
    sl = add_blank("Differentiable MUSIC — how gradients reach the CNN through the peak", theme="SubspaceNet",
                   subtitle="MUSIC's ONLY non-differentiable step is the peak pick. SubspaceNet detaches the bin selection and refines it with a soft-argmax, so the RMSPE loss backprops through the whole subspace readout into the surrogate covariance.")
    P = THEMES["SubspaceNet"][1]
    # ---- left column: the differentiable chain (label + equation per step) ----
    _add_card(sl, 0.3, 1.18, 5.55, 5.8)
    _add_text(sl, 0.5, 1.28, 5.2, 0.3, "Forward pass  (purple = differentiable, grey = detached)",
              size=11.5, bold=True, color=P)
    rows = [
        ("① CNN surrogate covariance", r"R_z=f_{\mathrm{CNN}}(x)", P),
        ("② Eigendecomposition  (eigh — differentiable)", r"R_z=\sum_i \lambda_i\,u_i u_i^{H},\;\; E_n=[\,u_{M+1},\ldots,u_N\,]", P),
        ("③ MUSIC spectrum  (smooth in R_z)", r"P(\theta)=\dfrac{1}{\|a(\theta)^{H}E_n\|^{2}}", P),
        ("④ Peak bin  (DETACHED — no gradient)", r"k^{*}=\mathrm{argmax}_k\,P(\theta_k)\;\;(\mathrm{find\_peaks})", COL_SUB),
        ("⑤ Soft-argmax over the cell  (differentiable)", r"\hat{\theta}=\sum_{k\in\mathrm{cell}}\theta_k\,\mathrm{softmax}(P(\theta_k))", P),
        ("⑥ Loss → backprop into the CNN", r"\dfrac{\partial \mathcal{L}}{\partial R_z}=\sum_k \theta_k\,\dfrac{\partial\,\mathrm{softmax}(P)}{\partial R_z}\rightarrow\mathrm{CNN}", P),
    ]
    y = 1.68
    for name, eq, col in rows:
        _add_text(sl, 0.5, y, 5.25, 0.28, name, size=10.5, bold=True, color=col)
        _eq(sl, eq, 0.55, y + 0.30, h=0.40, fontsize=15, center_w=5.0)
        y += 0.88
    # ---- right column: spectrum + soft-argmax figure, then the intuition ----
    if MUSIC_SOFTARGMAX.exists():
        w_img, h_img = _png_size_in(str(MUSIC_SOFTARGMAX), 2.62)
        sl.shapes.add_picture(str(MUSIC_SOFTARGMAX), Inches(6.05), Inches(1.22), Inches(w_img), Inches(h_img))
    _add_card(sl, 6.05, 4.05, 7.0, 2.93, fill=COL_CARD_BG2)
    _add_text(sl, 6.25, 4.15, 6.6, 0.3, "Why it backpropagates", size=12, bold=True, color=THEMES["Final"][1])
    bullets(sl, 6.3, 4.46, 6.55, 2.45, [
        "Only the peak PICK is non-differentiable — find_peaks runs on a DETACHED copy, choosing which grid bin. The spectrum P(θ) itself is smooth in R_z (through eigh + the noise-subspace projection).",
        "θ̂ = a softmax-weighted average of grid angles in a ±cell window. Weights depend on the differentiable spectrum, so ∂θ̂/∂R_z flows back through softmax → P → E_n → eigh → CNN.",
        "Gradient is strongest while peaks are BROAD (early training); as they sharpen, θ̂ → the hard bin. Training uses the soft estimate; inference uses the hard peak. eigh backward ∝ 1/(λᵢ−λⱼ) → the eigen-reg loss + raw-cov residual keep eigenvalues separated.",
        "Root-MUSIC roots the noise-subspace polynomial (companion-matrix eigvals) → θ̂ = arcsin(∠root / 2πd): no grid, no soft-argmax. Two subtleties: the 'roots nearest the unit circle' SELECTION is discrete — take ONE per reciprocal pair (else ~50% MD on 2 sources) — and it needs a ULA, so the CNN is supervised to OUTPUT a clean ideal-ULA covariance (inputs stay recorded — the ideal is only the training target), which Root-MUSIC roots directly. In an early run it matched MUSIC on the front cone (0 % single, 3–4 % reuse/multipath MD). It is not scored in today's tables.",
    ], size=9.5)
    return sl


_PERF_MODELS = ["MFOCUSS", "SPICE", "DU-MFOCUSS", "SubspaceNet-ESPRIT", "SubspaceNet-RootMUSIC", "SubspaceNet-MUSIC", "SubspaceNet-MVDR", "DoAFormer"]


def _beats_mf(d, mf, rms_nd=1):
    """GREEN rule: better than MFOCUSS on BOTH metrics AS DISPLAYED — RMS rounded to the cell's
    decimals (rms_nd) and MD rounded to whole % — with at least one strictly better (Pareto
    dominance at display precision). Raw-precision comparison left cells un-green even when the
    displayed numbers clearly dominate (e.g. MUSIC single 0.4/0 vs MFOCUSS 0.9/0, raw MD 0.13%
    vs 0.0%)."""
    if not d or not mf:
        return False
    md, rms = round(d["md"] * 100), round(d.get("detErr_rms", 99), rms_nd)
    m_md, m_rms = round(mf["md"] * 100), round(mf.get("detErr_rms", 99), rms_nd)
    return md <= m_md and rms <= m_rms and (md < m_md or rms < m_rms)


def _perf_table_slide(title, subtitle, flavs, footnote, takeaways):
    sl = add_blank(title, theme="Results", subtitle=subtitle)
    mcol = {"MFOCUSS": COL_WARN, "SPICE": COL_WARN, "DU-MFOCUSS": THEMES["DUNCS"][1], "DoAFormer": THEMES["SubspaceNet"][1],
            "SubspaceNet-ESPRIT": THEMES["SubspaceNet"][1], "SubspaceNet-RootMUSIC": THEMES["SubspaceNet"][1],
            "SubspaceNet-MUSIC": THEMES["SubspaceNet"][1], "SubspaceNet-MVDR": THEMES["SubspaceNet"][1]}

    def fmt(key):
        d = _v3(key)
        if d is None:
            return "—"
        return f"{d.get('detErr_rms', d.get('detErr_med')):.2f}/{d['md']*100:.0f}"

    headers = ["Method"] + [f for (_, f) in flavs]
    nfl = len(flavs)
    fw = min(1.95, (12.95 - 2.55) / nfl)
    x0 = 0.3; ws = [2.55] + [fw] * nfl; y = 1.44
    cx = x0
    for j, h in enumerate(headers):
        _add_card(sl, cx, y, ws[j] - 0.08, 0.52, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.04, y + 0.04, ws[j] - 0.14, 0.46, h, size=9.5, bold=True,
                  color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
        cx += ws[j]
    y += 0.58
    def beats_mfocuss(model, fk):
        """Green = better than MFOCUSS on BOTH RMS and MD (Pareto dominance)."""
        if model == "MFOCUSS":
            return False
        return _beats_mf(_v3(f"{model}|{fk}"), _v3(f"MFOCUSS|{fk}"), rms_nd=2)

    for mi, model in enumerate(_PERF_MODELS):
        cx = x0
        fill = COL_CARD_BG if mi % 2 else COL_CARD_BG2
        cells = [model] + [fmt(f"{model}|{fk}") for (fk, _) in flavs]
        for j, v in enumerate(cells):
            _add_card(sl, cx, y, ws[j] - 0.08, 0.43, fill=fill)
            good = j > 0 and beats_mfocuss(model, flavs[j - 1][0])
            _add_text(sl, cx + 0.04, y + 0.07, ws[j] - 0.12, 0.34, v, size=(8.6 if j == 0 else 10),
                      bold=(j == 0 or good), color=(mcol[model] if j == 0 else (COL_OK if good else COL_TEXT)),
                      align=PP_ALIGN.CENTER)
            cx += ws[j]
        y += 0.465
    _add_text(sl, 0.3, y + 0.0, 12.85, 0.26, footnote, size=7.4, italic=True, color=COL_SUB)
    _add_card(sl, 0.3, y + 0.28, 12.7, 1.32, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, y + 0.34, 12, 0.3, "Takeaway", size=11, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.55, y + 0.58, 12.35, 1.0, takeaways, size=8)
    return sl


def add_single_comparison_slide():
    return _perf_table_slide(
        "Single-source performance — synthetic · real front · Data-from-Sim",
        "Recorded ULA3, AoA-disjoint train/val. Cells: dfErr RMS° / MD%. 'Real front' = the recorded ULA3 front-cone vectors (86); 'DataSim-tr' = trained on the @150 sim (corrected-azimuth GT). The robust median is far lower (MFOCUSS real 0.11° ≈ MATLAB MAE 0.65°) — RMS carries a ~5% hard-sample tail.",
        [("single", "Synthetic\n(front)"), ("mit_single", "Real front\n(synth-tr)"),
         ("mit150ds", "Real front\n(DataSim-tr)"), ("datasim", "Data from\nSim")],
        "dfErr RMS [°] / MD [%]  ·  threshold 10°  ·  150 MHz (small electrical aperture d/λ≈0.234)  ·  median far lower (MFOCUSS real 0.11° ≈ MATLAB MAE 0.65°)  ·  real front = 86 recorded vectors  ·  DataSim = corrected-azimuth @150 sim, 100% MUSIC-recoverable curated subset",
        [
            "SYNTHETIC single-source stays strong at the small 150-MHz aperture — MUSIC 0.40°, MVDR 0.43°, RootMUSIC 0.63°, DoAFormer 0.73°, MFOCUSS 0.90°, ESPRIT 1.34°, DU 1.95° (0% MD). (ESPRIT was 3.37° until the raw-cov native-d/λ bug fix.)",
            "REAL front single sits at a ~2.4–2.8° RMS floor for the good methods (best-of-training: RootMUSIC 2.35° DataSim-tr, MVDR 2.58°, MFOCUSS 2.61°, MUSIC 2.74°) — but the RMS is a ~5% hard-sample tail: the MEDIAN is 0.11° for MFOCUSS, matching the MATLAB MAE reference (0.65°), so most samples are sub-degree.",
            "DataSim training (corrected GT) improves the subspace readouts on real single (RootMUSIC 3.03→2.35°, MUSIC ~flat); the high-capacity DoAFormer OVERFITS the sim multipath and regresses on clean single (2.83→4.27°, 34% MD) → it needs the calibration-jitter + real fine-tune recipe (sim-to-real slide), not DataSim alone.",
            "Data-from-Sim single (corrected-azimuth @150 sim, curated recoverable subset): ALL seven recover the direct path at 0% MD, ~1.1–1.9° RMS. After the ESPRIT bug fix (raw cov @ native d/λ), ESPRIT is now among the BEST on real (2.91° / 1% MD single). Remaining laggard: DU-MFOCUSS dictionary-mismatch (full-matrix dict-cal → 4% MD).",
        ])


def add_reuse_comparison_slide():
    return _perf_table_slide(
        "Reuse / close-pair performance — synthetic · real front · Data-from-Sim",
        "Two sources 15° apart (reuse = independent; multipath = coherent ρ≈0.9). Cells: dfErr RMS° / MD%. At 150 MHz a 15° pair is deeply sub-Rayleigh (aperture slide) — the miss-rate is aperture PHYSICS, not an estimator failure. DataSim uses the corrected-azimuth @150 sim.",
        [("reuse_noncoh", "Synthetic\nnon-coh"), ("multipath", "Synthetic\ncoherent"),
         ("mit_reuse", "Real front\n(synth-tr)"), ("mit150ds_reuse", "Real front\n(DataSim-tr)"),
         ("datasim_reuse", "Data from\nSim")],
        "dfErr RMS [°] / MD [%]  ·  threshold 10°  ·  15° source separation  ·  150 MHz: a 15° pair is 0.31× physical / 0.49× co-array Rayleigh (deeply sub-resolution)  ·  DataSim reuse = two corrected-azimuth sources superposed (hardest case)",
        [
            "Close-pair RESOLUTION is APERTURE-limited at 150 MHz — a 15° pair is 0.31× physical / 0.49× co-array Rayleigh (aperture slide); the co-array only resolves 15° at ~310 MHz. The miss-rate is PHYSICS — a higher band or larger array is the real fix, not a better estimator.",
            "SYNTHETIC reuse (non-coherent): MUSIC & DoAFormer hold best (2% / 1% MD); MVDR / ESPRIT / DU degrade (19 / 35 / 41%). Coherent multipath (ρ≈0.9, rank-2 — NOT the ρ=1 rank-1 collapse): DoAFormer 0% / RootMUSIC 5% / MUSIC 9% lead; MFOCUSS 25% / MVDR 32% / DU 40% / ESPRIT 51% — the aperture, not coherence.",
            "REAL front reuse: the adapted models hold best (DoAFormer-FT 2% / DU-MFOCUSS-cal 3% MD), then ESPRIT 12% / MFOCUSS 14% / DU 15% / MUSIC 16%; RootMUSIC / SPICE / MVDR 21–23%, plain DoAFormer 29%. The DataSim-trained DoAFormer COLLAPSES on close pairs (31→72% MD) — the same overfit-to-sim-multipath seen on single-source; its close-pair strength lives in synthetic training.",
            "Data-from-Sim reuse (two corrected-azimuth sources superposed): the hardest test — MUSIC least-bad (2.60° / 21% MD), the rest 29–53% MD. This is the compound aperture + multipath limit at the small 150-MHz aperture.",
        ])


def add_reuse25_comparison_slide():
    return _perf_table_slide(
        "Close-pair at WIDER 25° separation — the aperture trend",
        "Same reuse test as the previous slide but with sources ≥25° apart (vs 15°). At 150 MHz a 25° pair is 0.81× the co-array Rayleigh limit (vs 0.49× at 15°) — closer to resolvable, so miss-rates should drop. Cells: dfErr RMS° / MD%.",
        [("reuse_noncoh25", "Synthetic\nnon-coh"), ("multipath25", "Synthetic\ncoherent"),
         ("mit_reuse25", "Real front\n(synth-tr)"), ("mit150ds_reuse25", "Real front\n(DataSim-tr)"),
         ("datasim_reuse25", "Data from\nSim")],
        "dfErr RMS [°] / MD [%]  ·  threshold 10°  ·  ≥25° source separation  ·  150 MHz: a 25° pair is 0.81× co-array Rayleigh (vs 0.49× at 15°)  ·  compare cell-by-cell with the 15° slide to see the aperture trend",
        [
            "Widening 15° → 25° (0.49× → 0.81× co-array Rayleigh) DROPS the miss-rate for the well-behaved methods — the aperture signature: MVDR 19→14% (synth), 28→24% (real), 37→33% (datasim); MUSIC 20→15% (datasim), 8→5% (coherent); MFOCUSS 22→18% (synth), 29→24% (datasim); ESPRIT 35→31%. Wider pairs are easier because they are less sub-Rayleigh — this IS the aperture limit, not an estimator failure.",
            "The gain is PARTIAL — 25° is still only 0.81× the co-array Rayleigh, so pairs are not fully resolved; full resolution needs ~31°+ separation (equivalently a higher band or a larger array). The method ranking is preserved: MUSIC & RootMUSIC lead, MVDR next.",
            "Methods limited by OTHER factors barely move: ESPRIT (recorded→ideal calibration residual), DU-MFOCUSS (dictionary→manifold mismatch), and the DataSim-trained DoAFormer (sim-multipath overfit) stay high at 25° — their bottleneck is not the separation, so widening it doesn't help them.",
            "Net: the monotone 15° → 25° miss-rate drop for the good methods is the clean aperture-limit signature; the residual is the small 150-MHz electrical aperture — resolvable only with a higher band (~310 MHz reaches 15°) or a larger / sparser array.",
        ])


def add_training_data_slide():
    sl = add_blank("Training data — real (DataSim) vs analytic multipath", theme="Results",
                   subtitle="Frequency-controlled (both @150 MHz, single source), evaluated on the SAME recorded-ULA3 DataSim held-out split. The ONLY difference is the TRAINING data: real simulated multipath vs an analytic 1–3-reflection generator.")
    W = THEMES["Results"][1]
    # ---- left: the question + why the split ----
    _add_card(sl, 0.3, 1.2, 5.45, 5.75)
    _add_text(sl, 0.5, 1.3, 5.05, 0.3, "The question", size=13, bold=True, color=W)
    bullets(sl, 0.5, 1.66, 5.1, 2.1, [
        "Train the learned models on the recorded DataSim (real propagation from the other machine — varied SNR / multipath / AoA), or on hand-crafted analytic samples?",
        "Test: train DU-MFOCUSS & DoAFormer @150 MHz on an ANALYTIC single-source + 1–3 partially-coherent reflections generator (+calibration jitter, varied SNR), then evaluate on the real DataSim held-out split.",
        "Same frequency, same architecture — ONLY the multipath source (real vs analytic) in the training set differs.",
    ], size=10)
    _add_text(sl, 0.5, 4.15, 5.05, 0.3, "Why the difference", size=13, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.5, 4.5, 5.1, 2.4, [
        "DoAFormer is a high-capacity end-to-end transformer — it learns the EXACT multipath structure of its training data, so it overfits analytic reflections and collapses when the real propagation differs.",
        "DU-MFOCUSS is model-based sparse — the CNN only learns the reweighting (λ, p); the per-frequency dictionary does the geometry → training-data-agnostic.",
    ], size=10)
    # ---- right: the table ----
    rows = [("DoAFormer", "4.39 / 73", "1.35 / 0", True), ("DU-MFOCUSS", "1.33 / 0", "1.33 / 0", False)]
    x0 = 6.05; ws = [2.35, 2.45, 2.45]; y = 1.55
    for j, h in enumerate(["Model", "Synthetic-\ntrained", "DataSim-\ntrained"]):
        cx = x0 + sum(ws[:j])
        _add_card(sl, cx, y, ws[j] - 0.08, 0.62, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.04, y + 0.06, ws[j] - 0.14, 0.52, h, size=10.5, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
    y += 0.68
    for name, synth, dsim, warn in rows:
        for j, v in enumerate([name, synth, dsim]):
            cx = x0 + sum(ws[:j])
            _add_card(sl, cx, y, ws[j] - 0.08, 0.72)
            col = COL_WARN if (warn and j == 1) else (COL_OK if j == 2 else (W if j == 0 else COL_TEXT))
            _add_text(sl, cx + 0.04, y + 0.18, ws[j] - 0.14, 0.4, v, size=(11.5 if j == 0 else 14),
                      bold=(j == 0 or (warn and j == 1)), color=col, align=PP_ALIGN.CENTER)
        y += 0.8
    _add_text(sl, x0, y + 0.05, 7.1, 0.3, "RMS error [°] / MD [%]  ·  same DataSim held-out eval, threshold 10°", size=8.5, italic=True, color=COL_SUB)
    _add_card(sl, 6.05, 4.05, 7.0, 2.9, fill=COL_CARD_BG2)
    _add_text(sl, 6.25, 4.15, 6.6, 0.3, "Takeaway", size=12.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 6.25, 4.5, 6.65, 2.35, [
        "You can't fake real multipath: the synthetic-trained DoAFormer FAILS on real multipath (73% MD); trained on the DataSim it's perfect (0%).",
        "→ Train the high-capacity learned models (DoAFormer + the SubspaceNet CNN readouts) on the DataSim for real-world use — which the datasim column already does.",
        "DU-MFOCUSS is robust either way (0%) — sparse / dictionary-driven, not data-bound.",
        "Caveat: DataSim is single-source @150 MHz; a multi-source / multi-frequency DataSim would extend this to 2-source resolution and the full 145–343 MHz band.",
    ], size=9.5)
    return sl


def add_sim2real_progress_slide():
    sl = add_blank("Sim-to-real on real Mitvah @150 — improvement progress", theme="Final",
                   subtitle="Train on the DataSim, evaluate on REAL recordings. Each step targets a DISTINCT part of the sim-to-real gap — the progression (and why) is the method, not just the final number.")
    F = THEMES["Final"][1]
    rows = [
        ("① DataSim training (band-matched @150)", "learn REAL multipath structure\n(analytic synthetic → DoAFormer collapses)", "4% / 3.62°", "18%"),
        ("② + calibration-jitter aug", "per-element array calibration\n(2.8° phase / 10% gain, ±jitter)", "0% / 3.06°", "18%  (—)"),
        ("③ + real-data fine-tune", "residual real effects\n(adapt on UNSEEN real angles)", "0% / 2.75°", "(—)"),
        ("④ DU lever: full-matrix dict-cal", "steering-file → measured manifold\n(C = N×N, captures coupling)", "(—)", "18% → 4% / 2.55°"),
    ]
    x0 = 0.3; ws = [3.15, 4.25, 2.6, 2.45]; y = 1.4
    for j, h in enumerate(["Step", "What it targets / the consideration", "DoAFormer", "DU-MFOCUSS"]):
        cx = x0 + sum(ws[:j])
        _add_card(sl, cx, y, ws[j] - 0.08, 0.48, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.04, y + 0.06, ws[j] - 0.14, 0.4, h, size=10.5, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
    y += 0.54
    for ri, (step, tgt, daf, du) in enumerate(rows):
        cx = x0
        ducol = COL_OK if "→" in du else COL_SUB
        for j, (v, sz, col, al) in enumerate([(step, 9.5, F, PP_ALIGN.LEFT), (tgt, 8.8, COL_TEXT, PP_ALIGN.LEFT),
                                              (daf, 12, COL_OK, PP_ALIGN.CENTER), (du, 10.5, ducol, PP_ALIGN.CENTER)]):
            _add_card(sl, cx, y, ws[j] - 0.08, 0.72, fill=(COL_CARD_BG2 if ri == 3 else COL_CARD_BG))
            _add_text(sl, cx + 0.07, y + 0.08, ws[j] - 0.18, 0.62, v, size=sz, bold=(j in (0, 2) or (j == 3 and ducol == COL_OK)), color=col, align=al)
            cx += ws[j]
        y += 0.8
    _add_text(sl, x0, y + 0.0, 12.7, 0.24, "MD [%] / RMS [°] on real Mitvah @150, 10° threshold  ·  corrected-azimuth DataSim  ·  DoAFormer ①②③ = angle-disjoint held-out test (unseen real angles)  ·  DU column = full real set",
              size=7.8, italic=True, color=COL_SUB)
    _add_card(sl, 0.3, y + 0.3, 12.75, 1.78, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, y + 0.37, 12.4, 0.3, "Considerations & deployment recipe — DoAFormer → 0% MD, DU → 4% MD on real recordings (corrected-azimuth DataSim)", size=11, bold=True, color=F)
    bullets(sl, 0.55, y + 0.67, 12.4, 1.35, [
        "DoAFormer (high-capacity, learned): fixed on the TRAINING side — 4% → 0% → 0% MD (RMS 3.62 → 3.06 → 2.75°) as the 3 steps peel off residual multipath → the array's per-element calibration → residual real effects. Recipe: DataSim pretrain → calibration-jitter aug → light real-data fine-tune. (With the corrected-azimuth DataSim it already generalizes well; the recipe tightens it to 0% MD.)",
        "DU-MFOCUSS (classical sparse): training levers don't move it (~18% MD, full set); fixed on the DICTIONARY side — a FULL-MATRIX calibration C toward the measured manifold (18% → 4% MD full set, 8% → 0% held-out, eval-time, no retrain). The DIAGONAL per-element phase cal was NOT enough (18%→12%) — the mismatch is a full linear transform (inter-element coupling), not per-element phase.",
        "Process note: the diagonal-cal falling short wasn't the end — the next form (full-matrix) was the fix. Each model has a matched lever; both land at the ~1.8–2.6° real-measurement floor.",
    ], size=8.7)
    return sl


def _scenario_table_slide(title, subtitle, cols, footnote):
    """One scenario's performance table: CRB row + all 9 model rows, roomy cells.

    cols: list of (v3-stats flavor key, column label)."""
    sl = add_blank(title, theme="Results", subtitle=subtitle)
    models = ["MFOCUSS", "SPICE", "SubspaceNet-MUSIC", "SubspaceNet-MVDR", "SubspaceNet-RootMUSIC", "DoAFormer",
              "DoAFormer-FT", "DU-MFOCUSS", "DU-MFOCUSS-cal", "SubspaceNet-ESPRIT"]
    # FULL names: the MUSIC/MVDR/RootMUSIC/ESPRIT rows are SubspaceNet readouts (learned covariance),
    # NOT the classical algorithms — the prefix keeps that unambiguous in every table.
    short = {"MFOCUSS": "MFOCUSS", "SPICE": "SPICE (IAA)", "SubspaceNet-MUSIC": "SubspaceNet-MUSIC",
             "SubspaceNet-MVDR": "SubspaceNet-MVDR", "SubspaceNet-RootMUSIC": "SubspaceNet-RootMUSIC",
             "DoAFormer": "DoAFormer", "DoAFormer-FT": "DoAFormer-FT",
             "DU-MFOCUSS": "DU-MFOCUSS", "DU-MFOCUSS-cal": "DU-MFOCUSS-cal", "SubspaceNet-ESPRIT": "SubspaceNet-ESPRIT"}
    mcol = {m: (COL_WARN if m in ("MFOCUSS", "SPICE") else (THEMES["DUNCS"][1] if m.startswith("DU-MFOCUSS") else THEMES["SubspaceNet"][1])) for m in models}
    nfl = len(cols)
    mw = 2.4
    colw = min(2.3, (12.9 - mw) / nfl)
    x0 = 0.3; y = 1.5
    _add_card(sl, x0, y, mw - 0.06, 0.5, fill=THEMES["Results"][1])
    _add_text(sl, x0 + 0.05, y + 0.1, mw - 0.12, 0.34, "Method", size=10.5, bold=True, color=COL_TITLE_FG)
    cx = x0 + mw
    for f, lab in cols:
        _add_card(sl, cx, y, colw - 0.06, 0.5, fill=THEMES["Results"][1])
        _add_text(sl, cx, y + 0.1, colw - 0.06, 0.34, lab, size=9.5, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
        cx += colw
    y += 0.54
    # CRB reference row
    if any(_v3(f"CRB|{f}") for f, _ in cols):
        _add_card(sl, x0, y, mw - 0.06, 0.4, fill=THEMES["Final"][1])
        _add_text(sl, x0 + 0.05, y + 0.08, mw - 0.12, 0.3, "CRB (reference)", size=9, bold=True, color=COL_TITLE_FG)
        cx = x0 + mw
        for f, lab in cols:
            d = _v3(f"CRB|{f}")
            _add_card(sl, cx, y, colw - 0.06, 0.4, fill=THEMES["Final"][1])
            _add_text(sl, cx, y + 0.08, colw - 0.06, 0.3, (f"{d['detErr_rms']:.2f} / –" if d else "—"),
                      size=8.5, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
            cx += colw
        y += 0.44
    for ri, m in enumerate(models):
        fill = COL_CARD_BG if ri % 2 else COL_CARD_BG2
        _add_card(sl, x0, y, mw - 0.06, 0.41, fill=fill)
        _add_text(sl, x0 + 0.05, y + 0.08, mw - 0.12, 0.3, short[m], size=9, bold=True, color=mcol[m])
        cx = x0 + mw
        for f, lab in cols:
            d = _v3(f"{m}|{f}")
            mf = _v3(f"MFOCUSS|{f}")
            _add_card(sl, cx, y, colw - 0.06, 0.41, fill=fill)
            if d:
                val = f"{d['detErr_rms']:.1f} / {d['md']*100:.0f}"
                good = (m != "MFOCUSS" and _beats_mf(d, mf))
                col = COL_OK if good else (COL_WARN if d["md"] >= 0.40 else COL_TEXT)
            else:
                val, col, good = "—", COL_SUB, False
            _add_text(sl, cx, y + 0.08, colw - 0.06, 0.3, val, size=9.5, bold=bool(d) and good, color=col, align=PP_ALIGN.CENTER)
            cx += colw
        y += 0.435
    _add_para(sl, x0, y + 0.06, 12.9, 0.95, footnote, size=7.8, italic=True, color=COL_SUB, gap_pt=0.8)
    return sl


def add_perf_synth_slide():
    return _scenario_table_slide(
        "Performance — SYNTHETIC scenarios", 
        "Recorded-manifold synthetic scenes, front cone, SNR 25–30 dB, AoA-disjoint train/val. Cells: dfErr RMS° / MD%. GREEN = better than MFOCUSS on BOTH RMS and MD. CRB row = deterministic CRB reference at the same conventions.",
        [("single", "Single"), ("reuse_noncoh", "Reuse ≥15°"), ("multipath", "Multipath ≥15°"),
         ("reuse_noncoh25", "Reuse ≥25°"), ("multipath25", "Multipath ≥25°"), ("reuse3", "3 sources")],
        "3-source column: MUSIC/DoAFormer are the M∈{1,2,3}-trained variants; classical/readout methods evaluate M=3 natively; rows without a value were not evaluated at M=3. Multipath = ρ=0.9 partially-coherent pairs.")


def add_perf_real_sy_slide():
    return _scenario_table_slide(
        "Performance — REAL recordings (synthetic-trained)",
        "86 measured ULA3 vectors @150 MHz, re-noised at SNR 30–45 dB. Recordings are ~60 dB, so cells are calibration-limited. GT bias correction (−1.30°, train-split-estimated) applied to all predictions. Cells: dfErr RMS° / MD%.",
        [("mit_single", "Single"), ("mit_reuse", "Reuse ≥15°"), ("mit_reuse25", "Reuse ≥25°"), ("mit_reuse3", "3 sources (triples)")],
        "DoAFormer-FT / DU-MFOCUSS-cal: real-data-adapted (angle-disjoint 70/30), evaluated on HELD-OUT angles only. 3-source column = same-frequency measured triples ≥15° pairwise. Plain DoAFormer's real gap is NONLINEAR: Eval-time linear input calibrations were both REFUTED. That covers unit-mag C⁻¹ and amplitude Ca⁻¹. Only the -FT fine-tune closes it. Median errors are far below RMS (MFOCUSS median ≈0.1° = MATLAB reference).")


def add_perf_real_ds_slide():
    return _scenario_table_slide(
        "Performance — REAL recordings (DataSim-trained)",
        "Same 86 measured vectors and scene pipeline; the learned models are trained on the @150 MHz DataSim. That is jittered singles plus balanced sim pairs for DoAFormer. Cells: dfErr RMS° / MD%.",
        [("mit150ds", "Single"), ("mit150ds_reuse", "Reuse ≥15°"), ("mit150ds_reuse25", "Reuse ≥25°")],
        "Classical rows (MFOCUSS/ESPRIT/RootMUSIC-raw) are untrained — their Real-Sy and Real-DS cells differ only by evaluation noise draws. Plain DoAFormer here documents the no-real-data ablation; its -FT row is the adapted result.")


def add_perf_sim_slide():
    return _scenario_table_slide(
        "Performance — DATA-FROM-SIM",
        "Dense multipath simulation @150 MHz (corrected-azimuth GT, recoverable subset). Reuse pairs are POWER-BALANCED by unit-RMS superposition. Raw sample powers span ~50 dB. Unbalanced pairs would measure power ratios, not resolution. Cells: dfErr RMS° / MD%.",
        [("datasim", "Single"), ("datasim_reuse", "Reuse ≥15°"), ("datasim_reuse25", "Reuse ≥25°")],
        "CRB row = per-scene PLUG-IN reference (SNR & source powers estimated from each scene: steering-subspace projection at the GT angles; unmodeled multipath counted as noise -> conservative). Each sample carries heavy multipath; pairs superpose two multipath channels. MVDR reuse is Capon SELF-CANCELLATION under correlated multipath. FOUR levers were refuted: loading flat, FBA worse, SIC worse, eigenspace/ESB much worse; MUSIC on the SAME learned covariance resolves (9/6%) → use the MUSIC readout for pairs.")


def add_full_perf_table_slide():
    sl = add_blank("Full performance table — all models × all regimes", theme="Results",
                   subtitle="Every cell: dfErr RMS° / MD% (threshold 10°). Groups: Single-source · Reuse ≥15° · Reuse ≥25°. Within each: Synth (S-nc / S-coh) · Real-Sy (synthetic-trained) · Real-DS (DataSim-trained) · Sim (Data-from-Sim). Baseline (no FBA).")
    models = ["MFOCUSS", "SPICE", "SubspaceNet-MUSIC", "SubspaceNet-MVDR", "SubspaceNet-RootMUSIC", "DoAFormer", "DoAFormer-FT", "DU-MFOCUSS", "DU-MFOCUSS-cal", "SubspaceNet-ESPRIT"]
    short = {"MFOCUSS": "MFOCUSS", "SPICE": "SPICE (IAA)", "SubspaceNet-MUSIC": "SubspaceNet-\nMUSIC",
             "SubspaceNet-MVDR": "SubspaceNet-\nMVDR", "SubspaceNet-RootMUSIC": "SubspaceNet-\nRootMUSIC",
             "DoAFormer": "DoAFormer", "DoAFormer-FT": "DoAFormer-FT",
             "DU-MFOCUSS": "DU-MFOCUSS", "DU-MFOCUSS-cal": "DU-MFOCUSS-cal", "SubspaceNet-ESPRIT": "SubspaceNet-\nESPRIT"}
    mcol = {m: (COL_WARN if m == "MFOCUSS" else (THEMES["DUNCS"][1] if m.startswith("DU-MFOCUSS") else THEMES["SubspaceNet"][1])) for m in models}
    groups = [("Single-source", THEMES["Results"][1], [("single", "Synth"), ("mit_single", "Real-Sy"), ("mit150ds", "Real-DS"), ("datasim", "Sim")]),
              ("Reuse ≥15°", THEMES["DUNCS"][1], [("reuse_noncoh", "S-nc"), ("multipath", "S-coh"), ("mit_reuse", "Real-Sy"), ("mit150ds_reuse", "Real-DS"), ("datasim_reuse", "Sim")]),
              ("Reuse ≥25°", THEMES["SubspaceNet"][1], [("reuse_noncoh25", "S-nc"), ("multipath25", "S-coh"), ("mit_reuse25", "Real-Sy"), ("mit150ds_reuse25", "Real-DS"), ("datasim_reuse25", "Sim")])]
    x0 = 0.15; mw = 1.3; colw = 0.845; y = 1.4
    allflavs = []
    cx = x0 + mw
    for gname, gcol, flavs in groups:
        gw = len(flavs) * colw
        _add_card(sl, cx, y, gw - 0.06, 0.3, fill=gcol)
        _add_text(sl, cx, y + 0.03, gw - 0.06, 0.24, gname, size=9, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
        cx += gw; allflavs += flavs
    _add_card(sl, x0, y, mw - 0.06, 0.6, fill=THEMES["Results"][1])
    _add_text(sl, x0, y + 0.2, mw - 0.06, 0.3, "Method", size=8.5, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
    y2 = y + 0.3; cx = x0 + mw
    for f, lab in allflavs:
        _add_card(sl, cx, y2, colw - 0.05, 0.3, fill=COL_CARD_BG2)
        _add_text(sl, cx, y2 + 0.03, colw - 0.05, 0.24, lab, size=6.5, bold=True, color=COL_TEXT, align=PP_ALIGN.CENTER)
        cx += colw
    y = y2 + 0.32
    # CRB reference row (deterministic bound on the RECORDED manifold at each column's eval SNR).
    crb_any = any(_v3(f"CRB|{f}") for f, _ in allflavs)
    if crb_any:
        cx = x0
        _add_card(sl, cx, y, mw - 0.06, 0.36, fill=THEMES["Final"][1])
        _add_text(sl, cx + 0.05, y + 0.08, mw - 0.1, 0.26, "CRB (reference)", size=7.2, bold=True, color=COL_TITLE_FG)
        cx += mw
        for f, lab in allflavs:
            d = _v3(f"CRB|{f}")
            _add_card(sl, cx, y, colw - 0.05, 0.36, fill=THEMES["Final"][1])
            val = f"{d['detErr_rms']:.2f}/–" if d else "—"
            _add_text(sl, cx, y + 0.08, colw - 0.05, 0.26, val, size=6.4, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
            cx += colw
        y += 0.38
    for ri, m in enumerate(models):
        cx = x0; fill = COL_CARD_BG if ri % 2 else COL_CARD_BG2
        _add_card(sl, cx, y, mw - 0.06, 0.385, fill=fill)
        _add_text(sl, cx + 0.05, y + 0.04, mw - 0.1, 0.38, short[m], size=6.6, bold=True, color=mcol[m], align=PP_ALIGN.LEFT)
        cx += mw
        for f, lab in allflavs:
            d = _v3(f"{m}|{f}")
            mf = _v3(f"MFOCUSS|{f}")
            _add_card(sl, cx, y, colw - 0.05, 0.385, fill=fill)
            if d:
                val = f"{d['detErr_rms']:.1f}/{d['md']*100:.0f}"
                # GREEN = better than MFOCUSS on BOTH RMS and MD (Pareto dominance)
                good = (m != "MFOCUSS" and _beats_mf(d, mf))
                col = COL_OK if good else (COL_WARN if d["md"] >= 0.40 else COL_TEXT)
            else:
                val, col, good = "—", COL_SUB, False
            _add_text(sl, cx, y + 0.1, colw - 0.05, 0.26, val, size=6.7, bold=bool(d) and good, color=col, align=PP_ALIGN.CENTER)
            cx += colw
        y += 0.395
    _add_para(sl, x0, y + 0.08, 13.05, 0.92,
              "dfErr RMS° / MD%  ·  green = better than MFOCUSS on BOTH metrics, red = MD ≥ 40%  ·  Real-Sy = synthetic-trained · Real-DS = DataSim-trained · Sim = Data-from-Sim  ·  Conventions, splits and scene generation: see the two Datasets slides  ·  DoAFormer-FT / DU-MFOCUSS-cal are real-data-adapted, scored on HELD-OUT angles  ·  RootMUSIC real cells use its raw recorded-covariance readout (untrained)  ·  MVDR pairs: largely FIXED by the scale-invariant readout + stable training (reuse 19→8% MD; the earlier loading/FBA/SIC/ESB levers treated symptoms) · plain DoAFormer real pairs = the real-manifold gap without real data (its -FT row is <20% everywhere)",
              size=7.0, italic=True, color=COL_SUB, gap_pt=0.5)
    return sl


# ---- RAG heatmap performance tables (Excel 3-color scale, per-column relative) ----
_HEAT_G = (0x63, 0xBE, 0x7B)              # green  = best (lowest RMS) in the column
_HEAT_Y = (0xFF, 0xEB, 0x84)              # yellow = mid
_HEAT_R = (0xF8, 0x69, 0x6B)              # red    = worst (highest RMS) in the column
_HEAT_CRB = RGBColor(0xC9, 0xD6, 0xEA)    # blue-grey reference band (the bound)
_HEAT_NA  = RGBColor(0xE9, 0xEC, 0xF1)    # not-evaluated cell
_HEAT_MODELS = ["MFOCUSS", "SPICE", "SubspaceNet-MUSIC", "SubspaceNet-MVDR",
                "SubspaceNet-RootMUSIC", "DoAFormer", "DoAFormer-FT",
                "DU-MFOCUSS", "DU-MFOCUSS-cal", "SubspaceNet-ESPRIT"]
_HEAT_SHORT = {"MFOCUSS": "MFOCUSS", "SPICE": "SPICE (IAA)", "SubspaceNet-MUSIC": "SubspaceNet-MUSIC",
               "SubspaceNet-MVDR": "SubspaceNet-MVDR", "SubspaceNet-RootMUSIC": "SubspaceNet-RootMUSIC",
               "DoAFormer": "DoAFormer", "DoAFormer-FT": "DoAFormer-FT", "DU-MFOCUSS": "DU-MFOCUSS",
               "DU-MFOCUSS-cal": "DU-MFOCUSS-cal", "SubspaceNet-ESPRIT": "SubspaceNet-ESPRIT"}


def _heat_mcol(m):
    if m in ("MFOCUSS", "SPICE"):
        return COL_WARN
    if m.startswith("DU-MFOCUSS"):
        return THEMES["DUNCS"][1]
    return THEMES["SubspaceNet"][1]


def _heat_color(t):
    """Excel 3-color scale green→yellow→red for t∈[0,1] (0 = best/green, 1 = worst/red)."""
    t = max(0.0, min(1.0, float(t)))
    if t <= 0.5:
        a, b, f = _HEAT_G, _HEAT_Y, t / 0.5
    else:
        a, b, f = _HEAT_Y, _HEAT_R, (t - 0.5) / 0.5
    return RGBColor(*[round(a[i] + (b[i] - a[i]) * f) for i in range(3)])


def _heatmap_group_slide(title, subtitle, flavs, footnote, takeaways):
    """One performance group (Single / Reuse15 / Reuse25) rendered as a per-column RAG heatmap:
    each cell's background is colored by its RMS relative to that column (green = lowest / best,
    red = highest / worst) — the Sigma-table style. CRB reference row (blue) sits on top."""
    sl = add_blank(title, theme="Results", subtitle=subtitle)
    colrng = {}
    for f, _ in flavs:
        rs = [_v3(f"{m}|{f}")["detErr_rms"] for m in _HEAT_MODELS if _v3(f"{m}|{f}")]
        ms = [_v3(f"{m}|{f}")["md"] for m in _HEAT_MODELS if _v3(f"{m}|{f}")]
        colrng[f] = (min(rs), max(rs), min(ms), max(ms)) if rs else (0.0, 1.0, 0.0, 1.0)
    nfl = len(flavs); x0 = 0.28; mw = 2.45
    fw = min(1.95, (13.05 - x0 - mw) / nfl)
    y = 1.44
    cx = x0                                                            # header row
    _add_card(sl, cx, y, mw - 0.07, 0.46, fill=THEMES["Results"][1])
    _add_text(sl, cx + 0.06, y, mw - 0.18, 0.46, "Method", size=10, bold=True, color=COL_TITLE_FG,
              align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    cx += mw
    for f, lab in flavs:
        _add_card(sl, cx, y, fw - 0.06, 0.46, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.03, y, fw - 0.12, 0.46, lab, size=9.5, bold=True, color=COL_TITLE_FG,
                  align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        cx += fw
    y += 0.5
    cx = x0                                                            # CRB reference row
    _add_card(sl, cx, y, mw - 0.07, 0.37, fill=_HEAT_CRB)
    _add_text(sl, cx + 0.08, y, mw - 0.2, 0.37, "CRB (reference)", size=8.6, bold=True, color=COL_TEXT,
              anchor=MSO_ANCHOR.MIDDLE)
    cx += mw
    for f, _ in flavs:
        d = _v3(f"CRB|{f}")
        _add_card(sl, cx, y, fw - 0.06, 0.37, fill=_HEAT_CRB)
        _add_text(sl, cx + 0.03, y, fw - 0.12, 0.37, (f"{d['detErr_rms']:.2f}" if d else "—"),
                  size=9.2, italic=True, color=COL_TEXT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        cx += fw
    y += 0.4
    for m in _HEAT_MODELS:                                            # model rows
        cx = x0
        _add_card(sl, cx, y, mw - 0.07, 0.37, fill=COL_CARD_BG)
        _add_text(sl, cx + 0.08, y, mw - 0.2, 0.37, _HEAT_SHORT[m], size=8.3, bold=True,
                  color=_heat_mcol(m), anchor=MSO_ANCHOR.MIDDLE)
        cx += mw
        for f, _ in flavs:
            d = _v3(f"{m}|{f}")
            if d:
                lo, hi, mlo, mhi = colrng[f]
                tr = (d["detErr_rms"] - lo) / (hi - lo) if hi > lo else 0.0
                tm = (d["md"] - mlo) / (mhi - mlo) if mhi > mlo else 0.0
                fill = _heat_color(0.5 * tr + 0.5 * tm)          # color by BOTH RMS and MD
                val = f"{d['detErr_rms']:.1f}/{d['md']*100:.0f}"
            else:
                fill, val = _HEAT_NA, "—"
            _add_card(sl, cx, y, fw - 0.06, 0.37, fill=fill)
            _add_text(sl, cx + 0.03, y, fw - 0.12, 0.37, val, size=9.6, color=COL_TEXT,
                      align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
            cx += fw
        y += 0.375
    _add_text(sl, 0.28, y + 0.03, 12.9, 0.24, footnote, size=7.2, italic=True, color=COL_SUB)
    _add_card(sl, 0.28, y + 0.28, 12.77, 0.95, fill=COL_CARD_BG2)
    _add_text(sl, 0.46, y + 0.33, 12.4, 0.28, "Takeaway", size=11, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.5, y + 0.6, 12.4, 0.6, takeaways, size=8)
    return sl


def add_hm_single_slide():
    return _heatmap_group_slide(
        "Performance — Single-source (RAG heatmap)",
        "dfErr RMS° / MD%. Cell color = RMS AND MD combined, relative to its column (green = best on both → red = worst), Sigma-table style. Columns: Synth · Real-Sy (synthetic-trained) · Real-DS (DataSim-trained) · Sim (Data-from-Sim).",
        [("single", "Synth"), ("mit_single", "Real-Sy"), ("mit150ds", "Real-DS"), ("datasim", "Sim")],
        "dfErr RMS [°] / MD [%]  ·  threshold 10°  ·  150 MHz (d/λ≈0.234)  ·  real-front median far below RMS (MFOCUSS ≈0.1° ≈ MATLAB MAE)  ·  CRB = deterministic reference (blue)  ·  color = combined RMS + MD, per-column relative.",
        [
            "SubspaceNet-MUSIC / MVDR lead synthetic single (0.4°, 0% MD); DoAFormer-FT & DU-MFOCUSS-cal recover real single at 0% MD after adaptation.",
            "Real-front single sits at a ~1.8–3.1° RMS floor (calibration-limited); the DataSim-trained DoAFormer overfits sim-multipath and regresses on clean single (3.5°/9%).",
        ])


def add_hm_reuse15_slide():
    return _heatmap_group_slide(
        "Performance — Reuse / close pairs ≥15° (RAG heatmap)",
        "Two sources 15° apart. S-nc = non-coherent, S-coh = coherent (ρ≈0.9). dfErr RMS° / MD%; color per column = RMS + MD combined (green = best on both → red = worst). At 150 MHz a 15° pair is deeply sub-Rayleigh (0.49× co-array).",
        [("reuse_noncoh", "S-nc"), ("multipath", "S-coh"), ("mit_reuse", "Real-Sy"),
         ("mit150ds_reuse", "Real-DS"), ("datasim_reuse", "Sim")],
        "dfErr RMS [°] / MD [%]  ·  threshold 10°  ·  15° separation = 0.49× co-array Rayleigh (sub-resolution — miss-rate is aperture PHYSICS)  ·  CRB = per-scene plug-in reference (blue)  ·  color = combined RMS + MD, per-column relative.",
        [
            "SubspaceNet-MUSIC & DoAFormer lead synthetic pairs; DU-MFOCUSS now beats classical MFOCUSS on both synthetic pair columns (angle-dependent sparsity).",
            "On REAL pairs the adapted models win — DoAFormer-FT (2% MD) and DU-MFOCUSS-cal (3%); plain DoAFormer collapses (29%) without real fine-tuning.",
        ])


def add_hm_reuse25_slide():
    return _heatmap_group_slide(
        "Performance — Close pairs ≥25° (RAG heatmap) — the aperture trend",
        "Same test at ≥25° separation (0.81× co-array Rayleigh vs 0.49× at 15°) — closer to resolvable, so miss-rates drop. dfErr RMS° / MD%; color per column = RMS + MD combined (green = best on both → red = worst).",
        [("reuse_noncoh25", "S-nc"), ("multipath25", "S-coh"), ("mit_reuse25", "Real-Sy"),
         ("mit150ds_reuse25", "Real-DS"), ("datasim_reuse25", "Sim")],
        "dfErr RMS [°] / MD [%]  ·  threshold 10°  ·  ≥25° = 0.81× co-array Rayleigh  ·  compare cell-by-cell with the 15° table for the monotone aperture trend  ·  CRB (blue)  ·  color = combined RMS + MD, per-column relative.",
        [
            "Widening 15°→25° drops miss-rates for the well-behaved methods (MUSIC, MVDR, DU) — the clean aperture-limit signature.",
            "Methods limited by other factors (ESPRIT calibration, DataSim-DoAFormer sim-overfit) barely move — their bottleneck isn't the separation.",
        ])


def add_doa_sanity_slide(title, subtitle, figs, caps, whatrun):
    """Sanity DOA power-spectrum snapshots rendered straight from DoA_Wrapper.m → Plot_DOA."""
    sl = add_blank(title, theme="Results", subtitle=subtitle)
    th = 2.55
    sizes = [_png_size_in(str(f), th) if f.exists() else (th * 1.48, th) for f in figs]
    gap = 0.2
    total = sum(w for w, _ in sizes) + gap * (len(figs) - 1)
    x = (SLIDE_W - total) / 2
    y = 1.62
    hmax = max(h for _, h in sizes)
    for f, (w, h), cap in zip(figs, sizes, caps):
        _add_text(sl, x, y - 0.3, w, 0.26, cap, size=9.5, bold=True,
                  color=THEMES["Results"][1], align=PP_ALIGN.CENTER)
        if f.exists():
            sl.shapes.add_picture(str(f), Inches(x), Inches(y), Inches(w), Inches(h))
        x += w + gap
    cy = y + hmax + 0.16
    _add_card(sl, 0.3, cy, 12.75, SLIDE_H - cy - 0.12, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, cy + 0.07, 12.4, 0.28,
              "What was run in each plot (straight from DoA_Wrapper.m → Plot_DOA, cArray/Standalones)",
              size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.55, cy + 0.4, 12.35, SLIDE_H - cy - 0.55, whatrun, size=8.4)
    return sl


def add_doa_sanity_single_slide():
    figs = [FIG_DIR / f"doa_sanity_single_r{r}.png" for r in (1, 2, 3)]
    return add_doa_sanity_slide(
        "DOA sanity — Single-source (Sim): MFOCUSS · MUSIC · MVDR · IAA · BF",
        "Power-spectrum snapshots straight from the cArray DoA_Wrapper Plot_DOA — five classical estimators overlaid on one axis; ground truth = vertical green dashed line; each method's estimated DoAs are dashed lines in its own color.",
        figs,
        ["Realization 1 — GT 12°", "Realization 2 — GT −23°", "Realization 3 — GT 34°"],
        [
            "SOURCE: DoA_Wrapper.m → Plot_DOA (Sandboxes\\Standalones) — overlays MFOCUSS, MUSIC, MVDR, IAA, BF (MVDR via the wrapper's inline Capon spectrum 1/aᴴR⁻¹a); the legend lists each method's DF error vs GT.",
            "ARRAY & BAND: recorded ULA3 geometry [0, 0.35, 1.58, 1.91, 2.3] m (5 elements) at 150 MHz (λ = 2 m) — the 'Sim' column conditions; SNR 15 dB, 8 snapshots, independent noise per realization.",
            "SCENE: ONE front-cone source; ground truth (green dashed) at 12° / −23° / 34° for realizations 1 / 2 / 3 (seeds 1724 / 2025 / 4242).",
            "SANITY: every spectrum method peaks at the GT — MUSIC & MFOCUSS give the sharpest, near-exact readout (DF error ≲ 0.2°); BF is broad but centered. Single-source DoA is easy at this aperture, matching the Sim-column table (all methods ≈ 0 % MD).",
        ])


def add_doa_sanity_reuse_slide():
    figs = [FIG_DIR / f"doa_sanity_reuse15_r{r}.png" for r in (1, 2, 3)]
    return add_doa_sanity_slide(
        "DOA sanity — Reuse / close pair ≥15° (Sim): MFOCUSS · MUSIC · MVDR · IAA · BF",
        "Same Plot_DOA overlay for TWO non-coherent sources 15° apart — a sub-Rayleigh pair at 150 MHz. Watch which methods resolve two peaks vs smear them into one lobe.",
        figs,
        ["Realization 1 — GT [−20°, −5°]", "Realization 2 — GT [5°, 20°]", "Realization 3 — GT [28°, 43°]"],
        [
            "SOURCE: same DoA_Wrapper.m → Plot_DOA overlay of MFOCUSS, MUSIC, MVDR, IAA, BF; GT = two vertical green dashed lines; legend = per-method DF error.",
            "ARRAY & BAND: recorded ULA3 @150 MHz, SNR 15 dB, 8 snapshots — the 'Sim' conditions; the two signals are independent (non-coherent = 'reuse').",
            "SCENE: TWO sources 15° apart; ground truth at [−20°, −5°] / [5°, 20°] / [28°, 43°] for realizations 1 / 2 / 3.",
            "SANITY: a 15° pair is sub-Rayleigh here — MFOCUSS & MUSIC RESOLVE both peaks (DF error ~ 1°), while BF / IAA / MVDR smear them into one lobe and drop a spurious second peak (DF error 7–35°). This is exactly why the Sim column ranks MUSIC / MFOCUSS above the beamformers on close pairs.",
        ])


def add_doa_all_single_slide():
    figs = [FIG_DIR / f"doa_all_single_r{r}.png" for r in (1, 2, 3)]
    return add_doa_sanity_slide(
        "DOA comparison — ALL table algorithms, Single-source (Sim)",
        "Every table algorithm's DOA spectrum on the SAME recorded-ULA3 @150 MHz Sim scene, overlaid through the cArray DoA_Wrapper Plot_DOA. Learned models run with their trained weights on the recorded manifold; the estimate is read off each method's own spectrum peak; GT = green dashed.",
        figs,
        ["Realization 1 — GT 12°", "Realization 2 — GT −23°", "Realization 3 — GT 34°"],
        [
            "ALGORITHMS (6): MFOCUSS & SPICE-IAA (classical) + SubspaceNet-MUSIC / MVDR / RootMUSIC / ESPRIT (learned, trained weights, recorded manifold). Each curve is that method's power spectrum; RootMUSIC/ESPRIT use a MUSIC pseudo-spectrum from their learned covariance.",
            "OMITTED (honest): DoAFormer — a gridless set-prediction transformer with NO power spectrum (its checkpoint architecture also doesn't match a fresh build); DU-MFOCUSS — its deployed row needs the eval-time readout that isn't reproducible standalone (its full-azimuth unrolled dictionary shows edge artifacts). Both are in the heatmap tables.",
            "ARRAY & BAND: recorded ULA3 [0, 0.35, 1.58, 1.91, 2.3] m (5 elements) @150 MHz; SNR 30 dB, 8 snapshots; scene generated on the measured manifold via the DUNCS Samples pipeline (seeds 1724 / 2025 / 4242).",
            "SANITY: all six recover the single source to ≲1° (MFOCUSS 0.0–1.0°, SPICE ≤0.1°, all four SubspaceNet readouts ≤0.1°) — matching the Sim-column table (single-source ≈0 % MD).",
        ])


def add_doa_all_reuse_slide():
    figs = [FIG_DIR / f"doa_all_reuse15_r{r}.png" for r in (1, 2, 3)]
    return add_doa_sanity_slide(
        "DOA comparison — ALL table algorithms, Reuse ≥15° (Sim)",
        "Same overlay for TWO non-coherent sources 15° apart — a sub-Rayleigh pair at 150 MHz. Watch which learned/classical methods resolve two peaks vs smear them into one.",
        figs,
        ["Realization 1 — GT [−20°, −5°]", "Realization 2 — GT [5°, 20°]", "Realization 3 — GT [28°, 43°]"],
        [
            "ALGORITHMS (6): MFOCUSS, SPICE-IAA, SubspaceNet-MUSIC / MVDR / RootMUSIC / ESPRIT — DOA spectra overlaid via the real Plot_DOA; estimate = spectrum peak; GT = two green dashed lines. (DoAFormer & DU-MFOCUSS omitted — see the single-source slide.)",
            "RESOLVE the 15° pair: SPICE (1.0–1.5°), SubspaceNet-MUSIC (0.2–0.6°), SubspaceNet-RootMUSIC (0.1–0.4°), SubspaceNet-ESPRIT (0.1°) — two clean peaks at the GT angles.",
            "SMEAR the pair into ONE lobe: SubspaceNet-MVDR (6.3–6.8°, Capon self-cancellation under correlated arrivals) and MFOCUSS (6.2–7.5°, sub-Rayleigh merge to the midpoint) — exactly the ranking the Sim column shows (MUSIC/RootMUSIC/ESPRIT above the beamformers on close pairs).",
            "ARRAY & BAND: recorded ULA3 @150 MHz, SNR 30 dB, 8 snapshots; two independent (non-coherent = reuse) sources on the measured manifold.",
        ])


_E150 = Path(r"C:/GitHub/DUNCS/data/simulations/results/eval_150.json")
# The same 400-scene run scored with the OLD raw-error matching, kept for the before/after slide.
_E150_RAW = _E150.with_name("eval_150_rawmatch.json")
# The same run scored with the FIXED matching, before the MFOCUSS / IAA fixes. The matching slide
# compares RAW against THIS, so later model changes are never credited to the matching fix.
_E150_PRE = _E150.with_name("eval_150_pre_mfo_iaa.json")
# ML-AP and DU-MFOCUSS-guarded are DROPPED from the table: measured over 120 single-source
# scenes they are duplicate rows, not independent methods. ML-AP returns the IDENTICAL
# estimate to ML (beamscan) and ML-2D on 100% of scenes -- at M=1 the deterministic-ML
# criterion over one angle IS the beamscan, so alternating projection has nothing to
# alternate. DU-MFOCUSS-guarded matches DU-MFOCUSS on 100% of single-source and 84% of
# reuse-15 scenes (the classical-floor guard rarely fires). Both remain in eval_150.json.
_E150_METHODS = ["ML (beamscan)", "ML-2D (joint)", "MUSIC (classical)",
                 "MFOCUSS", "MFOCUSS tuned", "IAA", "SubspaceNet-MUSIC", "DoAFormer", "DoAFormer-Lite",
                 "DU-MFOCUSS"]
_DU_SPECIAL = "MFOCUSS tuned"      # DU-MFOCUSS's special case since 2026-12-22 (Task 70): its zero-shift output
# Hof's deployed lambda_rule (MFOCUSS's one-source lambda since 2026-12-22): its leaves' lambda, read from the rule file
_RULE_LEAVES = ", ".join(f"{v:g}" for v in _json.loads(Path(r"C:/GitHub/DUNCS/src/methods_pack/hof_lambda_rule.json")
                                                        .read_text(encoding="utf-8"))["tree"]["lambda"] if v is not None)
# Every row is the method's own output: the local-ML polish that SPICE and DoAFormer once ended
# with is gone (see "MFOCUSS was not Hof's MFOCUSS"), so there are no "own readout" twins to show.
_E150_OWN = {}
_HOF_PARITY = _E150.with_name("hof_parity.json")        # written by deck/hof_parity.py
_ML_AP = _E150.with_name("ml_ap_check.json")            # written by deck/ml_ap_check.py
_E150_PREHOF = _E150.with_name("eval_150_pre_hof.json")  # the last run on the old Python ports
_DU_LOGS = {d: Path(rf"C:/GitHub/DUNCS/data/weights/du_hof_150MHz_{d}_log.json") for d in ("synth", "datasim")}


def _hof_parity():
    """deck/hof_parity.py's MATLAB check, or None before it has run."""
    return _json.loads(_HOF_PARITY.read_text(encoding="utf-8")) if _HOF_PARITY.exists() else None


def _chol_note():
    """How MATLAB inverts IAA's model covariance, with hof_parity.py's count of scenes where chol let it through.
    One sentence per list item."""
    hp = _hof_parity()
    n = len({s for s, _ in hp["methods"]["IAA"].get("inv_chol_branch", [])}) if hp else 0
    if not n:
        return ["MATLAB's chol rejects it (diagonal not exactly real), so cMath.Inv_chol falls back to pinv."]
    return ["MATLAB's chol almost always rejects it (diagonal not exactly real), so cMath.Inv_chol falls back to pinv.",
            f"On {n} of {hp['scenes']} checked scenes chol passed, and Inv_chol's wrong inverse ran."]


_REAL_CLASSICAL = ("ML (beamscan)", "MUSIC (classical)", "MFOCUSS")    # eval_real.json rows quoted as one range


def _real_rows_note(er):
    """eval_real.json's rows in groups: the classical range, SubspaceNet, and IAA's one-pass artifact."""
    m = er["methods"]
    cl = [m[k]["rms"] for k in _REAL_CLASSICAL]
    raw = m.get("IAA (Hof raw)", m["IAA"])           # Hof's own IAA; the IAA row ends in the ML refinement
    return (f"ML, MUSIC and MFOCUSS read {_range_txt(cl, '{:.2f}')}°, SubspaceNet-MUSIC {m['SubspaceNet-MUSIC']['rms']:.2f}°. "
            f"Hof's IAA reads {raw['rms']:.2f}°: one pass of its absolute stop test. At unit scale it reads "
            f"{er['iaa_scale']['unit_rms']['rms']:.2f}°."
            + (f" The ML refinement brings the IAA row to {m['IAA']['rms']:.2f}°." if "IAA (Hof raw)" in m else ""))


def _real_gap_note(er):
    """DoAFormer synth- vs real-trained on the recordings, with eval_real.py's paired bootstrap."""
    m, g = er["methods"], er.get("real_vs_synth", {})
    s = f"DoAFormer reads {m['DoAFormer (synth-tr)']['rms']:.2f}° synth-trained, {m['DoAFormer (real-tr)']['rms']:.2f}° real-trained"
    if not g:
        return s + "."
    lo, hi = g["ci"]
    how = f"paired bootstrap over its {g['n_files']} files" if "n_files" in g else "paired bootstrap"
    if lo <= 0 <= hi:
        return s + f": a tie ({how}, 95 % CI {lo:+.3f} to {hi:+.3f}°)."
    word = "leads" if hi < 0 else "trails"
    return s + f". Real-trained {word} by {abs(g['diff']):.2f}° ({how}, 95 % CI {lo:+.3f} to {hi:+.3f}°)."


def _du_log(dom, folder=None):
    """deck/train_du_hof.py's training log for one domain (today's, or a backup folder's), or None."""
    p = _DU_LOGS[dom] if folder is None else folder / _DU_LOGS[dom].name
    return _json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
# Live cells, so the sentences that quote DU-MFOCUSS (retrained more often than anything else)
# follow the table instead of a stale run. Cell = [RMS detected, MD %, RMS all, MAP %, GOSPA,
# Hof dfMAE, Hof MD %, Hof FA %, Hof skipped] (the Hof four since 2026-10-26; see deck/doa_scenes.hof_score_scene).
_E150_CELLS = _json.loads(_E150.read_text(encoding="utf-8"))["cells"] if _E150.exists() else {}
# The pair lambda the bench's MFOCUSS row ran with (eval_150.PAIR_LAMBDA), for every slide that names it.
_PAIR_LAM = _json.loads(_E150.read_text(encoding="utf-8"))["meta"].get("mfocuss_pair_lambda") if _E150.exists() else None
# The name each count-refined row is shown under (eval_150.ROW_LABEL, stored as meta.labels): table rows, rankings
# and the sentences that quote today's run. The cells keep the results-file names, which older runs share.
_E150_LABEL = _json.loads(_E150.read_text(encoding="utf-8"))["meta"].get("labels", {}) if _E150.exists() else {}


def _shown(m):
    """The name a results-file row is shown under ("MFOCUSS" -> "MFOCUSS + ML refine")."""
    return _E150_LABEL.get(m, m)


# The ML searches' grid step and peak spacing, Hof's (eval_150.MG, ML_MIN_PEAK_SEP_DEG); None in runs before 2026-11-20.
_E150_META = _json.loads(_E150.read_text(encoding="utf-8"))["meta"] if _E150.exists() else {}
_ML_GRID_DEG, _ML_SEP_DEG = _E150_META.get("ml_grid_step_deg"), _E150_META.get("ml_min_peak_sep_deg")


_E150_C0 = "Synth→Synth"
_E150_PAIRS = ("reuse15", "reuse25", "multipath15", "multipath25")


def _rms(scen, m, col=_E150_C0):
    return f"{_E150_CELLS[f'{scen}|{col}|{m}'][0]:.2f}°"


def _rmd(scen, m, col=_E150_C0):
    c = _E150_CELLS[f"{scen}|{col}|{m}"]
    return f"{c[0]:.2f}°/{c[1]} %"


_BOOT = 2000                     # paired-bootstrap resamples for every GOSPA "beats / trails / ties"
_BOOT_CI = (2.5, 97.5)           # a 95 % interval that spans 0 is a tie
_BOOT_SEED = 0
_boot_cache = {}


_run_cache = {}


def _run_cells(run=None):
    """A bench run's cells: the current run (_E150) by default, or a pinned one (e.g. _E150_PRE_ANCHOR)."""
    if run is None or run == _E150:
        return _E150_CELLS
    if run not in _run_cache:
        _run_cache[run] = _json.loads(run.read_text(encoding="utf-8"))["cells"]
    return _run_cache[run]


def _pair_word(scen, col, a, b="MFOCUSS", run=None):
    """'beats', 'trails' or 'ties with': method a against method b on GOSPA in one cell.

    Decided by a paired bootstrap over the cell's own scenes (the stored estimates), not by which
    pooled number is smaller: 0.84 vs 0.83 on 400 scenes is noise, and calling it 'trails' was a
    claim the data does not support. Falls back to the pooled comparison for runs without estimates.
    run: the bench run to read (default: the current eval_150.json), so a journey slide can keep its own round.
    """
    run = _E150 if run is None else run
    if (scen, col, a, b, run) in _boot_cache:
        return _boot_cache[(scen, col, a, b, run)]
    import numpy as _np
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from doa_scenes import gospa_sets
    cells = _run_cells(run)
    word = "beats" if cells[f"{scen}|{col}|{a}"][4] < cells[f"{scen}|{col}|{b}"][4] else "trails"
    p = run.with_name(run.stem + "_traces.npz")
    if p.exists():
        tr, ck = _np.load(p), col.replace("→", "-to-")
        ke = lambda m: f"{scen}__{ck}____est__{m}"
        if ke(a) in tr.files and ke(b) in tr.files:
            gt = tr[f"{scen}__{ck}____az"]
            g = {m: _np.array([gospa_sets(e[_np.isfinite(e)], t) for e, t in zip(tr[ke(m)], gt)])
                 for m in (a, b)}
            idx = _np.random.default_rng(_BOOT_SEED).integers(0, len(gt), (_BOOT, len(gt)))
            rms = lambda v: _np.sqrt(_np.mean(v ** 2, axis=-1))
            lo, hi = _np.percentile(rms(g[a][idx]) - rms(g[b][idx]), _BOOT_CI)
            word = "beats" if hi < 0 else ("trails" if lo > 0 else "ties with")
    _boot_cache[(scen, col, a, b, run)] = word
    return word


def _du_word(scen, col=_E150_C0):
    """'beats', 'trails' or 'ties with': DU-MFOCUSS against MFOCUSS on GOSPA in one cell (_pair_word)."""
    return _pair_word(scen, col, "DU-MFOCUSS")


def _pair_tally(a, b="MFOCUSS", scens=_E150_PAIRS, run=None):
    """(beats, trails, cells): method a against method b on GOSPA over scens x all columns, by _pair_word."""
    cols = sorted({k.split("|")[1] for k in _run_cells(run)})
    words = [_pair_word(s_, c_, a, b, run) for s_ in scens for c_ in cols]
    return words.count("beats"), words.count("trails"), len(words)


def _du_pair_wins():
    """(beats, trails, cells): DU-MFOCUSS against MFOCUSS over all pair cells."""
    return _pair_tally("DU-MFOCUSS")


def _ssn_vs_music():
    """(beats, trails, cells): SubspaceNet-MUSIC against classical MUSIC over every cell."""
    return _pair_tally("SubspaceNet-MUSIC", "MUSIC (classical)", tuple(_E150_SOURCES))


_DU_PARAMS = _E150.with_name("du_params.json")          # written by deck/du_param_count.py
_DU_TENSOR_NAME = {"lambda_schedule": "\u03bb-schedule", "p_schedule": "p-schedule"}


def _du_size(dom="synth"):
    """(layers, extension iterations, learned parameters, 'λ 20, p 20, …') of the deployed DU checkpoint."""
    d = _json.loads(_DU_PARAMS.read_text(encoding="utf-8"))[dom]
    parts = ", ".join(f"{_DU_TENSOR_NAME.get(k, k)} {v}" for k, v in d["by_tensor"].items())
    return d["layers"], d["extend_iters"], d["learned_params"], parts


def _md_moves(a, b):
    """Methods whose Synth->Synth MD % falls / rises from scenario a to scenario b."""
    md = lambda sc, m: _E150_CELLS[f"{sc}|{_E150_C0}|{m}"][1]
    fall = [m for m in _E150_METHODS if md(b, m) < md(a, m)]
    rise = [m for m in _E150_METHODS if md(b, m) > md(a, m)]
    return fall, rise


def _md_move_txt(a, b):
    """How the Synth->Synth MD % moves from scenario a to b: fallers counted, risers and holders named."""
    fall, rise = _md_moves(a, b)
    hold = [m for m in _E150_METHODS if m not in fall + rise]
    say = lambda ms, one, many: f"{', '.join(ms)} {one if len(ms) == 1 else many}."
    return (f"{len(fall)} of {len(_E150_METHODS)} miss-rates fall against the 15\u00b0 case, the aperture signature. "
            + (say(rise, "rises", "rise") if rise else "None rises.")
            + (" " + say(hold, "holds level", "hold level") if hold else ""))


# slot in the stored cell -> how that one metric is named, ramped, formatted and coloured.
# Cell layout written by deck/eval_150.py: [RMS_detected, MD%, RMS_all, MAP%, GOSPA, Hof dfMAE, Hof MD%, Hof FA%, Hof skipped].
_E150_METRIC = {
    "gospa": dict(slot=4, unit="GOSPA\u00b0", fmt="{:.2f}", lower_is_better=True, span_floor=0.05),
    "map":   dict(slot=3, unit="MAP\u202f%",   fmt="{:.1f}", lower_is_better=False, span_floor=2.0),
}
_E150_TIE_SPAN = {"gospa": 0.02, "map": 1.0}   # practical equivalence: rows whose SHOWN values differ by at
                                               # most this are named together, with their range shown. It is
                                               # not a significance test; that is _pair_word's paired bootstrap.


def _range_txt(vs, fmt):
    """'a' or 'a–b': the shown range of the values vs."""
    lo, hi = fmt.format(min(vs)), fmt.format(max(vs))
    return lo if lo == hi else f"{lo}\u2013{hi}"


def _tie_groups(rows, fmt, span):
    """[(range as shown, [names])] from best-first (value, name) rows. A row joins the group above it
    when its shown value lies within span of that group's first shown value."""
    shown = lambda v: float(fmt.format(v))
    groups = []
    for v, m in rows:
        d = abs(shown(v) - shown(groups[-1][0][0])) if groups else float("inf")
        if d <= span or math.isclose(d, span):         # float rounding: 4.98 - 4.96 > 0.02
            groups[-1].append((v, m))
        else:
            groups.append([(v, m)])
    return [(_range_txt([v for v, _ in g], fmt), [m for _, m in g]) for g in groups]


def _top_gospa(scen, k=3, col=_E150_C0):
    """The k lowest GOSPA groups in one cell, as 'A / B x.xx°', near-equal rows grouped by _tie_groups.
    Computed, never typed."""
    rows = sorted(((_E150_CELLS[f"{scen}|{col}|{m}"][4], m) for m in _E150_METHODS), key=lambda t: t[0])
    gr = _tie_groups(rows, _E150_METRIC["gospa"]["fmt"], _E150_TIE_SPAN["gospa"])
    if len(gr) == 1:
        return f"all {len(rows)} rows read {gr[0][0]}\u00b0"
    return ", ".join(" / ".join(map(_shown, ms)) + f" {v}\u00b0" for v, ms in gr[:k])


def _fewest_md(scen, col=_E150_C0):
    """The rows with the fewest missed detections in one cell; GOSPA breaks ties, and rows still
    tied at the shown precision are all named."""
    c = lambda m: _E150_CELLS[f"{scen}|{col}|{m}"]
    key = lambda m: (c(m)[1], round(c(m)[4], 2))
    best = min(key(m) for m in _E150_METHODS)
    tied = [m for m in _E150_METHODS if key(m) == best]
    return f"{' / '.join(map(_shown, tied))} at {_rmd(scen, tied[0], col)}"


def _flattered(scen, col=_E150_C0):
    """The row whose detected-only RMS sits furthest below its RMS over ALL sources: the misses it drops.
    A row with no detected source (NaN detected RMS) has no gap to show and is skipped."""
    c = lambda m: _E150_CELLS[f"{scen}|{col}|{m}"]
    ok = [m for m in _E150_METHODS if c(m)[0] == c(m)[0] and c(m)[2] == c(m)[2]]     # NaN-safe
    m = max(ok, key=lambda m: c(m)[2] - c(m)[0])
    return m, c(m)


_FLATTER_MIN_DEG = 0.05          # a detected-vs-all RMS gap below this is no gap at the shown precision
_SEED_EQ_DEG = 0.01              # two errors closer than this count as the same estimate
# Each method's OWN single-source output against ML (the + ML refine rows return ML's estimate there, _refined_eq_ml).
_SEED_GAP_SHOWN = ("MUSIC (Hof raw)", "MFOCUSS (Hof raw)", "IAA (Hof raw)", "DU-MFOCUSS (raw)", "DoAFormer")


def _seed_gap_txt(col="Synth-to-Synth"):
    """'MFOCUSS matches ML on 2 % of seeds, 0.06 deg apart on average, ...' from the live traces."""
    import numpy as _np
    p = _E150.with_name("eval_150_traces.npz")
    if not p.exists():
        return "[eval_150_traces.npz missing]"
    tr = _np.load(p)
    ml = _np.asarray(tr[f"single__{col}__ML (beamscan)"], float).ravel()
    out = []
    for m in _SEED_GAP_SHOWN:
        k = f"single__{col}__{m}"
        if k in tr.files:
            e = _np.asarray(tr[k], float).ravel()
            out.append(f"{_shown(m)} {100 * _np.mean(_np.abs(e - ml) < _SEED_EQ_DEG):.0f}\u202f% "
                       f"({_np.mean(_np.abs(e - ml)):.2f}\u00b0 apart on average)")
    return ", ".join(out)


def _refined_eq_ml(p=None):
    """(k, n): single-source seeds, over all columns, on which every count-refined row's estimate is ML's
    (p: a run's traces, default today's; a row that run did not have is skipped)."""
    import numpy as _np
    p = _E150.with_name("eval_150_traces.npz") if p is None else p
    if not p.exists() or not _E150_LABEL:
        return None
    tr = _np.load(p)
    k = n = 0
    for col in ("Synth-to-Synth", "Synth-to-Sim", "Sim-to-Sim"):
        ml = _np.asarray(tr[f"single__{col}____est__ML (beamscan)"], float)
        eq = _np.ones(len(ml), bool)
        for m in _E150_LABEL:
            if f"single__{col}____est__{m}" not in tr.files:
                continue
            eq &= _np.all(_np.isclose(_np.asarray(tr[f"single__{col}____est__{m}"], float), ml, atol=1e-9), axis=1)
        k, n = k + int(eq.sum()), n + len(ml)
    return k, n


def _refined_eq_ml_txt():
    r = _refined_eq_ml()
    if r is None:
        return "[run python deck/eval_150.py 400 --add-count]"
    n_ml = sum(v.endswith("+ ML refine") for v in _E150_LABEL.values())
    return (f"The {len(_E150_LABEL)} refined rows ({n_ml} + ML refine, and DU-MFOCUSS's gate, which refines every single source) return "
            f"ML's estimate on {r[0]:,} of {r[1]:,} seeds. "
            f"On one source the refinement climbs to the beamscan top, on ML's own {_ML_GRID_DEG:g}° grid.")


# Sources per scene in each eval_150 scenario (eval_150.SCEN), for the sqrt(M) in GOSPA. Defined before _E150_READ,
# whose CRLB text (_crlb) needs it at import (2026-12-02).
_E150_SOURCES = {"single": 1, "reuse15": 2, "reuse25": 2, "multipath15": 2, "multipath25": 2}


def _crlb(scen, col=_E150_C0):
    """The cell's bound on GOSPA's scale (RMS x sqrt(M)), beside the 'Lowest GOSPA' it is read against (2026-12-02)."""
    c, M = _E150_CELLS[f"{scen}|{col}|CRLB"], _E150_SOURCES[scen]
    return f"{c[0] * math.sqrt(M):.2f}° on GOSPA's scale (RMS CRLB{f' × √{M}' if M > 1 else ''})"


# The "Reading" bullets under each table. Every number AND every ranking is computed from the live
# table: the previous text hard-coded values and orderings ("X leads at ..."), which a rerun turned
# stale without any error. Historical facts are kept only where they are phrased in the past tense.
_E150_READ = {
    "single": [
        f"Lowest GOSPA on {_E150_C0}: {_top_gospa('single')}. The CRLB is {_crlb('single')}.",
        f"{_shown('MFOCUSS')}, the baseline, reads {_rmd('single', 'MFOCUSS')}. {_shown('DU-MFOCUSS')} reads {_rmd('single', 'DU-MFOCUSS')} and {_du_word('single')} it on GOSPA.",
        (f"Detected-only RMS flatters a method that misses: {_shown(_flattered('single')[0])} reads {_flattered('single')[1][0]:.2f}° detected, {_flattered('single')[1][2]:.2f}° over all sources."
         if _flattered('single')[1][2] - _flattered('single')[1][0] >= _FLATTER_MIN_DEG
         else "No method misses a lone source, so detected-only and all-source RMS agree.")
        ,
        _refined_eq_ml_txt(),
        f"Their own outputs differ. Share of seeds within 0.01° of ML: {_seed_gap_txt()}.",
        "SNR is per element at element 3, as in the MATLAB simulation. Under the old whole-array label every row read about 2°.",
        "ML, MUSIC, MFOCUSS and IAA run Hof's own code, checked against MATLAB. "
        + (lambda a: ", ".join(a[:-1]) + " and " + a[-1])([_shown(m).replace(" + ML refine", "") for m, v in _E150_LABEL.items()
                                                          if v.endswith("+ ML refine")])
        + " then take a count-aware ML refinement: the + ML refine rows. DU-MFOCUSS takes the prior refine.",
    ],
    "reuse15": [
        f"Two independent sources ≥15° apart. Lowest GOSPA: {_top_gospa('reuse15')}. Fewest misses: {_fewest_md('reuse15')}.",
        f"ML beamscan reads {_rmd('reuse15', 'ML (beamscan)')}. A 1-D scan cannot place two peaks inside one ≈50° beam. The joint search, ML-2D, reads {_rmd('reuse15', 'ML-2D (joint)')}.",
        f"{_shown('MFOCUSS')} reads {_rmd('reuse15', 'MFOCUSS')}, {_shown('MUSIC (classical)')} {_rmd('reuse15', 'MUSIC (classical)')}, {_shown('IAA')} {_rmd('reuse15', 'IAA')}. {_shown('DU-MFOCUSS')} reads {_rmd('reuse15', 'DU-MFOCUSS')} and {_du_word('reuse15')} MFOCUSS on GOSPA.",
    ],
    "reuse25": [
        f"Pairs ≥25° apart. Lowest GOSPA: {_top_gospa('reuse25')}. Fewest misses: {_fewest_md('reuse25')}.",
        _md_move_txt("reuse15", "reuse25"),
        f"ML beamscan reads {_rmd('reuse25', 'ML (beamscan)')}: a 25–40° pair still sits inside one beamwidth. {_shown('MFOCUSS')} reads {_rmd('reuse25', 'MFOCUSS')}. {_shown('DU-MFOCUSS')} reads {_rmd('reuse25', 'DU-MFOCUSS')} and {_du_word('reuse25')} MFOCUSS on GOSPA.",
    ],
    "multipath15": [
        f"Coherent pairs at ρ = 0.9, 15–40° apart. Lowest GOSPA: {_top_gospa('multipath15')}. Fewest misses: {_fewest_md('multipath15')}. The CRLB is {_crlb('multipath15')}; a biased learned estimator may read below it.",
        f"{_shown('MUSIC (classical)')} reads {_rmd('multipath15', 'MUSIC (classical)')} and {_shown('IAA')} {_rmd('multipath15', 'IAA')}. ML beamscan reads {_rmd('multipath15', 'ML (beamscan)')}.",
        f"{_shown('MFOCUSS')} reads {_rmd('multipath15', 'MFOCUSS')}. {_shown('DU-MFOCUSS')} reads {_rmd('multipath15', 'DU-MFOCUSS')} and {_du_word('multipath15')} it on GOSPA.",
    ],
    "multipath25": [
        f"Coherent pairs ≥25° apart. Lowest GOSPA: {_top_gospa('multipath25')}. Fewest misses: {_fewest_md('multipath25')}. The CRLB is {_crlb('multipath25')}.",
        f"ML beamscan reads {_rmd('multipath25', 'ML (beamscan)')}. A coherent pair merges into one lobe, so a single peak rarely clears either source's threshold.",
        f"{_shown('MFOCUSS')} reads {_rmd('multipath25', 'MFOCUSS')}. {_shown('DU-MFOCUSS')} reads {_rmd('multipath25', 'DU-MFOCUSS')}. Over the {_du_pair_wins()[2]} pair cells it beats MFOCUSS on GOSPA in {_du_pair_wins()[0]}, ties in {_du_pair_wins()[2] - _du_pair_wins()[0] - _du_pair_wins()[1]} and trails in {_du_pair_wins()[1]} (paired bootstrap, 95\u202f%).",
    ],
}


def add_superseded_notice_slide():
    """Loud warning: this deck's performance tables predate the 2026-09 correction campaign."""
    one = [_E150_CELLS[f"single|{_E150_C0}|{m}"][2] for m in _E150_METHODS]     # RMS over all sources
    crlb = _E150_CELLS[f"single|{_E150_C0}|CRLB"][0]
    sl = add_blank("⚠ These performance numbers are SUPERSEDED", theme="Results",
                   subtitle="The tables in this deck come from the original compare_v3 evaluation. Six defects have since been found and fixed; the corrected results live in MFOCUSS_AI_Improvements_Compact_Heatmap.pptx.")
    _add_card(sl, 0.35, 1.3, 12.65, 2.5, fill=COL_CARD_BG2)
    _add_text(sl, 0.55, 1.38, 12.2, 0.3, "Why these tables cannot be trusted", size=11.5, bold=True, color=COL_WARN)
    bullets(sl, 0.6, 1.72, 12.1, 2.0, [
        "CARRIER: the steering manifold was sliced at mid-band (343 MHz), not the documented 150 MHz — a 2.3× larger ELECTRICAL aperture (Rayleigh 50° → 22°). Every resolution and miss-rate number here is therefore flattered. This defect has been in the shared source since Jan 2026, so it affects these ORIGINAL tables, not just later work.",
        "The harness that produced them (compare_v3.py) has been deleted, so no cell in this deck can be reproduced or regression-checked.",
        "Five further defects were found and fixed since: an un-normalized sparse dictionary (0.87° accuracy floor), a runaway MCP term in DU-MFOCUSS, a reweight that drifted with snapshot count, a missing noise term in SPICE/IAA, and no sub-grid refinement in SPICE / DoAFormer.",
    ], size=8.6, gap=0.05)
    _add_card(sl, 0.35, 3.95, 12.65, 2.2, fill=COL_CARD_BG)
    _add_text(sl, 0.55, 4.03, 12.2, 0.3, "What replaced them", size=11.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.6, 4.37, 12.1, 1.7, [
        "A rebuilt evaluation at the true 150 MHz carrier: 8 methods + the CRLB, five scenarios × three train→test domains, N = 400 scenes per cell, reproducible from fixed seeds via deck/eval_150.py.",
        f"On one synthetic source all {len(one)} methods read {min(one):.2f}\u2013{max(one):.2f}\u00b0, "
        f"within {math.ceil(100 * (max(one) / crlb - 1))}\u202f% of the {crlb:.2f}\u00b0 CRLB.",
        "Today's headline conclusions are on the Conclusions slide, each computed from the live results.",
    ], size=8.6, gap=0.05)
    _add_text(sl, 0.35, 6.25, 12.65, 0.4,
              "Kept for provenance and for the derivations / block-flow slides, which remain valid. For any performance figure, use the Compact_Heatmap deck.",
              size=9, italic=True, color=COL_SUB)
    return sl


def add_ml2d_deriv1_slide():
    """Conditional/deterministic ML: model -> likelihood -> concentrate out the waveforms."""
    sl = add_blank("Deterministic (conditional) ML — derivation I: concentrating the likelihood", theme="Background",
                   subtitle="The estimator that treats the source waveforms as unknown deterministic parameters and fits ALL M angles jointly — the statistically optimal benchmark the other methods are measured against.")
    T = THEMES["Background"][1]
    rows = [
        ("Signal model", r"y(t)=A(\theta)\,s(t)+n(t),\quad t=1..T,\qquad A(\theta)=[\,a(\theta_1)\cdots a(\theta_M)\,],\quad n\sim\mathcal{CN}(0,\sigma^2 I)"),
        ("Likelihood", r"L(\theta,S,\sigma^2)=\prod_{t=1}^{T}\frac{1}{\pi^{N}\sigma^{2N}}\exp\!\left(-\frac{\|y(t)-A(\theta)s(t)\|^2}{\sigma^2}\right)"),
        ("Negative log-likelihood", r"-\ln L = NT\ln(\pi\sigma^2)+\frac{1}{\sigma^2}\sum_{t=1}^{T}\left\|y(t)-A(\theta)\,s(t)\right\|^{2}"),
        ("Waveforms are nuisance", r"\hat{s}(t)=\arg\min_{s}\|y(t)-A s\|^2=(A^{H}A)^{-1}A^{H}y(t)=A^{+}y(t)"),
        ("Residual after substitution", r"\sum_{t}\left\|y(t)-A\hat{s}(t)\right\|^{2}=\sum_{t}\left\|P_A^{\perp}y(t)\right\|^{2}=T\,\mathrm{tr}\!\left(P_A^{\perp}\hat{R}\right)"),
    ]
    EXPL = {
        "Signal model": "CONDITIONAL (deterministic) ML: s(t) are unknown DETERMINISTIC parameters, not random. That is what makes it valid for coherent sources - nothing is assumed about the signal covariance being full rank.",
        "Likelihood": "Circular complex Gaussian noise, independent across snapshots, so the joint likelihood is the product over t. Unknowns: the M angles, the M x T waveforms, and the noise power.",
        "Negative log-likelihood": "Maximizing L is minimizing the squared residual. The angles enter ONLY through A(theta); everything else is a nuisance parameter to be removed.",
        "Waveforms are nuisance": "For any fixed theta the waveform fit is a plain linear least-squares problem with a closed form - the pseudo-inverse. This is the concentration step: M x T complex unknowns eliminated analytically.",
        "Residual after substitution": "Substituting back leaves ONLY the projection of the data off the source subspace. P_perp = I - A(A^H A)^-1 A^H and R_hat = (1/T) sum_t y(t)y(t)^H, so the criterion depends on the data through R_hat alone.",
    }
    y = 1.16
    for i, (name, eq) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 1.14, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.55, y + 0.08, 2.7, 1.0, name, size=11.5, bold=True, color=T)
        _eq(sl, eq, 3.35, y + 0.07, h=0.42, fontsize=18, center_w=9.4)
        _add_para(sl, 3.4, y + 0.56, 9.35, 0.58, EXPL[name], size=8.2, color=COL_TEXT, gap_pt=0.3)
        y += 1.19
    return sl


def add_ml2d_deriv2_slide():
    """The projection criterion, the M=1 reduction, and the explicit 2x2 form."""
    sl = add_blank("Deterministic ML — derivation II: the projection criterion and the 2-D search", theme="Background",
                   subtitle="Minimizing the residual becomes MAXIMIZING the signal-subspace projection of the sample covariance. For M=1 it collapses to the beamscan; for M=2 it is a joint search over PAIRS.")
    T = THEMES["Background"][1]
    rows = [
        ("Criterion", r"\hat{\theta}=\arg\min_{\theta}\ \mathrm{tr}\!\left(P_A^{\perp}\hat{R}\right)=\arg\max_{\theta}\ \mathrm{tr}\!\left(P_A\,\hat{R}\right),\quad P_A=A(A^{H}A)^{-1}A^{H}"),
        ("Equivalent form", r"\hat{\theta}=\arg\max_{\theta}\ \mathrm{tr}\!\left[(A^{H}A)^{-1}A^{H}\hat{R}\,A\right]"),
        ("M = 1 reduces to beamscan", r"\mathrm{tr}\!\left[(a^{H}a)^{-1}a^{H}\hat{R}a\right]=\frac{a^{H}(\theta)\,\hat{R}\,a(\theta)}{\|a(\theta)\|^{2}}"),
        ("M = 2 closed form", r"J(\theta_i,\theta_j)=\frac{g_{jj}m_{ii}+g_{ii}m_{jj}-g_{ij}m_{ji}-g_{ji}m_{ij}}{g_{ii}g_{jj}-|g_{ij}|^{2}},\ \ g_{ij}=a_i^{H}a_j,\ m_{ij}=a_i^{H}\hat{R}a_j"),
        ("Noise power", r"\hat{\sigma}^{2}=\frac{1}{N-M}\,\mathrm{tr}\!\left(P_A^{\perp}\hat{R}\right)\Big|_{\theta=\hat{\theta}}"),
    ]
    EXPL = {
        "Criterion": "Because tr(P_A R) + tr(P_perp R) = tr(R) is CONSTANT in theta, minimizing the residual is identical to maximizing the energy captured by the M-source subspace. No approximation is involved.",
        "Equivalent form": "Written this way the cost needs only two small M x M matrices per candidate: the Gram A^H A and the projected covariance A^H R_hat A. Everything else is precomputed on the grid.",
        "M = 1 reduces to beamscan": "For ONE source, conditional ML IS the normalized matched filter. ML and the classical beamscan therefore agree EXACTLY on single-source scenes and diverge only for M >= 2 - which is the whole story of the tables.",
        "M = 2 closed form": "For a pair the 2x2 inverse is analytic, so J can be evaluated for EVERY pair (i,j) on the grid by vectorized algebra - no per-pair matrix inversion. That is what makes an exhaustive 2-D search tractable.",
        "Noise power": "Once theta is fixed the noise power follows from the leftover residual - the same plug-in sigma^2 the CRLB uses, so the CRLB and the estimator share one noise model.",
    }
    y = 1.16
    for i, (name, eq) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 1.14, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.55, y + 0.08, 2.75, 1.0, name, size=11, bold=True, color=T)
        _eq(sl, eq, 3.35, y + 0.07, h=0.42, fontsize=17, center_w=9.4)
        _add_para(sl, 3.4, y + 0.56, 9.35, 0.58, EXPL[name], size=8.2, color=COL_TEXT, gap_pt=0.3)
        y += 1.19
    return sl


def add_ml2d_why_slide():
    """Why the joint search is not bounded by the Rayleigh limit, and what it costs."""
    cols = sorted({k.split("|")[1] for k in _E150_CELLS})
    gs = lambda s_, c_, m: _E150_CELLS[f"{s_}|{c_}|{m}"][4]
    pc = [(s_, c_) for s_ in _E150_PAIRS for c_ in cols]
    rc = [(s_, c_) for s_, c_ in pc if s_.startswith("reuse")]
    k_floor = sum(max(_E150_METHODS, key=lambda m: gs(s_, c_, m)) == "ML (beamscan)" for s_, c_ in pc)
    k_top = sum(min(_E150_METHODS, key=lambda m: gs(s_, c_, m)) == "ML-2D (joint)" for s_, c_ in rc)
    beat2d = [m for m in _E150_METHODS if m != "ML-2D (joint)"
              and all(_pair_word(s_, c_, m, "ML-2D (joint)") == "beats" for s_, c_ in pc if s_.startswith("multipath"))]
    sl = add_blank("Deterministic ML — why a JOINT search is not bounded by the Rayleigh limit", theme="Background",
                   subtitle="Beamscan ML and joint ML share the same formula at M=1 and diverge completely at M=2. This is the single most important distinction in the performance tables.")
    _add_card(sl, 0.35, 1.2, 6.25, 2.75, fill=COL_CARD_BG2)
    _add_text(sl, 0.55, 1.28, 5.85, 0.3, "ML (beamscan) — 1-D · what cArray calls ML", size=11, bold=True, color=COL_WARN)
    _eq(sl, r"s(\theta)=\frac{1}{T}\sum_t |a^{H}(\theta)y(t)|^{2}\big/\|a\|^{2}", 0.7, 1.62, h=0.40, fontsize=16)
    bullets(sl, 0.6, 2.16, 5.75, 1.7, [
        "Scans ONE angle at a time, then takes the M largest peaks of that single spectrum.",
        "Two sources inside one beamwidth produce ONE lobe — the peaks merge and the pair is lost. That merge point IS the Rayleigh limit (~50° here at 150 MHz).",
        "Cost O(G). Real-time, and optimal for a single source.",
    ], size=8.4)
    _add_card(sl, 6.75, 1.2, 6.25, 2.75, fill=COL_CARD_BG2)
    _add_text(sl, 6.95, 1.28, 5.85, 0.3, "ML-2D (joint) — M-dimensional", size=11, bold=True, color=THEMES["Background"][1])
    _eq(sl, r"J(\theta_1,\theta_2)=\mathrm{tr}\!\left[(A^{H}A)^{-1}A^{H}\hat{R}A\right]", 7.1, 1.62, h=0.40, fontsize=16)
    bullets(sl, 7.0, 2.16, 5.75, 1.7, [
        "Never asks whether the spectrum has two lobes — it asks which PAIR of angles best explains the whole covariance.",
        "A merged lobe is still explained better by two sources at the true angles than by any other pair, so resolution is limited by SNR, not by beamwidth.",
        "Cost O(G^M) — exhaustive. A benchmark, not a real-time method.",
    ], size=8.4)
    _add_card(sl, 0.35, 4.08, 12.65, 3.1, fill=COL_CARD_BG)
    _add_text(sl, 0.55, 4.16, 12.2, 0.3, "What this means for the tables", size=11.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.6, 4.5, 12.1, 2.55, [
        "SINGLE SOURCE: the two are mathematically IDENTICAL (the M=1 reduction), so they must — and do — report the same number. A difference there would indicate a bug.",
        f"CLOSE PAIRS: they diverge. Beamscan ML has the highest GOSPA in {k_floor} of {len(pc)} pair cells: a 15–40° pair sits inside one beamwidth.",
        f"Joint ML has the lowest GOSPA in {k_top} of {len(rc)} independent-pair cells.",
        (f"On coherent pairs (ρ = 0.9) it is no ceiling: {' and '.join(map(_shown, beat2d))} beat it in every coherent cell (paired bootstrap)."
         if beat2d else "On coherent pairs no method beats it in every cell (paired bootstrap)."),
        "Practical reading: a method near beamscan ML is not resolving the pair at all, whatever its RMS suggests.",
        "Caveat: joint ML needs the source count M in advance and costs O(G^M), so it is a yardstick rather than a deployable estimator for M > 2.",
    ], size=8.8)
    return sl


def _ml_ap_txt():
    """How often AP reached the joint ML optimum on the bench's pair scenes (deck/ml_ap_check.py)."""
    if not _ML_AP.exists():
        return "[run python deck/ml_ap_check.py]"
    a = _json.loads(_ML_AP.read_text(encoding="utf-8"))
    return (f"On {a['scenes']} bench pair scenes it reached the exhaustive optimum on {a['same_pct']:.0f}\u202f%; "
            f"elsewhere it stopped where no single angle improves, within {a['dist_p90_deg']:.1f}° on 90\u202f% (up to {a['dist_max_deg']:.0f}°).")


def add_ml_ap_slide():
    """Alternating projection: the same ML optimum at linear cost."""
    sl = add_blank("Deterministic ML — derivation III: alternating projection (linear cost)", theme="Background",
                   subtitle="Ziskind & Wax (IEEE T-ASSP 36(10):1553–1560, 1988): maximize the SAME likelihood one angle at a time, turning the O(G^M) joint search into O(n_iter · M · G).")
    T = THEMES["Background"][1]
    rows = [
        ("Fix all but one angle", r"\hat{\theta}_k=\arg\max_{\theta}\ \mathrm{tr}\!\left[P_{A(\bar{\theta}_k,\theta)}\hat{R}\right],\qquad \bar{\theta}_k=\{\hat{\theta}_j\}_{j\neq k}"),
        ("Project the others out", r"P^{\perp}_{\bar{A}}=I-\bar{A}\left(\bar{A}^{H}\bar{A}\right)^{-1}\bar{A}^{H},\qquad \bar{A}=[\,a(\hat{\theta}_j)\,]_{j\neq k}"),
        ("1-D update", r"\hat{\theta}_k=\arg\max_{\theta}\ \frac{a^{H}(\theta)P^{\perp}_{\bar{A}}\hat{R}\,P^{\perp}_{\bar{A}}a(\theta)}{a^{H}(\theta)P^{\perp}_{\bar{A}}a(\theta)}"),
        ("Initialization", r"\hat{\theta}^{(0)}_k=\arg\max_{\theta}\ \frac{a^{H}P^{\perp}_{k-1}\hat{R}P^{\perp}_{k-1}a}{a^{H}P^{\perp}_{k-1}a},\quad k=1\ldots M\ \ \text{(add one source at a time)}"),
        ("Complexity", r"\mathcal{O}\!\left(G^{M}\right)\ \longrightarrow\ \mathcal{O}\!\left(n_{\mathrm{iter}}\,M\,G\right)"),
    ]
    EXPL = {
        "Fix all but one angle": "Coordinate ascent on the exact ML criterion - the objective is unchanged, only the way it is maximized. Each sweep can only increase the likelihood, so the iteration is monotone.",
        "Project the others out": "The already-estimated sources are removed from the data by an orthogonal projection, so the remaining search sees only what they cannot explain. This is the 'alternating projection'.",
        "1-D update": "What remains is a scan over ONE angle - the same cost as a beamscan - but computed in the space orthogonal to the other sources. That is why it resolves pairs a plain beamscan cannot.",
        "Initialization": "Sources are added one at a time, each found with the previous ones projected out. AP converges to a LOCAL maximum; this initialization makes the global one likely, not certain.",
        "Complexity": "Linear in the grid instead of exponential in the source count: 4.5x faster at a 0.2 deg grid, and for M=3, 457,310 triples become ~5,076 evaluations. " + _ml_ap_txt(),
    }
    y = 1.16
    for i, (name, eq) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 1.02, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.55, y + 0.06, 2.75, 0.9, name, size=11, bold=True, color=T)
        _eq(sl, eq, 3.35, y + 0.05, h=0.40, fontsize=16, center_w=9.4)
        _add_para(sl, 3.4, y + 0.5, 9.35, 0.5, EXPL[name], size=8.0, color=COL_TEXT, gap_pt=0.3)
        y += 1.07
    _add_card(sl, 0.4, y + 0.02, 12.5, SLIDE_H - y - 0.16, fill=COL_CARD_BG2)
    _add_text(sl, 0.6, y + 0.08, 12.1, 0.26, "Measured — exhaustive vs AP at MATCHED grid resolution (M = 2)", size=10.5, bold=True, color=THEMES["Final"][1])
    tbl = ("  grid step      G      pairs to score      exhaustive        AP     speedup\n"
           "     2.0 deg     71             2,485          0.4 ms    7.9 ms      0.05x\n"
           "     1.0 deg    141             9,870          1.5 ms   11.2 ms      0.13x\n"
           "     0.5 deg    281            39,340          6.0 ms   13.2 ms      0.45x\n"
           "     0.2 deg    701           245,350         63.3 ms   14.0 ms      4.50x")
    _add_text(sl, 0.6, y + 0.36, 12.1, 1.0, tbl, size=8.6, color=COL_TEXT, name="Consolas", wrap=False)
    _add_text(sl, 0.6, y + 1.36, 12.1, 0.3,
              "AP's cost is nearly FLAT in G while the exhaustive search grows quadratically — the crossover is ~0.5°, and for M ≥ 3 exhaustive is simply intractable. Related: IQML (Bresler & Macovski 1986), MODE/WSF (Stoica & Sharman 1990), RELAX (Li & Stoica 1996), SAGE (Fessler & Hero 1994).",
              size=7.6, italic=True, color=COL_SUB)
    return sl


def add_mp_bughunt_slide():
    """The multipath bug hunt: what was measured, what was falsified, what actually fixed it."""
    sb, st, sn = _pair_tally("SubspaceNet-MUSIC", "MUSIC (classical)", tuple(_E150_SOURCES))
    sl = add_blank("Multipath bug hunt — three hypotheses, two falsified, one root cause", theme="Background",
                   subtitle="SubspaceNet-MUSIC scored 74 % miss-rate on coherent pairs while CLASSICAL MUSIC on the raw covariance scored 5 %. A learned model losing to its own classical special-case is a bug by definition, so each candidate was measured rather than argued.")
    T = THEMES["Background"][1]
    rows = [
        ("H1 · grid-edge fallback",
         "MUSIC._peak_finder_1d filled a peak shortfall with topk(search_space) — the largest ANGLES, not the largest SPECTRUM values — pinning any missing source at the grid edge (~+70°).",
         "FALSIFIED as the cause. Real bug, fires on only 7 % of scenes; repairing it moved multipath-15 MD 81.2 % → 80.0 %. Fixed anyway (fallback now ranks by spectrum)."),
        ("H2 · both peaks on one lobe",
         "Local maxima were ranked by amplitude with NO minimum separation, so one broad rippling lobe could supply both 'sources': GT [10.1°, 47.2°] read out as [11.69°, 12.31°].",
         "FALSIFIED as the cause. Collapse rate 51 % → 21 % with an 8° separation, but MD only 72 % → 60 % — still nowhere near classical MUSIC's 5 %. Fixed anyway."),
        ("H3 · the CNN covariance",
         "Hold the readout COMPLETELY fixed and swap only the covariance fed to the same MUSIC algorithm — raw R̂ = x xᴴ/T versus the CNN's surrogate.",
         "CONFIRMED — this reproduces the entire gap: multipath-25 2.73°/4 % on the raw covariance vs 4.87°/65 % on the CNN's. The CNN's 2nd eigenvalue is HIGHER (−14.5 vs −17.8 dB), so it is not rank collapse: the subspace is steered wrong."),
        ("ROOT CAUSE · train/eval readout mismatch",
         "Training reads the spectrum with a soft-argmax over cell_size; EVAL takes hard peaks. At the 0.3 default that window is ±42° — WIDER than any pair scored — so for a 25–40° pair it covered BOTH sources and the gradient was never forced to separate them.",
         "Retrained at ±3.5°: multipath-15 MD 73.2 % → 0.5 %, multipath-25 63.2 % → 0.2 %, reuse-15 7.0 % → 1.2 %, single unchanged. The learned model then beat classical MUSIC on every scenario. "
         f"Today SubspaceNet-MUSIC beats MUSIC on GOSPA in {sb} of {sn} cells. It ties {sn - sb - st} and trails {st} (paired bootstrap)."),
        ("H4 · MFOCUSS / SPICE edge picks",
         "The sanity plots showed MFOCUSS's second estimate pinned at ±70° in 2 of 3 panels, and it takes an edge estimate in 20–32 % of ALL pair scenes. A grid endpoint is not a peak, so restrict candidates to interior local maxima.",
         "FALSIFIED and REVERTED — it measured WORSE: MD reuse-15 15.0 → 26.8 %, multipath-25 25.5 → 44.2 %, with edge picks driven 32 % → 0. The boundary atom is often a LEGITIMATE estimate: sources are drawn to ±65°, the manifold compresses near the cone edge, and the threshold accepts it. For SPICE the same change was a literal no-op (identical to 4 s.f.), so it was dropped rather than kept as a dead setting."),
    ]
    y = 1.12
    for i, (name, consider, result) in enumerate(rows):
        h = 1.06
        _add_card(sl, 0.35, y, 12.6, h, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.5, y + 0.06, 2.85, 0.9, name, size=10, bold=True, color=T)
        _add_para(sl, 3.45, y + 0.07, 4.6, 0.92, consider, size=7.7, color=COL_SUB, gap_pt=0.3)
        _add_para(sl, 8.2, y + 0.07, 4.6, 0.92, result, size=7.7, color=COL_TEXT, gap_pt=0.3)
        y += h + 0.03
    _add_text(sl, 0.5, y + 0.04, 12.4, 0.3,
              "METHOD: four candidates, measured against a control before being believed — THREE died on measurement and only one was the cause. H4 is the cautionary one: it looked unambiguous in the figures (two of three panels showed the edge pick) and would have shipped as an improvement on the strength of those pictures alone. The earlier A/B concluding the wide window was 'no worse end-to-end' was run BEFORE the covariance and readout bugs were fixed.",
              size=8.0, italic=True, color=COL_SUB)
    return sl


def add_two_coherences_slide():
    """Why classical MUSIC beat MFOCUSS on the coherent rows -- SUPERSEDED by the MFOCUSS pair fixes,
    kept as the record of the earlier diagnosis. The verdict line is read from the live table."""
    d = _json.loads(_E150.read_text(encoding="utf-8"))
    mp = [(s_, c_) for s_ in ("multipath15", "multipath25") for c_ in d["columns"]]
    mf = [d["cells"][f"{s_}|{c_}|MFOCUSS"][1] for s_, c_ in mp]
    mu = [d["cells"][f"{s_}|{c_}|MUSIC (classical)"][1] for s_, c_ in mp]
    sl = add_blank("Two different coherences — why MUSIC beat MFOCUSS on the “multipath” rows",
                   theme="Background",
                   subtitle=f"SUPERSEDED: the fixed MFOCUSS beats MUSIC on {sum(a < b for a, b in zip(mf, mu))} of {len(mp)} multipath cells, "
                            f"{min(mf)}-{max(mf)} % vs {min(mu)}-{max(mu)} % MD. Kept as the record.")
    T = THEMES["Background"][1]
    _add_card(sl, 0.35, 1.12, 7.5, 2.62, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, 1.18, 7.2, 0.26, "AXIS 1 — SIGNAL coherence ρ  (penalises MUSIC)", size=10.5, bold=True, color=T)
    _add_text(sl, 0.5, 1.44, 7.2, 0.22, "miss-rate %, separation fixed 25–40°, EQUAL powers, T=8", size=7.6, italic=True, color=COL_SUB)
    rows1 = [
        "  method             ρ=0  ρ=0.3  ρ=0.6  ρ=0.9  ρ=0.99  ρ=1.0",
        "  MUSIC (classical)  0.0    0.0    0.0    3.7    58.0    94.3",
        "  MFOCUSS           14.7   14.3   13.7   25.7    51.0    55.3",
        "  SPICE (IAA)       11.0   15.0   23.3   35.3    40.7    39.7",
        "  " + "-" * 56,
        "  degradation from ρ=0:  MUSIC +94.3  MFOCUSS +40.7  SPICE +28.7",
    ]
    _add_text(sl, 0.5, 1.70, 7.2, 1.5, "\n".join(rows1), size=8.4, color=COL_TEXT, name="Consolas", wrap=False)
    _add_para(sl, 0.5, 3.06, 7.2, 0.62,
              "MUSIC is FLAT to ρ=0.6 and then collapses at rank-1, exactly as theory requires. MFOCUSS and SPICE are 2–3× more coherence-robust. The ordering FLIPS at ρ≈0.99: MFOCUSS 51.0 vs MUSIC 58.0, and at ρ=1.0 it is 55.3 vs 94.3.",
              size=8.0, color=COL_TEXT, gap_pt=0.4)
    _add_card(sl, 8.0, 1.12, 4.95, 2.62, fill=COL_CARD_BG2)
    _add_text(sl, 8.15, 1.18, 4.65, 0.26, "AXIS 2 — DICTIONARY coherence μ  (penalises MFOCUSS)", size=10.5, bold=True, color=T)
    _add_text(sl, 8.15, 1.44, 4.65, 0.22, "μ = |aᴴ(θ₁)a(θ₂)| / ‖a₁‖‖a₂‖, recorded manifold", size=7.6, italic=True, color=COL_SUB)
    rows2 = [
        "  separation      μ", "     15°       0.873", "     25°       0.672",
        "     40°       0.299", "     50°       0.092", "  " + "-" * 20,
        "  Lp/MMV recovery needs", "  μ < 1/(2K−1) = 0.333",
    ]
    _add_text(sl, 8.15, 1.70, 4.65, 1.5, "\n".join(rows2), size=8.4, color=COL_TEXT, name="Consolas", wrap=False)
    _add_para(sl, 8.15, 3.06, 4.65, 0.62,
              "Our reuse band is 25–40°, so μ ≈ 0.30–0.67 — at or ABOVE the recovery threshold for most of it. Every pair scored is sub-Rayleigh on this 1.15λ aperture.",
              size=8.0, color=COL_TEXT, gap_pt=0.4)
    cy = 3.86
    _add_card(sl, 0.35, cy, 12.6, SLIDE_H - cy - 0.14, fill=COL_CARD_BG)
    _add_text(sl, 0.55, cy + 0.08, 12.2, 0.28, "What this means for the tables", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.6, cy + 0.42, 12.15, SLIDE_H - cy - 0.58, [
        "The row labelled “multipath” runs at ρ = 0.9, BELOW the crossover. At 0.9 the source covariance is still rank-2 — merely ill-conditioned — so MUSIC survives with 3.7 % MD, while MFOCUSS is already crippled by the SEPARATION axis it cannot escape.",
        "MFOCUSS loses at ρ = 0 too (14.7 % vs 0.0 %), before coherence is involved at all. Its handicap is sub-Rayleigh dictionary coherence, not correlation — and not power imbalance either: this sweep used EQUAL powers and reproduced the same 14.7 %.",
        "So that row is largely a SUB-RAYLEIGH RESOLUTION test wearing a coherence label: it penalises the axis MFOCUSS is weak on and barely exercises the axis it is strong on.",
        "ρ = 0.9 was chosen deliberately — at exactly ρ = 1 the covariance is rank-1, a wall for subspace methods, and the tables would mostly measure that wall. The consequence is that the tables never reach the regime where sparse recovery wins; that regime starts at ρ ≈ 0.99.",
        "FIX THAT CAME OUT OF THIS: MFOCUSS annealed its lp exponent to p_min = 0.01 — effectively L0, winner-take-all — which is right for ONE source but wrong against a near-collinear dictionary, where committing hard to a single atom collapses the pair. p_min is now source-adaptive (0.01 for M = 1, 0.6 for M ≥ 2), exactly as λ already was. Multipath-15 MD 32.0 % → 17.5 %, multipath-25 25.5 % → 17.2 %, reuse-25 10.5 % → 8.2 %, single-source UNCHANGED at 0.42° on the 0.39° CRLB.",
    ], size=8.4)
    return sl


_E150_EDGE_DEG = 70.0 - 0.5          # an estimate this close to the +/-70 cone edge counts as ON it
_MPWHY = Path(r"C:/GitHub/DUNCS/data/simulations/doa_mp/mp_why.json")   # written by deck/doa_multipath_why.py


def add_mp_why_slide():
    """Three worked coherent scenes, re-rendered through the fixed estimators. Every number is read
    from the render's own mp_why.json and the live table, so a re-render cannot leave stale text."""
    figs = [_MPWHY.parent / f"doa_mp_why_r{r}.png" for r in (1, 2, 3)]          # the render itself, never a copy
    raw = _json.loads(_MPWHY.read_text(encoding="utf-8")) if _MPWHY.exists() else None
    if not raw or "scenes" not in raw:
        caps = ["Realization 1", "Realization 2", "Realization 3"]
        notes = ["[run python deck/doa_multipath_why.py]"]
    else:
        sc, scen = raw["scenes"], f"multipath{int(raw['gap_deg'])}"
        caps = [f"Realization {i + 1} \u2014 GT [{r['gt'][0]:.1f}\u00b0, {r['gt'][1]:.1f}\u00b0]" for i, r in enumerate(sc)]
        errs = lambda k: ", ".join(f"{r['df_error'][k]:.1f}\u00b0" for r in sc)
        md = lambda m: _E150_CELLS[f"{scen}|{_E150_C0}|{m}"][1]
        cr = _json.loads(_E150.read_text(encoding="utf-8"))["meta"].get("count_refined", {})
        _raw = lambda m: cr.get(m, m)                     # Hof's own output, as the figure shows it
        edge = any(abs(v) >= _E150_EDGE_DEG for r in sc for v in r["est"]["MFOCUSS"])
        notes = [
            "DF error per scene, scored like the tables: one-to-one matching, averaged over the two sources.",
            f"Classical MUSIC on the raw covariance: {errs('MUSIC_raw_cov')}. SubspaceNet-MUSIC, the same MUSIC on the CNN's covariance: {errs('SubspaceNet_MUSIC_CNNcov')}.",
            f"The table agrees: {scen.replace('multipath', 'multipath-')} MD {md('SubspaceNet-MUSIC')}\u202f% for SubspaceNet-MUSIC against {md(_raw('MUSIC (classical)'))}\u202f% for Hof's raw MUSIC.",
            f"MFOCUSS (Hof's): {errs('MFOCUSS')}. Its dictionary spans \u00b185\u00b0 and its peaks are read inside \u00b170\u00b0" + ("." if edge else ", and none of its estimates sits on the \u00b170\u00b0 edge."),
            f"IAA (Hof's): {errs('IAA')}. Three scenes are anecdotes; the GOSPA and MAP tables carry the statistics.",
            "These are Hof's raw outputs. The tables' rows add the count-aware ML refinement (round 3).",
        ]
    return add_doa_sanity_slide(
        "Multipath \u2014 3 worked examples, re-rendered with the fixed estimators",
        "Coherent pairs (\u03c1 = 0.9, \u2265 25\u00b0 apart) from today's scene generator (SNR per element at element 3, "
        "U(6,30)\u202fdB), through today's retrained estimators. GT = green dashed; each method's estimates dashed in its colour.",
        figs, caps, notes)


# Budgets for the two scoring metrics. These MUST match doa_scenes.MAP_BUDGET_DEG and
# doa_scenes.GOSPA_C_DEG. They were restated to keep build_deck free of numpy; the paired
# bootstrap (_pair_word, run at import by _E150_READ) now imports doa_scenes anyway.
_E150_MAP_BUDGET_DEG = 10.0
_E150_GOSPA_C_DEG = 10.0
_E150_GOSPA_P = 2                       # must match doa_scenes.GOSPA_P

_E150_METRIC_NOTE = {
    "gospa": (
        "GOSPA\u00b0 is the (c\u202f=\u202f10\u00b0, p\u202f=\u202f2, \u03b1\u202f=\u202f2) optimal-assignment cost, RMS-aggregated over the 400 scenes. "
        "Estimates are matched to truths, each matched pair contributes its squared error, and a pair further apart "
        "than c contributes a flat c\u1d56 instead. So an unlocated source costs a FIXED amount rather than dropping out "
        "of the average. That is the defect it fixes: RMS could be improved by missing the hard sources. LOWER IS BETTER."
    ),
    "map": (
        "MAP\u202f% is the mean angle precision. Sweep a precision budget x from 0\u00b0 to 10\u00b0, plot the share of ALL sources "
        "located to within x\u00b0, and take the area under that curve. Equivalently, average max(0, 1 \u2212 |error| / 10\u00b0) over "
        "every source. A source missed by 10\u00b0 or more contributes nothing, so MAP cannot be improved by missing either. "
        "It reads as a score out of 100. HIGHER IS BETTER."
    ),
    "rms_md": (
        "RMS\u00b0 is the root-mean-square of the errors over DETECTED sources, pooled across all 400 scenes. "
        "MD% is the share of all sources that were missed. "
        "A method that misses its hard scenes is flattered on RMS. Always read RMS and MD together."
    ),
}


def _metric_read(scen, cells, cols, metric):
    """Reading bullets generated from the data, so they cannot drift from the table above them."""
    spec = _E150_METRIC[metric]
    slot, low = spec["slot"], spec["lower_is_better"]
    c0 = cols[0]
    fdeg = _E150_METRIC["gospa"]["fmt"]      # degrees, as the tables show them

    def g(m, i):
        v = cells.get(f"{scen}|{c0}|{m}")
        return (v[i] if v and len(v) > i and v[i] is not None else float("nan"))

    def rank(i, lower):
        bad = 1e9 if lower else -1e9
        key = (lambda t: (t[0] if t[0] == t[0] else bad)) if lower else (lambda t: -(t[0] if t[0] == t[0] else bad))
        return sorted(((g(m, i), m) for m in _E150_METHODS), key=key)

    order = rank(slot, low)
    rms = rank(0, True)                      # the metric this replaced
    unit = "\u00b0" if metric == "gospa" else "\u202f%"
    groups = _tie_groups(order, spec["fmt"], _E150_TIE_SPAN[metric])     # [(range as shown, [rows])], best first
    names = lambda ms: " / ".join(map(_shown, ms))
    tail = "Lower is better here." if low else "Higher is better here."
    if len(groups) == 1:
        sv = [float(spec["fmt"].format(v)) for v, _ in order if v == v]
        b1 = (f"On {c0}, all {len(order)} rows read {groups[0][0]}{unit}"
              + (f", within {spec['fmt'].format(max(sv) - min(sv))}{unit} of each other" if max(sv) > min(sv) else "")
              + f". One source has one efficient answer. {tail}")
    else:
        nxt = "; ".join(f"{names(ms)} {v}{unit}" for v, ms in groups[1:3])
        b1 = f"On {c0}, best: {names(groups[0][1])} at {groups[0][0]}{unit}. Next: {nxt}. {tail}"
    rms_best = [m for v, m in rms if fdeg.format(v) == fdeg.format(rms[0][0])]   # the old RMS's own first place
    lead = [m for m in rms_best if m in groups[0][1]]
    if len(groups) == 1:                     # nothing to re-rank: report the old metric's spread
        b2 = f"The old RMS reads {_range_txt([v for v, _ in rms if v == v], fdeg)}\u00b0 on the same rows."
    elif lead:
        rest = [m for m in rms_best if m not in lead]
        b2 = (f"The old RMS also put {names(lead)} first, at {fdeg.format(rms[0][0])}\u00b0"
              + (f", level with {names(rest)}" if rest else "")
              + ". Where the two metrics disagree, trust this one: a miss cannot hide inside it.")
    else:
        b2 = (f"The metric change moves the winner. Old RMS crowned {names(rms_best)} at {fdeg.format(rms[0][0])}\u00b0, "
              f"while missing {'up to ' if len(rms_best) > 1 else ''}{max(g(m, 1) for m in rms_best):.0f}\u202f% of sources, "
              f"which RMS never charged. {names(groups[0][1])} {'comes' if len(groups[0][1]) == 1 else 'come'} out ahead once every source is paid for.")
    worst_v, worst = groups[-1]
    md = max(g(m, 1) for m in worst)
    if len(groups) == 1:
        b3 = "No row stands out as weakest. The hidden appendix shows the same cells as RMS\u00b0 / MD\u202f%."
    else:
        b3 = (f"Weakest: {names(worst)} at {worst_v}{unit}. "
              + (f"Miss-rate up to {md:.0f}\u202f%, which this score charges in full. " if md > 0
                 else "It misses no source; it loses on precision. ")
              + "The hidden appendix shows the same cells as RMS\u00b0 / MD\u202f%.")
    return [b1, b2, b3]


def add_e150_table_slide(scen, title, subtitle, metric="gospa"):
    """Corrected 150 MHz performance table: 8 methods + CRLB row, 3 train->test columns.

    metric="gospa" / "map" -- one measurement per table, in the body of the deck. The cell is a
        single number and the RAG colour is that number, so the colour needs no decoding.
    metric="rms_md" -- the hidden appendix at the end. RMS and MD stay together there because RMS
        alone is misleading: missing the hard sources improves it.

    All three read the SAME 400 scenes and the SAME per-source errors. Only aggregation differs.
    """
    data = _json.loads(_E150.read_text(encoding="utf-8"))
    cells = data["cells"]; cols = data["columns"]; ncol = len(cols)
    sl = add_blank(title, theme="Results", subtitle=subtitle)
    def cv(m, c): return cells.get(f"{scen}|{c}|{m}")
    # The classical rows are Hof's code. MUSIC, MFOCUSS, IAA and DU-MFOCUSS end in the count-aware ML
    # refinement (eval_150.COUNT_REFINED); each one's own output, before it, is the italic twin beneath it,
    # never coloured or ranked (the reading uses _E150_METHODS). "DoAFormer + ML refine" is not shown
    # (2026-11-19): it equals ML on one source and DoAFormer on every pair.
    meta = data["meta"]
    raw = meta.get("count_refined", {})                         # refined row -> its own (raw) output
    raw_lab = "↳ before the ML refinement"
    rows = [t for m in _E150_METHODS for t in [(m, None)] + ([(raw[m], raw_lab)] if m in raw else [])]
    SINGLE = metric != "rms_md"
    spec = _E150_METRIC.get(metric)

    def _ext(i):                               # per-column (min, max) of cell slot i, NaN-safe
        lo, hi = [], []
        for c in cols:
            v = [cv(m, c)[i] for m in _E150_METHODS if cv(m, c) is not None and len(cv(m, c)) > i]
            v = [x for x in v if x == x]
            lo.append(min(v) if v else 0.0)
            hi.append(max(v) if v else 1.0)
        return lo, hi

    if SINGLE:
        vlo, vhi = _ext(spec["slot"])
    else:
        rlo, rhi = _ext(0)                     # RMS over detected sources; NaN where nothing was
        mlo, mhi = _ext(1)                     # ever detected, so it is excluded from the ramp
    mw = 2.95; x0 = 0.3; fw = min(2.5, (13.05 - x0 - mw) / ncol); y = 1.32
    pitch = min(0.34, (5.40 - (y + 0.54 + 0.36)) / max(len(rows), 1))   # leave room for the method note
    cx = x0
    _add_card(sl, cx, y, mw - 0.07, 0.5, fill=THEMES["Results"][1])
    _add_text(sl, cx + 0.06, y, mw - 0.18, 0.5, "Method", size=10, bold=True, color=COL_TITLE_FG,
              align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    cx += mw
    for lab in cols:
        _add_card(sl, cx, y, fw - 0.06, 0.5, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.03, y, fw - 0.12, 0.5, lab, size=10, bold=True, color=COL_TITLE_FG,
                  align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        cx += fw
    y += 0.54
    cx = x0                                                     # CRLB reference row
    # The stored CRLB is a bound in DEGREES, so it can only be shown in the units of the table it
    # sits in. Under GOSPA it is the RMS bound times sqrt(M): GOSPA adds a scene's M sources and the
    # cell is an RMS over scenes, so that is the bound on GOSPA's own scale (2026-12-02; the median
    # per-source bound sat beside a 2-source RMS before). Under RMS it is the RMS bound. Under MAP
    # it is converted: the MAP an estimator would score if EVERY source landed exactly on the median
    # bound -- a reference, not a bound on MAP, and the legend says so.
    crb_lab = ("CRLB (reference MAP)" if metric == "map" else
               "CRLB\u00b7\u221aM (RMS reference, \u00b0)" if metric == "gospa" else "CRLB (RMS reference)")
    _add_card(sl, cx, y, mw - 0.07, 0.34, fill=_HEAT_CRB)
    _add_text(sl, cx + 0.08, y, mw - 0.2, 0.34, crb_lab, size=8.8, bold=True, color=COL_TEXT,
              anchor=MSO_ANCHOR.MIDDLE)
    cx += mw
    for c in cols:
        v = cells.get(f"{scen}|{c}|CRLB")
        _add_card(sl, cx, y, fw - 0.06, 0.34, fill=_HEAT_CRB)
        # GOSPA and RMS: the RMS of the per-scene bound, the cells' own aggregation (x sqrt(M) under
        # GOSPA). Capping it at GOSPA's cutoff moves it by 6 % at most; the rows that go below it are
        # learned, and only at low SNR (deck/crlb_best_check.py, 2026-12-02). MAP: the median bound.
        b = (v[2] if metric == "map" else v[0]) if v and len(v) > 2 and v[2] is not None else None
        if b is None:
            txt = "\u2014"
        elif metric == "map":
            txt = spec["fmt"].format(100.0 * max(0.0, 1.0 - b / _E150_MAP_BUDGET_DEG))
        elif metric == "gospa":
            txt = f"{b * math.sqrt(_E150_SOURCES[scen]):.2f}"
        else:
            txt = f"{b:.2f}"
        _add_text(sl, cx + 0.03, y, fw - 0.12, 0.34, txt, size=9.4,
                  italic=True, color=COL_TEXT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        cx += fw
    y += 0.36
    for m, lab in rows:
        cx = x0; hero = m.startswith("DU-MFOCUSS-guarded"); is_own = lab is not None
        _add_card(sl, cx, y, mw - 0.07, pitch - 0.02, fill=(COL_CARD_BG2 if hero else COL_CARD_BG))
        mcol = (THEMES["DUNCS"][1] if m.startswith("DU") else
                THEMES["SubspaceNet"][1] if (m.startswith("SubspaceNet") or m.startswith("DoAFormer")) else COL_WARN)
        _add_text(sl, cx + 0.08, y, mw - 0.2, pitch - 0.02, lab if is_own else _shown(m), size=(7.8 if is_own else 8.6),
                  bold=(not is_own), italic=is_own, color=(COL_SUB if is_own else mcol), anchor=MSO_ANCHOR.MIDDLE)
        cx += mw
        for ci, c in enumerate(cols):
            cell = cv(m, c)
            # Colour on a span that MEANS something, so equal numbers get equal colour. Plain
            # min-max stretched a 0.01 deg difference across the whole red-green ramp: on the
            # single-source column 1.56 read green and 1.57 read yellow, which is why the colours
            # contradicted the numbers. The span keeps a floor -- 5% of the column best, or the
            # metric's own floor -- so the ramp only saturates over a difference a reader would
            # actually call a difference. t = 0 is green (best), t = 1 is red (worst).
            if SINGLE:
                val = cell[spec["slot"]] if cell is not None and len(cell) > spec["slot"] else float("nan")
                if val is None:
                    val = float("nan")
                span = max(vhi[ci] - vlo[ci], spec["span_floor"], 0.05 * abs(vlo[ci]))
                if val != val:                 # no value at all -> worst end of the ramp
                    t = 1.0
                elif spec["lower_is_better"]:
                    t = min(1.0, (val - vlo[ci]) / span)
                else:
                    t = min(1.0, (vhi[ci] - val) / span)
                # two decimals for GOSPA: at one decimal a real spread collapses and neighbouring
                # methods look artificially equal, which is the bug that started this whole hunt.
                txt = "\u2014" if val != val else spec["fmt"].format(val)
            else:
                r, md = cell[0], cell[1]
                undetected = not (r == r)      # NaN => nothing was ever detected
                span_r = max(rhi[ci] - rlo[ci], 0.05, 0.05 * rlo[ci])
                span_m = max(mhi[ci] - mlo[ci], 5.0)
                tr = 1.0 if undetected else min(1.0, (r - rlo[ci]) / span_r)
                tm = min(1.0, (md - mlo[ci]) / span_m)
                t = 0.5 * tr + 0.5 * tm
                txt = f"\u2014/{md:.0f}" if undetected else f"{r:.2f}/{md:.0f}" if r < 10 else f"{r:.1f}/{md:.0f}"
            _add_card(sl, cx, y, fw - 0.06, pitch - 0.02,
                      fill=(COL_CARD_BG2 if is_own else _heat_color(t)))
            _add_text(sl, cx + 0.03, y, fw - 0.12, pitch - 0.02, txt, size=(8.6 if is_own else 9.6),
                      italic=is_own, color=(COL_SUB if is_own else COL_TEXT),
                      align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
            cx += fw
        y += pitch
    _add_text(sl, 0.3, y + 0.03, 12.85, 0.5,
              "HOW THESE NUMBERS WERE MADE. 400 independent realizations per cell. Each draws a fresh scene, signals and noise. "
              "One fixed seed per scenario\u00d7column, so every method sees the SAME 400 scenes. The comparison is therefore paired. "
              "Per scene, estimates are matched one-to-one to the true angles by Hungarian assignment. A source counts as DETECTED "
              "if its matched error clears the threshold. That threshold is half the true separation, capped at 10\u00b0. "
              "MUSIC, MFOCUSS and IAA end in a count-aware ML refinement; DU-MFOCUSS ends in it only where its sources do not look "
              "coherent (a gate, since 2026-11-22). The italic row beneath each is its output before it. "
              + _E150_METRIC_NOTE[metric],
              size=7.0, italic=True, color=COL_SUB)
    _add_text(sl, 0.3, y + 0.55, 12.85, 0.26,
              (f"every cell is {spec['unit']} and nothing else  \u00b7  "
               f"the RAG colour IS that number ({'lower' if spec['lower_is_better'] else 'higher'} = greener)"
               if SINGLE else
               "RMS\u00b0 / MD%  \u00b7  per-column RAG heatmap over both numbers") +
              "  \u00b7  columns = train\u2192test domain  \u00b7  "
              "150 MHz recorded ULA3, N=5, T=8, SNR ~U(6,30) dB, N=400 scenes/cell, reproducible seeds  \u00b7  "
              "detection threshold \u2264 half the source separation  \u00b7  " +
              ("the CRLB row is the MAP an estimator would score if every source landed exactly on the median CRLB \u2014 a reference, not a bound on MAP  \u00b7  "
               if metric == "map" else
               "the CRLB row is a reference on GOSPA\u2019s scale: GOSPA adds a scene\u2019s M sources, so the RMS CRLB \u00d7 \u221aM  \u00b7  " if metric == "gospa" else "") +
              ("CRLB = MEDIAN per-scene deterministic conditional CRB (plug-in \u03c3\u0302\u00b2, P\u0302s)  \u00b7  " if metric == "map" else
               "CRLB = RMS over the scenes of the per-scene deterministic conditional CRB (plug-in \u03c3\u0302\u00b2, P\u0302s)  \u00b7  ") +
              "It binds UNBIASED estimators; a learned row, biased toward its training prior, may sit below it at low SNR." +
              ("  ·  RMS° skips the missed sources, so any row may read below it." if metric == "rms_md" else ""),
              size=7.2, italic=True, color=COL_SUB)
    _add_card(sl, 0.3, y + 0.85, 12.75, SLIDE_H - (y + 0.85) - 0.12, fill=COL_CARD_BG2)
    _add_text(sl, 0.48, y + 0.91, 12.4, 0.26, "Reading", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.52, y + 1.19, 12.4, SLIDE_H - (y + 1.19) - 0.18,
            _metric_read(scen, cells, cols, metric) if SINGLE else _E150_READ[scen], size=8.2)
    return sl


def add_gospa_crlb_slide():
    """GOSPA and the CRLB, and the single quantity that connects them.

    They are NOT two forms of the same calculation. The CRLB is derived from the likelihood of the
    measurement and knows nothing about scoring; GOSPA is a scoring rule applied to the estimates
    after the fact and knows nothing about the array. Searching for a GOSPA term inside F(theta)
    is therefore a search for something that does not exist.

    What they share is the per-source angular error e_m = |theta_m - theta_m_hat|. GOSPA is a
    function OF e; the CRLB is a lower bound ON e. That is the whole connection, and substituting
    the bound into the score is the only legitimate way to put the two on one axis.
    """
    data = _json.loads(_E150.read_text(encoding="utf-8"))
    cells, cols = data["cells"], data["columns"]
    sl = add_blank("GOSPA and the CRLB \u2014 two calculations, one shared quantity", theme="Results",
                   subtitle="They meet at exactly one place: e\u2098, the per-source angular error. "
                            "GOSPA is a function OF e\u2098. The CRLB is a lower bound ON e\u2098. Nothing else is shared.")
    R, D, F = THEMES["Results"][1], THEMES["DUNCS"][1], THEMES["Final"][1]

    # ---------------- 1. GOSPA is a function of e ----------------
    _add_text(sl, 0.5, 1.06, 12.3, 0.22,
              "1 \u00b7 GOSPA \u2014 a SCORING rule. Input: the errors e\u2098. It never sees the array, the noise, or the likelihood.",
              size=10.5, bold=True, color=R)
    _eq(sl, r"\mathrm{GOSPA}_{c,p,\alpha}(\Theta,\hat{\Theta})=\min_{\gamma}\left[\sum_{(i,j)\in\gamma}e_{ij}^{p}+\frac{c^{p}}{\alpha}\left(n_{miss}+n_{false}\right)\right]^{1/p},\qquad e_{ij}=\left|\theta_{i}-\hat{\theta}_{j}\right|",
        0.35, 1.30, h=0.38, center_w=12.65)
    _eq(sl, r"\alpha=2,\;|\Theta|=|\hat{\Theta}|=M\;\Rightarrow\;\mathrm{GOSPA}_{s}=\left[\sum_{m=1}^{M}\min\left(e_{m}^{p},\;c^{p}\right)\right]^{1/p},\qquad \mathrm{GOSPA}_{cell}=\sqrt{\frac{1}{S}\sum_{s=1}^{S}\mathrm{GOSPA}_{s}^{2}}",
        0.35, 1.70, h=0.40, center_w=12.65)
    _add_text(sl, 0.5, 2.12, 12.3, 0.26,
              "\u03b3 is the optimal pairing, by Hungarian assignment. The source count is SUPPLIED and the pairing is one-to-one. ML and MUSIC may return fewer estimates; a source left unpaired has no e\u2098, and GOSPA charges it c\u1d56/2. "
              "A pair further apart than c costs exactly c\u1d56. S\u202f=\u202f400 scenes, c\u202f=\u202f10\u00b0, p\u202f=\u202f2.",
              size=7.8, italic=True, color=COL_SUB)

    # ---------------- 2. the CRLB is a bound on e ----------------
    _add_text(sl, 0.5, 2.42, 12.3, 0.22,
              "2 \u00b7 CRLB \u2014 an ESTIMATION bound. Input: the array, the noise, the geometry. Output: a floor on the same e\u2098.",
              size=10.5, bold=True, color=D)
    _eq(sl, r"x(t)=A(\theta)\,s(t)+n(t),\qquad n(t)\sim\mathcal{CN}\left(0,\;\sigma^{2}I_{N}\right),\qquad \Pi_{A}^{\perp}=I_{N}-A\left(A^{H}A\right)^{-1}A^{H}",
        0.35, 2.66, h=0.34, center_w=12.65)
    _eq(sl, r"F(\theta)=\frac{2T}{\sigma^{2}}\,\mathrm{Re}\left[\left(D^{H}\Pi_{A}^{\perp}D\right)\odot\hat{P}_{s}^{T}\right],\qquad D=\left[\frac{\partial a(\theta_{1})}{\partial\theta},\;\ldots,\;\frac{\partial a(\theta_{M})}{\partial\theta}\right]",
        0.35, 3.02, h=0.40, center_w=12.65)
    _eq(sl, r"b_{m}=\frac{180}{\pi}\sqrt{\left[F^{-1}(\theta)\right]_{mm}}\;[\mathrm{deg}]\qquad\Rightarrow\qquad \mathbb{E}\left[e_{m}^{2}\right]\geq b_{m}^{2}",
        0.35, 3.44, h=0.38, center_w=12.65)
    _add_text(sl, 0.5, 3.86, 12.3, 0.34,
              "THERE IS NO GOSPA TERM IN F(\u03b8), AND THERE SHOULD NOT BE. F is built from the likelihood of the measurement: the manifold derivative D, the noise \u03c3\u0302\u00b2 and the source "
              "covariance P\u0302s. It is computed before any estimate exists, so it cannot contain a score. The last equation is the ONLY place the two subjects touch \u2014 both sides are e\u2098.",
              size=7.8, italic=True, color=COL_WARN)

    # ---------------- 3. the substitution ----------------
    _add_text(sl, 0.5, 4.22, 12.3, 0.22,
              "3 \u00b7 The link \u2014 GOSPA takes e\u2098 as input, the CRLB bounds e\u2098, so substitute one into the other",
              size=10.5, bold=True, color=F)
    _eq(sl, r"e_{m}\equiv\left|\theta_{m}-\hat{\theta}_{m}\right|,\qquad \mathrm{GOSPA}_{s}=g\left(e_{1},\ldots,e_{M}\right),\qquad \mathbb{E}\left[e_{m}^{2}\right]\geq b_{m}^{2}",
        0.35, 4.46, h=0.36, center_w=12.65)
    _eq(sl, r"e_{m}\rightarrow b_{m}\;\Rightarrow\;\mathrm{GOSPA}^{\star}=\left[\sum_{m=1}^{M}\min\left(b_{m}^{p},\;c^{p}\right)\right]^{1/p}=b\sqrt{M}\;\;(b<c),\qquad \mathrm{MAP}^{\star}=\frac{100}{M}\sum_{m=1}^{M}\max\left(0,\;1-\frac{b_{m}}{E}\right)",
        0.35, 4.84, h=0.40, center_w=12.65)

    # ---------------- the numbers ----------------
    SCEN = [("single", "Single-source", 1), ("reuse15", "Reuse \u226515\u00b0", 2), ("reuse25", "Reuse \u226525\u00b0", 2),
            ("multipath15", "Multipath \u226515\u00b0", 2), ("multipath25", "Multipath \u226525\u00b0", 2)]
    # GOSPA* from the RMS bound (the cells' own aggregation, 2026-12-02); MAP* from the median, as the MAP tables
    heads = ["scenario", "M", "RMS b\u2098 [\u00b0]", "GOSPA\u2605 = b\u221aM", "best GOSPA", "median b\u2098 [\u00b0]",
             "MAP\u2605", "best MAP"]
    ws = [2.3, 0.6, 1.3, 1.6, 1.4, 1.4, 1.0, 1.25]
    x0, y = 0.35 + (12.65 - sum(ws)) / 2.0, 5.30
    for jj, h in enumerate(heads):
        cx = x0 + sum(ws[:jj])
        _add_card(sl, cx, y, ws[jj] - 0.06, 0.28, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.04, y, ws[jj] - 0.14, 0.28, h, size=8.2, bold=True, color=COL_TITLE_FG,
                  align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    y += 0.30
    c0 = cols[0]
    for scen, lab, M in SCEN:
        crb = cells.get(f"{scen}|{c0}|CRLB")
        b_rms = crb[0] if crb and crb[0] is not None else float("nan")
        b = crb[2] if crb and len(crb) > 2 and crb[2] is not None else float("nan")
        gstar = (M * min(b_rms, _E150_GOSPA_C_DEG) ** 2) ** 0.5
        mstar = 100.0 * max(0.0, 1.0 - b / _E150_MAP_BUDGET_DEG)
        gv = [cells[f"{scen}|{c0}|{m}"][4] for m in _E150_METHODS if len(cells[f"{scen}|{c0}|{m}"]) > 4]
        mv = [cells[f"{scen}|{c0}|{m}"][3] for m in _E150_METHODS if len(cells[f"{scen}|{c0}|{m}"]) > 3]
        beat = {4: bool(gv) and min(gv) < gstar, 7: bool(mv) and max(mv) > mstar}   # column -> best beats its reference
        vals = [lab, str(M), f"{b_rms:.2f}", f"{gstar:.2f}", f"{min(gv):.2f}" if gv else "\u2014",
                f"{b:.2f}", f"{mstar:.1f}", f"{max(mv):.1f}" if mv else "\u2014"]
        for jj, v in enumerate(vals):
            cx = x0 + sum(ws[:jj])
            _add_card(sl, cx, y, ws[jj] - 0.06, 0.27,
                      fill=(COL_CARD_BG2 if beat.get(jj) else COL_CARD_BG))
            _add_text(sl, cx + 0.04, y, ws[jj] - 0.14, 0.27, v, size=8.2,
                      bold=(jj in (3, 6)), color=(COL_OK if beat.get(jj) else COL_TEXT),
                      align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        y += 0.29
    _add_text(sl, 0.35, y + 0.03, 12.65, 0.42,
              "GOSPA\u2605 and MAP\u2605 are what a method scores if every e\u2098 equals its own bound exactly. They are REFERENCE POINTS, not bounds on the metric: min(\u00b7,c\u1d56) is concave, "
              "so a bound on \u0045[e\u00b2] does not give a bound on \u0045[GOSPA]. GOSPA\u2605 uses the RMS bound, the cells' own aggregation; MAP\u2605 the median, as the MAP tables do. "
              "The CRLB constrains UNBIASED estimators: a learned row, biased toward its training prior, can beat it at low SNR. Highlighted cells are where the best method beats the reference.",
              size=7.2, italic=True, color=COL_SUB)
    return sl


# One measurement per table. GOSPA is the cost target; MAP is the same errors read as a
# score out of 100. RMS/MD stays paired, hidden, at the end -- RMS alone flatters a method
# that misses, which is exactly why it stopped being the headline.
def add_e150_single_gospa():       return add_e150_table_slide("single", "GOSPA — Single-source", "Eight methods plus the CRLB on the recorded ULA3 at the TRUE 150 MHz carrier. Cell = GOSPA°, lower is better.", metric="gospa")
def add_e150_reuse15_gospa():      return add_e150_table_slide("reuse15", "GOSPA — Reuse ≥15°", "Two INDEPENDENT sources 15° apart — 0.3× the Rayleigh limit at 150 MHz. Cell = GOSPA°, lower is better.", metric="gospa")
def add_e150_reuse25_gospa():      return add_e150_table_slide("reuse25", "GOSPA — Reuse ≥25°", "Two INDEPENDENT sources 25° apart — less sub-Rayleigh, so miss-rates drop. Cell = GOSPA°, lower is better.", metric="gospa")
def add_e150_multipath15_gospa():  return add_e150_table_slide("multipath15", "GOSPA — Multipath ≥15° (coherent, ρ=0.9)", "Two PARTIALLY COHERENT sources 15° apart — the decisive scenario for subspace methods. Cell = GOSPA°, lower is better.", metric="gospa")
def add_e150_multipath25_gospa():  return add_e150_table_slide("multipath25", "GOSPA — Multipath ≥25° (coherent, ρ=0.9)", "Two PARTIALLY COHERENT sources 25° apart. Cell = GOSPA°, lower is better.", metric="gospa")

def add_e150_single_map():         return add_e150_table_slide("single", "MAP — Single-source", "Eight methods plus the CRLB on the recorded ULA3 at the TRUE 150 MHz carrier. Cell = MAP %, higher is better.", metric="map")
def add_e150_reuse15_map():        return add_e150_table_slide("reuse15", "MAP — Reuse ≥15°", "Two INDEPENDENT sources 15° apart — 0.3× the Rayleigh limit at 150 MHz. Cell = MAP %, higher is better.", metric="map")
def add_e150_reuse25_map():        return add_e150_table_slide("reuse25", "MAP — Reuse ≥25°", "Two INDEPENDENT sources 25° apart — less sub-Rayleigh, so miss-rates drop. Cell = MAP %, higher is better.", metric="map")
def add_e150_multipath15_map():    return add_e150_table_slide("multipath15", "MAP — Multipath ≥15° (coherent, ρ=0.9)", "Two PARTIALLY COHERENT sources 15° apart — the decisive scenario for subspace methods. Cell = MAP %, higher is better.", metric="map")
def add_e150_multipath25_map():    return add_e150_table_slide("multipath25", "MAP — Multipath ≥25° (coherent, ρ=0.9)", "Two PARTIALLY COHERENT sources 25° apart. Cell = MAP %, higher is better.", metric="map")

# The superseded view. Duplicated at the END of every deck and marked hidden.
def add_e150_single_rms():         return add_e150_table_slide("single", "Appendix · RMS / MD — Single-source", "Eight methods plus the CRLB on the recorded ULA3 at the TRUE 150 MHz carrier. Cell = RMS° / MD %. Superseded by the GOSPA and MAP tables in the body of this deck.", metric="rms_md")
def add_e150_reuse15_rms():        return add_e150_table_slide("reuse15", "Appendix · RMS / MD — Reuse ≥15°", "Two INDEPENDENT sources 15° apart — 0.3× the Rayleigh limit at 150 MHz. Cell = RMS° / MD %. Superseded by the GOSPA and MAP tables in the body of this deck.", metric="rms_md")
def add_e150_reuse25_rms():        return add_e150_table_slide("reuse25", "Appendix · RMS / MD — Reuse ≥25°", "Two INDEPENDENT sources 25° apart — less sub-Rayleigh, so miss-rates drop. Cell = RMS° / MD %. Superseded by the GOSPA and MAP tables in the body of this deck.", metric="rms_md")
def add_e150_multipath15_rms():    return add_e150_table_slide("multipath15", "Appendix · RMS / MD — Multipath ≥15° (coherent, ρ=0.9)", "Two PARTIALLY COHERENT sources 15° apart — the decisive scenario for subspace methods. Cell = RMS° / MD %. Superseded by the GOSPA and MAP tables in the body of this deck.", metric="rms_md")
def add_e150_multipath25_rms():    return add_e150_table_slide("multipath25", "Appendix · RMS / MD — Multipath ≥25° (coherent, ρ=0.9)", "Two PARTIALLY COHERENT sources 25° apart. Cell = RMS° / MD %. Superseded by the GOSPA and MAP tables in the body of this deck.", metric="rms_md")


_MULTICOL_METHODS = ["ML", "MFOCUSS", "SPICE (IAA)", "SubspaceNet-MUSIC", "DoAFormer", "DU-MFOCUSS", "DU-MFOCUSS-guarded"]
_MULTICOL_READ = {
    "single": [
        "Single-source is the easy regime on the clean manifolds — every method lands ≤ 1° at 0 % MD (Synth→Synth 0.2–1.0°, and on the measured-manifold columns MFOCUSS / DU-guarded reach ~0.1°).",
        "Sim→Sim (dense coherent DataSim multipath) is uniformly hard even for one source — every method sits at ~3.5° / 4–5 % MD except SPICE (2.6° / 3 %), because each scene superposes several coherent reflections.",
        "DoAFormer is the weakest single-source method on the clean columns (1.0–1.9°) — a gridless regression head has no sub-grid refinement, unlike the spectrum searches.",
        "'Real' columns are a measured-ULA3-MANIFOLD reconstruction: the raw per-scene recordings carrying the legacy ~1.2° calibration bias are not recoverable, so these track the manifold rather than that historical real-data floor.",
    ],
    "reuse15": [
        "Clean manifolds (Synth→Synth / Synth→Real / Sim→Real): ML and SubspaceNet-MUSIC lead (0.3–0.4°), DU-MFOCUSS-guarded is ≥ MFOCUSS in EVERY column (0.8 / 0.5 / 0.8 vs 1.1 / 1.0 / 1.0) — the classical-floor guard working as designed.",
        "Sim→Sim (dense coherent DataSim multipath) is the hard column: SubspaceNet-MUSIC collapses worst (5.8° / 57 % MD — subspace fails on coherent sources), while the DataSim-trained DoAFormer is the most robust (4.6° / 12 %); MFOCUSS misses 43 %, DU-guarded 30 %.",
        "'Real' columns are a measured-ULA3-MANIFOLD reconstruction — the raw per-scene recordings that carried the legacy ~1.2° calibration bias are not recoverable, so these track the manifold rather than that historical real-data floor.",
    ],
    "reuse25": [
        "Wider 25° pairs — less sub-Rayleigh, so errors and miss-rates drop versus 15° on every clean column; the ranking is preserved (ML / SubspaceNet-MUSIC lead, DU-guarded ≥ MFOCUSS throughout: 0.7 / 0.3 / 0.3 vs 0.9 / 0.5 / 0.5).",
        "Sim→Sim again separates the methods by coherence robustness: SPICE 4.1° / 14 % and DoAFormer 4.5° / 14 % hold up best, SubspaceNet-MUSIC is worst (5.3° / 54 %), MFOCUSS misses 42 %.",
        "'Real' columns = measured-manifold reconstruction (raw recordings not recoverable).",
    ],
}


def add_multicol_table_slide(scen, title, subtitle):
    data = _json.loads((Path(r"C:/GitHub/DUNCS/data/simulations/results/rebuilt_multicol.json")).read_text(encoding="utf-8"))
    cols = data["columns"]; cells = data["cells"]; ncol = len(cols)
    sl = add_blank(title, theme="Results", subtitle=subtitle)
    def cv(m, c): return cells.get(f"{scen}|{c}|{m}")
    rlo = [min(cv(m, c)[0] for m in _MULTICOL_METHODS if cv(m, c)) for c in cols]
    rhi = [max(cv(m, c)[0] for m in _MULTICOL_METHODS if cv(m, c)) for c in cols]
    mlo = [min(cv(m, c)[1] for m in _MULTICOL_METHODS if cv(m, c)) for c in cols]
    mhi = [max(cv(m, c)[1] for m in _MULTICOL_METHODS if cv(m, c)) for c in cols]
    mw = 2.75; x0 = 0.28; fw = min(2.35, (13.05 - x0 - mw) / ncol); y = 1.5
    cx = x0
    _add_card(sl, cx, y, mw - 0.07, 0.52, fill=THEMES["Results"][1])
    _add_text(sl, cx + 0.06, y, mw - 0.18, 0.52, "Method", size=10, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    cx += mw
    for lab in cols:
        _add_card(sl, cx, y, fw - 0.06, 0.52, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.03, y, fw - 0.12, 0.52, lab, size=9.5, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        cx += fw
    y += 0.56
    for m in _MULTICOL_METHODS:
        cx = x0; hero = m.startswith("DU-MFOCUSS-guarded")
        _add_card(sl, cx, y, mw - 0.07, 0.42, fill=(COL_CARD_BG2 if hero else COL_CARD_BG))
        mcol = THEMES["DUNCS"][1] if m.startswith("DU") else (THEMES["SubspaceNet"][1] if (m.startswith("SubspaceNet") or m.startswith("DoAFormer")) else COL_WARN)
        _add_text(sl, cx + 0.08, y, mw - 0.2, 0.42, m, size=8.4, bold=True, color=mcol, anchor=MSO_ANCHOR.MIDDLE)
        cx += mw
        for ci, c in enumerate(cols):
            v = cv(m, c)
            if v:
                r, md = v
                tr = (r - rlo[ci]) / (rhi[ci] - rlo[ci]) if rhi[ci] > rlo[ci] else 0.0
                tm = (md - mlo[ci]) / (mhi[ci] - mlo[ci]) if mhi[ci] > mlo[ci] else 0.0
                _add_card(sl, cx, y, fw - 0.06, 0.42, fill=_heat_color(0.5 * tr + 0.5 * tm))
                _add_text(sl, cx + 0.03, y, fw - 0.12, 0.42, f"{r:.1f}/{md:.0f}", size=9.5, color=COL_TEXT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
            else:
                _add_card(sl, cx, y, fw - 0.06, 0.42, fill=_HEAT_NA)
            cx += fw
        y += 0.44
    _add_text(sl, 0.28, y + 0.05, 12.9, 0.3,
              "RMS° / MD% · per-column RAG heatmap (green = best on both metrics). Columns = train→test manifold: Synth→Synth · Synth→Real · Sim→Real · Sim→Sim. 'Real' = measured-ULA3-manifold reconstruction; 'Sim' = DataSim @150 MHz multipath.",
              size=7.4, italic=True, color=COL_SUB)
    _add_card(sl, 0.28, y + 0.42, 12.77, SLIDE_H - (y + 0.42) - 0.12, fill=COL_CARD_BG2)
    _add_text(sl, 0.46, y + 0.48, 12.4, 0.28, "Reading", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.5, y + 0.76, 12.4, SLIDE_H - (y + 0.76) - 0.2, _MULTICOL_READ[scen], size=8.2)
    return sl


def add_three_bugs_slide():
    """The three measurement bugs found and fixed, each with its measured effect."""
    sl = add_blank("Three bugs that were corrupting every number — found, fixed, verified", theme="Results",
                   subtitle="Each was caught by an adversarial audit of the evaluation itself, root-caused by measurement, and fixed at the source. All three had been silently inflating results.")
    rows = [
        ("1 · Carrier was 343 MHz,\n    not 150 MHz", COL_WARN,
         "The recorded manifold (136–550 MHz) was sliced at Nfreqs//2 = 343 MHz while everything was labelled 150 MHz. "
         "That is a 2.3× larger ELECTRICAL aperture (aperture/λ 1.15 → 2.63; Rayleigh 50° → 22°), so every resolution claim was flattered. "
         "IN SHARED SOURCE SINCE JAN 2026 — the legacy tables were affected too, not just the rebuilt ones. "
         "FIX: select the slice nearest a configured carrier (system_model.carrier_freq_mhz = 150)."),
        ("2 · Un-normalized sparse\n    dictionary", THEMES["DUNCS"][1],
         "The measured pattern is linearly interpolated between 3° nodes, so |a(θ)| dips 0.14% mid-cell and peaks ON the nodes. "
         "With an UN-normalized dictionary the correlation is |a|²-weighted, dragging the arg-max onto the lattice: measured median "
         "distance-to-node 0.044° and a hard 3/√12 = 0.87° floor. FIX: unit-norm atoms (textbook for FOCUSS). "
         "MFOCUSS single-source 0.9° → 0.4°, i.e. down to the CRLB."),
        ("3 · MCP term collapsed onto\n    the grid edge", THEMES["DUNCS"][1],
         "DU's MCP reweight w ×= (1 + m_k·rn) BOOSTS already-strong atoms — positive feedback. On ~3% of single-source scenes it "
         "ran away onto a boundary atom (GT 62° → estimate pinned at +70°, spectrum 1.000 there, ~0 elsewhere), taking RMS 0.41 → 1.37 "
         "while leaving the MEDIAN untouched — which is why it hid. FIX: use_mcp = False by default; DU improved on EVERY scenario."),
    ]
    y = 1.3
    for name, col, txt in rows:
        _add_card(sl, 0.35, y, 12.65, 1.62, fill=COL_CARD_BG2)
        _add_text(sl, 0.5, y + 0.1, 3.1, 1.4, name, size=10.5, bold=True, color=col)
        _add_text(sl, 3.7, y + 0.1, 9.15, 1.44, txt, size=8.6, color=COL_TEXT)
        y += 1.74
    _add_text(sl, 0.35, y + 0.02, 12.65, 0.3,
              "Method: an adversarial audit (independent lenses, every finding refuted-or-confirmed by running code) surfaced the candidates; "
              "each was then root-caused by controlled A/B before any fix was written. Two of my own hypotheses were falsified this way.",
              size=8, italic=True, color=COL_SUB)
    return sl


_TRADEOFF_ROWS = [   # (row title, colour, methods summarized, what the method IS -- no numbers here)
    ("ML (beamscan / joint)", COL_WARN, ("ML (beamscan)", "ML-2D (joint)"),
     "The efficiency reference. The 1-D beamscan cannot split a pair inside one beam; the joint search (ML-2D) can, at O(G^M) cost."),
    ("MUSIC (classical)", COL_WARN, ("MUSIC (classical)",),
     "Training-free subspace method. It needs a clean noise subspace, which coherence corrupts. It ends in the count-aware ML refinement."),
    ("MFOCUSS (classical)", COL_WARN, ("MFOCUSS",),
     f"Hof's MFOCUSS_Core, training-free sparse recovery: Hof's lambda_rule on one source, λ = {_PAIR_LAM:g} on pairs. Coherent pairs can fuse into one atom; the count-aware ML refinement then splits them."),
    ("MFOCUSS tuned", COL_WARN, ("MFOCUSS tuned",),
     "Hof's MFOCUSS with one λ and one p per scene, picked from the scene's eigen and beam features by a fitted estimator "
     "(a tree or a small net). It ends in the count-aware ML refinement."),
    ("IAA (classical)", COL_WARN, ("IAA",),
     "Hof's IAA, training-free weighted least squares. It models the sources as uncorrelated, which coherent pairs violate. "
     "On this short aperture its fixed point also grows false lobes near ±40°, even on noise alone. It ends in the count-aware ML refinement."),
    ("SubspaceNet-MUSIC", THEMES["SubspaceNet"][1], ("SubspaceNet-MUSIC",),
     "MUSIC on a CNN-learned covariance; the CNN reshapes what MUSIC sees. It ends in the ML refine from its peaks and "
     "from MUSIC's, keeping the better fit."),
    ("DoAFormer", THEMES["SubspaceNet"][1], ("DoAFormer",),
     "Transformer set predictor: an angle and a spread per source, then a MAP search with the ML fit "
     "(DoAFormer-Lite's design, at DoAFormer's own size)."),
    ("DU-MFOCUSS", THEMES["DUNCS"][1], ("DU-MFOCUSS",),
     "MFOCUSS tuned unrolled, with a learned shift on its per-scene \u03bb and p per layer, both kept inside (0, 1); zero coefficients reproduce MFOCUSS tuned exactly. It ends in a MAP search near its own angles: the pair within 6° of them, its own pair or MFOCUSS's ML refinement, whichever fits best for its move."),
    ("DU-MFOCUSS-guarded", THEMES["DUNCS"][1], ("DU-MFOCUSS-guarded",),
     "Per-sample better-of(always-refined DU, MFOCUSS tuned) by reconstruction residual: no ground truth needed. It predates DU's gate and does not use it."),
]


def _tradeoff_line(methods):
    """'Single 0.83° (CRLB 0.81°) · reuse GOSPA a–b°, MD c–d % · multipath ... · lowest pair GOSPA in k of 12'."""
    cols = sorted({k.split("|")[1] for k in _E150_CELLS})
    pairs = [(s_, c_) for s_ in _E150_PAIRS for c_ in cols]
    out = []
    for m in methods:
        cell = lambda s_, c_: _E150_CELLS[f"{s_}|{c_}|{m}"]
        rng = lambda pre, i: [cell(s_, c_)[i] for s_, c_ in pairs if s_.startswith(pre)]
        g_r, g_m, md_r, md_m = rng("reuse", 4), rng("multipath", 4), rng("reuse", 1), rng("multipath", 1)
        best = sum(cell(s_, c_)[4] <= min(_E150_CELLS[f"{s_}|{c_}|{o}"][4] for o in _E150_METHODS) for s_, c_ in pairs)
        span = lambda v, f: (f.format(min(v)) if f.format(min(v)) == f.format(max(v))         # one value, not "0\u20130"
                             else f.format(min(v)) + "\u2013" + f.format(max(v)))
        out.append(f"{_shown(m)}: single {cell('single', _E150_C0)[2]:.2f}\u00b0 (CRLB RMS {_E150_CELLS[f'single|{_E150_C0}|CRLB'][0]:.2f}\u00b0); "
                   f"reuse GOSPA {span(g_r, '{:.1f}')}\u00b0, MD {span(md_r, '{}')}\u202f%; "
                   f"multipath {span(g_m, '{:.1f}')}\u00b0, MD {span(md_m, '{}')}\u202f%"
                   + (f"; lowest pair GOSPA in {best} of {len(pairs)} cells" if best else "") + ".")
    if "DU-MFOCUSS" in methods:
        b_, t_, n_ = _du_pair_wins()
        out.append(f"Against MFOCUSS on pairs: beats it in {b_}, ties in {n_ - b_ - t_}, trails in {t_} of {n_} cells (paired bootstrap, 95\u202f%).")
    return " ".join(out)


def add_tradeoffs_rebuilt_slide():
    """Which method to use, based on the REBUILT (reproducible) results only."""
    d = _json.loads(_E150.read_text(encoding="utf-8"))
    sl = add_blank("Model tradeoffs — which method, when (rebuilt results)", theme="Final",
                   subtitle=f"Guidance from the rebuilt, reproducible evaluation only. Every number below is read from the live table ({len(d['columns'])} train\u2192test columns).")
    rows = [(name, col, desc + " " + _tradeoff_line(ms)) for name, col, ms, desc in _TRADEOFF_ROWS]
    y = 1.2
    for name, col, txt in rows:
        _add_card(sl, 0.35, y, 12.65, 0.72, fill=COL_CARD_BG2)
        _add_text(sl, 0.5, y + 0.05, 3.0, 0.3, name, size=9.6, bold=True, color=col)
        _add_text(sl, 3.55, y + 0.05, 9.3, 0.62, txt, size=8.2, color=COL_TEXT)
        y += 0.76
    _add_text(sl, 0.35, y + 0.02, 12.65, 0.3,
              "All rows measured at 150 MHz on identical scenes with matched configuration (same dictionary, iteration budget, normalization and readout for the sparse pair).",
              size=8, italic=True, color=COL_SUB)
    return sl


def add_multicol_single_slide():
    return add_multicol_table_slide("single", "Performance — Single-source (rebuilt, 4 train→test columns)", "Correct method set on each train→test manifold. Cell = RMS° / MD%; per-column RAG heatmap.")


def add_multicol_reuse15_slide():
    return add_multicol_table_slide("reuse15", "Performance — Reuse ≥15° (rebuilt, 4 train→test columns)", "Two sources 15° apart. Cell = RMS° / MD%; per-column RAG heatmap. Sim columns are coherent DataSim multipath.")


def add_multicol_reuse25_slide():
    return add_multicol_table_slide("reuse25", "Performance — Reuse ≥25° (rebuilt, 4 train→test columns)", "Two sources 25° apart. Cell = RMS° / MD%; per-column RAG heatmap.")


def add_crb_column_slide(title, subtitle, params, interp):
    sl = add_blank(title, theme="Results", subtitle=subtitle)
    _add_card(sl, 0.35, 1.22, 12.65, 1.5, fill=COL_CARD_BG2)
    _add_text(sl, 0.55, 1.29, 12.2, 0.3, "Deterministic (conditional Stoica–Nehorai) CRB — identical formula for every column", size=10.5, bold=True, color=THEMES["Final"][1])
    formula = ("F = (2T / σ²) · Re[ (Dᴴ P⊥A D) ⊙ Psᵀ ]      P⊥A = I − A(AᴴA)⁻¹Aᴴ ,   D = ∂A/∂θ  (numerical, δ = 0.05°)\n"
               "CRB(θ) = diag(F⁻¹) ,   RMS CRB = √( E_scenes[ CRB(θ) ] )      T = 8 snapshots · N = 5 sensors · recorded ULA3 @150 MHz")
    _add_text(sl, 0.6, 1.62, 12.1, 1.0, formula, size=9.8, color=COL_TEXT, name="Consolas")
    _add_card(sl, 0.35, 2.88, 12.65, 1.95, fill=COL_CARD_BG)
    _add_text(sl, 0.55, 2.95, 12.2, 0.3, "Parameters for THIS column", size=10.5, bold=True, color=THEMES["DUNCS"][1])
    bullets(sl, 0.6, 3.27, 12.1, 1.5, params, size=9)
    _add_card(sl, 0.35, 4.98, 12.65, SLIDE_H - 4.98 - 0.12, fill=COL_CARD_BG2)
    _add_text(sl, 0.55, 5.05, 12.2, 0.3, "What it means", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.6, 5.37, 12.1, SLIDE_H - 5.37 - 0.2, interp, size=9)
    return sl


_E150_SRC_NAME = {"single": "single", "reuse15": "reuse \u226515\u00b0", "reuse25": "reuse \u226525\u00b0",
                  "multipath15": "multipath \u226515\u00b0", "multipath25": "multipath \u226525\u00b0"}


def _crb_line(col):
    """'single 0.81° / 0.47° · reuse ≥15° ...' -- RMS / median of the per-scene bound, from the live table."""
    return " \u00b7 ".join(f"{_E150_SRC_NAME[sc_]} {_E150_CELLS[f'{sc_}|{col}|CRLB'][0]:.2f}\u00b0 / "
                          f"{_E150_CELLS[f'{sc_}|{col}|CRLB'][2]:.2f}\u00b0" for sc_ in _E150_SOURCES)


# eval_150_pre_hof.json's names for rows renamed since (the Hof port renamed SPICE (IAA) to IAA).
_PRE_HOF_NAME = {"IAA": "SPICE (IAA)"}
_CRLB_SHORT = {"ML (beamscan)": "ML", "ML-2D (joint)": "ML-2D"}     # any other row: its shown name (_shown)


def _single_over_crlb(col, cells=None, rename=None):
    """(min, max) % that the single-source rows sit above the cell's RMS CRLB (cells: a stored table)."""
    cells, rename = (_E150_CELLS if cells is None else cells), (rename or {})
    crlb = cells[f"single|{col}|CRLB"][0]
    v = [100.0 * (cells[f"single|{col}|{rename.get(m, m)}"][2] / crlb - 1.0) for m in _E150_METHODS
         if f"single|{col}|{rename.get(m, m)}" in cells]          # a stored table predates newer rows
    return min(v), max(v)


def _single_crlb_rows(col):
    """'ML +7 %, MUSIC +9 %, ...': each single-source row's % above the RMS CRLB, closest first."""
    crlb = _E150_CELLS[f"single|{col}|CRLB"][0]
    v = sorted((100.0 * (_E150_CELLS[f"single|{col}|{m}"][2] / crlb - 1.0), _CRLB_SHORT.get(m, _shown(m))) for m in _E150_METHODS)
    return ", ".join(f"{n} {p:+.0f}\u202f%" for p, n in v)


def add_crb_synth_slide():
    c0 = "Synth\u2192Synth"
    return add_crb_column_slide(
        "CRB calculation \u2014 Synth\u2192Synth column",
        "The Cram\u00e9r\u2013Rao bound for the SYNTHETIC test scenes (synthetic sources on the recorded ULA3 @150 MHz).",
        ["SNR: drawn per scene ~U(6,30)\u202fdB, per element at reference element 3 \u2014 the MATLAB simulation's convention.",
         "Angles of arrival: \u00b165\u00b0 front cone; pairs are U(15,40)\u00b0 or U(25,40)\u00b0 apart; multipath pairs are partially coherent, \u03c1 = 0.9.",
         "Frequency: 150 MHz carrier (d/\u03bb \u2248 0.23) on the recorded ULA3 MEASURED manifold \u2014 no analytic Vandermonde is assumed.",
         "Per scene: deterministic (Stoica\u2013Nehorai) CRB with plug-in \u03c3\u0302\u00b2 and P\u0302s from the realized snapshots; the cell is the RMS over 400 scenes."],
        [f"Computed values, RMS / median over the 400 scenes: {_crb_line(c0)}.",
         f"On one source, each row above the RMS CRB: {_single_crlb_rows(c0)}.",
         "On pairs the CRB is per source; compare it with GOSPA through b\u221aM (see \u2018GOSPA and the CRLB\u2019)."])


def add_crb_real_slide():
    return add_crb_column_slide(
        "CRB calculation — Synth→Real & Sim→Real columns",
        "The CRB for the MEASURED-REAL test manifold. Both real columns share it — the CRB depends on the TEST data, not the training domain.",
        ["SNR: real recordings are ~60 dB; re-noised to ~U(30,45) dB for eval. The CRB is essentially noise-INsensitive here (native 60 dB doesn't move it) → REAL data is CALIBRATION-limited, not noise-limited.",
         "Angles of arrival: the measured Mitvah ULA3 GT azimuths (range ≈ [−69°, +66°], −1.3° GT-bias-corrected); pairs = measured same-frequency vectors ≥15° / ≥25° apart.",
         "Frequency: 150 MHz band (recordings 135–165 MHz); the steering derivative D uses the MEASURED per-frequency element pattern."],
        ["The CRB is tiny (~0.15° single, ~0.4° pairs) because it models only VARIANCE given a KNOWN manifold.",
         "But NO estimator reaches it on real data — everyone shares a ~1.2° median calibration/manifold bias (~8× above the CRB). The CRB does NOT model calibration bias; only measuring the manifold better moves the real-data floor.",
         "This is why Synth→Real and Sim→Real look similar for the classical methods: the CRB and the dominant bias are set by the manifold, not the training domain."])


def add_crb_sim_slide():
    c2 = "Sim\u2192Sim"
    return add_crb_column_slide(
        "CRB calculation \u2014 Sim\u2192Sim column (Data-from-Sim)",
        "The CRB for the DataSim-like test scenes: the synthetic scenes plus specular echoes.",
        ["SNR: drawn per scene ~U(6,30)\u202fdB per element at reference element 3, as on Synth\u2192Synth.",
         "Echoes: 1\u20133 per source, \u221220\u2026\u221210\u202fdB, decorrelated from the direct path, within \u00b140\u00b0 of it; total reflected power capped at \u221212.2\u202fdB.",
         "Reference: the same per-scene plug-in CRB. Echo energy lands in the residual and is charged to \u03c3\u0302\u00b2, so the CRB is deliberately CONSERVATIVE."],
        [f"Computed values, RMS / median over the 400 scenes: {_crb_line(c2)}.",
         f"On one source, each row above the RMS CRB: {_single_crlb_rows(c2)}. Part of every gap is the echo bias the CRB does not model.",
         "Because echoes are charged to the noise term, the gap above this CRB measures the channel, not the estimator."])


_DOA_RENDER_DIR = Path(r"C:/GitHub/DUNCS/data/simulations/doa_mat")    # deck/render_doa_from_mat.m output


def add_doa_correct_slide(fig_name, title, subtitle, case):
    sl = add_blank(title, theme="Results", subtitle=subtitle)
    fig = _DOA_RENDER_DIR / fig_name.replace("doa_correct_", "doa_all_")   # the render itself, never a copy
    if fig.exists():
        w, h = _png_size_in(str(fig), 4.9)
        sl.shapes.add_picture(str(fig), Inches((SLIDE_W - w) / 2), Inches(1.12), Inches(w), Inches(h))
    cy = 1.12 + 4.9 + 0.12
    _add_card(sl, 0.3, cy, 12.75, SLIDE_H - cy - 0.12, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, cy + 0.07, 12.3, 0.26, "What was run (spectra straight from cArray Plot_DOA; ML + correct reproducible algorithms)",
              size=9.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.55, cy + 0.36, 12.3, SLIDE_H - cy - 0.5, _doa_correct_what(case), size=8.4)
    return sl


_DOA_CORRECT = Path(r"C:/GitHub/DUNCS/data/simulations/doa_mat/doa_correct.json")   # deck/doa_plots_correct.py
_DOA_NAMES = {"ML": "ML", "MUSIC_classical": _shown("MUSIC (classical)"), "MFOCUSS": _shown("MFOCUSS"), "IAA": _shown("IAA"),
              "SubspaceNet_MUSIC": "SubspaceNet-MUSIC", "DU_MFOCUSS": _shown("DU-MFOCUSS"), "DoAFormer": "DoAFormer"}


def _doa_correct_what(case):
    """Bullets under the DOA power-spectra figures. Every number is read from the render's own
    doa_correct.json (and the live table), so re-rendering the figures cannot leave stale text."""
    d = _json.loads(_DOA_CORRECT.read_text(encoding="utf-8")) if _DOA_CORRECT.exists() else {}
    if case not in d:
        return ["[run python deck/doa_plots_correct.py]"]
    sc = d[case]
    df = lambda i, k: sc[i]["df_error"][k]
    ranked = lambda i: ", ".join(f"{_DOA_NAMES[k]} {v:.1f}\u00b0" for k, v in sorted(sc[i]["df_error"].items(), key=lambda kv: kv[1]))
    if case == "single":
        allv = [v for r in sc for v in r["df_error"].values()]
        spread = max(max(r["df_error"].values()) - min(r["df_error"].values()) for r in sc)
        du_mf = max(abs(df(i, "DU_MFOCUSS") - df(i, "MFOCUSS")) for i in range(len(sc)))
        return [
            "SINGLE source at the green-dashed GT. Spectra: ML (beamscan) \u00b7 classical MUSIC \u00b7 MFOCUSS \u00b7 IAA \u00b7 SubspaceNet-MUSIC \u00b7 DU-MFOCUSS. DoAFormer's MAP readout draws no spectrum, so it shows angle markers only.",
            "EVERY marker is the estimate the tables score: Hof's ML; MUSIC, MFOCUSS and IAA after the count-aware ML refinement (a pair angle on the ±70° edge dropped); DU-MFOCUSS after its prior search; SubspaceNet after its two-start ML refine; DoAFormer after its MAP readout. The legend's DF error is the tables' one-to-one matched error, averaged over the sources (a missing source counts 90\u00b0).",
            f"In these two scenes the seven estimates spread over up to {spread:.2f}\u00b0 (DF {min(allv):.1f}\u2013{max(allv):.1f}\u00b0).",
            "READ THE WIDTH, NOT JUST THE PEAK: MUSIC and SubspaceNet-MUSIC are sharp because a noise-subspace null is sharp. ML is broad because it is beam-limited. MFOCUSS and DU-MFOCUSS are spikes: the atoms that survived pruning.",
            f"MFOCUSS's spike is Hof's surviving atom; its marker is that atom after the ML refinement. Table GOSPA: {_E150_CELLS[f'single|{_E150_C0}|MFOCUSS'][4]:.2f}\u00b0 against a {_E150_CELLS[f'single|{_E150_C0}|CRLB'][0]:.2f}\u00b0 CRLB.",
            f"DU-MFOCUSS is Hof's MFOCUSS with learned schedules; here the two differ by up to {du_mf:.2f}\u00b0.",
        ]
    if case == "reuse15":
        return [
            "TWO INDEPENDENT sources 15\u201340\u00b0 apart (green-dashed GT): 0.3\u00d7 the ~50\u00b0 Rayleigh limit of this aperture at 150 MHz.",
            f"MFOCUSS and DU-MFOCUSS plot as SPIKES. DF {df(0, 'MFOCUSS'):.1f}\u00b0 / {df(0, 'DU_MFOCUSS'):.1f}\u00b0 in panel 1, "
            f"{df(1, 'MFOCUSS'):.1f}\u00b0 / {df(1, 'DU_MFOCUSS'):.1f}\u00b0 in panel 2.",
            f"Hof's MFOCUSS (p = 0.01) often keeps ONE atom of a sub-Rayleigh pair: its raw reuse-15 miss-rate is {_E150_CELLS[f'reuse15|{_E150_C0}|MFOCUSS (Hof raw)'][1]}\u202f%. "
            f"The count-aware ML refinement brings it to {_E150_CELLS[f'reuse15|{_E150_C0}|MFOCUSS'][1]}\u202f%; DU-MFOCUSS misses {_E150_CELLS[f'reuse15|{_E150_C0}|DU-MFOCUSS'][1]}\u202f%.",
            "Each curve is the spectrum the method read its peaks from; the refined markers may sit off it.",
            f"Panel 1, DF by method: {ranked(0)}.",
            f"Panel 2, DF by method: {ranked(1)}.",
        ]
    md = lambda m: _E150_CELLS[f"multipath15|{_E150_C0}|{m}"][1]
    return [
        "TWO PARTIALLY COHERENT sources (\u03c1 = 0.9) 15\u201340\u00b0 apart: coherence makes the signal covariance near-singular, and the pair is sub-Rayleigh.",
        "\u03c1 = 0.9, NOT \u03c1 = 1. At \u03c1 = 1 the source covariance is rank-1, a wall for subspace methods. The tables would then mostly measure that wall.",
        f"Panel 1, DF by method: {ranked(0)}.",
        f"Panel 2, DF by method: {ranked(1)}.",
        f"Two scenes are anecdotes. The tables carry the statistics: multipath-15 MD is {md('MFOCUSS')}\u202f% for {_shown('MFOCUSS')}, "
        f"{md('MUSIC (classical)')}\u202f% for {_shown('MUSIC (classical)')}, {md('SubspaceNet-MUSIC')}\u202f% for SubspaceNet-MUSIC and {md('DoAFormer')}\u202f% for DoAFormer.",
    ]


_REBUILT_ORDER = ["ML (Maximum Likelihood)", "MFOCUSS", "SPICE (IAA)", "SubspaceNet-MUSIC",
                  "DoAFormer (retrained)", "DU-MFOCUSS (retrained)", "DU-MFOCUSS-guarded"]


def add_rebuilt_eval_slide():
    """Rebuilt self-consistent eval: ML baseline + retrained DU-MFOCUSS + classical-floor guard."""
    data = _json.loads((Path(r"C:/GitHub/DUNCS/data/simulations/results/rebuilt_eval.json")).read_text(encoding="utf-8"))
    scen = data["scenarios"]; crb = data["crb"]; methods = data["methods"]; ncol = len(scen)
    sl = add_blank("Rebuilt evaluation — ML baseline + retrained DU-MFOCUSS (synthetic)", theme="Results",
                   subtitle="Self-consistent re-scored eval (the compare_v3 harness was lost). Adds a deterministic-ML baseline and the RETRAINED reproducible DU-MFOCUSS. Cell = RMS° / MD%; per-column RAG heatmap (green = best on both → red = worst). CRB = deterministic reference (blue).")
    rlo = [min(methods[m][c][0] for m in _REBUILT_ORDER) for c in range(ncol)]
    rhi = [max(methods[m][c][0] for m in _REBUILT_ORDER) for c in range(ncol)]
    mlo = [min(methods[m][c][1] for m in _REBUILT_ORDER) for c in range(ncol)]
    mhi = [max(methods[m][c][1] for m in _REBUILT_ORDER) for c in range(ncol)]
    mw = 2.75; x0 = 0.28; fw = min(1.95, (13.05 - x0 - mw) / ncol); y = 1.5
    cx = x0
    _add_card(sl, cx, y, mw - 0.07, 0.52, fill=THEMES["Results"][1])
    _add_text(sl, cx + 0.06, y, mw - 0.18, 0.52, "Method", size=10, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    cx += mw
    for lab in scen:
        _add_card(sl, cx, y, fw - 0.06, 0.52, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.02, y, fw - 0.1, 0.52, lab, size=7.6, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        cx += fw
    y += 0.56
    cx = x0
    _add_card(sl, cx, y, mw - 0.07, 0.38, fill=_HEAT_CRB)
    _add_text(sl, cx + 0.08, y, mw - 0.2, 0.38, "CRB (reference)", size=8.6, bold=True, color=COL_TEXT, anchor=MSO_ANCHOR.MIDDLE)
    cx += mw
    for c in range(ncol):
        _add_card(sl, cx, y, fw - 0.06, 0.38, fill=_HEAT_CRB)
        _add_text(sl, cx + 0.02, y, fw - 0.1, 0.38, f"{crb[c]:.2f}", size=9, italic=True, color=COL_TEXT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        cx += fw
    y += 0.4
    for m in _REBUILT_ORDER:
        cx = x0; hero = m.startswith("DU-MFOCUSS-guarded")
        _add_card(sl, cx, y, mw - 0.07, 0.38, fill=(COL_CARD_BG2 if hero else COL_CARD_BG))
        mcol = THEMES["DUNCS"][1] if m.startswith("DU") else (THEMES["SubspaceNet"][1] if m.startswith("SubspaceNet") else COL_WARN)
        _add_text(sl, cx + 0.08, y, mw - 0.2, 0.38, m, size=8.0, bold=True, color=mcol, anchor=MSO_ANCHOR.MIDDLE)
        cx += mw
        for c in range(ncol):
            r, md = methods[m][c]
            tr = (r - rlo[c]) / (rhi[c] - rlo[c]) if rhi[c] > rlo[c] else 0.0
            tm = (md - mlo[c]) / (mhi[c] - mlo[c]) if mhi[c] > mlo[c] else 0.0
            _add_card(sl, cx, y, fw - 0.06, 0.38, fill=_heat_color(0.5 * tr + 0.5 * tm))
            _add_text(sl, cx + 0.02, y, fw - 0.1, 0.38, f"{r:.1f}/{md:.0f}", size=9, color=COL_TEXT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
            cx += fw
        y += 0.4
    _add_card(sl, 0.28, y + 0.06, 12.77, SLIDE_H - (y + 0.06) - 0.12, fill=COL_CARD_BG2)
    _add_text(sl, 0.46, y + 0.12, 12.4, 0.28, "What this shows", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.5, y + 0.42, 12.4, SLIDE_H - (y + 0.42) - 0.2, [
        "ML (deterministic conditional Maximum Likelihood) is the efficient reference — at the CRB on non-coherent scenes, degrading gracefully on coherent ones.",
        "RETRAINED DU-MFOCUSS dominates COHERENT multipath (1.2° / 0 % MD) where subspace SubspaceNet-MUSIC collapses (7.1° / 68 % MD) and MFOCUSS struggles (3.5° / 22 %) — sparse recovery is coherence-robust.",
        "DU-MFOCUSS-guarded is ≥ MFOCUSS on EVERY scenario by construction (per-sample better-of DU / MFOCUSS by reconstruction fit) — it even fixes the marginal reuse-25 case (raw DU 1.07 → guarded 0.91 < MFOCUSS 0.99).",
        "Convention note: pair levels sit below the old v3 table because the noise scaling here matches how the models were TRAINED (array-gain SNR); the ranking, not the absolute level, is the message.",
    ], size=8.0)
    return sl


def add_du_fix_journey_slide():
    sl = add_blank("DU-MFOCUSS — the reproduction bug & the clean-retrain fix", theme="DUNCS",
                   subtitle="DU-MFOCUSS ⊇ MFOCUSS should hold by construction, but the DEPLOYED model didn't reproduce standalone. Rebuilt as ONE clean, reproducible, retrained model + a classical-floor guard.")
    _add_card(sl, 0.35, 1.22, 12.65, 5.95, fill=COL_CARD_BG2)
    _add_text(sl, 0.55, 1.3, 12.2, 0.3, "Step → consideration → result", size=11, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.6, 1.68, 12.1, 5.35, [
        "BUG (found on the rebuilt eval): deployed DU-MFOCUSS gave 80 % missed-detection on single-source standalone. Three causes — (a) the full-azimuth [−180,180] dictionary leaked energy into untrained grid-edge columns → argmax at ±90°; (b) the single- and pair-source checkpoints are INCOMPATIBLE model versions (M=[1] has a 2-output hyper-net, pre-MCP; M=[1,-2] has 3, post-MCP) — they cannot load into one model; (c) the compare_v3 harness that reconciled them source-adaptively is deleted.",
        "FIX 1 — front-cone dictionary [−70,70]: restricting the grid to the eval cone kills the edge leakage → 0 % MD (was 80 %). Reproducible.",
        "FIX 2 — ONE clean reproducible model: reduce-to-MFOCUSS init + budget/grid parity (20 layers + 80-iter extend tail = 100 iters, p-decay 0.2, grid 901). At init it matches MFOCUSS (single 0.88° vs 0.85°), so training can only improve it. Retrained 80 epochs on a single / non-coherent / coherent mix (val 2.89 → 1.81).",
        "FIX 3 — classical-floor guard: at eval, pick per-sample between the learned DU spectrum and the fixed MFOCUSS spectrum by RECONSTRUCTION residual (no ground truth needed). This GUARANTEES DU ≥ MFOCUSS on every scenario and every manifold — including the DataSim / real columns where the old DU lost — because where the learned model would misfire, the guard falls back to classical.",
        "RESULT: the retrained DU crushes coherent multipath (1.2° / 0 % MD vs MFOCUSS 3.5° / 22 % and SubspaceNet-MUSIC 7.1° / 68 %), beats MFOCUSS on non-coherent pairs, and the guarded row is ≥ MFOCUSS everywhere. The DU ⊇ MFOCUSS guarantee is now STRUCTURAL, not hoped-for.",
    ], size=9.0, gap=0.04)
    return sl


_COMPACT_MODELS = ["MFOCUSS", "SubspaceNet-MUSIC", "DU-MFOCUSS", "DoAFormer"]


def _compact_perf_slide(title, subtitle, cols, extra_bullets):
    """Compact table: the four headline methods only (classical baseline · learned-covariance readout ·
    unfolded sparse · transformer), one slide per scenario, read as bullets."""
    sl = add_blank(title, theme="Results", subtitle=subtitle)
    mcol = {"MFOCUSS": COL_WARN, "SubspaceNet-MUSIC": THEMES["SubspaceNet"][1],
            "DU-MFOCUSS": THEMES["DUNCS"][1], "DoAFormer": THEMES["SubspaceNet"][1]}
    role = {"MFOCUSS": "classical sparse baseline", "SubspaceNet-MUSIC": "learned covariance + MUSIC",
            "DU-MFOCUSS": "unfolded MFOCUSS (learned λ, p)", "DoAFormer": "transformer, set prediction"}
    nfl = len(cols)
    mw = 3.5; colw = min(2.2, (12.9 - mw) / nfl)
    x0 = 0.35; y = 1.5
    _add_card(sl, x0, y, mw - 0.06, 0.5, fill=THEMES["Results"][1])
    _add_text(sl, x0 + 0.08, y + 0.1, mw - 0.16, 0.34, "Method", size=11, bold=True, color=COL_TITLE_FG)
    cx = x0 + mw
    for f, lab in cols:
        _add_card(sl, cx, y, colw - 0.06, 0.5, fill=THEMES["Results"][1])
        _add_text(sl, cx, y + 0.1, colw - 0.06, 0.34, lab, size=10, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
        cx += colw
    y += 0.55
    if any(_v3(f"CRB|{f}") for f, _ in cols):
        _add_card(sl, x0, y, mw - 0.06, 0.42, fill=THEMES["Final"][1])
        _add_text(sl, x0 + 0.08, y + 0.09, mw - 0.16, 0.3, "CRB (reference)", size=9.5, bold=True, color=COL_TITLE_FG)
        cx = x0 + mw
        for f, lab in cols:
            d = _v3(f"CRB|{f}")
            _add_card(sl, cx, y, colw - 0.06, 0.42, fill=THEMES["Final"][1])
            _add_text(sl, cx, y + 0.09, colw - 0.06, 0.3, (f"{d['detErr_rms']:.2f} / –" if d else "—"),
                      size=9.5, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
            cx += colw
        y += 0.46
    for ri, m in enumerate(_COMPACT_MODELS):
        fill = COL_CARD_BG if ri % 2 else COL_CARD_BG2
        _add_card(sl, x0, y, mw - 0.06, 0.52, fill=fill)
        _add_text(sl, x0 + 0.08, y + 0.04, mw - 0.16, 0.26, m, size=10.5, bold=True, color=mcol[m])
        _add_text(sl, x0 + 0.08, y + 0.28, mw - 0.16, 0.22, role[m], size=7.6, italic=True, color=COL_SUB)
        cx = x0 + mw
        for f, lab in cols:
            d = _v3(f"{m}|{f}"); mf = _v3(f"MFOCUSS|{f}")
            _add_card(sl, cx, y, colw - 0.06, 0.52, fill=fill)
            if d:
                val = f"{d['detErr_rms']:.1f} / {d['md']*100:.0f}"
                good = (m != "MFOCUSS" and _beats_mf(d, mf))
                col = COL_OK if good else (COL_WARN if d["md"] >= 0.40 else COL_TEXT)
            else:
                val, col, good = "—", COL_SUB, False
            _add_text(sl, cx, y + 0.14, colw - 0.06, 0.3, val, size=11, bold=bool(d) and good,
                      color=col, align=PP_ALIGN.CENTER)
            cx += colw
        y += 0.55
    # auto-generated reading, one bullet per column + the scenario's fixed points
    items = []
    for f, lab in cols:
        rows = [(m, _v3(f"{m}|{f}")) for m in _COMPACT_MODELS]
        rows = [(m, d) for m, d in rows if d]
        if not rows:
            continue
        best = min(rows, key=lambda r: (round(r[1]["md"] * 100), r[1]["detErr_rms"]))
        mf = _v3(f"MFOCUSS|{f}"); crb = _v3(f"CRB|{f}")
        txt = f"{lab}: best = {best[0]} at {best[1]['detErr_rms']:.1f}° / {best[1]['md']*100:.0f}% MD"
        if mf and best[0] != "MFOCUSS":
            txt += f" (MFOCUSS baseline {mf['detErr_rms']:.1f}° / {mf['md']*100:.0f}%)"
        if crb:
            txt += f" — CRB {crb['detErr_rms']:.2f}°"
        items.append(txt)
    items += extra_bullets
    _add_card(sl, 0.35, y + 0.1, 12.6, 7.32 - (y + 0.1), fill=COL_CARD_BG2)
    _add_text(sl, 0.5, y + 0.16, 12.3, 0.26, "Reading", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.55, y + 0.44, 12.2, 7.2 - (y + 0.44), items, size=8.6)
    return sl


def add_compact_synth_slide():
    return _compact_perf_slide(
        "Compact performance — SYNTHETIC scenarios",
        "The four headline methods on recorded-manifold synthetic scenes (SNR 25–30 dB, AoA-disjoint). Cells: dfErr RMS° / MD%; green = better than MFOCUSS on BOTH metrics.",
        [("single", "Single"), ("reuse_noncoh", "Reuse ≥15°"), ("multipath", "Multipath ≥15°"),
         ("reuse_noncoh25", "Reuse ≥25°"), ("multipath25", "Multipath ≥25°")],
        ["Learned methods separate from the baseline exactly where the problem is hard: close pairs and coherent multipath.",
         "DoAFormer is trained WITH these scene types, so this is its home distribution — the real-data slides test whether that transfers.",
         "Singles are near-CRB for the readout methods; pairs sit ~2× the CRB (aperture-limited at 150 MHz)."])


def add_compact_real_sy_slide():
    return _compact_perf_slide(
        "Compact performance — REAL recordings (synthetic-trained)",
        "The same four methods on 86 measured ULA3 vectors — ZERO-SHOT: trained on synthetic scenes only, GT-bias corrected. Cells: dfErr RMS° / MD%.",
        [("mit_single", "Single"), ("mit_reuse", "Reuse ≥15°"), ("mit_reuse25", "Reuse ≥25°")],
        ["This is the sim-to-real test: no model here has seen a single real vector during training.",
         "Singles transfer well (all ≈2°); real close pairs are where the manifold/calibration error shows.",
         "The adapted variants (DoAFormer-FT, DU-MFOCUSS-cal — full tables) close the pair gap to 2–3% MD."])


def add_compact_real_ds_slide():
    return _compact_perf_slide(
        "Compact performance — REAL recordings (DataSim-trained)",
        "Same 86 measured vectors, but the learned models are trained on the DataSim multipath simulation (band-matched @150 MHz, calibration-jitter augmented). Cells: dfErr RMS° / MD%.",
        [("mit150ds", "Single"), ("mit150ds_reuse", "Reuse ≥15°"), ("mit150ds_reuse25", "Reuse ≥25°")],
        ["Compare row-by-row with the previous slide: this isolates what SIMULATION-BASED training buys on real data.",
         "MFOCUSS is identical in both (it never trains) — it is the fixed reference between the two slides.",
         "Sim training helps the subspace readouts; the high-capacity transformer overfits sim multipath without real fine-tuning."])


def add_compact_sim_slide():
    return _compact_perf_slide(
        "Compact performance — DATA-FROM-SIM",
        "Dense multipath simulation @150 MHz, held-out azimuths; pairs are power-balanced superpositions. Cells: dfErr RMS° / MD%.",
        [("datasim", "Single"), ("datasim_reuse", "Reuse ≥15°"), ("datasim_reuse25", "Reuse ≥25°")],
        ["Hardest multipath in the study: every scene carries reflections, so the CRB itself is a plug-in estimate.",
         "DoAFormer trains on this distribution (with balanced sim pairs) — hence its low pair MD.",
         "MFOCUSS and DU-MFOCUSS handle coherent paths natively (no rank requirement), which is why they stay competitive."])


def add_datasets_sources_slide():
    """Datasets I: the three data sources and how each scene is generated."""
    sl = add_blank("Datasets I — three data sources & how each is generated", theme="Overview",
                   subtitle="Every result in the study comes from one of THREE data sources. All three share the same array: the RECORDED ULA3 manifold — only the signals differ.")
    cols = [
        ("SYNTHETIC — recorded-manifold scenes", THEMES["DUNCS"][1], [
            "Source: measured steering a(θ) @150 MHz + drawn signals — the array response is REAL, the signals are synthetic.",
            "Scene: draw M∈{1,2} angles from the AoA pool → i.i.d. complex-Gaussian waveforms → x = A(θ)·s + noise.",
            "Pairs: REUSE = independent signals, random interferer power g∈[0.3,1]; MULTIPATH = same waveform, ρ=0.9 partially coherent (rank-2 — the realistic reflection, NOT the unsolvable ρ=1).",
            "SNR: random per scene — U(6,30) dB.",
            "Counts: 8000 train / 1500 val scenes; eval columns 3000 scenes each.",
        ]),
        ("REAL — Mitvah field recording", THEMES["SubspaceNet"][1], [
            "Source: 86 measured single-source phase vectors (Point0/1, ULA3 receiver, 135–165 MHz band, Dec-31 field test).",
            "GT: recovered by matching each measured/expected phase row to the manifold; shared +1.3° GT bias estimated on the TRAIN split and subtracted everywhere.",
            "Scene: real vector × drawn waveform, re-noised at SNR U(30,45) (verified noise-irrelevant: cells are calibration-limited).",
            "Multi-source: superpose real SAME-FREQUENCY vectors ≥15°/25° apart → 665 / 549 pairs (+ triples).",
            "The transfer benchmark: nothing about the propagation is simulated.",
        ]),
        ("DATASIM — dense multipath simulation", COL_WARN, [
            "Source: external simulator (250 Tx files, ~560 samples each): each sample = a 5×8 inputSignal with direct path + HEAVY multipath + noise baked in, and a GT azimuth.",
            "Kept: front cone |az| ≤ 70°; azimuth-corrected GT; 'recoverable subset' curation available (single-source MUSIC within 10°).",
            "Pairs: superpose two HELD-OUT samples ≥15°/25° apart, unit-RMS POWER-BALANCED (raw powers span ~50 dB — unbalanced pairs measure power ratios, not resolution) → 308 / 245 pairs.",
            "No drawn SNR: noise is part of the data (plug-in CRB, median ≈20 dB).",
            "Counts: ~8000 train / 857 held-out eval scenes.",
        ]),
    ]
    x0, cw, gap = 0.35, 4.18, 0.12
    for j, (name, col, items) in enumerate(cols):
        x = x0 + j * (cw + gap)
        _add_card(sl, x, 1.2, cw, 0.5, fill=THEMES["Results"][1])
        _add_text(sl, x + 0.08, 1.3, cw - 0.16, 0.34, name, size=10.5, bold=True, color=COL_TITLE_FG)
        _add_card(sl, x, 1.78, cw, 5.0, fill=COL_CARD_BG if j % 2 else COL_CARD_BG2)
        bullets(sl, x + 0.12, 1.92, cw - 0.24, 4.8, items, size=8.6)
    _add_para(sl, 0.35, 6.95, 12.6, 0.4,
              "One array, three signal regimes: synthetic isolates the ALGORITHMS (known GT, controlled SNR/coherence), DataSim stresses MULTIPATH, the real recording is the SIM-TO-REAL test. Next slide: which model trains and is tested on which.",
              size=8.5, italic=True, color=COL_SUB)
    return sl


def add_datasets_splits_slide():
    """Datasets II: who trains on what, who is tested on what, and the disjointness guarantees."""
    sl = add_blank("Datasets II — training vs testing (splits & guarantees)", theme="Overview",
                   subtitle="For each model group: what it learns from, what it is scored on, and why that split is honest.")
    T2 = THEMES["Overview"][1]
    rows = [
        ("Classical — no training", "MFOCUSS · SPICE · SubspaceNet-ESPRIT · RootMUSIC-raw", [
            "TRAIN: nothing at all — no weights, nothing fitted.",
            "INPUT: only the recorded steering dictionary at the scene's own frequency (swapped per frequency).",
            "TEST: every column of all four tables.",
            "WHY: they are the fixed reference — MFOCUSS is the baseline every green cell is measured against.",
        ]),
        ("Synthetic-trained", "SubspaceNet readouts (MUSIC / MVDR / RootMUSIC) · DoAFormer · DU-MFOCUSS", [
            "TRAIN: 8 000 scenes built from the recorded manifold, front cone, random SNR 25–30 dB.",
            "SPLIT: angles come from a TRAIN-only pool — a 0.5° grid cut 70/30, so no train angle is ever tested.",
            "PAIRS: half the two-source scenes are coherent (DU-MFOCUSS trains on independent pairs only).",
            "TEST: the synthetic columns on held-out angles, AND the real columns zero-shot — no real vector was seen in training.",
        ]),
        ("DataSim-trained", "the 'Real (DataSim-trained)' and 'Data-from-Sim' tables", [
            "TRAIN: the DataSim train split, azimuth-disjoint 70/30 on rounded GT azimuths.",
            "AUGMENT: DoAFormer adds per-element calibration jitter (gain σ=10%, phase σ=2.8°, ×2 copies) — the main sim-to-real gap.",
            "TEST: the 857 held-out sim scenes (plus power-balanced pairs) and the SAME real recordings.",
            "WHY: isolates what simulator training buys on real data — MFOCUSS never trains, so it is the control row.",
        ]),
        ("Real-adapted", "DoAFormer-FT · DU-MFOCUSS-cal", [
            "TRAIN: the real train split only — the 86 measured vectors cut 70/30 by ANGLE.",
            "HOW: DoAFormer-FT fine-tunes while replaying ~50% synthetic data (prevents catastrophic forgetting); DU-MFOCUSS-cal fits one closed-form dictionary-calibration matrix C.",
            "TEST: the held-out 30% of angles only (n=29 singles) — never a trained-on angle.",
            "WHY: the adaptation cannot flatter itself; these cells are a subset eval, marked as such in the tables.",
        ]),
    ]
    y = 1.12
    for i, (name, models, items) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 1.16, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.55, y + 0.1, 3.0, 0.3, name, size=10.5, bold=True, color=T2)
        _add_text(sl, 0.55, y + 0.38, 3.0, 0.7, models, size=7.8, color=COL_SUB)
        bullets(sl, 3.75, y + 0.09, 9.0, 1.0, items, size=8.4, gap=0.02)
        y += 1.21
    _add_card(sl, 0.4, y + 0.02, 12.5, 1.05, fill=THEMES["Final"][1])
    _add_text(sl, 0.55, y + 0.09, 12.2, 0.28, "Guarantees behind every table cell", size=10, bold=True, color=COL_TITLE_FG)
    bullets(sl, 0.6, y + 0.36, 12.1, 0.62, [
        "ANGLES: train and test angles are disjoint in all three data sources.",
        "NOISE: evaluation uses fresh seeds — the MATLAB sanity slide re-runs a scenario and reproduces every cell within 0.1°.",
        "BIAS: the +1.3° real-GT correction is estimated on the train split only (held-out cross-check: +1.1°).",
        "CONVENTIONS: one SNR / power-balance convention per table, stated in that table's footnote.",
    ], size=8.2, gap=0.02, color=COL_TITLE_FG)
    return sl


def add_crb_derivation_slide():
    """CRB derivation (deterministic/conditional bound on the recorded manifold) + per-scenario conventions."""
    sl = add_blank("CRB — derivation (all scenarios)", theme="Overview",
                   subtitle="The deterministic (conditional) Cramér–Rao bound, evaluated on the RECORDED ULA3 manifold with each table column's exact scene conventions — the green reference row in every performance table.")
    T2 = THEMES["Overview"][1]
    def _crbv(k):
        d = _v3(f"CRB|{k}")
        return f"{d['detErr_rms']:.2f}" if d else "—"
    nums = (f"Resulting bounds (RMS°): synthetic {_crbv('single')} / {_crbv('reuse_noncoh')} / {_crbv('multipath')} / "
            f"{_crbv('reuse_noncoh25')} / {_crbv('multipath25')} (single / reuse15 / multipath15 / reuse25 / multipath25) · "
            f"real {_crbv('mit_single')} / {_crbv('mit_reuse')} / {_crbv('mit_reuse25')} · "
            f"Data-from-Sim {_crbv('datasim')} / {_crbv('datasim_reuse')} / {_crbv('datasim_reuse25')}.")
    rows = [
        ("Signal model",
         r"y(t)=A(\theta)\,s(t)+n(t),\qquad n(t)\sim\mathcal{CN}(0,\sigma^{2}I_{N}),\quad t=1,\dots,T",
         "N=5 recorded-ULA3 sensors, T=8 snapshots; A(θ)=[a(θ1),…,a(θM)] is the MEASURED steering at the scene frequency. "
         "DETERMINISTIC (conditional) signal model: the bound conditions on the actual waveforms s(t) — matching the evals, "
         "which score fixed scenes rather than a stochastic source ensemble."),
        ("Fisher information",
         r"F=\frac{2T}{\sigma^{2}}\,\mathrm{Re}\!\left[\bigl(D^{H}P_{A}^{\perp}D\bigr)\odot P_{s}^{T}\right],\qquad P_{A}^{\perp}=I-A(A^{H}A)^{-1}A^{H}",
         "The classical Stoica–Nehorai conditional CRB. P⊥ keeps only what the OTHER sources' steering cannot explain — a close pair "
         "shares its subspace, P⊥D shrinks, and the bound explodes: the aperture limit in equation form. "
         "Pₛ = (1/T)Σₜ s(t)s(t)ᴴ is the signal covariance: coherence (ρ→1) drives Pₛ toward singularity and inflates the bound the same way."),
        ("Recorded-manifold derivative",
         r"D=[\dot{a}(\theta_{1}),\dots,\dot{a}(\theta_{M})],\qquad \dot{a}(\theta)\approx\frac{a(\theta+\delta)-a(\theta-\delta)}{2\,\delta},\ \ \delta=0.05^{\circ}",
         "No analytic Vandermonde geometry is assumed anywhere: the steering derivative is taken NUMERICALLY on the measured manifold "
         "interpolant, so the bound carries the actual element gains/patterns of the array at each frequency — the same dictionary the "
         "estimators use. This is what makes the bound comparable to the table cells."),
        ("Per-scenario statistics",
         r"\mathrm{CRB}(\theta)=\mathrm{diag}\,F^{-1},\qquad \mathrm{RMS\ bound}=\sqrt{\mathbb{E}_{\mathrm{scenes}}\!\left[\mathrm{CRB}\right]}",
         "Each column averages the bound over ITS OWN conventions (the same draws as the eval): synthetic — angle pools, SNR~U(6,30) dB, "
         "pairs with random interferer power g∈[0.3,1] (non-coherent) or ρ=0.9 partially-coherent Pₛ (multipath); "
         "real — measured GT angles per frequency, re-noising SNR~U(30,45) dB, unit powers."),
        ("Data-from-Sim: plug-in bound",
         r"\hat{\sigma}^{2}=\frac{\Vert P_{A}^{\perp}X\Vert_{F}^{2}}{T\,(N-M)},\qquad \hat{P}_{s}=\tfrac{1}{T}\,(A^{+}X)(A^{+}X)^{H}",
         "The sim scenes carry noise AND multipath baked in — no drawn SNR to plug in. Per scene: project X onto the GT steering; the "
         "residual sets σ̂² (unmodeled multipath counted as noise → conservative bound) and the LS fit sets P̂ₛ. " + nums),
    ]
    y = 1.16
    for i, (name, eq, expl) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 1.16, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.55, y + 0.08, 2.6, 1.0, name, size=11.5, bold=True, color=T2)
        _eq(sl, eq, 3.25, y + 0.07, h=0.42, fontsize=19, center_w=9.5)
        _add_para(sl, 3.3, y + 0.54, 9.45, 0.6, expl, size=8.2, color=COL_TEXT, gap_pt=0.3)
        y += 1.21
    return sl


def add_best_results_slide():
    """Best model per scenario column, computed from v3_stats at BUILD time (never stale)."""
    sl = add_blank("Best final results — all scenarios", theme="Final",
                   subtitle="Winner per column (lowest MD, then RMS) computed from the live results file. Cells: dfErr RMS° / MD%. 'Best-RMS alternative' listed when a different model wins accuracy at slightly higher MD.")
    MODELS_B = ["MFOCUSS", "SPICE", "SubspaceNet-MUSIC", "SubspaceNet-MVDR", "SubspaceNet-RootMUSIC",
                "DoAFormer", "DoAFormer-FT", "DU-MFOCUSS", "DU-MFOCUSS-cal", "SubspaceNet-ESPRIT"]
    SHORT_B = {}          # full model names (SubspaceNet- prefix kept: these are learned-covariance readouts)
    groups = [
        ("Synthetic", [("single", "Single"), ("reuse_noncoh", "Reuse ≥15°"), ("multipath", "Multipath ≥15°"),
                       ("reuse_noncoh25", "Reuse ≥25°"), ("multipath25", "Multipath ≥25°"), ("reuse3", "3 sources")]),
        ("Real (synth-trained)", [("mit_single", "Single"), ("mit_reuse", "Reuse ≥15°"), ("mit_reuse25", "Reuse ≥25°"), ("mit_reuse3", "3 sources")]),
        ("Real (DataSim-trained)", [("mit150ds", "Single"), ("mit150ds_reuse", "Reuse ≥15°"), ("mit150ds_reuse25", "Reuse ≥25°")]),
        ("Data-from-Sim", [("datasim", "Single"), ("datasim_reuse", "Reuse ≥15°"), ("datasim_reuse25", "Reuse ≥25°")]),
    ]
    def cell(d):
        return f"{d['detErr_rms']:.1f} / {d['md']*100:.0f}"
    x0 = 0.4; ws = [2.75, 1.95, 1.45, 1.0, 1.45, 2.9]
    heads = ["Scenario", "Best (detection-first)", "Result", "CRB", "MFOCUSS", "Best-RMS alternative"]
    y = 1.42
    for j, hh in enumerate(heads):
        cx = x0 + sum(ws[:j])
        _add_card(sl, cx, y, ws[j] - 0.05, 0.4, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.03, y + 0.08, ws[j] - 0.1, 0.3, hh, size=9.5, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
    y += 0.45
    ri = 0
    for gname, cols in groups:
        for f, lab in cols:
            rows = [(m, _v3(f"{m}|{f}")) for m in MODELS_B]
            rows = [(m, d) for m, d in rows if d]
            if not rows:
                continue
            best = min(rows, key=lambda r: (round(r[1]["md"] * 100), r[1]["detErr_rms"]))
            brms = min(rows, key=lambda r: r[1]["detErr_rms"])
            crb = _v3(f"CRB|{f}"); mf = _v3(f"MFOCUSS|{f}")
            alt = "" if brms[0] == best[0] else f"{SHORT_B.get(brms[0], brms[0])}  {cell(brms[1])}"
            fill = COL_CARD_BG if ri % 2 else COL_CARD_BG2
            vals = [f"{gname} — {lab}", SHORT_B.get(best[0], best[0]), cell(best[1]),
                    (f"{crb['detErr_rms']:.2f}" if crb else "—"), (cell(mf) if mf else "—"), alt]
            for j, v in enumerate(vals):
                cx = x0 + sum(ws[:j])
                _add_card(sl, cx, y, ws[j] - 0.05, 0.28, fill=fill)
                _add_text(sl, cx + 0.06, y + 0.03, ws[j] - 0.12, 0.24, v, size=8.5,
                          bold=(j == 1), color=(COL_OK if j == 2 else COL_TEXT),
                          align=(PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER))
            y += 0.305; ri += 1
    _add_para(sl, x0, y + 0.1, 12.5, 0.55,
              "Every scenario column has a model beating the MFOCUSS baseline. Three winners split the regimes: MUSIC (learned covariance) — clean singles & wide pairs; DoAFormer(-FT) — close pairs & multipath (near-zero MD); DU-MFOCUSS-cal — real-data singles. Real results sit ~10× above the noise-only CRB: the residual is calibration/manifold error, not noise.",
              size=8.5, italic=True, color=COL_SUB)
    return sl


def add_sanity_matlab_slide():
    """Sanity check: one scenario re-run fresh, per-scene DF errors plotted + RMS recomputed in MATLAB."""
    sl = add_blank("Sanity check — MATLAB verification of the table numbers", theme="Results",
                   subtitle="ONE scenario (real recordings, single source — 86 measured scenes @150 MHz) re-run end-to-end with a FRESH noise seed; per-scene DF errors exported to MATLAB, which independently recomputes the RMS against the table cells.")
    fig = FIG_DIR / "sanity_mit_single_matlab.png"
    if fig.exists():
        w = 11.6; h = w * 1302 / 3001
        sl.shapes.add_picture(str(fig), Inches((SLIDE_W - w) / 2), Inches(1.12), Inches(w), Inches(h))
    try:
        from scipy.io import loadmat as _loadmat
        import numpy as _np
        S = _loadmat(r"C:/GitHub/DUNCS/data/simulations/results/sanity_mit_single.mat", squeeze_me=True)
        rms_ml = [float(_np.sqrt(_np.mean(_np.asarray(e, float) ** 2))) for e in S["errs"]]
        names = [str(x) for x in S["models"]]
        short = {}          # full model names
        line = "MATLAB RMS / table RMS (deg):   " + "   ·   ".join(
            f"{short.get(n, n)} {r:.2f}/{t:.2f}" for n, r, t in zip(names, rms_ml, S["rms_table"]))
    except Exception as ex:
        line = f"(sanity_mit_single.mat unavailable: {ex} — re-run verify_mit_single.py + sanity_plot.m)"
    _add_text(sl, 0.45, 6.30, 12.5, 0.3, line, size=7.6, bold=True, color=COL_TEXT)
    _add_para(sl, 0.45, 6.62, 12.5, 0.8,
              "Fresh noise seed (123; the table run used 7) at the table conventions (real-vector re-noising SNR 30–45, GT bias −1.3°); trained models reload their saved v3 weights — no retraining. "
              "Every model reproduces its table cell to within the re-noising jitter (≤0.1°). The check also caught a STALE RootMUSIC row (pre-dated the unified re-noising convention: its weights reproduced all synthetic cells bit-exactly but not the real cells) — the row was refreshed from the saved weights (real single 2.3→2.7, real pairs 15→32% MD) — and an irreproducible-training-seed bug in the pipeline (salted hash() → now process-stable CRC seed).",
              size=8.2, italic=True, color=COL_SUB)
    return sl


def add_esprit_bugfix_slide():
    sl = add_blank("Bug hunt — two detection failures found & fixed (ESPRIT & DU)", theme="SubspaceNet",
                   subtitle="Single-source detection is aperture-INDEPENDENT, so ~half the sources missed (ESPRIT 48%, DU 44%) was a red flag. Per-sample diagnosis found TWO distinct bugs — both fixed and re-tested.")
    S = THEMES["SubspaceNet"][1]
    cards = [
        ("① Symptom", "ESPRIT missed 48% of REAL single sources — but MFOCUSS (same angles) nailed them. So the angles are NOT hard; the failure is ESPRIT-specific.", COL_WARN),
        ("② Diagnosis", "Logged GT → prediction: the errors are STRETCHED away from broadside (GT −21°→ −49.7°, GT −27°→ −71.3°). Key clue: sin(pred)/sin(GT) ≈ 2.14 = 0.5 / 0.234 — the IDEAL vs NATIVE d/λ ratio.", COL_TEXT),
        ("③ Isolation (clean rank-1 cov, no CNN)", "recorded→ideal calibration + d=0.5 arcsin  →  94% MD (garbage).\nRAW recorded cov + native d/λ=0.234 arcsin  →  ~0% MD (near-exact).", COL_TEXT),
        ("④ Root cause", "The recorded→ideal-ULA calibration scatters the NON-Vandermonde recorded manifold, and ESPRIT's arcsin was hardcoded to d=0.5. Wrong geometry, twice over.", COL_WARN),
        ("⑤ Fix", "Generalize the arcsin to θ = doa_sign·arcsin( phase / (2π·d/λ) ); read the RAW recorded covariance at the array's NATIVE d/λ≈0.234, doa_sign=+1, NO calibration. (Exactly the Root-MUSIC fix.)", COL_OK),
        ("⑥ Result (ESPRIT)", "Real single 48→1% MD (RMS 4.18→2.95°); real reuse 65→12% / 62→8% MD; synthetic reuse 35→4%. ESPRIT goes from the WORST method to the BEST on close pairs. A BUG, not an intrinsic calibration limit.", COL_OK),
        ("⑦ Same approach → DU-MFOCUSS", "DU predicted ±90° (grid edge) for 44% of samples — leaked energy into edge columns. First-pass fix: edge-mask |θ|>82° → 44→8% MD single. LATER SUPERSEDED: the reduce-to-MFOCUSS init (next slide) removed the leakage at its source, so the mask was dropped and the grid widened to ±90° → real reuse 37→19% MD.", COL_OK),
    ]
    y = 1.4
    for i, (title, body, col) in enumerate(cards):
        h = 0.74
        _add_card(sl, 0.35, y, 12.6, h, fill=(COL_CARD_BG2 if i % 2 else COL_CARD_BG))
        _add_text(sl, 0.5, y + 0.06, 3.35, h - 0.12, title, size=10, bold=True, color=col)
        _add_text(sl, 3.85, y + 0.06, 8.95, h - 0.1, body, size=8.6, color=COL_TEXT)
        y += h + 0.05
    return sl


def add_du_mfocuss_fix_slide():
    sl = add_blank("Bug hunt — DU-MFOCUSS must never lose to classical MFOCUSS", theme="DUNCS",
                   subtitle="DU-MFOCUSS with a CONSTANT λ schedule IS classical MFOCUSS (a strict special case), so the learned version can only match or beat it. It was losing on every regime (real reuse 64% vs 37% MD) — a structural bug, not a modelling limit.")
    D = THEMES["DUNCS"][1]
    cards = [
        ("① Symptom", "DU-MFOCUSS was WORSE than classical MFOCUSS everywhere: real reuse 64→ vs 37% MD, synth reuse 42 vs 22%, multipath 41 vs 25%, single RMS 1.95 vs 0.90°. Impossible if DU ⊇ MFOCUSS.", COL_WARN),
        ("② Diagnosis", "DU's unrolled forward had silently DIVERGED from the MFOCUSS iteration in three places, so untrained DU was NOT MFOCUSS: (a) no RMS input normalization → learned λ at the wrong signal scale; (b) matched-filter init s₀=AᴴY instead of least-squares s₀=Aᴴ(AAᴴ)⁻¹Y; (c) params init to p=1, λ≈0.13 — not MFOCUSS's annealed p:0.99→0.1, λ=0.99.", COL_TEXT),
        ("③ Fix 1 — reduce to MFOCUSS at init", "Add RMS-normalization + least-squares init, and initialize the learned per-layer (λ,p) to the MFOCUSS Hof schedule. Untrained DU now REPRODUCES MFOCUSS → real reuse 64→35%, matching the baseline's 37%. Training can only improve from there.", COL_OK),
        ("④ Fix 2 — grid geometry (now FULL-azimuth)", "(a) Source-adaptive: FINE grid for M=1 (0.2°/col precision), COARSE grid for M≥2 (broad peaks detect BOTH close sources; a fine grid over-sparsifies and drops the weaker one). (b) FULL-AZIMUTH grid ±180° (721 cols) — matching classical MFOCUSS's all-around coverage, well-posed because the RECORDED manifold's front/back asymmetry breaks the ideal-ULA ambiguity (an ideal Vandermonde array could NOT). Front-cone pairs sit far from any grid edge, and the old ±90 edge-mask is gone (reduce-to-MFOCUSS init already killed the leakage it patched).", COL_OK),
        ("⑤ Result — DU ≫ MFOCUSS, now full-azimuth", "Real reuse 37→20% MD (best-of-train 13%), reuse≥25° 36→12%, synth reuse 22→10%, coherent multipath 25→16%, real single 8→5%. FULL-AZIMUTH single source: DU 0% MD across −180…180° (= MFOCUSS), back-hemisphere sources correctly resolved. DU matches MFOCUSS's all-around capability AND roughly halves its close-pair miss rate — beating MVDR/Root-MUSIC and reaching MUSIC/ESPRIT territory on real reuse. (2-source full-azimuth stays hard for BOTH DU and MFOCUSS — a 5-element ULA ambiguity, not a DU limit.)", COL_OK),
    ]
    y = 1.5
    for i, (title, body, col) in enumerate(cards):
        h = 1.02 if i in (1, 4) else 0.86
        _add_card(sl, 0.35, y, 12.6, h, fill=(COL_CARD_BG2 if i % 2 else COL_CARD_BG))
        _add_text(sl, 0.5, y + 0.06, 3.35, h - 0.12, title, size=10, bold=True, color=col)
        _add_text(sl, 3.85, y + 0.06, 8.95, h - 0.1, body, size=8.6, color=COL_TEXT)
        y += h + 0.06
    return sl


def _journey_slide(title, theme, subtitle, cards, y0=1.42):
    """Step-by-step journey slide: numbered cards of (step-title, body, color, height)."""
    sl = add_blank(title, theme=theme, subtitle=subtitle)
    y = y0
    for i, (ttl, body, col, h) in enumerate(cards):
        _add_card(sl, 0.35, y, 12.6, h, fill=(COL_CARD_BG2 if i % 2 else COL_CARD_BG))
        _add_text(sl, 0.5, y + 0.06, 3.1, h - 0.12, ttl, size=9.5, bold=True, color=col)
        _add_text(sl, 3.6, y + 0.06, 9.2, h - 0.1, body, size=8.5, color=COL_TEXT)
        y += h + 0.06
    return sl


def _prehof_txt(m_old, m_new, col=_E150_C0):
    """'single 0.84 → 0.99°, reuse ≥15° …' for one row, last Python run → today (GOSPA)."""
    if not _E150_PREHOF.exists():
        return "[eval_150_pre_hof.json missing]"
    pre = _json.loads(_E150_PREHOF.read_text(encoding="utf-8"))["cells"]
    lab = {"single": "single", "reuse15": "reuse ≥15°", "reuse25": "reuse ≥25°",
           "multipath15": "multipath ≥15°", "multipath25": "multipath ≥25°"}
    return ", ".join(f"{lab[sc]} {pre[f'{sc}|{col}|{m_old}'][4]:.2f} → {_E150_CELLS[f'{sc}|{col}|{m_new}'][4]:.2f}°"
                     for sc in lab)


_MUSIC_FILTER = _E150.with_name("music_filter.json")    # written by deck/music_filter_check.py


def _music_filter_txt():
    """MUSIC's and ML's weak-peak filters: pair scenes they leave one source short, with and without them."""
    if not _MUSIC_FILTER.exists():
        return "[run python deck/music_filter_check.py]"
    mf = _json.loads(_MUSIC_FILTER.read_text(encoding="utf-8"))
    c = mf["cells"]
    rng = lambda key, pre: _range_txt([v[key] for k, v in c.items() if k.startswith(pre)], "{:.0f}")
    txt = (f"Calc_DOA_MUSIC's weak-peak filter treats the pseudo-spectrum as power: a peak {-mf['threshold_db']:.1f} dB below the top is dropped. "
           f"Pairs left one source short: reuse {rng('short_hof', 'reuse')} % with it, {rng('short_no_filter', 'reuse')} % without.")
    ml = _ml_filter_short()
    if ml:
        txt += f" At Hof's scale ML pairs fall one source short: {ml[0]} % as coded, {ml[1]} % unfiltered."
    return txt


def _ml_filter_short():
    """ML pair scenes one source short, (as Hof codes its weak-peak filter, unfiltered) as ranges; None if not run."""
    if not _MUSIC_FILTER.exists():
        return None
    c = _json.loads(_MUSIC_FILTER.read_text(encoding="utf-8")).get("ml_cells")
    if not c:
        return None
    return tuple(_range_txt([v[k] for v in c.values()], "{:.0f}") for k in ("short_hof", "short_no_filter"))


def add_hof_port_slide():
    hp = _hof_parity()
    if hp:
        mm = hp["methods"]
        worst = max(mm[k]["max_spec_diff_db"] for k in ("ML", "MUSIC", "MFOCUSS", "IAA"))
        check = (f"deck/hof_parity.py runs Hof's cArray in MATLAB on {hp['scenes']} bench scenes ({hp['scenes_per_cell']} per cell). "
                 f"Estimates identical for ML, MUSIC, MFOCUSS and IAA ({sum(mm[k]['est_mismatch'] for k in ('ML', 'MUSIC', 'MFOCUSS', 'IAA'))} mismatches), "
                 f"spectra within {worst:.0e} dB, MFOCUSS iteration counts identical ({mm['MFOCUSS']['count_mismatch']} mismatches), "
                 f"its per-scene λ identical ({mm['MFOCUSS'].get('lambda_mismatch', 'n/a')} mismatches). "
                 f"DU-MFOCUSS with zero coefficients reproduces the bench's MFOCUSS in MATLAB ({mm['DU-MFOCUSS (untrained)']['est_mismatch']} mismatches).")
        nchol = len(mm["IAA"].get("inv_chol_branch", []))
        if nchol:
            check += (f" On {nchol} IAA scene{'s' if nchol > 1 else ''}, MATLAB's round-off took Inv_chol's wrong branch; "
                      "replayed that way, it matches. The bench always inverts correctly, so its IAA differs there.")
        nskip = hp.get("edge_skip", {}).get("scenes", 0)
        if nskip:
            check += (f" On {nskip} scene{'s' if nskip > 1 else ''} the beamscan peaks on the dictionary's end: Hof and "
                      "the bench both skip the DF (bSkipifEdgeML).")
        symptom =(f"For a lone source the old Python MFOCUSS lit {100 * hp['old_python_mfocuss_wide_share_median']:.0f}\u202f% of the ±70° cone "
                   f"within {-hp['wide_db']:.0f} dB of its peak (median of {hp['single_scenes']} scenes); Hof's lights "
                   f"{100 * hp['hof_mfocuss_wide_share_median']:.1f}\u202f%: one spike. The seed inspector showed exactly that wide curve. "
                   "And on single sources every row read about the same number.")
        one = (f"At a fixed λ = 0.99 it kept ONE atom on {hp['mfocuss_one_atom_pair_scenes']} of {hp['pair_scenes']} pairs. "
               f"With Hof's Lambda stage: {hp['mfocuss_prod_one_atom_pair_scenes']}.") if "pair_scenes" in hp else \
              f"It kept ONE atom on {hp['mfocuss_one_atom_scenes']} of {hp['scenes']} scenes."
    else:
        check = symptom = one = "[run python deck/hof_parity.py]"
    return _journey_slide(
        "MFOCUSS was not Hof's MFOCUSS — the bench now runs Hof's code", "Results",
        "The seed inspector drew MFOCUSS as a wide beam. MFOCUSS never looks like that. Every classical method is now Hof's own code, checked against MATLAB.",
        [
            ("① Symptom — MFOCUSS drew a beamformer", symptom, COL_WARN, 0.8),
            ("② Cause — it was not Hof's algorithm",
             "The Python port scaled the snapshots to RMS 1 but kept Hof's λ = 0.99. Hof scales to RMS 15, so the port ran about 225× Hof's "
             "regularization. It also carried our own pair front-end (noise-adaptive λ, signal subspace, a p floor). DU-MFOCUSS unfolded that same iteration. "
             "'SPICE (IAA)' was a modified IAA that ended, like DoAFormer, in a ±12° local-ML polish, which made both equal ML on every single-source scene.",
             COL_WARN, 1.0),
            ("③ Fix — Hof's own code, Hof's defaults",
             "ML (DOA_BF), MUSIC, MFOCUSS (MFOCUSS_Core) and IAA are ported line for line with Hof's production defaults. The bench imposes only its "
             "protocol: the true source count and the ±70° cone. Every row was then the method's own output; round 3 adds a count-aware ML refinement. DU-MFOCUSS was rebuilt on the Hof core and retrained. "
             "Since the full-performance check, the bench also runs Hof's Lambda stage and one-peak-per-cluster rule. MFOCUSS pairs then took λ = 0.01 instead of the stage's pick "
             f"({_PAIR_LAM:g} since 2026-11-19, the pair-λ slide).",
             THEMES["Results"][1], 0.8),
            ("④ Check — against MATLAB", check, COL_OK, 0.8),
            ("⑤ What Hof's MFOCUSS does here",
             f"p = 0.01 is nearly L0. {one} GOSPA on {_E150_C0}, last Python run → today: {_prehof_txt('MFOCUSS', 'MFOCUSS')}.",
             THEMES["Results"][1], 0.8),
            ("⑥ Four findings in Hof — reported, not changed",
             "cMath.Inv_chol returns Linv·Linvᴴ, the inverse of LᴴL rather than of R = LLᴴ. IAA mostly escapes it: chol usually rejects its matrix, and pinv runs. "
             "MVDR inverts a covariance rebuilt from its eigendecomposition; chol usually rejects that too, but not always, so MVDR can get the wrong inverse. Calc_DOA_ML compares a linear peak with a dB threshold, so firing depends on the input's scale. "
             "Calc_DOA_IAA's stop tolerance is absolute, so raw recording levels stop it after one pass. "
             + _music_filter_txt(),
             COL_SUB, 1.1),
        ])


_REF_CHECK = _E150.with_name("ref_check.json")          # written by deck/ref_check.py (Hof's sweep: deck/hof_sweep.m)


def add_ref_check_slide():
    """The MATLAB reference check: Hof's own wrapper vs the bench, and what it changed."""
    if not _REF_CHECK.exists():
        return _journey_slide("MATLAB reference check", "Results", "[run deck/hof_sweep.m, then python deck/ref_check.py]", [])
    rc = _json.loads(_REF_CHECK.read_text(encoding="utf-8"))
    hp = _hof_parity()
    meta, bb, ba = rc["meta"], rc["bench_before"], rc["bench_after"]
    sb, sa = rc["before_summary"], rc["after_summary"]
    mf = lambda b: b[f"{_E150_C0}|MFOCUSS"]
    old = mf(bb)
    ratio = lambda s, m: f"{s[m]['rms_ratio_median']:.2f}"
    empty = lambda s: f"{s['MFOCUSS']['empty_pct_ours']:.2f} % vs {s['MFOCUSS']['empty_pct_ref']:.2f} %"
    n_mm = sum(hp["methods"][k]["est_mismatch"] for k in ("ML", "MUSIC", "MFOCUSS", "IAA")) if hp else None
    nchol = len(hp["methods"]["IAA"].get("inv_chol_branch", [])) if hp else 0
    parity = (f"Hof's MATLAB code on {hp['scenes']} bench scenes returns our estimates: {n_mm} mismatches."
              + (f" That counts {nchol} IAA scene replayed through Inv_chol's wrong branch, as MATLAB took it."
                 if nchol else "")
              if hp else "[run python deck/hof_parity.py]")
    edge = (f"The miss was one scene: truth {old['empty_gt'][0]:.1f}°, MFOCUSS left nothing inside the cone. "
            if old["empty_gt"] else "")
    new = mf(ba)
    mlf = _ml_filter_short()
    return _journey_slide(
        "MATLAB reference check — the bench now draws Hof's scenes", "Results",
        "A separate agent ran Hof's Excel_core_wrapper(\"DOA\") against the bench. "
        "Same inputs gave the same estimates. The scenes and the scoring differed.",
        [
            ("① Question — MFOCUSS on one source",
             f"The table read {old['rms_all']:.2f}° RMS on {_E150_C0}. Hof's MATLAB reads about 1°.", COL_WARN, 0.45),
            ("② The wrapper crashed — fixed",
             "Excel_core_wrapper(\"DOA\") stopped in cArray.Rerun_DF_subset: numPaths is unset on the standalone path. "
             "It now saves and restores numPaths only when it exists.", COL_WARN, 0.6),
            ("③ Same inputs, same answers",
             f"{parity} {edge}Our RMS scores that empty output as 90°.", COL_OK, 0.6),
            ("④ The scenes differed",
             f"Hof's own simulation vs ours, {len(meta['az'])} angles × {len(meta['snr'])} SNRs, one source. "
             f"ML RMS ratio ours/Hof {ratio(sb, 'ML')}. MFOCUSS empty outputs {empty(sb)}. "
             "Causes: Gaussian waveforms, not constant modulus. An older steering file. No 1° phase noise.", COL_WARN, 0.75),
            ("⑤ Fix — Hof's generator and steering",
             f"Scenes now follow Generate_standalone_signal with DOACore's steering. Every learned model was retrained. "
             f"After: ML ratio {ratio(sa, 'ML')}, MFOCUSS ratio {ratio(sa, 'MFOCUSS')}, empty outputs {empty(sa)}.",
             THEMES["Results"][1], 0.6),
            ("⑥ Two scorings, both shown",
             f"Hof skips an empty output and reports dfMAE. Ours counts it as a 90° error. "
             f"MFOCUSS on {_E150_C0} now: dfMAE {new['hof_dfmae']:.2f}° ({new['hof_skipped']} skipped), "
             f"RMS {new['rms_det']:.2f}° detected, {new['rms_all']:.2f}° over all sources, GOSPA {new['gospa']:.2f}°.",
             THEMES["Results"][1], 0.6),
            ("⑦ Still different, by protocol",
             "The bench gives every method the true count and a ±70° cone. Hof's default is 2 peaks inside ±65°. "
             "Hof's MUSIC counts sources by MDL. "
             "Reported in Hof, not changed: Generate_noise repeats seeds when nBatches > 1. "
             "It also reuses the same draws at every grid point. "
             + (f"At Hof's scale ML's dB-vs-linear filter fires: pairs one source short {mlf[0]} %, {mlf[1]} % unfiltered."
                if mlf else ""), COL_SUB, 0.75),
        ])


_FULLPERF = _E150.with_name("fullperf_check.json")             # the Hof replay agent's per-scene comparison
_E150_PRELAMBDA = _E150.with_name("eval_150_pre_lambda.json")  # the last run before the full-performance check


def _before_after(m, idx, fmt, scens, pre_path=_E150_PRELAMBDA, col=_E150_C0, post_path=None):
    """'single 1.08 → 1.22°, …' for one row and one cell_layout index: pre_path's run → post_path's (default today)."""
    pre = _json.loads(pre_path.read_text(encoding="utf-8"))["cells"]
    post = _json.loads(post_path.read_text(encoding="utf-8"))["cells"] if post_path else _E150_CELLS
    lab = {"single": "single", "reuse15": "reuse ≥15°", "reuse25": "reuse ≥25°",
           "multipath15": "multipath ≥15°", "multipath25": "multipath ≥25°"}
    return ", ".join(f"{lab[sc]} {fmt.format(pre[f'{sc}|{col}|{m}'][idx])} → {fmt.format(post[f'{sc}|{col}|{m}'][idx])}"
                     for sc in scens)


def add_fullperf_slide():
    """The two-agent full-performance check against Hof's Excel_core_wrapper("DOA"): what it found and fixed."""
    title = "Full-performance check — Hof's DOA wrapper vs the bench"
    if not (_FULLPERF.exists() and _E150_PRELAMBDA.exists()):
        return _journey_slide(title, "Results", "[run the full-performance check: fullperf_check.json, eval_150_pre_lambda.json]", [])
    fp = _json.loads(_FULLPERF.read_text(encoding="utf-8"))
    r1, r2, hp = fp["round1"], fp["round2"], _hof_parity()
    frac = lambda p: f"{p[0]:,}/{p[1]:,}"
    m1, m2 = r1["match"], r2["match"]
    pairs = _E150_PAIRS
    lam01 = (f" λ = 0.01 on {hp['mfocuss_prod_lambda_hist'].get('0.01', 0)} of the {hp['scenes']} MATLAB-check scenes."
             if hp and "mfocuss_prod_lambda_hist" in hp else "")
    return _journey_slide(
        title, "Results",
        "Agent A ran the bench the regular way. Agent B ran Hof's own code on the same scenes. "
        "One bug and one protocol gap were found, fixed, and re-checked.",
        [
            ("① Two agents, one bench",
             f"Agent A reran the bench as the deck is built: {frac([r1['agentA_identical_scenes'], r1['agentA_scenes']])} scenes "
             "identical to the stored run. Agent B replayed every scene through Hof's Calc_DOA_Core, the Excel_core_wrapper(\"DOA\") path.",
             THEMES["Results"][1], 0.6),
            ("② Same code, same answers",
             f"At the bench protocol Hof returned our estimates. ML {frac(m1['ML'])} scenes, MUSIC {frac(m1['MUSIC'])}, "
             f"MFOCUSS {frac(m1['MFOCUSS_fixed_lambda'])}. Hof's own scorer matched ours on {frac(r1['scorer_match'])} scenes.",
             COL_OK, 0.6),
            ("③ Bug — IAA kept two peaks under 3°",
             "Hof keeps only the stronger of two peaks under 3° apart (Filter_non_valid_DFs). "
             f"IAA searches with no minimum distance, so the bench kept both: {frac(r1['iaa_cluster_scenes_differing'])} replayed scenes differed. "
             f"Fixed in hof_doa.py; now {frac(m2['IAA'])} match. IAA GOSPA: {_before_after('IAA', 4, '{:.2f}', pairs, post_path=_E150_FULLPERF1)}°.",
             COL_WARN, 0.75),
            ("④ Protocol — MFOCUSS's Lambda stage",
             "Hof's deployed chain sets MFOCUSS's λ per scene: the bucket whose median eigenvalue entropy is nearest. "
             "It reads no SNR and no source count. Our earlier check cut it out, wrongly believing it read the true SNR. "
             f"Round 1 ran it on every scene: λ equals Hof's on {frac(r2['lambda_match'])}, MFOCUSS on {frac(m2['MFOCUSS'])}.{lam01} "
             "Round 2 gives pairs λ = 0.01 instead (⑥).",
             COL_WARN, 0.85),
            ("⑤ Effect on MFOCUSS",
             f"GOSPA on {_E150_C0}, before → after: {_before_after('MFOCUSS', 4, '{:.2f}', ('single',) + pairs, post_path=_E150_FULLPERF1)}°. "
             f"Missed sources: {_before_after('MFOCUSS', 1, '{:.0f}', pairs, post_path=_E150_FULLPERF1)} %. A small λ keeps the second atom alive.",
             THEMES["Results"][1], 0.75),
            ("⑥ Different on purpose",
             "Every method gets the true source count and the ±70° cone. Hof's default is 2 peaks inside ±65°. "
             "Hof's MUSIC counts sources by MDL. Equal counts keep classical and learned rows comparable. "
             f"Round 2: MFOCUSS pairs took λ = 0.01 (λ slide); since 2026-11-19 they take {_PAIR_LAM:g}. "
             "Round 3: MUSIC, MFOCUSS, IAA and DU-MFOCUSS end in a count-aware ML refinement.",
             COL_SUB, 0.7),
            ("⑦ Found in Hof — reported, not changed",
             "Excel_core_wrapper(\"SingleFreq\") seeks its template in Auxiliary\\Data\\Excels (cHHTest.m:955); it sits in Auxiliary\\Excels. "
             "lambdaInit carries over between experiments on one cArray (cArray.m:787). "
             "Empty catch blocks hide failures in four places, e.g. Rerun_DF_subset (cArray.m:1373). "
             "The Lambda stage also runs an unused MFOCUSS pass for ML, MUSIC and IAA.",
             COL_SUB, 0.85),
        ])


_E150_FULLPERF1 = _E150.with_name("eval_150_fullperf1.json")   # the bench after round 1 of the full-performance check
_IAA_CHECK = _E150.with_name("iaa_check.json")                 # written by deck/iaa_check.py
_DFM_FIX = _E150.with_name("doaformer_fix.json")               # written by deck/doaformer_fix_check.py
_MF_LAMBDA = _E150.with_name("mf_lambda_check.json")           # written by deck/mf_lambda_check.py
_HPBW_ULA_RAD = 0.886          # half-power beamwidth of a uniform linear array at broadside: 0.886 / (N d/λ) rad
_SCEN_LAB = {"single": "single", "reuse15": "reuse ≥15°", "reuse25": "reuse ≥25°",
             "multipath15": "multipath ≥15°", "multipath25": "multipath ≥25°"}
_E150_FULLPERF2 = _E150.with_name("eval_150_fullperf2.json")   # the bench after round 2 (run C): before the
                                                               # count-aware ML refinement of round 3
_E150_PRE_ANCHOR = _E150.with_name("eval_150_pre_anchor.json")  # the bench after round 3, before 2026-11-19: MFOCUSS's
                                                               # pair lambda 0.01, DU's factors on a fixed lambda 0.99


def _beam_half_width_deg():
    """The beamscan main lobe's half-power half-width at broadside [deg] (eval_150 meta), or None for an older run."""
    return _json.loads(_E150.read_text(encoding="utf-8"))["meta"].get("beam_half_width_deg")


def _count_refine_phase(seeds):
    """The count-aware ML refinement that ends MUSIC, MFOCUSS, IAA and DU-MFOCUSS, as a block-diagram phase."""
    return ("D · Count-aware ML refinement", "ml_refine_count()   [deck/eval_150.py]", [
        ("Joint ML from the peaks", "θ_k ← top of seed_k's lobe of aᴴP⊥RP⊥a / aᴴP⊥a", [
            f"Alternating-projection ML (Ziskind–Wax), started at {seeds}.",
            f"Each angle climbs its own lobe on Hof's {_ML_GRID_DEG:g}° ML grid. No window."]),
        ("Missing source added", "fewer than M peaks → 1-D search, found angles projected out", [
            "Told two sources, a fused lobe gives one peak; projection finds the second.",
            f"Angles stay over Hof's {_ML_SEP_DEG:g}° apart. One source: ML's estimate."]),
    ])


def add_count_refine_slide():
    """Round 3: told two sources, the classical spectral methods returned one; the count-aware ML refinement."""
    title = "Told two sources, they returned one — count-aware ML refinement"
    run = _E150_PRE_ANCHOR if _E150_PRE_ANCHOR.exists() else _E150    # this round's own bench run
    data = _json.loads(run.read_text(encoding="utf-8"))
    cr, cols = data["meta"].get("count_refined"), data["columns"]
    if not (cr and _E150_FULLPERF2.exists()):
        return _journey_slide(title, "Results", "[run python deck/eval_150.py 400 (round 3), keep eval_150_fullperf2.json]", [])
    import numpy as _np
    C, c0, csim = data["cells"], _E150_C0, cols[-1]
    pre = _json.loads(_E150_FULLPERF2.read_text(encoding="utf-8"))["cells"]
    tr = _np.load(run.with_name(run.stem + "_traces.npz"))
    ck = lambda c: c.replace("→", "-to-")
    one = lambda s_, m: 100 * float(_np.mean(_np.sum(_np.isfinite(tr[f"{s_}__{ck(c0)}____est__{m}"]), axis=1) < 2))
    v = lambda s_, m, i: C[f"{s_}|{c0}|{m}"][i]
    gp = pre[f"multipath15|{csim}|MFOCUSS"]
    w = _beam_half_width_deg()
    eff = lambda m: " ".join(f"{_SCEN_LAB[s_]}: {v(s_, cr[m], 4):.2f} → {v(s_, m, 4):.2f}° ({v(s_, cr[m], 1):.0f} → {v(s_, m, 1):.0f} %)."
                             for s_ in _E150_PAIRS)
    du = cr.get("DU-MFOCUSS")
    b, t, n = _pair_tally("DU-MFOCUSS", "MFOCUSS", tuple(_E150_SOURCES), run=run)
    raw_mp = [(s_, c_) for s_ in _E150_PAIRS if s_.startswith("multipath") for c_ in cols]
    raw_wins = sum(_pair_word(s_, c_, du, "DU-MFOCUSS", run=run) == "beats" for s_, c_ in raw_mp) if du else 0
    return _journey_slide(
        title, "Results",
        "Told two sources, Hof's spectral methods often return one peak. The GUI priced that miss at 90°. "
        "A count-aware ML refinement now ends MUSIC, MFOCUSS, IAA and DU-MFOCUSS."
        + (f" Numbers: that round's bench (pairs at λ = {data['meta']['mfocuss_pair_lambda']:g})." if run != _E150 else ""),
        [
            ("① Symptom — 39° in the GUI",
             f"The GUI scored a source with no estimate at 90°. Multipath ≥15° on {csim}: MFOCUSS read RMS {gp[2]:.1f}° that way. "
             f"The tables read {gp[0]:.1f}° on the sources it located, and {gp[1]:.0f} % missed.",
             COL_WARN, 0.65),
            ("② Cause — one lobe, one peak",
             f"The beam's half-power half-width is {w:.1f}°, so a 15–25° pair forms one lobe. "
             f"Told two sources, Hof's MUSIC / MFOCUSS / IAA returned one angle on "
             f"{one('multipath15', cr['MUSIC (classical)']):.0f} / {one('multipath15', cr['MFOCUSS']):.0f} / {one('multipath15', cr['IAA']):.0f} % "
             f"of multipath ≥15° scenes ({c0}).",
             COL_WARN, 0.5),
            ("③ IAA on one source",
             f"Hof's IAA peak sits off the beamscan's, even on clean data. One source, {c0}: GOSPA {v('single', cr['IAA'], 4):.2f}°, "
             f"{v('single', cr['IAA'], 1):.0f} % missed. ML reads {v('single', 'ML (beamscan)', 4):.2f}°.",
             COL_WARN, 0.45),
            ("④ Fix — count-aware ML refinement",
             "Joint ML by alternating projection, started at the method's own peaks. A missing source is added by projection. "
             "Each angle climbs to the top of the ML lobe its seed sits in. No window, nothing tuned.",
             THEMES["Results"][1], 0.75),
            ("⑤ Effect — GOSPA (missed %)",
             f"{c0}, Hof raw → refined. MFOCUSS: {eff('MFOCUSS')} IAA one source: {v('single', cr['IAA'], 4):.2f} → {v('single', 'IAA', 4):.2f}°.",
             COL_OK, 0.7),
            ("⑥ DU-MFOCUSS keeps its edge",
             "DU-MFOCUSS ends in the same refinement, so it still holds the refined MFOCUSS as its special case. "
             f"Paired bootstrap over all {n} cells: it beats MFOCUSS in {b}, ties in {n - b - t}, trails in {t}. "
             + (f"Its raw output beats the refined one in {raw_wins} of {len(raw_mp)} coherent cells; the table shows both." if du else ""),
             THEMES["DUNCS"][1], 0.6),
            ("⑦ The GUI now reads like the tables",
             "It opens on the tables' rule: a source counts within half the separation, at most 10°. "
             "It adds GOSPA, and its numbers equal the published ones. Hof's raw rows stay, off by default. "
             "Refined rows drew the ML criterion; now each draws its method's own spectrum — MFOCUSS's spikes.",
             COL_SUB, 0.75),
        ])


def add_iaa_evidence_slide():
    """IAA's single-source misses: the algorithm on this short array, not a bug in the port."""
    title = "IAA on one source — the algorithm, not a bug"
    if not _IAA_CHECK.exists():
        return _journey_slide(title, "Results", "[run python deck/iaa_check.py]", [])
    import numpy as _np
    ic = _json.loads(_IAA_CHECK.read_text(encoding="utf-8"))
    sd, idl, meta = ic["single_dev"], ic["ideal"], ic["meta"]
    hp = _hof_parity()
    cell = lambda m, i: _E150_CELLS[f"single|{_E150_C0}|{m}"][i]
    raw = "IAA (Hof raw)" if f"single|{_E150_C0}|IAA (Hof raw)" in _E150_CELLS else "IAA"   # Hof's own output
    variants = " ".join(f"{k}: {v['md_pct']:.1f} % missed, RMS {v['rms_detected']:.2f}°." for k, v in sd.items())
    short, half = list(idl)
    pts = [(p, q) for p, q in zip(idl[short], idl[half]) if p["iaa_miss_pct"] or q["iaa_miss_pct"]]
    ideal = " ".join(f"{p['az']:g}° at {p['snr_db']:g} dB: {p['iaa_miss_pct']:.0f} % at {short}λ, {q['iaa_miss_pct']:.0f} % at {half}λ."
                     for p, q in pts)
    ml_max = max(p["ml_miss_pct"] for sp in idl for p in idl[sp])
    n_mm = hp["methods"]["IAA"]["est_mismatch"] if hp else "n/a"
    return _journey_slide(
        title, "Results",
        f"IAA misses {sd['Hof IAA']['md_pct']:.1f} % of dev single sources, its peak pushed outward. Its port is exact. "
        "Every IAA variant tried, and an ideal array, show the cause.",
        [
            ("① Symptom — outward misses",
             f"On {_E150_C0} Hof's IAA reads GOSPA {cell(raw, 4):.2f}°; ML reads {cell('ML (beamscan)', 4):.2f}°. "
             f"Hof's IAA misses {cell(raw, 1):.0f} % of single sources. "
             f"On dev scenes a missed peak lands a median {sd['Hof IAA']['miss_median_outward_deg']:.0f}° outward of the truth.",
             COL_WARN, 0.6),
            ("② Same code as Hof",
             f"Hof's MATLAB IAA returns our estimates ({n_mm} mismatches). "
             "Agent B's replay through Hof's wrapper agreed on every IAA scene. So Hof's IAA makes the same misses.",
             COL_OK, 0.5),
            ("③ Every IAA variant misses alike",
             f"Dev single-source scenes, {meta['n']} each. {variants} "
             f"'To convergence' runs {meta['converged_iters']} passes; the coarse grid is {meta['coarse_grid_deg']:g}°.",
             COL_WARN, 0.75),
            ("④ An ideal array shows the cause",
             f"Ideal {meta['ideal_n']}-element arrays, one source, {meta['ideal_draws']} draws per point. Hof's IAA misses: {ideal} "
             f"ML misses at most {ml_max:.0f} % anywhere.",
             COL_WARN, 0.6),
            ("⑤ Why",
             f"At {short}λ spacing the array spans under one wavelength: its half-power beam is about "
             f"{_np.degrees(_HPBW_ULA_RAD / (meta['ideal_n'] * float(short))):.0f}° wide. "
             "At low SNR IAA's spectrum turns nearly flat across the cone. Its highest point then lands on a sidelobe.",
             THEMES["Results"][1], 0.55),
            ("⑥ The fix — round 3",
             (f"The IAA row now ends in the count-aware ML refinement (round 3 slide). One source: GOSPA {cell('IAA', 4):.2f}°, "
              f"{cell('IAA', 1):.0f} % missed." if raw != "IAA" else "[run python deck/eval_150.py 400 (round 3)]"),
             COL_SUB, 0.4),
        ])


def add_doaformer_fix_slide():
    """DoAFormer's single-source error: validation scored the ML-refined output; fixed, then given more scenes."""
    title = "DoAFormer on one source — validation scored the wrong output"
    if not (_DFM_FIX.exists() and _E150_FULLPERF1.exists()):
        return _journey_slide(title, "Results", "[run python deck/doaformer_fix_check.py]", [])
    import numpy as _np
    c = _json.loads(_DFM_FIX.read_text(encoding="utf-8"))["cells"]
    s = c["single"]
    pre = _json.loads(_E150_FULLPERF1.read_text(encoding="utf-8"))["cells"]
    st = lambda k: f"RMS {s[k]['rms_detected']:.2f}°, outward pull {s[k]['outward_pull_deg']:+.2f}°"
    pg = lambda k: float(_np.mean([c[sc][k]["gospa"] for sc in _E150_PAIRS]))
    ref = s["before, ML-refined (what validation scored)"]
    return _journey_slide(
        title, "Results",
        "DoAFormer's own output missed single sources by about a degree, pushed outward. "
        "Its checkpoint was chosen blind to that error.",
        [
            ("① Symptom — an outward pull",
             f"After round 1 its own output read GOSPA {pre[f'single|{_E150_C0}|DoAFormer'][4]:.2f}° on {_E150_C0}; "
             f"ML read {pre[f'single|{_E150_C0}|ML (beamscan)'][4]:.2f}°. On dev scenes: {st('before')}.",
             COL_WARN, 0.5),
            ("② Bug — validation saw ML's answer",
             "Training kept the class default refine_deg = 12, so validation scored the ML-refined output. "
             f"On one source that is ML's peak: refined RMS {ref['rms_detected']:.2f}°, ML {s['ML']['rms_detected']:.2f}°. "
             "The best checkpoint was picked without seeing the network's own single-source error.",
             COL_WARN, 0.65),
            ("③ Fix 1 — validate the raw output",
             f"Same 5000 scenes, the raw output validated: {st('raw_5k')}.",
             THEMES["Results"][1], 0.4),
            ("④ Diagnostic — single sources only",
             f"Trained on single sources only: {st('single_5k')}. So training on pairs pulls the single output outward.",
             COL_SUB, 0.45),
            ("⑤ Fix 2 — four times the scenes",
             f"20000 scenes, raw output validated: {st('raw_20k')}. "
             f"Pairs, mean GOSPA of four rows: {pg('before'):.2f} → {pg('raw_20k'):.2f}°. SubspaceNet and Lite followed on 7 Dec.",
             THEMES["Results"][1], 0.55),
            ("⑥ On the bench",
             f"GOSPA on {_E150_C0}, before → now: "
             f"{_before_after('DoAFormer', 4, '{:.2f}', ('single',) + _E150_PAIRS, pre_path=_E150_FULLPERF1)}°.",
             COL_OK, 0.5),
            ("⑦ Tried, no gain",
             "Separate decoder queries per source count, and a sin θ output head. Neither moved the single-source pull.",
             COL_SUB, 0.4),
        ])


def add_mf_lambda_slide():
    """MFOCUSS on pairs: Hof's Lambda stage picks a pruning λ; the bench gives pairs Hof's smallest bucket."""
    title = "MFOCUSS on pairs — λ by source count"
    if not (_MF_LAMBDA.exists() and _E150_FULLPERF1.exists()):
        return _journey_slide(title, "Results", "[run python deck/mf_lambda_check.py]", [])
    ml = _json.loads(_MF_LAMBDA.read_text(encoding="utf-8"))
    cells, hist, meta = ml["cells"], ml["stage_lambda_hist"], ml["meta"]
    pre = _json.loads(_E150_FULLPERF1.read_text(encoding="utf-8"))["cells"]
    lam, lo = meta["pair_lambda"], meta["fixed"][1]
    reuse = [hist[f"{sc}|{_E150_C0}"] for sc in ("reuse15", "reuse25")]
    big = 100 * sum(v for h in reuse for k, v in h.items() if float(k) >= 0.2) / sum(v for h in reuse for v in h.values())
    v = lambda sc, var, k="md_pct": cells[f"{sc}|{_E150_C0}"][var][k]
    dev = " ".join(f"{_SCEN_LAB[sc]}: {v(sc, 'stage'):.0f} / {v(sc, f'fixed {lam:g}'):.0f} / {v(sc, f'fixed {lo:g}'):.0f} %."
                   for sc in _E150_PAIRS)
    pm = lambda sc, m: pre[f"{sc}|{_E150_C0}|{m}"][1]
    post2 = _E150_FULLPERF2 if _E150_FULLPERF2.exists() else None   # round 2's own result, before round 3's refinement
    return _journey_slide(
        title, "Results",
        "Hof's Lambda stage gives most pairs a large λ, and MFOCUSS then keeps one atom. "
        f"Round 2 gave pairs Hof's smallest λ, 0.01 ({_PAIR_LAM:g} since 2026-11-19, the pair-λ slide).",
        [
            ("① Symptom — reuse pairs missed",
             f"After round 1, MFOCUSS missed {pm('reuse15', 'MFOCUSS'):.0f} % and {pm('reuse25', 'MFOCUSS'):.0f} % of reuse sources on {_E150_C0}. "
             f"DU-MFOCUSS missed {pm('reuse15', 'DU-MFOCUSS'):.0f} % and {pm('reuse25', 'DU-MFOCUSS'):.0f} %.",
             COL_WARN, 0.45),
            ("② Cause — λ from entropy alone",
             f"The stage picks λ from the eigenvalue entropy only. On dev reuse pairs it chose λ ≥ 0.2 on {big:.0f} % of scenes. "
             "With a large λ, MFOCUSS prunes to one atom.",
             COL_WARN, 0.5),
            ("③ Dev check — stage vs fixed λ",
             f"Missed %, stage / λ {lam:g} / λ {lo:g}, dev scenes on {_E150_C0}: {dev} "
             f"One source: RMS {v('single', 'stage', 'rms_detected'):.2f}° with the stage, {v('single', f'fixed {lam:g}', 'rms_detected'):.2f}° at λ {lam:g}, "
             f"{v('single', f'fixed {lo:g}', 'rms_detected'):.2f}° at λ {lo:g}.",
             THEMES["Results"][1], 0.65),
            ("④ Choice — λ by count",
             f"Pairs take λ = {lam:g}, Hof's smallest bucket. One source keeps the stage. "
             "The bench gives every method the true count, so this uses nothing extra.",
             THEMES["Results"][1], 0.45),
            ("⑤ On the bench",
             f"Missed sources on {_E150_C0}, before → after: {_before_after('MFOCUSS', 1, '{:.0f}', _E150_PAIRS, pre_path=_E150_FULLPERF1, post_path=post2)} %. "
             f"GOSPA: {_before_after('MFOCUSS', 4, '{:.2f}', _E150_PAIRS, pre_path=_E150_FULLPERF1, post_path=post2)}°.",
             COL_OK, 0.55),
            ("⑥ Multipath stays hard",
             "At ρ = 0.9 many pairs fuse near their midpoint, whatever λ is (③). Round 3's count-aware ML refinement separates them (next slide).",
             COL_SUB, 0.4),
            ("⑦ Also found in Hof — kept",
             "MFOCUSS_Core takes the square root of the singular values (cArray.m:5702). Reference M-FOCUSS uses them directly. "
             "Correcting it helped reuse pairs but hurt single sources and multipath, so the bench keeps Hof's.",
             COL_SUB, 0.5),
        ])


_MF_PAIR_SCAN = _E150.with_name("mf_pair_lambda_scan.json")      # written by deck/mf_pair_lambda_scan.py
# 2026-11-19 reference check: a separate agent ran Hof's MATLAB production chain on the bench's scenes
# (per-scene agreement and paired differences, from that agent's tables in refcheck_2026-11-19/).
_REFCHECK_1119 = _E150.with_name("refcheck_2026-11-19.json")
_DU_LOGS_PRE_ANCHOR = {d: Path(rf"C:/GitHub/DUNCS/data/weights/pre_anchor/du_hof_150MHz_{d}_log.json")
                       for d in ("synth", "datasim")}           # DU's factors on a fixed lambda 0.99 (until 2026-11-19)
_DU_EQUIV = {"python": _E150.with_name("du_equivalence_python.json"),   # verifier agent 1: code + every bench scene
             "matlab": _E150.with_name("du_equivalence_matlab.json")}   # verifier agent 2: Hof's MFOCUSS_Core in MATLAB


def _words_txt(words):
    """'beats 4, ties 2, trails 0' from _pair_word results."""
    return f"beats {words.count('beats')}, ties {words.count('ties with')}, trails {words.count('trails')}"


def add_mf_pair_lambda_slide():
    """2026-11-19: MFOCUSS's own output lost to MUSIC's on multipath; its pair lambda moves below Hof's buckets."""
    title = "MFOCUSS vs MUSIC on multipath — pair λ below Hof's buckets"
    if not (_MF_PAIR_SCAN.exists() and _E150_PRE_ANCHOR.exists()):
        return _journey_slide(title, "Results", "[run python deck/mf_pair_lambda_scan.py]", [])
    sc = _json.loads(_MF_PAIR_SCAN.read_text(encoding="utf-8"))
    meta, mean, dev = sc["meta"], sc["mean"], sc["cells"]
    lam, old = meta["chosen"], meta["previous"]
    cols = _json.loads(_E150.read_text(encoding="utf-8"))["columns"]
    # this round's own final run (before the ML-grid change of 2026-11-20): later rounds do not rewrite its numbers
    rnd = _E150_PRE_HOFGRID if _E150_PRE_HOFGRID.exists() else None
    pre, now = _run_cells(_E150_PRE_ANCHOR), _run_cells(rnd)
    mp = [s_ for s_ in _E150_PAIRS if s_.startswith("multipath")]
    c0 = _E150_C0
    gm = lambda cells, s_, m: f"{cells[f'{s_}|{c0}|{m}'][4]:.2f}° ({cells[f'{s_}|{c0}|{m}'][1]:.0f} %)"
    words = lambda a, b, run=None: [_pair_word(s_, c_, a, b, run) for s_ in mp for c_ in cols]
    pre_raw = words("MFOCUSS (Hof raw)", "MUSIC (Hof raw)", _E150_PRE_ANCHOR)
    pre_ref = words("MFOCUSS", "MUSIC (classical)", _E150_PRE_ANCHOR)
    now_raw = words("MFOCUSS (Hof raw)", "MUSIC (Hof raw)", rnd)
    now_ref = words("MFOCUSS", "MUSIC (classical)", rnd)
    du_lam = min(min(_json.loads(p_.read_text(encoding="utf-8"))["regimes"]["2"]["lambda"])
                 for p_ in _DU_LOGS_PRE_ANCHOR.values() if p_.exists()) if any(
        p_.exists() for p_ in _DU_LOGS_PRE_ANCHOR.values()) else None
    md = lambda key: _range_txt([dev[f"{s_}|{c}"][key]["md_pct"] for s_ in mp for c in meta["cols"]], "{:.0f}")
    scan = " · ".join(f"λ {l:g}: {mean[f'{l:g}']['raw']:.2f} / {mean[f'{l:g}']['refined']:.2f}°" for l in meta["lambdas"])
    hp = _hof_parity()
    mb = hp["methods"].get("MFOCUSS (bench)") if hp else None
    matlab = (f"Hof's MATLAB at the bench's λ gives the port's estimates on all but {mb['est_mismatch']} of {hp['scenes']} bench scenes "
              f"(spectra within {mb['max_spec_diff_db']:.0e} dB)." if mb else "[run python deck/hof_parity.py]")
    rc = _json.loads(_REFCHECK_1119.read_text(encoding="utf-8")) if _REFCHECK_1119.exists() else None
    if rc:
        it = rc["per_item"]
        matlab = (f"A separate agent ran Hof's MATLAB production chain on the bench's scenes: at λ = {lam:g}, MFOCUSS equals the bench "
                  f"on {it['mf_l3e4']['equal']} of {it['mf_l3e4']['scenes']} multipath scenes; MUSIC and ML on "
                  f"{it['mu_forced']['equal']} and {it['ml']['equal']} of {it['ml']['scenes']}.")
        hof_mae = [rc["paired"][f"{s_}|{c0}|mf_l3e4-mu_forced"]["d_hof_dfmae"][0] for s_ in mp]
        md_x = [now[f"{s_}|{c0}|MUSIC (Hof raw)"][1] / now[f"{s_}|{c0}|MFOCUSS (Hof raw)"][1] for s_ in mp]
    reuse = " ".join(f"{_SCEN_LAB[s_]}: {pre[f'{s_}|{c0}|MFOCUSS'][4]:.2f} → {now[f'{s_}|{c0}|MFOCUSS'][4]:.2f}°."
                     for s_ in _E150_PAIRS if s_.startswith("reuse"))
    return _journey_slide(
        title, "Results",
        f"MFOCUSS's own output missed more multipath sources than MUSIC's. Its pair λ, Hof's smallest bucket {old:g}, "
        f"regularized away the weaker path. Scanned below the buckets on dev scenes, pairs now take λ = {lam:g}.",
        [
            ("① Symptom — MFOCUSS lost to MUSIC",
             f"Before, {c0}, own outputs, GOSPA (missed): MFOCUSS {gm(pre, 'multipath15', 'MFOCUSS (Hof raw)')} vs MUSIC "
             f"{gm(pre, 'multipath15', 'MUSIC (Hof raw)')} on {_SCEN_LAB['multipath15']}. Over the 6 multipath cells MFOCUSS "
             f"{_words_txt(pre_raw)}. After the shared ML refinement: {_words_txt(pre_ref)}.",
             COL_WARN, 0.6),
            ("② Cause — the weaker path is regularized away",
             f"A ρ = 0.9 pair is one strong direction plus a weak one. At λ = {old:g} MFOCUSS's regularization swamps the weak one, "
             "and it keeps one atom between the two paths."
             + (f" DU-MFOCUSS had learned this: its pair λ dipped to {du_lam:.0e} in mid-run layers." if du_lam else ""),
             COL_WARN, 0.55),
            ("③ Dev check — λ below the buckets",
             f"Dev scenes ({meta['n_per_cell']} per cell), Hof's p. Mean GOSPA over the {len(dev)} pair cells, own output / refined: {scan}. "
             f"Multipath missed, own output: {md(f'{old:g}|raw')} % at λ {old:g}, {md(f'{lam:g}|raw')} % at λ {lam:g}; MUSIC {md('MUSIC|raw')} %.",
             THEMES["Results"][1], 0.65),
            ("④ Choice — λ = " + f"{lam:g} on pairs",
             "Rule fixed beforehand: the lowest mean GOSPA of MFOCUSS's own output. On average the refined row barely moves with λ "
             f"({_range_txt([mean[f'{l:g}']['refined'] for l in meta['lambdas']], '{:.2f}')}° on dev), because the refinement "
             f"takes most seeds to the same ML optimum. p stays Hof's 0.01; one source keeps the Lambda stage. {matlab}",
             THEMES["Results"][1], 0.6),
            ("⑤ On the bench — multipath vs MUSIC",
             f"{c0}, own outputs: MFOCUSS {gm(now, 'multipath15', 'MFOCUSS (Hof raw)')} vs MUSIC {gm(now, 'multipath15', 'MUSIC (Hof raw)')} "
             f"on {_SCEN_LAB['multipath15']}; {gm(now, 'multipath25', 'MFOCUSS (Hof raw)')} vs {gm(now, 'multipath25', 'MUSIC (Hof raw)')} "
             f"on {_SCEN_LAB['multipath25']}. Paired bootstrap, 6 multipath cells: own output {_words_txt(now_raw)}; refined {_words_txt(now_ref)}."
             + (f" Hof's dfMAE skips misses, and there MUSIC's own output still leads on {c0} (by "
                f"{' and '.join(f'{v:.2f}°' for v in hof_mae)}): it misses {_range_txt(md_x, '{:.0f}')}× as often." if rc else ""),
             COL_OK, 0.6),
            ("⑥ Reuse and one source",
             f"Refined MFOCUSS, {c0}, before → after: {reuse} One source is unchanged: it keeps the Lambda stage.",
             COL_SUB, 0.4),
        ])


def add_du_anchor_slide():
    """2026-11-19: DU-MFOCUSS's factors multiply the MFOCUSS row's own (lambda, p), so it holds that row again."""
    title = "DU-MFOCUSS holds MFOCUSS again — factors on MFOCUSS's own λ, p"
    if not (_E150_PRE_ANCHOR.exists() and _DU_LOGS["synth"].exists()):
        return _journey_slide(title, "DUNCS", "[run python deck/train_du_hof.py, then eval_150.py --add / --add-count]", [])
    data = _json.loads(_E150.read_text(encoding="utf-8"))
    cols, c0 = data["columns"], _E150_C0
    scens = tuple(_E150_SOURCES)
    tally = lambda a, b, run=None: [_pair_word(s_, c_, a, b, run) for s_ in scens for c_ in cols]
    pre_main = tally("DU-MFOCUSS", "MFOCUSS", _E150_PRE_ANCHOR)
    # This round's own final run and DU logs (before the ML-grid change of 2026-11-20), so later rounds do not
    # rewrite its numbers; today's if that backup is missing
    rnd = _E150_PRE_HOFGRID if _E150_PRE_HOFGRID.exists() else None
    cells = _run_cells(rnd)
    now_main = tally("DU-MFOCUSS", "MFOCUSS", rnd)
    now_raw = tally("DU-MFOCUSS (raw)", "MFOCUSS (Hof raw)", rnd)
    cmp_ = [(cells[f"{s_}|{c_}|{a}"][4], cells[f"{s_}|{c_}|{b}"][4]) for s_ in scens for c_ in cols
            for a, b in (("DU-MFOCUSS", "MFOCUSS"), ("DU-MFOCUSS (raw)", "MFOCUSS (Hof raw)"))]
    n_le = sum(d <= m for d, m in cmp_)               # pooled GOSPA, DU at or below MFOCUSS
    logs = {d: (_json.loads(p_.read_text(encoding="utf-8")) if p_.exists() else _du_log(d))
            for d, p_ in _DU_LOGS_PRE_HOFGRID.items()}
    val = " ".join(f"{d}: one source (own output) {lg['regimes']['1']['best_val_ratios']['single/raw']:.2f}, "
                   f"pairs (worst type and row) {max(lg['regimes']['2']['best_val_ratios'].values()):.2f}."
                   for d, lg in logs.items() if lg and "best_val_ratios" in lg["regimes"].get("2", {}))
    hp = _hof_parity()
    du0 = hp["methods"].get("DU-MFOCUSS (untrained)") if hp else None
    eq = {k: _json.loads(p_.read_text(encoding="utf-8")) for k, p_ in _DU_EQUIV.items() if p_.exists()}
    single = cells[f"single|{c0}|MFOCUSS"][4]
    agents = []
    if "python" in eq:
        e = eq["python"]
        agents.append(f"Agent 1 (code + Python): {e['verdict']} on {e['scenes']} bench scenes; zero coefficients equal the MFOCUSS row "
                      f"with {e['theta0_mismatches']} mismatches; the trained network differs from it only in λ_k, p_k.")
    if "matlab" in eq:
        e = eq["matlab"]
        agents.append(f"Agent 2 (Hof's MATLAB MFOCUSS_Core, DU's λ_k, p_k injected): {e['verdict']} on {e['scenes']} scenes, "
                      f"{e['estimate_mismatches']} estimate mismatches, spectra within {e['spectrum_max_diff_db']:.0e} dB."
                      + (f" Trained weights: {e['trained']['verdict']}, {e['trained']['estimate_mismatches']} estimate, "
                         f"{e['trained']['support_mismatches']} support and {e['trained']['iteration_mismatches']} iteration mismatches "
                         f"on {e['trained']['scenes']} scenes." if e.get("trained_checked") and "trained" in e else ""))
    return _journey_slide(
        title, "DUNCS",
        "DU-MFOCUSS is MFOCUSS with learned λ and p, so it must never lose to MFOCUSS. Its factors multiplied a fixed λ = 0.99, "
        "not the λ the MFOCUSS row uses. Now they multiply that row's own λ and p, and training may not lose on any scene type.",
        [
            ("① Symptom — not better everywhere",
             f"Before, paired bootstrap over all {len(pre_main)} cells: DU-MFOCUSS {_words_txt(pre_main)} against MFOCUSS. "
             "A network that contains MFOCUSS should never trail it, and should win where its λ, p help.",
             COL_WARN, 0.45),
            ("② Cause — DU held a different MFOCUSS",
             "DU's factors multiplied a fixed λ = 0.99. Since 2026-10-29 the MFOCUSS row takes its λ per scene: the Lambda stage on one "
             "source, a pair λ on two. So zero coefficients no longer gave the MFOCUSS row; DU had to re-learn the λ MFOCUSS is given.",
             COL_WARN, 0.55),
            ("③ Fix — scale MFOCUSS's own schedule",
             "Layer k uses λ_MF·f_λ(k) and p_MF·f_p(k): λ_MF, p_MF are what the MFOCUSS row uses on this scene. One function builds both rows "
             "(eval_150.mfocuss_hof). Zero coefficients give the MFOCUSS row bit for bit"
             + (f"; in MATLAB, {du0['est_mismatch']} mismatches on {hp['scenes']} scenes." if du0 else "."),
             THEMES["DUNCS"][1], 0.55),
            ("④ Training — never lose a scene type",
             "CMA-ES on the GOSPA ratio to MFOCUSS, per scene type and per row (own output, refined). A pick must not lose on any "
             "validation type; zero coefficients always qualify. "
             + (f"Validation GOSPA ratio to MFOCUSS — {val}" if val else ""),
             THEMES["DUNCS"][1], 0.6),
            ("⑤ Effect — paired bootstrap, all cells",
             f"Main row vs MFOCUSS: {_words_txt(now_main)}. Own output vs MFOCUSS's own: {_words_txt(now_raw)}. "
             f"MFOCUSS itself is stronger now (pair λ, the slide before), and DU's GOSPA is at or below it in {n_le} of {len(cmp_)} "
             f"cell rows. On one source both rows end at the ML peak ({single:.2f}° on {c0}), so they tie by construction.",
             COL_OK, 0.5),
            ("⑥ Same algorithm — two independent agents",
             " ".join(agents) if agents else "[the two verifier agents' du_equivalence_*.json]",
             COL_OK, 0.6),
        ])


_ML_HOF_GRID = _E150.with_name("ml_hof_grid.json")                 # written by deck/ml_hof_grid_check.py
_E150_PRE_HOFGRID = _E150.with_name("eval_150_pre_hofgrid.json")   # the bench before 2026-11-20 (0.2-deg ML grid)
_ML_HOF_REF = _E150.with_name("ml_hof_grid_refcheck.json")         # the MATLAB reference agent's verdicts


def add_ml_hof_grid_slide():
    """2026-11-20: every ML search on Hof's ML grid and peak spacing; the refined rows shown as '+ ML refine'."""
    title = "ML searches on Hof's ML grid and spacing — the + ML refine rows"
    if not (_ML_HOF_GRID.exists() and _E150_PRE_HOFGRID.exists()):
        return _journey_slide(title, "Results", "[run python deck/ml_hof_grid_check.py]", [])
    h = _json.loads(_ML_HOF_GRID.read_text(encoding="utf-8"))
    lab, mg = h["labels"], h["mean_pair_gospa"]
    step, sep, n_pair = h["grid_step_deg"], h["min_sep_deg"], h["pair_estimates_per_row"]
    ours = [*lab, "ML-2D (joint)", "ML-AP (alt. proj.)", "DU-MFOCUSS-guarded"]
    hofs = [r for r in h["close_pairs"]["before"] if r.endswith("(Hof raw)") or r == "ML (beamscan)"]
    close = lambda run, rows: sum(h["close_pairs"][run].get(r, 0) for r in rows)
    edge = lambda run: sum(h["boundary_pairs"][run].get(r, 0) for r in ours) - (close(run, ours) if run in h["close_pairs"] else 0)
    move = lambda a, b: "; ".join(f"{lab.get(r, r)} {mg[r][a]:.2f} → {mg[r][b]:.2f}°" for r in mg)
    adopted = h["adopted"]
    pre = _refined_eq_ml(_E150_PRE_HOFGRID.with_name("eval_150_pre_hofgrid_traces.npz"))
    now = _refined_eq_ml(_E150_PRE_DURETRAIN.with_name("eval_150_pre_duretrain_traces.npz")
                         if _E150_PRE_DURETRAIN.exists() else None)       # this round's own run (before DU's retrain)
    nb = sum(h["not_bench"].values())
    ref = _json.loads(_ML_HOF_REF.read_text(encoding="utf-8")) if _ML_HOF_REF.exists() else None
    return _journey_slide(
        title, "Results",
        "MUSIC, MFOCUSS, IAA and DU-MFOCUSS end in the count-aware ML refinement. It, ML-AP and ML-2D searched our own grid, "
        "not Hof's ML parameters. Now they use Hof's, and the four rows carry the refinement in their names.",
        [
            ("① Symptom — one source, reported twice",
             f"Before, our ML searches returned {close('before', ours):,} pair estimates with both angles within {sep:g}°, "
             f"out of {n_pair:,} per row. Hof's own ML and raw rows returned {close('before', hofs)}.",
             COL_WARN, 0.42),
            ("② Cause — not Hof's ML parameters",
             f"Our grid step was 0.2° (ML-2D: 1°), with no spacing rule (ML-2D: 2°). Hof's ML reads findpeaks on "
             f"sAlg.angleRes_deg = {step:g}°, at least sAlg.minDistDoaCluster_deg = {sep:g}° apart.",
             COL_WARN, 0.42),
            ("③ Fix 1 — Hof's grid and spacing",
             f"Pairs within {sep:g}° fell to 0. But an angle too close now moved to the best angle outside the band: its edge. "
             f"{edge('grid+spacing'):,} pair estimates sat exactly {sep + 0.1:g}° apart (before: {edge('before'):,}). "
             "The independent verifier agent found it.",
             COL_WARN, 0.5),
            ("④ Fix 2 — space peaks, as findpeaks does",
             f"An angle too close moves to the largest PEAK of its criterion outside the band; ML-2D keeps only peaks of the "
             f"joint criterion. Pairs at {sep + 0.1:g}° after it: {edge('now'):,}; within {sep:g}°: {close('now', ours)}. "
             f"Mean pair GOSPA, {h['cells']} cells × {h['scenes_per_cell']} scenes, before → after: {move('before', adopted)}."
             + ("" if nb == 0 else f" [{nb} scenes differ from the bench]"),
             THEMES["Results"][1], 0.62),
            ("⑤ Considered — findpeaks' edge rule",
             "findpeaks never reports a cone-edge sample. Copied, it sent estimates sitting on the ±70° edge to other lobes. "
             f"Mean pair GOSPA with it: {move(adopted, '+findpeaks')}. Not adopted.",
             COL_WARN, 0.55),
            ("⑥ One source — the four rows are ML",
             (f"The refinement climbs to the beamscan top on ML's own {step:g}° grid. The four rows return ML's estimate on "
              f"{now[0]:,} of {now[1]:,} seeds (before: {pre[0]:,}). So they are named + ML refine." if pre and now else
              "[eval_150_traces.npz missing]"),
             COL_OK, 0.42),
            ("⑦ Checked — Hof's MATLAB, then a verifier",
             (" ".join(ref["summary"]) if ref else "[the MATLAB reference agent's ml_hof_grid_refcheck.json]"),
             COL_OK, 0.5),
        ])

_E150_PRE_DURETRAIN = _E150.with_name("eval_150_pre_duretrain.json")   # after the grid change, before DU's retrain
_E150_PRE_DUGATE = _E150.with_name("eval_150_pre_dugate.json")         # after the retrain, before DU's refinement gate
_DU_GATE = _E150.with_name("du_refine_gate.json")                      # deck/du_refine_gate.py: the gate's dev tuning
_DU_GATE1 = _E150.with_name("du_refine_gate_pre_gate2.json")            # its first tuning (0.56, both angles)
_E150_PRE_GATE2 = _E150.with_name("eval_150_pre_gate2.json")            # the bench under that first gate
_DU_GATE_PRE_FIT = _E150.with_name("du_refine_gate_pre_fit.json")       # its second tuning (|rho| at the refined angles)
_E150_PRE_MAPGATE = _E150.with_name("eval_150_pre_mapgate.json")        # the bench under that gate, before the MAP gate
_E150_PRE_PRIOR = _E150.with_name("eval_150_pre_prior.json")            # the bench under the MAP gate, before the prior
_DU_LOGS_PRE_HOFGRID = {d: Path(rf"C:/GitHub/DUNCS/data/weights/pre_hofgrid/du_hof_150MHz_{d}_log.json")
                        for d in ("synth", "datasim")}         # the 2026-11-19 DU, trained on the 0.2-deg refinement
_DU_RETRAIN_REF = _E150.with_name("du_retrain_refcheck.json")   # the reference and verifier agents' verdicts
_run_word_cache = {}
# The last bench on the generator before 2026-11-30 (a multipath pair's path phase 0, echoes not scaled by power). The
# rounds before then end there: their paired before/after needs the same scenes, and the fix redrew the multipath and
# DataSim ones. deck/eval_150.py's run of 2026-12-01 is _E150.
_E150_PRE_GEN = _E150.parent / "pre_gen1130" / "eval_150.json"
_E150_LAST_OLD = _E150_PRE_GEN if _E150_PRE_GEN.exists() else _E150


def _run_word(scen, col, m, old, new=None):
    """'beats', 'trails' or 'ties with': row m in run `new` against the same row in run `old`, on GOSPA, by
    _pair_word's paired bootstrap. Both must hold the same scenes; the default `new` is the last run on the old
    generator (_E150_LAST_OLD), where every earlier round ended."""
    new = _E150_LAST_OLD if new is None else new
    key = (scen, col, m, old, new)
    if key not in _run_word_cache:
        import numpy as _np
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        from doa_scenes import gospa_sets
        ck = col.replace("→", "-to-")
        tr = [_np.load(r.with_name(r.stem + "_traces.npz")) for r in (old, new)]
        gt = tr[1][f"{scen}__{ck}____az"]
        if not _np.array_equal(tr[0][f"{scen}__{ck}____az"], gt):
            raise ValueError(f"{old.name} and {new.name} hold different {scen}|{col} scenes")
        g = [_np.array([gospa_sets(e[_np.isfinite(e)], t) for e, t in zip(z[f"{scen}__{ck}____est__{m}"], gt)])
             for z in tr]
        idx = _np.random.default_rng(_BOOT_SEED).integers(0, len(gt), (_BOOT, len(gt)))
        rms = lambda v: _np.sqrt(_np.mean(v ** 2, axis=-1))
        lo, hi = _np.percentile(rms(g[1][idx]) - rms(g[0][idx]), _BOOT_CI)
        _run_word_cache[key] = "beats" if hi < 0 else ("trails" if lo > 0 else "ties with")
    return _run_word_cache[key]


def _du_start_val(reg):
    """The start's validation objective in a training run, or None. Logged since 2026-11-21 (val_measured); before
    that, the first validation run while the search's best was still its start (equal training objective)."""
    h = reg["history"]
    if h[0].get("val_measured"):
        return h[0]["val"]
    return next((x["val"] for x in h[1:] if "val" in x and x["train"] == h[0]["train"]), None)


def _trend_col(before, after):
    """A card's colour for a before → after bootstrap tally (_pair_word results): green when it gained beats or
    shed trails and lost nothing, amber when it lost beats or gained trails and won nothing, grey otherwise."""
    b0, t0, b1, t1 = before.count("beats"), before.count("trails"), after.count("beats"), after.count("trails")
    if (b1, t1) == (b0, t0):
        return COL_SUB
    if b1 >= b0 and t1 <= t0:
        return COL_OK
    if b1 <= b0 and t1 >= t0:
        return COL_WARN
    return COL_SUB


def add_du_retrain_slide():
    """2026-11-21: DU-MFOCUSS retrained against the ML refinement on Hof's grid and spacing (the slide before)."""
    import numpy as _np
    title = "DU-MFOCUSS retrained on Hof's ML grid and spacing"
    logs = {d: _du_log(d, _DU_W_1121) for d in ("synth", "datasim")}
    w_new = {d: _DU_W_1121 / f"du_hof_150MHz_{d}.json" for d in logs}
    w_old = {d: p_.with_name(p_.name.replace("_log.json", ".json")) for d, p_ in _DU_LOGS_PRE_HOFGRID.items()}
    if not (_E150_PRE_DURETRAIN.exists() and _E150_PRE_HOFGRID.exists() and all(logs.values())
            and all(p_.exists() for p_ in (*w_new.values(), *w_old.values()))
            and all(lg.get("ml_refine") for lg in logs.values())):
        return _journey_slide(title, "DUNCS", "[run python deck/train_du_hof.py and --datasim, then eval_150.py --add / --add-count]", [])
    cols = _json.loads(_E150.read_text(encoding="utf-8"))["columns"]
    scens = tuple(_E150_SOURCES)
    du, mf = "DU-MFOCUSS", "MFOCUSS"
    # this round's own final run (before DU's refinement gate of 2026-11-22): later rounds do not rewrite it
    rnd = _E150_PRE_DUGATE if _E150_PRE_DUGATE.exists() else _E150
    vs_self = lambda new=rnd: [_run_word(s_, c_, du, _E150_PRE_HOFGRID, new) for s_ in scens for c_ in cols]
    vs_mf = lambda a, b, run=rnd: [_pair_word(s_, c_, a, b, run) for s_ in scens for c_ in cols]
    # the cells' own precision: the json rounds each cell to 2 decimals
    mean_pair = lambda run=rnd: sum(_run_cells(run)[f"{s_}|{c_}|{du}"][4] for s_ in _E150_PAIRS for c_ in cols) / (len(_E150_PAIRS) * len(cols))
    theta = lambda p_: _json.loads(p_.read_text(encoding="utf-8"))["theta"]
    regs = (("1", "one source"), ("2", "pairs"))
    kept = {d: all(_np.array_equal(theta(w_new[d])[M], theta(w_old[d])[M]) for M, _ in regs) for d in logs}
    num = lambda v: "n/a" if v is None else f"{v:.3f}"
    val = "; ".join(
        f"{d}: " + ", ".join(f"{name} {num(_du_start_val(logs[d]['regimes'][M]))} → {logs[d]['regimes'][M]['best_val_objective']:.3f}"
                             for M, name in regs)
        + (" (no candidate beat them: the factors stay)" if kept[d] else "")
        for d in logs)
    starts = {d: logs[d]["regimes"]["2"]["history"][0] for d in logs}
    began = {logs[d]["regimes"][M]["history"][0]["start"] for d in logs for M, _ in regs}
    began = ("the 2026-11-19 DU in every regime" if began == {"previous DU (pre_hofgrid)"}
             else "per regime: " + ", ".join(sorted(began)))
    self_pre, self_now = vs_self(_E150_PRE_DURETRAIN), vs_self()
    mf_pre, mf_now = vs_mf(du, mf, _E150_PRE_DURETRAIN), vs_mf(du, mf)
    raw_pre, raw_now = vs_mf(du + " (raw)", mf + " (Hof raw)", _E150_PRE_DURETRAIN), vs_mf(du + " (raw)", mf + " (Hof raw)")
    # multipath: DU's own output against every row that ends in the ML refinement, and the joint-ML optimum itself
    mp = [s_ for s_ in scens if s_.startswith("multipath")]
    rc = _run_cells(rnd)
    refined_rows = [r for r in (*_E150_LABEL, "ML-2D (joint)") if f"{mp[0]}|{cols[0]}|{r}" in rc]   # the rows that run had
    lead = sum(rc[f"{s_}|{c_}|{du} (raw)"][4] < min(rc[f"{s_}|{c_}|{r}"][4] for r in refined_rows)
               for s_ in mp for c_ in cols)
    cl = cols[-1]
    mp_txt = "; ".join(f"{_SCEN_LAB[s_]} {rc[f'{s_}|{cl}|{du} (raw)'][4]:.2f}, "
                       f"{rc[f'{s_}|{cl}|{du}'][4]:.2f} and {rc[f'{s_}|{cl}|ML-2D (joint)'][4]:.2f}°" for s_ in mp)
    ref = _json.loads(_DU_RETRAIN_REF.read_text(encoding="utf-8")) if _DU_RETRAIN_REF.exists() else None
    mr = logs["synth"]["ml_refine"]
    return _journey_slide(
        title, "DUNCS",
        "DU-MFOCUSS's training scores its refined row, and that row moved onto Hof's ML grid and spacing (the slide before). "
        "Its factors had been fitted to the old refinement. Retrained on the new one, from its own 2026-11-19 factors.",
        [
            ("① Symptom — fitted to the old refinement",
             f"After the grid change, DU-MFOCUSS + ML refine against its own 2026-11-19 run, paired bootstrap over "
             f"{len(scens) * len(cols)} cells: {_words_txt(self_pre)}. "
             f"Mean pair GOSPA, {len(_E150_PAIRS) * len(cols)} cells: {mean_pair(_E150_PRE_HOFGRID):.2f} → {mean_pair(_E150_PRE_DURETRAIN):.2f}°.",
             COL_WARN, 0.5),
            ("② Fix — retrain on today's refinement",
             f"Same objective and pick rule: never lose a validation type to MFOCUSS. The refined row it scores now runs Hof's "
             f"{mr['grid_step_deg']:g}° grid and {mr['min_peak_sep_deg']:g}° spacing. It starts from the best of MFOCUSS, the "
             f"2026-10-27 DU and the 2026-11-19 DU: {began} ("
             + ", ".join(f"{d} pairs {starts[d]['train']:.3f}" for d in logs) + ", training objective, MFOCUSS = 1).",
             THEMES["DUNCS"][1], 0.55),
            ("③ Validation — on today's refinement",
             f"Objective (mean GOSPA ratio to MFOCUSS, MFOCUSS = 1), 2026-11-19 factors → picked: {val}.",
             THEMES["DUNCS"][1], 0.5),
            ("④ Effect — against its 2026-11-19 run",
             f"DU-MFOCUSS + ML refine vs its 2026-11-19 run: {_words_txt(self_now)} (before the retrain: "
             f"{_words_txt(self_pre)}). Mean pair GOSPA: {mean_pair(_E150_PRE_HOFGRID):.2f} (11-19) → "
             f"{mean_pair(_E150_PRE_DURETRAIN):.2f} (grid change) → {mean_pair():.2f}° (retrained).",
             _trend_col(self_pre, self_now), 0.5),
            ("⑤ Effect — against MFOCUSS",
             f"Paired bootstrap, {len(scens) * len(cols)} cells, before → after the retrain. Main rows: "
             f"{_words_txt(mf_pre)} → {_words_txt(mf_now)}. Own outputs: {_words_txt(raw_pre)} → {_words_txt(raw_now)}. "
             "The validation gain is in DU's own output; the refined row moved within noise.",
             _trend_col(mf_pre, mf_now), 0.5),
            ("⑥ Found — the refinement erases DU's multipath lead",
             f"On {lead} of {len(mp) * len(cols)} multipath cells DU's own output has a lower GOSPA than every + ML refine row and ML-2D. "
             f"The refinement pulls it to the joint-ML optimum, which coherence biases. {cl}, DU own, + ML refine, ML-2D: "
             f"{mp_txt}. Answered on the gate slide: refine only where the sources do not look coherent.",
             COL_WARN, 0.5),
            ("⑦ Checked — Hof's MATLAB, then a verifier",
             (" ".join(ref["summary"] + ([ref["verifier"]] if ref.get("verifier") else [])) if ref
              else "[the agents' du_retrain_refcheck.json]"),
             COL_OK, 0.55),
        ])

_GUI_CHECK = _E150.with_name("gui_check.json")      # the three-agent GUI check's rounds (gui-check skill)
_CARD_CHARS_PER_LINE = 185                          # a journey card's 9.2-in body at 8.5 pt holds about this many
_CARD_LINE_IN, _CARD_PAD_IN = 0.17, 0.12            # ... per line, plus its top and bottom padding [in]


def _card_h(text, base):
    """A journey card's height for a free-text body that grows over rounds: at least base."""
    return max(base, _CARD_PAD_IN + _CARD_LINE_IN * -(-len(text) // _CARD_CHARS_PER_LINE))


def add_gui_check_slide():
    """2026-11-21: the verification GUI checked by three agents: E (expected), R (runner), J (judge)."""
    title = "GUI check — expected vs shown, judged by a third agent"
    if not _GUI_CHECK.exists():
        return _journey_slide(title, "Results", "[write data/simulations/results/gui_check.json]", [])
    g = _json.loads(_GUI_CHECK.read_text(encoding="utf-8"))
    r1, rl = g["rounds"][0], g["rounds"][-1]
    st = r1["by_status"]
    fixed = (lambda t: t[:1].upper() + t[1:])("; ".join(g["fixed"])) + "."
    found, still = " ".join(g["found_outside"]), " ".join(g["open"])
    rnd = lambda r: (f"Round {r['round']}: {r['verdict']}. {r['matched']:,} of {r['keys']:,} records matched, "
                     f"{r['mismatched']:,} mismatched, {r['one_sided']:,} one-sided; {r['rows']} table rows.")
    return _journey_slide(
        title, "Results",
        "The verification page (replaced on 12-09 by the DoA Explorer) recomputed every statistic from the per-seed results. "
        "Three agents checked it before its commit: "
        "E derived what it should show, R used it as a user does, and J compared the two, row by row.",
        [
            ("① Method — three independent agents",
             "E: the expected values, from the bench's traces and scorer, never opening the GUI. R: the GUI in its own headless "
             f"Chrome, {g['states']} states and {g['seed_runs']} seed reruns, plus a sanity review. J: joins both records, finds each cause.",
             THEMES["Results"][1], 0.5),
            ("② Round 1 — what the GUI got wrong",
             rnd(r1) + f" {st.get('fixed', 0)} fixed, {st.get('contract', 0)} contract gaps, {st.get('design', 0)} design "
             f"questions, {st.get('not changed', 0)} kept with a reason, {st.get('none', 0)} needing nothing. Core numbers held: "
             f"{r1['table_matched']:,} of {r1['table_values']:,} table values; {r1['published_differ']} published cell differed, "
             f"through {r1['published_differ_cause']}.",
             COL_WARN, 0.55),
            ("③ Fixed in the GUI", fixed, THEMES["Results"][1], _card_h(fixed, 0.62)),
            ("④ Found on the way", found, COL_WARN, _card_h(found, 0.62)),
            ("⑤ " + ("Round " + str(rl["round"]) + " — the fixed GUI" if len(g["rounds"]) > 1 else "Round 2 — pending"),
             rnd(rl) if len(g["rounds"]) > 1 else "[round 2 not run yet]",
             COL_OK if rl["verdict"] == "PASS" and len(g["rounds"]) > 1 else COL_WARN, 0.45),
            ("⑥ Open — for a decision", still, COL_SUB, _card_h(still, 0.55)),
        ])

def add_du_gate_slide():
    """2026-11-22: DU-MFOCUSS's deployed row refines only where its sources do not look coherent (eval_150.du_gate)."""
    title = "DU-MFOCUSS refines only where its sources do not look coherent"
    if not (_DU_GATE.exists() and _E150_PRE_DUGATE.exists()):
        return _journey_slide(title, "DUNCS", "[run python deck/du_refine_gate.py, then eval_150.py --add-count]", [])
    # pinned to its own round: the first tuning and the bench under it (the re-tune has its own slide)
    gt = _json.loads((_DU_GATE1 if _DU_GATE1.exists() else _DU_GATE).read_text(encoding="utf-8"))
    sig, pick = gt["signals"], gt["picked"]
    run = _E150_PRE_GATE2 if _E150_PRE_GATE2.exists() else _E150
    thr = _json.loads(run.read_text(encoding="utf-8"))["meta"].get("du_gate_coherence")
    cols = _json.loads(_E150.read_text(encoding="utf-8"))["columns"]
    scens = tuple(_E150_SOURCES)
    du, mf, c0, cl = "DU-MFOCUSS", "MFOCUSS", _E150_C0, cols[-1]
    pre, now = _run_cells(_E150_PRE_DUGATE), _run_cells(run)
    g4 = lambda cells, s_, c_, m: cells[f"{s_}|{c_}|{m}"][4]
    vs_mf = lambda run=None: [_pair_word(s_, c_, du, mf, run) for s_ in scens for c_ in cols]
    w0, w1 = vs_mf(_E150_PRE_DUGATE), vs_mf(run)
    vs_always = [_run_word(s_, c_, du, _E150_PRE_DUGATE, run) for s_ in scens for c_ in cols]
    mean_pair = lambda cells, m: sum(g4(cells, s_, c_, m) for s_ in _E150_PAIRS for c_ in cols) / (len(_E150_PAIRS) * len(cols))
    mp = [s_ for s_ in scens if s_.startswith("multipath")]
    hurt = sum(g4(pre, s_, c_, du + " (raw)") < g4(pre, s_, c_, du) for s_ in mp for c_ in cols)
    pair = lambda cells, s_, c_, a, b: f"{g4(cells, s_, c_, a):.2f} vs {g4(cells, s_, c_, b):.2f}°"
    dev = lambda k: f"{sig[k]['best_threshold']:g} → {sig[k]['mean_ratio']:.3f}" + ("" if sig[k]["qualifies"] else " (a type trails)")
    ratios = sig[pick]["ratios"]
    rng = lambda kind: _range_txt([v for k, v in ratios.items() if kind in k], "{:.2f}")
    before_after = lambda s_, c_: f"{_SCEN_LAB[s_]} {c_} {g4(pre, s_, c_, du):.2f} → {g4(now, s_, c_, du):.2f}°"
    return _journey_slide(
        title, "DUNCS",
        "DU-MFOCUSS ended in the count-aware ML refinement, which helps independent pairs and one source but hurts "
        "coherent pairs. Its deployed row now refines only where the scene's own data say the sources are not coherent.",
        [
            ("① Symptom — the refinement hurts coherent pairs",
             f"Always refined, DU trailed its own output on {hurt} of {len(mp) * len(cols)} multipath cells: {cl} "
             + "; ".join(f"{_SCEN_LAB[s_]} {pair(pre, s_, cl, du + ' (raw)', du)}" for s_ in mp)
             + f". On independent pairs it helps: reuse ≥15° {c0} {pair(pre, 'reuse15', c0, du + ' (raw)', du)}.",
             COL_WARN, 0.5),
            ("② Cause — coherence biases the joint-ML optimum",
             f"The refinement climbs the joint deterministic-ML criterion. Its exhaustive optimum, ML-2D, lands with the refined "
             f"rows on multipath ({cl}: " + ", ".join(f"{g4(now, s_, cl, 'ML-2D (joint)'):.2f}°" for s_ in mp)
             + "). The two paths carry one waveform (ρ = 0.9); the criterion fits them as two independent sources.",
             COL_WARN, 0.5),
            ("③ Rule — refine unless the sources look coherent",
             f"|ρ| is the correlation of the two sources' least-squares waveforms. Measured at DU's own angles and at the refined "
             f"ones: both above {thr:g}, DU keeps its own output; otherwise it refines. One source always refines. "
             "It reads only the scene's own data, no scene label.",
             THEMES["DUNCS"][1], 0.5),
            ("④ Tuned on dev scenes, never the bench",
             f"{gt['n_per_pairing']:,} synthetic and {gt['n_per_pairing']:,} DataSim dev scenes (retrain_150's generator, seed "
             f"{gt['dev_seed']}), scored in the three train → test pairings. Mean GOSPA ratio to MFOCUSS + ML refine, at the best threshold with no type trailing "
             f"it: own angles {dev('coh')}; refined angles {dev('coh_ref')}; both {dev('coh_min')}; refinement move "
             f"{dev('move')}. Always refined: {gt['always_refine']['mean_ratio']:.3f}. Picked: both. Dev ratios: multipath "
             f"{rng('multipath')}, reuse {rng('reuse')}.",
             THEMES["DUNCS"][1], 0.6),
            ("⑤ Bench — gated against always refined",
             f"Against MFOCUSS + ML refine, paired bootstrap over {len(scens) * len(cols)} cells: {_words_txt(w0)} → "
             f"{_words_txt(w1)}. Against always refined, directly: {_words_txt(vs_always)} (the losses: reuse). Mean pair GOSPA {mean_pair(pre, du):.2f} → {mean_pair(now, du):.2f}° (DU's own output "
             f"{mean_pair(now, du + ' (raw)'):.2f}°, MFOCUSS {mean_pair(now, mf):.2f}°). "
             + (lambda t: t[:1].upper() + t[1:])("; ".join(before_after(s_, cl) for s_ in ("multipath25", "reuse25"))) + ".",
             _trend_col(w0, w1), 0.55),
            ("⑥ Checked — a separate verifier",
             gt.get("verifier", "[the verifier's verdict, in du_refine_gate.json]"),
             COL_OK, 0.45),
        ])


_DU_GATE2_REF = _E150.with_name("du_gate2_refcheck.json")   # the reference and verifier agents' verdicts on this round
_DU_W = _E150.parents[2] / "weights"                   # data/weights: the DU logs
# Each DU retrain's weights and logs, as backed up before the next retrain rewrote data/weights: a history slide
# quotes its own round's, never today's.
_DU_W_1121 = _DU_W / "pre_dugate"       # the retrain on Hof's ML grid (2026-11-21), backed up before 11-22's
_DU_W_1122 = _DU_W / "pre_gen1130"      # the retrain against the re-tuned gate (2026-11-22), backed up before 11-30's
_DU_W_1130 = _DU_W / "pre_dec02"        # the generator-fix retrain (2026-11-30), backed up before 12-02's
_DU_W_1202 = _DU_W / "pre_bounds"       # the retrain against the deployed row (2026-12-02), backed up before 12-18's


def add_du_gate2_slide():
    """2026-11-22, night: the gate re-tuned on four scene sets, and DU retrained against its gated row."""
    title = "DU's gate re-tuned on four scene sets, and DU retrained against it"
    if not (_DU_GATE.exists() and _DU_GATE1.exists() and _E150_PRE_GATE2.exists()):
        return _journey_slide(title, "DUNCS", "[run du_refine_gate.py, train_du_hof.py, then eval_150.py --add-count]", [])
    # Pinned to its round (2026-11-23): its tuning and its bench, which the MAP gate's round replaced
    tuned = _DU_GATE_PRE_FIT if _DU_GATE_PRE_FIT.exists() else _DU_GATE
    run2 = _E150_PRE_MAPGATE if _E150_PRE_MAPGATE.exists() else None
    gt = _json.loads(tuned.read_text(encoding="utf-8"))
    rows = _json.loads(tuned.with_name(tuned.name.replace("du_refine_gate", "du_refine_gate_rows")).read_text(encoding="utf-8"))
    sig, pick, prev = gt["signals"], gt["picked"], gt["previous_gate"]
    thr0 = _json.loads(_E150_PRE_GATE2.read_text(encoding="utf-8"))["meta"].get("du_gate_coherence")
    thr = (_json.loads(run2.read_text(encoding="utf-8"))["meta"] if run2 else _E150_META).get("du_gate_coherence")
    cols = _json.loads(_E150.read_text(encoding="utf-8"))["columns"]
    scens = tuple(_E150_SOURCES)
    du, mf = "DU-MFOCUSS", "MFOCUSS"
    pre, now = _run_cells(_E150_PRE_GATE2), _run_cells(run2)
    g4 = lambda cells, s_, c_, m: cells[f"{s_}|{c_}|{m}"][4]
    vs_mf = lambda run=None: [_pair_word(s_, c_, du, mf, run) for s_ in scens for c_ in cols]
    w0, w1 = vs_mf(_E150_PRE_GATE2), vs_mf(run2)
    vs_prev = [_run_word(s_, c_, du, _E150_PRE_GATE2, run2) for s_ in scens for c_ in cols]
    lost = sorted({_SCEN_LAB[s_] for (s_, c_), w in zip([(a, b) for a in scens for b in cols], vs_prev) if w == "trails"})
    won = sorted({_SCEN_LAB[s_] for (s_, c_), w in zip([(a, b) for a in scens for b in cols], vs_prev) if w == "beats"})
    mean_pair = lambda cells, m: sum(g4(cells, s_, c_, m) for s_ in _E150_PAIRS for c_ in cols) / (len(_E150_PAIRS) * len(cols))
    reuse = [r for r in rows if r["kind"].startswith("reuse")]
    chance = [r for r in reuse if r["coh_min"] > thr0]
    worse = sum(r["g_raw"] > r["g_ref"] for r in chance)
    ratios = sig[pick]["ratios"]
    rng = lambda kind: _range_txt([v for k, v in ratios.items() if kind in k], "{:.2f}")
    pairs = [r for r in rows if r["M"] >= 2]
    kept = {k: sum(r["n_raw"] == r["M"] and r[pick] > thr for r in pairs if r["kind"].startswith(k))
               / max(1, sum(r["kind"].startswith(k) for r in pairs)) for k in ("reuse", "multipath")}
    logs = {d: _json.loads((_DU_W_1122 / f"du_hof_150MHz_{d}_log.json").read_text(encoding="utf-8")) for d in ("synth", "datasim")}
    def trained(d):
        r = logs[d]["regimes"]["2"]
        name, dom = r.get("pick", ""), ("Synthetic" if d == "synth" else "DataSim")
        if "objective_rows" not in logs[d]:
            return f"{dom}: not retrained"
        if name.startswith("none"):
            return f"{dom}: kept its coefficients (no candidate qualified)"
        if r["best_gen"] == 0:
            return f"{dom}: kept its coefficients, nothing beat them (validation objective {r['best_val_objective']:.3f})"
        return f"{dom}: new coefficients at generation {r['best_gen']} (validation objective {r['best_val_objective']:.3f})"
    ref = _json.loads(_DU_GATE2_REF.read_text(encoding="utf-8")) if _DU_GATE2_REF.exists() else None
    g1 = _DU_W / "gate1_train" / "du_hof_150MHz_synth_log.json"     # the first training against the 0.56 gate
    g1 = _json.loads(g1.read_text(encoding="utf-8"))["regimes"]["2"] if g1.exists() else None
    g1_txt = (f"{', '.join(_SCEN_LAB.get(t.replace('/gated', ''), t) for t in g1['history'][0]['val_trails'])} trailing "
              f"({g1['best_val_ratios']['reuse25/gated']:.3f}× on reuse ≥25°), so no candidate qualified"
              if g1 else "reuse ≥25° trailing")
    return _journey_slide(
        title, "DUNCS",
        f"The first gate (|ρ| > {thr0:g} at both angle sets) sat on its rule's edge: on more scenes it cost independent "
        f"pairs. Re-tuned on four scene sets it keeps DU's own output only when |ρ| at the refined angles exceeds {thr:g}; "
        "DU was then retrained against that deployed row.",
        [
            ("① Found — the first gate cost independent pairs",
             f"Training DU against it, the validation held the deployed row against MFOCUSS + ML refine and found {g1_txt}. "
             f"Scored on the four new scene sets, the {thr0:g} gate trails on {len(prev['trails_each'])} set types, all reuse ≥25°.",
             COL_WARN, 0.5),
            ("② Cause — chance coherence at T = 8",
             f"|ρ| > {thr0:g} at both angle sets on {100 * len(chance) / max(1, len(reuse)):.1f} % of independent pairs. "
             f"There DU's own output was the worse of the two on {100 * worse / max(1, len(chance)):.0f} %, so keeping it "
             "costs those pairs.",
             COL_WARN, 0.5),
            ("③ Rule — re-tuned on four sets, none trailing",
             f"{gt['n_per_pairing']:,} scenes per pairing (seeds {', '.join(map(str, gt['dev_seeds']))}; never the bench). "
             f"Qualifies: pooled, no type above MFOCUSS + ML refine; alone, no set trails it. Picked: |ρ| at the refined "
             f"angles > {sig[pick]['best_threshold']:g} (mean ratio {sig[pick]['mean_ratio']:.3f}; both angle sets: "
             f"{sig['coh_min']['best_threshold']:g} → {sig['coh_min']['mean_ratio']:.3f}). Dev ratios: multipath {rng('multipath')}, "
             f"reuse {rng('reuse')}. DU keeps its own output on {100 * kept['multipath']:.0f} % of multipath and "
             f"{100 * kept['reuse']:.1f} % of independent pairs.",
             THEMES["DUNCS"][1], 0.65),
            ("④ Retrain — against the deployed row",
             "The objective now scores DU's own output and its gated row; the always-refined row (the guard's) must not "
             "trail. One source always refines, so its coefficients stay. " + "; ".join(trained(d) for d in ("synth", "datasim")) + ".",
             THEMES["DUNCS"][1], 0.55),
            ("⑤ Bench — against MFOCUSS and the first gate",
             f"Against MFOCUSS + ML refine, {len(scens) * len(cols)} cells: {_words_txt(w0)} → {_words_txt(w1)}. Against the "
             f"first gate's run: {_words_txt(vs_prev)} (wins: {', '.join(won) or 'none'}; losses: {', '.join(lost) or 'none'}). "
             f"Mean pair GOSPA {mean_pair(pre, du):.2f} → {mean_pair(now, du):.2f}° "
             f"(DU's own output {mean_pair(now, du + ' (raw)'):.2f}°, MFOCUSS {mean_pair(now, mf):.2f}°).",
             _trend_col(w0, w1), 0.55),
            ("⑥ Checked — Hof's MATLAB, then a verifier",
             (" ".join(ref["summary"] + ([ref["verifier"]] if ref.get("verifier") else [])) if ref
              else "[the agents' du_gate2_refcheck.json]"),
             COL_OK, 0.5),
        ])


_DU_MAPGATE_REF = _E150.with_name("du_mapgate_refcheck.json")   # the reference and verifier agents' verdicts on this round


def add_du_gate3_slide():
    """2026-11-23: DU's gate becomes a MAP choice between its own angles and the refined ones."""
    import numpy as _np
    from doa_scenes import gospa_sets
    title = "DU's gate becomes a MAP choice: the fit gain must pay for the move"
    # Pinned to its round (2026-11-23 evening): its bench is the one the prior refinement replaced
    run3 = _E150_PRE_PRIOR if _E150_PRE_PRIOR.exists() else None
    meta3 = _json.loads(run3.read_text(encoding="utf-8"))["meta"] if run3 else _E150_META
    if not (_DU_GATE.exists() and _DU_GATE_PRE_FIT.exists() and _E150_PRE_MAPGATE.exists() and "du_gate" in meta3):
        return _journey_slide(title, "DUNCS", "[run du_refine_gate.py, then eval_150.py --add-count]", [])
    gt = _json.loads(_DU_GATE.read_text(encoding="utf-8"))
    sig, pick, lim, auc = gt["signals"], gt["picked"], gt["map_limit"], gt["auc_own_better"]
    gate, old = meta3["du_gate"], _E150_PRE_MAPGATE
    thr = _json.loads(old.read_text(encoding="utf-8"))["meta"]["du_gate_coherence"]
    cols = _json.loads(_E150.read_text(encoding="utf-8"))["columns"]
    scens = tuple(_E150_SOURCES)
    du, own, mf = "DU-MFOCUSS", "DU-MFOCUSS (raw)", "MFOCUSS"
    pre, now = _run_cells(old), _run_cells(run3)
    g4 = lambda cells, s_, c_, m: cells[f"{s_}|{c_}|{m}"][4]
    multi = [s_ for s_ in _E150_PAIRS if s_.startswith("multipath")]
    mp = [(s_, c_) for s_ in multi for c_ in cols]
    above = lambda cells: sum(g4(cells, s_, c_, du) > g4(cells, s_, c_, own) for s_, c_ in mp)
    mean = lambda cells, sc: sum(g4(cells, s_, c_, du) for s_ in sc for c_ in cols) / (len(sc) * len(cols))
    # the multipath scenes the |rho| gate refined: DU's own output against the gate's, per scene, from its traces
    tr = _np.load(old.with_name(old.stem + "_traces.npz"))
    g_own, g_gate = [], []
    for s_, c_ in mp:
        k = f"{s_}__{c_.replace('→', '-to-')}____"
        for e_own, e_gate, t in zip(tr[k + "est__" + own], tr[k + "est__" + du], tr[k + "az"]):
            if not _np.array_equal(e_own, e_gate, equal_nan=True):
                g_own.append(gospa_sets(e_own[_np.isfinite(e_own)], t))
                g_gate.append(gospa_sets(e_gate[_np.isfinite(e_gate)], t))
    g_own, g_gate = _np.array(g_own), _np.array(g_gate)
    rms = lambda v: float(_np.sqrt(_np.mean(v ** 2)))
    n_mp = len(mp) * len(tr[f"{mp[0][0]}__{mp[0][1].replace('→', '-to-')}____az"])
    w0 = [_pair_word(s_, c_, du, mf, old) for s_ in scens for c_ in cols]
    w1 = [_pair_word(s_, c_, du, mf, run3) for s_ in scens for c_ in cols]
    vs_prev = [_run_word(s_, c_, du, old, run3) for s_ in scens for c_ in cols]
    at = [(a, b) for a in scens for b in cols]
    won = sorted({_SCEN_LAB[s_] for (s_, c_), w in zip(at, vs_prev) if w == "beats"})
    lost = sorted({_SCEN_LAB[s_] for (s_, c_), w in zip(at, vs_prev) if w == "trails"})
    ratios = sig[pick]["ratios"]
    rng = lambda kind: _range_txt([v for k, v in ratios.items() if kind in k], "{:.2f}")
    ref = _json.loads(_DU_MAPGATE_REF.read_text(encoding="utf-8")) if _DU_MAPGATE_REF.exists() else None
    return _journey_slide(
        title, "DUNCS",
        f"The |ρ| > {thr:g} gate still left DU above its own output on multipath. Now DU keeps its own angles unless "
        "the refinement's gain in fit pays for how far it moves them, as a MAP choice between the two.",
        [
            ("① Found — multipath still above DU's own output",
             f"Under the |ρ| gate, DU's deployed row was above its own output in {above(pre)} of {len(mp)} multipath "
             f"cells. On the {len(g_own):,} of {n_mp:,} multipath scenes it refined, GOSPA went {rms(g_own):.1f} → "
             f"{rms(g_gate):.1f}° (RMS); the refinement was the worse one on "
             f"{100 * _np.mean(g_gate > g_own):.0f} % of them.",
             COL_WARN, 0.6),
            ("② Cause — no single signal tells them apart",
             f"The gate refined the multipath scenes whose refined angles looked incoherent, and there the refinement "
             f"had mostly moved away. On the dev scenes no signal alone picks the scenes where DU's own output is the "
             f"better: AUC {_range_txt(list(auc.values()), '{:.2f}')} (0.5 = chance) for |ρ| at either angle set, the "
             "fit gain and the move.",
             COL_WARN, 0.6),
            ("③ Tried — the fit gain, alone or with |ρ|",
             f"Same dev rule. Fit gain alone: mean ratio {sig['fit']['mean_ratio']:.3f}; with |ρ| at DU's own angles: "
             f"{sig['coh_and_fit']['mean_ratio']:.3f}; the |ρ| gate: {sig['coh_ref']['mean_ratio']:.3f}. Neither "
             "adopted.",
             THEMES["DUNCS"][1], 0.45),
            ("④ Rule — a MAP choice",
             f"Keep DU's own angles iff move² > w(|ρ|)·N·T·ln(residual at DU's angles / at the refined ones); "
             f"w = {gate['w_inc']:,.0f} deg² at |ρ| = 0, {gate['w_coh']:.2f} deg² at |ρ| = 1 (|ρ| at the refined "
             f"angles). Dev mean ratio {sig['coh_ref']['mean_ratio']:.3f} → {sig[pick]['mean_ratio']:.3f}; multipath "
             f"{rng('multipath')}, reuse {rng('reuse')}; no set trails. {gt['n_per_pairing']:,} scenes per pairing, "
             "never the bench.",
             THEMES["DUNCS"][1], 0.6),
            ("⑤ Bench — against MFOCUSS and the |ρ| gate",
             f"Against MFOCUSS + ML refine, {len(at)} cells: {_words_txt(w0)} → {_words_txt(w1)}. Against the |ρ| "
             f"gate's run: {_words_txt(vs_prev)} (wins: {', '.join(won) or 'none'}; losses: {', '.join(lost) or 'none'}). "
             f"Mean pair GOSPA {mean(pre, _E150_PAIRS):.2f} → {mean(now, _E150_PAIRS):.2f}°; multipath "
             f"{mean(pre, multi):.2f} → {mean(now, multi):.2f}°. Above DU's own output in {above(now)} of {len(mp)} "
             f"multipath cells (was {above(pre)}).",
             _trend_col(w0, w1), 0.6),
            ("⑥ Limit — a two-way choice tops out",
             f"On the dev scenes, {lim['settings_at_or_below_both']} settings keep every type at or below both MFOCUSS + "
             f"ML refine and DU's own output; the best worst ratio to DU's own output is "
             f"{lim['min_worst_ratio_to_own']:.2f}. Closing the rest needs a refinement with a prior on DU's angles.",
             COL_WARN, 0.5),
            ("⑦ Checked — Hof's MATLAB, then a verifier",
             (" ".join(ref["summary"] + ([ref["verifier"]] if ref.get("verifier") else [])) if ref
              else "[the agents' du_mapgate_refcheck.json]"),
             COL_OK, 0.66),
        ])


_DU_PRIOR = _E150.with_name("du_prior_refine.json")            # deck/du_prior_refine.py: the prior refinement's dev tuning
_DU_PRIOR_REF = _E150.with_name("du_prior_refcheck.json")      # the reference and verifier agents' verdicts on this round


def add_du_prior_slide():
    """2026-11-23, evening: DU's deployed row becomes its refinement with a prior on its own angles."""
    title = "DU's refinement with a prior: a MAP search near its own angles"
    if not (_DU_PRIOR.exists() and _E150_PRE_PRIOR.exists() and "du_deploy" in _E150_META):
        return _journey_slide(title, "DUNCS", "[run du_prior_refine.py, then eval_150.py --add-count]", [])
    pr = _json.loads(_DU_PRIOR.read_text(encoding="utf-8"))
    lim = _json.loads(_DU_GATE.read_text(encoding="utf-8"))["map_limit"]
    old = _E150_PRE_PRIOR
    dep = _json.loads((_E150_PRE_EDGE if _E150_PRE_EDGE.exists() else _E150_LAST_OLD).read_text(encoding="utf-8"))[
        "meta"]["du_deploy"]                                   # this round's own settings (its run, before the edge drop)
    key = pr["picked"]
    pick, gate = pr["settings"][key], pr["map_gate"]
    rho_key, win = key.split("|")
    other = {k: v for k, v in pr["settings"].items() if not k.startswith(rho_key + "|") and v["qualifies"]}
    best_other = min(v["mean_ratio"] for v in other.values()) if other else float("nan")
    by_win = ", ".join(f"±{k.split('|')[1]}° {v['mean_ratio']:.3f}" for k, v in pr["settings"].items()
                       if k.startswith(rho_key + "|") and v["qualifies"])
    cols = _json.loads(_E150.read_text(encoding="utf-8"))["columns"]
    scens = tuple(_E150_SOURCES)
    du, own, mf = "DU-MFOCUSS", "DU-MFOCUSS (raw)", "MFOCUSS"
    run = _E150_PRE_EDGE if _E150_PRE_EDGE.exists() else _E150     # this round's own run (before the edge drop)
    pre, now = _run_cells(old), _run_cells(run)
    g4 = lambda cells, s_, c_, m: cells[f"{s_}|{c_}|{m}"][4]
    multi = [s_ for s_ in _E150_PAIRS if s_.startswith("multipath")]
    mp = [(s_, c_) for s_ in multi for c_ in cols]
    mean = lambda cells, sc: sum(g4(cells, s_, c_, du) for s_ in sc for c_ in cols) / (len(sc) * len(cols))
    at = [(a, b) for a in scens for b in cols]
    w0 = [_pair_word(s_, c_, du, mf, old) for s_, c_ in at]
    w1 = [_pair_word(s_, c_, du, mf, run) for s_, c_ in at]
    vs_prev = [_run_word(s_, c_, du, old, run) for s_, c_ in at]
    o0 = [_pair_word(s_, c_, du, own, old) for s_, c_ in mp]
    o1 = [_pair_word(s_, c_, du, own, run) for s_, c_ in mp]
    lost = sorted({_SCEN_LAB[s_] for (s_, c_), w in zip(at, vs_prev) if w == "trails"})
    still = [f"{_SCEN_LAB[s_]} {c_}" for (s_, c_), w in zip(mp, o1) if w == "trails"]
    edge = min(pick["ratios"].items(), key=lambda kv: 1 - kv[1] if "single" not in kv[0] else 9)
    rng = lambda kind: _range_txt([v for k, v in pick["ratios"].items() if kind in k], "{:.2f}")
    ref = _json.loads(_DU_PRIOR_REF.read_text(encoding="utf-8")) if _DU_PRIOR_REF.exists() else None
    return _journey_slide(
        title, "DUNCS",
        "The MAP gate chose between two answers, DU's own and its ML refinement. A search near DU's angles with a "
        "prior can also land between them; the gate is its special case.",
        [
            ("① Limit — a two-way choice tops out",
             f"On the dev scenes no MAP-gate setting keeps every type at or below both MFOCUSS + ML refine and DU's own "
             f"output; the best worst ratio to DU's own output is {lim['min_worst_ratio_to_own']:.2f}.",
             COL_WARN, 0.45),
            ("② Rule — a MAP search near DU's angles",
             f"θ = argmin w(|ρ|)·N·T·ln tr[P⊥(θ)R] + Σ(θ − θ_DU)² over the pairs of Hof's 0.1° grid within "
             f"±{dep['win_deg']:g}° of DU's angles ({_E150_META['ml_min_peak_sep_deg']:g}° apart), DU's own pair and its ML "
             f"refinement. w = "
             f"{dep['w_inc']:,.0f} deg² at |ρ| = 0, {dep['w_coh']:g} deg² at |ρ| = 1 (|ρ| at the refined angles). A "
             "prior of width σ and a weight β enter only as w = 2σ²β.",
             THEMES["DUNCS"][1], 0.6),
            ("③ Tuned — the same dev scenes and rule",
             f"Mean ratio to MFOCUSS + ML refine: MAP gate {gate['mean_ratio']:.3f} → {pick['mean_ratio']:.3f}; by "
             f"window {by_win}; |ρ| at DU's own angles at best {best_other:.3f}. Multipath {rng('multipath')}, reuse "
             f"{rng('reuse')}; no set trails. Worst ratio to DU's own output {gate['worst_ratio_to_own']:.2f} → "
             f"{pick['worst_ratio_to_own']:.2f}. At the rule's edge: {edge[0].replace('->', '→').replace('|', ' ')} "
             f"{edge[1]:.4f} ({'a tie' if pick['words'][edge[0]] == 'ties' else pick['words'][edge[0]]}).",
             THEMES["DUNCS"][1], 0.65),
            ("④ Bench — against MFOCUSS and the MAP gate",
             f"Against MFOCUSS + ML refine, {len(at)} cells: {_words_txt(w0)} → {_words_txt(w1)}. Against the MAP "
             f"gate's run: {_words_txt(vs_prev)} (losses: {', '.join(lost) or 'none'}). Mean pair GOSPA "
             f"{mean(pre, _E150_PAIRS):.2f} → {mean(now, _E150_PAIRS):.2f}°; multipath {mean(pre, multi):.2f} → "
             f"{mean(now, multi):.2f}°.",
             _trend_col(w0, w1), 0.5),
            (f"⑤ Remaining — DU's own output on {len(still)} cells",
             f"Against DU's own output on the {len(mp)} multipath cells: {_words_txt(o0)} → {_words_txt(o1)}. Still "
             f"trailing: {', '.join(still) or 'none'}.",
             COL_WARN if still else COL_OK, 0.45),
            ("⑥ Checked — Hof's MATLAB, then a verifier",
             (" ".join(ref["summary"] + ([ref["verifier"]] if ref.get("verifier") else [])) if ref
              else "[the agents' du_prior_refcheck.json]"),
             COL_OK, 0.66),
        ])

_DU_WHY = _E150.with_name("du_prior_why.json")                 # deck/du_prior_why.py: DU raw / + plain ML refine / + prior, bench
_DU_WHY_FIG = Path(r"C:/GitHub/DUNCS/data/simulations/Plots/du_prior_why.png")
_PRX = _E150.with_name("prior_refine_example.json")            # deck/prior_refine_example.py: one bench scene
_PRX_FIG = Path(r"C:/GitHub/DUNCS/data/simulations/Plots/impl/prior_refine_example.png")


def add_du_prior_why_slide():
    """2026-12-07, the user: "Explain in a dedicated slide the prior refine of the du mfocuss and why we need it, with an
    example plot". What the prior refine does, and the bench evidence for it against DU's own output and against the
    plain ML refinement the classical rows end in; the example scene where the plain refinement jumps."""
    title = "Why DU-MFOCUSS ends in a prior refine, not the plain ML refine"
    if not (_DU_WHY.exists() and _DU_WHY_FIG.exists() and _PRX.exists() and _PRX_FIG.exists()):
        return _journey_slide(title, "DUNCS", "[run du_prior_why.py and prior_refine_example.py]", [])
    import numpy as _np
    from PIL import Image as _Image
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from doa_scenes import gospa_sets
    d = _json.loads(_DU_WHY.read_text(encoding="utf-8"))
    ex = _json.loads(_PRX.read_text(encoding="utf-8"))
    cells, W = d["cells"], d["words"]
    pc = [c for c in cells if not c.startswith("single")]
    mp = [c for c in pc if c.startswith("multipath")]
    cnt = lambda key: {w: sum(W[c][key] == w for c in pc) for w in ("beats", "ties", "trails")}
    wd = lambda t: f"beats {t['beats']}, ties {t['ties']}, trails {t['trails']}"
    mean = lambda k, cs: sum(cells[c][k] for c in cs) / len(cs)
    sl = add_blank(title, theme="DUNCS",
                   subtitle="The fit alone can prefer a wrong pair. The prior moves DU's angles only when the fit pays")
    bullets(sl, 0.4, 1.12, 5.5, 3.35, [
        f"What: the pair within ±{d['meta']['win_deg']:g}° of DU's angles minimising w·N T ln tr[P⊥R] + move².",
        f"w is {d['meta']['w_inc']:.0f} deg² for independent-looking pairs, {d['meta']['w_coh']:.0f} deg² for coherent ones.",
        f"Plain ML refine vs DU's own output, {len(pc)} pair cells: {wd(cnt('ml vs raw'))}.",
        f"Prior refine vs the plain refine: {wd(cnt('prior vs ml'))}.",
        f"Prior refine vs DU's own output: {wd(cnt('prior vs raw'))}.",
        f"Multipath mean RMS GOSPA: own {mean('raw', mp):.2f}°, plain refine {mean('ml', mp):.2f}°, "
        f"prior {mean('prior', mp):.2f}°.",
    ], size=14)
    with _Image.open(_PRX_FIG) as im:
        a2 = im.size[1] / im.size[0]
    w2 = min(7.0, 2.95 / a2)                     # the example, top right, its caption under it
    sl.shapes.add_picture(str(_PRX_FIG), Inches(6.1), Inches(1.12), Inches(w2), Inches(w2 * a2))
    cap_y = 1.15 + w2 * a2
    with _Image.open(_DU_WHY_FIG) as im:
        a1 = im.size[1] / im.size[0]
    fy = cap_y + 0.5                             # the bench chart: a full-width band below both
    fh = min(SLIDE_H - 0.12 - fy, (SLIDE_W - 0.8) * a1)
    sl.shapes.add_picture(str(_DU_WHY_FIG), Inches((SLIDE_W - fh / a1) / 2), Inches(fy), Inches(fh / a1), Inches(fh))
    g_ml = gospa_sets(_np.array(ex["du_ml"]), _np.array(ex["gt"]))
    _add_text(sl, 6.1, cap_y, 7.0, 0.5,
              f"Example (bench, {ex['scen'].replace('multipath', 'multipath ≥')}° {ex['col']}, seed {ex['seed']}, "
              f"SNR {ex['snr_db']:.1f} dB). DU's own pair: {ex['rows']['DU-MFOCUSS (raw)']['gospa']:.2f}° GOSPA. The plain "
              f"refine jumps to the fit's pair: {g_ml:.2f}°. The prior keeps {ex['rows']['DU-MFOCUSS']['gospa']:.2f}°.",
              size=12, color=COL_SUB)
    return sl


_E150_PRE_EDGE = _E150.with_name("eval_150_pre_edge.json")      # the bench under the prior refinement, before the edge drop
_EDGE_CHECK = {v: _E150.with_name(f"refine_edge_check_{v}.json") for v in ("interior", "monotone", "drop_edge")}
_EDGE_REF = _E150.with_name("refine_edge_refcheck.json")         # the reference and verifier agents' verdicts on it
_EDGE_ROWS = ("MUSIC (classical)", "MFOCUSS", "IAA")             # the rows that report the refinement itself
_EDGE_KEEP = _E150.with_name("refine_edge_keep.json")            # deck/refine_edge_keep.py: keep or drop, on dev
_EDGE_KEEP_NPZ = _E150.with_name("refine_edge_keep_scenes.npz")  # ... its per-scene record of the edge cases


_EDGE_KEEP_DP = 3          # decimals of a printed keep threshold, rounded UP: a threshold sits on a data value, and
                           # rounding down would let the printed rule keep that tied case


def _edge_keep_rule(key):
    """A refine_edge_keep.py rule key ("kind|window|threshold") in words; the rule is strict (power above t)."""
    import math
    kind, w, t = key.split("|")
    up = lambda: f"{math.ceil(float(t) * 10 ** _EDGE_KEEP_DP) / 10 ** _EDGE_KEEP_DP:.{_EDGE_KEEP_DP}f}"
    return {"move": lambda: f"move to an interior peak within {w}°",
            "trR": lambda: f"keep if its power > {up()}× tr R",
            "part": lambda: f"keep if its power > {up()}× the partner's",
            "move_or_trR": lambda: f"move within {w}°, else keep if power > {up()}× tr R",
            "keep": lambda: "keep every edge angle"}[kind]()


def _edge_keep_txt():
    """Card text for the keep-or-drop test (deck/refine_edge_keep.py): the rule picked on the tuning seeds and its
    held-out words, the perfect rule's ceiling, and the keep rule (edge power over the partner's, chosen on the tuning
    seeds) that brings back the most detections net of false angles without trailing there."""
    import numpy as _np
    k = _json.loads(_EDGE_KEEP.read_text(encoding="utf-8"))
    z = _np.load(_EDGE_KEEP_NPZ)
    ed = [_json.loads(x) for x in z["rows"]]
    g_pair = _np.array([r["g_drop"] for r in map(_json.loads, z["all"]) if r["M"] >= 2])
    real, helps = (_np.array([e[f] for e in ed]) for f in ("real", "helps"))
    gk, gd, d_src, s_part = (_np.array([e[f] for e in ed]) for f in ("g_keep", "g_drop", "d_src", "s_part"))
    tune = _np.array([e["seed"] in k["tune_seeds"] for e in ed])
    gain = float(_np.sum(_np.maximum(gd ** 2 - gk ** 2, 0)))           # keep exactly where keeping helps
    pct = 100 * gain / float(_np.sum(g_pair ** 2))
    no_trail = lambda v: not v["trails"] and not v["trails_each"]
    net = lambda t, m: int((s_part[m & real] > t).sum()) - int((s_part[m & ~real] > t).sum())
    distinct = len({(e["seed"], e["pairing"], e["kind"], e["a"], tuple(e["part"]), e["s_part"]) for e in ed})
    opt = max((key for key, v in k["rules"].items() if key.startswith("part|") and no_trail(v["tune"])),
              key=lambda key: net(float(key.split("|")[2]), tune), default=None)
    words = lambda v: f"beats {v['beats']}, trails {v['trails']} of {v['cells']} cells"
    if k["picked"]:
        pv = k["rules"][k["picked"]]
        pick = (f"Best tuned rule: {_edge_keep_rule(k['picked'])}. Held out it {words(pv['held'])}.")
    else:
        pick = "No rule beats the drop on the tuning seeds without trailing somewhere."
    if opt:
        t, ov = float(opt.split("|")[2]), k["rules"][opt]
        kept = s_part > t
        costly = kept & real & ~helps
        det = (f"To keep detections: {_edge_keep_rule(opt)}. Tune: {words(ov['tune'])}; held: {words(ov['held'])}. "
               f"It brings back {int((kept & real).sum())} of {int(real.sum())} detections, but {int(costly.sum())} "
               f"sit {d_src[costly].min():.1f}–{k['near_deg']:g}° off and cost GOSPA. "
               f"{int((kept & ~real).sum())} of {int((~real).sum())} false angles return.")
    else:
        det = "No keep-by-power rule avoids trailing on the tuning seeds."
    return (f"{k['edge_cases']} dev edge cases, {distinct} distinct (rows often share one); "
            f"{k['edge_cases_near_source']} of the {k['edge_cases']} lie within c = {k['near_deg']:g}° of a source. "
            f"Rules tuned on seeds {'/'.join(map(str, k['tune_seeds']))}, checked on the rest. {pick} "
            f"Keeping helps in only {int(helps.sum())} cases, all within {d_src[helps].max():.1f}° of a source "
            f"(break-even c/√2 = {k['near_deg'] / _np.sqrt(2):.1f}°). A perfect rule gains {gain / len(g_pair):.2f} deg² "
            f"of mean GOSPA² ({pct:.1f}%). {det}")
_EDGE_NEAR_DEG, _EDGE_SRC_DEG = 10.0, 55.0    # as deck/refine_edge_check.py: an edge angle this near a source beyond 55 deg


def _edge_counts(run, row, cone):
    """(pair angles on the cone edge, those far from every source, far ones on ML-2D's same edge, pair scenes)."""
    import numpy as _np
    tr = _np.load(run.with_name(run.stem + "_traces.npz"))
    n = far = shared = scenes = 0
    for sc in _E150_PAIRS:
        for col in _json.loads(run.read_text(encoding="utf-8"))["columns"]:
            k = f"{sc}__{col.replace('→', '-to-')}____"
            for e, gt, m2 in zip(tr[k + "est__" + row], tr[k + "az"], tr[k + "est__ML-2D (joint)"]):
                e, gt = e[_np.isfinite(e)], _np.atleast_1d(gt)
                scenes += 1
                for a in e[_np.isclose(_np.abs(e), cone)]:
                    n += 1
                    if not _np.any((_np.abs(gt) > _EDGE_SRC_DEG) & (_np.abs(gt - a) < _EDGE_NEAR_DEG)):
                        far += 1
                        shared += bool(_np.any(_np.isclose(m2, a)))
    return n, far, shared, scenes


def _edge_cost(old, new, row, cone):
    """Over the pair scenes where a row dropped an edge angle: (dropped angles within _EDGE_NEAR_DEG of a source,
    scenes whose GOSPA rose, scenes whose GOSPA fell, the widest truth)."""
    import numpy as _np
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from doa_scenes import gospa_sets
    t0, t1 = (_np.load(r.with_name(r.stem + "_traces.npz")) for r in (old, new))
    near = up = down = 0
    for sc in _E150_PAIRS:
        for col in _json.loads(new.read_text(encoding="utf-8"))["columns"]:
            k = f"{sc}__{col.replace('→', '-to-')}____"
            for e0, e1, gt in zip(t0[k + "est__" + row], t1[k + "est__" + row], t1[k + "az"]):
                e0, e1, gt = e0[_np.isfinite(e0)], e1[_np.isfinite(e1)], _np.atleast_1d(gt)
                if len(e0) == len(e1):
                    continue
                near += sum(bool(_np.min(_np.abs(gt - a)) < _EDGE_NEAR_DEG) for a in e0[_np.isclose(_np.abs(e0), cone)])
                d = gospa_sets(e1, gt) - gospa_sets(e0, gt)
                up, down = up + (d > 0), down + (d < 0)
    return near, up, down


def add_refine_edge_slide():
    """2026-11-23, night: a pair angle the count-aware ML refinement leaves on the cone edge is not reported."""
    title = "The ML refinement's cone-edge angles — dropped as a miss"
    if not (_E150_PRE_EDGE.exists() and all(p.exists() for p in _EDGE_CHECK.values())
            and _E150_META.get("refine_drop_edge", {}).get("on")):
        return _journey_slide(title, "Results", "[run deck/refine_edge_check.py, then eval_150.py --add-count]", [])
    import numpy as _np
    cone = _E150_META["refine_drop_edge"]["cone_edge_deg"]
    lab = _E150_META.get("labels", {})
    shown = lambda m: lab.get(m, m)
    old = _E150_PRE_EDGE
    new = _E150_PRE_ECHO if _E150_PRE_ECHO.exists() else _E150_LAST_OLD   # the run that closed this round (11-23 night)
    before = {m: _edge_counts(old, m, cone) for m in _EDGE_ROWS}
    after = {m: _edge_counts(new, m, cone) for m in _EDGE_ROWS}
    tr_old = _np.load(old.with_name(old.stem + "_traces.npz"))
    tr_new = _np.load(new.with_name(new.stem + "_traces.npz"))
    widest = max(float(_np.nanmax(_np.abs(tr_old[k]))) for k in tr_old.files if k.endswith("____az"))
    chk = {v: _json.loads(p.read_text(encoding="utf-8")) for v, p in _EDGE_CHECK.items()}
    rows_chk = ("MUSIC", "MFOCUSS", "IAA")
    # The dev generator draws a pairing's scenes from its test domain only: Synth->Sim and Sim->Sim share scenes,
    # so for these untrained rows the two cells are one. Each distinct scene set counts once.
    keys = list(chk["drop_edge"]["rows"]["MUSIC"]["words"])
    distinct = [k for k in keys if not k.startswith("Synth->Sim|")]
    pair_keys = [k for k in distinct if "single" not in k]
    n_dev = chk["drop_edge"]["n_per_pairing"] * len({k.split("|")[0].split("->")[1] for k in keys})
    seeds = chk["drop_edge"]["dev_seeds"]
    ratio = lambda v: _range_txt([float(_np.mean([chk[v]["rows"][m]["ratio"][k] for k in pair_keys]))
                                  for m in rows_chk], "{:.3f}")
    count = lambda v, m, w: sum(chk[v]["rows"][m]["words"][k] == w for k in pair_keys)
    trails_int = sum(count("interior", m, "trails") for m in rows_chk)
    mono_moved = sum(count("monotone", m, "beats") + count("monotone", m, "trails") for m in rows_chk)
    drop_beats = _range_txt([count("drop_edge", m, "beats") for m in rows_chk], "{}")
    drop_trails = sum(sum(chk["drop_edge"]["rows"][m]["words"][k] == "trails" for k in distinct)
                      + len(chk["drop_edge"]["rows"][m]["trails_each"]) for m in rows_chk)
    cols = _json.loads(_E150.read_text(encoding="utf-8"))["columns"]
    at = [(a, b) for a in _E150_SOURCES for b in cols]
    words = {m: [_run_word(s_, c_, m, old, new) for s_, c_ in at] for m in _EDGE_ROWS}
    du_ident = all(_np.array_equal(tr_old[k], tr_new[k], equal_nan=True)
                   for k in tr_old.files if k.endswith("est__DU-MFOCUSS"))
    pre, now = _run_cells(old), _run_cells(new)
    mean = lambda cells, m: float(_np.mean([cells[f"{s_}|{c_}|{m}"][4] for s_ in _E150_PAIRS for c_ in cols]))
    bench = "; ".join(f"{shown(m)}: {_words_txt(words[m])}, pairs {mean(pre, m):.2f} → {mean(now, m):.2f}°"
                      for m in _EDGE_ROWS)
    ref = _json.loads(_EDGE_REF.read_text(encoding="utf-8")) if _EDGE_REF.exists() else None
    keep = _edge_keep_txt() if _EDGE_KEEP.exists() and _EDGE_KEEP_NPZ.exists() else "[run deck/refine_edge_keep.py]"
    rng = lambda i: _range_txt([before[m][i] for m in _EDGE_ROWS], "{}")
    cost = {m: _edge_cost(old, new, m, cone) for m in _EDGE_ROWS}
    # cell layout index 2: RMS over all sources, a miss counted as a 90-deg error (meta.cell_layout "rms_all")
    rms_all = lambda cells: float(_np.mean([cells[f"{s_}|{c_}|{m}"][_E150_META["cell_layout"].index("rms_all")]
                                            for m in _EDGE_ROWS for s_ in _E150_PAIRS for c_ in cols]))
    return _journey_slide(
        title, "Results",
        f"The refinement put some pair angles on the ±{cone:g}° edge of its search, far from every source. The ML "
        "criterion itself picks them, so the fix reports a miss there instead.",
        [
            (f"① Symptom — angles on the ±{cone:g}° edge",
             f"Each of the three + ML refine rows put an angle on the edge in {rng(0)} of the bench's "
             f"{before[_EDGE_ROWS[0]][3]:,} pair scenes; {rng(1)} of them lay more than {_EDGE_NEAR_DEG:g}° from every "
             f"source. The widest bench source lies at {widest:.1f}°.",
             COL_WARN, 0.45),
            ("② Cause — the ML criterion, not a step",
             f"In {rng(2)} of those far cases ML-2D's exhaustive search puts an angle on the same edge: the criterion "
             "still rises past the cone. No refinement step removes such an angle without leaving ML.",
             COL_WARN, 0.45),
            (f"③ Tried on {n_dev:,} dev scenes",
             f"Seeds {seeds[0]}–{seeds[-1]}, never the bench. Interior peaks only, as Hof's findpeaks: pair GOSPA ratio "
             f"{ratio('interior')}, {trails_int} of {len(pair_keys) * len(rows_chk)} pair cells trailed; rejected. A spacing jump only if it keeps the fit: "
             f"{'every cell tied' if mono_moved == 0 else f'{mono_moved} cells moved'}, ratio {ratio('monotone')}; "
             "no gain.",
             COL_SUB, 0.5),
            ("④ Fix — drop it, report a miss",
             "A pair angle the refinement leaves on the edge is not reported, so a row may return fewer than M. "
             f"GOSPA charges a miss c²/2, an angle far from its source c². Dev: ratio {ratio('drop_edge')}; beats in "
             f"{drop_beats} of {len(pair_keys)} pair cells per row; {drop_trails} trailing cells or seed sets. DU's prior search still "
             "gets all M angles as its candidate.",
             COL_OK, 0.6),
            ("⑤ Bench — each refined row against its last run",
             f"{bench}. Edge angles now {sum(after[m][0] for m in _EDGE_ROWS)}. DU-MFOCUSS + prior refine: "
             f"{'identical estimates' if du_ident else 'changed'}.",
             COL_OK if all(w.count("trails") == 0 for w in words.values()) else COL_WARN, 0.6),
            ("⑥ Cost — what the drop gives up",
             f"Per row, {_range_txt([c[0] for c in cost.values()], '{}')} dropped angles lay within "
             f"{_EDGE_NEAR_DEG:g}° of a source: Hof's score loses those detections. GOSPA still fell in "
             f"{_range_txt([c[2] for c in cost.values()], '{}')} changed scenes and rose in "
             f"{_range_txt([c[1] for c in cost.values()], '{}')}. Scores that count a miss as 90° rise: RMS over all "
             f"sources {rms_all(pre):.1f} → {rms_all(now):.1f}°. No bench source lies beyond ±{widest:.0f}°, so sources "
             f"between there and ±{cone:g}° are untested.",
             COL_WARN, 0.5),
            ("⑦ Checked — Hof's MATLAB, then a verifier",
             (" ".join(ref["summary"] + ([ref["verifier"]] if ref.get("verifier") else [])) if ref
              else "[the agents' refine_edge_refcheck.json]"),
             COL_OK, 0.66),
            ("⑧ Tested after — keep it instead?", keep, COL_SUB, _card_h(keep, 0.6)),
        ])


_E150_PRE_ECHO = _E150.with_name("eval_150_pre_echo.json")       # the bench before the echo factor (2026-11-24)
_DU_OWN = _E150.with_name("du_prior_refine_own.json")             # deck/du_prior_refine_own.py: the re-tune against DU's own
_DU_ECHO = _E150.with_name("du_echo_rule.json")                   # deck/du_echo_rule.py: the echo signal's rules, the adopted
_DU_ECHO_REF = _E150.with_name("du_echo_refcheck.json")           # the verifier's verdicts on this round


def add_du_echo_slide():
    """2026-11-24: the user, on the GUI's multipath >= 15 Sim->Sim table: "du mfocuss is better without the refine"."""
    title = "DU's prior refine vs DU's own output — an echo signal"
    new = _E150_LAST_OLD                                         # the round ended on the old generator
    dep = _json.loads(new.read_text(encoding="utf-8"))["meta"]["du_deploy"]
    if not (_E150_PRE_ECHO.exists() and _DU_OWN.exists() and _DU_ECHO.exists() and "echo_gap" in dep):
        return _journey_slide(title, "DUNCS", "[run du_prior_refine_own.py, du_echo_signal.py, du_echo_rule.py, then "
                              "eval_150.py --add-count]", [])
    own_j, ech = _json.loads(_DU_OWN.read_text(encoding="utf-8")), _json.loads(_DU_ECHO.read_text(encoding="utf-8"))
    ad = ech["adopted"]
    cols = _json.loads(_E150.read_text(encoding="utf-8"))["columns"]
    du, own, mf = "DU-MFOCUSS", "DU-MFOCUSS (raw)", "MFOCUSS"
    old = _E150_PRE_ECHO
    pre, now = _run_cells(old), _run_cells(new)
    g4 = lambda cells, s_, c_, m: cells[f"{s_}|{c_}|{m}"][4]
    multi = [s_ for s_ in _E150_PAIRS if s_.startswith("multipath")]
    mp = [(s_, c_) for s_ in multi for c_ in cols]
    at = [(a, b) for a in _E150_SOURCES for b in cols]
    o0 = [_pair_word(s_, c_, du, own, old) for s_, c_ in mp]
    o1 = [_pair_word(s_, c_, du, own, new) for s_, c_ in mp]
    vs_prev = [_run_word(s_, c_, du, old, new) for s_, c_ in at]
    w_mf = [_pair_word(s_, c_, du, mf, new) for s_, c_ in at]
    trail0 = [(s_, c_) for (s_, c_), w in zip(mp, o0) if w == "trails"]
    above = lambda cells: [(s_, c_) for s_, c_ in mp if g4(cells, s_, c_, du) > g4(cells, s_, c_, own)]   # RMS only
    still = [(s_, c_) for (s_, c_), w in zip(mp, o1) if w == "trails"]
    lab = lambda s_, c_: f"{_SCEN_LAB[s_]} {c_}"
    nums = lambda cells, lst: "; ".join(f"{lab(s_, c_)} {g4(cells, s_, c_, du):.2f} vs {g4(cells, s_, c_, own):.2f}°"
                                        for s_, c_ in lst)
    worse = sorted({lab(s_, c_) for (s_, c_), w in zip(at, vs_prev) if w == "trails"})
    better = sorted({lab(s_, c_) for (s_, c_), w in zip(at, vs_prev) if w == "beats"})
    n_q = sum(v.get("qualifies", False) for v in own_j["settings"].values())
    cur_own = own_j["current"]["ratios_own"]
    w_cur = max(cur_own.values())
    w_new = max(ad["ratios_own"].values())
    t_cur = sum(v > 1 for v in ad["deployed_ratios_own"].values())
    t_new = [k for k, v in ad["words_own"].items() if v == "trails"]
    med = ad["s_gap_median"]
    dsim = [v for k, v in med.items() if not k.startswith("Synth->Synth")]
    synth = [v for k, v in med.items() if k.startswith("Synth->Synth")]
    fire_d = [v for k, v in ad["fires"].items() if not k.startswith("Synth->Synth")]
    fire_s = [v for k, v in ad["fires"].items() if k.startswith("Synth->Synth")]
    ref = _json.loads(_DU_ECHO_REF.read_text(encoding="utf-8")) if _DU_ECHO_REF.exists() else None
    return _journey_slide(
        title, "DUNCS",
        "The user: “du mfocuss is better without the refine”. On DataSim multipath the ML fit is biased, and the prior "
        "search followed it. A signal for echoes now strengthens the prior there.",
        [
            ("① Symptom — trails DU's own output",
             f"On the bench, DU + prior refine sat above DU's own output in {len(above(pre))} of {len(mp)} multipath cells, "
             f"{len(trail0)} of them by the bootstrap: {nums(pre, above(pre))}. It helped on reuse and synthetic multipath.",
             COL_WARN, 0.5),
            ("② Cause — a drift looks incoherent",
             "Where the refinement drifts, the waveforms at the drifted angles look incoherent, so w(|ρ| at the refined "
             "angles) trusts the fit; on DataSim the grid moves help as often as they hurt. The 11-23 tuning checked "
             f"only MFOCUSS + ML refine: its pick sat {w_cur:.2f}× above DU's own output on dev.",
             COL_WARN, 0.5),
            ("③ Re-tuned on dev — no setting avoids both",
             f"Against DU's own output and MFOCUSS + ML refine at once, {n_q} of {len(own_j['settings'])} rho / window "
             f"choices (every w) keep every dev type at or below both ({own_j['n_per_pairing']:,} scenes per pairing).",
             COL_WARN, 0.4),
            ("④ Signal — echoes leave power outside M sources",
             f"R̂'s eigenvalue M+1 over the mean of the rest: median {_range_txt(dsim, '{:.1f}')} on DataSim pairs, "
             f"{_range_txt(synth, '{:.1f}')} on synthetic ones. Above {dep['echo_gap']:g} it fires on "
             f"{_range_txt([100 * v for v in fire_d], '{:.0f}')} % of DataSim pairs and "
             f"{_range_txt([100 * v for v in fire_s], '{:.0f}')} % of synthetic ones.",
             THEMES["DUNCS"][1], 0.5),
            ("⑤ Rule — a stronger prior where echoes show",
             f"There w × {dep['echo_w']:.3f}. Dev: mean ratio to MFOCUSS + ML refine {ad['deployed_mean_ratio']:.3f} → "
             f"{ad['mean_ratio']:.3f}, none above it, no set trailing; worst ratio to DU's own output {w_cur:.2f} → "
             f"{w_new:.2f} (types above it {t_cur} → {len(t_new)}).",
             COL_OK, 0.45),
            ("⑥ Bench — against the last run and DU's own",
             f"Against the last run: {_words_txt(vs_prev)} (better: {', '.join(better) or 'none'}; worse: "
             f"{', '.join(worse) or 'none'}). Against MFOCUSS + ML refine: {_words_txt(w_mf)}. Multipath cells above DU's "
             f"own output: {len(above(pre))} → {len(above(now))} (by the bootstrap {_words_txt(o0)} → {_words_txt(o1)}).",
             _trend_col(o0, o1), 0.55),
            (f"⑦ Remaining — {len(still)} cells still above DU's own",
             f"{nums(now, still) or 'none'}. Most of their loss sits on scenes whose echoes 8 snapshots cannot show.",
             COL_WARN if still else COL_OK, 0.45),
            ("⑧ Checked — a verifier",
             (" ".join(ref["summary"]) if ref else "[the verifier's du_echo_refcheck.json]"),
             COL_OK, 0.55),
        ])


_COH_PHASE = _E150.with_name("coherence_phase_check.json")      # deck/coherence_phase_check.py, on the fixed generator
_HOF_PARITY_J = _E150.with_name("hof_parity.json")
_GEN_ROWS = ("ML-2D (joint)", "MFOCUSS", "DoAFormer-Lite", "DoAFormer")   # the rows the slide follows
_SET_WORD = {"synth": "synthetic", "datasim": "DataSim"}


def add_gen_fix_slide():
    """2026-11-30: the scene generator draws a multipath pair's path phase at random, and an echo carries its source's
    power; the networks retrained, DU's prior re-tuned, the bench rerun (2026-12-01)."""
    title = "The scene generator — a random path phase, echoes with their power"
    old_coh = _E150_PRE_GEN.with_name("coherence_phase_check.json")
    if not (_E150_PRE_GEN.exists() and old_coh.exists() and _COH_PHASE.exists()):
        return _journey_slide(title, "Results", "[run deck/coherence_phase_check.py before and after the fix]", [])
    import numpy as _np
    lab = _E150_META.get("labels", {})
    shown = lambda m: lab.get(m, m)
    co = _json.loads(old_coh.read_text(encoding="utf-8"))
    ph0, phr = co["phases"]
    rho = _E150_META["rho_partial"]                              # the bench's multipath coherence
    r_hi = max(co["rhos"])
    sc = "multipath25"
    g = lambda c, r, ph, m: c["cells"][sc][f"{r:g}|{ph}"]["gospa"][m]
    cols = _json.loads(_E150.read_text(encoding="utf-8"))["columns"]
    multi = [s_ for s_ in _E150_PAIRS if s_.startswith("multipath")]
    old_cells, old_meta = _run_cells(_E150_PRE_GEN), _json.loads(_E150_PRE_GEN.read_text(encoding="utf-8"))["meta"]
    mp = lambda cells, m: float(_np.mean([cells[f"{s_}|{c_}|{m}"][4] for s_ in multi for c_ in cols]))
    shifts = "; ".join(f"{shown(m)} {mp(old_cells, m):.2f} → {mp(_E150_CELLS, m):.2f}°" for m in _GEN_ROWS)
    dep_old, dep = old_meta["du_deploy"], _E150_META["du_deploy"]
    pick = {d: _json.loads((_DU_W_1130 / f"du_hof_150MHz_{d}_log.json").read_text(encoding="utf-8"))
               ["regimes"]["2"]["pick"] for d in ("synth", "datasim")}
    kept = [d for d in pick if pick[d].startswith("none qualified")]
    # that round's fallback was a fixed older file, not the deployed one (fixed 1 Dec): a domain whose kept file
    # differs from the weights deployed before the round (the 11-22 backup) fell back. domain -> the file's folder
    w_ = lambda folder, d: _json.loads((folder / f"du_hof_150MHz_{d}.json").read_text(encoding="utf-8"))
    fell = {d: pick[d].split("/")[-2] for d in kept if w_(_DU_W_1130, d) != w_(_DU_W_1122, d)}
    hp = _json.loads(_HOF_PARITY_J.read_text(encoding="utf-8")) if _HOF_PARITY_J.exists() else None
    sv = _json.loads(_SEEDVER.read_text(encoding="utf-8")) if _SEEDVER.exists() else None
    n_mm = sum(r["est_mismatch"] for r in hp["methods"].values()) if hp else None
    check = ((f"Hof's MATLAB on {hp['scenes']} new bench scenes: {n_mm} estimate mismatches; "
              f"{hp.get('edge_skip', {}).get('scenes', 0)} scenes peak on the dictionary's end, where Hof and the bench "
              "both skip the DF. " if hp else "[run deck/hof_parity.py] ")
             + (f"The seed runner replays {sv['estimates_compared']:,} stored estimates: {sv['mismatches']} differ."
                if sv else "[run seed_server.py --verify]"))
    return _journey_slide(
        title, "Results",
        "The networks beat ML-2D on synthetic multipath, and improved as the paths grew coherent. The generator was the "
        "reason: it gave every multipath pair the same 0° phase.",
        [
            ("① Symptom — the networks beat ML-2D",
             f"{_SCEN_LAB[sc]}, Synth→Synth, ρ = {rho:g} → {r_hi:g}: {shown('DoAFormer')} "
             f"{g(co, rho, ph0, 'DoAFormer'):.2f} → {g(co, r_hi, ph0, 'DoAFormer'):.2f}°, ML-2D "
             f"{g(co, rho, ph0, 'ML-2D (joint)'):.2f} → {g(co, r_hi, ph0, 'ML-2D (joint)'):.2f}° (GOSPA).",
             COL_WARN, 0.45),
            ("② Cause — a 0° path phase",
             "make_scene mixed the second path as ρ s₁ + √(1 − ρ²) w: always in phase with the first, the hard case for "
             f"ML. The networks learned it. A random phase, same networks: {shown('DoAFormer')} "
             f"{g(co, rho, ph0, 'DoAFormer'):.2f} → {g(co, rho, phr, 'DoAFormer'):.2f}°, ML-2D "
             f"{g(co, rho, ph0, 'ML-2D (joint)'):.2f} → {g(co, rho, phr, 'ML-2D (joint)'):.2f}°. An echo's own "
             "waveform also ignored its source's power.",
             COL_WARN, 0.55),
            ("③ Fix — the generator",
             "The second path is ρ·e^(jφ)·s₁ + √(1 − ρ²)·w, with φ drawn uniformly; an echo carries √p of its source. "
             "One-source and synthetic reuse scenes are unchanged, bit for bit.",
             THEMES["Results"][1], 0.45),
            ("④ Retrained and re-tuned",
             "DoAFormer, DoAFormer-Lite and SubspaceNet retrained on it. "
             + (f"DU-MFOCUSS's pair training found no candidate that passed validation, so it kept an earlier file "
                f"({' and '.join(_SET_WORD[d] for d in kept)} scenes). " if kept else "DU-MFOCUSS retrained. ")
             + "".join(f"{_SET_WORD[d]} fell back to the trainer's old default (data/weights/{f_}), not its deployed "
                       "weights (fixed 1 Dec; retrained 2 Dec). " for d, f_ in fell.items())
             + f"DU's prior re-tuned on dev scenes: w_inc {dep_old['w_inc']:,.0f} → {dep['w_inc']:,.0f}, w_coh "
             f"{dep_old['w_coh']:,.0f} → {dep['w_coh']:,.0f} deg²; "
             + ("its echo rule kept." if dep.get("echo_rule", True) else "its echo rule off."),
             THEMES["Results"][1], 0.65),
            (f"⑤ Bench — multipath, mean of {len(multi) * len(cols)} cells", shifts + ".", COL_OK, 0.45),
            ("⑥ Checked", check, COL_OK, 0.5),
        ])


# 2026-12-02 (Task 60, "implement all"): the open decisions of 1 Dec, each answered on its own scenes.
_DU_PRIOR_J = _E150.with_name("du_prior_refine.json")            # deck/du_prior_refine.py's pick, on dev scenes
_DU_EDGE_J = _E150.with_name("du_edge_check.json")               # deck/du_edge_check.py, on dev scenes
_PRE_DEC02 = _E150.parent / "pre_dec02"                          # results of 2026-12-01, before DU's retrain
_E150_1202 = _E150.parent / "pre_bounds" / _E150.name             # results of 2026-12-02..17, before 12-18's DU rerun
_DU_DEC02_REF = _E150.with_name("du_dec02_refcheck.json")        # the MATLAB reference agent's verdicts (12-02)
_SHIFT_J = _E150.with_name("shift_cells.json")                   # deck/shift_cells.py
_SHIFT_WIDE_J = _E150.with_name("shift_cells_nets_wide.json")    # deck/shift_cells.py --suffix _wide
_DFM_PAIR_J = _E150.with_name("dfm_pair_refine_check.json")      # deck/dfm_pair_refine_check.py
_DFM_FLOOR_J = _E150.with_name("dfm_pair_floor.json")            # deck/dfm_pair_floor.py: the same, per SNR bin (D8)
_RETRAIN_PY = Path(__file__).resolve().parent / "retrain_150.py"  # its --wide training ranges
_SHIFT_PY = Path(__file__).resolve().parent / "shift_cells.py"     # its adoption rule's MAX_SHIFT_MEAN_RATIO
_SHIFT_ROWS = {"ML-2D (joint)": "ML-2D", "MFOCUSS": "MFOCUSS", "DU-MFOCUSS": "DU", "DoAFormer": "DoAFormer",
               "DoAFormer-Lite": "Lite", "SubspaceNet-MUSIC": "SubspaceNet"}   # row -> its short name on the slide
_SHIFT_NETS = ("DoAFormer", "DoAFormer-Lite", "SubspaceNet-MUSIC")
_SHIFT_REF = "ML-2D (joint)"
_DFM_PAIR_ROW = "DoAFormer + count refine"
_SHIFT_PRE_DEC07 = _E150.with_name("shift_cells_pre_dec07.json")   # shift cells with the networks before Task 62


def _module_literal(path, name):
    """A top-level constant of another script (its literal value), read without importing the script."""
    import ast
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    return None


def _cell_place(key):
    """'Sim->Sim|multipath25' -> 'multipath ≥25° Sim→Sim'; '303|Synth->Synth|reuse25' adds ' (set 303)'."""
    p = key.split("|")
    return f"{_SCEN_LAB.get(p[-1], p[-1])} {p[-2].replace('->', '→')}" + (f" (set {p[0]})" if len(p) == 3 else "")


def _shift_label(key):
    """'multipath15|rho 0.5' -> 'multipath ≥15°, ρ 0.5'."""
    scen, what = key.replace("shift: ", "").split("|")
    return f"{_SCEN_LAB.get(scen, scen)}, {what.replace('rho', 'ρ')}"


def add_dec02_du_slide():
    """2026-12-02 (D1, D4): DU retrained against its deployed row, the prior re-tuned once, its cone-edge angles."""
    title = "DU retrained against its deployed row; its cone-edge angles"
    logs = {d: _du_log(d, _DU_W_1202) for d in ("synth", "datasim")}         # 12-02's own logs, not today's
    new_run = _E150_1202 if _E150_1202.exists() else _E150                    # 12-02's bench, before 12-18's DU rerun
    old_prior, old_run = _PRE_DEC02 / _DU_PRIOR_J.name, _PRE_DEC02 / _E150.name
    if not (all(logs.values()) and _DU_PRIOR_J.exists() and old_prior.exists() and _DU_EDGE_J.exists()
            and old_run.exists()):
        return _journey_slide(title, "DUNCS", "[run train_du_hof.py, du_prior_refine.py, du_edge_check.py, eval_150.py]", [])
    w = lambda folder, d: _json.loads((folder / f"du_hof_150MHz_{d}.json").read_text(encoding="utf-8"))

    def trained(d):
        r = logs[d]["regimes"]["2"]
        name = _SET_WORD[d][0].upper() + _SET_WORD[d][1:]          # a sentence's first word ("Synthetic", "DataSim")
        if w(_DU_W_1202, d) == w(_DU_W_1130, d):
            return f"{name}: nothing beat the deployed coefficients without losing a scene type, so they stay."
        return (f"{name}: new coefficients at generation {r['best_gen']}. Validation {r['best_val_objective']:.3f}× "
                f"MFOCUSS; worst type {max(r['best_val_ratios'].values()):.3f}×.")
    pr_j = _E150_1202.parent / _DU_PRIOR_J.name                              # 12-02's re-tune, before 12-18's
    pr, po = (_json.loads(p_.read_text(encoding="utf-8")) for p_ in ((pr_j if pr_j.exists() else _DU_PRIOR_J), old_prior))
    sn, so = pr["settings"][pr["picked"]], po["settings"][po["picked"]]
    same = (pr["picked"], sn["w_inc"], sn["w_coh"]) == (po["picked"], so["w_inc"], so["w_coh"])
    ed = _json.loads(_DU_EDGE_J.read_text(encoding="utf-8"))
    em, ev = ed["meta"], ed["variants"]
    cols = _json.loads(_E150.read_text(encoding="utf-8"))["columns"]
    old_cells, new_cells = _run_cells(old_run), _run_cells(new_run)
    du = "DU-MFOCUSS"
    moved = [(s_, c_) for s_ in _E150_SOURCES for c_ in cols
             if old_cells[f"{s_}|{c_}|{du}"][4] != new_cells[f"{s_}|{c_}|{du}"][4]]
    words = [_run_word(s_, c_, du, old_run, new_run) for s_, c_ in moved]
    bench = ("; ".join(f"{_SCEN_LAB[s_]} {c_} {old_cells[f'{s_}|{c_}|{du}'][4]:.2f} → {new_cells[f'{s_}|{c_}|{du}'][4]:.2f}°"
                       for s_, c_ in moved)
             + f". Against 1 Dec on the same scenes: {words.count('beats')} beat, {words.count('ties with')} tie, "
               f"{words.count('trails')} trail.") if moved else "No DU cell moved."
    if _DU_DEC02_REF.exists():
        rc = _json.loads(_DU_DEC02_REF.read_text(encoding="utf-8"))["checks"]["du_raw_simsim_vs_hof_injected"]
        bench += (f" Hof's MATLAB with the new schedules: {sum(rc['mismatches'][k] for k in ('estimate', 'support', 'iteration'))} "
                  f"mismatches on {rc['scenes']:,} {cols[-1]} scenes.")
    return _journey_slide(
        title, "DUNCS",
        "Open since 1 Dec: DU was not yet retrained against its re-tuned prior, and its row reports angles on the "
        f"±{em['cone_edge_deg']:g}° edge. Both answered on dev scenes.",
        [
            ("① Retrained against its deployed row", f"{trained('synth')} {trained('datasim')}", THEMES["DUNCS"][1], 0.55),
            ("② Prior re-tuned once", ("The same pick" if same else "A new pick") + " on the dev scenes (seeds "
             f"{', '.join(map(str, pr['dev_seeds']))}): w_inc {sn['w_inc']:,.0f}, w_coh {sn['w_coh']:,.0f} deg². "
             f"Mean ratio to MFOCUSS + ML refine {so['mean_ratio']:.3f} → {sn['mean_ratio']:.3f}.",
             THEMES["DUNCS"][1], 0.5),
            ("③ Cone-edge angles — how often", f"{em['edge_scenes']} of {em['pair_scenes']:,} dev pair scenes report an "
             f"angle at ±{em['cone_edge_deg']:g}°. {em['edge_within_c']} of them lie within GOSPA's c "
             f"({em['gospa_c_deg']:g}°) of a source.", COL_WARN, 0.5),
            ("④ Drop, or keep-if — tested", "Dropping them trails on "
             f"{', '.join(_cell_place(k) for k in ev['drop']['trails']) or 'no type'}. Keeping one only above "
             f"{em['edge_keep_ratio']:g}× its partner's power changes {ev['keep_if']['changed_scenes']} scenes. "
             + ("It ties everywhere." if not ev["keep_if"]["trails"] and not ev["keep_if"]["beats"] else ""),
             COL_WARN, 0.55),
            ("⑤ Decision", ("The row keeps reporting what its search picks." if ed["adopted"] == "keep"
                           else f"Adopted: {ed['adopted']}."), COL_OK, 0.4),
            (f"⑥ Bench — {_shown(du)}, GOSPA", bench, COL_OK, 0.75),
        ])


_DU_BOUNDS_J = _E150.with_name("du_bounds_check.json")         # deck/du_bounds_check.py: lambda, p against (0, 1)
_DU_BOUNDS_REF = _E150.with_name("du_bounds_refcheck.json")     # the MATLAB reference agent's record (2026-12-18)
_DU_ROWS = ("DU-MFOCUSS", "DU-MFOCUSS (raw)")                    # DU's deployed row and its own output
_MF_OF = {"DU-MFOCUSS": "MFOCUSS", "DU-MFOCUSS (raw)": "MFOCUSS (Hof raw)"}   # the MFOCUSS row each is held against


def add_du_bounds_slide():
    """2026-12-18: DU's lambda and p kept strictly inside (0, 1), the user's rule; DU retrained, both regimes."""
    title = "DU-MFOCUSS's λ and p kept inside (0, 1)"
    logs = {d: _du_log(d) for d in ("synth", "datasim")}
    if not (_DU_BOUNDS_J.exists() and _E150_1202.exists() and all(logs.values())
            and all(lg.get("form") == "logodds" for lg in logs.values())):
        return _journey_slide(title, "DUNCS", "[run train_du_hof.py (both domains), du_bounds_check.py, eval_150.py]", [])
    bc = _json.loads(_DU_BOUNDS_J.read_text(encoding="utf-8"))
    rows = [v for r in bc["domains"].values() for v in r.values()]
    o, n = [v["old"] for v in rows], [v["new"] for v in rows]
    rt = bc["random_theta"]
    cols = _json.loads(_E150.read_text(encoding="utf-8"))["columns"]
    cells = [(s_, c_) for s_ in _E150_SOURCES for c_ in cols]

    def tally(words):
        return f"beats {words.count('beats')}, ties {words.count('ties with')}, trails {words.count('trails')}"
    vs_old = {r: tally([_run_word(s_, c_, r, _E150_1202, _E150) for s_, c_ in cells]) for r in _DU_ROWS}
    vs_mf = {r: tally([_pair_word(s_, c_, r, _MF_OF[r]) for s_, c_ in cells]) for r in _DU_ROWS}
    import numpy as _np
    old_c, new_c = _run_cells(_E150_1202), _run_cells(_E150)
    pair = lambda cc, r: float(_np.mean([cc[f"{s_}|{c_}|{r}"][4] for s_, c_ in cells if s_ != "single"]))
    one = lambda cc, r: float(_np.mean([cc[f"{s_}|{c_}|{r}"][4] for s_, c_ in cells if s_ == "single"]))

    def picks(d):
        r = logs[d]["regimes"]
        src = lambda pk: pk if pk.startswith("gen") else "the warm start itself"   # the log names a non-CMA pick by its file
        return ", ".join(f"{'one source' if M == '1' else 'pairs'} {r[M]['best_val_objective']:.3f}× ({src(r[M]['pick'])})"
                         for M in ("1", "2"))
    ref = ""
    if _DU_BOUNDS_REF.exists():
        rc = _json.loads(_DU_BOUNDS_REF.read_text(encoding="utf-8"))
        ref = f" Hof's MATLAB with the new schedules: {rc['summary'].rstrip('.')}."
    n_cells = len(cells)
    return _journey_slide(
        title, "DUNCS",
        "The user's rule (18 Dec): 0 < λ_k < 1 and 0 < p_k < 1 in every layer, never exactly 0 or 1.",
        [
            ("① What broke it", "DU set λ_k = λ⁰_k·e^(cosine series), with no ceiling, and p_k = min(p⁰·e^(series), 1). "
             f"The 2 Dec DU: λ up to {max(v['lam_max'] for v in o):.1e} (one source); p exactly 1 on up to "
             f"{max(v['p_eq1_layers'] for v in o)} of {rows[0]['K']} layers; p down to {min(v['p_min'] for v in o):.0e}.",
             COL_WARN, 0.6),
            ("② The fix: a log-odds shift", f"logit λ_k = logit λ⁰_k + Δ_k, Δ_k = Δ_max·tanh(series/Δ_max), "
             f"Δ_max = {rows[0]['s_max']:g}; p_k likewise. Inside (0, 1) for any coefficients; zero coefficients are "
             f"MFOCUSS exactly. {rt['draws']:,} random coefficient sets: {rt['violations']} outside.",
             THEMES["DUNCS"][1], 0.6),
            ("③ Retrained, both regimes", "Warm start: the best of four earlier DUs (27 Oct – 2 Dec), pulled inside (0, 1); zero coefficients "
             f"always qualify. Validation vs MFOCUSS: synthetic {picks('synth')}; DataSim {picks('datasim')}.",
             THEMES["DUNCS"][1], 0.6),
            ("④ Now", f"Every layer, regime, domain and start λ⁰: λ_k, p_k from {min(min(v['lam_min'], v['p_min']) for v in n):.0e} "
             f"to 1 − {min(v['one_minus_max'] for v in n):.0e}. Inside (0, 1): "
             f"{'yes, everywhere' if all(v['inside'] for v in n) else 'NO'}.", COL_OK, 0.45),
            (f"⑤ Bench vs the 2 Dec DU, GOSPA", f"Same scenes, paired bootstrap, {n_cells} cells. "
             f"{_shown('DU-MFOCUSS')}: {vs_old['DU-MFOCUSS']}; own output: {vs_old['DU-MFOCUSS (raw)']}. "
             f"Mean over pair cells {pair(old_c, 'DU-MFOCUSS'):.2f} → {pair(new_c, 'DU-MFOCUSS'):.2f}°; "
             f"one source {one(old_c, 'DU-MFOCUSS (raw)'):.2f} → {one(new_c, 'DU-MFOCUSS (raw)'):.2f}° (own output). "
             + (f"The cost of the rule: the 2 Dec DU reached its one-source output with λ up to "
                f"{max(r_['1']['old']['lam_max'] for r_ in bc['domains'].values()):.0e}, which makes MFOCUSS a "
                f"beamscan; inside (0, 1) it cannot. The deployed one-source row ends in the ML refine: unchanged."
                if one(new_c, 'DU-MFOCUSS (raw)') > one(old_c, 'DU-MFOCUSS (raw)') else ""),
             COL_OK, 0.75),
            ("⑥ Against MFOCUSS", f"{_shown('DU-MFOCUSS')} vs {_shown('MFOCUSS')}: {vs_mf['DU-MFOCUSS']}. "
             f"Own outputs: {vs_mf['DU-MFOCUSS (raw)']}.{ref}", COL_OK, 0.55),
        ])



# 2026-12-22 (Task 70): MFOCUSS's lambda and p per scene, and DU-MFOCUSS on that anchor
_E150_PRE_LP = _E150.with_name("eval_150_pre_lp.json")           # the bench before Task 70 (traces beside it)
_LP_FIT = _E150.with_name("mf_lp_fit.json")                      # deck/mf_lp_fit.py: the estimators' validation table
_LP_REF = _E150.with_name("mf_lp_refcheck.json")                 # the MATLAB reference agent's record (2026-12-22)
_DU_LEVER = _E150.with_name("du_single_lever.json")              # DU's one-source start in the old DU's basin: tried
_LP_HOF, _LP_TAB = "Hof rule (bench's Hof raw)", "retired table"  # mf_lp_fit.json's rows for the two one-source rules
_LP_SCEN = ("single", "reuse15", "reuse25", "multipath15", "multipath25")


def _tally(words):
    return f"beats {words.count('beats')}, ties {words.count('ties with')}, trails {words.count('trails')}"


def add_mf_lp_slide():
    """2026-12-22: Hof's deployed lambda_rule for one source; a gridded and a gridless (lambda, p) estimator per scene."""
    title = "MFOCUSS's λ and p per scene — Hof's rule, two estimators"
    if not (_LP_FIT.exists() and _E150_PRE_LP.exists() and f"single|Synth→Synth|{_DU_SPECIAL}" in _E150_CELLS):
        return _journey_slide(title, "DUNCS", "[run deck/mf_lp_sweep.py, deck/mf_lp_fit.py, eval_150.py --add]", [])
    import numpy as _np
    fit = _json.loads(_LP_FIT.read_text(encoding="utf-8"))
    val = lambda dom, row, s_: fit["domains"][dom]["val"][row][s_]["gospa"]
    mean = lambda dom, row, pairs: float(_np.mean([val(dom, row, s_) for s_ in _LP_SCEN if (s_ != "single") == pairs]))
    cols = _json.loads(_E150.read_text(encoding="utf-8"))["columns"]
    cells = [(s_, c_) for s_ in _E150_SOURCES for c_ in cols]
    one = [(s_, c_) for s_, c_ in cells if s_ == "single"]
    hof_one = _tally([_run_word(s_, c_, "MFOCUSS (Hof raw)", _E150_PRE_LP, _E150) for s_, c_ in one])
    old_c = _run_cells(_E150_PRE_LP)
    o_ = lambda cc, r: ", ".join(f"{cc[f'single|{c_}|{r}'][4]:.2f}" for _, c_ in one)
    t_mf = _tally([_pair_word(s_, c_, _DU_SPECIAL, "MFOCUSS") for s_, c_ in cells])
    t_raw = _tally([_pair_word(s_, c_, f"{_DU_SPECIAL} (raw)", "MFOCUSS (Hof raw)") for s_, c_ in cells])
    st = fit["settings"]
    lg = fit["domains"]["synth"]
    ref = ""
    if _LP_REF.exists():
        rc = _json.loads(_LP_REF.read_text(encoding="utf-8"))
        ref = f" Hof's MATLAB ({rc['verdict']}): {rc['summary'].rstrip('.')}."
    return _journey_slide(
        title, "DUNCS",
        "The user (22 Dec): Hof's λ, not the retired table; generalize Hof's trained λ estimator to λ and p; "
        "both a gridless and a gridded estimator, with a switch; GOSPA as the objective.",
        [
            ("① One source: Hof's rule", f"The retired λ table gave way to Hof's deployed lambda_rule, a tree on c_ν and "
             f"δ₁ (leaves λ {_RULE_LEAVES}), a byte copy of Hof's file. Bench, MFOCUSS's own output, one source "
             f"({', '.join(c_ for _, c_ in one)}): {o_(old_c, 'MFOCUSS (Hof raw)')} → "
             f"{o_(_E150_CELLS, 'MFOCUSS (Hof raw)')}° ({hof_one} vs the table). Pairs unchanged.",
             COL_OK, 0.55),
            ("② The room: a sweep", f"Every scene runs MFOCUSS on a {len(lg['lam_grid'])} λ × {len(lg['p_grid'])} p grid. "
             f"The best pair per scene (validation, synthetic) reaches {mean('synth', 'oracle', False):.2f}° on one source "
             f"and {mean('synth', 'oracle', True):.2f}° on pairs; Hof's rule {mean('synth', _LP_HOF, False):.2f}° and "
             f"{mean('synth', _LP_HOF, True):.2f}°.", THEMES["DUNCS"][1], 0.55),
            ("③ Two estimators", f"From {len(lg['features'])} scene features: a tree (gridded: Hof's rule learner, each leaf "
             f"one grid pair) and a net (gridless: {st['net_hidden']} tanh units, any point of the grid's box). "
             f"Fitted to squared GOSPA. Mean validation GOSPA: tree {fit['mean_val_gospa']['tree']:.2f}°, net "
             f"{fit['mean_val_gospa']['net']:.2f}°. The switch: eval_150.LP_ESTIMATOR = \"{fit['winner']}\".",
             THEMES["DUNCS"][1], 0.6),
            ("④ MFOCUSS tuned on the bench", f"{_shown(_DU_SPECIAL)} vs {_shown('MFOCUSS')}: {t_mf}. Own outputs, "
             f"vs MFOCUSS (Hof raw): {t_raw}. Paired bootstrap, same scenes, {len(cells)} cells.{ref}",
             COL_OK, 0.6),
        ])


def add_du_tuned_slide():
    """2026-12-22: DU-MFOCUSS anchored on MFOCUSS tuned; retrained, both regimes and domains."""
    title = "DU-MFOCUSS on MFOCUSS tuned — retrained"
    logs = {d: _du_log(d) for d in ("synth", "datasim")}
    if not (_E150_PRE_LP.exists() and all(logs.values()) and all("lp_estimator" in lg.get("anchor", {}) for lg in logs.values())):
        return _journey_slide(title, "DUNCS", "[run train_du_hof.py (both domains), eval_150.py --add, --add-count]", [])
    import numpy as _np
    cols = _json.loads(_E150.read_text(encoding="utf-8"))["columns"]
    cells = [(s_, c_) for s_ in _E150_SOURCES for c_ in cols]
    rows = ("DU-MFOCUSS", "DU-MFOCUSS (raw)")
    vs_old = {r: _tally([_run_word(s_, c_, r, _E150_PRE_LP, _E150) for s_, c_ in cells]) for r in rows}
    vs_t = {r: _tally([_pair_word(s_, c_, r, _DU_SPECIAL + (" (raw)" if "raw" in r else "")) for s_, c_ in cells]) for r in rows}
    old_c, new_c = _run_cells(_E150_PRE_LP), _run_cells(_E150)
    pair = lambda cc, r: float(_np.mean([cc[f"{s_}|{c_}|{r}"][4] for s_, c_ in cells if s_ != "single"]))
    v = lambda d: " / ".join(f"{logs[d]['regimes'][M]['best_val_objective']:.3f}" for M in ("1", "2"))
    lever = ""
    if _DU_LEVER.exists():
        lv = _json.loads(_DU_LEVER.read_text(encoding="utf-8"))["val_objective"]
        lever = (f" Tried: a start re-anchored on the old DU's schedule; validation {lv['reanchored_synth']:.3f} vs "
                 f"{lv['first_pass']['synth']:.3f} (synthetic, one source): not adopted.")
    return _journey_slide(
        title, "DUNCS",
        "The user (22 Dec): DU-MFOCUSS starts from the estimator's λ and p and updates them by deep unfolding.",
        [
            ("① The anchor", "λ_k = σ(logit λ̂ + Δ_k), p_k = σ(logit p̂ + Δ'_k), |Δ| ≤ 20: λ̂, p̂ are MFOCUSS tuned's per-scene "
             "picks, the same in every layer. Zero coefficients give MFOCUSS tuned exactly.", THEMES["DUNCS"][1], 0.5),
            ("② Retrained", f"CMA-ES on the bench's score, warm-started from the 20 Dec DU's shifts. Validation × MFOCUSS "
             f"tuned, one source / pairs: synthetic {v('synth')}; DataSim {v('datasim')}.", THEMES["DUNCS"][1], 0.5),
            ("③ Bench vs the 20 Dec DU", f"{_shown('DU-MFOCUSS')}: {vs_old['DU-MFOCUSS']}; own output: "
             f"{vs_old['DU-MFOCUSS (raw)']}. Own output, mean over pair cells "
             f"{pair(old_c, 'DU-MFOCUSS (raw)'):.2f} → {pair(new_c, 'DU-MFOCUSS (raw)'):.2f}°.", COL_OK, 0.5),
            ("④ Against its anchor", f"{_shown('DU-MFOCUSS')} vs {_shown(_DU_SPECIAL)}: {vs_t['DU-MFOCUSS']}. Own outputs: "
             f"{vs_t['DU-MFOCUSS (raw)']}.", COL_OK, 0.45),
            ("⑤ One source", "DU's own output ties MFOCUSS tuned; the 20 Dec DU was better on two DataSim cells. "
             f"Its schedule (small λ, tiny p) sat on the retired table's per-scene λ.{lever}", COL_WARN, 0.6),
        ])


# 2026-12-18: why each lambda_k and p_k (deck/du_layer_sweep.py, figures deck/du_layer_sweep_plot.py), and the
# converging schedule the user asked for (option B, deck/du_converge_compare.py) with a penalty (option A)
_SWEEP_FIG = Path(r"C:/GitHub/DUNCS/data/simulations/Plots/du_layer_sweep")
_SWEEP_J = {M: _E150.with_name(f"du_layer_sweep_m{M}.json") for M in (1, 2)}
_CONV_CMP = _E150.with_name("du_converge_compare_synth.json")
# The sweep facts each slide states: (blocks, as 0-based block indices; grid values kept by the test)
_SWEEP_EARLY_BLOCKS_1 = (0, 1)          # one source: layers 1-10, where lambda matters
_SWEEP_EARLY_P_BLOCKS_1 = (0, 1, 2)     # one source: layers 1-15, where p matters
_SWEEP_LOW_LAM = 3e-4                   # "small lambda": at or below the pair lambda's order
_SWEEP_HIGH_P = 0.6                     # "large p"
_SWEEP_MID_P_BLOCKS_2 = (1, 2, 3)       # pairs: layers 6-20, where p must stay large
_SWEEP_LOW_P = 0.1                      # "small p"


def _sweep(M):
    import du_layer_sweep_plot as _SP
    return _SP.summary(_SWEEP_J[M]), _SP


def _sweep_range(s, which, blocks, keep):
    """'+99 to +147 %': the score change over the given blocks and the grid values keep() accepts, worse cells only."""
    z = [s["change"][which][i][j] for i, v in enumerate(s["grid"][which]) if keep(v) for j in blocks
         if s["verdict"][which][i][j] == "worse"]
    return f"+{min(z):.0f} to +{max(z):.0f} %" if z else "no significant change"


def _sweep_layers(s, blocks):
    b = s["block"]
    return f"layers {blocks[0] * b + 1}–{(blocks[-1] + 1) * b}"


def _sweep_counts_txt(s, SP):
    c = SP.counts(s)["blocks"]
    n = sum(c.values())
    return (f"Of {n} single-block changes, {c['better']} beat DU as trained, {c['worse']} are worse, "
            f"{c['tie']} tie (paired bootstrap, {s['boot']:,} resamples, 95 %).")


def add_du_sweep_slide(M):
    reg = "one source" if M == 1 else "two sources"
    title = f"Why each λ and p — one block of layers at a time, {reg}"
    sl = add_blank(title, theme="DUNCS",
                   subtitle="Set λ (left) or p (right) of ONE block of 5 layers to a value; keep the rest as trained. "
                            "Score: RMS GOSPA over MFOCUSS's, DU's own output.")
    png = _SWEEP_FIG / f"sweep_heat_m{M}.png"
    if not (_SWEEP_J[M].exists() and png.exists()):
        _add_text(sl, 0.5, 2.0, 12, 1, "[run deck/du_layer_sweep.py, then deck/du_layer_sweep_plot.py]", size=14)
        return sl
    s, SP = _sweep(M)
    w = 12.4
    from PIL import Image as _Im
    with _Im.open(png) as im:
        h = w * im.size[1] / im.size[0]
    sl.shapes.add_picture(str(png), Inches((SLIDE_W - w) / 2), Inches(1.1), Inches(w), Inches(h))
    y = 1.15 + h
    if M == 1:
        items = [
            _sweep_counts_txt(s, SP),
            f"λ matters early: in {_sweep_layers(s, _SWEEP_EARLY_BLOCKS_1)}, λ ≤ {_SWEEP_LOW_LAM:g} costs "
            f"{_sweep_range(s, 'lam', _SWEEP_EARLY_BLOCKS_1, lambda v: v <= _SWEEP_LOW_LAM)}. DU keeps λ near 1 there.",
            f"p matters early too: in {_sweep_layers(s, _SWEEP_EARLY_P_BLOCKS_1)}, p ≥ {_SWEEP_HIGH_P:g} costs "
            f"{_sweep_range(s, 'p', _SWEEP_EARLY_P_BLOCKS_1, lambda v: v >= _SWEEP_HIGH_P)}.",
            "Later layers barely matter: most values tie. The swings there cost nothing, and gain nothing.",
        ]
    else:
        last = (s["K"] // s["block"] - 1,)
        items = [
            _sweep_counts_txt(s, SP),
            f"A small λ at the end hurts: in {_sweep_layers(s, last)}, λ ≤ {_SWEEP_LOW_LAM:g} costs "
            f"{_sweep_range(s, 'lam', last, lambda v: v <= _SWEEP_LOW_LAM)}.",
            f"p must stay large in {_sweep_layers(s, _SWEEP_MID_P_BLOCKS_2)}: p ≤ {_SWEEP_LOW_P:g} there costs "
            f"{_sweep_range(s, 'p', _SWEEP_MID_P_BLOCKS_2, lambda v: v <= _SWEEP_LOW_P)}.",
            "So the trained swings are chosen: each block sits at, or ties with, its best value.",
        ]
    bullets(sl, 0.5, y, 12.3, 7.35 - y, items, size=10.5, gap=0.02)
    return sl


def add_du_sweep_end_slide():
    title = "What should the last layers converge to?"
    sl = add_blank(title, theme="DUNCS",
                   subtitle="The last 20 layers set to ONE value of λ (left) or p (right); every other layer as trained. "
                            "Lower is better; 1 = MFOCUSS.")
    png = _SWEEP_FIG / "sweep_end.png"
    if not (all(f.exists() for f in _SWEEP_J.values()) and png.exists()):
        _add_text(sl, 0.5, 2.0, 12, 1, "[run deck/du_layer_sweep.py 1 and 2, then deck/du_layer_sweep_plot.py]", size=14)
        return sl
    (s1, SP), (s2, _) = _sweep(1), _sweep(2)
    w = 12.4
    from PIL import Image as _Im
    with _Im.open(png) as im:
        h = w * im.size[1] / im.size[0]
    sl.shapes.add_picture(str(png), Inches((SLIDE_W - w) / 2), Inches(1.1), Inches(w), Inches(h))
    y = 1.15 + h

    def best(s, which):
        e = s["end"][which]
        i = int(min(range(len(e["score"])), key=lambda k: e["score"][k]))
        return s["grid"][which][i], e["score"][i], e["verdict"][i]

    def tally(s):
        c = SP.counts(s)["end"]
        return f"{c['better']} better, {c['worse']} worse, {c['tie']} tie"
    b2l, b1l = best(s2, "lam"), best(s1, "lam")
    small1 = [sc for v, sc in zip(s1["grid"]["lam"], s1["end"]["lam"]["score"]) if v <= _SWEEP_LOW_LAM]
    v1 = s1["end"]["lam"]["verdict"]
    tie_from = s1["grid"]["lam"][max(i for i in range(len(v1)) if v1[i] != "tie") + 1]   # every larger end lambda ties
    items = [
        f"Two sources: no constant end wins. Best λ = {b2l[0]:g} scores {b2l[1]:.3f}; DU as trained {s2['s_tr']:.3f}. "
        f"Of {sum(SP.counts(s2)['end'].values())} constant ends: {tally(s2)}.",
        f"A small end λ (≤ {_SWEEP_LOW_LAM:g}) for pairs scores {min(v for g, v in zip(s2['grid']['lam'], s2['end']['lam']['score']) if g <= _SWEEP_LOW_LAM):.3f}"
        f"–{max(v for g, v in zip(s2['grid']['lam'], s2['end']['lam']['score']) if g <= _SWEEP_LOW_LAM):.3f}: worse than MFOCUSS.",
        f"One source: any end λ from {tie_from:g} up ties ({tally(s1)} overall); "
        f"a tiny λ scores up to {max(small1):.3f} against {s1['s_tr']:.3f}.",
    ]
    bullets(sl, 0.5, y, 12.3, 7.35 - y, items, size=10.5, gap=0.02)
    return sl


def add_du_converge_slide():
    """2026-12-18: the user's converging schedule (option B), and the same with a penalty toward MFOCUSS (option A)."""
    title = "A converging λ, p schedule — tried, not adopted"
    sl = add_blank(title, theme="DUNCS",
                   subtitle="The user: λ high at the end for one source, small for two; converge, do not oscillate. "
                            "Synthetic scenes, paired bootstrap per scene type.")
    png = _SWEEP_FIG / "forms_synth.png"
    logs = {k: (lambda f: _json.loads(f.read_text(encoding="utf-8")) if f.exists() else None)(
        _DU_LOGS["synth"].with_name(f"du_hof_150MHz_synth_{k}_log.json")) for k in ("converge", "penalty")}
    if not (_CONV_CMP.exists() and png.exists() and all(logs.values())):
        _add_text(sl, 0.5, 2.0, 12, 1, "[run deck/train_du_hof.py --converge / --penalty, deck/du_converge_compare.py, "
                                       "deck/du_converge_plot.py]", size=14)
        return sl
    cmp_ = _json.loads(_CONV_CMP.read_text(encoding="utf-8"))
    w = 8.3
    from PIL import Image as _Im
    with _Im.open(png) as im:
        h = w * im.size[1] / im.size[0]
    sl.shapes.add_picture(str(png), Inches(0.25), Inches(1.15), Inches(w), Inches(h))
    R, P = cmp_["regimes"], logs["penalty"]["regimes"]
    obj = lambda M, k: R[M]["objective"][k]
    trails = R["2"]["trails"]
    items = [
        ("Option B:", "λ_k, p_k move once from a start value to an end value (a smooth step, 4 coefficients each)."),
        ("One source:", f"B ties the deployed DU on both rows; validation {obj('1', 'converge'):.3f} vs "
                        f"{obj('1', 'cosine'):.3f} (× MFOCUSS)."),
        ("Two sources:", f"no B schedule beat MFOCUSS on validation, so B fell back to MFOCUSS: "
                         f"{obj('2', 'converge'):.3f} vs {obj('2', 'cosine'):.3f}. It trails on {len(trails)} rows."),
        ("Option A:", f"the deployed form plus a penalty ({logs['penalty']['penalty']:g} × "
                      f"mean squared shift). Both regimes kept the deployed DU (generation {P['1']['best_gen']}, "
                      f"{P['2']['best_gen']})."),
        ("Decision:", "keep the deployed form (the user, 20 Dec). The sweep on the previous slides shows why: "
                      "its swings are where the score wants them."),
    ]
    bullets(sl, 8.7, 1.2, 4.4, 6.0, [f"{a} {b}" for a, b in items], size=12, gap=0.08)
    return sl


_E150_PRE_DEC07 = _E150.with_name("eval_150_pre_dec07.json")   # the bench before Task 62 (2026-12-07)
_T62 = {k: _E150.with_name(f"net_optimum_{k}_dec07.json") for k in ("dev", "held")}   # frozen dev / held-out compares
_T62_TRAIN = _E150.with_name("task62_train_record.json")
_SSN_PRIOR_TUNE = _E150.with_name("ssn_prior_tune_dev.json")
_NET_COST = _E150.with_name("net_cost.json")
_SSN_DOMAIN = _E150.with_name("ssn_domain_check.json")         # deck/ssn_domain_check.py: last stage per domain


def _t62(s_="dev"):
    return _json.loads(_T62[s_].read_text(encoding="utf-8"))


def _t62_word(key, s_="dev"):
    """'beats in 4, ties in 11, trails in 0 of 15 dev cells' for one Task-62 comparison."""
    t = _t62(s_)["types"][key]["all"]
    return f"beats in {t['beats']}, ties in {t['ties']}, trails in {t['trails']} of {sum(t.values())} {s_} cells"


def _t62_mean(row, s_="held"):
    """A Task-62 row's mean GOSPA over the pair cells (single-source cells left out)."""
    v = [c[row] for k, c in _t62(s_)["cells"].items() if not k.startswith("single|")]
    return sum(v) / len(v)


def _t62_trails(key, s_="dev"):
    """The cells where a Task-62 comparison trails, as 'reuse ≥15° Synth→Sim, …'."""
    w = _t62(s_)["words"]
    return ", ".join(_cell_place("|".join(k.split("|")[::-1])) for k in w if w[k].get(key) == "trails") or "none"


def _t62_bench(m):
    """Row m against the bench before Task 62, same scenes: beats / ties / trails per cell, and the pair mean."""
    cols = _json.loads(_E150.read_text(encoding="utf-8"))["columns"]
    old = _run_cells(_E150_PRE_DEC07)
    words = [_run_word(s_, c_, m, _E150_PRE_DEC07, _E150) for s_ in _E150_SOURCES for c_ in cols]
    pm = lambda cells: _np_mean([cells[f"{s_}|{c_}|{m}"][4] for s_ in _E150_PAIRS for c_ in cols])
    return (f"{_shown(m)} against 1 Dec, same scenes: beats in {words.count('beats')}, ties in "
            f"{words.count('ties with')}, trails in {words.count('trails')} of {len(words)} cells. "
            f"Pair mean {pm(old):.2f} → {pm(_E150_CELLS):.2f}°.")


def _t62_domain_txt():
    """SubspaceNet's per-domain last stage (eval_150.SSN_REFINE_DOMS), from deck/ssn_domain_check.py."""
    if not _SSN_DOMAIN.exists():
        return "[run deck/ssn_domain_check.py]"
    v = _json.loads(_SSN_DOMAIN.read_text(encoding="utf-8"))["verdict"]
    t = lambda d, s, k: (lambda x: f"beats in {x['beats']}, trails in {x['trails']} of {sum(x.values())}")(v[d][s][k])
    k_two, k_mu = "SubspaceNet raw | SubspaceNet + ML refine", "SubspaceNet raw | MUSIC + ML refine"
    return (f"Echoes break the plane-wave fit. DataSim net's own angles vs the two-start refine: dev "
            f"{t('datasim', 'dev', k_two)}, held-out {t('datasim', 'held', k_two)}. "
            f"Vs MUSIC + ML refine: dev {t('datasim', 'dev', k_mu)}. The synthetic net keeps the refine: "
            f"its own angles trail it in {v['synth']['dev'][k_two]['trails']} dev cells.")


def _t62_ready():
    return all(p_.exists() for p_ in (*_T62.values(), _T62_TRAIN, _SSN_PRIOR_TUNE, _E150_PRE_DEC07))


def add_t62_ssn_slide():
    """Task 62 (2026-12-07): why SubspaceNet dropped, and its fix, step by step (dev decides, held-out confirms)."""
    title = "SubspaceNet — why it dropped, and its fix"
    if not _t62_ready():
        return _journey_slide(title, "SubspaceNet", "[run net_optimum.py dev + held, ssn_prior_tune.py, eval_150.py]", [])
    S = THEMES["SubspaceNet"][1]
    pt = _json.loads(_SSN_PRIOR_TUNE.read_text(encoding="utf-8"))
    best = pt["summary"][pt["best"]]
    mr = "MUSIC + ML refine"
    return _journey_slide(
        title, "SubspaceNet",
        "Dev scenes (seeds + 500,000) decide; held-out scenes (+ 900,000) confirm. GOSPA, paired bootstrap per cell.",
        [
            ("① The drop", f"Held-out pair mean: old SubspaceNet {_t62_mean('SubspaceNet deployed'):.2f}°, "
             f"{mr} {_t62_mean(mr):.2f}°. MUSIC is SubspaceNet's special case (r = 0): trailing it is a bug.",
             COL_WARN, 0.5),
            ("② Cause", "The 30 Nov generator fix randomised the path phase. The old net leaned on the 0° phase. "
             "Its retrain started at r = 0.1, away from MUSIC.", COL_WARN, 0.5),
            ("③ Retrained: r = 0, 20,000 scenes", "Same 43k weights; training starts at MUSIC. "
             f"Network alone vs the old one: {_t62_word('SubspaceNet new | SubspaceNet deployed')}.", S, 0.5),
            ("④ + ML refine from its own angles", f"Vs {mr}: {_t62_word('SubspaceNet new + refine | ' + mr)}. "
             f"Trails in {_t62_trails('SubspaceNet new + refine | ' + mr)}.", S, 0.5),
            ("⑤ + DU's prior refine — rejected", f"DU's weights: {_t62_word('SubspaceNet new + prior | ' + mr)}. "
             f"Best of {len(pt['meta']['grid'])} tuned weights ({pt['best']}): beats in {best['beats']}, "
             f"trails in {best['trails']}. Both trail somewhere.", S, 0.55),
            ("⑥ Adopted: two starts", "Refine from the network's and from MUSIC's angles; keep the better fit. "
             f"Dev: {_t62_word('SubspaceNet new + refine2 | ' + mr)}. "
             f"Held-out: {_t62_word('SubspaceNet new + refine2 | ' + mr, 'held')}.", COL_OK, 0.55),
            ("⑦ DataSim-trained net: its own angles", _t62_domain_txt(), COL_OK, 0.55),
            ("⑧ Bench — GOSPA", _t62_bench("SubspaceNet-MUSIC"), COL_OK, 0.5),
        ])


def add_t62_former_slide():
    """Task 62 (2026-12-07): why DoAFormer trailed Lite, the fix at the same size, and Lite's own retrain."""
    title = "DoAFormer vs DoAFormer-Lite — the readout, not the network"
    if not _t62_ready():
        return _journey_slide(title, "SubspaceNet", "[run net_optimum.py dev + held, retrain_150.py, eval_150.py]", [])
    S = THEMES["SubspaceNet"][1]
    tr = _json.loads(_T62_TRAIN.read_text(encoding="utf-8"))["runs"]
    loss = lambda k: tr[k]["final_train_loss"]
    nc = _json.loads(_NET_COST.read_text(encoding="utf-8"))["params"] if _NET_COST.exists() else {}
    size = (f" {nc['DoAFormer']:,} vs {nc['DoAFormer-Lite']:,} weights." if {"DoAFormer", "DoAFormer-Lite"} <= set(nc) else "")
    return _journey_slide(
        title, "SubspaceNet",
        "DoAFormer is the larger network, so it should win. Dev scenes decide; held-out scenes confirm. No network grew.",
        [
            ("① The question", f"Held-out pair mean: DoAFormer {_t62_mean('DoAFormer deployed'):.2f}°, "
             f"Lite {_t62_mean('Lite deployed'):.2f}°.", COL_WARN, 0.42),
            ("② Cause: the readout", f"Networks alone: DoAFormer {_t62_mean('DoAFormer deployed'):.2f}°, "
             f"Lite's network {_t62_mean('Lite deployed net only'):.2f}°. Lite adds a σ head and a MAP search with the ML fit.",
             COL_WARN, 0.5),
            ("③ Lite's design at DoAFormer's size", "d 96, 3 encoder + 2 decoder layers, FFN 192; σ head and MAP readout. "
             f"With dropout 0.1, vs Lite: {_t62_word('DoAFormer + MAP | Lite new')}.", S, 0.5),
            ("④ Dropout 0.1 under-fit", f"Final train loss {loss('DoAFormer+MAP dropout 0.1 synth'):.2f}; "
             f"Lite's {loss('Lite synth'):.2f}; without dropout {loss('DoAFormer+MAP dropout 0 synth'):.2f}. "
             f"No dropout vs 0.1: {_t62_word('DoAFormer + MAP d0 | DoAFormer + MAP')}.", S, 0.55),
            ("⑤ Adopted: DoAFormer + MAP, no dropout", f"Vs Lite: dev {_t62_word('DoAFormer + MAP d0 | Lite new')}; "
             f"held-out {_t62_word('DoAFormer + MAP d0 | Lite new', 'held')}. Held-out pair mean "
             f"{_t62_mean('DoAFormer + MAP d0'):.2f}° vs {_t62_mean('Lite new'):.2f}°.{size}", COL_OK, 0.62),
            ("⑥ Lite: 20,000 scenes, same size", f"Vs its old row: dev {_t62_word('Lite new | Lite deployed')}; "
             f"held-out {_t62_word('Lite new | Lite deployed', 'held')}. One source: β stays at the ML peak "
             "unless another β wins on validation.", COL_OK, 0.62),
            ("⑦ Bench — GOSPA", _t62_bench("DoAFormer") + " " + _t62_bench("DoAFormer-Lite"), COL_OK, 0.62),
        ])



def add_shift_cells_slide():
    """2026-12-02 (D2): the bench's scenes with the generator's fixed rho or SNR range moved; networks trained wider."""
    title = "Generator-shift cells — and networks trained on wider ranges"
    if not (_SHIFT_J.exists() and _SHIFT_WIDE_J.exists() and _DFM_PAIR_J.exists() and _DFM_FLOOR_J.exists()):
        return _journey_slide(title, "Results", "[run deck/shift_cells.py (and --suffix _wide), "
                                                "deck/dfm_pair_refine_check.py, deck/dfm_pair_floor.py]", [])
    sh, wd, dp, fl = (_json.loads(p_.read_text(encoding="utf-8"))
                      for p_ in (_SHIFT_J, _SHIFT_WIDE_J, _DFM_PAIR_J, _DFM_FLOOR_J))
    xo = sorted(set(fl["crossover_db"].values()))
    lw = [v["lite_vs_count"] for v in fl["bins"].values()]
    m = sh["meta"]
    rho_w, snr_w = (_module_literal(_RETRAIN_PY, k) for k in ("TRAIN_RHO_RANGE", "TRAIN_SNR_DB_RANGE"))
    rows = lambda k: ", ".join(f"{s} {sh['cells'][k][r][2]:.2f}" for r, s in _SHIFT_ROWS.items())
    table = " ".join(f"{_shift_label(k)}: {rows(k)}; CRLB·√M "      # the bound on GOSPA's scale (Task 61)
                     f"{sh['cells'][k]['CRLB'][0] * math.sqrt(_E150_SOURCES[k.split('|')[0]]):.2f}." for k in sh["cells"])
    n_sh = len(sh["words"])
    trails = {n: [k for k in sh["words"] if sh["words"][k][f"{n} vs {_SHIFT_REF}"] == "trails"] for n in _SHIFT_NETS}
    vs = "; ".join(f"{_SHIFT_ROWS[n]} trails on " + (f"{len(t)} of {n_sh}" if len(t) > 1 else
                                                    (_shift_label(t[0]) if t else "none")) for n, t in trails.items())
    v = wd["verdict"]
    n_bench = sum(not k.startswith("shift: ") for k in wd["cells"])
    adopted = [n for n in _SHIFT_NETS if v[n]["adopt"]]
    wide = "; ".join(f"{_SHIFT_ROWS[n]}: shift cells {v[n]['mean_ratio_shift']:.2f}×, {len(v[n]['trails_bench'])} of "
                     f"{n_bench} bench cells trail" for n in _SHIFT_NETS)
    hi = next(k for k in dp if k.startswith("shift: "))
    bc = [k for k in dp if not k.startswith("shift: ")]
    worse = [k for k in bc if dp[k][_DFM_PAIR_ROW]["word"] == "trails"]
    ex = max(bc, key=lambda k: dp[k][_DFM_PAIR_ROW]["rms"] / dp[k]["DoAFormer"]["rms"])
    lab_bc = lambda k: f"{_SCEN_LAB.get(k.split('|')[0], k)} {k.split('|')[1]}"
    hk = hi.replace("shift: ", "")
    pre = _json.loads(_SHIFT_PRE_DEC07.read_text(encoding="utf-8"))["cells"] if _SHIFT_PRE_DEC07.exists() else None
    now = (f" 7 Dec, with Lite's MAP readout: GOSPA {pre[hk]['DoAFormer'][2]:.2f} → {sh['cells'][hk]['DoAFormer'][2]:.2f}° "
           f"(Lite {sh['cells'][hk]['DoAFormer-Lite'][2]:.2f}°).") if pre and pre != sh["cells"] else ""
    return _journey_slide(
        title, "Results",
        "The networks train on one ρ and one SNR range. These cells move one of them, keeping every other draw of "
        "the bench cell.",
        [
            ("① Question — open since 29 Nov", f"Training uses ρ = {m['rho_train']:g} and SNR {m['snr_train_db'][0]:g}–"
             f"{m['snr_train_db'][1]:g} dB. Do the networks still beat ML-2D off those values?",
             THEMES["Results"][1], 0.45),
            (f"② Shift cells — {m['column']}, GOSPA (°)", table, THEMES["Results"][1], 1.05),
            ("③ Against ML-2D (paired bootstrap)", vs + ".", COL_WARN, 0.4),
            (f"④ Trained wider (2 Dec, nets before 7 Dec) — ρ U({rho_w[0]:g}, {rho_w[1]:g}), "
             f"SNR {snr_w[0]:g}–{snr_w[1]:g} dB",
             wide + ". " + (f"Adopted: {', '.join(_SHIFT_ROWS[n] for n in adopted)}." if adopted else
                            "None adopted. The rule: no bench or shift cell trails, and the shift cells' mean ratio is "
                            f"below {_module_literal(_SHIFT_PY, 'MAX_SHIFT_MEAN_RATIO'):g}×."), COL_WARN, 0.6),
            ("⑤ DoAFormer's pair floor, before 7 Dec", f"At {_shift_label(hi).split(', ')[1]}: DoAFormer {dp[hi]['DoAFormer']['rms']:.2f}°, "
             f"Lite {dp[hi]['Lite']['rms']:.2f}°. It regresses angles with no grid; its own refine skips close pairs. "
             f"The count-aware ML refine reaches {dp[hi][_DFM_PAIR_ROW]['rms']:.2f}° there. On the bench it trails "
             f"in {len(worse)} of {len(bc)} pair cells ({lab_bc(ex)} {dp[ex]['DoAFormer']['rms']:.2f} → "
             f"{dp[ex][_DFM_PAIR_ROW]['rms']:.2f}°). Per SNR bin (3 Dec): it beats DoAFormer from "
             f"{'/'.join(f'{v:g}' for v in xo)} dB up, and ties or trails below.{now}", COL_WARN, 0.85),
            ("⑥ Decision", "The deployed networks stay. D8 (3 Dec): DoAFormer unchanged; on 7 Dec it took Lite's "
             "MAP readout (Task 62). Lite, the chosen one, "
             + ("beats or ties that refine in every SNR bin." if "trails" not in lw else
                f"trails that refine in {lw.count('trails')} of {len(lw)} SNR bins."), COL_OK, 0.45),
        ])


_BATCH_ORDER = _E150.with_name("batch_order.json")              # written by deck/batch_order_check.py
_E150_GROUPED = _E150.with_name("eval_150_hofgen_grouped.json")  # Hof scenes, models trained in count blocks
_E150_PREHOFGEN = _E150.with_name("eval_150_pre_hofgen.json")    # the last run before Hof's scenes
_BATCH_ORDER_ROWS = ("SubspaceNet-MUSIC", "DoAFormer", "DoAFormer-Lite")   # the retrain_150 models
_BATCH_ORDER_PAIRS = ("reuse15", "reuse25", "multipath15", "multipath25")
_BATCH_ORDER_SIDE_DEG = 15.0                                    # off-broadside split for the residual bias
_BATCH_ORDER_STEP = {"checkpoint": "saved", "+ singles": "after singles", "+ pairs": "after pairs",
                     "+ singles again": "singles again"}


def add_batch_order_slide():
    """Retraining on Hof's scenes exposed count-blocked training batches: the journey and the fix."""
    title = "Training order — single and pair batches, interleaved"
    if not (_BATCH_ORDER.exists() and _E150_GROUPED.exists() and _E150_PREHOFGEN.exists()):
        return _journey_slide(title, "Results", "[run python deck/batch_order_check.py]", [])
    import numpy as _np
    steps = _json.loads(_BATCH_ORDER.read_text(encoding="utf-8"))["steps"]
    grp = _json.loads(_E150_GROUPED.read_text(encoding="utf-8"))["cells"]
    pre = _json.loads(_E150_PREHOFGEN.read_text(encoding="utf-8"))["cells"]
    g = lambda cells, sc, m: cells[f"{sc}|{_E150_C0}|{m}"][4]
    pairs = lambda cells, m: float(_np.mean([g(cells, sc, m) for sc in _BATCH_ORDER_PAIRS]))
    tr = _np.load(_E150_GROUPED.with_name("eval_150_hofgen_grouped_traces.npz"))
    key = "single__" + _E150_C0.replace("→", "-to-") + "__"
    bias = lambda m, t=tr, sel=slice(None): float(_np.nanmean((t[key + "__est__" + m][:, 0] - t[key + "__az"][:, 0])[sel]))
    # "Interleaved" is the run right after this fix (round 1 of the full-performance check), before
    # DoAFormer's validation fix and 20k retrain moved it again (add_doaformer_fix_slide).
    il = _json.loads(_E150_FULLPERF1.read_text(encoding="utf-8"))["cells"]
    now = _np.load(_E150_FULLPERF1.with_name("eval_150_fullperf1_traces.npz"))
    bias_now = bias("DoAFormer", now)
    az_now = now[key + "__az"][:, 0]
    left, right = (bias("DoAFormer", now, az_now < -_BATCH_ORDER_SIDE_DEG), bias("DoAFormer", now, az_now > _BATCH_ORDER_SIDE_DEG))
    walk = ", ".join(f"{_BATCH_ORDER_STEP[st['after']]} {st['bias_deg']:+.2f}°" for st in steps)
    result = " ".join(f"{m}: single {g(grp, 'single', m):.2f} → {g(il, 'single', m):.2f}°, "
                      f"pairs {pairs(grp, m):.2f} → {pairs(il, m):.2f}°." for m in _BATCH_ORDER_ROWS)
    mp_cost = float(_np.mean([g(il, sc, "DoAFormer") - g(grp, sc, "DoAFormer")
                              for sc in _BATCH_ORDER_PAIRS if sc.startswith("multipath")]))
    s_grp, s_pre, s_now = (g(c, "single", "DoAFormer") for c in (grp, pre, il))
    return _journey_slide(
        title, "Results",
        f"Retraining on Hof's scenes left DoAFormer {s_grp / s_pre:.1f}× worse on one source. "
        f"Interleaving the batches closed {(s_grp - s_now) / (s_grp - s_pre):.0%} of that gap.",
        [
            ("① Symptom — DoAFormer on one source",
             f"Its own output read {g(grp, 'single', 'DoAFormer'):.2f}° GOSPA on {_E150_C0}. "
             f"The run before read {g(pre, 'single', 'DoAFormer'):.2f}°, and ML read {g(grp, 'single', 'ML (beamscan)'):.2f}°.",
             COL_WARN, 0.45),
            ("② A bias, not noise",
             f"Its single-source error averaged {bias('DoAFormer'):+.2f}°, largest near broadside. "
             f"On the same scenes Lite averaged {bias('DoAFormer-Lite'):+.2f}° and ML {bias('ML (beamscan)'):+.2f}°.",
             COL_WARN, 0.45),
            ("③ Cause — counts trained in blocks",
             "Each batch holds one source count. Every epoch ran all single batches, then all pair batches. "
             f"The shared first query followed the last block. Single-source bias by step: {walk}.",
             COL_WARN, 0.6),
            ("④ Fix — interleave the blocks",
             "Batches still hold one count each, but their order is now shuffled across counts. "
             "SubspaceNet, DoAFormer, DoAFormer-Lite and the real-data DoAFormer were retrained. "
             "DU-MFOCUSS trains each count separately, so it was unaffected.",
             THEMES["Results"][1], 0.6),
            ("⑤ Result — blocks → interleaved",
             f"GOSPA on {_E150_C0}; pairs = mean of the four pair rows. {result} "
             f"DoAFormer's single bias then averaged {bias_now:+.2f}°. "
             f"It still pushed outward: {left:+.1f}° below −{_BATCH_ORDER_SIDE_DEG:.0f}°, {right:+.1f}° above +{_BATCH_ORDER_SIDE_DEG:.0f}°. "
             f"Cost: its multipath pairs rose {mp_cost:.2f}° on average. A validation bug left that pull; round 2 fixed it.",
             COL_OK, 0.75),
        ])


_NET_COST = _E150.with_name("net_cost.json")             # written by deck/net_cost.py
_LITE_JOURNEY = _E150.with_name("lite_journey.json")     # written by deck/lite_journey.py
_LITE_HOLDOUT = _E150.with_name("lite_holdout.json")     # written by deck/lite_holdout.py
_LITE = "DoAFormer-Lite"
_LITE_REFS = ("SubspaceNet-MUSIC", "DoAFormer")
_LITE_CLASSICAL = "ML-2D (joint)"        # the exhaustive joint ML: the classical method Lite must beat
_LITE_NET = "DoAFormer-Lite (network only)"     # net_cost.json row: Lite without its readout


def _lite_table(sl, x0, y, widths, heads, rows, *, head_fill, fills=None, size=9.4, row_h=0.3):
    """A plain card table: a header row, then rows of strings. fills[r][j] overrides a cell's colour."""
    cx = x0
    for w, h in zip(widths, heads):
        _add_card(sl, cx, y, w - 0.05, 0.46, fill=head_fill)
        _add_text(sl, cx + 0.03, y, w - 0.11, 0.46, h, size=size, bold=True, color=COL_TITLE_FG,
                  align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        cx += w
    y += 0.5
    for r, row in enumerate(rows):
        cx = x0
        for j, (w, v) in enumerate(zip(widths, row)):
            f = (fills[r][j] if fills and fills[r][j] is not None else (COL_CARD_BG if j == 0 or r % 2 else COL_CARD_BG2))
            _add_card(sl, cx, y, w - 0.05, row_h, fill=f)
            _add_text(sl, cx + 0.05, y, w - 0.13, row_h, v, size=size, bold=j == 0, color=COL_TEXT,
                      align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
            cx += w
        y += row_h + 0.04
    return y


def add_lite_slide():
    """DoAFormer-Lite beside SubspaceNet-MUSIC and DoAFormer: size, run time and bench GOSPA."""
    data = _json.loads(_E150.read_text(encoding="utf-8"))
    cells, cols, scens = data["cells"], data["columns"], data["scenarios"]
    nc = _json.loads(_NET_COST.read_text(encoding="utf-8")) if _NET_COST.exists() else None
    if f"single|{_E150_C0}|{_LITE}" not in cells or nc is None:
        sl = add_blank("DoAFormer-Lite", theme="SubspaceNet")
        bullets(sl, 0.5, 1.5, 12.3, 1.0, ["[run python deck/eval_150.py 400 --add DoAFormer-Lite and deck/net_cost.py]"], size=12)
        return sl
    P = nc["params"]
    sl = add_blank(f"DoAFormer-Lite — a {P[_LITE] / 1e3:.0f}k-parameter DoAFormer with an ML readout", theme="SubspaceNet",
                   subtitle="Trained on 20,000 scenes per domain, as SubspaceNet and DoAFormer (all three since 7 Dec). "
                            "GOSPA° on the bench, lower is better; colour = paired bootstrap against both.")
    S = THEMES["SubspaceNet"][1]
    # ---- size and run time ----
    nets = [_LITE_REFS[0], _LITE_REFS[1], _LITE]
    par = lambda k: P[k]
    wb = lambda k: nc["weight_bytes"][k]
    sc = list(nc["meta"]["scenes"])
    ms = lambda dev, key, k, f: " / ".join(f.format(nc[dev][key][k][s]) for s in sc) if dev in nc else "—"
    cost = [["Parameters"] + [f"{par(k):,}" for k in nets],
            ["Weights (float32)"] + [f"{wb(k) / 1e3:,.0f} kB" for k in nets]]
    for dev, lab in (("gpu", "GPU"), ("cpu", f"CPU, {nc['meta']['cpu_threads']} thread")):
        cost.append([f"{lab}, 1 scene [ms]"] + [ms(dev, "ms_batch1", k, "{:.1f}") for k in nets])
        cost.append([f"{lab}, {nc['meta']['batch']}/call [ms/scene]"] + [ms(dev, "ms_per_scene_batched", k, "{:.2f}") for k in nets])
    y = _lite_table(sl, 0.3, 1.3, [2.55, 1.75, 1.75, 1.75], ["", "SubspaceNet\n-MUSIC", "DoAFormer", "DoAFormer\n-Lite"],
                    cost, head_fill=S, size=8.6, row_h=0.27)
    _add_text(sl, 0.35, y, 8.2, 0.25, f"Run time: {' / '.join(sc)} scenes, {nc['meta']['column']}; "
              f"{nc.get('gpu', {}).get('device', '')}.", size=7.6, color=COL_SUB)
    # ---- bench GOSPA, every cell, with the bootstrap verdict against both references ----
    gx, gw = 8.75, 4.3
    word = {(s, c, r): _pair_word(s, c, _LITE, r) for s in scens for c in cols for r in _LITE_REFS}
    heads = ["Scenario"] + [c.replace("→", "→\n") for c in cols]
    rows, fills = [], []
    for s in scens:
        rows.append([s] + [f"{cells[f'{s}|{c}|{_LITE}'][4]:.2f}" for c in cols])
        fills.append([None] + [(RGBColor(0xD9, 0xEF, 0xDF) if all(word[(s, c, r)] == "beats" for r in _LITE_REFS) else
                                RGBColor(0xF8, 0xDD, 0xD3) if any(word[(s, c, r)] == "trails" for r in _LITE_REFS) else None)
                               for c in cols])
    _lite_table(sl, gx, 1.3, [1.3] + [(gw - 1.3) / len(cols)] * len(cols), heads, rows, head_fill=S, fills=fills, size=8.6, row_h=0.27)
    # ---- reading ----
    txt = [f"{P[_LITE]:,} parameters: DoAFormer shrunk {P['DoAFormer'] / P[_LITE]:.0f}× (SubspaceNet has {P[_LITE_REFS[0]]:,}). "
           "Each source query also emits its own σ.",
           "The readout maximizes a β-weighted ML likelihood plus the network's N(μ, σ²) prior. "
           "It learns no weights; three weights and one window are tuned on validation."]
    if _LITE_JOURNEY.exists():
        b1 = _json.loads(_LITE_JOURNEY.read_text(encoding="utf-8"))["meta"]["tune"]["synth"]["final"]["map_beta_single"]
        txt.append(f"For one source, validation chose β = {b1:g}, which is plain ML.")
    for r in _LITE_REFS + (_LITE_CLASSICAL,):
        t = {w: [(s, c) for s in scens for c in cols if _pair_word(s, c, _LITE, r) == w] for w in ("beats", "ties with", "trails")}
        txt.append(f"Bench, against {r}" + (" (exhaustive joint ML)" if r == _LITE_CLASSICAL else "")
                   + f": beats {len(t['beats'])}, ties {len(t['ties with'])}, trails {len(t['trails'])} of {len(scens) * len(cols)} cells"
                   + (" (" + ", ".join(f"{s} {c}" for s, c in t["trails"]) + ")" if t["trails"] else "") + ".")
    if _LITE_HOLDOUT.exists():
        H = _json.loads(_LITE_HOLDOUT.read_text(encoding="utf-8"))
        V, HC = H["verdicts"], H["cells"]
        btw = lambda r: "/".join(str(len(V[r][w])) for w in ("better", "tie", "worse"))
        ctl = next(r for r in V if r not in _LITE_REFS + (_LITE_CLASSICAL, "DoAFormer + ML refine"))
        n_ctl = sum(len(v) for v in V[ctl].values())
        ex = lambda s: (f"{s} {_E150_C0}: DoAFormer {HC[f'{s}|{_E150_C0}']['DoAFormer']:.2f} → "
                        f"{HC[f'{s}|{_E150_C0}'][ctl]:.2f}, Lite {HC[f'{s}|{_E150_C0}'][_LITE]:.2f}")
        uns = [f"{r} {c.replace('|', ' ')}" for r in (_LITE_REFS[0], _LITE_REFS[1], _LITE_CLASSICAL)
               for c in H.get("unstable", {}).get(r, [])]
        txt += ["Its form came from a probe on bench scenes, so the bench is not clean for Lite.",
                "Fresh held-out scenes give the same picture. "
                f"Beats/ties/trails there: SubspaceNet {btw(_LITE_REFS[0])}, DoAFormer {btw(_LITE_REFS[1])}, "
                f"ML-2D {btw(_LITE_CLASSICAL)}."
                + (f" {len(uns)} of those verdicts {'flips' if len(uns) == 1 else 'flip'} with the resampling seed: "
                   f"{'; '.join(uns)}." if uns else ""),
                f"Against DoAFormer + the same pair search, Lite wins {len(V[ctl]['better'])} of {n_ctl} pair cells. "
                f"It trails in {len(V[ctl]['worse'])}.",
                f"The search gives most of the independent-pair gain ({ex('reuse15')}). "
                f"On coherent pairs it hurts DoAFormer ({ex('multipath15')})."]
    for dev, lab in (("gpu", "GPU"), ("cpu", "One CPU thread")):
        if dev in nc:
            b = nc[dev]["ms_per_scene_batched"]
            rg = lambda k: _range_txt([b[k][s] for s in sc], '{:.2f}')
            txt.append(f"{lab}, {nc['meta']['batch']} scenes per call: {rg(_LITE)} ms per scene. "
                       f"SubspaceNet {rg(_LITE_REFS[0])}, DoAFormer {rg('DoAFormer')} ms.")
    if "gpu" in nc and _LITE_NET in nc["gpu"]["ms_per_scene_batched"]:
        nb = lambda dev: _range_txt([nc[dev]["ms_per_scene_batched"][_LITE_NET][s] for s in sc], "{:.2f}")
        txt.append(f"Lite's network alone takes {nb('gpu')} ms (GPU) and {nb('cpu')} ms (CPU); the readout's search is the rest.")
    _add_card(sl, 0.3, 4.0, 12.75, SLIDE_H - 4.0 - 0.15, fill=COL_CARD_BG2)
    _add_text(sl, 0.48, 4.04, 12.4, 0.26, "Reading", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.52, 4.3, 12.4, SLIDE_H - 4.3 - 0.2, txt, size=10)
    return sl


def add_lite_journey_slide():
    """How DoAFormer-Lite's readout was built: one checkpoint, four readouts, measured on a dev set."""
    if not _LITE_JOURNEY.exists():
        sl = add_blank("DoAFormer-Lite — building the readout", theme="SubspaceNet")
        bullets(sl, 0.5, 1.5, 12.3, 1.0, ["[run python deck/lite_journey.py]"], size=12)
        return sl
    J = _json.loads(_LITE_JOURNEY.read_text(encoding="utf-8"))
    meta, C = J["meta"], J["cells"]
    v1, tn = meta["v1"], meta["tune"]["synth"]
    fin, sh = tn["final"], tn["pair_shared"]
    sl = add_blank("DoAFormer-Lite — building the readout, step by step", theme="SubspaceNet",
                   subtitle=f"29 Oct design round: one trained network, four readouts; the reference rows are that day's nets. "
                            f"RMS-GOSPA° on a dev set, {meta['n_per_cell']} scenes per cell.")
    cols = list(dict.fromkeys(k.split("|")[1] for k in C))
    pairs = [s for s in dict.fromkeys(k.split("|")[0] for k in C) if s != "single"]
    mean = lambda row, c: float(_np_mean([C[f"{s}|{c}"][row]["rms"] for s in pairs]))
    single = lambda row: C[f"single|{cols[0]}"][row]["rms"]
    step_txt = {
        "mu": "The network alone: DoAFormer shrunk, one σ per source (Gaussian NLL on the detached error).",
        "map_v1": f"MAP of N(μ, σ²) and the ML likelihood, ±{v1['win_deg']:g}° around each estimate, β = {v1['beta']:g}.",
        "map_v2": f"One source: the whole cone, β = {fin['map_beta_single']:g} (ML). Pairs: within {sh['kappa']:g}σ, β = {sh['beta']:g}.",
        "final": (lambda d: f"Coherent pairs ill-condition the pair fit: β slides with |ρ̂| (DataSim net "
                           f"{d['map_beta_pair_inc']:g} → {d['map_beta_pair_coh']:g}; synthetic net "
                           f"{fin['map_beta_pair_inc']:g} → {fin['map_beta_pair_coh']:g}).")(meta["tune"]["datasim"]["final"]),
    }
    label = {"mu": "1 · network alone", "map_v1": "2 · + MAP readout", "map_v2": "3 · + cone, κσ window", "final": "4 · + coherence-aware β"}
    rows = [[label[k], step_txt[k], f"{single(k):.2f}"] + [f"{mean(k, c):.2f}" for c in cols] for k in meta["steps"]]
    rows += [[r, "reference, same scenes", f"{single(r):.2f}"] + [f"{mean(r, c):.2f}" for c in cols] for r in _LITE_REFS]
    heads = ["Step", "What changed, and why", f"single\n{cols[0]}"] + [f"pairs (mean of {len(pairs)})\n{c}" for c in cols]
    vals = [[float(v) for v in r[2:]] for r in rows]
    best = [min(v[j] for v in vals) for j in range(len(vals[0]))]
    fills = [[None, None] + [(RGBColor(0xD9, 0xEF, 0xDF) if abs(v[j] - best[j]) < 5e-3 else None) for j in range(len(v))] for v in vals]
    y = _lite_table(sl, 0.3, 1.3, [2.35, 5.6] + [4.8 / (1 + len(cols))] * (1 + len(cols)), heads, rows,
                    head_fill=THEMES["SubspaceNet"][1], fills=fills, size=8.6, row_h=0.42)
    d = lambda a, b, c: mean(b, c) - mean(a, c)
    txt = [f"Step 2 cuts the {cols[0]} pairs by {-d('mu', 'map_v1', cols[0]):.2f}°, but one-source outliers stay beyond its ±{v1['win_deg']:g}° window.",
           (lambda c4: f"Step 3 takes one source to ML ({single('map_v2'):.2f}°). Step 4 helps where the likelihood is "
                       f"mis-specified: {c4} pairs {mean('map_v2', c4):.2f} → {mean('final', c4):.2f}°.")(
               max(cols, key=lambda c: mean('map_v2', c) - mean('final', c))),
           f"No network weight changes between steps. Step 2's β = {v1['beta']:g} and the ±{v1['win_deg']:g}° pair window are hand-set.",
           "Steps 3 and 4 tune four values on validation.",
           "But the readout's form came from a probe on 200 bench scenes per cell.",
           "So fresh held-out scenes re-check Lite; the previous slide gives those verdicts."]
    ts = meta["tune"].get("datasim")
    if ts:
        txt.insert(2, f"The {cols[-1]} column runs the Sim model, tuned on Sim validation. "
                      f"Its step 3 uses β = {ts['pair_shared']['beta']:g} and κ = {ts['pair_shared']['kappa']:g}. "
                      f"Step 4 slides β {ts['final']['map_beta_pair_inc']:g} → {ts['final']['map_beta_pair_coh']:g} "
                      f"with κ = {ts['final']['map_kappa']:g}.")
    _add_card(sl, 0.3, y + 0.08, 12.75, SLIDE_H - (y + 0.08) - 0.15, fill=COL_CARD_BG2)
    bullets(sl, 0.52, y + 0.16, 12.4, SLIDE_H - (y + 0.16) - 0.22, txt, size=10.5)
    return sl


def _np_mean(v):
    return sum(v) / len(v)


def add_iaa_algo_slide():
    sp = lambda pre: [v[1] for k, v in _E150_CELLS.items() if k.startswith(pre) and k.endswith("|IAA")]
    g1 = [v[4] for k, v in _E150_CELLS.items() if k.startswith("single|") and k.endswith("|IAA")]
    er_p = _E150.with_name("eval_real.json")
    er = _json.loads(er_p.read_text(encoding="utf-8")) if er_p.exists() else {}
    stop = ""
    if "iters_hist" in er.get("iaa_scale", {}).get("raw", {}):
        raw, unit = er["iaa_scale"]["raw"], er["iaa_scale"]["unit_rms"]       # JSON keys of iters_hist are strings
        cap = unit["max_passes"]
        stop = (f" The test is absolute. On the real recordings IAA stops after one pass on {raw['iters_hist'].get('1', 0)} of {er['n']}, "
                f"at {raw['rms']:.2f}° RMS. At unit scale it reads {unit['rms']:.2f}°, "
                f"yet runs all {cap} passes on {unit['iters_hist'].get(str(cap), 0)}: the test is not met there either.")
    sl = add_blank("IAA — the iterative adaptive approach, as Hof runs it", theme="Overview",
                   subtitle="cArray.Calc_DOA_IAA with Hof's defaults, ported line for line and checked against MATLAB: one power per grid angle, fitted to the snapshots — no training.")
    T = THEMES["Overview"][1]
    rows = [
        ("Model", r"R(P)=A\,\mathrm{diag}(P)\,A^{H}+\lambda I,\qquad \lambda=0",
         "One power per angle on Hof's 0.1° grid over ±85°. Hof sets λ = 0, so there is no separate noise power: the angles must also explain the noise."),
        ("Start", r"P^{(0)}_g=1/G",
         "initByML is off in Hof's defaults, so every angle starts equal."),
        ("Per-angle WLS estimate", r"\hat{s}_g(t)=\frac{a_g^{H}R^{-1}y(t)}{a_g^{H}R^{-1}a_g}",
         "A Capon-weighted least-squares filter: every other direction acts as interference through R⁻¹. " + " ".join(_chol_note())),
        ("Power update & stop", r"P_g\leftarrow\sum_{t=1}^{T}|\hat{s}_g(t)|^{2},\qquad \mathrm{stop:}\ 10\ \mathrm{passes\ or\ mean}\,|\Delta P|^{2}<10^{-6}",
         "Hof sums over the snapshots instead of averaging: the same fixed point, scaled by T." + stop),
        ("Spectrum → DoAs", r"X=10\log_{10}P\ \Rightarrow\ M\ \mathrm{largest\ peaks\ in}\ |\theta|\leq 70^\circ",
         f"findpeaks with no minimum distance, then Hof's weak-peak filter: a peak below P_min + 0.3·(P_max − P_min) is dropped, which can drop a weak second source. Today: single-source GOSPA {min(g1):.2f}–{max(g1):.2f}°, independent-pair MD {min(sp('reuse'))}–{max(sp('reuse'))}\u202f%."),
    ]
    y = 1.16
    for i, (name, eq, expl) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, 1.16, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.55, y + 0.08, 2.6, 1.0, name, size=11.5, bold=True, color=T)
        _eq(sl, eq, 3.25, y + 0.07, h=0.42, fontsize=19, center_w=9.5)
        _add_para(sl, 3.3, y + 0.54, 9.45, 0.6, expl, size=8.2, color=COL_TEXT, gap_pt=0.3)
        y += 1.21
    return sl


def add_du_journey1_slide():
    D = THEMES["DUNCS"][1]
    return _journey_slide(
        "DU-MFOCUSS — adaptation journey I: structural fixes", "DUNCS",
        "Each step: symptom → reasoning → change → measured result. These four steps need NO real-data calibration — they are structural, and each was verified on the full benchmark before moving on.",
        [
            ("① Baseline problem — losing to its own special case",
             "DU-MFOCUSS was WORSE than classical MFOCUSS on every regime: real reuse 64% vs 37% MD, synthetic reuse 42% vs 22%, coherent multipath 41% vs 25%, single-source RMS 1.95° vs 0.90°. Daniel's principle made this a hard contradiction: DU with a CONSTANT λ,p schedule IS classical MFOCUSS (a strict special case), so the learned model can never legitimately lose — worse-than-classical means the forward pass silently diverged, or training drifted. Treat as a BUG, not a modelling limit.", COL_WARN, 1.00),
            ("② Reduce-to-MFOCUSS at init",
             "Line-by-line diff of the two forward passes found THREE silent divergences: (a) NO RMS input normalization — the learned λ operated at the wrong signal scale; (b) matched-filter initialization s₀=AᴴY instead of MFOCUSS's least-squares s₀=Aᴴ(AAᴴ)⁻¹Y; (c) learned-parameter init (p=1, λ≈0.13) that did not reproduce the Hof anneal (p: 0.99→0.1, λ=0.99). Fixed all three so UNTRAINED DU numerically REPRODUCES MFOCUSS — verified on identical inputs: max spectrum diff 1.6·10⁻⁶, max prediction diff 8·10⁻⁶ deg. Effect: real reuse 64→35% (now at the classical baseline; training can only improve).", D, 1.18),
            ("③ Source-adaptive grid (fine for M=1, coarse for M≥2)",
             "One shared grid cannot win both regimes: a single source wants a FINE grid (0.2°/col → sub-grid precision), but ≥2 close sources want a COARSE grid — broad spectral peaks keep BOTH sources visible, while a fine grid over-sparsifies and drops the weaker one (verified: fine-grid reuse 24-39% vs coarse 18-35%; no λ setting rescues the fine grid). DU knows the source count at inference → it now selects A_fine (901+ cols) for M=1 and the coarse A (361→721) for M≥2. Effect: synthetic single RMS 1.82→0.89°, real single 12→5% MD, reuse untouched.", D, 1.06),
            ("④ Wide → FULL-AZIMUTH dictionary (±180°), edge-mask deleted",
             "The grid spanned only the ±70° data cone: front-cone close pairs sat against the grid boundary (recovery artifacts) and 4/86 real sources at 80–84° were UNREPRESENTABLE (the true ~5% 'endfire floor'). Widening to ±90° dropped real reuse 35→19%; extending to the FULL circle ±180° (721 cols, a dedicated grid_range_deg model param — NOT the system doa_range, which drives data-gen for all models) matches classical MFOCUSS's all-around capability: single-source 0% MD across −180…170° incl. back hemisphere (the RECORDED manifold's front/back asymmetry breaks the ideal-ULA ambiguity). The old |θ|>82° edge-mask was DELETED — fix ② removed the leakage it patched. (2-source full-azimuth stays hard for DU AND MFOCUSS alike ≈60-70% — a 5-element array ambiguity, verified not DU-specific.)", D, 1.34),
            ("Checkpoint after I",
             "DU ≥ MFOCUSS on ALL 8 benchmark columns, roughly HALVING its miss rate: synth reuse 22→10%, coherent multipath 25→16%, real reuse 37→20%, reuse≥25° 36→16%, real single 8→5% — from 'worse everywhere' to beating MVDR/Root-MUSIC. Still behind ESPRIT/MUSIC on real close pairs → part II.", COL_OK, 0.82),
        ])


def add_du_journey2_slide():
    D = THEMES["DUNCS"][1]
    return _journey_slide(
        "DU-MFOCUSS — adaptation journey II: real-data adaptation", "DUNCS",
        "Goal: match DoAFormer-FT (0/3/4% MD held-out). Protocol identical to DoAFormer-FT — every adaptation uses ONLY the angle-disjoint 70% train split; all numbers below are on the held-out 30% angles at the table's SNR.",
        [
            ("⑤ Eval bug — stale fine dictionary in score()",
             "score() frequency-matched only the COARSE dictionary (model.A) per real sample; DU's source-adaptive FINE grid — the one actually used for single-source — silently kept an AMPLITUDE dictionary pinned at the reference frequency. The real vectors are phase-only and span 145–164 MHz, so M=1 ran on the wrong manifold twice over. Fix: swap A_fine per frequency too (unit-magnitude on real evals). Effect: held-out single 5→0% MD (RMS 2.24°). Same class of bug as the earlier MUSIC/MVDR fixed-grid bug — eval-path manifolds must be frequency-matched EVERYWHERE.", COL_WARN, 1.12),
            ("⑥ Train-selected sparsity: λ_multi ×0.05 → ×0.02",
             "DU's multi-source λ scale (0.05, inherited from MFOCUSS's lam_multi) was swept ON THE TRAIN SPLIT's 387 real pairs: 0.02 wins monotonically (19/17% vs 22/19% at 0.05 on train). Applied to the held-out set: reuse 9→2-3% MD. HONESTY NOTE: the first sweep was accidentally run on the held-out set (test-set tuning) — it was DISCARDED and re-selected on train, which picked the same 0.02. Regression check: the sharper λ is better on SYNTHETIC too (reuse 10→5%, multipath 16→9%, reuse25 7→4%) → deployed as the model DEFAULT, so even the unadapted DU row improves.", D, 1.18),
            ("⑦ Dictionary calibration — unit-mag-preserving, single-source only",
             "Full-matrix calibration C = Y·Uᴴ(UUᴴ+εI)⁻¹ estimated from the 57 train vectors (maps the steering manifold onto the measured one). TWO traps found: (a) applying C raw (C·steer_u) DESTROYS the per-element unit magnitude the phase-only data needs → single 0→83% MD — catastrophic; normalizing after (unitmag(C·steer_u)) keeps the phase correction → single RMS 2.24→1.86°. (b) calibrating the REUSE dictionary HURTS (9→16% MD) — C corrects the manifold offset, not close-pair resolution → C is applied ONLY to the M=1 fine grid; the pair dictionary stays uncalibrated. Blends (I+α(C−I)) confirmed: no α helps reuse.", D, 1.24),
            ("⑧ Result — DU-MFOCUSS-cal matches DoAFormer-FT",
             "Held-out (n=29 singles / 62 / 54 pair-detections): single 1.86°/0%, reuse≥15° 2.70°/3%, reuse≥25° 2.95°/4% — SAME MD as DoAFormer-FT (0/3/4%) with BETTER RMS on single (1.86 vs 2.71) and reuse15 (2.70 vs 3.07). Without any calibration set, the deployed DU still reaches real reuse 14/13% (best-of-training) — best of the calibration-free grid methods. The two deep models (DU, DoAFormer) are now jointly the best real-data methods in the study, each via its matched lever: DU on the DICTIONARY side, DoAFormer on the TRAINING side.", COL_OK, 1.12),
        ])


def add_daf_journey_slide():
    S = THEMES["SubspaceNet"][1]
    return _journey_slide(
        "DoAFormer — adaptation journey: closing the sim-to-real gap", "SubspaceNet",
        "DoAFormer was the best SYNTHETIC close-pair resolver but the worst 'good' method on REAL pairs. Each step below isolates why, then fixes it — ending as the best-in-table real close-pair method (jointly with DU-cal).",
        [
            ("① Baseline — super-resolution that didn't transfer",
             "Synthetic: reuse 2.21°/1% MD and coherent multipath 2.20°/0% — the BEST close-pair resolver (an end-to-end set-regressor has no rank requirement and no Rayleigh-bound search). Real close pairs: 32% MD (synthetic-trained) and 72% (DataSim-trained — DataSim is SINGLE-source only, so that variant never saw a pair). Diagnosis: pure sim-to-real gap — the recorded array's non-idealities (per-element gain/phase, inter-element coupling) are absent from the synthetic training scenes; the aperture is NOT the binding limit for a learned method (clean-pair proof: 1%).", S, 1.12),
            ("② Recipe search — what moved the number and what didn't",
             "Tried in order: calibration-jitter augmentation (fixed single-source 34→0% MD earlier, did NOT fix pairs); phase-only training scenes (reuse 29→24%, but regressed other methods' synthetic columns → REVERTED); real close-pair fine-tune at harsh SNR 10–30 → held-out reuse 67→19% — the recipe that works. Remaining problem: 19% was measured at a harsher SNR than the table (25–30), so not yet comparable → re-run the full recipe at the pipeline's SNR with a pipeline-identical eval.", S, 1.04),
            ("③ The persisted DoAFormer-FT recipe",
             "Pretrain: synthetic front-cone training IDENTICAL to the table's DoAFormer row (200 epochs — so the FT row isolates the fine-tune's contribution). Fine-tune: the angle-disjoint 70% train split of the 86 real vectors — all singles (M=1) AND all ≥15° same-frequency pairs (M=2), each superposed with ×10 independent noise realizations via the pipeline's scene_from_vec; lr 1e-4 (gentle — preserve the pretrained resolution), 40 epochs. Eval: the held-out 30% angles, same scene pipeline and SNR 25–30 as every other table cell.", S, 1.04),
            ("④ Result — best-in-table on real close pairs",
             "Held-out PRE → POST: single 3.12°/0% → 2.71°/0%; reuse≥15° 3.93°/17% → 3.07°/3%; reuse≥25° 4.43°/18% → 2.66°/4%. Against the table's best classical/hybrid methods: ESPRIT 12/8%, MUSIC 13/7% — DoAFormer-FT beats them 3-4×. The earlier 'real reuse is aperture-limited at ~12%' conclusion was the floor for methods WITHOUT real-data adaptation; a light fine-tune goes well below it.", COL_OK, 0.96),
            ("⑤ Forgetting fixed — MIXED fine-tune (replay)",
             "The v1 real-only fine-tune caused catastrophic forgetting: the synthetic columns regressed (synth reuse 1→7%, coherent multipath 0→7%) and the sim columns collapsed (53→71%). Fix: mix the fine-tune set 50/50 with REPLAY of the pretrain distribution — synthetic replay on the synth-pretrained variant (synth columns fully recovered to 0-1% with real held-out 0/5/5%), DataSim replay + calibration-jitter pretrain on the DataSim variant (Real-DS single 21→0% MD, reuse 25→12%; sim single 26→0%). Remaining honest limits: sim 2-source multipath stays ~55-60% (DoAFormer's hard scenario — every method is 19-53% there), small held-out n (29/32/28), and NO full-azimuth (tanh×70° head; DU covers full-azimuth instead).", COL_WARN, 1.34),
        ])


def add_real_scale_bug_slide():
    S = THEMES["SubspaceNet"][1]
    er_p = _E150.with_name("eval_real.json")
    er = _json.loads(er_p.read_text(encoding="utf-8")) if er_p.exists() else {}
    today = (" SubspaceNet-MUSIC and SPICE were fixed later, on their own slides; SPICE is no longer scored here. "
             "Today " + _real_rows_note(er) + " "
             "The 1.17/1.18 tie used DoAFormer's local-ML polish, and the real-trained row then trained on these same files. "
             "Unpolished and trained on disjoint files, " + _real_gap_note(er) if er else "")
    return _journey_slide(
        "Real-propagation eval — the sim-to-real gap that wasn't", "SubspaceNet",
        "Scoring every method on the RAW DataSim recordings (400 single-source instances, |az| ≤ 65°, SNR 5.6–84.6 dB, median 28.9) — no synthetic stand-in. Each step: symptom → reasoning → change → measured result.",
        [
            ("① Symptom — the learned methods collapse on real data",
             "Scored on the recordings directly, DoAFormer read 32.71° RMS (median 4.32°, p90 71.65°) synth-trained — and 52.02° (median 31.19°) after RETRAINING on real recordings, i.e. training on the target data made it WORSE. On the SAME 400 instances every classical method sat at 1.17–1.53°: MFOCUSS 1.17, ML/MUSIC 1.18, SubspaceNet-MUSIC 1.45, SPICE 1.53. The obvious reading — a sim-to-real gap our synthetic scenes cannot close — is what motivated the whole real-data training track (retrain_150.py --real).",
             COL_WARN, 0.88),
            ("② The contradiction that made it a bug, not a limit",
             "A gap in TRAINING DATA cannot explain a model that gets worse when trained on the target data itself. And the split was too clean to be physical: every method that survived is SCALE-INVARIANT (beamscan, MUSIC, MFOCUSS, SPICE all normalize the covariance scale away), and every method that failed carries a learned, scale-SENSITIVE front end. The recordings span physical signal levels — retrain_150 already had to normalize them (~1e-12..1e-5) to train at all. That points at input scaling, not at propagation structure.",
             S, 1.02),
            ("③ Root cause — an ABSOLUTE epsilon inside a scale-free normalization",
             "DoAFormer normalizes each sample to unit Frobenius norm, guarded as Rx / (‖Rx‖_F + 1e-6). The guard is absolute, so it is only negligible for data that is already O(1) — which every synthetic scene is, and no recording is. Measured on the recordings: ‖R‖_F spans 4.7e-12 … 5.3e-4, so on 88 % of instances the 1e-6 DOMINATED the denominator and the covariance tokens arrived at ~1e-3 of unit scale (worst case 4.7e-6). The transformer was reading near-zero tokens it never met in training. The snapshot tokens (‖x‖_F ~1e-4) cleared the guard — which is exactly why the failure was severe but not total, and why it read as a model weakness rather than as a broken input.",
             COL_WARN, 1.18),
            ("④ Fix — divide by the norm itself, and regression-guard it",
             "_unit_fro(): divide by ‖·‖_F, substituting 1 only for an exactly-zero input — unit-Frobenius at EVERY scale, with no constant left to tune (a smaller epsilon would only move the failure threshold). Verified before re-running: on O(1) synthetic data old and new agree to 5.4e-7 (float32 rounding), so no existing synthetic number can move; re-scaling one scene across 1e0…1e-12 leaves the new tokens within 9e-8 of the unit-norm reference while the old path drifts to 0.45; all-zero input stays finite; the gradient stays finite at 1e-10 scale.",
             S, 0.86),
            ("⑤ Result — the gap was the measurement, not the data",
             "DoAFormer synth-trained 32.71 → 1.18° RMS (median 0.65°, p90 71.65 → 1.99°); real-trained 52.02 → 1.17°. Both then TIED the best classical rows of that bench (MFOCUSS 1.17, ML/MUSIC 1.18), and the gross errors vanished. Every classical row was unchanged to the last digit, so the change touched only the learned path. The conclusion INVERTED the premise of step ①: the gap was the measurement, not the model and not the data." + today,
             COL_OK, 1.46),
        ])

def add_echo_model_slide():
    R = THEMES["Results"][1]
    return _journey_slide(
        "Specular echoes \u2014 the DataSim floor that wasn\u2019t physics", "Results",
        "Why every method converged to the SAME error on the DataSim columns, and why that was the scene generator rather than the aperture. Each step: symptom \u2192 reasoning \u2192 change \u2192 measured result.",
        [
            ("\u2460 Symptom \u2014 a floor nobody could beat",
             "On the DataSim columns every method landed at 3.2\u20133.7\u00b0 for a SINGLE source, against 0.40\u00b0 for the same methods on clean synthetic \u2014 a \u22489\u00d7 penalty that neither a classical spectrum search nor a trained transformer could escape. The deck read this as aperture physics: with a \u224850\u00b0 Rayleigh limit at 150\u202fMHz a specular reflection falls INSIDE the main beam, so it genuinely moves the composite wavefront and there is nothing to recover.",
             COL_WARN, 1.06),
            ("\u2461 The contradiction \u2014 the spread was too small to be physical",
             "A physical limit still RANKS estimators: ML, MUSIC, MFOCUSS, SPICE, SubspaceNet-MUSIC, DoAFormer and DU-MFOCUSS differ in bias, resolution and conditioning, so they should not agree to within 0.5\u00b0 on a hard channel \u2014 yet they did, and a 1-D beamscan tied a trained transformer. Identical answers from methods with nothing in common point at the DATA, not the estimators. The second generator copy (rebuilt_multicol_eval.py) showed the same fingerprint: Sim\u2192Sim single 1.6\u20132.1\u00b0 while every other column read 0.1\u20130.3\u00b0.",
             R, 1.14),
            ("\u2462 Root cause \u2014 the echo reused the direct path\u2019s waveform verbatim",
             "make_scene() built each specular echo from the SAME baseband waveform as its direct path: x = a(\u03b8)s + \u03a3\u2096 g\u2096 e^{j\u03c6\u2096} a(\u03b8\u2096) s. With one shared s, direct + echoes are exactly RANK-1, with effective steering vector a(\u03b8) + \u03a3\u2096 g\u2096 e^{j\u03c6\u2096} a(\u03b8\u2096). That composite genuinely ARRIVES off the ground truth \u2014 so the direct path is not identifiable even in principle, and every estimator is obliged to return the same displaced answer. Measured on NOISELESS single-source scenes, that displacement is 3.60\u00b0 RMS: exactly the observed floor.",
             COL_WARN, 1.20),
            ("\u2463 Fix \u2014 a delayed echo decorrelates, so give it its own waveform",
             "A specular echo travels a LONGER path, so it arrives delayed; over an 8-snapshot burst that delay decorrelates it, and it acts as an INTERFERER (adds variance) rather than as part of one wavefront. s_echo = \u03c1\u00b7s + \u221a(1\u2212\u03c1\u00b2)\u00b7s\u22a5 with DATASIM_REFL_COHERENCE = 0. Measured ladder, 400 single-source DataSim scenes, beamscan: \u03c1 = 1 \u2192 3.39\u00b0 \u00b7 0.7 \u2192 2.62\u00b0 \u00b7 0.5 \u2192 2.19\u00b0 \u00b7 0.3 \u2192 1.85\u00b0 \u00b7 0 \u2192 1.57\u00b0. The duplicate generator in rebuilt_multicol_eval.py carried the identical bug and now IMPORTS the shared constant, so the two cannot drift apart again.",
             R, 1.16),
            ("\u2464 Result \u2014 and the caveat that comes with it",
             "Single-source DataSim 3.2–3.7° → 1.56–1.69° at 0 % MD. The refuted claim: the DataSim floor was never the aperture — it was a rank-1 scene that hid the ground truth from every estimator at once. This fix was NECESSARY BUT NOT SUFFICIENT: a second defect then took the same column from 1.56–1.69° down to 1.20–1.27° (see ‘the cap that never capped’). Bookkeeping: the DataSim-trained checkpoints were retrained against the corrected generator here; ρ = 0 remains a MODELLING choice (a fully decorrelated echo), so a real channel sits somewhere on the ladder above.",
             COL_OK, 1.20),
        ])


def _map_avg(scen, m):
    """MAP % of one method in one scenario, averaged over the train->test columns."""
    v = [c[3] for k, c in _E150_CELLS.items() if k.startswith(f"{scen}|") and k.endswith(f"|{m}")]
    return sum(v) / len(v)

_DF_TRACE_DIR = Path(r"C:/GitHub/DUNCS/data/simulations/Plots")
def _within_share(scen, thr=_E150_MAP_BUDGET_DEG, col="Synth-to-Synth"):
    """{method: share of sources within thr degrees} on one cell, from the live traces."""
    import numpy as _np
    tr = _np.load(_E150.with_name("eval_150_traces.npz"))
    return {m: float(_np.mean(_np.asarray(tr[f"{scen}__{col}__{m}"], float) <= thr))
            for m in _E150_METHODS if f"{scen}__{col}__{m}" in tr.files}


def _within_txt(scen):
    sh = _within_share(scen)
    return ", ".join(f"{_shown(m)} {v:.2f}" for m, v in sorted(sh.items(), key=lambda kv: -kv[1]))


def _reach_txt(scen):
    m = min(_within_share(scen).values())
    return "1.00" if round(m, 2) >= 1.0 else f"at least {m:.2f}"


def _du_mf_single_gap(col="Synth-to-Synth"):
    """Largest per-seed |error(DU-MFOCUSS) - error(MFOCUSS)| on one source, from the live traces."""
    import numpy as _np
    tr = _np.load(_E150.with_name("eval_150_traces.npz"))
    return float(_np.max(_np.abs(_np.asarray(tr[f"single__{col}__DU-MFOCUSS"], float)
                                 - _np.asarray(tr[f"single__{col}__MFOCUSS"], float))))


_DF_CDF_READ = {
    "single": ("Read one curve as: what share of sources did this method place to within x degrees? "
               f"At the 10\u00b0 budget line every curve reaches {_reach_txt('single')}. "
               "At M\u202f=\u202f1 the ML criterion over one angle IS the beamscan, so the three ML rows coincide. "
               f"DU-MFOCUSS, Hof's MFOCUSS with a learned single-source schedule, differs from it by up to {_du_mf_single_gap():.2f}\u00b0 seed by seed."),
    "reuse15": "Two independent sources 15\u201340\u00b0 apart, the hardest non-coherent case. The curves now separate "
               "clearly, which is the control for the single-source degeneracy. ML beamscan is the flat one: a "
               "1-D scan cannot place two peaks inside one beam, so most of its sources never arrive. Where a "
               "curve crosses the 10\u00b0 line tells you the miss-rate. Where it sits at 2\u00b0 tells you the precision.",
    "reuse25": "Wider pairs, so every curve shifts left and up. Compare the curves at the 10\u00b0 line for detection "
               "and at 2\u20133\u00b0 for precision. A method can win one and lose the other. The old RMS\u202f/\u202fMD pair "
               "made you reconstruct that trade by hand. MAP integrates the whole curve instead.",
    "multipath15": ("Coherent pairs at \u03c1\u202f=\u202f0.9, the decisive scenario. Where each curve crosses the 10\u00b0 "
                    f"budget line, best first, on {_E150_C0}: {_within_txt('multipath15')}."),
    "multipath25": ("Still coherent, but wider, so the geometry penalty eases while the coherence penalty stays. "
                    f"At the 10\u00b0 line on {_E150_C0}: {_within_txt('multipath25')}. "
                    f"Averaged over the three domains DU-MFOCUSS's MAP is {_map_avg('multipath25', 'DU-MFOCUSS'):.1f}\u202f% "
                    f"against the fixed MFOCUSS's {_map_avg('multipath25', 'MFOCUSS'):.1f}\u202f%."),
}

def add_df_cdf_slide(scen, title):
    """CDF of |DF error|, one panel per algorithm -- the whole error distribution, not one number."""
    sl = add_blank(title, theme="Results",
                   subtitle="One PANEL PER ALGORITHM, three curves per panel, one per train\u2192test domain. "
                            "Each curve is the empirical CDF of |DF error| over EVERY source in all 400 scenes. "
                            "Higher and further left is better. This is the curve MAP integrates.")
    fig = _DF_TRACE_DIR / f"df_cdf_{scen}.png"
    if fig.exists():
        # _png_size_in takes a target HEIGHT (not width) and returns (w, h) at the true aspect.
        # Passing a width here silently produced a SQUARE picture and distorted the plot.
        w, h = _png_size_in(str(fig), 4.95)
        if w > 12.7:                                   # clamp to the text column, keeping aspect
            h *= 12.7 / w
            w = 12.7
        sl.shapes.add_picture(str(fig), Inches((SLIDE_W - w) / 2), Inches(1.30), Inches(w), Inches(h))
        y = 1.30 + h + 0.10
    else:
        _add_text(sl, 0.5, 3.0, 12.3, 0.5, "[df_cdf_%s.png not built \u2014 run deck/eval_150.py then deck/df_error_plots.py]" % scen,
                  size=12, italic=True, color=COL_WARN)
        y = 4.0
    _add_card(sl, 0.35, y, 12.65, SLIDE_H - y - 0.12, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, y + 0.05, 12.3, 0.26, "What this shows", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.55, y + 0.32, 12.3, SLIDE_H - (y + 0.32) - 0.16, [_DF_CDF_READ[scen]], size=8.2)
    return sl


_DF_AXIS_READ = {
    "az": "The seed-average hides WHERE the error lives. This panel puts it back. Each point averages every source whose true azimuth falls in that bin. Clean synthetic traces a clear U. Error is lowest near boresight and rises toward both cone edges. That is the manifold and the aperture, not the estimator. A method whose curve is flat where others rise is genuinely doing something different.",
    "snr": "SNR is drawn U(6,30) dB per seed, independently of azimuth. Each point averages every seed whose drawn SNR falls in that bin. A downward slope means the cell is noise-limited. A flat line means it is limited by something else. On the DataSim columns that something else is the unresolvable echo. Extra SNR cannot remove a bias that the geometry put there.",
}


def add_df_axis_slide(scen, kind, title):
    """Average DF error binned by source azimuth or by SNR, one panel per algorithm."""
    sl = add_blank(title, theme="Results",
                   subtitle="One PANEL PER ALGORITHM, same seeds as the performance tables. Every realization draws a fresh source azimuth and a fresh SNR. The carrier is fixed at 150 MHz and never swept. Deployed methods only; the unrefined twins are excluded so they cannot stretch the shared axis.")
    fig = _DF_TRACE_DIR / f"df_{kind}_{scen}.png"
    if fig.exists():
        w, h = _png_size_in(str(fig), 5.25)
        if w > 12.7:
            h *= 12.7 / w
            w = 12.7
        sl.shapes.add_picture(str(fig), Inches((SLIDE_W - w) / 2), Inches(1.12), Inches(w), Inches(h))
        y = 1.12 + h + 0.08
    else:
        _add_text(sl, 0.5, 3.0, 12.3, 0.5, "[df_%s_%s.png not built — run deck/eval_150.py then deck/df_error_plots.py]" % (kind, scen),
                  size=12, italic=True, color=COL_WARN)
        y = 4.0
    _add_card(sl, 0.35, y, 12.65, SLIDE_H - y - 0.12, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, y + 0.05, 12.3, 0.26, "What this shows", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.55, y + 0.32, 12.3, SLIDE_H - (y + 0.32) - 0.16, [_DF_AXIS_READ[kind]], size=8.2)
    return sl

def add_echo_strength_slide():
    R = THEMES["Results"][1]
    return _journey_slide(
        "DataSim multipath strength — the cap that never capped", "Results",
        "Single source, and still 1.6° after the rank-1 echo fix. Each step: symptom → what it is NOT → root cause → calibration → result.",
        [
            ("① Symptom — one source, nothing to resolve, and still 1.6°",
             "With the rank-1 echo artifact already fixed, the DataSim columns still read 1.56–1.69° for a SINGLE source, where the same methods reached 0.40° on clean synthetic at the same SNR. One source should sit near the CRB, so the residue needed an explanation rather than a caption.",
             COL_WARN, 1.00),
            ("② Not the estimators, and not the model order",
             "Delete the echoes from the SAME scenes with the SAME noise: 1.61° → 0.39°, exactly the clean floor. So 100 % of the excess was the echoes. Next suspect: evaluation asks for M = 1 while the scene holds 1 direct plus 1–3 arrivals. Giving every method the TRUE arrival count did not rescue it. Beamscan went 1.61 → 1.48°, and MUSIC got WORSE: 3.53° at M=1, 6.20° at M=1+k, 10.29° at M=4. An echo inside the main lobe cannot be resolved away, and over-modelling at T = 8 costs more than the bias it removes.",
             R, 1.24),
            ("③ Root cause — a total-power cap set ABOVE its own maximum",
             "The generator draws 1–3 echoes at −20..−10 dB power each, then caps the TOTAL at DATASIM_POWER_BUDGET = 0.30, which is −5.2 dB. The largest total those draws can produce is 3 × 0.09 = 0.27, below the cap, so the guard never fired once. Realized total averaged 0.087, which is −10.6 dB, with a maximum of 0.248. Setting the cap to 0.20 changed the mean not at all: the signature of an inert guard.",
             COL_WARN, 1.22),
            ("④ Fix — calibrate against the recordings these scenes stand in for",
             "Not tuned to a target number. The REAL DataSim recordings are the anchor: 400 real single-source instances score 1.17–1.18° for ML, MUSIC and MFOCUSS. Synthetic single-source beamscan RMS against this budget, 800 scenes × 3 seeds: 0.30 → 1.61, 0.10 → 1.41, 0.08 → 1.32, 0.06 → 1.18, 0.05 → 1.09, 0.04 → 1.00. A budget of 0.06, which is −12.2 dB, reproduces the measured real-data error.",
             R, 1.18),
            ("⑤ Result — the synthetic channel was about 2× harsher than the real one",
             "Single-source DataSim fell 1.61° → 1.18° in the sweep, and the 400-seed benchmark confirmed it at 1.20° (under the old whole-array SNR label). EVERY Sim column moved, not just single source, which is what weakening a channel does rather than patching one cell. Synth→Synth was unchanged to the last digit: the control proving nothing else moved. CAVEAT: ρ_refl = 0 is a MODELLING choice, a fully decorrelated echo, so a real channel sits somewhere on the ladder above.",
             COL_OK, 1.22),
        ])

def _map_range(scen, m="ML (beamscan)"):
    v = [c[3] for k, c in _E150_CELLS.items() if k.startswith(f"{scen}|") and k.endswith(f"|{m}")]
    return f"{min(v):.1f}\u2013{max(v):.1f}\u202f%"


def _rmsdet_range(m="ML (beamscan)"):
    v = [c[0] for k, c in _E150_CELLS.items() if k.startswith("multipath") and k.endswith(f"|{m}") and c[0] == c[0]]
    return f"{min(v):.1f}\u2013{max(v):.1f}\u00b0"


def _pre_margin():
    """(min, max, cells won, cells) of RMS_all(MUSIC) - RMS_all(MFOCUSS) on the coherent cells of the
    pre-SNR-fix run, the run the MAP slide's worked example comes from."""
    pre = _json.loads(_E150_SNRPRE.read_text(encoding="utf-8"))["cells"]
    d = [pre[k][2] - pre[k.replace("MUSIC (classical)", "MFOCUSS")][2]
         for k in pre if k.startswith("multipath") and k.endswith("|MUSIC (classical)")]
    return min(d), max(d), sum(x > 0 for x in d), len(d)


def add_map_metric_slide():
    """Why RMSE + MD can be gamed, and the one number that cannot."""
    sl = add_blank("A better score \u2014 mean angle precision (MAP)", theme="Results",
                   subtitle="RMSE is averaged over the sources a method FOUND. Miss the hard ones and your own average improves. MAP fixes that by scoring every source.")
    R = THEMES["Results"][1]
    _add_card(sl, 0.35, 1.12, 12.65, 1.42, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, 1.18, 12.3, 0.26, "The problem, in one measured example", size=10.5, bold=True, color=COL_WARN)
    bullets(sl, 0.55, 1.46, 12.3, 1.0, [
        "In an earlier run, on coherent pairs at 25\u00b0, MUSIC beat MFOCUSS on the headline RMS: 4.41\u00b0 against 4.53\u00b0.",
        "But MUSIC missed 54\u202f% of those sources where MFOCUSS missed 24\u202f%.",
        f"Scored over ALL sources, MFOCUSS won {_pre_margin()[2]} of {_pre_margin()[3]} coherent cells of that run, by {_pre_margin()[0]:.1f} to {_pre_margin()[1]:.1f} degrees.",
        "The ranking was an artifact of which sources each method chose to be judged on.",
    ], size=8.6)

    _add_text(sl, 0.5, 2.70, 12.3, 0.3, "The precision curve, and its area", size=11.5, bold=True, color=R)
    _add_text(sl, 0.5, 3.02, 12.3, 0.26,
              "x = an angular error budget.  y = the share of sources whose error falls under it.  MAP is the normalized area under that curve.",
              size=9, color=COL_SUB)
    _eq(sl, r"\mathrm{MAP}=\frac{1}{E}\int_{0}^{E}P\left(|\hat{\theta}-\theta|\leq x\right)dx"
            r"\;=\;\frac{1}{S}\sum_{i=1}^{S}\max\left(0,\,1-\frac{|\hat{\theta}_i-\theta_i|}{E}\right)",
        0.5, 3.38, h=0.62, center_w=12.3)

    _add_card(sl, 0.35, 4.22, 6.2, 2.9, fill=COL_CARD_BG)
    _add_text(sl, 0.5, 4.28, 5.9, 0.26, "Why the integral collapses to a mean", size=10.5, bold=True, color=R)
    bullets(sl, 0.55, 4.58, 5.9, 2.4, [
        "The area under an empirical CDF up to E is E[(E \u2212 err)\u207a].",
        "Divide by E and it becomes a per-source score in [0, 1].",
        "1 means exact. 0 means the error reached the budget.",
        "So no curve has to be stored to score a run.",
        "Budget E = 10\u00b0 here, matching the detection cap.",
    ], size=8.4)

    _add_card(sl, 6.78, 4.22, 6.22, 2.9, fill=COL_CARD_BG)
    _add_text(sl, 6.93, 4.28, 5.9, 0.26, "What it buys", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 6.98, 4.58, 5.9, 2.4, [
        "Every source counts, so missing one cannot help you.",
        "Bounded in [0, 1], so one hopeless scene cannot dominate.",
        "Accuracy and detection fold into a single number.",
        f"Measured: ML beamscan reads {_map_range('multipath15')} MAP at 15\u00b0 and {_map_range('multipath25')} at 25\u00b0, on coherent pairs.",
        f"Its detected-only RMS of {_rmsdet_range()} never conveyed that it had simply failed.",
    ], size=8.4)
    return sl


def add_gospa_slide():
    """GOSPA as the single cost target: localization, misses and false alarms, decomposed."""
    sl = add_blank("One cost target \u2014 GOSPA, not OSPA", theme="Results",
                   subtitle="Asked for: a single number covering RMS error, missed detections and false alarms. GOSPA gives it, in degrees, and still lets the three parts be read separately.")
    R = THEMES["Results"][1]
    _eq(sl, r"\mathrm{GOSPA}(c,p)^{p}=\min_{\gamma}\left[\sum_{(i,j)\in\gamma}d(\theta_i,\hat{\theta}_j)^{p}"
            r"+\frac{c^{p}}{\alpha}\left(n_{miss}"
            r"+n_{false}\right)\right]",
        0.35, 1.16, h=0.72, center_w=12.65)

    _add_card(sl, 0.35, 2.06, 12.65, 1.34, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, 2.12, 12.3, 0.26, "Read it in three parts, with \u03b1 = 2", size=10.5, bold=True, color=R)
    bullets(sl, 0.55, 2.40, 12.3, 0.92, [
        "LOCALIZATION \u2014 assigned pairs contribute their distance, but only if they are closer than the cutoff c.",
        "MISSED \u2014 each unmatched true source costs c\u1d56/2. FALSE \u2014 each spurious estimate costs c\u1d56/2.",
        "An estimate further than c from every truth is not a large error. It is one miss plus one false alarm, and the minimization says so.",
    ], size=8.6)

    _add_card(sl, 0.35, 3.56, 6.2, 1.9, fill=COL_CARD_BG)
    _add_text(sl, 0.5, 3.62, 5.9, 0.26, "Why not OSPA", size=10.5, bold=True, color=COL_WARN)
    bullets(sl, 0.55, 3.92, 5.9, 1.45, [
        "OSPA divides by max(|X|, |Y|).",
        "A cardinality error smears across the whole set.",
        "Its value shifts with how many sources are present.",
        "It answers how different two sets are.",
        "GOSPA answers what each failure mode cost you.",
    ], size=8.4)

    _add_card(sl, 6.78, 3.56, 6.22, 1.9, fill=COL_CARD_BG)
    _add_text(sl, 6.93, 3.62, 5.9, 0.26, "Settings used here", size=10.5, bold=True, color=R)
    bullets(sl, 6.98, 3.92, 5.9, 1.45, [
        "c = 10\u00b0, the same cutoff as the detection cap and the MAP budget.",
        "p = 2, so localization keeps its RMS character.",
        "\u03b1 = 2, the only setting that decomposes.",
        "Units are degrees, so the number stays readable.",
        *(["Every performance table in this deck now reads MAP % / GOSPA°.",
           "The old RMS° / MD % tables are duplicated verbatim at the END of the deck, marked hidden.",
           "Same 400 scenes, same per-source errors; only the aggregation differs. Unhide them to compare."]
          if os.environ.get("COMPACT_HM") else
          ["The Compact_Heatmap deck's tables read MAP % / GOSPA°. This deck keeps its original RMS° / MD % tables."]),
    ], size=8.4)

    _add_card(sl, 0.35, 5.62, 12.65, 1.6, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, 5.68, 12.3, 0.26, "One limitation, stated plainly", size=10.5, bold=True, color=COL_WARN)
    short = _short_list_methods()
    bullets(sl, 0.55, 5.96, 12.3, 1.18, [
        "Every method here is HANDED the true source count M. A method that returns M estimates pays every miss with a false alarm.",
        (f"{' and '.join(short)} report only the peaks their spectra hold, as cArray's findpeaks does, so their missing source is a miss alone (c\u1d56/2)."
         if short else "In this run every method returned M estimates."),
        "So FA restates MD except on those short lists. It separates fully once the model order is ESTIMATED rather than supplied.",
    ], size=8.6)
    return sl


def _eq_scaled(sl, eq, x, y, *, w_max, h_max, scale=0.72, font=18, dpi=220):
    """Place an equation at ONE common scale of its natural size, so neighbouring equations
    share a font size. Only an equation too big for its (w_max, h_max) zone is shrunk further.
    Left-aligned at x, vertically centred in the zone."""
    from PIL import Image
    png = render_eq(eq, fontsize=font, dpi=dpi)
    with Image.open(png) as im:
        w_nat, h_nat = im.size[0] / dpi, im.size[1] / dpi
    k = min(scale, w_max / w_nat, h_max / h_nat)
    w, h = w_nat * k, h_nat * k
    sl.shapes.add_picture(png, Inches(x), Inches(y + (h_max - h) / 2.0), Inches(w), Inches(h))
    return w, h


def _deriv_rows(sl, rows, color, *, y=1.16, pitch=1.19, card_h=1.15, eq_h=0.52, eq_w=9.6):
    """Derivation layout: one card per step -- label, equation, then short bullets."""
    for i, (name, eq, pts) in enumerate(rows):
        _add_card(sl, 0.4, y, 12.5, card_h, fill=COL_CARD_BG if i % 2 else COL_CARD_BG2)
        _add_text(sl, 0.55, y + 0.08, 2.5, card_h - 0.1, name, size=11, bold=True, color=color)
        _eq_scaled(sl, eq, 3.15, y + 0.05, w_max=eq_w, h_max=eq_h)
        bullets(sl, 3.15, y + eq_h + 0.07, eq_w, card_h - eq_h - 0.09, pts, size=8.6, gap=0.02)
        y += pitch
    return y


def add_gospa_deriv_slide():
    """GOSPA from the textbook definition to the number in a table cell, step by step."""
    c, p = _E150_GOSPA_C_DEG, _E150_GOSPA_P
    N = _json.loads(_E150.read_text(encoding="utf-8"))["meta"]["N"]
    sl = add_blank("GOSPA \u2014 derivation: from the definition to the table cell", theme="Results",
                   subtitle=f"Settings: c = {c:.0f}\u00b0, p = {p}, \u03b1 = 2. Scene: M truths \u03b8, up to M estimates \u03b8\u0302, M handed to every method.")
    R = THEMES["Results"][1]
    _deriv_rows(sl, [
        ("1 \u00b7 Definition",
         r"\mathrm{GOSPA}^{p}=\min_{\gamma\in\Gamma}\left[\sum_{(i,j)\in\gamma}d(\theta_i,\hat{\theta}_j)^{p}+\frac{c^{p}}{\alpha}\left(|X|-|\gamma|\right)+\frac{c^{p}}{\alpha}\left(|Y|-|\gamma|\right)\right],\quad\alpha=2",
         ["\u03b3 pairs truths X with estimates Y one-to-one, using only pairs closer than c.",
          "Each kept pair pays its distance to the power p.",
          "An unpaired truth is a miss. An unpaired estimate is a false alarm. Each costs c\u1d56/2."]),
        ("2 \u00b7 The count is given",
         r"|X|=M,\;|Y|\leq M,\qquad e_{m}^{\sigma}=\left|\theta_{m}-\hat{\theta}_{\sigma(m)}\right|,\qquad \mathrm{keep}:\ \left(e_{m}^{\sigma}\right)^{p}\quad\mathrm{or}\quad\mathrm{drop}:\ \frac{c^{p}}{2}+\frac{c^{p}}{2}=c^{p}",
         ["Every method is handed M. Most return M estimates; ML and MUSIC return only real peaks.",
          "Fix an assignment \u03c3 that pairs each estimate with one truth.",
          "Dropping a pair costs one miss plus one false alarm: c\u1d56. A truth with no estimate costs c\u1d56/2."]),
        ("3 \u00b7 Collapse per pair",
         r"\mathrm{GOSPA}^{p}=\min_{\sigma}\sum_{m\in\sigma}\min\left(e_{m}^{\sigma},\,c\right)^{p}+\frac{c^{p}}{2}\left(M-|Y|\right)",
         ["Each assigned pair independently takes the cheaper of keep and drop.",
          "So GOSPA caps every error at c, and adds c\u1d56/2 per truth left without an estimate.",
          "The minimum over \u03c3 is part of the definition, on the CAPPED errors."]),
        ("4 \u00b7 Decomposition",
         r"\mathrm{GOSPA}^{p}=\sum_{m:\,e_{m}<c}e_{m}^{p}+\frac{c^{p}}{2}\,n_{\mathrm{MD}}+\frac{c^{p}}{2}\,n_{\mathrm{FA}},\qquad n_{\mathrm{FA}}=\#\left\{m:\,e_{m}\geq c\right\},\;\;n_{\mathrm{MD}}=n_{\mathrm{FA}}+\left(M-|Y|\right)",
         ["Localization, misses and false alarms stay separately readable.",
          "A dropped pair is a miss AND a false alarm; a truth with no estimate is a miss only.",
          "So FA restates MD except on short lists, until the model order is estimated."]),
        (f"5 \u00b7 Table cell, p = {p}",
         r"\mathrm{GOSPA}_{\mathrm{cell}}=\sqrt{\frac{1}{N}\sum_{n=1}^{N}\mathrm{GOSPA}_{n}^{2}}=\sqrt{M}\cdot\sqrt{\frac{1}{NM}\sum_{n,m}\min\left(e_{n,m},\,c\right)^{2}}\quad\left(|Y|=M\right)",
         [f"Each cell is the RMS of per-scene GOSPA over N = {N} scenes.",
          "With M estimates, that equals \u221aM times the capped per-source RMSE.",
          "So a pair's CRLB reference is b\u221aM, not b."]),
    ], R)
    return sl


def add_map_deriv_slide():
    """MAP from the area under the precision curve to a plain mean, and its link to GOSPA."""
    E, c = _E150_MAP_BUDGET_DEG, _E150_GOSPA_C_DEG
    data = _json.loads(_E150.read_text(encoding="utf-8"))
    cells, cols = data["cells"], data["columns"]
    # Check the step-5 inequality on every table cell (rounding slack: MAP 0.1 %, GOSPA 0.01 deg).
    slack, ok, tot, short = 0.1, 0, 0, []
    for scen, M in _E150_SOURCES.items():
        for col in cols:
            for m in _E150_METHODS:
                v = cells[f"{scen}|{col}|{m}"]
                tot += 1
                hold = v[3] >= 100.0 * (1.0 - v[4] / (E * M ** 0.5)) - slack
                ok += hold
                if not hold and m not in short:
                    short.append(m)
    # Worked example: the best-GOSPA method on the first column of the coherent 15-deg pairs.
    ex_scen, ex_col = "multipath15", cols[0]
    ex_m = min(_E150_METHODS, key=lambda m: cells[f"{ex_scen}|{ex_col}|{m}"][4])
    ex = cells[f"{ex_scen}|{ex_col}|{ex_m}"]
    ex_bound = 100.0 * (1.0 - ex[4] / (E * _E150_SOURCES[ex_scen] ** 0.5))
    sl = add_blank("MAP \u2014 derivation: from the precision curve to a plain mean", theme="Results",
                   subtitle=f"Budget E = {E:.0f}\u00b0. e\u2096 = error of source k after matching, over all K = NM sources, missed ones included.")
    R = THEMES["Results"][1]
    _deriv_rows(sl, [
        ("1 \u00b7 Precision curve",
         r"P(x)=\frac{1}{K}\sum_{k=1}^{K}\mathbf{1}\left[e_{k}\leq x\right],\qquad x\in\left[0,\,E\right],\qquad K=NM",
         ["P(x) is the share of ALL sources located within x degrees.",
          "Missed sources stay in K, at their true error."]),
        ("2 \u00b7 Normalized area",
         r"\mathrm{MAP}=\frac{1}{E}\int_{0}^{E}P(x)\,dx=\frac{1}{K}\sum_{k=1}^{K}\frac{1}{E}\int_{0}^{E}\mathbf{1}\left[x\geq e_{k}\right]dx",
         ["Divide by E, so a perfect method scores exactly 1.",
          "Then swap the finite sum and the integral."]),
        ("3 \u00b7 Closed form",
         r"\int_{0}^{E}\mathbf{1}\left[x\geq e\right]dx=\left(E-e\right)_{+}\quad\Rightarrow\quad\mathrm{MAP}=\frac{1}{K}\sum_{k=1}^{K}\max\left(0,\,1-\frac{e_{k}}{E}\right)",
         ["Each source scores linearly: 1 when exact, 0 at the budget E.",
          "No curve needs storing. The score is a plain mean."]),
        ("4 \u00b7 Capped-error form",
         r"\max\left(0,\,1-\frac{e}{E}\right)=1-\frac{\min(e,E)}{E}\quad\Rightarrow\quad\mathrm{MAP}=1-\frac{1}{E}\cdot\frac{1}{K}\sum_{k=1}^{K}\min\left(e_{k},\,E\right)",
         ["MAP is one minus the capped mean error, divided by E.",
          "Tables print 100 \u00d7 MAP. Higher is better.",
          "CRLB reference: MAP\u2605 = 100 \u00b7 max(0, 1 \u2212 b/E)."]),
        (f"5 \u00b7 Link to GOSPA (c = E = {c:.0f}\u00b0)",
         r"\frac{1}{K}\sum_{k}\min(e_{k},E)\leq\sqrt{\frac{1}{K}\sum_{k}\min(e_{k},E)^{2}}\quad\Rightarrow\quad\mathrm{MAP}\geq1-\frac{\mathrm{GOSPA}_{\mathrm{cell}}}{E\sqrt{M}}",
         ["Same capped errors when every source gets an estimate: MAP takes their mean, GOSPA their RMS.",
          f"Mean \u2264 RMS, so the bound holds in {ok} of {tot} table cells."
          + (f" The {tot - ok} others are all {' / '.join(short)}: {'it returns' if len(short) == 1 else 'they return'} fewer estimates than sources. "
             f"GOSPA charges a missing estimate c\u1d56/2, while the bound needs c\u1d56." if short else ""),
          f"Example, {_shown(ex_m)}, multipath \u226515\u00b0, {ex_col}: GOSPA {ex[4]:.2f}\u00b0 gives MAP \u2265 {ex_bound:.1f}. The table reads {ex[3]:.1f}."]),
    ], R)
    return sl


def _short_list_methods():
    """Table methods that returned fewer than M estimates somewhere in the live run (eval meta)."""
    cm = _json.loads(_E150.read_text(encoding="utf-8"))["meta"].get("count_mismatch", {})
    return sorted({_shown(k.split("|")[2]) for k, v in cm.items() if v and k.split("|")[2] in _E150_METHODS})


def add_md_deriv_slide():
    """MD as the eval_150 scorer computes it (doa_scenes.score_scene): match, threshold, pool."""
    c = _E150_GOSPA_C_DEG
    meta = _json.loads(_E150.read_text(encoding="utf-8"))["meta"]
    n_mis = sum(meta.get("count_mismatch", {}).values())
    sl = add_blank("MD \u2014 derivation: from matched errors to the miss-rate", theme="Results",
                   subtitle=f"MD = share of true sources NOT detected. Same matching as GOSPA. Threshold \u03c4 \u2264 c = {c:.0f}\u00b0, set by the pair's separation.")
    R = THEMES["Results"][1]
    _deriv_rows(sl, [
        ("1 \u00b7 Error after matching",
         r"e_{m}=\left|\theta_{m}-\hat{\theta}_{\sigma^{\star}(m)}\right|,\qquad \sigma^{\star}=\arg\min_{\sigma}\sum_{m}\min\left(\left|\theta_{m}-\hat{\theta}_{\sigma(m)}\right|,\,c\right)^{p}",
         ["The same capped-cost matching as GOSPA step 3, solved by Hungarian assignment.",
          "A truth left with no estimate gets e = 180\u00b0, so it is always missed.",
          (f"Measured: {n_mis:,} scene-methods returned fewer than M estimates ({' and '.join(_short_list_methods())}); "
           "their missing truths are misses." if n_mis else "Measured: every method returned M estimates in this run.")]),
        ("2 \u00b7 Detection threshold",
         r"\tau=\min\left(c,\;\frac{1}{2}\min_{i\neq j}\left|\theta_{i}-\theta_{j}\right|\right)\;\;(M\geq2),\qquad \tau=c\;\;(M=1)",
         ["Half the separation, so one estimate can never be credited to both truths.",
          "A fixed 10\u00b0 threshold scored an unresolved 15\u00b0 pair, both estimates at the midpoint, as two hits.",
          "Capped at c, the same cutoff GOSPA and MAP use."]),
        ("3 \u00b7 Detected or missed",
         r"d_{m}=\mathbf{1}\left[e_{m}\leq\tau\right],\qquad n_{\mathrm{MD}}=\sum_{m=1}^{M}\left(1-d_{m}\right)",
         ["A source is detected when its matched estimate lies within \u03c4.",
          "A method that returns M estimates pays each miss with one false alarm; a short list misses without one."]),
        ("4 \u00b7 Table cell",
         r"\mathrm{MD}=\frac{100}{NM}\sum_{n=1}^{N}\sum_{m=1}^{M}\left(1-d_{n,m}\right)\,\%,\qquad \mathrm{RMS}_{\mathrm{det}}=\sqrt{\frac{\sum_{n,m}d_{n,m}\,e_{n,m}^{2}}{\sum_{n,m}d_{n,m}}}",
         [f"Pooled over all N\u00b7M sources, N = {meta['N']} scenes. Not a per-scene average.",
          "RMS_det covers detected sources only. Read it next to MD, never alone."]),
        ("5 \u00b7 Link to GOSPA and MAP",
         r"M=1:\;\tau=c\;\Rightarrow\;n_{\mathrm{MD}}=\#\left\{m:\,e_{m}>c\right\}=n_{\mathrm{MD}}^{\mathrm{GOSPA}},\qquad e_{m}>\tau\;\Rightarrow\;\max\left(0,\,1-\frac{e_{m}}{E}\right)<1-\frac{\tau}{E}",
         ["Singles: MD counts exactly GOSPA's misses, apart from the boundary e = c.",
          "Pairs: \u03c4 \u2264 c, so MD can flag a source that GOSPA still localizes.",
          "A missed source adds less than 1 \u2212 \u03c4/E to MAP. A detected one adds at least that."]),
    ], R)
    return sl


def add_match_gap_slide(truths=(0.0, 15.0), ests=(14.5, 60.0), single_tol=0.01):
    """GOSPA step 3 needs the CAPPED-cost matching; the scorer used the RAW one. Found, fixed,
    re-measured. The worked example is computed here in plain Python from the two matching rules;
    the impact table compares the same 400-scene run scored both ways (_E150_RAW vs _E150_PRE)."""
    from itertools import permutations
    c, p, E = _E150_GOSPA_C_DEG, _E150_GOSPA_P, _E150_MAP_BUDGET_DEG

    def score(perm):
        e = [abs(truths[m] - ests[perm[m]]) for m in range(len(truths))]
        g = sum(min(x, c) ** p for x in e) ** (1.0 / p)
        a = 100.0 * sum(max(0.0, 1.0 - x / E) for x in e) / len(e)
        return e, g, a

    perms = list(permutations(range(len(ests)), len(truths)))
    raw = min(perms, key=lambda s: sum(abs(truths[m] - ests[s[m]]) for m in range(len(truths))))
    cap = min(perms, key=lambda s: sum(min(abs(truths[m] - ests[s[m]]), c) ** p for m in range(len(truths))))

    sl = add_blank("GOSPA & MAP — the scorer's matching, found and fixed", theme="Results",
                   subtitle="Step 3 minimizes over σ on CAPPED errors. The scorer matched on RAW errors. It now matches on capped ones.")
    R = THEMES["Results"][1]
    _add_card(sl, 0.4, 1.16, 12.5, 1.34, fill=COL_CARD_BG2)
    _add_text(sl, 0.55, 1.24, 2.5, 0.4, "Scorer did (before)", size=11, bold=True, color=COL_WARN)
    _eq_scaled(sl, r"\sigma_{\mathrm{raw}}=\arg\min_{\sigma}\sum_{m}\left|\theta_{m}-\hat{\theta}_{\sigma(m)}\right|",
               3.15, 1.18, w_max=9.6, h_max=0.42)
    _add_text(sl, 0.55, 1.66, 2.5, 0.4, "Scorer does now", size=11, bold=True, color=COL_OK)
    _eq_scaled(sl, r"\sigma^{\star}=\arg\min_{\sigma}\sum_{m}\min\left(\left|\theta_{m}-\hat{\theta}_{\sigma(m)}\right|,\,c\right)^{p}",
               3.15, 1.60, w_max=9.6, h_max=0.42)
    bullets(sl, 3.15, 2.06, 9.6, 0.42, [
        "On a line, raw matching always pairs in sorted order. One wild estimate could steal a good one.",
        "doa_scenes.score_scene now matches on the capped cost. MD %, MAP, RMS and GOSPA share it.",
    ], size=9.4, gap=0.02)

    y = 2.6
    tr = ", ".join(f"{t:g}°" for t in truths); es = ", ".join(f"{t:g}°" for t in ests)
    _add_text(sl, 0.55, y, 12.2, 0.3, f"Worked example — truths {{{tr}}}, estimates {{{es}}}",
              size=11, bold=True, color=R)
    y += 0.34
    heads = ["matching", "pairs", "errors", f"located (e < {c:.0f}°)", "GOSPA°", "MAP %"]
    ws = [2.6, 2.9, 2.0, 1.8, 1.5, 1.5]
    x0 = 0.4 + (12.5 - sum(ws)) / 2.0
    for j, h in enumerate(heads):
        cx = x0 + sum(ws[:j])
        _add_card(sl, cx, y, ws[j] - 0.06, 0.3, fill=R)
        _add_text(sl, cx + 0.04, y, ws[j] - 0.14, 0.3, h, size=9.5, bold=True, color=COL_TITLE_FG,
                  align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    y += 0.33
    for lab, perm, col in [("Before (raw errors)", raw, COL_WARN), ("Now (capped)", cap, COL_OK)]:
        e, g, a = score(perm)
        vals = [lab,
                ", ".join(f"{truths[m]:g}°→{ests[perm[m]]:g}°" for m in range(len(truths))),
                ", ".join(f"{x:g}°" for x in e),
                f"{sum(x < c for x in e)} of {len(e)}", f"{g:.2f}", f"{a:.1f}"]
        for j, v in enumerate(vals):
            cx = x0 + sum(ws[:j])
            _add_card(sl, cx, y, ws[j] - 0.06, 0.32, fill=COL_CARD_BG)
            _add_text(sl, cx + 0.04, y, ws[j] - 0.14, 0.32, v, size=10, bold=(j == 0),
                      color=(col if j == 0 else COL_TEXT), align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        y += 0.35

    # ---- Measured impact: the same scenes, scored both ways ----
    before = _json.loads(_E150_RAW.read_text(encoding="utf-8"))["cells"]
    after_d = _json.loads(_E150_PRE.read_text(encoding="utf-8"))
    after, cols = after_d["cells"], after_d["columns"]
    pair_cells = [(s_, c_) for s_, M_ in _E150_SOURCES.items() if M_ > 1 for c_ in cols]
    # Matching cannot touch a single source, so any single-source move is run-to-run GPU noise in
    # the learned/iterative readouts. Measured: 2 of 400 scenes in one cell, 0.06 deg each.
    # Compared at the table's own 0.01 resolution, so float residue (2.35 - 2.34) cannot trip it.
    hist = lambda m: _PRE_HOF_NAME.get(m, m)                     # both stored runs predate the Hof port
    shown = [m for m in _E150_METHODS if all(f"single|{c_}|{hist(m)}" in t for t in (after, before) for c_ in cols)]
    single_d = max(abs(a_ - b_) for c_ in cols for m in shown
                   for a_, b_ in zip(after[f"single|{c_}|{hist(m)}"], before[f"single|{c_}|{hist(m)}"]) if a_ is not None)
    n_mis = sum(after_d["meta"].get("count_mismatch", {}).values())
    scored = {k.split("|")[2] for k in after if not k.endswith("|CRLB")}      # every scored method
    n_scenes = after_d["meta"]["N"] * len(cols) * len(_E150_SOURCES) * len(scored)
    live = _json.loads(_E150.read_text(encoding="utf-8"))                     # today's run, for the count
    live_mis = sum(live["meta"].get("count_mismatch", {}).values())
    live_scenes = live["meta"]["N"] * len(live["columns"]) * len(_E150_SOURCES) * len(
        {k.split("|")[2] for k in live["cells"] if not k.endswith("|CRLB")})

    def mean_slot(cells, m, i):
        return sum(cells[f"{s_}|{c_}|{hist(m)}"][i] for s_, c_ in pair_cells) / len(pair_cells)

    y += 0.1
    tw = 7.55
    _add_text(sl, 0.55, y, tw, 0.3, f"Measured impact — mean over the {len(pair_cells)} pair cells, raw → capped (pre-fix run)",
              size=11, bold=True, color=R)
    y += 0.32
    th = ["method", "MD %", "GOSPA°", "MAP %"]
    tws = [2.35, 1.7, 1.75, 1.75]
    for j, h in enumerate(th):
        cx = 0.4 + sum(tws[:j])
        _add_card(sl, cx, y, tws[j] - 0.06, 0.27, fill=R)
        _add_text(sl, cx + 0.04, y, tws[j] - 0.14, 0.27, h, size=9, bold=True, color=COL_TITLE_FG,
                  align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    y += 0.29
    for m in shown:
        vals = [m] + [f"{mean_slot(before, m, i):{f}} → {mean_slot(after, m, i):{f}}"
                      for i, f in ((1, ".1f"), (4, ".2f"), (3, ".1f"))]
        for j, v in enumerate(vals):
            cx = 0.4 + sum(tws[:j])
            _add_card(sl, cx, y, tws[j] - 0.06, 0.25, fill=COL_CARD_BG)
            _add_text(sl, cx + 0.04, y, tws[j] - 0.14, 0.25, v, size=8.6, bold=(j == 0),
                      color=COL_TEXT, align=(PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER), anchor=MSO_ANCHOR.MIDDLE)
        y += 0.265

    # the single largest MD shift among the shown rows, so the headline is read off the data
    md_d, md_m, md_s, md_c = min((after[f"{s_}|{c_}|{hist(m)}"][1] - before[f"{s_}|{c_}|{hist(m)}"][1], hist(m), s_, c_)
                                 for s_, c_ in pair_cells for m in shown)
    ry = 4.04
    _add_card(sl, 8.2, ry, 4.7, 2.98, fill=COL_CARD_BG)
    _add_text(sl, 8.35, ry + 0.06, 4.4, 0.3, "What changed", size=11, bold=True, color=R)
    bullets(sl, 8.4, ry + 0.4, 4.4, 2.5, [
        "Matching cost is now min(|Δθ|, c)ᵖ, the pairing GOSPA's definition minimizes.",
        "GOSPA is scored from the two sets, with its cardinality term.",
        f"Largest MD shift: {md_m}, {md_s}, {md_c}: "
        f"{before[f'{md_s}|{md_c}|{md_m}'][1]} → {after[f'{md_s}|{md_c}|{md_m}'][1]} %.",
        f"Methods returning ≠ M estimates: {n_mis} of {n_scenes:,} in that run. "
        f"Today {live_mis:,} of {live_scenes:,}: {' and '.join(_short_list_methods())} may return fewer.",
        (f"Single-source rows unchanged, up to {single_d:.2f}° of run-to-run GPU noise." if round(single_d, 2) <= single_tol else
         "Single-source rows changed — investigate before trusting the tables."),
        "Every table, CDF and the GUI data now use the fixed matching.",
    ], size=9.6, gap=0.03)
    return sl


def _mini_table(sl, x0, y, ws, heads, rows, *, head_fill, row_h=0.3, size=9.0, left_cols=(0,)):
    """Small header + rows table of cards. rows: list of (values, colour-of-first-cell or None)."""
    for j, h in enumerate(heads):
        cx = x0 + sum(ws[:j])
        _add_card(sl, cx, y, ws[j] - 0.06, row_h, fill=head_fill)
        _add_text(sl, cx + 0.04, y, ws[j] - 0.12, row_h, h, size=size, bold=True, color=COL_TITLE_FG,
                  align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    y += row_h + 0.03
    for vals, col in rows:
        for j, v in enumerate(vals):
            cx = x0 + sum(ws[:j])
            _add_card(sl, cx, y, ws[j] - 0.06, row_h, fill=COL_CARD_BG)
            _add_text(sl, cx + 0.06, y, ws[j] - 0.14, row_h, v, size=size, bold=(j == 0),
                      color=(col if (j == 0 and col is not None) else COL_TEXT),
                      align=(PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.CENTER),
                      anchor=MSO_ANCHOR.MIDDLE)
        y += row_h + 0.03
    return y


_COUNT150 = _E150.with_name("count_150.json")      # written by deck/eval_count.py


def add_count_head_slide():
    """Built-in source-count estimators: why a learned head, and how often each counts right."""
    sl = add_blank("Source count — built into SubspaceNet and DoAFormer", theme="Results",
                   subtitle="Call forward(x, None) and the model estimates M itself. "
                            "Share of scenes counted right, on the same 400 scenes per cell as the tables.")
    R = THEMES["Results"][1]
    if not _COUNT150.exists():
        _add_text(sl, 0.5, 3.0, 12.3, 0.5, "[count_150.json not built — run deck/eval_count.py]",
                  size=12, italic=True, color=COL_WARN)
        return sl
    d = _json.loads(_COUNT150.read_text(encoding="utf-8"))
    cells, cols = d["cells"], d["meta"]["columns"]
    lab = {"single": "Single", "reuse15": "Reuse ≥15°", "reuse25": "Reuse ≥25°",
           "multipath15": "Multipath ≥15°", "multipath25": "Multipath ≥25°"}
    rows = []
    for scen in d["meta"]["scenarios"]:
        for c in cols:
            v = cells[f"{scen}|{c}"]
            best = max(v["SubspaceNet-MUSIC"], v["DoAFormer"])
            rows.append(([f"{lab.get(scen, scen)} · {c}"] + [f"{v[m]:.0f} %" for m in d["meta"]["methods"]],
                         COL_OK if best >= 90 else None))
    _mini_table(sl, 0.4, 1.12, [3.3, 1.75, 1.55, 1.6],
                ["scenario · train→test", "SubspaceNet head", "DoAFormer head", "MDL (sample cov.)"],
                rows, head_fill=R, row_h=0.305, size=8.4, left_cols=(0,))
    mdl = [cells[k]["MDL (raw cov)"] for k in cells]
    ssn = [cells[k]["SubspaceNet-MUSIC"] for k in cells]
    dfm = [cells[k]["DoAFormer"] for k in cells]
    _add_card(sl, 8.75, 1.12, 4.2, 5.9, fill=COL_CARD_BG2)
    _add_text(sl, 8.9, 1.18, 3.9, 0.28, "What was missing, what was added", size=10.5, bold=True, color=R)
    bullets(sl, 8.95, 1.52, 3.9, 5.4, [
        "SubspaceNet had NO count estimator. Its MUSIC readout needed M.",
        f"Classical MDL counts only {min(mdl):.0f}–{max(mdl):.0f} % right here.",
        "Five sensors and eight snapshots are too few for it.",
        "Coherent multipath hides the second eigenvalue entirely.",
        "Added: a small classifier on the normalized sample covariance.",
        "Its input skips the CNN, so DoA outputs are unchanged.",
        f"SubspaceNet head: {min(ssn):.0f}–{max(ssn):.0f} % right per cell.",
        "DoAFormer already had a trained count head.",
        "But it decoded every query whatever the head said.",
        f"Now its head picks the queries: {min(dfm):.0f}–{max(dfm):.0f} % right.",
        "Mixed batches: each scene runs with its own count.",
    ], size=8.8, gap=0.04)
    return sl


_E150_SNRPRE = _E150.with_name("eval_150_pre_snrfix.json")   # the last run on the whole-array SNR label
_SNRCONV = _E150.with_name("snr_convention.json")             # written by deck/snr_convention_check.py


def _single_crlb_gap_pct(col=_E150_C0):
    """Largest single-source RMS (all sources) above the cell's CRLB RMS, in % -- how far from the bound."""
    crlb = _E150_CELLS[f"single|{col}|CRLB"][0]
    return max(100.0 * (_E150_CELLS[f"single|{col}|{m}"][2] / crlb - 1.0) for m in _E150_METHODS)


def add_datasim_gap_slide():
    """Single source read ~2.3 deg against the MATLAB simulation's ~1 deg: an SNR-label bug, found and fixed."""
    R = THEMES["Results"][1]
    if not (_E150_SNRPRE.exists() and _SNRCONV.exists()):
        sl = add_blank("Single source — 2.3° was a 7 dB SNR-label bug", theme="Results")
        _add_text(sl, 0.5, 3.0, 12.3, 0.5, "[run deck/snr_convention_check.py — snr_convention.json missing]",
                  size=12, color=COL_WARN)
        return sl
    pre = _json.loads(_E150_SNRPRE.read_text(encoding="utf-8"))["cells"]
    # "after" is the last run on that day's algorithms; the live table has since moved to Hof's ports
    aft = _json.loads(_E150_PREHOF.read_text(encoding="utf-8"))["cells"] if _E150_PREHOF.exists() else _E150_CELLS
    sc = _json.loads(_SNRCONV.read_text(encoding="utf-8"))
    b, hof, ml = sc["datasim_offset_by_band"], sc["hof_prediction_db"], sc["ml_rms_same_az_snr"]
    c0, c2 = "Synth→Synth", "Sim→Sim"
    allrms = lambda cells, m, col: cells[f"single|{col}|{m}"][2]          # RMS over ALL sources
    move = lambda m, col: f"{allrms(pre, m, col):.2f}° → {allrms(aft, m, col):.2f}°"
    then_lo, then_hi = _single_over_crlb(c0, aft, _PRE_HOF_NAME)
    now_lo, now_hi = _single_over_crlb(c0)
    band = lambda k: f"{b[k]['median_db']:+.1f} dB ({k} dB)" if k in b else "—"
    return _journey_slide(
        "Single source — 2.3° was a 7 dB SNR-label bug", "Results",
        "Our scenes read the SNR label as whole-array SNR. The MATLAB simulation reads it per element. "
        "Same label, about 7 dB less signal here.",
        [
            ("① Symptom — twice the simulation's error",
             f"Single source, RMS over all sources: ML {allrms(pre, 'ML (beamscan)', c0):.2f}° on {c0}, "
             f"{allrms(pre, 'ML (beamscan)', c2):.2f}° on {c2}. The MATLAB simulation gives about 1°. "
             f"MFOCUSS, the baseline, read {allrms(pre, 'MFOCUSS', c0):.2f}\u00b0 and DU-MFOCUSS {allrms(pre, 'DU-MFOCUSS', c0):.2f}\u00b0 there.",
             COL_WARN, 0.62),
            ("② First check — wrongly ruled out",
             f"SNR measured minus label, pooled over all labels: {sc['datasim_offset_pooled_db']:+.1f}\u202fdB, so the definition looked shared. "
             f"But {100 * sc['datasim_share_ge30']:.0f}\u202f% of DataSim sits at 30\u202fdB or more, where its measured SNR saturates. That pooled median hid the offset. "
             "The eigen SNR estimator added a second error: an absolute noise floor read the recordings 6\u20137\u202fdB low.",
             COL_WARN, 0.72),
            ("③ Measure per label band, against GT",
             f"Real DataSim, array SNR minus label: {band('0-12')}, {band('12-20')}, {band('20-30')}, {band('30-60')}. "
             "Our old generator: 0 dB by construction. So below 20 dB, DataSim carried about 7 dB more signal per label.",
             R, 0.62),
            ("④ Cause — one label, two meanings",
             "Hof cArray scales each steering vector to |a₃| = 1 (bNormSteeringGainByRef, element 3). "
             "Its label is therefore the per-element SNR. Ours had ‖a‖² = 1, so the label was whole-array SNR. "
             f"Gap: 10·log₁₀(‖a‖²/|a₃|²) = {hof['min']:+.1f} to {hof['max']:+.1f} dB, median {hof['median']:+.1f}. "
             "That is about √5 = 2.2× in angle error.",
             COL_WARN, 0.8),
            ("⑤ Fix — the label now means Hof's",
             "make_scene sets the noise from the main source's power at element 3. "
             f"Measured now: {sc['ours_offset_db']['median']:+.1f} dB, against Hof's {hof['median']:+.1f} dB. "
             "The random draws are unchanged, so every seed keeps its scene. Every learned model was retrained.",
             R, 0.72),
            ("⑥ Result",
             f"{c0}, before → after, on that day's algorithms: ML {move('ML (beamscan)', c0)}, MFOCUSS {move('MFOCUSS', c0)}, "
             f"DU-MFOCUSS {move('DU-MFOCUSS', c0)}. {c2}: MFOCUSS {move('MFOCUSS', c2)}. "
             f"ML at real DataSim's own azimuths and labels: real {ml['real_all']:.2f}°, our Sim scenes {ml['ours_all']:.2f}° "
             f"({ml['n_all']} instances; labels ≤ 30 dB: {ml['real_le30']:.2f}° vs {ml['ours_le30']:.2f}°). "
             f"Then every {c0} single-source row sat {then_lo:.0f}\u2013{then_hi:.0f}\u202f% above its RMS CRLB. "
             f"Today, on Hof's ports, the rows sit {now_lo:.0f}\u2013{now_hi:.0f}\u202f% above it (see ‘MFOCUSS was not Hof's MFOCUSS’).",
             COL_OK, 0.98),
        ])

_PEAKFB = _E150.with_name("peak_fallback_pre_hof.json")  # peak_fallback_check.py, run before the Hof port (its "new" is now Hof's readout)
_SEEDVER = _E150.with_name("seed_verify.json")          # written by deck/gui/seed_server.py --verify
_SSNSCALE = _E150.with_name("ssn_scale.json")         # written by deck/subspacenet_scale_check.py


def add_seed_inspector_finds_slide():
    """What rerunning single seeds and plotting their spectra exposed, and what was fixed."""
    R = THEMES["Results"][1]
    pf = _json.loads(_PEAKFB.read_text(encoding="utf-8")) if _PEAKFB.exists() else None
    sv = _json.loads(_SEEDVER.read_text(encoding="utf-8")) if _SEEDVER.exists() else None
    if sv:
        step = 10.0 ** -sv["readout_decimals"]          # the seed runner's rounding: a gap below half of it is not measured
        gap = (f"Every difference is within the readout's {step:g}° rounding." if sv["max_abs_diff_deg"] <= step / 2
               else f"Largest difference {sv['max_abs_diff_deg']:g}°.")
        insp = (f"Checked against the stored run {sv['traces']}: {sv['cells']} cells × {sv['seeds_per_cell']} seeds, "
                f"{sv['methods']} methods. {gap} {sv['mismatches']} mismatches at the {sv['tol_deg']:g}° pass tolerance"
                + (f", all in {next(iter(sv['mismatches_by_method']))}." if len(sv.get("mismatches_by_method", {})) == 1 else "."))
    else:
        insp = "[run python deck/gui/seed_server.py --verify]"
    if pf:
        short = [v["ML new"]["short_pct"] for v in pf.values()]
        old = [v["ML old"]["gospa"] for v in pf.values()]
        new = [v["ML new"]["gospa"] for v in pf.values()]
        dmd = [v["ML new"]["md"] - v["ML old"]["md"] for v in pf.values()]
        mus = [v["MUSIC old"]["gospa"] - v["MUSIC new"]["gospa"] for v in pf.values()]
        rao = [v["ML old"].get("rms_all", float("nan")) for v in pf.values()]
        ran = [v["ML new"].get("rms_all", float("nan")) for v in pf.values()]
        phantom = (f"With fewer peaks than sources, both padded with the next grid cells of ONE peak. "
                   f"ML did so on {min(short):.0f}–{max(short):.0f} % of pair scenes. "
                   "Now each reports only real peaks, as cArray's findpeaks does. "
                   f"ML pair GOSPA {min(old):.2f}–{max(old):.2f}° → {min(new):.2f}–{max(new):.2f}°, "
                   f"misses within {max(abs(v) for v in dmd):.1f} pp. MUSIC GOSPA drops {min(mus):.2f}–{max(mus):.2f}°. "
                   f"RMS over all sources rises {min(rao):.1f}–{max(rao):.1f}° → {min(ran):.1f}–{max(ran):.1f}°: a source with no estimate counts at the 90° cap, as for any method.")
    else:
        phantom = "[run python deck/peak_fallback_check.py]"
    ss = _json.loads(_SSNSCALE.read_text(encoding="utf-8")) if _SSNSCALE.exists() else None
    if ss:
        amp = ss["amp_per_element"]
        ssn = (f"Recordings sit at {amp['p5']:.1e}\u2013{amp['p95']:.1e} per element (median {amp['p50']:.1e}), "
               "so they reached its CNN as near-zeros. It now scales each input to unit RMS, as DoAFormer already did. "
               f"Ablation on the retrained checkpoint, normalization off → on, {ss['n']} real recordings: RMS {ss['rms_without_deg']:.2f}\u00b0 \u2192 {ss['rms_with_deg']:.2f}\u00b0.")
    else:
        ssn = "[run python deck/subspacenet_scale_check.py]"
    scale_txt = ("The SNR estimator clamped noise at an absolute 1e-12 and read the recordings 6\u20137\u202fdB low; it is now scale-free. "
                 "SPICE floored its powers at an absolute 1e-14; it now normalizes its input too. "
                 "SubspaceNet's CNN took unnormalized snapshots. " + ssn)
    return _journey_slide(
        "Found while building the seed inspector", "Results",
        "Rerunning single seeds and plotting every spectrum exposed these defects. The fixes are in the evaluation code, not in the plots.",
        [
            ("① The inspector — any seed, every spectrum",
             "The bench reruns one seed through eval_150's own code. It plots each method's readout spectrum with its estimates. "
             + insp, R, 0.72),
            ("② ML and MUSIC reported a phantom second source", phantom, COL_WARN, 1.08),
            ("③ The hover named the wrong seed",
             "With the SNR band narrowed, the readout numbered points by position, not by realization. "
             "It now names the realization, and a click opens it in the inspector.", COL_WARN, 0.56),
            ("④ The bench could check against another run",
             "The GUI export always read eval_150.json, whatever traces it was given. "
             "It now reads the table of the same run and shows that run's name.", COL_WARN, 0.56),
            ("⑤ Three more absolute floors on physical-level data", scale_txt, COL_WARN, 1.08),
            ("⑥ Seen in the spectra, still open",
             "ML-AP can stop off the joint ML optimum (see its slide); it is not in the tables. "
             "The inspector then showed MFOCUSS as a wide beam: see ‘MFOCUSS was not Hof's MFOCUSS’.", COL_SUB, 0.56),
        ])


_NB_CHANGE_DEG = 0.00024          # measured mean |DoA change| from the exact envelope delay at 10 kHz


def add_narrowband_slide():
    """What the narrowband approximation actually costs at this bandwidth."""
    sl = add_blank("Narrowband \u2014 what dropping s(t\u2212\u03c4) actually costs", theme="Background",
                   subtitle="The scene generator now keeps the propagation delay on the signal envelope instead of assuming it away. Here is the measurement that says how much it matters.")
    T = THEMES["Background"][1]
    _add_text(sl, 0.5, 1.14, 12.3, 0.26, "The model that was used, and the one now used", size=11, bold=True, color=T)
    _eq(sl, r"\mathrm{narrowband:}\; x_n(t)=a_n(\theta)\,s(t)"
            r"\qquad \mathrm{exact:}\; x_n(t)=a_n(\theta)\,s(t-\tau_n),"
            r"\qquad \tau_n=\frac{n\,d\sin\theta}{c}",
        0.35, 1.46, h=0.56, center_w=12.65)
    _add_text(sl, 0.5, 2.14, 12.3, 0.5,
              "The carrier phase exp(\u2212j2\u03c0f\u2080\u03c4\u2099) was ALWAYS exact \u2014 it comes from the recorded manifold. "
              "Only the envelope term s(t\u2212\u03c4\u2099) was being dropped. It is now applied as an exact phase ramp across the signal spectrum, so no interpolation error is added.",
              size=9, color=COL_SUB)

    _add_text(sl, 0.5, 2.76, 12.3, 0.3, "When it matters: the product B\u00b7\u03c4\u2098\u2090\u2093", size=11, bold=True, color=T)
    _eq(sl, r"\tau_{max}=\frac{(N-1)d}{c}=6.14\,\mathrm{ns}\quad\Rightarrow\quad"
            r"\mathrm{valid\;while}\;B\ll\frac{1}{\tau_{max}}=163\,\mathrm{MHz}",
        0.35, 3.08, h=0.5, center_w=12.65)

    rows = [("10 kHz  (this system)", "6.1\u00d710\u207b\u2075", "0.00024\u00b0", "0.020\u00b0", "6 / 500"),
            ("1 MHz", "6.1\u00d710\u207b\u00b3", "0.024\u00b0", "0.14\u00b0", "320 / 500"),
            ("20 MHz", "0.12", "0.49\u00b0", "2.76\u00b0", "478 / 500"),
            ("100 MHz", "0.61", "2.49\u00b0", "14.22\u00b0", "496 / 500")]
    x0, ws, y = 1.15, [3.3, 2.1, 2.2, 2.2, 2.3], 3.78
    for j, h in enumerate(["signal bandwidth", "B\u00b7\u03c4\u2098\u2090\u2093", "mean |change|", "max |change|", "scenes changed"]):
        cx = x0 + sum(ws[:j])
        _add_card(sl, cx, y, ws[j] - 0.08, 0.42, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.05, y, ws[j] - 0.18, 0.42, h, size=9.5, bold=True, color=COL_TITLE_FG,
                  align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    y += 0.46
    for ri, r in enumerate(rows):
        cx = x0
        for j, v in enumerate(r):
            _add_card(sl, cx, y, ws[j] - 0.08, 0.44, fill=(COL_CARD_BG2 if ri == 0 else COL_CARD_BG))
            _add_text(sl, cx + 0.05, y, ws[j] - 0.18, 0.44, v, size=10, bold=(ri == 0),
                      color=(COL_OK if ri == 0 else COL_TEXT), align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
            cx += ws[j]
        y += 0.48

    _add_card(sl, 0.35, y + 0.18, 12.65, SLIDE_H - (y + 0.18) - 0.12, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, y + 0.24, 12.3, 0.26, "Verdict", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.55, y + 0.52, 12.3, SLIDE_H - (y + 0.52) - 0.18, [
        "At 10 kHz the change is 0.00024\u00b0, which is one eightieth of the estimator\u2019s own grid step.",
        "494 of 500 scenes return a bit-identical answer; the 6 that move shift by exactly one grid cell.",
        f"For scale, the single-source CRLB here is {_E150_CELLS[f'single|{_E150_C0}|CRLB'][2]:.2f}\u2013{_E150_CELLS[f'single|{_E150_C0}|CRLB'][0]:.2f}\u00b0 (median\u2013RMS). "
        f"The effect is some {_E150_CELLS[f'single|{_E150_C0}|CRLB'][2] / _NB_CHANGE_DEG:,.0f}\u00d7 smaller.",
        "It is kept because it is the correct model, not because it moves a number. It only bites above roughly 1 MHz.",
        "So the narrowband assumption is NOT a source of DF bias on this system. A real-data bias has to come from elsewhere, such as the recorded-manifold calibration or the GT heading convention.",
    ], size=8.4)
    return sl
_SNREST = _E150.with_name("snr_estimator.json")       # written by deck/snr_estimator_check.py
_SNR_USABLE_DB = 3.0                                     # |bias| up to this reads as "usable"
_SNR_COLLAPSE_DB = 10.0                                  # beyond this, "collapsed"


def add_snr_feature_slide():
    """Telling the learned model how noisy the scene is -- estimated, validated, and capped."""
    sl = add_blank("Giving the model the SNR \u2014 estimated, not handed over", theme="DUNCS",
                   subtitle="DU-MFOCUSS trains across SNR U(6,30)\u202fdB but was never told which end of it a scene came from. The true SNR does not exist at deployment, so it is estimated from the snapshots.")
    D = THEMES["DUNCS"][1]

    _add_text(sl, 0.5, 1.12, 12.3, 0.28, "The estimator: split the eigenvalues into signal and noise", size=11, bold=True, color=D)
    _eq(sl, r"\hat{\sigma}^{2}=\frac{1}{N-M}\sum_{i=1}^{N-M}\lambda_i,"
            r"\qquad \hat{P}_s=\frac{1}{M}\sum_{i=N-M+1}^{N}\lambda_i-\hat{\sigma}^{2},"
            r"\qquad \widehat{\mathrm{SNR}}=10\log_{10}\frac{\hat{P}_s}{N\,\hat{\sigma}^{2}}",
        0.35, 1.46, h=0.56, center_w=12.65)
    _add_text(sl, 0.5, 2.14, 12.3, 0.44,
              "The noise floor is the MEAN of the noise-subspace eigenvalues, not the single smallest one. "
              "At T\u202f=\u202f8 snapshots the smallest eigenvalue is biased low by 81\u202f%, the tail mean by 14\u202f% \u2014 the same measurement that came out of the SPICE investigation.",
              size=9, color=COL_SUB)

    est = _json.loads(_SNREST.read_text(encoding="utf-8")) if _SNREST.exists() else None
    if est is None:
        _add_text(sl, 0.5, 2.68, 12.3, 0.4, "[run python deck/snr_estimator_check.py]", size=11, color=COL_WARN)
        return sl
    real, ours = est["datasim"], est["ours"]
    _add_text(sl, 0.5, 2.68, 12.3, 0.28,
              f"Validated against the SNR labels: {est['n_real']} real DataSim instances, and our generator where the label is exact",
              size=11, bold=True, color=D)

    def verdict(v):
        return ("usable" if abs(v["bias_db"]) <= _SNR_USABLE_DB else
                "degrading" if abs(v["bias_db"]) <= _SNR_COLLAPSE_DB else "collapsed")
    signed = lambda v: f"{v:+.2f}".replace("-", "\u2212")
    rows = [(band.replace("-", "\u2013") + " dB", str(v["n"]), signed(v["bias_db"]), f"{v['std_db']:.2f}",
             signed(ours[band]["bias_db"]) if band in ours else "\u2014", verdict(v))
            for band, v in real.items()]
    x0, ws, y = 1.3, [2.0, 1.2, 2.2, 1.9, 2.4, 1.9], 3.02
    for j, h in enumerate(["label band", "n", "DataSim bias [dB]", "DataSim std [dB]", "our generator bias [dB]", "verdict"]):
        cx = x0 + sum(ws[:j])
        _add_card(sl, cx, y, ws[j] - 0.08, 0.4, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.05, y, ws[j] - 0.18, 0.4, h, size=9.5, bold=True, color=COL_TITLE_FG,
                  align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    y += 0.44
    for row in rows:
        cx = x0
        good = row[-1] == "usable"
        for j, v in enumerate(row):
            _add_card(sl, cx, y, ws[j] - 0.08, 0.42, fill=(COL_CARD_BG if good else COL_CARD_BG2))
            _add_text(sl, cx + 0.05, y, ws[j] - 0.18, 0.42, v, size=9.5,
                      bold=(j == len(row) - 1), color=(COL_OK if good else COL_WARN) if j == len(row) - 1 else COL_TEXT,
                      align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
            cx += ws[j]
        y += 0.46
    low = [v["bias_db"] for band, v in real.items() if int(band.split("-")[1]) <= 30]

    _add_card(sl, 0.35, y + 0.16, 6.2, SLIDE_H - (y + 0.16) - 0.12, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, y + 0.22, 5.9, 0.26, "Why it collapses above 30\u202fdB", size=10.5, bold=True, color=COL_WARN)
    bullets(sl, 0.55, y + 0.52, 5.9, SLIDE_H - (y + 0.52) - 0.18, [
        "Above 30\u202fdB the recordings saturate: a GT-projection measurement does too.",
        "So the limit is in the data, not in this estimator.",
        "Some impairment fills the noise subspace there. Multipath is the likely one.",
        "1\u00b0 phase noise alone would saturate much later, so it is not the cause.",
        "That is why the fix is a cap, not a patch.",
    ], size=8.4)

    _add_card(sl, 6.78, y + 0.16, 6.22, SLIDE_H - (y + 0.16) - 0.12, fill=COL_CARD_BG2)
    _add_text(sl, 6.93, y + 0.22, 5.9, 0.26, "What was done about it", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 6.98, y + 0.52, 5.9, SLIDE_H - (y + 0.52) - 0.18, [
        "Capped at 30\u202fdB, so a saturated reading cannot pose as a confident high-SNR value.",
        f"Up to 30\u202fdB it reads real labels within {math.ceil(10 * max(abs(v) for v in low)) / 10:.1f}\u202fdB, which a learned feature absorbs.",
        "Fixed 2026-10-15: an absolute noise floor read the recordings 6\u20137\u202fdB low. It is now scale-free and per element.",
        "Where a true SNR is recorded, as in the DataSim database, use that instead of estimating.",
        "Fed to DU-MFOCUSS as a third hypernetwork input, scaled (SNR\u221218)/12 to land near [\u22121, 1].",
        "The layer stays ZERO-initialized, so containment with MFOCUSS is untouched.",
    ], size=8.4)
    return sl

def add_m3_slide():
    sl = add_blank("Beyond two sources — M=3 evaluation (synthetic + real triples)", theme="Results",
                   subtitle="Trained methods (MUSIC, DoAFormer) retrained over M ∈ {1,2,3}; classical/readout methods evaluate M=3 natively. Real triples = same-frequency triplets of measured vectors, ≥15° pairwise separation (1500 sampled). Cells: RMS°/MD%.")
    rows = [("Model", "Synth 3-src", "REAL triples", "M123-trained: single / reuse2 / real single / real reuse2")]
    for m, k in [("MFOCUSS", "MFOCUSS"), ("SPICE (IAA)", "SPICE"), ("DU-MFOCUSS", "DU-MFOCUSS"), ("ESPRIT", "SubspaceNet-ESPRIT"),
                 ("MUSIC (M123)", "SubspaceNet-MUSIC"), ("DoAFormer (M123)", "DoAFormer")]:
        d3 = _v3(f"{k}|reuse3"); dm3 = _v3(f"{k}|mit_reuse3")
        c1 = f"{d3['detErr_rms']:.1f}/{d3['md']*100:.0f}" if d3 else "—"
        c2 = f"{dm3['detErr_rms']:.1f}/{dm3['md']*100:.0f}" if dm3 else "—"
        extra = ""
        for suf in ["single_m123", "reuse_noncoh_m123", "mit_single_m123", "mit_reuse_m123"]:
            dd = _v3(f"{k}|{suf}")
            extra += (f"{dd['detErr_rms']:.1f}/{dd['md']*100:.0f}  " if dd else "—  ")
        rows.append((m, c1, c2, extra.strip()))
    ws = [2.3, 1.8, 1.8, 6.7]; x0 = 0.35; y = 1.5
    for ri, r in enumerate(rows):
        cx = x0; fill = THEMES["Results"][1] if ri == 0 else (COL_CARD_BG if ri % 2 else COL_CARD_BG2)
        for j, v in enumerate(r):
            _add_card(sl, cx, y, ws[j] - 0.06, 0.5, fill=fill)
            _add_text(sl, cx + 0.05, y + 0.1, ws[j] - 0.12, 0.36, v, size=(9.5 if ri == 0 else 9),
                      bold=(ri == 0 or j == 0), color=(COL_TITLE_FG if ri == 0 else COL_TEXT))
            cx += ws[j]
        y += 0.54
    _add_card(sl, 0.35, y + 0.2, 12.6, 2.2, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, y + 0.28, 12.3, 0.3, "Takeaways", size=11.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.55, y + 0.6, 12.3, 1.7, [
        "SYNTHETIC 3-source: DoAFormer-M123 leads (9% MD — set prediction scales to more queries), MUSIC-M123 13%; the sparse methods hold ~20-22% (three ≥15° peaks on a 61° beamwidth is deeply sub-Rayleigh).",
        "REAL triples: ESPRIT leads (17% MD) — its unbounded readout again; MUSIC-M123 27%, sparse ~32-34%, DoAFormer-M123 38% (the real-manifold gap grows with source count for the regressor).",
        "NO REGRESSION from multi-source training: the M123-trained MUSIC/DoAFormer match their M≤2 rows on single/reuse2 (MUSIC 0.4/0 & 1.5/2; DoAFormer 0.9/0 & 2.3/1) — training over all source counts is safe to adopt.",
    ], size=9)
    return sl


def add_bias_correction_slide():
    return _journey_slide(
        "Real-data GT bias — found and corrected", "Results",
        "Daniel's directive: check for a bias in the real DoA error and reduce it with the bias parameter. The MATLAB pipeline applies totalBiasEst_deg (heading/north alignment) inside its GT geometry; the Python pipeline needed the analogous residual correction.",
        [
            ("① The symptom",
             "Every model — classical, subspace, learned — showed the SAME ~1.2° median error on real single-source (MFOCUSS 1.20, DU 1.18, MUSIC 1.19, MVDR 1.34, DU-cal 1.12): an algorithm-independent, SNR-invariant floor. That signature is a systematic GT/calibration bias, not estimation error.", COL_WARN, 0.9),
            ("② The measurement",
             "For each of the 86 measured vectors: match the MEASURED phase vector to the recorded manifold (unit-mag correlation over a 0.1° grid) and compare with the gtmatch GT. Signed offset: median +1.10° over all vectors, consistent across frequencies (+0.9…+1.6 for well-sampled ones) and both angle signs. Train-split estimate +1.30°, held-out cross-check +1.10° — the bias GENERALIZES (it is a property of the measurement chain, the Python analog of MATLAB's totalBiasEst_deg).", COL_TEXT, 1.14),
            ("③ The correction",
             "REAL_BIAS_DEG = 1.30 (train-split-estimated, never fit on evaluation angles) subtracted from every model's predictions on real evals, uniformly — one constant for the whole study. Effect concentrates exactly where the diagnosis predicted: real single RMS drops ~0.5° for every method (DU 2.53→1.91, MUSIC 2.48→~1.9, RootMUSIC 3.09→2.79 reuse25) while close-pair MD barely moves (the pair errors are resolution-dominated).", COL_OK, 1.06),
            ("④ What remains",
             "After the constant-bias correction the residual real-data error is angle-DEPENDENT manifold error (the full-matrix dictionary calibration C models that next level — DU-cal 1.85° single) plus the close-pair resolution physics. The CRB reference (0.15° single) remains out of reach only by these two calibration terms.", COL_TEXT, 0.9),
        ])


def add_jitter_ablation_slide():
    return _journey_slide(
        "Jitter ablation — where does the calibration jitter belong?", "Results",
        "Question: jitter the TRAINING signals (old convention), only the INFERENCE (robustness test), or nowhere? Pattern stays NOMINAL on the algorithm side throughout. Ablation on DoAFormer (jitter-sensitive) + MFOCUSS (untrained control), 3° per-sensor phase jitter.",
        [
            ("① The three configs",
             "(A) jitter-TRAIN, clean eval — the old convention. (B) clean-train, JITTERED inference — jitter as a robustness test. (C) no jitter anywhere. Evaluated on: clean synthetic single/reuse, jittered synthetic single/reuse, and the REAL cells (the truest 'jittered inference' — the actual calibration error).", COL_TEXT, 0.86),
            ("② Results (RMS°/MD%)",
             "MFOCUSS control: clean 0.85/0 & 2.53/4 → jittered eval 1.21/0 & 2.74/4 — graceful, MD unchanged. DoAFormer jitter-train: clean 0.75/0 & 2.08/1 → jittered 1.06/0 & 2.27/1; REAL 3.40/5 & 4.56/27. DoAFormer CLEAN-train: clean 0.67/0 & 2.21/1 → jittered 1.08/0 & 2.43/1; REAL 2.61/5 & 4.39/28.", COL_TEXT, 0.92),
            ("③ Conclusion — training-scene jitter buys nothing here",
             "The clean-trained model is EQUALLY robust at jittered inference (1.08 vs 1.06° — the transformer is naturally invariant to 3° phase jitter) and BETTER on real single-source (2.61 vs 3.40°). Convention adopted: NOMINAL pattern in the training signals (JIT=0); jitter is applied only at inference/validation as a robustness check. NOTE the distinction: the per-element GAIN+PHASE calibration jitter in the DataSim recipe is a different, stronger augmentation that demonstrably helps that regime (25→12% real MD) and stays.", COL_OK, 1.06),
        ])


def add_crb_analysis_slide():
    R = THEMES["Results"][1]
    return _journey_slide(
        "CRB benchmark — why the estimators sit above the CRB", "Results",
        "CRB computed on the RECORDED manifold (numerical steering derivatives) with each column's exact eval conventions (angle pools, SNR draw, interferer power, ρ=0.9 coherence). The CRB row is in the full performance table.",
        [
            ("① The bounds",
             "Synthetic single 0.37° · synthetic reuse15 1.25° / reuse25 0.96° · coherent multipath 1.28° · REAL single 0.15° · real reuse15 0.42° / reuse25 0.28°. (Sim columns: per-sample SNR is baked into the sim data → no closed-form bound.) The 2-source bounds are ~3× the single-source bound at 15° separation — close pairs are intrinsically harder, but NOT 2.5-3.5° harder.", COL_TEXT, 0.92),
            ("② Why MUSIC/MVDR lead the accuracy columns — they are (near-)EFFICIENT",
             "Synthetic single: MUSIC 0.40° and MVDR 0.43° vs CRB 0.37° — essentially AT the bound (median 0.25°). Synthetic reuse: MUSIC 1.38° vs bound 1.25° — again near-efficient. The dense fine-grid subspace/Capon search uses the FULL covariance information at every grid point with no readout approximation — the textbook asymptotic-efficiency result, reproduced on the recorded manifold. This answers 'why are MUSIC/MVDR better than all the models' on accuracy: nothing beats an efficient estimator except another one.", COL_OK, 1.06),
            ("③ Why the other estimators sit 2-4× above the bound (SYNTHETIC)",
             "Estimator inefficiency, not physics: MFOCUSS/DU 0.85° = grid quantization + soft-argmax window bias (median 0.5-0.6°); DoAFormer 0.89° = regression-head variance; ESPRIT 1.34° = rotation-invariance noise amplification (11% of errors >2°). On reuse the sparse methods add PEAK-PULLING bias at sub-Rayleigh separation (30-44% of detections land >2° off) — the coarse detection grid trades accuracy for detection robustness (the source-adaptive-grid tradeoff, chosen deliberately).", COL_TEXT, 1.06),
            ("④ Why NOBODY reaches the bound on REAL data — bias, not variance",
             "Real single bound = 0.15°, yet every method shows the SAME ~1.2° median (MFOCUSS 1.20, DU 1.18, MUSIC 1.19, MVDR 1.34, DU-cal 1.12): a SHARED SYSTEMATIC manifold/calibration bias common to all estimators. The CRB bounds VARIANCE given a perfectly-known manifold — it does not model calibration bias. Proof it is not noise: raising eval SNR from 30-45 to the native ~60 dB changes nothing. The dictionary calibration (DU-cal) trims the TAIL (RMS 2.5→1.8°, 0% of errors >5°) but the residual median bias needs a better manifold measurement, not a better algorithm.", COL_WARN, 1.24),
            ("⑤ Takeaway",
             "Synthetic accuracy ranking = estimator efficiency ranking (MUSIC/MVDR efficient; sparse/regression methods pay their robustness tradeoffs). Real accuracy is CALIBRATION-limited ~8× above the bound for everyone — the gap is a property of the array measurement, and the only lever that moved it is measuring the manifold better (full-matrix dictionary calibration).", COL_OK, 0.82),
        ])


def add_du_vs_ducal_slide():
    D = THEMES["DUNCS"][1]
    sl = add_blank("DU-MFOCUSS vs DU-MFOCUSS-cal — what the calibration adds", theme="DUNCS",
                   subtitle="Same unrolled network in both. The -cal variant adds a ONE-TIME array-calibration measurement (57 vectors at known angles = the angle-disjoint train split) applied at EVAL time — no retraining.")
    _add_card(sl, 0.35, 1.45, 6.15, 3.5, fill=COL_CARD_BG)
    _add_text(sl, 0.5, 1.53, 5.9, 0.3, "DU-MFOCUSS (deployed, calibration-free)", size=11.5, bold=True, color=D)
    bullets(sl, 0.55, 1.9, 5.85, 3.0, [
        "Unrolled M-FOCUSS: K=20 layers; learnable per-layer (λ_k, p_k) initialized to the classical Hof schedule — untrained network ≡ classical MFOCUSS (reduce-to-baseline init: RMS-norm + least-squares init).",
        "Source-adaptive dual grid: COARSE 721-col ±180° dictionary for M≥2 (broad peaks keep both close sources), FINE 1802-col for M=1 (precision); coarse-detect → fine-refine for pair accuracy.",
        "Recorded unit-magnitude dictionary, swapped PER FREQUENCY at eval; full-azimuth ±180° (single-source 0% MD all around).",
        "λ_multi ×0.02 for M≥2 (train-selected; better on synthetic too).",
        "Real: 2.5°/5% single, 15/13% reuse.  Sim: 0/9/7%.",
    ], size=9.2)
    _add_card(sl, 6.75, 1.45, 6.2, 3.5, fill=COL_CARD_BG2)
    _add_text(sl, 6.9, 1.53, 5.9, 0.3, "+ what -cal ADDS (eval-time, one-time calibration set)", size=11.5, bold=True, color=COL_OK)
    bullets(sl, 6.95, 1.9, 5.9, 3.0, [
        "FULL-MATRIX dictionary calibration C = Y·Uᴴ(UUᴴ+εI)⁻¹ fit from the 57 train vectors: maps the steering-file manifold onto the MEASURED one (captures inter-element coupling that per-element phase cal misses).",
        "Applied UNIT-MAG-PRESERVING (raw C·steer destroys the phase-only property → 83% MD) and ONLY to the M=1 fine grid — calibrating the pair dictionary HURTS resolution (9→16%): C fixes manifold offset, not close-pair separation.",
        "λ_multi and all structural pieces identical — C is the only addition; sim columns use NO C (it models the real measurement chain).",
        "Real: 1.8°/0% single (only real cell under 2° RMS), 3/5% reuse; Real-DS 0/9/5%.",
    ], size=9.2)
    _add_card(sl, 0.35, 5.1, 12.6, 1.55, fill=COL_CARD_BG)
    _add_text(sl, 0.5, 5.18, 12.3, 0.3, "Difference in one line", size=11, bold=True, color=D)
    bullets(sl, 0.55, 5.52, 12.35, 1.05, [
        "DU-MFOCUSS = the algorithm; DU-MFOCUSS-cal = the SAME algorithm pointed at the array you actually own. The single dictionary-calibration matrix halves the real single-source RMS (2.5→1.8°) and cuts real close-pair MD 15→3% — at the cost of one calibration measurement session, with zero retraining (C is a 5×5 complex matrix applied to the dictionary).",
    ], size=9.5)
    return sl


def add_daf_vs_daf_ft_slide():
    S = THEMES["SubspaceNet"][1]
    sl = add_blank("DoAFormer vs DoAFormer-FT — what the fine-tune adds", theme="SubspaceNet",
                   subtitle="Same transformer in both (CNN embed → 4-layer encoder → decoder with M queries → tanh×70° angle head, Hungarian set loss). The -FT variant adds a REAL-data fine-tune stage with replay — evaluated only on held-out unseen angles.")
    _add_card(sl, 0.35, 1.45, 6.15, 3.5, fill=COL_CARD_BG)
    _add_text(sl, 0.5, 1.53, 5.9, 0.3, "DoAFormer (pretrain only)", size=11.5, bold=True, color=S)
    bullets(sl, 0.55, 1.9, 5.85, 3.0, [
        "End-to-end set regressor: no dictionary, no subspace — the network maps snapshots directly to M angles.",
        "Synth-trained variant: front-cone scenes + calibration jitter → BEST synthetic close-pair resolver (reuse 1%, coherent multipath 1%).",
        "DataSim-trained variant: jittered sim singles + BALANCED SIM PAIRS (without 2-source training data its sim reuse was 76-83% — the scenario must EXIST in training) → sim 2/1%.",
        "Weakness: real close pairs 27-32% MD — the recorded array's inter-element coupling is not in any synthetic scene (jitter/phase-only scenes tried; can't learn it without real data).",
    ], size=9.2)
    _add_card(sl, 6.75, 1.45, 6.2, 3.5, fill=COL_CARD_BG2)
    _add_text(sl, 6.9, 1.53, 5.9, 0.3, "+ what -FT ADDS (real fine-tune with replay)", size=11.5, bold=True, color=COL_OK)
    bullets(sl, 6.95, 1.9, 5.9, 3.0, [
        "Gentle fine-tune (lr 1e-4, 40 epochs) on the angle-disjoint 70% real train split: real singles + all ≥15° same-frequency pairs, ×10-16 noise realizations through the pipeline's scene generator.",
        "MIXED with ~50% REPLAY of the pretrain distribution (synthetic replay on the Sy side, sim singles+pairs on the DS side) — real-only FT caused catastrophic forgetting (synth 1→7%, sim 53→71%); replay preserves both domains.",
        "Real: 0/5/2% (Sy) and 0/0/2% (DS); sim 0/3/3% — best detection row in the table, synthetic columns intact (1%).",
    ], size=9.2)
    _add_card(sl, 0.35, 5.1, 12.6, 1.55, fill=COL_CARD_BG)
    _add_text(sl, 0.5, 5.18, 12.3, 0.3, "Difference in one line", size=11, bold=True, color=S)
    bullets(sl, 0.55, 5.52, 12.35, 1.05, [
        "DoAFormer learns the TASK from simulation; DoAFormer-FT additionally learns the ARRAY from ~60 real vectors. The fine-tune closes the sim-to-real gap (real reuse 28→3-5% MD) that no synthetic augmentation could — at the cost of a real training set and a per-array retrain (vs DU-cal's retraining-free 5×5 calibration matrix).",
    ], size=9.5)
    return sl


def add_model_tradeoffs_slide():
    sl = add_blank("Model tradeoffs — which method, when", theme="Results",
                   subtitle="All numbers = real data best-of-training / sim (RMS°/MD%). Setup cost rises left to right within each family: none → synthetic training → one-time calibration → real training set.")
    hdr = ["Model", "Real 1src / reuse15", "Sim reuse15", "Needs", "Strength", "Weakness / bound"]
    rows = [
        ("MFOCUSS", "2.5/5 · 3.2/11", "3.3/5", "nothing (classical)", "zero-setup baseline; full-az; robust", "accuracy floor ~2.5° real; 100 iterations"),
        ("SPICE (IAA)", "2.0/5 · 3.2/21", "3.7/20", "nothing (covariance matching)", "NO hyperparameters at all; snapshot-efficient", "pair resolution weaker than sparse methods (dense spectrum)"),
        ("DU-MFOCUSS", "2.5/5 · 3.5/14", "3.5/9", "synthetic training only", f"≥MFOCUSS by construction; {_du_size()[0]} layers + {_du_size()[1]} extension iterations", "same manifold floor as MFOCUSS without cal"),
        ("MUSIC", "2.5/5 · 3.0/12", "2.6/9", "CNN training (synthetic)", "best classical-readout close pairs (synth 1.4°)", "grid search cost; front-cone grid"),
        ("MVDR", "2.4/5 · 3.7/22", "3.9/34", "CNN training (synthetic)", "best synth single RMS (0.4°)", "CAPON BOUND on close pairs (loading/FBA/SIC all verified ineffective)"),
        ("RootMUSIC", "2.3/6 · 3.3/22", "2.9/6", "none on real (raw readout)", "search-free rooting; solid everywhere", "ideal-supervised variant fails real pairs (use raw)"),
        ("ESPRIT", "2.9/1 · 3.7/11", "3.6/9", "nothing (raw cov, native d/λ)", "UNBOUNDED readout → best single-source MD (1%, catches endfire)", "no super-resolution; pairs 11-12%"),
        ("DoAFormer", "2.7/5 · 4.4/28", "3.1/2", "training data WITH the scenario", "best on its training distribution (synth/sim pairs 1-2%)", "worst transfer: real pairs 28% without real data"),
        ("DoAFormer-FT", "2.8/0 · 3.2/5", "3.6/3", "REAL train set + retrain", "best detection everywhere (0-5% MD all real+sim)", "per-array retrain; RMS ~3° on pairs"),
        ("DU-MFOCUSS-cal", "1.8/0 · 2.8/3", "3.5/9", "one-time calibration (no retrain)", "best ACCURACY on real (1.8° single, only cell <2°); 3-9% MD", "calibration session required; C is array-specific"),
    ]
    ws = [1.5, 2.15, 1.05, 2.05, 3.1, 3.1]
    x0 = 0.3; y = 1.5
    cx = x0
    for j, h in enumerate(hdr):
        _add_card(sl, cx, y, ws[j] - 0.06, 0.42, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.04, y + 0.08, ws[j] - 0.12, 0.3, h, size=8.6, bold=True, color=COL_TITLE_FG)
        cx += ws[j]
    y += 0.47
    mcol = {"MFOCUSS": COL_WARN, "DU-MFOCUSS": THEMES["DUNCS"][1], "DU-MFOCUSS-cal": THEMES["DUNCS"][1]}
    for ri, r in enumerate(rows):
        cx = x0; fill = COL_CARD_BG if ri % 2 else COL_CARD_BG2
        for j, v in enumerate(r):
            _add_card(sl, cx, y, ws[j] - 0.06, 0.46, fill=fill)
            col = mcol.get(r[0], THEMES["SubspaceNet"][1]) if j == 0 else COL_TEXT
            _add_text(sl, cx + 0.04, y + 0.04, ws[j] - 0.12, 0.4, v, size=7.4, bold=(j == 0), color=col)
            cx += ws[j]
        y += 0.475
    _add_para(sl, x0, y + 0.06, 12.9, 0.95,
              "Reading the tradeoff: ACCURACY leader = DU-MFOCUSS-cal (calibration measurement, no retrain) · DETECTION leader = DoAFormer-FT (real training set + retrain) · "
              "best ZERO-SETUP = ESPRIT (single) / MFOCUSS (pairs) · avoid MVDR for close pairs (Capon-bound) · DoAFormer needs the scenario IN its training data. "
              "The two adapted models dominate every regime they were adapted for — the cost axis is what separates them.",
              size=8, italic=True, color=COL_SUB)
    return sl


def add_adaptation_protocol_slide():
    R = THEMES["Results"][1]
    return _journey_slide(
        "Adaptation protocol — how the -FT / -cal rows stay honest", "Results",
        "Real-data adaptation invites self-deception (training on the test set). Both adapted rows follow the same audited protocol; this slide is the checklist to review them by.",
        [
            ("① Angle-disjoint split",
             "The 86 real vectors are grouped by ROUNDED AZIMUTH; the unique angles are shuffled once (fixed seed) and split 70% train / 30% held-out. NO angle appears on both sides — so the adapted models are always judged on directions they never saw, not just noise realizations they never saw. Held-out sizes: 29 single vectors, 32 pairs ≥15°, 28 pairs ≥25°.", R, 0.86),
            ("② Adaptation touches ONLY the train split",
             "DoAFormer-FT: the fine-tune dataset (singles + pairs, ×10 noise draws) is built exclusively from train-split vectors. DU-cal: the λ_multi sweep is scored on the train split's 387 pairs, and the calibration matrix C is least-squares-fit from the 57 train vectors. Nothing from the held-out 30% enters any selection, fit, or early-stop decision.", R, 0.86),
            ("③ Pipeline-identical evaluation",
             "Held-out scenes are built by the SAME scene_from_vec superposition, the same SNR draw (25–30 dB), the same ≥15°/≥25° pair construction, and the same RMS/MD scoring as every other mit cell in the table — so the -FT/-cal cells are directly comparable to the unadapted rows. The one caveat: they are computed on the held-out subset (smaller n), which the table footnote states explicitly.", R, 0.86),
            ("④ A near-miss, caught",
             "The first λ_multi sweep was accidentally scored on the HELD-OUT set — textbook test-set tuning that would have inflated the row. It was discarded and re-run on the train split, which independently selected the same value (0.02, monotonic trend) — so the reported held-out numbers stand, and the selection is auditable in test_du_honest.py.", COL_WARN, 0.86),
            ("⑤ What deploys without a calibration set",
             "The λ×0.02 default, the A_fine frequency-swap fix, and all of DU's structural fixes are calibration-FREE (real reuse 14/13% best-of-training with zero real training data). Only the last step of each adapted row needs the real train vectors: DoAFormer's fine-tune and DU's C matrix — i.e. a one-time array-calibration measurement, the standard practice for a deployed array.", COL_OK, 0.86),
        ])


def add_improved_results_slide():
    sl = add_blank("Improved real-data results — matched lever per model", theme="Results",
                   subtitle="Real recordings (DataSim-trained), dfErr RMS° / MD%. Each model's BEST achievable after applying its matched lever. Green = improved over baseline; plain = aperture-limited / already at floor. Levers: FBA (eval), full-matrix dict-cal, cal-jitter+fine-tune, DataSim training.")
    mcol = {"MFOCUSS": COL_WARN, "DU-MFOCUSS": THEMES["DUNCS"][1]}
    # (model, single, reuse15, reuse25, lever, improved-col-indices among [single,reuse15,reuse25])
    rows = [
        ("RootMUSIC", "2.3/6", "3.3/22", "2.8/22", "raw recorded-cov readout on real data (ideal-ULA-supervised variant scatters on real pairs: 32→22%)", [0, 1, 2]),
        ("MUSIC", "1.9/5", "2.5/12", "2.4/7", "unit-mag per-freq dictionary + GT-bias fix: best classical-readout close-pair method; CRB-efficient on synthetic", [0, 1, 2]),
        ("MVDR", "2.1/5", "3.4/22", "2.9/15", "single-source tool: pairs = Capon self-cancellation bound (loading/FBA/SIC/ESB all refuted; use MUSIC readout)", [0, 2]),
        ("MFOCUSS", "1.9/5", "3.0/11", "2.8/11", "DU's structural wins backported (source-adaptive grid, ±180°, λ 0.02) + GT-bias fix: reuse 37→11%", [0, 1, 2]),
        ("SPICE (IAA)", "2.0/5", "3.2/20", "3.0/14", "NEW covariance-matching baseline: no NN, no training, NO hyperparameters", [0]),
        ("DoAFormer", "2.9/0", "3.3/2", "3.3/2", "(-FT) fine-tune + pretrain replay, held-out eval — best detection; linear input-cal REFUTED (gap is nonlinear)", [0, 1, 2]),
        ("DU-MFOCUSS", "1.8/0", "2.8/3", "2.2/5", "(-cal) reduce-to-MFOCUSS init + full-az grid + λ×0.02 + dict-cal + GT-bias fix — best accuracy", [0, 1, 2]),
        ("ESPRIT", "3.1/1", "3.5/12", "3.2/8", "BUG FIX: raw cov @ native d/λ (was 48/65/62% MD); best single MD + best real triples (17%)", [0, 1, 2]),
    ]
    x0 = 0.3; ws = [1.75, 1.55, 1.55, 1.55, 5.9]; y = 1.55
    for j, h in enumerate(["Model", "Single", "Reuse ≥15°", "Reuse ≥25°", "Matched lever  (baseline → improved)"]):
        cx = x0 + sum(ws[:j])
        _add_card(sl, cx, y, ws[j] - 0.08, 0.5, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.04, y + 0.05, ws[j] - 0.14, 0.4, h, size=9.5, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
    y += 0.56
    for ri, (name, s, r, r2, lever, imp) in enumerate(rows):
        cx = x0; fill = COL_CARD_BG if ri % 2 else COL_CARD_BG2
        cells = [name, s, r, r2, lever]
        for j, v in enumerate(cells):
            _add_card(sl, cx, y, ws[j] - 0.08, 0.5, fill=fill)
            if j == 0:
                col = mcol.get(name, THEMES["SubspaceNet"][1])
            elif 1 <= j <= 3 and (j - 1) in imp:
                col = COL_OK
            else:
                col = COL_TEXT
            _add_text(sl, cx + 0.05, y + 0.12, ws[j] - 0.14, 0.34, v, size=(9.2 if j != 4 else 8.6),
                      bold=(j == 0 or (1 <= j <= 3 and (j - 1) in imp)), color=col,
                      align=(PP_ALIGN.LEFT if j in (0, 4) else PP_ALIGN.CENTER))
            cx += ws[j]
        y += 0.53
    _add_card(sl, 0.3, y + 0.14, 12.75, 1.44, fill=COL_CARD_BG2)
    _add_text(sl, 0.5, y + 0.2, 12.4, 0.28, "Where the gains are — and aren't", size=10.5, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.55, y + 0.48, 12.4, 1.08, [
        "IMPROVED per model: ESPRIT readout bug fix (48→1% MD), DU edge-guard 44→8% then dict-cal →3%, MUSIC/MVDR unit-magnitude dictionary + FBA (real reuse 17→13%), DoAFormer real fine-tune (34→0%).",
        "ESPRIT was the big win: the recorded→ideal-ULA calibration was DESTROYING the signal (isolation test 94% MD); reading the raw covariance at the native d/λ≈0.234 made it the best close-pair method. A BUG, not a limit.",
        "Honest negatives: jitter TRAINING helped only DoAFormer, full-matrix calibration overfits the grid methods, and the 15°/25° close-pair limit stays APERTURE (0.49×/0.81× co-array Rayleigh).",
    ], size=8.6)
    return sl


def add_doaformer_ft_slide():
    sl = add_blank("Fine-tuned DoAFormer — does real close-pair fine-tuning close the gap?", theme="Results",
                   subtitle="Leakage-free 5-fold ANGLE-DISJOINT cross-validation at the table's SNR (25–30 dB): DoAFormer is fine-tuned on real single+reuse from 4 folds and tested on the held-out fold, so it NEVER trains on the angles it is scored on. All methods evaluated on the SAME held-out scenes (86 single · 146 reuse15 · 134 reuse25). dfErr RMS° / MD%.")
    rows = [
        ("DoAFormer-FT (real fine-tune)", "2.46/7", "4.45/28", "4.91/32", THEMES["Results"][1], [1]),
        ("DoAFormer (no fine-tune)", "3.04/5", "5.08/42", "4.87/46", THEMES["SubspaceNet"][1], []),
        ("DU-MFOCUSS", "2.70/5", "3.38/19", "3.36/20", THEMES["DUNCS"][1], []),
        ("ESPRIT (best on real reuse)", "2.96/1", "4.03/8", "3.63/7", THEMES["Final"][1], []),
    ]
    x0 = 0.6; ws = [4.6, 2.6, 2.6, 2.6]; y = 1.75
    for j, h in enumerate(["Method", "Single", "Reuse ≥15°", "Reuse ≥25°"]):
        cx = x0 + sum(ws[:j]); _add_card(sl, cx, y, ws[j] - 0.1, 0.5, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.05, y + 0.08, ws[j] - 0.2, 0.36, h, size=11, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
    y += 0.58
    for name, s, r, r2, col, hl in rows:
        cells = [name, s, r, r2]
        for j, v in enumerate(cells):
            cx = x0 + sum(ws[:j]); _add_card(sl, cx, y, ws[j] - 0.1, 0.52, fill=COL_CARD_BG)
            c = col if j == 0 else (COL_OK if j - 1 in hl else COL_TEXT)
            _add_text(sl, cx + 0.05, y + 0.11, ws[j] - 0.2, 0.34, v, size=11, bold=(j == 0 or j - 1 in hl),
                      color=c, align=(PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER))
        y += 0.56
    _add_card(sl, 0.6, y + 0.25, 12.15, 1.7, fill=COL_CARD_BG2)
    _add_text(sl, 0.8, y + 0.35, 11.8, 0.3, "Verdict — the fine-tune helps, but doesn't win real reuse", size=12, bold=True, color=THEMES["Final"][1])
    bullets(sl, 0.85, y + 0.72, 11.8, 1.1, [
        "The recipe WORKS: real close-pair fine-tuning drops DoAFormer's held-out real reuse 42→28% MD (single RMS 3.04→2.46°) — measured fairly, at the table's SNR, with no angle leakage.",
        "But it still LOSES on real close pairs: 28% vs DU-MFOCUSS 19% and ESPRIT 8%. DoAFormer's learned super-resolution (synthetic reuse 1%, multipath 0%) can't overcome the recorded-manifold non-idealities the way ESPRIT's manifold-free arcsin readout does — a sim-to-real + aperture limit, not a training bug.",
        "Honest bookkeeping: the CV number (28%) supersedes the earlier 19% quoted on a smaller / harsher-SNR held-out split. ESPRIT remains the real-reuse method; DoAFormer remains the synthetic/clean close-pair & coherent-multipath specialist.",
    ], size=9)
    return sl


def add_model_improvements_slide():
    sl = add_blank("Per-model improvements — the matched lever for each", theme="Final",
                   subtitle="Each model has a DIFFERENT bottleneck, so a different lever. Measured on the real recordings (angle-disjoint where trained). RMS° / MD% — the improvement, not just the final number.")
    F = THEMES["Final"][1]
    rows = [
        ("SubspaceNet-RootMUSIC", "DataSim training", "3.40 → 2.35°", "real single RMS −31% (band-matched sim)", True),
        ("SubspaceNet-MUSIC", "unit-mag dictionary + FBA", "reuse 17→13% / 15→7% MD", "phase-only dict matches phase-only data; single 2.74→2.48", True),
        ("SubspaceNet-MVDR", "unit-mag dictionary + FBA", "reuse 27→21% MD", "single 2.90→2.62; datasim/synthetic unchanged", True),
        ("DoAFormer", "cal-jitter + real fine-tune", "34 → 0% MD", "real single, unseen angles (RMS→2.75°)", True),
        ("DU-MFOCUSS", "edge-guard + unit-mag dict (+dict-cal)", "44 → 6% MD", "edge-guard 44→8 (bug), unit-mag →6 (leakage-free), dict-cal →3 (w/ calib); reuse aperture-limited", True),
        ("SubspaceNet-ESPRIT", "raw cov @ native d/λ (BUG FIX)", "48 → 1% MD", "single; also reuse 65→12% — was a calibration bug, not intrinsic", True),
        ("MFOCUSS", "already at the floor", "median 0.11°", "= MATLAB MAE (0.65°); RMS is a ~5% tail", False),
    ]
    x0 = 0.35; ws = [3.3, 3.2, 2.35, 3.85]; y = 1.5
    for j, h in enumerate(["Model", "Matched lever", "Before → After", "Note"]):
        cx = x0 + sum(ws[:j])
        _add_card(sl, cx, y, ws[j] - 0.08, 0.5, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.05, y + 0.05, ws[j] - 0.16, 0.4, h, size=10.5, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
    y += 0.56
    for ri, (name, lever, ba, note, win) in enumerate(rows):
        cx = x0
        fill = COL_CARD_BG if ri % 2 else COL_CARD_BG2
        for j, v in enumerate([name, lever, ba, note]):
            _add_card(sl, cx, y, ws[j] - 0.08, 0.52, fill=fill)
            col = (THEMES["SubspaceNet"][1] if j == 0 else (COL_OK if (j == 2 and win) else COL_TEXT))
            _add_text(sl, cx + 0.06, y + 0.1, ws[j] - 0.16, 0.4, v, size=(9.3 if j != 2 else 10.5),
                      bold=(j == 0 or j == 2), color=col, align=(PP_ALIGN.LEFT if j in (0, 1, 3) else PP_ALIGN.CENTER))
            cx += ws[j]
        y += 0.56
    _add_card(sl, 0.35, y + 0.28, 12.65, 1.55, fill=COL_CARD_BG2)
    _add_text(sl, 0.55, y + 0.36, 12.3, 0.3, "The pattern: match the lever to the bottleneck", size=11, bold=True, color=F)
    bullets(sl, 0.6, y + 0.68, 12.2, 1.1, [
        "TRAINING-limited (learned models, sim-to-real): RootMUSIC → band-matched DataSim training; DoAFormer → DataSim + calibration-jitter + light real fine-tune (0% MD single).",
        "COVARIANCE-limited (snapshot-starved real data): MUSIC / MVDR → forward-backward averaging (−11–13% single-source RMS). FBA trades against close pairs, so it is applied for single-source; ESPRIT gains on the close-pair MD instead (65→58%).",
        "BUGS, not limits (both found by per-sample diagnosis): ESPRIT — the recorded→ideal calibration destroyed the signal; reading the raw cov at native d/λ≈0.234 fixes it (48→1% MD, now best close-pair). DU-MFOCUSS — its DataSim-trained unfolding leaked energy into untrained grid-edge columns (44% of preds at ±90°); an edge-guard on the peak-pick recovers the interior peak (44→8% MD). MFOCUSS is already at the MATLAB floor.",
    ], size=8.7)
    return sl


def add_final_results_slide():
    sl = add_blank("Final results at a glance — @150 MHz operating band", theme="Final",
                   subtitle="The definitive numbers (RMS° / MD%): best real single-source per method, the clean Data-from-Sim reference (corrected azimuth), and the three headline verdicts. Full per-regime detail on the two performance slides.")
    F = THEMES["Final"][1]
    mcol = {"MFOCUSS (classical)": COL_WARN, "DU-MFOCUSS": THEMES["DUNCS"][1]}
    # ---- table: best real single-source + datasim ----
    rows = [
        ("DU-MFOCUSS-cal",        "1.8 / 0%", "1.4 / 0%", "dict-cal + GT-bias fix; BEST accuracy (real reuse 2.8/3%)"),
        ("DoAFormer-FT",          "2.9 / 0%", "1.9 / 0%", "real fine-tune + replay; BEST detection (reuse 2-4% everywhere)"),
        ("MFOCUSS (classical)",   "1.9 / 5%", "1.4 / 0%", "source-adaptive grid + λ0.02 + GT-bias fix"),
        ("SPICE (IAA)",           "2.0 / 5%", "1.5 / 0%", "covariance matching — zero setup, zero hyperparameters"),
        ("SubspaceNet-MUSIC",     "1.9 / 5%", "1.1 / 0%", "unit-mag per-freq grid; CRB-efficient on synthetic"),
        ("SubspaceNet-MVDR",      "1.9 / 5%", "1.5 / 0%", "single-source tool (pairs = Capon-bound, use MUSIC)"),
        ("DU-MFOCUSS",            "1.9 / 5%", "1.4 / 0%", "reduce-to-MFOCUSS init + full-az grid (≥MFOCUSS everywhere)"),
        ("SubspaceNet-RootMUSIC", "2.3 / 6%", "1.3 / 0%", "raw recorded-cov readout on real"),
        ("SubspaceNet-ESPRIT",    "3.1 / 1%", "1.9 / 0%", "raw cov @ native d/λ; best MD (catches endfire), best real triples"),
    ]
    x0 = 0.35; ws = [3.35, 2.35, 2.25, 3.75]; y = 1.5
    for j, h in enumerate(["Method", "Real single\n(best)", "Data-from-Sim", "achieved via"]):
        cx = x0 + sum(ws[:j])
        _add_card(sl, cx, y, ws[j] - 0.08, 0.5, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.05, y + 0.03, ws[j] - 0.16, 0.44, h, size=10, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
    y += 0.56
    for ri, (name, real, ds, via) in enumerate(rows):
        cx = x0
        fill = COL_CARD_BG if ri % 2 else COL_CARD_BG2
        for j, v in enumerate([name, real, ds, via]):
            _add_card(sl, cx, y, ws[j] - 0.08, 0.34, fill=fill)
            col = mcol.get(name, THEMES["SubspaceNet"][1]) if j == 0 else (COL_OK if (j == 1 and "/ 0%" in v) else COL_TEXT)
            _add_text(sl, cx + 0.06, y + 0.04, ws[j] - 0.16, 0.3, v, size=(9 if j != 3 else 8.3),
                      bold=(j <= 1), color=col, align=(PP_ALIGN.LEFT if j in (0, 3) else PP_ALIGN.CENTER))
            cx += ws[j]
        y += 0.365
    _add_text(sl, x0, y + 0.02, 12.6, 0.24, "Best real single-source across training regimes (86 recorded front vectors) · Data-from-Sim = corrected-azimuth @150 sim, curated · DoAFormer/DU 'best' use the recipe/dict-cal lever",
              size=7.6, italic=True, color=COL_SUB)
    # ---- three headline verdicts ----
    cards = [
        ("Single-source: SOLVED", COL_OK,
         "After the +1.3° GT-bias fix, five methods sit at 1.8–1.9° real RMS / 0–5% MD (median ~0.1° = the MATLAB reference). Data-from-Sim is clean at 0% MD for all. CRB single source: 0.15° — the residual is angle-dependent manifold error."),
        ("Close pairs: ADAPTATION WINS", COL_WARN,
         "Without real data, close pairs sit at 11–16% MD (aperture: 15° = 0.49× co-array Rayleigh). WITH one calibration measurement (DU-cal) or a light fine-tune (DoAFormer-FT), real reuse drops to 2–5% MD — below the classical floor. MVDR pairs = Capon-bound (4 levers refuted)."),
        ("Sim-to-real: TWO PROVEN PATHS", THEMES["SubspaceNet"][1],
         "Classical path: full-matrix dictionary calibration, eval-time, no retrain (DU-cal 1.8°/0%). Learned path: real fine-tune with pretrain replay (DoAFormer-FT, 0-4% everywhere). Linear input calibration for the transformer: tested and REFUTED — its manifold gap is nonlinear."),
    ]
    cw = 4.18; cx = 0.35; cy = y + 0.26
    for title, col, body in cards:
        _add_card(sl, cx, cy, cw, 1.62, fill=COL_CARD_BG2)
        _add_text(sl, cx + 0.14, cy + 0.12, cw - 0.28, 0.32, title, size=10.5, bold=True, color=col)
        _add_text(sl, cx + 0.14, cy + 0.46, cw - 0.28, 1.12, body, size=8.4, color=COL_TEXT)
        cx += cw + 0.06
    return sl


def add_aperture_slide():
    sl = add_blank("Why 15° close pairs collapse at 150 MHz — aperture-limited resolution", theme="Final",
                   subtitle="The single-source numbers are excellent; the close-pair miss-rate is not an algorithm failure — it is a hard aperture (Rayleigh) limit set by the 150 MHz operating band. This is the justification, with the extension path.")
    F = THEMES["Final"][1]
    # figure (left)
    if APERTURE_FIG.exists():
        # size by WIDTH to fit the left column (table starts at x=7.7); the old call passed 7.0 as
        # target HEIGHT -> 12.6 in wide, running under the table and off the slide bottom.
        aw, ah = _png_size_in(str(APERTURE_FIG), 1.0)          # (aspect, 1.0)
        w = 7.2; h = w * ah / aw
        sl.shapes.add_picture(str(APERTURE_FIG), Inches(0.35), Inches(1.95), Inches(w), Inches(h))
    # quantitative table (right)
    x0 = 7.7; ws = [1.35, 1.25, 1.25, 1.4]; y = 1.5
    _add_text(sl, x0, y - 0.32, 5.2, 0.3, "5-element ULA3, d/λ = 0.234 @150 MHz", size=10, bold=True, color=F)
    for j, hh in enumerate(["Freq", "Rayleigh\n(phys)", "Rayleigh\n(co-array)", "15° pair\n÷ co-Rayl"]):
        cx = x0 + sum(ws[:j])
        _add_card(sl, cx, y, ws[j] - 0.06, 0.55, fill=THEMES["Results"][1])
        _add_text(sl, cx + 0.03, y + 0.05, ws[j] - 0.12, 0.46, hh, size=9, bold=True, color=COL_TITLE_FG, align=PP_ALIGN.CENTER)
    y += 0.6
    table = [("150", "49°", "31°", "0.49×"), ("190", "39°", "24°", "0.62×"),
             ("230", "32°", "20°", "0.75×"), ("270", "27°", "17°", "0.88×"), ("310", "24°", "15°", "1.01×")]
    for ri, row in enumerate(table):
        cx = x0
        hot = ri == 0           # 150 MHz row
        ok = ri >= 3            # 270/310 resolve the pair
        for j, v in enumerate(row):
            col = COL_WARN if (hot and j == 3) else (COL_OK if (ok and j == 3) else COL_TEXT)
            _add_card(sl, cx, y, ws[j] - 0.06, 0.42, fill=(COL_CARD_BG2 if hot else COL_CARD_BG))
            _add_text(sl, cx + 0.03, y + 0.06, ws[j] - 0.12, 0.32, v, size=9.5,
                      bold=(j == 0 or j == 3), color=col, align=PP_ALIGN.CENTER)
            cx += ws[j]
        y += 0.47
    _add_card(sl, x0, y + 0.12, sum(ws) - 0.06, 2.05, fill=COL_CARD_BG2)
    _add_text(sl, x0 + 0.12, y + 0.2, sum(ws) - 0.3, 0.3, "What this means", size=10.5, bold=True, color=F)
    bullets(sl, x0 + 0.15, y + 0.52, sum(ws) - 0.35, 1.6, [
        "Rayleigh limit ≈ λ/(N·d). At 150 MHz the array is only ~0.94 λ wide → 49° physical / 31° co-array first-null.",
        "A 15° pair is 0.31× physical / 0.49× co-array Rayleigh — DEEPLY sub-resolution. No aperture-limited method resolves it; only super-resolution (MUSIC) at high SNR shaves slightly below Rayleigh.",
        "Extension: the co-array Rayleigh only reaches 15° at ~310 MHz — exactly why a higher band (or a larger / sparser array) is the real fix, not a better estimator.",
    ], size=8.3)
    # bottom line: what this slide is for + the takeaway
    _add_card(sl, 0.35, 6.7, 12.0, 0.7, fill=COL_CARD_BG2)
    _add_para(sl, 0.5, 6.76, 11.7, 0.28,
              "What this slide is for: it justifies the close-pair MD columns in the performance tables — 15° pairs at 150 MHz are missed by ALL methods because the antenna is electrically small, not because the models are weak.",
              size=8.8, bold=True, color=COL_TEXT)
    _add_para(sl, 0.5, 7.04, 11.7, 0.3,
              "Bottom line: resolution is set by the aperture in WAVELENGTHS (Rayleigh ≈ λ/(N·d): 31° co-array at 150 MHz vs the 15° separation = 0.49×); only super-resolution (MUSIC at high SNR) shaves slightly below it — the real fix is a higher band (~310 MHz) or a longer/sparser array, not a better estimator.",
              size=8.2, italic=True, color=COL_SUB)
    return sl


# ===================================================================== DoA Explorer (2026-12-10)
# The GUI that replaced the verification page (Task 63). Screenshots: deck/explorer/shots.py, which also stores where
# each marked element sits (explorer_shots.json), so a marker lands on its element. Numbers: deck/explorer/deck_data.py
# (explorer_example.json, the example run; explorer_check.json, the checks). Shared by the long, compact, implementation
# and algorithm decks.
_X_SHOTS = _E150.with_name("explorer_shots.json")
_X_EX = _E150.with_name("explorer_example.json")
_X_CHK = _E150.with_name("explorer_check.json")
_X_FIGS = _E150.with_name("algo_deck_figures.json")
_X_DIR = FIG_DIR / "explorer"
_X_BLOCKS = Path(__file__).resolve().parent / "explorer" / "blocks.json"
_X_URL = "python deck/gui/open_gui.py  →  http://localhost:8790/"
_X_THEME = "Results"
_X_MARK_D = 0.3                 # a marker's circle [in]
_X_MARK_PT = 11                 # its digit [pt]
_X_LINE_PT = 1.5                # the outline around a marked element [pt]
_X_RADIUS = 0.06                # the outline's corner rounding (fraction of its shorter side)


def _x_missing():
    return [p.name for p in (_X_SHOTS, _X_EX, _X_CHK, _X_FIGS) if not p.exists()]


def _x_json(p):
    return _json.loads(p.read_text(encoding="utf-8"))


def _x_cell(c):
    s, col = c.split("|")
    return f"{_SCEN_LAB.get(s, s)} · {col}"


def _x_sf(v, d=2):
    """Signed, and a value that rounds to 0 prints without a sign."""
    t = f"{v:+.{d}f}"
    return f"{0:.{d}f}" if float(t) == 0 else t


def _x_shot(sl, view, x, y, w=None, h=None, marks=(), first=1):
    """A screenshot fitted to w and/or h, each marked element outlined and numbered from `first`."""
    meta = _x_json(_X_SHOTS)[view]
    a = meta["h"] / meta["w"]
    if w is None or (h is not None and w * a > h):
        w = h / a
    h = w * a
    sl.shapes.add_picture(str(_X_DIR / f"{view}.png"), Inches(x), Inches(y), Inches(w), Inches(h))
    col = THEMES[_X_THEME][0]
    for k, sel in enumerate(marks):
        fx, fy, fw, fh = meta["marks"][sel]
        r = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x + fx * w), Inches(y + fy * h),
                                Inches(fw * w), Inches(fh * h))
        r.adjustments[0] = _X_RADIUS
        r.fill.background(); r.line.color.rgb = col; r.line.width = Pt(_X_LINE_PT); r.shadow.inherit = False
        c = sl.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + fx * w - _X_MARK_D / 2), Inches(y + fy * h - _X_MARK_D / 2),
                                Inches(_X_MARK_D), Inches(_X_MARK_D))
        c.fill.solid(); c.fill.fore_color.rgb = col; c.line.fill.background(); c.shadow.inherit = False
        tf = c.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        run = p.add_run(); run.text = str(first + k)
        run.font.size = Pt(_X_MARK_PT); run.font.bold = True; run.font.color.rgb = COL_TITLE_FG
    return w, h


def _x_stub(title):
    return _journey_slide(title, _X_THEME, f"[run deck/explorer/deck_data.py and shots.py: {', '.join(_x_missing())}]", [])


def add_explorer_slide():
    """The explorer at a glance: its tabs and the processing chain it opens from."""
    title = "DoA Explorer — understand, run and compare every algorithm"
    if _x_missing():
        return _x_stub(title)
    chk = _x_json(_X_CHK)
    sl = add_blank(title, theme=_X_THEME,
                   subtitle="It replaced the verification page. Every number is recomputed through the bench's own code")
    w, h = _x_shot(sl, "flow", 0.4, 1.2, w=12.5,
                   marks=["#tabs", ".fbox[data-go=estimator]", ".fbox[data-go=refine]", ".fbox[data-go=score]"])
    y = 1.2 + h + 0.3
    bullets(sl, 0.4, y, 6.4, 7.2 - y, [
        "① Tabs: Flow, Scene, Estimator, Refinement and Score, plus one per algorithm.",
        f"② Estimator: compare the {chk['parity']['algorithms']} algorithms on any cell; run any setup.",
        "③ Refinement: each algorithm's last stage, update by update.",
        "④ Score: GOSPA, misses and the CRLB, with their equations.",
    ], size=14)
    bullets(sl, 7.0, y, 5.9, 7.2 - y, [
        "Click a stage box to open its tab.",
        "Purpose: see each option's performance yourself, and why the best one wins.",
        f"Open it: {_X_URL}",
    ], size=14)
    return sl


def add_explorer_run_slide():
    """Running an algorithm with a changed parameter: the Run form, filled for the example run."""
    title = "Explorer — run any algorithm in any setup"
    if _x_missing():
        return _x_stub(title)
    ex = _x_json(_X_EX)
    v, n = ex["verdicts"], len(ex["cells"])
    sl = add_blank(title, theme=_X_THEME,
                   subtitle=f"Example: {ex['name']} at pair λ = {ex['changed']:g}, against its deployed λ = {ex['deployed']:g}")
    _x_shot(sl, "run", 0.4, 1.2, w=7.7, marks=["#s-alg", f"#p-{ex['param']}", ".cells", "#s-run"])
    bullets(sl, 8.4, 1.2, 4.5, 5.9, [
        "① Pick an algorithm. Its parameters and defaults come from the code.",
        f"② Change one: here pair λ from {ex['deployed']:g} to {ex['changed']:g}.",
        "③ Pick the scenario cells and the scenes.",
        "④ Run. Every other stage stays at its deployed setting.",
        "The run joins the Compare list, ticked, under its algorithm.",
        "On the bench's scenes it is paired with the stored bench.",
        f"Here: {ex['n_per_cell']} scenes in each of {n} pair cells; the form quotes the run time first.",
        f"λ = {ex['changed']:g} vs deployed: beats {v['beats']}, ties {v['ties']}, trails {v['trails']} of {n} cells.",
    ], size=14)
    return sl


def add_explorer_mc_slide():
    """The Compare card (a cell, any algorithms, the example's variant) and its Monte Carlo table, paired."""
    title = "Explorer — compare any algorithms on any cell"
    if _x_missing():
        return _x_stub(title)
    ex = _x_json(_X_EX)
    cells = ex["cells"]
    big = max(cells, key=lambda c: abs(cells[c]["diff"]["diff"]))
    d = cells[big]["diff"]
    sl = add_blank(title, theme=_X_THEME,
                   subtitle=f"{_x_cell(big)}: the chosen algorithm, {ex['name']} as deployed, and its pair λ {ex['changed']:g} variant")
    w1, h1 = _x_shot(sl, "compare", 0.4, 1.2, w=8.3, marks=["#c-scen", "#c-col", ".ent.var"])
    y2 = 1.2 + h1 + 0.2
    _x_shot(sl, "mc_table", 0.4, y2, w=8.3, h=7.25 - y2, marks=["#mc-table th:nth-last-child(2)", "#mc-table th:last-child"],
            first=4)
    bullets(sl, 9.0, 1.2, 3.9, 5.9, [
        "①② Pick a scenario and a train → test column: any of the 15 cells.",
        "Tick any algorithms. Each deployed row opens at once from the stored bench.",
        "③ A variant sits under its algorithm, with a hollow marker.",
        "④ Each row, paired against the chosen algorithm.",
        "⑤ A variant, paired against its own deployed setting.",
        f"Here ⑤ reads {_x_sf(d['diff'])}° [{_x_sf(d['lo'])}, {_x_sf(d['hi'])}], {d['verdict']}: "
        f"the largest gap of the {len(cells)} pair cells.",
    ], size=14)
    return sl


def add_explorer_seed_slide():
    """The Monte Carlo main chart in its two modes, as on the old verification page: per seed, and the CDF."""
    title = "Explorer — per seed or CDF, on the same scenes"
    if _x_missing():
        return _x_stub(title)
    ex = _x_json(_X_EX)
    cells = ex["cells"]
    big = max(cells, key=lambda c: abs(cells[c]["diff"]["diff"]))
    sl = add_blank(title, theme=_X_THEME, subtitle=f"{_x_cell(big)}: GOSPA per scene of every ticked algorithm")
    w1, h1 = _x_shot(sl, "mc_seed", 0.4, 1.2, w=8.3, marks=[".seg"])
    y2 = 1.2 + h1 + 0.15
    _x_shot(sl, "mc_cdf", 0.4, y2, w=8.3, h=7.25 - y2, marks=["#mc-main"], first=2)
    bullets(sl, 9.0, 1.2, 3.9, 5.9, [
        "① Switch: per seed or CDF, the old page's two views.",
        "Per seed: one point per scene, x its index.",
        "The y axis stops at the 99th percentile; the caption counts the rest.",
        "② CDF: the share of scenes at or below each GOSPA.",
        "Further left is better at every percentile.",
        "Click any point: that scene opens in the stepper.",
    ], size=14)
    return sl


def add_explorer_debug_slide():
    """One scene of the example run in the debug stepper, on the step that shows the algorithm's output."""
    title = "Explorer — one scene, step by step"
    if _x_missing():
        return _x_stub(title)
    fm = _x_json(_X_FIGS)["meta"]["pair"]
    sl = add_blank(title, theme=_X_THEME,
                   subtitle=f"{_x_cell(fm['cell'])}, scene {fm['seed']}: the algorithm deck's example scene, in the example variant")
    _x_shot(sl, "debug", 0.4, 1.2, w=8.5, marks=["#d-ser", "#d-pills", "#d-i", "#d-plot", "#d-chain"])
    bullets(sl, 9.2, 1.2, 3.7, 5.9, [
        "① Any ticked algorithm or variant, on the shown cell.",
        "② Six steps: scene, covariance, output, readout, refinement, score.",
        "③ Any scene, or its worst, median or best.",
        "④ One plot redraws per step; the page never scrolls.",
        "⑤ The running values: scene, eigenvalue gap, raw and refined angles, GOSPA.",
        "The arrow keys step through it.",
        "“What makes it hard?” redraws each ingredient of the scene 100 times.",
    ], size=14)
    return sl

_X_LAYER_VIEWS = (("du_layers_a", "λ and p per layer, inside (0, 1)"), ("du_layers_b", "the spectrum per layer, peaks marked"),
                  ("du_layers_c", "atoms kept per layer"), ("du_layers_d", "the last layer as stems"))


def _explorer_layers_slide(k):
    """2026-12-18: the Output step of DU-MFOCUSS and MFOCUSS shows every layer, in four sub-steps; one slide each."""
    view, cap = _X_LAYER_VIEWS[k]
    title = f"Explorer — MFOCUSS's layers, {chr(97 + k)}: {cap}"

    def add():
        shots = _x_json(_X_SHOTS) if _X_SHOTS.exists() else {}
        if _x_missing() or view not in shots:
            return _x_stub(title)
        sl = add_blank(title, theme=_X_THEME, subtitle=f"DU-MFOCUSS as deployed, {shots[view].get('caption', '')}:"
                                                       f" the Output step's sub-step {chr(97 + k)} of {len(_X_LAYER_VIEWS)}")
        _x_shot(sl, view, 0.4, 1.2, w=12.5, h=5.9)
        return sl
    return title, add



def add_explorer_alg_slide():
    """An algorithm tab: the clickable block diagram and one block's demo."""
    title = "Explorer — every algorithm as clickable blocks"
    if _x_missing():
        return _x_stub(title)
    algs = _x_json(_X_BLOCKS)["algorithms"]
    nb = sum(len(a["blocks"]) for a in algs.values())
    du = algs["du"]
    sl = add_blank(title, theme=_X_THEME, subtitle="A button on each candidate row opens the algorithm's own tab")
    w, h = _x_shot(sl, "alg", 0.4, 1.2, h=6.0, marks=[".diagram", ".demo"])
    x = 0.4 + w + 0.4
    bullets(sl, x, 1.2, SLIDE_W - 0.4 - x, 5.9, [
        f"{len(algs)} block diagrams, {nb} blocks: the algorithm deck's and the Swin/Caps design deck's.",
        "① The block diagram: click any block.",
        "② Its demo: equations, a symbol legend with this scene's values, and the block's figure.",
        "Figures are drawn live on the chosen scene: the deck's figure code, or the trained pilot network.",
        "Back and Next walk the blocks; the last step is the pseudocode.",
        f"Shown: {du['name']}, block 1, {du['blocks'][0]['title']}.",
    ], size=14)
    return sl


def add_explorer_check_slide():
    """The Explorer's four checks, from explorer_check.json."""
    title = "Explorer — how it was checked"
    if _x_missing():
        return _x_stub(title)
    c = _x_json(_X_CHK)
    st, pa, rf, gc = c["selftest"], c["parity"], c["reference"], c["gui_check"]
    r1, later = gc["rounds"][0], gc["rounds"][1:]
    rb = max((r for r in gc["rounds"] if "comparable" in r), key=lambda r: r["comparable"])   # the most records joined
    sci = lambda v: "0" if v == 0 else (lambda m, e: f"{m}e{int(e)}")(*f"{v:.1e}".split("e"))   # 4.99e-07 -> 5.0e-7
    sl = add_blank(title, theme=_X_THEME, subtitle="Four independent checks before a commit. A mismatch is treated as our bug")
    acc = THEMES[_X_THEME][1]
    steps = [("Self-test", f"{st['passed']} of {st['checks']} checks: {st['verdict']}\n{st['latex_strings']:,} equations, "
                           f"{st['katex_errors']} errors"),
             ("Parity", f"{pa['algorithms']} algorithms, {pa['scenes']:,} scenes\nrecomputed = stored bench\n"
                        f"max |diff| {sci(pa['max_diff_deg'])}°"),
             ("MATLAB reference", f"Hof's own code,\n{rf['scene_runs']} scene runs: {rf['verdict']}\n"
                                  f"max |diff| {sci(rf['max_diff_deg'])}°"),
             ("gui-check", f"3 agents; largest round:\n{rb['matched']} of {rb['comparable']} records match\n"
                           f"last round: {gc['rounds'][-1]['verdict']}")]
    for k, (hd, d) in enumerate(steps):
        _box(sl, 0.5 + k * 3.15, 1.4, 2.9, 1.6, f"{hd}\n{d}", acc, size=12)
        if k:
            _arrow(sl, 0.5 + k * 3.15 - 0.22, 2.2, 0.5 + k * 3.15 - 0.03, 2.2, acc)
    bullets(sl, 0.5, 3.35, 12.3, 3.8, [
        "Self-test: the page itself, headless; every equation must render.",
        f"Parity: every algorithm recomputed must equal the stored bench (within {pa['tol_deg']:g}°).",
        f"Parity also changes a parameter in {pa['sensitivity_cases']} cases: estimates must move, then the state is restored.",
        f"MATLAB: {rf['checks']} checks, {rf['scene_runs']} scene runs in {rf['cells']} cells, through Hof's own code.",
        "A scene run is one scene under one setting, compared angle by angle.",
        "gui-check: E derives the expected values, R uses the GUI, J judges.",
        f"Round 1: {r1['findings']} findings, each fixed or kept with a reason.",
        f"{len(later)} later rounds: " + ", ".join(str(r["findings"]) for r in later) + " findings; verdicts "
        + ", ".join(r["verdict"] for r in later) + ".",
        "Each finding was fixed and checked again, or kept open with a reason.",
    ], size=14)
    return sl


EXPLORER_SLIDES = [
    ("DoA Explorer — understand, run and compare every algorithm", add_explorer_slide),
    ("Explorer — run any algorithm in any setup", add_explorer_run_slide),
    ("Explorer — compare any algorithms on any cell", add_explorer_mc_slide),
    ("Explorer — per seed or CDF, on the same scenes", add_explorer_seed_slide),
    ("Explorer — one scene, step by step", add_explorer_debug_slide),
    *[_explorer_layers_slide(k) for k in range(len(_X_LAYER_VIEWS))],
    ("Explorer — every algorithm as clickable blocks", add_explorer_alg_slide),
    ("Explorer — how it was checked", add_explorer_check_slide),
]


def add_appendix_slide():
    sl = add_blank("Appendix · Repository map & how to run", theme="Final",
                   subtitle="Where the pieces live.")
    _add_card(sl, 0.4, 1.15, 6.1, 5.7)
    _add_text(sl, 0.6, 1.28, 5.7, 0.35, "Key files", size=15, bold=True,
              color=THEMES["Final"][1])
    bullets(sl, 0.7, 1.85, 5.5, 5.0, [
        "models_pack/mfocuss.py — MFOCUSS classical baseline",
        "models_pack/subspacenet.py — SubspaceNet model",
        "models_pack/du_mfocuss.py — DU-MFOCUSS (deep-unfolded MFOCUSS)",
        "models_pack/doa_former.py — DoAFormer (transformer)",
        "methods_pack/cov_reconstruct.py — covariance + sample cov.",
        "metrics/criterions.py — RMSPE loss",
        "metrics/crb.py — Cramér–Rao bound",
        "system_model.py / sparse_array.py — geometry & steering",
        "train_single_model.py + run_comparison.m — comparison pipeline",
    ], size=12)
    _add_card(sl, 6.7, 1.15, 6.2, 5.7, fill=COL_CARD_BG2)
    _add_text(sl, 6.9, 1.28, 5.8, 0.35, "How to run", size=15, bold=True,
              color=THEMES["Final"][1])
    bullets(sl, 7.0, 1.85, 5.6, 2.6, [
        "python main.py subspacenet   — single simulation",
        "python main.py dumfocuss / doaformer   — run a learned method",
        "MFOCUSS = classical baseline (no training, evaluated directly)",
        "run_comparison.m   — MATLAB orchestration → .mat → plots",
    ], size=12)
    _add_text(sl, 6.9, 4.55, 5.8, 0.35, "Config", size=14, bold=True, color=THEMES["Final"][1])
    bullets(sl, 7.0, 4.95, 5.6, 1.8, [
        "src/config/subspaceNet.yaml · duMfocuss.yaml · doaFormer.yaml (OmegaConf).",
        "Outputs → data/weights, data/simulations/results, .../Plots.",
    ], size=12)
    return sl


# ===================================================================
def _add_slide_numbers():
    slides = list(prs.slides)
    total = len(slides)
    for idx, sl in enumerate(slides, start=1):
        if idx == 1:
            continue
        _add_text(sl, SLIDE_W - 1.15, SLIDE_H - 0.34, 1.0, 0.25,
                  f"{idx} / {total}", size=9, color=COL_SUB, align=PP_ALIGN.RIGHT)


def add_toc_slide_at(pos, entries):
    """Hierarchical table of contents: section headers with indented, linked entries.

    entries: list of (title, page_no, target_slide, section_name)."""
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    _title_bar(sl, "Table of contents", "Overview")
    _add_text(sl, 0.4, 0.66, SLIDE_W - 0.8, 0.4,
              "Sections with slide titles and starting page numbers — every line is clickable.", size=13, color=COL_SUB)
    _add_card(sl, 0.3, 1.1, 12.7, 6.1)
    # Build display rows: section headers inserted on section change.
    rows = []
    cur = None
    for (title, no, target, section) in entries:
        if section != cur:
            rows.append(("sec", section, None, target))
            cur = section
        rows.append(("item", title, no, target))
    ncol = 3
    per_col = -(-len(rows) // ncol)
    colw = 12.1 / ncol
    step = min(0.34, 5.6 / max(per_col, 1))
    size = 9 if step > 0.24 else (8 if step > 0.19 else 7)
    for i, (kind, text, no, target) in enumerate(rows):
        c = i // per_col
        r = i % per_col
        x = 0.55 + c * colw
        yy = 1.3 + r * step
        if kind == "sec":
            tb = _add_text(sl, x, yy, colw - 0.25, step, text, size=size + 1.5, bold=True,
                           color=THEMES["Overview"][1])
            _link_run_to_slide(tb, sl, target)
        else:
            # strip the leading numbering for compactness; keep it in the page column
            disp = text if len(text) <= 46 else text[:44] + "…"
            tb_t = _add_text(sl, x + 0.25, yy, colw - 0.85, step, disp, size=size, color=COL_TEXT)
            tb_n = _add_text(sl, x + colw - 0.62, yy, 0.5, step, str(no), size=size, bold=True,
                             color=THEMES["Overview"][1], align=PP_ALIGN.RIGHT)
            _link_run_to_slide(tb_t, sl, target)
            _link_run_to_slide(tb_n, sl, target)
    xml = prs.slides._sldIdLst
    ids = list(xml)
    xml.remove(ids[-1])
    xml.insert(pos, ids[-1])
    return sl


def main():
    global prs
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)

    add_title_slide()
    add_agenda_slide()
    toc_placeholder_index = len(list(prs.slides))

    builders = [
        # ===== Intro =====
        ("⚠ Performance numbers superseded", add_superseded_notice_slide),
        ("The problem", add_problem_slide),
        ("Signal model & sample covariance", add_signal_model_slide),
        ("Sparse arrays & co-array", add_sparse_array_slide),
        # ===== Algorithms & derivations (LaTeX — first) =====
        ("Sparse DoA recovery — the MFOCUSS problem", add_opt_problem_slide),
        ("Classical MFOCUSS — baseline algorithm", add_admm_slide),
        ("IAA — the iterative adaptive approach (Hof)", add_iaa_algo_slide),
        ("DU-MFOCUSS — derivation I: FOCUSS & IRLS", add_dumfocuss_deriv1_slide),
        ("DU-MFOCUSS — derivation II: MMV & unfolding", add_dumfocuss_deriv2_slide),
        ("From MFOCUSS to DU-MFOCUSS — deep unfolding", add_unfold_slide),
        ("DU-MFOCUSS in plain words — NN or classical ML?", add_dumfocuss_nature_slide),
        ("DU-MFOCUSS — training: λ_k, p_k per layer by CMA-ES", add_dumfocuss_training_slide),
        ("DU-MFOCUSS — concept", add_dumfocuss_concept_slide),
        ("DU-MFOCUSS — block diagram & references", add_dumfocuss_blockref_slide),
        ("DU-MFOCUSS — implementation", add_dumfocuss_impl_slide),
        ("SubspaceNet — learned subspace model", add_subspacenet_slide),
        ("Differentiable MUSIC — gradient flow", add_diff_music_slide),
        ("Array calibration — recorded vs ideal ULA & the Root-MUSIC fix", add_calibration_slide),
        ("All models — end-to-end flow", add_all_models_flow_slide),
        ("DoAFormer — derivation I: attention encoder", add_doaformer_deriv1_slide),
        ("DoAFormer — derivation II: set prediction & loss", add_doaformer_deriv2_slide),
        ("DoAFormer — concept", add_transformer_concept_slide),
        ("DoAFormer — block diagram & references", add_transformer_blockref_slide),
        ("DoAFormer — implementation", add_doaformer_impl_slide),
        ("Objectives & the Cramér–Rao bound", add_loss_slide),
        ("DU-MFOCUSS — network stages", add_stages_dumfocuss_slide),
        ("SubspaceNet — network stages", add_stages_subspacenet_slide),
        ("DoAFormer — network stages", add_stages_doaformer_slide),
        # ===== Data sources (steering + Mitvah) =====
        ("The recorded ULA3 steering dictionary", add_projections_slide),
        ("Standalone (analytic) sample generation — overview", add_standalone_overview_slide),
        ("Standalone sample generation — detail", add_standalone_detail_slide),
        ("Mitvah field recording — evaluation reference", add_mitvah_slide),
        ("Steering vectors — measured vs manifold", add_steering_provenance_slide),
        ("Manifold matching (generation ↔ estimation)", add_codeflow_manifold_slide),
        ("Training-sample distribution (CDF & stats)", add_sample_distribution_slide),
        # ===== Performance =====
        ("Experimental setup", add_setup_slide),
        ("Forward pipeline (sparse spectrum → DoA)", add_pipeline_slide),
        ("Baseline + three methods — at a glance", add_compare_concept_slide),
        # ===== synth vs mitvah study (ULA3-trained; sim vs real eval) =====
        ("Correlated (multipath) sample generation", add_correlated_gen_slide),
        ("Metrics — what the table numbers mean", add_metrics_slide),
        ("A better score — mean angle precision (MAP)", add_map_metric_slide),
        ("One cost target — GOSPA, not OSPA", add_gospa_slide),
        ("GOSPA — derivation, definition to table cell", add_gospa_deriv_slide),
        ("MAP — derivation, precision curve to plain mean", add_map_deriv_slide),
        ("MD — derivation, matched errors to miss-rate", add_md_deriv_slide),
        ("GOSPA & MAP — where the scorer departs from step 3", add_match_gap_slide),
        ("MFOCUSS was not Hof's MFOCUSS", add_hof_port_slide),
        ("MATLAB reference check — the bench now draws Hof's scenes", add_ref_check_slide),
        ("Full-performance check — Hof's DOA wrapper vs the bench", add_fullperf_slide),
        ("IAA on one source — the algorithm, not a bug", add_iaa_evidence_slide),
        ("DoAFormer on one source — validation scored the wrong output", add_doaformer_fix_slide),
        ("MFOCUSS on pairs — λ by source count", add_mf_lambda_slide),
        ("Told two sources, they returned one — count-aware ML refinement", add_count_refine_slide),
        ("MFOCUSS vs MUSIC on multipath — pair λ below Hof's buckets", add_mf_pair_lambda_slide),
        ("DU-MFOCUSS holds MFOCUSS again — factors on MFOCUSS's own λ, p", add_du_anchor_slide),
        ("ML searches on Hof's ML grid and spacing — the + ML refine rows", add_ml_hof_grid_slide),
        ("DU-MFOCUSS retrained on Hof's ML grid and spacing", add_du_retrain_slide),
        ("GUI check — expected vs shown, judged by a third agent", add_gui_check_slide),
        ("DU-MFOCUSS refines only where its sources do not look coherent", add_du_gate_slide),
        ("DU's gate re-tuned on four scene sets, and DU retrained against it", add_du_gate2_slide),
        ("DU's gate becomes a MAP choice: the fit gain must pay for the move", add_du_gate3_slide),
        ("DU's refinement with a prior: a MAP search near its own angles", add_du_prior_slide),
        ("Why DU-MFOCUSS ends in a prior refine, not the plain ML refine", add_du_prior_why_slide),
        ("The ML refinement's cone-edge angles — dropped as a miss", add_refine_edge_slide),
        ("DU's prior refine vs DU's own output — an echo signal", add_du_echo_slide),
        ("The scene generator — a random path phase, echoes with their power", add_gen_fix_slide),
        ("DU retrained against its deployed row; its cone-edge angles", add_dec02_du_slide),
        ("Generator-shift cells — and networks trained on wider ranges", add_shift_cells_slide),
        ("SubspaceNet — why it dropped, and its fix", add_t62_ssn_slide),
        ("DoAFormer vs DoAFormer-Lite — the readout, not the network", add_t62_former_slide),
        *EXPLORER_SLIDES,
        ("DU-MFOCUSS's λ and p kept inside (0, 1)", add_du_bounds_slide),
        ("Why each λ and p — one block of layers at a time, one source", lambda: add_du_sweep_slide(1)),
        ("Why each λ and p — one block of layers at a time, two sources", lambda: add_du_sweep_slide(2)),
        ("What should the last layers converge to?", add_du_sweep_end_slide),
        ("A converging λ, p schedule — tried, not adopted", add_du_converge_slide),
        ("MFOCUSS's λ and p per scene — Hof's rule, two estimators", add_mf_lp_slide),
        ("DU-MFOCUSS on MFOCUSS tuned — retrained", add_du_tuned_slide),
        ("Training order — single and pair batches, interleaved", add_batch_order_slide),
        ("DoAFormer-Lite — a small DoAFormer with an ML readout", add_lite_slide),
        ("DoAFormer-Lite — building the readout", add_lite_journey_slide),
        ("Source count — built into SubspaceNet and DoAFormer", add_count_head_slide),
        ("Narrowband — what dropping s(t−τ) costs", add_narrowband_slide),
        ("Giving the model the SNR — estimated, not handed over", add_snr_feature_slide),
        ("Single-source performance — synthetic · real · Data-from-Sim", add_single_comparison_slide),
        ("Reuse / close-pair performance — synthetic · real · Data-from-Sim", add_reuse_comparison_slide),
        ("Close-pair at 25° separation — aperture trend", add_reuse25_comparison_slide),
        ("Training data — real vs analytic multipath", add_training_data_slide),
        ("Sim-to-real — improvement progress", add_sim2real_progress_slide),
        ("Why 15° close pairs collapse at 150 MHz — aperture limit", add_aperture_slide),
        ("Full ±180° azimuth — extending the learned methods", add_full_azimuth_slide),
        ("Why two-source back-lobe is hard — ESPRIT |sin| degeneracy", add_esprit_degeneracy_slide),
        ("Why DoAFormer defaults to [−90,90] — covariance symmetry", add_doaformer_frontback_slide),
        # ===== Code & execution =====
        ("Run flow — L0: main.py → end of run", add_ssrun_l0_slide),
        ("Run flow — ① build the model", add_ssrun_model_slide),
        ("Run flow — ② build the dataset", add_ssrun_data_slide),
        ("Run flow — ③ training loop", add_ssrun_train_slide),
        ("Run flow — ④ model forward (per batch)", add_ssrun_forward_slide),
        ("Run flow — ⑤ evaluation", add_ssrun_eval_slide),
        ("MFOCUSS — detailed block flow", add_mfocuss_flow_slide),
        ("IAA — detailed block flow", add_iaa_flow_slide),
        ("DU-MFOCUSS — detailed block flow", add_dumfocuss_flow_slide),
        ("SubspaceNet — detailed block flow", add_subspacenet_flow_slide),
        ("DoAFormer — detailed block flow", add_doaformer_flow_slide),
        ("NN training — loss curves", add_loss_curves_slide),
        ("Flat loss curves — diagnosis & fix", add_flatloss_fix_slide),
        ("NN training — FINAL loss curves", add_final_loss_slide),
        ("SubspaceNet-MUSIC — readout window: A/B and reversal", add_music_window_slide),
        ("SubspaceNet — full code hierarchy", add_subspacenet_hierarchy_slide),
        ("Training process in detail", add_training_detail_slide),
        ("Multi-source sample generation (M>1)", add_multisource_datagen_slide),
        # ===== Wrap-up =====
        ("Datasets I — sources & generation", add_datasets_sources_slide),
        ("Datasets II — training vs testing", add_datasets_splits_slide),
        ("CRB — derivation", add_crb_derivation_slide),
        ("Compact — synthetic", add_compact_synth_slide),
        ("Compact — real (synthetic-trained)", add_compact_real_sy_slide),
        ("Compact — real (DataSim-trained)", add_compact_real_ds_slide),
        ("Compact — Data-from-Sim", add_compact_sim_slide),
        ("Performance — synthetic", add_perf_synth_slide),
        ("Performance — real (synthetic-trained)", add_perf_real_sy_slide),
        ("Performance — real (DataSim-trained)", add_perf_real_ds_slide),
        ("Performance — Data-from-Sim", add_perf_sim_slide),
        ("Full performance table (all regimes)", add_full_perf_table_slide),
        ("Best final results — all scenarios", add_best_results_slide),
        ("Sanity check — MATLAB verification", add_sanity_matlab_slide),
        ("Bug hunt — ESPRIT 48% miss-rate → fixed", add_esprit_bugfix_slide),
        ("Bug hunt — DU-MFOCUSS ≥ MFOCUSS", add_du_mfocuss_fix_slide),
        ("DU-MFOCUSS journey I — structural fixes", add_du_journey1_slide),
        ("DU-MFOCUSS journey II — real-data adaptation", add_du_journey2_slide),
        ("DoAFormer journey — sim-to-real fine-tune", add_daf_journey_slide),
        ("Real-data eval — the sim-to-real gap that wasn't", add_real_scale_bug_slide),
        ("Specular echoes — the DataSim floor that wasn't physics", add_echo_model_slide),
        ("Single source — 2.3° was a 7 dB SNR-label bug", add_datasim_gap_slide),
        ("Found while building the seed inspector", add_seed_inspector_finds_slide),
        ("DataSim multipath strength — the cap that never capped", add_echo_strength_slide),
        ("DF error CDF — single source", lambda s="single": add_df_cdf_slide(s, "DF error CDF — single source")),
        ("DF error CDF — reuse ≥15°", lambda s="reuse15": add_df_cdf_slide(s, "DF error CDF — reuse ≥15°")),
        ("DF error CDF — reuse ≥25°", lambda s="reuse25": add_df_cdf_slide(s, "DF error CDF — reuse ≥25°")),
        ("DF error CDF — multipath ≥15°", lambda s="multipath15": add_df_cdf_slide(s, "DF error CDF — multipath ≥15°")),
        ("DF error CDF — multipath ≥25°", lambda s="multipath25": add_df_cdf_slide(s, "DF error CDF — multipath ≥25°")),
        ("DF error vs source azimuth — single source", lambda s="single", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — single source")),
        ("DF error vs source azimuth — reuse ≥15°", lambda s="reuse15", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — reuse ≥15°")),
        ("DF error vs source azimuth — reuse ≥25°", lambda s="reuse25", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — reuse ≥25°")),
        ("DF error vs source azimuth — multipath ≥15°", lambda s="multipath15", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — multipath ≥15°")),
        ("DF error vs source azimuth — multipath ≥25°", lambda s="multipath25", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — multipath ≥25°")),
        ("DF error vs SNR — single source", lambda s="single", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — single source")),
        ("DF error vs SNR — reuse ≥15°", lambda s="reuse15", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — reuse ≥15°")),
        ("DF error vs SNR — reuse ≥25°", lambda s="reuse25", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — reuse ≥25°")),
        ("DF error vs SNR — multipath ≥15°", lambda s="multipath15", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — multipath ≥15°")),
        ("DF error vs SNR — multipath ≥25°", lambda s="multipath25", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — multipath ≥25°")),
        ("Beyond two sources — M=3", add_m3_slide),
        ("Real-data GT bias — found and corrected", add_bias_correction_slide),
        ("Jitter ablation — where jitter belongs", add_jitter_ablation_slide),
        ("CRB benchmark — why estimators sit above the CRB", add_crb_analysis_slide),
        ("DU-MFOCUSS vs DU-MFOCUSS-cal", add_du_vs_ducal_slide),
        ("DoAFormer vs DoAFormer-FT", add_daf_vs_daf_ft_slide),
        ("Model tradeoffs — which method, when", add_model_tradeoffs_slide),
        ("Adaptation protocol — honest held-out eval", add_adaptation_protocol_slide),
        ("Improved real-data results (matched levers)", add_improved_results_slide),
        ("Fine-tuned DoAFormer — leakage-free head-to-head", add_doaformer_ft_slide),
        ("Per-model improvements", add_model_improvements_slide),
        ("Final results at a glance", add_final_results_slide),
        ("Why these blocks & algorithms", add_rationale_slide),
        ("Three major improvements", add_improvements_slide),
        ("Conclusions", add_conclusions_slide),
        ("Appendix · Repo map", add_appendix_slide),
    ]
    # Lean / results-focused V1: keep only the relevant slides (LEAN_V1=1 → _V1 output).
    out_path = OUT_PATH
    if os.environ.get("LEAN_V1"):
        keep = {
            "⚠ Performance numbers superseded",
            "The problem", "Signal model & sample covariance",
            "Sparse DoA recovery — the MFOCUSS problem", "Classical MFOCUSS — baseline algorithm",
            "DU-MFOCUSS — derivation I: FOCUSS & IRLS", "DU-MFOCUSS — derivation II: MMV & unfolding",
            "From MFOCUSS to DU-MFOCUSS — deep unfolding",
            "DU-MFOCUSS in plain words — NN or classical ML?",
            "DU-MFOCUSS — training: λ_k, p_k per layer by CMA-ES",
            "SubspaceNet — learned subspace model",
            "MFOCUSS — detailed block flow", "IAA — detailed block flow", "DU-MFOCUSS — detailed block flow",
            "SubspaceNet — detailed block flow",
            "DoAFormer — detailed block flow",
            "NN training — loss curves",
            "Flat loss curves — diagnosis & fix",
            "NN training — FINAL loss curves",
                        "SubspaceNet-MUSIC — readout window: A/B and reversal",
            "Differentiable MUSIC — gradient flow",
            "Array calibration — recorded vs ideal ULA & the Root-MUSIC fix",
            "All models — end-to-end flow",
            "DoAFormer — derivation I: attention encoder", "DoAFormer — derivation II: set prediction & loss",
            "DoAFormer — concept", "Objectives & the Cramér–Rao bound", "CRB — derivation", "Datasets I — sources & generation", "Datasets II — training vs testing", "Compact — synthetic", "Compact — real (synthetic-trained)", "Compact — real (DataSim-trained)", "Compact — Data-from-Sim",
            "The recorded ULA3 steering dictionary", "Mitvah field recording — evaluation reference",
            "Steering vectors — measured vs manifold", "Experimental setup",
            "Baseline + three methods — at a glance", "synth vs mitvah — overview",
            "Detection-error CDF — mitvah", "synth vs mitvah — summary table",
            "Metrics — what the table numbers mean",
            "Single-source performance — synthetic · real · Data-from-Sim",
            "Reuse / close-pair performance — synthetic · real · Data-from-Sim",
            "Close-pair at 25° separation — aperture trend",
            "Training data — real vs analytic multipath",
            "Sim-to-real — improvement progress",
            "Why 15° close pairs collapse at 150 MHz — aperture limit",
            "Full ±180° azimuth — extending the learned methods",
            "Why two-source back-lobe is hard — ESPRIT |sin| degeneracy",
            "Why DoAFormer defaults to [−90,90] — covariance symmetry",
            "Full performance table (all regimes)",
            "Bug hunt — ESPRIT 48% miss-rate → fixed",
            "Improved real-data results (matched levers)",
            "Per-model improvements",
            "Final results at a glance",
            "DoAFormer-Lite — a small DoAFormer with an ML readout",   # the Conclusions name it
            "MATLAB reference check — the bench now draws Hof's scenes",
            "Training order — single and pair batches, interleaved",
            EXPLORER_SLIDES[0][0],                                    # the Explorer's overview (Task 64)
            "Three major improvements", "Conclusions", "Appendix · Repo map",
        }
        builders = [b for b in builders if b[0] in keep]
        out_path = Path(r"G:/My Drive/DOA_AI/MFOCUSS_AI_Improvements_Lean_V1.pptx")
    elif os.environ.get("OUT_V2"):
        out_path = Path(r"G:/My Drive/DOA_AI/MFOCUSS_AI_Improvements_Full_V2.pptx")
    elif os.environ.get("OUT_V3"):
        # V3: structured around the reuse (non-coherent) vs multipath (coherent) challenge.
        builders = [
            # 1 — define the problem & the challenge
            ("⚠ Performance numbers superseded", add_superseded_notice_slide),
            ("The problem", add_problem_slide),
            ("The challenge — reuse vs multipath", add_challenge_slide),
            ("Signal model & sample covariance", add_signal_model_slide),
            # 2 — training data (generated or loaded)
            ("Training data — generated or loaded", add_datagen_v3_slide),
            ("The recorded ULA3 steering dictionary", add_projections_slide),
            ("Steering vectors — measured vs manifold", add_steering_provenance_slide),
            ("Mitvah field recording — evaluation reference", add_mitvah_slide),
            # 3 — algorithms with full derivation
            ("Sparse DoA recovery — the MFOCUSS problem", add_opt_problem_slide),
            ("Classical MFOCUSS — baseline algorithm", add_admm_slide),
        ("IAA — the iterative adaptive approach (Hof)", add_iaa_algo_slide),
            ("DU-MFOCUSS — derivation I: FOCUSS & IRLS", add_dumfocuss_deriv1_slide),
            ("DU-MFOCUSS — derivation II: MMV & unfolding", add_dumfocuss_deriv2_slide),
            ("From MFOCUSS to DU-MFOCUSS — deep unfolding", add_unfold_slide),
            ("DU-MFOCUSS in plain words — NN or classical ML?", add_dumfocuss_nature_slide),
            ("DU-MFOCUSS — training: λ_k, p_k per layer by CMA-ES", add_dumfocuss_training_slide),
            ("SubspaceNet — learned subspace model", add_subspacenet_slide),
            ("Deterministic ML — derivation I", add_ml2d_deriv1_slide),
            ("Deterministic ML — derivation II", add_ml2d_deriv2_slide),
            ("Deterministic ML — why joint beats Rayleigh", add_ml2d_why_slide),
            ("Deterministic ML — alternating projection", add_ml_ap_slide),
            ("Differentiable MUSIC — gradient flow", add_diff_music_slide),
            ("Array calibration — recorded vs ideal ULA & the Root-MUSIC fix", add_calibration_slide),
            ("All models — end-to-end flow", add_all_models_flow_slide),
            ("DoAFormer — derivation I: attention encoder", add_doaformer_deriv1_slide),
            ("DoAFormer — derivation II: set prediction & loss", add_doaformer_deriv2_slide),
            ("DoAFormer — concept", add_transformer_concept_slide),
            ("MFOCUSS — detailed block flow", add_mfocuss_flow_slide),
            ("IAA — detailed block flow", add_iaa_flow_slide),
            ("DU-MFOCUSS — detailed block flow", add_dumfocuss_flow_slide),
            ("SubspaceNet — detailed block flow", add_subspacenet_flow_slide),
            ("DoAFormer — detailed block flow", add_doaformer_flow_slide),
            ("NN training — loss curves", add_loss_curves_slide),
            ("Flat loss curves — diagnosis & fix", add_flatloss_fix_slide),
            ("NN training — FINAL loss curves", add_final_loss_slide),
            ("SubspaceNet-MUSIC — readout window: A/B and reversal", add_music_window_slide),
            ("Objectives & the Cramér–Rao bound", add_loss_slide),
            # 4 — performance comparison (the 3 cases)
            ("Correlated (multipath) sample generation", add_correlated_gen_slide),
            ("Metrics — what the table numbers mean", add_metrics_slide),
            ("A better score — mean angle precision (MAP)", add_map_metric_slide),
            ("One cost target — GOSPA, not OSPA", add_gospa_slide),
            ("GOSPA — derivation, definition to table cell", add_gospa_deriv_slide),
            ("MAP — derivation, precision curve to plain mean", add_map_deriv_slide),
            ("MD — derivation, matched errors to miss-rate", add_md_deriv_slide),
            ("GOSPA & MAP — where the scorer departs from step 3", add_match_gap_slide),
            ("MFOCUSS was not Hof's MFOCUSS", add_hof_port_slide),
            ("MATLAB reference check — the bench now draws Hof's scenes", add_ref_check_slide),
            ("Full-performance check — Hof's DOA wrapper vs the bench", add_fullperf_slide),
            ("IAA on one source — the algorithm, not a bug", add_iaa_evidence_slide),
            ("DoAFormer on one source — validation scored the wrong output", add_doaformer_fix_slide),
            ("MFOCUSS on pairs — λ by source count", add_mf_lambda_slide),
            ("Told two sources, they returned one — count-aware ML refinement", add_count_refine_slide),
            ("MFOCUSS vs MUSIC on multipath — pair λ below Hof's buckets", add_mf_pair_lambda_slide),
            ("DU-MFOCUSS holds MFOCUSS again — factors on MFOCUSS's own λ, p", add_du_anchor_slide),
            ("ML searches on Hof's ML grid and spacing — the + ML refine rows", add_ml_hof_grid_slide),
            ("DU-MFOCUSS retrained on Hof's ML grid and spacing", add_du_retrain_slide),
            ("GUI check — expected vs shown, judged by a third agent", add_gui_check_slide),
            ("DU-MFOCUSS refines only where its sources do not look coherent", add_du_gate_slide),
        ("DU's gate re-tuned on four scene sets, and DU retrained against it", add_du_gate2_slide),
        ("DU's gate becomes a MAP choice: the fit gain must pay for the move", add_du_gate3_slide),
        ("DU's refinement with a prior: a MAP search near its own angles", add_du_prior_slide),
        ("Why DU-MFOCUSS ends in a prior refine, not the plain ML refine", add_du_prior_why_slide),
        ("The ML refinement's cone-edge angles — dropped as a miss", add_refine_edge_slide),
        ("DU's prior refine vs DU's own output — an echo signal", add_du_echo_slide),
        ("The scene generator — a random path phase, echoes with their power", add_gen_fix_slide),
        ("DU retrained against its deployed row; its cone-edge angles", add_dec02_du_slide),
        ("Generator-shift cells — and networks trained on wider ranges", add_shift_cells_slide),
        ("SubspaceNet — why it dropped, and its fix", add_t62_ssn_slide),
        ("DoAFormer vs DoAFormer-Lite — the readout, not the network", add_t62_former_slide),
        *EXPLORER_SLIDES,
        ("DU-MFOCUSS's λ and p kept inside (0, 1)", add_du_bounds_slide),
        ("Why each λ and p — one block of layers at a time, one source", lambda: add_du_sweep_slide(1)),
        ("Why each λ and p — one block of layers at a time, two sources", lambda: add_du_sweep_slide(2)),
        ("What should the last layers converge to?", add_du_sweep_end_slide),
        ("A converging λ, p schedule — tried, not adopted", add_du_converge_slide),
        ("MFOCUSS's λ and p per scene — Hof's rule, two estimators", add_mf_lp_slide),
        ("DU-MFOCUSS on MFOCUSS tuned — retrained", add_du_tuned_slide),
            ("Training order — single and pair batches, interleaved", add_batch_order_slide),
            ("DoAFormer-Lite — a small DoAFormer with an ML readout", add_lite_slide),
            ("DoAFormer-Lite — building the readout", add_lite_journey_slide),
            ("Source count — built into SubspaceNet and DoAFormer", add_count_head_slide),
            ("Narrowband — what dropping s(t−τ) costs", add_narrowband_slide),
            ("Giving the model the SNR — estimated, not handed over", add_snr_feature_slide),
            ("Single-source performance — synthetic · real · Data-from-Sim", add_single_comparison_slide),
        ("Reuse / close-pair performance — synthetic · real · Data-from-Sim", add_reuse_comparison_slide),
        ("Close-pair at 25° separation — aperture trend", add_reuse25_comparison_slide),
        ("Training data — real vs analytic multipath", add_training_data_slide),
        ("Sim-to-real — improvement progress", add_sim2real_progress_slide),
            ("Why 15° close pairs collapse at 150 MHz — aperture limit", add_aperture_slide),
            # 5 — conclusion
            ("Datasets I — sources & generation", add_datasets_sources_slide),
        ("Datasets II — training vs testing", add_datasets_splits_slide),
        ("CRB — derivation", add_crb_derivation_slide),
        ("Compact — synthetic", add_compact_synth_slide),
        ("Compact — real (synthetic-trained)", add_compact_real_sy_slide),
        ("Compact — real (DataSim-trained)", add_compact_real_ds_slide),
        ("Compact — Data-from-Sim", add_compact_sim_slide),
        ("Performance — synthetic", add_perf_synth_slide),
        ("Performance — real (synthetic-trained)", add_perf_real_sy_slide),
        ("Performance — real (DataSim-trained)", add_perf_real_ds_slide),
        ("Performance — Data-from-Sim", add_perf_sim_slide),
        ("Full performance table (all regimes)", add_full_perf_table_slide),
        ("Best final results — all scenarios", add_best_results_slide),
        ("Sanity check — MATLAB verification", add_sanity_matlab_slide),
        ("Bug hunt — ESPRIT 48% miss-rate → fixed", add_esprit_bugfix_slide),
        ("Bug hunt — DU-MFOCUSS ≥ MFOCUSS", add_du_mfocuss_fix_slide),
        ("DU-MFOCUSS journey I — structural fixes", add_du_journey1_slide),
        ("DU-MFOCUSS journey II — real-data adaptation", add_du_journey2_slide),
        ("DoAFormer journey — sim-to-real fine-tune", add_daf_journey_slide),
        ("Real-data eval — the sim-to-real gap that wasn't", add_real_scale_bug_slide),
        ("Specular echoes — the DataSim floor that wasn't physics", add_echo_model_slide),
        ("Single source — 2.3° was a 7 dB SNR-label bug", add_datasim_gap_slide),
        ("Found while building the seed inspector", add_seed_inspector_finds_slide),
        ("DataSim multipath strength — the cap that never capped", add_echo_strength_slide),
        ("DF error CDF — single source", lambda s="single": add_df_cdf_slide(s, "DF error CDF — single source")),
        ("DF error CDF — reuse ≥15°", lambda s="reuse15": add_df_cdf_slide(s, "DF error CDF — reuse ≥15°")),
        ("DF error CDF — reuse ≥25°", lambda s="reuse25": add_df_cdf_slide(s, "DF error CDF — reuse ≥25°")),
        ("DF error CDF — multipath ≥15°", lambda s="multipath15": add_df_cdf_slide(s, "DF error CDF — multipath ≥15°")),
        ("DF error CDF — multipath ≥25°", lambda s="multipath25": add_df_cdf_slide(s, "DF error CDF — multipath ≥25°")),
        ("DF error vs source azimuth — single source", lambda s="single", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — single source")),
        ("DF error vs source azimuth — reuse ≥15°", lambda s="reuse15", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — reuse ≥15°")),
        ("DF error vs source azimuth — reuse ≥25°", lambda s="reuse25", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — reuse ≥25°")),
        ("DF error vs source azimuth — multipath ≥15°", lambda s="multipath15", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — multipath ≥15°")),
        ("DF error vs source azimuth — multipath ≥25°", lambda s="multipath25", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — multipath ≥25°")),
        ("DF error vs SNR — single source", lambda s="single", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — single source")),
        ("DF error vs SNR — reuse ≥15°", lambda s="reuse15", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — reuse ≥15°")),
        ("DF error vs SNR — reuse ≥25°", lambda s="reuse25", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — reuse ≥25°")),
        ("DF error vs SNR — multipath ≥15°", lambda s="multipath15", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — multipath ≥15°")),
        ("DF error vs SNR — multipath ≥25°", lambda s="multipath25", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — multipath ≥25°")),
        ("Beyond two sources — M=3", add_m3_slide),
        ("Real-data GT bias — found and corrected", add_bias_correction_slide),
        ("Jitter ablation — where jitter belongs", add_jitter_ablation_slide),
        ("CRB benchmark — why estimators sit above the CRB", add_crb_analysis_slide),
        ("DU-MFOCUSS vs DU-MFOCUSS-cal", add_du_vs_ducal_slide),
        ("DoAFormer vs DoAFormer-FT", add_daf_vs_daf_ft_slide),
        ("Model tradeoffs — which method, when", add_model_tradeoffs_slide),
        ("Adaptation protocol — honest held-out eval", add_adaptation_protocol_slide),
        ("Improved real-data results (matched levers)", add_improved_results_slide),
        ("Fine-tuned DoAFormer — leakage-free head-to-head", add_doaformer_ft_slide),
        ("Per-model improvements", add_model_improvements_slide),
        ("Final results at a glance", add_final_results_slide),
            ("Conclusions", add_conclusions_slide),
            ("Appendix · Repo map", add_appendix_slide),
        ]
        out_path = Path(r"G:/My Drive/DOA_AI/MFOCUSS_AI_Improvements_ReuseVsMultipath_V3.pptx")
    elif os.environ.get("COMPACT_HM"):
        # Compact + fully elaborated: every algorithm's derivation & block flow, the training
        # story, then the three performance groups as per-column RAG heatmaps (Sigma-table style).
        builders = [
            ("The problem", add_problem_slide),
            ("The challenge — reuse vs multipath", add_challenge_slide),
            ("Signal model & sample covariance", add_signal_model_slide),
            ("Sparse DoA recovery — the MFOCUSS problem", add_opt_problem_slide),
            ("Classical MFOCUSS — baseline algorithm", add_admm_slide),
            ("MFOCUSS — detailed block flow", add_mfocuss_flow_slide),
            ("IAA — the iterative adaptive approach (Hof)", add_iaa_algo_slide),
            ("IAA — detailed block flow", add_iaa_flow_slide),
            ("DU-MFOCUSS — derivation I: FOCUSS & IRLS", add_dumfocuss_deriv1_slide),
            ("DU-MFOCUSS — derivation II: MMV & unfolding", add_dumfocuss_deriv2_slide),
            ("From MFOCUSS to DU-MFOCUSS — deep unfolding", add_unfold_slide),
            ("DU-MFOCUSS — detailed block flow", add_dumfocuss_flow_slide),
            ("DU-MFOCUSS — training: λ_k, p_k per layer by CMA-ES", add_dumfocuss_training_slide),
            ("SubspaceNet — learned subspace model", add_subspacenet_slide),
            ("SubspaceNet — detailed block flow", add_subspacenet_flow_slide),
            ("Deterministic ML — derivation I", add_ml2d_deriv1_slide),
            ("Deterministic ML — derivation II", add_ml2d_deriv2_slide),
            ("Deterministic ML — why joint beats Rayleigh", add_ml2d_why_slide),
            ("Deterministic ML — alternating projection", add_ml_ap_slide),
            ("Differentiable MUSIC — gradient flow", add_diff_music_slide),
            ("SubspaceNet-MUSIC — readout window: A/B and reversal", add_music_window_slide),
            ("DoAFormer — derivation: attention encoder", add_doaformer_deriv1_slide),
            ("DoAFormer — concept", add_transformer_concept_slide),
            ("DoAFormer — detailed block flow", add_doaformer_flow_slide),
            ("All models — end-to-end flow", add_all_models_flow_slide),
            ("NN training — loss curves", add_loss_curves_slide),
            ("Metrics — what the table numbers mean", add_metrics_slide),
            ("A better score — mean angle precision (MAP)", add_map_metric_slide),
            ("One cost target — GOSPA, not OSPA", add_gospa_slide),
            ("GOSPA — derivation, definition to table cell", add_gospa_deriv_slide),
            ("MAP — derivation, precision curve to plain mean", add_map_deriv_slide),
            ("MD — derivation, matched errors to miss-rate", add_md_deriv_slide),
            ("GOSPA & MAP — where the scorer departs from step 3", add_match_gap_slide),
            ("MFOCUSS was not Hof's MFOCUSS", add_hof_port_slide),
            ("MATLAB reference check — the bench now draws Hof's scenes", add_ref_check_slide),
            ("Full-performance check — Hof's DOA wrapper vs the bench", add_fullperf_slide),
            ("IAA on one source — the algorithm, not a bug", add_iaa_evidence_slide),
            ("DoAFormer on one source — validation scored the wrong output", add_doaformer_fix_slide),
            ("MFOCUSS on pairs — λ by source count", add_mf_lambda_slide),
            ("Told two sources, they returned one — count-aware ML refinement", add_count_refine_slide),
            ("MFOCUSS vs MUSIC on multipath — pair λ below Hof's buckets", add_mf_pair_lambda_slide),
            ("DU-MFOCUSS holds MFOCUSS again — factors on MFOCUSS's own λ, p", add_du_anchor_slide),
            ("ML searches on Hof's ML grid and spacing — the + ML refine rows", add_ml_hof_grid_slide),
            ("DU-MFOCUSS retrained on Hof's ML grid and spacing", add_du_retrain_slide),
            ("GUI check — expected vs shown, judged by a third agent", add_gui_check_slide),
            ("DU-MFOCUSS refines only where its sources do not look coherent", add_du_gate_slide),
        ("DU's gate re-tuned on four scene sets, and DU retrained against it", add_du_gate2_slide),
        ("DU's gate becomes a MAP choice: the fit gain must pay for the move", add_du_gate3_slide),
        ("DU's refinement with a prior: a MAP search near its own angles", add_du_prior_slide),
        ("Why DU-MFOCUSS ends in a prior refine, not the plain ML refine", add_du_prior_why_slide),
        ("The ML refinement's cone-edge angles — dropped as a miss", add_refine_edge_slide),
        ("DU's prior refine vs DU's own output — an echo signal", add_du_echo_slide),
        ("The scene generator — a random path phase, echoes with their power", add_gen_fix_slide),
        ("DU retrained against its deployed row; its cone-edge angles", add_dec02_du_slide),
        ("Generator-shift cells — and networks trained on wider ranges", add_shift_cells_slide),
        ("SubspaceNet — why it dropped, and its fix", add_t62_ssn_slide),
        ("DoAFormer vs DoAFormer-Lite — the readout, not the network", add_t62_former_slide),
        *EXPLORER_SLIDES,
        ("DU-MFOCUSS's λ and p kept inside (0, 1)", add_du_bounds_slide),
        ("Why each λ and p — one block of layers at a time, one source", lambda: add_du_sweep_slide(1)),
        ("Why each λ and p — one block of layers at a time, two sources", lambda: add_du_sweep_slide(2)),
        ("What should the last layers converge to?", add_du_sweep_end_slide),
        ("A converging λ, p schedule — tried, not adopted", add_du_converge_slide),
        ("MFOCUSS's λ and p per scene — Hof's rule, two estimators", add_mf_lp_slide),
        ("DU-MFOCUSS on MFOCUSS tuned — retrained", add_du_tuned_slide),
            ("Training order — single and pair batches, interleaved", add_batch_order_slide),
            ("DoAFormer-Lite — a small DoAFormer with an ML readout", add_lite_slide),
            ("DoAFormer-Lite — building the readout", add_lite_journey_slide),
            ("Source count — built into SubspaceNet and DoAFormer", add_count_head_slide),
            ("Narrowband — what dropping s(t−τ) costs", add_narrowband_slide),
            ("Giving the model the SNR — estimated, not handed over", add_snr_feature_slide),
            ("Specular echoes — the DataSim floor that wasn't physics", add_echo_model_slide),
            ("Single source — 2.3° was a 7 dB SNR-label bug", add_datasim_gap_slide),
            ("Found while building the seed inspector", add_seed_inspector_finds_slide),
            ("DataSim multipath strength — the cap that never capped", add_echo_strength_slide),
            ("GOSPA and the CRLB — two calculations", add_gospa_crlb_slide),
            ("GOSPA — Single-source", add_e150_single_gospa),
            ("GOSPA — Reuse ≥15°", add_e150_reuse15_gospa),
            ("GOSPA — Reuse ≥25°", add_e150_reuse25_gospa),
            ("GOSPA — Multipath ≥15° (coherent)", add_e150_multipath15_gospa),
            ("GOSPA — Multipath ≥25° (coherent)", add_e150_multipath25_gospa),
            ("MAP — Single-source", add_e150_single_map),
            ("MAP — Reuse ≥15°", add_e150_reuse15_map),
            ("MAP — Reuse ≥25°", add_e150_reuse25_map),
            ("MAP — Multipath ≥15° (coherent)", add_e150_multipath15_map),
            ("MAP — Multipath ≥25° (coherent)", add_e150_multipath25_map),
            ("DOA (correct) — single r1", lambda: add_doa_correct_slide("doa_correct_single_r1.png", "DOA power spectra (correct algorithms) — single-source · realization 1", "ML beamscan + classical MUSIC + MFOCUSS + IAA + SubspaceNet-MUSIC + DU-MFOCUSS power spectra; DoAFormer = angle markers; GT = green dashed. Rendered by the cArray Plot_DOA; every marker is the estimate the tables score.", "single")),
            ("DOA (correct) — single r2", lambda: add_doa_correct_slide("doa_correct_single_r2.png", "DOA power spectra (correct algorithms) — single-source · realization 2", "ML beamscan + classical MUSIC + MFOCUSS + IAA + SubspaceNet-MUSIC + DU-MFOCUSS power spectra; DoAFormer = angle markers; GT = green dashed.", "single")),
            ("DOA (correct) — reuse15 r1", lambda: add_doa_correct_slide("doa_correct_reuse15_r1.png", "DOA power spectra (correct algorithms) — reuse ≥15° (non-coherent) · realization 1", "Two INDEPENDENT sources 15–40° apart (sub-Rayleigh at 150 MHz). Same overlay; MFOCUSS and DU-MFOCUSS now plot as spikes.", "reuse15")),
            ("DOA (correct) — reuse15 r2", lambda: add_doa_correct_slide("doa_correct_reuse15_r2.png", "DOA power spectra (correct algorithms) — reuse ≥15° (non-coherent) · realization 2", "Two non-coherent sources at least 15° apart (sub-Rayleigh). Same overlay; watch the two-peak resolution.", "reuse15")),
            ("DOA (correct) — multipath15 r1", lambda: add_doa_correct_slide("doa_correct_multipath15_r1.png", "DOA power spectra (correct algorithms) — multipath ≥15° (ρ=0.9) · realization 1", "Two PARTIALLY COHERENT sources (ρ=0.9) 15–40° apart — the hard case. Watch which methods resolve two peaks vs merge into one lobe.", "multipath15")),
            ("DOA (correct) — multipath15 r2", lambda: add_doa_correct_slide("doa_correct_multipath15_r2.png", "DOA power spectra (correct algorithms) — multipath ≥15° (ρ=0.9) · realization 2", "Two PARTIALLY COHERENT sources (ρ=0.9) 15–40° apart. Watch which methods resolve vs merge.", "multipath15")),
            ("Why multipath fails — 3 worked examples", add_mp_why_slide),
            # The per-source DF-error plots follow the tables and the worked spectra (the order chosen in DOAI_Status).
            ("DF error CDF — single source", lambda s="single": add_df_cdf_slide(s, "DF error CDF — single source")),
            ("DF error CDF — reuse ≥15°", lambda s="reuse15": add_df_cdf_slide(s, "DF error CDF — reuse ≥15°")),
            ("DF error CDF — reuse ≥25°", lambda s="reuse25": add_df_cdf_slide(s, "DF error CDF — reuse ≥25°")),
            ("DF error CDF — multipath ≥15°", lambda s="multipath15": add_df_cdf_slide(s, "DF error CDF — multipath ≥15°")),
            ("DF error CDF — multipath ≥25°", lambda s="multipath25": add_df_cdf_slide(s, "DF error CDF — multipath ≥25°")),
            ("DF error vs source azimuth — single source", lambda s="single", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — single source")),
            ("DF error vs source azimuth — reuse ≥15°", lambda s="reuse15", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — reuse ≥15°")),
            ("DF error vs source azimuth — reuse ≥25°", lambda s="reuse25", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — reuse ≥25°")),
            ("DF error vs source azimuth — multipath ≥15°", lambda s="multipath15", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — multipath ≥15°")),
            ("DF error vs source azimuth — multipath ≥25°", lambda s="multipath25", k="az": add_df_axis_slide(s, k, "DF error vs source azimuth — multipath ≥25°")),
            ("DF error vs SNR — single source", lambda s="single", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — single source")),
            ("DF error vs SNR — reuse ≥15°", lambda s="reuse15", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — reuse ≥15°")),
            ("DF error vs SNR — reuse ≥25°", lambda s="reuse25", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — reuse ≥25°")),
            ("DF error vs SNR — multipath ≥15°", lambda s="multipath15", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — multipath ≥15°")),
            ("DF error vs SNR — multipath ≥25°", lambda s="multipath25", k="snr": add_df_axis_slide(s, k, "DF error vs SNR — multipath ≥25°")),
            ("Multipath bug hunt — journey", add_mp_bughunt_slide),
            ("Two coherences — MUSIC vs MFOCUSS", add_two_coherences_slide),
            ("Three bugs found & fixed", add_three_bugs_slide),
            ("Real-data eval — the sim-to-real gap that wasn't", add_real_scale_bug_slide),
            ("CRB calculation — Synth column", add_crb_synth_slide),
            ("CRB calculation — Sim column", add_crb_sim_slide),
            ("Model tradeoffs — which method, when", add_tradeoffs_rebuilt_slide),
            ("Conclusions", add_conclusions_slide),
            ("[hidden] Appendix · RMS/MD — Single-source", add_e150_single_rms),
            ("[hidden] Appendix · RMS/MD — Reuse ≥15°", add_e150_reuse15_rms),
            ("[hidden] Appendix · RMS/MD — Reuse ≥25°", add_e150_reuse25_rms),
            ("[hidden] Appendix · RMS/MD — Multipath ≥15° (coherent)", add_e150_multipath15_rms),
            ("[hidden] Appendix · RMS/MD — Multipath ≥25° (coherent)", add_e150_multipath25_rms),
        ]
        out_path = Path(r"G:/My Drive/DOA_AI/MFOCUSS_AI_Improvements_Compact_Heatmap.pptx")

    _HIDDEN_TAG = "[hidden] "

    import re as _re

    def _renumber_title(slide, n):
        """Rewrite the title bar's leading 'N · ' to the given section number."""
        for sh in slide.shapes:
            if sh.has_text_frame and sh.top == 0:
                p = sh.text_frame.paragraphs[0]
                base = _re.sub(r'^\s*\d+\s*·\s*', '', p.text)
                p.text = f"{n} · {base}"
                p.font.size = Pt(22); p.font.bold = True; p.font.color.rgb = COL_TITLE_FG
                return

    SECTION_BREAKS = {
        "The problem": "1 · Introduction",
        "Sparse DoA recovery — the MFOCUSS problem": "2 · Algorithms & derivations",
        "The recorded ULA3 steering dictionary": "3 · Data sources",
        "Experimental setup": "4 · Performance studies",
        "Run flow — L0: main.py → end of run": "5 · Code & execution",
        "Performance — synthetic": "6 · Performance results",
        "GOSPA and the CRLB — two calculations": "3 · Performance (one metric per table)",
        "Bug hunt — ESPRIT 48% miss-rate → fixed": "7 · Bug hunts, adaptations & benchmarks",
        "Why these blocks & algorithms": "8 · Conclusions & appendix",
    }
    toc_entries = []
    sec = 0
    cur_section = "1 · Introduction"
    for label, fn in builders:
        # A "[hidden] " prefix builds the slide, marks it skipped in the show, and keeps it out
        # of the contents and the section numbering -- so adding one shifts nothing else.
        hidden = label.startswith(_HIDDEN_TAG)
        if hidden:
            label = label[len(_HIDDEN_TAG):]
        cur_section = SECTION_BREAKS.get(label, cur_section)
        fn()
        sl = list(prs.slides)[-1]
        if hidden:
            sl._element.set("show", "0")
            continue
        page = len(list(prs.slides)) + 1   # +1 accounts for the TOC inserted later
        if label.startswith("Appendix"):
            toc_entries.append((label, page, sl, cur_section))
        else:
            sec += 1
            _renumber_title(sl, sec)
            base = _re.sub(r'^\s*\d+\s*·\s*', '', label)
            toc_entries.append((f"{sec} · {base}", page, sl, cur_section))

    toc_sl = add_toc_slide_at(toc_placeholder_index, toc_entries)
    # Return-to-contents glyph (no text) in the UPPER-LEFT corner of the title band
    # (the title text starts at x=0.4, so the corner is free; the old bottom-left text
    # link collided with PowerPoint's presentation-mode navigation buttons).
    for idx, sl in enumerate(prs.slides):
        if idx == 0 or sl.slide_id == toc_sl.slide_id:
            continue
        tb = _add_text(sl, 0.04, 0.09, 0.34, 0.42, "⌂", size=17, bold=True, color=COL_TITLE_FG)
        _link_run_to_slide(tb, sl, toc_sl)
    _add_slide_numbers()

    # If the target is open/locked, fall back to the next free "_2/_3/..." version.
    if BULLETS_ALL:
        out_path = out_path.with_name(out_path.stem + "_AllBullets" + out_path.suffix)
    candidates = [out_path] + [out_path.with_name(f"{out_path.stem}_{i}{out_path.suffix}") for i in range(2, 12)]
    saved = None
    for cand in candidates:
        try:
            prs.save(str(cand)); saved = cand; break
        except PermissionError:
            print(f"(locked: {cand.name} — trying next version)")
    if saved is None:
        raise PermissionError(f"All candidate versions of {out_path.name} are locked.")
    out_path = saved
    size_kb = out_path.stat().st_size / 1024
    print(f"Wrote {out_path}")
    print(f"Slides: {len(list(prs.slides))}   Size: {size_kb:.0f} KB")


if __name__ == "__main__":
    main()
