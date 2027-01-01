"""The student decks (Task 77, 2026-12-26): DoA estimation for an EE student who knows algebra and basic neural networks.

The user (2026-12-26): "make a new standalone deck and presentation for the students"; "above each equation we want a
title with explanation of that step of equation (one liner)"; "add another line of explanation to each equation step and
make each step asign a new parameter, as done in papers"; "fully understandable by someone who knows only basic ee
coures like dsp, algebra and basic nn". (2026-12-27): "draw block diagram and explain each block"; "put a button with
hyperlink to an appendix that shows the full mathematical derivation"; "the legend shgoud be in one place in a slide and
contain only the necessary parameters for this slide"; "the name of each algoruthm should be big in the colored title".

  self     DOA_AI_Students.pptx          self-study: basics, 13 algorithm chapters, comparison
  lecture  DOA_AI_Students_Lecture.pptx  a talk: some basics, five methods, comparison, with speaker notes

The steps (title, an equation that defines something new, one line in plain words) live in student_steps.py;
student_blocks.py has the block diagrams and says which steps, pictures and derivations a slide shows; student_figs.py
draws the pictures; student_appendix.py has the derivations, each with a check on the deck's own scenes. The
chapters' other slides reuse the interview decks' primer content (interview_primer.SPECS), so a fix there reaches these
decks too; student_text.py adds the student wording, the pseudocode and the lecture plan. Every legend is read off its
slide (detect), and check_steps asserts that every defined quantity is used later. Both decks go through the sanitized
interview deck's name replacements and leak check, notes included.

Run: python deck/build_student_deck.py [self|lecture]   (CPU; without an argument: both, one after the other)
Check: python deck/tools/check_student_deck.py; as text, for a reader or a verifier: python deck/tools/dump_student_deck.py
"""
import functools
import hashlib
import itertools
import json
import re
import sys

VARIANTS = {"self": "", "lecture": "_Lecture"}
VARIANT = sys.argv[1] if len(sys.argv) > 1 else None
if __name__ == "__main__" and VARIANT is None:
    import subprocess
    for v in VARIANTS:
        subprocess.run([sys.executable, __file__, v], check=True)
    raise SystemExit
sys.argv = [sys.argv[0], "san"]            # the interview builder's public variant: sanitized text and plots, leak check

import numpy as np
import matplotlib.pyplot as plt
from PIL import ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
import build_interview_deck as IV
import interview_primer as PR
import student_appendix as SA
import student_blocks as SB
import student_figs as SF
import student_steps as SS
import student_text as TX
import pptx_runs

A, B, C, I, Z = IV.A, IV.B, IV.C, IV.I, IV.Z
LECTURE = VARIANT == "lecture"
OUT = IV.OUT.with_name(f"DOA_AI_Students{VARIANTS[VARIANT]}.pptx")
KEYS = [k for k, _, _ in TX.CHAPTERS if not LECTURE or k in TX.LECTURE]
CH = {k: i for i, k in enumerate(KEYS, 1)}                     # algorithm -> its chapter in this deck
N_CMP = len(KEYS) + 1                                         # the comparison chapter
NAME_OF = {k: (n, th) for k, n, th in TX.CHAPTERS}
LX, LW, RX, RW, TOP, BOTTOM = 0.4, 8.0, 8.62, 4.3, 1.14, 7.42  # steps on the left, pictures on the right, below the title band
BAND, STRIP_Y, STRIP_H = 1.0, 1.08, 0.3                       # the title band; the strip of blocks under it [in]
FIG, FIG_H = (4.3, 2.1), 2.2                                  # a picture as drawn; its height on a slide at most [in]
NAME_PT, SUB_PT, IDEA_PT = 30, 16, 16                                      # the title band: the algorithm, and this slide's title
EQ_PT, TITLE_PT, WHY_PT, BUL_PT, PSEUDO_PT = 15, 14, 12.5, 12.5, 13
TITLE_H, INDENT, GAP, GAP_MIN = 0.28, 0.24, 0.16, 0.03        # [in]
BTN_W, BTN_H = 1.95, 0.25                                     # a "Derivation" button [in]
LEG_PT, LEG_X, LEG_W, LEG_PITCH, ROW_GAP = 10.5, 0.35, 12.63, 4.15, 0.02    # the one legend at the bottom [pt, in]
LEG_CM, LEG_SYM = 10.0, (1.25, 1.75, 2.25, 2.75, 3.25, 3.75)  # one column's width without its gaps; its symbol part [cm]
MAX_WORDS = 17                                                # per sentence
TOY = dict(n=200, snr_db=20.0, lr=0.3, steps=40, seed=0)      # the one-neuron training run of the basics
MINUTES = []                                                  # the lecture's (time, may be skipped) per slide
MIN_STEP, MIN_SLIDE = 0.33, 0.3                               # the lecture's time per equation and per slide [min]
SLIDES = []                                                   # per slide with a legend: what it shows and its rows (checks)
LOG, NOFIT = [], []
LEGENDS = set()                                               # slides that have their legend already
COL_FRAME, WHITE = RGBColor(190, 196, 204), RGBColor(255, 255, 255)
DER_NO, DER_FROM = {}, {}                                     # derivation -> its number; -> the slides that open it
CUR = dict(no=0, name="", theme="Overview", c=0, key="basics")
FIGTXT = {}                                                   # plot name -> the strings drawn in it
TERMS = [("The sign :=", "we define the left side to be the right side."),
         ("Azimuth:", "the wave's direction; 0° is straight ahead."),
         ("Fingerprint:", "the phases a direction leaves on the array; its name is steering vector."),
         ("Complex number:", "a size and a phase in one number; a phase shift turns it."),
         ("Grid:", f"the angles we try, {IV.GRID:g}° apart."),
         ("Cone:", f"the range we search, ±{IV.CONE:g}°."),
         ("Scene:", "one recording: 5 antennas, 8 snapshots."),
         ("Element:", "one antenna of the array."),
         ("Coherent:", "two paths that carry copies of one signal."),
         ("ML:", "maximum likelihood, the angles that make the data least surprising."),
         ("Refine:", "a last polish of the angles with ML."),
         ("Raw:", "a method's own angles, before the refine."),
         ("Seed:", "a starting angle for the refine."),
         ("Lobe:", "one hill of a curve over the angles."),
         ("Least squares:", "the fit with the smallest squared error."),
         ("Noise subspace:", "the directions of the data that hold only noise."),
         ("Prior:", "what we believe about an angle before the fit."),
         ("MAP:", "maximum a posteriori: the most probable angle, given the data and a prior."),
         ("MVDR:", "a beam that keeps its own direction and suppresses the others as far as it can."),
         ("Token:", "one row of numbers that a transformer reads as one item."),
         ("Encoder:", "network layers that turn the input into useful features."),
         ("Decoder:", "network layers that turn those features into the answer."),
         ("Cross-entropy:", "a loss for yes-or-no predictions."),
         ("Test setting:", "one mix of source spacing, echo or not, and training and test data.")]


# ================================================================ wording
def chapter(key):
    if key == "ref" and LECTURE:                              # the lecture shows the refine at the end of the MUSIC chapter
        key = "music"
    return f"chapter {CH[key]}" if key in CH else "the self-study deck"


def refs(x):
    """{key} -> that algorithm's chapter; {Key}: with a capital letter."""
    if isinstance(x, (list, tuple)):
        return type(x)(refs(v) for v in x)
    x = x.replace("{lik}", "see " + ("the self-study deck" if LECTURE else "slide 0.9"))
    for k, _, _ in TX.CHAPTERS:
        x = x.replace("{%s}" % k, chapter(k)).replace("{%s}" % k.capitalize(), chapter(k).capitalize())
    return x


def reword(x, used):
    """The student wording applied to every string of a nested content structure."""
    if isinstance(x, dict):
        return {k: reword(v, used) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(reword(v, used) for v in x)
    if not isinstance(x, str):
        return x
    for a, b in TX.WORDING:
        if a in x:
            used.add(a)
            x = x.replace(a, refs(b))
    for a, b in TX.WORDING_RE:
        y = re.sub(a, b, x)
        if y != x:
            used.add(a)
        x = y
    return x


def student_specs():
    used = set()
    S = {}
    for key, P in PR.SPECS.items():
        P = {**P, "steps": [{k: v for k, v in s.items() if k != "lines"} for s in P["steps"]]}   # student_steps has the lines
        P = reword(P, used)
        left = dict(TX.IDEA.get(key, {}))
        P["paper"] = [(a, left.pop(a, b)) for a, b in P["paper"]]
        assert not left, (key, left)
        P["paper"] = [r for r in P["paper"] if r[0] not in TX.DROP_PAPER]
        P["verdict"]["rows"] = [r for r in P["verdict"]["rows"] if not r[0].startswith(TX.DROP_VERDICT)]
        S[key] = P
    raw = {m: np.mean([C.g4(s, c, C.RAW[m]) for s in IV.PAIRS for c in IV.CO]) for m in (IV.DU, IV.MFT)}
    row = next(r for r in S["du"]["verdict"]["rows"] if r[0].startswith("Better than the algorithm"))
    row[1] = (f"two-source GOSPA raw {raw[IV.DU]:.2f}° vs MFOCUSS tuned {raw[IV.MFT]:.2f}°; "
              f"after their refines {IV.pair(IV.DU):.2f}° vs {IV.pair(IV.MFT):.2f}°")
    rules = [a for a, _ in TX.WORDING + TX.WORDING_RE]
    assert not set(rules) - used, f"wording rules that match nothing: {sorted(set(rules) - used)}"
    return S


# ================================================================ the steps: title, defining equation, plain explanation
@functools.lru_cache(None)
def size_of(tex, pt):
    return A.tex_size(A.tex_png(tex, pt))


@functools.lru_cache(None)
def _font(bold):
    return ImageFont.truetype("calibrib.ttf" if bold else "calibri.ttf", 200)


def text_w(s, pt, bold=False):
    """The width [in] of a line of slide text; 3 % more than measured, because viewers differ."""
    return 1.03 * _font(bold).getlength(s) / 200 * pt / 72


def text_h(s, w, pt, bold=False):
    """The height [in] of a paragraph in a column w wide, wrapped word by word."""
    n, line = 1, ""
    for q in s.split():
        if line and text_w(f"{line} {q}", pt, bold) > w:
            n, line = n + 1, q
        else:
            line = f"{line} {q}".strip()
    return n * pt * 1.2 / 72


def bul_h(items, w, pt):
    """The height [in] of A.bullets."""
    return sum(text_h("•  " + (q if isinstance(q, str) else " ".join(q)), w - 0.2, pt) + 5 / 72 for q in items)


def para(sl, x, y, w, h, s, pt, color=None):
    """Plain text at a fixed size (A.text turns long strings into bullets)."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_top = tf.margin_bottom = 0
    r = tf.paragraphs[0].add_run()
    r.text, r.font.size, r.font.color.rgb = s, Pt(pt), color or A.COL_TEXT


# ================================================================ which symbols a slide shows
MATH = re.compile(r"\$([^$]*)\$")
_I = r"[0-9A-Zmtgiknblu]"
INDEX = rf"(?:{_I}|\\ell|\{{(?:{_I}|['|+\-]|\\tau|\\ell|\\Pi\(m\))+\}})"
LOOSE = [(r"[mtgiknubl]|\\ell|\{n'\}", INDEX), (r"\{[mng],[tg]\}", rf"\{{{_I}'?,{_I}'?\}}"), (r"\{n\|n'\}", r"\{[n\d]\|?n'*\}")]   # an index -> its other values
_RX = {"herm": [r"\^(?:H|\{[^{}]*H\})(?![a-zA-Z])"], "transp": [r"\^T(?![a-zA-Z])"], "fro": [r"\\rVert_F"],
       "st_norm": [r"\\rVert(?!_F)"], "st_conj": [r"\\overline"], "st_dB": [r"\\operatorname\{dB\}"],
       "pr_tok": [r"(?<![a-zA-Z~}])R_\d", r"(?<![a-zA-Z~}])x_\d"], "Xb": [r"\\bar\{\\mathbf~X\}", r"\\bar\{\\mathbf~x\}_t"],
       "logit": [r"\\operatorname\{logit\}"], "pr_nn": [],
       "deta": [r"\\Delta(?:\\eta_g|\{?P_g\}?)"], "eta": [r"(?<!\\Delta)(?<!\\Delta\{)(?:\\eta_g|\{?P_g\}?)(?![a-zA-Z])"],   # P_g: its name in the plots
       "st_vt": [r"\\vartheta_\d"], "w": [r"(?<![a-zA-Z_])w(?=\(\\rho)"],
       "pr_Phi": [r"(?:\\hat\{\\boldsymbol\\Phi\}|\\boldsymbol\\Phi)\^\{\([^{}]*\)\}", r"\\boldsymbol\\Phi(?![_^])"]}
_WORDS = (r"\\(?:mathrm|operatorname)\{(?:new|diag|mean|std|Re|Im|const|deg|rad|noise|rank)\}|\\text\{[^{}]*\}|\\(?:begin|end)\{bmatrix\}|e(?=\^)")
_CMDS = set("""displaystyle tfrac frac sum prod sqrt big Big bigg Bigg left right lVert rVert cdots dots ldots times to leftarrow
Rightarrow bmod propto approx le ge in infty mid quad qquad cdot pm min max arg ln log sin cos tanh circ mathrm mathbf boldsymbol
mathcal operatorname exp sim ne perp ll gg Leftrightarrow bar tilde hat partial det mathbb text star ast dfrac""".split())
_PLAIN = [("λ", "lam"), ("σ", "sig"), ("β", "beta"), ("κ", "kap"), ("θ", "theta"), ("ϱ", "vrho"), (r"\bX\b", "X"), (r"\bB\b", "Bm"),
          (r"\bN\b", "N"), (r"\bM\b", "M"), (r"\bT\b", "T"), (r"\bNT\b", "N"), (r"\bNT\b", "T"), (r"\bQ, K, V\b", "pr_QKV"),
          (r"\b(?:row|angle) g\b", "g"), (r"\bsource m\b", "m"), (r"\b(?:antenna|[Tt]oken) n\b", "nel"), (r"\biteration k\b", "k"),
          (r"\bp\b", "p"), (r"\bmatrix A\b", "A"), (r"\braised H\b", "herm"), (r"\bshare r\b", "r"), (r"\bentropy H\b", "H")]


def _n(t):
    """LaTeX without spaces; ~ ends a command before a letter; no braces around one token; N T as N|T."""
    t = re.sub(r"\\\\|&|\\[,;!: ]", " ", t)
    t = re.sub(r"(\\[a-zA-Z]+)\s+(?=[a-zA-Z])", r"\1~", t)
    t = re.sub(r"\s|\{\}", "", t)
    t = re.sub(r"([_^])\{(\\[a-zA-Z]+)\}(?=[a-zA-Z])", r"\1\2~", t)
    t = re.sub(r"([_^])\{(\w|\\[a-zA-Z]+)\}", r"\1\2", t)
    return re.sub(r"(\\(?:mathrm|operatorname|text|begin|end)\{[^{}]*\}|\\[a-zA-Z]+)|([a-zA-Z])(?=[a-zA-Z])", lambda m: m[1] or m[2] + "|", t)


def _alts(tex):
    """'\\lambda_k,\\ p_k' -> both; commas inside braces or parentheses do not split."""
    out, d = [""], 0
    for c in re.sub(r"\\[, ]", "", tex):
        d += {"{": 1, "(": 1, "}": -1, ")": -1}.get(c, 0)
        if c == "," and not d:
            out.append("")
        else:
            out[-1] += c
    return [q for q in out if q.strip()]


@functools.lru_cache(None)
def patterns():
    """([(regex, key)] in matching order, {letter: key}) of every symbol these decks explain. An index may take other
    values (theta_m also shows theta_1), unless a symbol of its own has that index."""
    found, single = [], {}
    for k in (*SS.SYM, *SS.MEANING, *SA.SYM):
        found += [(-99, 0, rx, k) for rx in _RX.get(k, [])]
        for q in () if k in _RX else _alts(A.SYM[k][0]):
            q = _n(q)
            if q == r"\Pr(\cdot)" or not q.startswith(r"\Pr"):
                q = re.sub(r"\((?:[^()]|\([^()]*\))*\)$", "", q)
            if len(q) == 1:
                assert q not in single, (q, k, single[q])
                single[q] = k
                continue
            start = r"(?<![a-zA-Z\\])(?<!\\mathcal~)(?<!\\mathbf~)" if q[0].isalpha() else ""
            end = r"(?![a-zA-Z])" if re.search(r"\\[a-zA-Z]+$", q) else ""
            if not (re.search(r"_(?:\{.*\}|\\?\w+)(?:\^(?:\{.*\}|\\?\w+))?$", q) or q.startswith(r"\operatorname")):
                end += rf"(?:_{INDEX})?" if "^" in q else "(?!_)"
            found.append((-len(q), 0, start + re.escape(q) + end, k))
            m, other = next(((m, r) for i, r in LOOSE if (m := re.fullmatch(rf"(.*)_(?:{i})", q))), (None, ""))
            w = re.escape(m[1]) + "_" + other if m else re.escape(q)
            v = re.sub(r"\\\^\\\{\\\(.\\\)\\\}", lambda _: r"\^\{\([^{}]*\)\}", w)      # ^{(k)}: any iteration
            if k != "st_thb" and (m or v != w):               # theta_1 is source 1's angle, not example 1's
                found.append((-len(q), 1, start + v, k))
    return [(re.compile(rx), k) for _, _, rx, k in sorted(found, key=lambda x: x[:2])], single


def detect(tex, where=""):
    """The keys of all symbols in a string's formulas, in order of appearance; anything unexplained is an error."""
    pats, single = patterns()
    out = []
    for m in MATH.findall(tex):
        t, hits = _n(m), []
        t = re.sub(r"\\sum_(\{[^{}]*\}|\w)(?:\^(\{[^{}]*\}|\w))?", lambda q: f" {q[1]} {q[2] or ''} ".ljust(len(q[0])), t)
        for rx, k in pats:
            def eat(q):
                hits.append((q.start(), k))
                left = "".join(re.findall(r"\\(?:tau|Pi|ell)", q[0][q[0].rfind("_"):])) if "_" in q[0] and k not in ("tau", "Pi", "ell", "st_lm", "Ri") else ""
                return left.ljust(len(q[0]))
            t = rx.sub(eat, t)
        t = re.sub(_WORDS, lambda q: " " * len(q[0]), t)
        for q in re.finditer(r"\\([a-zA-Z]+)|(n'+|[a-zA-Z])", t):
            if q[2] and q[2][1:]:
                hits.append((q.start(), "pr_nn"))
            elif q[2]:
                assert q[2] in single, f"{where}: no legend entry for {q[2]!r} in {m}   [left: {t.strip()}]"
                hits.append((q.start(), single[q[2]]))
            else:
                assert q[1] in _CMDS, f"{where}: no legend entry for \\{q[1]} in {m}   [left: {t.strip()}]"
        out += [k for _, k in sorted(hits)]
    return list(dict.fromkeys(out))


def keys_of(texs, figs=(), plain="", where=""):
    """Every symbol of these lines, these pictures and this plain text."""
    out = [k for t in texs + [plain] + [q for f in figs for q in FIGTXT[f]] for k in detect(t, where)]
    return list(dict.fromkeys(out + [k for rx, k in _PLAIN if re.search(rx, plain)]))


def rows_of(keys):
    """The legend of a slide: its symbols without the common ones. Where sources are moved one by one, m gets its own row."""
    keys = ["st_mnow" if k == "m" and CUR["key"] in ("mlap", "ref") else k for k in keys]
    keys = [k for k in keys if k not in SB.COMMON]
    for k in keys:
        for q in detect(A.SYM[k][1], f"the legend row of {k}"):
            if q not in keys and q not in SB.COMMON:
                LOG.append(f"slide {len(B.prs.slides)}: the row of {k} uses {q}, which has no row")
    return keys


def check_steps(order):
    """Every step defines something; every defined quantity is used later (in the slides of `order`, [(name, slide or
    recipe lines)]) unless the step is marked as the end of its chain; the explanations are short sentences."""
    bad, later = [], set()
    for name, p in reversed(order):
        if isinstance(p, list):
            later |= {k for t in p for k in detect(t, name)}
            continue
        for s in reversed(p["steps"]):
            has = detect(s["eq"], f"{name}: {s['title']}")
            bad += [f"{name}: {s['title']}: {k} is not in the equation" for k in s["new"] if k not in has]
            if not s["rule"] and (not s["new"] or not re.search(r":=|:\\propto|\\leftarrow", s["eq"])):
                bad.append(f"{name}: {s['title']}: defines nothing")
            parts = [detect(f"${q}$", name) for m in MATH.findall(s["eq"]) for q in re.split(r"\\q?quad", m)]   # defined and used in one line
            bad += [f"{name}: {s['title']}: {k} is never used" for k in s["new"] if k not in later and not s["end"] and sum(k in q for q in parts) < 2]
            later = (later - set(s["new"])) | set(has)
            for q in re.split(r"(?<=[.!?:;])\s+", f"{s['title']}. {s['why']}"):
                if len(re.findall(r"[^\s]*\w[^\s]*", q)) > MAX_WORDS:
                    bad.append(f"{name}: too long: {q}")
    return bad[::-1]


# ================================================================ legend: rows of one size, poured into columns
def _row(cells, a, pt=LEG_PT, total=LEG_CM):
    b, c = total - 1.05 - a, 1.05
    return A.tex_png(rf"\begin{{tabular}}{{@{{}}>{{\raggedright\arraybackslash}}p{{{a}cm}}@{{\hspace{{0.15cm}}}}>{{\raggedright\arraybackslash}}"
                     rf"p{{{b:g}cm}}@{{\hspace{{0.15cm}}}}p{{{c}cm}}@{{}}" + rf"}}{cells}\end{{tabular}}", pt)


def _sym(key):
    sym = A.SYM[key][0]
    if key in ("st_ga", "st_cgl", "Wqkv", "pr_WMSA", "st_nlost"):   # very wide: let the line break after a comma
        return [f"${q}$" for q in re.sub(r",(?:\\ )?", ",$ $", sym).split("$ $")]
    return [f"${sym}$"]


@functools.lru_cache(None)
def sym_cm(key):
    return max(size_of(q, LEG_PT)[0] for q in _sym(key)) * 2.54


def row_png(key, a, pt=LEG_PT, total=LEG_CM):
    return _row(rf"{' '.join(_sym(key))} & {A.SYM[key][1]} & {A.SYM[key][2]}", a, pt, total)


def head_png(a, pt=LEG_PT, total=LEG_CM):
    return _row(r"\textbf{Symbol} & \textbf{Meaning} & \textbf{Units}", a, pt, total)


def leg_plan(keys, n):
    """(symbol column [cm], rows per column, height): the rows in n columns, in order, the tallest as low as possible."""
    a = next(q for q in LEG_SYM if q >= max(map(sym_cm, keys)))
    hs = [A.tex_size(row_png(k, a))[1] + ROW_GAP for k in keys]
    best = None
    for c in reversed(list(itertools.combinations_with_replacement(range(len(keys) + 1), n - 1))):      # equal heights: fill from the left
        cut = (0, *c, len(keys))
        h = max(sum(hs[i:j]) for i, j in zip(cut, cut[1:]))
        if best is None or h < best[0] - 1e-6:
            best = (h, cut)
    h, cut = best
    return a, [keys[i:j] for i, j in zip(cut, cut[1:])], h + A.tex_size(head_png(a))[1] + ROW_GAP + 0.1


def leg_top(keys, n=3):
    return BOTTOM - leg_plan(keys, n)[2] if keys else BOTTOM


def legend(sl, keys, x=LEG_X, w=LEG_W, n=3, what=""):
    """The slide's one legend, in a frame at the bottom. Returns its upper edge."""
    assert id(sl) not in LEGENDS, f"a second legend on {what}"
    LEGENDS.add(id(sl))
    if not keys:
        return BOTTOM
    a, cols, h = leg_plan(keys, n)
    fr = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(BOTTOM - h), Inches(w), Inches(h))
    fr.name = "Legend"
    fr.fill.background(); fr.line.color.rgb = COL_FRAME; fr.line.width = Pt(1); fr.shadow.inherit = False
    for j, col in enumerate(cols):
        y = BOTTOM - h + 0.05
        for png in [head_png(a)] * bool(col) + [row_png(k, a) for k in col]:
            pw, ph = A.tex_size(png)
            sl.shapes.add_picture(str(png), Inches(x + 0.15 + j * LEG_PITCH), Inches(y), Inches(pw), Inches(ph))
            y += ph + ROW_GAP
    return BOTTOM - h


# ================================================================ slides
def button(sl, x, y, w, h, text, key=None, col=None, on=False, pt=11):
    """A box; with a key, a click on it opens that slide. on: filled with the chapter's colour."""
    sh = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    col = col or B.THEMES[CUR["theme"]][1]
    sh.fill.solid(); sh.fill.fore_color.rgb = col if on else B.COL_CARD_BG
    sh.line.color.rgb = col; sh.line.width = Pt(1.25); sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.04); tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text, r.font.size, r.font.bold, r.font.color.rgb = text, Pt(pt), on, WHITE if on else B.COL_TEXT
    if key:
        IV.LINKS.append((sh, key))
    return sh


def new(title, theme=None, sub="", key=None, skip=False, no=None, name=None):
    """A slide with its title band: the algorithm's name in large type, this slide's title below it."""
    if no is None:
        CUR["c"] += 1
        no = f"{CUR['no']}.{CUR['c']}"
    theme = theme or CUR["theme"]
    skip = LECTURE and (skip or CUR.get("skip", False))
    sl = B.prs.slides.add_slide(B.prs.slide_layouts[6])
    band = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(B.SLIDE_W), Inches(BAND))
    band.fill.solid(); band.fill.fore_color.rgb = B.THEMES[theme][0]; band.line.fill.background(); band.shadow.inherit = False
    A.text(sl, 0.35, 0.0, min(10.4, text_w(name or CUR["name"], NAME_PT, True) + 0.8), 0.6, name or CUR["name"], size=NAME_PT, bold=True, color=WHITE)
    line = f"{no}  {title}".strip() + (f"  ·  {sub}" if sub else "") + "  ·  can be skipped in a short lecture" * skip
    if text_w(line, SUB_PT) > 11.3:
        NOFIT.append(f"title too long: {line}")
    A.text(sl, 0.35, 0.57, 11.5, 0.36, line, size=SUB_PT, color=WHITE)
    button(sl, 11.95, 0.12, 1.2, 0.34, "◀ Agenda", "agenda", col=B.THEMES[theme][1])
    button(sl, 11.95, 0.54, 1.2, 0.34, "Symbols ▸", "common", col=B.THEMES[theme][1])
    for k in (key, no):
        if k:
            IV.ANCH.setdefault(k, sl)
    IV.PART_OF.append((len(B.prs.slides), "S"))
    CUR["at"] = no
    return sl


def note(sl, s, minutes=0.0, skip=False):
    if LECTURE:
        skip = skip or CUR.get("skip", False)
        MINUTES.append((minutes, skip))
        A.notes(sl, (f"Time: about {minutes:.1f} min.\n" if minutes else "") + "Short of time? Skip this slide.\n" * skip + s)


def fig_path(name):
    p = PR.FIGD / f"{name}.png"
    return p if p.exists() else IV.FIGD / f"{name}.png"


def strip(sl, key, on):
    """The block diagram in one line, with this slide's blocks filled; a click opens a block's own slide."""
    boxes = SB.BLOCKS[key]["boxes"]
    pitch = 12.55 / len(boxes)
    for i, (name, _) in enumerate(boxes, 1):
        button(sl, LX + (i - 1) * pitch, STRIP_Y, pitch - 0.16, STRIP_H, f"{i}  {name}", f"blk_{key}_{i}", on=i in on)


def lines_h(steps):
    """The heights [in] of a slide's steps, without the gaps between them."""
    out = []
    for q in steps:
        w, h = size_of(q["eq"], EQ_PT)
        out.append(TITLE_H + h * min(1.0, (LW - INDENT) / w) + 0.02 + text_h(q["why"], LW - INDENT, WHY_PT))
    return out


def draw_lines(sl, steps, y, yb, what, more=None, at=1):
    """Numbered lines (title, equation, explanation) from y down to yb at most; more: line -> its derivation; at: the first number."""
    col, hs = B.THEMES[CUR["theme"]][1], lines_h(steps)
    gap = min(GAP, (yb - y - sum(hs)) / len(steps))
    if gap < GAP_MIN:
        NOFIT.append(f"slide {len(B.prs.slides)} {what}: {sum(hs) + GAP_MIN * len(hs) - (yb - y):.2f} in too tall")
        gap = GAP_MIN
    for i, (q, h) in enumerate(zip(steps, hs), at):
        der = (more or {}).get(i)
        tw = LW - (BTN_W + 0.1 if der else 0)
        if text_w(f"{i}. {q['title']}", TITLE_PT, True) > tw - 0.1:
            NOFIT.append(f"slide {len(B.prs.slides)} {what}: the title is too long: {q['title']}")
        A.text(sl, LX - 0.08, y - 0.05, tw + 0.1, TITLE_H, f"{i}. {q['title']}", size=TITLE_PT, bold=True, color=col)
        if der:
            button(sl, LX + LW - BTN_W, y - 0.01, BTN_W, BTN_H, f"Derivation {der_no(der)} ▸", f"der_{der}", pt=10.5)
        _, eh = A.place(sl, A.tex_png(q["eq"], EQ_PT), LX + INDENT, y + TITLE_H, LW - INDENT, what=what)
        para(sl, LX + INDENT - 0.08, y + TITLE_H + eh + 0.02, LW - INDENT + 0.16, text_h(q["why"], LW - INDENT, WHY_PT), q["why"], WHY_PT)
        y += h + gap
    return y


def der_no(key):
    """A derivation's number: the first chapter that opens it, then a count."""
    if key not in DER_NO:
        pre = f"A{CUR['no']}."
        DER_NO[key] = f"{pre}{1 + sum(v.startswith(pre) for v in DER_NO.values())}"
    DER_FROM.setdefault(key, [])
    if CUR["at"] not in DER_FROM[key]:
        DER_FROM[key].append(CUR["at"])
    return DER_NO[key]


def pictures(sl, figs, y, yb):
    """Pictures with their captions, one below the other in the right column."""
    cs = [text_h(c, RW - 0.15, A.CAP_PT) + 0.05 for _, c in figs]
    hmax = min(FIG_H, (yb - y - sum(cs) - 0.08 * len(figs)) / len(figs))
    for (f, c), ch in zip(figs, cs):
        w, h = _picture(sl, f, RX, y, RW, hmax)
        if w < 0.72 * RW and h > hmax - 0.01:
            LOG.append(f"slide {len(B.prs.slides)}: {f} is only {w:.1f} in wide")
        para(sl, RX, y + h + 0.01, RW, ch, c, A.CAP_PT, A.COL_SUB)
        y += h + ch + 0.08
    return y


def words(items):
    """The text of bullets, each a string or (lead, text)."""
    return " ".join(q if isinstance(q, str) else " ".join(q) for q in items)


def _picture(sl, name, x, y, w, hmax):
    from PIL import Image
    p = fig_path(name)
    with Image.open(p) as im:
        asp = im.size[1] / im.size[0]
    h = min(w * asp, hmax)
    sl.shapes.add_picture(str(p), Inches(x + (w - h / asp) / 2), Inches(y), Inches(h / asp), Inches(h))
    return h / asp, h


def recipe(key, P):
    """The pseudocode as [(title, LaTeX line, box of the flow slide)] and its footnote."""
    if key == "swin":
        return [(t, tex, box) for t, (tex, _, box, _) in zip(TX.SWIN_PSEUDO_TITLES, P["pseudo"], strict=True)], None
    q = TX.PSEUDO[key]
    tail = f" ({chapter('ref')})"
    return [(t, tex % tail if tex == TX._REFINE else refs(tex), box) for t, tex, box in q["lines"]], q.get("note")


def pseudo_slide(key, P):
    """The recipe: one column of lines if they fit, else two; else two slides."""
    lines, extra = recipe(key, P)
    lines = [(i, *q, *size_of(q[1], PSEUDO_PT)) for i, q in enumerate(lines, 1)]
    keys = lambda part: rows_of(keys_of([q[2] for q in part], plain=" ".join(q[1] for q in part), where=f"{key} pseudocode"))
    need = lambda part: sum(0.29 + q[5] for q in part)
    pad = 0.34 if extra else 0.05
    plan = None
    for n in (1, 2):                                           # slides
        cut = [round(i * len(lines) / n) for i in range(n + 1)]
        parts = [lines[a:b] for a, b in zip(cut, cut[1:])]
        rooms = [leg_top(keys(part)) - TOP - pad for part in parts]
        if all(need(p) + 0.05 * len(p) <= r for p, r in zip(parts, rooms)):
            plan = [[p] for p in parts]
        elif n == 1 and max(q[4] for q in lines) <= 5.75:
            k = next((k for k in range(-(-len(lines) // 2), len(lines)) if max(need(lines[:k]), need(lines[k:])) + 0.05 * k <= rooms[0]), None)
            plan = k and [[lines[:k], lines[k:]]]
        if plan:
            break
    assert plan, f"{key}: the pseudocode does not fit on two slides"
    col = B.THEMES[CUR["theme"]][1]
    for k, cols in enumerate(plan, 1):
        sl = new("The recipe: pseudocode" + (f" ({k} of {len(plan)})" if len(plan) > 1 else ""), sub="above each line: why it is there")
        part = [q for c in cols for q in c]
        rows = keys(part)
        yl = legend(sl, rows, what=f"{key} pseudocode")
        gap = min(0.22, min((yl - TOP - pad - need(c)) / len(c) for c in cols))
        w = 12.5 / len(cols) - 0.1
        for j, c in enumerate(cols):
            x, y = LX + j * 6.35, TOP
            for i, title, tex, where, _, h in c:
                A.text(sl, x - 0.08, y - 0.05, w - 0.9, 0.28, f"{i}. {title}", size=13 if len(cols) == 1 else 12, bold=True, color=col)
                A.text(sl, x + w - 0.95, y - 0.04, 0.95, 0.26, f"block {where}", size=10.5, color=A.COL_SUB)
                A.place(sl, A.tex_png(tex, PSEUDO_PT), x + INDENT, y + 0.29, w - INDENT, what=f"{key} pseudocode")
                y += 0.29 + h + gap
        if extra and k == len(plan):
            A.text(sl, LX - 0.08, yl - 0.33, 12.5, 0.3, extra, size=11, color=A.COL_SUB)
        SLIDES.append(dict(n=len(B.prs.slides), title=f"{key} pseudocode", texts=[q[2] for q in part], keys=rows, figs=()))


def blocks_txt(on):
    on = [str(i) for i in on]
    return "" if not on else f"Block {on[0]}: " if len(on) == 1 else f"Blocks {', '.join(on[:-1])} and {on[-1]}: "


def topic_slides(ch, p, specs, skip=False):
    """The slides of one topic of student_steps, as student_blocks.PAGES plans them. What the topic does not state comes
    from its base, the primer's step."""
    base = specs["steps"][p["base"] - 1] if p["base"] else {}
    g = lambda f: refs(p[f]) if p.get(f) is not None else base.get(f)
    home = ch == CUR["key"]
    sls = []
    pages = SB.PAGES[f"{ch}.{p['id']}"]
    for j, q in enumerate(pages, 1):
        nums = set(q["steps"])
        steps = [{**s, "title": refs(s["title"]), "why": refs(s["why"])} for i, s in enumerate(p["steps"], 1) if i in nums]
        more = {1 + sorted(nums).index(n): d for n, d in q["more"].items()}
        blocks = q["blocks"] if home else SB.GUEST.get((CUR["key"], ch), ())
        title = refs(q["title"]) if q["title"] else (p.get("lec_title") if LECTURE and p.get("lec_title") else g("title"))
        sl = new((blocks_txt(blocks) if home else "") + title + (" (continued)" if j > 1 and not q["title"] else ""), skip=skip)
        sls.append(sl)
        y = TOP
        if CUR["key"] in SB.BLOCKS:
            strip(sl, CUR["key"], blocks)
            y = STRIP_Y + STRIP_H + 0.13
            if home:
                for b in blocks:
                    IV.ANCH.setdefault(f"blk_{ch}_{b}", sl)
        lead = [("Purpose:", refs(q["purpose"]) if q["purpose"] else g("purpose"))]
        low = list(p.get("extra", ())) if j == len(pages) else []
        figs = [(f, refs(c)) for f, c in q["figs"]]
        plain = " ".join([c for _, c in figs] + [f"{a} {b}" for a, b in lead + low] + [f"{s['title']} {s['why']}" for s in steps])
        rows = rows_of(keys_of([s["eq"] for s in steps], [f for f, _ in figs], plain, title))
        yl = legend(sl, rows, what=title) - 0.06
        bh = lambda v: bul_h(v, LW, BUL_PT) + 0.02 if v else 0
        A.bullets(sl, LX - 0.08, y - 0.08, LW + 0.1, bh(lead), lead, size=BUL_PT)
        yb = draw_lines(sl, steps, y + bh(lead), yl - bh(low), title, more)
        if low:
            A.bullets(sl, LX - 0.08, yb - 0.08, LW + 0.1, bh(low) + 0.05, low, size=BUL_PT)
        pictures(sl, figs, y, yl)
        SLIDES.append(dict(n=len(B.prs.slides), title=title, texts=[s["eq"] for s in steps], keys=rows, figs=[f for f, _ in figs], plain=plain))
        if LECTURE:
            show, ask, ans = q["talk"] or p["talk"]
            note(sl, f"Open with the purpose: {lead[0][1]}\nWalk through the titles, then point at each equation and say its last line."
                     f"\nUpper picture: {figs[0][1]}\nLower picture: {figs[1][1]}\nPoint out: {show}\nAsk the class: {ask}\nAnswer: {ans}"
                     + "\nThe derivation buttons open the appendix. Use them only if someone asks." * bool(more),
                 MIN_SLIDE + MIN_STEP * len(steps), skip)
    return sls


def idea_slide(P):
    sl = new("The idea")
    fig, cap, syms = P["idea"]
    w1, x2, w2 = 6.0, 6.65, 6.3                                # the text; the large picture
    A.bullets(sl, LX, TOP + 0.1, w1, 5.0, P["paper"], size=IDEA_PT)
    rows = rows_of(list(dict.fromkeys(syms + keys_of([], [fig], f"{cap} {words(P['paper'])}", "idea"))))
    yl = legend(sl, rows, what="idea")
    if TOP + 0.1 + bul_h(P["paper"], w1, IDEA_PT) > yl:
        NOFIT.append(f"slide {len(B.prs.slides)}: the idea's bullets reach the legend")
    _, h = _picture(sl, fig, x2, TOP + 0.1, w2, min(4.4, yl - TOP - 0.7))
    para(sl, x2, TOP + h + 0.14, w2, 0.5, cap, A.CAP_PT, A.COL_SUB)
    SLIDES.append(dict(n=len(B.prs.slides), title="idea", texts=[], keys=rows, figs=[fig]))
    return sl


def flow_slide(key):
    """The block diagram: each box with its explanation, the loop, and what each block does on a real scene."""
    q = SB.BLOCKS[key]
    boxes = q["boxes"]
    n, col = len(boxes), B.THEMES[CUR["theme"]][1]
    sl = new("How it works: the block diagram", key=f"flow_{key}")
    pitch = 12.75 / n
    bw = pitch - 0.33
    mid = lambda i: LX + (i - 1) * pitch + bw / 2
    for i, (name, what) in enumerate(boxes, 1):
        button(sl, LX + (i - 1) * pitch, 1.2, bw, 0.62, f"{i}  {name}", f"blk_{key}_{i}", on=True, pt=14 if n < 7 else 12)
        para(sl, LX - 0.06 + (i - 1) * pitch, 2.27, pitch - 0.08, 1.0, refs(what), 12.5 if n < 7 else 12)
        if text_h(what, pitch - 0.2, 12.5 if n < 7 else 12) > 1.05:
            NOFIT.append(f"{key}: the explanation of block {i} is too long")
        if i < n:
            B._arrow(sl, LX + (i - 1) * pitch + bw, 1.51, LX + i * pitch, 1.51, col)
    if q.get("loop"):
        a, b, text = q["loop"]
        x1, x2 = mid(a), mid(b) - (0.5 if a == b else 0)
        if a == b:
            x1 += 0.5
        for p1, p2 in (((x1, 1.82), (x1, 2.12)), ((x1, 2.12), (x2, 2.12))):
            k = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, *map(Inches, (*p1, *p2)))
            k.line.color.rgb, k.line.width = col, Pt(2)
        B._arrow(sl, x2, 2.12, x2, 1.84, col)
        if a == b:
            A.text(sl, x1 + 0.03, 1.84, 1.6, 0.26, text, size=11, color=A.COL_SUB)
        else:
            A.text(sl, x2 + 0.05, 1.84, x1 - x2 - 0.1, 0.26, text, size=11, color=A.COL_SUB, align=PP_ALIGN.CENTER)
    fig = f"bd_{key}"
    w, h = _picture(sl, fig, LX, 3.3, 12.5, 2.2)
    para(sl, LX, 3.3 + h + 0.02, 12.5, 0.25, refs(q["cap"]), 11, A.COL_SUB)
    qa = [(a, b[0].upper() + b[1:]) for a, b in refs(q["qa"])]
    A.bullets(sl, LX - 0.08, 3.3 + h + 0.3, 8.0, BOTTOM - 3.6 - h, qa, size=13)
    keys = keys_of([], [fig], " ".join([q["cap"]] + [t for _, t in boxes]), f"{key} blocks")
    rows = rows_of(list(dict.fromkeys([*q.get("syms", ()), *keys])))
    legend(sl, rows, x=8.5, w=4.48, n=1, what=f"{key} blocks")
    if rows and leg_top(rows, 1) < 3.3 + h + 0.28:
        NOFIT.append(f"{key}: the block diagram's legend is too tall")
    SLIDES.append(dict(n=len(B.prs.slides), title=f"{key} blocks", texts=[], keys=rows, figs=[fig]))
    note(sl, "Walk through the boxes from left to right. The picture under each box shows what it does on our scene.\n"
         + "\n".join(f"{i}. {b}: {refs(t)}" for i, (b, t) in enumerate(boxes, 1)) + "\nQuestions to expect:\n" + "\n".join(f"{a} {b}" for a, b in qa), 1.0)
    return sl


def table_h(rows, ws, pt):
    """The height [in] of C.table: one line is 0.3 in high, further lines add their own height."""
    return sum(0.3 + max(text_h(q, w - 0.2, pt, i == 0) - pt * 1.2 / 72 for q, w in zip(r, ws)) for i, r in enumerate(rows))


def end_slide(P):
    """A chapter's last slide: the scene's own numbers, then the paper's promise against our tests, and what to remember."""
    ex, v = P["example"], P["verdict"]
    sl = new("Worked example, and " + ("what we expected" if v["rows"][0][0] == "Expected" else "the paper's promise") + " against our tests")
    plain = f"{words(ex['notes'])} {words(v['remember'])}"
    keys = rows_of(list(dict.fromkeys([*(ex.get("syms") or []), *(v.get("syms") or []), *keys_of([], (), plain, "end")])))
    yl = legend(sl, keys, what="end")
    n, pt = len(ex["rows"][0]), 12
    w1, w2 = [LW / n] * n if n != 3 else [2.9, 2.6, 2.5], [3.7, 4.3]
    head = lambda y, x, t: A.text(sl, x - 0.08, y, LW, 0.3, t, size=TITLE_PT, bold=True, color=B.THEMES[CUR["theme"]][1])
    h1 = max(table_h(ex["rows"], w1, pt), bul_h(ex["notes"], RW, PR.BUL)) + 0.35
    h2 = max(table_h(v["rows"], w2, pt), bul_h(v["remember"], RW, PR.BUL)) + 0.35
    gap = min(0.35, (yl - TOP - h1 - h2) / 2)
    if gap < 0.05:
        NOFIT.append(f"slide {len(B.prs.slides)}: the example and the verdict are {0.1 - 2 * gap:.2f} in too tall")
    y2 = TOP + h1 + max(gap, 0.05)
    for y, t1, t2, rows, ws, bul in ((TOP, "The scene's own numbers", "Read it", ex["rows"], w1, ex["notes"]),
                                     (y2, "Promise and result", "Remember", v["rows"], w2, v["remember"])):
        head(y - 0.05, LX, t1); head(y - 0.05, RX, t2)
        C.table(sl, LX, y + 0.3, LW, rows, ws, size=pt)
        A.bullets(sl, RX, y + 0.25, RW, bul_h(bul, RW, PR.BUL) + 0.1, bul, size=PR.BUL)
    SLIDES.append(dict(n=len(B.prs.slides), title="end", texts=[], keys=keys, figs=()))
    return sl


# ================================================================ the appendix: derivations, and the common symbols
def der_lines(d, steps_of):
    out = []
    for q in d["lines"]:
        if len(q) == 2:                                        # (topic, number): a step that the main slide leaves out
            s = steps_of[q[0]][q[1] - 1]
            q = (s["title"], s["eq"], s["why"])
        out.append(dict(title=refs(q[0]), eq=q[1], why=refs(q[2])))
    return out


def der_slide(k, d, at):
    """(name in the checks, title, link target) of a derivation's slide; at: its first step's number, above 1 on a later slide."""
    i = [v for _, v in SA.slides(SA.DER[k])].index(at) + 1
    return f"derivation {k}" + (f", part {i}" if i > 1 else ""), d["title"] + (f": {d['part']}" if d["part"] else ""), f"der_{k}" + (f"_{i}" if i > 1 else "")


def der_nav(sl, k, d, at):
    """The buttons between the slides of one derivation, left of its Back buttons."""
    x, pages = 10.35 - 1.6 * len(DER_FROM[k]), SA.slides(SA.DER[k])
    i = [v for _, v in pages].index(at)
    for j, s in ((i + 1, "Steps {} to {} ▸"), (i - 1, "◀ Steps {} to {}")):
        if 0 <= j < len(pages):
            q, a = pages[j]
            button(sl, x, 0.12, 1.5, 0.34, s.format(a, a + len(q["lines"]) - 1), der_slide(k, q, a)[2])
            x -= 1.6


def appendix(steps_of):
    """One slide per derivation that a slide opens, with a way back to each of those slides."""
    order = sorted(DER_NO, key=lambda k: [int(v) for v in DER_NO[k][1:].split(".")])
    CUR.update(name="Appendix", theme="Overview", skip=False, key="appendix")
    sl = new("All derivations", key="appendix", no="", sub="each one opens from a slide; its Back button returns there")
    n = -(-len(order) // 3)
    for i, k in enumerate(order):
        button(sl, LX + 4.2 * (i // n), 1.2 + (i % n) * min(0.44, 6.0 / n), 4.05, min(0.36, 5.2 / n), f"{DER_NO[k]}  {SA.DER[k]['title']}", f"der_{k}", pt=11)
    note(sl, "Only if someone asks: the full algebra behind the steps. Each slide has a Back button.")
    for k, d, at in [(k, *q) for k in order for q in SA.slides(SA.DER[k])]:
        no, (what, title, key) = int(DER_NO[k][1:].split(".")[0]), der_slide(k, d, at)
        ch = "basics" if no == 0 else KEYS[no - 1]
        CUR.update(no=no, name="Appendix: " + ("the basics" if no == 0 else NAME_OF[ch][0]), theme="Overview" if no == 0 else NAME_OF[ch][1], key=ch)
        sl = new(title, no=DER_NO[k], key=key)
        der_nav(sl, k, d, at)
        for i, b in enumerate(reversed(DER_FROM[k])):
            button(sl, 10.35 - 1.6 * i, 0.12, 1.5, 0.34, f"◀ Back to {b}", b)
        lines, table = der_lines(d, steps_of), d["check"]()
        cap = refs(d["cap"])
        plain = " ".join([cap] + [f"{q['title']} {q['why']}" for q in lines])
        rows = rows_of(keys_of([q["eq"] for q in lines], [d["fig"]], plain, what))
        yl = legend(sl, rows, what=title) - 0.06
        draw_lines(sl, lines, TOP + 0.05, yl, what, at=at)
        th = 0.3 + 0.3 * len(table)
        y = pictures(sl, [(d["fig"], cap)], TOP, max(yl - th, TOP + 1.6))
        A.text(sl, RX - 0.08, y - 0.04, RW, 0.28, "Check with real numbers", size=12, bold=True, color=B.THEMES[CUR["theme"]][1])
        m = len(table[0])
        C.table(sl, RX, y + 0.25, RW, table, {2: [2.75, 1.55], 3: [1.6, 1.35, 1.35], 4: [1.0, 1.1, 1.1, 1.1]}[m], size=10.5, head_fill=B.THEMES[CUR["theme"]][0])
        if y - 0.05 + th > yl + 0.02:
            NOFIT.append(f"{what}: the table is {y - 0.05 + th - yl:.2f} in too tall")
        SLIDES.append(dict(n=len(B.prs.slides), title=what, texts=[q["eq"] for q in lines], keys=rows, figs=[d["fig"]], plain=plain))
        note(sl, "Only if someone asks. Go through the titles; the table shows that both sides agree on our scene. Then use the Back button.")


def common_slide():
    CUR.update(name="Common symbols", theme="Overview", key="common")
    sl = new("They come back everywhere, so the legends do not repeat them", key="common", no="")
    LEGENDS.add(id(sl))
    keys, a, total, pt = SB.COMMON, 2.75, 14.6, 13
    n, y = -(-len(keys) // 2), {}
    for i, png in [(-1, head_png(a, pt, total)), (-2, head_png(a, pt, total))] + [(i, row_png(k, a, pt, total)) for i, k in enumerate(keys)]:
        c = (-1 - i) if i < 0 else i // n
        w, h = A.tex_size(png)
        yy = y.get(c, 1.2)
        sl.shapes.add_picture(str(png), Inches(0.45 + 6.35 * c), Inches(yy), Inches(w), Inches(h))
        y[c] = yy + h + 0.08
    if max(y.values()) > BOTTOM:
        NOFIT.append(f"the common symbols are {max(y.values()) - BOTTOM:.2f} in too tall")
    note(sl, "Do not read the list out. The button 'Symbols' on every slide leads here.", 0.3)


def chapter_slides(key, S, steps):
    name, theme = NAME_OF[key]
    P = S[key]
    CUR.update(no=CH[key], name=name, theme=theme, c=0, key=key, skip=LECTURE and all(p["skip"] for _, p in steps))
    sl = idea_slide(P)
    IV.ANCH[f"ch_{key}"] = sl
    note(sl, "\n".join(f"{a} {b}" for a, b in P["paper"] if a.startswith(("Problem", "Idea", "Ours")))
         + f"\nPlot: {P['idea'][1]}", 1)
    flow_slide(key)
    for ch, p in steps:
        topic_slides(ch, p, S[ch], p.get("skip", False))
    if not LECTURE:
        pseudo_slide(key, P)
    sl = end_slide(P)
    note(sl, "Upper table: the numbers of our scene; point at one row only. Lower table: left the promise, right what we measured.\n"
             "GOSPA: an error score, the angle errors plus a fine for misses. Lower is better.", 0.5)


# ================================================================ basics: figures
def _fig_task():
    """The geometry: a plane wave reaches a line of antennas (a diagram, not data)."""
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    n = np.arange(5)
    th = np.deg2rad(35)
    ax.plot(n, 0 * n, "^", color=PR.PAL[0], ms=11)
    for i in n:
        ax.text(i, -0.38, rf"$n={i + 1}$", ha="center", fontsize=9)
    d = np.array([np.sin(th), np.cos(th)])                                      # toward the source
    front = np.array([np.cos(th), -np.sin(th)])                                 # along the wavefront
    for i in (3, 4):
        ax.annotate("", xy=(i, 0.12), xytext=(i + 2.0 * d[0], 0.12 + 2.0 * d[1]), arrowprops=dict(arrowstyle="->", color=PR.PAL[1], lw=1.6))
    p = np.array([4.0, 0.0])
    foot = p - d * np.dot(p - np.array([3.0, 0.0]), d) + 0 * front
    ax.plot([3.0, *(np.array([3.0, 0.0]) + d * np.sin(th))][::2], [0, 0], lw=0)
    q = np.array([3.0, 0.0]) + d * np.sin(th)                                   # the wavefront through antenna 5 meets ray 4
    ax.plot([4.0, q[0]], [0.0, q[1]], ls="--", color=PR.GRAY, lw=1.2)
    ax.plot([3.0, q[0]], [0.0, q[1]], color=PR.PAL[2], lw=3)
    ax.annotate(r"extra path $\Delta\sin\theta$", xy=(3.0 + 0.5 * (q[0] - 3), 0.5 * q[1]), xytext=(0.9, 0.95), fontsize=10,
                arrowprops=dict(arrowstyle="-", color=PR.PAL[2]))
    ax.plot([2, 2], [0, 1.9], ls=":", color=PR.INK, lw=1)
    ax.text(1.95, 1.95, "straight ahead", ha="center", fontsize=8)
    ax.plot([2, 2 + 1.7 * d[0]], [0, 1.7 * d[1]], ls=":", color=PR.PAL[1], lw=1.2)
    a = np.linspace(0, th, 20)
    ax.plot(2 + 0.7 * np.sin(a), 0.7 * np.cos(a), color=PR.PAL[1], lw=1.2)
    ax.text(2.16, 0.80, r"$\theta$", fontsize=11, color=PR.PAL[1])
    ax.annotate("", xy=(0, -0.62), xytext=(1, -0.62), arrowprops=dict(arrowstyle="<->", color=PR.INK, lw=1))
    ax.text(0.5, -0.92, r"$\Delta$", ha="center", fontsize=10)
    ax.set_xlim(-0.6, 5.4); ax.set_ylim(-1.05, 2.15); ax.set_aspect("equal"); ax.axis("off")
    PR._save(fig, "st_task")


def _fig_complex():
    x = PR.D["x1"][:, 0]
    fig, ax = plt.subplots(figsize=FIG)
    for n, v in enumerate(x):
        ax.plot([0, v.real], [0, v.imag], color=PR.PAL[n], lw=1.6)
        ax.plot(v.real, v.imag, marker=PR.MK[n], color=PR.PAL[n], ms=8, ls="none", label=rf"$n={n + 1}$")
    ax.axhline(0, color=PR.GRAY, lw=0.6); ax.axvline(0, color=PR.GRAY, lw=0.6)
    m = 1.25 * np.abs(x).max()
    ax.set_xlim(-m, m); ax.set_ylim(-m, m); ax.set_aspect("equal")
    ax.set_xlabel("real part"); ax.set_ylabel("imaginary part"); ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    PR._save(fig, "st_complex")


def _heat(ax, M, xl, yl, cmap, sym=False):
    v = np.abs(M).max()
    im = ax.imshow(M, cmap=cmap, aspect="auto", vmin=-v if sym else 0, vmax=v)
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(range(1, M.shape[1] + 1))
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(range(1, M.shape[0] + 1))
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    return im


def _fig_snap():
    fig, ax = plt.subplots(figsize=FIG)
    fig.colorbar(_heat(ax, PR.D["x1"].real, r"snapshot $t$", r"antenna $n$", "RdBu_r", sym=True), ax=ax, label=r"real part of $x_{n,t}$")
    PR._save(fig, "st_snap")


def _fig_db():
    m = PR.DD["model"]
    sig = np.mean(np.abs(m["gain"] * m["A"] @ m["S"]) ** 2, axis=1)
    noi = np.mean(np.abs(m["noise"]) ** 2, axis=1)
    n = np.arange(1, len(sig) + 1)
    fig, ax = plt.subplots(figsize=FIG)
    ax.bar(n - 0.2, 10 * np.log10(sig), 0.38, color=PR.PAL[0], hatch="//", edgecolor=PR.INK, label="signal, both paths")
    ax.bar(n + 0.2, 10 * np.log10(noi), 0.38, color=PR.PAL[1], hatch="xx", edgecolor=PR.INK, label="noise")
    ax.axhline(0, color=PR.INK, lw=0.8)
    ax.set_ylim(-6, 32); ax.set_xlabel(r"antenna $n$"); ax.set_ylabel("power over the snapshots [dB]"); ax.legend(loc="upper left", ncol=2)
    PR._save(fig, "st_db")


def _fig_cov():
    z = PR.DD["model"]["noise"]
    Rn = np.abs(z @ z.conj().T / z.shape[1])
    fig, ax = plt.subplots(1, 2, figsize=FIG)
    for a, M, t in ((ax[0], np.abs(PR.D["ml"]["R1"]), "one source"), (ax[1], Rn, "noise alone")):
        _heat(a, M / M.max(), r"antenna $n'$", r"antenna $n$", "viridis")
        a.set_title(t); a.set_aspect("equal")
    PR._save(fig, "st_cov")


def _fig_ls():
    m = PR.DD["model"]
    x, a = PR.D["x2"][:, 0], m["A"][:, 0]
    al = np.vdot(a, x) / np.vdot(a, a).real
    q = np.linspace(0, 2, 41)
    e = np.array([np.sum(np.abs(x - a * v * al) ** 2) for v in q])
    tot = np.sum(np.abs(x) ** 2)
    assert np.argmin(e) == 20 and abs(e[0] - tot) < 1e-9 * tot
    fig, ax = plt.subplots(figsize=FIG)
    ax.plot(q, e / tot, "-o", color=PR.PAL[0], ms=4, lw=1.4, markevery=5, label="error left, share of the total")
    ax.plot([1], [e[20] / tot], "D", color=PR.PAL[1], ms=9, label=r"least squares: $\hat\alpha_t$")
    ax.set_xlabel(r"waveform tried, as a multiple of $\hat\alpha_t$"); ax.set_ylabel("error left"); ax.set_ylim(0, 1.45); ax.legend(loc="upper center")
    PR._save(fig, "st_ls")
    return e[20] / tot


def _fig_lik():
    m, x = PR.D["ml"], PR.D["x1"]
    N, T = x.shape
    v = N * T * np.log(m["res"])
    fig, ax = plt.subplots(figsize=FIG)
    ax.plot(m["az"], v - v.min(), color=PR.PAL[0], lw=1.6, marker=PR.MK[0], markevery=PR.MARK_EVERY, ms=5, label=r"$-\ln\Pr(\mathbf X\mid\theta)$, above its least value")
    g = int(np.argmin(v))
    ax.plot(m["az"][g], 0, "D", color=PR.PAL[1], ms=9, label=rf"least: ${m['az'][g]:.1f}^\circ$")
    PR._truth(ax, PR.D["gt1"])
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel("how surprising the data are"); ax.set_ylim(-8, 1.9 * np.max(v - v.min())); ax.legend(loc="upper left", ncol=2)
    PR._save(fig, "st_lik")
    assert abs(m["az"][g] - m["est1"][0]) < 1e-9, "the likelihood's best angle is the beamscan's"


def _echo():
    s = PR.DD["model"]["S"]
    c = np.vdot(s[0], s[1])
    return s, abs(c) / (np.linalg.norm(s[0]) * np.linalg.norm(s[1])), np.angle(c)


def _fig_echo():
    s, _, ang = _echo()
    fig, ax = plt.subplots(figsize=FIG)
    t = np.arange(1, s.shape[1] + 1)
    for i, (v, lab) in enumerate(((s[0], r"path 1, $\alpha_{1,t}$"), (s[1] * np.exp(-1j * ang), r"echo, $\alpha_{2,t}$, turned back by $\psi$"))):
        ax.plot(t, v.real / np.sqrt(np.mean(np.abs(v) ** 2)), marker=PR.MK[i], color=PR.PAL[i], lw=1.5, ms=7, label=lab)
    ax.set_xlabel(r"snapshot $t$"); ax.set_ylabel("real part, same average power"); ax.legend(loc="upper left")
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.35 * (hi - lo))
    PR._save(fig, "st_echo")


def toy():
    """One neuron learns sin(theta) from the phase step between two antennas, by gradient descent (a real run)."""
    rng = np.random.default_rng(TOY["seed"])
    k = 2 * np.pi * IV.SP / IV.WL
    th = np.deg2rad(rng.uniform(-IV.CONE, IV.CONE, TOY["n"]))
    sd = np.sqrt(10 ** (-TOY["snr_db"] / 10) / 2)
    z = lambda: sd * (rng.standard_normal(TOY["n"]) + 1j * rng.standard_normal(TOY["n"]))
    ph = np.angle((np.exp(1j * k * np.sin(th)) + z()) * np.conj(1 + z()))
    w1, w0, L, W = 0.0, 0.0, [], []
    for _ in range(TOY["steps"]):
        e = w1 * ph + w0 - np.sin(th)
        L.append(np.mean(e ** 2)); W.append(w1)
        w1, w0 = w1 - TOY["lr"] * 2 * np.mean(e * ph), w0 - TOY["lr"] * 2 * np.mean(e)
    return dict(L=np.array(L), w1=w1, w0=w0, theory=1 / k, W=np.array(W), ph=ph, th=th)


def _fig_train(q):
    fig, ax = plt.subplots(figsize=FIG)
    ax.semilogy(np.arange(len(q["L"])), q["L"], "-o", color=PR.PAL[0], ms=4, lw=1.4, label=r"loss $\mathcal L$")
    ax.set_xlabel("training step"); ax.set_ylabel(r"loss $\mathcal L$")
    b = ax.twinx()
    b.plot(np.arange(len(q["W"])), q["W"], "-s", color=PR.PAL[1], ms=4, lw=1.4, label=r"weight $w_1$")
    b.axhline(q["theory"], color=PR.GRAY, ls="--", lw=1.2, label="the physics")
    b.set_ylabel(r"weight $w_1$"); b.set_ylim(0, 1.25 * q["theory"])
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = b.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)
    PR._save(fig, "st_train")


def _fig_score():
    g = PR.DD["gospa"]["sets"]
    fig, ax = plt.subplots(figsize=FIG)
    for i, (est, lab) in enumerate(((g["Lite"]["est"], "finds both"), (g["MUSIC raw"]["est"], "finds one"))):
        ax.plot(est, [1 - i] * len(est), PR.MK[i], color=PR.PAL[i], ms=11, ls="none")
    PR._truth(ax, PR.D["gt2"])
    ax.set_yticks([1, 0]); ax.set_yticklabels(["finds both", "finds one"]); ax.set_ylim(-0.6, 1.9)
    ax.set_xlim(-75, -25); ax.set_xlabel(r"$\theta$ [deg]"); ax.legend(loc="upper center")
    PR._save(fig, "st_score")


def _fig_feat():
    """What MFOCUSS tuned's features read: the eigenvalue shares, and the beamscan's peak against its mean."""
    nu, s, az = PR.DD["music"]["nu"], PR.DD["music"]["s"], PR.DD["music"]["az"]
    fig, ax = plt.subplots(1, 2, figsize=FIG)
    ax[0].bar(np.arange(1, len(nu) + 1), nu / nu.sum(), color=PR.PAL[0], hatch="//", edgecolor=PR.INK)
    ax[0].set_yscale("log"); ax[0].set_xlabel(r"index $i$"); ax[0].set_ylabel(r"share of $\nu_i$ in the sum")
    ax[1].plot(az, s, color=PR.PAL[0], lw=1.5, marker=PR.MK[0], markevery=200, ms=4)
    ax[1].plot(az[np.argmax(s)], s.max(), "D", color=PR.PAL[1], ms=7, label="peak")
    ax[1].axhline(s.mean(), color=PR.PAL[2], ls="--", lw=1.4, label="mean")
    ax[1].set_xlabel(r"$\theta_g$ [deg]"); ax[1].set_ylabel(r"$s(\theta_g)$"); ax[1].legend(loc="upper right")
    PR._save(fig, "st_feat")


def _fig_soft():
    """The soft threshold with price 1 (a formula)."""
    v = np.linspace(-4, 4, 161)
    fig, ax = plt.subplots(figsize=FIG)
    ax.plot(v, v, ls="--", color=PR.GRAY, lw=1.1, label="no change")
    ax.plot(v, np.sign(v) * np.maximum(np.abs(v) - 1, 0), color=PR.PAL[1], lw=1.8, marker=PR.MK[1], markevery=20, ms=5, label=r"$\mathcal S_k$, threshold 1")
    ax.axvspan(-1, 1, color=PR.PAL[0], alpha=0.12, label="these entries become 0")
    ax.set_xlabel("entry before"); ax.set_ylabel("entry after"); ax.legend(loc="upper left")
    PR._save(fig, "st_soft")


# ================================================================ the numbers the steps quote, from the plots' own runs
def basics_numbers():
    D, DD = PR.D, PR.DD
    N, T = D["x1"].shape
    q = toy()
    with plt.rc_context(PR.RC):
        _fig_task(); _fig_complex(); _fig_snap(); _fig_db(); _fig_cov(); left = _fig_ls(); _fig_lik(); _fig_echo()
        _fig_train(q); _fig_score(); _fig_feat(); _fig_soft()
        SF.x_neuron(q)
    SA.c_grad.toy = q
    g = DD["gospa"]
    both, one, c = g["sets"]["Lite"], g["sets"]["MUSIC raw"], g["c"]
    eb = np.sqrt(both["D"][both["rows"], both["cols"]])
    eo = float(np.sqrt(one["D"][one["rows"], one["cols"]][0]))
    assert abs(np.hypot(*eb) - both["gospa"]) < 1e-9 and abs(np.sqrt(eo ** 2 + c ** 2 / 2) - one["gospa"]) < 1e-9
    scn1 = f"the one-source scene ({D['snr1']:.1f} dB)"
    return dict(N=N, T=T, scn1=scn1, Scn1=PR.UP(scn1), scn2=f"the two-path scene ({D['snr2']:.1f} dB)", snr2=D["snr2"],
                ratio2=round(10 ** (D["snr2"] / 10), -1), left=100 * left, rho=IV.RHO, rho_hat=_echo()[1], toy_n=TOY["n"],
                toy_snr=TOY["snr_db"], w_theory=q["theory"], w_learned=q["w1"], c=c, eb=eb, g_both=both["gospa"], eo=eo,
                g_one=one["gospa"], map_x=IV.S.MAP_BUDGET_DEG)


def chapter_numbers(V):
    from src.methods_pack import hof_doa
    D, DD = PR.D, PR.DD
    mf, iaa, ss, dfm, sw, lt = D["mf"], D["iaa"], D["ssn"], D["dfm"], D["swin"], DD["lite"]
    gt2, ap, G = np.sort(D["gt2"]), A.J("ml_ap_check.json"), D["mf"]["G"]
    f = hof_doa.eig_features(D["x2"])
    pilot = A.J("swincaps_pilot_dev.json")["split"]
    assert D["mft"]["kind"] == "net" and iaa["passes"] == iaa["iters"] and lt["win"] < 6.01
    return dict(
        V, L_wl=IV.AP / IV.WL, ray=IV.RAY, gap2=np.ptp(gt2), ml_est2=D["ml"]["est2"][0], gt2_txt=PR.degs(gt2), cone=IV.CONE, grid=IV.GRID,
        n_grid=IV.N_GRID, n_pairs=IV.N_PAIRS2D, ms_2d=IV.ms(IV.ML_2D), n_triple=PR._sci(IV.N_GRID ** 3 / 6), ap_pct=ap["same_pct"],
        ap_t2=SA.deg(D["mlap"]["rows"][1]["to"]),
        ap_n=ap["scenes"], nu=DD["music"]["nu"], gnu=[float(np.median(v[:, 1] / v[:, 2])) for v in DD["rank"]["nu"].values()],
        mu_raw=DD["music"]["raw"], G=G, prune=PR._sci(DD["du"]["prune"]), live=(mf["live"][0], mf["live"][-1]), K_run=mf["K_run"],
        p0=mf["p"][0], lam0=mf["lam"][0], dom1=f["topEigDominance"], cnu=f["noiseFloorCV"], bpk=hof_doa.peak_beam_ratio(D["x2"], DD["du"]["Af"]),
        lam_t=D["mft"]["lam_t"], p_t=D["mft"]["p_t"], iaa_iters=iaa["iters"], iaa_tol=PR._sci(iaa["tol"]),
        iaa_note=f"The map then hardly moves any more. This scene uses all {iaa['iters']} passes.",
        iaa_w=(PR._half_width(iaa["az"], iaa["maps"][0]), PR._half_width(iaa["az"], iaa["maps"][-1])), K=DD["du"]["K"],
        n_lista=f"{(G * G + G * V['N']) / 1e6:.1f}", n_du=I.DU_PARAMS, dmax=DD["du"]["s_max"], tau=ss["tau"], h_shape=ss["h_shape"],
        ssn_r=DD["ssn"]["r"], ssn_raw=ss["raw"], dfm_d=dfm["d"], dfm_nh=dfm["nh"], dfm_dh=dfm["dh"], dfm_ffn=dfm["ffn"], dfm_enc=dfm["n_enc"],
        dfm_dec=dfm["n_dec"], du_coh=DD["du"]["coh"], du_w=DD["du"]["w"], w_inc=DD["du"]["w_inc"], w_coh=DD["du"]["w_coh"], du_win=DD["du"]["win"],
        du_raw=PR.degs(DD["du"]["raw"]), du_est=PR.degs(DD["du"]["est"]), rho_lt=lt["rho"], b_inc=lt["beta_inc"], b_coh=lt["beta_coh"], beta=lt["beta"], win=lt["win"], kappa=lt["kappa"],
        L0=sw["L0"], W=sw["window"], n_bins=sw["n_bins"], floor=sw["floor_db"], sw_d=sw["dim"], sw_nh=sw["heads"], stages=sw["stage_len"],
        reach=sw["reach"], tok_deg=sw["tok_deg"], off_deg=sw["offset_deg"], sep_tok=sw["min_sep_tok"], sw_est=sw["est"], sw_raw=sw["raw"],
        show=100 * pilot["multipath"]["share_shown"], n_c=sw["n_par_c"], n_sw=sw["n_par"])


def basics_slides(basics):
    CUR.update(no=0, name="The basics", theme="Overview", c=0, key="basics")
    for i, p in enumerate(basics):
        sls = topic_slides("basics", p, None, p.get("skip", False))
        if not i:
            IV.ANCH["basics"] = sls[0]


# ================================================================ front matter and comparison
def front():
    sl = B.prs.slides.add_slide(B.prs.slide_layouts[6])
    A.text(sl, 0.8, 2.0, 11.7, 1.0, "Finding where a wave comes from", size=38, bold=True, color=B.THEMES["Overview"][0])
    A.text(sl, 0.8, 3.1, 11.7, 0.6, "Direction-of-arrival estimation, from a beam scan to transformers", size=20, color=A.COL_SUB)
    A.text(sl, 0.8, 4.0, 11.7, 1.6, ("A lecture: the basics, five methods, and how they compare." if LECTURE else
           f"A self-study course: the basics, {len(KEYS)} methods step by step, and how they compare.")
           + "\nYou need algebra with matrices and a first idea of neural networks.", size=15, color=A.COL_SUB)
    note(sl, "Welcome. The question of the hour: five antennas hear a wave; from which direction does it come?", 0.5)
    CUR.update(theme="Overview", key="front")
    sl = new("Click a chapter to jump to it; every slide links back here", key="agenda", no="", name="How to use this deck" if not LECTURE else "The plan for this hour")
    rows = [("basics", "The basics", "waves, matrices, noise, scores")]
    rows += [(f"ch_{k}", f"{CH[k]}. {NAME_OF[k][0]}", TX.ONE_LINE[k]) for k in KEYS]
    rows += [("compare", f"{N_CMP}. Comparison", "scores, cost, which method when"),
             ("appendix", "Appendix: derivations", "the full algebra behind the steps")]
    half = len(rows) if LECTURE else -(-len(rows) // 2)
    for i, (key, name, what) in enumerate(rows):
        x, y = 0.4 + 4.35 * (i // half), 1.2 + (i % half) * 0.72
        th = "Overview" if key in ("basics", "appendix") else "Results" if key == "compare" else NAME_OF[key[3:]][1]
        IV.link(sl, x, y, 4.1, 0.42, name, key, C.C_ACC(th), size=12.5, bold=True)
        A.text(sl, x, y + 0.4, 4.2, 0.28, what, size=10.5, color=A.COL_SUB)
    x = 5.2 if LECTURE else 9.2
    A.text(sl, x, 1.15, 3.9, 0.35, "Two scenes, and how to read a slide", size=14, bold=True)
    D = PR.D
    A.bullets(sl, x, 1.55, 7.6 if LECTURE else 3.85, 2.6, [
        ("One source:", f"at {PR.degs(D['gt1'])}, {D['snr1']:.0f} dB."),
        ("Two paths:", f"at {PR.degs(D['gt2'])}, {D['snr2']:.0f} dB; the second is an echo."),
        ("On each step:", "a title, an equation that defines something new, then the same in plain words."),
        ("Derivation ▸", "opens the full algebra. Its Back button returns to your slide."),
        ("Legend:", "one box at the bottom, with this slide's symbols only."),
        ("Symbols ▸", "opens the list of the common ones, such as θ and N."),
        ("Words:", "the next slide explains the terms we use.")], size=14 if LECTURE else 12)
    note(sl, "Name the five methods and promise one question per method. Then show the two scenes we follow.", 1)
    sl = new("Come back here whenever a word is new", no="", name="Words you will meet")
    terms = TERMS + [("DoAFormer-Lite:", "a much smaller DoAFormer.")] * LECTURE
    half = -(-len(terms) // 2)
    for k, part in enumerate((terms[:half], terms[half:])):
        A.bullets(sl, 0.5 + 6.3 * k, 1.2, 6.0, 6.0, part, size=14)
    note(sl, "Do not read the list out. Point at fingerprint, grid, ML and refine; the rest can wait.", 0.5)
    common_slide()


OTHERS = [("ml2d", "Joint ML search"), ("mft", "MFOCUSS tuned"), ("iaa", "IAA"), ("du", "DU-MFOCUSS"),
          ("ssn", "SubspaceNet"), ("lite", "DoAFormer-Lite")]


def others():
    """The lecture's scores list methods it does not teach: one line each."""
    sl = new("The other methods, one line each", sub="We did not cover these today; the self-study deck does, step by step")
    C.table(sl, 0.6, 1.25, 12.0, [["Method", "What it does", "How it relates to today's methods"]] +
            [[n, TX.ONE_LINE[k], TX.RELATES[k]] for k, n in OTHERS], [2.6, 4.6, 4.8], size=14, head_fill=B.THEMES["Results"][0])
    note(sl, "Read the first column and the last one. The next slides compare all of them.", 1)


def comparison():
    CUR.update(no=N_CMP, name="Comparison", theme="Results", c=0, skip=False, key="compare")
    N = IV.NAME
    if LECTURE:
        others()
    sl = new("The scores", key="compare", sub=f"Two sources: averages over {IV.N_PAIR_CELLS} test settings; green = best, red = worst")
    rows = [["#", "Method", "GOSPA °", "MAP score %", "RMS °", "MD %", "One source: GOSPA °"]]
    rows += [[str(I.rank_txt(m)), N(m), f"{IV.pair(m):.2f}", f"{IV.p_map(m):.1f}", f"{IV.p_rms(m):.2f}", f"{IV.p_md(m):.1f}",
              f"{IV.single(m):.2f}"] for m in I.RANK]
    IV.heat_table(sl, 0.5, 1.2, 12.3, rows, [0.6, 4.2, 1.4, 1.6, 1.4, 1.3, 1.8],
                  [(2, True, 2), (3, False, 1), (4, True, 2), (5, True, 1), (6, True, 2)], size=13, head_fill=B.THEMES["Results"][0])
    A.bullets(sl, 0.6, 5.55, 12.2, 1.8, [
        ("Read:", "GOSPA, RMS and MD: lower is better. MAP score: higher is better."),
        ("One source:", "nearly every method is good. Two sources separate them."),
        ("SubspaceNet:", "the refine runs for one of its two trained versions; the other gives its own angles."),
        ("Not listed:", "DoA-Swin. We dropped it after a smaller trial, before these tests.")] + ([] if LECTURE else [
        ("Not listed:", "alternating projection, a faster way to the joint search's answer (chapter %d)." % CH["mlap"])]), size=14)
    note(sl, "Read the first row, then the beamscan's row, then the one-source column.", 2)
    IV.NAME = lambda m: N(m).split(" + ")[0]               # short labels: the full names collide in the plot
    png, _ = IV.fig_cost()
    IV.NAME = N
    sl = new("Accuracy against cost", sub="left: error and run time; right: the learned methods' memory")
    w = 12.3
    from PIL import Image
    with Image.open(png) as im:
        h = w * im.size[1] / im.size[0]
    sl.shapes.add_picture(str(png), Inches(0.5), Inches(1.15), Inches(w), Inches(h))
    A.bullets(sl, 0.6, 1.2 + h, 12.2, BOTTOM - 1.2 - h, [
        ("Read:", "down is more accurate, left is cheaper. The dashed line joins the best trade-offs."),
        ("Included:", "MUSIC, both MFOCUSS versions, IAA, DU-MFOCUSS and SubspaceNet are shown with their refine."),
        ("SubspaceNet:", "one of its two trained versions uses the refine. The other gives its own angles."),
        ("DU-MFOCUSS:", "its 24 numbers shift the settings of MFOCUSS tuned. That small network, 324 weights, is not counted.")], size=14)
    note(sl, "Point at the lower left: accurate and cheap. The dashed line joins the methods worth choosing.", 1.5)
    best = I.RANK[0]
    classical = IV.BEST_CL
    assert best == IV.DFM and IV.ms(IV.ML_BS) == min(IV.ms(m) for m in C.DEPLOYED), "the advice below no longer follows the numbers"
    sl = new("Which method when?", sub="Read from the same tests")
    C.table(sl, 0.4, 1.2, 12.5, [
        ["Your situation", "A good choice", "Why"],
        ["One source", N(IV.ML_BS), f"exact for one source in independent noise, and the fastest: {IV.ms(IV.ML_BS):.1f} ms"],
        ["Two close sources, nothing to train with", N(classical), f"lowest two-source GOSPA without any training: {IV.pair(classical):.2f}°"],
        ["Training data and enough memory", N(best), f"lowest two-source GOSPA of all: {IV.pair(best):.2f}°, {IV.kb(IV.WEIGHTS[best]) / 1e3:.1f} MB"],
        ["Training data, little memory", N(IV.LITE), f"{IV.pair(IV.LITE):.2f}° with only {IV.kb(IV.WEIGHTS[IV.LITE]):.0f} kB of weights"],
        ["A reference to check others against", N(IV.ML_2D), f"tries every pair, but takes {IV.ms(IV.ML_2D):.0f} ms"]],
        [4.0, 3.4, 5.1], size=14, head_fill=B.THEMES["Results"][0])
    note(sl, "Let the class choose for each row before you read the answer.", 1.5)
    sl = new("What to take home", sub="The ideas that come back in every chapter")
    A.bullets(sl, 0.6, 1.3, 12.0, 5.8, [
        ("An angle is a phase pattern.", "Every method compares the data with these fingerprints."),
        ("The beam has a width.", "Sources closer than that merge, unless the method fits them together."),
        ("Echoes hide a source.", "Two alike signals leave only one direction in the covariance."),
        ("Extra knowledge helps.", "Few sources, an exact array model, or examples to learn from."),
        ("Learning and physics work well together.", "The network finds the region; the likelihood places the angle."),
        ("Bigger is not always better.", f"DoAFormer-Lite is {I.DF_PARAMS / I.N_LEARNED:.0f} times smaller and "
                                         f"{IV.pair(IV.LITE) - IV.pair(best):.2f}° behind."),
        ("A failed idea teaches too.", f"DoA-Swin's spectra ({chapter('swin')}) hid the close pairs, so the network saw too little.")], size=17)
    note(sl, "Then take questions. Ask everyone for the one idea they will remember.", 1.5)


# ================================================================ checks and main
BANNED = [r"\bblock \d\.\d", r"\bsection \d", r"\bPart \d", r"(?i)\blegacy\b", r"(?i)\bbench\b", r"(?i)\bstep C\b", r"(?i)\brun 2\b",
          r"(?i)held-out", r"(?i)\bprimer\b", r"(?i)\bparity\b", r"\bdev\b", r"\bpilot\b", r"\bseed \d", r"\bLite\b(?<!DoAFormer-Lite)", r"(?i)interview"]


def check_text(prs, notes):
    """No project jargon and no pointer to a slide this deck does not have."""
    items = [(f"slide {i}", tf.text) for i, sl in enumerate(prs.slides, 1) for tf in IV._frames(sl.shapes)]
    items += [("equation or plot", t) for t in IV.SAN_TEXT] + [(f"notes {i}", t) for i, t in notes.items()]
    bad = {(w, p, t[:110]) for w, t in items for p in BANNED if re.search(p, t)}
    bad |= {(w, "chapter", t[:110]) for w, t in items for n in re.findall(r"[Cc]hapter (\d+)", t) if int(n) > N_CMP}
    if LECTURE:
        bad |= {(w, "no self-study chapter here", t[:110]) for w, t in items if re.search(r"\(the self-study deck\)", t) and "slide" not in w and "equation" not in w}
    return sorted(bad)


def setup():
    Z.SAN_MAP += TX.FIG_WORDING
    IV.FIGD = IV.REPO / f"data/simulations/Plots/interview/student_{VARIANT}"
    IV.FIGD.mkdir(parents=True, exist_ok=True)
    IV._san_setup()
    B.prs = Presentation()
    B.prs.slide_width, B.prs.slide_height = Inches(B.SLIDE_W), Inches(B.SLIDE_H)
    IV.W3 = IV.fig_beam()[1]
    A.build_algs(); IV.build_derivations()
    save = PR._save

    def record(fig, name):
        txt = []
        for ax in fig.axes:
            txt += [ax.get_title(), ax.get_xlabel(), ax.get_ylabel()] + [t.get_text() for t in ax.texts]
            txt += [t.get_text() for t in ax.get_xticklabels() + ax.get_yticklabels() if "$" in t.get_text() and "mathdefault" not in t.get_text()]
            if ax.get_legend():
                txt += [t.get_text() for t in ax.get_legend().get_texts()]
        FIGTXT[name] = txt
        if name == "music_terms":                              # room for its legend below the curves
            fig.axes[0].set_ylim(1e-10, 3); fig.axes[0].legend(loc="lower center", ncol=2, fontsize=7)
        if name == "ml_snap":                                  # its legend covered the curves
            fig.axes[0].legend(loc="lower right", fontsize=6.5, handlelength=1.3)
        if name == "lite_idea":                                # room for the star of the truth
            fig.axes[0].set_ylim(top=fig.axes[0].get_ylim()[1] + 1)
        fig.tight_layout()
        rend = fig.canvas.get_renderer()
        for ax in fig.axes:                                    # a label that leaves the picture goes on two lines
            lab = ax.yaxis.label
            ax.yaxis.get_tightbbox(rend)
            at = lab.get_window_extent(rend)
            if lab.get_text() and (at.y1 > fig.bbox.height or at.y0 < 0):
                q = re.findall(r"(?:\$[^$]*\$|[^\s$])+", lab.get_text())
                k = min(range(1, len(q)), key=lambda i: abs(len(" ".join(q[:i])) - len(" ".join(q[i:]))))
                lab.set_text(" ".join(q[:k]) + "\n" + " ".join(q[k:]))
                LOG.append(f"{name}: the label is on two lines: {' '.join(q)}")
        save(fig, name)
    PR._save = record
    PR._ax = lambda w=FIG[0], h=FIG[1]: plt.subplots(figsize=(FIG[0], min(h, FIG_H)))
    PR.init(IV)
    SF.draw()
    for k, v in {**SS.SYM, **SA.SYM, "st_mnow": ("m", "number of the source that we move now", "--")}.items():
        assert k not in A.SYM, k
        A.SYM[k] = v
    for k, mean in SS.MEANING.items():
        A.SYM[k] = (A.SYM[k][0], mean, A.SYM[k][2])
    return student_specs()


def content(S):
    """The basics' slides and each chapter's [(chapter whose step it is, slide)], checked."""
    V = basics_numbers()
    basics, ch = SS.basics(V), SS.chapters(chapter_numbers(V))
    order = [(f"basics {p['id']}", p) for p in basics]
    for key, _, _ in TX.CHAPTERS:
        order += [(f"{key} {p['id']}", p) for p in ch[key]] + [(f"{key} recipe", [tex for _, tex, _ in recipe(key, S[key])[0]])]
    order += [(f"derivation {k}", [q[1] for p, _ in SA.slides(d) for q in p["lines"] if len(q) == 3]) for k, d in SA.DER.items()]
    steps_of = {f"basics.{p['id']}": p["steps"] for p in basics} | {f"{k}.{p['id']}": p["steps"] for k in ch for p in ch[k]}
    bad = check_steps(order) + check_plan(steps_of) + check_words()
    assert not bad, "steps:\n" + "\n".join(bad)
    steps = {k: [(k, p) for p in ch[k]] for k in KEYS}
    if LECTURE:
        by = {p["id"]: p for p in basics} | {f"{k}.{p['id']}": p for k in ch for p in ch[k]}
        basics = [{**by[i], "skip": i in TX.SKIP} for i in TX.LECTURE_BASICS]
        steps = {k: [(q.split(".")[0], {**by[q], "skip": q in TX.SKIP}) for q in TX.LECTURE[k]] for k in KEYS}
    return basics, steps, steps_of


def check_plan(steps_of):
    """Every step of a topic is on one of its slides, or in a derivation that one of them opens; no two pictures are alike."""
    bad = [f"the plan has no slides for {t}" for t in steps_of if t not in SB.PAGES]
    for t, pages in SB.PAGES.items():
        n = len(steps_of[t])
        shown = [i for g in pages for i in g["steps"]]
        der = {k for g in pages for k in g["more"].values()}
        inside = {q[1] for k in der for p, _ in SA.slides(SA.DER[k]) for q in p["lines"] if len(q) == 2 and q[0] == t}
        bad += [f"{t}: step {i} is on no slide" for i in range(1, n + 1) if i not in shown and i not in inside]
        bad += [f"{t}: step {i} is planned twice or does not exist" for i in shown if shown.count(i) > 1 or i > n]
        bad += [f"{t}: a derivation at step {i}, which is on another slide" for g in pages for i in g["more"] if i not in g["steps"]]
        bad += [f"{t}: needs two pictures" for g in pages if len(g["figs"]) != 2]
    used = {k for pages in SB.PAGES.values() for g in pages for k in g["more"].values()}
    return bad + [f"nothing opens the derivation {k}" for k in SA.DER if k not in used]


def check_words():
    """Short sentences in the block diagrams, the captions and the derivations too."""
    txt = [(f"blocks {k}", t) for k, q in SB.BLOCKS.items() for t in [q["cap"]] + [b for _, b in q["boxes"]] + [f"{a} {b}" for a, b in q["qa"]]]
    txt += [(f"plan {k}", t) for k, pages in SB.PAGES.items() for g in pages for t in [c for _, c in g["figs"]] + [g["purpose"] or ""]]
    txt += [(f"derivation {k}", t) for k, q in SA.DER.items() for d, _ in SA.slides(q) for t in [d["cap"], d["title"], d["part"]] + [v for q in d["lines"] if len(q) == 3 for v in (q[0], q[2])]]
    return [f"{w}: too long: {q}" for w, t in txt for q in re.split(r"(?<=[.!?:;])\s+", t) if len(re.findall(r"[^\s]*\w[^\s]*", q)) > MAX_WORDS]


def keep_text():
    """Remember the LaTeX of every formula picture, for tools/dump_student_deck.py; returns the function that saves the list."""
    tex, real = {}, A.tex_png
    sha = lambda f: hashlib.sha1(f.read_bytes()).hexdigest()

    def tex_png(s, pt):
        out = real(s, pt)
        tex[out] = Z.san(s)
        return out
    A.tex_png = tex_png

    def save():
        figs = {fig_path(f): [f, [t for t in FIGTXT.get(f, []) if t]] for q in SLIDES for f in q["figs"]}
        (IV.FIGD / f"student_text_{VARIANT}.json").write_text(
            json.dumps(dict(tex={sha(f): t for f, t in tex.items()}, figs={sha(f): t for f, t in figs.items()})), encoding="utf-8")
    return save


def main():
    S = setup()
    save_text = keep_text()
    basics, steps, steps_of = content(S)
    front()
    basics_slides(basics)
    for key in KEYS:
        chapter_slides(key, S, steps[key])
    comparison()
    appendix(steps_of)
    prs = B.prs
    where = {sl.shapes._spTree: sl for sl in prs.slides}
    for sh, key in IV.LINKS:                                   # a block that no slide explains leads to the block diagram
        to = IV.ANCH.get(key) or IV.ANCH[f"flow_{key.split('_')[1]}"]
        if where[sh._element.getparent()] is not to:
            sh.click_action.target_slide = to
    notes = {i: Z.san(sl.notes_slide.notes_text_frame.text) for i, sl in enumerate(prs.slides, 1) if sl.has_notes_slide}
    hits, n = IV._san_pass(prs)                              # sanitizes every run, clears the notes, checks for leaks
    hits += Z.leaks([(f"notes {i}", t) for i, t in notes.items()])
    assert not hits, "leaks:\n" + "\n".join(map(str, hits[:40]))
    bad = check_text(prs, notes)
    assert not bad, "project wording left:\n" + "\n".join(map(str, bad[:40]))
    assert not LECTURE or len(notes) == len(prs.slides), f"slides without notes: {set(range(1, len(prs.slides) + 1)) - set(notes)}"
    for i, t in notes.items():
        prs.slides[i - 1].notes_slide.notes_text_frame.text = t
    print(f"leak check: {n + len(notes)} strings, 0 hits")
    out = OUT
    if (OUT.parent / f"~${OUT.name}").exists():
        out = IV.FIGD / OUT.name
        print(f"{OUT.name} is open in PowerPoint: writing {out}")
    if LECTURE:
        print(f"lecture time: about {sum(m for m, _ in MINUTES):.0f} minutes, {sum(m for m, s in MINUTES if not s):.0f} without the slides that can be skipped")
    pptx_runs.run_level_fonts(prs)
    prs.save(out)
    print(f"SAVED {out} ({len(prs.slides)} slides)")
    save_text()
    for s in NOFIT + LOG + A.SCALE_LOG:
        print("LAYOUT", s)
    assert not NOFIT, f"{len(NOFIT)} things do not fit"


if __name__ == "__main__":
    main()
