"""The student decks (Task 77, 2026-12-26): DoA estimation for an EE student who knows algebra and basic neural networks.

The user (2026-12-26): "make a new standalone deck and presentation for the students"; "above each equation we want a
title with explanation of that step of equation (one liner)"; "add another line of explanation to each equation step and
make each step asign a new parameter, as done in papers"; "fully understandable by someone who knows only basic ee
coures like dsp, algebra and basic nn".

  self     DOA_AI_Students.pptx          self-study: basics, 13 algorithm chapters, comparison
  lecture  DOA_AI_Students_Lecture.pptx  a talk: some basics, five methods, comparison, with speaker notes

The steps (title, an equation that defines something new, one line in plain words) live in student_steps.py. The
chapters' other slides reuse the interview decks' primer content (interview_primer.SPECS), so a fix there reaches these
decks too; student_text.py adds the student wording, the pseudocode and the lecture plan. Every legend is read off its
slide (detect), and check_steps asserts that every defined quantity is used later. Both decks go through the sanitized
interview deck's name replacements and leak check, notes included.

Run: python deck/build_student_deck.py [self|lecture]   (CPU; without an argument: both, one after the other)
"""
import functools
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
from pptx import Presentation
from pptx.util import Inches, Pt
import build_interview_deck as IV
import interview_primer as PR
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
LX, LW, RX, RW, TOP, BOTTOM = IV.LX, 8.45, 9.05, 3.9, IV.TOP, IV.BOTTOM     # steps on the left; plot and legend on the right
FIG_H, FIG = 2.2, (4.0, 2.5)                                  # a step slide's plot: height at most [in]; size as drawn [in]
EQ_PT, TITLE_PT, WHY_PT, BUL_PT = 15, 13, 12.5, 12.5          # equation, its title, its explanation, bullets
TITLE_H, INDENT, GAP = 0.27, 0.24, 0.10                       # [in]
LEG_PT, LEG_COL, LEG_GAP, ROW_GAP = 10.5, 3.72, 0.2, 0.045    # legend type size; one legend column's width [in]
LEG_CM = (2.25, 5.6, 1.1)                                     # its symbol, meaning and units columns [cm]
MAX_PARTS = 4                                                 # a step slide splits over at most this many slides
MAX_WORDS = 17                                                # per sentence
TOY = dict(n=200, snr_db=20.0, lr=0.3, steps=40, seed=0)      # the one-neuron training run of the basics
MINUTES = []                                                  # the lecture's (time, may be skipped) per slide
MIN_STEP, MIN_SLIDE = 0.33, 0.3                               # the lecture's time per equation and per slide [min]
SLIDES = []                                                   # per equation slide: what it shows and its legend (checks)
LOG = []
CUR = dict(no=0, name="", theme="Overview", c=0, expected=False)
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
        flow = TX.FLOW.get(key, P["flow"])
        assert len(flow) == len(P["flow"]), key
        P["flow"] = refs(flow)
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


def text_h(s, w, pt):
    """The height [in] of a paragraph; a line holds about w * 1.95 * 72 / pt characters."""
    return max(1, -(-len(s) // int(w * 1.95 * 72 / pt))) * pt * 1.2 / 72


def step_h(s):
    w, h = size_of(s["eq"], EQ_PT)
    return TITLE_H + h * min(1.0, (LW - INDENT) / w) + 0.02 + text_h(s["why"], LW - INDENT, WHY_PT) + GAP


def para(sl, x, y, w, h, s, pt):
    """Plain text at a fixed size (A.text turns long strings into bullets)."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_top = tf.margin_bottom = 0
    r = tf.paragraphs[0].add_run()
    r.text, r.font.size, r.font.color.rgb = s, Pt(pt), A.COL_TEXT


def draw_steps(sl, steps, y, col, what):
    for num, s in steps:
        A.text(sl, LX - 0.08, y - 0.04, LW + 0.1, TITLE_H, f"{num}. {s['title']}", size=TITLE_PT, bold=True, color=col)
        _, h = A.place(sl, A.tex_png(s["eq"], EQ_PT), LX + INDENT, y + TITLE_H, LW - INDENT, what=what)
        para(sl, LX + INDENT - 0.08, y + TITLE_H + h + 0.02, LW - INDENT + 0.16, text_h(s["why"], LW - INDENT, WHY_PT), s["why"], WHY_PT)
        y += step_h(s)
    return y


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
       "st_vt": [r"\\vartheta_\d"],
       "pr_Phi": [r"(?:\\hat\{\\boldsymbol\\Phi\}|\\boldsymbol\\Phi)\^\{\([^{}]*\)\}", r"\\boldsymbol\\Phi(?![_^])"]}
_WORDS = (r"\\(?:mathrm|operatorname)\{(?:new|diag|mean|std|Re|Im|const|deg|rad|noise)\}|\\text\{[^{}]*\}|\\(?:begin|end)\{bmatrix\}|e(?=\^)")
_CMDS = set("""displaystyle tfrac frac sum prod sqrt big Big bigg Bigg left right lVert rVert cdots dots ldots times to leftarrow
Rightarrow propto approx le ge in infty mid quad qquad cdot pm min max arg ln log sin cos tanh circ mathrm mathbf boldsymbol
mathcal operatorname sim ne perp bar tilde hat partial det mathbb text star ast dfrac""".split())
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
    for k in (*SS.SYM, *SS.MEANING):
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


def keys_of(texs, fig=None, plain="", where=""):
    """The legend's rows: every symbol of these lines, this plot and this plain text."""
    out = [k for t in texs + FIGTXT.get(fig, []) for k in detect(t, where)]
    return closed(out + [k for rx, k in _PLAIN if re.search(rx, plain)])


def closed(keys):
    """These symbols, and those that their own legend rows mention."""
    out = list(dict.fromkeys(keys))
    for k in out:                                              # grows while it runs
        out += [q for q in dict.fromkeys(detect(A.SYM[k][1], f"the legend row of {k}")) if q not in out]
    return out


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
            if not s["new"] or not re.search(r":=|:\\propto|\\leftarrow", s["eq"]):
                bad.append(f"{name}: {s['title']}: defines nothing")
            bad += [f"{name}: {s['title']}: {k} is never used" for k in s["new"] if k not in later and not s["end"]]
            later = (later - set(s["new"])) | set(has)
            for q in re.split(r"(?<=[.!?:;])\s+", f"{s['title']}. {s['why']}"):
                if len(re.findall(r"[^\s]*\w[^\s]*", q)) > MAX_WORDS:
                    bad.append(f"{name}: too long: {q}")
    return bad[::-1]


# ================================================================ legend: rows of one size, poured into columns
def _row(cells):
    a, b, c = LEG_CM
    return (rf"\begin{{tabular}}{{@{{}}>{{\raggedright\arraybackslash}}p{{{a}cm}}@{{\hspace{{0.15cm}}}}>{{\raggedright\arraybackslash}}"
            rf"p{{{b}cm}}@{{\hspace{{0.15cm}}}}p{{{c}cm}}@{{}}" + rf"}}{cells}\end{{tabular}}")


def row_png(key):
    sym, mean, unit = A.SYM[key]
    if key in ("st_ga", "st_cgl", "Wqkv", "pr_WMSA"):         # wider than the column: let the line break after a comma
        sym = re.sub(r",(?:\\ )?", ",$ $", sym)
    return A.tex_png(_row(rf"${sym}$ & {mean} & {unit}"), LEG_PT)


@functools.lru_cache(None)
def row_h(key):
    return A.tex_size(row_png(key))[1]


def head_png():
    return A.tex_png(_row(r"\textbf{Symbol} & \textbf{Meaning} & \textbf{Units}"), LEG_PT)


def columns(regions):
    out = []
    for x, y, w, h in regions:
        n = max(1, int((w + LEG_GAP + 0.02) / (LEG_COL + LEG_GAP)))
        out += [(x + i * (LEG_COL + LEG_GAP), y, y + h) for i in range(n)]
    return out


def pour(keys, regions):
    """[(png, x, y)] of the header and rows down the regions' columns; None if they do not fit."""
    hh = A.tex_size(head_png())[1]
    out, rest = [], list(keys)
    for x, y, yb in columns(regions):
        hs = [row_h(k) for k in rest]
        if not rest or y + hh + ROW_GAP + hs[0] > yb:
            continue
        out.append((head_png(), x, y))
        y += hh + ROW_GAP + 0.03
        while rest and y + hs[0] <= yb:
            out.append((row_png(rest.pop(0)), x, y))
            y += hs.pop(0) + ROW_GAP
    return None if rest else out


def put_legend(sl, rows):
    for png, x, y in rows:
        w, h = A.tex_size(png)
        sl.shapes.add_picture(str(png), Inches(x), Inches(y), Inches(w), Inches(h))


def legend_in(sl, keys, regions, meaning_cm=None):
    """interview_primer's paper, flow, example and verdict slides call this in place of the interview deck's legend."""
    keys = closed(keys)
    rows = pour(keys, regions)
    assert rows, f"slide {len(B.prs.slides)} ({CUR['name']}): the legend's {len(keys)} rows do not fit"
    put_legend(sl, rows)


# ================================================================ slides
def new(title, theme=None, sub=None, key=None, skip=False):
    CUR["c"] += 1
    skip = skip or CUR.get("skip", False)
    return IV.new(f"{CUR['no']}.{CUR['c']} {title}", theme or CUR["theme"],
                  (sub if sub is not None else f"Chapter {CUR['no']}: {CUR['name']}") + " · can be skipped in a short lecture" * skip, part="S", key=key)


def note(sl, s, minutes=0.0, skip=False):
    if LECTURE:
        skip = skip or CUR.get("skip", False)
        MINUTES.append((minutes, skip))
        A.notes(sl, (f"Time: about {minutes:.1f} min.\n" if minutes else "") + "Short of time? Skip this slide.\n" * skip + s)


def fig_path(name):
    p = PR.FIGD / f"{name}.png"
    return p if p.exists() else IV.FIGD / f"{name}.png"


def eq_slides(title, steps, items, fig, cap, notes="", skip=False):
    """The steps on the left (the purpose above them, the other bullets below), plot and legend on the right; as many
    slides as the content needs."""
    col = B.THEMES[CUR["theme"]][1]
    steps = list(enumerate(steps, 1))
    lead, tail = items[:1], items[1:]
    from PIL import Image
    with Image.open(fig_path(fig)) as im:
        fh = min(RW * im.size[1] / im.size[0], FIG_H)
    yr = TOP + fh + 0.08 + text_h(cap, RW - 0.2, A.CAP_PT) + 0.1
    bh = lambda bul: A.bul_need(LW, bul, BUL_PT) + 0.02 if bul else 0
    best = None
    for n in range(1, MAX_PARTS + 1):
        for cuts in _cuts(len(steps), n):
            plan = []
            for a, b in zip(cuts[:-1], cuts[1:]):
                part, up, low = steps[a:b], lead if a == 0 else [], tail if b == len(steps) else []
                y0 = TOP + bh(up)
                y = y0 + sum(step_h(s) for _, s in part)
                yb = y + bh(low) + 0.06
                plain = " ".join([cap] + [f"{q} {t}" for q, t in up + low] + [f"{s['title']} {s['why']}" for _, s in part])
                keys = keys_of([s["eq"] for _, s in part], fig, plain, title)
                rows = pour(keys, [(RX, yr, RW, BOTTOM - yr), (LX, yb, LW, BOTTOM - yb)]) if yb <= BOTTOM else None
                if rows is None:
                    break
                plan.append((part, up, low, y0, y, keys, rows))
            else:
                size = max(p[4] for p in plan)
                if best is None or size < best[0]:
                    best = (size, plan)
        if best:
            break
    assert best, f"{title}: does not fit {MAX_PARTS} slides"
    plan = best[1]
    out = []
    for i, (part, up, low, y0, y, keys, rows) in enumerate(plan, 1):
        sl = new(title + (f" ({i} of {len(plan)})" if len(plan) > 1 else ""), skip=skip)
        if up:
            A.bullets(sl, LX - 0.08, TOP - 0.06, LW, bh(up), up, size=BUL_PT)
        draw_steps(sl, part, y0, col, title)
        if low:
            A.bullets(sl, LX - 0.08, y, LW, bh(low), low, size=BUL_PT)
        _, h = _picture(sl, fig, RX, TOP, RW, FIG_H)
        A.text(sl, RX, TOP + h + 0.02, RW, 0.42, cap, size=A.CAP_PT, color=A.COL_SUB)
        put_legend(sl, rows)
        SLIDES.append(dict(n=len(B.prs.slides), title=title, lines=[(j, s["title"], s["eq"], s["why"]) for j, s in part], items=up + low, fig=fig,
                           cap=cap, keys=keys))
        note(sl, notes if i == 1 else "Continue with the next equations; the plot is the same.", MIN_SLIDE + MIN_STEP * len(part), skip)
        out.append(sl)
    return out


def _cuts(n, parts):
    from itertools import combinations
    return [(0, *c, n) for c in combinations(range(1, n), parts - 1)]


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
    """The recipe on one slide, or on more if its lines or its legend need the room."""
    lines, extra = recipe(key, P)
    lines = [(i, *q, size_of(q[1], PSEUDO_PT)[1]) for i, q in enumerate(lines, 1)]
    keys = lambda part: keys_of([q[2] for q in part], plain=" ".join(q[1] for q in part), where=f"{key} pseudocode")
    for n in (1, 2, 3):
        cut = [round(i * len(lines) / n) for i in range(n + 1)]
        parts = [lines[a:b] for a, b in zip(cut, cut[1:])]
        gaps = [(BOTTOM - TOP - (0.35 if extra else 0) - sum(0.25 + q[4] for q in part)) / len(part) for part in parts]
        legs = []
        for part, gap in zip(parts, gaps):                     # the legend: right of the lines, then below them
            yb = TOP + sum(0.25 + q[4] + min(0.16, gap) for q in part) + 0.05
            legs.append(pour(keys(part), [(8.9, TOP, 4.1, BOTTOM - TOP), (LX, yb, 8.4, BOTTOM - yb - (0.35 if extra else 0))]))
        if min(gaps) > 0.03 and all(legs):
            break
    else:
        raise AssertionError(f"{key}: the pseudocode does not fit on three slides")
    col, w = B.THEMES[CUR["theme"]][1], 7.6
    for k, (part, gap, rows) in enumerate(zip(parts, gaps, legs), 1):
        sl = new("The recipe: pseudocode" + (f" ({k} of {n})" if n > 1 else ""),
                 sub=f"Chapter {CUR['no']}: {CUR['name']} · above each line: why the step is there")
        y = TOP
        for i, title, tex, where, h in part:
            A.text(sl, LX - 0.08, y - 0.05, w, 0.26, f"{i}. {title}", size=12, bold=True, color=col)
            A.text(sl, LX + w - 0.05, y - 0.05, 0.75, 0.26, f"box {where}", size=10, color=A.COL_SUB)
            A.place(sl, A.tex_png(tex, PSEUDO_PT), LX + INDENT, y + 0.25, w - INDENT, what=f"{key} pseudocode")
            y += 0.25 + h + min(0.16, gap)
        if extra and k == n:
            A.text(sl, LX - 0.08, BOTTOM - 0.32, w, 0.3, extra, size=11, color=A.COL_SUB)
        put_legend(sl, rows)
        SLIDES.append(dict(n=len(B.prs.slides), title=f"{key} pseudocode", lines=[(0, t, x, "") for _, t, x, _, _ in part], items=[], fig=None,
                           cap="", keys=keys(part)))


PSEUDO_PT = 13


def step_slide(p, specs, k):
    """One slide of student_steps (or its parts): what it does not state comes from its base, the primer's step."""
    base = specs["steps"][p["base"] - 1] if p["base"] else {}
    g = lambda f: refs(p[f]) if p.get(f) is not None else base[f]
    fig = g("fig")
    idea = specs["idea"] if specs else (None, None)
    cap = p.get("cap") or (idea[1] if fig == idea[0] else base["cap"])
    items = [("Purpose:", g("purpose"))]
    if p.get("without") or base:
        items.append(("Without it:", g("without")))
    items += list(p.get("extra", ()))
    notes = ""
    if LECTURE:
        show, ask, ans = p["talk"]
        notes = (f"Open with the purpose: {items[0][1]}\nWalk through the titles, then point at each equation and say its last line."
                 f"\nPlot: {show}\nAsk the class: {ask}\nAnswer: {ans}")
        items = [q for q in items if q[0] != "Without it:"]
    steps = [{**s, "title": refs(s["title"]), "why": refs(s["why"])} for s in p["steps"]]
    title = p.get("lec_title") if LECTURE and p.get("lec_title") else g("title")
    return eq_slides(title if k is None else f"Step {k}: {title}", steps, items, fig, cap, notes, p.get("skip", False))


def chapter_slides(key, S, steps):
    name, theme = NAME_OF[key]
    P = S[key]
    CUR.update(no=CH[key], name=name, theme=theme, c=0, skip=LECTURE and all(p["skip"] for _, p in steps), expected=P["verdict"]["rows"][0][0] == "Expected")
    sl = PR.paper_slide(CH[key], 1, 0, theme, name, P)
    IV.ANCH[f"ch_{key}"] = sl
    note(sl, "\n".join(f"{a} {b}" for a, b in P["paper"] if a.startswith(("Problem", "Idea", "Ours")))
         + f"\nPlot: {P['idea'][1]}", 1)
    sl = PR.flow_slide(CH[key], 2, 0, theme, name, P)
    note(sl, "Walk through the boxes from left to right:\n"
         + "\n".join(f"{i}. {b}: {t}." for i, (b, t) in enumerate(P["flow"], 1)), 0.5)
    for k, (ch, p) in enumerate(steps, 1):
        step_slide(p, S[ch], None if LECTURE else k)
    if not LECTURE:
        pseudo_slide(key, P)
        PR.example_slide(CH[key], 0, 0, theme, name, P)
    sl = PR.verdict_slide(CH[key], 0, 0, theme, name, P)
    note(sl, "Read the left column as the promise and the right column as what we measured.\n"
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
    fig, ax = plt.subplots(1, 2, figsize=(FIG[0], 2.2))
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
    ax.set_xlabel(r"$\theta$ [deg]"); ax.set_ylabel("how surprising the data are"); ax.set_ylim(-8, 1.45 * np.max(v - v.min())); ax.legend(loc="upper left")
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
    return dict(L=np.array(L), w1=w1, w0=w0, theory=1 / k, W=np.array(W))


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
    fig, ax = plt.subplots(figsize=(FIG[0], 2.3))
    for i, (est, lab) in enumerate(((g["Lite"]["est"], "finds both"), (g["MUSIC raw"]["est"], "finds one"))):
        ax.plot(est, [1 - i] * len(est), PR.MK[i], color=PR.PAL[i], ms=11, ls="none")
    PR._truth(ax, PR.D["gt2"])
    ax.set_yticks([1, 0]); ax.set_yticklabels(["finds both", "finds one"]); ax.set_ylim(-0.6, 1.9)
    ax.set_xlim(-75, -25); ax.set_xlabel(r"$\theta$ [deg]"); ax.legend(loc="upper center")
    PR._save(fig, "st_score")


def _fig_feat():
    """What MFOCUSS tuned's features read: the eigenvalue shares, and the beamscan's peak against its mean."""
    nu, s, az = PR.DD["music"]["nu"], PR.DD["music"]["s"], PR.DD["music"]["az"]
    fig, ax = plt.subplots(1, 2, figsize=(4.4, 2.4))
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
        ap_n=ap["scenes"], nu=DD["music"]["nu"], gnu=[float(np.median(v[:, 1] / v[:, 2])) for v in DD["rank"]["nu"].values()],
        mu_raw=DD["music"]["raw"], G=G, prune=PR._sci(DD["du"]["prune"]), live=(mf["live"][0], mf["live"][-1]), K_run=mf["K_run"],
        p0=mf["p"][0], lam0=mf["lam"][0], dom1=f["topEigDominance"], cnu=f["noiseFloorCV"], bpk=hof_doa.peak_beam_ratio(D["x2"], DD["du"]["Af"]),
        lam_t=D["mft"]["lam_t"], p_t=D["mft"]["p_t"], iaa_iters=iaa["iters"], iaa_tol=PR._sci(iaa["tol"]),
        iaa_note=f"The map then hardly moves any more. This scene uses all {iaa['iters']} passes.",
        iaa_w=(PR._half_width(iaa["az"], iaa["maps"][0]), PR._half_width(iaa["az"], iaa["maps"][-1])), K=DD["du"]["K"],
        n_lista=f"{(G * G + G * V['N']) / 1e6:.1f}", n_du=I.DU_PARAMS, dmax=DD["du"]["s_max"], tau=ss["tau"], h_shape=ss["h_shape"],
        ssn_r=DD["ssn"]["r"], ssn_raw=ss["raw"], dfm_d=dfm["d"], dfm_nh=dfm["nh"], dfm_dh=dfm["dh"], dfm_ffn=dfm["ffn"], dfm_enc=dfm["n_enc"],
        dfm_dec=dfm["n_dec"], rho_lt=lt["rho"], b_inc=lt["beta_inc"], b_coh=lt["beta_coh"], beta=lt["beta"], win=lt["win"], kappa=lt["kappa"],
        L0=sw["L0"], W=sw["window"], n_bins=sw["n_bins"], floor=sw["floor_db"], sw_d=sw["dim"], sw_nh=sw["heads"], stages=sw["stage_len"],
        reach=sw["reach"], tok_deg=sw["tok_deg"], off_deg=sw["offset_deg"], sep_tok=sw["min_sep_tok"], sw_est=sw["est"], sw_raw=sw["raw"],
        show=100 * pilot["multipath"]["share_shown"], n_c=sw["n_par_c"], n_sw=sw["n_par"])


def basics_slides(basics):
    CUR.update(no=0, name="The basics", theme="Overview", c=0)
    for i, p in enumerate(basics):
        sls = step_slide(p, None, None)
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
    sl = A.slide("How to use this deck" if not LECTURE else "The plan for this hour", "Overview", "Click a chapter to jump to it; every slide links back here")
    IV.ANCH["agenda"] = sl
    rows = [("basics", "The basics", "waves, matrices, noise, scores")]
    rows += [(f"ch_{k}", f"{CH[k]}. {NAME_OF[k][0]}", TX.ONE_LINE[k]) for k in KEYS]
    rows += [("compare", f"{N_CMP}. Comparison", "scores, cost, which method when")]
    half = len(rows) if LECTURE else -(-len(rows) // 2)
    for i, (key, name, what) in enumerate(rows):
        x, y = 0.4 + 4.35 * (i // half), 1.2 + (i % half) * 0.72
        th = "Overview" if key == "basics" else "Results" if key == "compare" else NAME_OF[key[3:]][1]
        IV.link(sl, x, y, 4.1, 0.42, name, key, C.C_ACC(th), size=12.5, bold=True)
        A.text(sl, x, y + 0.4, 4.2, 0.28, what, size=10.5, color=A.COL_SUB)
    x = 5.2 if LECTURE else 9.2
    A.text(sl, x, 1.15, 3.9, 0.35, "Two scenes we follow", size=14, bold=True)
    D = PR.D
    A.bullets(sl, x, 1.55, 7.6 if LECTURE else 3.85, 2.6, [
        ("One source:", f"at {PR.degs(D['gt1'])}, {D['snr1']:.0f} dB."),
        ("Two paths:", f"at {PR.degs(D['gt2'])}, {D['snr2']:.0f} dB; the second is an echo."),
        ("On each step:", "a title, an equation that defines something new, then the same in plain words."),
        ("On each slide:", "a plot from a real run, and every symbol explained."),
        ("Words:", "the next slide explains the terms we use.")], size=14 if LECTURE else 12)
    note(sl, "Name the five methods and promise one question per method. Then show the two scenes we follow.", 1)
    sl = A.slide("Words you will meet", "Overview", "Come back here whenever a word is new")
    terms = TERMS + [("DoAFormer-Lite:", "a much smaller DoAFormer.")] * LECTURE
    half = -(-len(terms) // 2)
    for k, part in enumerate((terms[:half], terms[half:])):
        A.bullets(sl, 0.5 + 6.3 * k, 1.25, 6.0, 5.9, part, size=14)
    note(sl, "Do not read the list out. Point at fingerprint, grid, ML and refine; the rest can wait.", 0.5)


OTHERS = [("ml2d", "Joint ML search"), ("ref", "The ML refine"), ("mft", "MFOCUSS tuned"), ("iaa", "IAA"), ("du", "DU-MFOCUSS"),
          ("ssn", "SubspaceNet"), ("lite", "DoAFormer-Lite")]


def others():
    """The lecture's scores list methods it does not teach: one line each."""
    sl = new("The other methods, one line each", sub="We did not cover these today; the self-study deck does, step by step")
    C.table(sl, 0.6, 1.25, 12.0, [["Method", "What it does", "How it relates to today's methods"]] +
            [[n, TX.ONE_LINE[k], TX.RELATES[k]] for k, n in OTHERS], [2.6, 4.6, 4.8], size=14, head_fill=B.THEMES["Results"][0])
    note(sl, "Read the first column and the last one. The next slides compare all of them.", 1)


def comparison():
    CUR.update(no=N_CMP, name="Comparison", theme="Results", c=0, skip=False)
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
    sl = new("Accuracy against cost", sub="Left: every method's error and run time. Right: the learned methods' memory")
    w = 12.3
    from PIL import Image
    with Image.open(png) as im:
        h = w * im.size[1] / im.size[0]
    sl.shapes.add_picture(str(png), Inches(0.5), Inches(1.15), Inches(w), Inches(h))
    A.bullets(sl, 0.6, 1.2 + h, 12.2, BOTTOM - 1.2 - h, [
        ("Read:", "down is more accurate, left is cheaper. The dashed line joins the best trade-offs."),
        ("Included:", "MUSIC, both MFOCUSS versions, IAA, DU-MFOCUSS and SubspaceNet are shown with their refine."),
        ("SubspaceNet:", "one of its two trained versions uses the refine. The other gives its own angles.")], size=14)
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
        save(fig, name)
    PR._save = record
    PR._ax.__defaults__ = FIG
    PR.init(IV)
    for k, v in SS.SYM.items():
        assert k not in A.SYM, k
        A.SYM[k] = v
    for k, mean in SS.MEANING.items():
        A.SYM[k] = (A.SYM[k][0], mean, A.SYM[k][2])
    IV.legend_in = legend_in
    PR._notes = lambda sl, s: None
    names = {"The paper's claims against our bench": "What the paper says, what we measured", "The paper and its idea": "The idea"}

    def primer_new(no, j, title, theme, sub):
        t = names.get(title, title)
        if CUR["expected"] and t.startswith("What the paper says"):
            t = "What we expected, what we measured"
        return new(t, theme)
    PR._new = primer_new
    return student_specs()


def content(S):
    """The basics' slides and each chapter's [(chapter whose step it is, slide)], checked."""
    V = basics_numbers()
    basics, ch = SS.basics(V), SS.chapters(chapter_numbers(V))
    order = [(f"basics {p['id']}", p) for p in basics]
    for key, _, _ in TX.CHAPTERS:
        order += [(f"{key} {p['id']}", p) for p in ch[key]] + [(f"{key} recipe", [tex for _, tex, _ in recipe(key, S[key])[0]])]
    bad = check_steps(order)
    assert not bad, "steps:\n" + "\n".join(bad)
    for p in [] if LECTURE else [p for c in ch.values() for p in c]:
        p["steps"] = [s for s in p["steps"] if not s["lec"]]
    steps = {k: [(k, p) for p in ch[k]] for k in KEYS}
    if LECTURE:
        by = {p["id"]: p for p in basics} | {f"{k}.{p['id']}": p for k in ch for p in ch[k]}
        basics = [{**by[i], "skip": i in TX.SKIP} for i in TX.LECTURE_BASICS]
        steps = {k: [(q.split(".")[0], {**by[q], "skip": q in TX.SKIP}) for q in TX.LECTURE[k]] for k in KEYS}
    return basics, steps


def main():
    S = setup()
    basics, steps = content(S)
    front()
    basics_slides(basics)
    for key in KEYS:
        chapter_slides(key, S, steps[key])
    comparison()
    prs = B.prs
    for sh, key in IV.LINKS:
        sh.click_action.target_slide = IV.ANCH[key]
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
    for s in LOG + A.SCALE_LOG:
        print("LAYOUT", s)


if __name__ == "__main__":
    main()
