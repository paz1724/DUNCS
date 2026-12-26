"""The student decks (Task 77, 2026-12-26): DoA estimation for an EE student who knows algebra and basic neural networks.

The user (2026-12-26): "make a new standalone deck and presentation for the students"; "above each equation we want a
title with explanation of that step of equation (one liner). do that througout all the presentation".

  self     DOA_AI_Students.pptx          self-study: basics, 13 algorithm chapters, comparison
  lecture  DOA_AI_Students_Lecture.pptx  a one-hour talk: some basics, five methods, comparison, with speaker notes

The algorithm chapters reuse the interview decks' primer content (interview_primer.SPECS), so a fix there reaches these
decks too. student_text.py adds the title above every equation, the student wording, the pseudocode and the lecture
notes. Both decks go through the sanitized interview deck's name replacements and leak check, notes included.

Run: python deck/build_student_deck.py [self|lecture]   (CPU; without an argument: both, one after the other)
"""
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
from pptx.util import Inches
import build_interview_deck as IV
import interview_primer as PR
import student_text as TX
import pptx_runs

A, B, C, I, Z = IV.A, IV.B, IV.C, IV.I, IV.Z
LECTURE = VARIANT == "lecture"
OUT = IV.OUT.with_name(f"DOA_AI_Students{VARIANTS[VARIANT]}.pptx")
KEYS = [k for k, _, _ in TX.CHAPTERS if not LECTURE or k in TX.LECTURE]
CH = {k: i for i, k in enumerate(KEYS, 1)}                     # algorithm -> its chapter in this deck
N_CMP = len(KEYS) + 1                                         # the comparison chapter
NAME_OF = {k: (n, th) for k, n, th in TX.CHAPTERS}
LX, LW, RX, RW, TOP, BOTTOM = IV.LX, IV.LW, IV.RX, IV.RW, IV.TOP, IV.BOTTOM
EQ_PT, TITLE_PT, BUL_PT = 15, 13, 13                          # equation, its title, bullets
TITLE_H, INDENT, GAP = 0.27, 0.24, 0.10                       # [in]
LEG_PT, LEG_COL, LEG_GAP, ROW_GAP = 10.5, 3.72, 0.2, 0.045    # legend type size; one legend column's width [in]
LEG_CM = (2.25, 5.6, 1.1)                                     # its symbol, meaning and units columns [cm]
MAX_PARTS = 3                                                 # a step splits over at most this many slides
TOY = dict(n=200, snr_db=20.0, lr=0.3, steps=40, seed=0)      # the one-neuron training run of the basics
MINUTES = []                                                  # the lecture's time per slide
SLIDES = []                                                   # per equation slide: what it shows and its legend (checks)
LOG = []
CUR = dict(no=0, name="", theme="Overview", c=0, expected=False)
FIGTXT = {}                                                   # plot name -> the strings drawn in it
TERMS = [("Azimuth:", "the wave's direction; 0° is straight ahead."),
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


# ================================================================ new symbols (basics); the others are the interview deck's
BASIC_SYM = {
    "st_snr": (r"\operatorname{SNR}", "signal-to-noise ratio at one antenna", "dB"),
    "st_Rnn": (r"\hat R_{nn'}", r"entry of $\hat{\mathbf R}$ for antennas $n$ and $n'$", "--"),
    "st_xnt": (r"x_{n,t}", r"what antenna $n$ records in snapshot $t$", "--"),
    "st_conj": (r"\overline{(\cdot)}", "complex conjugate: the phase flipped", "--"),
    "st_norm": (r"\lVert\cdot\rVert", "length of a vector: root of the summed squared sizes", "--"),
    "st_eps": (r"\varepsilon_{n,t}", r"noise at antenna $n$ in snapshot $t$", "--"),
    "st_etah": (r"\hat\eta", "best-fitting noise power", "power"),
    "st_amt": (r"\alpha_{m,t}", r"signal of path $m$ at snapshot $t$", "--"),
    "st_b": (r"b,\ N_b", "example index; number of examples", "--"),
    "st_ob": (r"\hat o_b", r"the network's output for example $b$", "--"),
    "st_phib": (r"\phi_b", r"input: measured phase step of example $b$", "rad"),
    "st_thb": (r"\theta_b", r"true direction of example $b$", "deg"),
    "st_w": (r"w_1,\ w_0", "the network's two weights", "--"),
    "st_L": (r"\mathcal L", "training loss", "--"),
    "st_lr": (r"\epsilon_{\mathrm{lr}}", "learning rate: how large each step is", "--"),
    "st_dL": (r"\partial\mathcal L/\partial w_1", r"slope of the loss in $w_1$", "--"),
    "st_pr": (r"\Pr(\cdot)", "probability density", "--"),
    "st_t": ("t", r"snapshot index $1,\dots,T$", "--"),
}
STUDENT_MEANING = {                                           # the same symbols, said without project jargon
    "fvec": "seven numbers that describe the scene: eigenvalue shares, noise floor, beam shape",
    "a": r"steering vector of angle $\theta$, the array's fingerprint, from a table",
    "dmin": "least spacing of two reported angles",
    "nel": r"antenna index $1,\dots,N$; in the transformers, a token index",
    "N": "number of antennas", "T": "number of snapshots", "Dl": "antenna spacing",
    "phi": "phase step between neighbouring antennas", "etan": "noise power per antenna",
    "an": r"entry $n$ of $\mathbf a(\theta)$ for an ideal line of antennas",
    "epsv": r"noise at snapshot $t$, independent from antenna to antenna, $N\times1$",
    "Pi": "an order in which estimates are matched to true sources",
}


# ================================================================ wording
def chapter(key):
    return f"chapter {CH[key]}" if key in CH else "the self-study deck"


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
            for k, _, _ in TX.CHAPTERS:
                b = b.replace("{%s}" % k, chapter(k))
            x = x.replace(a, b)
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
        P = reword(P, used)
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


# ================================================================ equation lines
RELATION = re.compile(r"=|<|>|\\(?:le|ge|to|leftarrow|Rightarrow|propto|approx|sim|in|min|max|sum|frac)(?![a-zA-Z])|softmax")
MATH = re.compile(r"\$([^$]*)\$")


def split_lead(s):
    """'\\textbf{3. Name:} rest' -> (3, 'Name:', ' rest'); the bold group may hold nested braces."""
    assert s.startswith(r"\textbf{"), s[:60]
    d, i = 0, 7
    while True:
        d += {"{": 1, "}": -1}.get(s[i], 0)
        if not d:
            break
        i += 1
    num, lead = re.match(r"(\d+)\.\s*(.*)$", s[8:i], re.S).groups()
    return int(num), lead, s[i + 1:]


def lines_of(key, k, step):
    """The step's lines as (number, title or None, LaTeX). Every line with an equation has a title."""
    titles, out = TX.TITLES.get(key, {}).get(k, {}), []
    for s in step["lines"]:
        num, lead, rest = split_lead(s)
        t = titles.get(num)
        rel = any(RELATION.search(m) for m in MATH.findall(s))
        assert t or not rel, f"{key} step {k} line {num}: an equation without a title: {s}"
        out.append((num, t, f"{lead}{rest}" if t else s))
    extra = set(titles) - {n for n, _, _ in out}
    assert not extra, f"{key} step {k}: titles for lines that do not exist: {extra}"
    return out


def line_h(title, tex):
    w, h = A.tex_size(A.tex_png(tex, EQ_PT))
    f = min(1.0, (LW - (INDENT if title else 0)) / w)
    return (TITLE_H if title else 0) + h * f + GAP


def draw_lines(sl, lines, y, col, what):
    for num, title, tex in lines:
        if title:
            A.text(sl, LX - 0.08, y - 0.04, LW + 0.1, TITLE_H, f"{num}. {title}", size=TITLE_PT, bold=True, color=col)
            A.place(sl, A.tex_png(tex, EQ_PT), LX + INDENT, y + TITLE_H, LW - INDENT, what=what)
        else:
            A.place(sl, A.tex_png(tex, EQ_PT), LX, y, LW, what=what)
        y += line_h(title, tex)
    return y


# ================================================================ which symbols a slide shows
def _norm(t):
    return re.sub(r"\s|\{\}|\\[,;!: ]", "", t)


_SPECIAL = {"herm": r"\^\{?H", "transp": r"\^\{?T(?![a-z])", "fro": r"rVert_F", "st_norm": r"rVert(?!_F)", "pr_nn": r"n'",
            "pr_tok": r"(?:R_|x_)", "st_conj": r"overline", "st_pr": r"\\Pr"}
_PLAIN = {"λ": ("lam", "lphat", "lam0"), "σ": ("sig", "pr_musb"), "β": ("beta",), "κ": ("kap",), "θ": ("theta", "thv")}


def _letters(t):
    """The plain single letters of a formula: commands, bold and calligraphic letters and upright words removed."""
    t = re.sub(r"\\(?:mathbf|boldsymbol|mathcal|mathbb)\s*(?:\{[^{}]*\}|\\[a-zA-Z]+|[A-Za-z])", " ", t)
    t = re.sub(r"\\(?:mathrm|operatorname|text|textbf|textit|begin|end)\s*\{[^{}]*\}", " ", t)
    t = re.sub(r"\^\{?[HT](?![a-z])\}?", " ", t)
    return re.sub(r"\\[a-zA-Z]+", " ", t)


def shown(key, maths, loose=False):
    """Does any of these formulas show the symbol? loose: also with another index or argument."""
    if key in _SPECIAL:
        return any(re.search(_SPECIAL[key], _norm(m)) for m in maths)
    for q in A.SYM[key][0].split(r",\ "):
        q = re.sub(r"\((?!\\cdot).*\)$", "", _norm(q))
        if loose:
            q = re.sub(r"_(\{[^{}]*\}|\\?\w+)$", "", q)
        if len(q) == 1:
            if any(q in _letters(m) for m in maths):
                return True
        elif any(q in _norm(m) for m in maths):
            return True
    return False


def with_t(keys, texs):
    """The snapshot index gets its own legend row wherever it shows."""
    return [*keys, "st_t"] if shown("st_t", [m for t in texs for m in MATH.findall(t)]) and "st_t" not in keys else keys


def syms_on(keys, texs, fig, plain, where):
    """The rows of `keys` that these lines, this plot and this plain text show, in the legend's order."""
    maths = [m for t in texs + FIGTXT.get(fig, []) for m in MATH.findall(t)]
    out = [k for k in keys if shown(k, maths) or shown(k, maths, loose=True)
           or any(ch in plain and k in ks for ch, ks in _PLAIN.items())
           or (len(A.SYM[k][0]) == 1 and re.search(rf"\b{A.SYM[k][0]}\b", plain))]
    return out


# ================================================================ legend: rows of one size, poured into columns
def _row(cells):
    a, b, c = LEG_CM
    return (rf"\begin{{tabular}}{{@{{}}>{{\raggedright\arraybackslash}}p{{{a}cm}}@{{\hspace{{0.15cm}}}}>{{\raggedright\arraybackslash}}"
            rf"p{{{b}cm}}@{{\hspace{{0.15cm}}}}p{{{c}cm}}@{{}}" + rf"}}{cells}\end{{tabular}}")


def row_png(key):
    sym, mean, unit = A.SYM[key]
    return A.tex_png(_row(rf"${sym}$ & {mean} & {unit}"), LEG_PT)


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
        hs = [A.tex_size(row_png(k))[1] for k in rest]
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
    rows = pour(keys, regions)
    assert rows, f"slide {len(B.prs.slides)} ({CUR['name']}): the legend's {len(keys)} rows do not fit"
    put_legend(sl, rows)


# ================================================================ slides
def new(title, theme=None, sub=None, key=None):
    CUR["c"] += 1
    return IV.new(f"{CUR['no']}.{CUR['c']} {title}", theme or CUR["theme"],
                  sub if sub is not None else f"Chapter {CUR['no']}: {CUR['name']}", part="S", key=key)


def note(sl, s, minutes=0.0):
    if LECTURE:
        MINUTES.append(minutes)
        A.notes(sl, (f"Time: about {minutes:g} min.\n" if minutes else "") + s)


def fig_path(name):
    p = PR.FIGD / f"{name}.png"
    return p if p.exists() else IV.FIGD / f"{name}.png"


def eq_slides(title, lines, items, fig, cap, syms, notes=""):
    """Titled equations on the left, their plot and the legend on the right; as many slides as the content needs."""
    col = B.THEMES[CUR["theme"]][1]
    syms = with_t(syms, [x for _, _, x in lines] + FIGTXT.get(fig, []))
    from PIL import Image
    with Image.open(fig_path(fig)) as im:
        fh = min(RW * im.size[1] / im.size[0], PR.FIG_MAX_H)
    yr = TOP + fh + 0.55
    best = None
    for n in range(1, MAX_PARTS + 1):
        for cuts in _cuts(len(lines), n):
            plan = []
            for a, b in zip(cuts[:-1], cuts[1:]):
                part = lines[a:b]
                bul = items if b == len(lines) else []
                y = TOP + sum(line_h(t, x) for _, t, x in part)
                yb = y + 0.04 + (A.bul_need(LW, bul, BUL_PT) + 0.1 if bul else 0)
                plain = " ".join([cap] + [f"{q} {t}" for q, t in bul] + [t for _, t, _ in part if t])
                keys = syms if n == 1 else syms_on(syms, [x for _, _, x in part], fig, plain, title)
                rows = pour(keys, [(RX, yr, RW, BOTTOM - yr), (LX, yb, LW, BOTTOM - yb)]) if yb <= BOTTOM else None
                if rows is None:
                    break
                plan.append((part, bul, y, keys, rows))
            else:
                size = max(p[2] for p in plan)
                if best is None or size < best[0]:
                    best = (size, plan)
        if best:
            break
    assert best, f"{title}: does not fit {MAX_PARTS} slides"
    plan = best[1]
    lost = set(syms) - {k for p in plan for k in p[3]}
    if lost:
        LOG.append(f"{title}: no slide of the split shows {sorted(lost)}")
    out = []
    for i, (part, bul, y, keys, rows) in enumerate(plan, 1):
        sl = new(title + (f" ({i} of {len(plan)})" if len(plan) > 1 else ""))
        draw_lines(sl, part, TOP, col, title)
        if bul:
            A.bullets(sl, LX, y + 0.04, LW, A.bul_need(LW, bul, BUL_PT) + 0.02, bul, size=BUL_PT)
        w, h = _picture(sl, fig, RX, TOP, RW, PR.FIG_MAX_H)
        A.text(sl, RX, TOP + h + 0.02, RW, 0.42, cap, size=A.CAP_PT, color=A.COL_SUB)
        put_legend(sl, rows)
        SLIDES.append(dict(n=len(B.prs.slides), title=title, lines=part, items=bul, fig=fig, cap=cap, keys=keys))
        note(sl, notes if i == 1 else "Continue with the next equations; the plot is the same.", 1.5 / len(plan))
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


def pseudo_slide(key, P):
    if key == "swin":
        lines = [(t, tex, box) for t, (tex, _, box, _) in zip(TX.SWIN_PSEUDO_TITLES, P["pseudo"], strict=True)]
        syms, extra = P["pseudo_syms"], None
    else:
        q = TX.PSEUDO[key]
        lines, syms, extra = q["lines"], q["syms"], q.get("note")
        tail = f" (chapter {CH['ref']})"
        lines = [(t, tex % tail if tex == TX._REFINE else tex, box) for t, tex, box in lines]
    sl = new("The recipe: pseudocode", sub=f"Chapter {CUR['no']}: {CUR['name']} · above each line: why the step is there")
    col = B.THEMES[CUR["theme"]][1]
    w = 7.6
    hs = [A.tex_size(A.tex_png(tex, PSEUDO_PT))[1] for _, tex, _ in lines]
    free = BOTTOM - TOP - (0.35 if extra else 0) - sum(hs) - 0.25 * len(lines)
    gap = min(0.16, free / len(lines))
    assert gap > 0.03, f"{key}: the pseudocode does not fit ({free:.2f} in left)"
    y = TOP
    for i, ((title, tex, box), h) in enumerate(zip(lines, hs), 1):
        A.text(sl, LX - 0.08, y - 0.05, w, 0.26, f"{i}. {title}", size=12, bold=True, color=col)
        A.text(sl, LX + w - 0.05, y - 0.05, 0.75, 0.26, f"box {box}", size=10, color=A.COL_SUB)
        A.place(sl, A.tex_png(tex, PSEUDO_PT), LX + INDENT, y + 0.25, w - INDENT, what=f"{key} pseudocode")
        y += 0.25 + h + gap
    if extra:
        A.text(sl, LX - 0.08, BOTTOM - 0.32, w, 0.3, extra, size=11, color=A.COL_SUB)
    syms = with_t(syms, [tex for _, tex, _ in lines])
    rows = pour(syms, [(8.9, TOP, 4.1, BOTTOM - TOP)])
    assert rows, f"{key}: the pseudocode's legend does not fit"
    put_legend(sl, rows)
    SLIDES.append(dict(n=len(B.prs.slides), title=f"{key} pseudocode", lines=[(0, t, x) for t, x, _ in lines], items=[], fig=None,
                       cap="", keys=syms))


PSEUDO_PT = 13


def chapter_slides(key, P):
    name, theme = NAME_OF[key]
    CUR.update(no=CH[key], name=name, theme=theme, c=0, expected=P["verdict"]["rows"][0][0] == "Expected")
    n = 0
    sl = PR.paper_slide(CH[key], 1, n, theme, name, P)
    IV.ANCH[f"ch_{key}"] = sl
    note(sl, "\n".join(f"{a} {b}" for a, b in P["paper"] if a.startswith(("Problem", "Idea", "Ours")))
         + f"\nPlot: {P['idea'][1]}", 1)
    sl = PR.flow_slide(CH[key], 2, n, theme, name, P)
    note(sl, "Walk through the boxes from left to right:\n"
         + "\n".join(f"{i}. {b}: {t}." for i, (b, t) in enumerate(P["flow"], 1)), 0.5)
    for k, s in enumerate(P["steps"], 1):
        if LECTURE and k not in TX.LECTURE[key]:
            continue
        lines, notes = lines_of(key, k, s), ""
        items = [("Purpose:", s["purpose"]), ("Without it:", s["without"])] + s["extra"]
        syms = s["syms"]
        if LECTURE:
            show, ask, ans = TX.TALK[(key, k)]
            lines, said = lecture_lines(lines)
            items = items[:1]
            syms = syms_on(syms, [x for _, _, x in lines], s["fig"], s["purpose"] + " " + s["cap"], s["title"])
            notes = (f"Open with the purpose: {s['purpose']}\nWalk through the titles, then point at each equation."
                     + "".join(f"\nAlso say: {t}" for t in said)
                     + f"\nPlot: {show}\nWithout this step: {s['without']}\nAsk the class: {ask}\nAnswer: {ans}")
        eq_slides(s["title"] if LECTURE else f"Step {k}: {s['title']}", lines, items, s["fig"], s["cap"], syms, notes)
    if not LECTURE:
        pseudo_slide(key, P)
        PR.example_slide(CH[key], 0, n, theme, name, P)
    sl = PR.verdict_slide(CH[key], 0, n, theme, name, P)
    note(sl, "Read the left column as the promise and the right column as what we measured.\n"
             "GOSPA: an error score, the angle errors plus a fine for misses. Lower is better.", 0.5)


def lecture_lines(lines):
    """The lecture shows the equations; the remarks between them move to the notes (all lines if few are equations)."""
    eq = [x for x in lines if x[1]]
    if len(eq) < 3:
        return lines, []
    said = [plain(x) for _, t, x in lines if not t]
    return [(i, t, x) for i, (_, t, x) in enumerate(eq, 1)], [s for s in said if s]


def plain(tex):
    """A remark's LaTeX as speakable text; None if it holds more than single symbols."""
    s = re.sub(r"\\textbf\{\d+\.\s*", "", tex, count=1)
    s = re.sub(r"\\textbf\{", "", s)
    names = [(r"\\mathbf b_\{\\mathrm\{rel\}\}", "the position bonus"), (r"\\hat\{\\mathbf R\}", "the covariance"),
             (r"\\mathbf M_\{\\mathrm\{sh\}\}", "the shift mask"), (r"\\sqrt\{d_h\}", "the root of the head width"),
             (r"\\theta", "theta"), (r"\\eta", "eta"), (r"\\mathbf E_n", "the noise subspace"), (r"L_w", "the window length"),
             (r"\^\\circ", "°"), (r"\\,?\\%|\\%", " %"), (r"\{,\}", ",")]
    for a, b in names:
        s = re.sub(a, b, s)
    s = s.replace("$", "").replace("}", "")
    return None if re.search(r"[\\^_{]", s) else s[0].upper() + s[1:]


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
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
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
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    fig.colorbar(_heat(ax, PR.D["x1"].real, r"snapshot $t$", r"antenna $n$", "RdBu_r", sym=True), ax=ax, label=r"real part of $x_{n,t}$")
    PR._save(fig, "st_snap")


def _fig_db():
    m = PR.DD["model"]
    sig = np.mean(np.abs(m["gain"] * m["A"] @ m["S"]) ** 2, axis=1)
    noi = np.mean(np.abs(m["noise"]) ** 2, axis=1)
    n = np.arange(1, len(sig) + 1)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.bar(n - 0.2, 10 * np.log10(sig), 0.38, color=PR.PAL[0], hatch="//", edgecolor=PR.INK, label="signal, both paths")
    ax.bar(n + 0.2, 10 * np.log10(noi), 0.38, color=PR.PAL[1], hatch="xx", edgecolor=PR.INK, label="noise")
    ax.axhline(0, color=PR.INK, lw=0.8)
    ax.set_ylim(-6, 32); ax.set_xlabel(r"antenna $n$"); ax.set_ylabel("power over the snapshots [dB]"); ax.legend(loc="upper left", ncol=2)
    PR._save(fig, "st_db")


def _fig_cov():
    z = PR.DD["model"]["noise"]
    Rn = np.abs(z @ z.conj().T / z.shape[1])
    fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.5))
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
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.plot(q, e / tot, "-o", color=PR.PAL[0], ms=4, lw=1.4, markevery=5, label="error left, share of the total")
    ax.plot([1], [e[20] / tot], "D", color=PR.PAL[1], ms=9, label=r"least squares: $\hat\alpha_t$")
    ax.set_xlabel(r"waveform tried, as a multiple of $\hat\alpha_t$"); ax.set_ylabel("error left"); ax.set_ylim(0, 1.45); ax.legend(loc="upper center")
    PR._save(fig, "st_ls")
    return e[20] / tot


def _fig_lik():
    m, x = PR.D["ml"], PR.D["x1"]
    N, T = x.shape
    v = N * T * np.log(m["res"])
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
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
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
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
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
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
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for i, (est, lab) in enumerate(((g["Lite"]["est"], "finds both"), (g["MUSIC raw"]["est"], "finds one"))):
        ax.plot(est, [1 - i] * len(est), PR.MK[i], color=PR.PAL[i], ms=11, ls="none")
    PR._truth(ax, PR.D["gt2"])
    ax.set_yticks([1, 0]); ax.set_yticklabels(["finds both", "finds one"]); ax.set_ylim(-0.6, 1.9)
    ax.set_xlim(-75, -25); ax.set_xlabel(r"$\theta$ [deg]"); ax.legend(loc="upper center")
    PR._save(fig, "st_score")


# ================================================================ basics: content
def basics():
    D, DD = PR.D, PR.DD
    N, T = D["x1"].shape
    m, q = DD["model"], toy()
    _, rho_hat, _ = _echo()
    with plt.rc_context(PR.RC):
        _fig_task(); _fig_complex(); _fig_snap(); _fig_db(); _fig_cov(); left = _fig_ls(); _fig_lik(); _fig_echo()
        _fig_train(q); _fig_score()
    g = DD["gospa"]
    both, one = g["sets"]["Lite"], g["sets"]["MUSIC raw"]
    eb = np.sqrt(both["D"][both["rows"], both["cols"]])
    eo = float(np.sqrt(one["D"][one["rows"], one["cols"]][0]))
    c = g["c"]
    assert abs(np.hypot(*eb) - both["gospa"]) < 1e-9 and abs(np.sqrt(eo ** 2 + c ** 2 / 2) - one["gospa"]) < 1e-9
    scn1 = f"the one-source scene ({D['snr1']:.1f} dB)"
    scn2 = f"the two-path scene ({D['snr2']:.1f} dB)"
    X = IV.S.MAP_BUDGET_DEG
    return {
        "task": dict(title="The task: where does the wave come from?", fig="st_task",
            cap="A plane wave reaches the line of antennas at an angle.",
            lines=[("Antennas in a line hear the same wave at slightly different times",
                    r"antennas $n=1,\dots,N$; here $N=%d$, a distance $\Delta$ apart" % N),
                   ("The time shift comes from a small path difference, and the angle sets it", r"path difference between neighbours: $\Delta\sin\theta$"),
                   ("Several waves may arrive at once", r"$M$ waves from $\theta_1,\dots,\theta_M$; here $M$ is 1 or 2"),
                   ("A method turns the recording into a list of angles", r"$\mathbf X\ \to\ \hat{\boldsymbol\theta}$")],
            items=[("Purpose:", "the one question that every method in this deck answers."),
                   ("Used in:", "radar, sonar, radio, microphone arrays.")],
            syms=["nel", "N", "Dl", "theta", "M", "X", "thatv"],
            talk=("follow one ray: the green piece is the extra path to the farther antenna.", "What is the extra path straight ahead?",
                  "Zero: all antennas hear the wave at the same moment.")),
        "complex": dict(title="Complex numbers carry size and phase", fig="st_complex",
            cap=f"One snapshot of {scn1}: one arrow per antenna.",
            lines=[("One complex number stores a signal's strength and its phase", r"$\alpha_t=|\alpha_t|\,e^{j\angle\alpha_t}$"),
                   ("Its squared size is the power", r"power $=|\alpha_t|^2$"),
                   ("Hearing the wave earlier turns the number forward; the size stays", r"$\alpha_t\ \to\ \alpha_t\,e^{j\phi(\theta)}$"),
                   ("The opposite turn undoes it", r"$\alpha_t\,e^{j\phi(\theta)}\,e^{-j\phi(\theta)}=\alpha_t$"),
                   ("For a whole array: undo every antenna's phase, then add", r"$\mathbf a(\theta)^H\mathbf x_t=\sum_n\overline{a_n(\theta)}\,x_{n,t}$")],
            items=[("Purpose:", "one number per antenna and moment, ready for matrix algebra."),
                   ("Read the plot:", "similar lengths, different directions: the phases hold the angle.")],
            syms=["pr_a1", "j", "phi", "theta", "a", "an", "xt", "st_xnt", "st_conj", "herm", "nel"]),
        "snap": dict(title="Snapshots: the data matrix", fig="st_snap",
            cap=f"The data of {scn1}: rows are antennas, columns are snapshots.",
            lines=[("At one moment, the antennas give one column of numbers", r"$\mathbf x_t=[x_{1,t}\ \cdots\ x_{N,t}]^T$, $N=%d$ numbers" % N),
                   ("The column is the angle's fingerprint times the signal, plus noise", r"$\mathbf x_t=\mathbf a(\theta)\,\alpha_t+\boldsymbol\varepsilon_t$"),
                   ("Moments side by side make the data matrix", r"$\mathbf X=[\mathbf x_1\ \cdots\ \mathbf x_T]$, size $N\times T=%d\times%d$" % (N, T))],
            items=[("Purpose:", "all that a method gets to see is this small table of numbers."),
                   ("Fingerprint:", "the phases a wave from one angle leaves on the array. Its name is steering vector."),
                   ("Key point:", "the fingerprint stays the same in every column; signal and noise change.")],
            syms=["xt", "st_xnt", "nel", "N", "T", "X", "a", "theta", "pr_a1", "epsv", "transp"],
            talk=("each column is one moment; the colour pattern down a column repeats, up to a turn and a size.",
                  "What stays the same from column to column?", "The fingerprint. Only the signal and the noise change.")),
        "db": dict(title="Decibels and signal-to-noise ratio", fig="st_db",
            cap=f"Signal and noise power at each antenna, {scn2}.",
            lines=[("Decibels turn ratios into sums", r"ratio in dB $=10\log_{10}(\mathrm{ratio})$"),
                   ("Ten times the power is ten decibels", r"$10\times\to10$ dB, $\quad100\times\to20$ dB, $\quad\frac12\times\to-3$ dB"),
                   ("Signal-to-noise ratio: how far the signal stands above the noise", r"$\operatorname{SNR}=10\log_{10}(\mathcal E_1/\eta)$"),
                   ("Our two-path scene, in plain numbers", r"$\operatorname{SNR}=%.0f$ dB: the first path has about $%.0f$ times the noise power" % (
                       D["snr2"], round(10 ** (D["snr2"] / 10), -1)))],
            items=[("Purpose:", "one scale for very large and very small powers; most plots here use it."),
                   ("Below the peak:", "a value of −10 dB means one tenth of the peak's power.")],
            syms=["st_snr", "E12", "etan", "nel"],
            talk=("the gap between the two bars is the signal-to-noise ratio of that antenna.", "What does 30 dB mean as a ratio?",
                  "One thousand times the power.")),
        "cov": dict(title="The covariance: which antennas move together", fig="st_cov",
            cap=f"Sizes of the covariance entries, largest = 1. Left: {scn1}. Right: the other scene's noise.",
            lines=[("Multiply every antenna by every other one, and average over time",
                    r"$\displaystyle\hat{\mathbf R}=\frac1T\sum_{t=1}^{T}\mathbf x_t\mathbf x_t^H$, size $N\times N$"),
                   ("On the diagonal: each antenna's power", r"$\displaystyle\hat R_{nn}=\frac1T\sum_t|x_{n,t}|^2$"),
                   ("Off the diagonal: the phase step between two antennas", r"$\displaystyle\hat R_{nn'}=\frac1T\sum_t x_{n,t}\,\overline{x_{n',t}}$"),
                   ("With endless data: the fingerprint's pattern, plus noise on the diagonal only",
                    r"$\mathbf R=\mathcal E_1\,\mathbf a(\theta)\mathbf a(\theta)^H+\eta\,\mathbf I$")],
            items=[("Purpose:", "the angle's phases survive the average; the noise mostly cancels."),
                   ("With 8 snapshots:", "the noise does not cancel fully: see the right picture.")],
            syms=["R", "xt", "T", "N", "herm", "st_Rnn", "st_xnt", "st_conj", "nel", "Rtrue", "E12", "a", "theta", "etan", "Id"],
            talk=("left: every pair of antennas agrees. Right: noise alone, where the diagonal is strongest.",
                  "Why is the right picture not perfectly diagonal?", "Eight snapshots are too few to average the noise away.")),
        "ls": dict(title="Least squares: the best fit", fig="st_ls",
            cap=f"First snapshot of {scn2}, fitted with the first path only.",
            lines=[("Fix an angle. Which signal fits the snapshot best?", r"minimise $\lVert\mathbf x_t-\mathbf a(\theta)\,\alpha_t\rVert^2$ over $\alpha_t$"),
                   ("At the best fit, no error is left along the fingerprint", r"$\mathbf a(\theta)^H\big(\mathbf x_t-\mathbf a(\theta)\,\hat\alpha_t\big)=0$"),
                   ("Solve this for the signal", r"$\hat\alpha_t=\mathbf a(\theta)^H\mathbf x_t\,/\,\lVert\mathbf a(\theta)\rVert^2$"),
                   ("The snapshot splits into a fitted part and a leftover", r"$\mathbf x_t=\mathbf P_A\mathbf x_t+\mathbf P_A^{\perp}\mathbf x_t$, here $\mathbf A=\mathbf a(\theta)$"),
                   ("The two parts are at right angles, so their powers add up", r"$\lVert\mathbf x_t\rVert^2=\lVert\mathbf P_A\mathbf x_t\rVert^2+\lVert\mathbf P_A^{\perp}\mathbf x_t\rVert^2$")],
            items=[("Purpose:", "most methods here ask which angles leave the smallest leftover."),
                   ("Read the plot:", f"the best fit leaves {100 * left:.0f} % of this snapshot's power: the echo and noise.")],
            syms=["xt", "a", "theta", "pr_a1", "pr_ahat", "PA", "Pp", "A", "st_norm", "herm"]),
        "lik": dict(title="From noise to the likelihood", fig="st_lik",
            cap=f"{PR.UP(scn1)}: the data are least surprising near the true angle.",
            lines=[("Small noise values are common, large ones are rare", r"$\Pr(\varepsilon_{n,t})=\frac{1}{\pi\eta}\,e^{-|\varepsilon_{n,t}|^2/\eta}$"),
                   ("Independent values multiply, so their logarithms add up",
                    r"$-\ln\Pr(\mathbf X\mid\boldsymbol\theta)=NT\ln(\pi\eta)+\frac1\eta\sum_t\lVert\mathbf x_t-\mathbf A\boldsymbol\alpha_t\rVert^2$"),
                   ("Put in the least-squares signals: only the leftover stays",
                    r"$\sum_t\lVert\mathbf P_A^\perp\mathbf x_t\rVert^2=T\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]$"),
                   ("The best noise power is the average leftover", r"$\hat\eta=\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]\,/\,N$"),
                   ("Put both back in: the leftover alone decides",
                    r"$-\ln\Pr(\mathbf X\mid\boldsymbol\theta)=NT\ln\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]+$const.")],
            items=[("Purpose:", "maximum likelihood (ML) picks the angles with the least leftover power.")],
            syms=["st_pr", "st_eps", "pr_lik", "etan", "pic", "N", "T", "xt", "X", "A", "al", "thv", "theta", "Pp", "R", "pr_tr", "st_etah", "st_norm", "tstar"]),
        "echo": dict(title="Echoes: two paths, one signal", fig="st_echo",
            cap=f"Both signals of {scn2}, after turning the echo back.",
            lines=[("An echo is a weaker, turned copy of the first path, plus something new",
                    r"$\alpha_{2,t}=\sqrt{\mathcal E_2/\mathcal E_1}\;\varrho\,e^{j\psi}\,\alpha_{1,t}\,+$ a new part"),
                   ("The correlation says how alike two signals are, from zero to one",
                    r"$\displaystyle\varrho\approx\frac{\big|\sum_t\alpha_{2,t}\,\overline{\alpha_{1,t}}\big|}{\sqrt{\sum_t|\alpha_{1,t}|^2\;\sum_t|\alpha_{2,t}|^2}}$"),
                   ("This scene's echo is almost a copy", r"built with $\varrho=%g$; its %d snapshots give $%.2f$" % (IV.RHO, T, rho_hat)),
                   ("A perfect copy, a coherent path, adds no new direction to the data", r"$\varrho\to1$: two paths look like one")],
            items=[("Purpose:", "echoes are the hard case in this deck; methods differ most there.")],
            syms=["st_amt", "E12", "vrho", "j", "psi", "st_conj"],
            talk=("the two curves move together: that is what a high correlation looks like.", "Where do echoes come from?",
                  "The same wave also arrives by reflection, for example from the ground or a wall.")),
        "train": dict(title="Training a network: follow the slope", fig="st_train",
            cap=f"A real toy run: {TOY['n']} simulated waves, {TOY['snr_db']:.0f} dB, one neuron.",
            lines=[("The network guesses an output from each example's input", r"$\hat o_b=w_1\,\phi_b+w_0$"),
                   ("The loss says how wrong the guesses are", r"$\displaystyle\mathcal L=\frac1{N_b}\sum_b(\hat o_b-\sin\theta_b)^2$"),
                   ("The slope says which way to move each weight", r"$\displaystyle\frac{\partial\mathcal L}{\partial w_1}=\frac2{N_b}\sum_b(\hat o_b-\sin\theta_b)\,\phi_b$"),
                   ("Take a small step downhill, and repeat", r"$w_1\leftarrow w_1-\epsilon_{\mathrm{lr}}\;\partial\mathcal L/\partial w_1$"),
                   ("The trained weight is close to the physics", r"learned $w_1=%.3f$; from the array: $\Lambda/(2\pi\Delta)=%.3f$" % (q["w1"], q["theory"]))],
            items=[("Purpose:", "the networks in this deck learn the same way, with many more weights."),
                   ("Exception:", "DU-MFOCUSS searches its few numbers without slopes.")] if not LECTURE else
                  [("Purpose:", "the networks in this deck learn the same way, with many more weights.")],
            syms=["st_ob", "st_w", "st_phib", "st_b", "st_L", "st_thb", "st_dL", "st_lr", "Lw", "Dl", "pic"],
            talk=("the loss falls while the weight climbs to the value the physics predicts.", "What if the steps are too large?",
                  "The loss jumps around or grows instead of falling.")),
        "score": dict(title="How we score a method", fig="st_score",
            cap=f"Two answers for {scn2}; dashed lines: the truth.",
            lines=[("GOSPA: the angle errors, plus a fine for every missing or extra source",
                    r"$\displaystyle\mathrm{GOSPA}=\Big(\min_{\Pi}\sum_{m}\min\big(|\hat\theta_{\Pi(m)}-\theta^\ast_m|,c_{\mathrm G}\big)^2"
                    r"+\frac{c_{\mathrm G}^2}{2}|M-\hat M|\Big)^{1/2}$"),
                   ("A method that finds both sources pays only for its errors",
                    r"$\sqrt{%.1f^2+%.1f^2}=%.1f^\circ$" % (*eb, both["gospa"])),
                   ("A method that finds one source also pays the fine", r"$\sqrt{%.1f^2+%g^2/2}=%.1f^\circ$, with $c_{\mathrm G}=%g^\circ$" % (eo, c, one["gospa"], c))],
            items=[("Purpose:", "one number per scene that punishes both errors and misses."),
                   ("RMS:", "typical error of the sources that were found, in degrees."),
                   ("MD:", "share of the sources that were missed."),
                   ("MAP score:", f"100 % is perfect; an error of {X:g}° or more counts as zero."),
                   ("Careful:", "a transformer's MAP readout is something else: the most probable angle.")],
            syms=["Pi", "m", "that", "tstar", "cG", "M", "Mhat", "theta"],
            talk=("the top row finds both sources; the bottom row finds one and pays the fine.", "Why not use the average error alone?",
                  "A method could skip the hard source and still look good.")),
    }


def basics_slides():
    CUR.update(no=0, name="The basics", theme="Overview", c=0)
    P = basics()
    for i, k in enumerate(TX.LECTURE_BASICS if LECTURE else P):
        b = P[k]
        notes = ""
        if LECTURE:
            show, ask, ans = b["talk"]
            notes = (f"Open with the purpose: {b['items'][0][1]}\nWalk through the titles, then point at each equation."
                     f"\nPlot: {show}\nAsk the class: {ask}\nAnswer: {ans}")
        lines = [(j, t, x) for j, (t, x) in enumerate(b["lines"], 1)]
        sls = eq_slides(b["title"], lines, b["items"], b["fig"], b["cap"], b["syms"], notes)
        if not i:
            IV.ANCH["basics"] = sls[0]


# ================================================================ front matter and comparison
def front():
    sl = B.prs.slides.add_slide(B.prs.slide_layouts[6])
    A.text(sl, 0.8, 2.0, 11.7, 1.0, "Finding where a wave comes from", size=38, bold=True, color=B.THEMES["Overview"][0])
    A.text(sl, 0.8, 3.1, 11.7, 0.6, "Direction-of-arrival estimation, from a beam scan to transformers", size=20, color=A.COL_SUB)
    A.text(sl, 0.8, 4.0, 11.7, 1.6, ("A one-hour lecture: the basics, five methods, and how they compare." if LECTURE else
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
        ("On each step:", "a title, its equation, a plot from a real run, every symbol explained."),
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
    CUR.update(no=N_CMP, name="Comparison", theme="Results", c=0)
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
        ("Included:", "MUSIC, both MFOCUSS versions, IAA, DU-MFOCUSS and SubspaceNet are shown with their refine.")], size=14)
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
        ("A failed idea teaches too.", "DoA-Swin's spectra hid the close pairs, so its windows saw too little.")], size=17)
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
    PR.init(IV)
    for k, v in BASIC_SYM.items():
        assert k not in A.SYM, k
        A.SYM[k] = v
    for k, mean in STUDENT_MEANING.items():
        A.SYM[k] = (A.SYM[k][0], mean, A.SYM[k][2])
    PR._check_meanings(list(BASIC_SYM))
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


def main():
    S = setup()
    front()
    basics_slides()
    for key in KEYS:
        chapter_slides(key, S[key])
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
        print(f"lecture time: about {sum(MINUTES):.0f} minutes")
    pptx_runs.run_level_fonts(prs)
    prs.save(out)
    print(f"SAVED {out} ({len(prs.slides)} slides)")
    for s in LOG + A.SCALE_LOG:
        print("LAYOUT", s)


if __name__ == "__main__":
    main()
