"""DOA_AI_Presentation.pptx (Task 82, 2026-12-29): the whole DoA system in three blocks, each thing said once.

The user (2026-12-29): "generalize the prompt there so the same concepts of how i want a presentation will have, also will
be here / make the new presentation: DOA_AI_Presentation". The approved design and the user's 13 points: presentation/DESIGN.md.

It reuses the student decks' machinery (build_student_deck as D): its steps, block diagrams, pictures, derivations, one legend
per slide and all its checks. This file adds the order, the slides that compare, and the pictures those need; the text of its
own is in presentation_text.py. Measured inputs that the bench does not hold come from presentation_own.py (own angles of the
two networks), presentation_fit.py (final fits), presentation_times.py (run times) and presentation_filter.py (weak peaks).

Run: python deck/build_presentation_deck.py [out.pptx]      (CPU, a few minutes; writes G:/My Drive/DOA_AI by default)
"""
import json
import re
import sys
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace

OUT_ARG = sys.argv[1] if len(sys.argv) > 1 else None
sys.argv = [sys.argv[0], "self"]
import build_student_deck as D
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from scipy.optimize import linear_sum_assignment
import presentation_text as PT

A, B, C, I, IV, SA, PR, SB, SF, SS, TX, Z = D.A, D.B, D.C, D.I, D.IV, D.SA, D.PR, D.SB, D.SF, D.SS, D.TX, D.Z
E = SA.E
RES = D.IV.REPO / "data/simulations/results"
rd = lambda f: json.loads((RES / f).read_text(encoding="utf-8"))
OUT = Path(OUT_ARG) if OUT_ARG else IV.OUT.with_name("DOA_AI_Presentation.pptx")

TH = dict(front="Code", problem="Code", b1="Background", b2="SubspaceNet", b3="Final", result="DUNCS", app="Code")   # one colour per part
SEC = {k: f"1.{i}" for i, k in enumerate(PT.ORDER, 2)}                       # block 1's methods: sections 1.2 to 1.12
OWN_ROW = {"ml": "ML (beamscan)", "ml2d": "ML-2D (joint)", "mlap": "ML-AP (alt. proj.)", "music": "MUSIC (Hof raw)", "mfocuss": "MFOCUSS (Hof raw)",
           "mft": "MFOCUSS tuned (raw)", "iaa": "IAA (Hof raw)", "du": "DU-MFOCUSS (raw)", "ssn": "SubspaceNet-MUSIC (raw)", "dfm": "DoAFormer (raw)",
           "lite": "DoAFormer-Lite (raw)", "swin": "DoA-Swin (raw)"}
END_ROW = {"ml": "ML (beamscan)", "ml2d": "ML-2D (joint)", "mlap": "ML-AP (alt. proj.)", "music": "MUSIC (classical)", "mfocuss": "MFOCUSS", "mft": "MFOCUSS tuned",
           "iaa": "IAA", "du": "DU-MFOCUSS", "ssn": "SubspaceNet-MUSIC", "dfm": "DoAFormer", "lite": "DoAFormer-Lite"}
KEY_OF = {v: k for k, v in END_ROW.items()}
FIT_OF = {"music": "ml_refine", "mfocuss": "ml_refine", "mft": "ml_refine", "iaa": "ml_refine", "ssn": "two_start", "du": "prior", "dfm": "map_dfm", "lite": "map_lite"}
FIT_NAME = {"ml_refine": "ML refine", "two_start": "ML refine", "prior": "MAP fit", "map_dfm": "MAP fit", "map_lite": "MAP fit"}
STYLE = {k: C.STYLE[v][:2] for k, v in END_ROW.items() if v in C.STYLE} | {"mlap": ("#7F6A93", "P"), "swin": ("#B03A5B", "X")}
SCN = [("single", "One source"), ("reuse15", "Two sources, 15° or more"), ("reuse25", "Two sources, 25° or more"),
       ("multipath15", "Two paths, 15° or more"), ("multipath25", "Two paths, 25° or more")]
SCENS, COLS = [s for s, _ in SCN], [c[0] for c in E.COLUMNS]
GROUP = {"one": SCENS[:1], "pair": SCENS[1:], "re": SCENS[1:3], "mp": SCENS[3:]}
TRAIN_TEST = ("clean → clean", "clean → realistic", "realistic → realistic")
RMS, MD, MAP, GOSPA = 0, 1, 3, 4                                              # slots of a stored cell
TR, NEW = np.load(RES / "eval_150_traces.npz", allow_pickle=True), np.load(RES / "presentation_own.npz", allow_pickle=True)
TIMES = rd("presentation_times.json")
BUSY = " The computer was busy: use the times to compare only." if TIMES["meta"]["load_before_pct"] > 35 else ""
RC = {"font.size": 10, "text.usetex": False, "legend.fontsize": 8.5}
D._CMDS.add("rightarrow")
USED = set()                                                                  # the wording rules that found their text
KEEP, FRAMED = [], []                                                         # every slide (their ids stay unique); the framed equations
# slide title -> which of its steps is the result (else the last; 0: every step is one, so no frame)
FRAME = {"Training a network: follow the slope": 4, "How we score a method": 4, "Three more numbers in our tables": 0, "The cost of searching every pair": 2,
         "A move to the top never lowers the fit": 1, "Eigenvectors: the covariance's own directions": 3, "Reweighting leaves only a few rows": 3, "The solve in our code": 3,
         "Training through MUSIC": 3, "Attention from scratch": 4, "Encoder: attention plus a small network": 2, "Shifted windows connect the neighbours": 4,
         "One extra token carries the covariance": 2, "A tiny network picks λ and p": 3, "derivation ls_best": 0, "derivation ls_best, part 3": 0, **{f"derivation {k}": 3 for k in (
             "grad", "beam_gain", "beam_power", "pair_power", "never_falls", "eig_power", "valid", "soft_peak", "sigma_best", "logit")}}
N = None                                                                      # numbers(), set by main


# ================================================================ stored results
def cell(s, c, row):
    q = f"{s}|{c}|{row}"
    return C.CELLS[q] if q in C.CELLS else NEW[f"cell|{q}"]


def value(s, c, row, slot):
    """One stored number of a cell. The share of missed sources comes from the angles: the cells keep whole percents only."""
    return missed(s, c, row) if slot == MD else cell(s, c, row)[slot]


def mean(row, slot, group):
    return float(np.mean([value(s, c, row, slot) for s in GROUP[group] for c in COLS]))


def trace(s, c, row, what=""):
    """One row's stored output: its angles (what="est"), or its error per source."""
    q = f"{s}__{c.replace('→', '-to-')}__{f'__{what}__' if what else ''}{row}"
    return TR[q] if q in TR.files else NEW[q]


def truth(s, c):
    return TR[f"{s}__{c.replace('→', '-to-')}____az"]


@lru_cache(None)
def hits(s, c, row):
    """Which sources of a cell were found, per scene; must reproduce the stored share of missed ones."""
    er, az = trace(s, c, row), truth(s, c)
    th = np.full(len(er), 10.0) if az.shape[1] == 1 else np.minimum(10.0, 0.5 * np.abs(np.diff(np.sort(az, 1), axis=1))[:, 0])
    ok = np.abs(np.nan_to_num(er, nan=180.0)) <= th[:, None]
    assert abs(100 * (1 - ok.mean()) - cell(s, c, row)[MD]) < 0.51, (s, c, row)
    return ok


missed = lambda s, c, row: 100 * float(1 - hits(s, c, row).mean())
found = lambda s, row: np.concatenate([hits(s, c, row).sum(1) for c in COLS])      # sources found per scene, all training and test sets


def numbers():
    n = SimpleNamespace()
    n.own_ms, n.fit_ms = TIMES["own_ms"], TIMES["fit_ms"]
    n.ap_gain = 10 * round(n.own_ms["ml2d"] / n.own_ms["mlap"] / 10)
    n.all_ms = {k: n.own_ms[k] + n.fit_ms.get(FIT_OF.get(k), 0) for k in END_ROW}
    n.all_ms["ssn"] += n.own_ms["music"]                 # its fit starts from MUSIC's angles too
    for name, group in (("own2", "pair"), ("one", "one"), ("re", "re"), ("mp", "mp")):
        setattr(n, name, {k: mean(r, GOSPA, group) for k, r in OWN_ROW.items()})
    n.md, n.rms = ({k: mean(r, q, "pair") for k, r in OWN_ROW.items()} for q in (MD, RMS))
    n.end = {k: mean(r, GOSPA, "pair") for k, r in END_ROW.items()}
    n.end1 = {k: mean(r, GOSPA, "one") for k, r in END_ROW.items()}
    n.both = {k: sorted(100 * np.mean(found(s, r) == 2) for s in GROUP["mp"]) for k, r in OWN_ROW.items()}
    n.short = {k: 100 * float(np.mean([np.isfinite(trace(s, c, r, "est")).sum(1) < 2 for s in GROUP["pair"] for c in COLS])) for k, r in OWN_ROW.items()}
    n.kb = {"ssn": IV.kb(IV.W_SSN), "dfm": IV.kb(I.DF_PARAMS), "lite": IV.kb(I.N_LEARNED)}
    n.n_mft, n.n_du = 324, I.DU_PARAMS
    n.kb |= {"mft": IV.kb(n.n_mft), "du": IV.kb(n.n_mft + n.n_du)}
    flt = [rd(f"presentation_filter_{s}.json") for s in GROUP["pair"]]
    n.filt = {k: float(np.mean([q[k]["refined"] for q in flt])) for k in ("with", "without")}
    n.filt_own = {k: float(np.mean([q[k]["own"] for q in flt])) for k in ("with", "without")}
    n.scan = {float(k): (v["raw"], v["refined"]) for k, v in rd("mf_pair_lambda_scan_dec07.json")["mean"].items() if k != "MUSIC"}
    n.scan_both, n.scan = n.scan, {k: v[0] for k, v in n.scan.items()}
    val = rd("mf_lp_fit.json")["domains"]["synth"]["val"]
    n.val = {k: float(np.mean([v[s]["gospa"] for s in GROUP["pair"]])) for k, v in val.items()}
    q = rd("mf_lp_fit.json")["domains"]["synth"]["regimes"]["2"]["default"]
    n.fixed = q["lambda"], q["p"]
    n.val["used"] = n.val.pop("Hof rule (bench's Hof raw)")
    runs = rd("task62_train_record.json")["runs"]
    n.loss = {k: runs[f"DoAFormer+MAP dropout {k} synth"]["final_train_loss"] for k in ("0.1", "0")}
    n.sig_const, n.one_beta = IV.la2("sigma_const"), IV.la2("beta_inc")
    n.pilot = {m: float(np.mean([v[m] for q, v in rd("swincaps_pilot_bench.json")["cells"].items() if not q.startswith("single")]))
               for m in ("DoAFormer-Lite", "DoA-Swin", "DoA-Swin-Tok", "DoA-Caps")}
    n.ap_same = A.J("ml_ap_check.json")["same_pct"]
    fits = {k: v for j in "012" for k, v in rd(f"presentation_fit_{j}.json").items()}
    fit = lambda row, group: float(np.mean([fits[f"{s}|{c}|{row}"] for s in GROUP[group] for c in COLS]))
    why = rd("du_prior_why.json")["cells"]
    duf = lambda q, group: float(np.mean([why[f"{s}|{c}"][q] for s in GROUP[group] for c in COLS]))
    n.fit = {k: dict(own=n.own2[k], refine=n.end[k]) for k in ("music", "mfocuss", "mft", "iaa", "ssn")}
    n.fit |= {k: dict(own=n.own2[k], refine=fit(OWN_ROW[k], "pair"), map=n.end[k]) for k in ("dfm", "lite")}
    n.fit["du"] = dict(own=n.own2["du"], refine=duf("ml", "pair"), map=n.end["du"])
    assert abs(duf("prior", "pair") - n.end["du"]) < 0.01 and abs(duf("raw", "pair") - n.own2["du"]) < 0.01 and abs(fit(OWN_ROW["music"], "pair") - n.end["music"]) < 0.01
    assert abs(IV.la2("deployed") - n.end["lite"]) < 0.01 and abs(n.pilot["DoAFormer-Lite"] - n.end["lite"]) < 0.01
    return n


# ================================================================ this deck's words on the student material
_refs = D.refs


def fix(x):
    if isinstance(x, dict):
        return {k: fix(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(fix(v) for v in x)
    if isinstance(x, str):
        for a, b in PT.WORDING:
            if a in x:
                USED.add(a)
                x = x.replace(a, b)
    return x


def patch_words():
    """Before setup: section names, block diagrams that hand over to block 3, plot labels, the words of the bound."""
    D.VARIANT = "presentation"
    D.chapter = lambda key: {"mft": "block 2 of the system", "ref": "block 3 of the system"}.get(key) or f"section {SEC[key]}"
    D.refs = lambda x: fix(_refs(x))
    Z.SAN_MAP += [(a, b) for a, b in PT.PLOT_WORDING]
    for k in IV.TIMING:                                       # one set of times in the whole deck: presentation_times.py
        if k in N.all_ms:
            IV.TIMING[k]["pair"] = N.all_ms[k] / 1e3
    names = SF._names                                         # DU-MFOCUSS's last picture: here its final fit is called the MAP fit
    SF._names = lambda ax, t: names(ax, ["after the MAP fit" if q == "after the refine" and t[0].startswith("from MFOCUSS tuned") else q for q in t])
    fit = "The final fit, block 3 of the system: "
    box = {("music", 5): ("Final fit", fit + "it improves the angles and adds a source that MUSIC missed."),
           ("mfocuss", 5): ("Peaks", "Take the M strongest peaks that are left. The final fit follows: {ref}."),
           ("mft", 4): ("Peaks", "Take the M strongest peaks that are left. The final fit follows: {ref}."),
           ("iaa", 5): ("Peaks", "Keep one angle per group of near peaks. The final fit follows: {ref}."),
           ("du", 5): ("Final fit", fit + "a search close to the network's angles."),
           ("ssn", 5): ("Final fit", fit + "the ML refine from two starts. One of two trained versions skips it."),
           ("dfm", 5): ("Final fit", fit + "the data move the angles to the best place near the guess."),
           ("lite", 3): ("Final fit", fit + "search near the guess for angles that fit data and network."),
           ("swin", 7): ("Final fit", "Take the M likeliest tokens. The data place the angles.")}
    for (k, i), b in box.items():
        SB.BLOCKS[k]["boxes"][i - 1] = b
    SB.BLOCKS["music"]["qa"][2] = ("Who finds the second path?", "the final fit. It removes the first source and looks again.")
    SB.BLOCKS["lite"]["qa"][0] = ("What is different from DoAFormer?", "the size, and a closer look at the doubt.")
    SB.BLOCKS["map"] = dict(boxes=[
        ("First estimate", "Angles from a network. Each has a width σ: how far it may be off."),
        ("Trust in the data", "How alike are the two signals? That sets the trust β: how much the data count."),
        ("Two prices", "One price for a bad fit, one for leaving the first estimate. Add them for every pair."),
        ("Cheapest pair", "Search near the first estimate. The cheapest pair is the final answer.")],
        cap=f"The {SB.TWO}, started from DoAFormer-Lite. Bars: the width σ. Dashed: the truth.",
        qa=[("Why hold on to the first estimate?", "with echoes and noise, the best fit to the data can be far from the truth."),
            ("What does MAP mean?", "maximum a posteriori: the most probable angles, given the data and the first estimate."),
            ("And for one source?", "the same prices, over the whole range of angles.")])
    D._RX["WW"] = [r"[wW]_\{\\mathrm\{(?:inc|coh)\}\}"]              # plots and equations: PT.PLOT_WORDING gives both weights a small w
    SS.MEANING.update({"J": "bend of the leftover at the true angles", "Adot": "slopes of the fingerprints over the angle",
                       "K": "number of layers or passes, at most", "Pab": "powers of the two fitted signals, and their average product", "had": "multiply entry by entry", "CRB": r"smallest possible mean squared error of $\theta_m$"})
    SS.SYM.update({"pr_Dp": (r"\dot{\mathbf A}_{\perp}", "the part of them that no signal can imitate", "1/rad"),
                   "pr_Bd": (r"B_{\min}", "smallest possible error of all sources together", "deg")})
    SA.SYM.update({"ap_x0": (r"\mathbf x^0_t", r"the signal part of snapshot $t$: $\mathbf A\boldsymbol\alpha_t$", "--"),
                   "ap_dx0": (r"\delta\mathbf x^0_t", "how far the guessed signal part is off", "--"),
                   "ap_dth": (r"\delta\theta_m", "how far the guess of source $m$ is off", "rad"),
                   "ap_dal": (r"\delta\boldsymbol\alpha_t", "how far the guessed signals are off", "--"),
                   "ap_adm": (r"\dot{\mathbf a}_m", "slope of the fingerprint of source $m$", "1/rad")})


def bend():
    """The two-path scene without its noise: (true angles [rad], noise power, a function: average surprise added by a guess
    of the angles, with the best signals for that guess, J by the slide's formula)."""
    m = PR.DD["model"]
    x0 = m["gain"] * m["A"] @ m["S"]
    N_, T = x0.shape
    th, eta = np.deg2rad(m["gt"]), float(np.mean(np.abs(m["noise"]) ** 2))
    steer = lambda q: np.stack([SA.E.steer(float(np.rad2deg(v))) for v in q], 1)
    out = lambda A_: np.eye(N_) - A_ @ np.linalg.pinv(A_)
    more = lambda q: float(np.sum(np.abs(out(steer(q)) @ x0) ** 2)) / eta
    A0, h = steer(th), np.deg2rad(0.05)
    dA = np.stack([(steer([v + h]) - steer([v - h]))[:, 0] / (2 * h) for v in th], 1)
    al = np.linalg.pinv(A0) @ x0
    dp = out(A0) @ dA
    return th, eta, more, (2 * T / eta) * np.real((dp.conj().T @ dp) * (al @ al.conj().T / T).T)


def c_info():
    th, _, more, J = bend()
    h, e = np.deg2rad(0.1), np.eye(2)
    num = np.array([[(more(th + h * (e[i] + e[k])) - more(th + h * (e[i] - e[k])) - more(th - h * (e[i] - e[k])) + more(th - h * (e[i] + e[k]))) / (4 * h * h)
                     for k in range(2)] for i in range(2)])
    assert np.allclose(num, J, atol=0.01 * np.abs(J).max()), (num, J)
    d = np.deg2rad(1) ** 2                                    # per squared degree, as in the picture
    show = lambda v: f"{v * d:.3f}".replace("-", "−")
    return [["Entry of J [1/deg²]", "By the formula", "By small shifts"]] + [[f"sources {i + 1} and {k + 1}" if i != k else f"source {i + 1}", show(J[i, k]), show(num[i, k])] for i, k in ((0, 0), (1, 1), (0, 1))]


def patch_steps(basics, steps, steps_of, specs):
    """After the student decks' own checks: block 3's MAP topics, the bound, and recipes that end at the hand-over."""
    G, P = SB.G, SS.P
    by = {f"{k}.{p['id']}": p for k in steps for _, p in steps[k]}
    fit = {**by["lite.map"], "id": "fit", "title": "Add two prices", "purpose": "the first estimate picks the hill, the likelihood places the angle.", "base": None}
    near = {**by["du.near"], "id": "near", "title": "The same idea with one constant width: DU-MFOCUSS"}
    SB.PAGES["map.fit"] = [
        G([1, 2, 3, 7], [("lite_read", f"The network's angles with their width, and the final angles, {SB.TWO}."),
                         ("x_prices_lite", "Moving source 2 only, with β = 1: both prices and their sum.")], {1: "bayes"}, (1, 3), title="Add two prices"),
        G([4, 5, 6, 8, 9], [("x_beta", "β against the likeness of the two signals."),
                            ("lite_idea", f"The total price of every pair near the guess, {SB.TWO}. Dark is expensive.")], {}, (2, 4),
          title="How much do the data count, and where do we look?", purpose="echoes and unrelated signals need a different trust in the data.")]
    SB.PAGES["map.near"] = SB.PAGES["du.near"]
    SB.PAGES["map.near"][0] = {**SB.PAGES["map.near"][0], "blocks": (3, 4)}
    S = SS.S
    bound = P("bound", [
        S("How fast does each fingerprint change with its angle?",
          r"$\dot{\mathbf A}:=\big[\ \partial\mathbf a(\theta_1)/\partial\theta_1\quad\partial\mathbf a(\theta_2)/\partial\theta_2\ \big]$",
          "One column per source. A fast change makes an angle easy to read.", "Adot"),
        S("Keep only the change that no signal can imitate", r"$\dot{\mathbf A}_\perp:=\mathbf P_A^\perp\,\dot{\mathbf A}$",
          "The signals are unknown too. They can hide a change that points along the fingerprints.", "pr_Dp"),
        S("How sharply does the leftover bend at the true angles?",
          r"$\displaystyle\big[\mathbf J\big]_{mm'}:=\frac T\eta\,\frac{\partial^2\,\mathbb E[Q(\boldsymbol\theta)]}{\partial\theta_m\,\partial\theta_{m'}}\ \Rightarrow\ \mathbf J=\frac{2T}{\eta}\,\operatorname{Re}\Big[\big(\dot{\mathbf A}_\perp^H\,\dot{\mathbf A}_\perp\big)\odot\mathbf P^T\Big],\quad\mathbf P:=\tfrac1T\sum_t\boldsymbol\alpha_t\boldsymbol\alpha_t^H$",
          "A sharp bend pins the angles. More snapshots, strong signals and little noise make it sharper.", "J"),
        S("The smallest possible squared error of one angle",
          r"$\displaystyle\mathbb E\big[(\hat\theta_m-\theta^\ast_m)^2\big]\ \ge\ \operatorname{CRB}(\theta_m):=\big[\mathbf J^{-1}\big]_{mm}$",
          "The Cramér–Rao bound, a known theorem. Only a method with a bias can go below it.", "CRB"),
        S("All sources together, in degrees, as in our score", r"$B_{\min}:=\tfrac{180^\circ}{\pi}\sqrt{\operatorname{CRB}(\theta_1)+\operatorname{CRB}(\theta_2)}$",
          "Our score adds the squared errors of the sources. So we compare it with this sum.", "pr_Bd", end=True)],
        title="The lowest possible error", purpose="it tells how much room is left for any better method.")
    SB.PAGES["basics.bound"] = [G([1, 2, 3, 4, 5], [("pr_bound_snr", "Lowest error of one angle; pairs are 20° apart."),
                                                    ("pr_bound_gap", "The same at 18 dB, against the distance of the two sources.")], {3: "info"})]
    SA.DER["info"] = SA.D("Where J comes from", [
        ("A wrong guess leaves its own error on top of the noise",
         r"$\mathbf x^0_t:=\mathbf A\boldsymbol\alpha_t,\qquad\mathbb E\lVert\mathbf x_t-(\mathbf x^0_t+\delta\mathbf x^0_t)\rVert^2=\mathbb E\lVert\boldsymbol\varepsilon_t\rVert^2+\lVert\delta\mathbf x^0_t\rVert^2$",
         "The mixed products of noise and error average to zero. So we only study the error of the guess."),
        ("Small errors: the fingerprints move along their slopes",
         r"$\delta\mathbf x^0_t=\sum_m\dot{\mathbf a}_m\,\alpha_{m,t}\,\delta\theta_m+\mathbf A\,\delta\boldsymbol\alpha_t$",
         "The angles and the signals may both be a little wrong. Products of two small errors are left out."),
        ("The best signals hide all they can",
         r"$\min_{\delta\boldsymbol\alpha_t}\lVert\delta\mathbf x^0_t\rVert^2=\big\lVert\sum_m\mathbf P_A^\perp\dot{\mathbf a}_m\,\alpha_{m,t}\,\delta\theta_m\big\rVert^2$",
         "Least squares again: only the part that points away from the fingerprints is left."),
        ("Multiply out, add the snapshots: so much the leftover grows",
         r"$T\,\mathbb E[Q(\boldsymbol\theta)]-\text{const}=\sum_t\min_{\delta\boldsymbol\alpha_t}\lVert\delta\mathbf x^0_t\rVert^2=T\sum_{m,m'}\operatorname{Re}\big(\big[\dot{\mathbf A}_\perp^H\dot{\mathbf A}_\perp\big]_{mm'}\big[\mathbf P^T\big]_{mm'}\big)\,\delta\theta_m\,\delta\theta_{m'}$",
         "An average product of two signals is an entry of P. The sum is real, so only real parts count."),
        ("Compare with a parabola: read off its bend",
         r"$\displaystyle\frac T\eta\,\mathbb E[Q(\boldsymbol\theta)]-\text{const}=\frac12\sum_{m,m'}\big[\mathbf J\big]_{mm'}\,\delta\theta_m\,\delta\theta_{m'}\ \Rightarrow\ \mathbf J=\frac{2T}{\eta}\,\operatorname{Re}\Big[\big(\dot{\mathbf A}_\perp^H\dot{\mathbf A}_\perp\big)\odot\mathbf P^T\Big]$",
         "Near its lowest point, a smooth curve is half its bend times the squared step. Compare with step 4.")],
        "x_bend", f"Move source 1 of the {SB.TWO} a little: the leftover grows like the parabola of J.", c_info)
    by |= {f"basics.{p['id']}": p for p in basics} | {"basics.bound": bound}
    steps_of |= {"basics.bound": bound["steps"], "map.fit": fit["steps"], "map.near": near["steps"]}
    drop = {"dfm": "map", "lite": "map", "du": "near"}
    steps = {k: [(ch, p) for ch, p in v if p["id"] != drop.get(k)] for k, v in steps.items()}
    learn = [q for q in steps["du"] if q[1]["id"] == "learn"]
    steps["du"] = [q for q in steps["du"] if q[1]["id"] != "learn"]
    steps |= {"map": [("map", fit), ("map", near)], "du_lp": learn}
    i, read = next((i, p) for i, (_, p) in enumerate(steps["swin"]) if p["id"] == "read")      # its price and its search are block 3's
    assert len(read["steps"]) == 4
    steps["swin"][i] = ("swin", {**read, "steps": read["steps"][:2], "extra": [("Then:", "the MAP fit, block 3 of the system, places the angles."), *read["extra"]]})
    SB.PAGES["swin.read"] = [{**SB.PAGES["swin.read"][0], "steps": [1, 2], "more": {}}]
    steps_of["swin.read"] = read["steps"][:2]
    hand = lambda b, title="Hand the angles to the final fit", what=r"\hat{\boldsymbol\theta}": (title, rf"\textbf{{return}} ${what}$ $\ \rightarrow\ $ the final fit (block 3 of the system)", b)
    rec = {k: dict(q, lines=list(q["lines"])) for k, q in TX.PSEUDO.items()}
    for k, b in (("music", "5"), ("mfocuss", "5"), ("mft", "4"), ("iaa", "5")):
        assert rec[k]["lines"][-1][1] == TX._REFINE
        rec[k]["lines"][-1] = hand(b)
    rec["du"]["lines"][4:] = [hand("5", what=r"\hat{\boldsymbol\theta}^{\mathrm{raw}}")]
    rec["ssn"]["lines"][4:] = [hand("5", "Hand over two starts for the final fit: these angles, and plain MUSIC's")]
    rec["ssn"]["note"] = "We trained two versions on different simulated data. One skips the final fit: on its data, it did not help."
    rec["dfm"]["lines"][4:] = [hand("5", "Hand the angles and their widths to the final fit", r"\mu_m,\ \sigma_m")]
    rec["lite"]["lines"][3:] = [hand("3", "Hand the angles and their widths to the final fit", r"\mu_m,\ \sigma_m")]
    assert "likelihood" in TX.SWIN_PSEUDO_TITLES[-1]              # DoA-Swin's recipe lives in the primer's spec
    t, tex, box = hand("7", "Hand the angles and their widths to the final fit", r"\mu_m,\ \sigma_m")
    q = specs["swin"]["pseudo"] = [(*v[:2], v[2].replace("--", "–"), *v[3:]) for v in specs["swin"]["pseudo"]]
    TX.SWIN_PSEUDO_TITLES[-1], q[-1] = t, (tex, q[-1][1], box, q[-1][3])
    rec["map"] = dict(lines=[
        ("Take the first estimate, and how far it may be off", r"$\mu_m,\ \sigma_m\leftarrow$ the angles and widths from block 1; without a width: one constant", "1"),
        ("How alike are the two signals?", r"$\rho\leftarrow|P_{12}|\,/\,\sqrt{P_{11}P_{22}}$, with the signals fitted at $\mu_1,\mu_2$", "2"),
        ("Set the trust in the data by how alike the signals are", r"$\beta\leftarrow\beta_{\mathrm{inc}}^{\,1-\rho}\,\beta_{\mathrm{coh}}^{\,\rho}$; for one source, a value of its own", "2"),
        ("Give every pair near the first estimate its total price",
         r"\textbf{for} all pairs with $|\theta_m-\mu_m|\le W_m$: $\ C(\boldsymbol\theta)\leftarrow\beta\,NT\ln\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]+\sum_m\frac{(\theta_m-\mu_m)^2}{2\sigma_m^2}$", "3"),
        ("Never put both sources on one angle", rf"leave out pairs with $\theta_2-\theta_1<{PR.DD['lite']['min_gap']:g}^\circ$ (DU-MFOCUSS: $\le\delta_{{\min}}$)", "4"),
        ("The cheapest pair is the final answer", r"$\hat{\boldsymbol\theta}\leftarrow\arg\min C(\boldsymbol\theta)$", "4")],
        note="DU-MFOCUSS gives no width: it uses one constant width. It fits the signals at the refined pair, and also tries that pair.")
    TX.PSEUDO.clear(); TX.PSEUDO.update(fix(rec))
    order = [("bound", bound)] + [(f"{k} {p['id']}", p) for k in ("map", "du_lp") for _, p in steps[k]] + [("map recipe", [t for _, t, _ in rec["map"]["lines"]])]
    bad = D.check_steps(order[:1]) + [b for b in D.check_steps(order[1:]) if "never used" not in b]
    assert not bad, "steps:\n" + "\n".join(bad)
    return by, steps


# ================================================================ pictures
def _fig(name, w, h, n=1, **kw):
    fig, ax = plt.subplots(1, n, figsize=(w, h), **kw)
    return fig, ax, IV.FIGD / f"{name}.png"


def _done(fig, p, **kw):
    fig.tight_layout(**kw); fig.savefig(p, dpi=200); plt.close(fig)
    return p


def step_figs():
    """The pictures beside equation steps: they go through the student decks' recorder, so their symbols reach the legends."""
    q, l = rd("crb_pair_curves.json"), PR.DD["lite"]
    lab = {"one source": "one source", "reuse, equal power": "two sources, equal power", "reuse, weaker source at 0.3× power": "the weaker one at 0.3 times the power",
           "multipath, ρ = 0.9": "two paths of one signal"}
    with plt.rc_context(PR.RC):
        fig, ax = SF.ax1()
        for i, (k, t) in enumerate(lab.items()):
            ax.semilogy(q["snr_db"], q["b"][k], color=SF.PAL[i], marker=SF.MK[i], markevery=8, ms=5, lw=1.5, label=t)
        ax.set_xlabel("SNR [dB]"); ax.set_ylabel("lowest error [deg]"); ax.set_ylim(.07, 600); ax.legend(loc="upper right", fontsize=6.5, ncol=2, columnspacing=1, handlelength=1.6)
        PR._save(fig, "pr_bound_snr")
        fig, ax = SF.ax1()
        for i, (k, t) in enumerate(list(lab.items())[1:], 1):
            ax.plot([15, 25, 40], [q["at_sep"][k][s] for s in ("15", "25", "40")], color=SF.PAL[i], marker=SF.MK[i], ms=6, lw=1.5, label=t)
        ax.axhline(q["one_source"], color=SF.PAL[0], ls="--", lw=1.4, label="one source")
        ax.set_xlabel("distance of the two sources [deg]"); ax.set_ylabel("lowest error [deg]"); ax.set_ylim(0, 6.3); ax.legend(loc="upper right", fontsize=7, ncol=2)
        PR._save(fig, "pr_bound_gap")
        th, _, more, J = bend()
        d = np.linspace(-1.5, 1.5, 61)
        fig, ax = SF.ax1()
        ax.plot(d, [more(th + np.deg2rad([v, 0])) for v in d], color=SF.PAL[0], marker=SF.MK[0], markevery=6, ms=5, lw=1.6, label="added leftover / noise power")
        ax.plot(d, J[0, 0] * np.deg2rad(d) ** 2 / 2, color=SF.PAL[1], marker=SF.MK[1], markevery=(3, 6), ms=5, ls="--", lw=1.6, label=r"parabola $\frac{1}{2}[\mathbf J]_{11}(\delta\theta_1)^2$")
        ax.set_ylim(0, 1.5 * ax.get_ylim()[1]); ax.set_xlabel(r"$\delta\theta_1$ [deg]"); ax.set_ylabel("added"); ax.legend(loc="upper center")
        PR._save(fig, "x_bend")
        fig, ax = SF._row(4)
        SF._ms(ax[0], l["mu"], l["sig"])
        r = np.linspace(0, 1, 50)
        ax[1].plot(r, l["beta_inc"] ** (1 - r) * l["beta_coh"] ** r, color=SF.PAL[0], lw=1.8); ax[1].plot(l["rho"], l["beta"], "D", color=SF.INK, ms=8)
        ax[1].set_ylim(0, 1.75); ax[1].set_xlabel(r"likeness $\rho$ of the two signals", fontsize=8); ax[1].set_ylabel(r"$\beta$", fontsize=8)
        p = np.where(l["ok"], l["beta"] * l["fitL"] + l["prior"], np.nan)
        ax[2].imshow((p - np.nanmin(p)).T, origin="lower", aspect="auto", cmap="viridis_r", extent=[l["t1"][0], l["t1"][-1], l["t2"][0], l["t2"][-1]])
        ax[2].plot(*np.sort(l["mu"]), "o", ms=8, mfc="none", mec=SF.PAL[1], mew=2); ax[2].plot(*l["pick"], "s", ms=7, color=SF.PAL[2], mec=SF.INK)
        ax[2].set_xlabel(r"$\theta_1$ [deg]", fontsize=8); ax[2].set_ylabel(r"$\theta_2$ [deg]", fontsize=8)
        SF._ends(ax[3], np.sort(l["est"]))
        SF._names(ax, ["angles and their width", f"this scene: trust {l['beta']:.2f}", "total price (circle: guess, square: best)", "final angles"])
        PR._save(fig, "bd_map")
        fig, ax = SF.ax1(h=2.6)
        w = [I.DF_PARAMS, I.N_LEARNED]
        ax.barh([1, 0], w, color=[SF.PAL[0], SF.PAL[1]], edgecolor=SF.INK, height=.55)
        for y, v in zip((1, 0), w):
            ax.text(v + 9e3, y, f"{v:,}", va="center", fontsize=10)
        ax.set_yticks([1, 0]); ax.set_yticklabels(["DoAFormer", "DoAFormer-Lite"]); ax.set_xlim(0, 6e5); ax.set_ylim(-.6, 1.6); ax.set_xlabel("trained weights")
        PR._save(fig, "pr_size")


def tree_way():
    """Block 2's small tree on the two-path scene: (its questions with the answers, lambda, p, all of its nodes)."""
    from src.methods_pack import hof_doa
    q = json.loads((IV.REPO / "data/weights/mf_lp_tree_synth.json").read_text(encoding="utf-8"))
    x = hof_doa.eig_features(PR.D["x2"]) | {"peakBeamRatio": hof_doa.peak_beam_ratio(PR.D["x2"], PR.DD["du"]["Af"])}
    t, k, path = q["trees"]["2"], 0, []
    while t["feature"][k] >= 0:
        f, th = q["features"][t["feature"][k]], t["threshold"][k]
        yes = x[f] <= th
        path.append((f, th, x[f], yes))
        k = t["left"][k] if yes else t["right"][k]
    return path, t["lam"][k], t["p"][k], t


FEATURE = {"eigRatio_dB": "largest against smallest eigenvalue [dB]", "logCond": "spread of the eigenvalues", "eigEntropy": "evenness of the eigenvalues",
           "secondEigRatio_dB": "first against second eigenvalue [dB]", "topEigDominance": "share of the largest eigenvalue", "noiseFloorCV": "unevenness of the noise floor",
           "peakBeamRatio": "beamscan peak against its mean"}


SHORT = {"eigRatio_dB": "largest/smallest", "logCond": "spread", "eigEntropy": "evenness", "secondEigRatio_dB": "first/second", "topEigDominance": "share",
         "noiseFloorCV": "noise floor", "peakBeamRatio": "beam peak"}


@plt.rc_context(RC)
def fig_tree():
    """The whole small tree for two sources; the branch of the two-path scene is drawn thick."""
    q = json.loads((IV.REPO / "data/weights/mf_lp_tree_synth.json").read_text(encoding="utf-8"))
    path, _, _, t = tree_way()
    fig, ax, f = _fig("pr_tree", 12.4, 2.75)
    xs, leaf, col = {}, [0], B.THEMES[TH["b2"]][0]
    col = "#" + str(col)

    def lay(k):                                                # ends side by side, a question above the middle of its two branches
        if t["feature"][k] < 0:
            xs[k] = leaf[0]; leaf[0] += 1
        else:
            lay(t["left"][k]); lay(t["right"][k])
            xs[k] = (xs[t["left"][k]] + xs[t["right"][k]]) / 2
    lay(0)
    ours, k = [0], 0
    for _, _, _, yes in path:
        k = t["left"][k] if yes else t["right"][k]
        ours.append(k)

    def draw(k, d):
        on = k in ours
        kw = dict(ha="center", va="center", fontsize=8.5, color="white" if on else "#1C2129", bbox=dict(boxstyle="round,pad=.3", fc=col if on else "white", ec=col if on else "#9AA3AF", lw=1.2))
        if t["feature"][k] < 0:
            ax.text(xs[k], -d, f"λ {t['lam'][k]:g}\np {t['p'][k]:g}", **kw)
            return
        for j, w in ((t["left"][k], "yes"), (t["right"][k], "no")):
            here = on and j in ours
            ax.plot([xs[k], xs[j]], [-d, -d - 1], color=col if here else "#9AA3AF", lw=3 if here else 1, zorder=0)
            ax.text((xs[k] + xs[j]) / 2, -d - .5, w, fontsize=8, ha="center", va="center", color=col if here else "#5B6370", bbox=dict(fc="white", ec="none", pad=.6))
            draw(j, d + 1)
        ax.text(xs[k], -d, f"{SHORT[q['features'][t['feature'][k]]]} ≤ {t['threshold'][k]:.3g}", **kw)
    draw(0, 0)
    ax.set_xlim(-.6, leaf[0] - .4); ax.set_ylim(-4.5, .4); ax.axis("off")
    return _done(fig, f)


@plt.rc_context(RC)
def fig_ways():
    """Lambda and p over MFOCUSS's layers for the four ways of block 2, on the two-path scene."""
    u, (_, lt, pt, _) = PR.DD["du"], tree_way()
    k = np.arange(1, len(u["lam"]) + 1)
    ways = [("one fixed pair", [3e-4] * len(k), [.01] * len(k), "#5B6370", "o"), ("small tree", [lt] * len(k), [pt] * len(k), "#00a37a", "^"),
            ("small network", u["lam0"], u["p0"], "#257de0", "s"), ("learned per layer", u["lam"], u["p"], "#f47230", "D")]
    fig, ax, f = _fig("pr_ways", 11.6, 2.7, 2)
    for i, (t, a, b, col, m) in enumerate(ways):
        for x, v in zip(ax, (a, b)):
            x.semilogy(k, v, color=col, marker=m, markevery=(3 * i, 12), ms=6, lw=1.5, label=t)
    for x, t in zip(ax, ("price λ", "exponent p")):
        x.set_xlabel("layer of MFOCUSS"); x.set_ylabel(t); x.grid(alpha=.3)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    return _done(fig, f, rect=(0, 0, 1, .92))


@plt.rc_context(RC)
def fig_scan():
    lam = sorted(N.scan_both)
    fig, ax, f = _fig("pr_scan", 6.0, 3.6)
    for i, (t, col, m) in enumerate((("MFOCUSS's own angles", "#f47230", "s"), ("after the final fit", "#1E8449", "o"))):
        ax.semilogx(lam, [N.scan_both[v][i] for v in lam], color=col, marker=m, ms=8, lw=1.6, label=t)
    ax.axvline(3e-4, color="#5B6370", ls="--", lw=1.2, label="our choice")
    ax.set_xlabel("price λ, the same for all pairs"); ax.set_ylabel("two-source GOSPA [deg]"); ax.set_ylim(3, 9.4); ax.grid(alpha=.3); ax.legend(loc="upper center", ncol=3, fontsize=8.5)
    return _done(fig, f)


@plt.rc_context(RC)
def fig_scatter(key):
    row = OWN_ROW[key]
    fig, ax, f = _fig(f"pr_scatter_{key}", 4.7, 4.1)
    ax.plot([-75, 75], [-75, 75], color="#888888", lw=1)
    for s, lab, col, m in (("single", "one source", "#257de0", "o"), ("reuse15", "two sources", "#f47230", "s"), ("multipath15", "two paths", "#00875a", "^")):
        X, Y = [], []
        for e, t in zip(trace(s, COLS[0], row, "est")[:150], truth(s, COLS[0])[:150]):
            e = e[np.isfinite(e)]
            if len(e):
                i, j = linear_sum_assignment(np.abs(t[:, None] - e[None]))
                X += list(t[i]); Y += list(e[j])
        ax.plot(X, Y, m, color=col, ms=5, mfc="none" if m != "o" else col, mew=1.1, ls="none", label=lab, alpha=.8)
    ax.set_xlim(-72, 72); ax.set_ylim(-72, 72); ax.set_aspect("equal"); ax.grid(alpha=.3)
    ax.set_xlabel("true angle [deg]"); ax.set_ylabel(f"{PT.NAMES[key]}'s angle [deg]"); ax.legend(loc="upper left")
    return _done(fig, f)


@plt.rc_context(RC)
def fig_found(key):
    M = np.array([[100 * np.mean(found(s, OWN_ROW[key]) == k) for k in (2, 1, 0)] for s in GROUP["pair"]])
    fig, ax, f = _fig(f"pr_found_{key}", 6.3, 2.15)
    ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(3), ["both found", "one found", "none found"]); ax.set_yticks(range(4), [t.replace(" or more", "+") for _, t in SCN[1:]]); ax.xaxis.tick_top()
    for i in range(4):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:.0f} %", ha="center", va="center", color="white" if M[i, j] > 55 else "#1C2129", fontsize=11)
    return _done(fig, f), M


@plt.rc_context(RC)
def fig_map():
    """The three blocks on one real two-path scene: MUSIC's spectrum, MFOCUSS with two settings, the final fit."""
    from scipy.signal import find_peaks
    x, gt = PR.D["x2"], np.sort(PR.D["gt2"])
    H = E.HOF["music"]; raw = H.music(x, 2); fm = np.asarray(H.last_grid), np.asarray(H.last_spectrum)
    Fx, U = E.mfocuss_hof(), E.mfocuss_tuned("synth")
    Fx.mfocuss(x, 2); f1 = np.asarray(Fx.last_grid), np.asarray(Fx.last_spectrum)
    U.mfocuss(x, 2); f2 = np.asarray(U.last_grid), np.asarray(U.last_spectrum)
    fit = E.ml_refine_count(x, raw, 2)
    fig, ax, f = _fig("pr_map", 10.4, 2.25, 3)
    ax[0].plot(fm[0], fm[1] - fm[1].max(), color="#257de0", marker="o", markevery=90, ms=4); ax[0].set_ylim(-14, 1.5)
    for q in raw:
        ax[0].plot([q], [np.interp(q, *fm) - fm[1].max()], "v", color="#C0392B", ms=9)
    for (gr, sp), col, m, lab, dx in ((f1, "#f47230", "s", "one fixed setting", -.25), (f2, "#7A3FB5", "*", "setting fitted to the scene", .25)):
        y = np.nan_to_num(sp - np.nanmax(sp), nan=-300.0, neginf=-300.0)
        k = [i for i in find_peaks(np.r_[-400, y, -400])[0] - 1 if y[i] > -60]
        ax[1].vlines(gr[k] + dx, -60, y[k], color=col, lw=1.6); ax[1].plot(gr[k] + dx, y[k], m, color=col, ms=8 if m == "*" else 6, label=lab)
    ax[1].set_ylim(-60, 25); ax[1].legend(fontsize=7.5, loc="upper right")
    for q in gt:
        ax[2].axvline(q, ls="--", color="#444444", lw=1)
    ax[2].plot(raw, [2.2] * len(raw), "v", color="#C0392B", ms=10, ls="none", label="first estimate"); ax[2].plot(fit, [.8] * len(fit), "o", color="#1E8449", ms=10, ls="none", label="after the fit")
    ax[2].set_ylim(0, 4); ax[2].set_yticks([]); ax[2].legend(fontsize=7.5, loc="upper right")
    for a in ax:
        a.set_xlabel("angle [deg]"); a.grid(alpha=.3); a.set_xlim(-85, 85)
    for a in ax[:2]:
        a.set_ylabel("[dB]")
        for q in gt:
            a.axvline(q, ls="--", color="#444444", lw=1)
    ax[2].set_xlim(-78, -18); ax[1].set_xlim(-78, -18)
    assert len(raw) == 1 and len(fit) == 2, "the captions of the map's picture no longer fit"
    return _done(fig, f, w_pad=2.2)


def less(a, b):
    """a - b of the numbers as the slides show them."""
    return f"{round(a, 2) - round(b, 2):.2f}"


@plt.rc_context(RC)
def dumbbell(name, rows, xlabel, labels, w=6.2, h=3.4, log=False, lines=(), ticks=None):
    """rows: (key, label, values); the values of one row are joined; labels: per value (text, marker, filled)."""
    fig, ax, f = _fig(name, w, h)
    for y, (k, _, v) in enumerate(rows[::-1]):
        col = STYLE[k][0]
        v_ = [q for q in v if q is not None]
        ax.plot([min(v_), max(v_)], [y, y], color=col, lw=1.1)
        for q, (_, m, full) in zip(v, labels):
            if q is not None:
                ax.plot(q, y, m, ms=9, color=col, mfc=col if full else "white", mew=1.6, ls="none")
    for x, t, ls in lines:
        ax.axvline(x, color="#5B6370", ls=ls, lw=1.3)
    if log:
        ax.set_xscale("log"); ax.set_xticks(ticks, [f"{t:g}" for t in ticks]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks(range(len(rows)), [t for _, t, _ in rows[::-1]]); ax.set_ylim(-.6, len(rows) - .4); ax.set_xlabel(xlabel); ax.grid(axis="x", alpha=.3, which="both")
    hs = [Line2D([], [], marker=m, ls="none", mfc="#1C2129" if full else "white", mec="#1C2129", mew=1.6, ms=8, label=t) for t, m, full in labels]
    hs += [Line2D([], [], color="#5B6370", ls=ls, label=t) for _, t, ls in lines]
    fig.legend(handles=hs, loc="lower center", ncol=min(3, len(hs)) if len(hs) != 4 else 2, frameon=False)
    return _done(fig, f, rect=(0, .07 * -(-len(hs) // (3 if len(hs) != 4 else 2)), 1, 1))


def by_method(ax, keys, x, y, ms=9):
    for k in keys:
        col, m = STYLE[k]
        ax.plot(x[k], y[k], marker=m, color=col, mec=col, ms=ms, mew=1.6, ls="none", label=PT.NAMES[k])


@plt.rc_context(RC)
def fig_cost():
    keys = sorted(END_ROW, key=N.end.get)
    fig, ax, f = _fig("pr_cost", 11.8, 4.0, 2)
    by_method(ax[0], keys, N.all_ms, N.end)
    front, best = [], 1e9
    for k in sorted(keys, key=N.all_ms.get):
        if N.end[k] < best:
            front.append(k); best = N.end[k]
    ax[0].plot([N.all_ms[k] for k in front], [N.end[k] for k in front], color="#999999", ls="--", lw=1, zorder=0)
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("time per scene [ms], first estimate plus final fit")
    ax[0].set_yticks([3, 4, 5, 6, 8, 12], ["3", "4", "5", "6", "8", "12"]); ax[0].yaxis.set_minor_formatter(plt.NullFormatter())
    ln = [k for k in keys if k in N.kb]
    by_method(ax[1], ln, N.kb, N.end)
    ax[1].set_xscale("log"); ax[1].set_xlabel("memory for trained weights [kB]"); ax[1].set_ylim(2.8, 4.7)
    for a in ax:
        a.set_ylabel("two-source GOSPA [deg]"); a.grid(alpha=.3, which="both")
    h, t = ax[0].get_legend_handles_labels()
    fig.legend(h, t, loc="lower center", ncol=6, frameon=False)
    return _done(fig, f, rect=(0, .13, 1, 1)), front


@plt.rc_context(RC)
def fig_snr():
    cols = (COLS[0], COLS[2])
    tab = {c: IV.snr_bins(c) for c in cols}
    fig, ax, f = _fig("pr_snr", 8.0, 4.6, 2, sharey=True)
    for a, c, t in zip(ax, cols, ("clean scenes", "realistic scenes")):
        e, q = tab[c]
        x = np.arange(len(e) - 1)
        for row in IV.SNR_ROWS:
            col, m = STYLE[KEY_OF[row]]
            a.plot(x, q[row], marker=m, color=col, ms=7, lw=1.2, label=PT.NAMES[KEY_OF[row]])
        a.plot(x, q["CRLB"], marker="x", color="#1C2129", ls="--", lw=1.3, ms=7, label="reference (Cramér–Rao)")
        a.set_xticks(x, [f"{u:g}–{v:g}" for u, v in zip(e[:-1], e[1:])]); a.set_xlabel("SNR [dB]"); a.set_title(t); a.set_yscale("log"); a.grid(alpha=.3, which="both")
    ax[0].set_ylabel("two-source GOSPA [deg]"); ax[0].set_yticks([.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    h, t = ax[0].get_legend_handles_labels()
    fig.legend(h, t, ncol=4, loc="lower center", frameon=False)
    return _done(fig, f, rect=(0, .11, 1, 1)), tab


@plt.rc_context(RC)
def fig_angles(name, rows, gt, w=6.4, h=4.0, pad=12):
    """Estimated angles of several methods on one axis; rows: (label, angles, marker, colour)."""
    fig, ax, f = _fig(name, w, h)
    for t in gt:
        ax.axvline(t, color="#1C2129", ls="--", lw=1.2)
    for y, (_, est, m, col) in enumerate(rows):
        ax.plot(est, [y] * len(est), ls="none", marker=m, ms=9, color=col, mew=1.6)
    v = np.concatenate([r[1] for r in rows] + [gt])
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.set_ylim(len(rows) - .5, -.5); ax.set_xlim(max(-88, v.min() - pad), min(88, v.max() + pad))
    ax.set_xlabel("angle [deg]; dashed: the true angles"); ax.grid(axis="x", alpha=.3)
    return _done(fig, f)


# ================================================================ slides
_btn, _new, _draw, _place = D.button, D.new, D.draw_lines, A.place


def button(sl, x, y, w, h, text, key=None, **k):
    return _btn(sl, x, y, w, h, *(("◀ Map", "map") if key == "agenda" else (text, key)), **k)


def new(*a, **k):
    sl = _new(*a, **k)
    KEEP.append(sl)
    return sl


def boxed(sl, steps, y, yb, what, more=None, at=1):
    """The steps as in the student decks, with a frame around the slide's result."""
    spots = []

    def rec(s, png, x, y0, *a, **k):
        r = _place(s, png, x, y0, *a, **k)
        spots.append((x, y0, *r))
        return r
    A.place = rec
    out = _draw(sl, steps, y, yb, what, more, at)
    A.place = _place
    i = FRAME.get(what, len(steps)) - 1
    if i < 0:                                                  # every step is a result of its own
        return out
    FRAMED.append((len(B.prs.slides), what, steps[i]["title"], len(steps)))
    x, y0, w, h = spots[i]
    fr = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x - 0.09), Inches(y0 - 0.03), Inches(w + 0.18), Inches(h + 0.02))
    fr.name = "Result"; fr.fill.background(); fr.line.color.rgb = D.RGBColor(0xC0, 0x39, 0x2B); fr.line.width = Pt(2.25); fr.shadow.inherit = False
    return out


def title_slide(name, key, theme):
    """A slide with nothing but the name of the block or the method."""
    sl = B.prs.slides.add_slide(B.prs.slide_layouts[6])
    KEEP.append(sl)
    bg = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(B.SLIDE_W), Inches(B.SLIDE_H))
    bg.name = "Title slide"; bg.fill.solid(); bg.fill.fore_color.rgb = B.THEMES[theme][0]; bg.line.fill.background(); bg.shadow.inherit = False
    tf = bg.text_frame
    tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text, r.font.size, r.font.bold, r.font.color.rgb = name, Pt(60), True, D.WHITE
    IV.ANCH[key] = sl
    IV.PART_OF.append((len(B.prs.slides), "S"))
    return sl


def pic(sl, p, x, y, w):
    with Image.open(p) as im:
        h = w * im.size[1] / im.size[0]
    sl.shapes.add_picture(str(p), Inches(x), Inches(y), Inches(w), Inches(h))
    return h


def heat(sl, x, y, w, rows, ws, cols, size=12, row_h=None):
    return IV.heat_table(sl, x, y, w, rows, ws, cols, size=size, head_fill=B.THEMES[D.CUR["theme"]][0], row_h=row_h)


def plain_table(sl, x, y, w, rows, ws, size=13):
    """A text table; returns the y below it."""
    C.table(sl, x, y, w, rows, ws, size=size, head_fill=B.THEMES[D.CUR["theme"]][0])
    return y + D.table_h(rows, ws, size)


def part(no, name, theme, key):
    D.CUR.update(no=no, name=name, theme=TH[theme], c=0, key=key, skip=False)


def example_slide(key, P):
    """The scene's own numbers, and why the block is built this way."""
    ex, rem = P["example"], P["verdict"]["remember"]
    why = [["Our choice", "Why"]] + [list(q) for q in PT.reasons(N)[key]]
    sl = new("Worked example, and why we built it this way")
    keys = D.rows_of(list(dict.fromkeys([*(ex.get("syms") or []), *D.keys_of([], (), f"{D.words(ex['notes'])} {D.words(rem)} {D.words([tuple(q) for q in why])}", "example")])))
    yl = D.legend(sl, keys, what="example")
    n, pt = len(ex["rows"][0]), 12
    w1, w2 = [D.LW / n] * n if n != 3 else [2.9, 2.6, 2.5], [2.9, 5.1]
    col = B.THEMES[D.CUR["theme"]][1]
    h1 = max(D.table_h(ex["rows"], w1, pt), D.bul_h(ex["notes"], D.RW, PR.BUL)) + 0.35
    h2 = max(D.table_h(why, w2, pt), D.bul_h(rem, D.RW, PR.BUL)) + 0.35
    gap = min(0.35, (yl - D.TOP - h1 - h2) / 2)
    if gap < 0.05:
        D.NOFIT.append(f"slide {len(B.prs.slides)}: the example and the reasons are {0.1 - 2 * gap:.2f} in too tall")
    y2 = D.TOP + h1 + max(gap, 0.05)
    for y, t1, t2, rows, ws, bul in ((D.TOP, "The scene's own numbers", "Read it", ex["rows"], w1, ex["notes"]), (y2, "Why this way?", "Remember", why, w2, rem)):
        A.text(sl, D.LX - 0.08, y - 0.05, D.LW, 0.3, t1, size=D.TITLE_PT, bold=True, color=col)
        A.text(sl, D.RX - 0.08, y - 0.05, D.RW, 0.3, t2, size=D.TITLE_PT, bold=True, color=col)
        C.table(sl, D.LX, y + 0.3, D.LW, rows, ws, size=pt, head_fill=B.THEMES[D.CUR["theme"]][0])
        A.bullets(sl, D.RX, y + 0.25, D.RW, D.bul_h(bul, D.RW, PR.BUL) + 0.1, bul, size=PR.BUL)


def perf_slide(key):
    """The method's one performance slide: scores per kind of scene, sources found, true against estimated angles, conclusions."""
    row = OWN_ROW[key]
    sl = new(f"Performance: what {PT.NAMES[key]} finds on its own", key=f"perf_{key}")
    g = lambda ss, q: float(np.mean([value(s, c, row, q) for s in ss for c in COLS]))
    rows = [["Test scenes", "GOSPA °", "MAP score %", "RMS °", "Missed %"]]
    rows += [[t, *(f"{g(ss, q):.{d}f}" for q, d in ((GOSPA, 2), (MAP, 0), (RMS, 2), (MD, 0)))] for t, ss in [(t, [s]) for s, t in SCN] + [("All with two sources", GROUP["pair"])]]
    heat(sl, 0.4, 1.2, 7.7, rows, [3.0, 1.1, 1.4, 1.0, 1.2], [(1, True, 2), (2, False, 0), (3, True, 2), (4, True, 0)], size=13)
    p, _ = fig_found(key)
    A.text(sl, 0.32, 3.45, 7.7, 0.32, "How many of the two sources did it find?", size=15, bold=True, color=B.THEMES[D.CUR["theme"]][0])
    h = pic(sl, p, 0.6, 3.77, 6.4)
    A.bullets(sl, 0.35, 3.8 + h, 7.9, 7.4 - 3.8 - h, PT.verdict(N)[key], size=13.5)
    h2 = pic(sl, fig_scatter(key), 8.35, 1.2, 4.75)
    D.para(sl, 8.4, 1.22 + h2, 4.7, 0.5, "150 clean scenes of each kind. A perfect angle lies on the gray line.", 12, A.COL_SUB)
    A.bullets(sl, 8.35, 5.95, 4.75, 1.3, [("Read:", PT.LEGEND_HINT), ("RMS", "counts only the sources it found.")], size=12.5)


def method(key, no, S, steps, theme="b1", keep=None):
    """One pass per method: name, idea, block diagram, the steps, recipe, example with reasons, performance."""
    name = keep or PT.NAMES[key]
    part(no, name, theme, key)
    title_slide(name, f"m_{key}", TH[theme])
    D.idea_slide(S[key])
    D.flow_slide(key)
    for ch, p in steps[key]:
        D.topic_slides(ch, p, S.get(ch))
    D.pseudo_slide(key, S[key])
    example_slide(key, S[key])


# ---------------------------------------------------------------- front, problem, map
def front():
    sl = B.prs.slides.add_slide(B.prs.slide_layouts[6])
    KEEP.append(sl)
    A.text(sl, 0.8, 2.2, 11.7, 1.0, "DOA AI: finding where a wave comes from", size=40, bold=True, color=B.THEMES[TH["b1"]][0])
    A.text(sl, 0.8, 3.35, 11.7, 0.6, "Five antennas, eight snapshots, one or two sources", size=22, color=A.COL_SUB)
    A.text(sl, 0.8, 4.2, 11.7, 0.6, "The system in three blocks: first estimate, settings, final fit", size=18, color=A.COL_SUB)
    part("", "Contents", "front", "basics")
    sl = new("Click a line to open it", no="", key="toc")
    cols = [[("h", "The problem", "problem"), ("", "The task", "0.1"), ("", "Why it is hard", "hard"), ("", "Which angles fit best?", "0.8"), ("", "The lowest possible error", "bound"),
             ("", "How we score", "score"), ("", "How we tested", "tests"), ("h", "The system map", "map")],
            [("h", "1  First estimate", "b1"), ("", "All methods on one page", "b1_hub")] + [("", PT.NAMES[k], f"m_{k}") for k in PT.ORDER]
            + [("", "The scores", "b1_scores"), ("", "Accuracy, cost and effort", "b1_trade")],
            [("h", "2  The settings λ and p", "b2"), ("", "One fixed pair", "w_fixed"), ("", "A small tree", "w_tree"), ("", "A small network", "m_mft"), ("", "Learned per layer", "w_layer"),
             ("", "Which way is best?", "b2_scores"), ("h", "3  Final fit", "b3"), ("", "The ML refine", "m_ref"), ("", "The MAP fit", "m_map"), ("", "Which fit is best?", "b3_scores"),
             ("h", "Results and choice", "result"), ("", "The final ranking", "ranking"), ("", "Why DoAFormer-Lite", "choice"), ("h", "Appendix", "app")]]
    th = {"problem": "problem", "map": "front", "result": "result", "app": "app"}
    for j, col in enumerate(cols):
        now, y = "front", 1.2
        for kind, text, key in col:
            now = th.get(key, key if key in ("b1", "b2", "b3") else now)
            head = kind == "h"
            y += 0.1 * (head and y > 1.3)
            button(sl, 0.45 + 4.2 * j + (0 if head else 0.3), y, 3.95 if head else 3.65, 0.36 if head else 0.32, text, key, col=B.THEMES[TH[now]][0], on=head, pt=14 if head else 12)
            y += 0.41 if head else 0.37
    d = PR.D
    sl = new("Two scenes come back on every slide", no="", name="How to read the slides", key="read")
    A.bullets(sl, 0.5, 1.25, 6.1, 5.9, [
        ("One source:", f"at {PR.degs(d['gt1'])}, {d['snr1']:.0f} dB."),
        ("Two paths:", f"at {PR.degs(d['gt2'])}, {d['snr2']:.0f} dB. The second path is an echo of the first."),
        ("On each step:", "a title, an equation that defines something new, then the same in plain words."),
        ("Red frame:", "the result of the slide."),
        ("Derivation ▸", "opens the full algebra. Its Back button returns to your slide.")], size=17)
    A.bullets(sl, 6.9, 1.25, 6.0, 5.9, [
        ("Numbered boxes:", "the block diagram of the method. A click opens the slide of that box."),
        ("◀ Map", "returns to the system map."),
        ("Legend:", "one box at the bottom, with this slide's symbols only."),
        ("Symbols ▸", "opens the list of the common ones, such as θ and N."),
        ("Own output:", "a method's angles before the final fit. Block 1 scores these, block 3 the fitted ones.")], size=17)


def hard_slide():
    p, w3 = IV.fig_beam()
    IV.W3 = w3
    sl = new("Why it is hard", key="hard")
    A.bullets(sl, 0.4, 1.25, 5.7, 5.6, [(a, b.format(w3=w3)) for a, b in PT.HARD_WHY], size=16)
    h = pic(sl, p, 6.3, 1.25, 6.7)
    D.para(sl, 6.4, 1.3 + h, 6.5, 0.8, f"Our array's beam, aimed straight ahead. The two sources {IV.GAP_LO:g}° apart both sit on its top. At {IV.SEP_HI:g}° the beam still hears them.", 13, A.COL_SUB)


def tests_slide():
    from doa_scenes import DATASIM_NREFL, DATASIM_POWER_BUDGET
    sl = new("How we tested", key="tests")
    rows = [["What", "Values"],
            ["Array and data", f"{IV.N_EL} antennas, {IV.T_SN} snapshots per scene"],
            ["Kinds of scenes", "one source; two sources, or two paths of one signal, at least 15° or 25° apart"],
            ["Distance of two sources", f"up to {IV.SEP_HI:g}°"],
            ["SNR", f"{IV.SNR_LO:g} to {IV.SNR_HI:g} dB: one source's signal power over the noise power, at one antenna"],
            ["Two paths", f"their signals are alike to {IV.RHO:g}, where 1 means a perfect copy"],
            ["Clean scenes", "simulated exactly as our equations say"],
            ["Realistic scenes", f"plus {DATASIM_NREFL[0]} to {DATASIM_NREFL[1]} weak reflections per source, at most {100 * DATASIM_POWER_BUDGET:.0f} % of its power"]]
    y = plain_table(sl, 0.4, 1.2, 12.5, rows, [3.0, 9.5], 14)
    A.bullets(sl, 0.35, y + 0.15, 12.5, 7.3 - y, [
        ("Training → test:", "three pairs: clean → clean, clean → realistic, realistic → realistic."),
        ("Together:", f"5 kinds of scenes × 3 pairs = 15 test settings, {IV.NSC} scenes each. The same scenes for every method."),
        ("Averages:", "'two sources' means the average over the 12 settings with two sources."),
        ("Fair:", "every setting was chosen on other scenes than these. The known methods were checked against their reference code."),
        ("Given:", "the number of sources. A real system must estimate it first.")], size=14.5)


def problem(by, S):
    title_slide("The problem", "problem", TH["problem"])
    part(0, "The problem", "problem", "basics")
    for q in ("task", "phase", "snap", "cov"):
        D.topic_slides("basics", by[f"basics.{q}"], None)
    hard_slide()
    for q in ("echo", "ls", "lik"):
        D.topic_slides("basics", by[f"basics.{q}"], None)
    assert D.CUR["at"] == "0.9", "the slides say 'see slide 0.9' for the likelihood"
    IV.ANCH["bound"] = D.topic_slides("basics", by["basics.bound"], None)[0]
    D.topic_slides("basics", by["basics.train"], None)
    IV.ANCH["score"] = D.topic_slides("basics", by["basics.score"], None)[0]
    tests_slide()


def map_slide():
    part("", "The system map", "front", "basics")
    sl = new("From one short recording to the angles: click a block to open it", no="", key="map")
    blue, pur, gre = (B.THEMES[TH[k]][0] for k in ("b1", "b2", "b3"))
    y, h = 1.45, 0.95
    A.text(sl, 0.4, y + 0.1, 2.0, 0.8, "Recording X,\nnumber of sources M", size=13)
    button(sl, 2.75, y, 3.0, h, "1  First estimate", "b1_hub", col=blue, on=True, pt=18)
    button(sl, 7.0, y, 3.0, h, "3  Final fit", "b3_hub", col=gre, on=True, pt=18)
    button(sl, 2.75, 3.05, 3.0, 0.7, "2  The settings λ and p", "b2_hub", col=pur, on=True, pt=15)
    A.text(sl, 11.25, y + 0.29, 1.8, 0.5, "Final angles", size=15, bold=True)
    for a, b in (((2.3, y + h / 2), (2.72, y + h / 2)), ((5.8, y + h / 2), (6.97, y + h / 2)), ((10.05, y + h / 2), (11.2, y + h / 2)), ((4.25, 3.03), (4.25, 2.43))):
        B._arrow(sl, *a, *b, blue)
    for x, yy, w, t in ((5.75, y + 0.5, 1.3, "start angles"), (2.75, 2.45, 1.45, f"{len(PT.ORDER)} methods"), (7.0, 2.45, 3.4, "2 ways, or none"), (5.9, 3.2, 3.4, "4 ways; only for the MFOCUSS family")):
        A.text(sl, x, yy, w, 0.3, t, size=12, color=A.COL_SUB)
    hh = pic(sl, fig_map(), 0.5, 3.95, 10.2)
    for x, t in ((1.0, "Block 1: MUSIC sees one peak, not two"), (4.45, "Block 2: MFOCUSS with two settings"), (7.8, "Block 3: the fit finds both sources")):
        A.text(sl, x, 3.93 + hh, 3.3, 0.3, t, size=12, color=A.COL_SUB)
    for i, (t, k) in enumerate((("Contents", "toc"), ("The problem", "problem"), ("Results and choice", "result"), ("Appendix", "app"))):
        button(sl, 11.0, 3.95 + 0.52 * i, 2.0, 0.42, t, k, col=B.THEMES[TH["front"]][0], pt=12)
    A.bullets(sl, 0.4, 6.5, 12.4, 0.9, [("Our choice:", "DoAFormer-Lite for block 1, and the MAP fit for block 3. It does not need block 2."),
                                        ("Plots:", "one real scene with two paths. Dashed lines show the true angles.")], size=14)


# ---------------------------------------------------------------- block 1
def b1_hub():
    part("1", "First estimate", "b1", "first")
    sl = new("The methods we compared: click one to open it", key="b1_hub")
    fam = [("Search the angles directly", ("ml", "ml2d", "mlap"), "steer beams, or fit every pair"), ("Draw a sharper map", ("music", "mfocuss", "iaa"), "then read the highest peaks"),
           ("Learn from examples", ("du", "ssn", "dfm", "lite", "swin"), "a network proposes the angles, or helps to")]
    col = B.THEMES[TH["b1"]][0]
    for i, (t, ms, w) in enumerate(fam):
        y = 1.35 + 1.6 * i
        A.text(sl, 0.4, y, 3.2, 0.4, t, size=17, bold=True, color=col); D.para(sl, 0.48, y + 0.42, 3.0, 0.5, w, 13, A.COL_SUB)
        for j, k in enumerate(ms):
            button(sl, 3.7 + 1.87 * j, y, 1.75, 0.62, PT.NAMES[k] + " (dropped)" * (k == "swin"), f"m_{k}", col=col, on=k == "lite", pt=13)
            D.para(sl, 3.72 + 1.87 * j, y + 0.67, 1.74, 0.75, TX.ONE_LINE[k], 11.5, A.COL_SUB)
    button(sl, 3.7, 6.2, 3.6, 0.6, "Which is best? The scores ▸", "b1_scores", col=B.THEMES[TH["result"]][0], pt=14)
    button(sl, 7.5, 6.2, 4.2, 0.6, "Accuracy, cost and effort ▸", "b1_trade", col=B.THEMES[TH["result"]][0], pt=14)
    A.text(sl, 0.4, 6.3, 3.2, 0.4, "Filled: our choice", size=13, color=A.COL_SUB)


def b1_end():
    part("1", "First estimate", "b1", "first")
    D.CUR["c"] = len(PT.ORDER) + 1
    keys = sorted(OWN_ROW, key=N.own2.get)
    label = lambda k: PT.NAMES[k] + (" (block 2)" if k == "mft" else " (dropped)" if k == "swin" else "")
    sl = new("Which method is best? Scores of each method's own output", key="b1_scores")
    rows = [["#", "Method", "GOSPA °", "MAP score %", "RMS °", "Missed %", "Independent: GOSPA °", "Two paths: GOSPA °", "One source: GOSPA °"]]
    rows += [[str(i), label(k), f"{N.own2[k]:.2f}", f"{mean(OWN_ROW[k], MAP, 'pair'):.0f}", f"{N.rms[k]:.2f}", f"{N.md[k]:.1f}", f"{N.re[k]:.2f}", f"{N.mp[k]:.2f}", f"{N.one[k]:.2f}"]
             for i, k in enumerate(keys, 1)]
    heat(sl, 0.35, 1.15, 12.6, rows, [0.5, 2.9, 1.2, 1.35, 1.05, 1.2, 1.5, 1.45, 1.45], [(2, True, 2), (3, False, 0), (4, True, 2), (5, True, 1), (6, True, 2), (7, True, 2), (8, True, 2)], size=12.5, row_h=0.345)
    A.bullets(sl, 0.35, 5.95, 12.6, 1.5, [
        ("Read:", "the first four numbers are averages over all two-source settings. " + PT.LEGEND_HINT),
        ("One source:", "a plain beamscan is enough. The networks are slightly off there."),
        ("Two sources:", f"the two transformers lead. They almost never miss one: {N.md['dfm']:.1f} and {N.md['lite']:.1f} %."),
        ("Echoes:", f"they cost MUSIC {N.mp['music'] - N.re['music']:.1f}° and the transformers only {max(N.mp[k] - N.re[k] for k in ('dfm', 'lite')):.1f}° or less.")], size=13.5)
    sl = new("Accuracy, cost and effort", key="b1_trade")
    W = [0.45, 2.75, 1.2, 1.1, 1.3, 2.3, 1.05, 2.45]
    rows = [["#", "Method", "GOSPA °", "Time ms", "Memory kB", "Work grows with", "Training", "Main weakness"]]
    rows += [[str(i), label(k), f"{N.own2[k]:.2f}", f"{N.own_ms[k]:.1f}" if k in N.own_ms else "–", f"{N.kb[k]:.1f}" if k in N.kb else "–", "",
              "yes" if k in N.kb or k == "swin" else "no", PT.WEAK[k]] for i, k in enumerate(keys, 1)]
    heat(sl, 0.35, 1.15, 12.6, rows, W, [(2, True, 2), (3, True, 1), (4, True, 1)], size=12, row_h=0.35)
    for i, k in enumerate(keys, 1):
        png = A.tex_png(PT.WORK[k], 11.5)
        one = ["1"] * len(W)
        assert D.table_h([one, rows[i]], W, 12) < D.table_h([one, one], W, 12) + 0.01, f"two lines in {rows[i]}"
        _place(sl, png, 0.35 + sum(W[:5]) + 0.1, 1.15 + 0.35 * i + (0.35 - A.tex_size(png)[1]) / 2, W[5] - 0.15)
        sl.shapes[-1].name = "In cell"
    y = D.legend(sl, ["K"], n=2, what="trade")
    A.bullets(sl, 0.35, 5.78, 12.6, y - 5.75, [
        ("Time:", "one two-source scene on one processor core, before the final fit." + BUSY),
        ("Memory:", "trained weights only. Every method also needs the array's table. A dash: none, or not measured."),
        ("Our choice:", "DoAFormer-Lite: near the best score, a small memory, and no search over all angles.")], size=13)


# ---------------------------------------------------------------- block 2
def block2(S, steps):
    title_slide("The settings λ and p", "b2", TH["b2"])
    part("2", "The settings λ and p", "b2", "mfocuss")
    col = B.THEMES[TH["b2"]][0]
    sl = new("Four ways to set λ and p: click one to open it", key="b2_hub")
    for i, (t, k, w) in enumerate((("One fixed pair", "w_fixed", "the same λ and p for all scenes"), ("A small tree", "w_tree", "a few yes-or-no questions about the scene"),
                                   ("A small network", "m_mft", "turns seven features into λ and p"), ("Learned per layer", "w_layer", "every layer gets its own λ and p"))):
        button(sl, 0.5 + 3.15 * i, 1.3, 2.9, 0.65, t, k, col=col, on=True, pt=16)
        D.para(sl, 0.55 + 3.15 * i, 2.0, 2.85, 0.5, w, 13, A.COL_SUB)
    h = pic(sl, fig_ways(), 0.7, 2.55, 11.9)
    A.bullets(sl, 0.4, 2.65 + h, 8.3, 7.3 - 2.65 - h, [
        ("What they do:", "λ is the price for using an angle. p sets how hard weak angles are pushed to zero."),
        ("The plots:", "each way's values on our scene with two paths, layer by layer."),
        ("Who needs this block?", "only MFOCUSS and DU-MFOCUSS. The other methods have no such settings.")], size=14.5)
    button(sl, 9.1, 2.95 + h, 3.6, 0.55, "Which way is best? ▸", "b2_scores", col=B.THEMES[TH["result"]][0], pt=14)

    sl = new("One fixed pair: the same λ and p for all scenes", key="w_fixed")
    h = pic(sl, fig_scan(), 0.4, 1.25, 7.0)
    D.para(sl, 0.5, 1.3 + h, 6.9, 0.5, "Two-source practice scenes, p = 0.01. Another set of scenes than in 2.3 and 2.6.", 12.5, A.COL_SUB)
    lo = min(N.scan, key=N.scan.get)
    assert lo == 3e-4
    A.bullets(sl, 7.7, 1.3, 5.2, 5.6, [
        ("How:", "try some values on practice scenes. Keep the best one for good."),
        ("Ours:", "λ = 0.0003 and p = 0.01. We held p and tried five values of λ."),
        ("A better pair:", f"λ = {N.fixed[0]:g} and p = {N.fixed[1]:g}, found later: {N.val['fixed']:.2f}° instead of {N.val['used']:.2f}°."),
        ("After the final fit:", "λ hardly matters: the lower curve is flat. So we kept ours. We did not test the other pair there."),
        ("Good:", "two numbers, no training, no extra time."),
        ("Weak:", "it cannot follow the noise or the distance of the sources."),
        ("One source:", "λ comes from two simple questions about the eigenvalues.")], size=16)

    path, lam, p_, t = tree_way()
    sl = new("A small tree: a few questions about the scene", key="w_tree")
    rows = [["Question", "Our scene", "Answer"]] + [[f"{i}. Is the {FEATURE[f]} at most {th:.2f}?", f"{v:.2f}", "yes" if yes else "no"] for i, (f, th, v, yes) in enumerate(path, 1)]
    rows.append(["The end of this branch", f"λ = {lam:g}, p = {p_:g}", ""])
    y = plain_table(sl, 0.4, 1.25, 7.6, rows, [5.2, 1.5, 0.9], 13.5)
    n_end = sum(f < 0 for f in t["feature"])
    assert max(len(path), 4) == 4
    A.bullets(sl, 0.35, y + 0.1, 7.7, 1.0, [
        ("Size:", f"{len(t['feature']) - n_end} questions and {n_end} ends. A scene answers at most four of them.")], size=14.5)
    h = pic(sl, fig_tree(), 0.4, 4.15, 12.5)
    D.para(sl, 0.5, 4.2 + h, 12.2, 0.4, "The whole tree. The thick branch is our scene's way down. Each end holds λ and p.", 12.5, A.COL_SUB)
    A.bullets(sl, 8.4, 1.25, 4.5, 5.6, [
        ("How:", "training scenes, each scored for many λ and p. The tree splits them where the best values differ."),
        ("Good:", "a person can read and check every question."),
        ("Weak:", "λ and p jump at every border."),
        ("Result:", f"{N.val['tree']:.2f}° on fresh practice scenes. A pair fitted on training scenes has {N.val['fixed']:.2f}°, the network {N.val['net']:.2f}°.")], size=14.5)

    method("mft", "2.4", S, steps, "b2", keep="A small network")
    perf_slide("mft")
    part("2.5", "Learned per layer", "b2", "du")
    title_slide("Learned per layer", "w_layer", TH["b2"])
    for ch, q in steps["du_lp"]:
        D.topic_slides(ch, q, S["du"])

    part("2", "The settings λ and p", "b2", "mfocuss")
    D.CUR["c"] = 5
    sl = new("Which way is best?", key="b2_scores")
    rows = [["Way to set λ and p", "Practice scenes °", "Test scenes °", "Two paths °", "After the ML refine °"],
            ["Our fixed pair (λ = 0.0003, p = 0.01)", f"{N.val['used']:.2f}", f"{N.own2['mfocuss']:.2f}", f"{N.mp['mfocuss']:.2f}", f"{N.end['mfocuss']:.2f}"],
            [f"A pair fitted on training scenes ({N.fixed[0]:g}, {N.fixed[1]:g})", f"{N.val['fixed']:.2f}", "–", "–", "–"],
            ["A small tree", f"{N.val['tree']:.2f}", "–", "–", "–"],
            ["A small network", f"{N.val['net']:.2f}", f"{N.own2['mft']:.2f}", f"{N.mp['mft']:.2f}", f"{N.end['mft']:.2f}"],
            ["Learned per layer (DU-MFOCUSS)", "–", f"{N.own2['du']:.2f}", f"{N.mp['du']:.2f}", f"{N.fit['du']['refine']:.2f}"]]
    heat(sl, 0.5, 1.25, 12.2, rows, [4.2, 2.0, 2.0, 1.8, 2.2], [(j, True, 2) for j in range(1, 5)], size=14.5, row_h=0.4)
    same = N.end["mfocuss"], N.end["mft"], N.fit["du"]["refine"]
    p = dumbbell("pr_ways_end", [("mfocuss", "one fixed pair", [N.own2["mfocuss"], N.end["mfocuss"]]), ("mft", "a small network", [N.own2["mft"], N.end["mft"]]),
                                 ("du", "learned per layer", [N.own2["du"], N.fit["du"]["refine"]])], "two-source GOSPA [deg]", [("own output", "o", False), ("after the ML refine", "o", True)], 5.0, 2.7)
    pic(sl, p, 7.7, 3.85, 5.3)
    A.bullets(sl, 0.45, 3.75, 7.0, 3.5, [
        ("All numbers:", "two-source GOSPA. Lower is better. A dash: not run. The network was already better."),
        ("Own output:", "every step towards more freedom helps. Learned layers are the best."),
        ("A limit:", f"with the best λ and p for each single scene, the practice score would be {N.val['oracle']:.2f}°. Nobody knows them in advance."),
        ("After the ML refine:", f"all ways end within {less(max(same), min(same))}° of each other."),
        ("So:", "with a final fit, one fixed pair is enough for MFOCUSS. Learned layers pay off with the MAP fit of block 3.")], size=15)
    sl = new("Accuracy, cost and effort of the four ways", key="b2_trade")
    ms = N.own_ms
    rows = [["Way", "Test GOSPA °", "Time ms", "Numbers to store", "Training", "Can a person read it?", "Main weakness"],
            ["One fixed pair", f"{N.own2['mfocuss']:.2f}", f"{ms['mfocuss']:.1f}", "2", "a short scan", "yes", "does not follow the scene"],
            ["A small tree", "–", "–", f"{2 * len(t['feature'])}", "minutes", "yes, every question", "jumps at its borders"],
            ["A small network", f"{N.own2['mft']:.2f}", f"{ms['mft']:.1f}", f"{N.n_mft}", "minutes", "only its output", "little gain after a final fit"],
            ["Learned per layer", f"{N.own2['du']:.2f}", f"{ms['du']:.1f}", f"{N.n_du}, and the network's {N.n_mft}", "a long search", "each layer's λ and p", "needs the most training"]]
    heat(sl, 0.35, 1.25, 12.6, rows, [2.1, 1.45, 1.15, 2.2, 1.5, 2.0, 2.2], [(1, True, 2), (2, True, 1)], size=13.5, row_h=0.5)
    A.bullets(sl, 0.35, 4.1, 12.5, 3.2, [
        ("Time:", "the whole of MFOCUSS on one processor core, with these settings, before the final fit." + BUSY),
        ("Where the time goes:", "into MFOCUSS's layers. Picking λ and p costs almost nothing. With the network's values, more layers run and more angles stay in each."),
        ("Our choice for MFOCUSS:", "the fixed pair when a final fit follows, the small network when none does."),
        ("Our system:", "uses DoAFormer-Lite, so it skips this block.")], size=16)


# ---------------------------------------------------------------- block 3
FIT_KEYS = {"ref": ("music", "mfocuss", "mft", "iaa", "ssn"), "map": ("du", "dfm", "lite")}


def fit_perf(kind):
    """A final fit's performance slide: every method that uses it, before and after."""
    keys = FIT_KEYS[kind]
    sl = new("Performance: before and after the fit", key=f"perf_{kind}")
    o, e = OWN_ROW, END_ROW
    rows = [["Started from", "GOSPA before °", "after °", "Missed before %", "after %", "One source before °", "after °"]]
    rows += [[PT.NAMES[k], f"{N.own2[k]:.2f}", f"{N.end[k]:.2f}", f"{N.md[k]:.1f}", f"{mean(e[k], MD, 'pair'):.1f}", f"{N.one[k]:.2f}", f"{N.end1[k]:.2f}"] for k in keys]
    heat(sl, 0.35, 1.2, 12.6, rows, [3.0, 1.7, 1.4, 1.8, 1.4, 1.9, 1.4], [(2, True, 2), (4, True, 1)], size=13.5, row_h=0.4)
    y = 1.35 + 0.4 * len(rows)
    lab = [("own output", "o", False)] + ([("after the ML refine", "o", True)] if kind == "ref" else [("after the plain ML refine", "X", True), ("after the MAP fit", "o", True)])
    val = lambda k: [N.own2[k], N.end[k]] if kind == "ref" else [N.own2[k], N.fit[k]["refine"], N.end[k]]
    h = pic(sl, dumbbell(f"pr_fit_{kind}", [(k, PT.NAMES[k], val(k)) for k in keys], "two-source GOSPA [deg]", lab, 6.4, 3.0), 0.4, y, 7.4)
    top = max(keys, key=lambda k: N.own2[k] - N.end[k])
    if kind == "ref":
        bul = [("Good:", f"it repairs weak estimates. {PT.NAMES[top]} goes from {N.own2[top]:.2f}° to {N.end[top]:.2f}°."),
               ("Why:", "it adds sources that the method missed, and moves the others to the best fit."),
               ("All alike:", f"the results lie within {less(max(N.end[k] for k in keys), min(N.end[k] for k in keys))}°. So the first method hardly matters any more."),
               ("One source:", "all but SubspaceNet end at the same angle: the most likely one."),
               ("Weak:", "good estimates get worse. It drops what the networks learned (next section).")]
    else:
        bul = [("Good:", f"it takes DoAFormer from {N.own2['dfm']:.2f}° to {N.end['dfm']:.2f}°."),
               ("Plain ML refine:", f"from the same start it ends at {N.fit['dfm']['refine']:.2f}°: worse than before."),
               ("Why:", "with echoes and noise, the best fit is often not the truth. The networks know typical scenes."),
               ("One source:", f"it removes the networks' small offsets: {N.end1['lite']:.2f}° for all."),
               ("Weak:", "it needs a good first estimate. If DU-MFOCUSS misses a source, the ML refine must add it.")]
    A.bullets(sl, 8.0, y + 0.05, 5.0, 7.3 - y, bul, size=14)


def block3(S, steps):
    title_slide("Final fit", "b3", TH["b3"])
    part("3", "Final fit", "b3", "ref")
    col = B.THEMES[TH["b3"]][0]
    sl = new("What to do with the first estimate: click a way to open it", key="b3_hub")
    for i, (t, k, w, to) in enumerate((("No fit", "b3_scores", "keep the first estimate", ""),
                                       ("The ML refine", "m_ref", "climb to the best fit nearby, add missing sources", "for MUSIC, MFOCUSS, IAA, SubspaceNet"),
                                       ("The MAP fit", "m_map", "a good fit that also stays near the first estimate", "for DU-MFOCUSS and the two transformers"))):
        button(sl, 0.5 + 4.2 * i, 1.35, 3.9, 0.75, t, k, col=col, on=i == 2, pt=18)
        D.para(sl, 0.55 + 4.2 * i, 2.18, 3.8, 0.55, w, 14, A.COL_TEXT); D.para(sl, 0.55 + 4.2 * i, 2.72, 3.8, 0.55, to, 13, A.COL_SUB)
    q = rd("prior_refine_example.json")
    g, d1, ml, d2 = np.sort(q["gt"]), q["rows"]["DU-MFOCUSS (raw)"], q["rows"]["ML-2D (joint)"], q["rows"]["DU-MFOCUSS"]
    assert q["du_ml_is_ml2d"]
    p = fig_angles("pr_holdback", [("no fit:\nthe first estimate", d1["est"], "o", "#5B6370"), ("the ML refine", ml["est"], "X", "#C0392B"), ("the MAP fit", d2["est"], "s", "#1E8449")], g, 7.2, 2.9)
    h = pic(sl, p, 0.4, 3.35, 7.4)
    A.text(sl, 0.45, 3.38 + h, 7.4, 0.35, f"One real scene with two paths, {q['snr_db']:.0f} dB. First estimate: DU-MFOCUSS.", size=12.5, color=A.COL_SUB)
    A.bullets(sl, 8.1, 3.4, 4.9, 3.0, [
        ("No fit:", f"{d1['gospa']:.1f}° on this scene."),
        ("ML refine:", f"{ml['gospa']:.1f}°. A wrong pair fits the noisy data better than the truth."),
        ("MAP fit:", f"{d2['gospa']:.1f}°. It may not move far from the first estimate."),
        ("On average:", "each way has its place. The comparison shows where.")], size=15)
    button(sl, 8.2, 6.55, 4.0, 0.55, "Which fit is best? ▸", "b3_scores", col=B.THEMES[TH["result"]][0], pt=14)

    method("ref", "3.2", S, steps, "b3", keep="The ML refine")
    fit_perf("ref")
    method("map", "3.3", S, steps, "b3", keep="The MAP fit")
    fit_perf("map")

    part("3", "Final fit", "b3", "ref")
    D.CUR["c"] = 3
    sl = new("Which fit is best? It depends on the first estimate", key="b3_scores")
    f = lambda v: "–" if v is None else f"{v:.2f}"
    order = sorted(N.fit, key=lambda k: -N.own2[k])
    rows = [["First estimate", "No fit °", "ML refine °", "MAP fit, constant width °", "MAP fit, learned width °", "We use"]]
    val = {k: [N.own2[k], N.fit[k]["refine"], {"du": N.end["du"], "lite": N.sig_const}.get(k), N.end[k] if k in ("dfm", "lite") else None] for k in order}
    use = {k: "ML refine" if k in FIT_KEYS["ref"] else "MAP fit" for k in order}
    rows += [[PT.NAMES[k], *map(f, val[k]), use[k]] for k in order]
    t = plain_heat(sl, 0.35, 1.2, 12.6, rows, [3.1, 1.6, 1.7, 2.4, 2.3, 1.5], val)
    A.bullets(sl, 0.35, 1.45 + 0.42 * len(rows), 12.5, 2.2, [
        ("Read:", "two-source GOSPA. In each row, green is the best way and red the worst. A dash: not measured."),
        ("Rough first estimates:", f"the ML refine helps a lot. IAA gains {N.own2['iaa'] - N.end['iaa']:.1f}°."),
        ("Good first estimates:", f"the ML refine hurts. DoAFormer-Lite goes from {N.own2['lite']:.2f}° to {N.fit['lite']['refine']:.2f}°. The MAP fit helps."),
        ("Learned or constant width:", f"no real difference: {N.end['lite']:.2f}° and {N.sig_const:.2f}°. The constant width is simpler."),
        ("SubspaceNet:", "its version trained on realistic scenes skips the refine. There it did not help.")], size=14)
    sl = new("Cost and effort of the fits", key="b3_trade")
    ft = N.fit_ms
    rows = [["Way", "Best for", "Time ms", "Needs", "Can add a missed source?", "Main weakness"],
            ["No fit", "SubspaceNet, if trained on realistic scenes", "0", "nothing", "no", "the first estimate's offsets stay"],
            ["ML refine", "methods that find peaks", f"{ft['ml_refine']:.1f}", "the array's table", "yes", "follows the noise to a wrong pair"],
            ["MAP fit, constant width", "learned estimates without a width", f"{ft['prior']:.1f}", "the table, and one tuned width", "by the ML refine", "gives every angle the same freedom"],
            ["MAP fit, learned width", "networks with a width output", f"{ft['map_lite']:.1f}", "the table, and the width σ", "not needed", "the width must be trained"]]
    y = plain_table(sl, 0.35, 1.25, 12.6, rows, [2.4, 2.7, 1.0, 2.4, 1.8, 2.3], 13.5)
    A.bullets(sl, 0.35, y + 0.25, 12.5, 6.9 - y, [
        ("Time:", "one two-source scene on one processor core, for the fit alone." + BUSY),
        ("Why the MAP fit takes longer:", "it prices every pair near the guess. The refine climbs one angle at a time."),
        ("Missed sources:", "the transformers always give M angles. For DU-MFOCUSS, the ML refine fills the gap."),
        ("Memory:", "the fits store no weights. Both use the same table of the array."),
        ("Our choice:", "the MAP fit after DoAFormer-Lite.")], size=16)


def plain_heat(sl, x, y, w, rows, ws, val):
    """A table whose numbers are coloured within each row: the best green, the worst red."""
    t = C.table(sl, x, y, w, rows, ws, size=13.5, head_fill=B.THEMES[D.CUR["theme"]][0])
    for i, r in enumerate(rows):
        t.rows[i].height = Inches(0.42)
        if i:
            v = list(val.values())[i - 1]
            at = [j for j, q in enumerate(v) if q is not None]
            I.heat(t, [(i, j + 1) for j in at], [v[j] for j in at], low_good=True, digits=2)
    return t


# ---------------------------------------------------------------- results
def results():
    title_slide("Results and choice", "result", TH["result"])
    part("4", "Results and choice", "result", "result")
    keys = sorted(END_ROW, key=lambda k: (N.end[k], N.end1[k]))
    e = END_ROW
    lab = lambda k: PT.NAMES[k] + (f" + {FIT_NAME[FIT_OF[k]]}" if k in FIT_OF else "")
    sl = new("The final ranking: first estimate plus final fit", key="ranking")
    rows = [["#", "Method", "GOSPA °", "MAP score %", "RMS °", "Missed %", "One source: GOSPA °", "Time ms", "Memory kB"]]
    rows += [[str(i), lab(k), f"{N.end[k]:.2f}", f"{mean(e[k], MAP, 'pair'):.1f}", f"{mean(e[k], RMS, 'pair'):.2f}", f"{mean(e[k], MD, 'pair'):.1f}", f"{N.end1[k]:.2f}", f"{N.all_ms[k]:.1f}",
              f"{N.kb[k]:.1f}" if k in N.kb else "–"] for i, k in enumerate(keys, 1)]
    heat(sl, 0.35, 1.15, 12.6, rows, [0.5, 3.7, 1.15, 1.35, 1.05, 1.2, 1.45, 1.1, 1.1], [(2, True, 2), (3, False, 1), (4, True, 2), (5, True, 1), (7, True, 1), (8, True, 1)], size=13, row_h=0.36)
    best_plain = min((k for k in keys if k not in N.kb), key=N.end.get)
    A.bullets(sl, 0.35, 5.7, 12.6, 1.7, [
        ("Read:", "averages over the 12 two-source settings. Green is the best, red the worst."),
        ("First two:", f"DoAFormer {N.end['dfm']:.2f}° and DoAFormer-Lite {N.end['lite']:.2f}°."),
        ("Best without training:", f"{PT.NAMES[best_plain]} with {N.end[best_plain]:.2f}°."),
        ("One source:", "all methods end at almost the same angle: the most likely one.")], size=14)

    p, front_ = fig_cost()
    sl = new("Accuracy against time and memory", key="cost")
    h = pic(sl, p, 0.5, 1.15, 12.3)
    A.bullets(sl, 0.4, 1.25 + h, 12.5, 6.1 - h, [
        ("Read:", "lower is more accurate, further left is cheaper. The dashed line joins the best trade-offs."),
        ("On that line:", f"{', '.join(PT.NAMES[k] for k in front_[:-1])} and {PT.NAMES[front_[-1]]}."),
        ("Time:", "one two-source scene on one processor core, first estimate and final fit together." + BUSY),
        ("Memory:", "trained weights. MFOCUSS tuned counts its small network; DU-MFOCUSS counts both.")], size=14.5)

    p, tab = fig_snr()
    en, q = tab[COLS[0]]
    _, qs = tab[COLS[2]]
    sl = new("Error against noise, with the lowest possible error", key="snr")
    h = pic(sl, p, 0.35, 1.2, 8.4)
    r = {k: q[END_ROW[k]] for k in ("lite", "dfm", "music", "ml")}
    lo, hi = f"{en[0]:g} to {en[1]:g} dB", f"{en[-2]:g} to {en[-1]:g} dB"
    A.bullets(sl, 8.95, 1.2, 4.1, 6.1, [
        ("Much noise:", f"at {lo} DoAFormer-Lite has {r['lite'][0]:.1f}°, MUSIC with refine {r['music'][0]:.1f}°."),
        ("Little noise:", f"at {hi} DoAFormer-Lite has {r['lite'][-1]:.2f}°. The reference is {q['CRLB'][-1]:.2f}°."),
        ("Below the reference?", "possible for a method with a bias. The networks know typical scenes, and our score caps large errors."),
        ("Beamscan:", "it stays high at any noise. Two sources share one hill."),
        ("Realistic scenes:", f"reflections act like noise. The reference rises to {qs['CRLB'][-1]:.2f}° at {hi}.")], size=14)

    end_g = {k: (mean(e[k], GOSPA, "re"), mean(e[k], GOSPA, "mp")) for k in keys}
    p = dumbbell("pr_echo", [(k, lab(k), end_g[k]) for k in keys], "two-source GOSPA [deg]", [("two independent sources", "o", False), ("two paths of one signal", "^", True)], 7.6, 4.9,
                 log=True, ticks=(2, 3, 4, 6, 8, 12), lines=((IV.crb_mean(IV.REUSE), "reference, independent", ":"), (IV.crb_mean(IV.MULTI), "reference, two paths", "--")))
    sl = new("What do echoes change?", key="echo")
    pic(sl, p, 0.35, 1.2, 8.4)
    worst = max((k for k in keys if k != "ml"), key=lambda k: end_g[k][1] - end_g[k][0])
    small = max(abs(end_g[k][1] - end_g[k][0]) for k in ("dfm", "lite"))
    A.bullets(sl, 8.95, 1.2, 4.1, 6.1, [
        ("Same distances:", "only the signals differ. Two paths carry almost the same signal."),
        ("In theory:", f"echoes are harder. The reference rises from {IV.crb_mean(IV.REUSE):.2f}° to {IV.crb_mean(IV.MULTI):.2f}°."),
        ("Transformers:", f"no visible loss: at most {small:.2f}°. They were trained on both kinds."),
        ("Others:", f"up to {less(end_g[worst][1], end_g[worst][0])}° worse ({PT.NAMES[worst]})."),
        ("Beamscan:", f"{end_g['ml'][0]:.1f}° and {end_g['ml'][1]:.1f}°. It fails on both.")], size=14.5)

    col_g = {k: [float(np.mean([cell(s, c, e[k])[GOSPA] for s in GROUP["pair"]])) for c in COLS] for k in keys}
    p = dumbbell("pr_train", [(k, lab(k), col_g[k]) for k in keys], "two-source GOSPA [deg]", [(TRAIN_TEST[0], "o", False), (TRAIN_TEST[1], "s", True), (TRAIN_TEST[2], "D", True)], 7.6, 4.9,
                 log=True, ticks=(2, 3, 4, 6, 8, 12))
    learned = [k for k in keys if k in ("ssn", "dfm", "lite", "du")]
    sl = new("Does it matter what we train on?", key="train_on")
    pic(sl, p, 0.35, 1.2, 8.4)
    gain = max(learned, key=lambda k: col_g[k][1] - col_g[k][2])
    A.bullets(sl, 8.95, 1.2, 4.1, 6.1, [
        ("Read:", "training data → test data. Methods without training only see the change of the test scenes."),
        ("Reflections:", f"they make every method but the beamscan worse. DoAFormer-Lite goes from {col_g['lite'][0]:.2f}° to {col_g['lite'][1]:.2f}°."),
        ("Training on realistic scenes:", f"DoAFormer-Lite then has {col_g['lite'][2]:.2f}°."),
        ("Largest gain from it:", f"{PT.NAMES[gain]}, {col_g[gain][1] - col_g[gain][2]:.2f}°. The two test sets differ too, so read it with care."),
        ("So:", "training on clean scenes carries over well.")], size=14.5)

    sc = rd("shift_cells.json")
    name = {"multipath15|rho 0.5": "Two paths, less alike (0.5)", "multipath25|rho 0.5": "The same, 25° or more", "multipath15|rho 0.99": "Two paths, nearly equal (0.99)",
            "multipath25|rho 0.99": "The same, 25° or more ", "reuse25|SNR 30-40 dB": "Little noise (30 to 40 dB)"}
    ks = ("lite", "dfm", "ssn", "du", "mfocuss", "music", "ml2d")
    sl = new("Scenes the networks never saw in training", key="unseen")
    rows = [["Scene", *(PT.NAMES[k] for k in ks)]] + [[t.strip(), *(f"{sc['cells'][q][e[k]][2]:.2f}" for k in ks)] for q, t in name.items()]
    vals = {q: [sc["cells"][q][e[k]][2] for k in ks] for q in name}
    plain_heat(sl, 0.35, 1.25, 12.6, rows, [3.3, 1.45, 1.25, 1.35, 1.35, 1.25, 1.15, 1.5], vals)
    order = [sorted(ks, key=lambda k: sc["cells"][q][e[k]][2])[:2] for q in list(name)[:4]]
    assert all(o[0] == "dfm" for o in order) and [o[1] for o in order].count("lite") == 3 and [o[1] for o in order].count("du") == 1
    mean_u = {k: float(np.mean([vals[q][i] for q in name])) for i, k in enumerate(ks)}
    A.bullets(sl, 0.35, 4.1, 12.5, 3.2, [
        ("Read:", "two-source GOSPA in degrees, after the final fit. In each row, green is the best and red the worst."),
        ("Training saw:", f"two paths alike to {sc['meta']['rho_train']:g}, and {sc['meta']['snr_train_db'][0]:g} to {sc['meta']['snr_train_db'][1]:g} dB."),
        ("Echoes of other strength:", "DoAFormer keeps the lowest error. DoAFormer-Lite comes next, once just behind DU-MFOCUSS."),
        ("Little noise:", "all methods agree to a few hundredths of a degree. The MAP fit follows the data there."),
        ("On average:", f"DoAFormer {mean_u['dfm']:.2f}°, DoAFormer-Lite {mean_u['lite']:.2f}°, MUSIC with refine {mean_u['music']:.2f}°.")], size=15.5)

    hs = rd("presentation_fit_hard.json")
    ks = [k for k in keys if e[k] in hs["est"]]
    p = fig_angles("pr_hard", [(PT.NAMES[k], hs["est"][e[k]], STYLE[k][1], STYLE[k][0]) for k in ks], hs["truth"], 7.2, 4.6)
    sl = new("When it fails: the hardest test scene", key="fails")
    h = pic(sl, p, 0.35, 1.2, 8.0)
    bk = min(ks, key=lambda k: hs["gospa"][e[k]])
    A.bullets(sl, 8.6, 1.2, 4.4, 6.1, [
        ("The scene:", f"{dict(SCN)[hs['scen']][0].lower() + dict(SCN)[hs['scen']][1:]}, {hs['snr_db']:.1f} dB. Truth: {PR.degs(np.array(hs['truth']))}."),
        ("How we picked it:", "among all clean scenes with two sources, even the best method has its largest error here."),
        ("The best one here:", f"{PT.NAMES[bk]}, with a GOSPA of {hs['gospa'][e[bk]]:.1f}°."),
        ("Why:", f"the true pair leaves {hs['left_truth']:.1f} % of the power unexplained. The joint search's wrong pair leaves {hs['left_ml2d']:.1f} %."),
        ("So:", "the noise makes a wrong pair look better. No fit to these eight snapshots can see that.")], size=14.5)
    assert hs["left_ml2d"] < hs["left_truth"]

    sl = new("Why DoAFormer-Lite", key="choice")
    ks = ["lite", "dfm", best_plain]
    rows = [["", *(lab(k) for k in ks)],
            ["Two sources, GOSPA °", *(f"{N.end[k]:.2f}" for k in ks)], ["Two paths, GOSPA °", *(f"{end_g[k][1]:.2f}" for k in ks)],
            ["Missed sources %", *(f"{mean(e[k], MD, 'pair'):.1f}" for k in ks)], ["One source, GOSPA °", *(f"{N.end1[k]:.2f}" for k in ks)],
            ["Time per scene ms", *(f"{N.all_ms[k]:.1f}" for k in ks)], ["Trained weights kB", *(f"{N.kb[k]:.0f}" if k in N.kb else "none" for k in ks)]]
    vals = {r[0]: [None if v == "none" else float(v) for v in r[1:]] for r in rows[1:]}
    plain_heat(sl, 0.5, 1.25, 12.2, rows, [3.2, 3.0, 3.0, 3.0], vals)
    A.bullets(sl, 0.45, 4.4, 12.3, 2.9, [
        ("Accuracy:", f"{less(N.end['lite'], N.end['dfm'])}° behind DoAFormer, {less(N.end[best_plain], N.end['lite'])}° better than the best method without training."),
        ("Memory:", f"{N.kb['dfm'] / N.kb['lite']:.0f} times smaller than DoAFormer. It fits into the memory of a small processor."),
        ("Work:", "always the same number of operations. No loop that may run longer."),
        ("Time:", "one two-source scene on one processor core." + BUSY),
        ("If memory is free:", "take DoAFormer. The rest of the system stays the same."),
        ("If training is impossible:", f"take {lab(best_plain)}.")], size=16)

    pl = N.pilot
    wide = rd("shift_cells_nets_wide.json")["cells"]
    wd = {q: float(np.mean([v["DoAFormer-Lite"][q] for k, v in wide.items() if k.count("|") == 1 and k.split("|")[1] in COLS and not k.startswith("single")])) for q in ("deployed", "new")}
    auc = rd("du_refine_gate.json")["auc_own_better"].values()
    sl = new("What we tried and dropped", key="dropped")
    rows = [["Idea", "What it was", "What we measured", "Decision"],
            ["DoA-Swin", "attention in windows along the angle axis", f"{pl['DoA-Swin']:.2f}°, DoAFormer-Lite {pl['DoAFormer-Lite']:.2f}°", "dropped: larger error"],
            ["DoA-Swin with the covariance", "one more token that holds the covariance", f"{pl['DoA-Swin-Tok']:.2f}°, DoAFormer-Lite {pl['DoAFormer-Lite']:.2f}°", "dropped: still a larger error"],
            ["DoA-Caps", "DoAFormer-Lite with a capsule network at its end", f"{pl['DoA-Caps']:.2f}°, DoAFormer-Lite {pl['DoAFormer-Lite']:.2f}°", "dropped: a new step without a gain"],
            ["Wider training data", "more kinds of echoes and noise in training", f"an earlier DoAFormer-Lite: {wd['new']:.2f}°, without it {wd['deployed']:.2f}°", "dropped: worse on our scenes"],
            ["A switch for DU-MFOCUSS", "decide per scene: refine or not", f"right in {100 * min(auc):.0f} to {100 * max(auc):.0f} of 100 comparisons; guessing gives 50", "replaced by the MAP fit"]]
    y = plain_table(sl, 0.35, 1.25, 12.6, rows, [2.7, 3.7, 3.6, 2.6], 13.5)
    A.bullets(sl, 0.35, y + 0.25, 12.5, 7.1 - y, [
        ("The degrees:", "two-source GOSPA after the final fit, on the same test scenes."),
        ("What we learned:", "the input matters more than the network's shape. The spectra hide two paths; the covariance shows them."),
        ("The rule:", "a new part must earn its place with a clear gain.")], size=15.5)

    sl = new("Limits and next steps", key="limits")
    A.bullets(sl, 0.5, 1.3, 6.0, 5.9, [
        ("The number of sources is given.", "A real system must estimate it first."),
        ("At most two sources.", "Five antennas can separate more, but we did not test it."),
        ("Only simulated scenes.", "Real recordings can hold effects that we did not model."),
        ("Echoes with noise.", "A wrong pair can fit best. Then every method fails."),
        ("One frequency, one array.", "Another array needs its own table and new training.")], size=17)
    A.bullets(sl, 6.8, 1.3, 6.0, 5.9, [
        ("Make it simpler:", f"one constant width and one trust value give {N.sig_const:.2f}° and {N.one_beta:.2f}°, now {N.end['lite']:.2f}°."),
        ("Then:", "the network needs no width output, and the MAP fit has two settings less."),
        ("Estimate the number of sources,", "and score it together with the angles."),
        ("Test on real recordings.", "It is the most important open point."),
        ("Port to a small processor:", "measure the error with fixed-point numbers.")], size=17)

    sl = new("What to take home", key="home")
    A.bullets(sl, 0.6, 1.35, 12.0, 5.8, [
        ("The array sets the difficulty.", "Its beam is wider than the distance of our sources."),
        ("One source is solved.", "A plain beamscan is as good as any method."),
        ("Two sources need more.", "A network that has seen many scenes finds the right region."),
        ("The physics finishes the job.", "The MAP fit places the angles, but stays near the network's estimate."),
        ("Fitting harder is not always better.", "With echoes and noise, the best fit can be a wrong pair."),
        ("Small is enough.", f"DoAFormer-Lite needs {N.kb['lite']:.0f} kB and ends {less(N.end['lite'], N.end['dfm'])}° behind the large network.")], size=20)


# ---------------------------------------------------------------- appendix
def appendix(steps_of):
    title_slide("Appendix", "app", TH["app"])
    no_key = {"0": "basics", "2.4": "mft", "2.5": "du", "3.2": "ref", "3.3": "map"} | {v: k for k, v in SEC.items()}
    place = {"basics": "the problem", "mft": "a small network", "du_lp": "learned per layer", "ref": "the ML refine", "map": "the MAP fit"}
    nums = lambda k: [int(v) for v in D.DER_NO[k][1:].split(".")]
    order = sorted(D.DER_NO, key=nums)
    part("", "Appendix", "app", "appendix")
    sl = new("All derivations", no="", key="appendix", sub="each one opens from a slide; its Back button returns there")
    n = -(-len(order) // 3)
    for i, k in enumerate(order):
        button(sl, D.LX + 4.2 * (i // n), 1.2 + (i % n) * min(0.44, 5.5 / n), 4.05, min(0.36, 4.9 / n), f"{D.DER_NO[k]}  {SA.DER[k]['title']}", f"der_{k}", pt=11)
    button(sl, D.LX, 6.9, 4.05, 0.36, "Words you will meet", "words", pt=12); button(sl, D.LX + 4.2, 6.9, 4.05, 0.36, "Common symbols", "common", pt=12)
    for k, d, at in [(k, *q) for k in order for q in SA.slides(SA.DER[k])]:
        no, (what, title, link) = D.DER_NO[k][1:].rsplit(".", 1)[0], D.der_slide(k, d, at)
        key = no_key[no]
        D.CUR.update(no=no, name="Appendix: " + (place.get("du_lp") if no == "2.5" else place.get(key) or PT.NAMES[key]), theme=TH["app"], key=key)
        sl = new(title, no=D.DER_NO[k], key=link)
        D.der_nav(sl, k, d, at)
        for i, b in enumerate(reversed(D.DER_FROM[k])):
            button(sl, 10.35 - 1.6 * i, 0.12, 1.5, 0.34, f"◀ Back to {b}", b)
        lines, table, cap = D.der_lines(d, steps_of), d["check"](), D.refs(d["cap"])
        plain = " ".join([cap] + [f"{q['title']} {q['why']}" for q in lines])
        rows = D.rows_of(D.keys_of([q["eq"] for q in lines], [d["fig"]], plain, what))
        yl = D.legend(sl, rows, what=title) - 0.06
        D.draw_lines(sl, lines, D.TOP + 0.05, yl, what, at=at)
        th = 0.3 + 0.3 * len(table)
        y = D.pictures(sl, [(d["fig"], cap)], D.TOP, max(yl - th, D.TOP + 1.6))
        A.text(sl, D.RX - 0.08, y - 0.04, D.RW, 0.28, "Check with real numbers", size=12, bold=True, color=B.THEMES[TH["app"]][1])
        C.table(sl, D.RX, y + 0.25, D.RW, table, {2: [2.75, 1.55], 3: [1.6, 1.35, 1.35], 4: [1.0, 1.1, 1.1, 1.1]}[len(table[0])], size=10.5, head_fill=B.THEMES[TH["app"]][0])
        if y - 0.05 + th > yl + 0.02:
            D.NOFIT.append(f"{what}: the table is {y - 0.05 + th - yl:.2f} in too tall")
    part("", "Words you will meet", "app", "words")
    sl = new("Come back here whenever a word is new", no="", key="words")
    terms = [q for q in D.TERMS if q[0] not in PT.TERMS_DROP] + PT.TERMS_ADD
    half = -(-len(terms) // 2)
    for k, q in enumerate((terms[:half], terms[half:])):
        A.bullets(sl, 0.5 + 6.3 * k, 1.2, 6.0, 6.1, q, size=13.5)
    D.CUR.update(theme=TH["app"])
    D.common_slide()


# ================================================================ checks and main
def check(prs):
    """This deck's own wording rules and the length of every sentence that is not in a table."""
    items = [(f"slide {i}", tf.text) for i, sl in enumerate(prs.slides, 1) for tf in IV._frames(sl.shapes)] + [("equation or plot", t) for t in IV.SAN_TEXT]
    bad = sorted({(w, p, t[:130]) for w, t in items for p in PT.BANNED if re.search(p, t)})
    bad += sorted({(w, "a rule that applies to its own result", t[:130]) for w, t in items if w == "equation or plot" and Z.san(t) != t})
    long = {(w, q) for w, t in items if w != "equation or plot" for v in t.replace("•", "\n").split("\n") for q in re.split(r"(?<=[.!?:;])\s+", v)
            if len(re.findall(r"[^\s]*\w[^\s]*", q)) > D.MAX_WORDS}
    return bad, sorted(long)


def main():
    global N
    N = numbers()
    print("own output:", {k: round(v, 2) for k, v in sorted(N.own2.items(), key=lambda q: q[1])})
    print("final:", {k: round(v, 2) for k, v in sorted(N.end.items(), key=lambda q: q[1])}, "| one trust value", round(N.one_beta, 3), "| constant width", round(N.sig_const, 3))
    patch_words()
    S = D.setup()
    S = fix(S)
    basics, steps, steps_of = D.content(S)
    by, steps = patch_steps(basics, steps, steps_of, S)
    S["map"] = map_text(S)
    S["lite"]["idea"] = ("pr_size", "The number of trained weights of both networks.", [])
    step_figs()
    D.button, D.new, D.draw_lines = button, new, boxed
    front()
    problem(by, S)
    map_slide()
    title_slide("First estimate", "b1", TH["b1"])
    b1_hub()
    for k in PT.ORDER:
        method(k, SEC[k], S, steps)
        perf_slide(k)
    b1_end()
    block2(S, steps)
    block3(S, steps)
    results()
    appendix(steps_of)
    prs = B.prs
    for k, i in (("music", 5), ("ssn", 5)):
        IV.ANCH[f"blk_{k}_{i}"] = IV.ANCH["m_ref"]
    for k, i in (("du", 5), ("dfm", 5), ("lite", 3)):
        IV.ANCH[f"blk_{k}_{i}"] = IV.ANCH["m_map"]
    where = {sl.shapes._spTree: sl for sl in prs.slides}
    for sh, key in IV.LINKS:                                   # a block that no slide explains leads to its block diagram
        to = IV.ANCH.get(key) or IV.ANCH[f"flow_{key.split('_')[1]}"]
        if where[sh._element.getparent()] is not to:
            sh.click_action.target_slide = to
    for sl in prs.slides:                                     # table cells and boxes too: this deck's words
        for tf in IV._frames(sl.shapes):
            for p in tf.paragraphs:
                for r in p.runs:
                    r.text = fix(r.text)
    hits, n = IV._san_pass(prs)
    assert not hits, "leaks:\n" + "\n".join(map(str, hits[:40]))
    print(f"leak check: {n} strings, 0 hits")
    D.pptx_runs.run_level_fonts(prs)
    out = OUT
    if (OUT.parent / f"~${OUT.name}").exists():
        out = IV.FIGD / OUT.name
        print(f"{OUT.name} is open: writing {out}")
    prs.save(out)
    print(f"SAVED {out} ({len(prs.slides)} slides)")
    for q in FRAMED:
        print("FRAME", *q)
    for a, _ in PT.WORDING:
        if a not in USED:
            print("UNUSED wording rule:", a)
    odd = set(FRAME) - {q[1] for q in FRAMED} - {k for k, i in FRAME.items() if i == 0}
    assert not odd, f"no such slide in FRAME: {odd}"
    bad, long = check(prs)
    for q in bad:
        print("WORDS", q)
    for q in long:
        print("LONG", q)
    for q in D.NOFIT:
        print("NOFIT", q)
    for q in D.LOG + A.SCALE_LOG:
        print("LAYOUT", q)
    assert not bad and not D.NOFIT, f"{len(bad)} wording findings, {len(D.NOFIT)} things do not fit"


def map_text(S):
    """The MAP fit's idea and example slides, in the form of the student decks' specs."""
    l, dfm, du = PR.DD["lite"], PR.D["dfm"], PR.DD["du"]
    err = lambda v: "° and ".join(f"{q:.1f}" for q in np.abs(np.sort(v) - np.sort(PR.D["gt2"]))) + "°"
    pairs = [(dfm["mu"], dfm["est"]), (l["mu"], l["est"]), (du["raw"], du["est"])]
    gt = np.sort(PR.D["gt2"])
    assert sum(int((np.abs(np.sort(b) - gt) < np.abs(np.sort(a) - gt)).sum()) for a, b in pairs) == 5
    row = lambda name, a, b: [name, PR.degs(np.sort(a)), err(a), PR.degs(np.sort(b)), err(b)]
    return dict(
        idea=("dfm_dec", "DoAFormer's angles with their width, and the final angles, two-path scene.", []),
        paper=[("Source:", "our own last step. It uses Bayes' rule: belief times fit."),
               ("Problem:", "a network places angles a little off. A plain fit to the data can jump to a wrong pair."),
               ("Idea:", "combine both. The final angles must fit the data and stay near the first estimate."),
               ("How sure?", "a network that gives a width says how far each angle may move. Else we use one constant width."),
               ("Used after:", "DoAFormer, DoAFormer-Lite and DU-MFOCUSS. The dropped DoA-Swin used it too.")],
        example=dict(rows=[["First estimate", "Its angles", "Its errors", "Final angles", "Final errors"],
                           row("DoAFormer", dfm["mu"], dfm["est"]), row("DoAFormer-Lite", l["mu"], l["est"]), row("DU-MFOCUSS", du["raw"], du["est"])],
                     notes=[("Read:", "five of the six errors shrink."), ("Trust β:", f"{l['beta']:.2f} for DoAFormer-Lite, because the two signals are alike."),
                            ("Truth:", f"{PR.degs(np.sort(PR.D['gt2']))}.")]),
        verdict=dict(remember=["The first estimate finds the region; the data place the angle.", "Two prices: one for a bad fit, one for moving away.",
                               "Without the second price, noise can win."]), steps=[], pseudo=[])


if __name__ == "__main__":
    main()
