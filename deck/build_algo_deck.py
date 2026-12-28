"""The algorithm deck, block by block (Task 62, 2026-12-07).

The user: "Make also a presentation that shows the latest versions of all algorithms and explains exactly why we chose
each block of each algo. We would like in this presentation a block diagram for each algorithm and a slide for each
block that demonstrates with latex equation and an example plot how the block works."

Structure (the design-presentation skill): per algorithm a block diagram first, then one slide per block (the block's
equations typeset by LaTeX, its real output on a stated bench scene from deck/algo_deck_figures.py, a symbol legend,
and bullets: what it does, its input and output, and why the block is there), then the pseudocode with each step's
purpose. Every equation, legend and pseudocode table is real LaTeX (matplotlib usetex). The "why" bullets quote the
bench (eval_150.json and its traces) and the dev-scene decisions (the JSON files named in each slide's notes).

    python deck/build_algo_deck.py [section keys ...]     (no keys: the whole deck)
    -> G:/My Drive/DOA_AI/DOA_Algorithms_Block_by_Block.pptx
"""
import sys, re, json, hashlib, inspect
from pathlib import Path
REPO = Path(r"C:/GitHub/DUNCS")
for p in (str(REPO), str(REPO / "deck")):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
import build_deck as B
import pptx_runs
from doa_scenes import gospa_sets
from src.methods_pack.hof_doa import HofDOA

OUT = Path(r"G:/My Drive/DOA_AI/DOA_Algorithms_Block_by_Block.pptx")
RES = REPO / "data/simulations/results"
FIGS = REPO / "data/simulations/Plots/algo"
TEX = FIGS / "tex"
TEX.mkdir(parents=True, exist_ok=True)
FJ = json.loads((RES / "algo_deck_figures.json").read_text(encoding="utf-8"))
VALS, META = FJ["values"], FJ["meta"]
E150 = json.loads((RES / "eval_150.json").read_text(encoding="utf-8"))
CELLS = E150["cells"]
TR = np.load(RES / "eval_150_traces.npz")
_E_SRC = (REPO / "deck/eval_150.py").read_text(encoding="utf-8")
COLS = [c[0] for c in __import__("ast").literal_eval(re.search(r"^COLUMNS\s*=\s*(\[.*\])", _E_SRC, re.M).group(1))]
PAIRS = ("reuse15", "reuse25", "multipath15", "multipath25")
SCENS = ("single",) + PAIRS
HD = {k: p.default for k, p in inspect.signature(HofDOA.__init__).parameters.items()}
_pr = 10 ** (HD["prune_gamma_th_db"] / 20)                 # HofDOA: db2mag(pgThMin_dB)
PRUNE_TXT = rf"{_pr / 10 ** np.floor(np.log10(_pr)):.1f}\times10^{{{int(np.floor(np.log10(_pr)))}}}"

# ---------------------------------------------------------------- layout [in] and type sizes [pt]
TEX_DPI = 220
EQ_PT, LEG_PT, PSEUDO_PT, LABEL_PT = 20, 12, 12, 14
BUL_PT, CAP_PT = 14, 11
LX, LW, RX, RW = 0.4, 6.15, 6.8, 6.15        # left column (equations, bullets) and right column (plot, legend)
TOP = 0.98                                     # first content row under the title band
BOTTOM = 7.38
MIN_SCALE = 0.72                               # a LaTeX image shrunk below this to fit is reported (fix the content)
GOOD_SCALE = 0.85                              # a legend layout at this scale or more is taken (largest plot first)
LEGEND_SPILL = None                            # (slide, keys, ex, regions): set by a deck whose block legends continue
                                               # on the next slide instead of shrinking below MIN_SCALE (interview, Full)
PLOT_H = (3.45, 3.1, 2.8, 2.6)                 # block-slide plot heights tried, tallest first, to make legend room
LEG_MIN_REGION = 0.6                           # a free region lower than this holds no legend part
LEG_SPLIT_SHIFT = 2                            # rows moved either way from the even split, when splitting a legend
LEG_GAP = 0.25                                 # between side-by-side legend parts
PSEUDO_W = B.SLIDE_W - 2 * LX                  # the pseudocode table's width when its legend goes below it
LEG_FIXED_CM = 5.4                             # legend width besides the meaning column (symbol, units, column gaps)
LEG_MIN_MEANING_CM = 3.0                       # the meaning column is never narrower than this
SCALE_LOG = []

# ---------------------------------------------------------------- the deck's symbols: one meaning each, deck-wide
SECTIONS = ["ml", "ml2d", "mlap", "ref", "music", "mfocuss", "mft", "iaa", "du", "ssn", "dfm", "lite"]   # the deck's order
sec = lambda k: SECTIONS.index(k) + 1                                    # a section's number, for cross-references

SYM = {
    "X": (r"\mathbf X", r"snapshot matrix, one column per snapshot", "--"),
    "xt": (r"\mathbf x_t", r"snapshot $t$: column $t$ of $\mathbf X$", "--"),
    "N": ("N", "array elements", "--"),
    "T": ("T", "snapshots per scene", "--"),
    "M": ("M", "number of sources, given to every method", "--"),
    "R": (r"\hat{\mathbf R}", r"sample covariance $\tfrac1T\mathbf X\mathbf X^H$", "--"),
    "a": (r"\mathbf a(\theta)", r"steering vector at azimuth $\theta$, from the recorded 150-MHz pattern", "--"),
    "A": (r"\mathbf A(\boldsymbol\theta)", r"steering matrix $[\mathbf a(\theta_1)\ \cdots\ \mathbf a(\theta_M)]$", "--"),
    "PA": (r"\mathbf P_A", r"projector onto the columns of $\mathbf A$: $\mathbf A(\mathbf A^H\mathbf A)^{-1}\mathbf A^H$", "--"),
    "Pp": (r"\mathbf P_A^{\perp}", r"projector orthogonal to them: $\mathbf I-\mathbf P_A$", "--"),
    "theta": (r"\theta", "azimuth", "deg"),
    "thv": (r"\boldsymbol\theta", r"a set of $M$ azimuths $(\theta_1,\dots,\theta_M)$", "deg"),
    "that": (r"\hat\theta_m", r"estimated azimuth of source $m$", "deg"),
    "thatv": (r"\hat{\boldsymbol\theta}", "the algorithm's estimates (its output)", "deg"),
    "tstar": (r"\theta^\ast", "true azimuth of a source (dashed lines in the plots)", "deg"),
    "m": ("m", "source index", "--"),
    "g": ("g", "dictionary atom index", "--"),
    "G": ("G", r"dictionary atoms: $-85^\circ$ to $85^\circ$ in $0.1^\circ$ steps", "--"),
    "thg": (r"\theta_g", r"azimuth of atom $g$", "deg"),
    "ag": (r"\tilde{\mathbf a}_g", r"unit-norm steering vector of atom $g$", "--"),
    "lamz": (r"\lambda_0", r"MFOCUSS's $\lambda$: Hof's trained $\lambda$ rule (one source), a fixed value (pairs)", "--"),
    "rule": (r"\operatorname{rule}", r"Hof's deployed $\lambda$ rule: a depth-2 tree on $c_\nu$ and $\delta_1$ (2026-11-23)", "--"),
    "cnu": (r"c_\nu", r"noise-floor CV: std over mean of $\nu_2,\dots,\nu_N$ (Hof's noiseFloorCV)", "--"),
    "dom1": (r"\delta_1", r"top-eigenvalue dominance $\nu_1/\sum_j\nu_j$ (Hof's topEigDominance)", "--"),
    "bpk": (r"\beta_{\mathrm{pk}}", r"peak-to-mean beam power, $\max_g b_g/\operatorname{mean}_g b_g$ (Hof's peakBeamRatio)", "--"),
    "bgm": (r"b_g", r"beam power at atom $g$: $\tfrac1T\sum_t|\tilde{\mathbf a}_g^H\mathbf x_t|^2$", "power"),
    "fvec": (r"\mathbf f", r"the scene's 7 data features (Hof's pre-DF features that change with the data)", "--"),
    "ftil": (r"\tilde{\mathbf f}", r"standardized features: $(\mathbf f-\text{mean})/\text{std}$ over training, clipped at $\pm5$", "--"),
    "lphat": (r"\hat\lambda,\ \hat p", r"MFOCUSS tuned's per-scene $\lambda$ and $p$, used in every layer", "--"),
    "leaf": (r"\mathcal L(\mathbf f)", r"the tree's leaf the features reach; it stores one grid pair $(\lambda,p)$", "--"),
    "W12": (r"\mathbf W_1,\mathbf b_1,\mathbf W_2,\mathbf b_2", r"the net's weights: 7 features, 16 tanh units, 2 outputs", "--"),
    "onet": (r"o_1,\ o_2", r"the net's two outputs", "--"),
    "lu": (r"l_j,\ u_j", r"the grid's least and largest $\operatorname{logit}\lambda$ ($j=1$) and $\operatorname{logit}p$ ($j=2$)", "--"),
    "sigf": (r"\operatorname{sig}(u)", r"logistic function $1/(1+e^{-u})$", "--"),
    "GOS": (r"\operatorname{GOSPA}", r"the bench's set error: matched angle errors and misses, $c=10^\circ$, $p=2$", "deg"),
    "zn": (r"\mathbf z_n", r"token $n$: covariance row $n$ ($n\le N$) or snapshot $t$ ($n=N+t$), as $[\operatorname{Re}\ \operatorname{Im}]$", "--"),
    "fro": (r"\lVert\cdot\rVert_F", "Frobenius norm: root of the summed squared magnitudes", "--"),
    "xr": ("x", "any real activation inside the CNN", "--"),
    "at": (r"\tilde{\mathbf a}(\theta)", r"unit-norm steering vector at azimuth $\theta$", "--"),
    "Ad": (r"\tilde{\mathbf A}", r"dictionary: the $G$ unit-norm atoms as columns", "--"),
    "s": (r"s(\theta)", r"beamscan power: the one-source ML spectrum", "power"),
    "dmin": (r"\delta_{\min}", r"least spacing of two reported angles (Hof's \texttt{minDistDoaCluster})", "deg"),
    "Th70": (r"\Theta_{70}", r"ML search grid: $-70^\circ$ to $70^\circ$ in $0.1^\circ$ steps", "--"),
    "F": (r"F(\theta_1,\theta_2)", r"joint fit $\operatorname{tr}[\mathbf P_A\hat{\mathbf R}]$ of the pair $\theta_1,\theta_2$", "power"),
    "fm": (r"f_m(\theta)", r"1-D fit of source $m$ at $\theta$, the other angles projected out", "power"),
    "Pm": (r"\mathbf P^{\perp}_{\bar m}", r"projector orthogonal to the steering vectors of all angles but $m$", "--"),
    "En": (r"\mathbf E_n", r"noise eigenvectors: the $N-M$ of smallest eigenvalue", "--"),
    "nu": (r"\nu_i", r"eigenvalue $i$ of $\hat{\mathbf R}$, largest first", "power"),
    "SMU": (r"S_{\mathrm{MU}}(\theta)", "MUSIC spectrum, shifted to the beamscan's peak level", "dB"),
    "SMF": (r"S_{\mathrm{MF}}(\theta_g)", "MFOCUSS power spectrum", "dB"),
    "SIAA": (r"S_{\mathrm{IAA}}(\theta)", "IAA spectrum, shifted to the beamscan's peak level", "dB"),
    "eta": (r"\eta_g", r"IAA power estimate of atom $g$", "power"),
    "Reta": (r"\mathbf R_\eta", r"covariance the current IAA powers predict: $\tilde{\mathbf A}\operatorname{diag}(\eta_g)\tilde{\mathbf A}^H$",
             "--"),
    "deta": (r"\Delta\eta_g", r"change of $\eta_g$ in one IAA pass", "power"),
    "pinvop": (r"(\cdot)^{+}", "Moore–Penrose pseudo-inverse", "--"),
    "gamma": (r"\gamma_g", r"MFOCUSS weight of atom $g$", "--"),
    "k": ("k", "MFOCUSS layer (iteration)", "--"),
    "K": ("K", "MFOCUSS layers at most", "--"),
    "lam": (r"\lambda_k", r"MFOCUSS regularisation in layer $k$", "--"),
    "p": (r"p_k", r"MFOCUSS diversity exponent in layer $k$", "--"),
    "Bm": (r"\mathbf B", r"MFOCUSS source estimate: one row per atom, $G\times T$", "--"),
    "c": ("c", r"input scale $15/\sqrt{\operatorname{mean}_{n,t}|X_{nt}|^2}$", "--"),
    "I": (r"\mathcal I", rf"atoms kept: $\gamma_g>10^{{{HD['prune_gamma_th_db']:g}/20}}\approx{PRUNE_TXT}$", "--"),
    "Dg": (r"\mathbf D", r"$\operatorname{diag}(\sqrt{\gamma_g})$ over the kept atoms", "--"),
    "UV": (r"\mathbf U,\,\mathbf V", r"singular vectors of $\tilde{\mathbf A}_{\mathcal I}\mathbf D$", "--"),
    "vs": (r"\varsigma_i", "its singular values", "--"),
    "om": (r"\omega_i", "per-singular-value weight of the update", "--"),
    "Xi": (r"\boldsymbol\Xi", r"MFOCUSS update matrix", "--"),
    "H": ("H", "eigen-entropy of the scaled covariance", "nats"),
    "q": (r"q_i", r"eigenvalue share $\nu_i/\sum_j\nu_j$ (of the scaled covariance)", "--"),
    "lam0": (r"\lambda^0_k,\ p^0_k", r"DU's anchor: MFOCUSS tuned's $(\hat\lambda,\hat p)$ in every layer $k$", "--"),
    "dlam": (r"\Delta^{\lambda}_k,\ \Delta^{p}_k", r"DU's learned log-odds shifts on $\lambda$ and $p$ in layer $k$", "--"),
    "dmax": (r"\Delta_{\max}", r"bound on $|\Delta_k|$: keeps $\lambda_k,p_k$ strictly inside $(0,1)$", "--"),
    "logit": (r"\operatorname{logit}v", r"$\ln\frac{v}{1-v}$: maps $(0,1)$ onto the real line", "--"),
    "vth": (r"\vartheta_b", r"learned cosine coefficients, $b=0,\dots,5$ (one set per shift)", "--"),
    "thraw": (r"\hat{\boldsymbol\theta}^{\mathrm{raw}}", "DU's own output", "deg"),
    "thref": (r"\hat{\boldsymbol\theta}^{\mathrm{ref}}", "its count-aware ML refinement", "deg"),
    "rho": (r"\rho", r"pair coherence: $|$correlation$|$ of the two least-squares source waveforms", "--"),
    "w": (r"w(\rho)", "weight of the fit against the squared move", r"deg$^2$"),
    "WW": (r"W_{\mathrm{inc}},\,W_{\mathrm{coh}}", r"$w$ at $\rho=0$ and at $\rho=1$", r"deg$^2$"),
    "Cset": (r"\mathcal C", r"candidates: grid pairs ($>3^\circ$ apart) within $\pm6^\circ$ of DU's angles, DU's pair, its refinement", "--"),
    "Xb": (r"\bar{\mathbf X}", r"$\mathbf X$ scaled to unit mean power", "--"),
    "Rb": (r"\bar{\mathbf R}", r"$\tfrac1T\bar{\mathbf X}\bar{\mathbf X}^H$", "--"),
    "Y": (r"\mathbf y_t", r"centred snapshot $\bar{\mathbf x}_t-\operatorname{mean}_t\bar{\mathbf x}_t$", "--"),
    "Ri": (r"\mathbf R_\ell", r"lag-$\ell$ covariance of the centred snapshots", "--"),
    "tau": (r"\tau", "lags fed to the CNN", "--"),
    "Cn": (r"\mathbf C", r"CNN output: an $N\times N$ complex matrix, spectral norm 1", "--"),
    "r": ("r", "learned weight of the CNN term", "--"),
    "Rz": (r"\mathbf R_z", "surrogate covariance read out by MUSIC", "--"),
    "SSN": (r"S_{\mathrm{SN}}(\theta)", r"SubspaceNet's MUSIC spectrum of $\mathbf R_z$", "dB"),
    "Z": (r"\mathbf Z", r"input tokens: $N$ covariance rows, then $T$ snapshots", "--"),
    "Hm": (r"\mathbf H", "encoder output (the memory), one row per token", "--"),
    "d": ("d", "model width", "--"),
    "qm": (r"\mathbf q_m", r"learned query of source $m$", "--"),
    "dm": (r"\mathbf d_m", r"decoder output of source $m$", "--"),
    "mu": (r"\mu_m", r"network's angle of source $m$", "deg"),
    "sig": (r"\sigma_m", r"network's uncertainty of source $m$", "deg"),
    "beta": (r"\beta", "weight of the likelihood in the MAP cost", "--"),
    "bb": (r"\beta_{\mathrm{inc}},\,\beta_{\mathrm{coh}}", r"$\beta$ at $\rho=0$ and at $\rho=1$ (tuned on validation)", "--"),
    "bs": (r"\beta_{\mathrm{single}}", r"$\beta$ for one source", "--"),
    "kap": (r"\kappa", r"search only within $\kappa\sigma_m$ of $\mu_m$", "--"),
    "i": ("i", "index of an eigenvalue or singular value, largest first", "--"),
    "e": (r"\mathbf e_i", r"eigenvector of $\nu_i$", "--"),
    "smm": (r"s_{\min},\,s_{\max}", "least and largest beamscan power", "power"),
    "Slin": (r"S^{\mathrm{lin}}", r"MUSIC spectrum in linear power, $10^{S_{\mathrm{MU}}/10}$", "power"),
    "fp": (r"\operatorname{findpeaks}_M^{\delta}", r"MATLAB findpeaks: the $M$ largest local maxima, $\delta$ apart", "--"),
    "pick": (r"\operatorname{pick}", "ML-AP's pick rule (section " + str(sec("mlap")) + r", block 2)", "--"),
    "climb": (r"\operatorname{climb}", "walk uphill to the lobe top (section " + str(sec("ref")) + r", block 3)", "--"),
    "MLAP": (r"\operatorname{ML\text{-}AP}", "alternating-projection ML (section " + str(sec("mlap")) + r")", "--"),
    "mlrc": (r"\operatorname{ml\_refine\_count}", "the count-aware ML refinement (section " + str(sec("ref")) + r")", "--"),
    "ell": (r"\ell", "lag index", "--"),
    "LN": (r"\operatorname{LN}", "layer normalisation", "--"),
    "MHA": (r"\operatorname{MHA}", "multi-head self-attention, 4 heads", "--"),
    "FFN": (r"\operatorname{FFN}", r"two-layer feed-forward net, width $2d$", "--"),
    "AR": (r"\operatorname{AR}", "anti-rectifier: both signs through a ReLU", "--"),
    "CNN": (r"\operatorname{CNN}", "3 convolutions, then 3 deconvolutions (16-32-64 channels)", "--"),
    "Pls": (r"\mathbf P", r"least-squares source covariance $\mathbf A^{+}\hat{\mathbf R}\mathbf A^{+H}$", "--"),
}


# ---------------------------------------------------------------- LaTeX to PNG (usetex), cached
plt.rcParams.update({"text.usetex": True,
                     "text.latex.preamble": r"\usepackage{amsmath,amssymb,bm,array}"})


def tex_png(s, pt):
    key = hashlib.md5(f"{s}|{pt}|{TEX_DPI}".encode()).hexdigest()[:16]
    out = TEX / f"t_{key}.png"
    if not out.exists():
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, s, fontsize=pt, color="#1C2129")
        fig.savefig(out, dpi=TEX_DPI, bbox_inches="tight", pad_inches=0.03, transparent=True)
        plt.close(fig)
    return out


def place(sl, png, x, y, maxw, maxh=None, what=""):
    """A LaTeX image at its natural size (its type size as rendered), shrunk only to fit maxw x maxh."""
    with Image.open(png) as im:
        w, h = im.size[0] / TEX_DPI, im.size[1] / TEX_DPI
    f = min(1.0, maxw / w, (maxh / h) if maxh else 1.0)
    if f < MIN_SCALE:
        SCALE_LOG.append(f"slide {len(B.prs.slides)} {what}: scaled to {f:.2f} (natural {w:.2f} x {h:.2f} in)")
    sl.shapes.add_picture(str(png), Inches(x), Inches(y), Inches(w * f), Inches(h * f))
    return w * f, h * f


def mval(v):
    """An example value as LaTeX text: every token holding math (^, \\ or _) outside $...$ goes into math mode."""
    v = str(v).replace("→", r"$\to$").replace("−", "-")
    out = []
    for part in re.split(r"(\$[^$]*\$)", v):
        if len(part) > 1 and part.startswith("$") and part.endswith("$"):
            out.append(part)
        else:
            part = part.replace(r"\,", " ")                    # a thin space in text: a plain space
            part = re.sub(r"[^\s,;()$]*[\^\\_][^\s,;()$]*", lambda m: f"${m.group(0)}$", part)
            out.append(re.sub(r"(?<!\\)%", r"\\%", part))
    return "".join(out)


def legend_tex(keys, ex, meaning_cm=6.6, ex_cm=3.4, ex_col=True):
    """ex_col=False: no 'In the example' column (pseudocode slides, which show no example values)."""
    if ex_col:
        head = (rf"\begin{{tabular}}{{>{{$}}l<{{$}} >{{\raggedright\arraybackslash}}p{{{meaning_cm}cm}} l "
                rf">{{\raggedright\arraybackslash}}p{{{ex_cm}cm}}}}"
                r"\textbf{Symbol} & \textbf{Meaning} & \textbf{Units} & \textbf{In the example} \\ \hline ")
    else:
        head = (rf"\begin{{tabular}}{{>{{$}}l<{{$}} >{{\raggedright\arraybackslash}}p{{{meaning_cm}cm}} l}}"
                r"\textbf{Symbol} & \textbf{Meaning} & \textbf{Units} \\ \hline ")
    rows = []
    for k in keys:
        sym, mean, unit = SYM[k]
        rows.append(rf"{sym} & {mean} & {unit}" + (rf" & {mval(ex.get(k, '--'))}" if ex_col else "") + r" \\ ")
    return head + " ".join(rows) + r"\end{tabular}"


def legend(sl, keys, ex, x, y, maxw, maxh, **kw):
    return place(sl, tex_png(legend_tex(keys, ex, **kw), LEG_PT), x, y, maxw, maxh, what="legend")


def tex_size(png):
    with Image.open(png) as im:
        return im.size[0] / TEX_DPI, im.size[1] / TEX_DPI


def legend_split(keys, ex, regions, **kw):
    """The legend's rows split in order over regions [(x, y, w, h)], each part its own table with a header.
    Tries the splits near an even share of the regions' heights; returns (worst part's scale, [(png, region)])
    for the best one. A part's scale is min(1, fit to its region)."""
    n, R = len(keys), len(regions)
    if R > n or min(r[3] for r in regions) < LEG_MIN_REGION:
        return 0.0, []
    hs = np.array([r[3] for r in regions])
    base = np.maximum(1, np.round(n * hs / hs.sum()).astype(int))
    base[-1] = n - base[:-1].sum()
    tries = [base] if R == 1 else [base + d * np.eye(R, dtype=int)[0] - d * np.eye(R, dtype=int)[-1]
                                   for d in range(-LEG_SPLIT_SHIFT, LEG_SPLIT_SHIFT + 1)]
    best = (0.0, [])
    for cnt in tries:
        if cnt.min() < 1:
            continue
        cuts = np.concatenate([[0], np.cumsum(cnt)])
        parts, worst = [], 1.0
        for r, a, b in zip(regions, cuts[:-1], cuts[1:]):
            png = tex_png(legend_tex(keys[a:b], ex, **kw), LEG_PT)
            w, h = tex_size(png)
            worst = min(worst, r[2] / w, r[3] / h)
            parts.append((png, r))
        if worst > best[0] + 1e-9:
            best = (min(worst, 1.0), parts)
    return best


def place_legend(sl, parts):
    for png, (x, y, w, h) in parts:
        place(sl, png, x, y, w, h, what="legend")


# ---------------------------------------------------------------- bench evidence
def g4(s, c, m):
    return CELLS[f"{s}|{c}|{m}"][4]


def mean_g(m, scens=PAIRS):
    return float(np.mean([g4(s, c, m) for s in scens for c in COLS]))


def words(a, b, scens=SCENS):
    ws = [B._pair_word(s, c, a, b) for s in scens for c in COLS]
    n = {w: ws.count(w) for w in ("beats", "ties with", "trails")}
    return f"beats/ties/trails {n['beats']}/{n['ties with']}/{n['trails']} of {len(ws)} cells"


def short_pct(m, scens=PAIRS, want=2):
    n = [np.sum(np.isfinite(TR[f"{s}__{c.replace(chr(0x2192), '-to-')}____est__{m}"]), axis=1) for s in scens for c in COLS]
    n = np.concatenate(n)
    return 100.0 * float(np.mean(n < want))


def none_pct(m, scens=("single",)):
    return short_pct(m, scens, want=1)


def J(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def loc(rel, name):
    """file:line of a def/class/constant, or of a keyword argument in a signature, read from the source (never typed
    by hand)."""
    lines = (REPO / rel).read_text(encoding="utf-8").splitlines()
    pat = re.compile(rf"^\s*(def|class)\s+{re.escape(name)}\b|^\s*{re.escape(name)}\s*[=:]")
    for i, l in enumerate(lines, 1):
        if pat.search(l):
            return f"{rel}:{i}"
    raise KeyError(f"{name} not in {rel}")


EV, HF, SN, MU = "deck/eval_150.py", "src/methods_pack/hof_doa.py", "src/models_pack/subspacenet.py", "src/methods_pack/music.py"
DF, LT, DUF = "src/models_pack/doa_former.py", "src/models_pack/doa_former_lite.py", "src/models_pack/du_hof_mfocuss.py"
FG = "deck/algo_deck_figures.py"


def scene_txt(which):
    if which == "single":
        m = META["single"]
        return (f"Scene: one source, Synth→Synth, bench seed {m['seed']}, SNR {m['snr_db']:.1f} dB; "
                f"truth {m['gt'][0]:.1f}°")
    if which == "pair":
        m = META["pair"]
        return (f"Scene: multipath ≥15°, Synth→Synth, bench seed {m['seed']}, SNR {m['snr_db']:.1f} dB; "
                f"truth {m['gt'][0]:.1f}°, {m['gt'][1]:.1f}°")
    if which == "both":
        return scene_txt("single").replace("Scene: ", "Left: ") + ". " + scene_txt("pair").replace("Scene: ", "Right: ")
    return which


def gt_txt(which):
    return ", ".join(rf"{t:.1f}^\circ" for t in META[which]["gt"])


# ---------------------------------------------------------------- slide primitives
COL_TEXT, COL_SUB = B.COL_TEXT, B.COL_SUB


def text(sl, x, y, w, h, s, size=BUL_PT, color=None, bold=False, align=PP_ALIGN.LEFT):
    return B._add_text(sl, x, y, w, h, s, size=size, color=color or COL_TEXT, bold=bold, align=align)


def bul_need(w, items, size=BUL_PT):
    """The bullets' height [in], estimated from their length (it errs high, so what goes below them is clear)."""
    lines = 0
    for it in items:
        lead, body = it if isinstance(it, tuple) else ("", it)
        lines += max(1, -(-len("•  " + (lead + " " if lead else "") + body) // int(w * 1.85 * 72 / size)))
    return lines * size * 1.2 / 72 + len(items) * 5 / 72


def bullets(sl, x, y, w, h, items, size=BUL_PT):
    """Bullets at a fixed size, each '(lead, text)': the lead in bold."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        lead, body = it if isinstance(it, tuple) else ("", it)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(5)
        r0 = p.add_run()
        r0.text = "•  " + (lead + " " if lead else "")
        r0.font.bold = bool(lead); r0.font.size = Pt(size); r0.font.color.rgb = COL_TEXT
        r1 = p.add_run()
        r1.text = body
        r1.font.size = Pt(size); r1.font.color.rgb = COL_TEXT
    need = bul_need(w, items, size)
    if need > h + 0.05:
        SCALE_LOG.append(f"bullets may overflow ({need:.2f} > {h:.2f} in): {items[0] if items else ''}"[:160])
    return tb


def notes(sl, s):
    sl.notes_slide.notes_text_frame.text = s


def slide(title, theme, subtitle=None):
    return B.add_blank(title, theme=theme, subtitle=subtitle)


# ---------------------------------------------------------------- the three slide kinds
def diagram_slide(no, alg):
    n = len(alg["blocks"])
    sl = slide(f"{no}. {alg['name']}: block diagram", alg["theme"], alg["sub"])
    col = B.THEMES[alg["theme"]][1]
    y, h = 2.0, 1.25
    in_png, out_png = tex_png(alg["inp"], LABEL_PT + 2), tex_png(alg["out"], LABEL_PT + 2)
    with Image.open(in_png) as im:
        wi = im.size[0] / TEX_DPI
    with Image.open(out_png) as im:
        wo = im.size[0] / TEX_DPI
    x0, x1 = 0.35 + wi + 0.45, B.SLIDE_W - 0.35 - wo - 0.45
    gap = 0.42
    bw = (x1 - x0 - gap * (n - 1)) / n
    place(sl, in_png, 0.35, y + h / 2 - 0.2, 2.0, what="diagram input")
    B._arrow(sl, 0.35 + wi + 0.05, y + h / 2, x0 - 0.03, y + h / 2, col)
    for i, b in enumerate(alg["blocks"]):
        bx = x0 + i * (bw + gap)
        B._box(sl, bx, y, bw, h, f"{i + 1}\n{b['title']}", col, size=13, bold=True)
        if i < n - 1:
            B._arrow(sl, bx + bw + 0.02, y + h / 2, bx + bw + gap - 0.02, y + h / 2, col)
        if b.get("arrow"):                       # the data this block hands on, under its outgoing arrow
            lab = tex_png(b["arrow"], LABEL_PT - 2)
            with Image.open(lab) as im:
                lw = min(im.size[0] / TEX_DPI, bw + gap - 0.1)
            cx = bx + bw + gap / 2 if i < n - 1 else x1 + 0.22
            place(sl, lab, cx - lw / 2, y + h + 0.1, bw + gap - 0.1, what=f"arrow label {b['title']}")
    B._arrow(sl, x1 + 0.03, y + h / 2, x1 + 0.42, y + h / 2, col)
    place(sl, out_png, x1 + 0.45, y + h / 2 - 0.2, 2.0, what="diagram output")
    bullets(sl, LX, 4.05, 6.2, 3.2, alg["intro"])
    legend(sl, alg["diag_syms"], alg.get("diag_ex", {}), 6.85, 4.0, 6.1, 3.3)
    notes(sl, alg["notes"])
    return sl


def block_slide(no, alg, i):
    b = alg["blocks"][i]
    n = len(alg["blocks"])
    sl = slide(f"{no}.{i + 1}  {b['title']}", alg["theme"], f"{alg['name']} · block {i + 1} of {n}")
    y = TOP + 0.05
    for eq in b["eqs"]:
        _, h = place(sl, tex_png(eq, EQ_PT), LX, y, LW, what=f"{alg['key']} {i + 1} equation")
        y += h + 0.12
    items = [("Does:", b["does"]), ("In → out:", b["io"])] + [("Why:", w) for w in b["why"]] \
        + ([("Helps with:", b["helps"])] if b.get("helps") else [])     # set by the interview deck (Task 75)
    bullets(sl, LX, y + 0.08, LW, BOTTOM - y - 0.08, items)
    png = FIGS / f"{b['fig']}.png"
    with Image.open(png) as im:
        asp = im.size[1] / im.size[0]
    # The legend goes under the plot; if it would shrink below GOOD_SCALE there, its rows continue under the
    # bullets, and the plot is shortened (tallest of PLOT_H first) until the legend reads at GOOD_SCALE.
    ly_left = y + 0.08 + bul_need(LW, items) + 0.12
    best = None
    for ph_max in PLOT_H:
        ph = min(RW * asp, ph_max)
        ly = TOP + ph + 0.5
        for regs in ([(RX, ly, RW, BOTTOM - ly)], [(LX, ly_left, LW, BOTTOM - ly_left), (RX, ly, RW, BOTTOM - ly)]):
            s, parts = legend_split(b["syms"], b.get("ex", {}), regs)
            if best is None or s > best[0] + 1e-9:
                best = (s, ph, parts, regs)
            if s >= GOOD_SCALE:
                break
        if best[0] >= GOOD_SCALE:
            break
    s, ph, parts, regs = best
    pw = ph / asp
    sl.shapes.add_picture(str(png), Inches(RX + (RW - pw) / 2), Inches(TOP), Inches(pw), Inches(ph))
    text(sl, RX, TOP + ph + 0.02, RW, 0.45, scene_txt(b["scene"]), size=CAP_PT, color=COL_SUB)
    if s < MIN_SCALE and LEGEND_SPILL:
        LEGEND_SPILL(sl, b["syms"], b.get("ex", {}), regs)
    else:
        place_legend(sl, parts)
    notes(sl, f"Code: {b['code']}\nPlot: {FG} -> {b['fig']}.png (the code run on the stated scene).\n"
              + scene_txt(b["scene"]) + ("\n" + b["note"] if b.get("note") else ""))
    return sl


def pseudo_tex(steps):
    head = (r"\begin{tabular}{r >{\raggedright\arraybackslash}p{10.6cm} >{\raggedright\arraybackslash}p{7.4cm} c}"
            r"\textbf{\#} & \textbf{Step} & \textbf{Purpose} & \textbf{Block} \\ \hline ")
    rows = [rf"{k + 1} & {st} & {pu} & {bl} \\[2pt] " for k, (st, pu, bl, _) in enumerate(steps)]
    return head + " ".join(rows) + r"\end{tabular}"


def pseudo_slides(no, alg):
    steps = alg["pseudo"]
    parts = [steps] if len(steps) <= alg.get("pseudo_split", 99) else [steps[:alg["pseudo_split"]], steps[alg["pseudo_split"]:]]
    for j, part in enumerate(parts):
        ttl = f"{no}. {alg['name']}: pseudocode" + (f" ({j + 1} of {len(parts)})" if len(parts) > 1 else "")
        sl = slide(ttl, alg["theme"], "Numbered in the code's own order; purpose and block beside each step")
        # The legend (no example column: pseudocode has no example values) goes below the table in 1-3 parts
        # side by side, or in a column beside it; the layout whose worse scale (table or legend) is largest wins.
        tpng = tex_png(pseudo_tex(part), PSEUDO_PT)
        tw, th = tex_size(tpng)
        H = BOTTOM - TOP - 0.1
        keys = alg["pseudo_syms"]
        best = None
        for c in (1, 2, 3, 0):                            # 0: the column beside the table
            tmax = PSEUDO_W if c else 8.9
            ft = min(1.0, tmax / tw, H / th)
            if c:
                ly = TOP + 0.05 + th * ft + LEG_GAP
                cw = (PSEUDO_W - LEG_GAP * (c - 1)) / c
                regs = [(LX + k * (cw + LEG_GAP), ly, cw, BOTTOM - ly) for k in range(c)]
            else:
                cw = B.SLIDE_W - LX - 9.45
                regs = [(9.45, TOP + 0.05, cw, H)]
            mcm = max(LEG_MIN_MEANING_CM, cw * 2.54 - LEG_FIXED_CM)
            s, parts = legend_split(keys, {}, regs, meaning_cm=round(mcm, 1), ex_col=False)
            score = min(ft, s)
            if best is None or score > best[0] + 1e-9:
                best = (score, tmax, parts)
        _, tmax, parts = best
        _, h = place(sl, tpng, LX, TOP + 0.05, tmax, H, what=f"{alg['key']} pseudocode")
        place_legend(sl, parts)
        off = 0 if j == 0 else len(parts[0])
        notes(sl, "Functions, step by step:\n" + "\n".join(f"{off + k + 1}. {fn}" for k, (_, _, _, fn) in enumerate(part)))


# ================================================================ content
# Each algorithm: name, the bench row it is, theme, its input/output labels, intro bullets and diagram legend,
# blocks (title, arrow = the data it hands on, equations, bullets, legend symbols and example values, figure, code),
# and its pseudocode (step, purpose, block, function).
V = lambda fig, k: VALS[fig][k]
DEG = lambda v: rf"{v:.1f}^\circ"
mfl = J("mf_pair_lambda_scan_dec07.json")
hof_par = J("hof_parity.json")
mfilt = J("music_filter.json")
apchk = J("ml_ap_check.json")
edge = J("refine_edge_check_drop_edge_dec07.json") or J("refine_edge_check_drop_edge.json")
EDGE_SRC = "refine_edge_check_drop_edge_dec07.json" if J("refine_edge_check_drop_edge_dec07.json") else "refine_edge_check_drop_edge.json"
EDGE_ROWS = ("MUSIC", "MFOCUSS", "IAA")          # the rows whose refinement drops edge angles (DU keeps them)


def edge_why():
    """The edge drop's dev record, counted from EDGE_SRC: pooled sets beaten and trailed by the three rows."""
    if not edge:
        return "Dev check pending."
    r = edge["rows"]
    b, t = (sum(r[m][k] for m in EDGE_ROWS) for k in ("beats", "trails"))
    n = sum(len(r[m]["words"]) for m in EDGE_ROWS)
    tr = [f"{m} {100 * (r[m]['ratio'][k] - 1):+.1f} %" for m in EDGE_ROWS for k, w in r[m]["words"].items() if w == "trails"]
    return (f"Dev scenes ({EDGE_SRC.replace('.json', '')}): beats in {b} of {n} sets, trails in {t}"
            + (f" ({', '.join(tr)})." if tr else ".") + " Kept since 2026-11-23.")
duw = J("du_prior_why.json")
mf_cells = lambda key: float(np.mean([v[key] for v in mfilt["ml_cells"].values()]))
mu_cells = lambda key: float(np.mean([v[key] for v in mfilt["cells"].values()]))
IN_X, OUT_M = r"$\mathbf X$ \small($N\times T$)", r"$\hat{\boldsymbol\theta}$ \small($\le M$)"
OUT_EXACT = r"$\hat{\boldsymbol\theta}$ \small($M$, edge: fewer)"
EX0 = {"X": r"$5\times8$", "N": "5", "T": "8"}

ALGS = {}

# ---------------------------------------------------------------- 1. ML (beamscan)
ALGS["ml"] = dict(
    name="ML (beamscan)", theme="Background",
    sub="Bench row “ML (beamscan)”: Hof's cArray DOA_BF, ported exactly",
    inp=IN_X, out=OUT_M,
    intro=[("What:", "the maximum-likelihood spectrum for one source, read for its largest peaks."),
           ("Source:", "Hof's cArray, ported line by line and checked against MATLAB."),
           ("Role:", "a classical row, and the first stage of MFOCUSS and of every edge check.")],
    diag_syms=["X", "N", "T", "M", "s", "thg", "G", "thatv"], diag_ex=dict(EX0, M="1 or 2", G="1701"),
    notes=f"eval_150.ml_doa ({loc(EV, 'ml_doa')}) -> HofDOA.ml ({loc(HF, 'ml')}).",
    blocks=[
        dict(title="Beamscan spectrum", arrow=r"$s(\theta_g)$, $G$ values", fig="ml_1", scene="single",
             eqs=[r"$\displaystyle s(\theta_g)=\frac{\tilde{\mathbf a}_g^H\hat{\mathbf R}\,\tilde{\mathbf a}_g}{T^2},"
                  r"\qquad \tilde{\mathbf a}_g=\frac{\mathbf a(\theta_g)}{\lVert\mathbf a(\theta_g)\rVert}$",
                  r"$\displaystyle \hat{\mathbf R}=\tfrac1T\mathbf X\mathbf X^H,\qquad g=1,\dots,G$"],
             does="scores each dictionary angle by the power a beam steered there collects.",
             io="the snapshots in; one power value per atom out.",
             why=["it is the ML estimate for one source in white noise.",
                  f"Hof's own spectrum: the port matches MATLAB to {hof_par['methods']['ML']['max_spec_diff_db']:.0e} dB."],
             syms=["s", "thg", "ag", "a", "R", "X", "T", "G", "g", "theta", "tstar"],
             ex=dict(EX0, G="1701", tstar=DEG(META["single"]["gt"][0])),
             code=f"bf_spectrum ({loc(HF, 'bf_spectrum')}), called by HofDOA.ml ({loc(HF, 'ml')})"),
        dict(title="Edge-skip guard", arrow=r"$s(\theta_g)$", fig="ml_2", scene="single",
             eqs=[r"$\displaystyle \arg\max_g s(\theta_g)\in\{1,\,G\}\ \Longrightarrow\ \text{no estimate}$"],
             does="returns nothing when the beamscan peaks on a dictionary end atom.",
             io="the spectrum in; the spectrum, or an empty answer, out.",
             why=["a maximum at ±85° says the source lies outside the dictionary; Hof reports none.",
                  f"Kept for parity: on the bench it voids {none_pct('ML (beamscan)'):.1f} % of one-source scenes."],
             syms=["s", "thg", "g", "G", "theta", "tstar"], ex={"G": "1701", "tstar": DEG(META["single"]["gt"][0]),
                                                                  "thg": V("ml_2", r"\arg\max s")},
             note="The +/-85 deg ends are the dictionary's (focus_az_bound), not the +/-70 deg cone.",
             code=f"HofDOA._skip_edge_ml ({loc(HF, '_skip_edge_ml')})"),
        dict(title="Peak search", arrow=r"$\le M$ peaks", fig="ml_3", scene="both",
             eqs=[r"$\displaystyle \{\hat\theta_m\}=\operatorname{findpeaks}_{M}^{\,\delta_{\min}}"
                  r"\big(s(\theta_g)\,:\,|\theta_g|\le70^\circ\big)$",
                  r"$\delta_{\min}=3^\circ$: of two peaks closer than $\delta_{\min}$, the larger stays"],
             does="takes the M largest local maxima inside the ±70° cone, at least 3° apart.",
             io="the spectrum in; at most M angles out.",
             why=["Hof's findpeaks rule, ported with MATLAB's plateau and end-sample handling.",
                  f"A 15–40° pair is often one lobe: {short_pct('ML (beamscan)'):.0f} % of pair scenes give under two peaks."],
             syms=["fp", "s", "that", "M", "dmin", "thg", "theta", "tstar"],
             ex={"M": "1 (left), 2 (right)", "dmin": r"3^\circ", "that": V("ml_3", r"\hat\theta\ (M{=}1)") + "; "
                 + V("ml_3", r"\hat\theta\ (M{=}2)")},
             code=f"HofDOA._peaks ({loc(HF, '_peaks')}) -> matlab_findpeaks ({loc(HF, 'matlab_findpeaks')})"),
        dict(title="Weak-peak filter", arrow=r"$\hat{\boldsymbol\theta}$", fig="ml_4", scene="single",
             eqs=[r"$\displaystyle \text{drop } \hat\theta_m \text{ if } s(\hat\theta_m)<"
                  r"10\log_{10}\!\big(s_{\min}+0.3\,(s_{\max}-s_{\min})\big)$"],
             does="drops a peak weaker than 30 % of the spectrum's range.",
             io="the peaks in; the sorted estimates out.",
             why=["Hof's rule, kept as written: its threshold is in dB, the peaks in linear power.",
                  f"Pair cells: {mf_cells('short_hof'):.0f} % short with it, {mf_cells('short_linear'):.0f} % with a linear threshold."],
             syms=["s", "smm", "that", "thatv", "theta"],
             ex={"smm": "max " + V("ml_4", r"s_{\max}"), "that": V("ml_4", r"\hat\theta")},
             note="Flagged to the user: the dB-vs-linear mix is Hof's cArray code; the port keeps it for parity "
                  "(music_filter.json: ML short-peak rates under Hof's, a linear and no filter).",
             code=f"HofDOA.ml ({loc(HF, 'ml')}), its last lines"),
    ],
    pseudo=[(r"if $\arg\max_g s(\theta_g)\in\{1,G\}$: \textbf{return} $\emptyset$", "a source outside the dictionary: no estimate", 2,
             "HofDOA._skip_edge_ml"),
            (r"$s(\theta_g)\leftarrow\tilde{\mathbf a}_g^H\hat{\mathbf R}\tilde{\mathbf a}_g/T^2$ for every atom $g$",
             "the one-source ML spectrum", 1, "bf_spectrum"),
            (r"$\{\hat\theta_m\}\leftarrow\operatorname{findpeaks}_M^{\delta_{\min}}(s,\ |\theta_g|\le70^\circ)$",
             "the M strongest separate lobes in the cone", 3, "HofDOA._peaks"),
            (r"drop $\hat\theta_m$ with $s(\hat\theta_m)<10\log_{10}(s_{\min}+0.3(s_{\max}-s_{\min}))$",
             "remove weak side lobes (Hof's rule as written)", 4, "HofDOA.ml"),
            (r"\textbf{return} $\operatorname{sort}(\hat{\boldsymbol\theta})$", "estimates in ascending order", 4, "np.sort")],
    pseudo_syms=["s", "thg", "ag", "R", "T", "G", "g", "fp", "that", "thatv", "M", "dmin", "smm"],
)

# ---------------------------------------------------------------- 2. ML-2D
ALGS["ml2d"] = dict(
    name="ML-2D (joint ML)", theme="Background",
    sub="Bench row “ML-2D (joint)”: exhaustive deterministic ML over angle pairs",
    inp=IN_X, out=r"$\hat{\boldsymbol\theta}$ \small($M=2$)",
    intro=[("What:", "the deterministic ML estimate of a pair, by searching every pair on a fine grid."),
           ("One source:", "it is the ML (beamscan) row."),
           ("Role:", "the reference fit the refinements climb towards.")],
    diag_syms=["X", "N", "T", "F", "Th70", "thatv"], diag_ex=dict(EX0, Th70="1401 points"),
    notes=f"eval_150.ml2d_doa ({loc(EV, 'ml2d_doa')}), ml2d_criterion ({loc(EV, 'ml2d_criterion')}).",
    blocks=[
        dict(title="Joint fit of every pair", arrow=r"$F$, $1401\times1401$", fig="ml2d_1", scene="pair",
             eqs=[r"$\displaystyle F(\theta_1,\theta_2)=\operatorname{tr}\!\big[\mathbf P_A\hat{\mathbf R}\big],"
                  r"\quad \mathbf A=[\mathbf a(\theta_1)\ \mathbf a(\theta_2)],\ \theta_1,\theta_2\in\Theta_{70}$",
                  r"$\displaystyle \operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]=\operatorname{tr}\hat{\mathbf R}-F$"
                  r"\quad (power left unexplained)"],
             does="computes, for every grid pair, how much covariance power two steering vectors explain.",
             io="the snapshots in; a 1401 × 1401 fit table out.",
             why=["maximising this fit is the deterministic ML estimate of two sources.",
                  "A closed form per pair makes the exhaustive search cheap enough."],
             syms=["F", "PA", "Pp", "A", "a", "R", "Th70", "theta", "tstar"],
             ex={"Th70": "1401 points", "tstar": gt_txt("pair")},
             code=f"ml2d_criterion ({loc(EV, 'ml2d_criterion')})"),
        dict(title="Admissible pairs", arrow="mask", fig="ml2d_2", scene="pair",
             eqs=[r"$\displaystyle \theta_1<\theta_2\quad\text{and}\quad \theta_2-\theta_1>\delta_{\min}$"],
             does="keeps ordered pairs whose angles are more than 3° apart.",
             io="the grid in; a mask of allowed pairs out.",
             why=["Hof's 3° rule: two angles closer than that are one source.",
                  "Ordering halves the search; the fit is symmetric."],
             syms=["theta", "dmin", "tstar"], ex={"dmin": r"3^\circ", "tstar": gt_txt("pair")},
             code=f"_ML2D_PAIRS ({loc(EV, '_ML2D_PAIRS')})"),
        dict(title="Local-peak candidates", arrow="candidates", fig="ml2d_3", scene="pair",
             eqs=[r"$\displaystyle F(\theta_1,\theta_2)\ \ge\ F$ at its four grid neighbours ($\pm0.1^\circ$ in either angle)"],
             does="keeps pairs that are local maxima of the fit.",
             io="the fit and mask in; the candidate pairs out.",
             why=["it reports peaks only, as Hof's findpeaks does: a slope is no source.",
                  "With no candidate it falls back to every admissible pair."],
             syms=["F", "theta", "Pp", "R", "tstar"], ex={"tstar": gt_txt("pair")},
             code=f"ml2d_doa ({loc(EV, 'ml2d_doa')})"),
        dict(title="Best candidate", arrow=r"$\hat{\boldsymbol\theta}$", fig="ml2d_4", scene="pair",
             eqs=[r"$\displaystyle \hat{\boldsymbol\theta}=\arg\max_{\text{candidates}}F(\theta_1,\theta_2)"
                  r"=\arg\min\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]$"],
             does="returns the candidate pair with the largest fit.",
             io="the candidates in; two sorted angles out.",
             why=[f"the joint optimum: mean pair GOSPA {mean_g('ML-2D (joint)'):.2f}° vs {mean_g('ML (beamscan)'):.2f}° for ML.",
                  f"Against ML (beamscan) it {words('ML-2D (joint)', 'ML (beamscan)', PAIRS)}."],
             syms=["thatv", "F", "Pp", "R", "theta", "tstar"],
             ex={"thatv": V("ml2d_4", r"\hat{\boldsymbol\theta}"), "tstar": gt_txt("pair")},
             code=f"ml2d_doa ({loc(EV, 'ml2d_doa')})"),
    ],
    pseudo=[(r"if $M=1$: \textbf{return} ML (beamscan)", "one source: the ML spectrum's peak", 1, "ml_doa"),
            (r"$F(\theta_1,\theta_2)\leftarrow\operatorname{tr}[\mathbf P_A\hat{\mathbf R}]$ for all pairs on $\Theta_{70}$",
             "every pair's fit, in closed form", 1, "ml2d_criterion"),
            (r"mask $\leftarrow\theta_1<\theta_2,\ \theta_2-\theta_1>\delta_{\min}$", "distinct, ordered pairs", 2, "_ML2D_PAIRS"),
            (r"cand $\leftarrow$ mask $\wedge$ ($F\ge$ its 4 neighbours); if empty: cand $\leftarrow$ mask",
             "report peaks only", 3, "ml2d_doa"),
            (r"$\hat{\boldsymbol\theta}\leftarrow\arg\max_{\text{cand}}F$; \textbf{return} sorted", "the joint ML pair", 4, "ml2d_doa")],
    pseudo_syms=["M", "F", "PA", "R", "Th70", "theta", "dmin", "thatv"],
)

# ---------------------------------------------------------------- 3. ML-AP
ALGS["mlap"] = dict(
    name="ML-AP (alternating projection)", theme="Background",
    sub="Bench row “ML-AP (alt. proj.)”: the joint ML fit, one angle at a time. Ziskind & Wax, 1988",
    inp=IN_X, out=r"$\hat{\boldsymbol\theta}$ \small($M$)",
    intro=[("What:", "the same criterion as ML-2D, maximised one angle at a time."),
           ("Cost:", "linear in the grid instead of quadratic."),
           ("Role:", "a classical row, and the engine of the count-aware ML refinement (section " + str(sec("ref")) + r").")],
    diag_syms=["X", "N", "T", "fm", "M", "thatv"], diag_ex=dict(EX0, M="2"),
    notes=f"eval_150.ml_ap_doa ({loc(EV, 'ml_ap_doa')}) with seeds=None, local=False.",
    blocks=[
        dict(title="Projected 1-D profile", arrow=r"$f_m(\theta)$", fig="mlap_1", scene="pair",
             eqs=[r"$\displaystyle f_m(\theta)=\frac{\mathbf a(\theta)^H\mathbf P^{\perp}_{\bar m}\hat{\mathbf R}\,"
                  r"\mathbf P^{\perp}_{\bar m}\mathbf a(\theta)}{\mathbf a(\theta)^H\mathbf P^{\perp}_{\bar m}\mathbf a(\theta)}$",
                  r"$\displaystyle \operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]=\text{const}-f_m(\theta_m)$"
                  r"\quad (other angles fixed)"],
             does="scores every grid angle for source m with the other sources projected out.",
             io="the covariance and the other angles in; a profile over the grid out.",
             why=["with the others fixed, raising this profile raises the joint ML fit exactly.",
                  "So a 2-D search becomes repeated 1-D searches."],
             syms=["fm", "a", "Pm", "R", "Pp", "theta", "tstar"],
             ex={"tstar": gt_txt("pair"), "Pm": r"projects out " + V("mlap_1", r"\bar{\boldsymbol\theta}")},
             code=f"ml_ap_doa.profile, .perp ({loc(EV, 'ml_ap_doa')})"),
        dict(title="Pick rule", arrow="one angle", fig="mlap_2", scene="pair",
             eqs=[r"$\displaystyle \theta_m\leftarrow\arg\max_{\theta\in\Theta_{70}} f_m(\theta)$"
                  r"\ \ if $|\theta-\theta_{m'}|>\delta_{\min}$ for all $m'\neq m$",
                  r"else: the largest \emph{peak} of $f_m$ that is $\delta_{\min}$ apart"],
             does="moves one angle to its profile's maximum, unless that sits on another source.",
             io="a profile in; one new angle out.",
             why=["a maximum within 3° of another angle is the same source.",
                  "Jumping to a peak, not to the band's edge, avoids reporting one source twice."],
             syms=["pick", "fm", "theta", "dmin", "Th70", "tstar"],
             ex={"dmin": r"3^\circ", "theta": V("mlap_2", r"\theta_2"), "tstar": gt_txt("pair")},
             code=f"ml_ap_doa.pick ({loc(EV, 'ml_ap_doa')})"),
        dict(title="Add sources one by one", arrow=r"$M$ angles", fig="mlap_3", scene="pair",
             eqs=[r"$\displaystyle \theta_m\leftarrow\operatorname{pick}\big(f_m\big),\quad"
                  r"\mathbf P^{\perp}_{\bar m}\text{ built from }\theta_1,\dots,\theta_{m-1},\quad m=1,\dots,M$"],
             does="places the sources one at a time, each with those found so far projected out.",
             io="the covariance in; M starting angles out.",
             why=["Ziskind and Wax's start: the first angle is the beamscan peak.",
                  "Each later source is searched where the earlier ones are removed."],
             syms=["pick", "fm", "Pm", "theta", "M", "m", "tstar"], ex={"M": "2", "theta": V("mlap_3", "init"), "tstar": gt_txt("pair")},
             code=f"ml_ap_doa ({loc(EV, 'ml_ap_doa')}), sequential initialisation"),
        dict(title="Alternating sweeps", arrow=r"$\hat{\boldsymbol\theta}$", fig="mlap_4", scene="pair",
             eqs=[r"$\displaystyle \text{for } m=1..M:\ \theta_m\leftarrow\operatorname{pick}(f_m)$",
                  r"$\displaystyle \text{stop when }\max_m|\Delta\theta_m|<0.01^\circ\ \text{or after 12 sweeps}$"],
             does="re-picks each angle in turn with the others projected out, until nothing moves.",
             io="M angles in; M refined, sorted angles out.",
             why=[f"coordinate ascent of the joint fit: same answer as ML-2D on {apchk['same_pct']:.0f} % of pairs.",
                  f"Within {apchk['dist_p90_deg']:.2f}° on 90 %; a distant local optimum on the rest."],
             syms=["pick", "theta", "thatv", "M", "m", "tstar"],
             ex={"thatv": V("mlap_4", r"\hat{\boldsymbol\theta}"), "tstar": gt_txt("pair")},
             note="ml_ap_check.json: 240 bench pair scenes, ML-AP vs ML-2D on the same grid and spacing rule.",
             code=f"ml_ap_doa ({loc(EV, 'ml_ap_doa')}); AP_MAX_ITER ({loc(EV, 'AP_MAX_ITER')}), AP_TOL_DEG ({loc(EV, 'AP_TOL_DEG')})"),
    ],
    pseudo=[(r"if $M=1$: \textbf{return} ML (beamscan)", "one source: the ML peak", 1, "ml_doa"),
            (r"$\boldsymbol\theta\leftarrow\emptyset$; while $|\boldsymbol\theta|<M$: "
             r"$f\leftarrow f(\cdot\,;\boldsymbol\theta)$, append $\operatorname{pick}(f)$", "sequential start", 3, "profile, perp, pick"),
            (r"for sweep $=1..12$: for $m=1..M$: $\theta_m\leftarrow\operatorname{pick}(f_m)$",
             "coordinate ascent of the joint fit", 4, "profile, perp, pick"),
            (r"\quad if $\max_m|\Delta\theta_m|<0.01^\circ$: break", "converged", 4, "ml_ap_doa"),
            (r"\textbf{return} $\operatorname{sort}(\boldsymbol\theta)$", "the estimates", 4, "np.sort")],
    pseudo_syms=["M", "thv", "fm", "pick", "theta", "m"],
)

# ---------------------------------------------------------------- 4. count-aware ML refinement (shared)
ALGS["ref"] = dict(
    name="Count-aware ML refinement (shared stage)", theme="Code",
    sub="ml_refine_count: ML-AP seeded by a method's own angles; ends MUSIC, MFOCUSS, MFOCUSS tuned, IAA, SubspaceNet and DU",
    inp=r"$\mathbf X$, \small seeds", out=OUT_EXACT,
    intro=[("What:", "ML-AP started from a spectral method's angles, each angle climbing its own lobe."),
           ("Why:", "the spectral methods often find one lobe for two sources; this stage fits the M told."),
           ("Used by:", "MUSIC, MFOCUSS, MFOCUSS tuned, IAA, SubspaceNet and DU-MFOCUSS rows.")],
    diag_syms=["X", "M", "fm", "thatv"], diag_ex={"X": r"$5\times8$", "M": "2"},
    notes=f"eval_150.ml_refine_count ({loc(EV, 'ml_refine_count')}) -> ml_ap_doa(seeds, local=True) "
          f"({loc(EV, 'ml_ap_doa')}) -> drop_cone_edge ({loc(EV, 'drop_cone_edge')}).",
    blocks=[
        dict(title="Seeds", arrow=r"$\le M$ seeds", fig="ref_1", scene="all 4,800 bench pair scenes",
             eqs=[r"$\displaystyle \boldsymbol\theta^{(0)}=\operatorname{sort}(\text{method's angles})_{1:M}$"],
             does="takes the method's own angles, sorted, at most M of them.",
             io="0 to M angles in; the starting angles out.",
             why=["the method's angles keep their lobes; the ML fit only polishes them.",
                  "Short of two: " + ", ".join(f"{m} " + V('ref_1', m).replace(r"\,\%", " %") for m in ("MUSIC", "MFOCUSS", "IAA"))
                  + " of pair scenes."],
             syms=["thv", "M"], ex={"M": "2", "thv": "0, 1 or 2 seeds"},
             code=f"ml_ap_doa ({loc(EV, 'ml_ap_doa')}): th = sorted(seeds)[:M]"),
        dict(title="Add missing sources", arrow=r"$M$ angles", fig="ref_2", scene="pair",
             eqs=[r"$\displaystyle \theta_{m}\leftarrow\operatorname{pick}\big(f_m\big)$ with the seeds projected out,"
                  r" until $M$ angles"],
             does="adds each missing source at the profile's best peak, the seeds projected out.",
             io="fewer than M angles in; M angles out.",
             why=["a source the spectrum merged is found where the others leave power.",
                  "As sparse-then-parametric pipelines (RELAX) add a component."],
             syms=["pick", "fm", "Pm", "theta", "dmin", "M", "tstar"],
             ex={"theta": "seed " + V("ref_2", "seeds") + ", added " + V("ref_2", "added"), "dmin": r"3^\circ",
                 "tstar": gt_txt("pair"), "M": "2"},
             code=f"ml_ap_doa ({loc(EV, 'ml_ap_doa')}): while len(th) < M"),
        dict(title="Climb to the lobe top", arrow="one angle", fig="ref_3", scene="pair",
             eqs=[r"$\displaystyle \theta_m\leftarrow\arg\max\{f_m(\theta_m-0.1^\circ),\ f_m(\theta_m+0.1^\circ)\}$",
                  r"while that exceeds $f_m(\theta_m)$: one grid step uphill at a time"],
             does="walks one grid step uphill at a time, from the angle's current value.",
             io="a profile and an angle in; the top of that angle's own lobe out.",
             why=["an angle keeps its own lobe: the method's choice of lobe is respected.",
                  "It replaced a ±half-beamwidth window, which stopped at its edge on false lobes."],
             syms=["fm", "theta", "tstar"],
             ex={"theta": V("ref_3", "start") + r" $\to$ " + V("ref_3", "top") + f" ({V('ref_3', 'steps')} steps)",
                 "tstar": gt_txt("pair")},
             code=f"climb ({loc(EV, 'climb')}), ml_ap_doa.pick with start ({loc(EV, 'ml_ap_doa')})"),
        dict(title="Alternating sweeps", arrow=r"$M$ angles", fig="ref_4", scene="pair",
             eqs=[r"$\displaystyle \text{for } m=1..M:\ \theta_m\leftarrow\operatorname{climb}(f_m,\theta_m)$",
                  r"stop when no angle moves $0.01^\circ$, or after 12 sweeps"],
             does="repeats the climbs, each angle with the others projected out, until settled.",
             io="M angles in; M refined angles out.",
             why=["a climb never lowers the joint ML fit; only a spacing jump can.",
                  "Twelve sweeps cap coherent pairs that creep slowly."],
             syms=["climb", "fm", "theta", "thatv", "M", "m", "tstar"],
             ex={"thatv": V("ref_4", r"\hat{\boldsymbol\theta}"), "M": "2", "tstar": gt_txt("pair")},
             code=f"ml_ap_doa ({loc(EV, 'ml_ap_doa')}), local=True"),
        dict(title="Cone-edge drop", arrow=r"$\hat{\boldsymbol\theta}$", fig="ref_5", scene=f"Scene: {V('ref_5', 'scene')}, Synth→Synth",
             eqs=[r"$\displaystyle M\ge2:\ \text{drop }\hat\theta_m\text{ with }|\hat\theta_m|=70^\circ$"],
             does="drops a pair angle left on the ±70° cone edge.",
             io="M angles in; M or fewer angles out.",
             why=["a profile still rising at the edge locates no source inside the cone.",
                  edge_why()],
             syms=["that", "fm", "M", "theta", "tstar"],
             ex={"that": V("ref_5", "refined") + r" $\to$ " + V("ref_5", "reported"), "tstar": V("ref_5", r"\theta^\ast")},
             note=f"DU-MFOCUSS keeps the edge angles (REFINE_KEEP_EDGE, {loc(EV, 'REFINE_KEEP_EDGE')}): its prior search gets all M.",
             code=f"drop_cone_edge ({loc(EV, 'drop_cone_edge')}); REFINE_DROP_EDGE ({loc(EV, 'REFINE_DROP_EDGE')})"),
    ],
    pseudo=[(r"$\boldsymbol\theta\leftarrow\operatorname{sort}(\text{seeds})_{1:M}$", "start where the method found sources", 1,
             "ml_ap_doa"),
            (r"while $|\boldsymbol\theta|<M$: append $\operatorname{pick}(f(\cdot\,;\boldsymbol\theta))$",
             "add what the spectrum merged", 2, "ml_ap_doa: profile, perp, pick"),
            (r"for sweep $=1..12$: for $m=1..M$: $\theta_m\leftarrow\operatorname{climb}(f_m,\theta_m)$",
             "each angle to the top of its own lobe", 3, "pick(start=...), climb"),
            (r"\quad if the top is within $\delta_{\min}$ of another angle: largest peak $\delta_{\min}$ apart",
             "never one source twice", 3, "pick"),
            (r"\quad if $\max_m|\Delta\theta_m|<0.01^\circ$: break", "converged", 4, "ml_ap_doa"),
            (r"if $M\ge2$: drop $\theta_m$ with $|\theta_m|=70^\circ$", "no source on the cone edge", 5, "drop_cone_edge")],
    pseudo_syms=["thv", "M", "fm", "pick", "climb", "theta", "m", "dmin"],
)


def refine_block(fig, who, raw_row, ref_row, scene="pair"):
    return dict(title="Count-aware ML refinement", arrow=r"$\hat{\boldsymbol\theta}$", fig=fig, scene=scene,
                eqs=[r"$\displaystyle \hat{\boldsymbol\theta}=\operatorname{ML\text{-}AP}\big(\mathbf X;\ "
                     r"\text{seeds}=\text{own angles},\ \text{climb}\big)$, then the cone-edge drop",
                     r"$\displaystyle \text{climbs }f_m(\theta)=\frac{\mathbf a^H\mathbf P^{\perp}_{\bar m}\hat{\mathbf R}\,"
                     r"\mathbf P^{\perp}_{\bar m}\mathbf a}{\mathbf a^H\mathbf P^{\perp}_{\bar m}\mathbf a}$"],
                does=f"fits the M told sources from {who}'s own angles (section {sec('ref')}).",
                io=f"{who}'s angles in; M angles out (fewer if one ends on the cone edge).",
                why=[f"{who} gives under two angles on {short_pct(raw_row):.0f} % of pair scenes.",
                     f"Refined vs own: {words(ref_row, raw_row)}; pair GOSPA {mean_g(raw_row):.2f}° → {mean_g(ref_row):.2f}°."],
                syms=["MLAP", "fm", "a", "Pm", "R", "X", "M", "thatv", "theta", "tstar"],
                ex={"X": r"$5\times8$", "M": "2", "tstar": gt_txt("pair"),
                    "thatv": V(fig, "seeds") + r" $\to$ " + V(fig, r"\hat\theta")},
                code=f"ml_refine_count ({loc(EV, 'ml_refine_count')})")


# ---------------------------------------------------------------- 5. MUSIC + ML refine
ALGS["music"] = dict(
    name="MUSIC + ML refine", theme="Background",
    sub="Bench row “MUSIC + ML refine”: Hof's cArray MUSIC, then the count-aware ML refinement",
    inp=IN_X, out=OUT_EXACT,
    intro=[("What:", "Hof's MUSIC spectrum and peak rule; its output seeds the shared refinement."),
           ("Own output:", "the “MUSIC (Hof raw)” row, kept beside it."),
           ("Source:", "Hof's cArray Calc_DOA_MUSIC, matched to MATLAB.")],
    diag_syms=["X", "N", "T", "En", "SMU", "thatv", "M"], diag_ex=dict(EX0, M="2"),
    notes=f"classic_music ({loc(EV, 'classic_music')}) -> HofDOA.music ({loc(HF, 'music')}); ml_refine_count ({loc(EV, 'ml_refine_count')}).",
    blocks=[
        dict(title="Noise subspace", arrow=r"$\mathbf E_n$, $N\times(N-M)$", fig="music_1", scene="pair",
             eqs=[r"$\displaystyle \hat{\mathbf R}=\sum_{i=1}^{N}\nu_i\mathbf e_i\mathbf e_i^H,\quad \nu_1\ge\dots\ge\nu_N$",
                  r"$\displaystyle \mathbf E_n=[\mathbf e_{M+1}\ \cdots\ \mathbf e_N]$"],
             does="splits the covariance's eigenvectors into M signal and N − M noise ones.",
             io="the snapshots in; the noise eigenvectors out.",
             why=["sources' steering vectors are orthogonal to the noise subspace.",
                  "Hof runs it on the raw sample covariance: no smoothing, no loading."],
             syms=["R", "nu", "e", "i", "En", "N", "M"], ex={"nu": V("music_1", r"\nu_i/\nu_1") + r" ($\times\nu_1$)", "N": "5", "M": "2"},
             code=f"HofDOA.music ({loc(HF, 'music')})"),
        dict(title="MUSIC spectrum", arrow=r"$S_{\mathrm{MU}}(\theta_g)$", fig="music_2", scene="pair",
             eqs=[r"$\displaystyle S_{\mathrm{MU}}(\theta_g)=10\log_{10}\frac{1}{\lVert\mathbf E_n^H\tilde{\mathbf a}_g\rVert^2}"
                  r"\;-\;\max+\;\max_g 10\log_{10}s(\theta_g)$"],
             does="scores each atom by how orthogonal it is to the noise subspace.",
             io="the noise eigenvectors in; a spectrum in dB out.",
             why=["peaks sharper than the beamscan's: it can split close sources.",
                  "Shifted to the beamscan's peak level, as Hof does, for its filters."],
             syms=["SMU", "En", "ag", "s", "thg", "theta", "tstar"], ex={"tstar": gt_txt("pair")},
             code=f"HofDOA.music ({loc(HF, 'music')})"),
        dict(title="Edge-skip + peak search", arrow=r"$\le M$ peaks", fig="music_3", scene="pair",
             eqs=[r"skip if $\arg\max_g s(\theta_g)\in\{1,G\}$ (as ML)",
                  r"$\displaystyle \{\hat\theta_m\}=\operatorname{findpeaks}_{M}^{\,\delta_{\min}}"
                  r"\big(S_{\mathrm{MU}}:\ |\theta_g|\le70^\circ\big)$"],
             does="takes the M largest MUSIC peaks in the cone, 3° apart.",
             io="the spectrum in; at most M angles out.",
             why=["Hof's rules, shared with ML: the same guard and the same peak search.",
                  "The pair is one lobe: one peak on it, a second far away."],
             syms=["fp", "SMU", "s", "thg", "G", "that", "M", "dmin", "theta", "tstar"],
             ex={"that": V("music_3", "peaks"), "M": "2", "dmin": r"3^\circ", "G": "1701", "tstar": gt_txt("pair")},
             code=f"HofDOA._skip_edge_ml ({loc(HF, '_skip_edge_ml')}), HofDOA._read_db ({loc(HF, '_read_db')})"),
        dict(title="Weak-peak filter", arrow=r"own $\hat{\boldsymbol\theta}$", fig="music_4", scene="pair",
             eqs=[r"$\displaystyle \text{drop }\hat\theta_m\text{ if }S_{\mathrm{MU}}(\hat\theta_m)<10\log_{10}"
                  r"\big(S_{\min}^{\mathrm{lin}}+0.3\,(S_{\max}^{\mathrm{lin}}-S_{\min}^{\mathrm{lin}})\big)$",
                  r"$S^{\mathrm{lin}}=10^{S_{\mathrm{MU}}/10}$ (dB against dB here)"],
             does="drops a peak below 30 % of the spectrum's range.",
             io="the peaks in; MUSIC's own output (“Hof raw”) out.",
             why=["Hof's rule, kept for parity with MATLAB.",
                  f"Pair cells: {mu_cells('short_hof'):.0f} % short of two with it, {mu_cells('short_no_filter'):.0f} % without."],
             syms=["SMU", "Slin", "that", "theta", "tstar"], ex={"SMU": "threshold " + V("music_4", "threshold"),
                                                         "that": V("music_4", "raw"), "tstar": gt_txt("pair")},
             note="music_filter.json: short-peak rates under Hof's filter and with none.",
             code=f"HofDOA._read_db ({loc(HF, '_read_db')})"),
        refine_block("music_5", "MUSIC", "MUSIC (Hof raw)", "MUSIC (classical)"),
    ],
    pseudo=[(r"if $\arg\max_g s(\theta_g)\in\{1,G\}$: \textbf{return} $\emptyset$", "a source outside the dictionary", 3,
             "HofDOA._skip_edge_ml"),
            (r"$\hat{\mathbf R}\leftarrow\tfrac1T\mathbf X\mathbf X^H$; $\mathbf E_n\leftarrow$ eigenvectors $M{+}1..N$",
             "noise subspace of the raw covariance", 1, "np.linalg.eigh"),
            (r"$S_{\mathrm{MU}}\leftarrow10\log_{10}1/\lVert\mathbf E_n^H\tilde{\mathbf a}_g\rVert^2$, shifted to $\max10\log_{10}s$",
             "MUSIC spectrum at the ML level", 2, "HofDOA.music"),
            (r"peaks $\leftarrow\operatorname{findpeaks}_M^{\delta_{\min}}(S_{\mathrm{MU}},|\theta_g|\le70^\circ)$",
             "M strongest lobes in the cone", 3, "HofDOA._peaks"),
            (r"drop weak peaks (30 \% of the range) $\to$ own $\hat{\boldsymbol\theta}$", "Hof's filter; the raw row", 4,
             "HofDOA._read_db"),
            (r"$\hat{\boldsymbol\theta}\leftarrow\operatorname{ml\_refine\_count}(\mathbf X,\text{own},M)$",
             "fit the M sources told (section " + str(sec("ref")) + r")", 5, "ml_refine_count")],
    pseudo_syms=["s", "thg", "G", "R", "X", "T", "En", "M", "N", "SMU", "ag", "fp", "dmin", "mlrc", "thatv"],
)

# ---------------------------------------------------------------- 6. MFOCUSS + ML refine
lam_rows = {k: v for k, v in mfl["mean"].items() if k != "MUSIC"}
ALGS["mfocuss"] = dict(
    name="MFOCUSS + ML refine", theme="Background",
    sub="Bench row “MFOCUSS + ML refine”: Hof's sparse recovery, then the count-aware ML refinement",
    inp=IN_X, out=OUT_EXACT,
    intro=[("What:", "Hof's MFOCUSS: iteratively reweighted sparse recovery over the dictionary."),
           ("Own output:", "the “MFOCUSS (Hof raw)” row; the bench's baseline."),
           ("DU-MFOCUSS", f"unrolls exactly these layers (section {sec('du')}).")],
    diag_syms=["X", "N", "T", "gamma", "lam", "p", "Bm", "SMF", "thatv", "M", "G"], diag_ex=dict(EX0, M="2", G="1701"),
    notes=f"HofDOA.mfocuss ({loc(HF, 'mfocuss')}), mfocuss_core ({loc(HF, 'mfocuss_core')}); instance mfocuss_hof in eval_150 "
          f"with pair_lambda ({loc(EV, 'PAIR_LAMBDA')}).",
    blocks=[
        dict(title="Initial weights", arrow=r"$\gamma^{(0)}_g$", fig="mf_1", scene="pair",
             eqs=[r"$\displaystyle \gamma^{(0)}_g=\frac{s(\theta_g)}{\lVert s\rVert_2},\qquad g=1,\dots,G$",
                  r"skip if $\arg\max_g s(\theta_g)\in\{1,G\}$ (as ML)"],
             does="starts every atom's weight at its normalised beamscan power.",
             io="the snapshots in; G starting weights out.",
             why=["Hof's initByML: the start already favours the beamscan's lobes.",
                  "The edge guard is ML's, so the rows agree on which scenes have no answer."],
             syms=["gamma", "s", "thg", "g", "G", "theta", "tstar"], ex={"G": "1701", "tstar": gt_txt("pair")},
             code=f"HofDOA.mfocuss ({loc(HF, 'mfocuss')})"),
        dict(title="Regularisation schedule", arrow=r"$(\lambda_k,p_k)$", fig="mf_2", scene="both",
             eqs=[r"$M=1$: $\ \lambda_0=\operatorname{rule}(c_\nu,\delta_1)$,\quad $\displaystyle "
                  r"c_\nu=\frac{\operatorname{std}(\nu_2,\dots,\nu_N)}{\operatorname{mean}(\nu_2,\dots,\nu_N)},\ \ "
                  r"\delta_1=\frac{\nu_1}{\sum_j\nu_j}$",
                  r"$M=2$: $\ \lambda_0=3\cdot10^{-4}$;\quad then $\lambda_k=\lambda_0,\ p_k=0.01$ for all $k$"],
             does="sets every layer's regularisation. One source: Hof's trained λ rule. Pairs: a fixed value.",
             io="the snapshots and M in; 50 pairs of (λ, p) out.",
             why=["One source: Hof's deployed λ estimator, a no-harm tree on two eigen features.",
                  "It replaced the eigen-entropy table on 2026-12-22, as in Hof.",
                  "Pair λ re-scanned on the current generator (dev). Mean raw GOSPA by λ: "
                  + ", ".join(f"{k}: {v['raw']:.2f}°" for k, v in lam_rows.items()) + "."],
             syms=["lamz", "lam", "p", "k", "rule", "cnu", "dom1", "nu", "i", "N", "M"],
             ex={"lamz": V("mf_2", r"\lambda_0 (one source)") + " (one), " + V("mf_2", r"\lambda_0 (pair)") + " (pair)",
                 "lam": r"$\lambda_0$ in every layer", "p": V("mf_2", "p_k"),
                 "cnu": V("mf_2", r"c_\nu (one source)"), "dom1": V("mf_2", r"\delta_1 (one source)"),
                 "N": "5", "M": "1 (left), 2 (right)"},
             note=f"One-source λ: src/methods_pack/hof_lambda_rule.json, a byte copy of Hof's deployed lambda_rule.json; "
                  f"leaf shares over the first single-source scenes: {V('mf_2', 'leaf shares')}. "
                  f"mf_pair_lambda_scan_dec07.json: rule '{mfl['meta']['rule']}', chosen {mfl['meta']['chosen']:g} "
                  f"(was {mfl['meta']['previous']:g} until 11-19). Schedules are constant: lambda_growth_rate={HD['lambda_growth_rate']}, "
                  f"p_init=p_min={HD['p_init']}.",
             code=f"HofDOA.mfocuss_schedules ({loc(HF, 'mfocuss_schedules')}), lambda_opt ({loc(HF, 'lambda_opt')}), "
                  f"eig_features ({loc(HF, 'eig_features')}), predict_lambda_rule ({loc(HF, 'predict_lambda_rule')})"),
        dict(title="MFOCUSS layers", arrow=r"$\mathbf B$, $G\times T$", fig="mf_3", scene="pair",
             eqs=[r"$\displaystyle \tilde{\mathbf A}_{\mathcal I}\mathbf D=\mathbf U\operatorname{diag}(\varsigma_i)\mathbf V^H,"
                  r"\quad \omega_i=\frac{\sqrt{\varsigma_i}}{\varsigma_i+\sqrt{\lambda_k}}$",
                  r"$\displaystyle \mathbf B=\mathbf D\mathbf V\operatorname{diag}(\omega_i)\mathbf U^H\,c\mathbf X,"
                  r"\quad \mathbf B\leftarrow\mathbf B\,\frac{\lVert c\mathbf X\rVert_F}{\lVert\tilde{\mathbf A}_{\mathcal I}\mathbf B\rVert_F}$",
                  r"$\displaystyle \gamma_g\leftarrow\Big(\tfrac1T\sum_t|B_{gt}|^2\Big)^{1-p_k/2}$"],
             does="re-weights the atoms each layer, so power concentrates on few of them.",
             io="the weights and schedule in; the source estimate per atom out.",
             why=["a regularised weighted least-squares step per layer: Hof's MFOCUSS_Core.",
                  f"Exact port: {hof_par['methods']['MFOCUSS']['est_mismatch']} estimate mismatches with MATLAB in {hof_par['scenes']} scenes."],
             syms=["Ad", "I", "Dg", "UV", "vs", "i", "om", "lam", "Bm", "c", "X", "gamma", "p", "T", "k", "theta", "tstar"],
             ex={"lam": V("mf_3", r"\lambda_k"), "k": V("mf_3", "layers run") + " layers run", "tstar": gt_txt("pair")},
             note="Stops after K=50 layers or when the relative change of B < 1e-2 and its last 3 changes < 1e-4. "
                  "Atoms with gamma below -150 dB (db2mag: 10^(-150/20)) are pruned (the set I). "
                  "With one live atom Hof's code skips the square root (MATLAB diag of a 1x1 S): "
                  "omega = s/(s^2 + sqrt(lambda_k)); ported as is.",
             code=f"HofDOA.mfocuss_core ({loc(HF, 'mfocuss_core')})"),
        dict(title="Power spectrum + peaks", arrow=r"own $\hat{\boldsymbol\theta}$", fig="mf_4", scene="pair",
             eqs=[r"$\displaystyle S_{\mathrm{MF}}(\theta_g)=10\log_{10}\Big(\tfrac1T\sum_t|B_{gt}/c|^2\Big)$",
                  r"$\displaystyle \{\hat\theta_m\}=\operatorname{findpeaks}_M^{\,\delta_{\min}}(S_{\mathrm{MF}}:|\theta_g|\le70^\circ)$,"
                  r" drop peaks $<-120$ dB"],
             does="reads the M largest peaks of the recovered power.",
             io="the source estimate in; MFOCUSS's own output (“Hof raw”) out.",
             why=["Hof's read-out: the same peak rule as ML and MUSIC.",
                  f"Short of two on {short_pct('MFOCUSS (Hof raw)'):.0f} % of pair scenes."],
             syms=["SMF", "Bm", "c", "T", "fp", "that", "M", "dmin", "thg", "theta", "tstar"],
             ex={"that": V("mf_4", "raw"), "M": "2", "dmin": r"3^\circ", "tstar": gt_txt("pair")},
             code=f"HofDOA.mfocuss ({loc(HF, 'mfocuss')})"),
        refine_block("mf_5", "MFOCUSS", "MFOCUSS (Hof raw)", "MFOCUSS"),
    ],
    pseudo=[(r"if $\arg\max_g s(\theta_g)\in\{1,G\}$: \textbf{return} $\emptyset$", "as ML", 1, "_skip_edge_ml"),
            (r"$(\lambda_k,p_k)_{k<K}\leftarrow$ pair: $\lambda_0=3\cdot10^{-4}$; one: $\operatorname{rule}(c_\nu,\delta_1)$",
             "the layers' regularisation", 2, "mfocuss_schedules"),
            (r"$\gamma\leftarrow s/\lVert s\rVert_2$", "start from the beamscan", 1, "mfocuss"),
            (r"for $k=1..K$: prune $\gamma_g\le" + PRUNE_TXT + r"$; SVD of $\tilde{\mathbf A}_{\mathcal I}\mathbf D$", "keep live atoms", 3,
             "mfocuss_core"),
            (r"\quad $\mathbf B\leftarrow\mathbf D\mathbf V\operatorname{diag}(\omega)\mathbf U^H c\mathbf X$, rescale; "
             r"$\gamma_g\leftarrow(\tfrac1T\sum_t|B_{gt}|^2)^{1-p_k/2}$", "re-weighted least squares", 3, "mfocuss_core"),
            (r"\quad stop if $\mathbf B$ settles", "convergence test", 3, "mfocuss_core"),
            (r"$S_{\mathrm{MF}}\leftarrow10\log_{10}\tfrac1T\sum_t|B_{gt}/c|^2$; findpeaks; drop $<-120$ dB", "own output", 4,
             "mfocuss, _peaks"),
            (r"$\hat{\boldsymbol\theta}\leftarrow\operatorname{ml\_refine\_count}(\mathbf X,\text{own},M)$", "fit M sources (section " + str(sec("ref")) + r")",
             5, "ml_refine_count")],
    pseudo_syms=["s", "thg", "G", "lam", "p", "k", "K", "rule", "cnu", "dom1", "gamma", "I", "Ad", "Dg", "UV", "om", "Bm", "c", "X", "T",
                 "SMF", "fp", "mlrc", "M", "thatv"],
)

# ---------------------------------------------------------------- 7. MFOCUSS tuned + ML refine (Task 70, 2026-12-22)
# The user: "implement both estimators with a parameter that switch control between them". The two (lambda, p)
# estimators are fitted by deck/mf_lp_fit.py on deck/mf_lp_sweep.py's grid; mf_lp_fit.json holds their validation.
lpf = J("mf_lp_fit.json")
LP_HOF = "Hof rule (bench's Hof raw)"


def lp_val(row, dom="synth", key="gospa"):
    """mf_lp_fit.json: a row's validation RMS GOSPA (or MAP %), averaged over the five scene types."""
    return float(np.mean([s[key] for s in lpf["domains"][dom]["val"][row].values()]))


def lp_regime(dom="synth"):
    """The tree depth and the best fixed pair per regime (one source; two or more)."""
    r = lpf["domains"][dom]["regimes"]
    return {m: (r[m]["tree_depth"], r[m]["default"]["lambda"], r[m]["default"]["p"]) for m in ("1", "2")}


ALGS["mft"] = dict(
    name="MFOCUSS tuned + ML refine", theme="Background",
    sub="Bench row “MFOCUSS tuned + ML refine”: MFOCUSS with a per-scene λ and p, then the count-aware ML refinement",
    inp=IN_X, out=OUT_EXACT,
    intro=[("What:", "Hof's MFOCUSS with one λ and one p per scene, picked from the scene's features."),
           ("Estimators:", f"a tree (gridded) or a net (gridless); LP_ESTIMATOR switches them. Deployed: {lpf['winner']}."),
           ("DU-MFOCUSS", f"starts from this (λ̂, p̂) and learns per-layer shifts (section {sec('du')}).")],
    diag_syms=["X", "N", "T", "fvec", "lphat", "Bm", "that", "thatv", "M"], diag_ex=dict(EX0, M="2"),
    notes=f"HofDOA(lp_estimator=...) ({loc(HF, 'mfocuss_schedules')}); eval_150.mfocuss_tuned ({loc(EV, 'mfocuss_tuned')}), "
          f"LP_ESTIMATOR ({loc(EV, 'LP_ESTIMATOR')}); src/methods_pack/lp_estimator.py; fit deck/mf_lp_fit.py on "
          f"deck/mf_lp_sweep.py's grid.",
    blocks=[
        dict(title="Scene features", arrow=r"$\mathbf f$", fig="mft_1", scene="pair",
             eqs=[r"$\displaystyle \delta_1=\frac{\nu_1}{\sum_j\nu_j},\quad "
                  r"c_\nu=\frac{\operatorname{std}(\nu_2,\dots,\nu_N)}{\operatorname{mean}(\nu_2,\dots,\nu_N)},\quad "
                  r"\beta_{\mathrm{pk}}=\frac{\max_g b_g}{\operatorname{mean}_g b_g}$",
                  r"$\mathbf f$: these three, the eigen ratios $\nu_1/\nu_2$, $\nu_2/\nu_3$, $\ln(\nu_1/\nu_N)$, the eigen-entropy"],
             does="reads the scene's shape from the covariance's eigenvalues and the beam.",
             io="the snapshots in; 7 features out.",
             why=["Hof's own pre-DF features: no SNR, no source count, no truth.",
                  "Scale-free: they read the shape, not the power."],
             syms=["fvec", "dom1", "cnu", "bpk", "bgm", "nu", "i", "N", "g"],
             ex={"dom1": V("mft_1", r"\delta_1"), "cnu": V("mft_1", r"c_\nu"), "bpk": V("mft_1", r"\beta_{\mathrm{pk}}"),
                 "N": "5"},
             note="Hof's other Lambda features are constant for one array at one frequency (frequency, mutual and mean "
                  "coherence, cond A) or read the simulation's SNR (SNR_dB, crlb_proxy, snr_times_M): left out. "
                  f"This scene: eigRatio {V('mft_1', 'eigRatio [dB]')} dB, logCond {V('mft_1', 'logCond')}, "
                  f"eigEntropy {V('mft_1', 'eigEntropy')}, secondEigRatio {V('mft_1', 'secondEigRatio [dB]')} dB.",
             code=f"HofDOA.scene_features ({loc(HF, 'scene_features')}), eig_features ({loc(HF, 'eig_features')}), "
                  f"peak_beam_ratio ({loc(HF, 'peak_beam_ratio')})"),
        dict(title="λ, p estimator", arrow=r"$(\hat\lambda,\hat p)$", fig="mft_2", scene="pair",
             eqs=[r"tree: $(\hat\lambda,\hat p)=$ the grid pair stored at leaf $\mathcal L(\mathbf f)$",
                  r"net: $\displaystyle \mathbf o=\mathbf W_2\tanh(\mathbf W_1\tilde{\mathbf f}+\mathbf b_1)+\mathbf b_2$",
                  r"$\displaystyle \operatorname{logit}\hat\lambda=l_1+(u_1-l_1)\operatorname{sig}(o_1)$;\ $\hat p$ from $o_2$ alike",
                  r"both fitted to $\min\sum_{\text{scenes}}\operatorname{GOSPA}^2$ of MFOCUSS",
                  r"one fit per regime: $M=1$, and $M\ge2$"],
             does="picks one λ and one p for this scene from its features.",
             io="the features and M in; (λ̂, p̂) out, the same in every layer.",
             why=[f"Validation GOSPA, Synth, mean of 5 scene types: MFOCUSS {lp_val(LP_HOF):.2f}°, best fixed pair "
                  f"{lp_val('fixed'):.2f}°, tree {lp_val('tree'):.2f}°, net {lp_val('net'):.2f}°.",
                  f"The per-scene best grid pair (it reads the truth) reaches {lp_val('oracle'):.2f}°.",
                  f"Deployed: the {lpf['winner']} (the net unless the tree is over 1 % better)."],
             syms=["lphat", "fvec", "leaf", "ftil", "W12", "onet", "lu", "sigf", "logit", "GOS", "M"],
             ex={"lphat": "net " + V("mft_2", r"(\hat\lambda,\hat p)\ net") + "; tree " + V("mft_2", r"(\hat\lambda,\hat p)\ tree"),
                 "GOS": "net " + V("mft_2", "GOSPA net") + ", tree " + V("mft_2", "GOSPA tree") + ", MFOCUSS "
                        + V("mft_2", "GOSPA MFOCUSS"), "M": "2"},
             note=f"Grid: {len(lpf['domains']['synth']['lam_grid'])} λ × {len(lpf['domains']['synth']['p_grid'])} p; "
                  "tree depth and fixed pair per regime (Synth): "
                  + "; ".join(f"M{'=1' if m == '1' else '≥2'}: depth {d}, fixed ({l:g}, {p:g})" for m, (d, l, p) in lp_regime().items())
                  + f". Tree: Hof's lambda_rule learner (minLeaf {lpf['settings']['tree_min_leaf']}, bootstrap "
                  f"{lpf['settings']['boot']} at {lpf['settings']['boot_conf']}). Net: {lpf['settings']['net_hidden']} tanh units, "
                  f"Adam on each scene's GOSPA² surface. DataSim: tree {lp_val('tree', 'datasim'):.2f}°, net "
                  f"{lp_val('net', 'datasim'):.2f}°, MFOCUSS {lp_val(LP_HOF, 'datasim'):.2f}°.",
             code="lp_estimator.LpTree.predict, LpNet.predict (src/methods_pack/lp_estimator.py); fit: deck/mf_lp_fit.py"),
        dict(title="MFOCUSS layers at (λ̂, p̂)", arrow=r"$\mathbf B$", fig="mft_3", scene="pair",
             eqs=[r"$\lambda_k=\hat\lambda,\ \ p_k=\hat p$ in every layer $k$: the MFOCUSS layer of section "
                  + str(sec("mfocuss")),
                  r"$\displaystyle \gamma_g\leftarrow\Big(\tfrac1T\sum_t|B_{gt}|^2\Big)^{1-\hat p/2}$"],
             does="runs Hof's MFOCUSS layers with this scene's own λ and p.",
             io="the snapshots and (λ̂, p̂) in; the source estimate out.",
             why=["the same code as MFOCUSS; its stop rule still ends the run.",
                  "The plot shows these layers against MFOCUSS's last one."],
             syms=["lphat", "lam", "p", "k", "gamma", "Bm", "T", "theta", "tstar"],
             ex={"lam": V("mft_3", r"\lambda_k"), "p": V("mft_3", r"p_k"), "k": V("mft_3", "layers run") + " layers run",
                 "tstar": gt_txt("pair")},
             code=f"HofDOA.mfocuss_core ({loc(HF, 'mfocuss_core')}) via HofDOA.mfocuss ({loc(HF, 'mfocuss')})"),
        dict(title="Power spectrum + peaks", arrow=r"own $\hat{\boldsymbol\theta}$", fig="mft_4", scene="pair",
             eqs=[r"$S_{\mathrm{MF}}(\theta_g)=\text{MFOCUSS's power spectrum of }\mathbf B$",
                  r"$\operatorname{findpeaks}_M^{\,\delta_{\min}}(S_{\mathrm{MF}})$, drop peaks $<-120$ dB"],
             does="reads the M largest peaks, as MFOCUSS does.",
             io="the source estimate in; its own output (“MFOCUSS tuned (raw)”) out.",
             why=[f"Short of two on {short_pct('MFOCUSS tuned (raw)'):.0f} % of pair scenes (MFOCUSS: {short_pct('MFOCUSS (Hof raw)'):.0f} %).",
                  f"Own output vs MFOCUSS's: {words('MFOCUSS tuned (raw)', 'MFOCUSS (Hof raw)')}."],
             syms=["SMF", "Bm", "thg", "fp", "that", "M", "dmin", "theta", "tstar"],
             ex={"that": V("mft_4", "raw"), "M": "2", "dmin": r"3^\circ", "tstar": gt_txt("pair")},
             code=f"HofDOA.mfocuss ({loc(HF, 'mfocuss')})"),
        refine_block("mft_5", "MFOCUSS tuned", "MFOCUSS tuned (raw)", "MFOCUSS tuned"),
    ],
    pseudo=[(r"$\mathbf f\leftarrow(\delta_1,c_\nu,\beta_{\mathrm{pk}},\dots)$ of $\hat{\mathbf R}$ and the beam",
             "the scene's shape", 1, "HofDOA.scene_features"),
            (r"$(\hat\lambda,\hat p)\leftarrow$ tree: leaf $\mathcal L(\mathbf f)$; net: "
             r"$\operatorname{sig}(\mathbf W_2\tanh(\mathbf W_1\tilde{\mathbf f}+\mathbf b_1)+\mathbf b_2)$ in the box",
             "per-scene regularisation", 2, "LpTree.predict / LpNet.predict"),
            (r"if $\arg\max_g s(\theta_g)\in\{1,G\}$: \textbf{return} $\emptyset$", "as MFOCUSS", 3, "_skip_edge_ml"),
            (r"$\gamma\leftarrow s/\lVert s\rVert_2$; MFOCUSS's layers with $\lambda_k=\hat\lambda$, $p_k=\hat p$ $\to\mathbf B$",
             "sparse recovery", 3, "mfocuss_core"),
            (r"$S_{\mathrm{MF}}$; findpeaks; drop $<-120$ dB", "own output", 4, "mfocuss, _peaks"),
            (r"$\hat{\boldsymbol\theta}\leftarrow\operatorname{ml\_refine\_count}(\mathbf X,\text{own},M)$",
             "fit M sources (section " + str(sec("ref")) + r")", 5, "ml_refine_count")],
    pseudo_syms=["fvec", "dom1", "cnu", "bpk", "R", "lphat", "leaf", "W12", "ftil", "sigf", "s", "thg", "G", "gamma", "lam", "p",
                 "k", "Bm", "SMF", "fp", "mlrc", "X", "M", "thatv"],
)

# ---------------------------------------------------------------- 8. IAA + ML refine
ALGS["iaa"] = dict(
    name="IAA + ML refine", theme="Background",
    sub="Bench row “IAA + ML refine”: Hof's iterative adaptive approach, then the count-aware ML refinement",
    inp=IN_X, out=OUT_EXACT,
    intro=[("What:", "Hof's IAA: a power per atom, refined by weighted least squares."),
           ("Own output:", "the “IAA (Hof raw)” row."),
           ("Source:", "Hof's cArray Calc_DOA_IAA, matched to MATLAB.")],
    diag_syms=["X", "N", "T", "eta", "SIAA", "thatv", "M"], diag_ex=dict(EX0, M="2"),
    notes=f"HofDOA.iaa ({loc(HF, 'iaa')}); ml_refine_count ({loc(EV, 'ml_refine_count')}).",
    blocks=[
        dict(title="Edge-skip + uniform start", arrow=r"$\eta^{(0)}_g$", fig="iaa_1", scene="pair",
             eqs=[r"skip if $\arg\max_g s(\theta_g)\in\{1,G\}$;\quad $\displaystyle \eta^{(0)}_g=\frac1G$"],
             does="checks ML's edge guard, then gives every atom the same power.",
             io="the snapshots in; G equal powers out.",
             why=["Hof's IAA starts flat (initByML off): the data alone shape the powers.",
                  "The guard is ML's, as for the other Hof rows."],
             syms=["eta", "s", "thg", "G", "g", "theta", "tstar"], ex={"G": "1701", "tstar": gt_txt("pair")},
             code=f"HofDOA.iaa ({loc(HF, 'iaa')})"),
        dict(title="IAA passes", arrow=r"$\eta_g$", fig="iaa_2", scene="pair",
             eqs=[r"$\displaystyle \mathbf R_\eta=\tilde{\mathbf A}\operatorname{diag}(\eta)\tilde{\mathbf A}^H,\quad"
                  r"\eta_g\leftarrow\sum_{t}\Big|\frac{\tilde{\mathbf a}_g^H\mathbf R_\eta^{+}\mathbf x_t}"
                  r"{\tilde{\mathbf a}_g^H\mathbf R_\eta^{+}\tilde{\mathbf a}_g}\Big|^2$",
                  r"at most 10 passes; stop when $\operatorname{mean}_g|\Delta\eta_g|^2<10^{-6}$"],
             does="re-estimates each atom's power with the others' powers as interference.",
             io="the powers in; refined powers out.",
             why=["weighted least squares suppresses the other lobes' leakage.",
                  "Hof's settings: pinv inverse, no loading, an absolute stop threshold."],
             syms=["eta", "Reta", "pinvop", "deta", "Ad", "ag", "xt", "g", "G", "theta", "tstar"],
             ex={"eta": V("iaa_2", "passes") + " passes", "tstar": gt_txt("pair")},
             code=f"HofDOA.iaa ({loc(HF, 'iaa')})"),
        dict(title="Spectrum at the beamscan level", arrow=r"$S_{\mathrm{IAA}}(\theta_g)$", fig="iaa_3", scene="pair",
             eqs=[r"$\displaystyle S_{\mathrm{IAA}}(\theta_g)=10\log_{10}\eta_g-\max+\max_g\,10\log_{10}s(\theta_g)$"],
             does="converts the powers to dB and shifts them to the beamscan's peak.",
             io="the powers in; a spectrum in dB out.",
             why=["as Hof does for MUSIC: the filters then compare like with like."],
             syms=["SIAA", "eta", "s", "thg", "theta", "tstar"], ex={"tstar": gt_txt("pair")},
             code=f"HofDOA.iaa ({loc(HF, 'iaa')})"),
        dict(title="Peaks + one per cluster", arrow=r"own $\hat{\boldsymbol\theta}$", fig="iaa_4", scene="pair",
             eqs=[r"$\displaystyle \operatorname{findpeaks}_M^{\,0}(S_{\mathrm{IAA}}:|\theta_g|\le70^\circ)$, weak-peak filter (30 \%)",
                  r"then, strongest first: drop any other peak within $\delta_{\min}$"],
             does="reads M peaks with no spacing, then keeps the strongest of each 3° cluster.",
             io="the spectrum in; IAA's own output (“Hof raw”) out.",
             why=["Hof's IAA order: peaks first, clusters after (Take_only_strongest_peak).",
                  f"Short of two on {short_pct('IAA (Hof raw)'):.0f} % of pair scenes.",
                  "Here the second peak is far away and weak: the filter drops it."],
             syms=["fp", "SIAA", "that", "M", "dmin", "theta", "tstar"],
             ex={"that": V("iaa_4", "peaks") + r" $\to$ " + V("iaa_4", "raw"), "M": "2", "dmin": r"3^\circ", "tstar": gt_txt("pair")},
             code=f"HofDOA._read_db ({loc(HF, '_read_db')}), _one_per_cluster ({loc(HF, '_one_per_cluster')})"),
        refine_block("iaa_5", "IAA", "IAA (Hof raw)", "IAA"),
    ],
    pseudo=[(r"if $\arg\max_g s(\theta_g)\in\{1,G\}$: \textbf{return} $\emptyset$", "as ML", 1, "_skip_edge_ml"),
            (r"$\eta_g\leftarrow1/G$", "flat start", 1, "iaa"),
            (r"for pass $=1..10$: $\mathbf R_\eta\leftarrow\tilde{\mathbf A}\operatorname{diag}(\eta)\tilde{\mathbf A}^H$; "
             r"update every $\eta_g$", "weighted least squares per atom", 2, "iaa"),
            (r"\quad if $\operatorname{mean}_g|\Delta\eta_g|^2<10^{-6}$: break", "converged", 2, "iaa"),
            (r"$S_{\mathrm{IAA}}\leftarrow10\log_{10}\eta$ at the beamscan's peak level", "comparable spectrum", 3, "iaa"),
            (r"findpeaks (no spacing), weak-peak filter, one per $\delta_{\min}$ cluster", "own output", 4, "_read_db, _one_per_cluster"),
            (r"$\hat{\boldsymbol\theta}\leftarrow\operatorname{ml\_refine\_count}(\mathbf X,\text{own},M)$", "fit M sources (section " + str(sec("ref")) + r")", 5,
             "ml_refine_count")],
    pseudo_syms=["s", "thg", "G", "eta", "Reta", "deta", "Ad", "SIAA", "dmin", "mlrc", "X", "M", "thatv"],
)

# ---------------------------------------------------------------- 8. DU-MFOCUSS + prior refine
du_meta = duw["meta"] if duw else None
ALGS["du"] = dict(
    name="DU-MFOCUSS + prior refine", theme="DUNCS",
    sub="Bench row “DU-MFOCUSS + prior refine”: MFOCUSS unrolled with learned per-layer shifts on λ and p",
    inp=IN_X, out=r"$\hat{\boldsymbol\theta}$ \small($M$)",
    intro=[("What:", "MFOCUSS's own layers with learned shifts on λ and p, both inside (0, 1). Then a MAP refinement."),
           ("Special case:", f"all coefficients 0 give MFOCUSS tuned (section {sec('mft')}) exactly."),
           ("Learned:", "12 coefficients per count; trained by an evolution strategy, no backprop.")],
    diag_syms=["X", "N", "T", "lam0", "dlam", "lam", "p", "Bm", "thraw", "thref", "thatv"], diag_ex=EX0,
    notes=f"DUHofMFOCUSS.__call__ ({loc(DUF, '__call__')}); ml_refine_count ({loc(EV, 'ml_refine_count')}); "
          f"du_deploy ({loc(EV, 'du_deploy')}).",
    blocks=[
        dict(title="MFOCUSS front end", arrow=r"$\gamma^{(0)},\ (\lambda^0_k,p^0_k)$", fig="du_1", scene="pair",
             eqs=[r"$\displaystyle \gamma^{(0)}_g=\frac{s(\theta_g)}{\lVert s\rVert_2},\qquad"
                  r"(\lambda^0_k,p^0_k)=(\hat\lambda,\hat p)\ \text{of MFOCUSS tuned (section " + str(sec("mft")) + r", block 2)}$"],
             does="runs MFOCUSS tuned's start: beamscan weights and its per-scene λ and p.",
             io="the snapshots in; starting weights and the anchor schedule out.",
             why=["DU changes only the schedule; the rest stays Hof's.",
                  "So DU holds MFOCUSS tuned as its special case."],
             syms=["gamma", "s", "thg", "lam0", "lphat", "k", "theta", "tstar"],
             ex={"lam0": V("du_1", r"\lambda^0") + ", " + V("du_1", "p^0"), "tstar": gt_txt("pair")},
             code=f"DUHofMFOCUSS.schedules ({loc(DUF, 'schedules')}) -> HofDOA.mfocuss_schedules ({loc(HF, 'mfocuss_schedules')})"),
        dict(title="Learned layer shifts", arrow=r"$(\lambda_k,p_k)$", fig="du_2", scene="learned weights (Synth); pair: the example scene's schedule",
             eqs=[r"$\displaystyle \Delta^{\lambda}_k=\Delta_{\max}\tanh\Big(\frac{1}{\Delta_{\max}}\sum_{b=0}^{5}"
                  r"\vartheta^{\lambda}_b\cos\frac{\pi b(k-1)}{K-1}\Big),\quad\Delta^{p}_k\ \text{likewise}$",
                  r"$\displaystyle \operatorname{logit}\lambda_k=\operatorname{logit}\lambda^0_k+\Delta^{\lambda}_k,\qquad"
                  r"\operatorname{logit}p_k=\operatorname{logit}p^0_k+\Delta^{p}_k$"],
             does="shifts each layer's λ and p in log-odds by a smooth learned amount.",
             io="MFOCUSS's schedule in; DU's schedule out, both strictly inside (0, 1).",
             why=["six cosines per shift: few weights, smooth over the 50 layers.",
                  "the log-odds map keeps λ and p inside (0, 1); Δ = 0 gives MFOCUSS exactly.",
                  f"DU's own output vs MFOCUSS tuned's: {words('DU-MFOCUSS (raw)', 'MFOCUSS tuned (raw)')}."],
             syms=["dlam", "dmax", "logit", "vth", "lam0", "lam", "p", "k", "K"],
             ex={"lam": V("du_2", r"\lambda_k\ (pair)"), "p": V("du_2", r"p_k\ (pair)"),
                 "dmax": V("du_2", r"\Delta_{\max}"), "K": "50"},
             code=f"DUHofMFOCUSS.shifts ({loc(DUF, 'shifts')}), bounded ({loc(DUF, 'bounded')}), schedules ({loc(DUF, 'schedules')})"),
        dict(title="Unrolled MFOCUSS layers", arrow=r"$\mathbf B$", fig="du_3", scene="pair",
             eqs=[r"$\displaystyle \omega_i=\frac{\sqrt{\varsigma_i}}{\varsigma_i+\sqrt{\lambda_k}},\quad"
                  r"\gamma_g\leftarrow\Big(\tfrac1T\sum_t|B_{gt}|^2\Big)^{1-p_k/2}$",
                  r"the MFOCUSS layer of section " + str(sec("mfocuss")) + r", with DU's $(\lambda_k,p_k)$"],
             does="runs Hof's MFOCUSS layers with DU's schedule.",
             io="the weights and DU's schedule in; the source estimate out.",
             why=["the same code as MFOCUSS: only the schedule differs.",
                  "The plot shows DU's layers against MFOCUSS tuned's last one."],
             syms=["om", "vs", "lam", "p", "gamma", "Bm", "T", "k", "theta", "tstar"],
             ex={"lam": V("du_3", r"\lambda_k"), "k": V("du_3", "layers run") + " layers run", "tstar": gt_txt("pair")},
             code=f"HofDOA.mfocuss_core ({loc(HF, 'mfocuss_core')}) via HofDOA.mfocuss ({loc(HF, 'mfocuss')})"),
        dict(title="Power spectrum + peaks", arrow=r"$\hat{\boldsymbol\theta}^{\mathrm{raw}}$", fig="du_4", scene="pair",
             eqs=[r"$S_{\mathrm{MF}}(\theta_g)=\text{MFOCUSS's power spectrum of }\mathbf B,\quad"
                  r"\operatorname{findpeaks}_M^{\,\delta_{\min}}$"],
             does="reads DU's own angles as MFOCUSS reads its own.",
             io="the source estimate in; DU's own output (“DU-MFOCUSS (raw)”) out.",
             why=["the same read-out keeps DU comparable to MFOCUSS, block for block.",
                  f"Short of two on {short_pct('DU-MFOCUSS (raw)'):.0f} % of pair scenes (MFOCUSS tuned: {short_pct('MFOCUSS tuned (raw)'):.0f} %)."],
             syms=["SMF", "Bm", "thg", "fp", "thraw", "dmin", "M", "theta", "tstar"],
             ex={"thraw": V("du_4", "raw (DU)"), "dmin": r"3^\circ", "M": "2", "tstar": gt_txt("pair")},
             code=f"HofDOA.mfocuss ({loc(HF, 'mfocuss')})"),
        dict(title="ML refine, edge angles kept", arrow=r"$\hat{\boldsymbol\theta}^{\mathrm{ref}}$", fig="du_5", scene="pair",
             eqs=[r"$\displaystyle \hat{\boldsymbol\theta}^{\mathrm{ref}}=\operatorname{ML\text{-}AP}\big(\mathbf X;\ "
                  r"\text{seeds}=\hat{\boldsymbol\theta}^{\mathrm{raw}},\ \text{climb}\big)$, all $M$ angles"],
             does="runs the shared refinement from DU's angles, keeping cone-edge angles.",
             io="DU's own angles in; M refined angles out.",
             why=["it is one candidate of the prior search (block 6), so all M angles are kept.",
                  "Dropping edge angles for DU was tested on dev and not adopted (du_edge_check)."],
             syms=["MLAP", "thref", "thraw", "X", "fm", "M", "theta", "tstar"],
             ex={"thref": V("du_5", r"\hat\theta"), "thraw": V("du_5", "seeds"), "M": "2", "tstar": gt_txt("pair")},
             code=f"ml_refine_count(drop_edge=False) ({loc(EV, 'ml_refine_count')}); REFINE_KEEP_EDGE ({loc(EV, 'REFINE_KEEP_EDGE')})"),
        dict(title="Prior refine (MAP near DU's angles)", arrow=r"$\hat{\boldsymbol\theta}$", fig="du_6", scene="pair",
             eqs=[r"$\displaystyle \hat{\boldsymbol\theta}=\arg\min_{\boldsymbol\theta\in\mathcal C}\ "
                  r"w(\rho)\,NT\ln\operatorname{tr}\!\big[\mathbf P_A^\perp(\boldsymbol\theta)\hat{\mathbf R}\big]"
                  r"+\sum_{m}\big(\theta_m-\hat\theta^{\mathrm{raw}}_m\big)^2$",
                  r"$\displaystyle w(\rho)=W_{\mathrm{inc}}^{\,1-\rho}\,W_{\mathrm{coh}}^{\,\rho},\quad"
                  r"\rho\ \text{at}\ \hat{\boldsymbol\theta}^{\mathrm{ref}}$"],
             does="trades the ML fit against the move from DU's own angles.",
             io="DU's angles and their refinement in; the deployed pair out.",
             why=["the plain refinement can jump to a wrong pair the fit prefers; the prior limits that.",
                  "Coherent pairs bias the fit, so a smaller w pulls harder to DU's angles."],
             syms=["thatv", "Cset", "w", "WW", "rho", "N", "T", "Pp", "R", "thraw", "thref", "m"],
             ex={"rho": V("du_6", r"\rho"), "w": V("du_6", r"w(\rho)"),
                 "WW": (f"{du_meta['w_inc']:.0f}, {du_meta['w_coh']:.0f}" if du_meta else "--"),
                 "thatv": V("du_6", r"\hat{\boldsymbol\theta}"), "N": "5", "T": "8"},
             note=f"One source, or fewer than M angles: the deployed output is the refinement. Window ±6 deg on the 0.1-deg grid "
                  f"(DU_PRIOR_WIN_DEG {loc(EV, 'DU_PRIOR_WIN_DEG')}); W_inc, W_coh at {loc(EV, 'DU_PRIOR_W_INC')}. "
                  f"Example GOSPA raw / plain refine / prior: {V('du_6', 'GOSPA raw / ML refine / prior')} deg.",
             code=f"du_deploy ({loc(EV, 'du_deploy')}), fit_pairs ({loc(EV, 'fit_pairs')}), coherence ({loc(EV, 'coherence')})"),
    ],
    pseudo=[(r"$(\lambda^0_k,p^0_k)\leftarrow(\hat\lambda,\hat p)$ of MFOCUSS tuned; $\gamma\leftarrow s/\lVert s\rVert_2$",
             "MFOCUSS tuned's start", 1,
             "DUHofMFOCUSS.schedules"),
            (r"$\operatorname{logit}\lambda_k\leftarrow\operatorname{logit}\lambda^0_k+\Delta^{\lambda}_k$, $p_k$ likewise",
             "learned schedule, inside (0, 1)", 2, "DUHofMFOCUSS.shifts, bounded"),
            (r"run MFOCUSS's layers with $(\lambda_k,p_k)$ $\to\mathbf B$", "sparse recovery", 3, "HofDOA.mfocuss"),
            (r"$\hat{\boldsymbol\theta}^{\mathrm{raw}}\leftarrow$ peaks of $S_{\mathrm{MF}}$", "DU's own output", 4, "HofDOA.mfocuss"),
            (r"$\hat{\boldsymbol\theta}^{\mathrm{ref}}\leftarrow\operatorname{ml\_refine\_count}(\mathbf X,"
             r"\hat{\boldsymbol\theta}^{\mathrm{raw}},M)$, edges kept", "the fit's own pair near DU's", 5, "ml_refine_count"),
            (r"if $M<2$ or a count is short: \textbf{return} $\hat{\boldsymbol\theta}^{\mathrm{ref}}$", "the prior is for pairs", 6,
             "du_deploy"),
            (r"$\rho\leftarrow$ coherence at $\hat{\boldsymbol\theta}^{\mathrm{ref}}$; $w\leftarrow W_{\mathrm{inc}}^{1-\rho}W_{\mathrm{coh}}^{\rho}$",
             "how far to trust the fit", 6, "coherence, du_deploy"),
            (r"$\hat{\boldsymbol\theta}\leftarrow\arg\min_{\mathcal C}w\,NT\ln\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]"
             r"+\sum_m(\theta_m-\hat\theta^{\mathrm{raw}}_m)^2$", "MAP pair near DU's angles", 6, "du_deploy, fit_pairs")],
    pseudo_syms=["lam0", "lphat", "dlam", "logit", "lam", "p", "gamma", "s", "Bm", "SMF", "thraw", "thref", "mlrc", "X", "rho", "w", "WW", "Cset", "Pp", "R", "N", "T", "M", "thatv"],
)


# ---------------------------------------------------------------- the networks
NOPT = {s: J(f"net_optimum_{s}_dec07.json") for s in ("dev", "held")}   # frozen: "deployed" = before 12-07


def nopt(key, s="dev"):
    """A Task-62 comparison on dev (or held-out) scenes: 'beats X, ties Y, trails Z of 15 cells'."""
    d = NOPT[s]
    if not d or key not in d["types"] or not sum(d["types"][key]["all"].values()):
        return "[pending: net_optimum]"
    t = d["types"][key]["all"]
    return f"beats/ties/trails {t['beats']}/{t['ties']}/{t['trails']} of {sum(t.values())} {s} cells"


SSN_TWO = 'o["SubspaceNet-MUSIC"] = ssn_refine(' in _E_SRC        # the deployed row ends in the two-start refine
SYM.update({
    "Win": (r"\mathbf W_{\mathrm{in}}", "input projection to the model width", "--"),
    "Ppos": (r"\mathbf P_{\mathrm{pos}}", "learned position embedding, one row per token", "--"),
    "vh": (r"\mathbf v,\ \mathbf v_\sigma", r"angle head and uncertainty head weights", "--"),
    "sl": (r"\sigma_{\mathrm{lo}},\,\sigma_{\mathrm{hi}}", r"range of $\sigma_m$", "deg"),
    "thsn": (r"\hat{\boldsymbol\theta}^{\mathrm{SN}}", "SubspaceNet's own angles (block 5)", "deg"),
    "thmu": (r"\hat{\boldsymbol\theta}^{\mathrm{MU}}", "Hof's MUSIC angles on the same snapshots", "deg"),
    "thab": (r"\boldsymbol\theta^{a},\,\boldsymbol\theta^{b}", "the refinement's result from each start", "deg"),
    "eps": (r"\varepsilon(\boldsymbol\theta)", "share of the snapshot power the angles leave unexplained", "\\%"),
})


SDC = J("ssn_domain_check.json")          # deck/ssn_domain_check.py: SubspaceNet's last stage per training domain


def sdc_word(dom, s, key):
    """'beats in 1, ties in 4, trails in 0 of 5 dev cells' from ssn_domain_check.json."""
    if not SDC:
        return "[pending: ssn_domain_check]"
    t = SDC["verdict"][dom][s][key]
    return f"beats/ties/trails {t['beats']}/{t['ties']}/{t['trails']} of {sum(t.values())} {s} cells"


def nmean(row, s="dev"):
    """Mean GOSPA of a Task-62 row over the pair cells (dev or held-out), from the frozen net_optimum file."""
    v = [c[row] for k, c in NOPT[s]["cells"].items() if not k.startswith("single|")]
    return sum(v) / len(v)


def ssn_alg():
    blocks = [
        dict(title="Scale-free lag covariances", arrow=r"$\mathbf R_i$, $\tau\times2N\times N$", fig="ssn_1", scene="pair",
             eqs=[r"$\displaystyle \bar{\mathbf X}=\frac{\mathbf X}{\sqrt{\operatorname{mean}_{n,t}|X_{nt}|^2}},\quad"
                  r"\mathbf y_t=\bar{\mathbf x}_t-\operatorname{mean}_t\bar{\mathbf x}_t$",
                  r"$\displaystyle \mathbf R_\ell=\frac{1}{T-\ell-1}\sum_{t=1}^{T-\ell}\mathbf y_t\mathbf y_{t+\ell}^H,\quad \ell=0,\dots,\tau-1$"],
             does="builds τ lag covariances of the power-normalised snapshots; real and imaginary parts are stacked.",
             io="the snapshots in; a τ × 2N × N real tensor out.",
             why=["the network sees the scene's shape, not its power.",
                  "Lags carry the waveforms' time correlation: SubspaceNet's own design."],
             syms=["Xb", "Y", "Ri", "ell", "tau", "X", "T"], ex={"tau": V("ssn_1", r"\tau"), "T": "8"},
             code=f"SubspaceNet.get_learned_covariance ({loc(SN, 'get_learned_covariance')}), pre_processing ({loc(SN, 'pre_processing')})"),
        dict(title="Encoder–decoder CNN", arrow=r"$\mathbf C$, $N\times N$", fig="ssn_2", scene="pair",
             eqs=[r"$\displaystyle \mathbf C=\operatorname{CNN}(\mathbf R_0,\dots,\mathbf R_{\tau-1}),\quad"
                  r"\operatorname{AR}(x)=[\max(x,0);\ \max(-x,0)]$",
                  r"$\displaystyle \mathbf C\leftarrow\mathbf C/\lVert\mathbf C\rVert_2$ (spectral normalisation)"],
             does="maps the lag covariances to one complex N × N matrix.",
             io="the lag tensor in; the matrix C out.",
             why=["three convolutions down, three deconvolutions up, anti-rectifier activations: SubspaceNet as published.",
                  "Spectral normalisation keeps its scale fixed for the next block."],
             syms=["Cn", "CNN", "AR", "xr", "Ri", "tau", "N"], ex={"N": "5"},
             code=f"SubspaceNet.get_learned_covariance ({loc(SN, 'get_learned_covariance')})"),
        dict(title="Surrogate covariance", arrow=r"$\mathbf R_z$", fig="ssn_3", scene="pair",
             eqs=[r"$\displaystyle \mathbf R_z=\frac{\bar{\mathbf R}}{\operatorname{tr}\bar{\mathbf R}}+"
                  r"r\,\frac{\mathbf C^H\mathbf C+\mathbf I}{\operatorname{tr}(\mathbf C^H\mathbf C+\mathbf I)},\quad"
                  r"\bar{\mathbf R}=\tfrac1T\bar{\mathbf X}\bar{\mathbf X}^H$"],
             does="adds the CNN's correction to the normalised sample covariance, weighted by a learned r.",
             io="C and the snapshots in; the covariance MUSIC reads out.",
             why=["at r = 0 it is MUSIC on the sample covariance. Training starts there.",
                  f"Retrained from r = 0 on 20,000 scenes (was 0.1 on 5,000). "
                  f"Vs the old net: {nopt('SubspaceNet new | SubspaceNet deployed')}."],
             syms=["Rz", "Rb", "Xb", "Cn", "r", "T"], ex={"r": V("ssn_3", "r"), "T": "8"},
             note="Before 2026-12-07 the 11-30 retrain started from r = 0.1 and ended below MUSIC + ML refine on multipath.",
             code=f"SubspaceNet.get_learned_covariance ({loc(SN, 'get_learned_covariance')}); residual_weight ({loc(SN, 'residual_weight_init')})"),
        dict(title="MUSIC spectrum", arrow=r"$S_{\mathrm{SN}}(\theta)$", fig="ssn_4", scene="pair",
             eqs=[r"$\displaystyle S_{\mathrm{SN}}(\theta)=10\log_{10}\frac{1}{\lVert\mathbf E_n^H\tilde{\mathbf a}(\theta)\rVert^2},"
                  r"\quad \mathbf E_n\text{ of }\mathbf R_z+10^{-6}\mathbf I$",
                  r"grid: $-70^\circ$ to $70^\circ$ in $0.0625^\circ$ steps"],
             does="computes MUSIC on the surrogate covariance.",
             io="the surrogate covariance in; a spectrum out.",
             why=["a differentiable classical readout: the network only has to fix the covariance.",
                  "The plot compares it with the same readout on the plain covariance."],
             syms=["SSN", "En", "at", "Rz", "Rb", "theta", "tstar"], ex={"tstar": gt_txt("pair")},
             code=f"MUSIC.forward ({loc(MU, 'forward')})"),
        dict(title="Peak read-out", arrow=r"$\hat{\boldsymbol\theta}$", fig="ssn_5", scene="pair",
             eqs=[r"$\displaystyle \{\hat\theta_m\}=$ the $M$ largest local maxima of $S_{\mathrm{SN}}$, at least $8^\circ$ apart"],
             does="takes the M strongest spectrum peaks, at least 8° apart.",
             io="the spectrum in; M angles out (SubspaceNet's own output).",
             why=["always M angles: the readout never comes up short.",
                  "Its 8° spacing is the published model's; the refinement below re-fits the pair."],
             syms=["SSN", "that", "M", "theta", "tstar"], ex={"that": V("ssn_5", "raw"), "M": "2", "tstar": gt_txt("pair")},
             code=f"MUSIC._peak_finder_1d ({loc(MU, '_peak_finder_1d')})"),
    ]
    if SSN_TWO and "ssn_6" in VALS:
        blocks.append(dict(
            title="Two-start ML refine", arrow=r"$\hat{\boldsymbol\theta}$", fig="ssn_6",
            scene=f"Scene: {V('ssn_6', 'scene')}, Synth→Synth. Picked as the first bench scene where MUSIC's climb wins",
            eqs=[r"$\displaystyle \boldsymbol\theta^{a}=\operatorname{ml\_refine\_count}(\mathbf X,\hat{\boldsymbol\theta}^{\mathrm{SN}},M),\quad"
                 r"\boldsymbol\theta^{b}=\operatorname{ml\_refine\_count}(\mathbf X,\hat{\boldsymbol\theta}^{\mathrm{MU}},M)$",
                 r"$\displaystyle \varepsilon(\boldsymbol\theta)=\frac{\lVert\mathbf P_A^{\perp}(\boldsymbol\theta)\mathbf X\rVert_F^2}"
                 r"{\lVert\mathbf X\rVert_F^2}$",
                 r"$\displaystyle \hat{\boldsymbol\theta}=\begin{cases}\boldsymbol\theta^{b}&\varepsilon(\boldsymbol\theta^{b})"
                 r"<\varepsilon(\boldsymbol\theta^{a})\\ \boldsymbol\theta^{a}&\text{otherwise}\end{cases}$, then the cone-edge drop"],
            does="refines from SubspaceNet's angles and from MUSIC's; keeps the pair that explains more power. "
                 "Synthetic-trained net only.",
            io="SubspaceNet's and MUSIC's angles in; M angles out. A cone-edge angle is dropped.",
            why=["At r = 0 SubspaceNet is MUSIC: MUSIC's refined pair is its special case.",
                 f"Own-angle refine vs MUSIC + ML refine, dev: {nopt('SubspaceNet new + refine | MUSIC + ML refine')}.",
                 f"Two starts, dev: {nopt('SubspaceNet new + refine2 | MUSIC + ML refine')}; "
                 f"held-out: {nopt('SubspaceNet new + refine2 | MUSIC + ML refine', 'held')}."],
            syms=["mlrc", "thab", "thsn", "thmu", "eps", "Pp", "X", "M", "thatv", "s", "theta", "tstar"],
            ex={"thsn": V("ssn_6", r"\hat{\boldsymbol\theta}^{\mathrm{SN}}"), "thmu": V("ssn_6", r"\hat{\boldsymbol\theta}^{\mathrm{MU}}"),
                "thab": V("ssn_6", "a") + "; " + V("ssn_6", "b"),
                "eps": V("ssn_6", "ra") + " %, " + V("ssn_6", "rb") + " %",
                "thatv": V("ssn_6", r"\hat\theta"), "X": r"$5\times8$", "M": "2", "tstar": V("ssn_6", r"\theta^\ast")},
            note="The DataSim-trained net skips this block and reports its own angles (eval_150.SSN_REFINE_DOMS): "
                 f"its raw vs this block, dev: {sdc_word('datasim', 'dev', 'SubspaceNet raw | SubspaceNet + ML refine')}; "
                 f"held-out: {sdc_word('datasim', 'held', 'SubspaceNet raw | SubspaceNet + ML refine')} "
                 "(deck/ssn_domain_check.py). "
                 "The code compares the norm ratio, not its square: the same choice. On a tie the network's climb is kept. "
                 f"Pair-cell mean GOSPA, held-out: own-angle refine {nmean('SubspaceNet new + refine', 'held'):.2f}°, "
                 f"two starts {nmean('SubspaceNet new + refine2', 'held'):.2f}°, MUSIC + ML refine {nmean('MUSIC + ML refine', 'held'):.2f}°.",
            code=f"two_start ({loc(EV, 'two_start')}), ssn_refine ({loc(EV, 'ssn_refine')}), resid ({loc(EV, 'resid')})"))
    pseudo = [(r"$\bar{\mathbf X}\leftarrow\mathbf X/\mathrm{rms}$; $\mathbf R_\ell\leftarrow$ lag covariances, $\ell<\tau$",
               "scale-free input", 1, "pre_processing"),
              (r"$\mathbf C\leftarrow\operatorname{CNN}(\mathbf R_{0..\tau-1})$; $\mathbf C\leftarrow\mathbf C/\lVert\mathbf C\rVert_2$",
               "learned correction", 2, "conv/deconv, SpectralNormalization"),
              (r"$\mathbf R_z\leftarrow\bar{\mathbf R}/\operatorname{tr}\bar{\mathbf R}+r(\mathbf C^H\mathbf C+\mathbf I)/\operatorname{tr}(\cdot)$",
               "surrogate covariance", 3, "get_learned_covariance"),
              (r"$\mathbf E_n\leftarrow$ smallest $N-M$ eigenvectors of $\mathbf R_z$; $S_{\mathrm{SN}}\leftarrow1/\lVert\mathbf E_n^H\tilde{\mathbf a}\rVert^2$",
               "MUSIC readout", 4, "MUSIC.forward"),
              (r"$\hat{\boldsymbol\theta}\leftarrow M$ largest peaks $8^\circ$ apart", "own output", 5, "_peak_finder_1d")]
    if SSN_TWO:
        pseudo += [(r"$\boldsymbol\theta^{a}\leftarrow\operatorname{ml\_refine\_count}(\mathbf X,\hat{\boldsymbol\theta}^{\mathrm{SN}},M)$; "
                    r"$\boldsymbol\theta^{b}\leftarrow\operatorname{ml\_refine\_count}(\mathbf X,\hat{\boldsymbol\theta}^{\mathrm{MU}},M)$",
                    "refine from both starts (synthetic-trained net; the DataSim one returns step 5)", 6, "two_start"),
                   (r"$\hat{\boldsymbol\theta}\leftarrow$ the one with smaller $\varepsilon$; drop a cone-edge angle",
                    "never trail MUSIC + ML refine", 6, "two_start, drop_cone_edge")]
    return dict(
        name="SubspaceNet-MUSIC" + (" + ML refine" if SSN_TWO else ""), theme="SubspaceNet",
        sub=("Bench row “SubspaceNet + ML refine”: a CNN corrects the covariance; MUSIC reads it out. "
             "Two refines keep the better fit") if SSN_TWO else
            "Bench row “SubspaceNet-MUSIC”: a CNN corrects the covariance, MUSIC reads it out",
        inp=IN_X, out=r"$\hat{\boldsymbol\theta}$ \small($M$)",
        intro=[("What:", "a CNN learns a covariance correction; MUSIC reads the angles off it."),
               ("Size:", "about 43k weights; unchanged by the 20,000-scene retrain."),
               ("Special case:", "the CNN weight r = 0 gives MUSIC on the sample covariance.")],
        diag_syms=["X", "N", "T", "Ri", "tau", "Cn", "Rz", "SSN", "thatv"], diag_ex=dict(EX0, tau="7"),
        notes=f"SubspaceNet.forward ({loc(SN, 'forward')}) via eval_150.md_; the bench gives M, so the count head is unused.",
        blocks=blocks, pseudo=pseudo,
        pseudo_syms=["X", "Xb", "Ri", "ell", "tau", "CNN", "Cn", "Rz", "Rb", "r", "En", "at", "SSN", "M", "N", "thatv"]
        + (["mlrc", "thab", "thsn", "thmu", "eps"] if SSN_TWO else []))


def former_alg(key, pre, name, row, size_txt, why_net, why_map):
    return dict(
        name=name, theme="SubspaceNet",
        sub=f"Bench row “{row}”: a transformer proposes angles with uncertainties; a MAP search reads them out",
        inp=IN_X, out=r"$\hat{\boldsymbol\theta}$ \small($M$)",
        intro=[("What:", "a transformer encoder over covariance and snapshot tokens; one decoder query per source."),
               ("Readout:", "a MAP search: the ML fit weighed against the network's angles and uncertainties."),
               ("Size:", size_txt)],
        diag_syms=["X", "N", "T", "Z", "Hm", "d", "mu", "sig", "beta", "thatv"],
        diag_ex=dict(EX0, d=V(f"{pre}_2", "d")),
        notes=f"DoAFormerLite._decode ({loc(LT, '_decode')}), DoAFormer.forward ({loc(DF, 'forward')}), "
              f"map_joint_refine ({loc(LT, 'map_joint_refine')}).",
        blocks=[
            dict(title="Tokens", arrow=r"$\mathbf Z$, $13\times2N$", fig=f"{pre}_1", scene="pair",
                 eqs=[r"$\displaystyle \mathbf z_n=\frac{[\operatorname{Re}\hat{\mathbf R}_{n,:}\ \ \operatorname{Im}\hat{\mathbf R}_{n,:}]}"
                      r"{\lVert\hat{\mathbf R}\rVert_F},\ n\le N;\qquad \mathbf z_{N+t}=\frac{[\operatorname{Re}\mathbf x_t^T\ \ "
                      r"\operatorname{Im}\mathbf x_t^T]}{\lVert\mathbf X\rVert_F},\ t\le T$"],
                 does="turns the covariance rows and the snapshots into 13 real tokens.",
                 io="the snapshots in; a 13 × 10 token matrix out.",
                 why=["covariance rows give the second-order picture; snapshots keep the phases a covariance averages.",
                      "Each normalised: the network sees no absolute power."],
                 syms=["Z", "zn", "R", "xt", "X", "fro", "N", "T"], ex={"Z": V(f"{pre}_1", "tokens").replace(r" \times ", r"$\times$"), "N": "5", "T": "8"},
                 code=f"DoAFormer._tokens ({loc(DF, '_tokens')})"),
            dict(title="Transformer encoder", arrow=r"$\mathbf H$, $13\times d$", fig=f"{pre}_2", scene="pair",
                 eqs=[r"$\displaystyle \mathbf H\leftarrow\operatorname{LN}(\mathbf Z\mathbf W_{\mathrm{in}})+\mathbf P_{\mathrm{pos}}$",
                      r"$\displaystyle \text{each layer:}\ \ \mathbf H\leftarrow\operatorname{LN}\big(\mathbf H+\operatorname{MHA}(\mathbf H)\big),"
                      r"\ \ \mathbf H\leftarrow\operatorname{LN}\big(\mathbf H+\operatorname{FFN}(\mathbf H)\big)$"],
                 does="lets every token attend to every other, layer by layer.",
                 io="the tokens in; the memory, one row per token, out.",
                 why=["attention relates sensors and snapshots without a fixed geometry prior.",
                      "Position embeddings tell the tokens apart: sensor identity matters."],
                 syms=["Hm", "Z", "Win", "Ppos", "LN", "MHA", "FFN"],
                 ex={"Hm": "13 × " + V(f"{pre}_2", "d") + ", after " + V(f"{pre}_2", "layers") + " layers"},
                 note="Post-LN transformer layers (PyTorch nn.TransformerEncoderLayer), ReLU, dropout off in evaluation. "
                      "The plot is the last encoder layer's attention, averaged over heads.",
                 code=f"DoAFormer.forward ({loc(DF, 'forward')}), input_proj / encoder"),
            dict(title="Decoder: angle and uncertainty", arrow=r"$\mu_m,\ \sigma_m$", fig=f"{pre}_3", scene="pair",
                 eqs=[r"$\displaystyle [\mathbf d_1\cdots\mathbf d_M]=\operatorname{Decoder}([\mathbf q_1\cdots\mathbf q_M],\mathbf H)$",
                      r"$\displaystyle \mu_m=70^\circ\tanh(\mathbf v^T\mathbf d_m),\quad"
                      r"\sigma_m=\sigma_{\mathrm{lo}}\Big(\frac{\sigma_{\mathrm{hi}}}{\sigma_{\mathrm{lo}}}\Big)^{\operatorname{sigmoid}(\mathbf v_\sigma^T\mathbf d_m)}$"],
                 does="decodes one learned query per source into an angle and its uncertainty.",
                 io="the memory in; M angles and M uncertainties out.",
                 why=why_net,
                 syms=["dm", "qm", "Hm", "mu", "sig", "vh", "sl", "M", "theta", "tstar"],
                 ex={"mu": V(f"{pre}_3", r"\mu"), "sig": V(f"{pre}_3", r"\sigma"), "sl": r"$0.05^\circ$, $30^\circ$",
                     "M": "2", "tstar": gt_txt("pair")},
                 note="Bias terms of the heads are omitted from the equation.",
                 code=f"DoAFormerLite._decode ({loc(LT, '_decode')})"),
            dict(title="Pair coherence → likelihood weight", arrow=r"$\beta$", fig=f"{pre}_4", scene="pair",
                 eqs=[r"$\displaystyle \mathbf P=\mathbf A^{+}\hat{\mathbf R}\mathbf A^{+H},\ \ \mathbf A=\mathbf A(\boldsymbol\mu),"
                      r"\quad \rho=\frac{|P_{12}|}{\sqrt{P_{11}P_{22}}}$",
                      r"$\displaystyle \beta=\beta_{\mathrm{inc}}^{\,1-\rho}\,\beta_{\mathrm{coh}}^{\,\rho}\ \ (M=2),"
                      r"\qquad \beta=\beta_{\mathrm{single}}\ \ (M=1)$"],
                 does="measures how coherent the proposed pair looks and sets the likelihood's weight.",
                 io="the snapshots and the network's angles in; β out.",
                 why=["coherent-looking pairs get a larger β: there the fit is trusted more.",
                      "Both end values are tuned on validation scenes, never on the bench."],
                 syms=["rho", "Pls", "A", "R", "beta", "bb", "bs", "mu", "M"],
                 ex={"rho": V(f"{pre}_4", r"\rho"), "beta": V(f"{pre}_4", r"\beta"),
                     "bb": V(f"{pre}_4", r"\beta_{\mathrm{inc}}") + ", " + V(f"{pre}_4", r"\beta_{\mathrm{coh}}"), "M": "2"},
                 note="P is the least-squares source covariance, (1/T) S S^H with S = A^+ X: rho equals DU's waveform coherence.",
                 code=f"DoAFormerLite.pair_coherence ({loc(LT, 'pair_coherence')}), _decode ({loc(LT, '_decode')})"),
            dict(title="MAP readout", arrow=r"$\hat{\boldsymbol\theta}$", fig=f"{pre}_5", scene="pair",
                 eqs=[r"$\displaystyle \hat{\boldsymbol\theta}=\arg\min_{\boldsymbol\theta}\ \beta\,NT\ln\operatorname{tr}"
                      r"\big[\mathbf P_A^\perp(\boldsymbol\theta)\hat{\mathbf R}\big]+\sum_m\frac{(\theta_m-\mu_m)^2}{2\sigma_m^2}$",
                      r"grid $0.1^\circ$, $\sigma_m\ge0.1^\circ$, $|\theta_m-\mu_m|\le\min(6^\circ,\kappa\sigma_m)$; parabolic sub-grid step"],
                 does="finds the angles that best balance the ML fit and the network's proposal.",
                 io="the snapshots, angles, uncertainties and β in; M angles out.",
                 why=why_map,
                 syms=["thatv", "beta", "N", "T", "Pp", "R", "thv", "mu", "sig", "kap"],
                 ex={"thatv": V(f"{pre}_5", r"\hat{\boldsymbol\theta}"), "kap": mval(V(f"{pre}_5", r"\kappa")), "N": "5", "T": "8",
                     "beta": V(f"{pre}_4", r"\beta")},
                 note=f"One source: the whole cone in 1-D. Pairs: ±6 deg windows, angles at least 3 grid steps apart. "
                      f"Example GOSPA network / MAP: {V(f'{pre}_5', 'GOSPA network / MAP')} deg.",
                 code=f"map_refine_c2f ({loc(LT, 'map_refine_c2f')}), map_joint_refine ({loc(LT, 'map_joint_refine')})"),
        ],
        pseudo=[(r"$\mathbf Z\leftarrow$ [covariance rows; snapshots], each normalised", "tokens", 1, "_tokens"),
                (r"$\mathbf H\leftarrow\operatorname{Encoder}(\operatorname{LN}(\mathbf Z\mathbf W_{\mathrm{in}})+\mathbf P_{\mathrm{pos}})$",
                 "relate all tokens", 2, "input_proj, encoder"),
                (r"$\mathbf d_m\leftarrow\operatorname{Decoder}(\mathbf q_m,\mathbf H)$; $\mu_m,\sigma_m$ from two heads",
                 "proposal with uncertainty", 3, "_decode"),
                (r"if $M=2$: $\rho\leftarrow$ coherence at $\boldsymbol\mu$; $\beta\leftarrow\beta_{\mathrm{inc}}^{1-\rho}\beta_{\mathrm{coh}}^{\rho}$; "
                 r"else $\beta\leftarrow\beta_{\mathrm{single}}$", "how far to trust the fit", 4, "pair_coherence"),
                (r"$\hat{\boldsymbol\theta}\leftarrow\arg\min\beta NT\ln\operatorname{tr}[\mathbf P_A^\perp\hat{\mathbf R}]+"
                 r"\sum_m(\theta_m-\mu_m)^2/2\sigma_m^2$ near $\boldsymbol\mu$", "MAP readout", 5, "map_refine_c2f"),
                (r"\textbf{return} $\operatorname{sort}(\hat{\boldsymbol\theta})$", "the estimates", 5, "map_joint_refine")],
        pseudo_syms=["Z", "Hm", "LN", "Win", "Ppos", "dm", "qm", "mu", "sig", "rho", "beta", "bb", "bs", "Pp", "R", "N", "T", "M", "thatv"])


def net_params(pre):
    return VALS[f"{pre}_2"]["weights"] if f"{pre}_2" in VALS else "?"


# ---------------------------------------------------------------- opening, special and closing slides


def build_algs():
    if (FIGS / "ssn_1.png").exists() and "ssn_1" in VALS:
        ALGS["ssn"] = ssn_alg()
    if "dfm_1" in VALS:
        tr = (J("task62_train_record.json") or {"runs": {}})["runs"]
        nll = {k: tr[f"DoAFormer+MAP dropout {k} synth"]["final_train_loss"] for k in ("0.1", "0")} if tr else None
        ALGS["dfm"] = former_alg(
            "dfm", "dfm", "DoAFormer + MAP readout", "DoAFormer",
            f"{net_params('dfm')} weights (d = {V('dfm_2', 'd')}, {V('dfm_2', 'layers')} encoder layers).",
            ["the same σ head as Lite: the readout needs each source's uncertainty.",
             (f"No dropout: with 0.1 it under-fit (train loss {nll['0.1']:.2f} vs {nll['0']:.2f})."
              if nll else "[pending: task62_train_record]"),
             f"Dev, vs the old DoAFormer row: {nopt('DoAFormer + MAP d0 | DoAFormer deployed')}."],
            ["the network proposes; the likelihood polishes within its uncertainty.",
             f"Held-out pair mean: network {nmean('DoAFormer + MAP d0 net only', 'held'):.2f}° "
             f"→ MAP {nmean('DoAFormer + MAP d0', 'held'):.2f}°.",
             f"Vs Lite: dev {nopt('DoAFormer + MAP d0 | Lite new')}; held-out {nopt('DoAFormer + MAP d0 | Lite new', 'held')}."])
    if "lite_1" in VALS:
        ALGS["lite"] = former_alg(
            "lite", "lite", "DoAFormer-Lite", "DoAFormer-Lite",
            f"{net_params('lite')} weights (d = {V('lite_2', 'd')}, {V('lite_2', 'layers')} encoder layers).",
            ["σ is trained by a Gaussian likelihood on the angle error, yet only its largest values go with clearly larger misses.",
             f"Retrained on 20,000 scenes, same size: {nopt('Lite new | Lite deployed')}."],
            ["a small network plus the ML fit: memory-light, close to the likelihood's accuracy.",
             f"Held-out pair mean: network {nmean('Lite new net only', 'held'):.2f}° → MAP {nmean('Lite new', 'held'):.2f}°.",
             "One source: β stays at the ML peak unless another β wins on validation (paired bootstrap)."])


def title_slide():
    sl = B.prs.slides.add_slide(B.prs.slide_layouts[6])
    text(sl, 0.8, 2.3, 11.7, 1.0, "DoA algorithms, block by block", size=36, bold=True, color=B.THEMES["Overview"][0])
    text(sl, 0.8, 3.35, 11.7, 0.6, "Every bench algorithm: block diagram, each block's equations, real output and purpose, "
         "then pseudocode", size=18, color=COL_SUB)
    text(sl, 0.8, 4.4, 11.7, 1.4, f"Scenes: the bench's own (deck/eval_150.py), Synth→Synth, synthetic weights · "
         f"Plots: deck/algo_deck_figures.py · Built by deck/build_algo_deck.py", size=13, color=COL_SUB)


def map_slide():
    n_ref = sum(1 for k in SECTIONS if k in ALGS and any(b["title"] == "Count-aware ML refinement" for b in ALGS[k]["blocks"])) + 1
    sl = slide("The algorithms in this deck", "Overview",
               f"{len(SECTIONS)} sections: {len(SECTIONS) - 1} bench rows and the refinement {n_ref} of them share")
    rows = [["§", "Algorithm", "Bench row", "Blocks", "Kind"]]
    kind = {"ml": "classical (Hof)", "ml2d": "classical", "mlap": "classical", "ref": "shared stage", "music": "classical (Hof) + refine",
            "mfocuss": "classical (Hof) + refine", "mft": "Hof + (λ, p) estimator + refine",
            "iaa": "classical (Hof) + refine", "du": "unfolded MFOCUSS",
            "ssn": "network + MUSIC", "dfm": "network + MAP", "lite": "network + MAP"}
    for i, k in enumerate(SECTIONS):
        if k in ALGS:
            a = ALGS[k]
            rows.append([str(i + 1), a["name"], re.search(r"“(.*?)”", a["sub"]).group(1) if "“" in a["sub"] else "--",
                         str(len(a["blocks"])), kind[k]])
    import build_compact_deck as C
    C.table(sl, 0.6, 1.2, 12.1, rows, [0.5, 4.2, 3.4, 0.9, 3.1], size=13, head_fill=B.THEMES["Overview"][0])
    text(sl, 0.6, 6.55, 12.1, 0.6, "Each section: block diagram → one slide per block → pseudocode. "
         "Symbols keep one meaning in the whole deck; every slide lists its own.", size=13, color=COL_SUB)


def scene_slide():
    sl = slide("Scenes and shared notation", "Overview", "Every plot runs the code on one of two bench scenes")
    s, p = META["single"], META["pair"]
    bullets(sl, LX, TOP + 0.1, 6.2, 3.4, [
        ("Array:", "5 elements, recorded 150-MHz pattern, 8 snapshots per scene."),
        ("Cone:", "estimates are searched within ±70°; the dictionary spans ±85°."),
        ("One source:", f"bench seed {s['seed']}, SNR {s['snr_db']:.1f} dB, truth {s['gt'][0]:.1f}°."),
        ("Pair:", f"multipath ≥15°, bench seed {p['seed']}, SNR {p['snr_db']:.1f} dB, truth {p['gt'][0]:.1f}°, {p['gt'][1]:.1f}°."),
        ("Why this pair:", "MUSIC finds one of the two; the refined rows find both. Each stage's effect shows."),
        ("Weights:", "the synthetic-trained networks, as the Synth→Synth column runs them.")])
    legend(sl, ["X", "xt", "N", "T", "M", "R", "a", "A", "PA", "Pp", "theta", "thv", "that", "thatv", "tstar", "dmin"],
           dict(EX0, M="1 or 2", R=r"$5\times5$", tstar=f"{s['gt'][0]:.1f}°; {p['gt'][0]:.1f}°, {p['gt'][1]:.1f}°".replace("°", r"$^\circ$"),
                dmin=r"3^\circ"), RX - 0.2, TOP + 0.05, RW + 0.2, BOTTOM - TOP - 0.1)
    notes(sl, f"Scenes picked by algo_deck_figures.pick_scenes ({loc(FG, 'pick_scenes')}) from the bench traces and rebuilt with "
              f"eval_150.cell_scenes ({loc(EV, 'cell_scenes')}).")


def du_why_slide():
    """The user: 'Explain in a dedicated slide the prior refine of the du mfocuss and why we need it, with an example plot'.
    The same slide as the long decks' (build_deck.add_du_prior_why_slide)."""
    sl = B.add_du_prior_why_slide()
    notes(sl, "Bench numbers: deck/du_prior_why.py -> du_prior_why.json (every scene's recomputed prior refine equals the "
              "bench's DU-MFOCUSS trace). Example: deck/prior_refine_example.py -> prior_refine_example.json / .png. "
              f"du_deploy ({loc(EV, 'du_deploy')}).")


# ---------------------------------------------------------------- build
def main():
    keys = [k for k in sys.argv[1:]] or SECTIONS
    build_algs()
    B.prs = Presentation()
    B.prs.slide_width, B.prs.slide_height = Inches(B.SLIDE_W), Inches(B.SLIDE_H)
    title_slide()
    B.add_explorer_alg_slide()                    # every block below is live in the DoA Explorer (12-10)
    map_slide(); scene_slide()
    for no, k in enumerate(SECTIONS, 1):
        if k not in keys:
            continue
        if k not in ALGS:
            print(f"section {k}: figures missing, skipped", flush=True)
            continue
        alg = ALGS[k]
        alg["key"] = k
        diagram_slide(no, alg)
        for i in range(len(alg["blocks"])):
            block_slide(no, alg, i)
            if k == "du" and i == len(alg["blocks"]) - 1:
                du_why_slide()
        pseudo_slides(no, alg)
        print(f"section {no} {k}: {len(alg['blocks'])} blocks", flush=True)
    out = OUT if not sys.argv[1:] else REPO / "data/simulations/Plots/algo/preview.pptx"
    pptx_runs.run_level_fonts(B.prs)   # every viewer: paragraph defaults onto the runs
    B.prs.save(out)
    print(f"SAVED {out} ({len(B.prs.slides)} slides)")
    for s in SCALE_LOG:
        print("LAYOUT", s)


if __name__ == "__main__":
    main()
