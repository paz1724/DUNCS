"""Check Claude's hard-seed results yourself, against the GUI and the presentation (2026-11-25).

The seed: multipath >= 25 deg, Sim->Sim, seed 1. Every number is recomputed from scratch with the bench's own
estimators (deck/eval_150.py) and scene generator (deck/doa_scenes.py). This script does NOT use the deck's study
script or the GUI's seed runner code: it is a second, independent implementation, and the reference here. Each number
is then compared with the same number from two other sources:
  - the GUI: what the page loads (deck/gui/doa_verify_data.json) and what it shows from the seed runner
    (/api/seed, /api/refine, /api/ingredients), if the runner is up;
  - the presentation: the data file its "A hard seed" slides are built from (data/simulations/results/
    ml_refine_hard_seed.json, written by deck/ml_refine_hard_seed.py).
One HTML report, one tab per topic, each with its plots, its comparison table and a plot of the differences, opens in
your browser at the end.

    python deck/check_hard_seed.py                  300 draws per row, as the presentation (15-30 min with the GUI test)
    python deck/check_hard_seed.py --draws 100      100 draws per row, as the GUI's default (5-15 min)
    python deck/check_hard_seed.py --noise-seed 7   other random draws: the numbers move a little, the verdicts should not
    python deck/check_hard_seed.py --no-gui         skip the seed runner (the GUI's data file is still checked)
    python deck/check_hard_seed.py --no-show        write the report, do not open it

The GUI checks need the seed runner: python deck/gui/seed_server.py (http://localhost:8790). The report is written to
data/simulations/results/check_hard_seed/report.html, with each figure as a PNG beside it.
"""
import sys, os, io, json, html, base64, argparse, threading, traceback, webbrowser, urllib.request, urllib.parse
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from statistics import NormalDist
import numpy as np

# ---- The seed and the study's settings ----
SCEN, COL, SEED = "multipath25", "Sim→Sim", 1          # SEED is 1-based, as the GUI numbers seeds
GUI_COL = "Sim-to-Sim"                                  # the same column as the traces and the GUI name it
TRACES = "data/simulations/results/eval_150_traces.npz"
GUI_DATA = "deck/gui/doa_verify_data.json"
GUI_URL = "http://localhost:8790"
DECK_DATA = "data/simulations/results/ml_refine_hard_seed.json"   # the presentation's numbers for this seed
DECK_PPTX = "G:/My Drive/DOA_AI/DOA_Algorithms_for_Implementation.pptx"
OUT = "data/simulations/results/check_hard_seed"
STREAM_SEEDS = (20261125, 20261126, 20261127)           # noise, waveforms, bootstrap: the deck's and the GUI's
MUSIC_DRAWS = 3000                          # MUSIC alone is cheap: this many fresh second waveforms
SNR_STEPS_DB = (6.0, 12.0)                  # the "more SNR" rows
BOOT_N, CI = 2000, 0.95                     # paired bootstrap resamples; interval coverage
ERR_CLIP_DEG = 90.0                         # the bench stores errors clipped here
SNR_BINS = 6                                # the cell chart's SNR bins
CELL_ROWS = ("ML-2D (joint)", "DoAFormer-Lite")
MAP_SPAN_DEG = 10.0                         # the fit map: this far around the truths and ML-2D's pick
FLOOR_DB = -30.0                            # spectra are drawn down to this [dB re top]
MUSIC_FLOOR_DB = -20.0                      # ... MUSIC's, in its own figure
VIEW_PAD_DEG = 15.0                         # the |est - peak| figures: this far beyond the truths
TINY = 1e-12                                # keeps a residual off zero in the likelihood profile
PCT = 100.0
FIG_DPI = 130                               # the report's figures
DIFF_FLOOR, DIFF_CEIL = 1e-12, 1e2          # the difference plots' axis: identical values sit on the floor
SUMMARY_BAR_H = 0.8                         # the summary plot: a tab's bars share this much of its row
SUMMARY_OTHER_COLOR = "#7b3294"             # ... a source with no colour of its own (Claude's numbers)
LABEL_CHARS = 58                            # a difference plot's row labels are cut to this many characters
# tolerances: stored values carry 6 decimals; the GUI's learned rows run on the GPU, this script on the CPU, which
# moves a network's output in the 5th decimal; the presentation stores each draw's error to 4 decimals
TOL_STORED, TOL_EXACT, TOL_LEARNED, TOL_PER_DRAW = 1e-5, 1e-6, 1e-3, 1e-4
LEARNED_ROWS = ("SubspaceNet-MUSIC", "DoAFormer", "DoAFormer + ML refine", "DoAFormer-Lite",
                "DU-MFOCUSS + prior refine", "DU-MFOCUSS (raw)", "DU-MFOCUSS-guarded")
GUI_TIMEOUT_S = (5, 1800)                   # the runner's ping; an ingredient test (300 draws: about 10 min)
# the ingredient rows, named as the GUI and the presentation name them
AS_DRAWN, NO_ECHO, REPLAY = "as drawn", "no echoes", "ρ = 0, the replay's waveform"
SNR_ROW = "+{d:g} dB SNR"
NEW_WAVE, SEED_NOISE = "ρ = {r:g}, new waveform", "ρ = {r:g}, this seed's noise"
VERDICT_NAMES = {"within the noise": "no different"}    # the runner's word for "no different"
# colours and markers: the three sources and the scene
TRUTH = dict(color="#2E7D32", ls="--", lw=1.2)
EST_COLOR, PEAK_COLOR, CURVE_COLOR, MUSIC_COLOR = "#B4531A", "0.55", "0.3", "#4E7A29"
SOURCES = {"mine": ("this script", "o", "#333333"), "gui": ("the GUI", "^", "#1f77b4"),
           "deck": ("the presentation", "s", "#d95f02")}
MISSING = None                              # a source without this number

# ---- What Claude reported (chat and deck): compared at the precision it was reported ----
REPORTED = {
    "GT [deg]": "-48.9, -10.5", "SNR [dB]": "7.2",
    "ML-2D's pick [deg]": "-41.9, -17.3",
    "unexplained power at ML-2D's pick [%]": "3.889", "unexplained power at the truths [%]": "4.979",
    "MUSIC (Hof raw) estimate [deg]": "-23.4",
    "IAA (Hof raw) estimate [deg]": "-17.1", "IAA's dropped peak [deg]": "38.5",
    "IAA's dropped peak [dB re top]": "-5.55", "Hof's weak-peak cut on IAA [dB re top]": "-4.94",
    "MFOCUSS (Hof raw) [deg]": "-23.6, -18.1", "MFOCUSS + ML refine [deg]": "-41.9, -17.3",
    "MFOCUSS's moves |est - peak| [deg]": "18.30, 0.80",
    "DoAFormer-Lite [deg]": "-40.16, -15.23", "Lite's likelihood peaks [deg]": "-41.9, -17.3",
    "Lite's gaps |est - peak| [deg]": "1.74, 2.07", "Lite's network-only estimate [deg]": "-40.14, -15.07",
    "Lite's MAP move [deg]": "0.16",
    "cell: seeds with a lower SNR": "20", "cell: ML-2D worse than (of 400)": "330",
    "cell: ML-2D in its SNR bin": "34 of 56", "cell: Lite worse than (of 400)": "398", "cell: Lite in its SNR bin": "54 of 56",
    "MUSIC on the seed's noise, as drawn [deg]": "-23.4",
    "MUSIC on the seed's noise, the replay's rho = 0 waveform [deg]": "-17.8",
    "the replay waveform's |rho^|": "0.58",
    "MUSIC on the seed's noise, no echoes [deg]": "-25.6",
    "MUSIC on the seed's noise, +6 dB [deg]": "-19.1", "MUSIC on the seed's noise, +12 dB [deg]": "-42.5, -15.1",
    "seed's noise, 3000 waveforms: MUSIC two peaks at rho = 0 [%]": "45.9",
    "seed's noise, 3000 waveforms: MUSIC two peaks at rho = 0.9 [%]": "1.1",
}
REPORTED_DRAWS = {     # the study's rows depend on the draw count (deck: 300; the GUI's default: 100)
    300: {"as drawn: median [deg]": "5.70", "seed's own draw [deg]": "6.88", "draws better than the seed's [%]": "61",
          "no echoes: median [deg]": "6.51", "+6 dB: median [deg]": "3.17", "+12 dB: median [deg]": "2.56",
          "new waveform rho = 0.9: median [deg]": "5.98", "new waveform rho = 0: median [deg]": "3.52",
          "MUSIC two peaks: as drawn / no echoes / +6 / +12 [%]": "20.3, 6.0, 69.0, 93.3",
          "MUSIC two peaks: new waveform rho = 0.9 / 0 [%]": "19.0, 74.0",
          "seed's noise, new waveform: ML-2D median rho = 0.9 / 0 [deg]": "11.43, 11.65"},
    100: {"as drawn: median [deg]": "5.3", "seed's own draw [deg]": "6.88", "draws better than the seed's [%]": "61",
          "no echoes: median [deg]": "6.6", "+6 dB: median [deg]": "3.0", "+12 dB: median [deg]": "2.5",
          "new waveform rho = 0.9: median [deg]": "5.4", "new waveform rho = 0: median [deg]": "3.2",
          "MUSIC two peaks: as drawn / no echoes / +6 / +12 [%]": "21, 7.0, 70, 94",
          "MUSIC two peaks: new waveform rho = 0.9 / 0 [%]": "17, 71",
          "seed's noise, new waveform: ML-2D median rho = 0.9 / 0 [deg]": "11.0, 10.7"},
}
REPORTED_VERDICTS = {NO_ECHO: "not lower", "+6 dB SNR": "lower", "+12 dB SNR": "lower", "ρ = 0, new waveform": "lower",
                     "ρ = 0, this seed's noise": "no different"}


# ======================================================================================================================
# Setup
# ======================================================================================================================
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=300, choices=(100, 300), help="draws per row (presentation: 300, GUI: 100)")
    ap.add_argument("--noise-seed", type=int, default=None, help="another seed for the random draws")
    ap.add_argument("--no-gui", action="store_true", help="skip the seed runner's checks")
    ap.add_argument("--gui-url", default=GUI_URL, help="the seed runner")
    ap.add_argument("--no-show", action="store_true", help="write the report without opening it")
    ap.add_argument("--gpu", action="store_true", help="let PyTorch use the GPU (default CPU: the runner may hold it)")
    return ap.parse_args()


def setup(args):
    """CPU unless asked, UTF-8 output, the repo root as working directory, then the bench (its models load here)."""
    if not args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.stdout.reconfigure(encoding="utf-8")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    os.chdir(root)
    sys.path.insert(0, root)
    sys.argv = [sys.argv[0]]                    # eval_150 parses its own argv at import
    import matplotlib
    matplotlib.use("Agg")                       # figures go into the report, not into windows
    import deck.eval_150 as E                   # builds every model (about a minute)
    import deck.doa_scenes as D
    return E, D


def progress(text):
    print(text, flush=True)


# ======================================================================================================================
# The report: tabs, each with subsections of text, tables and figures, written as one self-contained HTML file
# ======================================================================================================================
REPORT_CSS = """
body { font: 15px/1.5 "Segoe UI", system-ui, sans-serif; color: #1d2421; margin: 0; background: #f6f7f6; }
main { max-width: 1200px; margin: 0 auto; padding: 20px 32px 64px; background: #fff; min-height: 100vh; }
h1 { font-size: 25px; margin: 6px 0 2px; } h2 { font-size: 21px; margin: 18px 0 6px; }
h3 { font-size: 17px; margin: 26px 0 6px; border-bottom: 1px solid #e3e7e5; } p { margin: 6px 0; } .muted { color: #5d6b66; }
.tabs { display: flex; flex-wrap: wrap; gap: 4px; border-bottom: 2px solid #d9dfdc; margin: 14px 0 0; position: sticky;
        top: 0; background: #fff; padding-top: 6px; z-index: 2; }
.tabs button { font: inherit; font-size: 14px; border: 1px solid #d9dfdc; border-bottom: none; background: #f1f4f2;
               padding: 6px 12px; border-radius: 6px 6px 0 0; cursor: pointer; color: #1d2421; }
.tabs button.on { background: #fff; font-weight: 600; position: relative; top: 2px; border-color: #b9c4bf; }
.tabs button .ok { color: #1f6b43; } .tabs button .bad { color: #a32b2b; }
.toc { background: #f1f4f2; border: 1px solid #d9dfdc; border-radius: 6px; padding: 6px 14px; margin: 10px 0; font-size: 14px; }
.toc a { margin-right: 14px; } a { color: #0f6e5c; } img { max-width: 100%; border: 1px solid #e3e7e5; border-radius: 4px; }
table { border-collapse: collapse; margin: 8px 0 14px; font-size: 13.5px; }
th, td { border: 1px solid #dfe4e1; padding: 4px 9px; text-align: left; vertical-align: top; }
th { background: #f1f4f2; } td.num { font-family: Consolas, monospace; text-align: right; }
td.ok { color: #1f6b43; font-weight: 600; white-space: nowrap; } td.bad { color: #a32b2b; font-weight: 700; white-space: nowrap; }
td.na { color: #8a9692; white-space: nowrap; }
.summary { font-size: 17px; padding: 10px 16px; border-radius: 6px; margin: 10px 0; }
.summary.ok { background: #e6f4ec; border: 1px solid #9fd0b4; } .summary.bad { background: #fbe9e9; border: 1px solid #e3a3a3; }
pre { background: #fbe9e9; padding: 10px; overflow-x: auto; font-size: 12.5px; }
figure { margin: 10px 0 18px; } figcaption { color: #5d6b66; font-size: 13.5px; margin-top: 4px; }
"""
REPORT_JS = """
function showTab(t) {
  document.querySelectorAll('.tabs button').forEach(b => b.classList.toggle('on', b.dataset.t === t));
  document.querySelectorAll('section.tab').forEach(s => s.hidden = s.id !== 't' + t);
  history.replaceState(null, '', '#tab-' + t);
}
document.querySelectorAll('.tabs button').forEach(b => b.addEventListener('click', () => showTab(b.dataset.t)));
showTab(/^#tab-\\d+$/.test(location.hash) ? location.hash.slice(5) : '0');
"""


class Report:
    def __init__(self, title):
        self.title, self.tabs, self.cur, self.n_fig = title, [], None, 0
        os.makedirs(OUT, exist_ok=True)

    def tab(self, title, intro=""):
        """A new tab, which becomes the current one; returns its index."""
        self.tabs.append({"title": title, "blocks": [], "subs": [], "counts": []})
        self.cur = len(self.tabs) - 1
        if intro:
            self.text(intro)
        if self.cur:
            progress(f"\n==== {self.cur}. {title} " + "=" * max(0, 95 - len(title)))
        return self.cur

    def select(self, k):
        self.cur = k

    def sub(self, title, intro=""):
        self.tabs[self.cur]["subs"].append({"title": title, "blocks": []})
        if intro:
            self.text(intro)

    def count(self, what, ok, n):
        """A comparison's result, shown in the tab's badge and on the Summary tab."""
        self.tabs[self.cur]["counts"].append((what, ok, n))

    def _blocks(self):
        t = self.tabs[self.cur]
        return t["subs"][-1]["blocks"] if t["subs"] else t["blocks"]

    def text(self, t):
        self._blocks().append(("text", t))

    def table(self, headers, rows, status_cols=()):
        """rows: lists of cells; status_cols: columns holding True / False / None (shown as a tick, a cross or a dash)."""
        self._blocks().append(("table", headers, rows, tuple(status_cols)))

    def figure(self, fig, name, caption):
        """Saves the figure as a PNG beside the report and embeds it in the report."""
        self.n_fig += 1
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=FIG_DPI)
        open(os.path.abspath(f"{OUT}/{self.n_fig:02d}_{name}.png"), "wb").write(buf.getvalue())
        import matplotlib.pyplot as plt
        plt.close(fig)
        self._blocks().append(("figure", base64.b64encode(buf.getvalue()).decode("ascii"), caption))
        progress(f"  figure {self.n_fig}: {caption[:110]}")

    @staticmethod
    def _cell(v, k, status_cols):
        if k in status_cols:
            return ('<td class="na">—</td>' if v is None else
                    f'<td class="{"ok" if v else "bad"}">{"✓ agree" if v else "✗ differ"}</td>')
        s = html.escape(str(v))
        numeric = isinstance(v, (int, float, np.floating, np.integer)) or (s[:1] in "-0123456789[" and len(s) < 80)
        return f'<td class="num">{s}</td>' if numeric else f"<td>{s}</td>"

    def _render(self, blocks):
        out = []
        for b in blocks:
            if b[0] == "text":
                out.append(f"<p>{b[1]}</p>")
            elif b[0] == "table":
                _, headers, rows, sc = b
                out.append("<table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in headers) + "</tr>"
                           + "".join("<tr>" + "".join(self._cell(v, k, sc) for k, v in enumerate(r)) + "</tr>" for r in rows)
                           + "</table>")
            else:
                out.append(f'<figure><img src="data:image/png;base64,{b[1]}" alt="{html.escape(b[2])}">'
                           f"<figcaption>{html.escape(b[2])}</figcaption></figure>")
        return "\n".join(out)

    @staticmethod
    def badge(counts):
        if not counts:
            return ""
        ok, n = sum(c[1] for c in counts), sum(c[2] for c in counts)
        return f' <span class="{"ok" if ok == n else "bad"}">{"✓" if ok == n else "✗"} {ok}/{n}</span>'

    def write(self, summary, ok):
        buttons, panels = [], []
        for i, t in enumerate(self.tabs):
            buttons.append(f'<button data-t="{i}">{html.escape(t["title"])}{self.badge(t["counts"])}</button>')
            toc = "".join(f'<a href="#t{i}-{j}">{html.escape(u["title"])}</a>' for j, u in enumerate(t["subs"], 1))
            body = [f'<h2>{html.escape(t["title"])}</h2>', self._render(t["blocks"])]
            if len(t["subs"]) > 1:
                body.insert(1, f'<div class="toc"><b>In this tab:</b> {toc}</div>')
            for j, u in enumerate(t["subs"], 1):
                body.append(f'<h3 id="t{i}-{j}">{html.escape(u["title"])}</h3>' + self._render(u["blocks"]))
            panels.append(f'<section class="tab" id="t{i}">{"".join(body)}</section>')
        page = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(self.title)}</title>"
                f"<style>{REPORT_CSS}</style></head><body><main><h1>{html.escape(self.title)}</h1>"
                f"<p class='muted'>deck/check_hard_seed.py, {datetime.now():%Y-%m-%d %H:%M}</p>"
                f"<div class='summary {'ok' if ok else 'bad'}'>{summary}</div>"
                f"<div class='tabs'>{''.join(buttons)}</div>{''.join(panels)}</main><script>{REPORT_JS}</script></body></html>")
        path = os.path.abspath(f"{OUT}/report.html")
        open(path, "w", encoding="utf-8").write(page)
        return path


def open_report(path):
    """Opens the report in the default browser: os.startfile on Windows (webbrowser can fail there without a word)."""
    progress(f"Opening the report in your browser: {path}")
    if os.name == "nt":
        os.startfile(path)
    else:
        webbrowser.open(Path(path).as_uri())


# ======================================================================================================================
# Three-way comparisons: this script (the reference), the GUI, the presentation
# ======================================================================================================================
def agree(mine, other, tol):
    """(agrees, the largest difference); (None, None) when the source does not have this number."""
    if other is MISSING or mine is MISSING:
        return None, None
    if isinstance(mine, str) or isinstance(other, str):
        return mine == other, (0.0 if mine == other else np.inf)
    a, b = np.atleast_1d(np.asarray(mine, float)), np.atleast_1d(np.asarray(other, float))
    if a.shape != b.shape:
        return False, np.inf
    d = float(np.max(np.abs(a - b))) if a.size else 0.0
    return d <= tol, d


def fmt(v):
    if v is MISSING:
        return "—"
    if isinstance(v, str):
        return v
    a = np.atleast_1d(np.asarray(v, float))
    if a.size > 6:
        return f"{a.size} values"
    return ", ".join(np.format_float_positional(x, precision=4, trim="-") for x in a)


@dataclass
class Compare:
    title: str
    items: list = field(default_factory=list)

    def add(self, label, mine, gui=MISSING, deck=MISSING, tol=TOL_EXACT):
        self.items.append({"label": label, "mine": mine, "gui": gui, "deck": deck, "tol": tol})

    def counts(self, src):
        res = [agree(it["mine"], it[src], it["tol"])[0] for it in self.items]
        res = [r for r in res if r is not None]
        return sum(res), len(res)

    def into(self, rep, plt, name):
        """The comparison table, a plot of the differences, and the counts for the tab's badge."""
        for src in ("gui", "deck"):
            ok, n = self.counts(src)
            if n:
                rep.count(SOURCES[src][0], ok, n)
                progress(f"  {self.title}: {SOURCES[src][0]} agrees on {ok} of {n}"
                         + "".join(f"\n    DIFF {it['label']}: {fmt(it['mine'])} vs {fmt(it[src])}" for it in self.items
                                   if agree(it["mine"], it[src], it["tol"])[0] is False))
        rows = [[it["label"], fmt(it["mine"]), fmt(it["gui"]), fmt(it["deck"]),
                 agree(it["mine"], it["gui"], it["tol"])[0], agree(it["mine"], it["deck"], it["tol"])[0], f"{it['tol']:g}"]
                for it in self.items]
        g, d = self.counts("gui"), self.counts("deck")
        rep.text(f"<b>The GUI agrees on {g[0]} of {g[1]}; the presentation on {d[0]} of {d[1]}</b> "
                 "(— : that source does not have this number).")
        rep.table(["quantity", "this script", "the GUI", "the presentation", "GUI", "presentation", "tolerance"], rows,
                  status_cols=(4, 5))
        self.diff_plot(rep, plt, name)

    def diff_plot(self, rep, plt, name):
        rows = [it for it in self.items if it["gui"] is not MISSING or it["deck"] is not MISSING]
        if not rows:
            return
        fig, ax = plt.subplots(figsize=(10, max(2.4, 0.26 * len(rows) + 1.5)))
        for k, it in enumerate(rows):
            ax.plot(it["tol"], k, "|", ms=12, mew=1.5, color="0.6")
            for src, dy in (("gui", -0.17), ("deck", 0.17)):
                ok, d = agree(it["mine"], it[src], it["tol"])
                if ok is None:
                    continue
                _, mk, c = SOURCES[src]
                x = DIFF_FLOOR if d == 0 else float(np.clip(d, DIFF_FLOOR, DIFF_CEIL))
                ax.plot(x, k + dy, mk, ms=7, color=c, mfc=c if ok else "white", mec=c if ok else "#a32b2b", mew=1.5)
        ax.set_xscale("log"); ax.set_xlim(DIFF_FLOOR / 3, DIFF_CEIL * 3)
        ax.set_yticks(range(len(rows)), [it["label"][:LABEL_CHARS] for it in rows], fontsize=8)
        ax.invert_yaxis(); ax.grid(axis="x", alpha=0.3)
        ax.set_xlabel(f"largest |difference| from this script (identical values sit at {DIFF_FLOOR:g})")
        h = [plt.Line2D([], [], ls="none", marker=SOURCES[s][1], color=SOURCES[s][2], label=f"{SOURCES[s][0]} − this script")
             for s in ("gui", "deck")] + [plt.Line2D([], [], ls="none", marker="|", ms=12, color="0.6", label="the tolerance")]
        ax.legend(handles=h, fontsize=8, loc="lower right")
        rep.figure(fig, f"diff_{name}", f"{self.title}: how far the GUI and the presentation are from this script, item by "
                                        "item. Left of a row's grey tick: they agree (hollow red-edged marker: they do not).")


# ======================================================================================================================
# Small numeric helpers
# ======================================================================================================================
def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def errors(D, est, gt):
    """Per-truth errors as the bench scores them: score_scene's assignment, clipped."""
    e = np.sort(np.atleast_1d(est).astype(float))
    return np.clip(np.asarray(D.score_scene(e, gt)[3], float), 0, ERR_CLIP_DEG)


def local_peaks(y):
    """Interior local maxima of a curve (above the left neighbour, not below the right)."""
    return [k for k in range(1, len(y) - 1) if y[k] > y[k - 1] and y[k] >= y[k + 1]]


def nearest_peak(grid, y, a):
    return float(grid[min(local_peaks(y), key=lambda k: abs(grid[k] - a))])


def last_spectrum(hof):
    """A Hof estimator's last spectrum, sorted by angle, in dB re its top."""
    g, y = np.asarray(hof.last_grid, float), np.asarray(hof.last_spectrum, float)
    o = np.argsort(g)
    return g[o], y[o] - y.max()


def unexplained(E, R, angles):
    """100 (1 - tr[P_A R] / tr R): the share of the received power a set of angles leaves unexplained."""
    A = np.stack([np.asarray(E.steer(a)) for a in angles], axis=1)
    P = A @ np.linalg.pinv(A)
    return PCT * (1 - np.real(np.trace(P @ R)) / np.real(np.trace(R)))


def wilson(k, n):
    """Wilson score interval of a share k / n."""
    z = NormalDist().inv_cdf(0.5 + CI / 2)
    p, z2 = k / n, z * z
    c, h = (p + z2 / (2 * n)) / (1 + z2 / n), z * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, c - h), min(1.0, c + h)


def deg(v, d=1):
    return ", ".join(f"{a:.{d}f}°" for a in np.atleast_1d(v))


def as_text(value, like):
    """A value printed with as many decimals as the reported text, item by item."""
    if " of " in like:
        return str(value)
    items = like.split(", ")
    vals = np.atleast_1d(np.asarray(value, float))
    dec = [len(t.split(".")[1]) if "." in t else 0 for t in items]
    dec = dec if len(dec) == len(vals) else [dec[0]] * len(vals)
    return ", ".join(f"{v:.{d}f}" for v, d in zip(vals, dec))


# ======================================================================================================================
# The two other sources: the GUI and the presentation
# ======================================================================================================================
def gui_get(url, path, params, timeout):
    q = urllib.parse.urlencode(params)
    with urllib.request.urlopen(f"{url}{path}?{q}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def gui_reachable(url):
    try:
        return bool(gui_get(url, "/api/ping", {}, GUI_TIMEOUT_S[0]).get("ok"))
    except Exception:
        return False


class GuiStudy(threading.Thread):
    """Asks the seed runner for its ingredient test while this script runs its own (they take minutes each)."""

    def __init__(self, url, draws):
        super().__init__(daemon=True)
        self.url, self.draws, self.result, self.error = url, draws, None, None

    def run(self):
        try:
            self.result = gui_get(self.url, "/api/ingredients",
                                  {"scen": SCEN, "col": GUI_COL, "i": SEED - 1, "draws": self.draws}, GUI_TIMEOUT_S[1])
        except Exception as ex:
            self.error = f"{type(ex).__name__}: {ex}"


@dataclass
class Gui:
    """What the GUI loads (its data file) and shows (the seed runner's replies); None where it was not reachable."""
    data: dict
    seed: dict = None
    refine: dict = None
    study: GuiStudy = None

    def ingredients(self):
        if self.study is None:
            return None
        progress("  waiting for the GUI's ingredient test ...")
        self.study.join()
        if self.study.error:
            progress(f"  the GUI's ingredient test failed: {self.study.error}")
        return self.study.result


def load_gui(args):
    gui = Gui(json.load(open(GUI_DATA, encoding="utf-8")))
    if args.no_gui or not gui_reachable(args.gui_url):
        return gui, False
    if args.noise_seed is None:                  # the GUI's test runs on the standard streams: start it now, in parallel
        gui.study = GuiStudy(args.gui_url, args.draws)
        gui.study.start()
    params = {"scen": SCEN, "col": GUI_COL, "i": SEED - 1}
    gui.seed = gui_get(args.gui_url, "/api/seed", params, GUI_TIMEOUT_S[1])
    gui.refine = gui_get(args.gui_url, "/api/refine", params, GUI_TIMEOUT_S[1])
    return gui, True


def load_deck():
    """The presentation's numbers for this seed, and when they and the slides were written."""
    deck = json.load(open(DECK_DATA, encoding="utf-8"))
    deck["_data_time"] = datetime.fromtimestamp(os.path.getmtime(DECK_DATA))
    deck["_pptx_time"] = datetime.fromtimestamp(os.path.getmtime(DECK_PPTX)) if os.path.exists(DECK_PPTX) else None
    return deck


def deck_row(deck, name, draws):
    """One study row of the presentation at this run's draw count. The presentation ran 300 draws per row on the same
    streams, so fewer draws are its first ones (each draw's error is stored to 4 decimals); its verdicts need all 300."""
    r = deck["draw_study"].get(name)
    if r is None:
        return None
    if draws == deck["noise_draws"]:
        return {"pct": [r["pct"]["50"], r["pct"]["10"], r["pct"]["90"]], "two": r.get("music_two"),
                "seed": r.get("seed_rms"), "better": r.get("below_seed"),
                "verdict": VERDICT_NAMES.get(r.get("median_verdict"), r.get("median_verdict")), "tol": TOL_EXACT}
    pr, two = np.asarray(r["pair_rms"][:draws], float), np.asarray(r["two"][:draws], float)
    return {"pct": [np.median(pr), np.percentile(pr, 10), np.percentile(pr, 90)], "two": float(two.mean()),
            "seed": r.get("seed_rms"),
            "better": float(np.mean(pr < r["seed_rms"])) if r.get("seed_rms") is not None else None,
            "verdict": MISSING, "tol": TOL_PER_DRAW}


# ======================================================================================================================
# 1. The seed and every method on it
# ======================================================================================================================
@dataclass
class Seed:
    gt_raw: object
    gt: object
    x: object
    snr_db: float
    parts: dict
    M: int
    dom: str
    R: object


def load_seed(E):
    plist = []
    for gt_raw, x, snr_db in E.cell_scenes(SCEN, COL, SEED, parts=plist):
        pass
    gt_raw = np.atleast_1d(np.asarray(gt_raw, float))
    dom = next(c for c in E.COLUMNS if c[0] == COL)[1]
    return Seed(gt_raw, np.sort(gt_raw), x, float(snr_db), plist[SEED - 1], len(gt_raw), dom, x @ x.conj().T / x.shape[1])


def trace_key(m):
    return f"{SCEN}__{GUI_COL}__{m}"


def tab_methods(rep, plt, E, D, seed, tr, gui, deck):
    rep.tab("Seed & methods", "The seed rebuilt by the bench's own scene stream (eval_150.cell_scenes); every row's "
                              "estimate and errors from eval_150.estimate on it.")
    rep.sub("The seed")
    same = (np.allclose(np.sort(tr[trace_key("__az")][SEED - 1]), seed.gt)
            and abs(tr[trace_key("__snr")][SEED - 1] - seed.snr_db) < 1e-5)
    assert same, "this is not the stored seed"
    rep.table(["truths", "SNR", "elements", "snapshots", "equal to the stored trace"],
              [[deg(seed.gt, 2), f"{seed.snr_db:.2f} dB", seed.x.shape[0], seed.x.shape[1], True]], status_cols=(4,))
    est = E.estimate(seed.x, seed.M, seed.dom)
    labels = [(m, E.ROW_LABEL.get(m, m)) for m in E.METHODS if m in est]
    rep.sub("Every row's estimate, from each source")
    plot_methods(rep, plt, seed, est, labels, gui, deck)
    rep.sub("The comparison")
    ck = Compare("Seed & methods")
    ck.add("truths [deg]", seed.gt, gui.seed["gt"] if gui.seed else MISSING, deck["truth"], TOL_STORED)
    ck.add("SNR [dB]", seed.snr_db, gui.seed["snr_db"] if gui.seed else MISSING, deck["snr_db"], TOL_STORED)
    for m, lab in labels:
        tol = TOL_LEARNED if lab in LEARNED_ROWS else TOL_STORED
        g = gui.seed["methods"].get(lab) if gui.seed else None
        d = deck["rows"].get(lab)
        e = np.sort(np.atleast_1d(est[m]).astype(float))
        ck.add(f"{lab}: estimate [deg]", e, g["est"] if g else MISSING, d["est"] if d else MISSING, tol)
        ck.add(f"{lab}: errors [deg]", errors(D, est[m], seed.gt), g["errs"] if g else MISSING, d["errs"] if d else MISSING, tol)
        if trace_key(m) in tr.files and lab in gui.data["errors"][SCEN][GUI_COL]:
            stored = [v for v in gui.data["est"][SCEN][GUI_COL][lab][SEED - 1] if v is not None]
            ck.add(f"{lab}: the GUI's data file, seed 1's estimate [deg]", e, np.sort(stored), MISSING, tol)
            ck.add(f"{lab}: the GUI's data file, errors of all 400 seeds = the bench's traces",
                   np.clip(np.asarray(tr[trace_key(m)], float), 0, ERR_CLIP_DEG),
                   np.clip(np.asarray(gui.data["errors"][SCEN][GUI_COL][lab], float), 0, ERR_CLIP_DEG), MISSING, TOL_STORED)
    ck.into(rep, plt, "methods")
    return est


# ======================================================================================================================
# 2. The fit
# ======================================================================================================================
def fit_check(E, seed):
    ml2d = np.sort(np.atleast_1d(E.ml2d_doa(seed.x, seed.M)).astype(float))
    F = E.ml2d_criterion(seed.x)
    return {"ml2d": ml2d, "eps_ml2d": unexplained(E, seed.R, ml2d), "eps_truth": unexplained(E, seed.R, seed.gt),
            "F": F, "total": float(np.real(np.trace(seed.R)))}


def tab_fit(rep, plt, E, seed, fit, gui, deck):
    rep.tab("The fit", "The unexplained power 100 (1 − tr[P_A R̂] / tr R̂) of a pair of angles: ML-2D picks the pair that "
                       "leaves the least. On this seed the data favour a wrong pair.")
    rep.sub("The numbers")
    rep.table(["pair", "angles", "unexplained power"],
              [["ML-2D's pick", deg(fit["ml2d"]), f"{fit['eps_ml2d']:.3f} %"],
               ["the truths", deg(seed.gt), f"{fit['eps_truth']:.3f} %"]])
    rep.sub("The fit over pairs of angles")
    plot_fit_map(rep, plt, E, seed, fit)
    rep.sub("The comparison", "The GUI's numbers are its refinement view's 'why' line (/api/refine).")
    w = gui.refine["why"] if gui.refine else {}
    get = lambda *k: (w.get(k[0]) if len(k) == 1 else (w.get(k[0]) or {}).get(k[1])) if w else MISSING
    p, n1 = seed.parts, seed.parts["noise"]
    alone = {}
    for name, xv in (("without the echoes", p["direct"] * p["gain"] * p["phase"] + n1),
                     ("without the noise", (p["direct"] + p["echo"]) * p["gain"] * p["phase"])):
        alone[name] = np.abs(np.sort(np.atleast_1d(E.ml2d_doa(xv, seed.M)).astype(float)) - seed.gt)
    s0, s1 = p["waves"]
    ck = Compare("The fit")
    ck.add("unexplained power at the truths [%]", fit["eps_truth"], get("eps_truth"), deck["eps_truth"])
    ck.add("unexplained power at ML-2D's pick [%]", fit["eps_ml2d"], get("eps_ml2d"), deck["eps_ml2d"])
    ck.add("ML-2D's pick [deg]", fit["ml2d"], get("ml2d"), deck["ml2d"])
    ck.add("CRB per source [deg] (eval_150.crb_scene)", E.crb_scene(seed.x, seed.gt, seed.M), get("crb"), deck["crb_deg"])
    ck.add("the paths' sample coherence |ρ̂|", np.abs(np.vdot(s1, s0)) / (np.linalg.norm(s0) * np.linalg.norm(s1)),
           get("coherence", "sample"), deck["coherence"]["sample"])
    parts = get("ml2d_parts")
    ck.add("ML-2D on the receiver noise alone (no echoes): errors [deg]", alone["without the echoes"],
           parts["without the echoes"]["errors"] if parts else MISSING, deck["noise_alone"])
    ck.add("ML-2D on the echoes alone (no noise): errors [deg]", alone["without the noise"],
           parts["without the noise"]["errors"] if parts else MISSING, deck["echoes_alone"])
    ck.into(rep, plt, "fit")


# ======================================================================================================================
# 3. |est - peak|: each row on its own curve
# ======================================================================================================================
def music_row(E, est):
    g, y = last_spectrum(E.HOF["music"])
    mu = np.sort(np.atleast_1d(est["MUSIC (Hof raw)"]).astype(float))
    return {"grid": g, "db": y, "est": mu, "start": mu,
            "peaks": [round(g[k], 1) for k in local_peaks(y) if abs(g[k]) <= E.FRONT[1]]}


def iaa_row(E, est):
    """IAA's peaks in the cone, and Hof's weak-peak cut: min + powerRatioMinMaxTh (max - min), in linear power."""
    h = E.HOF["iaa"]
    g, y = last_spectrum(h)
    p = 10 ** (y / 10)
    cut = 10 * np.log10(p.min() + h.power_ratio_min_max_th * (p.max() - p.min()))
    peaks = [(g[k], y[k]) for k in local_peaks(y) if abs(g[k]) <= E.FRONT[1]]
    ia = np.sort(np.atleast_1d(est["IAA (Hof raw)"]).astype(float))
    dropped = [q for q in peaks if np.all(np.abs(q[0] - ia) > 0.05)]
    return {"grid": g, "db": y, "est": ia, "peaks": peaks, "dropped": dropped[0] if dropped else None, "cut": cut}


def mfocuss_row(E, est):
    g, y = last_spectrum(E.HOF["mfocuss"])
    raw = np.sort(np.atleast_1d(est["MFOCUSS (Hof raw)"]).astype(float))
    ref = np.sort(np.atleast_1d(est["MFOCUSS"]).astype(float))
    return {"grid": g, "db": y, "est": ref, "start": raw}


def lite_likelihood(E, fit):
    """The joint-ML likelihood profiled over one angle: 1 / (the smallest residual over a partner far enough away)."""
    best = np.where(E.apart(E.MG[:, None], E.MG[None, :]), fit["F"], -np.inf).max(axis=1)
    lik = 1.0 / np.maximum(fit["total"] - best, TINY * fit["total"])
    return 10 * np.log10(lik / lik.max())


def lite_row(E, seed, est, fit):
    db = lite_likelihood(E, fit)
    lite = np.sort(np.atleast_1d(est["DoAFormer-Lite"]).astype(float))
    peaks = np.array([nearest_peak(E.MG, db, a) for a in lite])
    model = E.LEARNED[seed.dom]["lite"]
    model.use_map = False                       # the network alone, before its MAP step
    try:
        net = np.sort(np.atleast_1d(E.md_(model, seed.x, seed.M)).astype(float))
    finally:
        model.use_map = True
    return {"grid": E.MG, "db": db, "est": lite, "start": peaks, "net": net}


def gui_gap(gui, lab):
    """The Seed inspector's |est - peak| column: the largest distance from an estimate to its peak."""
    r = gui.seed["methods"][lab]
    return max(abs(p - v) for p, v in zip(r["peaks"], r["est"]) if p is not None)


def tab_est_minus_peak(rep, plt, E, seed, est, fit, gui, deck):
    rep.tab("|est − peak|", "The Seed inspector's column: how far a row's estimate lies from the peak of its own curve it "
                            "is measured from. A move for a refined row; a gap for DoAFormer-Lite.")
    rows4 = {"music": music_row(E, est), "iaa": iaa_row(E, est), "mfocuss": mfocuss_row(E, est),
             "lite": lite_row(E, seed, est, fit)}
    mu, mf, li, ia = rows4["music"], rows4["mfocuss"], rows4["lite"], rows4["iaa"]
    rep.sub("MUSIC (Hof raw)", f"Estimate {deg(mu['est'])}; its spectrum's peaks in the cone: {deg(mu['peaks'])}. "
                               "The estimate is its peak.")
    plot_row_curve(rep, plt, seed, mu, "MUSIC (Hof raw)", "music")
    rep.sub("MFOCUSS + ML refine", f"MFOCUSS (Hof raw) {deg(mf['start'])} → + ML refine {deg(mf['est'])}: moves "
                                   f"{deg(np.abs(mf['est'] - mf['start']), 2)} (sorted pairing). The column shows the larger.")
    plot_row_curve(rep, plt, seed, mf, "MFOCUSS + ML refine", "mfocuss")
    rep.sub("DoAFormer-Lite", f"Lite {deg(li['est'], 2)}; the likelihood's nearest peaks {deg(li['start'])}: gaps "
                              f"{deg(np.abs(li['est'] - li['start']), 2)}. The network alone gives {deg(li['net'], 2)}, so "
                              f"its MAP step moved the estimate {np.max(np.abs(li['est'] - li['net'])):.2f}°.")
    plot_row_curve(rep, plt, seed, li, "DoAFormer-Lite", "lite")
    dr = ia["dropped"]
    rep.sub("IAA (Hof raw)", f"Estimate {deg(ia['est'])}; its peaks {', '.join(f'{a:.1f}° ({b:.2f} dB)' for a, b in ia['peaks'])}. "
                             f"Hof's cut: {ia['cut']:.2f} dB re its top" + (f", so {dr[0]:.1f}° is dropped." if dr else "."))
    plot_iaa(rep, plt, E, seed, ia)
    rep.sub("The comparison", "The GUI's numbers are its Seed inspector's (/api/seed); the presentation's, its slide "
                              "'what |est − peak| measures'.")
    gs = gui.seed["methods"] if gui.seed else None
    dc, dl, di = deck["curves"], deck["lite"], deck["iaa"]
    ck = Compare("|est − peak|")
    for lab, key, r in (("MUSIC (Hof raw)", "MUSIC (Hof raw)", mu), ("MFOCUSS + ML refine", "MFOCUSS + ML refine", mf),
                        ("DoAFormer-Lite", "DoAFormer-Lite", li)):
        tol = TOL_LEARNED if lab in LEARNED_ROWS else TOL_EXACT
        ck.add(f"{lab}: the peaks the estimates are measured from [deg]", r["start"],
               gs[lab]["peaks"] if gs else MISSING, dc[key]["peaks"], TOL_STORED)
        ck.add(f"{lab}: |est − peak| [deg]", float(np.max(np.abs(r["est"] - r["start"]))),
               gui_gap(gui, lab) if gs else MISSING, float(np.max(dc[key]["moves"])), tol)
    ck.add("DoAFormer-Lite: the network alone [deg]", li["net"], MISSING, dl["network"], TOL_EXACT)
    ck.add("DoAFormer-Lite: its MAP move [deg]", float(np.max(np.abs(li["est"] - li["net"]))), MISSING, dl["map_move"], TOL_EXACT)
    ck.add("IAA (Hof raw): its peaks [deg]", [a for a, _ in ia["peaks"]], MISSING, [a for a, _ in di["peaks"]], TOL_EXACT)
    ck.add("IAA (Hof raw): its peaks' levels [dB re top]", [b for _, b in ia["peaks"]], MISSING, [b for _, b in di["peaks"]], TOL_EXACT)
    ck.add("IAA (Hof raw): Hof's weak-peak cut [dB re top]", ia["cut"], MISSING, di["weak_th_db"], TOL_EXACT)
    ck.into(rep, plt, "est_minus_peak")
    return rows4


# ======================================================================================================================
# 4. The seed among its cell's 400 seeds
# ======================================================================================================================
def snr_bins(snr_all):
    """The stored SNRs' range over every cell, cut into SNR_BINS equal bins (the GUI's cell chart)."""
    return np.linspace(np.floor(snr_all.min()), np.ceil(snr_all.max()), SNR_BINS + 1)


def cell_ranks(snr, errs, edges):
    """Each seed's RMS error; seed 1's rank among all and within its own SNR bin; the median per bin."""
    r = np.array([rms(np.clip(np.asarray(v, float), 0, ERR_CLIP_DEG)) for v in errs])
    b = np.clip(np.digitize(snr, edges) - 1, 0, SNR_BINS - 1)
    b1 = b[SEED - 1]
    return {"rms": r, "below": int(np.sum(r < r[SEED - 1])), "bin_below": int(np.sum((b == b1) & (r < r[SEED - 1]))),
            "bin_n": int(np.sum(b == b1)), "medians": [float(np.median(r[b == k])) for k in range(SNR_BINS)], "bin": b1}


def cell_from(snr, errs_of, every_snr):
    edges = snr_bins(every_snr)
    cell = {"snr": snr, "edges": edges, "snr_below": int(np.sum(snr < snr[SEED - 1]))}
    cell.update({m: cell_ranks(snr, errs_of(m), edges) for m in CELL_ROWS})
    return cell


def tab_cell(rep, plt, tr, gui, deck):
    rep.tab("The cell", "Seed 1 among its cell's 400 seeds, from the stored errors only (no rerun): each seed's error, "
                        "RMS over its sources, against its SNR.")
    snr = np.asarray(tr[trace_key("__snr")], float)
    cell = cell_from(snr, lambda m: tr[trace_key(m)],
                     np.concatenate([np.asarray(tr[k], float).ravel() for k in tr.files if k.endswith("____snr")]))
    g = gui.data
    gcell = cell_from(np.asarray(g["snr"][SCEN][GUI_COL], float), lambda m: g["errors"][SCEN][GUI_COL][m],
                      np.concatenate([np.asarray(v, float).ravel() for c in g["snr"].values() for v in c.values()]))
    edges, b1 = cell["edges"], cell[CELL_ROWS[0]]["bin"]
    rep.sub("Seed 1's rank", f"Seed 1 has {snr[SEED - 1]:.1f} dB: {cell['snr_below']} of {len(snr)} seeds have less. "
                             f"Its SNR bin is {edges[b1]:g}–{edges[b1 + 1]:g} dB.")
    rep.table(["row", "seed 1's error", "worse than", "in its SNR bin"] + [f"median {edges[k]:g}–{edges[k + 1]:g} dB"
                                                                           for k in range(SNR_BINS)],
              [[m, f"{cell[m]['rms'][SEED - 1]:.2f}°", f"{cell[m]['below']} of {len(snr)}",
                f"{cell[m]['bin_below']} of {cell[m]['bin_n']}"] + [f"{v:.2f}°" for v in cell[m]["medians"]]
               for m in CELL_ROWS])
    for m in CELL_ROWS:
        rep.sub(m)
        plot_cell_row(rep, plt, cell, m, gcell, deck)
    rep.sub("The comparison", "The GUI's numbers are its cell chart's, computed from its data file as the page computes "
                              "them; the presentation's, its slide 'the cell's 400 seeds'.")
    dc = deck["cell"]
    ck = Compare("The cell")
    ck.add("seeds with a lower SNR", cell["snr_below"], gcell["snr_below"], dc["snr_below"], 0)
    ck.add("the SNR bins' edges [dB]", edges, gcell["edges"], dc["edges"], TOL_EXACT)
    for m in CELL_ROWS:
        c, gc, d = cell[m], gcell[m], dc[m]
        ck.add(f"{m}: seed 1 worse than", c["below"], gc["below"], d["below"], 0)
        ck.add(f"{m}: in its bin, worse than", c["bin_below"], gc["bin_below"], d["bin_below"], 0)
        ck.add(f"{m}: seeds in its bin", c["bin_n"], gc["bin_n"], d["bin_n_seed"], 0)
        ck.add(f"{m}: median per SNR bin [deg]", c["medians"], gc["medians"], d["bin_median"], TOL_STORED)
    ck.into(rep, plt, "cell")
    return cell


# ======================================================================================================================
# 5. What makes the scene hard: one ingredient redrawn many times
# ======================================================================================================================
class SceneBuilder:
    """Seed 1's ingredients (make_scene's parts), recombined: the direct paths for any second waveform at any
    coherence, with or without the echoes, at more SNR."""

    def __init__(self, E, D, seed):
        self.E, self.D, self.seed, p = E, D, seed, seed.parts
        self.rho = float(E.SCEN[SCEN][2])
        assert np.allclose((p["direct"] + p["echo"]) * p["gain"] * p["phase"] + p["noise"], seed.x), "parts do not rebuild x"
        assert D.DATASIM_REFL_COHERENCE == 0, "the echoes would follow the waveforms"
        self.pw = np.sqrt(np.asarray(p["powers"], float))[:, None]
        self.s0 = p["waves"][0] / self.pw[0]                                  # source 1's unit waveform
        self.ph = np.exp(1j * p.get("path_phase", 0.0))                       # the second path's phase in the mix
        self.w_seed = (p["waves"][1] / self.pw[1] - self.rho * self.ph * self.s0) / np.sqrt(1 - self.rho ** 2)
        assert np.allclose(self.direct(self.mix(self.w_seed, self.rho)), p["direct"]), "the waveforms do not rebuild the seed"

    def mix(self, w, r):
        """make_scene's coherence mix: source 2 = r e^(j phi) s0 + sqrt(1 - r^2) w (phi: the scene's path phase, 0
        before 2026-11-30), then each source's power."""
        return np.stack([self.s0, r * self.ph * self.s0 + np.sqrt(1 - r ** 2) * w]) * self.pw

    def direct(self, waves):
        """The direct paths for these waveforms, built as make_scene builds them."""
        D, angles = self.D, self.seed.gt_raw
        A = np.stack([np.asarray(self.E.steer(a)) for a in angles], axis=1)
        A = A / np.abs(A[D.SNR_REF_ELEMENT])
        return D._apply_envelope_delay(A, waves, angles) if D.EXACT_DELAY else A @ waves

    def signal(self, w=None, r=None, echoes=True, db=0.0):
        p = self.seed.parts
        d = p["direct"] if w is None else self.direct(self.mix(w, self.rho if r is None else r))
        return (d + (p["echo"] if echoes else 0)) * p["gain"] * p["phase"] * 10 ** (db / 20)


def draw_streams(shape, draws, seeds):
    noise_seed, wave_seed, _ = seeds
    rng = np.random.default_rng(noise_seed)
    noises = [(rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2) for _ in range(draws)]
    rng = np.random.default_rng(wave_seed)
    waves = [np.exp(2j * np.pi * rng.random(shape[1])) for _ in range(max(draws, MUSIC_DRAWS))]
    return noises, waves


def study_rows(sb, noises, waves):
    """The rows in the GUI's order: (group, the k-th draw's matrix, the matrix with the seed's own noise)."""
    n1, rho = sb.seed.parts["noise"], sb.rho
    rows = {AS_DRAWN: ("noise", lambda k: sb.signal() + noises[k], sb.signal() + n1),
            NO_ECHO: ("noise", lambda k: sb.signal(echoes=False) + noises[k], sb.signal(echoes=False) + n1)}
    for d in SNR_STEPS_DB:
        rows[SNR_ROW.format(d=d)] = ("noise", lambda k, d=d: sb.signal(db=d) + noises[k], sb.signal(db=d) + n1)
    for r in (rho, 0.0):
        rows[NEW_WAVE.format(r=r)] = ("noise+wave", lambda k, r=r: sb.signal(waves[k], r) + noises[k], None)
    for r in (rho, 0.0):
        rows[SEED_NOISE.format(r=r)] = ("wave", lambda k, r=r: sb.signal(waves[k], r) + n1, None)
    return rows


def run_row(E, D, seed, make, draws):
    """ML-2D's error (RMS over the sources) and whether MUSIC (Hof raw) returns two angles, per draw."""
    err = np.array([rms(errors(D, E.ml2d_doa(make(k), seed.M), seed.gt)) for k in range(draws)])
    two = np.array([len(np.atleast_1d(E.classic_music(make(k), seed.M))) == seed.M for k in range(draws)], float)
    return err, two


def paired_bootstrap(rng, err, err_first, draws):
    """The median difference on the same draws, resampled; then the share's resample, which only keeps the stream
    in step with the GUI (it bootstraps the two-peak share there too)."""
    idx = rng.integers(0, draws, (BOOT_N, draws))
    dm = np.median(err[idx], axis=1) - np.median(err_first[idx], axis=1)
    lo, hi = np.percentile(dm, [50 * (1 - CI), 100 - 50 * (1 - CI)])
    rng.integers(0, draws, (BOOT_N, draws))
    return "lower" if hi < 0 else "higher" if lo > 0 else "no different", lo, hi


def many_waveforms(E, seed, sb, waves):
    """MUSIC alone on the seed's own noise, over MUSIC_DRAWS fresh second waveforms, at the cell's rho and at 0."""
    many = {}
    for r in (sb.rho, 0.0):
        t = np.array([len(np.atleast_1d(E.classic_music(sb.signal(w, r) + seed.parts["noise"], seed.M))) == seed.M
                      for w in waves[:MUSIC_DRAWS]])
        many[r] = (float(t.mean()), *wilson(int(t.sum()), len(t)))
    return many


def ingredient_study(E, D, seed, sb, draws, seeds):
    noises, waves = draw_streams(seed.x.shape, draws, seeds)
    rows = study_rows(sb, noises, waves)
    brng = np.random.default_rng(seeds[2])
    res, first = {}, {}
    for name, (grp, make, seed_x) in rows.items():
        err, two = run_row(E, D, seed, make, draws)
        o = {"group": grp, "err": err, "two": two}
        if seed_x is not None:
            o["seed"] = rms(errors(D, E.ml2d_doa(seed_x, seed.M), seed.gt))
            o["better"] = float(np.mean(err < o["seed"]))
        if grp not in first:
            first[grp] = name
        else:
            o["verdict"], o["lo"], o["hi"] = paired_bootstrap(brng, err, res[first[grp]]["err"], draws)
        res[name] = o
        progress(f"  {name:28s} median {np.median(err):.2f}, MUSIC two peaks {PCT * two.mean():.1f} %"
                 + (f", {o['verdict']}" if "verdict" in o else ""))
    res["_many"] = many_waveforms(E, seed, sb, waves)
    return res


def study_names(res):
    return [n for n in res if not n.startswith("_")]


def tab_ingredients(rep, plt, res, draws, gui_rows, deck):
    rep.tab("Ingredients", f"What makes the scene hard: each row keeps the seed's scene and redraws one ingredient {draws} "
                           "times, never once. Each row is judged against its group's first row on the same draws, by a "
                           f"{PCT * CI:.0f} % paired bootstrap of the median.")
    group_name = {"noise": "the seed's signal kept, fresh noise", "noise+wave": "fresh noise and a fresh 2nd waveform",
                  "wave": "the seed's own noise kept, a fresh 2nd waveform"}
    rep.sub("The rows")
    rep.table(["row", "group", "median", "10th–90th", "MUSIC two peaks", "the seed's own draw", "verdict vs the group's first"],
              [[n, group_name[o["group"]], f"{np.median(o['err']):.2f}°",
                f"{np.percentile(o['err'], 10):.2f}–{np.percentile(o['err'], 90):.2f}°", f"{PCT * o['two'].mean():.1f} %",
                (f"{o['seed']:.2f}° ({PCT * o['better']:.0f} % of draws better)" if "seed" in o else ""),
                (f"{o['verdict']} [{o['lo']:+.2f}, {o['hi']:+.2f}]°" if "verdict" in o else "")]
               for n, o in res.items() if not n.startswith("_")])
    dk = {n: deck_row(deck, n, draws) for n in study_names(res)}
    rep.sub("ML-2D's error per row, from each source")
    plot_ingredient_errors(rep, plt, res, draws, gui_rows, dk)
    rep.sub("How often MUSIC finds two peaks, from each source")
    plot_ingredient_music(rep, plt, res, gui_rows, dk)
    rep.sub("The comparison", "The GUI's numbers are its 'Why this seed is hard' panel's (/api/ingredients); the "
                              f"presentation's, its slides 'what makes the scene hard' ({deck['noise_draws']} draws"
                              + (f"; here its first {draws}, and its verdicts are not comparable" if draws != deck["noise_draws"]
                                 else "") + ").")
    ck = Compare("Ingredients")
    for n in study_names(res):
        o, g, d = res[n], (gui_rows or {}).get(n), dk[n]
        dtol = d["tol"] if d else TOL_EXACT
        ck.add(f"{n}: median, 10th, 90th percentile [deg]",
               [np.median(o["err"]), np.percentile(o["err"], 10), np.percentile(o["err"], 90)],
               [g["pct"]["50"], g["pct"]["10"], g["pct"]["90"]] if g else MISSING, d["pct"] if d else MISSING, dtol)
        ck.add(f"{n}: MUSIC two-peak share", o["two"].mean(), g["music_two"] if g else MISSING,
               d["two"] if d else MISSING, TOL_EXACT)
        if "seed" in o:
            ck.add(f"{n}: the seed's own draw [deg]", o["seed"], g["seed_rms"] if g else MISSING,
                   d["seed"] if d else MISSING, TOL_EXACT)
            ck.add(f"{n}: share of the draws better than the seed's", o["better"], g["below_seed"] if g else MISSING,
                   d["better"] if d else MISSING, TOL_EXACT)
        if "verdict" in o:
            ck.add(f"{n}: verdict", o["verdict"],
                   VERDICT_NAMES.get(g["median_verdict"], g["median_verdict"]) if g else MISSING,
                   d["verdict"] if d else MISSING)
    ck.into(rep, plt, "ingredients")
    return res


# ======================================================================================================================
# 6. MUSIC on the seed's own noise draw
# ======================================================================================================================
def music_on_seed_noise(E, seed, sb):
    n1 = seed.parts["noise"]
    variants = {AS_DRAWN: seed.x, REPLAY: sb.signal(sb.w_seed, 0.0) + n1, NO_ECHO: sb.signal(echoes=False) + n1,
                **{SNR_ROW.format(d=d): sb.signal(db=d) + n1 for d in SNR_STEPS_DB}}
    curves = {}
    for name, xs in variants.items():
        a = np.sort(np.atleast_1d(E.classic_music(xs, seed.M)).astype(float))
        g, y = last_spectrum(E.HOF["music"])
        curves[name] = (g, y, a)
    w0 = sb.mix(sb.w_seed, 0.0)
    rho_hat = float(np.abs(np.vdot(w0[1], w0[0])) / (np.linalg.norm(w0[0]) * np.linalg.norm(w0[1])))
    return curves, rho_hat


def tab_music(rep, plt, E, seed, sb, res, gui_study_result, deck):
    rep.tab("MUSIC on the seed's noise", "The seed's own receiver noise kept; the signal as drawn, or with one ingredient "
                                         "changed. Then the second waveform redrawn thousands of times on that noise.")
    curves, rho_hat = music_on_seed_noise(E, seed, sb)
    many = res["_many"]
    gsd = (gui_study_result or {}).get("seed_draw", {})
    grows = (gui_study_result or {}).get("rows", {})
    rep.sub("MUSIC's peaks on this draw")
    rep.table(["signal", "MUSIC (Hof raw) peaks"],
              [[n + (f" (|ρ̂| = {rho_hat:.2f})" if n == REPLAY else ""), f"{len(a)}: {deg(a)}"] for n, (_, _, a) in curves.items()])
    plot_music_curves(rep, plt, E, seed, curves)
    rep.sub(f"Over {MUSIC_DRAWS} fresh second waveforms, from each source",
            "One redrawn waveform is an anecdote: the second waveform is redrawn thousands of times on the seed's own "
            "noise, at the cell's ρ and at 0.")
    rep.table(["ρ", "MUSIC finds two peaks", f"{PCT * CI:.0f} % Wilson interval"],
              [[f"{r:g}", f"{PCT * many[r][0]:.1f} %", f"{PCT * many[r][1]:.1f}–{PCT * many[r][2]:.1f} %"] for r in (sb.rho, 0.0)])
    gmany = {r: grows[SEED_NOISE.format(r=r)].get("music_two_many") for r in (sb.rho, 0.0)} if grows else {}
    dmany = {r: deck["draw_study"][SEED_NOISE.format(r=r)].get("music_two_many") for r in (sb.rho, 0.0)}
    plot_music_many(rep, plt, many, sb.rho, gmany, dmany)
    rep.sub("The comparison")
    ck = Compare("MUSIC on the seed's noise")
    for name, (_, _, a) in curves.items():
        ck.add(f"MUSIC's peaks, {name} [deg]", a, gsd[name]["music"] if name in gsd else MISSING,
               deck["seed_draw"][name]["music"] if name in deck["seed_draw"] else MISSING)
    ck.add("the replay waveform's |ρ̂|", rho_hat, gsd[REPLAY]["sample_rho"] if REPLAY in gsd else MISSING,
           deck["seed_draw"][REPLAY]["sample_rho"])
    for r in (sb.rho, 0.0):
        g = grows.get(SEED_NOISE.format(r=r))
        d = deck["draw_study"][SEED_NOISE.format(r=r)]
        ck.add(f"{MUSIC_DRAWS} waveforms at ρ = {r:g}: share and interval", list(many[r]),
               [g["music_two_many"], *g["two_ci_many"]] if g else MISSING, [d["music_two_many"], *d["two_ci_many"]])
    ck.into(rep, plt, "music")
    return curves, rho_hat


# ======================================================================================================================
# 7. Claude's numbers next to this script's
# ======================================================================================================================
def my_numbers(seed, fit, rows4, cell, res, curves, rho_hat, rho):
    mu, ia, mf, li = rows4["music"], rows4["iaa"], rows4["mfocuss"], rows4["lite"]
    med = lambda n: float(np.median(res[n]["err"]))
    mine = {"GT [deg]": seed.gt, "SNR [dB]": seed.snr_db, "ML-2D's pick [deg]": fit["ml2d"],
            "unexplained power at ML-2D's pick [%]": fit["eps_ml2d"], "unexplained power at the truths [%]": fit["eps_truth"],
            "MUSIC (Hof raw) estimate [deg]": mu["est"], "IAA (Hof raw) estimate [deg]": ia["est"],
            "Hof's weak-peak cut on IAA [dB re top]": ia["cut"],
            "MFOCUSS (Hof raw) [deg]": mf["start"], "MFOCUSS + ML refine [deg]": mf["est"],
            "MFOCUSS's moves |est - peak| [deg]": np.abs(mf["est"] - mf["start"]),
            "DoAFormer-Lite [deg]": li["est"], "Lite's likelihood peaks [deg]": li["start"],
            "Lite's gaps |est - peak| [deg]": np.abs(li["est"] - li["start"]), "Lite's network-only estimate [deg]": li["net"],
            "Lite's MAP move [deg]": float(np.max(np.abs(li["est"] - li["net"]))),
            "cell: seeds with a lower SNR": cell["snr_below"]}
    if ia["dropped"]:
        mine["IAA's dropped peak [deg]"], mine["IAA's dropped peak [dB re top]"] = ia["dropped"]
    for m, short in zip(CELL_ROWS, ("ML-2D", "Lite")):
        mine[f"cell: {short} worse than (of 400)"] = cell[m]["below"]
        mine[f"cell: {short} in its SNR bin"] = f"{cell[m]['bin_below']} of {cell[m]['bin_n']}"
    mine.update({"as drawn: median [deg]": med(AS_DRAWN), "seed's own draw [deg]": res[AS_DRAWN]["seed"],
                 "draws better than the seed's [%]": PCT * res[AS_DRAWN]["better"],
                 "no echoes: median [deg]": med(NO_ECHO), "+6 dB: median [deg]": med("+6 dB SNR"),
                 "+12 dB: median [deg]": med("+12 dB SNR"),
                 "new waveform rho = 0.9: median [deg]": med(NEW_WAVE.format(r=rho)),
                 "new waveform rho = 0: median [deg]": med(NEW_WAVE.format(r=0.0)),
                 "MUSIC two peaks: as drawn / no echoes / +6 / +12 [%]":
                     [PCT * res[n]["two"].mean() for n in (AS_DRAWN, NO_ECHO, "+6 dB SNR", "+12 dB SNR")],
                 "MUSIC two peaks: new waveform rho = 0.9 / 0 [%]":
                     [PCT * res[NEW_WAVE.format(r=r)]["two"].mean() for r in (rho, 0.0)],
                 "seed's noise, new waveform: ML-2D median rho = 0.9 / 0 [deg]":
                     [med(SEED_NOISE.format(r=r)) for r in (rho, 0.0)],
                 "seed's noise, 3000 waveforms: MUSIC two peaks at rho = 0 [%]": PCT * res["_many"][0.0][0],
                 "seed's noise, 3000 waveforms: MUSIC two peaks at rho = 0.9 [%]": PCT * res["_many"][rho][0],
                 "MUSIC on the seed's noise, as drawn [deg]": curves[AS_DRAWN][2],
                 "MUSIC on the seed's noise, the replay's rho = 0 waveform [deg]": curves[REPLAY][2],
                 "the replay waveform's |rho^|": rho_hat,
                 "MUSIC on the seed's noise, no echoes [deg]": curves[NO_ECHO][2],
                 "MUSIC on the seed's noise, +6 dB [deg]": curves["+6 dB SNR"][2],
                 "MUSIC on the seed's noise, +12 dB [deg]": curves["+12 dB SNR"][2]})
    return mine


def tab_reported(rep, mine, res, draws, noise_seed):
    rep.tab("Claude's numbers", "Each number as Claude reported it (chat and deck), beside this script's, printed to the "
                                "same precision." + (" With --noise-seed the study's numbers move a little; the verdicts and "
                                                     "the seed's facts should not." if noise_seed is not None else ""))
    rows = []
    for label, rep_v in dict(REPORTED, **REPORTED_DRAWS[draws]).items():
        got = as_text(mine[label], rep_v) if label in mine else "(not computed)"
        rows.append([label, rep_v, got, got == rep_v])
    for row, rep_v in REPORTED_VERDICTS.items():
        v = res[row].get("verdict")
        rows.append([f"verdict: {row}", rep_v, v, (v != "lower") if rep_v == "not lower" else v == rep_v])
    ok = sum(r[3] for r in rows)
    rep.count("Claude's numbers", ok, len(rows))
    rep.text(f"<b>{ok} of {len(rows)} agree.</b>")
    rep.table(["quantity", "Claude reported", "this script", ""], rows, status_cols=(3,))
    progress(f"  Claude's numbers: {ok} of {len(rows)} agree")


# ======================================================================================================================
# The figures
# ======================================================================================================================
def plot_methods(rep, plt, seed, est, labels, gui, deck):
    """Every row's estimate from each source: identical sources sit on top of each other."""
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(labels) + 1.4))
    for k, (m, lab) in enumerate(labels):
        srcs = {"mine": np.sort(np.atleast_1d(est[m]).astype(float)),
                "gui": (gui.seed["methods"][lab]["est"] if gui.seed and lab in gui.seed["methods"] else None),
                "deck": (deck["rows"][lab]["est"] if lab in deck["rows"] else None)}
        for src, dy in (("mine", 0.0), ("gui", -0.22), ("deck", 0.22)):
            if srcs[src] is not None:
                _, mk, c = SOURCES[src]
                ax.plot(srcs[src], [k + dy] * len(srcs[src]), mk, ms=7, color=c, mfc="none" if src != "mine" else c)
    for t in seed.gt:
        ax.axvline(t, **TRUTH)
    ax.set_yticks(range(len(labels)), [lab for _, lab in labels], fontsize=9); ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3); ax.set_xlabel("angle [deg]  (green dashed: the truths)")
    h = [plt.Line2D([], [], ls="none", marker=SOURCES[s][1], color=SOURCES[s][2], mfc="none" if s != "mine" else SOURCES[s][2],
                    label=SOURCES[s][0]) for s in SOURCES]
    ax.legend(handles=h, fontsize=8, loc="lower right")
    rep.figure(fig, "methods", "Every row's estimate: this script (filled circles), the GUI's Seed inspector (triangles) "
                               "and the presentation (squares), each a little off its row.")


def plot_fit_map(rep, plt, E, seed, fit):
    gt, ml2d = seed.gt, fit["ml2d"]
    s1 = np.abs(E.MG - (gt[0] + ml2d[0]) / 2) <= abs(gt[0] - ml2d[0]) / 2 + MAP_SPAN_DEG
    s2 = np.abs(E.MG - (gt[1] + ml2d[1]) / 2) <= abs(gt[1] - ml2d[1]) / 2 + MAP_SPAN_DEG
    U = PCT * (1 - fit["F"][np.ix_(s1, s2)].T / fit["total"])
    top = fit["eps_truth"] + (fit["eps_truth"] - fit["eps_ml2d"])   # as far above the truths as they are above the best
    fig, ax = plt.subplots(figsize=(6.5, 5.3))
    cf = ax.contourf(E.MG[s1], E.MG[s2], np.minimum(U, top), np.linspace(U.min(), top, 21), cmap="Blues_r")
    fig.colorbar(cf, label="power left unexplained [% of tr R]")
    ax.plot(*ml2d, "x", ms=14, mew=3, color=EST_COLOR, label=f"ML-2D's pick: {fit['eps_ml2d']:.3f} %")
    ax.plot(*gt, "P", ms=13, color=TRUTH["color"], mec="white", label=f"the truths: {fit['eps_truth']:.3f} %")
    ax.set_xlabel("angle 1 [deg]"); ax.set_ylabel("angle 2 [deg]")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    rep.figure(fig, "fit_map", "The fit over pairs of angles: darker means less power unexplained. ML-2D's pick sits "
                               "in the darkest valley; the truths do not.")


def plot_row_curve(rep, plt, seed, r, title, name):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    lo_x, hi_x = seed.gt.min() - VIEW_PAD_DEG, seed.gt.max() + VIEW_PAD_DEG
    y = np.maximum(r["db"], FLOOR_DB)
    ax.plot(r["grid"], y, color=CURVE_COLOR)
    lvl = lambda a: float(np.interp(a, r["grid"], y))
    for s, e in zip(r["start"], r["est"]):
        ax.annotate("", (e, lvl(e)), (s, lvl(s)), arrowprops=dict(arrowstyle="->", color=PEAK_COLOR))
    ax.plot(r["start"], [lvl(a) for a in r["start"]], "|", ms=16, mew=2, color=PEAK_COLOR, label="the peak it is measured from")
    ax.plot(r["est"], [lvl(a) for a in r["est"]], "o", ms=8, color=EST_COLOR, label="the row's estimate")
    for t in seed.gt:
        ax.axvline(t, **TRUTH)
    ax.plot([], [], **TRUTH, label="the truths")
    view = y[(r["grid"] > lo_x) & (r["grid"] < hi_x)]
    pad = 0.05 * (view.max() - view.min()) + 0.01
    ax.set_ylim(view.min() - pad, view.max() + pad)
    ax.set_xlim(lo_x, hi_x)
    ax.set_xlabel("angle [deg]"); ax.set_ylabel("dB re its top"); ax.legend(fontsize=8, loc="lower left")
    rep.figure(fig, f"est_minus_peak_{name}", f"{title}: its curve, the peaks its estimates are measured from, and the "
                                              f"estimates. |est − peak| = {np.max(np.abs(r['est'] - r['start'])):.2f}°.")


def plot_iaa(rep, plt, E, seed, ia):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    inside = np.abs(ia["grid"]) <= E.FRONT[1]
    ax.plot(ia["grid"][inside], np.maximum(ia["db"][inside], FLOOR_DB), color=CURVE_COLOR)
    ax.axhline(ia["cut"], color=EST_COLOR, ls=":", label=f"Hof's weak-peak cut, {ia['cut']:.2f} dB")
    for a, b in ia["peaks"]:
        kept = np.any(np.abs(a - ia["est"]) <= 0.05)
        ax.plot(a, b, "o" if kept else "X", ms=10, color=EST_COLOR if kept else "#a32b2b",
                label=f"{'kept' if kept else 'dropped'}: {a:.1f}° ({b:.2f} dB)")
    for t in seed.gt:
        ax.axvline(t, **TRUTH)
    ax.set_ylim(FLOOR_DB / 2, 1); ax.set_xlabel("angle [deg]"); ax.set_ylabel("dB re its top"); ax.legend(fontsize=8)
    rep.figure(fig, "iaa_cut", "IAA (Hof raw)'s spectrum in the ±70° cone: a peak below Hof's weak-peak cut is dropped.")


def plot_cell_row(rep, plt, cell, m, gcell, deck):
    edges, snr, c = cell["edges"], cell["snr"], cell[m]
    mid = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.semilogy(snr, np.maximum(c["rms"], 1e-3), ".", alpha=0.4, color="0.5", label="one stored seed")
    for src, meds in (("mine", c["medians"]), ("gui", gcell[m]["medians"]), ("deck", deck["cell"][m]["bin_median"])):
        lab, mk, col = SOURCES[src]
        ax.semilogy(mid, meds, mk + ("-" if src == "mine" else ""), color=col, ms=7, mfc="none" if src != "mine" else col,
                    label=f"median per SNR bin: {lab}")
    ax.semilogy(snr[SEED - 1], c["rms"][SEED - 1], "*", ms=18, color=EST_COLOR,
                label=f"seed 1: worse than {c['below']} of {len(snr)}; {c['bin_below']} of {c['bin_n']} in its bin")
    ax.set_xlabel("the seed's SNR [dB]"); ax.set_ylabel("error, RMS over its sources [deg]"); ax.legend(fontsize=8)
    rep.figure(fig, f"cell_{m.split()[0].lower()}", f"{m}: every stored seed of the cell, error against SNR, seed 1 "
                                                    "starred; the median per bin from each source.")


def plot_ingredient_errors(rep, plt, res, draws, gui_rows, dk):
    names = [n for n in study_names(res) if res[n]["group"] != "wave"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.boxplot([res[n]["err"] for n in names], vert=False, tick_labels=names, whis=(10, 90), showfliers=False)
    for k, n in enumerate(names):
        if "seed" in res[n]:
            ax.plot(res[n]["seed"], k + 1, "o", mfc="white", mec="k", ms=9, mew=2)
        for src, val, dy in (("gui", (gui_rows or {}).get(n, {}).get("pct", {}).get("50"), -0.3),
                             ("deck", dk[n]["pct"][0] if dk.get(n) else None, 0.3)):
            if val is not None:
                _, mk, c = SOURCES[src]
                ax.plot(val, k + 1 + dy, mk, ms=8, color=c, mfc="none", mew=1.8)
    ax.invert_yaxis(); ax.set_xlabel("ML-2D's error, RMS over the two sources [deg]")
    h = [plt.Line2D([], [], ls="none", marker=SOURCES[s][1], color=SOURCES[s][2], mfc="none", label=f"median: {SOURCES[s][0]}")
         for s in ("gui", "deck")] + [plt.Line2D([], [], ls="none", marker="o", mfc="white", mec="k", label="the seed's own draw")]
    ax.legend(handles=h, fontsize=8, loc="lower right")
    rep.figure(fig, "ingredient_errors", f"ML-2D's error over {draws} draws per row (this script: box = the middle half, "
                                         "whiskers = 10th to 90th percentile, orange bar = median). The GUI's and the "
                                         "presentation's medians are marked above and below each box.")


def plot_ingredient_music(rep, plt, res, gui_rows, dk):
    names = [n for n in study_names(res) if res[n]["group"] != "wave"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    shares = [PCT * res[n]["two"].mean() for n in names]
    ax.barh(range(len(names)), shares, color=MUSIC_COLOR, alpha=0.8, label="this script")
    for k, (n, v) in enumerate(zip(names, shares)):
        ax.text(v + 1.5, k, f"{v:.1f} %", va="center", fontsize=9)
        for src, val, dy in (("gui", (gui_rows or {}).get(n, {}).get("music_two"), -0.25),
                             ("deck", dk[n]["two"] if dk.get(n) else None, 0.25)):
            if val is not None:
                _, mk, c = SOURCES[src]
                ax.plot(PCT * val, k + dy, mk, ms=8, color=c, mfc="none", mew=1.8, label=SOURCES[src][0] if k == 0 else None)
    ax.set_yticks(range(len(names)), names); ax.invert_yaxis(); ax.set_xlim(0, PCT + 12)
    ax.set_xlabel("MUSIC (Hof raw) finds two peaks [% of the draws]"); ax.legend(fontsize=8, loc="lower right")
    rep.figure(fig, "ingredient_music", "How often MUSIC finds two peaks on the same draws: this script's bars, the GUI's "
                                        "and the presentation's shares marked on them.")


def plot_music_curves(rep, plt, E, seed, curves):
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, sty in zip((AS_DRAWN, REPLAY, SNR_ROW.format(d=SNR_STEPS_DB[-1])), ("-", "--", ":")):
        g, y, a = curves[name]
        inside = np.abs(g) <= E.FRONT[1]
        y = np.maximum(y - y[inside].max(), MUSIC_FLOOR_DB)
        line, = ax.plot(g[inside], y[inside], sty, lw=1.8, label=f"{name}: {len(a)} peak(s) {np.round(a, 1)}")
        ax.plot(a, np.interp(a, g, y), "o", mfc="white", color=line.get_color(), ms=8)
    for t in seed.gt:
        ax.axvline(t, **TRUTH)
    ax.set_xlabel("angle [deg]"); ax.set_ylabel("MUSIC [dB re its in-cone top]"); ax.legend(fontsize=8)
    rep.figure(fig, "music_seed_noise", "MUSIC (Hof raw) on the seed's own noise draw: as drawn, with the replay's one "
                                        "independent waveform, and at +12 dB. Only the +12 dB signal splits the peak.")


def plot_music_many(rep, plt, many, rho, gmany, dmany):
    fig, ax = plt.subplots(figsize=(10, 2.9))
    for k, r in enumerate((rho, 0.0)):
        p, lo, hi = many[r]
        ax.errorbar(PCT * p, k, xerr=[[PCT * (p - lo)], [PCT * (hi - p)]], fmt="o", color=SOURCES["mine"][2], capsize=6,
                    label=SOURCES["mine"][0] if k == 0 else None)
        for src, val, dy in (("gui", gmany.get(r), -0.25), ("deck", dmany.get(r), 0.25)):
            if val is not None:
                _, mk, c = SOURCES[src]
                ax.plot(PCT * val, k + dy, mk, ms=8, color=c, mfc="none", mew=1.8, label=SOURCES[src][0] if k == 0 else None)
        ax.text(PCT * hi + 1.5, k, f"{PCT * p:.1f} %  [{PCT * lo:.1f}, {PCT * hi:.1f}]", va="center", fontsize=9)
    ax.set_yticks([0, 1], [f"ρ = {rho:g}", "ρ = 0"]); ax.set_xlim(0, PCT); ax.set_ylim(1.7, -0.7)
    ax.set_xlabel(f"MUSIC finds two peaks, over {MUSIC_DRAWS} new waveforms on the seed's own noise [%]")
    ax.legend(fontsize=8, loc="center right")
    rep.figure(fig, "music_many", f"MUSIC's two-peak share over {MUSIC_DRAWS} fresh second waveforms, with its "
                                  f"{PCT * CI:.0f} % Wilson interval, from each source.")


def plot_summary(rep, plt, tabs):
    """Per tab, one bar per source: the share of the numbers it has that agree with this script, and the count."""
    shown = [t for t in tabs[1:] if t["counts"]]
    sources = list(dict.fromkeys(what for t in shown for what, _, _ in t["counts"]))     # in order of appearance
    colour = {SOURCES[s][0]: SOURCES[s][2] for s in SOURCES}
    h = SUMMARY_BAR_H / max(1, len(sources))
    fig, ax = plt.subplots(figsize=(10, 0.62 * len(shown) + 1.6))
    for k, t in enumerate(shown):
        counts = {what: (ok, n) for what, ok, n in t["counts"]}
        present = [w for w in sources if w in counts]                  # a tab's own sources, centred on its row
        for j, what in enumerate(present):
            ok, n = counts[what]
            y = k + (j - (len(present) - 1) / 2) * h
            c = colour.get(what, SUMMARY_OTHER_COLOR)
            ax.barh(y, PCT * ok / n, height=h * 0.9, color=c if ok == n else "white", edgecolor=c, lw=1.5,
                    label=what if k == next(i for i, u in enumerate(shown) if what in {w for w, _, _ in u["counts"]}) else None)
            ax.text(PCT * ok / n - 1, y, f"{ok}/{n}", ha="right", va="center", fontsize=8,
                    color="white" if ok == n else "#a32b2b")
    ax.set_yticks(range(len(shown)), [t["title"] for t in shown]); ax.invert_yaxis(); ax.set_xlim(0, PCT)
    ax.set_xlabel("agrees with this script [% of the numbers that source has]"); ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(sources), frameon=False)
    rep.figure(fig, "summary", "Each tab's comparisons, one bar per source: a full filled bar means every number that "
                               "source has agrees with this script (a hollow bar would mark a disagreement).")


# ======================================================================================================================
# The Summary tab, written last but shown first
# ======================================================================================================================
def tab_summary_fill(rep, plt, summary_tab, gui, use_gui, deck, args):
    rep.select(summary_tab)
    rows = []
    for t in rep.tabs[1:]:
        for what, ok, n in t["counts"]:
            rows.append([t["title"], what, f"{ok} of {n}", ok == n])
    rep.sub("Every comparison, tab by tab")
    rep.table(["tab", "source", "agrees on", ""], rows, status_cols=(3,))
    plot_summary(rep, plt, rep.tabs)
    rep.sub("The sources")
    pptx_after = deck["_pptx_time"] is not None and deck["_pptx_time"] >= deck["_data_time"]
    rep.table(["source", "what", "detail", "fresh"], [
        ["this script", "the reference", f"deck/check_hard_seed.py, {args.draws} draws per row, "
                                         f"{'the standard streams' if args.noise_seed is None else f'noise seed {args.noise_seed}'}", None],
        ["the GUI", "its data file", f"{GUI_DATA}, written {datetime.fromtimestamp(os.path.getmtime(GUI_DATA)):%Y-%m-%d %H:%M}", None],
        ["the GUI", "its seed runner", f"{args.gui_url}: " + ("reachable" if use_gui else "not reachable or --no-gui: skipped"),
         True if use_gui else None],
        ["the presentation", "its data file", f"{DECK_DATA}, written {deck['_data_time']:%Y-%m-%d %H:%M}, "
                                              f"{deck['noise_draws']} draws per row", None],
        ["the presentation", "its slides", (f"{DECK_PPTX}, built {deck['_pptx_time']:%Y-%m-%d %H:%M}: "
                                            + ("after its data file" if pptx_after else "BEFORE its data file: rebuild it"))
         if deck["_pptx_time"] else f"{DECK_PPTX} not found", pptx_after if deck["_pptx_time"] else None]],
              status_cols=(3,))


# ======================================================================================================================
def run_tabs(rep, args, E, D, plt, tr, seeds, gui, use_gui, deck):
    """Every tab in order; the Summary tab (the first) is filled at the end."""
    seed = load_seed(E)
    est = tab_methods(rep, plt, E, D, seed, tr, gui, deck)
    fit = fit_check(E, seed)
    tab_fit(rep, plt, E, seed, fit, gui, deck)
    rows4 = tab_est_minus_peak(rep, plt, E, seed, est, fit, gui, deck)
    cell = tab_cell(rep, plt, tr, gui, deck)
    sb = SceneBuilder(E, D, seed)
    progress(f"\n==== the ingredient study: {args.draws} draws per row (the GUI runs its own meanwhile)")
    res = ingredient_study(E, D, seed, sb, args.draws, seeds)
    gi = gui.ingredients() if use_gui and gui.study is not None else None   # the GUI's test, started at the beginning
    tab_ingredients(rep, plt, res, args.draws, (gi or {}).get("rows"), deck)
    curves, rho_hat = tab_music(rep, plt, E, seed, sb, res, gi, deck)
    tab_reported(rep, my_numbers(seed, fit, rows4, cell, res, curves, rho_hat, sb.rho), res, args.draws, args.noise_seed)


def main():
    args = parse_args()
    E, D = setup(args)
    import matplotlib.pyplot as plt
    seeds = STREAM_SEEDS if args.noise_seed is None else (args.noise_seed, args.noise_seed + 1, args.noise_seed + 2)
    tr = np.load(TRACES)
    rep = Report(f"Hard seed check: {SCEN}, {COL}, seed {SEED} ({args.draws} draws per row)")
    summary_tab = rep.tab("Summary", "This script recomputes every number independently. Each tab compares it with the "
                                     "GUI (what the page loads and shows) and with the presentation (the data file its "
                                     "slides are built from).")
    failure, use_gui = None, False
    try:
        gui, use_gui = load_gui(args)
        deck = load_deck()
        run_tabs(rep, args, E, D, plt, tr, seeds, gui, use_gui, deck)
        tab_summary_fill(rep, plt, summary_tab, gui, use_gui, deck, args)
    except Exception:                                # the report still gets written, with the error in it
        failure = traceback.format_exc()
        rep.tab("Error", f"<pre>{html.escape(failure)}</pre>")
        progress(failure)
    counts = [c for t in rep.tabs for c in t["counts"]]
    n_ok, n_all = sum(c[1] for c in counts), sum(c[2] for c in counts)
    by_src = {}
    for what, ok, n in counts:
        a, b = by_src.get(what, (0, 0))
        by_src[what] = (a + ok, b + n)
    detail = "; ".join(f"{w}: {a} of {b}" for w, (a, b) in by_src.items())
    summary = (f"<b>{n_ok} of {n_all} comparisons agree</b> ({detail})." + ("" if use_gui else
               " The seed runner was not reachable: the GUI's replies were not checked.") if failure is None else
               f"<b>The run stopped with an error</b> (see the Error tab); {n_ok} of {n_all} comparisons agree so far.")
    path = rep.write(summary, failure is None and n_ok == n_all)
    progress(f"\n{n_ok} of {n_all} comparisons agree ({detail}).\nReport: {path}")
    if not args.no_show:
        open_report(path)
    if failure:
        sys.exit(1)


if __name__ == "__main__":
    main()
