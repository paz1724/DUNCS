"""Sanitizing for the sanitized interview deck (2026-12-12).

The user (2026-12-12): "We need two versions as well: sanitized and full". The approved design follows the user's
Localization interview decks (Hof repo, DTOA_Standalone/python/interview_deck.py): one ordered replacement list,
applied to every string of the sanitized deck and to every text drawn into its images; a leak check over all of it;
speaker notes only in the full deck. Spacing and aperture stay in wavelengths; the carrier and metres go.

The plots that other scripts draw for the reused slides are redrawn here with the same code and the text hook on,
into data/simulations/Plots/san/ (their JSON goes to results/san/, never over the originals):

    python deck/sanitize.py figs          every job below, one process each (the scripts parse argv at import)
    python deck/sanitize.py fig <job>     one job: algo | duwhy | prx
"""
import os, re, sys, json, subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PLOTS = REPO / "data/simulations/Plots"
SAN_PLOTS = PLOTS / "san"
SAN_RES = REPO / "data/simulations/results/san"

# Ordered: specific phrases first. Every pattern must be idempotent (san(san(s)) == san(s)).
SAN_MAP = [
    (r" ?\((?:the legacy |Hof['’]s )?\\texttt\{[^{}]*\}\)", ""),      # a code name in brackets: dropped
    (r" ?\([a-z]{2,}(?:_[a-z0-9]{2,})+\)", ""),
    (r" ?\((?:the legacy |Hof['’]s )[a-z]+[A-Z][A-Za-z]*\)", ""),    # a legacy feature name in brackets: dropped
    (r"^ml_refine_count: ", ""),                                     # the C4 subtitle: the title names the stage
    (r"ml\\?_refine\\?_count", "refine"),                             # the stage's symbol in equations and legends
    (r"HofHakshatot", "the reference system"),
    (r"\(initByML off\)", "(no ML initialisation)"),                 # the legacy start-up switch (MFOCUSS, IAA)
    (r"initByML", "ML initialisation"),
    (r" ?\(Take_only_strongest_peak\)", ""),                         # legacy function names in the algorithm slides
    (r"layer: Hof['’]s MFOCUSS_Core", "layer: the legacy MFOCUSS core"),
    (r"MFOCUSS_Core", "MFOCUSS core"),
    (r"\bDOA_BF\b", "beamscan"),
    (r"\bLP_ESTIMATOR\b", "a setting"),
    (r"DUHofMFOCUSS", "DU-MFOCUSS"),
    (r"HofDOA(\.\w+)?", "the legacy DOA code"),
    (r"Hof['’]s cArray Calc_DOA_(\w+)", r"the legacy \1 code"),
    (r"Hof['’]s cArray (\w+)", r"the legacy \1"),
    (r"Hof['’]s cArray", "the legacy array code"),
    (r"\bcArray\b", "the array code"),
    (r"Hof['’]s MATLAB", "the legacy MATLAB code"),
    (r"Hof['’]s DataSim simulator", "the high-fidelity simulator"),
    (r"stays Hof['’]s", "stays as in the legacy code"),
    (r"keeps Hof['’]s", "keeps the legacy one"),
    (r"\(Hof raw\)", "(legacy, raw)"),
    (r"\(Hof(['’]s)?\)", "(legacy)"),
    (r"(^|(?<=[.:!?] ))Hof['’]s own", r"\1The legacy code's own"),
    (r"Hof['’]s own", "the legacy code's own"),
    (r"the other Hof rows", "the other legacy rows"),
    (r"(^|(?<=[.:!?] ))Hof['’]s", r"\1The legacy"),
    (r"Hof['’]s", "the legacy"),
    (r"Hof raw", "legacy, raw"),
    (r"\bHof\b", "the legacy code"),
    (r"(?i)hof", "legacy"),
    (r"DataSim simulator", "high-fidelity simulator"),
    (r"(?i)datasim", "high-fidelity sim"),
    (r"(?i)mitvah", "the field site"),
    (r"ULA3[\w.]*", "the 5-element array"),
    (r"(\d+\.\d+) m apart: (\S+) wavelengths", r"\2 wavelengths apart"),
    (r"150\s*MHz, wavelength \d+\.\d+ m\. Aperture \d+\.\d+ m = ", "VHF. Aperture "),
    (r"150[\s\-~]*MHz", "VHF"),
    (r"\brecorded\b", "tabulated"),
    (r"\bRecorded\b", "Tabulated"),
    (r"a measured table per angle", "a table per angle"),
    (r"\b([Tt]he) measured table", r"\1 steering table"),
    (r"\b([Tt]he) measured array['’]s", r"\1 array's"),
    (r"on a measured array", "when elements are not identical"),
    (r"\bmeasured (steering|table|pattern|array)", r"tabulated \1"),
    (r"\bMeasured (steering|table|pattern|array)", r"Tabulated \1"),
]
LEAK = [r"(?i)hof", r"(?i)datasim", r"(?i)mitvah", r"ULA3", r"cArray", r"Calc_DOA", r"MHz", r"\b2\.0+\s*m\b", r"\b0\.46\s*m\b",
        r"\b1\.84\s*m\b", r"\brecorded\b", r"(?i)\bmeasured (steering|table|pattern|array)", r"\.py\b", r"\.mat\b",
        r"\b(deck|src|data)/", r"eval_150", r"Daniel", r"paz1724", r"Magnaton",
        r"\\texttt\{", r"\b[a-z]{2,}(?:\\?_[a-z0-9]{2,})+\b", r"\b[A-Z][A-Za-z0-9]*_[A-Za-z0-9]{2,}\w*\b", r"(?<!\\)\b[a-z]+[A-Z][a-z]+[A-Za-z]*\b",   # code names
        r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{7,8}\b"]


def san(s):
    if not isinstance(s, str):
        return s
    for pat, rep in SAN_MAP:
        s = re.sub(pat, rep, s)
    return s


def leaks(items):
    """items: (where, text) pairs -> [(where, pattern, context)] for every LEAK match."""
    hits = []
    for where, t in items:
        for pat in LEAK:
            for m in re.finditer(pat, t or ""):
                hits.append((where, pat, t[max(0, m.start() - 40):m.end() + 40].replace("\n", " ")))
    return hits


def hook_text(record):
    """Every string matplotlib draws is sanitized and appended to record."""
    import matplotlib.text as mt
    orig = mt.Text.set_text

    def set_text(self, s):
        if isinstance(s, str):
            s = san(s)
            if s.strip():
                record.append(s)
        return orig(self, s)
    mt.Text.set_text = set_text


# ---------------------------------------------------------------- the reused plots, redrawn
# job -> (the original image(s), their sanitized copies); the deck builder refuses a copy older than its original
JOBS = {"algo": (PLOTS / "algo", SAN_PLOTS / "algo"),
        "duwhy": (PLOTS / "du_prior_why.png", SAN_PLOTS / "du_prior_why.png"),
        "prx": (PLOTS / "impl/prior_refine_example.png", SAN_PLOTS / "prior_refine_example.png")}


def run_job(job):
    SAN_PLOTS.mkdir(parents=True, exist_ok=True)
    SAN_RES.mkdir(parents=True, exist_ok=True)
    rec = []
    hook_text(rec)
    for p in (str(REPO), str(REPO / "deck")):
        if p not in sys.path:
            sys.path.insert(0, p)
    if job == "algo":                                   # its docstring's command: CPU, every section
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        sys.argv = [sys.argv[0], "all"]
        import deck.algo_deck_figures as F
        F.PLOTS = str(JOBS["algo"][1])
        os.makedirs(F.PLOTS, exist_ok=True)
        F.OUT = str(SAN_RES / "algo_deck_figures.json")
        F.main()
    elif job == "duwhy":                                # the figure only, from the saved bench numbers
        import deck.du_prior_why as D
        D.FIG = str(JOBS["duwhy"][1])
        D.figure(json.load(open(REPO / D.OUT, encoding="utf-8")))
    elif job == "prx":                                  # one bench scene, rerun and checked against the traces
        sys.argv = sys.argv[:1]
        import deck.prior_refine_example as P
        P.FIG = str(JOBS["prx"][1])
        P.OUT = str(SAN_RES / "prior_refine_example.json")
        P.main()
    else:
        raise SystemExit(f"unknown job {job}: {' | '.join(JOBS)}")
    (SAN_PLOTS / f"image_text_{job}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"job {job}: {len(rec)} strings drawn, {len(leaks([(job, s) for s in rec]))} leak hits", flush=True)


def image_text():
    """The text drawn into every redrawn plot, as (where, text) pairs."""
    out = []
    for job in JOBS:
        p = SAN_PLOTS / f"image_text_{job}.json"
        assert p.exists(), f"no record of job {job}: run python deck/sanitize.py figs"
        out += [(f"image:{job}", s) for s in json.loads(p.read_text(encoding="utf-8"))]
    return out


def check_fresh():
    """Every sanitized copy exists and is newer than its original."""
    stale = []
    for job, (src, dst) in JOBS.items():
        pairs = [(s, dst / s.name) for s in src.glob("*.png")] if src.is_dir() else [(src, dst)]
        for s, d in pairs:
            if src.is_dir() and not d.exists():
                continue                                # an old plot the algo script no longer draws
            if not d.exists() or d.stat().st_mtime < s.stat().st_mtime:
                stale.append(str(d))
    assert not stale, f"sanitized plots missing or older than their originals: {stale[:5]}; run python deck/sanitize.py figs"


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "figs":
        for j in JOBS:
            subprocess.run([sys.executable, __file__, "fig", j], check=True)
    elif cmd == "fig":
        run_job(sys.argv[2])
    else:
        raise SystemExit(__doc__)
