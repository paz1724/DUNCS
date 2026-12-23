"""The DoA Explorer's run engine (Task 63, 2026-12-09).

The user: "for each algorithm an option to run the doa in each setup of parameters of the algo and see the relevant
plots, debug and montecarlo analysis plots to see in my own eyes the performance of each algo".

Every run goes through the bench's own code (deck/eval_150.py): the same scenes (cell_scenes), the same estimators,
the same refinements, the same scoring. A run changes ONE algorithm's parameters and its last stage; every other
stage stays as deployed. The parameters are read from the code (HofDOA's signature, eval_150's constants, the
networks' readout buffers), never typed here, so the forms cannot drift from the code.

A run's setup at the deployed setting on the bench's own scenes (scenes 1..400, the cell's SNR and coherence) is a
PRESET: it is read from the bench's stored estimates (eval_150_traces.npz) instead of recomputed. deck/explorer/
parity.py checks that a recomputed run gives those same estimates, so a preset and a fresh run are the same thing.

Task 67 (2026-12-17): the Swin/Caps pilot's five designs run here too ("pilot" algorithms). Their presets are the
pilot's own bench run (deck/swincaps_pilot.py bench -> swincaps_pilot_bench.npz: the bench's scenes, scored after dev and
held-out), and candidates() ranks them two ways: among the bench's 11 deployed rows (pilot rows unranked, as every
deck), or all 16 together (the Swin/Caps design deck's Comparison 2).

Used by deck/gui/seed_server.py (one process, one GPU context): it calls init() with its run lock and helpers.
"""
import ast, json, hashlib, inspect, re, sys, threading, time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

import deck.eval_150 as E
import deck.doa_scenes as D
from src.methods_pack.hof_doa import HofDOA, LAMBDA_MODELS, LAMBDA_RULE_FILE
from src.methods_pack.lp_estimator import LP_KINDS, lp_file
from src.models_pack.doa_former_lite import DoAFormerLite

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/simulations/explorer"            # run cache, timing, per-item figures
RUNS = OUT / "runs"
TIMING = OUT / "timing.json"                       # seconds per scene per algorithm, measured by parity.py
TRACES = ROOT / "data/simulations/results/eval_150_traces.npz"
PILOT_BENCH = ROOT / "data/simulations/results/swincaps_pilot_bench.npz"   # the pilot designs' presets (Task 67)
BENCH_N = E.N                                      # scenes per cell in the stored bench (400)
DEFAULT_N = 100                                    # scenes per cell of a new run: a usable CI in minutes
MAX_N = 2000                                       # scenes per cell a run may ask for
MAX_FIRST = 100_000                                # the first scene index a run may start at (scenes past 400 are fresh)
BOOT = 2000                                        # bootstrap resamples (the bench's paired-bootstrap rule)
BOOT_CI = (2.5, 97.5)                              # a 95 % interval; one that spans 0 is a tie
BOOT_SEED = 0
ERR_CLIP_DEG = 90.0                                # per-source errors are stored clipped here, as the bench does
DECIMALS = 6                                       # angles, errors and SNR in results [deg, dB]
SNR_BIN_DB = 3.0                                   # Monte Carlo "vs SNR" bins
SEP_BIN_DEG = 5.0                                  # "vs separation" bins for pairs
PROGRESS_EVERY = 1                                 # scenes between status updates

LOCK = threading.Lock()                            # replaced by the seed runner's RUN_LOCK in init()
SCENE = threading.Lock()                           # runs take turns scene by scene (Job.run)
HELPERS = {}                                       # the seed runner's display helpers (joint_profile), from init()


def init(lock, **helpers):
    global LOCK
    LOCK = lock
    HELPERS.update(helpers)
    RUNS.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- where the code reads a parameter
def _src_line(path, pattern, after=None):
    """1-based line of the first match of `pattern` in a repo file (after the first match of `after`, if given), as
    'file:line': the registry's 'where'."""
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    k0 = 0 if after is None else next(k for k, line in enumerate(lines) if re.search(after, line))
    for k in range(k0, len(lines)):
        if re.search(pattern, lines[k]):
            return f"{path}:{k + 1}"
    raise LookupError(f"{pattern!r} not in {path}")


HOF_FILE, EV_FILE, LITE_FILE = "src/methods_pack/hof_doa.py", "deck/eval_150.py", "src/models_pack/doa_former_lite.py"
HOF_DEF = {k: p.default for k, p in inspect.signature(HofDOA.__init__).parameters.items()
           if p.default is not inspect.Parameter.empty}
LITE_DEF = {k: p.default for k, p in inspect.signature(DoAFormerLite.__init__).parameters.items()
            if p.default is not inspect.Parameter.empty}
BENCH_HOF_KW = {"mfocuss": {"pair_lambda": E.PAIR_LAMBDA}}   # eval_150.mfocuss_hof: the bench's MFOCUSS


def hof_param(name, label, main=False, kind=None, lo=None, hi=None, log=False, help="", alg="ml"):
    """A HofDOA constructor keyword: its default from the signature (or the bench's own value)."""
    d = BENCH_HOF_KW.get(alg, {}).get(name, HOF_DEF[name])
    kind = kind or ("bool" if isinstance(d, bool) else "int" if isinstance(d, int) else "float")
    return dict(name=name, label=label, default=d, type=kind, min=lo, max=hi, log=log, main=main, help=help,
                where=_src_line(HOF_FILE, rf"\b{name}=", after=r"class HofDOA") if name != "pair_lambda" or alg != "mfocuss"
                else _src_line(EV_FILE, r"^PAIR_LAMBDA ="), apply="hof")


def ev_param(name, label, main=False, kind=None, lo=None, hi=None, log=False, help=""):
    """An eval_150 module constant that its functions read at call time."""
    d = getattr(E, name)
    kind = kind or ("bool" if isinstance(d, bool) else "int" if isinstance(d, int) else "float")
    return dict(name=name, label=label, default=d, type=kind, min=lo, max=hi, log=log, main=main, help=help,
                where=_src_line(EV_FILE, rf"^{name} ="), apply="global")


def arg_param(name, label, default, where, main=False, kind=None, lo=None, hi=None, log=False, help=""):
    """A keyword the run passes to an eval_150 function (its default is that function's)."""
    kind = kind or ("bool" if isinstance(default, bool) else "int" if isinstance(default, int) else "float")
    return dict(name=name, label=label, default=default, type=kind, min=lo, max=hi, log=log, main=main, help=help,
                where=where, apply="arg")


def net_param(name, label, main=False, kind="float", lo=None, hi=None, log=False, help=""):
    """A DoAFormerLite readout setting: None = the value trained with the checkpoint (per domain)."""
    return dict(name=name, label=label, default=None, type=kind, min=lo, max=hi, log=log, main=main, help=help,
                where=_src_line(LITE_FILE, rf"^\s+{name}:"), apply="net",
                trained={dom: _trained(dom, name) for dom in E.LEARNED})


def _trained(dom, name):
    """Per algorithm that runs a network: the setting its own checkpoint holds (pilot designs included)."""
    out = {}
    for key, a in ALGOS.items():
        if not a.get("net"):
            continue
        m = NETS[dom][a["net"]]
        v = getattr(m, name) if name != "map_win_deg" else np.rad2deg(m.map_win)
        out[key] = round(float(v.item() if torch.is_tensor(v) else v), DECIMALS)
    return out


# ---------------------------------------------------------------- the algorithms
COMMON_HOF = lambda alg: [
    hof_param("min_dist_doa_cluster_deg", "peak spacing [deg]", alg=alg, lo=0.1, hi=20.0,
              help="findpeaks MinPeakDistance: no two estimates closer than this"),
    hof_param("power_ratio_min_max_th", "weak-peak threshold", alg=alg, lo=0.0, hi=1.0,
              help="a peak below min + this share of (max - min) of the spectrum is dropped"),
    hof_param("skip_if_edge_ml", "edge skip", alg=alg,
              help="no estimate when the beamscan peaks on the dictionary's end atom (Hof bSkipifEdgeML)")]
REFINE_PARAMS = [
    ev_param("AP_MAX_ITER", "AP sweeps", lo=1, hi=100, help="alternating-projection sweeps of the ML climb"),
    ev_param("AP_TOL_DEG", "AP stop [deg]", lo=1e-4, hi=1.0, log=True, help="stop when no angle moves more"),
    arg_param("drop_edge", "drop cone-edge angles", E.REFINE_DROP_EDGE, _src_line(EV_FILE, r"^REFINE_DROP_EDGE ="),
              main=True, help="a pair angle left on the ±70° cone edge is reported as a miss"),
    arg_param("interior", "interior peaks only", E.REFINE_INTERIOR, _src_line(EV_FILE, r"^REFINE_INTERIOR ="),
              help="place angles on interior peaks only (not adopted on dev)"),
    arg_param("monotone", "monotone spacing jumps", E.REFINE_MONOTONE, _src_line(EV_FILE, r"^REFINE_MONOTONE ="),
              help="a spacing jump only if it keeps the fit (not adopted on dev)")]
PRIOR_PARAMS = [
    ev_param("DU_PRIOR_WIN_DEG", "prior window [deg]", main=True, lo=0.5, hi=30.0,
             help="search half-width around DU's own angles"),
    arg_param("w_inc", "prior weight, independent", E.DU_PRIOR_W_INC, _src_line(EV_FILE, r"^DU_PRIOR_W_INC ="),
              lo=1e-3, hi=1e6, log=True, help="w at ρ = 0 [deg²]: larger follows the likelihood more"),
    arg_param("w_coh", "prior weight, coherent", E.DU_PRIOR_W_COH, _src_line(EV_FILE, r"^DU_PRIOR_W_COH ="),
              lo=1e-3, hi=1e6, log=True, help="w at ρ = 1 [deg²]"),
    ev_param("DU_ECHO_RULE", "echo rule", help="a stronger prior on DU's own angles when echoes show (off since 11-30)")]
def net_params(readout="map"):
    """A network's readout settings (built after ALGOS: the trained values are read from each algorithm's network).
    readout: the deployed one ("raw" for Swin A, whose network angles go to the ML refine)."""
    return [
        dict(name="readout", label="readout", default=readout, type="choice", choices=["map", "raw"], main=True,
             help="map: the likelihood within the network's σ; raw: the network's own μ",
             where=_src_line(LITE_FILE, r"self.use_map = True"), apply="readout"),
        net_param("map_beta_single", "β one source", lo=0.0, hi=1e3, help="likelihood weight, one source"),
        net_param("map_beta_pair_inc", "β independent pair", lo=0.0, hi=1e3, help="likelihood weight, incoherent pair"),
        net_param("map_beta_pair_coh", "β coherent pair", lo=0.0, hi=1e3, help="likelihood weight, coherent pair"),
        net_param("map_kappa", "κ (σ window)", lo=0.0, help="pairs: each source within μ ± κσ (inf: no limit)"),
        net_param("map_win_deg", "MAP window [deg]", lo=0.5, hi=40.0, help="pairs: half-window of the 2-D MAP search")]


# The networks the registry runs, per domain: the deployed two (eval_150.LEARNED) and the pilot designs, built from
# their checkpoints exactly as deck/swincaps_pilot.py builds them (eval_150.build: strict, eval mode).
PILOT_NETS = {"swin": ("DoASwin", {}, "doaswin_150MHz_{dom}.pt"),
              "swin_b": ("DoASwin", {"cov_channels": True}, "doaswincov_150MHz_{dom}.pt"),
              "swin_c": ("DoASwin", {"cov_channels": True, "cov_token": True}, "doaswintok_150MHz_{dom}.pt"),
              "caps": ("DoACaps", {}, "doacaps_150MHz_{dom}.pt")}
NETS = {dom: {"dfm": E.LEARNED[dom]["dfm"], "lite": E.LEARNED[dom]["lite"],
              **{k: E.build(t, p, w.format(dom=dom)) for k, (t, p, w) in PILOT_NETS.items()}} for dom in E.LEARNED}

# refinement kinds: label, help
REFINES = {
    "none": ("none", "the algorithm's own output"),
    "ml_refine": ("count-aware ML refine", "each angle climbs its own lobe of the joint ML fit; a missing one is added"),
    "two_start": ("two-start ML refine", "refine from the network's angles and from MUSIC's; keep the better fit"),
    "prior": ("prior refine", "MAP search near DU's own angles: the ML gain must pay for the move"),
    "deployed": ("deployed (per domain)", "two-start on the Synth-trained net, none on the Sim-trained net"),
}

# key: name, bench row deployed / raw, kind, family, its HofDOA key, colour and marker (the old GUI's), parameters,
# refinement kinds allowed and the deployed one. "why": one line on why it is in the comparison.
ALGOS = {
    "ml": dict(name="ML (beamscan)", row="ML (beamscan)", raw="ML (beamscan)", kind="classical", hof="ml",
               color="#0F6E5C", marker="circle", refines=["none", "ml_refine"], refine="none",
               params=lambda: COMMON_HOF("ml") + [hof_param("ml_filter_as_hof", "Hof's weak-peak filter (dB)",
                                                            help="False: the threshold in linear power")],
               why="the one-source ML estimate: a beam steered over the cone; one lobe per pair below ~20°"),
    "ml2d": dict(name="ML-2D (joint)", row="ML-2D (joint)", raw="ML-2D (joint)", kind="classical", hof=None,
                 color="#B4531A", marker="x", refines=["none"], refine="none", params=lambda: [],
                 why="the joint deterministic ML over both angles: exhaustive, the accuracy reference"),
    "mlap": dict(name="ML-AP (alt. proj.)", row="ML-AP (alt. proj.)", raw="ML-AP (alt. proj.)", kind="classical",
                 hof=None, color="#3D5A98", marker="cross", refines=["none"], refine="none",
                 params=lambda: [dict(p, main=True) if p["name"] == "AP_MAX_ITER" else p for p in REFINE_PARAMS[:2]],
                 why="the same fit one angle at a time: linear cost, can stop on a local maximum"),
    "music": dict(name="MUSIC", row="MUSIC (classical)", raw="MUSIC (Hof raw)", kind="classical", hof="music",
                  color="#8A2E5D", marker="square", refines=["none", "ml_refine"], refine="ml_refine",
                  params=lambda: COMMON_HOF("music"),
                  why="noise-subspace spectrum: sharp peaks, needs enough SNR and independent sources"),
    "mfocuss": dict(name="MFOCUSS", row="MFOCUSS", raw="MFOCUSS (Hof raw)", kind="classical", hof="mfocuss",
                    color="#9E2B2B", marker="diamond", refines=["none", "ml_refine"], refine="ml_refine",
                    params=lambda: [
                        hof_param("pair_lambda", "pair λ", alg="mfocuss", main=True, lo=1e-6, hi=1.0, log=True,
                                  help="λ for two sources (the bench's 3e-4); one source uses the Lambda stage"),
                        hof_param("lambda_stage", "Lambda stage", alg="mfocuss", main=True,
                                  help="Hof's one-source λ pick (the model below); off: λ = λ_init"),
                        dict(name="lambda_model", label="Lambda model", default=HOF_DEF["lambda_model"], type="choice",
                             choices=list(LAMBDA_MODELS), main=True, apply="hof",
                             where=_src_line(HOF_FILE, r"\blambda_model=", after=r"class HofDOA"),
                             help="rule: Hof's deployed lambda_rule tree; threshold: the retired eigen-entropy table"),
                        hof_param("max_iters", "iterations", alg="mfocuss", main=True, lo=1, hi=500),
                        hof_param("p_init", "p initial", alg="mfocuss", main=True, lo=1e-4, hi=2.0, log=True),
                        hof_param("lambda_init", "λ initial", alg="mfocuss", lo=1e-6, hi=10.0, log=True),
                        hof_param("lambda_growth_rate", "λ growth", alg="mfocuss", lo=0.0, hi=10.0),
                        hof_param("lambda_max_th", "λ max", alg="mfocuss", lo=1e-6, hi=10.0, log=True),
                        hof_param("p_decay_rate", "p decay", alg="mfocuss", lo=0.0, hi=1.0),
                        hof_param("p_min_th", "p min", alg="mfocuss", lo=1e-4, hi=2.0, log=True),
                        hof_param("epsilon", "stop tolerance ε", alg="mfocuss", lo=1e-8, hi=1.0, log=True),
                        hof_param("prune_gamma_th_db", "prune threshold [dB]", alg="mfocuss", lo=-300.0, hi=0.0),
                        hof_param("mf_power_th_db", "weak-peak power [dB]", alg="mfocuss", lo=-300.0, hi=0.0),
                        hof_param("nf_rms", "normalisation RMS", alg="mfocuss", lo=0.1, hi=100.0),
                        *COMMON_HOF("mfocuss")[:1], COMMON_HOF("mfocuss")[2]],
                    why="sparse recovery: few atoms explain the snapshots; resolves inside one beam"),
    "mft": dict(name="MFOCUSS tuned", row="MFOCUSS tuned", raw="MFOCUSS tuned (raw)", kind="classical", hof=None,
                color="#8811EE", marker="star-diamond", refines=["none", "ml_refine"], refine="ml_refine",
                params=lambda: [dict(name="estimator", label="λ, p estimator", default=E.LP_ESTIMATOR, type="choice",
                                     choices=list(LP_KINDS), main=True, apply="lp",
                                     where=_src_line(EV_FILE, r"^LP_ESTIMATOR ="),
                                     help="tree: gridded (one (λ, p) pair per leaf); net: gridless (a small net)")],
                why="MFOCUSS with one λ and one p per scene, picked from the scene's features (Task 70)"),
    "iaa": dict(name="IAA", row="IAA", raw="IAA (Hof raw)", kind="classical", hof="iaa",
                color="#7A5C15", marker="triangle-up", refines=["none", "ml_refine"], refine="ml_refine",
                params=lambda: [hof_param("iaa_iters", "iterations", alg="iaa", main=True, lo=1, hi=200),
                                hof_param("iaa_tol", "stop tolerance", alg="iaa", lo=1e-10, hi=1.0, log=True),
                                hof_param("iaa_lambda", "loading λ", alg="iaa", lo=0.0, hi=10.0)] + COMMON_HOF("iaa"),
                why="iterative adaptive spectrum: few snapshots, no subspace split, no tuning"),
    "du": dict(name="DU-MFOCUSS", row="DU-MFOCUSS", raw="DU-MFOCUSS (raw)", kind="learned", hof=None,
               color="#8970CE", marker="hexagon", refines=["none", "ml_refine", "prior"], refine="prior",
               params=lambda: [], why="MFOCUSS unrolled, with learned shifts on its own λ and p, both kept inside (0, 1)"),
    "ssn": dict(name="SubspaceNet", row="SubspaceNet-MUSIC", raw="SubspaceNet-MUSIC (raw)", kind="learned", hof=None,
                color="#CC8317", marker="triangle-down", refines=["deployed", "none", "ml_refine", "two_start"],
                refine="deployed", params=lambda: [],
                why="a CNN cleans the covariance, then MUSIC reads it"),
    "dfm": dict(name="DoAFormer", row="DoAFormer", raw="DoAFormer (raw)", kind="learned", hof=None,
                color="#51A0AD", marker="triangle-left", refines=["none", "ml_refine"], refine="none",
                params=net_params, net="dfm",
                why="transformer: angles and their σ, then the likelihood within σ (MAP); first in the ranking"),
    "lite": dict(name="DoAFormer-Lite", row="DoAFormer-Lite", raw="DoAFormer-Lite", kind="learned", hof=None,
                 color="#643E0F", marker="pentagon", refines=["none", "ml_refine"], refine="none",
                 params=net_params, net="lite", chosen=True,
                 why="DoAFormer at 11× fewer weights: the implementation choice"),
    # ---- the Swin/Caps pilot (Task 67): not deployed. row / raw: its rows in swincaps_pilot_bench.npz (the preset
    # and the network's own angles); each has its own algorithm tab (blocks.json, deck/explorer/export_blocks.py)
    "swin": dict(name="DoA-Swin", row="DoA-Swin", raw="DoA-Swin net only", kind="pilot", hof=None, pilot=True,
                 color="#1F77B4", marker="triangle-right", refines=["none", "ml_refine"], refine="none",
                 params=net_params, net="swin",
                 why="shifted windows along the angle axis of three spectra (pilot run 2); MAP readout"),
    "swin_a": dict(name="DoA-Swin + ML refine (A)", row="DoA-Swin + ML refine", raw="DoA-Swin net only", kind="pilot",
                   hof=None, pilot=True, color="#5DADE2", marker="triangle-ne", refines=["none", "ml_refine"],
                   refine="ml_refine", params=lambda: net_params("raw"), net="swin",
                   why="pilot step A: DoA-Swin's own angles, then MUSIC's count-aware ML refine"),
    "swin_b": dict(name="DoA-Swin-Cov (B)", row="DoA-Swin-Cov", raw="DoA-Swin-Cov net only", kind="pilot", hof=None,
                   pilot=True, color="#2CA02C", marker="star", refines=["none", "ml_refine"], refine="none",
                   params=net_params, net="swin_b",
                   why="pilot step B: Swin with the covariance as 2N more input rows per bin"),
    "swin_c": dict(name="DoA-Swin-Tok (C)", row="DoA-Swin-Tok", raw="DoA-Swin-Tok net only", kind="pilot", hof=None,
                   pilot=True, color="#D35400", marker="bowtie", refines=["none", "ml_refine"], refine="none",
                   params=net_params, net="swin_c",
                   why="pilot step C: step B plus one covariance token every window reads"),
    "caps": dict(name="DoA-Caps", row="DoA-Caps", raw="DoA-Caps net only", kind="pilot", hof=None, pilot=True,
                 color="#AD1457", marker="hourglass", refines=["none", "ml_refine"], refine="none",
                 params=net_params, net="caps",
                 why="Lite's encoder, then capsules with routing by agreement; MAP readout"),
}
BENCH_ALGS = [k for k, a in ALGOS.items() if not a.get("pilot")]   # the bench's deployed rows (its own ranking)
CHOSEN = "lite"
PARAMS = {k: a["params"]() for k, a in ALGOS.items()}
REFINE_SPEC = {"ml_refine": REFINE_PARAMS, "two_start": [p for p in REFINE_PARAMS if p["name"] == "drop_edge"],
               "prior": PRIOR_PARAMS + REFINE_PARAMS[:2], "none": [], "deployed": []}
CELLS = [f"{s}|{c[0]}" for s in E.SCEN for c in E.COLUMNS]
COLS = {c[0]: c for c in E.COLUMNS}


# ---------------------------------------------------------------- setups
def _cast(spec, v):
    if v is None or v == "":
        return spec["default"] if spec["apply"] != "net" else None
    t = spec["type"]
    if t == "bool":
        return v if isinstance(v, bool) else str(v).lower() in ("1", "true", "on", "yes")
    if t == "choice":
        if v not in spec["choices"]:
            raise ValueError(f"{spec['name']}: {v!r} not one of {spec['choices']}")
        return v
    v = int(v) if t == "int" else float(v)
    if (spec.get("min") is not None and v < spec["min"]) or (spec.get("max") is not None and v > spec["max"]):
        raise ValueError(f"{spec['label']} = {v} is outside [{spec['min']}, {spec['max']}]")
    return v


def normalize(setup):
    """A setup with every parameter filled (defaults included), so equal setups hash equally."""
    alg = setup["alg"]
    if alg not in ALGOS:
        raise ValueError(f"unknown algorithm {alg!r}")
    a = ALGOS[alg]
    p_in = setup.get("params") or {}
    params = {s["name"]: _cast(s, p_in.get(s["name"])) for s in PARAMS[alg]}
    rf = setup.get("refine") or a["refine"]
    if rf not in a["refines"]:
        raise ValueError(f"{a['name']} takes the refinements {a['refines']}, not {rf!r}")
    r_in = setup.get("refine_params") or {}
    rparams = {s["name"]: _cast(s, r_in.get(s["name"])) for s in REFINE_SPEC[rf]}
    cells = setup.get("cells") or [CELLS[0]]
    for c in cells:
        s, col = c.split("|")
        if s not in E.SCEN or col not in COLS:
            raise ValueError(f"unknown cell {c!r}")
    first, n = int(setup.get("first", 1)), int(setup.get("n", DEFAULT_N))
    if not (1 <= first <= MAX_FIRST and 1 <= n <= MAX_N):
        raise ValueError(f"scenes {first}..{first + n - 1}: first in 1..{MAX_FIRST}, count in 1..{MAX_N}")
    snr = setup.get("snr")
    snr = None if not snr else [float(snr[0]), float(snr[1])]
    if snr and not snr[0] <= snr[1]:
        raise ValueError("SNR range: low above high")
    rho = setup.get("rho")
    rho = None if rho in (None, "") else float(rho)
    if rho is not None and not 0.0 <= rho < 1.0:
        raise ValueError("coherence ρ in [0, 1)")
    st = dict(alg=alg, params=params, refine=rf, refine_params=rparams,
              cells=[c for c in CELLS if c in cells], first=first, n=n, snr=snr, rho=rho)
    if setup.get("recompute") and is_preset(st):   # kept only where the stored bench would answer instead
        st["recompute"] = True
    return st


def run_id(setup):
    return hashlib.sha1(json.dumps(setup, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- what this process loaded (2026-12-20)
# A stored run is reused only if the code and the weights that made it are the ones loaded now; a run made by others is
# shown as "older code" until it is recomputed. Read once, here, so a server left running never signs its runs with
# files edited after it started.
def _sha(b):
    return hashlib.sha1(b).hexdigest()[:12]


def _file_sha(path):
    """A file's hash; a Python file's without its comments and docstrings, so only a change of code counts."""
    path = Path(path)
    if path.suffix != ".py":
        return _sha(path.read_bytes())
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(n, False) is not None:
            n.body = n.body[1:]
    return _sha(ast.dump(tree).encode())


def _loaded_code():
    """The repo code a run goes through (the bench, its scenes, this engine, every src module loaded), and its config."""
    fs = [ROOT / "deck/eval_150.py", ROOT / "deck/doa_scenes.py", Path(__file__).resolve(), ROOT / "src/config/subspaceNet.yaml",
          Path(LAMBDA_RULE_FILE).resolve()]                                   # Hof's lambda_rule: MFOCUSS's one-source λ
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and (ROOT / "src") in Path(f).resolve().parents:
            fs.append(Path(f).resolve())
    return {f.relative_to(ROOT).as_posix(): _file_sha(f) for f in sorted(set(fs))}


WEIGHT_FILES = {"du": ("du_hof_150MHz_{dom}.json", Path(lp_file(E.LP_ESTIMATOR, "{dom}")).name),   # DU anchors on it
                "mft": tuple(Path(lp_file(k, "{dom}")).name for k in LP_KINDS), "ssn": "music_150MHz_{dom}.pt", "dfm": "doaformermap_150MHz_{dom}.pt",
                "lite": "doaformerlite_150MHz_{dom}.pt",                      # as eval_150.LEARNED loads them
                **{k: PILOT_NETS[a["net"]][2] for k, a in ALGOS.items() if a.get("pilot")}}
weight_files = lambda alg: [f"data/weights/{w.format(dom=d)}" for d in E.LEARNED
                            for w in (WEIGHT_FILES[alg] if isinstance(WEIGHT_FILES[alg], tuple) else (WEIGHT_FILES[alg],))
                            ] if alg in WEIGHT_FILES else []
LOADED_CODE = _loaded_code()
LOADED_WEIGHTS = {f: _file_sha(ROOT / f) for k in WEIGHT_FILES for f in weight_files(k)}
STARTED = time.time()


def code_stamp(alg):
    """The code and the weights behind a computed run of `alg`."""
    return _sha(json.dumps([LOADED_CODE, {f: LOADED_WEIGHTS[f] for f in weight_files(alg)}], sort_keys=True).encode())


def stamp(setup):
    """What a run of this setup is made from: code and weights, or for a preset the stored bench it is read from."""
    if not is_preset(setup):
        return code_stamp(setup["alg"])
    return _sha(json.dumps([LOADED_CODE, bench_sha(bool(ALGOS[setup["alg"]].get("pilot")))], sort_keys=True).encode())


def provenance():
    """For the page: when the stored bench was made, which algorithms' weights are newer than it, and which files
    changed on disk since this server loaded them."""
    changed = []
    for f, h in {**LOADED_CODE, **LOADED_WEIGHTS}.items():
        try:
            same = _file_sha(ROOT / f) == h
        except (OSError, SyntaxError):             # gone, or being written
            same = False
        if not same:
            changed.append(f)
    day = lambda t: time.strftime("%Y-%m-%d", time.localtime(t))
    bench = lambda k: (PILOT_BENCH if ALGOS[k].get("pilot") else TRACES).stat().st_mtime
    newer = {}
    for k in ALGOS:
        ts = [(ROOT / f).stat().st_mtime for f in weight_files(k) if (ROOT / f).exists()]
        if ts and max(ts) > bench(k):
            newer[k] = day(max(ts))
    return dict(started=time.strftime("%Y-%m-%d %H:%M", time.localtime(STARTED)), changed=changed,
                bench={k: day(bench(k)) for k in ALGOS}, newer=newer)


_UNSET = object()           # a parameter a stored run predates (e.g. lambda_model, 2026-12-22): it ran the old behaviour


def is_deployed(setup):
    """True when every parameter and the last stage are the deployed ones (scenes aside); a run that predates a
    parameter ran without it, so it is not the deployed setting."""
    a = ALGOS[setup["alg"]]
    return (setup["refine"] == a["refine"]
            and all(setup["params"].get(s["name"], _UNSET) == (s["default"] if s["apply"] != "net" else None)
                    for s in PARAMS[setup["alg"]])
            and all(setup["refine_params"][s["name"]] == s["default"] for s in REFINE_SPEC[setup["refine"]]))


def is_preset(setup):
    """The deployed setting on the bench's own scenes: read from the stored bench, unless the run asks to recompute."""
    return (not setup.get("recompute") and is_deployed(setup) and setup["snr"] is None and setup["rho"] is None
            and setup["first"] + setup["n"] - 1 <= BENCH_N)


# ---------------------------------------------------------------- applying a setup to the bench's code
_HOF_CACHE = {}


def _hof(alg, params):
    kw = dict(BENCH_HOF_KW.get(alg, {}))
    kw.update({s["name"]: params[s["name"]] for s in PARAMS[alg] if s["apply"] == "hof"})
    key = (alg, json.dumps(kw, sort_keys=True))
    if key not in _HOF_CACHE:
        _HOF_CACHE[key] = HofDOA(E.HOF_PHASOR, E.HOF_AZ, E.FRONT[1], **kw)
    return _HOF_CACHE[key]


@contextmanager
def applied(setup, dom):
    """The bench's code with this setup's parameters, restored afterwards (always inside LOCK)."""
    alg, saved = setup["alg"], []
    try:
        hk = ALGOS[alg]["hof"]
        if hk:
            saved.append(("hof", hk, E.HOF[hk]))
            E.HOF[hk] = _hof(alg, setup["params"])
        specs = PARAMS[alg] + REFINE_SPEC[setup["refine"]]
        vals = {**setup["params"], **setup["refine_params"]}
        for s in specs:
            if s["apply"] == "global":
                saved.append(("global", s["name"], getattr(E, s["name"])))
                setattr(E, s["name"], vals[s["name"]])
        net = ALGOS[alg].get("net")
        if net:
            m = NETS[dom][net]
            for s in PARAMS[alg]:
                v = setup["params"][s["name"]]
                if s["apply"] != "net" or v is None:
                    continue
                if s["name"] == "map_win_deg":
                    saved.append(("attr", m, "map_win", m.map_win))
                    m.map_win = float(np.deg2rad(v))
                else:
                    b = getattr(m, s["name"])
                    saved.append(("buf", b, b.clone()))
                    b.fill_(v)
        yield
    finally:
        for kind, *rest in reversed(saved):
            if kind == "hof":
                E.HOF[rest[0]] = rest[1]
            elif kind == "global":
                setattr(E, rest[0], rest[1])
            elif kind == "attr":
                setattr(rest[0], rest[1], rest[2])
            else:
                rest[0].copy_(rest[1])


_MFT_CACHE = {}


def mft_hof(setup, dom):
    """MFOCUSS tuned's HofDOA for this domain and estimator (eval_150.mfocuss_tuned)."""
    key = (dom, setup["params"]["estimator"])
    if key not in _MFT_CACHE:
        _MFT_CACHE[key] = E.mfocuss_tuned(dom, key[1])
    return _MFT_CACHE[key]


def raw_estimate(setup, x, M, dom):
    """The algorithm's own output on one scene, as eval_150.estimate() computes it (inside applied())."""
    alg, L = setup["alg"], E.LEARNED[dom]
    if alg == "ml":
        return E.ml_doa(x, M)
    if alg == "ml2d":
        return E.ml2d_doa(x, M)
    if alg == "mlap":
        return E.ml_ap_doa(x, M)
    if alg == "music":
        return E.classic_music(x, M)
    if alg == "mfocuss":
        return E.HOF["mfocuss"].mfocuss(x, M)
    if alg == "mft":
        return mft_hof(setup, dom).mfocuss(x, M)
    if alg == "iaa":
        return E.HOF["iaa"].iaa(x, M)
    if alg == "du":
        return L["du"](x, M)
    if alg == "ssn":
        return E.md_(L["mus"], x, M)
    net = NETS[dom][ALGOS[alg]["net"]]
    return E.md_(net, x, M) if setup["params"]["readout"] == "map" else E.md_raw(net, x, M)


def refine(setup, x, raw, M, dom):
    """The last stage, as eval_150.estimate() runs it for the deployed rows."""
    rf, rp = setup["refine"], setup["refine_params"]
    raw = np.atleast_1d(np.asarray(raw, float))
    if rf == "none":
        return raw
    if rf == "ml_refine":
        return E.ml_refine_count(x, raw, M, interior=rp["interior"], monotone=rp["monotone"], drop_edge=rp["drop_edge"])
    if rf == "two_start":
        est = E.two_start(x, raw, E.classic_music(x, M), M)
        return E.drop_cone_edge(est, M) if rp["drop_edge"] else est
    if rf == "deployed":                                      # SubspaceNet: eval_150.ssn_refine, per domain
        return E.ssn_refine(x, raw, E.classic_music(x, M), M, dom)
    if rf == "prior":                                         # DU-MFOCUSS: its refinement keeps all M, then du_deploy
        ref = E.ml_refine_count(x, raw, M, drop_edge=False)
        return E.du_deploy(x, raw, ref, M, w_inc=rp["w_inc"], w_coh=rp["w_coh"])[0]
    raise ValueError(rf)


def estimate(setup, x, M, dom):
    """(raw, final, seconds) for one scene under this setup."""
    t0 = time.perf_counter()
    with applied(setup, dom):
        raw = np.atleast_1d(np.asarray(raw_estimate(setup, x, M, dom), float))
        est = np.atleast_1d(np.asarray(refine(setup, x, raw, M, dom), float))
    return raw, est, time.perf_counter() - t0


# ---------------------------------------------------------------- scenes and scoring
def scenes(cell, first, n, snr=None, rho=None, parts=None):
    """Scenes first..first+n-1 (1-based) of a cell: eval_150.cell_scenes, the bench's only scene source."""
    scen, col = cell.split("|")
    for k, s in enumerate(E.cell_scenes(scen, col, first - 1 + n, parts=parts, rho=rho,
                                        snr_range=None if snr is None else tuple(snr))):
        if k >= first - 1:
            yield k + 1, s


def score(est, gt, x=None, M=None, crb=None):
    est = np.atleast_1d(np.asarray(est, float))
    est = est[np.isfinite(est)]
    e, miss, ng, eall = D.score_scene(est, gt)
    if crb is None and x is not None:
        c = E.crb_scene(x, gt, M)
        crb = float(np.sqrt(np.mean(c ** 2))) if np.all(np.isfinite(c)) else None
    r = lambda v: round(float(v), DECIMALS)
    return dict(est=[r(v) for v in np.sort(est)], gospa=r(D.gospa_sets(est, gt)), matched=[r(v) for v in e],
                miss=int(miss), errs=[r(v) for v in np.clip(np.asarray(eall, float), 0, ERR_CLIP_DEG)],
                n_est=int(len(est)), crb=None if crb is None else r(crb))


# ---------------------------------------------------------------- presets: the stored bench
_TR, _CRB, _PB = None, {}, None
_BENCH_SHA = {}                            # pilot? -> the hash of the stored bench this process reads


def traces():
    global _TR
    if _TR is None:
        _BENCH_SHA[False] = _file_sha(TRACES)
        _TR = dict(np.load(TRACES))
    return _TR


def bench_sha(pilot):
    pilot_bench() if pilot else traces()
    return _BENCH_SHA[pilot]


def pilot_bench():
    """The pilot's bench run (swincaps_pilot_bench.npz), checked once against the bench's traces: the same scenes
    (truth and SNR, scene by scene) in every cell."""
    global _PB
    if _PB is None:
        _BENCH_SHA[True] = _file_sha(PILOT_BENCH)
        pb, tr = dict(np.load(PILOT_BENCH)), traces()
        for cell in CELLS:
            gt, az = pb[f"{cell}|gt"], np.sort(tr[_npz(cell, "az")], axis=1)
            if az.shape[1] < gt.shape[1]:
                az = np.pad(az, ((0, 0), (0, gt.shape[1] - az.shape[1])), constant_values=np.nan)
            assert gt.shape == az.shape and np.allclose(gt, az, equal_nan=True, atol=1e-9), f"pilot bench truth differs: {cell}"
            assert np.allclose(pb[f"{cell}|snr"], tr[_npz(cell, "snr")], atol=1e-9), f"pilot bench SNR differs: {cell}"
        _PB = pb
    return _PB


def stored_est(alg, cell, raw=False):
    """An algorithm's stored per-scene estimates on the bench [n, <=2] (NaN-padded): the bench's traces for the
    deployed rows, the pilot's bench run for the pilot designs. None when no raw row is stored."""
    a = ALGOS[alg]
    row = a["raw"] if raw else a["row"]
    if a.get("pilot"):
        return pilot_bench().get(f"{cell}|est|{row}")
    return traces().get(_npz(cell, f"est__{row}"))


def _npz(cell, key):
    s, c = cell.split("|")
    return f"{s}__{c.replace(chr(0x2192), '-to-')}____{key}" if key.startswith(("az", "snr", "est__")) \
        else f"{s}__{c.replace(chr(0x2192), '-to-')}__{key}"


def cell_crb(cell):
    """Per-scene CRB (RMS over sources) of the bench's 400 scenes of a cell, computed once and cached on disk."""
    if cell in _CRB:
        return _CRB[cell]
    f = OUT / f"crb_{cell.replace('|', '__').replace(chr(0x2192), '-to-')}.npy"
    if f.exists():
        _CRB[cell] = np.load(f)
        return _CRB[cell]
    M = E.SCEN[cell.split("|")[0]][0]
    v = []
    for _, (gt, x, _) in scenes(cell, 1, BENCH_N):
        c = E.crb_scene(x, gt, M)
        v.append(float(np.sqrt(np.mean(c ** 2))) if np.all(np.isfinite(c)) else np.nan)
    _CRB[cell] = np.asarray(v)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(f, _CRB[cell])
    return _CRB[cell]


def preset_records(setup, cell):
    tr = traces()
    gt, snr = tr[_npz(cell, "az")], tr[_npz(cell, "snr")]
    est, raw = stored_est(setup["alg"], cell), stored_est(setup["alg"], cell, raw=True)
    crb = cell_crb(cell)
    recs = []
    for i in range(setup["first"] - 1, setup["first"] - 1 + setup["n"]):
        r = score(est[i], gt[i], crb=None if not np.isfinite(crb[i]) else crb[i])
        r.update(i=i + 1, gt=[round(float(v), DECIMALS) for v in np.sort(gt[i])], snr=round(float(snr[i]), DECIMALS),
                 raw=None if raw is None else [round(float(v), DECIMALS) for v in raw[i][np.isfinite(raw[i])]], t=None)
        recs.append(r)
    return recs


# ---------------------------------------------------------------- jobs
JOBS = {}                                  # id -> Job (this process's runs; finished ones are also on disk)


class Job:
    def __init__(self, setup):
        self.setup, self.id = setup, run_id(setup)
        self.total = len(setup["cells"]) * setup["n"]
        self.done, self.status, self.error, self.stop = 0, "queued", None, False
        self.t0, self.t1, self.records = time.time(), None, {}
        self.stamp, self.made = stamp(setup), time.time()      # load() puts a stored run's own here

    @property
    def stale(self):
        """Made by other code, weights or bench than this process holds (or before runs were stamped)."""
        return self.stamp != stamp(self.setup)

    def state(self):
        el = (self.t1 or time.time()) - self.t0
        eta = el / self.done * (self.total - self.done) if self.done and self.status == "running" else None
        return dict(id=self.id, status=self.status, done=self.done, total=self.total, elapsed_s=round(el, 1),
                    eta_s=None if eta is None else round(eta, 1), error=self.error, stale=self.stale,
                    made=time.strftime("%Y-%m-%d", time.localtime(self.made)))

    @torch.no_grad()        # grad mode is per thread: eval_150 disables it only in the thread that imports it
    def run(self, persist=True):
        """persist=False: keep the records in memory only (parity.py's recomputed presets)."""
        self.status = "running"
        try:
            st = self.setup
            for cell in st["cells"]:
                M = E.SCEN[cell.split("|")[0]][0]
                dom = COLS[cell.split("|")[1]][1]
                recs = self.records.setdefault(cell, [])
                it = scenes(cell, st["first"], st["n"], st["snr"], st["rho"])
                while True:
                    if self.stop:
                        self.status = "stopped"
                        return
                    # runs take turns for a whole scene: started together, they take the sum of their own times,
                    # instead of contending for the GIL between one run's estimator and another's scoring. The
                    # runner's lock is held for the estimator only, so other requests get it between scenes
                    with SCENE:
                        tw = time.time()           # a scene's full time: drawing it, estimating, scoring
                        nxt = next(it, None)
                        if nxt is None:
                            break
                        i, (gt, x, snr_db) = nxt
                        with LOCK:
                            raw, est, dt = estimate(st, x, M, dom)
                        r = score(est, gt, x, M)
                        r.update(i=i, gt=[round(float(v), DECIMALS) for v in np.sort(gt)],
                                 snr=round(float(snr_db), DECIMALS), raw=[round(float(v), DECIMALS) for v in raw],
                                 t=round(dt, 4), wall=round(time.time() - tw, 4))
                    recs.append(r)
                    self.done += 1
            self.status = "done"
            if persist:
                save(self)
        except Exception as ex:                    # reported to the page; the server keeps serving
            self.status, self.error = "error", f"{type(ex).__name__}: {ex}"
        finally:
            self.t1 = time.time()


def save(job):
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{job.id}.json").write_text(json.dumps(dict(setup=job.setup, records=job.records,
                                                         elapsed_s=round((job.t1 or time.time()) - job.t0, 2),
                                                         preset=is_preset(job.setup), stamp=job.stamp, made=job.made),
                                                    ensure_ascii=False),
                                         encoding="utf-8")


def start(setup_in):
    st = normalize(setup_in)
    jid = run_id(st)
    try:
        old = load(jid)                            # in memory, or stored on disk
    except KeyError:
        old = None
    if old and old.status in ("queued", "running", "done") and not old.stale:
        return old.state()                         # a stale run is made again, under the same id
    j = Job(st)
    JOBS[jid] = j
    if is_preset(st):
        with LOCK:                                 # the CRB of a cell may need its scenes once
            j.records = {c: preset_records(st, c) for c in st["cells"]}
        j.done, j.status, j.t1 = j.total, "done", time.time()
        save(j)
        return j.state()
    threading.Thread(target=j.run, daemon=True).start()
    return j.state()


def load(jid):
    if jid in JOBS:
        return JOBS[jid]
    f = RUNS / f"{jid}.json"
    if not f.exists():
        raise KeyError(f"no run {jid}")
    d = json.loads(f.read_text(encoding="utf-8"))
    j = Job(d["setup"])
    j.records, j.done, j.status = d["records"], j.total, "done"
    j.t1 = j.t0 + d.get("elapsed_s", 0)
    j.stamp, j.made = d.get("stamp"), d.get("made") or f.stat().st_mtime
    JOBS[jid] = j
    return j


# ---------------------------------------------------------------- statistics
def clean(o):
    """JSON-safe: numpy scalars to Python, a non-finite float to the string 'inf' / '-inf' / 'nan' (JSON has none)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        o = float(o)
        return o if np.isfinite(o) else ("inf" if o > 0 else "-inf" if o < 0 else "nan")
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def rms(v, axis=-1):
    return np.sqrt(np.mean(np.square(v), axis=axis))


def boot_idx(n, seed=BOOT_SEED):
    return np.random.default_rng(seed).integers(0, n, (BOOT, n))


def cell_summary(recs, M):
    g = np.array([r["gospa"] for r in recs], float)
    lo, hi = np.percentile(rms(g[boot_idx(len(g))]), BOOT_CI)
    matched = np.concatenate([np.asarray(r["matched"], float) for r in recs]) if recs else np.zeros(0)
    allerr = np.concatenate([np.asarray(r["errs"], float) for r in recs])
    miss = sum(r["miss"] for r in recs)
    crb = np.array([r["crb"] for r in recs if r["crb"] is not None], float)
    t = [r["t"] for r in recs if r.get("t") is not None]
    rd = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 3)
    return dict(n=len(recs), gospa=rd(rms(g)), gospa_lo=rd(lo), gospa_hi=rd(hi),
                rms=rd(rms(matched)) if len(matched) else None, md_pct=rd(100 * miss / (len(recs) * M)),
                rms_all=rd(rms(allerr)), crlb=rd(rms(crb)) if len(crb) else None,
                crlb_gospa=rd(rms(crb) * np.sqrt(M)) if len(crb) else None,
                count_ok_pct=rd(100 * np.mean([r["n_est"] == M for r in recs])),
                s_per_scene=rd(np.mean(t)) if t else None)


def result(jid):
    j = load(jid)
    out = dict(setup=j.setup, state=j.state(), deployed=is_deployed(j.setup), preset=is_preset(j.setup),
               cells={}, records=j.records)
    for cell, recs in j.records.items():
        if recs:
            out["cells"][cell] = cell_summary(recs, E.SCEN[cell.split("|")[0]][0])
    return out


def shared_scenes(ra, rb):
    """The scenes two runs of one cell share, in a's order: the same index, truth and SNR. A run on the bench's first
    n scenes pairs with the whole bench."""
    kb = {r["i"]: r for r in rb}
    return [(a, kb[a["i"]]) for a in ra if a["i"] in kb and kb[a["i"]]["gt"] == a["gt"] and kb[a["i"]]["snr"] == a["snr"]]


def compare(a, b):
    """Run a against run b, per shared cell on the scenes they share: RMS GOSPA difference a - b with a paired 95 % CI."""
    A, B = load(a), load(b)
    out = {}
    if (A.setup["snr"], A.setup["rho"]) != (B.setup["snr"], B.setup["rho"]):
        return out                                 # an SNR range or a ρ draws other scenes: nothing to pair
    for cell in A.records:
        P = shared_scenes(A.records[cell], B.records.get(cell, []))
        if not P:
            continue
        ga = np.array([p[0]["gospa"] for p in P], float)
        gb = np.array([p[1]["gospa"] for p in P], float)
        idx = boot_idx(len(ga))
        d = rms(ga[idx]) - rms(gb[idx])
        lo, hi = np.percentile(d, BOOT_CI)
        out[cell] = dict(diff=round(float(rms(ga) - rms(gb)), 3), lo=round(float(lo), 3), hi=round(float(hi), 3),
                         verdict="beats" if hi < 0 else "trails" if lo > 0 else "ties", n=len(P))
    return out


# ---------------------------------------------------------------- candidates: the deployed algorithms on the bench
_CAND = None


def _won_lost(G, ks):
    """Cells won and lost by each of ks against every other of ks, by the bench's paired bootstrap per cell."""
    won, lost = dict.fromkeys(ks, 0), dict.fromkeys(ks, 0)
    for cell in CELLS:
        idx = boot_idx(BENCH_N)
        r = {k: rms(G[cell, k][idx]) for k in ks}
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                lo, hi = np.percentile(r[a] - r[b], BOOT_CI)
                if hi < 0:
                    won[a] += 1; lost[b] += 1
                elif lo > 0:
                    won[b] += 1; lost[a] += 1
    return won, lost


def candidates():
    """Each algorithm's deployed row on the full bench (400 scenes per cell): pair and one-source mean GOSPA with a
    bootstrap 95 % CI, and cells won / lost by the bench's paired bootstrap two ways: won / lost among the bench's
    deployed rows only (pilot designs: None), and won_all / lost_all among all of them, the pilot designs included."""
    global _CAND
    if _CAND is not None:
        return _CAND
    cache = OUT / "candidates.json"                # 60,000 scored scenes: kept until the bench or the pilot changes
    stamp = [TRACES.stat().st_mtime, PILOT_BENCH.stat().st_mtime]
    if cache.exists():
        c = json.loads(cache.read_text(encoding="utf-8"))
        if c.get("stamp") == stamp and set(c["algs"]) == set(ALGOS):
            _CAND = c["algs"]
            return _CAND
    tr = traces()
    G = {}
    for cell in CELLS:
        gt = tr[_npz(cell, "az")]
        for k in ALGOS:
            e = stored_est(k, cell)
            G[cell, k] = np.array([D.gospa_sets(v[np.isfinite(v)], t[np.isfinite(t)]) for v, t in zip(e, gt)])
    pairs = [c for c in CELLS if not c.startswith("single|")]
    singles = [c for c in CELLS if c.startswith("single|")]
    won, lost = _won_lost(G, BENCH_ALGS)
    won_all, lost_all = _won_lost(G, list(ALGOS))
    out = {}
    for k, a in ALGOS.items():
        def mean_ci(cells):
            v = np.mean([rms(G[c, k]) for c in cells])
            bs = np.mean([rms(G[c, k][boot_idx(BENCH_N, BOOT_SEED + 1 + j)]) for j, c in enumerate(cells)], axis=0)
            lo, hi = np.percentile(bs, BOOT_CI)
            return round(float(v), 3), round(float(lo), 3), round(float(hi), 3)
        out[k] = dict(pair=mean_ci(pairs), single=mean_ci(singles), won=won.get(k), lost=lost.get(k),
                      won_all=won_all[k], lost_all=lost_all[k], cells={c: round(float(rms(G[c, k])), 3) for c in CELLS})
    _CAND = out
    OUT.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(dict(stamp=stamp, algs=out), ensure_ascii=False), encoding="utf-8")
    return out


# ---------------------------------------------------------------- the registry the page reads
def registry():
    timing = json.loads(TIMING.read_text(encoding="utf-8")) if TIMING.exists() else {}
    return dict(
        algorithms={k: dict(name=a["name"], kind=a["kind"], color=a["color"], marker=a["marker"], why=a["why"],
                            chosen=bool(a.get("chosen")), refines=a["refines"], refine=a["refine"], row=a["row"],
                            pilot=bool(a.get("pilot")),
                            params=PARAMS[k], s_per_scene=timing.get(k)) for k, a in ALGOS.items()},
        refines={k: dict(label=v[0], help=v[1], params=REFINE_SPEC[k]) for k, v in REFINES.items()},
        scenarios={s: dict(M=v[0], gap=v[1], rho=v[2], imbalance=v[3]) for s, v in E.SCEN.items()},
        columns=[dict(name=c[0], dom=c[1], datasim=c[2]) for c in E.COLUMNS], cells=CELLS,
        scene=dict(snr_db=list(D.SNR_DB_RANGE), T=E.T, N=int(E.HOF_PHASOR.shape[0]), cone_deg=E.FRONT[1],
                   gen_s=timing.get("scene_gen"),        # seconds to draw one scene (parity.py), pair / single
                   rho_partial=D.RHO_PARTIAL, power_imbalance=list(D.POWER_IMBALANCE), sep_max_deg=D.SEP_MAX_DEG,
                   datasim_nrefl=list(D.DATASIM_NREFL), datasim_spread_deg=D.DATASIM_SPREAD_DEG,
                   datasim_power_budget=D.DATASIM_POWER_BUDGET, phase_noise_deg=D.PHASE_NOISE_DEG,
                   gospa_c_deg=D.GOSPA_C_DEG, gospa_p=D.GOSPA_P, bench_n=BENCH_N, carrier_mhz=E.CARRIER),
        chosen=CHOSEN, provenance=provenance(), defaults=dict(n=DEFAULT_N, max_n=MAX_N, snr_bin_db=SNR_BIN_DB, sep_bin_deg=SEP_BIN_DEG),
        candidates=candidates())
