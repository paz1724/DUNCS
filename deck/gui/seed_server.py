"""Seed runner for the DoA Verification Bench: rerun ONE evaluation realization and show its spectra.

The bench's tables and per-seed traces come from deck/eval_150.py. This reruns a chosen seed through
that SAME code -- eval_150.cell_scenes() rebuilds the scene, eval_150.estimate() runs every method --
and returns each method's power-vs-angle spectrum beside its estimate and error. A number in the
bench can then be traced to the spectrum it was read from, and checked against the stored trace.

    python deck/gui/seed_server.py            serve the bench and /api/seed on http://localhost:8790
                                              (on the GPU; it restarts itself if a GPU reset kills it)
                                              also /api/refine (one seed's ML refinements) and /api/ingredients
                                              (what makes a seed hard: one ingredient redrawn many times)
    python deck/gui/seed_server.py --verify   rerun seeds headless and compare with the stored traces
"""
import os, sys, json, time, argparse, subprocess, threading, socket
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TRACES = ROOT / "data/simulations/results/eval_150_traces.npz"
VERIFY_OUT = ROOT / "data/simulations/results/seed_verify.json"
LOCK_DIR = ROOT / "data/simulations"   # one runner lock per port; a fixed place, whatever TEMP says
PORT = 8790                       # this GUI's own port (2026-12-09): 8765 is the Hof Classifiers GUI's, 8766 Hof DTOA's
SERVING = "seed runner on"        # a child prints this once it serves; the supervisor watches for it
DISPLAY_GRID_DEG = np.round(np.arange(-90.0, 90.0 + 1e-9, 0.1), 1)   # one x axis for every spectrum
DB_FLOOR = -40.0                  # spectra are clipped here [dB re. the spectrum's maximum]
MATCH_TOL_DEG = 2e-3              # rerun vs stored error [deg]: float noise between runs passes, a pick that moved
                                  # one grid step (>= 0.0625 deg) does not
ERR_CLIP_DEG = 90.0               # errors are stored clipped here, as eval_150 stores them (np.clip(errs_all, 0, 90))
READOUT_DECIMALS = 9              # estimates, errors, truth and SNR go out to 1e-9: the page rounds them ONCE, for
                                  # display (at 4 decimals here and 3 there, equal values printed differently)
VERIFY_SEEDS = 20                 # seeds per cell in --verify: the first ones, where replay is cheapest
RESID_FLOOR = 1e-12               # relative floor on the joint-ML residual power (a noiseless pair is 0)
FALLBACK_STEPS = 0.5              # an estimate further than this many grid steps from a local maximum gets a note:
                                  # the page promises |est - peak| = 0 for a spectral readout, unless a note says why
FALLBACK_NOTE = ("an estimate is not on a local maximum: the picker's fallback when the spectrum "
                 "has fewer separated peaks than sources")
SHORT_NOTE = ("returned {n} of {M} angles: its spectrum has fewer separated peaks than sources, "
              "so the missing source is a miss, not a fabricated estimate")
OUTSIDE_NOTE = ("returned {n} of {M} angles: its strongest value sits at {a:.1f}°, outside the ±{c:.0f}° cone "
                "the peaks are read in, so the missing source is a miss")
EDGE_SKIP_NOTE = ("returned no angle: Hof skips this scene (sAlg.bSkipifEdgeML, Determine_skip_DOA): the beamscan's "
                  "maximum sits on the dictionary's end atom, {a:.1f}°, so no DF runs and {miss}")   # GUI check round 22

FILTERED_NOTE = ("returned {n} of {M} angles: its spectrum holds {k} peaks at least {d:g}° apart in the cone, "
                 "and the readout's weak-peak filter dropped the weaker")
EDGE_DROP_NOTE = ("returned {n} of {M} angles: the ML refinement left {k} on the ±{c:g}° cone edge, where the "
                  "criterion still rises past the cone, so the refinement finds no peak for it inside the cone; "
                  "dropped as a miss")
ADDED_PEAK = None                  # an angle the projection added has no start: its Nearest peak shows "—"
ML2D_NOTE = ("ML-2D takes the best-fitting pair that is a 2-D peak of the fit; the curve profiles the best fit of "
             "any pair over {sep:g}° apart, so a peak of it beside an estimate need not belong to a 2-D peak")   # J7 row 7
AP_NOTE = ("alternating projection stopped off the joint optimum this profile peaks at: it ends "
           "where no single angle can improve, or after its sweep limit")
REFINE_NOTE = ("{base}'s estimate{s} moved to the ML (beamscan) maximum within ±{deg:g}° ({k} of {n}); "
               "the curve is that beamscan")
REFINE_EDGE_NOTE = ("{k} stopped at the window's edge: the beamscan still rises beyond ±{deg:g}°, so its "
                    "peak lies outside the window")
REFINE_EDGE_STEPS = 2             # a move within this many refine-grid steps of refine_deg ends at the window's edge
MOVE_TOL_DEG = 1e-9               # ml_refine's deg->rad->deg round trip leaves ~1e-14 deg on an estimate it kept
REFINE_KEPT_NOTE = ("refine_deg = {deg:g}°, but {base}'s estimates were kept: another estimate lies within "
                    "{sep:g}°, where one beamscan lobe holds both")
REFINE_OFF_NOTE = "refine_deg = 0: the same as {base}"
COUNT_REFINE_NOTE = ("ML-refined from {base}'s {k} peak{s} (joint ML by alternating projection: each angle climbs its "
                     "own lobe in turn, and can end far from its seed{added}); the curve is the spectrum those peaks "
                     "came from, so |est − peak| is how far the refinement moved")
COUNT_REFINE_NONE_NOTE = ("ML-refined from no start: {base} returned no angle, so the projection added {all_m} (joint ML "
                          "by alternating projection); no estimate has a start, so Nearest peak and |est − peak| "
                          "show —")                     # GUI check round 22, row 12
LITE_NOTE = ("MAP of the network's own estimate (the prior) and the ML likelihood; the curve is that likelihood, "
             "so |est − peak| is how far the prior holds the estimate off the likelihood's peak, not a move")
SSN_TWO_NOTE = ("two starts: the ML refinement climbed from the network's angles and from MUSIC's, and {kept} climb was "
                "kept (it leaves less of the snapshot power unexplained)")   # eval_150.two_start, 2026-12-07
SSN_OWN_NOTE = ("the DataSim-trained net's own angles: on dev scenes the ML refine never beat them, "
                "so this net's row is not refined")   # eval_150.SSN_REFINE_DOMS, deck/ssn_domain_check.py
PRIOR_TAIL = ("|rho| {f} at the refined angles, w = {w} deg²{echo}; cost w·N·T·ln tr[P⊥R] + move² over the pairs within "
              "±{win}° of DU's angles, DU's own pair and its ML refinement")
ECHO_ON = " (echo gap {g} > {t:g}: w × {k:.3g}, a stronger prior on DU's angles)"    # eval_150.du_deploy, 2026-11-24
ECHO_OFF = " (echo gap {g} ≤ {t:g})"
ECHO_DECIMALS = 1                 # the echo gap prints to this many decimals, more if it would then read as the threshold
PRIOR_OWN_NOTE = ("its own output: the prior search kept DU's angles (the ML refinement would move an angle {rmv}° "
                  "for a fit gain of {rg}; " + PRIOR_TAIL + ")")
PRIOR_NEAR_NOTE = ("near: the prior search moved an angle {mv}° from DU's own, for a fit gain of {g} (the ML refinement: "
                   "{rmv}°, gain {rg}; " + PRIOR_TAIL + ")")
PRIOR_SAME_NOTE = ("its own output: the ML refinement leaves DU's angles where they are, and no pair within ±{win}° "
                   "costs less (" + PRIOR_TAIL + ")")
PRIOR_REFINED_NOTE = "refined: the prior search picked the ML refinement, fit gain {g} for its {mv}° move (" + PRIOR_TAIL + ")"
GATE_ONE_SOURCE_NOTE = "refined: one source always refines"
GATE_SHORT_NOTE = "refined: DU returned {k} of {M} angles, and the prior search needs a full set"
GATE_DECIMALS = 2                 # moves and |rho| print to this many decimals
SIG_DIGITS = 3                    # fit gains and w (1 ... 2371 deg^2) print to at least this many significant digits


def sig_txt(v):
    """v to at least SIG_DIGITS significant digits in plain decimals, no exponent: 2371, 615, 27.8, 1.60, 0.00123."""
    if v == 0 or not np.isfinite(v):
        return f"{v:.{GATE_DECIMALS}f}"
    return f"{v:.{max(0, SIG_DIGITS - 1 - int(np.floor(np.log10(abs(v)))))}f}"


def gap_txt(g):
    """The echo gap to ECHO_DECIMALS, or to more where it would round to the threshold: 5.63 > 5.6, not 5.6 > 5.6."""
    d = ECHO_DECIMALS
    while round(g, d) == E.DU_ECHO_GAP and g != E.DU_ECHO_GAP:
        d += 1
    return f"{g:.{d}f}"


def prior_note(tmpl, ev):
    """A note on DU's deployed row from eval_150.du_deploy's evidence."""
    echo = ("" if "echo_gap" not in ev or not getattr(E, "DU_ECHO_RULE", True) else       # the rule is off since 11-30
            (ECHO_ON if ev["echo"] else ECHO_OFF).format(g=gap_txt(ev["echo_gap"]), t=E.DU_ECHO_GAP, k=E.DU_ECHO_W))
    return tmpl.format(mv=f"{ev['move']:.{GATE_DECIMALS}f}", g=sig_txt(ev["gain"]),
                       rmv=f"{ev['refined_move']:.{GATE_DECIMALS}f}", rg=sig_txt(ev["refined_gain"]),
                       f=f"{ev['coh_refined']:.{GATE_DECIMALS}f}", w=sig_txt(ev["w"]), win=f"{ev['win']:g}", echo=echo)
BELOW_FLOOR_NOTE = ("{k} of its nearest peaks lie{s} below the chart's {floor:g} dB floor (a weak atom of a sparse "
                    "spectrum, still read out), so the chart does not draw {it}")
GPU_LOST_EXIT = 75                # a serving child lost the GPU: the supervisor restarts it
GPU_WAIT_EXIT = 76                # a child found no usable GPU at startup: retried up to GPU_WAIT_TRIES times
GPU_WAIT_TRIES = 6                # with RESTART_DELAY_S, about a minute for the driver to come back
RESTART_DELAY_S = 5.0             # lets the driver finish recovering from a GPU reset before the next child
REQUEST_TIMEOUT_S = 10.0          # a connection that sends no request in this long is dropped, with its thread.
                                  # Until 2026-11-21 the runner served one CONNECTION at a time, and a browser's idle
                                  # preconnect socket held it forever: every later request queued behind it.
                                  # Connections now get a thread each; reruns still run one at a time (RUN_LOCK).
GPU_LOST_NOTE = ("this runner's GPU context died (e.g. a Windows GPU reset), so it is restarting itself: "
                 "press Run seed again in about 15 s")
CPU_NOTE = ("on CPU, float32 flips SubspaceNet spectrum near-ties by one grid step vs the GPU-made "
            "traces on ~1% of seeds")

ap = argparse.ArgumentParser()
ap.add_argument("--verify", action="store_true")
ap.add_argument("--seeds", type=int, default=VERIFY_SEEDS)
ap.add_argument("--cells", default="all", help="'all' or comma list of scen|col, col as in the bench")
ap.add_argument("--port", type=int, default=PORT)
ap.add_argument("--traces", default=str(TRACES), help="the run --verify compares against")
ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
ap.add_argument("--need-gpu", action="store_true", help=argparse.SUPPRESS)
ARGS = ap.parse_args()


def runner_lock(port):
    """Take this port's runner lock for the rest of the process, or False when another runner holds it.
    The port alone cannot tell: it is free while a runner restarts its child. The OS drops the lock
    when the process ends, however it ends."""
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK_DIR / f".seed_runner_{port}.lock", os.O_RDWR | os.O_CREAT)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return False
    return True                   # fd stays open, so the lock is held


def run_child(cmd):
    """Run one serving child and relay its output. Returns its exit code and whether it got to serve."""
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env=dict(os.environ, PYTHONIOENCODING="utf-8"), encoding="utf-8", errors="replace")
    served = False
    for line in p.stdout:
        print(line, end="", flush=True)
        served = served or line.startswith(SERVING)
    return p.wait(), served


if __name__ == "__main__" and not (ARGS.verify or ARGS.child):
    # Serve from a child process, before any model loads here. CUDA cannot recover in-process after a
    # GPU reset, and a CPU fallback would not reproduce the stored GPU run (float32 flips SubspaceNet
    # near-ties by one grid step), so a child that lost the GPU is replaced by a fresh one -- on the GPU.
    # Every child must find the GPU unless CUDA_VISIBLE_DEVICES=-1 asks for CPU.
    # The child reads its stdin pipe to notice when this supervisor is gone.
    sys.stdout.reconfigure(errors="backslashreplace")   # a relayed line the console can't encode must not kill it
    if not runner_lock(ARGS.port):                                  # before a 2nd runner loads any model
        sys.exit(f"[seed-runner] another seed runner already serves port {ARGS.port}")
    try:
        socket.create_server(("127.0.0.1", ARGS.port)).close()
    except OSError as ex:
        sys.exit(f"[seed-runner] port {ARGS.port} is busy: {ex}")
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--child", "--port", str(ARGS.port)]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        cmd.append("--need-gpu")
    recovering, waits = False, 0
    while True:
        rc, served = run_child(cmd)
        if served:                                                  # a start that worked ends any recovery
            recovering, waits = False, 0
        if rc == GPU_LOST_EXIT:                                     # it served, then lost the GPU
            recovering, why = True, "the GPU context died"
        elif rc == GPU_WAIT_EXIT or (recovering and rc != 0):       # e.g. a transient OOM while it recovers
            waits += 1
            why = "no usable GPU" if rc == GPU_WAIT_EXIT else "the runner failed to start after a GPU reset"
            if waits > GPU_WAIT_TRIES:
                hint = (" The stored traces were made on the GPU. CUDA_VISIBLE_DEVICES=-1 serves on CPU "
                        f"anyway: {CPU_NOTE}." if rc == GPU_WAIT_EXIT else "")
                print(f"[seed-runner] {why}, {GPU_WAIT_TRIES} retries in a row; giving up.{hint}", flush=True)
                break
        else:
            break                 # a stop, or a failed first start: a code error shows at once, unretried
        print(f"[seed-runner] {why}; restarting the runner in {RESTART_DELAY_S:g} s", flush=True)
        time.sleep(RESTART_DELAY_S)
    sys.exit(rc)


def gpu_usable():
    """True when a CUDA op runs here. After a GPU reset (Windows TDR) or another sticky error every CUDA
    call fails until the process ends; a recoverable error (e.g. OOM) leaves it usable."""
    try:
        torch.zeros(1, device="cuda").cpu()
        return True
    except Exception:
        return False


def gpu_lost():
    """True when this process used CUDA and no longer can."""
    return torch.cuda.is_initialized() and not gpu_usable()


sys.argv = [sys.argv[0]]          # eval_150 reads its own argv (N, --tag) at import
sys.path.insert(0, str(ROOT))
try:
    import deck.eval_150 as E     # builds every model and loads every checkpoint, strictly
except Exception:
    if not (ARGS.need_gpu and not gpu_usable()):
        raise
    import traceback; traceback.print_exc()
    sys.exit(GPU_WAIT_EXIT)       # the GPU is still recovering: the supervisor tries again
if ARGS.need_gpu and E.device.type != "cuda":
    print("[seed-runner] no usable GPU", flush=True)
    sys.exit(GPU_WAIT_EXIT)
from deck.doa_scenes import score_scene, gospa_sets, SNR_REF_ELEMENT, UNMATCHED_ERR_DEG, detection_threshold
import deck.doa_scenes as D
from statistics import NormalDist
from src.methods_pack.hof_doa import matlab_findpeaks, bf_spectrum

COLS = {c[0].replace("→", "-to-"): c for c in E.COLUMNS}      # bench name -> eval column
PEAK_SEP_DEG = E.HOF["music"].min_dist   # Hof's MinPeakDistance: the separation the readouts demand


def _np(t):
    return t.detach().cpu().numpy()


# ---- Spectra that only exist for display ----
# The joint ML searches have no 1-D spectrum. Each is shown as its own criterion profiled over one
# angle, so its peaks sit exactly where its estimates are.
def joint_profile(x, B, grid):
    """Joint ML for a pair as a 1-D curve: 1 / (smallest residual power over the PARTNER angle).

    Joint ML maximizes the captured power F(th, ph) = tr[P_A R_hat], i.e. minimizes the residual
    tr(R_hat) - F. Profiled over one angle, the CAPTURED power is nearly flat (whatever th is, the
    partner can sit on the dominant lobe), so the curve is drawn as the inverse residual instead:
    same maximizer, but with contrast. It peaks at both angles of the best pair. ML-2D searches the
    criterion on Hof's ML grid and ML-AP climbs it there, both with partners at least Hof's peak spacing
    away (eval_150.apart), so their estimates sit on this profile's peaks unless AP stopped short of the
    joint optimum.
    """
    F = E.ml2d_criterion(x, B)
    i, j = np.indices(F.shape)
    best = np.where(E.apart(grid[i], grid[j]), F, -np.inf).max(axis=1)
    total = float(np.real(np.trace(x @ x.conj().T)) / x.shape[1])
    return grid, 1.0 / np.maximum(total - best, RESID_FLOOR * total)


def ssn_start(x, M, est, dom):
    """The row SubspaceNet's deployed climb started from (eval_150.two_start): its network's own angles, or MUSIC's
    where that climb leaves less of the snapshot power unexplained. A tie is the network's, as in two_start. A net
    outside eval_150.SSN_REFINE_DOMS does not climb: its row is its own angles."""
    raw = "SubspaceNet-MUSIC (raw)"
    if dom not in E.SSN_REFINE_DOMS:
        return raw
    a = E.ml_refine_count(x, np.atleast_1d(np.asarray(est[raw], float)), M, drop_edge=False)
    two = E.two_start(x, est[raw], est["MUSIC (Hof raw)"], M)
    return raw if np.array_equal(np.sort(np.atleast_1d(two)), np.sort(np.atleast_1d(a))) else "MUSIC (Hof raw)"


def spectra(x, M, dom, est, refine_deg, ssn_from):
    """Each method's readout spectrum as (grid_deg, linear power), or None for a gridless method.

    Read AFTER eval_150.estimate() ran on this scene: every method keeps the spectrum it picked its
    angles from, so what is plotted is what was used, not a recomputation. The Hof ports keep theirs
    in dB; SubspaceNet's MUSIC keeps 1/||E_n^H a||, squared here to the power 1/||E_n^H a||^2.
    A "+ ML refine" row reads its moved estimates off the beamscan, so that is its curve; at
    refine_deg = 0 it is its base method, curve included.
    """
    L = E.LEARNED[dom]
    hof = lambda h: (h.last_grid, 10 ** (h.last_spectrum / 10))
    ml = hof(E.HOF["ml"])
    out = {"ML (beamscan)": ml,
           "ML-2D (joint)": ml if M == 1 else joint_profile(x, E.A, E.MG),
           "ML-AP (alt. proj.)": ml if M == 1 else joint_profile(x, E.A, E.MG),
           "MUSIC (Hof raw)": hof(E.HOF["music"]),
           "MFOCUSS (Hof raw)": hof(E.HOF["mfocuss"]),
           "IAA (Hof raw)": hof(E.HOF["iaa"]),
           "SubspaceNet-MUSIC (raw)": (np.rad2deg(_np(L["mus"].diff_method.angels)).ravel(),
                                       _np(L["mus"].diff_method.music_spectrum).reshape(-1) ** 2),
           "DoAFormer (raw)": None,
           # DoAFormer-Lite reads its angles off the ML likelihood (with its own estimate as the prior),
           # so its curve is that likelihood: the beamscan for one source, the joint-ML profile for a pair.
           # DoAFormer does the same since 2026-12-07 (the Lite class at DoAFormer's size).
           "DoAFormer-Lite": ml if M == 1 else joint_profile(x, E.A, E.MG),      # Hof's ML grid, as ML-2D (was 1 deg)
           "MFOCUSS tuned (raw)": hof(L["mft"]),
           "DU-MFOCUSS (raw)": hof(L["du"])}
    out["DoAFormer"] = out["DoAFormer-Lite"]
    # A count-refined row draws its own method's spectrum (MFOCUSS's sparse atoms, MUSIC's pseudo-spectrum):
    # the peaks ml_refine_count started from. Its markers are the refined estimates, off those peaks by
    # what the refinement moved. (Drawing the ML criterion it climbed made MFOCUSS look like a beamscan.)
    for row, base in E.COUNT_REFINED.items():
        out[row] = out[base]
    out["SubspaceNet-MUSIC"] = out[ssn_from]                    # the spectrum the kept climb started from
    took_du = np.array_equal(est["DU-MFOCUSS-guarded"], est[E.DU_REFINED_KEY])   # the guard picks refined rows
    out["DU-MFOCUSS-guarded"] = out["DU-MFOCUSS"] if took_du else out[E.DU_GUARD_FALLBACK]
    for row, base in E.REFINED.items():
        out[row] = ml if refine_deg else out[base]
    return out, took_du


def nearest_peaks(grid, p, est):
    """For each estimate, the nearest local maximum of the spectrum inside the source cone (on the
    spectrum's OWN grid, cone edges included) and its level in dB re. the cone's maximum.

    This asks whether an estimate sits ON a peak of the plotted curve. It deliberately does not
    re-rank peaks: every picker here has its own rule (greedy suppression, minimum separation,
    fallbacks), and the level says whether the peak it landed on is the main one or a minor one.
    """
    o = np.argsort(grid)
    g, q = grid[o], np.asarray(p, float)[o]
    inside = np.abs(g) <= E.FRONT[1]
    g, q = g[inside], q[inside]
    pad = np.concatenate([[-np.inf], q, [-np.inf]])
    pk = np.where((pad[1:-1] >= pad[:-2]) & (pad[1:-1] >= pad[2:]))[0]
    if np.any(q[pk] > q.min()):               # a sparse spectrum's pruned atoms are one flat floor, not peaks
        pk = pk[q[pk] > q.min()]
    ref = q.max()
    out = []
    for v in est:
        k = pk[np.argmin(np.abs(g[pk] - v))]
        out.append((float(g[k]), float(10 * np.log10(max(q[k], 1e-300) / ref)) if ref > 0 else 0.0))
    return out


def to_display_db(grid, p):
    """Interpolate onto DISPLAY_GRID_DEG, in dB re. the spectrum's largest value anywhere.

    Not re. the in-cone maximum: when a sparse method's surviving atom lies outside the cone, the
    in-cone part is all floor, and normalizing to it would draw a flat 0 dB line across the cone.
    """
    o = np.argsort(grid)
    r = np.interp(DISPLAY_GRID_DEG, grid[o], np.asarray(p, float)[o], left=np.nan, right=np.nan)
    ref = np.nanmax(r)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10 * np.log10(np.clip(r / ref, 10 ** (DB_FLOOR / 10), None))
    return [None if not np.isfinite(v) else round(float(v), 2) for v in db]


def refine_origins(x, seeds, e, M):
    """For each estimate in e: the index of the sorted start it came from in the count-aware ML refinement, or None
    for an angle the projection added; plus the full refinement's dropped angles as (start index or None, angle).
    None for all if e is not that refinement's output (e.g. DU's own or near pick): the caller falls back."""
    b = np.sort(np.atleast_1d(seeds).astype(float))[:M]
    th = E.ml_refine_count(x, b, M, drop_edge=False, order=True)       # th[k] came from b[k]; the rest were added
    idx = [int(np.argmin(np.abs(th - v))) if len(th) else -1 for v in e]
    if len(th) == 0 or any(abs(th[k] - v) > MOVE_TOL_DEG for k, v in zip(idx, e)):
        return None, []
    kept = set(idx)
    dropped = [(k if k < len(b) else None, float(th[k])) for k in range(len(th)) if k not in kept]
    return [k if k < len(b) else None for k in idx], dropped


def start_move(x, seeds, M):
    """The largest move in the count-aware ML refinement of M starts, each angle against the start it came from
    (ml_ap_doa's order, every angle kept); None with fewer than M starts. du_deploy's evidence sorts both sets."""
    b = np.sort(np.atleast_1d(seeds).astype(float))[:M]
    if M < 2 or len(b) < M:
        return None
    th = E.ml_refine_count(x, b, M, drop_edge=False, order=True)
    return float(np.max(np.abs(th[:len(b)] - b)))


def all_of(M):
    """'it', 'both' or 'all M': every one of M sources, in words."""
    return "it" if M == 1 else "both" if M == 2 else f"all {M}"


def hof_skip_atom(x):
    """The end atom's angle when Hof's Determine_skip_DOA (bSkipifEdgeML) skips this scene, else None: the beamscan
    maximum on the dictionary's first or last atom, as HofDOA._skip_edge_ml decides (without its side effects)."""
    h = E.HOF["mfocuss"]
    if not h.skip_if_edge_ml:
        return None
    i = int(np.argmax(bf_spectrum(x, h.Af)))
    return float(h.az[i]) if i in (0, len(h.az) - 1) else None


def short_note(g, p, n, M):
    """Why a method returned n < M angles, read off the spectrum it picked them from (g, p linear)."""
    if g is None:
        return SHORT_NOTE.format(n=n, M=M)
    o = np.argsort(g)
    g, p = np.asarray(g, float)[o], np.asarray(p, float)[o]
    top = g[np.argmax(p)]
    if abs(top) > E.FRONT[1]:
        return OUTSIDE_NOTE.format(n=n, M=M, a=top, c=E.FRONT[1])
    inside = np.abs(g) <= E.FRONT[1]
    pk, _ = matlab_findpeaks(10 * np.log10(np.maximum(p[inside], 1e-300)), g[inside], M, PEAK_SEP_DEG)
    if len(pk) > n:
        return FILTERED_NOTE.format(n=n, M=M, k=len(pk), d=PEAK_SEP_DEG)
    return SHORT_NOTE.format(n=n, M=M)


@torch.no_grad()        # grad mode is PER THREAD: eval_150 disables it only in the thread importing it,
def analyse(gt, x, snr_db, dom, refine_deg=E.REFINE_DEG):      # and a server may answer from another one
    """Run every method on one scene, exactly as the evaluation does, plus its spectrum and peaks.
    refine_deg is the window of the "+ ML refine" rows; the evaluation stores them at E.REFINE_DEG."""
    M = len(gt)
    est = E.estimate(x, M, dom, refine_deg)
    ssn_from = ssn_start(x, M, est, dom)
    spec, took_du = spectra(x, M, dom, est, refine_deg, ssn_from)
    skip_at = hof_skip_atom(x)
    skip_rows = {"ML (beamscan)", *E.COUNT_REFINED.values()}
    methods = {}
    for m in E.METHODS:
        e = np.sort(np.atleast_1d(est[m]).astype(float))     # sorted, like the per-truth errors beside them
        _, _, _, errs = score_scene(e, gt)
        rec = {"est": [round(float(v), READOUT_DECIMALS) for v in e],
               "errs": [round(float(v), READOUT_DECIMALS) for v in np.clip(errs, 0, ERR_CLIP_DEG)],
               "spec": None, "peaks": None, "peak_db": None}
        notes = []                                          # every reason that applies, in order
        if m == "DU-MFOCUSS-guarded":
            kept = "DU-MFOCUSS, always refined" if took_du else E.ROW_LABEL.get(E.DU_GUARD_FALLBACK, E.DU_GUARD_FALLBACK)
            notes.append(f"kept {kept} (smaller LS residual), whose curve this is")
        base = E.REFINED.get(m)
        if m == "DoAFormer (raw)" or (base == "DoAFormer (raw)" and not refine_deg):
            notes.append("gridless set predictor, no spectrum")
        if m in ("DoAFormer-Lite", "DoAFormer"):
            notes.append(LITE_NOTE)
        if base:
            b = np.sort(np.atleast_1d(est[base]).astype(float))
            moved = int(np.sum(np.abs(np.sort(e) - b) > MOVE_TOL_DEG)) if len(b) == len(e) else len(e)
            notes.append(REFINE_OFF_NOTE.format(base=base) if not refine_deg else
                         REFINE_NOTE.format(base=base, s="s" if len(e) > 1 else "", deg=refine_deg, k=moved, n=len(e))
                         if moved else
                         REFINE_KEPT_NOTE.format(base=base, deg=refine_deg, sep=E.REFINE_MIN_SEP_DEG) if len(e) else "")
            fine_step = float(np.rad2deg(E._RG[1] - E._RG[0]))
            edge = (int(np.sum(np.abs(np.abs(np.sort(e) - b) - refine_deg) <= REFINE_EDGE_STEPS * fine_step + MOVE_TOL_DEG))
                    if refine_deg and len(b) == len(e) else 0)
            if edge:
                notes.append(REFINE_EDGE_NOTE.format(k=f"{edge} of them" if len(e) > 1 else "it", deg=refine_deg))
        cbase = E.COUNT_REFINED.get(m)
        if m == "SubspaceNet-MUSIC" and dom not in E.SSN_REFINE_DOMS:
            notes.append(SSN_OWN_NOTE)
        elif m == "SubspaceNet-MUSIC":                    # a count-refined row of the start its kept climb came from
            cbase = ssn_from
            notes.append(SSN_TWO_NOTE.format(kept="MUSIC's" if cbase == "MUSIC (Hof raw)" else "the network's"))
        gate = est.get(E.DU_GATE_KEY) if m == "DU-MFOCUSS" else None
        if gate:                                          # the refinement's move, each angle against its own start
            sm = start_move(x, est["DU-MFOCUSS (raw)"], M)    # (as Nearest peak pairs them), not on sorted angles
            gate = gate if sm is None else {**gate, "refined_move": sm,
                                            "move": sm if gate["source"] == "refined" else gate["move"]}
        if gate and gate["source"] in ("own", "near"):    # the prior search kept DU's angles or moved near them
            notes.append(prior_note(PRIOR_NEAR_NOTE if gate["source"] == "near" else
                                    PRIOR_SAME_NOTE if gate["refined_move"] == 0 else PRIOR_OWN_NOTE, gate))
        elif cbase:
            k = len(np.atleast_1d(est[cbase]))
            notes.append(COUNT_REFINE_NONE_NOTE.format(base=cbase, all_m=all_of(M)) if k == 0 else
                         COUNT_REFINE_NOTE.format(base=cbase, k=k, s="" if k == 1 else "s",
                                                  added="" if k >= M else f"; {M - k} added by projection"))
            if gate:
                n_raw = len(np.atleast_1d(est["DU-MFOCUSS (raw)"]))
                notes.append(GATE_ONE_SOURCE_NOTE if M < 2 else GATE_SHORT_NOTE.format(k=n_raw, M=M) if n_raw < M else
                             prior_note(PRIOR_REFINED_NOTE, gate))
        # a count-refined row ends with M angles; fewer means drop_cone_edge removed some (not DU's: REFINE_KEEP_EDGE)
        dropped = M - len(e) if E.REFINE_DROP_EDGE and M >= 2 and (
            (cbase and m not in E.REFINE_KEEP_EDGE) or (m == "DU-MFOCUSS-guarded" and not took_du)) else 0
        start = cbase or (E.COUNT_REFINED["DU-MFOCUSS" if took_du else E.DU_GUARD_FALLBACK] if m == "DU-MFOCUSS-guarded" else None)
        if m == "DU-MFOCUSS-guarded" and start and not len(np.atleast_1d(est[start])):   # the kept row's start returned
            notes.append(COUNT_REFINE_NONE_NOTE.format(base=start, all_m=all_of(M)))     # nothing (Hof's skip): J2 row 11
        origins, gone = refine_origins(x, est[start], e, M) if start else (None, [])
        if dropped:
            b0 = np.sort(np.atleast_1d(est[start]).astype(float))[:M]
            which = (f"{dropped} angles" if dropped > 1 or len(gone) != 1 else
                     "the angle it added" if gone[0][0] is None else f"the angle that started at {b0[gone[0][0]]:.1f}°")
            notes.append(EDGE_DROP_NOTE.format(n=len(e), M=M, k=which, c=E.CONE_EDGE_DEG))
        elif len(e) < M:
            notes.append(EDGE_SKIP_NOTE.format(a=skip_at, miss="the source is a miss" if M == 1 else
                                               f"{all_of(M)} sources are misses")
                         if skip_at is not None and not len(e) and m in skip_rows else
                         short_note(*((spec[base or m]) or (None, None)), len(e), M))
        if spec[m] is not None:
            g, p = spec[m]
            rec["spec"] = to_display_db(g, p)
            pk = nearest_peaks(g, p, e)
            # A refined row draws its method's spectrum, and its estimates moved off it: its "peak" is the method's
            # own estimate the refinement started from (each sits on a peak of that spectrum), so |est - peak| is the
            # move. The nearest peak to the moved estimate could be any bump, e.g. a -165 dB atom.
            b = np.sort(np.atleast_1d(est[start]).astype(float)) if start else np.array([])
            if start and origins is not None:           # the start each estimate came from (ml_ap_doa's order);
                bp = nearest_peaks(g, p, b) if len(b) else []      # with no starts every angle was added
                pk = [bp[k] if k is not None else (ADDED_PEAK, ADDED_PEAK) for k in origins]
            elif len(b):                                # not the refinement's output: sorted pairing, else nearest
                bp = nearest_peaks(g, p, b)
                pk = ([bp[k] for k in np.argsort(np.argsort(e))] if len(b) == len(e)
                      else [bp[int(np.argmin(np.abs(b - v)))] for v in e])
            rec["peaks"] = [round(a, READOUT_DECIMALS) if a is not None else None for a, _ in pk]
            rec["peak_db"] = [round(db, 2) if db is not None else None for _, db in pk]
            low = sum(db is not None and db < DB_FLOOR for _, db in pk)
            if low:
                notes.append(BELOW_FLOOR_NOTE.format(k=low, s="s" if low == 1 else "", floor=DB_FLOOR,
                                                     it="it" if low == 1 else "them"))
            step = float(np.median(np.diff(np.sort(g))))
            # off a peak of its own spectrum: the picker's fallback (or AP's stop). A refined row's
            # kept estimates sit on its BASE method's spectrum, not on the beamscan drawn for it. A
            # count-refined row (and the guard keeping one) is off its method's peaks by the refinement.
            # DoAFormer(-Lite)'s MAP estimate is off the likelihood's peak by design: LITE_NOTE already says so
            if (not (base and refine_deg) and not cbase and m not in ("DU-MFOCUSS-guarded", "DoAFormer-Lite", "DoAFormer")
                    and len(e)
                    and max(abs(a - v) for (a, _), v in zip(pk, e) if a is not None) > FALLBACK_STEPS * step):
                notes.append(AP_NOTE if m == "ML-AP (alt. proj.)" else
                             ML2D_NOTE.format(sep=E.ML_MIN_PEAK_SEP_DEG) if m == "ML-2D (joint)" else FALLBACK_NOTE)
        notes = [n_ for n_ in notes if n_]
        rec["note"] = "; ".join(notes)
        methods[m] = rec
    return {"gt": [round(float(v), READOUT_DECIMALS) for v in gt], "snr_db": round(float(snr_db), READOUT_DECIMALS), "M": M,
            "grid": DISPLAY_GRID_DEG.tolist(), "cone_deg": float(E.FRONT[1]), "methods": methods}


def run_seed(scen, col, i, refine_deg=E.REFINE_DEG):
    """Rebuild realization i (0-based) of a cell by replaying its scene stream, then analyse it."""
    if scen not in E.SCEN or col not in COLS:
        raise ValueError(f"unknown cell {scen}|{col}")
    if not 0 <= i < E.N:
        raise ValueError(f"no seed {i + 1}: this run has seeds 1..{E.N}")
    t0 = time.time()
    for k, (gt, x, snr_db) in enumerate(E.cell_scenes(scen, COLS[col][0], i + 1)):
        pass
    out = analyse(gt, x, snr_db, COLS[col][1], refine_deg)
    out["methods"] = {E.ROW_LABEL.get(m, m): r for m, r in out["methods"].items()}   # the names the GUI shows
    out.update(scen=scen, col=col, i=i, refine_deg=refine_deg, elapsed_s=round(time.time() - t0, 2))
    return out


# ---- The count-aware ML refinement, one update at a time (2026-11-24) ----
# The user: "in the gui i want to investigate this ml refine process". /api/refine replays one seed's refinements
# through the bench's own code: eval_150.estimate() gives every row's seeds and result, and eval_150.ml_ap_doa(log=...)
# with ml_refine_count's arguments records each update (the 1-D objective it read and where the angle went).
REFINE_F_DECIMALS = 5             # f in dB to 1e-5 dB: a dip that stalls a climb can be a tenth of a mdB deep
REFINE_EPS_DECIMALS = 6           # the unexplained power [% of tr R]
REFINE_MAP_PAD_DEG = 4.0          # the fit map's window: this far beyond the path, the truths and ML-2D
REFINE_MAP_MAX_N = 221            # ... at most this many angles per axis (every k-th of the ML grid beyond)
REFINE_MAP_DECIMALS = 4
DU_ROW = "DU-MFOCUSS"             # its refinement is a candidate of the prior search (eval_150.du_deploy)


def eps_pct(R, angles):
    """The ML criterion's residual: the share of tr R the angles' steering vectors leave unexplained [%]."""
    a = np.atleast_1d(np.asarray(angles, float))
    if not len(a):
        return 100.0
    B = np.stack([E.steer(t) for t in a], axis=1)
    return float(100 * (1 - np.real(np.trace(B @ np.linalg.pinv(B) @ R)) / np.real(np.trace(R))))


def apart_mask(others):
    ok = np.ones(len(E.MG), bool)
    for t in others:
        ok &= E.apart(E.MG, t)
    return ok


def f_db(p, others):
    """An update's 1-D objective in dB re its top over the angles it may take. AT an angle projected out, f is 0/0
    (the code clamps it to 0; beside it f is finite), so that sample goes out as None."""
    ok = apart_mask(others)
    db = 10 * np.log10(np.maximum(p, 1e-300) / (p[ok].max() if ok.any() else p.max()))
    at = np.zeros(len(E.MG), bool)
    for t in others:
        at |= np.isclose(E.MG, t)
    return [None if a else round(float(v), REFINE_F_DECIMALS) for v, a in zip(db, at)]


def refine_trace(x, R, M, seeds, keep_edge):
    """Every update of the count-aware ML refinement from these seeds (ml_refine_count's arguments), its cone-edge
    rule, and the same refinement jumping to each objective's global top instead (local=False)."""
    b = np.sort(np.atleast_1d(np.asarray(seeds, float)))[:M]
    log = []
    th = E.ml_ap_doa(x, M, seeds=b, local=True, interior=E.REFINE_INTERIOR, monotone=E.REFINE_MONOTONE,
                     order=True, log=log)
    kept = np.asarray(th, float) if keep_edge else E.drop_cone_edge(th, M)
    cur, ups = [float(v) for v in b], []
    for l in log:
        p = np.asarray(l["f"], float)
        ok = apart_mask(l["others"])
        drawn = np.ones(len(E.MG), bool)                    # every sample but those AT a projected-out angle (0/0)
        for o in l["others"]:
            drawn &= ~np.isclose(E.MG, o)
        jt = int(np.flatnonzero(ok)[np.argmax(p[ok])]) if ok.any() else int(np.argmax(p))
        u = {"step": l["step"], "sweep": l["sweep"], "k": l["k"], "frm": l["frm"], "to": float(l["to"]),
             "others": [float(v) for v in l["others"]], "global_top": float(E.MG[jt]),
             "tops": [float(E.MG[j]) for j in E.peaks(p) if ok[j]], "f": f_db(p, l["others"])}
        if l["step"] == "add":
            cur.append(float(l["to"]))
            u["how"] = "add"
        else:
            jc = E.climb(p, int(np.argmin(np.abs(E.MG - l["frm"]))))
            u["climb_top"] = float(E.MG[jc])
            u["how"] = "climb" if np.isclose(E.MG[jc], l["to"]) else "jump"
            if u["how"] == "climb" and jt != jc and p[jt] > p[jc]:          # a higher top lies past a dip
                lo, hi = sorted((jc, jt))
                u["higher_by_db"] = float(10 * np.log10(p[jt] / p[jc]))
                # the dip as drawn: the lowest f between the two tops, the 0/0 sample at a held angle excepted;
                # a held angle between them (with its +/- spacing band) blocks the way too
                u["dip_db"] = float(10 * np.log10(p[lo:hi + 1][drawn[lo:hi + 1]].min() / p[jc]))
                u["past"] = [float(o) for o in l["others"] if E.MG[lo] < o < E.MG[hi]]
            if u["how"] == "jump" and p[jt] > p[int(np.argmin(np.abs(E.MG - l["to"])))] and jt != int(np.argmin(np.abs(E.MG - l["to"]))):
                u["flank_top"] = float(E.MG[jt])      # f is higher there than at the peak it took: a flank, no peak
            cur[l["k"]] = float(l["to"])
        u["angles"] = list(cur)
        u["eps"] = round(eps_pct(R, cur), REFINE_EPS_DECIMALS)
        ups.append(u)
    sweeps = sorted({u["sweep"] for u in ups if u["step"] == "sweep"})
    moved = lambda s: max(abs(u["to"] - u["frm"]) for u in ups if u["sweep"] == s)
    log_g = []
    th_g = E.ml_ap_doa(x, M, seeds=b, local=False, interior=E.REFINE_INTERIOR, monotone=E.REFINE_MONOTONE,
                       order=True, log=log_g)
    sw_g = sorted({l["sweep"] for l in log_g if l["step"] == "sweep"})
    moved_g = [s for s in sw_g if max(abs(l["to"] - l["frm"]) for l in log_g if l["sweep"] == s) >= E.AP_TOL_DEG]
    stop_g = "no move" if not sw_g or sw_g[-1] not in moved_g else "sweep cap"     # it can cycle, never settling
    return {"seeds": [float(v) for v in b], "eps_seeds": round(eps_pct(R, b), REFINE_EPS_DECIMALS),
            "updates": ups, "end": [float(v) for v in th], "kept": [float(v) for v in kept],
            "dropped": [float(v) for v in th if not np.any(np.isclose(kept, v))],
            "n_sweeps": len(sweeps), "last_move_sweep": max([s for s in sweeps if moved(s) >= E.AP_TOL_DEG], default=0),
            "stopped_by": "no move" if not sweeps or moved(sweeps[-1]) < E.AP_TOL_DEG else "sweep cap",
            "global_top": {"end": [float(v) for v in th_g], "n_sweeps": len(sw_g),
                           "last_move_sweep": moved_g[-1] if moved_g else 0, "stopped_by": stop_g}}


def refine_map(F, trR, pts_x, pts_y):
    """The ML criterion's residual [% of tr R] over a window of the ML grid holding the given points: x = the
    refinement's angle 1, y = its angle 2; None where the pair is within Hof's spacing (not admissible)."""
    def axis(pts):
        lo = max(E.MG[0], min(pts) - REFINE_MAP_PAD_DEG)
        hi = min(E.MG[-1], max(pts) + REFINE_MAP_PAD_DEG)
        idx = np.flatnonzero((E.MG >= lo - 1e-9) & (E.MG <= hi + 1e-9))
        return idx[::int(np.ceil(len(idx) / REFINE_MAP_MAX_N))]
    ix, iy = axis(pts_x), axis(pts_y)
    U = 100 * (1 - F[np.ix_(ix, iy)].T / trR)                 # rows: angle 2, columns: angle 1
    ok = E.apart(E.MG[iy][:, None], E.MG[ix][None, :])
    return {"x": [float(v) for v in E.MG[ix]], "y": [float(v) for v in E.MG[iy]],
            "eps": [[round(float(v), REFINE_MAP_DECIMALS) if o else None for v, o in zip(r, q)] for r, q in zip(U, ok)]}


@torch.no_grad()
def run_refine(scen, col, i):
    """One seed's count-aware ML refinements, every update, for each row that ends in one (and DU's candidate)."""
    if scen not in E.SCEN or col not in COLS:
        raise ValueError(f"unknown cell {scen}|{col}")
    if not 0 <= i < E.N:
        raise ValueError(f"no seed {i + 1}: this run has seeds 1..{E.N}")
    t0 = time.time()
    plist = []
    for gt, x, snr_db in E.cell_scenes(scen, COLS[col][0], i + 1, parts=plist):
        pass
    parts, gt_raw = plist[i], np.atleast_1d(np.asarray(gt, float))   # make_scene's order: its echoes index it
    gt = np.sort(gt_raw)
    M = len(gt)
    est = E.estimate(x, M, COLS[col][1])
    R = (x @ x.conj().T) / x.shape[1]
    trR = float(np.real(np.trace(R)))
    ml2d = np.sort(np.atleast_1d(E.ml2d_doa(x, M)).astype(float))
    F = E.ml2d_criterion(x) if M == 2 else None
    rows = {}
    for row, base in E.COUNT_REFINED.items():
        keep = row in E.REFINE_KEEP_EDGE
        t = refine_trace(x, R, M, est[base], keep)
        bench = np.sort(np.atleast_1d(est[E.DU_REFINED_KEY] if row == DU_ROW else est[row]).astype(float))
        t.update(row=E.ROW_LABEL.get(row, row), raw=E.ROW_LABEL.get(base, base), keep_edge=keep,
                 bench=[float(v) for v in bench],
                 bench_match=bool(len(bench) == len(t["kept"]) and np.allclose(bench, np.sort(t["kept"]), atol=MOVE_TOL_DEG)),
                 gospa_seeds=float(gospa_sets(t["seeds"], gt)), gospa_kept=float(gospa_sets(t["kept"], gt)),
                 eps_end=round(eps_pct(R, t["end"]), REFINE_EPS_DECIMALS))
        # the reported angles' errors per (sorted) truth, scored as the bench scores them; a truth left
        # without an angle (one dropped on the cone edge) gets score_scene's sentinel: a miss
        ke = np.asarray(score_scene(np.asarray(t["kept"], float), gt)[3], float)
        t["kept_errors"] = [float(v) for v in np.clip(ke, 0, ERR_CLIP_DEG)]
        t["kept_missed"] = [bool(v == UNMATCHED_ERR_DEG) for v in ke]
        t["detect_deg"] = detection_threshold(gt)          # score_scene's own: beyond it, a matched angle is a miss too
        t["kept_detected"] = [bool(v <= t["detect_deg"]) for v in ke]
        if M == 2:
            states = [u["angles"] for u in t["updates"] if len(u["angles"]) == 2]
            states = ([t["seeds"]] if len(t["seeds"]) == 2 else []) + states
            a1, a2 = (np.asarray([s[k] for s in states]) for k in (0, 1))
            pair = lambda v: [float(v[np.argmin(np.abs(v - a1[-1]))]), float(v[np.argmax(np.abs(v - a1[-1]))])]
            # the truths, ML-2D's pair and the global-top variant's end on the map's axes (each a set: pair it)
            t["truth_xy"], t["ml2d_xy"] = pair(gt), pair(ml2d)
            t["global_xy"] = pair(np.asarray(t["global_top"]["end"], float))
            t["map"] = refine_map(F, trR, list(a1) + [t["truth_xy"][0], t["ml2d_xy"][0], t["global_xy"][0]],
                                  list(a2) + [t["truth_xy"][1], t["ml2d_xy"][1], t["global_xy"][1]])
        if row == DU_ROW:                                     # DU's deployed row: the prior search's pick
            gate = est.get(E.DU_GATE_KEY) or {}
            dep = np.sort(np.atleast_1d(est[row]).astype(float))
            t["deployed"] = {"angles": [float(v) for v in dep], "source": gate.get("source"),
                             "eps": round(eps_pct(R, dep), REFINE_EPS_DECIMALS),
                             "errors": [float(v) for v in np.abs(dep - gt)] if len(dep) == M else None}
        rows[t["row"]] = t
    # why the end may not be the truths: the scene's ingredients (make_scene parts) and its CRB
    why = {"eps_truth": round(eps_pct(R, gt), REFINE_EPS_DECIMALS), "crb": [float(v) for v in E.crb_scene(x, gt, M)],
           "ml2d": [float(v) for v in ml2d], "eps_ml2d": round(eps_pct(R, ml2d), REFINE_EPS_DECIMALS), "echoes": []}
    if M == 2:      # the best fit of any admissible pair on the whole ML grid (no peak asked): ML-2D's rival
        bi = np.unravel_index(np.argmax(np.where(E._ML2D_PAIRS, F, -np.inf)), F.shape)
        why["best_fit"] = {"pair": sorted(float(E.MG[k]) for k in bi),
                           "eps": round(100 * (1 - float(F[bi]) / trR), REFINE_EPS_DECIMALS)}
        # how alike the two direct paths' waveforms are over these snapshots, and the rho the scene draws them with
        s0, s1 = parts["waves"]
        why["coherence"] = {"rho": float(E.SCEN[scen][2]), "snapshots": int(x.shape[1]),
                            "sample": float(np.abs(np.vdot(s1, s0)) / (np.linalg.norm(s0) * np.linalg.norm(s1)))}
    if parts["echoes"]:
        pmax = float(np.max(parts["powers"]))
        g_ref = lambda a: float(np.abs(np.asarray(E.steer(a))[SNR_REF_ELEMENT]) ** 2)
        # each echo's power as received at the reference element, in dB re the strongest direct path
        why["echoes"] = [{"source": float(gt_raw[si]), "angle": float(a),
                          "rx_db": float(10 * np.log10(g ** 2 * g_ref(a) / g_ref(gt_raw[si]) / pmax))}
                         for si, a, g in parts["echoes"]]
        for name, xv in (("without the echoes", parts["direct"] * parts["gain"] * parts["phase"] + parts["noise"]),
                         ("without the noise", (parts["direct"] + parts["echo"]) * parts["gain"] * parts["phase"])):
            pv = np.sort(np.atleast_1d(E.ml2d_doa(xv, M)).astype(float))
            why.setdefault("ml2d_parts", {})[name] = {"pair": [float(v) for v in pv],
                                                      "errors": [float(v) for v in np.abs(pv - gt)]}
    return {"scen": scen, "col": col, "i": i, "M": M, "gt": [float(v) for v in gt], "snr_db": float(snr_db),
            "grid": [float(v) for v in E.MG], "cone_deg": float(E.CONE_EDGE_DEG), "min_sep_deg": float(E.ML_MIN_PEAK_SEP_DEG),
            "ap_tol_deg": float(E.AP_TOL_DEG), "ap_max_sweeps": int(E.AP_MAX_ITER), "drop_edge": bool(E.REFINE_DROP_EDGE),
            "f0": f_db(np.real(np.sum(E.A.conj() * (R @ E.A), axis=0)) / E.An2, []),
            "rows": rows, "why": why, "elapsed_s": round(time.time() - t0, 2)}


# ---- What makes a seed hard: one ingredient redrawn many times (2026-11-25) ----
# The user: "involve more plots and examples for your explanations for clarity", then "Add" (the plots to the GUI).
# /api/ingredients runs this; deck/ml_refine_hard_seed.py draws its figures 4 and 5 from it, so the deck's numbers
# are the GUI's. Each ingredient is redrawn many times, never once: one redrawn waveform at rho = 0 once kept MUSIC
# at one peak, yet over thousands on the same noise MUSIC split on 46 %.
INGR_NOISE_SEED = 20261125        # the fresh receiver-noise draws' generator seed
INGR_WAVE_SEED = 20261126         # the fresh second waveforms' generator seed
INGR_BOOT_SEED = 20261127         # the paired bootstrap's generator seed
INGR_BOOT_N = 2000                # bootstrap resamples (a row against its group's first, on the same draws)
INGR_CI = 0.95                    # the bootstrap's and the Wilson intervals' coverage
INGR_SNR_STEPS_DB = (6.0, 12.0)   # the SNR rows: the seed's signal raised by these
INGR_DRAWS = (100, 300)           # draws per row the GUI offers (ML-2D: 0.15 s a call); the deck uses 300
INGR_MUSIC_DRAWS = 3000           # MUSIC alone (0.6 ms a call) on the seed's own noise: this many second waveforms
INGR_PCT = (10, 25, 50, 75, 90)   # each row's spread: the whiskers' and the box's percentiles
INGR_DECIMALS = 4                 # the reply's errors and levels
NOISE_ROW, SNR_ROW = "as drawn", "+{d:g} dB SNR"
NO_ECHO_ROW = "no echoes"
NEW_WAVE_ROW, SEED_NOISE_ROW = "ρ = {r:g}, new waveform", "ρ = {r:g}, this seed's noise"
REPLAY_WAVE = "ρ = 0, the replay's waveform"
INGR_GROUPS = {"noise": "the seed's signal kept, fresh receiver noise",
               "noise+wave": "fresh receiver noise and a fresh second waveform",
               "wave": "the seed's own receiver noise kept, a fresh second waveform"}


def ingr_replay(scen, col, i, rho=None):
    """Seed i (0-based) of a cell, its waveforms mixed at rho (None: the cell's own): sorted truths, x, the SNR,
    make_scene's parts and the truths in make_scene's order (its echoes and waveforms index them)."""
    plist = []
    for gt, x, snr_db in E.cell_scenes(scen, COLS[col][0], i + 1, parts=plist, rho=rho):
        pass
    raw = np.atleast_1d(np.asarray(gt, float))
    return np.sort(raw), x, snr_db, plist[i], raw


def ingr_direct(waves, angles):
    """The direct paths for these waveforms, built as make_scene builds them (angles in its order)."""
    A = np.stack([np.asarray(E.steer(a)) for a in angles], axis=1)
    A = A / np.abs(A[SNR_REF_ELEMENT])
    return D._apply_envelope_delay(A, waves, angles) if D.EXACT_DELAY else A @ waves


def ingr_wave(rng, T):
    """One unit-power waveform, drawn as make_scene draws one."""
    if D.CONSTANT_MODULUS:
        return np.exp(2j * np.pi * rng.random(T))
    return (rng.standard_normal(T) + 1j * rng.standard_normal(T)) / np.sqrt(2.0)


def ingr_scored(est, gt):
    """Errors per (sorted) truth as the bench stores them: score_scene's assignment, clipped."""
    e = np.sort(np.atleast_1d(est).astype(float))
    return np.clip(np.asarray(score_scene(e, gt)[3], float), 0, ERR_CLIP_DEG)


def ingr_rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def ingr_boot(a, b, stat, rng):
    """Paired bootstrap interval of stat(a) - stat(b), resampling the same draws for both."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng.integers(0, len(a), (INGR_BOOT_N, len(a)))
    d = stat(a[idx], axis=1) - stat(b[idx], axis=1)
    tail = 50.0 * (1.0 - INGR_CI)
    return [float(v) for v in np.percentile(d, [tail, 100.0 - tail])]


def ingr_wilson(k, n):
    """Wilson score interval of a share k / n (a bootstrap gives 0 / n the empty interval [0, 0])."""
    z = NormalDist().inv_cdf(0.5 + INGR_CI / 2)
    p, z2 = k / n, z * z
    c, h = (p + z2 / (2 * n)) / (1 + z2 / n), z * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


def ingr_verdict(ci):
    return "lower" if ci[1] < 0 else "higher" if ci[0] > 0 else "within the noise"


def run_ingredients(scen, col, i, draws=INGR_DRAWS[0], music_draws=INGR_MUSIC_DRAWS):
    """What makes seed i hard: one ingredient redrawn `draws` times per row, each row against its group's first.
      noise:       the seed's signal kept (waveforms, echoes, phase noise), fresh receiver noise; also without the
                   echoes (a scene with echoes) and at INGR_SNR_STEPS_DB more signal
      noise+wave:  (two sources, a coherent cell) fresh noise and a fresh second waveform, at the cell's rho and at 0
      wave:        (the same) the seed's own noise kept, a fresh second waveform, at the cell's rho and at 0
    Per row: ML-2D's error (ML's for one source; RMS over the sources) and, for two sources, whether MUSIC (Hof raw)
    returns two angles, per draw. The draws are prefixes of one stream per seed, so fewer draws are the first of more.
    Plus, for two sources, MUSIC on the seed's own noise draw per variant, and its two-angle share over `music_draws`
    fresh waveforms (MUSIC alone is cheap)."""
    if scen not in E.SCEN or col not in COLS:
        raise ValueError(f"unknown cell {scen}|{col}")
    if not 0 <= i < E.N:
        raise ValueError(f"no seed {i + 1}: this run has seeds 1..{E.N}")
    t0 = time.time()
    gt, x, snr_db, p, raw = ingr_replay(scen, col, i)
    M, rho_c = len(gt), float(E.SCEN[scen][2])
    sig = lambda waves=None, with_echo=True, db=0.0: (
        ((p["direct"] if waves is None else ingr_direct(waves, raw)) + (p["echo"] if with_echo else 0))
        * p["gain"] * p["phase"] * 10 ** (db / 20))
    assert np.allclose(sig() + p["noise"], x), "the parts do not rebuild the seed"
    two_src, echoes = M == 2, bool(p["echoes"])
    rows = {NOISE_ROW: ("noise", lambda n, w: sig() + n)}
    if echoes:
        rows[NO_ECHO_ROW] = ("noise", lambda n, w: sig(with_echo=False) + n)
    for d in INGR_SNR_STEPS_DB:
        rows[SNR_ROW.format(d=d)] = ("noise", lambda n, w, d=d: sig(db=d) + n)
    waves_ok = two_src and rho_c > 0
    if waves_ok:      # the second path's own (independent) draw, unmixed from the cell's rho
        assert D.DATASIM_REFL_COHERENCE == 0, "the echoes follow the direct waveforms: redrawing one would change them"
        pw = np.sqrt(np.asarray(p["powers"], float))[:, None]
        s0 = p["waves"][0] / pw[0]
        ph = np.exp(1j * p.get("path_phase", 0.0))       # the second path's phase in the mix (doa_scenes, since 2026-11-30)
        w_seed = (p["waves"][1] / pw[1] - rho_c * ph * s0) / np.sqrt(1.0 - rho_c ** 2)
        mixed = lambda w, r: np.stack([s0, r * ph * s0 + np.sqrt(1.0 - r ** 2) * w]) * pw
        assert np.allclose(ingr_direct(mixed(w_seed, rho_c), raw), p["direct"]), "the waveforms do not rebuild the seed"
        for r in (rho_c, 0.0):
            rows[NEW_WAVE_ROW.format(r=r)] = ("noise+wave", lambda n, w, r=r: sig(mixed(w, r)) + n)
        for r in (rho_c, 0.0):
            rows[SEED_NOISE_ROW.format(r=r)] = ("wave", lambda n, w, r=r: sig(mixed(w, r)) + p["noise"])
    rng = np.random.default_rng(INGR_NOISE_SEED)
    noises = [(rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)) / np.sqrt(2) for _ in range(draws)]
    rng = np.random.default_rng(INGR_WAVE_SEED)
    waves = [ingr_wave(rng, x.shape[1]) for _ in range(max(draws, music_draws if waves_ok else 0))]
    brng = np.random.default_rng(INGR_BOOT_SEED)
    out, first, raw_err, raw_two = {}, {}, {}, {}       # raw_*: unrounded, for the bootstrap (the reply rounds)
    for name, (grp, make) in rows.items():
        err, two = [], []
        for k in range(draws):
            xv = make(noises[k], waves[k])
            with RUN_LOCK:            # per draw, not per study: other requests take their turn between draws
                est = E.ml2d_doa(xv, M)
                mus = E.classic_music(xv, M) if two_src else None
            err.append(ingr_rms(ingr_scored(est, gt)))
            if two_src:
                two.append(float(len(np.atleast_1d(mus)) == M))
        o = {"group": grp, "pair_rms": [round(v, INGR_DECIMALS) for v in err],
             "pct": {str(q): float(np.percentile(err, q)) for q in INGR_PCT}}
        if two_src:
            o.update(two=two, music_two=float(np.mean(two)), two_ci=ingr_wilson(int(sum(two)), len(two)))
        if grp == "noise":            # the seed's own noise draw under this row's signal
            with RUN_LOCK:
                est = E.ml2d_doa(make(p["noise"], None), M)
            o["seed_rms"] = ingr_rms(ingr_scored(est, gt))
            o["below_seed"] = float(np.mean(np.asarray(err) < o["seed_rms"]))
        raw_err[name], raw_two[name] = err, two
        if grp not in first:
            first[grp] = name
        else:                         # against the group's first row, on the same draws
            f = first[grp]
            o["vs"] = f
            o["median_diff_ci"] = ingr_boot(err, raw_err[f], np.median, brng)
            o["median_verdict"] = ingr_verdict(o["median_diff_ci"])
            if two_src:
                o["two_diff_ci"] = ingr_boot(two, raw_two[f], np.mean, brng)
                o["two_verdict"] = ingr_verdict(o["two_diff_ci"])
        out[name] = o
    if waves_ok:                      # MUSIC alone on the seed's noise: its two-angle share over many waveforms
        for r in (rho_c, 0.0):
            two = []
            for w in waves[:music_draws]:
                xw = sig(mixed(w, r)) + p["noise"]
                with RUN_LOCK:
                    two.append(len(np.atleast_1d(E.classic_music(xw, M))) == M)
            out[SEED_NOISE_ROW.format(r=r)].update(music_two_many=float(np.mean(two)), n_many=len(two),
                                                   two_ci_many=ingr_wilson(int(sum(two)), len(two)))
    seed_draw = {}
    if two_src:                       # MUSIC on the seed's own noise draw, as drawn and with one ingredient changed
        variants = [(NOISE_ROW, x)]
        if waves_ok:
            variants.append((REPLAY_WAVE, sig(mixed(w_seed, 0.0)) + p["noise"]))
        if echoes:
            variants.append((NO_ECHO_ROW, sig(with_echo=False) + p["noise"]))
        variants += [(SNR_ROW.format(d=d), sig(db=d) + p["noise"]) for d in INGR_SNR_STEPS_DB]
        for name, xs in variants:
            with RUN_LOCK:            # a run swaps E.HOF's MUSIC while it holds the lock: read its spectrum in the same turn
                hof = E.HOF["music"]
                mu = np.sort(np.atleast_1d(E.classic_music(xs, M)).astype(float))
                g, s = np.asarray(hof.last_grid, float), np.asarray(hof.last_spectrum, float)
            o = np.argsort(g)
            seed_draw[name] = {"music": [float(v) for v in mu], "grid": [round(float(v), 3) for v in g[o]],
                               "db": [round(float(v - s.max()), INGR_DECIMALS) for v in s[o]]}
        if waves_ok:
            w0 = mixed(w_seed, 0.0)
            seed_draw[REPLAY_WAVE]["sample_rho"] = float(np.abs(np.vdot(w0[1], w0[0])) / (np.linalg.norm(w0[0]) * np.linalg.norm(w0[1])))
    return {"scen": scen, "col": col, "i": i, "M": M, "gt": [float(v) for v in gt], "snr_db": float(snr_db),
            "rho": rho_c, "echoes": echoes, "draws": draws, "music_draws": music_draws if waves_ok else 0,
            "ci": INGR_CI, "pct": list(INGR_PCT), "snr_steps_db": list(INGR_SNR_STEPS_DB), "groups": INGR_GROUPS,
            "detect_deg": float(detection_threshold(gt)), "cone_deg": float(E.FRONT[1]),
            "rows": out, "seed_draw": seed_draw, "elapsed_s": round(time.time() - t0, 2)}


def verify(cells, n_seeds, traces=TRACES):
    """Rerun the first n_seeds of each cell and compare every error with the stored trace."""
    d = np.load(traces)
    worst, n_bad, n_est = {}, 0, 0
    for scen, col in cells:
        for i, (gt, x, snr_db) in enumerate(E.cell_scenes(scen, COLS[col][0], n_seeds)):
            # The SCENE first: a rerun can only be compared with the stored seed if it is that seed.
            for key, val in ((f"{scen}__{col}____az", np.sort(np.atleast_1d(gt))),
                             (f"{scen}__{col}____snr", np.atleast_1d(snr_db))):
                if key in d.files and np.max(np.abs(np.atleast_1d(d[key][i]) - val)) > MATCH_TOL_DEG:
                    n_bad += 1
                    print(f"  SCENE MISMATCH {scen}|{col} seed {i + 1}: {key.split('__')[-1]} "
                          f"{np.atleast_1d(d[key][i]).tolist()} vs rerun {val.tolist()}", flush=True)
            r = analyse(gt, x, snr_db, COLS[col][1])
            for m, rec in r["methods"].items():
                stored = np.atleast_1d(d[f"{scen}__{col}__{m}"][i]).astype(float)
                diff = float(np.max(np.abs(np.asarray(rec["errs"]) - stored)))
                ke = f"{scen}__{col}____est__{m}"
                if ke in d.files:                            # equal errors need not mean equal estimates
                    se = np.atleast_1d(d[ke][i]).astype(float)
                    se = se[np.isfinite(se)]
                    re_ = np.sort(np.asarray(rec["est"], float))
                    diff = max(diff, float(np.max(np.abs(se - re_))) if len(se) == len(re_) and len(se) else
                               (0.0 if len(se) == len(re_) else np.inf))
                    n_est += 1
                pk = [a for a in (rec["peaks"] or []) if a is not None]    # an added angle has no start
                off = (float(np.max([np.min(np.abs(np.asarray(pk) - v)) for v in rec["est"]]))
                       if pk and rec["est"] else float("nan"))
                w = worst.setdefault(m, [0.0, 0.0, 0])
                w[0] = max(w[0], diff)
                w[1] = max(w[1], off) if np.isfinite(off) else w[1]
                if diff > MATCH_TOL_DEG:
                    w[2] += 1; n_bad += 1
                    print(f"  MISMATCH {scen}|{col} seed {i + 1} {m}: rerun est {rec['est']} err {rec['errs']} "
                          f"vs stored err {np.round(stored, 4).tolist()}"
                          + (f" est {np.round(d[ke][i], 4).tolist()}" if ke in d.files else ""), flush=True)
        print(f"checked {scen}|{col} x {n_seeds} seeds", flush=True)
    print(f"\n{'method':24s} {'max |rerun-stored|':>19s} {'max |est-nearest peak|':>23s} {'mismatches':>11s}")
    for m, (a, b, c) in worst.items():
        print(f"{m:24s} {a:19.4f} {b:23.3f} {c:11d}")
    print(f"\nestimates compared on {n_est} method-seeds (0 = the stored run predates stored estimates)")
    print("VERIFY " + ("PASS" if n_bad == 0 else f"FAIL ({n_bad} mismatches)"), flush=True)
    VERIFY_OUT.write_text(json.dumps({                           # read by the deck's found-and-fixed slide
        "traces": Path(traces).name, "cells": len(cells), "seeds_per_cell": n_seeds,
        "methods": len(worst), "max_abs_diff_deg": round(max(w[0] for w in worst.values()), 6),
        "estimates_compared": n_est, "mismatches": n_bad, "pass": n_bad == 0,
        "tol_deg": MATCH_TOL_DEG, "readout_decimals": READOUT_DECIMALS,
        "mismatches_by_method": {m: c for m, (_, _, c) in worst.items() if c}}, indent=1), encoding="utf-8")
    return n_bad == 0


class Handler(BaseHTTPRequestHandler):
    timeout = REQUEST_TIMEOUT_S   # socket timeout while reading the request and writing the reply, not on run_seed

    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode("utf-8")
        self.replied = True                  # from here on a failure cannot be reported: the status line is out
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Access-Control-Allow-Origin", "*")   # the page may be opened from file://
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        self.replied = False
        try:
            if u.path == "/api/ping":           # busy: a rerun holds RUN_LOCK (ping does not wait for it)
                self._send(200, json.dumps({"ok": True, "realizations": E.N, "busy": RUN_LOCK.locked()}))
            elif u.path == "/api/seed":
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                with RUN_LOCK:
                    res = run_seed(q["scen"], q["col"], int(q["i"]), float(q.get("refine", E.REFINE_DEG)))
                self._send(200, json.dumps(res))
            elif u.path == "/api/refine":          # one seed's ML refinements, update by update
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                with RUN_LOCK:
                    res = run_refine(q["scen"], q["col"], int(q["i"]))
                self._send(200, json.dumps(res))
            elif u.path == "/api/ingredients":     # what makes a seed hard: one ingredient redrawn many times
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                draws = int(q.get("draws", INGR_DRAWS[0]))
                if draws not in INGR_DRAWS:
                    raise ValueError(f"draws must be one of {INGR_DRAWS}")
                res = run_ingredients(q["scen"], q["col"], int(q["i"]), draws)   # takes RUN_LOCK per draw itself
                self._send(200, json.dumps(res))
            elif XAPI.handles(u.path):             # the DoA Explorer: its page, files and runs (Task 63)
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                self._send(*XAPI.get(u.path, q))
            else:
                self._send(404, json.dumps({"error": "not found"}))
        except Exception as ex:                                  # report it to the page, keep serving
            if self.replied:                                     # the reply itself failed (client gone, timeout):
                self.log_error("reply failed: %r", ex)           # a 500 now would land inside the half-sent body
                self.close_connection = True
                return
            with RUN_LOCK:                                       # its CUDA probe must not overlap a rerun
                lost = gpu_lost()
            if not lost:
                self._send(500, json.dumps({"error": f"{type(ex).__name__}: {ex}"}))
                return
            try:
                self._send(500, json.dumps({"error": f"{GPU_LOST_NOTE} ({str(ex).splitlines()[0]})"}))
            finally:
                os._exit(GPU_LOST_EXIT)                          # dead CUDA context: hand over to a fresh child

    def log_message(self, fmt, *a):
        print(f"[seed-runner] {fmt % a}", flush=True)


class FairLock:
    """A first-come, first-served lock. A loop that takes it per step (the ingredient study, a run's scenes) lets a
    request that is waiting in at its next step; a plain Lock may hand it straight back to the loop."""

    def __init__(self):
        self._cv = threading.Condition()
        self._next = self._now = 0            # the next ticket to hand out; the ticket being served

    def __enter__(self):
        with self._cv:
            t = self._next
            self._next += 1
            self._cv.wait_for(lambda: self._now == t)
        return self

    def __exit__(self, *a):
        with self._cv:
            self._now += 1
            self._cv.notify_all()
        return False

    def locked(self):
        with self._cv:
            return self._now != self._next


RUN_LOCK = FairLock()             # one rerun at a time: the models and the GPU are shared by every connection
# The DoA Explorer (Task 63, 2026-12-09) runs in this process: one GPU context, the models already loaded, and this
# lock around every scene it computes, so its runs and the seed endpoints never overlap on the GPU.
import deck.explorer.engine as XE
import deck.explorer.api as XAPI
XE.init(RUN_LOCK, joint_profile=joint_profile)


class Server(ThreadingHTTPServer):        # a thread per connection, so an idle one blocks no other
    allow_reuse_address = os.name != "nt"   # on Windows SO_REUSEADDR lets a 2nd runner bind a busy port


def exit_with_supervisor():
    """Stop serving once the supervisor is gone: its end of this child's stdin pipe closes."""
    try:
        os.read(0, 1)             # the raw fd: a buffered sys.stdin read would block interpreter exit
    finally:
        os._exit(0)


if __name__ == "__main__":
    if ARGS.verify:
        cells = ([(s, c) for s in E.SCEN for c in COLS] if ARGS.cells == "all"
                 else [tuple(t.split("|")) for t in ARGS.cells.split(",")])
        sys.exit(0 if verify(cells, ARGS.seeds, ARGS.traces) else 1)
    srv = Server(("127.0.0.1", ARGS.port), Handler)
    threading.Thread(target=exit_with_supervisor, daemon=True).start()
    if E.device.type != "cuda":
        print(f"[seed-runner] WARNING: {CPU_NOTE}", flush=True)
    print(f"{SERVING} http://localhost:{ARGS.port}/  (Ctrl+C to stop)", flush=True)
    srv.serve_forever()
