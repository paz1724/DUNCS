"""Seed runner for the DoA Verification Bench: rerun ONE evaluation realization and show its spectra.

The bench's tables and per-seed traces come from deck/eval_150.py. This reruns a chosen seed through
that SAME code -- eval_150.cell_scenes() rebuilds the scene, eval_150.estimate() runs every method --
and returns each method's power-vs-angle spectrum beside its estimate and error. A number in the
bench can then be traced to the spectrum it was read from, and checked against the stored trace.

    python deck/gui/seed_server.py            serve the bench and /api/seed on http://localhost:8765
                                              (on the GPU; it restarts itself if a GPU reset kills it)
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
PAGE = HERE / "doa_verify_inline.html"
TRACES = ROOT / "data/simulations/results/eval_150_traces.npz"
VERIFY_OUT = ROOT / "data/simulations/results/seed_verify.json"
LOCK_DIR = ROOT / "data/simulations"   # one runner lock per port; a fixed place, whatever TEMP says
PORT = 8765
SERVING = "seed runner on"        # a child prints this once it serves; the supervisor watches for it
DISPLAY_GRID_DEG = np.round(np.arange(-90.0, 90.0 + 1e-9, 0.1), 1)   # one x axis for every spectrum
DB_FLOOR = -40.0                  # spectra are clipped here [dB re. the spectrum's maximum]
MATCH_TOL_DEG = 2e-3              # rerun vs stored error [deg]: float noise between runs passes, a pick that moved
                                  # one grid step (>= 0.0625 deg) does not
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
FILTERED_NOTE = ("returned {n} of {M} angles: its spectrum holds {k} peaks at least {d:g}° apart in the cone, "
                 "and the readout's weak-peak filter dropped the weaker")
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
COUNT_REFINE_NOTE = ("ML-refined from {base}'s {k} peak{s} (joint ML, each angle climbing to the top of its own lobe"
                     "{added}); the curve is the spectrum those peaks came from, so |est − peak| is how far "
                     "the refinement moved")
LITE_NOTE = ("MAP of the network's own estimate (the prior) and the ML likelihood; "
             "the curve is that likelihood")
GATE_KEPT_NOTE = ("its own output, unrefined: its sources look coherent (|rho| {f} at the refined angles, above {t:g}; "
                  "{r} at its own, not used), where the ML refinement's optimum is biased")
GATE_ONE_SOURCE_NOTE = "refined: the gate always refines one source"
GATE_REFINED_NOTE = "refined: its sources do not look coherent (|rho| {f} at the refined angles, not above {t:g})"
GATE_SHORT_NOTE = "refined: DU returned {k} of {M} angles, and the gate keeps only a full set"
RHO_DECIMALS = 2                  # |rho| is printed to this many decimals, or to as many more as it takes (up to
RHO_MAX_DECIMALS = 6              # this) to tell it from the threshold: 0.7449 must not print as "0.74, above 0.74"


def rho_txt(v, t):
    """|rho| for a gate note: RHO_DECIMALS, or enough more decimals that it reads on the right side of t."""
    for d in range(RHO_DECIMALS, RHO_MAX_DECIMALS + 1):
        txt = f"{v:.{d}f}"
        if (float(txt) > t) == (v > t) and float(txt) != t:
            return txt
    return f"{v:.{RHO_MAX_DECIMALS}f}"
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
from deck.doa_scenes import score_scene
from src.methods_pack.hof_doa import matlab_findpeaks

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


def spectra(x, M, dom, est, refine_deg):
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
           "SubspaceNet-MUSIC": (np.rad2deg(_np(L["mus"].diff_method.angels)).ravel(),
                                 _np(L["mus"].diff_method.music_spectrum).reshape(-1) ** 2),
           "DoAFormer": None,
           # DoAFormer-Lite reads its angles off the ML likelihood (with its own estimate as the prior),
           # so its curve is that likelihood: the beamscan for one source, the joint-ML profile for a pair.
           "DoAFormer-Lite": ml if M == 1 else joint_profile(x, E.BC, E.CG),
           "DU-MFOCUSS (raw)": hof(L["du"])}
    # A count-refined row draws its own method's spectrum (MFOCUSS's sparse atoms, MUSIC's pseudo-spectrum):
    # the peaks ml_refine_count started from. Its markers are the refined estimates, off those peaks by
    # what the refinement moved. (Drawing the ML criterion it climbed made MFOCUSS look like a beamscan.)
    for row, base in E.COUNT_REFINED.items():
        out[row] = out[base]
    took_du = np.array_equal(est["DU-MFOCUSS-guarded"], est[E.DU_REFINED_KEY])   # the guard picks refined rows
    out["DU-MFOCUSS-guarded"] = out["DU-MFOCUSS"] if took_du else out["MFOCUSS"]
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
    spec, took_du = spectra(x, M, dom, est, refine_deg)
    methods = {}
    for m in E.METHODS:
        e = np.atleast_1d(est[m]).astype(float)
        _, _, _, errs = score_scene(e, gt)
        rec = {"est": [round(float(v), READOUT_DECIMALS) for v in e],
               "errs": [round(float(v), READOUT_DECIMALS) for v in np.clip(errs, 0, 90)],
               "spec": None, "peaks": None, "peak_db": None}
        notes = []                                          # every reason that applies, in order
        if m == "DU-MFOCUSS-guarded":
            kept = "DU-MFOCUSS, always refined" if took_du else E.ROW_LABEL.get("MFOCUSS", "MFOCUSS")   # not the gated row
            notes.append(f"kept {kept} (smaller LS residual), whose curve this is")
        base = E.REFINED.get(m)
        if m == "DoAFormer" or (base == "DoAFormer" and not refine_deg):
            notes.append("gridless set predictor, no spectrum")
        if m == "DoAFormer-Lite":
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
        gate = est.get(E.DU_GATE_KEY) if m == "DU-MFOCUSS" else None
        if gate and gate["kept_raw"]:                       # the gate kept DU's own output: nothing was refined
            notes.append(GATE_KEPT_NOTE.format(r=f"{gate['coh_raw']:.{RHO_DECIMALS}f}",
                                               f=rho_txt(gate["coh_refined"], gate["threshold"]), t=gate["threshold"]))
        elif cbase:
            k = len(np.atleast_1d(est[cbase]))
            notes.append(COUNT_REFINE_NOTE.format(base=cbase, k=k, s="" if k == 1 else "s",
                                                  added="" if k >= M else f"; {M - k} added by projection"))
            if gate:
                n_raw = len(np.atleast_1d(est["DU-MFOCUSS (raw)"]))
                notes.append(GATE_ONE_SOURCE_NOTE if M < 2 else GATE_SHORT_NOTE.format(k=n_raw, M=M) if n_raw < M else
                             GATE_REFINED_NOTE.format(f=rho_txt(gate["coh_refined"], gate["threshold"]), t=gate["threshold"]))
        if len(e) < M:
            notes.append(short_note(*((spec[base or m]) or (None, None)), len(e), M))
        if spec[m] is not None:
            g, p = spec[m]
            rec["spec"] = to_display_db(g, p)
            pk = nearest_peaks(g, p, e)
            # A refined row draws its method's spectrum, and its estimates moved off it: its "peak" is the method's
            # own estimate the refinement started from (each sits on a peak of that spectrum), so |est - peak| is the
            # move. The nearest peak to the moved estimate could be any bump, e.g. a -165 dB atom.
            start = cbase or (E.COUNT_REFINED["DU-MFOCUSS" if took_du else "MFOCUSS"] if m == "DU-MFOCUSS-guarded" else None)
            b = np.sort(np.atleast_1d(est[start]).astype(float)) if start else np.array([])
            if len(b):
                bp = nearest_peaks(g, p, b)
                # the k-th start ends as the k-th estimate (both sorted); a start the projection added has none
                pk = ([bp[k] for k in np.argsort(np.argsort(e))] if len(b) == len(e)
                      else [bp[int(np.argmin(np.abs(b - v)))] for v in e])
            rec["peaks"] = [round(a, READOUT_DECIMALS) for a, _ in pk]
            rec["peak_db"] = [round(db, 2) for _, db in pk]
            low = sum(db < DB_FLOOR for _, db in pk)
            if low:
                notes.append(BELOW_FLOOR_NOTE.format(k=low, s="s" if low == 1 else "", floor=DB_FLOOR,
                                                     it="it" if low == 1 else "them"))
            step = float(np.median(np.diff(np.sort(g))))
            # off a peak of its own spectrum: the picker's fallback (or AP's stop). A refined row's
            # kept estimates sit on its BASE method's spectrum, not on the beamscan drawn for it. A
            # count-refined row (and the guard keeping one) is off its method's peaks by the refinement.
            # DoAFormer-Lite's MAP estimate is off the likelihood's peak by design: LITE_NOTE already says so
            if (not (base and refine_deg) and not cbase and m not in ("DU-MFOCUSS-guarded", "DoAFormer-Lite") and len(e)
                    and max(abs(a - v) for (a, _), v in zip(pk, e)) > FALLBACK_STEPS * step):
                notes.append(AP_NOTE if m == "ML-AP (alt. proj.)" else FALLBACK_NOTE)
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
                pk = rec["peaks"]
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
            elif u.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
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


RUN_LOCK = threading.Lock()       # one rerun at a time: the models and the GPU are shared by every connection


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
