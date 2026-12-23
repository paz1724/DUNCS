"""Nightly regression check of the DUNCS bench (the user's request, 2026-12-22), driven by a control Excel (2026-12-23).

TESTS: regress/Excel_Params_DUNCS_Regression.xlsx, in the layout of Hof's control Excels (Excel_core_wrapper):
  sheet "Sheet1", one row per test: Test_enable | testGroupName | testRowName | scenario | column | nScenes |
    algorithms (empty = every enabled one) | errLowerTh_Percent | errUpperTh_Percent | estTol_deg | notes;
  sheet "Algorithms", one row per bench row: Algorithm_enable | algorithm | covers.
  A test runs the bench's own estimate() (deck/eval_150.py) on the first nScenes scenes of one bench cell (scenario x
  train->test column), on the CPU with fixed threads, so an unchanged repo repeats it exactly.
GOLDEN: stored only when the user approves the repo:
    python regress/regress.py golden --approve --note "why"
Each night (Windows Task Scheduler, regress/install_nightly.ps1) the enabled tests repeat and are compared with it:
    python regress/regress.py run [--nightly]
  Per test and algorithm, the fields (lower is better, as Hof turns CAP into NCAP_Percent):
    Rms_GOSPA_deg, NMAP_Percent (100 - MAP %), MD_Percent, Rms_DfErr_Detected_deg, and Changed_Scenes (scenes whose
    estimates moved by more than estTol_deg; golden 0, so any moved estimate fails it).
  Each field is judged as in Hof's cHHTest.Analyze_regression: Pass inside [base(1+lo/100), base(1+hi/100)], Improved
  below, Fail above (a zero baseline: error = the value itself); a test is Pass when all its fields are.
  An algorithm with a field that is not Pass has CHANGED: INTENDED when it was registered BEFORE the run
    python regress/regress.py intend --id task70 --rows "MFOCUSS tuned,DU-MFOCUSS" --note "lambda/p estimator"
  and UNEXPECTED otherwise (so are changed scenes, and an algorithm the bench gains or loses).
  The inputs the run reads (code, configs, weights; sha256) point at the cause; runtime is information only.
OUTPUT: data/regress/RegressionExcels/RegressionExcel__<version>__<time>.xlsx in the format of Hof's RegressionExcel
  (cHHTest.Write_test_to_excel / Write_summary_to_excel, cExcelWriter's styles): one sheet per judged test (Results |
  ErrorPercent | Pass/Fail blocks) and a Summary sheet; this harness adds a Change column and the Summary's Verdict
  block. Also a Markdown report (data/regress/LATEST.md), the run (runs/) and one line per run in history.csv.
  Each Excel is also copied to the user's Google Drive (DRIVE_XLS_DIR); a failed copy is reported, never judged.
Verdicts (exit code): PASS 0, INTENDED 0, UNEXPECTED 1, NO_GOLDEN 2, ERROR 3. A test the golden cannot judge (new, or
  more scenes than the golden holds) is NO_BASELINE: listed, not judged, until the next approved golden.
"""
import sys, os, re, json, time, glob, shutil, hashlib, subprocess, argparse, traceback, datetime

ROOT = r"c:/GitHub/DUNCS"
REGRESS_THREADS = 4                    # fixed CPU threads: the same arithmetic order every night
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"       # CPU only: GPU results drift between runs (memory: eval150 runtime)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(REGRESS_THREADS)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, ROOT)
os.chdir(ROOT)

CONTROL_XLSX = os.path.join(ROOT, "regress", "Excel_Params_DUNCS_Regression.xlsx")   # the tests (Hof: excelName)
TESTS_SHEET, ALGS_SHEET = "Sheet1", "Algorithms"
REGRESSION_VERSION = "Base"            # Hof's sControl.regressionVersion: part of the output file names
SPLITTER = "__"                        # Hof's cTest.Get_splitter
DEF_EST_TOL_DEG = 1e-6                 # an empty estTol_deg cell: an estimate that moved less is the same estimate
DEF_ERR_LOWER_TH_PCT = -0.01           # empty threshold cells; Hof's defaults are -5 and +1, but this run repeats
DEF_ERR_UPPER_TH_PCT = 0.01            # exactly, so any real move of a field is labelled Improved or Fail
RUNTIME_WARN = 1.5                     # runtime ratio (now / golden) above this is reported as slower
GOLDEN_DIR = os.path.join(ROOT, "regress", "golden")
GOLDEN = os.path.join(GOLDEN_DIR, "golden.json")
INTENDED = os.path.join(ROOT, "regress", "intended_changes.json")
OUT_DIR = os.path.join(ROOT, "data", "regress")
HISTORY = os.path.join(OUT_DIR, "history.csv")
XLS_DIR = os.path.join(OUT_DIR, "RegressionExcels")
DRIVE_XLS_DIR = "G:/My Drive/DOA_AI/RegressionExcels"   # Google Drive for desktop: each Excel is copied here too
# The inputs a run reads, hashed so a change can be traced to its cause
INPUT_GLOBS = ("src/**/*.py", "src/**/*.json", "src/config/*.yaml", "deck/eval_150.py", "deck/doa_scenes.py",
               "data/weights/*.pt", "data/weights/*.json")
FIELDS = {"Rms_GOSPA_deg": lambda m: m["gospa"],           # the fields judged per algorithm (lower is better)
          "NMAP_Percent": lambda m: 100.0 - m["map_pct"],
          "MD_Percent": lambda m: m["md_pct"],
          "Rms_DfErr_Detected_deg": lambda m: m["rms_detected"]}
CHANGED_FIELD = "Changed_Scenes"
# Hof's RegressionExcel layout and styles (cHHTest constructor, cExcelWriter)
XLS_START_ROW, XLS_START_COL, XLS_GAP_IN_COLS = 1, 1, 1
XLS_X_LABEL, XLS_Y_LABEL = "Measurements", "Results"
XLS_RESULTS_VALUES = ("Results", "BaseResults", "lowerTh", "upperTh")
XLS_ERR_VALUES = ("ErrorPercent", "ErrorLowerTh_Percent", "ErrorUpperTh_Percent")
XLS_PASSFAIL = "Pass/Fail"
XLS_FONT_SIZE = 12
XLS_HEADER_RGB = "9D9DF9"                                  # Bold_and_blue: [157,157,249]
XLS_SCALE_RGB = ("63BE7B", "FFEB84", "F8696B")             # 'LowGreen': green, yellow, red
XLS_STATUS_RGB = {"Pass": ("C6EFCE", "006100"),            # 'PassFail': Excel's Good / Neutral / Bad styles
                  "Improved": ("FFEB9C", "9C6500"), "Fail": ("FFC7CE", "9C0006")}
XLS_DEFAULT_ZEROS_AFTER_POINT, XLS_MAX_DIGITS_AFTER_ZERO = 3, 5   # Excel_number_formatting
XLS_SHEET_NAME_MAX = 31


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def inputs():
    files = sorted({p.replace("\\", "/") for g in INPUT_GLOBS for p in glob.glob(g, recursive=True)})
    return {p: sha(p) for p in files if not p.endswith(("_log.json",))}


def git_state():
    run = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_files": [l[3:] for l in run("status", "--porcelain").splitlines() if l and not l.startswith("??")]}


def hof_time(t):
    """cTime.Get_time_now_string: the datetime's default text with '-', ' ' and ':' turned into '_'."""
    return t.strftime("%d_%b_%Y_%H_%M_%S")


# ---------------------------------------------------------------- the control Excel
def norm(s):
    """A column name in any spelling (Synth→Synth, Synth->Synth, SynthToSynth) as one key."""
    return re.sub(r"[^a-z0-9]", "", str(s).replace("\u2192", "to").replace("->", "to").lower())


def read_control(path):
    """The enabled tests (Sheet1) and the algorithm list (Algorithms) of a control Excel, as Hof reads its tests."""
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)

    def rows(sheet):
        it = wb[sheet].iter_rows(values_only=True)
        head = [str(h).strip() if h is not None else "" for h in next(it)]
        return [dict(zip(head, r)) for r in it if any(v not in (None, "") for v in r)]
    tests_x, algs_x = rows(TESTS_SHEET), rows(ALGS_SHEET)
    wb.close()
    tests = []
    for t in tests_x:
        if not int(t.get("Test_enable") or 0):
            continue
        name = str(t["testRowName"]).strip()
        if len(name) > XLS_SHEET_NAME_MAX or re.search(r"[\[\]:*?/\\]", name):
            raise ValueError(f"testRowName {name!r} must be an Excel sheet name "
                             f"(at most {XLS_SHEET_NAME_MAX} characters, none of []:*?/\\)")
        num = lambda k, d: d if t.get(k) in (None, "") else float(t[k])
        tests.append({"name": name, "group": str(t.get("testGroupName") or ""), "scenario": str(t["scenario"]).strip(),
                      "column": str(t["column"]).strip(), "n": int(t["nScenes"]),
                      "algorithms": [a.strip() for a in str(t.get("algorithms") or "").split(",") if a.strip()],
                      "lo": num("errLowerTh_Percent", DEF_ERR_LOWER_TH_PCT),
                      "hi": num("errUpperTh_Percent", DEF_ERR_UPPER_TH_PCT),
                      "est_tol": num("estTol_deg", DEF_EST_TOL_DEG), "notes": str(t.get("notes") or "")})
    names = [t["name"] for t in tests]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"testRowName repeated in the control Excel: {dup}")
    algs = [{"name": str(a["algorithm"]).strip(), "enable": bool(int(a.get("Algorithm_enable") or 0)),
             "covers": str(a.get("covers") or "")} for a in algs_x if a.get("algorithm")]
    known = {a["name"] for a in algs}
    for t in tests:                                             # a misspelt name would leave the test judging nothing
        unknown = [a for a in t["algorithms"] if a not in known]
        if unknown:
            raise ValueError(f"test {t['name']}: algorithms {unknown} are not in the {ALGS_SHEET} sheet")
    return tests, algs


# ---------------------------------------------------------------- the run
def cell_metrics(ests, gts):
    """The bench's cell metrics from per-scene estimates and truths, scored as eval_150 scores a cell."""
    import numpy as np
    from deck.doa_scenes import score_scene, gospa_sets, mean_angle_precision
    det, miss, n_gt, maps, gos = [], 0, 0, [], []
    for e, gt in zip(ests, gts):
        e, gt = np.asarray(e, float), np.asarray(gt, float)
        e = e[np.isfinite(e)]                                   # a NaN angle is no estimate (the scorer rejects it)
        d, m, ng, eall = score_scene(e, gt)
        det += list(d); miss += m; n_gt += ng
        maps.append(mean_angle_precision(eall)); gos.append(gospa_sets(e, gt))
    return {"gospa": float(np.sqrt(np.mean(np.square(gos)))), "map_pct": 100 * float(np.mean(maps)),
            "md_pct": 100 * miss / max(n_gt, 1),
            "rms_detected": float(np.sqrt(np.mean(np.square(det)))) if det else float("nan")}


def run_suite(tests, algs, control):
    """The bench's estimate() on every cell the enabled tests use (each cell once, at the most scenes asked)."""
    import numpy as np
    t0 = time.time()
    n_max = max(t["n"] for t in tests)
    argv, sys.argv = sys.argv, [sys.argv[0], str(n_max)]      # eval_150 parses its argv at import
    try:
        import torch
        torch.set_num_threads(REGRESS_THREADS)
        import deck.eval_150 as E
    finally:
        sys.argv = argv
    t_load = time.time() - t0
    cols = {norm(c[0]): c for c in E.COLUMNS}
    cells = {}                                                  # key -> [scenario, column, domain, scenes]
    for t in tests:
        scen, col = t["scenario"].lower(), cols.get(norm(t["column"]))
        if scen not in E.SCEN:
            raise ValueError(f"test {t['name']}: scenario {t['scenario']!r} is not one of {list(E.SCEN)}")
        if col is None:
            raise ValueError(f"test {t['name']}: column {t['column']!r} is not one of {[c[0] for c in E.COLUMNS]}")
        t["key"] = f"{scen}|{col[0]}"
        c = cells.setdefault(t["key"], [scen, col[0], col[1], 0])
        c[3] = max(c[3], t["n"])
    est_all, cell_m, secs = {}, {}, []
    for key, (scen, cname, dom, n) in cells.items():
        per = {"gt": [], "snr": []}
        for gt, x, snr in E.cell_scenes(scen, cname, n):
            ts = time.perf_counter()
            o = E.estimate(x, len(gt), dom)
            secs.append(time.perf_counter() - ts)
            per["gt"].append([float(v) for v in np.atleast_1d(gt)])
            per["snr"].append(float(snr))
            for m, e in o.items():
                if m.startswith("_"):                              # estimate()'s private keys are not rows
                    continue
                per.setdefault(m, []).append([float(v) for v in np.sort(np.atleast_1d(np.asarray(e, float)))])
        est_all[key] = per
        cell_m[key] = {m: cell_metrics(v, per["gt"]) for m, v in per.items() if m not in ("gt", "snr")}
        print(f"  {key:28s} {n} scenes | {time.time() - t0:.0f} s", flush=True)
    return {"created": datetime.datetime.now().isoformat(timespec="seconds"), "threads": REGRESS_THREADS,
            "device": "cpu", "git": git_state(), "inputs": inputs(), "control": os.path.relpath(control, ROOT).replace("\\", "/"),
            "tests": tests, "algorithms": algs,
            "rows": sorted({m for c in cell_m.values() for m in c}), "cells": cell_m, "estimates": est_all,
            "runtime": {"load_s": round(t_load, 2), "scene_mean_s": round(float(np.mean(secs)), 4),
                        "total_s": round(time.time() - t0, 1)},
            "bench_meta": {"lp_estimator": getattr(E, "LP_ESTIMATOR", None), "pair_lambda": E.PAIR_LAMBDA,
                           "lambda_model": getattr(E.HOF["mfocuss"], "lambda_model", None)}}


# ---------------------------------------------------------------- the comparison
def load_intended():
    if not os.path.exists(INTENDED):
        return {"changes": []}
    return json.load(open(INTENDED, encoding="utf-8"))


def hof_status(res, base, lo, hi):
    """One field as cHHTest.Analyze_regression judges it: (lowerTh, upperTh, error %, Pass | Improved | Fail).
    A NaN baseline (no detected source) passes only a NaN result."""
    if base != base:
        ok = res != res
        return None, None, (0.0 if ok else None), ("Pass" if ok else "Fail")
    low, up = base * (1 + lo / 100), base * (1 + hi / 100)
    if res != res:
        return low, up, None, "Fail"
    err = res if base == 0 else (res - base) / base           # Hof: the error is the value itself on a zero baseline
    status = "Pass" if low <= res <= up else ("Improved" if res < low else "Fail")
    return low, up, err * 100, status


def compare(run, gold, intended):
    """Each enabled test judged field by field (Hof's rule); each changed algorithm INTENDED or UNEXPECTED."""
    import numpy as np
    open_changes = [c for c in intended["changes"] if not c.get("absorbed_by")]
    intended_rows = {r: c["id"] for c in open_changes for r in c["rows"]}
    listed = {a["name"] for a in run["algorithms"]}
    enabled = [a["name"] for a in run["algorithms"] if a["enable"]]
    rows_now, rows_gold = set(run["rows"]), set(gold["rows"])
    label = lambda m: {"status": "INTENDED" if m in intended_rows else "UNEXPECTED", "change_id": intended_rows.get(m)}
    rep = {"golden_created": gold["created"], "golden_commit": gold["git"]["commit"], "tests": [], "algorithms": {},
           "inputs_changed": sorted(k for k in set(run["inputs"]) | set(gold["inputs"])
                                    if run["inputs"].get(k) != gold["inputs"].get(k))}
    for m in sorted(rows_now - listed):
        rep["algorithms"][m] = {"what": "the bench produces it; the control Excel does not list it", **label(m)}
    for m in sorted(set(enabled) - rows_now):
        rep["algorithms"][m] = {"what": "enabled in the control Excel; the bench does not produce it", **label(m)}
    for m in sorted((rows_now & listed) - rows_gold):
        rep["algorithms"][m] = {"what": "not in the golden (a new row)", **label(m)}
    for t in run["tests"]:
        key, n = t["key"], t["n"]
        g, r = gold["estimates"].get(key), run["estimates"][key]
        T = {"name": t["name"], "group": t["group"], "key": key, "n": n, "notes": t["notes"], "fields": [],
             "changed": {}, "status": None, "scenes_differ": False}
        rep["tests"].append(T)
        if g is None or len(g["gt"]) < n:
            T["verdict"] = "NO_BASELINE"
            continue
        T["scenes_differ"] = g["gt"][:n] != r["gt"][:n] or g["snr"][:n] != r["snr"][:n]
        whole = len(g["gt"]) == n                  # then the golden's own metrics, scored when it was stored, apply
        for m in (t["algorithms"] or enabled):
            if m not in rows_now or m not in rows_gold:
                continue                           # reported in rep["algorithms"]
            ga, ra = g[m][:n], r[m][:n]
            moved = sum(len(a) != len(b) or not np.allclose(a, b, rtol=0, atol=t["est_tol"], equal_nan=True)
                        for a, b in zip(ga, ra))                       # NaN against a number counts as moved
            gm = gold["cells"][key][m] if whole else cell_metrics(ga, g["gt"][:n])
            rm = cell_metrics(ra, r["gt"][:n])
            rows = [(f, fn(rm), fn(gm)) for f, fn in FIELDS.items()] + [(CHANGED_FIELD, float(moved), 0.0)]
            for f, res, base in rows:
                low, up, err, st = hof_status(res, base, t["lo"], t["hi"])
                T["fields"].append({"algorithm": m, "field": f, "result": res, "base": base, "lowerTh": low,
                                    "upperTh": up, "err_pct": err, "lo_pct": t["lo"], "hi_pct": t["hi"], "status": st})
            if any(fl["status"] != "Pass" for fl in T["fields"] if fl["algorithm"] == m):
                T["changed"][m] = {"scenes": moved, **label(m)}
        T["status"] = "Pass" if all(fl["status"] == "Pass" for fl in T["fields"]) else "Fail"    # Hof's per-test rule
        T["verdict"] = ("UNEXPECTED" if T["scenes_differ"] or any(v["status"] == "UNEXPECTED" for v in T["changed"].values())
                        else "INTENDED" if T["changed"] else "PASS")
    verdicts = [T["verdict"] for T in rep["tests"]]
    alg_status = [v["status"] for v in rep["algorithms"].values()]
    if all(v == "NO_BASELINE" for v in verdicts):
        rep["verdict"] = "NO_GOLDEN"
    elif "UNEXPECTED" in verdicts or "UNEXPECTED" in alg_status:
        rep["verdict"] = "UNEXPECTED"
    else:
        rep["verdict"] = "INTENDED" if "INTENDED" in verdicts or alg_status else "PASS"
    rep["unjudged"] = [T["name"] for T in rep["tests"] if T["verdict"] == "NO_BASELINE"]
    ratio = run["runtime"]["scene_mean_s"] / max(gold["runtime"]["scene_mean_s"], 1e-9)
    rep["runtime"] = {"golden_scene_s": gold["runtime"]["scene_mean_s"], "now_scene_s": run["runtime"]["scene_mean_s"],
                      "ratio": round(ratio, 3), "slower": ratio > RUNTIME_WARN}
    rep["open_changes"] = open_changes
    return rep


# ---------------------------------------------------------------- the regression Excel (Hof's format)
def number_format(vals):
    """cExcelWriter.Excel_number_formatting: '0.' and one zero more than the decimals the block needs, at most 3."""
    for k in range(XLS_MAX_DIGITS_AFTER_ZERO + 1):
        if all(v == v and ((v % 1) * 10 ** k) % 1 == 0 for v in vals):
            z = k + 1
            break
    else:
        z = XLS_DEFAULT_ZEROS_AFTER_POINT
    return "0." + "0" * min(z, XLS_DEFAULT_ZEROS_AFTER_POINT)


def verdict_text(rep):
    """The overall verdict, with the tests the golden could not judge (they would hide behind a PASS)."""
    n = len(rep.get("unjudged", []))
    if not n or rep["verdict"] == "NO_GOLDEN":
        return rep["verdict"]
    return f"{rep['verdict']} ({n} test{'s' if n > 1 else ''} without a baseline: {', '.join(rep['unjudged'])})"


def change_text(ch):
    if not ch:
        return ""
    return f"Intended: {ch['change_id']}" if ch["status"] == "INTENDED" else "Unexpected"


def write_regression_excel(rep, path):
    """Hof's RegressionExcel: per judged test a sheet (cHHTest.Write_test_to_excel), then Summary
    (Write_summary_to_excel); cells, labels, styles and number formats as cExcelWriter writes them."""
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.formatting.rule import ColorScaleRule, CellIsRule
    from openpyxl.utils import get_column_letter as col
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    big_bold = Font(bold=True, size=XLS_FONT_SIZE)
    blue = PatternFill("solid", start_color=XLS_HEADER_RGB, end_color=XLS_HEADER_RGB)

    def title(ws, r, c, v):                                    # Bold_and_blue
        cell = ws.cell(r, c, v)
        cell.font, cell.fill = big_bold, blue

    def bold(ws, r, c, v):                                     # Bold
        ws.cell(r, c, v).font = big_bold

    def data_block(ws, r0, c0, mat):          # Write_data_table_to_excel with 'Row:LowGreen' + Excel_number_formatting
        fmt = number_format([v for row in mat for v in row if v is not None])
        g, y, red = XLS_SCALE_RGB
        for i, row in enumerate(mat):
            for j, v in enumerate(row):
                cell = ws.cell(r0 + i, c0 + j, None if v is None or v != v else v)
                cell.number_format = fmt
            ws.conditional_formatting.add(
                f"{col(c0)}{r0 + i}:{col(c0 + len(row) - 1)}{r0 + i}",
                ColorScaleRule(start_type="min", start_color=g, mid_type="percentile", mid_value=50, mid_color=y,
                               end_type="max", end_color=red))
        return c0 + len(mat[0]) + XLS_GAP_IN_COLS

    def status_block(ws, r0, c0, values):                      # 'Col:PassFail'
        for i, v in enumerate(values):
            ws.cell(r0 + i, c0, v)
        rng = f"{col(c0)}{r0}:{col(c0)}{r0 + max(len(values), 1) - 1}"
        for word, (fill, font) in XLS_STATUS_RGB.items():
            ws.conditional_formatting.add(rng, CellIsRule(
                operator="equal", formula=[f'"{word}"'], font=Font(color=font),
                fill=PatternFill("solid", start_color=fill, end_color=fill)))
        return c0 + 1 + XLS_GAP_IN_COLS

    def finish(ws):                                            # Excel_auto_fit_columns + centred cells
        for column in ws.iter_cols():
            width = max((len(str(c.value)) for c in column if c.value is not None), default=0)
            ws.column_dimensions[column[0].column_letter].width = width + 3
            for c in column:
                c.alignment = Alignment(horizontal="center")
        ws.sheet_view.rightToLeft = False                     # Excel_left_to_right

    r_head = XLS_START_ROW + 1                                 # Write_first_field_column_to_excel: one row down
    for T in rep["tests"]:
        if T["verdict"] == "NO_BASELINE" or not T["fields"]:
            continue
        ws = wb.create_sheet(T["name"])
        F = T["fields"]
        title(ws, r_head, XLS_START_COL, XLS_Y_LABEL)
        for i, fl in enumerate(F):
            bold(ws, r_head + 1 + i, XLS_START_COL, f"{fl['algorithm']} | {fl['field']}")
        c = XLS_START_COL + 1
        title(ws, r_head - 1, c, XLS_X_LABEL)                  # Write_second_field_to_excel: label above the values
        for j, h in enumerate(XLS_RESULTS_VALUES):
            bold(ws, r_head, c + j, h)
        c = data_block(ws, r_head + 1, c, [[fl["result"], fl["base"], fl["lowerTh"], fl["upperTh"]] for fl in F])
        for j, h in enumerate(XLS_ERR_VALUES):
            bold(ws, r_head, c + j, h)
        c = data_block(ws, r_head + 1, c, [[fl["err_pct"], fl["lo_pct"], fl["hi_pct"]] for fl in F])
        bold(ws, r_head, c, XLS_PASSFAIL)
        c = status_block(ws, r_head + 1, c, [fl["status"] for fl in F])
        bold(ws, r_head, c, "Change")                          # this harness: the registered-change label
        for i, fl in enumerate(F):
            ws.cell(r_head + 1 + i, c, change_text(T["changed"].get(fl["algorithm"])) if fl["status"] != "Pass" else "")
        finish(ws)
    ws = wb.create_sheet("Summary")
    title(ws, r_head, XLS_START_COL, "Tests")
    for i, T in enumerate(rep["tests"]):
        bold(ws, r_head + 1 + i, XLS_START_COL, T["name"])
    bold(ws, r_head, XLS_START_COL + 1, XLS_PASSFAIL)
    c = status_block(ws, r_head + 1, XLS_START_COL + 1, [T["status"] for T in rep["tests"]])
    title(ws, r_head - 1, c, f"Overall: {verdict_text(rep)}")  # this harness: the verdict block
    for j, h in enumerate(("Verdict", "Changed algorithms", "Scenes", "testGroupName")):
        bold(ws, r_head, c + j, h)
    for i, T in enumerate(rep["tests"]):
        changed = ", ".join(f"{m} ({change_text(v)})" for m, v in T["changed"].items())
        verdict = T["verdict"] + (" (scenes differ)" if T["scenes_differ"] else "")
        for j, v in enumerate((verdict, changed, T["n"], T["group"])):
            ws.cell(r_head + 1 + i, c + j, v)
    r = r_head + len(rep["tests"]) + 2
    for m, v in rep["algorithms"].items():                     # algorithms gained or lost
        ws.cell(r, XLS_START_COL, m).font = big_bold
        ws.cell(r, XLS_START_COL + 1, f"{v['what']}: {change_text(v)}")
        r += 1
    finish(ws)
    wb.active = wb.sheetnames.index("Summary")                 # Hof opens the workbook on its Summary sheet
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wb.save(path)
    return path


# ---------------------------------------------------------------- the Markdown report
def fmt(v):
    return "—" if v is None or v != v else f"{v:.4g}"


def markdown(rep, run, xls, drive):
    L = [f"# DUNCS regression — {run['created']}", "",
         f"**Verdict: {verdict_text(rep)}**  (golden {rep['golden_created']}, commit {rep['golden_commit'][:8]}; "
         f"now {run['git']['commit'][:8]} on {run['git']['branch']}, {len(run['git']['dirty_files'])} uncommitted files)",
         "", f"- Control Excel: `{run['control']}`", f"- Regression Excel: `{xls}`",
         f"- Copy on Google Drive: `{drive}`", "", "## Tests", "",
         "| test | cell | scenes | Pass/Fail (Hof) | verdict | changed algorithms |", "|---|---|---|---|---|---|"]
    for T in rep["tests"]:
        ch = ", ".join(f"{m} ({change_text(v)})" for m, v in T["changed"].items()) or "—"
        verdict = T["verdict"] + (" (scenes differ)" if T["scenes_differ"] else "")
        L.append(f"| {T['name']} | {T['key'].replace('|', ' · ')} | {T['n']} | {T['status'] or '—'} | {verdict} | {ch} |")
    if rep["algorithms"]:
        L += ["", "## Algorithms gained or lost", ""]
        L += [f"- **{m}**: {v['what']} — {change_text(v)}" for m, v in rep["algorithms"].items()]
    L += ["", "## Inputs that changed since the golden", ""]
    L += [f"- `{p}`" for p in rep["inputs_changed"]] or ["- none"]
    for T in rep["tests"]:
        bad = [fl for fl in T["fields"] if fl["status"] != "Pass"]
        if not bad:
            continue
        L += ["", f"### {T['name']} — {T['verdict']}", "",
              "| algorithm | field | golden → now | error % | status | change |", "|---|---|---|---|---|---|"]
        for fl in bad:
            L.append(f"| {fl['algorithm']} | {fl['field']} | {fmt(fl['base'])} → {fmt(fl['result'])} | "
                     f"{fmt(fl['err_pct'])} | {fl['status']} | {change_text(T['changed'].get(fl['algorithm']))} |")
    r = rep["runtime"]
    L += ["", "## Runtime", "", f"- {r['now_scene_s']:.3f} s per scene now, {r['golden_scene_s']:.3f} s in the golden "
          f"(×{r['ratio']:.2f}{', SLOWER' if r['slower'] else ''}; information only)."]
    if rep["open_changes"]:
        L += ["", "## Registered changes (not yet in a golden)", ""]
        L += [f"- `{c['id']}` ({c['date']}): {c['note']} — rows: {', '.join(c['rows'])}" for c in rep["open_changes"]]
    L += ["", f"CPU, {run['threads']} threads. Thresholds and estimate tolerances per test: the control Excel."]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- commands
def control_tests(args):
    tests, algs = read_control(args.control)
    if not tests:
        raise ValueError(f"no test is enabled in {args.control}")
    if args.n:                                                 # testing only (with --scratch)
        for t in tests:
            t["n"] = args.n
    return tests, algs


def cmd_run(args):
    os.makedirs(os.path.join(OUT_DIR, "runs"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "reports"), exist_ok=True)
    now = datetime.datetime.now()
    stamp = now.strftime("%Y%m%d_%H%M%S")

    def error():
        tb = traceback.format_exc()
        open(os.path.join(OUT_DIR, "reports", f"report_{stamp}.md"), "w", encoding="utf-8").write(
            f"# DUNCS regression — {stamp}\n\n**Verdict: ERROR**\n\n```\n{tb}\n```\n")
        history(stamp, "ERROR", "", tb.strip().splitlines()[-1])
        print(tb, flush=True)
        return 3
    try:
        run = run_suite(*control_tests(args), args.control)
    except Exception:
        return error()
    json.dump(run, open(os.path.join(OUT_DIR, "runs", f"run_{stamp}.json"), "w", encoding="utf-8"))
    if not os.path.exists(GOLDEN):
        msg = ("No golden yet: nothing to compare with. When the repo is approved, store it with "
               "`python regress/regress.py golden --approve --note ...`.")
        open(os.path.join(OUT_DIR, "reports", f"report_{stamp}.md"), "w", encoding="utf-8").write(
            f"# DUNCS regression — {run['created']}\n\n**Verdict: NO_GOLDEN**\n\n{msg}\n")
        history(stamp, "NO_GOLDEN", run["git"]["commit"], "")
        print(f"NO_GOLDEN | run saved ({run['runtime']['total_s']} s) | {msg}", flush=True)
        return 2
    try:
        rep = compare(run, json.load(open(GOLDEN, encoding="utf-8")), load_intended())
    except Exception:
        return error()
    xls_path = os.path.join(XLS_DIR, f"RegressionExcel{SPLITTER}{args.version}{SPLITTER}{hof_time(now)}.xlsx")
    try:
        xls = os.path.relpath(write_regression_excel(rep, xls_path), ROOT).replace("\\", "/")
        drive = copy_to_drive(xls_path)
    except Exception as e:                                     # e.g. an older one open in Excel: keep the verdict
        xls, drive = f"not written ({type(e).__name__}: {e})", "not copied (no Excel)"
    md = markdown(rep, run, xls, drive)
    open(os.path.join(OUT_DIR, "reports", f"report_{stamp}.md"), "w", encoding="utf-8").write(md)
    json.dump(rep, open(os.path.join(OUT_DIR, "reports", f"report_{stamp}.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(OUT_DIR, "LATEST.md"), "w", encoding="utf-8").write(md)
    detail = ";".join(f"{T['name']}:{T['verdict']}" for T in rep["tests"] if T["verdict"] != "PASS")
    history(stamp, rep["verdict"], run["git"]["commit"], detail)
    print(md if not args.nightly else
          f"{verdict_text(rep)} | report {OUT_DIR}/reports/report_{stamp}.md | {xls} | drive {drive}", flush=True)
    return {"PASS": 0, "INTENDED": 0, "NO_GOLDEN": 2}.get(rep["verdict"], 1)


def copy_to_drive(xls_path):
    """Copy the Regression Excel to the user's Google Drive folder; returns the copy's path or why it was not copied."""
    try:
        os.makedirs(DRIVE_XLS_DIR, exist_ok=True)
        return shutil.copy2(xls_path, DRIVE_XLS_DIR).replace("\\", "/")
    except OSError as e:                                       # e.g. Google Drive not running (no G:)
        return f"not copied ({type(e).__name__}: {e})"


def history(stamp, verdict, commit, detail):
    new = not os.path.exists(HISTORY)
    with open(HISTORY, "a", encoding="utf-8") as f:
        if new:
            f.write("stamp,verdict,commit,detail\n")
        detail = detail.replace('"', '""')                     # CSV quoting
        f.write(f"{stamp},{verdict},{commit[:8]},\"{detail}\"\n")


def cmd_golden(args):
    if not args.approve:
        print("The golden is stored only on the user's approval: add --approve (and --note).")
        return 2
    os.makedirs(os.path.join(GOLDEN_DIR, "archive"), exist_ok=True)
    run = run_suite(*control_tests(args), args.control)
    run["approved"] = {"note": args.note or "", "at": run["created"]}
    if os.path.exists(GOLDEN):
        old = json.load(open(GOLDEN, encoding="utf-8"))
        os.replace(GOLDEN, os.path.join(GOLDEN_DIR, "archive", f"golden_{old['created'].replace(':', '')}.json"))
    json.dump(run, open(GOLDEN, "w", encoding="utf-8"))
    reg = load_intended()
    for c in reg["changes"]:
        c.setdefault("absorbed_by", None)
        if not c["absorbed_by"]:
            c["absorbed_by"] = run["created"]           # its rows are now the golden's
    json.dump(reg, open(INTENDED, "w", encoding="utf-8"), indent=1)
    print(f"GOLDEN stored: {GOLDEN} | commit {run['git']['commit'][:8]} | {len(run['tests'])} tests, "
          f"{len(run['rows'])} rows | {run['runtime']['total_s']} s", flush=True)
    return 0


def cmd_intend(args):
    reg = load_intended()
    rows = [r.strip() for r in args.rows.split(",") if r.strip()]
    known = {a["name"] for a in read_control(args.control)[1]}
    for r in rows:
        if r not in known:
            print(f"warning: {r!r} is not in the control Excel's {ALGS_SHEET} sheet")
    reg["changes"].append({"id": args.id, "date": datetime.date.today().isoformat(), "note": args.note or "",
                           "rows": rows, "absorbed_by": None})
    json.dump(reg, open(INTENDED, "w", encoding="utf-8"), indent=1)
    print(f"registered {args.id}: {rows}")
    return 0


def cmd_compare(args):
    run = json.load(open(args.run, encoding="utf-8"))
    rep = compare(run, json.load(open(GOLDEN, encoding="utf-8")), load_intended())
    print(markdown(rep, run, "not written (compare)"))
    return {"PASS": 0, "INTENDED": 0, "NO_GOLDEN": 2}.get(rep["verdict"], 1)


def redirect(scratch):
    """Testing only: golden, register and outputs under `scratch`."""
    global GOLDEN_DIR, GOLDEN, INTENDED, OUT_DIR, HISTORY, XLS_DIR, DRIVE_XLS_DIR
    GOLDEN_DIR = os.path.join(scratch, "golden"); GOLDEN = os.path.join(GOLDEN_DIR, "golden.json")
    INTENDED = os.path.join(scratch, "intended_changes.json")
    OUT_DIR = os.path.join(scratch, "out"); HISTORY = os.path.join(OUT_DIR, "history.csv")
    XLS_DIR = os.path.join(OUT_DIR, "RegressionExcels"); DRIVE_XLS_DIR = os.path.join(scratch, "drive")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--control", default=CONTROL_XLSX, help="the control Excel (default: %(default)s)")
    ap.add_argument("--version", default=REGRESSION_VERSION, help="the regression version in the output file names")
    ap.add_argument("--scratch", help="testing only: keep golden, register and outputs in this folder")
    ap.add_argument("--n", type=int, help="testing only (with --scratch): scenes per test")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--nightly", action="store_true")
    p = sub.add_parser("golden"); p.add_argument("--approve", action="store_true"); p.add_argument("--note")
    p = sub.add_parser("intend"); p.add_argument("--id", required=True); p.add_argument("--rows", required=True)
    p.add_argument("--note")
    p = sub.add_parser("compare"); p.add_argument("run")
    a = ap.parse_args()
    if a.scratch:
        redirect(a.scratch)
    elif a.n:
        raise SystemExit("--n is for tests only (with --scratch): the golden's scene counts come from the control Excel")
    return {"run": cmd_run, "golden": cmd_golden, "intend": cmd_intend, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
