# Nightly regression check

A short, CPU-only run of the bench (`deck/eval_150.py`'s `estimate()`), driven by a control Excel.
It is compared with a **golden** run stored when the repo is approved.

## The tests: `Excel_Params_DUNCS_Regression.xlsx`

The layout of Hof's control Excels (`Excel_core_wrapper`):

| Sheet | One row per | Columns |
|---|---|---|
| `Sheet1` | test | `Test_enable`, `testGroupName`, `testRowName`, `scenario`, `column`, `nScenes`, `algorithms` (empty = every enabled one), `errLowerTh_Percent`, `errUpperTh_Percent`, `estTol_deg`, `notes` |
| `Algorithms` | bench row | `Algorithm_enable`, `algorithm`, `covers` |

- A test is one bench cell: a scenario × a train→test column, on its first `nScenes` scenes.
- `testRowName` is also the sheet name in the output Excel (at most 31 characters).
- A new test, or more scenes than the golden holds, is NO_BASELINE until the next approved golden.

## Commands

| Step | Command |
|---|---|
| Store the golden (only after the user approves the repo) | `python regress/regress.py golden --approve --note "why"` |
| Register a designed change before its run | `python regress/regress.py intend --id <id> --rows "Row A,Row B" --note "what"` |
| Run and compare (the nightly task runs this) | `python regress/regress.py run` |
| Use another control Excel | `python regress/regress.py --control <path.xlsx> run` |
| Install the nightly task (02:30) | `powershell -ExecutionPolicy Bypass -File regress\install_nightly.ps1` |

## What a run judges

Per test and algorithm, five fields; lower is better, as in Hof's `NCAP_Percent`:

| Field | Meaning |
|---|---|
| `Rms_GOSPA_deg` | RMS over scenes of the per-scene GOSPA |
| `NMAP_Percent` | 100 − MAP % |
| `MD_Percent` | missed sources, % of the truths |
| `Rms_DfErr_Detected_deg` | RMS error of the detected sources |
| `Changed_Scenes` | scenes whose estimates moved by more than `estTol_deg` (golden 0) |

- Each field is judged as in Hof's `cHHTest.Analyze_regression`:
  - **Pass**: inside [base·(1 + lo/100), base·(1 + hi/100)].
  - **Improved**: below that range.
  - **Fail**: above it.
- A test is Pass when all its fields are.
- The thresholds default to ±0.01 %. Hof's defaults are −5 / +1 %, but this run repeats exactly.
- The inputs (code, configs, weights) are hashed, so a change points at its cause.
- Runtime is shown for information only.

## Outputs

| File | What it holds |
|---|---|
| `data/regress/RegressionExcels/RegressionExcel__Base__<time>.xlsx` | Hof's RegressionExcel format: one sheet per test (Results · ErrorPercent · Pass/Fail blocks, plus a Change column) and a Summary sheet (Tests · Pass/Fail, plus the Verdict block) |
| `G:/My Drive/DOA_AI/RegressionExcels/` | a copy of each Excel on Google Drive (`DRIVE_XLS_DIR`); a failed copy is noted in the report, the verdict is unchanged |
| `data/regress/LATEST.md` | the latest report in Markdown |
| `data/regress/history.csv` | one line per run |

## Verdicts

| Verdict | Meaning | Exit code |
|---|---|---|
| PASS | nothing changed | 0 |
| INTENDED | only registered algorithms changed; their fields show what the change did | 0 |
| UNEXPECTED | an unregistered algorithm changed, the scenes changed, or an algorithm appeared or vanished | 1 |
| NO_GOLDEN | no golden stored yet, or no test it can judge | 2 |
| ERROR | the run crashed; the report holds the traceback | 3 |

Storing a new golden archives the old one in `regress/golden/archive/` and marks the registered changes absorbed.
