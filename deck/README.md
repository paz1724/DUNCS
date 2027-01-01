# The decks: what to build, and in which order

All commands run from the repository root. Every deck is saved to `G:/My Drive/DOA_AI/`, and none is tracked in git.
For the CPU only: `CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=2`.

## Build order

| # | Command | Writes |
|---|---|---|
| 1 | `python deck/build_deck.py`, six times (see below) | `MFOCUSS_AI_Improvements*.pptx`, 6 decks |
| 2 | `python deck/build_compact_deck.py` | `MFOCUSS_AI_Improvements_Reworked.pptx` |
| 3 | `python deck/build_impl_deck.py` | `DOA_Algorithms_for_Implementation.pptx` |
| 4 | `python deck/build_algo_deck.py` | `DOA_Algorithms_Block_by_Block.pptx` |
| 5 | `python deck/build_swincaps_deck.py` | `DOA_AI_Design_SwinCaps.pptx` |
| 6 | `python deck/sanitize.py figs`, then `python deck/build_interview_deck.py` | `DOA_AI_Interview_Full.pptx`, `DOA_AI_Interview_Sanitized.pptx` |
| 7 | `python deck/build_student_deck.py` | `DOA_AI_Students.pptx`, `DOA_AI_Students_Lecture.pptx` |
| 7b | `python deck/build_presentation_deck.py` | `DOA_AI_Presentation.pptx` |
| 8 | `python deck/build_progress_deck.py` | `DOA_AI_Progress.pptx` |
| 9 | `python deck/build_improvements_doc.py`, last | `MFOCUSS_AI_Improvements_Combined.docx` |

- Since 2026-12-29 the user concentrates on `DOA_AI_Presentation.pptx`. Rebuild the other decks only when the user asks.

The six runs of step 1 set these variables:

| Deck | Variables |
|---|---|
| full, `_ReuseVsMultipath_V3`, `_Compact_Heatmap` | none; `OUT_V3=1`; `COMPACT_HM=1` |
| the same three as `_AllBullets` | the same, plus `BULLETS_ALL=1` |

- Leave `BULLETS_ALL` **unset** for the first three (`env -u BULLETS_ALL`). `BULLETS_ALL=0` also builds the bullet decks.

## What needs a rebuild

The builders import helpers from each other, so a change in one script can reach several decks. The numbers are the steps above.

| Changed file | Rebuild |
|---|---|
| `build_deck.py`, `doa_scenes.py`, `du_layer_sweep_plot.py`, `pptx_runs.py`, `prior_refine_example.py`, `du_prior_why.py`, `ml_refine_example.py`, `algo_deck_figures.py`, `eval_150.py` | all |
| `build_compact_deck.py` | 2 to 9 |
| `build_impl_deck.py` | 3, 5, 6, 7, 8 |
| `build_algo_deck.py` | 4 to 8 |
| `build_swincaps_deck.py` | 5, 8 |
| `swincaps_data.py`, `swincaps_pilot.py`, `interview_deep_data.py` | 5, 6, 7, 8 |
| `explorer/shots.py` | 5, 8 |
| `build_interview_deck.py`, the other `interview_*.py`, `sanitize.py` | 6, 7 |
| `build_student_deck.py`, `student_*.py` | 7, 7b |
| `build_presentation_deck.py`, `presentation_text.py` | 7b |
| `tasks.md`: a finished task | 3 (its task table) |
| A major step in the project | 8, after adding a dated batch in `build_progress_deck.py` |
| New numbers or a retrained network | first the inputs below, then all |

- When you are not sure, build all.
- Step 9 reads the finished decks of steps 1 and 2. Run it again after either of them.

## New numbers: refresh the inputs first

The builders read saved results, and they do not recompute them. Old inputs give a deck with old numbers.

1. The bench and its side checks: `eval_150.py`, then `eval_count.py`, `eval_real.py`, `hof_parity.py 20`, `ml_ap_check.py 20`, `music_filter_check.py`, `snr_convention_check.py`.
   - The bench takes about an hour. Start it only when the user asks for new numbers.
2. The plots: `df_error_plots.py`, `doa_plots_correct.py`, `doa_multipath_why.py`, then the renders:
   `matlab -batch "cd('C:\GitHub\DUNCS\deck'); render_doa_from_mat; render_mp_why"`.
3. The deck figures: `algo_deck_figures.py`, `prior_refine_example.py`, `du_prior_why.py`, `ml_refine_example.py`.
4. The design, interview and student decks' data, in this order: `interview_deep_data.py`, `swincaps_data.py`, `interview_primer_data.py`,
   `interview_crb_bins.py`, `interview_lite_ablate.py`.
5. After a retrained DU-MFOCUSS: `du_param_count.py`.
6. For `DOA_AI_Presentation.pptx`: `presentation_own.py`, `presentation_filter.py`, `presentation_fit.py`, `presentation_times.py`.
   - Run `presentation_times.py` on a free computer. Other programs make its times too long.

- This list covers the usual inputs. A single study has its own script; its result file has the same name.
- In `tasks.md`, a task's `Status:` starts with "Done" or "In progress". Other text stops every builder that reads it.

## Open decks

- `~$<name>` next to a deck means that the user has it open. Do not overwrite it.
- Steps 5, 6 and 7 then write a preview under `data/simulations/Plots/`. Step 8 does so only when saving fails.
- Step 1 then writes `<name>_2.pptx` next to it. Steps 2, 3 and 4 stop with an error.
- `DOAI_Status.pptx` belongs to the user. No script writes it.

## Checks

| Command | What it does |
|---|---|
| `python deck/tools/check_student_deck.py <deck.pptx>` | student decks and `DOA_AI_Presentation.pptx`: one legend, large names, overlaps, type size, links; exit code 1 on a finding |
| `python deck/tools/dump_student_deck.py self\|lecture <deck.pptx> <out.txt>` | a student deck as text with LaTeX, for a reader or a verifier; uses the last build's formula list |
| `python deck/tools/run_with_marker_check.py <script> [arguments]` | runs a figure script or a builder as usual, and lists markers drawn outside their axes |
| `python deck/tools/dump_deck.py <deck.pptx> <out.txt>` | any deck as plain text, tables included; equations are pictures and are only counted |
| `python deck/tools/quick_check_presentation.py [out.pptx page ...]` | `DOA_AI_Presentation`: all texts, symbols, slide plans and numeric checks in a minute; with pages such as `ml.why` it also draws them |
| `python deck/tools/dry_run_presentation.py <out.pptx>` | builds `DOA_AI_Presentation` with every slide function guarded, lists all errors in one run, and keeps the equations for `dump_student_deck.py presentation` |
| `python deck/tools/contact_sheet.py <folder> <out.png> <columns> <width> <n,n,...> <stem>` | rendered slides next to each other in one picture |

- Steps 6 and 7 stop when a plot in `Plots/algo` is newer than its public copy: run `python deck/sanitize.py figs` first.
- Do not start two builders in the same second. Both write to one LaTeX cache, and one may stop with a `PermissionError`.
- To see slides as pictures, use `render_slides.py` of the `design-presentation` skill.
