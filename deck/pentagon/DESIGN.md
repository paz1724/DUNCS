# Pentagon or ULA3: approved design (Task 81)

## The request, in the user's words

- 2026-12-28: "I added pentagon omni antenna pattern to: C:\GitHub\Hof\Auxiliary\Data\AntPatternProcessedData\Final that means that if we
  choose this antenna pattern then the elemnts are formed in a pentagon shape and the df range is [-180,180] aswritten in
  cArray.Update_derivative_Pentagon / make the same performance research you did on the ula3, now on pentagon and cpmpare the results in
  a dditional tables for this comparison, because we want to check if we should switch to pentagon from ula3 / update all the decks and
  presentations and guis / coordinate the agents/sub agents and sessions/sub sessions as optimal as you think best for this big task"
- 2026-12-29, after reading this design: "yes, build the pentagon comparison as described, in a fresh session".

## What to run

| Part | Arrays | Methods | Purpose |
|---|---|---|---|
| A. 150 MHz, the bench's own front scenes (same seeds) | pentagon, against the stored ULA3 numbers | all bench rows | which array is more accurate |
| B. 150 MHz, full circle +-180 deg | pentagon | all bench rows | what the pentagon gives in real use |
| C. 310 MHz, the front scenes | ULA3 and pentagon | classical, DoAFormer, DoAFormer-Lite | does the answer change with frequency |
| D. 30-1600 MHz | both | classical | run by the Hof session: only read its results |

- Part A changes only the array: sources within +-65 deg, search within +-70 deg, networks trained on the front as for ULA3.
- Part B trains the networks on the full circle, so they are separate networks from part A.
- ULA3's 150 MHz numbers are the published ones (`data/simulations/results/eval_150.json`). They are not rerun.
- SNR convention: as in the bench, at the reference element (element 3). Part D adds the "field" convention, where the gains count.
- Phase noise: Hof's own rule, frequency / 150 in degrees, clipped to 1-5 deg. That is 1 deg at 150 MHz and 2.07 deg at 310 MHz.
- Tables: GOSPA, MAP, RMS and missed detections with 95 % intervals. Plain metrics only, never counts of cells won or lost.
- Report the result per frequency. Do not hide a change of sign between 150 and 310 MHz in one average.

## Why frequency matters

Lowest possible error, 20 dB, 8 snapshots, sources within +-60 deg (`bound.py`; `bound_check.py` agrees by a second route):

| Frequency | One source: ULA3 / pentagon | 15-deg pair: ULA3 / pentagon |
|---|---|---|
| 150 MHz | 0.34 / 0.22 deg | 1.57 / 0.74 deg |
| 310 MHz | 0.16 / 0.21 deg | 0.44 / 0.63 deg |
| 500 MHz | 0.10 / 0.14 deg | 0.15 / 0.27 deg |

- No separate agent has checked these numbers yet. They are bounds, not results of an algorithm.

## Facts read from the files

- `Pentagon_Omni_{Low,Mid,High}_nMasts_{1,2}.mat`: 30-200, 200-700 and 700-1600 MHz, 10 MHz step, 3 deg azimuth, 37 elevations.
  - The horizon is elevation 90. At 150 MHz the pentagon is in Low, but ULA3 is in Mid (136-550 MHz).
- The elements form a regular pentagon with radius 1.28 m in Low and 0.64 m in Mid.
- `cArray.Update_derivative_Pentagon`: one array per station, range and focus grid +-180 deg, no guard, no cut outside the range.
- Hof fixed two faults at +-180 deg in `DOA1/Code/Classes/cArray.m`: peaks on both sides were not merged, and a peak on +-180 was lost.
  - Port these fixes. On 2026-12-29 they were not committed.
- Read `C:\GitHub\Hof\DOA1`. Do not use `PentagonFreeze`: it is another session's temporary copy.

## What changes in the code

1. **Export**: `deck/hof_steering_export.m` takes the array, the frequency and the span; the pentagon needs +-180 deg (today +-90).
2. **One array setting** (pattern file, frequency, source range, search range, full circle or not, result tag). The default is today's ULA3.
3. **Full circle.** These places assume the front today:
   - `deck/eval_150.py`: `FRONT`, `MG`, `CG`, `CONE_EDGE_DEG`, `drop_cone_edge`, `peaks`, `apart`, the ML-2D and refinement searches.
   - `deck/doa_scenes.py`: `draw_angles`, the clip of the echo angles, `detection_threshold`, `score_scene`, `gospa_sets`, `hof_score_scene`.
   - `deck/doa_scenes.py` `_apply_envelope_delay` uses ULA positions; a ring needs its own positions.
   - `src/methods_pack/hof_doa.py`: `focus_az_bound` 85, `_skip_edge_ml`, `_peaks`. There is no edge on a full circle.
   - `src/models_pack/doa_former.py`: the angle is tanh x 70 deg. A full circle needs a (cos, sin) output and an error that wraps.
   - `src/models_pack/doa_former_lite.py`: the sigma and the MAP search window. Also DU's prior search and SubspaceNet's grid.
   - `deck/retrain_150.py`, `deck/train_du_hof.py`, `deck/mf_lp_fit.py`: the training scenes.
   - `deck/explorer/engine.py`, `debug.py`, `pages.js`: the range, and texts that name +-70 deg.
4. **Fair tuning**: every array, range and frequency gets its own tuning by the same recipe, on tuning scenes, never on the bench scenes.
   - The pair lambda (3e-4), the lambda/p estimator, Lite's settings, DU, and the 60-deg refinement rule were all set on ULA3 at 150 MHz.

## Order and checks

1. Export the patterns → compare with Hof's own steering at random angles.
2. Add the setting → the regression passes, and every ULA3 number is identical.
3. Classical methods → `reference-check`: a separate agent replays our pentagon scenes through the user's `cArray`, scene by scene.
4. Tune, train, run the bench → `self-verify` on the numbers, and on the bound table above.
5. **Stop: send the user 3 sample slides and one sample view of the DoA Explorer.**
6. After the user approves → all decks (`deck/README.md` has the order) and the Explorer, then `gui-check`.

## Sessions, agents and time

- The Hof session ("Hof repo conversation restore") runs part D: 19 frequencies, bearings only.
  - Its summary will be `C:\GitHub\Hof\Auxiliary\Data\Classifiers\DFCompare\df_array_summary.json`. Ignore its `smoke_*` and `fast_*` files.
  - There a ULA3 station is two arrays covering 240 deg. The user chose that for Hof.
- Checking agents run on Sonnet. One verifier per change set.
- Training: about 1-2 hours per network and training set, from earlier runs. The bench took about an hour.
- Check the processor load first. Do not start DU training (CPU) beside the Hof runs; at most two GPU jobs at once.
- Never stop processes of the user or of other sessions. Never store a new regression golden without the user's approval.
- Do not overwrite a deck that is open (`~$` file beside it).
