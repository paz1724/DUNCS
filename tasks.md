# DUNCS — Task List

## Task 1:
    - Go over the code
    - Study what the code does
    -  keep in your memory all the key details

## Task 2: Draw the antenna pattern from real experimental steering data

**Goal:** Training/eval samples should use the **measured** array response from the
experiment, not the ideal analytic ULA steering vector. Source data lives in the Hof
repo: `C:\GitHub\Hof\Auxiliary\Data\Steering\ULA3` (use the Hof repo as the data root —
"add `C:\GitHub\Hof\` to the path").

**Source data (verified):** `SteeringData_{Low,Mid,High}.mat`, each a `sSteering` struct
with fields `freq [415]`, `phi [120]` (azimuth, degrees), `A [5, 120, 415]` complex
(`[Nelements, Nazimuth, Nfreqs]`). N=5 matches the current DUNCS config. There is also a
combined `Processed/SteeringULA3.mat`.

**Current state:** Antenna-pattern support already exists and matches this exact format —
the gap is only that it points at a non-existent path:
- `src/config/simulation_config.py:33` — `antenna_pattern: bool = True` (already on).
- `src/config/simulation_config.py:34` and `src/system_model.py:88` — `antenna_pattern_file`
  defaults to `D:\HHData\...\ULA3\SteeringData_Low.mat`, which does **not** exist here.
- Loader: `src/system_model.py:165 load_antenna_pattern()` reads the `sSteering` struct
  (`freq`/`phi`/`A`); `src/steering_vector_generator.py:129 _generate_antenna_pattern_dict()`
  interpolates `A` over azimuth at the selected frequency to build the steering vector.

**To do:**
- `[ ]` Repoint `antenna_pattern_file` to `C:\GitHub\Hof\Auxiliary\Data\Steering\ULA3\SteeringData_Mid.mat`
  (choose Low/Mid/High deliberately — Mid is a reasonable default; decide and document).
- `[ ]` Verify the loader handles `freq`/`phi`/`A` from these files (shape `[5,120,415]`) and
  that azimuth interpolation covers the DoA range `[-70°, 70°]` (phi spans 120 points — confirm coverage).
- `[ ]` Note: loading a `.mat` in Python needs only the file path — **no `sys.path` change required**.
  The "add Hof to path" instruction is about the *data location*, not a Python import.
- `[ ]` Sanity-check: load the pattern, print `A.shape`, and compare an experimental steering
  vector vs. the analytic far-field one at a few angles (expect amplitude/phase ripple).
- `[ ]` Decide frequency selection for NarrowBand (currently uses the middle freq index,
  `steering_vector_generator.py:139`) — confirm that is the intended experiment frequency.

**Acceptance:** `create_dataset` produces samples whose steering matrix `A` comes from the
interpolated experimental pattern (verified by a load + shape + spot-check), with the config
pointing at the in-repo Hof ULA3 data.

Summary: Repointed `antenna_pattern_file` (config default + system_model fallback) from the
dead `D:\HHData\...` path to `C:\GitHub\Hof\Auxiliary\Data\Steering\ULA3\SteeringData_Mid.mat`
(Mid band 136-550 MHz). Verified the loader parses it (A[5,120,415]) and that sample
generation runs end-to-end with the measured pattern.
Status: Done

## Task 3: Validity tests — simulated vs field antenna pattern

**Goal:** Add tests that verify the antenna-pattern code path is valid, in **two flavors**
that are compared against each other:
- **Simulated** — analytic/ideal ULA steering (`antenna_pattern=False`).
- **Field** — measured ULA3 pattern loaded from the experiment (`antenna_pattern=True`,
  `SteeringData_Mid.mat`).

**Implemented:** `tests/test_antenna_pattern.py` (pytest). Covers:
- `[x]` Field pattern loads and matches format (A[5,120,415], freq 136-550, phi covers ±70°).
- `[x]` Steering-vector shapes match across flavors; all values finite.
- `[x]` **Comparison** — measured field pattern differs from the ideal model
  (phase/scale-invariant similarity computed per angle; asserts not identical, still correlated).
- `[x]` Sample generation runs for both flavors → valid `[N,T]` observations (parametrized).
- `[x]` Sample covariance is Hermitian-PSD for both flavors (parametrized).

**Acceptance:** `pytest tests/test_antenna_pattern.py -v` passes.

Status: Done

## Task 4: Quantify the ideal-vs-field antenna-pattern domain gap

**Goal:** Measure how much the measured field pattern degrades DoA estimation vs the ideal model.

**Method:** Trained DUNCS twice (ideal analytic steering vs field ULA3 Mid pattern), reduced
probe (15 epochs, 1600 train / 400 test, N=5 ULA, M=1, T=8, SNR=30), then cross-evaluated each
model on both held-out test sets + the ESPRIT baseline.

**Result (test RMSPE, rad):**

| trained \ eval | ideal | field |
|---|---|---|
| ideal | 0.0010 | 0.9022 (51.7°) |
| field | 0.0010 | 0.8906 (51.0°) |
| ESPRIT (classical) | 0.0011 | 0.9260 (53.1°) |

**Finding:** On ideal data everything is near-perfect; on the **field pattern DoA collapses (~0.9 rad
≈ 51°)** and retraining on field barely helps (0.89 vs 0.90).

**Root cause (corrected):** NOT a frequency / element-spacing problem. The recorded steering matrix is
a *complete calibrated manifold* (encodes true positions/spacing/coupling) — no physical geometry is
needed. The real issue is an asymmetry: the recorded manifold is used for **data generation only**,
while every **estimator searches the analytic ideal manifold** — `MUSIC.__set_search_grid_far_field`
builds its dictionary analytically (music.py:182-196, ignores `pattern_data`) and ESPRIT is
steering-free. Generation-manifold ≠ estimation-manifold ⇒ collapse. Fix = build the estimator's
steering dictionary directly from the recorded A. Caveat: reduced probe; field val-loss had plateaued.

Status: Done

## Task 5: Add code block-flow diagram to the presentation

**Goal:** A hierarchical "what each block does" walkthrough of the codebase — first slide highest
level, then dive into each big block.

**Implemented:** New "Code flow" section in `G:\My Drive\DUNCS\build_deck.py` →
`DUNCS_Presentation.pptx` (graphite theme), 5 slides:
- `[x]` 17 — Top-level architecture (entry points → SimulationRunner → Config · Data · Model · Training · Eval · Outputs).
- `[x]` 18 — ① Data generation (Samples → samples_creation/steering_vec → create_dataset → materialize → DataLoader).
- `[x]` 19 — ② Model (ModelGenerator → DUNCS.forward → get_learned_covariance → ADMM loop → subspace → DoA).
- `[x]` 20 — ③ Training (TrainingParams → train() loop → optimizer/scheduler → validate → best weights).
- `[x]` 21 — ④ Evaluation & outputs (evaluate_dnn_model + model_based + CRB → savemat → MATLAB plots).

Status: Done

## Task 6: Use the recorded steering matrix as the estimation manifold

The field-data collapse (Task 4) was a generation-vs-estimation manifold mismatch, not geometry.
`MUSIC.__set_search_grid_far_field` (music.py) now builds its dictionary from the recorded A (via
`system_model.steering_vec` → `pattern_data`) when an antenna pattern is loaded — **no element
positions needed; the recorded A is the manifold.**

**Verified (classical, no training; FIELD data, N=5 ULA, M=1, T=8, SNR=30):**

| method | dictionary | RMSPE |
|---|---|---|
| ESPRIT | steering-free | 52.6° |
| MUSIC | analytic (mismatch) | 54.3° |
| MUSIC | recorded A (matched) | **0.1°** ✓ |

Scope: this work targets the **SubspaceNet flavor (SparseNet)**, not DUNCS. SubspaceNet reconstructs a
free surrogate covariance `R_z` (no ULA / Toeplitz assumption) and reads DoA via a configurable
`diff_method` — set `diff_method=music_1D` so the learned readout uses the recorded-manifold MUSIC grid.
(ESPRIT's shift-invariance can't use an arbitrary measured manifold; DUNCS's Toeplitz prior is a
DUNCS-only limitation and out of scope here.) Presentation updated with a new "manifold matching"
code-flow slide (22).

Status: Done

## Task 7: SparseNet on field data — music_1D vs esprit readout

**Hypothesis (refuted):** the learned SparseNet would need `diff_method=music_1D` (recorded-manifold
readout) to work on field data, where `esprit` "can't".

**Result (SparseNet trained + tested on FIELD data, recorded ULA3 Mid; probe: 100 epochs, 6000 train,
800 test, GPU):**

| diff_method | test RMSPE | train time |
|---|---|---|
| music_1D (recorded manifold) | 8.6° | 6m23s |
| **esprit (ULA-only)** | **0.2°** | 3m17s |

**Finding:** Opposite of the classical case. The **CNN absorbs the manifold distortion** — SparseNet
learns a surrogate covariance `R_z` whose subspace rotation ESPRIT reads correctly, so the simpler,
faster ESPRIT readout already recovers DoA on field data (0.2°). `music_1D` also works but its
soft-peak-finder training converges much slower (22°→8.6° as the budget grew; likely improves further
with the full 160/20480 config, but did not beat esprit here).

**Implication:** The recorded-manifold readout was essential for **classical** methods (Task 6: MUSIC
53°→0.1°) but is **not** the win for the **learned** model — esprit is better and cheaper.

**Resolved:** reverted `sparseNet.yaml` to `esprit`; kept the `music.py` recorded-manifold fix (Task 6)
for classical baselines; corrected deck slide 22 note to reflect that the learned model absorbs the
manifold (ESPRIT ~0.2° on field) while classical methods need the recorded manifold.

Status: Done

## Task 8: Switch the learned baseline from SparseNet to SubspaceNet (code + deck)

**Goal:** Use SubspaceNet (the base model-based DL model, parent of SparseNet) as the learned
baseline everywhere — SparseNet's sparse-array co-array preprocessing is pointless for the N=5 ULA
scenario. Keep DUNCS as the comparison.

**Code:**
- `[x]` New `src/config/subspaceNet.yaml` (model_type SubspaceNet, tau=7 [must be < T=8], diff_method esprit, ideal steering).
- `[x]` `models_config.json` + `compare_models.py` rewired SparseNet → SubspaceNet.
- `[x]` `main.py` gained a `subspacenet` entry point.
- `[x]` SparseNet config/model files left in place (unused by the pipeline; not deleted to avoid breaking imports).

**Retrain + results (SubspaceNet, full 160 epochs on the SAME cached dataset DUNCS used):**

| Model | Test RMSPE | Source-count acc. |
|---|---|---|
| DUNCS | 0.0417 rad (2.39°) | 92.9% |
| **SubspaceNet** | **0.0090 rad (0.52°)** | 93.2% |
| ESPRIT (classical) | 0.7484 rad (42.9°) | — |

(SubspaceNet ≈ the old SparseNet result — expected, since for a ULA the two architectures nearly coincide.)

**Deck:** Regenerated `DUNCS_Presentation.pptx` (26 slides) — dropped the SparseNet slide, retitled
"DUNCS vs SubspaceNet", swapped the comparison table / results figures / metrics to real SubspaceNet
numbers, fixed agenda/title/code-flow references, renumbered. New figures:
`data/simulations/Plots/{loss,accuracy}_comparison_subspacenet.png`.

Status: Done

## Task 9: AoA-disjoint train/val/test + draw all samples from the recorded grid

**Problem found:** train/val came from one `create_dataset` call split by `random_split` (angle-agnostic,
training.py:252). Angles are continuous random over the same ±70° range, so exact overlap is ~0 but
there is **no held-out-angle guarantee** — validation only tested new noise at training-like angles.

**Fix (pipeline, permanent):**
- `signal_creation.set_doa(..., angle_pool=)` — draws M **distinct** angles from a discrete pool.
- `create_dataset(..., angle_pool=)` — threads the pool through generation.
- `data_handler.partition_recorded_angles()` — splits the **recorded azimuth grid** (within ±70°)
  into **disjoint** train/val/test angle pools.
- `training.set_training_dataset(train, valid_dataset=)` — accepts a pre-split AoA-disjoint val set
  (skips `random_split`).
- `train_single_model.py` — when `antenna_pattern` is on, generates train/val/test from disjoint
  recorded-grid pools and passes the val set through (no random split). `subspaceNet.yaml`
  → `antenna_pattern: true` (all samples from the recorded ULA3 manifold).

**Validated (SubspaceNet, recorded ULA3 Mid, 120 epochs):**
- Recorded grid within ±70° = 47 angles → **train 33 / val 7 / test 7, mutually disjoint** (asserted).
- TEST on **completely unseen angles**: RMSPE **0.0117 rad (0.67°)**, acc 83.3%.
- (vs the earlier 0.52° with angle-distribution overlap — the gap is the leakage now removed.)

Status: Done

## Task 10: Detailed block-flow diagrams + design rationale + improvements (deck)

Added 4 slides to `DUNCS_Presentation.pptx`:
- `[x]` 22 — **DUNCS detailed block flow** (vertical blocks, inputs/outputs shapes, arrows; numbered
  side legend explaining each block; ADMM loop expanded with the 4 sub-updates).
- `[x]` 23 — **SubspaceNet detailed block flow** (same format; autocorr tensor → CNN enc/dec → Gram → ESPRIT).
- `[x]` 24 — **Why these blocks & algorithms** (DUNCS structure-first vs SubspaceNet learning-first rationale).
- `[x]` 25 — **Three major improvements**: (1) manifold-aware structure & recorded-manifold readout
  [accuracy on real arrays], (2) weight-tied / early-exit unfolding + attention over lags
  [less compute], (3) CRB-aware loss + learned source-count head + multi-source [accuracy + robustness].

Status: Done

## Task 11: Refresh the deck comparison to recorded + AoA-disjoint data

Retrained **both** models on the SAME recorded ULA3 (Mid) data with AoA-disjoint train/val/test
(9000/2000/2000 samples; train 33 / val 7 / test 7 disjoint grid angles). Regenerated figures + metrics.

**Results (recorded manifold, test on UNSEEN angles):**

| Model | Test RMSPE | Source-count acc. |
|---|---|---|
| DUNCS | 0.0558 rad (3.19°) | 63.1% |
| SubspaceNet | 0.0132 rad (0.75°) | 66.6% |
| ESPRIT (classical) | 0.9870 rad (56.6°) | — |

**Correction to Task 4:** DUNCS does **not** collapse on the measured manifold (3.19°, not ~50°). The
earlier "collapse" was an undertraining artifact (Task 4 used 15 epochs); with the full 90 epochs DUNCS
handles the recorded manifold, just trailing SubspaceNet. The ~57° collapse is **classical ESPRIT**, not
DUNCS. Deck slides (setup/results/metrics/conclusions/improvements) updated to the honest numbers; the
improvements slide no longer conflates DUNCS with ESPRIT. Deck now 30 slides.

Status: Done

## Task 12: Fix SubspaceNet's low source-count accuracy

**Diagnosis:** the 66.6% was source-COUNT accuracy (model-order detection), decoupled from the DoA RMSPE
(0.75°, which uses the known M). ESPRIT's SORTE model-order test produces an auxiliary loss `l_eig` that
is added as `loss + eigen_regularization_weight · l_eig` (criterions.py:435), but
`eigen_regularization_weight` defaulted to **0** → the source-count head got NO training signal.

**Fix:** set `eigen_regularization_weight: 1.0` in `subspaceNet.yaml` model_params; retrained on the same
recorded AoA-disjoint splits.

**Result:** source-count accuracy **66.6% → 92.7%** (RMSPE also improved, 0.75° → 0.61°). Deck metrics +
accuracy figure refreshed.

Note: DUNCS's source-count head is similarly untrained (63.1%) — its `eigen_regularization` is returned
from training_step but not wired into the loss like SubspaceNet's; the same fix would apply.

Status: Done

## Task 13: Wire the source-count loss into DUNCS too

DUNCS returned `eigen_regularization` from `training_step` but never added it to the loss (the train loop
only logged it). Wired it in like SubspaceNet:
- `sparse_cov_admm_unfold.py` — added `eigen_regularization_weight`, an `EigenRegularizationLoss`, and
  `loss = self._eigen_regularization.get_regularized_loss(loss, eigen_regularization)` in `training_step`.
- `DUNCS.yaml` — `eigen_regularization_weight: 1.0`.

**Result (recorded AoA-disjoint, retrained 90 epochs):** DUNCS source-count accuracy **63.1% → 86.4%**.
The angle RMSPE traded off slightly (3.19° → 4.03°) since the count loss competes at weight 1.0 — a lower
weight (e.g. 0.3–0.5) would likely keep more of the angle accuracy. Deck metrics + accuracy figure updated.

Final comparison (recorded, unseen angles): SubspaceNet 0.61° / 92.7%; DUNCS 4.03° / 86.4%; ESPRIT 56.6°.

Status: Done

## Task 14: Sweep DUNCS eigen_regularization_weight

Looked for a weight that keeps DUNCS's angle accuracy (RMSPE) while improving source-count accuracy.

**Reduced-config sweep (35 ep, 4000 samples)** was inconclusive on absolutes (DUNCS undertrains → RMSPE
16–36°), but hinted w=1.0 destabilizes RMSPE and ~0.3–0.6 is better balanced.

**Full-config anchors (90 ep, 9000 samples, recorded AoA-disjoint):**

| weight | RMSPE | source-count acc. |
|---|---|---|
| 0.0 | 3.19° | 63.1% |
| 0.5 | 4.95° | 50.6% |
| 1.0 | 4.03° | 86.4% |

**Finding:** the relationship is **non-monotonic / seed-sensitive** — `w=0.5` is *dominated* (worse on
both), having landed in a worse optimization basin. No clean knee: prioritize counting (w=1.0, 86.4%) or
angle error (w=0.0, 3.19°); the midpoint is not a free lunch. **Kept `w=1.0`** (best accuracy, modest
angle cost). No deck change. A finer sweep would need multiple seeds × weights (each ~90 min) — not worth it.

Status: Done

## Task 15: SubspaceNet full code hierarchy slide

Added slide 24 "SubspaceNet — full code hierarchy (all methods)" to the deck: a monospace call tree of
one training step, indentation = call depth, with [file:line] refs and I/O. Covers every method —
training_step → _prepare_batch, forward → get_learned_covariance (pre_processing, conv/anti_rectifier
encoder, deconv decoder, SpectralNormalization, gram_diagonal_overload) and diff_method = ESPRIT.forward
(subspace_separation → diag_loading, eigh, estimate_number_of_sources → threshold / sorte+hypothesis_testing;
ESPRIT rotation via lstsq), RMSPELoss (compute_modulo_error, batch_hungarian_assignments),
eigen_regularization.get_regularized_loss, plus setup/aux (set_diff_method, _clamp_tau, anti_rectifier,
adjust_diff_method_temperature). Deck now 31 slides; rationale/improvements/conclusions renumbered.

Status: Done

## Task 16: DUNCS full code hierarchy slide (match SubspaceNet)

Added slide 23 "DUNCS — full code hierarchy (all methods)" mirroring the SubspaceNet one: monospace call
tree of one training step with [file:line] refs and I/O. Covers training_step → _prepare_batch, forward →
get_learned_covariance (sample_covariance, Φ-embedding, init, ADMM loop ×20 with R/S/T/dual + svt /
hermitian/toeplitz/psd projections), subspace_method=ESPRIT.forward (subspace_separation → diag_loading,
eigh, estimate_number_of_sources; rotation), RMSPELoss, eigen_regularization — plus learned params, the
ADMMObjective alt. (unsupervised) flow, and setup/aux. Deck now 32 slides; both models have paired
flow + hierarchy slides (DUNCS 22/23, SubspaceNet 24/25). Section numbers updated through Conclusions (28).

Status: Done

## Task 17: SubspaceNet run — progressive drill-down batch (main.py → end of run)

Added a 6-slide batch (block diagrams; placed before the repo-map appendix so nothing renumbered):
- L0 — top level: `python main.py subspacenet` → load_simulation_config → SimulationRunner.run →
  _run_single_simulation → 5 big blocks ①Build model ②Build data ③Train ④Model forward ⑤Evaluate.
- L1·① Build model: ModelGenerator factory → SubspaceNet.__init__ (CNN, SpectralNorm, EigenRegularizationLoss,
  _clamp_tau, set_diff_method→ESPRIT).
- L1·② Build data: Samples → partition_recorded_angles → create_dataset (set_doa/samples_creation/steering_vec) →
  TimeSeriesDataset.materialize → DataLoader.
- L1·③ Training loop: train_model → TrainingParams → train() epoch/batch loop → backward/step → validate → save best.
- L1·④ Model forward (per batch): training_step → forward → get_learned_covariance → ESPRIT → loss (refs slides 24-25).
- L1·⑤ Evaluation: evaluate_model → evaluate → dnn + model_based (ESPRIT/MUSIC/Root-MUSIC) + CRB → metrics.

Deck now 38 slides. (Note: overlaps the generic code-flow section 16-21 and the SubspaceNet flow/hierarchy
slides; could be consolidated if the deck feels repetitive.)

Status: Done

## Task 18: Consolidate the code-flow slides into one clean section

Removed the 5 redundant generic "Code flow — top/data/model/training/evaluation" slides (superseded by the
run drill-down + hierarchies). Reorganized the rest into one contiguous **Code & execution** section (16–26):
- 16–21 Run flow (L0 main→end + ①build model ②build data ③train ④forward ⑤evaluate)
- 22–23 DUNCS (detailed block flow + full code hierarchy)
- 24–25 SubspaceNet (detailed block flow + full code hierarchy)
- 26 Manifold matching
Then 27 rationale · 28 improvements · 29 conclusions · Appendix. Also made the TOC row spacing adaptive so
all 30 entries fit. Deck: 38 → **33 slides**. The 5 now-unused generic code-flow builder functions were
deleted from `build_deck.py` (kept `add_codeflow_manifold_slide`, still slide 26); deck rebuilds identically.

Status: Done

## Task 19: Docstrings on every method in the active code path

Added docstrings (one-line summary + Args + Returns with tensor shapes where evident) to every
function/method across the SubspaceNet + DUNCS execution-path files — the files shown in the code-block
diagrams (slides 16–26). ~150 methods documented across 21 files (parallelized over 6 agents):
- models_pack: subspacenet.py, sparse_cov_admm_unfold.py, parent_model.py ; models.py
- methods_pack: subspace_method.py, esprit.py, root_music.py, cov_reconstruct.py, music.py
- metrics: criterions.py, crb.py
- utils.py (math operators build_phi/svt/herm/toep/psd/gram/diag_loading), system_model.py, steering_vector_generator.py
- data_handler.py, signal_creation.py, training.py, evaluation.py, run_simulation.py, main.py, train_single_model.py

Docstrings only — no logic changed; existing adequate docstrings preserved. All 21 files pass py_compile and
the test suite passes (7/7). EXCLUDED the unused alternative models (deep_cnn, trans_music, dcd_music,
deep_augmented_music, deep_root_music, sparse_net) — can be added on request.

Status: Done

## Task 20: Standalone sample-generation flow + standalone-vs-recorded comparison (deck)

**Goal:** (a) Show, in dedicated slides, how *standalone* (analytic ULA) samples are generated,
and (b) compare performance of **standalone vs recorded-steering** samples for DUNCS and SubspaceNet.

**Deck (regenerated from `G:\My Drive\DUNCS\build_deck.py`):**
- `[x]` Standalone overview slide — synthetic narrowband model `x(t)=A(θ)s(t)+n(t)`, analytic
  steering `a(θ)=[1,e^{-jπsinθ},…]`, block chain set_doa→signal_creation→steering_vec(analytic)→
  A·s→+noise→x; contrasts with recorded (replaces a(θ) with interpolated measured ULA3 manifold).
- `[x]` Standalone detail slide — signal/steering/noise equations + code refs
  (`signal_creation.py`, `steering_vector_generator._generate_far_field`, `data_handler.materialize`).
- `[x]` Standalone-vs-recorded comparison slide (table, auto-reads `*_results.mat` +
  `*_standalone_results.mat` via `_mat_metric`; recorded already filled: DUNCS 4.03°/86.4°,
  SubspaceNet 0.61°/92.7%).

**Experiment (`duncs_standalone.py`):** retrains DUNCS + SubspaceNet with `antenna_pattern=False`
(analytic ULA) on the **SAME AoA-disjoint angle pools** (`partition_recorded_angles` seed=0) as the
recorded runs, so only the steering manifold differs. Saves `DUNCS_standalone_results.mat` /
`SubspaceNet_standalone_results.mat`. Regenerate the deck once both finish to fill the standalone column.

**Results (AoA-disjoint, test on UNSEEN angles):**

| Model | Standalone (analytic) | Recorded (measured) |
|---|---|---|
| DUNCS | 0.05° / 100.0% | 4.03° / 86.4% |
| SubspaceNet | 0.17° / 99.4% | 0.61° / 92.7% |

**Finding:** On the ideal analytic manifold both models are near-perfect (DUNCS 0.05°, even edging
SubspaceNet) with ~100% source-count accuracy — the entire performance gap appears only under the
**measured** manifold (the sim-to-real cost), where SubspaceNet's learned CNN covariance absorbs the
distortion better than DUNCS's fixed Toeplitz/ESPRIT prior. Deck regenerated (40 slides) — comparison
slide standalone column auto-filled from `*_standalone_results.mat` via `_mat_metric`.

Status: Done

## Task 21: Propose DU-MFOCUSS — deep-unfolded M-FOCUSS (suggestion only, in deck)

**Goal:** Suggest a deep-unfolding network to enhance SubspaceNet; since SubspaceNet is already a
learned model, propose instead a **new method** — unroll the **M-FOCUSS** sparse-recovery iteration
(from Hof `cArray`/`cDOA`) into K layers and **learn its λ (regularization) and p (ℓp diversity)
per iteration**. Do NOT implement — full detail + block diagram + online references in the deck.

**Deck:** two slides (teal):
- `[x]` Concept slide — reweighting `W_k=diag(|s|^{1-p_k/2})` and update
  `s^{(k)}=W_k(AW_k)^H(AW_k W_k^H A^H+λ_k I)^{-1}y`; learnable {λ_k, p_k} per layer, RMSPE end-to-end.
- `[x]` Block diagram + references slide — y→Layer1(p₁,λ₁)→…→LayerK→|s|→peak-pick→DoA; refs:
  M-FOCUSS (Cotter et al., IEEE T-SP 2005, doi:10.1109/TSP.2005.849172), Algorithm Unrolling
  (Monga et al., arXiv:1912.10557), LISTA (Gregor & LeCun, ICML 2010), deep-unfolded gridless DoA
  (MDPI RS 15(1):13), deep-unfolded SBL nested array (MDPI RS 15(22):5320).

Status: Done

## Task 22: Propose a different accuracy + real-time AI-DoA method (suggestion only, in deck)

**Goal:** Suggest a DIFFERENT method that improves both **accuracy** and **real-time computation**
for AI-based DoA. Do NOT implement — full detail + block diagram + online reference in the deck.

**Proposal:** Transformer-aided subspace / set-prediction DoA — single forward pass (no iterative
peak search). Two heads: (a) TransMUSIC — attention builds the signal/noise subspace → neural
peak-finder + model-order; (b) DETR-style — learnable source queries → {angle, exists} set,
Hungarian-matched. Efficiency path: quantization/distillation for embedded real-time.

**Deck:** two slides (purple):
- `[x]` Concept slide.
- `[x]` Block diagram + references — X→embedding+positional→Transformer encoder→learned
  subspace/queries→gridless peak/set→DoA+#sources; refs: TransMUSIC (arXiv:2309.08174, already in
  repo `models_pack/trans_music.py`), Attention Is All You Need (arXiv:1706.03762),
  DETR (arXiv:2005.12872).

Status: Done

## Task 23: Implement both proposals in code, benchmark, full 4-method comparison (code + deck)

**Goal:** Turn Proposals A & B from suggestions into real, trained models; run their performance;
add a full comparison table (DUNCS, SubspaceNet, Proposal A, Proposal B) to the deck with proper names.

**Proper algorithm names:**
- Proposal A → **DU-MFOCUSS** (Deep-Unfolded Multiple-measurement FOCUSS), model_type `DUMFOCUSS`.
- Proposal B → **DoAFormer** (Transformer set-prediction DoA), model_type `DoAFormer`.

**Code (new, surgical):**
- `[x]` `src/models_pack/du_mfocuss.py` — unrolls M-FOCUSS into K=10 layers over an overcomplete
  steering dictionary built from `system_model.steering_vec(grid)` (auto = recorded ULA3 manifold);
  learns λ_k (softplus) and p_k (2·σ∈(0,2)) per layer + 1 readout temperature = **21 params total**;
  matched-filter init, differentiable 5×5 complex regularized solve, local soft-argmax readout; RMSPE.
- `[x]` `src/models_pack/doa_former.py` — covariance tokens [Re,Im] → Transformer encoder (3 layers,
  4 heads, d=64) → M learnable source queries → decoder (2 layers) → gridless angle head (tanh·θ_max)
  + existence head; single forward pass; RMSPE + BCE existence loss; ≈202 k params.
- `[x]` Registered both in `src/models.py` (imports, `set_model` dispatch, `__set_*`, verify pass-through),
  added `src/config/duMfocuss.yaml` / `src/config/doaFormer.yaml`, and `main.py` entry points
  (`dumfocuss`, `doaformer`). Smoke-tested (forward/backward/eval) and py_compile clean.

**Benchmark:** both trained on the SAME recorded ULA3 (Mid) data, AoA-disjoint pools (seed 0,
train 33 / val 7 / test 7), N=5/M=1/T=8/SNR=30, 9000/2000/2000 samples, 160 epochs; evaluated on
unseen test angles → `DUMFOCUSS_results.mat` / `DoAFormer_results.mat` (test_rmspe, test_accuracy).

**Stability fixes found while training (root-cause, surgical):**
- `[x]` `criterions.py` RMSPELoss — `sqrt(sum(err²)/M)` had an infinite/NaN gradient at **zero error**
  (a perfect prediction → `0/0`). DoAFormer's tanh head eventually hit exact matches → NaN params.
  Added `+1e-12` inside the sqrt (bounds the gradient; loss value unchanged). Benefits all models.
- `[x]` `doa_former.py` — per-sample unit-Frobenius covariance normalization + a LayerNorm after the
  input projection (transformer input-scale stability). (An interim gradient-clip in `training.py`
  was tried and reverted — `clip_grad_norm_` can't sanitize already-NaN grads; the eps fix is the cure.)

**Results (recorded ULA3 Mid, AoA-disjoint, test on UNSEEN angles):**

| Method | Test RMSPE | Source-count acc. | Notes |
|---|---|---|---|
| DUNCS | 4.03° | 86.4% | unrolled ADMM → ESPRIT |
| SubspaceNet | 0.61° | 92.7% | CNN cov. → diff. ESPRIT |
| **DU-MFOCUSS** | **0.11°** | 100% | unrolled M-FOCUSS, **21 params** — most accurate of all four |
| **DoAFormer** | **0.58°** | 100% | transformer set-prediction, single real-time forward pass |

**Finding:** both proposals beat DUNCS on the measured manifold. DU-MFOCUSS is the most accurate
overall (0.11°) with an ultra-compact 21-parameter network (its matched recorded-manifold dictionary
does the heavy lifting); DoAFormer matches SubspaceNet (~0.6°) while running in one forward pass.

**Deck:** renamed the proposal slides to the proper names; added two "implementation (as built)"
slides and **39 · Full performance comparison** (4 methods, auto-reads the 4 `*_results.mat` via
`_mat_metric`). DUNCS/SubspaceNet recorded numbers reused (not retrained) → apples-to-apples. 43 slides.

Status: Done

## Task 24: Multi-source (M>1) benchmark via superposition

**Goal:** Extend the comparison to multiple sources. The signal model is already a superposition
(`signal_creation.py:206` `clear_obs = A @ signal` ⇒ x = Σₘ a(θₘ)sₘ + n) and the pipeline supports a
variable per-sample M (`create_dataset` draws `M = resolve_param(params.M)`; `SameLengthBatchSampler`
groups equal-M samples). So no data-gen change was needed — only `M` set to a range.

**Hardware constraint found:** with N=5 sensors the SORTE/MDL model-order test (ESPRIT's default
counter, used by DUNCS & SubspaceNet) is **undefined for M ≥ N−2 = 3** (`subspace_method.py:149-164`
returns `inf` ⇒ inf training loss). 3-source *counting* is a 5-element-array limit, not a method flaw.
Decision (user): benchmark the well-posed **M ∈ {1,2}** (angles + counting meaningful for all four).

**Code changes (surgical):**
- `[x]` `doa_former.py` — variable-M redesign: query bank sized to max-sources, angle queries sliced
  by the known M, and a dedicated **count-classification head** (CE over {1..Q}) replacing the fixed
  existence head → genuine 1-vs-2 source counting.
- `[x]` `du_mfocuss.py` — readout now does greedy peak picking with neighborhood suppression
  (top-M `topk` could pick adjacent cells of one peak and miss the 2nd source).
- `[x]` No change needed to SubspaceNet/DUNCS (SORTE handles M≤2). The earlier RMSPE `+1e-12`
  eps fix (Task 23) also matters here. Smoke-tested all four at M∈{1,2} — finite, no NaN.

**Benchmark:** all four trained at M∈{1,2}, recorded ULA3 Mid, AoA-disjoint, 9000/2000/2000, full
epochs; metrics aggregated over the mixed-M test set → `<name>_Mvar_results.mat` (separate from the
single-source `<name>_results.mat`, which stays intact).

**Results (M∈{1,2}, recorded ULA3 Mid, AoA-disjoint, test on UNSEEN angles, metrics over mixed M):**

| Method | Test RMSPE | Source-count acc. | Notes |
|---|---|---|---|
| **DU-MFOCUSS** | **0.28°** | 89.0% | most accurate angles again (21 params) |
| DoAFormer | 1.16° | **93.2%** | best 1-vs-2 counting (count head) |
| SubspaceNet | 1.32° | 84.7% | CNN cov. → diff. ESPRIT |
| DUNCS | 23.23° | 40.2% | Toeplitz/ESPRIT prior degrades sharply at M=2 on the measured manifold |

**Finding:** the ranking from the single-source case largely holds — DU-MFOCUSS leads on angle accuracy
and DoAFormer leads on counting — but DUNCS degrades badly with 2 sources (its fixed Hermitian-Toeplitz
covariance + ESPRIT struggles to separate two sources on the measured N=5 manifold). The learned-cov /
sparse-recovery / attention methods all stay sub-1.5°.

**Deck:** relabeled slide 39 "Single-source (M=1)"; added **40 · Multi-source comparison (M∈{1,2})**
(auto-reads `*_Mvar_results.mat`, with the N=5 SORTE-limit note). Deck now 44 slides.

Status: Done

## Task 25: Expand every DUNCS-vs-SubspaceNet slide to all 4 methods

**Goal:** the deck's two-method comparison (DUNCS vs SubspaceNet) should now include DU-MFOCUSS and
DoAFormer everywhere.

**Slides updated** (`G:\My Drive\DUNCS\build_deck.py`):
- `[ ]` 11 at-a-glance table → 4 method columns.
- `[ ]` 12 experimental setup → 4-method training config.
- `[ ]` 13/14 results loss/accuracy → 4-method bar charts (generated from the `*_results.mat` scalars).
- `[ ]` 15 final metrics table → 4 methods + ESPRIT baseline.
- `[ ]` 27 rationale → add DU-MFOCUSS & DoAFormer design rationale.
- `[x]` 28 improvements → note which are now realized by the new methods.
- `[x]` 29 conclusions → 4-method results + multi-source done.

New 4-method bar charts generated from the `*_results.mat` scalars
(`data/simulations/Plots/comparison_4methods_{rmspe,acc}.png`).
Status: Done

## Task 26: Full LaTeX equation derivations of the two new models

**Goal:** dedicated slides deriving the algorithms/models from first principles (rendered LaTeX).
- `[ ]` DU-MFOCUSS: FOCUSS ℓp diversity minimization → IRLS reweighting → FOCUSS fixed point →
  MMV (M-FOCUSS) → regularized solve → algorithm unrolling with learnable {λ_k, p_k}.
- `[x]` DoAFormer: scaled dot-product / multi-head attention → encoder layer (LN+FFN+residual) over
  covariance tokens → DETR-style learnable queries + cross-attention → prediction heads →
  Hungarian set-prediction loss + count cross-entropy.

Slides 41-44 (rendered LaTeX via matplotlib mathtext). Mathtext gotchas fixed: `\le→\leq`,
`\ge→\geq`, removed `\textstyle`, `\arg\min→\mathrm{argmin}`, `\mathfrak`/`\text` avoided.
Status: Done

## Task 27: Detailed training process + M>1 sample-generation slides

**Goal:** more detail on (a) the training loop/loss/optimizer/AoA-disjoint validation, and
(b) multi-source sample generation via superposition.
- `[ ]` Training process slide (per-model loss composition, RMSPE+Hungarian, CustomLR warmup+cosine,
  count regularization, best-checkpoint, the RMSPE-eps stabilization).
- `[x]` M>1 sample-generation slide (x=Σₘ a(θₘ)sₘ+n full equations, per-sample M=resolve_param,
  min_gap, AoA-disjoint pools, materialize(SNR,T), same-length batching).

Slides 45 (training) and 46 (M>1 data gen). Deck now **50 slides**; all updated/new slides rendered
and visually verified.
Status: Done

## Task 28: Network-stage slides for all NN models + confirm 4-method tables

- `[x]` Slides 47-50 — explicit layer-by-layer "network stages" for each NN model with tensor shapes:
  DUNCS (sample cov → Φ-embed → ADMM×20 → Toeplitz → ESPRIT), SubspaceNet (autocorr → CNN enc/dec →
  Gram+load → diff. ESPRIT), DU-MFOCUSS (matched filter → reweight/solve ×10 → spectrum → soft-argmax),
  DoAFormer (cov tokens → embed → encoder×3 → decoder×2 → angle+count heads). Horizontal stage chain
  + per-stage detail / learned-parameter card.
- `[x]` Verified no comparison TABLE still shows only DUNCS vs SubspaceNet — slides 11 (at-a-glance),
  12 (setup), 15 (final metrics) and the result bar charts (13/14) were already expanded to all four
  in Task 25.

Status: Done

## Task 29: Training-sample distribution slide (CDF + statistics)

- `[x]` Generated `data/simulations/Plots/train_sample_distribution.png` (3 panels: DoA histogram, DoA
  empirical CDF, standardized Re(x) vs N(0,1) CDF) from the actual 9,000-sample recorded/AoA-disjoint
  training set.
- `[x]` Slide 51 — figure + statistics card (9,000 samples · 33 unique train angles · DoA mean −1.3°/
  std 40.5° · Re(x) zero-mean complex Gaussian, std 0.32 · per-sample power 0.20±0.07) + read-out
  (uniform-over-grid DoA, Gaussian sample values, AoA-disjoint test angles excluded).

Deck now **55 slides**; all five new slides rendered and visually verified.
Status: Done

## Task 30: Fix block-diagram alignment (blocks ↔ arrows) across the deck

**Problem:** horizontal block-diagram chains hardcoded each box's x/width and each arrow's x
independently, so gaps drifted (e.g. slide 8: a box ended at 6.55 but the arrow floated at 6.85) and
boxes overlapped (slide 30: box-4 ended 11.9 while box-5 started 11.7). Arrows were 0.12-wide stubs.

**Fix:** added one `_hflow(sl, labels, color, y, h, ...)` helper that lays out equal-width boxes
evenly across the usable width with each arrow spanning the full gap, vertically centred — so blocks
and arrows always align. Refactored every horizontal chain to it: slides 8 (forward pipeline),
10 (SubspaceNet), 30 (standalone gen), 34 (DU-MFOCUSS block), 35 (DU-MFOCUSS impl),
37 (DoAFormer block), 38 (DoAFormer impl). `_stage_chain` (network-stage slides 47–50) now delegates
to `_hflow` (single source of truth). Vertical chains (`_vchain`, `_flow_slide`, run-flow) already used
edge-to-edge arrows and were left as-is. Verified by rendering each fixed slide. Deck = 55 slides.

Status: Done

## Task 31: |DFErr| CDF per flavor (single front / reuse front / reuse backlobe), Hof-style

**Goal:** replicate the Hof `plot_dferr_cdf_by_flavor.py` analysis for DUNCS — a |DFErr| (abs DoA error)
empirical CDF split by DF scenario flavor, with the 0.683 (1σ) reference line.

**Method (`Temp/dferr_cdf.py`):** trained one full-coverage DU-MFOCUSS over the FULL recorded ULA3
azimuth (front ±70° + back-lobe |az|≥100°), M∈{1,2}, grid 181, min_gap 15°, AoA-disjoint
(train 84 / val 18 / test 18 grid angles). Generated three flavor test sets from the held-out test
angles and extracted the per-TARGET |DFErr| via Hungarian matching:
- Single front — M=1 front source.
- Reuse front — M=2 co-channel front sources (≥15° apart); error of the reuse target.
- Reuse backlobe — front + back-lobe source; error of the back-lobe target.

**Result (median / p90):** single 0.19°/0.33° · reuse front 0.24°/0.67° · **reuse backlobe 0.68°/7.23°**
(mean 3.16°). The back-lobe target shows a long tail — the ULA front/back ambiguity is only partly
broken by the measured manifold (~6% of cases > 9°).

**Deck/Drive:** `data/simulations/Plots/dferr_cdf_by_flavor.png` (green/blue/purple CDFs, 0.683 line,
|DFErr| in deg, Hof styling). Slide 52 added (figure + flavor legend + median bar). Plot copied to
`G:\My Drive\DUNCS\plots\`. Deck = 56 slides.

Status: Done

## Task 32: Replace DUNCS with a classical MFOCUSS baseline (comparison + theory repurpose)

**Goal:** make the classical (non-learned) MFOCUSS the baseline so the deck measures the improvement
of SubspaceNet / DU-MFOCUSS / DoAFormer over it. (User scope: comparison + theory repurpose; drop
DUNCS-only deep slides; keep deck title.)

**Code:** new `src/models_pack/mfocuss.py` — classical M-FOCUSS: the SAME IRLS iteration as DU-MFOCUSS
but FIXED λ, p and NO training (so DU-MFOCUSS vs MFOCUSS isolates the deep-unfolding gain). Registered
in `models.py` (dispatch + verify pass-through). Evaluated on the identical recorded ULA3 test sets
with a light (p, λ) grid-selection on val → `MFOCUSS_results.mat`, `MFOCUSS_Mvar_results.mat`.

**Results (honest):**

| Method | M=1 RMSPE / count | M∈{1,2} RMSPE / count |
|---|---|---|
| **MFOCUSS (baseline)** | **0.25° / 98.8%** | **0.50° / 97.9%** |
| SubspaceNet | 0.61° / 92.7% | 1.32° / 84.7% |
| DU-MFOCUSS | 0.11° / 100% | 0.28° / 89.0% |
| DoAFormer | 0.58° / 100% | 1.16° / 93.2% |

**Finding:** on the MATCHED recorded manifold the classical baseline is strong — **only DU-MFOCUSS
beats it** (learning λ,p ≈ halves the error); SubspaceNet & DoAFormer (learned-feature) do NOT surpass
it, and MFOCUSS even leads on multi-source counting. Presented faithfully (not spun).

**Deck (G:\My Drive\DUNCS\build_deck.py, 53 slides):**
- Comparison tables/charts (11, 12, 13, 14, 15, 39, 40) → MFOCUSS baseline (orange) + 3 learned methods;
  bar charts regenerated with a baseline reference line.
- Theory repurposed: 4 = sparse DoA recovery problem · 5 = classical MFOCUSS algorithm · 6 = MFOCUSS→
  DU-MFOCUSS deep unfolding · 7 = recorded steering dictionary · 8 = sparse-spectrum pipeline · 9 = MFOCUSS objective.
- Dropped DUNCS-only deep slides (detailed flow, code hierarchy, network stages). Cleaned all DUNCS
  text refs (agenda, intro, rationale, improvements, conclusions, training-detail, appendix, standalone).
- Bars re-synced to `G:\My Drive\DUNCS\plots\`.

Note: the now-unused DUNCS slide functions (add_duncs_flow_slide / add_duncs_hierarchy_slide /
add_stages_duncs_slide) remain in build_deck.py as dead code (not in builders) — safe to delete later.

Status: Done

## Task 33: Domain-gap (mix) study — standalone / mix0 / mix1 × flavors, + real Mitvah overlay

**Goal (Hof-style):** three train/eval regimes × three scenario flavors, all 4 models, plus the real
Mitvah field experiment as a reference.
- standalone = train STANDALONE (analytic ULA, front only) → eval STANDALONE
- mix0 = train STANDALONE → eval RECORDED  (sim-to-real)
- mix1 = train RECORDED → eval RECORDED  (matched)
Flavors: single front · reuse front · reuse backlobe (per-target |DFErr|, Hungarian-matched).

**Repo fix:** `steering_vector_generator._generate_far_field` only handled ONE angle (broadcast bug);
fixed to handle a vector of angles (outer product) → enables analytic dictionaries AND analytic M>1
(single-angle behavior preserved exactly).

**Results (median |DFErr|, deg):**

| Model | standalone (S/R/B) | mix0 (S/R/B) | mix1 (S/R/B) |
|---|---|---|---|
| MFOCUSS | 0.22 / 0.22 / 108 | 77 / 36 / 101 | 0.58 / 0.58 / **0.72** |
| SubspaceNet | 0.17 / 0.68 / 107 | 62 / 39 / 94 | 0.57 / 3.47 / **155** |
| DU-MFOCUSS | 0.05 / 0.09 / 108 | 77 / 36 / 134 | 0.19 / 0.24 / **0.67** |
| DoAFormer | 0.59 / 1.38 / 105 | 76 / 36 / 96 | 0.81 / 9.73 / **97** |

**Findings:** (1) standalone front is easy but the analytic ULA CANNOT resolve back-lobe (front/back
ambiguity) — universal ~105°. (2) mix0 = severe sim-to-real gap: training on the analytic ULA does
NOT transfer to the measured array (~60–77° even on single front). (3) mix1 works; crucially the
DICTIONARY methods (MFOCUSS, DU-MFOCUSS) resolve back-lobe (~0.7°) while the feature-learners
(SubspaceNet 155°, DoAFormer 97°) do NOT — they learn no explicit manifold to break front/back.

**Real Mitvah reference (user-approved overlay):** `Mitvah_31_12_25_Raw.mat` Point0_MB + Point1_MB
`dtctErr_deg` (Hof MFOCUSS, `Bias_10_01_26` Excel bias baked in) → n=358, median 0.35°, p90 2.55°.
Overlaid as a dotted "real measured" reference on the mix1 CDF — our recorded models match the real
hardware. (Found the analytic far-field handled only single angles; fixed.)

**Deck (G:\My Drive\DUNCS, 58 slides):** slides 53 (overview) · 54/55/56 (standalone/mix0/mix1 CDFs,
4 models; mix1 + Mitvah overlay) · 57 (12-row median summary table, auto-reads
`mix_study_medians.json`). Figures synced to `G:\My Drive\DUNCS\plots\`. New `_json_val` helper in
build_deck reads the medians json.

Status: Done

## Task 34: Rename + restructure deck (derivations first, data sources, clickable TOC) + verify provenance

**Verified (user request):**
- Steering = ULA3 — Excel `Excel_Params_Experiment.xlsx` `steeringName`=ULA3 for every Mitvah row;
  our DUNCS code loads the same `ULA3\SteeringData_Mid.mat` (recorded Mid-band). Same calibration.
- Evaluation = Mitvah Point0_MB + Point1_MB (cHofEstimator.m:2894 → testGroupName=Mitvah_31_12_25,
  testMode=Experiments). Point0 angles [−70:10:70] (front), Point1 [−135,−110,−70:5:70,135,160]
  (front+back). nAddTargets=1, targetGap=[0,20,50,180] → single / front-reuse / backlobe.
- Bias = `totalBiasEst_deg` = 7.80° (Point0), 5.72° (Point1) — boresight offset, baked into Hof's
  dtctErr_deg (Bias_10_01_26). Flavor defs match the user's exactly.

**Deck changes (`build_deck.py`):**
- `[x]` Renamed deck → **"MFOCUSS AI Improvements"** (title slide + file `MFOCUSS_AI_Improvements.pptx`;
  old `DUNCS_Presentation.pptx` deleted). Agenda updated to the new order.
- `[x]` Implemented AUTO-NUMBERING: builder labels carry no numbers; a `_renumber_title` pass + the
  TOC derive sequential section numbers from builder order (reordering is now churn-free; made the
  6 hardcoded "slide N" cross-refs generic first).
- `[x]` Reordered to: intro → **algorithm LaTeX derivations FIRST** (MFOCUSS→DU-MFOCUSS, DoAFormer,
  SubspaceNet, network stages) → **data sources** (recorded ULA3 dictionary, standalone gen, new
  **Mitvah field-recording** slide, manifold matching, sample distribution) → **performance**
  (single/multi comparison, results) → **domain-gap study** ((standalone,mix0,mix1)×flavors) →
  code flow → wrap-up. 59 slides.
- `[x]` New "Mitvah field recording — evaluation reference" slide documenting the verified provenance.
- `[x]` Clickable TOC: both the number and the title of every entry are internal hyperlinks
  (`a:hlinkClick action=ppaction://hlinksldjump`) → jump to the slide. 112 links / 57 slide rels.

Status: Done

## Task 35: Audit >1° errors — fix DoAFormer, explain the rest (SubspaceNet, standalone, mix0)

**SubspaceNet (tried hard, can't beat MFOCUSS — genuine):** swept esprit w∈{0,0.05,1.0}, music_1D,
and a hybrid (recorded-MUSIC on the learned covariance). Results: w=0 → 0.72° (WORSE — the count loss
was helping), w=0.05 → 0.60°, music_1D → 13° (diff. peak-finder won't train), hybrid → 60° (the
learned cov is an ESPRIT-specific surrogate, matched-MUSIC can't read it). None beats MFOCUSS 0.25°.
Restored `SubspaceNet_results.mat` to the best-balanced 0.61°/92.7%. → Explained on the slides:
MFOCUSS = matched-dictionary near-optimal; SubspaceNet crushes classical ESPRIT (56°→0.6°) but a
matched dictionary on matched data is a harder bar; its edge is coherent/mismatched/low-snapshot.

**DoAFormer (FIXED via input representation):** added `input_mode` (cov / snapshots / both) to
`doa_former.py`. Raw snapshots carry the per-sample phase that distinguishes front from back-lobe
(the Frobenius-normalized covariance washes it out). `both` adopted (doaFormer.yaml):
- single-source 0.58° → **0.40°**
- mix1 reuse 9.73° → **4.30°**, mix1 back-lobe **97° → 16.5°** (single regressed 0.81→1.21).
Re-ran the ±70 comparison + the mix study for DoAFormer; regenerated bars + mix CDFs (Mitvah overlay).

**Repo fix carried over:** `_generate_far_field` vector-angle support (Task 33).

**Expected high errors (kept, with explicit explanations on the slides):**
- standalone back-lobe ~105–108° (all methods): the analytic/ideal ULA is physically front/back
  ambiguous (sin θ = sin(180−θ)) — unresolvable by any method.
- mix0 ~36–77° (all methods): train analytic / eval recorded — the manifold is simply wrong (sim-to-real).

**Deck:** updated DoAFormer numbers (0.40°), the single-source/metrics takeaways now state WHY the
learned methods don't beat MFOCUSS, and the mix1 read-out explains dictionary-vs-feature-learner
back-lobe. Figures re-synced to `G:\My Drive\DUNCS\plots\`.

Status: Done

## Task 36: Score the mix study with the Hof Calc_MD_FA metric (10° threshold)

**Metric ported from Hof** (`cArray.m:2859 Calc_MD_FA`, `thMD_deg=10`): greedy nearest-GT matching;
|error|≤10° = detection (its error is counted), unmatched GT = missed detection (MD), unmatched
estimate = false alarm (FA); detection error only over matched ≤10° pairs. Implemented +
unit-tested as `calc_md_fa` in `mix_mdfa.py` (wrapped angular distance for full-azimuth recorded).

**Re-ran** all 4 models × {standalone, mix0, mix1} × {single, reuse_front, reuse_back}; saved
`mix_mdfa_errs.npz` + `mix_mdfa_stats.json` (detErr_med / md / fa / n_det per cell) + real Mitvah
Point0/1 MB (`dfMD`/`dfFA`/`dtctErr_deg`). Key numbers:
- standalone: front detErr <1° (DoAFormer ~1–2°), MD/FA≈0; reuse_back MD/FA≈50% (rear source missed —
  ULA front/back ambiguity; the front half is still detected sub-degree).
- mix0 (train SA / eval recorded): MD/FA 80–96%, detErr 4–9° — sim-to-real manifold mismatch.
- mix1 (train recorded / eval recorded): MFOCUSS & DU-MFOCUSS MD/FA 0–4% (detErr 0.2–0.6°);
  SubspaceNet weaker on reuse (13%/56% MD); DoAFormer mid (10–34% MD). Real Mitvah: detErr 0.35°, MD 11/FA 32.

**Structural note (surfaced on the table slide):** MD == FA in every synthetic cell because each model
is given the true count M and emits exactly M estimates, so every missed GT is also a spurious estimate.
Only the real Mitvah system (self-estimates the count) has MD ≠ FA.

**Deck:** regenerated detection-error CDFs (`mix_cdf_*`, x-axis ≤10°, legend = median° · MD%/FA%);
rewrote the mix table (`57 · Domain-gap — detection error + MD / FA`) to read detErr° MD%/FA% from the
stats JSON; corrected the standalone read-out (back-lobe = 50% MD/FA, not 100%); updated overview/CDF
read-outs to MD/FA language. Rebuilt `MFOCUSS_AI_Improvements.pptx` (59 slides); figures synced to
`G:\My Drive\DUNCS\plots\`.

Status: Done

## Task 37: Evaluate all 4 algorithms on REAL Mitvah field data (replace the dotted-line misuse)

**Why:** the dotted "Mitvah" curve on the mix1 CDF was wrong — it showed Hof's MFOCUSS-on-real-data as
if Mitvah were a 5th algorithm. Mitvah is the DATA SOURCE; all algorithms should be evaluated on it.

**What the real recordings actually are** (Mitvah_31_12_25_Raw.mat, Point0/1 MB):
- SINGLE-SOURCE, FRONT-ONLY (|az|≤~84°); the leading data dim is FREQUENCY sub-bands, not targets.
  So reuse/back-lobe multi-source flavors are NOT in the field data — per Daniel, they come from the
  ULA3 steering-matrix recording (manifold-synthesized). 403 real single-front measured vectors.
- Recordings span 145–343 MHz; models train at one freq (343 MHz). Feeding raw → FATAL mismatch
  (a real 72° source maps to 27–60°). Verified by matching expectedDPhi/measuredPhi to the manifold
  (corr ≈ 0.9999 once frequency is included in the search).

**Approach (`mitvah_real.py`):**
- GT + freq recovered per measurement by matching expectedDPhi to SteeringData_Mid.mat over (az, freq).
- single = REAL measured ULA3 vectors; reuse/back = synthesized from the manifold at the Mitvah band.
- MFOCUSS / DU-MFOCUSS: swap the steering dictionary to each measurement's frequency (DU-MFOCUSS keeps
  its learned λ/p — frequency-independent). SubspaceNet / DoAFormer: retrained with random-frequency
  augmentation over 145–343 MHz (they have no swappable dictionary).
- Scored with Hof Calc_MD_FA (10°). Merged as the mix1 ("real Mitvah") regime of mix_mdfa_stats.json.

**Results (real single / reuse / back-lobe, detErr° · MD%):**
- MFOCUSS    1.10/6 · 0.60/0.1 · 0.61/0.6
- DU-MFOCUSS 0.75/12 · 0.37/0.1 · 0.36/2     ← best detErr
- SubspaceNet 3.96/31 · 3.66/34 · 3.79/68
- DoAFormer  3.45/67 · 4.04/74 · 4.31/70
Finding: matched-dictionary methods dominate real/broadband data; a swappable dictionary handles
frequency exactly, while the feature-learners must learn frequency-invariance over a 2.3× band and do
it poorly. MFOCUSS real single-front (1.10°, MD 6%) tracks Hof's own ~11% MD reference.

**Deck:** dotted Mitvah line removed; mix1 relabeled "real Mitvah" with explicit real-vs-synthetic
provenance (overview, CDF read-out, MD/FA table, Mitvah data-source slide). Rebuilt (59 slides);
figures synced to `G:\My Drive\DUNCS\plots\`.

Status: Done

## Task 38: Fix the learned methods on real Mitvah (frequency handling was the bug)

**Symptom:** SubspaceNet/DoAFormer showed 30–74% MD on the real-Mitvah eval — a failure, not 2nd place.

**Root cause:** the recorded models train at one freq but the real data spans 145–343 MHz (a 2.4× band,
5 discrete sub-bands ~150/190/230/270/310). I freq-augmented the nets but gave them NO freq input, so
they had to learn DOA invariant to a 2.4× span — impossible for SubspaceNet (its ESPRIT readout
θ=−asin(phase/π) is mathematically freq-specific) and underfit for DoAFormer (val RMSPE ~9.5°).
The dictionary methods cheated via per-sample dictionary swap (they get the exact freq). Unfair.

**Fix:** evaluate at a SINGLE operating frequency (258–288 MHz band, ref 273) — the info a real
receiver has (its tuned carrier), the same MFOCUSS exploits. 83 real single-front vectors in-band.
- SubspaceNet: 3.96°/31% → **1.65°/1%** (recovered).
- DU-MFOCUSS: **0.46/0.29/0.33° · MD 2/0/2%** — now clearly BEATS MFOCUSS (0.78/0.56/0.55°).
- DoAFormer: still brittle on REAL data (band-aug 3.10°/55%, fixed-freq 0.81°/51%). It overfits the
  clean manifold and breaks on real calibration error (measured−ideal per-element phase std ≈ 2.8°,
  p90 4.8°). Adding matched calibration-jitter augmentation → **1.42°/31%** (best DoAFormer). Still the
  weakest — a from-scratch transformer on a 5-element array is the most data-hungry/brittle. Honest result.

**Final real-Mitvah (single/reuse/back, detErr° · MD%):**
- MFOCUSS    0.78/0 · 0.56/0 · 0.55/1
- DU-MFOCUSS 0.46/2 · 0.29/0 · 0.33/2   ← best (unfolded-dictionary improvement, the thesis)
- SubspaceNet 1.65/1 · 2.83/9 · 2.92/57 (back-lobe is its weak spot — feature-learner front/back)
- DoAFormer  1.42/31 · 2.93/40 · 3.07/52

**Deck:** mix1 text reframed to "single operating frequency (~273 MHz)" (overview, CDF read-out,
table footnote, Mitvah slide). Rebuilt (59 slides); mix1 figure synced.

Status: Done

## Task 39: Extend SubspaceNet & DoAFormer to the full ±180° azimuth

**SubspaceNet (real fix — code change in `subspacenet.py`):** ESPRIT's readout θ=−arcsin(phase/π) is
natively limited to [−90°,90°] (a rear source aliases to its front mirror). Added `set_full_azimuth(
A_grid, grid_deg)` + `_resolve_front_back(x, angles)`: ESPRIT gives the precise magnitude, then each
estimate's two candidates {θ, 180−θ} are scored aᴴRa against the raw data covariance using the recorded
manifold (which differs front vs back) — the right hemisphere wins. Trained on front-folded labels +
±2.8° calibration jitter; ±180° resolved at inference. Unit-tested: back sources 135°, −120° recovered.

**DoAFormer (training enhancement):** already emits ±180° (tanh·180°), snapshots carry front/back phase;
enhanced capacity (d_model 64→96, enc 3→4 / dec 2→3, 200 ep) + calibration jitter.

**Results (detErr° · MD%, before → after):**
- single_full (1 source uniform ±180°, the capability test): SubspaceNet **1.93 · 21%** (was structurally
  impossible — every back source guaranteed-missed); DoAFormer 1.85 · 49%.
- reuse-back: SubspaceNet 2.92/57 → **3.49/42**; DoAFormer 3.07/52 → 2.77/52.
- front (single/reuse) ~unchanged; DoAFormer front improved (single 1.42/31 → 0.95/24).
Residual SubspaceNet reuse-back MD (42%) = ESPRIT same-|sin| two-source degeneracy (two sources with
equal |sin θ| are unresolvable by phase alone — needs manifold amplitude → that's what the dictionary
methods use). Honest limit, documented.

**Deck:** new slide "Full ±180° azimuth — extending the learned methods" (mechanism + single_full proof);
back-lobe CDF note updated from "structural 57%" to the disambiguation fix. Rebuilt (61 slides), synced.

**Follow-up — LaTeX derivation slide (deck, 62 slides):** added "Why the two-source back-lobe is hard —
the ESPRIT sin θ degeneracy" with 6 mathtext equations: ULA phase ψ=π(f/f₀)sinθ; range-limited readout
θ̂=−arcsin((f₀/f)ψ/π)∈[−90,90]; front/back ambiguity sinθ=sin(180−θ); equal-sin θ ⇒ ψ₁=ψ₂ ⇒
a(θ₁)=a(θ₂) ⇒ rank[a(θ₁) a(θ₂)]=1 ⇒ dim S=1<M (2nd source lost); recorded manifold ãₙ=gₙe^{jφₙ} keeps
rank 2. Precision fix: it's equal SIGNED sin θ (front + rear mirror 180−θ), not |sin| — opposite-sign
sines give opposite ψ and ARE resolvable. Wording corrected on the full-azimuth + mix1 slides too.

**Companion slide — DoAFormer's [−90,90] behaviour (deck, 63 slides):** added "Why DoAFormer also
defaults to [−90°,90°] — covariance front/back symmetry" (5 mathtext eqs). Key point (and an honest
correction of the premise): DoAFormer has NO hard cap like ESPRIT — its output θ̂=α·tanh(·) with
α=max|doa_range|=180° here. The real reason it misses the rear half is the front/back-SYMMETRIC
covariance: a^{ULA}(θ)=a^{ULA}(180−θ) ⇒ R̂(θ)=R̂(180−θ), so a covariance-reading head is hemisphere-blind.
Its snapshot tokens DO carry front/back info on the recorded manifold (ã(θ)≠ã(180−θ)) but it under-uses
them ⇒ single_full MD≈49%≈rear half. A learned-representation weakness, not an architectural wall.

Status: Done

## Task 40: Front-only benchmark (no back-lobe) — clean best-case ranking for all 4 models

All sources in the front cone [−70°,70°] at the ~273 MHz operating band; models trained front-only with
calibration jitter. Removes the ESPRIT [−90,90] limit and covariance front/back symmetry → isolates pure
DoA accuracy. (`front_benchmark.py` → front_bench_stats.json / front_bench_errs.npz.)

**Results (detErr° · MD%):**
| flavor | MFOCUSS | DU-MFOCUSS | SubspaceNet | DoAFormer |
| front single (synth) | 0.58·0 | 0.18·0 | 0.21·0 | 0.48·0 |
| front 2-source (synth) | 0.65·0.1 | 0.33·1.5 | 0.83·0.2 | 0.70·0.2 |
| real front (Mitvah, 83) | 0.22·1.2 | 0.36·1.2 | 1.44·1.2 | 1.19·1.2 |

**Findings:** on the well-posed front problem ALL four are sub-degree, MD≈0 — the earlier 30–70% MD was
ENTIRELY the back-lobe, not a net weakness. On SYNTHETIC front the learned methods beat MFOCUSS (single
0.18/0.21/0.48 vs 0.58); on REAL measured front the dictionary methods are more robust to calibration
error (0.22/0.36) than the nets (1.44/1.19). Uniform 1.2% real MD = the lone |az|>70° sample outside cone.

**Deck:** new slide "Front-only benchmark (no back-lobe)" (table + takeaway), reads front_bench_stats.json.
Rebuilt (64 slides).

Status: Done

## Task 41: GUI — MFOCUSS as spikes, seed-plot zoom, raw rows off by default
Date: 2026-11-02
Request: MFOCUSS should be spikes, not a continuous spectrum like ML (compare MATLAB MFOCUSS_Core, fix); zoom on the
seed plot; raw, guarded-DU and ML-AP rows unchecked by default.
Status: Done (dbf0e8f, pushed)

## Task 42: DU-MFOCUSS must beat MFOCUSS everywhere, and stay the same algorithm
Date: 2026-11-19
Request: DU only adjusts λ and p, so it must beat MFOCUSS in every scenario (check with 2 agents); MFOCUSS ≈ 1° on
one source and better than MUSIC on multipath.
Status: Done (dbf0e8f, pushed)

## Task 43: GUI columns, equal RMS of ML/MUSIC/MFOCUSS/IAA, unique colours
Date: 2026-11-19
Request: keep only RMS, MD and GOSPA; explain the equal RMS with 3 seeds and spectra (2 agents); pin unique colours;
commit and push.
Status: Done (3067a35, pushed)

## Task 44: Rename and match the parameters to Hof
Date: 2026-11-20
Status: Done (b2cabeb)

## Task 45: Decisions list, then the suggested fixes
Date: 2026-11-21
Request: the decisions to make, ≤ 10 words per bullet; then "do your suggested fixes".
Status: Done (c5b0d34)

## Task 46: Three-agent GUI check before every commit (global skill)
Date: 2026-11-21
Request: an agent derives the expected results, one runs the GUI, a judge compares; a table of every mismatch, each
addressed.
Status: Done (skill gui-check; used since)

## Task 47: GUI — MUSIC, MFOCUSS, IAA and DU-MFOCUSS without the ML refine
Date: 2026-11-21
Status: Done (c5b0d34)

## Task 48: DU without the ML refine; markers for colour-blind readers
Date: 2026-11-22
Status: Done (ff25291)

## Task 49: Compact presentation of drawings and bullets
Date: 2026-11-22
Status: Done (9adec8c)

## Task 50: Implementation-team presentation
Date: 2026-11-23
Request: ≤ 17 easy slides for people new to the project; choose the best algorithms; tables of every scenario for all
algorithms; the best DoAFormer vs DU-MFOCUSS, MFOCUSS and ML; the chosen one's advantages.
Status: Done (6c8b63a)

## Task 51: Explain the ML refinement; try a refinement with a prior
Date: 2026-11-23
Status: Done (DU's prior refine with an echo rule, 9c983ac)

## Task 52: Equations, comparison plots, the ML refine step by step (deck)
Date: 2026-11-24
Request: LaTeX equations of each algorithm, the comparison table, example plots (≤ 24 slides); the ML refine in detail
with a worked example; overflow is fine.
Status: Done (9c983ac)

## Task 53: GUI — investigate the ML refine process
Date: 2026-11-24
Request: a refinement view; why DU is better without the refine; the spectrum MFOCUSS shows; does the refine rerun the
DF; the in-between peak; the curve that is not MFOCUSS's.
Status: Done (9c983ac)

## Task 54: |est − peak|, and why no algorithm handles multipath seed 1
Date: 2026-11-25
Status: Done (committed 2026-12-02) (GUI "why" line, deck "A hard seed" slides)

## Task 55: More plots and worked examples; the GUI "Why this seed is hard" panel
Date: 2026-11-25
Status: Done (committed 2026-12-02) (GUI check rounds 20–21 PASS)

## Task 56: A script to reproduce the hard-seed results and check the GUI and deck
Date: 2026-11-26
Request: prints its own plots, modular, loads the GUI's data, one HTML with tabs of comparison plots and tables, opens
at the end.
Status: Done (committed 2026-12-02) (deck/check_hard_seed.py; 264 of 264 agree)

## Task 57: 29 Nov 2026 — the implementation deck, and three questions
Date: 2026-11-29
Request: the user's queries of the day, one subtask each.
Status: Done (committed 2026-12-02)
- `[x]` List the big tasks since 2 November (chat answer)
- `[x]` RMS and MD next to GOSPA in the presentation
- `[x]` Explain DU's prior refine vs MFOCUSS's ML refine (chat answer, seed-57 figure)
- `[x]` Deck: the prior refine's procedure vs DU-MFOCUSS's own output (deck/prior_refine_example.py)
- `[x]` Deck: the MFOCUSS baseline in every table, and in the ranking
- `[x]` Deck: DoAFormer-Lite vs DoAFormer, purpose and changes
- `[x]` Deck: every table's numbers on a green–yellow–red scale
- `[x]` ML-2D should be best on Synth→Synth: no bug; the networks lean on the generator (deck/ml2d_learned_check.py)
- `[x]` Why the two-source CRLB sits above most algorithms (chat answer)
- `[x]` Deck: memory size of DoAFormer-Lite, DoAFormer, DU-MFOCUSS and SubspaceNet
- `[x]` Why the CRLB rises with reuse (chat answer, deck/crb_pair_curves.py)
- `[x]` This list in tasks.md, and a "Tasks" section at the end of the deck with today's date
- `[x]` Deck: DoAFormer's block diagram, each block linked to its own slide (deck/doaformer_blocks.py)
- `[x]` One task for today, with its subtasks

## Task 58: Status list of 29 Nov 2026, and MFOCUSS's settings
Date: 2026-11-29
Request: the user's status note (photo): go over every item, step by step; then MFOCUSS's settings in this run, and
why MFOCUSS (Hof raw) trails the other algorithms.
Status: Done (committed 2026-12-02) (slides 4, 23, 38, 49–53; deck/coherence_phase_check.py, deck/mfocuss_raw_check.py)
- `[x]` ML refine: references to the algorithm
- `[x]` DoAFormer: the block diagram and a high-level explanation
- `[x]` Synth→Synth: why DoAFormer beats ML-2D with two targets
- `[x]` Synth→Synth: why DoAFormer improves as the two paths correlate while ML-2D worsens
- `[x]` Synth→Synth: why the networks go below the two-emitter CRLB
- `[x]` How many parameters each AI model has (a slide)
- `[x]` MFOCUSS (Hof raw): its settings (p, λ and the rest), and why it trails

## Task 59: MFOCUSS block by block, then fix the generator and rerun
Date: 2026-11-30
Request: investigate why MFOCUSS (Hof raw) is so bad and what its algorithmic parameters are; slides with a block
diagram and detail slides (LaTeX, each parameter's purpose and the value chosen); then fix the scene generator and rerun.
Status: Done (committed 2026-12-02)
- `[x]` Test the suspects: Hof's regularized solve, the beamscan start, the iteration cap (deck/mfocuss_variants_check.py)
- `[x]` Deck: MFOCUSS block diagram, each block linked to a slide with its equations, purpose and value
- `[x]` Generator: a random phase between the two multipath paths; echoes scaled with their source's power
- `[x]` Retrain the learned models on the fixed generator; re-tune DU's prior refine (echo rule off); rerun the bench
- `[x]` Regenerate every dependent result, the GUI and all decks; check them (MATLAB parity, GUI check, verifier)
- `[x]` Fixes found on the way: Hof's edge skip in the MATLAB harness; ρ replays keep the scene stream; history slides
  end at the last old-generator run; DU's training fallback keeps the deployed weights

## Task 60: Designs for the open decisions, then all of them
Date: 2026-12-02
Request: show how tasks 57–59 were done, design every open decision; then "implement all" (D1–D7).
Status: Done (committed ae542f7); D8 decided 2026-12-03 (no change), not committed
- `[x]` D3: main-session effort xhigh → high (~/.claude/settings.json)
- `[x]` D5: GUI guarded-row note on Hof's edge-skip seeds ("from no start"); GUI check round 22.2 PASS
- `[x]` D6: commit tasks 54–59 and D5
- `[x]` D1: retrain DU-MFOCUSS against the re-tuned prior; re-tune the prior once if DU changed
  - Synth: no generation beat the deployed weights without losing a type (kept, gen 0, val 0.894)
  - DataSim: gen 10 adopted (val 0.890 vs MFOCUSS, max type ratio 0.993); old in data/weights/pre_dec02/
  - Prior re-tuned on dev: same pick coh_ref|6 (w_inc 133.35, w_coh 42.17), mean ratio 0.9488; eval_150 unchanged
- `[x]` D2: generator-shift cells (deck/shift_cells.py); networks trained on ρ ~ U(0.5, 0.99), SNR 6–40 dB if needed
  - Shift cells: SubspaceNet trails ML-2D on all 5; DoAFormer trails at SNR 30–40 dB (2.19 vs 0.44)
  - Wide training (retrain_150.py --wide, *_wide.pt): none adopted (shift_cells_nets_wide.json)
    - DoAFormer: shift mean ratio 0.93 but 7 bench cells trail; Lite 6 trail; SubspaceNet 10 trail
  - Found: DoAFormer's pair floor ~2° is its 60° refine min-separation, not the training range (see D8)
- `[x]` D4: DU's deployed angles on the ±70° edge: keep, drop or keep-if, on dev (deck/du_edge_check.py)
  - Kept (no change): 53 of 23,783 dev pair scenes have an edge angle, 46 within 10° of a source
  - drop trails on multipath ≥25 (2 pairings); keep_if changes 3 scenes, ties everywhere
- `[x]` One bench rerun, regeneration, checks (reference, verifier, GUI), all decks rebuilt (08:05: 10 long at
  158/134/63/113 slides, compact 23, implementation 80)
  - Bench (07:15): only DU rows, Sim→Sim pairs moved (12 cells, 24 trace arrays); all else identical
    - DU + prior refine: mp15 5.00 → 4.96, mp25 4.37 → 4.34, reuse15 4.89 → 4.82, reuse25 3.76 → 3.70
  - Decks: history slides read their round's DU logs (_DU_W_1121/1122/1130, impl PRE_DU); 11-21/11-22 were stale
  - New slides: long decks "DU retrained … cone-edge angles", "Generator-shift cells …"; impl s_ss_shift
  - deck/dfm_pair_refine_check.py (D8 probe in the repo); du_edge_check uses GOSPA_C_DEG (same results)
  - Checks: MATLAB reference ALL MATCH (DataSim DU 0/2,000 Sim→Sim; du_dec02_refcheck.json); hof_parity PASS;
    seed verify PASS; verifier 7/7 CONFIRMED (3 deck fixes: impl 30-Nov slide on the 1-Dec bench, the 11-30
    DataSim fallback stated, the wide rule in full); GUI check round 23 PASS (E 4,349 / R 5,179 records; J4: E-side rows only)
- `[x]` D8 (found in D2): DoAFormer's pair floor ~2° at high SNR. Decided 2026-12-03 ("do as you recommend"): no change
  - Cause: gridless regression; its local refine skips sources < 60° apart, so "+ ML refine" = raw on pairs
  - Probe (scratchpad dec02/probe_dfm_refine.py): count-aware refine fixes SNR 30–40 (2.19 → 0.44)
    but trails raw DoAFormer on 5 of 6 bench pair cells (coherence bias, e.g. mp15 Sim→Sim 4.28 → 5.36)
  - Per SNR bin (deck/dfm_pair_floor.py, Synth→Synth, 6 bins 6–40 dB × 300 scenes, reuse25 and multipath15):
    - The count refine beats DoAFormer from 18 dB up in both cells; below, it trails (reuse25 12–18 ties)
    - The whole-cell probe hid this: a cell's RMS is dominated by its low-SNR scenes
    - Floor at 35–40 dB: DoAFormer 2.18 / 2.76; Lite 0.41 / 0.72; CRLB·√2 0.36 / 0.71
    - Bias there: each source 0.9–1.05° outward (gap +1.8 / +2.1°; +2.9° at 15–25° gaps), scatter sd 1.25–1.64° (ML-2D 0.26–0.56°; DoAFormer's levels off above ~24 dB)
    - Guard off (local refine on pairs): 11.9–13.2° in every bin; bench pairs are 15–40° apart (SEP_MAX_DEG)
    - Lite against the count refine: beats in 6 bins, ties in 6, never trails
    - An eigenvalue SNR gate is feasible (r 0.95–0.98, 3–6 % misplaced at 18 dB); not built
  - Decision: DoAFormer unchanged; Lite, the chosen network, has no floor
  - Decks: impl 3 new slides after the shift slide (floor per SNR; two worked scenes); long decks' shift slide ⑤/⑥
  - Verifier (Sonnet): numbers CONFIRMED; 3 wordings fixed (below 18 dB 'ties or trails'; scatter vs ML-2D, not
    'does not shrink'; the criterion peak's offset per source)
- `[x]` D7: the new implementation deck under its own name (old one in G:/My Drive/DOA_AI/Temp/pre_1202/)

## Task 61: Is the CRLB the lowest row, and if not, why
Date: 2026-12-02
Request: "Check if the crlb is the best, and if not then why"; then "I approve your recommended fixes" (1–3).
Status: Done (committed ae542f7)
- `[x]` Check (deck/crlb_best_check.py → crlb_best_check.json): one source, CRLB lowest everywhere (Lite ties
  0.805 vs 0.796 on Synth→Synth). Pairs, GOSPA vs CRLB·√2, paired test, 12 cells:
  - Below: Lite 9, DoAFormer 4, DU-MFOCUSS 2; no classical row
  - Top SNR third: no row below in any cell; bottom third: Lite 10, DoAFormer 9, DU 2 → prior bias at low SNR
  - Gap slope on Synth→Synth: networks 0.83–0.94, ML-2D 0.97–1.01 (shrink toward the training range)
  - Not the cause: GOSPA cap ≤ 6 %; true-parameter bound +1 to +10 %; crb_scene sound (no negative diagonal)
  - Sonnet verifier: 5 confirmed; corrected the single-source tie, DoAFormer's 2 borderline cells, the +10 %
- `[x]` Long deck (Compact Heatmap): GOSPA tables' CRLB row = RMS bound × √M (was the per-source median);
  legend fixed, stale "12 of 15" comment removed; RMS appendix shows the RMS bound (misses skipped: said so);
  companion "GOSPA and the CRLB" slide: GOSPA★ from the RMS bound, MAP★ keeps the median; _crlb text on GOSPA's scale
- `[x]` Implementation deck: "Why the learned rows go below the two-source CRLB" from the check's JSON
  (dropped "GOSPA caps / RMS drops misses" as reasons)
- `[x]` All decks rebuilt
- `[x]` 2026-12-03: the generator-shift tables had been missed (impl shift slide, long decks' shift slide ②);
  they now show CRLB·√M too (shift cells are pairs: 0.29 → 0.41 at reuse ≥25, SNR 30–40 dB)

## Task 62: Networks and classical rows at their optimum; DU prior-refine slide; algorithm block deck
Date: 2026-12-07
Request: why SubspaceNet got worse, fix it; why DoAFormer trails Lite, fix both; all others to their optimum;
a slide on DU's prior refine; a new deck of every algorithm block by block. "Do what you recommend and implement";
20,000 training scenes, but no larger networks (memory matters).
Status: Done; committed 965470a (2026-12-09). The user confirmed Lite as the implementation choice (cheaper to
implement) and wants both DoAFormers in the tables: the implementation deck's closing tables (GOSPA; RMS and MD) now
show Lite (chosen) and DoAFormer side by side (2026-12-09)
- Findings (read-only, scratchpad snet_swap.py / lite_vs_dfm.py, 400 bench scenes per cell, Synth→Synth):
  - SubspaceNet old net: 3.92 on 0°-phase mp15, 5.88 on random phase; new net 5.68; new + ML refine 4.85
    vs MUSIC + ML refine 4.68 → the 11-30 retrain trails its classical special case (bug)
  - DoAFormer net beats Lite's net alone (reuse15 3.26 vs 3.61, mp15 3.42 vs 3.81); full Lite 2.87 / 2.85:
    Lite's lead is its σ head + MAP readout, which DoAFormer lacks (its refine skips pairs < 60° apart)
- `[x]` A: SubspaceNet: r = 0 init (= MUSIC at start), epoch-0 validation, 20k scenes (same 43k weights).
  Plain refine trails MUSIC + ML refine (dev 0/13/2); DU's prior and a tuned prior trail too
  (deck/ssn_prior_tune.py). ADOPTED: eval_150.two_start / ssn_refine — refine from the net's AND MUSIC's
  angles, keep the smaller resid, then the edge drop: dev 4/11/0, held-out 6/9/0 vs MUSIC + ML refine.
  Row label "SubspaceNet + ML refine"; hidden raw row "SubspaceNet-MUSIC (raw)".
  After the bench (its 3 Sim→Sim pair cells: refine trails raw): per-domain last stage, decided on dev by
  deck/ssn_domain_check.py (rule fixed first): the DataSim-trained net reports its own angles (dev vs refine 1/4/0,
  vs MUSIC + ML refine 1/4/0; held-out 2/3/0 both); the synthetic net keeps the refine (raw trails it in 4 dev cells).
  eval_150.SSN_REFINE_DOMS = ("synth",); bench row rescored with `--add SubspaceNet-MUSIC` (backup eval_150_pre_ssndom)
- `[x]` B: DoAFormer = DoAFormerLite class at DoAFormer's size (d 96, 3 + 2 layers, FFN 192; 451,876 weights,
  +97 for σ). Dropout 0.1 under-fit (train loss −0.38 vs Lite −0.90) → dropout 0 (−2.37): vs Lite dev
  2/13/0, held-out 3/11/1. Lite on 20k: dev 6/9/0, held-out 4/11/0; one-source β kept at the ML peak unless
  another β wins on validation by paired bootstrap. Hidden raw row "DoAFormer (raw)" (μ)
- `[x]` C: classical: MFOCUSS pair λ 3e-4 kept on the new generator; edge drop kept; MUSIC + prior trails
  (classical rows keep the plain refine)
- `[x]` D: bench rerun + `--add SubspaceNet-MUSIC` (pair-cell mean GOSPA: SubspaceNet 5.20 → 4.22, vs MUSIC + ML
  refine 9/6/0; DoAFormer 3.58 → 3.13, vs Lite 3/12/0, was 0/4/11; Lite 3.29 → 3.20, trails old Lite only in
  mp25 Synth→Sim 3.14 → 3.35); held-out; hof_parity PASS; reference agent (Hof MATLAB, scenes 200–209 of all 15
  cells): ports and bench traces exact, non-network rows bit-identical to pre_dec07; seed_verify PASS;
  self-verify 13/13 confirmed (8 stale texts fixed). GUI check round 24 FAIL (false duplicate alarm on SubspaceNet's
  deployed row) → fixed via eval_150 meta.ssn_refine (export + runChecks), round 24.1 PASS, no open rows
- `[x]` E: DU prior-refine slide (what + why + example plot) in all decks; Task 62 journey slides
  (add_t62_ssn_slide, add_t62_former_slide); rebuild all decks. Implementation deck: DoAFormer now ranks first
  (102 won / 0 lost; Lite 99/3); Lite stays CHOSEN for memory (11× fewer weights, ties 12 of 15 cells),
  the slides say where it trails (build_impl_deck FIRST / CHOSEN) — user to confirm
- `[x]` F: new deck deck/build_algo_deck.py: every algorithm, block diagram → block slides (LaTeX, plot, legend,
  why) → pseudocode; SubspaceNet block 6 "Two-start ML refine"; impl deck DoAFormer section follows the MAP model
  (deck/doaformer_blocks.py). Design-presentation verifier: diagrams and pseudocode PASS; fixed MFOCUSS prune
  threshold (was 1e-15 on the slide, code 10^(-150/20)), legend gaps, sentences > 17 words; 4 bullets per block
  slide kept (does / in→out / why, as the request asked "why each block")

## Task 63: DoA Explorer — a new GUI to understand, run and compare every algorithm
Date: 2026-12-09
Request: per algorithm, run any parameter setup and see Monte Carlo and debug plots; block diagram per algorithm in
tabs opened by buttons; clickable blocks open a demo (LaTeX + plots); the user must understand the flow; purpose: see
each algorithm's performance and why one is best. Design approved: the new page REPLACES doa_verify.html (archived
outside the served folder); seed runner endpoints, check_hard_seed and the export stay.
Status: Done (open items below)
- `[x]` 1: registry (generated from code defaults), run endpoints, per-algorithm timing, parity vs bench traces
  - deck/explorer/engine.py + api.py, served by seed_server :8790; parity.py: 10 algorithms recomputed = stored
    (max 5e-7 deg, 0 mismatches on 300 scenes each); 10 sensitivity setups move estimates, state restored
- `[x]` 2: Flow + Estimator tabs (candidates with CIs, Monte Carlo, paired deltas, compare)
- `[x]` 3: Debug stepper, Scene and Refinement tabs (seed inspector, refine view, ingredients moved in)
- `[x]` 4: Algorithm tabs: blocks.json exported from deck/build_algo_deck.py, live block figures, KaTeX, pseudocode
- `[x]` 5: headless self-test (PASS 9/9), reference-check (MATCH), gui-check (PASS), commit
  - fixed on the way: torch grad mode per thread (debug/job threads), deep-link debug, false "still running"
    baseline note, block-diagram wrap and arrow labels, Flow table CI, Scene tab opens with a scene drawn
  - reference-check: Hof MATLAB (deck/hof_ref_run.m) = explorer on 120 scenes, max |diff| 0: MFOCUSS pair λ 1e-2,
    MFOCUSS deployed, IAA 5 iterations (scenes 21-30 of 4 cells)
  - gui-check: E 275 records, R 234; J round 1 PASS on all 219 comparable records, 12 rows (4 medium GUI bugs) fixed;
    rounds 2-5 re-checked the fixes (KaTeX in block values, deck section refs, colours per run, compare table,
    Scene-tab runs hidden, hashchange, horizontal per-cell plot, signed zeros incl. the Scene truth note, Score/Flow wording)
  - open, needs the user: DU block-1 deck figure (legend over the curve, no y titles) is the algorithm deck's own
    figure; Explorer slides in the decks (both done in Task 64)

## Task 64: Explorer slides in the decks; DU block-1 figure; the Run form's time estimate
Date: 2026-12-10
Request: "design the explorer slides and fix the DU figure"; design approved ("yes implement").
Status: Done (committed d865836)
- `[x]` 1: DU block-1 figure (du_1): legend above the axes, y titles, schedule lines labelled at their ends, whole
  decades; figure values unchanged; the explorer's figure cache is keyed on the figure code's mtime
- `[x]` 2: Explorer slides, numbers from JSON (deck/explorer/deck_data.py) and page shots (deck/explorer/shots.py):
  long decks +6 after Task 62 (overview, run, Monte Carlo, debug, blocks, checks); compact deck's GUI slide and
  verify box; implementation deck +1; algorithm deck +1 after the title; old GUI-check slide in the past tense
- `[x]` 3: Run form's time estimate (gui-check J7 FAIL on it): full-scene timing and scene skipping in parity.py;
  the combined time of the run and its deployed comparisons; runs take turns per scene (GIL contention made a
  batch 1.24-1.32x their sum, now 1.0x); progress ticks no longer redraw plots; the run route returns the full
  setup (a console TypeError while comparisons ran); the poll loop asks again after a dropped request
- `[x]` 4: checks: MATLAB reference MATCH (20 new scene runs, max |diff| 0), parity PASS, self-test 9/9,
  gui-check J7b PASS
  - open: the estimate reads about 0.7x of a batch under browser load (J7b row 3, low)
  - not done: DOAI_Status.pptx refresh (a user-edited copy, 77 slide titles not in its source deck)

## Task 65: Explorer — compare algorithms on any cell; per seed or CDF
Date: 2026-12-10
Request: "this table of choices makes no sense / we want to choose from the algorithms, ... as many algos we want,
and ... which scenario to see the plot in / ... make all the scenarios possible / make the mc with seed or cdf as we
did in the previous gui"; design approved ("yes implement").
Status: Done (committed a381398)
- `[x]` 1: Estimator tab: the Runs table (show / compare, up to 4) gave way to a Compare card: scenario and train → test
  selects (all 15 cells), a checklist of the 10 algorithms (any number; All / None / Chosen only), each deployed row
  from the stored bench; variants from "Run a variant" sit under their algorithm (hollow marker), "run on this cell"
- `[x]` 2: Monte Carlo on the chosen cell: one table row per ticked series, paired vs the chosen algorithm and (variants)
  vs their deployed setting; a Per seed | CDF chart of the per-scene GOSPA (the old page's two views); SNR,
  separation and estimate-vs-truth plots; the plots pool, GOSPA-per-cell plot and histogram removed
- `[x]` 3: runner: a paired comparison uses the scenes both runs share (a 40-scene variant pairs with the 400-scene
  bench); deployed rows quote the measured s / scene (*)
- `[x]` 4: checks: self-test 9/9 PASS; gui-check J8 PASS (530 of 530 records) and J8b PASS (20 of 20) after its low
  rows: a loading line (the runs list no longer summarises every stored run: 15 s -> 0.1 s, ~8 s on a cold runner),
  a scene outside a series says so, a one-source note, no empty axes, CDF floor text, Score bullet, CI bounds near 0
  - open: the Run form's estimate uses the deployed timing (a larger MFOCUSS λ ran ~5x slower than quoted)
- `[x]` 5: deck: Explorer slides re-shot; Monte Carlo slide split into "compare any algorithms on any cell" and
  "per seed or CDF"; check slide with rounds J8 and J8b; all decks rebuilt

## Task 66: Explorer — block figures waited behind "What makes it hard?"
Date: 2026-12-11
Request: "the drawing algorithm is not loading" (an algorithm tab's spinner); design approved ("yes").
Status: Done (committed a381398)
- `[x]` 1: cause: the ingredient study (/api/ingredients, ~2.5 min on a pair scene) held the runner's one lock for its
  whole run; block figures, the stepper and runs waited behind it (figures drawn 2.5 min after the request, in 2 s)
- `[x]` 2: seed_server.py: the study takes RUN_LOCK per draw; RUN_LOCK is a first-come, first-served lock
  (a plain Lock handed it straight back to the loop: a waiter sat out the whole loop)
- `[x]` 3: dbg.js: the study's "~1 min" became a live "N s so far" and the result states the time it took
- `[x]` 4: checks: study output identical to before (all but its time: 136 s before, 129 s alone after, 150-175 s
  while sharing the runner); block figures 4-9 s and the stepper 2-8 s while it runs (was 2.5 min); self-test 9/9
  PASS; one verifier PASS (5 of 5 claims)
  - open (pre-existing): pressing "What makes it hard?" before the scene has loaded clears the spinner (dbg.js:98)

## Task 67: Explorer — the Swin/Caps pilot designs as algorithms
Date: 2026-12-17
Request: "update the gui with the new algos / Check the gui results with the python wrappers that run the code for
sanity"; design approved ("Yes, implement with option A and trained figures").
Status: Done, committed 2026-12-17 (gui-check PASS; decks rebuilt); item 8 open: re-time the pilots
- `[x]` 1: engine.py: 5 pilot algorithms (swin, swin_a, swin_b, swin_c, caps), their trained weights per domain;
  stored rows from swincaps_pilot_bench.npz (gt and SNR asserted equal to the traces); "net only" = readout raw
- `[x]` 2: option A: Candidates "Rank with the pilot designs" — off: won / lost among the 10 bench rows, pilots
  "unranked"; on: all 15 (= build_swincaps_deck.rank_rows on the GUI's rows, seed 0)
- `[x]` 3: trained figures: pilot_figs.py draws each pilot tab's blocks with the domain's trained net on a pair scene
  (default: the deck's example); blocks.json from export_blocks.py (build_swincaps_deck's blk_step_* functions)
- `[x]` 4: Compare: pilot group last, never in the default ticks; Flow card tags pilot rows
- `[x]` 5: checks: engine vs pilot estimates max 9e-6°; PARITY PASS (8 algorithms, 20 scenes per cell);
  rank check PASS (order, won / lost, per-cell GOSPA); swincaps deck rebuilt identical (44 slides: text, notes,
  picture hashes); self-test PASS (8/8)
  - timing.json: the bench rows' times restored from the clean run; a parity run under another program's ~99 % CPU
    load timed everything ~4x slow; the pilot rows show "—" / "(not timed yet)" until a re-time on a quiet machine
- `[x]` 6: gui-check: E9 550 records, R9 568; J9 PASS on numbers (538 match, 0 real mismatches), 8 findings;
  fixed: stepper "Output" wording by readout and refinement, Caps MAP "why" (quoted Lite's 0 dB example), pilot
  figures in each algorithm's colour + legends off the data, a typed tab link opens its tab, one-source fallback
  line; R9b + J9b PASS; then the toggle's label on its own line ("as every deck" was wrong): R9c + J9c PASS
  - kept: deployed fresh-scene runs are pairing baselines only (J9 row 4); variant names; marginal colour pairs
- `[x]` 7: Explorer shots re-taken (+ cand_pilots, alg_pilot), explorer_check.json with rounds 9 and 9b; Swin/Caps
  deck +2 slides (the pilot designs in the Explorer); the block-tab slide's wording; all decks rebuilt
- `[ ]` 8: re-time the pilot rows (parity.py EXPLORER_PARITY_ALGS=swin,swin_a,swin_b,swin_c,caps) on a quiet machine
- `[x]` The user, 12-21: Swin/Caps stops here (both NO-GO after steps A–C); no joint pair pick for Swin, no
  follow-up on Caps' DataSim network. Item 8's re-time stays, with the general re-time
- `[x]` 9: the Swin/Caps deck's wording (user: "fix the deck wording too"): the readout's settings are tuned on
  validation (retrain_150.py), not re-tuned on dev scenes (slides 12, 25); export_blocks' GUI override for it dropped
  (blocks.json: only source2_hash changed); self-test 9/9 PASS

## Task 68: Progress presentation, one batch per major progress
Date: 2026-12-17
Request: "summarize in a progress presentation the bottom line, the considerations that led you to the bottom line,
performance comparison tables and the date of today. And from now on each major progress you will wrap up in a batch
of slides in this presentation. Make it easy and clear to follow"; design approved ("Yes, implement the progress deck
as designed").
Status: Done, committed 2026-12-17 with the frozen batch file (verifier: 10 of 10 claims confirmed)
- `[x]` 1: deck/build_progress_deck.py -> G:/My Drive/DOA_AI/DOA_AI_Progress.pptx: title, how to read, bottom line now,
  then each batch (divider, bottom line unless newest, considerations, tables, open items)
- `[x]` 2: batch 1 (17 Dec 2026, "Where we stand"): how we compare; what moved the numbers; Lite over DoAFormer; why
  the pilots stop; Table 1 ranking, Table 2 GOSPA per cell, Table 3 the pilots on the bench; open items
- `[x]` 3: numbers frozen once in data/simulations/results/progress/2026-12-17.json (from build_impl_deck and
  build_swincaps_deck); the slides read only that file
- `[x]` 4: rendered all 12 slides and looked; one-source card reworded (the rows tie at 1.15-1.16 deg, the bound
  0.87 deg); Table 2 notes why trained rows can go below the bound
- `[x]` 5: independent verifier (self-verify): 10 of 10 claims CONFIRMED (numbers re-derived from the bench and
  pilot files; Tables 1-2 equal the impl deck's, slide 8 the Swin/Caps verdict slide); fixed its two cosmetic notes

## Task 69: DU-MFOCUSS's λ and p inside (0, 1); per-layer views in the Explorer
Date: 2026-12-18 to 2026-12-20
Request: "du mfocuss should get sparse spectrum at the last step ... check what is the lambda and p and the mcp ...
i want to see it in graphs in the gui"; "P is between 0 and 1 but not exactly 0 and 1 / And lambda is also the same
borders"; design approved ("Yes, implement as designed"); then "lambda and p are oscillating ... verify me with graphs";
"implement option B with the penalty"; "keep today's form and resume the pipeline".
Status: Done (open items below)
- `[x]` A: GUI fixes: edge-skipped scenes show the beamscan in grey ("skipped"); the refine objective in neutral ink
- `[x]` B: Explorer Output sub-steps a–d (λ/p per layer, spectrum heat map with peaks, atoms per layer, last-layer
  stems); "MCP: none"; weak side lobes (< −20 dB) flagged
- `[x]` C: bounded log-odds map v_k = σ(logit v⁰_k + Δ_k), |Δ_k| ≤ 20; retrained both regimes, both domains;
  deck/du_bounds_check.py: every λ_k, p_k inside (0, 1)
- `[x]` Why each value: deck/du_layer_sweep.py (one block of 5 layers at a time, 200 synthetic validation scenes per
  regime): 0 of 360 single-block changes beat the trained schedule; a small end λ for pairs is worse than MFOCUSS
- `[x]` Option B (converging start → end schedule, train_du_hof.py --converge) lost on pairs (fell back to MFOCUSS);
  option A (penalty toward MFOCUSS, --penalty) kept the deployed schedule; the user kept today's form (12-20)
- `[x]` Prior re-tune (du_prior_refine.py): same pick (coh_ref, ±6°, w_inc 10^(17/8), w_coh 10^(13/8))
- `[x]` Bench DU rows (--add "DU-MFOCUSS (raw)", --add-count): only DU rows changed; deployed vs 2 Dec 0/14/1
  (beats/ties/trails), own output 1/11/3 (one-source cost of the bound: the 2 Dec DU used λ up to ~1e9); vs MFOCUSS
  unchanged (deployed 9/6/0, own 13/2/0)
- `[x]` MATLAB reference check: 150 of 150 scenes equal in estimates, support and iterations
  (du_bounds_refcheck.json); 8790 restarted on the final code (user-approved)
- `[x]` gui-check round 10: J10 PASS (162 of 162), 4 wording rows fixed in dbg.js, J10b PASS (16 of 16)
- `[x]` Verifier batch 1 (bounds, bench rows, tallies, sweep counts, prior, holdout): all CONFIRMED; the deployed
  row's one "trails" (multipath25 Synth→Synth) is marginal (CI [0.008, 0.201], a tie under another seed)
- `[x]` build_progress_deck.py: a stale ~$ lock file no longer diverts the save to preview.pptx
- `[x]` Regeneration: seed_verify PASS (5400, 0 mismatches), shift cells (only DU rows moved), DOA plots, MATLAB
  render, Hof parity PASS; Explorer parity PASS (15 algorithms, 15 sensitivity cases), explorer_check.json refreshed
- `[x]` timing.json: DU and MFOCUSS times kept from 12-17 (a re-timing under MATLAB load read 3–6× slower; reverted)
- `[x]` Every deck rebuilt; progress batch 2026-12-20 (slides 14–20); the algo deck went to
  data/simulations/Plots/algo/preview.pptx (DOA_Algorithms_Block_by_Block.pptx open in the user's PowerPoint)
- `[x]` interview_sizes.py: sizes for the new DU symbols; interview wording "shifts", not "factors"
- `[x]` Verifier batch 2 (deck numbers, timing, wording): all CONFIRMED after the interview wording fix
- `[x]` 2026-12-20, the user's decisions: the algo preview copied over Block_by_Block (closed); old decks
  DOA_Algorithms_for_Implementation_new/_rms and ReuseVsMultipath_V3_AllBullets_2 deleted (Drive trash)
- `[x]` CRLB wording (the user chose "reference"): the CRLB row and dashed line are a reference, not "the bound";
  the proper name and the unbiased-estimator math keep "bound" (impl, compact, interview, long deck); decks rebuilt
- `[x]` CRLB wording, round 2 (the user: "change those qualified bound sentences too"): qualified sentences say
  "the CRLB"/"the CRB" (impl, compact, interview, interview_deep, progress); long deck: "CRB (reference)" boxes,
  "the reference" (objectives), "CRLB (reference MAP)"; round 3 (verifier): table footers, CRB-per-scenario
  slides and gui_check.json's CRLB-check line say "CRB"/"reference"; decks rebuilt
- `[x]` The user, 12-21: keep the math. The CRB derivation, CRB benchmark, objectives, GOSPA-vs-CRLB and
  MAP-derivation slides keep "bound" in their math; the two titles now say "CRB — derivation (all scenarios)"
  and "CRB benchmark — why the estimators sit above the CRB"; "The CRB row" in the benchmark's subtitle
- `[x]` The peer session's engine.py provenance fix (K1–K4): approved by the user; the peer applies it
- `[x]` Committed only this task's hunks; the peer's hunks stay uncommitted (blocks.json exported for the commit)
- `[ ]` Open: re-time all algorithms on a quiet machine (with the five pilots)

## Task 70: MFOCUSS's λ and p per scene; DU-MFOCUSS on top; a nightly regression check
Date: 2026-12-22
Request: "take the lambda of hof and not the retired / implement both estimators with a parameter that switch
control betweens them / implement du after / update all the presentation and guis / invoke the verifications";
then a regression check with a golden stored on approval, a brief nightly run, and designed changes shown.
Status: Done; golden stored and nightly task installed on the user's approval (2026-12-22)
- `[x]` One source: MFOCUSS's λ is Hof's deployed lambda_rule (src/methods_pack/hof_lambda_rule.json, a byte copy);
  the retired table stays as lambda_model="threshold"; Explorer parameter "Lambda model"
- `[x]` Sweep (deck/mf_lp_sweep.py, 13 λ × 8 p) and two estimators (deck/mf_lp_fit.py → src/methods_pack/lp_estimator.py):
  tree (gridded, Hof's rule learner) and net (gridless); switch eval_150.LP_ESTIMATOR, "net" (mean validation
  5.02° vs tree 5.16°); new rows "MFOCUSS tuned" and "MFOCUSS tuned (raw)"; Explorer algorithm mft
- `[x]` DU-MFOCUSS anchored on MFOCUSS tuned (zero coefficients = tuned exactly), retrained both regimes, both domains;
  a re-anchored one-source start tried (0.955 vs 0.953), not adopted (du_single_lever.json)
- `[x]` Regression harness regress/ (regress.py run / golden --approve / intend; install_nightly.ps1); dry run NO_GOLDEN
- `[x]` MATLAB reference check: MATCH on 150 of 150 scenes (mf_lp_refcheck.json)
- `[x]` gui-check round 11: J11 PASS (168 of 168); rows S1 (load error text), S3 (sparsity sentence) fixed;
  J11b PASS (14 of 14); debug.py keys block figures on the loaded figure code (a stale server poisoned the cache)
- `[x]` Explorer selftest: 16 algorithms, LP_ESTIMATOR alias; deck_data.py passes EXPLORER_PORT to the selftest
  (it had tested the user's :8790 server); explorer_check.json: selftest 9/9, parity PASS, reference MATCH
- `[x]` Verifier: 10 of 10 claims CONFIRMED; one DU-vs-tuned tally (12/3/0) reads 11/4/0 under other bootstrap seeds
- `[x]` Every deck rebuilt; long deck slides 87–88; algo deck section 7 (MFOCUSS tuned); progress batch 2026-12-22
- `[x]` Golden stored on the user's approval: 20 rows × 15 cells × 8 scenes, commit 3daaad12 + uncommitted Task 70;
  a second run PASS; nightly task "DUNCS nightly regression" installed (02:30, wakes the PC, runs only while logged on)
- `[x]` Verifier: golden metrics recompute exactly (1200 of 1200); estimates equal the production traces on 14 rows,
  DoAFormer rows within 2e-5°, SubspaceNet rows one 0.0625° grid step on 6 scenes (float order: device/threads)
- `[x]` regress.py compare(): a NaN estimate now counts as a change (np.allclose, equal_nan)
- `[ ]` Open: the user's :8790 Explorer still runs the code from before this task (restart it to see MFOCUSS tuned)

## Task 71: Excel-driven regression, output in Hof's RegressionExcel format
Date: 2026-12-23
Request: "implement the Excel-driven regression / And also the output format of the regression excels as produced by
excel_core_wrapper"
Status: Done
- `[x]` Control Excel regress/Excel_Params_DUNCS_Regression.xlsx in Hof's control layout (Sheet1: Test_enable |
  testGroupName | testRowName | scenario | column | nScenes | algorithms | errLower/UpperTh_Percent | estTol_deg | notes;
  sheet Algorithms); 15 tests, 20 algorithms; `--control` reads another one
- `[x]` Fields per algorithm judged by Hof's cHHTest rule (Pass / Improved / Fail, thresholds ±0.01 %):
  Rms_GOSPA_deg, NMAP_Percent, MD_Percent, Rms_DfErr_Detected_deg, Changed_Scenes; verdicts unchanged
- `[x]` Output data/regress/RegressionExcels/RegressionExcel__Base__<time>.xlsx in Hof's layout (per-test sheets:
  Results · ErrorPercent · Pass/Fail; Summary), plus a Change column and the Summary's Verdict block
- `[x]` The 12-22 golden kept (not re-stored); runs PASS on 15 of 15; nightly 02:30 run of 12-23 PASS; scheduler test PASS
- `[x]` Fault injection: NaN, 0.01° move, lost/unlisted row, changed scenes, changed scorer → UNEXPECTED; registered →
  INTENDED; fewer scenes → PASS; more than the golden → NO_BASELINE; a NaN estimate no longer crashes the scorer
- `[x]` Verifier: claims 1–6 CONFIRMED; Hof's own writer (cHHTest/cExcelWriter via MATLAB) on the same data gives the
  same cells, formats and styles; left as is: Hof's off-by-one ranges (an empty extra column/row), its invisible colour
  scale on the Pass/Fail text, widths. Fixed after it: a misspelt test algorithm now raises; tests without a baseline
  are named in the verdict text; Improved font 9C6500 (Excel's Neutral); history.csv quoting
- `[x]` 12-23, on request: each Excel is also copied to Google Drive (regress.py DRIVE_XLS_DIR,
  G:/My Drive/DOA_AI/RegressionExcels); a failed copy is noted in the report, the verdict unchanged; --scratch stays off
  G:; the first 3 Excels copied by hand; run 23:31 PASS, its copy byte-identical and synced
- `[ ]` Note: on this PC Excel.Application is registered to WPS (et.exe), so Hof's MATLAB writer drives WPS, where its
  FormatColor/FormatConditions calls fail on doubles (int32 needed; Hof not edited)

## Task 72: One combined improvements document; interview deck gaps; duplicate decks pruned
Date: 2026-12-24
Request: "Wht do we have so many improvements presentations in th3 drive / Combone them to a single long docx with
table of content / And check that the interview presentation is covering all the important stuff ... design,
equations, plots, considerations"; then "yes, implement all three"
Status: Done
- `[x]` deck/build_improvements_doc.py writes G:/My Drive/DOA_AI/MFOCUSS_AI_Improvements_Combined.docx: Part 1 the
  Reworked deck (26), Part 2 Compact_Heatmap_AllBullets (129), Part 3 the full deck's slides Part 2 lacks plus 1
  V3-only slide (81); each slide a heading, its picture (WPS render, cached per deck hash), its text; a hyperlinked
  contents with page numbers from a WPS layout pass (0 of 239 off); A4 portrait, 313 pages; deck mtimes preserved
- `[x]` build_deck.py: LEAN_V1 and OUT_V2 retired (subset / duplicate of the base; the builder exits if set); base
  rebuild text-identical; Full_V2*, Lean_V1* and the stale 12-21 Compact_Heatmap_AllBullets.pptx (current: _2)
  moved to Drive's trash (6 files, restorable 30 days)
- `[x]` Interview deck (both variants; Full 152, Sanitized 89 slides; leak check 0 hits): C5 MFOCUSS tuned
  (block slides, from the algo deck); B6 training recipe
  (constants read from retrain_150.py); E6 designs tried and dropped; E7 one hard scene (figure from
  ml_refine_hard_seed.json, old and today); F6 "In depth" cards (training, tried, fails, real recordings,
  ESPRIT/root-MUSIC, regressions); E3/E4 MFOCUSS tuned row; G2 item 6 and F3 say "MFOCUSS tuned". Fixed on the way:
  interview_sizes.py Sizes for the mft symbols; sanitize.py drops "(Hof's camelCaseName)" brackets
- `[x]` Verifier (one, Sonnet; 12 claims): 9 CONFIRMED first round. Fixed after it: E6's stale ranks and typed counts
  (now read from swincaps_pilot_*.json, shift_cells_nets_wide.json, du_refine_gate.json, refine_edge_check_*.json;
  edge rules 4 of 48 trail, monotone 47 ties + 1 beat); Caps "ties" made exact (bench 9 of 12, held-out trails 5);
  docx Part 2 intro says its Part 1 duplicates appear only there; PROJECT_CONTEXT.md variant list. Re-check of
  claims 2 and 10: 2 CONFIRMED, 10's edge cell fixed to the verifier's count. Left: G:/My Drive/DOA_AI/Temp holds
  an old Full_V2 (user's folder, not touched)

## Task 73: Readable text in every viewer (phone / Drive preview)
Date: 2026-12-24
Request: "The agenda colors are white and cannot be seen by human eye, go over all the presentations and check and
fix bugs like this"; then "yes, implement all and fix DOAI_Status too"
Status: Done
- `[x]` Cause: python-pptx paragraph.font writes a:pPr/a:defRPr; PowerPoint/WPS apply it, phone and Drive viewers
  do not (white shape-style text on light buttons, black master text on dark bars, 18 pt). Scan of 15 decks:
  2,150 runs under 3:1 in that model, ~18 in PowerPoint's
- `[x]` deck/pptx_runs.py run_level_fonts: paragraph defaults onto every run (schema order kept, a run's own
  property wins); called before prs.save in the 7 builders. WPS renders of 12 sample slides: 8 pixel-identical,
  the rest only where intended
- `[x]` build_deck flow slide: each column header was drawn twice (dark under white); the dark copy is gone
- `[x]` Progress / Implementation: slide numbers on dark divider slides use pptx_runs.readable (COL_SUB_ON_DARK)
- `[x]` All 13 built decks rebuilt; DOAI_Status.pptx fixed in place on request (backup in
  data/simulations/results/backups/); the stale Compact_Heatmap_AllBullets_2 moved to Drive's trash. Rescan: 0
  paragraph-only colours, 0 runs under 3:1 in both models, 0 overlapping duplicates, in all 15 decks
- `[x]` Combined docx rebuilt from the new decks: 235 slides (26, 128, 81), 312 pages; Part 2 now also leaves out
  the Explorer slide, whose words match Reworked slide 21 after both read the same GUI-check record
- `[x]` Verifier (one, Sonnet; own contrast checker, 7 claims): all CONFIRMED; lowest contrast now 3.54:1; content
  diffs only data-driven (tasks.md, explorer_check.json)

## Task 74: GOSPA, MAP, RMS and MD instead of won/lost
Date: 2026-12-25
Request: "I dont understand this won and lost. Instead put gospa and map and rms and md"; then "yes, implement it
in both decks"
Status: Done
- `[x]` build_impl_deck: RANK = two-source GOSPA order (rows 1–9 as before; the baseline and beamscan swap to
  10/11); won/lost kept as RANK_WL for the Swin/Caps and progress decks (their output unchanged);
  mean_pair_of + MAP_SLOT; ranking slide: GOSPA, MAP, RMS, MD (two-source means), one-source GOSPA
- `[x]` Interview deck: A6, A7, A11, B5, D12 (steps 6–8: rank, MAP, RMS/MD; 4 new legend symbols), E1, E3, E5,
  G2; pairwise beats/ties/trails kept; "MAP %" told apart from the MAP readout
- `[x]` Rebuilt Implementation, Interview (Full + Sanitized; leak check 0), Progress, Swin/Caps, combined docx.
  WPS renders: the Implementation ranking table overlapped its bullets (Kind column wrapped), fixed. Full D12's
  legend continues on one extra slide (153 slides). Contrast scan: 0 runs under 3:1
- `[x]` Verifier (one, Sonnet, 7 claims): all CONFIRMED. Two findings, fixed and re-confirmed: MD means now come
  from the stored estimates (md_exact; the cells keep whole %, so DoAFormer read 0.2, is 0.3); "a miss costs
  7.1°" now "a missing angle", and MD is "the share not detected"

## Task 75: Interview decks in three parts: problem, algorithms, performance
Date: 2026-12-26
Request: "rearrange the DOA_AI_Interview presentations in a way that it will have the problem definition, with
full equations derivation and plots / the block diagram of each algorithm ... and why we chose each part of the
algorithm and what it helps with / performance comparison table and slides that will explain the tradeoff and
advantages and disadvantages of algorithms over the others and explain why"; design approved with defaults 1a–4a
Status: Done
- `[x]` Layout (build_interview_deck.py): opening; Part 1 problem (1.1–1.8, derivations 1.4–1.7); Part 2 the
  three families, then all 12 algo-deck sections (2.1–2.13, 2.9 = training), each derivation after its block;
  Part 3 performance (3.1–3.23: new 3.8 refine, 3.9 coherence, 3.10 domain shift, 3.11 SNR with CRLB per bin,
  3.12 DoAFormer vs Lite, 3.13–3.14 pros/cons); appendix Q&A 1–6 and cheat sheet. Talk and whiteboard folded in;
  B3 and B4 dropped. Labels A–G gone (asserted)
- `[x]` "Helps with" bullet on every block slide (59), from stored data plus two inference-only scripts:
  interview_crb_bins.py (CRLB per SNR bin; cell RMS = stored CRLB in 8/8) and interview_lite_ablate.py
  (Lite with μ, β or σ ablated; deployed = stored in 15/15)
- `[x]` Full only: deep dives ml1 (5 steps), iaa2 (6, with the inversion-lemma check), ssn3 (5); deep data adds
  by-hand IAA passes and the SubspaceNet R_z parts, asserted against production code
- `[x]` Symbols: deep keys renamed (etan, llik, cG); algo deck gains R_η, (·)⁺, Δη_g on the IAA block; a
  LEGEND_SPILL hook moves block legends that would shrink onto a continuation slide (Full)
- `[x]` Sanitized: SAN_MAP for code names (initByML, MFOCUSS_Core, DOA_BF, LP_ESTIMATOR), a LEAK pattern for
  Upper_snake names, picture alt text cleared to "Figure"; leak check 0 hits
- `[x]` Verifier (one, Sonnet, 10 claims): all CONFIRMED. Its findings, fixed: retraining gain within scene noise
  (caveat on 3.10, 3.22, Q&A), σ/β lines read as gains, a tie on 3.12, "≤1.7×10³" (is 1708), undefined g*, Δη_g,
  ⪰, the DU why-slide after its pseudocode, alt-text file names. Helps lines no longer repeat a number the
  block's Why bullet shows; shares under 10 % keep one decimal. Re-check (same verifier): 6/8 CONFIRMED; fixed
  g* on the MUSIC steps (2.5.3) and the noise wording (signed range: Lite's +0.07° is 0.05° above the untrained
  rows' −0.20…+0.02°); its "2.5 % shown as 2 %" was a misread (DU's share is 2.479 %)
- `[x]` Rebuilt Full (210 slides), Sanitized (139) and the algorithm deck (88). WPS renders of 15 slides; contrast
  scan 0 low-contrast runs. Other decks: inputs unchanged, not rebuilt
- `[x]` Explorer: blocks.json re-exported (IAA block 2 and pseudocode gain R_η, (·)⁺, Δη_g; a thin space in
  block 3). Self-test 8/8 PASS (0 KaTeX errors in 2,503 strings). Narrow GUI check (R + J, amendment 12): PASS;
  blank units cells for unitless rows are the app's convention (alg.js), accepted

## Task 76: Beginner primers for every algorithm in the interview decks
Date: 2026-12-26
Request: "read this paper and summarize it in a way that even a basic ee student who knows algebra and the basic
neural networks, will understand what is the flow of DOA Swin and the purpose in each step ... full equation
derivarion and block diagrams and plots ... this should be in the interview presentations / do the same process to
each one of the algorithms". The link (arXiv 2204.05585) is SwinNet, an RGB-D saliency paper, not DoA; the user then:
"use the papers you recomended before / and also do that for all the other algorithms as well"
Status: Done (2026-12-26)
- `[x]` Papers: Swin (arXiv 2103.14030) for DoA-Swin; classic papers for ML, ML-AP, MUSIC, (M-)FOCUSS, IAA, LISTA
  and unrolling, SubspaceNet (arXiv 2306.02271), transformer and DETR; our own code where no paper exists
- `[x]` Data: interview_primer_data.py → interview_primer.pkl (one-source seed 3, two-path seed 50; every
  by-hand step asserted against the production code)
- `[x]` interview_primer.py: per section the paper and idea, the flow in plain words, one slide per step
  (derivation, purpose, what breaks without it, a plot from the run), a worked example, the paper's claims vs
  the bench; 2.14 DoA-Swin (tried, dropped) is a primer plus pseudocode. Both variants
- `[x]` Build: Full 303 slides, Sanitized 230; leak check 0 hits in 69,045 strings; the expert slides are unchanged,
  except 2.12's symbol sizes in Full, which showed Lite's width (32) and now show DoAFormer's (96)
- `[x]` Reference check: beamscan, MUSIC, MFOCUSS, MFOCUSS tuned and IAA match the user's MATLAB code step by step. ML-2D
  and ML-AP are not in that code: re-derived. Production MUSIC estimates the source count; the primer gives it (stated)
- `[x]` Verifier (Sonnet), 4 rounds: 16, 4, 2, then 0 errors. Fixed: trend sentences, paper equations quoted with our
  constants, the legacy code's rules credited to us, plot symbols without a legend row

## Task 77: Student decks: a self-study course and a one-hour lecture
Date: 2026-12-26
Request: "make a new standalone deck and presentation for the students"; then "yes, build both student decks as described /
above each equation we want a title with explanation of that step of equation (one liner). do that througout all the
presentation"; then "add another line of explanation to each equation step and make each step asign a new parameter, as
done in papers, you can make the plots smaller [...] get another agent to go over all the slides and the equations and
verifiy that each step is fully understandable by someone who knows only basic ee coures"; then "yes, rewrite both
student decks this way, commit and push"
Status: Done (version 1 on 2026-12-26; version 2, the new step format, on 2026-12-27)
- `[x]` build_student_deck.py: DOA_AI_Students.pptx (124 slides: basics, 13 chapters, comparison) and
  DOA_AI_Students_Lecture.pptx (48 slides, about 57 minutes, speaker notes). Reuses interview_primer.SPECS; the
  interview decks are unchanged
- `[x]` student_text.py: a one-line title above every equation, student wording, 12 beginner recipes, lecture notes
- `[x]` Checks: leak check 0 hits (notes included), every equation titled, legends complete, at most 17 words a sentence
- `[x]` Verifier (Sonnet), 3 rounds. Fixed: phase sign against our array's data, MFOCUSS tuned offered as training-free,
  GOSPA called an average error, undefined words (new glossary slide), IAA's powers renamed P_g
- `[x]` Student reader (Sonnet) on version 1: 87 of 334 steps unclear, 186 define no new quantity
- `[x]` Version 2, student_steps.py: every step is a title, a definition (:=) of a new quantity and one plain line.
  Plots at most 2.2 in tall; ideas come before their use. Self-study 173 slides; lecture 79 slides, about 94 minutes,
  68 without the slides marked as skippable
- `[x]` Version 2, student reader, 3 rounds: self 372 of 382 steps clear, then all; lecture 167 of 173, then all
- `[x]` Version 2, verifier (Sonnet), 3 rounds: 4 wrong and 7 misleading, then 1 misleading, then PASS
- `[x]` This task's status line at 9a9b882 broke every builder that imports build_impl_deck (fill_of knows "Done" and
  "In progress" only): reworded
- `[x]` Interview decks corrected on the user's "Yes" (2026-12-27): DoA-Swin's step C also adds 10 covariance channels per
  bin; SubspaceNet's two-start refine is for the synthetic-trained net only. Verifier (Sonnet) PASS; student decks identical
- `[ ]` Interview primer slide "A delay is a phase" keeps e^{-j}; its "Sign" line covers it. Change only if the user asks

## Task 78: Student decks, version 3: block diagrams, one legend, derivation appendix
Date: 2026-12-27
Request: "slide 44: who is m, the strongest? how is m selected? you should draw block diagram and explain each block. and if
there is and equation step that is not straight foreward then put a button with hyperlink to an appendix [...] also add more
drawings of examples"; "the legend shgoud be in one place in a slide and contain only the necessary parameters for this
slide"; "the name of each algoruthm should be big in the colored title"; then "yes, rebuild both decks this way, update the
presentations, commit and push"
Status: Done (2026-12-28)
- `[x]` Title band with the algorithm's name in large letters and the step below it. Every chapter opens with a block diagram:
  its loops, a picture and one line per block. Step slides repeat it as a strip with the current block highlighted
- `[x]` One legend per slide, with only that slide's symbols; 37 basic symbols on one slide, one click away
- `[x]` Merged step slides (up to five steps) with two pictures each. Derivation appendix: a button there, a button back
- `[x]` Who is m (self-study slide 32): the number of the source that we move now. Source 1 is found first; then they take turns
- `[x]` DOA_AI_Students.pptx 157 slides (38 derivations); DOA_AI_Students_Lecture.pptx 81 slides (24 derivations), about 79
  minutes, 57 without the slides that can be skipped. The interview decks are unchanged
- `[x]` New files: student_blocks.py (diagrams, page plan), student_appendix.py (derivations, tested on the two scenes),
  student_figs.py (new drawings and plots)
- `[x]` Automatic checks: leak check 0 hits, every symbol explained, 1,052 links right, nothing leaves its slide
- `[x]` Student readers (Sonnet), 2 rounds: some steps confusing, none blocking; then PASS. Fixed: DU's second search had no
  slide, the fold and w(rho) had no formula, the plots for lambda did not match their steps
- `[x]` Verifier (Sonnet), 2 rounds: two wrong (arrows cut off, a scale in A1.3), one misleading (DU keeps edge angles); then PASS

## Task 79: Rules, exact words and checking tools saved for all sessions
Date: 2026-12-28
Request: "We should save the checking tools exact wordings and gabits to skills and instructions. If its global then all
the sessions should read and use it. Check about nested session of sub agents that do sun tasks as presentations updates,
verofying refressions, etc."; then "yes, implement this, commit and push"
Status: Done (2026-12-28)
- `[x]` Global, outside this repository (~/.claude): a section "Sessions, habits and agents" in the instructions; the newer
  slide rules, the user's exact words and a slide renderer in the design-presentation skill
- `[x]` Global agents: deck-updater, regression-checker, student-reader, verifier. They start no agents themselves
- `[x]` deck/README.md: build order, what needs a rebuild, open decks, checks
- `[x]` deck/tools: check_student_deck.py and dump_student_deck.py; build_student_deck.py saves its formula list for the latter
- `[x]` Tests: both tools give the results of the previous day (157 and 81 slides, 0 findings; the slides are identical).
  student-reader flags the old "move source m" slide; regression-checker reports the PASS of 12-28 (commit c48b934)
- `[x]` Verifier (Sonnet), 3 rounds: it rejected the claim planted as false. Fixed: two rules that contradicted each other,
  and the rebuild table and data order in deck/README.md. Its last two rows were fixed after round 3, as it asked
- `[x]` Self-study slide 39 and lecture slide 25: the lower plot's caption now explains its one-point dips (0/0 at the removed source)

## Task 80: False points out of the plots, and an agent that finds and fixes the decks' bugs
Date: 2026-12-28
Request: "yes, remove the false points, rebuild the four decks, commit and push / invoke an agent who he sole purpose is to
find all the bugs in the deck and solve them / write me back when he finishes solving all the bugs and problems he finds"
Status: Done (2026-12-29)
- `[x]` The one-point drops are gone from every plot of f_m: at the other source's angle f_m is 0/0, which the code clamps to 0.
  Student decks (2 plots), interview decks (4) and the shared block figures (12). The curves and the numbers are unchanged
- `[x]` The caption sentence about these dips (Task 79) is removed: nothing is left to explain
- `[x]` deck/tools/bug_hunt_brief.md: the brief for such an agent
- `[x]` 31 bugs found by two agents in the student and interview decks, fixed by the first, and confirmed by a separate verifier:
  the IAA peak width is 40° to 30° (not 50° to 37°); the array phase had the wrong sign in the interview decks; the beamscan
  filter often drops the second source ("hardly ever acts" was wrong); an update can lower the joint fit when the 3° rule forces
  a jump (5 of 400 runs); section numbers of another deck; second peaks outside the plot; curves told apart by colour only
- `[x]` 10 more points from the verifier and the student reader, fixed by the main session
- `[x]` deck/tools/run_with_marker_check.py: lists markers drawn outside their axes (0 left)
- `[x]` The block-by-block deck is rebuilt with the same corrections. The results tables and the networks are unchanged

## Task 81: Pentagon or ULA3: the performance comparison
Date: 2026-12-29
Request: "make the same performance research you did on the ula3, now on pentagon and cpmpare the results in a dditional tables
for this comparison, because we want to check if we should switch to pentagon from ula3 / update all the decks and presentations
and guis"; design approved: "yes, build the pentagon comparison as described, in a fresh session"
Status: In progress (design approved 2026-12-29: deck/pentagon/DESIGN.md)
- `[ ]` Pattern export, and its check against Hof's own steering
- `[ ]` The array setting; ULA3 numbers identical (regression)
- `[ ]` Full circle: scenes, peaks, refinement, scoring, networks
- `[ ]` Reference check of the classical methods against cArray
- `[ ]` Part A (150 MHz, front), part B (150 MHz, full circle), part C (310 MHz, front, both arrays)
- `[ ]` Part D: read the Hof session's results
- `[ ]` 3 sample slides and one sample view of the DoA Explorer, for the user's approval
- `[ ]` All decks and the Explorer

## Task 82: DOA_AI_Presentation, one presentation with every method explained once
Date: 2026-12-29
Request: "go over the DOA_AI_Interview_Sanitized deck and see that you have issues: / see what i wrote in the Hof repo regarding the
presentation issues of DF_Estimators_Interview_Sanitized / generalize the prompt there so the same concepts of how i want a presentation
will have, also will be here / make the new presentation: DOA_AI_Presentation and no need updating all the others"; "go with
recoimmendations i approve them ahead"
Status: Done (2026-12-29; design: deck/presentation/DESIGN.md)
- `[x]` Design, and the issues found in the Sanitized deck
- `[x]` New measurements: weak-peak rule on and off, plain ML refine from the networks' angles, own and fit run times
- `[x]` The order of a whole presentation is now a rule in the design-presentation skill
- `[x]` deck/build_presentation_deck.py builds the deck without findings: 216 slides, 811 links
- `[x]` Independent verifier: numbers, equations, wording, links (three rounds, every finding fixed)
- `[x]` Run times measured again on a free computer, and confirmed by a verifier's own timing
- `[x]` 2026-12-31, "That equation derivation is not clear to me": derivation A0.4 rewritten in eight steps on two slides (217 slides, 817 links)
- `[x]` 2026-12-31, "the beamscan equations are not clear [...] fix all equation and make then very clear": the beamscan starts from the most
  probable angle (three slides); 5 wrong lines and 27 unclear derivations rewritten; checked by a student reader and by a verifier against the
  code (223 slides, 859 links)
- `[x]` 2027-01-01, "Derivation A0.4 doesnt really explain the best signal for each angle": rewritten in sixteen steps on three slides; student
  reader: pass; verifier: equations and numbers confirmed, five wordings fixed (224 slides, 865 links)

## In Progress


## Backlog

- `[x]` ~~DUNCS on field data: swap the ESPRIT readout for MUSIC-over-recorded-A and relax the Toeplitz
  covariance prior (it assumes a ULA, which the measured manifold is not). See Task 6.~~
  Closed by the user, 2026-12-22: not relevant. The bench runs no DUNCS; its subspace network is
  SubspaceNet-MUSIC, which searches the recorded steering matrix and assumes no ULA.

## Completed

- `[x]` 
