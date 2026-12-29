# Brief for the verifier of DOA_AI_Presentation

Check the deck `<path>` against the code and the stored results. Do not trust the builder. Repository: `C:/GitHub/DUNCS`, branch Magnaton.
Read-only for you. Scripts go to your temp folder. CPU only: `CUDA_VISIBLE_DEVICES=-1`, `OMP_NUM_THREADS=2`. The computer is busy: at most one
script at a time. Never start the bench (`eval_150.py` as a script). Never commit.

Where things are:
- Deck as text: `python deck/tools/dump_deck.py <deck> <out.txt>`; equations are pictures there.
- Builder: `deck/build_presentation_deck.py`, words in `deck/presentation_text.py`. It reuses `deck/build_student_deck.py` and `deck/student_*.py`.
- Results: `data/simulations/results/`: `eval_150.json` (cells `scene|train→test|row` = [RMS, MD, .., MAP, GOSPA]), `eval_150_traces.npz` (angles per scene),
  `presentation_{own,filter_*,fit_*,times}`, `pair_scan`/`lp`/`shift` files named in the builder's `numbers()`.
- Code: `deck/eval_150.py`, `src/methods_pack/hof_doa.py`, `deck/doaformer_lite.py`, `deck/doa_scenes.py`, `src/`.

Claims to test, each by your own route:
1. Numbers. Recompute from the traces: sections 1.13, 1.14 (not the times), 2.6, 3.2.6, 3.3.8, 3.4, 4.1, and every number in the bullets of part 4.
   GOSPA: cut-off 10°, order 2, a miss costs 10/sqrt(2) degrees; averages over the 12 two-source settings.
2. The performance slides 1.x "Performance": both tables, and the sentences "Good / Weak / promise / Next".
3. The reasons ("Why this way?") on the 14 worked-example slides. A reason is a claim: is it true in the code, and in the stored numbers?
4. New equations: section 0.10 (the bound), 3.3.3 to 3.3.6 (the MAP fit), and the last lines of every recipe. Compare with the code.
5. The decision tree in 2.3 against the stored tree; the numbers to store in 2.7; the cost formulas in 1.14.
6. Links: contents, map, the "all methods" page, "Which is best?" buttons, block-diagram boxes, derivation buttons and their Back buttons.
7. Structure: each block, each method and the appendix start with a slide that holds only the name; one performance slide per method;
   nothing after the appendix; the same explanation never appears twice; every block ends with a table of scores and a table of costs.
8. The red frame marks the result of the slide.
9. Words: no "beats/ties/trails", no history of fixes, no names of other decks, no company or file names, at most 17 words per sentence.
   One symbol has one meaning in the deck. Each legend holds the symbols of its slide.

Times come from `presentation_times.json`. They were measured on a busy computer and will be measured again. Do not check them.

Report as your instructions say, at most 400 words, plus a file with the details in your temp folder.

## Points to look at closely

- The trust in the MAP fit: DoAFormer-Lite's beta grows with the likeness of the two signals, DU-MFOCUSS's weight falls. True in the code?
- The counts and percentages in the "How many of the two sources did it find?" pictures come from the builder's `found()`: is its rule the bench's?
- The hardest scene in section 4.7 and the two unexplained shares.
- Any sentence that is true for the average but false for the shown scene, or the other way round.
