# DOA_AI_Presentation: approved design (Task 82)

## The request, in the user's words

- 2026-12-29: "go over the DOA_AI_Interview_Sanitized deck and see that you have issues: / see what i wrote in the Hof repo regarding the
  presentation issues of DF_Estimators_Interview_Sanitized / generalize the prompt there so the same concepts of how i want a presentation
  will have, also will be here / make the new presentation: DOA_AI_Presentation and no need updating all the others"
- 2026-12-29, before seeing the samples: "i will not be here for the next 10 hours, go with recoimmendations i approve them ahead"
- The 13 points about the Hof deck are in `~/.claude/skills/design-presentation/user-wording.md` (2026-12-29).

## What was wrong in DOA_AI_Interview_Sanitized (230 slides)

| Issue | Where |
|---|---|
| Every method explained twice | 90 primer slides and 94 block-by-block slides for the same 13 methods |
| The final ML fit explained seven times | its own chapter, and again inside six methods |
| Performance in three places | "Helps with" lines, "claims against our bench", and Part 3 |
| Two legends on one slide | 67 slides |
| "beats / ties / trails", old code as a reason, history of fixes | up to 33, 40 and 5 slides |
| No title slides, no linked map, no framed results | the whole deck |
| Interview material | pitch, Q&A, cheat sheets |

## The new deck

- File: `G:/My Drive/DOA_AI/DOA_AI_Presentation.pptx`. Builder: `deck/build_presentation_deck.py`, on the student deck's machinery.
- No other deck is changed or rebuilt. The Sanitized deck stays as it is.
- Order:
  1. Title, contents with links.
  2. The problem: title slide, scene and equations, model, coherence, bound, how we score.
  3. The system map: the root of all links. Every slide has a "Map" button.
  4. Block 1, First estimate: title slide, linked methods slide, one pass per method, scores, trade-offs.
  5. Block 2, The settings lambda and p: fixed, tree, small network, learned per layer; comparison.
  6. Block 3, Final fit: none, ML refine, MAP with fixed width, MAP with learned width; comparison.
  7. Results and choice.
  8. Appendix: title slide, derivations, common symbols. Nothing after it.
- One pass per method: title slide, idea, block diagram, steps (result in a frame), pseudocode, worked example, ONE performance slide.
- Block 1 scores each method's own output. Block 3 shows what each fit adds. So no number appears twice.

## Answers to the user's first two points, applied here

| Question | Measured answer | What the deck says |
|---|---|---|
| Why drop weak peaks when the number of sources is known? | the raw output gets worse, the output after the final fit gets better in all 4 clean pair cells | the reason, with the numbers |
| Does the edge guard matter? | almost no effect on pairs | one line, not a block |
| Do lambda and p per scene matter? | raw 6.84 to 6.01 deg; after the final fit 4.35 to 4.32 deg | said openly in block 2 |
| Prior refine and MAP readout: two ideas? | no, one: likelihood plus a prior around the proposed angle | one MAP fit in block 3 |

No algorithm code changes.

## Checks

- The builder's own: links, layout, leaks, one legend per slide, every symbol explained.
- One Sonnet verifier for numbers, equations and wording. Pictures of changed slides, at most 5 per round.

## Decided while building (2026-12-29)

- One fixed pair and the small tree have one slide each in block 2, so they have no title slide of their own.
- DoA-Swin hands over to block 3 like the other methods. Its own copy of the MAP fit is gone.
- The red frame sits on the slide's result, which is not always the last step: `FRAME` in the builder.
- The missed share is counted from the stored angles. The bench table holds whole percents only.
- DoAFormer-Lite trusts the data more when the two signals are alike, DU-MFOCUSS less. So the deck states no common rule.
- The run times: one thread at high priority, the best of 15 runs per scene (5 for the two slow methods). Measured 2026-12-29 at 08:35,
  on a computer that was 15 to 20 % busy. With the final fit they are 0.4 to 1.5 times the values of 2026-12-22.
  An earlier run the same night, on a full computer, gave up to 5 times those values. It is replaced.
  The script stores the load. Above 35 % the slides say by themselves that the computer was busy.
- Picking λ and p takes 0.15 ms of about 12 ms (six scenes). MFOCUSS is slower with them: it runs 44 layers on average, not 37,
  and keeps 299 angles in each, not 251.
- SubspaceNet's final fit also starts from MUSIC's angles, so its total time includes MUSIC.
- 2026-12-31: derivation A0.4 (least squares) takes two slides, steps 1 to 3 and 4 to 8. (Replaced on 2027-01-01, see below.) The old slide was right, but it never said where the
  best signal comes from. `part` and `then` in student_appendix.py split a derivation; the student decks get it at their next build.
- 2026-12-31: all equations and derivations were reviewed (brief `EQUATION_BRIEF.md`, findings `EQUATION_FINDINGS.md`, tests `check_equations.py`).
  - The beamscan starts from the most probable angle: Bayes' rule, flat prior, Gaussian noise, logarithm, best signal, strongest beam (three slides, first in its section).
  - MFOCUSS shows the textbook solve and, on a slide of its own, the variant that our code runs. The picture asserts that its rows are the code's rows.
  - The bound says where J comes from: a new derivation, checked by moving the angles a little. Its formula did not change.
  - The decoder of DoAFormer takes two slides: its three updates in the code's order with four joined heads, then the outputs with their offsets.
  - Checked by a student reader (17 points in round 1, none confusing in round 2) and by a verifier against the code (6 points, all fixed).
  - A step that only applies a rule and defines nothing is marked `rule=True` in student_steps.py.
- 2027-01-01: derivation A0.4 (best signal) is rewritten on three slides: what 'best' means, find it, why it makes sense. The old one completed
  a square: right, but the best signal came from nowhere. Now: most probable signal, size and phase, zero slope, upward bend. Then two reasons:
  it is the weighted average of the antennas' own guesses, and any other signal adds power. Example: the one-source scene, at 53.7 and 20 degrees.
  `SA.slides` and `der_nav` now allow a derivation on any number of slides.
  Student reader: pass. Verifier: every equation and number confirmed; five sentences were true only under a condition and are fixed.

## Checked by the verifier (brief: `VERIFY_BRIEF.md`)

- Round 1: GOSPA, MAP score, RMS, the new equations, the tree and the links were confirmed. 13 texts or numbers were wrong or unclear; all are fixed.
- Round 2 (`VERIFY_ROUND2.md`, 28 changed slides): 11 of the 13 fixes, the tree and the run times confirmed. Two were not right yet:
  a pair called "the best" that was only chosen on training scenes, and a word printed three times. Both are fixed, and the builder
  now refuses a wording rule that applies to its own result.
- Round 3 (a second verifier, the last changed slides): all confirmed but one. Slide 171 showed times without the remark on the busy computer.
  Fixed, and three sentences about the joint search now give a ratio instead of milliseconds.
- Round 4 (a verifier's own timing of the new run times): all within 26 %. SubspaceNet's total lacked MUSIC's time, and slide 142 named only
  half of the reason for the slower MFOCUSS. Both are fixed.
