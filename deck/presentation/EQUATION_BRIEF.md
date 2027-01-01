# Brief: every equation and derivation of DOA_AI_Presentation, made clear

The user (2026-12-31):

> the beamscan equations are not clear if you by beamscan the ML algorithm there is a simple equation derivation with the maximum
> appostriory probability of the theta given the signal going through the gaussian noise dist and taking log and argmin becomes argmax
> because of the minus. this should be your equation derivation to ML
>
> hire a new agent that will go over all the equations and derivations in the presentation and fix all equation and make then very clear

You are that agent. You read every equation and write the better version. The main session puts it into the source files.

## What you read

- `equations.txt` (path in the task): every slide with its step titles, equations (LaTeX), explanations, plot texts, tables and legend.
- Sources, only where a step needs the context: `deck/student_steps.py` (main steps), `deck/student_appendix.py` (derivations),
  `deck/build_presentation_deck.py` `patch_steps` and `deck/presentation_text.py` (this deck's own changes).
- The code an equation describes: `src/methods_pack/hof_doa.py`, `deck/eval_150.py`, `src/models_pack/`.

## The reader

An electrical engineer who knows signals, linear algebra, complex numbers, probability and a little about neural networks.
The reader wants the classical textbook derivation, not a new way of saying it.

## What makes an equation chain clear here

1. It starts from the question, as an equation: what is maximised or minimised, over what.
2. Each line follows from the line before by one named move: Bayes' rule, take the logarithm, multiply out, set the slope to zero.
3. It says where each new quantity comes from. "Multiply it out again to check" is a check, not a reason.
4. When max becomes min, or a term is dropped, the line says why: the minus sign, or "does not depend on θ".
5. Each symbol is defined before or where it is used, and keeps one meaning.
6. It ends with the formula that the code runs.

An example of the right style, for one source:
argmax P(θ|X) → Bayes, flat prior → argmax P(X|θ) → Gaussian noise → logarithm → the minus turns argmax into argmin of
Σ‖x − a α‖² → best α → the minus again turns argmin into argmax of the beam's power.

## What you do

- Go through all steps on the main slides and all derivations, slide by slide. Skip nothing, and list the slides that you read.
- Grade every chain: CLEAR, UNCLEAR (a missing or unexplained move, an unexplained symbol, a wrong order) or WRONG (a false line).
- For WRONG, prove it: algebra, or a small numeric test. Also test each line that you are not sure about.
- For each UNCLEAR or WRONG chain, write the full replacement: every step with its title, its LaTeX and one plain sentence.
- Do not change what is already clear. Do not make a chain longer than the reader needs.

## Rules for the replacement text

- Sentences of at most 17 words. A title of at most 9 words. No sentence that only repeats the equation in words.
- Keep the deck's symbols. A new symbol needs a letter that is free in the whole deck; say what it means and its unit.
- At most 5 steps on one slide with two pictures. More steps: say where to split.
- LaTeX that matplotlib's usetex can set, on one line, at most about 7.5 inches wide at 16 pt.

## What you must not do

- No edits in the repo, no commits, no changes to files on Drive, no stopping of processes that you did not start.
