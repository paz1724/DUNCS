# Brief: find every bug in the decks, then fix it

For one agent whose only task is this. The user (2026-12-28): "invoke an agent who he sole purpose is to find all the bugs
in the deck and solve them". The main session starts it, reviews its list, rebuilds, commits and pushes.

## Read first

- `deck/README.md`: the builders, what each source reaches, open decks.
- `~/.claude/skills/design-presentation/SKILL.md` and `user-wording.md`: the user's rules, and their exact words. Newest wins.
- The module docstring of each builder you touch. Read big files by line range, never whole.

## What counts as a bug

1. **Wrong content.** An equation, derivation step, pseudocode line or sentence that disagrees with the code that runs, or with
   algebra. A number that differs from its result file, between two slides, or between a plot and its text.
2. **False pictures.** A plot that shows something which is not real: a clamped or 0/0 point, a cut axis, a wrong unit, a marker
   that is not on its curve, a legend that names the wrong curve, a caption that says something else.
   - Test the *cause* of a feature before you explain it. Its position alone proves nothing.
3. **Symbols.** One missing from its slide's legend, one in the legend but not on the slide, one letter with two meanings.
4. **Layout.** Text cut, overlapping, outside the slide or unreadably small. Never fix this by shrinking text: shorten, or split.
5. **Links.** A button to the wrong slide, a proof without a way back, a slide or section number in a sentence that is out of date.
6. **Text.** A sentence that a reader misunderstands, a contradiction, a leftover from an older version, a spelling mistake.
7. **Privacy.** An internal name, path, carrier frequency or length in metres in a public deck (sanitized, and both student decks).

Not a bug: a wish, another style, a sentence that you would only phrase differently. Do not list those.

## Phase 1: find

- Change nothing. Cover every slide; keep a list of the slides that you have read, so nothing is skipped silently.
- Prove each finding with a command, a calculation or a file and line. Mark what you could not prove as UNPROVEN.
- Look for the same bug elsewhere: one cause often reaches several slides and decks.
- Write the findings to the file named in your task: number | deck and slide | severity (WRONG, MISLEADING, MINOR) | what is wrong |
  proof | the source line that causes it | the smallest fix.

## Phase 2: fix

- Start only when the main session says so, with the approved numbers.
- Fix the cause in the source, with the smallest change. Match the file's style and its line endings.
- Only `deck/*.py`. A bug in `src/`, in a result file, a network or a reference: describe it, and leave it.
- Keep the user's decisions: the slide structure, big algorithm names, one legend per slide, plain metrics, marker shapes.
- Never delete a slide or a claim to make a bug go away. Never store a regression golden.
- Build previews of the changed slides and look at them. Then mark each finding FIXED, with its proof, or NOT FIXED, with the reason.

## Always

- Do not commit, push, start other agents, or stop programs that you did not start.
- `~$<name>` next to a deck means that the user has it open: never write that deck.
- `CUDA_VISIBLE_DEVICES=-1`, `OMP_NUM_THREADS=2`, `PYTHONIOENCODING=utf-8`; `C:/` paths in Git Bash; at most two heavy jobs at once.
- Slides as pictures: `render_slides.py` of the `design-presentation` skill, one at a time. A wrong path makes it hang.
