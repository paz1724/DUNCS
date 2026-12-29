"""The own text of DOA_AI_Presentation (Task 82, 2026-12-29). The equation steps, pictures and block diagrams come from the
student decks (student_steps, student_blocks, student_figs); the numbers come from build_presentation_deck.numbers().

The user's rules for a presentation (2026-12-29): contents with links; a title slide per block, only its name; the block
diagram as the root of the links; the final equation in a frame; performance once per block; a comparison of all options of
a block by performance, memory, complexity and run time; no duplicates; nothing after the appendix; and a reason for every
design choice, or the simpler choice.

ORDER    block 1's methods in the deck's order
REASONS  key -> [(our choice, why)], every reason measured or stated as a plain fact
VERDICT  key -> the bullets of its performance slide
WORDING  ordered replacements for the student texts; PLOT_WORDING the same for equations and plots (regular expressions)
"""

ORDER = ("ml", "ml2d", "mlap", "music", "mfocuss", "iaa", "du", "ssn", "dfm", "lite", "swin")
NAMES = {"ml": "Beamscan", "ml2d": "Joint ML search", "mlap": "Alternating projection", "music": "MUSIC", "mfocuss": "MFOCUSS",
         "mft": "MFOCUSS tuned", "iaa": "IAA", "du": "DU-MFOCUSS", "ssn": "SubspaceNet", "dfm": "DoAFormer", "lite": "DoAFormer-Lite",
         "swin": "DoA-Swin"}
WORK = {"ml": r"$G\,N\,T$", "ml2d": r"$G^2N$", "mlap": r"rounds $\times\,G\,N^2$", "music": r"$G\,N^2+N^3$", "mfocuss": r"$K\,G\,N^2$",
        "mft": r"$K\,G\,N^2$", "iaa": r"$K\,G\,N^2$", "du": r"$K\,G\,N^2$", "ssn": r"network $+\;G\,N^2+N^3$", "dfm": "one network run",
        "lite": "one network run", "swin": "spectra $+$ one network run"}
WEAK = {"ml": "merges two sources into one", "ml2d": "tries every pair: slow", "mlap": "can stop on a wrong hill", "music": "often one peak for two sources",
        "mfocuss": "places sources only roughly", "mft": "needs its small network", "iaa": "wide hills; slow reference code", "du": "needs training and MFOCUSS",
        "ssn": "still needs a peak search", "dfm": "the largest memory", "lite": "small offsets for one source",
        "swin": "its spectra hide two paths"}


def reasons(n):
    """n: the numbers (build_presentation_deck.numbers)."""
    return {
        "ml": [("The array's own response table", "Real antennas differ from the ideal formula. The table holds their true phases."),
               ("Grid step 0.1°", f"It is far finer than the best one-source error, {n.one['ml']:.2f}°."),
               ("No answer at the grid's end", "The hill goes on outside, so its top is unknown. This is rare."),
               ("Weak peaks are dropped", "The same rule as for MUSIC, where we measured it (section 1.5).")],
        "ml2d": [("Every pair is tried", "No starting guess, so no wrong start. This makes it our reference."),
                 ("Pairs closer than 3° are skipped", "Two nearly equal fingerprints fit almost anything. The result would be noise."),
                 ("Only hilltops count", "A best value on the border of the allowed pairs is not a real best fit."),
                 ("No final fit after it", "It already is the best fit on this grid.")],
        "mlap": [("One angle at a time", f"Roughly {n.ap_gain} times faster than trying every pair."),
                 ("At least 3° between angles", "Else both angles could sit on the same source."),
                 ("At most 12 rounds", "Here the angles stand still after three."),
                 ("No final fit after it", "Block 3's refine is this same method, started elsewhere.")],
        "music": [("We drop weak peaks, although M is known",
                   f"Alone that costs accuracy. But on clean scenes the final fit then ends at {n.filt['with']:.2f}°, not {n.filt['without']:.2f}°."),
                  ("A dropped peak is found again", "The final fit adds it where the data want it. A false peak would mislead the fit."),
                  ("M is given to every method", "So we compare only the angles, not the counting."),
                  ("No answer at the grid's end", "The hill goes on outside, so its top is unknown. For pairs this is rare.")],
        "mfocuss": [("One price for all pairs", f"We tried five on practice scenes. λ = 0.0003 is best: {n.scan[0.01] - n.scan[0.0003]:.1f}° better than 0.01."),
                    ("Rows near zero are dropped", "Their weight can hardly grow again. Dropping them saves work."),
                    ("Every recording is scaled", "One price then suits loud and quiet recordings."),
                    ("Better settings per scene?", "Block 2 compares four ways to choose λ and p.")],
        "iaa": [("At most 10 passes", "The map hardly changes after that."),
                ("One angle per group of peaks", "One wide hill can carry several small peaks."),
                ("Weak peaks are dropped", "The same rule as for MUSIC (section 1.5)."),
                ("No price and no exponent", "Nothing to tune. That is its strong point.")],
        "du": [("We learn only λ and p", f"{n.n_du} numbers. Learning full matrices would take millions."),
               ("We start from block 2's settings", "With all shifts at zero it is exactly MFOCUSS tuned."),
               ("Training without slopes", "Dropped rows and picked peaks make the score jump. It has no useful slope."),
               ("The MAP fit after it, not the refine", f"{n.fit['du']['map']:.2f}° instead of {n.fit['du']['refine']:.2f}° (block 3).")],
        "ssn": [("The measured covariance stays in", "The network repairs it. It need not invent it."),
                ("MUSIC reads the result", "The array's table is exact. The network need not learn it."),
                ("The refine gets two starts", "Its own angles and MUSIC's. We keep the better fit."),
                ("One of two versions skips the refine", "On its realistic training data the refine did not help.")],
        "dfm": [("Covariance and snapshots are both tokens", "The average view and the raw data both reach the network."),
                ("One question per source", "The answer is a list. No peak search and no threshold."),
                ("No dropout in training", f"With it, the training loss stopped at {n.loss['0.1']:.1f}. Without it, it reached {n.loss['0']:.1f}."),
                ("The MAP fit after it, not the refine", f"{n.fit['dfm']['map']:.2f}° instead of {n.fit['dfm']['refine']:.2f}° (block 3).")],
        "lite": [("11 times fewer weights", f"It costs {round(n.end['lite'], 2) - round(n.end['dfm'], 2):.2f}° at the end, and saves {n.kb['dfm'] - n.kb['lite']:.0f} kB."),
                 ("A learned width σ per source", f"No gain: one constant width ends at {n.sig_const:.2f}°, the learned one at {n.end['lite']:.2f}°."),
                 ("So σ could go", "It costs nothing at run time. A simpler version is a next step."),
                 ("The MAP fit after it, not the refine", f"{n.fit['lite']['map']:.2f}° instead of {n.fit['lite']['refine']:.2f}° (block 3).")],
        "swin": [("Windows along the angle axis", "Attention over all 288 tokens would cost 36 times more scores."),
                 ("Three spectra as input", "They fail in different ways. But with two paths they fail together."),
                 ("An extra covariance token", f"It lowers the final error from {n.pilot['DoA-Swin']:.2f}° to {n.pilot['DoA-Swin-Tok']:.2f}°."),
                 ("We dropped the design", f"DoAFormer-Lite is simpler and ends at {n.end['lite']:.2f}°.")],
        "mft": [("A network, not a tree", f"{n.val['net']:.2f}° against {n.val['tree']:.2f}° on fresh practice scenes."),
                ("Seven features", "Each one tells something about noise, spacing or echoes."),
                ("Trained on the final score", "We tried many λ and p on training scenes. The network learned what scored best."),
                ("Is it worth it?", f"Only without the final fit. After it, {n.end['mft']:.2f}° against {n.end['mfocuss']:.2f}°.")],
        "ref": [("Climb, do not jump", "The highest hill may belong to noise. The first estimate chose a hill for a reason."),
                ("Missing sources are added", "Most methods sometimes show one peak for two sources. This repairs it."),
                ("An angle on the edge is dropped", "Its hill goes on outside. We tried two other rules; neither was clearly better."),
                ("Used after the methods that find peaks", "Not after the two transformers: there it makes the result worse.")],
        "map": [("Hold on to the first estimate", f"The plain refine moves DoAFormer from {n.own2['dfm']:.2f}° to {n.fit['dfm']['refine']:.2f}°. The MAP fit reaches {n.fit['dfm']['map']:.2f}°."),
                ("Two values of trust β", f"One value would do: {n.one_beta:.2f}° against {n.end['lite']:.2f}°."),
                ("Learned or constant width", f"No difference for DoAFormer-Lite: {n.end['lite']:.2f}° and {n.sig_const:.2f}°."),
                ("Search only near the estimate", "It is fast, and a far false hill cannot win.")]}


def verdict(n):
    o, e = n.own2, n.end
    return {
        "ml": [("Good:", f"one source. Its {n.one['ml']:.2f}° is as good as any method here."),
               ("Weak:", f"two sources. Their hills merge, and it misses {n.md['ml']:.0f} % of them."),
               ("Paper's promise:", "exact for one source. Our scores agree."),
               ("Next:", "fit both sources together (section 1.3).")],
        "ml2d": [("Good:", f"it misses only {n.md['ml2d']:.0f} % of the sources, and needs no first guess."),
                 ("Weak:", f"roughly {n.ap_gain} times slower than alternating projection. And with echoes, noise can make a wrong pair fit best."),
                 ("Paper's promise:", "separates sources inside one beam. Our scores agree."),
                 ("Next:", "the same score with less work (section 1.4).")],
        "mlap": [("Good:", f"roughly {n.ap_gain} times faster than the joint search, with the same score to climb."),
                 ("Weak:", f"it can stop on a wrong hill: {o['mlap']:.2f}° against the joint search's {o['ml2d']:.2f}°."),
                 ("Paper's promise:", f"the joint search's answer for less. True in {n.ap_same:.0f} % of 240 scenes."),
                 ("Next:", "a better start. That is the idea of block 3.")],
        "music": [("Good:", f"one source: {n.one['music']:.2f}°, as good as any method here."),
                  ("Weak:", f"two paths. It finds both in only {n.both['music'][0]:.0f} to {n.both['music'][1]:.0f} % of these scenes."),
                  ("Paper's promise:", "sharp peaks for close sources. True only without echoes, and not always."),
                  ("Next:", f"the final fit adds the missing source: {e['music']:.2f}° (block 3).")],
        "mfocuss": [("Good:", f"it gives two angles in {100 - n.short['mfocuss']:.0f} % of the two-source scenes."),
                    ("Weak:", f"the angles are rough: {n.rms['mfocuss']:.1f}° RMS, and {n.md['mfocuss']:.0f} % of the sources are missed."),
                    ("Paper's promise:", "few active angles from few snapshots. True, but not at the exact place."),
                    ("Next:", f"settings per scene (block 2), or the final fit: {e['mfocuss']:.2f}° (block 3).")],
        "iaa": [("Good:", "no settings to choose."),
                ("Weak:", f"close sources stay on one hill: it misses {n.md['iaa']:.0f} % of them."),
                ("Paper's promise:", "works with few snapshots and echoes. Not on our small array."),
                ("Next:", f"the final fit finds the second source: {e['iaa']:.2f}° (block 3).")],
        "du": [("Good:", f"{o['du']:.2f}°, against {o['mft']:.2f}° for the MFOCUSS tuned it starts from."),
               ("Weak:", f"two paths: {n.mp['du']:.2f}°, against {n.re['du']:.2f}° for independent sources."),
               ("Papers' promise:", f"few learned numbers improve a hand-made method. True with {n.n_du} numbers."),
               ("Next:", f"the MAP fit brings it to {e['du']:.2f}° (block 3).")],
        "ssn": [("Good:", f"the best of the methods that read a spectrum: {o['ssn']:.2f}°."),
                ("Weak:", "it needs training, and still a peak search."),
                ("Paper's promise:", f"it repairs echoes. Yes: two paths give {n.mp['ssn']:.2f}°, MUSIC alone {n.mp['music']:.2f}°."),
                ("Next:", f"the refine adds little: {e['ssn']:.2f}° (block 3).")],
        "dfm": [("Good:", f"the lowest own error for two sources: {o['dfm']:.2f}°. It almost never misses one."),
                ("Weak:", f"small offsets: one source gives {n.one['dfm']:.2f}°, the beamscan {n.one['ml']:.2f}°."),
                ("Papers' promise:", "a list of answers without a peak search. True."),
                ("Next:", f"the MAP fit removes the offsets: {e['dfm']:.2f}° (block 3).")],
        "lite": [("Good:", f"{o['lite']:.2f}°, close to DoAFormer's {o['dfm']:.2f}°, with {n.kb['lite']:.0f} kB of weights."),
                 ("Weak:", f"small offsets: one source gives {n.one['lite']:.2f}°, the beamscan {n.one['ml']:.2f}°."),
                 ("We expected:", "a small loss for a small network. That is what we see."),
                 ("Next:", f"the MAP fit removes the offsets: {e['lite']:.2f}° (block 3).")],
        "swin": [("Good:", f"one source: {n.one['swin']:.2f}°. Independent sources: {n.re['swin']:.2f}°."),
                 ("Weak:", f"two paths: {n.mp['swin']:.2f}°. DoAFormer-Lite has {n.mp['lite']:.2f}° there."),
                 ("Paper's promise:", "cheap attention on a long axis. True, but the input hides what we need."),
                 ("Next:", "nothing. We dropped it.")],
        "mft": [("Good:", f"{o['mft']:.2f}° instead of {o['mfocuss']:.2f}°, from {n.n_mft} weights."),
                ("Weak:", f"two paths stay hard: {n.mp['mft']:.2f}°, against {n.re['mft']:.2f}° for independent sources."),
                ("We expected:", "settings per scene are better than one pair. True for its own output."),
                ("Next:", f"after the final fit the gain is gone: {e['mft']:.2f}° against {e['mfocuss']:.2f}°.")]}


LEGEND_HINT = "Lower is better for GOSPA, RMS and missed. Higher is better for the MAP score."

HARD_WHY = [("Few antennas:", "five of them. The beam is {w3:.0f}° wide, so close sources share one hill."),
            ("Few snapshots:", "eight. The noise does not average out."),
            ("Echoes:", "two paths carry almost the same signal. Methods that need independent signals then fail."),
            ("Unequal strength:", "the weaker source can have only 0.3 times the power of the stronger one."),
            ("Not a perfect model:", "real scenes have small reflections that no method models.")]

TERMS_DROP = ("Raw:", "Refine:", "Seed:", "Encoder:", "Decoder:", "Complex number:")
TERMS_ADD = [("Own output:", "a method's angles before the final fit."), ("First estimate:", "the angles that block 1 hands over."),
             ("ML refine:", "block 3's plain way: climb to the best fit nearby."),
             ("MAP fit:", "block 3's careful way: a good fit that stays near the first estimate."),
             ("Clean scenes:", "simulated with exactly the model of this deck."),
             ("Realistic scenes:", "the same, plus a few weak reflections that no method knows about.")]

# the student decks' words -> this deck's words; applied to every title, line, caption, bullet and table cell
WORDING = [
    ("the covariance from the basics", "the covariance of section 0.4"), ("The trace rule from the basics", "The trace rule of section 0.9"),
    ("; after the refine ", "; after the MAP fit "), ("it ties the angle to", "it links the angle to"), ("the network's prior", "the network's belief"),
    ("as in the basics", "as in the problem part"), ("in the basics", "in the problem part"),
    ("the MAP readout", "the MAP fit"), ("MAP readout", "MAP fit"), ("a readout at the end", "a final fit"),
    ("the readout", "the MAP fit"), ("MAP pick", "MAP fit's answer"),
    ("; the last slides say why.", ": see its last slides."),
    ("It ends six of our methods.", "MUSIC, MFOCUSS, IAA and SubspaceNet end with it."),
    ("MUSIC, MFOCUSS, MFOCUSS tuned, IAA, SubspaceNet and DU.", "MUSIC, MFOCUSS, IAA and SubspaceNet. DU-MFOCUSS uses it on the way to its MAP fit."),
    ("Only DU keeps them", "Only DU-MFOCUSS keeps them"), ("tuned estimator", "the small network's setting"),
    ("tuned on validation scenes, mixed by the likeness", "tuned for each trained version, mixed by the likeness"),
    ("half of this deck", "much of this deck"),
    ("For an echo, the network's own angles count more.", "For an echo, DU-MFOCUSS's own angles count more. DoAFormer-Lite's tuning went the other way."),
    ]
assert not [a for a, b in WORDING if a in b], "a rule that would apply to its own result"
PLOT_WORDING = [
    (r"W_\{\\mathrm\{(inc|coh)\}\}", r"w_{\\mathrm{\1}}"), (r"\\kappa=(\d)\$(?! here)", r"\\kappa=\1$ here"),
    (r"after the readout", "after the MAP fit"), (r"MAP readout", "MAP fit"), (r"MAP pick ", "MAP answer "), (r"MAP cost", "total price"),
    (r"Synth(?:→|\$\\to\$)Synth", "clean → clean"), (r"Synth(?:→|\$\\to\$)Sim", "clean → realistic"), (r"Sim(?:→|\$\\to\$)Sim", "realistic → realistic"),
    (r"joint ML pair\b", "joint search's pair"),
]
# wording this deck must not have (regular expressions), besides the student decks' list
BANNED = [r"(?i)\bchapter\b", r"(?i)self-study", r"(?i)\blegacy\b", r"(?i)\bbench\b", r"(?i)\bparity\b", r"(?i)\bprimer\b", r"\bdev\b", r"(?i)\bpilot\b",
          r"\bseed \d", r"(?<!DoAFormer-)\bLite\b", r"(?i)interview", r"(?i)held-out", r"(?i)\breadout\b", r"\b(beats?|ties|trails)\b", r"(?i)\blecture\b",
          r"(?i)\bstudents?\b", r"(?i)the basics", r"(?i)\bsynth\b", r"(?i)multipath\d", r"(?i)\breuse\b", r"(?i)\bagenda\b", r"(?i)won/lost"]
