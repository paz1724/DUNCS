"""All texts, symbols, slide plans and numeric checks of DOA_AI_Presentation without drawing a slide: every error in one run.

Run before a build: python deck/tools/quick_check_presentation.py     (about a minute; the same environment as the builder)
With pages, e.g. "out.pptx basics.bound ml.why map.fit", it also draws these pages and the derivations that they open, saves them, and
prints for each page that does not fit the height of every step: equation + explanation [in].
"""
import sys, time, traceback
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
OUT, PAGES = (sys.argv + [""])[1], sys.argv[2:]
sys.argv = [sys.argv[0], "not_saved.pptx"]
t0 = time.time()
import build_presentation_deck as Q
D, SA, SF, PR = Q.D, Q.SA, Q.SF, Q.PR
Q.N = Q.numbers(); Q.patch_words()
S = Q.fix(D.setup())
print("setup", round(time.time() - t0))
real = D.detect
seen = set()
def soft(tex, where=""):
    try:
        return real(tex, where)
    except AssertionError as e:
        if str(e) not in seen:
            seen.add(str(e)); print("SYMBOL", str(e)[:420])
        return []
D.detect = soft
for n in ("check_steps", "check_plan", "check_words"):
    def wrap(f, n=n):
        def g(*a):
            try:
                bad = f(*a)
            except Exception as e:
                bad = [f"{type(e).__name__}: {e}"]
            for b in bad:
                if not (str(b).startswith(("map", "du_lp")) and "never used" in str(b)):      # these chains go on in the student decks
                    print("BAD", n, str(b)[:300])
            return []
        return g
    setattr(D, n, wrap(getattr(D, n)))
try:
    basics, steps, steps_of = D.content(S)
    print("content", round(time.time() - t0))
    by, steps = Q.patch_steps(basics, steps, steps_of, S)
except Exception:
    traceback.print_exc()
for k, d in SA.DER.items():
    for q, _ in SA.slides(d):
        try:
            q["check"]()
        except Exception as e:
            print("CHECK", k, type(e).__name__, str(e)[:300], traceback.extract_tb(e.__traceback__)[-1].lineno)
        if q["fig"] not in D.FIGTXT and k != "info": print("NOFIG", k, q["fig"])
if PAGES:
    Q.step_figs()
    D.button, D.new, D.draw_lines = Q.button, Q.new, Q.boxed
    real_lines, n = D.lines_h, len
    def lines_h(st):
        h = real_lines(st)
        D.LAST = [f"{q['title'][:44]}: {min(1.0, (D.LW - D.INDENT) / D.size_of(q['eq'], D.EQ_PT)[0]) * D.size_of(q['eq'], D.EQ_PT)[1]:.2f} + {D.text_h(q['why'], D.LW - D.INDENT, D.WHY_PT):.2f}, width used {D.size_of(q['eq'], D.EQ_PT)[0] / (D.LW - D.INDENT):.2f}, text {D.text_w(q['why'], D.WHY_PT) / (D.LW - D.INDENT):.2f} lines" for q in st]
        return h
    D.lines_h = lines_h
    draw = Q.boxed
    def told(sl, st, y, yb, what, more=None, at=1):
        k = n(D.NOFIT)
        out = draw(sl, st, y, yb, what, more, at)
        if n(D.NOFIT) > k:
            print("NOFIT", *D.NOFIT[k:]); print("    " + "\n    ".join(D.LAST))
        return out
    D.draw_lines = told
    where = {"basics": (0, "The problem", "problem", "basics"), "map": ("3.2", "The MAP fit", "b3", "map"), "du_lp": ("2.5", "Learned per layer", "b2", "du_lp")}
    for q in PAGES:
        ch, pid = q.split(".")
        Q.part(*where.get(ch, (Q.SEC.get(ch, 9), Q.PT.NAMES.get(ch, ch), "b1", ch)))
        c, p = (ch, by[q]) if ch == "basics" else next((c, p) for c, p in steps[ch] if p["id"] == pid)
        D.topic_slides(c, p, None if ch == "basics" else S.get(c))
    k = n(D.NOFIT)
    Q.appendix(steps_of)
    print("\n".join(["NOFIT " + b for b in D.NOFIT[k:]] + ["LOG " + b for b in D.LOG]))
    Q.B.prs.save(OUT)
    print("saved", OUT, n(Q.B.prs.slides), "slides")
print("done", round(time.time() - t0))
