"""Build DOA_AI_Presentation with every slide function guarded, so that one run lists all errors (lines "ERR ...").

Run: python deck/tools/dry_run_presentation.py <out.pptx>     (5 to 9 minutes; the same environment as the builder)
"""
import sys, traceback, functools
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
import build_presentation_deck as P
D = P.D
ERR = []
def guard(f):
    @functools.wraps(f)
    def g(*a, **k):
        try:
            return f(*a, **k)
        except Exception as e:
            tb = traceback.extract_tb(e.__traceback__)
            where = [f"{q.filename.split(chr(92))[-1].split('/')[-1]}:{q.lineno}" for q in tb if "deck" in q.filename]
            ERR.append((f.__name__, str(a[:2])[:80], type(e).__name__, str(e)[:400], where))
            print("ERR", *ERR[-1], flush=True)
            return [None]
    return g
for n in ("idea_slide", "flow_slide", "topic_slides", "pseudo_slide"):
    setattr(D, n, guard(getattr(D, n)))
for n in ("example_slide", "perf_slide", "hard_slide", "tests_slide", "map_slide", "b1_hub", "b1_end", "block2", "block3", "results", "appendix", "problem", "front", "method", "fit_perf"):
    if hasattr(P, n):
        setattr(P, n, guard(getattr(P, n)))
    else:
        print("no", n)
KEEP, content = {}, D.content                                  # keep the LaTeX of every formula picture, for dump_student_deck.py
def kept(S):
    KEEP["save"] = D.keep_text()
    return content(S)
D.content = kept
P.main()
KEEP["save"]()
print("TEXT", D.IV.FIGD, D.VARIANT)
