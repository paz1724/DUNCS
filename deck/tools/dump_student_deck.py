"""A student deck as text: titles, equations (LaTeX), explanations, legends, plot strings, button targets, notes.
For a student reader or a verifier. It needs the formula list that build_student_deck.py saves with each build.

Run: python deck/tools/dump_student_deck.py self|lecture deck.pptx out.txt
"""
import json, sys, re, hashlib
from pathlib import Path
from pptx import Presentation
v, deck, out = sys.argv[1:4]
m = json.loads((Path(__file__).resolve().parents[2] / f"data/simulations/Plots/interview/student_{v}/student_text_{v}.json").read_text(encoding="utf-8")); prs = Presentation(deck)
num = {s.slide_id: i for i, s in enumerate(prs.slides, 1)}; miss = 0
with open(out, "w", encoding="utf-8") as f:
    for i, sl in enumerate(prs.slides, 1):
        print(f"\n=== SLIDE {i}", file=f); leg = False
        for s in sl.shapes:
            try: to = s.click_action.target_slide
            except Exception: to = None
            if s.name == "Legend": print("  LEGEND (symbol & meaning & units):", file=f); leg = True; ly = s.top; continue
            if s.shape_type == 13:
                h = hashlib.sha1(s.image.blob).hexdigest(); inleg = leg and s.top >= ly
                if h in m["tex"]:
                    t = m["tex"][h]
                    if "tabular" in t:
                        if "Meaning" not in t: print("    " + t.split("p{1.05cm}@{}}")[-1].replace("\\end{tabular}", ""), file=f)
                    else: print("      EQ: " + t, file=f)
                elif h in m["figs"]: print(f"  PLOT {m['figs'][h][0]}: strings {m['figs'][h][1]}", file=f)
                else: miss += 1; print("  PICTURE (its text is not recorded: look at the slide)", file=f)
            elif s.has_text_frame and s.text_frame.text.strip():
                t = s.text_frame.text.strip().replace("\n", "\n    ")
                if t in ("\u25c0 Agenda", "Symbols \u25b8"): continue
                print("  " + (f"[button -> slide {num[to.slide_id]}] " if to is not None else "") + t, file=f)
            elif getattr(s, "has_table", False) and s.has_table:
                for r in s.table.rows: print("    | " + " | ".join(c.text_frame.text for c in r.cells), file=f)
        if sl.has_notes_slide and sl.notes_slide.notes_text_frame.text.strip(): print("  NOTES: " + sl.notes_slide.notes_text_frame.text.replace("\n", "\n    "), file=f)
print(len(prs.slides), "slides,", miss, "unknown pictures")
