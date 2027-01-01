"""Automatic checks of a student deck, or of DOA_AI_Presentation: one legend, one large name, nothing overlaps or leaves its
slide, type size, links. A title slide (a shape named "Title slide") must hold one text and nothing else.

Run: python deck/tools/check_student_deck.py deck.pptx [most findings to print] [titles]   (exit code 1 when it finds something)
"""
import re, sys
from pathlib import Path
from pptx import Presentation
from pptx.util import Emu
sys.stdout.reconfigure(encoding="utf-8")
prs = Presentation(sys.argv[1]); IN = 914400
W, H = prs.slide_width / IN, prs.slide_height / IN
num = {sl.slide_id: i for i, sl in enumerate(prs.slides, 1)}
bad, links, title, n_leg, name_only = [], {}, {}, 0, set()
def text(sh): return sh.text_frame.text if sh.has_text_frame else ""
def size(sh):
    r = [r.font.size.pt for p in sh.text_frame.paragraphs for r in p.runs if r.font.size]
    return max(r) if r else 0
from PIL import ImageFont
F = {b: ImageFont.truetype("calibrib.ttf" if b else "calibri.ttf", 200) for b in (False, True)}
def need(sh):                                                 # the height of the text in a box [in], measured with Calibri
    w = sh.width / IN - (sh.text_frame.margin_left + sh.text_frame.margin_right) / IN; h = 0
    for p in sh.text_frame.paragraphs:
        n, x, pt = 1, 0.0, 12
        for r in p.runs:
            pt = r.font.size.pt if r.font.size else pt; bo = bool(r.font.bold)
            for q in re.findall(r"\S+\s*", r.text):
                l = F[bo].getlength(q.rstrip()) / 200 * pt / 72
                if x and x + l > w: n, x = n + 1, 0.0
                x += F[bo].getlength(q) / 200 * pt / 72
        h += n * pt * 1.2 / 72 + (p.space_after.pt / 72 if p.space_after else 0)
    return h
for i, sl in enumerate(prs.slides, 1):
    box = []
    if any(s.name == "Title slide" for s in sl.shapes):
        name_only.add(i); title[i] = "TITLE SLIDE " + " ".join(text(s) for s in sl.shapes)
        if len(sl.shapes) > 1: bad.append((i, "a title slide with more than its name"))
        continue
    legs = [s for s in sl.shapes if s.name == "Legend"]; n_leg += len(legs)
    if len(legs) > 1: bad.append((i, "more than one legend"))
    big = [s for s in sl.shapes if s.has_text_frame and s.top < 0.2 * IN and s.left < IN and size(s) >= 28]
    if i > 1 and len(big) != 1: bad.append((i, f"{len(big)} large names in the band"))
    ts = [s for s in sl.shapes if s.has_text_frame and abs(s.top / IN - 0.57) < 0.02 and s.left < IN and text(s)]
    title[i] = (text(big[0]) if big else "") + " | " + (text(ts[0]) if ts else "")
    for s in sl.shapes:
        x, y, w, h = s.left / IN, s.top / IN, s.width / IN, s.height / IN
        if x < -0.01 or y < -0.01 or x + w > W + 0.02 or y + h > H + 0.02:
            if not (s.has_text_frame and s.shape_type != 1): bad.append((i, f"outside the slide: {s.name} {text(s)[:40]} {x:.2f} {y:.2f} {w:.2f} {h:.2f}"))
        try: to = s.click_action.target_slide
        except Exception: to = None
        if to is not None: links.setdefault(i, []).append((text(s), num[to.slide_id]))
        if s.name == "Legend" or (y < 0.01 and w > 12) or s.shape_type == 9 or type(s).__name__ == "Connector": continue
        if s.has_text_frame:
            if not text(s).strip(): continue
            if s.shape_type != 1: y += s.text_frame.margin_top / IN; h = need(s)
            m = min(r.font.size.pt for p in s.text_frame.paragraphs for r in p.runs if r.font.size and r.text.strip())
            if m < 10: bad.append((i, f"type size {m}: {text(s)[:50]}"))
        if getattr(s, "has_table", False) and s.has_table:
            h = sum(r.height for r in s.table.rows) / IN
        box.append((x + .06, y + .02, x + w - .06, y + h - .03, s.shape_type, text(s)[:45] or s.name))
        if s.name == "In cell":                               # a formula in a table cell: inside one row, and no overlap with its table
            box.pop()
            tb = next(q for q in sl.shapes if getattr(q, "has_table", False) and q.has_table)
            edge, edges = tb.top / IN, []
            for r in tb.table.rows: edges.append((edge, edge := edge + r.height / IN))
            if not any(a <= y and y + h <= b for a, b in edges): bad.append((i, f"a formula crosses the border of its table row at {y:.2f}"))
        if y + h > H: bad.append((i, f"reaches below the slide: {text(s)[:40] or s.name}"))
    ly = min([s.top / IN for s in legs] or [99]); lx = min([s.left / IN for s in legs] or [99])
    for a in range(len(box)):
        x1, y1, x2, y2, t, name = box[a]
        if y1 < ly - .02 and y2 > ly + .03 and x2 > lx: bad.append((i, f"crosses the legend's frame by {y2 - ly:.2f}: {name}"))
        for b in range(a + 1, len(box)):
            u1, v1, u2, v2, t2, name2 = box[b]
            ox, oy = min(x2, u2) - max(x1, u1), min(y2, v2) - max(y1, v1)
            if ox > .05 and oy > .03: bad.append((i, f"overlap {ox:.2f}x{oy:.2f}: [{name}] with [{name2}]"))
# links: a derivation button leads to the slide with its number; the way back exists
no = {i: (re.match(r"\s*(A?\d[\d.]*\.\d+)\s", t.split(" | ")[-1] + " ") or [None, None])[1] for i, t in title.items()}
at = {v: k for k, v in no.items() if v}
for i, ls in links.items():
    for t, to in ls:
        if m := re.match(r"Derivation (A[\d.]+)", t):
            if no[to] != m[1]: bad.append((i, f"{t} leads to {no[to]}"))
            if not any(x.startswith("◀ Back") and y == i and x.endswith(str(no[i])) for x, y in links.get(to, [])): bad.append((to, f"no way back to {no[i]}"))
        if m := re.match(r"◀ Back to ([\d.]+)", t):
            if no[to] != m[1]: bad.append((i, f"{t} leads to {no[to]}"))
            first = new = {i}                                                        # a derivation's later slides: its first one is opened
            while new:
                new = {y for q in new for x, y in links.get(q, []) if x.startswith("◀ Steps")} - first
                first = first | new
            if not any(x.startswith("Derivation") and y in first for x, y in links.get(to, [])): bad.append((i, f"{t}: that slide does not open this one"))
for i in range(2, len(prs.slides) + 1):
    t = [x for x, _ in links.get(i, [])]
    if i not in name_only and not any("Agenda" in x or "Map" in x for x in t) and "How to" not in title[i] and "system map" not in title[i] and "plan" not in title[i]: bad.append((i, "no Agenda or Map button"))
der = sum(x.startswith("Derivation") for l in links.values() for x, _ in l)
print(f"{len(prs.slides)} slides, {n_leg} legends, {sum(map(len, links.values()))} links, {der} derivation buttons, {sum(str(v).startswith('A') for v in no.values() if v)} derivations; {len(bad)} findings")
for b in bad[:int(sys.argv[2]) if len(sys.argv) > 2 else 60]: print(*b)
if "titles" in sys.argv: [print(i, t) for i, t in title.items()]
sys.exit(bool(bad))
