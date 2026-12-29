"""Any deck as plain text: titles, bullets, tables, and the size of each picture. Equations are pictures here.

Run: python deck/tools/dump_deck.py <deck.pptx> <out.txt>
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from pptx import Presentation
f, out = sys.argv[1:3]
prs=Presentation(f); o=[]
for i,s in enumerate(prs.slides,1):
    o.append(f"\n=== {i}")
    for sh in sorted(s.shapes,key=lambda q:(q.top,q.left)):
        if sh.has_text_frame and sh.text_frame.text.strip(): o.append(sh.text_frame.text)
        elif getattr(sh,'has_table',False) and sh.has_table:
            o += ["| "+" | ".join(c.text for c in r.cells) for r in sh.table.rows]
        elif sh.shape_type==13: o.append(f"[pic {sh.width/914400:.1f}x{sh.height/914400:.1f}]") if sh.width/914400>2.5 else None
open(out,'w',encoding='utf-8').write("\n".join(o))
