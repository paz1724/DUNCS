"""Build MFOCUSS_AI_Improvements_Combined.docx: the Improvements decks as one Word document (the user's request, 2026-12-24).

Parts:
  1 Summary          - the compact deck (build_compact_deck.py);
  2 Current study    - the Compact Heatmap deck, all-bullets text (build_deck.py COMPACT_HM=1 BULLETS_ALL=1);
  3 Earlier studies  - the full deck's slides that Part 2 lacks (build_deck.py BULLETS_ALL=1), opened by its
                       "superseded" notice, plus the one slide only the ReuseVsMultipath deck has.
Each slide becomes a heading, the slide as a picture (rendered through the presentation COM server; WPS on this PC),
then its text: bullets, paragraphs and tables. A table of contents links every heading; its page numbers come from
a second pass that lays the document out in the word-processor COM server.
    python deck/build_improvements_doc.py      -> G:/My Drive/DOA_AI/MFOCUSS_AI_Improvements_Combined.docx
It reads the built .pptx files: rebuild it after the decks.
"""
import datetime
import glob
import hashlib
import os
import re
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECK_DIR = "G:/My Drive/DOA_AI"
OUT = os.path.join(DECK_DIR, "MFOCUSS_AI_Improvements_Combined.docx")
CACHE = os.path.join(ROOT, "data", "simulations", "results", "improvements_doc")   # rendered slides, per deck hash
STEM = "MFOCUSS_AI_Improvements"
PARTS = (  # (heading, deck stem, what the part is, its deck's slide titles to leave out)
    ("Summary", f"{STEM}_Reworked",
     "The whole study in short: the problem, the methods, the results and how they were verified.", set()),
    ("Current study", f"{STEM}_Compact_Heatmap_AllBullets",
     "The current results and every algorithm's derivation: the deck to quote numbers from. "
     "Its slides whose words Part 1 already holds appear only there.", set()),
    ("Earlier studies and history", f"{STEM}_AllBullets",
     "The full deck's slides that Part 2 does not hold. Its performance tables predate six fixes: "
     "they are superseded (first slide of this part); Part 2 has the corrected numbers.",
     {"Agenda"}),   # the full deck's agenda describes a deck this part holds only the rest of
)
EXTRA_DECK = f"{STEM}_ReuseVsMultipath_V3_AllBullets"  # its slides that no other part holds join Part 3
EXTRA_BEFORE = "Training data"                         # ... placed before Part 3's first slide titled so
FALLBACK_VERSIONS = range(2, 12)   # build_deck.py saves to <stem>_2 ... _11 when <stem>.pptx is open in PowerPoint
SKIP_FIRST_SLIDE = True            # each deck's title slide: the document has its own cover
SKIP_TITLES = {"Table of contents"}   # each deck's own contents slide: the document has its own
NAV_TEXT = re.compile(r"^(◀ Agenda|⌂|\d+\s*/\s*\d+)$")   # navigation glyphs and page numbers on the slides
DECK_NUMBER = re.compile(r"^\s*\d+(\.\d+)?\s*·\s*")       # a deck's "12 · " title prefix
BULLET = re.compile(r"^\s*[•▪‣◦-]\s+")
MIN_WORDS = 5                      # a text box with fewer words is a diagram label: the picture shows it
RENDER_W, RENDER_H = 1600, 900     # slide picture in pixels (16:9)
PAGE_W, PAGE_H = Inches(8.27), Inches(11.69)   # A4 portrait: a slide's picture and its text share a page
MARGIN = Inches(0.6)
PICTURE_W = Inches(7.0)
FONT = "Calibri"
BODY_PT, SMALL_PT, TABLE_PT = 10, 8, 8
H1_PT, H2_PT, TITLE_PT = 20, 13, 28
GRAY = RGBColor(0x60, 0x66, 0x70)
TOC_TAB = Inches(7.0)              # right tab of the contents' page numbers
TOC_INDENT = Inches(0.3)           # level-2 entries
TOC_LEVELS = '"1-2"'
WD_ACTIVE_END_PAGE = 3             # Word's wdActiveEndPageNumber
WD_FORMAT_PDF = 17


# ---------------------------------------------------------------- decks
def latest(stem):
    """The newest of <stem>.pptx and its locked-target fallbacks <stem>_2.pptx ..."""
    cands = [os.path.join(DECK_DIR, f"{stem}.pptx")] + [os.path.join(DECK_DIR, f"{stem}_{i}.pptx")
                                                         for i in FALLBACK_VERSIONS]
    cands = [c for c in cands if os.path.exists(c)]
    if not cands:
        raise FileNotFoundError(f"{stem}.pptx not found in {DECK_DIR}")
    return max(cands, key=os.path.getmtime)


def norm_title(t):
    return DECK_NUMBER.sub("", t).strip()


def shapes_in_order(shapes):
    """Every shape, groups opened, top to bottom then left to right."""
    out = []
    for sh in shapes:
        if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
            out += shapes_in_order(sh.shapes)
        else:
            out.append(sh)
    return sorted(out, key=lambda s: ((s.top or 0), (s.left or 0)))


def slide_content(sl):
    """(title, blocks): blocks are ("p", text) / ("b", bullet text) / ("t", rows)."""
    title, blocks, seen = "", [], set()
    for sh in shapes_in_order(sl.shapes):
        if sh.has_table:
            rows = [[c.text.strip() for c in r.cells] for r in sh.table.rows]
            if any(any(c for c in r) for r in rows):
                blocks.append(("t", rows))
            continue
        if not sh.has_text_frame:
            continue
        paras = [p.text.strip() for p in sh.text_frame.paragraphs]
        paras = [p for p in paras if p and not NAV_TEXT.match(p)]
        if not paras:
            continue
        if not title:
            title = norm_title(paras[0])
            paras = paras[1:]
            if not paras:
                continue
        if sum(len(p.split()) for p in paras) < MIN_WORDS:
            continue
        for p in paras:
            if p in seen:
                continue
            seen.add(p)
            blocks.append(("b", BULLET.sub("", p)) if BULLET.match(p) else ("p", p))
    return title, blocks


def content_key(title, blocks):
    """Two slides are the same slide when their title and words are (deck numbering and bullet style aside)."""
    text = " ".join(v if k != "t" else " ".join(" ".join(r) for r in v) for k, v in blocks)
    return title, tuple(re.findall(r"\w+", text))


def deck_rows(path, taken, skip):
    """The deck's slides to use: not a title or contents slide, not skipped, not already taken."""
    rows = []
    for i, sl in enumerate(Presentation(path).slides, 1):
        title, blocks = slide_content(sl)
        if (SKIP_FIRST_SLIDE and i == 1) or title in SKIP_TITLES | skip or content_key(title, blocks) in taken:
            continue
        rows.append((path, i, title, sl._element.get("show") == "0", blocks))
    return rows


def select_slides():
    """[(part heading, intro, [(deck path, slide index, title, hidden, blocks)])], deck info for the cover."""
    decks, parts, taken = {}, [], set()
    for heading, stem, intro, skip in PARTS:
        path = latest(stem)
        decks[path] = len(Presentation(path).slides)
        rows = deck_rows(path, taken, skip)
        taken |= {content_key(r[2], r[4]) for r in rows}
        parts.append((heading, intro, rows))
    path = latest(EXTRA_DECK)
    extra = deck_rows(path, taken, PARTS[-1][3])
    if extra:
        decks[path] = len(Presentation(path).slides)
        rows = parts[-1][2]
        at = next((k for k, r in enumerate(rows) if r[2].startswith(EXTRA_BEFORE)), len(rows))
        rows[at:at] = extra
    return parts, decks


# ---------------------------------------------------------------- slide pictures
def quit_server(app):
    """Quit our COM server; WPS's Word object has no Quit, and its process ends once released."""
    try:
        app.Quit()
    except AttributeError:
        pass


def deck_hash(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def render(parts):
    """Each selected slide as a PNG, cached per deck content; returns {(deck, index): png}."""
    want = {}
    for _, _, rows in parts:
        for path, i, *_ in rows:
            want.setdefault(path, []).append(i)
    pngs, todo = {}, {}
    for path, idx in want.items():
        folder = os.path.join(CACHE, deck_hash(path))
        for i in idx:
            pngs[(path, i)] = os.path.join(folder, f"slide_{i:03d}.png")
            if not os.path.exists(pngs[(path, i)]):
                todo.setdefault(path, []).append(i)
    if not todo:
        return pngs
    import win32com.client
    for path, idx in todo.items():                 # one server process per deck: WPS fails a second Open
        os.makedirs(os.path.dirname(pngs[(path, idx[0])]), exist_ok=True)
        app = win32com.client.DispatchEx("PowerPoint.Application")    # our own server process
        st = os.stat(path)         # WPS touches the file's time even when it opens it read-only: keep the build time
        try:
            pres = app.Presentations.Open(os.path.abspath(path), -1, 0, 0)   # read-only, no window
            try:
                for i in idx:
                    pres.Slides.Item(i).Export(os.path.abspath(pngs[(path, i)]), "PNG", RENDER_W, RENDER_H)
            finally:
                pres.Close()
        finally:
            quit_server(app)
            os.utime(path, (st.st_atime, st.st_mtime))
        print(f"rendered {len(idx)} slides of {os.path.basename(path)}", flush=True)
    return pngs


# ---------------------------------------------------------------- document
def run_font(run, pt=None, bold=None, italic=None, color=None):
    run.font.name = FONT
    if pt:
        run.font.size = Pt(pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def bookmark(par, name, bid):
    start, end = OxmlElement("w:bookmarkStart"), OxmlElement("w:bookmarkEnd")
    start.set(qn("w:id"), str(bid)); start.set(qn("w:name"), name); end.set(qn("w:id"), str(bid))
    par._p.insert(1 if par._p.pPr is not None else 0, start)
    par._p.append(end)


def field(par, instr, shown, link=None):
    """A complex field (e.g. PAGEREF) showing `shown`; inside a hyperlink to `link` when given."""
    host = par._p
    if link:
        host = OxmlElement("w:hyperlink"); host.set(qn("w:anchor"), link); host.set(qn("w:history"), "1")
        par._p.append(host)
    for kind, text in (("begin", None), ("instr", instr), ("separate", None), ("text", shown), ("end", None)):
        r = OxmlElement("w:r")
        if kind == "instr":
            t = OxmlElement("w:instrText"); t.set(qn("xml:space"), "preserve"); t.text = text; r.append(t)
        elif kind == "text":
            t = OxmlElement("w:t"); t.text = text; r.append(t)
        else:
            fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); r.append(fc)
        host.append(r)


def hyperlink_text(par, text, anchor, pt, bold=False):
    h = OxmlElement("w:hyperlink"); h.set(qn("w:anchor"), anchor); h.set(qn("w:history"), "1")
    r = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
    if bold:
        rpr.append(OxmlElement("w:b"))
    sz = OxmlElement("w:sz"); sz.set(qn("w:val"), str(pt * 2)); rpr.append(sz); r.append(rpr)
    t = OxmlElement("w:t"); t.set(qn("xml:space"), "preserve"); t.text = text; r.append(t)
    h.append(r); par._p.append(h)


def fld_para(doc, kind):
    """A paragraph holding only a field's begin(+instr+separate) or end."""
    p = doc.add_paragraph()
    for k in (("begin", "instr", "separate") if kind == "begin" else ("end",)):
        r = OxmlElement("w:r")
        if k == "instr":
            t = OxmlElement("w:instrText"); t.set(qn("xml:space"), "preserve")
            t.text = f" TOC \\o {TOC_LEVELS} \\h \\z \\u "; r.append(t)
        else:
            fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), k); r.append(fc)
        p._p.append(r)
    return p


def setup(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = PAGE_W, PAGE_H
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, MARGIN)
    st = doc.styles
    st["Normal"].font.name, st["Normal"].font.size = FONT, Pt(BODY_PT)
    for name, pt in (("Heading 1", H1_PT), ("Heading 2", H2_PT), ("Title", TITLE_PT)):
        st[name].font.name, st[name].font.size = FONT, Pt(pt)
    for name in ("Heading 1", "Heading 2"):
        st[name].paragraph_format.page_break_before = True
        st[name].paragraph_format.keep_with_next = True
    st["List Bullet"].font.name, st["List Bullet"].font.size = FONT, Pt(BODY_PT)
    # the page number in the footer
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    field(p, " PAGE ", "1")


def add_table(doc, rows):
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.style = "Table Grid"
    for i, r in enumerate(rows):
        for j in range(ncol):
            cell = t.cell(i, j)
            cell.text = r[j] if j < len(r) else ""
            for par in cell.paragraphs:
                for run in par.runs:
                    run_font(run, TABLE_PT, bold=(i == 0))
    doc.add_paragraph()


def build(parts, decks, pngs, pages=None):
    """The document; `pages` maps bookmark -> page number for the contents (None: left blank)."""
    doc = Document()
    setup(doc)
    built = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    doc.add_paragraph("MFOCUSS AI Improvements: the combined document", style="Title")
    p = doc.add_paragraph()
    run_font(p.add_run("All the Improvements decks in one place: each slide once, as a picture plus its text. "
                       f"Built {built} from the decks below."), BODY_PT + 2)
    rows = [["Part", "Deck", "Built", "Slides in the deck", "Slides used"]]
    for k, (heading, _, rs) in enumerate(parts, 1):
        for path in dict.fromkeys(r[0] for r in rs):
            when = datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M")
            rows.append([f"{k} · {heading}", os.path.basename(path), when, str(decks[path]),
                         str(sum(r[0] == path for r in rs))])
    add_table(doc, rows)
    for k, (heading, intro, rs) in enumerate(parts, 1):
        p = doc.add_paragraph(style="List Bullet")
        run_font(p.add_run(f"Part {k} · {heading}: "), BODY_PT, bold=True)
        run_font(p.add_run(intro), BODY_PT)
    p = doc.add_paragraph()
    run_font(p.add_run("Left out: each deck's title and contents slides, slides an earlier part already holds, "
                       "and decks that copy these (Lean V1, Full V2, older locked-file copies, DOAI_Status). "
                       "Ctrl+click an entry of the contents to jump to it."), SMALL_PT, color=GRAY)

    # contents: a TOC field, pre-filled so it reads anywhere; page numbers from the layout pass
    p = doc.add_paragraph()                  # not a heading: the contents must not list itself
    p.paragraph_format.page_break_before = True
    run_font(p.add_run("Contents"), H1_PT, bold=True)
    entries, bid = [], 0
    for k, (heading, _, rs) in enumerate(parts, 1):
        bid += 1
        entries.append((1, f"Part {k} · {heading}", f"_Toc{bid:05d}"))
        for r in rs:
            bid += 1
            entries.append((2, r[2] + (" (hidden in the deck)" if r[3] else ""), f"_Toc{bid:05d}"))
    fld_para(doc, "begin")
    for level, text, name in entries:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.tab_stops.add_tab_stop(TOC_TAB, WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        pf.space_after = Pt(0)
        if level == 2:
            pf.left_indent = TOC_INDENT
        hyperlink_text(p, text + "\t", name, (BODY_PT + 1 if level == 1 else BODY_PT - 1), bold=(level == 1))
        field(p, f" PAGEREF {name} \\h ", str((pages or {}).get(name, "")), link=name)
    fld_para(doc, "end")

    # the parts
    names = iter(e[2] for e in entries)
    for k, (heading, intro, rs) in enumerate(parts, 1):
        h = doc.add_paragraph(f"Part {k} · {heading}", style="Heading 1")
        bookmark(h, next(names), 0)
        p = doc.add_paragraph()
        run_font(p.add_run(intro), BODY_PT + 1)
        for path, i, title, hidden, blocks in rs:
            h = doc.add_paragraph(title + (" (hidden in the deck)" if hidden else ""), style="Heading 2")
            bookmark(h, next(names), 0)
            doc.add_picture(pngs[(path, i)], width=PICTURE_W)
            p = doc.add_paragraph()
            run_font(p.add_run(f"{os.path.basename(path)}, slide {i}"), SMALL_PT, italic=True, color=GRAY)
            for kind, val in blocks:
                if kind == "t":
                    add_table(doc, val)
                else:
                    doc.add_paragraph(val, style="List Bullet" if kind == "b" else None)
    # unique bookmark ids
    for n, el in enumerate(doc.element.body.iter(qn("w:bookmarkStart")), 1):
        el.set(qn("w:id"), str(n))
    for n, el in enumerate(doc.element.body.iter(qn("w:bookmarkEnd")), 1):
        el.set(qn("w:id"), str(n))
    return doc, [e[2] for e in entries]


def page_numbers(path, names, pdf=None):
    """Lay the document out in the word-processor COM server; each bookmark's page (and a PDF when asked)."""
    import win32com.client
    app = win32com.client.DispatchEx("Word.Application")
    app.Visible = False
    doc = app.Documents.Open(os.path.abspath(path), False, True)     # ConfirmConversions=False, ReadOnly
    try:
        doc.Repaginate()
        pages = {n: doc.Bookmarks.Item(n).Range.Information(WD_ACTIVE_END_PAGE) for n in names}
        if pdf:
            doc.ExportAsFixedFormat(os.path.abspath(pdf), WD_FORMAT_PDF)
    finally:
        doc.Close(False)
        quit_server(app)
    return pages


def main():
    parts, decks = select_slides()
    pngs = render(parts)
    tmp = os.path.join(CACHE, "layout_pass.docx")
    doc, names = build(parts, decks, pngs)
    doc.save(tmp)
    pages = page_numbers(tmp, names, pdf=os.path.join(CACHE, "MFOCUSS_AI_Improvements_Combined.pdf"))
    doc, _ = build(parts, decks, pngs, pages)
    try:
        doc.save(OUT)
    except PermissionError:
        sys.exit(f"{OUT} is open (locked): close it and run again.")
    n = sum(len(rs) for _, _, rs in parts)
    print(f"Wrote {OUT}: {n} slides in {len(parts)} parts "
          f"({', '.join(str(len(rs)) for _, _, rs in parts)}), {max(pages.values())} pages, "
          f"{os.path.getsize(OUT) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
