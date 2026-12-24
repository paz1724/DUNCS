"""Deck-saving helpers shared by the deck builders: run-level text properties, and a readable colour on a fill.

python-pptx's paragraph.font writes the paragraph's DEFAULT character properties (a:pPr/a:defRPr). PowerPoint
and WPS apply them to the paragraph's runs; Google Slides, the Drive preview and phone viewers do not. They fall
back to the shape's style (white text on an autoshape) or to the master (black), at the default size: dark text on
a light button turns white, white titles on dark bars turn black (2026-12-24, the interview agenda on a phone).
run_level_fonts copies each paragraph default onto its runs (a:rPr), so every viewer shows the same text. A run's
own property always wins, so nothing a builder set on a run changes, and PowerPoint's rendering stays the same.
"""
from copy import deepcopy

from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_FILL, MSO_COLOR_TYPE
from pptx.util import Inches

A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
# a:rPr's child order (CT_TextCharacterProperties); one fill and one effect choice each
RPR_ORDER = ["ln", "noFill", "solidFill", "gradFill", "blipFill", "pattFill", "grpFill", "effectLst", "effectDag",
             "highlight", "uLnTx", "uLn", "uFillTx", "uFill", "latin", "ea", "cs", "sym", "hlinkClick",
             "hlinkMouseOver", "rtl", "extLst"]
CHOICE = {**{n: "fill" for n in ("noFill", "solidFill", "gradFill", "blipFill", "pattFill", "grpFill")},
          **{n: "effect" for n in ("effectLst", "effectDag")}}


def _local(el):
    return el.tag.rsplit("}", 1)[-1]


def _merge(rpr, d):
    """Copy defRPr d's attributes and children into rPr where rPr does not set them; keeps the schema order."""
    changed = False
    for k, v in d.attrib.items():
        if k not in rpr.attrib:
            rpr.set(k, v); changed = True
    for c in d:
        name = _local(c)
        if name not in RPR_ORDER:
            continue
        group = CHOICE.get(name, name)
        if any(CHOICE.get(_local(x), _local(x)) == group for x in rpr):
            continue
        pos = RPR_ORDER.index(name)
        after = [i for i, x in enumerate(rpr) if _local(x) in RPR_ORDER and RPR_ORDER.index(_local(x)) > pos]
        rpr.insert(after[0] if after else len(rpr), deepcopy(c)); changed = True
    return changed


def run_level_fonts(prs):
    """Write every paragraph default (a:pPr/a:defRPr) onto the paragraph's runs, fields, breaks and end mark.
    Returns the number of text elements changed."""
    n = 0
    for slide in prs.slides:
        for p in slide._element.iter(A + "p"):
            d = p.find(f"{A}pPr/{A}defRPr")
            if d is None:
                continue
            for el in p:
                tag = _local(el)
                if tag in ("r", "fld", "br"):
                    rpr = el.find(A + "rPr")
                    if rpr is None:
                        rpr = el.makeelement(A + "rPr", {}); el.insert(0, rpr)
                    n += _merge(rpr, d)
            end = p.find(A + "endParaRPr")
            if end is None:
                end = p.makeelement(A + "endParaRPr", {}); p.append(end)
            n += _merge(end, d)
    return n


def _lum(rgb):
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (f(x / 255) for x in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    """WCAG contrast ratio of two RGBColor values."""
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def fill_behind(slide, x, y, default=RGBColor(0xFF, 0xFF, 0xFF)):
    """RGB of the topmost solid-filled shape covering (x, y) inches, else the slide background's, else default."""
    px, py = Inches(x), Inches(y)
    for sh in reversed(list(slide.shapes)):
        try:
            if not (sh.left <= px <= sh.left + sh.width and sh.top <= py <= sh.top + sh.height):
                continue
            if sh.fill.type == MSO_FILL.SOLID and sh.fill.fore_color.type == MSO_COLOR_TYPE.RGB:
                return sh.fill.fore_color.rgb
        except (AttributeError, TypeError):
            continue
    bg = slide.background.fill
    if bg.type == MSO_FILL.SOLID and bg.fore_color.type == MSO_COLOR_TYPE.RGB:
        return bg.fore_color.rgb
    return default


def readable(slide, x, y, *colours):
    """Of the candidate colours, the one with the most contrast against what lies at (x, y) inches."""
    under = fill_behind(slide, x, y)
    return max(colours, key=lambda c: contrast(c, under))
