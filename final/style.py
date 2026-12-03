"""Slide furniture for the final deck.

The look follows a deck the author has presented from before: an off-white
canvas, a thin accent strip along the top, a small coloured eyebrow over a
large black headline, and content in white rounded cards with a soft shadow.
Emphasis is a dark card or a tinted band, never a heavier border. A hairline
rule and a page number close every slide.

Nothing in here knows anything about the project. Content lives in
make_final_deck.py; this file only draws.
"""
from lxml import etree
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

W, H = Inches(13.333), Inches(7.5)

# ── palette ────────────────────────────────────────────────────────────────
BG = RGBColor(0xF3, 0xF5, 0xF7)        # warm off-white canvas
CARD = RGBColor(0xFF, 0xFF, 0xFF)
EDGE = RGBColor(0xE4, 0xE9, 0xED)
ACCENT = RGBColor(0x1D, 0x5B, 0x8A)    # strip, eyebrows, pills, rules
# Cover slides only (title, closing). A deep blue rather than a near-black,
# so even the two full-bleed slides read as coloured instead of heavy.
DARK = RGBColor(0x17, 0x33, 0x4C)
TINT = RGBColor(0xE7, 0xEF, 0xF6)      # pale band
HILITE = RGBColor(0xDF, 0xEA, 0xF4)    # emphasis card — a wash, not a slab
INK = RGBColor(0x12, 0x1C, 0x26)
INK2 = RGBColor(0x4E, 0x5A, 0x66)
MUTED = RGBColor(0x8A, 0x96, 0xA1)
PALE = RGBColor(0xC6, 0xD2, 0xDC)      # text on dark
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

# data colours — these match the matplotlib figures, so a colour means the
# same thing on a slide as it does inside a chart
BLUE = RGBColor(0x2A, 0x78, 0xD6)
ORANGE = RGBColor(0xEB, 0x68, 0x34)
GREEN = RGBColor(0x1B, 0xAF, 0x7A)
PURPLE = RGBColor(0x4A, 0x3A, 0xA7)
RED = RGBColor(0xD0, 0x3B, 0x3B)
PALERED = RGBColor(0xFB, 0xE7, 0xE7)   # tint for a backwards score

FONT = "Calibri"
FOOTER = "Nityanand Gupta  ·  When the Call Is a Clone"

_SHADOW = (
    '<a:effectLst xmlns:a="http://schemas.openxmlformats.org/drawingml/'
    '2006/main"><a:outerShdw blurRad="57150" dist="19050" dir="5400000" '
    'rotWithShape="0"><a:srgbClr val="7F8C99"><a:alpha val="26000"/>'
    '</a:srgbClr></a:outerShdw></a:effectLst>')


def _soft(shape):
    """Attach a soft drop shadow. python-pptx has no API for this, and the
    theme default is a hard black offset that looks nothing like the
    reference, so the effect list goes in as XML."""
    spPr = shape._element.spPr
    for old in spPr.findall(qn("a:effectLst")):
        spPr.remove(old)
    spPr.append(etree.fromstring(_SHADOW))


def _rounded(slide, x, y, w, h, fill, radius=.09, line=None, shadow=True):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    # adjustments[0] is a fraction of the SHORTER side, so a fixed corner
    # radius has to be recomputed per card or tall cards look like lozenges.
    shp.adjustments[0] = min(.5, radius / (min(w, h) / Inches(1)))
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line; shp.line.width = Pt(1)
    shp.shadow.inherit = False
    if shadow:
        _soft(shp)
    return shp


def _text(slide, x, y, w, h, runs, align=PP_ALIGN.LEFT, space=5,
          anchor=MSO_ANCHOR.TOP):
    """runs: list of (text, size, bold, colour) — one paragraph each."""
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    for i, (txt, size, bold, col) in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        r = p.add_run(); r.text = txt
        r.font.size = Pt(size); r.font.bold = bold
        r.font.color.rgb = col; r.font.name = FONT
    return box


# ── slides ─────────────────────────────────────────────────────────────────
def page(prs, eyebrow, headline, sub=None, n=None):
    """Off-white slide: accent strip, eyebrow, headline, optional lead-in."""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bgr = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bgr.fill.solid(); bgr.fill.fore_color.rgb = BG
    bgr.line.fill.background(); bgr.shadow.inherit = False

    strip = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(.085))
    strip.fill.solid(); strip.fill.fore_color.rgb = ACCENT
    strip.line.fill.background(); strip.shadow.inherit = False

    _text(s, Inches(.62), Inches(.38), Inches(11.0), Inches(.26),
          [(eyebrow.upper(), 11.5, True, ACCENT)], space=0)
    _text(s, Inches(.62), Inches(.68), Inches(12.1), Inches(.62),
          [(headline, 29, True, INK)], space=0)
    if sub:
        _text(s, Inches(.62), Inches(1.38), Inches(12.1), Inches(.4),
              [(sub, 13.5, False, INK2)], space=0)
    if n is not None:
        foot(s, n)
    return s


def dark_page(prs):
    """Full-bleed dark slide, for the title and the closing."""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bgr = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bgr.fill.solid(); bgr.fill.fore_color.rgb = DARK
    bgr.line.fill.background(); bgr.shadow.inherit = False
    return s


def mark(slide, letter, word=None, color=ACCENT):
    """The round logo mark, top left."""
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(.75), Inches(.72),
                               Inches(.86), Inches(.86))
    c.fill.solid(); c.fill.fore_color.rgb = color
    c.line.fill.background(); c.shadow.inherit = False
    _text(slide, Inches(.75), Inches(.88), Inches(.86), Inches(.5),
          [(letter, 25, True, WHITE)], align=PP_ALIGN.CENTER, space=0)
    if word:
        _text(slide, Inches(1.82), Inches(1.0), Inches(6.0), Inches(.4),
              [(word, 16, True, WHITE)], space=0)


def foot(slide, n):
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(.62),
                                  Inches(6.98), Inches(12.1), Inches(.012))
    rule.fill.solid(); rule.fill.fore_color.rgb = EDGE
    rule.line.fill.background(); rule.shadow.inherit = False
    _text(slide, Inches(.62), Inches(7.08), Inches(9.0), Inches(.3),
          [(FOOTER, 10.5, False, MUTED)], space=0)
    _text(slide, Inches(11.2), Inches(7.08), Inches(1.52), Inches(.3),
          [(str(n), 10.5, True, MUTED)], align=PP_ALIGN.RIGHT, space=0)


# ── cards ──────────────────────────────────────────────────────────────────
def _points(slide, x, y, w, h, items, size, accent):
    """A bulleted list: a coloured bullet, then the text in body grey."""
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(5)
        dot = p.add_run(); dot.text = "•  "
        dot.font.size = Pt(size); dot.font.bold = True
        dot.font.color.rgb = accent; dot.font.name = FONT
        txt = p.add_run(); txt.text = item
        txt.font.size = Pt(size); txt.font.color.rgb = INK2
        txt.font.name = FONT
    return box


def card(slide, x, y, w, h, eyebrow=None, body=None, accent=ACCENT,
         esize=11, bsize=13.5, lead=None, lsize=15.5, points=None):
    """White card. Optional coloured eyebrow, optional bold lead line, then
    either body paragraphs (split on newline) or a bulleted list.

    `points` is for a card making several short parallel statements. Prose
    forces the reader to find the boundaries; bullets hand them over.
    """
    _rounded(slide, x, y, w, h, CARD)
    runs = []
    if eyebrow:
        runs.append((eyebrow.upper(), esize, True, accent))
    if lead:
        runs.append((lead, lsize, True, INK))
    if body:
        runs += [(ln, bsize, False, INK2) for ln in body.split("\n")]
    if points:
        top = y + Inches(.26) + (Inches(.3) if eyebrow else 0) \
            + (Inches(.34) if lead else 0)
        _points(slide, x + Inches(.3), top, w - Inches(.6),
                h - (top - y) - Inches(.18), points, bsize, accent)
    if runs:
        # A card that holds only an eyebrow is a frame for a figure placed
        # inside it. Sizing its textbox to the whole card would make every
        # such figure look like it overlapped text; the box is sized to the
        # text instead, which is also what a geometry check needs to be true.
        th = (h - Inches(.45)) if (lead or body) else Inches(.32)
        if points:
            th = Inches(.32) + (Inches(.34) if lead else Inches(0))
        _text(slide, x + Inches(.3), y + Inches(.26), w - Inches(.6),
              th, runs, space=6)


def dark_card(slide, x, y, w, h, eyebrow=None, lead=None, body=None,
              accent=None, lsize=19, bsize=13.5):
    """The emphasis card.

    This used to be a near-black slab. On a slide of white cards over an
    off-white canvas, a block that dark reads as a hole punched in the page
    and it is heavy on a projector. The same emphasis comes from a soft
    accent wash and a bar down the left edge, with ordinary ink text, which
    stays legible in a bright room.
    """
    acc = accent or ACCENT
    _rounded(slide, x, y, w, h, HILITE)
    bar = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                 x + Inches(.16), y + Inches(.2),
                                 Inches(.075), h - Inches(.4))
    bar.adjustments[0] = .5
    bar.fill.solid(); bar.fill.fore_color.rgb = acc
    bar.line.fill.background(); bar.shadow.inherit = False
    runs = []
    if eyebrow:
        runs.append((eyebrow.upper(), 11.5, True, acc))
    if lead:
        runs.append((lead, lsize, True, INK))
    if body:
        runs += [(ln, bsize, False, INK2) for ln in body.split("\n")]
    _text(slide, x + Inches(.44), y + Inches(.28), w - Inches(.78),
          h - Inches(.5), runs, space=7)


def band(slide, x, y, w, h, text, size=14.5, bold=False, fill=TINT,
         color=INK):
    _rounded(slide, x, y, w, h, fill, radius=.07, shadow=False)
    _text(slide, x + Inches(.32), y, w - Inches(.64), h,
          [(ln, size, bold, color) for ln in text.split("\n")],
          space=4, anchor=MSO_ANCHOR.MIDDLE)


def dark_band(slide, x, y, w, h, text, size=14.5):
    """Kept for call sites; a stronger wash rather than a dark slab."""
    band(slide, x, y, w, h, text, size=size, fill=HILITE, color=INK,
         bold=True)


def stat(slide, x, y, w, h, label, value, sub=None, color=ACCENT,
         vsize=40):
    _rounded(slide, x, y, w, h, CARD)
    _text(slide, x + Inches(.3), y + Inches(.26), w - Inches(.6), Inches(.26),
          [(label.upper(), 10.5, True, MUTED)], space=0)
    _text(slide, x + Inches(.3), y + Inches(.56), w - Inches(.6), Inches(.7),
          [(value, vsize, True, color)], space=0)
    if sub:
        _text(slide, x + Inches(.3), y + h - Inches(.72), w - Inches(.6),
              Inches(.6), [(ln, 11.5, False, INK2) for ln in sub.split("\n")],
              space=2)


def pill(slide, x, y, w, h, text, fill=ACCENT, color=WHITE, size=10.5):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shp.adjustments[0] = .5
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    shp.line.fill.background(); shp.shadow.inherit = False
    _text(slide, x, y, w, h, [(text.upper(), size, True, color)],
          align=PP_ALIGN.CENTER, space=0, anchor=MSO_ANCHOR.MIDDLE)


def numbered(slide, x, y, w, h, n, lead, body, badge=None,
             accent=ACCENT, badge_fill=GREEN):
    """Card with a filled circle number, a bold lead and one line of body —
    the pattern used for the hypothesis and the fault list."""
    _rounded(slide, x, y, w, h, CARD)
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, x + Inches(.3),
                               y + Inches(.26), Inches(.52), Inches(.52))
    c.fill.solid(); c.fill.fore_color.rgb = accent
    c.line.fill.background(); c.shadow.inherit = False
    _text(slide, x + Inches(.3), y + Inches(.34), Inches(.52), Inches(.4),
          [(str(n), 14, True, WHITE)], align=PP_ALIGN.CENTER, space=0)
    tx = x + Inches(1.0)
    tw = w - Inches(1.3) - (Inches(.95) if badge else 0)
    _text(slide, tx, y + Inches(.28), tw, Inches(.34),
          [(lead, 15, True, INK)], space=0)
    _text(slide, tx, y + Inches(.72), w - Inches(1.3), h - Inches(.95),
          [(ln, 13, False, INK2) for ln in body.split("\n")], space=4)
    if badge:
        pill(slide, x + w - Inches(1.18), y + Inches(.3), Inches(.88),
             Inches(.3), badge, fill=badge_fill)


def grid(slide, x, y, w, h, rows, col_w=None, size=13, head=12.5,
         left_cols=(), tint=None):
    """Table in the deck's language: accent header, hairline rows, no heavy
    borders. `tint` is a list of (row, col) to wash in PALERED.

    Every paragraph in a cell is styled, not just the first — a cell holding
    a newline becomes several paragraphs, and styling only paragraphs[0]
    leaves the rest at PowerPoint's defaults.
    """
    left_cols = set(left_cols)
    shp = slide.shapes.add_table(len(rows), len(rows[0]), x, y, w, h).table
    if col_w:
        for i, cw in enumerate(col_w):
            shp.columns[i].width = cw
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = shp.cell(r, c)
            cell.text = str(val)
            cell.margin_left = Inches(.12); cell.margin_right = Inches(.1)
            cell.margin_top = Inches(.04); cell.margin_bottom = Inches(.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in cell.text_frame.paragraphs:
                p.alignment = (PP_ALIGN.LEFT if c == 0 or c in left_cols
                               else PP_ALIGN.RIGHT)
                for run in p.runs:
                    run.font.size = Pt(head if r == 0 else size)
                    run.font.bold = (r == 0)
                    run.font.name = FONT
                    run.font.color.rgb = WHITE if r == 0 else INK
            cell.fill.solid()
            cell.fill.fore_color.rgb = (ACCENT if r == 0 else
                                        (CARD if r % 2 else BG))
    for (r, c) in (tint or ()):
        cell = shp.cell(r, c)
        cell.fill.solid(); cell.fill.fore_color.rgb = PALERED
    return shp
