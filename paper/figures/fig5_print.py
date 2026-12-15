"""Paper Fig 5 (phase diagrams), print layout 'd' (26 Nov 2026): David's pick 5-C rebuilt at its printed size.

Same graphics as 5-C (paper/figures/fig5_phase.py, default --panel-e may): every plot, heatmap, table mark and schematic
is the May vector artwork (paper/artwork/Fig_5_phase_diagrams.pdf), cut out with PyMuPDF clips and placed again with
show_pdf_page (no data recomputed, no raster resampled). Only the layout and the text change
(knowledge/figure_standard.md: 170 mm wide, <= 200 mm tall, Arial, letters 9 pt bold, labels 7 pt, ticks/notes 6 pt):
  * all text of the artwork (real text and the outlined tick labels) is removed and typeset again in embedded Arial;
  * panels rearranged: row 1 A | B; row 2 C (two plots) + annotations | E; row 3 D (KNN over CPD, aligned with the
    KNN and CPD rows of F) | F (2 x 3 heatmaps, shared axes: y ticks on the first column, x ticks on the bottom row);
  * the STRND-MDS colour bars of F moved from inside the plot to its right edge (their labels did not fit at 6 pt);
  * axes frames and ticks redrawn at 0.5 pt, dashed transition / diagonal lines at 0.75 pt (same positions, colours).
Panel C annotation wording as in 5-C ('High-density limit unaffected by the number of False Edges').

Output: <out>/fig5_d.pdf (170 mm wide), fig5_d.png (300 dpi)
  nice -n 19 .venv/bin/python paper/figures/fig5_print.py --out runs/2026-11-26_figure_fonts/fig5
"""
import argparse
import re
import os
from pathlib import Path

import pymupdf as fz

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "paper/artwork/Fig_5_phase_diagrams.pdf"
FONTS = Path(os.environ.get("PROMISCUITY_ARIAL_DIR", "/usr/share/fonts/truetype/msttcorefonts"))  # Arial (msttcorefonts); override with PROMISCUITY_ARIAL_DIR
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "runs/2026-11-26_figure_fonts/fig5"))
ap.add_argument("--stem", default=None, help="default fig5_d (v1) / fig5_e (--v2)")
ap.add_argument("--v2", action="store_true",
                help="standard v2 (26 Nov, 5-E): letters 10 / labels 8 / ticks 7 pt, no italics, no grey lines")
ap.add_argument("--raster", action="store_true",
                help="(with --v2, 5-F) heavy graphics (A/B schematics, F heatmaps) as 300 dpi images; text, frames, "
                     "ticks, curves, arrows, table and reference lines stay vector")
ap.add_argument("--g", action="store_true",
                help="5-G (implies --v2 --raster): David's 26 Nov Inkscape edits of 5-F (panel C larger, short "
                     "annotations) + native-resolution images for the F heatmaps, colour bars and B clouds")
ap.add_argument("--h", action="store_true",
                help="5-H (implies --g): F heatmap images rendered from the vector cells with anti-aliasing off at "
                     "2400 dpi and box-averaged, instead of nearest-cell sampling (keeps the thin bottom rows)")
args = ap.parse_args()
H5 = args.h
G = args.g or H5
V2, RASTER = args.v2 or G, args.raster or G
assert V2 or not RASTER, "--raster needs --v2"
args.stem = args.stem or ("fig5_h" if H5 else "fig5_g" if G else "fig5_f" if RASTER else "fig5_e" if V2 else "fig5_d")
DPI = 300
CELL_DPI = 1200    # 5-G: heatmap images built from the cell rectangles (nearest cell, no smoothing) at this density
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

PW = 170 / 25.4 * 72            # page width, pt
T_LET, T_LAB, T_TICK, T_SUB = (10.0, 8.0, 7.0, 6.0) if V2 else (9.0, 7.0, 6.0, 5.2)
T_CB = 6.5 if V2 else T_TICK      # tick labels of the KNN / CPD colour bars inside the STRND heatmaps (7 pt hits the frame)
T_LEG = T_TICK if G or not V2 else 6.5  # 5-E/F    # panel C legends (7 pt runs into the D = 0.78 transition lines)
DFONT = "ar" if V2 else "ari"     # the 'D' of the axis labels: upright in v2 (no italics)
LW_AX, LW_DATA = 0.5, 0.75
XLAB_DY = 1.6 + T_TICK + 2.4 + 0.358 * T_LAB      # frame bottom -> centre of the x-axis label

# ---------------- source geometry (pt, May artwork) ----------------
C_KNN = fz.Rect(34.61, 209.13, 158.23, 332.76)     # panel C, KNN plot frame
C_CPD = fz.Rect(183.64, 209.13, 307.26, 332.76)
D_KNN = fz.Rect(34.61, 353.33, 158.23, 476.95)
D_CPD = fz.Rect(183.64, 353.33, 307.26, 476.95)
FX, FY, FS = (32.24, 204.24, 376.24), (511.66, 664.4), 122.72   # panel F frames (KNN row, CPD row)
CB_IN = (fz.Rect(135.02, 516.3, 139.71, 610.23), fz.Rect(135.28, 669.04, 139.97, 762.97))      # KNN, CPD bars
CB_DIFF = (fz.Rect(479.1, 519.02, 483.8, 612.95), fz.Rect(479.1, 669.66, 483.8, 763.58))
CB_LABELS = [fz.Rect(r.x1 + 0.4, r.y0 - 4.0, r.x1 + 19.0, r.y1 + 4.0) for r in CB_IN + CB_DIFF]  # label areas
LEG_C = (fz.Rect(73.6, 288.6, 87.2, 318.8), fz.Rect(228.8, 288.6, 242.4, 318.8))   # panel C legend handles
E_SRC = fz.Rect(319.0, 336.0, 496.0, 478.0)         # panel E table (grid + marks; headers re-typeset above)


def clean(keep_diff_bars):
    """Source page with all text removed (real text + outlined colour-bar tick labels)."""
    doc = fz.open(SRC); p = doc[0]
    for b in p.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                p.add_redact_annot(fz.Rect(s["bbox"]))
    p.apply_redactions(images=fz.PDF_REDACT_IMAGE_NONE, graphics=fz.PDF_REDACT_LINE_ART_NONE)
    for r in CB_IN:      # outlined tick labels right of the KNN / CPD bars (inside the STRND heatmaps)
        p.add_redact_annot(fz.Rect(r.x1 + 0.9, r.y0 - 3.0, r.x1 + 8.5, r.y1 + 3.0))
    for r in CB_DIFF:
        p.add_redact_annot(fz.Rect(r.x1 + 0.45, r.y0 - 3.5, 498.9, r.y1 + 3.5))   # frame ticks redrawn by restroke
    for r in LEG_C:
        p.add_redact_annot(r)
    p.apply_redactions(images=fz.PDF_REDACT_IMAGE_NONE, graphics=fz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED)
    if not keep_diff_bars:   # bars + their tick marks, drawn again outside the heatmap
        for r in CB_DIFF:
            p.add_redact_annot(fz.Rect(r.x0 - 0.4, r.y0 - 0.4, r.x1 + 0.45, r.y1 + 0.4))
        p.apply_redactions(images=fz.PDF_REDACT_IMAGE_REMOVE, graphics=fz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED)
    return doc


DOC, DOC_CB = clean(False), clean(True)
SRCP = fz.open(SRC)[0]
DRAW = SRCP.get_drawings()
DOC_LIGHT = None   # 5-F: built after redraw() is defined


out = fz.open()
H_MAX = 200 / 25.4 * 72
pg = out.new_page(width=PW, height=H_MAX)
pg.insert_font(fontname="ar", fontfile=str(FONTS / "Arial.ttf"))
pg.insert_font(fontname="arb", fontfile=str(FONTS / "Arial_Bold.ttf"))
if not RASTER:
    pg.insert_font(fontname="ari", fontfile=str(FONTS / "Arial_Italic.ttf"))
FONT = {"ar": fz.Font(fontfile=str(FONTS / "Arial.ttf")), "arb": fz.Font(fontfile=str(FONTS / "Arial_Bold.ttf")),
        "ari": fz.Font(fontfile=str(FONTS / "Arial_Italic.ttf"))}


class Piece:
    """A source clip placed at (x, y) with scale s; maps source points to the page."""

    def __init__(self, clip, x, y, s, doc=None, raster=False, draw=True):
        self.c, self.x, self.y, self.s = fz.Rect(clip), x, y, s
        dst = fz.Rect(x, y, x + self.c.width * s, y + self.c.height * s)
        if not draw:
            pass
        elif raster:      # DPI at the printed size
            z = DPI / 72 * s
            pix = (doc or DOC)[0].get_pixmap(matrix=fz.Matrix(z, z), clip=self.c, alpha=False)
            pg.insert_image(dst, pixmap=pix)
        else:
            pg.show_pdf_page(dst, doc or (DOC_LIGHT if RASTER else DOC), 0, clip=self.c)

    def __call__(self, sx, sy):
        return self.x + (sx - self.c.x0) * self.s, self.y + (sy - self.c.y0) * self.s

    def rect(self, r):
        a, b = self(r.x0, r.y0), self(r.x1, r.y1)
        return fz.Rect(*a, *b)


def width(t, size, font="ar"):
    return FONT[font].text_length(t, fontsize=size)


def text(x, y, t, size, anchor="l", font="ar", vc=True, rot=0):
    """Text at x (left/centre/right anchor); y = vertical centre of the capitals (vc) or baseline."""
    w = width(t, size, font)
    if rot == 0:
        x0 = x - {"l": 0, "c": w / 2, "r": w}[anchor]
        pg.insert_text((x0, y + 0.358 * size if vc else y), t, fontname=font, fontsize=size, color=(0, 0, 0))
    else:      # rotated 90 deg, reading bottom to top; x = centre of the capitals, y = anchor along the text
        y0 = y + {"l": 0, "c": w / 2, "r": w}[anchor]
        pg.insert_text((x + 0.358 * size, y0), t, fontname=font, fontsize=size, rotate=90, color=(0, 0, 0))
    return w


def lines(x, y, rows, size, anchor="c", lead=1.2):
    """Multi-line block centred vertically on y."""
    n = len(rows)
    for k, r in enumerate(rows):
        text(x, y + (k - (n - 1) / 2) * lead * size, r, size, anchor)


def dlabel(x, y, sub, rot=0, anchor="c"):
    """Axis label D_sub (italic D, upright subscript), centred on x (or y when rotated)."""
    wD, ws = width("D", T_LAB, DFONT), width(sub, T_SUB) if sub else 0
    w = wD + ws + (0.3 if sub else 0)
    if rot == 0:
        x0 = x - w / 2 if anchor == "c" else x
        text(x0, y, "D", T_LAB, "l", DFONT)
        if sub:
            pg.insert_text((x0 + wD + 0.3, y + 0.358 * T_LAB + 1.6), sub, fontname="ar", fontsize=T_SUB)
    else:
        y0 = y + w / 2
        pg.insert_text((x + 0.358 * T_LAB, y0), "D", fontname=DFONT, fontsize=T_LAB, rotate=90)
        if sub:
            pg.insert_text((x + 0.358 * T_LAB + 1.6, y0 - wD - 0.3), sub, fontname="ar", fontsize=T_SUB, rotate=90)


def letter(x, y, t):
    """Panel letter, cap top at y."""
    pg.insert_text((x, y + 0.716 * T_LET), t, fontname="arb", fontsize=T_LET, color=(0, 0, 0))


def redraw(P, d):
    """Draw one source drawing again (vector) through the piece transform: same colours, width (scaled), dashes."""
    sh = pg.new_shape()
    for it in d["items"]:
        if it[0] == "l":
            sh.draw_line(P(it[1].x, it[1].y), P(it[2].x, it[2].y))
        elif it[0] == "c":
            sh.draw_bezier(*(P(q.x, q.y) for q in it[1:5]))
        elif it[0] == "re":
            sh.draw_rect(P.rect(it[1]))
        elif it[0] == "qu":
            q = it[1]
            sh.draw_quad(fz.Quad(P(q.ul.x, q.ul.y), P(q.ur.x, q.ur.y), P(q.ll.x, q.ll.y), P(q.lr.x, q.lr.y)))
    dash = d.get("dashes") or ""
    if dash and dash.strip("[] 0"):
        arr, ph = dash.rsplit("]", 1)
        dash = "[" + " ".join(f"{float(v) * P.s:.4f}" for v in arr.strip("[ ").split()) + f"] {float(ph) * P.s:.4f}"
    else:
        dash = None
    stroke = d["type"] in ("s", "fs")
    sh.finish(color=d.get("color") if stroke else None, fill=d.get("fill") if d["type"] in ("f", "fs") else None,
              width=(d.get("width") or 0) * P.s, dashes=dash, closePath=bool(d.get("closePath")),
              lineCap=max(d.get("lineCap") or (0,)), even_odd=bool(d.get("even_odd")),
              stroke_opacity=d.get("stroke_opacity") or 1, fill_opacity=d.get("fill_opacity") or 1)
    sh.commit()


class _Id:
    s = 1.0

    def __call__(self, x, y):
        return x, y

    def rect(self, r):
        return fz.Rect(r)


def light_doc():
    """5-F: the A, C, D and E graphics redrawn from the artwork's drawing list on a clean page (source coordinates).
    The artwork page draws through ~11k form XObjects and lists them all as resources, so clipping it still embeds
    everything (A/B and F included); this page holds only the vector paths of C, D and E, in paint order."""
    global pg
    keep, d0 = pg, fz.open()
    pg = d0.new_page(width=SRCP.rect.width, height=SRCP.rect.height)
    if G:   # B point clouds: the artwork's own images (658 x 657 and 613 x 662 px, about 480 dpi printed), with masks
        for xref, smask, bb in ((7, 11454, (211.486, 10.88, 334.888, 134.103)), (8, 11457, (382.2, 8.555, 497.163, 132.715))):
            pg.insert_image(fz.Rect(bb), pixmap=on_white(xref, smask))
    for d in DRAW:
        r = d["rect"]
        cy_ = (r.y0 + r.y1) / 2
        in_a = r.x1 < 204 and r.y1 < 190                    # A: few hundred paths, kept vector
        in_a = in_a or (G and r.x0 >= 204 and r.y1 < 190)   # 5-G: B too (its clouds are images, placed below)
        if not (in_a or (195 < cy_ < 490 and r.y0 > 192)) or any(l.contains(r) for l in LEG_C):
            continue
        redraw(_Id(), d)
    pg = keep
    return fz.open("pdf", d0.tobytes(garbage=4, deflate=True))


def on_white(xref, smask):
    """An artwork image composited on white with its soft mask (the B clouds sit on white): same pixels, no mask."""
    import numpy as np
    q, m = fz.Pixmap(SRCP.parent, xref), fz.Pixmap(SRCP.parent, smask)
    rgb = np.frombuffer(q.samples, np.uint8).reshape(q.h, q.w, q.n)[..., :3].astype(float)
    al = np.frombuffer(m.samples, np.uint8).reshape(m.h, m.w, m.n)[..., :1].astype(float) / 255
    out = np.round(rgb * al + 255 * (1 - al)).astype(np.uint8)
    return fz.Pixmap(fz.csRGB, q.w, q.h, out.tobytes(), False)


def flipped(xref):
    """An artwork image, rows reversed (the artwork draws the colour bars with a negative y scale)."""
    q = fz.Pixmap(SRCP.parent, xref)
    rows = [q.samples[k * q.stride:(k + 1) * q.stride] for k in range(q.h)][::-1]
    return fz.Pixmap(fz.csRGB, q.w, q.h, b"".join(rows), False)


def cell_image(fr, s):
    """5-G: one heatmap as an RGB image, CELL_DPI at the printed size. Every pixel takes the colour of the artwork
    cell rectangle that contains its centre (later cells win, as in painting); no smoothing, no vector render.
    The cells tile without gaps (|gap| <= 0.001 pt), so cell edges fall within half a pixel (0.01 mm)."""
    import numpy as np
    n = int(round(fr.width * s / 72 * CELL_DPI))
    px = fr.width / n
    img = np.full((n, n, 3), 255, np.uint8)
    for d in DRAW:
        r = d["rect"]
        if d["type"] != "f" or len(d["items"]) != 1 or d["items"][0][0] != "re" or not fr.contains(r) or r.width > 100:
            continue
        if any(lab.intersects(r) for lab in CB_LABELS):            # outlined colour-bar labels ('.', '-' glyphs)
            continue
        i0, i1 = (int(np.ceil((v - fr.x0) / px - 0.5)) for v in (r.x0, r.x1))
        j0, j1 = (int(np.ceil((v - fr.y0) / px - 0.5)) for v in (r.y0, r.y1))
        img[max(j0, 0):j1, max(i0, 0):i1] = [round(255 * c) for c in d["fill"]]
    return fz.Pixmap(fz.csRGB, n, n, img.tobytes(), False)


H_RENDER_DPI, H_DPI = 2400, 1200    # 5-H: render density (AA off) and the box-averaged density that is embedded
_CELLS = None


def _is_cell(d, fr):
    r = d["rect"]
    return (d["type"] == "f" and len(d["items"]) == 1 and d["items"][0][0] == "re" and fr.contains(r)
            and r.width <= 100 and not any(lab.intersects(r) for lab in CB_LABELS))


def cell_render(fr, s):
    """5-H: one heatmap image = the artwork's cell rectangles (only those, painter's order) rendered with
    anti-aliasing OFF at H_RENDER_DPI of the printed size, then box-averaged (area mean) down to H_DPI.
    AA off removes the seams (per-rectangle edge AA against white); the box filter gives the area mix of the thin
    non-uniform rows near D_false = 0, as the vector drawing shows them."""
    global _CELLS, pg
    from PIL import Image
    if _CELLS is None:      # all F cells on a clean page, source coordinates
        keep, _CELLS = pg, fz.open()
        pg = _CELLS.new_page(width=SRCP.rect.width, height=SRCP.rect.height)
        frames = [fz.Rect(x, y, x + FS, y + FS) for x in FX for y in FY]
        for d in DRAW:
            if any(_is_cell(d, f) for f in frames):
                redraw(_Id(), d)
        pg = keep
    k = H_RENDER_DPI // H_DPI
    n = int(round(fr.width * s / 72 * H_DPI))                     # embedded pixels per side
    z = n * k / fr.width
    old = fz.TOOLS.show_aa_level()
    fz.TOOLS.set_aa_level(0)
    try:
        pix = _CELLS[0].get_pixmap(matrix=fz.Matrix(z, z), clip=fr, alpha=False)
    finally:
        fz.TOOLS.set_aa_level(old["graphics"])
    im = Image.frombytes("RGB", (pix.w, pix.h), pix.samples).resize((n, n), Image.Resampling.BOX)
    return fz.Pixmap(fz.csRGB, n, n, im.tobytes(), False)


def restroke(P, frame, lw_src):
    """Redraw the frame and its tick marks (black lines of width lw_src inside frame) at LW_AX."""
    f = fz.Rect(frame.x0 - 0.05, frame.y0 - 0.05, frame.x1 + 0.05, frame.y1 + 0.05)
    sh = pg.new_shape()
    for d in DRAW:
        if d["type"] != "s" or d.get("color") != (0.0, 0.0, 0.0) or abs((d.get("width") or 0) - lw_src) > 0.01:
            continue
        if not f.contains(d["rect"]):
            continue
        for it in d["items"]:
            if it[0] == "l":
                sh.draw_line(P(it[1].x, it[1].y), P(it[2].x, it[2].y))
    sh.finish(color=(0, 0, 0), width=LW_AX, lineCap=0, closePath=False)
    sh.commit()


def redash(P, region, lw_src, lw_new=LW_DATA, coloured=True):
    """Redraw thin (dashed) coloured lines of width lw_src inside region at lw_new, same colour and dash pattern."""
    for d in DRAW:
        if d["type"] != "s" or abs((d.get("width") or 0) - lw_src) > 0.01 or not region.contains(d["rect"]):
            continue
        if coloured and d.get("color") in ((0.0, 0.0, 0.0), None):
            continue
        sh = pg.new_shape()
        for it in d["items"]:
            if it[0] == "l":
                sh.draw_line(P(it[1].x, it[1].y), P(it[2].x, it[2].y))
        dash = d.get("dashes") or ""
        if dash and dash.strip("[] 0"):     # source pattern scaled, so the new dashes cover the old ones exactly
            arr, ph = dash.rsplit("]", 1)
            vals = [float(v) * P.s for v in arr.strip("[ ").split()]
            dash = "[" + " ".join(f"{v:.4f}" for v in vals) + f"] {float(ph) * P.s:.4f}"
        sh.finish(color=d["color"], width=lw_new, dashes=dash or None, lineCap=0, closePath=False,
                  stroke_opacity=d.get("stroke_opacity") or 1)
        sh.commit()


def axes_text(P, frame, xt, yt, xlab=None, ylab=None, xfmt="{:.1f}", yfmt="{:.1f}", xticks=True, yticks=True,
              xlab_sub=None, ylab_sub=None, src_x=None, src_y=None):
    """Tick labels (6 pt) and axis labels (7 pt) outside a placed frame. src_x/src_y map data -> source pt."""
    r = P.rect(frame)
    if xticks:
        for v in xt:
            x, _ = P(src_x(v), frame.y1)
            text(x, r.y1 + 1.6 + 0.358 * T_TICK * 2, xfmt(v) if callable(xfmt) else xfmt.format(v), T_TICK, "c")
    if yticks:
        wmax = 0
        for v in yt:
            _, y = P(frame.x0, src_y(v))
            wmax = max(wmax, text(r.x0 - 1.6, y, yfmt(v) if callable(yfmt) else yfmt.format(v), T_TICK, "r"))
    else:
        wmax = -1.6
    if xlab is not None:
        dlabel((r.x0 + r.x1) / 2, r.y1 + XLAB_DY, xlab_sub) if xlab == "D" else \
            text((r.x0 + r.x1) / 2, r.y1 + XLAB_DY, xlab, T_LAB, "c")
    if ylab is not None:
        xl = r.x0 - 1.6 - wmax - 1.6 - 0.358 * T_LAB
        if ylab == "D":
            xl -= 2.8 if V2 else 1.8   # the subscript sits on the tick side
            dlabel(xl, (r.y0 + r.y1) / 2, ylab_sub, rot=90)
        else:
            text(xl, (r.y0 + r.y1) / 2, ylab, T_LAB, "c", rot=90)
    return r


# data -> source maps
def cx(frame):
    return lambda v: frame.x0 + 4.53 + v * 113.64          # C/D: x 0 at +4.53 pt, 0.2 per 22.73 pt


def cy(frame):
    return lambda v: frame.y1 - v * 117.74                 # C/D: y 0 at the bottom frame, 0.2 per 23.55 pt


def fx(x0):
    return lambda v: x0 + v * FS


def fy(y0):
    return lambda v: y0 + FS - v * FS


TK1 = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
TKF = [0, 0.25, 0.5, 0.75, 1.0]
ffmt = lambda v: {0: "0", 1.0: "1"}.get(v, f"{v:.2f}")

# =============== layout (page pt) ===============
M_L = 25.0 if V2 else 22.0  # left room for y tick + axis labels
GAP_ROW = 7.0

# ---- row 1: A | B ----
S1 = 0.80 if V2 else 0.86
y1 = 2.0
if RASTER:
    DOC_LIGHT = light_doc()
A = Piece(fz.Rect(8.6, 4.8, 203.0, 189.5), 8.0, y1 + 4.0, S1)
B = Piece(fz.Rect(205.4, 4.8, 501.0, 189.5), PW - (501.0 - 205.4) * S1, y1 + 4.0, S1, raster=RASTER and not G)
if RASTER and not G:   # vector again on top of the raster: everything in A/B except the point markers
    for d in DRAW:
        r = d["rect"]
        if r.y1 > 190 or (max(r.width, r.height) <= 6 and d.get("fill") != (0.0, 0.0, 0.0)):
            continue
        if r.x1 >= 204:
            redraw(B, d)
letter(0, y1, "A")
letter(B.x - 6.0, y1, "B")
if V2:   # black, not grey-looking: A zoom lines (0.18 pt) -> 0.5 pt; disc outlines of B (black at 80% opacity) -> opaque
    for d in DRAW:
        r, w = d["rect"], d.get("width") or 0
        if d["type"] != "s" or d.get("color") != (0.0, 0.0, 0.0) or r.y1 > 190:
            continue
        if abs(w - 0.184) < 0.01 and r.width > 40:     # the two zoom lines only, not the inset spokes
            P, lw = A, 0.5
        elif (d.get("stroke_opacity") or 1) < 0.99 and r.x0 > 200:
            P, lw = B, w * S1
        else:
            continue
        sh = pg.new_shape()
        for it in d["items"]:
            if it[0] == "l":
                sh.draw_line(P(it[1].x, it[1].y), P(it[2].x, it[2].y))
            elif it[0] == "c":
                sh.draw_bezier(*(P(q.x, q.y) for q in it[1:5]))
        sh.finish(color=(0, 0, 0), width=lw, lineCap=0, closePath=False)
        sh.commit()
lines(*A(176.3, 59.9), ["Noise:", "False Edges"], T_LAB)
lines(*A(64.9, 160.9), ["Signal:", "True Edges"], T_LAB)
lines(*B(273.2, 151.9), ["Original"], T_LAB)
lines(*B(434.3, 151.5), ["Reconstructed", "(Distorted due to Noise)"], T_LAB)
text(*B(359.7, 176.7), "Mean Edge Length", T_TICK, "c")
text(*B(447.0 if V2 else 450.7, 171.3), "True Edge", T_TICK, "l")      # v2: closer to the handles (box edge)
text(*B(447.0 if V2 else 450.7, 181.6), "False Edge", T_TICK, "l")
row1_bottom = B(0, 189.5)[1]

# ---- row 2: C (KNN, CPD) + annotations | E ----
y2 = row1_bottom + GAP_ROW
SC = (90.0 if V2 else 94.0) / C_KNN.width
MRG = (0, 0, 0, 0) if RASTER else (-0.6, -0.6, 0.6, 0.6)   # C/D clip margin around the frame
X_ANN_F = None
if G:   # David (26 Nov, Inkscape): C scaled x 1.0887 -> 97.98 pt plots, frames at (26.66, 185.98) and (154.04, 185.98)
    X_ANN_F = M_L + 2 * SC * C_KNN.width + 27.0 + 8.0 + 1.5 + max(width(r, T_TICK) for r in
                                                                  ("number of False Edges", "affected by the number"))
    SC = 97.98 / C_KNN.width
    PC1 = Piece(C_KNN + MRG, 26.66, 185.98, SC)
    PC2 = Piece(C_CPD + MRG, 154.04, 185.98, SC)
else:
    PC1 = Piece(C_KNN + MRG, M_L - MRG[2] * SC, y2 + 6.0 + (0.6 + MRG[1]) * SC, SC)
    xc2 = PC1.rect(C_KNN).x1 + (27.0 if V2 else 24.0)
    PC2 = Piece(C_CPD + MRG, xc2 - MRG[2] * SC, y2 + 6.0 + (0.6 + MRG[1]) * SC, SC)
letter(0, y2, "C")
for P, fr, yl in ((PC1, C_KNN, "KNN"), (PC2, C_CPD, "CPD")):
    restroke(P, fr, 0.18754689395427704)
    redash(P, fr + (-0.1, -0.1, 0.1, 0.1), 0.563)
    axes_text(P, fr, TK1, TK1, xlab="D", ylab=yl, src_x=cx(fr), src_y=cy(fr))
# legends: handles moved (text grew 1.75x relative to the plot), same colours, widths, opacity, order
for P, fr, lr in ((PC1, C_KNN, LEG_C[0]), (PC2, C_CPD, LEG_C[1])):
    hs = sorted([d for d in DRAW if lr.contains(d["rect"]) and d["type"] == "s"], key=lambda d: d["rect"].y0)
    assert len(hs) == 4, hs
    x0, _ = P(cx(fr)(0.195 if V2 else 0.235), 0)
    _, y0 = P(0, cy(fr)(0.33 if V2 else 0.31))
    hl, tg = (7.0, 8.5) if V2 else (8.0, 10.0)        # handle length, handle start -> text
    for k, (d, t) in enumerate(zip(hs, ("FE = 50.000", "FE = 100", "FE = 0", "Transition"))):
        y = y0 + k * (1.2 * T_LEG if V2 else 7.0)
        dash = d.get("dashes") or ""
        dash = f"[{3.7 * 0.75:.3f} {1.6 * 0.75:.3f}] 0" if dash.strip("[] 0") else None
        col = (0, 0, 0) if V2 and dash else d["color"]       # 'Transition' handle grey -> black (v2)
        pg.draw_line((x0, y), (x0 + hl, y), color=col, width=max(d["width"] * SC, 0.75), dashes=dash,
                     stroke_opacity=d.get("stroke_opacity") or 1, lineCap=0)
        text(x0 + tg, y, t, T_LEG, "l")
# annotation arrows (continue the artwork arrows from the frame edge) + text
rC2 = PC2.rect(C_CPD)
xa1 = rC2.x1 + (8.71 if G else 8.0 if V2 else 9.0)
ANN = ((("High-density", "limit"), ("Transition", "points")) if G else      # David 26 Nov: short, 2 lines, centred
       (("High-density limit", "unaffected by the", "number of False Edges"),
        ("Transition points", "affected by the number", "of False Edges")))
ah = 1.415 if G else 1.3                               # arrowhead half-height (David: 2.83 pt heads)
for ys, rows in zip((228.41, 268.95), ANN):
    _, ya = PC2(0, ys)
    pg.draw_line((rC2.x1, ya), (xa1 - 2.4, ya), color=(0, 0, 0), width=0.652 * SC)
    pg.draw_polyline([(xa1 - 2 * ah, ya - ah), (xa1, ya), (xa1 - 2 * ah, ya + ah), (xa1 - 2 * ah, ya - ah)],
                     color=(0, 0, 0), fill=(0, 0, 0), width=0.3, closePath=True)
    if G:   # first line on the arrow, second centred under it; block starts 5.3 pt after the arrow tip (David)
        xc = xa1 + 5.3 + width(rows[0], T_LAB) / 2
        for k, t in enumerate(rows):
            text(xc, ya + k * 1.25 * T_LAB, t, T_LAB, "c")
    else:
        lines(xa1 + 1.5, ya, rows, T_TICK, "l")
x_ann_end = X_ANN_F if G else \
    xa1 + 1.5 + max(width(r, T_TICK) for r in ("number of False Edges", "affected by the number"))

# E: table graphics scaled, headers and row labels re-typeset
SE = (PW - (x_ann_end + 30.0)) / (E_SRC.x1 - 389.53 + 14.0)  # grid width from the vertical line + right margin
SE = min(SE, 0.85)
xE_line = PW - (E_SRC.x1 - 389.53) * SE - 1.0           # page x of the vertical table line
yE_top = y2 + (31.0 if V2 else 27.0)                                      # page y of the top rule (headers above)
PE = Piece(E_SRC, xE_line - (389.53 - E_SRC.x0) * SE, yE_top - (341.14 - E_SRC.y0) * SE, SE)
letter(PE(340.35, 0)[0] - 18.0, y2, "E")
text(PE(444.7, 0)[0], y2 + (0.5 * T_LAB if V2 else 3.6), "True Edge Density", T_LAB, "c")
for xs, rows in ((412.0, ("Sparse", "(Low)")), (445.15, ("Mid", "(10%)")), (478.6, ("Dense", "(45%)"))):
    lines(PE(xs, 0)[0], y2 + (2.2 * T_LAB if V2 else 15.6), rows, T_LAB)
for (ys, ym), rows in zip(((352.5, 375.3), (397.2, 420.5), (442.5, 465.0)),
                          (("Dense", "(45%)"), ("Mid", "(10%)"), ("None", "(0%)"))):
    text(xE_line - 2.0, PE(0, ys)[1], "STRND", T_TICK, "r")
    text(xE_line - 2.0, PE(0, ym)[1], "MDS", T_TICK, "r")
    lines(xE_line - 2.0 - width("STRND", T_TICK) - 2.5, PE(0, (ys + ym) / 2)[1], rows, T_LAB, "r")
xE_rowlab = xE_line - 2.0 - width("STRND", T_TICK) - 2.5 - width("Dense", T_LAB)
text(xE_rowlab - 3.5 - 0.358 * T_LAB, PE(0, 408.66)[1], "False Edge Density (Noise)", T_LAB, "c", rot=90)
row2_bottom = max(PE(0, E_SRC.y1)[1], PC1.rect(C_KNN).y1 + XLAB_DY + 0.642 * T_LAB)

# ---- row 3: D (KNN over CPD) | F (2 x 3) ----
y3 = row2_bottom + GAP_ROW
GF = 10.0 if V2 else 9.0    # gap between heatmaps (shared y)
F_RM = 28.5 if V2 else 25.0  # right margin for the STRND-MDS colour bar
D_GAP = 35.0 if V2 else 31.0  # from D frame right to F frame left (F y ticks + label)
f = (PW - M_L - D_GAP - 2 * GF - F_RM) / 4
SF, SD = f / FS, f / D_KNN.width
yF = y3 + (T_LAB + 4.5 if V2 else 11.0)  # top of the first heatmap row (titles above)
GFR = 6.0                   # vertical gap between the KNN and CPD rows
PD = []
for k, (fr, yl) in enumerate(((D_KNN, "KNN"), (D_CPD, "CPD"))):
    P = Piece(fr + MRG, M_L - MRG[2] * SD, yF + k * (f + GFR) - MRG[2] * SD, SD)
    restroke(P, fr, 0.18754689395427704)
    redash(P, fr + (-0.1, -0.1, 0.1, 0.1), 0.563)
    axes_text(P, fr, TK1, TK1, xlab="D" if k else None, ylab=yl, xticks=bool(k), src_x=cx(fr), src_y=cy(fr))
    PD.append(P)
letter(0, y3, "D")
for P, x, y, t in ((PD[0], 94.05, 385.6, "MDS"), (PD[0], 94.15, 443.5, "STRND"),
                   (PD[1], 295.6, 364.35, "MDS"), (PD[1], 252.15, 377.7, "STRND")):
    if V2 and P is PD[1] and t == "MDS":
        continue
    text(*P(x, y), t, T_TICK, "c")
if V2:   # D (CPD): 'MDS' touched its curve; put it in the free area left of the drops with a black leader line
    fr = D_CPD
    yv = 0.42                                          # leader ends on the MDS (rightmost) curve at CPD = yv
    pts = [q for d in DRAW if d["type"] == "s" and abs((d.get("width") or 0) - 1.8755) < 0.01
           and fr.contains(d["rect"]) for it in d["items"] if it[0] == "l" for q in it[1:3]]
    ys = cy(fr)(yv)
    xm = max(q.x for q in pts if abs(q.y - ys) < 1.2)
    P = PD[1]
    xl, yl = P(cx(fr)(0.60), ys)
    w = text(xl, yl, "MDS", T_TICK, "r")
    xe, ye = P(xm, ys)
    pg.draw_line((xl + 1.2, yl), (xe - 0.9, ye), color=(0, 0, 0), width=0.5)
xF0 = M_L + f + D_GAP
letter(xF0 - 24.0, y3, "F")
for i, title in enumerate(("STRND", "MDS", "STRND - MDS Diff")):
    for j in range(2):
        fr = fz.Rect(FX[i], FY[j], FX[i] + FS, FY[j] + FS)
        P = Piece(fr + (-0.4, -0.4, 0.4, 0.4), xF0 + i * (f + GF) - 0.4 * SF, yF + j * (f + GFR) - 0.4 * SF, SF,
                  raster=RASTER and not G, draw=not G)
        if G:   # cells as an image built from the artwork's cell rectangles; native colour-bar image
            pg.insert_image(P.rect(fr), pixmap=cell_render(fr, P.s) if H5 else cell_image(fr, P.s))
            if i == 0:
                xref, bb = ((11450, (135.0, 516.27, 139.681, 610.197)), (11451, (135.261, 669.013, 139.942, 762.94)))[j]
                pg.insert_image(P.rect(fz.Rect(bb)), pixmap=flipped(xref))
        if RASTER and i == 0:   # colour-bar outline and ticks vector over the raster
            cbr = CB_IN[j] + (-0.5, -0.5, 0.5, 0.5)
            for d in DRAW:
                if cbr.contains(d["rect"]) and d["type"] == "s":
                    redraw(P, d)
        restroke(P, fr, 0.25006285309791565)
        redash(P, fr + (-0.1, -0.1, 0.1, 0.1), 0.5001257061958313)
        r = axes_text(P, fr, TKF, TKF, xfmt=ffmt, yfmt=ffmt, xlab="D" if j else None, xlab_sub="true",
                      ylab="D" if i == 0 else None, ylab_sub="false", xticks=bool(j), yticks=i == 0,
                      src_x=fx(FX[i]), src_y=fy(FY[j]))
        if j == 0:
            text((r.x0 + r.x1) / 2, yF - (0.4 * T_LAB + 2.2 if V2 else 5.0), title, T_LAB, "c")
        if i == 0:      # KNN / CPD colour bar inside the STRND heatmap: re-typeset its ticks and label
            cb = CB_IN[j]
            for v in TK1:
                text(*P(cb.x1 + 1.2, cb.y1 - v * cb.height), f"{v:.1f}", T_CB, "l")
            text(*P(cb.x0 - 1.6, (cb.y0 + cb.y1) / 2 - 0.5), ("KNN", "CPD")[j], T_TICK, "r")
        if i == 2:      # STRND - MDS bar moved to the right of the heatmap
            cb = CB_DIFF[j]
            Q = Piece(cb + (-0.3, -0.3, 0.9, 0.3), r.x1 + 2.5, P(0, cb.y0)[1] - 0.3 * SF, SF, DOC_CB, draw=not RASTER)
            if RASTER:      # the artwork's own colour-bar image (78 x 1565 px, drawn flipped), then outline + ticks
                pg.insert_image(Q.rect(fz.Rect(479.095, cb.y1 - 0.03 - 93.927, 479.095 + 4.681, cb.y1 - 0.03)),
                                pixmap=flipped(11453))
                for d in DRAW:
                    if (cb + (-0.5, -0.5, 0.6, 0.5)).contains(d["rect"]) and d["type"] == "s":
                        redraw(Q, d)
            for k in range(9):
                v = -1 + 0.25 * k
                text(*Q(cb.x1 + 1.8, cb.y1 - (v + 1) / 2 * cb.height), f"{v:.2f}".replace("-", "−"),
                     T_TICK, "l")
            text(r.x1 - 2.5, P(0, 540.1 + j * 156.7)[1], ("STRND - MDS KNN", "STRND - MDS CPD")[j], T_TICK, "r")
H = yF + 2 * f + GFR + XLAB_DY + 0.642 * T_LAB + 2.5
assert H <= H_MAX + 0.1, H
fin = fz.open()                                      # crop to the used height
fin.new_page(width=PW, height=H).show_pdf_page(fz.Rect(0, 0, PW, H), out, 0, clip=fz.Rect(0, 0, PW, H))
if RASTER:
    fin.subset_fonts()                               # 5-F: embed only the glyphs used (full Arial files were 0.75 MB)
fin.save(OUT / f"{args.stem}.pdf", garbage=4 if RASTER else 3, deflate=True)
fz.open(OUT / f"{args.stem}.pdf")[0].get_pixmap(dpi=300).save(OUT / f"{args.stem}.png")
print(f"wrote {OUT / args.stem}.pdf  {PW / 72 * 25.4:.1f} x {H / 72 * 25.4:.1f} mm")
