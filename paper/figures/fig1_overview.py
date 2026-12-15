"""Paper Fig 1 (overview), final: David's May vector PDF + fix 1b + text/alignment cleanup (David, 29 Oct).

Starts from the May vector PDF and keeps every graphic as vector. All text is removed from the source (redaction,
graphics kept) and re-typeset with the font embedded in the source (ArialMT subset; panel letters Arial-BoldMT),
at three sizes only, given at print size for a 174 mm wide figure:
  body labels 7.5 pt   panel titles ("Localization from mere connectivity", "Challenges") 8.5 pt   panel letters 9 pt bold
Layout (fix 1b): old panel b (Applications) dropped, panel a spread over the full width (graphics x1.2),
old c/d relabelled b/c, interaction-range cue (outline, radius arrow, r, "large/small range") on the schematic discs.
Alignment: every label is centred on the graphic it names (panel a headers on their disc/box, column headers on the
point-cloud column centres, row labels and range words on the schematic discs, pill labels in their pills); the
two-line panel-a header sits on the same baseline as the one-line ones; panel letters share x = 2 pt and sit on the
first text line of their panel; the row arrows are redrawn at the disc centres.

Input : paper/artwork/Fig_1_overview.pdf (copy of the May Overleaf export) (sha256 in paper/data/final_inputs.csv)
Output: runs/2026-10-29_fig1_final/fig1.pdf (174 mm wide) and fig1.png (300 dpi)
  nice -n 19 .venv/bin/python paper/figures/fig1_overview.py [--layout 1a|1e|1f]   (1a -> runs/2026-11-17_fig_changes/fig1_1a.*, version 1-D;
  1e/1f -> runs/2026-11-25_fig_changes/fig1_1e.*, fig1_1f.*, versions 1-E/1-F, compact)
"""
import hashlib
import os
import math
from pathlib import Path

import pymupdf as fz

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "paper/artwork/Fig_1_overview.pdf"
OUT = ROOT / "runs/2026-10-29_fig1_final"

W = 461.0                      # source width (pt); the output is scaled to 174 mm
K = 174 / 25.4 * 72 / W        # stage-1 -> print scale (1.0699)
FS_BODY, FS_TITLE, FS_LETTER = 7.5 / K, 8.5 / K, 9.0 / K   # stage-1 sizes giving 7.5 / 8.5 / 9 pt in print
S = 1.2                        # panel-a graphics scale (fix 1b)
Y0, Y1 = 17.0, 128.0           # panel-a band in the source
DYB = 7.6                      # shift of panels b-c (source y >= 140): 'Challenges' sits ~10 pt below panel a
H1 = 581.0 + DYB + 14.0        # stage-1 height (room for 'small range' under the last disc)
RED = (0.50, 0.0, 0.0)

# column centres of the point clouds (mean over the three rows of the source; spread <= 1.2 pt)
COLS = (168.9, 279.8, 390.6)
DISC_X = 46.65                 # centre of the two schematic discs (and of the row labels)
DISC_Y = (430.4, 540.7)        # disc centres (source)
DISC_R_OUTER_BOTTOM = (460.7, 571.1)


def fonts():
    d = fz.open(SRC)
    reg = bold = None
    for f in d.get_page_fonts(0):
        _, _, _, buf = d.extract_font(f[0])
        if "Bold" in f[3]:
            bold = buf
        else:
            reg = buf
    ital = (Path(__import__("matplotlib").__file__).parent / "mpl-data/fonts/ttf/STIXGeneralItalic.ttf").read_bytes()
    return reg, bold, ital


def source_graphics_only():
    """Source page with all text removed (vector graphics kept) and the two row arrows removed (redrawn later)."""
    d = fz.open(SRC)
    p = d[0]
    for b in p.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                p.add_redact_annot(fz.Rect(s["bbox"]))
    p.apply_redactions(images=fz.PDF_REDACT_IMAGE_NONE, graphics=fz.PDF_REDACT_LINE_ART_NONE)
    for r in [(95.5, 424.5, 106.5, 430.0), (95.5, 539.0, 106.5, 544.5)]:   # the two '->' between disc and clouds
        p.add_redact_annot(fz.Rect(*r))
    p.apply_redactions(images=fz.PDF_REDACT_IMAGE_NONE, graphics=fz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED)
    return d


def arrow(p, a, b, col=(0, 0, 0), w=0.8, head=4.0, hw=1.6):
    (x0, y0), (x1, y1) = a, b
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    bx, by = x1 - ux * head, y1 - uy * head
    p.draw_line(fz.Point(x0, y0), fz.Point(bx, by), color=col, width=w)
    p.draw_polyline([fz.Point(x1, y1), fz.Point(bx - uy * hw, by + ux * hw), fz.Point(bx + uy * hw, by - ux * hw),
                     fz.Point(x1, y1)], color=None, fill=col, width=0, closePath=True)


def build(layout="1b"):
    """layout '1b' = 1-C (29 Oct, the default file); '1a' = 1-D (David, 17 Nov): the look of fix 1a (thin range
    outline, no 'large/small range' words, larger text) with the clean typesetting of 1-C: one font, panel-a headers
    the same size as the rest, the title one step larger, everything centred."""
    global FS_BODY, FS_TITLE, FS_LETTER, H1
    if layout == "1a":
        FS_BODY, FS_TITLE, FS_LETTER = 8.5 / K, 9.5 / K, 10.0 / K
        H1 = 581.0 + DYB + 4.0
    out_dir, stem = (OUT, "fig1") if layout == "1b" else (ROOT / "runs/2026-11-17_fig_changes", "fig1_1a")
    if os.environ.get("PAPER_OUT_DIR"):   # paper/build_final.py
        out_dir = Path(os.environ["PAPER_OUT_DIR"])
    reg, bold, ital = fonts()
    # panel letters are bold capitals (Cell Press, 17 Nov); the source's Arial-BoldMT subset has no capitals, so they use
    # MuPDF's built-in Helvetica-Bold (Arial metrics), embedded, as in Fig 5
    letterbd = fz.Font("hebo").buffer
    F = {"arial": fz.Font(fontbuffer=reg), "arialbd": fz.Font(fontbuffer=bold), "stixit": fz.Font(fontbuffer=ital),
         "letterbd": fz.Font(fontbuffer=letterbd)}
    src, orig = source_graphics_only(), fz.open(SRC)
    doc = fz.open()
    p = doc.new_page(width=W, height=H1)
    for name, buf in (("arial", reg), ("arialbd", bold), ("stixit", ital), ("letterbd", letterbd)):
        p.insert_font(fontname=name, fontbuffer=buf)
    texts = []   # (label, size_pt_print, role) for the README audit

    def put(s, x, y, fs, font="arial", color=(0, 0, 0), align="center", role="body"):
        w = F[font].text_length(s, fs)
        x0 = x - w / 2 if align == "center" else x
        p.insert_text((x0, y), s, fontname=font, fontsize=fs, color=color)
        texts.append((s, round(fs * K, 2), role, round(x0, 1), round(y, 1)))

    # ---------------- panel a (graphics x1.2, fix 1b) ----------------
    c1 = fz.Rect(0, Y0, 196, Y1)
    p.show_pdf_page(fz.Rect(0, Y0, c1.width * S, Y0 + c1.height * S), src, 0, clip=c1)
    p.draw_rect(fz.Rect(190.5 * S, Y0 + 82 * S - Y0 * S, 196 * S + 1, Y0 + 88 * S - Y0 * S), color=None, fill=(1, 1, 1))
    c3 = fz.Rect(226, Y0, 326, Y1)
    x3 = W - 2 - c3.width * S
    p.show_pdf_page(fz.Rect(x3, Y0, x3 + c3.width * S, Y0 + c3.height * S), src, 0, clip=c3)
    ya = Y0 + (85 - Y0) * S
    arrow(p, (196 * S + 18, ya), (x3 + (239 - 226) * S - 14, ya), w=2.0 * S * 0.9, head=9, hw=4.5)
    sy = lambda y: Y0 + (y - Y0) * S                       # noqa: E731
    yA = 10.0                                              # first baseline: letter a + panel title
    put("A", 2.0, yA, FS_LETTER, "letterbd", align="left", role="panel letter")
    put("Localization from mere connectivity", W / 2, yA, FS_TITLE, role="panel title")
    yh = sy(35.07) - 2.0                                   # common baseline of the panel-a headers
    put("Original Layout", (6.9 + 89.4) / 2 * S, yh, FS_BODY)
    xbox = (138.4 + 180.1) / 2 * S
    put("Observed Data:", xbox, yh - 1.2 * FS_BODY, FS_BODY)
    put("Connections Only", xbox, yh, FS_BODY)
    put("Reconstructed Layout", x3 + ((239.5 + 321.9) / 2 - 226) * S, yh, FS_BODY)

    # ---------------- panels b, c (source y >= 140, shifted by DYB) ----------------
    p.show_pdf_page(fz.Rect(0, 140 + DYB, W, 581 + DYB), src, 0, clip=fz.Rect(0, 140, W, 581))
    yb = 160.58 + DYB
    put("B", 2.0, yb, FS_LETTER, "letterbd", align="left", role="panel letter")
    put("Challenges", 277.4, yb, FS_TITLE, role="panel title")
    for name, xc in zip(("Noise", "Inhomogeneity", "Manifold geometry"), COLS):
        put(name, xc, 183.5 + DYB, FS_BODY, role="column header")
    capc = 0.716 * FS_BODY / 2                              # half cap height: centres a label vertically
    put("Original", (10.5 + 88.8) / 2, (197.1 + 223.6) / 2 + DYB + capc, FS_BODY, role="row label (pill)")
    put("C", 2.0, 331.0 + DYB, FS_LETTER, "letterbd", align="left", role="panel letter")
    put("Reconstructed", (10.5 + 88.8) / 2, (335.9 + 362.5) / 2 + DYB + capc, FS_BODY, role="row label (pill)")
    put("Our proposal:", DISC_X, 381.5 + DYB, FS_BODY, role="row label")
    put("Promiscuous connections", DISC_X, 381.5 + 1.2 * FS_BODY + DYB + 2.0, FS_BODY, role="row label")
    put("Prevalent idea:", DISC_X, 489.8 + DYB, FS_BODY, role="row label")
    put("Proximity connections", DISC_X, 489.8 + 1.2 * FS_BODY + DYB + 2.0, FS_BODY, role="row label")
    # row arrows, redrawn at the disc centres
    for cy in DISC_Y:
        arrow(p, (96.3, cy + DYB), (106.0, cy + DYB), w=0.75, head=2.9, hw=1.6)
    # interaction-range cue (fix 1b)
    for (cy, r, ang, lab, word), yb_ in zip(
            [(DISC_Y[0], 19.33, 180, (-11.5, -2.0), "large range"), (DISC_Y[1], 6.75, 0, (8.0, 2.6), "small range")],
            DISC_R_OUTER_BOTTOM):
        cy += DYB
        p.draw_circle(fz.Point(DISC_X, cy), r, color=RED, width=1.0 if layout == "1b" else 0.6)
        u = (math.cos(math.radians(ang)), math.sin(math.radians(ang)))
        arrow(p, (DISC_X + u[0] * 1.9, cy + u[1] * 1.9), (DISC_X + u[0] * r, cy + u[1] * r), col=RED, w=0.6,
              head=min(3.0, r * 0.45), hw=min(1.3, r * 0.2))
        put("r", DISC_X + lab[0], cy + lab[1], FS_BODY, "stixit", color=RED, align="left", role="symbol")
        if layout == "1b":
            put(word, DISC_X, yb_ + DYB + FS_BODY + 1.0, FS_BODY, color=RED, role="range label")

    # ---------------- stage 2: scale to 174 mm ----------------
    out_dir.mkdir(parents=True, exist_ok=True)
    out = fz.open()
    q = out.new_page(width=W * K, height=H1 * K)
    q.show_pdf_page(q.rect, doc, 0)
    out.save(out_dir / f"{stem}.pdf", garbage=3, deflate=True)
    q.get_pixmap(dpi=300).save(out_dir / f"{stem}.png")
    with open(out_dir / ("text_sizes.tsv" if layout == "1b" else f"{stem}_text_sizes.tsv"), "w") as fh:
        fh.write("label\tprint_pt\trole\tx_stage1\tbaseline_stage1\n")
        for t in texts:
            fh.write("\t".join(map(str, t)) + "\n")
    print(f"fig1: {W * K / 72 * 25.4:.1f} x {H1 * K / 72 * 25.4:.1f} mm; source sha256 "
          f"{hashlib.sha256(SRC.read_bytes()).hexdigest()[:12]}; {len(texts)} text items")


# ------------------------------------------------------------------ compact layouts 1-E / 1-F (David, 25 Nov)
# "Fig 1 is way too big (almost the whole page)". Same content and reading order as 1-D, rebuilt from the same vector
# source: panel A scaled down (S_A instead of 1.2); the pills and bars ("Original", "Reconstructed") and the two long
# grey column lines removed and replaced by plain row labels and short separators; the row labels of panel C put to the
# left of their schematic disc instead of above it; the point clouds scaled by s. 1-E: S_A 0.9, s 0.85; 1-F: S_A 0.8,
# s 0.72 (smallest that keeps body text at 8.5 pt without crowding).
def source_graphics_compact():
    d = source_graphics_only()
    p = d[0]
    # touch points that hit only the bar/pill/line paths (checked against p.get_drawings())
    for r in [(100.0, 198.5, 104.0, 200.5), (20.0, 205.0, 24.0, 207.0), (100.0, 337.5, 104.0, 339.5),
              (20.0, 345.0, 24.0, 347.0), (222.9, 322.0, 223.5, 326.0), (334.1, 322.0, 334.7, 326.0)]:
        p.add_redact_annot(fz.Rect(*r))
    p.apply_redactions(images=fz.PDF_REDACT_IMAGE_NONE, graphics=fz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED)
    return d


def build_compact(stem, S_A, s):
    K_ = K
    fsb, fst, fsl = 8.5 / K_, 9.5 / K_, 10.0 / K_
    reg, bold, ital = fonts()
    letterbd = fz.Font("hebo").buffer
    F = {"arial": fz.Font(fontbuffer=reg), "stixit": fz.Font(fontbuffer=ital), "letterbd": fz.Font(fontbuffer=letterbd)}
    src = source_graphics_compact()
    doc = fz.open()
    p = doc.new_page(width=W, height=1000)
    for name, buf in (("arial", reg), ("stixit", ital), ("letterbd", letterbd)):
        p.insert_font(fontname=name, fontbuffer=buf)
    texts = []

    def put(t, x, y, fs, font="arial", color=(0, 0, 0), align="center", role="body"):
        w = F[font].text_length(t, fs)
        x0 = x - w / 2 if align == "center" else (x - w if align == "right" else x)
        p.insert_text((x0, y), t, fontname=font, fontsize=fs, color=color)
        texts.append((t, round(fs * K_, 2), role, round(x0, 1), round(y, 1)))

    # ---------------- panel A ----------------
    yA = 10.0
    put("A", 2.0, yA, fsl, "letterbd", align="left", role="panel letter")
    put("Localization from mere connectivity", W / 2, yA, fst, role="panel title")
    Y0a = 26.0                                    # top of the panel-A graphics (source y 17 maps here)
    sy = lambda y: Y0a + (y - Y0) * S_A           # noqa: E731
    # panel A as one centred group with a short arrow (1-D spread it over the full width)
    c1 = fz.Rect(0, Y0, 196, Y1)
    c3 = fz.Rect(236, Y0, 326, Y1)                # from x 236: leaves out the tip of the source arrow
    GAP = 70.0
    xa = (W - (c1.width + c3.width) * S_A - GAP) / 2
    p.show_pdf_page(fz.Rect(xa, Y0a, xa + c1.width * S_A, Y0a + c1.height * S_A), src, 0, clip=c1)
    p.draw_rect(fz.Rect(xa + 190.5 * S_A, sy(82), xa + 196 * S_A + 1, sy(88)), color=None, fill=(1, 1, 1))
    x3 = xa + c1.width * S_A + GAP
    p.show_pdf_page(fz.Rect(x3, Y0a, x3 + c3.width * S_A, Y0a + c3.height * S_A), src, 0, clip=c3)
    ya = sy(85)
    arrow(p, (xa + 196 * S_A + 12, ya), (x3 + (239 - 236) * S_A - 10, ya), w=2.0 * S_A * 0.9, head=9 * S_A / 1.2, hw=4.5 * S_A / 1.2)
    yh = sy(35.07) - 2.0
    put("Original Layout", xa + (6.9 + 89.4) / 2 * S_A, yh, fsb)
    xbox = xa + (138.4 + 180.1) / 2 * S_A
    put("Observed Data:", xbox, yh - 1.2 * fsb, fsb)
    put("Connections Only", xbox, yh, fsb)
    put("Reconstructed Layout", x3 + ((239.5 + 321.9) / 2 - 236) * S_A, yh, fsb)
    yA_end = sy(Y1)

    # ---------------- panels B, C: clouds block (source x 105-461), right-aligned ----------------
    XL = 105.0
    xoff = W - 2 - (W - XL) * s
    mx = lambda x: xoff + (x - XL) * s            # noqa: E731
    cols = [mx(c) for c in COLS]
    yb = yA_end + 13.0
    put("B", 2.0, yb, fsl, "letterbd", align="left", role="panel letter")
    put("Challenges", cols[1], yb, fst, role="panel title")
    yhdr = yb + 1.25 * fsb + 2.0
    for name, xc in zip(("Noise", "Inhomogeneity", "Manifold geometry"), cols):
        put(name, xc, yhdr, fsb, role="column header")

    def row(y_top, sy0, sy1):
        p.show_pdf_page(fz.Rect(xoff, y_top, W - 2, y_top + (sy1 - sy0) * s), src, 0, clip=fz.Rect(XL, sy0, W, sy1))
        return lambda y: y_top + (y - sy0) * s    # noqa: E731

    capc = 0.716 * fsb / 2
    r1 = row(yhdr + 3.0, 181.0, 316.0)
    put("Original", (xoff - 8) / 2, r1(265.0) + capc, fsb, role="row label")
    y1_end = r1(316.0)
    yc = y1_end + 12.0
    put("C", 2.0, yc, fsl, "letterbd", align="left", role="panel letter")
    put("Reconstructed", cols[1], yc, fst, role="panel title")
    rows = []
    y_top = yc + 5.0
    for (sy0, sy1, cy, r_, ang, lab, l1, l2) in [
            (369.0, 470.0, DISC_Y[0], 19.33, 180, (-11.5, -2.0), "Our proposal:", "Promiscuous connections"),
            (473.0, 580.0, DISC_Y[1], 6.75, 0, (8.0, 2.6), "Prevalent idea:", "Proximity connections")]:
        rr = row(y_top, sy0, sy1)
        # schematic disc (source x 14-80), scaled by s, left of the clouds with room for the row arrow
        dw = 66.0 * s
        dx0 = xoff - 12.0 - dw
        dcy = rr(cy)
        p.show_pdf_page(fz.Rect(dx0, dcy - 33.0 * s, dx0 + dw, dcy + 33.0 * s), src, 0,
                        clip=fz.Rect(14.0, cy - 33.0, 80.0, cy + 33.0))
        dcx = dx0 + (DISC_X - 14.0) * s
        p.draw_circle(fz.Point(dcx, dcy), r_ * s, color=RED, width=0.6)
        u = (math.cos(math.radians(ang)), math.sin(math.radians(ang)))
        arrow(p, (dcx + u[0] * 1.9 * s, dcy + u[1] * 1.9 * s), (dcx + u[0] * r_ * s, dcy + u[1] * r_ * s), col=RED, w=0.6,
              head=min(3.0, r_ * s * 0.45), hw=min(1.3, r_ * s * 0.2))
        put("r", dcx + lab[0] * s, dcy + lab[1] * s, fsb, "stixit", color=RED, align="left", role="symbol")
        arrow(p, (dx0 + dw + 2.0, dcy), (xoff - 2.0, dcy), w=0.75, head=2.9, hw=1.6)
        # two-line label, centred left of the disc
        xt = (dx0 - 3.0) / 2
        lines = [l1] + ([l2] if F["arial"].text_length(l2, fsb) < dx0 - 6 else l2.split(" "))
        lh = 1.25 * fsb
        y0t = dcy - (len(lines) - 1) * lh / 2 + capc
        for k, t in enumerate(lines):
            put(t, xt, y0t + k * lh, fsb, role="row label")
        rows.append(rr)
        y_top = rr(sy1) + 2.0
    H = y_top + 2.0
    # short column separators over the cloud rows
    for xs_ in (223.25, 334.4):
        p.draw_line(fz.Point(mx(xs_), yhdr + 3.0), fz.Point(mx(xs_), H - 3.0), color=(0.82, 0.82, 0.82), width=0.9)

    out_dir = Path(os.environ.get("PAPER_OUT_DIR") or ROOT / "runs/2026-11-25_fig_changes")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = fz.open()
    q = out.new_page(width=W * K_, height=H * K_)
    q.show_pdf_page(q.rect, doc, 0, clip=fz.Rect(0, 0, W, H))
    out.save(out_dir / f"{stem}.pdf", garbage=3, deflate=True)
    q.get_pixmap(dpi=300).save(out_dir / f"{stem}.png")
    with open(out_dir / f"{stem}_text_sizes.tsv", "w") as fh:
        fh.write("label\tprint_pt\trole\tx_stage1\tbaseline_stage1\n")
        for t in texts:
            fh.write("\t".join(map(str, t)) + "\n")
    print(f"{stem}: {W * K_ / 72 * 25.4:.1f} x {H * K_ / 72 * 25.4:.1f} mm (1-D: 174 x 224 mm)")


# ------------------------------------------------------------------ transposed layout 1-G (David, 25 Nov)
# "the thing that might change the ratio is for the 'Challenges' rows to be rotated 90 degrees; right now there is a lot of
# white space, for example in panel B". The grid is transposed: the three challenges become rows (name + its ground-truth
# icon on the left), the columns are Original | Our proposal (promiscuous) | Prevalent idea (proximity), each
# reconstruction column headed by its schematic disc. The transposed grid alone is no shorter (still 3 x 3 square
# cells), so panel A is stacked vertically to its left, which is what removes the height. Same vector source, no
# cloud redrawn: each cloud is cropped from its source cell; the inset icons are cut out of the source stream and
# placed in the row-label column, so the 'Original' clouds are shown whole.
ICONS_SPAN = (374474, 394067)   # byte range of the three inset icons in the source content stream (xref 4)


def source_split():
    """(clouds-only source, icons-only source), both with text and the source arrows removed."""
    raw = fz.open(SRC)
    c = raw.xref_stream(4)
    a, b = ICONS_SPAN
    assert c[a:a + 8] == b"1 1 1 rg" and c[b:b + 11] == b"0 0 0 rg BT"
    head = c[:c.find(b"\nq\n") + 3]
    docs = []
    for body in (c[:a] + c[b:], head + b"/a0 gs\n" + c[a:b] + b"\nQ\n"):
        d = fz.open(SRC)
        d.update_stream(4, body)
        p = d[0]
        for bl in p.get_text("dict")["blocks"]:
            for l in bl.get("lines", []):
                for sp in l["spans"]:
                    p.add_redact_annot(fz.Rect(sp["bbox"]))
        p.apply_redactions(images=fz.PDF_REDACT_IMAGE_NONE, graphics=fz.PDF_REDACT_LINE_ART_NONE)
        for r in [(222.9, 322.0, 223.5, 326.0), (334.1, 322.0, 334.7, 326.0)]:   # the two long grey column lines
            p.add_redact_annot(fz.Rect(*r))
        p.apply_redactions(images=fz.PDF_REDACT_IMAGE_NONE, graphics=fz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED)
        docs.append(d)
    return docs


def source_no_zoom():
    """Compact source with the two thin zoom lines of panel A removed (1-H redraws them)."""
    d = source_graphics_compact()
    p = d[0]
    for r in [(109.5, 66.0, 110.5, 67.2), (109.5, 105.3, 110.5, 106.5)]:   # points on drawings 45 and 46 only
        p.add_redact_annot(fz.Rect(*r))
    p.apply_redactions(images=fz.PDF_REDACT_IMAGE_NONE, graphics=fz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED)
    return d


def source_light(d):
    """1-N: the same source without the 9000 point-cloud forms (source /x10 ... /x9009, 1000 per cloud cell, the 4th to
    9003rd form call; the first 3 and last 2 are translucent pills of panel A / the old bars and stay), so the vector parts still placed with show_pdf_page
    (panel A, schematic discs) no longer embed the cloud paths."""
    import re
    p = d[0]
    xs = p.get_contents()
    # redaction renames the forms (Fm1 ... Fm9005) but keeps their order: drop the Do calls by position
    c = p.read_contents()
    calls = list(re.finditer(rb"/[A-Za-z0-9_.]+\s+Do\b", c))
    assert len(calls) == 9005, len(calls)
    for m in reversed(calls[3:9003]):
        c = c[:m.start()] + c[m.end():]
    d.update_stream(xs[0], c)
    for x in xs[1:]:
        d.update_stream(x, b"")
    return prune_xobjects(d)


def prune_xobjects(d):
    """1-N: keep in the page's /XObject resources only the forms its content still calls (the source lists ~36k forms,
    one per cloud point, and show_pdf_page would copy all of them)."""
    import re
    p = d[0]
    used = set(re.findall(rb"/([A-Za-z0-9_.]+)\s+Do\b", p.read_contents()))
    kind, xo = d.xref_get_key(p.xref, "Resources/XObject")
    if kind == "xref":
        xo = d.xref_object(int(xo.split()[0]))
    pairs = re.findall(r"/([A-Za-z0-9_.]+)\s+(\d+)\s+0\s+R", xo)
    d.xref_set_key(p.xref, "Resources/XObject",
                   "<<" + " ".join(f"/{n} {x} 0 R" for n, x in pairs if n.encode() in used) + ">>")
    return d


def place_raster(p, rect, srcdoc, clip, k_print, dpi=300):
    """1-N: render `clip` of srcdoc page 0 to a pixmap at `dpi` of its printed size (rect width x k_print pt) and place
    it at `rect` (transparent background, so overlapping neighbouring cells are not covered)."""
    z = rect.width * k_print / 72.0 * dpi / clip.width
    pix = srcdoc[0].get_pixmap(matrix=fz.Matrix(z, z), clip=clip, alpha=False)
    p.insert_image(rect, pixmap=pix)


def panel_a_stack(p, put, F, x_left, AW, yT, y_bot, fsb, fst, one_line=False, zoom_w=None, box_black=False, title_dx=0.0,
                  light=False, dotted=None):
    """Panel A as one column (1-H): Original Layout disc, the connections box under it (zoom lines redrawn from the
    highlighted path to the box), an arrow down, and the Reconstructed Layout disc directly under the original one,
    same size, labels on the same axis. Scaled so the column ends at y_bot (the bottom of the grid)."""
    src = source_light(source_no_zoom()) if light else source_no_zoom()
    lh = 1.2 * fsb
    DIA, BOXW, BOXH = 82.5, 41.7, 57.6
    G1, G2 = 10.0, 26.0                                     # disc -> box gap; box -> second disc (arrow + label)
    yh1 = yT + (0.0 if one_line else 1.2 * fst) + lh + 4.0  # 'Original Layout' baseline
    yd1 = yh1 + 4.0
    S = (y_bot - yd1 - G1 - G2) / (2 * DIA + BOXH)
    tw = max(F["arial"].text_length(t, fsb) for t in ("Observed Data:", "Connections Only"))
    S = min(S, (AW - 6.0 - tw) / (DIA / 2 + BOXW / 2))      # disc half + box half + text must fit in AW
    xd = x_left + max(DIA * S / 2, (AW - (DIA * S / 2 + BOXW * S / 2 + 6.0 + tw)) / 2 + DIA * S / 2)
    if one_line:   # 1-L: the title fits on one line at 7 pt, on the baseline of 'Challenges' and 'Reconstructed'
        put("Localization from mere connectivity", x_left - 4 + AW / 2 + title_dx, yT, fst, role="panel title")
    else:
        put("Localization from", x_left - 4 + AW / 2, yT, fst, role="panel title")
        put("mere connectivity", x_left - 4 + AW / 2, yT + 1.2 * fst, fst, role="panel title")

    def place(clip, cx_src, top_src, x_c, y_top):
        r = fz.Rect(*clip)
        x0 = x_c - (cx_src - r.x0) * S
        y0 = y_top - (top_src - r.y0) * S
        p.show_pdf_page(fz.Rect(x0, y0, x0 + r.width * S, y0 + r.height * S), src, 0, clip=r)
        return lambda x, y: (x0 + (x - r.x0) * S, y0 + (y - r.y0) * S)   # noqa: E731

    put("Original Layout", xd, yh1, fsb)
    m1 = place((6.4, 40.2, 89.9, 123.6), 48.15, 40.7, xd, yd1)
    yb = yd1 + DIA * S + G1
    m2 = place((137.9, 53.7, 180.6, 112.3), 159.25, 54.2, xd, yb)
    # zoom lines: highlighted path (pill, source 26.9-70.8 x 83-97.8) -> top corners of the box
    if dotted:   # 1-O (David's Inkscape edit, 26 Nov): two vertical dotted lines, pill -> box sides, at his positions
        for a, b in dotted["lines"]:
            p.draw_line(fz.Point(*a), fz.Point(*b), color=(0, 0, 0), width=dotted["w"], dashes=dotted["dashes"])
    for (px, py), (bx, by) in ([] if dotted else [((30.5, 97.6), (138.4, 54.2)), ((67.2, 97.6), (180.1, 54.2))]):
        a, b = m1(px, py), m2(bx, by)
        p.draw_line(fz.Point(*a), fz.Point(*b), color=(0, 0, 0), width=zoom_w or 0.19 * S)
    if box_black:   # 1-M (no grey): the four connection lines in the box render grey in the artwork; redrawn black
        # between the facing node edges (source x 151.73-166.75), so the coloured nodes stay on top
        for yl in (63.968, 76.848, 89.098, 102.480):
            p.draw_line(fz.Point(*m2(151.73, yl)), fz.Point(*m2(166.75, yl)), color=(0, 0, 0), width=0.5 * S)
    xt = xd + BOXW * S / 2 + 6.0
    yc = yb + BOXH * S / 2
    put("Observed Data:", xt, yc - lh / 2 + 0.716 * fsb / 2, fsb, align="left")
    put("Connections Only", xt, yc + lh / 2 + 0.716 * fsb / 2, fsb, align="left")
    yb_end = yb + BOXH * S
    yh2 = yb_end + G2 - 4.0
    arrow(p, (xd, yb_end + 3.0), (xd, yh2 - fsb - 1.0), w=1.4, head=5.0, hw=2.6)
    put("Reconstructed Layout", xd, yh2, fsb)
    place((239.0, 40.2, 322.4, 123.6), 280.7, 40.7, xd, yh2 + 4.0)
    print(f"panel A stack: scale {S:.2f} (1-G 0.62)")
    return yh2 + 4.0 + DIA * S


ARIAL_DIR = Path(os.environ.get("PROMISCUITY_ARIAL_DIR", "/usr/share/fonts/truetype/msttcorefonts"))  # Arial (msttcorefonts); override with PROMISCUITY_ARIAL_DIR


def build_transposed(stem, S_A=0.62, s=0.8, sd=0.6, si=0.75, stackA=False, origArrow=False, std=False, raster=False, d26=False,
                     rdpi=300):
    """std=True (1-L, 26 Nov figure standard, knowledge/figure_standard.md): 170 mm wide, printed at scale 1.0; text
    re-typeset in the full installed Arial (regular, italic for r, bold for the panel letters) instead of the
    source's unnamed ArialMT subset and STIX italic; panel letters 9 pt, titles and headers 7 pt, the symbol r 6 pt."""
    K_ = K
    fsb, fst, fsl = 8.5 / K_, 9.5 / K_, 10.0 / K_
    fsr = fsb
    reg, bold, ital = fonts()
    letterbd = fz.Font("hebo").buffer
    if std:
        K_ = 170 / 25.4 * 72 / W
        fsb, fst, fsl, fsr = 7.0 / K_, 7.0 / K_, 9.0 / K_, 6.0 / K_
        reg, ital, letterbd = ((ARIAL_DIR / n).read_bytes() for n in ("Arial.ttf", "ariali.ttf", "arialbd.ttf"))
    if std == 2:   # 1-M, standard v2 (26 Nov): letters 10 pt, titles/headers 8 pt, r 7 pt upright (no italics)
        fsb, fst, fsl, fsr = 8.0 / K_, 8.0 / K_, 10.0 / K_, 7.0 / K_
        ital = reg
    F = {"arial": fz.Font(fontbuffer=reg), "stixit": fz.Font(fontbuffer=ital), "letterbd": fz.Font(fontbuffer=letterbd)}
    src = source_graphics_compact()
    clouds, icons = source_split()
    if raster:   # 1-N: clouds rasterized below; the vector source keeps only panel A and the schematic discs
        src = source_light(src)
        icons = prune_xobjects(icons)
    doc = fz.open()
    p = doc.new_page(width=W, height=1000)
    for name, buf in (("arial", reg), ("stixit", ital), ("letterbd", letterbd)):
        p.insert_font(fontname=name, fontbuffer=buf)
    texts = []

    def put(t, x, y, fs, font="arial", color=(0, 0, 0), align="center", role="body"):
        w = F[font].text_length(t, fs)
        x0 = x - w / 2 if align == "center" else (x - w if align == "right" else x)
        p.insert_text((x0, y), t, fontname=font, fontsize=fs, color=color)
        texts.append((t, round(fs * K_, 2), role, round(x0, 1), round(y, 1)))

    lh = 1.2 * fsb
    capc = 0.716 * fsb / 2
    yT = 10.0                                               # first baseline (panel letters, titles)
    # ---------------- panel A, stacked vertically on the left ----------------
    xa = 6.0
    if stackA:   # 1-H: drawn after the grid, to fill its height
        AW, yA_end = 142.0, 0.0
        put("A", 2.0, yT, fsl, "letterbd", align="left", role="panel letter")
    else:
        c1 = fz.Rect(0, Y0, 196, Y1)
        c3 = fz.Rect(236, Y0, 326, Y1)
        AW = 196 * S_A + 10
        xa = 6.0                                                # left edge of the c1 graphic
        put("A", 2.0, yT, fsl, "letterbd", align="left", role="panel letter")
        put("Localization from", xa + AW / 2, yT, fst, role="panel title")
        put("mere connectivity", xa + AW / 2, yT + 1.2 * fst, fst, role="panel title")
        yh = yT + 1.2 * fst + 2 * lh + 4.0                      # baseline of the second header line
        put("Original Layout", xa + (6.9 + 89.4) / 2 * S_A, yh, fsb)
        xbox = xa + (138.4 + 180.1) / 2 * S_A
        put("Observed Data:", xbox, yh - lh, fsb)
        put("Connections Only", xbox, yh, fsb)
        yg = yh + 4.0 - (35.07 - Y0) * S_A + 2.0                # source y 35 (top of the disc) just under the headers
        p.show_pdf_page(fz.Rect(xa, yg, xa + c1.width * S_A, yg + c1.height * S_A), src, 0, clip=c1)
        p.draw_rect(fz.Rect(xa + 190.5 * S_A, yg + (82 - Y0) * S_A, xa + 196 * S_A + 1, yg + (88 - Y0) * S_A),
                    color=None, fill=(1, 1, 1))
        y_c1_bot = yg + (123.5 - Y0) * S_A                      # bottom of the original disc
        xm = xa + 196 * S_A / 2
        yr_h = y_c1_bot + 22.0                                  # 'Reconstructed Layout' baseline
        arrow(p, (xm, y_c1_bot + 3.0), (xm, yr_h - fsb - 1.0), w=1.4, head=6.0, hw=3.0)
        put("Reconstructed Layout", xm, yr_h, fsb)
        y3 = yr_h + 4.0 - (35.07 - Y0) * S_A + 2.0
        x3 = xm - ((239.5 + 321.9) / 2 - 236) * S_A
        p.show_pdf_page(fz.Rect(x3, y3, x3 + c3.width * S_A, y3 + c3.height * S_A), src, 0, clip=c3)
        yA_end = y3 + (123.5 - Y0) * S_A

    # ---------------- panels B, C: transposed grid on the right ----------------
    GX = xa + AW + 8.0                                      # left edge of the grid
    LW = 58.0                                               # row-label column
    P = (W - 2 - GX - LW) / 3                               # column pitch
    lx = GX + LW / 2
    cx = [GX + LW + P * (k + 0.5) for k in range(3)]
    put("B", GX, yT, fsl, "letterbd", align="left", role="panel letter")
    if origArrow != "both":
        put("Challenges", (GX + 10 + cx[0] + P / 2) / 2, yT, fst, role="panel title")
    xC = cx[1] - P / 2 + 2
    put("C", xC, yT, fsl, "letterbd", align="left", role="panel letter")
    put("Reconstructed", (cx[1] + cx[2]) / 2, yT, fst, role="panel title")
    # column headers: three lines in the reconstruction columns, then the schematic disc
    y1 = yT + 1.2 * fst + 3.0
    dh = 66.0 * sd
    y_disc_c = y1 + 2 * lh + 4.0 + dh / 2
    for k, (cy, r_, ang, lab, lines) in enumerate([
            (DISC_Y[0], 19.33, 180, (-11.5, -2.0), ("Our proposal:", "Promiscuous", "connections")),
            (DISC_Y[1], 6.75, 0, (8.0, 2.6), ("Prevalent idea:", "Proximity", "connections"))]):
        x = cx[k + 1]
        for i, t in enumerate(lines):
            put(t, x, y1 + i * lh, fsb, role="column header")
        dcy = y_disc_c + 2.0
        dx0 = x - (DISC_X - 14.0) * sd
        p.show_pdf_page(fz.Rect(dx0, dcy - 33.0 * sd, dx0 + dh, dcy + 33.0 * sd), src, 0,
                        clip=fz.Rect(14.0, cy - 33.0, 80.0, cy + 33.0))
        p.draw_circle(fz.Point(x, dcy), r_ * sd, color=RED, width=0.6)
        u = (math.cos(math.radians(ang)), math.sin(math.radians(ang)))
        arrow(p, (x + u[0] * 1.9 * sd, dcy + u[1] * 1.9 * sd), (x + u[0] * r_ * sd, dcy + u[1] * r_ * sd), col=RED,
              w=0.6, head=min(3.0, r_ * sd * 0.45), hw=min(1.3, r_ * sd * 0.2))
        rdx = 1.5 if (std == 2 and k == 1) else 0.0   # 1-M: upright r clear of the small circle's outline
        put("r", x + lab[0] * sd + rdx, dcy + lab[1] * sd, fsr, "stixit", color=RED, align="left", role="symbol")
    y_hdr_end = y_disc_c + 2.0 + dh / 2
    # 1-O: David moved the Original clouds 4.81 pt (print) left and the Manifold/Promiscuous cloud 1.31 pt right
    DX0 = -4.81 / K_ if d26 else 0.0
    dv = lambda x, y: ((x - 0.08) / K_, y * 0.99905 / K_)   # noqa: E731  David's print coords -> stage 1
    if origArrow == "both":   # 1-K: as 1-J, plus 'Challenges' on the same line over the row labels, same arrow to 'Noise'
        dcy0 = y_disc_c + 2.0
        for xh, t in ((cx[0], "Original"), (lx, "Challenges")):
            put(t, xh, dcy0 - 2.0, fst, role="column title")
            arrow(p, (xh, dcy0 + 2.0), (xh, y_hdr_end), w=1.4, head=5.0, hw=2.6)
    elif origArrow == "short":   # 1-J: label centred on the disc centre line, arrow tip on the disc bottom line,
        # same arrow as in panel A (length, width, head)
        dcy0 = y_disc_c + 2.0
        put("Original", cx[0], dcy0 - 2.0, fst, role="column title")
        arrow(p, (cx[0], dcy0 + 2.0), (cx[0], y_hdr_end), w=1.4, head=5.0, hw=2.6)
        print(f"Original arrow length {y_hdr_end - dcy0 - 2.0:.1f} pt")
    elif origArrow == "david":   # 1-O: no arrow; 'Original' 10.9 pt (print) lower than in 1-N, centred on its
        # (moved) column, as in David's Inkscape edit
        put("Original", cx[0] + DX0, y_disc_c + 10.9 / K_, fst, role="column title")
    elif origArrow:   # 1-I: 'Original' in the title size of 'Reconstructed', with an arrow down to its clouds
        yo = y1 + lh
        put("Original", cx[0], yo, fst, role="column title")
        arrow(p, (cx[0], yo + 4.0), (cx[0], y_hdr_end + 3.0), w=1.0, head=4.5, hw=2.2)
    else:
        put("Original", cx[0], y_hdr_end - 2.0, fsb, role="column header")
    # rows: source column j (challenge) -> output row j; source rows (original, promiscuous, proximity) -> columns
    CELL_Y = [(214.5, 314.5), (371.0, 471.0), (481.0, 581.0)]
    ch = 100.0 * s
    y_top = y_hdr_end + 5.0
    icon_x = [(116.3, 159.5), (235.3, 278.5), (341.1, 384.3)]
    for j, (name, xs) in enumerate(zip(("Noise", "Inhomogeneity", "Manifold geometry"), COLS)):
        for k, (sy0, sy1) in enumerate(CELL_Y):
            cw = 110.0 * s
            xk = cx[k] + (DX0 if k == 0 else (1.31 / K_ if (d26 and j == 2 and k == 1) else 0.0))
            if raster:
                place_raster(p, fz.Rect(xk - cw / 2, y_top, xk + cw / 2, y_top + (sy1 - sy0) * s), clouds,
                             fz.Rect(xs - 55.0, sy0, xs + 55.0, sy1), K_, dpi=rdpi)
            else:
                p.show_pdf_page(fz.Rect(cx[k] - cw / 2, y_top, cx[k] + cw / 2, y_top + (sy1 - sy0) * s), clouds, 0,
                                clip=fz.Rect(xs - 55.0, sy0, xs + 55.0, sy1))
        # row label: name above its ground-truth icon, centred on the row
        ix0, ix1 = icon_x[j]
        iw = (ix1 - ix0 + 1) * si
        nl = name.split(" ") if F["arial"].text_length(name, fsb) > LW - 2 else [name]
        block = len(nl) * lh + 3.0 + iw
        yb0 = y_top + ch / 2 - block / 2
        if origArrow == "both":   # row labels at the top of their row: 'Noise' right under its arrow, the others alike
            yb0 = y_top + 1.0
        for i, t in enumerate(nl):
            put(t, lx, yb0 + capc * 2 + i * lh, fsb, role="row label")
        yi = yb0 + len(nl) * lh + 3.0
        p.show_pdf_page(fz.Rect(lx - iw / 2, yi, lx + iw / 2, yi + iw), icons, 0,
                        clip=fz.Rect(ix0 - 0.5, 192.7, ix1 + 0.5, 192.7 + ix1 - ix0 + 1))
        y_top += ch + 3.0
    if stackA:
        yA_end = panel_a_stack(p, put, F, xa, AW, yT, y_top - 3.0, fsb, fst, one_line=std,
                               zoom_w=0.5 / K_ if std else None, box_black=std == 2,
                               title_dx=5.0 if std == 2 else 0.0, light=raster,   # 1-M: 8 pt title, room after A
                               dotted=dict(lines=[(dv(31.96, 96.57), dv(31.96, 149.84)), (dv(85.58, 99.49), dv(85.58, 149.84))],
                                           w=0.468 / K_, dashes=f"[{0.468 / K_:.4f} {1.404 / K_:.4f}] 0") if d26 else None)
    H = max(y_top, yA_end) + 2.0
    if d26:   # 1-O: David's arrows (print: shaft 0.896 pt; head 3.88 long, 4.48 wide, filled and stroked 0.6 pt)
        aw, ah, ahw, hsw = 0.896 / K_, 3.88 / K_, 2.24 / K_, 0.5975 / K_

        def d_arrow(pts, shaft_end):   # polyline shaft (ends inside the head, as in his file) + head at pts[-1]
            (tx, ty), (px_, py_) = pts[-1], pts[-2]
            L = math.hypot(tx - px_, ty - py_)
            ux, uy = (tx - px_) / L, (ty - py_) / L
            bx, by = tx - ux * ah, ty - uy * ah
            p.draw_polyline([fz.Point(*q_) for q_ in pts[:-1]] + [fz.Point(*shaft_end)], color=(0, 0, 0), width=aw,
                            closePath=False)
            p.draw_polyline([fz.Point(tx, ty), fz.Point(bx - uy * ahw, by + ux * ahw), fz.Point(bx + uy * ahw, by - ux * ahw),
                             fz.Point(tx, ty)], color=(0, 0, 0), fill=(0, 0, 0), width=hsw, closePath=True)
        # 'Challenges' elbow: down from under the title, left, down to 'Noise'
        d_arrow([dv(239.93, 27.8), dv(239.93, 36.82), dv(195.44, 36.82), dv(195.44, 104.03)], dv(195.44, 101.44))
        # Original -> Promiscuous, one per row
        for yr in (139.18, 222.87, 309.48):
            d_arrow([dv(302.58, yr), dv(310.97, yr)], dv(308.39, yr))
    for xs_ in ((cx[0] + P / 2, cx[1] + P / 2) if not d26 else ()):   # 1-O: David removed both separators
        if std == 2:   # no grey lines (v2): black hairline-weight separators, 0.5 pt
            p.draw_line(fz.Point(xs_, y1 - fsb), fz.Point(xs_, H - 3.0), color=(0, 0, 0), width=0.5 / K_)
        else:
            p.draw_line(fz.Point(xs_, y1 - fsb), fz.Point(xs_, H - 3.0), color=(0.82, 0.82, 0.82), width=0.9)

    out_dir = Path(os.environ.get("PAPER_OUT_DIR") or ROOT / ("runs/2026-11-26_figure_fonts/fig1" if std else "runs/2026-11-25_fig_changes"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = fz.open()
    q = out.new_page(width=W * K_, height=H * K_)
    q.show_pdf_page(q.rect, doc, 0, clip=fz.Rect(0, 0, W, H))
    out.save(out_dir / f"{stem}.pdf", garbage=3, deflate=True)
    q.get_pixmap(dpi=300).save(out_dir / f"{stem}.png")
    with open(out_dir / f"{stem}_text_sizes.tsv", "w") as fh:
        fh.write("label\tprint_pt\trole\tx_stage1\tbaseline_stage1\n")
        for t in texts:
            fh.write("\t".join(map(str, t)) + "\n")
    print(f"{stem}: {W * K_ / 72 * 25.4:.1f} x {H * K_ / 72 * 25.4:.1f} mm (1-D 224 mm, 1-F 155.8 mm); pitch {P:.1f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--layout", choices=["1b", "1a", "1e", "1f", "1g", "1h", "1i", "1j", "1k", "1l", "1m", "1n", "1o"], default="1b")
    lay = ap.parse_args().layout
    if lay == "1e":
        build_compact("fig1_1e", S_A=0.9, s=0.85)
    elif lay == "1f":
        build_compact("fig1_1f", S_A=0.8, s=0.72)
    elif lay == "1g":
        build_transposed("fig1_1g")
    elif lay == "1h":
        build_transposed("fig1_1h", stackA=True)
    elif lay == "1i":
        build_transposed("fig1_1i", stackA=True, origArrow=True)
    elif lay == "1j":
        build_transposed("fig1_1j", stackA=True, origArrow="short")
    elif lay == "1k":
        build_transposed("fig1_1k", stackA=True, origArrow="both")
    elif lay == "1l":   # 1-J at the 26 Nov print standard (170 mm, Arial, 9/7/6 pt)
        build_transposed("fig1_1l", stackA=True, origArrow="short", std=True)
    elif lay == "1m":   # 1-L at standard v2: 10/8/7 pt, no grey lines, upright r
        build_transposed("fig1_1m", stackA=True, origArrow="short", std=2)
    elif lay == "1n":   # 1-M with the point clouds rasterized at 300 dpi (1-M: 20 MB, ~130k paths)
        build_transposed("fig1_1n", stackA=True, origArrow="short", std=2, raster=True)
    elif lay == "1o":   # 1-N + David's Inkscape edits (26 Nov), clouds at 600 dpi
        build_transposed("fig1_1o", stackA=True, origArrow="david", std=2, raster=True, d26=True, rdpi=600)
    else:
        build(lay)
