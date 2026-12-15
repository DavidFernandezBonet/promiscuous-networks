"""Paper Fig 3, version 3-E (26 Nov, round 2): 3-D with the v2 print standard (knowledge/figure_standard.md):
bigger fonts, no italics (math included), no grey for lines/text.

From the May vector PDF (as 3-C/3-D, with 3-C's two fixes) every piece of text is replaced by real Arial text:
  * the ArialMT spans are redacted (graphics and images kept);
  * the outlined glyphs (matplotlib tick numbers in DejaVu Sans, mathtext in Computer Modern italic) are deleted from
    the content stream and re-typed as upright Arial at their anchor (tick numbers: side facing the axis; labels:
    centre or aligned edge). Math is upright: D with subscript 'ik', K with 'ij', R with superscript 2, bold r_i;
    i, j, k node labels upright.
Sizes (printed): panel letters 10 pt bold; titles, axis labels and condition headers 8 pt (headers bold); tick labels,
colour-bar labels, legends and in-plot notes 7 pt; sub/superscripts 5.5 pt (the floor).
The white circles behind D_ik ... follow their text; the white boxes behind the R^2 notes are redrawn to fit the text
(same white, 75 % opacity). The two grey (0.69) horizontal lines in panel D are drawn black, and the dashed i-k / i-j
lines in A (black at 59 % opacity) opaque. Grey that remains is data:
the grey 'true edges' in the ring rasters and their legend swatch.
Layout: the artwork is cut into four horizontal bands (A/B, C top row, C bottom row, D) placed with small vertical
gaps (BANDS) so the larger text has room; the A and B titles now sit on the same baseline as the panel letters.
The heatmap images are untouched.

Input : paper/artwork/Fig_3_viewpoint_ring.pdf
Output: runs/2026-11-26_figure_fonts/fig3/fig3_e.{pdf,png} (170 mm wide, 300 dpi PNG)
  nice -n 19 .venv/bin/python paper/figures/fig3_print_v2.py
3-F (round 3): with --raster the over-resolved ring renderings are re-sampled to 300 dpi (see downsample) ->
fig3_f.{pdf,png}; everything else identical to 3-E (all text, axes, arrows, circles, boxes and D stay vector).
3-G (round 4): --david = 3-F + David's Inkscape change (D_ik/D_ij labels centred in their circles, as a rule for all six
circle labels) and Lanczos re-sampling of the ring rasters (RING_DPI) -> fig3_g.{pdf,png}.
3-H (26 Nov): --nobold = 3-G with the four condition headers in C (Proximity, Dense, Proximity + noise,
Dense + noise) in regular weight instead of bold (David) -> fig3_h.{pdf,png}.
3-I (26 Nov): --cbarfix (implies --nobold) = 3-H with panel A's two-colour D_sp bar as a clean discrete legend: '1' and
'2' just right of the bar, centred on the black / yellow segments, the detached tick mark removed, 'D_sp' (8 pt) and
'(hop distance)' (7 pt) right next to the labels -> fig3_i.{pdf,png}.
"""
import os
import sys
from pathlib import Path

import pymupdf as fz

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig3_print as v1   # noqa: E402  (parser, glyph groups, 3-C fix)

ROOT = v1.ROOT
SRC = v1.SRC
OUT = Path(os.environ.get("PAPER_OUT_DIR") or ROOT / "runs/2026-11-26_figure_fonts/fig3")
K = v1.K                    # source -> print scale (169 source pt = 170 mm)
PT = 1 / K
SUB = 5.5                   # sub/superscript size (pt), the floor
FS_LETTER, FS_TITLE, FS_TICK = 10.0, 8.0, 7.0

# bands of the source page (y0, y1) and the extra space added above each (source units)
BANDS = [(-1.0, 58.0, 2.2), (58.0, 100.0, 1.0), (100.0, 147.0, 1.6), (147.0, 166.0, 1.4)]
# 3-G: the first band started at y = -1, outside the source page; show_pdf_page clips that to 0 and keeps the aspect,
# so in 3-E/3-F the A/B graphics sat 0.5 source pt higher than the text placement assumed (the text was 0.5 pt low).
# 3-G keeps the graphics where they were (where David edited them) and places the text for them: band from 0, gap 1.7.
BANDS_G = [(0.0, 58.0, 1.7), (58.0, 100.0, 1.5)] + BANDS[2:]   # bands C and D stay where they were in 3-F
BOTTOM = 0.6

TICK_TEXT = [
    ['200', '100', '1'], ['1', '100', '200'], ['2.00', '1.75', '1.50', '1.25', '1.00', '0.75', '0.50', '0.25', '0.00'],
    ['0', '25', '50', '75', '100', '125', '150', '175'], ['2', '1'],
    ['200', '100', '1'], ['1', '100', '200'], ['20', '10', '0'],
    ['200', '100', '1'], ['1', '100', '200'], ['25000', '20000', '15000', '10000', '5000', '0'],
    ['200', '100', '1'], ['1', '100', '200'], ['20', '10', '0'],
    ['200', '100', '1'], ['1', '100', '200'], ['1000', '800', '600', '400', '200', '0'],
    ['200', '100', '1'], ['1', '100', '200'], ['20', '10', '0'],
    ['200', '100', '1'], ['1', '100', '200'], ['100', '75', '50', '25', '0'],
    ['200', '100', '1'], ['1', '100', '200'], ['20', '10', '0'],
    ['200', '100', '1'], ['1', '100', '200'], ['100', '75', '50', '25', '0'],
    ['1.0', '0.0'],
]
assert len(TICK_TEXT) == len(v1.TICKS)
R2_VALUES = [("0.96", "0.95"), ("0.19", "0.19"), ("0.48", "0.98"), ("0.47", "0.98")]   # in v1.R2 order
CIRCLE_SCALE = 0.72
A_CBAR_TICKS = 4            # index in v1.TICKS of the A colour-bar tick labels ('2', '1')
A_CBAR = fz.Rect(80.484, 31.057, 81.496, 51.241)   # the A colour bar (image x16) in source coordinates
RING_DPI = 300              # 3-G ring rasters (Lanczos)


def downsample(doc, p, dpi=300, above=450, lanczos=False):
    """--raster (3-F): re-sample every raster image whose printed resolution exceeds `above` dpi to `dpi` (alpha
    mask merged in). These are the ring-network renderings (up to 3374 px for ~17 mm), 17.7 of the 18.8 MB.
    The heatmap and viewpoint-bar images (< 1 Mpx) are not touched, so their data stay unchanged."""
    done = []
    for info in doc.get_page_images(0, full=True):
        xref, smask, w, h = info[0], info[1], info[2], info[3]
        rects = p.get_image_rects(xref)
        if not rects:
            continue
        r = max(rects, key=lambda r: r.width)
        inch, inch_h = r.width * K / 72, r.height * K / 72
        if (w / inch <= above and h / inch_h <= above) or w * h < 1e6:   # small data images (bars, heatmaps) untouched
            continue
        pix = fz.Pixmap(doc, xref)
        if smask:
            pix = fz.Pixmap(pix, fz.Pixmap(doc, smask))
        nw, nh = min(w, int(round(inch * dpi))), min(h, int(round(inch_h * dpi)))
        if lanczos:   # 3-G: Pillow Lanczos on premultiplied RGBA (cleaner than MuPDF's scaler)
            from PIL import Image
            if pix.colorspace.n != 3:   # the Proximity / Dense rings are DeviceGray
                pix = fz.Pixmap(fz.csRGB, pix)
            # MuPDF pixmap samples are premultiplied: resample them as such ('RGBa') and hand them back as such
            mode = "RGBa" if pix.alpha else "RGB"
            im = Image.frombytes(mode, (pix.w, pix.h), pix.samples).resize((nw, nh), Image.LANCZOS)
            small = fz.Pixmap(fz.csRGB, nw, nh, im.tobytes(), pix.alpha)
        else:
            small = fz.Pixmap(pix, nw, nh, None)
        p.replace_image(xref, pixmap=small)
        done.append((xref, f"{w}x{h}->{nw}x{nh} px"))
    print("down-sampled:", done)


def strip_source(raster=False, ring_dpi=300, lanczos=False, cbarfix=False):
    """Graphics-only source page + the positions of every outlined label (source coordinates)."""
    doc = fz.open(SRC); p = doc[0]
    spans = [s for b in p.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"] if s["text"].strip()]
    (xc,) = p.get_contents()
    c = doc.xref_stream(xc)
    assert c.count(v1.OLD_PLACE) == 1
    c = c.replace(v1.OLD_PLACE, v1.NEW_PLACE)
    # the dashed i-k and i-j lines in A were black at 59 % opacity (read as grey): drawn opaque black
    DASH = b"0 0 0 RG /a5 gs\n0.653352 w"
    assert c.count(DASH) == 2
    c = c.replace(DASH, b"0 0 0 RG /a0 gs\n0.653352 w")
    if cbarfix:   # 3-I: the detached tick mark left of the A colour bar's '1' (read as a minus) is removed
        TICK1 = b"85.66 46.923 m 84.809 46.923 l S"
        assert c.count(TICK1) == 1
        c = c.replace(TICK1, b"")
    recs = v1.parse(c)
    glyphs = [r for r in recs if r['op'] in ('f', 'f*') and r['fill'] == (0.0, 0.0, 0.0)
              and r['bbox'].width < 6 and r['bbox'].height < 6]
    centre = lambda r: (r['bbox'].tl + r['bbox'].br) / 2
    claimed = set()

    def take(rect):
        sel = [g for g in glyphs if fz.Rect(rect).contains(centre(g)) and id(g) not in claimed]
        claimed.update(id(g) for g in sel)
        return sel
    math = {}
    for name, (rect, _, _) in v1.MATH.items():
        sel = take(rect)
        assert sel, name
        math[name] = v1.union(sel)
    r2 = []
    for rect, xo in v1.R2:
        sel = take(rect)
        mid = (v1.union(sel).y0 + v1.union(sel).y1) / 2
        lines = [[g for g in sel if centre(g).y < mid], [g for g in sel if centre(g).y >= mid]]
        base = [max(lines[i], key=lambda g: g['bbox'].x1)['bbox'].y1 for i in (0, 1)]   # bottom of the last digit
        r2.append((v1.union(sel), base, xo))
    ticks = []
    for (rect, side, rot), texts in zip(v1.TICKS, TICK_TEXT):
        sel = take(rect)
        groups = v1.clusters(sel, 0.25, 0.6) if rot else v1.clusters(sel)
        Rs = sorted((v1.union(g) for g in groups), key=lambda R: R.x0 if side == 't' else R.y0)
        assert len(Rs) == len(texts), (rect, len(Rs), texts)
        ticks.append((side, rot, Rs, texts))
    left = [g for g in glyphs if id(g) not in claimed]
    assert not left, [tuple(g['bbox']) for g in left]
    # delete every outlined glyph and the four R^2 boxes; shrink the white circles; grey lines -> black
    cut = {g['start']: (g['end'], b"") for g in glyphs}
    for _, _, xo in r2:
        box = next(r for r in recs if r['op'] == 'Do' and r['name'] == xo)
        cut[box['start']] = (box['end'], b"")
    circles = []
    for r in recs:
        if r['op'] == 'B' and r['fill'] == (1.0, 1.0, 1.0) and 6.5 < r['bbox'].width < 8.5:
            b = r['bbox']
            circles.append(((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2))
            m = v1.user_cm(r['ctm'], CIRCLE_SCALE, (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2)
            cut[r['start']] = (r['end'], b"q %.6f %.6f %.6f %.6f %.6f %.6f cm " % m + c[r['start']:r['end']] + b" Q")
    out, pos = [], 0
    for st in sorted(cut):
        en, rep = cut[st]
        out += [c[pos:st], rep]
        pos = en
    out.append(c[pos:])
    doc.update_stream(xc, b"".join(out))
    for name in ("x52", "x53"):
        xr = next(x[0] for x in p.get_xobjects() if x[1] == name)
        s = doc.xref_stream(xr)
        assert s.count(b"0.690196 0.690196 0.690196 RG") == 1
        doc.update_stream(xr, s.replace(b"0.690196 0.690196 0.690196 RG", b"0 0 0 RG"))
    for s in spans:
        p.add_redact_annot(fz.Rect(s["bbox"]))
    p.apply_redactions(images=fz.PDF_REDACT_IMAGE_NONE, graphics=fz.PDF_REDACT_LINE_ART_NONE)
    if raster:
        downsample(doc, p, dpi=ring_dpi, lanczos=lanczos)
    return doc, spans, math, r2, ticks, circles


def build(raster=False, david=False, nobold=False, cbarfix=False):
    """david (3-G, round 4): David's Inkscape edit of 3-F (26 Nov) = the D_ik / D_ij labels centred in their white
    circles; implemented as a rule for all six circle labels (see below). Ring images: Lanczos, RING_DPI."""
    OUT.mkdir(parents=True, exist_ok=True)
    src, spans, math, r2, ticks, circles = strip_source(raster, RING_DPI if david else 300, lanczos=david, cbarfix=cbarfix)
    stem = "fig3_i" if cbarfix else "fig3_h" if nobold else "fig3_g" if david else "fig3_f" if raster else "fig3_e"
    # band offsets
    offs, acc = [], 0.0
    for y0, y1, gap in (BANDS_G if david else BANDS):
        acc += gap
        offs.append((y0, y1, acc))
    H = 166.0 + acc + BOTTOM
    doc = fz.open(); p = doc.new_page(width=169.0, height=H)
    for y0, y1, dy in offs:
        p.show_pdf_page(fz.Rect(0, y0 + dy, 169.0, y1 + dy), src, 0, clip=fz.Rect(0, y0, 169.0, y1))

    def Y(y):
        for y0, y1, dy in offs:
            if y < y1:
                return y + dy
        return y + offs[-1][2]

    reg, bold = (v1.FONTS / "Arial.ttf").read_bytes(), (v1.FONTS / "arialbd.ttf").read_bytes()
    p.insert_font(fontname="arial", fontbuffer=reg); p.insert_font(fontname="arialbd", fontbuffer=bold)
    F = {"n": fz.Font(fontbuffer=reg), "b": fz.Font(fontbuffer=bold)}
    sizes = []

    def width(parts, pt):
        w = 0.0
        for t, st in parts:
            if st == 'supsub':
                w += F['n'].text_length(t, SUB * PT)
            else:
                w += F['b' if st in ('b', 'hb') else 'n'].text_length(t, (SUB if st in ('sub', 'sup') else pt) * PT)
        return w

    def put(parts, x, y, pt, align="c", rot=False, mapped=False):
        """Parts: [(text, style)], style n / b (bold) / sub / sup / supsub (stacked sup+sub). (x, y) = baseline anchor in
        source coordinates (y mapped to the banded page unless mapped=True). rot: text reads bottom to top, x/y anchor
        is then the baseline point and align runs along y."""
        if isinstance(parts, str):
            parts = [(parts, 'n')]
        w = width(parts, pt)
        yb = y if mapped else Y(y)
        a = {"c": -w / 2, "l": 0.0, "r": -w}[align]
        pos = a
        for t, st in parts:
            fs = (SUB if st in ('sub', 'sup', 'supsub') else pt) * PT
            font = "arialbd" if st in ('b', 'hb') else "arial"
            shifts = {'sub': [0.22 * pt * PT], 'sup': [-0.38 * pt * PT], 'supsub': [-0.38 * pt * PT, 0.22 * pt * PT]}.get(st, [0.0])
            for sh in shifts:
                if rot:
                    p.insert_text((x + sh, yb - pos), t, fontname=font, fontsize=fs, rotate=90, color=(0, 0, 0))
                else:
                    p.insert_text((x + pos, yb + sh), t, fontname=font, fontsize=fs, color=(0, 0, 0))
            sizes.append((t, round(fs * K, 2)))
            pos += F['b' if st in ('b', 'hb') else 'n'].text_length(t, fs)
        return w

    cap = lambda pt: 0.716 * pt * PT
    T = {}
    for s in spans:
        T.setdefault(s["text"].strip(), []).append(s)
    cx = lambda s: (s["bbox"][0] + s["bbox"][2]) / 2
    Rc = lambda R: ((R.x0 + R.x1) / 2, (R.y0 + R.y1) / 2)

    # ---- tick labels (7 pt), anchored on the side facing the axis
    tick_right = {}
    for i, (side, rot, Rs, texts) in enumerate(ticks):
        if cbarfix and i == A_CBAR_TICKS:
            continue                                  # re-set below as a discrete colour-bar legend
        for R, t in zip(Rs, texts):
            x, y = Rc(R)
            if rot:                                   # A viewpoint bars: upright, right-aligned left of the bar
                put(t, R.x1 + 0.35, y + cap(FS_TICK) / 2, FS_TICK, "r")
            elif side == 'r':
                put(t, R.x1, y + cap(FS_TICK) / 2, FS_TICK, "r")
            elif side == 'l':
                put(t, R.x0, y + cap(FS_TICK) / 2, FS_TICK, "l")
            else:
                put(t, x, R.y0 + cap(FS_TICK), FS_TICK, "c")
        if side == 'l':
            tick_right[i] = (max(R.x0 + F['n'].text_length(t, FS_TICK * PT) for R, t in zip(Rs, texts)),
                             (Rs[0].y0 + Rs[-1].y1) / 2)

    # ---- titles, headers, letters
    title_base = Y(2.2)                       # A and B titles and letters share this baseline
    put("Noisy ring network", cx(T["Noisy ring network"][0]), title_base, FS_TITLE, mapped=True)
    s = T["Ground-truth distance"][0]
    put([("Ground-truth distance D", 'n'), ("E", 'sub')], (s["bbox"][0] + math['B_title_DE'].x1) / 2, title_base,
        FS_TITLE, mapped=True)
    put([("A", 'b')], 0.5, title_base, FS_LETTER, "l", mapped=True)
    put([("B", 'b')], 96.9, title_base, FS_LETTER, "l", mapped=True)
    for old, new in (("Proximity", "Proximity"), ("Dense", "Dense"), ("Prox + noise", "Proximity + noise"),
                     ("Dense + noise", "Dense + noise")):
        s = next(s for s in T[old] if s["size"] > 4)
        put([(new, 'n' if nobold else 'b')], cx(s), s["origin"][1] - 0.2, FS_TITLE)
        if old == "Proximity":
            put([("C", 'b')], 0.5, s["origin"][1] - 0.2, FS_LETTER, "l")
        s2 = next(s for s in T[old] if s["size"] < 4)
        put(new, cx(s2), 164.4, FS_TICK)                         # bar categories in D
    for s in T["Viewpoint dissimilarity"]:
        put("Viewpoint dissimilarity", cx(s), s["origin"][1], FS_TITLE)
    s = T["Agreement with Ground-truth"][0]
    put("Agreement with Ground-truth", cx(s), s["origin"][1], FS_TITLE)
    put([("D", 'b')], 0.5, s["origin"][1], FS_LETTER, "l")
    for sp in T["Node index"]:
        top = min(v1.XTICK_TOP, key=lambda kv: abs(kv[0] - cx(sp)) + abs(sp["bbox"][1] - kv[1]) + 100 * (kv[1] > sp["bbox"][1]))[1]
        put("Node index", cx(sp), Y(top) + cap(FS_TICK) + 0.7 + cap(FS_TITLE), FS_TITLE, mapped=True)

    # ---- panel A notes and math
    lead = 1.2 * FS_TICK * PT
    sim = sorted(T["Similar"], key=lambda s: s["origin"][1])
    vp, pos_ = T["viewpoints"][0], T["positions"][0]
    put("Similar", sim[0]["bbox"][0], vp["origin"][1] - lead, FS_TICK, "l")
    put("viewpoints", vp["bbox"][0], vp["origin"][1], FS_TICK, "l")
    put("Similar", sim[1]["bbox"][0], sim[1]["origin"][1], FS_TICK, "l")
    put("positions", pos_["bbox"][0], sim[1]["origin"][1] + lead, FS_TICK, "l")
    for t in ("false edge", "true edge"):
        s = T[t][0]
        put(t, s["bbox"][2], s["origin"][1] - 0.45, FS_TICK, "r")
    xr = math['A_eq1'].x1
    put([("viewpoint ", 'n'), ("r", 'b'), ("i", 'sub')], xr, T["viewpoint"][0]["origin"][1] - 0.4, FS_TICK, "r")
    put([("r", 'b'), ("i", 'sub'), (" = D", 'n'), ("sp", 'sub'), ("(i, :)", 'n')], xr,
        Rc(math['A_eq1'])[1] + cap(FS_TICK) / 2 + 0.1, FS_TICK, "r")
    put([("K", 'n'), ("ij", 'sub'), (" = ||", 'n'), ("r", 'b'), ("i", 'sub'), (" − ", 'n'), ("r", 'b'), ("j", 'sub'),
         ("||", 'n'), ("2", 'supsub')], xr, Rc(math['A_eq2'])[1] + cap(FS_TICK) / 2 + 0.3, FS_TICK, "r")
    if cbarfix:
        # 3-I: discrete legend of the A colour bar (D_sp of the viewpoint rows: black = 1 hop, yellow = 2 hops):
        # '1' / '2' just right of the bar, centred on their colour segments, no ticks; title block next to them
        bar = A_CBAR
        col = src[0].get_pixmap(dpi=2400, clip=fz.Rect((bar.x0 + bar.x1) / 2 - 0.05, bar.y0, (bar.x0 + bar.x1) / 2 + 0.05, bar.y1),
                                alpha=False)
        rows = [sum(col.pixel(col.width // 2, j)) for j in range(col.height)]
        j0 = next(j for j in range(col.height) if rows[j] > 600)                  # first yellow row (below the frame)
        split = bar.y0 + next(j for j in range(j0, col.height) if rows[j] < 150) / col.height * bar.height   # yellow -> black
        xl = bar.x1 + 0.8
        put("2", xl, (bar.y0 + split) / 2 + cap(FS_TICK) / 2, FS_TICK, "l")
        put("1", xl, (split + bar.y1) / 2 + cap(FS_TICK) / 2, FS_TICK, "l")
        xt = xl + F['n'].text_length("2", FS_TICK * PT) + 1.4
        b1 = (bar.y0 + bar.y1) / 2 + 0.5 - 0.3
        put([("D", 'n'), ("sp", 'sub')], xt, b1, FS_TITLE, "l")
        put("(hop distance)", xt, b1 + 1.25 * FS_TICK * PT + 0.3, FS_TICK, "l")
    else:
        x, y = Rc(math['A_Dsp'])
        put([("D", 'n'), ("sp", 'sub')], x, y + cap(FS_TICK) / 2, FS_TICK)
        s = T["(hop distance)"][0]
        put("(hop distance)", cx(s), s["origin"][1] + 0.3, FS_TICK)
    for n in ('A_Dik', 'A_Dij', 'B_Dik', 'B_Dij', 'C_Kik', 'C_Kij'):
        x, y = Rc(math[n])
        if david:   # centred on the circle: advance width horizontally, cap top..subscript baseline vertically
            x, y = min(circles, key=lambda c: (c[0] - x) ** 2 + (c[1] - y) ** 2)
            put([(n[2], 'n'), (n[3:].lower(), 'sub')], x, y + (0.716 - 0.22) / 2 * FS_TICK * PT, FS_TICK)
        else:
            put([(n[2], 'n'), (n[3:].lower(), 'sub')], x - 0.25, y + cap(FS_TICK) / 2 - 0.2, FS_TICK)
    for n in ('node_i', 'node_j', 'node_k'):
        R = math[n]
        put(n[-1], (R.x0 + R.x1) / 2, R.y1 - (0.9 if n == 'node_j' else 0.0), FS_TITLE)

    # ---- colour-bar labels (7 pt), right of the widest tick label
    cbar_of = {'K_prox': 10, 'K_proxn': 16, 'K_dense': 22, 'K_densen': 28,
               'Dsp_prox': 7, 'Dsp_proxn': 13, 'Dsp_dense': 19, 'Dsp_densen': 25}
    for n, i in cbar_of.items():
        xr_, ymid = tick_right[i]
        if n.startswith('K'):
            put([("K", 'n')], xr_ + 1.0, ymid + cap(FS_TICK) / 2, FS_TICK, "l")
        else:   # rotated like a colour-bar label (upright next to the middle tick it read as '10 Dsp')
            put([("D", 'n'), ("sp", 'sub')], xr_ + 1.0 + cap(FS_TICK), Y(ymid), FS_TICK, "c", rot=True, mapped=True)
    R = math['B_cbar_DE']
    put([("D", 'n'), ("E", 'sub')], max(tick_right[2][0] + 0.8, R.x0) + cap(FS_TICK), Y(Rc(R)[1]), FS_TICK, "c", rot=True, mapped=True)

    # ---- panel D
    R = math['D_ylabel']
    put([("R", 'n'), ("2", 'sup'), (" vs D", 'n'), ("E", 'sub')], R.x1 - 0.2, Y(Rc(R)[1]), FS_TITLE, "c", rot=True, mapped=True)
    for n, parts in (('D_leg_Dsp', [("D", 'n'), ("sp", 'sub')]), ('D_leg_K', [("K", 'n')])):
        R = math[n]
        put(parts, R.x0, Rc(R)[1] + cap(FS_TICK) / 2, FS_TICK, "l")

    # ---- R^2 notes with their white boxes
    for (R, base, xo), (v_sp, v_k) in zip(r2, R2_VALUES):
        l1 = [("R", 'n'), ("2", 'sup'), ("(D", 'n'), ("sp", 'sub'), (", D", 'n'), ("E", 'sub'), (") = " + v_sp, 'n')]
        l2 = [("R", 'n'), ("2", 'sup'), ("(K, D", 'n'), ("E", 'sub'), (") = " + v_k, 'n')]
        w = max(width(l1, FS_TICK), width(l2, FS_TICK))
        x0 = R.x0
        b0, b1 = base[0] - 0.15, base[1] + 0.25
        box = fz.Rect(x0 - 0.35, Y(b0) - cap(FS_TICK) - 1.0, x0 + w + 0.35, Y(b1) + 0.95)
        p.draw_rect(box, color=None, fill=(1, 1, 1), fill_opacity=0.75, radius=0.08)
        put(l1, x0, b0, FS_TICK, "l")
        put(l2, x0, b1, FS_TICK, "l")

    # ---- scale to 170 mm
    W = 170 / 25.4 * 72
    out = fz.open(); q = out.new_page(width=W, height=H * K)
    q.show_pdf_page(q.rect, doc, 0)
    out.save(OUT / f"{stem}.pdf", garbage=4, deflate=True) if raster else out.save(OUT / "fig3_e.pdf", garbage=3, deflate=True)
    q.get_pixmap(dpi=300).save(OUT / f"{stem}.png")
    print("wrote", OUT / f"{stem}.pdf", f"170.0 x {H * K / 72 * 25.4:.1f} mm; text sizes used:",
          sorted(set(z for _, z in sizes)))


if __name__ == "__main__":
    cf = "--cbarfix" in sys.argv
    nb = "--nobold" in sys.argv or cf
    build(raster="--raster" in sys.argv or "--david" in sys.argv or nb, david="--david" in sys.argv or nb, nobold=nb,
          cbarfix=cf)
