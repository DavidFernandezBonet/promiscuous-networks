"""Paper Fig 3, version 3-D (26 Nov): 3-C rebuilt at print size (170 mm wide, scale 1.0) with the font standard
of knowledge/figure_standard.md.

Starts from the same input as 3-C (David's May vector PDF) with 3-C's two fixes (Dense + noise D_sp image placed on
its frame; "Proximity + noise"). The layout and every graphic are kept; only the text changes size:
  * real text (ArialMT spans) is redacted (graphics and images kept) and re-set in Arial (msttcorefonts Arial.ttf /
    arialbd.ttf) at the standard size: panel letters 9 pt bold, titles / axis labels / condition headers 7 pt
    (headers bold), notes, legend and bar-category labels 6 pt.
  * text drawn as outlines (matplotlib mathtext and tick numbers: black glyph fills in the content stream) is resized
    in place: each glyph's fill is wrapped in 'q <cm> ... Q', scaling it about the label's anchor (the side that faces
    the axis for tick labels, the centre or the aligned edge for math labels). Tick numbers -> 6 pt (digit height
    0.716 em). Math -> main letter about 7 pt, never less than needed to keep sub/superscripts >= 5 pt.
  * the white circles behind D_ik / D_ij / K_ik / K_ij and the white boxes behind the R^2 notes follow their text.
The heatmap images are untouched (same data and placement as 3-C).

Input : paper/artwork/Fig_3_viewpoint_ring.pdf
Output: runs/2026-11-26_figure_fonts/fig3/fig3_d.{pdf,png} (170 mm wide, 300 dpi PNG)
  nice -n 19 .venv/bin/python paper/figures/fig3_print.py
"""
import os
import re
from pathlib import Path

import pymupdf as fz

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "paper/artwork/Fig_3_viewpoint_ring.pdf"
OUT = Path(os.environ.get("PAPER_OUT_DIR") or ROOT / "runs/2026-11-26_figure_fonts/fig3")
FONTS = Path(os.environ.get("PROMISCUITY_ARIAL_DIR", "/usr/share/fonts/truetype/msttcorefonts"))  # Arial (msttcorefonts); override with PROMISCUITY_ARIAL_DIR

H_SRC = 166.0                           # source page height (pt)
K = 170 / 25.4 * 72 / 169.0             # source -> print scale (2.851)
PT = 1 / K                              # 1 printed pt in source units
TICK_CAP = 6.0 * PT * 0.716             # digit height of a 6 pt tick label (source units)

# 3-C fix 1: Dense + noise D_sp image placed on its frame (see fig3_fixes.py)
OLD_PLACE = (b"102.059 125.629 11.992 11.883 re W n\nq\n11.991797 0 0 11.882948 102.058809 125.628527 cm\n/a0 gs /x40 Do")
NEW_PLACE = (b"101.996 124.856 12.008 13.453 re W n\nq\n12.008 0 0 13.453 101.996 124.856 cm\n/a0 gs /x40 Do")

# ------------------------------------------------------------------ content-stream parsing
TOK = re.compile(rb'/[^\s/\[\]()<>{}]+|\[|\]|\((?:\\.|[^\\)])*\)|<<|>>|<[0-9A-Fa-f\s]*>|[^\s\[\]()/<>]+')
NUM = re.compile(rb'^[-+]?(\d+\.?\d*|\.\d+)$')


def mul(a, b):
    return (a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3],
            a[4] * b[0] + a[5] * b[2] + b[4], a[4] * b[1] + a[5] * b[3] + b[5])


def inv(m):
    a, b, c, d, e, f = m
    det = a * d - b * c
    ia, ib, ic, id_ = d / det, -b / det, -c / det, a / det
    return (ia, ib, ic, id_, -(e * ia + f * ic), -(e * ib + f * id_))


def parse(c):
    """Paint operations of the page content stream: byte span, op, bbox (fitz coords), fill colour, CTM."""
    ctm, stack, fill, fstack = (1, 0, 0, 1, 0, 0), [], (0, 0, 0), []
    args, astart, pstart, pts, recs = [], 0, None, [], []
    for m in TOK.finditer(c):
        t = m.group()
        if NUM.match(t) or t[:1] in b'/([<]':
            if not args:
                astart = m.start()
            args.append(t)
            continue
        if t == b'q':
            stack.append(ctm); fstack.append(fill)
        elif t == b'Q':
            ctm, fill = stack.pop(), fstack.pop()
        elif t == b'cm':
            ctm = mul(tuple(float(x) for x in args[-6:]), ctm)
        elif t == b'rg':
            fill = tuple(float(x) for x in args[-3:])
        elif t == b'Do':
            # form XObject: record with the bbox of its own content (filled in by the caller)
            recs.append(dict(start=astart, end=m.end(), op='Do', name=args[-1][1:].decode(), ctm=ctm, fill=fill))
        elif t in (b'm', b'l', b'c', b're', b'v', b'y', b'h'):
            if pstart is None:
                pstart = astart if args else m.start()
            v = [float(x) for x in args]
            if t == b're':
                x, y, w, h = v
                v = [x, y, x + w, y + h]
            for i in range(0, len(v) - 1, 2):
                x, y = v[i], v[i + 1]
                pts.append((ctm[0] * x + ctm[2] * y + ctm[4], ctm[1] * x + ctm[3] * y + ctm[5]))
        elif t in (b'f', b'f*', b'S', b's', b'B', b'B*', b'n', b'b', b'b*', b'F'):
            if pstart is not None and pts:
                xs, ys = [p[0] for p in pts], [H_SRC - p[1] for p in pts]
                recs.append(dict(start=pstart, end=m.end(), op=t.decode(), bbox=fz.Rect(min(xs), min(ys), max(xs), max(ys)),
                                 fill=fill, ctm=ctm))
            pstart, pts = None, []
        args = []
    return recs


def user_cm(ctm, s, ax, ay, tx=0.0, ty=0.0, rot=False):
    """'cm' matrix (in the user space of `ctm`) that scales by s about fitz point (ax, ay) (and, if rot, turns it 90 deg
    anticlockwise as seen on the page), then shifts by (tx, ty)."""
    ay_pdf = H_SRC - ay
    a, b, c, d = (0, s, -s, 0) if rot else (s, 0, 0, s)
    g = (a, b, c, d, ax + tx - (a * ax + c * ay_pdf), ay_pdf - ty - (b * ax + d * ay_pdf))
    return mul(mul(ctm, g), inv(ctm))


def clusters(recs, gx=0.6, gy=0.25):
    n = len(recs); par = list(range(n))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(n):
        a = recs[i]['bbox'] + (-gx, -gy, gx, gy)
        for j in range(i + 1, n):
            if a.intersects(recs[j]['bbox']):
                par[f(i)] = f(j)
    out = {}
    for i in range(n):
        out.setdefault(f(i), []).append(recs[i])
    return list(out.values())


def union(rs):
    R = fz.Rect(rs[0]['bbox'])
    for r in rs[1:]:
        R |= r['bbox']
    return R


# ------------------------------------------------------------------ what to resize (source coordinates)
# tick-label sets: (rect containing the glyph centres, side facing the axis, rotated?)
TICKS = [
    ((104, 0, 109.1, 51.9), 'r', 0), ((108, 51.9, 158, 54.5), 't', 0), ((159.5, 0, 165.5, 53), 'l', 0),        # B
    ((65, 19, 67, 49.5), 'r', 1), ((86.5, 35, 88.2, 47.5), 'l', 0),                                               # A bars
    ((9, 77, 14.2, 94), 'r', 0), ((14.5, 93.5, 31.5, 96.2), 't', 0), ((32, 77.5, 35.8, 94), 'l', 0),            # Proximity
    ((38.5, 63, 43.5, 95), 'r', 0), ((43.5, 94.5, 75.5, 97.2), 't', 0), ((76.5, 68, 84, 95), 'l', 0),
    ((93.5, 77, 98.5, 94), 'r', 0), ((98.8, 93.5, 114.5, 96.2), 't', 0), ((114.5, 77.5, 117.7, 94), 'l', 0),    # Prox + noise
    ((121, 64, 126, 96), 'r', 0), ((126, 95.5, 158, 98), 't', 0), ((159.8, 70, 167, 95), 'l', 0),
    ((9, 122, 14.2, 140), 'r', 0), ((14.5, 139.3, 31.5, 142), 't', 0), ((32.5, 122, 35.8, 140), 'l', 0),         # Dense
    ((38.5, 109, 43.5, 141), 'r', 0), ((43.5, 140.3, 75.5, 142.6), 't', 0), ((76.5, 116, 80.5, 140), 'l', 0),
    ((96.5, 122, 101, 140), 'r', 0), ((101.3, 139.4, 117, 142), 't', 0), ((117.5, 122, 120, 140), 'l', 0),     # Dense + noise
    ((121.5, 110, 126, 143), 'r', 0), ((126.5, 141, 158, 143.2), 't', 0), ((159.8, 116, 163.9, 141.5), 'l', 0),
    ((5, 148, 9.2, 163), 'r', 0),                                                                                # D
]
# math labels: name -> (rect, scale, anchor); anchor 'c' centre, 'l'/'r' left/right edge at mid-height,
# or 'lc' etc. Scales: main letter ~7 pt, raised where a sub/superscript would fall below 5 pt (see docstring).
MATH = {
    'B_title_DE': ((146, -1, 152, 3.5), 0.79, 'title'),
    'B_cbar_DE': ((165.5, 26, 169, 30.5), 1.08, 'l'),
    'A_Dik': ((42, 12, 49, 16.5), 0.725, 'c'), 'A_Dij': ((17, 31, 23.5, 36), 0.725, 'c'),
    'B_Dik': ((116.5, 17.5, 123, 22), 0.725, 'c'), 'B_Dij': ((136, 17.5, 142, 22), 0.725, 'c'),
    'C_Kik': ((129.5, 116.5, 136, 121), 0.725, 'c'), 'C_Kij': ((143.5, 116.5, 149.5, 121), 0.725, 'c'),
    'A_view_ri': ((101, 16.5, 103.5, 19.2), 0.81, 'r'),
    'A_eq1': ((85, 19.8, 103.5, 23.6), 0.81, 'r'), 'A_eq2': ((79, 23.6, 103.5, 28), 0.81, 'r'),
    'A_Dsp': ((91.5, 37, 97, 41), 0.785, 'c'),
    'K_prox': ((84.5, 78.5, 88.5, 81.5), 0.735, 'l'), 'K_proxn': ((165.5, 77, 169.2, 80), 0.735, 'l'),
    'K_dense': ((81, 124, 85, 127.2), 0.735, 'l'), 'K_densen': ((164.5, 126.8, 168.5, 129.8), 0.735, 'l'),
    'Dsp_prox': ((33.9, 89, 38.5, 94.5), 0.86, 'l'), 'Dsp_proxn': ((115.9, 87, 121, 91), 0.86, 'l'),
    'Dsp_dense': ((33.5, 133.3, 38.3, 137), 0.86, 'l'), 'Dsp_densen': ((118, 134.3, 123, 137.8), 0.86, 'l'),
    'D_leg_Dsp': ((98, 151, 102.5, 154.2), 1.0, 'l'), 'D_leg_K': ((113.5, 151, 116.5, 153.3), 1.0, 'l'),
    'D_ylabel': ((1, 149.5, 4.2, 161), 1.02, 'c'),
    'node_i': ((6.5, 22, 9, 27), 0.725, 'c'), 'node_j': ((9, 35, 12.5, 41.5), 0.725, 'c'),
    'node_k': ((60, 13.5, 64, 19.5), 0.725, 'c'),
}
# R^2 notes: (rect of the two lines, white box xobject); scaled about the box's left edge.
R2 = [((44.9, 87.4, 66, 94.3), 'x25'), ((127.4, 88.2, 148, 94.6), 'x28'),
      ((44.9, 132.9, 66, 139.4), 'x9'), ((127.4, 133.6, 148, 140.0), 'x22')]
R2_SCALE = 1.07          # subscripts 'sp', 'E' 4.8 -> 5.1 pt
# (centre x, top y) of the x tick labels of the five heatmaps with a 'Node index' label (source units)
XTICK_TOP = [(133.3, 52.2), (59.3, 95.0), (141.9, 95.7), (59.3, 140.5), (141.9, 141.2)]
BAR_BASE = 164.0         # common baseline of the bar-category labels in D (source; was 165.3-165.6)
TITLE_GAP = 0.6          # space between 'Ground-truth distance' and D_E (source units)
CIRCLE_SCALE = 0.8       # white circles behind D_ik ... (they follow their labels, which shrink to 0.725)


def resize_outlines(doc, page, spans):
    (xc,) = page.get_contents()
    c = doc.xref_stream(xc)
    assert c.count(OLD_PLACE) == 1
    c = c.replace(OLD_PLACE, NEW_PLACE)
    recs = parse(c)
    glyphs = [r for r in recs if r['op'] in ('f', 'f*') and r['fill'] == (0.0, 0.0, 0.0)
              and r['bbox'].width < 6 and r['bbox'].height < 6]
    centre = lambda r: (r['bbox'].tl + r['bbox'].br) / 2
    wraps = {}                    # start -> (end, cm)
    claimed = set()
    info = {}

    def take(rect):
        sel = [g for g in glyphs if fz.Rect(rect).contains(centre(g)) and id(g) not in claimed]
        claimed.update(id(g) for g in sel)
        return sel

    def wrap(r, s, ax, ay, tx=0.0, ty=0.0, rot=False):
        wraps[r['start']] = (r['end'], user_cm(r['ctm'], s, ax, ay, tx, ty, rot))

    for name, (rect, s, anchor) in MATH.items():
        sel = take(rect)
        assert sel, name
        R = union(sel)
        if anchor == 'title':
            # 'Ground-truth distance' (re-set at 7 pt) + this D_E, centred as a whole on the old centre
            sp = next(t for t in spans if t["text"].strip() == "Ground-truth distance")
            tw = fz.Font(fontbuffer=(FONTS / "Arial.ttf").read_bytes()).text_length("Ground-truth distance", 7.0 * PT)
            x0 = (sp["bbox"][0] + R.x1) / 2 - (tw + TITLE_GAP + R.width * s) / 2
            for g in sel:
                wrap(g, s, R.x0, R.y1, x0 + tw + TITLE_GAP - R.x0, 0)
            info[name] = (R, s, sel, x0)
            continue
        ax = {'c': (R.x0 + R.x1) / 2, 'l': R.x0, 'r': R.x1}[anchor]
        for g in sel:
            wrap(g, s, ax, (R.y0 + R.y1) / 2)
        info[name] = (R, s, sel)
    for rect, xo in R2:
        sel = take(rect)
        R = union(sel)
        box = next(r for r in recs if r['op'] == 'Do' and r['name'] == xo)
        info['box_' + xo] = (R, R2_SCALE, sel)
        ax, ay = R.x0 - 0.15, (R.y0 + R.y1) / 2
        for g in sel:
            wrap(g, R2_SCALE, ax, ay)
        wrap(box, R2_SCALE, ax, ay)
    for rect, side, rot in TICKS:
        sel = take(rect)
        assert sel, rect
        groups = clusters(sel, 0.25, 0.6) if rot else clusters(sel)
        cap = max((union(g).width if rot else union(g).height) for g in groups)
        s = TICK_CAP / cap
        for g in groups:
            R = union(g)
            if rot:      # panel A bar ticks: set upright (they no longer fit stacked along the bar at 6 pt)
                cxr, cyr = (R.x0 + R.x1) / 2, (R.y0 + R.y1) / 2
                for r in g:
                    wrap(r, s, cxr, cyr, R.x1 + 0.35 - R.height * s / 2 - cxr, 0, rot=True)
                continue
            ax, ay = {'r': (R.x1, (R.y0 + R.y1) / 2), 'l': (R.x0, (R.y0 + R.y1) / 2),
                      't': ((R.x0 + R.x1) / 2, R.y0)}[side]
            for r in g:
                wrap(r, s, ax, ay)
    # white circles behind the D/K labels
    for r in recs:
        if r['op'] == 'B' and r['fill'] == (1.0, 1.0, 1.0) and 6.5 < r['bbox'].width < 8.5:
            b = r['bbox']
            wrap(r, CIRCLE_SCALE, (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2)
    left = [g for g in glyphs if id(g) not in claimed]
    # rebuild the stream
    out, pos = [], 0
    for st in sorted(wraps):
        en, m = wraps[st]
        out += [c[pos:st], b"q %.6f %.6f %.6f %.6f %.6f %.6f cm " % m, c[st:en], b" Q"]
        pos = en
    out.append(c[pos:])
    doc.update_stream(xc, b"".join(out))
    return info, left


# ------------------------------------------------------------------ text
SIZES = {'letter': 9.0, 'title': 7.0, 'header': 7.0, 'note': 6.0}


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    doc = fz.open(SRC); p = doc[0]
    spans = [s for b in p.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"] if s["text"].strip()]
    info, left = resize_outlines(doc, p, spans)
    print(f"outlined glyphs not resized: {len(left)}", [tuple(round(v, 1) for v in g['bbox']) for g in left])
    for s in spans:
        p.add_redact_annot(fz.Rect(s["bbox"]))
    p.apply_redactions(images=fz.PDF_REDACT_IMAGE_NONE, graphics=fz.PDF_REDACT_LINE_ART_NONE)
    reg, bold = (FONTS / "Arial.ttf").read_bytes(), (FONTS / "arialbd.ttf").read_bytes()
    p.insert_font(fontname="arial", fontbuffer=reg); p.insert_font(fontname="arialbd", fontbuffer=bold)
    F = {"arial": fz.Font(fontbuffer=reg), "arialbd": fz.Font(fontbuffer=bold)}

    def put(t, x, y, pt, font="arial", align="c"):
        fs = pt * PT
        w = F[font].text_length(t, fs)
        x0 = {"c": x - w / 2, "l": x, "r": x - w}[align]
        p.insert_text((x0, y), t, fontname=font, fontsize=fs, color=(0, 0, 0))
        return fz.Rect(x0, y - 0.72 * fs, x0 + w, y)

    T = {}
    for s in spans:
        T.setdefault(s["text"].strip(), []).append(s)
    cx = lambda s: (s["bbox"][0] + s["bbox"][2]) / 2
    # panel letters, 9 pt bold capitals, same corner
    for s in spans:
        if s["text"].strip() in "abcd" and len(s["text"].strip()) == 1:
            put(s["text"].strip().upper(), max(s["bbox"][0] + 0.2, 0.5) if s["bbox"][0] > 3 else 0.5, s["origin"][1] + 0.6, 9.0, "arialbd", "l")
    # condition headers, 7 pt bold, centred where they were
    for old, new in (("Proximity", "Proximity"), ("Dense", "Dense"), ("Prox + noise", "Proximity + noise"),
                     ("Dense + noise", "Dense + noise")):
        s = next(s for s in T[old] if s["size"] > 4)
        put(new, cx(s), s["origin"][1] - 0.2, 7.0, "arialbd")
    # bar categories in D (6 pt)
    for old, new in (("Proximity", "Proximity"), ("Dense", "Dense"), ("Prox + noise", "Proximity + noise"),
                     ("Dense + noise", "Dense + noise")):
        s = next(s for s in T[old] if s["size"] < 4)
        put(new, cx(s), BAR_BASE, 6.0)
    # titles and axis labels, 7 pt, centred
    # 'Node index' just under its (resized) tick labels: top of the tick labels + 6 pt digits + 0.7 (2 pt) + 7 pt cap height
    for sp in T["Node index"]:
        top = min(XTICK_TOP, key=lambda kv: abs(kv[0] - cx(sp)) + abs(sp["bbox"][1] - kv[1]) + 100 * (kv[1] > sp["bbox"][1]))[1]
        put("Node index", cx(sp), top + TICK_CAP + 0.7 + 7.0 * 0.716 * PT, 7.0)
    for t in ("Noisy ring network", "Viewpoint dissimilarity", "Agreement with Ground-truth"):
        for s in T[t]:
            put(t, cx(s), s["origin"][1], 7.0)
    # B title: 'Ground-truth distance' + outlined D_E (moved in resize_outlines)
    put("Ground-truth distance", info['B_title_DE'][3], T["Ground-truth distance"][0]["origin"][1], 7.0, align="l")
    # notes, 6 pt
    # two-line notes at 1.2 line spacing: 'Similar positions' keeps its first line, 'Similar viewpoints' its second
    lead = 1.2 * 6.0 * PT
    sim = sorted(T["Similar"], key=lambda s: s["origin"][1])          # [viewpoints note, positions note]
    vp, pos = T["viewpoints"][0], T["positions"][0]
    put("Similar", sim[0]["bbox"][0], vp["origin"][1] - lead, 6.0, align="l")
    put("viewpoints", vp["bbox"][0], vp["origin"][1], 6.0, align="l")
    put("Similar", sim[1]["bbox"][0], sim[1]["origin"][1], 6.0, align="l")
    put("positions", pos["bbox"][0], sim[1]["origin"][1] + lead, 6.0, align="l")
    s = T["(hop distance)"][0]
    put("(hop distance)", cx(s), s["origin"][1], 6.0)
    for t in ("false edge", "true edge"):
        s = T[t][0]
        put(t, s["bbox"][2], s["origin"][1], 6.0, align="r")
    # 'viewpoint r_i': text right-aligned against the resized r_i
    R, sc, sel = info['A_view_ri']
    s = T["viewpoint"][0]
    put("viewpoint", R.x1 - R.width * sc - 0.6, s["origin"][1], 7.0, align="r")
    return doc


def finish(doc):
    p = doc[0]
    W = 170 / 25.4 * 72
    out = fz.open(); q = out.new_page(width=W, height=p.rect.height * K)
    q.show_pdf_page(q.rect, doc, 0)
    out.save(OUT / "fig3_d.pdf", garbage=3, deflate=True)
    q.get_pixmap(dpi=300).save(OUT / "fig3_d.png")
    print("wrote", OUT / "fig3_d.pdf", f"{W / 72 * 25.4:.1f} x {p.rect.height * K / 72 * 25.4:.1f} mm")


if __name__ == "__main__":
    finish(build())
