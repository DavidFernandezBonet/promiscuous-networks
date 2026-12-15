"""Run one of the existing figure scripts (scripts/paper_figures/*.py) unchanged, with three additions:

1. Output redirect: style.OUT is set to --out before the script runs (the script itself is not edited).
2. Source data: just before each figure is saved, every plotted artist of every panel is written to
   <source-data>/<figure>_panel<X>.csv, in data coordinates, exactly as handed to matplotlib
   (lines, scatter offsets and colour values, bands/violins as polygons, bars, heatmap cells, text labels).
   Panels are assigned by the bold panel letters the script draws (nearest letter above-left of each axes).
3. Inputs: a Python audit hook records every file the script opens under the repo or external/;
   the list goes to <out>/inputs_<script>.txt (used to build paper/data/final_inputs.csv).

Usage (normally via paper/run_all.py):
  .venv/bin/python paper/figures/_harness.py <script name, e.g. fig2> --out DIR [--source-data DIR]
"""
import argparse
import csv
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts/paper_figures"

# Figure name -> panel overrides {axes index: panel}, used only where the automatic letter assignment is wrong.
OVERRIDES = {}


def _letters(fig):
    """Bold single-letter panel labels, in figure coordinates."""
    out = []
    inv = fig.transFigure.inverted()
    texts = list(fig.texts) + [t for ax in fig.axes for t in ax.texts]
    for t in texts:
        s = t.get_text().strip()
        if len(s) == 1 and s.isalpha() and s.isupper() and t.get_fontweight() in ("bold", 700) and t.get_fontsize() >= 8.5:
            x, y = inv.transform(t.get_transform().transform(t.get_position()))
            out.append((s, float(x), float(y)))
    return out


def _is_colorbar(ax):
    return getattr(ax, "_colorbar", None) is not None or ax.get_label() == "<colorbar>"


def _panel_of(fig, ax, letters):
    if not letters:
        return "main"
    p = ax.get_position()
    cand = [(l, x, y) for l, x, y in letters if x <= p.x0 + 0.02 and y >= p.y1 - 0.06]
    if not cand:
        cand = letters
        return min(cand, key=lambda c: (c[1] - p.x0) ** 2 + (c[2] - p.y1) ** 2)[0]
    # closest letter above (smallest vertical gap); ties -> the rightmost one
    return min(cand, key=lambda c: (round(c[2] - p.y1, 2), -c[1]))[0]


def _fmt(v):
    if v is None or v == "":
        return ""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f != f:
        return "nan"
    return f"{f:.7g}"


def _hex(c):
    from matplotlib.colors import to_hex
    try:
        return to_hex(c, keep_alpha=False)
    except Exception:
        return ""


def _artist_rows(ax, ai):
    """Yield dict rows for every data-bearing artist of one axes."""
    import numpy as np
    from matplotlib.collections import PathCollection, PolyCollection, LineCollection, QuadMesh
    from matplotlib.image import AxesImage
    from matplotlib.patches import Rectangle, Polygon, Circle, Ellipse, StepPatch
    from matplotlib.contour import ContourSet
    meta = dict(axes=ai, title=ax.get_title() or ax.get_title(loc="center"), xlabel=ax.get_xlabel(), ylabel=ax.get_ylabel())
    k = 0
    for ln in ax.get_lines():
        x, y = np.asarray(ln.get_xdata(), dtype=object), np.asarray(ln.get_ydata(), dtype=object)
        lab = ln.get_label()
        lab = "" if lab.startswith("_") else lab
        for i in range(min(len(x), len(y))):
            yield dict(meta, artist=k, kind="line", series=lab, color=_hex(ln.get_color()), i=i, x=x[i], y=y[i])
        k += 1
    for c in ax.collections:
        lab = c.get_label()
        lab = "" if lab.startswith("_") else lab
        if isinstance(c, ContourSet):
            levels = list(c.levels)
            for pi, path in enumerate(c.get_paths()):
                for i, (x, y) in enumerate(path.vertices):
                    yield dict(meta, artist=k, kind="contour", series=lab, part=pi, i=i, x=x, y=y,
                               value=levels[pi] if pi < len(levels) else "")
        elif isinstance(c, QuadMesh):
            arr = np.asarray(c.get_array()).reshape(-1)
            co = c.get_coordinates()
            cx = (co[:-1, :-1, 0] + co[1:, 1:, 0]) / 2
            cy = (co[:-1, :-1, 1] + co[1:, 1:, 1]) / 2
            cx, cy = cx.reshape(-1), cy.reshape(-1)
            for i in range(len(arr)):
                yield dict(meta, artist=k, kind="heatmap_cell", series=lab, i=i, x=cx[i], y=cy[i], value=arr[i])
        elif isinstance(c, PathCollection):
            off = c.get_offsets()
            arr = c.get_array()
            fc = c.get_facecolors()
            for i in range(len(off)):
                row = dict(meta, artist=k, kind="scatter", series=lab, i=i, x=off[i][0], y=off[i][1])
                if arr is not None and len(arr) == len(off):
                    row["value"] = arr[i]
                elif len(fc):
                    row["color"] = _hex(fc[i % len(fc)])
                yield row
        elif isinstance(c, LineCollection):
            for si, seg in enumerate(c.get_segments()):
                for i, (x, y) in enumerate(seg):
                    yield dict(meta, artist=k, kind="segment", series=lab, part=si, i=i, x=x, y=y)
        elif isinstance(c, PolyCollection):
            fc = c.get_facecolors()
            for pi, path in enumerate(c.get_paths()):
                for i, (x, y) in enumerate(path.vertices):
                    yield dict(meta, artist=k, kind="polygon", series=lab, color=_hex(fc[pi % len(fc)]) if len(fc) else "",
                               part=pi, i=i, x=x, y=y)
        else:
            off = c.get_offsets()
            for i in range(len(off)):
                yield dict(meta, artist=k, kind=type(c).__name__, series=lab, i=i, x=off[i][0], y=off[i][1])
        k += 1
    for im in ax.images:
        if not isinstance(im, AxesImage):
            continue
        a = np.asarray(im.get_array())
        if a.ndim != 2:   # RGB(A) picture: record only its shape
            yield dict(meta, artist=k, kind="rgb_image", text=f"shape {a.shape}")
            k += 1
            continue
        x0, x1, y0, y1 = im.get_extent()
        nr, nc = a.shape
        for r in range(nr):
            for cc in range(nc):
                x = x0 + (cc + 0.5) * (x1 - x0) / nc
                y = y0 + (r + 0.5) * (y1 - y0) / nr if im.origin == "lower" else y1 - (r + 0.5) * (y1 - y0) / nr
                yield dict(meta, artist=k, kind="image_cell", i=r * nc + cc, x=x, y=y, value=a[r, cc])
        k += 1
    for p in ax.patches:
        lab = p.get_label()
        lab = "" if lab.startswith("_") else lab
        if isinstance(p, StepPatch):
            d = p.get_data()
            vals, edges = d.values, d.edges
            for i in range(len(vals)):
                yield dict(meta, artist=k, kind="step_bin", series=lab, color=_hex(p.get_facecolor() if p.get_fill() else p.get_edgecolor()),
                           i=i, x=edges[i], width=edges[i + 1] - edges[i], y=vals[i])
        elif isinstance(p, Rectangle):
            yield dict(meta, artist=k, kind="rect", series=lab, color=_hex(p.get_facecolor()),
                       x=p.get_x(), y=p.get_y(), width=p.get_width(), height=p.get_height())
        elif isinstance(p, (Circle, Ellipse)):
            yield dict(meta, artist=k, kind="ellipse", series=lab, x=p.center[0], y=p.center[1],
                       width=p.width, height=p.height)
        elif isinstance(p, Polygon):
            for i, (x, y) in enumerate(p.get_xy()):
                yield dict(meta, artist=k, kind="polygon", series=lab, color=_hex(p.get_facecolor()), i=i, x=x, y=y)
        else:
            yield dict(meta, artist=k, kind=type(p).__name__, series=lab)
        k += 1
    for t in ax.texts:
        s = t.get_text()
        if not s.strip():
            continue
        x, y = t.get_position()
        coords = "data" if t.get_transform() == ax.transData else "axes/other"
        yield dict(meta, artist=k, kind="text", series=coords, x=x, y=y, text=s.replace("\n", " "))
        k += 1
    for tick_ax, nm in ((ax.xaxis, "xtick"), (ax.yaxis, "ytick")):
        labs = [t.get_text() for t in tick_ax.get_ticklabels()]
        if any(labs):
            for v, s in zip(tick_ax.get_ticklocs(), labs):
                if s:
                    yield dict(meta, artist=k, kind=nm, x=v if nm == "xtick" else "", y=v if nm == "ytick" else "", text=s)
            k += 1


COLS = ["panel", "axes", "title", "xlabel", "ylabel", "artist", "kind", "series", "color", "part", "i",
        "x", "y", "value", "width", "height", "text"]


def export_source_data(fig, name, outdir):
    """One CSV per panel: <outdir>/<name>_panel<X>.csv. Returns the list of written files."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    letters = _letters(fig)
    over = OVERRIDES.get(name, {})
    rows = {}
    axes = [ax for ax in fig.axes if not _is_colorbar(ax)]
    for ai, ax in enumerate(axes):
        panel = over.get(ai, _panel_of(fig, ax, letters))
        rows.setdefault(panel, []).extend(dict(r, panel=panel) for r in _artist_rows(ax, ai))
    written = []
    for panel, rr in sorted(rows.items()):
        if not rr:
            continue
        f = outdir / (f"{name}_panel{panel}.csv" if panel != "main" else f"{name}.csv")
        with open(f, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            for r in rr:
                w.writerow({c: _fmt(r.get(c, "")) if c in ("x", "y", "value", "width", "height") else
                            ("" if r.get(c) is None else str(r.get(c, "")).replace("\n", " ")) for c in COLS})
        written.append(f)
    with open(outdir / f"{name}_panels.txt", "w") as fh:   # axes -> panel map, for checking the assignment
        for ai, ax in enumerate(axes):
            p = ax.get_position()
            fh.write(f"axes {ai}: panel {over.get(ai, _panel_of(fig, ax, letters))}  box=({p.x0:.3f},{p.y0:.3f},{p.x1:.3f},{p.y1:.3f})"
                     f"  title={ax.get_title()!r} xlabel={ax.get_xlabel()!r} ylabel={ax.get_ylabel()!r}\n")
    return written


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("script", help="figure script in scripts/paper_figures without .py, e.g. fig2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--source-data", default=None, help="write per-panel CSVs here (default: <out>/source_data)")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    sd = Path(a.source_data).resolve() if a.source_data else out / "source_data"
    out.mkdir(parents=True, exist_ok=True)
    script = SCRIPTS / f"{a.script}.py"

    opened = set()
    roots = (str(ROOT), )

    def hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.fsdecode(args[0]) if not isinstance(args[0], str) else args[0]
            mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
            if any(m in (mode or "r") for m in "wax+"):
                return
            try:
                rp = os.path.realpath(p)
            except Exception:
                return
            if rp.startswith(roots) and not rp.endswith((".py", ".pyc", ".pth")) and "/.venv/" not in rp \
                    and not rp.startswith(str(out)) and os.path.isfile(rp):
                opened.add(rp)
    sys.addaudithook(hook)

    sys.path[:0] = [str(SCRIPTS), str(ROOT), str(ROOT / "scripts")]
    import matplotlib
    matplotlib.use("Agg")
    import style
    style.OUT = out
    _save = style.save

    def save(fig, name):
        export_source_data(fig, name, sd)
        _save(fig, name)
    style.save = save

    os.environ.setdefault("OMP_NUM_THREADS", "8")
    sys.argv = [str(script)]
    runpy.run_path(str(script), run_name="__main__")

    real_root = os.path.realpath(ROOT)
    with open(out / f"inputs_{a.script}.txt", "w") as fh:
        for p in sorted(opened):
            rel = os.path.relpath(p, real_root)
            fh.write(rel + "\n")


if __name__ == "__main__":
    main()
