"""Extra helpers for the v2 alternatives of Figs 4, 5, 6 (on top of scripts/figure_options/v2_common.py).
- numeral(): circled roman numeral linking a curve point to an example (guide section 2).
- eqbox(): the one grey equation box allowed per figure.
- recon(): ground truth or Procrustes-aligned reconstruction with the DNA highlight + metric glyph.
- edges(): true links black, random links salmon.
- fresh(): drop a variant's old section from <folder>/numbers.txt before v2_common.save appends a new one.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[2]))
import v2_common as V  # noqa: E402

ROMAN = ["i", "ii", "iii", "iv"]
SQUARE_SCALE = 0.78   # dna disc inscribed in a unit square: P(|x - c| < 0.5) = pi/4


def numeral(ax, x, y, s, transform=None, size=6, color="#222222", fc="white", r=None, zorder=30):
    """Circled numeral (text in a white circle with a thin dark ring)."""
    return ax.text(x, y, s, transform=transform or ax.transData, ha="center", va="center", fontsize=size,
                   color=color, zorder=zorder, fontstyle="italic",
                   bbox=dict(boxstyle="circle,pad=0.18", fc=fc, ec=color, lw=0.6))


def eqbox(ax, x, y, text, fs=7, transform=None, ha="center", va="center"):
    return ax.text(x, y, text, ha=ha, va=va, fontsize=fs, transform=transform or ax.transAxes,
                   bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.6", fc="#efefef", ec="none"), zorder=10)


def works(ax, y=0.5, axis="y"):
    (ax.axhline if axis == "y" else ax.axvline)(y, color="#cccccc", lw=0.5, zorder=0)


def mask_for(X, square=False, thicken=1):
    return V.dna_mask(X, scale=SQUARE_SCALE if square else 0.98, thicken=thicken)


def recon(ax, X, Y, mask, s=1.0, glyph="bars", cpd=None, knn=None, numbers=False, y=-0.06, w=0.6,
          outline=False, h=0.035):
    """Draw Y (aligned onto X) with the DNA highlight; Y=None draws the ground truth. Glyph under the picture."""
    P = X if Y is None else V.align(Y, X)
    out = None
    if outline:
        c = np.median(X, 0); r = np.quantile(np.hypot(*(X - c).T), 0.995) * 1.04
        out = (c, r)
    V.dna_cloud(ax, P, mask, s=s, outline=out)
    if cpd is not None:
        if glyph == "bars":
            V.metric_bars(ax, cpd, knn, y=y, w=w, h=h, numbers=numbers)
        elif glyph == "dots":
            V.metric_dots(ax, cpd, knn, y=y, w=w)
    return P


def edges(ax, X, E, false, lw_t=0.2, lw_f=0.45, alpha_t=0.3, z=0.5):
    from matplotlib.collections import LineCollection
    seg = X[E]
    ax.add_collection(LineCollection(seg[~false], colors=V.TRUE_E, linewidths=lw_t, alpha=alpha_t, zorder=z,
                                     rasterized=True))
    ax.add_collection(LineCollection(seg[false], colors=V.RAND_E, linewidths=lw_f, alpha=0.9, zorder=z + 0.1,
                                     rasterized=True))


def fresh(folder, name):
    """Remove the '## name' section from runs/.../v2/<folder>/numbers.txt (re-runs replace, not append)."""
    f = V.V2 / folder / "numbers.txt"
    if not f.exists():
        return
    out, skip = [], False
    for line in f.read_text().splitlines(keepends=True):
        if line.startswith("## "):
            skip = line.strip() == f"## {name}"
        if not skip:
            out.append(line)
    f.write_text("".join(out))


def range_frame(ax, x0, x1, y0, y1):
    """Tufte range frame: spines span only the data range."""
    ax.spines["left"].set_bounds(y0, y1); ax.spines["bottom"].set_bounds(x0, x1)
    ax.spines["left"].set_position(("outward", 3)); ax.spines["bottom"].set_position(("outward", 3))


def key(ax, x=0.0, y=-0.12, dx=None, fs=6, transform=None):
    """Once-per-figure metric key ('CPD' blue, 'KNN' orange) with spacing in points (v2_common.metric_key
    overlaps in narrow axes)."""
    from matplotlib.transforms import offset_copy
    tr = transform or ax.transAxes
    ax.text(x, y, "CPD", color=V.CPD_C, fontsize=fs, transform=tr, fontweight="bold", va="center")
    ax.text(x, y, "KNN", color=V.KNN_C, fontsize=fs, fontweight="bold", va="center",
            transform=offset_copy(tr, fig=ax.figure, x=dx or fs * 2.6, units="points"))
