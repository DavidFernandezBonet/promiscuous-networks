"""Shared helpers for the v2 figure alternatives (runs/2026-10-26_figure_options/DESIGN_GUIDE_v2.md).
Fixed encodings across all figures, the DNA highlight, CPD/KNN glyphs (no text pills), the text-budget check,
and style families A-F (rcParams). Import from scripts in scripts/figure_options/v2/.
"""
import re, sys
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
from dna_mask import dna_mask  # noqa: E402

V2 = ROOT / "runs/2026-10-26_figure_options/v2"
MM = 1 / 25.4
FULL = 174 * MM

# fixed encodings (guide section 2)
HL_LIGHT, HL_DARK = "#dcefd5", "#3a9a3a"
TRUE_E, RAND_E = "#222222", "#e8817a"
CPD_C, KNN_C = "#2b7bba", "#c8702a"
MOUSE = "#CC79A7"
GREY, CONTEXT, NARR = "#8C8C8C", "#BBBBBB", "#555555"
DISP_CMAP, DISP_MAX = "magma", 600.0

FAMILIES = {
    "A": dict(name="May-draft classic", letter=9, label=7, tick=6, lw=1.0, spine=0.6, letters="lower"),
    "B": dict(name="Tufte minimal", letter=8, label=7, tick=6, lw=0.8, spine=0.5, letters="upper"),
    "C": dict(name="Small-multiples grid", letter=8, label=7, tick=6, lw=0.8, spine=0.5, letters="upper"),
    "D": dict(name="Story strip", letter=8, label=7, tick=6, lw=0.8, spine=0.5, letters="upper"),
    "E": dict(name="Nature-Methods clean", letter=8, label=7, tick=6, lw=0.75, spine=0.5, letters="upper"),
    "F": dict(name="Bold poster", letter=10, label=8, tick=6, lw=1.2, spine=0.6, letters="upper"),
}


def style(family="A"):
    f = FAMILIES[family]
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": f["label"], "axes.labelsize": f["label"], "axes.titlesize": f["label"],
        "xtick.labelsize": f["tick"], "ytick.labelsize": f["tick"], "legend.fontsize": f["tick"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": f["spine"],
        "xtick.major.width": f["spine"], "ytick.major.width": f["spine"], "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": f["lw"], "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
        "axes.titlelocation": "left", "mathtext.default": "regular", "axes.edgecolor": "#333333",
        "text.color": "#222222", "axes.labelcolor": "#222222",
    })
    return f


def letter(ax, i, family="A", x=-0.12, y=1.04):
    f = FAMILIES[family]
    s = "abcdefghij"[i]
    ax.text(x, y, s.upper() if f["letters"] == "upper" else s, transform=ax.transAxes, fontsize=f["letter"],
            fontweight="bold", va="bottom", ha="left")


def align(Y, X):
    """Procrustes rotation/reflection + translation onto X, scale matched to X's RMS size (a failed reconstruction
    is not shrunk to a dot). Same as fig7_common.align."""
    Yc, Xc = Y - Y.mean(0), X - X.mean(0)
    U, _, Vt = np.linalg.svd(Yc.T @ Xc)
    return np.sqrt((Xc ** 2).sum() / (Yc ** 2).sum()) * Yc @ (U @ Vt) + X.mean(0)


def clean(ax):
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def dna_cloud(ax, P, mask, s=1.0, outline=None, ghost=None):
    """Two layers: all cells light, DNA cells dark on top (1.3x size). outline: draw a thin circle (ground truth only).
    ghost: optional (X_mask_points) drawn as faint grey behind, for hard cases."""
    if ghost is not None:
        ax.scatter(ghost[:, 0], ghost[:, 1], s=s * 1.6, c="#d0d0d0", lw=0, rasterized=True, zorder=0)
    ax.scatter(P[~mask, 0], P[~mask, 1], s=s, c=HL_LIGHT, lw=0, rasterized=True, zorder=1)
    ax.scatter(P[mask, 0], P[mask, 1], s=s * 1.3, c=HL_DARK, lw=0, rasterized=True, zorder=2)
    if outline is not None:
        c, r = outline
        ax.add_patch(plt.Circle(c, r, fill=False, lw=0.5, color="#999999"))
    clean(ax)


def displacement(ax, X, Ya, lw=0.25):
    from matplotlib.collections import LineCollection
    d = np.linalg.norm(Ya - X, axis=1)
    o = np.argsort(d)
    lc = LineCollection(np.stack([X[o], Ya[o]], 1), cmap=DISP_CMAP, linewidths=lw, rasterized=True)
    lc.set_array(d[o]); lc.set_clim(0, DISP_MAX)
    ax.add_collection(lc)
    ax.set_xlim(X[:, 0].min(), X[:, 0].max()); ax.set_ylim(X[:, 1].min(), X[:, 1].max())
    clean(ax)
    return lc


def metric_bars(ax, cpd, knn, y=-0.06, w=0.6, h=0.035, numbers=False):
    """Twin bars under a picture (axes coords): CPD on top (blue), KNN below (orange), on a 0-1 grey track with a
    tick at 0.5. No letters; define the colours once per figure with metric_key()."""
    x0 = 0.5 - w / 2
    for i, (v, c) in enumerate(((cpd, CPD_C), (knn, KNN_C))):
        yy = y - i * (h * 1.5)
        ax.add_patch(plt.Rectangle((x0, yy), w, h, transform=ax.transAxes, color="#eeeeee", lw=0, clip_on=False))
        ax.add_patch(plt.Rectangle((x0, yy), w * max(0, min(1, v)), h, transform=ax.transAxes, color=c, lw=0, clip_on=False))
        ax.plot([x0 + w / 2] * 2, [yy - h * 0.2, yy + h * 1.2], transform=ax.transAxes, color="white", lw=0.5, clip_on=False)
        if numbers:
            ax.text(x0 + w + 0.02, yy + h / 2, f"{v:.2f}", transform=ax.transAxes, fontsize=5.5, color=NARR, va="center")


def metric_dots(ax, cpd, knn, y=-0.06, w=0.6):
    """Dot strip: one 0-1 hairline, blue dot = CPD, orange dot = KNN."""
    x0 = 0.5 - w / 2
    ax.plot([x0, x0 + w], [y, y], transform=ax.transAxes, color="#cccccc", lw=0.6, clip_on=False)
    ax.plot([x0 + w / 2] * 2, [y - 0.012, y + 0.012], transform=ax.transAxes, color="#cccccc", lw=0.5, clip_on=False)
    for v, c in ((cpd, CPD_C), (knn, KNN_C)):
        ax.plot(x0 + w * v, y, "o", ms=3, color=c, transform=ax.transAxes, clip_on=False, mec="white", mew=0.3)


def metric_key(ax, x=0.0, y=-0.12, kind="bars"):
    """Tiny once-per-figure key: 'CPD' in blue, 'KNN' in orange."""
    ax.text(x, y, "CPD", color=CPD_C, fontsize=6, transform=ax.transAxes, fontweight="bold")
    ax.text(x + 0.18, y, "KNN", color=KNN_C, fontsize=6, transform=ax.transAxes, fontweight="bold")


def text_budget(fig, max_words_panel=25, max_words_string=8):
    """Guide section 1: returns (total words, max words in one axes, strings longer than max_words_string)."""
    ticks = {id(t) for ax in fig.axes for t in ax.get_xticklabels() + ax.get_yticklabels()}
    per_ax, long = Counter(), []
    for t in fig.findobj(lambda a: hasattr(a, "get_text")):
        try:
            s = t.get_text().strip()
        except Exception:
            continue
        if not s or id(t) in ticks or re.fullmatch(r"[a-hA-H]", s):
            continue
        n = len(s.split())
        per_ax[id(getattr(t, "axes", None))] += n
        if n > max_words_string:
            long.append(s)
    return sum(per_ax.values()), max(per_ax.values(), default=0), long


def save(fig, folder, name, notes=""):
    """Save PNG (200 dpi) + PDF into runs/.../v2/<folder>/ and append the text budget to numbers.txt."""
    out = V2 / folder
    out.mkdir(parents=True, exist_ok=True)
    tot, mx, long = text_budget(fig)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    with open(out / "numbers.txt", "a") as fh:
        fh.write(f"\n## {name}\ntext budget: {tot} words, max {mx} in one panel, long strings: {long}\n{notes}\n")
    print(f"saved {out / name}: words {tot}, max/panel {mx}, long {long}")
