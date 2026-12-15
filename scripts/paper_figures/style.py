"""Shared style for the paper-1 figures (see runs/2026-10-15_paper_figures/FIGURE_PLAN.md)."""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/2026-10-15_paper_figures/out"
MM = 1 / 25.4
FULL = 174 * MM
HALF = 85 * MM

# Fixed entity colours (validated 15 Oct; direct labels cover the CVD/contrast warnings)
SIGNAL = "#0072B2"   # distance-dependent / true edges / clean
FLOOR = "#D55E00"    # floor / false / uniform edges
MOUSE = "#CC79A7"
STRND = "#E69F00"
MDS = "#222222"
GREY = "#8C8C8C"
LIGHT = "#D9D9D9"
SEQ = "Blues"
DIV = "RdBu"
POS = "plasma"       # ground-truth colouring of points, as in the draft


def ramp(n, lo=0.35, hi=0.95, cmap=SEQ):
    c = plt.get_cmap(cmap)
    return [c(lo + (hi - lo) * i / max(n - 1, 1)) for i in range(n)]


def setup():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.0, "lines.markersize": 3, "lines.markeredgewidth": 0.4,
        "legend.frameon": False, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
        "figure.dpi": 150, "axes.grid": False, "grid.color": "#E6E6E6", "grid.linewidth": 0.5,
        "mathtext.default": "regular",
    })


def label(ax, letter, x=-0.18, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def works_line(ax, y=0.5, axis="y"):
    (ax.axhline if axis == "y" else ax.axvline)(y, color=GREY, lw=0.6, ls=":", zorder=0)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    print("saved", OUT / name)


class Numbers:
    """Collect every plotted number for the caption check."""
    def __init__(self, name):
        self.path = OUT / f"{name}_numbers.txt"
        self.lines = []

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        self.lines.append(s)
        print(s)

    def write(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n")


def thumb(ax, P, c, s=0.6, cmap=POS, note=None, frame=False):
    """Small point-cloud image (ground truth or reconstruction): no axes, equal aspect, optional short note below."""
    ax.scatter(P[:, 0], P[:, 1], c=c, cmap=cmap, s=s, lw=0, rasterized=True)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(frame); sp_.set_linewidth(0.4); sp_.set_color(LIGHT)
    if note:
        ax.text(0.5, -0.04, note, transform=ax.transAxes, ha="center", va="top", fontsize=6)


def stat(ax, text, x=0.04, y=0.96, ha="left", va="top"):
    """The one key number of a panel (e.g. a correlation), in muted ink."""
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=6, color="#444444")


def write_captions(name, title, panels):
    """Explanation for the authors, one entry per panel: (letter, shows, numbers, caveat)."""
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"# {name}: {title}", ""]
    for letter, shows, numbers, caveat in panels:
        lines += [f"**{letter}.** {shows}", f"- Numbers: {numbers}"]
        if caveat:
            lines.append(f"- Caveat: {caveat}")
        lines.append("")
    (OUT / f"{name}_captions.md").write_text("\n".join(lines))


def align(Y, X):
    """Rotate/reflect/scale/translate embedding Y onto ground truth X for display (orthogonal Procrustes).
    Distances, and hence CPD and KNN, are unchanged."""
    import numpy as np
    Yc, Xc = Y - Y.mean(0), X - X.mean(0)
    U, s, Vt = np.linalg.svd(Yc.T @ Xc)
    R = U @ Vt
    sc = s.sum() / (Yc ** 2).sum()
    return sc * Yc @ R + X.mean(0)


def write_meta(out_dir, pid, title, why, conclusion, data, script, numbers, placement, showcase=None, caveat=""):
    """Metadata card for one candidate panel of the panel library (runs/2026-10-15_panel_library)."""
    from pathlib import Path as _P
    d = _P(out_dir); d.mkdir(parents=True, exist_ok=True)
    lines = [f"# {pid}: {title}", "",
             f"- **Why:** {why}",
             f"- **Conclusion:** {conclusion}",
             f"- **Data:** {data}",
             f"- **Script:** {script}",
             f"- **Numbers:** {numbers}",
             f"- **Suggested placement:** {placement}"]
    if showcase is not None:
        lines.append(f"- **Showcase bar (CPD ≥ 0.95 and KNN ≥ 0.8):** {showcase}")
    if caveat:
        lines.append(f"- **Caveat:** {caveat}")
    (d / f"{pid}.md").write_text("\n".join(lines) + "\n")
