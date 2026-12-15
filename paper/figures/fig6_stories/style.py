"""David's May figure style (boxed axes, inward ticks, Arial, KNN orange / CPD blue, plasma reconstructions) and the
small helpers shared by the Fig 6 scripts (`candidates.py`, `../fig6_rules.py`).
Colours from legacy_data/fig6_bundle figures_phase_diagram.py: KNN #F28522, CPD #009ADE, false edges #FF1F5B.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

MM = 1 / 25.4
CPD = ["#0b3c5d", "#1d6fa3", "#5fb4e0"]          # dark -> light blue (false-edge ratio 0, 0.1, 0.3)
KNN = ["#7f2704", "#d0561b", "#f5a25d"]          # dark -> light orange
C_KNN, C_CPD, C_FE, C_BASE = "#F28522", "#009ADE", "#FF1F5B", "#8c8c8c"
RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5, "axes.labelsize": 8,
    "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5, "axes.linewidth": 0.7,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.size": 3,
    "ytick.major.size": 3, "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "lines.linewidth": 1.1, "lines.markersize": 2.6, "legend.frameon": False,
    "savefig.dpi": 300, "pdf.fonttype": 42, "axes.spines.top": True, "axes.spines.right": True}
plt.rcParams.update(RC)


def fig(w, h):
    """Figure of w x h mm; returns (figure, add_axes(x, y, w, h) in mm from the top-left)."""
    f = plt.figure(figsize=(w * MM, h * MM)); f.W, f.H = w, h
    return f, (lambda x, y, ww, hh: f.add_axes([x / w, 1 - (y + hh) / h, ww / w, hh / h]))


def letter(f, x, y, s):
    f.text(x / f.W, 1 - y / f.H, s.upper(), fontsize=11, fontweight="bold", va="top")   # bold capitals (Cell Press)


def dax(ax, ylab, xlab="$D$"):
    ax.set_xlim(0, 1); ax.set_ylim(-0.02, 1.04); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_xlabel(xlab, labelpad=1); ax.set_ylabel(ylab, labelpad=1)


def plot_curve(ax, g, metric, col, label=None, ls="-", band=True, mk="o", x="d"):
    ax.plot(g[x], g[metric], color=col, ls=ls, marker=mk, ms=2.2, lw=1.1, label=label, mec="k", mew=0.25)
    if band and f"{metric}_q1" in g:
        ax.fill_between(g[x], g[f"{metric}_q1"], g[f"{metric}_q3"], color=col, alpha=0.15, lw=0)


def procrustes(X, Y):
    """Align Y to X (rotation, reflection, scale, translation)."""
    Yc, Xc = Y - Y.mean(0), X - X.mean(0)
    U, _, Vt = np.linalg.svd(Yc.T @ Xc)
    return np.sqrt((Xc ** 2).sum() / (Yc ** 2).sum()) * Yc @ (U @ Vt) + X.mean(0)


def recon_xy(ax, X, Y, coord=0, title=None, sub=None, s=1.6, cmap="plasma"):
    """Reconstruction Y aligned to truth X, coloured by a true coordinate."""
    Y = procrustes(X, Y) if Y is not None else X
    c = X[:, coord] if X.shape[1] == 2 else np.arctan2(X[:, 1], X[:, 0])
    ax.scatter(Y[:, 0], Y[:, 1], c=c, cmap=cmap, s=s, lw=0, rasterized=True)
    ax.set_aspect("equal"); ax.axis("off")
    if title:
        ax.set_title(title, fontsize=7, pad=2)
    if sub:
        ax.text(0.5, -0.04, sub, transform=ax.transAxes, ha="center", va="top", fontsize=6.5)


def recon_file(ax, path, coord=0, title=None, sub=None, s=1.6):
    z = np.load(path); recon_xy(ax, z["X"].astype(float), z["Y"].astype(float), coord, title, sub, s)


def callout(ax, x, y, text, fs=6.5, ha="center"):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=fs, ha=ha, va="center",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="k", lw=0.6))


def disk_points(n=400, seed=3):
    rng = np.random.default_rng(seed)
    r = 0.5 * np.sqrt(rng.random(n)); a = 2 * np.pi * rng.random(n)
    return np.c_[r * np.cos(a), r * np.sin(a)], rng


def rule_icon(ax, p_of_d, seed=3, n=400, centre=(0.0, 0.0), scale=1.0, color="k", show_points=True, lw=0.35, s=1.4):
    """Disc with n points; one node near `centre` drawn with the edges it gets under edge probability p_of_d(d)
    (sampled, probabilities scaled by `scale` so the picture stays readable)."""
    X, rng = disk_points(n, seed)
    if show_points:
        ax.scatter(*X.T, s=s, c="#9a9a9a", lw=0)
    i = np.argmin(np.hypot(X[:, 0] - centre[0], X[:, 1] - centre[1]))
    dd = np.hypot(*(X - X[i]).T); p = np.clip(p_of_d(dd) * scale, 0, 1); p[i] = 0
    for j in np.flatnonzero(rng.random(n) < p):
        ax.plot(*np.c_[X[i], X[j]], color=color, lw=lw, zorder=2)
    ax.scatter([X[i, 0]], [X[i, 1]], s=9, c=color, zorder=3, lw=0)
    ax.add_patch(Circle((0, 0), 0.5, fill=False, lw=0.7)); ax.set_xlim(-0.55, 0.55); ax.set_ylim(-0.55, 0.55)
    ax.set_aspect("equal"); ax.axis("off")
    return X, i


def sphere_icon(ax, rng, elev=np.deg2rad(22)):
    """3D-looking sphere as in Supplementary Fig S4."""
    g = np.linspace(-1, 1, 301); xx, yy = np.meshgrid(g, g); rr = np.hypot(xx, yy)
    shade = np.where(rr <= 1, 0.55 + 0.45 * np.clip(1 - np.hypot(xx + 0.35, yy - 0.35) / 1.4, 0, 1), np.nan)
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("sh", ["#cfdbe8", "#ffffff"])
    ax.imshow(shade, extent=(-1, 1, -1, 1), origin="lower", cmap=cm, vmin=0.5, vmax=1.0, zorder=0)
    ce, se = np.cos(elev), np.sin(elev)
    proj = lambda P: (P[:, 0], P[:, 1] * se + P[:, 2] * ce, P[:, 1] * ce - P[:, 2] * se)
    t = np.linspace(0, 2 * np.pi, 361)
    lines = [np.c_[np.cos(lat) * np.cos(t), np.cos(lat) * np.sin(t), np.full_like(t, np.sin(lat))] for lat in np.deg2rad([-60, -30, 0, 30, 60])]
    lines += [np.c_[np.cos(t) * np.cos(lon), np.cos(t) * np.sin(lon), np.sin(t)] for lon in np.deg2rad(np.arange(0, 180, 30))]
    for Ln in lines:
        x, y, z = proj(Ln)
        for front in (True, False):
            m = (-z > 0) if front else (-z <= 0)
            ax.plot(np.where(m, x, np.nan), np.where(m, y, np.nan), color="#5f6b78" if front else "#b9c2cc",
                    lw=0.55 if front else 0.35, zorder=2 if front else 1)
    P = rng.normal(size=(500, 3)); P /= np.linalg.norm(P, axis=1, keepdims=True)
    x, y, z = proj(P); front = -z > 0
    ax.scatter(x[~front], y[~front], s=0.8, c=P[~front, 0], cmap="plasma", alpha=0.25, lw=0, zorder=1)
    ax.scatter(x[front], y[front], s=2.2, c=P[front, 0], cmap="plasma", lw=0, zorder=3)
    ax.add_patch(Circle((0, 0), 1, fill=False, lw=0.8, color="#3d4752", zorder=4))
    ax.set_xlim(-1.08, 1.08); ax.set_ylim(-1.08, 1.08); ax.set_aspect("equal"); ax.axis("off")


def save(f, out, name, print_dpi=110):
    out.mkdir(parents=True, exist_ok=True)
    f.savefig(out / f"{name}.png", dpi=300); f.savefig(out / f"{name}_print.png", dpi=print_dpi)
    f.savefig(out / f"{name}.pdf"); plt.close(f); print("saved", out / name)
