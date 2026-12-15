"""Fig 6 story candidates in the style of David's May figures (boxed axes, inward ticks, connected-dot curves against
edge density D on 0-1, KNN in orange / CPD in blue, plasma reconstructions, callout annotations).
Plan: /home/node/.claude/plans/glowing-wandering-kay.md; data: runs/2026-11-10_fig6_stories (FINDINGS.md),
runs/2026-11-09_fig6_assumptions (E1), runs/2026-11-10_fig6_soft.

Stories and candidates:
  S1 Fig 1's three stressors beyond the hard RGG      S1A grid of curves per stressor; S1B curves + window table + examples
  S2 When does it break (critical densities)          S2A working windows; S2B disk vs sphere collapse + windows
  S3 Interaction range vs capture efficiency          S3A beta curves + same-density examples; S3B map + curves
  S4 Realistic noise                                  S4A schematic + curves; S4B curves hard vs soft + examples
Outputs: runs/2026-11-10_fig6_stories/candidates/<id>.png (+ _print.png)
  PYTHONPATH=. .venv/bin/python paper/figures/fig6_stories/candidates.py [ids...]
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/2026-11-10_fig6_stories"; OUT = RUN / "candidates"; OUT.mkdir(parents=True, exist_ok=True)
C = pd.read_csv(RUN / "curves.csv"); K = pd.read_csv(RUN / "critical.csv")
MM = 1 / 25.4
CPD = ["#0b3c5d", "#1d6fa3", "#5fb4e0"]          # dark -> light blue (false-edge ratio 0, 0.1, 0.3)
KNN = ["#7f2704", "#d0561b", "#f5a25d"]          # dark -> light orange
C_FE, C_BASE = "#FF1F5B", "#8c8c8c"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5, "axes.labelsize": 8,
    "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5, "axes.linewidth": 0.7,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.size": 3,
    "ytick.major.size": 3, "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "lines.linewidth": 1.1, "lines.markersize": 2.6, "legend.frameon": False,
    "savefig.dpi": 300, "pdf.fonttype": 42, "axes.spines.top": True, "axes.spines.right": True})


def fig(w, h):
    f = plt.figure(figsize=(w * MM, h * MM)); f.W, f.H = w, h
    return f, (lambda x, y, ww, hh: f.add_axes([x / w, 1 - (y + hh) / h, ww / w, hh / h]))


def letter(f, x, y, s):
    f.text(x / f.W, 1 - y / f.H, s.upper(), fontsize=11, fontweight="bold", va="top")   # bold capitals (Cell Press)


def curve(**kw):
    m = np.ones(len(C), bool)
    for a, b in kw.items():
        m &= (C[a] == b) if not isinstance(b, float) else np.isclose(C[a], b)
    return C[m].sort_values("d")


def dax(ax, ylab, metric):
    ax.set_xlim(0, 1); ax.set_ylim(-0.02, 1.04); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_xlabel("$D$", labelpad=1); ax.set_ylabel(ylab, labelpad=1)


def plot_curve(ax, g, metric, col, label=None, ls="-", band=True, mk="o"):
    ax.plot(g.d, g[metric], color=col, ls=ls, marker=mk, ms=2.2, lw=1.1, label=label, mec="k", mew=0.25)
    if band:
        ax.fill_between(g.d, g[f"{metric}_q1"], g[f"{metric}_q3"], color=col, alpha=0.15, lw=0)


def recon(ax, key, coord=0, title=None, sub=None):
    z = np.load(RUN / "examples" / f"{key.replace('|', '_')}.npz"); X, Y = z["X"].astype(float), z["Y"].astype(float)
    Yc, Xc = Y - Y.mean(0), X - X.mean(0)
    U, _, Vt = np.linalg.svd(Yc.T @ Xc); Y = np.sqrt((Xc ** 2).sum() / (Yc ** 2).sum()) * Yc @ (U @ Vt)
    c = X[:, coord] if X.shape[1] == 2 else np.arctan2(X[:, 1], X[:, 0])
    ax.scatter(Y[:, 0], Y[:, 1], c=c, cmap="plasma", s=1.6, lw=0, rasterized=True)
    ax.set_aspect("equal"); ax.axis("off")
    if title:
        ax.set_title(title, fontsize=7, pad=2)
    if sub:
        ax.text(0.5, -0.04, sub, transform=ax.transAxes, ha="center", va="top", fontsize=6.5)


def row_of(**kw):
    R = pd.read_csv(RUN / "results.csv"); m = np.ones(len(R), bool)
    for a, b in kw.items():
        m &= (R[a] == b) if not isinstance(b, float) else np.isclose(R[a], b)
    return R[m].iloc[0]


def ex_key(exp, geom, kernel, beta, noise, ratio, d):
    return f"{exp}|{geom}|{kernel}|{beta}|{noise}|{ratio}|{d}|0"


def callout(ax, x, y, text, fs=6.5):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=fs, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="k", lw=0.6))


def icon(ax, kind):
    rng = np.random.default_rng(3)
    if kind == "sphere":
        sphere_icon(ax, rng); return
    if kind == "inhom":
        cen = np.array([[-0.15, 0.1], [0.15, 0.12], [0.0, -0.18]]); hot = cen[rng.integers(3, size=200)] + rng.normal(0, 0.05, (200, 2))
        r = 0.5 * np.sqrt(rng.random(200)); a = 2 * np.pi * rng.random(200); X = np.vstack([hot, np.c_[r * np.cos(a), r * np.sin(a)]])
    else:
        r = 0.5 * np.sqrt(rng.random(400)); a = 2 * np.pi * rng.random(400); X = np.c_[r * np.cos(a), r * np.sin(a)]
    ax.scatter(*X.T, s=1.4, c=X[:, 0], cmap="plasma", lw=0)
    if kind == "soft":
        i = np.argmin(np.hypot(*X.T)); dd = np.hypot(*(X - X[i]).T); p = np.exp(-(dd / 0.15) ** 2)
        for j in np.flatnonzero(rng.random(len(X)) < p * 0.5):
            ax.plot(*np.c_[X[i], X[j]], color="k", lw=0.3)
    ax.add_patch(Circle((0, 0), 0.5, fill=False, lw=0.7)); ax.set_xlim(-0.55, 0.55); ax.set_ylim(-0.55, 0.55)
    ax.set_aspect("equal"); ax.axis("off")


def sphere_icon(ax, rng, elev=np.deg2rad(22)):
    """3D-looking sphere as in Supplementary Fig S4: shaded disc, latitude/longitude wireframe (back half faint), points
    on the visible hemisphere larger and darker than those behind."""
    g = np.linspace(-1, 1, 301); xx, yy = np.meshgrid(g, g); rr = np.hypot(xx, yy)
    shade = np.where(rr <= 1, 0.55 + 0.45 * np.clip(1 - np.hypot(xx + 0.35, yy - 0.35) / 1.4, 0, 1), np.nan)
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("sh", ["#cfdbe8", "#ffffff"])
    ax.imshow(shade, extent=(-1, 1, -1, 1), origin="lower", cmap=cm, vmin=0.5, vmax=1.0, zorder=0)
    ce, se = np.cos(elev), np.sin(elev)
    proj = lambda P: (P[:, 0], P[:, 1] * se + P[:, 2] * ce, P[:, 1] * ce - P[:, 2] * se)   # x, screen-y, depth(+ toward viewer)
    t = np.linspace(0, 2 * np.pi, 361)
    lines = [np.c_[np.cos(lat) * np.cos(t), np.cos(lat) * np.sin(t), np.full_like(t, np.sin(lat))] for lat in np.deg2rad([-60, -30, 0, 30, 60])]
    lines += [np.c_[np.cos(t) * np.cos(lon), np.cos(t) * np.sin(lon), np.sin(t)] for lon in np.deg2rad(np.arange(0, 180, 30))]
    for L in lines:
        x, y, z = proj(L)
        for front in (True, False):
            m = (-z > 0) if front else (-z <= 0)
            xs, ys = np.where(m, x, np.nan), np.where(m, y, np.nan)
            ax.plot(xs, ys, color="#5f6b78" if front else "#b9c2cc", lw=0.55 if front else 0.35, zorder=2 if front else 1)
    P = rng.normal(size=(500, 3)); P /= np.linalg.norm(P, axis=1, keepdims=True)
    x, y, z = proj(P); front = -z > 0
    ax.scatter(x[~front], y[~front], s=0.8, c=P[~front, 0], cmap="plasma", alpha=0.25, lw=0, zorder=1)
    ax.scatter(x[front], y[front], s=2.2, c=P[front, 0], cmap="plasma", lw=0, zorder=3)
    ax.add_patch(Circle((0, 0), 1, fill=False, lw=0.8, color="#3d4752", zorder=4))
    ax.set_xlim(-1.08, 1.08); ax.set_ylim(-1.08, 1.08); ax.set_aspect("equal"); ax.axis("off")


def save(f, name, out=None):
    out = OUT if out is None else out
    if os.environ.get("PAPER_OUT_DIR"):   # paper/build_final.py
        out = Path(os.environ["PAPER_OUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    f.savefig(out / f"{name}.png", dpi=300); f.savefig(out / f"{name}_print.png", dpi=110)
    if out != OUT or os.environ.get("PAPER_OUT_DIR"):
        f.savefig(out / f"{name}.pdf")
    plt.close(f); print("saved", out / name)


# ===================================================================================== S1
STRESS = [("soft", "Soft RGG (Gaussian)", dict(exp="XA", geom="disk", kernel="gauss")),
          ("inhom", "Density inhomogeneity", dict(exp="XA", geom="inhom", kernel="hard")),
          ("sphere", "Manifold (sphere)", dict(exp="XA", geom="sphere", kernel="hard"))]


def S1A():
    f, mm = fig(174, 132)
    base = {r: curve(exp="XA", geom="disk", kernel="hard", ratio=r) for r in (0.0, 0.1, 0.3)}
    for j, (kind, title, sel) in enumerate(STRESS):
        x0 = 8 + j * 56
        icon(mm(x0 + 14, 3, 20, 20), kind)
        f.text((x0 + 24) / f.W, 1 - 24.5 / f.H, title, ha="center", va="top", fontsize=8, fontweight="bold")
        for i, (metric, cols, lab) in enumerate((("knn", KNN, "KNN"), ("cpd", CPD, "CPD"))):
            ax = mm(x0, 32 + i * 50, 46, 40)
            for k, r in enumerate((0.0, 0.1, 0.3)):
                plot_curve(ax, curve(ratio=r, **sel), metric, cols[k], label=f"FE ratio {r:g}")
                ax.plot(base[r].d, base[r][metric], color=C_BASE, ls=(0, (2, 1.5)), lw=0.8)
            dax(ax, lab if j == 0 else "", metric)
            if j == 0 and i == 0:
                ax.plot([], [], color=C_BASE, ls=(0, (2, 1.5)), lw=0.8, label="hard RGG, uniform")
                ax.legend(loc="lower center", fontsize=6)
    letter(f, 1, 1, "a"); letter(f, 57, 1, "b"); letter(f, 113, 1, "c")
    ax = f.axes[-1]
    save(f, "S1A_stressor_grid")


def S1B():
    f, mm = fig(174, 120)
    # a: CPD and KNN vs D at FE ratio 0.1, one line per stressor + baseline
    cols = {"base": "#000000", "soft": "#1d6fa3", "inhom": "#d0561b", "sphere": "#6a3d9a"}
    sels = [("base", "Hard RGG (disk)", dict(exp="XA", geom="disk", kernel="hard"))] + [(k, t, s) for k, t, s in STRESS]
    for i, (metric, lab) in enumerate((("knn", "KNN"), ("cpd", "CPD"))):
        ax = mm(10 + i * 58, 6, 48, 40)
        for k, t, s in sels:
            g = curve(ratio=0.1, **s)
            ax.plot(g.d, g[metric], color=cols[k], marker="o", ms=2.2, lw=1.1, mec="k", mew=0.25, label=t)
        dax(ax, lab, metric)
        if i == 0:
            ax.legend(loc="lower center", fontsize=6)
        ax.set_title("False edges: 10% of true edges", fontsize=7, pad=2)
    letter(f, 1, 1, "a")
    # b: table of D_low (rising transition) per stressor and false-edge ratio
    tab = mm(128, 8, 44, 38); tab.axis("off")
    rows = [("Hard RGG", "XA", "disk", "hard"), ("Soft RGG", "XA", "disk", "gauss"), ("Inhomogeneous", "XA", "inhom", "hard"),
            ("Sphere", "XA", "sphere", "hard")]
    tab.text(0.5, 1.05, "Edge density needed\n(CPD ≥ 0.5)", ha="center", va="bottom", fontsize=7, transform=tab.transAxes)
    for c, r in enumerate((0.0, 0.1, 0.3)):
        tab.text(0.42 + c * 0.22, 0.9, f"FE {r:g}", ha="center", fontsize=6.5, fontweight="bold", transform=tab.transAxes)
    for i, (lab, e, g, k) in enumerate(rows):
        y = 0.72 - i * 0.18
        tab.text(0.0, y, lab, fontsize=6.5, va="center", transform=tab.transAxes)
        for c, r in enumerate((0.0, 0.1, 0.3)):
            v = K[(K.exp == e) & (K.geom == g) & (K.kernel == k) & np.isclose(K.ratio, r)].d_low.iloc[0]
            tab.text(0.42 + c * 0.22, y, f"{v:.2f}", ha="center", va="center", fontsize=6.8, transform=tab.transAxes,
                     color="#c0392b" if v >= 0.1 else "k", fontweight="bold" if v >= 0.1 else "normal")
    tab.plot([0, 1], [0.82, 0.82], color="k", lw=0.7, transform=tab.transAxes)
    letter(f, 124, 1, "b")
    # c: reconstructions, uniform vs inhomogeneous, at D 0.1 with and without false edges
    letter(f, 1, 60, "c")
    for i, (g, gl) in enumerate((("disk", "Uniform"), ("inhom", "Inhomogeneous"))):
        for j, r in enumerate((0.0, 0.1)):
            key = ex_key("XA", g, "hard", 1.0, "uniform", r, 0.1)
            rr = row_of(exp="XA", geom=g, kernel="hard", ratio=r, d=0.1, seed=0)
            ax = mm(10 + (i * 2 + j) * 40, 68, 30, 30)
            recon(ax, key, title=f"{gl}, FE {r:g}", sub=f"CPD {rr.cpd_smacof_ci:.2f}  KNN {rr.knn_smacof_ci:.2f}")
    f.text(10 / f.W, 1 - 113 / f.H, "Hard RGG at D = 0.1. Colour: true x-coordinate.", fontsize=6.5, color="#555555", va="top")
    save(f, "S1B_curves_table_examples")


# ===================================================================================== S2
def windows(ax, rows, ratios=(0.0, 0.1, 0.3)):
    for i, (lab, sel) in enumerate(rows):
        for k, r in enumerate(ratios):
            g = K[np.ones(len(K), bool) & (K.exp == sel["exp"]) & (K.geom == sel["geom"]) & (K.kernel == sel["kernel"])
                  & np.isclose(K.beta, sel.get("beta", 1.0)) & (K.noise == sel.get("noise", "uniform")) & np.isclose(K.ratio, r)]
            if not len(g):
                continue
            g = g.iloc[0]; y = i + (k - 1) * 0.22
            hi = g.d_high if r == 0 else np.nan
            ax.plot([g.d_low, g.d_high], [y, y], color=CPD[k], lw=3.2, solid_capstyle="butt")
            ax.plot(g.d_low, y, marker="|", color="k", ms=5)
            if r == 0:
                ax.plot(g.d_high, y, marker="|", color="k", ms=5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel("$D$ where CPD ≥ 0.5", labelpad=1); ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.tick_params(axis="y", length=0)


S2ROWS = [("Hard RGG (disk)", dict(exp="XA", geom="disk", kernel="hard")), ("Soft RGG, Gaussian", dict(exp="XA", geom="disk", kernel="gauss")),
          ("Soft RGG, exponential", dict(exp="XB", geom="disk", kernel="exp")), ("Soft RGG, power law", dict(exp="XB", geom="disk", kernel="power2")),
          ("Inhomogeneous density", dict(exp="XA", geom="inhom", kernel="hard")), ("Sphere (no boundary)", dict(exp="XA", geom="sphere", kernel="hard"))]


def S2A():
    f, mm = fig(174, 92)
    ax = mm(48, 8, 76, 70)
    windows(ax, S2ROWS)
    for k, r in enumerate((0.0, 0.1, 0.3)):
        ax.plot([], [], color=CPD[k], lw=3.2, label=f"false edges {r:g}×")
    ax.legend(loc="lower right", fontsize=6.3, title="CPD ≥ 0.5 window", title_fontsize=6.3)
    ax.axvline(0.93, color=C_BASE, ls=(0, (2, 2)), lw=0.7)
    callout(ax, 0.62, 0.92, "Collapse at high D only\nwith a boundary")
    letter(f, 40, 2, "a")
    # b: fold change of D_low with noise
    b = mm(140, 8, 30, 70)
    fold = []
    for lab, sel in S2ROWS:
        g = K[(K.exp == sel["exp"]) & (K.geom == sel["geom"]) & (K.kernel == sel["kernel"]) & np.isclose(K.beta, 1.0) & (K.noise == "uniform")]
        d0, d1 = g[np.isclose(g.ratio, 0.0)].d_low.iloc[0], g[np.isclose(g.ratio, 0.1)].d_low.iloc[0]
        fold.append(d1 / d0)
    b.barh(range(len(fold)), fold, color=["#d0561b" if v >= 5 else "#9a9a9a" for v in fold], height=0.6)
    b.set_yticks(range(len(fold))); b.set_yticklabels([]); b.invert_yaxis(); b.set_xlabel("Density needed ×\nwith 10% false edges", labelpad=1)
    b.yaxis.set_minor_locator(plt.NullLocator()); b.tick_params(axis="y", length=0)
    for i, v in enumerate(fold):
        b.text(v + 0.2, i, f"{v:.0f}×", va="center", fontsize=6.3)
    letter(f, 133, 2, "b")
    save(f, "S2A_windows")


def S2B():
    f, mm = fig(174, 100)
    for i, (metric, cols, lab) in enumerate((("knn", KNN, "KNN"), ("cpd", CPD, "CPD"))):
        ax = mm(10 + i * 56, 6, 46, 40)
        for geom, ls, gl in (("disk", "-", "disk"), ("sphere", (0, (3, 1.5)), "sphere")):
            g = curve(exp="XA", geom=geom, kernel="hard", ratio=0.0)
            ax.plot(g.d, g[metric], color=cols[0], ls=ls, marker="o", ms=2.2, mec="k", mew=0.25, label=gl)
        dax(ax, lab, metric); ax.legend(loc="lower left")
        ax.axvline(0.93, color=C_BASE, ls=(0, (1, 1.5)), lw=0.7)
    letter(f, 1, 1, "a")
    callout(f.axes[1], 0.62, 0.32, "Disk collapses near\ncompleteness; sphere\ndoes not")
    for j, geom in enumerate(("disk", "sphere")):
        rr = row_of(exp="XA", geom=geom, kernel="hard", ratio=0.0, d=0.9, seed=0)
        recon(mm(122 + j * 26, 8, 22, 22), ex_key("XA", geom, "hard", 1.0, "uniform", 0.0, 0.9), title=f"{geom}, D 0.9",
              sub=f"CPD {rr.cpd_smacof_ci:.2f}")
    letter(f, 118, 1, "b")
    ax = mm(48, 56, 76, 40)
    windows(ax, S2ROWS)
    letter(f, 40, 52, "c")
    save(f, "S2B_collapse_windows")


# ===================================================================================== S3
def S3A():
    f, mm = fig(174, 96)
    labs = [(1.0, "β = 1 (range tied to D)"), (0.3, "β = 0.3"), (0.1, "β = 0.1")]
    for i, (metric, cols, lab) in enumerate((("knn", KNN, "KNN"), ("cpd", CPD, "CPD"))):
        ax = mm(10 + i * 56, 6, 46, 40)
        for k, (b, bl) in enumerate(labs):
            g = curve(exp="XA", geom="disk", kernel="gauss", ratio=0.0) if b == 1.0 else curve(exp="XB", kernel="gauss", beta=b, ratio=0.0)
            ax.plot(g.d, g[metric], color=cols[k], marker="o", ms=2.2, mec="k", mew=0.25, label=bl)
        h = curve(exp="XA", geom="disk", kernel="hard", ratio=0.0)
        ax.plot(h.d, h[metric], color=C_BASE, ls=(0, (2, 1.5)), lw=0.8, label="hard RGG")
        dax(ax, lab, metric); ax.set_xlim(0, 0.6)
        if i == 0:
            ax.legend(loc="lower right", fontsize=6)
    letter(f, 1, 1, "a")
    callout(f.axes[1], 0.55, 0.25, "Lower capture probability:\nlonger range, coarser map")
    E1 = pd.read_csv(ROOT / "runs/2026-11-09_fig6_assumptions/results_e1.csv")
    keys = [("E1|gauss|0.1|None|1.0|None|0", "range 0.1, β 1"), ("E1|gauss|0.5|None|0.07743|None|0", "range 0.5, β 0.08"),
            ("E1|gauss|1.0|None|0.04084|None|0", "range 1.0, β 0.04")]
    for j, (k, t) in enumerate(keys):
        r = E1[E1.key == k].iloc[0]
        z = np.load(ROOT / "runs/2026-11-09_fig6_assumptions/examples" / f"{k.replace('|', '_')}.npz")
        X, Y = z["X"].astype(float), z["smacof_ci"].astype(float)
        Yc, Xc = Y - Y.mean(0), X - X.mean(0); U, _, Vt = np.linalg.svd(Yc.T @ Xc); Y = Yc @ (U @ Vt)
        ax = mm(10 + j * 40, 58, 30, 30); ax.scatter(Y[:, 0], Y[:, 1], c=X[:, 0], cmap="plasma", s=1.6, lw=0); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(t, fontsize=7, pad=2); ax.text(0.5, -0.04, f"CPD {r.cpd_smacof_ci:.2f}  KNN {r.knn_smacof_ci:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=6.5)
    f.text(10 / f.W, 1 - 52 / f.H, "Same edge density (D ≈ 0.03), Gaussian kernel, square", fontsize=6.5, color="#555555", va="top")
    letter(f, 1, 52, "b")
    save(f, "S3A_capture_efficiency")


def S3B():
    f, mm = fig(174, 66)
    E1 = pd.read_csv(ROOT / "runs/2026-11-09_fig6_assumptions/results_e1.csv")
    E1["cpd"] = np.where(E1.lcc_frac >= 0.5, E1.cpd_smacof_ci.fillna(0), 0.0)
    for i, (shape, tl) in enumerate((("hard", "Hard RGG (ε-ball)"), ("gauss", "Soft RGG (Gaussian)"))):
        g = E1[(E1["shape"] == shape) & (E1.a <= 1.0)].groupby(["a", "beta"]).cpd.median().unstack(0)
        ax = mm(10 + i * 52, 8, 40, 46)
        m = ax.pcolormesh(np.log10(g.columns), np.log10(g.index), g.values, cmap="Blues_r" if False else "Blues", vmin=0, vmax=1,
                          shading="gouraud", rasterized=True)
        ax.set_xticks(np.log10([0.03, 0.1, 0.3, 1])); ax.set_xticklabels(["0.03", "0.1", "0.3", "1"])
        ax.set_yticks(np.log10([0.01, 0.1, 1])); ax.set_yticklabels(["0.01", "0.1", "1"]); ax.minorticks_off()
        ax.set_xlabel("Range (× width)", labelpad=1); ax.set_ylabel("Capture probability β" if i == 0 else "", labelpad=1)
        ax.set_title(tl, fontsize=8, pad=3)
    cax = mm(114, 10, 2, 40); cb = f.colorbar(m, cax=cax); cb.set_label("CPD", fontsize=7)
    letter(f, 1, 1, "a"); letter(f, 53, 1, "b")
    ax = mm(132, 8, 38, 46)
    for k, (b, bl) in enumerate(((1.0, "β 1"), (0.3, "β 0.3"), (0.1, "β 0.1"))):
        g = curve(exp="XA", geom="disk", kernel="gauss", ratio=0.0) if b == 1.0 else curve(exp="XB", kernel="gauss", beta=b, ratio=0.0)
        ax.plot(g.d, g.cpd, color=CPD[k], marker="o", ms=2.2, mec="k", mew=0.25, label=bl)
    dax(ax, "CPD", "cpd"); ax.set_xlim(0, 0.6); ax.legend(loc="lower right")
    letter(f, 124, 1, "c")
    save(f, "S3B_maps_curves")


# ===================================================================================== S4
NOISE = [("uniform", "Uniform (Fig 5)"), ("hub", "Hub (barcode collisions)"), ("tail", "Distance tail")]
NCOL = {"uniform": "#000000", "hub": "#c0392b", "tail": "#2a9d8f"}


def noise_icon(ax, kind):
    rng = np.random.default_rng(5)
    r = 0.5 * np.sqrt(rng.random(300)); a = 2 * np.pi * rng.random(300); X = np.c_[r * np.cos(a), r * np.sin(a)]
    ax.scatter(*X.T, s=1.2, c="#9ccc9c", lw=0)
    if kind == "uniform":
        P = rng.choice(300, (8, 2))
    elif kind == "hub":
        P = np.c_[np.full(8, 0), rng.choice(300, 8)]
    else:
        P = []
        while len(P) < 8:
            i, j = rng.choice(300, 2)
            if 0.12 < np.hypot(*(X[i] - X[j])) < 0.35:
                P.append((i, j))
        P = np.array(P)
    for i, j in P:
        ax.plot(*np.c_[X[i], X[j]], color=C_FE, lw=0.9, alpha=0.85)
    ax.add_patch(Circle((0, 0), 0.5, fill=False, lw=0.7)); ax.set_xlim(-0.55, 0.55); ax.set_ylim(-0.55, 0.55)
    ax.set_aspect("equal"); ax.axis("off")


def S4A():
    f, mm = fig(174, 100)
    for j, (nz, t) in enumerate(NOISE):
        noise_icon(mm(8 + j * 26, 6, 22, 22), nz)
        f.text((19 + j * 26) / f.W, 1 - 29 / f.H, t, ha="center", va="top", fontsize=6.6, color=NCOL[nz], fontweight="bold")
    letter(f, 1, 1, "a")
    for i, (metric, lab) in enumerate((("knn", "KNN"), ("cpd", "CPD"))):
        ax = mm(10 + i * 56, 46, 46, 40)
        for nz, t in NOISE:
            g = curve(exp="XA", geom="disk", kernel="hard", noise="uniform", ratio=0.3) if nz == "uniform" else curve(exp="XC", kernel="hard", noise=nz, ratio=0.3)
            ax.plot(g.d, g[metric], color=NCOL[nz], marker="o", ms=2.2, mec="k", mew=0.25, label=t)
        g0 = curve(exp="XA", geom="disk", kernel="hard", ratio=0.0)
        ax.plot(g0.d, g0[metric], color=C_BASE, ls=(0, (2, 1.5)), lw=0.8, label="no false edges")
        dax(ax, lab, metric)
        if i == 0:
            ax.legend(loc="lower center", fontsize=6)
    letter(f, 1, 40, "b")
    callout(f.axes[-1], 0.6, 0.3, "Same number of false edges\n(30% of true edges)")
    for j, nz in enumerate(("uniform", "hub", "tail")):
        e = "XA" if nz == "uniform" else "XC"
        rr = row_of(exp=e, geom="disk", kernel="hard", noise=nz, ratio=0.1, d=0.1, seed=0)
        recon(mm(122 + (j % 2) * 26, 8 + (j // 2) * 40, 22, 22), ex_key(e, "disk", "hard", 1.0, nz, 0.1, 0.1),
              title=dict(NOISE)[nz].split(" (")[0], sub=f"CPD {rr.cpd_smacof_ci:.2f}")
    letter(f, 118, 1, "c")
    save(f, "S4A_noise_types")


def S4B():
    f, mm = fig(174, 60)
    for i, (kern, tl) in enumerate((("hard", "Hard RGG (ε-ball)"), ("gauss", "Soft RGG (Gaussian)"))):
        ax = mm(10 + i * 56, 8, 46, 40)
        for nz, t in NOISE:
            for r, ls in ((0.1, "-"), (0.3, (0, (3, 1.5)))):
                g = curve(exp="XA", geom="disk", kernel=kern, noise="uniform", ratio=r) if nz == "uniform" else curve(exp="XC", kernel=kern, noise=nz, ratio=r)
                ax.plot(g.d, g.cpd, color=NCOL[nz], ls=ls, marker="o", ms=1.8, mec="k", mew=0.2, label=f"{t}, {r:g}" if i == 0 else None)
        dax(ax, "CPD", "cpd"); ax.set_title(tl, fontsize=8, pad=3)
        if i == 0:
            ax.legend(loc="lower center", fontsize=5.6, ncol=1)
    letter(f, 1, 1, "a"); letter(f, 57, 1, "b")
    ax = mm(132, 8, 38, 40)
    rows = []
    for nz, t in NOISE:
        for kern in ("hard", "gauss"):
            g = K[(K.geom == "disk") & (K.kernel == kern) & (K.noise == nz) & np.isclose(K.ratio, 0.3) & np.isclose(K.beta, 1.0)]
            rows.append((f"{t.split(' (')[0]}, {kern}", g.d_low.iloc[0]))
    ax.barh(range(len(rows)), [v for _, v in rows], color=[NCOL[n] for n, _ in NOISE for _ in (0, 1)], height=0.6)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=6.3); ax.invert_yaxis()
    ax.set_xlabel("$D$ needed (CPD ≥ 0.5)", labelpad=1); ax.yaxis.set_minor_locator(plt.NullLocator())
    letter(f, 113, 1, "c")
    save(f, "S4B_noise_hard_soft")


ALL = dict(S1A=S1A, S1B=S1B, S2A=S2A, S2B=S2B, S3A=S3A, S3B=S3B, S4A=S4A, S4B=S4B)


# ===================================================================================== Combined (critique round)
def _pair(mm, f, x, y, sel_a, sel_b, ratios, lab_a, lab_b, w=44, h=34, show_leg=False, ref_style=(0, (2.2, 1.6))):
    """KNN and CPD axes: solid = condition (sel_a), dashed = reference (sel_b), colour = false-edge ratio."""
    axs = []
    for i, (metric, cols, lab) in enumerate((("knn", KNN, "KNN"), ("cpd", CPD, "CPD"))):
        ax = mm(x + i * (w + 9), y, w, h)
        for k, r in enumerate(ratios):
            ga, gb = curve(ratio=r, **sel_a), curve(ratio=r, **sel_b)
            plot_curve(ax, ga, metric, cols[k])
            ax.plot(gb.d, gb[metric], color=cols[k], ls=ref_style, lw=0.9, alpha=0.9)
        dax(ax, lab, metric); axs.append(ax)
    return axs


ANSWERS = dict(inhom="With false edges, needs\n~4× more edges\n(D 0.05 → 0.20 at FE 0.1)",
               sphere="No boundary, no collapse:\nCPD 0.94 vs 0.40 on the\ndisk at D 0.96",
               hub="Same number of false\nedges, lower accuracy\n(CPD −0.08 / −0.16)")


def F(name="F_combined", out=None):
    f, mm = fig(174, 194)
    rows = [("inhom", "Density\ninhomogeneity", dict(exp="XA", geom="inhom", kernel="hard"), "uniform density", "inhomogeneous"),
            ("sphere", "Sphere: no\nboundary (cf. S4)", dict(exp="XA", geom="sphere", kernel="hard"), "flat disk", "sphere")]
    base = dict(exp="XA", geom="disk", kernel="hard")
    for r_i, (kind, title, sel, reflab, sollab) in enumerate(rows):
        y = 8 + r_i * 46
        icon(mm(4, y + 9, 24, 24), kind)
        f.text(7 / f.W, 1 - (y + 0.5) / f.H, title, ha="left", va="top", fontsize=7, fontweight="bold", linespacing=1.1)
        axs = _pair(mm, f, 40, y, sel, base, (0.0, 0.1, 0.3), "", "")
        axs[0].text(0.24, 0.04, f"solid: {sollab}\ndashed: {reflab}", transform=axs[0].transAxes,
                    fontsize=6.2, va="bottom", linespacing=1.1)
        letter(f, 1, y - 1, "ab"[r_i])
        f.text(4 / f.W, 1 - (y + 35) / f.H, ANSWERS[kind], fontsize=6.2, style="italic", va="top", linespacing=1.15, color="#222222")
    # colour key for false-edge ratio (empty right column of rows a-b)
    f.text(150 / f.W, 1 - 14 / f.H, "False-edge\nratio (FE)", fontsize=6.6, fontweight="bold", va="top", linespacing=1.1)
    f.text(150 / f.W, 1 - 21 / f.H, "KNN", fontsize=6.3, va="top"); f.text(162 / f.W, 1 - 21 / f.H, "CPD", fontsize=6.3, va="top")
    for k, r in enumerate((0.0, 0.1, 0.3)):
        yy = 25 + k * 4.5
        for xx, cols in ((150, KNN), (162, CPD)):
            f.text(xx / f.W, 1 - yy / f.H, f"{r:g}", fontsize=6.5, color=cols[k], fontweight="bold", va="top")
    f.text(150 / f.W, 1 - 40 / f.H, "solid: condition\ndashed: hard RGG\non uniform disk", fontsize=6, va="top", linespacing=1.15, color="#444444")
    callout(f.axes[-1], 0.55, 0.22, "Fig S4 + false edges:\nno collapse up to D 0.98")
    # c: concentrated false edges vs uniform (hard RGG, ratio 0.3), tail as control
    y = 102
    letter(f, 1, y - 1, "c")
    for j, (nz, t) in enumerate((("uniform", "uniform"), ("hub", "concentrated"))):
        noise_icon(mm(2 + j * 15, y + 9, 13, 13), nz)
        f.text((8.5 + j * 15) / f.W, 1 - (y + 23.5) / f.H, t, ha="center", va="top", fontsize=6.2)
    f.text(7 / f.W, 1 - (y + 0.5) / f.H, "Concentrated\nfalse edges (FE 0.3)", ha="left", va="top", fontsize=7, fontweight="bold", linespacing=1.1)
    f.text(4 / f.W, 1 - (y + 29) / f.H, ANSWERS["hub"], fontsize=6.2, style="italic", va="top", linespacing=1.15, color="#222222")
    for i, (metric, cols, lab) in enumerate((("knn", KNN, "KNN"), ("cpd", CPD, "CPD"))):
        ax = mm(40 + i * 53, y, 44, 34)
        u = curve(exp="XA", geom="disk", kernel="hard", noise="uniform", ratio=0.3)
        h = curve(exp="XC", kernel="hard", noise="hub", ratio=0.3)
        tl = curve(exp="XC", kernel="hard", noise="tail", ratio=0.3)
        plot_curve(ax, h, metric, cols[2]); ax.plot(u.d, u[metric], color=cols[2], ls=(0, (2.2, 1.6)), lw=0.9)
        ax.plot(tl.d, tl[metric], color=C_BASE, lw=0.8, ls=(0, (0.8, 1.2)))
        dax(ax, lab, metric)
        if i == 0:
            ax.text(0.22, 0.04, "solid: concentrated\ndashed: uniform\ndotted: distance-tail (control)", transform=ax.transAxes,
                    fontsize=6.0, va="bottom", linespacing=1.1)
    # d: where the error sits (maps); e: error against degree (FINDINGS X-F)
    y = 148
    letter(f, 1, y - 1, "d"); d_maps(f, mm, 4, y - 2)
    letter(f, 100, y - 1, "e"); e_degree(f, mm, 112, y + 1, w=24)
    f.text(4 / f.W, 1 - (y + 33) / f.H, "D 0.1, FE 0.1; ringed: the 5% of nodes with most false edges", fontsize=6, color="#555555", va="top")
    f.text(4 / f.W, 1 - (y + 37) / f.H, "The error sits in nodes with few true edges and in nodes that carry\n"
           "the false edges; the rest are placed about as well as under uniform noise.", fontsize=6.2, style="italic", va="top", color="#222222")
    save(f, name, out)


ALL["F"] = F
ALL["S6"] = lambda: F("figS6_stressors", ROOT / "runs/2026-11-17_supplement")   # Supplementary Fig S6 (David, 17 Nov)



# ===================================================================================== New d/e candidates (X-F, per-node error)
NODES = None
SET_D, SET_R = 0.1, 0.1
MAPS = [("disk", "uniform", "Hard RGG"), ("inhom", "uniform", "Inhomogeneous"), ("disk", "hub", "Concentrated FE")]
ERR_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("err", ["#e6e6e6", "#a0a0a0", "#4a4a4a", "#000000"])


def nodes(geom, noise, d=SET_D, ratio=SET_R, seed=None):
    global NODES
    if NODES is None:
        NODES = pd.read_csv(RUN / "nodes.csv")
    m = (NODES.geom == geom) & (NODES.noise == noise) & np.isclose(NODES.d, d) & np.isclose(NODES.ratio, ratio)
    if seed is not None:
        m &= NODES.seed == seed
    return NODES[m]


def d_maps(f, mm, x, y, w=24, arrows=False):
    """True positions coloured by placement error; hub nodes ringed."""
    for j, (g, nz, t) in enumerate(MAPS):
        allq = nodes(g, nz); med = allq.err.median()
        sd = (allq.groupby("seed").err.median() - med).abs().idxmin(); q = nodes(g, nz, seed=sd)
        ax = mm(x + j * (w + 3), y + 5, w, w)
        if arrows:
            sub = q.sample(160, random_state=0)
            ax.scatter(q.x, q.y, s=0.8, c="#bbbbbb", lw=0)
            ax.quiver(sub.x, sub.y, sub.yx + q.x.mean() - sub.x, sub.yy + q.y.mean() - sub.y, sub.err, cmap=ERR_CMAP, clim=(0, 0.8),
                      angles="xy", scale_units="xy", scale=1, width=0.006, headwidth=3, headlength=3)
        else:
            o = np.argsort(q.err.values)
            ax.scatter(q.x.values[o], q.y.values[o], c=q.err.values[o], cmap=ERR_CMAP, vmin=0, vmax=0.8, s=2.2, lw=0, rasterized=True)
        if nz == "hub":
            top = q[top5(q)]
            ax.scatter(top.x, top.y, s=9, facecolor="none", edgecolor="k", lw=0.5)
        ax.add_patch(Circle((0, 0), 0.5, fill=False, lw=0.6)); ax.set_xlim(-0.56, 0.56); ax.set_ylim(-0.56, 0.56)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(t, fontsize=6.2, pad=1.5, linespacing=1.05)
        ax.text(0.5, -0.03, f"median {med:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=6.3)
    cax = mm(x + 3 * (w + 3) - 1, y + 8, 1.6, w - 6)
    cb = plt.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0, 0.8), ERR_CMAP), cax=cax)
    cb.set_label("placement error\n(disk radii)", fontsize=6, labelpad=1); cb.ax.tick_params(labelsize=5.5, length=1.5); cb.ax.minorticks_off()


def top5(q):
    return q.deg_false.rank(method="first", ascending=False) <= int(np.ceil(0.05 * len(q)))


def binned(ax, q, col, xcol, bins, ls="-", label=None):
    b = np.digitize(q[xcol], bins); rows = []
    for k in np.unique(b):
        z = q[b == k]
        if len(z) >= 15:
            rows.append((z[xcol].median(), z.err.median(), z.err.quantile(0.25), z.err.quantile(0.75)))
    r = np.array(rows)
    ax.plot(r[:, 0], r[:, 1], color=col, ls=ls, marker="o" if ls == "-" else "s", ms=2.2 if ls == "-" else 2.6,
            mec="k" if ls == "-" else col, mfc=col if ls == "-" else "white", mew=0.25 if ls == "-" else 0.7, lw=1.0, label=label)
    if ls == "-":
        ax.fill_between(r[:, 0], r[:, 2], np.minimum(r[:, 3], 1), color=col, alpha=0.15, lw=0)


def e_degree(f, mm, x, y, w=26, h=30):
    """Error against true degree (inhomogeneity) and against false edges at the node (concentrated noise)."""
    a1 = mm(x, y + 2, w, h); a2 = mm(x + w + 12, y + 2, w, h)
    inner = lambda q: q[np.hypot(q.x, q.y) < 0.4]                       # away from the rim (FINDINGS X-F, correction 2)
    binned(a1, inner(nodes("inhom", "uniform")), "#222222", "deg_true", np.geomspace(1, 600, 14), label="inhomogeneous")
    binned(a1, inner(nodes("disk", "uniform")), C_BASE, "deg_true", np.geomspace(1, 600, 14), ls=(0, (2.2, 1.6)), label="uniform density")
    a1.set_xscale("log"); a1.set_xlabel("true degree of node", labelpad=1)
    binned(a2, nodes("disk", "hub"), "#222222", "deg_false", np.geomspace(1, 600, 12), label="concentrated")
    binned(a2, nodes("disk", "uniform"), C_BASE, "deg_false", np.geomspace(1, 600, 12), ls=(0, (2.2, 1.6)), label="uniform")
    a2.set_xscale("log"); a2.set_xlabel("false edges at node", labelpad=1)
    for a in (a1, a2):
        a.set_ylim(0, 1.0); a.legend(loc="upper right", fontsize=5.6, handlelength=1.4, borderaxespad=0.3)
    a1.set_ylabel("error (disk radii)", labelpad=1); a2.set_yticklabels([]); a1.set_xlim(3, 150); a2.set_xlim(1, 60)
    return a1, a2


def e_needed(f, mm, x, y, w=60, h=32):
    """Dot plot: edge density needed for CPD >= 0.5, per condition and false-edge ratio."""
    ax = mm(x + 24, y + 2, w - 24, h)
    rows = [("Hard RGG", "XA", "disk", "hard", "uniform"), ("Soft RGG (cf. S2)", "XA", "disk", "gauss", "uniform"),
            ("Inhomogeneous", "XA", "inhom", "hard", "uniform"), ("Sphere (cf. S4)", "XA", "sphere", "hard", "uniform"),
            ("Concentrated FE", "XC", "disk", "hard", "hub")]
    for i, (lab, e, g, k, nz) in enumerate(rows):
        vals = []
        for c, r in enumerate((0.0, 0.1, 0.3)):
            v = K[(K.exp == e) & (K.geom == g) & (K.kernel == k) & (K.noise == nz) & np.isclose(K.ratio, r)]
            if len(v):
                vals.append(v.d_low.iloc[0]); ax.plot(v.d_low.iloc[0], i, "o", color=CPD[c], ms=3.6, mec="k", mew=0.3, zorder=3)
            elif r == 0.0:
                ax.plot(K[(K.exp == "XA") & (K.geom == "disk") & (K.kernel == "hard") & np.isclose(K.ratio, 0)].d_low.iloc[0], i, "o", mfc="none", mec=CPD[0], ms=3.6, mew=0.6, zorder=3)   # FE 0 = hard RGG (same graph)
        ax.plot([min(vals), max(vals)], [i, i], color="#bbbbbb", lw=0.8, zorder=1)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=6.3); ax.invert_yaxis()
    ax.yaxis.set_minor_locator(plt.NullLocator()); ax.set_xscale("log"); ax.set_xlim(0.007, 0.4)
    ax.set_xticks([0.01, 0.03, 0.1, 0.3]); ax.set_xticklabels(["0.01", "0.03", "0.1", "0.3"])
    ax.set_xlabel("$D$ needed for CPD ≥ 0.5 (log)", labelpad=1); ax.set_ylim(len(rows) - 0.5, -0.5)
    for c, r in enumerate((0.0, 0.1, 0.3)):
        ax.text(0.30 + c * 0.25, 1.03, f"FE {r:g}", color=CPD[c], fontsize=6, fontweight="bold", transform=ax.transAxes, ha="center")
    return ax


def DE1():   # maps + error vs degree
    f, mm = fig(174, 48); letter(f, 1, 1, "d"); d_maps(f, mm, 4, 1); letter(f, 98, 1, "e"); e_degree(f, mm, 107, 4); save(f, "DE1_maps_degree")


def DE2():   # maps + needed-density dot plot
    f, mm = fig(174, 48); letter(f, 1, 1, "d"); d_maps(f, mm, 4, 1); letter(f, 100, 1, "e"); e_needed(f, mm, 104, 4, w=68); save(f, "DE2_maps_needed")


def DE3():   # displacement arrows + error vs degree
    f, mm = fig(174, 48); letter(f, 1, 1, "d"); d_maps(f, mm, 4, 1, arrows=True); letter(f, 98, 1, "e"); e_degree(f, mm, 107, 4)
    save(f, "DE3_arrows_degree")


def DE4():   # error vs degree + needed-density dot plot (no maps)
    f, mm = fig(174, 44); letter(f, 1, 1, "d"); e_degree(f, mm, 12, 3, w=32); letter(f, 98, 1, "e"); e_needed(f, mm, 104, 3, w=68)
    save(f, "DE4_degree_needed")


ALL.update(DE1=DE1, DE2=DE2, DE3=DE3, DE4=DE4)

if __name__ == "__main__":
    for k in (sys.argv[1:] or ALL):
        ALL[k]()
