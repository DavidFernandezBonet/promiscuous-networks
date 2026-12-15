"""Supplementary figure: three stressors beyond the hard RGG (density inhomogeneity, sphere, concentrated false edges),
rebuilt 27 Nov to the print standard v2 (knowledge/figure_standard.md) after David's comments on S6-new: much less text,
less empty space, and the false-edge ratio key must not give one number two colours.
Same data and helpers as the 17 Nov version (paper/figures/fig6_stories/candidates.py, F() / "S6"; data
runs/2026-11-10_fig6_stories: curves.csv, nodes.csv). Removed text (italic answers, callout, bottom sentence) goes
to the caption; the numbers it quoted are written to <stem>_numbers.txt.

    PYTHONPATH=. .venv/bin/python paper/figures/figS_stressors.py --out runs/2026-11-27_supp_s5
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="runs/2026-11-27_supp_s5")
ap.add_argument("--stem", default="figS_stressors_b")
ap.add_argument("--science", action="store_true", help="SciencePlots 'science' tick look (David 27 Nov): boxed axes, "
                "inward ticks on all four sides, minor ticks; fonts stay Arial (the package itself is not used)")
a = ap.parse_args()
OUT = ROOT / a.out
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "paper/figures/fig6_stories"))
_argv = sys.argv; sys.argv = ["candidates.py"]
import candidates as CA  # noqa: E402  (reads runs/2026-11-10_fig6_stories, sets May rcParams that are overridden below)
sys.argv = _argv

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "mathtext.fontset": "custom",
    "mathtext.rm": "Arial", "mathtext.it": "Arial", "mathtext.default": "regular", "pdf.fonttype": 42,
    "font.size": 7, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "text.color": "k", "axes.labelcolor": "k", "xtick.color": "k", "ytick.color": "k",
    "xtick.direction": "out", "ytick.direction": "out", "xtick.top": False, "ytick.right": False,
    "xtick.minor.visible": False, "ytick.minor.visible": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5})

if a.science:   # values of scienceplots/styles/science.mplstyle (ticks and spines only)
    plt.rcParams.update({"xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                         "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.major.size": 3,
                         "ytick.major.size": 3, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.5,
                         "ytick.minor.width": 0.5, "axes.spines.top": True, "axes.spines.right": True,
                         "axes.linewidth": 0.5, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5})

W, H = 170, 166
f, mm = CA.fig(W, H)
L = lambda x, y, s: f.text(x / W, 1 - y / H, s, fontsize=10, fontweight="bold", va="top")
T = lambda x, y, s, **k: f.text(x / W, 1 - y / H, s, fontsize=k.pop("fs", 8), **{"va": "top", **k})
KNN, CPD = CA.KNN, CA.CPD
RATIOS = (0.0, 0.1, 0.3)
DASH, DOT = (0, (2.2, 1.6)), (0, (0.8, 1.2))
NUM = []
SOLID = dict(color="k", lw=1.0, marker="o", ms=2.2, mec="k")
LEG = dict(frameon=False, fontsize=7, handlelength=2.2, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.25)


def axes_style(ax, lab, xlabel):
    ax.set_xlim(0, 1); ax.set_ylim(-0.02, 1.04)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_ylabel(lab, labelpad=1)
    if xlabel:
        ax.set_xlabel("edge density D", labelpad=1)
    else:
        ax.set_xticklabels([])


def line_key(ax, labels):
    """Row legend in the row's own words: solid = the stressor, dashed = the uniform hard-RGG disk, dotted = control."""
    hs = [Line2D([], [], **SOLID), Line2D([], [], color="k", lw=0.9, ls=DASH), Line2D([], [], color="k", lw=0.9, ls=DOT)]
    ax.legend(hs[:len(labels)], labels, loc="lower center", bbox_to_anchor=(0.42 if len(labels) == 2 else 0.56, 0), **LEG)


def curve_pair(y, sel, last, labels):
    """KNN and CPD against D: solid = stressor, dashed = hard RGG on the uniform disk; shade = share of false edges."""
    base = dict(exp="XA", geom="disk", kernel="hard")
    for i, (metric, cols, lab) in enumerate((("knn", KNN, "KNN"), ("cpd", CPD, "CPD"))):
        ax = mm(44 + i * 65, y, 56, 30)
        for k, r in enumerate(RATIOS):
            ga, gb = CA.curve(ratio=r, **sel), CA.curve(ratio=r, **base)
            CA.plot_curve(ax, ga, metric, cols[k], band=False)          # David 27 Nov: no spread bands in A-C
            ax.plot(gb.d, gb[metric], color=cols[k], ls=DASH, lw=0.9)
        axes_style(ax, lab, last)
        if i == 0:
            line_key(ax, labels)


# ---- shade key, one per column (each number has one colour in its column): share of false edges among all edges
for i, (cols, x0) in enumerate(((KNN, 44), (CPD, 109))):
    hs = [Line2D([], [], color=c, lw=1.2, marker="o", ms=2.6, mec="k", mew=0.25) for c in cols]
    T(x0, 3, "false edges", fs=7, va="center")
    f.legend(hs, ["0%", "10%", "30%"], ncol=3, loc="center left", bbox_to_anchor=((x0 + 13) / W, 1 - 3 / H),
             columnspacing=1.0, **{**LEG, "borderaxespad": 0})

# ---- A, B: density inhomogeneity, sphere
ROWS = [("A", "Inhomogeneous density", "inhom", dict(exp="XA", geom="inhom", kernel="hard"), ["inhomogeneous", "uniform density"]),
        ("B", "Sphere", "sphere", dict(exp="XA", geom="sphere", kernel="hard"), ["sphere", "flat disk"])]
for r_i, (lt, title, kind, sel, labels) in enumerate(ROWS):
    y = 10 + r_i * 36
    L(1, y - 2, lt); T(8, y - 1.6, title)
    CA.icon(mm(6, y + 5, 25, 25), kind)
    curve_pair(y, sel, False, labels)

# ---- C: concentrated false edges (30%) against uniform ones; control: false edges placed just beyond the range r
y = 82
L(1, y - 2, "C"); T(8, y - 1.6, "Concentrated false edges")
for j, (nz, t) in enumerate((("uniform", "uniform"), ("hub", "concentrated"))):
    CA.noise_icon(mm(2 + j * 17, y + 8, 14, 14), nz)
    T(9 + j * 17, y + 23, t, fs=7, ha="center")
for i, (metric, cols, lab) in enumerate((("knn", KNN, "KNN"), ("cpd", CPD, "CPD"))):
    ax = mm(44 + i * 65, y, 56, 30)
    u = CA.curve(exp="XA", geom="disk", kernel="hard", noise="uniform", ratio=0.3)
    h = CA.curve(exp="XC", kernel="hard", noise="hub", ratio=0.3)
    tl = CA.curve(exp="XC", kernel="hard", noise="tail", ratio=0.3)
    CA.plot_curve(ax, h, metric, cols[2], band=False)
    ax.plot(u.d, u[metric], color=cols[2], ls=DASH, lw=0.9)
    ax.plot(tl.d, tl[metric], color=cols[2], ls=DOT, lw=0.9)
    axes_style(ax, lab, True)
    if i == 0:
        line_key(ax, ["concentrated", "uniform", "just longer than true edges"])
    dd = np.intersect1d(np.round(h.d, 3), np.round(u.d, 3))
    gap = np.median([h[np.isclose(h.d, x)][metric].iloc[0] - u[np.isclose(u.d, x)][metric].iloc[0] for x in dd])
    NUM.append(f"C {lab}: concentrated minus uniform at FE 0.3, median over shared D: {gap:+.2f}")

# ---- D: each node at its true position, coloured by its placement error (D 0.1, 10% false edges)
y = 122
L(1, y - 2, "D"); T(8, y - 1.6, "Placement error of each node")
for j, (g, nz, t) in enumerate(CA.MAPS):
    allq = CA.nodes(g, nz); med = allq.err.median()
    sd = (allq.groupby("seed").err.median() - med).abs().idxmin(); q = CA.nodes(g, nz, seed=sd)
    ax = mm(6 + j * 27, y + 8, 24, 24)
    o = np.argsort(q.err.values)
    ax.scatter(q.x.values[o], q.y.values[o], c=q.err.values[o], cmap=CA.ERR_CMAP, vmin=0, vmax=0.8, s=1.8, lw=0,
               rasterized=True)
    if nz == "hub":
        top = q[CA.top5(q)]
        ax.scatter(top.x, top.y, s=8, facecolor="none", edgecolor="k", lw=0.5)
    ax.add_patch(Circle((0, 0), 0.5, fill=False, lw=0.6)); ax.set_xlim(-0.56, 0.56); ax.set_ylim(-0.56, 0.56)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title({"Hard RGG": "Uniform", "Concentrated FE": "Concentrated false edges"}.get(t, t), fontsize=7, pad=2)
    ax.text(0.5, -0.03, f"median {med:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=7)
    if nz == "hub":   # what the rings are
        ax.scatter([0.12], [-0.22], s=8, facecolor="none", edgecolor="k", lw=0.5, transform=ax.transAxes, clip_on=False)
        ax.text(0.2, -0.22, "most false edges", transform=ax.transAxes, va="center", fontsize=7)
    NUM.append(f"D {t}: median placement error {med:.2f} (seed {sd})")
cax = mm(88, y + 10, 1.6, 20)
cb = plt.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0, 0.8), CA.ERR_CMAP), cax=cax)
cb.set_ticks([0, 0.4, 0.8], labels=["0", "0.4", "0.8"]); cb.ax.tick_params(labelsize=7, length=1.5, width=0.5)
cb.outline.set_linewidth(0.5); cb.set_label("placement error", fontsize=7, labelpad=1)

# ---- E: placement error against the node's true degree (inhomogeneous) and its false edges (concentrated)
L(103, y - 2, "E")   # David 27 Nov: no title; only the stressor curves (the uniform ones span a few degree bins only)
a1, a2 = mm(113, y + 8, 24, 24), mm(143, y + 8, 24, 24)
inner = lambda q: q[np.hypot(q.x, q.y) < 0.4]          # away from the rim (FINDINGS X-F, correction 2)
MIN_N = 15


def merged_bins(q, col, edges):
    """Log bins; a bin with fewer than MIN_N nodes is merged into its neighbour (toward the middle) instead of being
    dropped (David 27 Nov: the old rule hid the 13 nodes carrying the most concentrated false edges)."""
    groups = [g for g in (q[(q[col] >= lo) & (q[col] < hi)] for lo, hi in zip(edges[:-1], edges[1:])) if len(g)]
    while len(groups) > 1 and min(len(g) for g in groups) < MIN_N:
        i = min(range(len(groups)), key=lambda k: len(groups[k]))
        j = i + 1 if i < len(groups) / 2 else i - 1
        a_, b_ = sorted((i, j)); groups[a_:b_ + 1] = [pd.concat([groups[a_], groups[b_]])]
    return groups


def e_curve(ax, q, col, edges, tag):
    gs = merged_bins(q, col, edges)
    r = np.array([(g[col].median(), g.err.median(), g.err.quantile(0.25), g.err.quantile(0.75), len(g)) for g in gs])
    ax.fill_between(r[:, 0], r[:, 2], np.minimum(r[:, 3], 1), color="k", alpha=0.15, lw=0)
    ax.plot(r[:, 0], r[:, 1], color="k", lw=1.0, marker="o", ms=2.2)
    NUM.append(f"E {tag}: " + "; ".join(f"x {x:g} err {m:.2f} (n {int(n)})" for x, m, _, _, n in r))


def e_reference(ax, q, x_text, ha, tag, below=False):
    """The uniform case as one number: dashed line at its median placement error."""
    m = q.err.median()
    ax.axhline(m, color="k", lw=0.75, ls=DASH, zorder=1)
    ax.text(x_text, m - 0.03 if below else m + 0.03, "uniform", fontsize=7, ha=ha, va="top" if below else "bottom",
            transform=ax.get_yaxis_transform())
    NUM.append(f"E {tag} uniform reference: median {m:.2f} (n {len(q)})")


e_curve(a1, inner(CA.nodes("inhom", "uniform")), "local", np.array([0, 2, 5, 10, 15, 20, 25, 30, 40, 50, 70]), "inhomogeneous, local density (nodes within 0.05)")   # David 27 Nov: local density, not true degree (rho 0.93)
e_reference(a1, inner(CA.nodes("disk", "uniform")), 0.96, "right", "left", below=True)
hub = CA.nodes("disk", "hub")
e_curve(a2, hub[hub.deg_false >= 1], "deg_false", np.geomspace(1, 600, 12), "concentrated, false edges (>= 1)")
e_reference(a2, CA.nodes("disk", "uniform"), 0.96, "right", "right")
for ax, xl, lim, tk, lg in ((a1, "local density", (0, 60), [0, 20, 40, 60], False), (a2, "false edges on node", (1, 200), [1, 10, 100], True)):
    if lg:
        ax.set_xscale("log")
    ax.set_xlim(*lim)
    if not a.science:
        ax.minorticks_off()
    ax.set_xticks(tk, [str(t) for t in tk]); ax.set_xlabel(xl, labelpad=1)
    ax.set_ylim(0, 1.02); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
a1.set_ylabel("placement error", labelpad=1); a2.set_yticklabels([])
a1.set_title("Inhomogeneous", fontsize=8, pad=3.5); a2.set_title("Concentrated", fontsize=8, pad=3.5)

for ext in ("pdf", "png"):
    f.savefig(OUT / f"{a.stem}.{ext}", dpi=300)
(OUT / f"{a.stem}_numbers.txt").write_text("\n".join(NUM) + "\n")
print("\n".join(NUM))
