"""Paper Fig 2: dense graphs reconstruct although hop distances collapse (final, 29 Oct).

Base: v2 2A_dnafix (David's pick). Changes (paper_plan/FEEDBACK.md, Fig 2 + G1-G9):
  - one shared position set for the four example graphs, so the ground truth is drawn once;
  - spiral pattern (paper/figures/patterns.py) instead of the DNA image;
  - nodes linked to every other node ("linked to all", runs/2026-10-29_fig6_theory/FINDINGS.md §2) drawn in red in
    the graphs and reconstructions, and their share as a curve in d: near-complete graphs fail because these central
    nodes cannot be placed, while the other nodes keep CPD ~0.98;
  - CPD/KNN as plain small numbers; 80 densities x 10 seeds for the curves; whole-graph scoring (LCC < 50% -> 0).

Inputs (results files only; written by scripts/fig2_final_compute.py, SPEC runs/2026-10-29_fig2_final/SPEC.md):
  runs/2026-10-29_fig2_final/results.csv    d  (one row per graph)
  runs/2026-10-29_fig2_final/examples.npz   a-c (shared positions, adjacency, hops, reconstructions)
  runs/2026-10-29_fig2_final/examples.csv   c  (example scores)
Outputs: runs/2026-10-29_fig2_final/fig2.{png,pdf} (rows = regimes), fig2_alt.{png,pdf} (columns = regimes),
  fig2_alt_v2.{png,pdf} (2-E, David 17 Nov: fig2_alt without grid lines and R2, accuracy names, no reconstruction of the disconnected graph),
  fig2_v3 / fig2_v4.{png,pdf} (2-F / 2-G, David 25 Nov, see layout_v3),
  fig2_dense_numbers.txt; paper/source_data/fig2_{a,b,c,d}.csv
  (run_all.py --only fig2_dense runs it with --out <out>/fig2_dense --source-data <out>/source_data).
  .venv/bin/python paper/figures/fig2_dense.py [--out DIR] [--source-data DIR]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle
from scipy.spatial.distance import pdist

try:
    os.nice(19)
except OSError:
    pass
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from patterns import spiral_mask, SPIRAL_DARK, SPIRAL_LIGHT  # noqa: E402

RUN = ROOT / "runs/2026-10-29_fig2_final"
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(RUN))
ap.add_argument("--source-data", default=str(ROOT / "paper/source_data"))
ap.add_argument("--only", nargs="*", default=None, help="build only these figures (e.g. fig2_v3 fig2_v4)")
args = ap.parse_args()
OUT, SRC = Path(args.out), Path(args.source_data)
OUT.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)

# ---- May style (as paper/figures/fig7_slidetags.py) ----
matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "lines.linewidth": 1.0, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
})
# bold single words inside italic notes (2-P): mathtext \bf in the same sans family, bold italic
matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.bf": "sans:italic:bold", "mathtext.it": "sans:italic",
                            "mathtext.rm": "sans"})
C_CPD, C_KNN, C_GREY, C_HOP = "#009ADE", "#F28522", "#7a7a7a", "#a8a8a8"
C_SAT_D, C_SAT_L = "#C0281B", "#F3B9AE"     # linked to all: dark (spiral band) / light (rest)
NODE_C, EDGE_C = "#3a3a3a", "#000000"
MM = 1 / 25.4
LIM = 0.53
REGIMES = [(0.005, "Disconnected"), (0.03, "Proximity"), (0.7, "Dense"), (0.95, "Near-complete")]
SPIRAL_W = 0.42
LCC_RULE = 0.5

# ------------------------------------------------------------------ data
R = pd.read_csv(RUN / "results.csv")
g = R.groupby("d_true")
T = pd.DataFrame({f"{c}{s}": f(g[c]) for c in ["cpd", "knn", "r2_hop_true", "frac_hop_le2", "sat_share", "cpd_nonsat", "lcc_frac"]
                  for s, f in (("", lambda x: x.median()), ("_q25", lambda x: x.quantile(.25)), ("_q75", lambda x: x.quantile(.75)))})
T["n_seeds"] = g.size(); T["n_conn"] = g.lcc_frac.apply(lambda x: (x == 1).sum())
for c in ("r2_hop_true", "frac_hop_le2"):   # defined only on connected graphs
    T.loc[T.n_conn < T.n_seeds / 2, [c, c + "_q25", c + "_q75"]] = np.nan
T.loc[T.sat_share_q75 == 0, ["cpd_nonsat", "cpd_nonsat_q25", "cpd_nonsat_q75"]] = np.nan   # 'rest' = all nodes there

Z = np.load(RUN / "examples.npz")
X = Z["X"]; n = len(X)
iu = np.triu_indices(n, 1)
EUC = pdist(X)                       # same pair order as np.triu_indices
EXS = pd.read_csv(RUN / "examples.csv").set_index("d_true")
SPI = spiral_mask(X, width=SPIRAL_W)


def align(Y, Xr):
    """Procrustes rotation/reflection + translation onto Xr, RMS size matched (as v2_common.align)."""
    Yc, Xc = Y - Y.mean(0), Xr - Xr.mean(0)
    U, _, Vt = np.linalg.svd(Yc.T @ Xc)
    return np.sqrt((Xc ** 2).sum() / (Yc ** 2).sum()) * Yc @ (U @ Vt) + Xr.mean(0)


def ex(d):
    A = np.zeros((n, n), np.uint8)
    A[iu] = np.unpackbits(Z[f"A_{d:g}"])[:len(iu[0])]
    A = A | A.T
    r = EXS.loc[d]
    return dict(d=d, A=A, Y=align(Z[f"Y_{d:g}"], X), sat=Z[f"sat_{d:g}"].astype(bool), hops=Z[f"hops_{d:g}"],
                cpd=float(r.cpd), knn=float(r.knn), row=r)


EX = {d: ex(d) for d, _ in REGIMES}


def node_colours(sat):
    c = np.tile(to_rgb(SPIRAL_LIGHT), (n, 1)); c[SPI] = to_rgb(SPIRAL_DARK)
    c[sat & ~SPI] = to_rgb(C_SAT_L); c[sat & SPI] = to_rgb(C_SAT_D)
    return c


# ------------------------------------------------------------------ drawing
def disc(ax, ring=True, r=0.515):
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM)
    if ring:
        ax.add_patch(Circle((0, 0), r, fill=False, lw=0.5, ec="#b8b8b8", zorder=0))


def cloud(ax, P, sat, s_dark=2.6, s_light=1.0):
    c = node_colours(sat)
    light = ~SPI
    ax.scatter(*P[light].T, s=s_light, c=c[light], lw=0, zorder=2, rasterized=True)
    ax.scatter(*P[~light].T, s=s_dark, c=c[~light], lw=0, zorder=3, rasterized=True)


def graph(ax, e, max_edges=40000, seed=1):
    i, j = np.nonzero(np.triu(e["A"], 1))
    m = len(i)
    if m > max_edges:
        pick = np.random.default_rng(seed).choice(m, max_edges, replace=False); i, j = i[pick], j[pick]
    alpha = float(np.clip(3.0 / np.sqrt(max(m, 1)), 0.01, 0.7))
    ax.add_collection(LineCollection(np.stack([X[i], X[j]], 1), colors=EDGE_C, lw=0.2, alpha=alpha, zorder=1, rasterized=True))
    c = np.tile(to_rgb(NODE_C), (n, 1)); c[e["sat"]] = to_rgb(C_SAT_D)
    ax.scatter(*X.T, s=1.0, c=c, lw=0, zorder=2, rasterized=True)
    disc(ax)
    return m


HOP_YB = np.linspace(0, 1, 41)


def hop_hist(e):
    h = e["hops"]
    hmax = int(h.max())
    Hh = np.zeros((40, hmax)); share = np.zeros(hmax)
    for k in range(1, hmax + 1):
        c, _ = np.histogram(EUC[h == k], HOP_YB)
        share[k - 1] = (h == k).mean()
        if c.sum():
            Hh[:, k - 1] = c / c.max()
    return Hh, share, hmax


def hop_density(ax, e, xlabel=False, ylabel=False):
    Hh, share, hmax = hop_hist(e)
    ax.imshow(np.ma.masked_where(Hh == 0, Hh), origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=1.4,
              extent=[0.5, hmax + 0.5, 0, 1], interpolation="nearest")
    ax.set_xlim(0.5, max(hmax, 2) + 0.5); ax.set_ylim(0, 1)
    ax.set_xticks([1, 2] if hmax <= 3 else [1, hmax]); ax.set_yticks([0, 1])
    if hmax <= 3:   # share of pairs at each hop count
        for k in range(1, hmax + 1):
            ax.text(k, 1.03, f"{100 * share[k - 1]:.0f}%", ha="center", va="bottom", fontsize=6, color="#333333")
    if xlabel:
        ax.set_xlabel("Hops", labelpad=1)
    if ylabel:
        ax.set_ylabel("Distance", labelpad=1)


def metrics(ax, e, y=-0.04):
    ax.text(0.5, y, f"CPD {e['cpd']:.2f}   KNN {e['knn']:.2f}", transform=ax.transAxes, ha="center", va="top",
            fontsize=6, color="#333333")


def icon(ax, kind, npts=22, seed=3, lw=0.45, s=5):
    rng = np.random.default_rng(seed)
    r = 0.46 * np.sqrt(rng.random(npts)); a = 2 * np.pi * rng.random(npts)
    P = np.column_stack([r * np.cos(a), r * np.sin(a)])
    rad = {0.005: 0.13, 0.03: 0.27, 0.7: 0.62, 0.95: 2.0}[kind]
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    i, j = np.nonzero(np.triu(D <= rad, 1))
    al = {0.005: 0.9, 0.03: 0.8, 0.7: 0.35, 0.95: 0.3}[kind]
    ax.add_collection(LineCollection(np.stack([P[i], P[j]], 1), colors=EDGE_C, lw=lw, alpha=al))
    ax.scatter(*P.T, s=s, c=NODE_C, lw=0, zorder=3)
    disc(ax, r=0.5)


def band(ax, col, color, lw=1.0, alpha=0.3, zorder=3, **kw):
    x, y = T.index.values, T[col].values
    ok = ~np.isnan(y)
    if alpha > 0:
        ax.fill_between(x[ok], T[col + "_q25"].values[ok], T[col + "_q75"].values[ok], color=color, alpha=alpha, lw=0, zorder=zorder - 1)
    ax.plot(x[ok], y[ok], color=color, lw=lw, zorder=zorder, **kw)


def curves(fig, ax, icon_size_mm=9.0, W=174.0, H=200.0, v2=False):
    ax.set_xscale("logit")
    ax.set_xlim(0.0028, 0.992); ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
    tk = (0.003, 0.01, 0.1, 0.5, 0.9, 0.99)
    ax.set_xticks(tk); ax.set_xticklabels([f"{t:g}" for t in tk]); ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Edge density"); ax.set_ylabel("Score")
    if not v2:                       # v2 (David, 17 Nov): no grid lines, no R2 curve
        ax.axhline(0.5, color="#e4e4e4", lw=0.4, zorder=0)
    band(ax, "frac_hop_le2", C_HOP, lw=0.9, alpha=0, ls=(0, (2, 1.5)))
    if not v2:
        band(ax, "r2_hop_true", C_GREY, lw=0.9, alpha=0.25)
    band(ax, "sat_share", C_SAT_D, lw=0.9, alpha=0.25)
    band(ax, "cpd_nonsat", C_CPD, lw=0.8, alpha=0, ls=(0, (3, 1.5)))
    band(ax, "knn", C_KNN, lw=1.0, alpha=0.3)
    band(ax, "cpd", C_CPD, lw=1.3, alpha=0.3, zorder=5)
    lab = dict(fontsize=6, va="center", ha="left", transform=ax.get_yaxis_transform() if False else ax.transData)
    xe = 0.993
    last = T.iloc[-1]
    ys = {"CPD": last.cpd, "KNN": last.knn, "R²": last.r2_hop_true, "Linked to all": last.sat_share,
          "CPD, other nodes": last.cpd_nonsat, "≤ 2 hops": last.frac_hop_le2}
    cols = {"CPD": C_CPD, "KNN": C_KNN, "R²": C_GREY, "Linked to all": C_SAT_D, "CPD, other nodes": C_CPD, "≤ 2 hops": C_HOP}
    if v2:                           # v2: no R2; "local accuracy (KNN)" / "global accuracy (CPD)" (David, 17 Nov)
        ren = {"CPD": "Global accuracy (CPD)", "KNN": "Local accuracy (KNN)", "CPD, other nodes": "Global accuracy, other nodes"}
        ys = {ren.get(k, k): v for k, v in ys.items() if k != "R²"}
        cols = {ren.get(k, k): v for k, v in cols.items() if k != "R²"}
    # spread labels so they do not overlap (min gap 0.075)
    order = sorted(ys, key=lambda k: ys[k])
    pos, prev = {}, -1
    for k in order:
        pos[k] = max(ys[k], prev + 0.075); prev = pos[k]
    shift = max(0, prev - 1.02)
    for k in order:
        ax.text(xe, pos[k] - shift if pos[k] - shift > ys[k] - 0.2 else pos[k], " " + k, color=cols[k], clip_on=False, **lab)
    for d, _ in REGIMES:
        if not v2:
            ax.axvline(d, color="#d0d0d0", lw=0.4, zorder=0)
        xf = fig.transFigure.inverted().transform(ax.transData.transform((d, 1.04)))
        w, h = icon_size_mm / W, icon_size_mm / H
        icon(fig.add_axes([xf[0] - w / 2, xf[1] + 0.003, w, h]), d, s=2.5, lw=0.3)


def letter(fig, x_mm, y_mm, s, W, H):
    fig.text(x_mm / W, 1 - y_mm / H, s.upper(), fontsize=13, fontweight="bold", va="top", ha="left")   # bold capitals (Cell Press)


# ------------------------------------------------------------------ layout 1: rows = regimes (as v2 2A)
def layout_rows():
    W, H = 174.0, 196.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    mm = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    size, top, gap = 27, 11, 30
    cg, ch, cr, ct = 24, 64, 104, 140
    for r, (d, name) in enumerate(REGIMES):
        e, y = EX[d], top + r * gap
        ia = mm(6, y + 6, 12, 12); icon(ia, d)
        ia.text(0.5, -0.15, name, transform=ia.transAxes, ha="center", va="top", fontsize=7)
        graph(mm(cg, y, size, size), e)
        hop_density(mm(ch + 2, y + 4, 26, 20), e, xlabel=r == 3, ylabel=r == 1)
        ar = mm(cr, y, size, size); cloud(ar, e["Y"], e["sat"]); disc(ar, ring=False); metrics(ar, e)
    # ground truth once, centred on the four rows
    yg = top + 1.5 * gap - 2
    ag = mm(ct, yg - 2, 30, 30); cloud(ag, X, np.zeros(n, bool), s_dark=3.0, s_light=1.2); disc(ag)
    ag.text(0.5, 1.04, "Ground truth", transform=ag.transAxes, ha="center", va="bottom", fontsize=7)
    # key for the red nodes
    kx = mm(ct + 1, yg + 32, 30, 8); kx.axis("off"); kx.set_xlim(0, 1); kx.set_ylim(0, 1)
    kx.scatter([0.05], [0.5], s=9, c=C_SAT_D, lw=0); kx.text(0.13, 0.5, "Linked to all nodes", va="center", fontsize=6)
    for s, x, t, xc in (("a", 18, "Graph", cg + size / 2), ("b", 58, "Hops vs distance", ch + 15), ("c", 98, "Reconstruction", cr + size / 2)):
        letter(fig, x, top - 8.5, s, W, H)
        fig.text(xc / W, 1 - (top - 5.2) / H, t, ha="center", va="center", fontsize=7)
    ax = mm(24, 153, 120, 34)
    curves(fig, ax, W=W, H=H)
    letter(fig, 3, 140.5, "d", W, H)
    return fig


# ------------------------------------------------------------------ layout 2: columns = regimes
def layout_cols(v2=False):
    W, H = 174.0, 172.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    mm = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    x0, pitch, size, yt = 42, 33, 28, 9
    yg, yh, yr = yt + 10, yt + 46, yt + 74
    for c, (d, name) in enumerate(REGIMES):
        e, x = EX[d], x0 + c * pitch
        ia = mm(x + size / 2 - 4, yt - 1, 8, 8); icon(ia, d, s=3, lw=0.35)
        fig.text((x + size / 2) / W, 1 - (yt + 8.2) / H, name, ha="center", va="center", fontsize=7)
        graph(mm(x, yg, size, size), e)
        hop_density(mm(x + 3, yh, size - 3, 18), e, xlabel=True, ylabel=c == 0)
        ar = mm(x, yr, size, size)
        if v2 and e["row"].lcc_frac < LCC_RULE:   # v2: no reconstruction of a graph that falls apart (David, 17 Nov)
            disc(ar, ring=True)
            ar.text(0.5, 0.5, f"No reconstruction:\nthe largest piece holds\n{int(e['row'].n_lcc)} of {n} nodes", transform=ar.transAxes,
                    ha="center", va="center", fontsize=6, color="#555555", linespacing=1.3)
        else:
            cloud(ar, e["Y"], e["sat"]); disc(ar, ring=False); metrics(ar, e)
    ag = mm(5, yr, size, size); cloud(ag, X, np.zeros(n, bool), s_dark=3.0, s_light=1.2); disc(ag)
    ag.text(0.5, -0.04, "Ground truth", transform=ag.transAxes, ha="center", va="top", fontsize=7)
    kx = mm(4, yg + size / 2 + 5, 34, 6); kx.axis("off"); kx.set_xlim(0, 1); kx.set_ylim(0, 1)
    kx.scatter([0.06], [0.5], s=9, c=C_SAT_D, lw=0); kx.text(0.14, 0.5, "Linked to all nodes", va="center", fontsize=6)
    letter(fig, 34, yg - 1.5, "a", W, H); letter(fig, 34, yh - 4, "b", W, H); letter(fig, 1, yr - 3, "c", W, H)
    fig.text(20 / W, 1 - (yg + size / 2) / H, "Graph", ha="center", va="center", fontsize=7)
    fig.text(20 / W, 1 - (yh + 9) / H, "Hops vs distance", ha="center", va="center", fontsize=7)
    ax = mm(24, yr + 47, 108 if v2 else 120, 32)     # v2: room for the longer accuracy labels
    curves(fig, ax, icon_size_mm=8, W=W, H=H, v2=v2)
    letter(fig, 3, yr + 35, "d", W, H)
    return fig


# ------------------------------------------------------------------ layout 3 (David, 25 Nov): 2-F / 2-G
# Changes from 2-E: smaller (H 2-E 172 mm -> ~148 mm); panel letters all at the left edge, on the first line of their
# panel; no row labels ("Graph", "Hops vs distance") and no legend; icons with 10 nodes so Dense (no long edges) and
# Near-complete (every pair) differ, plus the edge density under each name; panel B as crisp violins (vector), axes
# "Euclidean distance" / "Network distance (hops)"; panel C: a cross on the disconnected graph; no red/pink
# 'linked to all' nodes in A and C; panel D: no 'other nodes' curve, the <= 2 hops curve from the left edge (it is a
# share of all pairs, unreachable pairs counted as > 2 hops, so it is defined on disconnected graphs too), the four
# example densities marked by name on top instead of a second row of icons, the 'linked to all' share in dark grey.
# gt_col=True (2-F): ground truth in the left column of row C. gt_col=False (2-G): no ground-truth disc; the nodes of
# the graphs in A are coloured by the spiral, the four columns use the full width.
C_LINK = "#4d4d4d"
LE2 = R.groupby("d_true").frac_hop_le2.median()      # unmasked (see above)


def icon3(ax, kind, seed=1):
    """12 nodes on a jittered hexagonal pattern: few edges / short edges only / most edges but no long ones / all."""
    P = np.array([(0, 0)] + [(0.22 * np.cos(t), 0.22 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 6, endpoint=False) + 0.3]
                 + [(0.4 * np.cos(t), 0.4 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 5, endpoint=False) + 0.9])
    P = P + np.random.default_rng(seed).normal(0, 0.03, P.shape)
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    rad = {0.005: 0.17, 0.03: 0.27, 0.7: 0.45, 0.95: 9.0, 0.98: 9.0}[kind]
    i, j = np.nonzero(np.triu(D <= rad, 1))
    ax.add_collection(LineCollection(np.stack([P[i], P[j]], 1), colors=EDGE_C, lw=0.35, alpha=0.8))
    ax.scatter(*P.T, s=3.0, c=NODE_C, lw=0, zorder=3)
    disc(ax, r=0.5)


def graph3(ax, e, spiral=False, max_edges=40000, seed=1):
    i, j = np.nonzero(np.triu(e["A"], 1))
    m = len(i)
    if m > max_edges:
        pick = np.random.default_rng(seed).choice(m, max_edges, replace=False); i, j = i[pick], j[pick]
    alpha = float(np.clip(3.0 / np.sqrt(max(m, 1)), 0.01, 0.7))
    ax.add_collection(LineCollection(np.stack([X[i], X[j]], 1), colors=EDGE_C, lw=0.2, alpha=alpha, zorder=1, rasterized=True))
    if spiral:
        cloud(ax, X, np.zeros(n, bool), s_dark=1.6, s_light=0.8)
    else:
        ax.scatter(*X.T, s=1.0, c=NODE_C, lw=0, zorder=2, rasterized=True)
    disc(ax)


def hop_violins(ax, e, ylabel=False):
    h = e["hops"]; hmax = int(h.max())
    ks = [k for k in range(1, hmax + 1) if (h == k).any()]
    data = [EUC[h == k] for k in ks]
    vp = ax.violinplot(data, positions=ks, widths=0.85, showextrema=False, bw_method=0.25)
    for b in vp["bodies"]:
        b.set_facecolor("#6b6b6b"); b.set_edgecolor("none"); b.set_alpha(1.0)
    ax.set_xlim(0.4, max(hmax, 2) + 0.6); ax.set_ylim(0, 1.0)
    ax.set_xticks([1, 2] if hmax <= 3 else [1, hmax]); ax.set_yticks([0, 1])
    if hmax <= 3:
        for k in ks:
            ax.text(k, 1.02, f"{100 * (h == k).mean():.0f}%", ha="center", va="bottom", fontsize=5.5, color="#555555")
    if ylabel:
        ax.set_ylabel("Euclidean\ndistance", labelpad=1, linespacing=1.0)


def curves3(ax):
    ax.set_xscale("logit")
    ax.set_xlim(0.0028, 0.992); ax.set_ylim(0, 1.03)
    ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
    tk = (0.003, 0.01, 0.1, 0.5, 0.9, 0.99)
    ax.set_xticks(tk); ax.set_xticklabels([f"{t:g}" for t in tk]); ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Edge density", labelpad=2); ax.set_ylabel("Score / share", labelpad=2)
    ax.plot(LE2.index, LE2.values, color=C_HOP, lw=0.9, ls=(0, (2, 1.5)), zorder=2)
    band(ax, "sat_share", C_LINK, lw=0.9, alpha=0.2)
    band(ax, "knn", C_KNN, lw=1.1, alpha=0.3)
    band(ax, "cpd", C_CPD, lw=1.4, alpha=0.3, zorder=5)
    last = T.iloc[-1]
    ys = {"Global accuracy (CPD)": (last.cpd, C_CPD), "Local accuracy (KNN)": (last.knn, C_KNN),
          "Pairs within 2 hops": (LE2.iloc[-1], "#8a8a8a"), "Nodes linked to all": (last.sat_share, C_LINK)}
    order = sorted(ys, key=lambda k: ys[k][0]); pos, prev = {}, -1
    for k in order:
        pos[k] = max(ys[k][0], prev + 0.085); prev = pos[k]
    shift = max(0, prev - 1.0)
    for k in order:
        ax.text(0.995, pos[k] - shift, " " + k, color=ys[k][1], fontsize=6.5, va="center", ha="left", clip_on=False)
    for d, name in REGIMES:   # the four examples, by name, on top
        ax.plot([d], [1.075], marker="v", ms=3.2, color="#9a9a9a", clip_on=False, zorder=6)
        ax.text(d, 1.12, name, ha="center", va="bottom", fontsize=5.5, color="#6a6a6a", clip_on=False)


def layout_v3(gt_col=True):
    W, H = 174.0, 150.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    mm = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    if gt_col:
        x0, pitch, size = 36, 34.5, 27
    else:
        x0, pitch, size = 22, 38.5, 29
    yA, yB, yC, yD = 17, 51, 79, 120
    hb = 17
    for c, (d, name) in enumerate(REGIMES):
        e, x = EX[d], x0 + c * pitch
        xc = x + size / 2
        icon3(mm(xc - 4.0, 0.3, 8.0, 8.0), d)
        fig.text(xc / W, 1 - 10.4 / H, name, ha="center", va="center", fontsize=7)
        fig.text(xc / W, 1 - 13.6 / H, f"edge density {d:g}", ha="center", va="center", fontsize=5.5, color="#6a6a6a")
        graph3(mm(x, yA, size, size), e, spiral=not gt_col)
        hop_violins(mm(x + 4, yB, size - 4, hb), e, ylabel=c == 0)
        ar = mm(x, yC, size, size)
        if e["row"].lcc_frac < LCC_RULE:
            disc(ar, ring=True)
            rr = 0.515 / np.sqrt(2)
            ar.plot([-rr, rr], [-rr, rr], color="#b0b0b0", lw=0.8); ar.plot([-rr, rr], [rr, -rr], color="#b0b0b0", lw=0.8)
            ar.text(0.5, -0.04, "disconnected: not reconstructed", transform=ar.transAxes, ha="center", va="top",
                    fontsize=5.5, color="#555555")
        else:
            cloud(ar, e["Y"], np.zeros(n, bool)); disc(ar, ring=False); metrics(ar, e)
    xs = (x0 + 4 + x0 + 3 * pitch + size) / 2
    fig.text(xs / W, 1 - (yB + hb + 6.3) / H, "Network distance (hops)", ha="center", va="center", fontsize=7)
    if gt_col:
        ag = mm(3, yC, size, size); cloud(ag, X, np.zeros(n, bool), s_dark=2.6, s_light=1.0); disc(ag)
        ag.text(0.5, -0.04, "Ground truth", transform=ag.transAxes, ha="center", va="top", fontsize=6.5)
    for s_, y in (("a", yA), ("b", yB - 2), ("c", yC), ("d", yD - 8)):
        letter(fig, 1, y, s_, W, H)
    curves3(mm(22, yD, 110, 22))
    return fig



# ------------------------------------------------------------------ layout 5 (David, 25 Nov): 2-H, from 2-G
# Changes from 2-G: (1) header: under each name a small arrow (edge density, 0 -> 1 on the logit scale of panel D)
# with a tick at the example's density and its value, labelled once "edge density" on the left; (2) panel B as box
# plots (median, IQR, whiskers 5-95%, no outliers) instead of violins; (3) panel D redrawn: two stacked axes sharing
# the x axis, "Accuracy" (CPD, KNN, labels on the curves) above and "Share" (pairs within 2 hops, nodes linked to
# all) below; the four examples are open dots on the accuracy curves (the numbers in C), named above the axis.
from matplotlib.patches import FancyArrowPatch  # noqa: E402

LOGIT = lambda p: np.log(p / (1 - p))
DX0, DX1 = LOGIT(0.002), LOGIT(0.995)


def density_gauge(fig, x_mm, y_mm, w_mm, d, W, H):
    f = lambda xm, ym: (xm / W, 1 - ym / H)
    a = FancyArrowPatch(f(x_mm, y_mm), f(x_mm + w_mm, y_mm), transform=fig.transFigure, arrowstyle="-|>,head_length=2.2,head_width=1.1",
                        lw=0.5, color="#9a9a9a", shrinkA=0, shrinkB=0, mutation_scale=1)
    fig.add_artist(a)
    xt = x_mm + w_mm * 0.94 * (LOGIT(d) - DX0) / (DX1 - DX0)
    fig.add_artist(plt.Line2D(*zip(f(xt, y_mm - 1.1), f(xt, y_mm + 1.1)), transform=fig.transFigure, lw=0.9, color="#333333"))
    fig.text(*f(xt, y_mm - 1.5), f"{d:g}", ha="center", va="bottom", fontsize=5.5, color="#333333")


def hop_boxes(ax, e, ylabel=False):
    h = e["hops"]; hmax = int(h.max())
    ks = [k for k in range(1, hmax + 1) if (h == k).any()]
    data = [EUC[h == k] for k in ks]
    wid = 0.55 if hmax <= 3 else 0.62
    bp = ax.boxplot(data, positions=ks, widths=wid, whis=(5, 95), showfliers=False, patch_artist=True,
                    medianprops=dict(color="white", lw=0.8 if hmax <= 3 else 0.6),
                    boxprops=dict(facecolor="#5f6b7a", edgecolor="none"),
                    whiskerprops=dict(color="#5f6b7a", lw=0.6), capprops=dict(color="#5f6b7a", lw=0.6))
    for c in bp["caps"]:
        c.set_xdata(np.mean(c.get_xdata()) + np.array([-1, 1]) * wid * 0.25)
    ax.set_xlim(0.4, max(hmax, 2) + 0.6); ax.set_ylim(0, 1.0)
    ax.set_xticks([1, 2] if hmax <= 3 else [1, hmax]); ax.set_xticklabels([1, 2] if hmax <= 3 else [1, hmax])
    ax.set_yticks([0, 1])
    if hmax <= 3:
        for k in ks:
            ax.text(k, 1.02, f"{100 * (h == k).mean():.0f}%", ha="center", va="bottom", fontsize=5.5, color="#555555")
    if ylabel:
        ax.set_ylabel("Euclidean\ndistance", labelpad=1, linespacing=1.0)


def logit_x(ax, labels=True):
    ax.set_xscale("logit"); ax.set_xlim(0.0028, 0.992)
    tk = (0.003, 0.01, 0.1, 0.5, 0.9, 0.99)
    ax.set_xticks(tk); ax.set_xticklabels([f"{t:g}" for t in tk] if labels else [])
    ax.xaxis.set_minor_locator(plt.NullLocator())


def curves5(axa, axs):
    logit_x(axa, labels=False); logit_x(axs)
    axa.set_ylim(0, 1.06); axa.set_yticks([0, 0.5, 1]); axa.set_yticklabels(["0", "0.5", "1"])
    axa.set_ylabel("Accuracy", labelpad=4)
    band(axa, "knn", C_KNN, lw=1.2, alpha=0.18)
    band(axa, "cpd", C_CPD, lw=1.4, alpha=0.18, zorder=5)
    for d, name in REGIMES:
        r = T.loc[d]
        for col, c in (("knn", C_KNN), ("cpd", C_CPD)):
            axa.plot([d], [r[col]], marker="o", ms=3.4, mfc="white", mec=c, mew=0.9, zorder=7, clip_on=False)
        axa.text(d, 1.2, name, ha="center", va="bottom", fontsize=6, color="#555555", clip_on=False)
        axa.plot([d, d], [1.12, 1.18], color="#9a9a9a", lw=0.5, clip_on=False)
    axa.text(0.16, 1.035, "Global accuracy (CPD)", color=C_CPD, fontsize=6.5, ha="center", va="bottom")
    axa.text(0.16, 0.84, "Local accuracy (KNN)", color=C_KNN, fontsize=6.5, ha="center", va="top")
    axa.spines["bottom"].set_visible(True)
    axs.set_ylim(0, 1.05); axs.set_yticks([0, 1]); axs.set_ylabel("Share", labelpad=4)
    axs.set_xlabel("Edge density", labelpad=2)
    axs.plot(LE2.index, LE2.values, color="#9a9a9a", lw=1.1, ls=(0, (2.5, 1.5)))
    band(axs, "sat_share", C_LINK, lw=1.1, alpha=0)
    axs.text(0.09, 0.45, "pairs within 2 hops", color="#7a7a7a", fontsize=6, ha="right", va="center")
    axs.text(0.93, 0.62, "nodes linked to all", color=C_LINK, fontsize=6, ha="right", va="center")


def layout_v5():
    W, H = 174.0, 160.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    mm = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    x0, pitch, size = 22, 38.5, 29
    yA, yB, yC, yD = 20, 54, 82, 124
    hb = 17
    for c, (d, name) in enumerate(REGIMES):
        e, x = EX[d], x0 + c * pitch
        xc = x + size / 2
        icon3(mm(xc - 4.0, 0.3, 8.0, 8.0), d)
        fig.text(xc / W, 1 - 10.4 / H, name, ha="center", va="center", fontsize=7)
        density_gauge(fig, xc - 10, 16.3, 20, d, W, H)
        graph3(mm(x, yA, size, size), e, spiral=True)
        hop_boxes(mm(x + 4, yB, size - 4, hb), e, ylabel=c == 0)
        ar = mm(x, yC, size, size)
        if e["row"].lcc_frac < LCC_RULE:
            disc(ar, ring=True)
            rr = 0.515 / np.sqrt(2)
            ar.plot([-rr, rr], [-rr, rr], color="#b0b0b0", lw=0.8); ar.plot([-rr, rr], [rr, -rr], color="#b0b0b0", lw=0.8)
            ar.text(0.5, -0.04, "disconnected: not reconstructed", transform=ar.transAxes, ha="center", va="top",
                    fontsize=5.5, color="#555555")
        else:
            cloud(ar, e["Y"], np.zeros(n, bool)); disc(ar, ring=False); metrics(ar, e)
    fig.text((x0 - 3) / W, 1 - 16.3 / H, "edge density", ha="right", va="center", fontsize=6, color="#555555")
    xs = (x0 + 4 + x0 + 3 * pitch + size) / 2
    fig.text(xs / W, 1 - (yB + hb + 6.3) / H, "Network distance (hops)", ha="center", va="center", fontsize=7)
    for s_, y in (("a", yA), ("b", yB - 2), ("c", yC), ("d", yD - 8)):
        letter(fig, 1, y, s_, W, H)
    xd, wd = 26, 138
    curves5(mm(xd, yD, wd, 17), mm(xd, yD + 19.5, wd, 9))
    return fig



# ------------------------------------------------------------------ layout 6 (David, 25 Nov): 2-I, from 2-H
# Changes from 2-H: (1) one arrow "edge density" over the four columns (ticks + values at the columns) instead of four;
# (2) panel B: classic box plots (open box, black median, Tukey whiskers 1.5 IQR with caps, outliers not drawn);
# (3) panel D: no IQR bands; lines with point markers; the four icons above the example names; lower axis "Ratio",
# curves "pairs of nodes within 2 hops" and "nodes connected to every other node".

def hop_boxes_sci(ax, e, ylabel=False):
    h = e["hops"]; hmax = int(h.max())
    ks = [k for k in range(1, hmax + 1) if (h == k).any()]
    data = [EUC[h == k] for k in ks]
    few = hmax <= 3
    wid = 0.5 if few else 0.6
    lw = 0.7 if few else 0.45
    bp = ax.boxplot(data, positions=ks, widths=wid, whis=1.5, showfliers=False, patch_artist=True,
                    medianprops=dict(color="black", lw=lw * 1.4), boxprops=dict(facecolor="white", edgecolor="black", lw=lw),
                    whiskerprops=dict(color="black", lw=lw), capprops=dict(color="black", lw=lw))
    for c in bp["caps"]:
        c.set_xdata(np.mean(c.get_xdata()) + np.array([-1, 1]) * wid * 0.3)
    ax.set_xlim(0.4, max(hmax, 2) + 0.6); ax.set_ylim(0, 1.0)
    ax.set_xticks([1, 2] if few else [1, hmax]); ax.set_xticklabels([1, 2] if few else [1, hmax])
    ax.set_yticks([0, 1])
    if few:
        for k in ks:
            ax.text(k, 1.02, f"{100 * (h == k).mean():.0f}%", ha="center", va="bottom", fontsize=5.5, color="#555555")
    if ylabel:
        ax.set_ylabel("Euclidean\ndistance", labelpad=1, linespacing=1.0)


def pline(ax, x, y, color, lw=1.1, ms=2.4, every=3, **kw):
    x, y = np.asarray(x), np.asarray(y); ok = ~np.isnan(y)
    ax.plot(x[ok], y[ok], color=color, lw=lw, marker="o", ms=ms, mfc=color, mec="white", mew=0.35, markevery=every,
            solid_capstyle="round", solid_joinstyle="round", **kw)


def curves6(fig, axa, axs, W, H, arrows=False):
    logit_x(axa, labels=False); logit_x(axs)
    axa.set_ylim(0, 1.06); axa.set_yticks([0, 0.5, 1]); axa.set_yticklabels(["0", "0.5", "1"])
    axa.set_ylabel("Accuracy", labelpad=4)
    pline(axa, T.index, T.knn, C_KNN, zorder=4)
    pline(axa, T.index, T.cpd, C_CPD, lw=1.3, zorder=5)
    for d, name in REGIMES:
        r = T.loc[d]
        for col, c in (("knn", C_KNN), ("cpd", C_CPD)):
            axa.plot([d], [r[col]], marker="o", ms=4.2, mfc="white", mec=c, mew=1.0, zorder=7, clip_on=False)
        axa.text(d, 1.12, name, ha="center", va="bottom", fontsize=6, color="#555555", clip_on=False)
        xf, yf = fig.transFigure.inverted().transform(axa.transData.transform((d, 1.12)))
        w, h = 6.5 / W, 6.5 / H
        icon3(fig.add_axes([xf - w / 2, yf + 3.2 / H, w, h]), d)
    axa.text(0.16, 1.035, "Global accuracy (CPD)", color=C_CPD, fontsize=6.5, ha="center", va="bottom")
    axa.text(0.16, 0.84, "Local accuracy (KNN)", color=C_KNN, fontsize=6.5, ha="center", va="top")
    axs.set_ylim(0, 1.05); axs.set_yticks([0, 1]); axs.set_ylabel("Ratio", labelpad=4)
    axs.set_xlabel("Edge density", labelpad=2)
    pline(axs, LE2.index, LE2.values, "#9a9a9a", lw=1.0, ms=2.0)
    pline(axs, T.index, T.sat_share, C_LINK, lw=1.0, ms=2.0)
    if arrows:   # 2-J (David, 25 Nov): black labels, a small arrow from each label to its curve
        ap = dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=0.5, color="black", shrinkA=1.5, shrinkB=1.5)
        xl, xn = 0.08, 0.82
        axs.annotate("pairs of nodes within 2 hops", xy=(xl, float(np.interp(xl, LE2.index, LE2.values))), xytext=(0.045, 0.55),
                     fontsize=6, ha="right", va="center", color="black", arrowprops=dict(ap, relpos=(1, 0.5)))
        axs.annotate("nodes connected to every other node", xy=(xn, float(np.interp(xn, T.index, T.sat_share))), xytext=(0.53, 0.6),
                     fontsize=6, ha="left", va="center", color="black", arrowprops=dict(ap, relpos=(0.72, 0)))
    else:
        axs.text(0.085, 0.45, "pairs of nodes within 2 hops", color="#7a7a7a", fontsize=6, ha="right", va="center")
        axs.text(0.93, 0.66, "nodes connected to every other node", color=C_LINK, fontsize=6, ha="right", va="center")


def layout_v6(arrows=False):
    W, H = 174.0, 170.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    mm = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    x0, pitch, size = 22, 38.5, 29
    yA, yB, yC, yD = 20, 54, 82, 132
    hb = 17
    ya = 16.0                     # the one edge-density arrow
    xa0, xa1 = x0 - 2, x0 + 3 * pitch + size + 2
    f = lambda xm, ym: (xm / W, 1 - ym / H)
    fig.add_artist(FancyArrowPatch(f(xa0, ya), f(xa1, ya), transform=fig.transFigure, arrowstyle="-|>,head_length=3,head_width=1.5",
                                   lw=0.6, color="#8a8a8a", shrinkA=0, shrinkB=0, mutation_scale=1))
    fig.text(*f(xa1, ya + 1.6), "edge density", ha="right", va="top", fontsize=6, color="#555555")
    for c, (d, name) in enumerate(REGIMES):
        e, x = EX[d], x0 + c * pitch
        xc = x + size / 2
        icon3(mm(xc - 4.0, 0.3, 8.0, 8.0), d)
        fig.text(xc / W, 1 - 10.4 / H, name, ha="center", va="center", fontsize=7)
        fig.add_artist(plt.Line2D(*zip(f(xc, ya - 1.0), f(xc, ya + 1.0)), transform=fig.transFigure, lw=0.8, color="#333333"))
        fig.text(*f(xc + 1.2, ya - 1.1), f"{d:g}", ha="left", va="bottom", fontsize=5.5, color="#333333")
        graph3(mm(x, yA, size, size), e, spiral=True)
        hop_boxes_sci(mm(x + 4, yB, size - 4, hb), e, ylabel=c == 0)
        ar = mm(x, yC, size, size)
        if e["row"].lcc_frac < LCC_RULE:
            disc(ar, ring=True)
            rr = 0.515 / np.sqrt(2)
            ar.plot([-rr, rr], [-rr, rr], color="#b0b0b0", lw=0.8); ar.plot([-rr, rr], [rr, -rr], color="#b0b0b0", lw=0.8)
            ar.text(0.5, -0.04, "disconnected: not reconstructed", transform=ar.transAxes, ha="center", va="top",
                    fontsize=5.5, color="#555555")
        else:
            cloud(ar, e["Y"], np.zeros(n, bool)); disc(ar, ring=False); metrics(ar, e)
    xs = (x0 + 4 + x0 + 3 * pitch + size) / 2
    fig.text(xs / W, 1 - (yB + hb + 6.3) / H, "Network distance (hops)", ha="center", va="center", fontsize=7)
    for s_, y in (("a", yA), ("b", yB - 2), ("c", yC), ("d", yD - 15)):
        letter(fig, 1, y, s_, W, H)
    xd, wd = 26, 138
    curves6(fig, mm(xd, yD, wd, 17), mm(xd, yD + 19.5, wd, 9), W, H, arrows=arrows)
    return fig



# ------------------------------------------------------------------ layout 8 (David, 25 Nov): 2-K, from 2-J
# Changes from 2-J: (1) lower plot of D shows the share of pairs at exactly 2 hops (frac_hop_le2 - frac_hop1, median over
# seeds): it peaks at 0.5 near density 0.46 and falls as nodes connected to every other node appear; (2) labels with short,
# gently curved arrows; (3) a callout between B and C on the Dense column: hop distances take only two values, yet the
# reconstruction works.
R["frac_hop2"] = R.frac_hop_le2 - R.frac_hop1
HOP2 = R.groupby("d_true").frac_hop2.median()


def curves8(fig, axa, axs, W, H, straight=False):
    curves6(fig, axa, axs, W, H, arrows=None)          # accuracy plot as 2-J; lower plot redrawn below
    for l in list(axs.lines) + list(axs.texts):
        l.remove()
    pline(axs, HOP2.index, HOP2.values, "#9a9a9a", lw=1.0, ms=2.0)
    pline(axs, T.index, T.sat_share, C_LINK, lw=1.0, ms=2.0)
    ap = dict(arrowstyle="-|>,head_length=0.28,head_width=0.14", lw=0.45, color="#222222", shrinkA=0.5, shrinkB=1.0)
    if straight:   # 2-M (David, 25 Nov): short straight arrows, labels next to their curves
        x1 = 0.105
        axs.annotate("pairs of nodes 2 hops apart", xy=(x1, float(np.interp(x1, HOP2.index, HOP2.values))), xytext=(0.07, 0.48),
                     fontsize=6, ha="right", va="center", color="black", arrowprops=dict(ap, relpos=(1, 0.2)))
        x2 = 0.95
        axs.annotate("nodes connected to every other node", xy=(x2, float(np.interp(x2, T.index, T.sat_share))), xytext=(0.925, 0.82),
                     fontsize=6, ha="right", va="center", color="black", arrowprops=dict(ap, relpos=(1, 0.1)))
        return
    x1 = 0.12
    axs.annotate("pairs of nodes 2 hops apart", xy=(x1, float(np.interp(x1, HOP2.index, HOP2.values))), xytext=(0.04, 0.62),
                 fontsize=6, ha="right", va="center", color="black",
                 arrowprops=dict(ap, relpos=(1, 0.5), connectionstyle="arc3,rad=-0.3"))
    x2 = 0.955
    axs.annotate("nodes connected to every other node", xy=(x2, float(np.interp(x2, T.index, T.sat_share))), xytext=(0.88, 0.88),
                 fontsize=6, ha="right", va="center", color="black",
                 arrowprops=dict(ap, relpos=(1, 0.5), connectionstyle="arc3,rad=-0.35"))


NOTE = "Hop distances take only two values,\nyet the positions are recovered"


def layout_v8(callout="box", straight=False, extra=0.0, black_arrow=False):
    W, H = 174.0, (177.0 if straight else 182.0) + extra
    fig = plt.figure(figsize=(W * MM, H * MM))
    mm = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    x0, pitch, size = 22, 38.5, 29
    yA, yB, yC, yD = (20, 54, 90, 140) if straight else (20, 54, 95, 145)
    yC, yD = yC + extra, yD + extra
    hb = 17
    ya = 16.0
    xa0, xa1 = x0 - 2, x0 + 3 * pitch + size + 2
    f = lambda xm, ym: (xm / W, 1 - ym / H)
    fig.add_artist(FancyArrowPatch(f(xa0, ya), f(xa1, ya), transform=fig.transFigure, arrowstyle="-|>,head_length=3,head_width=1.5",
                                   lw=0.6, color="#8a8a8a", shrinkA=0, shrinkB=0, mutation_scale=1))
    fig.text(*f(xa1, ya + 1.6), "edge density", ha="right", va="top", fontsize=6, color="#555555")
    for c, (d, name) in enumerate(REGIMES):
        e, x = EX[d], x0 + c * pitch
        xc = x + size / 2
        icon3(mm(xc - 4.0, 0.3, 8.0, 8.0), d)
        fig.text(xc / W, 1 - 10.4 / H, name, ha="center", va="center", fontsize=7)
        fig.add_artist(plt.Line2D(*zip(f(xc, ya - 1.0), f(xc, ya + 1.0)), transform=fig.transFigure, lw=0.8, color="#333333"))
        fig.text(*f(xc + 1.2, ya - 1.1), f"{d:g}", ha="left", va="bottom", fontsize=5.5, color="#333333")
        graph3(mm(x, yA, size, size), e, spiral=True)
        hop_boxes_sci(mm(x + 4, yB, size - 4, hb), e, ylabel=c == 0)
        ar = mm(x, yC, size, size)
        if e["row"].lcc_frac < LCC_RULE:
            disc(ar, ring=True)
            rr = 0.515 / np.sqrt(2)
            ar.plot([-rr, rr], [-rr, rr], color="#b0b0b0", lw=0.8); ar.plot([-rr, rr], [rr, -rr], color="#b0b0b0", lw=0.8)
            ar.text(0.5, -0.04, "disconnected: not reconstructed", transform=ar.transAxes, ha="center", va="top",
                    fontsize=5.5, color="#555555")
        else:
            cloud(ar, e["Y"], np.zeros(n, bool)); disc(ar, ring=False); metrics(ar, e)
    fig.text((x0 + 4 + x0 + 3 * pitch + size) / 2 / W, 1 - (yB + hb + 6.3) / H, "Network distance (hops)", ha="center", va="center", fontsize=7)
    # callout on the Dense column, between B and C
    xc = x0 + 2 * pitch + size / 2
    yq = (yC - 5.0) if straight else (yB + hb + 14.0)
    if callout == "box":   # 2-K
        fig.text(xc / W, 1 - yq / H, "Only 1 or 2 hops apart,\nyet the layout is recovered", ha="center", va="center", fontsize=6.5,
                 color="#1b1b1b", style="italic", linespacing=1.15,
                 bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.8", fc="#fff6d6", ec="#e0c060", lw=0.6))
        fig.add_artist(FancyArrowPatch(f(xc, yq + 4.0), f(xc, yC + 0.5), transform=fig.transFigure,
                                       arrowstyle="-|>,head_length=2.2,head_width=1.1", lw=0.6, color="#c9a227", mutation_scale=1))
    else:                  # 2-L (David, 25 Nov): no box; plain text, thin grey arrow
        notes = callout if isinstance(callout, dict) else {2: NOTE if callout == "text" else callout}   # column -> note
        for col, note in notes.items():
            xn = x0 + col * pitch + size / 2
            if "$" in note:    # 2-P: one text per line at a fixed pitch (bold mathtext words make lines uneven otherwise)
                lines, lh = note.split("\n"), 2.85
                y_last = yq + 1.6
                for k, ln in enumerate(lines):
                    fig.text(xn / W, 1 - (y_last - (len(lines) - 1 - k) * lh) / H, ln, ha="center", va="baseline",
                             fontsize=6.5, color="#333333", style="italic")
                y_arrow = y_last + 1.4
            elif black_arrow:  # 2-Q: equal 3-line notes, one text per line at a fixed pitch, bigger black arrow
                lines, lh = note.split("\n"), 2.85
                y_last = yC - 7.6
                for k, ln in enumerate(lines):
                    fig.text(xn / W, 1 - (y_last - (len(lines) - 1 - k) * lh) / H, ln, ha="center", va="baseline",
                             fontsize=6.5, color="#333333", style="italic")
                y_arrow = y_last + 1.5
            else:
                fig.text(xn / W, 1 - yq / H, note, ha="center", va="center",
                         fontsize=6.5, color="#333333", style="italic", linespacing=1.2)
                y_arrow = yq + 3.6
            if black_arrow:
                fig.add_artist(FancyArrowPatch(f(xn, y_arrow), f(xn, y_arrow + 5.5), transform=fig.transFigure,
                                               arrowstyle="-|>,head_length=3.0,head_width=1.6", lw=0.9, color="black", mutation_scale=1))
                continue
            fig.add_artist(FancyArrowPatch(f(xn, y_arrow), f(xn, (y_arrow + 3.4) if straight else (yC + 0.8)), transform=fig.transFigure,
                                           arrowstyle="-|>,head_length=2.0,head_width=1.0", lw=0.5, color="#8a8a8a", mutation_scale=1))
    for s_, y in (("a", yA), ("b", yB - 2), ("c", yC), ("d", yD - 15)):
        letter(fig, 1, y, s_, W, H)
    xd, wd = 26, 138
    curves8(fig, mm(xd, yD, wd, 17), mm(xd, yD + 19.5, wd, 9), W, H, straight=straight)
    return fig



def layout_side():
    """2-S (David, 25 Nov): 2-R with panel D to the right of A-C, as tall as A-C together (wider, shorter figure)."""
    W, H = 174.0, 114.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    mm = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    f = lambda xm, ym: (xm / W, 1 - ym / H)
    x0, pitch, size = 15, 26.3, 22
    yA, yB, yC = 19, 46, 82
    hb = 14
    ya = 15.0
    xa0, xa1 = x0 - 2, x0 + 3 * pitch + size + 1
    fig.add_artist(FancyArrowPatch(f(xa0, ya), f(xa1, ya), transform=fig.transFigure, arrowstyle="-|>,head_length=3,head_width=1.5",
                                   lw=0.6, color="#8a8a8a", shrinkA=0, shrinkB=0, mutation_scale=1))
    fig.text(*f(xa1, ya + 1.6), "edge density", ha="right", va="top", fontsize=6, color="#555555")
    notes = {1: "Fine network distances\nexpectedly recover\nfine Euclidean distances",
             2: "Coarse network distances\nsurprisingly recover\nfine Euclidean distances"}
    for c, (d, name) in enumerate(REGIMES):
        e, x = EX[d], x0 + c * pitch
        xc = x + size / 2
        icon3(mm(xc - 3.5, 0.3, 7.0, 7.0), d)
        fig.text(xc / W, 1 - 9.4 / H, name, ha="center", va="center", fontsize=7)
        fig.add_artist(plt.Line2D(*zip(f(xc, ya - 1.0), f(xc, ya + 1.0)), transform=fig.transFigure, lw=0.8, color="#333333"))
        fig.text(*f(xc + 1.0, ya - 1.1), f"{d:g}", ha="left", va="bottom", fontsize=5.5, color="#333333")
        graph3(mm(x, yA, size, size), e, spiral=True)
        hop_boxes_sci(mm(x + 3.5, yB, size - 3.5, hb), e, ylabel=c == 0)
        ar = mm(x, yC, size, size)
        if e["row"].lcc_frac < LCC_RULE:
            disc(ar, ring=True)
            rr = 0.515 / np.sqrt(2)
            ar.plot([-rr, rr], [-rr, rr], color="#b0b0b0", lw=0.7); ar.plot([-rr, rr], [rr, -rr], color="#b0b0b0", lw=0.7)
            ar.text(0.5, -0.04, "disconnected:\nnot reconstructed", transform=ar.transAxes, ha="center", va="top",
                    fontsize=5.5, color="#555555", linespacing=1.1)
        else:
            cloud(ar, e["Y"], np.zeros(n, bool), s_dark=1.8, s_light=0.7); disc(ar, ring=False)
            ar.text(0.5, -0.04, f"CPD {e['cpd']:.2f}  KNN {e['knn']:.2f}", transform=ar.transAxes, ha="center", va="top",
                    fontsize=5.5, color="#333333")
        if c in notes:
            lines, lh = notes[c].split("\n"), 2.4
            y_last = yC - 7.0
            for k, ln in enumerate(lines):
                fig.text(xc / W, 1 - (y_last - (len(lines) - 1 - k) * lh) / H, ln, ha="center", va="baseline",
                         fontsize=5.5, color="#333333", style="italic")
            fig.add_artist(FancyArrowPatch(f(xc, y_last + 1.3), f(xc, y_last + 6.3), transform=fig.transFigure,
                                           arrowstyle="-|>,head_length=2.6,head_width=1.4", lw=0.8, color="black", mutation_scale=1))
    xs = (x0 + 3.5 + x0 + 3 * pitch + size) / 2
    fig.text(xs / W, 1 - (yB + hb + 5.6) / H, "Network distance (hops)", ha="center", va="center", fontsize=7)
    for s_, y in (("a", yA - 1), ("b", yB - 2), ("c", yC - 10)):
        letter(fig, 1, y, s_, W, H)
    # ---- D on the right
    xd, wd = 128, 44
    ytop, ha_, gap, hs = 27, 44, 6, 23
    axa, axs = mm(xd, ytop, wd, ha_), mm(xd, ytop + ha_ + gap, wd, hs)
    letter(fig, xd - 7, yA + 1, "d", W, H)
    tk = (0.01, 0.1, 0.5, 0.9, 0.99)
    for ax, lab in ((axa, False), (axs, True)):
        ax.set_xscale("logit"); ax.set_xlim(0.0028, 0.992)
        ax.set_xticks(tk); ax.set_xticklabels([f"{t:g}" for t in tk] if lab else [])
        ax.xaxis.set_minor_locator(plt.NullLocator())
    axa.set_ylim(0, 1.04); axa.set_yticks([0, 0.5, 1]); axa.set_yticklabels(["0", "0.5", "1"])
    axa.set_ylabel("Accuracy", labelpad=3)
    pline(axa, T.index, T.knn, C_KNN, lw=1.0, ms=2.0, zorder=4)
    pline(axa, T.index, T.cpd, C_CPD, lw=1.2, ms=2.0, zorder=5)
    for d, name in REGIMES:
        r = T.loc[d]
        for col, c_ in (("knn", C_KNN), ("cpd", C_CPD)):
            axa.plot([d], [r[col]], marker="o", ms=3.6, mfc="white", mec=c_, mew=0.9, zorder=7, clip_on=False)
        xf, yf = fig.transFigure.inverted().transform(axa.transData.transform((d, 1.04)))
        w, h = 5.5 / W, 5.5 / H
        icon3(fig.add_axes([xf - w / 2, yf + 1.2 / H, w, h]), d)
    axa.text(0.16, 0.955, "Global (CPD)", color=C_CPD, fontsize=6, ha="center", va="top")
    axa.text(0.16, 0.81, "Local (KNN)", color=C_KNN, fontsize=6, ha="center", va="top")
    axs.set_ylim(0, 1.05); axs.set_yticks([0, 1]); axs.set_ylabel("Ratio", labelpad=3)
    axs.set_xlabel("Edge density", labelpad=2)
    pline(axs, HOP2.index, HOP2.values, "#9a9a9a", lw=1.0, ms=1.8)
    pline(axs, T.index, T.sat_share, C_LINK, lw=1.0, ms=1.8)
    ap = dict(arrowstyle="-|>,head_length=0.28,head_width=0.14", lw=0.45, color="#222222", shrinkA=0.5, shrinkB=1.0)
    x1 = 0.08
    axs.annotate("pairs of nodes\n2 hops apart", xy=(x1, float(np.interp(x1, HOP2.index, HOP2.values))), xytext=(0.012, 0.62),
                 fontsize=5.5, ha="left", va="center", color="black", linespacing=1.05, arrowprops=dict(ap, relpos=(0.8, 0)))
    x2 = 0.96
    axs.annotate("nodes connected to\nevery other node", xy=(x2, float(np.interp(x2, T.index, T.sat_share))), xytext=(0.6, 0.9),
                 fontsize=5.5, ha="center", va="center", color="black", linespacing=1.05, arrowprops=dict(ap, relpos=(0.9, 0)))
    return fig


def layout_v17(notes):
    """2-R at the print standard (26 Nov 2026, knowledge/figure_standard.md): 170 mm wide, printed at scale 1.0;
    Arial; letters 9 pt bold, titles/axis labels 7 pt, ticks/notes/values 6 pt; box-plot lines 0.75 pt.
    Same arrangement and content as fig2_v15 (2-R)."""
    W = 170.0
    x0, pitch, size = 18.0, 39.0, 31.0
    yA, yB, hb = 20.0, 56.0, 17.0
    yC = 98.0
    yD, hD, gD, hS = 151.0, 20.0, 2.5, 11.0
    H = yD + hD + gD + hS + 9.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    mm = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    f = lambda xm, ym: (xm / W, 1 - ym / H)
    ya = 16.0
    xa0, xa1 = x0 - 2, x0 + 3 * pitch + size + 2
    fig.add_artist(FancyArrowPatch(f(xa0, ya), f(xa1, ya), transform=fig.transFigure, arrowstyle="-|>,head_length=3,head_width=1.5",
                                   lw=0.6, color="#8a8a8a", shrinkA=0, shrinkB=0, mutation_scale=1))
    fig.text(*f(xa1, ya + 1.6), "edge density", ha="right", va="top", fontsize=6, color="#555555")
    box_axes = []
    for c, (d, name) in enumerate(REGIMES):
        e, x = EX[d], x0 + c * pitch
        xc = x + size / 2
        icon3(mm(xc - 4.0, 0.3, 8.0, 8.0), d)
        fig.text(xc / W, 1 - 10.4 / H, name, ha="center", va="center", fontsize=7)
        fig.add_artist(plt.Line2D(*zip(f(xc, ya - 1.0), f(xc, ya + 1.0)), transform=fig.transFigure, lw=0.8, color="#333333"))
        fig.text(*f(xc + 1.2, ya - 1.1), f"{d:g}", ha="left", va="bottom", fontsize=6, color="#333333")
        graph3(mm(x, yA, size, size), e, spiral=True)
        ab = mm(x + 4, yB, size - 4, hb); box_axes.append(ab)
        hop_boxes_sci(ab, e, ylabel=c == 0)
        ar = mm(x, yC, size, size)
        if e["row"].lcc_frac < LCC_RULE:
            disc(ar, ring=True)
            rr = 0.515 / np.sqrt(2)
            ar.plot([-rr, rr], [-rr, rr], color="#b0b0b0", lw=0.8); ar.plot([-rr, rr], [rr, -rr], color="#b0b0b0", lw=0.8)
            ar.text(0.5, -0.04, "disconnected: not reconstructed", transform=ar.transAxes, ha="center", va="top",
                    fontsize=6, color="#555555")
        else:
            cloud(ar, e["Y"], np.zeros(n, bool)); disc(ar, ring=False); metrics(ar, e)
        if c in notes:
            lines, lh = notes[c].split("\n"), 2.6
            y_last = yC - 7.6
            for k, ln in enumerate(lines):
                fig.text(xc / W, 1 - (y_last - (len(lines) - 1 - k) * lh) / H, ln, ha="center", va="baseline",
                         fontsize=6, color="#333333", style="italic")
            fig.add_artist(FancyArrowPatch(f(xc, y_last + 1.5), f(xc, y_last + 7.0), transform=fig.transFigure,
                                           arrowstyle="-|>,head_length=3.0,head_width=1.6", lw=0.9, color="black", mutation_scale=1))
    fig.text((x0 + 4 + x0 + 3 * pitch + size) / 2 / W, 1 - (yB + hb + 6.0) / H, "Network distance (hops)", ha="center",
             va="center", fontsize=7)
    for ab in box_axes:            # data lines >= 0.75 pt
        for l in ab.lines:
            l.set_linewidth(max(l.get_linewidth(), 0.75))
        for p in ab.patches:
            p.set_linewidth(max(p.get_linewidth(), 0.75))
    axa, axs = mm(x0 + 4, yD, x0 + 3 * pitch + size - (x0 + 4), hD), mm(x0 + 4, yD + hD + gD, x0 + 3 * pitch + size - (x0 + 4), hS)
    curves8(fig, axa, axs, W, H, straight=True)
    for t in axa.texts:            # 2-R used 6.5 pt for the curve names: 6 pt (legend / in-plot note)
        t.set_fontsize(6)
    for s_, y in (("a", yA), ("b", yB - 2), ("c", yC), ("d", yD - 15)):
        fig.text(1 / W, 1 - y / H, s_.upper(), fontsize=9, fontweight="bold", va="top", ha="left")
    for t in fig.findobj(matplotlib.text.Text):   # 5.5 pt values of 2-R (percentages, densities) -> 6 pt
        if t.get_text().strip() and t.get_fontsize() < 6:
            t.set_fontsize(6)
    return fig


def layout_v18(notes):
    """2-U (David, 26 Nov): 2-T (fig2_v17) at standard v2: letters 10 pt bold, titles/axis labels 8 pt, ticks/notes/values
    7 pt; no grey text, arrows, curves or rings (black; grey only for the background nodes and graph edges); no italics;
    lower plot of D: both curves black, '2 hops apart' dashed, 'connected to every other node' solid."""
    from matplotlib.colors import to_rgba
    W = 170.0
    x0, pitch, size = 19.0, 39.0, 30.0
    yA, yB, hb = 21.0, 56.0, 17.0
    yC = 100.0
    yD, hD, gD, hS = 154.0, 20.0, 3.5, 11.0
    H = yD + hD + gD + hS + 10.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    mm = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    f = lambda xm, ym: (xm / W, 1 - ym / H)
    K = "black"
    ya = 16.5
    xa0, xa1 = x0 - 2, x0 + 3 * pitch + size + 2
    fig.add_artist(FancyArrowPatch(f(xa0, ya), f(xa1, ya), transform=fig.transFigure, arrowstyle="-|>,head_length=3,head_width=1.5",
                                   lw=0.6, color=K, shrinkA=0, shrinkB=0, mutation_scale=1))
    fig.text(*f(xa1, ya + 1.6), "edge density", ha="right", va="top", fontsize=7, color=K)
    box_axes = []
    for c, (d, name) in enumerate(REGIMES):
        e, x = EX[d], x0 + c * pitch
        xc = x + size / 2
        icon3(mm(xc - 4.0, 0.3, 8.0, 8.0), d)
        fig.text(xc / W, 1 - 10.6 / H, name, ha="center", va="center", fontsize=8, color=K)
        fig.add_artist(plt.Line2D(*zip(f(xc, ya - 1.0), f(xc, ya + 1.0)), transform=fig.transFigure, lw=0.8, color=K))
        fig.text(*f(xc + 1.2, ya - 1.0), f"{d:g}", ha="left", va="bottom", fontsize=7, color=K)
        graph3(mm(x, yA, size, size), e, spiral=True)
        ab = mm(x + 4, yB, size - 4, hb); box_axes.append(ab)
        hop_boxes_sci(ab, e, ylabel=c == 0)
        ar = mm(x, yC, size, size)
        if e["row"].lcc_frac < LCC_RULE:
            disc(ar, ring=True)
            rr = 0.515 / np.sqrt(2)
            ar.plot([-rr, rr], [-rr, rr], color=K, lw=0.75); ar.plot([-rr, rr], [rr, -rr], color=K, lw=0.75)
            ar.text(0.5, -0.04, "disconnected:\nnot reconstructed", transform=ar.transAxes, ha="center", va="top",
                    fontsize=7, color=K, linespacing=1.1)
        else:
            cloud(ar, e["Y"], np.zeros(n, bool)); disc(ar, ring=False)
            ar.text(0.5, -0.04, f"CPD {e['cpd']:.2f}   KNN {e['knn']:.2f}", transform=ar.transAxes, ha="center", va="top",
                    fontsize=7, color=K)
        if c in notes:
            lines, lh = notes[c].split("\n"), 3.0
            y_last = yC - 8.0
            for k, ln in enumerate(lines):
                fig.text(xc / W, 1 - (y_last - (len(lines) - 1 - k) * lh) / H, ln, ha="center", va="baseline",
                         fontsize=7, color=K)
            fig.add_artist(FancyArrowPatch(f(xc, y_last + 1.5), f(xc, y_last + 7.3), transform=fig.transFigure,
                                           arrowstyle="-|>,head_length=3.0,head_width=1.6", lw=0.9, color=K, mutation_scale=1))
    fig.text((x0 + 4 + x0 + 3 * pitch + size) / 2 / W, 1 - (yB + hb + 6.5) / H, "Network distance (hops)", ha="center",
             va="center", fontsize=8, color=K)
    for ab in box_axes:            # data lines >= 0.75 pt
        for l in ab.lines:
            l.set_linewidth(max(l.get_linewidth(), 0.75))
        for p in ab.patches:
            p.set_linewidth(max(p.get_linewidth(), 0.75))
    wD = x0 + 3 * pitch + size - (x0 + 5)
    axa, axs = mm(x0 + 5, yD, wD, hD), mm(x0 + 5, yD + hD + gD, wD, hS)
    curves6(fig, axa, axs, W, H, arrows=None)
    for l in list(axs.lines) + list(axs.texts):
        l.remove()
    pline(axs, HOP2.index, HOP2.values, K, lw=1.0, ms=2.0, ls=(0, (3.5, 2.0)))
    pline(axs, T.index, T.sat_share, K, lw=1.0, ms=2.0)
    ap = dict(arrowstyle="-|>,head_length=0.28,head_width=0.14", lw=0.5, color=K, shrinkA=0.5, shrinkB=1.0)
    x1 = 0.105
    axs.annotate("pairs of nodes 2 hops apart", xy=(x1, float(np.interp(x1, HOP2.index, HOP2.values))), xytext=(0.07, 0.5),
                 fontsize=7, ha="right", va="center", color=K, arrowprops=dict(ap, relpos=(1, 0.2)))
    x2 = 0.95
    axs.annotate("nodes connected to every other node", xy=(x2, float(np.interp(x2, T.index, T.sat_share))), xytext=(0.925, 0.84),
                 fontsize=7, ha="right", va="center", color=K, arrowprops=dict(ap, relpos=(1, 0.1)))
    for t in axa.texts:            # curve names 7 pt (in their data colour); regime names 7 pt black
        t.set_fontsize(7)
        if t.get_text() in [nm for _, nm in REGIMES]:
            t.set_color(K)
    axa.set_ylabel("Accuracy", labelpad=4, fontsize=8); axs.set_ylabel("Ratio", labelpad=4, fontsize=8)
    axs.set_xlabel("Edge density", labelpad=2, fontsize=8)
    for s_, y in (("a", yA), ("b", yB - 2), ("c", yC), ("d", yD - 16)):
        fig.text(1 / W, 1 - y / H, s_.upper(), fontsize=10, fontweight="bold", va="top", ha="left", color=K)
    # standard v2 pass: no text under 7 pt except tick labels set below, no italics, no grey text / lines / rings
    grey = lambda rgba: rgba[3] > 0 and abs(rgba[0] - rgba[1]) < 0.02 and abs(rgba[1] - rgba[2]) < 0.02 and 0.05 < rgba[0] < 0.98
    for ax in fig.axes:
        ax.tick_params(labelsize=7, colors=K)
        ax.yaxis.label.set_fontsize(8); ax.xaxis.label.set_fontsize(8)
        for p in ax.patches:       # disc rings, box faces stay white
            if grey(to_rgba(p.get_edgecolor())):
                p.set_edgecolor(K)
        for l in ax.lines:
            if grey(to_rgba(l.get_color())):
                l.set_color(K)
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_text().strip():
            continue
        t.set_fontstyle("normal")
        if t.get_fontsize() < 7:
            t.set_fontsize(7)
        if grey(to_rgba(t.get_color())):
            t.set_color(K)
    return fig


def layout_v19(notes):
    """2-V (David, 26 Nov): 2-U with simple points in panel D: no white contour cutting the lines, filled in the line's
    colour, bigger (curve points ms +0.8 pt; the example points filled instead of open white circles)."""
    from matplotlib.colors import to_rgba
    fig = layout_v18(notes)
    for ax in fig.axes:
        for l in ax.lines:
            if l.get_marker() != "o":
                continue
            mfc, mec = to_rgba(l.get_markerfacecolor()), to_rgba(l.get_markeredgecolor())
            col = mec if mfc[:3] == (1.0, 1.0, 1.0) else mfc      # open example circles take their edge colour
            l.set_markerfacecolor(col); l.set_markeredgecolor(col); l.set_markeredgewidth(0)
            l.set_markersize(l.get_markersize() + (0.0 if mfc[:3] == (1.0, 1.0, 1.0) else 0.8))
    return fig


def layout_v20(notes, gap_pt=4.0):
    """2-W (David, 26 Nov): 2-V with both Ratio curves solid black (no dashed line) and the two label arrows ending
    gap_pt points short of their curve instead of touching it."""
    fig = layout_v19(notes)
    for ax in fig.axes:
        anns = [t for t in ax.texts if isinstance(t, matplotlib.text.Annotation) and t.arrow_patch is not None]
        if not any("hops apart" in t.get_text() for t in anns):
            continue
        for l in ax.lines:
            if l.get_linestyle() not in ("-", "None"):
                l.set_linestyle("-")
        for t in anns:
            t.arrow_patch.shrinkB = gap_pt
    return fig


def with_near(d_near, build):
    """Build a layout with the Near-complete example at density d_near (2-O, David 25 Nov: CPD < 0.2 -> 0.98)."""
    global REGIMES
    old = REGIMES
    REGIMES = [r for r in old if r[1] != "Near-complete"] + [(d_near, "Near-complete")]
    if d_near not in EX:
        EX[d_near] = ex(d_near)
    try:
        return build()
    finally:
        REGIMES = old


for name, f in (("fig2", layout_rows), ("fig2_alt", layout_cols), ("fig2_alt_v2", lambda: layout_cols(v2=True)),
                ("fig2_v3", lambda: layout_v3(True)), ("fig2_v4", lambda: layout_v3(False)), ("fig2_v5", layout_v5), ("fig2_v6", layout_v6), ("fig2_v7", lambda: layout_v6(arrows=True)), ("fig2_v8", layout_v8), ("fig2_v9", lambda: layout_v8(callout="text")), ("fig2_v10", lambda: layout_v8(callout="text", straight=True)),
                ("fig2_v11", lambda: layout_v8(callout="Coarse network distances\nrecover fine Euclidean distances", straight=True)),
                ("fig2_v12", lambda: with_near(0.98, lambda: layout_v8(callout={
                    1: "Fine network distances\npredictably recover\nfine Euclidean distances",
                    2: "Coarse network distances\nmanage to recover\nfine Euclidean distances"}, straight=True))),
                ("fig2_v13", lambda: with_near(0.98, lambda: layout_v8(callout={
                    1: r"$\bf{Fine}$ network distances" "\n" r"recover $\bf{fine}$ Euclidean distances",
                    2: r"$\bf{Coarse}$ network distances" "\n" r"surprisingly recover" "\n" r"$\bf{fine}$ Euclidean distances"},
                    straight=True, extra=3.0))),
                ("fig2_v14", lambda: with_near(0.98, lambda: layout_v8(callout={
                    1: "Fine network distances\nrecover\nfine Euclidean distances",
                    2: "Coarse network distances\nsurprisingly recover\nfine Euclidean distances"},
                    straight=True, extra=6.0, black_arrow=True))),
                ("fig2_v15", lambda: with_near(0.98, lambda: layout_v8(callout={
                    1: "Fine network distances\nexpectedly recover\nfine Euclidean distances",
                    2: "Coarse network distances\nsurprisingly recover\nfine Euclidean distances"},
                    straight=True, extra=6.0, black_arrow=True))),
                ("fig2_v16", lambda: with_near(0.98, layout_side)),
                ("fig2_v17", lambda: with_near(0.98, lambda: layout_v17({   # 2-R at the print standard (26 Nov)
                    1: "Fine network distances\nexpectedly recover\nfine Euclidean distances",
                    2: "Coarse network distances\nsurprisingly recover\nfine Euclidean distances"}))),
                ("fig2_v18", lambda: with_near(0.98, lambda: layout_v18({   # 2-U: 2-T at standard v2 (26 Nov)
                    1: "Fine network distances\nexpectedly recover\nfine Euclidean distances",
                    2: "Coarse network distances\nsurprisingly recover\nfine Euclidean distances"}))),
                ("fig2_v19", lambda: with_near(0.98, lambda: layout_v19({   # 2-V: 2-U with plain, bigger D points (26 Nov)
                    1: "Fine network distances\nexpectedly recover\nfine Euclidean distances",
                    2: "Coarse network distances\nsurprisingly recover\nfine Euclidean distances"}))),
                ("fig2_v20", lambda: with_near(0.98, lambda: layout_v20({   # 2-W: 2-V, Ratio curves solid, arrows off the curves
                    1: "Fine network distances\nexpectedly recover\nfine Euclidean distances",
                    2: "Coarse network distances\nsurprisingly recover\nfine Euclidean distances"})))):
    if args.only and name not in args.only:
        continue
    fig = f()
    fig.savefig(OUT / f"{name}.png", dpi=300); fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}_print.png", dpi=110)
    plt.close(fig)

# ------------------------------------------------------------------ source data + numbers
rows_a, rows_b, rows_c = [], [], []
for d, name in REGIMES:
    e = EX[d]
    deg = e["A"].sum(1)
    rows_a.append(pd.DataFrame(dict(regime=name, density=d, node=np.arange(n), x=X[:, 0], y=X[:, 1], degree=deg,
                                    linked_to_all=e["sat"].astype(int), n_edges=int(e["A"].sum() // 2))))
    Hh, share, hmax = hop_hist(e)
    for k in range(1, hmax + 1):
        c, _ = np.histogram(EUC[e["hops"] == k], HOP_YB)
        rows_b.append(pd.DataFrame(dict(regime=name, density=d, hops=k, share_of_pairs=share[k - 1],
                                        distance_lo=HOP_YB[:-1], distance_hi=HOP_YB[1:], n_pairs=c)))
    rows_c.append(pd.DataFrame(dict(regime=name, density=d, node=np.arange(n), x_true=X[:, 0], y_true=X[:, 1],
                                    x_recon=e["Y"][:, 0], y_recon=e["Y"][:, 1], spiral=SPI.astype(int),
                                    linked_to_all=e["sat"].astype(int), cpd_shown=e["cpd"], knn_shown=e["knn"])))
pd.concat(rows_a).to_csv(SRC / "fig2_a.csv", index=False, float_format="%.6g")
pd.concat(rows_b).to_csv(SRC / "fig2_b.csv", index=False, float_format="%.6g")
pd.concat(rows_c).to_csv(SRC / "fig2_c.csv", index=False, float_format="%.6g")
T.reset_index().to_csv(SRC / "fig2_d.csv", index=False, float_format="%.6g")

L = ["Fig 2 (final). Curves: runs/2026-10-29_fig2_final/results.csv, hard RGG, disk, N=500, e5 graphs, 10 seeds per density,",
     f"{len(T)} densities; SMACOF from classical MDS on the whole-graph hop matrix; LCC < 50% -> CPD = KNN = 0; median [q25, q75].",
     "R2 and <=2 hops only where >= half the seeds are connected; 'CPD, other nodes' only where >= 25% of seeds have linked-to-all nodes.",
     "D  conn/seeds  lcc  CPD [IQR]  KNN [IQR]  linked_to_all  CPD_other  R2  le2hops"]
for d, r in T.iterrows():
    L.append(f"{d:g}  {r.n_conn}/{r.n_seeds}  {r.lcc_frac:.2f}  {r.cpd:.3f} [{r.cpd_q25:.3f},{r.cpd_q75:.3f}]  "
             f"{r.knn:.3f} [{r.knn_q25:.3f},{r.knn_q75:.3f}]  {r.sat_share:.3f}  {r.cpd_nonsat:.3f}  {r.r2_hop_true:.3f}  {r.frac_hop_le2:.3f}")
L.append("Examples: one shared position set (crc32 'fig2_final|disk|500|examples'); spiral width "
         f"{SPIRAL_W}, {int(SPI.sum())} spiral nodes")
for d, name in REGIMES:
    r = EX[d]["row"]
    L.append(f"  {name} D={d:g}: lcc {r.lcc_frac:.3f}, mean degree {r.mean_degree:.1f}, hop diameter {r.diameter}, "
             f"linked to all {r.sat_share:.3f}, CPD shown {r.cpd:.3f} (whole graph {r.cpd_raw:.3f}), KNN shown {r.knn:.3f} "
             f"(whole graph {r.knn_raw:.3f}), CPD other nodes {r.cpd_nonsat:.3f}, CPD linked-to-all nodes {r.cpd_sat:.4f} ({r.rule})")
(OUT / "fig2_dense_numbers.txt").write_text("\n".join(L) + "\n")
print("\n".join(L[-5:]))
