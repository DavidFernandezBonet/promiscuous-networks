"""Supplementary figure: Slide-tags mouse cells that stay in components of >= 50 cells as the bead-sharing
threshold rises, t = 6..10 (David, 27 Nov: show the progression up to the largest threshold of Fig 7).
Same graph rule as scripts/mouse_census.py (cells linked when they share >= t beads); t = 6, 7 reproduce the
former S8 (1,323 and 781 cells). Print standard v2 (knowledge/figure_standard.md): 170 mm, Arial, black, no italics.

    .venv/bin/python paper/figures/figS_mouse_strips.py --out runs/2026-11-27_supp_figs
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from mouse_census import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="runs/2026-11-27_supp_figs")
ap.add_argument("--ts", default="6,7,8,9,10")
ap.add_argument("--min", type=int, default=50)
ap.add_argument("--stem", default="figS_mouse_strips")
ap.add_argument("--colours", default="forward", choices=["forward", "ref"],
                help="forward (S7-E, David 27 Nov: no black): colours start at the first threshold and a group that splits "
                     "keeps its colour in its largest piece. ref (S7-D): colours fixed by the threshold with most groups, "
                     "black for cells of a group that is in none of them")
a = ap.parse_args()
OUT = ROOT / a.out
OUT.mkdir(parents=True, exist_ok=True)
TS = [int(x) for x in a.ts.split(",")]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"],
                     "pdf.fonttype": 42, "font.size": 7, "mathtext.default": "regular"})
MM = 1 / 25.4
MOUSE = "#c9649c"   # data colour of the former S8
LIGHT = "#d9d9d9"   # background markers (grey allowed for de-emphasised markers)

X, B = load()
S = (B @ B.T).tocsr()
S.setdiag(0)
S.eliminate_zeros()
X = X.copy()

# David 27 Nov: S7-C one colour per component, thresholds with no component >= min left out;
# S7-D colours comparable across thresholds. Components are nested (edges at t are a subset of those at t-1), so they
# form a tree. The threshold with the most components (t_ref) fixes one colour per component. Above t_ref a component
# inherits its parent's colour (a second child of the same parent gets a lighter shade). Below t_ref, cells of a
# component take the colour of the t_ref component they end up in; its other cells are black; a component that holds
# no t_ref component gets a colour of its own.
BASE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442"]   # Okabe-Ito
LIGHT_OF = lambda c: matplotlib.colors.to_hex(0.45 * np.array(matplotlib.colors.to_rgb(c)) + 0.55)
lines = [f"# mouse strips: cells in components >= {a.min} cells, t = {TS}"]
res = []
for t in TS:
    A = (S >= t).astype(np.uint8)
    A.eliminate_zeros()
    _, lab = connected_components(A, directed=False)
    sz = np.bincount(lab)
    big = list(np.argsort(-sz)[: (sz >= a.min).sum()])
    lines.append(f"t={t}: {int(sz[big].sum())} cells in {len(big)} components >= {a.min}; sizes {sz[big].tolist()}; "
                 f"LCC {int(sz.max())}; edges {A.nnz // 2}" + ("" if big else " -> not drawn"))
    if big:
        res.append((t, lab, big, sz))
cellcol = {}                                     # t -> array of colours per cell (None = not drawn)
if a.colours == "forward":
    PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#882255", "#999933"]
    nxt = 0
    for i, (t, lab, big, sz) in enumerate(res):
        cc = np.full(len(X), None, dtype=object); used = set()
        for c in big:                             # largest first, so the largest piece of a split keeps the colour
            m = lab == c
            pc = None
            if i:
                prev = [x for x in cellcol[res[i - 1][0]][m] if x is not None]
                if prev:
                    cs, n = np.unique(np.array(prev), return_counts=True); pc = cs[np.argmax(n)]
            if pc is None or pc in used:
                pc = PAL[nxt % len(PAL)]; nxt += 1
            cc[m] = pc; used.add(pc)
        cellcol[t] = cc
        lines.append(f"  t={t} colours: " + ", ".join(f"{int(sz[c])}:{cc[lab == c][0]}" for c in big))
else:
    iref = max(range(len(res)), key=lambda i: len(res[i][2]))
    cellcol = {}                                     # t -> array of colours per cell (None = not drawn)
    _, lab_r, big_r, _ = res[iref]
    col_r = {c: BASE[k] for k, c in enumerate(big_r)}
    nxt = len(big_r)
    for i, (t, lab, big, sz) in enumerate(res):
        cc = np.full(len(X), None, dtype=object)
        if i == iref:
            for c in big:
                cc[lab == c] = col_r[c]
        elif i < iref:
            for c in big:
                m = lab == c
                inside = [r for r in big_r if np.any(m & (lab_r == r))]
                if inside:
                    cc[m] = "k"
                    for r in inside:
                        cc[m & (lab_r == r)] = col_r[r]
                else:
                    cc[m] = BASE[nxt % len(BASE)]; nxt += 1
        else:
            _, plab, pbig, _ = res[i - 1]; pcc = cellcol[res[i - 1][0]]; used = set()
            for c in big:                             # largest first
                m = lab == c
                vals, cnt = np.unique(plab[m], return_counts=True); par = vals[np.argmax(cnt)]
                pc = pcc[m][0] if pcc[m][0] is not None else "k"
                # parent colour = the majority colour of this component's cells one threshold below
                cs, n = np.unique(np.array([x for x in pcc[m] if x is not None]), return_counts=True)
                pc = cs[np.argmax(n)] if len(cs) else "k"
                cc[m] = pc if (par, pc) not in used else LIGHT_OF(pc)
                used.add((par, pc))
        cellcol[t] = cc
        lines.append(f"  t={t} colours: " + ", ".join(f"{int(sz[c])}:{cc[lab == c][0]}" for c in big))
fig, axs = plt.subplots(1, len(res), figsize=(170 * MM, 48 * MM))
for ax, (t, lab, big, sz) in zip(np.atleast_1d(axs), res):
    ax.scatter(X[:, 0], X[:, 1], s=0.25, c=LIGHT, lw=0, rasterized=True)
    cc = cellcol[t]
    for col in dict.fromkeys(x for x in cc if x is not None):
        m = np.array([x == col for x in cc])
        ax.scatter(X[m, 0], X[m, 1], s=0.7, c=col, lw=0, rasterized=True)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"t = {t}", fontsize=8, pad=2)
    ax.text(0.5, -0.03, f"{int(sz[big].sum()):,} cells", transform=ax.transAxes, ha="center", va="top", fontsize=7)
fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.1, wspace=0.04)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"{a.stem}.{ext}", dpi=300)
(OUT / f"{a.stem}_numbers.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
