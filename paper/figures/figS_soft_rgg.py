"""Supplementary S2, soft random geometric graphs, ported from the May code and data, restyled to the print standard
(knowledge/figure_standard.md) and merged with the soft-RGG maps (former S6) as panels E-G. Run plan:
knowledge/runplan_2026-11-27_supp_s2.md.

May sources (David): ~/PycharmProjects/Spatial_Constant_Analysis/src/network_spatial_coherence/
generate_supplementary_figures_promiscuity_paper.py (fig_s2_panel_a..d, S2_CONFIG) and
~/Desktop/papers/promiscuity_paper/soft_rgg_proximitygraph.py (plot_panel_a_kernel_illustrations).
  A  the three kernels, drawn as one node with the edges it gets (as in Fig 6A); May a showed whole graphs
  B  edge probability p(d) and edge-length histograms: same code as May (unit square, N = 1,000, seed 42,
     hard r and Gaussian sigma solved for D = 0.2, and sigma for D = 0.4; S2_CONFIG says 0.1,
     but the May figure shows r = 0.29, i.e. D = 0.2, so the figure, not the config, is followed)
  C  KNN_rec and CPD_rec against D for false-edge shares 0, 0.1, 0.3, 0.4 (May fig_s2_panel_c)
  D  viewpoint score (CPD_vp; May "kernel_cpd") against KNN_rec and CPD_rec, all runs, Spearman rho (May fig_s2_panel_d)
  E-G soft-RGG maps: paper/figures/fig6_rules.py build_s7_min("EFG"), unchanged
Data for C, D: the May sweep (N = 500, unit square, 439 runs) copied to runs/2026-11-27_supp_s2/data/ with
MANIFEST.tsv (sha256, origin folder). Nothing is recomputed.

    .venv/bin/python paper/figures/figS_soft_rgg.py --out runs/2026-11-27_supp_s2
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="runs/2026-11-27_supp_s2")
ap.add_argument("--stem", default="figS_soft_rgg")
ap.add_argument("--data", default="runs/2026-11-27_supp_s2/data")
a = ap.parse_args()
OUT = ROOT / a.out
OUT.mkdir(parents=True, exist_ok=True)

# fig6_rules parses its own command line at import; give it the print-standard flags (sets the same rcParams)
_argv = sys.argv
sys.argv = ["fig6_rules.py", "--print2", "--out", str(OUT)]
sys.path.insert(0, str(ROOT / "paper/figures"))
import fig6_rules as F6  # noqa: E402
sys.argv = _argv
S = F6.S
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "sans-serif", "mathtext.default": "regular"})

MM = 1 / 25.4
C_HARD, C_SOFT1, C_SOFT2 = "k", F6.C_SOFT, "#8f9be6"
KNN4 = ["#7f2704", "#b8470f", "#e0782f", "#f5a25d"]   # S.KNN extended to four false-edge shares
CPD4 = ["#0b3c5d", "#1a5f92", "#2f8fcb", "#6dbbe3"]   # S.CPD extended
FE_SHOW = [0.0, 0.1, 0.3, 0.4]                        # May panel c
NUM = []

# ---------------------------------------------------------------- data (May sweep, stored)
rows = []
for f in sorted(glob.glob(str(ROOT / a.data / "quantitative_metrics_*.csv"))):
    d = pd.read_csv(f)
    v = dict(zip(d.Property, d.Value))
    v["file"] = Path(f).name
    rows.append(v)
T = pd.DataFrame(rows)
for c in ["edge_density", "true_edge_density", "intended_false_edges_ratio", "MDS_ground_truth_CPD",
          "MDS_ground_truth_KNN", "kernel_cpd"]:
    T[c] = pd.to_numeric(T[c], errors="coerce")
T["kernel"] = np.where(T.proximity_mode.str.startswith("epsilon-ball"), "hard",
                       np.where(T.proximity_mode.str.startswith("soft_rgg"), "soft", "other"))
T = T[T.kernel != "other"]
SD = OUT / "source_data"
SD.mkdir(exist_ok=True)
T[["file", "kernel", "intended_false_edges_ratio", "edge_density", "true_edge_density", "MDS_ground_truth_KNN",
   "MDS_ground_truth_CPD", "kernel_cpd"]].sort_values(["kernel", "intended_false_edges_ratio", "edge_density"]) \
    .to_csv(SD / "figS_soft_rgg_CD.csv", index=False)


def spearman(x, y):
    return pd.Series(x).rank().corr(pd.Series(y).rank())


# ---------------------------------------------------------------- panel B inputs (May code, verbatim maths)
def panel_b_inputs(n=1000, D=0.2, factor=2.0, seed=42):
    rng = np.random.default_rng(seed)
    dists = pdist(rng.random((n, 2)))
    r = float(np.quantile(dists, D))

    def sigma_for(target):
        lo, hi = dists[dists > 0].min() * 1e-6, dists.max()
        f = lambda s: np.mean(np.exp(-dists ** 2 / (2 * s ** 2)))
        while f(hi) < target:
            hi *= 2
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            g = f(mid) - target
            if abs(g) < 1e-6:
                return float(mid)
            lo, hi = (mid, hi) if g < 0 else (lo, mid)
        return float(0.5 * (lo + hi))

    s1, s2 = sigma_for(D), sigma_for(min(D * factor, 0.99))
    lens = [dists[dists < r]]
    for s in (s1, s2):
        lens.append(dists[rng.random(len(dists)) < np.exp(-dists ** 2 / (2 * s ** 2))])
    return r, s1, s2, lens


R, SIG1, SIG2, LENS = panel_b_inputs()
NUM.append(f"B: r = {R:.3f}, sigma1 = {SIG1:.3f} (D 0.2), sigma2 = {SIG2:.3f} (D 0.4); edges {[len(x) for x in LENS]}")

# ---------------------------------------------------------------- figure (S2 part, 170 x H1 mm)
H1 = 136
f, ax_at = S.fig(170, H1)
L = lambda x, y, s: f.text(x / 170, 1 - y / H1, s, fontsize=10, fontweight="bold", va="top")
KER = [("Hard RGG", C_HARD, lambda d: (d < R).astype(float), "D = 0.2"),
       ("Soft RGG", C_SOFT1, lambda d: np.exp(-d ** 2 / (2 * SIG1 ** 2)), "D = 0.2"),
       ("Soft RGG", C_SOFT2, lambda d: np.exp(-d ** 2 / (2 * SIG2 ** 2)), "D = 0.4")]

# A: one node and its edges under each kernel (disk of diameter 1, 400 nodes; r and sigma from the square of B)
L(1, 1, "A")
for k, (name, col, p, dlab) in enumerate(KER):
    ax = ax_at(4 + k * 26, 8, 23, 23)
    S.rule_icon(ax, p, color=col, lw=0.3, s=1.0)
    ax.set_title(name, fontsize=8, pad=2)
    ax.text(0.5, -0.04, dlab, transform=ax.transAxes, ha="center", va="top", fontsize=7)

# B: p(d) and edge lengths
L(84, 1, "B")
ax = ax_at(95, 6, 30, 25)
d = np.linspace(0, 1, 1000)
for (name, col, p, dlab) in KER:
    ax.plot(d, p(d), color=col, lw=1.0, label=f"{name}, {dlab}")
ax.set_xlim(0, 1); ax.set_ylim(-0.02, 1.05)
ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
ax.set_xlabel("distance d", labelpad=1, fontsize=8); ax.set_ylabel("edge probability", labelpad=1, fontsize=8)
ax2 = ax_at(137, 6, 30, 25)
for (name, col, p, dlab), x in zip(KER, LENS):
    ax2.hist(x, bins=60, range=(0, 1), histtype="stepfilled", color=col, alpha=0.35, lw=0)   # filled, as May (S2-M)
    ax2.hist(x, bins=60, range=(0, 1), histtype="step", color=col, lw=0.6)
ax2.set_xlim(0, 1); ax2.set_xticks([0, 0.5, 1])
ax2.set_xlabel("edge length", labelpad=1, fontsize=8); ax2.set_ylabel("edges", labelpad=1, fontsize=8)
ax2.ticklabel_format(axis="y", style="plain")
ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v else "0"))
# no legend: the colours are those of the kernels in A (same order, named in the caption)

# C, D columns: KNN hard, KNN soft | CPD hard, CPD soft
XS = [12, 50, 95, 133]
W = 33
COLS = [("hard", "MDS_ground_truth_KNN", KNN4, "KNN"), ("soft", "MDS_ground_truth_KNN", KNN4, "KNN"),
        ("hard", "MDS_ground_truth_CPD", CPD4, "CPD"), ("soft", "MDS_ground_truth_CPD", CPD4, "CPD")]
TITLE = {"hard": "Hard RGG", "soft": "Soft RGG"}

yC = 48
L(1, 37, "C")
for j, (ker, m, pal, lab) in enumerate(COLS):
    ax = ax_at(XS[j], yC, W, W)
    sub = T[T.kernel == ker]
    for fe, c in zip(FE_SHOW, pal):
        g = sub[np.isclose(sub.intended_false_edges_ratio, fe)].sort_values("edge_density")
        ax.plot(g.edge_density, g[m], "-o", color=c, lw=0.75, ms=1.6, mew=0)
        NUM.append(f"C {ker} {lab} fe {fe}: n {len(g)}, max {g[m].max():.2f} at D {g.edge_density[g[m].idxmax()]:.2f}")
    ax.set_xlim(0, 1); ax.set_ylim(-0.02, 1.04); ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_title(TITLE[ker], fontsize=8, pad=2)
    ax.set_xlabel("D", labelpad=1, fontsize=8)
    if j in (0, 2):
        ax.set_ylabel(f"{lab}" + r"$_{\mathrm{rec}}$", labelpad=1, fontsize=8)
    else:
        ax.set_yticklabels([])
# one legend for the row: each false-edge share as a KNN/CPD marker pair
hs = [(Line2D([], [], color=k_, marker="o", ms=3, lw=0.75), Line2D([], [], color=c_, marker="o", ms=3, lw=0.75))
      for k_, c_ in zip(KNN4, CPD4)]
f.legend(hs, [f"{x:.1f}" for x in FE_SHOW], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, ncol=4,
         frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(52 / 170, 1 - 42 / H1), handlelength=2.6,
         columnspacing=1.2, handletextpad=0.4, borderaxespad=0)
f.text(50 / 170, 1 - 42 / H1, "False edges ratio", fontsize=7, ha="right", va="center")

yD = 95
L(1, 89, "D")
for j, (ker, m, pal, lab) in enumerate(COLS):
    ax = ax_at(XS[j], yD, W, W)
    sub = T[T.kernel == ker][[m, "kernel_cpd"]].dropna()
    ax.plot([0, 1], [0, 1], color="k", lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.scatter(sub[m], sub.kernel_cpd, s=2.5, c=pal[1], lw=0, zorder=2)
    rho = spearman(sub[m], sub.kernel_cpd)
    ax.text(0.04, 0.97, f"ρ = {rho:.2f}", transform=ax.transAxes, fontsize=7, va="top")
    NUM.append(f"D {ker} {lab}: n {len(sub)}, Spearman rho {rho:.2f} (rho^2 {rho ** 2:.2f})")
    ax.set_xlim(-0.02, 1.04); ax.set_ylim(-0.02, 1.04); ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_xlabel(f"{lab}" + r"$_{\mathrm{rec}}$", labelpad=1, fontsize=8)
    if j in (0, 2):
        ax.set_ylabel("viewpoint score", labelpad=1, fontsize=8)   # main text renamed CPD_vp (Overleaf 1ce0cca)
    else:
        ax.set_yticklabels([])
S.save(f, OUT, f"{a.stem}_AD")

# ---------------------------------------------------------------- maps E-G (fig6_rules, unchanged) and merge
fm = F6.build_s7_min("EFG", contours=False, link=True)   # David 27 Nov: no density lines in E (and F, the pair)
S.save(fm, OUT, f"{a.stem}_EFG")
NUM += F6.NUM

import pymupdf as fz  # noqa: E402
top, bot = fz.open(OUT / f"{a.stem}_AD.pdf"), fz.open(OUT / f"{a.stem}_EFG.pdf")
wt, ht, hb = top[0].rect.width, top[0].rect.height, bot[0].rect.height
doc = fz.open()
pg = doc.new_page(width=wt, height=ht + hb)
pg.show_pdf_page(fz.Rect(0, 0, wt, ht), top, 0)
pg.show_pdf_page(fz.Rect(0, ht, wt, ht + hb), bot, 0)
doc.save(OUT / f"{a.stem}_merged.pdf")
pg.get_pixmap(dpi=300).save(OUT / f"{a.stem}_merged.png")
NUM.append(f"merged: {wt / 72 * 25.4:.1f} x {(ht + hb) / 72 * 25.4:.1f} mm")
(OUT / f"{a.stem}_numbers.txt").write_text("\n".join(NUM) + "\n")
print("\n".join(NUM))
