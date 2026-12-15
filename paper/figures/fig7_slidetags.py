"""Paper Fig 7: Slide-tags mouse embryo (= May draft Fig 6, look kept). Rebuilt 2026-10-29.

Changes vs the May figure (David, 29 Oct; knowledge/runplan_2026-10-29_figures_priorities.md stream 2):
  b, d, e  mixture fit with 2-um bins (audit F1, runs/2026-10-12_e4_mixture_refit); t = 1-4 unchanged.
  d        LCC fraction is now of all 4,622 cells (May: of the cells that have >= 1 edge).
  f        phase map simulated on the mouse's own positions (bead-level twin, R9), real mouse marked.
  g        whole-sample predicted (v4, promiscuity/guideline.py predict_cpd) vs measured CPD, mouse (R10).
  h-k      raw injection sweep (not the 'corrected' files); amounts as links per cell; best = max KNN per threshold.

Inputs (all results files; nothing is recomputed except the closed-form v4 prediction):
  external/spatial-graph-algorithms/data/experimental/mouse_embryo_bipartite/original_positions.csv   a
  runs/2026-10-12_e4_mixture_refit/mixture_stats_mouse.csv                                         b, d, e
  paper/data/slidetags_mouse_legacy_summary.csv (mouse rows of the May pipeline's summary)  c, d (n_nodes_cc)
  runs/2026-10-29_fig7/data/mixture_hist_t{1..4}.csv     e  (scripts/fig7_slidetags_precompute.py)
  runs/2026-10-16_prediction/e1_with_theory.csv          f  (twin grid, runs/2026-10-15_mouse/twin_grid)
  runs/2026-10-15_mouse/census/results.jsonl             g  (mouse measured + v4 inputs)
  runs/2026-10-29_fig7/data/h_t1_hist.csv                h
  runs/2026-10-29_fig7/data/sweep_raw.csv                i, j
  runs/2026-10-29_fig7/data/alignment_t{1,8}.csv         k
Legacy (git-ignored) sources are listed in paper/data/MANIFEST.csv with sha256.

Outputs: runs/2026-10-29_fig7/fig7.{png,pdf} + fig7_slidetags_numbers.txt; paper/source_data/fig7_<panel>.csv (one per panel a-k).
  .venv/bin/python paper/figures/fig7_slidetags.py [--out DIR] [--source-data DIR] [--variant inject]   (paper/run_all.py passes both)
  --variant inject (7-D, David 17 Nov): g = measured vs v4-predicted CPD on the injected mouse (R3b) -> runs/2026-11-17_fig_changes/fig7_inject.*
  --variant inject2 (7-E, 25 Nov): as 7-D, but g's prediction is the pre-registered typical-path-compression rule (cbarC,
      runs/2026-11-25_fig7_inject_prediction/SPEC.md; inputs and predictions in inject_predictions.csv) -> that folder, fig7_inject2.*
  --variant inject3 (7-F, 25 Nov, illustration for David): as 7-D, but g's predictions are the viewpoint score calibrated
      on simulations (runs/2026-11-25_vp_calibration, SPEC_vp.md; FAILED its pre-registered test): dashed = calibrated on
      all simulations (primary rule), dotted = calibrated on the simulated injection twins -> that folder, fig7_inject3.*
  --variant inject2b / inject3b (7-H / 7-G, 25 Nov, David: panel G hard to read): g = rescue points instead of curves.
      One row per injection scheme and threshold; filled dot = measured m* (first injected links per cell with whole CPD
      >= 0.5), open markers = predicted m*, grey band = within 2x of measured (the pre-registered pass zone). 2b: cbarC
      (+ frozen v4); 3b: viewpoint score, two calibrations (+ cbarC). I -> K connectors redrawn as in May (from the ovals).
  --variant inject2c (7-I, 25 Nov): g = predicted vs measured whole CPD, one point per injected mouse graph (66: two
      injection schemes x t = 1, 3, 5 x 11 amounts), left previous rule (frozen v4), right new rule (cbarC); diagonal =
      perfect prediction. I -> K connectors as in 2b.
  --variant inject3c (7-J): as inject2c, viewpoint score calibrated on all simulations (left) / on mouse twins (right).
  --variant inject2d (7-K): predicted vs measured CPD, one plot per threshold t = 1, 3, 5; new rule (blue) and v4 (grey).
  --variant inject4 (7-L, David 25 Nov): panel d also shows the mouse's whole-sample CPD; the twin phase map (old f) is
      dropped; f = predicted vs measured CPD on the injected mouse per t = 1, 3, 5, prediction = viewpoint score calibrated
      on simulated copies of the mouse (runs/2026-11-25_vp_calibration, C_twin), shortest-pairs injection only (as h-j);
      colour = added links per cell. Old h-k are relettered g-j.
  --variant inject5 (7-M): as inject4, but f has no header text, six thresholds t = 1-6 (t = 2, 4, 6 from
      runs/2026-11-25_vp_calibration/inject_more_t.csv, added after the pre-registered test), colour = added edges per cell,
      dashed diagonal, no grid lines. Caption: runs/2026-11-25_vp_calibration/fig7_inject5_caption.md.
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.spatial import KDTree

os.nice(19)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import promiscuity.guideline as G  # noqa: E402

import argparse  # noqa: E402
_ap = argparse.ArgumentParser()
_ap.add_argument("--out", default=str(ROOT / "runs/2026-10-29_fig7"))
_ap.add_argument("--source-data", default=str(ROOT / "paper/source_data"))
_ap.add_argument("--variant", choices=["main", "inject", "inject2", "inject3", "inject2b", "inject3b", "inject2c", "inject3c", "inject2d", "inject4", "inject5", "inject6", "inject7", "inject8", "inject9", "inject10", "inject11", "inject12", "inject13"], default="main")
_args = _ap.parse_args()
VARIANT = _args.variant
OUT = Path(_args.out)
DATA = ROOT / "runs/2026-10-29_fig7/data"   # inputs (precomputed), independent of --out
SRC = Path(_args.source_data)
STEM = "fig7"
if VARIANT == "inject":   # 7-D (David, 17 Nov): panel g = prediction on the injected mouse
    OUT = ROOT / "runs/2026-11-17_fig_changes"; SRC = OUT / "source_fig7_inject"; STEM = "fig7_inject"
if VARIANT == "inject2":  # 7-E (25 Nov): panel g = pre-registered cbarC rule on the injected mouse
    OUT = ROOT / "runs/2026-11-25_fig7_inject_prediction"; SRC = OUT / "source_fig7_inject2"; STEM = "fig7_inject2"
if VARIANT == "inject2b":  # 7-H (25 Nov): as 7-E, panel g = rescue points (cbarC, frozen v4)
    OUT = ROOT / "runs/2026-11-25_fig7_inject_prediction"; SRC = OUT / "source_fig7_inject2b"; STEM = "fig7_inject2b"
if VARIANT == "inject2c":  # 7-I (25 Nov, David: "we want to predict CPD"): panel g = predicted vs measured CPD
    OUT = ROOT / "runs/2026-11-25_fig7_inject_prediction"; SRC = OUT / "source_fig7_inject2c"; STEM = "fig7_inject2c"
if VARIANT == "inject3c":  # 7-J (25 Nov): as 7-I, for the viewpoint score (two calibrations; illustration, failed its test)
    OUT = ROOT / "runs/2026-11-25_vp_calibration"; SRC = OUT / "source_fig7_inject3c"; STEM = "fig7_inject3c"
if VARIANT == "inject2d":  # 7-K (25 Nov): predicted vs measured CPD per threshold t = 1, 3, 5 (new rule and v4)
    OUT = ROOT / "runs/2026-11-25_fig7_inject_prediction"; SRC = OUT / "source_fig7_inject2d"; STEM = "fig7_inject2d"
if VARIANT == "inject4":  # 7-L (25 Nov, David): D gains CPD; old F dropped; F = viewpoint prediction per t; H-K -> G-J
    OUT = ROOT / "runs/2026-11-25_vp_calibration"; SRC = OUT / "source_fig7_inject4"; STEM = "fig7_inject4"
if VARIANT == "inject5":  # 7-M (25 Nov, David on 7-L): F without header text, t = 1-6, "added edges", dashed diagonal, no grid
    OUT = ROOT / "runs/2026-11-25_vp_calibration"; SRC = OUT / "source_fig7_inject5"; STEM = "fig7_inject5"
if VARIANT == "inject6":  # 7-N (25 Nov, David on 7-M): E thresholds 2 and 3 swapped; F taller (fills the gap above H); one "Measured CPD"
    OUT = ROOT / "runs/2026-11-25_fig_changes"; SRC = OUT / "source_fig7_inject6"; STEM = "fig7_inject6"
if VARIANT == "inject7":  # 7-O (25 Nov, David on 7-N): F taller still; H y-axis "Accuracy", CPD 0.9956 shown as 0.99; longer neck on the H -> J arrow
    OUT = ROOT / "runs/2026-11-25_fig_changes"; SRC = OUT / "source_fig7_inject7"; STEM = "fig7_inject7"
if VARIANT == "inject8":  # 7-P (25 Nov, David on 7-O): D right axis black, "LCC fraction and CPD"; J colour bar with a flat end (no extend triangle)
    OUT = ROOT / "runs/2026-11-25_fig_changes"; SRC = OUT / "source_fig7_inject8"; STEM = "fig7_inject8"
if VARIANT == "inject9":  # 7-Q (26 Nov, print standard): 7-P rebuilt at 170 x <= 200 mm, Arial, 9/7/6 pt (block before plt.figure)
    OUT = ROOT / "runs/2026-11-26_figure_fonts/fig7"; SRC = OUT / "source_fig7_inject9"; STEM = "fig7_inject9"
if VARIANT == "inject10":  # 7-R (26 Nov, standard v2): 7-Q with letters 10 / labels 8 / ticks 7 pt, no grey lines or text, no italics
    OUT = ROOT / "runs/2026-11-26_figure_fonts/fig7"; SRC = OUT / "source_fig7_inject10"; STEM = "fig7_inject10"
if VARIANT == "inject11":  # 7-S (26 Nov): 7-R + David's Inkscape edit (shorter G -> I connector)
    OUT = ROOT / "runs/2026-11-26_figure_fonts/fig7"; SRC = OUT / "source_fig7_inject11"; STEM = "fig7_inject11"
if VARIANT == "inject12":  # 7-T (26 Nov): 7-S with the panel F "t = n" headers not bold (David)
    OUT = ROOT / "runs/2026-11-26_figure_fonts/fig7"; SRC = OUT / "source_fig7_inject12"; STEM = "fig7_inject12"
if VARIANT == "inject13":  # 7-U (26 Nov): 7-T with log minor ticks on panel I's y-axis (David)
    OUT = ROOT / "runs/2026-11-26_figure_fonts/fig7"; SRC = OUT / "source_fig7_inject13"; STEM = "fig7_inject13"
INJ8 = VARIANT == "inject8"
INJ7 = VARIANT in ("inject7", "inject8")
INJ6 = VARIANT in ("inject6", "inject7", "inject8")
if INJ6:
    VARIANT = "inject5"   # everything else exactly as 7-M
if VARIANT == "inject3b":  # 7-G (25 Nov): as 7-F, panel g = rescue points (viewpoint score, two calibrations; cbarC)
    OUT = ROOT / "runs/2026-11-25_vp_calibration"; SRC = OUT / "source_fig7_inject3b"; STEM = "fig7_inject3b"
if VARIANT == "inject3":  # 7-F (25 Nov, illustration): panel g = viewpoint score, two simulation calibrations
    OUT = ROOT / "runs/2026-11-25_vp_calibration"; SRC = OUT / "source_fig7_inject3"; STEM = "fig7_inject3"
# paper/build_final.py: PAPER_OUT_DIR redirects every output (figure, numbers, source data) away from runs/
if os.environ.get("PAPER_OUT_DIR"):
    OUT = Path(os.environ["PAPER_OUT_DIR"]); SRC = OUT / "source_data"
SRC.mkdir(parents=True, exist_ok=True)
N_CELLS = 4622
POS = ROOT / "external/spatial-graph-algorithms/data/experimental/mouse_embryo_bipartite/original_positions.csv"
LEGACY_SUMMARY = ROOT / "paper/data/slidetags_mouse_legacy_summary.csv"   # mouse rows of the May pipeline's summary_all_datasets.csv

# ---- May style (figures_mouse_scientific.py / figures_mouse_positions.py) ----
matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "lines.linewidth": 1.0, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
})
C_OBS, C_TRUE, C_FALSE, C_MIX = "#BDBDBD", "#009ADE", "#FF1F5B", "#1A1A1A"
C_LCC, C_ADDED, C_BASE, C_KNN, C_CPD = "#00CD6C", "#1DB954", "#BBBBBB", "#F28522", "#009ADE"
GDV = ["#FF1F5B", "#00CD6C", "#009ADE", "#AF58BA", "#FFC61E", "#F28522", "#00A1B1", "#A6761D"]
NEURON_CMAP = LinearSegmentedColormap.from_list(
    "neuron_orange_red", ["#FFF3B2", "#FED976", "#FEB24C", "#FD8D3C", "#FC4E2A", "#E31A1C", "#B10026"])
kfmt = mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6 else (f"{x/1e3:.0f}k" if x >= 1000 else f"{int(x)}"))


REMAP = {"g": None, "h": "g", "i": "h", "j": "i", "k": "j"} if VARIANT in ("inject4", "inject5") else {}


def letter(fig, x, y, s):
    s = REMAP.get(s, s)
    if s is None:
        return
    fig.text(x, y, s.upper(), fontsize=13, fontweight="bold", va="top", ha="left")   # bold capitals (Cell Press)


def save_csv(df, panel):
    df.to_csv(SRC / f"fig7_{panel}.csv", index=False)


def rebin(df, k):
    """Merge k consecutive 2-um bins."""
    g = np.arange(len(df)) // k
    agg = {c: "sum" for c in df.columns if c not in ("lo", "hi")}
    out = df.groupby(g).agg({"lo": "min", "hi": "max", **agg})
    out["mid"] = 0.5 * (out.lo + out.hi)
    return out


# ---- copied from legacy figures_mouse_positions.py (cell-type colours, Procrustes) ----
def color_map_for(types):
    rest = [c for c in GDV if c not in ("#F28522", "#009ADE")]
    cmap, i = {}, 0
    for ct in sorted(set(types)):
        k = ct.strip().lower()
        if k.startswith("neuron"):
            cmap[ct] = "#F28522"
        elif "radial" in k and "glia" in k:
            cmap[ct] = "#009ADE"
        else:
            cmap[ct] = rest[i % len(rest)]; i += 1
    return cmap


def neuron_density_colors(points, alpha=0.42, k_neighbors=8):
    d, _ = KDTree(points).query(points, k=min(k_neighbors + 1, len(points)))
    dens = 1.0 / np.maximum(d[:, 1:].mean(1), 1e-9)
    lo, hi = np.percentile(dens, 5), np.percentile(dens, 95)
    rgba = NEURON_CMAP(np.clip((dens - lo) / (hi - lo), 0, 1))
    rgba[:, 3] = alpha
    return rgba


def procrustes_align(X, Y):
    Xm = X.mean(0)
    Xc, Yc = X - Xm, Y - Y.mean(0)
    nX, nY = np.linalg.norm(Xc), np.linalg.norm(Yc)
    Xn, Yn = Xc / nX, Yc / nY
    best_err, best = np.inf, None
    for flip in [1, -1]:
        Yf = Yn * np.array([flip, 1.0])
        U, S, Vt = np.linalg.svd(Xn.T @ Yf)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = U @ Vt
        al = (Yc * np.array([flip, 1.0])) @ R.T * (S.sum() * nX / nY) + Xm
        err = np.linalg.norm(X - al)
        if err < best_err:
            best_err, best = err, al
    return best


# ---- data ----
stats = pd.read_csv(ROOT / "runs/2026-10-12_e4_mixture_refit/mixture_stats_mouse.csv").set_index("threshold").loc[1:10]
leg = pd.read_csv(LEGACY_SUMMARY)
leg = leg[leg.dataset == "mouse"].set_index("bead_threshold").loc[1:10]
cen = pd.DataFrame([json.loads(l) for l in open(ROOT / "runs/2026-10-15_mouse/census/results.jsonl")]).set_index("t")
sw = pd.read_csv(DATA / "sweep_raw.csv")
best = sw.loc[sw.groupby("threshold").KNN.idxmax()].set_index("threshold")

if VARIANT in ("inject9", "inject10", "inject11", "inject12", "inject13"):
    _lay = Path(__file__).with_name(f"fig7_{VARIANT}_layout.py")
    exec(compile(open(_lay).read(), _lay.name, "exec"))
    sys.exit(0)

fig = plt.figure(figsize=(548 / 72, 812 / 72))
SRC.mkdir(parents=True, exist_ok=True)

# =========================== a: ground truth ===========================
P = pd.read_csv(POS)
P["grp"] = np.where(P.label.str.startswith("Neuron"), "Neuron", P.label)
ax = fig.add_axes([0.075, 0.715, 0.37, 0.27])
cmap = color_map_for(P.grp)
recs = []
for ct in sorted(P.grp.unique()):
    sub = P[P.grp == ct]
    pts = sub[["x", "y"]].to_numpy(float)
    if ct == "Neuron":
        col = neuron_density_colors(pts)
        ax.scatter(pts[:, 0], pts[:, 1], s=2.2, c=col, edgecolors="none", rasterized=True)
    else:
        ax.scatter(pts[:, 0], pts[:, 1], s=2.2, color=cmap[ct], alpha=0.76, edgecolors="none", rasterized=True)
    recs.append(sub.assign(group=ct)[["node_id", "x", "y", "label", "group"]])
save_csv(pd.concat(recs), "a")
ax.set_aspect("equal")
ax.set_xlabel("x (µm)", fontsize=8); ax.set_ylabel("y (µm)", fontsize=8)
ax.tick_params(labelsize=7)
handles = [tuple(Line2D([], [], marker="s", ls="None", ms=3.5, mfc=NEURON_CMAP(l), mec="none") for l in np.linspace(.12, .95, 6))]
labels = ["Neuron types"]
for ct in sorted(P.grp.unique()):
    if ct != "Neuron":
        handles.append(Line2D([], [], marker="o", ls="None", ms=3.5, mfc=cmap[ct], mec="none", alpha=.9)); labels.append(ct)
ax.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, frameon=False, fontsize=5.5,
          loc="lower left", borderaxespad=0.1, handletextpad=0.4, labelspacing=0.25)
letter(fig, 0.01, 0.995, "a")

ts10 = np.arange(1, 11)
# =========================== b: pi_true / pi_false (refit) ===========================
ax = fig.add_axes([0.535, 0.86, 0.19, 0.125])
ax.plot(ts10, stats.pi_true, "o-", color=C_TRUE, ms=3, label=r"$\pi_\mathrm{true}$")
ax.plot(ts10, stats.pi_false, "s--", color=C_FALSE, ms=3, label=r"$\pi_\mathrm{false}$")
ax.fill_between(ts10, stats.pi_true, alpha=0.12, color=C_TRUE, lw=0)
ax.fill_between(ts10, stats.pi_false, alpha=0.12, color=C_FALSE, lw=0)
ax.axhline(0.5, color="gray", lw=0.5, ls=":", alpha=0.5)
ax.set(ylim=(-0.04, 1.05), xticks=ts10, ylabel="Edge fraction", xlabel="Bead-sharing threshold")
ax.legend(frameon=False, loc="center right", handlelength=1.6)
save_csv(pd.DataFrame(dict(threshold=ts10, pi_true=stats.pi_true.values, pi_false=stats.pi_false.values,
                           sigma_um=stats.sigma_rayleigh.values, source="runs/2026-10-12_e4_mixture_refit/mixture_stats_mouse.csv")), "b")
letter(fig, 0.475, 0.995, "b")

# =========================== c: edge length vs random ===========================
ax = fig.add_axes([0.80, 0.86, 0.19, 0.125])
om, osd = leg.gt_edge_length_mean.values, leg.gt_edge_length_std.values
rm, rsd = leg.random_mean_edge_length.values, leg.random_std_edge_length.values
ax.plot(ts10, om, "D--", color=C_TRUE, ms=2.8, label="Observed edges")
ax.fill_between(ts10, np.maximum(om - osd, 0), om + osd, alpha=0.10, color=C_TRUE, lw=0)
ax.plot(ts10, rm, "s:", color=C_FALSE, ms=2.8, label="Random pairs")
ax.fill_between(ts10, np.maximum(rm - rsd, 0), rm + rsd, alpha=0.08, color=C_FALSE, lw=0)
ax.set(xticks=ts10, ylim=(0, 1900), ylabel="Edge length (µm)", xlabel="Bead-sharing threshold")
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.02, 1.08), handlelength=1.6)
save_csv(pd.DataFrame(dict(threshold=ts10, observed_mean_um=om, observed_sd_um=osd, random_mean_um=rm, random_sd_um=rsd,
                           source="legacy summary_all_datasets.csv (mouse rows); band = mean ± SD clipped at 0")), "c")
letter(fig, 0.745, 0.995, "c")

# =========================== d: densities + LCC fraction ===========================
ax = fig.add_axes([0.535, 0.715, 0.385, 0.105])
lccf = leg.n_nodes_cc.values / N_CELLS
ax.semilogy(ts10, stats.true_edge_density, "o-", color=C_TRUE, ms=3, label="True density")
ax.semilogy(ts10, stats.false_edge_density, "s--", color=C_FALSE, ms=3, label="False density")
ax.semilogy(ts10, stats.total_edge_density, "^:", color="gray", ms=2.6, lw=0.8, alpha=0.75, label="Total density")
ax.set(xticks=ts10, xlabel="Bead-sharing threshold", ylabel="Edge density")
ax2 = ax.twinx()
ax2.spines["right"].set_visible(True); ax2.spines["right"].set_edgecolor(C_LCC)
ax2.plot(ts10, lccf, "D-.", color=C_LCC, ms=3, label="LCC fraction")
ax2.set_ylim(-0.04, 1.08); ax2.set_ylabel("LCC fraction (of all cells)", color=C_LCC)
if VARIANT in ("inject4", "inject5"):   # whole-sample CPD of the mouse (census; t = 9 not computed)
    cpd_t = [t for t in ts10 if t in cen.index]
    cpd_v = [float((cen.loc[t, "n_lcc"] / cen.loc[t, "n"] >= .5) * (cen.loc[t].get("lcc_cpd_smacof_ci") or 0)) for t in cpd_t]
    ax2.plot(cpd_t, cpd_v, "o-", color="k", ms=3, lw=1.2, label="CPD")
    ax2.set_ylabel("LCC fraction and CPD" if INJ8 else "LCC fraction, CPD", color="k" if INJ8 else C_LCC)
ax2.tick_params(axis="y", labelcolor="k" if INJ8 else C_LCC)
if INJ8:
    ax2.spines["right"].set_edgecolor("k")
hs = [Line2D([0], [0], color=C_TRUE, marker="o", ms=3), Line2D([0], [0], color=C_FALSE, marker="s", ls="--", ms=3),
      Line2D([0], [0], color="gray", marker="^", ls=":", ms=2.6, lw=.8), Line2D([0], [0], color=C_LCC, marker="D", ls="-.", ms=3)]
if VARIANT in ("inject4", "inject5"):
    hs.append(Line2D([0], [0], color="k", marker="o", ms=3, lw=1.2))
ax.legend(hs, ["True density", "False density", "Total density", "LCC fraction"] + (["CPD (whole sample)"] if VARIANT in ("inject4", "inject5") else []),
          frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.05), handlelength=2.2)
save_csv(pd.DataFrame(dict(threshold=ts10, true_density=stats.true_edge_density.values,
                           false_density=stats.false_edge_density.values, total_density=stats.total_edge_density.values,
                           n_lcc=leg.n_nodes_cc.values, lcc_fraction_of_4622=lccf)).assign(**({} if VARIANT not in ("inject4", "inject5") else dict(
    whole_cpd=lambda x: [float((cen.loc[t, "n_lcc"] / cen.loc[t, "n"] >= .5) * (cen.loc[t].get("lcc_cpd_smacof_ci") or 0))
                         if t in cen.index else np.nan for t in x.threshold]))), "d")
letter(fig, 0.475, 0.835, "d")

# =========================== e: mixture fits t = 1-4 (2-um refit, shown in 20-um bins) ===========================
erows = []
boxes = {1: [0.075, 0.535, 0.17, 0.105], 2: [0.30, 0.535, 0.17, 0.105],
         3: [0.075, 0.385, 0.17, 0.105], 4: [0.30, 0.385, 0.17, 0.105]}
if INJ6:   # David 25 Nov: thresholds 2 and 3 swap places (top row 1, 3; bottom row 2, 4)
    boxes[2], boxes[3] = boxes[3], boxes[2]
LEFT_E, LEG_E = ((1, 2), 3) if INJ6 else ((1, 3), 2)
for t, box in boxes.items():
    h = rebin(pd.read_csv(DATA / f"mixture_hist_t{t}.csv"), 10)
    if t == 1:
        cum = np.cumsum(h.false_fit) / h.false_fit.sum()
        d_max = float(h.hi.values[np.searchsorted(cum, 0.98)])   # 98th pct of all-pair distances (as May)
    h = h[h.lo < d_max]
    ax = fig.add_axes(box)
    bw = float((h.hi - h.lo).iloc[0])
    ax.bar(h.mid, h.n_obs, width=bw * 0.9, color=C_OBS, alpha=0.55, zorder=1, rasterized=True)
    ax.fill_between(h.mid, h.false_fit, alpha=0.15, color=C_FALSE, zorder=2, lw=0)
    ax.plot(h.mid, h.false_fit, color=C_FALSE, lw=0.9, zorder=3, label="False (all pairs)")
    ax.fill_between(h.mid, h.true_fit, alpha=0.15, color=C_TRUE, zorder=2, lw=0)
    ax.plot(h.mid, h.true_fit, color=C_TRUE, lw=0.9, zorder=3, label="True (Rayleigh)")
    ax.plot(h.mid, h.true_fit + h.false_fit, color=C_MIX, lw=0.8, ls="--", zorder=4, label="Mixture")
    ax.set(xlim=(0, d_max), ylim=(0, max(h.n_obs.max(), (h.true_fit + h.false_fit).max()) * 1.45))
    ax.set_title(f"Bead threshold ≥ {t}", pad=2)
    ax.yaxis.set_major_formatter(kfmt)
    ax.set_xlabel("Edge length (µm)", labelpad=1)
    if t in LEFT_E:
        ax.set_ylabel("Edge count")
    r = stats.loc[t]
    ax.text(0.98, 0.95, f"π$_t$ = {r.pi_true:.2f}   σ = {r.sigma_rayleigh:.0f} µm\nn = {int(r.n_edges):,}",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.5, linespacing=1.4)
    if t == LEG_E:
        ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.42), fontsize=5.5, handlelength=1.5)
    erows.append(h.assign(threshold=t)[["threshold", "lo", "hi", "n_obs", "true_fit", "false_fit"]])
save_csv(pd.concat(erows).rename(columns={"lo": "bin_lo_um", "hi": "bin_hi_um", "true_fit": "true_expected",
                                          "false_fit": "false_expected"}), "e")
letter(fig, 0.01, 0.665, "e")

# =========================== f: twin phase map (R9) ===========================
d = pd.read_csv(ROOT / "runs/2026-10-16_prediction/e1_with_theory.csv")
d = d[d.sigma == 12].copy()
d["whole"] = np.where(d.lcc_frac >= .5, d.lcc_cpd.fillna(0), 0)
med = d.groupby(["mult", "f", "t"]).whole.median().reset_index()
bb = med.loc[med.groupby(["mult", "f"]).whole.idxmax()]
pv = bb.pivot_table(index="mult", columns="f", values="whole")
tv = bb.pivot_table(index="mult", columns="f", values="t")
ax = fig.add_axes([0.575, 0.535, 0.33, 0.105])
im = ax.imshow(pv.values, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=1)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        v = pv.values[i, j]
        ax.text(j, i + (0.17 if (pv.columns[j] == 0.8 and pv.index[i] == 1.0) else 0), f"{v:.2f}", ha="center", va="center",
                fontsize=5.5, color="w" if v > .6 else "#333333")
ax.set_xticks(range(pv.shape[1]), [f"{c:g}" for c in pv.columns])
ax.set_yticks(range(pv.shape[0]), [f"{m:g}×" for m in pv.index])
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
jm, im_ = list(pv.columns).index(0.8), list(pv.index).index(1.0)
ax.add_patch(Rectangle((jm - .5, im_ - .5), 1, 1, fill=False, ec="k", lw=1.2))
ax.text(jm, im_ - 0.22, "mouse", ha="center", va="center", fontsize=5.5, fontweight="bold")
ax.set_xlabel("Floor share of bead captures", labelpad=1)
ax.set_ylabel("Captures per cell\n(× real)")
cax = fig.add_axes([0.915, 0.535, 0.010, 0.105])
cb = fig.colorbar(im, cax=cax); cb.set_label("CPD", labelpad=2); cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=5.5)
save_csv(bb.rename(columns={"mult": "captures_x_real", "f": "floor_share", "whole": "best_whole_embryo_cpd",
                            "t": "best_threshold"}).assign(sigma_um=12, seeds=2, statistic="median over seeds, max over t"), "f")
if VARIANT in ("inject4", "inject5"):   # old f (twin phase map) dropped; its slot and g's become the new f
    ax.remove(); cax.remove()
letter(fig, 0.475, 0.665, "f")

if VARIANT == "main":
    raise SystemExit("variant 'main' (the May panel g) is not part of the published figure")

elif VARIANT == "inject4":
    from matplotlib.colors import LogNorm
    pv = pd.read_csv(ROOT / "runs/2026-11-25_vp_calibration/vp_predictions.csv").query("kind == 'legacy'").copy()
    norm_m = Normalize(vmin=0, vmax=np.log10(601))
    cm_m = plt.cm.viridis_r
    fig.text(0.535, 0.657, "Predicting the injected mouse", fontsize=7.5, fontweight="bold", va="top")
    fig.text(0.535, 0.643, "Each point: the mouse graph at threshold t plus m added correct links per cell\n"
             "(links between the closest cells, as in G–I). Predicted CPD: the graph's viewpoint\n"
             "score, converted to CPD using simulated copies of this mouse with the same added links.",
             fontsize=5.6, va="top", color="0.25", linespacing=1.3)
    for i, t in enumerate((1, 3, 5)):
        ax = fig.add_axes([0.54 + i * 0.142, 0.462, 0.122, 0.118])
        g = pv[pv.t == t].sort_values("m")
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.7, zorder=1)
        ax.axhline(0.5, color="0.9", lw=0.5, zorder=0); ax.axvline(0.5, color="0.9", lw=0.5, zorder=0)
        ax.plot(g.cpd_whole, g.p_vp_C_twin, "-", color="0.8", lw=0.6, zorder=2)
        ax.scatter(g.cpd_whole, g.p_vp_C_twin, c=cm_m(norm_m(np.log10(1 + g.m))), s=14, edgecolor="0.2", lw=0.3, zorder=3)
        e = float(np.abs(g.p_vp_C_twin - g.cpd_whole).mean())
        ax.set(xlim=(-0.03, 1.0), ylim=(-0.03, 1.0), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        ax.set_title(f"t = {t}", fontsize=6.5, pad=9)
        ax.text(0.5, 1.02, f"mean error {e:.2f}", transform=ax.transAxes, ha="center", va="bottom", fontsize=5.3, color="0.35")
        ax.set_xlabel("Measured CPD", labelpad=1)
        if i == 0:
            ax.set_ylabel("Predicted CPD", labelpad=1)
        else:
            ax.set_yticklabels([])
    cax = fig.add_axes([0.54 + 2 * 0.142 + 0.13, 0.462, 0.007, 0.118])
    cb = fig.colorbar(ScalarMappable(norm=norm_m, cmap=cm_m), cax=cax, ticks=np.log10(1 + np.array([0, 10, 100, 600])))
    cb.ax.set_yticklabels(["0", "10", "100", "600"]); cb.ax.tick_params(labelsize=5)
    cb.set_label("Added links per cell", fontsize=5.5, labelpad=1); cb.outline.set_linewidth(0.4)
    fig.text(0.54, 0.428, "Grey line: perfect prediction. Points are joined in order of added links.", fontsize=5.3, color="0.35", va="top")
    save_csv(pv[["t", "m", "k", "lcc_frac", "cpd_whole", "vp", "p_vp_C_twin"]].rename(columns={
        "m": "added_links_per_cell", "k": "mean_degree", "cpd_whole": "measured_whole_cpd", "vp": "viewpoint_r2",
        "p_vp_C_twin": "predicted_cpd_viewpoint_calibrated_on_mouse_copies"}).assign(
        injection="shortest pairs (legacy, R3b)", calibration="isotonic, simulated injection twins (runs/2026-11-25_vp_calibration)"), "g")
    inj = pv
    m_meas = m_pred = np.array([]); ton = pd.DataFrame(dict(cpd=[])); t_pred = np.array([])
elif VARIANT == "inject5":
    pv = pd.concat([pd.read_csv(ROOT / "runs/2026-11-25_vp_calibration/vp_predictions.csv").query("kind == 'legacy'"),
                    pd.read_csv(ROOT / "runs/2026-11-25_vp_calibration/inject_more_t.csv")], ignore_index=True)
    assert sorted(pv.t.unique()) == [1, 2, 3, 4, 5, 6] and len(pv) == 66
    norm_m = Normalize(vmin=0, vmax=np.log10(601))
    cm_m = plt.cm.viridis_r
    W_, H_, X0, Y0, DX, DY = 0.112, 0.092, 0.548, 0.548, 0.13, 0.13
    if INJ6:   # taller plots, same top edge (0.64); bottom row ends lower, into the old gap above H
        H_, DY = 0.106, 0.128; Y0 = 0.64 - H_
        if INJ7:   # top raised to 0.65, bottom row ends at 0.392 (7-N: 0.406)
            H_, DY = 0.12, 0.138; Y0 = 0.65 - H_
    for i, t in enumerate(range(1, 7)):
        r, c = divmod(i, 3)
        ax = fig.add_axes([X0 + c * DX, Y0 - r * DY, W_, H_])
        g = pv[pv.t == t].sort_values("m")
        ax.plot([0, 1], [0, 1], color="0.45", lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.plot(g.cpd_whole, g.p_vp_C_twin, "-", color="0.8", lw=0.6, zorder=2)
        ax.scatter(g.cpd_whole, g.p_vp_C_twin, c=cm_m(norm_m(np.log10(1 + g.m))), s=13, edgecolor="0.2", lw=0.3, zorder=3)
        e = float(np.abs(g.p_vp_C_twin - g.cpd_whole).mean())
        ax.set(xlim=(-0.03, 1.0), ylim=(-0.03, 1.0), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        ax.text(0.04, 0.97, f"t = {t}", transform=ax.transAxes, fontsize=6.5, va="top", fontweight="bold")
        ax.text(0.04, 0.84, f"error {e:.2f}", transform=ax.transAxes, fontsize=5.2, va="top", color="0.35")
        if r == 1:
            if not INJ6 or c == 1:
                ax.set_xlabel("Measured CPD", labelpad=1)
        else:
            ax.set_xticklabels([])
        if c == 0:
            ax.set_ylabel("Predicted CPD", labelpad=1)
        else:
            ax.set_yticklabels([])
    cax = fig.add_axes([X0 + 2 * DX + W_ + 0.01, Y0 - DY + 0.02, 0.007, H_ + DY - 0.04])
    cb = fig.colorbar(ScalarMappable(norm=norm_m, cmap=cm_m), cax=cax, ticks=np.log10(1 + np.array([0, 10, 100, 600])))
    cb.ax.set_yticklabels(["0", "10", "100", "600"]); cb.ax.tick_params(labelsize=5)
    cb.set_label("Added edges per cell", fontsize=5.8, labelpad=1); cb.outline.set_linewidth(0.4)
    save_csv(pv[["t", "m", "k", "lcc_frac", "cpd_whole", "vp", "p_vp_C_twin"]].rename(columns={
        "m": "added_edges_per_cell", "k": "mean_degree", "cpd_whole": "measured_whole_cpd", "vp": "viewpoint_r2",
        "p_vp_C_twin": "predicted_cpd_viewpoint_calibrated_on_simulated_copies"}).assign(
        injection="added edges between the closest cells (shortest pairs, legacy R3b scheme)",
        calibration="isotonic, simulated injection twins (runs/2026-11-25_vp_calibration, C_twin)",
        pre_registered=lambda x: x.t.isin([1, 3, 5])), "g")
    inj = pv
    m_meas = m_pred = np.array([]); ton = pd.DataFrame(dict(cpd=[])); t_pred = np.array([])
elif VARIANT in ("inject2c", "inject3c"):
    pv = pd.read_csv(ROOT / "runs/2026-11-25_vp_calibration/vp_predictions.csv").query("kind in ['legacy', 'knn']")
    shades = {1: "#7cc8ee", 3: "#009ADE", 5: "#0B4F8A"}
    mk = {"legacy": "o", "knn": "^"}
    pairs = ((("pred_v4", "Previous rule (v4)"), ("p_cbarC", "New rule")) if VARIANT == "inject2c" else
             (("p_vp_C_all", "Viewpoint, calibrated\non all simulations"), ("p_vp_C_twin", "Viewpoint, calibrated\non mouse twins")))
    for i, (col, title) in enumerate(pairs):
        ax = fig.add_axes([0.69 + i * 0.16, 0.385, 0.125, 0.092])
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.7, zorder=1)
        ax.axhline(0.5, color="0.88", lw=0.5, zorder=0); ax.axvline(0.5, color="0.88", lw=0.5, zorder=0)
        for (kind, t), g in pv.groupby(["kind", "t"]):
            ax.scatter(g.cpd_whole, g[col], s=9, marker=mk[kind], facecolor="white" if kind == "knn" else shades[t],
                       edgecolor=shades[t], lw=0.7, zorder=3)
        mae = float(np.abs(pv[col] - pv.cpd_whole).mean())
        ax.set(xlim=(-0.03, 1.0), ylim=(-0.03, 1.0), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], aspect="equal")
        ax.set_title(f"{title}\nmean error {mae:.2f}", fontsize=6, pad=2)
        ax.set_xlabel("Measured CPD", labelpad=1)
        if i == 0:
            ax.set_ylabel("Predicted CPD", labelpad=1)
    hd = [Line2D([0], [0], color=shades[t], marker="s", ls="", ms=3.5) for t in (1, 3, 5)]
    hd += [Line2D([0], [0], color="0.4", marker="o", ls="", ms=3), Line2D([0], [0], color="0.4", marker="^", mfc="white", ls="", ms=3.2)]
    hd += [Line2D([0], [0], color="0.6", lw=0.7)]
    fig.legend(hd, ["t = 1", "t = 3", "t = 5", "Shortest pairs injected", "Nearest neighbours injected", "Perfect prediction"],
               loc="center left", bbox_to_anchor=(0.478, 0.425), frameon=False, fontsize=5.3, handletextpad=0.3, labelspacing=0.45,
               handlelength=1.2)
    fig.text(0.48, 0.488, "Injected mouse:\none point per graph (66)", fontsize=5.5, color="0.3", va="top")
    save_csv(pv[["kind", "t", "m", "cpd_whole", "pred_v4", "p_cbarC", "vp", "p_vp_C_all", "p_vp_C_twin"]].rename(columns={
        "kind": "injection", "m": "injected_links_per_cell", "cpd_whole": "measured_whole_cpd", "pred_v4": "predicted_v4_frozen",
        "p_cbarC": "predicted_new_rule_cbarC", "vp": "viewpoint_r2", "p_vp_C_all": "predicted_viewpoint_all_simulations",
        "p_vp_C_twin": "predicted_viewpoint_mouse_twins"}).replace({"legacy": "shortest pairs", "knn": "nearest neighbours"}), "g")
    inj = pv
    m_meas = m_pred = np.array([]); ton = pd.DataFrame(dict(cpd=[])); t_pred = np.array([])
elif VARIANT == "inject2d":
    pv = pd.read_csv(ROOT / "runs/2026-11-25_vp_calibration/vp_predictions.csv").query("kind in ['legacy', 'knn']")
    rules = (("pred_v4", "Previous rule (v4)", "0.62"), ("p_cbarC", "New rule", C_CPD))
    for i, t in enumerate((1, 3, 5)):
        ax = fig.add_axes([0.555 + i * 0.145, 0.385, 0.11, 0.08])
        g = pv[pv.t == t]
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.7, zorder=1)
        for col, lab, c in rules:
            for kind, mk in (("legacy", "o"), ("knn", "^")):
                gg = g[g.kind == kind]
                ax.scatter(gg.cpd_whole, gg[col], s=8, marker=mk, facecolor=c if kind == "legacy" else "white", edgecolor=c,
                           lw=0.7, zorder=3 if col == "p_cbarC" else 2)
        e = {col: float(np.abs(g[col] - g.cpd_whole).mean()) for col, _, _ in rules}
        ax.set(xlim=(-0.03, 1.0), ylim=(-0.03, 1.0), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], aspect="equal")
        ax.set_title(f"t = {t}", fontsize=6.5, pad=9)
        ax.text(0.5, 1.02, f"error: new {e['p_cbarC']:.2f} · v4 {e['pred_v4']:.2f}", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=5, color="0.35")
        ax.set_xlabel("Measured CPD", labelpad=1)
        if i == 0:
            ax.set_ylabel("Predicted CPD", labelpad=1)
        else:
            ax.set_yticklabels([])
    hd = [Line2D([0], [0], color=C_CPD, marker="o", ls="", ms=3.2), Line2D([0], [0], color="0.62", marker="o", ls="", ms=3.2),
          Line2D([0], [0], color="0.4", marker="o", ls="", ms=3), Line2D([0], [0], color="0.4", marker="^", mfc="white", ls="", ms=3.2),
          Line2D([0], [0], color="0.6", lw=0.7)]
    fig.legend(hd, ["New rule", "Previous rule (v4)", "Shortest pairs injected", "Nearest neighbours injected", "Perfect prediction"],
               loc="lower left", bbox_to_anchor=(0.535, 0.48), ncol=3, frameon=False, fontsize=5.3, handletextpad=0.3,
               columnspacing=0.9, handlelength=1.2)
    save_csv(pv[["kind", "t", "m", "cpd_whole", "pred_v4", "p_cbarC"]].rename(columns={
        "kind": "injection", "m": "injected_links_per_cell", "cpd_whole": "measured_whole_cpd", "pred_v4": "predicted_v4_frozen",
        "p_cbarC": "predicted_new_rule_cbarC"}).replace({"legacy": "shortest pairs", "knn": "nearest neighbours"}), "g")
    inj = pv
    m_meas = m_pred = np.array([]); ton = pd.DataFrame(dict(cpd=[])); t_pred = np.array([])
elif VARIANT in ("inject2b", "inject3b"):
    # 7-G / 7-H: rescue points. m* = first injected links per cell with whole CPD >= 0.5, interpolated in log(1 + m)
    # (runs/2026-10-19_confirm/analyse.py cross()); predictions as scored in the two SPECs (vp_predictions.csv holds all).
    def cross(g, col):
        x, y = np.log1p(g.m.values), g[col].values
        i = np.flatnonzero(y >= 0.5)
        if not len(i):
            return np.nan
        i = i[0]
        if i == 0:
            return float(g.m.values[0])
        f = (0.5 - y[i - 1]) / (y[i] - y[i - 1])
        return float(np.expm1(x[i - 1] + f * (x[i] - x[i - 1])))
    pv = pd.read_csv(ROOT / "runs/2026-11-25_vp_calibration/vp_predictions.csv").query("kind in ['legacy', 'knn']")
    if VARIANT == "inject2b":
        preds = [("p_cbarC", "Prediction (new rule)", "o", C_CPD), ("pred_v4", "Previous rule (v4)", "v", "0.55")]
    else:
        preds = [("p_vp_C_all", "Viewpoint, calibrated on all simulations", "s", C_KNN),
                 ("p_vp_C_twin", "Viewpoint, calibrated on mouse twins", "D", "#8E44AD"), ("p_cbarC", "New rule (for comparison)", "o", C_CPD)]
    rows = []
    for kind in ("legacy", "knn"):
        for t in (1, 3, 5):
            g = pv[(pv.kind == kind) & (pv.t == t)].sort_values("m")
            r = dict(scheme=kind, t=t, measured_m_star=cross(g, "cpd_whole"))
            for col, *_ in preds:
                r[f"{col}_m_star"] = cross(g, col)
            rows.append(r)
    R = pd.DataFrame(rows)
    ax = fig.add_axes([0.62, 0.385, 0.34, 0.083])
    ys = np.array([5.5, 4.5, 3.5, 2, 1, 0])
    XMAX = 1500
    ax.set_xscale("log")
    for y, (_, r) in zip(ys, R.iterrows()):
        mo = r.measured_m_star
        ax.add_patch(Rectangle((mo / 2, y - 0.32), mo * 1.5, 0.64, color="0.88", lw=0, zorder=1))
        ax.plot([mo], [y], "o", color="k", ms=4, zorder=4)
        for j, (col, lab, mk, c) in enumerate(preds):
            mp = r[f"{col}_m_star"]
            dy = (j - (len(preds) - 1) / 2) * 0.22
            if np.isfinite(mp):
                ax.plot([mp], [y + dy], mk, color=c, mfc="white", mew=1.1, ms=3.6, zorder=5)
            else:
                ax.annotate("", xy=(XMAX * 0.98, y + dy), xytext=(XMAX * 0.72, y + dy),
                            arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, mutation_scale=6), zorder=5)
    ax.set_yticks(ys); ax.set_yticklabels(["t = 1", "t = 3", "t = 5"] * 2)
    ax.tick_params(axis="y", length=0)
    for yy, lab in ((4.5, "Shortest\npairs"), (1, "Nearest\nneighbours")):
        ax.text(-0.17, yy, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.5, color="0.3")
    ax.axhline(2.75, color="0.75", lw=0.5)
    XMIN = 10 if VARIANT == "inject2b" else 30   # frozen v4 predicts the kNN t = 5 rescue at 19
    assert np.nanmin(R.drop(columns=["scheme", "t"]).values) > XMIN
    ax.set_xlim(XMIN, XMAX); ax.set_ylim(-0.6, 6.1)
    tk = [x for x in (10, 30, 100, 300, 1000) if x >= XMIN]
    ax.set_xticks(tk); ax.set_xticklabels([str(x) for x in tk]); ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("Injected links per cell needed to reconstruct (CPD ≥ 0.5)")
    ax.spines["left"].set_visible(False)
    hd = [Line2D([0], [0], color="k", marker="o", ls="", ms=4)] + [Line2D([0], [0], color=c, marker=mk, ls="", mfc="white", mew=1.1, ms=3.6) for _, _, mk, c in preds]
    hd += [Rectangle((0, 0), 1, 1, color="0.88"), Line2D([0], [0], color="0.35", marker=r"$\rightarrow$", ls="", ms=7)]
    labs = ["Measured"] + [lab for _, lab, _, _ in preds] + ["Within 2× of measured", "Never reaches 0.5"]
    if R.drop(columns=["scheme", "t"]).notna().all().all():   # no prediction misses 0.5: drop the arrow entry
        hd, labs = hd[:-1], labs[:-1]
    ax.legend(hd, labs, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=5.3, handlelength=1.0,
              columnspacing=0.8, handletextpad=0.3, borderaxespad=0.1)
    save_csv(R.assign(definition="m* = first injected links per cell with whole CPD >= 0.5, interpolated in log(1+m); "
                                 "scheme legacy = shortest pairs (R3b), knn = nearest neighbours (R3); NaN = never reaches 0.5"), "g")
    inj = R
    m_meas = m_pred = np.array([]); ton = pd.DataFrame(dict(cpd=[])); t_pred = np.array([])
else:
    # 7-D: the injected mouse (R3b, legacy scheme = the globally shortest non-edges, as panels i-j), whole-sample CPD
    # measured vs frozen v4 against the added links per cell, t = 1, 3, 5 (runs/2026-10-19_confirm, one seed per curve)
    inj = pd.read_json(ROOT / "runs/2026-10-19_confirm/r3b_inject.jsonl", lines=True)
    if VARIANT == "inject2":  # frozen cbarC prediction (SPEC 25 Nov) replaces v4; measured values are the same R3b rows
        pr = pd.read_csv(ROOT / "runs/2026-11-25_fig7_inject_prediction/inject_predictions.csv").query("scheme == 'legacy'")
        inj = inj.merge(pr[["t", "m", "cbar", "p_cbarC"]], on=["t", "m"], validate="1:1")
        assert np.allclose(inj.cpd_whole, pr.sort_values(["t", "m"]).cpd_whole.values)
        inj["pred_v4_frozen"] = inj.pred_v4; inj["pred_v4"] = inj.p_cbarC   # plotted column = the prediction shown
    if VARIANT == "inject3":  # viewpoint score, isotonic calibrations from runs/2026-11-25_vp_calibration (SPEC_vp.md)
        pr = pd.read_csv(ROOT / "runs/2026-11-25_vp_calibration/vp_predictions.csv").query("kind == 'legacy'")
        inj = inj.merge(pr[["t", "m", "vp", "p_vp_C_all", "p_vp_C_twin"]], on=["t", "m"], validate="1:1")
        inj["pred_v4_frozen"] = inj.pred_v4; inj["pred_v4"] = inj.p_vp_C_all   # dashed = primary (all simulations)
    ax = fig.add_axes([0.575, 0.385, 0.385, 0.105])
    shades = {1: "#7cc8ee", 3: "#009ADE", 5: "#0B4F8A"}
    for t, gt in inj.groupby("t"):
        gt = gt.sort_values("m")
        ax.plot(gt.m, gt.cpd_whole, "o-", color=shades[t], ms=3)
        ax.plot(gt.m, gt.pred_v4, "o--", color=shades[t], ms=2.6, lw=0.8, mfc="white")
        if VARIANT == "inject3":
            ax.axhline(0.5, color="0.8", lw=0.5, ls="-", zorder=0)
            ax.plot(gt.m, gt.p_vp_C_twin, "s:", color=shades[t], ms=2.2, lw=0.9, mfc="white")
        ax.text(gt.m.max() * 1.12, gt.cpd_whole.iloc[-1] + {1: 0.06, 3: -0.06, 5: 0.0}[t], f"t = {t}", color=shades[t], fontsize=6, va="center")
    ax.set_xscale("symlog", linthresh=10, linscale=0.4)
    ax.set_xticks([0, 10, 30, 100, 300, 600]); ax.set_xticklabels(["0", "10", "30", "100", "300", "600"])
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set(xlim=(-0.5, 1000), ylim=(-0.04, 1.02), xlabel="Injected links per cell (mouse)", ylabel="Whole-sample CPD")
    if VARIANT == "inject3":
        ax.legend([Line2D([0], [0], color="0.35", marker="o", ms=3), Line2D([0], [0], color="0.35", marker="o", ls="--", ms=2.6, lw=.8, mfc="white"),
                   Line2D([0], [0], color="0.35", marker="s", ls=":", ms=2.2, lw=.9, mfc="white")],
                  ["Measured", "Viewpoint, calibrated on all simulations", "Viewpoint, calibrated on mouse twins"],
                  frameon=False, loc="upper left", handlelength=2.2, fontsize=5.5)
    else:
        ax.legend([Line2D([0], [0], color="0.35", marker="o", ms=3), Line2D([0], [0], color="0.35", marker="o", ls="--", ms=2.6, lw=.8, mfc="white")],
                  ["Measured", "Predicted"], frameon=False, loc="upper left", handlelength=2.2)
    if VARIANT == "inject3":
        save_csv(inj[["t", "m", "k", "lcc_frac", "cpd_whole", "vp", "p_vp_C_all", "p_vp_C_twin", "pred_v4_frozen"]].rename(
            columns={"m": "injected_links_per_cell", "cpd_whole": "measured_whole_cpd", "vp": "viewpoint_r2",
                     "p_vp_C_all": "predicted_vp_all_simulations", "p_vp_C_twin": "predicted_vp_mouse_twins",
                     "pred_v4_frozen": "predicted_v4_frozen"}), "g")
    elif VARIANT == "inject2":
        ax.annotate("uninjected\nmouse", xy=(0, 0.0), xytext=(1.2, 0.30), fontsize=5.5, color="0.3", ha="left",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="0.5"))
        save_csv(inj[["t", "m", "k", "phi", "snr", "lcc_frac", "diam", "cbar", "cpd_whole", "p_cbarC", "pred_v4_frozen"]].rename(
            columns={"m": "injected_links_per_cell", "cbar": "typical_path_compression", "cpd_whole": "measured_whole_cpd",
                     "p_cbarC": "predicted_cbarC", "pred_v4_frozen": "predicted_v4_frozen"}), "g")
    else:
        save_csv(inj[["t", "m", "k", "phi", "snr", "lcc_frac", "diam", "cpd_whole", "pred_v4"]].rename(
            columns={"m": "injected_links_per_cell", "cpd_whole": "measured_whole_cpd", "pred_v4": "predicted_v4"}), "g")
    m_meas = m_pred = np.array([]); ton = pd.DataFrame(dict(cpd=[])); t_pred = np.array([])
letter(fig, 0.475, 0.505, "g")

# =========================== h: t = 1 edge-length histogram with injected links ===========================
h = rebin(pd.read_csv(DATA / "h_t1_hist.csv").assign(true=lambda x: x.n_obs * x.p_true, false=lambda x: x.n_obs * (1 - x.p_true)), 20)
h = h[h.lo < 3200]
b1 = best.loc[1]
n_tot = b1.n_edges
ax = fig.add_axes([0.10, 0.215, 0.36, 0.12])
bw = float((h.hi - h.lo).iloc[0])
ax.bar(h.mid, h["true"], width=bw, color=C_TRUE, alpha=0.85, label=f"True — {h['true'].sum() / n_tot * 100:.1f}%", zorder=3)
ax.bar(h.mid, h["false"], width=bw, bottom=h["true"], color=C_FALSE, alpha=0.85, label=f"False — {h['false'].sum() / n_tot * 100:.1f}%", zorder=3)
ax.bar(h.mid, h.n_added, width=bw, bottom=h["true"] + h["false"], color=C_ADDED, alpha=0.85,
       label=f"Injected — {h.n_added.sum() / n_tot * 100:.1f}%", zorder=3)
ax.set(xlim=(0, 3200), xlabel="Edge length (µm)", ylabel="Edge count")
ax.yaxis.set_major_formatter(kfmt)
ax.set_title("Bead threshold ≥ 1", fontsize=8, pad=2)
ax.legend(frameon=False, loc="upper right")
save_csv(h[["lo", "hi", "true", "false", "n_added"]].rename(columns={"lo": "bin_lo_um", "hi": "bin_hi_um", "true": "true_posterior_weighted",
                                                                       "false": "false_posterior_weighted", "n_added": "injected"}).assign(
    n_injected_total=int(b1.n_added_edges), n_original=int(b1.n_base), sweep_row_knn=b1.KNN, sweep_row_cpd=b1.CPD), "h")
letter(fig, 0.01, 0.35, "h")

# =========================== i: best CPD / KNN per threshold ===========================
ax = fig.add_axes([0.575, 0.215, 0.40, 0.12])
t8b = best.index.values
ax.plot(t8b, best.KNN, "o-", color=C_KNN, ms=4.5, lw=1.4, label="KNN", zorder=3)
ax.plot(t8b, best.CPD, "s--", color=C_CPD, ms=4.5, lw=1.4, label="CPD", zorder=3)
for x, k, c in zip(t8b, best.KNN, best.CPD):
    ax.text(x, k - 0.035, f"{k:.2f}", ha="center", va="top", fontsize=5.5, color=C_KNN)
    ax.text(x, c + 0.018, f"{(np.floor(c * 100) / 100 if (INJ7 and c >= 0.995) else c):.2f}", ha="center", va="bottom", fontsize=5.5, color=C_CPD)
for x in (1, 8):
    ax.add_patch(FancyBboxPatch((x - 0.32, 0.37), 0.64, 0.755, boxstyle="round,pad=0,rounding_size=0.25",
                                fill=False, ec=C_CPD, lw=0.6, ls=":", zorder=1))
ax.set(xticks=t8b, yticks=np.arange(0.4, 1.01, 0.1), ylim=(0.35, 1.14), xlim=(0.5, 8.5), xlabel="Bead-sharing threshold", ylabel="Accuracy" if INJ7 else "Quality (0–1)")
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.90, 0.0))
ax.text(0.86, 0.30, "best of the injection sweep (max KNN)", transform=ax.transAxes, ha="right", fontsize=5.5, color="0.35")
save_csv(best.reset_index()[["threshold", "KNN", "CPD", "n_base", "n_added_edges", "n_edges", "target_edge_density"]].assign(
    selection="max KNN over the 100 raw sweep rows"), "i")
letter(fig, 0.50, 0.35, "i")

# =========================== j: links per cell, original vs injected ===========================
ax = fig.add_axes([0.10, 0.035, 0.29, 0.135])
lpc_base, lpc_add = 2 * best.n_base / N_CELLS, 2 * best.n_added_edges / N_CELLS
w = 0.36
ax.bar(t8b - w / 2, lpc_base, width=w, color=C_BASE, label="Original links", zorder=3)
ax.bar(t8b + w / 2, lpc_add, width=w, color=C_ADDED, label="Injected links", zorder=3)
ax.set_yscale("log")
ax.set(xticks=t8b, xlim=(0.4, 8.6), xlabel="Bead-sharing threshold", ylabel="Links per cell (log)")
ax.add_patch(Rectangle((0.52, 0.53), 0.96, 5000, fill=False, ec="0.3", lw=0.6, ls=":", zorder=1))
ax.set_ylim(0.5, 30000)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.22, 1.0), ncol=2, columnspacing=1.0, handlelength=1.2)
save_csv(pd.DataFrame(dict(threshold=t8b, original_links=best.n_base.values, injected_links=best.n_added_edges.values,
                           original_links_per_cell=lpc_base.values, injected_links_per_cell=lpc_add.values,
                           definition="links per cell = 2 x links / 4622")), "j")
letter(fig, 0.01, 0.185, "j")

# =========================== k: displacement plots t = 1 and 8 ===========================
krows = []
K_VMAX = 150.0   # one shared scale for both thresholds, 0-150 um (t=1: 81% of cells below; t=8: all); longer clipped (arrow)
norm = Normalize(vmin=0.0, vmax=K_VMAX)
for t, x0 in ((1, 0.46), (8, 0.735)):
    A = pd.read_csv(DATA / f"alignment_t{t}.csv")
    gt = A[["x", "y"]].to_numpy(float)
    al = procrustes_align(gt, A[["x_recon", "y_recon"]].to_numpy(float))
    disp = np.linalg.norm(gt - al, axis=1)
    ax = fig.add_axes([x0, 0.008, 0.215, 0.158])
    ax.add_collection(LineCollection(np.stack([gt, al], 1), colors=plt.cm.magma(norm(disp)), linewidths=0.4, rasterized=True))
    ax.autoscale(); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"Bead threshold ≥ {t}", fontsize=6.5, pad=1)
    if t == 8:   # single colourbar, shared by both plots
        cax = fig.add_axes([x0 + 0.218, 0.03, 0.008, 0.12])
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap="magma"), cax=cax, extend="neither" if INJ8 else "max", ticks=[0, 50, 100, 150])
        cb.set_label("Displacement (µm)", fontsize=5.5, labelpad=1); cb.ax.tick_params(labelsize=5); cb.outline.set_linewidth(0.4)
    krows.append(pd.DataFrame(dict(threshold=t, node_ID=A.node_ID, x=gt[:, 0], y=gt[:, 1], x_aligned=al[:, 0], y_aligned=al[:, 1],
                                   displacement_um=disp, sweep_n_edges=int(best.loc[t, "n_edges"]))))
save_csv(pd.concat(krows), "k")
letter(fig, 0.435, 0.185, "k")

# ---- connectors as in May (h -> j at t = 1; i ovals -> k) ----
arr = dict(arrowstyle="-|>", lw=1.2, color="k", mutation_scale=9)
fig.add_artist(Line2D([0.40, 0.40, 0.135], [0.192, 0.181, 0.181], lw=1.2, color="k", transform=fig.transFigure))
fig.add_artist(matplotlib.patches.FancyArrowPatch((0.135, 0.1815), (0.135, 0.163), transform=fig.transFigure, **arr))
fig_i = [a for a in fig.axes if a.get_xlabel() == "Bead-sharing threshold" and a.get_ylabel() in ("Quality (0–1)", "Accuracy")][0]
if VARIANT in ("inject2b", "inject3b", "inject2c", "inject3c", "inject2d", "inject4", "inject5"):   # May layout: straight down from the t = 1 oval, elbow from the t = 8 oval
    x1 = fig.transFigure.inverted().transform(fig_i.transData.transform((1, 0.37)))[0]
    x8 = fig.transFigure.inverted().transform(fig_i.transData.transform((8, 0.37)))[0]
    fig.add_artist(matplotlib.patches.FancyArrowPatch((x1, 0.186), (x1, 0.168), transform=fig.transFigure, **arr))
    yh = 0.1835 if INJ7 else 0.179   # 7-O: elbow higher, so the drop into J is as long as the left arrow (0.186 -> 0.168)
    fig.add_artist(Line2D([x8, x8, 0.8425], [0.197 if INJ7 else 0.186, yh, yh], lw=1.2, color="k", transform=fig.transFigure))
    fig.add_artist(matplotlib.patches.FancyArrowPatch((0.8425, yh + 0.0005), (0.8425, 0.168), transform=fig.transFigure, **arr))
else:
  for xi, xk in ((1, 0.565), (8, 0.84)):
    xf = fig.transFigure.inverted().transform(fig_i.transData.transform((xi, 0.37)))[0]
    fig.add_artist(matplotlib.patches.FancyArrowPatch((xf, 0.183), (xk, 0.175), connectionstyle="angle,angleA=0,angleB=90,rad=0",
                                                      transform=fig.transFigure, **arr))

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / f"{STEM}.png", dpi=300)
fig.savefig(OUT / f"{STEM}.pdf")
numbers = [
    "best rows:\n " + best[["n_base", "n_added_edges", "KNN", "CPD"]].round(4).to_string(),
    f"mouse whole CPD measured: {np.round(m_meas, 4)} pred: {np.round(m_pred, 4)}",
    f"LCC fraction (of 4622): {np.round(lccf, 3)}",
    f"k: shared displacement colour scale 0-{K_VMAX:.0f} um",
]
print("\n".join(numbers))
if VARIANT in ("inject4", "inject5"):
    numbers.append(f"f ({VARIANT}, viewpoint x C_twin, shortest pairs): " + "; ".join(f"t={t}: MAE {float((g.p_vp_C_twin - g.cpd_whole).abs().mean()):.3f}" for t, g in inj.groupby("t")))
elif VARIANT in ("inject2c", "inject3c", "inject2d"):
    numbers.append(f"g ({VARIANT}): MAE over {len(inj)} graphs: " + ", ".join(f"{c} {float((inj[c] - inj.cpd_whole).abs().mean()):.3f}" for c in ("pred_v4", "p_cbarC", "p_vp_C_all", "p_vp_C_twin")))
    numbers.append("per t: " + "; ".join(f"t={t}: " + ", ".join(f"{c} {float((g[c] - g.cpd_whole).abs().mean()):.3f}" for c in ("pred_v4", "p_cbarC", "p_vp_C_all", "p_vp_C_twin")) for t, g in inj.groupby("t")))
elif VARIANT in ("inject2b", "inject3b"):
    numbers.append(f"g ({VARIANT}; rescue points m*): " + inj.round(1).to_string(index=False).replace("\n", "; "))
elif VARIANT in ("inject", "inject2", "inject3"):
    numbers.append(f"g ({VARIANT}; pred_v4 column = {dict(inject='frozen v4', inject2='cbarC', inject3='VP x C_all')[VARIANT]}): " + inj[["t", "m", "cpd_whole", "pred_v4"]].round(3).to_string(index=False).replace("\n", "; "))
(OUT / ("fig7_slidetags_numbers.txt" if VARIANT == "main" else f"{STEM}_numbers.txt")).write_text("\n".join(numbers) + "\n")
