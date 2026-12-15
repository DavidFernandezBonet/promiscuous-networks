"""Supplementary S3, false edges and hop distances, ported from the May code and data and restyled to the print
standard (knowledge/figure_standard.md: 170 mm wide, Arial, letters 10 pt, labels 8 pt, ticks 7 pt, no grey, no italics).

May sources (David): ~/PycharmProjects/Spatial_Constant_Analysis/src/network_spatial_coherence/
generate_supplementary_figures_promiscuity_paper.py (S3_CONFIG; data loading as in process_output_dataframe_folders_clean.py)
  A, B  fig_s3_robustness_panel_a: one 500-node disk, epsilon-ball graph of average degree 10 (A) and the graph of
        the same nodes at the median 150th-neighbour distance (B), 10 false edges absent from both graphs, hop-distance
        matrices before and after. Recomputed here (cheap). The May code drew the false edges with an unseeded
        default_rng() and the nodes from a global stream whose state is unknown, so the May draw cannot be repeated;
        here one generator with --seed (default 42) draws both, and the spread over 50 seeds goes to numbers.txt.
  C     fig_s3_robustness_panel_b: sp_frobenius_rel over (true_edge_density, false_edge_density), nearest-neighbour
        interpolation on a regular grid, triangle D_true + D_false <= 1 (plot_main 'heatmap_v3')
  D     fig_s3_robustness_panel_c: MDS_ground_truth_CPD against sp_frobenius_rel coloured by true_edge_density, Spearman
  E     fig_s3_robustness_panel_d: sp_mean_abs_change / (sp_pct_pairs_changed / 100) and sp_pct_pairs_changed against
        true_edge_density, 8 evenly spaced false-edge shares <= 0.9 (May _select_ratio_levels)
Data for C-E: the two May sweeps copied to runs/2026-11-27_supp_s3/data/ (MANIFEST.tsv). Nothing stored is recomputed.

    PYTHONPATH=. .venv/bin/python paper/figures/figS_false_edges.py --out runs/2026-11-27_supp_s3
    PYTHONPATH=. .venv/bin/python paper/figures/figS_false_edges.py --out runs/2026-11-27_supp_s3 --science --stem figS_false_edges_b_science
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from scipy.interpolate import griddata
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="runs/2026-11-27_supp_s3")
ap.add_argument("--stem", default="figS_false_edges_b")
ap.add_argument("--data", default="runs/2026-11-27_supp_s3/data")
ap.add_argument("--seed", type=int, default=42, help="seed of the A/B example (nodes and false edges)")
ap.add_argument("--science", action="store_true", help="SciencePlots 'science' tick look (David 27 Nov): boxed axes, "
                "inward ticks on all four sides, minor ticks; fonts stay Arial (the package itself is not used)")
a = ap.parse_args()
OUT = ROOT / a.out
OUT.mkdir(parents=True, exist_ok=True)
SD = OUT / "source_data"
SD.mkdir(exist_ok=True)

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

MM = 1 / 25.4
RED = "#FF1F5B"            # false edges (house style)
NODE = "#2f6fb0"           # nodes
DSP = r"$\mathrm{D}_{\mathrm{sp}}$"
DTRUE, DFALSE = r"$\mathrm{D}_{\mathrm{true}}$", r"$\mathrm{D}_{\mathrm{false}}$"
CHANGE = "change of " + DSP
PLAIN = "change of D_sp"   # relative Frobenius norm, definition in numbers.txt and the caption
NUM = []


# ================================================================ A, B: example graphs (May panel a, recomputed)
def example(seed, n=500, k_sparse=10, k_dense=150, n_false=10):
    """May fig_s3_robustness_panel_a, same maths: nodes uniform in the unit disk (rejection sampling), sparse graph =
    epsilon-ball with r = sqrt((k+1) / (pi * density)) (May compute_epsilon_ball_radius, circle mode), dense graph =
    same nodes, d <= median distance to the 150th neighbour; false edges = random pairs that are non-edges in both
    graphs, no node used twice. One seeded generator replaces the May global stream and unseeded default_rng()."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        p = rng.uniform(-1, 1, 2)
        if p @ p <= 1:
            pts.append(p)
    pos = np.array(pts)
    D = cdist(pos, pos)
    r = np.sqrt((k_sparse + 1) / (np.pi * n / np.pi))
    Dn = D.copy(); np.fill_diagonal(Dn, np.inf)
    eps_dense = np.median(np.sort(Dn, axis=1)[:, k_dense - 1])
    G = {"sparse": (Dn <= r), "dense": (Dn <= eps_dense)}
    cand = np.argwhere(np.triu(np.ones((n, n), bool), 1) & ~G["sparse"] & ~G["dense"])
    fe, used = [], set()
    for i in rng.permutation(len(cand)):
        u, v = map(int, cand[i])
        if u in used or v in used:
            continue
        fe.append((u, v)); used.update((u, v))
        if len(fe) == n_false:
            break
    res = {}
    for key, A in G.items():
        An = A.copy()
        for u, v in fe:
            An[u, v] = An[v, u] = True
        Dc = shortest_path(csr_matrix(A.astype(np.int8)), unweighted=True, directed=False)
        Dz = shortest_path(csr_matrix(An.astype(np.int8)), unweighted=True, directed=False)
        with np.errstate(invalid="ignore"):
            delta = Dc - Dz
        fin = np.isfinite(delta)
        res[key] = dict(A=A, Dc=Dc, Dz=Dz, delta=delta, max=int(np.nanmax(np.where(fin, delta, np.nan))),
                        pct=100.0 * np.count_nonzero(np.where(fin, delta, 0) > 0) / delta.size,
                        deg=A.sum() / n, ncomp_inf=int((~np.isfinite(Dc)).sum()))
    return pos, fe, res, r, eps_dense


pos, FE, RES, R_SP, EPS_D = example(a.seed)
order = np.argsort(pos[:, 0])
ix = np.ix_(order, order)
NUM.append(f"A/B example, seed {a.seed}: 500 nodes in the unit disk, 10 false edges")
for key, lab in (("sparse", "A sparse"), ("dense", "B dense")):
    q = RES[key]
    NUM.append(f"{lab}: mean degree {q['deg']:.2f}, max hop distance {int(np.nanmax(q['Dc'][np.isfinite(q['Dc'])]))}, "
               f"unreachable entries {q['ncomp_inf']}; max decrease {q['max']} hops, entries changed {q['pct']:.2f}% "
               f"(May: {'15, 49.21%' if key == 'sparse' else '2, 0.78%'})")
NUM.append(f"A/B: sparse radius r = {R_SP:.4f}, dense radius = {EPS_D:.4f}; false edges (u, v, length): "
           + "; ".join(f"({u}, {v}, {np.hypot(*(pos[u] - pos[v])):.2f})" for u, v in FE))

spread = []
for s in range(50):
    _, _, rs, _, _ = example(s)
    spread.append((s, rs["sparse"]["max"], rs["sparse"]["pct"], rs["dense"]["max"], rs["dense"]["pct"]))
sp = pd.DataFrame(spread, columns=["seed", "sparse_max", "sparse_pct", "dense_max", "dense_pct"])
sp.to_csv(SD / "figS_false_edges_AB_seed_spread.csv", index=False)
NUM.append("A/B spread over seeds 0-49 (median [min, max]): sparse max decrease "
           f"{sp.sparse_max.median():g} [{sp.sparse_max.min()}, {sp.sparse_max.max()}], changed "
           f"{sp.sparse_pct.median():.1f}% [{sp.sparse_pct.min():.1f}, {sp.sparse_pct.max():.1f}]; dense max decrease "
           f"{sp.dense_max.median():g} [{sp.dense_max.min()}, {sp.dense_max.max()}], changed "
           f"{sp.dense_pct.median():.2f}% [{sp.dense_pct.min():.2f}, {sp.dense_pct.max():.2f}]")

pd.DataFrame({"node": np.arange(len(pos)), "x": pos[:, 0], "y": pos[:, 1],
              "heatmap_order": np.argsort(order)}).to_csv(SD / "figS_false_edges_AB_nodes.csv", index=False)
pd.DataFrame(FE, columns=["u", "v"]).to_csv(SD / "figS_false_edges_AB_false_edges.csv", index=False)
iu = np.triu_indices(len(pos), 1)
pd.concat([pd.DataFrame({"graph": key, "i": iu[0], "j": iu[1], "true_edge": RES[key]["A"][iu].astype(int),
                         "D_sp_clean": RES[key]["Dc"][iu], "D_sp_noisy": RES[key]["Dz"][iu]})
           for key in ("sparse", "dense")]).to_csv(SD / "figS_false_edges_AB_Dsp.csv.gz", index=False)


# ================================================================ C-E: stored May sweeps
def load(folder):
    """plot_main / load_and_process_data: every CSV whose proximity_mode starts with 'distance_shaped', pivoted."""
    rows = []
    for f in sorted(glob.glob(str(ROOT / a.data / folder / "quantitative_metrics_*.csv"))):
        d = pd.read_csv(f)
        v = dict(zip(d.Property, d.Value)); v["file"] = Path(f).name
        if str(v.get("proximity_mode", "")).startswith("distance_shaped"):
            rows.append(v)
    T = pd.DataFrame(rows)
    for c in T.columns:
        if c not in ("file", "proximity_mode"):
            num = pd.to_numeric(T[c], errors="coerce")
            if num.notna().sum() == T[c].notna().sum():
                T[c] = num
    return T


S = load("sweep_sp")                 # May cd_data_folder: C, E
L = load("sweep_sp_cpd")             # May cd_data_folder_lite_with_CPD: D
NUM.append(f"runs: sweep_sp {len(S)} (C, E), sweep_sp_cpd {len(L)} (D); N = 500, unit disk, distance_shaped graphs")
fe_all = (S.num_false_edges / S.num_edges)
fe_true = (S.num_false_edges / S.true_edges)
NUM.append(f"false-edge share: intended_false_edges_ratio = false / all edges (max |diff| "
           f"{(S.intended_false_edges_ratio - fe_all).abs().max():.1e}); false / true edges would be up to "
           f"{fe_true.max():.2f}")
NUM.append(f"{PLAIN} (sp_frobenius_rel) = ||D_noisy - D_clean||_F / ||D_clean||_F over entries finite in "
           "both, D_noisy = hop distances with the false edges, D_clean = the same graph with the false edges removed")

# C: grid exactly as create_2d_heatmap_mar2026_v3 (nearest interpolation, mask y > 1 - x), finer grid for a clean edge
GRID = 400
cdat = S[["true_edge_density", "false_edge_density", "sp_frobenius_rel"]].dropna() \
    .groupby(["true_edge_density", "false_edge_density"], as_index=False).sp_frobenius_rel.mean()
XI, YI = np.meshgrid(np.linspace(0, 1, GRID), np.linspace(0, 1, GRID))
ZC = griddata(cdat[["true_edge_density", "false_edge_density"]].to_numpy(), cdat.sp_frobenius_rel.to_numpy(),
              (XI, YI), method="nearest")
ZC = np.ma.masked_where(YI > 1 - XI, ZC)
cdat.to_csv(SD / "figS_false_edges_C.csv", index=False)
NUM.append(f"C: {len(cdat)} runs; {PLAIN} range {cdat.sp_frobenius_rel.min():.3f}-"
           f"{cdat.sp_frobenius_rel.max():.3f}; at D_false 0: 0; mean for D_true < 0.1 and D_false > 0: "
           f"{cdat[(cdat.true_edge_density < 0.1) & (cdat.false_edge_density > 0)].sp_frobenius_rel.mean():.2f}, "
           f"for D_true > 0.5: {cdat[cdat.true_edge_density > 0.5].sp_frobenius_rel.mean():.2f}")

# D
ddat = L[["file", "sp_frobenius_rel", "MDS_ground_truth_CPD", "true_edge_density"]].dropna()
ddat.to_csv(SD / "figS_false_edges_D.csv", index=False)
rho_s = ddat.sp_frobenius_rel.rank().corr(ddat.MDS_ground_truth_CPD.rank())
r_p = ddat.sp_frobenius_rel.corr(ddat.MDS_ground_truth_CPD)
NUM.append(f"D: n {len(ddat)}; Spearman rho {rho_s:.3f} (May shows -0.854: this one), Pearson r {r_p:.3f}")


# E: May _select_ratio_levels(n=8, max 0.9) and labels f"{round(x * 100)}%"
def select_levels(df, col, n, max_val):
    df = df[df[col] <= max_val].copy()
    u = sorted(df[col].dropna().unique())
    idx = np.round(np.linspace(0, len(u) - 1, n)).astype(int)
    keep = {round(u[i], 6) for i in idx}
    df[col] = df[col].round(6)
    return df[df[col].isin(keep)]


E = select_levels(S, "intended_false_edges_ratio", 8, 0.9)
E = E.assign(per_affected=np.where(E.sp_pct_pairs_changed > 0, E.sp_mean_abs_change / (E.sp_pct_pairs_changed / 100), 0.0),
             label=E.intended_false_edges_ratio.map(lambda x: f"{round(x * 100)}%"))
LEVELS = sorted(E.intended_false_edges_ratio.unique())
E[["file", "intended_false_edges_ratio", "label", "true_edge_density", "sp_pct_pairs_changed", "sp_mean_abs_change",
   "per_affected"]].sort_values(["intended_false_edges_ratio", "true_edge_density"]) \
    .to_csv(SD / "figS_false_edges_E.csv", index=False)
if "sp_mean_abs_change_per_affected" in E:
    NUM.append("E: derived per-affected change vs stored sp_mean_abs_change_per_affected, max |diff| "
               f"{(E.per_affected - E.sp_mean_abs_change_per_affected).abs().max():.1e}")
for lv in LEVELS:
    g = E[E.intended_false_edges_ratio == lv].sort_values("true_edge_density")
    NUM.append(f"E {round(lv * 100)}% (share {lv:.3f}): n {len(g)}, D_true {g.true_edge_density.min():.3f}-"
               f"{g.true_edge_density.max():.3f}; per changed entry {g.per_affected.iloc[0]:.2f} -> "
               f"{g.per_affected.iloc[-1]:.2f} hops (max {g.per_affected.max():.2f}); entries changed "
               f"{g.sp_pct_pairs_changed.iloc[0]:.1f}% -> {g.sp_pct_pairs_changed.iloc[-1]:.1f}% "
               f"(min {g.sp_pct_pairs_changed.min():.1f}%)")

# ================================================================ figure
W, H = 170, 133
f = plt.figure(figsize=(W * MM, H * MM))
ax_at = lambda x, y, w, h: f.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
LET = lambda x, y, s: f.text(x / W, 1 - y / H, s, fontsize=10, fontweight="bold", va="top")
TXT = lambda x, y, s, **k: f.text(x / W, 1 - y / H, s, **{"fontsize": 8, "va": "top", **k})


def draw_graph(ax, A, false_edges=None):
    i, j = np.nonzero(np.triu(A, 1))
    seg = np.stack([pos[i], pos[j]], 1)
    alpha = float(np.clip(700 / len(i), 0.008, 0.35))
    ax.add_collection(LineCollection(seg, colors="k", alpha=alpha, linewidths=0.25, rasterized=True, zorder=1))
    ax.scatter(pos[:, 0], pos[:, 1], s=0.8, c=NODE, lw=0, zorder=2, rasterized=True)
    if false_edges:
        fe = np.array(false_edges)
        ax.add_collection(LineCollection(np.stack([pos[fe[:, 0]], pos[fe[:, 1]]], 1), colors=RED, linewidths=0.9, zorder=3))
        ax.scatter(pos[fe.ravel(), 0], pos[fe.ravel(), 1], s=4, c=RED, lw=0, zorder=4)
    ax.set_xlim(-1.02, 1.02); ax.set_ylim(-1.02, 1.02); ax.set_aspect("equal"); ax.axis("off")


def colorbar(ax_img, im, x, y, h, label, ticks, fs=7):
    cax = ax_at(x, y, 1.6, h)
    cb = f.colorbar(im, cax=cax)
    cb.set_ticks(ticks); cb.ax.tick_params(labelsize=7, length=1.5, width=0.5, which="both")
    cb.ax.minorticks_off()
    cb.outline.set_linewidth(0.5); cb.set_label(label, fontsize=fs, labelpad=1.5)
    return cb


def int_ticks(vmax):
    step = 1 if vmax <= 4 else (5 if vmax <= 25 else 10)
    return list(range(0, int(vmax) + 1, step))


ROWS = [("A", "sparse", "Sparse graph, average degree 10", 0), ("B", "dense", "Dense graph, average degree 150", 42)]
GX, GS = (1, 36), 34            # graph panels: x, size (mm)
HX, HS, HY0 = (82, 129), 28, 9  # heatmaps: x, size, offset below the row top
for let, key, title, y0 in ROWS:
    q = RES[key]
    LET(0, y0, let); TXT(6, y0 + 0.4, title)
    yax = y0 + 9
    draw_graph(ax_at(GX[0], yax - 2, GS, GS), q["A"])
    draw_graph(ax_at(GX[1], yax - 2, GS, GS), q["A"], FE)
    # hop distances before
    ax = ax_at(HX[0], yax, HS, HS)
    vmax = int(np.nanmax(q["Dc"][np.isfinite(q["Dc"])]))
    im = ax.imshow(np.ma.masked_invalid(q["Dc"][ix]), cmap="viridis", norm=Normalize(0, vmax), interpolation="nearest",
                   rasterized=True)
    colorbar(ax, im, HX[0] + HS + 1.2, yax, HS, "hops", int_ticks(vmax))
    # decrease after adding the false edges
    ax2 = ax_at(HX[1], yax, HS, HS)
    dv = max(q["max"], 1)
    im2 = ax2.imshow(q["delta"][ix], cmap="magma_r", norm=Normalize(0, dv), interpolation="nearest", rasterized=True)
    colorbar(ax2, im2, HX[1] + HS + 1.2, yax, HS, "decrease (hops)", int_ticks(dv))
    ax2.text(0.04, 0.96, f"max {q['max']} hops\n{q['pct']:.0f}% changed" if q["pct"] >= 1 else
             f"max {q['max']} hops\n{q['pct']:.1f}% changed", transform=ax2.transAxes, va="top", ha="left",
             fontsize=7, linespacing=1.1, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0))
    for h_ in (ax, ax2):
        h_.set_xticks([0, 250, 499], ["1", "250", "500"]); h_.set_yticks([0, 250, 499], ["1", "250", "500"])
        h_.tick_params(which="minor", left=False, right=False, top=False, bottom=False)
        h_.set_xlabel("node" if key == "dense" else "", labelpad=1)
        if key == "sparse":
            h_.set_xticklabels([])
    ax.set_ylabel("node", labelpad=1)
    if key == "sparse":
        TXT(GX[0] + GS / 2, y0 + 5, "Graph", ha="center")
        TXT(GX[1] + GS / 2, y0 + 5, "+ 10 false edges", ha="center")
        TXT(HX[0] + HS / 2, y0 + 5, "Hop distance " + DSP, ha="center")
        TXT(HX[1] + HS / 2, y0 + 5, "Decrease of " + DSP, ha="center")

# ---- C
y0 = 85
yax, hax = y0 + 7, 30
LET(0, y0, "C")
ax = ax_at(10, yax, hax, hax)
im = ax.imshow(ZC, origin="lower", extent=(0, 1, 0, 1), cmap="viridis", vmin=0, vmax=1, interpolation="nearest",
               rasterized=True)
ax.plot([0, 1], [1, 0], color="k", lw=0.5)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(top=False, right=False, which="both")
ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
ax.set_xlabel(DTRUE, labelpad=1); ax.set_ylabel(DFALSE, labelpad=1)
colorbar(ax, im, 10 + hax + 1.2, yax, hax, CHANGE, [0, 0.5, 1], fs=8).set_ticklabels(["0", "0.5", "1"])

# ---- D
LET(53, y0, "D")
ax = ax_at(62, yax, hax, hax)
o = ddat.sort_values("true_edge_density", ascending=False)
sc = ax.scatter(o.sp_frobenius_rel, o.MDS_ground_truth_CPD, c=o.true_edge_density, cmap="cividis", vmin=0, vmax=1,
                s=4, edgecolors="k", linewidths=0.2, rasterized=True)
ax.set_xlim(-0.03, 1.0); ax.set_ylim(-0.03, 1.04)
ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
ax.set_xlabel(CHANGE, labelpad=1); ax.set_ylabel("CPD", labelpad=1)
ax.text(0.95, 0.93, f"ρ = {rho_s:.2f}".replace("-", "\u2212"), transform=ax.transAxes, ha="right", va="top", fontsize=7)
colorbar(ax, sc, 62 + hax + 1.2, yax, hax, DTRUE, [0, 0.5, 1], fs=8).set_ticklabels(["0", "0.5", "1"])

# ---- E: one colour per false-edge share, one legend for both plots
LET(104, y0, "E")
cmap = matplotlib.colormaps["Reds"]
COL = {lv: ("k" if lv == 0 else cmap(0.3 + 0.7 * (k - 1) / (len(LEVELS) - 2))) for k, lv in enumerate(LEVELS)}
e1, e2 = ax_at(112, yax, 25, hax), ax_at(145.5, yax, 22.5, hax)
for lv in LEVELS:
    g = E[E.intended_false_edges_ratio == lv].sort_values("true_edge_density")
    for axx, col in ((e1, "per_affected"), (e2, "sp_pct_pairs_changed")):
        axx.plot(g.true_edge_density, g[col], color=COL[lv], lw=0.75, marker="o", ms=1.6, mew=0, zorder=3 if lv else 2)
for axx in (e1, e2):
    axx.set_xlim(0, 0.9); axx.set_xticks([0, 0.4, 0.8], ["0", "0.4", "0.8"]); axx.set_xlabel(DTRUE, labelpad=1)
e1.set_ylim(-0.2, 8.2); e1.set_yticks([0, 2, 4, 6, 8]); e1.set_ylabel("hops", labelpad=1)
e2.set_ylim(-2, 102); e2.set_yticks([0, 50, 100]); e2.set_ylabel("%", labelpad=1)
e1.set_title("Change per changed entry", fontsize=8, pad=3)
e2.set_title("Entries changed", fontsize=8, pad=3)
hs = [Line2D([], [], color=COL[lv], lw=0.75, marker="o", ms=2.2, mew=0) for lv in LEVELS]
e1.legend(hs, [f"{round(lv * 100)}%" for lv in LEVELS], title="false edges", title_fontsize=7, ncol=2, frameon=False,
          fontsize=7, loc="upper right", bbox_to_anchor=(0.99, 0.97), handlelength=1.4, handletextpad=0.3,
          columnspacing=0.6, labelspacing=0.15, borderaxespad=0)

NUM.append(f"figure: {W} x {H} mm; style {'science' if a.science else 'plain'}")
for ext in ("pdf", "png"):
    f.savefig(OUT / f"{a.stem}.{ext}", dpi=300)
(OUT / f"{a.stem}_numbers.txt").write_text("\n".join(NUM) + "\n")
print("\n".join(NUM))
