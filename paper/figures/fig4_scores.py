"""Paper Fig 4: viewpoint and spectral scores order reconstruction accuracy. Built 2026-10-29.

Look: the May draft Fig 4 (Spearman text on the scatters, the K and B formula boxes, orange viewpoint / blue
spectral colours), with the changes David asked for (paper_plan/FEEDBACK.md, Fig 4 and G1, G2, G7, G9):
  b, c   examples drawn with the spiral pattern (paper/figures/patterns.py) and plain "CPD 0.98   KNN 0.78" text;
         the ground truth is drawn once, between b and c.
  e      eigenvalue spectrum of B for the good (i) and the bad (ii) example (replaces May's "top 2 vs rest" bars).
  f      dropped (May's check-mark table); its space goes to e.

GRAPH SET (rule, stated here and in the caption; no hand-picking, G9):
  Main panels a, d use the Fig 5 family: every e5 `phase` graph (hard RGG in a disk, N = 500, uniform random false
  edges; D_true 0.035-0.805, D_false 0-0.945 in steps of 0.035, D_true + D_false <= 0.99, 10 seeds) that has a
  CMDS-initialised SMACOF reconstruction, and that is connected and above percolation:
      LCC >= 50% of the nodes  and  true mean degree k = D_true (N - 1) >= 10
  (lower limit from runs/2026-10-29_fig6_theory/FINDINGS.md section 3: hard RGGs with k <= 5 fall apart; CPD >= 0.91
  for every graph with k >= 10). The rule excludes 0 of the 3,910 family graphs (all have LCC = 100%, k >= 17.5).
  Near-complete graphs (D_true + D_false >= 0.85, saturated central nodes, FINDINGS section 2) are kept: removing
  them does not raise either Spearman (numbers file), so there is no reason to drop them.
  Supplement / caption: the same Spearman pooled over every e5 graph (all panels, geometries and N; 10,117 graphs).

Inputs (results files only; nothing is recomputed):
  runs/2026-10-13_e5_rigour/results.jsonl            a, d (vp_r2 = CPD_vp, sc2 = SC2, cpd_smacof_ci = CPD)
  runs/2026-10-29_fig4_final/data/ex_<i|ii>_*.csv    b, c, e (scripts/fig4_scores_precompute.py)
  runs/2026-10-29_fig4_final/data/examples.csv       example CPD, KNN, CPD_vp, SC2 (e5 row values)
Outputs: <out>/fig4.{png,pdf} + fig4_scores_numbers.txt; <source-data>/fig4_<a-e>.csv.
  .venv/bin/python paper/figures/fig4_scores.py [--out DIR] [--source-data DIR]   (paper/run_all.py passes both)
Default --out runs/2026-10-29_fig4_final, --source-data paper/source_data.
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
from matplotlib.patches import FancyArrowPatch
from scipy.stats import pearsonr, spearmanr

os.nice(19) if os.getpriority(os.PRIO_PROCESS, 0) < 19 else None
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from patterns import spiral_colours  # noqa: E402
SPIRAL = dict(turns=1.0, width=0.45)  # N = 500: one turn and a wide band so it reads as a spiral, not rings, at print size (1.4 turns looked like rings)

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "runs/2026-10-29_fig4_final"))
ap.add_argument("--source-data", default=str(ROOT / "paper/source_data"))
ap.add_argument("--sc", choices=["all", "top5", "top20"], default="all",
                help="top5 (4-C, David 17 Nov): SC2 = (l1 + l2) / (l1 + ... + l5), from runs/2026-11-17_fig_changes/fig4_sc5.csv; "
                     "top20 (4-D, David 25 Nov): (l1 + l2) / (l1 + ... + l20), panel e = one stacked 1+2 bar vs 3..20, "
                     "from runs/2026-11-25_sc_alternatives/eigs.csv.gz")
ap.add_argument("--marks", choices=["ring", "numeral"], default="ring",
                help="numeral (4-E, David 25 Nov): in a and d the example point itself is the circled i / ii (no empty ring + "
                     "offset label); panel e y-axis fitted to the bars instead of 0-0.5. Writes <stem>_e.png")
ap.add_argument("--print", dest="print_", action="store_true",
                help="print standard (26 Nov 2026, knowledge/figure_standard.md): 170 mm wide, Arial incl. math, letters 9 pt, "
                     "titles/labels 7 pt, ticks/notes 6 pt, nothing < 5 pt. Writes <stem>_f to --out / --source-data as given")
ap.add_argument("--v2", action="store_true",
                help="with --print: print standard v2 (26 Nov, David: bigger fonts, no grey strokes/text, no italics). "
                     "Letters 10 pt, labels 8 pt, notes 7 pt, floor 5.5 pt. Writes <stem>_g")
ap.add_argument("--vpname", action="store_true", help="4-I (27 Nov, David): panel A y-axis 'Viewpoint score' without the CPD_vp symbol. Writes <stem>_i")
ap.add_argument("--david", action="store_true",
                help="v2 + David's Inkscape moves of 26 Nov (external/revised_figures_by_david_26nov2026/fig4.pdf), "
                     "measured in his PDF and applied as mm offsets. Writes <stem>_h")
args = ap.parse_args()
args.v2 = args.v2 or args.david
PRINT = args.print_ or args.v2
V2 = args.v2
NUMMARK = args.marks == "numeral"
OUT, SRC = Path(args.out), Path(args.source_data)
TOP5 = args.sc == "top5"
TOP20 = args.sc == "top20"
TOPK = 5 if TOP5 else 20 if TOP20 else None
STEM = "fig4"
if TOP5:
    OUT = ROOT / "runs/2026-11-17_fig_changes"; SRC = OUT / "source_fig4_sc5"; STEM = "fig4_sc5"
if TOP20:
    OUT = ROOT / "runs/2026-11-25_sc_alternatives"; SRC = OUT / "source_fig4_sc20"; STEM = "fig4_sc20"
if NUMMARK:   # 4-E: never overwrite the version on the picks page
    OUT = ROOT / "runs/2026-11-25_fig_changes"; SRC = OUT / f"source_{STEM}_e"; STEM = f"{STEM}_e"
if PRINT:     # print version: the caller's --out / --source-data, new stem (<stem>_f instead of _e)
    OUT, SRC = Path(args.out), Path(args.source_data); STEM = (STEM[:-2] if NUMMARK else STEM) + ("_i" if args.vpname else "_h" if args.david else "_g" if V2 else "_f")
# paper/build_final.py: PAPER_OUT_DIR redirects every output (figure, numbers, source data) away from runs/
if os.environ.get("PAPER_OUT_DIR"):
    OUT = Path(os.environ["PAPER_OUT_DIR"]); SRC = OUT / "source_data"
OUT.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "runs/2026-10-29_fig4_final/data"

# ---- May style (same rcParams as paper/figures/fig7_slidetags.py) ----
matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "lines.linewidth": 1.0, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
})
# font sizes (pt); the defaults reproduce the earlier versions byte for byte
FS = dict(letter=13, lab=8, stat=8, eq=8, eq2=7.5, num=6.5, ktick=5.5, klab=7, r2=7, cpd=7, title=8, gt=7, bar=6.5,
          elab=7, sc=7, brk=0.6)
FRAC = r"\frac"
if PRINT:
    import matplotlib._mathtext as _mt
    _mt.SHRINK_FACTOR = 0.75   # sub/superscripts of 7 pt text print at 5.25 pt (matplotlib's 0.7 gives 4.9 pt < 5 pt floor)
    matplotlib.rcParams.update({"font.sans-serif": ["Arial", "Liberation Sans"], "mathtext.fontset": "custom",
                                "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                                "mathtext.sf": "Arial", "mathtext.fallback": "stix"})
    FS = dict(letter=9, lab=7, stat=6, eq=7, eq2=7, num=6, ktick=6, klab=7, r2=6, cpd=6, title=7, gt=7, bar=6,
              elab=7, sc=7, brk=0.75)
    FRAC = r"\dfrac"
if V2:   # v2: upright math (mathtext italic slot -> upright Arial), bigger sizes
    matplotlib.rcParams.update({"mathtext.it": "Arial", "xtick.labelsize": 7, "ytick.labelsize": 7, "font.size": 8,
                                "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7})
    FS = dict(letter=10, lab=8, stat=7, eq=8, eq2=8, num=7, ktick=7, klab=8, r2=7, cpd=7, title=8, gt=8, bar=7,
              elab=8, sc=8, brk=0.75)   # display fraction: numerator/denominator at full size, so their subscripts stay >= 5 pt
VP_C, SC_C, GREY, DIAG = "#E8862A", "#2B8CCB", "#C8C8C8", "#8FB3D9"
INK, ARROW, NUMSTYLE = "#333333", "#555555", "italic"
if V2:   # no grey strokes / italics: reference diagonal, box edges, arrows black; numerals upright
    DIAG, INK, ARROW, NUMSTYLE = "black", "black", "black", "normal"
MM = 1 / 25.4
LINES = []


def fcpd(v):   # David 25 Nov: never show CPD rounded to 1.00 (looks fake); 3 decimals if it would
    return f"{v:.3f}" if (TOP20 and v >= 0.995) else f"{v:.2f}"


def note(s):
    print(s); LINES.append(s)


def letter(fig, x, y, s):
    fig.text(x, y, s.upper(), fontsize=FS["letter"], fontweight="bold", va="top", ha="left")   # bold capitals (Cell Press)


def numeral(ax, x, y, s, transform=None, size=None):
    ax.text(x, y, s, transform=transform or ax.transData, ha="center", va="center", fontsize=size or FS["num"], style=NUMSTYLE,
            zorder=30, bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=INK, lw=0.5))


# 4-H: text moves David made in Inkscape on 4-G, in mm (right, down), measured on the text bboxes of his PDF
RAST = not args.david   # 4-H: all scatters vector (David saw raster artifacts in C); earlier versions rasterised at 300 dpi
MOVE = dict(a_stat=(6.1, 0), a_eq=(6.1, 0), d_stat=(12.4, 0), d_eq=(12.2, 0.75), e_ii=(-9.9, 14.05)) if args.david else {}


def tr(ax, key):   # ax.transAxes shifted by MOVE[key] (identity if no move)
    from matplotlib.transforms import offset_copy
    dx, dy = MOVE.get(key, (0, 0))
    return offset_copy(ax.transAxes, fig=ax.figure, x=dx / 25.4, y=-dy / 25.4, units="inches") if (dx or dy) else ax.transAxes


def eqbox(ax, x, y, s, fs=8, key=None):
    ax.text(x, y, s, transform=tr(ax, key), ha="left", va="center", fontsize=fs, zorder=20,
            bbox=dict(boxstyle="square,pad=0.35", fc="#EBEBEB", ec=INK, lw=0.6))


def rho(df, col):
    d = df[[col, "cpd_smacof_ci"]].dropna()
    return spearmanr(d[col], d.cpd_smacof_ci).statistic, len(d)


# ---------------- data: graph set by rule ----------------
ALL = pd.read_json(ROOT / "runs/2026-10-13_e5_rigour/results.jsonl", lines=True)
R = ALL[ALL.cpd_smacof_ci.notna()].copy()
R["lcc_frac"] = R.n_lcc / R.n
R["k_true"] = R.d_true * (R.n - 1)
R["connected"] = (R.lcc_frac >= 0.5) & (R.k_true >= 10)
FAM = R[(R.panel == "phase") & (R.n == 500) & (R.geom == "disk") & (R.kernel == "hard")]
P = FAM[FAM.connected].copy()
if TOP5:   # replace SC2 by the top-5 normalisation (scripts/fig4_sc5_compute.py; rebuild checked against the stored SC2)
    S5 = pd.read_csv(ROOT / "runs/2026-11-17_fig_changes/fig4_sc5.csv").set_index("key")
    assert P.key.isin(S5.index).all()
    P["sc2"] = P.key.map(S5.sc2_top5)
if TOP20:  # top-20 normalisation (scripts/fig4_sc_alternatives.py; same exact rebuild)
    EIG = pd.read_csv(ROOT / "runs/2026-11-25_sc_alternatives/eigs.csv.gz").set_index("key")
    E20 = EIG[[f"e{i}" for i in range(1, 21)]].clip(lower=0)
    S20 = (E20.e1 + E20.e2) / E20.sum(axis=1)
    assert P.key.isin(S20.index).all()
    P["sc2"] = P.key.map(S20)
rvp, n = rho(P, "vp_r2"); rsc, _ = rho(P, "sc2")
note(f"e5 rows {len(ALL)}; with a SMACOF-ci reconstruction {len(R)}")
note(f"Fig 5 family (phase, disk, hard, N = 500): {len(FAM)} graphs; kept by rule LCC >= 50% and k_true >= 10: {len(P)}; "
     f"excluded {len(FAM) - len(P)}; LCC frac min {FAM.lcc_frac.min():.3f}; k_true min {FAM.k_true.min():.2f}")
note(f"MAIN  Spearman(CPD_vp, CPD) = {rvp:.4f}; Spearman(SC2, CPD) = {rsc:.4f}  (n = {n})")
if TOPK:
    note(f"SC2 here = top-{TOPK} normalisation (MAIN line and panels d, e only); the SUPPLEMENT / per-panel lines below use the stored all-positive SC2")
sat = P[(P.d_true + P.d_false) < 0.85]
note(f"check: without near-complete graphs (D_true + D_false >= 0.85; {len(P) - len(sat)} graphs): "
     f"CPD_vp {rho(sat, 'vp_r2')[0]:.4f}, SC2 {rho(sat, 'sc2')[0]:.4f} (not used: neither rises)")
note(f"SUPPLEMENT pooled all e5 graphs (n = {len(R)}): CPD_vp {rho(R, 'vp_r2')[0]:.4f}, SC2 {rho(R, 'sc2')[0]:.4f}")
Rc = R[R.connected]
note(f"SUPPLEMENT pooled, connected rule (n = {len(Rc)}, excluded {len(R) - len(Rc)}): "
     f"CPD_vp {rho(Rc, 'vp_r2')[0]:.4f}, SC2 {rho(Rc, 'sc2')[0]:.4f}")
for (pn, ker), g in R.groupby(["panel", "kernel"]):
    note(f"  per panel {pn}/{ker} (n = {len(g)}): CPD_vp {rho(g, 'vp_r2')[0]:.3f}, SC2 {rho(g, 'sc2')[0]:.3f}")

EXM = pd.read_csv(DATA / "examples.csv").set_index("tag")
EX = {}
for t in ("i", "ii"):
    if TOP20 and t == "i":   # 4-D: example i = highest top-20 SC2 (scripts/fig4_sc20_example.py)
        D20 = ROOT / "runs/2026-11-25_sc_alternatives/data"
        EX[t] = dict(nodes=pd.read_csv(D20 / "ex_i20_nodes.csv"), k=pd.read_csv(D20 / "ex_i20_kpairs.csv"),
                     spec=pd.read_csv(D20 / "ex_i20_spectrum.csv"), **pd.read_csv(D20 / "examples_i20.csv").set_index("tag").loc["i"].to_dict())
    else:
        EX[t] = dict(nodes=pd.read_csv(DATA / f"ex_{t}_nodes.csv"), k=pd.read_csv(DATA / f"ex_{t}_kpairs.csv"),
                     spec=pd.read_csv(DATA / f"ex_{t}_spectrum.csv"), **EXM.loc[t].to_dict())
    e = EX[t]
    if TOP5:
        e["sc2"] = float(S5.loc[e["key"], "sc2_top5"])
        sp = e["spec"].iloc[:5].copy(); sp["share"] = sp.share / sp.share.sum(); e["spec"] = sp
    if TOP20:
        e["sc2"] = float(S20.loc[e["key"]])
        sh = E20.loc[e["key"]].to_numpy(); e["spec"] = pd.DataFrame({"rank": np.arange(1, 21), "share": sh / sh.sum()})
    assert ((P.key == e["key"]).any()), "example not in the rule set"
    note(f"example {t}: {e['key']}: CPD {e['cpd']:.4f}, KNN {e['knn']:.4f}, CPD_vp {e['vp_r2']:.4f}, SC2 {e['sc2']:.4f}")

# ---------------- figure ----------------
W, H = (170 * MM, 150 * MM) if V2 else (170 * MM, 128 * MM) if PRINT else (174 * MM, 128 * MM)
fig = plt.figure(figsize=(W, H))
AX_L, AX_W = 0.075, 0.33              # left scatter column (a, d)
TOP_B, BOT_B = 0.955, 0.555          # top half
TOP_D, BOT_D = 0.445, 0.065          # bottom half


def scatter_panel(rect, col, color, logy, ylab, r, diag=True, key=None):
    ax = fig.add_axes(rect)
    d = P[[col, "cpd_smacof_ci"]].dropna().sample(frac=1, random_state=0)
    ax.scatter(d.cpd_smacof_ci, d[col], s=3.0, c=color, lw=0, alpha=0.55, rasterized=RAST)
    ax.set_xlim(-0.03, 1.03); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    if logy:
        ax.set_yscale("log"); ax.set_ylim(0.012, 1.0)
        ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1]); ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1"])
        ax.minorticks_off()
    else:
        ax.set_ylim(-0.03, 1.03); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        if diag:
            ax.plot([0, 1], [0, 1], color=DIAG, lw=0.75 if V2 else 1.0, ls="--", zorder=0)
    ax.set_xlabel("CPD accuracy (MDS)", fontsize=FS["lab"]); ax.set_ylabel(ylab, fontsize=FS["lab"])
    if TOP20:   # David 25 Nov: report Pearson as well (on the plotted, linear values)
        ax.text(0.05, 0.95, f"Spearman = {r:.2f}\nPearson = {pearsonr(d[col], d.cpd_smacof_ci).statistic:.2f}",
                transform=tr(ax, key), ha="left", va="top", fontsize=FS["stat"], linespacing=1.3)
    else:
        ax.text(0.05, 0.95, f"Spearman correlation = {r:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=8)
    return ax, d


# a: viewpoint score
a, da = scatter_panel([AX_L, BOT_B, AX_W * 0.86, TOP_B - BOT_B], "vp_r2", VP_C, False, ("Viewpoint score" if args.vpname else "Viewpoint score CPD$_{vp}$"), rvp, key="a_stat")
eqbox(a, 0.07, 0.66, r"$K_{ij}=\|\mathbf{r}_i-\mathbf{r}_j\|_2^2$", fs=FS["eq"], key="a_eq")
for t, dx, dy in (("i", -0.1, -0.1), ("ii", 0.1, 0.07)):
    x, y = EX[t]["cpd"], EX[t]["vp_r2"]
    if NUMMARK:
        numeral(a, x, y, t); continue
    a.plot(x, y, "o", ms=4, mfc="none", mec="#222222", mew=0.7, zorder=25)
    numeral(a, x + dx, y + dy, t)
letter(fig, 0.005, 0.995, "a")

# d: spectral score
d, dd = scatter_panel([AX_L, BOT_D, AX_W * 0.86, TOP_D - BOT_D], "sc2", SC_C, TOPK is None, "Spatial coherence score SC$_2$", rsc, diag=False, key="d_stat")
eqbox(d, 0.07, 0.57 if TOP20 else 0.66, (r"$B=-\frac{1}{2}JD^{2}J$" "\n" + (r"$\mathrm{SC}_2=\frac{\lambda_1+\lambda_2}{\sum_{i}\lambda_i}$" if TOP20 else r"$\mathrm{SC}_2=\frac{\lambda_1+\lambda_2}{\sum_{i=1}^{%d}\lambda_i}$" % TOPK if TOPK else
      r"$\mathrm{SC}_2=\frac{\lambda_1+\lambda_2}{\sum_{\lambda_i>0}\lambda_i}$")).replace(r"SC}_2=\frac", "SC}_2=" + FRAC), fs=FS["eq2"], key="d_eq")
for t, dx, dy in (("i", -0.1, 0.12), ("ii", 0.1, 0.12)):
    x, y = EX[t]["cpd"], EX[t]["sc2"]
    if NUMMARK:
        numeral(d, x, y, t); continue
    d.plot(x, y, "o", ms=4, mfc="none", mec="#222222", mew=0.7, zorder=25)
    if TOPK:   # linear axis: i above-left, ii below-right (clear of the formula box)
        dx, yy = {"i": (-0.1, y + 0.1), "ii": (0.12, y - 0.07)}[t] if TOP5 else {"i": (-0.1, y), "ii": (0.1, y - 0.06)}[t]
    numeral(d, x + dx, yy if TOPK else y * 10 ** dy, t)
letter(fig, 0.005, 0.485, "d")

# b, c: viewpoint distance vs true distance, and the reconstruction
KX0, KW = 0.475, 0.19
RX0, RW = 0.705, 0.15
GX0 = 0.875
row_h = (TOP_B - BOT_B - 0.07) / 2
for j, t in enumerate(("i", "ii")):
    e = EX[t]
    y0 = TOP_B - (j + 1) * row_h - j * 0.07
    k = fig.add_axes([KX0, y0, KW, row_h])
    k.scatter(e["k"].true_distance, e["k"].K, s=0.8, c=VP_C, lw=0, alpha=0.35, rasterized=RAST)
    k.set_xlim(0, e["k"].true_distance.max() * 1.02)
    k.tick_params(labelsize=FS["ktick"])
    if PRINT:   # keep 4-E's round ticks (0, 200, ..., 800) instead of steps of 250 / 0.25 at the new axis size
        from matplotlib.ticker import MaxNLocator
        k.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        k.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    k.set_ylabel("$K_{ij}$", fontsize=FS["klab"], labelpad=3 if V2 else 1)
    k.set_xlabel("true distance $d_{ij}$", fontsize=FS["klab"], labelpad=1)
    k.text(0.97, 0.06, (f"R² = {e['vp_r2']:.2f}" if PRINT else f"R$^2$ = {e['vp_r2']:.2f}"), transform=k.transAxes, ha="right", va="bottom", fontsize=FS["r2"])
    numeral(k, 0.07, 0.88, t, transform=k.transAxes)
    letter(fig, 0.415, y0 + row_h + 0.04, "bc"[j])
    r = fig.add_axes([RX0, y0 - 0.01, RW, row_h + 0.02]); r.set_aspect("equal"); r.axis("off")
    if TOP20:   # David 25 Nov: small horizontal arrow from the viewpoint scatter to its reconstruction
        fig.patches.append(FancyArrowPatch((KX0 + KW + 0.008, y0 + row_h / 2), (RX0 + 0.004, y0 + row_h / 2),
                                           transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, lw=0.8,
                                           color=ARROW))
    nd = e["nodes"]
    col = spiral_colours(nd[["x_true", "y_true"]].to_numpy(), **SPIRAL)
    dark = (col[:, 0] < 0.5)
    o = np.argsort(dark)
    r.scatter(nd.x_rec.to_numpy()[o], nd.y_rec.to_numpy()[o], s=np.where(dark[o], 4.2, 3.2), c=col[o], lw=0, rasterized=RAST)
    r.text(0.5, -0.06, f"CPD {fcpd(e['cpd'])}   KNN {e['knn']:.2f}", transform=r.transAxes, ha="center", va="top",
           fontsize=FS["cpd"])
    EX[t]["spiral"] = dark
    if j == 0:
        r.set_title("Reconstruction", fontsize=FS["title"], pad=3)
        k.set_title("Viewpoint distance", fontsize=FS["title"], pad=3)

# ground truth once, between b and c
g = fig.add_axes([GX0, BOT_B + (TOP_B - BOT_B) / 2 - 0.09, 0.115, 0.18]); g.set_aspect("equal"); g.axis("off")
nd = EX["i"]["nodes"]; col = spiral_colours(nd[["x_true", "y_true"]].to_numpy(), **SPIRAL); o = np.argsort(col[:, 0] < 0.5)
g.scatter(nd.x_true.to_numpy()[o], nd.y_true.to_numpy()[o], s=np.where(col[o, 0] < 0.5, 3.0, 2.2), c=col[o], lw=0, rasterized=RAST)
g.set_title("Ground truth", fontsize=FS["gt"], pad=2)

# e: eigenvalue spectra of B
letter(fig, 0.415, 0.485, "e")
EW = 0.215
for j, t in enumerate(("i", "ii")):
    e = EX[t]; s = e["spec"]
    ax = fig.add_axes([0.49 + j * (EW + 0.065), BOT_D, EW, TOP_D - BOT_D - (0.01 if V2 else 0.04)])   # v2: bars use the empty band under the letter
    if TOP20:   # ranks 1..5 as separate bars (David 25 Nov: no stacking); fractions of the top 20 (0-1 units), "..." = more follow
        sh = s.share.to_numpy()
        ax.bar(np.arange(1, 6), sh[:5], width=0.72, lw=0, color=[SC_C] * 2 + [GREY] * 3)
        top = max(sh[0], sh[1]) + 0.025   # bracket over ranks 1-2 with their summed share (= SC2)
        ax.plot([0.75, 0.75, 2.25, 2.25], [top - 0.01, top, top, top - 0.01], color=SC_C, lw=FS["brk"])
        ax.text(1.5, top + 0.006, f"{sh[0] + sh[1]:.2f}", ha="center", va="bottom", fontsize=FS["bar"], color=SC_C)
        if NUMMARK:   # David 25 Nov: y-axis fitted to the bars (same on both sides so i and ii compare)
            ymax = np.ceil((max(EX[u]["spec"].share.iloc[:2].max() for u in ("i", "ii")) + 0.06) * 20) / 20
            ax.set_ylim(0, ymax); ax.set_yticks(np.arange(0, ymax + 1e-9, 0.1))
        else:
            ax.set_ylim(0, 0.5); ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax.set_xlim(0.3, 6.7)
        ax.set_xticks([1, 2, 3, 4, 5, 6]); ax.set_xticklabels(["1", "2", "3", "4", "5", "…"])
        ax.tick_params(axis="x", which="major", length=2.5); ax.get_xticklines()[-2].set_visible(False)   # no tick mark under "…"
        ax.set_xlabel("Eigenvalue rank of B", fontsize=FS["elab"])
        if j == 0:
            ax.set_ylabel("Variance contribution", fontsize=FS["elab"])
        T = tr(ax, f"e_{t}")   # 4-H: David moved ii's header block down-left, next to its bars
        ax.text(0.97, 0.95, f"SC$_2$ = {e['sc2']:.2f}", transform=T, ha="right", va="top", fontsize=FS["sc"])
        ax.text(0.97, 0.80, f"CPD {fcpd(e['cpd'])}", transform=T, ha="right", va="top", fontsize=FS["cpd"])
        numeral(ax, 0.5, 0.92, t, transform=T)
        continue
    ax.bar(s["rank"], 100 * s.share, width=0.72, lw=0, color=[SC_C] * 2 + [GREY] * (len(s) - 2))
    if TOP5:
        ax.set_ylim(0, 60); ax.set_yticks([0, 20, 40, 60]); ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlim(0.3, 5.7)
    else:
        ax.set_ylim(0, 7); ax.set_yticks([0, 2, 4, 6])
        ax.set_xticks([1, 2, 4, 6, 8, 10, 12]); ax.set_xlim(0.3, len(s) + 0.7)
    ax.set_xlabel("Eigenvalue rank of B", fontsize=7)
    if j == 0:
        ax.set_ylabel("Share of the top 5 (%)" if TOP5 else "Proportion of variance (%)", fontsize=7)
    ax.text(0.97, 0.95, f"SC$_2$ = {e['sc2']:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=7)
    ax.text(0.97, 0.80, f"CPD {fcpd(e['cpd'])}", transform=ax.transAxes, ha="right", va="top", fontsize=7)
    numeral(ax, 0.5, 0.92, t, transform=ax.transAxes)

SRC.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / f"{STEM}.png", dpi=300)
fig.savefig(OUT / f"{STEM}.pdf")
plt.close(fig)

# ---------------- source data ----------------
cols = ["key", "d_true", "d_false", "lcc_frac", "k_true", "cpd_smacof_ci"]
P[cols + ["vp_r2"]].rename(columns={"cpd_smacof_ci": "x", "vp_r2": "y"}).to_csv(SRC / "fig4_a.csv", index=False,
                                                                                 float_format="%.6g")
P[cols + ["sc2"]].rename(columns={"cpd_smacof_ci": "x", "sc2": "y"}).to_csv(SRC / "fig4_d.csv", index=False,
                                                                            float_format="%.6g")
for t, L in (("i", "b"), ("ii", "c")):
    e = EX[t]
    kp = pd.DataFrame({"element": "K_vs_distance", "x": e["k"].true_distance, "y": e["k"].K, "value": np.nan})
    tr = pd.DataFrame({"element": "node_true", "x": e["nodes"].x_true, "y": e["nodes"].y_true, "value": e["spiral"].astype(int)})
    rc = pd.DataFrame({"element": "node_reconstructed", "x": e["nodes"].x_rec, "y": e["nodes"].y_rec,
                       "value": e["spiral"].astype(int)})
    sm = pd.DataFrame({"element": ["R2", "CPD", "KNN"], "x": np.nan, "y": np.nan, "value": [e["vp_r2"], e["cpd"], e["knn"]]})
    pd.concat([kp, tr, rc, sm]).to_csv(SRC / f"fig4_{L}.csv", index=False, float_format="%.6g")
pd.concat([EX[t]["spec"].assign(example=t, sc2=EX[t]["sc2"]).rename(columns={"rank": "x", "share": "value"})
           for t in ("i", "ii")])[["example", "x", "value", "sc2"]].to_csv(SRC / "fig4_e.csv", index=False,
                                                                          float_format="%.6g")
(OUT / ("fig4_scores_numbers.txt" if not TOPK else f"{STEM}_numbers.txt")).write_text("\n".join(LINES) + "\n")
print("wrote", OUT / f"{STEM}.png")
