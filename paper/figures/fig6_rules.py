"""Paper Fig 6: reconstruction needs edges that depend on distance, not short edges (interaction rules beyond the hard RGG).
Revision of 13 Nov after David's first look (knowledge/runplan_2026-11-13_fig6_revision.md).
Data: runs/2026-11-13_fig6_revision (SPEC in runs/2026-11-11_fig6_rules/SPEC.md; FINDINGS.md reviewed): map.csv (X1, round ranges),
curves.csv + paired.csv (X2), results.csv, examples/*.npz. Style: paper/figures/fig6_stories/style.py (David's May look).
Panels: a interaction rules (edge probability against distance; the probability drawn as a field around one node, with the edges
it gets); b reconstructions at D = 0.1 from true edges only, one per rule; c the soft RGG against D at round ranges (one curve
per range), three reconstructions at D ~ 0.1, and the edge density needed for CPD >= 0.9 against range; d false edges: per
rule, CPD against D for the same true edges without and with 30% false edges (gap shaded) and the longest hop distance of both.
  PYTHONPATH=. .venv/bin/python paper/figures/fig6_rules.py [--variant main|labels|bmaps|dhops|dhopsmean|dhybrid|ccbar|c1|c2|c3|s7] [--out DIR] [--source-data DIR]
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "paper/figures/fig6_stories"))
import style as S  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--variant", default="main"); ap.add_argument("--out", default=str(ROOT / "runs/2026-11-13_fig6_revision"))
ap.add_argument("--source-data", default=str(ROOT / "paper/source_data"))
ap.add_argument("--plain", action="store_true", help="David 25 Nov (6-L): plain axes as in Figs 2/4/5 (no top/right spines, "
                "ticks out, no minor ticks) instead of the boxed May style; writes <stem>_plain")
ap.add_argument("--print", dest="print_", action="store_true", help="26 Nov print standard (knowledge/figure_standard.md): "
                "170 x 200 mm at scale 1.0, Arial (also in math), letters 9 pt, labels/titles 7 pt, ticks/notes 6 pt; implies --plain; "
                "writes <stem>_print instead of <stem>_plain")
ap.add_argument("--print2", action="store_true", help="26 Nov standard v2 (6-N): native 170 x 200 mm layout, letters 10 pt, "
                "labels/titles 8 pt, ticks/notes 7 pt, no grey text/lines, no italics; implies --plain; writes <stem>_print2")
ap.add_argument("--print3", action="store_true", help="6-O (26 Nov): 6-N (--print2) with David's Inkscape edits "
                "(external/revised_figures_by_david_26nov2026/fig6.pdf); writes <stem>_print3")
A = ap.parse_args()
A.print2 = A.print2 or A.print3
if A.print2:
    A.plain = True
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial", "mathtext.bf": "Arial:bold",
                         "mathtext.sf": "Arial", "font.sans-serif": ["Arial", "Liberation Sans"], "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                         "text.color": "k", "axes.labelcolor": "k", "xtick.color": "k", "ytick.color": "k"})
if A.print_:
    A.plain = True
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "font.sans-serif": ["Arial", "Liberation Sans"]})
if A.plain:
    plt.rcParams.update({"xtick.direction": "out", "ytick.direction": "out", "xtick.top": False, "ytick.right": False,
                         "xtick.minor.visible": False, "ytick.minor.visible": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                         "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
RUN = ROOT / "runs/2026-11-13_fig6_revision"; OUT = Path(A.out); SD = Path(A.source_data)
# paper/build_final.py: PAPER_OUT_DIR redirects every output (figure, numbers, source data) away from runs/
PAPER_OUT = os.environ.get("PAPER_OUT_DIR")
if PAPER_OUT:
    OUT = Path(PAPER_OUT); SD = OUT / "source_data"
SD.mkdir(parents=True, exist_ok=True)
MAP = pd.read_csv(RUN / "map.csv"); CUR = pd.read_csv(RUN / "curves.csv"); PR = pd.read_csv(RUN / "paired.csv"); NEED = pd.read_csv(RUN / "needed.csv")
RES = pd.read_csv(RUN / "results.csv"); RES = RES[RES.skipped.isna()].copy()
RES["rule_id"] = RES.rule + np.where(RES.ell.notna(), " " + RES.ell.astype(str), "")
RES.loc[RES.cpd_smacof_ci.isna() | (RES.lcc_frac < 0.5), ["cpd_smacof_ci", "knn_smacof_ci"]] = 0.0
EX = RUN / "examples"
NUM = []                                                   # numbers printed on the figure -> fig6_rules_numbers.txt

# ---- rule names and colours, used in every panel (no orange, no CPD blue: those are the KNN / CPD colours) ----
C_HARD, C_SOFT, C_EXP, C_RING, C_FLAT = "k", "#3b4cc0", "#2a7f62", "#7b4ea3", S.C_FE
RING_D0, RING_W = 0.3, 0.05
ELL_EX = (0.2, 0.5, 1.0)          # panel c examples at D ~ 0.1
ELL_CURVES = [0.1, 0.2, 0.3, 0.5, 1.0]
D_TILE = 0.1
TILES = [("hard", None, "Hard RGG", C_HARD), ("soft", 0.3, "Soft RGG, range 0.3", C_SOFT), ("exp", None, "Exponential", C_EXP),
         ("ring", None, "Ring", C_RING), ("flat", None, "False edges only", C_FLAT)]
D_RULES = [("hard", None, "Hard RGG", C_HARD), ("soft", 0.3, "Soft RGG, range 0.3", C_SOFT), ("exp", None, "Exponential", C_EXP), ("ring", None, "Ring", C_RING)]
FE_RATIO = 0.3
D_FE_MAX = 0.5                     # with 30% false edges the total density is 0.65 here; beyond, the near-complete collapse of Fig 5c takes over
CEXP = {"c1", "c2", "c3"}          # David 25 Nov: panel C explainer options (c1 one kernel plot, c2 none, c3 plain-titled mini-plots); also fix panel A label
CBAR = {"main", "ccbar"} | CEXP           # panel C with the continuous ell colour bar (6-H, David 17 Nov); "labels" = the 13 Nov curve-end labels


def rid(rule, ell):
    return rule + ("" if ell is None else f" {ell}")


def ex_path(rule, ell, d, ratio, seed=0, exp="X2", beta=None):
    e = "None" if ell is None else str(ell); b = "None" if beta is None else str(beta)
    return EX / f"{exp}_{rule}_{e}_{b}_{d}_{seed}_{ratio}_0.0.npz"


def nearest_cell(ell, d=0.1):
    e = MAP.ell.iloc[(MAP.ell - ell).abs().argmin()]; g = MAP[np.isclose(MAP.ell, e)]
    return g.iloc[(g.density - d).abs().argmin()]


def cur(rule, ell, ratio, min_n=3):
    g = CUR[(CUR.rule_id == rid(rule, ell)) & np.isclose(CUR.ratio, ratio)].sort_values("d")
    return g[g.n >= min_n]


def seed0(exp, rule, ell, d=None, beta=None, ratio=0.0):
    """CPD, KNN, D of the displayed (seed 0) graph."""
    m = (RES.exp == exp) & (RES.rule == rule) & (RES.seed == 0) & np.isclose(RES.ratio, ratio)
    m &= RES.ell.isna() if ell is None else np.isclose(RES.ell, ell)
    if d is not None:
        m &= np.isclose(RES.d, d)
    if beta is not None:
        m &= np.isclose(RES.beta, beta)
    r = RES[m].iloc[0]; return r.cpd_smacof_ci, r.knn_smacof_ci, r.density


def nominor(ax):
    """Log axes: keep the minor ticks (short, unlabelled) so the log scale is visible; only decades are labelled."""
    if A.plain:
        ax.minorticks_off(); return
    ax.tick_params(which="minor", length=1.5); ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())


def logd(ax, lab, lo=0.01, hi=1.0, ticks=(0.01, 0.03, 0.1, 0.3, 1), ylab=True, xlab="$D$"):
    ax.set_xscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(-0.02, 1.04); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks(list(ticks)); ax.set_xticklabels([f"{t:g}" for t in ticks]); nominor(ax)
    if xlab:
        ax.set_xlabel(xlab, labelpad=1)
    if ylab:
        ax.set_ylabel(lab, labelpad=1)
    else:
        ax.set_yticklabels([])


# ============================================================ panel a: rules
# (name, [(p(d), colour, label)], field p(d) for the cartoon)
soft_short, soft_long = (lambda d: np.exp(-(d / 0.1) ** 2)), (lambda d: 0.3 * np.exp(-(d / 0.5) ** 2))
RULES_A = [("Hard RGG", [((lambda d: (d <= 0.12).astype(float)), C_HARD, None)], None),
           ("Soft RGG", [(soft_short, C_SOFT, "short range"), (soft_long, "#9aa6e0", "long range")], soft_short),
           ("Exponential", [((lambda d: np.exp(-d / 0.08)), C_EXP, None)], None),
           ("Ring", [((lambda d: np.exp(-((d - RING_D0) / RING_W) ** 2)), C_RING, None)], None),
           ("False edges only", [((lambda d: np.full_like(d, 0.15)), C_FLAT, None)], None)]


def field_icon(ax, pf, color, n_edges=14, seed=3, centre=(0.0, 0.0), res=301, field_color=None):
    """Disc with the edge probability from one node drawn as a field (white = 0, rule colour = 1), the sampled nodes,
    and about n_edges of the edges that node gets."""
    g = np.linspace(-0.5, 0.5, res); xx, yy = np.meshgrid(g, g)
    Z = np.clip(pf(np.hypot(xx - centre[0], yy - centre[1])), 0, 1); Z = np.where(np.hypot(xx, yy) <= 0.5, Z, np.nan)
    cm = LinearSegmentedColormap.from_list("f", ["#ffffff", field_color or color])
    ax.imshow(Z, extent=(-0.5, 0.5, -0.5, 0.5), origin="lower", cmap=cm, vmin=0, vmax=1, interpolation="bilinear", zorder=0, alpha=0.9)
    X, rng = S.disk_points(400, seed); i = np.argmin(np.hypot(X[:, 0] - centre[0], X[:, 1] - centre[1]))
    ax.scatter(*X.T, s=1.1, c="#707070", lw=0, zorder=1)
    p = np.clip(pf(np.hypot(*(X - X[i]).T)), 0, 1); p[i] = 0; p = np.clip(p * n_edges / p.sum(), 0, 1)
    for j in np.flatnonzero(rng.random(len(X)) < p):
        ax.plot(*np.c_[X[i], X[j]], color=color, lw=0.35, zorder=2, alpha=0.85)
    ax.scatter([X[i, 0]], [X[i, 1]], s=9, c=color, zorder=3, lw=0)
    ax.add_patch(Circle((0, 0), 0.5, fill=False, lw=0.7)); ax.set_xlim(-0.55, 0.55); ax.set_ylim(-0.55, 0.55)
    ax.set_aspect("equal"); ax.axis("off")


def panel_a(f, ax_at, x0, y0, w_each=34, fix=False):
    for i, (name, curves, field) in enumerate(RULES_A):
        x = x0 + i * w_each; col = curves[0][1]
        axc = ax_at(x + 5, y0 + 5, w_each - 9, 11) if A.print_ else ax_at(x + 5, y0 + 6, w_each - 9, 12); d = np.linspace(0, 0.75, 300)
        for pf, c, lab in curves:
            axc.plot(d, pf(d), color=c, lw=1.2); axc.fill_between(d, 0, pf(d), color=c, alpha=0.12, lw=0)
        axc.set_xlim(0, 0.75); axc.set_ylim(0, 1.08); axc.set_xticks([0, 0.25, 0.5, 0.75]); axc.set_xticklabels(["0", "", "0.5", ""])
        axc.set_yticks([0, 1]); axc.tick_params(labelsize=6, length=1.8, pad=1)
        if i == 0:
            axc.set_ylabel("edge\nprobability", fontsize=6, labelpad=1 if A.print_ else (-1 if A.plain else 1))
        axc.set_xlabel("distance $d$", fontsize=6, labelpad=0.5); axc.set_title(name, fontsize=7, pad=2)
        if name == "Soft RGG":
            axc.text(0.2, 0.78, "$\\ell$ = 0.1, $\\beta$ = 1", fontsize=6, color=C_SOFT, ha="left")
            axc.text(0.2 if fix else 0.42, 0.42 if fix else 0.33, "$\\ell$ = 0.5, $\\beta$ = 0.3", fontsize=6, color="#6b7bd0", ha="left")   # fix: inside the frame
        field_icon(ax_at(x + 3, y0 + 25, w_each - 6, w_each - 7) if A.print_ else ax_at(x + 3, y0 + 23, w_each - 6, w_each - 6), field or curves[0][0], col, field_color="#c4c4c4" if name == "Hard RGG" else None)


# ============================================================ panel b: tiles at D = 0.1 (true edges only)
def panel_b(f, ax_at, x0, y0, w=24):
    t = np.load(ex_path("hard", None, D_TILE, 0.0)); X = t["Xall"].astype(float)
    ax = ax_at(x0, y0 + 4, w, w); S.recon_xy(ax, X, None, title="Ground truth", sub="N = 500, $D$ = 0.1\ntrue edges only")
    for k, (rule, ell, name, col) in enumerate(TILES):
        p = ex_path(rule, ell, D_TILE, 0.0)
        c = cur(rule, ell, 0.0); c = c[np.isclose(c.d, D_TILE)].iloc[0]; cp, kn, _ = seed0("X2", rule, ell, d=D_TILE)
        extra = f"\nmean degree {c.density * 499:.0f}\nno edge shorter than {c.emin:.2f}" if rule == "ring" else ""
        ax = ax_at(x0 + (k + 1) * (w + 4.5), y0 + 4, w, w); S.recon_file(ax, p, title=name, sub=f"CPD {cp:.2f}  KNN {kn:.2f}" + extra)
        NUM.append(f"b tile {name} (seed 0 shown): D {D_TILE}, CPD {cp:.2f}, KNN {kn:.2f}; medians of 5 seeds CPD {c.cpd:.2f}, KNN {c.knn:.2f}, "
                   f"mean degree {c.density * 499:.1f}, nn15 {c.nn15:.3f}, shortest edge {c.emin:.3f}, longest hop {c.diameter:.0f}")


# ============================================================ panel c: soft rule, one curve per range
def panel_c(f, ax_at, x0, y0, variant, need=True):
    if variant == "bmaps":
        panel_c_maps(f, ax_at, x0, y0)
    else:
        for j, (metric, lab) in enumerate((("knn", "KNN"), ("cpd", "CPD"))):
            cx, cw = (x0 + 8 + j * 47, 30) if variant in CBAR else (x0 + 10 + j * 42, 33)
            py, ph = (y0 + 22, 31) if A.print_ else (y0 + 18, 33)    # print: room for the cartoon axis labels above
            ax = ax_at(cx, py, cw, ph)
            cmap = plt.get_cmap("Oranges") if j == 0 else plt.get_cmap("Blues"); cols = []
            for k, e in enumerate(ELL_CURVES):
                g = MAP[np.isclose(MAP.ell, e)].sort_values("density"); g = g[(g.density > 0) & (g.lcc >= 0.5) & (g.n >= 3)]
                if variant in CBAR:                            # colour from log(ell), to match the continuous colour bar
                    col = cmap(0.35 + 0.6 * np.log(e / ELL_CURVES[0]) / np.log(ELL_CURVES[-1] / ELL_CURVES[0]))
                else:
                    col = cmap(0.35 + 0.6 * k / (len(ELL_CURVES) - 1))
                cols.append(col)
                ax.plot(g.density, g[metric], "o-", color=col, lw=1, ms=2, mec="k", mew=0.2, label=f"{e:g}")
                last = e == ELL_CURVES[-1]
                if j == 0 and variant not in CBAR:             # range labels at the curve ends (KNN panel; the CPD ends crowd the top)
                    up = {0.1: 4, 0.2: 3, 0.3: 11, 0.5: 3, 1.0: 1}[e]
                    ax.annotate(f"$\\ell$ = {e:g}", (g.density.iloc[-1], g[metric].iloc[-1]), xytext=(-4 if last else 0, up), textcoords="offset points",
                                fontsize=6, ha="right" if last else "center", color=cmap(0.95))
            logd(ax, lab, lo=0.005, ticks=(0.01, 0.03, 0.1, 0.3, 1))
            if variant in CBAR:                                # David picked this (6-H, 17 Nov): continuous colour bar for the range (log scale) instead of curve labels
                from matplotlib.colors import LinearSegmentedColormap as LSC, LogNorm
                from matplotlib.cm import ScalarMappable
                sub_cm = LSC.from_list("sub", [cmap(v) for v in np.linspace(0.35, 0.95, 256)])
                sm = ScalarMappable(norm=LogNorm(ELL_CURVES[0], ELL_CURVES[-1]), cmap=sub_cm)
                cb = f.colorbar(sm, cax=ax_at(cx + cw + 1, py, 1.8, ph), ticks=ELL_CURVES)
                cb.ax.set_yticklabels([f"{e:g}" for e in ELL_CURVES], fontsize=6); cb.ax.minorticks_off(); cb.ax.tick_params(length=1.5, pad=1.5)
                cb.outline.set_linewidth(0.4); cb.ax.set_title("$\\ell$", fontsize=7, pad=2)
        if variant in CEXP:
            panel_c_head(f, ax_at, x0, y0, variant)
        else:
          # header: the formula and two cartoons (what varies along a curve, and between curves)
          f.text((x0 + 10) / f.W, 1 - (y0 + 1.5) / f.H, "Soft RGG\n$p=\\beta\\,e^{-(d/\\ell)^2}$\ntrue edges only", fontsize=7.5, va="top", color="#333333", linespacing=1.3)
          dd = np.linspace(0, 0.75, 200); greys = ("#c4c4c4", "#8a8a8a", "#2b2b2b")
          for k, (xx, title) in enumerate(((x0 + 42, "along a curve: $\\beta$ rises"), (x0 + 70, "between curves: range $\\ell$"))):
              m = ax_at(xx, y0 + 2, 17, 9.5)
              for c, (b, e) in zip(greys, ((0.1, 0.3), (0.3, 0.3), (1.0, 0.3)) if k == 0 else ((1.0, 0.1), (1.0, 0.3), (1.0, 1.0))):
                  m.plot(dd, b * np.exp(-(dd / e) ** 2), color=c, lw=1)
              if k == 0:
                  m.axhline(1, color="k", ls=":", lw=0.5); m.text(0.73, 0.93, "$\\beta$ = 1", fontsize=6, ha="right", va="top")
                  m.annotate("", xy=(0.03, 0.98), xytext=(0.03, 0.14), arrowprops=dict(arrowstyle="->", lw=0.6)); m.text(0.07, 0.5, "$\\beta$", fontsize=6.5, va="center")
              else:
                  m.annotate("", xy=(0.74, 0.37), xytext=(0.12, 0.37), arrowprops=dict(arrowstyle="->", lw=0.6)); m.text(0.45, 0.45, "$\\ell$", fontsize=6.5, ha="center")
              m.set_xlim(0, 0.75); m.set_ylim(0, 1.3); m.set_xticks([0, 0.5]); m.set_xticklabels(["0", "0.5"]); m.set_yticks([0, 1]); m.tick_params(labelsize=6, length=1.5, pad=1)
              m.set_xlabel("distance $d$", fontsize=6, labelpad=0.5); m.set_ylabel("$p$", fontsize=6, labelpad=1)
              m.set_title(title, fontsize=6, pad=2)
    # examples i-iii at D ~ 0.1
    EXX = x0 + 108
    for k, e in enumerate(ELL_EX):
        c = nearest_cell(e); ax = ax_at(EXX + k * 20, y0 + 8, 18.5, 18.5)
        p = ex_path("soft", c.ell, 0.0, 0.0, exp="X1", beta=c.beta); cp, kn, dn = seed0("X1", "soft", c.ell, beta=c.beta)
        S.recon_file(ax, p, title=f"{'i' * (k + 1)}  $\\ell$ = {c.ell:g}", sub=f"$\\beta$ = {c.beta:.2f}\nCPD {cp:.2f}\nKNN {kn:.2f}", s=1.2)
        NUM.append(f"c example {'i' * (k + 1)} (seed 0 shown): ell {c.ell}, beta {c.beta}, D {dn:.3f}, CPD {cp:.2f}, KNN {kn:.2f}; "
                   f"medians of 5 seeds: D {c.density:.3f}, CPD {c.cpd:.2f}, KNN {c.knn:.2f}, longest hop {c.diameter:.0f}")
    f.text((EXX + 29) / f.W, 1 - (y0 + 2) / f.H, "$D$ ≈ 0.1, true edges only", fontsize=7, ha="center", va="top", color="#333333")
    if not need:                       # Fig S7: the maps and their three marked examples only
        return
    # density needed for CPD >= 0.9 against range
    ax = ax_at(EXX + 9, y0 + 37, 48, 23)
    nd = NEED.dropna(subset=["d_needed"]); bstep = np.exp(np.diff(np.log(np.sort(MAP.beta.unique()))).mean())   # one beta grid step
    ax.errorbar(nd.ell, nd.d_needed, yerr=[nd.d_needed - nd.d_needed / bstep, 0 * nd.d_needed], fmt="o-", color=C_SOFT, ms=2.4, lw=1.0, mec="k", mew=0.25,
                elinewidth=0.6, capsize=1.2, label="soft RGG")
    h = cur("hard", None, 0.0); hn = h[h.cpd >= 0.9].d.min(); hprev = h[h.d < hn].d.max()
    ax.axhspan(hprev, hn, color="k", alpha=0.12, lw=0); ax.axhline(hn, color="k", ls=(0, (3, 1.6)), lw=0.9, label="hard RGG")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("interaction range $\\ell$", labelpad=1, fontsize=7); ax.set_ylabel("$D$ needed\nfor CPD ≥ 0.9", labelpad=1, fontsize=7)
    ax.set_xticks([0.1, 0.2, 0.5, 1]); ax.set_xticklabels(["0.1", "0.2", "0.5", "1"]); ax.set_xlim(0.06, 1.2); ax.set_ylim(0.007, 1.2)
    ax.set_yticks([0.01, 0.1, 1]); ax.set_yticklabels(["0.01", "0.1", "1"]); nominor(ax)
    ax.legend(loc="upper left", fontsize=6, handlelength=1.8)
    NUM.append(f"c needed: hard RGG D_needed {hn} (previous grid D {hprev}); beta grid step x{bstep:.2f}; soft: " + "; ".join(f"ell {r.ell:g} -> D {r.d_needed:.3f}" for r in nd.itertuples())
               + "; never: " + ", ".join(f"{r.ell:g}" for r in NEED[NEED.d_needed.isna()].itertuples()))



def panel_c_head(f, ax_at, x0, y0, variant):
    """Panel C header options (David 25 Nov: plain names, 'not a fan of too much extra text').
    c1: one small kernel plot (ell = 0.1, 0.3, 1 in the CPD colours; one lower beta curve), arrows marked beta and ell
    c2: no cartoon; the formula with the two names only
    c3: the two 6-H cartoons, retitled with the names"""
    names = "$\\ell$: interaction range\n$\\beta$: maximum probability"
    if variant == "c3":
        form = "$p=\\beta\\,\\exp[-(d/\\ell)$²$]$" if A.print_ else "$p=\\beta\\,e^{-(d/\\ell)^2}$"   # print: no 0.49x nested superscript (< 5 pt)
        f.text((x0 + 10) / f.W, 1 - (y0 + 1.5) / f.H, "Soft RGG\n" + form + "\ntrue edges only", fontsize=7.5, va="top", color="#333333", linespacing=1.3)
    else:
        f.text((x0 + 10) / f.W, 1 - (y0 + 1.5) / f.H, "Soft RGG, true edges only\n$p=\\beta\\,e^{-(d/\\ell)^2}$\n" + names, fontsize=7.5, va="top", color="#333333", linespacing=1.35)
    dd = np.linspace(0, 0.75, 200)
    if variant == "c1":
        m = ax_at(x0 + 58, y0 + 1.5, 26, 11); cm = plt.get_cmap("Blues")
        for e in (0.1, 0.3, 1.0):
            m.plot(dd, np.exp(-(dd / e) ** 2), color=cm(0.35 + 0.6 * np.log(e / 0.1) / np.log(10)), lw=1)
        m.plot(dd, 0.35 * np.exp(-(dd / 0.3) ** 2), color=cm(0.35 + 0.6 * np.log(3) / np.log(10)), lw=1, ls="--")
        m.annotate("", xy=(0.015, 0.99), xytext=(0.015, 0.37), arrowprops=dict(arrowstyle="->", lw=0.6)); m.text(0.04, 0.62, "$\\beta$", fontsize=6.5, va="center")
        m.annotate("", xy=(0.72, 0.62), xytext=(0.16, 0.62), arrowprops=dict(arrowstyle="->", lw=0.6)); m.text(0.44, 0.7, "$\\ell$", fontsize=6.5, ha="center")
        m.set_xlim(0, 0.75); m.set_ylim(0, 1.15); m.set_xticks([0, 0.5]); m.set_xticklabels(["0", "0.5"]); m.set_yticks([0, 1]); m.tick_params(labelsize=6, length=1.5, pad=1)
        m.set_xlabel("distance $d$", fontsize=6, labelpad=0.5); m.set_ylabel("$p$", fontsize=6, labelpad=1)
    elif variant == "c3":
        # David 25 Nov (picked 6-K): cleaner, two curves each; beta arrow away from the axis
        greys = ("#b5b5b5", "#2b2b2b")
        cx = (x0 + 40, x0 + 74) if A.print_ else (x0 + 42, x0 + 70)   # print: wider cartoons, the comparison right of each
        for k, (xx, title) in enumerate(((cx[0], "$\\beta$: maximum probability"), (cx[1], "$\\ell$: interaction range"))):
            m = ax_at(xx, y0 + 2, 19, 10.5) if A.print_ else ax_at(xx, y0 + 2, 17, 9.5)
            for c, (b, e) in zip(greys, ((0.3, 0.3), (1.0, 0.3)) if k == 0 else ((1.0, 0.1), (1.0, 0.5))):
                m.plot(dd, b * np.exp(-(dd / e) ** 2), color=c, lw=1)
            if k == 0:   # at d = 0.15 from the low-beta curve up to the high-beta curve
                m.annotate("", xy=(0.15, 0.74), xytext=(0.15, 0.27), arrowprops=dict(arrowstyle="->", lw=0.6, shrinkA=0, shrinkB=0))
                m.text(0.27, 0.62, "$\\beta_1$", fontsize=6, color=greys[1]); m.text(0.04, 0.04, "$\\beta_2$", fontsize=6, color="#8a8a8a", va="bottom")
                m.text(*((1.05, 0.6, "$\\beta_1 > \\beta_2$") if A.print_ else (0.73, 1.0, "$\\beta_1 > \\beta_2$")), fontsize=6, ha="left" if A.print_ else "right", va="top",
                       transform=m.transAxes if A.print_ else m.transData)
            else:        # at p = e^-1: from where the short range crosses (d = 0.1) to where the long one does (d = 0.5)
                m.annotate("", xy=(0.5, np.exp(-1)), xytext=(0.1, np.exp(-1)), arrowprops=dict(arrowstyle="->", lw=0.6, shrinkA=0, shrinkB=0))
                m.text(0.55, 0.5, "$\\ell_1$", fontsize=6, color=greys[1]); m.text(0.21, 0.06, "$\\ell_2$", fontsize=6, color="#8a8a8a", va="bottom")
                m.text(*((1.05, 0.6, "$\\ell_1 > \\ell_2$") if A.print_ else (0.73, 1.0, "$\\ell_1 > \\ell_2$")), fontsize=6, ha="left" if A.print_ else "right", va="top",
                       transform=m.transAxes if A.print_ else m.transData)
            m.set_xlim(0, 0.75); m.set_ylim(0, 1.15); m.set_xticks([0, 0.5]); m.set_xticklabels(["0", "0.5"]); m.set_yticks([0, 1])
            m.tick_params(labelsize=6, length=1.5, pad=1, top=False, right=False, direction="out"); m.minorticks_off()
            m.set_xlabel("distance $d$", fontsize=6, labelpad=0.5); m.set_ylabel("$p$", fontsize=6, labelpad=1)
            m.set_title(title, fontsize=6, pad=2)


def panel_c_maps(f, ax_at, x0, y0):
    """Variant (Supplement S7): KNN and CPD maps over range x interaction probability with lines of equal D."""
    ells, betas = np.sort(MAP.ell.unique()), np.sort(MAP.beta.unique())
    grid = lambda col: MAP.pivot(index="beta", columns="ell", values=col).reindex(index=betas, columns=ells).values
    Z_cpd, Z_knn, Z_d = grid("cpd"), grid("knn"), grid("density")
    le, lb = np.log10(ells), np.log10(betas); db = np.diff(lb).mean()
    edges = np.r_[le[0] - (le[1] - le[0]) / 2, (le[1:] + le[:-1]) / 2, le[-1] + (le[-1] - le[-2]) / 2]
    for j, (Z, cm, lab, lc) in enumerate(((Z_knn, "afmhot", "KNN", "w"), (Z_cpd, "Blues_r", "CPD", "k"))):
        ax = ax_at(x0 + 12 + j * 42, y0 + 6, 31, 31)
        im = ax.pcolormesh(edges, np.r_[lb - db / 2, lb[-1] + db / 2], np.ma.masked_invalid(Z), cmap=cm, vmin=0, vmax=1, shading="flat")
        cs = ax.contour(le, lb, Z_d, levels=[0.03, 0.1, 0.3], colors=lc, linewidths=0.7, linestyles=[":", "-", "--"])
        ax.clabel(cs, fmt={0.03: "D 0.03", 0.1: "D 0.1", 0.3: "D 0.3"}, fontsize=6.5, inline=True, inline_spacing=3, colors=lc)
        tk = [0.05, 0.1, 0.2, 0.5, 1]; ax.set_xticks(np.log10(tk)); ax.set_xticklabels([str(t) for t in tk])
        tk = [0.003, 0.01, 0.03, 0.1, 0.3, 1]; ax.set_yticks(np.log10(tk)); ax.set_yticklabels([str(t) for t in tk] if j == 0 else [])
        ax.tick_params(which="minor", length=0); ax.set_xlabel("interaction range $\\ell$", labelpad=1, fontsize=7)
        if j == 0:
            ax.set_ylabel("interaction probability $\\beta$", labelpad=1, fontsize=7)
        ax.set_title(lab, fontsize=8, pad=2)
        cb = f.colorbar(im, cax=ax_at(x0 + 12 + j * 42 + 31.6, y0 + 6, 1.6, 31)); cb.ax.tick_params(labelsize=5.5, length=1.5)
        if j == 1:
            for k, e in enumerate(ELL_EX):
                c = nearest_cell(e); ax.plot(np.log10(c.ell), np.log10(c.beta), "o", ms=4.5, mfc="none", mec="k", mew=0.8)
                ax.annotate("i" * (k + 1), (np.log10(c.ell), np.log10(c.beta)), xytext=(-3, -3), textcoords="offset points", fontsize=6.5, ha="right", va="top")
    f.text((x0 + 12) / f.W, 1 - (y0 + 1.5) / f.H, "Soft RGG  $p=\\beta\\,e^{-(d/\\ell)^2}$, true edges only: each cell one rule; lines of equal $D$", fontsize=7, va="top",
           bbox=dict(boxstyle="square,pad=0.25", fc="#f2f2f2", ec="none"))


# ============================================================ panel d: false edges, per rule, same true edges
def lighten(c, a=0.45):
    return tuple(1 - a * (1 - np.array(plt.matplotlib.colors.to_rgb(c))))


def hop_curve(rule, ell, ratio):
    g = RES[(RES.exp == "X2") & (RES.rule_id == rid(rule, ell)) & np.isclose(RES.ratio, ratio) & (RES.lcc_frac >= 0.5)]
    g = g.groupby("d").agg(hop=("diameter", "median"), n=("diameter", "size")).reset_index()
    return g[g.n >= 3]


def panel_d(f, ax_at, x0, y0, w=33, step=40, v2=False):
    for k, (rule, ell, name, col) in enumerate(D_RULES):
        x = x0 + k * step; lc = lighten(col)
        ax = ax_at(x, y0 + 9, w, 26)
        g0, g1 = cur(rule, ell, 0.0), cur(rule, ell, FE_RATIO); g1 = g1[g1.d <= D_FE_MAX]
        j = pd.merge(g0[["d", "cpd"]], g1[["d", "cpd"]], on="d", suffixes=("", "_n"))
        ax.fill_between(j.d, j.cpd_n, j.cpd, color=col, alpha=0.18, lw=0)
        S.plot_curve(ax, g0, "cpd", col, band=not v2, mk="o")
        if not v2:   # v2 (David 25 Nov): the seed IQR bands looked like the gap shading "leaking" past the false-edge line; only the gap is shaded
            ax.fill_between(g1.d, g1.cpd_q1, g1.cpd_q3, color=col, alpha=0.15, lw=0)
        ax.plot(g1.d, g1.cpd, "-", color=col, lw=1.1); ax.plot(g1.d, g1.cpd, "o", mfc="white", mec=col, ms=2.2, mew=0.6)
        logd(ax, "CPD", ylab=(k == 0), xlab=None); ax.set_xticklabels([]); ax.set_title(name, fontsize=7.5, pad=2)
        dmax = {"soft": float(MAP[np.isclose(MAP.ell, ell) & np.isclose(MAP.beta, 1)].density.median()) if rule == "soft" else None,
                "ring": 0.13}.get(rule) if v2 else None   # densest reachable graph (beta = 1); soft from the X1 map, ring = its X2 grid end
        if v2 and dmax:    # David 25 Nov: dotted line at the maximum density, short label
            ax.axvline(dmax, color="#555555", ls=":", lw=0.8, zorder=0)
            ax.text(dmax * 1.12, 0.05, "max $D$", fontsize=6.5, ha="left", va="bottom", color="#555555")
            NUM.append(f"d {name}: max D (beta = 1) {dmax:.3f}")
        elif rule == "ring":
            ax.text(0.97, 0.05, "reachable up to\n$D$ = 0.13 ($\\beta$ = 1)", transform=ax.transAxes, fontsize=6.5, ha="right", va="bottom", color=col)
        # longest hop distance, same x axis
        ah = ax_at(x, y0 + 36, w, 17)
        h0, h1 = hop_curve(rule, ell, 0.0), hop_curve(rule, ell, FE_RATIO)
        h1 = h1[h1.d <= D_FE_MAX]
        ah.plot(h0.d, h0.hop, "o-", color=col, ms=2.2, lw=1.1, mec="k", mew=0.25)
        ah.plot(h1.d, h1.hop, "-", color=col, lw=1.1); ah.plot(h1.d, h1.hop, "o", mfc="white", mec=col, ms=2.2, mew=0.6)
        ah.set_xscale("log"); ah.set_xlim(0.01, 1.0); ah.set_yscale("log"); ah.set_ylim(1.5, 80)
        ah.set_xticks([0.01, 0.03, 0.1, 0.3, 1]); ah.set_xticklabels(["0.01", "0.03", "0.1", "0.3", "1"]); ah.set_yticks([2, 5, 10, 20, 50]); ah.set_yticklabels(["2", "5", "10", "20", "50"] if k == 0 else [])
        nominor(ah); ah.set_xlabel("$D$ (true edges)", labelpad=1)
        if v2 and dmax:
            ah.axvline(dmax, color="#555555", ls=":", lw=0.8, zorder=0)
        if k == 0:
            ah.set_ylabel("longest hop\ndistance", labelpad=1)
        pr = PR[PR.rule_id == rid(rule, ell)]
        for dd in (0.03, 0.05, 0.1):
            a0 = j[np.isclose(j.d, dd)]; b0 = h0[np.isclose(h0.d, dd)]; b1 = h1[np.isclose(h1.d, dd)]; q = pr[np.isclose(pr.d, dd)]["drop"]
            if len(a0) and len(b0):
                NUM.append(f"d {name} D {dd}: CPD {a0.cpd.iloc[0]:.2f} -> {a0.cpd_n.iloc[0]:.2f} (median paired gap {q.median():.2f}, IQR {q.quantile(.25):.2f}-{q.quantile(.75):.2f}, n {len(q)}); "
                           f"longest hop {b0.hop.iloc[0]:.0f} -> {b1.hop.iloc[0] if len(b1) else float('nan'):.0f}")
    # legend line above the columns (the two marker styles) instead of an in-axes legend
    xc = x0 + 2 * step - step / 2 + w / 2; yl = y0 + 0.3
    txt2 = f"true edges + {int(FE_RATIO * 100)}% false edges" if v2 else f"the same true edges with {int(FE_RATIO * 100)}% false edges"
    if v2:   # David 25 Nov: legend in the white space between panels C and D
        yl = y0 + 2.2
    for dx, mk, txt in ((-30, dict(color="k", mec="k", mew=0.25), "true edges only"), (6, dict(mfc="white", mec="k", mew=0.6), txt2)):
        la = ax_at(xc + dx, yl, 5, 3.2); la.axis("off"); la.set_xlim(0, 1); la.set_ylim(0, 1)
        la.plot([0, 1], [0.5, 0.5], "-", color="k", lw=1.1); la.plot([0.5], [0.5], "o", ms=2.2, **mk)
        f.text((xc + dx + 6) / f.W, 1 - (yl + 1.6) / f.H, txt, fontsize=7, ha="left", va="center", color="#333333")


HOPX = {"dhops": ("diameter", "longest hop distance\n(true edges)", (70, 1.7), [2, 3, 5, 10, 20, 50]),
        "dhopsmean": ("hop_mean", "mean hop distance\n(true edges)", (25, 1.4), [1.5, 2, 3, 5, 10, 20]),
        "dhybrid": ("hop_mean", "mean hop distance", (25, 1.4), [2, 3, 5, 10, 20])}


def hopx(ax, kind, ylab=True, xlab=True):
    """Log x axis in hops, many hops on the left so sparse graphs sit where they sit on the D axis."""
    col, lab, lim, ticks = HOPX[kind]
    ax.set_xscale("log"); ax.set_xlim(*lim); ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
    nominor(ax)
    if xlab:
        ax.set_xlabel(lab, labelpad=1)
    if not ylab:
        ax.set_yticklabels([])


def panel_d_hops(f, ax_at, x0, y0, kind, w=33, step=40):
    """Trial (17 Nov, David): panel d against the hop distance of the true-edge graph instead of D
    (kind dhops: longest hop distance; dhopsmean: mean hop distance; both averaged over the 5 seeds).
    Top: CPD without / with 30% false edges, same true edges (gap shaded). Bottom: CPD lost to the false edges
    (paired, median over seeds) against the same hop distance, this rule in colour, the other rules in grey."""
    hc = HOPX[kind][0]
    loss, hx = {}, {}
    for rule, ell, name, col in D_RULES:
        p = PR[(PR.rule_id == rid(rule, ell)) & (PR.d <= D_FE_MAX)]
        g = p.groupby("d").agg(hop=(hc, "mean"), loss=("drop", "median"), n=("drop", "size")).reset_index().query("n >= 3")
        loss[name] = g; hx[name] = g[["d", "hop"]]
    for k, (rule, ell, name, col) in enumerate(D_RULES):
        x = x0 + k * step
        if kind == "dhybrid":          # top row exactly as in the main figure (CPD against D)
            ax = ax_at(x, y0 + 9, w, 26)
            g0 = cur(rule, ell, 0.0); g1 = cur(rule, ell, FE_RATIO); g1 = g1[g1.d <= D_FE_MAX]
            j = pd.merge(g0[["d", "cpd"]], g1[["d", "cpd"]], on="d", suffixes=("", "_n"))
            ax.fill_between(j.d, j.cpd_n, j.cpd, color=col, alpha=0.18, lw=0)
            S.plot_curve(ax, g0, "cpd", col, band=True, mk="o")
            ax.fill_between(g1.d, g1.cpd_q1, g1.cpd_q3, color=col, alpha=0.15, lw=0)
            ax.plot(g1.d, g1.cpd, "-", color=col, lw=1.1); ax.plot(g1.d, g1.cpd, "o", mfc="white", mec=col, ms=2.2, mew=0.6)
            logd(ax, "CPD", ylab=(k == 0), xlab="$D$ (true edges)"); ax.set_title(name, fontsize=7.5, pad=2)
            if rule == "ring":
                ax.text(0.97, 0.05, "reachable up to\n$D$ = 0.13 ($\\beta$ = 1)", transform=ax.transAxes, fontsize=6.5, ha="right", va="bottom", color=col)
            ah = ax_at(x, y0 + 43, w, 17)
            for nm, L in loss.items():
                if nm != name:
                    ah.plot(L.hop, L.loss, "-", color="#c8c8c8", lw=0.8, zorder=1)
            L = loss[name]; ah.plot(L.hop, L.loss, "o-", color=col, lw=1.1, ms=2.2, mec="k", mew=0.25, zorder=3)
            ah.set_ylim(-0.03, 1.0); ah.set_yticks([0, 0.5, 1.0]); hopx(ah, kind, ylab=(k == 0))
            if k == 0:
                ah.set_ylabel("CPD lost to\nfalse edges", labelpad=1)
            continue
        ax = ax_at(x, y0 + 9, w, 26)
        g0 = cur(rule, ell, 0.0); g1 = cur(rule, ell, FE_RATIO)
        j = pd.merge(g0[["d", "cpd"]], g1[["d", "cpd"]], on="d", suffixes=("", "_n")).merge(hx[name], on="d")
        g0 = g0.merge(hx[name], on="d")
        ax.fill_between(j.hop, j.cpd_n, j.cpd, color=col, alpha=0.18, lw=0)
        ax.plot(g0.hop, g0.cpd, "o-", color=col, lw=1.1, ms=2.2, mec="k", mew=0.25)
        ax.plot(j.hop, j.cpd_n, "-", color=col, lw=1.1); ax.plot(j.hop, j.cpd_n, "o", mfc="white", mec=col, ms=2.2, mew=0.6)
        ax.set_ylim(-0.02, 1.04); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); hopx(ax, kind, ylab=(k == 0), xlab=False); ax.set_xticklabels([])
        if k == 0:
            ax.set_ylabel("CPD", labelpad=1)
        ax.set_title(name, fontsize=7.5, pad=2)
        ah = ax_at(x, y0 + 36, w, 17)
        for nm, L in loss.items():
            if nm != name:
                ah.plot(L.hop, L.loss, "-", color="#c8c8c8", lw=0.8, zorder=1)
        L = loss[name]; ah.plot(L.hop, L.loss, "o-", color=col, lw=1.1, ms=2.2, mec="k", mew=0.25, zorder=3)
        ah.set_ylim(-0.03, 1.0); ah.set_yticks([0, 0.5, 1.0]); hopx(ah, kind, ylab=(k == 0))
        if k == 0:
            ah.set_ylabel("CPD lost to\nfalse edges", labelpad=1)
        for _, r in L.iterrows():
            NUM.append(f"{kind} {name} D {r.d}: {hc} {r.hop:.2f}, CPD lost {r.loss:.2f} (n {int(r.n)})")
    xc = x0 + 2 * step - step / 2 + w / 2; yl = y0 + 0.3
    for dx, mk, txt in ((-30, dict(color="k", mec="k", mew=0.25), "true edges only"), (6, dict(mfc="white", mec="k", mew=0.6), f"the same true edges with {int(FE_RATIO * 100)}% false edges")):
        la = ax_at(xc + dx, yl, 5, 3.2); la.axis("off"); la.set_xlim(0, 1); la.set_ylim(0, 1)
        la.plot([0, 1], [0.5, 0.5], "-", color="k", lw=1.1); la.plot([0.5], [0.5], "o", ms=2.2, **mk)
        f.text((xc + dx + 6) / f.W, 1 - (yl + 1.6) / f.H, txt, fontsize=7, ha="left", va="center", color="#333333")


def build_s7():
    """Supplementary Fig S7: KNN and CPD of the soft RGG over range x interaction probability (lines of equal D),
    and the three marked graphs at D ~ 0.1 (the same examples as Fig 6C)."""
    f, ax_at = S.fig(174, 49)
    S.letter(f, 2, 2, "a"); S.letter(f, 110, 2, "b")
    panel_c(f, ax_at, 4, 4, "bmaps", need=False)
    return f


def build(variant):
    if variant == "main":   # David 25 Nov: 6-K (variant c3) is the main Fig 6; 6-H stays as --variant ccbar
        variant = "c3"
    W, H = 174, 228
    f, ax_at = S.fig(W, H)
    S.letter(f, 2, 2, "a"); panel_a(f, ax_at, 2, 2, fix=variant in CEXP)
    S.letter(f, 2, 56, "b"); panel_b(f, ax_at, 6, 56)
    S.letter(f, 2, 94, "c"); panel_c(f, ax_at, 4, 94, variant)
    S.letter(f, 2, 160, "d")
    if variant in HOPX:
        panel_d_hops(f, ax_at, 12, 160, variant)
    else:
        panel_d(f, ax_at, 12, 160, v2=variant == "c3")
    return f


def print_fonts(f):
    """--print: set every text to the 26 Nov standard by role (letters 9 bold; axis labels, panel titles, headers 7;
    ticks, legends, notes 6). Mathtext with sub/superscripts is set to 7.2 pt so the 0.7x scripts stay >= 5 pt."""
    from matplotlib.text import Text
    for ax in f.axes:
        ax.tick_params(which="both", labelsize=6)
        for lab in (ax.xaxis.label, ax.yaxis.label):
            lab.set_fontsize(7)
        ax.title.set_fontsize(7 if ax.title.get_fontsize() >= 7 else 6)
        if ax.get_legend():
            for t in ax.get_legend().get_texts():
                t.set_fontsize(6)
    done = {id(ax.title) for ax in f.axes} | {id(a.xaxis.label) for a in f.axes} | {id(a.yaxis.label) for a in f.axes}
    for t in f.findobj(Text):
        if id(t) in done or not t.get_text().strip() or t in [x for a in f.axes for x in a.get_xticklabels() + a.get_yticklabels()]:
            continue
        z, txt = t.get_fontsize(), t.get_text()
        if t.get_fontweight() == "bold" and z >= 10:
            t.set_fontsize(9)
        elif txt.startswith("true edges") and t in f.texts:          # panel D key = legend
            t.set_fontsize(6)
        elif t.get_gid() == "script":
            t.set_fontsize(7.2)
        else:
            t.set_fontsize(7 if z >= 7 else 6)
    for ax in f.axes:      # sub/superscripts: keep the 0.7x script >= 5 pt
        for t in ax.texts + [ax.title]:
            if "_" in t.get_text() or "^" in t.get_text():
                t.set_fontsize(max(t.get_fontsize(), 7.2))


def build_print(variant):
    """Same layout as build() (6-L), drawn on a 170 x 200 mm page: the layout keeps its 174 x 228 mm coordinates
    (x scaled by 0.977, y by 0.877), so the fonts (in pt) are the printed sizes."""
    f, ax_at = S.fig(174, 228); f.set_size_inches(170 * S.MM, 200 * S.MM)
    S.letter(f, 2, 2, "a"); panel_a(f, ax_at, 5, 2, w_each=33.6, fix=True)     # 3 mm right: room for the two-line y label
    S.letter(f, 2, 56, "b"); panel_b(f, ax_at, 6, 56)
    S.letter(f, 2, 94, "c"); panel_c(f, ax_at, 4, 94, variant)
    S.letter(f, 2, 160, "d"); panel_d(f, ax_at, 12, 160, v2=variant == "c3")
    print_fonts(f)
    return f


# ============================================================ --print2 (6-N, 26 Nov standard v2): native 170 x 200 mm layout
# Same panels, data and numbers as 6-L / 6-M, laid out at printed size: letters 10 pt bold, titles / axis labels / headers 8 pt,
# ticks / legends / notes 7 pt, black text and lines (grey only for area fills and background nodes), no italics.
P2 = dict(W=170, H=200, ya=1, yb=45, yc=81, yd=145)
FT, FN = 8, 7                          # titles / labels / headers; ticks / legends / notes


def p2_letter(f, x, y, s):
    f.text(x / f.W, 1 - y / f.H, s.upper(), fontsize=10, fontweight="bold", va="top")


def p2_recon(ax, title, sub, path=None, X=None, s=1.6):
    if path is not None:
        S.recon_file(ax, path, title=title, sub=sub, s=s)
    else:
        S.recon_xy(ax, X, None, title=title, sub=sub, s=s)
    ax.title.set_fontsize(FT); ax.texts[-1].set_fontsize(FN); ax.texts[-1].set_linespacing(1.15)


def p2_panel_a(f, ax_at, x0, y0, w=33.2):
    for i, (name, curves, field) in enumerate(RULES_A):
        x = x0 + i * w; col = curves[0][1]
        axc = ax_at(x + 7.5, y0 + 5.5, w - 10.5, 8.5); d = np.linspace(0, 0.75, 300)
        for pf, c, lab in curves:
            axc.plot(d, pf(d), color=c, lw=1.2); axc.fill_between(d, 0, pf(d), color=c, alpha=0.12, lw=0)
        axc.set_xlim(0, 0.75); axc.set_ylim(0, 1.08); axc.set_xticks([0, 0.25, 0.5, 0.75]); axc.set_xticklabels(["0", "", "0.5", ""])
        axc.set_yticks([0, 1]); axc.tick_params(labelsize=FN, length=2, pad=1)
        if i == 0:
            axc.set_ylabel("edge\nprobability", fontsize=FT, labelpad=1, linespacing=1.0)
        axc.set_xlabel("distance d", fontsize=FT, labelpad=0.5); axc.set_title(name, fontsize=FT, pad=2)
        if name == "Soft RGG":
            axc.text(0.17, 0.8, "ℓ = 0.1, β = 1", fontsize=FN, color=C_SOFT, ha="left")
            axc.text(0.17, 0.44, "ℓ = 0.5, β = 0.3", fontsize=FN, color="#6b7bd0", ha="left")
        field_icon(ax_at(x + 6, y0 + 21, w - 9, 22), field or curves[0][0], col, field_color="#c4c4c4" if name == "Hard RGG" else None)


def p2_panel_b(f, ax_at, x0, y0, w=21, step=27.8):
    xs = [x0 + k * step + (step - w) / 2 for k in range(6)]
    t = np.load(ex_path("hard", None, D_TILE, 0.0)); X = t["Xall"].astype(float)
    p2_recon(ax_at(xs[0], y0 + 5, w, w), "Ground truth", "N = 500, D = 0.1" + ("" if A.print3 else "\ntrue edges only"), X=X)   # 6-O: David cut line 2
    for k, (rule, ell, name, col) in enumerate(TILES):
        p = ex_path(rule, ell, D_TILE, 0.0)
        c = cur(rule, ell, 0.0); c = c[np.isclose(c.d, D_TILE)].iloc[0]; cp, kn, _ = seed0("X2", rule, ell, d=D_TILE)
        extra = f"\nmean degree {c.density * 499:.0f}\nno edge shorter than {c.emin:.2f}" if rule == "ring" and not A.print3 else ""   # 6-O: cut
        p2_recon(ax_at(xs[k + 1], y0 + 5, w, w), name, f"CPD {cp:.2f}  KNN {kn:.2f}" + extra, path=p)
        NUM.append(f"b tile {name} (seed 0 shown): D {D_TILE}, CPD {cp:.2f}, KNN {kn:.2f}; medians of 5 seeds CPD {c.cpd:.2f}, KNN {c.knn:.2f}, "
                   f"mean degree {c.density * 499:.1f}, nn15 {c.nn15:.3f}, shortest edge {c.emin:.3f}, longest hop {c.diameter:.0f}")


def p2_panel_c(f, ax_at, x0, y0):
    from matplotlib.colors import LinearSegmentedColormap as LSC, LogNorm
    from matplotlib.cm import ScalarMappable
    # header: name, formula (plain upright text, no superscript stack), and the two cartoons (solid = 1, dashed = 2)
    f.text((x0 + 6) / f.W, 1 - (y0 + 1) / f.H, "Soft RGG\np = β exp[−(d/ℓ)²]\ntrue edges only", fontsize=FT, va="top", linespacing=1.3)
    dd = np.linspace(0, 0.75, 200)
    for k, (xx, title) in enumerate(((x0 + 41, "β: maximum probability"), (x0 + 75, "ℓ: interaction range"))):
        m = ax_at(xx, y0 + 4, 22, 11)
        for ls, (b, e) in zip(("--", "-"), ((0.3, 0.3), (1.0, 0.3)) if k == 0 else ((1.0, 0.1), (1.0, 0.5))):
            m.plot(dd, b * np.exp(-(dd / e) ** 2), color="k", lw=1, ls=ls)
        if k == 0:   # at d = 0.15 from the low-beta curve up to the high-beta curve
            m.annotate("", xy=(0.15, 0.74), xytext=(0.15, 0.38 if A.print3 else 0.27), arrowprops=dict(arrowstyle="->", lw=0.75, color="k", shrinkA=0, shrinkB=0))
            m.text(0.26, 0.66, "$\\beta_1$", fontsize=FT); m.text(0.015, 0.36, "$\\beta_2$", fontsize=FT, va="bottom")
            m.text(0.75, 1.47, "$\\beta_1 > \\beta_2$", fontsize=FT, ha="right", va="top")
        else:        # at p = e^-1: from where the short range crosses (d = 0.1) to where the long one does (d = 0.5)
            ax0, ax1 = (0.18, 0.425) if A.print3 else (0.1, 0.5)     # 6-O: David shortened the arrow, clear of both curves
            m.annotate("", xy=(ax1, np.exp(-1)), xytext=(ax0, np.exp(-1)), arrowprops=dict(arrowstyle="->", lw=0.75, color="k", shrinkA=0, shrinkB=0))
            m.text(0.55, 0.45, "$\\ell_1$", fontsize=FT); m.text(0.12, 0.43, "$\\ell_2$", fontsize=FT, va="bottom")
            m.text(0.75, 1.47, "$\\ell_1 > \\ell_2$", fontsize=FT, ha="right", va="top")
        m.set_xlim(0, 0.75); m.set_ylim(0, 1.5); m.set_xticks([0, 0.5]); m.set_xticklabels(["0", "0.5"]); m.set_yticks([0, 1])
        m.tick_params(labelsize=FN, length=2, pad=1); m.minorticks_off()
        m.set_xlabel("distance d", fontsize=FT, labelpad=0.5); m.set_ylabel("p", fontsize=FT, labelpad=1)
        m.set_title(title, fontsize=FT, pad=2)
    # KNN and CPD against D, one curve per range, continuous colour bar for the range
    for j, (metric, lab) in enumerate((("knn", "KNN"), ("cpd", "CPD"))):
        cx, cw, py, ph = x0 + 9 + j * 46, 28, y0 + 26, 25
        ax = ax_at(cx, py, cw, ph); cmap = plt.get_cmap("Oranges") if j == 0 else plt.get_cmap("Blues")
        for e in ELL_CURVES:
            g = MAP[np.isclose(MAP.ell, e)].sort_values("density"); g = g[(g.density > 0) & (g.lcc >= 0.5) & (g.n >= 3)]
            col = cmap(0.35 + 0.6 * np.log(e / ELL_CURVES[0]) / np.log(ELL_CURVES[-1] / ELL_CURVES[0]))
            ax.plot(g.density, g[metric], "o-", color=col, lw=1, ms=2, mec="k", mew=0.2)
        logd(ax, lab, lo=0.005, ticks=(0.01, 0.03, 0.1, 0.3, 1), xlab="D")
        sub_cm = LSC.from_list("sub", [cmap(v) for v in np.linspace(0.35, 0.95, 256)])
        cb = f.colorbar(ScalarMappable(norm=LogNorm(ELL_CURVES[0], ELL_CURVES[-1]), cmap=sub_cm), cax=ax_at(cx + cw + 1.5, py, 1.8, ph), ticks=ELL_CURVES)
        cb.ax.set_yticklabels([f"{e:g}" for e in ELL_CURVES], fontsize=FN); cb.ax.minorticks_off(); cb.ax.tick_params(length=1.5, pad=1.5)
        cb.outline.set_linewidth(0.5); cb.ax.set_title("ℓ", fontsize=FT, pad=2)
    # examples i-iii at D ~ 0.1
    EXX, ew, es = x0 + 102, 18, 21
    for k, e in enumerate(ELL_EX):
        c = nearest_cell(e); ax = ax_at(EXX + k * es, y0 + 8.5, ew, ew)
        p = ex_path("soft", c.ell, 0.0, 0.0, exp="X1", beta=c.beta); cp, kn, dn = seed0("X1", "soft", c.ell, beta=c.beta)
        p2_recon(ax, f"{'i' * (k + 1)}  ℓ = {c.ell:g}", f"β = {c.beta:.2f}\nCPD {cp:.2f}\nKNN {kn:.2f}", path=p, s=1.2)
        NUM.append(f"c example {'i' * (k + 1)} (seed 0 shown): ell {c.ell}, beta {c.beta}, D {dn:.3f}, CPD {cp:.2f}, KNN {kn:.2f}; "
                   f"medians of 5 seeds: D {c.density:.3f}, CPD {c.cpd:.2f}, KNN {c.knn:.2f}, longest hop {c.diameter:.0f}")
    if not A.print3:      # 6-O: David cut this header
        f.text((EXX + es + ew / 2) / f.W, 1 - (y0 + 1) / f.H, "D ≈ 0.1, true edges only", fontsize=FT, ha="center", va="top")
    # density needed for CPD >= 0.9 against range
    ax = ax_at(EXX + 12, y0 + 41, f.W - 2 - (EXX + 12), 15.5)
    nd = NEED.dropna(subset=["d_needed"]); bstep = np.exp(np.diff(np.log(np.sort(MAP.beta.unique()))).mean())
    ax.errorbar(nd.ell, nd.d_needed, yerr=[nd.d_needed - nd.d_needed / bstep, 0 * nd.d_needed], fmt="o-", color=C_SOFT, ms=2.4, lw=1.0, mec="k", mew=0.25,
                elinewidth=0.75, capsize=1.2, label="soft RGG")
    h = cur("hard", None, 0.0); hn = h[h.cpd >= 0.9].d.min(); hprev = h[h.d < hn].d.max()
    ax.axhspan(hprev, hn, color="k", alpha=0.12, lw=0); ax.axhline(hn, color="k", ls=(0, (3, 1.6)), lw=0.9, label="hard RGG")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("interaction range ℓ", labelpad=1, fontsize=FT)
    ax.set_ylabel("D needed\nfor CPD ≥ 0.9", labelpad=2.5, fontsize=FT, linespacing=1.0)
    ax.set_xticks([0.1, 0.2, 0.5, 1]); ax.set_xticklabels(["0.1", "0.2", "0.5", "1"]); ax.set_xlim(0.06, 1.2); ax.set_ylim(0.007, 1.2)
    ax.set_yticks([0.01, 0.1, 1]); ax.set_yticklabels(["0.01", "0.1", "1"]); ax.minorticks_off()
    ax.legend(loc="upper left", fontsize=FN, handlelength=1.8, borderaxespad=0.2, labelspacing=0.2)
    NUM.append(f"c needed: hard RGG D_needed {hn} (previous grid D {hprev}); beta grid step x{bstep:.2f}; soft: " + "; ".join(f"ell {r.ell:g} -> D {r.d_needed:.3f}" for r in nd.itertuples())
               + "; never: " + ", ".join(f"{r.ell:g}" for r in NEED[NEED.d_needed.isna()].itertuples()))


def p2_panel_d(f, ax_at, x0, y0, w=33, step=39.5, hc=20, hh=15):
    for k, (rule, ell, name, col) in enumerate(D_RULES):
        x = x0 + k * step
        ax = ax_at(x, y0 + 8.5, w, hc)
        g0, g1 = cur(rule, ell, 0.0), cur(rule, ell, FE_RATIO); g1 = g1[g1.d <= D_FE_MAX]
        j = pd.merge(g0[["d", "cpd"]], g1[["d", "cpd"]], on="d", suffixes=("", "_n"))
        ax.fill_between(j.d, j.cpd_n, j.cpd, color=col, alpha=0.18, lw=0)
        S.plot_curve(ax, g0, "cpd", col, band=False, mk="o")
        ax.plot(g1.d, g1.cpd, "-", color=col, lw=1.1); ax.plot(g1.d, g1.cpd, "o", mfc="white", mec=col, ms=2.2, mew=0.6)
        logd(ax, "CPD", ylab=(k == 0), xlab=None); ax.set_xticklabels([]); ax.set_title(name, fontsize=FT, pad=2)
        dmax = {"soft": float(MAP[np.isclose(MAP.ell, ell) & np.isclose(MAP.beta, 1)].density.median()) if rule == "soft" else None, "ring": 0.13}.get(rule)
        if dmax:
            ax.axvline(dmax, color="k", ls=":", lw=0.8, zorder=0)
            ax.text(dmax * 1.12, 0.05, "max D", fontsize=FN, ha="left", va="bottom")
            NUM.append(f"d {name}: max D (beta = 1) {dmax:.3f}")
        ah = ax_at(x, y0 + 8.5 + hc + 1.5, w, hh)
        h0, h1 = hop_curve(rule, ell, 0.0), hop_curve(rule, ell, FE_RATIO); h1 = h1[h1.d <= D_FE_MAX]
        ah.plot(h0.d, h0.hop, "o-", color=col, ms=2.2, lw=1.1, mec="k", mew=0.25)
        ah.plot(h1.d, h1.hop, "-", color=col, lw=1.1); ah.plot(h1.d, h1.hop, "o", mfc="white", mec=col, ms=2.2, mew=0.6)
        ah.set_xscale("log"); ah.set_xlim(0.01, 1.0); ah.set_yscale("log"); ah.set_ylim(1.5, 80)
        ah.set_xticks([0.01, 0.03, 0.1, 0.3, 1]); ah.set_xticklabels(["0.01", "0.03", "0.1", "0.3", "1"])
        ah.set_yticks([2, 5, 10, 20, 50]); ah.set_yticklabels(["2", "5", "10", "20", "50"] if k == 0 else []); ah.minorticks_off()
        ah.set_xlabel("D (true edges)", labelpad=1)
        if dmax:
            ah.axvline(dmax, color="k", ls=":", lw=0.8, zorder=0)
        if k == 0:
            ah.set_ylabel("longest hop\ndistance", labelpad=1, linespacing=1.0)
        pr = PR[PR.rule_id == rid(rule, ell)]
        for dd in (0.03, 0.05, 0.1):
            a0 = j[np.isclose(j.d, dd)]; b0 = h0[np.isclose(h0.d, dd)]; b1 = h1[np.isclose(h1.d, dd)]; q = pr[np.isclose(pr.d, dd)]["drop"]
            if len(a0) and len(b0):
                NUM.append(f"d {name} D {dd}: CPD {a0.cpd.iloc[0]:.2f} -> {a0.cpd_n.iloc[0]:.2f} (median paired gap {q.median():.2f}, IQR {q.quantile(.25):.2f}-{q.quantile(.75):.2f}, n {len(q)}); "
                           f"longest hop {b0.hop.iloc[0]:.0f} -> {b1.hop.iloc[0] if len(b1) else float('nan'):.0f}")
    # key above the columns (the two marker styles)
    xc = x0 + 2 * step - step / 2 + w / 2; yl = y0 + 0.8
    sh = -14.5 if A.print3 else 0       # 6-O: David moved the key 14.5 mm left
    for dx, mk, txt in ((-34 + sh, dict(color="k", mec="k", mew=0.25), "true edges only"), (4 + sh, dict(mfc="white", mec="k", mew=0.6), f"true edges + {int(FE_RATIO * 100)}% false edges")):
        la = ax_at(xc + dx, yl, 5, 3.2); la.axis("off"); la.set_xlim(0, 1); la.set_ylim(0, 1)
        la.plot([0, 1], [0.5, 0.5], "-", color="k", lw=1.1); la.plot([0.5], [0.5], "o", ms=2.2, **mk)
        f.text((xc + dx + 6) / f.W, 1 - (yl + 1.6) / f.H, txt, fontsize=FN, ha="left", va="center")


def badge(ax, x, y, s, tr):
    """White disc with a black ring and the numeral inside (6.5 pt so 'iii' fits in the 3.5 mm disc)."""
    ax.plot([x], [y], "o", ms=10, mfc="w", mec="k", mew=0.8, transform=tr, clip_on=False, zorder=5)
    ax.text(x, y, s, transform=tr, fontsize=6.5, ha="center", va="center_baseline", color="k", zorder=6, clip_on=False)


def build_s7_min(letters="ABC", H=52, contours=True, link=False):
    """Supplementary soft-RGG maps, 27 Nov (David: no grey box, text to a minimum). Print standard v2: 170 mm, Arial,
    letters 10 pt, labels 8 pt, ticks/notes 7 pt, black, no italics. A KNN map, B CPD map (lines of equal edge density),
    C the three marked graphs at D ~ 0.1. `letters` lets the merged version continue another figure's lettering."""
    f, ax_at = S.fig(170, H)
    letter = (lambda f_, x_, y_, t_: f_.text(x_ / f_.W, 1 - y_ / f_.H, t_, fontsize=10, fontweight="bold", va="top")) if letters.islower() else p2_letter
    ells, betas = np.sort(MAP.ell.unique()), np.sort(MAP.beta.unique())
    grid = lambda col: MAP.pivot(index="beta", columns="ell", values=col).reindex(index=betas, columns=ells).values
    Z_d = grid("density")
    le, lb = np.log10(ells), np.log10(betas); db = np.diff(lb).mean()
    edges = np.r_[le[0] - (le[1] - le[0]) / 2, (le[1:] + le[:-1]) / 2, le[-1] + (le[-1] - le[-2]) / 2]
    y0, w = 6, 32
    for j, (col, cm, lab, lc) in enumerate((("knn", "afmhot", "KNN", "w"), ("cpd", "Blues_r", "CPD", "k"))):
        x = 14 + j * 52
        letter(f, x - 13, 1, letters[j])
        ax = ax_at(x, y0, w, w)
        im = ax.pcolormesh(edges, np.r_[lb - db / 2, lb[-1] + db / 2], np.ma.masked_invalid(grid(col)), cmap=cm, vmin=0, vmax=1, shading="flat")
        if contours:   # lines of equal edge density (David 27 Nov, S2-O: drop them in the merged S2)
            cs = ax.contour(le, lb, Z_d, levels=[0.03, 0.1, 0.3], colors=lc, linewidths=0.75, linestyles=[":", "-", "--"])
            ax.clabel(cs, fmt={0.03: "0.03", 0.1: "0.1", 0.3: "0.3"}, fontsize=7, inline=True, inline_spacing=3, colors=lc)
        tk = [0.05, 0.1, 0.2, 0.5, 1]; ax.set_xticks(np.log10(tk)); ax.set_xticklabels([str(t) for t in tk])
        tk = [0.003, 0.01, 0.03, 0.1, 0.3, 1]; ax.set_yticks(np.log10(tk)); ax.set_yticklabels([str(t) for t in tk] if j == 0 else [])
        ax.tick_params(which="minor", length=0, labelsize=7); ax.set_xlabel("interaction range ℓ", labelpad=1, fontsize=8)
        if j == 0:
            ax.set_ylabel("interaction probability β", labelpad=1, fontsize=8)
        ax.set_title(lab, fontsize=8, pad=5 if link else 2)
        cb = f.colorbar(im, cax=ax_at(x + w + 0.8, y0, 1.6, w)); cb.ax.tick_params(labelsize=7, length=1.5)
        for k, e in enumerate(ELL_EX):
            c = nearest_cell(e)
            if link:   # David 27 Nov (S2-P): i-iii as the same badge here and above the graphs of the last panel
                badge(ax, np.log10(c.ell), np.log10(c.beta), "i" * (k + 1), ax.transData)
                continue
            ax.plot(np.log10(c.ell), np.log10(c.beta), "o", ms=4.5, mfc="none", mec=lc, mew=0.8)
            ax.annotate("i" * (k + 1), (np.log10(c.ell), np.log10(c.beta)), xytext=(-3, -3), textcoords="offset points",
                        fontsize=7, ha="right", va="top", color=lc)
    letter(f, 108, 1, letters[2])
    for k, e in enumerate(ELL_EX):
        c = nearest_cell(e); ax = ax_at(111 + k * 19.5, y0 + 4, 18, 18)
        p = ex_path("soft", c.ell, 0.0, 0.0, exp="X1", beta=c.beta); cp, kn, dn = seed0("X1", "soft", c.ell, beta=c.beta)
        S.recon_file(ax, p, title=None if link else f"{'i' * (k + 1)}   ℓ = {c.ell:g}", sub=f"CPD {cp:.2f}\nKNN {kn:.2f}", s=1.2)
        ax.texts[-1].set_fontsize(7); ax.texts[-1].set_linespacing(1.15)
        if link:   # the same badge as on the maps, then the range
            badge(ax, 0.22, 1.13, "i" * (k + 1), ax.transAxes)
            ax.text(0.38, 1.13, f"ℓ = {c.ell:g}", transform=ax.transAxes, fontsize=8, va="center", ha="left")
        else:
            ax.title.set_fontsize(8)
        NUM.append(f"S-min example {'i' * (k + 1)}: ell {c.ell}, beta {c.beta}, D {dn:.3f}, CPD {cp:.2f}, KNN {kn:.2f}")
    return f


def build_print2():
    f, ax_at = S.fig(P2["W"], P2["H"])
    p2_letter(f, 1, P2["ya"], "a"); p2_panel_a(f, ax_at, 3, P2["ya"])
    p2_letter(f, 1, P2["yb"], "b"); p2_panel_b(f, ax_at, 2, P2["yb"])
    p2_letter(f, 1, P2["yc"], "c"); p2_panel_c(f, ax_at, 3, P2["yc"])
    p2_letter(f, 1, P2["yd"], "d"); p2_panel_d(f, ax_at, 15, P2["yd"])
    return f


if __name__ == "__main__":
    if A.variant in ("s7min", "s7min_efg"):   # 27 Nov supplement: minimal-text soft maps (needs --print2 fonts)
        st = "figS_soft_maps_min" if A.variant == "s7min" else "figS_soft_maps_min_efg"
        S.save(build_s7_min("ABC" if A.variant == "s7min" else "efg"), OUT, st)
        (OUT / f"{st}_numbers.txt").write_text("\n".join(NUM) + "\n"); print("\n".join(NUM)); sys.exit()
    if A.print2:
        v = "c3" if A.variant == "main" else A.variant
        st = f"fig6_rules_{v}_print3" if A.print3 else f"fig6_rules_{v}_print2"
        f = build_print2(); S.save(f, OUT, st)
        (OUT / f"{st}_numbers.txt").write_text("\n".join(NUM) + "\n")
        for name, df in (("fig6r_map", MAP), ("fig6r_curves", CUR), ("fig6r_paired", PR), ("fig6r_needed", NEED)):
            df.to_csv(SD / f"{name}.csv", index=False)
        print("\n".join(NUM)); sys.exit()
    if A.print_:
        v = "c3" if A.variant == "main" else A.variant
        f = build_print(v); S.save(f, OUT, f"fig6_rules_{v}_print")
        (OUT / f"fig6_rules_{v}_print_numbers.txt").write_text("\n".join(NUM) + "\n")
        for name, df in (("fig6r_map", MAP), ("fig6r_curves", CUR), ("fig6r_paired", PR), ("fig6r_needed", NEED)):
            df.to_csv(SD / f"{name}.csv", index=False)
        print("\n".join(NUM)); sys.exit()
    if A.variant == "s7":
        S.save(build_s7(), OUT if PAPER_OUT else ROOT / "runs/2026-11-17_supplement", "figS7_soft_maps"); print("\n".join(NUM)); sys.exit()
    f = build(A.variant); S.save(f, OUT, (f"fig6_rules_{A.variant}" if A.variant != "main" else "fig6_rules") + ("_plain" if A.plain else ""))
    if A.variant == "main":
        (OUT / "fig6_rules_numbers.txt").write_text("\n".join(NUM) + "\n")
        for name, df in (("fig6r_map", MAP), ("fig6r_curves", CUR), ("fig6r_paired", PR), ("fig6r_needed", NEED)):
            df.to_csv(SD / f"{name}.csv", index=False)
    print("\n".join(NUM))
