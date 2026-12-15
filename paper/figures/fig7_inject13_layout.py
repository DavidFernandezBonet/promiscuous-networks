# 7-U (inject13, 26 Nov): 7-T with log minor ticks (2-9 per decade, unlabelled) on panel I's y-axis (David).
# 7-T (inject12, 26 Nov): 7-S with the "t = n" headers in panel F in regular weight, not bold (David).
# 7-S (inject11, 26 Nov): 7-R + David's Inkscape edit (G -> I connector starts at x = 47.2 mm, under the middle of G, not at its right end; 7-R rasters at 600 dpi).
# 7-R (inject10): 7-Q (inject9) with standard v2 (letters 10, labels 8, ticks 7 pt; no grey; no italics). 7-Q: 7-P (inject8) rebuilt for print at 170 mm wide, <= 200 mm tall, Arial, knowledge/figure_standard.md.
# Same data and choices as 7-P; layout in mm from the top-left corner; panel letters A-J as printed.
from matplotlib.transforms import offset_copy
from matplotlib.patches import FancyArrowPatch

matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial", "mathtext.bf": "Arial:bold",
    "font.size": 7, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "lines.linewidth": 1.0, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 2.0,
    "ytick.major.size": 2.0, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2, "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5, "axes.labelpad": 1.5, "axes.titlepad": 2.0, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3,
})
L9 = dict(
    FH=199.5,
    A=(12, 4.5, 46, 44), lA=(0.5, 0.5), A_leg=(3, 57.5),
    B=(77, 4.5, 34, 20), lB=(66, 0.5), C=(130, 4.5, 34, 20), lC=(119, 0.5),
    D=(77, 38, 47, 22), lD=(66, 35), D_ylab=-0.22, D_leg=(138, 49),
    E={1: (12, 75.5, 31, 17), 3: (51, 75.5, 31, 17), 2: (12, 100.5, 31, 17), 4: (51, 100.5, 31, 17)}, lE=(0.5, 70), E_head=1.75,
    F=(98, 73, 18, 20.5, 20.5, 23.5), F_xlab=121, F_ylab=90.5, F_cb=(159, 77, 2, 36), lF=(86, 70),
    G=(14, 133.5, 67, 20), lG=(0.5, 128), H=(100, 131, 67, 22.5), lH=(86, 128), H_note=0.16,
    I=(14, 171, 59, 17), lI=(0.5, 166),
    J={1: (91, 174, 25, 24), 8: (127.5, 174, 25, 24)}, J_cb=(157, 176, 2, 20), J_lw=0.4, lJ=(86, 166),
    connectors="""
gx = 47.2   # David, 26 Nov (Inkscape, measured in external/revised_figures_by_david_26nov2026/fig7.pdf); 7-R: 81.0
ix = data_mm(axI, 1, 1)[0]
poly([gx, gx, ix], [162.5, 164.5, 164.5]); arrow((ix, 164.5), (ix, 170.0))
x1, x8 = data_mm(axH, 1, 0.37)[0], data_mm(axH, 8, 0.37)[0]
j1 = sum(jax[1].get_position().intervalx) / 2 * FW; j8 = sum(jax[8].get_position().intervalx) / 2 * FW
arrow((x1, 163.0), (x1, 169.5))
poly([x8, x8, j8], [159.5, 165, 165]); arrow((j8, 165), (j8, 169.5))
""",
)
FW, FH = 170.0, L9["FH"]
fig = plt.figure(figsize=(FW / 25.4, FH / 25.4))
SRC.mkdir(parents=True, exist_ok=True)
MM = 72 / 25.4   # points per mm


def axmm(x, y, w, h, **kw):
    """Axes at x, y (top) in mm from the top-left corner, size w x h mm."""
    return fig.add_axes([x / FW, 1 - (y + h) / FH, w / FW, h / FH], **kw)


def fx(x):
    return x / FW


def fy(y):
    return 1 - y / FH


def letter9(x, y, s):
    fig.text(fx(x), fy(y), s, fontsize=10, fontweight="bold", va="top", ha="left")


def save9(df, panel):
    df.to_csv(SRC / f"fig7_{panel}.csv", index=False)


_MF = plt.figure(dpi=1200)   # text widths measured at 1200 dpi (Agg hinting at 100 dpi is off by up to 10%)
_R = _MF.canvas.get_renderer()


def chain(ax, x, y, parts, transform, ha="left", va="baseline", **kw):
    """Draw text pieces side by side: parts = [(text, size, dy_points)], dy for sub/superscripts (no mathtext,
    so a 5 pt subscript stays 5 pt)."""
    ws = []
    for t, z, _ in parts:
        m = _MF.text(0, 0, t, fontsize=z, **{k: v for k, v in kw.items() if k in ("fontweight",)})
        ws.append(m.get_window_extent(_R).width * 72 / _MF.dpi); m.remove()
    x0 = {"left": 0, "right": -sum(ws), "center": -sum(ws) / 2}[ha]
    for (t, z, dy), w in zip(parts, ws):
        ax.text(x, y, t, fontsize=z, va=va, ha="left", transform=offset_copy(transform, fig, x=x0, y=dy, units="points"), **kw)
        x0 += w


def arrow(p0, p1):
    fig.add_artist(FancyArrowPatch((fx(p0[0]), fy(p0[1])), (fx(p1[0]), fy(p1[1])), transform=fig.transFigure,
                                   arrowstyle="-|>", lw=1.0, color="k", mutation_scale=7, shrinkA=0, shrinkB=0))


def poly(xs, ys):
    fig.add_artist(Line2D([fx(x) for x in xs], [fy(y) for y in ys], lw=1.0, color="k", transform=fig.transFigure,
                          solid_capstyle="butt", solid_joinstyle="miter"))


TL = "Bead-sharing threshold"
ts10 = np.arange(1, 11)

# =========================== A: ground truth ===========================
P = pd.read_csv(POS)
P["grp"] = np.where(P.label.str.startswith("Neuron"), "Neuron", P.label)
ax = axmm(*L9["A"])
cmap = color_map_for(P.grp)
recs = []
for ct in sorted(P.grp.unique()):
    sub = P[P.grp == ct]
    pts = sub[["x", "y"]].to_numpy(float)
    if ct == "Neuron":
        ax.scatter(pts[:, 0], pts[:, 1], s=1.0, c=neuron_density_colors(pts), edgecolors="none", rasterized=True)
    else:
        ax.scatter(pts[:, 0], pts[:, 1], s=1.0, color=cmap[ct], alpha=0.76, edgecolors="none", rasterized=True)
    recs.append(sub.assign(group=ct)[["node_id", "x", "y", "label", "group"]])
save9(pd.concat(recs), "A")
ax.set_aspect("equal", adjustable="datalim")
ax.set(xlim=(-1250, 1800))
ax.set_xticks([-1000, 0, 1000]); ax.set_yticks([-4000, -3000, -2000])
ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)", labelpad=0.5)
handles = [tuple(Line2D([], [], marker="s", ls="None", ms=2.6, mfc=NEURON_CMAP(l), mec="none") for l in np.linspace(.12, .95, 6))]
labels = ["Neuron types"]
for ct in sorted(P.grp.unique()):
    if ct != "Neuron":
        handles.append(Line2D([], [], marker="o", ls="None", ms=3, mfc=cmap[ct], mec="none", alpha=.9)); labels.append(ct)
fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)}, frameon=False, ncol=2,
           loc="upper left", borderaxespad=0.0, handletextpad=0.4, labelspacing=0.2, handlelength=2.2, columnspacing=1.0,
           bbox_to_anchor=(fx(L9["A_leg"][0]), fy(L9["A_leg"][1])))
letter9(*L9["lA"], "A")

# =========================== B: pi_true / pi_false ===========================
ax = axmm(*L9["B"])
ax.plot(ts10, stats.pi_true, "o-", color=C_TRUE, ms=2.5, lw=1.0)
ax.plot(ts10, stats.pi_false, "s--", color=C_FALSE, ms=2.5, lw=1.0)
ax.fill_between(ts10, stats.pi_true, alpha=0.12, color=C_TRUE, lw=0)
ax.fill_between(ts10, stats.pi_false, alpha=0.12, color=C_FALSE, lw=0)
ax.axhline(0.5, color="k", lw=0.5, ls=":")
ax.set(ylim=(-0.04, 1.05), xticks=ts10, yticks=[0, 0.5, 1], ylabel="Edge fraction", xlabel=TL)
chain(ax, 7.5, 0.80, [("π", 7, 0), ("true", 5.5, -1.8)], ax.transData, ha="center", color=C_TRUE)
chain(ax, 7.5, 0.10, [("π", 7, 0), ("false", 5.5, -1.8)], ax.transData, ha="center", color=C_FALSE)
save9(pd.DataFrame(dict(threshold=ts10, pi_true=stats.pi_true.values, pi_false=stats.pi_false.values,
                        sigma_um=stats.sigma_rayleigh.values, source="runs/2026-10-12_e4_mixture_refit/mixture_stats_mouse.csv")), "B")
letter9(*L9["lB"], "B")

# =========================== C: edge length vs random ===========================
ax = axmm(*L9["C"])
om, osd = leg.gt_edge_length_mean.values, leg.gt_edge_length_std.values
rm, rsd = leg.random_mean_edge_length.values, leg.random_std_edge_length.values
ax.plot(ts10, om, "D--", color=C_TRUE, ms=2.3, lw=1.0, label="Observed edges")
ax.fill_between(ts10, np.maximum(om - osd, 0), om + osd, alpha=0.10, color=C_TRUE, lw=0)
ax.plot(ts10, rm, "s:", color=C_FALSE, ms=2.3, lw=1.0, label="Random pairs")
ax.fill_between(ts10, np.maximum(rm - rsd, 0), rm + rsd, alpha=0.08, color=C_FALSE, lw=0)
ax.set(xticks=ts10, ylim=(0, 1900), yticks=[0, 500, 1000, 1500], ylabel="Edge length (µm)", xlabel=TL)
ax.text(7.5, 330, "Observed edges", color=C_TRUE, ha="center", va="bottom", fontsize=7)   # direct labels (7-Q: legend)
ax.text(7.5, 1290, "Random pairs", color=C_FALSE, ha="center", va="bottom", fontsize=7)
save9(pd.DataFrame(dict(threshold=ts10, observed_mean_um=om, observed_sd_um=osd, random_mean_um=rm, random_sd_um=rsd,
                        source="legacy summary_all_datasets.csv (mouse rows); band = mean ± SD clipped at 0")), "C")
letter9(*L9["lC"], "C")

# =========================== D: densities + LCC fraction + whole CPD ===========================
ax = axmm(*L9["D"])
lccf = leg.n_nodes_cc.values / N_CELLS
ax.semilogy(ts10, stats.true_edge_density, "o-", color=C_TRUE, ms=2.5)
ax.semilogy(ts10, stats.false_edge_density, "s--", color=C_FALSE, ms=2.5)
ax.semilogy(ts10, stats.total_edge_density, "^:", color="k", ms=2.4, lw=0.8, mfc="white", mew=0.6)
ax.set(xticks=ts10, xlabel=TL)
ax.set_ylabel("Edge density"); ax.yaxis.set_label_coords(L9["D_ylab"], 0.5)
ylo, yhi = ax.get_ylim()
ex = [e for e in range(-8, 1) if ylo <= 10.0 ** e <= yhi]
ax.yaxis.set_major_locator(mticker.FixedLocator([10.0 ** e for e in ex]))
ax.yaxis.set_major_formatter(mticker.NullFormatter())
for e in ex:   # 10^e drawn as "10" (6 pt) + exponent (5 pt): mathtext would print the exponent at 4.2 pt
    chain(ax, -0.02, 10.0 ** e, [("10", 7, -2.5), (f"−{-e}" if e < 0 else f"{e}", 5.5, 1.1)], ax.get_yaxis_transform(), ha="right")
ax2 = ax.twinx()
ax2.spines["right"].set_visible(True); ax2.spines["right"].set_edgecolor("k")
ax2.plot(ts10, lccf, "D-.", color=C_LCC, ms=2.5)
ax2.set_ylim(-0.04, 1.08); ax2.set_yticks([0, 0.5, 1])
cpd_t = [t for t in ts10 if t in cen.index]
cpd_v = [float((cen.loc[t, "n_lcc"] / cen.loc[t, "n"] >= .5) * (cen.loc[t].get("lcc_cpd_smacof_ci") or 0)) for t in cpd_t]
ax2.plot(cpd_t, cpd_v, "o-", color="k", ms=2.5, lw=1.2)
ax2.set_ylabel("LCC fraction\nand CPD", color="k", linespacing=1.0)
ax2.tick_params(axis="y", labelcolor="k")
hs = [Line2D([0], [0], color=C_TRUE, marker="o", ms=2.5), Line2D([0], [0], color=C_FALSE, marker="s", ls="--", ms=2.5),
      Line2D([0], [0], color="k", marker="^", ls=":", ms=2.4, lw=.8, mfc="white", mew=0.6), Line2D([0], [0], color=C_LCC, marker="D", ls="-.", ms=2.5),
      Line2D([0], [0], color="k", marker="o", ms=2.5, lw=1.2)]
fig.legend(hs, ["True density", "False density", "Total density", "LCC fraction", "CPD (whole sample)"],
           frameon=False, loc="center left", bbox_to_anchor=(fx(L9["D_leg"][0]), fy(L9["D_leg"][1])), handlelength=2.0,
           borderaxespad=0)
save9(pd.DataFrame(dict(threshold=ts10, true_density=stats.true_edge_density.values,
                        false_density=stats.false_edge_density.values, total_density=stats.total_edge_density.values,
                        n_lcc=leg.n_nodes_cc.values, lcc_fraction_of_4622=lccf)).assign(
    whole_cpd=lambda x: [float((cen.loc[t, "n_lcc"] / cen.loc[t, "n"] >= .5) * (cen.loc[t].get("lcc_cpd_smacof_ci") or 0))
                         if t in cen.index else np.nan for t in x.threshold]), "D")
letter9(*L9["lD"], "D")

# =========================== E: mixture fits t = 1-4 (top row 1, 3; bottom row 2, 4 as 7-P) ===========================
erows = []
for t, (x, y, w, h) in L9["E"].items():
    hh = rebin(pd.read_csv(DATA / f"mixture_hist_t{t}.csv"), 10)
    if t == 1:
        cum = np.cumsum(hh.false_fit) / hh.false_fit.sum()
        d_max = float(hh.hi.values[np.searchsorted(cum, 0.98)])
    hh = hh[hh.lo < d_max]
    ax = axmm(x, y, w, h)
    bw = float((hh.hi - hh.lo).iloc[0])
    ax.bar(hh.mid, hh.n_obs, width=bw * 0.9, color=C_OBS, alpha=0.55, zorder=1, rasterized=True)
    ax.fill_between(hh.mid, hh.false_fit, alpha=0.15, color=C_FALSE, zorder=2, lw=0)
    ax.plot(hh.mid, hh.false_fit, color=C_FALSE, lw=0.9, zorder=3, label="False (all pairs)")
    ax.fill_between(hh.mid, hh.true_fit, alpha=0.15, color=C_TRUE, zorder=2, lw=0)
    ax.plot(hh.mid, hh.true_fit, color=C_TRUE, lw=0.9, zorder=3, label="True (Rayleigh)")
    ax.plot(hh.mid, hh.true_fit + hh.false_fit, color="k", lw=0.8, ls="--", zorder=4, label="Mixture")
    ax.set(xlim=(0, d_max), ylim=(0, max(hh.n_obs.max(), (hh.true_fit + hh.false_fit).max()) * L9["E_head"]))
    ax.set_xticks([0, 1000, 2000])
    ax.set_title(f"Bead threshold ≥ {t}", pad=1.5)
    ax.yaxis.set_major_formatter(kfmt)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(3))
    if t in (2, 4):
        ax.set_xlabel("Edge length (µm)")
    if t in (1, 2):
        ax.set_ylabel("Edge count")
    r = stats.loc[t]
    chain(ax, 0.98, 0.93, [("π", 7, 0), ("t", 5.5, -1.8), (f" = {r.pi_true:.2f}   σ = {r.sigma_rayleigh:.0f} µm", 7, 0)],
          ax.transAxes, ha="right", va="top")
    ax.text(0.98, 0.93, f"n = {int(r.n_edges):,}", transform=offset_copy(ax.transAxes, fig, y=-9, units="points"),
            ha="right", va="top", fontsize=7)
    if t == 3:
        ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.03, 0.03), handlelength=1.4, labelspacing=0.15, borderaxespad=0)
    erows.append(hh.assign(threshold=t)[["threshold", "lo", "hi", "n_obs", "true_fit", "false_fit"]])
save9(pd.concat(erows).rename(columns={"lo": "bin_lo_um", "hi": "bin_hi_um", "true_fit": "true_expected",
                                       "false_fit": "false_expected"}), "E")
letter9(*L9["lE"], "E")

# =========================== F: predicted vs measured CPD, injected mouse, t = 1-6 ===========================
pv = pd.concat([pd.read_csv(ROOT / "runs/2026-11-25_vp_calibration/vp_predictions.csv").query("kind == 'legacy'"),
                pd.read_csv(ROOT / "runs/2026-11-25_vp_calibration/inject_more_t.csv")], ignore_index=True)
assert sorted(pv.t.unique()) == [1, 2, 3, 4, 5, 6] and len(pv) == 66
norm_m = Normalize(vmin=0, vmax=np.log10(601))
cm_m = plt.cm.viridis_r
X0, Y0, W_, H_, DX, DY = L9["F"]
fax = []
for i, t in enumerate(range(1, 7)):
    r, c = divmod(i, 3)
    ax = axmm(X0 + c * DX, Y0 + r * DY, W_, H_)
    fax.append(ax)
    g = pv[pv.t == t].sort_values("m")
    ax.plot([0, 1], [0, 1], color="k", lw=0.75, ls=(0, (3, 2)), zorder=1)
    ax.plot(g.cpd_whole, g.p_vp_C_twin, "-", color="k", lw=0.75, zorder=2)
    ax.scatter(g.cpd_whole, g.p_vp_C_twin, c=cm_m(norm_m(np.log10(1 + g.m))), s=9, edgecolor="k", lw=0.3, zorder=3)
    e = float(np.abs(g.p_vp_C_twin - g.cpd_whole).mean())
    ax.set(xlim=(-0.03, 1.0), ylim=(-0.03, 1.0), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.text(0.05, 0.97, f"t = {t}", transform=ax.transAxes, fontsize=8, va="top")
    ax.text(0.05, 0.80, f"error {e:.2f}", transform=ax.transAxes, fontsize=7, va="top", color="k")
    if r == 0:
        ax.set_xticklabels([])
    if c:
        ax.set_yticklabels([])
fig.text(fx(X0 + 1.5 * DX - (DX - W_) / 2), fy(L9["F_xlab"]), "Measured CPD", fontsize=8, ha="center", va="top")
fig.text(fx(L9["F_ylab"]), fy(Y0 + DY - (DY - H_) / 2), "Predicted CPD", fontsize=8, ha="center", va="center", rotation=90)
cax = axmm(*L9["F_cb"])
cb = fig.colorbar(ScalarMappable(norm=norm_m, cmap=cm_m), cax=cax, ticks=np.log10(1 + np.array([0, 10, 100, 600])))
cb.ax.set_yticklabels(["0", "10", "100", "600"]); cb.ax.tick_params(labelsize=7, width=0.5, length=2, pad=1.5)
cb.set_label("Added edges per cell", fontsize=7, labelpad=1.5); cb.outline.set_linewidth(0.5)
save9(pv[["t", "m", "k", "lcc_frac", "cpd_whole", "vp", "p_vp_C_twin"]].rename(columns={
    "m": "added_edges_per_cell", "k": "mean_degree", "cpd_whole": "measured_whole_cpd", "vp": "viewpoint_r2",
    "p_vp_C_twin": "predicted_cpd_viewpoint_calibrated_on_simulated_copies"}).assign(
    injection="added edges between the closest cells (shortest pairs, legacy R3b scheme)",
    calibration="isotonic, simulated injection twins (runs/2026-11-25_vp_calibration, C_twin)",
    pre_registered=lambda x: x.t.isin([1, 3, 5])), "F")
letter9(*L9["lF"], "F")

# =========================== G: t = 1 edge-length histogram with injected links ===========================
hh = rebin(pd.read_csv(DATA / "h_t1_hist.csv").assign(true=lambda x: x.n_obs * x.p_true, false=lambda x: x.n_obs * (1 - x.p_true)), 20)
hh = hh[hh.lo < 3200]
b1 = best.loc[1]
n_tot = b1.n_edges
ax = axmm(*L9["G"])
axG = ax
bw = float((hh.hi - hh.lo).iloc[0])
ax.bar(hh.mid, hh["true"], width=bw, color=C_TRUE, alpha=0.85, label=f"True — {hh['true'].sum() / n_tot * 100:.1f}%", zorder=3)
ax.bar(hh.mid, hh["false"], width=bw, bottom=hh["true"], color=C_FALSE, alpha=0.85, label=f"False — {hh['false'].sum() / n_tot * 100:.1f}%", zorder=3)
ax.bar(hh.mid, hh.n_added, width=bw, bottom=hh["true"] + hh["false"], color=C_ADDED, alpha=0.85,
       label=f"Injected — {hh.n_added.sum() / n_tot * 100:.1f}%", zorder=3)
ax.set(xlim=(0, 3200), xlabel="Edge length (µm)", ylabel="Edge count")
ax.yaxis.set_major_formatter(kfmt)
ax.yaxis.set_major_locator(mticker.MultipleLocator(100000))
ax.set_title("Bead threshold ≥ 1", pad=1.5)
ax.legend(frameon=False, loc="upper right", handlelength=1.4)
save9(hh[["lo", "hi", "true", "false", "n_added"]].rename(columns={"lo": "bin_lo_um", "hi": "bin_hi_um", "true": "true_posterior_weighted",
                                                                    "false": "false_posterior_weighted", "n_added": "injected"}).assign(
    n_injected_total=int(b1.n_added_edges), n_original=int(b1.n_base), sweep_row_knn=b1.KNN, sweep_row_cpd=b1.CPD), "G")
letter9(*L9["lG"], "G")

# =========================== H: best CPD / KNN per threshold ===========================
ax = axmm(*L9["H"])
axH = ax
t8b = best.index.values
ax.plot(t8b, best.KNN, "o-", color=C_KNN, ms=3.2, lw=1.2, label="KNN", zorder=3)
ax.plot(t8b, best.CPD, "s--", color=C_CPD, ms=3.2, lw=1.2, label="CPD", zorder=3)
for x, k, c in zip(t8b, best.KNN, best.CPD):
    ax.text(x + {1: 0.33, 2: 0.12}.get(x, 0), k - 0.04, f"{k:.2f}", ha="left" if x == 1 else "center", va="top", fontsize=7, color=C_KNN)
    ax.text(x, c + 0.025, f"{(np.floor(c * 100) / 100 if c >= 0.995 else c):.2f}", ha="center", va="bottom", fontsize=7, color=C_CPD)
for x in (1, 8):
    ax.add_patch(FancyBboxPatch((x - 0.3, 0.37), 0.6, 0.77, boxstyle="round,pad=0,rounding_size=0.25",
                                fill=False, ec=C_CPD, lw=0.6, ls=":", zorder=1, clip_on=False))
ax.set(xticks=t8b, yticks=np.arange(0.4, 1.01, 0.2), ylim=(0.35, 1.14), xlim=(0.5, 8.5), xlabel=TL, ylabel="Accuracy")
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.9, -0.03), handlelength=2.0, ncol=2, columnspacing=1.0)
ax.text(0.86, L9["H_note"], "best of the injection sweep\n(max KNN)", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="k", linespacing=1.1)
save9(best.reset_index()[["threshold", "KNN", "CPD", "n_base", "n_added_edges", "n_edges", "target_edge_density"]].assign(
    selection="max KNN over the 100 raw sweep rows"), "H")
letter9(*L9["lH"], "H")

# =========================== I: links per cell, original vs injected ===========================
ax = axmm(*L9["I"])
axI = ax
lpc_base, lpc_add = 2 * best.n_base / N_CELLS, 2 * best.n_added_edges / N_CELLS
w = 0.36
ax.bar(t8b - w / 2, lpc_base, width=w, color=C_BASE, label="Original links", zorder=3)
ax.bar(t8b + w / 2, lpc_add, width=w, color=C_ADDED, label="Injected links", zorder=3)
ax.set_yscale("log")
ax.set(xticks=t8b, xlim=(0.4, 8.6), xlabel=TL, ylabel="Links per cell")
ax.set_ylim(0.5, 30000)
ax.yaxis.set_major_locator(mticker.FixedLocator([1, 10, 100, 1000, 10000]))
ax.yaxis.set_major_formatter(mticker.FixedFormatter(["1", "10", "100", "1k", "10k"]))
ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=20))
ax.yaxis.set_minor_formatter(mticker.NullFormatter())
ax.tick_params(axis="y", which="minor", length=1.8, width=0.5, left=True)
ax.add_patch(Rectangle((0.52, 0.53), 0.96, 5000, fill=False, ec="k", lw=0.6, ls=":", zorder=1))
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.2, 1.04), ncol=2, columnspacing=1.0, handlelength=1.2)
save9(pd.DataFrame(dict(threshold=t8b, original_links=best.n_base.values, injected_links=best.n_added_edges.values,
                        original_links_per_cell=lpc_base.values, injected_links_per_cell=lpc_add.values,
                        definition="links per cell = 2 x links / 4622")), "I")
letter9(*L9["lI"], "I")

# =========================== J: displacement plots t = 1 and 8 ===========================
krows = []
K_VMAX = 150.0
norm = Normalize(vmin=0.0, vmax=K_VMAX)
jax = {}
for t, box in L9["J"].items():
    A = pd.read_csv(DATA / f"alignment_t{t}.csv")
    gt = A[["x", "y"]].to_numpy(float)
    al = procrustes_align(gt, A[["x_recon", "y_recon"]].to_numpy(float))
    disp = np.linalg.norm(gt - al, axis=1)
    ax = axmm(*box)
    jax[t] = ax
    ax.add_collection(LineCollection(np.stack([gt, al], 1), colors=plt.cm.magma(norm(disp)), linewidths=L9["J_lw"], rasterized=True))
    ax.autoscale(); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"Bead threshold ≥ {t}", pad=1.0)
    krows.append(pd.DataFrame(dict(threshold=t, node_ID=A.node_ID, x=gt[:, 0], y=gt[:, 1], x_aligned=al[:, 0], y_aligned=al[:, 1],
                                   displacement_um=disp, sweep_n_edges=int(best.loc[t, "n_edges"]))))
cax = axmm(*L9["J_cb"])
cb = fig.colorbar(ScalarMappable(norm=norm, cmap="magma"), cax=cax, extend="neither", ticks=[0, 50, 100, 150])
cb.set_label("Displacement (µm)", fontsize=7, labelpad=1.5); cb.ax.tick_params(labelsize=7, width=0.5, length=2, pad=1.5)
cb.outline.set_linewidth(0.5)
save9(pd.concat(krows), "J")
letter9(*L9["lJ"], "J")

# ---- connectors (G -> I at t = 1; H ovals at t = 1 and 8 -> J) ----
def data_mm(ax, x, y):
    X, Y = fig.transFigure.inverted().transform(ax.transData.transform((x, y)))
    return X * FW, (1 - Y) * FH


exec(L9["connectors"])

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / f"{STEM}.png", dpi=300)
fig.savefig(OUT / f"{STEM}.pdf", dpi=600)   # rasterised layers (A map, E bars, J maps) at 600 dpi
numbers = [
    "best rows:\n " + best[["n_base", "n_added_edges", "KNN", "CPD"]].round(4).to_string(),
    f"LCC fraction (of 4622): {np.round(lccf, 3)}",
    f"J: shared displacement colour scale 0-{K_VMAX:.0f} um",
    "F (viewpoint x C_twin, shortest pairs): " + "; ".join(f"t={t}: MAE {float((g.p_vp_C_twin - g.cpd_whole).abs().mean()):.3f}" for t, g in pv.groupby("t")),
    f"page {FW:.0f} x {FH:.0f} mm",
]
print("\n".join(numbers))
(OUT / f"{STEM}_numbers.txt").write_text("\n".join(numbers) + "\n")
