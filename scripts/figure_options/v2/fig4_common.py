"""Fig 4 v2 data (shared by fig4_A.py, fig4_E.py, fig4_C.py).
Inputs:
  runs/2026-10-13_e5_rigour/results.jsonl  every row with cpd_smacof_ci (10,117 graphs, all panels and N):
      vp_r2 (viewpoint score CPD_vp), sc2 (SC2, all positive eigenvalues of B), cpd_smacof_ci, knn_smacof_ci
  scripts/paper_figures/e5graph.regen       regenerates the two example graphs (phase, disk, N = 500, seed 0)
      and reconstructs them with CMDS-initialised SMACOF; CPD checked against the e5 row.
Cache: runs/2026-10-26_figure_options/v2/fig4/cache/ex_<tag>.npz
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "scripts/paper_figures")); sys.path.insert(0, str(ROOT))
import figs456_common as C  # noqa: E402
V = C.V
CACHE = V.V2 / "fig4/cache"
VP_C, SC_C = "#d9822b", "#2b7bba"   # May draft: orange viewpoint scatter, blue SC2 scatter
# examples: (tag, d_true, d_false) from e5 phase N=500 seed 0
EX = [("i", 0.525, 0.105), ("ii", 0.105, 0.7)]


def load():
    R = pd.read_json(ROOT / "runs/2026-10-13_e5_rigour/results.jsonl", lines=True)
    R = R[R.cpd_smacof_ci.notna()].copy()
    R["d_true"], R["d_false"] = R.d_true.round(4), R.d_false.round(4)
    rho_vp = spearmanr(R.vp_r2, R.cpd_smacof_ci, nan_policy="omit").statistic
    rho_sc = spearmanr(R.sc2, R.cpd_smacof_ci, nan_policy="omit").statistic
    return R, rho_vp, rho_sc


def example(R, tag, dt, df):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"ex_{tag}.npz"
    row = R[(R.panel == "phase") & (R.n == 500) & (R.seed == 0) & np.isclose(R.d_true, dt) & np.isclose(R.d_false, df)].iloc[0]
    if not f.exists():
        from e5graph import regen
        from promiscuity.viewpoint import viewpoint_dissimilarity
        G = regen("phase", "disk", 500, dt, df, seed=0)
        H, X, Dist = G["H"], G["X"], G["Dist"]
        K = viewpoint_dissimilarity(H)
        iu = np.triu_indices(len(X), 1)
        r2 = float(np.corrcoef(K[iu], Dist[iu])[0, 1] ** 2)
        sel = np.random.default_rng(0).choice(len(iu[0]), 6000, replace=False)
        D2 = H ** 2
        B = -0.5 * (D2 - D2.mean(0) - D2.mean(1)[:, None] + D2.mean())
        w = np.linalg.eigvalsh(B)[::-1]
        pos = w[w > 0]
        np.savez_compressed(f, X=X, Y=G["Y"], cpd=G["cpd"], kx=Dist[iu][sel], ky=K[iu][sel], r2=r2,
                            top2=pos[:2].sum() / pos.sum(), pos=pos[:12] / pos.sum(), key=G["key"])
    z = dict(np.load(f))
    z.update(row_cpd=float(row.cpd_smacof_ci), knn=float(row.knn_smacof_ci), vp=float(row.vp_r2),
             sc2=float(row.sc2), tag=tag, dt=dt, df=df)
    return z


def notes(R, rho_vp, rho_sc, exs):
    s = [f"pooled e5 rows with cpd_smacof_ci: n={len(R)}; Spearman(vp_r2, CPD) = {rho_vp:.4f}; "
         f"Spearman(sc2, CPD) = {rho_sc:.4f}  [runs/2026-10-13_e5_rigour/results.jsonl]"]
    for z in exs:
        s.append(f"example {z['tag']}: {z['key']} D_true {z['dt']} D_false {z['df']}: CPD recomputed {float(z['cpd']):.4f}, "
                 f"e5 row {z['row_cpd']:.4f}, KNN {z['knn']:.3f}, vp_r2 row {z['vp']:.3f} (recomputed {float(z['r2']):.3f}), "
                 f"SC2 row {z['sc2']:.3f} (top-2 share recomputed {float(z['top2']):.3f})")
    return "\n".join(s)


def scatter(ax, R, col, color, logy=False, s=1.2):
    d = R[[col, "cpd_smacof_ci"]].dropna().sample(frac=1, random_state=0)
    ax.scatter(d.cpd_smacof_ci, d[col], s=s, c=color, lw=0, alpha=0.35, rasterized=True)
    ax.set_xlim(-0.02, 1.02); ax.set_xticks([0, 0.5, 1])
    if logy:
        ax.set_yscale("log"); ax.set_ylim(0.01, 1.05); ax.set_yticks([0.01, 0.1, 1]); ax.set_yticklabels(["0.01", "0.1", "1"])
    else:
        ax.set_ylim(-0.02, 1.02); ax.set_yticks([0, 0.5, 1])
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.5, ls="--", zorder=0)


def mark(ax, z, col, size=6, dx=0.0, dy=0.0, logy=False):
    x, y = z["row_cpd"], z["vp" if col == "vp_r2" else "sc2"]
    ax.plot(x, y, "o", ms=3.2, mfc="none", mec="#222222", mew=0.6, zorder=25)
    if logy:
        C.numeral(ax, x + dx, y * (10 ** dy), z["tag"], size=size)
    else:
        C.numeral(ax, x + dx, y + dy, z["tag"], size=size)


def kscatter(ax, z, color, s=0.8):
    ax.scatter(z["kx"], z["ky"], s=s, c=color, lw=0, alpha=0.35, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(0, z["kx"].max() * 1.02)


def spectrum(ax, z, color):
    """Bar per eigenvalue (share of the positive spectrum), top 2 coloured, rest grey; first 12 shown."""
    p = z["pos"]
    ax.bar(np.arange(len(p)), p, color=[color] * 2 + ["#cccccc"] * (len(p) - 2), width=0.75, lw=0)
    ax.set_ylim(0, 0.5); ax.set_xticks([]); ax.set_yticks([0, 0.5]); ax.set_xlim(-0.8, len(p) - 0.2)


THICKEN = 15   # N = 500: the helix needs dilation (guide section 3) or its rungs vanish in the ground truth


def mask(z):
    return V.dna_mask(z["X"], thicken=THICKEN)


def bars(ax, cpd, knn, y=-0.05, w=0.62, h=0.06, numbers=True, key=False):
    """Twin bars (v2_common.metric_bars, taller for small discs); key=True writes CPD / KNN left of the bars."""
    V.metric_bars(ax, cpd, knn, y=y, w=w, h=h, numbers=numbers)
    if key:
        x0 = 0.5 - w / 2 - 0.03
        ax.text(x0, y + h / 2, "CPD", transform=ax.transAxes, ha="right", va="center", fontsize=5.5, color=V.CPD_C,
                fontweight="bold")
        ax.text(x0, y - h * 1.5 + h / 2, "KNN", transform=ax.transAxes, ha="right", va="center", fontsize=5.5,
                color=V.KNN_C, fontweight="bold")
