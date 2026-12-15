"""Precompute the two Fig 4 example graphs as small CSVs read by paper/figures/fig4_scores.py.

Examples (Fig 5 family: e5 `phase`, disk, hard RGG, N = 500, seed 0; same as the v2 options):
  i  D_true 0.525, D_false 0.105  (good)
  ii D_true 0.105, D_false 0.70   (bad)
Source: scripts/figure_options/v2/fig4_common.example, which regenerates the graph with
scripts/paper_figures/e5graph.regen, reconstructs it (CMDS-initialised SMACOF) and caches it in
runs/2026-10-26_figure_options/v2/fig4/cache/ex_<tag>.npz (CPD checked against the e5 row).

Writes runs/2026-10-29_fig4_final/data/:
  ex_<tag>_nodes.csv     x_true, y_true, x_rec, y_rec (reconstruction Procrustes-aligned to the truth, display only)
  ex_<tag>_kpairs.csv    6,000 random node pairs: true distance, viewpoint distance K
  ex_<tag>_spectrum.csv  first 12 positive eigenvalues of B = -1/2 J D^2 J as share of the positive spectrum
  examples.csv           one row per example: key, D_true, D_false, CPD, KNN, CPD_vp (R^2), SC2 (e5 row values)
Run: PYTHONPATH=. nice -n 19 .venv/bin/python scripts/fig4_scores_precompute.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/figure_options/v2"))
import fig4_common as F  # noqa: E402

OUT = ROOT / "runs/2026-10-29_fig4_final/data"
OUT.mkdir(parents=True, exist_ok=True)


def align(Y, X):
    Yc, Xc = Y - Y.mean(0), X - X.mean(0)
    U, s, Vt = np.linalg.svd(Yc.T @ Xc)
    return (s.sum() / (Yc ** 2).sum()) * Yc @ (U @ Vt) + X.mean(0)


R, _, _ = F.load()
rows = []
for tag, dt, df in F.EX:
    z = F.example(R, tag, dt, df)
    X, Y = z["X"], align(z["Y"], z["X"])
    pd.DataFrame({"x_true": X[:, 0], "y_true": X[:, 1], "x_rec": Y[:, 0], "y_rec": Y[:, 1]}).to_csv(
        OUT / f"ex_{tag}_nodes.csv", index=False, float_format="%.6g")
    pd.DataFrame({"true_distance": z["kx"], "K": z["ky"]}).to_csv(OUT / f"ex_{tag}_kpairs.csv", index=False,
                                                                   float_format="%.6g")
    pd.DataFrame({"rank": np.arange(1, len(z["pos"]) + 1), "share": z["pos"]}).to_csv(
        OUT / f"ex_{tag}_spectrum.csv", index=False, float_format="%.6g")
    rows.append(dict(tag=tag, key=str(z["key"]), d_true=dt, d_false=df, cpd=z["row_cpd"], cpd_recomputed=float(z["cpd"]),
                     knn=z["knn"], vp_r2=z["vp"], vp_r2_recomputed=float(z["r2"]), sc2=z["sc2"],
                     top2_recomputed=float(z["top2"])))
pd.DataFrame(rows).to_csv(OUT / "examples.csv", index=False, float_format="%.6g")
print(pd.DataFrame(rows).to_string())
