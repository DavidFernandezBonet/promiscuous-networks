"""C2: does the per-cell local SNR predict which cells reconstruct locally (KNN hit, SMACOF-ci per component)?"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
X = pd.read_csv("external/spatial-graph-algorithms/data/experimental/mouse_embryo_bipartite/original_positions.csv")[["x", "y"]].to_numpy()
R = "runs/2026-10-15_mouse/census"
fig, axs = plt.subplots(2, 4, figsize=(18, 8.5))
for j, t in enumerate([4, 5, 6, 7]):
    z = np.load(f"{R}/nodes_t{t}.npz")
    if len(z["idx"]) == 0: continue
    d = pd.DataFrame({k: z[k] for k in ["idx", "lsnr_hat", "lsnr_true", "knn_hit", "comp"]})
    for col in ["lsnr_hat", "lsnr_true"]:
        rho = spearmanr(d[col], d.knn_hit).statistic
        q = d.groupby(pd.qcut(d[col].rank(method="first"), 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"]), observed=True).knn_hit.mean().round(2).to_dict()
        print(f"t={t} {col}: Spearman(local SNR, KNN hit) = {rho:.2f}; mean KNN hit by local-SNR quartile {q}")
    ax = axs[0, j]
    ax.scatter(X[:, 0], X[:, 1], s=1, c="lightgrey")
    sc = ax.scatter(X[d.idx, 0], X[d.idx, 1], s=3, c=np.clip(d.lsnr_true, 0, 2), cmap="viridis")
    ax.set_title(f"t={t}: local SNR (known truth), {len(d)} cells in comps ≥ 50"); ax.set_aspect("equal"); plt.colorbar(sc, ax=ax)
    ax = axs[1, j]
    ax.scatter(X[:, 0], X[:, 1], s=1, c="lightgrey")
    sc = ax.scatter(X[d.idx, 0], X[d.idx, 1], s=3, c=d.knn_hit, cmap="magma", vmin=0, vmax=1)
    ax.set_title(f"t={t}: KNN hit per cell (SMACOF-ci)"); ax.set_aspect("equal"); plt.colorbar(sc, ax=ax)
fig.tight_layout(); fig.savefig(f"{R}/c2_local_maps.png", dpi=100)
