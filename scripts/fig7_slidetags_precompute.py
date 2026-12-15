"""Precompute step for paper Fig 7 (Slide-tags mouse; May draft Fig 6). Writes small CSVs to
runs/2026-10-29_fig7/data/ so that paper/figures/fig7_slidetags.py reads only results files.

Inputs (git-ignored legacy bundles are listed in paper/data/MANIFEST.csv with sha256):
  - runs/2026-10-12_e4_mixture_refit/hist_mouse_{1..4}.npz   2-um-bin refit (audit F1): edges, n, q, p2
  - runs/2026-10-12_e4_mixture_refit/mixture_stats_mouse.csv  refit pi_true, sigma per threshold
  - external/spatial-graph-algorithms/data/experimental/mouse_embryo_bipartite/original_positions.csv
  - legacy_data/mouse_added_edges/mouse_added_edges_bundle/data/slidetag_data/edge_list_nbead_filtering_nov2024/
      edge_list_nbead_1_filtering_nov2024.csv              original t = 1 cell-cell graph (for the injected-edge lengths)
  - legacy_data/mouse_added_edges/mouse_added_edges_bundle/results/slidetags_mouse_4thpaper/
      bead_1-8_with_added_edges_quality_metrics_results/*.csv   RAW injection sweep (8 x 100 rows; not the
                                                               'corrected' files; bundle guide section 7)
      bead_filter_{1,8}/mds_4622nodes_<E>edges_None_alignment.csv  best-KNN reconstructions

Outputs (runs/2026-10-29_fig7/data/):
  mixture_hist_t{1..4}.csv : 2-um bins: lo, hi, n_obs, true_fit, false_fit (expected counts of the refit components)
  h_t1_hist.csv            : 2-um bins: lo, hi, n_obs, p_true (refit posterior), n_added (lengths of the n_added
                             nearest non-edges, i.e. the injected links of the best t = 1 row)
  sweep_raw.csv            : the raw sweep, all 800 rows, with threshold, n_base = n_edges - n_added_edges
  alignment_t{1,8}.csv     : ground truth and MDS coordinates of the best-KNN row (copied unchanged)

  .venv/bin/python scripts/fig7_slidetags_precompute.py      (~1 min, nice 19)
"""
import glob
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import rayleigh

os.nice(19)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/2026-10-29_fig7/data"
OUT.mkdir(parents=True, exist_ok=True)
REFIT = ROOT / "runs/2026-10-12_e4_mixture_refit"
BUNDLE = ROOT / "legacy_data/mouse_added_edges/mouse_added_edges_bundle"
SWEEP = BUNDLE / "results/slidetags_mouse_4thpaper/bead_1-8_with_added_edges_quality_metrics_results"
POS = ROOT / "external/spatial-graph-algorithms/data/experimental/mouse_embryo_bipartite/original_positions.csv"
EDGES1 = BUNDLE / "data/slidetag_data/edge_list_nbead_filtering_nov2024/edge_list_nbead_1_filtering_nov2024.csv"

stats = pd.read_csv(REFIT / "mixture_stats_mouse.csv").set_index("threshold")


def components(t):
    z = np.load(REFIT / f"hist_mouse_{t}.npz")
    e, n, q, p2 = z["edges"], z["n"], z["q"], z["p2"]
    pi, s = stats.loc[t, "pi_true"], stats.loc[t, "sigma_rayleigh"]
    F = rayleigh.cdf(e, scale=s)
    R = np.diff(F) / F[-1]
    true_p, false_p = pi * R, (1 - pi) * q
    assert np.allclose(true_p + false_p, p2, rtol=1e-6, atol=1e-12), t   # same model as the refit
    N = n.sum()
    return e, n, true_p * N, false_p * N


# 1. mixture histograms (panel e)
for t in (1, 2, 3, 4):
    e, n, tr, fa = components(t)
    assert n.sum() == stats.loc[t, "n_edges"]
    pd.DataFrame(dict(lo=e[:-1], hi=e[1:], n_obs=n, true_fit=tr, false_fit=fa)).to_csv(OUT / f"mixture_hist_t{t}.csv", index=False)

# 2. raw sweep (panels h, i, j)
rows = []
for f in sorted(SWEEP.glob("edge_list_nbead_*_filtering_nov2024.csv_incremental_true_edges_results_*.csv")):
    t = int(re.search(r"nbead_(\d+)_", f.name).group(1))
    d = pd.read_csv(f)
    d.insert(0, "threshold", t)
    d.insert(1, "source_file", f.name)
    rows.append(d)
sw = pd.concat(rows, ignore_index=True)
# n_edges - n_added_edges is the original edge count except in the target-density-1.0 row, where the
# candidate list (pairs within 3000 um) runs out (n_edges = 10,679,065 < all 10,679,131 pairs)
sw["n_base"] = sw.groupby("threshold").apply(lambda d: (d.n_edges - d.n_added_edges).max(), include_groups=False).reindex(sw.threshold).to_numpy()
assert len(sw) == 800 and (sw.n_edges - sw.n_added_edges <= sw.n_base).all()
sw = sw.drop(columns=[c for c in sw.columns if c.startswith("time_")])
sw.sort_values(["threshold", "n_added_edges"]).to_csv(OUT / "sweep_raw.csv", index=False)
best = sw.loc[sw.groupby("threshold").KNN.idxmax()].set_index("threshold")

# 3. best-KNN alignments (panel k)
for t in (1, 8):
    E = int(best.loc[t, "n_edges"])
    src = BUNDLE / f"results/slidetags_mouse_4thpaper/bead_filter_{t}/mds_4622nodes_{E}edges_None_alignment.csv"
    shutil.copyfile(src, OUT / f"alignment_t{t}.csv")

# 4. panel h: t = 1 original edges split by the refit posterior, plus the injected links of the best t = 1 row
P = pd.read_csv(POS)
X = P[["x", "y"]].to_numpy(float)
idx = pd.Series(np.arange(len(P)), index=P.node_id.to_numpy())
E1 = pd.read_csv(EDGES1)
m = E1.source.isin(idx.index) & E1.target.isin(idx.index)
a, b = idx[E1.source[m]].to_numpy(), idx[E1.target[m]].to_numpy()
i, j = np.minimum(a, b), np.maximum(a, b)
n = len(X)
cond = (n * i - i * (i + 1) // 2 + (j - i - 1)).astype(np.int64)   # condensed pdist index
D = pdist(X)
is_edge = np.zeros(len(D), bool)
is_edge[cond] = True
assert is_edge.sum() == stats.loc[1, "n_edges"] == best.loc[1, "n_base"]
n_add = int(best.loc[1, "n_added_edges"])
cand = D[~is_edge]
added = np.partition(cand, n_add - 1)[:n_add]
e, n_obs, tr, fa = components(1)
n_chk, _ = np.histogram(D[is_edge], bins=e)
assert np.array_equal(n_chk, n_obs), "edge lengths differ from the refit histogram"
n_added, _ = np.histogram(added, bins=e)
assert n_added.sum() == n_add
post = np.where(tr + fa > 0, tr / np.maximum(tr + fa, 1e-300), 0)
pd.DataFrame(dict(lo=e[:-1], hi=e[1:], n_obs=n_obs, p_true=post, n_added=n_added)).to_csv(OUT / "h_t1_hist.csv", index=False)
print("max injected-link length at t = 1 (um):", round(float(added.max()), 1))
print(best[["n_base", "n_added_edges", "n_edges", "KNN", "CPD"]].to_string())
print("written:", sorted(p.name for p in OUT.iterdir()))
