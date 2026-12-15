# reconstruct

Recover 2-D or 3-D node coordinates from graph topology alone.
No ground-truth positions are needed as input — only the adjacency matrix is used.

The result is stored in `sg.reconstructed_positions` on the returned `SpatialGraph`.
Quality can then be scored with `metrics.evaluate()` if ground truth is available.

---

## Quick start

```python
from spatial_graph_algorithms.simulate import generate
from spatial_graph_algorithms.reconstruct import reconstruct
from spatial_graph_algorithms.metrics import evaluate

sg = generate(n=500, seed=42)

# Reconstruct with STRND (recommended for quality)
sg_rec = reconstruct(sg, method="strnd", dim=2, seed=42)
print(sg_rec.reconstructed_positions.shape)   # (500, 2)

# Score the reconstruction
m = evaluate(sg_rec)
print(f"CPD : {m['cpd']:.3f}")   # ~0.96 — distance preservation (1.0 = perfect)
print(f"KNN : {m['knn']:.3f}")   # ~0.77 — neighbourhood overlap
```

Works identically on real data (no ground truth required for reconstruction):

```python
from spatial_graph_algorithms import load_edge_list
from spatial_graph_algorithms.reconstruct import reconstruct

sg = load_edge_list("my_experiment.csv")
sg_rec = reconstruct(sg, method="strnd", dim=2, seed=42)
```

---

## Public API

| Name | Description |
|---|---|
| `reconstruct(sg, method, dim, seed, **kwargs)` | Reconstruct coordinates and return a new `SpatialGraph` |

The input `SpatialGraph` is never modified. The returned object is a copy with
`reconstructed_positions` populated.

---

## Methods

| Method | Quality | Speed | Dependencies | Notes |
|---|---|---|---|---|
| `"strnd"` | High | Medium | `pecanpy`, `umap-learn` (base install) | **Recommended.** Node2Vec embeddings → UMAP |
| `"mds"` | Medium | Fast | none | Classical MDS on shortest-path distances. Good baseline |
| `"landmark_mds"` | Medium | Fast on large graphs | none | MDS on a random landmark subset + triangulation |
| `"gse"` | High | Medium | `[gse]` extra | Bipartite graphs only. Geodesic Spectral Embedding |
| `"quantum_interferometry"` | Experimental | Medium | `umap-learn` (base install) | Bipartite graphs only. Resolvent response embedding |

```python
# STRND (default recommendation)
sg_rec = reconstruct(sg, method="strnd", dim=2, seed=42)

# MDS — fast baseline, no extra dependencies
sg_rec = reconstruct(sg, method="mds", dim=2, seed=42)

# Landmark MDS — scales better than full MDS on large graphs
sg_rec = reconstruct(sg, method="landmark_mds", dim=2, seed=42, n_landmarks=50)

# GSE — bipartite graphs only; install with pip install "spatial_graph_algorithms[gse]"
sg_rec = reconstruct(sg, method="gse", dim=2)

# Quantum interferometry — bipartite graphs only
sg_rec = reconstruct(sg_bipartite, method="quantum_interferometry", dim=2, seed=42)
```

`"quantum_interferometry"` uses all nodes as probes by default
(`n_probes=None`) and tuned defaults `omega=0.2`, `gamma=0.25`.
It is experimental and sensitive to these frequency/damping parameters.

---

## Quality metrics

Quality is evaluated in the `metrics` module, not here. After reconstruction:

```python
from spatial_graph_algorithms.metrics import evaluate, quality_table

# Single reconstruction
m = evaluate(sg_rec)
# m["cpd"]        — Correlation of Pairwise Distances (R², range [0, 1])
# m["knn"]        — k-NN neighbourhood overlap (range [0, 1])
# m["distortion"] — scale-normalised distance distortion (0 = perfect; off by default)

# Compare multiple methods side by side
results = {"strnd": sg_strnd, "mds": sg_mds}
print(quality_table(results))
```

`evaluate()` requires ground truth (`sg.has_ground_truth == True`).
For real data without positions, use the metrics that don't require ground truth
(graph structure metrics via `graph_report()`).

---

## Module layout

```
reconstruct/
├── __init__.py       — reconstruct() dispatcher
├── mds.py            — Classical MDS (all-pairs shortest-path)
├── landmark_mds.py   — Landmark MDS + triangulation
├── strnd.py          — STRND: Node2Vec (pecanpy) → UMAP
├── quantum_interferometry.py — bipartite resolvent response embedding
├── quality.py        — cpd(), knn(), distortion() (used by metrics module)
└── gse/              — Geodesic Spectral Embedding (bipartite, optional extra)
    └── README.md     ← separate documentation
```

---

## Further reading

- Full API reference: [`docs/api/reconstruct.md`](../../../../docs/api/reconstruct.md)
- Module internals and extension guide: [`docs/modules/reconstruct.md`](../../../../docs/modules/reconstruct.md)
- GSE algorithm details: [`gse/README.md`](gse/README.md)
- Pipeline overview: [`ARCHITECTURE.md`](../../../docs/architecture.md)
