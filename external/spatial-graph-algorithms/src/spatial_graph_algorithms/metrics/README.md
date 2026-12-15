# metrics

Score and characterize spatial graphs at every stage of the pipeline.
There are two independent tracks — pick the one that matches where you are:

| Stage | Function | Needs ground truth? |
|---|---|---|
| Any time — before or after reconstruction | `graph_report(sg)` | No |
| After `reconstruct()` | `evaluate(sg_rec)` | Yes (for CPD/KNN) |
| After `denoise()` | `evaluate_denoising(sg_clean)` | Yes (simulated graphs only) |

---

## Quick start

```python
from spatial_graph_algorithms.simulate import generate
from spatial_graph_algorithms.reconstruct import reconstruct
from spatial_graph_algorithms.metrics import evaluate, graph_report, quality_table

sg = generate(n=500, false_edge_fraction=0.05, seed=42)

# 1. Characterize the graph before any reconstruction
r = graph_report(sg)
print(r)           # GraphReport(n=500, m=..., components=1, spatial=yes)
print(r.mean_degree, r.transitivity)

# 2. Reconstruct and score quality
sg_rec = reconstruct(sg, method="strnd", dim=2, seed=42)
m = evaluate(sg_rec)
print(f"CPD : {m['cpd']:.3f}")   # ~0.96  (1.0 = perfect distance preservation)
print(f"KNN : {m['knn']:.3f}")   # ~0.77  (fraction of true neighbours recovered)

# 3. Compare methods side by side
sg_mds = reconstruct(sg, method="mds", dim=2, seed=42)
print(quality_table({"STRND": sg_rec, "MDS": sg_mds}))
#         CPD    KNN  Distortion
# STRND  0.96  0.77        0.04
# MDS    0.81  0.61        0.09
```

---

## Public API

| Name | Description |
|---|---|
| `graph_report(sg)` | Structural characterization — returns a `GraphReport` |
| `evaluate(sg_rec, ...)` | Post-reconstruction quality dict (CPD, KNN, graph structure) |
| `quality_table(reconstructions)` | Compare multiple reconstructions — returns a DataFrame |
| `evaluate_denoising(sg_clean, ...)` | Denoising quality vs ground truth (precision, recall, F1, AUC) |
| `GraphReport` | Class — topology + optional spatial properties, lazy expensive metrics, Jupyter HTML repr |
| `graph_summary(sg)` | Flat dict of structural properties (used internally by `evaluate`) |
| `degree_sequence(sg)` | Array of per-node degrees |
| `degree_distribution(sg)` | Degree counts as a dict |

---

## `graph_report()` — structural characterization

Works on any `SpatialGraph`, with or without reconstruction. Safe to call on real data.

```python
from spatial_graph_algorithms.metrics import graph_report

r = graph_report(sg)
```

**Always computed (topology):**

| Property | Description |
|---|---|
| `r.n_nodes`, `r.n_edges` | Size |
| `r.mean_degree`, `r.min_degree`, `r.max_degree`, `r.degree_std` | Degree statistics |
| `r.density` | Edge density in [0, 1] |
| `r.transitivity` | Global clustering coefficient |
| `r.average_clustering_coefficient` | Mean local clustering |
| `r.assortativity` | Degree assortativity |
| `r.n_connected_components`, `r.largest_component_fraction` | Connectivity |

**Computed only when `sg.positions` is set (simulated graphs):**

| Property | Description |
|---|---|
| `r.edge_length_stats` | Dict with `mean`, `median`, `std`, `min`, `max` |
| `r.spatial_extent` | Bounding box: `min_x/y`, `max_x/y`, `area` (or `volume` in 3-D) |
| `r.local_spatial_density` | Nodes per unit area/volume |
| `r.false_edge_fraction` | Fraction of edges labelled `is_false` (simulated noise) |

**Lazy (expensive, computed on first access):**

```python
print(r.diameter)                       # O(n²) — diameter of the LCC
print(r.average_path_length)            # O(n²) — mean shortest path in LCC
print(r.betweenness_centrality_stats)   # O(n·m) — min/max/mean betweenness
```

**Built-in plots:**

```python
r.plot_degree_distribution()        # bar chart
r.plot_edge_length_distribution()   # histogram (requires positions)
```

**Export:**

```python
r.to_dict()   # flat dict of all default (non-lazy) properties
```

---

## `evaluate()` — post-reconstruction quality

Requires `sg.reconstructed_positions` to be set. Returns a flat dict.

```python
m = evaluate(sg_rec)
m = evaluate(sg_rec, k_neighbors=10)              # change KNN neighbourhood size
m = evaluate(sg_rec, compute_distortion=True)     # opt-in: O(n²), off by default
m = evaluate(sg_rec, output_csv="results/q.csv")  # also write a one-row CSV
```

**Reconstruction quality keys** (`None` when ground truth unavailable):

| Key | Range | Meaning |
|---|---|---|
| `cpd` | [0, 1] | R² of pairwise distances — 1.0 = perfect |
| `knn` | [0, 1] | Mean k-NN neighbourhood overlap — 1.0 = perfect |
| `distortion` | [0, 1] | Scale-normalised distance error — 0.0 = perfect |

**Graph structure keys** (always present):

`n_nodes`, `n_edges`, `min_degree`, `max_degree`, `mean_degree`, `degree_std`,
`density`, `transitivity`, `largest_component_fraction`

---

## `quality_table()` — compare multiple reconstructions

```python
from spatial_graph_algorithms.metrics import quality_table

table = quality_table({"STRND": sg_strnd, "MDS": sg_mds, "Landmark": sg_lmds})
print(table)
# Returns a DataFrame indexed by method name with CPD, KNN, Distortion columns.
# Distortion is always computed here (unlike evaluate() where it's opt-in).
```

---

## `evaluate_denoising()` — denoising quality

Requires ground truth (`is_false` column) and a completed filter pass (`is_removed` column).
Only meaningful on simulated graphs where false edges are known.

```python
from spatial_graph_algorithms.denoise import denoise, score_edges
from spatial_graph_algorithms.metrics import evaluate_denoising

sg_clean = denoise(sg, method="jaccard", fraction_to_remove=0.05)
report = evaluate_denoising(sg_clean)
# report["precision"], report["recall"], report["f1"]

# With raw scores: also computes AUC-ROC and AUC-PR
scores = score_edges(sg, method="jaccard")
report = evaluate_denoising(sg_clean, scores=scores, method="jaccard")
# report["auc_roc"], report["auc_pr"]
```

Returns `None` silently when ground truth is not available — safe to call unconditionally.

---

## Further reading

- Full API reference: [`docs/api/metrics.md`](../../../../docs/api/metrics.md)
- Module internals: [`docs/modules/metrics.md`](../../../../docs/modules/metrics.md)
- Pipeline overview: [`ARCHITECTURE.md`](../../../docs/architecture.md)
