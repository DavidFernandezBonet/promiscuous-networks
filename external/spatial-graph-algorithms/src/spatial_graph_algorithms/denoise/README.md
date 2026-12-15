# denoise

Remove likely-false edges from a `SpatialGraph` using graph-topology signals.
No ground truth is required at inference time — only the adjacency matrix is used.
The module separates concerns cleanly: **scorers** only assign suspicion values;
**filterers** only remove edges. Convenience wrappers combine both in one call.

---

## Quick start

```python
from spatial_graph_algorithms.simulate import generate
from spatial_graph_algorithms.denoise import denoise, score_edges, EdgeScorer, EdgeFilterer
from spatial_graph_algorithms.metrics import evaluate_denoising

sg = generate(n=500, false_edge_fraction=0.10, seed=42)

# One-call convenience — score + remove bottom/top fraction in one step
sg_clean = denoise(sg, method="jaccard", fraction_to_remove=0.05)
print(sg_clean.n_edges, "<", sg.n_edges)

# Evaluate against ground truth (simulated graphs only)
from spatial_graph_algorithms.metrics import evaluate_denoising
report = evaluate_denoising(sg_clean)
print(f"F1: {report['f1']:.3f}  precision: {report['precision']:.3f}")

# Two-step workflow — score first, then choose how to filter
scores = score_edges(sg, method="jaccard")
sg_clean = EdgeFilterer().by_fraction(sg, scores, fraction=0.05, method="jaccard")
sg_opt   = EdgeFilterer().by_optimal_f1(sg, scores)   # oracle: needs is_false labels
```

---

## Public API

| Name | Type | Description |
|---|---|---|
| `denoise(sg, method, fraction_to_remove)` | function | Score + filter in one call; returns cleaned `SpatialGraph` |
| `score_edges(sg, method, **kwargs)` | function | Score all edges; returns `dict[(u,v), float]` |
| `EdgeScorer` | class | Low-level scoring — one method per algorithm |
| `EdgeFilterer` | class | Low-level filtering — four removal strategies |
| `SCORE_POLARITY` | dict | Maps method name → `"positive"` or `"negative"` |
| `SCORING_METHODS` | dict | Maps method name → `ScoringMethodInfo` with description |
| `SCORING_METHOD_ALIASES` | dict | Alias → canonical name mappings |

---

## Scoring methods

Each scorer returns `dict[tuple[int, int], float]` keyed by canonical edge tuples
`(min(u, v), max(u, v))`. Score polarity is registered in `SCORE_POLARITY` and
resolved automatically — callers never pass a direction flag.

| Method | Polarity | How it works | Cost | Graph type |
|---|---|---|---|---|
| `"jaccard"` | low = suspect | Jaccard neighbourhood overlap | O(E·k) | Unipartite only |
| `"square_bipartite"` | low = suspect | 4-cycle count | O(E·k²) | Bipartite only |
| `"community"` | low = suspect | Louvain intra-community consistency (igraph, `n_runs=5`) | O(E log V) per run | Any |
| `"local_walk_support"` | low = suspect | Random-walk endpoint support ratio; numba-accelerated | O(sampled_edges · walks · steps) | Any |
| `"walk_visit_expansion"` | low = suspect | Bridge-filtered walk visitation matrix; matrix squaring for score separation | O(n²) — warns when n > 2 000 | Any |
| `"betweenness"` | high = suspect | Edge betweenness centrality (NetworkX) | O(VE) — slow | Any |

**Aliases** (accepted by both `denoise()` and `score_edges()`):

| Alias | Resolves to |
|---|---|
| `"edge_support"` | `"local_walk_support"` |
| `"random_walk"` | `"walk_visit_expansion"` |

Graph-type constraints:
- `"jaccard"` raises `ValueError` on bipartite graphs.
- `"square_bipartite"` raises `ValueError` on unipartite graphs.

```python
# Bipartite graph — use square_bipartite
sg_bi = generate(n=200, mode="knn_bipartite", false_edge_fraction=0.10, seed=42)
sg_clean = denoise(sg_bi, method="square_bipartite", fraction_to_remove=0.05)

# Large graph — use local_walk_support with edge sampling
sg_large = generate(n=5000, false_edge_fraction=0.05, seed=42)
sg_clean = denoise(
    sg_large,
    method="local_walk_support",
    fraction_to_remove=0.05,
    sample_fraction=0.20,   # score only 20% of edges
    walks_per_edge=500,
    seed=42,
)
```

### Using `EdgeScorer` directly

```python
from spatial_graph_algorithms.denoise import EdgeScorer

scorer = EdgeScorer()

scores = scorer.jaccard(sg.adjacency_matrix)
scores = scorer.community(sg.adjacency_matrix, n_runs=10)
scores = scorer.local_walk_support(
    sg.adjacency_matrix,
    walk_len=8,
    walks_per_edge=1000,
    sample_fraction=0.10,
    seed=42,
)
scores = scorer.betweenness(sg.adjacency_matrix)   # slow for n > ~3000
```

---

## Filtering strategies

All `EdgeFilterer` methods accept `(sg, scores, *, method)` and return a new
`SpatialGraph` with:
- Removed edges zeroed out of the adjacency matrix.
- `edge_metadata["is_removed"]` boolean column added (column created if absent).
- LCC extracted — nodes that lose all edges are dropped.

```python
from spatial_graph_algorithms.denoise import EdgeScorer, EdgeFilterer

scores = EdgeScorer().jaccard(sg.adjacency_matrix)
filterer = EdgeFilterer()

# Remove worst 5% of edges by score
sg_clean = filterer.by_fraction(sg, scores, fraction=0.05, method="jaccard")

# Remove all edges at or below an explicit score threshold
sg_clean = filterer.by_threshold(sg, scores, threshold=0.1, method="jaccard")

# Remove worst percentile
sg_clean = filterer.by_percentile(sg, scores, percentile=5.0, method="jaccard")

# Oracle: sweep all thresholds, pick the one that maximises F1 vs ground truth
# Requires edge_metadata["is_false"] — simulated graphs only
sg_opt = filterer.by_optimal_f1(sg, scores)
```

`by_optimal_f1` is the theoretical upper bound for a given scorer. Use it during
development to understand how much headroom remains above your threshold choice.

---

## Pipeline position

Denoising fits between simulation (or real-data loading) and reconstruction:

```
load_edge_list() or generate()
    ↓
denoise()          ← this module
    ↓
reconstruct()
    ↓
metrics.evaluate()
```

After `denoise()`, pass the cleaned graph to `reconstruct()` exactly as you would
the original. The `is_removed` column is preserved in `edge_metadata` for later
evaluation with `metrics.evaluate_denoising()`.

---

## Module layout

```
denoise/
├── __init__.py   — SCORE_POLARITY, EdgeScorer, EdgeFilterer, score_edges(), denoise()
└── ES.py         — local_walk_support() numba kernel and diagnostics
```

---

## Further reading

- Full API reference: [`docs/api/`](../../../../docs/api/)
- Module internals and scorer implementation notes: [`docs/modules/denoise.md`](../../../../docs/modules/denoise.md)
- Denoising evaluation: `metrics.evaluate_denoising()` — [`metrics/README.md`](../metrics/README.md)
- Denoising plots: `plot.plot_denoising_evaluation()` — [`plot/README.md`](../plot/README.md)
