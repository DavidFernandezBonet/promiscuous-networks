# spatial_coherence

Score how well a graph's topology encodes a low-dimensional Euclidean layout.

The underlying idea: a graph constructed from spatial proximity (e.g. k-NN in 2-D)
has a shortest-path distance matrix that is well-approximated by a rank-`dim` matrix.
The spectral coherence score measures exactly this — higher scores mean the graph
topology concentrates in `dim` dimensions, suggesting a clean spatial structure.

---

## Quick start

```python
from spatial_graph_algorithms.simulate import generate
from spatial_graph_algorithms.spatial_coherence import score, score_fast

sg = generate(n=500, false_edge_fraction=0.0, seed=42)

# Exact score (use for n ≤ ~2 000)
result = score(sg, dim=2)
print(f"spectral_score: {result['spectral_score']:.3f}")   # ~0.85 for clean graph
print(f"spectral_gap:   {result['spectral_gap']:.3f}")

# Fast approximate score (use for large graphs or quick checks)
result_fast = score_fast(sg, dim=2, sample_size=300, n_samples=5, seed=42)
print(f"spectral_score: {result_fast['spectral_score_mean']:.3f} ± {result_fast['spectral_score_std']:.3f}")
```

Effect of noise — scores drop with more false edges:

```python
sg_clean = generate(n=500, false_edge_fraction=0.00, seed=42)
sg_noisy = generate(n=500, false_edge_fraction=0.20, seed=42)

print(score(sg_clean, dim=2)["spectral_score"])   # high  (~0.85)
print(score(sg_noisy, dim=2)["spectral_score"])   # lower (~0.65)
```

---

## Public API

| Name | Description |
|---|---|
| `score(sg, dim, ...)` | **Exact** spectral coherence. O(n²) memory, O(n³) compute. Reliable up to ~2 000 nodes |
| `score_fast(sg, dim, sample_size, n_samples, ...)` | **Approximate** via BFS subgraph sampling. Scalable to any size; see bias notes below |

---

## `score()` — exact

```python
from spatial_graph_algorithms.spatial_coherence import score

result = score(sg, dim=2)

# With diagnostic plot
result = score(sg, dim=2, plot=True, output_dir="figures/")
# result["plot_path"] → path to the saved eigenvalue contribution PNG

# Inspect more of the spectrum
result = score(sg, dim=2, n_eigenvalues=10)
result = score(sg, dim=2, n_eigenvalues="all")  # every positive eigenvalue
```

**Return keys (always present):**

| Key | Type | Meaning |
|---|---|---|
| `spectral_score` | float [0, 1] | Cumulative variance explained by the first `dim` eigenvalues — the main score |
| `spectral_gap` | float | Relative drop from eigenvalue `dim` to `dim+1`; large gap = clean structure |
| `mean_dim_gap_score` | float | Mean of top `dim` contributions vs the `dim+1`-th — alternative gap measure |
| `negative_eigenvalue_ratio` | float | Negative eigenvalue mass / positive mass; near 0 = close to Euclidean |
| `cumulative_variance_dim` | float | Alias for `spectral_score` |
| `n_positive_eigenvalues` | int | Count of positive eigenvalues |
| `eigenvalue_contributions` | list[float] | Per-eigenvalue variance share for the top `n_eigenvalues` |
| `eigenvalue_contribution_by_rank` | dict | Same, keyed as `"eigenvalue_1_contribution"`, etc. |
| `spectrum` | DataFrame | Columns: `rank`, `eigenvalue`, `contribution`, `cumulative_contribution` |

**Complexity:** O(n²) memory (all-pairs shortest-path matrix), O(n³) compute
(full eigendecomposition). Avoid on graphs with more than ~2 000 nodes.

---

## `score_fast()` — approximate

Extracts one or more BFS subgraphs of `sample_size` nodes from random start nodes,
runs the exact score on each, and optionally aggregates over samples.

```python
from spatial_graph_algorithms.spatial_coherence import score_fast

# Single subgraph sample
result = score_fast(sg, dim=2, sample_size=400, seed=42)
print(result["spectral_score"])           # ≈ score() result (with bias)

# Multiple samples — get mean ± std
result = score_fast(sg, dim=2, sample_size=300, n_samples=10, seed=42)
print(result["spectral_score_mean"])      # mean over 10 BFS subgraphs
print(result["spectral_score_std"])       # std over 10 BFS subgraphs
print(result["spectral_score_samples"])   # list of individual sample scores
```

**When `n_samples > 1`, every scalar metric gets `_mean`, `_std`, `_samples` variants.**
The convenience alias `spectral_score` equals `spectral_score_mean`.

### Known biases in `score_fast`

BFS subgraphs have boundary effects that introduce **systematic biases** — not
just random noise. More samples reduce variance but do **not** reduce bias.

| Graph regime | Bias direction | Magnitude |
|---|---|---|
| Clean graph (few/no false edges) | **Biased low** | ~0.02–0.05 below `score()` |
| Noisy graph (many false edges) | **Biased high** | ~0.05–0.20 above `score()` |

These biases push in opposite directions. Consequence:

- The apparent clean-vs-noisy gap is **amplified** — useful for binary detection.
- **Fine-grained ranking within the noisy regime is unreliable.** A graph with 5%
  false edges and one with 15% may yield similar `score_fast` values even though
  `score()` separates them clearly.
- Larger `sample_size` does **not** monotonically improve accuracy — more boundary
  nodes in absolute terms can worsen the bias.

**Use `score_fast` when:**
- n > 2 000 and `score()` is too slow.
- Coarse binary detection ("is this graph clean or noisy?") is sufficient.
- You want an uncertainty estimate via `spectral_score_std`.

**Use `score()` when:**
- Fine-grained comparison within the noisy regime is needed.
- n ≤ ~2 000 and runtime is acceptable.
- You need a reproducible, bias-free reference score.

---

## Interpreting scores

There are no hard thresholds — scores are relative and depend on graph construction
mode, node count, and dimensionality. As a rough guide for 2-D Delaunay graphs:

| `spectral_score` | Interpretation |
|---|---|
| > 0.80 | Strong spatial structure, few or no false edges |
| 0.60–0.80 | Moderate structure; some noise present |
| < 0.60 | Significant noise or poorly structured graph |

Always compare `score()` across matched conditions (same `n`, `mode`, `dim`)
rather than against an absolute cutoff.

---

## Module layout

```
spatial_coherence/
└── __init__.py   — score(), score_fast(), and all internal helpers
```

---

## Further reading

- Full API reference: [`docs/api/spatial_coherence.md`](../../../../docs/api/spatial_coherence.md)
- Module internals: [`docs/modules/spatial_coherence.md`](../../../../docs/modules/spatial_coherence.md)
- Example notebook: [`examples/spatial_coherence_fast_vs_full.ipynb`](../../../../examples/spatial_coherence_fast_vs_full.ipynb)
