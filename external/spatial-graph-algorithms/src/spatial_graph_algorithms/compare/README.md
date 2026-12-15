# compare

Run systematic, multi-seed reconstruction experiments across graph and method parameter grids.
Define what you want to compare, run it, and get a `ComparisonResult` with built-in summary,
ranking, and plotting — no boilerplate pandas required.

---

## Quick start

```python
from spatial_graph_algorithms.compare import parameter_grid, run_comparison

# Define graph conditions
graph_specs = parameter_grid(
    base={"n": 300, "false_edge_fraction": 0.05},
    vary={"mode": ["delaunay_corrected", "knn"], "k": [6, 8]},
    where=lambda s: s.get("mode") != "delaunay_corrected" or s.get("k") == 6,
)

# Define reconstruction methods
recon_specs = parameter_grid(
    cases=[{"method": "mds"}, {"method": "strnd"}, {"method": "landmark_mds", "n_landmarks": 30}]
)

# Run all combinations over 3 seeds
result = run_comparison(graph_specs=graph_specs, reconstruction_specs=recon_specs, seeds=[1, 2, 3])

# Summarise and rank
print(result.summary())                    # mean CPD/KNN per (graph_label, method)
print(result.best(metric="cpd"))           # best method per graph condition
fig = result.plot(metric="cpd")            # bar chart

# Save / reload
result.save("results/comparison.csv")
result = ComparisonResult.load("results/comparison.csv")
```

---

## Public API

| Name | Description |
|---|---|
| `parameter_grid(...)` | Build a list of parameter dicts (specs) for use as graph or reconstruction specs |
| `run_comparison(...)` | Run the full experiment; returns `ComparisonResult` |
| `dry_run_comparison(...)` | Preview the planned combinations without running anything |
| `ComparisonResult` | Dataclass wrapping a tidy results DataFrame with analysis helpers |

---

## `parameter_grid()` — define your experiment

Builds a list of parameter dicts. Each dict gets an auto-generated `_label`
from its key-value pairs (e.g. `"mode=knn__k=6__n=300"`).

```python
from spatial_graph_algorithms.compare import parameter_grid

# Cartesian product of vary values over a shared base
specs = parameter_grid(
    base={"n": 500},
    vary={"mode": ["knn", "delaunay"], "k": [4, 8]},
)
# → 4 specs: mode=knn__k=4, mode=knn__k=8, mode=delaunay__k=4, mode=delaunay__k=8

# Hand-picked cases (no cartesian expansion)
specs = parameter_grid(
    cases=[
        {"method": "mds"},
        {"method": "landmark_mds", "n_landmarks": 30},
        {"method": "strnd"},
    ]
)

# Filter out invalid combos
specs = parameter_grid(
    base={"n": 300},
    vary={"mode": ["knn", "epsilon"], "k": [4, 8], "epsilon": [0.1, 0.2]},
    where=lambda s: not (s["mode"] == "knn" and "epsilon" in s),
)

# Multiple independent groups (avoids cross-product of unrelated params)
specs = parameter_grid(groups=[
    {"base": {"n": 200}, "vary": {"mode": ["knn"], "k": [4, 6, 8]}},
    {"base": {"n": 200}, "vary": {"mode": ["epsilon"], "epsilon": [0.1, 0.15]}},
])

# Custom label (overrides auto-generated one)
specs = parameter_grid(cases=[{"method": "mds", "_label": "MDS-baseline"}])
```

Keys starting with `_` are metadata and not forwarded to `generate()` or `reconstruct()`.

---

## `run_comparison()` — run the experiment

Each graph spec is generated **once per seed**, then all reconstruction specs
are applied to that graph — generation cost is not repeated per reconstruction.

```python
result = run_comparison(
    graph_specs=graph_specs,
    reconstruction_specs=recon_specs,
    seeds=[1, 2, 3, 4, 5],
    dim=2,                      # override reconstruction dimension
    k_neighbors=15,             # for KNN metric
    compute_distortion=False,   # opt-in: O(n²) per graph
    verbose=True,               # print ✓/✗ progress lines (default True)
)
```

Progress output looks like:
```
[ 1/12] mode=knn__k=6 | method=strnd | seed=1 ✓ cpd=0.934 knn=0.761 | 4.2s
[ 2/12] mode=knn__k=6 | method=mds   | seed=1 ✓ cpd=0.812 knn=0.623 | 0.8s
```

Errors are caught per row — a failed reconstruction doesn't stop the run.
Check the `status` column (`"ok"`, `"generation_error"`, `"reconstruction_error"`).

### Preview without running

```python
from spatial_graph_algorithms.compare import dry_run_comparison

plan = dry_run_comparison(graph_specs=graph_specs, reconstruction_specs=recon_specs, seeds=[1, 2])
print(plan[["graph_label", "method", "seed"]])
```

---

## `ComparisonResult` — analyse results

The raw DataFrame is always at `result.df`. Column highlights:
`graph_label`, `reconstruction_label`, `seed`, `method`, `status`, `error`,
`generation_seconds`, `reconstruction_seconds`, `cpd`, `knn`, `distortion`,
plus `graph_*` / `recon_*` columns for every parameter value.

### Summary table

```python
# Mean CPD and KNN grouped by graph condition and method (default)
result.summary()

# Custom grouping and metrics
result.summary(by=["method"], metrics=["cpd", "knn", "distortion"])
```

Only rows with `status == "ok"` are included.

### Rank best method per condition

```python
result.best(metric="cpd")                     # best by CPD per graph_label
result.best(metric="knn", by=["graph_label", "seed"])
result.best(metric="distortion", higher_is_better=False)
```

### Plot

```python
fig = result.plot(metric="cpd", by="method", hue="graph_label")
fig = result.plot(metric="knn", by="graph_label", hue=None)  # single-colour
```

### Save and reload

```python
result.save("results/comparison.csv")        # CSV (default)
result.save("results/comparison.parquet")    # Parquet (faster, smaller)
result = ComparisonResult.load("results/comparison.csv")
```

### Repr

```python
print(result)
# ComparisonResult(rows=60, ok=58, errors=2, metrics=['cpd', 'knn'])
```

---

## Module layout

```
compare/
└── __init__.py   — ComparisonResult, parameter_grid, run_comparison, dry_run_comparison
```

---

## Further reading

- Module internals: [`docs/modules/compare.md`](../../../../docs/modules/compare.md)
- Example notebook: [`examples/comparative_reconstruction_study.ipynb`](../../../../examples/comparative_reconstruction_study.ipynb)
- Pipeline overview: [`ARCHITECTURE.md`](../../../docs/architecture.md)
