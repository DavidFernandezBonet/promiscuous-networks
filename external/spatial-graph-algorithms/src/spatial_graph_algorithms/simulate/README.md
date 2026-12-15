# simulate

Generate synthetic `SpatialGraph` objects with known ground-truth positions.
Use this module to create benchmark graphs for testing denoisers, reconstructors, and metrics.

---

## Quick start

```python
from spatial_graph_algorithms.simulate import generate

# 500-node graph inside a circle, default Delaunay connectivity
sg = generate(n=500, seed=42)

# With 5% false (noise) edges among all final edges
sg = generate(n=500, false_edge_fraction=0.05, seed=42)
print(sg.edge_metadata["is_false"].sum())   # number of injected noise edges

# Different shape and connectivity
sg = generate(n=300, shape="star", mode="knn", k=6, seed=42)
```

---

## Public API

| Name | Description |
|---|---|
| `generate(...)` | Build a `SpatialGraph` from a point cloud using a chosen connectivity mode |
| `list_shapes()` | Return the names of all bundled 2-D shapes |

### `generate()` — key parameters

| Parameter | Default | Description |
|---|---|---|
| `n` | `1000` | Number of nodes |
| `dim` | `2` | Spatial dimension (`2` or `3`) |
| `shape` | `"circle"` | Point-cloud geometry (see below) |
| `mode` | `"delaunay_corrected"` | Edge-construction rule (see below) |
| `seed` | `None` | Integer seed for reproducibility |
| `false_edge_fraction` | `None` | Preferred noise level: `false / (true + false)` |
| `false_edge_ratio` | `None` | False edges relative to true edges: `false / true` |
| `false_edges_number` | `None` | Exact noise-edge count |
| `false_edges_fraction` | `None` | Deprecated alias for `false_edge_ratio` |
| `k` | `8` | Neighbours for `knn` / `knn_bipartite` modes |
| `epsilon` | `0.15` | Radius for `epsilon` / `epsilon_bipartite` modes |

Returns a `SpatialGraph` with `positions`, `adjacency_matrix`, `node_metadata`, and `edge_metadata` populated.
`edge_metadata["is_false"]` marks injected noise edges.
Simulation parameters are stored in `sg.node_metadata.attrs["simulation"]` for later inspection.

---

## Shapes

| Name | Dim | Notes |
|---|---|---|
| `"circle"` | 2-D | Default — rejection sampling inside unit disk |
| `"square"` | 2-D | Uniform random in `[0, scale]²` |
| `"sphere"` | 3-D | Rejection sampling inside unit sphere |
| `"cube"` | 3-D | Uniform random in `[0, scale]³` |
| `"image"` / `"image_2d"` | 2-D | Black pixels of a binary PNG (pass `image_path=`) |
| any `list_shapes()` name | 2-D | Bundled images: `"star"`, `"ring"`, `"triangle"`, `"spiral"`, digits `"0"`–`"9"`, etc. |

```python
from spatial_graph_algorithms.simulate import list_shapes
print(list_shapes())
# ['0', '1', ..., 'circle', 'hole', 'porous', 'ring', 'spiral', 'square', 'star', 'triangle']

sg = generate(n=500, shape="ring", seed=42)
```

---

## Connectivity modes

| Mode | When to use |
|---|---|
| `"delaunay_corrected"` | **Default.** Delaunay + prune longest 5% of edges + reconnect — most realistic |
| `"delaunay"` | Standard Delaunay — mathematically clean, may have long outlier edges |
| `"knn"` | *k* nearest neighbours — controlled average degree |
| `"epsilon"` / `"epsilon-ball"` | All pairs within radius — controlled local neighbourhood |
| `"distance_decay"` | Probabilistic power-law connection probability — soft spatial structure |
| `"knn_bipartite"` | *k*-NN between two disjoint node populations |
| `"epsilon_bipartite"` | Epsilon-ball between two disjoint node populations |
| `"lattice"` | Regular grid (4-connected in 2-D, 6-connected in 3-D) — sanity checks |

Bipartite modes split the `n` nodes into two groups according to `bipartite_ratio`
(default 2 → equal halves). Use them when modelling bead–cell or locus–cell graphs.

---

## False-edge injection

Injected edges are random long-range connections that simulate sequencing noise.
They are labelled `is_false=True` in `edge_metadata` and are never visible to
downstream algorithms (reconstructors, denoisers) — only to evaluation code.

```python
sg = generate(n=500, false_edge_fraction=0.05, seed=42)
n_true  = (~sg.edge_metadata["is_false"]).sum()
n_false = sg.edge_metadata["is_false"].sum()
```

The three unambiguous ways to request false edges are mutually exclusive:

| Parameter | Meaning | Example |
|---|---|---|
| `false_edge_fraction` | `false / (true + false)` | `0.20` means 20% of final edges are false |
| `false_edge_ratio` | `false / true` | `0.20` means 20 false edges per 100 true edges |
| `false_edges_number` | exact count | `100` means inject 100 false edges |

The old `false_edges_fraction` name is kept as a deprecated alias for
`false_edge_ratio`; it does **not** mean false edges divided by total edges.
For bipartite graphs, false edges are only drawn between the two partitions.

---

## Further reading

- Full API reference: [`docs/api/simulate.md`](../../../../docs/api/simulate.md)
- Module internals and extension guide: [`docs/modules/simulate.md`](../../../../docs/modules/simulate.md)
- Pipeline overview: [`ARCHITECTURE.md`](../../../docs/architecture.md)
