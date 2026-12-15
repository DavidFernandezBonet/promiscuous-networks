# plot

Matplotlib figures for every stage of the spatial graph pipeline.
All functions return a `matplotlib.Figure` and accept an optional `output_path` / `save=True` argument to write to disk.

---

## Quick start

```python
from spatial_graph_algorithms.simulate import generate
from spatial_graph_algorithms.reconstruct import reconstruct
from spatial_graph_algorithms.plot import (
    plot_network,
    plot_comparison,
    plot_provenance_comparison,
    plot_edge_length_histogram,
    plot_degree_distribution,
)

sg = generate(n=500, false_edge_fraction=0.05, seed=42)

# Visualise the graph — true edges grey, false edges red
fig = plot_network(sg)
fig.savefig("network.png", dpi=150, bbox_inches="tight")

# After reconstruction — side-by-side original vs recovered layout
sg_rec = reconstruct(sg, method="strnd", dim=2, seed=42)
fig = plot_comparison(sg_rec)

# Same comparison with a spatial colour pattern instead of angle colouring
fig = plot_provenance_comparison(sg_rec, pattern="rings")

# Structural diagnostics
plot_edge_length_histogram(sg)
plot_degree_distribution(sg)
```

---

## Public API

| Function | Needs | Description |
|---|---|---|
| `plot_network(sg)` | 2-D positions | Graph with edges; false edges highlighted red |
| `plot_network_3d(sg)` | 3-D positions | Graph in 3-D matplotlib projection |
| `plot_edge_length_histogram(sg)` | positions | Distribution of Euclidean edge lengths |
| `plot_degree_distribution(sg)` | adjacency only | Node degree distribution histogram |
| `plot_comparison(sg_rec)` | positions + reconstructed | Side-by-side original vs reconstructed (Procrustes-aligned) |
| `plot_provenance_comparison(sg_rec)` | positions + reconstructed | Same comparison with a spatial colour pattern overlay |
| `render_simulation_visualization_bundle(sg)` | positions | Saves network + histogram to disk; returns `dict[str, Path]` |
| `plot_denoising_evaluation(sg, scores, method=)` | positions + scores | Three-panel: score vs length, ROC, Precision-Recall |
| `export_to_blender(sg, output_path, **kwargs)` | positions (2-D or 3-D) + Blender ≥ 3.6 | Exports to a `.blend` file; GPU auto-detected |
| `headless_render(blend_path, output_stem, **kwargs)` | `.blend` file + Blender ≥ 3.6 | Renders a frame headlessly; returns `RenderMetrics` |
| `check_blender()` | — | Returns `True` if Blender is available; useful as a notebook guard |

---

## Blender rendering

Blender rendering is optional and uses a standalone Blender install; no Blender
Python package is installed into this environment. Install Blender ≥ 3.6 from
[blender.org](https://www.blender.org/download/) or set `BLENDER_PATH` to an
existing executable.

```python
from spatial_graph_algorithms.plot import check_blender, export_to_blender, headless_render

if check_blender():
    blend_path = export_to_blender(sg, "renders/scene.blend")
    metrics = headless_render(blend_path, "renders/scene")
    print(metrics.summary())
```

`export_to_blender()` accepts 2-D or 3-D positions, writes a `.blend` scene, and
auto-detects GPU devices with CPU fallback. `headless_render()` renders a PNG in
background mode and returns timing, device, resolution, and output-size metrics.

---

## Network plots

### `plot_network` — 2-D graph

```python
from spatial_graph_algorithms.plot import plot_network

fig = plot_network(sg)

# Customise colours and style
fig = plot_network(sg, true_edge_color="#888888", false_edge_color="#e63946")

# Large graphs: control edge rendering
fig = plot_network(sg, edge_display="sample", max_edges=10_000)
fig = plot_network(sg, edge_display="none")   # nodes only

# Save directly
fig = plot_network(sg, save=True, output_dir="figures/", filename="graph.png")
```

Edge alpha and linewidth scale automatically with graph size — small graphs get
thicker, more opaque edges; large graphs get thinner ones, with false edges always
preserved before true edges are sampled.

`edge_display` options: `"auto"` (default), `"all"`, `"sample"`, `"none"`.

### `plot_network_3d` — 3-D graph

```python
from spatial_graph_algorithms.plot import plot_network_3d

fig = plot_network_3d(sg_3d)   # sg must have 3-D positions
```

---

## Reconstruction comparison plots

Both functions require `sg.positions` and `sg.reconstructed_positions` (i.e., run
`reconstruct()` first). Both apply **Procrustes alignment** to the reconstructed
layout before plotting so that rotation/reflection differences don't obscure quality.

### `plot_comparison` — angle-based colouring

Nodes are coloured by their angular position from the centroid in the original space,
using the same colour map in both panels. A good reconstruction shows the same colour
pattern on both sides.

```python
fig = plot_comparison(sg_rec)
fig = plot_comparison(sg_rec, cmap="plasma", node_size=12.0)
```

### `plot_provenance_comparison` — spatial pattern colouring

Same layout, but nodes are coloured by a spatial pattern applied to the original
coordinates. Useful when the angular colouring is ambiguous.

```python
fig = plot_provenance_comparison(sg_rec, pattern="grid")
fig = plot_provenance_comparison(sg_rec, pattern="rings")
fig = plot_provenance_comparison(sg_rec, pattern="quadrants")
fig = plot_provenance_comparison(sg_rec, pattern="checkerboard")
fig = plot_provenance_comparison(sg_rec, pattern="gradient")
```

---

## Structural diagnostic plots

```python
from spatial_graph_algorithms.plot import plot_edge_length_histogram, plot_degree_distribution

fig = plot_edge_length_histogram(sg)           # requires positions
fig = plot_edge_length_histogram(sg, bins=50, log_scale=True)

fig = plot_degree_distribution(sg)             # adjacency only — works on real data too
```

---

## Denoising evaluation plot

Three-panel figure: score vs edge length · ROC curve · Precision-Recall curve.
Panels 2 and 3 degrade gracefully to an explanatory message when ground-truth
`is_false` labels are not available.

```python
from spatial_graph_algorithms.denoise import score_edges
from spatial_graph_algorithms.plot import plot_denoising_evaluation

scores = score_edges(sg, method="jaccard")
fig = plot_denoising_evaluation(sg, scores, method="jaccard")
fig = plot_denoising_evaluation(sg, scores, method="jaccard", output_path="eval.png")
```

---

## Saving to disk

Every function that accepts `save=True` writes at 300 DPI with tight layout.
Default output directory is `.planning/artifacts/visualizations/` (controlled by
`DEFAULT_VISUALIZATION_DIR`).

To save a network and edge-length histogram together in one call:

```python
from spatial_graph_algorithms.plot import render_simulation_visualization_bundle

paths = render_simulation_visualization_bundle(sg, output_dir="figures/", prefix="run01")
# paths == {"network": Path("figures/run01_network.png"),
#           "edge_length_histogram": Path("figures/run01_edge_length_histogram.png")}
```

For 3-D graphs the bundle key is `"network_3d"` instead of `"network"`.

---

## Further reading

- Full API reference: [`docs/api/plot.md`](../../../../docs/api/plot.md)
- Module internals: [`docs/modules/plot.md`](../../../../docs/modules/plot.md)
- Pipeline overview: [`ARCHITECTURE.md`](../../../docs/architecture.md)
