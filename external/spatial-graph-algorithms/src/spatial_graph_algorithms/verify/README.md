# verify

End-to-end pipeline runner that generates a graph, runs analysis, optionally reconstructs
coordinates, and writes all artefacts to a timestamped directory in one call.

Use this module when you want a complete, reproducible snapshot of a simulation setup —
not for interactive exploration (use `metrics`, `reconstruct`, and `plot` directly for that).

---

## Quick start

```python
from spatial_graph_algorithms.verify import run_report, VerifyConfig

# Minimal — graph only, no reconstruction
out = run_report(
    simulation_kwargs=dict(n=500, mode="delaunay_corrected", false_edge_fraction=0.05, seed=42),
)
print(out["run_dir"])     # Path(".planning/artifacts/verification_runs/20260616_103045/")
print(out["run_id"])      # "20260616_103045"

# With reconstruction
out = run_report(
    simulation_kwargs=dict(n=500, mode="delaunay_corrected", seed=42),
    config=VerifyConfig(
        output_root="results/",
        run_id="experiment_01",
        reconstruct_methods=["mds", "strnd"],
    ),
)
```

---

## Public API

| Name | Description |
|---|---|
| `run_report(simulation_kwargs, config)` | Run the full pipeline; returns `{"run_id", "run_dir", "report_file"}` |
| `VerifyConfig` | Dataclass controlling output location and reconstruction options |

---

## `VerifyConfig`

```python
from spatial_graph_algorithms.verify import VerifyConfig

cfg = VerifyConfig(
    output_root="results/",               # root directory; a sub-dir is created per run
    run_id="my_run",                      # if None, uses UTC timestamp YYYYMMDD_HHMMSS
    prefix="verify",                      # filename prefix for generated plots
    reconstruct_methods=["mds", "strnd"], # empty list → skip reconstruction
)
```

| Field | Default | Description |
|---|---|---|
| `output_root` | `.planning/artifacts/verification_runs` | Root output directory |
| `run_id` | `None` (auto-timestamped) | Name of the subdirectory for this run |
| `prefix` | `"verify"` | Filename prefix for plots |
| `reconstruct_methods` | `[]` | Methods to reconstruct with; see `reconstruct` module for valid names |

---

## Output artefacts

All files are written to `output_root / run_id /`.

**Always written:**

| File | Contents |
|---|---|
| `report.csv` | Graph structure properties + shortest-path stats + false-edge stats (one row) |
| `degree_distribution.csv` | Per-degree counts and proportions |
| `run_parameters.csv` | The `simulation_kwargs` dict as a single row |
| `{prefix}_network.png` | 2-D graph layout (false edges highlighted red) |
| `{prefix}_edge_length_histogram.png` | Edge-length distribution |

For 3-D graphs the network plot is named `{prefix}_network_3d.png`.

**Written when `reconstruct_methods` is non-empty:**

| File | Contents |
|---|---|
| `reconstruction_quality.csv` | CPD, KNN, distortion per method |
| `comparison_{method}.png` | Original vs reconstructed side-by-side (2-D only) |

---

## Return value

```python
out = run_report(simulation_kwargs=..., config=cfg)

out["run_id"]       # str — run identifier
out["run_dir"]      # Path — directory where all files were written
out["report_file"]  # Path — path to report.csv
```

---

## Typical use cases

**Sanity-check a new simulation setup:**

```python
run_report(
    simulation_kwargs=dict(n=1000, mode="knn", k=6, shape="star", seed=0),
    config=VerifyConfig(run_id="knn_star_sanity"),
)
```

**Batch verification across modes:**

```python
from spatial_graph_algorithms.verify import run_report, VerifyConfig

for mode in ["delaunay_corrected", "knn", "epsilon"]:
    run_report(
        simulation_kwargs=dict(n=500, mode=mode, false_edge_fraction=0.05, seed=42),
        config=VerifyConfig(
            output_root="batch_results/",
            run_id=f"mode_{mode}",
            reconstruct_methods=["strnd"],
        ),
    )
```

**Note:** `run_report` always calls `generate()` internally — you cannot pass a pre-built
`SpatialGraph`. For workflows that reuse a graph across multiple steps, call `simulate`,
`reconstruct`, `metrics`, and `plot` directly.

---

## Module layout

```
verify/
├── __init__.py     — VerifyConfig, run_report (re-exports from submodules)
├── config.py       — VerifyConfig dataclass
└── run_report.py   — run_report() pipeline implementation
```

---

## Further reading

- Module internals: [`docs/modules/verify.md`](../../../../docs/modules/verify.md)
- Pipeline overview: [`ARCHITECTURE.md`](../../../docs/architecture.md)
- Workstation setup for real-data runs: [`.run_instructions/WORKSTATION_SETUP.md`](../../../../.run_instructions/WORKSTATION_SETUP.md)
