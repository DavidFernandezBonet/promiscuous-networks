"""Read and write materialized benchmark graphs for the comparison gym."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse

from spatial_graph_algorithms.network import SpatialGraph


def save_benchmark_graph(
    sg: SpatialGraph,
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save a benchmark graph as inspectable array, table, and JSON files.

    Parameters
    ----------
    sg : SpatialGraph
        Graph instance to save.
    path : str or Path
        Destination directory. It is created when missing.
    metadata : dict, optional
        Extra graph-level metadata written to ``metadata.json``.

    Returns
    -------
    None

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.compare.benchmark_io import save_benchmark_graph
    >>> with TemporaryDirectory() as tmp:
    ...     save_benchmark_graph(generate(n=20, seed=0), tmp)
    """
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)

    scipy.sparse.save_npz(out / "adjacency.npz", sg.adjacency_matrix)
    _save_array(out / "positions.npy", sg.positions)
    _save_array(out / "reconstructed_positions.npy", sg.reconstructed_positions)
    _save_frame(out / "edge_metadata.csv", sg.edge_metadata)
    _save_frame(out / "node_metadata.csv", sg.node_metadata)

    payload = dict(metadata or {})
    payload["n_nodes"] = int(sg.n_nodes)
    payload["n_edges"] = int(sg.n_edges)
    payload["node_id_map"] = _jsonable_mapping(sg.node_id_map)
    payload["source_indices"] = (
        None if sg.source_indices is None else sg.source_indices.astype(int).tolist()
    )
    (out / "metadata.json").write_text(json.dumps(payload, indent=2, sort_keys=True))


def load_benchmark_graph(path: str | Path) -> SpatialGraph:
    """Load a benchmark graph saved by :func:`save_benchmark_graph`.

    Parameters
    ----------
    path : str or Path
        Benchmark graph directory.

    Returns
    -------
    SpatialGraph
        Materialized graph with adjacency, positions, and metadata restored.

    Raises
    ------
    FileNotFoundError
        If the directory or required adjacency file does not exist.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.compare.benchmark_io import (
    ...     load_benchmark_graph, save_benchmark_graph,
    ... )
    >>> with TemporaryDirectory() as tmp:
    ...     save_benchmark_graph(generate(n=20, seed=0), tmp)
    ...     sg = load_benchmark_graph(tmp)
    >>> sg.n_nodes
    20
    """
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"Benchmark graph directory not found: {root}")
    adj_path = root / "adjacency.npz"
    if not adj_path.exists():
        raise FileNotFoundError(f"Benchmark adjacency file not found: {adj_path}")

    metadata = _read_json(root / "metadata.json")
    return SpatialGraph(
        adjacency_matrix=scipy.sparse.load_npz(adj_path).tocsr(),
        positions=_load_array(root / "positions.npy"),
        reconstructed_positions=_load_array(root / "reconstructed_positions.npy"),
        edge_metadata=_load_frame(root / "edge_metadata.csv"),
        node_metadata=_load_frame(root / "node_metadata.csv"),
        node_id_map=_restore_mapping(metadata.get("node_id_map")),
        source_indices=_restore_array(metadata.get("source_indices")),
        keep_lcc=False,
    )


def graph_difficulty_metadata(sg: SpatialGraph) -> dict[str, float | int | None]:
    """Compute false-edge burden metadata for a benchmark graph.

    Parameters
    ----------
    sg : SpatialGraph
        Graph with optional ``edge_metadata["is_false"]`` labels.

    Returns
    -------
    dict
        Edge counts and false-edge ratios. Values are ``None`` when false-edge
        labels are unavailable.

    Examples
    --------
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.compare.benchmark_io import graph_difficulty_metadata
    >>> meta = graph_difficulty_metadata(generate(n=50, false_edge_fraction=0.1, seed=0))
    >>> "n_false_edges" in meta
    True
    """
    if sg.edge_metadata is None or "is_false" not in sg.edge_metadata.columns:
        return {
            "n_true_edges": None,
            "n_false_edges": None,
            "true_false_edge_ratio": None,
            "false_edge_ratio": None,
            "false_edge_fraction": None,
            "false_edge_rate_of_total": None,
        }

    is_false = sg.edge_metadata["is_false"].astype(bool)
    n_false = int(is_false.sum())
    n_total = int(len(is_false))
    n_true = n_total - n_false
    return {
        "n_true_edges": n_true,
        "n_false_edges": n_false,
        "true_false_edge_ratio": None if n_false == 0 else float(n_true / n_false),
        "false_edge_ratio": None if n_true == 0 else float(n_false / n_true),
        "false_edge_fraction": None if n_total == 0 else float(n_false / n_total),
        "false_edge_rate_of_total": None if n_total == 0 else float(n_false / n_total),
    }


def _save_array(path: Path, value: np.ndarray | None) -> None:
    if value is not None:
        np.save(path, value)


def _load_array(path: Path) -> np.ndarray | None:
    return np.load(path) if path.exists() else None


def _save_frame(path: Path, value: pd.DataFrame | None) -> None:
    if value is not None:
        value.to_csv(path, index=False)


def _load_frame(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _jsonable_mapping(mapping: dict[Any, int] | None) -> list[dict[str, Any]] | None:
    if mapping is None:
        return None
    return [{"key": key, "value": int(value)} for key, value in mapping.items()]


def _restore_mapping(value: Any) -> dict[Any, int] | None:
    if value is None:
        return None
    return {item["key"]: int(item["value"]) for item in value}


def _restore_array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    return np.asarray(value, dtype=np.intp)


__all__ = ["graph_difficulty_metadata", "load_benchmark_graph", "save_benchmark_graph"]
