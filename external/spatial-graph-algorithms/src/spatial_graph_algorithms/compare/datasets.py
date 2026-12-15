"""Load experimental benchmark datasets for the comparison gym."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spatial_graph_algorithms.network import SpatialGraph, load_edge_list

EXPERIMENTAL_DATASETS: dict[str, str | list[str]] = {
    "mouse_embryo_bipartite": [
        "experimental/mouse_embryo_bipartite",
        "mouse_embryo_bipartite",
    ],
}


def list_experimental_datasets() -> list[str]:
    """List built-in experimental benchmark dataset names.

    Returns
    -------
    list of str
        Dataset names sorted alphabetically.

    Examples
    --------
    >>> "mouse_embryo_bipartite" in list_experimental_datasets()
    True
    """
    return sorted(EXPERIMENTAL_DATASETS)


def load_experimental_dataset(
    name: str,
    *,
    data_root: str | Path = "data",
) -> SpatialGraph:
    """Load an experimental graph and attach available ground-truth positions.

    Nodes absent from ``original_positions.csv`` receive NaN coordinates.
    :func:`spatial_graph_algorithms.metrics.evaluate` automatically excludes
    those rows from CPD/KNN computations.

    Parameters
    ----------
    name : str
        One of :func:`list_experimental_datasets`.
    data_root : str or Path
        Directory containing experimental dataset subdirectories. Default is
        ``"data"``.

    Returns
    -------
    SpatialGraph
        Loaded graph with partial ``positions`` attached and optional
        ``node_metadata`` for positioned nodes.

    Raises
    ------
    ValueError
        If *name* is unknown.
    FileNotFoundError
        If required dataset files are missing.

    Examples
    --------
    >>> load_experimental_dataset("unknown")  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ValueError: ...
    """
    if name not in EXPERIMENTAL_DATASETS:
        available = ", ".join(list_experimental_datasets())
        raise ValueError(f"Unknown experimental dataset {name!r}. Available: {available}.")

    root = _resolve_dataset_root(name, data_root=Path(data_root))
    edge_path = root / "edge_list.csv.gz"
    if not edge_path.exists():
        edge_path = root / "edge_list.csv"
    pos_path = root / "original_positions.csv"
    if not edge_path.exists():
        raise FileNotFoundError(f"Experimental edge list not found: {edge_path}")
    if not pos_path.exists():
        raise FileNotFoundError(f"Experimental positions file not found: {pos_path}")

    sg = load_edge_list(str(edge_path))
    pos_df = pd.read_csv(pos_path)
    node_id_col = _position_node_id_column(pos_df, path=pos_path)

    positions = np.full((sg.n_nodes, 2), np.nan, dtype=float)
    node_metadata = pd.DataFrame(index=range(sg.n_nodes))
    for _, row in pos_df.iterrows():
        node_id = row[node_id_col]
        if node_id not in sg.node_id_map:
            continue
        idx = int(sg.node_id_map[node_id])
        positions[idx, 0] = float(row["x"])
        positions[idx, 1] = float(row["y"])
        if "label" in pos_df.columns:
            node_metadata.loc[idx, "label"] = row.get("label")

    node_metadata["has_position"] = ~np.isnan(positions).any(axis=1)
    return sg.replace(positions=positions, node_metadata=node_metadata.reset_index(drop=True))


def _resolve_dataset_root(name: str, *, data_root: Path) -> Path:
    """Return the first existing dataset path for *name*."""
    raw_paths = EXPERIMENTAL_DATASETS[name]
    paths = raw_paths if isinstance(raw_paths, list) else [raw_paths]
    candidates = [data_root / path for path in paths]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _position_node_id_column(pos_df: pd.DataFrame, *, path: Path) -> str:
    """Return the node-id column used by a positions file."""
    for col in ("node_id", "node_ID"):
        if col in pos_df.columns and {"x", "y"}.issubset(pos_df.columns):
            return col
    raise ValueError(f"Positions file must contain node_id/node_ID, x, and y columns: {path}")


__all__ = ["EXPERIMENTAL_DATASETS", "list_experimental_datasets", "load_experimental_dataset"]
