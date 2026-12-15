from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import tempfile

import networkx as nx
import numpy as np
from scipy.sparse import issparse

from . import sysOps
from .optimOps import run_GSE


def run_gse(
    adjacency,
    dim: int = 2,
    inference_eignum: int = 25,
    final_eignum: int = 225,
    sub_num: int = 0,
    sub_size: int = 0,
    filter_criterion: float | None = None,
    n_workers: int | None = None,
    verbose: bool = True,
    return_mask: bool = False,
    weighted: bool = True,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Reconstruct node coordinates using GSE on a bipartite graph.

    Parameters
    ----------
    adjacency : scipy.sparse matrix or np.ndarray
        Symmetric adjacency matrix of shape ``(n, n)``.
        The graph must be bipartite; raises ValueError otherwise.
        Isolated nodes (no edges) are silently skipped; their rows in the
        output are filled with ``np.nan``.
    dim : int
        Target embedding dimensionality. Default is 2.
        Computational cost scales as O(N * dim^2).
    inference_eignum : int
        Number of eigenvectors used in initial computations. Must satisfy
        ``dim <= inference_eignum <= final_eignum``. Default is 25.
    final_eignum : int
        Total number of eigenvectors for the final embedding. Must be >=
        ``inference_eignum``. Higher values capture finer structure but
        increase memory and compute. Default is 225.
    sub_num : int
        Number of subsamples. 0 disables subsampling (recommended for
        small graphs, < 10k nodes). Default is 0.
    sub_size : int
        Size of each subsample. 0 disables subsampling. For large graphs
        (> 1M nodes) values around 50000 are recommended. Default is 0.
    filter_criterion : float, optional
        Percentile threshold (0–100) to filter out nodes based on
        connectivity. Removes nodes below this percentile, reducing noise.
        None disables filtering. Default is None.
    n_workers : int, optional
        Number of parallel CPU workers. Defaults to ``cpu_count - 1``.
    verbose : bool
        If False, suppresses GSE progress messages. Default is True.
    return_mask : bool
        If True, also return a boolean array of shape ``(n,)`` that is
        True for nodes that were actually embedded (i.e. not isolated).
        Default is False.
    weighted : bool
        If True (default), the values stored in ``adjacency`` are used as
        edge weights.  Heavier edges pull their endpoints closer together
        in the embedding.  If False, all edges are treated as having
        weight 1.0 regardless of the values in ``adjacency``.

    Returns
    -------
    coords : np.ndarray
        Float array of shape ``(n, dim)`` with reconstructed coordinates,
        in the same node order as the input adjacency matrix.
        Isolated nodes have ``np.nan`` in all dimensions.
    mask : np.ndarray of bool, only when ``return_mask=True``
        ``True`` for nodes that were embedded, ``False`` for isolated nodes.

    Raises
    ------
    ValueError
        If the graph is not bipartite, has no cross-partition edges, or
        ``inference_eignum > final_eignum``.
    """
    if inference_eignum > final_eignum:
        raise ValueError(
            f"inference_eignum ({inference_eignum}) must be <= "
            f"final_eignum ({final_eignum})."
        )

    if issparse(adjacency):
        G = nx.from_scipy_sparse_array(adjacency)
    else:
        G = nx.from_numpy_array(np.asarray(adjacency))

    if not nx.is_bipartite(G):
        raise ValueError(
            "GSE requires a bipartite graph. "
            "The provided adjacency matrix is not bipartite."
        )

    try:
        set_a, set_b = nx.bipartite.sets(G)
    except nx.AmbiguousSolution:
        # Disconnected graph: derive partition from 2-coloring
        color = nx.bipartite.color(G)
        set_a = {n for n, c in color.items() if c == 0}
        set_b = {n for n, c in color.items() if c == 1}

    # Restrict to nodes that actually appear in at least one edge so that
    # the indices written to link_assoc.txt are dense (no gaps).  Isolated
    # nodes are re-inserted as NaN rows after GSE finishes.
    if issparse(adjacency):
        coo = adjacency.tocoo()
        nodes_with_edges = set(coo.row) | set(coo.col)
    else:
        arr = np.asarray(adjacency)
        nodes_with_edges = set(np.where(arr.any(axis=0) | arr.any(axis=1))[0])

    sorted_a = [n for n in sorted(set_a) if n in nodes_with_edges]
    sorted_b = [n for n in sorted(set_b) if n in nodes_with_edges]
    idx_in_a = {node: i for i, node in enumerate(sorted_a)}
    idx_in_b = {node: j for j, node in enumerate(sorted_b)}

    if issparse(adjacency):
        edges = [
            (idx_in_a[u], idx_in_b[v], float(w) if weighted else 1.0)
            for u, v, w in zip(coo.row, coo.col, coo.data)
            if u in idx_in_a and v in idx_in_b
        ]
    else:
        edges = [
            (idx_in_a[u], idx_in_b[v], float(arr[u, v]) if weighted else 1.0)
            for u in sorted_a
            for v in sorted_b
            if arr[u, v] != 0
        ]

    if not edges:
        raise ValueError("No edges found between the two bipartite partitions.")

    workers = max(1, n_workers if n_workers is not None else mp.cpu_count() - 1)
    tmpdir = tempfile.mkdtemp()
    sysOps.verbose = verbose
    try:
        with open(os.path.join(tmpdir, "link_assoc.txt"), "w") as f:
            for i, j, w in edges:
                f.write(f"2,{i},{j},{w}\n")

        params = {
            "-path": [tmpdir],
            "-inference_eignum": [str(inference_eignum)],
            "-inference_dim": [str(dim)],
            "-final_eignum": [str(final_eignum)],
            "-sub_num": [str(sub_num)],
            "-sub_size": [str(sub_size)],
            "-ncpus": [str(workers)],
            "-exit_code": ["full"],
        }
        if filter_criterion is not None:
            params["-filter_criterion"] = [str(float(filter_criterion))]

        run_GSE("GSEoutput.txt", params)

        raw = np.loadtxt(
            os.path.join(tmpdir, "GSEoutput.txt"),
            delimiter=",",
            dtype=np.float64,
        )
        gse_coords = raw[:, 1 : dim + 1]

    finally:
        sysOps.verbose = True
        shutil.rmtree(tmpdir, ignore_errors=True)

    # Map GSE output rows back to original adjacency matrix node order.
    # Isolated nodes keep their NaN initialisation.
    n_nodes = adjacency.shape[0]
    coords = np.full((n_nodes, dim), np.nan)
    for i, orig in enumerate(sorted_a):
        coords[orig] = gse_coords[i]
    for j, orig in enumerate(sorted_b):
        coords[orig] = gse_coords[len(sorted_a) + j]

    if return_mask:
        return coords, ~np.isnan(coords).any(axis=1)
    return coords


__all__ = ["run_gse"]
