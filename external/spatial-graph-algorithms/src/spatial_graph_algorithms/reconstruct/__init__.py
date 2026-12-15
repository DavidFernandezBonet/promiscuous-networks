"""Spatial coordinate reconstruction from graph topology.

Given only the edge structure, these methods recover 2-D or 3-D node
coordinates that approximate the original spatial layout.

Available methods
-----------------
mds
    Classical MDS on all-pairs shortest-path distances.
strnd
    Node2Vec graph embeddings (pecanpy PreComp) reduced by UMAP.
    Exact port of the NSC pipeline.
landmark_mds
    Landmark shortest-path MDS with triangulation.
gse
    Graph Spectral Embedding.  Bipartite graphs only.
    Requires the ``[gse]`` extras.
quantum_interferometry
    Quantum interferometry reconstruction. Bipartite graphs only.
"""

from __future__ import annotations

from typing import Any

from spatial_graph_algorithms.network import SpatialGraph

from .mds import run_mds


def reconstruct(
    sg: SpatialGraph,
    method: str = "mds",
    dim: int = 2,
    seed: int | None = None,
    **kwargs: Any,
) -> SpatialGraph:
    """Reconstruct node coordinates from graph topology.

    Returns a copy of *sg* with
    :attr:`~spatial_graph_algorithms.network.SpatialGraph.reconstructed_positions`
    set. The original *sg* is never modified.

    Parameters
    ----------
    sg : SpatialGraph
        Input graph.  Only the adjacency matrix is used; positions are not
        required (they are used only for quality evaluation afterwards).
    method : str
        Reconstruction algorithm.  One of:

        - ``"mds"`` — Metric MDS on shortest-path distances.  Fast; no extra
          dependencies.
        - ``"strnd"`` — Node2Vec (pecanpy) embeddings → UMAP.  Higher quality;
          included in the base install.
        - ``"landmark_mds"`` — Landmark shortest-path MDS. Requires
          ``n_landmarks``.
        - ``"gse"`` — Graph Spectral Embedding.  Bipartite graphs only;
          requires ``pip install "spatial_graph_algorithms[gse]"``.
        - ``"quantum_interferometry"`` — Quantum interferometry reconstruction.
            Bipartite graphs only.

    dim : int
        Target number of output dimensions (2 or 3).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    SpatialGraph
        Deep copy of *sg* with *reconstructed_positions* of shape
        ``(n_nodes, dim)``.

    Raises
    ------
    ValueError
        If *method* is not one of the supported values.

    Examples
    --------
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.reconstruct import reconstruct
    >>> sg = generate(n=300, seed=42)
    >>> sg_rec = reconstruct(sg, method="mds", dim=2, seed=42)
    >>> sg_rec.reconstructed_positions.shape
    (300, 2)
    """
    method = method.lower()
    if method == "mds":
        coords = run_mds(sg.adjacency_matrix, dim=dim, random_state=seed)
    elif method == "strnd":
        from .strnd import run_strnd

        coords = run_strnd(sg.adjacency_matrix, dim=dim, random_state=seed)
    elif method == "landmark_mds":
        from .landmark_mds import run_landmark_mds

        coords = run_landmark_mds(
            sg.adjacency_matrix, dim=dim, random_state=seed, **kwargs
        )
    elif method == "gse":
        from .gse import run_gse

        coords = run_gse(sg.adjacency_matrix, dim=dim, **kwargs)
    elif method == "quantum_interferometry":
        from .quantum_interferometry import run_quantum_interferometry

        coords = run_quantum_interferometry(
            sg.graph,
            dim=dim,
            random_state=seed,
            **kwargs,
        )

    else:
        raise ValueError(f"Unsupported reconstruction method '{method}'")

    sg2 = sg.copy()
    sg2.reconstructed_positions = coords
    return sg2


__all__ = ["reconstruct"]
