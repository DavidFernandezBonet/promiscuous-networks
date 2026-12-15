"""Simulation API for generating SpatialGraph instances.

The main entry point is :func:`generate`, which creates a synthetic spatial
graph from a point cloud using one of nine connectivity modes, with optional
false-edge injection for noise simulation.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import scipy.sparse

from spatial_graph_algorithms.network import SpatialGraph

from .false_edges import inject_false_edges
from .generation import generate_points, list_shapes
from .graphs import build_edges

SUPPORTED_MODES = {
    "knn",
    "epsilon",
    "epsilon-ball",
    "delaunay",
    "delaunay_corrected",
    "distance_decay",
    "knn_bipartite",
    "epsilon_bipartite",
    "diffusion_bipartite",
    "lattice",
}


def _validate_inputs(
    *,
    n: int,
    dim: int,
    shape: str,
    mode: str,
    k: int,
    epsilon: float,
    l_diff: float,
    false_edges_number: int | None,
    false_edge_fraction: float | None,
    false_edge_ratio: float | None,
    false_edges_fraction: float | None,
) -> None:
    if n <= 1:
        raise ValueError("n must be > 1")
    if dim not in {2, 3}:
        raise ValueError("dim must be 2 or 3")
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode '{mode}'")
    if k <= 0:
        raise ValueError("k must be > 0")
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")
    if l_diff <= 0:
        raise ValueError("l_diff must be > 0")
    provided = [
        false_edges_number is not None,
        false_edge_fraction is not None,
        false_edge_ratio is not None,
        false_edges_fraction is not None,
    ]
    if sum(provided) > 1:
        raise ValueError(
            "Provide only one of false_edges_number, false_edge_fraction, "
            "false_edge_ratio, or false_edges_fraction"
        )
    if false_edge_fraction is not None and (
        false_edge_fraction < 0 or false_edge_fraction >= 1
    ):
        raise ValueError("false_edge_fraction must satisfy 0 <= value < 1")
    if false_edge_ratio is not None and false_edge_ratio < 0:
        raise ValueError("false_edge_ratio must be >= 0")
    if false_edges_fraction is not None and false_edges_fraction < 0:
        raise ValueError("false_edges_fraction must be >= 0")
    if false_edges_number is not None and false_edges_number < 0:
        raise ValueError("false_edges_number must be >= 0")


def _edges_to_adjacency(n: int, edges: set[tuple[int, int]]) -> scipy.sparse.csr_matrix:
    if not edges:
        return scipy.sparse.csr_matrix((n, n), dtype=float)
    row = np.array([e[0] for e in edges] + [e[1] for e in edges], dtype=int)
    col = np.array([e[1] for e in edges] + [e[0] for e in edges], dtype=int)
    data = np.ones(len(row), dtype=float)
    return scipy.sparse.csr_matrix((data, (row, col)), shape=(n, n))


def generate(
    *,
    n: int = 1000,
    dim: int = 2,
    shape: str = "circle",
    mode: str = "delaunay_corrected",
    seed: int | None = None,
    scale: float = 1.0,
    image_path: str | None = None,
    k: int = 8,
    epsilon: float = 0.15,
    bipartite_ratio: int = 2,
    quantile_scale: float = 0.05,
    power_law_exp: float = 4.0,
    l_diff: float = 0.15,
    false_edges_number: int | None = None,
    false_edge_fraction: float | None = None,
    false_edge_ratio: float | None = None,
    false_edges_fraction: float | None = None,
) -> SpatialGraph:
    """Generate a simulated spatial graph and return it as a SpatialGraph.

    Points are sampled uniformly inside the chosen *shape*, then connected
    according to *mode*.  False (shortcut) edges can be injected to simulate
    the sequencing noise present in real spatial omics data.

    Parameters
    ----------
    n : int
        Number of nodes to generate.  Must be > 1.
    dim : int
        Spatial dimension.  Must be 2 or 3.
    shape : str
        Point-cloud geometry.  One of: ``"circle"``, ``"square"``,
        ``"sphere"``, ``"cube"``, ``"image"`` / ``"image_2d"``, or any
        name returned by :func:`list_shapes` (e.g. ``"star"``, ``"ring"``,
        ``"triangle"``).  Named shapes are 2-D only.
    mode : str
        Edge-construction rule.  Supported modes:

        - ``"delaunay_corrected"`` — Delaunay triangulation (recommended default)
        - ``"delaunay"`` — standard Delaunay
        - ``"knn"`` — *k* nearest neighbours
        - ``"epsilon"`` / ``"epsilon-ball"`` — epsilon-ball connectivity
        - ``"lattice"`` — regular grid
        - ``"distance_decay"`` — Gaussian-decay connection probability
        - ``"knn_bipartite"`` — *k*-NN on two disjoint node sets
        - ``"epsilon_bipartite"`` — epsilon-ball on two disjoint node sets
        - ``"diffusion_bipartite"`` — bipartite UEI-style model: a Gaussian
          diffusion kernel sets relative pairwise weight, globally rescaled
          to a target edge count and sampled with a Poisson draw per pair

    seed : int, optional
        Random seed for reproducible results.
    scale : float
        Characteristic length scale of the point cloud.  Default is 1.0.
    image_path : str, optional
        Path to a binary image for ``shape="image"``.  Black pixels are used
        as valid sampling regions.
    k : int
        Number of neighbours for ``knn`` and ``knn_bipartite`` modes.  For
        ``diffusion_bipartite``, the target *average* degree: the kernel
        weights are rescaled so their sum equals ``M = n * k`` before the
        Poisson draw, so ``k`` controls density independently of *l_diff*.
    epsilon : float
        Neighbourhood radius for ``epsilon`` and ``epsilon_bipartite`` modes.
    bipartite_ratio : int
        Ratio of the two node sets for bipartite modes (e.g. 2 → equal halves).
    quantile_scale : float
        Distance quantile used as the length-scale for ``distance_decay`` mode.
    power_law_exp : float
        Exponent controlling the steepness of the distance-decay kernel.
    l_diff : float
        Characteristic diffusion length scale for ``diffusion_bipartite``
        mode.  Shapes the spatial decay of relative connection weight
        (``exp(-distance^2 / l_diff^2)``); does not control the total edge
        count, which is set by *k* (see above).
    false_edges_number : int, optional
        Exact number of false (random long-range) edges to inject.  Mutually
        exclusive with all false-edge fraction/ratio parameters.
    false_edge_fraction : float, optional
        Preferred fraction parameter. Fraction of false edges among all final
        edges after injection: ``false / (true + false)``. Must satisfy
        ``0 <= false_edge_fraction < 1``. Mutually exclusive with
        *false_edges_number*, *false_edge_ratio*, and *false_edges_fraction*.
    false_edge_ratio : float, optional
        Ratio of injected false edges to existing true edges: ``false / true``.
        This is the old ``false_edges_fraction`` behavior under an explicit
        name. Mutually exclusive with the other false-edge count parameters.
    false_edges_fraction : float, optional
        Deprecated alias for *false_edge_ratio*. Use *false_edge_fraction* for
        false-edge share of the final graph, or *false_edge_ratio* for
        false-edge count relative to true edges.

    Returns
    -------
    SpatialGraph
        A new graph with *positions*, *adjacency_matrix*, *node_metadata*, and
        *edge_metadata* populated.  ``edge_metadata["is_false"]`` is a boolean
        column marking injected edges.

    Raises
    ------
    ValueError
        If *n* ≤ 1, *dim* not in {2, 3}, *mode* is unsupported, *k* ≤ 0,
        *epsilon* ≤ 0, more than one false-edge count parameter is provided, or
        a false-edge parameter is outside its valid range.

    Examples
    --------
    Minimal usage:

    >>> from spatial_graph_algorithms.simulate import generate
    >>> sg = generate(n=500, seed=42)

    With false-edge noise:

    >>> sg = generate(n=500, mode="knn", k=6, false_edge_fraction=0.05, seed=42)
    >>> sg.edge_metadata["is_false"].sum()
    # number of injected false edges
    """
    _validate_inputs(
        n=n,
        dim=dim,
        shape=shape,
        mode=mode,
        k=k,
        epsilon=epsilon,
        l_diff=l_diff,
        false_edges_number=false_edges_number,
        false_edge_fraction=false_edge_fraction,
        false_edge_ratio=false_edge_ratio,
        false_edges_fraction=false_edges_fraction,
    )
    if false_edges_fraction is not None:
        warnings.warn(
            "false_edges_fraction is deprecated and means false / true. "
            "Use false_edge_ratio for false / true, or false_edge_fraction "
            "for false / total.",
            DeprecationWarning,
            stacklevel=2,
        )

    rng = np.random.default_rng(seed)

    positions = generate_points(
        n=n,
        dim=dim,
        shape=shape,
        rng=rng,
        scale=scale,
        image_path=image_path,
    )

    edges = build_edges(
        positions=positions,
        mode=mode,
        k=k,
        epsilon=epsilon,
        bipartite_ratio=bipartite_ratio,
        quantile_scale=quantile_scale,
        power_law_exp=power_law_exp,
        l_diff=l_diff,
        rng=rng,
        dim=dim,
    )

    is_bipartite = "bipartite" in mode
    all_edges, false_edges, requested_false = inject_false_edges(
        edges,
        n_nodes=len(positions),
        is_bipartite=is_bipartite,
        bipartite_ratio=bipartite_ratio,
        false_edges_number=false_edges_number,
        false_edge_fraction=false_edge_fraction,
        false_edge_ratio=false_edge_ratio,
        false_edges_fraction=false_edges_fraction,
        rng=rng,
    )

    adjacency = _edges_to_adjacency(len(positions), all_edges)

    edge_df = pd.DataFrame(sorted(all_edges), columns=["source", "target"])
    edge_df["edge_id"] = np.arange(len(edge_df), dtype=int)
    edge_df["is_false"] = edge_df.apply(
        lambda r: (int(r["source"]), int(r["target"])) in false_edges,
        axis=1,
    )

    node_df = pd.DataFrame({"node_id": np.arange(len(positions), dtype=int)})
    node_df.attrs["simulation"] = {
        "seed": seed,
        "shape": shape,
        "mode": mode,
        "n": int(n),
        "dim": int(dim),
        "k": int(k),
        "epsilon": float(epsilon),
        "requested_false_edges": int(requested_false),
        "false_edge_fraction": None
        if len(all_edges) == 0
        else float(len(false_edges) / len(all_edges)),
        "false_edge_ratio": None
        if (len(all_edges) - len(false_edges)) == 0
        else float(len(false_edges) / (len(all_edges) - len(false_edges))),
        "false_edge_parameter": (
            "false_edges_number"
            if false_edges_number is not None
            else "false_edge_fraction"
            if false_edge_fraction is not None
            else "false_edge_ratio"
            if false_edge_ratio is not None
            else "false_edges_fraction"
            if false_edges_fraction is not None
            else None
        ),
        "is_bipartite": bool(is_bipartite),
    }

    return SpatialGraph(
        adjacency_matrix=adjacency,
        positions=positions,
        node_metadata=node_df,
        edge_metadata=edge_df,
        keep_lcc=False,
    )


__all__ = ["generate", "list_shapes"]
