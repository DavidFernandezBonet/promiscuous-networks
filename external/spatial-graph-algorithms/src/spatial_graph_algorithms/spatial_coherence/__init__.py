"""Spectral spatial coherence analysis for graph topology."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse
import scipy.sparse.csgraph

from spatial_graph_algorithms.network import SpatialGraph

# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


def score(
    sg: SpatialGraph,
    *,
    dim: int = 2,
    n_eigenvalues: int | str = 5,
    plot: bool = False,
    output_dir: str | Path | None = None,
) -> dict:
    """Compute the exact Gram-matrix spectral coherence score from graph topology.

    The graph adjacency is converted to all-pairs shortest-path distances.
    Squared distances are double-centered into a classical MDS Gram matrix,
    whose eigenvalue spectrum measures how strongly the topology concentrates
    in a low-dimensional Euclidean structure.

    **When to use:** graphs up to ~2 000 nodes, or any time an exact and
    comparable result is needed.  Runtime is O(n²) memory and O(n³) compute.

    Parameters
    ----------
    sg : SpatialGraph
        Input graph. Only :attr:`~spatial_graph_algorithms.network.SpatialGraph.adjacency_matrix`
        is used.
    dim : int
        Expected spatial dimension. Default is 2.
    n_eigenvalues : int or "all"
        Number of leading positive eigenvalue contributions to return.
        Must be at least ``dim + 1`` when an integer is given. Pass ``"all"``
        to return contributions for every positive eigenvalue. Default is 5.
    plot : bool
        If ``True``, write a diagnostic eigenvalue contribution plot.
        Default is ``False``.
    output_dir : str or Path, optional
        Directory for diagnostic plots. Required when ``plot=True``.

    Returns
    -------
    dict
        Keys: ``n_nodes``, ``dim``, ``n_eigenvalues``, ``n_positive_eigenvalues``,
        ``spectral_score``, ``cumulative_variance_dim``, ``spectral_gap``,
        ``mean_dim_gap_score``, ``negative_eigenvalue_ratio``,
        ``eigenvalue_contributions``, ``eigenvalue_contribution_by_rank``,
        ``spectrum`` (DataFrame).

    Raises
    ------
    ValueError
        If parameters are invalid, the graph has no finite pairwise distances,
        or too few positive eigenvalues exist to compute the requested score.

    Examples
    --------
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.spatial_coherence import score
    >>> sg = generate(n=80, mode="knn", k=6, seed=0)
    >>> result = score(sg, dim=2)
    >>> 0.0 <= result["spectral_score"] <= 1.0
    True
    """
    _validate_score_inputs(dim=dim, n_eigenvalues=n_eigenvalues, plot=plot, output_dir=output_dir)

    distances = _shortest_path_distances(sg)
    eigenvalues = _gram_eigenvalues(distances)
    metrics = _spectral_metrics_from_eigenvalues(eigenvalues, dim=dim, n_eigenvalues=n_eigenvalues)

    result = {
        "n_nodes": int(sg.adjacency_matrix.shape[0]),
        "dim": int(dim),
        "n_eigenvalues": n_eigenvalues,
        **metrics,
    }

    if plot:
        result["plot_path"] = str(
            _plot_eigenvalue_contributions(
                spectrum=metrics["spectrum"],
                dim=dim,
                spectral_gap=metrics["spectral_gap"],
                output_dir=Path(output_dir),
            )
        )

    return result


def score_fast(
    sg: SpatialGraph,
    *,
    dim: int = 2,
    n_eigenvalues: int | str = 5,
    sample_size: int = 500,
    n_samples: int = 1,
    seed: int | None = None,
) -> dict:
    """Approximate spectral coherence by running the exact score on BFS subgraphs.

    Extracts one or more connected subgraphs of ``sample_size`` nodes via
    breadth-first search from random start nodes, then runs the exact spectral
    score on each subgraph. When ``n_samples > 1``, scalar metrics are
    aggregated as mean ± std across samples.

    When ``sample_size >= n_nodes`` no subsampling occurs and the result is
    identical to :func:`score`.

    **When to use:** graphs too large for :func:`score` (n > 2 000), when a
    coarse directional signal is acceptable, or when an uncertainty estimate
    via ``spectral_score_std`` is useful.

    ---

    **Limitations and failure modes**

    This function has two well-characterised systematic biases that arise from
    the BFS subgraph boundary:

    *1. Clean graphs — biased low.*
    Nodes on the BFS boundary lose some of their neighbours (those outside the
    subgraph). Their shortest-path distances to other boundary nodes are
    inflated (they can no longer route through the excluded region), which
    flattens the eigenvalue spectrum. The score is typically **0.02–0.05
    below** :func:`score` for ``sample_size / n ≈ 0.3``.

    *2. Noisy graphs (false edges) — biased high.*
    False edges in spatial graphs are usually long-range shortcuts connecting
    distant parts of the graph. Many of these cross the BFS boundary and are
    excluded from the subgraph, so the subgraph looks *cleaner* than the full
    graph. The score is typically **above** :func:`score` by 0.05–0.20 in the
    noisy regime.

    These biases push in **opposite directions**, which has two consequences:

    - The apparent drop from clean to noisy is **amplified** — useful for
      coarse binary detection ("is this graph clean or noisy?").
    - **Fine-grained comparison within the noisy regime is unreliable.**
      A graph with 5% false edges and one with 15% false edges may yield
      similar ``score_fast`` values even though :func:`score` clearly
      separates them.

    *What increasing* ``n_samples`` *does (and does not) fix.*
    More samples reduce **variance** (the std-of-mean shrinks as 1/√n_samples).
    They do **not** reduce **bias** — the mean stays biased in the directions
    described above regardless of how many subgraphs are drawn.

    *Large* ``sample_size`` *does not monotonically improve accuracy.*
    A subgraph covering 50% of the graph has more boundary nodes in absolute
    terms than one covering 20%, so accuracy does not improve monotonically
    with ``sample_size``.

    ---

    **Where it succeeds**

    - Coarse detection of severe noise: the clean-vs-noisy gap is large and
      reliably detected.
    - Relative ranking **within** the clean regime (e.g., comparing different
      graph construction modes, all with zero false edges).
    - Uncertainty estimation: ``spectral_score_std`` across samples reflects
      how much the local graph structure varies across the graph.
    - Ultra-large graphs (n > 50 000) where even O(n·m) APSP is too slow;
      ``score_fast`` runs on a fixed-size subgraph regardless of n.

    Parameters
    ----------
    sg : SpatialGraph
        Input graph.
    dim : int
        Expected spatial dimension. Default is 2.
    n_eigenvalues : int or "all"
        Number of leading positive eigenvalue contributions to return.
        Must be at least ``dim + 1`` when an integer is given. Default is 5.
    sample_size : int
        Number of nodes in each BFS subgraph. Must be >= ``dim + 2``.
        Default is 500.
    n_samples : int
        Number of independent BFS subgraphs to draw and average. Must be >= 1.
        Default is 1.
    seed : int, optional
        Random seed for start-node selection. Ensures reproducibility.

    Returns
    -------
    dict
        For ``n_samples == 1``: same keys as :func:`score` plus
        ``n_nodes_full``, ``sample_size``, ``n_samples``, and
        ``{key}_mean`` / ``{key}_std`` aliases for every scalar metric
        (std = 0 for single sample).

        For ``n_samples > 1``: ``{key}_mean``, ``{key}_std``,
        ``{key}_samples`` for each scalar metric key, plus a convenience
        ``spectral_score`` alias equal to ``spectral_score_mean``.
        Non-scalar fields (``spectrum``, ``eigenvalue_contributions``,
        ``eigenvalue_contribution_by_rank``) come from the last sample.

    Raises
    ------
    ValueError
        If parameters are invalid.

    Examples
    --------
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.spatial_coherence import score_fast
    >>> sg = generate(n=300, mode="knn", k=6, seed=0)
    >>> result = score_fast(sg, dim=2, sample_size=150, seed=42)
    >>> 0.0 <= result["spectral_score"] <= 1.0
    True
    >>> result = score_fast(sg, dim=2, sample_size=100, n_samples=5, seed=42)
    >>> "spectral_score_mean" in result
    True
    """
    _validate_score_inputs(dim=dim, n_eigenvalues=n_eigenvalues, plot=False, output_dir=None)
    if not isinstance(sample_size, int) or sample_size < dim + 2:
        raise ValueError(
            f"sample_size must be an integer >= dim + 2 ({dim + 2}), got {sample_size}"
        )
    if not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")

    rng = np.random.default_rng(seed)
    adjacency = sg.adjacency_matrix
    n_nodes = int(adjacency.shape[0])

    _scalar_keys = [
        "spectral_score", "cumulative_variance_dim", "spectral_gap",
        "mean_dim_gap_score", "negative_eigenvalue_ratio", "n_positive_eigenvalues",
    ]

    if n_samples == 1:
        start = int(rng.integers(0, n_nodes))
        sub = _bfs_subgraph(adjacency, sample_size, start)
        distances = _sp_distances_from_adjacency(sub)
        eigenvalues = _gram_eigenvalues(distances)
        metrics = _spectral_metrics_from_eigenvalues(
            eigenvalues, dim=dim, n_eigenvalues=n_eigenvalues
        )
        scalar_aliases = {f"{k}_mean": float(metrics[k]) for k in _scalar_keys if k in metrics}
        scalar_aliases.update({f"{k}_std": 0.0 for k in _scalar_keys})
        return {
            "n_nodes": int(sub.shape[0]),
            "n_nodes_full": n_nodes,
            "dim": int(dim),
            "n_eigenvalues": n_eigenvalues,
            "sample_size": sample_size,
            "n_samples": 1,
            **metrics,
            **scalar_aliases,
        }

    buckets: dict[str, list[float]] = {k: [] for k in _scalar_keys}
    last_metrics: dict | None = None

    for _ in range(n_samples):
        start = int(rng.integers(0, n_nodes))
        sub = _bfs_subgraph(adjacency, sample_size, start)
        distances = _sp_distances_from_adjacency(sub)
        eigenvalues = _gram_eigenvalues(distances)
        m = _spectral_metrics_from_eigenvalues(
            eigenvalues, dim=dim, n_eigenvalues=n_eigenvalues
        )
        last_metrics = m
        for k in _scalar_keys:
            if k in m:
                buckets[k].append(float(m[k]))

    result: dict = {}
    for k, vals in buckets.items():
        arr = np.array(vals, dtype=float)
        result[f"{k}_mean"] = float(np.mean(arr))
        result[f"{k}_std"] = float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)
        result[f"{k}_samples"] = [float(v) for v in arr]

    result["spectral_score"] = result["spectral_score_mean"]

    if last_metrics is not None:
        result["spectrum"] = last_metrics["spectrum"]
        result["eigenvalue_contributions"] = last_metrics["eigenvalue_contributions"]
        result["eigenvalue_contribution_by_rank"] = last_metrics["eigenvalue_contribution_by_rank"]

    result["n_nodes"] = min(sample_size, n_nodes)
    result["n_nodes_full"] = n_nodes
    result["dim"] = int(dim)
    result["n_eigenvalues"] = n_eigenvalues
    result["sample_size"] = sample_size
    result["n_samples"] = n_samples
    return result


# ------------------------------------------------------------------
# Validation
# ------------------------------------------------------------------


def _validate_score_inputs(
    *,
    dim: int,
    n_eigenvalues: int | str,
    plot: bool,
    output_dir: str | Path | None,
) -> None:
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if n_eigenvalues == "all":
        pass
    elif not isinstance(n_eigenvalues, int):
        raise ValueError("n_eigenvalues must be an integer or 'all'")
    elif n_eigenvalues < dim + 1:
        raise ValueError(
            f"n_eigenvalues must be at least dim + 1 ({dim + 1}), got {n_eigenvalues}"
        )
    if plot and output_dir is None:
        raise ValueError("output_dir is required when plot=True")


# ------------------------------------------------------------------
# Core spectral computation
# ------------------------------------------------------------------


def _spectral_metrics_from_eigenvalues(
    eigenvalues: np.ndarray,
    *,
    dim: int,
    n_eigenvalues: int | str,
) -> dict:
    """Return spectral coherence metrics from a pre-computed eigenvalue array."""
    positive = eigenvalues[eigenvalues > 0]

    if len(positive) < dim + 1:
        raise ValueError(
            "at least dim + 1 positive eigenvalues are required to compute "
            f"the spectral gap (dim={dim}, positive={len(positive)})"
        )

    n_selected = len(positive) if n_eigenvalues == "all" else int(n_eigenvalues)
    positive_for_table = positive[:n_selected]
    spectrum = _spectrum_dataframe(positive_for_table)
    contributions = spectrum["contribution"].to_numpy()
    cumulative = spectrum["cumulative_contribution"].to_numpy()

    spectral_score = float(cumulative[dim - 1])
    spectral_gap = _relative_gap(contributions[dim - 1], contributions[dim])
    mean_dim_gap_score = _relative_gap(float(np.mean(contributions[:dim])), contributions[dim])
    negative_ratio = _negative_eigenvalue_ratio(eigenvalues)
    contribution_by_rank = {
        f"eigenvalue_{rank}_contribution": float(contribution)
        for rank, contribution in zip(spectrum["rank"], spectrum["contribution"])
    }

    return {
        "n_positive_eigenvalues": int(len(positive)),
        "eigenvalue_contributions": [float(v) for v in contributions],
        "eigenvalue_contribution_by_rank": contribution_by_rank,
        "spectral_score": spectral_score,
        "cumulative_variance_dim": spectral_score,
        "spectral_gap": spectral_gap,
        "mean_dim_gap_score": mean_dim_gap_score,
        "negative_eigenvalue_ratio": negative_ratio,
        "spectrum": spectrum,
    }


# ------------------------------------------------------------------
# Distance and subgraph helpers
# ------------------------------------------------------------------


def _shortest_path_distances(sg: SpatialGraph) -> np.ndarray:
    """Compute finite all-pairs shortest-path distances for a SpatialGraph."""
    return _sp_distances_from_adjacency(sg.adjacency_matrix)


def _sp_distances_from_adjacency(adjacency: scipy.sparse.spmatrix) -> np.ndarray:
    """Compute finite all-pairs shortest-path distances from a sparse adjacency matrix."""
    n_nodes = adjacency.shape[0]
    if n_nodes < 2:
        raise ValueError("at least two nodes are required to score spatial coherence")
    if adjacency.nnz == 0:
        raise ValueError("graph has no edges; shortest-path distances are undefined")

    distances = np.asarray(
        scipy.sparse.csgraph.shortest_path(adjacency, directed=False, unweighted=True),
        dtype=float,
    )

    finite_offdiag = distances[np.isfinite(distances) & (distances > 0)]
    if finite_offdiag.size == 0:
        raise ValueError("graph has no finite off-diagonal shortest-path distances")

    replacement = 2.0 * float(np.max(finite_offdiag))
    distances = np.where(np.isfinite(distances), distances, replacement)
    np.fill_diagonal(distances, 0.0)
    return distances


def _bfs_subgraph(
    adjacency: scipy.sparse.spmatrix,
    sample_size: int,
    start_node: int,
) -> scipy.sparse.csr_matrix:
    """Return an induced subgraph of up to sample_size nodes via BFS."""
    n = adjacency.shape[0]
    if n <= sample_size:
        return adjacency.tocsr()
    order = scipy.sparse.csgraph.breadth_first_order(
        adjacency, i_start=start_node, directed=False, return_predecessors=False
    )
    nodes = order[:sample_size]
    return adjacency[nodes][:, nodes].tocsr()


def _gram_eigenvalues(distances: np.ndarray) -> np.ndarray:
    """Return descending eigenvalues of the double-centered distance Gram matrix."""
    squared = distances * distances
    gram = -0.5 * _double_center(squared)
    eigenvalues = np.linalg.eigvalsh(gram)
    return eigenvalues[::-1]


def _double_center(matrix: np.ndarray) -> np.ndarray:
    """Double-center a square matrix without forming the centering matrix."""
    row_mean = matrix.mean(axis=1, keepdims=True)
    col_mean = matrix.mean(axis=0, keepdims=True)
    grand_mean = matrix.mean()
    return matrix - row_mean - col_mean + grand_mean


def _spectrum_dataframe(positive_eigenvalues: np.ndarray) -> pd.DataFrame:
    total = float(np.sum(positive_eigenvalues))
    if total <= 0.0:
        raise ValueError("positive eigenvalue mass must be greater than zero")
    contributions = positive_eigenvalues / total
    return pd.DataFrame(
        {
            "rank": np.arange(1, len(positive_eigenvalues) + 1, dtype=int),
            "eigenvalue": positive_eigenvalues.astype(float),
            "contribution": contributions.astype(float),
            "cumulative_contribution": np.cumsum(contributions).astype(float),
        }
    )


def _relative_gap(before: float, after: float) -> float:
    if abs(before) < 1e-12:
        return 0.0
    return float((before - after) / before)


def _negative_eigenvalue_ratio(eigenvalues: np.ndarray) -> float:
    positive_mass = float(np.sum(eigenvalues[eigenvalues > 0]))
    if positive_mass <= 0.0:
        return float("inf")
    negative_mass = float(np.sum(np.abs(eigenvalues[eigenvalues < 0])))
    return negative_mass / positive_mass


# ------------------------------------------------------------------
# Plots
# ------------------------------------------------------------------


def _plot_eigenvalue_contributions(
    *,
    spectrum: pd.DataFrame,
    dim: int,
    spectral_gap: float,
    output_dir: Path,
) -> Path:
    """Write a diagnostic eigenvalue contribution plot."""
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "spatial_coherence_eigenvalue_contributions.png"

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ranks = spectrum["rank"].to_numpy()
    contributions = spectrum["contribution"].to_numpy()
    cumulative = spectrum["cumulative_contribution"].to_numpy()

    ax.bar(ranks, contributions, alpha=0.75, color="#009ADE", label="Individual")
    ax.plot(ranks, cumulative, "-o", color="#D55E00", label="Cumulative")
    ax.axvline(dim, color="#009E73", linestyle="--", label=f"dim={dim}")
    ax.set_xlabel("Eigenvalue rank")
    ax.set_ylabel("Variance contribution")
    ax.set_xticks(ranks)
    ax.set_ylim(0.0, 1.05)
    ax.legend(title=f"spectral gap={spectral_gap:.3f}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


__all__ = ["score", "score_fast"]
