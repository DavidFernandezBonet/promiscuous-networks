"""Network visualization helpers for SpatialGraph objects."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from spatial_graph_algorithms.network import SpatialGraph

DEFAULT_VISUALIZATION_DIR = Path(".planning/artifacts/visualizations")
EdgeDisplay = Literal["auto", "all", "sample", "none"]


@dataclass(frozen=True)
class NetworkPlotStyle:
    """Resolved network plot styling and edge budget."""

    edge_display: EdgeDisplay
    max_edges: int
    node_size: float
    true_edge_alpha: float
    true_edge_linewidth: float
    false_edge_alpha: float
    false_edge_linewidth: float
    node_alpha: float
    rasterized: bool


def _maybe_save(fig: Figure, output_path: str | Path | None) -> None:
    if output_path is None:
        return
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")


def _extract_unique_edges(sg: SpatialGraph) -> np.ndarray:
    coo = sg.adjacency_matrix.tocoo()
    mask = coo.row < coo.col
    return np.column_stack([coo.row[mask], coo.col[mask]])


def _false_edge_set(sg: SpatialGraph) -> set[tuple[int, int]]:
    false_edge_set = set()
    required = {"source", "target", "is_false"}
    if sg.edge_metadata is not None and required.issubset(sg.edge_metadata.columns):
        false_rows = sg.edge_metadata[sg.edge_metadata["is_false"] == True]  # noqa: E712
        false_edge_set = {
            (int(min(s, t)), int(max(s, t)))
            for s, t in false_rows[["source", "target"]].to_numpy()
        }
    return false_edge_set


def _resolve_network_plot_style(
    n_nodes: int,
    n_edges: int,
    *,
    edge_display: EdgeDisplay = "auto",
    max_edges: int | None = None,
    node_size: float | None = None,
    edge_alpha: float | None = None,
    true_edge_linewidth: float | None = None,
    false_edge_linewidth: float | None = None,
    false_edge_alpha: float | None = None,
    node_alpha: float | None = None,
) -> NetworkPlotStyle:
    """Resolve adaptive network plot style from graph size and caller overrides.

    Edge alpha and linewidth scale continuously from the number of edges that
    will actually be drawn (after budget sampling), not the total edge count.
    This means sampled large graphs automatically receive thicker, more opaque
    edges than if styling were based on the raw total — keeping the structure
    legible at any scale.

    Calibration anchors: ~1 400 drawn edges → alpha≈0.25, lw≈0.70
                         ~5 700 drawn edges → alpha≈0.12, lw≈0.40
    """
    if edge_display not in {"auto", "all", "sample", "none"}:
        raise ValueError(
            "edge_display must be one of 'auto', 'all', 'sample', or 'none', "
            f"got {edge_display!r}"
        )
    if max_edges is not None and max_edges < 0:
        raise ValueError(f"max_edges must be >= 0, got {max_edges}")

    # Edge budget and rasterized flag (driven by total edge count)
    if n_edges <= 2_000:
        default_budget = n_edges
        default_node_size = 12.0
        default_node_alpha = 0.9
        rasterized = False
    elif n_edges <= 10_000:
        default_budget = n_edges
        default_node_size = 6.0
        default_node_alpha = 0.75
        rasterized = True
    elif n_edges <= 50_000:
        default_budget = 5_000
        default_node_size = 1.0
        default_node_alpha = 0.45
        rasterized = True
    else:
        default_budget = 3_000
        default_node_size = 0.4
        default_node_alpha = 0.32
        rasterized = True

    if n_nodes > 250_000:
        default_node_size = min(default_node_size, 0.08)
        default_node_alpha = min(default_node_alpha, 0.18)
    elif n_nodes > 100_000:
        default_node_size = min(default_node_size, 0.12)
        default_node_alpha = min(default_node_alpha, 0.22)
    elif n_nodes > 50_000:
        default_node_size = min(default_node_size, 0.2)
        default_node_alpha = min(default_node_alpha, 0.28)
    elif n_nodes > 20_000:
        default_node_size = min(default_node_size, 0.35)
        default_node_alpha = min(default_node_alpha, 0.34)
    elif n_nodes > 5_000:
        default_node_size = min(default_node_size, 0.7)
        default_node_alpha = min(default_node_alpha, 0.45)

    if edge_display == "none":
        resolved_budget = 0
    elif edge_display == "all":
        resolved_budget = n_edges
    elif edge_display == "sample":
        resolved_budget = min(n_edges, max_edges if max_edges is not None else default_budget)
    else:
        resolved_budget = min(n_edges, max_edges if max_edges is not None else default_budget)
        edge_display = "all" if resolved_budget >= n_edges else "sample"

    # Edge alpha and linewidth from drawn count (power-law decay)
    n_drawn = max(1, resolved_budget)
    default_alpha = float(np.clip(9.4 / np.sqrt(n_drawn), 0.04, 0.40))
    default_true_lw = float(np.clip(0.70 * (1421.0 / n_drawn) ** 0.40, 0.28, 0.85))
    default_false_lw = float(np.clip(default_true_lw * 1.60, 0.45, 1.15))

    return NetworkPlotStyle(
        edge_display=edge_display,
        max_edges=int(resolved_budget),
        node_size=default_node_size if node_size is None else node_size,
        true_edge_alpha=default_alpha if edge_alpha is None else edge_alpha,
        true_edge_linewidth=(
            default_true_lw if true_edge_linewidth is None else true_edge_linewidth
        ),
        false_edge_alpha=0.9 if false_edge_alpha is None else false_edge_alpha,
        false_edge_linewidth=(
            default_false_lw if false_edge_linewidth is None else false_edge_linewidth
        ),
        node_alpha=default_node_alpha if node_alpha is None else node_alpha,
        rasterized=rasterized,
    )


def _resolve_false_edge_alpha(n_false_edges: int, requested_alpha: float | None) -> float:
    """Resolve false-edge opacity from visible false-edge count."""
    if requested_alpha is not None:
        return requested_alpha
    if n_false_edges <= 25:
        return 0.85
    if n_false_edges <= 100:
        return 0.55
    if n_false_edges <= 300:
        return 0.22
    if n_false_edges <= 750:
        return 0.14
    return 0.10


def _split_true_false_edges(
    edges: np.ndarray,
    false_edge_set: set[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Split unique edges into true and false edge arrays."""
    if len(edges) == 0:
        empty = np.empty((0, 2), dtype=int)
        return empty, empty
    if not false_edge_set:
        return edges.astype(int, copy=False), np.empty((0, 2), dtype=int)

    false_mask = np.array(
        [(int(a), int(b)) in false_edge_set for a, b in edges],
        dtype=bool,
    )
    return edges[~false_mask].astype(int, copy=False), edges[false_mask].astype(int, copy=False)


def _sample_edges_for_display(
    true_edges: np.ndarray,
    false_edges: np.ndarray,
    *,
    max_edges: int,
    seed: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample edges for display, preserving false edges before true edges."""
    if max_edges <= 0:
        empty = np.empty((0, 2), dtype=int)
        return empty, empty
    if len(true_edges) + len(false_edges) <= max_edges:
        return true_edges, false_edges

    rng = np.random.default_rng(seed)
    n_false = min(len(false_edges), max_edges)
    if n_false < len(false_edges):
        false_idx = rng.choice(len(false_edges), size=n_false, replace=False)
        shown_false = false_edges[np.sort(false_idx)]
    else:
        shown_false = false_edges

    true_budget = max_edges - len(shown_false)
    if true_budget <= 0:
        shown_true = np.empty((0, 2), dtype=int)
    elif true_budget < len(true_edges):
        true_idx = rng.choice(len(true_edges), size=true_budget, replace=False)
        shown_true = true_edges[np.sort(true_idx)]
    else:
        shown_true = true_edges
    return shown_true, shown_false


def _edge_segments(pos: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Return line segments with shape ``(n_edges, 2, dim)``."""
    if len(edges) == 0:
        return np.empty((0, 2, pos.shape[1]), dtype=float)
    return np.stack([pos[edges[:, 0]], pos[edges[:, 1]]], axis=1)


def plot_network(
    sg: SpatialGraph,
    *,
    figsize: tuple[float, float] = (6.0, 4.5),
    dpi: int = 100,
    node_size: float | None = None,
    edge_alpha: float | None = None,
    true_edge_color: str = "#777777",
    false_edge_color: str = "#d62728",
    false_edge_linewidth: float | None = None,
    true_edge_linewidth: float | None = None,
    false_edge_alpha: float | None = None,
    node_alpha: float | None = None,
    edge_display: EdgeDisplay = "auto",
    max_edges: int | None = None,
    edge_sample_seed: int | None = 0,
    save: bool = False,
    output_dir: str | Path = DEFAULT_VISUALIZATION_DIR,
    filename: str = "network.png",
) -> Figure:
    """Plot a 2-D spatial graph with optional false-edge highlighting.

    True edges are drawn in grey; false (injected noise) edges are drawn as
    solid red lines when ``edge_metadata["is_false"]`` is present.  When
    *edge_display* is ``"auto"``, dense graphs use adaptive styling and edge
    sampling to preserve readability.

    Parameters
    ----------
    sg : SpatialGraph
        Graph to plot.  Must have 2-D *positions*.
    figsize : tuple of float
        Figure size ``(width, height)`` in inches.
    node_size : float
        Scatter marker size.  If ``None`` (default), chosen from graph size.
    edge_alpha : float
        Opacity of true edges.  If ``None`` (default), chosen from graph size.
    true_edge_color : str
        Hex colour for true edges.
    false_edge_color : str
        Hex colour for false edges.
    false_edge_linewidth : float
        Line width for false edges.  If ``None`` (default), chosen from graph size.
    true_edge_linewidth : float
        Line width for true edges.  If ``None`` (default), chosen from graph size.
    false_edge_alpha : float, optional
        Opacity of false edges.  Default is high enough to keep false edges
        visible above true edges, with automatic reduction when many false
        edges are drawn.
    node_alpha : float, optional
        Opacity of nodes.  If ``None`` (default), chosen from graph size.
    edge_display : {"auto", "all", "sample", "none"}
        Edge rendering mode.  ``"auto"`` draws all edges for small/medium
        graphs and samples edges for large graphs.  ``"sample"`` draws up to
        *max_edges*, preserving false edges before sampling true edges.
        ``"none"`` draws nodes only.
    max_edges : int, optional
        Maximum number of edges to draw for ``"auto"`` or ``"sample"``.
        If omitted, a size-dependent budget is used.
    edge_sample_seed : int, optional
        Random seed used when sampling edges.  Default 0.
    save : bool
        If ``True``, save the figure to *output_dir* / *filename*.
    output_dir : str or Path
        Directory for saved output.
    filename : str
        Filename for saved output.

    Returns
    -------
    matplotlib.figure.Figure
        The rendered figure.

    Raises
    ------
    ValueError
        If *positions* is ``None`` or not 2-D.
    """
    if sg.positions is None:
        raise ValueError("SpatialGraph.positions is None — cannot plot network")
    if sg.positions.shape[1] != 2:
        raise ValueError("plot_network currently supports only 2D positions")

    edges = _extract_unique_edges(sg)
    pos = sg.positions

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    false_edge_set = _false_edge_set(sg)
    style = _resolve_network_plot_style(
        sg.n_nodes,
        len(edges),
        edge_display=edge_display,
        max_edges=max_edges,
        node_size=node_size,
        edge_alpha=edge_alpha,
        true_edge_linewidth=true_edge_linewidth,
        false_edge_linewidth=false_edge_linewidth,
        false_edge_alpha=false_edge_alpha,
        node_alpha=node_alpha,
    )
    true_edges, false_edges = _split_true_false_edges(edges, false_edge_set)
    true_edges, false_edges = _sample_edges_for_display(
        true_edges,
        false_edges,
        max_edges=style.max_edges,
        seed=edge_sample_seed,
    )

    true_segments = _edge_segments(pos, true_edges)
    if len(true_segments):
        true_collection = LineCollection(
            true_segments,
            colors=true_edge_color,
            linewidths=style.true_edge_linewidth,
            alpha=style.true_edge_alpha,
            zorder=1,
        )
        true_collection.set_rasterized(style.rasterized)
        ax.add_collection(true_collection)

    false_segments = _edge_segments(pos, false_edges)
    if len(false_segments):
        resolved_false_alpha = _resolve_false_edge_alpha(len(false_edges), false_edge_alpha)
        false_collection = LineCollection(
            false_segments,
            colors=false_edge_color,
            linewidths=style.false_edge_linewidth,
            alpha=resolved_false_alpha,
            linestyles="solid",
            zorder=2,
        )
        false_collection.set_rasterized(style.rasterized)
        ax.add_collection(false_collection)

    scatter = ax.scatter(
        pos[:, 0],
        pos[:, 1],
        s=style.node_size,
        c="#1f77b4",
        alpha=style.node_alpha,
        edgecolors="none",
        zorder=3,
    )
    scatter.set_rasterized(style.rasterized)
    ax.set_title("Simulated Network")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")

    if len(false_segments):
        from matplotlib.lines import Line2D

        handles = [
            Line2D(
                [0], [0], color=true_edge_color,
                lw=style.true_edge_linewidth, label="true edges",
            ),
            Line2D(
                [0], [0], color=false_edge_color, lw=style.false_edge_linewidth,
                alpha=_resolve_false_edge_alpha(len(false_edges), false_edge_alpha),
                linestyle="-", label="false edges",
            ),
        ]
        ax.legend(handles=handles, loc="best", frameon=False)

    if save:
        _maybe_save(fig, Path(output_dir) / filename)

    return fig


def plot_network_3d(
    sg: SpatialGraph,
    *,
    figsize: tuple[float, float] = (6.0, 4.5),
    dpi: int = 100,
    edge_display: EdgeDisplay = "auto",
    max_edges: int | None = None,
    edge_sample_seed: int | None = 0,
    save: bool = False,
    output_dir: str | Path = DEFAULT_VISUALIZATION_DIR,
    filename: str = "network_3d.png",
) -> Figure:
    """Plot a 3-D spatial graph using matplotlib's 3-D projection.

    Parameters
    ----------
    sg : SpatialGraph
        Graph to plot.  Must have 3-D *positions*.
    figsize : tuple of float
        Figure size in inches.
    edge_display : {"auto", "all", "sample", "none"}
        Edge rendering mode.  Large graphs are sampled in ``"auto"`` mode.
    max_edges : int, optional
        Maximum number of edges to draw for ``"auto"`` or ``"sample"``.
    edge_sample_seed : int, optional
        Random seed used when sampling edges.  Default 0.
    save : bool
        Save figure to *output_dir* / *filename* when ``True``.
    output_dir : str or Path
        Directory for saved output.
    filename : str
        Filename for saved output.

    Returns
    -------
    matplotlib.figure.Figure
        The rendered figure.

    Raises
    ------
    ValueError
        If *positions* is ``None`` or not 3-D.
    """
    if sg.positions is None:
        raise ValueError("SpatialGraph.positions is None — cannot plot 3D network")
    if sg.positions.shape[1] != 3:
        raise ValueError("plot_network_3d requires 3D positions")

    edges = _extract_unique_edges(sg)
    pos = sg.positions
    false_edge_set = _false_edge_set(sg)
    style = _resolve_network_plot_style(
        sg.n_nodes,
        len(edges),
        edge_display=edge_display,
        max_edges=max_edges,
    )
    true_edges, false_edges = _split_true_false_edges(edges, false_edge_set)
    true_edges, false_edges = _sample_edges_for_display(
        true_edges,
        false_edges,
        max_edges=style.max_edges,
        seed=edge_sample_seed,
    )

    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111, projection='3d')

    for a, b in true_edges:
        xs = [pos[a, 0], pos[b, 0]]
        ys = [pos[a, 1], pos[b, 1]]
        zs = [pos[a, 2], pos[b, 2]]
        ax.plot(
            xs, ys, zs, color="#777777",
            linewidth=style.true_edge_linewidth, alpha=style.true_edge_alpha,
        )

    for a, b in false_edges:
        xs = [pos[a, 0], pos[b, 0]]
        ys = [pos[a, 1], pos[b, 1]]
        zs = [pos[a, 2], pos[b, 2]]
        ax.plot(
            xs, ys, zs, color="#d62728",
            linestyle="-", linewidth=style.false_edge_linewidth,
            alpha=_resolve_false_edge_alpha(len(false_edges), None),
        )

    ax.scatter(
        pos[:, 0], pos[:, 1], pos[:, 2],
        s=style.node_size, c='#1f77b4', alpha=style.node_alpha,
    )
    ax.set_title('Simulated 3D Network')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')

    if save:
        _maybe_save(fig, Path(output_dir) / filename)

    return fig


def plot_edge_length_histogram(
    sg: SpatialGraph,
    *,
    bins: int = 30,
    figsize: tuple[float, float] = (4.5, 3.0),
    dpi: int = 100,
    density: bool = False,
    with_all_pairs: bool = False,
    max_edge_sample: int | None = 50_000,
    max_pair_sample: int = 200_000,
    seed: int | None = None,
    save: bool = False,
    output_dir: str | Path = DEFAULT_VISUALIZATION_DIR,
    filename: str = "edge_length_histogram.png",
) -> Figure:
    """Plot the distribution of Euclidean edge lengths.

    Parameters
    ----------
    sg : SpatialGraph
        Graph to analyse.  Requires *positions*.
    bins : int
        Number of histogram bins.
    figsize : tuple of float
        Figure size in inches.
    density : bool
        If ``True``, normalise the histogram to a probability density.
    with_all_pairs : bool
        If ``True``, overlay a step-line showing the distance distribution
        for *all* node pairs (not just connected ones), using the same bin
        edges.  Both curves are normalised by the total number of possible
        pairs C(n, 2), so the connected-pairs bars are always ≤ the
        reference line (they are a subset), and their sum equals the graph
        density E / C(n, 2).  The *density* parameter is ignored in this
        mode.
    max_edge_sample : int or None
        Maximum number of edges to use when computing edge lengths.  When the
        graph has more edges than this, a random subset is drawn.  ``None``
        disables sampling (use all edges).
    max_pair_sample : int
        Maximum number of node-pair distances to sample when computing the
        all-pairs reference.  For a graph with *n* nodes there are
        *n(n-1)/2* pairs; above *max_pair_sample* a random subset is drawn.
        Only used when *with_all_pairs* is ``True``.
    seed : int or None
        Random seed for reproducible sampling.
    save : bool
        Save figure to *output_dir* / *filename* when ``True``.
    output_dir : str or Path
        Directory for saved output.
    filename : str
        Filename for saved output.

    Returns
    -------
    matplotlib.figure.Figure
        The rendered figure.

    Raises
    ------
    ValueError
        If *positions* is ``None`` or the graph has no edges.
    """
    if sg.positions is None:
        raise ValueError("SpatialGraph.positions is None — cannot compute edge lengths")

    edges = _extract_unique_edges(sg)
    if len(edges) == 0:
        raise ValueError("No edges available for edge-length histogram")

    rng = np.random.default_rng(seed)
    p = sg.positions

    if max_edge_sample is not None and len(edges) > max_edge_sample:
        idx = rng.choice(len(edges), size=max_edge_sample, replace=False)
        edges = edges[idx]

    diffs = p[edges[:, 0]] - p[edges[:, 1]]
    edge_lengths = np.linalg.norm(diffs, axis=1)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    if with_all_pairs:
        n = p.shape[0]
        total_pairs = n * (n - 1) // 2

        # Normalize both histograms by total_pairs so that connected pairs
        # are always ≤ the all-pairs reference (they are a subset), and the
        # sum of the connected bars equals the graph density E / C(n,2).
        edge_weights = np.ones(len(edge_lengths)) / total_pairs
        _, bin_edges, _ = ax.hist(
            edge_lengths,
            bins=bins,
            weights=edge_weights,
            color="#2ca02c",
            alpha=0.75,
            label="connected pairs",
        )

        if total_pairs <= max_pair_sample:
            i_idx, j_idx = np.triu_indices(n, k=1)
            n_sampled = total_pairs
        else:
            chosen = rng.choice(total_pairs, size=max_pair_sample, replace=False)
            i_idx, j_idx = np.triu_indices(n, k=1)
            i_idx = i_idx[chosen]
            j_idx = j_idx[chosen]
            n_sampled = max_pair_sample

        all_diffs = p[i_idx] - p[j_idx]
        all_lengths = np.linalg.norm(all_diffs, axis=1)

        # Each sampled pair represents total_pairs/n_sampled actual pairs,
        # so weight = (total_pairs/n_sampled) / total_pairs = 1/n_sampled.
        # This estimates count_in_bin / total_pairs for each bin.
        ref_counts, _ = np.histogram(
            all_lengths, bins=bin_edges,
            weights=np.ones(n_sampled) / n_sampled,
        )
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        ax.step(
            bin_centers,
            ref_counts,
            where="mid",
            color="#d62728",
            linewidth=1.5,
            label="all pairs (reference)",
        )
        ax.legend(frameon=False)
        ax.set_ylabel("fraction of all possible pairs per bin")
    else:
        _, bin_edges, _ = ax.hist(
            edge_lengths,
            bins=bins,
            density=density,
            color="#2ca02c",
            alpha=0.75,
        )
        ax.set_ylabel("density" if density else "count")

    ax.set_title("Edge Length Distribution")
    ax.set_xlabel("edge length")

    if save:
        _maybe_save(fig, Path(output_dir) / filename)

    return fig


def plot_degree_distribution(
    sg: SpatialGraph,
    *,
    figsize: tuple[float, float] = (4.5, 3.0),
    dpi: int = 100,
    save: bool = False,
    output_dir: str | Path = DEFAULT_VISUALIZATION_DIR,
    filename: str = "degree_distribution.png",
) -> Figure:
    """Plot the node degree distribution as a histogram with mean and median.

    Parameters
    ----------
    sg : SpatialGraph
        Graph to analyse.
    figsize : tuple of float
        Figure size ``(width, height)`` in inches.
    save : bool
        Save figure to *output_dir* / *filename* when ``True``.
    output_dir : str or Path
        Directory for saved output.
    filename : str
        Filename for saved output.

    Returns
    -------
    matplotlib.figure.Figure
        The rendered figure.
    """
    degrees = np.asarray(sg.adjacency_matrix.sum(axis=1)).flatten().astype(int)
    mean_deg = degrees.mean()
    median_deg = float(np.median(degrees))

    bins = range(degrees.min(), degrees.max() + 2)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.hist(degrees, bins=bins, color="#1f77b4", alpha=0.75, align="left")
    ax.axvline(
        mean_deg, color="#d62728", linewidth=1.4, linestyle="--", label=f"mean {mean_deg:.1f}"
    )
    ax.axvline(
        median_deg, color="#ff7f0e", linewidth=1.4, linestyle=":", label=f"median {median_deg:.0f}"
    )
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Degree Distribution")
    ax.set_xlabel("degree")
    ax.set_ylabel("count")

    if save:
        _maybe_save(fig, Path(output_dir) / filename)

    return fig


def plot_comparison(
    sg: SpatialGraph,
    *,
    figsize: tuple[float, float] = (12.0, 4.5),
    dpi: int = 100,
    node_size: float = 8.0,
    cmap: str = "viridis",
    save: bool = False,
    output_dir: str | Path = DEFAULT_VISUALIZATION_DIR,
    filename: str = "reconstruction_comparison.png",
) -> Figure:
    """Plot original and reconstructed positions side by side.

    Nodes are coloured by their angle from the centroid in the original space,
    using the same colour map in both panels.  Consistent colouring makes it
    easy to judge whether the spatial structure was recovered.

    Procrustes alignment (``scipy.spatial.procrustes`` — standardizes both arrays to
    unit Frobenius norm, then finds optimal rotation + reflection) is applied
    to the reconstructed positions before plotting so that orientation
    differences do not obscure reconstruction quality.

    Parameters
    ----------
    sg : SpatialGraph
        Graph with both *positions* and *reconstructed_positions* set.
    figsize : tuple of float
        Total figure size ``(width, height)`` in inches.  Default is wide enough
        for two side-by-side panels.
    node_size : float
        Scatter marker size.
    cmap : str
        Matplotlib colour map name for node colouring.
    save : bool
        Save figure to *output_dir* / *filename* when ``True``.
    output_dir : str or Path
        Directory for saved output.
    filename : str
        Filename for saved output.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing two subplots: original (left) and reconstructed
        (right).

    Raises
    ------
    ValueError
        If *positions* or *reconstructed_positions* is ``None``, or if either
        is not 2-D.
    """
    from scipy.spatial import procrustes as scipy_procrustes

    if sg.positions is None:
        raise ValueError("SpatialGraph.positions is None")
    if sg.reconstructed_positions is None:
        raise ValueError("SpatialGraph.reconstructed_positions is None — run reconstruct() first")
    if sg.positions.shape[1] > 2 or sg.reconstructed_positions.shape[1] > 2:
        raise ValueError("plot_comparison currently supports only 2D positions")

    orig = sg.positions.copy().astype(float)
    recon = sg.reconstructed_positions.copy().astype(float)

    _, recon_aligned, _ = scipy_procrustes(orig, recon)

    centroid = orig.mean(axis=0)
    angles = np.arctan2(orig[:, 1] - centroid[1], orig[:, 0] - centroid[0])
    colors = (angles - angles.min()) / ((angles.max() - angles.min()) + 1e-12)

    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=dpi)

    sc0 = axes[0].scatter(
        orig[:, 0], orig[:, 1], c=colors, cmap=cmap, s=node_size, alpha=0.85, edgecolors="none"
    )
    axes[0].set_title("Original positions")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_aspect("equal", adjustable="box")

    axes[1].scatter(
        recon_aligned[:, 0], recon_aligned[:, 1],
        c=colors, cmap=cmap, s=node_size, alpha=0.85, edgecolors="none",
    )
    axes[1].set_title("Reconstructed positions")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    axes[1].set_aspect("equal", adjustable="box")

    fig.colorbar(sc0, ax=axes, label="angle from centroid (normalized)", shrink=0.8)
    fig.suptitle("Spatial Reconstruction Comparison", fontsize=12)

    if save:
        _maybe_save(fig, Path(output_dir) / filename)

    return fig


def render_simulation_visualization_bundle(
    sg: SpatialGraph,
    *,
    output_dir: str | Path = DEFAULT_VISUALIZATION_DIR,
    prefix: str = "simulation",
) -> dict[str, Path]:
    """Save the standard visualisation bundle (network + edge-length histogram) to disk.

    Parameters
    ----------
    sg : SpatialGraph
        Graph to visualise.
    output_dir : str or Path
        Directory where plots are written.
    prefix : str
        Filename prefix for all saved plots.

    Returns
    -------
    dict
        Mapping of ``"network"`` (or ``"network_3d"`` for 3-D graphs) and
        ``"edge_length_histogram"`` to their :class:`pathlib.Path` on disk.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    network_path = out / f"{prefix}_network.png"
    hist_path = out / f"{prefix}_edge_length_histogram.png"

    result = {"edge_length_histogram": hist_path}

    if sg.positions is not None and sg.positions.shape[1] == 3:
        p3 = out / f"{prefix}_network_3d.png"
        fig3 = plot_network_3d(sg, save=True, output_dir=out, filename=p3.name)
        fig2 = plot_edge_length_histogram(sg, save=True, output_dir=out, filename=hist_path.name)
        plt.close(fig3)
        plt.close(fig2)
        result['network_3d'] = p3
    else:
        fig1 = plot_network(sg, save=True, output_dir=out, filename=network_path.name)
        fig2 = plot_edge_length_histogram(sg, save=True, output_dir=out, filename=hist_path.name)
        plt.close(fig1)
        plt.close(fig2)
        result['network'] = network_path

    return result


def plot_provenance_comparison(
    sg: SpatialGraph,
    *,
    pattern: str = "grid",
    figsize: tuple[float, float] = (12.0, 4.5),
    dpi: int = 100,
    node_size: float = 8.0,
    save: bool = False,
    output_dir: str | Path = DEFAULT_VISUALIZATION_DIR,
    filename: str = "provenance_comparison.png",
    **pattern_kwargs,
) -> Figure:
    """Plot original and reconstructed positions side by side with a spatial color pattern.

    A color pattern is derived from ground-truth positions and applied identically
    to both panels.  If reconstruction is good, the pattern appears intact on the
    right; distortion or scrambling signals poor quality.

    Procrustes alignment (``scipy.spatial.procrustes`` — standardizes both arrays
    to unit Frobenius norm, then finds optimal rotation + reflection) is applied to
    the reconstructed positions before plotting so that orientation differences do
    not obscure quality.  The alignment is for display only and does not mutate
    ``sg.reconstructed_positions``.

    Parameters
    ----------
    sg : SpatialGraph
        Graph with both *positions* and *reconstructed_positions* set.
        Both must be exactly 2-D.
    pattern : str
        Pattern kind passed to :func:`spatial_graph_algorithms.plot.patterns.apply_pattern`.
        One of ``"checkerboard"``, ``"grid"``, ``"rings"``, ``"quadrants"``,
        ``"gradient"``, ``"image"``.  Default is ``"grid"``.
    figsize : tuple of float
        Total figure size ``(width, height)`` in inches.
    node_size : float
        Scatter marker size.  Default 8.0.
    save : bool
        If ``True``, save the figure to *output_dir* / *filename*.
    output_dir : str or Path
        Directory for saved output.
    filename : str
        Filename for saved output.
    **pattern_kwargs
        Additional keyword arguments forwarded to
        :func:`~spatial_graph_algorithms.plot.patterns.apply_pattern`
        (e.g. ``grid_size=(4, 4)``, ``cmap="plasma"``).

    Returns
    -------
    matplotlib.figure.Figure
        Figure with two subplots: original (left) and reconstructed (right).

    Raises
    ------
    ValueError
        If *positions* or *reconstructed_positions* is ``None`` or not exactly 2-D.

    Examples
    --------
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.reconstruct import reconstruct
    >>> sg = generate(n=200, seed=0)
    >>> sg_rec = reconstruct(sg, method="mds", seed=0)
    >>> fig = plot_provenance_comparison(sg_rec, pattern="grid", grid_size=(4, 4))
    """
    from scipy.spatial import procrustes as scipy_procrustes

    from .patterns import apply_pattern

    if sg.positions is None:
        raise ValueError("SpatialGraph.positions is None — cannot plot provenance comparison")
    if sg.positions.shape[1] != 2:
        raise ValueError("plot_provenance_comparison requires exactly 2-D positions")
    if sg.reconstructed_positions is None:
        raise ValueError(
            "SpatialGraph.reconstructed_positions is None — run reconstruct() first"
        )
    if sg.reconstructed_positions.shape[1] != 2:
        raise ValueError(
            "plot_provenance_comparison requires exactly 2-D reconstructed_positions"
        )

    orig = sg.positions.copy().astype(float)
    recon = sg.reconstructed_positions.copy().astype(float)
    _, recon_aligned, _ = scipy_procrustes(orig, recon)

    colors = apply_pattern(orig, kind=pattern, **pattern_kwargs)

    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=dpi)

    axes[0].scatter(
        orig[:, 0], orig[:, 1], c=colors, s=node_size, alpha=0.85, edgecolors="none"
    )
    axes[0].set_title("Original positions")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_aspect("equal", adjustable="box")

    axes[1].scatter(
        recon_aligned[:, 0], recon_aligned[:, 1],
        c=colors, s=node_size, alpha=0.85, edgecolors="none",
    )
    axes[1].set_title("Reconstructed positions")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    axes[1].set_aspect("equal", adjustable="box")

    fig.suptitle(f"Provenance Comparison — pattern: {pattern}", fontsize=12)

    if save:
        _maybe_save(fig, Path(output_dir) / filename)

    return fig
