"""Graph report: structural and spatial characterization of a SpatialGraph."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import numpy as np

from spatial_graph_algorithms.network import SpatialGraph

from .graph_properties import degree_distribution, degree_sequence

if TYPE_CHECKING:
    import matplotlib.pyplot as plt


class GraphReport:
    """Structural and spatial characterization of a SpatialGraph.

    Instantiation computes all fast properties immediately. Expensive metrics
    (diameter, average path length, betweenness) are lazy and cached on first
    access via :func:`functools.cached_property`.

    Parameters
    ----------
    sg : SpatialGraph
        Input graph. May or may not have ground-truth positions.

    Examples
    --------
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.metrics import graph_report
    >>> sg = generate(n=200, seed=0)
    >>> r = graph_report(sg)
    >>> r.n_nodes
    200
    >>> r.edge_length_stats["mean"] > 0
    True
    """

    def __init__(self, sg: SpatialGraph) -> None:
        import networkx as nx

        self._sg = sg
        G = sg.graph
        seq = degree_sequence(sg)
        n = int(sg.adjacency_matrix.shape[0])
        m = int(sg.adjacency_matrix.nnz // 2)

        # --- Topology (always computed) ---
        self.n_nodes: int = n
        self.n_edges: int = m
        max_edges = (n * (n - 1)) / 2 if n > 1 else 1
        self.density: float = float(m / max_edges)
        self.mean_degree: float = float(np.mean(seq)) if len(seq) else 0.0
        self.min_degree: float = float(np.min(seq)) if len(seq) else 0.0
        self.max_degree: float = float(np.max(seq)) if len(seq) else 0.0
        self.degree_std: float = float(np.std(seq)) if len(seq) else 0.0

        components = list(nx.connected_components(G))
        self.n_connected_components: int = len(components)
        lcc_size = max((len(c) for c in components), default=0)
        self.largest_component_fraction: float = lcc_size / n if n > 0 else 0.0
        self.transitivity: float = float(nx.transitivity(G))
        self.average_clustering_coefficient: float = float(nx.average_clustering(G))
        try:
            self.assortativity: float = float(nx.degree_assortativity_coefficient(G))
        except (ZeroDivisionError, nx.NetworkXError):
            self.assortativity = float("nan")

        # --- Spatial / ground truth (only when positions are set) ---
        if sg.positions is not None:
            self.edge_length_stats: dict | None = _edge_length_stats(sg)
            self.spatial_extent: dict | None = _spatial_extent(sg.positions)
            _area = self.spatial_extent.get("area") or self.spatial_extent.get("volume")
            self.local_spatial_density: float | None = (
                float(n / _area) if _area and _area > 0 else None
            )
            self.false_edge_fraction: float | None = _false_edge_fraction(sg)
        else:
            self.edge_length_stats = None
            self.spatial_extent = None
            self.local_spatial_density = None
            self.false_edge_fraction = None

    # ------------------------------------------------------------------
    # On-demand (lazy, cached after first access)
    # ------------------------------------------------------------------

    @functools.cached_property
    def diameter(self) -> float:
        """Diameter of the largest connected component.

        O(n²) — may be slow for large graphs.
        """
        import networkx as nx

        G = self._sg.graph
        lcc = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        return float(nx.diameter(lcc))

    @functools.cached_property
    def average_path_length(self) -> float:
        """Mean shortest-path length in the largest connected component.

        O(n²) — may be slow for large graphs.
        """
        import networkx as nx

        G = self._sg.graph
        lcc = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        return float(nx.average_shortest_path_length(lcc))

    @functools.cached_property
    def betweenness_centrality_stats(self) -> dict:
        """Min / max / mean betweenness centrality over all nodes.

        O(n · m) — may be slow for large graphs.

        Returns
        -------
        dict
            Keys: ``min``, ``max``, ``mean``.
        """
        import networkx as nx

        bc = np.array(list(nx.betweenness_centrality(self._sg.graph).values()))
        return {
            "min": float(np.min(bc)),
            "max": float(np.max(bc)),
            "mean": float(np.mean(bc)),
        }

    # ------------------------------------------------------------------
    # Output / display
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a flat dictionary of all default properties.

        Returns
        -------
        dict
            Topology keys are always present. Spatial keys are ``None`` when
            the graph has no ground-truth positions.
        """
        d: dict = {
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
            "density": self.density,
            "mean_degree": self.mean_degree,
            "min_degree": self.min_degree,
            "max_degree": self.max_degree,
            "degree_std": self.degree_std,
            "n_connected_components": self.n_connected_components,
            "largest_component_fraction": self.largest_component_fraction,
            "transitivity": self.transitivity,
            "average_clustering_coefficient": self.average_clustering_coefficient,
            "assortativity": self.assortativity,
        }
        if self.edge_length_stats is not None:
            for k, v in self.edge_length_stats.items():
                d[f"edge_length_{k}"] = v
        else:
            for k in ("mean", "median", "std", "min", "max"):
                d[f"edge_length_{k}"] = None
        if self.spatial_extent is not None:
            d.update(self.spatial_extent)
        d["local_spatial_density"] = self.local_spatial_density
        d["false_edge_fraction"] = self.false_edge_fraction
        return d

    def __repr__(self) -> str:
        has_spatial = self.edge_length_stats is not None
        return (
            f"GraphReport(n={self.n_nodes}, m={self.n_edges}, "
            f"components={self.n_connected_components}, "
            f"spatial={'yes' if has_spatial else 'no'})"
        )

    def _repr_html_(self) -> str:
        def _row(label: str, value: object) -> str:
            return (
                f"<tr>"
                f"<td style='padding:2px 10px;'>{label}</td>"
                f"<td style='padding:2px 10px;'><b>{value}</b></td>"
                f"</tr>"
            )

        def _section(title: str) -> str:
            return (
                f"<tr><td colspan='2' style='"
                f"padding:4px 10px;background:#f0f0f0;font-weight:bold;'>"
                f"{title}</td></tr>"
            )

        rows = [
            "<table style='border-collapse:collapse;font-family:monospace;font-size:13px;'>",
            _section("Topology"),
            _row("Nodes", self.n_nodes),
            _row("Edges", self.n_edges),
            _row("Density", f"{self.density:.4f}"),
            _row("Mean degree", f"{self.mean_degree:.2f}"),
            _row("Min / Max degree", f"{int(self.min_degree)} / {int(self.max_degree)}"),
            _row("Degree std", f"{self.degree_std:.2f}"),
            _row("Connected components", self.n_connected_components),
            _row("Largest component fraction", f"{self.largest_component_fraction:.3f}"),
            _row("Transitivity", f"{self.transitivity:.4f}"),
            _row("Avg clustering coeff", f"{self.average_clustering_coefficient:.4f}"),
            _row("Assortativity", f"{self.assortativity:.4f}"),
        ]

        if self.edge_length_stats is not None:
            el = self.edge_length_stats
            rows += [
                _section("Spatial (ground truth)"),
                _row("Edge length mean ± std", f"{el['mean']:.4f} ± {el['std']:.4f}"),
                _row("Edge length min / max", f"{el['min']:.4f} / {el['max']:.4f}"),
                _row("Edge length median", f"{el['median']:.4f}"),
            ]
            if self.spatial_extent is not None:
                area = self.spatial_extent.get("area") or self.spatial_extent.get("volume")
                label = "Area" if "area" in self.spatial_extent else "Volume"
                rows.append(_row(label, f"{area:.4f}" if area is not None else "n/a"))
            if self.local_spatial_density is not None:
                rows.append(_row("Local spatial density", f"{self.local_spatial_density:.4f}"))
            if self.false_edge_fraction is not None:
                rows.append(_row("False edge fraction", f"{self.false_edge_fraction:.4f}"))

        rows.append("</table>")
        return "".join(rows)

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def plot_degree_distribution(self, *, log_scale: bool = False, **kwargs) -> plt.Figure:
        """Return a bar chart of the degree distribution.

        Parameters
        ----------
        log_scale : bool
            If ``True``, set the y-axis to log scale. Default is ``False``.
        **kwargs
            Passed through to :func:`matplotlib.axes.Axes.bar`.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        dist = degree_distribution(self._sg)
        degrees = sorted(dist["counts"].keys())
        counts = [dist["counts"][d] for d in degrees]

        fig, ax = plt.subplots()
        ax.bar(degrees, counts, color="#4C72B0", **kwargs)
        ax.set_xlabel("Degree")
        ax.set_ylabel("Count")
        ax.set_title("Degree Distribution")
        if log_scale:
            ax.set_yscale("log")
        fig.tight_layout()
        return fig

    def plot_edge_length_distribution(self, *, log_scale: bool = False, **kwargs) -> plt.Figure:
        """Return a histogram of edge lengths.

        Requires ground-truth positions.

        Parameters
        ----------
        log_scale : bool
            If ``True``, set the y-axis to log scale. Default is ``False``.
        **kwargs
            Passed through to :func:`matplotlib.axes.Axes.hist`.

        Returns
        -------
        matplotlib.figure.Figure

        Raises
        ------
        ValueError
            If the graph has no ground-truth positions.
        """
        if self._sg.positions is None:
            raise ValueError(
                "plot_edge_length_distribution requires ground-truth positions "
                "(sg.positions is None)."
            )
        import matplotlib.pyplot as plt

        lengths = _edge_lengths(self._sg)
        fig, ax = plt.subplots()
        ax.hist(lengths, bins=30, color="#55A868", **kwargs)
        ax.set_xlabel("Edge length")
        ax.set_ylabel("Count")
        ax.set_title("Edge Length Distribution")
        if log_scale:
            ax.set_yscale("log")
        fig.tight_layout()
        return fig


# ------------------------------------------------------------------
# Module-level helpers (private)
# ------------------------------------------------------------------


def _edge_lengths(sg: SpatialGraph) -> np.ndarray:
    cx = sg.adjacency_matrix.tocoo()
    mask = cx.row < cx.col
    rows, cols = cx.row[mask], cx.col[mask]
    if len(rows) == 0:
        return np.array([], dtype=float)
    diffs = sg.positions[rows] - sg.positions[cols]  # type: ignore[index]
    return np.linalg.norm(diffs, axis=1)


def _edge_length_stats(sg: SpatialGraph) -> dict:
    lengths = _edge_lengths(sg)
    if len(lengths) == 0:
        return {"mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(lengths)),
        "median": float(np.median(lengths)),
        "std": float(np.std(lengths)),
        "min": float(np.min(lengths)),
        "max": float(np.max(lengths)),
    }


def _spatial_extent(positions: np.ndarray) -> dict:
    dim = positions.shape[1]
    mins = positions.min(axis=0)
    maxs = positions.max(axis=0)
    extents = maxs - mins
    axes = "xyz"
    result: dict = {}
    for i in range(dim):
        result[f"min_{axes[i]}"] = float(mins[i])
        result[f"max_{axes[i]}"] = float(maxs[i])
    if dim == 2:
        result["area"] = float(extents[0] * extents[1])
    elif dim == 3:
        result["volume"] = float(extents[0] * extents[1] * extents[2])
    return result


def _false_edge_fraction(sg: SpatialGraph) -> float | None:
    if sg.edge_metadata is None or "is_false" not in sg.edge_metadata.columns:
        return None
    return float(sg.edge_metadata["is_false"].mean())


# ------------------------------------------------------------------
# Public convenience function
# ------------------------------------------------------------------


def graph_report(sg: SpatialGraph) -> GraphReport:
    """Return a GraphReport characterizing the given SpatialGraph.

    Parameters
    ----------
    sg : SpatialGraph
        Input graph. May or may not have ground-truth positions.

    Returns
    -------
    GraphReport
        Report with topology properties always populated and spatial
        properties populated when ``sg.positions`` is not ``None``.

    Examples
    --------
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.metrics import graph_report
    >>> sg = generate(n=200, seed=0)
    >>> r = graph_report(sg)
    >>> r.n_nodes
    200
    """
    return GraphReport(sg)
