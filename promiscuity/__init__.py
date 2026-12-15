"""Paper-specific helpers that complement spatial-graph-algorithms.

Ported from the legacy promiscuity_paper code (code/promiscuous_chain_1d.py,
code/kernel_figure_plot.py, code/gram_matrix_analysis.py,
code/create_proximity_graph.py, soft_rgg_proximitygraph.py). Everything works on
scipy sparse adjacency matrices so results plug straight into
``spatial_graph_algorithms.reconstruct.run_mds``.
"""
from .graphs import (
    add_false_edges,
    edge_density,
    epsilon_graph,
    hotspot_points,
    ring_graph,
    ring_positions,
    soft_rgg_gaussian,
    sphere_surface_points,
)
from .viewpoint import r2_upper, sc2, shortest_paths, viewpoint_dissimilarity, viewpoint_score

__all__ = [
    "add_false_edges", "edge_density", "epsilon_graph", "hotspot_points", "ring_graph",
    "ring_positions", "soft_rgg_gaussian", "sphere_surface_points",
    "r2_upper", "sc2", "shortest_paths", "viewpoint_dissimilarity", "viewpoint_score",
]
