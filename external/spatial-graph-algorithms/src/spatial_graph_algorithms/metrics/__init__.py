"""Quality evaluation combining reconstruction metrics and graph structure.

Main entry point is :func:`evaluate`, which accepts a ``SpatialGraph`` after
reconstruction and returns a flat dictionary of all structural and quality
metrics, with an optional CSV export.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spatial_graph_algorithms.network import SpatialGraph
from spatial_graph_algorithms.reconstruct.quality import cpd, distortion, knn

from .denoise_quality import evaluate_denoising
from .graph_properties import degree_distribution, degree_sequence, graph_summary
from .report import GraphReport, graph_report


def evaluate(
    sg: SpatialGraph,
    *,
    k_neighbors: int = 15,
    compute_distortion: bool = False,
    max_eval_nodes: int | None = None,
    output_csv: str | Path | None = None,
) -> dict:
    """Compute graph structure properties and reconstruction quality metrics.

    Always computes structural properties from the adjacency matrix.  When
    both :attr:`~spatial_graph_algorithms.network.SpatialGraph.positions` and
    :attr:`~spatial_graph_algorithms.network.SpatialGraph.reconstructed_positions` are
    set, also computes reconstruction quality metrics.

    Parameters
    ----------
    sg : SpatialGraph
        Input graph.  Should have *reconstructed_positions* set (via
        :func:`spatial_graph_algorithms.reconstruct.reconstruct`) for quality metrics to
        be populated.
    k_neighbors : int
        Number of neighbours used in the KNN metric.  Default 10.
    compute_distortion : bool
        If ``True``, also compute the median relative pairwise-distance
        distortion.  Disabled by default because it is O(n²) and rarely
        needed.  Default ``False``.
    max_eval_nodes : int, optional
        Cap on the number of ground-truth-positioned nodes used for CPD/KNN.
        When the positioned-node count exceeds this, a fixed deterministic
        random subset of that size is used instead — keeping the O(n²) CPD
        tractable on large real graphs (e.g. ~59k positioned nodes). ``None``
        (default) uses every positioned node. The realised count is reported as
        ``n_eval_nodes``.
    output_csv : str or Path, optional
        If given, the result dictionary is written as a one-row CSV to this
        path.  Parent directories are created if needed.

    Returns
    -------
    dict
        Flat dictionary with the following keys:

        **Graph structure**

        - ``n_nodes`` — number of nodes.
        - ``n_edges`` — number of undirected edges.
        - ``min_degree``, ``max_degree``, ``mean_degree``, ``degree_std``
        - ``density`` — edge density in ``[0, 1]``.
        - ``transitivity`` — global clustering coefficient.
        - ``largest_component_fraction`` — fraction of nodes in the LCC.

        **Reconstruction quality** (``None`` if positions unavailable)

        - ``cpd`` — R² of pairwise distances ``[0, 1]``.
        - ``knn`` — Mean k-NN overlap ``[0, 1]``.
        - ``distortion`` — Normalised pairwise-distance distortion ``[0, 1]``
          (``None`` unless ``compute_distortion=True``).

    Examples
    --------
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.reconstruct import reconstruct
    >>> from spatial_graph_algorithms.metrics import evaluate
    >>> sg = generate(n=300, seed=42)
    >>> sg_rec = reconstruct(sg, method="mds", seed=42)
    >>> m = evaluate(sg_rec)
    >>> m["cpd"] > 0.7
    True
    """
    import networkx as nx

    results = graph_summary(sg)

    seq = degree_sequence(sg)
    results["degree_std"] = float(np.std(seq)) if len(seq) else 0.0

    G = sg.graph
    results["transitivity"] = float(nx.transitivity(G))
    n_lcc = max((len(c) for c in nx.connected_components(G)), default=0)
    results["largest_component_fraction"] = (
        n_lcc / results["n_nodes"] if results["n_nodes"] > 0 else 0.0
    )

    results["n_eval_nodes"] = None
    if sg.positions is not None and sg.reconstructed_positions is not None:
        pos   = sg.positions
        recon = sg.reconstructed_positions
        # Restrict to rows where both arrays are fully valid (no NaN).
        # For real bipartite data, bead rows have NaN positions; this ensures
        # metrics are computed only on the positioned (cell) nodes.
        valid = ~(np.isnan(pos).any(axis=1) | np.isnan(recon).any(axis=1))
        idx = np.flatnonzero(valid)
        if max_eval_nodes is not None and idx.size > int(max_eval_nodes):
            # Deterministic subset so CPD/KNN stay tractable and reproducible.
            rng = np.random.default_rng(0)
            idx = np.sort(rng.choice(idx, size=int(max_eval_nodes), replace=False))
        if idx.size:
            pos_v, recon_v = pos[idx], recon[idx]
            results["cpd"] = cpd(pos_v, recon_v)
            results["knn"] = knn(pos_v, recon_v, k=k_neighbors)
            results["distortion"] = (
                distortion(pos_v, recon_v) if compute_distortion else None
            )
            results["n_eval_nodes"] = int(idx.size)
        else:
            results["cpd"] = None
            results["knn"] = None
            results["distortion"] = None
    else:
        results["cpd"] = None
        results["knn"] = None
        results["distortion"] = None

    if output_csv is not None:
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([results]).to_csv(out, index=False)

    return results


def quality_table(
    reconstructions: dict[str, SpatialGraph],
    *,
    k_neighbors: int = 15,
) -> pd.DataFrame:
    """Build a quality-metrics table for one or more reconstructions.

    Calls :func:`evaluate` on each entry in *reconstructions* and collects
    CPD, KNN, and Distortion into a tidy DataFrame indexed by method label.

    Parameters
    ----------
    reconstructions : dict[str, SpatialGraph]
        Mapping of method label → reconstructed
        :class:`~spatial_graph_algorithms.network.SpatialGraph`.
    k_neighbors : int
        Passed to :func:`evaluate` for the KNN metric.  Default 15.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``CPD``, ``KNN``, ``Distortion`` and the
        method label as the index.

    Examples
    --------
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.reconstruct import reconstruct
    >>> from spatial_graph_algorithms.metrics import quality_table
    >>> sg = generate(n=300, seed=42)
    >>> qt = quality_table({"MDS": reconstruct(sg, method="mds", seed=42)})
    >>> qt.columns.tolist()
    ['CPD', 'KNN', 'Distortion']
    """
    rows = []
    for label, sg_rec in reconstructions.items():
        m = evaluate(sg_rec, k_neighbors=k_neighbors, compute_distortion=True)
        rows.append({
            "Method": label, "CPD": m["cpd"], "KNN": m["knn"], "Distortion": m["distortion"],
        })
    return pd.DataFrame(rows).set_index("Method")


__all__ = [
    "evaluate",
    "evaluate_denoising",
    "quality_table",
    "degree_sequence",
    "degree_distribution",
    "graph_summary",
    "GraphReport",
    "graph_report",
]
