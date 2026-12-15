"""Denoising quality evaluation against ground-truth false-edge labels."""

from __future__ import annotations

import numpy as np

from spatial_graph_algorithms.denoise import (
    SCORE_POLARITY,
    _canonical_method,
    _format_available_methods,
)
from spatial_graph_algorithms.network import SpatialGraph


def _score_direction(method: str) -> bool:
    """Return True when high scores are more suspicious for *method*."""
    method = _canonical_method(method)
    try:
        return SCORE_POLARITY[method] == "positive"
    except KeyError as exc:
        raise ValueError(
            f"Unknown scoring method '{method}'. "
            f"Available: {_format_available_methods()}."
        ) from exc


def evaluate_denoising(
    sg: SpatialGraph,
    *,
    scores: dict[tuple[int, int], float] | None = None,
    method: str | None = None,
) -> dict | None:
    """Evaluate denoising quality against ground-truth ``is_false`` labels.

    Compares the ``is_removed`` column (set by
    :class:`~spatial_graph_algorithms.denoise.EdgeFilterer`) against the
    ``is_false`` column (set by
    :func:`~spatial_graph_algorithms.simulate.generate`) to compute binary
    classification metrics.

    Parameters
    ----------
    sg : SpatialGraph
        Graph after denoising.  Must have ``edge_metadata`` with both an
        ``is_false`` column (ground truth) and an ``is_removed`` column
        (set by the filterer).
    scores : dict, optional
        Continuous edge scores from
        :class:`~spatial_graph_algorithms.denoise.EdgeScorer`.  When
        provided, AUC-ROC and AUC-PR are also computed from the raw scores
        rather than from the binary ``is_removed`` predictions.
    method : str, optional
        Scoring method that produced *scores*.  Required when *scores* is
        provided.  Score polarity is looked up in
        :data:`spatial_graph_algorithms.denoise.SCORE_POLARITY`.

    Returns
    -------
    dict or None
        ``None`` when ground truth is unavailable (``is_false`` or
        ``is_removed`` columns missing).  Otherwise a flat dict with:

        - ``precision`` — fraction of removed edges that are truly false.
        - ``recall`` — fraction of false edges that were removed.
        - ``f1`` — harmonic mean of precision and recall.
        - ``n_removed`` — count of edges removed.
        - ``n_true_false_edges`` — count of false edges in the graph.
        - ``confusion_matrix`` — 2×2 array ``[[TN, FP], [FN, TP]]``.
        - ``auc_roc`` — area under ROC curve (``None`` when *scores* absent).
        - ``auc_pr`` — area under precision-recall curve (``None`` when
          *scores* absent).

    Raises
    ------
    ValueError
        If *scores* is provided without *method*, or *method* is unknown.

    Examples
    --------
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.denoise import denoise
    >>> from spatial_graph_algorithms.metrics import evaluate_denoising
    >>> sg = generate(n=200, false_edge_fraction=0.10, seed=42)
    >>> sg_clean = denoise(sg, method="jaccard", fraction_to_remove=0.10)
    >>> report = evaluate_denoising(sg_clean)
    >>> report is not None and "f1" in report
    True
    """
    if sg.edge_metadata is None:
        return None
    cols = set(sg.edge_metadata.columns)
    if "is_false" not in cols or "is_removed" not in cols:
        return None

    from sklearn.metrics import (
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    y_true = sg.edge_metadata["is_false"].astype(int).to_numpy()
    y_pred = sg.edge_metadata["is_removed"].astype(int).to_numpy()

    result: dict = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "n_removed": int(y_pred.sum()),
        "n_true_false_edges": int(y_true.sum()),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "auc_roc": None,
        "auc_pr": None,
    }

    if scores is not None and len(scores) > 0:
        if method is None:
            raise ValueError("method is required when scores are provided.")
        from sklearn.metrics import average_precision_score, roc_auc_score

        n64 = np.int64(sg.adjacency_matrix.shape[0])
        sources = sg.edge_metadata["source"].values.astype(np.int64)
        targets = sg.edge_metadata["target"].values.astype(np.int64)
        lo = np.minimum(sources, targets)
        hi = np.maximum(sources, targets)
        encoded_meta = lo * n64 + hi

        score_by_code: dict[np.int64, float] = {
            np.int64(u) * n64 + np.int64(v): s
            for (u, v), s in scores.items()
        }
        y_score_raw = np.array(
            [score_by_code.get(int(e), float("nan")) for e in encoded_meta]
        )
        # Flip so that higher always means "more suspicious" for ROC/PR.
        y_score = y_score_raw if _score_direction(method) else -y_score_raw
        valid = ~np.isnan(y_score)
        if valid.sum() > 1 and y_true[valid].sum() > 0:
            result["auc_roc"] = float(roc_auc_score(y_true[valid], y_score[valid]))
            result["auc_pr"] = float(
                average_precision_score(y_true[valid], y_score[valid])
            )

    return result
