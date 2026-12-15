"""Denoising evaluation plots: score vs edge length, ROC, and precision-recall."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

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


def plot_denoising_evaluation(
    sg: SpatialGraph,
    scores: dict[tuple[int, int], float],
    *,
    method: str,
    figsize: tuple[float, float] = (15.0, 5.0),
    output_path: str | Path | None = None,
) -> Figure:
    """Three-panel evaluation plot for a denoising scoring run.

    Panels
    ------
    1. **Score vs edge length** scatter.  Points coloured red for false edges
       and blue for true edges when ``is_false`` labels are present; grey
       otherwise.  Pearson and Spearman correlations are annotated.
    2. **ROC curve** with AUC (requires ``is_false`` labels).
    3. **Precision-Recall curve** with AUC and optimal-F1 threshold marker
       (requires ``is_false`` labels).

    Panels 2 and 3 degrade gracefully when ground-truth is unavailable,
    showing an explanatory message instead.

    Parameters
    ----------
    sg : SpatialGraph
        Graph used for scoring.  Must have ``positions`` for panel 1;
        must have ``edge_metadata["is_false"]`` for panels 2 and 3.
    scores : dict[tuple[int, int], float]
        Edge scores from :class:`~spatial_graph_algorithms.denoise.EdgeScorer`.
    method : str
        Scoring method that produced *scores*.  Score polarity is looked up
        in :data:`spatial_graph_algorithms.denoise.SCORE_POLARITY`.
    figsize : tuple of float
        Figure dimensions ``(width, height)`` in inches.  Default ``(15, 5)``.
    output_path : str or Path, optional
        If given, saves the figure at 300 DPI with tight layout.

    Returns
    -------
    matplotlib.figure.Figure
        The rendered figure.

    Examples
    --------
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.denoise import score_edges
    >>> from spatial_graph_algorithms.plot.denoise import plot_denoising_evaluation
    >>> sg = generate(n=200, false_edge_fraction=0.10, seed=42)
    >>> scores = score_edges(sg, method="jaccard")
    >>> fig = plot_denoising_evaluation(sg, scores, method="jaccard")
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)
    suffix = f" — {method}" if method else ""

    edges = list(scores.keys())
    score_vals = np.array([scores[e] for e in edges])
    # Flip so that higher always means "more suspicious" for ROC/PR orientation.
    suspicious = score_vals if _score_direction(method) else -score_vals

    has_positions = sg.positions is not None
    has_gt = (
        sg.edge_metadata is not None
        and "is_false" in sg.edge_metadata.columns
        and "source" in sg.edge_metadata.columns
    )

    # ── panel 1: score vs edge length ─────────────────────────────────────
    if has_positions:
        _plot_score_vs_length(axes[0], sg, edges, score_vals, suffix, color_by_gt=has_gt)
    else:
        axes[0].text(
            0.5, 0.5, "positions not available",
            ha="center", va="center", transform=axes[0].transAxes, fontsize=11,
        )
        axes[0].set_title(f"Score vs Edge Length{suffix}")

    # ── panels 2 & 3: ROC and PR ──────────────────────────────────────────
    if has_gt:
        n64 = np.int64(sg.adjacency_matrix.shape[0])
        meta = sg.edge_metadata
        lo = np.minimum(meta["source"].values, meta["target"].values).astype(np.int64)
        hi = np.maximum(meta["source"].values, meta["target"].values).astype(np.int64)
        encoded_meta = lo * n64 + hi

        suspicious_by_code = {
            np.int64(u) * n64 + np.int64(v): s
            for (u, v), s in zip(edges, suspicious)
        }
        y_score_full = np.array(
            [suspicious_by_code.get(int(e), float("nan")) for e in encoded_meta]
        )
        y_true_full = meta["is_false"].astype(int).to_numpy()
        valid = ~np.isnan(y_score_full)
        y_true = y_true_full[valid]
        y_score = y_score_full[valid]

        if y_true.sum() > 0:
            _plot_roc(axes[1], y_true, y_score, suffix)
            _plot_pr(axes[2], y_true, y_score, suffix)
        else:
            for ax in axes[1:]:
                ax.text(0.5, 0.5, "no false edges in graph",
                        ha="center", va="center", transform=ax.transAxes, fontsize=11)
    else:
        msg = "is_false labels not available\n(real-data graph)"
        for ax, title in zip(axes[1:], [f"ROC Curve{suffix}", f"Precision-Recall{suffix}"]):
            ax.text(0.5, 0.5, msg, ha="center", va="center",
                    transform=ax.transAxes, fontsize=11)
            ax.set_title(title)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")

    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Private helpers
# ──────────────────────────────────────────────────────────────────────────────

def _edge_lengths(sg: SpatialGraph, edges: list[tuple[int, int]]) -> np.ndarray:
    pos = sg.positions
    return np.array([float(np.linalg.norm(pos[u] - pos[v])) for u, v in edges])


def _false_edge_colors(
    sg: SpatialGraph, edges: list[tuple[int, int]]
) -> list[str]:
    n = sg.adjacency_matrix.shape[0]
    meta = sg.edge_metadata
    lo = np.minimum(meta["source"].values, meta["target"].values).astype(int)
    hi = np.maximum(meta["source"].values, meta["target"].values).astype(int)
    false_codes = {
        int(lo[i]) * n + int(hi[i])
        for i in range(len(meta))
        if meta["is_false"].iloc[i]
    }
    return [
        "#d62728" if min(u, v) * n + max(u, v) in false_codes else "#1f77b4"
        for u, v in edges
    ]


def _plot_score_vs_length(
    ax: plt.Axes,
    sg: SpatialGraph,
    edges: list[tuple[int, int]],
    score_vals: np.ndarray,
    suffix: str,
    *,
    color_by_gt: bool,
) -> None:
    lengths = _edge_lengths(sg, edges)
    colors = (
        _false_edge_colors(sg, edges) if color_by_gt
        else ["#777777"] * len(edges)
    )
    ax.scatter(lengths, score_vals, c=colors, alpha=0.3, s=6,
               rasterized=True, edgecolors="none")
    ax.set_xlabel("Edge length")
    ax.set_ylabel("Score")
    ax.set_title(f"Score vs Edge Length{suffix}")

    if len(lengths) > 1:
        try:
            from scipy.stats import pearsonr, spearmanr
            pr, _ = pearsonr(lengths, score_vals)
            sr, _ = spearmanr(lengths, score_vals)
            ax.text(
                0.97, 0.03,
                f"Pearson r = {pr:.2f}\nSpearman ρ = {sr:.2f}",
                transform=ax.transAxes, fontsize=9, ha="right", va="bottom",
                bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
            )
        except Exception:
            pass


def _plot_roc(
    ax: plt.Axes, y_true: np.ndarray, y_score: np.ndarray, suffix: str
) -> None:
    from sklearn.metrics import auc, roc_curve
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color="#d62728", lw=2, label=f"AUC = {roc_auc:.2f}")
    ax.plot([0, 1], [0, 1], color="#aaaaaa", lw=1, linestyle="--", label="Chance")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve{suffix}")
    ax.legend(loc="lower right")


def _plot_pr(
    ax: plt.Axes, y_true: np.ndarray, y_score: np.ndarray, suffix: str
) -> None:
    from sklearn.metrics import auc, precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    pr_auc = auc(recall, precision)
    denom = np.maximum(precision + recall, 1e-8)
    f_scores = 2 * precision * recall / denom
    opt_idx = int(np.argmax(f_scores))
    opt_thr = thresholds[opt_idx] if opt_idx < len(thresholds) else thresholds[-1]

    ax.plot(recall, precision, color="#1f77b4", lw=2, label=f"AUC = {pr_auc:.2f}")
    ax.plot(recall[opt_idx], precision[opt_idx], "ro", markersize=7, label="Optimal F1")
    ax.annotate(
        f"thr={opt_thr:.3f}",
        (recall[opt_idx], precision[opt_idx]),
        textcoords="offset points", xytext=(-5, 8),
        fontsize=8, color="red",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall{suffix}")
    ax.legend(loc="lower left")
