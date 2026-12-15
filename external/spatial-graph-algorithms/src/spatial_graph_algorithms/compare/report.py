"""Reporting utilities for benchmark gym results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from spatial_graph_algorithms.compare import ComparisonResult
from spatial_graph_algorithms.compare.gym import BenchmarkSuite

if TYPE_CHECKING:
    from collections.abc import Mapping

GymTask = Literal["denoise", "reconstruction", "pipeline"]

_DEFAULT_PRIMARY = {
    "denoise": "auc_pr",
    "reconstruction": "cpd",
    "pipeline": "delta_cpd",
}

_DEFAULT_SECONDARY = {
    "denoise": ["f1", "precision", "recall", "score_seconds", "filter_seconds"],
    "reconstruction": ["knn", "reconstruction_seconds"],
    "pipeline": ["delta_knn", "score_seconds", "filter_seconds", "reconstruction_seconds"],
}

# Leaderboard "board" view (distinct from gym_leaderboard): pipeline boards rank
# on the absolute quality you actually get (``cpd``) and keep the raw baseline as
# an entry, rather than ranking on the denoising delta.
BOARD_PRIMARY = {"denoise": "auc_pr", "reconstruction": "cpd", "pipeline": "cpd"}
_BOARD_SECONDARY = {
    "denoise": ["f1", "precision", "recall", "score_seconds", "filter_seconds"],
    "reconstruction": ["knn", "reconstruction_seconds"],
    "pipeline": ["knn", "score_seconds", "filter_seconds", "reconstruction_seconds"],
}
# Best attainable value of each metric — the ceiling a board measures headroom to.
METRIC_CEILING = {"cpd": 1.0, "knn": 1.0, "auc_pr": 1.0, "f1": 1.0}

# Status taxonomy for coverage accounting. ``skipped_too_large`` is a deliberate
# size-guard decision (not a method defect), so it is reported separately from
# genuine failures. It still counts against coverage/eligibility: a method that
# cannot run a board case should not quietly win that overall board. ``planned``
# rows have not run yet and are excluded from every count. Everything else that
# is not ``ok`` is a genuine failure (reconstruction_error, denoise_error, ...).
_SKIPPED_STATUSES = frozenset({"skipped_too_large"})
_INCOMPLETE_STATUSES = frozenset({"planned"})


def _classify_status(status: pd.Series) -> pd.Series:
    """Bucket a ``status`` column into ``ok``/``skipped``/``failed``/``planned``.

    A missing status is treated as ``failed`` (it produced no successful result),
    matching the existing ``status != "ok"`` accounting.
    """
    s = status.astype("string")
    bucket = pd.Series("failed", index=status.index, dtype="object")
    bucket[s == "ok"] = "ok"
    bucket[s.isin(_SKIPPED_STATUSES)] = "skipped"
    bucket[s.isin(_INCOMPLETE_STATUSES)] = "planned"
    return bucket


def status_counts(result: ComparisonResult) -> pd.DataFrame:
    """Count result rows by status.

    Parameters
    ----------
    result : ComparisonResult
        Result table to summarise.

    Returns
    -------
    pandas.DataFrame
        Columns ``status`` and ``n_rows`` sorted by count descending.

    Examples
    --------
    >>> import pandas as pd
    >>> from spatial_graph_algorithms.compare import ComparisonResult
    >>> status_counts(ComparisonResult(pd.DataFrame({"status": ["ok", "ok"]})))["n_rows"].iloc[0]
    2
    """
    if "status" not in result.df.columns:
        return pd.DataFrame({"status": [], "n_rows": []})
    return (
        result.df["status"]
        .value_counts(dropna=False)
        .rename_axis("status")
        .reset_index(name="n_rows")
    )


def failed_rows(result: ComparisonResult) -> pd.DataFrame:
    """Return non-successful rows with identifying columns and errors.

    Parameters
    ----------
    result : ComparisonResult
        Result table to inspect.

    Returns
    -------
    pandas.DataFrame
        Failed rows restricted to stable identification and error columns.

    Examples
    --------
    >>> import pandas as pd
    >>> from spatial_graph_algorithms.compare import ComparisonResult
    >>> failed_rows(ComparisonResult(pd.DataFrame({"status": ["ok"]}))).empty
    True
    """
    if "status" not in result.df.columns:
        return pd.DataFrame()
    failed = result.df[result.df["status"] != "ok"].copy()
    cols = [
        "suite",
        "difficulty",
        "graph_id",
        "graph_label",
        "seed",
        "denoise_label",
        "reconstruction_label",
        "method",
        "denoise_method",
        "status",
        "error",
    ]
    present = [col for col in cols if col in failed.columns]
    return failed[present].reset_index(drop=True)


def gym_leaderboard(
    result: ComparisonResult,
    *,
    task: GymTask,
    suite: BenchmarkSuite | None = None,
    primary_metric: str | None = None,
    group_by: list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate and rank benchmark gym results.

    Parameters
    ----------
    result : ComparisonResult
        Raw benchmark result.
    task : {"denoise", "reconstruction", "pipeline"}
        Task schema to use for method columns and default metrics.
    suite : BenchmarkSuite, optional
        Suite manifest used to read task-level primary and secondary metrics.
    primary_metric : str, optional
        Metric used for ranking. Overrides the suite manifest and defaults.
    group_by : list of str, optional
        Extra grouping columns. Defaults to ``["difficulty"]`` when present,
        producing one headline row per method. Pass explicit graph-spec columns
        for detailed breakdowns.

    Returns
    -------
    pandas.DataFrame
        Ranked aggregate table with mean/std metric columns and row counts.

    Raises
    ------
    ValueError
        If *task* is unknown or the primary metric is unavailable.

    Examples
    --------
    >>> import pandas as pd
    >>> from spatial_graph_algorithms.compare import ComparisonResult
    >>> df = pd.DataFrame({"status": ["ok"], "method": ["mds"], "cpd": [0.8]})
    >>> gym_leaderboard(ComparisonResult(df), task="reconstruction")["rank"].iloc[0]
    1
    """
    if task not in _DEFAULT_PRIMARY:
        raise ValueError(f"Unsupported gym task: {task!r}")

    df = _analysis_frame(result, task=task)
    ok = df[df.get("status") == "ok"].copy() if "status" in df.columns else df.copy()
    if ok.empty:
        return pd.DataFrame()

    metric = primary_metric or _suite_primary_metric(suite, task) or _DEFAULT_PRIMARY[task]
    if metric not in ok.columns:
        raise ValueError(f"Primary metric {metric!r} not found in result columns.")

    method_cols = _method_columns(task, ok)
    group_cols = _group_columns(ok, explicit=group_by)
    metrics = _metric_columns(ok, task=task, suite=suite, primary_metric=metric)

    grouped = ok.groupby(group_cols + method_cols, dropna=False)
    agg = grouped[metrics].agg(["mean", "std"]).reset_index()
    agg.columns = [
        "_".join(str(part) for part in col if part)
        if isinstance(col, tuple)
        else str(col)
        for col in agg.columns
    ]
    counts = _status_count_by_group(df, group_cols + method_cols)
    out = agg.merge(counts, on=group_cols + method_cols, how="left")

    primary_mean = f"{metric}_mean"
    time_col = _time_column(task, out)
    sort_cols = [primary_mean]
    ascending = [False]
    if time_col is not None:
        sort_cols.append(time_col)
        ascending.append(True)
    out = out.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def gym_winners(
    result: ComparisonResult,
    *,
    task: GymTask,
    suite: BenchmarkSuite | None = None,
    primary_metric: str | None = None,
    by: list[str] | None = None,
) -> pd.DataFrame:
    """Return the best method per regime cell — the method-selection table.

    For each combination of the *regime* columns (by default the density and
    noise axes, such as ``graph_k`` and ``graph_false_edge_fraction`` when
    present), select the method with the highest mean primary metric. This is the
    at-a-glance "which method should I use in this regime?" guide.

    Parameters
    ----------
    result : ComparisonResult
        Raw benchmark result.
    task : {"denoise", "reconstruction", "pipeline"}
        Task schema.
    suite : BenchmarkSuite, optional
        Suite manifest, used to read the task primary metric.
    primary_metric : str, optional
        Metric to rank on. Overrides the suite manifest and defaults.
    by : list of str, optional
        Regime columns defining one cell per group. Defaults to the detected
        density and noise columns.

    Returns
    -------
    pandas.DataFrame
        One row per regime cell with its winning method and that method's mean
        primary metric (and timing where available). Empty if no successful
        rows or no regime columns are present.

    Examples
    --------
    >>> import pandas as pd
    >>> from spatial_graph_algorithms.compare import ComparisonResult
    >>> df = pd.DataFrame({
    ...     "status": ["ok", "ok"], "method": ["mds", "strnd"],
    ...     "reconstruction_label": ["mds", "strnd"],
    ...     "graph_k": [6, 6], "graph_false_edge_fraction": [0.2, 0.2],
    ...     "cpd": [0.7, 0.9],
    ... })
    >>> gym_winners(ComparisonResult(df), task="reconstruction")["reconstruction_label"].iloc[0]
    'strnd'
    """
    if task not in _DEFAULT_PRIMARY:
        raise ValueError(f"Unsupported gym task: {task!r}")

    analysis = _analysis_frame(result, task=task)
    regime_cols = by if by is not None else _regime_columns(analysis)
    regime_cols = [col for col in regime_cols if col in analysis.columns]
    leaderboard = gym_leaderboard(
        result,
        task=task,
        suite=suite,
        primary_metric=primary_metric,
        group_by=regime_cols,
    )
    metric = primary_metric or _suite_primary_metric(suite, task) or _DEFAULT_PRIMARY[task]
    mean_col = f"{metric}_mean"
    if leaderboard.empty or not regime_cols or mean_col not in leaderboard.columns:
        return leaderboard

    winners_idx = leaderboard.groupby(regime_cols, dropna=False)[mean_col].idxmax()
    winners = leaderboard.loc[winners_idx].copy()
    winners = winners.sort_values(regime_cols).reset_index(drop=True)

    method_cols = _method_columns(task, winners)
    time_col = _time_column(task, winners)
    keep = regime_cols + method_cols + [mean_col]
    if f"{metric}_std" in winners.columns:
        keep.append(f"{metric}_std")
    if time_col is not None:
        keep.append(time_col)
    keep.append("n_ok")
    keep = [col for col in dict.fromkeys(keep) if col in winners.columns]
    return winners[keep]


def leaderboard(
    result: ComparisonResult,
    *,
    task: GymTask,
    scope_cols: list[str] | None = None,
    primary_metric: str | None = None,
    suite: BenchmarkSuite | None = None,
) -> pd.DataFrame:
    """Rank ``(denoiser, reconstructor)`` entries within each scope group.

    Unlike :func:`gym_leaderboard`, this view is designed for per-dataset
    leaderboards: pass ``scope_cols=["graph_id"]`` to get one independent ranking
    per network (so std means run variance on that network, not spread between
    datasets), and pipeline boards are ranked on absolute ``cpd`` — including the
    raw ``none`` baseline as an entry — rather than on the denoising delta. When
    ranking pipeline boards a ``delta_cpd_mean`` column is added relative to the
    matched ``none`` baseline.

    Parameters
    ----------
    result : ComparisonResult
        Raw benchmark result for one task.
    task : {"denoise", "reconstruction", "pipeline"}
        Task schema; selects method columns, primary metric, and secondaries.
    scope_cols : list of str, optional
        Columns whose unique combinations each get an independent ranking.
        Default ``[]`` (one global board). Columns absent from the data are
        dropped.
    primary_metric : str, optional
        Metric to rank on. Overrides the suite manifest and board defaults.
    suite : BenchmarkSuite, optional
        Suite manifest, used only to read a task ``primary_metric`` override.

    Returns
    -------
    pandas.DataFrame
        Ranked aggregate with ``<metric>_mean``/``<metric>_std`` columns,
        ``n_ok``/``n_total``, and a per-scope ``rank`` (1 = champion). Empty when
        there are no successful rows.

    Raises
    ------
    ValueError
        If *task* is unknown or the primary metric is unavailable.

    Examples
    --------
    >>> import pandas as pd
    >>> from spatial_graph_algorithms.compare import ComparisonResult
    >>> df = pd.DataFrame({
    ...     "status": ["ok", "ok"], "graph_id": ["a", "a"],
    ...     "reconstruction_label": ["mds", "strnd"], "method": ["mds", "strnd"],
    ...     "cpd": [0.7, 0.9],
    ... })
    >>> board = leaderboard(ComparisonResult(df), task="reconstruction",
    ...                     scope_cols=["graph_id"])
    >>> board.loc[board["rank"] == 1, "reconstruction_label"].iloc[0]
    'strnd'
    """
    if task not in _DEFAULT_PRIMARY:
        raise ValueError(f"Unsupported gym task: {task!r}")

    df = result.df.copy()
    ok = df[df.get("status") == "ok"].copy() if "status" in df.columns else df.copy()
    if ok.empty:
        return pd.DataFrame()

    metric = primary_metric or _suite_primary_metric(suite, task) or BOARD_PRIMARY[task]
    if metric not in ok.columns:
        # A board ranks on absolute quality, so a suite/default delta-style metric
        # (e.g. pipeline ``delta_cpd``) that isn't a raw column falls back to the
        # board default. An explicit ``primary_metric`` that is missing is an error.
        if primary_metric is None:
            metric = BOARD_PRIMARY[task]
        if metric not in ok.columns:
            raise ValueError(f"Primary metric {metric!r} not found in result columns.")

    method_cols = _method_columns(task, ok)
    scope_cols = [col for col in (scope_cols or []) if col in ok.columns]
    metrics = _board_metric_columns(ok, task=task, primary_metric=metric)
    group_cols = scope_cols + method_cols

    grouped = ok.groupby(group_cols, dropna=False)
    agg = grouped[metrics].agg(["mean", "std"]).reset_index()
    agg.columns = [
        "_".join(str(part) for part in col if part) if isinstance(col, tuple) else str(col)
        for col in agg.columns
    ]
    # Spine = every *attempted* (denoiser, reconstructor) combination, so a method
    # that failed on every run still gets a row (with NaN metrics) instead of
    # silently vanishing. Metric means are left-joined on, computed over ok rows.
    counts = _status_count_by_group(df, group_cols)
    out = counts.merge(agg, on=group_cols, how="left")

    if task == "pipeline":
        out = _attach_pipeline_delta(out, scope_cols=scope_cols, metric=metric)

    # A method is eligible (crownable, ranked in the top band) only if it
    # completed every attempted run. Skips are shown separately from errors, but
    # both reduce coverage and disqualify a method from winning an overall board.
    out["coverage"] = np.where(out["n_total"] > 0, out["n_ok"] / out["n_total"], np.nan)
    out["eligible"] = out["n_ok"] == out["n_total"]

    primary_mean = f"{metric}_mean"
    # Demotion tiers: 0 = complete, 1 = partial, 2 = no successful run at all.
    has_data = out["n_ok"] > 0
    tier = np.where(has_data & out["eligible"], 0, np.where(has_data, 1, 2))
    out = out.assign(_tier=tier)

    time_col = _board_time_column(task, out)
    sort_cols = scope_cols + ["_tier", primary_mean]
    ascending = [True] * len(scope_cols) + [True, False]
    if time_col is not None:
        sort_cols.append(time_col)
        ascending.append(True)
    out = out.sort_values(sort_cols, ascending=ascending, na_position="last").reset_index(drop=True)
    rank = out.groupby(scope_cols).cumcount() + 1 if scope_cols else np.arange(1, len(out) + 1)
    out.insert(0, "rank", rank)
    return out.drop(columns="_tier")


def board_champion(
    board: pd.DataFrame,
    *,
    task: GymTask,
    primary_metric: str | None = None,
) -> dict[str, object]:
    """Summarise the champion (best entry) of a single-scope board for a metric.

    The champion is the entry maximising the chosen metric, so calling this with
    ``primary_metric="knn"`` returns the KNN champion even when the board is
    ranked on CPD.

    Parameters
    ----------
    board : pandas.DataFrame
        A single-scope board from :func:`leaderboard` (one ranking only). When it
        contains multiple scopes, the best row for the metric is used.
    task : {"denoise", "reconstruction", "pipeline"}
        Task schema; selects the primary metric and its ceiling.
    primary_metric : str, optional
        Metric to maximise and report. Overrides the board default.

    Returns
    -------
    dict
        ``label``, ``denoise_label``/``reconstruction_label`` where present,
        ``metric``, ``value``, ``ceiling``, ``headroom`` (ceiling − value),
        ``n_ok``, ``n_total``, and ``partial`` (``True`` when some runs failed).
        Empty dict when *board* is empty.

    Examples
    --------
    >>> import pandas as pd
    >>> board = pd.DataFrame({
    ...     "rank": [1, 2], "reconstruction_label": ["strnd", "mds"],
    ...     "cpd_mean": [0.9, 0.7], "n_ok": [3, 3], "n_total": [3, 3],
    ... })
    >>> champ = board_champion(board, task="reconstruction")
    >>> champ["label"], round(champ["headroom"], 2)
    ('strnd', 0.1)
    """
    if board.empty:
        return {}
    metric = primary_metric or BOARD_PRIMARY[task]
    mean_col = f"{metric}_mean"
    # Time metrics are a cost (lower is better, no ceiling); quality metrics are a
    # benefit (higher is better, ceiling 1.0). The champion is the best entry for
    # *this* metric — not necessarily the board's rank-1 row — so CPD, KNN, and
    # time can each crown a different method.
    lower_better = metric.endswith("_seconds")

    def _has_value(frame: pd.DataFrame) -> bool:
        return mean_col in frame.columns and frame[mean_col].notna().any()

    # The crown goes to the best *eligible* method (full coverage). Only when no
    # eligible method produced a value do we fall back to the overall best, and
    # then we flag it so the boards can say plainly that nothing completed cleanly.
    eligible = board[board["eligible"]] if "eligible" in board.columns else board
    no_eligible_champion = bool("eligible" in board.columns and not _has_value(eligible))
    pool = board if no_eligible_champion else eligible
    if _has_value(pool):
        vals = pool[mean_col].astype(float)
        row = pool.loc[vals.idxmin() if lower_better else vals.idxmax()]
    elif "rank" in board.columns:
        row = board.sort_values("rank").iloc[0]
    else:
        row = board.iloc[0]
    labels = [
        str(row[col])
        for col in ("denoise_label", "reconstruction_label", "method")
        if col in board.columns and pd.notna(row.get(col))
    ]
    label = " + ".join(labels) if labels else "?"
    value = float(row[mean_col]) if mean_col in board.columns and pd.notna(row[mean_col]) else None
    ceiling = None if lower_better else METRIC_CEILING.get(metric)
    def _int_field(name: str) -> int | None:
        return int(row[name]) if name in board.columns and pd.notna(row.get(name)) else None

    n_ok = _int_field("n_ok")
    n_total = _int_field("n_total")
    n_skipped = _int_field("n_skipped")
    n_failed = _int_field("n_failed")
    coverage = (
        float(row["coverage"])
        if "coverage" in board.columns and pd.notna(row.get("coverage"))
        else None
    )
    fail_reason = (
        str(row["fail_reason"])
        if "fail_reason" in board.columns and pd.notna(row.get("fail_reason"))
        else None
    )
    eligible = (
        bool(row["eligible"])
        if "eligible" in board.columns and pd.notna(row.get("eligible"))
        else None
    )
    champ: dict[str, object] = {
        "label": label,
        "metric": metric,
        "value": value,
        "ceiling": ceiling,
        "headroom": (ceiling - value) if (ceiling is not None and value is not None) else None,
        "lower_better": lower_better,
        "n_ok": n_ok,
        "n_total": n_total,
        "n_skipped": n_skipped,
        "n_failed": n_failed,
        "coverage": coverage,
        "fail_reason": fail_reason,
        "eligible": eligible,
        "no_eligible_champion": no_eligible_champion,
        # ``partial`` means the champion itself did not complete every attempted
        # row, or that no fully eligible champion exists on this board. Falls
        # back to the legacy n_ok<n_total when counts are absent.
        "partial": bool(
            (n_failed is not None and n_failed > 0)
            or no_eligible_champion
            or (n_failed is None and n_ok is not None and n_total is not None and n_ok < n_total)
        ),
    }
    for col in ("denoise_label", "reconstruction_label"):
        if col in board.columns and pd.notna(row.get(col)):
            champ[col] = str(row[col])
    return champ


def _board_metric_columns(
    df: pd.DataFrame,
    *,
    task: GymTask,
    primary_metric: str,
) -> list[str]:
    """Return the metric columns a board aggregates, primary first."""
    requested = [primary_metric, *_BOARD_SECONDARY[task]]
    return list(dict.fromkeys(col for col in requested if col in df.columns))


def _board_time_column(task: GymTask, board: pd.DataFrame) -> str | None:
    """Return the tie-break time column present in *board*, if any."""
    candidates = {
        "denoise": ["score_seconds_mean", "filter_seconds_mean"],
        "reconstruction": ["reconstruction_seconds_mean"],
        "pipeline": ["reconstruction_seconds_mean"],
    }[task]
    for col in candidates:
        if col in board.columns:
            return col
    return None


def _attach_pipeline_delta(
    board: pd.DataFrame,
    *,
    scope_cols: list[str],
    metric: str,
) -> pd.DataFrame:
    """Add ``delta_<metric>_mean`` vs the matched ``none`` baseline per scope/recon."""
    mean_col = f"{metric}_mean"
    if "denoise_label" not in board.columns or mean_col not in board.columns:
        return board
    join_cols = scope_cols + (["reconstruction_label"] if "reconstruction_label" in board else [])
    baseline = board[board["denoise_label"] == "none"][join_cols + [mean_col]]
    if baseline.empty or not join_cols:
        return board
    baseline = baseline.rename(columns={mean_col: "_baseline"})
    merged = board.merge(baseline, on=join_cols, how="left")
    merged[f"delta_{metric}_mean"] = merged[mean_col] - merged["_baseline"]
    return merged.drop(columns="_baseline")


def gym_plots(
    result: ComparisonResult,
    *,
    task: GymTask,
    suite: BenchmarkSuite | None = None,
) -> dict[str, Figure]:
    """Create a small set of labelled benchmark report plots.

    Parameters
    ----------
    result : ComparisonResult
        Benchmark result to plot.
    task : {"denoise", "reconstruction", "pipeline"}
        Task schema.
    suite : BenchmarkSuite, optional
        Suite manifest used for metric defaults.

    Returns
    -------
    dict[str, matplotlib.figure.Figure]
        Mapping from stable plot name to figure.

    Raises
    ------
    ValueError
        If *task* is unknown.

    Examples
    --------
    >>> import pandas as pd
    >>> from spatial_graph_algorithms.compare import ComparisonResult
    >>> df = pd.DataFrame({"status": ["ok"], "method": ["mds"], "cpd": [0.8]})
    >>> plots = gym_plots(ComparisonResult(df), task="reconstruction")
    >>> "quality_bar" in plots
    True
    """
    if task not in _DEFAULT_PRIMARY:
        raise ValueError(f"Unsupported gym task: {task!r}")

    leaderboard = gym_leaderboard(result, task=task, suite=suite)
    plots: dict[str, Figure] = {}
    if leaderboard.empty:
        plots["status_counts"] = plot_status_counts(result)
        return plots

    primary = _suite_primary_metric(suite, task) or _DEFAULT_PRIMARY[task]
    plots["quality_bar"] = plot_metric_bar(
        leaderboard,
        task=task,
        metric=primary,
        title=f"{primary} by method",
    )
    plots["status_counts"] = plot_status_counts(result)
    plots["scaling"] = plot_scaling(result, task=task)
    if task == "denoise":
        if "f1_mean" in leaderboard.columns:
            plots["f1_bar"] = plot_metric_bar(
                leaderboard,
                task=task,
                metric="f1",
                title="Denoising F1 by method",
            )
        plots["precision_recall"] = plot_precision_recall(result)
        plots["timing_bar"] = plot_metric_bar(
            leaderboard,
            task=task,
            metric="score_seconds",
            title="Scoring time by method",
            higher_is_better=False,
            log_y=True,
        )
    elif task == "reconstruction":
        if "knn_mean" in leaderboard.columns:
            plots["knn_bar"] = plot_metric_bar(
                leaderboard,
                task=task,
                metric="knn",
                title="KNN preservation by method",
            )
        plots["quality_vs_time"] = plot_quality_vs_time(
            leaderboard,
            task=task,
            quality_metric=primary,
            time_metric="reconstruction_seconds",
        )
    elif task == "pipeline":
        if "delta_knn_mean" in leaderboard.columns:
            plots["delta_knn_bar"] = plot_metric_bar(
                leaderboard,
                task=task,
                metric="delta_knn",
                title="Change in KNN after denoising",
                zero_line=True,
            )
        plots["delta_bar"] = plot_metric_bar(
            leaderboard,
            task=task,
            metric=primary,
            title=f"{primary} after denoising",
            zero_line=True,
        )
        plots["quality_vs_time"] = plot_quality_vs_time(
            leaderboard,
            task=task,
            quality_metric=primary,
            time_metric="total_seconds",
        )
    return plots


def plot_metric_bar(
    leaderboard: pd.DataFrame,
    *,
    task: GymTask,
    metric: str,
    title: str,
    higher_is_better: bool = True,
    log_y: bool = False,
    zero_line: bool = False,
) -> Figure:
    """Plot a leaderboard metric as a labelled bar chart.

    Parameters
    ----------
    leaderboard : pandas.DataFrame
        Output from :func:`gym_leaderboard`.
    task : {"denoise", "reconstruction", "pipeline"}
        Task schema used to derive display labels.
    metric : str
        Metric name without ``"_mean"`` suffix.
    title : str
        Plot title.
    higher_is_better : bool
        Currently informational; default ``True``.
    log_y : bool
        If ``True``, use a log-scaled y-axis.
    zero_line : bool
        If ``True``, draw a horizontal zero reference line.

    Returns
    -------
    matplotlib.figure.Figure
        Rendered figure.

    Examples
    --------
    >>> df = pd.DataFrame({"method": ["a"], "cpd_mean": [0.5], "cpd_std": [0.0]})
    >>> isinstance(plot_metric_bar(df, task="reconstruction", metric="cpd", title="x"), Figure)
    True
    """
    del higher_is_better
    mean_col = f"{metric}_mean"
    std_col = f"{metric}_std"
    fig, ax = plt.subplots(figsize=(max(5.5, len(leaderboard) * 0.9), 4.2))
    if mean_col not in leaderboard.columns:
        ax.text(0.5, 0.5, f"Metric {metric!r} unavailable", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    labels = _display_labels(leaderboard, task)
    values = leaderboard[mean_col].astype(float)
    yerr = leaderboard[std_col].fillna(0).astype(float) if std_col in leaderboard else None
    yerr_arg = None if yerr is None or np.allclose(yerr.fillna(0), 0) else yerr
    ax.bar(range(len(values)), values, yerr=yerr_arg, capsize=3, color="#4C78A8", alpha=0.88)
    if zero_line:
        ax.axhline(0.0, color="#333333", linewidth=1.0)
    if log_y:
        ax.set_yscale("log")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(title, pad=10)
    fig.tight_layout()
    return fig


def plot_quality_vs_time(
    leaderboard: pd.DataFrame,
    *,
    task: GymTask,
    quality_metric: str,
    time_metric: str,
) -> Figure:
    """Plot quality against runtime from a leaderboard.

    Parameters
    ----------
    leaderboard : pandas.DataFrame
        Output from :func:`gym_leaderboard`.
    task : {"denoise", "reconstruction", "pipeline"}
        Task schema used to derive point labels.
    quality_metric : str
        Quality metric name without ``"_mean"`` suffix.
    time_metric : str
        Time metric name without ``"_mean"`` suffix.

    Returns
    -------
    matplotlib.figure.Figure
        Rendered figure.

    Examples
    --------
    >>> df = pd.DataFrame({
    ...     "method": ["a"],
    ...     "cpd_mean": [0.5],
    ...     "reconstruction_seconds_mean": [1.0],
    ... })
    >>> isinstance(
    ...     plot_quality_vs_time(
    ...         df, task="reconstruction", quality_metric="cpd",
    ...         time_metric="reconstruction_seconds"
    ...     ),
    ...     Figure,
    ... )
    True
    """
    q_col = f"{quality_metric}_mean"
    t_col = f"{time_metric}_mean"
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    if q_col not in leaderboard.columns or t_col not in leaderboard.columns:
        ax.text(0.5, 0.5, "Quality/time columns unavailable", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    x = leaderboard[t_col].astype(float)
    y = leaderboard[q_col].astype(float)
    labels = _display_labels(leaderboard, task)
    ax.scatter(x, y, s=56, color="#F58518", alpha=0.85)
    for xi, yi, label in zip(x, y, labels):
        ax.annotate(label, (xi, yi), xytext=(4, 4), textcoords="offset points", fontsize=8)
    if (x > 0).all():
        ax.set_xscale("log")
    ax.set_xlabel(time_metric)
    ax.set_ylabel(quality_metric)
    ax.set_title(f"{quality_metric} vs {time_metric}", pad=10)
    fig.tight_layout()
    return fig


def plot_scaling(
    result: ComparisonResult,
    *,
    task: GymTask,
    time_metric: str | None = None,
) -> Figure:
    """Plot runtime against graph size (nodes and edges) on log-log axes.

    Produces a two-panel figure — time vs ``n_nodes`` and time vs ``n_edges`` —
    with one line per method. This is the "where does each method fall off?"
    figure for the scaling suite; with a single graph size it degenerates to one
    point per method.

    Parameters
    ----------
    result : ComparisonResult
        Benchmark result containing ``n_nodes``/``n_edges`` and a time column.
    task : {"denoise", "reconstruction", "pipeline"}
        Task schema; selects the default time column and method label.
    time_metric : str, optional
        Time column to plot. Defaults to ``score_seconds`` for denoise and
        ``reconstruction_seconds`` otherwise.

    Returns
    -------
    matplotlib.figure.Figure
        Rendered two-panel figure.

    Examples
    --------
    >>> import pandas as pd
    >>> from spatial_graph_algorithms.compare import ComparisonResult
    >>> df = pd.DataFrame({
    ...     "status": ["ok", "ok"], "reconstruction_label": ["mds", "mds"],
    ...     "n_nodes": [400, 800], "n_edges": [2400, 4800],
    ...     "reconstruction_seconds": [1.0, 8.0],
    ... })
    >>> isinstance(plot_scaling(ComparisonResult(df), task="reconstruction"), Figure)
    True
    """
    if task not in _DEFAULT_PRIMARY:
        raise ValueError(f"Unsupported gym task: {task!r}")
    time_col = time_metric or ("score_seconds" if task == "denoise" else "reconstruction_seconds")
    df = _analysis_frame(result, task=task)
    ok = df[df.get("status") == "ok"].copy() if "status" in df.columns else df.copy()
    method_cols = _method_columns(task, ok)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    if ok.empty or time_col not in ok.columns or not method_cols:
        for ax in axes:
            ax.text(0.5, 0.5, "Scaling data unavailable", ha="center", va="center")
            ax.set_axis_off()
        fig.tight_layout()
        return fig

    ok["_method"] = ok[method_cols].astype(str).agg(" + ".join, axis=1)
    ok[time_col] = pd.to_numeric(ok[time_col], errors="coerce")
    for size_col, ax in zip(("n_nodes", "n_edges"), axes):
        if size_col not in ok.columns:
            ax.text(0.5, 0.5, f"{size_col} unavailable", ha="center", va="center")
            ax.set_axis_off()
            continue
        for method, sub in ok.groupby("_method"):
            agg = (
                sub.groupby(size_col)[time_col]
                .mean()
                .reset_index()
                .sort_values(size_col)
            )
            ax.plot(agg[size_col], agg[time_col], marker="o", label=str(method))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(size_col)
        ax.set_ylabel(time_col)
        ax.set_title(f"{time_col} vs {size_col}", pad=8)
    axes[-1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def plot_precision_recall(result: ComparisonResult) -> Figure:
    """Plot denoising precision against recall for successful rows.

    Parameters
    ----------
    result : ComparisonResult
        Denoising benchmark result.

    Returns
    -------
    matplotlib.figure.Figure
        Rendered figure.

    Examples
    --------
    >>> df = pd.DataFrame({
    ...     "status": ["ok"], "precision": [1.0],
    ...     "recall": [0.5], "denoise_label": ["a"],
    ... })
    >>> isinstance(plot_precision_recall(ComparisonResult(df)), Figure)
    True
    """
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    df = result.df
    if not {"precision", "recall"}.issubset(df.columns):
        ax.text(0.5, 0.5, "Precision/recall unavailable", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig
    ok = df[df.get("status") == "ok"] if "status" in df.columns else df
    ax.scatter(ok["recall"], ok["precision"], color="#54A24B", alpha=0.75)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Precision vs recall", pad=10)
    fig.tight_layout()
    return fig


def plot_status_counts(result: ComparisonResult) -> Figure:
    """Plot result row counts by status.

    Parameters
    ----------
    result : ComparisonResult
        Result table to summarise.

    Returns
    -------
    matplotlib.figure.Figure
        Rendered figure.

    Examples
    --------
    >>> df = pd.DataFrame({"status": ["ok", "error"]})
    >>> isinstance(plot_status_counts(ComparisonResult(df)), Figure)
    True
    """
    counts = status_counts(result)
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    if counts.empty:
        ax.text(0.5, 0.5, "No status column", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig
    ax.bar(counts["status"].astype(str), counts["n_rows"], color="#72B7B2", alpha=0.9)
    ax.set_ylabel("rows")
    ax.set_title("Result status counts", pad=10)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return fig


def gym_report(
    results: Mapping[str, ComparisonResult],
    *,
    outdir: str | Path,
    suite: BenchmarkSuite | None = None,
    title: str | None = None,
) -> Path:
    """Write a Markdown benchmark report with CSV tables and PNG plots.

    Parameters
    ----------
    results : mapping
        Mapping from task name to :class:`ComparisonResult`.
    outdir : str or Path
        Destination directory. It is created when missing.
    suite : BenchmarkSuite, optional
        Suite metadata used for report description and manifest metrics.
    title : str, optional
        Report title. Defaults to the suite name when available.

    Returns
    -------
    pathlib.Path
        Path to the written ``report.md``.

    Raises
    ------
    ValueError
        If *results* contains an unsupported task name.

    Examples
    --------
    >>> import pandas as pd
    >>> from tempfile import TemporaryDirectory
    >>> from spatial_graph_algorithms.compare import ComparisonResult
    >>> with TemporaryDirectory() as tmp:
    ...     result = ComparisonResult(pd.DataFrame({
    ...         "status": ["ok"], "method": ["mds"], "cpd": [0.8],
    ...     }))
    ...     path = gym_report({"reconstruction": result}, outdir=tmp)
    >>> path.name
    'report.md'
    """
    out = Path(outdir)
    plots_dir = out / "plots"
    out.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    report_title = title or (f"Gym Report: {suite.name}" if suite is not None else "Gym Report")
    lines = [f"# {report_title}", ""]
    if suite is not None:
        lines.extend(_suite_markdown(suite))

    metadata = {
        "suite": None if suite is None else suite.name,
        "tasks": list(results),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))

    for task_name, result in results.items():
        task = _validate_task(task_name)
        task_dir = out / task
        task_dir.mkdir(exist_ok=True)
        result.df.to_csv(task_dir / "raw.csv", index=False)
        if task == "pipeline":
            result.delta().to_csv(task_dir / "pipeline_deltas.csv", index=False)

        leaderboard = gym_leaderboard(result, task=task, suite=suite)
        by_graph = gym_leaderboard(
            result,
            task=task,
            suite=suite,
            group_by=_graph_breakdown_columns(_analysis_frame(result, task=task)),
        )
        winners = gym_winners(result, task=task, suite=suite)
        counts = status_counts(result)
        failures = failed_rows(result)
        leaderboard.to_csv(task_dir / "leaderboard.csv", index=False)
        by_graph.to_csv(task_dir / "leaderboard_by_graph.csv", index=False)
        winners.to_csv(task_dir / "winners_by_regime.csv", index=False)
        counts.to_csv(task_dir / "status_counts.csv", index=False)
        failures.to_csv(task_dir / "failed_rows.csv", index=False)

        plots = gym_plots(result, task=task, suite=suite)
        plot_paths = []
        for name, fig in plots.items():
            path = plots_dir / f"{task}_{name}.png"
            fig.savefig(path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            plot_paths.append(path)

        lines.extend(
            _task_markdown(task, leaderboard, winners, by_graph, counts, failures, plot_paths, out)
        )

    report_path = out / "report.md"
    report_path.write_text("\n".join(lines).rstrip() + "\n")
    return report_path


def _analysis_frame(result: ComparisonResult, *, task: GymTask) -> pd.DataFrame:
    if task != "pipeline":
        return result.df.copy()
    delta = result.delta()
    if delta.empty:
        return result.df.copy()
    return delta


def _suite_primary_metric(suite: BenchmarkSuite | None, task: GymTask) -> str | None:
    if suite is None:
        return None
    task_payload = suite.tasks.get(task, {})
    metric = task_payload.get("primary_metric")
    return str(metric) if metric else None


def _suite_secondary_metrics(suite: BenchmarkSuite | None, task: GymTask) -> list[str]:
    if suite is None:
        return []
    task_payload = suite.tasks.get(task, {})
    return [str(metric) for metric in task_payload.get("secondary_metrics", [])]


def _method_columns(task: GymTask, df: pd.DataFrame) -> list[str]:
    candidates = {
        "denoise": ["denoise_label"],
        "reconstruction": ["reconstruction_label"] if "reconstruction_label" in df else ["method"],
        "pipeline": ["denoise_label", "reconstruction_label"],
    }[task]
    return [col for col in candidates if col in df.columns]


def _group_columns(df: pd.DataFrame, *, explicit: list[str] | None) -> list[str]:
    if explicit is not None:
        return [col for col in explicit if col in df.columns]
    candidates = ["difficulty"]
    return [col for col in candidates if col in df.columns]


def _regime_columns(df: pd.DataFrame) -> list[str]:
    """Return the density and noise columns defining a method-selection cell."""
    cols: list[str] = []
    for cand in ("graph_density_tier", "density_tier", "graph_k", "graph_mode"):
        if cand in df.columns:
            cols.append(cand)
            break
    for cand in (
        "graph_false_edge_fraction",
        "false_edge_fraction",
        "false_edge_rate_of_total",
        "graph_false_edge_ratio",
        "graph_false_edges_fraction",
    ):
        if cand in df.columns:
            cols.append(cand)
            break
    return cols


def _graph_breakdown_columns(df: pd.DataFrame) -> list[str]:
    graph_cols = sorted(
        col
        for col in df.columns
        if col.startswith("graph_")
        and col not in {"graph_id", "graph_label", "graph_path"}
    )
    candidates = ["difficulty"] + graph_cols
    return [col for col in candidates if col in df.columns]


def _metric_columns(
    df: pd.DataFrame,
    *,
    task: GymTask,
    suite: BenchmarkSuite | None,
    primary_metric: str,
) -> list[str]:
    requested = [primary_metric]
    requested.extend(_suite_secondary_metrics(suite, task))
    requested.extend(_DEFAULT_SECONDARY[task])
    if task == "pipeline":
        requested.append("total_seconds")
        if "total_seconds" not in df.columns:
            df["total_seconds"] = _total_seconds(df)
    return list(dict.fromkeys(col for col in requested if col in df.columns))


def _status_count_by_group(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Per-group ok/skipped/failed counts and the dominant failure reason.

    ``n_total`` counts *attempted* rows (ok + skipped + failed); rows not yet run
    (``planned``) are excluded entirely. ``fail_reason`` is the most common failed
    ``status`` value in the group — surfaced so the boards can say honestly *why*
    a method failed — or ``None`` when nothing failed.
    """
    if "status" not in df.columns:
        out = df.groupby(group_cols, dropna=False).size().reset_index(name="n_ok")
        out["n_skipped"] = 0
        out["n_failed"] = 0
        out["n_total"] = out["n_ok"]
        out["fail_reason"] = None
        return out

    work = df[group_cols].copy()
    work["_bucket"] = _classify_status(df["status"])
    work["_status"] = df["status"]
    attempted = work[work["_bucket"] != "planned"]
    grouped = attempted.groupby(group_cols, dropna=False)["_bucket"]
    counts = grouped.value_counts().unstack(fill_value=0).reset_index()
    counts.columns.name = None
    rename = {"ok": "n_ok", "skipped": "n_skipped", "failed": "n_failed"}
    for bucket, name in rename.items():
        counts[name] = counts[bucket] if bucket in counts.columns else 0
    counts = counts[group_cols + ["n_ok", "n_skipped", "n_failed"]]
    counts["n_total"] = counts["n_ok"] + counts["n_skipped"] + counts["n_failed"]

    failed = attempted[attempted["_bucket"] == "failed"]
    if failed.empty:
        counts["fail_reason"] = None
    else:
        reason = (
            failed.groupby(group_cols, dropna=False)["_status"]
            .agg(lambda s: s.value_counts().idxmax())
            .reset_index(name="fail_reason")
        )
        counts = counts.merge(reason, on=group_cols, how="left")
    return counts


def _time_column(task: GymTask, leaderboard: pd.DataFrame) -> str | None:
    candidates = {
        "denoise": ["score_seconds_mean", "filter_seconds_mean"],
        "reconstruction": ["reconstruction_seconds_mean"],
        "pipeline": ["total_seconds_mean", "reconstruction_seconds_mean"],
    }[task]
    for col in candidates:
        if col in leaderboard.columns:
            return col
    return None


def _total_seconds(df: pd.DataFrame) -> pd.Series:
    total = pd.Series(0.0, index=df.index)
    for col in ["score_seconds", "filter_seconds", "reconstruction_seconds"]:
        if col in df.columns:
            total = total + pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return total


def _display_labels(df: pd.DataFrame, task: GymTask) -> list[str]:
    if task == "pipeline" and {"denoise_label", "reconstruction_label"}.issubset(df.columns):
        return [
            f"{d} + {r}"
            for d, r in zip(df["denoise_label"].astype(str), df["reconstruction_label"].astype(str))
        ]
    for col in ["denoise_label", "reconstruction_label", "method", "denoise_method"]:
        if col in df.columns:
            return df[col].astype(str).tolist()
    return [str(i) for i in range(len(df))]


def _validate_task(task: str) -> GymTask:
    if task not in _DEFAULT_PRIMARY:
        raise ValueError(f"Unsupported gym task: {task!r}")
    return task  # type: ignore[return-value]


def _suite_markdown(suite: BenchmarkSuite) -> list[str]:
    lines = [
        f"- **Suite:** `{suite.name}`",
        f"- **Difficulty:** `{suite.manifest.get('difficulty', '')}`",
    ]
    if suite.description:
        lines.extend(["", "## Description", "", suite.description])
    if suite.rationale:
        lines.extend(["", "## Rationale", "", suite.rationale])
    return lines + [""]


def _task_markdown(
    task: GymTask,
    leaderboard: pd.DataFrame,
    winners: pd.DataFrame,
    by_graph: pd.DataFrame,
    counts: pd.DataFrame,
    failures: pd.DataFrame,
    plot_paths: list[Path],
    outdir: Path,
) -> list[str]:
    lines = ["", f"## {task.title()}", ""]
    if not leaderboard.empty:
        lines.extend(["### Headline", "", _headline_sentence(task, leaderboard), ""])
        lines.extend(["### Leaderboard", "", _markdown_table(leaderboard.head(10)), ""])
    if not winners.empty:
        lines.extend([
            "### Method selection (best per regime)", "",
            _markdown_table(winners.head(40)), "",
        ])
    if not by_graph.empty:
        lines.extend([
            "Detailed per-graph rankings are written to "
            f"`{task}/leaderboard_by_graph.csv`.",
            "",
        ])
    lines.extend(["### Status", "", _markdown_table(counts), ""])
    if not failures.empty:
        lines.extend(["### Failed Rows", "", _markdown_table(failures.head(20)), ""])
    if plot_paths:
        lines.extend(["### Plots", ""])
        for path in plot_paths:
            rel = path.relative_to(outdir)
            lines.append(f"![{path.stem}]({rel.as_posix()})")
            lines.append("")
    return lines


def _headline_sentence(task: GymTask, leaderboard: pd.DataFrame) -> str:
    if leaderboard.empty:
        return "_No successful rows._"
    row = leaderboard.iloc[0]
    metric = _DEFAULT_PRIMARY[task]
    mean_col = f"{metric}_mean"
    label = _display_labels(pd.DataFrame([row]), task)[0]
    if mean_col not in leaderboard.columns:
        return f"Top-ranked condition: `{label}`."
    value = row[mean_col]
    return f"Top-ranked condition: `{label}` with mean `{metric}` = {value:.4g}."


def _markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    display = df.copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda value: f"{value:.4g}" if pd.notna(value) else "")
    display = display.fillna("").astype(str)
    headers = [str(col) for col in display.columns]
    rows = display.values.tolist()
    widths = [
        max(len(header), *(len(str(row[i])) for row in rows))
        for i, header in enumerate(headers)
    ]
    header_row = "| " + " | ".join(
        header.ljust(widths[i]) for i, header in enumerate(headers)
    ) + " |"
    sep_row = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [
        "| " + " | ".join(str(value).ljust(widths[i]) for i, value in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([header_row, sep_row, *body])


__all__ = [
    "board_champion",
    "failed_rows",
    "gym_leaderboard",
    "gym_plots",
    "gym_report",
    "gym_winners",
    "leaderboard",
    "plot_metric_bar",
    "plot_precision_recall",
    "plot_quality_vs_time",
    "plot_scaling",
    "plot_status_counts",
    "status_counts",
]
