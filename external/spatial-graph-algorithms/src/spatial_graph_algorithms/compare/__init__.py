"""Comparative studies for simulated spatial graphs and reconstructions.

This module provides a small orchestration layer for metric-first experiments:
define graph and reconstruction parameter grids, run every requested
combination across seeds, and receive a :class:`ComparisonResult` with helper
methods for summarising, ranking, and plotting results.
"""

from __future__ import annotations

import inspect
import itertools
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from spatial_graph_algorithms.denoise import EdgeFilterer, score_edges
from spatial_graph_algorithms.metrics import evaluate, evaluate_denoising
from spatial_graph_algorithms.reconstruct import reconstruct
from spatial_graph_algorithms.simulate import generate

if TYPE_CHECKING:
    import matplotlib.pyplot as plt

Spec = dict[str, Any]
GridGroup = Mapping[str, Any]

_DEFAULT_METRICS = ["cpd", "knn"]
_DEFAULT_SUMMARY_BY = ["graph_label", "method"]
_DEFAULT_BEST_BY = ["graph_label"]


@dataclass
class ComparisonResult:
    """Results of a multi-method reconstruction comparison study.

    Wraps the raw tidy DataFrame produced by :func:`run_comparison` and
    exposes convenience methods for summarising, ranking, and plotting
    without boilerplate pandas.

    The raw DataFrame is always accessible via :attr:`df`.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per ``graph_spec × seed × reconstruction_spec``.

    Examples
    --------
    >>> from spatial_graph_algorithms.compare import parameter_grid, run_comparison
    >>> graphs = parameter_grid(cases=[{"n": 50, "mode": "knn", "k": 4}])
    >>> recons = parameter_grid(cases=[{"method": "mds"}])
    >>> result = run_comparison(graph_specs=graphs, reconstruction_specs=recons, seeds=[1])
    >>> isinstance(result.df, pd.DataFrame)
    True
    """

    df: pd.DataFrame

    # ------------------------------------------------------------------
    # Analysis helpers
    # ------------------------------------------------------------------

    def summary(
        self,
        *,
        by: list[str] | None = None,
        metrics: list[str] | None = None,
    ) -> pd.DataFrame:
        """Return mean metrics grouped by method and graph condition.

        Only rows with ``status == "ok"`` are included.

        Parameters
        ----------
        by : list of str, optional
            Columns to group by.  Default is ``["graph_label", "method"]``.
        metrics : list of str, optional
            Metric columns to aggregate.  Default is ``["cpd", "knn"]``.

        Returns
        -------
        pandas.DataFrame
            Mean of each metric for each group.  Groups with no successful
            rows are absent.

        Examples
        --------
        >>> result.summary()  # doctest: +SKIP
                                         cpd    knn
        graph_label  method
        mode=knn__k=4  landmark_mds  0.8821  0.7341
                       mds           0.7512  0.6103
        """
        by = list(by) if by is not None else _DEFAULT_SUMMARY_BY
        metrics = list(metrics) if metrics is not None else _DEFAULT_METRICS
        ok = self.df[self.df["status"] == "ok"]
        present = [m for m in metrics if m in ok.columns]
        if not present:
            return pd.DataFrame()
        return ok.groupby(by)[present].mean().round(4)

    def best(
        self,
        *,
        metric: str = "cpd",
        by: list[str] | None = None,
        higher_is_better: bool = True,
    ) -> pd.DataFrame:
        """Return the best-performing method per group.

        Parameters
        ----------
        metric : str
            Metric column to rank by.  Default is ``"cpd"``.
        by : list of str, optional
            Grouping columns.  Default is ``["graph_label"]``.
        higher_is_better : bool
            If ``True`` (default), select the row with the highest metric
            value.  Set to ``False`` for error / loss metrics.

        Returns
        -------
        pandas.DataFrame
            One row per unique ``by`` group, showing the best method and its
            mean metric value (averaged over seeds).

        Raises
        ------
        ValueError
            If ``metric`` is not a column in the results DataFrame.

        Examples
        --------
        >>> result.best(metric="cpd")  # doctest: +SKIP
              graph_label        method     cpd
        0  mode=knn__k=4  landmark_mds  0.8821
        """
        by_cols = list(by) if by is not None else _DEFAULT_BEST_BY
        ok = self.df[self.df["status"] == "ok"]
        if metric not in ok.columns:
            available = [c for c in ok.columns if ok[c].dtype.kind == "f"]
            raise ValueError(
                f"Metric {metric!r} not found in results.  "
                f"Available numeric columns: {available}"
            )
        grp_cols = by_cols + ["method"]
        agg = ok.groupby(grp_cols)[metric].mean().reset_index()
        if higher_is_better:
            idx = agg.groupby(by_cols)[metric].idxmax()
        else:
            idx = agg.groupby(by_cols)[metric].idxmin()
        return agg.loc[idx.values].reset_index(drop=True)

    def delta(
        self,
        *,
        metrics: list[str] | None = None,
        baseline: str = "none",
        denoise_col: str = "denoise_label",
        by: list[str] | None = None,
    ) -> pd.DataFrame:
        """Return metric deltas relative to a baseline denoising condition.

        Parameters
        ----------
        metrics : list of str, optional
            Metric columns to compare. Default is ``["cpd", "knn"]``.
        baseline : str
            Baseline value in *denoise_col*. Default is ``"none"``.
        denoise_col : str
            Column identifying the denoising condition. Default is
            ``"denoise_label"``.
        by : list of str, optional
            Columns that identify matched rows. Default is
            ``["graph_label", "seed", "reconstruction_label"]`` when present.

        Returns
        -------
        pandas.DataFrame
            Successful non-baseline rows with ``delta_<metric>`` columns.

        Raises
        ------
        ValueError
            If required columns are missing.

        Examples
        --------
        >>> result.delta()  # doctest: +SKIP
        """
        metrics = list(metrics) if metrics is not None else ["cpd", "knn"]
        if denoise_col not in self.df.columns:
            raise ValueError(f"Column {denoise_col!r} not found in results.")
        default_by = ["graph_label", "graph_id", "seed", "reconstruction_label"]
        by_cols = list(by) if by is not None else [c for c in default_by if c in self.df.columns]
        missing = [c for c in by_cols + metrics if c not in self.df.columns]
        if missing:
            raise ValueError(f"Required columns missing from results: {missing}")

        ok = self.df[self.df["status"] == "ok"].copy()
        base = ok[ok[denoise_col] == baseline][by_cols + metrics]
        if base.empty:
            return pd.DataFrame()
        base = base.rename(columns={metric: f"{metric}_baseline" for metric in metrics})
        merged = ok[ok[denoise_col] != baseline].merge(base, on=by_cols, how="inner")
        for metric in metrics:
            merged[f"delta_{metric}"] = merged[metric] - merged[f"{metric}_baseline"]
        return merged

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot(
        self,
        *,
        metric: str = "cpd",
        by: str = "method",
        hue: str | None = "graph_label",
        ax: plt.Axes | None = None,
    ) -> plt.Figure:
        """Bar chart of a quality metric grouped by method and condition.

        Means are computed over all successful rows (``status == "ok"``).
        Error bars show one standard deviation.

        Parameters
        ----------
        metric : str
            Metric column to plot.  Default is ``"cpd"``.
        by : str
            Column that defines the x-axis categories.  Default is
            ``"method"``.
        hue : str, optional
            Column that defines the colour grouping.  Default is
            ``"graph_label"``.  Pass ``None`` for a single-colour chart.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on.  A new figure is created when omitted.

        Returns
        -------
        matplotlib.figure.Figure

        Raises
        ------
        ValueError
            If ``metric`` is not a column in the results DataFrame.

        Examples
        --------
        >>> fig = result.plot(metric="cpd", by="method")  # doctest: +SKIP
        """
        import matplotlib.pyplot as plt

        ok = self.df[self.df["status"] == "ok"]
        if metric not in ok.columns:
            raise ValueError(f"Metric {metric!r} not found in results.")

        group_cols = ([hue, by] if hue is not None and hue in ok.columns else [by])
        effective_hue = hue if hue in group_cols else None

        agg = ok.groupby(group_cols)[metric].agg(["mean", "std"]).reset_index()

        if ax is None:
            fig, ax = plt.subplots(figsize=(max(5, len(agg) * 0.9), 4))
        else:
            fig = ax.get_figure()

        by_vals = sorted(agg[by].unique())
        colors = plt.cm.tab10.colors  # type: ignore[attr-defined]

        if effective_hue is not None:
            hue_vals = sorted(agg[effective_hue].unique())
            n_hue = len(hue_vals)
            width = 0.75 / n_hue
            for i, hue_val in enumerate(hue_vals):
                sub = agg[agg[effective_hue] == hue_val]
                x_map = {v: j for j, v in enumerate(by_vals)}
                x_pos = [x_map[v] + (i - n_hue / 2 + 0.5) * width for v in sub[by]]
                ax.bar(
                    x_pos,
                    sub["mean"],
                    width=width,
                    label=str(hue_val),
                    yerr=sub["std"].fillna(0),
                    capsize=3,
                    color=colors[i % len(colors)],
                    alpha=0.85,
                )
            ax.legend(title=effective_hue, bbox_to_anchor=(1.01, 1), loc="upper left")
        else:
            means = [agg.loc[agg[by] == v, "mean"].mean() for v in by_vals]
            stds = [agg.loc[agg[by] == v, "std"].mean() for v in by_vals]
            ax.bar(
                range(len(by_vals)),
                means,
                yerr=[s if pd.notna(s) else 0 for s in stds],
                capsize=3,
                color=colors[0],
                alpha=0.85,
            )

        ax.set_xticks(range(len(by_vals)))
        ax.set_xticklabels(by_vals, rotation=15, ha="right")
        ax.set_xlabel(by)
        ax.set_ylabel(metric)
        title = f"{metric} by {by}"
        if effective_hue:
            title += f", coloured by {effective_hue}"
        ax.set_title(title)
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save results to a CSV or Parquet file.

        The format is inferred from the file extension (``.parquet`` → Parquet,
        anything else → CSV).

        Parameters
        ----------
        path : str or Path
            Destination path.  Parent directories are created automatically.

        Examples
        --------
        >>> result.save("results/comparison.csv")  # doctest: +SKIP
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".parquet":
            self.df.to_parquet(p, index=False)
        else:
            self.df.to_csv(p, index=False)

    @classmethod
    def load(cls, path: str | Path) -> ComparisonResult:
        """Load results previously saved with :meth:`save`.

        Parameters
        ----------
        path : str or Path
            Path to a CSV or Parquet file created by :meth:`save`.

        Returns
        -------
        ComparisonResult

        Examples
        --------
        >>> result = ComparisonResult.load("results/comparison.csv")  # doctest: +SKIP
        """
        p = Path(path)
        if p.suffix == ".parquet":
            return cls(df=pd.read_parquet(p))
        return cls(df=pd.read_csv(p))

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        n_total = len(self.df)
        n_ok = int((self.df["status"] == "ok").sum()) if "status" in self.df.columns else n_total
        n_err = n_total - n_ok
        metrics = [m for m in _DEFAULT_METRICS if m in self.df.columns]
        return (
            f"ComparisonResult(rows={n_total}, ok={n_ok}, errors={n_err}, "
            f"metrics={metrics})"
        )

    def _repr_html_(self) -> str:
        return self.df._repr_html_()  # type: ignore[return-value]


# ------------------------------------------------------------------
# Grid builder
# ------------------------------------------------------------------


def parameter_grid(
    *,
    base: Mapping[str, Any] | None = None,
    vary: Mapping[str, Iterable[Any]] | None = None,
    cases: Iterable[Mapping[str, Any]] | None = None,
    groups: Iterable[GridGroup] | None = None,
    where: Callable[[Spec], bool] | None = None,
    label_keys: Iterable[str] | None = None,
    drop_none: bool = False,
) -> list[Spec]:
    """Build a list of parameter dictionaries for comparison studies.

    Parameters
    ----------
    base : mapping, optional
        Parameters shared by every cartesian product case.
    vary : mapping, optional
        Parameter values to expand using :func:`itertools.product`.
    cases : iterable of mapping, optional
        Explicit hand-picked cases.  Useful for non-cartesian comparisons.
    groups : iterable of mapping, optional
        Multiple grid definitions.  Each group can contain ``base``, ``vary``,
        ``cases``, ``where``, ``label_keys``, and ``drop_none``.  Groups avoid
        creating invalid cartesian products for unrelated parameters.
    where : callable, optional
        Predicate used to keep or discard expanded specs.
    label_keys : iterable of str, optional
        Keys used to auto-generate ``"_label"``.  Defaults to all public keys.
    drop_none : bool
        If ``True``, remove keys with value ``None`` after filtering.

    Returns
    -------
    list of dict
        Parameter specs.  Each spec has a readable ``"_label"`` unless one was
        provided explicitly.

    Examples
    --------
    >>> from spatial_graph_algorithms.compare import parameter_grid
    >>> parameter_grid(base={"n": 100}, vary={"mode": ["knn"], "k": [4, 8]})
    [{'_label': 'mode=knn__k=4', 'n': 100, 'mode': 'knn', 'k': 4}, ...]
    """
    specs: list[Spec] = []

    if groups is not None:
        for group in groups:
            group_specs = parameter_grid(
                base=group.get("base"),
                vary=group.get("vary"),
                cases=group.get("cases"),
                where=group.get("where"),
                label_keys=group.get("label_keys", label_keys),
                drop_none=bool(group.get("drop_none", drop_none)),
            )
            specs.extend(group_specs)

    specs.extend(_expand_single_grid(base=base, vary=vary, cases=cases))

    filtered: list[Spec] = []
    for spec in specs:
        if where is not None and not where(dict(spec)):
            continue
        clean = {k: v for k, v in spec.items() if not (drop_none and v is None)}
        _ensure_label(clean, label_keys=label_keys)
        filtered.append(clean)
    return filtered


# ------------------------------------------------------------------
# Main experiment runner
# ------------------------------------------------------------------


def run_comparison(
    *,
    graph_specs: Iterable[Mapping[str, Any]],
    reconstruction_specs: Iterable[Mapping[str, Any]],
    seeds: Iterable[int],
    dim: int | None = None,
    k_neighbors: int = 15,
    compute_distortion: bool = False,
    verbose: bool = True,
) -> ComparisonResult:
    """Run a simulation/reconstruction comparison and return a :class:`ComparisonResult`.

    Each graph spec is generated once per seed.  All reconstruction specs
    are then applied to that graph, so generation cost is not repeated.

    Parameters
    ----------
    graph_specs : iterable of mapping
        Specs passed to :func:`spatial_graph_algorithms.simulate.generate`.
        Private keys starting with ``"_"`` are treated as metadata.
    reconstruction_specs : iterable of mapping
        Specs passed to :func:`spatial_graph_algorithms.reconstruct.reconstruct`.
        Each spec must include ``"method"``.  Other public keys are passed as
        method-specific keyword arguments.
    seeds : iterable of int
        Top-level seeds.  Each graph spec is generated once per seed, then all
        reconstruction specs are run against that graph.
    dim : int, optional
        Reconstruction dimensionality.  Defaults to the graph spec ``dim`` if
        present, otherwise ``2``.
    k_neighbors : int
        Number of neighbours for reconstruction quality KNN evaluation.
    compute_distortion : bool
        Whether to compute the O(n²) distortion metric.
    verbose : bool
        If ``True`` (default), print one progress line per completed row.

    Returns
    -------
    ComparisonResult
        One row per ``graph_spec × seed × reconstruction_spec``.

    Examples
    --------
    >>> from spatial_graph_algorithms.compare import parameter_grid, run_comparison
    >>> graphs = parameter_grid(cases=[{"n": 50, "mode": "knn", "k": 4}])
    >>> recons = parameter_grid(cases=[{"method": "mds"}])
    >>> result = run_comparison(
    ...     graph_specs=graphs, reconstruction_specs=recons, seeds=[1], verbose=False
    ... )
    >>> result.df["status"].iloc[0]
    'ok'
    """
    graph_specs_list = [_with_label(dict(spec)) for spec in graph_specs]
    reconstruction_specs_list = [_with_label(dict(spec)) for spec in reconstruction_specs]
    seeds_list = [int(seed) for seed in seeds]
    rows: list[Spec] = []

    total = len(graph_specs_list) * len(seeds_list) * len(reconstruction_specs_list)
    completed = 0

    for graph_spec in graph_specs_list:
        graph_params = _public_params(graph_spec)
        graph_params.pop("seed", None)
        for seed in seeds_list:
            graph_start = time.perf_counter()
            try:
                sg = generate(**graph_params, seed=seed)
                generation_seconds = time.perf_counter() - graph_start
                graph_metrics = evaluate(
                    sg,
                    k_neighbors=k_neighbors,
                    compute_distortion=compute_distortion,
                )
            except Exception as exc:  # noqa: BLE001 - experiments should continue.
                generation_seconds = time.perf_counter() - graph_start
                for recon_spec in reconstruction_specs_list:
                    completed += 1
                    row = _base_row(
                        graph_spec=graph_spec,
                        recon_spec=recon_spec,
                        seed=seed,
                        status="generation_error",
                        error=f"{type(exc).__name__}: {exc}",
                        generation_seconds=generation_seconds,
                    )
                    rows.append(row)
                    if verbose:
                        _print_row(completed, total, graph_spec, recon_spec, seed, row)
                continue

            for recon_spec in reconstruction_specs_list:
                row = _base_row(
                    graph_spec=graph_spec,
                    recon_spec=recon_spec,
                    seed=seed,
                    status="ok",
                    error=None,
                    generation_seconds=generation_seconds,
                )
                row.update(graph_metrics)

                recon_params = _public_params(recon_spec)
                method = recon_params.pop("method", None)
                recon_params.pop("seed", None)
                if method is None:
                    row.update(
                        {
                            "status": "reconstruction_error",
                            "error": "ValueError: reconstruction spec must include 'method'",
                            "reconstruction_seconds": None,
                        }
                    )
                    completed += 1
                    rows.append(row)
                    if verbose:
                        _print_row(completed, total, graph_spec, recon_spec, seed, row)
                    continue

                recon_dim = dim if dim is not None else int(graph_params.get("dim", 2))
                recon_start = time.perf_counter()
                try:
                    sg_rec = reconstruct(
                        sg,
                        method=str(method),
                        dim=recon_dim,
                        seed=seed,
                        **recon_params,
                    )
                    row["reconstruction_seconds"] = time.perf_counter() - recon_start
                    row.update(
                        evaluate(
                            sg_rec,
                            k_neighbors=k_neighbors,
                            compute_distortion=compute_distortion,
                        )
                    )
                except ImportError as exc:
                    row.update(
                        {
                            "status": "method_unavailable",
                            "error": f"{type(exc).__name__}: {exc}",
                            "reconstruction_seconds": time.perf_counter() - recon_start,
                            "cpd": None,
                            "knn": None,
                            "distortion": None,
                        }
                    )
                except Exception as exc:  # noqa: BLE001 - experiments should continue.
                    row.update(
                        {
                            "status": "reconstruction_error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "reconstruction_seconds": time.perf_counter() - recon_start,
                            "cpd": None,
                            "knn": None,
                            "distortion": None,
                        }
                    )
                completed += 1
                rows.append(row)
                if verbose:
                    _print_row(completed, total, graph_spec, recon_spec, seed, row)

    return ComparisonResult(df=pd.DataFrame(rows))


def run_denoise_comparison(
    *,
    graph_specs: Iterable[Mapping[str, Any]],
    denoise_specs: Iterable[Mapping[str, Any]],
    seeds: Iterable[int],
    k_neighbors: int = 15,
    compute_distortion: bool = False,
    verbose: bool = True,
) -> ComparisonResult:
    """Run a simulated denoising benchmark and return tidy quality metrics.

    Each graph spec is generated once per seed, then every denoising spec is
    scored and filtered on that graph. Ground-truth false-edge labels from
    simulation are evaluated with :func:`spatial_graph_algorithms.metrics.evaluate_denoising`.

    Parameters
    ----------
    graph_specs : iterable of mapping
        Specs passed to :func:`spatial_graph_algorithms.simulate.generate`.
    denoise_specs : iterable of mapping
        Denoising specs. Each spec must include ``"method"`` and may include
        ``"fraction_to_remove"`` plus scorer-specific keyword arguments.
    seeds : iterable of int
        Top-level seeds for graph generation and stochastic scorers.
    k_neighbors : int
        Number of neighbours used when graph-level metrics are computed.
    compute_distortion : bool
        Whether to compute O(n²) distortion for generated graphs.
    verbose : bool
        If ``True`` (default), print one progress line per completed row.

    Returns
    -------
    ComparisonResult
        One row per ``graph_spec × seed × denoise_spec``.

    Examples
    --------
    >>> graphs = parameter_grid(cases=[{"n": 50, "false_edge_fraction": 0.1}])
    >>> denoisers = parameter_grid(cases=[{"method": "jaccard", "fraction_to_remove": 0.05}])
    >>> result = run_denoise_comparison(
    ...     graph_specs=graphs, denoise_specs=denoisers, seeds=[0], verbose=False
    ... )
    >>> "f1" in result.df.columns
    True
    """
    graph_specs_list = [_with_label(dict(spec)) for spec in graph_specs]
    denoise_specs_list = [_with_label(dict(spec)) for spec in denoise_specs]
    seeds_list = [int(seed) for seed in seeds]
    rows: list[Spec] = []

    total = len(graph_specs_list) * len(seeds_list) * len(denoise_specs_list)
    completed = 0

    for graph_spec in graph_specs_list:
        graph_params = _public_params(graph_spec)
        graph_params.pop("seed", None)
        for seed in seeds_list:
            graph_start = time.perf_counter()
            try:
                sg = generate(**graph_params, seed=seed)
                generation_seconds = time.perf_counter() - graph_start
                graph_metrics = evaluate(
                    sg,
                    k_neighbors=k_neighbors,
                    compute_distortion=compute_distortion,
                )
            except Exception as exc:  # noqa: BLE001 - experiments should continue.
                generation_seconds = time.perf_counter() - graph_start
                for denoise_spec in denoise_specs_list:
                    completed += 1
                    row = _base_denoise_row(
                        graph_spec=graph_spec,
                        denoise_spec=denoise_spec,
                        seed=seed,
                        status="generation_error",
                        error=f"{type(exc).__name__}: {exc}",
                        generation_seconds=generation_seconds,
                    )
                    rows.append(row)
                    if verbose:
                        _print_denoise_row(completed, total, row)
                continue

            for denoise_spec in denoise_specs_list:
                completed += 1
                row = _base_denoise_row(
                    graph_spec=graph_spec,
                    denoise_spec=denoise_spec,
                    seed=seed,
                    status="ok",
                    error=None,
                    generation_seconds=generation_seconds,
                )
                row.update(graph_metrics)
                row.update(_run_denoise_step(sg, denoise_spec, seed=seed))
                rows.append(row)
                if verbose:
                    _print_denoise_row(completed, total, row)

    return ComparisonResult(df=pd.DataFrame(rows))


def run_pipeline_comparison(
    *,
    graph_specs: Iterable[Mapping[str, Any]],
    reconstruction_specs: Iterable[Mapping[str, Any]],
    denoise_specs: Iterable[Mapping[str, Any]],
    seeds: Iterable[int],
    include_raw_baseline: bool = True,
    dim: int | None = None,
    k_neighbors: int = 15,
    compute_distortion: bool = False,
    verbose: bool = True,
) -> ComparisonResult:
    """Run denoise-to-reconstruction comparisons on simulated graphs.

    Parameters
    ----------
    graph_specs : iterable of mapping
        Specs passed to :func:`spatial_graph_algorithms.simulate.generate`.
    reconstruction_specs : iterable of mapping
        Specs passed to :func:`spatial_graph_algorithms.reconstruct.reconstruct`.
    denoise_specs : iterable of mapping
        Denoising specs applied before reconstruction.
    seeds : iterable of int
        Top-level seeds for graph generation, denoising, and reconstruction.
    include_raw_baseline : bool
        If ``True`` (default), include rows with ``denoise_label == "none"``.
    dim : int, optional
        Reconstruction dimensionality. Defaults to graph spec ``dim`` or ``2``.
    k_neighbors : int
        Number of neighbours for reconstruction quality KNN evaluation.
    compute_distortion : bool
        Whether to compute the O(n²) distortion metric.
    verbose : bool
        If ``True`` (default), print one progress line per completed row.

    Returns
    -------
    ComparisonResult
        One row per graph, denoising condition, seed, and reconstruction spec.

    Examples
    --------
    >>> graphs = parameter_grid(cases=[{"n": 50, "false_edge_fraction": 0.1}])
    >>> denoisers = parameter_grid(cases=[{"method": "jaccard", "fraction_to_remove": 0.05}])
    >>> recons = parameter_grid(cases=[{"method": "mds"}])
    >>> result = run_pipeline_comparison(
    ...     graph_specs=graphs, reconstruction_specs=recons,
    ...     denoise_specs=denoisers, seeds=[0], verbose=False
    ... )
    >>> set(result.df["denoise_label"]) == {"none", denoisers[0]["_label"]}
    True
    """
    graph_specs_list = [_with_label(dict(spec)) for spec in graph_specs]
    reconstruction_specs_list = [_with_label(dict(spec)) for spec in reconstruction_specs]
    denoise_specs_list = [_with_label(dict(spec)) for spec in denoise_specs]
    seeds_list = [int(seed) for seed in seeds]
    rows: list[Spec] = []

    n_denoise_conditions = len(denoise_specs_list) + int(include_raw_baseline)
    total = (
        len(graph_specs_list)
        * len(seeds_list)
        * n_denoise_conditions
        * len(reconstruction_specs_list)
    )
    completed = 0

    for graph_spec in graph_specs_list:
        graph_params = _public_params(graph_spec)
        graph_params.pop("seed", None)
        for seed in seeds_list:
            graph_start = time.perf_counter()
            try:
                sg = generate(**graph_params, seed=seed)
                generation_seconds = time.perf_counter() - graph_start
            except Exception as exc:  # noqa: BLE001
                generation_seconds = time.perf_counter() - graph_start
                for denoise_spec in _pipeline_denoise_specs(
                    denoise_specs_list, include_raw_baseline=include_raw_baseline
                ):
                    for recon_spec in reconstruction_specs_list:
                        completed += 1
                        row = _base_pipeline_row(
                            graph_spec=graph_spec,
                            denoise_spec=denoise_spec,
                            recon_spec=recon_spec,
                            seed=seed,
                            status="generation_error",
                            error=f"{type(exc).__name__}: {exc}",
                            generation_seconds=generation_seconds,
                        )
                        rows.append(row)
                        if verbose:
                            _print_row(completed, total, graph_spec, recon_spec, seed, row)
                continue

            graph_variants: list[tuple[Mapping[str, Any], Any, Spec]] = []
            if include_raw_baseline:
                graph_variants.append(
                    (
                        {"_label": "none", "method": None},
                        sg,
                        {"score_seconds": 0.0, "filter_seconds": 0.0},
                    )
                )
            for denoise_spec in denoise_specs_list:
                denoise_result = _run_denoise_step(sg, denoise_spec, seed=seed)
                if denoise_result["status"] == "ok":
                    graph_variants.append(
                        (denoise_spec, denoise_result.pop("_sg_clean"), denoise_result)
                    )
                else:
                    for recon_spec in reconstruction_specs_list:
                        completed += 1
                        row = _base_pipeline_row(
                            graph_spec=graph_spec,
                            denoise_spec=denoise_spec,
                            recon_spec=recon_spec,
                            seed=seed,
                            status=denoise_result["status"],
                            error=denoise_result["error"],
                            generation_seconds=generation_seconds,
                        )
                        row.update({k: v for k, v in denoise_result.items() if k != "_sg_clean"})
                        rows.append(row)
                        if verbose:
                            _print_row(completed, total, graph_spec, recon_spec, seed, row)

            for denoise_spec, sg_variant, denoise_result in graph_variants:
                for recon_spec in reconstruction_specs_list:
                    completed += 1
                    row = _base_pipeline_row(
                        graph_spec=graph_spec,
                        denoise_spec=denoise_spec,
                        recon_spec=recon_spec,
                        seed=seed,
                        status="ok",
                        error=None,
                        generation_seconds=generation_seconds,
                    )
                    row.update({k: v for k, v in denoise_result.items() if k != "_sg_clean"})
                    _run_reconstruction_step(
                        row,
                        sg_variant,
                        graph_params=graph_params,
                        recon_spec=recon_spec,
                        seed=seed,
                        dim=dim,
                        k_neighbors=k_neighbors,
                        compute_distortion=compute_distortion,
                    )
                    rows.append(row)
                    if verbose:
                        _print_row(completed, total, graph_spec, recon_spec, seed, row)

    return ComparisonResult(df=pd.DataFrame(rows))


def dry_run_comparison(
    *,
    graph_specs: Iterable[Mapping[str, Any]],
    reconstruction_specs: Iterable[Mapping[str, Any]],
    seeds: Iterable[int],
) -> pd.DataFrame:
    """Preview comparison combinations without generating graphs.

    Parameters
    ----------
    graph_specs : iterable of mapping
        Graph-generation specs, usually returned by :func:`parameter_grid`.
    reconstruction_specs : iterable of mapping
        Reconstruction specs, usually returned by :func:`parameter_grid`.
    seeds : iterable of int
        Top-level seeds to combine with each graph and reconstruction spec.

    Returns
    -------
    pandas.DataFrame
        One row per planned ``graph_spec × seed × reconstruction_spec`` with
        labels and parameter columns.  No simulation, reconstruction, or metric
        computation is performed.
    """
    graph_specs_list = [_with_label(dict(spec)) for spec in graph_specs]
    reconstruction_specs_list = [_with_label(dict(spec)) for spec in reconstruction_specs]
    seeds_list = [int(seed) for seed in seeds]

    rows = [
        _base_row(
            graph_spec=graph_spec,
            recon_spec=recon_spec,
            seed=seed,
            status="planned",
            error=None,
            generation_seconds=None,
        )
        for graph_spec in graph_specs_list
        for seed in seeds_list
        for recon_spec in reconstruction_specs_list
    ]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _print_row(
    completed: int,
    total: int,
    graph_spec: Mapping[str, Any],
    recon_spec: Mapping[str, Any],
    seed: int,
    row: Spec,
) -> None:
    status = row.get("status", "?")
    symbol = "✓" if status == "ok" else "✗"
    width = len(str(total))
    g_label = graph_spec.get("_label", "?")
    r_label = recon_spec.get("_label", "?")

    timing = row.get("reconstruction_seconds") or row.get("generation_seconds")
    timing_str = f"{timing:.1f}s" if timing is not None else "?s"

    if status == "ok":
        cpd_val = row.get("cpd")
        knn_val = row.get("knn")
        metric_str = (
            f" cpd={cpd_val:.3f} knn={knn_val:.3f}"
            if cpd_val is not None and knn_val is not None
            else ""
        )
        print(
            f"[{completed:{width}d}/{total}] {g_label} | {r_label} | seed={seed}"
            f" {symbol}{metric_str} | {timing_str}"
        )
    else:
        error = str(row.get("error", ""))[:60]
        print(
            f"[{completed:{width}d}/{total}] {g_label} | {r_label} | seed={seed}"
            f" {symbol} {status}: {error}"
        )


def _print_denoise_row(completed: int, total: int, row: Spec) -> None:
    status = row.get("status", "?")
    symbol = "✓" if status == "ok" else "✗"
    width = len(str(total))
    metric = row.get("auc_pr")
    metric_str = f" auc_pr={metric:.3f}" if metric is not None else ""
    timing = row.get("score_seconds")
    timing_str = f" | score={timing:.1f}s" if timing is not None else ""
    print(
        f"[{completed:{width}d}/{total}] {row.get('graph_label')} | "
        f"{row.get('denoise_label')} | seed={row.get('seed')} {symbol}{metric_str}"
        f"{timing_str}"
    )


def _run_denoise_step(
    sg: Any,
    denoise_spec: Mapping[str, Any],
    *,
    seed: int,
) -> Spec:
    params = _public_params(denoise_spec)
    method = params.pop("method", None)
    fraction = float(params.pop("fraction_to_remove", 0.05))
    params.pop("seed", None)
    if method is None:
        return {
            "status": "denoise_error",
            "error": "ValueError: denoise spec must include 'method'",
            "score_seconds": None,
            "filter_seconds": None,
        }
    _add_seed_if_supported(params, str(method), seed)
    try:
        score_start = time.perf_counter()
        scores = score_edges(sg, method=str(method), **params)
        score_seconds = time.perf_counter() - score_start

        filter_start = time.perf_counter()
        sg_clean = EdgeFilterer().by_fraction(
            sg,
            scores,
            fraction=fraction,
            method=str(method),
        )
        filter_seconds = time.perf_counter() - filter_start

        report = evaluate_denoising(sg_clean, scores=scores, method=str(method)) or {}
        report.update(
            {
                "status": "ok",
                "error": None,
                "score_seconds": score_seconds,
                "filter_seconds": filter_seconds,
                "_sg_clean": sg_clean,
            }
        )
        return report
    except Exception as exc:  # noqa: BLE001 - experiments should continue.
        return {
            "status": "denoise_error",
            "error": f"{type(exc).__name__}: {exc}",
            "score_seconds": None,
            "filter_seconds": None,
        }


def _run_reconstruction_step(
    row: Spec,
    sg: Any,
    *,
    graph_params: Mapping[str, Any],
    recon_spec: Mapping[str, Any],
    seed: int,
    dim: int | None,
    k_neighbors: int,
    compute_distortion: bool,
) -> None:
    recon_params = _public_params(recon_spec)
    method = recon_params.pop("method", None)
    recon_params.pop("seed", None)
    if method is None:
        row.update(
            {
                "status": "reconstruction_error",
                "error": "ValueError: reconstruction spec must include 'method'",
                "reconstruction_seconds": None,
            }
        )
        return

    recon_dim = dim if dim is not None else int(graph_params.get("dim", 2))
    recon_start = time.perf_counter()
    try:
        sg_rec = reconstruct(
            sg,
            method=str(method),
            dim=recon_dim,
            seed=seed,
            **recon_params,
        )
        row["reconstruction_seconds"] = time.perf_counter() - recon_start
        row.update(
            evaluate(
                sg_rec,
                k_neighbors=k_neighbors,
                compute_distortion=compute_distortion,
            )
        )
    except ImportError as exc:
        row.update(
            {
                "status": "method_unavailable",
                "error": f"{type(exc).__name__}: {exc}",
                "reconstruction_seconds": time.perf_counter() - recon_start,
                "cpd": None,
                "knn": None,
                "distortion": None,
            }
        )
    except Exception as exc:  # noqa: BLE001 - experiments should continue.
        row.update(
            {
                "status": "reconstruction_error",
                "error": f"{type(exc).__name__}: {exc}",
                "reconstruction_seconds": time.perf_counter() - recon_start,
                "cpd": None,
                "knn": None,
                "distortion": None,
            }
        )


def _pipeline_denoise_specs(
    denoise_specs: list[Spec],
    *,
    include_raw_baseline: bool,
) -> list[Mapping[str, Any]]:
    specs: list[Mapping[str, Any]] = []
    if include_raw_baseline:
        specs.append({"_label": "none", "method": None})
    specs.extend(denoise_specs)
    return specs


def _add_seed_if_supported(params: Spec, method: str, seed: int) -> None:
    """Add seed to scorer params only when the scorer accepts it."""
    if "seed" in params:
        return
    from spatial_graph_algorithms.denoise import EdgeScorer

    scorer = EdgeScorer()
    if not hasattr(scorer, method):
        return
    signature = inspect.signature(getattr(scorer, method))
    if "seed" in signature.parameters:
        params["seed"] = seed


def _expand_single_grid(
    *,
    base: Mapping[str, Any] | None,
    vary: Mapping[str, Iterable[Any]] | None,
    cases: Iterable[Mapping[str, Any]] | None,
) -> list[Spec]:
    specs: list[Spec] = []
    base_dict = dict(base or {})

    if vary:
        keys = list(vary)
        values = [list(vary[key]) for key in keys]
        for combo in itertools.product(*values):
            spec = dict(base_dict)
            spec.update(dict(zip(keys, combo)))
            specs.append(spec)
    elif base is not None:
        specs.append(base_dict)

    if cases is not None:
        for case in cases:
            spec = dict(base_dict)
            spec.update(dict(case))
            specs.append(spec)
    return specs


def _with_label(spec: Spec) -> Spec:
    _ensure_label(spec, label_keys=None)
    return spec


def _ensure_label(spec: Spec, *, label_keys: Iterable[str] | None) -> None:
    if spec.get("_label"):
        return
    spec["_label"] = _make_label(spec, label_keys=label_keys)


def _make_label(spec: Mapping[str, Any], *, label_keys: Iterable[str] | None) -> str:
    keys = [key for key in (label_keys or spec.keys()) if not str(key).startswith("_")]
    if not keys:
        return "case"
    return "__".join(f"{key}={_label_value(spec[key])}" for key in keys if key in spec)


def _label_value(value: Any) -> str:
    text = str(value)
    return (
        text.replace(" ", "-")
        .replace("/", "-")
        .replace("\\", "-")
        .replace("=", "-")
        .replace(",", "-")
    )


def _public_params(spec: Mapping[str, Any]) -> Spec:
    return {key: value for key, value in spec.items() if not str(key).startswith("_")}


def _base_row(
    *,
    graph_spec: Mapping[str, Any],
    recon_spec: Mapping[str, Any],
    seed: int,
    status: str,
    error: str | None,
    generation_seconds: float | None,
) -> Spec:
    recon_params = _public_params(recon_spec)
    row: Spec = {
        "graph_label": graph_spec["_label"],
        "reconstruction_label": recon_spec["_label"],
        "seed": seed,
        "method": recon_params.get("method"),
        "status": status,
        "error": error,
        "generation_seconds": generation_seconds,
        "reconstruction_seconds": None,
    }
    row.update({f"graph_{key}": value for key, value in _public_params(graph_spec).items()})
    row.update({f"recon_{key}": value for key, value in recon_params.items()})
    return row


def _base_denoise_row(
    *,
    graph_spec: Mapping[str, Any],
    denoise_spec: Mapping[str, Any],
    seed: int,
    status: str,
    error: str | None,
    generation_seconds: float | None,
) -> Spec:
    denoise_params = _public_params(denoise_spec)
    row: Spec = {
        "graph_label": graph_spec["_label"],
        "denoise_label": denoise_spec["_label"],
        "seed": seed,
        "method": denoise_params.get("method"),
        "status": status,
        "error": error,
        "generation_seconds": generation_seconds,
        "score_seconds": None,
        "filter_seconds": None,
    }
    row.update({f"graph_{key}": value for key, value in _public_params(graph_spec).items()})
    row.update({f"denoise_{key}": value for key, value in denoise_params.items()})
    return row


def _base_pipeline_row(
    *,
    graph_spec: Mapping[str, Any],
    denoise_spec: Mapping[str, Any],
    recon_spec: Mapping[str, Any],
    seed: int,
    status: str,
    error: str | None,
    generation_seconds: float | None,
) -> Spec:
    denoise_params = _public_params(denoise_spec)
    recon_params = _public_params(recon_spec)
    denoise_label = str(denoise_spec.get("_label", "none"))
    row: Spec = {
        "graph_label": graph_spec["_label"],
        "denoise_label": denoise_label,
        "reconstruction_label": recon_spec["_label"],
        "seed": seed,
        "method": recon_params.get("method"),
        "denoise_method": denoise_params.get("method"),
        "status": status,
        "error": error,
        "generation_seconds": generation_seconds,
        "score_seconds": None,
        "filter_seconds": None,
        "reconstruction_seconds": None,
    }
    row.update({f"graph_{key}": value for key, value in _public_params(graph_spec).items()})
    row.update({f"denoise_{key}": value for key, value in denoise_params.items()})
    row.update({f"recon_{key}": value for key, value in recon_params.items()})
    return row


__all__ = [
    "ComparisonResult",
    "dry_run_comparison",
    "parameter_grid",
    "run_comparison",
    "run_denoise_comparison",
    "run_pipeline_comparison",
]
