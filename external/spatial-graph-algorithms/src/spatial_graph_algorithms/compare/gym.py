"""Manifest-driven benchmark gym for denoising and reconstruction comparisons."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from spatial_graph_algorithms.denoise import EdgeFilterer, score_edges
from spatial_graph_algorithms.metrics import evaluate, evaluate_denoising
from spatial_graph_algorithms.reconstruct import reconstruct

from . import ComparisonResult
from .benchmark_io import load_benchmark_graph
from .checkpoint import CheckpointWriter, combo_key
from .datasets import load_experimental_dataset

Spec = dict[str, Any]
BenchmarkTask = Literal["denoise", "reconstruction", "pipeline"]

# Spec keys that configure the runner rather than the underlying call. They must
# be stripped before forwarding a spec as kwargs to score_edges()/reconstruct().
_GUARD_KEYS = ("max_nodes", "max_edges")


@dataclass
class BenchmarkSuite:
    """Describe a materialized benchmark suite.

    Parameters
    ----------
    name : str
        Stable suite name.
    root : pathlib.Path
        Directory containing the manifest and graph files.
    manifest : dict
        Parsed manifest payload.

    Examples
    --------
    >>> suite = BenchmarkSuite(name="demo", root=Path("."), manifest={"name": "demo"})
    >>> suite.name
    'demo'
    """

    name: str
    root: Path
    manifest: dict[str, Any]

    @property
    def description(self) -> str:
        """Return the suite description from the manifest."""
        return str(self.manifest.get("description", ""))

    @property
    def rationale(self) -> str:
        """Return the suite rationale from the manifest."""
        return str(self.manifest.get("rationale", ""))

    @property
    def graph_paths(self) -> list[Path]:
        """Return materialized graph directories declared by the manifest."""
        raw_paths = self.manifest.get("graph_paths", [])
        return [(self.root / path).resolve() for path in raw_paths]

    @property
    def tasks(self) -> dict[str, Any]:
        """Return task definitions keyed by task name."""
        return dict(self.manifest.get("tasks", {}))


def list_suites(*, benchmark_root: str | Path = "data/benchmark") -> list[str]:
    """List benchmark suites with manifests under *benchmark_root*.

    Parameters
    ----------
    benchmark_root : str or Path
        Directory containing suite subdirectories. Default is
        ``"data/benchmark"``.

    Returns
    -------
    list of str
        Suite names sorted alphabetically.

    Examples
    --------
    >>> isinstance(list_suites(), list)
    True
    """
    root = Path(benchmark_root)
    if not root.exists():
        return []
    suites = []
    for child in root.iterdir():
        if child.is_dir() and _manifest_path(child) is not None:
            suites.append(child.name)
    return sorted(suites)


def load_suite(
    suite: str | Path,
    *,
    benchmark_root: str | Path = "data/benchmark",
) -> BenchmarkSuite:
    """Load a benchmark suite manifest by name or path.

    Parameters
    ----------
    suite : str or Path
        Suite name under *benchmark_root*, suite directory, or manifest file.
    benchmark_root : str or Path
        Directory searched when *suite* is a name. Default is
        ``"data/benchmark"``.

    Returns
    -------
    BenchmarkSuite
        Parsed suite definition.

    Raises
    ------
    FileNotFoundError
        If no manifest can be found.
    ValueError
        If the manifest does not contain a ``name``.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as tmp:
    ...     root = Path(tmp) / "demo"
    ...     root.mkdir()
    ...     _ = (root / "manifest.json").write_text('{"name": "demo"}')
    ...     suite = load_suite(root)
    >>> suite.name
    'demo'
    """
    path = Path(suite)
    if path.is_file():
        manifest_path = path
        root = path.parent
    else:
        root = path if path.exists() else Path(benchmark_root) / str(suite)
        manifest_path = _manifest_path(root)
        if manifest_path is None:
            raise FileNotFoundError(f"No manifest found for benchmark suite: {suite}")

    manifest = _read_manifest(manifest_path)
    name = manifest.get("name")
    if not name:
        raise ValueError(f"Benchmark manifest must contain a name: {manifest_path}")
    return BenchmarkSuite(name=str(name), root=root.resolve(), manifest=manifest)


def run_suite(
    suite: str | Path | BenchmarkSuite,
    *,
    task: BenchmarkTask,
    benchmark_root: str | Path = "data/benchmark",
    k_neighbors: int = 15,
    compute_distortion: bool = False,
    checkpoint_dir: str | Path | None = None,
    resume: bool = True,
    verbose: bool = True,
) -> ComparisonResult:
    """Run one benchmark task over a materialized suite.

    Parameters
    ----------
    suite : str, Path, or BenchmarkSuite
        Suite name, manifest path, suite directory, or loaded suite.
    task : {"denoise", "reconstruction", "pipeline"}
        Benchmark task to run.
    benchmark_root : str or Path
        Suite root used when *suite* is a name. Default is
        ``"data/benchmark"``.
    k_neighbors : int
        Number of neighbours for KNN reconstruction quality.
    compute_distortion : bool
        Whether to compute O(n²) distortion during reconstruction tasks.
    checkpoint_dir : str or Path, optional
        Directory for a crash-safe JSONL checkpoint. When given, every finished
        row is appended to ``<checkpoint_dir>/<suite>__<task>.jsonl`` as it
        completes so an interrupted run can be resumed without lost work.
    resume : bool
        When ``True`` (default) and *checkpoint_dir* is set, rows already
        present in the checkpoint are reused instead of recomputed. When
        ``False`` any existing checkpoint is truncated before the run.
    verbose : bool
        If ``True``, print one progress line per row.

    Returns
    -------
    ComparisonResult
        Tidy benchmark results.

    Raises
    ------
    ValueError
        If the task is unsupported or the suite has no materialized graphs.

    Examples
    --------
    >>> run_suite("missing", task="denoise")  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    FileNotFoundError: ...
    """
    loaded = suite if isinstance(suite, BenchmarkSuite) else load_suite(
        suite, benchmark_root=benchmark_root
    )
    graph_refs = _suite_graph_refs(loaded)
    if not graph_refs:
        raise ValueError(
            f"Benchmark suite {loaded.name!r} has no graph_paths or real_datasets."
        )

    writer = None
    if checkpoint_dir is not None:
        path = Path(checkpoint_dir) / f"{loaded.name}__{task}.jsonl"
        writer = CheckpointWriter(path, resume=resume)

    if task == "denoise":
        if loaded.manifest.get("kind") == "experimental":
            raise ValueError("Experimental suites do not support denoise-only F1/AUC tasks.")
        rows = _run_denoise_suite(loaded, graph_refs, writer=writer, verbose=verbose)
    elif task == "reconstruction":
        rows = _run_reconstruction_suite(
            loaded,
            graph_refs,
            k_neighbors=k_neighbors,
            compute_distortion=compute_distortion,
            max_eval_nodes=_task_option(loaded, task, "max_eval_nodes"),
            writer=writer,
            verbose=verbose,
        )
    elif task == "pipeline":
        rows = _run_pipeline_suite(
            loaded,
            graph_refs,
            k_neighbors=k_neighbors,
            compute_distortion=compute_distortion,
            max_eval_nodes=_task_option(loaded, task, "max_eval_nodes"),
            writer=writer,
            verbose=verbose,
        )
    else:
        raise ValueError(f"Unsupported benchmark task: {task!r}")

    return ComparisonResult(df=pd.DataFrame(rows))


def _run_denoise_suite(
    suite: BenchmarkSuite,
    graph_paths: Iterable[Path | str],
    *,
    writer: CheckpointWriter | None,
    verbose: bool,
) -> list[Spec]:
    denoise_specs = _task_specs(suite, "denoise", "denoise_specs")
    graph_refs = list(graph_paths)
    rows: list[Spec] = []
    total = len(graph_refs) * len(denoise_specs)
    completed = 0

    for graph_path in graph_refs:
        light = _light_metadata(suite, graph_path)
        keys = [
            combo_key(suite.name, light["graph_id"], light["seed"],
                      denoise_label=_spec_label(spec, "denoise"))
            for spec in denoise_specs
        ]
        if _all_done(writer, keys):
            for key in keys:
                completed += 1
                row = writer.get(key)
                rows.append(row)
                _print_gym_row(completed, total, row, cached=True, verbose=verbose)
            continue

        sg, graph_meta = _load_suite_graph(suite, graph_path)
        for denoise_spec, key in zip(denoise_specs, keys):
            completed += 1
            if writer is not None and writer.has(key):
                row = writer.get(key)
                rows.append(row)
                _print_gym_row(completed, total, row, cached=True, verbose=verbose)
                continue
            row = _base_row(suite, graph_path, graph_meta)
            row.update(_denoise_row_fields(denoise_spec))
            method = str(denoise_spec.get("method"))
            score_kwargs = _public_params(denoise_spec)
            score_kwargs.pop("method", None)
            for guard in _GUARD_KEYS:
                score_kwargs.pop(guard, None)
            fraction = float(score_kwargs.pop("fraction_to_remove", 0.05))
            too_large = _too_large(sg, denoise_spec)
            if too_large is not None:
                row.update(_skip_fields(too_large))
            else:
                try:
                    score_start = time.perf_counter()
                    scores = score_edges(sg, method=method, **score_kwargs)
                    row["score_seconds"] = time.perf_counter() - score_start

                    filter_start = time.perf_counter()
                    sg_clean = EdgeFilterer().by_fraction(
                        sg, scores, fraction=fraction, method=method
                    )
                    row["filter_seconds"] = time.perf_counter() - filter_start

                    report = evaluate_denoising(sg_clean, scores=scores, method=method)
                    row.update(report or {})
                    row["status"] = "ok"
                    row["error"] = None
                except Exception as exc:  # noqa: BLE001 - benchmark rows are isolated.
                    row.update(_error_fields("denoise_error", exc))
            _record(writer, row)
            rows.append(row)
            _print_gym_row(completed, total, row, verbose=verbose)
    return rows


def _run_reconstruction_suite(
    suite: BenchmarkSuite,
    graph_paths: Iterable[Path | str],
    *,
    k_neighbors: int,
    compute_distortion: bool,
    max_eval_nodes: int | None,
    writer: CheckpointWriter | None,
    verbose: bool,
) -> list[Spec]:
    reconstruction_specs = _task_specs(suite, "reconstruction", "reconstruction_specs")
    graph_refs = list(graph_paths)
    rows: list[Spec] = []
    total = len(graph_refs) * len(reconstruction_specs)
    completed = 0

    for graph_path in graph_refs:
        light = _light_metadata(suite, graph_path)
        keys = [
            combo_key(suite.name, light["graph_id"], light["seed"],
                      reconstruction_label=_spec_label(spec, "reconstruction"))
            for spec in reconstruction_specs
        ]
        if _all_done(writer, keys):
            for key in keys:
                completed += 1
                row = writer.get(key)
                rows.append(row)
                _print_gym_row(completed, total, row, cached=True, verbose=verbose)
            continue

        sg, graph_meta = _load_suite_graph(suite, graph_path)
        for recon_spec, key in zip(reconstruction_specs, keys):
            completed += 1
            if writer is not None and writer.has(key):
                row = writer.get(key)
                rows.append(row)
                _print_gym_row(completed, total, row, cached=True, verbose=verbose)
                continue
            row = _base_row(suite, graph_path, graph_meta)
            row.update(_reconstruction_row_fields(recon_spec))
            row.update(
                _reconstruct_and_evaluate(
                    sg,
                    recon_spec,
                    seed=_seed_from_metadata(graph_meta),
                    k_neighbors=k_neighbors,
                    compute_distortion=compute_distortion,
                    max_eval_nodes=max_eval_nodes,
                )
            )
            _record(writer, row)
            rows.append(row)
            _print_gym_row(completed, total, row, verbose=verbose)
    return rows


def _run_pipeline_suite(
    suite: BenchmarkSuite,
    graph_paths: Iterable[Path | str],
    *,
    k_neighbors: int,
    compute_distortion: bool,
    max_eval_nodes: int | None,
    writer: CheckpointWriter | None,
    verbose: bool,
) -> list[Spec]:
    denoise_specs = _task_specs(suite, "pipeline", "denoise_specs")
    reconstruction_specs = _task_specs(suite, "pipeline", "reconstruction_specs")
    recon_labels = [_spec_label(spec, "reconstruction") for spec in reconstruction_specs]
    graph_refs = list(graph_paths)
    rows: list[Spec] = []
    total = len(graph_refs) * len(reconstruction_specs) * (len(denoise_specs) + 1)
    completed = 0

    for graph_path in graph_refs:
        light = _light_metadata(suite, graph_path)
        gid, seed_meta = light["graph_id"], light["seed"]
        variant_labels = ["none"] + [_spec_label(spec, "denoise") for spec in denoise_specs]

        def _combo(dlabel: str, rlabel: str) -> str:
            return combo_key(suite.name, gid, seed_meta,
                             denoise_label=dlabel, reconstruction_label=rlabel)

        all_keys = [_combo(dl, rl) for dl in variant_labels for rl in recon_labels]
        if _all_done(writer, all_keys):
            for key in all_keys:
                completed += 1
                row = writer.get(key)
                rows.append(row)
                _print_gym_row(completed, total, row, cached=True, verbose=verbose)
            continue

        sg, graph_meta = _load_suite_graph(suite, graph_path)
        seed = _seed_from_metadata(graph_meta)

        # Each variant is (denoise_label, denoise_fields, sg_or_None, timing, override).
        # ``sg_or_None`` is None when the variant's rows are all cached or skipped.
        variants: list[tuple[str, Spec, Any, Spec, tuple[str, str] | None]] = [
            ("none", {"denoise_label": "none", "denoise_method": None}, sg,
             {"score_seconds": 0.0, "filter_seconds": 0.0}, None)
        ]
        for denoise_spec in denoise_specs:
            dlabel = _spec_label(denoise_spec, "denoise")
            denoise_fields = _denoise_row_fields(denoise_spec)
            variant_keys = [_combo(dlabel, rl) for rl in recon_labels]
            if _all_done(writer, variant_keys):
                variants.append((dlabel, denoise_fields, None, {}, None))
                continue
            too_large = _too_large(sg, denoise_spec)
            if too_large is not None:
                variants.append((dlabel, denoise_fields, None, {},
                                 ("skipped_too_large", too_large)))
                continue
            method = str(denoise_spec.get("method"))
            score_kwargs = _public_params(denoise_spec)
            score_kwargs.pop("method", None)
            for guard in _GUARD_KEYS:
                score_kwargs.pop(guard, None)
            fraction = float(score_kwargs.pop("fraction_to_remove", 0.05))
            try:
                score_start = time.perf_counter()
                scores = score_edges(sg, method=method, **score_kwargs)
                score_seconds = time.perf_counter() - score_start
                filter_start = time.perf_counter()
                sg_clean = EdgeFilterer().by_fraction(
                    sg, scores, fraction=fraction, method=method
                )
                filter_seconds = time.perf_counter() - filter_start
                timing = {"score_seconds": score_seconds, "filter_seconds": filter_seconds}
                variants.append((dlabel, denoise_fields, sg_clean, timing, None))
            except Exception as exc:  # noqa: BLE001
                variants.append((dlabel, denoise_fields, None, {},
                                 ("denoise_error", f"{type(exc).__name__}: {exc}")))

        for dlabel, denoise_fields, sg_variant, timing, override in variants:
            for recon_spec, rlabel in zip(reconstruction_specs, recon_labels):
                completed += 1
                key = _combo(dlabel, rlabel)
                if writer is not None and writer.has(key):
                    row = writer.get(key)
                    rows.append(row)
                    _print_gym_row(completed, total, row, cached=True, verbose=verbose)
                    continue
                row = _base_row(suite, graph_path, graph_meta)
                row.update(denoise_fields)
                row.update(timing)
                row.update(_reconstruction_row_fields(recon_spec))
                if override is not None:
                    status, message = override
                    row.update({"status": status, "error": message})
                    row["reconstruction_seconds"] = None
                else:
                    row.update(
                        _reconstruct_and_evaluate(
                            sg_variant,
                            recon_spec,
                            seed=seed,
                            k_neighbors=k_neighbors,
                            compute_distortion=compute_distortion,
                            max_eval_nodes=max_eval_nodes,
                        )
                    )
                _record(writer, row)
                rows.append(row)
                _print_gym_row(completed, total, row, verbose=verbose)
    return rows


def _reconstruct_and_evaluate(
    sg: Any,
    recon_spec: Mapping[str, Any],
    *,
    seed: int | None,
    k_neighbors: int,
    compute_distortion: bool,
    max_eval_nodes: int | None = None,
) -> Spec:
    row: Spec = {}
    params = _public_params(recon_spec)
    method = params.pop("method", None)
    params.pop("seed", None)
    for guard in _GUARD_KEYS:
        params.pop(guard, None)
    if method is None:
        return {
            "status": "reconstruction_error",
            "error": "ValueError: reconstruction spec must include 'method'",
            "reconstruction_seconds": None,
        }
    too_large = _too_large(sg, recon_spec)
    if too_large is not None:
        return {**_skip_fields(too_large), "reconstruction_seconds": None}
    try:
        start = time.perf_counter()
        sg_rec = reconstruct(sg, method=str(method), seed=seed, **params)
        row["reconstruction_seconds"] = time.perf_counter() - start
        row.update(
            evaluate(
                sg_rec,
                k_neighbors=k_neighbors,
                compute_distortion=compute_distortion,
                max_eval_nodes=max_eval_nodes,
            )
        )
        row["status"] = "ok"
        row["error"] = None
    except ImportError as exc:
        row.update(_error_fields("method_unavailable", exc))
        row["reconstruction_seconds"] = time.perf_counter() - start
    except Exception as exc:  # noqa: BLE001
        row.update(_error_fields("reconstruction_error", exc))
        row["reconstruction_seconds"] = time.perf_counter() - start
    return row


def _task_specs(suite: BenchmarkSuite, task: str, key: str) -> list[Spec]:
    task_payload = suite.tasks.get(task, {})
    return [dict(spec) for spec in task_payload.get(key, suite.manifest.get(key, []))]


def _task_option(suite: BenchmarkSuite, task: str, key: str, default: Any = None) -> Any:
    """Return a scalar task option, falling back to the manifest top level."""
    task_payload = suite.tasks.get(task, {})
    if key in task_payload:
        return task_payload[key]
    return suite.manifest.get(key, default)


def _suite_graph_refs(suite: BenchmarkSuite) -> list[Path | str]:
    if suite.manifest.get("kind") == "experimental":
        return [str(name) for name in suite.manifest.get("real_datasets", [])]
    return suite.graph_paths


def _load_suite_graph(
    suite: BenchmarkSuite,
    graph_ref: Path | str,
) -> tuple[Any, Spec]:
    if suite.manifest.get("kind") == "experimental":
        dataset = str(graph_ref)
        sg = load_experimental_dataset(dataset)
        return sg, {
            "graph_id": dataset,
            "dataset": dataset,
            "n_nodes": sg.n_nodes,
            "n_edges": sg.n_edges,
        }
    path = graph_ref if isinstance(graph_ref, Path) else Path(graph_ref)
    return load_benchmark_graph(path), _graph_metadata(path)


def _base_row(
    suite: BenchmarkSuite,
    graph_path: Path | str,
    graph_meta: Mapping[str, Any],
) -> Spec:
    graph_name = graph_path.name if isinstance(graph_path, Path) else str(graph_path)
    graph_id = str(graph_meta.get("graph_id", graph_name))
    row: Spec = {
        "suite": suite.name,
        "difficulty": suite.manifest.get("difficulty"),
        "graph_id": graph_id,
        "graph_path": str(graph_path),
        "seed": graph_meta.get("seed"),
        "status": "planned",
        "error": None,
    }
    for key in (
        "n_nodes",
        "n_edges",
        "n_true_edges",
        "n_false_edges",
        "true_false_edge_ratio",
        "false_edge_rate_of_total",
    ):
        if key in graph_meta:
            row[key] = graph_meta[key]
    graph_spec = graph_meta.get("graph_spec", {})
    if isinstance(graph_spec, Mapping):
        row.update({f"graph_{key}": value for key, value in graph_spec.items()})
    return row


def _denoise_row_fields(spec: Mapping[str, Any]) -> Spec:
    params = _public_params(spec)
    label = str(spec.get("_label") or params.get("method") or "denoise")
    row = {
        "denoise_label": label,
        "denoise_method": params.get("method"),
        "score_seconds": None,
        "filter_seconds": None,
    }
    row.update({f"denoise_{key}": value for key, value in params.items()})
    return row


def _reconstruction_row_fields(spec: Mapping[str, Any]) -> Spec:
    params = _public_params(spec)
    label = str(spec.get("_label") or params.get("method") or "reconstruction")
    row = {
        "reconstruction_label": label,
        "method": params.get("method"),
        "reconstruction_seconds": None,
    }
    row.update({f"recon_{key}": value for key, value in params.items()})
    return row


def _public_params(spec: Mapping[str, Any]) -> Spec:
    return {key: value for key, value in spec.items() if not str(key).startswith("_")}


def _error_fields(status: str, exc: Exception) -> Spec:
    return {
        "status": status,
        "error": f"{type(exc).__name__}: {exc}",
    }


def _graph_metadata(path: Path) -> Spec:
    meta_path = path / "metadata.json"
    if not meta_path.exists():
        return {"graph_id": path.name}
    return json.loads(meta_path.read_text())


def _seed_from_metadata(metadata: Mapping[str, Any]) -> int | None:
    seed = metadata.get("seed")
    return None if seed is None else int(seed)


def _light_metadata(suite: BenchmarkSuite, graph_ref: Path | str) -> Spec:
    """Return a graph's ``graph_id`` and ``seed`` without loading its arrays.

    For synthetic suites this reads ``metadata.json``; for experimental suites
    the identifier is the dataset name and the seed is ``None``. Used to compute
    checkpoint keys before deciding whether the heavy graph load is needed.
    """
    if suite.manifest.get("kind") == "experimental":
        return {"graph_id": str(graph_ref), "seed": None}
    path = graph_ref if isinstance(graph_ref, Path) else Path(graph_ref)
    meta = _graph_metadata(path)
    return {"graph_id": str(meta.get("graph_id", path.name)), "seed": meta.get("seed")}


def _spec_label(spec: Mapping[str, Any], default: str) -> str:
    """Return the label a spec contributes to its result row's key."""
    params = _public_params(spec)
    return str(spec.get("_label") or params.get("method") or default)


def _too_large(sg: Any, spec: Mapping[str, Any]) -> str | None:
    """Return a reason string if *sg* exceeds the spec's size guard, else None."""
    max_nodes = spec.get("max_nodes")
    if max_nodes is not None and sg.n_nodes > int(max_nodes):
        return f"n_nodes={sg.n_nodes} exceeds max_nodes={int(max_nodes)}"
    max_edges = spec.get("max_edges")
    if max_edges is not None and sg.n_edges > int(max_edges):
        return f"n_edges={sg.n_edges} exceeds max_edges={int(max_edges)}"
    return None


def _skip_fields(reason: str) -> Spec:
    """Return the terminal fields marking a row as skipped for being too large."""
    return {"status": "skipped_too_large", "error": reason}


def _all_done(writer: CheckpointWriter | None, keys: Iterable[str]) -> bool:
    """Return ``True`` if *writer* has already recorded every key in *keys*."""
    return writer is not None and all(writer.has(key) for key in keys)


def _record(writer: CheckpointWriter | None, row: Mapping[str, Any]) -> None:
    """Append *row* to the checkpoint if one is active."""
    if writer is not None:
        writer.record(row)


def _manifest_path(root: Path) -> Path | None:
    for name in ("manifest.json", "manifest.yaml", "manifest.yml"):
        path = root / name
        if path.exists():
            return path
    return None


def _read_manifest(path: Path) -> dict[str, Any]:
    if path.suffix == ".json":
        return json.loads(path.read_text())
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "YAML benchmark manifests require PyYAML. Use manifest.json or install PyYAML."
        ) from exc
    return yaml.safe_load(path.read_text())


def _print_gym_row(
    completed: int,
    total: int,
    row: Mapping[str, Any],
    *,
    cached: bool = False,
    verbose: bool,
) -> None:
    if not verbose:
        return
    status = row.get("status", "?")
    if cached:
        status = f"{status} (cached)"
    label = row.get("denoise_label") or row.get("reconstruction_label") or row.get("method")
    print(f"[{completed}/{total}] {row.get('suite')} | {row.get('graph_id')} | {label} | {status}")


__all__ = ["BenchmarkSuite", "list_suites", "load_suite", "run_suite"]
