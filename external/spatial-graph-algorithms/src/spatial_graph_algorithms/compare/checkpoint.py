"""Crash-safe append log for resuming long benchmark-gym runs.

A benchmark suite can take many hours. :func:`run_suite` accumulates result rows
in memory and only returns them at the end, so an interrupted run loses
everything. This module persists each completed row to a newline-delimited JSON
(JSONL) file *as it finishes*. JSONL is used instead of Parquet because a single
line can be appended and ``fsync``-ed atomically, so an interrupt mid-write
corrupts at most the final (incomplete) line, which is skipped on reload.

A row is keyed by the work it represents — ``(suite, graph_id, seed,
denoise_label, reconstruction_label)`` — so a resumed run can skip rows that are
already present rather than recomputing them.
"""

from __future__ import annotations

import datetime
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

Row = dict[str, Any]

_KEY_FIELDS = ("suite", "graph_id", "seed", "denoise_label", "reconstruction_label")


def row_key(row: Mapping[str, Any]) -> str:
    """Return the deterministic checkpoint key for a result *row*.

    The key is the ``|``-joined string of the identifying fields. Fields absent
    from *row* (for example ``denoise_label`` on a reconstruction-only row)
    contribute an empty segment, so keys are consistent across tasks.

    Parameters
    ----------
    row : Mapping
        A result row (or a partial row carrying just the identifying fields).

    Returns
    -------
    str
        Stable key identifying the unit of work.

    Examples
    --------
    >>> row_key({"suite": "smoke", "graph_id": "graph_000", "seed": 1})
    'smoke|graph_000|1||'
    """
    return "|".join(str(row.get(field, "")) for field in _KEY_FIELDS)


def combo_key(
    suite: str,
    graph_id: str,
    seed: Any,
    *,
    denoise_label: str | None = None,
    reconstruction_label: str | None = None,
) -> str:
    """Build a checkpoint key from identifying parts without a full row.

    Used to test whether a unit of work is already done *before* loading the
    graph or running anything. The arguments mirror the fields written onto a
    result row, so the result matches :func:`row_key` of the eventual row.

    Parameters
    ----------
    suite : str
        Suite name.
    graph_id : str
        Graph identifier.
    seed : Any
        Graph seed (``None`` for experimental graphs).
    denoise_label : str, optional
        Denoise spec label; omit for reconstruction-only rows.
    reconstruction_label : str, optional
        Reconstruction spec label; omit for denoise-only rows.

    Returns
    -------
    str
        Key matching :func:`row_key` of the corresponding result row.
    """
    partial: Row = {"suite": suite, "graph_id": graph_id, "seed": seed}
    if denoise_label is not None:
        partial["denoise_label"] = denoise_label
    if reconstruction_label is not None:
        partial["reconstruction_label"] = reconstruction_label
    return row_key(partial)


def load_completed(path: str | Path) -> dict[str, Row]:
    """Load already-completed rows keyed by :func:`row_key`.

    A truncated final line (from an interrupted write) is ignored.

    Parameters
    ----------
    path : str or Path
        JSONL checkpoint file. A missing file yields an empty mapping.

    Returns
    -------
    dict
        Mapping of checkpoint key to the recorded row. Later duplicates win.

    Examples
    --------
    >>> load_completed("does-not-exist.jsonl")
    {}
    """
    path = Path(path)
    if not path.exists():
        return {}
    completed: dict[str, Row] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # Trailing partial line from an interrupted write; ignore it.
                continue
            row.pop("_checkpoint_ts", None)
            completed[row_key(row)] = row
    return completed


def append_row(path: str | Path, row: Mapping[str, Any]) -> None:
    """Append a single result *row* to the JSONL checkpoint at *path*.

    The write is flushed and ``fsync``-ed so an interrupt cannot leave a
    half-written line that is mistaken for valid data on reload.

    Parameters
    ----------
    path : str or Path
        JSONL checkpoint file. Parent directories are created if needed.
    row : Mapping
        Result row to persist. NumPy scalars and arrays are converted to native
        JSON types.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
    payload = {**dict(row), "_checkpoint_ts": ts}
    line = json.dumps(payload, default=_json_default)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _json_default(value: Any) -> Any:
    """Serialise NumPy scalars/arrays that are not natively JSON serialisable."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


class CheckpointWriter:
    """Track completed rows and append new ones to a JSONL checkpoint.

    Parameters
    ----------
    path : str or Path
        JSONL checkpoint file for one ``(suite, task)`` pair.
    resume : bool
        If ``True``, load existing rows so completed work is skipped and new
        rows are appended. If ``False``, any existing file is truncated first so
        the run starts clean (but is still resumable later).

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as tmp:
    ...     w = CheckpointWriter(Path(tmp) / "smoke__denoise.jsonl", resume=True)
    ...     w.record({"suite": "smoke", "graph_id": "g0", "seed": 1, "status": "ok"})
    ...     w.has(combo_key("smoke", "g0", 1))
    True
    """

    def __init__(self, path: str | Path, *, resume: bool) -> None:
        self.path = Path(path)
        if resume:
            self.completed = load_completed(self.path)
        else:
            self.completed = {}
            if self.path.exists():
                self.path.unlink()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def has(self, key: str) -> bool:
        """Return ``True`` if *key* has already been recorded."""
        return key in self.completed

    def get(self, key: str) -> Row:
        """Return the recorded row for *key*."""
        return self.completed[key]

    def record(self, row: Mapping[str, Any]) -> None:
        """Persist *row* to disk and remember it as completed."""
        append_row(self.path, row)
        self.completed[row_key(row)] = dict(row)


__all__ = [
    "CheckpointWriter",
    "append_row",
    "combo_key",
    "load_completed",
    "row_key",
]
