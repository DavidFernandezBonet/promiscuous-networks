"""False-edge injection policies for simulation graphs."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import combinations

import numpy as np

Edge = tuple[int, int]


def _edge(i: int, j: int) -> Edge:
    return (i, j) if i < j else (j, i)


def _resolve_false_edge_count(
    edge_count: int,
    false_edges_number: int | None,
    false_edge_fraction: float | None,
    false_edge_ratio: float | None,
    false_edges_fraction: float | None,
) -> int:
    provided = [
        false_edges_number is not None,
        false_edge_fraction is not None,
        false_edge_ratio is not None,
        false_edges_fraction is not None,
    ]
    if sum(provided) > 1:
        raise ValueError(
            "Provide only one of false_edges_number, false_edge_fraction, "
            "false_edge_ratio, or false_edges_fraction"
        )
    if false_edges_number is not None:
        if false_edges_number < 0:
            raise ValueError("false_edges_number must be >= 0")
        return int(false_edges_number)
    if false_edge_fraction is not None:
        if false_edge_fraction < 0 or false_edge_fraction >= 1:
            raise ValueError("false_edge_fraction must satisfy 0 <= value < 1")
        return int(round(edge_count * false_edge_fraction / (1.0 - false_edge_fraction)))
    if false_edge_ratio is not None:
        if false_edge_ratio < 0:
            raise ValueError("false_edge_ratio must be >= 0")
        return int(round(edge_count * false_edge_ratio))
    if false_edges_fraction is not None:
        if false_edges_fraction < 0:
            raise ValueError("false_edges_fraction must be >= 0")
        return int(round(edge_count * false_edges_fraction))
    return 0


def _candidate_edges_unipartite(n_nodes: int, existing: set[Edge]) -> list[Edge]:
    return [e for e in combinations(range(n_nodes), 2) if e not in existing]


def _candidate_edges_bipartite(n_nodes: int, existing: set[Edge], ratio: int) -> list[Edge]:
    split = n_nodes // ratio
    if split <= 0 or split >= n_nodes:
        raise ValueError("Invalid bipartite_ratio for false-edge injection")
    candidates = []
    for i in range(split):
        for j in range(split, n_nodes):
            e = _edge(i, j)
            if e not in existing:
                candidates.append(e)
    return candidates


def _candidate_space_size(n_nodes: int, *, is_bipartite: bool, ratio: int) -> int:
    if is_bipartite:
        split = n_nodes // ratio
        if split <= 0 or split >= n_nodes:
            raise ValueError("Invalid bipartite_ratio for false-edge injection")
        return split * (n_nodes - split)
    return n_nodes * (n_nodes - 1) // 2


def _draw_candidate_edge(
    n_nodes: int,
    *,
    is_bipartite: bool,
    ratio: int,
    rng: np.random.Generator,
) -> Edge:
    if is_bipartite:
        split = n_nodes // ratio
        return int(rng.integers(0, split)), int(rng.integers(split, n_nodes))

    a = int(rng.integers(0, n_nodes))
    b = int(rng.integers(0, n_nodes - 1))
    if b >= a:
        b += 1
    return _edge(a, b)


def _sample_false_edges_rejection(
    *,
    n_nodes: int,
    existing: set[Edge],
    requested: int,
    is_bipartite: bool,
    ratio: int,
    candidate_space_size: int,
    rng: np.random.Generator,
) -> set[Edge]:
    """Sample false edges without materialising the candidate space."""
    false_edges: set[Edge] = set()
    available = candidate_space_size - len(existing)
    acceptance_rate = max(available / candidate_space_size, np.finfo(float).eps)
    max_attempts = max(10_000, int(np.ceil(requested * 4 / acceptance_rate)))

    attempts = 0
    while len(false_edges) < requested and attempts < max_attempts:
        attempts += 1
        candidate = _draw_candidate_edge(
            n_nodes,
            is_bipartite=is_bipartite,
            ratio=ratio,
            rng=rng,
        )
        if candidate not in existing and candidate not in false_edges:
            false_edges.add(candidate)

    return false_edges


def inject_false_edges(
    edges: Iterable[Edge],
    *,
    n_nodes: int,
    is_bipartite: bool,
    bipartite_ratio: int,
    false_edges_number: int | None,
    rng: np.random.Generator,
    false_edge_fraction: float | None = None,
    false_edge_ratio: float | None = None,
    false_edges_fraction: float | None = None,
) -> tuple[set[Edge], set[Edge], int]:
    """Inject random false edges into an existing edge set.

    False edges are sampled uniformly from the set of non-existing edges
    (respecting bipartite structure when applicable) and added to the graph.
    They are returned as a separate set so callers can label them.

    Parameters
    ----------
    edges : iterable of (int, int)
        Existing (true) edges.  Each pair ``(i, j)`` is stored canonically
        as ``(min(i, j), max(i, j))``.
    n_nodes : int
        Total number of nodes.
    is_bipartite : bool
        If ``True``, false edges are sampled only between the two node
        partitions.
    bipartite_ratio : int
        Size ratio of the two partitions used to compute the split index.
        Ignored when *is_bipartite* is ``False``.
    false_edges_number : int or None
        Exact count of false edges to inject.
    false_edge_fraction : float or None
        Desired fraction of false edges among all final edges. For example,
        ``0.25`` requests a graph where false edges are 25% of the total edge
        set after injection. Mutually exclusive with the other false-edge
        count parameters.
    false_edge_ratio : float or None
        Number of false edges relative to existing true edges. For example,
        ``0.25`` requests 25 false edges per 100 true edges. Mutually
        exclusive with the other false-edge count parameters.
    false_edges_fraction : float or None
        Deprecated alias for ``false_edge_ratio``.
    rng : np.random.Generator
        Seeded random-number generator.

    Returns
    -------
    all_edges : set of (int, int)
        Original edges plus injected false edges.
    false_edges : set of (int, int)
        Only the injected false edges.
    requested_count : int
        Number of false edges that were requested (and injected).

    Raises
    ------
    ValueError
        If multiple false-edge count parameters are provided, if a false-edge
        parameter is outside its valid range, or if the requested count exceeds
        the available candidate space.
    """
    existing = {_edge(a, b) for a, b in edges}
    requested = _resolve_false_edge_count(
        edge_count=len(existing),
        false_edges_number=false_edges_number,
        false_edge_fraction=false_edge_fraction,
        false_edge_ratio=false_edge_ratio,
        false_edges_fraction=false_edges_fraction,
    )
    if requested == 0:
        return existing, set(), 0

    candidate_space_size = _candidate_space_size(
        n_nodes,
        is_bipartite=is_bipartite,
        ratio=bipartite_ratio,
    )
    available_candidates = candidate_space_size - len(existing)

    if requested > available_candidates:
        mode_label = "bipartite" if is_bipartite else "unipartite"
        raise ValueError(
            f"Requested {requested} false edges exceeds max allowed "
            f"{available_candidates} for {mode_label} candidate space"
        )

    if candidate_space_size <= 2_000_000 or requested > available_candidates // 4:
        if is_bipartite:
            candidates = _candidate_edges_bipartite(
                n_nodes=n_nodes, existing=existing, ratio=bipartite_ratio
            )
        else:
            candidates = _candidate_edges_unipartite(n_nodes=n_nodes, existing=existing)

        choice_idx = rng.choice(len(candidates), size=requested, replace=False)
        chosen = {candidates[int(i)] for i in np.atleast_1d(choice_idx)}
    else:
        chosen = _sample_false_edges_rejection(
            n_nodes=n_nodes,
            existing=existing,
            requested=requested,
            is_bipartite=is_bipartite,
            ratio=bipartite_ratio,
            candidate_space_size=candidate_space_size,
            rng=rng,
        )
        if len(chosen) < requested:
            raise RuntimeError(
                "Could not sample the requested false edges efficiently; "
                "the candidate space is too dense for rejection sampling"
            )
    return existing.union(chosen), chosen, requested
