# ruff: noqa
# local_walk_support.py
# ============================================================
# Local walk-support scoring for suspicious-edge detection
#
# Public ideas:
#   - score_local_walk_support(...)
#   - result.threshold_summary(threshold=1.0)
#   - result.suspicious_edges(threshold=1.0)
#   - prune_edges_below_threshold(...)
#
# Interpretation:
#   score > 1  : more local support than expected
#   score ~= 1 : about expected support
#   score < 1  : weaker than expected support, suspicious
# ============================================================

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Literal, Optional, Sequence

import networkx as nx
import numpy as np
import scipy.sparse

try:
    from numba import njit, prange, set_num_threads
except ImportError:  # pragma: no cover - exercised only when numba is absent

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda func: func

    prange = range

    def set_num_threads(_n):
        return None


AggMode = Literal["mean", "min", "max"]


# ============================================================
# Configuration and result containers
# ============================================================

@dataclass(frozen=True)
class EdgeSupportConfig:
    walk_len: int = 8
    walks_per_edge: int = 1000
    gamma: float = 0.85

    min_targets: int = 2
    min_moves: int = 2

    require_both: bool = False
    agg: AggMode = "mean"

    weight: Optional[str] = "weight"

    parallel: bool = True
    n_threads: Optional[int] = None


@dataclass
class EdgeSupportResult:
    edges: list[tuple[Any, Any]]
    scores: np.ndarray
    scored_mask: np.ndarray
    runtime_s: float
    config: EdgeSupportConfig

    def threshold_summary(self, threshold: float = 1.0, only_scored: bool = True) -> dict[str, Any]:
        """
        Summarise the threshold rule.

        For threshold=1:
            score < 1 means weaker support than expected.
            score > 1 means stronger support than expected.

        The estimated removal level is usually frac_below_threshold_scored.
        """
        scores = np.asarray(self.scores, dtype=np.float64)
        scored = np.asarray(self.scored_mask, dtype=bool)

        if only_scored:
            pool = scores[scored]
        else:
            pool = scores.copy()

        pool = pool[np.isfinite(pool)]

        if pool.size == 0:
            return {
                "threshold": float(threshold),
                "n_edges": int(len(scores)),
                "n_scored": int(scored.sum()),
                "n_pool": 0,
                "n_below_threshold": 0,
                "n_above_or_equal_threshold": 0,
                "frac_below_threshold": np.nan,
                "frac_above_or_equal_threshold": np.nan,
                "estimated_prune_fraction": np.nan,
            }

        below = pool < threshold
        above_or_equal = pool >= threshold

        n_below = int(below.sum())
        n_above_or_equal = int(above_or_equal.sum())

        return {
            "threshold": float(threshold),
            "n_edges": int(len(scores)),
            "n_scored": int(scored.sum()),
            "n_pool": int(pool.size),
            "n_below_threshold": n_below,
            "n_above_or_equal_threshold": n_above_or_equal,
            "frac_below_threshold": float(n_below / pool.size),
            "frac_above_or_equal_threshold": float(n_above_or_equal / pool.size),
            "estimated_prune_fraction": float(n_below / pool.size),
        }

    def suspicious_edges(
        self,
        threshold: float = 1.0,
        max_edges: Optional[int] = None,
    ) -> list[tuple[Any, Any, float]]:
        """
        Return scored edges with score < threshold, sorted from most suspicious upward.
        """
        rows = []
        for (u, v), s, ok in zip(self.edges, self.scores, self.scored_mask):
            if ok and np.isfinite(s) and s < threshold:
                rows.append((u, v, float(s)))

        rows.sort(key=lambda x: x[2])

        if max_edges is not None:
            rows = rows[: int(max_edges)]

        return rows

    def ranked_edges(self, only_scored: bool = True) -> list[tuple[Any, Any, float]]:
        """
        Return all edges sorted by ascending score.
        Lower score = more suspicious.
        """
        rows = []
        for (u, v), s, ok in zip(self.edges, self.scores, self.scored_mask):
            if only_scored and not ok:
                continue
            rows.append((u, v, float(s) if np.isfinite(s) else np.nan))

        rows.sort(key=lambda x: x[2] if np.isfinite(x[2]) else np.inf)
        return rows

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert result to a pandas DataFrame.
        Pandas is imported lazily so the core package does not require it unless used.
        """
        import pandas as pd

        return pd.DataFrame(
            {
                "u": [u for u, _ in self.edges],
                "v": [v for _, v in self.edges],
                "score": self.scores,
                "scored": self.scored_mask,
            }
        )


# ============================================================
# Public API
# ============================================================

def local_walk_support(
    adj: scipy.sparse.csr_matrix,
    *,
    walk_len: int = 8,
    walks_per_edge: int = 1_000,
    gamma: float = 0.85,
    min_targets: int = 2,
    min_moves: int = 2,
    require_both: bool = False,
    agg: str = "mean",
    sample_size: int | None = None,
    sample_fraction: float | None = None,
    seed: int = 123,
    parallel: bool = True,
    n_threads: int | None = None,
) -> dict[tuple[int, int], float]:
    """Score CSR adjacency edges by random-walk support. Low score = suspect."""
    result = local_walk_support_result(
        adj,
        walk_len=walk_len,
        walks_per_edge=walks_per_edge,
        gamma=gamma,
        min_targets=min_targets,
        min_moves=min_moves,
        require_both=require_both,
        agg=agg,
        sample_size=sample_size,
        sample_fraction=sample_fraction,
        seed=seed,
        parallel=parallel,
        n_threads=n_threads,
    )
    scores: dict[tuple[int, int], float] = {}
    for (u, v), s, ok in zip(result.edges, result.scores, result.scored_mask):
        if not ok or not np.isfinite(s):
            continue
        cu = int(u)
        cv = int(v)
        if cu == cv:
            continue
        key = (cu, cv) if cu < cv else (cv, cu)
        scores[key] = float(s)
    return scores


def edge_support(
    adj: scipy.sparse.csr_matrix,
    *,
    walk_len: int = 8,
    walks_per_edge: int = 1_000,
    gamma: float = 0.85,
    min_targets: int = 2,
    min_moves: int = 2,
    require_both: bool = False,
    agg: str = "mean",
    sample_size: int | None = None,
    sample_fraction: float | None = None,
    seed: int = 123,
    parallel: bool = True,
    n_threads: int | None = None,
) -> dict[tuple[int, int], float]:
    """Compatibility alias for :func:`local_walk_support`."""
    return local_walk_support(
        adj,
        walk_len=walk_len,
        walks_per_edge=walks_per_edge,
        gamma=gamma,
        min_targets=min_targets,
        min_moves=min_moves,
        require_both=require_both,
        agg=agg,
        sample_size=sample_size,
        sample_fraction=sample_fraction,
        seed=seed,
        parallel=parallel,
        n_threads=n_threads,
    )


def local_walk_support_result(
    adj: scipy.sparse.csr_matrix,
    *,
    walk_len: int = 8,
    walks_per_edge: int = 1_000,
    gamma: float = 0.85,
    min_targets: int = 2,
    min_moves: int = 2,
    require_both: bool = False,
    agg: str = "mean",
    sample_size: int | None = None,
    sample_fraction: float | None = None,
    seed: int = 123,
    parallel: bool = True,
    n_threads: int | None = None,
) -> EdgeSupportResult:
    """Return full local-walk-support diagnostics for a CSR adjacency matrix."""
    if not isinstance(adj, scipy.sparse.csr_matrix):
        raise TypeError("adj must be a csr_matrix")
    if adj.shape[0] != adj.shape[1]:
        raise ValueError("adj must be square")

    try:
        graph = nx.from_scipy_sparse_array(adj, create_using=nx.Graph)
    except Exception as exc:
        raise ValueError(f"Failed to convert adjacency to graph: {exc}") from exc

    config = EdgeSupportConfig(
        walk_len=walk_len,
        walks_per_edge=walks_per_edge,
        gamma=gamma,
        min_targets=min_targets,
        min_moves=min_moves,
        require_both=require_both,
        agg=agg,  # type: ignore[arg-type]
        weight="weight",
        parallel=parallel,
        n_threads=n_threads,
    )
    return score_local_walk_support(
        graph,
        config=config,
        edges_to_score=None,
        sample_size=sample_size,
        sample_fraction=sample_fraction,
        seed=seed,
    )


def edge_support_result(
    adj: scipy.sparse.csr_matrix,
    *,
    walk_len: int = 8,
    walks_per_edge: int = 1_000,
    gamma: float = 0.85,
    min_targets: int = 2,
    min_moves: int = 2,
    require_both: bool = False,
    agg: str = "mean",
    sample_size: int | None = None,
    sample_fraction: float | None = None,
    seed: int = 123,
    parallel: bool = True,
    n_threads: int | None = None,
) -> EdgeSupportResult:
    """Compatibility alias for :func:`local_walk_support_result`."""
    return local_walk_support_result(
        adj,
        walk_len=walk_len,
        walks_per_edge=walks_per_edge,
        gamma=gamma,
        min_targets=min_targets,
        min_moves=min_moves,
        require_both=require_both,
        agg=agg,
        sample_size=sample_size,
        sample_fraction=sample_fraction,
        seed=seed,
        parallel=parallel,
        n_threads=n_threads,
    )


def score_local_walk_support(
    graph_or_edges: nx.Graph | Iterable[tuple[Any, Any]],
    config: Optional[EdgeSupportConfig] = None,
    edges_to_score: Optional[Iterable[tuple[Any, Any]]] = None,
    sample_size: Optional[int] = None,
    sample_fraction: Optional[float] = None,
    seed: int = 123,
) -> EdgeSupportResult:
    """
    Score graph edges by local random-walk support.

    Parameters
    ----------
    graph_or_edges:
        Either a NetworkX graph or an iterable of edges.
        If an edge list is supplied, an undirected NetworkX graph is built from it.

    config:
        EdgeSupportConfig object.

    edges_to_score:
        Optional subset of edges to score.
        If None, all graph edges are candidates.

    sample_size:
        Optional number of candidate edges to sample before scoring.

    sample_fraction:
        Optional fraction of candidate edges to sample before scoring.

    seed:
        Sampling seed. The walk RNG seed is controlled by config through deterministic edge seeds.

    Returns
    -------
    EdgeSupportResult
    """
    if config is None:
        config = EdgeSupportConfig()

    _validate_config(config)

    if config.n_threads is not None:
        set_num_threads(int(config.n_threads))

    G = _as_graph(graph_or_edges, weight_attr=config.weight)

    if G.number_of_edges() == 0:
        raise ValueError("Cannot score an empty graph.")

    candidate_edges = _resolve_candidate_edges(G, edges_to_score)
    candidate_edges = _sample_edges(
        candidate_edges,
        sample_size=sample_size,
        sample_fraction=sample_fraction,
        seed=seed,
    )

    if len(candidate_edges) == 0:
        raise ValueError("No candidate edges to score.")

    t0 = time.perf_counter()

    node_order, node_to_idx, indices, indptr, weights, deg_w, total_deg_w = _graph_to_arrays(
        G,
        weight_attr=config.weight,
    )

    pair_idx = []
    kept_edges = []

    for u, v in candidate_edges:
        if u not in node_to_idx or v not in node_to_idx:
            continue
        if not G.has_edge(u, v):
            continue

        iu = node_to_idx[u]
        iv = node_to_idx[v]

        if iu == iv:
            continue

        pair_idx.append((iu, iv))
        kept_edges.append((u, v))

    if len(pair_idx) == 0:
        raise ValueError("None of the requested edges exist in the graph.")

    pair_idx = np.asarray(pair_idx, dtype=np.int32)

    directed_u = np.empty(2 * len(pair_idx), dtype=np.int32)
    directed_v = np.empty(2 * len(pair_idx), dtype=np.int32)

    directed_u[0::2] = pair_idx[:, 0]
    directed_v[0::2] = pair_idx[:, 1]

    directed_u[1::2] = pair_idx[:, 1]
    directed_v[1::2] = pair_idx[:, 0]

    if config.parallel:
        directed_scores = _score_directed_pairs_parallel(
            directed_u,
            directed_v,
            indices,
            indptr,
            weights,
            deg_w,
            float(total_deg_w),
            int(config.walk_len),
            int(config.walks_per_edge),
            float(config.gamma),
            np.uint64(seed),
            int(config.min_targets),
            int(config.min_moves),
        )
    else:
        directed_scores = _score_directed_pairs_serial(
            directed_u,
            directed_v,
            indices,
            indptr,
            weights,
            deg_w,
            float(total_deg_w),
            int(config.walk_len),
            int(config.walks_per_edge),
            float(config.gamma),
            np.uint64(seed),
            int(config.min_targets),
            int(config.min_moves),
        )

    scores = _aggregate_directed_scores(
        directed_scores,
        require_both=config.require_both,
        agg=config.agg,
    )

    scored_mask = np.isfinite(scores)
    runtime_s = time.perf_counter() - t0

    return EdgeSupportResult(
        edges=kept_edges,
        scores=scores.astype(np.float64),
        scored_mask=scored_mask,
        runtime_s=float(runtime_s),
        config=config,
    )


def score_edge_support(
    graph_or_edges: nx.Graph | Iterable[tuple[Any, Any]],
    config: Optional[EdgeSupportConfig] = None,
    edges_to_score: Optional[Iterable[tuple[Any, Any]]] = None,
    sample_size: Optional[int] = None,
    sample_fraction: Optional[float] = None,
    seed: int = 123,
) -> EdgeSupportResult:
    """Compatibility alias for :func:`score_local_walk_support`."""
    return score_local_walk_support(
        graph_or_edges,
        config=config,
        edges_to_score=edges_to_score,
        sample_size=sample_size,
        sample_fraction=sample_fraction,
        seed=seed,
    )


def estimate_threshold_prune_fraction(
    result: EdgeSupportResult,
    threshold: float = 1.0,
) -> float:
    """
    Convenience wrapper.

    Returns the fraction of scored edges with score < threshold.
    For threshold=1, this is the local-walk-support estimate of suspicious-edge mass.
    """
    summary = result.threshold_summary(threshold=threshold, only_scored=True)
    return float(summary["estimated_prune_fraction"])


def prune_edges_below_threshold(
    G: nx.Graph,
    result: EdgeSupportResult,
    threshold: float = 1.0,
    min_degree: int = 3,
    copy: bool = True,
) -> tuple[nx.Graph, dict[str, Any]]:
    """
    Remove scored edges with score < threshold, using a degree guard.

    Lower score = more suspicious.
    """
    G2 = G.copy() if copy else G

    ranked = result.suspicious_edges(threshold=threshold)
    requested = len(ranked)

    pruned = 0
    skipped_missing = 0
    skipped_degree_guard = 0

    removed_edges = []

    for u, v, score in ranked:
        if not G2.has_edge(u, v):
            skipped_missing += 1
            continue

        if G2.degree(u) > min_degree and G2.degree(v) > min_degree:
            G2.remove_edge(u, v)
            pruned += 1
            removed_edges.append((u, v, score))
        else:
            skipped_degree_guard += 1

    info = {
        "threshold": float(threshold),
        "requested": int(requested),
        "pruned": int(pruned),
        "skipped_missing": int(skipped_missing),
        "skipped_degree_guard": int(skipped_degree_guard),
        "min_degree": int(min_degree),
        "hit_rate": float(pruned / max(1, requested)),
        "removed_edges": removed_edges,
    }

    return G2, info


def downweight_edges_below_threshold(
    G: nx.Graph,
    result: EdgeSupportResult,
    threshold: float = 1.0,
    min_mult: float = 0.05,
    weight: str = "weight",
    copy: bool = True,
) -> tuple[nx.Graph, dict[str, Any]]:
    """
    Linearly downweight edges with score < threshold.

    The most suspicious edge receives multiplier min_mult.
    The least suspicious edge below the threshold receives multiplier near 1.
    """
    G2 = G.copy() if copy else G

    ranked = result.suspicious_edges(threshold=threshold)
    n = len(ranked)

    if n == 0:
        return G2, {
            "threshold": float(threshold),
            "requested": 0,
            "downweighted": 0,
            "min_mult": float(min_mult),
        }

    downweighted = 0
    skipped_missing = 0

    denom = max(1, n - 1)

    for rank, (u, v, score) in enumerate(ranked):
        if not G2.has_edge(u, v):
            skipped_missing += 1
            continue

        frac = rank / denom
        mult = float(min_mult + (1.0 - min_mult) * frac)

        d = G2.edges[u, v]
        w0 = float(d.get(weight, 1.0))

        if f"{weight}_orig" not in d:
            d[f"{weight}_orig"] = w0

        d[weight] = w0 * mult
        d["local_walk_support_score"] = float(score)
        d["local_walk_support_downweight_mult"] = float(mult)
        d["edge_support_score"] = float(score)
        d["edge_support_downweight_mult"] = float(mult)

        downweighted += 1

    info = {
        "threshold": float(threshold),
        "requested": int(n),
        "downweighted": int(downweighted),
        "skipped_missing": int(skipped_missing),
        "min_mult": float(min_mult),
    }

    return G2, info


# ============================================================
# Helpers: graph conversion and sampling
# ============================================================

def _validate_config(config: EdgeSupportConfig) -> None:
    if config.walk_len <= 0:
        raise ValueError("walk_len must be positive.")
    if config.walks_per_edge <= 0:
        raise ValueError("walks_per_edge must be positive.")
    if not (0.0 < config.gamma <= 1.0):
        raise ValueError("gamma must be in (0, 1].")
    if config.min_targets < 0:
        raise ValueError("min_targets must be non-negative.")
    if config.min_moves < 0:
        raise ValueError("min_moves must be non-negative.")
    if config.agg not in {"mean", "min", "max"}:
        raise ValueError("agg must be one of {'mean', 'min', 'max'}.")


def _as_graph(
    graph_or_edges: nx.Graph | Iterable[tuple[Any, Any]],
    weight_attr: Optional[str] = "weight",
) -> nx.Graph:
    if isinstance(graph_or_edges, nx.Graph):
        if graph_or_edges.is_directed():
            raise ValueError("Edge-support scoring expects an undirected graph.")
        return graph_or_edges

    G = nx.Graph()

    for e in graph_or_edges:
        if len(e) < 2:
            raise ValueError("Each edge must contain at least (u, v).")

        u = e[0]
        v = e[1]

        if len(e) >= 3 and weight_attr is not None:
            G.add_edge(u, v, **{weight_attr: float(e[2])})
        else:
            G.add_edge(u, v)

    return G


def _resolve_candidate_edges(
    G: nx.Graph,
    edges_to_score: Optional[Iterable[tuple[Any, Any]]] = None,
) -> list[tuple[Any, Any]]:
    if edges_to_score is None:
        return list(G.edges())

    out = []
    for u, v in edges_to_score:
        if G.has_edge(u, v):
            out.append((u, v))
    return out


def _sample_edges(
    edges: Sequence[tuple[Any, Any]],
    sample_size: Optional[int] = None,
    sample_fraction: Optional[float] = None,
    seed: int = 123,
) -> list[tuple[Any, Any]]:
    edges = list(edges)
    n = len(edges)

    if n == 0:
        return []

    if sample_size is not None and sample_fraction is not None:
        raise ValueError("Use either sample_size or sample_fraction, not both.")

    if sample_fraction is not None:
        f = float(sample_fraction)
        if not (0.0 < f <= 1.0):
            raise ValueError("sample_fraction must be in (0, 1].")
        sample_size = int(np.ceil(f * n))

    if sample_size is None:
        return edges

    sample_size = int(sample_size)

    if sample_size <= 0:
        return []

    if sample_size >= n:
        return edges

    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=sample_size, replace=False)
    return [edges[i] for i in idx]


def _graph_to_arrays(
    G: nx.Graph,
    weight_attr: Optional[str] = "weight",
):
    node_order = list(G.nodes())
    node_to_idx = {u: i for i, u in enumerate(node_order)}

    A = nx.to_scipy_sparse_array(
        G,
        nodelist=node_order,
        format="csr",
        weight=weight_attr,
        dtype=np.float64,
    )

    indices = A.indices.astype(np.int32)
    indptr = A.indptr.astype(np.int32)
    weights = A.data.astype(np.float32)

    if np.any(~np.isfinite(weights)):
        raise ValueError("Graph contains non-finite edge weights.")
    if np.any(weights < 0):
        raise ValueError("Negative edge weights are not supported.")

    deg_w = np.asarray(A.sum(axis=1)).reshape(-1).astype(np.float64)
    total_deg_w = float(deg_w.sum())

    if total_deg_w <= 0:
        raise ValueError("Total weighted degree is zero.")

    return node_order, node_to_idx, indices, indptr, weights, deg_w, total_deg_w


# ============================================================
# Directed-score aggregation
# ============================================================

def _aggregate_directed_scores(
    directed_scores: np.ndarray,
    require_both: bool,
    agg: AggMode,
) -> np.ndarray:
    """
    directed_scores are ordered as:
        edge 0 forward
        edge 0 reverse
        edge 1 forward
        edge 1 reverse
        ...
    """
    directed_scores = np.asarray(directed_scores, dtype=np.float64)

    if directed_scores.size % 2 != 0:
        raise ValueError("Directed score array must have even length.")

    n_edges = directed_scores.size // 2
    out = np.empty(n_edges, dtype=np.float64)

    for i in range(n_edges):
        a = directed_scores[2 * i]
        b = directed_scores[2 * i + 1]

        vals = []
        if np.isfinite(a):
            vals.append(float(a))
        if np.isfinite(b):
            vals.append(float(b))

        if require_both and len(vals) < 2:
            out[i] = np.nan
            continue

        if len(vals) == 0:
            out[i] = np.nan
            continue

        if agg == "mean":
            out[i] = float(np.mean(vals))
        elif agg == "min":
            out[i] = float(np.min(vals))
        elif agg == "max":
            out[i] = float(np.max(vals))
        else:
            raise ValueError("Unknown aggregation mode.")

    return out


# ============================================================
# Numba kernels
# ============================================================

@njit(inline="always")
def _splitmix64(x):
    z = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return z ^ (z >> np.uint64(31))


@njit(inline="always")
def _rand_u01(state):
    state = _splitmix64(state)
    u = (state >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return state, u


@njit(inline="always")
def _is_target_node(x, u, v, indices, indptr):
    """
    Test whether x is in T(u,v) = N(u) \\ {v}.
    """
    if x == v:
        return False

    start = indptr[u]
    end = indptr[u + 1]

    for jj in range(start, end):
        if indices[jj] == x:
            return True

    return False


@njit(inline="always")
def _weighted_random_step_excluding_backtrack(
    curr,
    forbidden,
    indices,
    indptr,
    weights,
    state,
):
    """
    Draw one weighted random neighbour of curr, excluding forbidden.
    Returns next_node, updated_state.
    If no valid move exists, returns -1.
    """
    start = indptr[curr]
    end = indptr[curr + 1]
    
    total = 0.0

    for jj in range(start, end):
        nb = indices[jj]
        if nb == forbidden:
            continue
        total += weights[jj]

    if total <= 0.0:
        return -1, state

    state, r = _rand_u01(state)
    threshold = r * total

    acc = 0.0
    nxt = -1

    for jj in range(start, end):
        nb = indices[jj]
        if nb == forbidden:
            continue

        acc += weights[jj]

        if acc >= threshold:
            nxt = nb
            break

    return nxt, state


@njit(inline="always")
def _directed_edge_score(
    u,
    v,
    indices,
    indptr,
    weights,
    deg_w,
    total_deg_w,
    walk_len,
    walks_per_edge,
    gamma,
    seed_u64,
    min_targets,
    min_moves,
):
    """
    Score one directed edge u -> v.

    Walks start at v and avoid immediately stepping back to u.
    The target set is T(u,v) = N(u) \\ {v}.

    Score:
        observed discounted hits / expected discounted hits

    With this convention:
        score > 1 means stronger support than expected
        score < 1 means weaker support than expected
    """
    u_start = indptr[u]
    u_end = indptr[u + 1]
    v_start = indptr[v]
    v_end = indptr[v + 1]

    deg_u = u_end - u_start
    deg_v = v_end - v_start

    if (deg_u - 1) < min_targets:
        return np.nan

    if (deg_v - 1) < min_moves:
        return np.nan

    # Degree-mass of target set N(u) \ {v}
    target_mass = 0.0

    for jj in range(u_start, u_end):
        nb = indices[jj]
        if nb != v:
            target_mass += deg_w[nb]

    if target_mass <= 0.0 or total_deg_w <= 0.0:
        return np.nan

    p_null = target_mass / total_deg_w

    # Thesis-style baseline:
    # Base = p_null * sum_{t=1}^{L} gamma^t
    gsum = 0.0
    g = gamma
    for _ in range(walk_len):
        gsum += g
        g *= gamma

    base = p_null * gsum

    if base <= 0.0:
        return np.nan

    state = (
        seed_u64
        ^ (np.uint64(u) * np.uint64(0xD1B54A32D192ED03))
        ^ (np.uint64(v) * np.uint64(0x94D049BB133111EB))
    )

    disc_sum = 0.0

    for _ in range(walks_per_edge):
        curr = v
        g = gamma

        for _t in range(walk_len):
            nxt, state = _weighted_random_step_excluding_backtrack(
                curr,
                u,
                indices,
                indptr,
                weights,
                state,
            )

            if nxt < 0:
                break

            curr = nxt

            if _is_target_node(curr, u, v, indices, indptr):
                disc_sum += g

            g *= gamma

    obs = disc_sum / float(walks_per_edge)
    return obs / (base + 1e-12)


@njit(nogil=True)
def _score_directed_pairs_serial(
    directed_u,
    directed_v,
    indices,
    indptr,
    weights,
    deg_w,
    total_deg_w,
    walk_len,
    walks_per_edge,
    gamma,
    seed_u64,
    min_targets,
    min_moves,
):
    n = directed_u.shape[0]
    out = np.empty(n, dtype=np.float64)

    for i in range(n):
        out[i] = _directed_edge_score(
            directed_u[i],
            directed_v[i],
            indices,
            indptr,
            weights,
            deg_w,
            total_deg_w,
            walk_len,
            walks_per_edge,
            gamma,
            seed_u64,
            min_targets,
            min_moves,
        )

    return out


@njit(parallel=True, nogil=True)
def _score_directed_pairs_parallel(
    directed_u,
    directed_v,
    indices,
    indptr,
    weights,
    deg_w,
    total_deg_w,
    walk_len,
    walks_per_edge,
    gamma,
    seed_u64,
    min_targets,
    min_moves,
):
    n = directed_u.shape[0]
    out = np.empty(n, dtype=np.float64)

    for i in prange(n):
        out[i] = _directed_edge_score(
            directed_u[i],
            directed_v[i],
            indices,
            indptr,
            weights,
            deg_w,
            total_deg_w,
            walk_len,
            walks_per_edge,
            gamma,
            seed_u64,
            min_targets,
            min_moves,
        )

    return out
