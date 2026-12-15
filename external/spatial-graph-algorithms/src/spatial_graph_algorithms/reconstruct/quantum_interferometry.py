"""Quantum interferometry reconstruction for bipartite graphs."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

import networkx as nx
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import sklearn.utils as _skutils
import sklearn.utils.validation as _skval
import umap
import umap.umap_ as _umap_module
from sklearn.utils.extmath import randomized_svd

# umap 0.5.x passes force_all_finite to check_array, renamed ensure_all_finite in sklearn 1.6+
_orig_check_array = _skval.check_array


def _compat_check_array(*args: Any, **kwargs: Any) -> Any:
    """Call sklearn check_array after dropping the legacy UMAP keyword."""
    kwargs.pop("force_all_finite", None)
    return _orig_check_array(*args, **kwargs)


_skval.check_array = _compat_check_array
_skutils.check_array = _compat_check_array
_umap_module.check_array = _compat_check_array


def run_quantum_interferometry(
    graph: nx.Graph,
    dim: int = 2,
    random_state: int | None = None,
    *,
    batch_size: int = 64,
    omega: float = 0.2,
    gamma: float = 0.25,
    n_probes: int | None = None,
    weighted: bool = False,
    svd_components: int = 32,
    svd_oversamples: int = 10,
    svd_iterations: int = 4,
    umap_n_neighbors: int = 15,
    umap_min_dist: float = 1.0,
    umap_metric: str = "cosine",
    umap_epochs: int = 500,
    umap_jobs: int = 1,
) -> np.ndarray:
    """Reconstruct coordinates using bipartite quantum interferometry.

    The input graph must be bipartite. The two node partitions are inferred
    from the graph structure. The method builds a normalized bipartite
    interaction block, evaluates batched resolvent responses, embeds the
    complex responses with randomized SVD, and reduces the result with UMAP.

    Parameters
    ----------
    graph : networkx.Graph
        Bipartite graph to reconstruct. Output rows follow ``list(graph.nodes())``.
    dim : int
        Number of output dimensions. Default is 2.
    random_state : int, optional
        Random seed used for probe sampling, randomized SVD, and UMAP.
    batch_size : int
        Number of probe vectors to process per resolvent batch. Default is 64.
    omega : float
        Resolvent frequency parameter. Default is 0.2.
    gamma : float
        Positive imaginary damping parameter. Default is 0.25.
    n_probes : int, optional
        Number of localized probe vectors. If omitted, every node is probed.
    weighted : bool
        If ``True``, use edge ``weight`` attributes. If ``False``, all edges
        have weight 1.0. Default is ``False``.
    svd_components : int
        Number of randomized SVD components before UMAP. Default is 32.
    svd_oversamples : int
        Additional random vectors used by randomized SVD. Default is 10.
    svd_iterations : int
        Number of randomized SVD power iterations. Default is 4.
    umap_n_neighbors : int
        UMAP neighborhood size. Default is 15.
    umap_min_dist : float
        UMAP minimum distance. Default is 1.0.
    umap_metric : str
        UMAP metric. Default is ``"cosine"``.
    umap_epochs : int
        Number of UMAP training epochs. Default is 500.
    umap_jobs : int
        Number of UMAP worker threads. Default is 1.

    Returns
    -------
    np.ndarray
        Float array of shape ``(n_nodes, dim)`` with reconstructed coordinates,
        in the same node order as ``list(graph.nodes())``. Isolated nodes have
        ``np.nan`` in all dimensions.

    Raises
    ------
    ValueError
        If the graph is empty, not bipartite, or if a numeric parameter is
        outside its valid range.

    Examples
    --------
    >>> import networkx as nx
    >>> from spatial_graph_algorithms.reconstruct.quantum_interferometry import (
    ...     run_quantum_interferometry,
    ... )
    >>> graph = nx.Graph()
    >>> graph.add_edges_from([("A0", "B0"), ("A1", "B0"), ("A1", "B1")])
    >>> coords = run_quantum_interferometry(
    ...     graph,
    ...     dim=2,
    ...     random_state=0,
    ...     batch_size=2,
    ...     n_probes=4,
    ...     svd_components=2,
    ...     umap_n_neighbors=2,
    ...     umap_epochs=20,
    ... )
    >>> coords.shape
    (4, 2)
    """
    _validate_parameters(
        dim=dim,
        batch_size=batch_size,
        gamma=gamma,
        n_probes=n_probes,
        svd_components=svd_components,
        svd_oversamples=svd_oversamples,
        svd_iterations=svd_iterations,
        umap_n_neighbors=umap_n_neighbors,
    )

    node_order = list(graph.nodes())
    b_tilde, a_nodes, b_nodes = _build_normalized_laplacian_bipartite_blocks(
        graph, weighted=weighted
    )
    embedded_nodes = [*a_nodes, *b_nodes]
    operator = _BipartiteResolventOperator(b_tilde)

    if n_probes is None:
        n_probes = operator.n
    if n_probes > operator.n:
        raise ValueError(
            f"n_probes must be <= number of nodes ({operator.n}), got {n_probes}"
        )

    probes = _single_source_parallel(
        n=operator.n,
        m=n_probes,
        seed=random_state,
    )
    engine = _ResolventEngine(operator, omega=omega, gamma=gamma)
    observables = [_ResolventResponseObservable(n=operator.n, k=n_probes)]
    results_raw = _resolvent_batched_apply(
        engine,
        probes,
        batch_size=batch_size,
        observables=observables,
    )

    matrix = next(iter(results_raw.values()))
    response_features = np.hstack([matrix.real, matrix.imag])
    embedding = _randomized_svd_embedding(
        response_features,
        embed_dim=min(svd_components, min(response_features.shape) - 1),
        n_oversamples=svd_oversamples,
        n_iter=svd_iterations,
        random_state=random_state,
    )
    embedded_coords = _umap_embedding(
        embedding,
        n_components=dim,
        n_neighbors=max(2, min(umap_n_neighbors, embedding.shape[0] - 1)),
        min_dist=umap_min_dist,
        metric=umap_metric,
        n_epochs=umap_epochs,
        random_state=random_state,
        n_jobs=umap_jobs,
    )
    return _restore_graph_node_order(
        embedded_coords,
        embedded_nodes=embedded_nodes,
        node_order=node_order,
        dim=dim,
    )


def _validate_parameters(
    *,
    dim: int,
    batch_size: int,
    gamma: float,
    n_probes: int | None,
    svd_components: int,
    svd_oversamples: int,
    svd_iterations: int,
    umap_n_neighbors: int,
) -> None:
    """Validate user-facing reconstruction parameters."""
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    if n_probes is not None and n_probes < 1:
        raise ValueError(f"n_probes must be >= 1, got {n_probes}")
    if svd_components < 1:
        raise ValueError(f"svd_components must be >= 1, got {svd_components}")
    if svd_oversamples < 0:
        raise ValueError(f"svd_oversamples must be >= 0, got {svd_oversamples}")
    if svd_iterations < 0:
        raise ValueError(f"svd_iterations must be >= 0, got {svd_iterations}")
    if umap_n_neighbors < 2:
        raise ValueError(f"umap_n_neighbors must be >= 2, got {umap_n_neighbors}")


def _get_node_order(graph: nx.Graph) -> tuple[list[Hashable], list[Hashable]]:
    """Infer and return non-isolated bipartite partitions in deterministic order."""
    if graph.number_of_nodes() == 0:
        raise ValueError("graph must contain at least one node")

    if not nx.is_bipartite(graph):
        raise ValueError("graph must be bipartite")

    try:
        set_a, set_b = nx.bipartite.sets(graph)
    except nx.AmbiguousSolution:
        color_by_node = nx.bipartite.color(graph)
        set_a = {node for node, color in color_by_node.items() if color == 0}
        set_b = {node for node, color in color_by_node.items() if color == 1}

    nodes_with_edges = {node for edge in graph.edges() for node in edge}
    a_nodes = [node for node in set_a if node in nodes_with_edges]
    b_nodes = [node for node in set_b if node in nodes_with_edges]
    if not a_nodes or not b_nodes:
        raise ValueError(
            "graph must contain at least one edge between the bipartite partitions"
        )

    return sorted(a_nodes, key=_stable_sort_key), sorted(b_nodes, key=_stable_sort_key)


def _stable_sort_key(value: Hashable) -> tuple[str, str]:
    """Sort node labels consistently without assuming a specific label format."""
    return (type(value).__name__, str(value))


def _build_normalized_laplacian_bipartite_blocks(
    graph: nx.Graph,
    *,
    weighted: bool = False,
    sparse_format: str = "csr",
) -> tuple[sp.spmatrix, list[Hashable], list[Hashable]]:
    """Construct the degree-normalized bipartite interaction block."""
    a_nodes, b_nodes = _get_node_order(graph)
    a_index = {node: i for i, node in enumerate(a_nodes)}
    b_index = {node: i for i, node in enumerate(b_nodes)}

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    for u, v, edge_data in graph.edges(data=True):
        if u in a_index and v in b_index:
            a_node, b_node = u, v
        elif v in a_index and u in b_index:
            a_node, b_node = v, u
        else:
            raise ValueError(
                "graph contains an edge within one partition; expected bipartite graph"
            )

        rows.append(b_index[b_node])
        cols.append(a_index[a_node])
        data.append(float(edge_data.get("weight", 1.0)) if weighted else 1.0)

    if not data:
        raise ValueError("graph must contain at least one edge")

    b_matrix = sp.coo_matrix(
        (data, (rows, cols)),
        shape=(len(b_nodes), len(a_nodes)),
        dtype=float,
    ).asformat(sparse_format)

    deg_a = np.asarray(b_matrix.sum(axis=0)).ravel()
    deg_b = np.asarray(b_matrix.sum(axis=1)).ravel()
    deg_a_inv_sqrt = np.zeros_like(deg_a)
    deg_b_inv_sqrt = np.zeros_like(deg_b)
    mask_a = deg_a > 0
    mask_b = deg_b > 0
    deg_a_inv_sqrt[mask_a] = 1.0 / np.sqrt(deg_a[mask_a])
    deg_b_inv_sqrt[mask_b] = 1.0 / np.sqrt(deg_b[mask_b])

    d_a = sp.diags(deg_a_inv_sqrt, dtype=float)
    d_b = sp.diags(deg_b_inv_sqrt, dtype=float)
    b_tilde = d_b @ b_matrix @ d_a
    return b_tilde.asformat(sparse_format), a_nodes, b_nodes


def _single_source_parallel(
    *,
    n: int,
    m: int,
    indices: Sequence[int] | None = None,
    seed: int | None = None,
    dtype: np.dtype[Any] = np.complex64,
) -> np.ndarray:
    """Create multiple localized probe vectors."""
    if indices is None:
        if m == n:
            indices_array = np.arange(n)
        else:
            rng = np.random.default_rng(seed)
            indices_array = rng.choice(n, size=m, replace=False)
    else:
        indices_array = np.asarray(indices, dtype=int)
        if indices_array.size != m:
            raise ValueError("indices length must match m")

    if np.any(indices_array < 0) or np.any(indices_array >= n):
        raise ValueError("probe indices must be valid node indices")

    probes = np.zeros((n, m), dtype=dtype)
    probes[indices_array, np.arange(m)] = 1.0
    return probes


class _BipartiteResolventOperator:
    """Precomputed structures for evaluating the bipartite resolvent."""

    def __init__(self, b_matrix: sp.spmatrix) -> None:
        self.b_matrix = b_matrix.tocsr()
        self.b_transpose = self.b_matrix.T.tocsr()
        self.bt_b = (self.b_transpose @ self.b_matrix).tocsr()
        self.n_b, self.n_a = b_matrix.shape
        self.n = self.n_a + self.n_b
        self.identity_a = sp.eye(self.n_a, format="csr", dtype=np.complex128)


class _ResolventEngine:
    """Evaluate frequency-domain resolvent responses."""

    def __init__(
        self, operator: _BipartiteResolventOperator, omega: float, gamma: float
    ) -> None:
        self.operator = operator
        self.z = omega - 1 + 1j * gamma
        reduced_system = (self.z**2) * self.operator.identity_a - self.operator.bt_b
        self.lu = spla.splu(reduced_system.tocsc())

    def apply(
        self, probes: np.ndarray, observer: _MultiObserver | None = None
    ) -> None:
        """Apply the resolvent to a batch of probe vectors."""
        x_a = probes[: self.operator.n_a]
        x_b = probes[self.operator.n_a :]
        rhs = self.z * x_a - self.operator.b_transpose @ x_b
        y_a = self.lu.solve(rhs)
        y_b = (x_b - self.operator.b_matrix @ y_a) / self.z

        if observer is not None:
            response = np.empty((self.operator.n, rhs.shape[1]), dtype=np.complex64)
            response[: self.operator.n_a] = y_a.astype(np.complex64, copy=False)
            response[self.operator.n_a :] = y_b.astype(np.complex64, copy=False)
            observer.update(None, None, response)


class _MultiObserver:
    """Dispatch updates to multiple observables."""

    def __init__(self, observables: Sequence[_BaseObservable]) -> None:
        self.observables = observables

    def update(self, step: int | None, time: float | None, psi: np.ndarray) -> None:
        """Send one update to every observable."""
        for observable in self.observables:
            observable.update(step, time, psi)


def _resolvent_batched_apply(
    engine: _ResolventEngine,
    probes: np.ndarray,
    *,
    batch_size: int,
    observables: Sequence[_BaseObservable] | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate frequency-domain resolvent responses in batches."""
    _, n_probe_columns = probes.shape
    observables = observables or []
    observer = _MultiObserver(observables)

    for start in range(0, n_probe_columns, batch_size):
        end = min(start + batch_size, n_probe_columns)
        probe_batch = probes[:, start:end]
        for observable in observables:
            observable.start_batch(start, end)
        engine.apply(probe_batch, observer=observer)

    return {observable.name: observable.finalize() for observable in observables}


class _BaseObservable:
    """Abstract base class for simulation observables."""

    def __init__(self, n: int, k: int, *, name: str | None = None) -> None:
        self.n = n
        self.k = k
        self.name = name if name is not None else self.__class__.__name__
        self.batch_slice = slice(None)

    def start_batch(self, start: int, end: int) -> None:
        """Initialize processing for a batch of signals."""
        self.batch_slice = slice(start, end)

    def update(self, step: int | None, time: float | None, psi: np.ndarray) -> None:
        """Consume a response snapshot."""
        raise NotImplementedError

    def finalize(self) -> np.ndarray:
        """Return accumulated observable values."""
        raise NotImplementedError


class _ResolventResponseObservable(_BaseObservable):
    """Store responses produced by a resolvent solve."""

    def __init__(self, n: int, k: int, *, name: str = "resolvent_response") -> None:
        super().__init__(n, k, name=name)
        self.response: np.ndarray | None = None

    def start_batch(self, start: int, end: int) -> None:
        """Prepare storage for the current response batch."""
        super().start_batch(start, end)
        if self.response is None:
            self.response = np.zeros((self.n, self.k), dtype=np.complex64)

    def update(self, step: int | None, time: float | None, psi: np.ndarray) -> None:
        """Store a batch of response vectors."""
        if self.response is None:
            raise RuntimeError("start_batch must be called before update")
        self.response[:, self.batch_slice] = psi

    def finalize(self) -> np.ndarray:
        """Return the full response matrix."""
        if self.response is None:
            raise RuntimeError("no responses were recorded")
        return self.response


def _randomized_svd_embedding(
    matrix: np.ndarray,
    *,
    embed_dim: int,
    n_oversamples: int,
    n_iter: int,
    random_state: int | None,
    scale: bool = True,
) -> np.ndarray:
    """Compute a low-rank embedding using randomized SVD."""
    if embed_dim < 1:
        raise ValueError("embed_dim must be at least 1 for the response matrix shape")

    left_vectors, singular_values, _ = randomized_svd(
        matrix,
        n_components=embed_dim,
        n_oversamples=n_oversamples,
        n_iter=n_iter,
        random_state=random_state,
    )

    if scale:
        return left_vectors * singular_values[np.newaxis, :]
    return left_vectors


def _umap_embedding(
    embedding: np.ndarray,
    *,
    n_components: int,
    n_neighbors: int,
    min_dist: float,
    metric: str,
    n_epochs: int,
    random_state: int | None,
    n_jobs: int,
) -> np.ndarray:
    """Reduce an embedding to a lower-dimensional space using UMAP."""
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        init="spectral",
        n_epochs=n_epochs,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return reducer.fit_transform(embedding)


def _restore_graph_node_order(
    embedded_coords: np.ndarray,
    *,
    embedded_nodes: Sequence[Hashable],
    node_order: Sequence[Hashable],
    dim: int,
) -> np.ndarray:
    """Map partition-ordered coordinates back to the graph node order."""
    if embedded_coords.shape != (len(embedded_nodes), dim):
        raise ValueError(
            "embedded_coords shape must match embedded_nodes and dim "
            f"({embedded_coords.shape} != ({len(embedded_nodes)}, {dim}))"
        )

    node_to_row = {node: i for i, node in enumerate(node_order)}
    coords = np.full((len(node_order), dim), np.nan, dtype=float)
    for source_row, node in enumerate(embedded_nodes):
        coords[node_to_row[node]] = embedded_coords[source_row]
    return coords


__all__ = ["run_quantum_interferometry"]
