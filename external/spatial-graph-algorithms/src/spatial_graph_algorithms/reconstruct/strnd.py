"""STRND reconstruction: Node2Vec embeddings (pecanpy) → UMAP."""

# ruff: noqa: I001

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse

# scipy.linalg.triu was removed in newer scipy; gensim (pecanpy dep) still imports it
if not hasattr(scipy.linalg, "triu"):
    scipy.linalg.triu = np.triu

# Several NumPy scalar aliases were removed in NumPy 2.0; nptyping
# (a pecanpy dependency) still references them during import.
_NUMPY_2_ALIAS_SHIMS = {
    "bool8": np.bool_,
    "object0": np.object_,
    "int0": np.intp,
    "uint0": np.uintp,
    "void0": np.void,
    "bytes0": np.bytes_,
    "str0": np.str_,
    "float_": np.float64,
    "complex_": np.complex128,
    "longfloat": np.longdouble,
    "singlecomplex": np.complex64,
    "cfloat": np.complex128,
    "clongfloat": np.clongdouble,
    "longcomplex": np.clongdouble,
    "unicode_": np.str_,
    "string_": np.bytes_,
}
for _alias, _target in _NUMPY_2_ALIAS_SHIMS.items():
    if _alias not in np.__dict__:
        setattr(np, _alias, _target)

# Some environments cannot cache numba functions inside site-packages.
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "spanet_numba_cache"))

from pecanpy import pecanpy as _pecanpy  # noqa: E402

# umap 0.5.x passes force_all_finite to check_array, renamed ensure_all_finite in sklearn 1.6+
import sklearn.utils as _skutils
import sklearn.utils.validation as _skval
import umap
import umap.umap_ as _umap_module

_orig_check_array = _skval.check_array


def _compat_check_array(*args, **kwargs):
    kwargs.pop("force_all_finite", None)
    return _orig_check_array(*args, **kwargs)


_skval.check_array = _compat_check_array
_skutils.check_array = _compat_check_array
_umap_module.check_array = _compat_check_array


def _adjacency_to_edge_df(adjacency: scipy.sparse.spmatrix) -> pd.DataFrame:
    coo = adjacency.tocoo()
    mask = coo.row < coo.col  # unique undirected edges only
    return pd.DataFrame({
        "source": coo.row[mask].astype(int),
        "target": coo.col[mask].astype(int),
    })


def _pecanpy_embeddings(
    edge_df: pd.DataFrame,
    embedding_dim: int,
    p: float,
    q: float,
    workers: int,
    verbose: bool,
) -> np.ndarray:
    """Port of NSC compute_pecanpy_embeddings_from_df using PreComp mode."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp:
        temp_filename = tmp.name
        edge_df[["source", "target"]].to_csv(temp_filename, index=False, header=False)

    try:
        g = _pecanpy.PreComp(p=p, q=q, workers=workers, verbose=verbose)
        g.read_edg(temp_filename, weighted=False, directed=False, delimiter=",")
        g.preprocess_transition_probs()
        raw_embeddings = g.embed(dim=embedding_dim)

        # g.nodes may not be in 0..N-1 order — reorder so row i = node i
        idx_to_id = {idx: int(node_id) for idx, node_id in enumerate(g.nodes)}
        reordered = np.empty_like(raw_embeddings)
        for idx, emb in enumerate(raw_embeddings):
            reordered[idx_to_id[idx]] = emb
    finally:
        os.remove(temp_filename)

    return reordered


def run_strnd(
    adjacency: scipy.sparse.spmatrix,
    dim: int = 2,
    random_state: int | None = None,
    embedding_dim: int = 64,
    p: float = 1.0,
    q: float = 1.0,
    workers: int = 4,
    umap_n_neighbors: int = 15,
    umap_min_dist: float = 1.0,
    verbose: bool = False,
) -> np.ndarray:
    """Reconstruct coordinates using STRND: Node2Vec embeddings → UMAP.

    Exact port of the NSC ``compute_pecanpy_embeddings_from_df`` + UMAP pipeline.
    Node2Vec biased random walks (pecanpy PreComp) produce a 64-D embedding which
    UMAP reduces to ``dim`` spatial coordinates.

    Parameters
    ----------
    adjacency : scipy.sparse matrix
        Symmetric, unweighted adjacency matrix.
    dim : int
        Number of output dimensions.  Default is 2.
    random_state : int, optional
        Seed for UMAP reproducibility.
    embedding_dim : int
        Dimensionality of the Node2Vec embedding before UMAP reduction.
        Default is 64 (matches NSC defaults).
    p : float
        Node2Vec return parameter.  ``p=1`` (default) gives unbiased walks.
    q : float
        Node2Vec in-out parameter.  ``q=1`` (default) gives unbiased walks.
    workers : int
        Number of worker threads for pecanpy.  Default is 4.
    umap_n_neighbors : int
        UMAP ``n_neighbors`` parameter.  Default is 15.
    umap_min_dist : float
        UMAP ``min_dist`` parameter.  Default is 1.0.
    verbose : bool
        If ``True``, pecanpy prints timing information.

    Returns
    -------
    np.ndarray
        Float array of shape ``(n, dim)`` with the embedded coordinates.

    Examples
    --------
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.reconstruct.strnd import run_strnd
    >>> sg = generate(n=200, seed=0)
    >>> coords = run_strnd(sg.adjacency_matrix, dim=2, random_state=0)
    >>> coords.shape
    (200, 2)
    """
    edge_df = _adjacency_to_edge_df(adjacency)
    embeddings = _pecanpy_embeddings(
        edge_df,
        embedding_dim=embedding_dim,
        p=p,
        q=q,
        workers=workers,
        verbose=verbose,
    )
    reducer = umap.UMAP(
        n_components=dim,
        n_neighbors=umap_n_neighbors,
        min_dist=umap_min_dist,
        random_state=random_state,
    )
    return reducer.fit_transform(embeddings)
