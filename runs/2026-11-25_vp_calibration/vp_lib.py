"""Shared helpers for the VP calibration run (knowledge/runplan_2026-11-25_vp_calibration.md, SPEC_vp.md).

vp(A, X)      : viewpoint score on the largest component, exactly promiscuity.methods.viewpoint_r2(hops, true distances)
                as Fig 4 (scripts/e5_rigour.py). Returns (vp, n_lcc).
vp_ref(X, k)  : VP of the ideal graph on the same positions with the same number of edges: the round(k*N/2) globally
                shortest pairs (hard geometric graph, no false links), on its own largest component.
inject(A, X, scheme, m): the two injections of runs/2026-10-19_confirm (legacy = m*N/2 globally shortest non-edges;
                kNN = each cell's m nearest neighbours), identical to runs/2026-11-25_fig7_inject_prediction/inject_lib.build.
Import after setting the thread variables.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import pdist, squareform
import promiscuity.methods as M


def lcc(A):
    nc, lab = connected_components(A, directed=False)
    if nc == 1:
        return np.arange(A.shape[0])
    return np.flatnonzero(lab == np.argmax(np.bincount(lab)))


def vp(A, X):
    A = sp.csr_matrix(A)
    idx = lcc(A)
    if len(idx) < 3:
        return np.nan, len(idx)
    D = shortest_path(A[idx][:, idx].astype(float), directed=False, unweighted=True)
    v = M.viewpoint_r2(D, squareform(pdist(X[idx])))
    return float(v), len(idx)


def shortest_pairs_graph(X, n_edges, dc=None):
    n = len(X)
    dc = pdist(X) if dc is None else dc
    n_edges = int(min(max(n_edges, 0), len(dc)))
    sel = np.argpartition(dc, n_edges - 1)[:n_edges] if n_edges < len(dc) else np.arange(len(dc))
    iu, ju = np.triu_indices(n, 1)
    K = sp.coo_matrix((np.ones(len(sel), np.uint8), (iu[sel], ju[sel])), shape=(n, n)).tocsr()
    return (K + K.T).tocsr()


def vp_ref(X, k, dc=None):
    n = len(X)
    n_edges = int(round(k * n / 2))
    if n_edges >= n * (n - 1) // 2 or n_edges < 1:
        return np.nan
    return vp(shortest_pairs_graph(X, n_edges, dc), X)[0]


def inject(A, X, scheme, m):
    n = len(X)
    A = sp.csr_matrix(A, dtype=np.uint8)
    if m == 0:
        K = sp.csr_matrix(A.shape, dtype=np.uint8)
    elif scheme == "legacy":
        dc = pdist(X)
        Au = sp.triu(A, 1).tocoo()
        ce = (n * Au.row - Au.row * (Au.row + 1) // 2 + Au.col - Au.row - 1).astype(np.int64)
        order = np.argsort(dc, kind="stable")
        order = order[~np.isin(order, ce)]
        del dc
        sel = order[: m * n // 2]
        iu, ju = np.triu_indices(n, 1)
        K = sp.coo_matrix((np.ones(len(sel)), (iu[sel], ju[sel])), shape=A.shape).tocsr()
    elif scheme == "knn":
        from sklearn.neighbors import NearestNeighbors
        _, nb = NearestNeighbors(n_neighbors=m + 1).fit(X).kneighbors(X)
        r = np.repeat(np.arange(n), m); c = nb[:, 1:m + 1].ravel()
        K = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=A.shape).tocsr()
    else:
        raise ValueError(scheme)
    E = ((A + K + K.T) > 0).astype(np.uint8).tocsr()
    E.setdiag(0); E.eliminate_zeros()
    return E
