"""Viewpoint framework and spectral score (paper Methods C.2-C.5)."""
import numpy as np
from scipy.sparse.csgraph import shortest_path


def shortest_paths(A):
    return shortest_path(A, directed=False, unweighted=True)


def r2_upper(X, Y):
    """Pearson r^2 over the upper triangle (finite entries only); the paper's R^2/CPD."""
    iu = np.triu_indices_from(X, 1)
    x, y = X[iu], Y[iu]
    m = np.isfinite(x) & np.isfinite(y)
    return np.corrcoef(x[m], y[m])[0, 1] ** 2


def viewpoint_dissimilarity(D):
    """K_ij = ||r_i - r_j||^2 with r_i = D[i, :]."""
    sq = (D**2).sum(1)
    return np.maximum(sq[:, None] + sq[None, :] - 2 * D @ D.T, 0)


def viewpoint_score(D, D_E):
    """CPD_vp = R^2(K, D_E)."""
    return r2_upper(viewpoint_dissimilarity(D), D_E)


def sc2(D, dim=2):
    """Spatial coherence: share of the positive spectrum of B = -1/2 J (D∘D) J in the top
    `dim` eigenvalues, normalised over ALL positive eigenvalues (as in Methods Eq. 12)."""
    n = len(D)
    D2 = D**2
    B = -0.5 * (D2 - D2.mean(0) - D2.mean(1)[:, None] + D2.mean())
    w = np.linalg.eigvalsh(B)[::-1]
    pos = w[w > 0]
    return pos[:dim].sum() / pos.sum()
