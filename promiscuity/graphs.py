"""Graph and point generators the library lacks (ring, Gaussian soft RGG,
sphere surface, density hotspots) plus false-edge injection on adjacency matrices."""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist


def _from_pairs(i, j, n):
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    A.setdiag(0)
    A.eliminate_zeros()
    return A


def edge_density(A):
    n = A.shape[0]
    return A.nnz / (n * (n - 1))


def ring_positions(n):
    t = 2 * np.pi * np.arange(n) / n
    return np.column_stack([np.cos(t), np.sin(t)])


def ring_graph(n, k):
    """Periodic ring: node i linked to i±1..i±k (k neighbours per side, degree 2k).
    Matches legacy build_ring_graph(max_distance=k); the paper's dense ring is k=70, N=200."""
    i = np.repeat(np.arange(n), k)
    j = (i + np.tile(np.arange(1, k + 1), n)) % n
    return _from_pairs(i, j, n)


def epsilon_graph(points, eps):
    """Hard RGG (epsilon-ball) on arbitrary points, any dimension."""
    pairs = cKDTree(points).query_pairs(eps, output_type="ndarray")
    return _from_pairs(pairs[:, 0], pairs[:, 1], len(points))


def soft_rgg_gaussian(points, target_density, rng):
    """Gaussian soft RGG, p_ij = exp(-d_ij^2 / 2 sigma^2), sigma solved by bisection so the
    expected edge density equals target_density (legacy _solve_sigma_for_target_density)."""
    d = pdist(points)
    expected = lambda s: np.mean(np.exp(-d**2 / (2 * s**2)))
    lo, hi = d[d > 0].min() * 1e-6, d.max()
    while expected(hi) < target_density:
        hi *= 2
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if expected(mid) < target_density else (lo, mid)
    sigma = 0.5 * (lo + hi)
    keep = rng.random(len(d)) < np.exp(-d**2 / (2 * sigma**2))
    iu, ju = np.triu_indices(len(points), 1)
    return _from_pairs(iu[keep], ju[keep], len(points)), sigma


def add_false_edges(A, n_false, rng):
    """Add n_false uniformly random non-edges. Returns (noisy adjacency, false-edge pairs)."""
    n = A.shape[0]
    existing = set(zip(*sp.triu(A, 1).nonzero()))
    out = set()
    while len(out) < n_false:
        i, j = sorted(rng.choice(n, 2, replace=False))
        if (i, j) not in existing:
            out.add((i, j))
    pairs = np.array(sorted(out)).reshape(-1, 2)
    F = _from_pairs(pairs[:, 0], pairs[:, 1], n)
    return ((A + F) > 0).astype(np.float64), pairs


def sphere_surface_points(n, rng):
    X = rng.normal(size=(n, 3))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def hotspot_points(n, rng, n_hotspots=1, frac=0.5, width=0.1, dim=2):
    """Unit-square/cube points with Gaussian density hotspots (density inhomogeneity).
    frac of points go to hotspots of std `width`; the rest are uniform."""
    n_hot = int(round(frac * n))
    centers = rng.uniform(0.2, 0.8, size=(n_hotspots, dim))
    hot = centers[rng.integers(n_hotspots, size=n_hot)] + rng.normal(0, width, (n_hot, dim))
    pts = np.vstack([hot, rng.uniform(0, 1, (n - n_hot, dim))])
    return np.clip(pts, 0, 1)
