"""Shared simulation pieces for the Phase 2 runs: geometries, graphs with exact (D_true, D_false),
and the reconstruction methods compared in E0/E1 (hop-distance MDS, centred ASE, Laplacian
eigenmaps, spectral embedding + Isomap). Dense numpy throughout; meant for N <= ~5k."""
import numpy as np
from scipy.sparse.csgraph import shortest_path, connected_components
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS, Isomap
from sklearn.neighbors import NearestNeighbors


# ---------- geometries: (positions for metrics, distance used for edge formation, recon dim) ----------
def sample_geometry(geom, n, rng):
    """Returns (X_true, Dist_edge, dim). X_true is what CPD/KNN compare against."""
    if geom == "square":
        X = rng.random((n, 2))
        return X, squareform(pdist(X)), 2
    if geom == "cube":
        X = rng.random((n, 3))
        return X, squareform(pdist(X)), 3
    if geom == "sphere":
        X = rng.normal(size=(n, 3))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        return X, squareform(pdist(X)), 3  # chord distance; monotone in geodesic angle
    if geom == "torus":
        U = rng.random((n, 2))
        diff = np.abs(U[:, None, :] - U[None, :, :])
        diff = np.minimum(diff, 1 - diff)
        Dflat = np.sqrt((diff**2).sum(-1))
        t = 2 * np.pi * U  # Clifford embedding in R^4: chord distances, monotone per coordinate
        X = np.column_stack([np.cos(t[:, 0]), np.sin(t[:, 0]), np.cos(t[:, 1]), np.sin(t[:, 1])])
        return X, Dflat, 4
    raise ValueError(geom)


def hard_graph(Dist, d_true):
    """Hard RGG whose realised density equals d_true (radius = d_true quantile of pair distances)."""
    n = len(Dist)
    iu = np.triu_indices(n, 1)
    eps = np.quantile(Dist[iu], d_true) if d_true > 0 else -1
    A = (Dist <= eps).astype(np.uint8)
    np.fill_diagonal(A, 0)
    return A, eps


def add_uniform_false(A, d_false, rng):
    """Add round(d_false * n(n-1)/2) uniformly random non-edges. Returns (A_noisy, n_added)."""
    n = len(A)
    iu, ju = np.triu_indices(n, 1)
    m = int(round(d_false * len(iu)))
    if m == 0:
        return A.copy(), 0
    free = np.flatnonzero(A[iu, ju] == 0)
    m = min(m, len(free))
    pick = rng.choice(free, m, replace=False)
    B = A.copy()
    B[iu[pick], ju[pick]] = 1
    B[ju[pick], iu[pick]] = 1
    return B, m


def largest_cc(A):
    nc, lab = connected_components(A, directed=False)
    if nc == 1:
        return np.arange(len(A))
    big = np.argmax(np.bincount(lab))
    return np.flatnonzero(lab == big)


# ---------- methods ----------
def _top_eig(M, k):
    w, V = np.linalg.eigh(M)
    idx = np.argsort(w)[::-1][:k]
    return w, V[:, idx] * np.sqrt(np.maximum(w[idx], 0))


def gram_from_hops(D):
    D2 = D**2
    return -0.5 * (D2 - D2.mean(0) - D2.mean(1)[:, None] + D2.mean())


def cmds(D, k):
    """Classical MDS on hop distances. Returns (Y, full eigenvalue spectrum of B)."""
    w, Y = _top_eig(gram_from_hops(D), k)
    return Y, np.sort(w)[::-1]


def smacof(D, k, seed, init=None):
    """sklearn SMACOF metric MDS, as in the paper and `run_mds` (random init, n_init=1)."""
    if init is None:
        m = MDS(n_components=k, metric="precomputed", init="random", n_init=1, random_state=seed)
        return m.fit_transform(D)
    m = MDS(n_components=k, metric="precomputed", init="classical_mds", n_init=1, random_state=seed)
    return m.fit_transform(D)


def centred_ase(A, k):
    """Spectral embedding of the double-centred adjacency C A C (top-k positive eigenpairs)."""
    A = A.astype(float)
    Ac = A - A.mean(0) - A.mean(1)[:, None] + A.mean()
    return _top_eig(Ac, k)[1]


def laplacian_eigenmaps(A, k):
    """Normalised-Laplacian eigenmaps (Belkin & Niyogi): eigenvectors 2..k+1 of D^-1/2 A D^-1/2,
    rescaled by D^-1/2 (random-walk eigenvectors)."""
    A = A.astype(float)
    deg = A.sum(1)
    s = 1 / np.sqrt(np.maximum(deg, 1e-12))
    M = s[:, None] * A * s[None, :]
    w, V = np.linalg.eigh(M)
    idx = np.argsort(w)[::-1][1 : k + 1]
    return V[:, idx] * s[:, None]


def ase_isomap(A, k, p=10, n_neighbors=10):
    """Whiteley, Gray & Rubin-Delanchy (2021): adjacency spectral embedding into p dims
    (top-p by |eigenvalue|), then Isomap to k dims."""
    A = A.astype(float)
    w, V = np.linalg.eigh(A)
    idx = np.argsort(np.abs(w))[::-1][:p]
    Xp = V[:, idx] * np.sqrt(np.abs(w[idx]))
    return Isomap(n_neighbors=n_neighbors, n_components=k).fit_transform(Xp)


# ---------- metrics ----------
def cpd(X, Y):
    a, b = pdist(X), pdist(Y)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1] ** 2)


def knn_overlap(X, Y, k=15):
    k = min(k, len(X) - 1)
    it = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    ir = NearestNeighbors(n_neighbors=k + 1).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(it, ir)]))


def sc2_from_spectrum(w, k):
    pos = w[w > 0]
    return float(pos[:k].sum() / pos.sum()) if pos.size else 0.0


def viewpoint_r2(D, Dtrue):
    sq = (D**2).sum(1)
    K = np.maximum(sq[:, None] + sq[None, :] - 2 * D @ D.T, 0)
    iu = np.triu_indices(len(D), 1)
    return float(np.corrcoef(K[iu], Dtrue[iu])[0, 1] ** 2)


# ---------- large-N variants (n > ~2k): partial eigensolvers ----------
def _top_eigsh(M, k, which="LA"):
    from scipy.sparse.linalg import eigsh
    w, V = eigsh(M, k=k, which=which)
    idx = np.argsort(w)[::-1]
    return w[idx], V[:, idx]


def centred_ase_fast(A, k):
    A = A.astype(float)
    Ac = A - A.mean(0) - A.mean(1)[:, None] + A.mean()
    w, V = _top_eigsh(Ac, k)
    return V * np.sqrt(np.maximum(w, 0))


def laplacian_eigenmaps_fast(A, k):
    A = A.astype(float)
    deg = A.sum(1)
    s = 1 / np.sqrt(np.maximum(deg, 1e-12))
    w, V = _top_eigsh(s[:, None] * A * s[None, :], k + 1)
    return V[:, 1 : k + 1] * s[:, None]


def ase_isomap_fast(A, k, p=10, n_neighbors=10):
    w, V = _top_eigsh(A.astype(float), p, which="LM")
    Xp = V * np.sqrt(np.abs(w))
    return Isomap(n_neighbors=n_neighbors, n_components=k).fit_transform(Xp)


def soft_gaussian_edges(X, n_target, sigma, rng):
    """Gaussian soft RGG on fixed positions: p_ij = beta*exp(-d^2/2sigma^2), beta set so the
    expected edge count is n_target (capped at 1). Returns (adjacency uint8, beta)."""
    n = len(X)
    d = pdist(X)
    k = np.exp(-(d**2) / (2 * sigma**2))
    beta = min(1.0, n_target / k.sum())
    keep = rng.random(len(d)) < beta * k
    A = squareform(keep.astype(np.uint8))
    return A, beta


# ---------- E2 (scaling) helpers: sparse graphs, landmark BFS, landmark/Pivot MDS ----------
# Appended 2026-10-12 for scripts/e2_scaling.py and scripts/e3_shapes_inhomogeneity.py.
# Imports are local so the module-level import block stays unchanged.
def unit_square_radius(d):
    """Radius r with P(|x-y| <= r) = d for x, y uniform on the unit square
    (exact CDF for r <= 1: pi r^2 - 8/3 r^3 + 1/2 r^4)."""
    from scipy.optimize import brentq
    F = lambda r: np.pi * r**2 - 8 / 3 * r**3 + 0.5 * r**4 - d
    return float(brentq(F, 0.0, 1.0)) if d < 0.975 else float("nan")


def rgg_sparse(X, r, chunk=4096):
    """Hard RGG (|x_i - x_j| <= r) as a symmetric CSR float64 matrix with int32 indices,
    built chunk-wise so the peak is ~ the output plus one chunk of pairs. Never forms N x N."""
    import scipy.sparse as sp
    from scipy.spatial import cKDTree
    n = len(X)
    tree = cKDTree(X)
    cols, counts = [], np.zeros(n, np.int64)
    for s in range(0, n, chunk):
        sub = cKDTree(X[s:s + chunk])
        P = sub.sparse_distance_matrix(tree, r, output_type="ndarray")
        i, j = P["i"].astype(np.int64) + s, P["j"].astype(np.int32)
        keep = i != j
        i, j = i[keep], j[keep]
        o = np.argsort(i, kind="stable")
        cols.append(j[o])
        counts[s:s + chunk] = np.bincount(i - s, minlength=min(chunk, n - s))
        del P, i, j, o, keep
    indptr = np.concatenate([[0], np.cumsum(counts)])
    indices = np.concatenate(cols) if cols else np.zeros(0, np.int32)
    A = sp.csr_matrix((np.ones(len(indices)), indices, indptr), shape=(n, n))
    A.sort_indices()
    return A


def add_uniform_false_sparse(A, m, rng):
    """Add m uniformly random non-edges to symmetric CSR A without forming N x N.
    Returns (A_noisy float64 CSR, n_added)."""
    import scipy.sparse as sp
    n = A.shape[0]
    if m <= 0:
        return A, 0
    U = sp.triu(A, 1).tocsr()
    U.sort_indices()
    # row-major keys of a CSR with sorted indices are already strictly increasing
    existing = np.repeat(np.arange(n, dtype=np.int64), np.diff(U.indptr)) * n + U.indices
    del U

    def _sorted_unique(x):  # np.unique is very slow for large int64 arrays in numpy 2.4
        x = np.sort(x)
        return x[np.concatenate([[True], x[1:] != x[:-1]])] if len(x) else x

    def _member(x, ref):  # ref sorted
        if len(ref) == 0:
            return np.zeros(len(x), bool)
        pos = np.minimum(np.searchsorted(ref, x), len(ref) - 1)
        return ref[pos] == x

    chosen = np.zeros(0, np.int64)
    while len(chosen) < m:
        need = int((m - len(chosen)) * 1.05) + 16
        i = rng.integers(0, n, need)
        j = rng.integers(0, n - 1, need)
        j = j + (j >= i)
        k = _sorted_unique(np.minimum(i, j) * n + np.maximum(i, j))
        k = k[~_member(k, existing)]
        k = k[~_member(k, np.sort(chosen))]
        chosen = np.concatenate([chosen, rng.permutation(k)[: m - len(chosen)]])
    i, j = chosen // n, chosen % n
    F = sp.csr_matrix((np.ones(2 * len(i)), (np.concatenate([i, j]), np.concatenate([j, i]))),
                      shape=(n, n))
    B = (A + F).tocsr()
    B.data[:] = 1.0
    return B, int(len(chosen))


def largest_cc_sparse(A):
    nc, lab = connected_components(A, directed=False)
    if nc == 1:
        return np.arange(A.shape[0])
    return np.flatnonzero(lab == np.argmax(np.bincount(lab)))


def landmark_hops(A, landmarks):
    """Unweighted shortest-path (hop) distances from each landmark to all nodes, (L, N).
    A must be a symmetric float64 CSR; directed=True skips scipy's transpose copy (A is symmetric)."""
    return shortest_path(A, method="D", directed=True, unweighted=True, indices=np.asarray(landmarks))


def maxmin_landmarks(A, L, rng, hop_fn=None):
    """Brandes-Pich max/min pivots: start at a random node, then repeatedly add the node farthest
    (in hops) from the current set (ties broken at random). Returns (landmarks, (L, N) hop matrix)."""
    hop_fn = hop_fn or landmark_hops
    n = A.shape[0]
    lm = [int(rng.integers(n))]
    rows = [hop_fn(A, lm[:1])[0]]
    dmin = rows[0].copy()
    for _ in range(1, L):
        dm = np.where(np.isfinite(dmin), dmin, -1)
        cand = np.flatnonzero(dm == dm.max())
        nxt = int(rng.choice(cand))
        lm.append(nxt)
        rows.append(hop_fn(A, [nxt])[0])
        dmin = np.minimum(dmin, rows[-1])
    return np.array(lm), np.vstack(rows)


def _finite_hops(Dl):
    Dl = np.asarray(Dl, float)
    bad = ~np.isfinite(Dl)
    if bad.any():
        Dl = Dl.copy()
        Dl[bad] = 2.0 * Dl[~bad].max()
    return Dl


def landmark_gram(Dll):
    """Double-centred L x L Gram of landmark-landmark distances; returns (eigvals desc, eigvecs)."""
    D2 = Dll**2
    B = -0.5 * (D2 - D2.mean(0) - D2.mean(1)[:, None] + D2.mean())
    w, V = np.linalg.eigh(B)
    o = np.argsort(w)[::-1]
    return w[o], V[:, o]


def lmds_classical(Dl, lm, k):
    """Landmark MDS (de Silva & Tenenbaum 2004). Dl: (L, N) landmark-to-all distances,
    lm: landmark node indices (column ids in Dl). Returns (Y (N,k), landmark Gram eigvals)."""
    Dl = _finite_hops(Dl)
    Dll = Dl[:, lm]
    Dll = np.maximum(Dll, Dll.T)
    w, V = landmark_gram(Dll)
    wk = np.maximum(w[:k], 1e-12)
    Lsharp = V[:, :k] / np.sqrt(wk)  # (L, k)
    mu = (Dll**2).mean(1)  # mean squared distance from landmark l to the other landmarks
    Y = -0.5 * ((Dl**2) - mu[:, None]).T @ Lsharp
    return Y, w


def lmds_smacof(Dl, lm, k, seed, refine_iter=0, tol=1e-4):
    """Landmark MDS with the landmarks embedded by SMACOF (as in the library's run_landmark_mds),
    the rest triangulated (pseudo-inverse of the centred landmark positions). If refine_iter > 0,
    each point is then moved by Guttman/stress-majorisation steps against the fixed landmarks
    (out-of-sample SMACOF on the N x L block). Returns (Y_triangulated, Y_refined or None)."""
    Dl = _finite_hops(Dl)
    Dll = Dl[:, lm]
    Dll = np.maximum(Dll, Dll.T)
    np.fill_diagonal(Dll, 0)
    P = smacof(Dll, k, seed)
    P = P - P.mean(0)
    mu = (Dll**2).mean(1)
    Y = 0.5 * (np.linalg.pinv(P) @ (mu[:, None] - Dl**2)).T
    if refine_iter <= 0:
        return Y, None
    Z = lmds_refine_chunked(Dl, P, Y, n_iter=refine_iter, tol=tol)
    return Y, Z


def lmds_refine_chunked(Dl, P, Z0, n_iter=30, tol=1e-4, chunk=20000):
    """Same out-of-sample stress majorisation as lmds_smacof(refine_iter>0), written with N x L
    temporaries only: z <- mean(P) + (z * sum_l r_l - r @ P) / L, r_l = delta_l / |z - p_l|.
    P: (L,k) centred landmark positions; Z0: (N,k) start. Chunked over nodes for memory."""
    DlT = _finite_hops(Dl).T
    L = len(P)
    pbar, p2 = P.mean(0), (P**2).sum(1)
    Z = Z0.copy()
    for _ in range(n_iter):
        Znew = np.empty_like(Z)
        for s in range(0, len(Z), chunk):
            z = Z[s:s + chunk]
            d2 = (z**2).sum(1)[:, None] + p2[None, :] - 2 * z @ P.T
            dist = np.sqrt(np.maximum(d2, 0))
            r = np.where(dist > 1e-9, DlT[s:s + chunk] / np.maximum(dist, 1e-9), 0.0)
            Znew[s:s + chunk] = pbar + (z * r.sum(1)[:, None] - r @ P) / L
        step = np.abs(Znew - Z).max() / (np.abs(Z).max() + 1e-12)
        Z = Znew
        if step < tol:
            break
    return Z


def pivot_mds(Dl, k):
    """Pivot MDS (Brandes & Pich 2007): double-centre the N x L block of squared distances
    C = -1/2 (D^2 - row means - column means + grand mean), then Y = C v_1..k where v are the top
    right singular vectors of C (eigenvectors of C^T C, L x L). Columns are rescaled to U_k sqrt(s_k):
    if the pivots are representative, C C^T ~ (L/N) B^2, so U are the CMDS eigenvectors and s ~ lambda
    (plain C v = U s would square the axis anisotropy). Returns (Y, singular values)."""
    D2 = _finite_hops(Dl).T ** 2  # (N, L)
    C = -0.5 * (D2 - D2.mean(1)[:, None] - D2.mean(0)[None, :] + D2.mean())
    w, V = np.linalg.eigh(C.T @ C)
    o = np.argsort(w)[::-1]
    s = np.sqrt(np.maximum(w[o], 0))
    return (C @ V[:, o[:k]]) / np.sqrt(np.maximum(s[:k], 1e-12)), s


def knn_indices(X, k=15):
    return NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]


def knn_overlap_fast(idx_true, Y, k=15, chunk=50000):
    """Vectorised KNN(k) overlap; identical to knn_overlap given precomputed truth neighbours."""
    ir = knn_indices(Y, k)
    tot = 0.0
    for s in range(0, len(ir), chunk):
        a, b = idx_true[s:s + chunk, :k], ir[s:s + chunk]
        tot += (a[:, :, None] == b[:, None, :]).sum()
    return float(tot / (len(ir) * k))


_BFS_KERNEL = None


def _bfs_kernel():
    global _BFS_KERNEL
    if _BFS_KERNEL is None:
        import numba

        @numba.njit(cache=False, nogil=True)
        def k(indptr, indices, sources, out):
            n = len(indptr) - 1
            queue = np.empty(n, np.int64)
            for a in range(len(sources)):
                d = out[a]
                d[:] = -1
                s = sources[a]
                d[s] = 0
                queue[0] = s
                head, tail = 0, 1
                while head < tail:
                    u = queue[head]
                    head += 1
                    du = d[u] + 1
                    for p in range(indptr[u], indptr[u + 1]):
                        v = indices[p]
                        if d[v] < 0:
                            d[v] = du
                            queue[tail] = v
                            tail += 1
        _BFS_KERNEL = k
    return _BFS_KERNEL


def landmark_hops_bfs(A, landmarks):
    """Hop distances from each landmark to all nodes, (L, N) float64 with inf if unreachable.
    Plain BFS in numba on the CSR structure (same result as landmark_hops, ~several x faster)."""
    import scipy.sparse as sp
    A = sp.csr_matrix(A)
    src = np.asarray(landmarks, np.int64).ravel()
    out = np.empty((len(src), A.shape[0]), np.int32)
    _bfs_kernel()(A.indptr.astype(np.int64), A.indices.astype(np.int32, copy=False), src, out)
    D = out.astype(float)
    D[out < 0] = np.inf
    return D


# ---------- predictor diagnostics (runplan_2026-10-13 step 0) ----------
# graph_diagnostics: graph-only inputs for the predictor (usable on real data). oracle_snr: the
# known-regime T1 ratios from E[A | X]. local_snr: per-node SNR from local degrees.
# Formulas: notes/theory_T1_2026-10-12.md §2c (detection SNR, Davis-Kahan ratio), §5 (SC2).
def _csr(A):
    import scipy.sparse as sp
    return sp.csr_matrix(A, dtype=float)


def _centred_spectrum(A, n_top=12, dense_max=2500):
    """Top n_top eigenvalues (descending) and the smallest eigenvalue of C A C, C = I - J/n.
    Dense eigvalsh up to dense_max nodes, else eigsh on a LinearOperator (A may be sparse)."""
    import scipy.sparse as sp
    n = A.shape[0]
    if n <= dense_max:
        Ad = A.toarray() if sp.issparse(A) else np.asarray(A, float)
        Ac = Ad - Ad.mean(0) - Ad.mean(1)[:, None] + Ad.mean()
        w = np.linalg.eigvalsh(Ac)
        return w[::-1][:n_top], float(w[0])
    from scipy.sparse.linalg import eigsh, LinearOperator
    As = _csr(A)
    cm = np.asarray(As.mean(0)).ravel()
    m = float(cm.mean())

    def mv(x):
        x = np.asarray(x).ravel()
        return As @ x - cm * x.sum() - (cm @ x) + m * x.sum()
    op = LinearOperator((n, n), matvec=mv, dtype=float)
    top = np.sort(eigsh(op, k=n_top, which="LA", return_eigenvectors=False))[::-1]
    low = float(eigsh(op, k=1, which="SA", return_eigenvectors=False)[0])
    return top, low


def _diameter_lb(A, rng, sweeps=4):
    """Hop-diameter lower bound by repeated double sweeps (BFS from the farthest node found)."""
    As = _csr(A)
    best, s = 0, int(rng.integers(As.shape[0]))
    for _ in range(sweeps):
        d = landmark_hops_bfs(As, [s])[0]
        d[~np.isfinite(d)] = -1
        best = max(best, int(d.max()))
        s = int(np.argmax(d))
    return best


def graph_diagnostics(A, d, D=None, w=None, seed=0, n_top=12, landmarks=256):
    """Graph-only predictor inputs for a connected graph (pass the largest component).
    A: adjacency (dense or sparse); d: embedding dimension; D: full hop matrix if available;
    w: the CMDS (double-centred squared-hop Gram) spectrum if already computed (M.cmds returns it).
    Returns gd_* scalars:
      size/degree: n, m, density p, mean degree, degree CV, 5th-percentile degree / mean;
      gd_diam (exact if D given, else a double-sweep lower bound);
      gd_sc2 (from w or D if n <= 3000, else from a landmark Gram, as E2) and
      gd_sc2_snr = 2N/(3 pi d) * SC2/(1-SC2) (N -> L for the landmark Gram): SC2 odds rescaled (T1 §5: the bulk term
        grows like sqrt(N), so this is on the detection-SNR scale, assuming sigma ~ sqrt(p(1-p)));
      centred-adjacency spectrum (C A C): gd_cac_top (top n_top, list), gd_cac_min,
        gd_edge = 2 sqrt(N p (1-p)) (semicircle bulk edge, T1 §2b), gd_n_out = #eigenvalues above it,
        gd_lam_d_edge = lambda_d / edge, gd_lam_d_min = lambda_d / |lambda_min| (empirical edge),
        gd_snr_hat = theta_d / edge with theta the BBP-debiased spike (lambda = theta + s^2/theta,
          s = edge/2; continued as lambda_d/(2 edge) below the edge), on the scale of the T1
          detection SNR N mu_d / edge,
        gd_dk_hat = edge / (lambda_d - lambda_{d+1}) (graph-only Davis-Kahan ratio)."""
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    deg = np.asarray(A.sum(1)).ravel().astype(float)
    m = deg.sum() / 2
    p = 2 * m / (n * (n - 1))
    out = dict(gd_n=int(n), gd_m=int(m), gd_density=float(p), gd_kmean=float(deg.mean()),
               gd_degcv=float(deg.std() / max(deg.mean(), 1e-12)),
               gd_kq05=float(np.quantile(deg, 0.05) / max(deg.mean(), 1e-12)))
    # diameter and SC2
    if D is not None:
        f = D[np.isfinite(D)]
        out["gd_diam"] = int(f.max())
        if w is None and n <= 3000:
            w = cmds(D, d)[1]
    else:
        out["gd_diam"] = _diameter_lb(A, rng)
    if w is None:
        As = _csr(A)
        L = min(landmarks, n)
        lm = rng.choice(n, L, replace=False)
        Dl = _finite_hops(landmark_hops_bfs(As, lm))
        Dll = Dl[:, lm]
        w = landmark_gram(np.maximum(Dll, Dll.T))[0]
        out["gd_sc2_landmarks"] = int(L)
    sc2 = sc2_from_spectrum(np.asarray(w), d)
    out["gd_sc2"] = sc2
    n_eff = out.get("gd_sc2_landmarks", n)  # a landmark Gram's noise bulk scales with L, not N
    out["gd_sc2_snr"] = float(2 * n_eff / (3 * np.pi * d) * sc2 / max(1 - sc2, 1e-12))
    # centred adjacency spectrum
    top, low = _centred_spectrum(A, max(n_top, d + 2))
    edge = 2 * np.sqrt(n * p * (1 - p))
    lam_d, lam_d1 = float(top[d - 1]), float(top[d])
    s = edge / 2
    theta = (lam_d + np.sqrt(lam_d**2 - 4 * s**2)) / 2 if lam_d > edge else lam_d / 2
    out.update(gd_edge=float(edge), gd_cac_top=[round(float(x), 4) for x in top[:n_top]],
               gd_cac_min=low, gd_n_out=int((top > edge).sum()),
               gd_lam_d_edge=float(lam_d / edge), gd_lam_d_min=float(lam_d / max(abs(low), 1e-12)),
               gd_snr_hat=float(theta / edge), gd_dk_hat=float(edge / max(lam_d - lam_d1, 1e-12)))
    return out


def common_neighbours_on_edges(A, chunk=1000):
    """For each stored edge of symmetric A (CSR order), the number of common neighbours.
    Returns (csr A, cn array aligned with A.indices). Chunked rows, never forms the full A^2."""
    As = _csr(A)
    As.sort_indices()
    cn = np.empty(As.nnz)
    for s in range(0, As.shape[0], chunk):
        e = min(s + chunk, As.shape[0])
        C = As[s:e] @ As
        C = C.toarray() if hasattr(C, "toarray") else C
        lo, hi = As.indptr[s], As.indptr[e]
        rows = np.repeat(np.arange(e - s), np.diff(As.indptr[s:e + 1]))
        cn[lo:hi] = C[rows, As.indices[lo:hi]]
    return As, cn


def local_snr(A, A_true=None, z=3.0):
    """Per-node detection SNR from local degrees: s_i = k_true,i / (2 sqrt(k_i (1 - p))),
    p = density. With mean degree k = N p and k_true = N D_true this is the T1 detection SNR
    N mu_d / (2 sqrt(N p (1-p))) divided by g = mu_d / D_true (g ~ 1 for local kernels).
    A_true given (known regime): k_true,i = number of A's edges at i that are also in A_true.
    A_true None (graph-only): k_true,i = number of edges at i with more common neighbours than a
    configuration-model null allows, CN_ij > m0 + z sqrt(m0), m0 = k_i k_j / N (geometric edges
    close triangles, random shortcuts do not)."""
    import scipy.sparse as sp
    As = _csr(A)
    n = As.shape[0]
    deg = np.asarray(As.sum(1)).ravel()
    p = deg.sum() / (n * (n - 1))
    if A_true is not None:
        T = _csr(A_true).multiply(As)
        kt = np.asarray((T > 0).sum(1)).ravel().astype(float)
    else:
        As, cn = common_neighbours_on_edges(As)
        rows = np.repeat(np.arange(n), np.diff(As.indptr))
        m0 = deg[rows] * deg[As.indices] / n
        sup = cn > m0 + z * np.sqrt(m0)
        kt = np.bincount(rows, weights=sup.astype(float), minlength=n)
    return kt / (2 * np.sqrt(np.maximum(deg, 1) * (1 - p)))


def snr_summary(s, prefix):
    s = np.asarray(s, float)
    return {f"{prefix}_q05": float(np.quantile(s, 0.05)), f"{prefix}_q25": float(np.quantile(s, 0.25)),
            f"{prefix}_q50": float(np.median(s))}


def oracle_snr(P, d, N=None):
    """Known-regime T1 ratios from the edge-probability matrix P = E[A | X] on the (sub)sampled
    nodes (diagonal ignored). mu_k = lambda_k(C P C) / n are the centred-operator eigenvalues;
    p = mean off-diagonal P; edge = 2 sqrt(N p (1-p)). Returns
      or_mu_d, or_gap = mu_d - mu_{d+1}, or_g = mu_d / p (useful-signal fraction),
      or_snr = N mu_d / edge (detection SNR, T1 §4), or_rho = edge / (N gap) (Davis-Kahan, T1 §2c).
    For large graphs pass P on a random subsample (~2000 nodes) and N = the full node count."""
    P = np.array(P, float)
    n = len(P)
    N = n if N is None else N
    np.fill_diagonal(P, 0.0)
    p = P.sum() / (n * (n - 1))
    np.fill_diagonal(P, p)  # neutral diagonal: the centred operator sees no self-loops
    Pc = P - P.mean(0) - P.mean(1)[:, None] + P.mean()
    from scipy.linalg import eigh
    w = eigh(Pc, eigvals_only=True, subset_by_index=[n - d - 1, n - 1])[::-1] / n
    edge = 2 * np.sqrt(N * p * (1 - p))
    mu_d, gap = float(w[d - 1]), float(w[d - 1] - w[d])
    return dict(or_mu_d=mu_d, or_gap=gap, or_g=mu_d / max(p, 1e-12), or_snr=N * mu_d / edge,
                or_rho=edge / max(N * gap, 1e-12), or_p=float(p))
