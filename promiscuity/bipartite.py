"""Bipartite cell-bead capture model (runplan_2026-10-14 block B) and the two ways to turn it into a
reconstruction input: projection to a cell-cell graph (shared beads >= t) and a 4-cycle denoising of the
bipartite links. Reused for the mouse twin (block C).

Model (`simulate`):
- Cells uniform in the unit square. Beads on a jittered square grid: a g x g grid (g = round(sqrt(n_beads))),
  each bead moved uniformly within its own grid cell, i.e. stratified uniform (Slide-tags beads form a
  near-regular monolayer). n_beads = g^2 ~ beads_per_cell_ratio * n_cells.
- Each cell-bead pair links independently with probability p = a K(d) + b, K(d) = exp(-d^2 / 2 sigma^2).
  a, b are solved on the realised positions so that the expected links per cell is `links_per_cell` and the
  expected share of links coming from the constant term b is `floor_share`:
      b = floor_share * L / n_beads,   a = (1 - floor_share) * L / sum_b mean_c K(d_cb).
  If a > 1 (the kernel cannot supply that many local captures) a is capped at 1 and b rescaled to keep the
  floor share, so the realised links per cell is below the target; `info["a_capped"]` flags this.
- Each realised link is labelled "floor" with probability b / p (thinning of the two Poisson-like sources);
  the label is for diagnostics only.
- Extra cells (no ground truth) are drawn from the same model; they are rows n_cells .. n_cells + n_extra - 1.
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist


def simulate(n_cells, beads_per_cell_ratio=7.7, links_per_cell=30, floor_share=0.5, sigma=0.05,
             n_extra_cells=0, rng=None):
    """Returns dict with X (cells incl. extra, (n_cells + n_extra, 2)), Y (beads), B (CSR uint8 biadjacency,
    cells x beads), F (CSR uint8, 1 where the link is a floor link), is_gt (bool per cell row), info."""
    rng = np.random.default_rng(rng)
    n_tot = n_cells + n_extra_cells
    X = rng.random((n_tot, 2))
    g = int(round(np.sqrt(beads_per_cell_ratio * n_cells)))
    gx, gy = np.meshgrid(np.arange(g), np.arange(g))
    Y = (np.column_stack([gx.ravel(), gy.ravel()]) + rng.random((g * g, 2))) / g
    nb = len(Y)
    K = np.exp(-cdist(X, Y, "sqeuclidean") / (2 * sigma**2))
    Ksum = K[:n_cells].sum(1).mean()  # expected kernel mass per cell (realised GT positions)
    L, f = float(links_per_cell), float(floor_share)
    b = f * L / nb
    a = (1 - f) * L / Ksum if f < 1 else 0.0
    capped = False
    if a + b > 1:
        capped = True
        if f < 1:
            # keep the floor share: a = 1 - b and b = f/(1-f) * a * Ksum / nb
            r = f / (1 - f) * Ksum / nb
            a = 1 / (1 + r)
            b = r * a
        else:
            b = 1.0
    P = a * K + b
    U = rng.random(P.shape)
    link = U < P
    floor = link & (U < b)  # thinning: the floor part is the first b of [0, p)
    B = sp.csr_matrix(link.astype(np.uint8))
    F = sp.csr_matrix(floor.astype(np.uint8))
    is_gt = np.zeros(n_tot, bool)
    is_gt[:n_cells] = True
    gt_links = link[:n_cells]
    info = dict(a=float(a), b=float(b), a_capped=capped, n_beads=int(nb), kernel_mass=float(Ksum),
                links_per_cell_exp=float(a * Ksum + b * nb),
                links_per_cell=float(gt_links.sum(1).mean()),
                cells_per_bead=float(gt_links.sum(0).mean()),
                floor_share_real=float(floor[:n_cells].sum() / max(gt_links.sum(), 1)))
    return dict(X=X, Y=Y, B=B, F=F, is_gt=is_gt, info=info)


def project(B, t):
    """Cell-cell projection: edge (i, j) if cells i, j share >= t beads; weight = shared count.
    Returns a symmetric CSR (int32), zero diagonal."""
    B = sp.csr_matrix(B, dtype=np.int32)
    S = (B @ B.T).tocsr()
    S.setdiag(0)
    S.eliminate_zeros()
    if t > 1:
        S.data[S.data < t] = 0
        S.eliminate_zeros()
    return S


def projection_floor_flags(B, F, S):
    """For each stored edge of projection S (CSR order): an edge is a "floor edge" if more than half of
    the beads the two cells share are floor-tainted, a shared bead being floor-tainted if at least one of
    its two links (c_i, b) or (c_j, b) is a floor link. Returns a bool array aligned with S.data."""
    B = sp.csr_matrix(B, dtype=np.int32)
    T = sp.csr_matrix(B - F, dtype=np.int32)  # true (kernel) links only
    clean = (T @ T.T).tocsr()  # shared beads where both links are kernel links
    S = S.tocsr(); S.sort_indices()
    rows = np.repeat(np.arange(S.shape[0]), np.diff(S.indptr))
    cl = np.asarray(clean[rows, S.indices]).ravel()
    tainted = S.data - cl
    return tainted > 0.5 * S.data


def bipartite_adjacency(B):
    """Square symmetric CSR on cells (0..n_c-1) then beads (n_c..)."""
    B = sp.csr_matrix(B, dtype=float)
    return sp.bmat([[None, B], [B.T, None]], format="csr")


def link_support(B):
    """Per link (c, b) of B (in B's CSR order): (n_support, n_squares).
    n_support = number of other cells c' on bead b that share >= 1 *other* bead with c;
    n_squares = number of 4-cycles c-b-c'-b'-c through the link = sum over c' on b of (shared(c, c') - 1)
    (the library's EdgeScorer.square_bipartite count)."""
    B = sp.csr_matrix(B, dtype=np.int32)
    B.sort_indices()
    S = (B @ B.T).toarray()
    np.fill_diagonal(S, 0)
    Sup = (S >= 2).astype(np.float32)
    Sq = np.where(S >= 1, S - 1, 0).astype(np.float32)
    Bd = B.toarray().astype(np.float32)
    sup_all = Sup @ Bd  # (c, b): #c' with shared >= 2 and B[c', b] = 1
    sq_all = Sq @ Bd
    rows = np.repeat(np.arange(B.shape[0]), np.diff(B.indptr))
    return sup_all[rows, B.indices], sq_all[rows, B.indices]


def denoise(B, s, F=None):
    """Common-neighbour filter on bipartite links: keep link (c, b) iff at least s other cells on bead b
    share at least one other bead with c (each such cell closes >= 1 four-cycle c-b-c'-b'-c through the
    link; `link_support` n_support). A floor link from a far-away bead has no such partners unless the
    bead's other cells happen to be near c. Returns (B_filtered CSR uint8, diagnostics dict)."""
    B = sp.csr_matrix(B, dtype=np.uint8)
    B.sort_indices()
    sup, _ = link_support(B)
    keep = sup >= s
    rows = np.repeat(np.arange(B.shape[0]), np.diff(B.indptr))
    Bf = sp.csr_matrix((np.ones(keep.sum(), np.uint8), (rows[keep], B.indices[keep])), shape=B.shape)
    diag = dict(kept_frac=float(keep.mean()) if keep.size else 0.0)
    if F is not None:
        F = sp.csr_matrix(F, dtype=np.uint8)
        isf = np.asarray(F[rows, B.indices]).ravel() > 0
        diag.update(floor_kept_frac=float(keep[isf].mean()) if isf.any() else None,
                    true_kept_frac=float(keep[~isf].mean()) if (~isf).any() else None,
                    floor_share_after=float(isf[keep].mean()) if keep.any() else None)
    return Bf, diag


def cmds_fast(D, k):
    """Classical MDS (top-k eigenpairs of the double-centred squared-distance Gram) with eigsh instead of a
    full eigh: same embedding as promiscuity.methods.cmds up to sign, much faster at 4k nodes."""
    from scipy.sparse.linalg import eigsh
    D2 = D**2
    G = -0.5 * (D2 - D2.mean(0) - D2.mean(1)[:, None] + D2.mean())
    del D2
    w, V = eigsh(G, k=k, which="LA")
    o = np.argsort(w)[::-1]
    return V[:, o] * np.sqrt(np.maximum(w[o], 0))


_SMACOF_KERNEL = None


def _smacof_kernel():
    global _SMACOF_KERNEL
    if _SMACOF_KERNEL is None:
        import numba

        @numba.njit(cache=False, nogil=True, fastmath=True)
        def step(D, X, Xn):
            """One Guttman transform with no n x n temporaries (upper triangle only). Returns
            (stress(X), sum_{i<j} d_ij(X)^2) and writes X_new = B(X) X / n into Xn
            (B as in sklearn: ratio D/d, d = 0 replaced by 1e-5)."""
            n, k = X.shape
            stress = 0.0
            ssd = 0.0
            Xn[:, :] = 0.0
            for i in range(n):
                for j in range(i + 1, n):
                    d2 = 0.0
                    for c in range(k):
                        t = X[i, c] - X[j, c]
                        d2 += t * t
                    d = np.sqrt(d2)
                    r = D[i, j] - d
                    stress += r * r
                    ssd += d2
                    if d == 0.0:
                        d = 1e-5
                    ratio = D[i, j] / d
                    for c in range(k):
                        t = ratio * (X[i, c] - X[j, c])
                        Xn[i, c] += t
                        Xn[j, c] -= t
            for i in range(n):
                for c in range(k):
                    Xn[i, c] /= n
            return stress, ssd
        _SMACOF_KERNEL = step
    return _SMACOF_KERNEL


def smacof_metric(D, X0, max_iter=300, eps=1e-6):
    """Metric SMACOF with the same iteration and stopping rule as sklearn.manifold._mds._smacof_single
    (metric=True, sklearn 1.9): X <- B(X) X / n; stop when (stress_old - stress) / sum_{i<j} d_ij^2 < eps.
    A numba loop with O(n k) memory: sklearn takes ~4 s per iteration at n = 4.3k on the busy machine
    (pilot), which would be ~20 min per bipartite graph. Returns (X, stress, n_iter)."""
    step = _smacof_kernel()
    D = np.ascontiguousarray(D, dtype=np.float64)
    X = np.array(X0, dtype=np.float64, order="C")
    Xn = np.empty_like(X)
    step(D, X, Xn)  # sklearn: first update before the first stress
    X, Xn = Xn, X
    old = None
    for it in range(1, max_iter + 1):
        stress, ssd = step(D, X, Xn)  # stress of the current X; next iterate into Xn
        if old is not None and (old - stress) / ssd < eps:
            return X, stress, it
        old = stress
        if it == max_iter:
            break
        X, Xn = Xn, X
    return X, stress, max_iter


def smacof_ci_fast(D, k, seed=None):
    """SMACOF-ci: metric SMACOF initialised at classical MDS (cmds_fast + smacof_metric). Same algorithm as
    promiscuity.methods.smacof(D, k, seed, init="classical"); seed unused (deterministic init).
    Returns (Y_smacof, Y_cmds)."""
    Y0 = cmds_fast(D, k)
    return smacof_metric(D, Y0)[0], Y0
