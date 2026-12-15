"""Shared pieces for the 2026-10-13 limit runs (runplan steps 2 and 3): kernel-tail graphs as in E1,
uniform-noise graphs as in E0, the full method set on one graph, and the predictor columns.

Method set (runplan "Methods recorded in every run"): SMACOF random init (`smacof`, the paper's
setting) and CMDS init (`smacof_ci`), classical MDS, Laplacian eigenmaps, ASE+Isomap, and centred
ASE only where the hop diameter is > 2 (at diameter 2 it equals CMDS, T1 §1).
Above `DENSE_MAX` nodes: landmark SMACOF + out-of-sample refinement (E2's `lsmacof`), landmark
CMDS and Pivot MDS on 256 max/min landmarks, and the eigsh versions of the spectral methods."""
import time
import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import pdist, squareform

import promiscuity.methods as M

DENSE_MAX = 4000
LANDMARKS = (256, 1024)  # landmark-set sizes above DENSE_MAX (nested max/min prefixes)
KERNELS = {"hard": None, "gauss": None, "exp": None, "stretched": None,
           **{f"power{a}": a for a in (1, 1.5, 2, 2.5, 3, 4, 6)}}


def f_kernel(name, x):
    """E1 kernel shapes f(d / ell), f(0) = 1."""
    if name == "hard":
        return (x <= 1).astype(float)
    if name == "gauss":
        return np.exp(-(x**2))
    if name == "exp":
        return np.exp(-x)
    if name == "stretched":
        return np.exp(-np.sqrt(x))
    return (1 + x) ** (-KERNELS[name])


def solve_ell(kernel, d, beta, dens, iters=60):
    """Bisection on log(ell) so that mean(beta * f(d / ell)) = dens (as E1)."""
    lo, hi = 1e-6, 1e3
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if beta * f_kernel(kernel, d / mid).mean() < dens else (lo, mid)
    return float(np.sqrt(lo * hi))


def kernel_graph(Dist, kernel, beta, dens, rng):
    """E1 graph on fixed positions. Returns (A uint8, P = E[A|X], A_geo, info).
    A_geo marks the drawn edges no longer than the hard radius at the same density (the
    'geometric' edges used as truth by local_snr; everything longer counts as a shortcut)."""
    n = len(Dist)
    iu = np.triu_indices(n, 1)
    d = Dist[iu]
    ell = solve_ell(kernel, d, beta, dens)
    p = beta * f_kernel(kernel, d / ell)
    keep = rng.random(len(d)) < p
    A = squareform(keep.astype(np.uint8))
    P = squareform(p)
    r_hard = np.quantile(d, dens)
    A_geo = squareform((keep & (d <= r_hard)).astype(np.uint8))
    el = d[keep]
    info = dict(ell=ell, density=float(keep.mean()), r_hard=float(r_hard),
                frac_long=float((el > r_hard).mean()) if el.size else None,
                edge_len_q50=float(np.median(el)) if el.size else None)
    return A, P, A_geo, info


def uniform_graph(Dist, d_true, d_false, rng):
    """E0 graph: hard RGG at realised density d_true plus uniform false edges at d_false.
    Returns (A, P = E[A|X] = (1-q')K + q', K, info)."""
    K, eps = M.hard_graph(Dist, d_true)
    A, m = M.add_uniform_false(K, d_false, rng)
    q = d_false / (1 - d_true)
    P = (1 - q) * K + q
    return A, P, K, dict(eps=float(eps), n_false=int(m), q_false=float(q))


def predictors(A, P, A_true, k, D=None, w=None, seed=0, sub=2000):
    """All predictor columns for one (LCC) graph: graph-only diagnostics, oracle T1 ratios, and
    per-node local SNR (known-truth and graph-only) summaries."""
    row = M.graph_diagnostics(A, k, D=D, w=w, seed=seed)
    n = len(P)
    if n > 3000:
        idx = np.sort(np.random.default_rng(seed).choice(n, sub, replace=False))
        row.update(M.oracle_snr(P[np.ix_(idx, idx)], k, N=n))
    else:
        row.update(M.oracle_snr(P, k))
    s_true = M.local_snr(A, A_true)
    row.update(M.snr_summary(s_true, "lsnr_true"))
    row.update(M.snr_summary(M.local_snr(A), "lsnr_hat"))
    return row, s_true


def reconstruct(A, k, seed, X=None, skip=()):
    """Run the method set on a connected graph A (dense uint8). Returns (dict name -> Y,
    hop matrix or landmark block, cmds spectrum or None, timings, extra row fields)."""
    n = len(A)
    recon, tm, extra = {}, {}, {}

    def run(name, f):
        if name in skip:
            return
        s = time.time()
        try:
            recon[name] = f()
        except Exception as e:  # record, don't crash the grid
            extra[f"err_{name}"] = repr(e)[:200]
        tm[name] = round(time.time() - s, 2)

    if n <= DENSE_MAX:
        s = time.time()
        D = shortest_path(A.astype(float), directed=False, unweighted=True)
        tm["hops"] = round(time.time() - s, 2)
        diam = int(D.max())
        s = time.time()
        Ycl, w = M.cmds(D, k)
        tm["cmds"] = round(time.time() - s, 2)
        recon["cmds"] = Ycl
        run("smacof", lambda: M.smacof(D, k, seed))
        run("smacof_ci", lambda: M.smacof(D, k, seed, init="classical"))
        big = n > 2500  # partial eigensolvers (same top eigenvectors; full eigh is ~50 s at 4k)
        if diam > 2:
            run("ase_c", lambda: (M.centred_ase_fast if big else M.centred_ase)(A, k))
        run("lapeig", lambda: (M.laplacian_eigenmaps_fast if big else M.laplacian_eigenmaps)(A, k))
        run("ase_isomap", lambda: (M.ase_isomap_fast if big else M.ase_isomap)(A, k))
        return recon, D, w, tm, extra
    # landmark path
    import scipy.sparse as sp
    As = sp.csr_matrix(A, dtype=float)
    rng = np.random.default_rng(seed)
    s = time.time()
    # max/min sequences are nested, so the 256-landmark set is the prefix of the 1024 one. At hop
    # diameter 2 a landmark method sees the signal through L columns only (expected SNR ~ sqrt(L/N)
    # of the full one), hence the second, larger set.
    lm_all, Dl_all = M.maxmin_landmarks(As, LANDMARKS[-1], rng, hop_fn=M.landmark_hops_bfs)
    tm["hops"] = round(time.time() - s, 2)
    for nl in LANDMARKS:
        lm, Dl, suf = lm_all[:nl], Dl_all[:nl], "" if nl == LANDMARKS[0] else f"_L{nl}"
        run("lmds_cl" + suf, lambda: M.lmds_classical(Dl, lm, k)[0])
        s = time.time()
        try:
            Ytri, Yref = M.lmds_smacof(Dl, lm, k, seed, refine_iter=30)
            recon["lsmacof_tri" + suf], recon["lsmacof" + suf] = Ytri, Yref
        except Exception as e:
            extra["err_lsmacof" + suf] = repr(e)[:200]
        tm["lsmacof" + suf] = round(time.time() - s, 2)
        run("pivot" + suf, lambda: M.pivot_mds(Dl, k)[0])
    Dl = Dl_all
    run("ase_c", lambda: M.centred_ase_fast(A, k))
    run("lapeig", lambda: M.laplacian_eigenmaps_fast(A, k))  # dense: the helper is not sparse-aware
    run("ase_isomap", lambda: M.ase_isomap_fast(As, k))
    extra["diameter_lb"] = int(np.nanmax(np.where(np.isfinite(Dl), Dl, np.nan)))
    return recon, None, None, tm, extra


def score(recon, X, row, cpd_sub=3000, seed=0, groups=None):
    """CPD and KNN(15) per method. CPD on a fixed random subsample above cpd_sub nodes.
    groups: optional {name: node index array}; adds per-group KNN and within-group CPD."""
    n = len(X)
    sub = np.arange(n) if n <= cpd_sub else np.sort(np.random.default_rng(seed).choice(n, cpd_sub, replace=False))
    knn_true = M.knn_indices(X, 15)
    for name, Y in recon.items():
        if Y is None or not np.all(np.isfinite(Y)):
            continue
        row[f"cpd_{name}"] = M.cpd(X[sub], Y[sub])
        ir = M.knn_indices(Y, 15)
        hit = (knn_true[:, :, None] == ir[:, None, :]).sum((1, 2)) / 15
        row[f"knn_{name}"] = float(hit.mean())
        for g, idx in (groups or {}).items():
            if len(idx) < 30:
                continue
            row[f"knn_{name}_{g}"] = float(hit[idx].mean())
            gi = idx if len(idx) <= cpd_sub else np.sort(np.random.default_rng(seed).choice(idx, cpd_sub, replace=False))
            row[f"cpd_{name}_{g}"] = M.cpd(X[gi], Y[gi])
    return row
