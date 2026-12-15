"""Mouse bead-level twin (runplan_2026-10-14 block C, steps C3 + C4).

The bipartite capture is simulated on the REAL mouse cell positions, then projected and thresholded exactly as in the
paper (cells linked if they share >= t beads):
  - beads: jittered grid over the cells' bounding box, as many beads as the real data (35,432; spacing ~15 um);
  - each cell c keeps its REAL number of bead links L_c (degree heterogeneity as measured);
  - a share f of those links is "floor" (anywhere in the sample); the rest are drawn from a Gaussian capture kernel
    of width sigma (um) around the cell, sampled without replacement among nearby beads;
  - beads are as uneven as in the real data: each bead gets a weight drawn from the REAL bead degree distribution
    (median 4 cells, 99.9% quantile 112, max 240) and both floor and local captures pick beads in proportion to it.
    Without this the twin cannot reach the real k(t = 1) = 848 (size-biased bead degree E[m^2]/E[m] - 1 = 18).
Fit (C3): (sigma, f) chosen to match the census mean degree k(t) for t = 1..8 (log scale, runs/2026-10-15_mouse/
census/summary.txt). The LCC sizes and CPD per t are NOT fitted; they are the out-of-sample check.
What-if (C4): the fitted twin with lower floor share and/or more captures per cell.
Ablation: at each t the twin's projected graph is rewired into an independent-edge graph with the same degree
sequence and the same edge-length distribution (configuration rewiring within length bins), to test whether the
projection's correlated edges matter.

Run: PYTHONPATH=. .venv/bin/python scripts/mouse_twin.py fit --out runs/2026-10-15_mouse/twin --jobs 60
     PYTHONPATH=. .venv/bin/python scripts/mouse_twin.py recon --out runs/2026-10-15_mouse/twin --jobs 60
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse, json, sys, time, traceback, zlib
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components, shortest_path
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import mouse_census as MC
import promiscuity.methods as M
from promiscuity.bipartite import smacof_ci_fast

TS = [1, 2, 3, 4, 5, 6, 7, 8]
SIGMAS = [8, 12, 16, 20, 25, 30, 40, 60]
FLOORS = [0.2, 0.35, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]


def real_stats():
    X, B = MC.load()
    deg = np.asarray(B.sum(1)).ravel().astype(int)
    S = (B @ B.T).tocsr(); S.setdiag(0); S.eliminate_zeros()
    k = {t: float((S >= t).sum() / len(X)) for t in TS}
    bw = np.asarray(B.sum(0)).ravel()
    return X, B, deg, k, bw[bw > 0]


def simulate(X, deg, n_beads, sigma, f, rng, link_mult=1.0, bead_w=None):
    lo, hi = X.min(0) - 2 * sigma, X.max(0) + 2 * sigma
    g = int(round(np.sqrt(n_beads)))
    gx, gy = np.meshgrid(np.arange(g), np.arange(g))
    Y = lo + (np.column_stack([gx.ravel(), gy.ravel()]) + rng.random((g * g, 2))) / g * (hi - lo)
    nb = len(Y)
    w_b = np.ones(nb) if bead_w is None else rng.choice(bead_w, nb).astype(float)
    pf = w_b / w_b.sum()
    tree = cKDTree(Y)
    rows, cols, flo = [], [], []
    L = np.maximum(1, np.round(deg * link_mult)).astype(int)
    nf = rng.binomial(L, f)
    near = tree.query_ball_point(X, 4 * sigma)
    for c in range(len(X)):
        nt = L[c] - nf[c]
        cand = np.array(near[c], dtype=int)
        chosen = np.empty(0, int)
        if nt > 0 and len(cand):
            w = np.exp(-((Y[cand] - X[c]) ** 2).sum(1) / (2 * sigma**2)) * w_b[cand]
            nt = min(nt, len(cand))
            chosen = rng.choice(cand, nt, replace=False, p=w / w.sum())
        fl = rng.choice(nb, nf[c], replace=False, p=pf) if nf[c] else np.empty(0, int)
        allb = np.concatenate([chosen, fl])
        rows += [c] * len(allb); cols += allb.tolist(); flo += [0] * len(chosen) + [1] * len(fl)
    B = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(X), nb))
    B.data[:] = 1.0
    return B, Y


def proj_k(B, n):
    S = (B @ B.T).tocsr(); S.setdiag(0); S.eliminate_zeros()
    return S, {t: float((S >= t).sum() / n) for t in TS}


def fit_one(sigma, f, seed, X, deg, n_beads, kreal, bw):
    rng = np.random.default_rng(zlib.crc32(f"fit|{sigma}|{f}|{seed}".encode()))
    B, _ = simulate(X, deg, n_beads, sigma, f, rng, bead_w=bw)
    _, k = proj_k(B, len(X))
    err = float(np.mean([(np.log(k[t] + 1e-3) - np.log(kreal[t] + 1e-3)) ** 2 for t in TS]))
    return dict(sigma=sigma, f=f, seed=seed, err=err, **{f"k_t{t}": k[t] for t in TS})


def rewire_independent(A, X, rng, nbins=40):
    """Independent-edge graph with the same degree sequence (approximately) and the same edge-length distribution:
    for each edge-length bin, endpoints are re-paired at random among the stubs of that bin, keeping only pairs whose
    distance falls in the same bin (one pass of rejection; unmatched stubs dropped)."""
    I, J = sp.triu(A, 1).nonzero()
    d = np.linalg.norm(X[I] - X[J], axis=1)
    if len(d) == 0:
        return A
    edges = np.quantile(d, np.linspace(0, 1, nbins + 1))
    lab = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, nbins - 1)
    tree = cKDTree(X)
    newI, newJ = [], []
    for b in range(nbins):
        idx = np.flatnonzero(lab == b)
        if not len(idx):
            continue
        lo, hi = edges[b], edges[b + 1]
        stubs = np.concatenate([I[idx], J[idx]])
        rng.shuffle(stubs)
        for u in stubs[: len(idx)]:
            cand = tree.query_ball_point(X[u], hi)
            cand = [v for v in cand if v != u and np.linalg.norm(X[v] - X[u]) >= lo]
            if cand:
                newI.append(u); newJ.append(cand[rng.integers(len(cand))])
    R = sp.coo_matrix((np.ones(len(newI)), (newI, newJ)), shape=A.shape).tocsr()
    R = ((R + R.T) > 0).astype(np.uint8)
    R.setdiag(0); R.eliminate_zeros()
    return R


def recon_graph(A, X):
    nc, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab)
    big = np.argmax(sizes)
    idx = np.flatnonzero(lab == big)
    out = dict(n_lcc=int(len(idx)), k_mean=float(A.sum() / A.shape[0]), n_comp_ge50=int((sizes >= 50).sum()),
               cells_in_comp_ge50=int(sizes[sizes >= 50].sum()))
    if len(idx) < 50:
        return out
    Ad = A[idx][:, idx].toarray()
    D = shortest_path(sp.csr_matrix(Ad, dtype=float), directed=False, unweighted=True)
    Y = smacof_ci_fast(D, 2)[0]
    Xc = X[idx]
    sub = np.arange(len(idx)) if len(idx) <= 3000 else np.sort(np.random.default_rng(0).choice(len(idx), 3000, replace=False))
    out["lcc_cpd"] = M.cpd(Xc[sub], Y[sub])
    kt, ir = M.knn_indices(Xc, 15), M.knn_indices(Y, 15)
    out["lcc_knn"] = float(((kt[:, :, None] == ir[:, None, :]).sum((1, 2)) / 15).mean())
    out["lcc_diameter"] = int(D.max())
    return out


def recon_one(cfg, X, deg, n_beads, bw):
    try:
        t0 = time.time()
        rng = np.random.default_rng(zlib.crc32(json.dumps(cfg, sort_keys=True).encode()))
        B, _ = simulate(X, deg, n_beads, cfg["sigma"], cfg["f"], rng, cfg.get("link_mult", 1.0), bead_w=bw)
        S, _ = proj_k(B, len(X))
        A = (S >= cfg["t"]).astype(np.uint8); A.eliminate_zeros()
        if cfg.get("ablate"):
            A = rewire_independent(A, X, rng)
        row = dict(cfg, **recon_graph(A, X))
        row["time_s"] = round(time.time() - t0, 1)
        return row
    except Exception:
        return dict(cfg, error=traceback.format_exc()[-1200:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "recon"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X, B, deg, kreal, bw = real_stats()
    n_beads = B.shape[1]
    if a.mode == "fit":
        json.dump(dict(kreal=kreal, n_beads=n_beads, deg_mean=float(deg.mean()), deg_cv=float(deg.std() / deg.mean())),
                  open(out / "real.json", "w"), indent=1)
        rows = Parallel(n_jobs=a.jobs)(delayed(fit_one)(s, f, sd, X, deg, n_beads, kreal, bw)
                                       for s in SIGMAS for f in FLOORS for sd in range(a.seeds))
        pd.DataFrame(rows).to_csv(out / "fit.csv", index=False)
        g = pd.DataFrame(rows).groupby(["sigma", "f"]).err.mean().sort_values()
        print(g.head(10).to_string())
        return
    fit = pd.read_csv(out / "fit.csv").groupby(["sigma", "f"]).err.mean().sort_values()
    sig, f = fit.index[0]
    json.dump(dict(sigma=float(sig), f=float(f)), open(out / "best_fit.json", "w"))
    cfgs = []
    for sd in range(a.seeds):
        for t in TS:
            cfgs.append(dict(kind="twin", sigma=float(sig), f=float(f), t=t, seed=sd))
            if t >= 3:  # rewiring is a Python loop over stubs; t <= 2 has 0.2-2M edges
                cfgs.append(dict(kind="ablate", sigma=float(sig), f=float(f), t=t, seed=sd, ablate=True))
            for f2 in (0.0, 0.3, 0.6):  # C4: lower floor
                cfgs.append(dict(kind="whatif_floor", sigma=float(sig), f=f2, t=t, seed=sd))
            for m in (3.0, 10.0):  # C4: more captures at the fitted floor
                cfgs.append(dict(kind="whatif_links", sigma=float(sig), f=float(f), t=t, seed=sd, link_mult=m))
    done = set()
    res = out / "recon.jsonl"
    if res.exists():
        done = {json.dumps({k: v for k, v in json.loads(l).items() if k in ("kind", "sigma", "f", "t", "seed", "ablate", "link_mult")}, sort_keys=True)
                for l in res.open() if "error" not in l}
    todo = [c for c in cfgs if json.dumps(c, sort_keys=True) not in done]
    with res.open("a") as fh:
        for row in Parallel(n_jobs=a.jobs, return_as="generator_unordered")(delayed(recon_one)(c, X, deg, n_beads, bw) for c in todo):
            fh.write(json.dumps(row) + "\n"); fh.flush()


if __name__ == "__main__":
    main()
