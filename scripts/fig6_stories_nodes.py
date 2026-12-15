"""Per-node placement error (SPEC addendum X-F). Output runs/2026-11-10_fig6_stories/nodes.csv
  nice -n 19 .venv/bin/python scripts/fig6_stories_nodes.py"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, zlib
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import shortest_path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import fig6_stories_sweep as S  # noqa: E402
import promiscuity.methods as M  # noqa: E402


def one(t):
    rng = np.random.default_rng(zlib.crc32(S.key(t).encode()))          # same stream as the sweep
    X, dim = S.points(t["geom"], rng); d = pdist(X); m = len(d)
    r = np.quantile(d, t["d"]); keep0 = rng.random(m) < (d <= r).astype(float)
    nf = int(round(t["ratio"] * t["d"] * m))
    keep, nf = S.add_false(keep0, d, nf, t["noise"], rng)
    A = squareform(keep.astype(np.uint8)); F = squareform((keep & ~keep0).astype(np.uint8))
    idx = M.largest_cc(A); A, Xl = A[np.ix_(idx, idx)], X[idx]
    Dsp = shortest_path(A.astype(float), directed=False, unweighted=True)
    Y = M.smacof(Dsp, dim, t["seed"], init="classical")
    Yc, Xc = Y - Y.mean(0), Xl - Xl.mean(0); U, _, Vt = np.linalg.svd(Yc.T @ Xc)
    Ya = np.sqrt((Xc ** 2).sum() / (Yc ** 2).sum()) * Yc @ (U @ Vt)
    Dx = squareform(pdist(X)); dens = (Dx < 0.05).sum(1) - 1
    return pd.DataFrame(dict(geom=t["geom"], noise=t["noise"], ratio=t["ratio"], d=t["d"], seed=t["seed"], node=idx,
                             x=Xl[:, 0], y=Xl[:, 1], yx=Ya[:, 0], yy=Ya[:, 1], local=dens[idx],
                             deg_true=squareform(keep0.astype(np.uint8)).sum(1)[idx], deg_false=F.sum(1)[idx],
                             err=np.hypot(*(Ya - Xc).T) / 0.5))


if __name__ == "__main__":
    os.nice(19)
    T = [dict(exp=e, geom=g, kernel="hard", beta=1.0, noise=nz, ratio=r, d=dd, seed=s)
         for e, g, nz in (("XA", "disk", "uniform"), ("XA", "inhom", "uniform"), ("XC", "disk", "hub"))
         for r in (0.1, 0.3) for dd in (0.05, 0.1, 0.2) for s in range(3)]
    R = pd.concat(Parallel(n_jobs=8)(delayed(one)(t) for t in T), ignore_index=True)
    R.to_csv(S.OUT / "nodes.csv", index=False)
    out = []
    for (g, nz, r, dd), q in R.groupby(["geom", "noise", "ratio", "d"]):
        lo, hi = q.local.quantile([1 / 3, 2 / 3]); top = q.deg_false >= q.deg_false.quantile(0.95)
        out.append(dict(geom=g, noise=nz, ratio=r, d=dd, err=q.err.median(), err_sparse=q[q.local <= lo].err.median(),
                        err_dense=q[q.local >= hi].err.median(), err_topfalse=q[top].err.median(), err_rest=q[~top].err.median()))
    O = pd.DataFrame(out); O["X3"] = O.err_sparse / O.err_dense; O["X4"] = O.err_topfalse / O.err_rest
    print(O.round(3).to_string())
