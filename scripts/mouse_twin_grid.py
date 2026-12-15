"""E1 (runplan_2026-10-14 v5): mouse twin phase map. For each (floor share f, capture multiplier, sigma, seed) one
twin bipartite graph is simulated on the real mouse positions (scripts/mouse_twin.py model), then projected at every
threshold t. Per projected graph: whole-embryo accuracy and oracle + graph-only features for the predictor (E2).

Run: PYTHONPATH=. .venv/bin/python scripts/mouse_twin_grid.py --out runs/2026-10-15_mouse/twin_grid --jobs 104
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse, json, sys, time, traceback, zlib, warnings
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, shortest_path
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import mouse_twin as T
import promiscuity.methods as M
from promiscuity.bipartite import smacof_ci_fast

FS = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MULTS = [0.5, 1.0, 2.0]
SIGMAS = [12.0, 25.0]
TS = [1, 2, 3, 4, 5, 6, 7, 8, 10]


def features(A, X, sigma):
    """Oracle and graph-only features of one projected graph (whole graph and its LCC)."""
    n = A.shape[0]
    deg = np.asarray(A.sum(1)).ravel()
    I, J = sp.triu(A, 1).nonzero()
    dl = np.linalg.norm(X[I] - X[J], axis=1)
    # a local capture reaches at most 4 sigma from the cell (mouse_twin.simulate), so a true pair is < 8 sigma apart;
    # floor pairs that close are negligible (pilot: a 3-sigma cut mislabelled 60% of floor-free edges as floor)
    true_d = 8 * sigma
    nt = (dl < true_d).sum()
    f = dict(k_mean=float(deg.mean()), n_edges=int(len(I)),
             floor_share_or=float(1 - nt / max(len(I), 1)), k_true_or=float(2 * nt / n),
             edge_len_q50=float(np.median(dl)) if len(dl) else None)
    f["snr_or"] = f["k_true_or"] / (2 * np.sqrt(max(f["k_mean"], 1e-9)))  # g ~ 1 (sigma << sample)
    nc, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab)
    idx = np.flatnonzero(lab == np.argmax(sizes))
    f.update(n_lcc=int(len(idx)), lcc_frac=float(len(idx) / n), n_comp_ge50=int((sizes >= 50).sum()),
             frac_in_comp_ge50=float(sizes[sizes >= 50].sum() / n))
    return f, idx


def run_one(f_floor, mult, sigma, seed, X, deg, n_beads, bw):
    out = []
    try:
        key = f"grid|{f_floor}|{mult}|{sigma}|{seed}"
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        B, _ = T.simulate(X, deg, n_beads, sigma, f_floor, rng, mult, bead_w=bw)
        S, _ = T.proj_k(B, len(X))
        for t in TS:
            t0 = time.time()
            row = dict(f=f_floor, mult=mult, sigma=sigma, seed=seed, t=t, key=f"{key}|{t}")
            A = (S >= t).astype(np.uint8); A.eliminate_zeros()
            fe, idx = features(A, X, sigma)
            row.update(fe)
            if len(idx) >= 50:
                Al = A[idx][:, idx]
                Ad = Al.toarray()
                D = shortest_path(sp.csr_matrix(Ad, dtype=float), directed=False, unweighted=True)
                row["lcc_diameter"] = int(D.max())
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        g = M.graph_diagnostics(Ad, 2, D=D, seed=seed)
                        row.update({k: v for k, v in g.items() if k in ("gd_snr_hat", "gd_sc2", "gd_sc2_snr", "gd_degcv", "gd_kmean", "gd_dk_hat")})
                    except Exception as e:
                        row["err_gd"] = repr(e)[:200]
                    ls = M.local_snr(Al)
                    row.update(lsnr_hat_q50=float(np.median(ls)), lsnr_hat_mean=float(ls.mean()))
                Y = smacof_ci_fast(D, 2)[0]
                Xc = X[idx]
                sub = np.arange(len(idx)) if len(idx) <= 3000 else np.sort(np.random.default_rng(0).choice(len(idx), 3000, replace=False))
                row["lcc_cpd"] = M.cpd(Xc[sub], Y[sub])
                kt, ir = M.knn_indices(Xc, 15), M.knn_indices(Y, 15)
                row["lcc_knn"] = float(((kt[:, :, None] == ir[:, None, :]).sum((1, 2)) / 15).mean())
            row["time_s"] = round(time.time() - t0, 1)
            out.append(row)
    except Exception:
        out.append(dict(f=f_floor, mult=mult, sigma=sigma, seed=seed, error=traceback.format_exc()[-1200:]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=104)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--floors", type=float, nargs="+", default=None, help="subset of FS (overnight K6: 0.6 0.7 0.8)")
    ap.add_argument("--seed_list", type=int, nargs="+", default=None, help="explicit seeds instead of range(--seeds)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X, B, deg, kreal, bw = T.real_stats()
    seeds = a.seed_list if a.seed_list is not None else range(a.seeds)
    cfg = [(f, m, s, sd) for f in (a.floors or FS) for m in MULTS for s in SIGMAS for sd in seeds]
    # heavy (low floor, many captures -> dense projections) first
    cfg.sort(key=lambda c: (c[0], -c[1]))
    if a.limit:
        cfg = cfg[: a.limit]
    res = out / "results.jsonl"
    done = set()
    if res.exists():
        for l in res.open():
            r = json.loads(l)
            if "error" not in r:
                done.add((r["f"], r["mult"], r["sigma"], r["seed"]))
    todo = [c for c in cfg if c not in done]
    with res.open("a") as fh:
        for rows in Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
                delayed(run_one)(*c, X, deg, B.shape[1], bw) for c in todo):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
