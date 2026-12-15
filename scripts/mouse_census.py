"""Mouse embryo census (runplan_2026-10-14 block C, steps C1 + C2).

For each shared-bead threshold t, the cell-cell projection is rebuilt from the library's bipartite edge list
(cells linked if they share >= t beads). It is placed on the guideline from the edges themselves, with no
mixture fit:
  - empirical kernel P(d) = edges / pairs per 25 um distance bin (all cells with positions);
  - floor rate b = median P(d) over d > 800 um (the capture kernel, sigma ~ 30-55 um, is negligible there);
    floor share = b * pairs / edges; k_true = k * (1 - floor share);
  - oracle SNR / g from P_ij = P(d_ij) on the largest component (promiscuity.methods.oracle_snr).
Then SMACOF-ci and LE on the largest component (LCC) and SMACOF-ci on every other component with >= 50 cells,
scored by CPD and KNN(15). C2: per-node graph-only local SNR, known-truth local SNR (true edges = shorter than
150 um ~ 3 sigma) and per-node KNN hit, saved for the maps.

Run: PYTHONPATH=. .venv/bin/python scripts/mouse_census.py --out runs/2026-10-15_mouse/census --jobs 12
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse, json, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import pdist, squareform
from joblib import Parallel, delayed

import promiscuity.methods as M

DATA = "external/spatial-graph-algorithms/data/experimental/mouse_embryo_bipartite"
TS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12]
BINS = np.arange(0, 4200, 25.0)
FLOOR_D = 800.0
TRUE_D = 150.0


def load():
    P = pd.read_csv(f"{DATA}/original_positions.csv")
    E = pd.read_csv(f"{DATA}/edge_list.csv")
    cells = P.node_id.to_numpy()
    cid = {c: i for i, c in enumerate(cells)}
    is_cell = E.target.isin(cid)  # orientation: bead,cell rows (checked: cell ids are the position ids)
    cell = np.where(is_cell, E.target, E.source)
    bead = np.where(is_cell, E.source, E.target)
    ci = np.array([cid[c] for c in cell])
    _, bi = np.unique(bead, return_inverse=True)
    B = sp.csr_matrix((np.ones(len(ci)), (ci, bi)), shape=(len(cells), bi.max() + 1))
    B.data[:] = 1.0  # presence, not UMI
    return P[["x", "y"]].to_numpy(float), B


def empirical_kernel(S, X):
    """P(d) per distance bin from the (upper-triangle) edge set S of a cell graph."""
    d_all = pdist(X)
    pairs, _ = np.histogram(d_all, BINS)
    I, J = sp.triu(S, 1).nonzero()
    de = np.linalg.norm(X[I] - X[J], axis=1)
    edges, _ = np.histogram(de, BINS)
    Pd = np.where(pairs > 0, edges / np.maximum(pairs, 1), 0.0)
    mid = 0.5 * (BINS[1:] + BINS[:-1])
    b = float(np.median(Pd[(mid > FLOOR_D) & (pairs > 1000)]))
    floor_share = b * len(d_all) / max(len(de), 1)
    return Pd, mid, b, min(floor_share, 1.0), de


def run_t(t, X, B, out):
    t0 = time.time()
    n = len(X)
    S = (B @ B.T).tocsr()
    S.setdiag(0); S.eliminate_zeros()
    A = (S >= t).astype(np.uint8)
    A.eliminate_zeros()
    row = dict(t=t, n=n, n_edges=int(A.nnz // 2))
    deg = np.asarray(A.sum(1)).ravel()
    row["k_mean_all"] = float(deg.mean())
    Pd, mid, b, fs, de = empirical_kernel(A, X)
    row.update(floor_rate=b, floor_share=fs, k_true_all=float(deg.mean() * (1 - fs)),
               edge_len_q50=float(np.median(de)) if len(de) else None)
    nc, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab)
    order = np.argsort(-sizes)
    row["n_lcc"] = int(sizes[order[0]])
    row["n_comp_ge50"] = int((sizes >= 50).sum())
    row["cells_in_comp_ge50"] = int(sizes[sizes >= 50].sum())
    np.save(out / f"kernel_t{t}.npy", np.vstack([mid, Pd]))
    comps = []
    node = dict(idx=[], lsnr_hat=[], lsnr_true=[], knn_hit=[], comp=[])
    for ci, c in enumerate(order):
        if sizes[c] < 50:
            break
        idx = np.flatnonzero(lab == c)
        Ac = A[idx][:, idx]
        Xc = X[idx]
        m = len(idx)
        Ad = Ac.toarray()
        D = shortest_path(sp.csr_matrix(Ad, dtype=float), directed=False, unweighted=True)
        crow = dict(comp=ci, size=m, k_mean=float(Ad.sum() / m), diameter=int(D.max()),
                    extent_um=float(np.ptp(Xc, 0).max()))
        recon = {"smacof_ci": M.smacof(D, 2, 0, init="classical")}
        if ci == 0:
            recon["lapeig"] = (M.laplacian_eigenmaps_fast if m > 2500 else M.laplacian_eigenmaps)(Ad, 2)
            # oracle SNR from the empirical kernel on (a subsample of) the LCC
            sub = idx if m <= 2000 else np.sort(np.random.default_rng(0).choice(idx, 2000, replace=False))
            Dsub = squareform(pdist(X[sub]))
            Psub = np.interp(Dsub, mid, Pd)
            row.update({f"lcc_{k}": v for k, v in M.oracle_snr(Psub, 2, N=m).items()})
        sub = np.arange(m) if m <= 3000 else np.sort(np.random.default_rng(0).choice(m, 3000, replace=False))
        kt = M.knn_indices(Xc, 15)
        for name, Y in recon.items():
            crow[f"cpd_{name}"] = M.cpd(Xc[sub], Y[sub])
            ir = M.knn_indices(Y, 15)
            hit = (kt[:, :, None] == ir[:, None, :]).sum((1, 2)) / 15
            crow[f"knn_{name}"] = float(hit.mean())
            if name == "smacof_ci":
                d_e = squareform(pdist(Xc)) if m <= 6000 else None
                At = (Ad > 0) & (d_e < TRUE_D)
                node["idx"] += idx.tolist(); node["knn_hit"] += hit.tolist(); node["comp"] += [ci] * m
                node["lsnr_hat"] += M.local_snr(Ad).tolist()
                node["lsnr_true"] += M.local_snr(Ad, At.astype(np.uint8)).tolist()
        comps.append(crow)
        if ci >= 30:
            break
    row["components"] = comps
    if comps:
        row.update({f"lcc_{k}": v for k, v in comps[0].items() if k.startswith(("cpd", "knn", "k_mean", "diameter"))})
        big = [c for c in comps]
        w = np.array([c["size"] for c in big], float)
        row["knn_smacof_ci_compweighted"] = float(np.average([c["knn_smacof_ci"] for c in big], weights=w))
        row["cpd_smacof_ci_compweighted"] = float(np.average([c["cpd_smacof_ci"] for c in big], weights=w))
    np.savez_compressed(out / f"nodes_t{t}.npz", **{k: np.array(v) for k, v in node.items()})
    row["time_s"] = round(time.time() - t0, 1)
    return row


def _safe(t, X, B, out):
    try:
        return run_t(t, X, B, out)
    except Exception:
        return dict(t=t, error=traceback.format_exc()[-1500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--ts", type=int, nargs="+", default=TS)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X, B = load()
    rows = Parallel(n_jobs=a.jobs)(delayed(_safe)(t, X, B, out) for t in a.ts)
    with open(out / "results.jsonl", "a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
