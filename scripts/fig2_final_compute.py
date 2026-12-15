"""Final Fig 2 compute (SPEC: runs/2026-10-29_fig2_final/SPEC.md).
Hard RGG, disk, N = 500, e5 graphs/seeds; SMACOF from classical MDS on the whole-graph hop matrix
(unreachable = max finite hop + 1); rule: LCC < 50% -> CPD = KNN = 0.
  PYTHONPATH=. nice -n 19 .venv/bin/python scripts/fig2_final_compute.py runs/2026-10-29_fig2_final
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import sys, time, zlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit, logit
from scipy.sparse.csgraph import shortest_path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import promiscuity.methods as M
from e5_rigour import geometry, key

OUT = Path(sys.argv[1])
N, SEEDS, LCC_RULE = 500, range(10), 0.5
E5_D = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98]
GRID = sorted(set(float(f"{x:.4g}") for x in expit(np.linspace(logit(0.003), logit(0.99), 60))) | set(E5_D))
EX_D = [0.005, 0.03, 0.7, 0.95, 0.98]


def reconstruct(X, Dist, d, seed):
    A, eps = M.hard_graph(Dist, d)
    H = shortest_path(A.astype(float), directed=False, unweighted=True)
    fin = np.isfinite(H)
    Hp = H.copy(); Hp[~fin] = H[fin].max() + 1
    Y = M.smacof(Hp, 2, seed, init="classical")
    return A, eps, H, Y


def score(X, Dist, A, eps, H, Y, d, seed):
    warnings.filterwarnings("ignore")
    n = len(X)
    iu = np.triu_indices(n, 1)
    h = H[iu]
    keep = M.largest_cc(A)
    lcc = len(keep) / n
    sat = A.sum(1) == n - 1
    cpd_w, knn_w = M.cpd(X, Y), M.knn_overlap(X, Y, 15)
    r = dict(d_true=d, seed=seed, eps=float(eps), n_lcc=len(keep), lcc_frac=lcc, mean_degree=float(A.sum() / n),
             diameter=int(h[np.isfinite(h)].max()), frac_hop1=float((h == 1).mean()), frac_hop_le2=float((h <= 2).mean()),
             frac_unreach=float((~np.isfinite(h)).mean()),
             r2_hop_true=float(np.corrcoef(h, Dist[iu])[0, 1] ** 2) if lcc == 1 and h.std() > 0 else np.nan,
             sat_share=float(sat.mean()), cpd_raw=cpd_w, knn_raw=knn_w,
             cpd_sat=float(M.cpd(X[sat], Y[sat])) if sat.sum() >= 20 else np.nan,
             cpd_nonsat=float(M.cpd(X[~sat], Y[~sat])) if (~sat).sum() >= 20 else np.nan)
    if lcc < LCC_RULE:
        r.update(cpd=0.0, knn=0.0, rule="lcc<50%: 0")
    else:
        r.update(cpd=cpd_w, knn=knn_w, rule="connected" if lcc == 1 else "whole graph")
    hist = {f"h{k}": float((h == k).mean()) for k in range(1, 21)}
    hist["hgt20"] = float(((h > 20) & np.isfinite(h)).mean()); hist["hinf"] = r["frac_unreach"]
    return r, hist, sat


def one(d, seed):
    t = dict(panel="sweep", geom="disk", n=N, kernel="hard", d_true=d, d_false=0.0, seed=seed)
    rng = np.random.default_rng(zlib.crc32(key(t).encode()))
    X, Dist, _ = geometry("disk", N, rng)
    A, eps, H, Y = reconstruct(X, Dist, d, seed)
    r, hist, _ = score(X, Dist, A, eps, H, Y, d, seed)
    r["key"] = key(t)
    return r, dict(d_true=d, seed=seed, **hist)


def example(d, X, Dist):
    A, eps, H, Y = reconstruct(X, Dist, d, 0)
    r, hist, sat = score(X, Dist, A, eps, H, Y, d, 0)
    iu = np.triu_indices(N, 1)
    return d, dict(A=np.packbits(A[iu]), Y=Y, sat=sat, hops=np.where(np.isfinite(H[iu]), H[iu], -1).astype(np.int16)), r


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = Parallel(n_jobs=8)(delayed(one)(d, s) for d in GRID for s in SEEDS)
    R = pd.DataFrame([a for a, _ in res]); Hd = pd.DataFrame([b for _, b in res])
    R.to_csv(OUT / "results.csv", index=False)
    Hd.groupby("d_true").mean().drop(columns="seed").to_csv(OUT / "hopdist.csv")
    t1 = time.time()
    rng = np.random.default_rng(zlib.crc32(b"fig2_final|disk|500|examples"))
    X, Dist, _ = geometry("disk", N, rng)
    ex = Parallel(n_jobs=len(EX_D))(delayed(example)(d, X, Dist) for d in EX_D)
    z = dict(X=X, densities=np.array(EX_D))
    for d, arrs, r in ex:
        for k, v in arrs.items():
            z[f"{k}_{d:g}"] = v
    np.savez_compressed(OUT / "examples.npz", **z)
    pd.DataFrame([r for _, _, r in ex]).to_csv(OUT / "examples.csv", index=False)
    # reproduction check against e5
    E = pd.read_json(ROOT / "runs/2026-10-13_e5_rigour/results.jsonl", lines=True)
    E = E[(E.panel == "sweep") & (E.geom == "disk") & (E.n == N) & (E.kernel == "hard") & (E.d_false == 0) & (E.n_lcc == N)]
    m = R.merge(E[["key", "cpd_smacof_ci", "knn_smacof_ci"]], on="key")
    dc, dk = (m.cpd_raw - m.cpd_smacof_ci).abs().max(), (m.knn_raw - m.knn_smacof_ci).abs().max()
    msg = (f"{len(GRID)} densities x {len(SEEDS)} seeds = {len(R)} graphs; sweep {t1 - t0:.0f} s, examples {time.time() - t1:.0f} s\n"
           f"e5 check: {len(m)} connected e5 graphs matched; max |CPD diff| {dc:.2e}, max |KNN diff| {dk:.2e}\n")
    (OUT / "check_e5.txt").write_text(msg)
    print(msg)
