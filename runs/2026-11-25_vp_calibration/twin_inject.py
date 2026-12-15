"""Step 2 (SPEC_vp.md): simulated twins of the injection experiment. Twin12 / twin25 graphs on the mouse positions
(scripts/benchmark_build.simulate_labelled, same keys and RNG as the P0 benchmark), base configs from twin_configs.json
(picked by inputs only), plus the two injections of runs/2026-10-19_confirm at m in {10, ..., 600}. Per graph: whole CPD
(SMACOF-ci on LCC hops, 3,000-cell CPD subsample, x [LCC >= 50%], as the mouse), VP, VP_ref.
m = 0 must reproduce the benchmark's stored CPD, k and LCC (twin_check.txt).

Run: nice -n 19 .venv/bin/python runs/2026-11-25_vp_calibration/twin_inject.py --jobs 48
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
import argparse, json, sys, time, zlib
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse.csgraph import shortest_path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(HERE)]
import benchmark_build as BB  # noqa: E402
import mouse_twin as T  # noqa: E402
import promiscuity.methods as M  # noqa: E402
from promiscuity.bipartite import smacof_ci_fast  # noqa: E402
import vp_lib as V  # noqa: E402

MS = [0, 10, 30, 60, 100, 150, 200, 250, 300, 400, 600]
_REAL = {}


def real():
    if not _REAL:
        X, B, deg, _, bw = T.real_stats()
        _REAL.update(X=X, deg=deg, nb=B.shape[1], bw=bw)
    return _REAL


def twin_graph(c):
    R = real()
    key = f"grid|{c['f']}|{c['mult']}|{c['sigma']}|{c['seed']}"
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    B, _ = BB.simulate_labelled(R["X"], R["deg"], R["nb"], c["sigma"], c["f"], rng, c["mult"], bead_w=R["bw"])
    S = BB._proj(B)
    A = (S >= c["t"]).astype(np.uint8); A.eliminate_zeros()
    return A.tocsr(), key + f"|{c['t']}"


def one(c, scheme, m):
    t0 = time.time()
    X = real()["X"]
    A, key = twin_graph(c)
    E = V.inject(A, X, scheme, m)
    idx = V.lcc(E)
    n = len(X); k = E.nnz / n
    row = dict(key=key, family=f"twin{int(c['sigma'])}_inj", sigma=c["sigma"], f=c["f"], mult=c["mult"], t=c["t"],
               scheme=scheme, m=m, k=float(k), lcc_frac=len(idx) / n)
    cpd = vp = np.nan
    if len(idx) >= 50:
        D = shortest_path(E[idx][:, idx].astype(float), directed=False, unweighted=True)
        from scipy.spatial.distance import pdist, squareform
        vp = M.viewpoint_r2(D, squareform(pdist(X[idx])))
        Y = smacof_ci_fast(D, 2)[0]
        sub = np.arange(len(idx)) if len(idx) <= 3000 else np.sort(np.random.default_rng(0).choice(len(idx), 3000, replace=False))
        cpd = float(M.cpd(X[idx][sub], Y[sub]))
        row["diam"] = int(D.max())
        del D
    row.update(cpd_lcc=cpd, y=float((row["lcc_frac"] >= 0.5) * (cpd if np.isfinite(cpd) else 0.0)), vp=float(vp),
               vp_ref=V.vp_ref(X, k), time_s=round(time.time() - t0, 1))
    print(row, flush=True)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=48)
    a = ap.parse_args()
    cfgs = json.load(open(HERE / "twin_configs.json"))
    tasks = [(c, "none", 0) for c in cfgs] + [(c, s, m) for c in cfgs for s in ("legacy", "knn") for m in MS[1:]]
    tasks.sort(key=lambda x: (x[0]["t"] != 1, -x[2]))  # dense (t = 1) and large m first
    rows = Parallel(n_jobs=a.jobs)(delayed(one)(*x) for x in tasks)
    with open(HERE / "twin_inject.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    b = pd.read_csv(ROOT / "runs/2026-11-25_fig7_inject_prediction/bench/graphs.csv").set_index("key")
    d = pd.DataFrame(rows)
    z = d[d.m == 0].set_index("key")
    chk = pd.DataFrame(dict(y_new=z.y, y_bench=b.loc[z.index, "y"], k_new=z.k, k_bench=b.loc[z.index, "k"],
                            lcc_new=z.lcc_frac, lcc_bench=b.loc[z.index, "lcc_frac"]))
    msg = (f"m = 0 twins vs P0 benchmark ({len(chk)} graphs): max |dy| = {(chk.y_new - chk.y_bench).abs().max():.2e}, "
           f"max |dk| = {(chk.k_new - chk.k_bench).abs().max():.2e}, max |dlcc| = {(chk.lcc_new - chk.lcc_bench).abs().max():.2e}\n")
    (HERE / "twin_check.txt").write_text(msg + chk.round(5).to_string() + "\n")
    print(msg)
