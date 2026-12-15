"""Alternatives to SC2 for Fig 4 (David, 25 Nov: "can we find another solution?" to the top-5 SC2 problems).

Same 3,910 graphs as scripts/fig4_sc5_compute.py (exact rebuild of e5 phase/disk/500/hard). Stores the top 100
eigenvalues of B = -1/2 J (D o D) J, the sum of positive and of |negative| eigenvalues, so any spectral score can
be evaluated offline. Output: runs/2026-11-25_sc_alternatives/eigs.csv.gz
  nice -n 19 .venv/bin/python scripts/fig4_sc_alternatives.py [--workers 24]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse, json, sys, warnings, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse.csgraph import shortest_path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import e5_rigour as E   # noqa: E402
from promiscuity import methods as M   # noqa: E402
OUT = ROOT / "runs/2026-11-25_sc_alternatives/eigs.csv.gz"


def one(t):
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(zlib.crc32(E.key(t).encode()))
    X, Dist, k = E.geometry(t["geom"], t["n"], rng)
    K, _ = M.hard_graph(Dist, t["d_true"])
    A, _ = M.add_uniform_false(K, t["d_false"], rng)
    keep = M.largest_cc(A); A = A[np.ix_(keep, keep)]
    D = shortest_path(A.astype(float), directed=False, unweighted=True)
    D2 = D ** 2
    B = -0.5 * (D2 - D2.mean(0) - D2.mean(1)[:, None] + D2.mean())
    w = np.linalg.eigvalsh(B)[::-1]
    top = np.zeros(100); top[:min(100, len(w))] = w[:100]
    return dict(key=E.key(t), n_lcc=len(keep), pos_sum=float(w[w > 0].sum()), neg_sum=float(-w[w < 0].sum()),
                **{f"e{i+1}": float(top[i]) for i in range(100)})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=24); a = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / "runs/2026-10-13_e5_rigour/results.jsonl")]
    fam = [r for r in rows if r.get("panel") == "phase" and r.get("geom") == "disk" and r.get("n") == 500
           and r.get("kernel") == "hard" and "sc2" in r]
    tasks = [{k: r[k] for k in ("panel", "geom", "n", "kernel", "d_true", "d_false", "seed")} for r in fam]
    with Pool(a.workers) as p:
        res = p.map(one, tasks, chunksize=8)
    df = pd.DataFrame(res).merge(pd.DataFrame([{"key": r["key"], "sc2_stored": r["sc2"], "cpd": r.get("cpd_smacof_ci"),
                                                "d_true": r["d_true"], "d_false": r["d_false"]} for r in fam]), on="key")
    err = (df[["e1", "e2"]].sum(1) / df.pos_sum - df.sc2_stored).abs()
    OUT.parent.mkdir(parents=True, exist_ok=True); df.to_csv(OUT, index=False)
    print(f"{len(df)} graphs; rebuild check max |dSC2| {err.max():.2e}")


if __name__ == "__main__":
    main()
