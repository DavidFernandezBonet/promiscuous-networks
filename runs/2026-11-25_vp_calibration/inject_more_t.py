"""Extra thresholds for Fig 7-L panel F (25 Nov, David: more t to fill the panel). The injected mouse (shortest-pairs
injection = R3b legacy scheme, runs/2026-10-19_confirm) at t = 2, 4, 6, m in {0, ..., 600}: whole CPD (SMACOF-ci,
3,000-cell CPD subsample, x [LCC >= 50%]) and the viewpoint score, then the prediction of the viewpoint score calibrated
on the simulated injection twins (C_twin of SPEC_vp.md, unchanged; the twins were built for t = 1, 3, 5).
Not part of the pre-registered test (SPEC_vp.md); a figure extension. m = 0 must reproduce the census CPD.

Run: nice -n 19 .venv/bin/python runs/2026-11-25_vp_calibration/inject_more_t.py --jobs 33
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import pdist, squareform

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "runs/2026-11-25_fig7_inject_prediction"), str(HERE)]
import inject_lib as L  # noqa: E402  (chdirs to the repo root)

TS = (2, 4, 6)


def one(t, m):
    t0 = time.time()
    X, _ = L.data()
    E, _ = L.build("legacy", t, m)
    idx = L.lcc(E)
    r = dict(kind="legacy", t=t, m=m, k=E.nnz / len(X), lcc_frac=len(idx) / len(X), cpd_lcc=np.nan, vp=np.nan)
    if len(idx) >= 50:
        D = L.hops(E, idx)
        r["vp"] = float(L.M.viewpoint_r2(D, squareform(pdist(X[idx]))))
        Y = L.smacof_ci_fast(D, 2)[0]
        r["cpd_lcc"] = L.cpd_sub(X[idx], Y)
    r["cpd_whole"] = float((r["lcc_frac"] >= 0.5) * (r["cpd_lcc"] if np.isfinite(r["cpd_lcc"]) else 0.0))
    r["time_s"] = round(time.time() - t0, 1)
    print(r, flush=True)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=33)
    a = ap.parse_args()
    rows = Parallel(n_jobs=a.jobs)(delayed(one)(t, m) for t in TS for m in sorted(L.MS, reverse=True))
    d = pd.DataFrame(rows)
    import score_vp as S
    tw = pd.read_json(HERE / "twin_inject.jsonl", lines=True)
    d["p_vp_C_twin"] = S.predict(S.fit(tw, "vp", S.TWI), d, "vp")
    d = d.sort_values(["t", "m"])
    d.to_csv(HERE / "inject_more_t.csv", index=False)
    cen = {r["t"]: r for r in map(json.loads, open(L.ROOT / "runs/2026-10-15_mouse/census/results.jsonl"))}
    z = d[d.m == 0].set_index("t")
    msg = "; ".join(f"t={t}: CPD {z.loc[t, 'cpd_whole']:.4f} vs census "
                    f"{(cen[t]['n_lcc'] / cen[t]['n'] >= .5) * (cen[t].get('lcc_cpd_smacof_ci') or 0):.4f}" for t in TS)
    (HERE / "inject_more_t_check.txt").write_text("m = 0 vs census: " + msg + "\n")
    print(msg)
    print(d[["t", "m", "lcc_frac", "cpd_whole", "vp", "p_vp_C_twin"]].round(3).to_string())
