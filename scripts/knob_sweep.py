"""Knob sweep on the generic diffusion-proximity model (runplan_2026-10-14_knobs, K1/K2).
Usage: python scripts/knob_sweep.py --out runs/2026-10-14_knobs_pilot --grid pilot --jobs 100
Resumable: finished keys in results.jsonl are skipped."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse, json, time, traceback, warnings, zlib
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed

import promiscuity.methods as M
import promiscuity.limits as L
import promiscuity.knobs as K
import promiscuity.guideline as G

GRIDS = {
    "pilot": dict(n=[500], ell=[0.03, 0.05, 0.08, 0.12, 0.2, 0.35, 0.6, 1.0], Q=[20, 60, 200, 600],
                  Phi=[0, 2, 10, 40], seeds=[0, 1]),
    # K2 held-out sweep (runs/2026-10-14_knobs_sweep/SPEC.md): off-pilot ell, Q, Phi, new seeds, N = 1000 too.
    # 'fixed' floor model = the grid itself; 'growing' floor model adds Phi = Phi0 (ell / 0.12)^2 for Phi0 in Phi0_growing
    "sweep": dict(n=[500, 1000], ell=[0.04, 0.1, 0.15, 0.25, 0.45, 0.8], Q=[40, 120, 400], Phi=[0, 1, 5, 20],
                  Phi0_growing=[1, 5, 20], seeds=[10, 11, 12, 13, 14]),
    # overnight 2026-10-15: k1 scope test at N = 2000 (same knob values as "sweep", new seeds)
    "sweep_n2000": dict(n=[2000], ell=[0.04, 0.1, 0.15, 0.25, 0.45, 0.8], Q=[40, 120, 400], Phi=[0, 1, 5, 20],
                        Phi0_growing=[1, 5, 20], seeds=[20, 21, 22, 23, 24]),
    # overnight 2026-10-15: fine grid behind the design chart (K5, Fig 6), fixed floor
    "chart": dict(n=[1000], ell=[0.03, 0.04, 0.055, 0.075, 0.1, 0.13, 0.17, 0.22, 0.3, 0.4, 0.55, 0.8],
                  Q=[40, 120, 400], Phi=[0, 0.5, 1, 2, 5, 10, 20, 40], seeds=[30, 31, 32]),
}


def tasks(grid):
    g = GRIDS[grid]
    out = [dict(n=n, ell=e, Q=q, Phi=p, seed=s) for n in g["n"] for e in g["ell"] for q in g["Q"]
           for p in g["Phi"] for s in g["seeds"]]
    for p0 in g.get("Phi0_growing", []):
        out += [dict(n=n, ell=e, Q=q, Phi=round(K.floor_phi(e, p0, "growing"), 6), seed=s, Phi0=p0, floor_model="growing")
                for n in g["n"] for e in g["ell"] for q in g["Q"] for s in g["seeds"]]
    return out


def key(t):
    return f"n{t['n']}_ell{t['ell']}_Q{t['Q']}_Phi{t['Phi']}_s{t['seed']}"


def run_task(t):
    warnings.filterwarnings("ignore")
    t0 = time.time()
    n = t["n"]
    rng = np.random.default_rng(zlib.crc32(key(t).encode()))
    X, Dist, dim = M.sample_geometry("square", n, rng)
    row = dict(t, key=key(t))
    mo = K.moments(t["ell"], t["Q"], t["Phi"], n)
    row.update({f"th_{a}": b for a, b in mo.items()})
    A, phi_real, el, floor_mask = K.sample_graph(Dist, t["ell"], t["Q"], t["Phi"], n, rng, return_mask=True)
    del Dist
    # diameters with and without floor edges, same estimator as the predictor benchmark (scripts/benchmark_build.py)
    import scipy.sparse as sp
    from benchmark_build import graph_features
    gf = graph_features(sp.csr_matrix(A), sp.csr_matrix(floor_mask) if t["Phi"] > 0 else None, seed=t["seed"])
    row.update(est_diam=gf["diam"], est_diam0=gf["diam0"], lcc0_frac=gf["lcc0_frac"], clust=gf["clust"])
    I, J = np.nonzero(np.triu(A, 1))
    row.update(k_real=float(A.sum() / n), phi_real=phi_real,
               g_real=float(min((2 * np.cos(np.pi * X[I, a]) * np.cos(np.pi * X[J, a])).mean() for a in range(dim)))
               if len(I) else None)
    keep = M.largest_cc(A)
    A, X = A[np.ix_(keep, keep)], X[keep]
    m = len(A)
    row.update(n_lcc=int(m), lcc_frac=m / n)
    if m < 50:
        row["skipped"] = "lcc<50"
        return row
    recon, D, w, tm, extra = L.reconstruct(A, dim, t["seed"], skip=("smacof", "lapeig", "ase_isomap", "ase_c"))
    row.update(extra)
    iu = np.triu_indices(m, 1)
    row.update(diameter=int(D[iu].max()), mean_hop=float(D[iu].mean()), mean_degree_lcc=float(A.sum() / m))
    L.score(recon, X, row, seed=t["seed"])
    c = row.get("cpd_smacof_ci")
    row["cpd_whole"] = None if c is None else float(c * (row["lcc_frac"] >= 0.5))
    cp, info = G.predict_knob(t["ell"], t["Q"], t["Phi"], n)
    row.update(pred_c2dm1=cp, pred_D0=info["D0"], pred_D=info["D"])
    row["time_s"] = round(time.time() - t0, 2)
    return row


def _safe(t):
    try:
        return run_task(t)
    except Exception as e:
        return dict(t, key=key(t), error=repr(e)[:300], tb=traceback.format_exc()[-600:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", default="pilot")
    ap.add_argument("--jobs", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(grid=GRIDS[a.grid], name=a.grid), indent=1))
    res = out / "results.jsonl"
    done = set()
    if res.exists():
        for line in res.read_text().splitlines():
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    todo = [t for t in tasks(a.grid) if key(t) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} to do, {len(done)} done", flush=True)
    t0 = time.time()
    with open(res, "a") as f, open(out / "log.txt", "a") as lg:
        for i, r in enumerate(Parallel(n_jobs=a.jobs, return_as="generator_unordered")(delayed(_safe)(t) for t in todo)):
            f.write(json.dumps(r) + "\n"); f.flush()
            if "error" in r:
                lg.write(f"ERR {r['key']} {r['error']}\n"); lg.flush()
            if i % 20 == 0:
                print(i, round(time.time() - t0), flush=True)
    print("DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
