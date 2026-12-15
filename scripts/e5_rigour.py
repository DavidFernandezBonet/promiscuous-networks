"""E5: rigour pass on the paper's existing figures (Fig 2, Fig 5, Supplementary S1-S4).

Re-runs each figure's setting with 10 seeds (error bars), N spot checks at 2k and 4k, one SC2
definition (all positive eigenvalues of B = -1/2 J (D o D) J, Methods eq. sc2), and every method:
SMACOF with random init (the paper's setting) and with CMDS init, classical MDS, Laplacian
eigenmaps, ASE+Isomap, centred ASE (only where hop diameter > 2; at diameter 2 it equals CMDS),
and STRND (Fig 5 and S2 panels, on a subset of seeds, see want_strnd: ~75 s per graph at N = 500).
S3 at N = 2000 uses 5 seeds.
Every row also carries the step-0 predictor diagnostics: graph_diagnostics, local_snr (known truth
and graph-only) and oracle_snr (known E[A | X]).

Panels (task field `panel`):
  sweep  Fig 2 + S1 + S4: clean hard RGG over D_true, geometries square / disk / sphere / torus.
         square at N = 100, 500, 1000, 1500, 2000, 4000 (S1 sizes + spot checks); disk, sphere,
         torus at N = 500 and 2000 (S4 + spot check); sphere also at 4000. N = 4000: 12 densities,
         5 seeds (cost ~N^2.6).
  fig5c  Fig 5c,d curves: disk, D_true sweep at the paper's FE = 0 / 100 / 50000 false edges at
         N = 500, i.e. D_false = 0 / 0.0008 / 0.40 (same D_false at N = 2000).
  phase  Fig 5e,f phase diagrams: disk, paper grid D_true 0.035..0.805, D_false 0..0.98 (step
         0.035, D_true + D_false <= 0.99) at N = 500; coarse spot grid (step 0.1) at N = 2000.
  s2     S2: hard vs Gaussian soft RGG (beta = 1, ell solved for D_true) on the disk, N = 1000
         (+ 2000), 8 densities x D_false / D_true in {0, 0.1, 0.5}. vp_r2 = viewpoint score (S2d).
  s3     S3: shortest-path perturbation by false edges, disk N = 500 (+ 2000): relative Frobenius
         norm |D_clean - D_noisy|_F / |D_clean|_F, fraction of entries changed, mean |change| per
         changed entry (on LCC nodes whose clean distances are finite).
Geometry "disk" = uniform in the disk of radius 1/2 (the paper's "circle"; library shape "circle").
Spec: runs/2026-10-13_e5_rigour/SPEC.md. Resumable: finished keys in results.jsonl are skipped.

Run: PYTHONPATH=. .venv/bin/python scripts/e5_rigour.py --out runs/2026-10-13_e5_rigour --jobs 25
Pilot: ... --out runs/2026-10-13_e5_rigour/pilot --seeds 1 --pilot --jobs 12
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse, json, resource, time, traceback, warnings, zlib
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import pdist, squareform

import promiscuity.methods as M

REPO = Path(__file__).resolve().parents[1]
D_SWEEP = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6,
           0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98]
FE_500 = {0: 0.0, 100: 100 / 124750, 50000: 50000 / 124750}  # Fig 5c legend counts at N = 500
S2_DT = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
S2_RATIO = [0.0, 0.1, 0.5]
S3_DT = [0.01, 0.02, 0.04, 0.06, 0.1, 0.2, 0.3, 0.5, 0.7]
S3_RATIO = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 4.0]
STRND_MAX_N = 2000
D_SWEEP_4K = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]


def want_strnd(t):
    """STRND costs ~75 s per graph at N = 500 (much more than the rest of the task), so it runs on
    a subset of seeds: phase N = 500 seeds 0-2; other panels N <= 1000 seeds 0-4; N = 2000 seeds
    0-1 (fig5c, phase only)."""
    if t["panel"] not in ("fig5c", "phase", "s2") or t["n"] > STRND_MAX_N:
        return False
    if t["panel"] == "phase" and t["n"] <= 500:
        return t["seed"] < 3
    if t["n"] <= 1000:
        return t["seed"] < 5
    return t["panel"] in ("fig5c", "phase") and t["seed"] < 2


def r3(x):
    return float(round(x, 5))


def build_tasks(seeds, pilot=False):
    T = []

    def add(panel, geom, n, dt, df, kernel="hard", ns=None):
        if dt + df > 0.99:
            return
        for s in range(min(seeds, ns or seeds)):
            T.append(dict(panel=panel, geom=geom, n=n, kernel=kernel, d_true=r3(dt), d_false=r3(df), seed=s))

    if pilot:  # a few cells of every panel at small N, plus one N = 2000 cell for timing
        for dt in [0.02, 0.3, 0.9]:
            add("sweep", "square", 500, dt, 0.0)
        add("sweep", "sphere", 2000, 0.1, 0.0)
        add("fig5c", "disk", 500, 0.1, FE_500[50000])
        add("phase", "disk", 500, 0.35, 0.35)
        add("s2", "disk", 1000, 0.1, 0.01, kernel="gauss")
        add("s3", "disk", 500, 0.04, 0.004)
        return T
    sweep_n = {"square": [100, 500, 1000, 1500, 2000, 4000], "disk": [500, 2000],
               "sphere": [500, 2000, 4000], "torus": [500, 2000]}
    for g, ns in sweep_n.items():
        for n in ns:
            for dt in (D_SWEEP_4K if n == 4000 else D_SWEEP):
                add("sweep", g, n, dt, 0.0, ns=5 if n == 4000 else None)
    for n in [500, 2000]:
        for df in FE_500.values():
            for dt in D_SWEEP:
                add("fig5c", "disk", n, dt, df)
    g035 = np.round(np.arange(1, 24) * 0.035, 3)            # 0.035 .. 0.805
    f035 = np.round(np.arange(0, 29) * 0.035, 3)            # 0 .. 0.98
    for dt in g035:
        for df in f035:
            add("phase", "disk", 500, dt, df)
    for dt in np.round(np.arange(1, 9) * 0.1, 2):
        for df in np.round(np.arange(0, 10) * 0.1, 2):
            add("phase", "disk", 2000, dt, df)
    for n in [1000, 2000]:
        for kern in ["hard", "gauss"]:
            for dt in S2_DT:
                for r in S2_RATIO:
                    add("s2", "disk", n, dt, r * dt, kernel=kern)
    for n in [500, 2000]:
        for dt in S3_DT:
            for r in S3_RATIO:
                add("s3", "disk", n, dt, r * dt, ns=5 if n == 2000 else None)
    # de-duplicate identical graphs requested by two panels (keys include the panel, so keep all)
    return T


def key(t):
    return f"{t['panel']}|{t['geom']}|{t['n']}|{t['kernel']}|{t['d_true']}|{t['d_false']}|{t['seed']}"


def cost(t):
    n = t["n"]
    return (n / 1000) ** 2.6 + 0.3 * want_strnd(t) * n / 500


def geometry(geom, n, rng):
    if geom == "disk":
        r = 0.5 * np.sqrt(rng.random(n))
        a = 2 * np.pi * rng.random(n)
        X = np.column_stack([r * np.cos(a), r * np.sin(a)])
        return X, squareform(pdist(X)), 2
    return M.sample_geometry(geom, n, rng)


def gauss_graph(Dist, dens, rng):
    """Gaussian soft RGG p = exp(-(d/ell)^2), beta = 1, ell bisected so the mean p is dens."""
    n = len(Dist)
    iu = np.triu_indices(n, 1)
    d = Dist[iu]
    lo, hi = 1e-6, 1e3
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if np.exp(-(d / mid) ** 2).mean() < dens else (lo, mid)
    ell = np.sqrt(lo * hi)
    p = np.exp(-(d / ell) ** 2)
    A = squareform((rng.random(len(d)) < p).astype(np.uint8))
    return A, squareform(p), ell


def run_task(t, out=None):
    warnings.filterwarnings("ignore")
    t0 = time.time()
    rng = np.random.default_rng(zlib.crc32(key(t).encode()))
    X, Dist, k = geometry(t["geom"], t["n"], rng)
    n0 = len(X)
    row = dict(t, key=key(t))
    if t["kernel"] == "hard":
        K, eps = M.hard_graph(Dist, t["d_true"])
        Ptrue = K.astype(float)
        row["eps"] = float(eps)
    else:
        K, Ptrue, ell = gauss_graph(Dist, t["d_true"], rng)
        row["ell"] = float(ell)
    A, m_false = M.add_uniform_false(K, t["d_false"], rng)
    row["n_false"] = int(m_false)
    keep = M.largest_cc(A)
    A, K, X, Dist, Ptrue = (A[np.ix_(keep, keep)], K[np.ix_(keep, keep)], X[keep],
                            Dist[np.ix_(keep, keep)], Ptrue[np.ix_(keep, keep)])
    n = len(A)
    row["n_lcc"] = int(n)
    if n < 20:
        row["skipped"] = "lcc<20"
        return row
    D = shortest_path(A.astype(float), directed=False, unweighted=True)
    iu = np.triu_indices(n, 1)
    hops = D[iu]
    row.update(density=float(A[iu].mean()), mean_degree=float(A.sum() / n), diameter=int(hops.max()),
               mean_hop=float(hops.mean()), frac_hop_le2=float((hops <= 2).mean()),
               r2_hop_true=float(np.corrcoef(hops, Dist[iu])[0, 1] ** 2) if hops.std() > 0 else 0.0)
    if t["panel"] == "s3":
        Dc = shortest_path(K.astype(float), directed=False, unweighted=True)
        ok = np.isfinite(Dc[iu])
        a, b = Dc[iu][ok], hops[ok]
        ch = a != b
        row.update(sp_frob_rel=float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12)),
                   sp_frac_changed=float(ch.mean()),
                   sp_mean_abs_change=float(np.abs(a - b)[ch].mean()) if ch.any() else 0.0,
                   sp_frac_pairs_finite=float(ok.mean()))
        del Dc
    # predictor diagnostics (step 0)
    Ycl, w = M.cmds(D, k)
    gd = M.graph_diagnostics(A, k, D=D, w=w, seed=t["seed"])
    row.update(gd)
    row["sc2"] = gd["gd_sc2"]  # the one SC2 definition: all positive eigenvalues of B
    row.update(M.snr_summary(M.local_snr(A, K), "lsnr_true"))
    row.update(M.snr_summary(M.local_snr(A), "lsnr_hat"))
    q = t["d_false"] / (1 - t["d_true"]) if t["d_true"] < 1 else 0.0
    P = (1 - q) * Ptrue + q
    if n > 3000:
        sub = rng.choice(n, 2000, replace=False)
        row.update(M.oracle_snr(P[np.ix_(sub, sub)], k, N=n))
    else:
        row.update(M.oracle_snr(P, k))
    del P, Ptrue
    row["vp_r2"] = M.viewpoint_r2(D, Dist)
    # methods
    recon, tm = {"cmds": Ycl}, {}
    meths = [("smacof", lambda: M.smacof(D, k, t["seed"])),
             ("smacof_ci", lambda: M.smacof(D, k, t["seed"], init="classical")),
             ("lapeig", lambda: M.laplacian_eigenmaps(A, k)),
             ("ase_isomap", lambda: M.ase_isomap(A, k))]
    if row["diameter"] > 2:
        meths.append(("ase_c", lambda: M.centred_ase(A, k)))
    if want_strnd(t):
        def _strnd():
            import scipy.sparse as sp
            from spatial_graph_algorithms.reconstruct.strnd import run_strnd
            return run_strnd(sp.csr_matrix(A.astype(float)), dim=k, random_state=t["seed"])
        meths.append(("strnd", _strnd))
    for name, f in meths:
        s = time.time()
        try:
            recon[name] = f()
        except Exception as e:
            row[f"err_{name}"] = repr(e)[:200]
        tm[name] = round(time.time() - s, 2)
    knn_true = M.knn_indices(X, 15)
    for name, Y in recon.items():
        if Y is None or not np.all(np.isfinite(Y)):
            continue
        row[f"cpd_{name}"] = M.cpd(X, Y)
        row[f"knn_{name}"] = M.knn_overlap_fast(knn_true, Y, 15)
    row["time_s"] = round(time.time() - t0, 2)
    row["method_time_s"] = tm
    row["maxrss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    return row


def _safe(t):
    # --mem-cap-gb (passed via env to the workers): address-space cap, so a runaway task errors instead of OOM-killing the host
    cap_gb = float(os.environ.get("E5_MEM_CAP_GB", "0"))
    if cap_gb:
        import resource
        cap = int(cap_gb * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    try:
        return run_task(t)
    except Exception:
        return dict(t, key=key(t), error=traceback.format_exc()[-500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=25)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--panels", nargs="*", default=None)
    ap.add_argument("--mem-cap-gb", type=float, default=0)
    ap.add_argument("--max-dt-4k", type=float, default=None,
                    help="drop N = 4000 sweep cells above this d_true (2026-10-14: d = 0.95/0.98 grew to >30 GB/worker)")
    ap.add_argument("--order", default="large_first", choices=["large_first", "small_first"])
    a = ap.parse_args()
    out = Path(a.out)
    if not out.is_absolute():
        out = REPO / out
    out.mkdir(parents=True, exist_ok=True)
    res = out / "results.jsonl"
    done = set()
    if res.exists():
        for line in res.open():
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    tasks = build_tasks(a.seeds, a.pilot)
    if a.panels:
        tasks = [t for t in tasks if t["panel"] in a.panels]
    if a.max_dt_4k is not None:
        tasks = [t for t in tasks if not (t["n"] == 4000 and t["d_true"] > a.max_dt_4k)]
    os.environ["E5_MEM_CAP_GB"] = str(a.mem_cap_gb)
    todo = [t for t in tasks if key(t) not in done]
    json.dump(vars(a) | {"n_tasks": len(tasks)}, open(out / "config.json", "w"), indent=1)
    log = open(out / "log.txt", "a")
    print(f"{time.ctime()} tasks={len(tasks)} todo={len(todo)}", file=log, flush=True)
    if a.order == "small_first":  # every panel's N <= 1000 cells first (partial results cover all panels)
        todo.sort(key=lambda t: (t["n"] > 1000, -cost(t)))
    else:
        todo.sort(key=lambda t: -cost(t))  # largest first so N = 4000 tasks don't straggle
    with res.open("a") as fh:
        for i, row in enumerate(Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
                delayed(_safe)(t) for t in todo)):
            fh.write(json.dumps(row) + "\n"); fh.flush()
            if i % 200 == 0:
                print(f"{time.ctime()} {i+1}/{len(todo)}", file=log, flush=True)
    print(f"{time.ctime()} finished", file=log, flush=True)


if __name__ == "__main__":
    main()
