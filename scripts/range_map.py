"""Range x degree map (runplan_2026-10-14 block A): does accuracy depend only on SNR = sqrt(k) g / 2?

Every graph has edge probability P = c * Q, where Q is a fixed shape with mean 1 over pairs:
  A1/A2 single kernel:  Q = f(d / ell) / mean f           (so beta = c / mean f)
  A3 mixture:           Q = (1 - s) f_gauss(d / 0.05) / mean + s f_exp(d / ell2) / mean   (ell2 = inf: flat floor)
The overall density c is solved so the population detection SNR (T1 §4) hits a target S:
  SNR = N c g / (2 sqrt(N c (1 - c)))  =>  c = 4 S^2 / (N g^2 + 4 S^2),
with g the population signal fraction of Q (Monte Carlo over 4e5 random pairs, theory note §3): the edge-weighted
mean of 2 cos(pi x_i) cos(pi x_j) on the square/cube (centred half-wave mode along x) and of cos(angle) = 1 - chord^2/2 on the sphere (exact,
Funk-Hecke). For the mixture g = (1 - s) g_short + s g_long (g_floor = 0). The realised-position eigenvalue is not
used to set c: at short range and small N it is inflated by sampling noise (pilot: g up to 7.7). The realised
or_snr is still recorded. If c * max Q > 1 the target is infeasible (beta would exceed 1); only the first
infeasible target per cell runs, at beta = 1, and higher targets are skipped. c is capped at 0.5.
Per graph: the method set of promiscuity.limits.reconstruct (random-init SMACOF only at N = 500), CPD and KNN(15),
graph-only diagnostics and the oracle ratios. Resumable: finished keys are skipped.

Run (two pools so the big graphs' memory is bounded):
  PYTHONPATH=. .venv/bin/python scripts/range_map.py --out runs/2026-10-14_range_map --sizes big --jobs 40
  PYTHONPATH=. .venv/bin/python scripts/range_map.py --out runs/2026-10-14_range_map --sizes small --jobs 64
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse, json, time, traceback, warnings, zlib
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.linalg import eigh
from scipy.spatial.distance import squareform

import promiscuity.methods as M
import promiscuity.limits as L

KERNS = ["gauss", "exp", "power2"]
ELLS = [0.06, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 4.0]  # 0.03 cannot connect at N <= 1000 (k_max ~ 1-3)
SNRS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0]
ELLS_N = [0.06, 0.3, 1.0, 2.0]
SNRS_N = [0.75, 1.0, 1.5, 2.0, 3.0]
ELL2 = [0.2, 0.5, 1.0, 2.0, 5.0, "inf"]
SHARES = [0.1, 0.3, 0.5, 0.7, 0.9]
SNRS_M = [0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
SNRS_B = [1.5, 2.0, 3.0, 4.0, 6.0, 9.0]
SNRS_C = [2.0, 3.0, 4.0, 6.0, 9.0]
SNRS_A4 = [1.5, 2.0, 3.0, 4.0, 6.0, 9.0]
C_CAP = 0.5


def key(t):
    return "|".join(str(t[c]) for c in ("block", "geom", "n", "kernel", "ell", "share", "snr", "seed"))


def tasks():
    out = []
    T = lambda **kw: dict(dict(kernel=None, ell=None, share=None), **kw)
    # A1: main grid, N = 500 (10 seeds) and 1000 (5 seeds), three geometries
    for n, seeds in ((500, 10), (1000, 5)):
        for g in ("square", "sphere", "cube"):
            out += [T(block="A1", geom=g, n=n, kernel=kn, ell=e, snr=S, seed=s)
                    for kn in KERNS for e in ELLS for S in SNRS for s in range(seeds)]
    # A2: N check, square
    # (the pilot showed graphs are cheap: N = 2000 gets the full square grid, N = 4000 the slice)
    out += [T(block="A2", geom="square", n=2000, kernel=kn, ell=e, snr=S, seed=s)
            for kn in KERNS for e in ELLS for S in SNRS for s in range(3)]
    out += [T(block="A2", geom="square", n=4000, kernel=kn, ell=e, snr=S, seed=s)
            for kn in KERNS for e in ELLS_N for S in SNRS_N for s in range(2)]
    # A3: mixture / floor crossover, square
    for n, seeds in ((500, 10), (1000, 5)):
        out += [T(block="A3", geom="square", n=n, kernel="mix", ell=e2, share=sh, snr=S, seed=s)
                for e2 in ELL2 for sh in SHARES for S in SNRS_M for s in range(seeds)]
    for n, seeds in ((2000, 3), (4000, 2)):
        out += [T(block="A3", geom="square", n=n, kernel="mix", ell=e2, share=sh, snr=S, seed=s)
                for e2 in (1.0, 5.0, "inf") for sh in (0.3, 0.7) for S in SNRS_M for s in range(seeds)]
    # A3b (added 14 Oct after A3): floor SNR* needs SNR > 2.8, reachable only at larger N
    for n, seeds in ((1000, 3), (2000, 3), (4000, 2)):
        out += [T(block="A3b", geom="square", n=n, kernel="mix", ell=e2, share=sh, snr=S, seed=s)
                for e2 in (0.5, 1.0, "inf") for sh in (0.1, 0.3, 0.5) for S in SNRS_B for s in range(seeds)]
    # A3c (added 14 Oct, 17h): dense local graphs with a TINY floor (real-tissue-like: k_true 50-180, floor 0.1-0.4%),
    # absent from every earlier block, so the predictor's floor penalty was extrapolated there
    for n, seeds in ((2000, 3), (4000, 2)):
        out += [T(block="A3c", geom="square", n=n, kernel=f"mix{l1}", ell="inf", share=sh, snr=S, seed=s)
                for l1 in (0.05, 0.1, 0.15) for sh in (0.001, 0.003, 0.01, 0.03, 0.1) for S in SNRS_C for s in range(seeds)]
    # --- overnight 2026-10-15 (runplan_2026-10-15_overnight.md) ---
    # A4: long-tail limit map. Short Gaussian l1 plus an exponential tail of range l2 and share s, SNR up to 9 at N = 2000:
    # where does a distance-dependent tail stop being signal and act as floor? (benchmark FINDINGS 2, 5: A3 vs A3b)
    out += [T(block="A4", geom="square", n=2000, kernel=f"mix{l1}", ell=e2, share=sh, snr=S, seed=s)
            for l1 in (0.05, 0.1) for e2 in (0.2, 0.3, 0.5, 0.75, 1.0, 2.0, "inf") for sh in (0.03, 0.1, 0.3)
            for S in SNRS_A4 for s in range(3)]
    # A3cr: robustness of A3c (K6) at N = 1000, adding short range 0.07
    out += [T(block="A3cr", geom="square", n=1000, kernel=f"mix{l1}", ell="inf", share=sh, snr=S, seed=s)
            for l1 in (0.05, 0.07, 0.1, 0.15) for sh in (0.001, 0.003, 0.01, 0.03, 0.1) for S in SNRS_C for s in range(5)]
    # A8k: block-A breakdown at N = 8000 (K6), Gaussian kernel, square
    out += [T(block="A8k", geom="square", n=8000, kernel="gauss", ell=e, snr=S, seed=s)
            for e in (0.06, 0.3, 1.0) for S in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0) for s in range(2)]
    return out


def shape_Q(t, d):
    """Mean-1 edge-probability shape on the pair distances d (condensed)."""
    if t["block"] in ("A1", "A2", "A8k"):
        f = L.f_kernel(t["kernel"], d / t["ell"])
        return f / f.mean(), float(f.mean())
    l1 = 0.05 if t["kernel"] == "mix" else float(t["kernel"][3:])  # A3c: "mix0.1" = short Gaussian of range 0.1
    fs = L.f_kernel("gauss", d / l1)
    fl = np.ones_like(d) if t["ell"] == "inf" else L.f_kernel("exp", d / float(t["ell"]))
    return (1 - t["share"]) * fs / fs.mean() + t["share"] * fl / fl.mean(), None


_G = {}


def g_pop(geom, kernel, ell):
    """Population signal fraction of f(d / ell) (Monte Carlo, cached)."""
    kk = (geom, kernel, ell)
    if kk not in _G:
        r = np.random.default_rng(12345)
        m = 400_000
        if geom == "sphere":
            U = r.normal(size=(2, m, 3)); U /= np.linalg.norm(U, axis=2, keepdims=True)
            d = np.linalg.norm(U[0] - U[1], axis=1); c = 1 - d**2 / 2
        else:
            dim = 2 if geom == "square" else 3
            U = r.random((2, m, dim))
            d = np.linalg.norm(U[0] - U[1], axis=1); c = 2 * np.cos(np.pi * U[0, :, 0]) * np.cos(np.pi * U[1, :, 0])
        if kernel == "floor":
            _G[kk] = 0.0
        else:
            f = L.f_kernel(kernel, d / ell)
            _G[kk] = float((f * c).sum() / f.sum())
    return _G[kk]


def g_task(t):
    if t["block"] in ("A1", "A2", "A8k"):
        return g_pop(t["geom"], t["kernel"], t["ell"])
    gl = 0.0 if t["ell"] == "inf" else g_pop(t["geom"], "exp", float(t["ell"]))
    l1 = 0.05 if t["kernel"] == "mix" else float(t["kernel"][3:])
    return (1 - t["share"]) * g_pop(t["geom"], "gauss", l1) + t["share"] * gl


def mu_d(Qc_full, k):
    """d-th eigenvalue of the centred operator (probability-measure normalisation, neutral diagonal)."""
    n = len(Qc_full)
    Pc = Qc_full - Qc_full.mean(0) - Qc_full.mean(1)[:, None] + Qc_full.mean()
    w = eigh(Pc, eigvals_only=True, subset_by_index=[n - k, n - 1])[::-1] / n
    return float(w[k - 1])


def run_task(t):
    warnings.filterwarnings("ignore")
    t0 = time.time()
    rng = np.random.default_rng(zlib.crc32(key(t).encode()))
    X, Dist, k = M.sample_geometry(t["geom"], t["n"], rng)
    n = t["n"]
    row = dict(t, key=key(t), dim=k)
    iu = np.triu_indices(n, 1)
    d = Dist[iu]
    Q, fmean = shape_Q(t, d)
    g = g_task(t)
    csolve = lambda S: 4 * S**2 / (n * g**2 + 4 * S**2)
    cmax = min(1 / Q.max(), C_CAP)
    S = t["snr"]
    grid = {"A3": SNRS_M, "A3b": SNRS_B, "A3c": SNRS_C, "A3cr": SNRS_C, "A4": SNRS_A4,
            "A8k": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]}.get(t["block"], SNRS_N if t["n"] == 4000 else SNRS)
    lower = [x for x in grid if x < S]
    if lower and csolve(max(lower)) > cmax:  # an earlier target already ran at the maximum density
        return dict(t, key=key(t), skipped="infeasible")
    c = csolve(S)
    flags = []
    if c > cmax:
        c = cmax; flags.append("beta>1" if cmax < C_CAP else "c_cap")
    p = c * Q
    keep = rng.random(len(d)) < p
    A = squareform(keep.astype(np.uint8))
    r_hard = np.quantile(d, min(c, 0.99))
    A_geo = squareform((keep & (d <= r_hard)).astype(np.uint8))
    el = d[keep]
    # edge-cosine g (theory note §3): centred half-wave mode 2 cos(pi x_i) cos(pi x_j), weakest axis
    if t["geom"] in ("square", "cube") and el.size:
        I, J = iu[0][keep], iu[1][keep]
        gcos = min(float((2 * np.cos(np.pi * X[I, a]) * np.cos(np.pi * X[J, a])).mean()) for a in range(k))
    else:
        gcos = None
    row.update(c=float(c), g_pop=g, snr_pred=float(n * c * g / (2 * np.sqrt(n * c * (1 - c)))),
               beta=(float(c / fmean) if fmean else None), flags=",".join(flags), density=float(keep.mean()),
               k_mean=float(keep.mean() * (n - 1)), g_cos=gcos,
               edge_len_q50=float(np.median(el)) if el.size else None)
    P = squareform(p)
    del Dist
    keepn = M.largest_cc(A)
    A, X, P, A_geo = A[np.ix_(keepn, keepn)], X[keepn], P[np.ix_(keepn, keepn)], A_geo[np.ix_(keepn, keepn)]
    m = len(A)
    row.update(n_lcc=int(m), mean_degree=float(A.sum() / m))
    if m < 50:
        row["skipped"] = "lcc<50"
        return row
    skip = () if n <= 500 else ("smacof",)
    recon, D, w, tm, extra = L.reconstruct(A, k, t["seed"], skip=skip)
    row.update(extra)
    if D is not None:
        iu2 = np.triu_indices(m, 1)
        row.update(diameter=int(D[iu2].max()), mean_hop=float(D[iu2].mean()))
    s = time.time()
    pr, _ = L.predictors(A, P, A_geo, k, D=D, w=w, seed=t["seed"])
    row.update(pr)
    tm["predictors"] = round(time.time() - s, 2)
    L.score(recon, X, row, seed=t["seed"])
    row["time_s"] = round(time.time() - t0, 2)
    row["method_time_s"] = tm
    return row


def _safe(t):
    try:
        return run_task(t)
    except Exception:
        return dict(t, key=key(t), error=traceback.format_exc()[-800:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", choices=["small", "big", "all"], default="all", help="small: N <= 1000; big: N >= 2000")
    ap.add_argument("--limit", type=int, default=0, help="pilot: only this many tasks, spread over the grid")
    ap.add_argument("--jobs", type=int, default=30)
    ap.add_argument("--blocks", nargs="+", default=["A1", "A2", "A3"])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = out / f"results_{a.sizes}.jsonl"
    done = set()
    for f in out.glob("results_*.jsonl"):
        for line in f.open():
            try:
                r = json.loads(line)
                if "error" not in r:
                    done.add(r["key"])
            except Exception:
                pass
    ts = [t for t in tasks() if t["block"] in a.blocks]
    ts = [t for t in ts if a.sizes == "all" or (t["n"] <= 1000) == (a.sizes == "small")]
    if a.limit:
        ts = [ts[i] for i in np.linspace(0, len(ts) - 1, a.limit).astype(int)]
    todo = [t for t in ts if key(t) not in done]
    json.dump(vars(a) | {"n_tasks": len(ts)}, open(out / f"config_{a.sizes}.json", "w"), indent=1)
    log = open(out / f"log_{a.sizes}.txt", "a")
    print(f"{time.ctime()} tasks={len(ts)} todo={len(todo)}", file=log, flush=True)
    # largest N and highest SNR (densest) first, so the slow graphs do not straggle at the end
    todo.sort(key=lambda t: (-t["n"], -t["snr"]))
    with res.open("a") as fh:
        for i, row in enumerate(Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
                delayed(_safe)(t) for t in todo)):
            fh.write(json.dumps(row) + "\n"); fh.flush()
            if i % 100 == 0:
                print(f"{time.ctime()} {i+1}/{len(todo)}", file=log, flush=True)
    print(f"{time.ctime()} finished", file=log, flush=True)


if __name__ == "__main__":
    main()
