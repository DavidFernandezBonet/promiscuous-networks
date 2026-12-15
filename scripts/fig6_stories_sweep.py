"""Edge-density sweeps beyond the hard RGG (SPEC: runs/2026-11-10_fig6_stories/SPEC.md).
X-A stressors (disk / inhomogeneous disk / sphere x hard / Gaussian x false-edge ratio 0, 0.1, 0.3),
X-B rules (exponential, power law, Gaussian beta 0.3 / 0.1 on the disk; ratio 0, 0.1),
X-C noise (hub, tail on the disk; hard and Gaussian; ratio 0.1, 0.3).
Output: runs/2026-11-10_fig6_stories/results.csv, examples/*.npz (seed 0 at a few densities)
  nice -n 19 .venv/bin/python scripts/fig6_stories_sweep.py [--smoke]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
import argparse, sys, time, zlib
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import shortest_path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import promiscuity.methods as M  # noqa: E402
import promiscuity.limits as L  # noqa: E402
OUT = ROOT / "runs/2026-11-10_fig6_stories"; (OUT / "examples").mkdir(parents=True, exist_ok=True)
N = 500
DGRID = [0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6,
         0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.96, 0.98]
EX_D = (0.02, 0.1, 0.5, 0.9)


def key(t):
    return "|".join(str(t[c]) for c in ("exp", "geom", "kernel", "beta", "noise", "ratio", "d", "seed"))


def points(geom, rng):
    if geom == "disk":
        r = 0.5 * np.sqrt(rng.random(N)); a = 2 * np.pi * rng.random(N)
        return np.column_stack([r * np.cos(a), r * np.sin(a)]), 2
    if geom == "inhom":
        n_hot = N // 2
        cen = []
        while len(cen) < 3:
            c = rng.uniform(-0.3, 0.3, 2)
            if np.hypot(*c) < 0.3:
                cen.append(c)
        cen = np.array(cen)
        hot = cen[rng.integers(3, size=n_hot)] + rng.normal(0, 0.05, (n_hot, 2))
        r = 0.5 * np.sqrt(rng.random(N - n_hot)); a = 2 * np.pi * rng.random(N - n_hot)
        X = np.vstack([hot, np.column_stack([r * np.cos(a), r * np.sin(a)])])
        rr = np.hypot(X[:, 0], X[:, 1]); X[rr > 0.5] *= (0.5 / rr[rr > 0.5])[:, None]
        return X, 2
    if geom == "sphere":
        X = rng.normal(size=(N, 3)); X /= np.linalg.norm(X, axis=1, keepdims=True)
        return X, 3
    raise ValueError(geom)


def shape(kernel, d, ell):
    if kernel == "gauss":
        return np.exp(-(d / ell) ** 2)
    if kernel == "exp":
        return np.exp(-d / ell)
    if kernel == "power2":
        return (1 + d / ell) ** -2.0
    raise ValueError(kernel)


def solve(kernel, d, beta, dens):
    lo, hi = 1e-6, 1e3
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if beta * shape(kernel, d, mid).mean() < dens else (lo, mid)
    return np.sqrt(lo * hi)


def add_false(keep, d, n_false, noise, rng):
    """Add n_false false edges among non-edges (condensed index)."""
    if n_false <= 0:
        return keep, 0
    free = np.flatnonzero(~keep)
    n_false = min(n_false, len(free))
    if noise == "uniform":
        pick = rng.choice(free, n_false, replace=False)
    elif noise == "tail":
        w = np.exp(-d[free] / 0.3); pick = rng.choice(free, n_false, replace=False, p=w / w.sum())
    elif noise == "hub":
        order = rng.permutation(N); wn = np.empty(N); wn[order] = 1.0 / np.arange(1, N + 1); wn /= wn.sum()
        iu = np.triu_indices(N, 1)
        w = wn[iu[0][free]] * wn[iu[1][free]]
        pick = rng.choice(free, n_false, replace=False, p=w / w.sum())
    else:
        raise ValueError(noise)
    keep = keep.copy(); keep[pick] = True
    return keep, n_false


def run(t, save=False):
    t0 = time.time()
    rng = np.random.default_rng(zlib.crc32(key(t).encode()))
    X, dim = points(t["geom"], rng)
    d = pdist(X); m = len(d)
    row = dict(t, key=key(t))
    if t["kernel"] == "hard":
        r = np.quantile(d, t["d"]); p = (d <= r).astype(float); row["range"] = float(r)
    elif t["kernel"] == "adaptive":
        Dm = squareform(d); np.fill_diagonal(Dm, np.inf); srt = np.sort(Dm, 1)
        lo, hi = 1, N - 1
        while lo < hi:                                   # smallest m whose adaptive graph reaches D_true
            mid = (lo + hi) // 2; rr = srt[:, mid - 1]
            dens = (d <= ((rr[:, None] + rr[None, :]) / 2)[np.triu_indices(N, 1)]).mean()
            lo, hi = (mid + 1, hi) if dens < t["d"] else (lo, mid)
        rr = srt[:, lo - 1]; p = (d <= ((rr[:, None] + rr[None, :]) / 2)[np.triu_indices(N, 1)]).astype(float); row["range"] = float(lo)
    else:
        if t["d"] >= t["beta"]:
            row["skipped"] = "d>=beta"; return row
        ell = solve(t["kernel"], d, t["beta"], t["d"]); p = t["beta"] * shape(t["kernel"], d, ell); row["range"] = float(ell)
    keep = rng.random(m) < p
    nf = int(round(t["ratio"] * t["d"] * m))
    if keep.mean() + nf / m > 0.995:
        row["skipped"] = "too_dense"; return row
    keep, nf = add_false(keep, d, nf, t["noise"], rng)
    row.update(density=float(keep.mean()), d_false_real=nf / m, k_mean=float(keep.mean() * (N - 1)))
    A = squareform(keep.astype(np.uint8)); idx = M.largest_cc(A); row["lcc_frac"] = len(idx) / N
    if len(idx) < 50:
        return row
    A, Xl = A[np.ix_(idx, idx)], X[idx]
    D = shortest_path(A.astype(float), directed=False, unweighted=True)
    iu = np.triu_indices(len(idx), 1); DE = squareform(pdist(Xl))
    row["diameter"] = int(D[iu].max()); row["r2_hop"] = float(np.corrcoef(D[iu], DE[iu])[0, 1] ** 2)
    Y = M.smacof(D, dim, t["seed"], init="classical")
    L.score({"smacof_ci": Y}, Xl, row, seed=t["seed"])
    if save:
        np.savez_compressed(OUT / "examples" / f"{key(t).replace('|', '_')}.npz", X=Xl.astype(np.float32), Y=Y.astype(np.float32))
    row["time_s"] = round(time.time() - t0, 2)
    return row


XD_ONLY = "--xd" in sys.argv


def tasks():
    T = []
    T0 = lambda **kw: dict(dict(exp="", geom="disk", kernel="hard", beta=1.0, noise="uniform", ratio=0.0), **kw)
    for g in ("disk", "inhom", "sphere"):
        for k in ("hard", "gauss"):
            for r in (0.0, 0.1, 0.3):
                T += [T0(exp="XA", geom=g, kernel=k, ratio=r, d=dd, seed=s) for dd in DGRID for s in range(3)]
    for k, b in (("exp", 1.0), ("power2", 1.0), ("gauss", 0.3), ("gauss", 0.1)):
        for r in (0.0, 0.1):
            T += [T0(exp="XB", kernel=k, beta=b, ratio=r, d=dd, seed=s) for dd in DGRID for s in range(3)]
    if XD_ONLY:
        return [T0(exp="XD", geom="inhom", kernel="adaptive", ratio=r, d=dd, seed=s) for r in (0.0, 0.1, 0.3) for dd in DGRID for s in range(3)]
    for k in ("hard", "gauss"):
        for nz in ("hub", "tail"):
            for r in (0.1, 0.3):
                T += [T0(exp="XC", kernel=k, noise=nz, ratio=r, d=dd, seed=s) for dd in DGRID for s in range(3)]
    return T


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--xd", action="store_true"); a = ap.parse_args()
    try:
        os.nice(19)
    except OSError:
        pass
    T = tasks()
    if a.smoke:
        sm = [t for t in T if t["seed"] == 0 and t["d"] in (0.05, 0.5, 0.96) and t["ratio"] in (0.0, 0.1)][:40:3]
        R = pd.DataFrame([run(t) for t in sm])
        print(R[[c for c in ["exp", "geom", "kernel", "beta", "noise", "ratio", "d", "density", "lcc_frac", "cpd_smacof_ci", "knn_smacof_ci", "skipped", "time_s"] if c in R]].round(3).to_string())
        sys.exit()
    t0 = time.time()
    R = pd.DataFrame(Parallel(n_jobs=8)(delayed(run)(t, t["seed"] == 0 and t["d"] in EX_D and t["ratio"] in (0.0, 0.1)) for t in T))
    if a.xd:
        R0 = pd.read_csv(OUT / "results.csv"); R0 = R0[R0.exp != "XD"]; R = pd.concat([R0, R], ignore_index=True)
    R.to_csv(OUT / "results.csv", index=False)
    msg = f"{len(R)} tasks in {time.time() - t0:.0f} s; skipped {R.skipped.value_counts().to_dict() if 'skipped' in R else {}}\n"
    print(msg); (OUT / "log.txt").write_text(msg)
