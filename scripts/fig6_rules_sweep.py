"""Interaction rules beyond the hard RGG on the unit-diameter disk (SPEC: runs/2026-11-11_fig6_rules/SPEC.md).
X1 map: soft rule p = beta exp(-(d/ell)^2), ell x beta grid, no false edges.
X2 rules x noise, paired: hard / soft ell 0.3 / soft ell 0.5 / soft tied / exponential / ring (no near neighbours) /
   false edges only, D grid 0.01-0.98, false-edge ratio 0 / 0.1 / 0.3, 5 seeds; true edges shared across ratios.
X3 triangles: D_true x D_false linear grid for hard, soft tied, soft ell 0.5 (variant only).
Output: runs/2026-11-11_fig6_rules/results.csv, examples/*.npz
  nice -n 19 .venv/bin/python scripts/fig6_rules_sweep.py [--smoke] [--only X1,X2,X3] [--workers 24]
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
OUT = ROOT / os.environ.get("FIG6_RULES_OUT", "runs/2026-11-11_fig6_rules"); (OUT / "examples").mkdir(parents=True, exist_ok=True)
# 13 Nov revision: FIG6_RULES_OUT=runs/2026-11-13_fig6_revision with --ells round --nbeta 32 --x1-seeds 5 (round ranges, David 13 Nov)
N = 500
DGRID = [0.01, 0.012, 0.015, 0.018, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.115,
         0.13, 0.15, 0.17, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.96, 0.98]
ELLS = list(np.round(np.geomspace(0.03, 1.5, 16), 4))
BETAS = list(np.round(np.geomspace(0.003, 1.0, 16), 5))
ELLS_ROUND = [0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5]
X1_SEEDS = 3
EX_D = (0.05, 0.1, 0.3)
RING_D0, RING_W = 0.3, 0.05


def true_key(t):
    """Seed key for the point cloud and the true edges: independent of the false-edge ratio (pairing)."""
    return "|".join(str(t[c]) for c in ("exp", "rule", "ell", "beta", "d", "seed"))


def key(t):
    return true_key(t) + "|" + str(t["ratio"]) + "|" + str(t["d_false"])


def points(rng):
    r = 0.5 * np.sqrt(rng.random(N)); a = 2 * np.pi * rng.random(N)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def shape(rule, d, ell):
    if rule in ("soft", "soft_tied"):
        return np.exp(-(d / ell) ** 2)
    if rule == "exp":
        return np.exp(-d / ell)
    if rule == "ring":
        return np.exp(-((d - RING_D0) / RING_W) ** 2)
    raise ValueError(rule)


def solve_ell(rule, d, dens):
    lo, hi = 1e-4, 1e2
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if shape(rule, d, mid).mean() < dens else (lo, mid)
    return np.sqrt(lo * hi)


def edge_prob(t, d, row):
    """Edge probability per pair (condensed) for the rule, or None if not reachable."""
    rule = t["rule"]
    if rule == "hard":
        r = np.quantile(d, t["d"]); row["range"] = float(r); return (d <= r).astype(float)
    if rule == "flat":
        return np.full(len(d), t["d"])
    if rule == "soft" and t["beta"] is not None:          # X1: both given
        p = t["beta"] * shape(rule, d, t["ell"]); row["range"] = t["ell"]; return p
    if rule in ("soft", "ring"):                            # fixed ell, beta solved for D
        f = shape(rule, d, t["ell"]); beta = t["d"] / f.mean(); row["range"] = t["ell"]; row["beta_solved"] = float(beta)
        if beta > 1:
            row["skipped"] = "beta>1"; return None
        return beta * f
    if rule in ("soft_tied", "exp"):                        # beta = 1, ell solved for D
        ell = solve_ell(rule, d, t["d"]); row["range"] = float(ell); return shape(rule, d, ell)
    raise ValueError(rule)


def run(t, save=False):
    t0 = time.time()
    rng = np.random.default_rng(zlib.crc32(true_key(t).encode()))
    X = points(rng); d = pdist(X); m = len(d)
    row = dict(t, key=key(t))
    p = edge_prob(t, d, row)
    if p is None:
        return row
    keep_true = rng.random(m) < p
    nf = int(round(t["ratio"] * t["d"] * m)) if t["exp"] != "X3" else int(round(t["d_false"] * m))
    if keep_true.mean() + nf / m > 0.995:
        row["skipped"] = "too_dense"; return row
    keep = keep_true.copy()
    if nf > 0:
        rng_f = np.random.default_rng(zlib.crc32(("false|" + key(t)).encode()))
        free = np.flatnonzero(~keep); nf = min(nf, len(free)); keep[rng_f.choice(free, nf, replace=False)] = True
    row.update(density=float(keep.mean()), d_true_real=float(keep_true.mean()), d_false_real=nf / m,
               k_mean=float(keep.mean() * (N - 1)), k_true=float(keep_true.mean() * (N - 1)))
    # edge-length and nearest-neighbour diagnostics on the true edges
    if keep_true.any():
        row["edge_len_min"] = float(d[keep_true].min()); row["edge_len_q50"] = float(np.median(d[keep_true]))
        At = squareform(keep_true.astype(np.uint8)); nn = M.knn_indices(X, 15)
        row["nn15_share"] = float(At[np.arange(N)[:, None], nn].any(1).mean())
    A = squareform(keep.astype(np.uint8)); idx = M.largest_cc(A); row["lcc_frac"] = len(idx) / N
    if len(idx) < 50:
        return row
    A, Xl = A[np.ix_(idx, idx)], X[idx]
    D = shortest_path(A.astype(float), directed=False, unweighted=True)
    iu = np.triu_indices(len(idx), 1); DE = squareform(pdist(Xl))
    row["diameter"] = int(D[iu].max()); row["hop_mean"] = float(D[iu].mean())
    row["r2_hop"] = float(np.corrcoef(D[iu], DE[iu])[0, 1] ** 2) if D[iu].std() > 0 else 0.0
    Y = M.smacof(D, 2, t["seed"], init="classical")
    L.score({"smacof_ci": Y}, Xl, row, seed=t["seed"])
    if row["lcc_frac"] < 0.5:
        row["cpd_smacof_ci"] = 0.0; row["knn_smacof_ci"] = 0.0
    if save:
        np.savez_compressed(OUT / "examples" / f"{key(t).replace('|', '_')}.npz", X=Xl.astype(np.float32), Y=Y.astype(np.float32),
                            Xall=X.astype(np.float32), idx=idx.astype(np.int32))
    row["time_s"] = round(time.time() - t0, 2)
    return row


def tasks(only):
    T = []
    T0 = lambda **kw: dict(dict(exp="", rule="hard", ell=None, beta=None, d=None, d_false=0.0, ratio=0.0, seed=0), **kw)
    if "X1" in only:
        T += [T0(exp="X1", rule="soft", ell=e, beta=b, d=0.0, seed=s) for e in ELLS for b in BETAS for s in range(X1_SEEDS)]
    if "X2" in only:
        rules = [("hard", None), ("soft", 0.3), ("soft", 0.5), ("soft_tied", None), ("exp", None), ("ring", None), ("flat", None)]
        for ru, e in rules:
            for r in (0.0, 0.1, 0.3):
                T += [T0(exp="X2", rule=ru, ell=e, ratio=r, d=dd, seed=s) for dd in DGRID for s in range(5)]
    if "X3" in only:
        g = np.round(np.arange(0.025, 1.0, 0.05), 3)
        for ru, e in (("hard", None), ("soft_tied", None), ("soft", 0.5)):
            T += [T0(exp="X3", rule=ru, ell=e, d=float(dt), d_false=float(df), seed=s)
                  for dt in g for df in g if dt + df <= 0.99 for s in range(3)]
    return T


def is_example(t):
    if t["exp"] == "X1":
        return t["seed"] == 0
    if t["exp"] == "X2":
        return t["seed"] == 0 and t["d"] in EX_D and t["ratio"] in (0.0, 0.3)
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--only", default="X1,X2,X3")
    ap.add_argument("--workers", type=int, default=24); ap.add_argument("--ells", default="log16", help="log16 | round")
    ap.add_argument("--nbeta", type=int, default=16); ap.add_argument("--x1-seeds", type=int, default=3); a = ap.parse_args()
    if a.ells == "round":
        ELLS = ELLS_ROUND
    BETAS = list(np.round(np.geomspace(0.003, 1.0, a.nbeta), 5)); X1_SEEDS = a.x1_seeds
    try:
        os.nice(19)
    except OSError:
        pass
    T = tasks(a.only.split(","))
    if a.smoke:
        sm = [t for t in T if t["seed"] == 0 and (t["exp"] != "X2" or (t["d"] in (0.05, 0.3) and t["ratio"] in (0.0, 0.3)))
              and (t["exp"] != "X1" or (t["ell"] in (ELLS[3], ELLS[9]) and t["beta"] in (BETAS[8], BETAS[15])))
              and (t["exp"] != "X3" or (t["d"] in (0.125, 0.475) and t["d_false"] in (0.025, 0.225)))]
        R = pd.DataFrame([run(t) for t in sm])
        cols = ["exp", "rule", "ell", "beta", "d", "d_false", "ratio", "density", "range", "lcc_frac", "diameter", "nn15_share",
                "edge_len_min", "cpd_smacof_ci", "knn_smacof_ci", "skipped", "time_s"]
        print(R[[c for c in cols if c in R]].round(3).to_string()); sys.exit()
    t0 = time.time()
    R = pd.DataFrame(Parallel(n_jobs=a.workers)(delayed(run)(t, is_example(t)) for t in T))
    if a.only != "X1,X2,X3" and (OUT / "results.csv").exists():
        R0 = pd.read_csv(OUT / "results.csv"); R0 = R0[~R0.exp.isin(a.only.split(","))]; R = pd.concat([R0, R], ignore_index=True)
    R.to_csv(OUT / "results.csv", index=False)
    msg = f"{len(R)} tasks in {time.time() - t0:.0f} s; skipped {R.skipped.value_counts().to_dict() if 'skipped' in R else {}}\n"
    print(msg); (OUT / "log.txt").write_text(msg)
