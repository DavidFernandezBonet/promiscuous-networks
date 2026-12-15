"""Predictor benchmark, step 1: pool every scored graph into one table (runplan_2026-10-14_knobs K3a = STATE P0).
Spec: runs/2026-10-14_predictor_benchmark/SPEC.md.

Simulated graphs are regenerated from their stored seed keys (same RNG calls as the original scripts), so every family
gets the same graph-only features and the hop diameter with and without the floor-attributed edges. Each regenerated
graph is checked against the stored mean degree and LCC size. Scores (CPD, KNN) are copied, never recomputed.

Run: nice -n 19 .venv/bin/python scripts/benchmark_build.py --out runs/2026-10-14_predictor_benchmark --jobs 100
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse, json, sys, time, traceback, zlib
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial import cKDTree
from scipy.spatial.distance import squareform
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import promiscuity.methods as M

RANGE_FILES = {"range_map": "runs/2026-10-14_range_map/results_all.jsonl",
               "A3b": "runs/2026-10-14_floor_A3b/results_all.jsonl",
               "A3c": "runs/2026-10-14_floor_A3c/results_all.jsonl"}
MOUSE_CUT = 150.0  # um; local edges for real data (SPEC)


# ---------- graph features ----------

def _lcc(A):
    nc, lab = connected_components(A, directed=False)
    if nc == 1:
        return np.arange(A.shape[0])
    return np.flatnonzero(lab == np.argmax(np.bincount(lab)))


def diameter_est(A, rng, n_rand=32, n_far=16):
    """Lower bound on the hop diameter of a connected sparse graph: max eccentricity over random sources, then over
    the n_far nodes farthest from them (peripheral nodes; a multi-source double sweep). Also returns the mean hop
    distance from the random sources."""
    A = sp.csr_matrix(A, dtype=float)
    n = A.shape[0]
    src = rng.choice(n, min(n_rand, n), replace=False)
    D = shortest_path(A, directed=True, unweighted=True, indices=src)
    D[~np.isfinite(D)] = 0
    best, mean_hop = D.max(), D.sum() / (len(src) * max(n - 1, 1))
    far = np.argsort(-D.max(0) - D.mean(0) / (n + 1))[:n_far]
    D2 = shortest_path(A, directed=True, unweighted=True, indices=far)
    D2[~np.isfinite(D2)] = 0
    best = max(best, D2.max())
    far2 = np.setdiff1d(np.argsort(-D2.max(0))[:n_far], far)
    if len(far2):
        D3 = shortest_path(A, directed=True, unweighted=True, indices=far2)
        D3[~np.isfinite(D3)] = 0
        best = max(best, D3.max())
    return int(best), float(mean_hop)


def clustering_est(A, rng, n_nodes=400, max_nb=300):
    A = sp.csr_matrix(A)
    n = A.shape[0]
    deg = np.diff(A.indptr)
    cand = np.flatnonzero(deg >= 2)
    if len(cand) == 0:
        return 0.0
    cs = []
    for i in rng.choice(cand, min(n_nodes, len(cand)), replace=False):
        nb = A.indices[A.indptr[i]:A.indptr[i + 1]]
        if len(nb) > max_nb:
            nb = rng.choice(nb, max_nb, replace=False)
        m = len(nb)
        cs.append(A[nb][:, nb].nnz / (m * (m - 1)))
    return float(np.mean(cs))


def graph_features(A, floor_mask=None, seed=0):
    """A: symmetric sparse 0/1 (no diagonal). floor_mask: symmetric sparse 0/1 of floor-attributed edges (or None)."""
    rng = np.random.default_rng(seed)
    A = sp.csr_matrix(A); A.eliminate_zeros()
    n = A.shape[0]
    deg = np.diff(A.indptr)
    idx = _lcc(A)
    Al = A[idx][:, idx]
    f = dict(n=n, k=float(deg.mean()), deg_cv=float(deg.std() / max(deg.mean(), 1e-12)), lcc_frac=len(idx) / n)
    f["diam"], f["mean_hop"] = diameter_est(Al, rng) if len(idx) > 1 else (0, 0.0)
    f["clust"] = clustering_est(Al, rng)
    if floor_mask is None:
        f.update(diam0=f["diam"], lcc0_frac=f["lcc_frac"], phi_attr=0.0)
    else:
        A0 = (A - A.multiply(floor_mask)).tocsr(); A0.eliminate_zeros()
        f["phi_attr"] = float(1 - A0.nnz / max(A.nnz, 1))
        i0 = _lcc(A0)
        f["lcc0_frac"] = len(i0) / n
        f["diam0"] = diameter_est(A0[i0][:, i0], rng)[0] if len(i0) > 1 else 0
    return f


# ---------- families ----------

def regen_range(r):
    import range_map as RM
    t = {c: r[c] for c in ("block", "geom", "n", "kernel", "ell", "share", "snr", "seed")}
    rng = np.random.default_rng(zlib.crc32(RM.key(t).encode()))
    X, Dist, k = M.sample_geometry(t["geom"], t["n"], rng)
    n = t["n"]
    iu = np.triu_indices(n, 1)
    d = Dist[iu]
    del Dist
    Q, fmean = RM.shape_Q(t, d)
    g = RM.g_task(t)
    csolve = lambda S: 4 * S**2 / (n * g**2 + 4 * S**2)
    cmax = min(1 / Q.max(), RM.C_CAP)
    c = min(csolve(t["snr"]), cmax)
    p = c * Q
    keep = rng.random(len(d)) < p
    floor = None
    if t["block"] in ("A3", "A3b", "A3c") and t["ell"] == "inf":
        ra = np.random.default_rng(zlib.crc32(("attr|" + RM.key(t)).encode()))
        isf = keep & (ra.random(len(d)) < c * t["share"] / np.maximum(p, 1e-300))
        floor = sp.csr_matrix(squareform(isf.astype(np.uint8)))
    A = sp.csr_matrix(squareform(keep.astype(np.uint8)))
    f = graph_features(A, floor, seed=t["seed"])
    # post-hoc (added after the first scoring, see FINDINGS): the long exponential tail of an A3/A3b mixture treated as
    # non-local, like the floor (range_map FINDINGS 3: it stops being signal from l2 ~ 0.5 L). Pre-registered columns
    # (phi, diam0) are unchanged; these go to phi_nl, diam0_nl.
    if t["block"] in ("A3", "A3b") and t["ell"] != "inf":
        import promiscuity.limits as L
        fl = L.f_kernel("exp", d / float(t["ell"]))
        ra = np.random.default_rng(zlib.crc32(("attr_nl|" + RM.key(t)).encode()))
        isl = keep & (ra.random(len(d)) < c * t["share"] * fl / fl.mean() / np.maximum(p, 1e-300))
        fnl = graph_features(A, sp.csr_matrix(squareform(isl.astype(np.uint8))), seed=t["seed"])
        f_nl = dict(phi_nl=fnl["phi_attr"], diam0_nl=fnl["diam0"])
    else:
        f_nl = dict(phi_nl=f["phi_attr"], diam0_nl=f["diam0"])
    fam = r["block"]
    out = dict(family=fam, key=r["key"], geom=t["geom"], dim=k, kernel=t["kernel"], ell=str(t["ell"]), share=t["share"],
               snr=r["or_snr"], snr_src="or_snr", phi=f["phi_attr"],
               y=float(r["cpd_smacof_ci"] * (r["n_lcc"] >= 0.5 * n)), knn=r.get("knn_smacof_ci"),
               stored_k=r["k_mean"], stored_nlcc=r["n_lcc"], stored_diam=r.get("diameter"), **f, **f_nl)
    out["regen_ok"] = bool(abs(f["k"] - r["k_mean"]) < 1e-6 and round(f["lcc_frac"] * n) == r["n_lcc"])
    return [out]


def regen_knobs(r):
    import knob_sweep as KS
    import promiscuity.knobs as K
    t = {c: r[c] for c in ("n", "ell", "Q", "Phi", "seed")}
    n = t["n"]
    rng = np.random.default_rng(zlib.crc32(KS.key(t).encode()))
    X, Dist, dim = M.sample_geometry("square", n, rng)
    iu = np.triu_indices(n, 1)
    d = Dist[iu]
    lam_l = K.lam_local(d, t["ell"], t["Q"], n)
    lam_f = t["Phi"] / n
    keep = rng.random(len(d)) < 1 - np.exp(-(lam_l + lam_f))
    isf = keep & (rng.random(len(d)) < lam_f / np.maximum(lam_l + lam_f, 1e-300))
    A = sp.csr_matrix(squareform(keep.astype(np.uint8)))
    fl = sp.csr_matrix(squareform(isf.astype(np.uint8))) if t["Phi"] > 0 else None
    f = graph_features(A, fl, seed=t["seed"])
    out = dict(family="knobs", key=r["key"], geom="square", dim=2, kernel="knob", ell=str(t["ell"]), share=None,
               snr=r["th_snr"], snr_src="th_snr", phi=r["th_phi"], y=r.get("cpd_whole"), knn=r.get("knn_smacof_ci"),
               stored_k=r["k_real"], stored_nlcc=r["n_lcc"], stored_diam=r.get("diameter"), **f)
    out["regen_ok"] = bool(abs(f["k"] - r["k_real"]) < 1e-6 and round(f["lcc_frac"] * n) == r["n_lcc"])
    return [out]


def simulate_labelled(X, deg, n_beads, sigma, f, rng, link_mult=1.0, bead_w=None):
    """scripts/mouse_twin.simulate with identical RNG calls, also returning the local-capture matrix."""
    lo, hi = X.min(0) - 2 * sigma, X.max(0) + 2 * sigma
    g = int(round(np.sqrt(n_beads)))
    gx, gy = np.meshgrid(np.arange(g), np.arange(g))
    Y = lo + (np.column_stack([gx.ravel(), gy.ravel()]) + rng.random((g * g, 2))) / g * (hi - lo)
    nb = len(Y)
    w_b = np.ones(nb) if bead_w is None else rng.choice(bead_w, nb).astype(float)
    pf = w_b / w_b.sum()
    tree = cKDTree(Y)
    rows, cols, flo = [], [], []
    L = np.maximum(1, np.round(deg * link_mult)).astype(int)
    nf = rng.binomial(L, f)
    near = tree.query_ball_point(X, 4 * sigma)
    for c in range(len(X)):
        nt = L[c] - nf[c]
        cand = np.array(near[c], dtype=int)
        chosen = np.empty(0, int)
        if nt > 0 and len(cand):
            w = np.exp(-((Y[cand] - X[c]) ** 2).sum(1) / (2 * sigma**2)) * w_b[cand]
            nt = min(nt, len(cand))
            chosen = rng.choice(cand, nt, replace=False, p=w / w.sum())
        fl = rng.choice(nb, nf[c], replace=False, p=pf) if nf[c] else np.empty(0, int)
        allb = np.concatenate([chosen, fl])
        rows += [c] * len(allb); cols += allb.tolist(); flo += [0] * len(chosen) + [1] * len(fl)
    rows, cols, flo = map(np.asarray, (rows, cols, flo))
    B = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(X), nb)); B.data[:] = 1.0
    loc = flo == 0
    Bl = sp.csr_matrix((np.ones(loc.sum()), (rows[loc], cols[loc])), shape=(len(X), nb)); Bl.data[:] = 1.0
    return B, Bl


def _proj(B):
    S = (B @ B.T).tocsr(); S.setdiag(0); S.eliminate_zeros()
    return S


def regen_twin(cfg, stored, X, deg, n_beads, bw):
    f_floor, mult, sigma, seed = cfg
    key = f"grid|{f_floor}|{mult}|{sigma}|{seed}"
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    B, Bl = simulate_labelled(X, deg, n_beads, sigma, f_floor, rng, mult, bead_w=bw)
    S, Sl = _proj(B), _proj(Bl)
    out = []
    for r in stored:
        t = int(r["t"])
        A = (S >= t).astype(np.uint8); A.eliminate_zeros()
        A0 = (Sl >= t).astype(np.uint8); A0.eliminate_zeros()
        floor = (A - A.multiply(A0)).tocsr()
        f = graph_features(A, floor, seed=seed)
        o = dict(family=f"twin{int(sigma)}", key=r["key"], geom="mouse", dim=2, kernel="twin", ell=str(sigma), share=f_floor,
                 snr=r["snr_or"], snr_src="snr_or", phi=r["floor_share_or"], y=r["whole_cpd"], knn=r.get("whole_knn"),
                 stored_k=r["k_mean"], stored_nlcc=r["n_lcc"], stored_diam=r.get("lcc_diameter"), **f)
        o["regen_ok"] = bool(abs(f["k"] - r["k_mean"]) < 1e-6 and round(f["lcc_frac"] * f["n"]) == r["n_lcc"])
        out.append(o)
    return out


def real_rows():
    import mouse_census as MC
    out = []
    X, B = MC.load()
    S = _proj(B)
    cen = {r["t"]: r for r in map(json.loads, open("runs/2026-10-15_mouse/census/results.jsonl"))}
    for t in range(1, 9):
        A = (S >= t).astype(np.uint8); A.eliminate_zeros()
        I, J = sp.triu(A, 1).nonzero()
        long = np.linalg.norm(X[I] - X[J], axis=1) > MOUSE_CUT
        fl = sp.coo_matrix((np.ones(long.sum()), (I[long], J[long])), shape=A.shape); fl = (fl + fl.T).tocsr()
        f = graph_features(A, fl, seed=t)
        c = cen[t]
        ok = c["n_lcc"] / c["n"] >= 0.5
        out.append(dict(family="mouse", key=f"mouse|t{t}", geom="mouse", dim=2, kernel="real", ell="", share=None,
                        snr=c["k_true_all"] / (2 * np.sqrt(c["k_mean_all"])), snr_src="edge_based", phi=c["floor_share"],
                        y=float(ok * (c.get("lcc_cpd_smacof_ci") or 0.0)), knn=c.get("lcc_knn_smacof_ci"),
                        stored_k=c["k_mean_all"], stored_nlcc=c["n_lcc"], stored_diam=c.get("lcc_diameter"),
                        regen_ok=bool(abs(f["k"] - c["k_mean_all"]) < 1e-6), diam0_approx=True, **f))
    return out


def sweep_rows():
    """K2 held-out knob sweep (runs/2026-10-14_knobs_sweep): diameters were computed in-run with graph_features (same
    estimator), so no regeneration."""
    out = []
    for r in map(json.loads, open("runs/2026-10-14_knobs_sweep/results.jsonl")):
        if r.get("error") or r.get("cpd_whole") is None:
            continue
        out.append(dict(family="knobs_sweep", key=r["key"] + "|" + r.get("floor_model", "fixed"), geom="square", dim=2,
                        kernel="knob", ell=str(r["ell"]), share=None, snr=r["th_snr"], snr_src="th_snr", phi=r["th_phi"],
                        y=r["cpd_whole"], knn=r.get("knn_smacof_ci"), n=r["n"], k=r["k_real"], lcc_frac=r["lcc_frac"],
                        diam=r["est_diam"], diam0=r["est_diam0"], lcc0_frac=r["lcc0_frac"], mean_hop=r["mean_hop"],
                        deg_cv=np.nan, clust=r["clust"], stored_diam=r["diameter"], regen_ok=None))
    return out


def augment_rows():
    a = pd.read_csv("runs/2026-10-16_prediction/augmentation_features.csv")
    return [dict(family="augment", key=f"augment|{i}", geom="mouse", dim=2, kernel="augment", ell="", share=None,
                 snr=r.snr, snr_src="augmentation_features", phi=r.floor_share, y=r.CPD, knn=r.KNN,
                 n=int(r.n_nodes), k=r.k, lcc_frac=1.0, diam=2, diam0=np.nan, mean_hop=np.nan, deg_cv=np.nan,
                 clust=np.nan, regen_ok=None, target_note="legacy CMDS")
            for i, r in a.iterrows()]


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception:
        return [dict(error=traceback.format_exc()[-800:], args=str(a[0])[:300])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=100)
    ap.add_argument("--families", nargs="+", default=["range", "knobs", "twins", "real", "augment", "sweep"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "build_log.txt", "a")
    P = lambda *s: (print(time.ctime(), *s, file=log, flush=True), print(*s, flush=True))
    jobs = []
    if "range" in a.families:
        rs = []
        for f in RANGE_FILES.values():
            for l in open(f):
                r = json.loads(l)
                if not (r.get("skipped") or r.get("error") or r.get("cpd_smacof_ci") is None):
                    rs.append(r)
        rs.sort(key=lambda r: -r["n"])
        jobs += [(regen_range, r) for r in rs]
    if "knobs" in a.families:
        jobs += [(regen_knobs, r) for r in map(json.loads, open("runs/2026-10-14_knobs_pilot/results.jsonl"))
                 if r.get("cpd_whole") is not None]
    if "twins" in a.families:
        import mouse_twin as T
        X, B, deg, _, bw = T.real_stats()
        # whole_cpd / whole_knn are defined in runs/2026-10-16_prediction/analyse_e1.py (LCC score x [LCC >= 50%])
        tw = pd.read_csv("runs/2026-10-16_prediction/e1_with_theory.csv").to_dict("records")
        groups = {}
        for r in tw:
            groups.setdefault((r["f"], r["mult"], r["sigma"], int(r["seed"])), []).append(r)
        twin_jobs = [(regen_twin, c, g, X, deg, B.shape[1], bw) for c, g in groups.items()]
        jobs = twin_jobs + jobs  # slow ones first
    if a.limit:
        jobs = jobs[:: max(1, len(jobs) // a.limit)][: a.limit]
    P(f"{len(jobs)} jobs")
    rows = []
    for i, res in enumerate(Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
            delayed(_safe)(j[0], *j[1:]) for j in jobs)):
        rows += res
        if i % 200 == 0:
            P(f"{i + 1}/{len(jobs)}")
    if "real" in a.families:
        rows += real_rows()
    if "augment" in a.families:
        rows += augment_rows()
    if "sweep" in a.families:
        rows += sweep_rows()
    err = [r for r in rows if "error" in r]
    for r in err:
        P("ERROR", r["args"], r["error"])
    df = pd.DataFrame([r for r in rows if "error" not in r])
    name = "graphs.csv" if not a.limit else "graphs_limit.csv"
    df.to_csv(out / name, index=False)
    P(f"wrote {name}: {len(df)} rows, {len(err)} errors; per family:", df.family.value_counts().to_dict())


if __name__ == "__main__":
    main()
