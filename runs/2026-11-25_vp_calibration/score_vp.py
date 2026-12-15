"""Steps 3-4 (SPEC_vp.md): choose VP vs VP_rel by leave-one-family-out on the 10 simulated families, calibrate
(isotonic, family-weighted; C_bench / C_twin / C_all), score R3b (T1), R3 (T2), the plain mouse (T4),
and bootstrap the primary. Refuses to run if SPEC_vp.md changed.

Run: nice -n 19 .venv/bin/python runs/2026-11-25_vp_calibration/score_vp.py [--jobs 24] [--boot 200]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.chdir(ROOT)
INJ = ROOT / "runs/2026-11-25_fig7_inject_prediction"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(HERE), str(INJ)]
SHA = "2c356cf4251f2ed6202473cf38dff67d5f34216d8c9af7e60ea9c1b033ed3919"
P0 = ["A1", "A2", "A3", "A3b", "A3c", "knobs", "twin12", "twin25"]
TWI = ["twin12_inj", "twin25_inj"]
SCORES = ["vp", "vp_rel"]
SETS = {"C_bench": P0, "C_twin": TWI, "C_all": P0 + TWI}


# ---------- data ----------
def sims():
    b = pd.read_csv(HERE / "bench/graphs.csv")
    b = b[b.family.isin(P0)][["family", "key", "y", "lcc_frac", "vp", "vp_ref"]].copy()
    b["unit"] = b.family  # bootstrap unit
    t = pd.read_json(HERE / "twin_inject.jsonl", lines=True)
    t["unit"] = t.family + "|" + t.key  # one base config (sigma, f, mult, t): all schemes and m
    t = t[["family", "key", "scheme", "m", "t", "y", "lcc_frac", "vp", "vp_ref", "unit"]]
    d = pd.concat([b, t], ignore_index=True)
    d["vp_rel"] = d.vp / d.vp_ref
    return d


def _vp_ref_mouse(k):
    import vp_lib as V
    import inject_lib as L
    X, _ = L.data()
    return k, V.vp_ref(X, k)


def mouse(jobs):
    """Injected (R3b legacy, R3 kNN) and plain mouse rows: measured whole CPD, VP (already computed 25 Nov), VP_ref."""
    st = pd.concat([pd.read_json(ROOT / "runs/2026-10-19_confirm" / f, lines=True).assign(kind=k)
                    for k, f in (("legacy", "r3b_inject.jsonl"), ("knn", "r3_inject.jsonl"))])[["kind", "t", "m", "cpd_whole", "pred_v4"]]
    sc = pd.read_json(INJ / "scores_inputs.jsonl", lines=True)
    ii = pd.read_json(INJ / "inject_inputs.jsonl", lines=True).rename(columns={"scheme": "kind"})[["kind", "t", "m", "k"]]
    pr = pd.read_csv(INJ / "inject_predictions.csv").rename(columns={"scheme": "kind"})[["kind", "t", "m", "p_cbarC"]]
    inj = sc[sc.kind != "plain"].merge(st, on=["kind", "t", "m"]).merge(ii, on=["kind", "t", "m"]).merge(pr, on=["kind", "t", "m"])
    b = pd.read_csv(HERE / "bench/graphs.csv")
    pl = b[b.family == "mouse"].copy()
    pl["t"] = pl.key.str.extract(r"t(\d+)$")[0].astype(int)
    pl = pl.rename(columns={"y": "cpd_whole"})[["t", "k", "lcc_frac", "cpd_whole", "vp", "vp_ref"]].assign(kind="plain", m=0)
    ks = sorted(set(inj.k.round(6)))
    refs = dict(Parallel(n_jobs=jobs)(delayed(_vp_ref_mouse)(k) for k in ks))
    inj["vp_ref"] = inj.k.round(6).map(refs)
    out = pd.concat([inj, pl], ignore_index=True)
    out["vp_rel"] = out.vp / out.vp_ref
    return out


# ---------- calibration ----------
def fit(d, s, fams=None):
    g = d[d.family.isin(fams)] if fams is not None else d
    g = g[np.isfinite(g[s]) & np.isfinite(g.y)]
    w = 1.0 / g.groupby("family").y.transform("size")
    return IsotonicRegression(increasing=True, out_of_bounds="clip").fit(g[s].values, g.y.values, sample_weight=w.values)


def predict(iso, d, s):
    x = d[s].values
    p = np.where(np.isfinite(x), iso.predict(np.nan_to_num(x)), 0.0)
    return p * (d.lcc_frac.values >= 0.5)


def lofo(d, s):
    rows = []
    for F in P0 + TWI:
        iso = fit(d, s, [f for f in P0 + TWI if f != F])
        g = d[d.family == F]
        p = predict(iso, g, s)
        rows.append(dict(family=F, n=len(g), mae=float(np.abs(p - g.y).mean()), acc=float(((p >= .5) == (g.y >= .5)).mean())))
    return pd.DataFrame(rows)


# ---------- tests ----------
from score_inject import cross  # noqa: E402  (identical to runs/2026-10-19_confirm/analyse.py)


def m_test(g0, col):
    r, ok = {}, True
    for t, g in g0.groupby("t"):
        g = g.sort_values("m")
        mo, mp = cross(g, "cpd_whole"), cross(g, col)
        w = bool(np.isfinite(mo) and np.isfinite(mp) and max(mo, mp) <= 2 * max(min(mo, mp), 1e-9))
        ok &= w if np.isfinite(mo) else True
        r[f"t={t} m* obs/pred"] = f"{mo:.0f} / " + (f"{mp:.0f}" if np.isfinite(mp) else "none")
        r[f"t={t} ratio"] = round(mp / mo, 2) if np.isfinite(mp) and np.isfinite(mo) else np.nan
        r[f"t={t} MAE"] = round(float(np.abs(g[col] - g.cpd_whole).mean()), 3)
    r["pass"] = ok
    return r


def boot(d, mo, s, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    units_p0 = P0
    units_tw = sorted(d[d.family.isin(TWI)].unit.unique())
    res = []
    for b in range(n_boot):
        parts = []
        for i, u in enumerate(rng.choice(units_p0, len(units_p0))):
            parts.append(d[d.unit == u].assign(family=f"{u}#{i}"))
        tw = [d[d.unit == u] for u in rng.choice(units_tw, len(units_tw))]
        tw = pd.concat(tw)
        parts.append(tw)  # family stays twin12_inj / twin25_inj: weight 1 per twin family, as in the SPEC
        db = pd.concat(parts, ignore_index=True)
        iso = fit(db, s)
        m = mo.copy(); m["p"] = predict(iso, m, s)
        rr = dict(rep=b)
        ok = True
        for kind in ("legacy", "knn"):
            r = m_test(m[m.kind == kind], "p")
            ok &= r["pass"]
            for t in (1, 3, 5):
                rr[f"{kind} t={t} pred m*"] = r[f"t={t} m* obs/pred"].split(" / ")[1]
        rr["pass"] = ok
        res.append(rr)
    return pd.DataFrame(res)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=24); ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    if hashlib.sha256((HERE / "SPEC_vp.md").read_bytes()).hexdigest() != SHA:
        sys.exit("SPEC_vp.md changed since freeze; refusing")
    d = sims()
    R = ["# Viewpoint score calibrated on simulations (SPEC_vp.md)", "", f"SPEC SHA-256 {SHA} (verified).", ""]
    R += ["Simulated rows per family: " + ", ".join(f"{k} {v}" for k, v in d.family.value_counts().items()),
          f"Rows with undefined VP_rel (dropped from fits): {int((~np.isfinite(d.vp_rel)).sum())}", ""]

    # §1 diagnosis on simulations: where does each family's own isotonic map cross 0.5?
    R += ["## 1. Diagnosis on simulations: score at which each family's own map reaches CPD 0.5", ""]
    rows = []
    for F in P0 + TWI:
        g = d[(d.family == F)]
        r = dict(family=F, n=len(g))
        for s in SCORES:
            gg = g[np.isfinite(g[s])]
            iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(gg[s], gg.y)
            xs = np.linspace(gg[s].min(), gg[s].max(), 2001)
            hit = xs[iso.predict(xs) >= 0.5]
            r[f"{s} at CPD 0.5"] = round(float(hit[0]), 3) if len(hit) else np.nan
            r[f"Spearman({s}, CPD)"] = round(float(spearmanr(gg[s], gg.y).correlation), 3)
        rows.append(r)
    diag = pd.DataFrame(rows)
    R += [diag.to_markdown(index=False), ""]
    for s in SCORES:
        v = diag[f"{s} at CPD 0.5"].dropna()
        R.append(f"- {s}: CPD-0.5 point across families {v.min():.3f}–{v.max():.3f} (max/min {v.max() / v.min():.1f}×)")
    R.append("")

    # §2 choice of the primary score by LOFO
    lo = {s: lofo(d, s) for s in SCORES}
    R += ["## 2. Primary score: leave-one-family-out over the 10 simulated families", ""]
    t2 = lo["vp"][["family", "n"]].copy()
    for s in SCORES:
        t2[f"{s} MAE"] = lo[s].mae.round(3); t2[f"{s} works/fails"] = (100 * lo[s].acc).round(1)
    R += [t2.to_markdown(index=False), ""]
    mae = {s: float(lo[s].mae.mean()) for s in SCORES}
    prim = "vp_rel" if mae["vp"] - mae["vp_rel"] >= 0.005 else "vp"
    R += [f"Family-weighted LOFO MAE: VP {mae['vp']:.3f}, VP_rel {mae['vp_rel']:.3f} → **primary score: {prim}** (SPEC rule).",
          f"P0-only (8 families) LOFO MAE of the primary: {float(lo[prim][lo[prim].family.isin(P0)].mae.mean()):.3f}, works/fails "
          f"{100 * float(lo[prim][lo[prim].family.isin(P0)].acc.mean()):.1f}% (frozen v4 0.124 / 87.9%, cbarC 0.101 / 90.3%; "
          "theirs is LOFO over the 8 P0 families only).", ""]

    # §3 tests
    mo = mouse(a.jobs)
    for s in SCORES:
        for cs, fams in SETS.items():
            mo[f"p_{s}_{cs}"] = predict(fit(d, s, fams), mo, s)
    prim_col = f"p_{prim}_C_all"
    R += ["## 3. Tests on the measured mouse", ""]
    res = []
    for s in SCORES:
        for cs in SETS:
            col = f"p_{s}_{cs}"
            r = dict(rule=f"{s} × {cs}" + (" (PRIMARY)" if col == prim_col else ""))
            for kind, tag in (("legacy", "T1"), ("knn", "T2")):
                x = m_test(mo[mo.kind == kind], col)
                r[f"{tag} pass"] = x["pass"]
                for t in (1, 3, 5):
                    r[f"{tag} t={t}"] = x[f"t={t} m* obs/pred"] + f" ({x[f't={t} ratio']})"
                r[f"{tag} MAE"] = round(float(np.abs(mo[mo.kind == kind][col] - mo[mo.kind == kind].cpd_whole).mean()), 3)
            pl = mo[mo.kind == "plain"]
            r["T4 plain mouse calls"] = f"{int(((pl[col] >= .5) == (pl.cpd_whole >= .5)).sum())}/8"
            res.append(r)
    for col in ("p_cbarC", "pred_v4"):
        r = dict(rule={"p_cbarC": "cbarC (for comparison)", "pred_v4": "v4 (for comparison)"}[col])
        for kind, tag in (("legacy", "T1"), ("knn", "T2")):
            x = m_test(mo[mo.kind == kind], col)
            r[f"{tag} pass"] = x["pass"]
            for t in (1, 3, 5):
                r[f"{tag} t={t}"] = x[f"t={t} m* obs/pred"] + f" ({x[f't={t} ratio']})"
            r[f"{tag} MAE"] = round(float(np.abs(mo[mo.kind == kind][col] - mo[mo.kind == kind].cpd_whole).mean()), 3)
        res.append(r)
    R += [pd.DataFrame(res).T.to_markdown(), ""]
    pr = [r for r in res if "PRIMARY" in r["rule"]][0]
    verdict = pr["T1 pass"] and pr["T2 pass"]

    # §4 robustness
    bt = boot(d, mo[mo.kind.isin(["legacy", "knn"])].copy(), prim, a.boot)
    share = float(bt["pass"].mean())
    R += ["## 4. Robustness of the primary (bootstrap over P0 families and injection-twin base configs)", "",
          f"{a.boot} replicates: {100 * share:.0f}% pass T1 and T2 → " + ("**robust**" if share >= .8 else "**fragile**"), ""]
    q = []
    for c in [c for c in bt.columns if c.endswith("pred m*")]:
        v = pd.to_numeric(bt[c], errors="coerce")
        q.append(dict(curve=c.replace(" pred m*", ""), median=np.nanmedian(v), q05=np.nanquantile(v, .05) if v.notna().any() else np.nan,
                      q95=np.nanquantile(v, .95) if v.notna().any() else np.nan, none_share=float(v.isna().mean())))
    R += [pd.DataFrame(q).round(1).to_markdown(index=False), ""]
    bt.to_csv(HERE / "vp_bootstrap.csv", index=False)

    R += ["## Verdict", "", f"Primary ({prim} × C_all): " + ("**PASS**" if verdict else "**FAIL**") +
          (f", {'robust' if share >= .8 else 'fragile'} ({100 * share:.0f}% of bootstrap replicates pass)." if verdict else
           f" ({100 * share:.0f}% of bootstrap replicates pass)."), ""]
    R += ["## Rows (measured mouse)", "",
          mo[["kind", "t", "m", "k", "lcc_frac", "cpd_whole", "vp", "vp_ref", "vp_rel"] + [f"p_{s}_{c}" for s in SCORES for c in SETS] + ["p_cbarC"]]
          .round(3).to_markdown(index=False)]
    (HERE / "vp_report.md").write_text("\n".join(R) + "\n")
    mo.to_csv(HERE / "vp_predictions.csv", index=False)
    d.to_csv(HERE / "sim_rows.csv", index=False)
    print("\n".join(R[:200]))


if __name__ == "__main__":
    main()
