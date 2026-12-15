"""Analysis of runs/2026-11-10_fig6_stories against SPEC P1-P6. Writes analysis.txt, curves.csv, critical.csv
  .venv/bin/python scripts/fig6_stories_analyse.py"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; O = ROOT / "runs/2026-11-10_fig6_stories"
L = []
def P(*a): s = " ".join(map(str, a)); L.append(s); print(s)
R = pd.read_csv(O / "results.csv"); R = R[R.skipped.isna()].copy()
ok = R.lcc_frac >= 0.5
R["cpd"] = np.where(ok, R.cpd_smacof_ci.fillna(0), 0.0); R["knn"] = np.where(ok, R.knn_smacof_ci.fillna(0), 0.0)
keys = ["exp", "geom", "kernel", "beta", "noise", "ratio"]
C = R.groupby(keys + ["d"]).agg(cpd=("cpd", "median"), knn=("knn", "median"), cpd_q1=("cpd", lambda s: s.quantile(.25)),
                                cpd_q3=("cpd", lambda s: s.quantile(.75)), knn_q1=("knn", lambda s: s.quantile(.25)),
                                knn_q3=("knn", lambda s: s.quantile(.75)), diam=("diameter", "median"),
                                r2=("r2_hop", "median"), n=("seed", "size")).reset_index()
C.to_csv(O / "curves.csv", index=False)
crit = []
for k, g in C.groupby(keys):
    g = g.sort_values("d"); w = g[g.cpd >= 0.5]
    crit.append(dict(zip(keys, k), d_low=w.d.min() if len(w) else np.nan, d_high=w.d.max() if len(w) else np.nan,
                     plateau=g.cpd.max(), plateau_knn=g.knn.max(), d_max=g.d.max()))
K = pd.DataFrame(crit); K.to_csv(O / "critical.csv", index=False)
P(K.round(3).to_string())
def cur(**kw):
    m = np.ones(len(C), bool)
    for a, b in kw.items(): m &= (C[a] == b)
    return C[m].set_index("d")
a, b = cur(exp="XA", geom="disk", kernel="hard", ratio=0.0), cur(exp="XA", geom="disk", kernel="gauss", ratio=0.0)
j = a.join(b, lsuffix="_h", rsuffix="_g", how="inner")
P(f"P1 disk clean gauss vs hard: median |dCPD| {np.median(np.abs(j.cpd_h - j.cpd_g)):.3f}, max {np.max(np.abs(j.cpd_h - j.cpd_g)):.3f}")
kk = K.set_index(keys)
def kv(e, g, k, b, nz, r, col): return kk.loc[(e, g, k, b, nz, r), col]
for k in ("hard", "gauss"):
    P(f"P2 {k}: D_low uniform {kv('XA','disk',k,1.0,'uniform',0.0,'d_low')} vs inhom {kv('XA','inhom',k,1.0,'uniform',0.0,'d_low')}; inhom plateau {kv('XA','inhom',k,1.0,'uniform',0.0,'plateau'):.2f}")
s, dk = cur(exp="XA", geom="sphere", kernel="hard", ratio=0.0), cur(exp="XA", geom="disk", kernel="hard", ratio=0.0)
P(f"P3 hard CPD at D 0.96: sphere {s.loc[0.96,'cpd']:.2f}, disk {dk.loc[0.96,'cpd']:.2f}; D_high sphere {kv('XA','sphere','hard',1.0,'uniform',0.0,'d_high')} disk {kv('XA','disk','hard',1.0,'uniform',0.0,'d_high')}")
for g in ("disk", "inhom", "sphere"):
    for k in ("hard", "gauss"):
        P(f"P4 {g}/{k}: D_low ratio 0 / 0.1 / 0.3 = " + " / ".join(str(kv('XA', g, k, 1.0, 'uniform', r, 'd_low')) for r in (0.0, 0.1, 0.3)))
P(f"P5 D_low gauss beta 1 / 0.3 / 0.1 (ratio 0): {kv('XA','disk','gauss',1.0,'uniform',0.0,'d_low')} / {kv('XB','disk','gauss',0.3,'uniform',0.0,'d_low')} / {kv('XB','disk','gauss',0.1,'uniform',0.0,'d_low')}")
P(f"   exp / power2 D_low (ratio 0): {kv('XB','disk','exp',1.0,'uniform',0.0,'d_low')} / {kv('XB','disk','power2',1.0,'uniform',0.0,'d_low')}; with ratio 0.1: {kv('XB','disk','exp',1.0,'uniform',0.1,'d_low')} / {kv('XB','disk','power2',1.0,'uniform',0.1,'d_low')}")
for k in ("hard", "gauss"):
    for r in (0.1, 0.3):
        u = cur(exp="XA", geom="disk", kernel=k, noise="uniform", ratio=r)
        for nz in ("hub", "tail"):
            v = cur(exp="XC", geom="disk", kernel=k, noise=nz, ratio=r); jj = u.join(v, lsuffix="_u", rsuffix="_v", how="inner")
            dd = jj.cpd_v - jj.cpd_u
            P(f"P6 {k} r{r} {nz} - uniform: max|d| {dd.abs().max():.2f}, share {nz} >= uniform {np.mean(dd >= 0):.2f}, mean {dd.mean():+.3f}")
(O / "analysis.txt").write_text("\n".join(L) + "\n")
