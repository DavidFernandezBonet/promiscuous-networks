"""Analysis of runs/2026-11-11_fig6_rules/results.csv against SPEC.md predictions P1-P4.
Writes analysis.txt, map.csv (X1 medians), curves.csv (X2 medians + IQR), needed.csv, paired.csv, tri.csv (X3).
  .venv/bin/python scripts/fig6_rules_analyse.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import os
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / os.environ.get("FIG6_RULES_OUT", "runs/2026-11-11_fig6_rules")
R = pd.read_csv(OUT / "results.csv")
R["cpd"], R["knn"] = R.cpd_smacof_ci, R.knn_smacof_ci
ok = R.skipped.isna() if "skipped" in R else np.ones(len(R), bool)
R.loc[ok & R.cpd.isna(), ["cpd", "knn"]] = 0.0           # fell apart (< 50 nodes in the largest component)
R.loc[ok & (R.lcc_frac < 0.5), ["cpd", "knn"]] = 0.0
L = []
P = lambda *a: L.append(" ".join(str(x) for x in a))
q1, q3 = lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)


def agg(g):
    return pd.Series(dict(cpd=g.cpd.median(), cpd_q1=q1(g.cpd), cpd_q3=q3(g.cpd), knn=g.knn.median(), knn_q1=q1(g.knn),
                          knn_q3=q3(g.knn), density=g.density.median(), diameter=g.diameter.median(), lcc=g.lcc_frac.median(),
                          hop_mean=g.hop_mean.median(), rng=g["range"].median() if "range" in g else np.nan,
                          nn15=g.nn15_share.median(), emin=g.edge_len_min.median(), n=len(g)))


# ------------------------------------------------------------------ X1 map
X1 = R[(R.exp == "X1") & ok]
MAP = X1.groupby(["ell", "beta"]).apply(agg).reset_index(); MAP.to_csv(OUT / "map.csv", index=False)
P("# X1 map: soft rule, ell x beta, medians over seeds (unit-diameter disk, N = 500)\n")
P("## P1: smallest beta (and its D) with median CPD >= 0.9, per range; best cell per range")
need = []
for e, g in MAP.groupby("ell"):
    g = g.sort_values("beta"); hit = g[g.cpd >= 0.9]
    b = g.loc[g.cpd.idxmax()]
    row = dict(ell=e, beta_needed=hit.beta.min() if len(hit) else np.nan, d_needed=hit.density.iloc[0] if len(hit) else np.nan,
               cpd_best=b.cpd, knn_best=b.knn, d_best=b.density, beta_best=b.beta)
    need.append(row); P(f"ell {e:.3f}: beta_needed {row['beta_needed']}, D_needed {row['d_needed']:.3f}" if len(hit) else
                        f"ell {e:.3f}: never reaches 0.9 (best {b.cpd:.2f} / {b.knn:.2f} at D {b.density:.2f})")
NEED = pd.DataFrame(need); NEED.to_csv(OUT / "needed.csv", index=False)
P("\n## Low D on the soft-RGG curves: is the failure disconnection? per range: first D with median LCC >= 0.5 / = 1.0, CPD and longest hop there")
for e, g in MAP.groupby("ell"):
    g = g.sort_values("density"); c5 = g[g.lcc >= 0.5]; c1 = g[g.lcc >= 0.999]
    if len(c5) and len(c1):
        a, b = c5.iloc[0], c1.iloc[0]
        P(f"ell {e:g}: LCC >= 0.5 from D {a.density:.4f} (CPD {a.cpd:.2f}, hop {a.diameter:.0f}); LCC = 1 from D {b.density:.4f} (CPD {b.cpd:.2f}, hop {b.diameter:.0f}); "
          f"connected cells with CPD < 0.5: {int(((g.lcc >= 0.999) & (g.cpd < 0.5)).sum())} of {int((g.lcc >= 0.999).sum())}")
mono = NEED.dropna(subset=["d_needed"]); P("D_needed non-decreasing with ell:", bool(np.all(np.diff(mono.d_needed.values) >= -1e-9)),
                                            "| ranges reaching 0.9:", mono.ell.min(), "-", mono.ell.max())
P("\n## P1: along the line D ~ 0.1 (cell with D closest to 0.1 per range)")
for e, g in MAP.groupby("ell"):
    c = g.iloc[(g.density - 0.1).abs().argmin()]
    P(f"ell {e:.3f}: D {c.density:.3f}, beta {c.beta}, CPD {c.cpd:.2f}, KNN {c.knn:.2f}, longest hop {c.diameter:.0f}")
P("\nUnreachable cells (D > beta is impossible; here: beta*mean f): none by construction. Cells with CPD = 0 (fell apart):",
  int((MAP.cpd == 0).sum()), "of", len(MAP))

# ------------------------------------------------------------------ X2 curves
X2 = R[(R.exp == "X2") & ok].copy()
X2["rule_id"] = X2.rule + np.where(X2.ell.notna(), " " + X2.ell.astype(str), "")
CUR = X2.groupby(["rule_id", "ratio", "d"]).apply(agg).reset_index(); CUR.to_csv(OUT / "curves.csv", index=False)
P("\n# X2 rules x false-edge ratio, medians of 5 seeds\n")
P("## P2: per rule at ratio 0: D_low (first CPD >= 0.5), D_needed (first CPD >= 0.9), plateau (best CPD / KNN), reachable D range")
for rid, g in CUR[CUR.ratio == 0].groupby("rule_id"):
    g = g.sort_values("d"); lo = g[g.cpd >= 0.5]; hi = g[g.cpd >= 0.9]; b = g.loc[g.cpd.idxmax()]
    P(f"{rid:12s}: D {g.d.min():.3f}-{g.d.max():.2f}; D_low {lo.d.min() if len(lo) else 'never'}; D_needed {hi.d.min() if len(hi) else 'never'}; "
      f"best CPD {b.cpd:.2f} KNN {b.knn:.2f} at D {b.d}; max CPD {g.cpd.max():.2f}")
P("\n## P2: ring (no near neighbours) at mean degree 40-80 (D 0.08-0.16), ratio 0 (medians; n = seeds)")
rg = X2[(X2.rule == "ring") & (X2.ratio == 0) & (X2.d.between(0.08, 0.16))]
tb = rg.groupby("d")[["k_true", "cpd", "knn", "nn15_share", "edge_len_min", "edge_len_q50", "diameter"]].median().round(3); tb["n"] = rg.groupby("d").size()
P(tb.to_string())
P("ring: max share of nodes linked to any of their 15 nearest neighbours over all D:", round(X2[X2.rule == "ring"].nn15_share.max(), 4))
P("false edges only: max median CPD over D:", round(CUR[(CUR.rule_id == "flat") & (CUR.ratio == 0)].cpd.max(), 3))
P("\n## P3: hard RGG vs long-range rules under false edges (median CPD per D)")
for r in (0.1, 0.3):
    h = CUR[(CUR.rule_id == "hard") & (CUR.ratio == r)].set_index("d")
    for rid in ("soft 0.3", "soft 0.5", "soft_tied", "exp"):
        s = CUR[(CUR.rule_id == rid) & (CUR.ratio == r)].set_index("d")
        j = s.join(h, lsuffix="_s", rsuffix="_h", how="inner"); j["dcpd"] = j.cpd_s - j.cpd_h
        w = j[(j.index >= 0.03) & (j.index <= 0.1)]; a = j[j.index >= 0.15]
        P(f"ratio {r}, {rid:10s} - hard: window D 0.03-0.1 mean dCPD {w.dcpd.mean():+.3f} (min {w.dcpd.min():+.2f}, max {w.dcpd.max():+.2f}, "
          f"n {len(w)}); D >= 0.15 mean {a.dcpd.mean():+.3f} (max |.| {a.dcpd.abs().max():.2f}, n {len(a)})")
    P(f"  ratio {r} table (D: hard / soft 0.3 / soft 0.5 / tied / exp):")
    for dd in (0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.13, 0.15, 0.2, 0.3):
        vals = []
        for rid in ("hard", "soft 0.3", "soft 0.5", "soft_tied", "exp"):
            c = CUR[(CUR.rule_id == rid) & (CUR.ratio == r) & np.isclose(CUR.d, dd)]
            vals.append(f"{c.cpd.iloc[0]:.2f}" if len(c) else "  - ")
        P(f"    D {dd}: " + " / ".join(vals))

# ------------------------------------------------------------------ paired mechanism
P("\n## P4: paired drop (CPD at ratio 0 minus CPD at ratio 0.3, same true edges) against range at fixed D")
base = X2[X2.ratio == 0].set_index(["rule_id", "d", "seed"]); noisy = X2[X2.ratio == 0.3].set_index(["rule_id", "d", "seed"])
PR = base[["cpd", "knn", "range", "diameter", "hop_mean", "rule", "ell"]].join(noisy[["cpd", "knn", "diameter"]], rsuffix="_n", how="inner").reset_index()
PR["drop"] = PR.cpd - PR.cpd_n; PR["drop_knn"] = PR.knn - PR.knn_n
PR.to_csv(OUT / "paired.csv", index=False)
for dd in (0.03, 0.05, 0.07, 0.1, 0.15):
    s = PR[np.isclose(PR.d, dd)]
    if not len(s):
        continue
    P(f"D {dd}:")
    for rid, g in s.groupby("rule_id"):
        P(f"   {rid:10s} range {g['range'].median():.3f}  longest hop {g.diameter.median():.0f}  CPD {g.cpd.median():.2f} -> {g.cpd_n.median():.2f}  "
          f"drop {g['drop'].median():.2f} [{q1(g['drop']):.2f}, {q3(g['drop']):.2f}]  n {len(g)}")
    gg = s[s.rule != "flat"]; gr = gg.dropna(subset=["range"])
    if len(gg) > 3:
        md = gg.groupby("rule_id")[["diameter", "drop"]].median(); mdh = md.drop(index="hard", errors="ignore")
        P(f"   rows n {len(gg)} (incl. ring): Spearman(longest hop, drop) {spearmanr(gg.diameter, gg['drop'])[0]:+.2f}; "
          f"without hard RGG {spearmanr(gg[gg.rule != 'hard'].diameter, gg[gg.rule != 'hard']['drop'])[0]:+.2f}; "
          f"rule medians (n {len(md)}) {spearmanr(md.diameter, md['drop'])[0]:+.2f}, without hard {spearmanr(mdh.diameter, mdh['drop'])[0]:+.2f}")
        P(f"   rows with a range (n {len(gr)}, no ring): Spearman(range, drop) {spearmanr(gr['range'], gr['drop'])[0]:+.2f}; "
          f"Spearman(range, longest hop) {spearmanr(gr['range'], gr.diameter)[0]:+.2f}")
P("\n## P4b: paired drop against D per rule (medians; hard RGB annotated with its longest hop distance)")
for rid, g in PR[PR.rule != "flat"].groupby("rule_id"):
    gm = g.groupby("d").agg(drop=("drop", "median"), hop=("diameter", "median"), n=("drop", "size")).reset_index()
    gm = gm[gm.d <= 0.3]
    P(f"   {rid:10s}: " + ", ".join(f"D {r.d:g}: {r.drop:.2f} ({r.hop:.0f} hops, n {r.n})" for r in gm.itertuples()))
P("\n## P3 clause (ii): largest D up to which each rule stays within 0.05 of the hard RGG (ratio 0.3), and the first D where it falls below")
h = CUR[(CUR.rule_id == "hard") & (CUR.ratio == 0.3)].set_index("d")
for rid in ("soft 0.3", "soft 0.5", "soft_tied", "exp", "ring"):
    s = CUR[(CUR.rule_id == rid) & (CUR.ratio == 0.3)].set_index("d"); j = s.join(h, lsuffix="_s", rsuffix="_h", how="inner"); j = j[j.index >= 0.15]
    bad = j[(j.cpd_s - j.cpd_h) < -0.05]
    P(f"   {rid:10s}: n {len(j)} points at D >= 0.15; first D below hard by > 0.05: {bad.index.min() if len(bad) else 'none'}; "
      f"seeds per point min {int(j.n_s.min()) if len(j) else 0}")
P("\n## Seeds per cell at the reachability edge (X2, ratio 0)")
for rid in ("ring", "soft 0.3", "soft 0.5"):
    g = CUR[(CUR.rule_id == rid) & (CUR.ratio == 0)].sort_values("d"); e = g[g.n < 5]
    P(f"   {rid:10s}: cells with < 5 seeds: " + (", ".join(f"D {r.d:g} (n {int(r.n)})" for r in e.itertuples()) if len(e) else "none"))
P("\n## Seed-0 values of the displayed examples (X2 D 0.1 / 0.3, ratio 0; X1 cells i-iii)")
for rid, dd in (("hard", 0.1), ("soft 0.5", 0.3), ("exp", 0.1), ("ring", 0.1), ("flat", 0.1)):
    r = X2[(X2.rule_id == rid) & np.isclose(X2.d, dd) & (X2.ratio == 0) & (X2.seed == 0)].iloc[0]
    P(f"   {rid:10s} D {dd}: seed 0 CPD {r.cpd:.2f} KNN {r.knn:.2f} (median {CUR[(CUR.rule_id == rid) & np.isclose(CUR.d, dd) & (CUR.ratio == 0)].cpd.iloc[0]:.2f})")

# ------------------------------------------------------------------ X3 triangles
X3 = R[(R.exp == "X3") & ok].copy(); X3["rule_id"] = X3.rule + np.where(X3.ell.notna(), " " + X3.ell.astype(str), "")
if len(X3):
    TRI = X3.groupby(["rule_id", "d", "d_false"]).apply(agg).reset_index(); TRI.to_csv(OUT / "tri.csv", index=False)
    P("\n# X3 triangles (medians of 3 seeds): share of cells with CPD >= 0.8, per rule, and at D_true <= 0.2")
    for rid, g in TRI.groupby("rule_id"):
        P(f"{rid:10s}: {(g.cpd >= 0.8).mean():.2f} of {len(g)} cells; D_true <= 0.2: {(g[g.d <= 0.2].cpd >= 0.8).mean():.2f} of {(g.d <= 0.2).sum()}")

P("\nskipped:", R.skipped.value_counts().to_dict() if "skipped" in R else {}, "| rows:", len(R))
(OUT / "analysis.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))
