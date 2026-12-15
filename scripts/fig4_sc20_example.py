"""Fig 4 variant 4-D: example i = a graph near the top of the top-20 SC2 range (first: the highest; 25 Nov second look: the second-highest) (David, 25 Nov: "go for the highest scoring
spatial coherence"). Among seed-0 graphs (the example pipeline regenerates seed 0) of the Fig 4 rule set, that is
D_true 0.035, D_false 0 (SC2_top20 0.78, CPD 0.99). Same pipeline and outputs as scripts/fig4_scores_precompute.py,
written to runs/2026-11-25_sc_alternatives/data/ex_i20_*.csv + examples_i20.csv.
  PYTHONPATH=. nice -n 19 .venv/bin/python scripts/fig4_sc20_example.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/figure_options/v2")); sys.path.insert(0, str(ROOT / "scripts"))
import fig4_common as F  # noqa: E402


def align(Y, X):   # as scripts/fig4_scores_precompute.py (not imported: importing it rewrites the 29 Oct files)
    Yc, Xc = Y - Y.mean(0), X - X.mean(0)
    U, s, Vt = np.linalg.svd(Yc.T @ Xc)
    return (s.sum() / (Yc ** 2).sum()) * Yc @ (U @ Vt) + X.mean(0)


OUT = ROOT / "runs/2026-11-25_sc_alternatives/data"; OUT.mkdir(parents=True, exist_ok=True)
EIG = pd.read_csv(ROOT / "runs/2026-11-25_sc_alternatives/eigs.csv.gz")
E = EIG[[f"e{i}" for i in range(1, 21)]].clip(lower=0); EIG["s20"] = (E.e1 + E.e2) / E.sum(axis=1)
cand = EIG[(EIG.key.str.endswith("|0")) & (EIG.n_lcc >= 250) & (EIG.d_true * 499 >= 10)].sort_values("s20")
# David 25 Nov: 1st look the highest (D_true 0.035), 2nd look "slightly lower" (0.07, SC2 0.72), 3rd look "even lower"
# -> D_true 0.42, D_false 0 (SC2 0.52, CPD 0.994, so it does not display as 1.00)
c = cand[cand.key == "phase|disk|500|hard|0.42|0.0|0"].iloc[0]
print("highest seed-0 SC2_top20:", cand.iloc[-1].key, round(cand.iloc[-1].s20, 4), "| used:", c.key, round(c.s20, 4))
R, _, _ = F.load()
z = F.example(R, f"i20_{c.d_true:g}_{c.d_false:g}", round(c.d_true, 4), round(c.d_false, 4))   # cache per graph
X, Y = z["X"], align(z["Y"], z["X"])
pd.DataFrame({"x_true": X[:, 0], "y_true": X[:, 1], "x_rec": Y[:, 0], "y_rec": Y[:, 1]}).to_csv(OUT / "ex_i20_nodes.csv", index=False, float_format="%.6g")
pd.DataFrame({"true_distance": z["kx"], "K": z["ky"]}).to_csv(OUT / "ex_i20_kpairs.csv", index=False, float_format="%.6g")
pd.DataFrame({"rank": np.arange(1, len(z["pos"]) + 1), "share": z["pos"]}).to_csv(OUT / "ex_i20_spectrum.csv", index=False, float_format="%.6g")
row = dict(tag="i", key=str(z["key"]), d_true=c.d_true, d_false=c.d_false, cpd=z["row_cpd"], cpd_recomputed=float(z["cpd"]),
           knn=z["knn"], vp_r2=z["vp"], vp_r2_recomputed=float(z["r2"]), sc2=z["sc2"], top2_recomputed=float(z["top2"]))
assert row["key"] == c.key, (row["key"], c.key)
pd.DataFrame([row]).to_csv(OUT / "examples_i20.csv", index=False, float_format="%.6g")
print(row)
