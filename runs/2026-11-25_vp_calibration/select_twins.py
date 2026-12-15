"""Step 2a (SPEC_vp.md): pick the twin base configs for the injection twins by INPUTS only (no CPD of any mouse graph).
For each sigma in {12, 25} and t in {1, 3, 5}: among seed-0 twin graphs (P0 benchmark, bench/graphs.csv) whose own
simulated whole CPD < 0.5 (failing, so injection has something to rescue), the 3 nearest the uninjected mouse at the
same t in (log10 k, phi). Writes twin_configs.json."""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
d = pd.read_csv(ROOT / "runs/2026-11-25_fig7_inject_prediction/bench/graphs.csv")
mo = d[d.family == "mouse"].assign(t=lambda x: x.key.str.extract(r"t(\d+)$")[0].astype(int)).set_index("t")
tw = d[d.family.str.startswith("twin")].copy()
p = tw.key.str.split("|", expand=True)
tw["f"], tw["mult"], tw["sigma"], tw["seed"], tw["t"] = p[1].astype(float), p[2].astype(float), p[3].astype(float), p[4].astype(int), p[5].astype(int)
out = []
for s in (12.0, 25.0):
    for t in (1, 3, 5):
        c = tw[(tw.sigma == s) & (tw.t == t) & (tw.seed == 0) & (tw.y < 0.5)].copy()
        c["dist"] = np.hypot(np.log10(c.k) - np.log10(mo.loc[t, "k"]), c.phi - mo.loc[t, "phi"])
        for _, r in c.nsmallest(3, "dist").iterrows():
            out.append(dict(sigma=s, f=r.f, mult=r.mult, seed=0, t=t, k=round(r.k, 3), phi=round(r.phi, 4), y_sim=round(r.y, 4),
                            dist=round(r.dist, 4), mouse_k=round(mo.loc[t, "k"], 3), mouse_phi=round(mo.loc[t, "phi"], 4)))
json.dump(out, open(Path(__file__).parent / "twin_configs.json", "w"), indent=1)
print(pd.DataFrame(out).to_string())
