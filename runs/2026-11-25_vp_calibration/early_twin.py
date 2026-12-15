"""Early readout (25 Nov): the pre-registered secondary rule VP x C_twin (SPEC_vp.md), scored as soon as the injection
twins finish, before the benchmark. Same functions as score_vp.py; refuses to run if SPEC_vp.md changed. The primary
(chosen score x C_all) is reported by score_vp.py.

Run: .venv/bin/python runs/2026-11-25_vp_calibration/early_twin.py
"""
import hashlib, sys
import numpy as np, pandas as pd
import score_vp as S

if hashlib.sha256((S.HERE / "SPEC_vp.md").read_bytes()).hexdigest() != S.SHA:
    sys.exit("SPEC_vp.md changed since freeze; refusing")
t = pd.read_json(S.HERE / "twin_inject.jsonl", lines=True)
st = pd.concat([pd.read_json(S.ROOT / "runs/2026-10-19_confirm" / f, lines=True).assign(kind=k)
                for k, f in (("legacy", "r3b_inject.jsonl"), ("knn", "r3_inject.jsonl"))])[["kind", "t", "m", "cpd_whole"]]
sc = pd.read_json(S.INJ / "scores_inputs.jsonl", lines=True)
pr = pd.read_csv(S.INJ / "inject_predictions.csv").rename(columns={"scheme": "kind"})[["kind", "t", "m", "p_cbarC"]]
mo = sc[sc.kind != "plain"].merge(st, on=["kind", "t", "m"]).merge(pr, on=["kind", "t", "m"])
pl = sc[sc.kind == "plain"].copy()
iso = S.fit(t, "vp", S.TWI)
mo["p_twin"] = S.predict(iso, mo, "vp")
pl["p_twin"] = S.predict(iso, pl, "vp")
L = ["# Early readout: VP x C_twin (secondary rule, SPEC_vp.md)", "",
     f"Injection twins: {len(t)} graphs ({t.family.value_counts().to_dict()}).", ""]
rows = []
for col, name in (("p_twin", "VP x C_twin"), ("p_cbarC", "cbarC (for comparison)")):
    r = dict(rule=name)
    for kind, tag in (("legacy", "T1 R3b"), ("knn", "T2 R3")):
        x = S.m_test(mo[mo.kind == kind], col)
        r[f"{tag} pass"] = x["pass"]
        for tt in (1, 3, 5):
            r[f"{tag} t={tt}"] = x[f"t={tt} m* obs/pred"] + f" ({x[f't={tt} ratio']})"
        r[f"{tag} MAE"] = round(float(np.abs(mo[mo.kind == kind][col] - mo[mo.kind == kind].cpd_whole).mean()), 3)
    rows.append(r)
L += [pd.DataFrame(rows).T.to_markdown(), ""]
cen = {r["t"]: r for r in pd.read_json(S.ROOT / "runs/2026-10-15_mouse/census/results.jsonl", lines=True).to_dict("records")}
pl["cpd_whole"] = [float((cen[x]["n_lcc"] / cen[x]["n"] >= .5) * (cen[x].get("lcc_cpd_smacof_ci") or 0)) for x in pl.t]
L.append(f"Plain mouse calls: {int(((pl.p_twin >= .5) == (pl.cpd_whole >= .5)).sum())}/8")
L += ["", mo[["kind", "t", "m", "cpd_whole", "vp", "p_twin", "p_cbarC"]].round(3).to_markdown(index=False)]
(S.HERE / "early_twin.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
