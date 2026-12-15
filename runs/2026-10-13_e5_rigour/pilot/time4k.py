import sys, json; sys.path.insert(0, "scripts")
import e5_rigour as E
for t in [dict(panel="sweep", geom="sphere", n=4000, kernel="hard", d_true=0.1, d_false=0.0, seed=0)]:
    r = E.run_task(t); r.pop("gd_cac_top", None)
    print(json.dumps({k: r[k] for k in ["key", "time_s", "maxrss_mb", "method_time_s", "cpd_smacof", "cpd_smacof_ci", "or_snr", "gd_snr_hat"]}), flush=True)
