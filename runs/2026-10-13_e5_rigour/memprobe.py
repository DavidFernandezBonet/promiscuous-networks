"""Peak-memory probe for one e5 task (02:15 OOM investigation). Usage: memprobe.py <panel> <n> <d_true> <d_false> <strnd 0/1>"""
import os, sys, resource, time, threading
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, "scripts"); import importlib.util as u
s = u.spec_from_file_location("e", "scripts/e5_rigour.py"); e = u.module_from_spec(s); s.loader.exec_module(e)
panel, n, dt, df, st = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
if not st: e.want_strnd = lambda t: False
t = dict(panel=panel, geom="disk", n=n, kernel="hard", d_true=dt, d_false=df, seed=0)
t0 = time.time(); row = e.run_task(t)
print(panel, n, dt, df, "strnd", st, "peakRSS_GB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), "s", round(time.time() - t0), "err", row.get("error", "")[-200:])
