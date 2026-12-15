"""Step 1 (SPEC_vp.md): regenerate the P0 predictor-benchmark graphs (scripts/benchmark_build.py, same seeds; as
runs/2026-11-25_fig7_inject_prediction/bench_meanhop.py) and add the viewpoint score VP and its ideal-graph reference
VP_ref (vp_lib). The true positions reach graph_features through a module global set by a wrapped
promiscuity.methods.sample_geometry (range, knobs), the twin job wrapper (mouse positions), and wrapped loaders (real).
graph_features is otherwise unchanged, so k and lcc_frac must reproduce the earlier graphs.csv (regen_ok).

Run: nice -n 19 .venv/bin/python runs/2026-11-25_vp_calibration/bench_vp.py --jobs 48
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_build as BB  # noqa: E402
import promiscuity.methods as M  # noqa: E402
import vp_lib as V  # noqa: E402

_STATE = {"X": None, "memo": (None, None)}

_sg = M.sample_geometry


def sample_geometry(geom, n, rng):
    X, Dist, k = _sg(geom, n, rng)
    _STATE["X"] = X
    return X, Dist, k


M.sample_geometry = sample_geometry

_orig = BB.graph_features


def graph_features(A, floor_mask=None, seed=0):
    f = _orig(A, floor_mask, seed)
    if _STATE["memo"][0] is A:  # regen_range calls graph_features twice on the same A (A3 tails)
        f.update(_STATE["memo"][1]); return f
    X = _STATE["X"]
    v, nl = V.vp(A, X)
    extra = dict(vp=v, vp_n_lcc=nl, vp_ref=V.vp_ref(X, f["k"]))
    _STATE["memo"] = (A, extra)
    f.update(extra)
    return f


BB.graph_features = graph_features


def regen_range(r):
    return _regen_range(r)


def regen_knobs(r):
    return _regen_knobs(r)


def regen_twin(*a):
    _STATE["X"] = a[2]
    return _regen_twin(*a)


_regen_range, _regen_knobs, _regen_twin = BB.regen_range, BB.regen_knobs, BB.regen_twin

import mouse_census as MC  # noqa: E402


def _wrap_load(fn):
    def g(*a, **k):
        X, B = fn(*a, **k)
        _STATE["X"] = X
        return X, B
    return g


MC.load = _wrap_load(MC.load)

if __name__ == "__main__":
    import bench_vp as me  # pickle by module name, not __main__
    BB.regen_range, BB.regen_knobs, BB.regen_twin = me.regen_range, me.regen_knobs, me.regen_twin
    out = Path(__file__).resolve().parent / "bench"
    sys.argv = [sys.argv[0], "--out", str(out), "--families", "range", "knobs", "twins", "real"] + sys.argv[1:]
    BB.main()
