"""Regenerate one e5 graph exactly as scripts/e5_rigour.py run_task does (same crc32 seed, geometry,
hard kernel, uniform false edges, largest component) and reconstruct it with CMDS-initialised SMACOF
("MDS", cpd_smacof_ci). Used for the example thumbnails in Figs 2 and 5."""
import sys, zlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from scipy.sparse.csgraph import shortest_path
import promiscuity.methods as M
from e5_rigour import geometry, key
sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S


def regen(panel, geom, n, d_true, d_false, seed=0):
    t = dict(panel=panel, geom=geom, n=n, kernel="hard", d_true=d_true, d_false=d_false, seed=seed)
    k_ = key(t)
    rng = np.random.default_rng(zlib.crc32(k_.encode()))
    X, Dist, k = geometry(geom, n, rng)
    K, _ = M.hard_graph(Dist, d_true)
    A, m_false = M.add_uniform_false(K, d_false, rng)
    keep = M.largest_cc(A)
    A, X, Dist = A[np.ix_(keep, keep)], X[keep], Dist[np.ix_(keep, keep)]
    H = shortest_path(A.astype(float), directed=False, unweighted=True)
    Y = M.smacof(H, k, seed, init="classical")
    return dict(key=k_, X=X, Dist=Dist, A=A, H=H, Y=Y, Ya=S.align(Y, X), cpd=float(M.cpd(X, Y)),
                n_false=int(m_false), n_lcc=len(A))

