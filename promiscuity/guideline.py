"""The range/degree guideline as code (runplan_2026-10-14, B3 + E3).

Two parts:
1. The detection-SNR law (block A, `runs/2026-10-14_range_map/FINDINGS.md`): for a single distance-decaying kernel,
   CPD = F(SNR), SNR = sqrt(k) g / 2, with F a logistic in SNR fitted on square N = 500 and predicting every other block
   to median |error| 0.04. Local accuracy (KNN) follows SNR / sqrt(N / 500) instead.
2. Shared-bead projection theory (B3, notes/theory_projection_2026-10-14.md): what a bead-capture experiment
   (cells, beads, captures per cell, floor share, capture width) gives after projecting at "shared beads >= t":
   mean degree, true-edge degree, floor share and the guideline SNR, per threshold.
"""
import numpy as np
from scipy.stats import poisson

# block A fits (digest.txt: "Held-out prediction"), x = oracle detection SNR
F_CPD_SMACOF = dict(s0=0.81, h=4.37, c=0.92)
F_KNN_SMACOF = dict(s0=1.53, h=2.10, c=0.85)  # x = SNR * sqrt(500 / N)


def logistic(x, s0, h, c):
    return c / (1 + (np.maximum(x, 1e-9) / s0) ** (-h))


def snr(k, g, p=0.0):
    """Detection SNR of a graph with mean degree k, signal fraction g and edge density p (T1 §4)."""
    return np.sqrt(k) * g / (2 * np.sqrt(1 - p))


def predict_single_kernel(k, g, n, p=0.0):
    """Predicted (CPD, KNN) of SMACOF-ci for a single distance-decaying kernel (block A law)."""
    s = snr(k, g, p)
    return logistic(s, **F_CPD_SMACOF), logistic(s * np.sqrt(500 / n), **F_KNN_SMACOF)


def required_degree(g, target_snr=0.85):
    """Mean degree needed for SNR = target (0.85: CPD = 0.5 breakdown; 2: CPD ~ 0.9)."""
    return (2 * target_snr / g) ** 2


# ---------- shared-bead projection (B3) ----------

def local_capture_profile(L_local, sigma, rho_b, rmax_sig=4.0, grid=401):
    """Capture probability p(d) = min(1, a exp(-d^2 / 2 sigma^2)) for d < rmax_sig * sigma, with a solved so that
    rho_b * integral p = L_local (expected local captures per cell). The min(1, .) is the saturation a real cell hits
    when it wants more local captures than there are beads nearby (the twin samples without replacement)."""
    R = rmax_sig * sigma
    d = np.linspace(0, R, grid)
    K = np.exp(-d**2 / (2 * sigma**2))
    area = lambda p: rho_b * np.trapezoid(2 * np.pi * d * p, d)
    lo, hi = 1e-6, 1e9
    if area(np.ones_like(d)) <= L_local:  # every bead within R is captured
        return d, np.ones_like(d), True
    for _ in range(200):
        a = np.sqrt(lo * hi)
        lo, hi = (a, hi) if area(np.minimum(1, a * K)) < L_local else (lo, a)
    return d, np.minimum(1, a * K), a * K[0] > 1


def shared_local(r, d, p, rho_b, n=161):
    """Expected number of beads captured locally by both of two cells at distance r: rho_b * int p(|x|) p(|x - r|)."""
    R = d[-1]
    xs = np.linspace(-R, R, n)
    Xg, Yg = np.meshgrid(xs, xs)
    p1 = np.interp(np.hypot(Xg, Yg), d, p, right=0)
    out = []
    for ri in np.atleast_1d(r):
        p2 = np.interp(np.hypot(Xg - ri, Yg), d, p, right=0)
        out.append(rho_b * (p1 * p2).sum() * (xs[1] - xs[0]) ** 2)
    return np.array(out)


def projection_theory(n_cells, rho_c, n_beads, rho_b, links, floor_share, sigma, kappa, ts=range(1, 11), links_cv=0.0):
    """Expected mean degree k(t), true-edge degree k_true(t), floor share and SNR after projecting at shared >= t.

    Shared beads of a pair at distance r ~ Poisson(lam_local(r) + lam_floor):
      lam_floor = L_i L_j kappa (1 - (1 - f)^2) / n_beads  (floor-floor and floor-local coincidences; kappa = E[w^2]/E[w]^2
                  of bead sizes, because floor captures pick beads in proportion to their size);
      lam_local(r) = shared_local(r) for the local captures (L (1 - f) per cell, saturating Gaussian of width sigma).
    True edges: pairs within 2 * 4 sigma (local captures can overlap); k_true(t) = rho_c int 2 pi r P(edge | r) dr.
    Floor edges: all other pairs, k_floor(t) = (n - 1) E_ij P(Poisson(lam_floor_ij) >= t), averaged over a lognormal
    spread of L with coefficient of variation links_cv.
    """
    Ll = links * (1 - floor_share)
    d, p, sat = local_capture_profile(Ll, sigma, rho_b)
    rr = np.linspace(0, 2 * d[-1], 80)
    lam_loc = shared_local(rr, d, p, rho_b)
    lam_f0 = links**2 * kappa * (1 - (1 - floor_share) ** 2) / n_beads
    rng = np.random.default_rng(0)
    if links_cv > 0:
        s2 = np.log(1 + links_cv**2)
        m = rng.lognormal(-s2 / 2, np.sqrt(s2), (2, 4000))
        lam_pairs = lam_f0 * m[0] * m[1]
    else:
        lam_pairs = np.array([lam_f0])
    rows = []
    for t in ts:
        p_edge = poisson.sf(t - 1, lam_loc + lam_f0)
        k_true = rho_c * np.trapezoid(2 * np.pi * rr * p_edge, rr)
        k_floor = (n_cells - 1) * poisson.sf(t - 1, lam_pairs).mean()
        k = k_true + k_floor
        rows.append(dict(t=t, k=k, k_true=k_true, k_floor=k_floor, floor_share=k_floor / max(k, 1e-12),
                         snr=k_true / (2 * np.sqrt(max(k, 1e-12))), saturated=bool(sat)))
    return rows


# ---------- predictor with a floor (E2, runs/2026-10-16_prediction/FINDINGS.md) ----------
# Fitted on the sigma = 25 um mouse twins only: a graph with any appreciable floor (distance-independent) edges needs
# SNR / (1 + A) at the block-A breakdown, i.e. SNR* ~ 0.81 * (1 + A) ~ 7 instead of 0.81. Tested on sigma = 12 um twins
# (98% works/fails correct), the real mouse thresholds (8/8) and the legacy augmentation set (92.5%).
FLOOR_A, FLOOR_PHI0 = 7.71, 0.0005


# v4 (recommended when the graph is at hand): the floor's damage grows with the hop diameter D of the graph, because
# a shortcut matters more the more hops it skips (A3c: a 0.3% floor halves CPD at D ~ 9, a 10% floor is tolerated at
# D ~ 5). SNR_eff = SNR / (1 + a phi D^gamma). Fitted on sigma = 25 twins + A1 + A3/A3b/A3c floor graphs; tested on
# sigma = 12 twins (97%), real mouse (8/8), augmentation (91%).
FLOOR_V4_A, FLOOR_V4_GAMMA = 0.254, 2.94


def predict_cpd(snr_value, floor_share, lcc_ok=True, diameter=None):
    """Whole-sample CPD (SMACOF-ci) from the guideline SNR, the floor share of edges and whether the largest
    component holds >= 50% of cells (graph-only proxy: mean degree >= 4.5). With the hop diameter of the largest
    component (graph-only), the v4 penalty is used; without it, the v1 step penalty (twin-fitted; too harsh for dense
    graphs with a tiny floor)."""
    phi = np.asarray(floor_share, float)
    if diameter is not None:
        pen = 1 + FLOOR_V4_A * phi * np.power(np.maximum(np.asarray(diameter, float), 1.0), FLOOR_V4_GAMMA)
    else:
        pen = 1 + FLOOR_A * phi / (phi + FLOOR_PHI0)
    return logistic(np.asarray(snr_value, float) / pen, **F_CPD_SMACOF) * np.asarray(lcc_ok, float)


def predict_projection(n_cells, rho_c, n_beads, rho_b, links, floor_share, sigma, kappa, links_cv=0.0, ts=range(1, 11)):
    """Calculator for a bead-capture experiment: per threshold t, the theory's k, floor share, SNR and predicted
    whole-sample CPD. Units only need to be consistent (e.g. um for sigma and um^-2 for the densities)."""
    rows = projection_theory(n_cells, rho_c, n_beads, rho_b, links, floor_share, sigma, kappa, ts, links_cv)
    for r in rows:
        r["pred_cpd"] = float(predict_cpd(r["snr"], r["floor_share"], r["k"] >= 4.5))
    return rows


# ---------- knob-level predictor (K3, runplan_2026-10-14_knobs) ----------
# Frozen 2026-10-14 in runs/2026-10-14_knobs_sweep/SPEC.md before the held-out sweep. Registry: knowledge/predictors.md.
# Penalty c2 (compression): 1 + a (C - 1)^b, C = D0 / D, constants from the P0 benchmark (all simulated families).
# Diameter model dm1 (fitted on runs/2026-10-14_knobs_pilot, scripts/knob_diameter_fit.py, form g4):
#   D0 = max(1 + a0 sqrt(2) / R, 1 + ln N / ln k_l) (1 + c0 / k_l),  R = ell sqrt(2 ln(1 + k_l))
#   D  = min(D0, d0 + d1 ln N / ln(1 + k_f (1 + k_l)))    (k_f > 0)
C2_A, C2_B = 0.890, 1.410
DM1 = dict(a0=0.8096, c0=2.9041, d0=0.1609, d1=2.77)


def knob_diameters(ell, k, phi, n):
    """Modelled hop diameters (D0 without floor, D with floor) from knob-level closed forms (unit square)."""
    k, phi, ell = np.asarray(k, float), np.asarray(phi, float), np.asarray(ell, float)
    kl = np.maximum(k * (1 - phi), 1.01)
    kf = k * phi
    R = ell * np.sqrt(2 * np.log1p(kl))
    D0 = np.maximum(1 + DM1["a0"] * np.sqrt(2) / R, 1 + np.log(n) / np.log(kl)) * (1 + DM1["c0"] / kl)
    with np.errstate(divide="ignore"):
        sw = DM1["d0"] + DM1["d1"] * np.log(n) / np.log1p(kf * (1 + kl))
    D = np.where(kf > 0, np.minimum(D0, sw), D0)
    return D0, D


def predict_knob(ell, Q, Phi, n):
    """Predicted whole-sample CPD (SMACOF-ci) of the generic knob model (promiscuity/knobs.py) at range ell = sigma / L,
    molecules per node Q, floor molecules per node Phi, N nodes: c2 penalty with dm1 diameters. Returns (cpd, info)."""
    from promiscuity import knobs as K
    m = K.moments(ell, Q, Phi, n)
    D0, D = knob_diameters(ell, m["k"], m["phi"], n)
    C = max(float(D0 / max(D, 1.0)), 1.0)
    pen = 1 + C2_A * (C - 1) ** C2_B
    cpd = float(logistic(m["snr"] / pen, **F_CPD_SMACOF) * (m["k"] >= 4.5))
    return cpd, dict(m, D0=float(D0), D=float(D), C=C, penalty=pen)
