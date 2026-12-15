"""Technique-agnostic knob model (runplan_2026-10-14_knobs, K1).

A diffusion-based proximity experiment, reduced to graph level. Unit sample L = 1 (square), N nodes, so the node density
is N. Every node releases Q molecules that spread as a 2D Gaussian of per-axis width sigma = sqrt(2 D t) and are
captured by the other nodes. Plus a floor: Phi molecules per node that land on a uniformly random node (ambient
barcodes, leakage, chimeras). Per unordered pair the interaction count is Poisson(lam(d)),

    lam(d) = Q exp(-d^2 / 2 sigma^2) / (2 pi sigma^2 N)  +  Phi / N,

and the pair is an edge if the count is >= 1: p(d) = 1 - exp(-lam(d)). Molecules that land outside the sample are lost.

Knobs (all dimensionless): ell = sigma / L (range; ell ~ sqrt(t)), Q (release x depth), Phi (floor), N.
Floor models (the physics is unknown, so every conclusion is stated for both):
  'fixed'   Phi(ell) = Phi0                          (ambient, independent of diffusion time)
  'growing' Phi(ell) = Phi0 (ell / ell0)^2           (leakage that grows linearly with t)

`moments` gives the graph-level quantities of the guideline (k, g, floor share phi, local edge length) without
sampling. `sample_graph` draws the graph on given positions."""
import numpy as np
from scipy.spatial.distance import squareform


def lam_local(d, ell, Q, N):
    return Q * np.exp(-(d**2) / (2 * ell**2)) / (2 * np.pi * ell**2 * N)


def edge_prob(d, ell, Q, Phi, N):
    lam = lam_local(d, ell, Q, N) + Phi / N
    return 1 - np.exp(-lam)


def floor_phi(ell, Phi0, model, ell0=0.12):
    """Floor molecules per node at range ell under a floor model."""
    if model == "fixed":
        return Phi0
    if model == "growing":
        return Phi0 * (ell / ell0) ** 2
    raise ValueError(model)


def moments(ell, Q, Phi, N, n_mc=400_000, seed=0):
    """Expected mean degree k, edge cosine g (square, centred half-wave mode, weakest axis), floor share of edges phi,
    and rms length of local edges, by Monte Carlo over random node pairs (unit square). SNR = sqrt(k) g / 2."""
    rng = np.random.default_rng(seed)
    xi, xj = rng.random((2, n_mc, 2))
    d = np.hypot(*(xi - xj).T)
    lam_l = lam_local(d, ell, Q, N)
    lam_f = Phi / N
    p = 1 - np.exp(-(lam_l + lam_f))
    pbar = p.mean()
    k = (N - 1) * pbar
    if pbar <= 0:
        return dict(k=0.0, g=0.0, phi=0.0, r_edge=np.nan, snr=0.0, pbar=0.0)
    gax = [(p * 2 * np.cos(np.pi * xi[:, a]) * np.cos(np.pi * xj[:, a])).sum() / p.sum() for a in range(2)]
    g = float(min(gax))
    tot = np.maximum(lam_l + lam_f, 1e-300)
    share_f = (p * lam_f / tot).sum() / p.sum()
    pl = p * lam_l / tot  # local share of each pair's edge probability
    r_edge = float(np.sqrt((pl * d**2).sum() / pl.sum()))
    return dict(k=float(k), g=g, phi=float(share_f), r_edge=r_edge, snr=float(np.sqrt(k) * g / 2), pbar=float(pbar))


def sample_graph(Dist, ell, Q, Phi, N, rng, return_mask=False):
    """Draw the graph on a precomputed distance matrix. Returns (A uint8, floor-edge share, edge lengths), plus the
    symmetric floor-edge mask (uint8) if return_mask. The RNG calls are the same either way."""
    iu = np.triu_indices(len(Dist), 1)
    d = Dist[iu]
    lam_l = lam_local(d, ell, Q, N)
    lam_f = Phi / N
    keep = rng.random(len(d)) < 1 - np.exp(-(lam_l + lam_f))
    # attribute each edge to local or floor in proportion to the rates (for the realised floor share)
    is_floor = keep & (rng.random(len(d)) < lam_f / np.maximum(lam_l + lam_f, 1e-300))
    A = squareform(keep.astype(np.uint8))
    out = (A, float(is_floor.sum() / max(keep.sum(), 1)), d[keep])
    return out + (squareform(is_floor.astype(np.uint8)),) if return_mask else out
