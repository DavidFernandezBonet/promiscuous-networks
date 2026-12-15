"""E4 mixture refit (audit F1, notes/fig6_audit_2026-10-12.md).

Legacy model (edge_density_mixture_model.py of the authors' earlier pipeline, not included):
    edge length d ~ pi * Rayleigh(sigma) + (1 - pi) * f_all(d),
f_all = empirical all-pairs distance density of the ground-truth positions (i.e. false edges are uniformly
random cell pairs). Binned multinomial MLE. Legacy used 100 bins over [0, d_max] (bin width 28-32 um ~ sigma),
the Rayleigh pdf at bin centres, bounds pi in [0.01, 0.99], sigma >= bin width -> pi and sigma pin at bounds.

Refit: ~2 um bins, bin-integrated Rayleigh CDF (truncated to [0, d_max]), pi in [0, 1], sigma in [0.5, d_max].
Also: (a) re-run of the legacy fit (check that we reproduce the legacy CSV); (b) Hessian standard errors;
(c) goodness of fit: KS distance mixture vs observed ECDF, total-variation distance, tail-shape test of the
false component (observed / all-pairs density ratio beyond the Rayleigh range, which must be flat if false
edges are uniform random pairs), a 3-component model (two Rayleighs + all-pairs) and the hub concentration of
long edges vs uniform random pairs.

Run: OMP_NUM_THREADS=4 .venv/bin/python scripts/e4_mixture_refit.py --out runs/2026-10-12_e4_mixture_refit
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "4")

import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import pdist
from scipy.stats import rayleigh

REPO = Path(__file__).resolve().parents[1]
BUNDLE = REPO / "legacy_data/fig6_bundle/results"  # outputs of the authors' earlier pipeline (not included)
POS = {
    "mouse": (REPO / "legacy_data/fig6_bundle/data/slidetag_data/ground_truth_nov2024_update_data_new_indices/"
              "mouseembryo_original_positions.csv", "node_ID"),
}
LEGACY_COLS = ["threshold", "n_edges", "pi_true", "pi_false", "sigma_rayleigh", "n_true_edges", "n_false_edges",
               "true_edge_density", "false_edge_density", "total_edge_density", "neg_log_likelihood", "AIC", "BIC"]


def load(ds, thr):
    f, col = POS[ds]
    P = pd.read_csv(f)
    ids = P[col].to_numpy()
    X = P[["x", "y"]].to_numpy(float)
    idx = pd.Series(np.arange(len(ids)), index=ids)
    E = pd.read_csv(BUNDLE / f"unipartite_edge_lists_{ds}/unipartite_edge_list_beads_ge_{thr}.csv")
    m = E.source.isin(idx.index) & E.target.isin(idx.index)
    E = E[m]
    s, t = idx[E.source].to_numpy(), idx[E.target].to_numpy()
    return X, s, t


# ---------------------------------------------------------------- legacy fit (exact copy of the logic)
def fit_legacy(el, all_d, n_bins=100):
    d_max = all_d.max()
    edges = np.linspace(0, d_max, n_bins + 1)
    bw = edges[1] - edges[0]
    c = 0.5 * (edges[:-1] + edges[1:])
    n, _ = np.histogram(el, bins=edges)
    fc, _ = np.histogram(all_d, bins=edges)
    ff = fc / (fc.sum() * bw)

    def nll(p):
        mix = p[0] * rayleigh.pdf(c, scale=p[1]) + (1 - p[0]) * ff
        return -np.sum(n * np.log(np.maximum(mix, 1e-300)))

    best = None
    for pi0 in [0.2, 0.5, 0.8]:
        for s0 in [np.percentile(el, 10), np.percentile(el, 25), np.median(el)]:
            r = minimize(nll, [pi0, s0], method="L-BFGS-B", bounds=[(0.01, 0.99), (bw, d_max)])
            if best is None or r.fun < best.fun:
                best = r
    return dict(pi=best.x[0], sigma=best.x[1], nll=best.fun, bw=bw)


# ---------------------------------------------------------------- refit
class Binned:
    def __init__(self, el, all_d, bw=2.0):
        self.d_max = all_d.max()
        nb = int(np.ceil(self.d_max / bw))
        self.edges = np.linspace(0, self.d_max, nb + 1)
        self.bw = self.edges[1] - self.edges[0]
        self.n, _ = np.histogram(el, bins=self.edges)
        fc, _ = np.histogram(all_d, bins=self.edges)
        self.q = fc / fc.sum()                       # all-pairs bin probabilities
        self.N = self.n.sum()

    def ray_mass(self, s):
        F = rayleigh.cdf(self.edges, scale=s)
        return np.diff(F) / F[-1]                     # truncated to [0, d_max]

    def probs(self, w, sig):
        """w: weights of Rayleigh components (len k), remainder -> all-pairs."""
        p = (1 - sum(w)) * self.q
        for wi, si in zip(w, sig):
            p = p + wi * self.ray_mass(si)
        return p

    def nll(self, w, sig):
        p = self.probs(w, sig)
        m = self.n > 0
        return -np.sum(self.n[m] * np.log(np.maximum(p[m], 1e-300)))


def fit2(B, el):
    def f(x):
        return B.nll([x[0]], [x[1]])

    best = None
    for pi0 in [0.05, 0.3, 0.6, 0.9]:
        for s0 in [np.percentile(el, 5), np.percentile(el, 10), np.percentile(el, 25), np.median(el)]:
            r = minimize(f, [pi0, max(s0, 1.0)], method="L-BFGS-B", bounds=[(0.0, 1.0), (0.5, B.d_max)])
            if best is None or r.fun < best.fun:
                best = r
    pi, s = best.x
    # Hessian SE (numerical, interior only)
    se_pi = se_s = np.nan
    if 1e-4 < pi < 1 - 1e-4:
        h = np.array([1e-5, 1e-3 * s])
        H = np.zeros((2, 2))
        x0 = best.x
        for i in range(2):
            for j in range(2):
                ei, ej = np.eye(2)[i] * h[i], np.eye(2)[j] * h[j]
                H[i, j] = (f(x0 + ei + ej) - f(x0 + ei - ej) - f(x0 - ei + ej) + f(x0 - ei - ej)) / (4 * h[i] * h[j])
        try:
            C = np.linalg.inv(H)
            se_pi, se_s = np.sqrt(np.maximum(np.diag(C), 0))
        except np.linalg.LinAlgError:
            pass
    return dict(pi=pi, sigma=s, nll=best.fun, se_pi=se_pi, se_sigma=se_s)


def fit3(B, el, f2):
    """pi1 Rayleigh(s1) + pi2 Rayleigh(s2) + (1-pi1-pi2) all-pairs, s2 > s1 (softmax weights)."""
    def unpack(x):
        e = np.exp(np.r_[x[:2], 0.0])
        w = e / e.sum()
        s1 = np.exp(x[2]); s2 = s1 + np.exp(x[3])
        return w, s1, s2

    def f(x):
        w, s1, s2 = unpack(x)
        return B.nll(w[:2], [s1, s2])

    best = None
    s0 = f2["sigma"]
    for a, b in [(0.6, 0.2), (0.3, 0.3), (0.1, 0.5), (0.45, 0.45)]:
        for k2 in [2.0, 4.0, 8.0]:
            x0 = [np.log(a / (1 - a - b)), np.log(b / (1 - a - b)), np.log(s0), np.log(s0 * (k2 - 1))]
            r = minimize(f, x0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-3))
            if best is None or r.fun < best.fun:
                best = r
    w, s1, s2 = unpack(best.x)
    return dict(pi1=w[0], pi2=w[1], pi_false=w[2], sigma1=s1, sigma2=s2, nll=best.fun)


def gof(B, w, sig):
    p = B.probs(w, sig)
    cdf_m = np.r_[0, np.cumsum(p)]
    cdf_o = np.r_[0, np.cumsum(B.n)] / B.N
    i = np.argmax(np.abs(cdf_o - cdf_m))
    tv = 0.5 * np.abs(B.n / B.N - p).sum()
    return dict(ks=float(np.abs(cdf_o - cdf_m)[i]), ks_at_um=float(B.edges[i]), tv=float(tv))


def tail_test(B, sigma, el, all_d, n_sig=5.0):
    """False edges = uniform random pairs  =>  for d > L (Rayleigh mass ~0) the observed length density is
    proportional to the all-pairs density. Report KS between the two conditional tails, and the slope of the
    log(obs/all-pairs) density ratio vs d (flat = uniform)."""
    L = n_sig * sigma
    to = np.sort(el[el > L]); ta = all_d[all_d > L]
    out = dict(tail_L_um=L, n_tail=int(len(to)), frac_tail=len(to) / len(el))
    if len(to) < 50:
        return out
    # KS on conditional CDFs, evaluated on the binned grid (2 um)
    edges = B.edges[B.edges >= L]
    co = np.searchsorted(to, edges, side="right") / len(to)
    ha, _ = np.histogram(ta, bins=edges)
    ca = np.r_[0, np.cumsum(ha)] / ha.sum()
    out["tail_ks"] = float(np.max(np.abs(co - ca)))
    out["tail_median_obs_um"] = float(np.median(to))
    out["tail_median_allpairs_um"] = float(np.median(ta))
    # density ratio in coarse bins (100 um), weighted LS slope of log ratio
    cb = np.arange(L, B.d_max + 100, 100.0)
    ho, _ = np.histogram(to, bins=cb); ha2, _ = np.histogram(ta, bins=cb)
    m = (ho >= 10) & (ha2 > 0)
    if m.sum() >= 3:
        x = 0.5 * (cb[:-1] + cb[1:])[m]
        y = np.log((ho[m] / ho.sum()) / (ha2[m] / ha2.sum()))
        wts = ho[m]
        A = np.vstack([x, np.ones_like(x)]).T * np.sqrt(wts)[:, None]
        slope = np.linalg.lstsq(A, y * np.sqrt(wts), rcond=None)[0][0]
        out["tail_logratio_slope_per_mm"] = float(slope * 1000)
        # ratio of density ratio at first vs last populated coarse bin
        out["tail_ratio_near_over_far"] = float(np.exp(y[0] - y[-1]))
    return out


def hub_test(X, s, t, el, L, rng, n_rep=5):
    """Share of long edges (d > L) incident to the top-1% degree nodes (by long-edge degree), vs the same
    statistic for the same number of uniform random pairs with d > L."""
    m = el > L
    n_long = int(m.sum())
    if n_long < 50:
        return dict()
    N = len(X)
    k = max(1, int(round(0.01 * N)))

    def top_share(a, b):
        deg = np.bincount(np.r_[a, b], minlength=N)
        return np.sort(deg)[::-1][:k].sum() / (2 * len(a))

    obs = top_share(s[m], t[m])
    null = []
    for _ in range(n_rep):
        aa, bb = [], []
        need = n_long
        while need > 0:
            a = rng.integers(0, N, 3 * need + 100); b = rng.integers(0, N, 3 * need + 100)
            ok = (a != b) & (np.hypot(*(X[a] - X[b]).T) > L)
            a, b = a[ok][:need], b[ok][:need]
            aa.append(a); bb.append(b); need -= len(a)
        null.append(top_share(np.concatenate(aa), np.concatenate(bb)))
    return dict(hub_top1pct_share=float(obs), hub_top1pct_share_null=float(np.mean(null)))


def plot(out, datasets, lo, hi):
    """Observed vs fitted edge-length density per threshold (log y), 2- and 3-component fits."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for ds in datasets:
        fig, axes = plt.subplots(2, 5, figsize=(17, 6.5), sharex=True)
        for ax, thr in zip(axes.ravel(), range(lo, hi + 1)):
            z = np.load(out / f"hist_{ds}_{thr}.npz")
            e, n = z["edges"], z["n"]
            # 10-um display bins
            k = max(1, int(round(10 / (e[1] - e[0]))))
            m = (len(n) // k) * k
            c = 0.5 * (e[:m:k] + e[k:m + 1:k])
            N = n.sum()
            agg = lambda v: v[:m].reshape(-1, k).sum(1)
            ax.semilogy(c, agg(n) / N, ".", ms=2, color="0.3", label="observed")
            ax.semilogy(c, agg(z["p2"]), "-", lw=1, color="tab:red", label="Rayleigh + all-pairs")
            ax.semilogy(c, agg(z["p3"]), "--", lw=1, color="tab:blue", label="2 Rayleigh + all-pairs")
            ax.set_title(f"{ds} k>={thr}", fontsize=9)
            ax.set_ylim(max(1e-7, 0.3 / N), None)
        axes[0, 0].legend(fontsize=7, frameon=False)
        for ax in axes[1]:
            ax.set_xlabel("edge length (um)")
        fig.tight_layout()
        fig.savefig(out / f"fits_{ds}.png", dpi=110)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--out", default="runs/2026-10-12_e4_mixture_refit")
    ap.add_argument("--datasets", default="mouse")
    ap.add_argument("--thresholds", default="1-10")
    ap.add_argument("--bw", type=float, default=2.0)
    a = ap.parse_args()
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = map(int, a.thresholds.split("-"))
    if a.plot_only:
        plot(out, a.datasets.split(","), lo, hi)
        return
    rng = np.random.default_rng(0)
    for ds in a.datasets.split(","):
        rows, diag = [], []
        X0 = None
        for thr in range(lo, hi + 1):
            t0 = time.time()
            X, s, t = load(ds, thr)
            if X0 is None:
                X0 = X
                all_d = pdist(X)
                Npairs = len(all_d)
            el = np.hypot(*(X[s] - X[t]).T)
            E = len(el)
            leg = fit_legacy(el, all_d)
            B = Binned(el, all_d, a.bw)
            f2 = fit2(B, el)
            f3 = fit3(B, el, f2)
            g2 = gof(B, [f2["pi"]], [f2["sigma"]])
            g3 = gof(B, [f3["pi1"], f3["pi2"]], [f3["sigma1"], f3["sigma2"]])
            tt = tail_test(B, f2["sigma"], el, all_d)
            hb = hub_test(X, s, t, el, tt["tail_L_um"], rng)
            n_true = f2["pi"] * E
            k2, k3 = 2, 4
            rows.append(dict(threshold=thr, n_edges=E, pi_true=f2["pi"], pi_false=1 - f2["pi"],
                             sigma_rayleigh=f2["sigma"], n_true_edges=n_true, n_false_edges=E - n_true,
                             true_edge_density=n_true / Npairs, false_edge_density=(E - n_true) / Npairs,
                             total_edge_density=E / Npairs, neg_log_likelihood=f2["nll"],
                             AIC=2 * k2 + 2 * f2["nll"], BIC=k2 * np.log(E) + 2 * f2["nll"]))
            d = dict(dataset=ds, threshold=thr, n_edges=E, bin_width_um=B.bw, d_max_um=B.d_max,
                     legacy_rerun_pi=leg["pi"], legacy_rerun_sigma=leg["sigma"], legacy_bin_width_um=leg["bw"],
                     pi=f2["pi"], se_pi=f2["se_pi"], sigma=f2["sigma"], se_sigma=f2["se_sigma"],
                     ks2=g2["ks"], ks2_at_um=g2["ks_at_um"], tv2=g2["tv"],
                     pi1_3c=f3["pi1"], pi2_3c=f3["pi2"], pi_false_3c=f3["pi_false"], sigma1_3c=f3["sigma1"],
                     sigma2_3c=f3["sigma2"], ks3=g3["ks"], tv3=g3["tv"],
                     dBIC_3c_minus_2c=(k3 * np.log(E) + 2 * f3["nll"]) - (k2 * np.log(E) + 2 * f2["nll"]),
                     false_density_3c=f3["pi_false"] * E / Npairs, **tt, **hb, t_sec=round(time.time() - t0, 1))
            diag.append(d)
            print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()}), flush=True)
            np.savez_compressed(out / f"hist_{ds}_{thr}.npz", edges=B.edges, n=B.n, q=B.q,
                                p2=B.probs([f2["pi"]], [f2["sigma"]]),
                                p3=B.probs([f3["pi1"], f3["pi2"]], [f3["sigma1"], f3["sigma2"]]))
        pd.DataFrame(rows)[LEGACY_COLS].to_csv(out / f"mixture_stats_{ds}.csv", index=False)
        pd.DataFrame(diag).to_csv(out / f"diagnostics_{ds}.csv", index=False)
    plot(out, a.datasets.split(","), lo, hi)


if __name__ == "__main__":
    main()
