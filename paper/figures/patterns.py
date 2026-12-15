"""Shared reconstruction patterns for every paper figure (David's decision, 29 Oct; paper_plan/FEEDBACK.md G2).

- Real tissue (mouse): the May Fig 6 cell-type colours. Neurons get an orange-red ramp by local density,
  radial glia blue #009ADE, other types fixed colours from GDV. Copied from paper/figures/fig7_slidetags.py, which
  copied it from the legacy figures_mouse_positions.py. Colours follow the cell, so a reconstruction is coloured by
  its cells' TRUE types/positions.
- Simulations: a spiral band (pattern D, scripts/figure_options/pattern_sheet2.py) in dark blue on light grey.
  Chiral, so rotations and reflections show.

Usage:
    sys.path.insert(0, "paper/figures"); from patterns import tissue_colours, spiral_colours, spiral_mask
    col, cmap = tissue_colours(labels, X_true)   # one RGBA row per cell + type->colour map for the legend
    col = spiral_colours(X_true)           # one RGB row per node
"""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba
from scipy.spatial import cKDTree as KDTree

GDV = ["#FF1F5B", "#00CD6C", "#009ADE", "#AF58BA", "#FFC61E", "#F28522", "#00A1B1", "#A6761D"]
NEURON_CMAP = LinearSegmentedColormap.from_list(
    "neuron_orange_red", ["#FFF3B2", "#FED976", "#FEB24C", "#FD8D3C", "#FC4E2A", "#E31A1C", "#B10026"])
SPIRAL_LIGHT, SPIRAL_DARK = "#e2e2e2", "#1f3a5f"


def group_of(label):
    """Merge every 'Neuron_*' type into 'Neuron' (May Fig 6a legend: 'Neuron types')."""
    return "Neuron" if str(label).startswith("Neuron") else str(label)


def color_map_for(types):
    rest = [c for c in GDV if c not in ("#F28522", "#009ADE")]
    cmap, i = {}, 0
    for ct in sorted(set(types)):
        k = ct.strip().lower()
        if k.startswith("neuron"):
            cmap[ct] = "#F28522"
        elif "radial" in k and "glia" in k:
            cmap[ct] = "#009ADE"
        else:
            cmap[ct] = rest[i % len(rest)]; i += 1
    return cmap


def neuron_density_colors(points, alpha=0.42, k_neighbors=8):
    d, _ = KDTree(points).query(points, k=min(k_neighbors + 1, len(points)))
    dens = 1.0 / np.maximum(d[:, 1:].mean(1), 1e-9)
    lo, hi = np.percentile(dens, 5), np.percentile(dens, 95)
    rgba = NEURON_CMAP(np.clip((dens - lo) / (hi - lo), 0, 1))
    rgba[:, 3] = alpha
    return rgba


def tissue_colours(labels, X_true, other_alpha=0.76):
    """RGBA per cell, May Fig 6a scheme. labels: cell types; X_true: true positions (neuron ramp uses true density)."""
    grp = np.array([group_of(l) for l in labels])
    cmap = color_map_for(grp)
    out = np.zeros((len(grp), 4))
    neu = grp == "Neuron"
    if neu.any():
        out[neu] = neuron_density_colors(np.asarray(X_true, float)[neu])
    for ct in set(grp[~neu]):
        m = grp == ct
        out[m] = to_rgba(cmap[ct], other_alpha)
    return out, cmap


def _unit(X):
    c = np.median(X, 0)
    R = np.quantile(np.hypot(*(X - c).T), 0.98)
    return (X - c) / R


def spiral_mask(X_true, turns=2.2, width=0.42):
    """Archimedean spiral band in the tissue's disc frame (pattern D). Use thicker `width` for sparse graphs."""
    u = _unit(np.asarray(X_true, float))
    r, a = np.hypot(*u.T), np.arctan2(u[:, 1], u[:, 0]) % (2 * np.pi)
    ph = (r * turns - a / (2 * np.pi)) % 1.0
    return (ph < width) & (r < 1.05)


def spiral_colours(X_true, **kw):
    m = spiral_mask(X_true, **kw)
    out = np.tile(to_rgb(SPIRAL_LIGHT), (len(m), 1))
    out[m] = to_rgb(SPIRAL_DARK)
    return out
