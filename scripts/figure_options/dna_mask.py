"""Highlight subset shaped like David's DNA logo (replaces the cross; David, 26 Oct). The helix is asymmetric, so
rotations, reflections and folds of a reconstruction are visible. Source image: assets/dna_cool6.png (from inbox/).

dna_mask(X) -> boolean mask of the cells of X whose position falls on the dark helix when the logo's disc is
fitted onto the tissue (centre = median of X, radius = 0.98-quantile distance from it).
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image

ASSET = Path(__file__).resolve().parent / "assets/dna_cool6.png"


@lru_cache(maxsize=1)
def _helix(res=600):
    im = Image.open(ASSET).convert("RGB").resize((res, res), Image.LANCZOS)
    a = np.asarray(im).astype(float)
    return a.sum(2) < 300  # dark navy helix (sum ~ 160) vs light-blue disc (~ 610) and white corners


def dna_mask(X, scale=0.98, angle_deg=0.0, thicken=1):
    H = _helix()
    if thicken > 1:  # optional dilation for sparse point clouds
        from scipy.ndimage import binary_dilation
        H = binary_dilation(H, iterations=thicken)
    res = H.shape[0]
    c = np.median(X, 0)
    R = np.quantile(np.hypot(*(X - c).T), scale)
    a = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    u = (X - c) @ rot.T / R  # in [-1, 1] inside the disc
    col = np.clip(((u[:, 0] + 1) / 2 * (res - 1)).round().astype(int), 0, res - 1)
    row = np.clip(((1 - (u[:, 1] + 1) / 2) * (res - 1)).round().astype(int), 0, res - 1)
    inside = (np.abs(u) <= 1).all(1)
    return inside & H[row, col]
