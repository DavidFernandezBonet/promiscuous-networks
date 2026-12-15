"""Spatial color patterns for provenance visualization."""
from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


def _pattern_checkerboard(
    positions: np.ndarray,
    tile_count: int,
    color_a: str,
    color_b: str,
) -> np.ndarray:
    """Assign alternating two-color checkerboard cells by normalized coordinates."""
    x_min, y_min = positions.min(axis=0)
    x_max, y_max = positions.max(axis=0)
    norm_x = (positions[:, 0] - x_min) / max(x_max - x_min, 1e-9) * tile_count
    norm_y = (positions[:, 1] - y_min) / max(y_max - y_min, 1e-9) * tile_count
    cell = (np.floor(norm_x).astype(int) + np.floor(norm_y).astype(int)) % 2
    rgba_a = np.array(mcolors.to_rgba(color_a))
    rgba_b = np.array(mcolors.to_rgba(color_b))
    return np.where(cell[:, None] == 0, rgba_a, rgba_b)


def _pattern_grid(
    positions: np.ndarray,
    grid_size: tuple[int, int],
    cmap: str,
) -> np.ndarray:
    """Assign distinct colormap colors to each cell of an nx×ny spatial grid."""
    x_min, y_min = positions.min(axis=0)
    x_max, y_max = positions.max(axis=0)
    nx, ny = grid_size
    x_edges = np.linspace(x_min, x_max, nx + 1)
    y_edges = np.linspace(y_min, y_max, ny + 1)
    xi = np.clip(np.searchsorted(x_edges, positions[:, 0], side="right") - 1, 0, nx - 1)
    yi = np.clip(np.searchsorted(y_edges, positions[:, 1], side="right") - 1, 0, ny - 1)
    cell_idx = yi * nx + xi
    # Scramble color assignment so adjacent cells don't share similar hues.
    perm = np.random.default_rng(0).permutation(nx * ny)
    colormap = plt.get_cmap(cmap, nx * ny)
    return colormap(perm[cell_idx] / (nx * ny))


def _pattern_rings(
    positions: np.ndarray,
    n_rings: int,
    cmap: str,
) -> np.ndarray:
    """Assign concentric ring colors based on distance from bounding-box centroid."""
    centroid = (positions.min(axis=0) + positions.max(axis=0)) / 2
    dists = np.linalg.norm(positions - centroid, axis=1)
    ring_idx = np.clip(
        np.floor(dists / (dists.max() + 1e-9) * n_rings).astype(int), 0, n_rings - 1
    )
    colormap = plt.get_cmap(cmap, n_rings)
    return colormap(ring_idx / n_rings)


def _pattern_quadrants(
    positions: np.ndarray,
    n_wedges: int,
    cmap: str,
) -> np.ndarray:
    """Assign angular wedge colors based on angle from bounding-box centroid."""
    centroid = (positions.min(axis=0) + positions.max(axis=0)) / 2
    angles = np.arctan2(positions[:, 1] - centroid[1], positions[:, 0] - centroid[0])
    normalized = (angles + np.pi) / (2 * np.pi)
    wedge_idx = np.clip(np.floor(normalized * n_wedges).astype(int), 0, n_wedges - 1)
    colormap = plt.get_cmap(cmap, n_wedges)
    return colormap(wedge_idx / n_wedges)


def _pattern_gradient(
    positions: np.ndarray,
    direction: str,
    cmap: str,
) -> np.ndarray:
    """Assign colormap colors along a linear axis gradient."""
    _VALID_DIRS = {"horizontal", "vertical", "diagonal"}
    if direction not in _VALID_DIRS:
        raise ValueError(f"direction must be one of {sorted(_VALID_DIRS)}, got '{direction}'")
    if direction == "horizontal":
        axis_vals = positions[:, 0]
    elif direction == "vertical":
        axis_vals = positions[:, 1]
    else:
        axis_vals = positions[:, 0] + positions[:, 1]
    lo, hi = axis_vals.min(), axis_vals.max()
    normalized = (axis_vals - lo) / max(hi - lo, 1e-9)
    return plt.get_cmap(cmap)(normalized)


def _pattern_image(
    positions: np.ndarray,
    image_path: str,
) -> np.ndarray:
    """Sample RGB colors from a PNG by mapping node positions into image pixel space."""
    from PIL import Image as PILImage

    with PILImage.open(image_path) as img:
        img_array = np.array(img.convert("RGB"), dtype=float) / 255.0

    height, width = img_array.shape[:2]
    x_min, y_min = positions.min(axis=0)
    x_max, y_max = positions.max(axis=0)
    px = np.clip(
        ((positions[:, 0] - x_min) / max(x_max - x_min, 1e-9) * (width - 1)).astype(int),
        0,
        width - 1,
    )
    py = np.clip(
        ((positions[:, 1] - y_min) / max(y_max - y_min, 1e-9) * (height - 1)).astype(int),
        0,
        height - 1,
    )
    rgb = img_array[py, px]
    alpha = np.ones((len(positions), 1))
    return np.concatenate([rgb, alpha], axis=1)


def apply_pattern(
    positions: np.ndarray,
    kind: str,
    *,
    cmap: str = "rainbow",
    tile_count: int = 8,
    color_a: str = "black",
    color_b: str = "gray",
    grid_size: tuple[int, int] = (3, 3),
    n_rings: int = 6,
    n_wedges: int = 6,
    direction: str = "horizontal",
    image_path: str | None = None,
) -> np.ndarray:
    """Compute per-node RGBA colors from a spatial pattern applied to 2-D positions.

    Parameters
    ----------
    positions : np.ndarray
        Node coordinates, shape ``(n_nodes, 2)``.
    kind : str
        Pattern type. One of: ``"checkerboard"``, ``"grid"``, ``"rings"``,
        ``"quadrants"``, ``"gradient"``, ``"image"``.
    cmap : str
        Matplotlib colormap name for gradient-based patterns. Default ``"rainbow"``.
    tile_count : int
        Number of tiles along each axis for ``"checkerboard"``. Default 8.
    color_a : str
        First color for ``"checkerboard"`` (hex or named). Default ``"black"``.
    color_b : str
        Second color for ``"checkerboard"`` (hex or named). Default ``"gray"``.
    grid_size : tuple of int
        ``(nx, ny)`` cell count for ``"grid"``. Default ``(3, 3)``.
    n_rings : int
        Number of concentric rings for ``"rings"``. Default 6.
    n_wedges : int
        Number of angular wedges for ``"quadrants"``. Default 6.
    direction : str
        Gradient axis for ``"gradient"``: ``"horizontal"``, ``"vertical"``, or
        ``"diagonal"``. Default ``"horizontal"``.
    image_path : str, optional
        Path to a PNG/image file for ``"image"`` pattern. Required when
        ``kind="image"``.

    Returns
    -------
    np.ndarray
        RGBA array of shape ``(n_nodes, 4)`` with values in ``[0, 1]``.

    Raises
    ------
    ValueError
        If ``kind`` is not recognised, ``kind="image"`` and ``image_path`` is
        ``None``, or ``direction`` is not one of the accepted values.

    Examples
    --------
    >>> import numpy as np
    >>> positions = np.random.default_rng(0).random((50, 2))
    >>> colors = apply_pattern(positions, "grid")
    >>> colors.shape
    (50, 4)
    """
    _VALID_KINDS = {"checkerboard", "grid", "rings", "quadrants", "gradient", "image"}
    if kind not in _VALID_KINDS:
        raise ValueError(f"kind must be one of {sorted(_VALID_KINDS)}, got '{kind}'")
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError(
            f"apply_pattern requires 2-D positions, got shape {positions.shape}"
        )
    if kind == "image" and image_path is None:
        raise ValueError("image_path is required when kind='image'")

    if kind == "checkerboard":
        return _pattern_checkerboard(
            positions, tile_count=tile_count, color_a=color_a, color_b=color_b
        )
    if kind == "grid":
        return _pattern_grid(positions, grid_size=grid_size, cmap=cmap)
    if kind == "rings":
        return _pattern_rings(positions, n_rings=n_rings, cmap=cmap)
    if kind == "quadrants":
        return _pattern_quadrants(positions, n_wedges=n_wedges, cmap=cmap)
    if kind == "gradient":
        return _pattern_gradient(positions, direction=direction, cmap=cmap)

    # kind == "image"
    return _pattern_image(positions, image_path=image_path)
