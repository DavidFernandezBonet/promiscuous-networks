"""Landmark MDS reconstruction from shortest-path distances."""

from __future__ import annotations

import numpy as np
import scipy.sparse
from scipy.sparse.csgraph import shortest_path
from sklearn.manifold import MDS


def _replace_infinite_distances(distances: np.ndarray) -> np.ndarray:
    """Replace disconnected shortest-path distances with a finite sentinel."""
    finite_positive = distances[np.isfinite(distances) & (distances > 0)]
    if finite_positive.size == 0:
        raise ValueError("graph has no finite off-diagonal shortest-path distances")

    distances = np.asarray(distances, dtype=float).copy()
    distances[~np.isfinite(distances)] = 2.0 * float(np.max(finite_positive))
    return distances


def _validate_parameters(n_nodes: int, dim: int, n_landmarks: int | None) -> int:
    """Validate landmark MDS shape parameters."""
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if n_landmarks is None:
        raise ValueError("n_landmarks is required for landmark_mds")
    if n_landmarks <= dim:
        raise ValueError(
            f"n_landmarks must be greater than dim for triangulation, got {n_landmarks}"
        )
    if n_landmarks > n_nodes:
        raise ValueError(
            f"n_landmarks must be <= number of nodes ({n_nodes}), got {n_landmarks}"
        )
    return int(n_landmarks)


def run_landmark_mds(
    adjacency: scipy.sparse.spmatrix,
    dim: int = 2,
    random_state: int | None = None,
    *,
    n_landmarks: int | None = None,
    weighted: bool = False,
) -> np.ndarray:
    """Reconstruct coordinates using landmark MDS.

    Selects ``n_landmarks`` random nodes, computes shortest-path distances from
    those landmarks to every node, embeds the landmarks with metric MDS, and
    triangulates every node from its distances to the landmark set.

    Parameters
    ----------
    adjacency : scipy.sparse matrix
        Symmetric adjacency matrix of shape ``(n, n)``.
    dim : int
        Number of output dimensions. Default is 2.
    random_state : int, optional
        Seed for landmark selection and sklearn's MDS initialisation.
    n_landmarks : int
        Number of landmark nodes. Must satisfy ``dim < n_landmarks <= n``.
    weighted : bool
        If ``True``, use adjacency values as shortest-path edge weights. If
        ``False``, treat all nonzero edges as unit weight. Default is ``False``.

    Returns
    -------
    np.ndarray
        Float array of shape ``(n, dim)`` with the reconstructed coordinates.

    Raises
    ------
    ValueError
        If ``n_landmarks`` is missing or outside the valid range, if ``dim`` is
        invalid, or if no finite off-diagonal shortest-path distances exist.

    Examples
    --------
    >>> from spatial_graph_algorithms.simulate import generate
    >>> from spatial_graph_algorithms.reconstruct.landmark_mds import run_landmark_mds
    >>> sg = generate(n=100, seed=0)
    >>> coords = run_landmark_mds(sg.adjacency_matrix, dim=2, random_state=0, n_landmarks=16)
    >>> coords.shape
    (100, 2)
    """
    n_nodes = adjacency.shape[0]
    n_landmarks = _validate_parameters(n_nodes, dim, n_landmarks)

    rng = np.random.default_rng(random_state)
    landmarks = rng.choice(n_nodes, n_landmarks, replace=False)

    distances_landmarks_to_all = shortest_path(
        adjacency,
        directed=False,
        unweighted=not weighted,
        indices=landmarks,
    )
    distances_landmarks_to_all = _replace_infinite_distances(distances_landmarks_to_all)
    all_distances_to_landmarks = distances_landmarks_to_all.T

    landmark_distance_matrix = all_distances_to_landmarks[landmarks]
    landmark_distance_matrix = np.maximum(landmark_distance_matrix, landmark_distance_matrix.T)
    np.fill_diagonal(landmark_distance_matrix, 0.0)

    mds = MDS(
        n_components=dim,
        metric=True,
        dissimilarity="precomputed",
        random_state=random_state,
    )
    landmark_positions = np.asarray(mds.fit_transform(landmark_distance_matrix))

    landmark_squared = landmark_distance_matrix**2
    all_squared = all_distances_to_landmarks**2
    mean_column = landmark_squared.mean(axis=0)
    landmark_pinv = np.linalg.pinv(landmark_positions)
    return (0.5 * landmark_pinv.dot((mean_column - all_squared).T)).T
