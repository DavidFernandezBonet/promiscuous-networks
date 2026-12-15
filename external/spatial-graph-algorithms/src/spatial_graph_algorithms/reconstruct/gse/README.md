# GSE — Geodesic Spectral Embedding

## Overview

This module implements **Geodesic Spectral Embedding (GSE)**, an algorithm for
reconstructing the spatial coordinates of nodes in a bipartite weighted graph.
Given an adjacency matrix whose entries encode pairwise associations between two
sets of nodes (e.g. cells and genomic loci, or two populations of physical
points), GSE recovers a low-dimensional coordinate for each node that respects
the graph's connectivity structure.

The algorithm proceeds in two stages:

1. **Spectral decomposition** — a row-normalised weighted adjacency matrix
   (D⁻¹W) is built from the edge list and its leading eigenvectors are computed
   via a Krylov-space method.  These eigenvectors form a diffusion-coordinate
   basis in which strongly connected nodes land close together.
2. **Coordinate optimisation** — node positions are fitted to the spectral basis
   by gradient descent, refining the embedding into a Euclidean space of the
   requested dimensionality.

## Usage within `spatial-graph-algorithms`

The public entry point is `run_gse` in [__init__.py](__init__.py):

```python
from spatial_graph_algorithms.reconstruct import run_gse
from scipy.sparse import csr_matrix

# weighted=True (default): adjacency values are used as edge weights
coords = run_gse(adjacency, dim=2, inference_eignum=25, final_eignum=225)

# weighted=False: all edges treated as weight 1.0 regardless of matrix values
coords = run_gse(adjacency, dim=2, weighted=False)
# coords : np.ndarray of shape (n_nodes, dim)
```

`adjacency` must be a symmetric sparse or dense matrix representing a bipartite
graph.  When `weighted=True` (default), the matrix values are used as edge
weights in the spectral step; heavier edges pull their endpoints closer together
in the embedding.  Only the *ratios* of weights within a node's neighbourhood
affect the result (row-normalisation cancels absolute scale).  Pass
`weighted=False` to ignore weights and treat the graph as unweighted.

See the [gse_demo notebook](../../../../../examples/gse_demo.ipynb) for a
worked example.

## Upstream source and credits

The core algorithm (`optimOps.py`, `sysOps.py`) originates from the
**vDNAmic** pipeline developed by the Weinstein Lab (University of Chicago):

> <https://github.com/wlab-bio/vdnamic>

This package wraps that implementation behind a scipy-native API (`run_gse`)
and adapts it for general bipartite graphs beyond the DNA-microscopy context for
which it was originally written.

## Citation

If you use GSE in your work, please cite the paper that introduced it:

> Qian, N., & Weinstein, J. A. (2023).
> *Volumetric imaging of an intact organism by a distributed molecular network.*
> bioRxiv. <https://doi.org/10.1101/2023.08.11.553025>

The original DNA microscopy context in which GSE was developed is described in:

> Weinstein, J. A., Regev, A., & Zhang, F. (2019).
> *DNA microscopy: optics-free spatio-genetic imaging by a stand-alone chemical reaction.*
> Cell, 178(1), 229–241.

## License

The upstream code is released under the MIT License (© 2024 wlab-bio); see
[LICENSE](LICENSE).
