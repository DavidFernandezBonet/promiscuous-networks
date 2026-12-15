# spatial_graph_algorithms, version used for the paper

Snapshot of the library `spatial_graph_algorithms` 0.1.2 at commit `bd7c371` (29 Jun 2026): the exact code the
paper's results were computed with. Only `src/`, `pyproject.toml` and `LICENSE` (MIT) are kept, plus the two Slide-tags
files the scripts read (`data/experimental/mouse_embryo_bipartite/`, see `data/raw/README.md` at the top level).
One change: the registry of experimental datasets (`compare/datasets.py`) lists only that sample.

The maintained library is at https://github.com/DavidFernandezBonet/spatial_graph_algorithms (its public history starts after this commit, so the snapshot is kept here).
Its later versions changed some defaults (for example the MDS start), so use this snapshot to reproduce the paper's
numbers exactly.
