"""spatial_graph_algorithms - unified toolkit for sequencing-based spatial microscopy analysis."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

try:
    __version__ = _version("spatial_graph_algorithms")
except PackageNotFoundError:
    __version__ = "0.1.0"

from .network import AdjacencyReplaceWarning, SpatialGraph, load_edge_list

_SUBMODULES = {
    "compare",
    "coherence",
    "denoise",
    "metrics",
    "reconstruct",
    "simulate",
    "spatial_coherence",
}


def __getattr__(name: str):
    """Lazily import package submodules on first access."""
    if name in _SUBMODULES:
        module = import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SpatialGraph",
    "AdjacencyReplaceWarning",
    "load_edge_list",
    "simulate",
    "reconstruct",
    "metrics",
    "compare",
    "denoise",
    "coherence",
    "spatial_coherence",
]
