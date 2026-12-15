# Environment

The figures were built and checked with this environment (29 Oct 2026; re-tested on a clean machine 15 Dec 2026).

| Item | Value |
|---|---|
| Python | 3.11 (built with 3.11.2 CPython, tested with 3.11.18), Linux x86_64 (`PYTHON_VERSION`) |
| Packages | `requirements-lock.txt` (exact versions) |
| `spatial_graph_algorithms` | 0.1.2, commit `bd7c371` (`LIBRARY_COMMIT`), included in `external/spatial-graph-algorithms` and installed editable with `--no-deps` |
| `promiscuity/` | this repo's package; found through `PYTHONPATH=.`, which the build scripts set |
| Fonts | Arial (see the top-level README) |

Install: see "Quick start" in the top-level `README.md`. With plain pip instead of uv:
`python3.11 -m venv .venv && .venv/bin/pip install -r paper/environment/requirements-lock.txt && .venv/bin/pip install --no-deps -e external/spatial-graph-algorithms`.

The lock is for Linux x86_64 and was not tested on macOS or Windows.
