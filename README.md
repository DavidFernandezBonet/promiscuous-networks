# Proximity is not necessary for spatial reconstruction in sequencing-based microscopy: code and data

This repository regenerates every figure of the paper, with a CSV of the values plotted in each panel, and checks the
result against the published files.

## Quick start (Linux, Python 3.11.2)

```bash
uv venv .venv --python 3.11          # or python3.11 -m venv .venv; built with 3.11.2, tested with 3.11.18
uv pip install --python .venv/bin/python -r paper/environment/requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps -e external/spatial-graph-algorithms
.venv/bin/python paper/build_final.py      # ~3 min; figures, CSVs and report in paper/out/final/
```

`paper/build_final.py` exits 0 when every figure matches the published file (pixels, rendered at 150 dpi) and every
plotted value matches `paper/source_data/final/` (numbers to rtol 1e-6). The report is `paper/out/final/report.md`.

**Fonts.** The figures are set in Arial. Pixel-identical figures need the Arial TrueType files (Debian/Ubuntu:
`ttf-mscorefonts-installer`; or point `PROMISCUITY_ARIAL_DIR` to a folder with `Arial.ttf`, `arialbd.ttf`, `ariali.ttf`,
`Arial_Bold.ttf`, `Arial_Italic.ttf` (the file names of `ttf-mscorefonts-installer`),
and make it visible to matplotlib, e.g. `XDG_DATA_HOME=<dir>` with the files in `<dir>/fonts`). Without Arial, Figs 1, 3
and 5 cannot be built and the other figures differ in a few percent of pixels (the text), while every plotted value
still matches.

## Three levels of reproduction

| Level | Start from | How | Time |
|---|---|---|---|
| 1. Re-plot | the plotted values | `paper/source_data/final/<figure>/` (gzipped CSV, one file per panel; long format: panel, artist, x, y, value, ...) | none |
| 2. Rebuild the figures | the processed tables in `runs/` and `paper/cache/` | `paper/build_final.py` | ~3 min |
| 3. Rebuild the processed tables | raw data and simulations | the script and command for each table in `paper/data/PROVENANCE.csv` (documented; see below) | minutes to ~20 h on 100 cores |

Every input of every figure, with its sha256 and data layer (raw / processed / cache / artwork), is listed in
`paper/data/final_inputs.csv`. Seeds are stored in the result tables.

Level 3 is a record of how each table was made, not a one-command rebuild: some producers also read outputs of the
authors' earlier pipeline or of exploratory runs that are not included here (their paths appear in the scripts).
Levels 1 and 2 need nothing outside this repository. Each folder in `runs/` has a README naming its producer.

## Figures

| Figure | Kind | Built by |
|---|---|---|
| Fig1 | overlay | `paper/figures/fig1_overview.py` --layout 1o on `paper/artwork/` |
| Fig2 | computed | `paper/figures/fig2_dense.py` --only fig2_v20 --out <out> --source-data <out>/source_data |
| Fig3 | overlay | `paper/figures/fig3_print_v2.py` --cbarfix on `paper/artwork/` |
| Fig4 | computed | `paper/figures/fig4_scores.py` --sc top20 --marks numeral --print --david |
| Fig5 | overlay | `paper/figures/fig5_print.py` --h --out <out> on `paper/artwork/` |
| Fig6 | computed | `paper/figures/fig6_rules.py` --variant c3 --plain --print3 |
| Fig7 | computed | `paper/figures/fig7_slidetags.py` --variant inject13 |
| S1 | static | `paper/artwork/Fig_S1_critical_points.pdf` (the authors' vector figure, used as is) |
| S2 | computed | `paper/figures/figS_false_edges.py` --out <out> --stem figS_false_edges_b |
| S3 | static | `paper/artwork/Fig_S4_boundary_effects.pdf` (the authors' vector figure, used as is) |
| S4 | computed | `paper/figures/figS_soft_rgg.py` --out <out> --stem figS_soft_rgg_q |
| S5 | computed | `paper/figures/figS_stressors.py` --out <out> --stem figS_stressors_i --science |
| S6 | computed | `paper/figures/figS_mouse_strips.py` --out <out> --stem figS_mouse_strips_e |

*computed*: plotted from processed data. *overlay*: the authors' vector artwork (`paper/artwork/`) with text and panel
letters set by the script. *static*: the authors' figure as published.

## Data

- Raw: the Slide-tags mouse embryonic brain sample (Russell et al. 2024, Nature 625:101; Single Cell Portal SCP2170,
  GEO GSE244355) as the cell-bead network of Dahlberg et al. 2025 (Nat Commun 16:9652; Zenodo 10.5281/zenodo.17013448).
  The files are in `external/spatial-graph-algorithms/data/experimental/mouse_embryo_bipartite/`. See `data/raw/README.md`.
- Library: `external/spatial-graph-algorithms/` is the version of `spatial_graph_algorithms` the results were computed
  with (0.1.2, commit bd7c371). The maintained library is at https://github.com/DavidFernandezBonet/spatial_graph_algorithms.
- Simulated and processed: `runs/` (tables) and `paper/cache/` (small arrays restored by `build_final.py`).

Some comments and level-3 scripts name folders of the authors' working repository that are not included here:
`knowledge/`, `paper_plan/`, `notes/` (working notes), `manuscript/` (the LaTeX source), `external/revised_figures_by_david_26nov2026/`
(the authors' edited artwork; the versions used are in `paper/artwork/`) and `legacy_data/` (outputs of the authors'
earlier pipeline; the parts the figures need are in `paper/cache/`). "David" in comments is the first author.

## Licence and citation

Code: MIT (`LICENSE`). Data, figures and artwork: CC BY 4.0 (`LICENSE-data.md`). Please cite the paper and this
archive (`CITATION.cff`).
