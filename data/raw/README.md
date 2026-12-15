# Raw data

The only experimental data in this paper is one Slide-tags sample. Everything else is simulated from stored seeds.

| Dataset | Files (in `external/spatial-graph-algorithms/data/experimental/`, where the scripts read them) | Origin | Licence |
|---|---|---|---|
| Slide-tags mouse embryonic brain: cell–bead network of the 4,622 cells that have a Slide-tags position (251,501 cell–bead links to 35,432 beads) and those positions | `mouse_embryo_bipartite/edge_list.csv` (columns `source` = bead, `target` = cell), `mouse_embryo_bipartite/original_positions.csv` (`node_id`, `x`, `y`, `label` = cell type) | Sample: Russell et al. 2024, *Nature* 625, 101–109, doi:10.1038/s41586-023-06837-4; Broad Single Cell Portal **SCP2170**, raw reads GEO **GSE244355**. Network: built from the raw reads by Dahlberg et al. 2025, *Nat Commun* 16, 9652, doi:10.1038/s41467-025-65295-w (9,015 cells, 708,611 cell–bead edges in total; 4,622 cells have a Slide-tags position; archive: Zenodo doi:10.5281/zenodo.17013448). The file here comes from an earlier preprocessing of the same data by the Dahlberg et al. authors, restricted to the 4,622 positioned cells, with beads linked to only one cell removed. It is therefore not byte-identical to the Zenodo archive (whose `Intermediary_files/mouse_embryo/only_spatial_cells.csv` has 309,288 links to 86,022 beads before that filter). Same files as `data/experimental/mouse_embryo_bipartite/` of the public library https://github.com/DavidFernandezBonet/spatial_graph_algorithms (checked 15 Dec 2026, v0.2.0) | CC BY 4.0 (Dahlberg et al. archive); cite both papers |
| Simulations | none (generated from seeds) | `scripts/e5_rigour.py`, `scripts/range_map.py`, `scripts/fig6_rules_sweep.py` and the other scripts in `paper/data/PROVENANCE.csv`; seeds are stored in each result table | CC BY 4.0 |

Cell–cell graphs (Fig. 7, Supplementary Fig. S6) link two cells that share at least *t* beads; they are built by the scripts, not stored here.
sha256 of each file: `paper/data/final_inputs.csv`.
