# E5: rigour pass on the paper's existing figures (run plan 2026-10-13, step 1)

Script: `scripts/e5_rigour.py` (run), `scripts/e5_plots.py` (plots + digest). Weakness W8; open issues 3, 4, 12, 16, 37.

## Question
Do the claims behind Fig 2, Fig 5 (c–f) and Supplementary Figs S1–S4 survive once each setting is (a) repeated over 10 seeds with error bars, (b) checked at N = 2000 and 4000, (c) scored with one SC₂ definition, and (d) run with both SMACOF initialisations and the spectral baselines? The paper's figures used one graph per condition at N = 500.

## Settings (recovered from the tex and `markdown_files/figures/`)
- **Fig 2 / S1 (`sweep`, square):** clean hard RGG, unit square, D_true sweep of 21 values 0.005–0.98; N = 100, 500, 1000, 1500 (S1's sizes) + spot checks 2000, 4000 (4000: 12 densities, 5 seeds). Records R²(hop, Euclid) (Fig 2c), CPD, KNN(15), CPD and KNN against ⟨k⟩ (S1c) and D (S1d).
- **S4 (`sweep`, other geometries):** disk ("circle" in the paper = uniform disk), square, sphere surface, flat torus (scored in its 4D Clifford embedding), N = 500 and 2000; sphere also 4000. The paper used 30 radii; we use the 21-value D grid above (dense near D → 1).
- **Fig 5c,d (`fig5c`):** disk, D_true sweep, false edges at the legend's FE = 0 / 100 / 50 000 counts at N = 500 → D_false = 0 / 0.0008 / 0.401; N = 2000 at the same D_false. SMACOF vs STRND.
- **Fig 5e,f (`phase`):** disk, N = 500, the Methods grid D_true = 0.035…0.805 and D_false = 0…0.98 in steps of 0.035 (D_true + D_false ≤ 0.99; 391 cells); spot grid at N = 2000 with step 0.1 (44 cells).
- **S2 (`s2`):** hard vs Gaussian soft RGG (β = 1, ℓ bisected for the target D_true), disk, N = 1000 (paper) + 2000, D_true ∈ {0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7} × D_false / D_true ∈ {0, 0.1, 0.5} (the paper's three false-edge ratios were not recorded; these are our choice). Viewpoint score CPD_vp vs CPD (S2d).
- **S3 (`s3`):** shortest-path perturbation, disk N = 500 (+ 2000, 5 seeds), 9 D_true × 11 ratios D_false/D_true ∈ {0 … 4}. **Deviation:** the paper used the legacy "distance-shaped" graphs, which are not ported; we use the hard RGG. Metrics: relative Frobenius ‖D_clean − D_noisy‖_F / ‖D_clean‖_F, fraction of entries changed, mean |change| per changed entry.
- **Seeds:** 10 per cell (N = 4000 sweep and N = 2000 S3: 5). Seeds = `zlib.crc32(key)`.
- **Methods on every graph:** SMACOF random init (`smacof`, the paper's setting) and CMDS init (`smacof_ci`), classical MDS, Laplacian eigenmaps, ASE+Isomap; centred ASE only where hop diameter > 2 (at diameter 2 it is CMDS exactly). **STRND** (library `run_strnd`, node2vec + UMAP) in `fig5c`, `phase`, `s2` on a seed subset (`want_strnd`: phase N = 500 seeds 0–2; other N ≤ 1000 seeds 0–4; N = 2000 seeds 0–1, fig5c/phase only), because it costs ~75 s per graph.
- **One SC₂ definition:** all positive eigenvalues of B = −½J(D∘D)J (Methods eq. `sc2`; `gd_sc2` = `sc2` column). Legacy code that used the first 5 eigenvalues is superseded.
- **Predictor diagnostics on every graph:** `graph_diagnostics` (incl. SC₂, ρ̂, BBP-debiased SNR), `local_snr` with the known true edges and graph-only (`lsnr_true_*`, `lsnr_hat_*`), `oracle_snr` from E[A | X] (`or_*`), viewpoint score `vp_r2`.

## Expected result
- S1: the CPD and KNN curves against D collapse across N = 100–4000 except at the sparse end (connectivity threshold depends on N), so the "D, not ⟨k⟩" claim holds; the high-density drop D_c ≈ 0.8 (CPD) is reproduced with IQR ≲ 0.05.
- Fig 2: R²(hop, Euclid) falls with D while CPD stays ≥ 0.9 up to D ≈ 0.8 (SMACOF).
- S4: the high-density drop order is disk ≈ square before sphere/torus; with CMDS init the square and disk degrade less than with random init.
- Fig 5: the three regimes survive; the STRND-better region stays confined to sparse, low-noise cells; seed IQR is small (< 0.05) except along the transition boundary, where single-graph maps could mislead by ≥ 0.2.
- S2: Gaussian ≈ hard at matched density; CPD_vp tracks CPD (Spearman > 0.8).
- S3: relative Frobenius correlates negatively with CPD (paper ρ = −0.854); we expect a similar value on hard RGGs.

## What result would change our mind
- **S1 collapse fails at N = 2000/4000** (curves against D shift by more than their IQR in the dense regime): the paper's central "edge density is size-independent" claim (S1, Methods noise model) must be withdrawn or restricted, and T1's √N scaling becomes the story instead.
- **Seed IQR > 0.1 in a large part of the Fig 5f maps away from boundaries:** one-graph-per-cell maps are not trustworthy, and the Fig 6 lookups built from them (2d_1500) need re-doing.
- **The STRND-better region disappears** with CMDS-init SMACOF, or appears in dense cells: Fig 5d's "complementary" message must change (it may become "STRND only matters against random-init SMACOF").
- **CMDS init loses to random init** anywhere systematically (> 0.05 over many cells): decision 2 (CMDS-init as the method) loses its support.
- **S3 Spearman weaker than −0.6 on hard RGGs:** the Frobenius proxy is a property of the legacy distance-shaped graphs, not general.

## Cost (pilot 2026-10-13, 12 jobs, machine shared with other pilots)
- Per task: N = 500 1–18 s without STRND (random-init SMACOF dominates in noisy cells), STRND adds ~75 s at N = 500 (RSS up to 1.5 GB); N = 1000 Gaussian with STRND 118 s; N = 2000 ~70 s (no STRND); N = 4000 460 s (sphere D = 0.1; SMACOF 71 s, SMACOF-ci 51 s, centred ASE 82 s, the rest is hops, viewpoint and diagnostics; RSS 1.4 GB; `pilot/time4k.out`).
- 10 150 tasks, 1 876 with STRND. Estimated total ≈ 5–6 h on 25 jobs (≈ 0.5 M core-seconds). Peak RSS per job ≤ ~2–3 GB.
- Cuts made to fit: N = 4000 sweep at 12 densities and 5 seeds; STRND on a seed subset; S3 N = 2000 at 5 seeds.

## Run and chain
```
PYTHONPATH=. .venv/bin/python scripts/e5_rigour.py --out runs/2026-10-13_e5_rigour --jobs 25
PYTHONPATH=. .venv/bin/python scripts/e5_plots.py runs/2026-10-13_e5_rigour     # after it finishes
```
Outputs: `results.jsonl`, `config.json`, `log.txt`; `plots/summary_median.csv`, `plots/*.png`, `plots/digest.txt`. Then step 6 (predictor analysis) reads `results.jsonl` (all `gd_*`, `or_*`, `lsnr_*` columns) and step 8 quotes `digest.txt`.
Pilot kept in `pilot/` (`--pilot --seeds 1`).

## Add-on (2026-10-13, 12:37): S3 on the paper's own graph model (`scripts/e5_s3_legacy.py` → `s3_legacy/`)
The "distance-shaped" generator is in the cloned legacy repo:
- `external/Spatial_Constant_Analysis/network_spatial_coherence/create_proximity_graph.py`, class `DistanceShapedGraph`;
- the S3 grid is in `multiple_experiment_registry.false_edge_robustness_supp_fig_s3`.

With `keep_strategy = "promiscuity"` and ratio 1, it is a **hard RGG** on the disk:
- the radius is r = d_min + m·(d_max − d_min), with m ∈ {0, 0.035, …, 0.805};
- the false edges number int(E_true·φ/(1−φ)), φ ∈ {0, 0.035, …, 0.98}: φ is the false fraction of all edges.

So the main `s3` panel already uses the right graph model, on a different grid (D_false/D_true ∈ {0…4} is φ ∈ {0…0.8}). The add-on reproduces the exact legacy grid (24 × 29 cells, N = 500, 5 seeds; the legacy run used one seed). At large m and φ the false-edge count exceeds the free pairs, the graph becomes complete, and CPD is 0. That is faithful to the rule; whether the legacy run capped it the same way is not checked.

## Add-on 2 (12:40): S2 on the paper's own grid (`scripts/e5_s3_legacy.py --panel s2` → `s2_legacy/`)
The legacy S2 sweep is recorded in `multiple_experiment_registry.soft_rgg_kernel_comparison_supp_fig_s2`, and the main `s2` panel's guess differs from it:
- **Legacy:** unit square, N = 500, nominal density 0.03–0.99 in steps of 0.03, φ (false fraction of all edges) ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5}.
- **Main panel:** disk, N = 1000/2000, D_false/D_true ∈ {0, 0.1, 0.5}.

The kernels are the hard RGG (`intended_av_degree = int(D(N−1))`) and the density-matched Gaussian soft RGG (β = 1, η = 2), the same Gaussian as `soft_rgg_proximitygraph.py`. The legacy panels a/b illustrations use a circle, N = 1000 and D = 0.1 (`S2_CONFIG`); they are illustrations only and are not re-run. Both versions are kept: the add-on matches the paper; the main panel adds N = 2000 and the disk.
