# SPEC: final Fig 2 ("dense graphs reconstruct although hop distances collapse") (29 Oct)

Written before compute. Base: v2 2A_dnafix (David's favourite); feedback `paper_plan/FEEDBACK.md` (G1-G10, Fig 2 notes).

## Goal
1. Score-vs-density curves smooth enough to read (David: more density points).
2. Ground truth drawn once (one shared position set for all example graphs).
3. Dense vs near-complete visibly different, using the mechanism in `runs/2026-10-29_fig6_theory/FINDINGS.md` §2:
   saturated nodes (linked to every other node) cannot be placed; they are central and their reconstruction collapses.
4. Disconnected graphs never count as good (G8).

## Sweep (curves)
- Hard RGG, disk, N = 500, no false edges, 10 seeds (0-9); graph and seed exactly as e5 (`scripts/e5_rigour.py`:
  crc32 of the e5 key `sweep|disk|500|hard|<D>|0.0|<seed>`, `geometry("disk")`, `M.hard_graph`).
- Densities: 60 values logit-spaced from 0.003 to 0.99 (rounded to 4 significant digits), plus the 21 e5 sweep
  densities (0.005 ... 0.98) as a reproduction check = up to 81 densities, 810 graphs.
- Reconstruction: SMACOF from classical MDS (`M.smacof(H, 2, seed, init="classical")`, = e5 `smacof_ci`) on the hop
  matrix of the **whole graph**; unreachable pairs set to (largest finite hop) + 1 (as v2 `fig2_data.py`).
- Scoring rule (G8):
  - largest component < 50% of nodes: CPD = KNN = 0;
  - 50% <= LCC < 100%: whole-graph CPD and KNN(15) on all 500 nodes (padded hop matrix);
  - connected: CPD, KNN(15) on all nodes (identical to e5).
- Also per graph: LCC share, mean degree, hop diameter, share of pairs at 1 hop and at <= 2 hops, R2(hop, Euclidean)
  (connected graphs only), saturated share (degree = N - 1), CPD on saturated / non-saturated nodes (>= 20 nodes each),
  hop-count histogram (1..20, > 20, unreachable).
- Check: at the 21 e5 densities, connected graphs must reproduce e5 `cpd_smacof_ci` / `knn_smacof_ci` (|diff| < 1e-6).

## Examples (pictures)
- One shared position set (disk, N = 500, rng = crc32("fig2_final|disk|500|examples")), hard RGG at D = 0.005,
  0.03, 0.7, 0.95, 0.98, same reconstruction and rule. Saved with positions, adjacency, reconstruction, hops,
  saturated mask. Pattern: spiral (`paper/figures/patterns.py`).

## Expected (from e5 and the 6b satcheck)
- CPD 0 at D <= 0.005; ~0.2 at D = 0.01; >= 0.97 for 0.02 <= D <= 0.7; falls from ~0.75 to 0.95 (0.48) and 0.98 (0.20).
- Saturated share ~0 below D = 0.6, 0.41 at 0.95, 0.58 at 0.98 (disk). Non-saturated CPD ~0.98 at every dense D.
- Change-mind: if e5 rows are not reproduced, or non-saturated CPD falls with the whole-graph CPD, stop and report.

## Cost
Pilot: 0.1-0.25 s per graph single-thread (SMACOF-ci, N = 500); 0.95 s at D = 0.003. 810 graphs ~ 3 min single
thread; < 1 min at 8 workers (nice 19). Well under the 45-min budget.

## Outputs (this folder)
- `results.csv` (one row per graph), `hopdist.csv` (mean hop-count shares per density), `examples.npz`,
  `check_e5.txt`, `log.txt`. Script: `scripts/fig2_final_compute.py`.
- Figure: `fig2.png/.pdf` (+ `fig2_alt` if a second layout), `numbers.txt`; script `paper/figures/fig2_dense.py` reads
  only these files and writes `paper/source_data/fig2_<panel>.csv`.

## Status
| Step | Status |
|---|---|
| SPEC | done |
| compute | done: 80 densities x 10 seeds = 800 graphs, 33 s + 3 s examples at 8 workers; e5 reproduced (190 graphs, max diff 1e-15) |
| figure | done: fig2.png (rows = regimes, from 2A) and fig2_alt.png (columns = regimes); paper/figures/fig2_dense.py; run_all --only fig2_dense --check PASS |
