# SPEC: edge-density sweeps beyond the hard RGG (written 10 Nov, before computing)

**Design.** The paper's own models, in the paper's own format: Fig 5c and S2 curves of KNN and CPD against edge density D, for N = 500 nodes, 3 seeds.

| Item | Definition |
|---|---|
| D_true grid | 28 values, 0.01–0.98 |
| False edges | Supplementary S2 definition: D_false = ratio × D_true, with D_true + D_false ≤ 0.99 |
| Reconstruction | SMACOF-ci on hop distances: 2D for disks, 3D for the sphere, as in 6b and S4 |
| Scoring | CPD, KNN, largest-component share, hop diameter, R²(hop, Euclid). Largest component < 50% of nodes: CPD = KNN = 0 |

## Sweeps
- **X-A (stressors).**
  - **Point sets:** uniform disk (radius 0.5); inhomogeneous disk (half the points in 3 Gaussian hotspots of sd 0.05, the rest uniform; about 10× density contrast); sphere surface.
  - **Kernels:** hard (r at the D_true quantile) and Gaussian β = 1 (ℓ solved for D_true; Methods soft_rgg).
  - **False-edge ratio:** 0, 0.1, 0.3.
- **X-B (other rules, uniform disk, ratio 0 and 0.1).**
  - exponential exp(−d/ℓ), β = 1;
  - power law (1 + d/ℓ)⁻², β = 1;
  - Gaussian with β = 0.3 and β = 0.1 (ℓ solved so that mean β·f = D_true; only where D_true < β).
- **X-C (realistic noise, uniform disk, hard and Gaussian, ratio 0.1 and 0.3):**
  - **hub noise:** false-edge endpoints drawn with weights ∝ 1/rank (a Zipf law over a random node order), like barcode collisions on a few nodes;
  - **tail noise:** false edges among non-edges with probability ∝ exp(−d/0.3), long-range but still distance-dependent;
  - uniform noise is reused from X-A.

## Critical points (per curve, median over seeds)
- **D_low:** the smallest D at which CPD ≥ 0.5 (the rising transition).
- **D_high:** the largest D at which CPD ≥ 0.5 (the collapse).

## Predictions
- **P1.** Gaussian β = 1 matches the hard RGG without noise: median |ΔCPD| ≤ 0.05 on the disk.
- **P2.** Inhomogeneous density moves D_low up (at ratio 0) relative to the uniform disk. A dense plateau with CPD ≥ 0.85 still exists.
- **P3.** On the sphere (no boundary) there is no near-complete collapse: CPD ≥ 0.5 at D 0.96 for the hard kernel, while the disk collapses before D 0.96.
- **P4.** False edges move D_low up for every point set and kernel. The shift is smaller for Gaussian than for hard.
- **P5.** β < 1 moves D_low up relative to β = 1, because the range is longer at equal D.
- **P6.** Hub noise and uniform noise differ by ≥ 0.1 CPD at some D at equal D_false (direction not predicted). Tail noise costs less than uniform noise: higher CPD at equal D_false in ≥ 70% of densities.

**Change of mind.** A failed prediction is reported as such. A candidate that relies on it shows the observed result instead.

## Addendum X-D (10 Nov, before computing): mechanism control for inhomogeneity × noise (asked for by the review)
- **Graphs.** Inhomogeneous disk with an **adaptive** hard kernel: each node i gets a radius r_i = its distance to its m-th nearest neighbour, with m chosen so the edge density reaches D_true. Pairs link when d_ij ≤ (r_i + r_j)/2. Nodes in sparse and dense regions then have similar degree.
- **Grid.** False-edge ratio 0 / 0.1 / 0.3, the same D grid, 3 seeds. Uniform noise.
- **Prediction X1.** If the cost of inhomogeneity under noise comes from the global edge budget (sparse regions get few true edges), the adaptive kernel brings D_low at ratio 0.1 back to within one grid step of the uniform disk (≤ 0.07). If it stays ≥ 0.13, the budget is not the mechanism.

## Addendum X-E (10 Nov, before computing): link panel c to Supplementary Fig S3
- **Question.** Do concentrated false edges perturb shortest paths more than uniform ones? This is the S3 mechanism: the share of D_sp entries changed, and the mean |ΔD_sp| per changed entry.
- **Graphs.** Uniform disk, hard RGG, D ∈ {0.03, 0.05, 0.1, 0.2, 0.4}, false-edge ratio 0.1 and 0.3, 3 seeds. The noise types are uniform, concentrated (hub) and tail, regenerated exactly as the X-A / X-C graphs.
- **Measures.** Clean and noisy D_sp on the nodes of both largest components:
  - the share of entries that change;
  - the mean |ΔD_sp| per changed entry;
  - F_rel (the S3 measure).
- **Prediction X2.** Concentrated noise changes a larger share of D_sp entries than uniform noise at equal D_false, at ≥ 70% of the (D, ratio) cells. If it does not, panel c's cost is not explained by the S3 mechanism.

## Addendum X-F (10 Nov, before computing): where the error sits (for new panels d/e)
- **Question:** which nodes are misplaced under each stressor?
- **Script:** `scripts/fig6_stories_nodes.py` → `nodes.csv`. It regenerates the hard-RGG graphs of the sweep with the same seeds and records per node:
  - true position;
  - local density (true points within 0.05);
  - true degree and false degree;
  - placement error after Procrustes, in units of the disk radius.
- **Settings:**
  - point sets and noise: disk uniform, inhom uniform, disk hub;
  - false-edge ratio 0.1 and 0.3;
  - D 0.05, 0.1, 0.2;
  - seeds 0–2.
- **Predictions:**
  - **X3:** in the inhomogeneous disk with false edges, the median error of the sparse-background nodes (lowest local-density tercile) is ≥ 1.5× that of the hotspot nodes (highest tercile).
  - **X4:** with concentrated false edges, the 5% of nodes carrying the most false edges have a median error ≥ 2× that of the other nodes.
