# Fig 6: stories, candidates and internal critique (10 Nov)

**Brief (David, 10 Nov).**
- Several stories, several Fig 6 candidates each, in the style of David's own figures (pre-AI May versions).
- An internal critique round before David sees anything.
- Every figure must compare with, or go beyond, the hard RGG.

**Plan:** `/home/node/.claude/plans/glowing-wandering-kay.md`.
**Run plan:** `knowledge/runplan_2026-11-10_fig6_stories.md`.

**Evidence.**
- `FINDINGS.md`: sweeps of 3,108 graphs with predictions written before computing (`SPEC.md`), reviewed with 9 corrections applied, plus a mechanism-control addendum.
- E1: `runs/2026-11-09_fig6_assumptions` (reviewed).

## Recommended Fig 6 (round 2, 10 Nov: new d/e, sphere globe, links to S2–S4)

![F combined](candidates/F_combined.png)

**The question.** Fig 1 claims that dense graphs survive three stressors. Figs 2–5 only ever simulated random shortcuts on a hard RGG over a uniform disk, and the Methods admit that density inhomogeneity was never benchmarked. Do the other stressors still let dense graphs reconstruct?

### What the figure answers (question → answer; source: `FINDINGS.md`)

| # | Question | Answer | Panel |
|---|---|---|---|
| 1 | Without false edges, does uneven density or a curved sample change anything? | No. Same plateau (CPD ≈ 0.99) and the same low edge density needed (0.01–0.02). | a, b |
| 2 | Is the collapse of near-complete graphs (Figs 2, 5) general? | No, it is a boundary effect. The sphere has no boundary and does not collapse: CPD 0.94 vs 0.40 on the disk at D 0.96. This extends **Fig S4** to false edges. | b |
| 3 | With false edges, does uneven density cost more edges? | Yes, about 4× (D needed 0.05 → 0.20 at FE 0.1; 0.07 → 0.25 at FE 0.3). Giving every node a similar degree removes only part of it (0.13 at FE 0.1). | a |
| 4 | Does it matter which nodes the false edges land on? | Yes. With the same number of false edges, concentrated ones cost CPD −0.08 / −0.16 more than uniform ones. They do **not** change more shortest paths: Fig S3's measure is the same for both (0.60 vs 0.62 of entries changed at D 0.1). | c |
| 5 | Which nodes are misplaced? | Two kinds of node: those with few true edges (error 0.71 vs 0.20 radii, away from the rim), and those carrying the concentrated false edges (2–4× the others). The rest of the map is placed about as under uniform noise. | d, e |

**Message for the paper.**
- Dense graphs reconstruct under every stressor of Fig 1.
- The hard-RGG thresholds of Figs 5 and 7 are a **best case**: uneven density and concentrated false edges raise the density needed.
- The damage is **local**: it falls on sparse regions and on noisy nodes. That matters for tissue (Fig 7), where density is uneven.

**Links to the existing Supplement.**
- **b** = Fig S4 (boundary effects) with false edges added. The sphere is drawn the same way.
- **The soft RGG** (Fig S2) behaves like the hard RGG here too (median |ΔCPD| 0.03). It is left out of the main figure and stays in S2.
- **c** tests Fig S3's mechanism. S3's shortest-path perturbation explains why dense graphs tolerate false edges, but not why concentrated noise costs more (addendum X-E).

**Draft caption.**
**Fig. 6 | Dense graphs reconstruct under all three stressors of Fig 1; uneven density and concentrated false edges raise the density needed by misplacing a few nodes.**
- **a, b,** KNN (orange) and CPD (blue) against edge density D, for false-edge ratios FE = D_false/D_true of 0, 0.1 and 0.3 (shades).
  - Solid: an inhomogeneous disk (a: half the points in three Gaussian hotspots, sd 0.05) or a sphere surface (b: reconstructed in 3D, scored on chord distances; cf. Fig S4).
  - Dashed: the hard RGG on the uniform disk (Figs 2–5).
  - N = 500; median and interquartile range of 3 seeds.
- **c,** The same at FE 0.3. False-edge endpoints are drawn with Zipf weights (concentrated) or uniformly. Dotted: false edges biased towards short distances (a control).
- **d,** True positions coloured by placement error after Procrustes alignment, in disk radii. D 0.1, FE 0.1; the seed closest to the median; the number is the median over 3 seeds. Ringed: the 5% of nodes with the most false edges.
- **e,** Placement error against a node's true degree (inhomogeneous vs uniform density; nodes away from the rim, r < 0.4) and against its number of false edges (concentrated vs uniform). Median and interquartile range, 3 seeds pooled.

### Round 2: d/e candidates and critique (10 Nov)
David disliked the old d (example reconstructions) and e (a table). New evidence: per-node error (SPEC/FINDINGS addendum X-F).

| Candidate | d | e | Scientist | Editor |
|---|---|---|---|---|
| [DE1](candidates/DE1_maps_degree.png) | error maps | error vs degree | **5/3/4 (best)** | 3/3/2 |
| [DE2](candidates/DE2_maps_needed.png) | error maps | D-needed dot plot | 3/3/3 | **4/4/5 (best)** |
| [DE3](candidates/DE3_arrows_degree.png) | displacement arrows | error vs degree | 3/3/2 | 2/2/2 |
| [DE4](candidates/DE4_degree_needed.png) | error vs degree | D-needed dot plot | 3/3/3 | 3/4/3 |

**Decision:** maps (both reviewers) + error vs degree (scientist). The dot plot repeats a–c, and its "concentrated" row misleads, since D needed is equal to the hard RGG at FE 0.1. The editor's style fixes were applied:
- a neutral grey error scale, so orange keeps meaning KNN;
- short titles;
- the colour key moved to the empty column;
- no row titles on the axes.

The scientist's honesty fixes were applied:
- **Rim confound tested:** the low-degree effect holds away from the rim.
- **Exact top 5%.**
- **X4 met in 5 of 6 cells, not all.**
- **Pooled medians on the maps.**

## All candidates

| Story | Question | Candidates |
|---|---|---|
| S1 | Do Fig 1's three stressors break reconstruction beyond the hard RGG? | S1A grid of stressors; S1B curves + table + examples |
| S2 | When does it break? Working windows of D | S2A windows + fold change; S2B disk vs sphere + windows |
| S3 | Interaction range vs capture efficiency β | S3A β curves + same-density examples; S3B maps + curves |
| S4 | Realistic noise | S4A noise schematics + curves + examples; S4B hard vs soft + D needed |

**S1A:** ![](candidates/S1A_stressor_grid.png)
**S1B:** ![](candidates/S1B_curves_table_examples.png)
**S2A:** ![](candidates/S2A_windows.png)
**S2B:** ![](candidates/S2B_collapse_windows.png)
**S3A:** ![](candidates/S3A_capture_efficiency.png)
**S3B:** ![](candidates/S3B_maps_curves.png)
**S4A:** ![](candidates/S4A_noise_types.png)
**S4B:** ![](candidates/S4B_noise_hard_soft.png)

## Internal critique round
Two fresh-context reviewers looked at every candidate at full and at print size:
- a **scientist / peer reviewer**, who also read the manuscript and FINDINGS;
- a **figure editor**, who first studied David's Figs 4, 5, 6 and S2.

Scores out of 5.

| Candidate | Scientist: value / convincing / honest / fit | Editor: style / clarity / technical / attractive | Main criticism |
|---|---|---|---|
| S1A | 5 / 4 / 4 / 5 | 5 / 4 / 4 / 4 | Three grey references are indistinguishable; the soft column is not a Fig 1 stressor; sphere metric unstated |
| S1B | 5 / 3 / 3 / 4 | 2 / 3 / 2 / 2 | Grid points shown as exact values; colours break the KNN-orange / CPD-blue rule; table label overlap |
| S2A | 3 / 2 / 2 / 3 | 2 / 3 / 2 / 2 | Fold changes divide by the grid floor ("10×" is not real); right ends are grid-censored |
| S2B | 3 / 3 / 3 / 3 | 3 / 3 / 2 / 3 | Repeats Supplementary S4; panel c has no axis label or legend |
| S3A | 3 / 3 / 3 / 3 | 3 / 3 / 2 / 2 | At equal D, lower β is just longer range; the prediction about β was not testable |
| S3B | 3 / 3 / 2 / 2 | 3 / 3 / 2 / 3 | Interpolated maps invent values; "CPD" printed twice; duplicates S3A |
| S4A | 4 / 3 / 2 / 4 | 4 / 4 / 3 / 4 | "Barcode collisions" is not modelled; tail noise is better by construction; legend and callout cover data |
| S4B | 4 / 3 / 3 / 3 | 3 / 4 / 3 / 3 | Six curves per panel; clipped labels; no false-edge ratio shown in c |

**Both reviewers' top choice:** S1A, which is closest to David's Fig S2 grammar and the most valuable story. **Runner-up:** S4A.

**Both recommended combining the strongest panels.** That gave F (top):
- S1A's inhomogeneity and sphere rows;
- S4's noise comparison, cut to ratio 0.3 with tail noise as a grey control;
- S1B's examples, with a plateau example added;
- a corrected threshold table that marks its values as grid points.

**Fixes from the critique applied in F:**
- one reference per false-edge ratio (dashed, same shade);
- seed bands everywhere;
- KNN orange / CPD blue throughout;
- no fold changes on the grid floor;
- the sphere metric is in the caption;
- "barcode collisions" renamed "concentrated";
- tail noise is a control;
- the degree-matched control was run, as the scientist asked.

**Fixes not yet applied** to S1A–S4B (their remaining defects are listed above): they stay as alternatives.

## Story ranking (scientist reviewer)
1. **S1, the three stressors.** It fills a promise of Fig 1 and a gap the Methods admit.
2. **S4, realistic noise.** Uniform shortcuts are a best case.
3. **S2, working windows.** Mostly a re-display, plus a boundary effect already in the Supplement.
4. **S3, capture efficiency.** The main prediction was not testable here; the effect is range again.

## Open points for David
- **Soft kernels:** David asked earlier for soft graphs. Here they appear only as a table row and in S1A (CPD matches the hard RGG without noise and is more robust with it). Should a soft-kernel row be added to F, or left to the Supplement?
- **The Fig 7 text** should acknowledge the optimistic case (see the message above).
