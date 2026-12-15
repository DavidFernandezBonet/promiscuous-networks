# Fig 6 revision (13 Nov): rules beyond the hard RGG, after David's first look

![Fig 6](fig6_rules.png)

Print-size check: `fig6_rules_print.png`. PDF: `fig6_rules.pdf`. Maps variant for Supplement S7: `fig6_rules_bmaps.png`. Text (caption, Results, Methods): `../../paper_plan/fig6_text.md`. Plan and status: `../../knowledge/runplan_2026-11-13_fig6_revision.md`.

## What changed from the 11 Nov version (David's comments → what was done)
| Comment | Done |
|---|---|
| "Figs 2–5" in panel a | removed |
| Rules shown in a but not used until c, d | order is now a rules → **b reconstructions at D = 0.1** (every rule but false-edges-only) → c soft RGG against D → d false edges; each rule is used right after it is introduced |
| Which graphs? false edges or not? | every panel says: "true edges only" (b, c), "the same true edges with 30% false edges" (d) |
| Low D in b: disconnected? | no: from D ≈ 0.02 every graph is connected; long ranges fail because the longest hop distance is 2–6, so hop distances barely vary. Panel c shows only connected cells (from D = 0.005); caption and Results say it |
| Round ranges, more points | re-run: ℓ ∈ {0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1, 1.5}, 32 β steps, 5 seeds (was 16 log ℓ × 16 β × 3 seeds); examples at ℓ = 0.2, 0.5, 1 |
| "drop" unclear, hops out of nowhere | d is now one column per rule: CPD with and without false edges (the loss is the shaded gap) and, below, the longest hop distance of both graphs on the same D axis |
| Memorable name | **ring** (your pick) |
| Heatmap cartoons | the edge probability from one node is drawn as a field over the disc, plus a few of its edges; the ring is a ring |
| Titles inside figures | only condition labels remain (rule names, "true edges only", "D ≈ 0.1"); conclusion sentences moved to the caption |
| (second look) log D axis visible? | minor ticks drawn on every log axis |
| (second look) what varies in c? | note: "one curve per range ℓ; along a curve β rises to 1"; curve-end labels say "ℓ (β = 1)" |
| (second look) "never" unclear | markers removed; the caption says ranges 0.05 and 1.5 never reach 0.9 |
| (second look) coloured titles | all titles black |
| (third look) less text in c; a cartoon for what varies and why curves end; range labels unclear | two small p(d) cartoons replace the sentence: "along a curve: β rises" (three curves of one range, β up to the dotted β = 1 line) and "between curves: range ℓ"; curve ends labelled "ℓ = 0.1" … "ℓ = 1" |

## Trial (17 Nov): panel d against hop distance (David: "see how it feels") — rejected 17 Nov, panel d stays as above

Panel C proposal (17 Nov, awaiting David): [`fig6_rules_ccbar.png`](fig6_rules_ccbar.png), a continuous ℓ colour bar (log scale) next to KNN and CPD instead of the curve-end labels; curves coloured by their ℓ.

The main figure above is unchanged. Three versions of panel D (rest of the figure identical), built from the same paired data, no new compute:
- [`fig6_rules_dhybrid.png`](fig6_rules_dhybrid.png) **(recommended)**: top row as today (CPD against D); the bottom row becomes "CPD lost to false edges" against the **mean hop distance** of the true-edge graph, this rule in colour, the other three in grey.
- [`fig6_rules_dhopsmean.png`](fig6_rules_dhopsmean.png): both rows against the mean hop distance.
- [`fig6_rules_dhops.png`](fig6_rules_dhops.png): both rows against the longest hop distance (an integer, so points stack into zigzags).

What it shows: the loss stays ≤ 0.2 while the mean hop distance is ≤ 3, for every rule, and grows as paths lengthen for every rule that has long paths (hard RGG, exponential). It is not one curve: at the same mean hop distance the hard RGG still loses more (0.48 vs 0.29 at 4 hops), and the ring loses 0.14–0.19 at 2.5–3 hops. Table in `knowledge/runplan_2026-11-17_fig6_round4.md`.

## Panels
| Panel | Shows | Data |
|---|---|---|
| a | five rules: p(d) curves and the probability field around one node | cartoons |
| b | ground truth + reconstructions at D = 0.1, true edges only, seed 0, CPD/KNN of the graph shown; ring: mean degree 50, no edge shorter than 0.15 | X2 |
| c | soft RGG KNN \| CPD against D, one curve per round range (labels at the curve ends, where β = 1); i–iii at D ≈ 0.1 with β printed; D needed for CPD ≥ 0.9 against range with grid-step bars and the hard RGG band (0.05 and 1.5 never reach 0.9: caption) | X1 |
| d | per rule: CPD without (filled) and with 30% false edges (open), IQR bands, gap shaded, false-edge curves cut at D_true 0.5 (total 0.65); longest hop distance of both below | X2 paired |

## Honesty notes
- The hop-distance row under the gap does **not** establish a mechanism across rules: within a rule hops fall with D by construction; across rules at the same D the loss is not ordered by hops (ring: 0.25 at 3 hops). Caption and Results say "consistent with", and say this.
- All panels are SMACOF on hop distances; stated in the caption.
- The "false edges cost most where paths are long" headline is carried by the hard RGG (and the range-tied soft RGG, not in the figure).
- Ring at D 0.13: 4 seeds. Soft 0.3 at D 0.25: 1 seed (not drawn).
- Panel letters lowercase as in Figs 4–5; Cell Press wants bold capitals: convert all figures at submission.

## Reviews
`review_findings.md` (accept with 11 corrections, all applied), `critique_scientist.md` (6 → 8 with the changes; applied: dense-end cut, ring reachability note, "never" markers and grid bars, β under examples, IQR bands in d, scope sentence in the caption, hop-row caveat in caption; not applied: the gap-against-hops scatter, kept the hop row with the caveat instead), `critique_editor.md` (6/10; applied: type ≥ 6 pt, soft RGG curves labelled instead of arrows, plain c title, legend line above d, open symbols with one meaning, D-needed in the rule colour, grey hard RGG disc with edges, ring sub-caption under its tile; not applied: renaming "ring" (David's choice, 13 Nov), equal tile sizes across panels). Summary: `critique.md`.

## Files
`results.csv` (5,590 rows), `analysis.txt`, `map.csv`, `curves.csv`, `paired.csv`, `needed.csv`, `FINDINGS.md`, `examples/*.npz` (git-ignored; the 8 shown are in `paper/cache/`), `fig6_rules_numbers.txt`, `sweep_stdout.txt`, `log.txt`.
Rebuild: `FIG6_RULES_OUT=runs/2026-11-13_fig6_revision .venv/bin/python scripts/fig6_rules_sweep.py --only X1,X2 --ells round --nbeta 32 --x1-seeds 5 --workers 32`, then `scripts/fig6_rules_analyse.py` with the same env, then `PYTHONPATH=. .venv/bin/python paper/figures/fig6_rules.py`. `paper/run_all.py --check` passes.
