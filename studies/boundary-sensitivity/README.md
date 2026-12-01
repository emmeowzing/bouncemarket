# Explore tiny launch differences

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

[Study guide](../README.md) / 5. Refine physical hypotheses

A zero-weight strategy factorial using the published hybrid solver, retained real drops and equal per-update runtime allowances.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Result](#result)
- [Figures](#figures)
- [Retained evidence](#retained-evidence)
- [Interpretation](#interpretation)

<!-- mdformat-toc end -->

## Result

A positive paired Brier gain was observed for boundary-focused mass forecasts at 1s and 100 ms per update: gain 0.0292 across 20 reused test drops. This retrospective cohort was previously analyzed; a fresh untouched confirmation is still required.

Primary: 1s motion, 100 ms per update, with 5 ms measured quantum/readout allowance. All arms have zero trained parameters. Neutral fallback scores every common eligible drop when a sampled forecast is missing or late.

| Method          | Available / eligible | Brier with fallback | Formal unknown | Sample unknown |
| --------------- | -------------------: | ------------------: | -------------: | -------------: |
| uniform-single  |              12 / 20 |              0.4500 |         1.0000 |         0.7394 |
| uniform-mass    |              13 / 20 |              0.3313 |         1.0000 |         0.7394 |
| boundary-single |              12 / 20 |              0.4000 |         1.0000 |         0.7477 |
| boundary-mass   |              13 / 20 |              0.3021 |         1.0000 |         0.7477 |

Neutral P(right)=0.5 scores 0.25 on every drop. The boundary-mass score remains worse than that benchmark, so its paired refinement gain does not establish decision value. The paired gain's independent-drop 95% bootstrap interval is [0.0055, 0.0615].

## Figures

- [Brier versus equal runtime allowance and actual measured cost](runtime-brier.png)
- [Initial x to landing side, with nested validation-only zooms](launch-boundaries.png)
- [Finite-time separation and contact-branch changes](finite-sensitivity.png)

## Retained evidence

- [Complete report, all per-drop probabilities and sampled launch points](data/boundary-report.json)
- [All four arms, cutoffs, budgets and denominators](metrics.csv)
- [Copied original independent drops](data/rounds/)
- [Source, palette and artifact receipts](data/boundary-artifacts.json)

## Interpretation

Gravity evolves smoothly between contacts; velocity corrections at pins, walls and the divider create discrete branches. Nearby launch positions can therefore follow different contact sequences and terminal sides within a finite drop. Sampled alternating outcomes and finite-time amplification describe that behavior without proving textbook chaos.

Uniform refinement splits the widest unresolved interval. Boundary refinement prioritizes prefix-consistent probes with opposing terminal sides and reserves every fourth split for widest-cell exploration. Both retain interval support, identical integration quanta and the same work limits. Sample agreement never certifies a whole cell or prunes its prior mass.

The single-path control uses the lowest-x fully prefix-consistent landed probe, with stable tie-breaking. The mass readout sums cell-width-weighted compatible point strata, carries unfinished paths as unknown, and uses their probability interval midpoint. Its finite quadrature is approximate. Formal interval bounds and unresolved mass remain separate; neither a zoomed map nor a sampled path mixture changes the original launch prior. Each policy computes one posterior, then both readouts use it.

Every runtime allowance starts an independent posterior and carries work through increasing cutoffs. Both policies use the same eligible cohort per allowance: cutoff plus allowance and slack must precede the published-rule close. Actual late updates fall back to 0.5. Earlier update costs are additional computation between observation cutoffs. Separate live matrix arms each own their own 100-ms update, so their runtime is measured independently.

The test partition comes from the earlier necessity study and was already analyzed. Bootstrap intervals resample whole drops; only the predeclared primary comparison governs the conclusion. Validation illustrations use the first declared drops, and zoom only between adjacent matching opposite-side samples. Empty opposition remains explicit. All other budget/cutoff comparisons are exploratory. Close eligibility is retrospective, not observed live execution or an executable market quote. This is one measured timed execution; bootstrap intervals resample drops and do not measure scheduler variability. No collection, neural fitting, orders or default-model replacement occurred.
