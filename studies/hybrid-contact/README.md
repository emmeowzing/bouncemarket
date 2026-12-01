# Combine physics, history and learned contacts

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

[Study guide](../README.md) / 5. Refine physical hypotheses

Can a better description of collisions turn recent ball motion into useful outcome probabilities before betting closes?
This study connects three ideas: reconstruct a collision from measured positions, learn a small shared correction, and keep
separate possible futures as each new position arrives.

For background, start with [the upstream physics contract](../../docs/research.md#physical-model-and-identification),
[Try the smallest neural models](../minimal-nn/README.md) and [Test whether learned contacts help](../nn-necessity/README.md).

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [What is compared](#what-is-compared)
- [What happened](#what-happened)
- [Explore the plots](#explore-the-plots)
- [How the evidence is kept separate](#how-the-evidence-is-kept-separate)
- [What the uncertainty means](#what-the-uncertainty-means)
- [Reproduce or use the model](#reproduce-or-use-the-model)

<!-- mdformat-toc end -->

## What is compared

| Track                      | Question                                                                        | Fixed choices                                                                                                             |
| -------------------------- | ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Native contact measurement | Does reconstructing post-bounce positions help beyond the older velocity ratio? | Separate candidate states, collision timings and normals; bounded passive restitution                                     |
| Fixed-width depth          | Does adding hidden layers improve pre-close outcome forecasts?                  | 1-10 layers, width 32, seeds 7/19/43, 200 optimizer steps                                                                 |
| Matched capacity           | Does depth help with exactly the same number of learned values?                 | 125 weights and biases at every depth, the same seeds and training budget                                                 |
| Simple controls            | Is the extra model complexity useful?                                           | Unchanged physics, one scalar, five- and seventeen-parameter networks, direct position classifier and neutral probability |
| History and runtime        | Do the results depend on how much motion or compute is available?               | Selected weights frozen; separate history-window and compute-cap sensitivities                                            |

## What happened

The selected hybrid did worse than the existing direct classifier and neutral probability. Selection chose the seven-layer,
width-32 network initialized with seed 43, containing 6,465 learned values. Reserved calibration retained scale 1.0.
At the primary three-second cutoff, 17 of the 20 outer drops were still eligible under the modeled close rule:

| Method                          | Pre-close Brier | Supported on-time forecasts |
| ------------------------------- | --------------: | --------------------------: |
| Existing direct classifier      |          0.1991 |                       17/17 |
| Older 17-parameter contact fit  |          0.2206 |                        3/17 |
| Neutral probability             |          0.2500 |                       17/17 |
| Native 17-parameter contact fit |          0.3088 |                       10/17 |
| Native scalar contact fit       |          0.3382 |                       10/17 |
| Published current-state physics |          0.4265 |                       10/17 |
| Selected seven-layer hybrid     |          0.5294 |                       10/17 |

Brier includes neutral fallback for missing or late forecasts. The selected hybrid's paired Brier gain relative to the direct
classifier was -0.3303, with a 95% independent-drop bootstrap interval of [-0.5552, -0.1271]. Its 95th-percentile forecast call
took 68.4 ms, versus 0.329 ms for the direct classifier. The packaged default remains the direct classifier. This result does
not qualify the hybrid for promotion or establish profitable betting behavior.

A later independent confirmation also failed to improve the basic NN: Brier 0.242639 versus 0.224857 on 58 matched open-market
drops, with 52 versus 58 on-time forecasts. See the [confirmation plot](refinement-confirmation.png) and
[saved forecasts, candidate, public trajectories and announcements](data/refinement/). Further refinement was stopped;
the basic position NN remains the default.

Native reconstruction found candidate branches for 343 of 424 test contact windows; 295 had at least one rounding-box match,
and 153 admitted multiple native contact timings. This establishes ambiguity in the reconstruction, without identifying a unique
measurement-bias cause. The selected law's test position-box MSE was 0.0003078 square pixels, versus 0.0003057 for unchanged
physics. These local losses and the outcome Brier answer different questions.

## Explore the plots

| Plot                                                                           | What it shows                                                                   |
| ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------- |
| [Depth comparison](depth-comparison.png)                                       | Fixed width and exactly matched capacity across depths 1-10 and all three seeds |
| [Depth runtime](depth-runtime.png)                                             | Actual capacity, latency and forecast support                                   |
| [Outcome comparison](outcome-comparison.png)                                   | Paired outcome loss and independent-drop score intervals for the controls       |
| [Calibration and coverage](calibration-and-coverage.png)                       | Reliability frequencies, interval uncertainty and forecast availability         |
| [Time and common cohort](time-and-common-cohort.png)                           | Cutoff-dependent scores alongside a fixed common cohort                         |
| [Contact response and reconstruction](contact-response-and-reconstruction.png) | Learned collision law, native position reconstruction and timing ambiguity      |
| [History and runtime sensitivity](history-and-runtime-sensitivity.png)         | Frozen selected weights under alternative history and compute allowances        |
| [Probability revisions](probability-revisions.png)                             | Causal forecast changes without artificial smoothing                            |
| [Held-out example 1](held-out-example-01.png)                                  | First predeclared sorted test drop, including failures and missing support      |
| [Held-out example 2](held-out-example-02.png)                                  | Second predeclared sorted test drop                                             |
| [Held-out example 3](held-out-example-03.png)                                  | Third predeclared sorted test drop                                              |

The [complete report](data/hybrid-report.json), [frozen methods](data/frozen-methods.json),
[selection receipt](data/selection.json) and [artifact receipt](data/hybrid-plot-index.json) retain the exact scores, source
bindings and figure hashes. Initial fitting and primary forecasts used source `9b9a161`; an explicit `8ea5195` continuation
completed dense illustrations and contact diagnostics after an illustration-cutoff validation failure. The original 8,780
primary and sensitivity forecasts and frozen weights were validated and preserved without repetition.

## How the evidence is kept separate

The original 80 real drops retain their whole-drop ownership: 45 for contact fitting, 10 for outcome-based model selection,
5 for probability calibration and 20 for outer testing. The last two groups never update contact weights. The packaged direct
classifier appears only on test drops with no known training overlap. Earlier studies already examined these outer outcomes,
so this is an exploratory comparison.

Every forecast has the same 100 ms maximum call allowance. The primary comparison uses the three-second motion cutoff while
the market would still be open under the published close rule. Missing or late forecasts receive neutral probability in the
main Brier comparison; their availability and usable-only scores remain separate. A second time curve keeps the same drops
at every cutoff so changing outcome mix cannot explain the entire trend.

## What the uncertainty means

Rounded positions support several correlated position/velocity states. Each sampled state keeps its own native collision timing
and future path. New observations reject inconsistent paths; unfinished paths retain unknown mass. The finite state-support range
is conditional on this sampling prior and physical model, and does not enclose every continuous state or hidden physical law.

The predictor retains a rolling history window, with explicit reanchors when older history expires. Its probability revisions use
new observations and native work, without temporal smoothing. The first three sorted test IDs are declared as illustrations before
replay, including failures and support gaps.

Independent-drop score intervals and reliability intervals describe sampling uncertainty. They are separate from coordinate-rounding
and contact-timing ambiguity. Calibration adjusts the probability midpoint and cannot narrow unresolved physical support.

## Reproduce or use the model

From the repository root after `poetry sync`, choose a new empty destination:

```bash
poetry run bouncemarket hybrid-study --output build/hybrid-repeat run \
    --source-report studies/nn-necessity/data/necessity-report.json
```

See [the implementation and operations guide](../../docs/hybrid-contact.md) for exact architecture lookup, saved-result queries,
presentation replay and live use of the selected tensor-free artifact. Fresh confirmation of the selected method remains a separate
step. The packaged default requires that evidence before promotion; local contact fit alone does not qualify it.
