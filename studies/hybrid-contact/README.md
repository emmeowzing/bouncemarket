# Combine physics, history and learned contacts

[Study guide](../README.md) / 5. Refine physical hypotheses

Can a better description of collisions turn recent ball motion into useful outcome probabilities before betting closes?
This study connects three ideas: reconstruct a collision from measured positions, learn a small shared correction, and keep
separate possible futures as each new position arrives.

For background, start with [Replay one collision](../first-contact-restarted/README.md),
[Try the smallest neural models](../minimal-nn/README.md) and [Test whether learned contacts help](../nn-necessity/README.md).

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [What is compared](#what-is-compared)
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
