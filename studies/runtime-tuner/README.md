# Tune purchase controls from runtime starting points

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

[Study guide](../README.md) / 4. Evaluate forecasts before decisions

A separate study of a secondary five-input, sixteen-hidden-unit loss-surrogate NN. The outcome classifier stays fixed.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Result](#result)
- [Investor cost function](#investor-cost-function)
- [Figures](#figures)
- [Retained evidence and replay](#retained-evidence-and-replay)
- [Interpretation](#interpretation)

<!-- mdformat-toc end -->

## Result

The primary NN tuner does not pass the declared evidence gates. Runtime tuning remains an explicit experimental option.

Source: real-replay. Earlier campaign: 90 independent drops; later: 27. Each campaign initializes the tuner and controls afresh. Seeds: 7, 17, 29. Only first seed 7 owns the primary comparison; seeds reuse the same drops.

| Policy                  | Trades | Net points | Capital ROI | Return on cost | Drawdown | Investor loss | Adoptions |
| ----------------------- | -----: | ---------: | ----------: | -------------: | -------: | ------------: | --------: |
| Fixed starting controls |     27 |    -0.5000 |      -5.00% |         -4.76% |   20.80% |      0.007747 |         0 |
| NN tuner                |     27 |    -0.2500 |      -2.50% |         -2.70% |   20.80% |      0.006431 |         1 |
| Grid tuner              |     27 |     0.3900 |       3.90% |          4.06% |   20.80% |      0.004081 |         2 |
| Cash                    |      0 |     0.0000 |       0.00% |    unavailable |    0.00% |      0.000000 |         0 |

NN minus fixed mean stressed quoted net: 0.009259 points per assigned later drop. Descriptive paired 95% interval: (-0.11630555555555555, 0.140398148148148). Fixed-look conditional-mean interval: (-1.036207775006988, 1.0547262935255066).

Unmet gates:

- The tuned later path did not grow allocated shadow capital.
- Observed later drawdown exceeds the declared validation risk limit.
- The descriptive paired 95-percent quoted-net gain interval is not strictly positive.
- The bounded adaptive-path conditional-mean gain interval is not strictly positive.

## Investor cost function

Loss is negative mean log wealth growth, plus squared maximum settled drawdown and mean squared negative one-drop capital returns. All assigned drops count, including abstentions. All cash scores zero; ROI on zero spending is unavailable.

Declared weights: drawdown 0.1, downside 1. Starting shadow capital: 10 points. Each quote is stressed by 0.02 points, capped at one, and hypothetical completion takes 0.05s before cooldown starts.

The secondary NN estimates economic loss from five normalized controls. Its regression MSE is distinct from investor loss. Projected input optimization proposes local settings; exact replay must improve a separate historical validation suffix within the drawdown limit before use on the next drop.

## Figures

- [Exact and neural-estimated training loss surface](cost-function.png)
- [Later capital and settled drawdown](wealth.png)
- [Five control trajectories](controls.png)
- [Investor-loss components](loss-components.png)
- [Capital ROI and return on spent points](roi.png)
- [Historical validation and surrogate diagnostics](validation.png)
- [Measured completed-fit CPU latency](latency.png)
- [Seed variation on shared drops](seed-comparison.png)

## Retained evidence and replay

- [Complete report and every sequential decision](data/tuner-report.json)
- [Public causal forecasts and receipt clocks](data/tuner-input.json)
- [Frozen experiment](data/specification.json)
- [Runtime-compatible grouped configuration](data/tuner-settings.json)
- [All sequential paths as CSV](data/sequential-paths.csv)
- [Renderer, palette and artifact hashes](data/tuner-plot-index.json)

From the repository root with its locked Poetry environment:

```bash
poetry run bouncemarket tuner-study results
poetry run bouncemarket tuner-study results --phase development
poetry run bouncemarket tuner-study render --destination build/runtime-tuner-replay
```

## Interpretation

The tuner adjusts minimum win probability, minimum edge, maximum quoted price, completion-time bet interval and minimum quoted stake. Share caps, point reservations and the per-drop cap stay fixed. Every control change precedes a new drop. A completed drop enters training only after its previously issued controls have been scored.

Each fit separates an earlier training prefix from a historical validation suffix in a bounded rolling window. Those past validation drops may enter later fits; these gates are engineering controls. The later full campaign scores the fixed adaptive algorithm prequentially. These reused captures are not prospective confirmation.

Shared hard filters, fresh-frame checks, cash availability, reservations and cross-drop cooldown use all observed announcements. Fills, order-induced prices and counterfactual market responses are unobserved. Cost and completion-delay reserves are stress assumptions. Runtime execution metrics retain actual attributable profit separately from shadow utility.

The secondary NN has 113 trainable parameters and performs bounded local search. It cannot establish globally maximum ROI or guaranteed profit. Settled drawdown penalties do not bound future drawdown probability. A final accepted proposal may have no later drop on which to issue it; adoptions count changes actually used.

See [runtime tuning and its cost function](../../docs/runtime-tuner.md) for the formula, lifecycle and sources.
