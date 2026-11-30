# Map prices, uncertainty and betting opportunity

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

[Study guide](../README.md) / 4. Evaluate forecasts before decisions

A fixed basic-NN study of recorded one-share costs, calibration support and bounded paper exposure.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Result](#result)
- [Figures](#figures)
- [Evidence and reproduction](#evidence-and-reproduction)
- [Interpretation](#interpretation)

<!-- mdformat-toc end -->

## Result

The conservative policy does not pass the declared qualification gates. The basic position NN and live buyer remain unchanged.

Whole-drop cohorts: 60 calibration, 30 policy selection and 27 later evaluation. 3 incomplete source rounds were excluded before assignment.

Primary entry: first actual announcement at or after 3s, within 0.25s and actually open with both costs supplied. There are 7 open primary entries out of 27 assigned drops.

Frozen policy: probability-pointwise-m0-f0.1. Selection support/drawdown gate: False. Each path starts with 10 hypothetical points and buys at most one share per drop.

| Policy                        | Trades | Quoted net points | Maximum drawdown |
| ----------------------------- | -----: | ----------------: | ---------------: |
| current-nn                    |      6 |            0.9300 |            0.19% |
| risk-matched-nn               |      6 |            0.9300 |            0.19% |
| probability-pointwise-m0-f0.1 |      2 |           -0.0200 |            0.20% |

Candidate minus current NN edge rule: -0.9500 total quoted points; -0.0352 points per assigned drop, including abstentions.

Descriptive paired-drop bootstrap 95% interval: (-0.09334259259259262, 0.0011111111111111111). Fixed-look bounded conditional-mean gain interval: (-1.0806522194514323, 1.010281849081062). These have different targets. The bootstrap conditions on the observed cash-dependent decisions; the bounded interval allows adaptive abstention and is deliberately wide.

Unmet gates:

- Selection had insufficient trades or exceeded its observed drawdown limit.
- Too few independent actually open confirmation entries.
- Too few independent confirmation trades.
- No positive paired 95-percent quoted-profit gain over the current NN rule.
- The bounded adaptive-path gain interval does not establish positive conditional expected improvement.
- Observed confirmation drawdown exceeds the current NN rule.

## Figures

- [Displayed prices and executable one-share costs](prices.png)
- [Independent-drop map support](support.png)
- [Raw edge, screened edge and information sensitivity](opportunity.png)
- [Calibration frequencies and exact intervals](calibration.png)
- [All selection candidates](selection.png)
- [Later evaluation across entry times](policies.png)
- [Primary-entry cash and drawdown](wealth.png)

## Evidence and reproduction

- [Complete report and all decisions](data/opportunity-report.json)
- [Pre-confirmation frozen advisory policy](data/policy.json)
- [Public quote projections](data/public-quotes.jsonl)
- [Calibration-only training priorities](data/training-priorities.csv)
- [Declared experiment and exact input hashes](data/specification.json)
- [Renderer, palette and figure receipt](data/opportunity-plot-index.json)

From the repository root with its locked Poetry environment:

```bash
poetry run bouncemarket opportunity-study results
poetry run bouncemarket opportunity-study priorities --limit 20
poetry run bouncemarket opportunity-study render --destination build/opportunity-replay
```

## Interpretation

Prices average each development drop's first open visit to a fine cell. Calibration uses one first-crossing entry per independent drop and nominal time, with five fixed probability bins or a separate 2 by 3 spatial grid. Pointwise Clopper-Pearson intervals describe cohort outcome frequencies under independent, stable sampling. Family-adjusted intervals divide error across all declared times and both stratifications. Neither supplies a confidence guarantee for an individual frame or for a price-selected subgroup.

The conservative screen requires both the fixed NN coordinate-sensitivity endpoint and the selected calibration-frequency endpoint to clear the price and reserve. Coordinate rounding measures numerical sensitivity, not model-error coverage. White map cells lack support; they do not have zero uncertainty.

The calibration-only targeting score weights interval/price crossings by observed cell frequency. It is a decision-sensitivity heuristic, not expected value of information or a training allocation proven to help. No priorities are applied to the NN. The exposure cap limits one observed quote plus reserve relative to current paper cash; its guarantee concerns that hypothetical entry loss, not future drawdown.

Policy choices use development data only. The later recorded cohort was reserved from opportunity-policy selection, but had already been collected for other research. This is offline reused-data evidence, not a prospective trial. The current-NN control is its edge rule at matched fixed entries, not a replay of the original live buyer's earlier purchase timing. Other entry times are separate exploratory scenarios.

Paper settlement charges the recorded quote. Reserves screen decisions and exposure; they are not observed fees. No actual fills, market impact or account profit are inferred. No collection, fitting, orders, new accounts or default-model replacement occurred.

See [the method and statistical sources](../../docs/opportunity-study.md) for the declared gates and limitations.
