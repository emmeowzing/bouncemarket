# Reading the uncertainty in saved studies

The figures distinguish coordinate-rounding sensitivity from statistical uncertainty. Original point forecasts, outcomes,
score cohorts and raw measurements remain unchanged. Retrospective bands are presentation evidence, not originally issued
probabilities or executable trading guarantees.

## Coordinate rounding

A 0.1-pixel rounding step means each recorded coordinate may vary by plus or minus 0.05 pixels. Green NN bands propagate this
box through the fixed causal feature transform and fixed network. Polynomial derivative features use the absolute linear
weights of their least-squares derivative, including shared-position subtraction. Affine layers use interval propagation;
activation ranges and floating-point padding are retained in the implementation. This is a conservative numerical sensitivity
calculation, not a formal floating-point proof or an interval over fitted network parameters.

Motion plots propagate coordinate boxes through the actual finite-difference stencils. The animation uses three observed
positions and backward derivatives, with per-component velocity radius `2 * step * fps` and acceleration radius
`2 * step * fps^2`. Vector trails contain past samples only. Fixed full-round axis limits stabilize the display. Position-only
records do not measure spin. Candidate spin remains a model result, and the published-step solver has no spin state.

Contact MSE ranges hold admitted contact identity, normal direction and timing fixed. They omit contact-selection and one-frame
timing ambiguity. Input sensitivity does not enclose all physical-model error or hidden forces.

## Statistical intervals

Gray probability bands estimate held-out outcome frequency in predeclared tenth-depth and tenth-probability bins. Each
independent drop contributes its first observation in a depth bin. Training identities, identical training motion and the
plotted drop are excluded. Empty strata are hatched. A band can exclude the raw NN output because it estimates a cohort
frequency, not that one output's unknown true probability. Legacy training bindings leave calibration unassessed.

Accuracy, corner reversal fractions, visit frequencies and conditional right-outcome fractions use pointwise 95% exact
Clopper-Pearson intervals through [SciPy's binomial API](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html).
Brier scores, distribution means, mean endpoints and local-contact MSE use 1,000 seeded percentile-bootstrap replicates.
Resampling units are independent drops or independent synthetic launches, never repeated prefixes or individual contacts.
These intervals assume the sampled drops represent the named cohort; temporal drift can violate that assumption.

Brier decomposition resamples all terms jointly and rebuilds equal-probability groups in every replicate. The identity
`BS = reliability - resolution + uncertainty` holds within each replicate. Separate marginal interval endpoints do not obey
that identity. Exact or explicitly rounded probability groups and original full-precision point scores are preserved.
Small samples and singleton groups still limit interpretation. Legacy reports gain intervals only when original full forecast
digests and selected scores match retained committed predictions or source-bound fixed-model replay. Otherwise bounds remain
explicitly unavailable.

Staged adaptive learning uses a different construction. For scores in `[a, b]`, the interval at sequential look `t`, based on
`n` scores, has radius `(b - a) * sqrt(log(40 * t * (t + 1)) / (2 * n))`, clipped to `[a, b]`. It applies the two-sided
Hoeffding-Azuma bound with error budget `0.05 / (t * (t + 1))`. Summing these budgets gives 0.05 for one complete curve.
Trailing windows use their original full-series look, and paired gains use range `[-1, 1]`. The target is the average
conditional expected score of predictions fixed before each outcome, including adaptive predictors. It does not estimate
future policy-retraining variability or provide joint coverage across methods and metrics. See van Handel's
[Probability in High Dimension, Corollary 3.9](https://swh.princeton.edu/~rvan/migrated-to-math-2018-06-20/APC550.pdf) and the
broader [confidence-sequence framework](https://doi.org/10.1214/20-AOS1991).

Endpoint-map intervals describe sampling under the retained synthetic launch prior and fixed solver. Adjacent cells share
launches, so intervals are pointwise. Conditional cells below the original support threshold stay white. Each uncertainty
colorbar states its own interval-width scale. These maps do not condition on rounded live observations and do not assess
live-model calibration.

## Replaying retained figures

From the repository root with the locked development environment installed:

```bash
poetry run bouncemarket render-studies --input studies --uncertainty-only \
  --corner-model studies/features/data/model-position.json \
  --dataset studies/development/data/2026-11-28 \
  --dataset studies/historical/data/2026-11-28 \
  --dataset studies/live-comparison/data/2026-11-28 \
  --dataset studies/corner-cases/data/2026-11-28 \
  --dataset studies/synthetic/data/candidate-1000 \
  --dataset studies/synthetic-1000hz/data/legacy-input \
  --output build/uncertainty-replay
poetry run bouncemarket likelihood-study \
  --report studies/endpoint-likelihood/data/likelihood.json \
  --output build/endpoint-replay
poetry run bouncemarket render-studies \
  --staged-report studies/staged-live-50/data/progress.json \
  --output build/staged-replay
```

Organized replay checks original figure ownership and numerical equality before publishing the completed staging tree.
It uses retained weights and records without fitting or collection. Source-bound JSON retains interval methods, independent
sample counts and missing-evidence reasons. Endpoint replay never calls the physical solver. GIF replay uses the existing
`mesh-study --replay` input contract in the [research guide](research.md).
