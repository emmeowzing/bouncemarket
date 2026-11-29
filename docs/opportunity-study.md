# Conservative edge around the basic neural network

This offline study asks whether calibration evidence can screen the existing position NN's quoted edge, identify where
more independent observations could affect decisions, and limit hypothetical exposure. It leaves the NN weights and live
buyer unchanged. The [retained study](../studies/opportunity-edge/README.md) contains seven plots, public input projections,
frozen choices and all per-drop decisions.

## Run and inspect

Use the existing locked Poetry environment and commit the implementation first. Supply earlier development directories and
a separate later recorded cohort in actual capture order, with original complete real 60 Hz round files and quote streams.
From the repository root, the original acquisition is:

```bash
poetry run bouncemarket opportunity-study run \
    --development build/live-learning-20261129T175731Z/rounds \
    --confirmation build/contact-confirmation-20261129/rounds \
    --market-events build/live-learning-20261129T175731Z/automation-events.jsonl \
        build/contact-confirmation-20261129/automation-events.jsonl
```

The original mixed streams remain local. Only named public quote fields and complete public trajectories are exported.
Account events, order events and unrecognized fields are discarded. Published inputs support an offline reproduction using
an unused destination:

```bash
poetry run bouncemarket opportunity-study --output build/opportunity-reproduction run \
    --development studies/opportunity-edge/data/calibration/rounds studies/opportunity-edge/data/selection/rounds \
    --confirmation studies/opportunity-edge/data/confirmation/rounds \
    --market-events studies/opportunity-edge/data/public-quotes.jsonl \
    --model studies/opportunity-edge/data/model.json
poetry run bouncemarket opportunity-study results
poetry run bouncemarket opportunity-study priorities --limit 20
poetry run bouncemarket opportunity-study render --destination build/opportunity-render
```

Status, results and priorities validate saved evidence without acquisition or fitting. Rendering copies only declared
numerical inputs, verifies hashes and recomputes decisions before plotting. INFO audit logs use stderr; root --debug enables
diagnostics. Structured summaries use stdout. No command places orders, trains or creates accounts.

## Ownership and causal entry

The unchanged position NN consumes x and y, with its original training-motion fingerprints excluded from every cohort.
Repeated identities or motion are rejected. Calibration uses the first 60 complete development drops, policy selection the
following 30, and later evaluation requires at least 20 complete independent drops. Incomplete drops are counted before
assignment.

Entry times are 1, 2, 3 and 4 seconds. Each is a separate scenario with at most one share per drop. Only the 3-second scenario
selects and qualifies the policy. Entry is the first actual public announcement at or after the nominal time, within 0.25
seconds, actually open with both executable costs supplied. Missing, late or closed entries remain in the assigned-drop
denominator with zero return. No last-before-close observation is retrospectively selected. Inference receives only the
actual prefix, without arrivals, later motion or settlement fields.

## Calibration and screening

Each calibration drop contributes once per cutoff. Two separately considered stratifications use five fixed probability
bins and a coarse 2 by 3 spatial grid. Pointwise exact Clopper-Pearson intervals describe bin outcome frequencies under
independent, stable sampling. Simultaneous intervals allocate error across 44 declared strata: four cutoffs times eleven
bins. Empty bins span zero through one; groups below five independent entries cannot screen a purchase.

The right score is the smaller of the NN coordinate-sensitivity lower endpoint and the calibration cohort's lower frequency
endpoint. The left score uses their complementary upper endpoints. This is a conjunctive heuristic. A cohort interval is
not an individual-frame probability bound, and further price selection may change the outcome frequency. Coordinate
rounding quantifies numerical sensitivity, not calibration error.

Sixteen candidates combine probability or spatial grouping, pointwise or simultaneous intervals, a 0 or 0.02 point reserve,
and a 10% or 20% cash-exposure cap. Each share needs 0.05 points of screened edge after reserve. Quote plus reserve must fit
the cap times current cash and the available cash. Paper settlement charges the observed quote; reserves are not fees.

Selection maximizes log terminal-to-initial cash among candidates with at least five trades and no more than 20% observed
drawdown. Ties prefer lower drawdown, more trades, then the stable key. Without a qualifying candidate a descriptive choice
is frozen with a failed selection gate. Paths start with ten hypothetical points.

## Maps, exposure and qualification

Price maps use each development drop's first open visit to an 8 by 10 fine cell, weighting drops equally. Displayed marginal
prices and executable costs are distinct. Primary-entry calibration maps retain raw edge, screened edge, frequency width,
coordinate sensitivity and support. White cells lack evidence.

The calibration-only training-priority CSV weights interval/price crossings by observed cell frequency. Unsupported cells
have no numerical weight. This decision-sensitivity heuristic neither estimates expected information value nor proves that
targeted training improves the model. It is not applied to the NN. Exposure caps bound hypothetical entry loss, not future
drawdown.

The later comparison includes the chosen policy, the raw NN edge rule with full cash availability, and a raw control with
the chosen exposure fraction. Qualification requires selection support, twenty actual open entries, five candidate trades,
positive paired gain intervals, no increase in observed drawdown and the declared 20% limit. Controls use matched fixed
entries rather than the live buyer's original earlier timing.

The paired-drop 95% percentile bootstrap conditions on observed cash-dependent paper paths and is descriptive. A separate
fixed-look Hoeffding-Azuma interval targets average conditional expected paired quoted-profit gain, allowing adaptive
abstention. One-share return lies in [-1, 1], so paired gain lies in [-2, 2]. At confidence 0.95 its radius is
4 sqrt(log(40) / (2n)), clipped to that domain. Only the primary cutoff qualifies; this is not an anytime or future drawdown
guarantee.

The later cohort predates this opportunity analysis and was used for other research. Excluding it from policy selection
supports an offline comparison, not a prospective confirmation claim. Quotes do not establish fills, market impact or
account profit.

Statistical sources: [SciPy's exact interval API](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html)
and [van Handel, Probability in High Dimension, Corollary 3.9](https://swh.princeton.edu/~rvan/migrated-to-math-2018-06-20/APC550.pdf).
See the [uncertainty guide](uncertainty.md) for separate sampling and numerical-sensitivity targets.
