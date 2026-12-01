# Ball tracking, probability, and decision replay

The current pipeline reads public positions, tracks independent drops and estimates `P(right)` from the latest causal state.
The packaged default is the position-only classifier described in [auto-bet](auto-bet.md#exactly-which-model-is-the-default).
Physical forecasts are explicit research alternatives using upstream gravity, one shared bounce coefficient and seeded pin nudges.

## Capture and track

Use [capture](research.md#capture-100-drops) to retain public events and settlements. Each round preserves its board,
source positions, frame numbers and receipt timing. The tracker separates resets, incomplete drops and missing settlement;
partial motion is retained but excluded from supervised learning. Buffered future positions cannot become current features.
See [protocol evidence](development.md#protocol-evidence) for the distinction between received and displayed frames.

The default classifier uses the latest observed x/y directly. Optional velocity and acceleration features use trailing quadratic
fits within one round. Positions are divided by board width and height; derivative inputs use those same axis scales and remain
signed. These transformations are implemented by the application. PyTorch does not automatically normalize inputs.
The sigmoid output is already a side probability, with `P(left) = 1 - P(right)` and no inverse scaling.

## Compare on whole drops

| Comparison                              | Implemented evidence                                                                                                          |
| --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Position, velocity and temporal inputs  | [Future-randomness and input study](replay-studies.md), including repeated training seeds.                                    |
| Network width, depth and local fields   | [Architecture studies](architecture-studies.md), with separate fitting, validation and test cohorts.                          |
| Physics and learned contact corrections | [Necessity](nn-necessity.md) and [hybrid](hybrid-contact.md) studies, with unavailable forecasts and runtime limits retained. |
| CPU and GPU inference                   | [Completed processing latency](latency-studies.md), separating preload, first call and steady calls.                          |
| Purchase filters and recorded quotes    | [Opportunity study](opportunity-study.md), with hypothetical returns separate from fills.                                     |

Partition complete drops before constructing prefixes. Fit on training drops, select on validation and freeze every model before
held-out scoring. Prefixes from one drop are correlated and do not increase the independent sample count.
The [physics refresh](../studies/physics-refresh/README.md) retains matched reruns; reuse of earlier test cohorts is exploratory.

Report Brier score, categorical accuracy, coverage and whole-drop uncertainty together. The default's sigmoid output is a learned
probability estimate; its numeric range alone does not establish calibration. Coordinate-rounding sensitivity, sampled future paths
and held-out calibration intervals answer different questions. See [uncertainty](uncertainty.md).

## Decide and retain outcomes

[Auto-bet](auto-bet.md) applies the selected model, fresh-frame checks, observed price filters, probability/edge thresholds and hard
share/point budgets. Orders require explicit authorization. Decision-time quotes do not guarantee execution charges, and failed or
uncertain orders are never retried automatically. Dry-run preserves the same decision inputs without submitting purchases.

Retain forecasts before settlement and score them afterward. Keep hypothetical quote-based returns, confirmed share outcomes and
actual account cash changes separate. Account changes can include unresolved exposure or concurrent activity.
The [live metrics guide](research.md#live-session-metrics-and-plots) defines those records and plots.

## Interpreting future-path ensembles

At an observed state, an ensemble can propagate weighted candidate states through the upstream stepping law and average their
right-side outcomes. The [replay study](replay-studies.md) uses full mechanical snapshots for controlled future draws; the
[hybrid study](hybrid-contact.md) reconstructs finite state hypotheses from observed positions.

Branching after every contact grows rapidly. A finite grid or sampled ensemble covers only its declared support and resolution;
pruning or resampling must retain weights and unresolved mass. A terminal-value NN could estimate the remaining right-side
probability for each surviving state, but that combined estimator has not been implemented or validated here.
Future pin draws and unobserved velocity remain uncertainty sources even under the simplified physics law.
