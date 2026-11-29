# Native contact models and sequential hypotheses

The hybrid study compares a passive learned contact law inside the published 240 Hz simulator. It uses measured history to
constrain separate candidate states, prunes paths that disagree with later positions and retains unfinished outcomes as unknown mass.
Its two learned inputs are incoming normal speed and absolute tangent speed. Pin identity, global position, time and settlement
cannot select a learned connection.

## Run the retained-data comparison

From the repository root, with the committed Poetry environment installed:

```bash
poetry run bouncemarket hybrid-study --output studies/hybrid-contact run \
    --source-report studies/nn-necessity/data/necessity-report.json
```

Choose an empty destination for a new run. The command reuses the original 80 real drops, retains exact raw-source copies,
fits on the original 45 training drops, and divides the sorted 15 validation IDs into 10 selection and 5 calibration drops.
The original 20 test drops remain excluded from fitting, model selection and calibration. These outcomes were examined by earlier
studies, so this follow-up is exploratory.

The packaged direct classifier used some of the original validation motion in its earlier fit. It therefore appears only in outer-test
and illustrative comparisons, where exact IDs and motion fingerprints are checked for overlap. It does not enter this study's selection
or calibration replay. The retained partitions stay intact.

The fixed-width track has 1-10 hidden ReLU layers, width 32, seeds 7/19/43 and 200 Adam iterations. The separate matched-capacity
track uses exactly 125 weights and biases at every depth. A width-32 shallow model has 129 parameters; 129 cannot represent the
requested two-layer shape, so the exactly matched track has its own declared budget. Query the actual shapes without fitting:

```bash
poetry run bouncemarket hybrid-study architectures --parameters 125
```

Controls include unchanged published restitution, one native-position scalar, five- and seventeen-parameter native contact networks,
the corresponding legacy velocity-proxy fits, the frozen direct position classifier, neutral probability and the original launch mesh.
Every forecast receives the same 100 ms maximum call allowance. Full-call lateness remains an abstention, with a 5 ms quantum allowance.

Selection uses pre-close Brier at three seconds, then descriptive calibration, lateness, coverage, measured latency and capacity.
Missing or late forecasts count at neutral probability in this comparison, with usable-only Brier and coverage shown separately.
The five reserved calibration drops choose a single shrinkage toward 0.5. Weights and calibration freeze before outer replay.
Seed replicates share outcomes and do not increase the number of independent test drops.

## Contact measurement and ambiguity

The older contact target divides finite-frame outgoing and incoming velocity estimates. Those estimates refer to different times;
its pin normal also uses a recorded frame position. The new target reconstructs the measured postcontact positions at native steps.
Three rounded precontact observations define correlated position/velocity polygons, including the semi-implicit gravity kick.
Each sampled joint state retains its own collider, subframe contact timing, normal and restitution response.

Only isolated branches with consistent contact evidence and an affine response check enter fitting. The objective minimizes
post-position error outside coordinate-rounding boxes over separate finite state/timing alternatives, with equal total weight per
training drop. It does not average incompatible trajectories. Windows with no supported branch or excessive residual mismatch remain
in the diagnostic record. This changes the measurement assumptions; it does not establish measurement bias as the real-data cause.

The retained finite alternatives do not enclose every continuous initial state. Their coefficient intervals are conditional on the
sampled state and contact branch. Native position-box loss is a local diagnostic, separate from outcome Brier and live value.

## Sequential inference and its scope

A predictor starts at a three-frame free-flight anchor within its declared history window. Deterministic area samples preserve
position/velocity correlation. Each sample owns a native continuation; every admitted observation can reject it. Native work advances
in bounded round-robin quanta so unfinished paths retain unknown mass. A repeated call for an identical frame returns the issued
forecast without more simulation. Changed or shortened causal prefixes are rejected.

The default retains up to 30 frames of history. When that window expires, the predictor explicitly replaces the state prior and records
a reanchor. Older discarded history is outside the new conditional model. The study also evaluates 6- and 120-frame histories with
unchanged weights. This rolling-state approximation is distinct from the original launch mesh, whose interval bounds remain conditional
on its exact launch prior and physical law. Neither enumerates all imaginable physics.

Finite-support lower/upper shares allocate unfinished sampled mass. They are separate from independent-drop sampling intervals and
held-out calibration uncertainty. Probability revisions are plotted without smoothing; unavailable prefixes remain gaps. The first
three sorted test IDs are declared as illustrations before replay, including failures.

Calibration adjusts the issued midpoint and never narrows the physical support range. The operational range contains both the raw
finite-state bounds and the calibrated probability. Fully unresolved support stays `[0, 1]`, including after shrinkage toward one-half.

## Use the selected artifact

`data/selected-model.json` is a bounded tensor-free artifact with fixed contact weights, history/work choices, calibration and all
development exclusions. The existing `--model` option accepts it in `watch`, `predict`, `live-test` and `auto-bet`.

For a separately authorized fresh confirmation, this records the selected method and packaged direct control on the same drops:

```bash
poetry run bouncemarket live-test \
    --base-url https://bouncemarket.minhanhday.com \
    --model studies/hybrid-contact/data/selected-model.json \
    --comparison-model pkg/bouncemarket/assets/default-model.json \
    --neutral-baseline --rounds 20 --seconds 1800 --prediction-stride 6 \
    --output build/hybrid-confirmation
```

Prerequisite: supply the existing observer through `BOUNCEMARKET_PLAYER_ID` from the established secret-manager environment, or select
an existing encrypted observer with `--player-key`. The command collects public forecasts and actual market-open/quote events; it
does not place orders. Running it is a separate acquisition step. No fresh confirmation is implied by retained-data results.

Explicit `auto-bet` still requires both `--max-orders` and `--max-points`. Recording and buying share the same issued native forecast;
the buyer uses the conditional lower probability for the chosen side, abstains on missing/late support, reserves a full point before
transport and never retries an attempted drop. `automation-events.jsonl` retains quotes, support diagnostics and order outcomes.
Creating a hybrid artifact does not execute this command or change the packaged default.

Inference state retires when a round completes, is abandoned or capture exits, including failed partial-record preservation.
Retirement releases caches and does not turn an incomplete drop into a settled outcome.

## Inspect and replay saved evidence

```bash
poetry run bouncemarket hybrid-study --output studies/hybrid-contact status
poetry run bouncemarket hybrid-study --output studies/hybrid-contact results --method-prefix selected
poetry run bouncemarket hybrid-study --output studies/hybrid-contact render --destination build/hybrid-presentation
```

Status/results are read-only. Rendering uses saved forecasts, weights and measured paths, with no inference, fitting or acquisition.
The report retains capacity/depth comparisons, native reconstruction diagnostics, paired independent-drop Brier intervals, reliability,
latency, availability, history/runtime sensitivities and all predeclared example revisions.

If frozen methods, selection and every main/sensitivity forecast are already retained, finish remaining illustrations and diagnostics with:

```bash
poetry run bouncemarket hybrid-study --output studies/hybrid-contact finish \
    --source-report studies/nn-necessity/data/necessity-report.json
```

This validates the complete forecast grid, original partitions, calibration copies, raw-source hashes and unchanged numerical kernels.
It preserves the original forecast stream and records new phases in a separate exclusive attempt, with original and continuation source
identities. `--attempt 002` selects a new label after an interrupted completion. Earlier fitting or main-replay interruptions require a
new empty run. The dense illustrative domain contains 96 cutoffs; the main comparison retains its four predeclared cutoffs.

The packaged default remains pending a successful fresh independent comparison. Local contact MSE, reused outcomes and a larger
network alone do not qualify it for promotion. Retrospective source-rule close timing and hypothetical finite-support decisions do
not establish actual order execution or live profitability.
