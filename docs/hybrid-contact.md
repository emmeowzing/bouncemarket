# Native contact models and sequential hypotheses

The hybrid study compares a passive learned contact law inside the published 240 Hz simulator. It uses measured history to
constrain separate candidate states, prunes paths that disagree with later positions and retains unfinished outcomes as unknown mass.
Its two learned inputs are incoming normal speed and absolute tangent speed. Pin identity, global position, time and settlement
cannot select a learned connection.
This retained search uses the deterministic zero-nudge control. The active motion tracer separately retains upstream seeded pin
nudges. A learned restitution correction is an explicit research alternative; it does not change the packaged position classifier.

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

The [objective reference](model-objectives.md#native-contact-nn-position-box-reconstruction) defines the full reconstruction
equation, every index and variable, equal-drop weighting, rounding-box units and the distinction from the legacy speed target.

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

The packaged default is the basic position-only neural classifier. Contact methods remain optional research artifacts.
Local contact MSE, reused outcomes and a larger network alone do not qualify a replacement. Retrospective source-rule close timing
and hypothetical finite-support decisions do not establish actual order execution or live profitability.

## Refine and qualify a candidate

By default, `refine` reuses four frozen laws: published restitution, native shallow, legacy-proxy shallow, and the prior selected law.
For each it compares the original earliest-anchor policy with a recent-anchor policy that explicitly replaces exhausted finite support.
Rejected trajectories remain rejected; recovery starts a new conditional state prior and discards the earlier history constraint.
Existing artifacts retain their original behavior because these new inference controls default to off/earliest.

The comparison uses existing complete real captures and their matching `automation-events.jsonl`, without acquisition, naming,
contact-weight fitting, orders, or a default-file change. Only public `quote_forecast` frame/admission fields enter replay; account and bet payloads
are excluded. At each nominal cutoff, all methods see the last actually announced frame at or before that time and its actual
betting-open flag. Buffered future positions and later settlement are removed from every predictor input.
Every intermediate stream announcement is processed in order before a scoring cutoff reads its already issued forecast.
This preserves live conditioning, compute opportunities and reanchoring; scoring at four times does not thin the input stream.

From a clean committed checkout with the locked Poetry environment, replace `captures/recorded-session` below with an existing
session containing at least 70 new complete drops and its original automation event stream. Supply directories in capture order;
within each directory, the collector's round filenames determine order. Original development/test motion and direct-model training
motion are rejected, including renamed copies. Choose a new output directory for each attempt.

```bash
poetry run bouncemarket --device cpu hybrid-study --output build/refined-contact refine \
    --prior-report studies/hybrid-contact/data/hybrid-report.json \
    --data captures/recorded-session \
    --market-events captures/recorded-session/automation-events.jsonl \
    --selection-rounds 20 --calibration-rounds 10 --forecast-ms 100 --seconds 1200

poetry run bouncemarket hybrid-study --output build/refined-contact refinement-results
```

The first 20 new drops choose the frozen law/anchor policy. The next 10 choose global shrinkage from `0, 0.25, 0.5, 0.75, 1`
and support regularization from `0, 4, 16, 64`. A support strength `s` scales the point estimate's distance from 0.5 by `n / (n + s)`,
where `n` is the surviving finite-sample count. This is a calibration heuristic, not an IID posterior or additional physical mass.
The operational range still contains the raw finite-state support; calibration never narrows it. The candidate bytes and calibration
are saved before the remaining confirmation drops are evaluated.

```mermaid
flowchart TD
    Frozen["Existing frozen contact laws<br/>No weight refitting"] --> Select["First 20 new independent drops<br/>Choose law and anchor policy"]
    Select --> Calibrate["Next 10 new drops<br/>Freeze point and support calibration"]
    Calibrate --> Save["Save candidate bytes, digest and freeze time"]
    Save --> Confirm["Remaining untouched drops<br/>Compare at identical observed-open cutoffs"]
    Confirm --> Gate{"At least 40 eligible drops<br/>Positive paired Brier interval<br/>Accuracy does not decrease<br/>Availability and latency pass?"}
    Gate -->|No| Retain["Record failed gates<br/>Keep current packaged default"]
    Gate -->|Yes| Qualified["Candidate qualifies for reviewed promotion<br/>Command still leaves default unchanged"]
```

Qualification uses the predeclared three-second cutoff, at least 40 eligible confirmation drops, a strictly positive paired 95-percent
Brier-gain interval versus the current default, nondecreasing classification accuracy, at least 95 percent of the control's on-time
availability, and a full-call 95th-percentile latency within the declared allowance plus its five-millisecond quantum margin.
Missing/late forecasts retain the same neutral fallback for scoring and their missing coverage remains visible.

`specification.json` binds all partitions, actual cutoffs, input/source digests and runtime versions. `candidate.json` and `selection.json`
freeze the selected artifact before confirmation; `refinement-report.json` retains every result and unmet gate. The read-only
`refinement-results` command rechecks candidate bytes, complete cohort/method/cutoff coverage, metrics and qualification.
An unsuccessful confirmation is retained; changing a candidate after seeing it needs a separate untouched confirmation cohort.

The optional `--methods`, `--candidates`, `--history-frames`, and `--anchor-policies` flags predeclare a smaller work-allocation grid.
Their Cartesian product is limited to 16 cases. Omitted population/history flags inherit the prior report's values.
`--market-events` accepts multiple original streams when `--data` combines capture sessions; all bytes and chronological directory
order are retained in the specification. Reusing an exposed confirmation cohort makes it development data for later work.
For a work-allocation comparison, `--methods published-physics native-shallow --candidates 8 16 --history-frames 30 120 --anchor-policies recent-recovery` declares eight cases without refitting weights.

## Current confirmation evidence

The first continuous-announcement refinement used 90 new complete drops: 20 for selection, 10 for calibration, and 60 for
confirmation. At the three-second cutoff, 58 confirmation drops had an actually observed open market.
The selected native shallow law has four ReLU hidden units and 17 contact parameters, using incoming normal speed and absolute
tangent speed. Recent-anchor recovery and point/support calibration were frozen before confirmation.

| Metric at the matched three-second cutoff | Current position classifier | Refined native contact candidate |
| ----------------------------------------- | --------------------------- | -------------------------------- |
| Brier, including neutral fallback         | 0.224857                    | 0.242639                         |
| Classification accuracy                   | 62.1%                       | 51.7%                            |
| On-time available forecasts               | 58 / 58                     | 52 / 58                          |
| Full-call 95th-percentile latency         | 1.8 ms                      | 112.5 ms                         |

The paired current-minus-candidate Brier gain was `-0.017782`, with 95-percent interval `[-0.071943, 0.040961]`.
The candidate failed the score, accuracy, availability, and latency gates, so the packaged default stayed unchanged.
Its mean unfinished finite support was 83.4 percent. This suggests work allocation as the next test; it does not establish
that a larger contact network would improve outcomes. The numerical receipt digest is
`add630c74a00e70b2498fe1bf2a0dfdb112b4743a3d6621e0ed8e7ddad112565`, bound to implementation
`b9bd352e82e35db5a348ac244bd623d372e2c021`. The account-bearing source stream remains private.

Further contact refinement was stopped in favor of the basic NN. The follow-up forecast-only acquisition was cancelled and its
planned eight-case work-allocation comparison was not run. The failed confirmation remains evidence; the partial follow-up capture
does not establish a result. The packaged classifier and its weights are unchanged.

The [confirmation plot](../studies/hybrid-contact/refinement-confirmation.png) and
[complete public comparison evidence](../studies/hybrid-contact/data/refinement/) retain the result in the project.
The export contains public motion and frame/admission projections; account and order payloads are excluded.
Use `render-studies --summaries-only --input studies --output studies` from the locked environment to redraw it without inference.
