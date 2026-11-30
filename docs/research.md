# Trajectory research

## Round definition

A round starts when the ball first drops. It ends only after bottom contact and a newly published market result.
The collector retains the idle-to-dropping transition, frame zero, subsequent positions, landing evidence,
and the next settlement update. Consecutive rounds may settle on the same side.

Every reset creates a separate example. Disconnects, missing frames, and resets without settlement leave an
incomplete example. Those records are preserved and excluded from supervised fitting and evaluation.
Velocity and acceleration are never differentiated across a reset or a missing frame.

The observed public replay omits its terminal floor-contact frame. Landing evidence therefore has three explicit states:

| Evidence     | Meaning                                                                                                           |
| ------------ | ----------------------------------------------------------------------------------------------------------------- |
| `observed`   | A recorded center reaches the floor after accounting for ball radius and coordinate rounding.                     |
| `bracketed`  | The final downward step brackets contact within the next frame, and a separate market result confirms settlement. |
| `unobserved` | Available motion cannot establish bottom contact; the example remains incomplete.                                 |

The invariant is enforced in [trajectory records](../pkg/bouncemarket/trajectories/records.py);
live transition ownership is in [round tracking](../pkg/bouncemarket/game/tracking.py).
Each record contains board geometry, frame-indexed positions, nominal frame rate, receipt observations,
launch/result evidence, and completion status. A whole round is the unit of training/test separation.

## Configurable observer identity

Use an existing browser UUID through `BOUNCEMARKET_PLAYER_ID`, or generate a separate retraceable observer.
Each installation or fork must supply its own credential. No maintainer observer file, GnuPG key, salt or UUID is included in the repository.
From the repository root, with GnuPG installed and an existing encryption-capable key available:

```bash
poetry run bouncemarket player-key \
    --base-url https://bouncemarket.minhanhday.com \
    --username example-observer --recipient YOUR_EXISTING_GPG_FINGERPRINT \
    --output .config/local/observer.gpg
```

`--username` is configurable. Replace the labeled recipient with your trusted public-key fingerprint.
The default salt contains 256 bits of randomness. An existing secret-manager `BOUNCEMARKET_PLAYER_SALT` can supply at least 32 UTF-8 bytes instead.
The UUID derives from the origin and NFKC-normalized, trimmed, case-folded username using HMAC-SHA256 and UUIDv5.
The same inputs reproduce the same observer; changing the salt or origin creates another one.
This does not claim or rename an existing named account.

Only GnuPG-encrypted username/origin/salt JSON is persisted, with private permissions.
Retain that file and access to its original recipient key; an ignored local file is not a remote backup.
No UUID or salt is printed. Game commands decrypt in memory when given `--player-key .config/local/observer.gpg`.
The selected game operator receives the derived UUID in its stream query and can associate that observer's requests.
Public trajectory outputs remain plaintext with separately selected storage and retention.

An explicitly present `BOUNCEMARKET_PLAYER_ID` takes precedence, including an empty value that fails validation.
Otherwise `--player-key` overrides optional `BOUNCEMARKET_PLAYER_KEY`. No dotenv file is loaded.
For GitHub Actions, follow the [per-fork setup](research-ci.md#setup) to project your own observer into your repository's protected
environment secrets. Its local encrypted file and decryption key remain yours.

## Capture 100 drops

From the repository root, after creating the observer above:

```bash
poetry run bouncemarket capture \
    --base-url https://bouncemarket.minhanhday.com \
    --player-key .config/local/observer.gpg \
    --rounds 100 --seconds 3600 --output captures/session --resume --plots
```

`--resume` validates existing complete examples and counts them toward the target. Files are published atomically
with private local permissions and exclusive creation. Earlier evidence is never overwritten.
SIGINT/SIGTERM closes the owned connection and preserves the active partial example. Cancellation returns 130;
an exhausted budget before the target returns a nonzero incomplete status.
`--plots` renders newly collected complete rounds after collection so rendering cannot block reception.

Alternatively, omit `--player-key` and supply the existing browser environment input.
The target can be any positive number of drops; each invocation still has a bounded time budget.
Collection places no orders. The operator receives the selected player UUID used for its stream.
Only the public projection is retained: player names, balances, trades, leaderboard records, and credentials are excluded.
The resulting public projections are plaintext; encryption and retention are not managed by this CLI.
Use ignored `captures/` storage or another deliberately selected local destination.

## Import history

Replace `PUBLIC_SHARE_ID` with the identifier from a known public replay card:

```bash
poetry run bouncemarket import-replay \
    --base-url https://bouncemarket.minhanhday.com \
    --share-id PUBLIC_SHARE_ID --output captures/history/round-imported.json
```

The importer reads public metadata, projects motion and settlement, and discards player/trade fields.
Historical receipt timestamps are unavailable. The frontend fetches the current board for historical playback;
this protocol does not independently provide the board version used at the original drop.

For a batch, put known public share IDs in a JSON string list:

```bash
poetry run bouncemarket import-history \
    --base-url https://bouncemarket.minhanhday.com \
    --manifest public-share-ids.json --output captures/history --resume
```

Repeated `--share-id` arguments are also supported. The observed frontend has no public all-drops index;
the importer retrieves the explicitly selected cards. See the [endpoint inventory](endpoints.md).

## Physical model and identification

The CPU tracer uses [Pymunk rigid-body contacts](https://www.pymunk.org/en/latest/pymunk.html): a finite-radius rotating ball,
circular pins, leaning walls, and the bucket divider. Bounded integration substeps remain distinct from the unknown server solver.

| Term                       | Model and units                                              | Identification boundary                                                         |
| -------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------- |
| Gravity                    | Downward pixels/second squared                               | Fitted from collision-free polynomial windows.                                  |
| Horizontal forcing         | Constant pixels/second squared                               | Fitted; confounded with some wind effects.                                      |
| Linear atmospheric drag    | Inverse seconds, acting on wind-relative velocity            | Fitted jointly with gravity and quadratic drag.                                 |
| Quadratic atmospheric drag | Inverse pixels, multiplying relative speed and velocity      | Separate identification requires enough velocity variation.                     |
| Wind                       | Horizontal/vertical pixels per second                        | Explicit model input; not independently resolved by the current fit.            |
| Pin elasticity             | Normal restitution                                           | Estimated from geometry-supported pre/post-contact speeds.                      |
| Wall/divider elasticity    | Separate normal restitution                                  | Estimated when suitable contacts exist.                                         |
| Contact friction           | Coulomb coefficient with angular momentum exchange           | Explicit input; position-only data does not uniquely resolve friction and spin. |
| Spin / Magnus lift         | Angular velocity and spin-relative-velocity lift             | Supported by tracing; unobserved spin remains an uncertainty.                   |
| Process noise              | Optional synthetic per-frame acceleration standard deviation | An explicit experiment input, never silently declared present on the server.    |

Coefficients describe acceleration or force per unit mass. Mass, air density, and drag coefficient cannot be recovered separately
from position data alone. Inferred contact candidates have one-frame timing uncertainty. Pin coordinates and radii come from the board.
The fit excludes windows whose travel could conceal a sub-frame collision; design rank, conditioning, residuals,
contact counts, and unidentified terms remain in its report.

```bash
poetry run bouncemarket fit --input captures/history/round-imported.json --output build/one-round-fit.json
poetry run bouncemarket fit --dataset captures/session --output build/physics-fit.json
```

A single-round fit is retrospective. Dataset fitting splits complete rounds before evaluation.
Neither establishes exact server physics merely by returning coefficients.

`launch-study --dataset PATH --output build/launch-evidence.json` measures horizontal span and acceleration before the earliest possible
pin contact. If every training round has at least twelve frame-zero constant-x positions, calibration constrains lateral acceleration
to zero and records the unresolved sub-quantization forcing. Otherwise it keeps the lateral fit channel.
`contact-study --input ROUND --parameters FIT --output studies/first-contact` compares original and zero-lateral-force paths,
then restarts from measured precontact state for a restitution/friction grid and a separate following-window check.
Position-only captures do not uniquely distinguish rolling, spin and contact friction.

## Forecast initial and live motion

```bash
poetry run bouncemarket predict \
    --input captures/history/round-imported.json --frame 10 \
    --parameters build/physics-fit.json --ensemble 16 --output build/forecast.json

poetry run bouncemarket watch \
    --base-url https://bouncemarket.minhanhday.com \
    --parameters build/physics-fit.json --model build/model.json \
    --events 100 --seconds 60 --prediction-stride 30
```

The first forecast needs three measured prefix frames. Later live updates use the same prefix contract.
Only frames at or before the announced server frame enter features. Buffered future positions are excluded.
Optional ensembles perturb initial position and derived velocity under the declared quantization assumption.
An explicit `--process-noise` tests a hypothetical acceleration-noise alternative.
Reports retain seeds, member counts, path quantiles, and landing probability bounds when some members do not land.
These are conditional projections; force, material, hidden-spin, and solver uncertainty remain explicit.

## Train and test stored or new rounds

```bash
poetry run bouncemarket train --dataset captures/session --output build/model.json
poetry run bouncemarket evaluate --dataset captures/session --model build/model.json --output build/test.json
poetry run bouncemarket evaluate --dataset captures/new-session --model build/model.json --output build/new-data-test.json
```

Whole-round assignment precedes prefix feature construction. Evaluation excludes all original training rounds.
Safe JSON artifacts contain CPU weights, source digests, exact partition identities, fixed seeds/epochs,
and held-out accuracy/Brier evidence. No executable pickle is loaded.
Per-round predictions at several cutoffs provide play-by-play evaluation.

[Neural losses and selection criteria](model-objectives.md) defines cross-entropy fitting, Brier and accuracy evaluation,
the live adoption gate, and both contact-model losses with complete symbol keys and units.

Repeat `--dataset` for historical, live, or mixed inputs:

```bash
poetry run bouncemarket train \
    --dataset captures/history --dataset captures/session \
    --features acceleration --derivative-window 9 --output build/mixed-model.json
```

Identical motion under different filenames or source labels is deduplicated when combining datasets.
Training-motion fingerprints prevent renamed copies from becoming test evidence. Source counts remain explicit;
a source with very few examples may occur only in one partition.
Version-one model files remain readable with their original four-feature contract; their older metadata lacks motion-fingerprint coverage.
New models mark canonical numeric motion bindings explicitly. Older models without that marker retain a legacy binding label:
models trained directly from integer-valued in-memory geometry may miss renamed overlap after JSON reload and should be rebuilt
from their original training records. Existing model weights alone cannot repair those historical bindings.

`--features position` uses x/y. `velocity` adds vx/vy, and `acceleration` adds ax/ay.
Derivatives use a trailing quadratic fit over up to `--derivative-window` measured frames, never future coordinates.
The window is configurable from three to 121 frames. Longer windows reduce some measurement noise but can smooth away real contact changes.
Retrospective acceleration plots use full-round finite differences, separate from causal NN inputs.

```bash
poetry run bouncemarket feature-study \
    --dataset captures/history --dataset captures/session \
    --windows 3 9 --epochs 200 --output build/feature-study
```

The default comparison saves five models: position, and velocity/acceleration with each selected window.
All use the same whole-round split, seed, and epoch budget. These are exploratory validation results;
selecting a winner from them requires another independent final test set.

Capture a test sample once and reuse its exact records across methods:

```bash
poetry run bouncemarket feature-study \
    --dataset captures/development \
    --evaluation-dataset captures/test-sample \
    --windows 3 9 --epochs 200 --output build/matched-test-study
```

The external sample must be disjoint from all development training and validation motion.
Every method uses the same records, labels, prefix/depth cutoffs, and round partitions, with shared input fingerprints in the receipt.
This separates acquiring drops from comparing methods and avoids collecting a different sample for each variant.

## NN confidence and accuracy versus depth

```bash
poetry run bouncemarket model-study \
    --dataset captures/history --dataset captures/session \
    --model build/mixed-model.json --examples 3 --every 3 --output build/nn-study
```

`confidence-*.png` plots P(right) from zero to one throughout selected drops, with the decision threshold and published result.
Axes and companion CSV display two decimal places; JSON retains full precision.
Training curves are labeled as resubstitution. Unseen curves exclude training IDs and known matching motion.
Historical, live, and synthetic sources remain separate groups.
`accuracy-depth.png` plots accuracy and Brier score at each first physical-depth crossing, with counts in the JSON report.
Each drop contributes at most one forecast per threshold, so repeated bounces do not inflate the independent sample count.

For a genuine small online test:

```bash
poetry run bouncemarket live-test \
    --base-url https://bouncemarket.minhanhday.com \
    --player-key .config/local/observer.gpg --model build/mixed-model.json \
    --rounds 3 --seconds 180 --prediction-stride 15 --output build/live-test
```

`online-predictions.jsonl` flushes each forecast before a result event is recorded.
Complete rounds and interrupted partials are retained; only settled unseen rounds receive scores.
`live-confidence.png`, `live-accuracy-depth.png`, and `online-evaluation.json` use actual received cutoffs.
Later offline forecasts do not replace those observations. Two or three drops exercise the workflow;
they provide a small sample rather than a reliable general-accuracy estimate.

## Brier components versus time

Use the original committed online probabilities without collecting another sample:

```bash
poetry run bouncemarket brier-study \
    --input build/live-test/online-evaluation.json --output build/brier-online
```

`brier-time.png` has three panels for reliability, resolution, and uncertainty against observed seconds since launch.
The exact empirical identity is `BS = reliability - resolution + uncertainty`.
Reliability measures squared calibration error; resolution measures differences between conditional outcome frequencies;
uncertainty is the outcome base rate multiplied by one minus that rate.
The implementation groups identical issued probabilities, following the
[Murphy decomposition and its binning qualification](https://doi.org/10.1175/2007WAF2006116.1).

Every checkpoint uses one latest available forecast per drop from the same fixed cohort, shared by all selected methods.
The common interval ends at the earliest last forecast; no future probability is interpolated or continued past that interval.
The motion clock is frame divided by FPS, separate from local receipt delay. Adjacent checkpoints share outcomes.
Uncertainty therefore stays constant, and singleton probability groups can make resolution equal uncertainty.
Three drops give descriptive empirical terms with substantial sampling limitations.

Compare saved feature models on one captured dataset without fitting them again:

```bash
poetry run bouncemarket brier-study \
    --model build/matched-test-study/model-position.json \
    --model build/matched-test-study/model-velocity-3.json \
    --dataset captures/test-sample --output build/brier-methods
```

These curves are labeled retrospective unseen replays. Any drop known to have trained any selected model is excluded from all methods,
including renamed copies with matching motion. Legacy models without motion-training bindings receive an explicit limited-coverage label.
`brier-time.csv` and `brier-study.json` retain full-precision values, actual frame selections,
forecast ages, group counts, input digests, and renderer/palette bindings. New `live-test` runs also save this study under `brier/`.
`--time-step` defaults to 0.25 seconds, with at most 10000 shared checkpoints.
Optional `--probability-decimals 1` decomposes explicitly rounded probabilities; the original raw Brier score remains separate.
This avoids treating ordinary bin averages as an exact decomposition of unrounded continuous forecasts.

## Complete local refresh

Run a complete CPU campaign from the repository root with the locked environment, an existing encrypted observer,
and the public share ID of each historical segment selected for training:

```bash
poetry run bouncemarket refresh \
    --base-url https://bouncemarket.minhanhday.com \
    --player-key .config/local/observer.gpg \
    --share-id PUBLIC_SHARE_ID \
    --development-rounds 20 --test-rounds 10 --seconds 1200 \
    --seed 7 --epochs 200 --prediction-stride 30 \
    --output build/refresh-new --studies-output studies
```

Replace `PUBLIC_SHARE_ID` with the same previously selected public replay ID; repeat `--share-id` for multiple segments.
Choose a new output directory. The command re-reads board geometry, re-fetches those exact historical replays,
collects the requested live development rounds, and fits the physical and five neural feature models locally.
Historical examples stay in training, while whole live development rounds form the internal validation partition.
Every model is fixed before a separate later live collection starts. No synthetic records enter these real-data models.

`--studies-output` defaults to `studies` and must be empty before collection starts. After scoring, the command exports plots directly
under `studies/<study-name>/` and results beneath that study's `data/`; original raw copies are retained under `data/<acquisition-date>/`.
The internal campaign directory below remains the computation and recovery record. See [the study guide](../studies/README.md)
for mesh GIF controls, saved-data rendering, symmetric corner cases and the measured findings.

The shared live sample compares position, velocity windows 3/9, acceleration windows 3/9, fitted physical tracing,
the conditional published-solver interval mesh, and a constant 50/50 baseline.
Every prediction records its announced frame, P(right), explicit left/right pick, and computation delay before a later settlement is admitted.
Unlanded candidate traces and inconsistent server-model support produce explicit abstentions.
The interval method retains its bounds and unresolved mass beside the midpoint decision; agreeing sampled starts do not certify a cell.
Forecast calculations run synchronously and can delay reception; the audit retains those timings rather than claiming executable trading latency.

All methods share the received cutoffs and later drops. Training IDs and known matching motion from any method are excluded from every score.
Per-method scores retain actual issued observations; the combined Brier curves use only the common eligible cohort and time interval.
The command places no orders. Picks and probabilities are prediction evidence, not purchases or measured game-point profit.

| Location under the output directory                | Contents                                                                                                                |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `board.json`, `history/`, `development/`           | Fresh geometry, re-fetched historical segments, and live development records.                                           |
| `development-inputs.json`, `physics-fit.json`      | Required historical membership, exact development IDs, coefficients, fit diagnostics, and validation residuals.         |
| `models/`                                          | Five CPU JSON models, identical partition evidence, and the internal feature-comparison plot.                           |
| `forecast-methods.json`                            | Method bindings, training budget, and timestamp saved before live testing.                                              |
| `live/rounds/`, `live/online-predictions.jsonl`    | One shared later collection and forecasts flushed before settlement, including abstentions and interval diagnostics.    |
| `live/<method>/`, `live/brier/`                    | Per-method online confidence/depth plots and scores; matched common-cohort Brier components.                            |
| `live/brier-complete-methods/`                     | Separate full-coverage time comparison when another method abstained; the all-method interval remains available.        |
| `motion/<round>/`                                  | Trajectory, velocity, acceleration, receipt timing, residual plots, and full ephemerides for every complete real round. |
| `neural/<method>/`, `evaluation/`, `brier-replay/` | Fixed-model retrospective traces, source/partition groups, later-sample scores, and matched replay Brier curves.        |
| `distributions/`, `sample-sizes/`                  | Bounce, landing and speed histograms with means, including common available sample sizes 5/10/20.                       |
| `historical-ensemble.json`                         | Sixteen-member quantization-uncertainty forecast from the selected historical prefix.                                   |
| `synthetic-*`                                      | Separate reflecting-wall control, clean/noisy pin simulations, derivative comparison, and synthetic distributions.      |
| `refresh.json`                                     | Actual counts, partition/input/source bindings, completion status, and artifact digests.                                |

An explicitly supplied `--development-dataset PATH` reuses an already acquired live collection instead of collecting it again.
It must contain exactly `--development-rounds` complete live rounds with the fresh geometry; its original files remain in that selected location.
The selected history is still fetched again and the later live test is still new. The receipt distinguishes this mode.
Collection budgets apply separately to development and live test capture. Incomplete records remain on disk;
an unmet target or failed stage returns nonzero and does not establish a complete refresh. Earlier completed evidence is preserved.

For a manual shared comparison using models already fitted before the sample:

```bash
poetry run bouncemarket live-test \
    --base-url https://bouncemarket.minhanhday.com \
    --player-key .config/local/observer.gpg \
    --model build/models/model-position.json \
    --comparison-model build/models/model-velocity-3.json \
    --parameters build/physics-fit.json --calibration-dataset captures/development \
    --server-model --neutral-baseline \
    --rounds 10 --seconds 1200 --prediction-stride 30 --output build/live-comparison
```

Repeat `--comparison-model` and `--calibration-dataset` as needed. Calibration datasets must include every original fitting record
so training-motion exclusions can be reconstructed. Ordinary single-model `live-test --model ...` retains its original report layout.
The [README variable reference](../README.md#ball-simulation-variables) lists each physical, observation, integration, and NN input.

`brier-study` also accepts repeated `--input` paths to compare already committed online reports without collecting or forecasting again.
This can retain a useful common interval for fully available methods when an abstaining method restricts the all-method comparison.
Selection is based on availability, not observed score; both scopes remain explicit.

## Compare runs and sample sizes

```bash
poetry run bouncemarket compare \
    --dataset captures/run-a --dataset captures/run-b \
    --label "Run A" --label "Run B" \
    --sample-size 10 --sample-size 25 --sample-size 100 --output build/run-comparison
```

Choose any positive sample sizes available in each dataset. Omitting `--sample-size` uses all complete drops in each run.
Sampling selects the first N complete records in stable filename order; it does not claim random or chronological sampling.
Each size gets common-bin histograms for bounce/reflection counts, final horizontal position, absolute minimum speed,
and absolute maximum speed. Every distribution has a vertical mean line. Numbered pages preserve additional runs.
`distributions.json` retains all selected drop metrics, means, bins, left/right counts, and source categories.

Speed is the nonnegative norm of vx/vy in pixels/second, including launch, so the minimum can be near zero.
Acceleration extrema are retained as well. Bounces are geometry-supported inferred pin/wall/divider contacts with
one-frame timing uncertainty. They do not claim exact server impulse counts; bottom settlement is separate.

Exercise the pipeline offline with known synthetic force/noise truth:

```bash
poetry run bouncemarket simulate --rounds 8 --output build/synthetic
poetry run bouncemarket simulate --rounds 8 --process-noise 500 --output build/synthetic-noisy
poetry run bouncemarket train --dataset build/synthetic --output build/synthetic-model.json
```

Each synthetic round has an independent seed. Growing a batch preserves earlier examples.
`simulation.json` retains force parameters, measurement/process noise, quantization, and content digests.
Synthetic scores do not measure live-game accuracy.

## Optional studies and play-by-play

```bash
poetry run bouncemarket analyze --dataset captures/session --output build/studies
poetry run bouncemarket analyze --input captures/history/round-imported.json --output build/history-study
poetry run bouncemarket replay --input captures/history/round-imported.json --model build/model.json --every 10
```

Each complete round can produce:

| Artifact             | Evidence                                                                                                       |
| -------------------- | -------------------------------------------------------------------------------------------------------------- |
| `trajectory.png`     | Measured path, pin geometry, and candidate physical prediction.                                                |
| `velocity.png`       | Full-round horizontal velocity, vertical velocity, speed, contact markers and a separate candidate-spin panel. |
| `acceleration.png`   | Derived acceleration versus fitted continuous forces.                                                          |
| `timing.png`         | Relative arrival jitter and future buffering; unavailable historical timing stays missing.                     |
| `residuals.png`      | One-step flight discrepancies versus the assumed rounding scale.                                               |
| `ephemerides.csv`    | Every frame's time, position, velocity, and acceleration.                                                      |
| `candidate-spin.csv` | Candidate angular velocity in radians per second, aligned to time since the original launch.                   |
| `study.json`         | Source/renderer/palette digests, parameters, contact identities, timing, residuals, and limits.                |

Velocity and acceleration are numerical estimates. Central differences near contacts average a discontinuity;
they are not instantaneous impulse measurements. Each figure has a question subtitle below its title.
Spin is the Pymunk candidate's [angular velocity](https://www.pymunk.org/en/latest/pymunk.html#pymunk.Body.angular_velocity),
in radians per second. The panel retains its signed value; positive rotation appears clockwise on the downward-y board.
Position-only captures contain no orientation or angular-velocity measurements. The model restarts at frame two with an assumed zero spin;
that assumption and the CSV reference are retained in `study.json`. A flat zero trace is a model result, not observed absence of rotation.
The published-step solver has no spin state. Contact-material grids separately display peak absolute simulated spin beside fit error.
The cached Tiger Lily Plants palette lives under `pkg/bouncemarket/assets/`, with its public source digest and documented contrast adjustments.
Agg rendering uses CPU. Set standard `MPLCONFIGDIR` to choose a cache; otherwise `.cache/matplotlib/` is used in the working directory.

Refresh only existing per-round motion and contact-spin views from their retained calibrations and material measurements:

```bash
poetry run bouncemarket render-studies --input studies --motion-only \
  --dataset studies/development/data/2026-11-28 \
  --dataset studies/historical/data/2026-11-28 \
  --dataset studies/live-comparison/data/2026-11-28 \
  --dataset studies/corner-cases/data/2026-11-28 \
  --dataset studies/synthetic/data/candidate-1000 \
  --dataset studies/synthetic-1000hz/data/legacy-input \
  --output studies
```

This mode checks original round and artifact bindings, replays fixed candidate traces and preserves the original material-grid numbers.
It refreshes velocity/spin figures, retained contact grids, candidate-spin CSVs and their reports, while reusing other motion figures.
No calibration fitting, NN forecasting, collection or
orders run. Changed or unowned source artifacts fail before replacement. Existing score reports and measured ephemerides remain intact.

Delay analysis separates receipt cadence, relative jitter, and buffered lookahead. Absolute one-way latency
requires a synchronized server clock or independently measured time origin.
Noise diagnostics flag discrepancies above an assumed coordinate-rounding scale. Position traces alone cannot
uniquely distinguish injected noise, incomplete forces, uncertain contacts, hidden spin, solver differences, and measurement noise.

## Inputs

Existing reports are preserved. Choose a new destination for each study/model. Credentials use the process environment or an explicitly selected encrypted key.

| Command           | Inputs and defaults                                                                                                                                                                       |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `capture`         | Required `--base-url`, `--output`; positive `--rounds 100`, `--seconds 3600` (1-3600), optional `--resume`, `--plots`, and player environment or `--player-key`.                          |
| `import-replay`   | Required `--base-url`, `--share-id`, `--output`; no player credential.                                                                                                                    |
| `analyze`         | Required `--input` or `--dataset`, `--output`; optional `--parameters`, `--quantization 0.1` pixels.                                                                                      |
| `fit`             | Required `--input` or `--dataset`, `--output`; `--seed 7` for round-level splitting.                                                                                                      |
| `predict`         | Required `--input`, `--frame`, `--parameters`; optional `--model`, `--output`, `--horizon 1800`, `--ensemble 0`, `--quantization 0.1`, `--process-noise 0`, `--seed 7`.                   |
| `replay`          | Required `--input`; `--every 1`, optional `--model`, `--plots DIRECTORY`.                                                                                                                 |
| `train`           | Required `--dataset`, new `--output`; `--seed 7`, `--epochs 200` (1-1000).                                                                                                                |
| `evaluate`        | Required `--dataset`, `--model`; optional new `--output`, otherwise JSON stdout.                                                                                                          |
| `brier-study`     | Required `--input` online report or repeated `--model` with repeated `--dataset`; new `--output`, optional labels, `--time-step 0.25`, replay `--every 15`, and `--probability-decimals`. |
| `simulate`        | Required new `--output`; optional `--board JSON`, `--rounds 8`, `--seed 7`, `--measurement-noise 0`, `--process-noise 0`, `--quantization 0.1`.                                           |
| `watch` forecasts | Optional `--parameters`, `--model`, `--prediction-stride 30` (1-3600 frames), `--horizon 1800`; stream count/time limits still apply.                                                     |
| `MPLCONFIGDIR`    | Optional standard Matplotlib process setting; no automatic dotenv loading.                                                                                                                |

Additional commands are `player-key`, `import-history`, `compare`, `model-study`, `feature-study`, and `live-test`, as shown above.
Use each command's `--help` for its supported options. `analyze`, `fit`, `train`, `evaluate`, and NN studies accept repeated datasets.
Root option `--dataset-byte-budget` defaults to 268435456 bytes across combined datasets and can be increased explicitly.
This memory/input budget is separate from sample count; no fixed 100-drop or 1000-drop dataset limit is imposed.

Trace horizons are bounded at 10000 frames, ensembles at 128 members, and individual round files at eight MiB.
Integration rejects states beyond its supported travel/drag/lift budget.
These workflows need a checkout and locked environment. Player actions require explicit `buy`, interactive `play`, or bounded `auto-bet` commands.

## Static network shape and training algorithm

Edit the `NETWORK_SETTINGS` dictionary near the top of [network.py](../pkg/bouncemarket/learning/network.py) to select new CPU models:

```python
NETWORK_SETTINGS: NetworkSettings = {
    "hidden_layers": (32, 16, 8, 2),
    "activation": "tanh",
    "optimizer": "adam",
    "learning_rate": 0.02,
}
```

`hidden_layers` accepts one through sixteen widths, each 1-512, within a total 262144-parameter JSON model budget.
Every tuple entry selects the neurons in that hidden layer: `(64, 32, 16)` means three hidden layers with 64, 32 and 16 neurons.
The first and last hidden widths are configurable in the same tuple. The input layer has two position, four velocity or six acceleration
features; the output head has one logit, converted to P(right) for the binary outcome. These endpoints follow the feature and target contracts.
For velocity inputs, the complete example shape is therefore `(4, 64, 32, 16, 1)`.
Activations are `tanh`, `relu`, or `gelu`; optimizers are `adam` or `sgd`. The learning rate must be finite, positive and at most one.
Changing this map affects newly initialized models, not existing saved weights or frozen online scores.
New version-three JSON artifacts save the full network contract. Legacy versions one/two explicitly retain their original 32-unit tanh shape.
Saved models also expose `layer_widths` and `parameter_count`; final JSON bytes must fit the loader's eight-MiB budget.
These finite limits accommodate the twelve-row widening study and the packaged 2-32-16-8-2-1 cascade.

Override one fit without editing the defaults:

```bash
poetry run bouncemarket train --dataset captures/session --output captures/custom-model.json \
  --hidden-layers 64 32 16 --activation relu --optimizer adam --learning-rate 0.01
```

The [collect-first architecture matrix](model-matrix.md) compares one through ten hidden layers across all five neural input methods,
with three initialization replicates and a common later live test cohort.

The [physics-first necessity study](nn-necessity.md) asks whether learning improves a decision at all. It compares published dynamics
with zero fitted weights against one shared contact coefficient and a 17-weight shared local-speed correction. Branching remains in
the adaptive launch mesh; fixed-time forecasts retain unresolved mass and abstain when their probability bounds do not support a call.

The [study guide](../studies/README.md#endpoint-likelihood-and-synthetic-time) documents native-rate synthetic sampling and the
1000-run, before-close conditional endpoint heatmap. [PyPI publishing](publishing.md) describes package metadata and release gates.

## Staged live learning and portable defaults

`staged-study` collects fresh drops in bounded stages. Both the initial baseline and current selected weights issue and flush forecasts
from the same announced prefix while the server reports betting open. Settlement scores the last such pair before that label can enter
training for the next stage. Buffered future coordinates and later outcomes never enter forecast features.

The baseline artifact's original validation identities remain fixed as training grows. After each stage, a new candidate trains on the
original training records and all newly settled drops. Lower Brier on that frozen validation cohort selects the incumbent;
every candidate is saved, including rejected candidates. Repeated validation selection is model selection, not an independent test.
The fresh chronological forecasts provide separate prequential evidence, with one paired forecast per independent eligible drop.
Repeated known motion and drops without an observed-open forecast remain explicit exclusions.

From the repository root, with the existing encrypted observer and the original retained cohorts:

```bash
poetry run bouncemarket staged-study \
  --base-url https://bouncemarket.minhanhday.com \
  --player-key .config/local/observer.gpg \
  --dataset studies/development/data/2026-11-28 \
  --dataset studies/historical/data/2026-11-28 \
  --baseline-model studies/features/data/model-position.json \
  --output studies/staged-live-50 \
  --export-model pkg/bouncemarket/assets/default-model.json \
  --rounds 50 --stage-size 5 --seconds 600 --epochs 200 --commit-best
```

Choose a new output directory for each campaign. Its `data/<date>/stage-NNN/` contains raw complete/partial rounds and append-only
prediction/settlement events. `data/checkpoints/` retains every candidate; `data/progress.json` binds the source cohorts, baseline,
validation identities, selected model digests and stage outcomes. Stage-specific plots preserve intermediate results, while
`accuracy.png` and `brier.png` show the latest cumulative and baseline-relative evidence versus fresh completed-drop number.
Missing forecasts do not count as correct or incorrect observations. Stage connections close before fitting or signed checkpoint hooks run.

`--commit-best` requires a clean existing checkout, enabled Git signing, working hooks and an available signing key. It signs a local
commit of each completed stage's evidence and selected export. Remote publication remains a separate operator action.
An interrupted or failed stage retains its captured inputs and flushed events; it does not claim all 50 drops completed.
Capture stages never call the order endpoint.

The completed 2026-11-28 campaign scored 50 eligible fresh drops: 45 correct (90%), Brier 0.0805883,
with 26 right outcomes and 24 left outcomes. Every candidate was trained and saved after its stage settled.
The best new candidate's fixed-validation Brier was 0.1760615, compared with the incumbent's 0.1508151;
the final 66-training-round candidate scored 0.1822257. The incumbent therefore remains the portable default.
These are observed-open forecast scores, not order-execution or profitability evidence.

Replay every intermediate and final accuracy/Brier figure directly from the saved observations:

```bash
poetry run bouncemarket render-studies \
  --staged-report studies/staged-live-50/data/progress.json \
  --output studies/staged-live-50
```

This command rerenders the original score prefix for each stage, preserving when later observations became available.
It records exact input, renderer, palette and PNG digests in `data/staged-plot-index.json`.
It does not collect new drops, recompute predictions or train models.

The selected export is non-executable JSON with CPU tensor values, architecture, feature contract, training motion and validation evidence.
`live-test`, `evaluate`, and `auto-bet` load the packaged export by default; use `--model PATH` to override it.
For example, record three live drops without orders:

```bash
poetry run bouncemarket live-test \
  --base-url https://bouncemarket.minhanhday.com \
  --player-key .config/local/observer.gpg --rounds 3 --seconds 180 \
  --output build/default-model-live-test
```

Explicit automation can spend the existing player's game points. With `BOUNCEMARKET_PLAYER_ID` supplied through the secret manager:

```bash
poetry run bouncemarket auto-bet \
  --base-url https://bouncemarket.minhanhday.com \
  --max-shares 2 --max-points 2 --min-edge 0.05 \
  --rounds 3 --seconds 180 --output build/explicit-orders
```

Each attempted one-share order reserves one whole point against the budget, including an unknown response outcome.
The [default auto-bet architecture](auto-bet.md) traces every frame from the packaged position-only NN through purchase filters,
order acceptance, and settlement, with Mermaid decision trees and the explicit contact-model and live-learning alternatives.
`--max-points` accepts any finite value of at least 1, with no upper ceiling. `--max-shares` accepts any positive integer and limits
single-share attempts across the whole invocation. `--max-orders` and `--minimum-edge` remain aliases for `--max-shares` and `--min-edge`.

| Control                 | Default     | Purchase requirement                                                                                                      |
| ----------------------- | ----------- | ------------------------------------------------------------------------------------------------------------------------- |
| `--dry-run`             | Off         | Simulate buys at observed quotes and follow their outcomes without submitting orders.                                     |
| `--max-shares`          | Required    | Run-wide limit on single-share attempts, including failed or unknown responses.                                           |
| `--max-points`          | Required    | Worst-case point reservation; each attempt consumes one full point.                                                       |
| `--shares-per-round`    | `1`         | Maximum share attempts in each drop. Values above one allow repeated purchases on fresh frames.                           |
| `--bet-interval`        | `0` seconds | Minimum cooldown after an accepted request finishes, measured with a monotonic clock after inference.                     |
| `--max-share-price`     | `1` point   | Finite nonnegative quote ceiling without an upper limit; the chosen side's observed cost must be at or below it.          |
| `--min-bet-points`      | `0` points  | Minimum observed point cost per one-share purchase, no greater than `--max-share-price`; equality qualifies.              |
| `--min-win-probability` | `0`         | Selected side's modeled win probability must reach this floor. Supplied conditional bounds use the lower win probability. |
| `--min-edge`            | `0.05`      | Selected side's modeled win probability minus its observed cost must reach this threshold.                                |

Each purchase is one share. The bot rechecks all filters against each fresh frame; it never queues a batch against an old quote.
It selects the highest-edge side among those meeting every filter, including available observed cash for live orders.
Live automation waits for its initial numerical account snapshot before placing an order.
When a conditional interval is supplied, right uses its lower bound
and left uses one minus its upper bound. A failed or uncertain attempt blocks further purchases in that drop, including when repeat
purchases were configured. The run also stops as soon as a transport failure propagates.

`--dry-run` watches the same bounded live stream using the existing observer credential, with identical quantity, spacing and
qualification rules. Its INFO feed labels every purchase and settled result as hypothetical. The final summary and JSONL put paper
counts under `hypothetical`; real order attempts, accepted orders and real point reservations remain zero. `settled_net_points` sums
one point for each winning simulated share minus the observed quote cost for every settled simulated share. Pending shares stay
unsettled and do not contribute to that net figure. This model does not include execution-price changes, market impact or actual
account effects. The configured point cap supplies the paper budget; actual account cash is reported separately and does not
constrain hypothetical purchases.
Pass the same flags shown below with `--dry-run` to explore a policy before placing orders.

For example, these optional controls allow up to five qualifying shares per drop, spaced by at least one second, within a 100-share run:

```bash
poetry run bouncemarket --debug auto-bet --dry-run \
  --base-url https://bouncemarket.minhanhday.com \
  --max-shares 100 --max-points 100 --shares-per-round 5 --bet-interval 1 \
  --min-bet-points 0.25 --max-share-price 0.6 --min-win-probability 0.7 --min-edge 0.05 \
  --plots --plot-interval 10 \
  --rounds 20 --seconds 1200 --output build/hypothetical-orders
```

INFO messages on stdout report each bet attempt, server acceptance, settled win or loss, and running session totals. Warnings and
errors use stderr. Accepted bets without an observed settlement remain unsettled. Confirmed rejections and unknown order outcomes
have separate counts; `failed_or_unknown_orders` retains their combined total for existing consumers.
An observed market result can settle a bet even when a missing launch or motion gap leaves its research trajectory incomplete.
The same events and final totals are flushed to `automation-events.jsonl`. Quotes remain decision-time costs; separately reconciled
execution charges and observed account balances have their own fields. Add root `--debug` before `auto-bet` for causal positions,
probabilities, quote edges, budget use and
reasons for waiting between actions. This feed also works without a TTY in containers.
The observed quote contract admits costs from zero through one game point; execution quotes can move before the request.
The command requires actual one-share quotes, an open market and a positive model edge, and defaults to one attempt per drop.
`--max-share-price` filters quotes rather than imposing a server-enforced fill-price limit. The command never retries a failed or
uncertain request. Probabilities and quote edges do not establish profit or calibration.

### Live learning during betting

Keep capture, inference, orders and metrics on the CPU while one subprocess trains on the selected GPU:

```bash
poetry run bouncemarket --device cpu auto-bet \
  --base-url https://bouncemarket.minhanhday.com \
  --player-key .config/local/observer.gpg \
  --live-learn --training-device mps \
  --learning-data datasets/upstream-10000 \
  --train-every 1 --train-epochs 200 \
  --max-shares 100 --max-points 10000 \
  --shares-per-round 5 --bet-interval 1 \
  --max-share-price 2 --min-win-probability 0.96 --min-edge 0.11 \
  --rounds 200 --seconds 1200 --plots --plot-interval 10 \
  --output "build/live-learning-$(date -u +%Y%m%dT%H%M%SZ)"
```

This command places live game-point orders. Add `--dry-run` to simulate purchases instead.
By default, `--live-learn` creates a fresh random benchmark account each time, initializes it through one bounded public stream, then claims its
display name with one `POST /name` request. The server requires that guest initialization before naming.
Dry-run suppresses `/buy`; fresh-account naming still contacts `/name`.
The selected `--player-key` supplies its existing trusted GnuPG recovery recipient. It is preserved, and the new account's secret
inputs are encrypted before naming under ignored `.config/local/benchmarks/`. Use `--benchmark-key PATH` for an explicit new encrypted
destination, or `--fresh-player` to select this account behavior without learning. Names and bearer IDs are excluded from logs and reports.
The display name is sent to the game server and may appear on its public leaderboard. Local keys and session reports remain until
the owner removes them; server retention is controlled by the game operator. This workflow does not delete server accounts.
Add `--reuse-player` to continue using the selected existing observer without creating or naming another account. It is mutually exclusive
with `--fresh-player`; the selected browser environment UUID still takes precedence over an encrypted player key.

The model's original training and validation records must all be present in `--learning-data`. Source digests and motion bindings are
checked before account creation. The packaged-model checkout default is `datasets/upstream-10000`, which retains the exact source
archive in committed source. Installed/container workflows supply the archive through mounted `--learning-data` directories.
The seed-19 default retains 5625 original synthetic training drops and 1875 fixed whole-drop validation examples.

Each complete, newly settled independent round is scored from its already issued pre-close forecast before joining the training set.
Incomplete motion and duplicate training/validation motion are excluded. The worker continues from a copy of the currently adopted
weights, using the same feature contract and architecture on pinned original examples plus recent newly settled rounds. Each batch
starts a fresh optimizer; Adam moments remain local to that batch. The initialization seed is retained for replay, and validation
labels remain outside fitting. Active inference tensors stay unchanged while a candidate trains.
`--train-every` accepts 1-100 new rounds per batch; `--train-epochs` accepts 1-1000 optimizer steps. At most one worker runs, and new
settlements coalesce into its next batch. `--training-window` accepts 4-10000 retained fitting rounds. Its default reserves 512 recent
slots beyond the original anchors, with at least 512 total and at most 10000; this default model therefore uses 6137 slots.
Once full, the oldest added live round leaves the fitting cohort while original examples remain pinned. Validation stays fixed at
up to 2500 drops, and each worker's inputs stay within two GiB. The window must hold the original cohort; if that cohort fills it,
live admission pauses with a warning.
Lifetime duplicate and conflicting-label checks remain active after eviction. Immutable input files remain available to running workers
and later replay.

Completed candidates are evaluated on the CPU against the same frozen validation cohort. Adoption requires a Brier reduction greater
than `0.000001` and no decrease in prefix accuracy. An eligible model becomes active at the next round boundary, with the previous
weights retained throughout the current drop. Failed or rejected candidates leave the incumbent active. Repeated use of this cohort
makes it model-selection evidence; the live prequential results remain the separate record of performance on later drops.

`--training-device auto` prefers CUDA, then Metal, then CPU. Explicit `mps` or `cuda` refuses unavailable hardware and Metal CPU fallback.
See [GPU setup and acceptance](neural-runtime.md) for the locked CUDA extra and existing cost-approved Nvidia pipeline.
The CPU loop does not wait for fitting or plot rendering. On cancellation it stops training admission, requests cooperative worker
termination between optimizer steps and reaps the child, with a bounded forced fallback reported explicitly.

`OUTPUT/learning/` retains the frozen validation receipt, immutable requests, private worker logs, portable candidate weights,
fit/validation timings, numerical gate results, promotions and shutdown outcome. Forecasts, attempts, results and model-adoption events
retain exact model hashes. Settled results keep the issuing model's training exclusions even after later models learn from that round.
`initial.json` preserves the starting artifact. `incumbent.json` is atomically updated only when a candidate is adopted, so it always
names the latest accepted weights. Immutable candidates continue serving any in-flight worker requests.
Version-four online checkpoints bind an exact checksum-verified prefix of sibling `training-lineage.jsonl`, with current fitting
inputs, original anchors and fixed validation files. Cumulative admitted-motion exclusions survive rolling-window eviction and
restart; they conservatively include admitted labels from rejected fits. Each earlier model retains its own earlier prefix.
Keep the complete learning directory for restart, including sibling round files and the lineage journal.

To continue explicitly from the last adopted checkpoint, use the same betting options with a new output directory and add:

```bash
--model build/previous-session/learning/incumbent.json --live-learn --reuse-player
```

The previous checkpoint supplies its own retained fitting and validation inputs, so `--learning-data` is unnecessary for this restart.
Omitting `--model` starts from the packaged default; output directories are never searched for a newer model automatically.
These local files contain public trajectories and model evidence; account balances in the adjacent session reports remain plaintext
private observations. The encrypted recovery file covers the account's derivation inputs, not these numerical reports.

For a long session, omit `--seconds` to run until `--rounds` complete live game drops have been collected. For example, `--rounds 200000`
is a live collection target, independent of the smaller fitting window. The optional `--seconds` still applies an overall deadline when
supplied. Each public connection is bounded to one hour or 100000 updates; the same owner reconnects after rotation, clean closure or
transient read failure. Retry delays grow to at most 30 seconds. Account/protocol failures, unhandled order refusals and unknown effects
remain terminal. Confirmed 409 conflicts and recognized 400 market/funds refusals hold the current drop while observation and training
continue; they never resubmit the purchase. See [order outcomes](auto-bet.md#order-acceptance-and-final-outcomes).
Reconnection preserves drop identities, share and point budgets, cooldowns, training and tuner state.
Missing observations still produce incomplete or unknown evidence.

Use `--train-every 20 --train-epochs 200` as a moderate batching choice for a long Metal run; this cadence has no optimality guarantee.
The primary outcome NN uses `--training-device mps`, while the small `--tune-policy` worker uses CPU. A newly adopted outcome model resets
the tuner as described in [runtime tuning](runtime-tuner.md). Stop an existing command with Ctrl-C and let owned workers exit before
restarting with changed options. An already running process keeps its original arguments and code.

Without `--plots`, frame reporting retains the latest numerical snapshot and reuses unchanged bet and forecast aggregates. Exact outcome
records, lifetime identity checks and the capture/learning/JSONL files still grow with the session. Reserve disk space for the selected
live target; the bounded fitting window limits each fit's data rather than the retained evidence archive.

### Live session metrics and plots

`--max-share-price` is a client-side filter. A value such as `2.0` is accepted and is nonbinding for quotes within the observed
zero-through-one contract. It does not change the one-share quantity, the game's one-point winning payout or the execution price.

Every `auto-bet` session reports the first observed pre-order balance, latest received balance, cash change and percentage change,
open share holdings, round spending and the server's previous-round net result. Account updates come from the numerical projection
of `me` events and explicitly requested accepted-order responses. `watch`, ordinary capture and default programmatic collection
continue discarding private event payloads.

For owned bets, the feed reports share win rate, average net points per settled share, average winning gain, average signed losing
return, settled net points and return on settled cost. An execution charge is attributed only when an accepted response agrees with
one added share, its cash deduction and its cumulative-spending increase. The next same-round purchase uses the prior order receipt,
so a delayed account stream update cannot reprice it. Concurrent activity, missing receipts or inconsistent transitions leave the
charge unavailable. `priced_settled_orders` exposes that coverage; missing charges are never replaced with quotes.

Account cash change includes spending on unresolved positions and any other activity on the same account. It differs from the
bot's settled net return. `last_round_net_points` is the server's whole-account round result. Hypothetical averages use quotes,
carry `basis: quoted` and never change actual account cash.

Add `--plots` to export three refreshed figures while the session runs:

| File under `OUTPUT/plots/` | Evidence                                                                                                          |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `accuracy.png`             | Cumulative model accuracy and Brier score, one last observed open-market forecast per complete non-training drop. |
| `balance.png`              | Starting/current server cash, cash change and separately attributable settled bot net points.                     |
| `betting.png`              | Wins, losses, pending/unknown shares, share win rate, average gains/losses and return on settled cost.            |
| `session-metrics.json`     | Complete changed-state history, selected forecasts, account/return metrics, palette binding and figure digests.   |

`--plot-interval` defaults to 10 seconds and accepts any finite interval of at least one second. Full retained-history copies occur
at export cadence and final cleanup; changed-state numerical events flush independently. One background worker coalesces pending
snapshots, so rendering runs separately from inference and order transport. Normal exit or Ctrl+C flushes the latest state and joins
the worker. Early cancellation during account or learner initialization still exports an awaiting-evidence plot set; repeated
Ctrl+C requests coalesce while owned children and threads drain. Each PNG is replaced atomically; the matching numerical receipt
is published last. An empty cohort is shown as awaiting
evidence. Current score error bars use the existing per-curve sequential bounds; they do not jointly cover every metric or predict
future-run accuracy. Multiple shares in one drop share an outcome, so betting win rate is separate from independent-drop accuracy.

The command stores requested numerical account metrics in stdout, the owner-readable `automation-events.jsonl` and optional plot
exports. It discards account names, bearer identifiers and all other private fields. New session/plot directories are owner-only;
the CLI does not upload these outputs or automatically delete them. They remain local until their owner removes the output
directory. Review numerical account information before sharing plots or reports. A directory named `dry-run-*` does not select
hypothetical mode; the `--dry-run` flag does.
