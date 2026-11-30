# Bounce Market Prediction

[![Combined statement and branch coverage (macOS host): 86.54%](https://img.shields.io/badge/local%20coverage-86.54%25-2F6B2E?labelColor=241A15)](docs/verification.md)

My independent CLI and CPU modeling studies for the [Bounce Market points game](https://bouncemarket.minhanhday.com/).
Inspect the board, collect public game events, choose individual orders interactively, and run reproducible CPU experiments.
This repository is not affiliated with the game operator.

![Launch-conditioned spatial probability evolving across the board](https://raw.githubusercontent.com/lavenvale/bouncemarket/master/studies/historical/board-probability.gif)

The nine-panel animation combines observed motion, launch-conditioned spatial maps, simulated outcomes, current-prefix likelihood,
decision state and launch-mesh refinement at 0.75x physical speed with 10x numerical resolution. Ball-centered velocity and acceleration
vectors retain past parametric trails, tracked values and coordinate-rounding sensitivity. Spatial maps retain their frame-two launch
weights; the separate current-prefix panels condition on later observations. Calls show conditional bounds and modeled close timing;
actual quotes and calibrated live probabilities are unavailable.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Quick start](#quick-start)
- [Game workflows](#game-workflows)
- [Offline study](#offline-study)
- [Train and use a model](#train-and-use-a-model)
  - [Current default](#current-default)
  - [Processing latency](#processing-latency)
  - [Train and evaluate](#train-and-evaluate)
- [Saved studies](#saved-studies)
- [Architecture](#architecture)
- [Inputs](#inputs)
- [Ball simulation variables](#ball-simulation-variables)
  - [Geometry and ball state](#geometry-and-ball-state)
  - [Forces and collisions](#forces-and-collisions)
  - [Integration, randomness, and observation](#integration-randomness-and-observation)
  - [Published-solver assumptions](#published-solver-assumptions)
  - [Neural model inputs](#neural-model-inputs)
- [Development](#development)

<!-- mdformat-toc end -->

## Quick start

From this checkout, with Python 3.14 or 3.15 and Poetry installed:

```bash
poetry sync
poetry run bouncemarket study
```

With Docker Engine running, the production target exposes the same CLI:

```bash
docker pull ghcr.io/emmeowzing/bouncemarket-dev:edge
docker run --rm ghcr.io/emmeowzing/bouncemarket-dev:edge --help
docker run --rm --network none ghcr.io/emmeowzing/bouncemarket-dev:edge \
  study --train-samples 32 --test-samples 32 --epochs 1
```

The `edge` image is a pre-release build of the production target. After [registry activation](docs/containers.md#registry-activation),
CI publishes native Intel and Apple Silicon images after source and image checks pass. Development registry artifacts have a two-day
retention policy; tagged releases are outside that package. Pulls require a successful publication and the configured package visibility.
See [container development and image access](docs/containers.md) for builds, registry visibility, writable mounts and development tools.

The command prints JSON with held-out accuracy, Brier score, seeds, package versions, and `"device": "cpu"`.
INFO audit logs go to stderr. Add `--debug` before the subcommand for training diagnostics.
Linux installs the explicitly selected CPU PyTorch wheel. CPU is the default; explicit Metal or CUDA selection uses the supported GPU runtime.

For macOS system prerequisites:

```bash
brew bundle install --file=Brewfile
brew bundle check --file=Brewfile
```

## Game workflows

Inspect the public board without a player credential:

```bash
poetry run bouncemarket board --base-url https://bouncemarket.minhanhday.com
```

```bash
docker run --rm ghcr.io/emmeowzing/bouncemarket-dev:edge \
  board --base-url https://bouncemarket.minhanhday.com
```

For the commands below, supply your existing browser player UUID as `BOUNCEMARKET_PLAYER_ID` through your secret manager.
In the game's browser developer console, `localStorage.getItem("playerId")` retrieves it. Treat it as a bearer credential.
Keep it out of command arguments, shell history, Git, captures, and logs. The CLI does not load dotenv files.
Every fork must provide its own credential or create its own [encrypted observer](docs/research.md#configurable-observer-identity).
For GitHub Actions, follow the [per-fork observer and secret setup](docs/research-ci.md#setup); no maintainer credential is bundled.

```bash
poetry run bouncemarket watch --base-url https://bouncemarket.minhanhday.com --events 10 --seconds 30
poetry run bouncemarket play --base-url https://bouncemarket.minhanhday.com
poetry run bouncemarket buy --base-url https://bouncemarket.minhanhday.com left
```

Choose the native or Docker form for each operation. Pass the secret-manager environment by name; add `-it` for interactive play:

```bash
docker run --rm -e BOUNCEMARKET_PLAYER_ID ghcr.io/emmeowzing/bouncemarket-dev:edge \
  watch --base-url https://bouncemarket.minhanhday.com --events 10 --seconds 30
docker run --rm -it -e BOUNCEMARKET_PLAYER_ID ghcr.io/emmeowzing/bouncemarket-dev:edge \
  play --base-url https://bouncemarket.minhanhday.com
docker run --rm -e BOUNCEMARKET_PLAYER_ID ghcr.io/emmeowzing/bouncemarket-dev:edge \
  buy --base-url https://bouncemarket.minhanhday.com left
```

`watch` emits JSON Lines containing only the public game projection. Private player, leaderboard, and card events are dropped.
`play` refreshes the market before prompting for each one-share order. `buy` submits one selected share immediately.
Orders use game points at the server's execution price. Failed or uncertain orders are never retried automatically.

`live-test` and `auto-bet` load the [portable selected CPU weights](pkg/bouncemarket/assets/default-model.json) by default;
the default is the validation-selected seed-19 position-only 2-32-16-8-2-1 tanh classifier, fitted on 5625 synthetic drops.
Its reused 2500-drop outer test scored 88.24% at 90% depth; fresh live performance is unmeasured.
See the [auto-bet architecture and frame decision trees](docs/auto-bet.md)
for the model inputs, purchase gates, settlement outcomes, and explicit contact-model alternatives.
Pass `--model` to select another safe JSON export. `live-test` records forecasts only. `auto-bet` explicitly spends game points,
requires both `--max-shares` and `--max-points`, defaults to one share per drop and reserves a full point per attempt.
Configure repeat purchases, spacing, minimum point cost (`--min-bet-points`), quoted-price ceilings and probability/edge thresholds through the linked guide.
Add `--dry-run` to simulate purchases and report hypothetical outcomes at observed quotes without placing orders.
Live sessions report starting/current points, cash change, share win rate and average gains/losses from reconciled execution charges.
Add `--plots --plot-interval 10` for refreshed accuracy, balance and betting PNGs under the session's `plots/` directory.
For [learning during play](docs/research.md#live-learning-during-betting), keep `--device cpu` and add `--live-learn --training-device mps`
on a Mac, or `--training-device cuda` with the CUDA environment. Settled rounds train in a separate process; improving fixed-validation
weights are adopted between drops. Each learning run uses a fresh random account with encrypted recovery inputs.
Add `--reuse-player` to retain the selected account. Each fit continues from the adopted weights with fresh optimizer state;
reuse `OUTPUT/learning/incumbent.json` through `--model` to continue those weights in a later run, keeping its sibling inputs.
See [staged learning and bounded automation](docs/research.md#staged-live-learning-and-portable-defaults) for the complete commands.

Collect 100 independent drops, with optional plots rendered after collection:

```bash
poetry run bouncemarket capture \
    --base-url https://bouncemarket.minhanhday.com \
    --rounds 100 --seconds 3600 --output captures/session --resume --plots
```

From the checkout, the production Compose profile mounts the current project at `/work` and preserves the same relative paths.
Run as your host user for files written to the mount:

```bash
docker compose -f services/cli-compose.yaml --profile production pull cli
docker compose -f services/cli-compose.yaml --profile production run --rm --user "$(id -u):$(id -g)" cli \
  capture --base-url https://bouncemarket.minhanhday.com \
  --rounds 100 --seconds 3600 --output captures/session --resume --plots
```

A round starts at the first drop and ends only after bottom contact and a newly published market result.
Resets, missing frames, and incomplete settlement remain separate records. Partial rounds are retained and excluded from supervised learning.
See [trajectory research](docs/research.md) for historical import, force fitting, noise and delay diagnostics,
CPU training/test workflows, live forecasts, play-by-play replay, and full-trajectory velocity plots.
It also covers [configurable salted observer keys](docs/research.md#configurable-observer-identity),
[run/sample-size histograms](docs/research.md#compare-runs-and-sample-sizes),
[NN confidence and depth accuracy](docs/research.md#nn-confidence-and-accuracy-versus-depth), and derivative feature comparisons.
The [real-data model matrix](docs/model-matrix.md) collects 1,000 training drops before comparing depths 1-10 across the five neural
input methods and three fixed seeds on one later 100-drop live cohort, alongside physical, server-solver and neutral references.
Four additional zero-weight strategies cross uniform/boundary launch refinement with single-path/mass-weighted probability readouts.
The [boundary sensitivity study](docs/boundary-sensitivity.md) compares those choices on retained drops at equal runtime allowances,
with initial-position outcome zooms and finite-time path separation.
The [physics-first necessity study](docs/nn-necessity.md) compares the zero-weight published solver, one shared contact coefficient,
and a tiny shared contact NN on held-out decisions with explicit unresolved mass and equal compute budgets.
The [endpoint inventory](docs/endpoints.md) documents all routes observed in the game and sharing frontends.

## Offline study

```bash
poetry run bouncemarket study --seed 7 --train-samples 1024 --test-samples 256 --epochs 100 --threads 1
```

```bash
docker run --rm --network none ghcr.io/emmeowzing/bouncemarket-dev:edge \
  study --seed 7 --train-samples 1024 --test-samples 256 --epochs 100 --threads 1
```

The bounded study trains a small PyTorch classifier on independent drops using the reviewed 90-pin game board
and the pinned server-arithmetic simulator. Its late offline features begin just below the last pin row.
Training and held-out drops use separate seeded generators. This is a learnable pipeline control, without live-game accuracy
or betting-return claims. Reports use JSON rather than executable model serialization.

For manually dispatched collection, staged learning, and explicitly bounded betting in GitHub Actions,
see [manual research CI](docs/research-ci.md). Collection, fitting, offline rendering, and a results PR have separate stages.

The separate [offline collector](pkg/bouncemarket-collector/README.md) calls pinned upstream game functions directly, preserving
60 Hz tenth-pixel positions and seeded pin-bounce nudges while skipping real-time waits. It produces arbitrary requested counts
of complete generated drops in bounded SQLite tarballs under `datasets/`. See [dataset generation and resume](docs/datasets.md).

## Train and use a model

### Current default

The [current default study](studies/default-model/README.md) shows seed 19's exact weights, topology and retained test scores.
This validation-selected position checkpoint scored 88.24% accuracy and Brier 0.104485 at 90% depth on the reused synthetic test.

![Exact seed-19 default accuracy and Brier across the retained synthetic held-out drops](https://raw.githubusercontent.com/lavenvale/bouncemarket/0f7f9bf2cc7d93e39ab43393b0ee0b909917e046/studies/default-model/default-test-performance.png)

The earlier [100-drop weight-training animation](studies/cascade-weights/README.md) retains its own historical model and complete parameter history.

The [local receptive-field comparison](docs/architecture-studies.md#local-receptive-field-comparison) trains
`(x,y) -> 267 overlapping Gaussian fields -> 32 -> 1` on Metal against a refitted cascade, with separate whole-drop fitting,
validation and test partitions. Its 9410 learned scalars include trainable centers and widths. This comparison retains its original frozen fits.
The [retained 10000-drop Metal comparison](studies/local-receptive-fields/README.md) measured 88.08% local-field test accuracy
versus 88.16% for the cascade at 90% depth, with Brier errors 0.10463 and 0.10474 respectively.

![Frozen cascade and local-field test accuracy and Brier over board depth](https://raw.githubusercontent.com/lavenvale/bouncemarket/5e622927061aee77f762688392d088bef5632b71/studies/local-receptive-fields/architecture-test.png)

The [future-randomness study](studies/stochastic-replay/README.md) compares complete mechanical snapshots with fresh future pin draws,
one-contact interventions, noise-off controls and matched position, observed-velocity and temporal input models.

### Processing latency

The [current-default latency study](studies/pipeline-latency/README.md) measures labeled receive-to-decision CPU, GPU, transfer and waiting stages with
preloaded resident weights. Its timeline and frame-latency distributions use the same raw timing records, with first-inference
and steady-state summaries kept separate. For the promoted two-input default, steady median latency was 1.75 ms on CPU and 3.09 ms
on Metal, with p95 values of 3.08 and 5.80 ms. Metal's first measured decision took 660.90 ms after completed weight preload;
all first calls remain in the plots. Profiling synchronizes phases, and remote network latency is excluded.

![Current-default receive-to-decision latency distributions and exclusive processing buckets on CPU and Metal](https://raw.githubusercontent.com/lavenvale/bouncemarket/add0ed12ceeaaaaabac67959c800342789f301be/studies/pipeline-latency/latency-distribution.png)

The [labeled processing timeline](studies/pipeline-latency/frame-timeline.png) shows actual median and p95 frames.
The [earlier four-input control](studies/pipeline-latency-velocity/README.md) remains retained with its original weights and process state.
The [GPU operation definitions](docs/gpu-kernels.md) connect the executed affine, activation and sigmoid code to resident tensors.

### Train and evaluate

Use one form of each step. Train on complete captured drops and evaluate the saved model's unseen partition:

```bash
poetry run bouncemarket train --dataset captures/session --output captures/model.json --epochs 200
poetry run bouncemarket evaluate --dataset captures/session --model captures/model.json

docker compose -f services/cli-compose.yaml --profile production run --rm --user "$(id -u):$(id -g)" cli \
  train --dataset captures/session --output captures/model.json --epochs 200
docker compose -f services/cli-compose.yaml --profile production run --rm --user "$(id -u):$(id -g)" cli \
  evaluate --dataset captures/session --model captures/model.json
```

Record fresh forecasts before settlement, without orders:

```bash
poetry run bouncemarket live-test --base-url https://bouncemarket.minhanhday.com \
  --model captures/model.json --rounds 10 --seconds 600 --output captures/model-live

docker compose -f services/cli-compose.yaml --profile production run --rm --user "$(id -u):$(id -g)" cli \
  live-test --base-url https://bouncemarket.minhanhday.com \
  --model captures/model.json --rounds 10 --seconds 600 --output captures/model-live
```

For intentional point-spending automation, each invocation separately authorizes at most two one-share attempts and two worst-case points:

```bash
poetry run bouncemarket auto-bet --base-url https://bouncemarket.minhanhday.com \
  --model captures/model.json --max-shares 2 --max-points 2 --rounds 3 --seconds 180 --output captures/orders

docker compose -f services/cli-compose.yaml --profile production run --rm --user "$(id -u):$(id -g)" cli \
  auto-bet --base-url https://bouncemarket.minhanhday.com \
  --model captures/model.json --max-shares 2 --max-points 2 --rounds 3 --seconds 180 --output captures/orders
```

Keep `BOUNCEMARKET_PLAYER_ID` in the secret-manager process environment for collection, live forecasts and orders.
Use a new output directory for each run. The packaged portable model remains available when `--model` is omitted.

## Saved studies

Local results live under `studies/<study-name>/`, with plots directly inside each study and raw inputs and reports under `data/`.
Acquisition dates appear inside `data/<date>/`. The [study guide](studies/README.md#learning-path) orders clear study names from basic motion
through physics, outcome prediction, forecast evaluation and advanced hypothesis refinement. It includes saved findings,
mesh controls, and commands for regenerating presentation from existing measurements.
Every study's retained measurements are included in Git and in the separate signed release study archive;
installable Python packages exclude that research-data archive.

The [50-drop staged campaign](studies/staged-live-50/README.md) retained ten signed training checkpoints and all candidates.
The incumbent scored 45/50 correct (90%) and Brier 0.0806 at the last observed open-market cutoff; no orders were placed.
All candidates scored worse on that frozen five-round validation cohort, so the campaign retained its original incumbent.
See the [cumulative and relative accuracy](studies/staged-live-50/accuracy.png) and [Brier progress](studies/staged-live-50/brier.png).

The [minimal-NN follow-up](studies/minimal-nn/README.md) separates a five-parameter standalone classifier from a five-parameter
contact correction. On the reused outer partition, the standalone model's three-second Brier was 0.3052 versus the base-rate
control's 0.3012. The separate contact NN's local normal-speed MSE was 4,397 versus 4,622 for one scalar correction.
The [uncertainty guide](docs/uncertainty.md) distinguishes coordinate-rounding sensitivity, held-out calibration frequencies
and independent-drop sampling intervals across the figures.

The [conservative-edge study](studies/opportunity-edge/README.md) maps recorded prices and calibration support around the
unchanged basic NN. Its fixed 60/30/27-drop comparison did not qualify the conservative screen: at the primary three-second
entry only seven later drops had timely open quotes, and its two hypothetical shares returned -0.02 quoted points versus
+0.93 for the matched raw-NN edge rule. Seven plots and calibration-only information priorities remain available with
[the method and replay commands](docs/opportunity-study.md).

The optional [runtime policy tuner](docs/runtime-tuner.md) initializes a secondary NN from the command's five purchase
filters and updates them between drops. Its cost function rewards shadow-bankroll growth and penalizes drawdown and
downside returns. Hard share/point limits stay fixed. The [separate study](studies/runtime-tuner/README.md) compares this NN
with fixed controls, non-neural search and cash on the same causal quote tapes. On 27 later replay drops, the NN lost
0.25 stressed quoted points versus 0.50 for fixed controls, with 20.8% maximum settled drawdown. It failed qualification;
the eight figures and retained decisions document this negative result.

The [physics and contact-network depth study](studies/hybrid-contact/README.md) reuses those 80 real drops with 1-10 hidden layers,
three seeds, separate fixed-width and exactly matched-capacity tracks, reserved calibration and causal history refinement.
The selection-only winner was a seven-layer hybrid. On 17 eligible outer drops, its three-second Brier was **0.5294** versus
**0.1991** for the existing direct classifier and **0.2500** for neutral probability, including neutral fallback for unavailable
forecasts. The direct classifier remains the default. The selected hybrid is available through an explicit `--model` artifact
for bounded evaluation; this exploratory result does not qualify it for promotion.

![Contact-network depth comparison at fixed width and exactly matched capacity](https://raw.githubusercontent.com/lavenvale/bouncemarket/master/studies/hybrid-contact/depth-comparison.png)

The following are the first three sorted test drops declared before illustration replay. They retain unsuccessful forecasts,
support gaps and the observed result; they were selected independently of whether the model was correct.

![First predeclared held-out hybrid forecast example](https://raw.githubusercontent.com/lavenvale/bouncemarket/master/studies/hybrid-contact/held-out-example-01.png)

![Second predeclared held-out hybrid forecast example](https://raw.githubusercontent.com/lavenvale/bouncemarket/master/studies/hybrid-contact/held-out-example-02.png)

![Third predeclared held-out hybrid forecast example](https://raw.githubusercontent.com/lavenvale/bouncemarket/master/studies/hybrid-contact/held-out-example-03.png)

One correctly classified [held-out live drop](studies/live-comparison/data/drop-001-study.json) illustrates how position becomes velocity
and then a candidate trajectory. Both the candidate simulation and the
[observed result](studies/live-comparison/data/2026-11-28/round-6e43ca46e80d49aeb312107cc548311c-000001.json) finish on the right:

![Observed and modeled trajectory of a correctly classified held-out live drop](https://raw.githubusercontent.com/lavenvale/bouncemarket/master/studies/live-comparison/drop-001-trajectory.png)

![Linear velocity, speed and candidate spin of the same drop](https://raw.githubusercontent.com/lavenvale/bouncemarket/master/studies/live-comparison/drop-001-velocity.png)

![Horizontal and vertical position over time for the same drop](https://raw.githubusercontent.com/lavenvale/bouncemarket/master/studies/live-comparison/drop-001-position.png)

The fitted candidate can diverge sharply after a slightly different contact. The separate published-step model and the neural forecasts
retain their own scores and assumptions. These figures describe saved evidence, not a guarantee of profitable decisions.
The angular-velocity panel shows Pymunk candidate spin in radians per second. Position-only game captures do not measure rotation;
the initial candidate spin is an explicit assumption, and the published server solver has no spin state.

Across 1,000 retained synthetic launches, the aligned matrix compares cell-visit frequency, right-outcome likelihood and mean
terminal position, with a separate sampling-uncertainty row. Only visits before the modeled betting deadline contribute.
The [endpoint study](studies/README.md#endpoint-likelihood-and-synthetic-time) retains the original support counts and landing
distributions. These maps group visits by position alone and describe the fixed synthetic solver and launch prior.

![Aligned visit frequency, right-outcome likelihood and mean endpoint with separate sampling uncertainty](https://raw.githubusercontent.com/lavenvale/bouncemarket/master/studies/endpoint-likelihood/endpoint-summary.png)

## Architecture

- [CLI](pkg/bouncemarket/cli/) composes lightweight command declarations and owns configuration, cancellation, logging, and CPU thread settings.
- [Game adapters](pkg/bouncemarket/game/) validate geometry and public events, track independent rounds, and own bounded network operations.
- [Trajectories](pkg/bouncemarket/trajectories/) separate immutable round evidence, strict JSON storage, and within-round derivatives.
- [Physics](pkg/bouncemarket/physics/) separates candidate forces, collision integration, calibration, uncertainty forecasts, and synthetic motion.
- [Learning](pkg/bouncemarket/learning/) separates causal features, dataset identity and partitions, CPU networks, fitting, evaluation, and model artifacts.
- [Studies](pkg/bouncemarket/studies/) compare synthetic baselines, run distributions, feature variants, live predictions, and matched Brier components.
  Their nested modules keep measurements separate from plotting and publication.
- [Visualization](pkg/bouncemarket/visualization/) owns the cached palette, independent trajectory charts, and package-relative source receipts.
- [Tests](tests/) use synthetic records and HTTPX transports without live player actions.

The package-level environment snapshot is the single owner of application environment inputs.
Domain functions receive explicit configuration. HTTP clients ignore ambient proxy and credential settings by default,
use bounded reads, close owned connections, and keep caller-owned clients open.
See [package responsibilities and protocol details](docs/development.md).

The [model objective reference](docs/model-objectives.md) explains each neural fitting loss, validation criterion and
purchase-policy objective, with equations, symbol definitions, units and implementation links.

## Inputs

Neural inference and fitting support explicit CPU, Metal and CUDA selection. See
[GPU execution and completed-work benchmarks](docs/neural-runtime.md) for setup, precision and opt-in CI.

| Input                                    | Scope            | Required           | Default                        | Configuration location                                 |
| ---------------------------------------- | ---------------- | ------------------ | ------------------------------ | ------------------------------------------------------ |
| `BOUNCEMARKET_PLAYER_ID`                 | Player commands  | Browser option     | None                           | Secret-manager supplied process environment            |
| `BOUNCEMARKET_DEVICE`                    | Neural execution | No                 | `cpu`                          | Process environment; root `--device` overrides it      |
| `--base-url`                             | Game commands    | Yes                | None                           | Explicit HTTPS origin argument                         |
| `--seed`                                 | `study`          | No                 | `7`                            | Argument                                               |
| `--train-samples`, `--test-samples`      | `study`          | No                 | `1024`, `256`                  | Arguments, each 32-100000                              |
| `--epochs`, `--threads`                  | `study`          | No                 | `100`, `1`                     | Arguments, bounded at 1000 epochs and 64 threads       |
| `--events`, `--seconds`                  | `watch`          | No                 | `10`, `30`                     | Arguments, bounded at 1000000 events and 3600 seconds  |
| `--debug`                                | All commands     | No                 | Disabled                       | Root argument, before the subcommand                   |
| `GITHUB_EVENT_NAME`, `GITHUB_EVENT_PATH` | Validation       | Supplied by runner | Synthetic pull request locally | `scripts/check.py` replay environment                  |
| `BOUNCEMARKET_CONTAINER_PUBLICATION`     | Image delivery   | No                 | Disabled                       | GitHub Actions repository variable, exact value `true` |
| `MPLCONFIGDIR`                           | Plotting         | No                 | `.cache/matplotlib/`           | Standard process environment                           |

The first offline study requires no environment inputs. Stream budgets can exceed their wall-clock limit by at most a socket read timeout.
An encrypted generated observer can replace a browser credential; see [the configuration and precedence](docs/research.md#configurable-observer-identity).
Closing the stream or interrupting the command releases its owned HTTP connection.
The [research input reference](docs/research.md#inputs) covers the additional commands and their bounds.

## Ball simulation variables

Coordinates start at the top-left: x increases rightward and y downward. Distances are pixels and time is seconds.
The tables below distinguish observed geometry, fitted coefficients, initial state, and numerical or measurement assumptions.
Defaults are local model defaults, not measurements of the running game.

### Geometry and ball state

| Variable                   | Units / source                                      | Effect on the ball                                                                                                                                      |
| -------------------------- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `width`, `height`          | Pixels, public `/board`                             | Set the enclosure, floor, coordinate normalization, and left/right split at `width / 2`.                                                                |
| `ball_r`                   | Pixels, `/board`                                    | Finite physics radius used for pin/wall contact and floor arrival at `y + ball_r >= height`; separate from the drawn radius.                            |
| `pin_r`, `pins`            | Radius and ordered center coordinates, `/board`     | Define every circular obstacle, its contact normal, and the combined contact distance `ball_r + pin_r`.                                                 |
| `wall_slant`               | Pixels, `/board`                                    | Insets each wall by `wall_slant * y / height`, changing both contact location and reflected direction.                                                  |
| `last_row_y`               | Pixels, `/board`                                    | Starts the central bucket divider; also determines the published solver's market-close crossing.                                                        |
| `countdown_seconds`        | Seconds, `/board`                                   | Sets the interval between drops; does not accelerate or deflect a falling ball.                                                                         |
| `x`, `y`                   | Pixels, required `BallState` inputs                 | Current center position. Prefix forecasts use the last admitted measurement.                                                                            |
| `vx`, `vy`                 | Pixels/second, required `BallState` inputs          | Initial translational velocity; physical forecasts estimate it from three trailing measured frames.                                                     |
| `spin`                     | Radians/second, default `0`                         | Angular velocity, changed by frictional contacts; supplies Magnus lift when `magnus` is nonzero. Position-only captures do not measure it.              |
| `angle`                    | Radians, default `0`                                | Tracked orientation; positive rotation appears clockwise. A circular ball's orientation does not change its collision shape.                            |
| `ax`, `ay`                 | Pixels/second squared, default `None`               | Recorded derivative or frame-averaged total acceleration, including contact impulses. These are diagnostics, not extra forces applied to the next step. |
| Mass and moment of inertia | Fixed unit mass; solid disk inertia `ball_r**2 / 2` | Set the candidate body's translational/angular response. Neither is independently fitted from position data.                                            |

Geometry is validated by [the board adapter](pkg/bouncemarket/game/board.py); state is declared in
[the physics records](pkg/bouncemarket/physics/records.py). Each captured round retains its own geometry.

### Forces and collisions

These are [the candidate model's `PhysicsParameters`](pkg/bouncemarket/physics/parameters.py), supplied to
[the CPU integrator](pkg/bouncemarket/physics/engine.py). Saved calibration reports are selected with `--parameters`.
The Python API also accepts an explicit `PhysicsParameters` instance; the CLI does not provide a flag for every coefficient.

| Variable                  | Default  | Supported range / units               | Effect and identification                                                                                                                                                            |
| ------------------------- | -------- | ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `gravity`                 | `400`    | 0-10000 pixels/second squared         | Constant downward acceleration, fitted from collision-free windows.                                                                                                                  |
| `horizontal_acceleration` | `0`      | -10000 to 10000 pixels/second squared | Constant sideways forcing; fitted, with possible wind confounding.                                                                                                                   |
| `linear_drag`             | `0`      | 0-20 inverse seconds                  | Opposes wind-relative velocity in proportion to that velocity.                                                                                                                       |
| `quadratic_drag`          | `0`      | 0-0.1 inverse pixels                  | Opposes wind-relative velocity in proportion to relative speed times velocity.                                                                                                       |
| `wind_x`, `wind_y`        | `0`, `0` | Each -10000 to 10000 pixels/second    | Air velocity used by drag and lift. Explicit assumptions, not independently identified by the current fit.                                                                           |
| `pin_restitution`         | `0.8`    | 0-1, dimensionless                    | Normal rebound from pins. Estimated from supported before/after contact speeds.                                                                                                      |
| `wall_restitution`        | `0.8`    | 0-1, dimensionless                    | Separate normal rebound from side walls and divider. Estimated when suitable contacts exist.                                                                                         |
| `friction`                | `0`      | 0-2, dimensionless                    | Assigned to both ball and obstacles. Pymunk multiplies their coefficients, so effective contact friction is `friction**2`; exchanges tangential speed and spin. Not uniquely fitted. |
| `magnus`                  | `0`      | -1 to 1, dimensionless                | Multiplies spin and wind-relative velocity to produce perpendicular acceleration. Explicit, uncalibrated lift assumption.                                                            |

For relative velocity `u = (vx - wind_x, vy - wind_y)`, let `d = linear_drag + quadratic_drag * length(u)`
and `lift = magnus * spin`. Between contacts the candidate acceleration is
`ax = horizontal_acceleration - d * u_x - lift * u_y` and `ay = gravity - d * u_y + lift * u_x`, plus any declared process noise.
There is no separate mass, air-density, drag-area, or wind-gust input. Contact impulses add to these continuous forces.
The fit retains unresolved terms, contact counts, design rank, conditioning, and residual error instead of treating unsupported coefficients as observations.

### Integration, randomness, and observation

| Input / state                               | Default                                      | Effect                                                                                                                                                                     |
| ------------------------------------------- | -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fps`                                       | `60` frames/second                           | Converts frame indices to motion time and derivative units; candidate API supports 1-1000.                                                                                 |
| `frames` / `--horizon`                      | `1800`                                       | Maximum future frames, bounded at 10000; an unlanded trace remains unresolved.                                                                                             |
| `substeps`                                  | `8` per output frame                         | Candidate integration minimum, 1-64. Travel, drag, or lift can raise it adaptively to 64; unsupported workloads fail.                                                      |
| Solver iterations, damping, collision slop  | Fixed `20`, `1`, `0`                         | Candidate contact-solver effort, no additional global velocity damping, and zero allowed overlap tolerance. Pins/walls are static.                                         |
| `acceleration_noise` / `--process-noise`    | `0` pixels/second squared                    | Independent Gaussian x/y acceleration each output frame, held through its substeps. A hypothetical process perturbation, not evidence of server noise.                     |
| `measurement_noise` / `--measurement-noise` | `0` pixels                                   | Synthetic Gaussian coordinate error after integration. Changes observed positions, not the true simulated forces.                                                          |
| `quantization` / `--quantization`           | `0.1` pixels                                 | Synthetic coordinate rounding or the forecast's assumed measurement interval. Live coordinates remain as received.                                                         |
| `seed` / `--seed`                           | `7` for studies; `0` for the tracer API      | Replays local randomness. Synthetic round streams are independent; this does not reveal the game's random seed.                                                            |
| `members` / `--ensemble`                    | API `16`; CLI disabled at `0`                | Optional 2-128 uncertainty traces, perturbing initial position uniformly within half a quantization interval and velocity with a Gaussian rounding-error model.            |
| Frame cutoff, `--prediction-stride`         | Explicit cutoff; live comparison `30` frames | Restrict every method to announced prefix positions. Buffered future coordinates are excluded; cadence controls when another forecast is issued.                           |
| Arrival times and buffered lookahead        | Measured live; absent from history           | Affect available evidence and timing studies, not the physical path. Receipt time is separate from `frame / fps`; absolute one-way delay needs a synchronized time origin. |

### Published-solver assumptions

The independent [fixed-step solver](pkg/bouncemarket/physics/server/solver.py) follows
[this pinned public implementation](https://github.com/Minh-Anh/bouncemarket/blob/e62155467f5b45fc75ac37625268618169ffd6db/app.py).
Its default `gravity=400` and single `restitution=0.85` apply to pins, walls, and divider.
It starts at `y=vx=vy=0`, updates velocity before position every `1/240` second, and retains a frame every four steps.
It corrects overlaps and reflects incoming normal velocity in wall, divider, then original pin order.
It models no drag, wind, friction, spin, or Magnus force. Terminal center x chooses left below the midpoint and right otherwise.

The launch prior assumes a uniform 53-bit generator fraction mapped into the middle two-thirds of the board,
then rounded to 15 significant digits. Published positions are rounded to one decimal place.
The interval mesh conditions on every available prefix position; unresolved cells retain their probability mass.
Its API budgets are `initial_cells=4`, `new_points_per_update=16`, `max_points=4096`, `max_cells=2048`,
`max_depth=48`, and `horizon=1800`; live comparisons cap `max_points` at `512` per drop.
These are computation limits, not physical forces. Reports retain probability bounds, unresolved mass,
sampled landing clusters, next contacts, and exact prior/support counts. A bounds midpoint is a decision convention, not a calibrated probability.

The source sends positions ahead of playback: 48 early frames, then a 12-frame buffer near market close,
with at most 10 broadcasts/second. Betting closes 12 frames before the first rounded crossing below the last pin row.
These timing rules affect when a pick is useful; they do not change the ball's path.
The public board does not expose deployed gravity or restitution, so agreement with this source remains conditional.

### Neural model inputs

The NN learns a side probability from observed motion; it does not apply forces to the ball.
`--features position` is the default and supplies normalized x/y; `velocity` adds vx/vy; `acceleration` also adds ax/ay.
Every component is scaled by board width or height. Derivatives use a trailing quadratic fit with
`--derivative-window 3` by default, configurable from 3 to 121 frames. Feature studies compare windows 3 and 9.
The static `NETWORK_SETTINGS` map at the top of [network.py](pkg/bouncemarket/learning/network.py) selects hidden-layer widths,
activation, optimizer and learning rate. Defaults are four tanh layers of 32, 16, 8 and 2 units, Adam and `0.02`;
the output is a sigmoid side probability.
New JSON models retain this network specification. Earlier fixed-32-unit models keep their original architecture when loaded.
The [classifier shape studies](docs/architecture-studies.md) compare decreasing widths and a twelve-layer pin-row shape on one
fixed cohort, with shared seeds and depth/parameter controls.
Training uses five prefixes near 10%, 25%, 50%, 75%, and 90% of each development round's recorded duration.
Whole-round validation reserves `max(1, round_count // 4)` rounds before prefixes are built.
`--required-training-id` retains selected historical development examples in training; later live test rounds stay separate.

`--seed 7` and `--epochs 200` control stored-round training. The small `study` control defaults to 100 epochs,
1024 training samples, and 256 independent test samples with normalized x/y/vx/vy from a reflecting-wall toy generator.
All tensors use CPU. The issued choice is right at `P(right) >= 0.5`, left below it, or an explicit abstention when unavailable.
See [the local refresh workflow](docs/research.md#complete-local-refresh) for matched live comparisons and all output locations.

## Development

The development Docker target includes the locked Python and JavaScript tools. From this checkout:

```bash
docker compose -f services/cli-compose.yaml --profile development build dev
docker compose -f services/cli-compose.yaml --profile development run --rm --user "$(id -u):$(id -g)" dev bouncemarket --help
docker compose -f services/cli-compose.yaml --profile development run --rm --user "$(id -u):$(id -g)" dev \
  python scripts/check.py --suite test --event pull_request
```

The checkout is editable at `/workspace`; a dedicated Linux dependency volume masks the host `.venv`.
See [container development](docs/containers.md#development) for dependency refresh, focused checks and shell access.

```bash
poetry run pre-commit install
poetry run python scripts/check.py
```

This runs lint, formatting, strict typing, Google-style documentation checks, Markdown/TOC freshness,
workflow lint, synthetic-event tests with measured coverage, and distribution builds.
GitHub Actions runs tests and quality work independently and joins them at `Required checks`.
Coverage XML is attached to the exact CI revision with a two-day development retention period.

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and the [verification inventory](docs/verification.md).
Agents should read the checkout's [SKILL.md](SKILL.md) before changing its contracts.

Original project code uses [Apache License 2.0](LICENSE). [Repository metadata](.github/settings.yml), package classifiers and project URLs
describe the same CPU research tool. The [PyPI publishing guide](docs/publishing.md) covers signed version tags, the protected publisher,
artifact verification and the one-time account setup. No package release is implied by a branch push.
