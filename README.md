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
  - [Upstream physics and sampling](#upstream-physics-and-sampling)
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
Its reused 2500-drop outer test scored 88.24% at 90% depth; [live execution results](docs/live-betting-validation.md) are separate.
See the [auto-bet architecture and frame decision trees](docs/auto-bet.md)
for the model inputs, purchase gates, settlement outcomes, and explicit contact-model alternatives.
Pass `--model` to select another safe JSON export. `live-test` records forecasts only. `auto-bet` explicitly spends game points,
defaults to 60 attempted shares, 60 reserved points and 20 complete captures, and reserves a full point per attempt.
With an existing encrypted `.config/local/observer.gpg` or configured player environment, `poetry run bouncemarket auto-bet`
uses the public game and creates a unique private `build/live-bet-TIMESTAMP-SUFFIX` output directory.
Explicit player inputs take precedence; all numerical controls remain overridable. The tested profiles did not qualify a profitable policy.
Configure repeat purchases, spacing, minimum share price (`--min-share-price`), quoted-price ceilings and probability/edge thresholds through the linked guide.
Add `--dry-run` to simulate purchases and report hypothetical outcomes at observed quotes without placing orders.
Add `--min-points-per-round 1` to target one point of spending per drop, bypassing probability/edge filters until met while
retaining price, cash, timing and attempt limits. Use a sufficient `--shares-per-round` cap; see [minimum spending](docs/auto-bet.md#minimum-spending-per-round).
Live sessions report starting/current points, cash change, share win rate and average gains/losses from reconciled execution charges.
Use `poetry run bouncemarket betting-results --input build/my-session` for all-settled-game net return and purchase-time quality,
including no-purchase games. Last-open forecast accuracy uses a later decision time and does not establish purchase profitability.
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
See [trajectory research](docs/research.md) for historical import, gravity/bounce fitting, observation and delay diagnostics,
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
The default consumes `x / board.width` and `y / board.height` through hidden layers of 32, 16, 8 and 2 tanh units,
followed by one sigmoid output. The application scales these inputs explicitly; PyTorch does not normalize them automatically.
The output is already `P(right)` in [0, 1], so it needs no inverse scaling. `P(left) = 1 - P(right)`.
Its `2-32-16-8-2-1` network has 722 connection weights and 59 biases, for 781 learned scalars.

![Current default position-only NN: two inputs, hidden widths 32, 16, 8 and 2, and one output](https://raw.githubusercontent.com/lavenvale/bouncemarket/0f7f9bf2cc7d93e39ab43393b0ee0b909917e046/studies/default-model/architecture-layout.png)

This validation-selected position checkpoint scored 88.24% accuracy and Brier 0.104485 at 90% depth on the reused synthetic test.

![Exact seed-19 default accuracy and Brier across the retained synthetic held-out drops](https://raw.githubusercontent.com/lavenvale/bouncemarket/0f7f9bf2cc7d93e39ab43393b0ee0b909917e046/studies/default-model/default-test-performance.png)

The earlier [100-drop weight-training animation](studies/cascade-weights/README.md) retains its own historical model and complete parameter history.

The [local receptive-field comparison](docs/architecture-studies.md#local-receptive-field-comparison) trains
`(x,y) -> 267 overlapping Gaussian fields -> 32 -> 1` on Metal against a refitted cascade, with separate whole-drop fitting,
validation and test partitions. Its 9410 learned scalars include trainable centers and widths. Both the original frozen fits and matched rerun remain retained.
The [refreshed 10000-drop Metal comparison](studies/physics-refresh/README.md#matched-architecture-and-input-results) measured 88.08% local-field test accuracy
versus 88.16% for the cascade at 90% depth, with Brier errors 0.10463 and 0.10474 respectively.

![Refreshed cascade and local-field test accuracy and Brier over board depth](https://raw.githubusercontent.com/lavenvale/bouncemarket/c8033f96df58d2c438aef869f492e231f51ed895/studies/physics-refresh/local-receptive-fields/architecture-test.png)

The [future-randomness study](studies/stochastic-replay/README.md) compares complete mechanical snapshots with fresh future pin draws,
one-contact interventions, noise-off controls and matched position, observed-velocity and temporal input models.

The [upstream physics refresh](studies/physics-refresh/README.md) reruns the retained architecture, input, contact and runtime comparisons.
Its matched neural forecasts reproduce the earlier results; all original study generations and the packaged default remain preserved.

### Processing latency

The [current-default latency refresh](studies/physics-refresh/README.md#cpu-and-metal-runtime) measures labeled receive-to-decision CPU, GPU, transfer and waiting stages with
preloaded resident weights. Its timeline and frame-latency distributions use the same raw timing records, with first-inference
and steady-state summaries kept separate. For the promoted two-input default, steady median latency was 1.68 ms on CPU and 2.58 ms
on Metal, with p95 values of 2.67 and 4.12 ms. Metal's first measured decision took 476.99 ms after completed weight preload;
all first calls remain in the plots. Profiling synchronizes phases, and remote network latency is excluded.

![Current-default receive-to-decision latency distributions and exclusive processing buckets on CPU and Metal](https://raw.githubusercontent.com/lavenvale/bouncemarket/c8033f96df58d2c438aef869f492e231f51ed895/studies/physics-refresh/pipeline-latency/figures/latency-distribution.png)

The [labeled processing timeline](studies/physics-refresh/pipeline-latency/figures/frame-timeline.png) shows actual median and p95 frames.
The [earlier position-model timing](studies/pipeline-latency/README.md) retains its original measurements.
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

Open a study below for its findings and figures. The [complete study guide](studies/README.md#learning-path) orders the retained
collection from motion through outcome prediction and uncertainty. Inputs and reports live in each study's `data/` directory.
The separate signed release archive includes this evidence; Python packages exclude it.

<details>
<summary>Upstream physics refresh</summary>

The [matched reruns](studies/physics-refresh/README.md) use gravity, one shared bounce coefficient and seeded pin nudges.
Matched neural forecasts reproduced the earlier results. Timed physics comparisons retain their changed outcomes and exploratory
cohorts; the packaged default remains fixed. The guide includes architecture, contact, feature and CPU/Metal timing figures.

![Matched observed-input comparison after the physics refresh](https://raw.githubusercontent.com/lavenvale/bouncemarket/c8033f96df58d2c438aef869f492e231f51ed895/studies/physics-refresh/stochastic-replay/figures/observed-input-ablation.png)

</details>

<details>
<summary>50-drop staged campaign</summary>

The [50-drop staged campaign](studies/staged-live-50/README.md) retained ten signed training checkpoints and all candidates.
The incumbent scored 45/50 correct (90%) and Brier 0.0806 at the last observed open-market cutoff; no orders were placed.
All candidates scored worse on that frozen five-round validation cohort, so the campaign retained its original incumbent.
See the [cumulative and relative accuracy](studies/staged-live-50/accuracy.png) and [Brier progress](studies/staged-live-50/brier.png).

![Retained staged accuracy](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/staged-live-50/accuracy.png)

![Retained staged Brier scores](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/staged-live-50/brier.png)

</details>

<details>
<summary>Minimal neural networks</summary>

The original [minimal-NN follow-up](studies/minimal-nn/README.md) separates a five-parameter standalone classifier from a five-parameter
contact correction. On the reused outer partition, the standalone model's three-second Brier was 0.3052 versus the base-rate
control's 0.3012. The separate contact NN's local normal-speed MSE was 4,397 versus 4,622 for one scalar correction.
The [uncertainty guide](docs/uncertainty.md) distinguishes coordinate-rounding sensitivity, held-out calibration frequencies
and independent-drop sampling intervals across the figures.

![Standalone model capacity comparison](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/minimal-nn/standalone-capacity.png)

![Separate contact correction comparison](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/minimal-nn/contact-only.png)

</details>

<details>
<summary>Conservative purchase edges</summary>

The [conservative-edge study](studies/opportunity-edge/README.md) maps recorded prices and calibration support around the
unchanged basic NN. Its fixed 60/30/27-drop comparison did not qualify the conservative screen: at the primary three-second
entry only seven later drops had timely open quotes, and its two hypothetical shares returned -0.02 quoted points versus
+0.93 for the matched raw-NN edge rule. Seven plots and calibration-only information priorities remain available with
[the method and replay commands](docs/opportunity-study.md).

![Conservative-edge policy comparison](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/opportunity-edge/policies.png)

</details>

<details>
<summary>Within-round timing and earlier filter-tuner research</summary>

Optional [within-round timing](docs/bet-timing.md), enabled with `--time-bets`, compares buying now with conditional
future confidence thresholds while keeping user filters fixed. `--tune-policy` is a compatible spelling for timing.
It uses the same outcome NN on projected positions, with bounded physical work and a market-close guard.

The earlier [filter-tuner research](docs/runtime-tuner.md) initialized a secondary NN from five purchase filters and
updated them between drops. Its cost function rewarded shadow-bankroll growth and penalized drawdown and downside returns.
It remains available as an offline study. The [separate study](studies/runtime-tuner/README.md) compares this NN
with fixed controls, non-neural search and cash on the same causal quote tapes. On 27 later replay drops, the NN lost
0.25 stressed quoted points versus 0.50 for fixed controls, with 20.8% maximum settled drawdown. It failed qualification;
the eight figures and retained decisions document this negative result.

![Runtime tuner wealth comparison](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/runtime-tuner/wealth.png)

![Runtime tuner loss components](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/runtime-tuner/loss-components.png)

</details>

<details>
<summary>Physics and contact-network depth</summary>

The [physics and contact-network depth study](studies/hybrid-contact/README.md) uses the retained 80 real drops with 1-10 hidden layers,
three seeds, separate fixed-width and exactly matched-capacity tracks, reserved calibration and causal history refinement.
The original selection-only winner was a seven-layer hybrid. On 17 eligible outer drops, its three-second Brier was **0.5294** versus
**0.1991** for the existing direct classifier and **0.2500** for neutral probability, including neutral fallback for unavailable
forecasts. The direct classifier remains the default. The selected hybrid is available through an explicit `--model` artifact
for bounded evaluation; this exploratory result does not qualify it for promotion.

![Contact-network depth comparison at fixed width and exactly matched capacity](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/hybrid-contact/depth-comparison.png)

The following are the first three sorted test drops declared before illustration replay. They retain unsuccessful forecasts,
support gaps and the observed result; they were selected independently of whether the model was correct.

![First predeclared held-out hybrid forecast example](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/hybrid-contact/held-out-example-01.png)

![Second predeclared held-out hybrid forecast example](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/hybrid-contact/held-out-example-02.png)

![Third predeclared held-out hybrid forecast example](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/hybrid-contact/held-out-example-03.png)

</details>

<details>
<summary>Held-out live trajectory</summary>

One [held-out live drop](studies/live-comparison/data/drop-001-study.json) illustrates how position becomes velocity
and a continuation under the upstream law. Its
[observed result](studies/live-comparison/data/2026-11-28/round-6e43ca46e80d49aeb312107cc548311c-000001.json) is retained separately:

![Observed and upstream-law trajectory of a held-out live drop](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/live-comparison/drop-001-trajectory.png)

![Observed linear velocity and speed of the same drop](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/live-comparison/drop-001-velocity.png)

![Horizontal and vertical position over time for the same drop](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/live-comparison/drop-001-position.png)

A sampled continuation can diverge sharply after a different pin-direction draw. Historical controls and neural forecasts
retain their own scores and declared assumptions. These figures describe saved evidence, not a guarantee of profitable decisions.
The velocity view shows position-derived horizontal velocity, vertical velocity and speed on the original launch clock.

</details>

<details>
<summary>Endpoint likelihood</summary>

Across 1,000 retained synthetic launches, the aligned matrix compares cell-visit frequency, right-outcome likelihood and mean
terminal position, with a separate sampling-uncertainty row. Only visits before the modeled betting deadline contribute.
The [endpoint study](studies/README.md#endpoint-likelihood-and-synthetic-time) retains the original support counts and landing
distributions. These maps group visits by position alone and describe the fixed synthetic solver and launch prior.

![Aligned visit frequency, right-outcome likelihood and mean endpoint with separate sampling uncertainty](https://raw.githubusercontent.com/lavenvale/bouncemarket/4a6ec2572ff8733d84624521608bb310df9a2760/studies/endpoint-likelihood/endpoint-summary.png)

</details>

## Architecture

- [CLI](pkg/bouncemarket/cli/) composes lightweight command declarations and owns configuration, cancellation, logging, and CPU thread settings.
- [Game adapters](pkg/bouncemarket/game/) validate geometry and public events, track independent rounds, and own bounded network operations.
- [Trajectories](pkg/bouncemarket/trajectories/) separate immutable round evidence, strict JSON storage, and within-round derivatives.
- [Physics](pkg/bouncemarket/physics/) implements upstream gravity, shared bounces and seeded pin nudges, with calibration and bounded forecasts.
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

| Input                                    | Scope            | Required           | Default                         | Configuration location                                  |
| ---------------------------------------- | ---------------- | ------------------ | ------------------------------- | ------------------------------------------------------- |
| `BOUNCEMARKET_PLAYER_ID`                 | Player commands  | Browser option     | None                            | Secret-manager supplied process environment             |
| `BOUNCEMARKET_PLAYER_KEY`                | Player commands  | Observer option    | `auto-bet` has a local fallback | Encrypted path in process environment or `--player-key` |
| `BOUNCEMARKET_DEVICE`                    | Neural execution | No                 | `cpu`                           | Process environment; root `--device` overrides it       |
| `--base-url`                             | Game commands    | Except `auto-bet`  | Public game for `auto-bet`      | HTTPS origin argument                                   |
| `--seed`                                 | `study`          | No                 | `7`                             | Argument                                                |
| `--train-samples`, `--test-samples`      | `study`          | No                 | `1024`, `256`                   | Arguments, each 32-100000                               |
| `--epochs`, `--threads`                  | `study`          | No                 | `100`, `1`                      | Arguments, bounded at 1000 epochs and 64 threads        |
| `--events`, `--seconds`                  | `watch`          | No                 | `10`, `30`                      | Arguments, bounded at 1000000 events and 3600 seconds   |
| `--debug`                                | All commands     | No                 | Disabled                        | Root argument, before the subcommand                    |
| `GITHUB_EVENT_NAME`, `GITHUB_EVENT_PATH` | Validation       | Supplied by runner | Synthetic pull request locally  | `scripts/check.py` replay environment                   |
| `BOUNCEMARKET_CONTAINER_PUBLICATION`     | Image delivery   | No                 | Disabled                        | GitHub Actions repository variable, exact value `true`  |
| `MPLCONFIGDIR`                           | Plotting         | No                 | `.cache/matplotlib/`            | Standard process environment                            |

The first offline study requires no environment inputs. Stream budgets can exceed their wall-clock limit by at most a socket read timeout.
An encrypted generated observer can replace a browser credential; see [the configuration and precedence](docs/research.md#configurable-observer-identity).
Closing the stream or interrupting the command releases its owned HTTP connection.
The [research input reference](docs/research.md#inputs) covers the additional commands and their bounds.

## Ball simulation variables

Coordinates start at the top-left: x increases rightward and y downward. Distances are pixels and time is seconds.
The tables distinguish public geometry, state, upstream coefficients and observation controls.

### Geometry and ball state

| Variable            | Units / source                                  | Effect on the ball                                                                                                                                      |
| ------------------- | ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `width`, `height`   | Pixels, public `/board`                         | Set the enclosure, floor, coordinate normalization, and left/right split at `width / 2`.                                                                |
| `ball_r`            | Pixels, `/board`                                | Finite physics radius used for pin/wall contact and floor arrival at `y + ball_r >= height`; separate from the drawn radius.                            |
| `pin_r`, `pins`     | Radius and ordered center coordinates, `/board` | Define every circular obstacle, its contact normal, and the combined contact distance `ball_r + pin_r`.                                                 |
| `wall_slant`        | Pixels, `/board`                                | Insets each wall by `wall_slant * y / height`, changing both contact location and reflected direction.                                                  |
| `last_row_y`        | Pixels, `/board`                                | Starts the central bucket divider; also determines the published solver's market-close crossing.                                                        |
| `countdown_seconds` | Seconds, `/board`                               | Sets the interval between drops; does not accelerate or deflect a falling ball.                                                                         |
| `x`, `y`            | Pixels, required `BallState` inputs             | Current center position. Prefix forecasts use the last admitted measurement.                                                                            |
| `vx`, `vy`          | Pixels/second, required `BallState` inputs      | Initial translational velocity; physical forecasts estimate it from three trailing measured frames.                                                     |
| `ax`, `ay`          | Pixels/second squared, default `None`           | Recorded derivative or frame-averaged total acceleration, including contact impulses. These are diagnostics, not extra forces applied to the next step. |

Geometry is validated by [the board adapter](pkg/bouncemarket/game/board.py); state is declared in
[the physics records](pkg/bouncemarket/physics/records.py). Each captured round retains its own geometry.

### Upstream physics and sampling

The active tracer uses the [upstream game law](https://github.com/Minh-Anh/bouncemarket/blob/358d740e0eda35a06c280d2407e7735265223e81/bouncemarket/game/physics.py).
Its physical inputs are limited to the mechanisms implemented there:

| Input         | Default                     | Meaning                                                                            |
| ------------- | --------------------------- | ---------------------------------------------------------------------------------- |
| `gravity`     | `400` pixels/second squared | Constant downward acceleration.                                                    |
| `restitution` | `0.85`                      | One shared normal-speed bounce coefficient for pins, walls and divider.            |
| `nudge`       | `0.003` radians             | Standard deviation of the seeded direction change after an incoming pin bounce.    |
| `seed`        | `0` in the tracer API       | Replays future pin-direction draws; it does not reveal a live round's hidden seed. |

Integration stays at 240 Hz. Retained samples may use 60, 120 or 240 Hz; the upstream web feed uses 60 Hz and tenths-pixel positions.
The bounded tracer accepts up to 10000 future samples. An unfinished horizon remains unresolved.
`fit` estimates gravity and one shared bounce proxy from complete recorded drops. It retains the upstream nudge default and reports
measurement limits. Ordinary motion plots use fixed upstream defaults without fitting.

`simulate` starts each ball at rest and uses the same stepping law. `--measurement-noise` and `--quantization` are explicit observation
sensitivity controls; they do not add forces. The default uses 0.1-pixel rounding and no extra coordinate noise.
Optional forecast ensembles vary the rounded prefix state and independent future pin draws. They provide conditional sampled bounds,
not calibrated live probabilities. Historical zero-nudge mesh and endpoint controls retain their declared deterministic scope.

### Neural model inputs

The NN learns a side probability from observed motion; it does not apply forces to the ball.
`--features position` is the default and supplies normalized x/y; `velocity` adds vx/vy; `acceleration` also adds ax/ay.
Positions are scaled by board width or height into board-relative coordinates. Optional velocities and accelerations use the same
axis scales and remain signed; they are not constrained to [0, 1]. Derivatives use a trailing quadratic fit with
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
1024 training samples, and 256 independent test samples from seeded canonical-board drops. Its x/y/vx/vy features are sampled
just below the last pin row. Neural tensors use the selected CPU, Metal or CUDA device; physical rollout remains on CPU.
The issued choice is right at `P(right) >= 0.5`, left below it, or an explicit abstention when unavailable.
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
