# Bounce Market Prediction

[![Combined statement and branch coverage (local): 90.80%](https://img.shields.io/badge/local%20coverage-90.80%25-2F6B2E?labelColor=241A15)](docs/verification.md)

My independent CLI and CPU modeling studies for the [Bounce Market points game](https://bouncemarket.minhanhday.com/).
Inspect the board, collect public game events, choose individual orders interactively, and run reproducible CPU experiments.
This repository is not affiliated with the game operator.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Quick start](#quick-start)
- [Game workflows](#game-workflows)
- [Offline study](#offline-study)
- [Architecture](#architecture)
- [Inputs](#inputs)
- [Development](#development)

<!-- mdformat-toc end -->

## Quick start

From this checkout, with Python 3.14 through 3.15.0 and Poetry installed:

```bash
poetry sync
poetry run bouncemarket study
```

The command prints JSON with held-out accuracy, Brier score, seeds, package versions, and `"device": "cpu"`.
INFO audit logs go to stderr. Add `--debug` before the subcommand for training diagnostics.
Linux installs the explicitly selected CPU PyTorch wheel. All model parameters and tensors use CPU on every platform.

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

For the commands below, supply your existing browser player UUID as `BOUNCEMARKET_PLAYER_ID` through your secret manager.
In the game's browser developer console, `localStorage.getItem("playerId")` retrieves it. Treat it as a bearer credential.
Keep it out of command arguments, shell history, Git, captures, and logs. The CLI does not load dotenv files.

```bash
poetry run bouncemarket watch --base-url https://bouncemarket.minhanhday.com --events 10 --seconds 30
poetry run bouncemarket play --base-url https://bouncemarket.minhanhday.com
poetry run bouncemarket buy --base-url https://bouncemarket.minhanhday.com left
```

`watch` emits JSON Lines containing only the public game projection. Private player, leaderboard, and card events are dropped.
`play` refreshes the market before prompting for each one-share order. `buy` submits one selected share immediately.
Orders use game points at the server's execution price. Failed or uncertain orders are never retried automatically.

Collect 100 independent drops, with optional plots rendered after collection:

```bash
poetry run bouncemarket capture \
    --base-url https://bouncemarket.minhanhday.com \
    --rounds 100 --seconds 3600 --output captures/session --resume --plots
```

A round starts at the first drop and ends only after bottom contact and a newly published market result.
Resets, missing frames, and incomplete settlement remain separate records. Partial rounds are retained and excluded from supervised learning.
See [trajectory research](docs/research.md) for historical import, force fitting, noise and delay diagnostics,
CPU training/test workflows, live forecasts, play-by-play replay, and full-trajectory velocity plots.
It also covers [configurable salted observer keys](docs/research.md#configurable-observer-identity),
[run/sample-size histograms](docs/research.md#compare-runs-and-sample-sizes),
[NN confidence and depth accuracy](docs/research.md#nn-confidence-and-accuracy-versus-depth), and derivative feature comparisons.
The [endpoint inventory](docs/endpoints.md) documents all routes observed in the game and sharing frontends.

## Offline study

```bash
poetry run bouncemarket study --seed 7 --train-samples 1024 --test-samples 256 --epochs 100 --threads 1
```

The bounded study trains a small PyTorch classifier on independent synthetic trajectories with reflecting side walls.
Training and held-out trajectories use separate seeded generators. This checks the research pipeline;
its toy trajectories do not reproduce the game's server-side pin collisions or establish live-game prediction accuracy.
Reports use JSON rather than executable model serialization.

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

## Inputs

| Input                                    | Scope           | Required           | Default                        | Configuration location                                |
| ---------------------------------------- | --------------- | ------------------ | ------------------------------ | ----------------------------------------------------- |
| `BOUNCEMARKET_PLAYER_ID`                 | Player commands | Browser option     | None                           | Secret-manager supplied process environment           |
| `--base-url`                             | Game commands   | Yes                | None                           | Explicit HTTPS origin argument                        |
| `--seed`                                 | `study`         | No                 | `7`                            | Argument                                              |
| `--train-samples`, `--test-samples`      | `study`         | No                 | `1024`, `256`                  | Arguments, each 32-100000                             |
| `--epochs`, `--threads`                  | `study`         | No                 | `100`, `1`                     | Arguments, bounded at 1000 epochs and 64 threads      |
| `--events`, `--seconds`                  | `watch`         | No                 | `10`, `30`                     | Arguments, bounded at 1000000 events and 3600 seconds |
| `--debug`                                | All commands    | No                 | Disabled                       | Root argument, before the subcommand                  |
| `GITHUB_EVENT_NAME`, `GITHUB_EVENT_PATH` | Validation      | Supplied by runner | Synthetic pull request locally | `scripts/check.py` replay environment                 |
| `MPLCONFIGDIR`                           | Plotting        | No                 | `.cache/matplotlib/`           | Standard process environment                          |

The first offline study requires no environment inputs. Stream budgets can exceed their wall-clock limit by at most a socket read timeout.
An encrypted generated observer can replace a browser credential; see [the configuration and precedence](docs/research.md#configurable-observer-identity).
Closing the stream or interrupting the command releases its owned HTTP connection.
The [research input reference](docs/research.md#inputs) covers the additional commands and their bounds.

## Development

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
