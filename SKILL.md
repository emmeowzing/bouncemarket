---
name: bouncemarket-research
description: Run and maintain CPU trajectory research and explicit public-game workflows from this checkout.
---

# Bounce Market Prediction

Use this existing checkout with its selected Python and committed Poetry lockfile.
Implementation lives under `pkg/bouncemarket/`, tests under `tests/`, and tooling under `scripts/`.
The package separates `cli/`, `game/`, `trajectories/`, `physics/`, `learning/`, `studies/`, and `visualization/`.
Keep scientific calculations independent of CLI namespaces, and preserve lightweight help at every command leaf.
See [package responsibilities](docs/development.md#package-responsibilities) before moving definitions or source receipt inputs.

## First useful workflow

```bash
poetry sync
poetry run bouncemarket study
```

This runs a bounded synthetic CPU experiment with JSON output and stderr audit logs.
Read [the README](README.md) for inputs and [development](docs/development.md) for the observed protocol.
Help must remain available without importing PyTorch or contacting the game.

For frame capture, physical tracing, noise/delay diagnostics, stored-round training, and optional full-round plots,
follow [trajectory research](docs/research.md). A round starts at the first drop and finishes only after bottom contact
and a newly published market result. Keep every reset independent, including training/test assignment and derivatives.

## Game operations

`board` reads public geometry. `watch` opens an explicit bounded stream and discards private event types.
`capture` collects public round projections through the existing player stream without placing orders.
`player-key` can generate a separate username-keyed observer with a secret salt encrypted to an existing GnuPG key.
Keep generated inputs under ignored `.config/local/`, preserve existing generations, and never emit their bearer UUID or salt.
`buy` and interactive `play` can spend the existing player's game points. Invoke them only when the requested task authorizes player actions.
Never execute orders as a test or treat a timeout as proof of rejection. No automatic order retry is permitted.
Obtain `BOUNCEMARKET_PLAYER_ID` from the established secret-manager environment. Never retain it in source, logs, fixtures, or arguments.
Alternatively select the encrypted observer with `--player-key` or `BOUNCEMARKET_PLAYER_KEY`; an explicitly present browser UUID wins.
`live-test` commits forecasts before settlement. Keep those observations separate from later offline training or replay.
`compare`, `model-study`, and `feature-study` retain run/sample-size distributions, source/partition labels, and causal feature contracts.
`brier-study` plots reliability, resolution, and uncertainty versus motion time from stored online forecasts or matched fixed-model replays.
Keep one forecast per independent drop at each cutoff; explicit probability rounding changes the decomposed score.

`refresh` re-fetches explicitly selected historical segments, fits CPU methods on real development rounds,
and commits all fixed methods' left/right forecasts during one later live collection before rendering local studies.
Use a new output directory and retain explicit abstentions, interval bounds, shared cohorts, and training-motion exclusions.
See [the complete local refresh](docs/research.md#complete-local-refresh) for the one-shot command and artifact inventory.

## Validation

Use Node from `.tool-versions` and install the development parsers with `npm --prefix scripts/documentation ci --ignore-scripts`.
The [hook suite](docs/hooks.md) exposes each quality check independently; CI uses its read-only manual stage.

```bash
poetry run python scripts/check.py
poetry run pre-commit run --all-files
```

Preserve CPU-only tensor placement, independent held-out trajectories, strict types, bounded streams,
sanitized diagnostics, explicit client ownership, and machine-readable stdout.
Change a protocol schema and its positive and negative synthetic fixtures together.
Review packaged schemas and exclude tests and runtime captures from distributions.

This is an unreleased research checkout. Builds are local artifacts; publishing packages, tags, or releases requires explicit authorization.
See [contribution guidance](CONTRIBUTING.md) and [security reporting](SECURITY.md).
