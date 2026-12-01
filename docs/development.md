# Development and protocol

## Package responsibilities

`pkg/bouncemarket/` is organized by ownership. `game/` handles public protocol and transport,
`trajectories/` owns independent motion records and storage, `physics/` implements the upstream stepping law and bounded forecasts,
and `learning/` trains and evaluates portable device-selected classifiers. `studies/` composes experiments from those layers;
its Brier, distribution, model, and live subpackages separate measurements from rendering.
`visualization/` provides shared figure styling and independent per-round chart builders.

`cli/` owns executable configuration and process lifecycle. Its command modules register argument declarations
without importing PyTorch, SciPy or Matplotlib. Scientific code receives explicit inputs and does not
depend on CLI namespaces. The package-level environment mapping remains the single process-input owner.
Exceptions remain centralized in `exceptions.py`; exclusive byte publication stays in `storage.py`.

The command syntax and round/model JSON formats are preserved. Rendering receipts use package-relative
source paths, including the calculation and styling modules involved after the split. The existing
`bouncemarket` console command and `python -m bouncemarket.cli` use the same dispatcher.

## Protocol evidence

The public [game frontend](https://bouncemarket.minhanhday.com/) was inspected on 2026-11-27.
It reads `GET /board`, opens `GET /events?player=...`, and submits `POST /buy` with `player`, `side`, and `frame`.
The stream mixes `game`, `me`, `leaderboard`, and `card` events. The CLI emits only its typed public `game` projection.
The game page exposes no official client SDK or versioned schema. The bundled schemas are project-owned observed contracts.
Unknown extension fields are ignored; malformed required fields fail explicitly.

`game.positions` can include positions buffered ahead of the currently displayed frame.
Captures therefore preserve both `frame` and `first_position`. A later study must respect availability time
and split complete rounds before deriving features; buffered future coordinates cannot be treated as observations already visible to a player.
The offline study uses seeded drops under the pinned upstream stepping law and separate training/test generators.
Its late-prefix accuracy is a pipeline control; it does not measure live-game accuracy.

## Resource and failure boundaries

Board bodies and SSE records are limited to 128 KiB. Event collections have explicit count and time budgets.
HTTP clients use a ten-second timeout, refuse redirects, and ignore ambient proxy and authentication configuration.
Injected clients remain caller-owned. Owned clients and responses close on failure, cancellation, or normal completion.
Only the game endpoint selected by the caller receives the player credential.

An order is a single POST. Non-timeout 4xx responses retain a typed refusal with the HTTP status and a fixed safe reason category.
Auto-bet can hold the current drop and continue observing after a 409 conflict or a recognized 400 market/funds refusal.
Other refusals remain terminal. A timeout, redirect, 5xx or lost response leaves an unknown outcome,
which requires checking the game before another action. No command automatically resubmits a points-spending action.
Interactive play refreshes a public update before each prompt. The server price can move before execution.

## Reproduce checks

The [repository tool guide](../scripts/README.md) documents validation, release setup and optional rate-limited GitHub object recovery.

Install the locked documentation tools with `npm --prefix scripts/documentation ci --ignore-scripts` using the Node version in `.tool-versions`.
Follow [the hook suite](hooks.md) for installation, individual check IDs, stage behavior, and supported input boundaries.

```bash
poetry run python scripts/check.py --suite quality
poetry run python scripts/check.py --suite test --event pull_request
poetry run python scripts/check.py --suite build
```

The maintained runner owns its source root and child environment. It points subprocesses at the current project interpreter
and supplies synthetic event payloads. `--debug` enables its detailed audit log on stderr.
Tests exercise malformed input, arbitrary SSE chunk boundaries, private-event filtering, timeout behavior, ownership,
uncertain order outcomes, CPU execution, deterministic seeds, and independent generated evaluation data.

The published-solver regression compares complete serialized traces with the frozen pre-refactor implementation in
`tests/fixtures/published_solver_reference.py`. Its bytes must match the manifest's fixture hash before the comparison;
the original source revision and hash remain recorded separately. Only import-group whitespace differs from that source.
The reference, current solver and zero-output correction run on the same platform, preserving exact state, contact and terminal
comparisons without numerical tolerances. Historical trace digests remain provenance: Python's
[math functions use the platform C math library](https://docs.python.org/3.14/library/math.html), so a digest captured on macOS
is not a portable expectation for Linux. Keep the reference fixture frozen when changing the current solver.

CI pins action commits and shares the lockfile, runtime file, and check runner with local development.
Quality/build and tests start independently. The final gate requires both producer jobs to succeed.
No workflow publishes a package, tag, deployment, credential, or generated source commit.

The [neural runtime guide](neural-runtime.md) separates NN latency from adaptive physical forecast cost and documents
CPU, Metal and CUDA execution, portable artifacts and the manually dispatched GPU acceptance stage.
