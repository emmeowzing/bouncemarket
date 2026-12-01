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
The offline control and simulation commands use the reviewed real 90-pin layout. Preserve its packaged provenance and reject
physical geometry drift before public research; synthetic test evidence remains separate from live observations.
Read [the README](README.md) for inputs and [development](docs/development.md) for the observed protocol.
Help must remain available without importing PyTorch or contacting the game.

The root multi-stage Dockerfile provides production and development targets with non-root users and Tini.
Use [container workflows](docs/containers.md) and the profiles in `services/cli-compose.yaml`.
Keep the default-deny build context free of credentials, host environments, captures, Git history and study archives.
Run the maintained image acceptance CLI against both built targets; never test containers with real game orders.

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
`live-test`, `evaluate`, and explicit `auto-bet` default to `assets/default-model.json`; preserve its portable JSON provenance.
`staged-study` scores fresh batches before fitting their labels, keeps the original validation cohort fixed and exports only improved
validation checkpoints. `--commit-best` requires a clean checkout and signs local stage checkpoints, without pushing or placing orders.
`auto-bet` defaults to 60 attempted shares, 60 worst-case reserved points and 20 complete captures; all limits are overridable.
It defaults to the public upstream game, resolves explicit player configuration before `.config/local/observer.gpg`, and creates a
unique private `build/live-bet-TIMESTAMP-SUFFIX` output when omitted. Live orders require explicit player-action authorization;
the packaged default is a position-only 2-32-16-8-2-1 tanh outcome classifier, with no contact reconstruction or physics rollout.
Use [the default architecture and frame decision trees](docs/auto-bet.md) when explaining its model, purchase gates, and outcomes.
Use `--dry-run` for hypothetical purchase validation. Dry-run retains the same observer, model, filters and budgets but never calls
the order transport. Keep hypothetical outcomes and quote-based net points separate from real acceptance and account profit.
Both caps have no fixed upper ceiling; the point budget must remain finite. `--shares-per-round` defaults to one, while repeat
purchases require a fresh frame, the configured `--bet-interval`, and all `--min-share-price`, `--max-share-price`, `--min-win-probability`
and `--min-edge` filters. Both price limits apply to observed one-share quotes, not final execution charges.
Keep `--max-orders` and `--minimum-edge` as compatible aliases.
`--min-points-per-round` defaults to zero. A positive target counts this invocation's reconciled execution charges and selects the
most likely eligible side while bypassing probability/edge thresholds until met. Preserve price, cash, freshness, cooldown and
share/point limits; never retry a refusal or uncertain order. Unpriced accepted charges pause forcing, and dry-run uses quoted
paper spending. With --time-bets, the minimum follows the selected opportunity or close guard while preserving these gates.
`betting-results --input SESSION` reads bounded local evidence without network actions and reports execution-time quality and
net points per all settled games separately from last-open forecast accuracy. Preserve incomplete, unpriced and unknown coverage.
The [bounded live comparisons](docs/live-betting-validation.md) did not establish profitable settings; keep that negative result explicit.
The historical offline tuner study preserves the same fixed target and rejects proposals that increase validation spending shortfall.
Report target completion once per settled drop, including no-purchase drops; finite limits can leave it unmet.
INFO bet actions and settled win/loss totals stream to stdout; root `--debug` adds
causal positions and decision metrics there. Keep warnings/errors on stderr, preserve the JSONL evidence and unresolved outcomes,
and never present decision-time quotes as actual account profit. Containers use the same streams without a TTY.
`auto-bet` waits for an initial numerical account snapshot before live orders and reports starting/current cash, cash change, share
win rate and priced gain/loss averages. Its requested account projection retains only points, shares, spent and last_won; discard
names, bearer identifiers and raw private events. Public capture/watch and default programmatic collection retain their public-only
behavior. Attribute execution costs only when one-share holdings, cash and spending agree; preserve unknown costs and concurrent
activity separately. Account cash change includes unresolved exposure and other account activity.
`--max-share-price` accepts any finite nonnegative filter value, including 2.0; quotes retain the observed game contract.
`--plots --plot-interval 10` coalesces background exports of accuracy, account cash and betting PNGs under the private session's
`plots/` directory, then flushes and joins on exit or cancellation. Score one last observed open-market forecast per complete
non-training drop, keep share win rate distinct, and preserve the numerical receipt and missing cost coverage. Do not open generated
images automatically. See [live session metrics](docs/research.md#live-session-metrics-and-plots).
`auto-bet --live-learn` keeps coordination/inference on CPU and owns one separate `--training-device` worker. Score a settled complete
round before admitting it to training; exclude partial and duplicate motion, freeze the original validation cohort, and retain original
source digests. Require strictly improved fixed-cohort Brier with nondecreasing accuracy before round-boundary adoption. Never change
weights inside a drop or replace committed probabilities with retrospective predictions. Preserve per-model training exclusions and
exact model hashes on forecasts, attempts and settlements. Cancel and reap owned workers before exit.
By default, live learning creates and names a fresh random benchmark account, preserving the existing observer and encrypting new
recovery inputs to its verified GnuPG recipient before the single name request. `--dry-run` disables purchase transport but naming still
occurs. `--reuse-player` explicitly keeps the selected existing account and skips creation/naming; it conflicts with `--fresh-player`.
`--training-window` pins original examples and defaults to 512 recent slots beyond those anchors, at least 512 total and at most 10000.
The seed-19 packaged model uses 5625 original synthetic training anchors and 1875 fixed validation drops from `datasets/upstream-10000`;
its default window is 6137. Installed consumers supply the retained archive with `--learning-data`.
Lifetime duplicate checks and immutable replay files survive eviction. Omit `--seconds` to run until the requested complete live-drop target;
retain the option for an overall deadline. Auto-bet reconnects bounded public reads under the same tracker and purchase budgets, with
bounded backoff for transient read failures. The buyer records confirmed 409 conflicts and recognized 400 market/funds refusals,
retains their reservations and holds that drop while collection continues. Keep rejection and unknown-acceptance counts distinct.
Callback, protocol, permanent read failures, unhandled order refusals and uncertain order effects remain terminal. Never retry a purchase.
Without plots, reuse unchanged aggregates and retain only the latest metric snapshot; numerical evidence and lifetime identities still grow.
Offline hardware acceptance uses synthetic inputs only. See [live learning](docs/research.md#live-learning-during-betting).
Live fits copy the adopted weights into a separate model and start fresh optimizer state. Atomically updated `learning/incumbent.json`
is the explicit run-over-run `--model` checkpoint; retain its sibling inputs and checksum-bound cumulative lineage journal.
Preserve earlier models' frozen exclusion prefixes even after further admissions and fitting-window eviction.
Queue an initial awaiting-evidence plot before account/learner initialization, defer cancellation through resource ownership,
and coalesce repeated termination requests while owned workers drain. Copy growing plot history at export cadence and final cleanup.
`architecture-study` provides offline `run`, `shapes`, `results`, and saved-data `render` operations for decreasing-width and public
pin-row-shaped classifiers. Use [the architecture study guide](docs/architecture-studies.md); preserve shared cohorts, seeds,
depth/parameter controls and exploratory reuse labels. Those offline leaves perform no collection, account actions or default promotion.
The separate `board-resolution` run compares the current cascade with
`2-267-local-Gaussian-32-1` using whole-drop fitting, validation and outer-test partitions. Require all models frozen before test
forecasts and actual fitting-device metadata. Local centers and widths initialize from training coordinates only; tagged portable
models retain their Gaussian basis and fixed-model rounding bounds. Use the guide's parameter queries for exact retained values.
Its explicit `confirm` operation freezes the exact packaged baseline and one earlier-validation-selected cascade before a fixed fresh
paired cohort, with zero orders or fitting. The default `confirmed-brier` promotion policy requires normal target completion,
a strictly positive paired 95% Brier-gain interval and nondecreasing accuracy. Explicit `observed-accuracy` selection instead requires
normal target completion and strictly higher candidate accuracy, while preserving the original interval and statistical gate result.
`promote` atomically replaces only the exact tested baseline. `confirmation-results` verifies retained causal
evidence without fresh inference. Preserve partial cancellation evidence, original validation metadata and the old baseline artifact.
`architecture-study weights run` trains a separate CPU copy of the exact winning cascade on recorded confirmation drops in settlement
order, pinning the original fitting cohort and excluding validation. Keep every initial/post-drop weight and bias, fixed signed scales,
neuron order and source/data receipts. Keep the signed orange/white/blue scale and dashed negative connections accessible beyond color alone.
`weights results` queries bounded checkpoints and connections; `weights render` redraws only
saved states. Follow [the weight-training protocol](docs/architecture-studies.md#watch-the-winning-cascade-learn). This retrospective
training replay neither changes the packaged default nor supplies new independent accuracy evidence.
The separate `bouncemarket-collector` Python package lives under `pkg/bouncemarket-collector/`. Its `source fetch` operation downloads
only two reviewed hash-pinned pure game modules into ignored cache. `generate` invokes those upstream drop and rounding functions
directly in bounded CPU workers, without a server, countdown or HTTP during generation. Preserve seeded pin nudges, 240 Hz integration,
60 Hz tenth-pixel observations and explicit synthetic labels. Keep full drops in resumable SQLite and publish only bounded independently
valid tar.gz shards under `datasets/`. Use [dataset operations](docs/datasets.md), `scripts/local/collect-drops`, and the separate known-ID
`scripts/local/pull-history` wrapper. Never turn source generation into a claim of observed live data or private history access.
`replay-study` measures full-state fresh-future ensembles, one-contact sensitivity, deterministic noise-off controls and matched
position/observed-velocity/temporal input models. Use [the replay protocol](docs/replay-studies.md). Preserve whole-drop uncertainty,
finite Monte Carlo bias diagnostics, source-bound cached parents and all-model freezing before held-out scoring. Sensitivity is not
the fraction of model errors caused by randomness; noise-off is not a live ceiling. Research runs perform no orders or promotion.
The separate explicit `replay-study promote` leaf selects a position checkpoint by complete original-validation Brier, preserves the
previous model and atomically replaces an exact expected baseline. `default-plots` draws its exact retained weights, topology and scores.
An optional `--latency` stage preloads the packaged current default; `--latency-model PATH` selects an explicit frozen timing control.
`latency-study` replays the actual decoder/tracker/causal inference/pure decision chain with resident preloaded weights and records
completed CPU/GPU/transfer/wait spans. Its two saved-data views share exactly the same raw frame records. Use
[latency operations](docs/latency-studies.md); separate weight preload, first inference, steady latency and device-event intervals.
Optional `auto-bet --latency-trace` instruments an already authorized session and never grants player-action authority or restarts it.
Keep local stored replay separate from live transport evidence, account for nested stages once and preserve incomplete traces.
Use [the executed tensor operations](docs/gpu-kernels.md) for the default's named affine, activation, logit and sigmoid programs;
PyTorch owns backend Metal/CUDA kernels and dispatch.
The [upstream physics refresh](studies/physics-refresh/README.md) retains the matched reruns, current-default timing and explicit
before/after receipts. Keep the original generations and packaged model fixed; repeated exposed test cohorts remain exploratory.
The [manual research pipeline](docs/research-ci.md) exposes separate refresh, live, train, and bet dispatches. It does not run on pushes
or a schedule. Only an explicit bet dispatch admits orders, with two required limits and no collection rerun within that dispatch.
`compare`, `model-study`, and `feature-study` retain run/sample-size distributions, source/partition labels, and causal feature contracts.
`brier-study` plots reliability, resolution, and uncertainty versus motion time from stored online forecasts or matched fixed-model replays.
Keep one forecast per independent drop at each cutoff; explicit probability rounding changes the decomposed score.
The opportunity-study command evaluates the unchanged basic NN against public executable quotes with separate calibration,
selection and later whole-drop cohorts. It exports price, edge and support maps, advisory calibration-only priorities and
one-share paper exposure comparisons. Use [the opportunity guide](docs/opportunity-study.md); cohort-frequency intervals are
not per-frame bounds and paper returns are not fills or account profit. Run requires clean committed source; queries do not collect.
Explicit --time-bets compares buying now with first-confidence-threshold stopping rules on bounded stochastic physical futures.
Keep user probability, edge, prices, cooldown and caps fixed; --tune-policy is a compatibility alias for timing. This optional path
requires CPU coordination and a resident position-only outcome model. Build continuations from only the last three measured
positions at the announced cutoff, retain every unfinished member, and exclude the upstream 12-frame pre-close buffer.
Evaluate the same current NN on rounded projected positions without retraining. Future quotes/funds are held at current values
only for comparison and rechecked on every actual decision. Projected peaks are hindsight diagnostics, never known future prices
or causal stopping values. A missed closed window contributes zero; unresolved tails retain explicit ranges. Preserve actual
current probabilities on attempts, INFO decision transitions, and timing_decision evidence. --timing-config accepts only the new
projection/decision groups; --tuner-config aliases it and must reject legacy objective/search files without overwriting them.
Use [within-round timing](docs/bet-timing.md). The [old filter-tuner study](docs/runtime-tuner.md) stays available offline;
auto-bet no longer starts its worker or adopts its controls. No globally optimal timing or live-profit improvement is established.

`refresh` re-fetches explicitly selected historical segments, fits CPU methods on real development rounds,
and commits all fixed methods' left/right forecasts during one later live collection before rendering local studies.
Use a new output directory and retain explicit abstentions, interval bounds, shared cohorts, and training-motion exclusions.
See [the complete local refresh](docs/research.md#complete-local-refresh) for the one-shot command and artifact inventory.

Keep plots directly under `studies/<study-name>/`, reports and raw records under that study's `data/`, and acquisition dates beneath `data/`.
`render-studies` restyles saved measurements and fixed models without collection or training. `mesh-study` renders adaptive-launch
and spatial-probability GIFs; resolution changes numerical budgets, while slowdown also increases sampled detail.
`launch-study`, `contact-study`, and `corner-study` separate observed launch drift, shared-bounce sensitivity and symmetric reversal evidence.
See [the study guide](studies/README.md). Maintain white backgrounds and a separate readable title and question on every figure.
`index-studies` refreshes owned per-study README navigation; preserve the manually authored root guide.
`render-studies --motion-only` refreshes receipt-owned motion views from observed positions and upstream coefficients.
Use only gravity, one shared bounce coefficient and seeded pin-direction nudge in the active physical model.
`organize-studies --retire-legacy-physics` preserves exact ignored recovery copies before retiring extra-force/material studies.
Migrated motion reports use fixed upstream defaults with no fitting; refresh all five bound figures. Keep neural scores and recorded real drops intact.
`render-studies --staged-report PATH --output STUDY` replays all staged score prefixes and writes source/palette/artifact receipts.
`render-studies --uncertainty-only` refreshes organized saved NN, live, corner, distribution, Brier and motion figures, checking
original point measurements and owned artifact bindings. Keep coordinate-rounding sensitivity distinct from held-out sampling
and calibration intervals; empty or unbound evidence stays unavailable. See [uncertainty](docs/uncertainty.md).
`minimal-study` runs separate five-parameter standalone-classification and contact-correction tracks from the retained necessity
partitions, with seven/nine-parameter feature controls. Freeze weights before outer-test evaluation and label reuse exploratory.
See [minimal neural networks](docs/minimal-nn.md); no live collection or default replacement is implied.
`hybrid-study` reuses the retained whole-drop partitions for native contact reconstruction, fixed-width/exact-capacity depth sweeps,
selection-only pre-close Brier and reserved calibration. Its portable artifact works with existing live `--model` inputs and bounded
automation. Keep finite rolling-history state support separate from continuous launch enclosures and sampling/calibration intervals.
Use [the hybrid guide](docs/hybrid-contact.md); fresh confirmation is reserved and no default promotion follows from local MSE.
Retain every reviewed study input and report in Git. Packages exclude `studies/`; the signed release attaches a separate complete archive.
`hybrid-study refine` compares frozen contact laws and explicit support recovery on new recorded market announcements, with separate
selection, calibration and confirmation cohorts. It performs no collection/orders/default mutation; use `refinement-results` for bounded
read-only evidence queries. Require its independent count, paired Brier, accuracy, availability and timing gates before proposing default promotion.
`index-studies` maintains concise navigation and requires a plot for every generated study guide.
`organize-studies --input studies --consolidate` combines feature variants and moves shared run metadata into the live comparison.
`render-studies --summaries-only --input studies --output studies` plots retained physics, neural timing and contact confirmation evidence.
Preserve source measurements, update references and generators together, and publish all reviewed study plots and data.

## Validation

Use Node from `.tool-versions` and install the development parsers with `npm --prefix scripts/documentation ci --ignore-scripts`.
The [hook suite](docs/hooks.md) exposes each quality check independently; CI uses its read-only manual stage.

```bash
poetry run python scripts/check.py
poetry run pre-commit run --all-files
```

Preserve explicit neural device placement, independent held-out trajectories, strict types, bounded streams,
sanitized diagnostics, explicit client ownership, and machine-readable report outputs.
CPU remains the default; root `--device` or `BOUNCEMARKET_DEVICE` selects Metal/CUDA for classifiers and contact fitting.
Require physical devices without Metal CPU fallback, and preserve the CUDA toolkit's matching native library pins.
Native physical rollouts and certified interval bounds remain CPU arithmetic. Use `benchmark-neural` to time completed
resident/transfer/prefix calls and `scripts/check.py --suite gpu` for explicitly required hardware acceptance.
Follow [GPU execution](docs/neural-runtime.md), including float32 Metal fitting and manual, cost-approved Nvidia CI.
Change a protocol schema and its positive and negative synthetic fixtures together.
Review packaged schemas and exclude tests and runtime captures from distributions.

This is an unreleased research checkout. Builds are local artifacts; publishing packages, tags, or releases requires explicit authorization.
Signed version tags use the [PyPI pipeline](docs/publishing.md); branch pushes do not upload packages.
Standalone outcome-classifier architecture and optimizer defaults live in the static `NETWORK_SETTINGS` map in `learning/network.py`.
Use [the objective reference](docs/model-objectives.md) for training losses, observation units, contact reconstruction and selection gates.
Preserve saved network contracts and legacy loading when changing those defaults.
`train --hidden-layers` overrides each hidden width for one fit; feature inputs and the one-logit binary head remain contract-derived.
`matrix-study` collects the full real training target before any fitting, freezes every method, then acquires a separate shared live test.
Its status/results leaves are read-only; keep source/settings pinned during a resumable run. See [the matrix guide](docs/model-matrix.md).
`necessity-study` compares zero-weight published physics, one shared contact coefficient and a tiny shared contact correction NN.
Keep whole-drop training, material-selection and outer-test partitions separate; use the same branch mesh and forecast budgets.
Its calls use conditional probability bounds and hypothetical costs, with unresolved/late forecasts abstaining. See [the guide](docs/nn-necessity.md).
`boundary-study` reuses the earlier test partition and validation-only launch illustrations without collecting or fitting.
Keep uniform/boundary refinement and single/mass readouts distinct, unfinished point mass explicit, and zoom weights relative to the
original prior. Compare Brier on common before-close cohorts with neutral fallback at identical runtime allowances. Its four unfitted
controls also belong to the 157-method live matrix. See [the boundary guide](docs/boundary-sensitivity.md).
See [contribution guidance](CONTRIBUTING.md) and [security reporting](SECURITY.md).
