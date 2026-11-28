# Real-data architecture and method matrix

`matrix-study` collects a complete training corpus, fits every predeclared method, freezes its artifacts, and only then opens a later
live test stream. The default campaign fits all 1,000 independent newly collected real drops and tests on 100 later drops.
It never places orders or replaces the packaged default model.

## What the matrix varies

| Method family              | Variations                                                                                                                        | Training evidence                                      |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| Neural                     | Position; velocity with 3/9-frame windows; acceleration with 3/9-frame windows. Each uses hidden depths 1-10 and seeds 7, 19, 43. | All 1,000 training drops for every fit.                |
| Candidate physics          | One bounded force/contact calibration.                                                                                            | The same complete training corpus.                     |
| Published server solver    | Conditional launch mesh with explicit unresolved mass and abstentions.                                                            | Fixed source and launch prior; no fitting.             |
| Launch-boundary strategies | Uniform/boundary refinement crossed with single-path/prior-mass readouts, each with a 100-ms update allowance.                    | Fixed source and launch prior; zero fitted parameters. |
| Neutral reference          | Constant P(right)=0.50; categorical ties select right.                                                                            | No fitting.                                            |

This produces 150 neural variations plus seven references, for 157 methods. Hidden width stays at 32 throughout the depth comparison. Activation,
optimizer and learning rate default to `NETWORK_SETTINGS`; the run records their resolved values before collection.
Replicate seeds use the same test drops. They measure initialization variation and do not multiply the independent sample count.

Every neuron count in a hidden-layer tuple is configurable. For example, `--hidden-layers 64 32 16` in `train` produces three hidden
layers with unequal widths. Inputs have 2, 4 or 6 neurons according to the feature contract, and the binary head has one output logit.
See [network shape and training options](research.md#static-network-shape-and-training-algorithm).

The four boundary controls have explicit categorical settings in each frozen method binding. Both refinement strategies use the same
240 Hz solver, launch prior, integration quanta and numerical caps. Boundary refinement prioritizes sampled opposing outcomes while
retaining regular widest-cell exploration. The mass readout sums compatible starting-position quadrature and carries unfinished paths
as unknown, with formal interval bounds retained separately. Each live arm owns an independent timed mesh; missing readouts abstain.
These controls do not train on the 1,000-drop corpus. See the [offline boundary study](boundary-sensitivity.md) for the factorial,
runtime-matched Brier comparison and validation-only initial-position zooms.

## Run from a checkout

Use the locked Poetry environment on macOS or Linux, an available GnuPG decryption key, and your own encrypted observer.
Follow [observer setup](research.md#configurable-observer-identity) first. From the checkout root:

```bash
poetry sync
poetry run bouncemarket matrix-study --output studies/architecture-matrix-1000 run \
  --base-url https://bouncemarket.minhanhday.com \
  --player-key .config/local/observer.gpg \
  --training-rounds 1000 --test-rounds 100 \
  --depths 1 2 3 4 5 6 7 8 9 10 --width 32 --seeds 7 19 43 --epochs 200 \
  --connection-seconds 3600 --total-seconds 43200 --prediction-stride 60
```

As with other game commands, an explicitly present `BOUNCEMARKET_PLAYER_ID` takes precedence over `--player-key`.
Credentials and encryption keys remain local inputs; the public study contains only sanitized trajectories, model artifacts and evidence.
Public observations and results are intended for retention in Git. The game operator receives the observer UUID used for its stream.

The collection takes hours at the game's actual cadence. Each connection is bounded to one hour and the entire invocation to 12 hours.
Normal connection boundaries resume toward the same target. Transient read failures use bounded exponential backoff and respect a
server `Retry-After` within the remaining budget; five consecutive
connections without new independent drops stop the campaign. Permanent HTTP denials, changed board geometry and invalid records fail
instead of retrying indefinitely. The command retains complete and partial evidence and can resume with the exact same arguments.

Keep the checkout at the initiating source commit while it runs. A source/settings change requires explicit reconciliation or a separate
study generation. A local writer lock prevents two invocations from mutating the same study; keep its directory and lock file in place
while a writer is active. Reboots stop local processes, so restart explicitly from the retained evidence after recovery.

## Inspect progress and results

These commands read local evidence without collection, fitting, source refresh or credential access:

```bash
poetry run bouncemarket matrix-study --output studies/architecture-matrix-1000 status --tail 5
poetry run bouncemarket matrix-study --output studies/architecture-matrix-1000 results --limit 200
poetry run bouncemarket matrix-study --output studies/architecture-matrix-1000 results --method-prefix nn-velocity-3 --limit 50
```

`results` reports unavailable evidence until the full later cohort finishes. Every model must first have all 1,000 unique complete
training drops. The ordinary `train` command retains its existing whole-round validation split; this matrix explicitly fits the whole
training corpus and reserves the separately acquired later cohort for evaluation.

Each live batch uses the same announced prefix for every method and records the actual received betting-open flag. Every model emits
a probability or explicit abstention before a complete batch marker is flushed. Scoring selects the latest complete observed-open batch
per independent settled drop. Buffered future coordinates, closed-market updates, duplicate motion and training overlap cannot add
eligible test observations. Detailed audit events retain synchronous per-method and batch computation delays; observed-open forecasts
do not establish executable order latency.

Audit files rotate losslessly at 32 MiB per file. Each campaign admits at most one GiB of detailed method events and 512 MiB of common
batches; reaching a bound stops further collection with the existing evidence preserved. Completed/abandoned inference caches and
consumed prediction buffers are released instead of retaining every round in memory.

## Output and interpretation

| Output                                                             | Evidence                                                                                                      |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------- |
| `data/specification.json`                                          | Source revision/digest, public origin and all predeclared settings.                                           |
| `data/YYYY-MM-DD/training/`, `data/YYYY-MM-DD/live/`               | Raw real cohorts with partial and repeated records preserved; admission deduplicates complete numeric motion. |
| `data/models/`, `data/physics-fit.json`, `data/frozen-matrix.json` | Every fitted variation, all training identities/motion hashes and the pre-test freeze time.                   |
| `data/live-events/`, `data/live-batches/`                          | Pre-settlement method forecasts, explicit abstentions, common observed-open cutoffs and computation times.    |
| `data/progress.jsonl`                                              | Append-only lifecycle and independent-drop counters.                                                          |
| `data/matrix-report.json`                                          | Per-drop decisions, complete variation scores, coverage and all-method matched scores.                        |
| `depth-accuracy.png`, `depth-brier.png`                            | Full feature/depth matrices, separately labeled by initialization seed, with scored counts in each cell.      |
| `accuracy-matrix.csv`, `README.md`                                 | Every variation and reference with accuracy, Wilson 95% intervals, Brier score and source bindings.           |
| `data/matrix-artifacts.json`                                       | Exact artifact hashes, saved-report binding, cached palette and renderer source digests.                      |

Accuracy and its interval count independent drops. Prefixes and initialization replicates do not inflate the denominator.
Coverage reports which drops had an available forecast at the selected common cutoff. Missing forecasts remain unavailable; they are
not converted to zero accuracy. An all-method comparison can have fewer drops when a reference abstains, so the complete CSV retains
both available-cohort scores and a separate same-drop matched table.

The per-seed Wilson intervals are marginal binomial intervals. The matrix is an exploratory architecture comparison; selecting a winner
from its live scores needs another untouched confirmation cohort before claiming an independently confirmed improvement.

Restyle only the saved measurements into a new presentation directory:

```bash
poetry run bouncemarket matrix-study --output studies/architecture-matrix-1000 render \
  --destination build/architecture-matrix-presentation
```

This copies the score evidence and renders tables/figures without collecting or retraining. Raw trajectories and weights stay in the
original study. Identical rendering retries preserve existing bytes; changed presentation uses a new destination.
