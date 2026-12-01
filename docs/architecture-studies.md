# Classifier shape studies

The [upstream physics refresh](../studies/physics-refresh/README.md#matched-architecture-and-input-results) reruns the retained cascade,
pin-row, Gaussian-field and stochastic input comparisons from the reduced physical contract. Every matched validation and test forecast
reproduces the earlier values; the original reports and fixed default provenance remain preserved.

These two offline studies compare outcome accuracy for a decreasing-width network and a network shaped like the public pin rows.
Both preserve the position-only inputs, one-logit head, tanh activation, Adam learning rate 0.02 and fixed 200-epoch budget.
These offline comparisons preserve the earlier baseline; the subsequent fresh selection is described below.

## Shapes and controls

| Study    | Requested hidden widths                      | Fitted parameters | Controls                                                                             |
| -------- | -------------------------------------------- | ----------------: | ------------------------------------------------------------------------------------ |
| Cascade  | `32,16,8,2`                                  |               781 | Baseline `32`; equal-depth `32,32,32,32`; exact-capacity shallow `195`.              |
| Pin rows | `32,48,64,80,96,112,128,144,160,176,192,208` |            187569 | Baseline `32`; twelve layers of `32`; twelve layers of `130` with 187851 parameters. |

The real board has twelve rows containing two through thirteen pins. Multiplying each row population by sixteen makes the first
hidden layer 32 wide. This is a fully connected network with widths inspired by geometry; its edges remain dense learned connections.
The pin-row capacity control is the closest constant integral width at the same depth, exceeding the requested model by 282 parameters.
Input width two and output width one are included in every scalar count, together with all biases.

Query the exact declarations from a locked checkout without fitting:

```bash
poetry run bouncemarket architecture-study shapes --family cascade
poetry run bouncemarket architecture-study shapes --family pin-rows
```

## Reproduce the experiments

From the repository root with `poetry sync` complete and reviewed source committed, choose two unused output directories:

```bash
poetry run bouncemarket --device cpu architecture-study --output build/cascade-accuracy run \
  --family cascade --dataset studies/development/data/2026-11-28 --dataset studies/cascade-accuracy/data \
  --reference-model studies/stochastic-replay/data/prior-default.json \
  --seeds 7 19 43 --epochs 200
poetry run bouncemarket --device cpu architecture-study --output build/pin-row-accuracy run \
  --family pin-rows --dataset studies/development/data/2026-11-28 --dataset studies/cascade-accuracy/data \
  --reference-model studies/stochastic-replay/data/prior-default.json \
  --seeds 7 19 43 --epochs 200
```

Ignored build destinations keep the source checkout clean for both measurements. After reviewing the results, retain both studies:

```bash
test ! -e studies/cascade-accuracy && cp -R build/cascade-accuracy studies/cascade-accuracy
test ! -e studies/pin-row-accuracy && cp -R build/pin-row-accuracy studies/pin-row-accuracy
```

Each study independently fits twelve models: four architectures with three initializations. All runs use the reference model's exact
16 training and five validation drops in the same order. Partition assignment stays fixed across seeds. `--reference-model PATH`
selects another portable reference with retained fitting and validation membership; its complete original source records must match.
The command reads saved public data and performs local fitting and scoring.

Every model freezes before evaluation. At each predeclared depth from 10% through 90% of floor depth, score one forecast from the first
observed downward crossing per independent validation drop. The plotted mean and min/max band describe initialization variability
across seeds. Five reused drops provide exploratory comparison evidence with coarse 20-percentage-point per-seed accuracy steps.
They provide no independent confirmation of a newly selected architecture. The larger collect-first campaign remains a separate workflow.

## Saved evidence

Plots sit directly under the study root. `data/` retains the exact copied cohorts, all portable models, their hashes, per-drop depth
probabilities, seed and timing evidence, committed source revision, numerical report and palette/renderer receipt.
The [cascade study](../studies/cascade-accuracy/README.md) and [pin-row study](../studies/pin-row-accuracy/README.md) contain the measured results.

Query saved forecasts without fitting or acquisition:

```bash
poetry run bouncemarket architecture-study --output studies/cascade-accuracy results --method-prefix cascade --limit 3 --depth 0.9
```

Render those retained probabilities to an unused destination without repeating fits or inference:

```bash
poetry run bouncemarket architecture-study --output studies/cascade-accuracy render --destination build/cascade-rerender
```

The shared [objective reference](model-objectives.md) defines fitting cross-entropy, Brier and accuracy. The implementation lives in
[the architecture study](../pkg/bouncemarket/studies/architectures.py), with lazy [CLI operations](../pkg/bouncemarket/cli/commands/architectures.py).

## Fresh cascade confirmation

`confirm` freezes the exact selected baseline and chooses one cascade seed solely by the earlier validation Brier at 90% depth.
The historical reproduction below selects its original baseline explicitly. A new experiment against today's packaged model must
supply its complete matching original training and validation archive; historical confirmation scores do not transfer to new weights.
It copies both models and writes an immutable plan before opening the existing observer's public stream. Every tensor stays fixed.
The candidate carries the original validation membership so a qualified promoted model remains usable by live learning.

From a clean committed checkout with the existing encrypted observer key available:

```bash
poetry run bouncemarket --device cpu architecture-study --output build/cascade-confirmation confirm \
  --base-url https://bouncemarket.minhanhday.com --player-key .config/local/observer.gpg \
  --baseline studies/cascade-confirmation/data/baseline.json \
  --rounds 100 --max-complete 200 --seconds 3600 --prediction-stride 15
```

Both models commit probabilities from the same received prefix while the server reports betting open. The score uses the last such
pair before each complete result. Original development motion, repeated confirmation motion and drops without an open forecast are
excluded explicitly. Collection stops at the fixed eligible target, complete-drop allowance or overall deadline. Scores never control
an early stop, refit or candidate change. The command reads public updates and places zero orders.

Promotion requires normal completion of all 100 eligible drops, a strictly positive lower endpoint of the paired 95% Brier-gain
percentile-bootstrap interval and cascade accuracy at least equal to the exact shipped baseline. Resampling uses independent whole
drops, seed 7 and 2000 replicates. The interval describes this observed cohort; it does not establish future betting returns.
Cancellation retains an incomplete report and available plots, then propagates the interruption. An incomplete study cannot qualify.

Query verified retained evidence, then promote only if every gate passed:

```bash
poetry run bouncemarket architecture-study --output build/cascade-confirmation confirmation-results
poetry run bouncemarket architecture-study --output build/cascade-confirmation promote
```

The explicit accuracy-first policy selects a strictly more accurate candidate after normal fixed-target completion:

```bash
poetry run bouncemarket architecture-study --output build/cascade-confirmation promote --policy observed-accuracy
```

This policy retains the original Brier interval and `qualifies` result. `confirmed-brier` remains the default policy.
The query checks journal ordering, model hashes, matching retained arrivals, complete motion and the recomputed statistical decision.
Promotion atomically replaces only the exact baseline tested, preserving an external edit and retaining the previous baseline in
the study. These operations neither commit nor push. An already running process keeps its loaded weights until explicitly restarted.
The study retains its plan, both models, raw public rounds, committed probability journal, numerical report and plot receipt under `data/`.

The retained [100-drop fresh confirmation](../studies/cascade-confirmation/README.md) measured 88% cascade accuracy versus 86% for
the exact packaged baseline, with Brier 0.091133 versus 0.097221. The paired Brier-gain interval was [-0.020118, 0.028882].
Its lower endpoint failed the original statistical gate. The more accurate frozen cascade was subsequently selected as the packaged
default under the explicit `observed-accuracy` policy; the inconclusive interval remains part of the retained result.

## Watch the winning cascade learn

The [weight-training study](../studies/cascade-weights/README.md) animates all 722 connection weights and 59 biases in the
`2-32-16-8-2-1` cascade. The original comparison kept both models frozen and did not record training updates. This separate
experiment starts a research copy from the exact winning checkpoint and trains on the same 100 recorded drops in settlement order.

From a clean committed checkout after `poetry sync`, use an unused output directory:

```bash
poetry run bouncemarket architecture-study --output build/cascade-weights weights run \
  --source-study studies/cascade-confirmation --development studies/cascade-accuracy/data \
  --rounds 100 --epochs 200 --frame-ms 160
```

After each complete drop, the growing training cohort contains the original 16 training drops and every replay drop admitted so far.
Each update copies the preceding weights and starts fresh Adam state at the saved learning rate, using 200 full-cohort epochs.
Five causal position prefixes per trajectory supply the training examples. The original five validation drops remain excluded.
The GIF contains 101 actual checkpoints: the initial weights and one state after each admitted drop. Training runs on CPU with one
thread. This command uses saved public data and performs local training and rendering.

Line thickness represents absolute connection weight on a fixed `log1p` scale. The diverging scale runs from orange for negative values,
through white at zero, to blue for positive values; neuron fills show biases on that same scale. Negative connections are also dashed,
while nonnegative connections are solid, so sign is encoded beyond color. This follows [Color Universal Design](https://jfly.uni-koeln.de/color/).
Five matrix panels expose every connection without line crossings. All frames retain the same neuron order and one global symmetric
color scale with symmetric logarithmic normalization and a linear interval from -0.1 to 0.1. No weights or frames are interpolated.
Playback pauses at the initial and final states. The numerical history retains
every scalar, cohort membership, input/model digests, controls and source revision. The plot receipt binds that history, renderer,
palette, frame timing and output hashes. The final PNG provides a static architecture view.

Query an exact connection, or redraw saved checkpoints without repeating training:

```bash
poetry run bouncemarket architecture-study --output studies/cascade-weights weights results \
  --drop 50 --connection 0 1 2
poetry run bouncemarket architecture-study --output studies/cascade-weights weights render \
  --destination build/cascade-weights-rerender --frame-ms 160
```

Indices are zero-based: the example queries the weight from input neuron 1 to hidden neuron 2 in affine layer 0.
Drop zero selects the untouched winner. Omit `--drop` to query the final state. Root `--debug` adds fitting diagnostics on stderr;
the normal command emits INFO progress there and JSON results on stdout.

Training cross-entropy describes the growing fitting cohort, whose membership changes each frame. It is not held-out accuracy.
These 100 drops already informed selection of the winning architecture, so this retrospective replay provides no new independent
generalization or betting-return evidence. It preserves the original comparison and packaged default. Interrupted training may
leave the exclusive output directory and starting-model copy; complete numerical history is published only after every fit finishes.

## Local receptive-field comparison

The separate `board-resolution` study compares the refitted current cascade with the position-only
`2 -> 267 local Gaussian fields -> 32 tanh units -> 1 logit` candidate. Its first layer learns 267 centers in normalized x/y
coordinates and one positive radius per center. Fields overlap; subsequent connections are dense. The model contains 9410
learned scalars: 534 center coordinates, 267 log radii, 8544 field-to-hidden weights, 32 hidden biases, 32 output weights and one
output bias.

Initialization uses only fitting coordinates: deterministic farthest-point coverage selects distinct centers, and local neighbor
distances set overlapping initial radii. Optimization then learns centers, radii and dense weights together with binary cross-entropy.
The normalized Gaussian radius is constrained to 0.005-2.0 during evaluation. The affine layers use tanh, Adam 0.02 and the same
predeclared epoch budget as the refitted cascade. A 267-field fit requires at least 267 distinct fitting coordinates.

From a clean committed checkout with an MPS-enabled PyTorch environment and a retained collector archive:

```bash
poetry run bouncemarket --device mps --dataset-byte-budget 2147483648 architecture-study \
  --output build/local-receptive-fields run --family board-resolution \
  --dataset datasets/upstream-10000 --seeds 7 --epochs 200
```

The split precedes feature extraction. A SHA-256 ordering with seed 7 reserves one quarter of complete unique drops for outer test;
seed 19 reserves one quarter of the remaining development drops for validation. At 10000 drops this produces 5625 fitting,
1875 validation and 2500 test drops. Every method uses identical partitions. A design file records the full plan before fitting;
all portable models and their digest list freeze before any outer-test forecast. GPU requests refuse unavailable hardware or enabled
Metal CPU fallback. Artifact metadata records actual fitting device and float32 precision; portable inference remains available on CPU.

Query separate partitions and inspect exact parameters without fitting or acquisition:

```bash
poetry run bouncemarket architecture-study --output build/local-receptive-fields results --partition test --depth 0.9
poetry run bouncemarket architecture-study --output build/local-receptive-fields parameters \
  --method local-receptive-fields --seed 7 --tensor hidden_weight --limit 20
```

Portable artifacts explicitly tag `network.input_basis=local-rbf`. In that basis the legacy state slots `hidden_weight` and
`hidden_bias` hold normalized centers and log radii. `additional_weights.0` and `additional_biases.0` hold the 267-to-32 affine
layer. A missing basis field retains the established affine interpretation. Fixed-model coordinate-rounding bounds include the
Gaussian stage. The old cascade weight-animation contract remains affine-only.

Plots retain every neuron, dense weight and bias, plus a separate center/radius map for the local fields. Signed connection matrices
use orange/white/blue with an exact white zero. Study data retains complete numerical weights and one forecast per drop at each
predeclared depth; dataset records stay in their original `datasets/` tarballs. Generated data remains distinct from live observations.
For one-seed comparisons, accuracy bands are pointwise exact 95% binomial intervals; Brier bands use 1000 seeded whole-drop
bootstrap replicates. These describe sampling within the generating distribution, conditional on the frozen model, without joint
coverage across depths or methods. Multi-seed bands retain the separate initialization min/max interpretation.
This experiment does not replace the packaged default or establish live betting performance.

The [retained 10000-drop native Metal run](../studies/local-receptive-fields/README.md) scored 88.08% local-field accuracy and
0.104629 Brier on 2500 outer-test drops at 90% depth, versus 88.16% and 0.104742 for the refitted cascade. Both used 200 epochs
and seed 7. This small accuracy/Brier tradeoff does not establish an advantage for the larger model.

### Research interpretation

[How does training shape the Riemannian geometry of neural network representations?](https://arxiv.org/html/2301.11375v4)
studies how learned feature maps expand local areas near classification boundaries, including shallow two-dimensional examples.
It does not prescribe 267 fields, 32 later units or a particular classifier topology. The local-field candidate is an experimental
design choice. Its usefulness is decided by held-out Brier and accuracy against the refitted cascade; geometric diagnostics could
explain a result but would not substitute for independent outcome evaluation.
