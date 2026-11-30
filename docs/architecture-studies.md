# Classifier shape studies

These two offline studies compare outcome accuracy for a decreasing-width network and a network shaped like the public pin rows.
Both preserve the position-only inputs, one-logit head, tanh activation, Adam learning rate 0.02 and fixed 200-epoch budget.
The packaged default remains unchanged.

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
  --family cascade --dataset studies/development/data/2026-11-28 --dataset captures \
  --seeds 7 19 43 --epochs 200
poetry run bouncemarket --device cpu architecture-study --output build/pin-row-accuracy run \
  --family pin-rows --dataset studies/development/data/2026-11-28 --dataset captures \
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
