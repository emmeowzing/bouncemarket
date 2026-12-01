# Compare a pin-row-shaped classifier

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

Does scaling hidden widths with the public pin rows change held-out accuracy?

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Experiment](#experiment)
- [Evidence and reproduction](#evidence-and-reproduction)

<!-- mdformat-toc end -->

## Experiment

The public board has twelve rows with two through thirteen pins. Scaling each count by sixteen gives hidden widths
`32,48,64,80,96,112,128,144,160,176,192,208`, between the same two position inputs and one-logit output.
This dense tanh network contains 187569 learned weights and biases.

All twelve fits share the same 16 retained training drops, five fixed validation drops, seeds 7, 19 and 43, Adam 0.02 and
200 epochs. Source: `bd27b81063a424368d737e353c0a8e451efb3fd0`. The nearest constant-width parameter control has twelve layers
of 130 neurons, exceeding the requested shape by 282 fitted scalars.

The [accuracy and Brier curves](architecture-accuracy.png) retain one first-crossing forecast per independent drop and depth.
Lines show seed means, with min/max initialization bands. At the 90%-depth cutoff:

| Hidden widths             | Parameters | Mean accuracy | Seed accuracy range | Mean Brier |
| ------------------------- | ---------: | ------------: | ------------------: | ---------: |
| `32` baseline             |        129 |         73.3% |              60-80% |    0.13504 |
| Widening twelve-row shape |     187569 |         80.0% |              80-80% |    0.21595 |
| Twelve layers of `32`     |      11745 |         80.0% |              80-80% |    0.21632 |
| Twelve layers of `130`    |     187851 |         80.0% |              80-80% |    0.21919 |

The pin-row shape reaches higher accuracy than the baseline mean at this cutoff, with worse probability error. Both deep controls
also reach 80%, so these observations establish no accuracy advantage from the widening shape itself. Five reused drops provide
coarse exploratory evidence. The packaged default remains unchanged; fresh confirmation and betting returns remain unmeasured.

## Evidence and reproduction

[Raw report and per-drop forecasts](data/architecture-report.json), [all models and copied inputs](data/),
and [plot receipt](data/architecture-plot-receipt.json) retain the complete measurements.
Use [the study guide](../../docs/architecture-studies.md) for reproducible run, query and saved-data rendering commands.

[Cascade comparison](../cascade-accuracy/README.md) | [All studies](../README.md)
