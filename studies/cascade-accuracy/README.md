# Compare decreasing classifier widths

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

Does a 32-16-8-2 classifier change accuracy on the same held-out drops?

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Experiment](#experiment)
- [Evidence and reproduction](#evidence-and-reproduction)

<!-- mdformat-toc end -->

## Experiment

This exploratory experiment fits a position-only `2-32-16-8-2-1` tanh classifier and three controls on the same 16 retained
training and five fixed validation drops. Seeds 7, 19 and 43 change initialization while preserving partition order.
All twelve fits use Adam 0.02 and 200 epochs. Source: `bd27b81063a424368d737e353c0a8e451efb3fd0`.

The [accuracy and Brier curves](architecture-accuracy.png) score one first-crossing forecast per independent drop at each depth.
Lines are seed means; bands are seed minima/maxima. The 90%-depth cutoff illustrates the retained results:

| Hidden widths                 | Parameters | Mean accuracy | Seed accuracy range | Mean Brier |
| ----------------------------- | ---------: | ------------: | ------------------: | ---------: |
| `32` baseline                 |        129 |         73.3% |              60-80% |    0.13504 |
| `32,16,8,2` requested cascade |        781 |         86.7% |             60-100% |    0.10843 |
| `32,32,32,32` equal depth     |       3297 |         66.7% |              60-80% |    0.30241 |
| `195` equal parameters        |        781 |         80.0% |              80-80% |    0.10089 |

The cascade improves the mean accuracy at this cutoff, with substantial initialization spread. Its exact-capacity shallow control
has lower mean Brier. The same five drops are reused across all seeds; seed variability is separate from population uncertainty.
This comparison changes no packaged default and establishes no fresh live win rate or betting return.

The separate [100-drop fresh confirmation](../cascade-confirmation/README.md) subsequently measured 88% cascade accuracy versus
86% for the exact earlier packaged baseline. Its paired Brier-gain interval crossed zero and failed the original statistical gate.
The cascade was subsequently selected as the default under the explicit observed-accuracy policy, retaining that uncertainty.

## Evidence and reproduction

[Raw report and per-drop forecasts](data/architecture-report.json), [models and copied inputs](data/),
and [plot receipt](data/architecture-plot-receipt.json) retain the complete measurements.
The [study guide](../../docs/architecture-studies.md) provides one-shot run, result-query and saved-data rendering commands.

[Pin-row comparison](../pin-row-accuracy/README.md) | [All studies](../README.md)
