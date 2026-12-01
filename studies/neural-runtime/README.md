# Measure neural inference on CPU and GPU

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

[Study guide](../README.md) / 4. Evaluate forecasts before decisions

How long does completed neural inference take separately from physical branch search?

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Result](#result)
- [Retained evidence](#retained-evidence)
- [Reproduce and extend](#reproduce-and-extend)

<!-- mdformat-toc end -->

## Result

Both the standalone classifier and the learned contact law execute well within a 60 Hz frame's 16.67 ms allowance on this Mac.
CPU is faster for these small individual calls. The earlier [uncertainty chart](../nn-necessity/uncertainty-budget.png)
times a whole adaptive physical forecast, including interval bounds and branch search.
Its contact NN predicts a restitution coefficient; that is a different workload from directly predicting an outcome.

| Frozen workload        | Backend | Timed scope                                         | Parameters | Median (ms) | p95 (ms) |
| ---------------------- | ------- | --------------------------------------------------- | ---------: | ----------: | -------: |
| Standalone classifier  | CPU     | Causal features, inference and returned probability |        129 |      0.0179 |   0.0456 |
| Standalone classifier  | Metal   | Causal features, inference and returned probability |        129 |      0.4010 |   0.4545 |
| Contact NN             | CPU     | Native scalar law used by the physical solver       |         34 |      0.0023 |   0.0031 |
| Contact NN             | CPU     | One-row tensor call including host input/output     |         34 |      0.0439 |   0.0705 |
| Contact NN             | Metal   | One-row tensor call including host input/output     |         34 |      0.6464 |   0.9642 |
| Scalar contact control | CPU     | Native scalar law used by the physical solver       |          1 |      0.0006 |   0.0008 |

The contact NN has two separately fitted material networks, each with 17 parameters. Native scalar inference chooses the active material;
the tensor implementation computes both routes and selects each row's result. Compare CPU and Metal tensor rows for equal routing work.
Per-call GPU launch, synchronization and result-transfer overhead matters more than the arithmetic of these tiny networks.
Resident and host-transfer timings for batches of 1, 64 and 4096 are retained in the complete report.
The [timing plot](neural-runtime-summary.png) shows every measured cell with its median and 95th percentile.

## Retained evidence

[The complete CPU/Metal report](data/mac-metal.json) records 200 timed warmed calls per cell after 30 warmup calls,
with separate first-measured, median, p95 and maximum values. CPU tensor work uses one thread.
It includes the actual UTC measurement time, Python/PyTorch versions, frozen input hashes, executed source hashes and CPU output differences.
The observation started at `2026-11-29T04:09:11.144165+00:00`, corresponding to the evening of November 28 in New York.

The default classifier and chart's actual frozen scalar/contact weights were loaded without fitting.
Batch input rows are deterministic numerical diagnostics, and the optional causal-prefix measurement uses one stored historical path.
No physical branches were recomputed and no outcome was used to optimize a model.
All requested Metal outputs agreed with the same frozen CPU weights within the benchmark's declared float32 tolerance.

These are local warm-process measurements, not a hard scheduling guarantee. Imports, model loading, physical branch search,
market transport and server admission are outside the measured NN calls. The report includes observed maximums;
p95 does not bound every future call. Faster inference does not remove unresolved physical uncertainty.

## Reproduce and extend

Use the [neural runtime guide](../../docs/neural-runtime.md) for the complete command, device/precision contracts and hardware acceptance tests.
Select a new report destination to preserve previous observations.
The manual Nvidia workflow and locked CUDA extra are prepared, but T4 execution and T4 latency remain unverified until
the workflow reaches the default branch, an approved compatible GPU runner is selected and its cost-approved dispatch succeeds.
