# Earlier velocity-model latency with resident weights

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

Both views use the same 1988 completed decision-frame records: a labeled start-to-end stage timeline and absolute latency/bucket
distributions. Model weights preload once on each backend before the first local receipt timer. CPU was faster in this instrumented run.
This is the retained seed-seven four-input control. [Current default timings](../pipeline-latency/README.md) use the promoted two-input model.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Measured latency](#measured-latency)
- [Where the time went](#where-the-time-went)
- [Scope and reproduction](#scope-and-reproduction)

<!-- mdformat-toc end -->

From a locked checkout with `poetry sync` complete, read the saved results without a model call or game connection:

```bash
poetry run bouncemarket latency-study results --trace studies/pipeline-latency/data/frame-latency.jsonl
```

## Measured latency

| Backend   | Completed preload, excluded from frames | First decision after preload | Steady median | Steady p95 | All-frame maximum |
| --------- | --------------------------------------: | ---------------------------: | ------------: | ---------: | ----------------: |
| CPU       |                               15.741 ms |                     1.617 ms |      1.731 ms |   2.324 ms |         12.420 ms |
| Metal GPU |                               23.227 ms |                     2.377 ms |      2.566 ms |   5.884 ms |         13.683 ms |

Each backend received the same 1000 ordered frames from three original test drops. The first two frames of each drop lacked the
three observations needed by the velocity input, leaving 994 completed decisions per backend. Steady summaries exclude the first
20 decisions, leaving 974; all 1988 completed decisions remain in both plots. There are no incomplete records.

Preloading removes repeated model read, parse, allocation and weight transfer from each frame. The four causal input values and one
output probability still cross the tensor boundary. For this 845-parameter network, Metal's measured launch/completion and transfer
wall costs outweighed its small forward computation. The GPU did not improve measured steady end-to-end latency here.

## Where the time went

Mean exclusive wall contribution across the same 994 decisions on each backend:

| Bucket                                | CPU route | Metal route |
| ------------------------------------- | --------: | ----------: |
| CPU processing                        |  1.648 ms |    1.790 ms |
| GPU forward completion                |  0.000 ms |    0.426 ms |
| Input and output transfer completion  |  0.000 ms |    0.655 ms |
| Receive buffering and prior-work wait |  0.007 ms |    0.010 ms |
| Trace and unattributed overhead       |  0.017 ms |    0.018 ms |
| End-to-end mean                       |  1.672 ms |    2.899 ms |

Exclusive buckets sum to each frame's total and therefore to the mean total. Their individual p95 values generally do not sum to
end-to-end p95. Parent timeline bars include their children; exclusive accounting counts the deepest active responsibility once.

The [frame timeline](frame-timeline.png) shows actual frames near each backend's median and p95, with every processing stage labeled
and the left boundary at zero local receipt time. It includes public decoding/validation, round tracking, causal snapshot creation,
x/y/observed-vx/vy features, host tensor preparation, GPU input transfer, forward/sigmoid, output transfer, scalar extraction,
purchase filters and numerical evidence completion. The right marker gives the absolute end-to-end duration.

The [latency spread](latency-distribution.png) shows empirical absolute-latency distributions for total and each bucket, plus the
stacked per-frame spread in milliseconds. Both views are bound to the same exact raw timing digest.

## Scope and reproduction

The run used an Apple M2 host with eight CPU cores and 24 GiB shared RAM, Python 3.14.10, PyTorch 2.15.0 and one PyTorch CPU thread.
All nine preceding [input-study fits](../stochastic-replay/README.md) and native CPU replay workers completed before frame timing.
The first measured inference follows resident preload in that already used GPU process; it is not process-cold initialization.
CPU ran before Metal. The figures describe this observed workload, rather than a randomized multi-run hardware benchmark.

The exact frozen model is [retained here](data/model.json), with SHA-256
`2a6ad085273a133f7604aa0a2d734a7889854ea70eb46db63443ca44e93d637d`. It has observed normalized x/y/vx/vy inputs,
hidden tanh widths 32,16,8,2 and one probability head. It is the velocity model's seed-seven artifact from the same study.

Stored SSE records traverse the actual public decoder, tracker, feature extractor and pure policy filters. Their trailing position
buffer is 120 frames and their quotes are explicitly synthetic 0.5/0.5. There is no live network, order call, default promotion or
measurement of a separate training worker. Original server and remote network latency cannot be inferred from this replay.

GPU profiling synchronizes individual phases to measure completed work. That introduces overhead and serializes possible overlap,
so these values do not establish untouched production throughput. CPU spans are wall time, and separate GPU event intervals describe
stream timing rather than utilization. On unified memory, transfer spans measure the actual tensor-placement/completion operations.
The timing record's own JSON serialization and flush are excluded. See [the timing protocol](../../docs/latency-studies.md).

The [raw records](data/frame-latency.jsonl), [measurement report](data/latency-report.json) and
[plot receipt](data/latency-plot-receipt.json) retain source, model, input, palette and artifact hashes. Measurement source is
`e0a7ea8fa567367201fdcec85708464ee618d156`. A saved-only redraw corrected the first-call label without changing any timing records;
both figures passed canvas-bounds checks.

```bash
poetry run bouncemarket latency-study render --trace studies/pipeline-latency/data/frame-latency.jsonl \
  --destination build/pipeline-latency-redraw
```
