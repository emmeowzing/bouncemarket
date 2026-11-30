# Current-default receive-to-decision latency

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

Both plots use the same 1988 completed decision-frame records and the exact promoted seed-19 position model. Weights preload once
per backend before the first receipt timer. CPU was faster in this instrumented local run, and Metal retained a substantial first-call cost.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Measured latency](#measured-latency)
- [Where the time went](#where-the-time-went)
- [Model, process and reproduction](#model-process-and-reproduction)

<!-- mdformat-toc end -->

From a locked checkout with `poetry sync` complete, query the saved evidence without a model call or game connection:

```bash
poetry run bouncemarket latency-study results --trace studies/pipeline-latency/data/frame-latency.jsonl
```

## Measured latency

| Backend   | Completed preload, excluded from frames | First decision after preload | Steady median | Steady p95 | All-frame maximum |
| --------- | --------------------------------------: | ---------------------------: | ------------: | ---------: | ----------------: |
| CPU       |                               53.449 ms |                    10.383 ms |      1.752 ms |   3.085 ms |         34.455 ms |
| Metal GPU |                               43.479 ms |                   660.899 ms |      3.091 ms |   5.803 ms |        660.899 ms |

Each backend processed the same 1000 ordered frames from the same three original held-out drops used by the
[earlier four-input control](../pipeline-latency-velocity/README.md). Their motion hashes match exactly.
The existing three-observation callback gate excludes two early frames per drop, leaving 994 decisions per backend even though
the model itself consumes only current x/y. Steady summaries exclude the first 20 decisions, leaving 974 per backend.
All 1988 completed decisions, including the first calls, remain in both plots. There are no incomplete records.

Resident weights eliminate repeated model loading and weight placement. They do not eliminate input/output placement, host dispatch,
synchronization or first-use execution work. The large first measured Metal decision remains separate from its completed 43.479 ms
preload. The trace establishes the elapsed phases; it does not identify an exact shader-compilation cause.

## Where the time went

Mean exclusive wall contribution across all 994 completed decisions per backend, including each first call:

| Bucket                                | CPU route | Metal route |
| ------------------------------------- | --------: | ----------: |
| CPU processing                        |  1.979 ms |    2.346 ms |
| GPU forward completion                |  0.000 ms |    1.095 ms |
| Input/output placement completion     |  0.000 ms |    0.966 ms |
| Receive buffering and prior-work wait |  0.009 ms |    0.027 ms |
| Trace and unattributed overhead       |  0.023 ms |    0.029 ms |
| End-to-end mean                       |  2.010 ms |    4.463 ms |

Exclusive buckets sum to each frame's total and therefore to the mean total. Separate bucket percentiles generally do not add to
the total p95. Parent timeline bars include their children; exclusive accounting counts the deepest active responsibility once.

The [frame timeline](frame-timeline.png) shows actual frames near each backend's median and p95, with labeled stage durations and
zero at local receipt. It includes decoding/validation, round tracking, causal snapshots, normalized x/y, tensor preparation,
input placement, forward/sigmoid, output placement, scalar extraction, pure purchase filters and numerical evidence completion.
The terminal marker gives absolute end-to-end latency.

The [latency distribution](latency-distribution.png) presents the total and bucket distributions alongside stacked per-frame spread
in absolute milliseconds. Both views bind to the exact same raw trace. GPU phase synchronization adds measurement overhead and
serializes possible overlap; these results are not untouched production throughput or GPU utilization.

![Current-default absolute latency and exclusive-bucket distributions from the same completed CPU and Metal frames](https://raw.githubusercontent.com/lavenvale/bouncemarket/add0ed12ceeaaaaabac67959c800342789f301be/studies/pipeline-latency/latency-distribution.png)

![Labeled receive-to-decision CPU, GPU, placement and waiting stages for actual median and p95 frames](https://raw.githubusercontent.com/lavenvale/bouncemarket/add0ed12ceeaaaaabac67959c800342789f301be/studies/pipeline-latency/frame-timeline.png)

## Model, process and reproduction

The [retained model](data/model.json) is the packaged default with SHA-256
`19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`: position inputs, hidden tanh widths 32,16,8,2, one probability
head and 781 learned scalars. See [its exact weights and scores](../default-model/README.md) and
[executed tensor-operation definitions](../../docs/gpu-kernels.md). CPU/Metal probability parity passed with relative tolerance
`1e-5` and absolute tolerance `2e-6`.

Measurement source is `111421b2d697f2363b147367aade2142d1a96c3f`, on an Apple M2 with eight CPU cores and 24 GiB shared RAM,
Python 3.14.10, PyTorch 2.15.0 and one PyTorch CPU thread. This was a new dedicated process after earlier fitting and tests completed.
CPU ran before Metal. The earlier velocity-model measurement followed nine fits in its process; the different process warm state
prevents attributing cross-study timing differences solely to input width or weights. This is one observed run, not a randomized
multi-run hardware comparison.

Stored SSE projections run through the actual public decoder, tracker, feature/model path and pure policy filters. Their buffer is
120 frames and quotes are explicitly synthetic 0.5/0.5. There is no game connection, order call, fitting or measurement of a separate
training worker. Original server and remote network latency are excluded. GPU events describe stream intervals separately from host
wall spans. On unified memory, placement spans measure the actual tensor operations; no PCIe bandwidth or utilization is inferred.
The timing record's own serialization and flush are excluded. See [the complete timing protocol](../../docs/latency-studies.md).

From a clean committed checkout with the retained archive and working Metal backend, reproduce with a new output directory:

```bash
poetry run bouncemarket --dataset-byte-budget 2147483648 latency-study --output build/current-default-latency run \
  --dataset datasets/upstream-10000 --test-study studies/stochastic-replay --devices cpu mps --frames 1000 --threads 1
```

The [raw trace](data/frame-latency.jsonl), [measurement report](data/latency-report.json) and
[plot receipt](data/latency-plot-receipt.json) preserve exact model, source, input, palette and artifact hashes.
All six supervised output digests verified before retention; both figures passed automated canvas-bounds checks.
Redraw without inference or fitting:

```bash
poetry run bouncemarket latency-study render --trace studies/pipeline-latency/data/frame-latency.jsonl \
  --destination build/current-default-latency-redraw
```
