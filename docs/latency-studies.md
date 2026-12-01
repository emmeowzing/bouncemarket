# Receive-to-decision latency

The [upstream physics refresh](../studies/physics-refresh/README.md#cpu-and-metal-runtime) reruns the same 1,000-frame workload and frozen
default in a separate process. Its [raw timings and report](../studies/physics-refresh/pipeline-latency/data/) retain first decisions,
steady percentiles and the original model digest alongside the earlier generation.

`latency-study` records one monotonic timeline for each processed public frame, then draws two views of the same records:
a labeled CPU/GPU/transfer timeline and the absolute end-to-end latency/bucket distributions. Weights load once onto each requested
device and complete their transfer before the first frame's receipt timer starts. The first inference remains in the raw data;
the report also gives steady-state percentiles after the first 20 decisions.

## Measure preloaded inference

From a clean committed repository with `poetry sync` complete and the requested local GPU available:

```bash
poetry run bouncemarket --dataset-byte-budget 2147483648 latency-study --output build/pipeline-latency run \
  --dataset datasets/upstream-10000 --test-study studies/stochastic-replay --devices cpu mps --frames 1000
```

`--model PATH` selects an existing portable classifier. For four-input processing, select the velocity model from `replay-study`;
the packaged default uses position only. A saved individual path can instead be selected with `--trajectory PATH`.
`--test-study PATH` verifies the complete original dataset fingerprint and selects that study's held-out drops in their exact order.
Omit it to use the selected dataset's stable complete-drop order.
The same ordered frames and fixed weights run on each backend, with explicit CPU/device probability parity checks. There is no fitting,
game connection or order transport. No GPU is silently substituted for an unavailable request. CUDA is supported when explicitly
available; local Metal evidence does not establish measured CUDA latency.

Model read/parse/allocation/transfer/synchronization time is reported separately as `preload_ms_excluded_from_frame_latency`.
Resident weights eliminate repeated weight transfer. Per frame, only the declared feature row goes to the device and one probability
returns. A small network can still spend substantial time in launch, transfer, synchronization and CPU preparation; these are measured
separately from the weight preload.

## Timing boundaries

```mermaid
flowchart LR
    R["First local public-event bytes"] --> B["Buffer and dispatch wait"]
    B --> D["Decode and validate"]
    D --> T["Track round and causal snapshot"]
    T --> F["Observed x, y and optional vx, vy"]
    F --> H["Host feature tensor"]
    H --> I["CPU to GPU input transfer"]
    I --> G["Resident network forward and sigmoid"]
    G --> O["GPU to CPU probability transfer"]
    O --> P["Probability, edge, price and funds filters"]
    P --> E["Commit numerical evidence and finish frame"]
```

The CPU route performs inference directly on its host tensor. The GPU route drains prior work, measures completed input transfer,
forward execution and output transfer, then extracts the scalar. Each GPU phase synchronizes explicitly in profiling mode. This
separates completed phases but introduces profiling overhead and serializes work that could overlap in ordinary execution.
Do not interpret these timings as untouched production throughput or as GPU utilization.

Host wall time determines absolute receipt-to-completion latency. Nested spans identify responsibility; exclusive bucket accounting
uses the deepest active stage so child work is counted once. Uninstrumented gaps remain visible as trace/unattributed overhead.
CPU spans include scheduler and interpreter wall time. GPU/transfer wall spans include host submission and completion overhead.
Separate [Metal event](https://docs.pytorch.org/docs/2.15/generated/torch.mps.event.Event.html) or
[accelerator event](https://docs.pytorch.org/docs/2.15/generated/torch.Event.html) intervals are retained in milliseconds. They describe
stream intervals and are not added to host wall totals or called kernel utilization. On Apple unified memory, transfer spans measure
the actual tensor placement/completion operations, not an assumed PCIe bandwidth.

Stored replay starts its local clock when an already prepared SSE record is admitted. It runs the actual public decoder, round
tracker, snapshot builder, causal feature extractor, fixed classifier and pure purchase filters. Quotes are explicitly synthetic
0.5/0.5, with no order call. It excludes original server computation, remote transport and training-worker execution. No network delay
is reconstructed from stored positions. Parent models and actual fitting-device metadata remain in their own study reports.

## Trace an explicitly requested live session

The existing `auto-bet` command accepts `--latency-trace --latency-max-frames 10000`. These flags enable instrumentation only;
normal player-action and budget authorization still apply. Do not start or restart a buyer to test profiling. A separately authorized
dry-run can record the actual feed with `--reuse-player` and the established secret-manager inputs. The trace file is
`frame-latency.jsonl` beneath that session's private output directory.

The live receipt boundary is the first HTTP chunk containing a public event. Partial-event buffering and dispatch wait remain in the
timeline. The decoder retains the active frame through the synchronous tracker and decision callbacks. Explicit order transport, when
authorized by that session, has its own waiting span. Other-process training and background plots have separate owners and do not
become invented frame work. A closed generator can leave its last record incomplete; those records remain retained and are excluded
from completed-decision plots. The recording cap stops trace retention while ordinary processing continues.

Timing files contain local sequence/frame numbers, numerical causal features, stage labels and durations. They omit player/round
identifiers, names, raw public/private payloads, credentials and account balances. Existing session data remains private. Writing a trace
does not publish it. The timing record's own JSON serialization and flush occur after its end boundary and are explicitly excluded.

## Saved views and queries

```bash
poetry run bouncemarket latency-study results --trace build/pipeline-latency/data/frame-latency.jsonl
poetry run bouncemarket latency-study frames --trace build/pipeline-latency/data/frame-latency.jsonl --device mps --limit 3
poetry run bouncemarket latency-study render --trace build/pipeline-latency/data/frame-latency.jsonl \
  --destination build/pipeline-latency-redraw
```

The timeline selects actual median and p95 frames for each backend. Every stage is labeled with its own elapsed milliseconds, the
left boundary is local receipt at zero, and a terminal marker gives absolute end-to-end latency. Nested parent spans remain visible.
The second figure shows an empirical distribution for total and each exclusive bucket, alongside a stacked per-frame spread in
absolute milliseconds. Bucket means add to mean total latency; percentiles of separate buckets generally do not add to total p95.

The raw JSONL, model bytes, input motion hashes, runtime information and source digests remain under `data/`. A rendering receipt binds
both figures to the same exact trace digest and cached reviewed palette. Redrawing performs no inference, fitting or network work.

The [executed neural operations](gpu-kernels.md) define each affine, activation, logit and sigmoid computation in code, explain its
resident tensor shapes and distinguish PyTorch backend kernels from project-owned operations.
