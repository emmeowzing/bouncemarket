# Neural runtime and GPU execution

The [upstream physics refresh](../studies/physics-refresh/README.md#cpu-and-metal-runtime) retains new CPU/Metal timings for the current
781-parameter classifier and freshly fitted contact laws. The earlier neural microbenchmark remains available with its 129-parameter
classifier; both model identities and measurement generations are explicit in the comparison receipt.

## What the uncertainty chart measures

[The uncertainty-budget chart](../studies/nn-necessity/uncertainty-budget.png) measures a complete adaptive physics forecast:
native path integration, branch refinement, contact corrections, interval bounds and the returned probability summary.
Its 100 ms target is an explicit work allowance. A curve near that allowance can mean the solver used its budget;
it is not a measurement of one neural forward pass. The scalar control consumes similar forecast time.
The contact NN estimates a collision's restitution coefficient. Computing a left/right forecast still requires
the surrounding physical search; the separate standalone classifier outputs that probability directly.

Unresolved mass measures remaining physical possibilities without certified terminal sides. Faster neural inference alone
does not make that mass disappear or establish a calibrated probability. Late or unavailable forecasts still abstain.
The separate [local runtime measurements](../studies/neural-runtime/README.md) isolate the frozen classifier and contact laws.

## Select the neural backend

Run these commands from the existing checkout after `poetry sync`. Metal uses the normal macOS PyTorch installation.

```bash
poetry run bouncemarket --device mps evaluate --help
poetry run bouncemarket benchmark-neural --devices cpu mps --batches 1 64 4096 \
    --iterations 200 --warmup 30 \
    --necessity-report studies/nn-necessity/data/necessity-report.json \
    --trajectory studies/historical/data/2026-11-28/round-replay-FYv-qiLU.json \
    --output build/neural-backends-mac.json
```

Choose a new output filename for each retained measurement. `--device` is a root option and goes before the command.
It applies to classifier training, model loading, evaluation and live classifier prediction, plus necessity/minimal/hybrid contact fitting.
The explicit `benchmark-neural --devices` list owns benchmark placement independently of that root option.
`auto` selects CUDA, then Metal, then CPU according to availability. An explicit unavailable accelerator fails with a diagnostic.
CPU remains the reproducible default because these tiny models can cost less to execute than to dispatch to a GPU.
Metal runs reject `PYTORCH_ENABLE_MPS_FALLBACK=1`, which can otherwise move unsupported operations onto CPU.
Leave that standard PyTorch setting unset or select `0` before starting a Metal process.

| Input                           | Scope                        | Default               | Meaning                                                                 |
| ------------------------------- | ---------------------------- | --------------------- | ----------------------------------------------------------------------- |
| `--device cpu\|mps\|cuda\|auto` | Root CLI option              | Environment, then CPU | Explicit command-local backend override                                 |
| `BOUNCEMARKET_DEVICE`           | Application process snapshot | `cpu`                 | Neural execution selection when the CLI has no override                 |
| `BOUNCEMARKET_TEST_DEVICE`      | Hardware acceptance only     | CPU tests only        | Require actual `mps` or `cuda`; no GPU skip or fallback                 |
| `PYTORCH_ENABLE_MPS_FALLBACK`   | PyTorch Metal runtime        | Unset                 | `1` is rejected for MPS; unset or `0` retains physical-device execution |
| `--devices`                     | Benchmark                    | `cpu`                 | Explicit backend list, all of which must be available                   |
| `--batches`                     | Benchmark                    | `1 64 4096`           | Rows per completed call, not independent ball drops                     |
| `--threads`                     | Benchmark                    | `1`                   | Fixed CPU tensor thread count for the comparison                        |
| `--iterations`, `--warmup`      | Benchmark                    | `100`, `20`           | Timed warmed calls and prior untimed calls per cell                     |

The central package environment snapshot owns application inputs. No plaintext dotenv file is loaded.
Model initialization still uses a private seeded CPU generator, then transfers parameters once before optimization.
Classifier tensors use float32 on every backend. CPU and CUDA contact fitting retain float64;
[Metal requires float32](https://docs.pytorch.org/docs/stable/notes/mps.html#double-precision-types).
Study receipts record actual placement and precision. Fits across backends are separate numerical runs, without a promise of identical weights.

Saved classifier JSON remains portable. Its legacy `device: cpu` field identifies the existing storage contract;
`training_device` and `training_dtype` record new fits, and runtime loading chooses placement independently.
Existing model versions and the packaged default continue to load without modification.

## Preserve the physical solver contract

The native physical solver and outward-rounded interval bounds remain CPU float64 arithmetic.
The small scalar contact law used inside that solver also remains portable arithmetic.
`TensorContactCorrection` provides separate batched float32 point inference on CPU, Metal and CUDA, with scalar-law parity tests.
Its output does not certify an interval or replace the solver's enclosure implementation.

Accelerating the full physical forecast would require batching independent paths and validating contact ordering,
rounding, branch pruning and uncertainty bounds against the native solver. This implementation makes no GPU-physics speedup claim.
The live standalone classifier already returns one completed probability without running that adaptive branch search.

## Measure completed work

Every GPU timing synchronizes the device before and after each call. PyTorch kernels are asynchronous;
[a launch-only timer does not measure completed CUDA work](https://docs.pytorch.org/docs/2.15/notes/cuda.html#asynchronous-execution).
Reports distinguish resident tensors, host input/output transfers, complete causal-prefix prediction and the actual scalar contact law.
The first measured call is recorded separately from warmed median, p95 and maximum. Imports, process startup and model loading are excluded.
The frozen input hashes and package source hashes bind the report to its executed workloads.
Batch input rows are deterministic diagnostics; optional trajectory timing uses a stored causal prefix without scoring its outcome.

Verify the local Metal path, including real optimizer steps and portable save/load:

```bash
BOUNCEMARKET_TEST_DEVICE=mps poetry run python scripts/check.py --suite gpu --event workflow_dispatch
```

The CPU suite also exercises missing-device refusal, routing, clipping and benchmark bounds under a synthetic PR event.

## Train while the CPU handles play

The [live-learning command](research.md#live-learning-during-betting) separates root `--device cpu` from `--training-device mps`, `cuda`
or `auto`. One owned subprocess fits completed, settled rounds while CPU capture, inference, orders, metrics and plot requests continue.
Portable checkpoints return to CPU for fixed-cohort validation; only improving candidates are adopted at the next drop boundary.
The same hardware acceptance suite above exercises the isolated trainer with synthetic data, actual selected-device optimizer steps,
portable CPU inference and explicit worker receipts. The Nvidia stage uses that test through its existing `BOUNCEMARKET_TEST_DEVICE`.
No live game credentials or requests are used by hardware tests, and adding learner support does not dispatch a paid job.
For long runs, `--training-window 512` pins original training examples and rolls recent live rounds through the remaining slots.
`--train-every 20 --train-epochs 200` batches fitting work while CPU inference continues. Add `--reuse-player` to preserve the selected
existing account and omit `--seconds` to collect the requested complete-drop target without an overall deadline.
Each fit copies the adopted weights and starts fresh optimizer state. `OUTPUT/learning/incumbent.json` tracks the last adopted model;
reuse it with `--model` and keep its sibling round and lineage files to continue in a new output directory.

## Prepare Nvidia CI

The optional CUDA extra selects the pinned official CUDA wheel and its locked dependencies on Linux x64:

```bash
poetry sync --extras cuda
BOUNCEMARKET_TEST_DEVICE=cuda poetry run python scripts/check.py --suite gpu --event workflow_dispatch
poetry run bouncemarket benchmark-neural --devices cpu cuda --output build/neural-backends-cuda.json
```

This requires a CUDA-13-compatible Nvidia driver. The selected PyTorch release's
[CUDA architecture matrix](https://github.com/pytorch/pytorch/blob/v2.15.0/RELEASE.md)
includes Turing, the T4's architecture. The real acceptance suite must still pass on the selected runner;
the lockfile and local Metal results do not establish successful T4 execution.
The CUDA extra pins cuBLAS and NVRTC to the native versions declared by
[Nvidia's CUDA 13.2.2 toolkit](https://pypi.org/project/cuda-toolkit/13.2.2/).
Lock checks require exactly one compatible version of each library for Linux x64 CUDA and neither library for CPU or macOS Metal.
The default Linux environment and published CPU containers retain the CPU wheel. The CUDA extra does not alter those image contracts.

This physical-device contract was compared with the reviewed
[Hypothesis Helm backend](https://github.com/astrivant/hypothesis-helm/blob/35c15222fb3019cbc24506072a8be0399b0ab02c/docs/benchmarking/backends.md):
local Apple Metal and Nvidia CUDA both execute on their selected hardware, with explicit device evidence and no Metal CPU fallback.

[Manual GPU validation](../.github/workflows/gpu.yml) accepts an existing Linux x64 Nvidia runner label.
Its reusable stage expects at least 4 vCPU, 28 GiB RAM and one 16 GiB T4, with a compatible installed driver.
It checks the actual GPU, installs the locked extra, executes real GPU fitting/inference tests and retains synchronized CPU/CUDA timings.
Source selection is immutable, access is read-only and temporary evidence expires after two days.
There are no PR, push or scheduled GPU triggers. A dispatch requires `cost_approved=true`; the default leaves GPU execution disabled.

GitHub's [Linux T4 larger-runner price](https://docs.github.com/en/billing/reference/actions-runner-pricing) is $0.052/minute as checked
on 2026-11-29. A 10-minute job is about $0.52; the stage's 15-minute limit is about $0.78 before billing rounding or account-specific terms.
Larger runners require an organization on GitHub Team or Enterprise Cloud and are billable for public repositories.
An existing approved Nvidia runner can also supply the label.

For a GitHub-hosted T4, open the organization's **Settings > Actions > Runners > New GitHub-hosted runner**.
Select **Linux x64**, the partner **NVIDIA GPU-Optimized Image for AI and HPC**, and **GPU-powered: T4, 4 cores**.
Choose the existing approved runner group, use **maximum concurrency 1**, and leave static IP addresses disabled.
The runner group must permit the repository and public repositories when applicable.
An idle hosted runner has no compute charge. The workflow records the actual driver and requires successful CUDA execution;
creating the runner does not establish driver compatibility or a passing GPU check.

GitHub [requires the workflow on the default branch](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)
before manual dispatch is available. This new workflow must first complete review onto that branch.
After that registration and approval of a runner and its charges, authenticate `gh` and dispatch the selected source branch from this checkout:

```bash
gh workflow run gpu.yml --repo lavenvale/bouncemarket --ref master \
    --field runner_label=YOUR_APPROVED_GPU_RUNNER --field cost_approved=true
```

Replace the clearly marked runner label with the existing approved label. Dispatch is a separate paid action;
preparing these files does not run it or establish CUDA acceptance.
