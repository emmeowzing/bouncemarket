# Recheck results against upstream physics

This refresh reruns retained-data neural, contact and runtime comparisons after the simulator was reduced to upstream gravity, shared restitution and seeded pin nudges. Every experiment ran from [source 4a6ec25](https://github.com/lavenvale/bouncemarket/commit/4a6ec2572ff8733d84624521608bb310df9a2760). Earlier study generations and the packaged position checkpoint remain preserved.

All motion, labels and whole-drop assignments are reused. These are exploratory comparisons on previously examined evidence. The refreshed results retain the packaged default, which scored 88.24% accuracy and Brier 0.104485 at 90% depth on its reused synthetic test.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Matched architecture and input results](#matched-architecture-and-input-results)
- [Real-data feature comparison](#real-data-feature-comparison)
- [Contact laws and timed search](#contact-laws-and-timed-search)
- [Deterministic endpoint control](#deterministic-endpoint-control)
- [CPU and Metal runtime](#cpu-and-metal-runtime)
- [Reports and plots](#reports-and-plots)
- [Reproduce and inspect](#reproduce-and-inspect)

<!-- mdformat-toc end -->

From the existing checkout with its locked Poetry environment, inspect the retained position-model test summaries without fitting:

```bash
poetry run bouncemarket replay-study \
  --output studies/physics-refresh/stochastic-replay results \
  --section partition_scores --offset 15 --limit 5
```

## Matched architecture and input results

The 24 cascade/pin-row fits and two Gaussian-field/cascade fits reproduce every original validation and test forecast exactly. Native report readers confirm the same architecture declarations, split membership, seeds, epochs and canonical input fingerprints.

| Architecture at 90% depth              | Cohort                              | Accuracy |    Brier | Change |
| -------------------------------------- | ----------------------------------- | -------: | -------: | ------ |
| Small real-data cascade                | 5 validation drops, mean of 3 seeds |   86.67% | 0.108433 | None   |
| Small real-data pin-row-shaped network | 5 validation drops, mean of 3 seeds |   80.00% | 0.215953 | None   |
| Cascade on upstream corpus, seed 7     | 2,500 test drops                    |   88.16% | 0.104742 | None   |
| Local Gaussian fields, seed 7          | Same 2,500 test drops               |   88.08% | 0.104629 | None   |

The small real validation cohort limits generalization. The 2,500-drop corpus is synthetic and previously examined. [All 108 before/after depth comparisons](data/architecture-comparison.json) retain the independent-drop counts separately from initialization seeds.

The nine-model stochastic rerun also reproduces every validation/test forecast and all uncertainty summaries. At 90% depth on the same 2,500 synthetic test drops, means across three seeds are:

| Input contract          | Accuracy |    Brier |
| ----------------------- | -------: | -------: |
| Position                |   88.21% | 0.104687 |
| Observed velocity       |   87.89% | 0.106039 |
| Causal temporal network |   86.52% | 0.109339 |

The unchanged mechanical cache scope permits reuse of the exact source-bound future replay evidence. The nine fitting runs and subsequent forecast generation were executed again. The [comparison receipt](data/stochastic-comparison.json) distinguishes the cached mechanics from those fresh fits.

![Matched decreasing-width architecture controls](https://raw.githubusercontent.com/lavenvale/bouncemarket/c8033f96df58d2c438aef869f492e231f51ed895/studies/physics-refresh/cascade-accuracy/architecture-accuracy.png)

**Figure 1. Decreasing-width controls.** Five original real validation drops are shared across three fixed initialization seeds.

![Cascade and local Gaussian fields on the same synthetic test drops](https://raw.githubusercontent.com/lavenvale/bouncemarket/c8033f96df58d2c438aef869f492e231f51ed895/studies/physics-refresh/local-receptive-fields/architecture-test.png)

**Figure 2. Local receptive fields.** Both frozen seed-7 models use the same 2,500-drop synthetic outer test partition.

![Matched position, velocity and causal temporal input scores](https://raw.githubusercontent.com/lavenvale/bouncemarket/c8033f96df58d2c438aef869f492e231f51ed895/studies/physics-refresh/stochastic-replay/figures/observed-input-ablation.png)

**Figure 3. Observed-input ablation.** Shared whole-drop partitions keep repeated initialization seeds separate from independent sample counts.

## Real-data feature comparison

Five feature models were refitted on the original 16 training drops, with five fixed validation drops and the same ten later evaluation drops. These models use the current decreasing-width cascade. The earlier feature study used one 32-unit hidden layer, so this comparison includes an architecture change.

| Refitted inputs              | Parameters | Validation prefix accuracy | Test prefix accuracy | Test Brier |
| ---------------------------- | ---------: | -------------------------: | -------------------: | ---------: |
| Position                     |        781 |                        68% |                  60% |   0.189570 |
| Velocity, 3-frame window     |        845 |                        76% |                  60% |   0.343548 |
| Velocity, 9-frame window     |        845 |                        64% |                  66% |   0.287236 |
| Acceleration, 3-frame window |        909 |                        56% |                  54% |   0.358226 |
| Acceleration, 9-frame window |        909 |                        76% |                  48% |   0.373345 |

Each drop supplies five declared elapsed-prefix forecasts. Those prefixes are correlated; the independent test count remains ten. The [before/after feature receipt](data/feature-comparison.json) preserves both evaluation cohorts, all original scores and the changed architecture.

The five child model views retain confidence traces, coordinate-rounding sensitivity, calibration references and depth curves. Their unseen groups contain the five validation and ten later drops; training curves remain resubstitution evidence.

![Refitted feature contracts on the original later evaluation drops](https://raw.githubusercontent.com/lavenvale/bouncemarket/c8033f96df58d2c438aef869f492e231f51ed895/studies/physics-refresh/features/feature-comparison.png)

**Figure 4. Real-data feature inputs.** Ten retained evaluation drops each supply five correlated elapsed-prefix forecasts.

## Contact laws and timed search

The necessity rerun retains the same frozen contact laws and original 45/15/20 whole-drop assignments. At the primary three-second cutoff, only one matched forecast is available across the three methods, below the predeclared 20-drop requirement. Neural necessity remains unestablished.

The minimal standalone classifiers retain every classification accuracy and eligible-drop count. The largest absolute Brier change across their 16 score rows is 3.27e-8. The five-parameter position classifier remains at 41.18% accuracy and Brier 0.305247 across 17 eligible three-second test cutoffs. Its separate five-parameter contact model retains normal-speed MSE 4397.26 across 20 drops. Local contact error and landing classification are separate targets.

The hybrid study again selected the depth-7, seed-43 contact model with calibration shrinkage one. At three seconds, its Brier remains 0.529412 across 17 eligible drops; supported on-time forecasts changed from ten to eleven. The current direct reference has Brier 0.231320 on those same cutoffs. The earlier hybrid/refinement reports used their then-current 129-parameter position checkpoint. This refresh uses the packaged 781-parameter checkpoint, including its different frozen weights and training evidence.

The refinement replay preserves all 90 original drops, the 20/10/60 selection/calibration/confirmation split, and every observed-open cutoff. Selection now chose published physics with recent-anchor recovery. On 58 eligible confirmation drops, its Brier gain against the current default is -0.010703, with paired 95% interval [-0.042818, 0.022753]. It fails the Brier, accuracy, availability and latency checks.

At the boundary study's primary one-second cutoff and 100-ms update allowance, boundary-focused mass forecasts gain 0.009115 Brier over uniform mass, with paired 95% interval [-0.027962, 0.050434] across 20 reused drops. A positive improvement remains unestablished.

[Complete contact, minimal, hybrid, refinement and boundary comparisons](data/contact-comparison.json) retain all metric rows and original conclusions. Timed support depends on finite work allowances and local scheduling. These before/after generations do not isolate a causal speed effect from the physics change.

![Contact refinement comparison and qualification on retained records](https://raw.githubusercontent.com/lavenvale/bouncemarket/c8033f96df58d2c438aef869f492e231f51ed895/studies/physics-refresh/hybrid-contact/refinement/refinement-confirmation.png)

**Figure 5. Reused contact confirmation.** The frozen recovery candidate fails the retained qualification checks.

## Deterministic endpoint control

All 1,000 original launch-prior runs were executed again. Per-run outcomes, endpoints, pre-close cell visits, spatial counts and uncertainty intervals reproduce the earlier values exactly. The [comparison receipt](data/endpoint-comparison.json) covers every numerical block.

This remains an explicit zero-nudge control. The stochastic study separately uses the reviewed upstream random pin-direction law.

![Deterministic endpoint likelihood and sampling uncertainty maps](https://raw.githubusercontent.com/lavenvale/bouncemarket/c8033f96df58d2c438aef869f492e231f51ed895/studies/physics-refresh/endpoint-likelihood/endpoint-summary.png)

**Figure 6. Zero-nudge endpoint control.** All 1,000 launch runs and their spatial evidence reproduce the earlier numerical results.

## CPU and Metal runtime

The synchronized neural microbenchmark retains 200 timed calls per cell after 30 warmups, with one CPU tensor thread. All 40 timing cells remain in the [complete report](neural-runtime/data/mac-metal.json).

| Current 781-parameter classifier  | CPU median / p95 (ms) | Metal median / p95 (ms) |
| --------------------------------- | --------------------: | ----------------------: |
| Resident batch of one             |   0.020041 / 0.020417 |     0.285937 / 0.679510 |
| Host round trip, batch of one     |   0.021125 / 0.023500 |     0.491271 / 0.949441 |
| Complete causal-prefix prediction |   0.029209 / 0.040586 |     0.487625 / 0.901212 |

These are completed neural calls, separate from adaptive physical search and full public-frame processing. The earlier microbenchmark used a 129-parameter classifier.

The separate-process full-frame benchmark uses the same frozen default and ordered 1,000-frame workload as the earlier report. Completed weight preload is outside the receipt timer; first decisions remain included in the raw trace.

| Backend | Steady median (ms) | Steady p95 (ms) | First decision after preload (ms) |
| ------- | -----------------: | --------------: | --------------------------------: |
| CPU     |           1.683875 |        2.666668 |                          8.367042 |
| MPS     |           2.576208 |        4.115785 |                        476.987625 |

The [runtime comparison receipt](data/runtime-comparison.json) preserves both generations. Frame replay excludes remote network transport and order execution. Phase synchronization adds profiling overhead.

Fitting, timed replay and benchmark jobs were serialized. Independent untimed feature views used separate output directories. Local timing variation and earlier implementation changes remain part of this generation comparison.

![Completed neural calls by device, transfer mode and batch size](https://raw.githubusercontent.com/lavenvale/bouncemarket/c8033f96df58d2c438aef869f492e231f51ed895/studies/physics-refresh/neural-runtime/neural-runtime-summary.png)

**Figure 7. Neural microbenchmark.** Synchronized medians and p95 durations retain all measured classifier and contact-law workloads.

![Full-frame latency distributions and exclusive processing buckets](https://raw.githubusercontent.com/lavenvale/bouncemarket/c8033f96df58d2c438aef869f492e231f51ed895/studies/physics-refresh/pipeline-latency/figures/latency-distribution.png)

**Figure 8. Full-frame processing.** The same preloaded checkpoint and ordered frames retain their first decisions and profiling overhead.

## Reports and plots

| Comparison                           | Numerical evidence                                             | Main plot                                                               |
| ------------------------------------ | -------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Decreasing-width cascade             | [Report](cascade-accuracy/data/architecture-report.json)       | [Accuracy and Brier](cascade-accuracy/architecture-accuracy.png)        |
| Pin-row architecture                 | [Report](pin-row-accuracy/data/architecture-report.json)       | [Accuracy and Brier](pin-row-accuracy/architecture-accuracy.png)        |
| Local Gaussian fields                | [Report](local-receptive-fields/data/architecture-report.json) | [Outer-test comparison](local-receptive-fields/architecture-test.png)   |
| Future randomness and input ablation | [Report](stochastic-replay/data/study-report.json)             | [Input ablation](stochastic-replay/figures/observed-input-ablation.png) |
| Real-data features                   | [Report](features/feature-study.json)                          | [Matched comparison](features/feature-comparison.png)                   |
| Physics versus contact networks      | [Report](nn-necessity/data/necessity-report.json)              | [Plot directory](nn-necessity/)                                         |
| Minimal networks                     | [Report](minimal-nn/data/minimal-report.json)                  | [Plot directory](minimal-nn/)                                           |
| Hybrid contact depths                | [Report](hybrid-contact/data/hybrid-report.json)               | [Plot directory](hybrid-contact/)                                       |
| Contact refinement                   | [Report](hybrid-contact/refinement/refinement-report.json)     | [Confirmation](hybrid-contact/refinement/refinement-confirmation.png)   |
| Boundary-focused search              | [Report](boundary-sensitivity/data/boundary-report.json)       | [Plot directory](boundary-sensitivity/)                                 |
| Endpoint control                     | [Report](endpoint-likelihood/data/likelihood.json)             | [Spatial summary](endpoint-likelihood/endpoint-summary.png)             |
| Neural microbenchmark                | [Report](neural-runtime/data/mac-metal.json)                   | [Completed-call timings](neural-runtime/neural-runtime-summary.png)     |
| Full-frame latency                   | [Report](pipeline-latency/data/latency-report.json)            | [Distribution](pipeline-latency/figures/latency-distribution.png)       |

## Reproduce and inspect

Use the locked Poetry environment at the recorded source revision, the exact retained upstream archive, and the existing public real-drop records. Metal fitting and timing require a supported local Mac with actual MPS execution. The [execution plan](data/refresh-plan.json) records complete argument vectors, original report digests, prerequisites, scope decisions and pre-run corrections. Choose new empty output directories when repeating it.

The benchmark output parent must exist before its exclusive JSON publication:

```bash
mkdir -p build/physics-refresh-20261201/neural-runtime/data
```

The original unsaved timing attempt and the cascade receipt's incorrect expected plot are retained as failed operational attempts. Their corrected acceptance/retry records remain explicit in the [execution receipt](data/execution.json). Scientific results are accepted only from complete reports and verified artifacts.

Child reports retain source revisions, actual fitting backends, frozen model digests, partition membership and per-drop forecasts. Saved-data results and rendering commands inspect or restyle those outputs without collection or fitting. The [artifact index](data/artifact-index.json) binds every retained numerical and plot file.

The study-root preview is a byte-identical copy of the observed-input figure. Its [source receipt](data/cover-source.json) binds
the original nested path and checksum; adding this preview performed no inference or rendering.

Earlier live forecasts, confirmation results, staged learning histories, policy studies and optimizer animations remain historical evidence. The six retired extra-force study families remain retired. The prior cleanup already refreshed all 31 motion views and 186 artifacts, whose source inputs are unchanged here.

[All studies](../README.md)
