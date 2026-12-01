# Compare local receptive fields with the cascade

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

Do 267 overlapping learned Gaussian fields improve forecasts on independent generated drops?

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Experiment](#experiment)
- [Results](#results)
- [Saved evidence](#saved-evidence)
- [Reproduce and query](#reproduce-and-query)

<!-- mdformat-toc end -->

## Experiment

This experiment fits the requested position-only `2 -> 267 local Gaussian fields -> 32 tanh units -> 1 logit` model alongside
a newly fitted `2-32-16-8-2-1` cascade. Both fits used native Metal/MPS float32, seed 7, Adam 0.02 and 200 epochs. Recorded fit
times were 31.480 seconds for the local-field model and 28.382 seconds for the cascade. These are individual run observations.

The [10000-drop archive](../../datasets/upstream-10000/README.md) was generated directly with the pinned public upstream engine,
preserving its 240 Hz integration, seeded pin nudges and served 60 Hz tenth-pixel positions. Whole-drop partitions contain 5625
fitting, 1875 validation and 2500 outer-test drops, with no shared membership. Fitting centers and radii initialize from fitting
coordinates only. The design was saved before fitting, and both models froze before any outer-test forecast.

Source revision: `9987188cac23551f1794fe69df21b6cc0fa6476b`. This is one initialization on an admitted synthetic distribution.
The collector excluded 25 of 10025 attempted paths because served positions did not establish bottom contact under the existing
record invariant. The [admission record](../../datasets/upstream-10000/admission.json) preserves that pre-partition selection.
These results do not establish live accuracy or performance on excluded paths.

## Results

![Frozen cascade and local-field test accuracy and Brier over board depth](https://raw.githubusercontent.com/lavenvale/bouncemarket/5e622927061aee77f762688392d088bef5632b71/studies/local-receptive-fields/architecture-test.png)

At each predeclared depth from 10% through 90%, each model makes one forecast from the first observed downward crossing per drop.
The 90%-depth results are:

| Model                  | Learned scalars | Validation accuracy | Validation Brier | Test accuracy | Test Brier |
| ---------------------- | --------------: | ------------------: | ---------------: | ------------: | ---------: |
| Refitted cascade       |             781 |            88.0533% |        0.1038264 |        88.16% |  0.1047418 |
| Local receptive fields |            9410 |            88.0000% |        0.1041946 |        88.08% |  0.1046286 |

The local-field model classified two fewer test drops correctly and had 0.0001132 lower test Brier error. This small tradeoff
does not establish an advantage for its larger capacity. Exact pointwise 95% accuracy intervals are 86.83-89.40% for the cascade
and 86.75-89.32% for the local-field model. Seeded 1000-replicate whole-drop bootstrap Brier intervals are 0.09673-0.11367 and
0.09637-0.11372 respectively. These are individual-model intervals, without a paired superiority test or joint coverage across
depths and methods. One seed does not measure initialization variability. These historical model bytes remain frozen.

## Saved evidence

The [test curves](architecture-test.png) and [validation curves](architecture-accuracy.png) retain all nine depth cutoffs.
The [complete neuron layout](architecture-layout.png), [learned field centers and radii](receptive-fields-7.png),
[cascade connection matrices](weights-current-cascade-7.png) and [local-field connection matrices](weights-local-receptive-fields-7.png)
expose all retained parameters. Signed connection colors use orange, exact white zero and blue. Gaussian centers/radii are
shown separately from affine connection weights and biases.

![Every neuron in the refitted cascade and local receptive-field model](https://raw.githubusercontent.com/lavenvale/bouncemarket/5e622927061aee77f762688392d088bef5632b71/studies/local-receptive-fields/architecture-layout.png)

![All 267 learned Gaussian field centers and radii](https://raw.githubusercontent.com/lavenvale/bouncemarket/e0a7ea8fa567367201fdcec85708464ee618d156/studies/local-receptive-fields/receptive-fields-7.png)

The [design](data/architecture-design.json), [frozen model digests](data/frozen-models.json),
[full report and per-drop forecasts](data/architecture-report.json), [portable models](data/), and
[plot receipt with sampling intervals](data/architecture-plot-receipt.json) retain the numerical evidence. Raw trajectories remain
in the dataset tarballs. The [research interpretation](../../docs/architecture-studies.md#research-interpretation) explains the
geometry paper's scope; it does not prescribe this topology or establish its optimality.

## Reproduce and query

From the repository root after `poetry sync`, with native MPS available and reviewed source committed, use an unused destination:

```bash
poetry run bouncemarket --device mps --dataset-byte-budget 2147483648 architecture-study \
  --output build/local-receptive-fields-replay run --family board-resolution \
  --dataset datasets/upstream-10000 --seeds 7 --epochs 200
```

Query saved test scores without fitting; `jq` selects the compact summary from the full evidence response:

```bash
poetry run bouncemarket architecture-study --output studies/local-receptive-fields \
  results --partition test --depth 0.9 | jq '{partition, training_drops, validation_drops, test_drops, scores}'
poetry run bouncemarket architecture-study --output studies/local-receptive-fields \
  parameters --method local-receptive-fields --seed 7 --tensor hidden_weight --limit 20
```

[Architecture protocol](../../docs/architecture-studies.md#local-receptive-field-comparison) | [All studies](../README.md)
