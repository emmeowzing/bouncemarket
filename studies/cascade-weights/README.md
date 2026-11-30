# Watch the cascade learn recorded drops

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

How do connection weights and neuron biases change during training?

This retrospective study trains a research copy of the winning `2-32-16-8-2-1` cascade on the 100 recorded confirmation drops.
It retains the exact starting weights and every post-drop state. The packaged default and original frozen comparison remain unchanged.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Animation](#animation)
- [Training protocol](#training-protocol)
- [Evidence and reproduction](#evidence-and-reproduction)

<!-- mdformat-toc end -->

From the repository root after `poetry sync`, query a retained checkpoint without fitting:

```bash
poetry run bouncemarket architecture-study --output studies/cascade-weights weights results --drop 50
```

## Animation

Open the [animated architecture and weight matrices](cascade-weights.gif), or the [final static frame](cascade-weights-final.png).

The GIF contains **101 actual states**: the original winner, followed by one checkpoint after each of the 100 admitted drops.
Its 722 connection weights appear as lines, with thickness representing logarithmic absolute magnitude and color representing signed value.
Orange is negative, white is zero, and blue is positive. Negative connections are also dashed, while nonnegative connections are solid.
Destination-neuron fills show all 59 biases on the same signed scale. The orange/blue pairing and redundant line styles follow
[Color Universal Design](https://jfly.uni-koeln.de/color/) guidance, avoiding a dependence on red/green discrimination.
Five matrix panels expose each connection without line crossings. Matrix columns are source neurons and rows are destination neurons.

Every frame uses identical neuron indices and one fixed global symmetric-log color scale, linear from -0.1 to 0.1.
This keeps smaller values visible alongside the largest parameters. Line thickness uses `log1p(abs(weight) / 0.1)` on a fixed global scale.
No edges are filtered and no values or frames are
interpolated. The animation pauses at both endpoints. These are learned parameters, not neuron activations; a weight's sign alone
does not determine the final landing prediction.

## Training protocol

The earlier 100-drop comparison froze both models. This GIF records a new training replay, starting from the exact cascade that
subsequently became the default. It does not reconstruct nonexistent training updates from that frozen comparison.

| Control                 | Retained value                                                                                     |
| ----------------------- | -------------------------------------------------------------------------------------------------- |
| Architecture            | Two position inputs; hidden widths 32, 16, 8, 2; one right-outcome logit                           |
| Parameters              | 722 connection weights and 59 biases                                                               |
| Starting checkpoint     | Frozen winning cascade, SHA-256 `36c154e3be944340939a70f9be00287a501b975e6fec525209bb4b46f9e8bc60` |
| Original fitting cohort | All 16 drops remain pinned in every update                                                         |
| Replay cohort           | The same 100 complete confirmation drops, admitted in original settlement order                    |
| Validation              | The original five drops remain excluded from fitting                                               |
| Per-drop update         | Copy previous weights; fresh Adam state; 200 full growing-cohort epochs at learning rate 0.02      |
| Training examples       | Five causal position prefixes per drop; 80 initially and 580 after all admissions                  |
| Runtime                 | CPU, one thread; executed PyTorch version retained in the history                                  |
| Training source         | `58f0de9136ed7f7eb0f7beec552d932ab803fbad`                                                         |

The initial frame reports training cross-entropy **0.643123** on the original 16 drops. The last frame reports **0.467708** on
116 drops. Those values describe different growing training cohorts and are not an independent before/after accuracy comparison.
The 100 replay drops already informed selection of the winner. This study provides no new independent generalization or betting-return
evidence, performs no game operations and does not adopt the trained copy as the default.

## Evidence and reproduction

[Initial portable model](data/initial-model.json), [complete compressed parameter history](data/weight-history.json.gz),
[renderer receipt](data/weights-plot-receipt.json) retain the numerical and presentation evidence.
The [original confirmation](../cascade-confirmation/README.md) retains the chronological source drops and frozen comparison.
The [earlier architecture study](../cascade-accuracy/README.md) retains the exact original fitting and validation trajectories.

From a clean committed checkout after `poetry sync`, train another copy into an unused destination:

```bash
poetry run bouncemarket architecture-study --output build/cascade-weights-new weights run \
  --source-study studies/cascade-confirmation --development studies/cascade-accuracy/data \
  --rounds 100 --epochs 200 --frame-ms 160
```

Inspect an exact retained connection, or regenerate the GIF from saved numerical states without training:

```bash
poetry run bouncemarket architecture-study --output studies/cascade-weights weights results \
  --drop 50 --connection 0 1 2
poetry run bouncemarket architecture-study --output studies/cascade-weights weights render \
  --destination build/cascade-weights-rerender --frame-ms 160
```

The three connection indices are zero-based affine-layer, source-neuron and destination-neuron indices. Drop zero selects the untouched
starting weights. Omit `--drop` to query the final checkpoint. The receipt binds the complete saved history, source modules, palette,
artifact hashes, 101 frame durations, global signed scale, logarithmic transformations and endpoint label-bound checks.
Rendering reuses the saved numerical states without fitting again.

See the [maintained protocol](../../docs/architecture-studies.md#watch-the-winning-cascade-learn) and [all studies](../README.md).
