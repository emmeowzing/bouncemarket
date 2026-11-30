# Exact current default checkpoint

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

The packaged default is the seed-19 position MLP from the retained 10000-drop synthetic study. These plots show its exact weights,
neuron topology and its own original-test scores, using saved artifacts and predictions without fitting or new collection.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Selected model](#selected-model)
- [Retained scores and figures](#retained-scores-and-figures)

<!-- mdformat-toc end -->

From a locked checkout with `poetry sync` complete, redraw the selected checkpoint without inference:

```bash
poetry run bouncemarket replay-study --output studies/stochastic-replay default-plots \
  --destination build/default-model-redraw
```

## Selected model

The model consumes normalized x/y and retains hidden tanh widths 32,16,8,2, one sigmoid head and 781 learned scalars.
It fitted on Metal in float32 for 200 epochs with Adam at 0.02, using 5625 complete independent synthetic training drops.
The original 1875-drop validation set selected seed 19 by minimum mean Brier across five declared observed depths.
The [promotion receipt](data/default-promotion.json) retains all three candidate scores and the previous default digest.

The original frozen checkpoint SHA-256 is `4fd4d985b4ec55c3a3d698cf866f742afd823f56e8592238f198fd703eed0eff`.
The [promoted portable model](data/model.json) adds original validation metadata while preserving all fitted tensors;
its SHA-256 is `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
All default operational consumers load those packaged bytes. Explicit `--model` inputs retain their own contracts.
See [inference, purchase gates and live learning](../../docs/auto-bet.md) and [executed GPU operations](../../docs/gpu-kernels.md).

## Retained scores and figures

At 90% floor depth on the 2500 original outer-test drops, this exact checkpoint scored 88.24% accuracy and Brier 0.10448506.
The separate three-seed position comparison scored 88.21% and 0.10468724. Selection used earlier validation only.
The outer test had already been examined in architecture studies, and these admitted synthetic paths exclude 25 failed generation
attempts under the original bottom-contact criterion. Fresh live accuracy and betting returns remain unmeasured.

- [Every learned connection and bias](weights-default-position-19.png), with centered rows and a shared signed scale.
- [Neuron and connection layout](architecture-layout.png).
- [Exact-checkpoint held-out accuracy and Brier](default-test-performance.png), with whole-drop bootstrap bands.
- [Retained numerical scores](data/test-scores.json) and [source/model/artifact receipt](data/default-plot-receipt.json).
- [Current-default processing latency](../pipeline-latency/README.md) and [earlier velocity-model timing](../pipeline-latency-velocity/README.md).

![Exact current-default neuron layout and connection counts](https://raw.githubusercontent.com/lavenvale/bouncemarket/0f7f9bf2cc7d93e39ab43393b0ee0b909917e046/studies/default-model/architecture-layout.png)

![Every learned weight and bias in the promoted position model](https://raw.githubusercontent.com/lavenvale/bouncemarket/0f7f9bf2cc7d93e39ab43393b0ee0b909917e046/studies/default-model/weights-default-position-19.png)

Earlier studies keep their original model hashes, cohorts, forecasts and dates. Historical uses of "default" describe the checkpoint
that existed when those measurements were made. The current-default context in every study guide links here.
