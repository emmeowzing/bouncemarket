# Try the smallest neural models

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

[Study guide](../README.md) / 3. Learn to predict outcomes

A five-parameter standalone position classifier and a separate five-parameter shared contact correction, with small feature controls.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Result](#result)
- [Standalone trajectory classification](#standalone-trajectory-classification)
- [Contact correction only](#contact-correction-only)
- [Uncertainty and retained evidence](#uncertainty-and-retained-evidence)

<!-- mdformat-toc end -->

## Result

Retained real-data follow-up. The minimal five-parameter standalone position classifier had Brier 0.3052, accuracy 0.412, n=17 at 3s. Inner validation preferred position; all fixed feature controls remain visible. Separately, the five-parameter shared contact NN had normal-speed MSE 4397.26 across 20 independent drops. This exploratory follow-up reuses the prior whole-drop partitions and previously examined outer-test outcomes. Local contact fit and standalone classification are separate targets; neither establishes live trading value or replaces the packaged default.

## Standalone trajectory classification

Each NN has one hidden tanh neuron and a single binary output, with no physics rollout or contact inputs. Position uses five parameters; adding velocity uses seven, and adding acceleration uses nine. The one-parameter non-neural control is the development cohort's right-outcome frequency. All final weights were frozen before this follow-up evaluated the original outer-test partition.

Primary cutoff: 3 seconds, using only the common retained pre-close drops.

| Method            | Parameters | Eligible drops | Accuracy |  Brier |
| ----------------- | ---------: | -------------: | -------: | -----: |
| development-prior |          1 |             17 |   0.2941 | 0.3012 |
| position          |          5 |             17 |   0.4118 | 0.3052 |
| velocity          |          7 |             17 |   0.4118 | 0.3281 |
| acceleration      |          9 |             17 |   0.4118 | 0.3404 |

[Capacity and both uncertainty sources](standalone-capacity.png). [Matched-time scores](standalone-time.png). [First preselected probability example](standalone-case-001.png).

## Contact correction only

The separate contact NN is a shared 2-1-1 ReLU law with five parameters. It observes only local incoming normal speed and absolute tangent speed, and changes bounded normal restitution. It has no pin identity, global position, timestep or end-to-end outcome classifier. Material splitting is disabled for this minimal comparison. Zero-weight published physics and one shared scalar correction are evaluated on the same admitted outer-test contacts. Drops receive equal aggregate fitting and evaluation weight.

| Method             | Parameters | Independent drops | Contacts | Normal-speed MSE |
| ------------------ | ---------: | ----------------: | -------: | ---------------: |
| published-physics  |          0 |                20 |      335 |          7502.90 |
| calibrated-contact |          1 |                20 |      335 |          4622.09 |
| contact-nn         |          5 |                20 |      335 |          4397.26 |

[Local-contact comparison and bounds](contact-only.png). Local residual improvement is a separate result from outcome classification, market timing or trading value.

## Uncertainty and retained evidence

Green ranges show conditional sensitivity to a 0.1-pixel coordinate-rounding step. Black score bars and shaded time-score bands show pointwise 95% sampling intervals: exact binomial for accuracy and 1000 seeded independent-drop percentile-bootstrap replicates for Brier and local MSE. Contacts and repeated prefixes are never counted as independent resampling units.

Gray probability bands estimate retrospective held-out outcome frequency in fixed tenth-depth and tenth-probability bins. The plotted drop and training motion are excluded. Empty strata are hatched. These are cohort-frequency intervals, not per-drop probability guarantees, parameter confidence intervals or originally issued trading bounds. Contact rounding ranges hold the admitted contact, normal direction and timing fixed; normal and one-frame timing ambiguity remain outside those ranges.

[Complete typed report](data/minimal-report.json), [pre-fit specification](data/specification.json), [pre-test model freeze](data/frozen-models.json), and [figure/source receipt](data/minimal-artifacts.json). Portable final and inner-validation JSON weights are retained in [data/](data/). The [prior study](../nn-necessity/README.md) retains the original raw round copies and whole-drop partition bindings.

Run and replay commands are in the [minimal-NN guide](../../docs/minimal-nn.md). The packaged default is unchanged.
