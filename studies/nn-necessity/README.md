# Test whether learned contacts help

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

[Study guide](../README.md) / 5. Refine physical hypotheses

A physics-first ablation of published zero-weight dynamics, one shared contact coefficient, and a tiny shared contact NN.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Result](#result)
- [Figures](#figures)
- [Retained evidence](#retained-evidence)
- [Interpretation](#interpretation)

<!-- mdformat-toc end -->

## Result

Neural necessity is not established: only 1 matched independent primary-cutoff forecasts; 20 were required.

The primary cutoff was fixed at 3 seconds before fitting. Every physics method received a 100 ms target budget per update, with a declared 5 ms quantum/summary allowance. The hypothetical contract cost was 0.5 and the required lower-bound edge was 0.02.

| Method                            | Fitted scalars | Usable/eligible drops |  Brier | Calls | Utility/eligible drop |
| --------------------------------- | -------------: | --------------------: | -----: | ----: | --------------------: |
| Published physics: 0 weights      |              0 |                 15/17 | 0.2500 |     0 |                0.0000 |
| One shared restitution correction |              1 |                  1/17 | 0.2500 |     0 |                0.0000 |
| Pin/wall contact NN               |             34 |                  1/17 | 0.2500 |     0 |                0.0000 |

Separate pin/wall networks selected by positive paired inner-validation residual improvement

## Figures

- [Primary probability error and hypothetical decision value](decision-value.png)
- [Paired NN gains over both non-neural controls](paired-gains.png)
- [Unresolved mass, forecast coverage and computation time](uncertainty-budget.png)
- [Inner-validation and outer-test contact residuals](contact-residuals.png)

## Retained evidence

- [Complete report and frozen weights](data/necessity-report.json)
- [Every method/cutoff score](metrics.csv)
- [Original independent source drops](data/rounds/)
- [Artifact, source and palette bindings](data/necessity-artifacts.json)

The complete report preserves training/validation/test assignments, motion hashes, raw forecast rows, material-selection candidates and all fitted weights. A presentation-only export copies the report; raw drops remain in the originating study.

## Interpretation

Retrospective causal-prefix replay, not a committed live forecast or actual betting admission. Open cutoffs use the published close rule and full recorded geometry only for retrospective eligibility; future motion and settlement are removed from predictor inputs. A declared fixed contract cost yields hypothetical utility, not realized profit or market calibration. Contact ratios are geometry-supported finite-frame estimates with one-frame timing uncertainty; they can absorb quantization, gravity and normal-estimation error and do not uniquely identify microscopic restitution. All corrected probability bounds remain conditional on the fitted local law, exact board, resting launch and uniform 53-bit prior. Timed refinement is cooperative, with one small quantum and summary overhead measured explicitly; it is not a hard real-time guarantee. Missing/late forecasts abstain. Per-cutoff intervals are exploratory; only the predeclared primary cutoff governs the conclusion. A positive result needs a new untouched real confirmation cohort before generalizing or changing the default decision policy. No orders or default-model replacement.

The NN has two local speed inputs, four ReLU units and one bounded restitution residual. Its 17 parameters are reused for every pin and native step. A supported pin/wall split has 34 parameters. No pin-index embedding, global-coordinate connection or timestep-specific weight exists. Adaptive launch cells retain distinct paths and prior mass; landing is absorbing. A probability readout summarizes terminal-side mass, never an average trajectory.

The [published physics step](https://github.com/Minh-Anh/bouncemarket/blob/e62155467f5b45fc75ac37625268618169ffd6db/app.py#L278-L336) defines the zero-weight control. [Graph Network-based Simulators](https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html) motivate shared local interactions; this small residual ablation is not a reproduction of the full graph-network architecture.
