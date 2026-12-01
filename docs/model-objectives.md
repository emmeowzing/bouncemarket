# Neural losses and model-selection criteria

The project separates outcome fitting, model selection, physical reconstruction and purchase-policy optimization.
Each objective below describes the implemented calculation, its observation unit and the decision it controls.
Each section defines its own notation.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Which objective belongs to which method?](#which-objective-belongs-to-which-method)
- [Outcome NN fitting: binary cross-entropy](#outcome-nn-fitting-binary-cross-entropy)
- [Held-out Brier score, accuracy and adoption](#held-out-brier-score-accuracy-and-adoption)
  - [Live-learning gate](#live-learning-gate)
- [Native contact NN: position-box reconstruction](#native-contact-nn-position-box-reconstruction)
- [Legacy contact NN: normalized normal-speed error](#legacy-contact-nn-normalized-normal-speed-error)
- [Economic objective and interpreting results](#economic-objective-and-interpreting-results)
- [Implementation map](#implementation-map)

<!-- mdformat-toc end -->

## Which objective belongs to which method?

| Method                                                                     | Fitted quantities                                   | Fitting loss                                  | Separate selection or evaluation                                                              |
| -------------------------------------------------------------------------- | --------------------------------------------------- | --------------------------------------------- | --------------------------------------------------------------------------------------------- |
| Standalone outcome NN, including the packaged default and tiny classifiers | Network weights and biases                          | Binary cross-entropy with logits              | Held-out Brier and accuracy; workflow-specific selection gates                                |
| Native contact/hybrid NN                                                   | A bounded restitution law from local contact speeds | Equal-drop position-box reconstruction loss   | Causal outcome Brier, coverage, timing and independent confirmation                           |
| Legacy contact NN in the necessity/minimal studies                         | A bounded restitution law from local contact speeds | Equal-drop normalized normal-speed error      | Normal-speed MSE in physical units and separate outcome evaluation                            |
| Secondary purchase-control tuner                                           | A loss surrogate and five purchase filters          | Standardized regression MSE for the surrogate | Exact replay of the [bankroll-growth and risk objective](runtime-tuner.md#investor-objective) |

Lower loss is better within the same definition, units and cohort. A model's training loss, validation score, share win rate
and settled account return describe different measurements.

## Outcome NN fitting: binary cross-entropy

The standalone classifier learns the probability of a final right-side landing from a causal feature row.
The packaged default uses normalized current position; other saved feature contracts can include motion derivatives.
Scaling is explicit in [the feature builder](../pkg/bouncemarket/learning/features.py): x is divided by board width and y by board
height. Optional derivative inputs use the same axis scales and remain signed. PyTorch affine layers do not supply automatic
input normalization. Hidden tanh activations and the output sigmoid are separate operations. The sigmoid returns a side
probability in [0, 1]; there is no inverse coordinate transformation for that classification output.

```math
z_i = f_w(x_i), \qquad p_i = \frac{1}{1+\exp(-z_i)},
\qquad
L_{\mathrm{BCE}}(w) =
-\frac{1}{n}\sum_{i=1}^{n}
\left[y_i\log(p_i)+(1-y_i)\log(1-p_i)\right].
```

| Symbol       | Meaning                                                                                                                                                               | Units or domain                                                     |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `w`          | All learned weights and biases of this classifier.                                                                                                                    | Model parameters                                                    |
| `x_i`        | Causal input feature row for training observation `i`. The default contains horizontal position divided by board width and vertical position divided by board height. | Defined by the selected feature contract                            |
| `f_w`        | Classifier with parameters `w`, producing its raw output before the sigmoid.                                                                                          | A mapping from features to a dimensionless real number              |
| `z_i`        | Raw output, called the logit, for observation `i`.                                                                                                                    | Dimensionless real number                                           |
| `p_i`        | Predicted probability that the drop ends on the right.                                                                                                                | Probability; mathematically between zero and one for a finite logit |
| `y_i`        | Observed settlement label: one for right, zero for left. Every prefix from one drop shares that drop's label.                                                         | Zero or one                                                         |
| `n`          | Number of retained training prefix rows.                                                                                                                              | Positive integer                                                    |
| `i`          | Training-row index, from one through `n`.                                                                                                                             | Index                                                               |
| `L_BCE`      | Mean binary cross-entropy over those rows.                                                                                                                            | Dimensionless                                                       |
| `log`, `exp` | Natural logarithm and natural exponential.                                                                                                                            | Mathematical functions                                              |

The displayed probability form explains the objective. The implementation evaluates its numerically stable equivalent
directly from logits through PyTorch's binary-cross-entropy-with-logits operation. Confident wrong predictions receive
large penalties; correct probability estimates reduce expected loss.

Whole-drop partitioning precedes row construction. The shared trainer takes distinct retained frame cutoffs near 10%, 25%,
50%, 75% and 90% of each complete trajectory. Every retained row has equal weight in the mean. Prefixes from one drop are
correlated observations, so `n` counts training rows while uncertainty and partition ownership use independent drops.
The [feature contract](research.md#train-and-test-stored-or-new-rounds) keeps later positions and outcomes outside the input.

Ordinary training, full-cohort fitting for later evaluation, live-learning workers and the tiny standalone classifier study
use this shared fitting path. Architecture, optimizer and epoch choices remain separate configuration.
The packaged default's actual settings and source artifact are listed in [the default-model guide](auto-bet.md#exactly-which-model-is-the-default).

## Held-out Brier score, accuracy and adoption

Held-out evaluation measures probability error and categorical accuracy:

```math
B = \frac{1}{m}\sum_{i=1}^{m}(p_i-y_i)^2,
\qquad
\widehat y_i = \mathbf{1}[p_i \ge 0.5],
\qquad
A = \frac{1}{m}\sum_{i=1}^{m}\mathbf{1}[\widehat y_i=y_i].
```

| Symbol         | Meaning                                                                                                    | Units or domain                                        |
| -------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| `m`            | Number of scored evaluation observations in the stated cohort.                                             | Positive integer                                       |
| `i`            | Evaluation-observation index, from one through `m`.                                                        | Index                                                  |
| `p_i`          | Frozen model's issued or replayed probability of a right-side landing at that observation's causal cutoff. | Probability from zero through one                      |
| `y_i`          | Actual settlement, one for right and zero for left.                                                        | Binary label                                           |
| `y_hat_i`      | Predicted class; equality at probability 0.5 selects right.                                                | Zero or one                                            |
| `1[condition]` | Indicator: one when the condition holds, otherwise zero.                                                   | Zero or one                                            |
| `B`            | Brier score: mean squared difference between forecast probability and actual label.                        | Dimensionless, from zero through one; lower is better  |
| `A`            | Fraction of correct predicted classes.                                                                     | Dimensionless, from zero through one; higher is better |

For one observation whose actual outcome is right:

| Forecast probability of right | Binary cross-entropy | Brier contribution | Predicted class |
| ----------------------------- | -------------------: | -----------------: | --------------- |
| 0.9                           |               0.1054 |               0.01 | Right           |
| 0.1                           |               2.3026 |               0.81 | Left            |
| 0.5                           |               0.6931 |               0.25 | Right           |

Cross-entropy and Brier both score probability quality, with different penalty scales.
The training optimizer uses cross-entropy; the shared held-out evaluator reports Brier and accuracy.

The scoring unit comes from the workflow. The shared saved-model evaluator scores the retained trajectory prefixes.
Live session metrics use one last observed open-market forecast per complete eligible drop. Fixed-cutoff studies use their
declared eligible drop cohort. Compare scores with their row counts, independent-drop counts, cutoffs and coverage.

### Live-learning gate

Live `auto-bet --live-learn` compares the candidate and incumbent on the same original frozen validation cohort:

```math
B_c < B_b-\varepsilon,
\qquad A_c \ge A_b,
\qquad \varepsilon=10^{-6}.
```

Here `B_c` and `B_b` are candidate and incumbent Brier scores; `A_c` and `A_b` are their accuracies.
Subscripts `c` and `b` identify the candidate and current incumbent. The dimensionless margin `epsilon` is an
absolute Brier difference of 0.000001. Brier improvement must exceed that margin; equal accuracy passes its condition.
An eligible candidate becomes active at a new drop boundary, preserving the issuing weights throughout the current drop.
Each live fit begins from a copy of the adopted weights with a fresh optimizer. Rolling-window eviction bounds the current fitting
cohort while earlier admitted labels remain in cumulative training exclusions. The adopted checkpoint retains its own immutable
lineage prefix, preserving which later drops were still unseen when its forecasts were issued.

The batch `staged-study` route selects strictly lower Brier on its fixed validation cohort, using its own selection rule.
Its rule and the live gate above are distinct contracts. Repeated use of a frozen cohort supplies model-selection evidence;
later prequential observations supply the separate future-performance evidence.
See [staged learning](research.md#staged-live-learning-and-portable-defaults) and
[live learning](research.md#live-learning-during-betting).

## Native contact NN: position-box reconstruction

The native contact model learns restitution from incoming normal speed and absolute tangent speed.
Each measured contact window retains separate finite state/timing hypotheses. A hypothesis predicts postcontact coordinates
as an affine function of the restitution coefficient. Error begins outside the coordinate-rounding box:

```math
\widehat s_{djhk}(w) = a_{djhk}+b_{djhk}\widehat e_{djh}(w),
\qquad
R_{djhk}(w) =
\max\left(0,\left|\widehat s_{djhk}(w)-s_{djk}\right|-\frac{q_{dj}}{2}\right),
```

```math
L_{\mathrm{pos}}(w) =
\frac{1}{D}\sum_{d=1}^{D}
\frac{1}{J_d}\sum_{j=1}^{J_d}
\min_{h\in H_{dj}}
\left[\frac{1}{K_{dj}}\sum_{k=1}^{K_{dj}}R_{djhk}(w)^2\right].
```

| Symbol                            | Meaning                                                                                                                  | Units or domain        |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ---------------------- |
| `w`                               | Learned weights and biases of this contact network.                                                                      | Model parameters       |
| `D`                               | Number of admitted training drops containing supported contact windows.                                                  | Positive integer       |
| `d`                               | Admitted-drop index, from one through `D`.                                                                               | Index                  |
| `J_d`                             | Number of admitted windows in drop `d`.                                                                                  | Positive integer       |
| `j`                               | Contact-window index within that drop.                                                                                   | Index                  |
| `H_dj`                            | Retained finite set of supported timing/state hypotheses for window `j` in drop `d`.                                     | Nonempty set           |
| `h`                               | One hypothesis in `H_dj`.                                                                                                | Hypothesis index       |
| `K_dj`                            | Number of measured postcontact coordinate components in that window, including x/y components across its target frames.  | Positive integer       |
| `k`                               | Coordinate-component index, from one through `K_dj`.                                                                     | Index                  |
| `e_hat_djh`                       | Network-predicted normal restitution for that hypothesis's local speeds. The native NN bounds it from 0.70 through 1.00. | Dimensionless          |
| `a_djhk`, `b_djhk`                | Hypothesis-specific intercept and slope of the affine post-position response to restitution.                             | Pixels                 |
| `s_djk`                           | Recorded rounded postcontact coordinate component.                                                                       | Pixels                 |
| `s_hat_djhk`                      | Predicted postcontact coordinate component under one hypothesis.                                                         | Pixels                 |
| `q_dj`                            | Full coordinate-rounding step saved with that measured window. Half of it is the box radius.                             | Positive pixels        |
| `R_djhk`                          | Distance outside the rounding box for that predicted coordinate.                                                         | Nonnegative pixels     |
| `L_pos`                           | Equal-drop mean squared position-box reconstruction error.                                                               | Squared pixels         |
| `max`, `min`, absolute-value bars | Maximum, minimum and absolute value. The minimum chooses one complete hypothesis per window.                             | Mathematical operators |

A prediction inside the rounding box contributes zero. For example, a 0.1-pixel rounding step gives a 0.05-pixel radius;
a 0.08-pixel coordinate discrepancy contributes a squared residual of 0.0009 squared pixels.

Each window chooses its best retained hypothesis as a whole. The average preserves separate alternatives and gives every
admitted drop equal total weight, regardless of its number of contacts. Admission and the finite hypothesis limit define
the fitting cohort; the default limit is eight hypotheses per window. An empty admitted cohort yields unavailable evidence.

The network uses Adam with learning rate 0.01 and weight decay 0.0001 in addition to this data loss.
Its bounded output preserves the passive restitution range. Held-out outcome Brier, coverage, timing and the
[hybrid qualification gates](hybrid-contact.md#refine-and-qualify-a-candidate) evaluate the resulting forecasts.
The finite alternatives describe sampled conditional support; continuous-state coverage remains a separate question.

## Legacy contact NN: normalized normal-speed error

The necessity and minimal studies retain an older contact target based on a finite-frame outgoing/incoming normal-speed ratio.
Its network fitting loss is:

```math
L_{\mathrm{vel}}(w) =
\frac{1}{D}\sum_{d=1}^{D}\frac{1}{J_d}\sum_{j=1}^{J_d}
\left[\frac{u_{dj}}{S}\left(\widehat e_{dj}(w)-e_{dj}\right)\right]^2.
```

| Symbol     | Meaning                                                                                                                                           | Units or domain                                           |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| `w`        | Learned weights and biases of the legacy contact network.                                                                                         | Model parameters                                          |
| `D`, `d`   | Number and index of admitted drops in the fitted material group. A shared model has one group; split pin/wall models fit their groups separately. | Positive count and drop index                             |
| `J_d`, `j` | Number and index of admitted contacts within drop `d`.                                                                                            | Positive count and contact index                          |
| `u_dj`     | Estimated incoming normal speed.                                                                                                                  | Pixels per second                                         |
| `S`        | Fixed speed normalization used by the fitter.                                                                                                     | 200 pixels per second                                     |
| `e_dj`     | Observed outgoing/incoming normal-speed ratio for that contact.                                                                                   | Dimensionless, from zero through one on admitted examples |
| `e_hat_dj` | Network-predicted bounded normal restitution for its local speed inputs.                                                                          | Dimensionless                                             |
| `L_vel`    | Equal-drop mean squared normalized outgoing-normal-speed residual.                                                                                | Dimensionless                                             |

Every contact receives weight equal to the reciprocal of its drop's admitted-contact count.
Adam uses learning rate 0.01 and weight decay 0.0001. The reported outgoing-normal-speed MSE uses physical speeds.
For a shared model evaluated on the same contacts with the same weighting, it equals `S^2 * L_vel` and has units
of squared pixels per squared second. Split-material fitting retains each group's own drop counts and denominator.

The finite-frame ratio and the native position-box target use different measurement assumptions. Their raw loss magnitudes
therefore describe different units and admitted evidence. The [necessity guide](nn-necessity.md) and
[minimal-network guide](minimal-nn.md) retain the corresponding partitions and observed outcomes.

## Economic objective and interpreting results

The outcome NN learns landing probabilities. Contact NNs learn local physical response. The
[secondary policy tuner](runtime-tuner.md) estimates an investor loss from purchase controls, then verifies proposed controls
through exact historical replay. Its surrogate regression MSE and the investor loss are separate reported quantities.

Read a result with its objective, units, admitted cohort, independent-drop count, cutoff, coverage and frozen source binding.
Lower local reconstruction error establishes a closer fit under that measurement model; end-to-end predictive and economic
claims require their corresponding held-out evidence. Reused validation cohorts and initialization seeds retain their declared roles.

## Implementation map

| Contract                                               | Maintained source                                                                  |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------- |
| Prefix construction after whole-drop assignment        | [learning/examples.py](../pkg/bouncemarket/learning/examples.py)                   |
| Standalone cross-entropy fitting                       | [learning/network.py](../pkg/bouncemarket/learning/network.py)                     |
| Whole-drop fitting orchestration                       | [learning/training.py](../pkg/bouncemarket/learning/training.py)                   |
| Saved-model Brier and accuracy                         | [learning/evaluation.py](../pkg/bouncemarket/learning/evaluation.py)               |
| Live-learning adoption gate                            | [learning/online.py](../pkg/bouncemarket/learning/online.py)                       |
| Batch staged-study selection                           | [studies/live/staged.py](../pkg/bouncemarket/studies/live/staged.py)               |
| Native contact fitting and frozen reconstruction score | [studies/hybrid/fitting.py](../pkg/bouncemarket/studies/hybrid/fitting.py)         |
| Legacy contact fitting and physical-speed score        | [studies/necessity/fitting.py](../pkg/bouncemarket/studies/necessity/fitting.py)   |
| Tiny standalone fits and separate contact track        | [studies/minimal/operations.py](../pkg/bouncemarket/studies/minimal/operations.py) |
