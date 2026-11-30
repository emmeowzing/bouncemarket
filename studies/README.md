# Study guide

Start with measured motion, then explore physical models, outcome probabilities and increasingly advanced forecast comparisons.
The learning path below orders studies by the ideas they introduce. Each study has a plain-language title and a concrete question.
Figures stay beside their study guide; retained inputs, weights and numerical results are in `data/`.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Learning path](#learning-path)
  - [1. Start with motion](#1-start-with-motion)
  - [2. Understand the physics](#2-understand-the-physics)
  - [3. Learn to predict outcomes](#3-learn-to-predict-outcomes)
  - [4. Evaluate forecasts before decisions](#4-evaluate-forecasts-before-decisions)
  - [5. Refine physical hypotheses](#5-refine-physical-hypotheses)
  - [Other retained studies](#other-retained-studies)
- [Regenerate from saved evidence](#regenerate-from-saved-evidence)
- [Study scope and results](#study-scope-and-results)
- [Mesh animation controls](#mesh-animation-controls)
- [Observed findings](#observed-findings)
- [Endpoint likelihood and synthetic time](#endpoint-likelihood-and-synthetic-time)
- [Logarithmic GIF contrast and replay](#logarithmic-gif-contrast-and-replay)

<!-- mdformat-toc end -->

## Learning path

Read each group from top to bottom, or follow the question that interests you. Simulated controls and real observations remain
clearly identified in their individual guides. Position, velocity and acceleration variants share the feature comparison;
shared board and frozen-method records live with the live comparison.

<!-- study-catalog start -->

### 1. Start with motion

| Study                                                         | Question                                                      |
| ------------------------------------------------------------- | ------------------------------------------------------------- |
| [Follow one real ball drop](historical/README.md)             | What does one complete measured path look like?               |
| [Explore a collection of real drops](development/README.md)   | What changes from one independent drop to the next?           |
| [Bounce, speed and landing patterns](distributions/README.md) | Which motion and landing patterns recur across drops?         |
| [Follow a simulated drop](synthetic/README.md)                | What can we check when the generating physics is known?       |
| [Look between recorded frames](synthetic-1000hz/README.md)    | How does finer sampling expose motion hidden by a 60 Hz feed? |

### 2. Understand the physics

| Study                                                                   | Question                                                           |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------ |
| [Fit gravity and contact physics](physics/README.md)                    | How well do simple physical assumptions reproduce measured motion? |
| [Check for drift before the first bounce](launch-constrained/README.md) | Is sideways launch drift observed or introduced by fitting?        |
| [Study the first bounce](first-contact/README.md)                       | What can a short collision window tell us?                         |
| [Replay one collision](first-contact-restarted/README.md)               | Does restarting just before contact improve a local fit?           |
| [Inspect lower-corner visits](corner-cases/README.md)                   | What was observed when a ball entered a lower corner?              |
| [Define a corner carefully](corner-thresholds/README.md)                | How do location thresholds change reversal counts and decisions?   |

### 3. Learn to predict outcomes

| Study                                                                      | Question                                                                         |
| -------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| [Map position to landing likelihood](endpoint-likelihood/README.md)        | How often does a simulated visit to a board region precede each landing?         |
| [Compare motion inputs fairly](features/README.md)                         | Which causal inputs help when whole-drop partitions are held fixed?              |
| [Compare decreasing classifier widths](cascade-accuracy/README.md)         | Does a 32-16-8-2 classifier change accuracy on the same held-out drops?          |
| [Compare a pin-row-shaped classifier](pin-row-accuracy/README.md)          | Does scaling hidden widths with the public pin rows change held-out accuracy?    |
| [Watch the cascade learn recorded drops](cascade-weights/README.md)        | How do connection weights and neuron biases change during training?              |
| [Try the smallest neural models](minimal-nn/README.md)                     | What can a few parameters do in classification and contact correction?           |
| [Separate model error from future randomness](stochastic-replay/README.md) | How do full-state fresh-future limits compare with causal observed-input models? |
| [Inspect the exact current default](default-model/README.md)               | Which weights and retained scores belong to the active checkpoint?               |

### 4. Evaluate forecasts before decisions

| Study                                                                           | Question                                                                                 |
| ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| [Separate calibration from useful signal](brier-replay/README.md)               | Where does probability forecast error come from?                                         |
| [Compare frozen models on fresh drops](live-comparison/README.md)               | How do fixed methods perform on the same later live observations?                        |
| [Confirm the cascade on fresh drops](cascade-confirmation/README.md)            | Does the frozen cascade improve probability error without reducing accuracy?             |
| [Score first, then learn between batches](staged-live-50/README.md)             | Does updating between independent live batches improve the frozen incumbent?             |
| [Measure neural inference on CPU and GPU](neural-runtime/README.md)             | How long does completed neural inference take separately from physical branch search?    |
| [Map prices, uncertainty and betting opportunity](opportunity-edge/README.md)   | Where is the basic NN's quoted edge supported by independent calibration evidence?       |
| [Tune purchase controls from runtime starting points](runtime-tuner/README.md)  | Does a secondary NN improve whole-bankroll growth after drawdown and downside penalties? |
| [Retain the earlier velocity-model timing](pipeline-latency-velocity/README.md) | How did the frozen four-input control process the same frames?                           |

### 5. Refine physical hypotheses

| Study                                                                     | Question                                                                          |
| ------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| [Explore tiny launch differences](boundary-sensitivity/README.md)         | How much can nearby initial states change outcomes and finite-time forecasts?     |
| [Test whether learned contacts help](nn-necessity/README.md)              | Does a shared contact correction improve decisions over simple physics?           |
| [Combine physics, history and learned contacts](hybrid-contact/README.md) | Do native contact reconstruction and deeper networks improve pre-close forecasts? |

### Other retained studies

| Study                                                      | Question                                                         |
| ---------------------------------------------------------- | ---------------------------------------------------------------- |
| [Local receptive fields](local-receptive-fields/README.md) | Retained evidence awaiting a reviewed learning-path description. |

<!-- study-catalog end -->

## Regenerate from saved evidence

From the repository root, after `poetry sync`, this presentation-only command reuses the saved campaign and collected rounds:

```bash
poetry run bouncemarket render-studies \
    --input build/refresh-20261128/campaign \
    --dataset studies/development/data/2026-11-28 \
    --dataset studies/historical/data/2026-11-28 \
    --dataset studies/live-comparison/data/2026-11-28 \
    --output build/studies-preview
```

Use an empty output destination. This performs no acquisition, model training, or orders.
For new evidence, use the [complete refresh](../docs/research.md#complete-local-refresh), which exports named studies after scoring.

To redraw the physical-fit, neural-runtime and contact-confirmation summaries from their retained numerical reports:

```bash
poetry run bouncemarket render-studies --summaries-only --input studies --output studies
poetry run bouncemarket index-studies --input studies
```

The [motion-only refresh](../docs/research.md#optional-studies-and-play-by-play) updates the stored velocity/speed figures with a separate
candidate angular-velocity panel in radians per second. All 33 per-round views retain their original calibrations; two material grids
show peak absolute simulated spin beside fit error. Position-only observations leave measured rotation unavailable. Per-round
`candidate-spin.csv` files retain the model values and their original launch-time alignment. Other motion views and forecast scores stay
unchanged. The [legacy synthetic input](synthetic-1000hz/data/legacy-input/README.md) preserves its older nine-pin geometry separately
from the current canonical-board synthetic cohort.

## Study scope and results

The staged campaign scored 45/50 correct with Brier 0.0805883 on one last observed-open forecast per drop.
Its 26 right and 24 left outcomes were scored before entering any subsequent training stage.
No new candidate improved the frozen five-round validation score, so the initial incumbent remains the portable default.
All ten candidates and their exact partitions remain under `staged-live-50/data/checkpoints/`.

```bash
poetry run bouncemarket render-studies \
  --staged-report studies/staged-live-50/data/progress.json \
  --output studies/staged-live-50
```

This replays every stage from its original score prefix and retains exact input, source, palette and PNG bindings in
`staged-live-50/data/staged-plot-index.json`; acquisition, model inference and training are not repeated.

## Mesh animation controls

```bash
poetry run bouncemarket mesh-study \
    --input studies/historical/data/2026-11-28/round-replay-FYv-qiLU.json \
    --output build/mesh-preview --points 128 --launch-points 2048 --endpoint-points 16 \
    --resolution 10 --speed 0.75
```

`--resolution` defaults to 10 and supports 1-16. It multiplies hypothesis budgets and both axes of the base 24-by-32 spatial grid.
The field is a normalized Gaussian-smoothed weighted sample on accessible board geometry. It is computed at that resolution,
not an enlarged coarse image. `--bandwidth` controls smoothing in pixels, default 8.

`--speed 1.1` plays faster than physical time; `--speed 0.75` plays at three quarters of physical speed.
Below one, inverse speed also multiplies grid/hypothesis detail and adds intermediate display samples.
Bounded frame, grid and hypothesis limits reject oversized combinations. GIF timing uses ten-millisecond units.
The original 60 Hz measurements and 240 Hz source-step model retain their actual cadence.

`adaptive-mesh.gif` shows successive observed prefixes refining launch intervals and conservative outcome bounds.
The top row of `board-probability.gif` rolls out one frozen frame-two sample distribution over the board without admitting later measurements.
Its second row shows endpoints of launch samples matching the whole observed prefix, conditional interval bounds and sample support.
The third row shows independent current-state endpoint simulations, compares their right-side fraction with the launch samples,
and reports the current decision/state. The fourth row shows ball-centered velocity and acceleration vectors and launch-mesh refinement.
`adaptive-mesh.gif` carries the same comparison and explicit conditioning notes.

`--launch-points` selects 16-4096 initial launch strata independently of the adaptive cache; the example uses 2048.
The launch-history row filters that entire finer frozen grid at each causal cutoff and renormalizes its original stratum weights.
The adaptive interval mesh retains its own probes and support counts, reported separately.
The adaptive cache reserves new starts across display cutoffs so early frames cannot consume the entire budget.
When no finite launch sample matches, that row reports zero matching samples. The endpoint fallback uses the latest three causal
positions and joint position/velocity sensitivity, with broader explicit assumptions near a contact. It samples separate native futures
from the current state and retains unlanded mass. This changes the conditioning and supplies an approximate endpoint display;
it cannot replace the full-prefix interval bounds or establish that no other launch is possible.

`--endpoint-points` selects 4-64 current-state samples per cutoff, default 16. The directional call continues to use conditional
bounds and modeled close timing; actual quotes, measured spin and calibrated live probabilities remain unavailable.
Sampled density is distinct from unresolved interval mass. Settings, paths, weights, endpoint samples and per-frame decisions
are in `data/mesh.json`, with a bounded numerical snapshot for presentation-only replay.

In the [saved real example](historical/data/mesh.json), none of the 2,048 sampled launch paths matches the observed prefix at frame 92 (1.53 seconds).
The separate current-state row still has 16 landed simulations and approximate P(right) = 0.4375. Full-history bounds remain
[0, 1], so the bound-based call abstains. A finer grid alone has not resolved this example's loss of whole-history support.

For synthetic motion with explicit truth:

```bash
poetry run bouncemarket simulate --engine server --rounds 1 --output build/server-demo/data \
    --mesh-output build/server-demo --mesh-resolution 10 --mesh-speed 1.1
```

## Observed findings

The [minimal-NN study](minimal-nn/README.md) reuses the original 45/15/20 real-drop partitions for an exploratory follow-up.
The five-parameter standalone position model scored 7/17 correct with Brier 0.3052 at three seconds; the base-rate control scored
Brier 0.3012. Seven- and nine-parameter derivative controls remain visible. Separately, the shared five-parameter contact correction
scored normal-speed MSE 4397.26 over 335 contacts from 20 drops, versus 4622.09 for one scalar and 7502.90 for published physics.
Local contact residuals and standalone outcome classification are separate targets. Final weights were frozen before this follow-up
scored the previously examined outer outcomes; no packaged default changed.

Saved figures now label coordinate-rounding sensitivity separately from sampling and calibration intervals. Empty calibration strata,
partial quote records and unavailable original model bindings stay explicit. The [uncertainty guide](../docs/uncertainty.md) gives
methods, assumptions and saved-data replay commands. Original point forecasts, selected cohorts and scores remain unchanged.

The [launch-boundary study](boundary-sensitivity/README.md) reused the earlier 20-drop test partition and selected the first three
validation drops for illustrations. At the predeclared one-second cutoff and 100-ms update allowance, boundary-focused mass forecasts
had Brier 0.3021 versus uniform mass forecasts' 0.3313, with paired improvement 0.0292 and a drop-bootstrap 95% interval of
[0.0055, 0.0615]. Both scored worse than neutral 0.25. Mean measured update costs were 100.54 and 100.61 ms; each mass strategy had
13/20 available readouts, with missing or late cases scored at neutral probability. Formal interval mass remained entirely unresolved.
The three validation maps retained opposite outcomes through four nested views, with 25-37 adjacent sampled side changes per view.
Neighboring initial positions about 0.00156 pixels apart separated by more than 220 pixels before either landing. These are
finite-time hybrid-dynamics observations from one timed replay, rather than an asymptotic chaos proof or fresh confirmation of decision value.

The [physics-first NN necessity study](nn-necessity/README.md) used 80 retained real drops, with 45 for training, 15 for material
selection and 20 for outer testing. At the predeclared three-second cutoff, 17 drops remained eligible under the retrospective close
rule. Zero-weight physics retained possible launch support for 15; the one-parameter and learned contact corrections retained support
for one each. All methods abstained under the conditional probability bounds and 100 ms forecast budget. Inner validation selected
separate shared pin/wall networks with 34 total parameters, and held-out local normal-speed MSE improved from 7502.90 to 4263.28.
That local fit improvement did not establish decision value. The remaining inference uncertainty and contact-observation assumptions
need separate investigation; this replay does not prove neural networks are universally unnecessary or establish live profitability.

The original fixed-method live comparison used ten drops. Position-only NN prefix Brier was 0.2042 versus the neutral baseline's 0.25;
prefix accuracy was 0.6623. Nine outcomes were right and one left. Repeated prefixes are correlated, and that aggregate includes
forecasts after betting closes. The interval method frequently abstained. This small sample does not establish live profitability.

All 41 complete measured drops had constant rounded x before the first possible pin contact. The earlier fitted lateral acceleration
of about -0.95 pixels/second squared was a fit artifact, not observed launch drift. The corrected candidate constrains that term to zero
when every training round supports a stationary launch, while retaining sub-quantization uncertainty. Original online scores stay frozen.

On drop four, restarting shortly before contact favored restitution 0.85 and zero friction in the local grid, with position RMSE 1.56 pixels.
The following window's RMSE was 27.73 pixels. Adding friction improved a different following-window comparison but worsened the local fit.
These competing fits do not identify hidden spin or rolling friction from position alone.

At the broad 0.65 side/depth thresholds, lower-left visits reversed in 6/22 drops and lower-right visits in 7/27.
The threshold-sensitivity plot retains counts for narrower and deeper regions instead of calling every lower-side visit a rare corner.
Ten additional complete quote-observed drops retain early picks and revisions while the actual market remained open.
The decision comparison uses `P(side) - executable one-share cost`, assuming a winning share pays one point.
A cheap marginal price alone does not establish positive expected value or calibration; retrospective one-cent scenarios are labeled hypothetical.

## Endpoint likelihood and synthetic time

The 1000-run `endpoint-likelihood/` study uses independent synthetic launches and the selected real board geometry.
Each run counts once per cell visited strictly before the modeled betting deadline. `visit-likelihood.png` uses a logarithmic
visit-frequency scale so holes and uncommon positions remain visible; `right-endpoint-likelihood.png` shows the empirical right-side
fraction after a cell visit, with at least five independent visits. `mean-endpoint.png` shows terminal center x conditioned on the same visits.
The full support counts, 40-bin endpoint distributions and per-run cell memberships are retained in `data/likelihood.json`.
The centered [six-panel matrix](endpoint-likelihood/endpoint-summary.png) combines all three original maps with their pointwise
95% sampling-interval widths. Visit and right fractions use exact binomial intervals; mean endpoints use 1,000 seeded independent-run
bootstrap replicates. Each width map retains its own labeled scale. Saved-report replay preserves all 1,000 original run records.
Zero visits are evidence gaps, not impossible states. These are synthetic conditional visit statistics, without conditioning on
current velocity, exact time or quoted cost, and do not establish live calibration.

```bash
poetry run bouncemarket likelihood-study \
    --input studies/historical/data/2026-11-28/round-replay-FYv-qiLU.json \
    --runs 1000 --sample-hz 240 --output build/endpoint-likelihood-preview
```

Synthetic cadence is independent of the web feed. `simulate --engine server --sample-hz 240` retains every native physics step,
while its 60 Hz projection is identical to the published-step observations. `simulate --engine pymunk --sample-hz 1000` uses a finer
candidate integration and measurement clock. The CLI defaults to 240 Hz; the candidate Python API retains its 60 Hz default.
The generated examples and full velocity/acceleration plots are saved locally in `synthetic-1000hz/` and the synthetic data folders.
High-rate synthetic evidence does not invent missing live observations. GIF playback remains separately controlled by `--fps`,
`--every`, `--max-frames` and `--speed`.

## Logarithmic GIF contrast and replay

Mesh GIF density now uses a logarithmic scale over five decades below the global peak. Positive low-density regions use visibly
contrasting green/gold/orange colors; zero density remains white. `--density-decades 3` narrows the displayed dynamic range,
while `--density-decades 7` exposes more faint tails. The actual floor and global peak are recorded alongside each animation.
Legends use fixed locations and stable series labels across frames, including when finite sample support disappears.

Numerical paths, mesh cells and timing are saved before rendering in `data/mesh-inputs.json`. To change palette presentation or contrast
without rerunning simulations or refinement, select a new output and replay that snapshot:

```bash
poetry run bouncemarket mesh-study \
    --input studies/historical/data/2026-11-28/round-replay-FYv-qiLU.json \
    --replay studies/historical/data/mesh-inputs.json \
    --density-decades 5 --output build/mesh-contrast-preview
```

Replay keeps the recorded numerical resolution and playback timing. It validates the motion and source binding before rendering.
