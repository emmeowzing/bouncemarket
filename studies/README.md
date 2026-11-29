# Local studies

Saved CPU experiments connect observed ball motion, candidate physics, neural probabilities, and decisions made before settlement.
Plots sit directly inside each named study. Inputs and numerical results live in that study's `data/`, with acquisition dates only
under `data/<date>/`. Most outputs stay local; the root README publishes a selected GIF and four example plots.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Regenerate from saved evidence](#regenerate-from-saved-evidence)
- [Study inventory](#study-inventory)
- [Mesh animation controls](#mesh-animation-controls)
- [Observed findings](#observed-findings)
- [Endpoint likelihood and synthetic time](#endpoint-likelihood-and-synthetic-time)
- [Logarithmic GIF contrast and replay](#logarithmic-gif-contrast-and-replay)

<!-- mdformat-toc end -->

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

The [motion-only refresh](../docs/research.md#optional-studies-and-play-by-play) updates the stored velocity/speed figures with a separate
candidate angular-velocity panel in radians per second. All 33 per-round views retain their original calibrations; two material grids
show peak absolute simulated spin beside fit error. Position-only observations leave measured rotation unavailable. Per-round
`candidate-spin.csv` files retain the model values and their original launch-time alignment. Other motion views and forecast scores stay
unchanged. The [legacy synthetic input](synthetic-1000hz/data/legacy-input/README.md) preserves its older nine-pin geometry separately
from the current canonical-board synthetic cohort.

## Study inventory

| Study                                                     | Evidence and outputs                                                                                                                                |
| --------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `historical/`                                             | The same selected 762-frame public replay, trajectory and derivative plots, adaptive launch refinement and spatial probability GIFs.                |
| `development/`                                            | Twenty complete new live training/validation drops, partial records, per-drop motion plots and measured ephemerides.                                |
| `live-comparison/`                                        | Ten later independent drops scored by eight fixed methods; confidence, depth accuracy, exact/rounded Brier components and motion plots.             |
| `nn-*`                                                    | Fixed position, velocity and acceleration models, causal prefix probabilities, and separately labeled training/held-out groups.                     |
| `features/`                                               | Identical whole-round partitions and CPU JSON weights for the five feature variants.                                                                |
| [`nn-necessity/`](nn-necessity/README.md)                 | Eighty retained real drops split 45/15/20; zero-weight physics, one contact coefficient and a small shared contact NN under equal budgets.          |
| [`minimal-nn/`](minimal-nn/README.md)                     | Separate five-parameter standalone classification and five-parameter shared contact correction, with feature controls and both uncertainty sources. |
| [`boundary-sensitivity/`](boundary-sensitivity/README.md) | Uniform/boundary refinement crossed with single/mass readouts on 20 reused test drops; validation-only launch zooms and finite-time separation.     |
| `physics/`                                                | Original frozen calibration, launch evidence, corrected zero-lateral-force fit and held-out free-flight residuals.                                  |
| `first-contact-restarted/`                                | Drop four's force comparison and restitution/friction sensitivity, restarted six frames before the detected contact.                                |
| `corner-thresholds/`                                      | Mirrored lower-left/right visits, narrower/deeper threshold counts, causal model revisions and actual quote costs.                                  |
| `corner-cases/`                                           | Ten additional complete drops plus partial records and committed public quotes; no orders.                                                          |
| [`staged-live-50/`](staged-live-50/README.md)             | Fifty fresh drops in ten signed stages, every CPU candidate, committed observed-open forecasts, cumulative/relative accuracy and Brier.             |
| `brier-replay/`, `distributions/`                         | Fixed-method replay decompositions and bounce, landing and speed histograms across sample sizes.                                                    |
| `synthetic/`                                              | Clearly labeled pipeline controls, including source-matched simulated motion and mesh animations.                                                   |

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
    --output build/mesh-preview --resolution 10 --speed 0.75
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
Its second row compares simulated terminal outcomes, current-prefix likelihood and the current decision/state. A third row shows
ball-centered velocity and acceleration vectors with parametric past trails, tracked values, rounding boxes and launch-mesh refinement.
`adaptive-mesh.gif` carries the corresponding outcome, likelihood, decision and motion panels. The directional call uses conditional
bounds and explicitly modeled close timing; actual quotes, measured spin and calibrated live probabilities remain unavailable.
Sampled density is distinct from the interval mesh's unresolved mass. Settings, paths, weights and per-frame decisions are in `data/mesh.json`.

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

Numerical paths, mesh cells and timing are saved before rendering in `data/mesh-inputs.json`. To change palette presentation or contrast
without rerunning simulations or refinement, select a new output and replay that snapshot:

```bash
poetry run bouncemarket mesh-study \
    --input studies/historical/data/2026-11-28/round-replay-FYv-qiLU.json \
    --replay studies/historical/data/mesh-inputs.json \
    --density-decades 5 --output build/mesh-contrast-preview
```

Replay keeps the recorded numerical resolution and playback timing. It validates the motion and source binding before rendering.
