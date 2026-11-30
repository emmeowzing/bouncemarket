# Future randomness and causal model inputs

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

This study measures fresh-future predictability from exact mechanical snapshots and compares position, observed-velocity and temporal
models on the same retained synthetic drops. All nine models fitted on Metal and froze before held-out forecasts. No orders were placed.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Fixed experiment](#fixed-experiment)
- [Full-state fresh-future limits](#full-state-fresh-future-limits)
- [Observed-input ablation](#observed-input-ablation)
- [One-contact sensitivity and controls](#one-contact-sensitivity-and-controls)
- [Velocity reconstruction and evidence](#velocity-reconstruction-and-evidence)

<!-- mdformat-toc end -->

From a locked checkout with `poetry sync` complete, inspect the saved evidence without fitting:

```bash
poetry run bouncemarket replay-study --output studies/stochastic-replay results --section ceilings --limit 5
```

## Fixed experiment

The [original archive](../../datasets/upstream-10000/README.md) contains 10000 admitted independent synthetic drops. The original
generation attempted 10025 paths; 25 failed the existing served-position bottom-contact criterion. This is an admitted synthetic
distribution, separate from live observations. The fixed whole-drop split is 5625 fitting, 1875 validation and 2500 outer-test drops.
That outer test was used by earlier architecture work, so these comparisons are exploratory.

Outcome-independent hashing selected 128 test parents. At five observed floor-depth crossings, each exact x/y/vx/vy/integration-step
snapshot receives 128 independently seeded future streams. The first 16 streams each receive first/second/third one-draw variants
when those targets exist. The retained workload contains 640 snapshots, 81920 base futures and 113597 actual native solver calls
including original verification, eligible interventions and controls. Solver-call count is a work proxy, not an independent sample count.

The committed measurement source is `e0a7ea8fa567367201fdcec85708464ee618d156`. Native source arithmetic, original served motion and
landing outcomes matched before resampling. All fits used `mps` and `torch.float32`, seeds 7, 19 and 43, 200 epochs, Adam at 0.02.
See the [complete protocol](../../docs/replay-studies.md), [pre-fit plan](data/study-plan.json) and
[frozen model list](data/frozen-models.json).

## Full-state fresh-future limits

| Observed depth | Plug-in accuracy estimate | Cross-fitted majority | Unbiased Brier floor |
| -------------- | ------------------------: | --------------------: | -------------------: |
| 10%            |                    58.22% |                56.55% |              0.24167 |
| 30%            |                    58.78% |                57.00% |              0.23903 |
| 50%            |                    62.58% |                61.27% |              0.22651 |
| 70%            |                    70.39% |                69.29% |              0.19524 |
| 90%            |                    91.82% |                91.72% |              0.05948 |

The accuracy plug-in is upward biased at finite replay count. At 90% depth its parent-bootstrap interval is 89.34%-94.05%, and the
Brier-floor interval is 0.04475-0.07391. The separate exact-binomial Monte Carlo envelopes for the finite retained cohort are
84.20%-95.80% accuracy and 0.03390-0.10814 Brier. These uncertainty layers answer different questions and are not combined into one interval.

The full state excludes original PRNG state and deliberately resamples future pin uniforms. These quantities describe that synthetic
conditional law; they do not establish a live-game or universal predictability ceiling. The known original complete seed would make
the original simulator deterministic.

The matched-future [predictability figure](future-predictability.png) compares each fixed observed-input model with those same 128
states and futures. At 90% depth, the position model's expected accuracy is 87.19%, expected Brier 0.10732 and excess Brier over the
unbiased full-state floor 0.04784. The excess interval is 0.02783-0.07339. It combines model/input limitations under this law; it is
not a fraction of errors attributed to randomness.

## Observed-input ablation

At 90% observed depth on all 2500 original test drops, with the three fixed initialization scores averaged within each parent:

| Model                               | Learned scalars | Accuracy |   Brier | Paired accuracy gain versus position                    |
| ----------------------------------- | --------------: | -------: | ------: | ------------------------------------------------------- |
| Position MLP                        |             781 |   88.21% | 0.10469 | Baseline                                                |
| Position plus observed velocity MLP |             845 |   87.89% | 0.10604 | -0.32 percentage points; 95% interval -0.654 to +0.027  |
| Causal temporal CNN                 |            1009 |   86.52% | 0.10934 | -1.693 percentage points; 95% interval -2.227 to -1.146 |

The paired velocity interval includes zero improvement. The temporal model performed worse under this fixed architecture and budget.
These results do not establish that velocity or temporal models are generally unhelpful. The models use the same whole training drops;
true mechanical velocities never enter their inputs. See [the observed-input figure](observed-input-ablation.png).

## One-contact sensitivity and controls

At 50% depth, changing the first future pin draw flipped 904/2016 eligible pairs (44.84%; parent-bootstrap interval 42.31%-47.20%).
The second and third draw flip rates were 44.69% and 42.99%. There were 2048 declared pairs for each target; unreachable draws remain
explicitly ineligible. Later matched contact indices visited the same physical pin only 15.39%, 17.28% and 18.78% of the time.
Matching later uniforms by index therefore does not hold the later physical contact path fixed.

All 640 same-state future-noise-off pairs and all 640 separate full-no-nudge continuation pairs agreed exactly. The deterministic
full-state controls have accuracy one and Brier floor zero. Noisy versus no-nudge same-launch sides differed for 56/128 parents.
Neither that difference nor a one-draw flip rate identifies the share of neural mistakes caused by noise.

See [contact sensitivity](contact-sensitivity.png), [noise-off controls](noise-off-controls.png) and the
[nested replay-budget diagnostics](replay-convergence.png).

## Velocity reconstruction and evidence

The [velocity figure](velocity-reconstruction.png) compares trailing-three-frame observed derivatives with exact native velocities
only after fitting freezes. At 90% depth, horizontal and vertical RMSE were 4.66 and 4.52 pixels/second. At 50% depth, horizontal
RMSE was 25.57 pixels/second, with one sampled parent having a pin reflection inside the derivative window.

The [report](data/study-report.json) retains all pointwise parent-bootstrap bands, separate Monte Carlo envelopes, contact support,
convergence prefixes and controls. The [mechanical receipts](data/mechanical-replays.json),
[original-test forecasts](data/test-forecasts.json), [validation forecasts](data/validation-forecasts.json) and portable models are
hash-bound to the plan. All six figures passed mechanical canvas-bounds checks.

The historical [preloaded velocity-model study](../pipeline-latency-velocity/README.md) uses the already frozen four-input model.
The separate [current-default latency study](../pipeline-latency/README.md) measures the promoted two-input position checkpoint.
Redraw these saved summaries without inference, fitting or simulation:

```bash
poetry run bouncemarket replay-study --output studies/stochastic-replay render --destination build/stochastic-redraw
```
