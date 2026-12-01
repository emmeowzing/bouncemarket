# Future randomness and causal inputs

`replay-study` separates a noisy simulator's conditional future distribution from the error of a fitted observed-input classifier.
It reuses the retained [10,000-drop archive](../datasets/upstream-10000/README.md), with whole-drop fitting, validation and outer-test
partitions. The outer test was used by earlier architecture studies, so these comparisons are exploratory.

## Run once from committed source

From the repository root, after `poetry sync`, source-cache verification and a clean source commit:

```bash
poetry run bouncemarket replay-study verify-engine --cases 8
poetry run bouncemarket --device mps replay-study --output build/stochastic-replay run \
  --dataset datasets/upstream-10000 --snapshot-drops 128 --replays 128 --contact-pairs 16 \
  --seeds 7 19 43 --epochs 200 --workers 4 --latency --latency-devices cpu mps --latency-frames 1000
```

Metal must be available with CPU fallback disabled. CPU remains the native mechanics backend. Select `--device cpu` and omit
`--latency` for a CPU-only study, or explicitly select available latency devices. No command fetches source, opens a game stream,
places an order. These research-run leaves do not change the packaged default.

The plan is saved before fitting. It fixes the original generation settings, source digests, whole-drop split, model definitions,
initializations, five checkpoints and all budgets. Selection of the 128 replay parents uses a hash of the independent test-drop
identity and study seed, without consulting outcomes or model scores. Four owned processes replay mechanics while the nine neural
fits execute. Every model artifact and its digest list freeze before any validation/test model forecast or counterfactual score.
Completed mechanical parents enter an exclusive, source-bound resumable cache. Cancellation preserves completed receipts and reaps
owned workers; a partial run has no completed-study report.

## Full-state future ensembles

At the first observed crossing of 10%, 30%, 50%, 70% and 90% of floor depth, retain exact mechanical x, y, vx, vy and integration step.
The fixed board and physical parameters complete the mechanical state. Future pseudo-random uniforms are deliberately resampled;
the original hidden PRNG state is excluded. With the original full seed retained, the pinned simulator is deterministic.

For each snapshot, let p be the probability of landing right under fresh future pin draws. The full-state binary Bayes accuracy is
`max(p, 1-p)` and its conditional optimal Brier score is `p(1-p)`. Mean these quantities across independent parent drops.
The plotted majority plug-in uses the observed right fraction and is upward biased at finite replay count. The Brier floor uses
`R/(R-1) * p_hat * (1-p_hat)`, which is unbiased under independent conditional Bernoulli futures. Finite estimates remain unclipped.

The replay-budget figure uses nested prefixes of the same saved futures. Symmetric split-half majority selection/scoring provides
a held-out diagnostic for plug-in optimism. These diagnostics are not additional independent cohorts.

Two uncertainty layers stay separate:

- Colored 95% percentile bands resample whole original parents, conditional on the fixed model fits and retained futures.
- Grey pointwise Monte Carlo envelopes transform exact conditional binomial intervals, with Bonferroni allocation across the
  stochastic states at that checkpoint, into envelopes for the finite retained-state mean. They do not supply population sampling
  coverage or joint coverage across depths/models. A source-proven absence of any future random pin reflection collapses a state's
  conditional interval; an all-success stochastic sample alone does not.

The exact interval API is documented by [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html).

## One-contact interventions and noise-off controls

For the first 16 base futures at every snapshot, change only the first, second or third future pin-reflection uniform. Every other
uniform remains paired by future contact index. A changed path can visit different physical pins, so the report separately records
later physical-pin alignment. A path that never reaches the selected draw remains in the eligibility denominator and is excluded
from the eligible-pair flip rate. Missing support remains unavailable rather than zero sensitivity.

Two repeated continuations disable all future nudges from each original noisy snapshot. A separate same-launch full no-nudge path
also receives two exact continuation checks per checkpoint. Their complete-state conditional control has accuracy one and Brier
floor zero. Side differences between noisy and no-nudge launches describe counterfactual sensitivity. Neither these differences nor
the one-contact flip rate identify what fraction of neural errors randomness caused. The controls do not establish a live-game ceiling.

## Matched causal input comparison

| Method                     | Input                                                       | Learned scalars | Fixed architecture                                                                    |
| -------------------------- | ----------------------------------------------------------- | --------------: | ------------------------------------------------------------------------------------- |
| Position MLP               | Observed x, y                                               |             781 | Tanh widths 32, 16, 8, 2; one logit                                                   |
| Position plus velocity MLP | Observed x, y, trailing-three-frame vx, vy                  |             845 | Same hidden widths and head                                                           |
| Temporal CNN               | Last 16 observed frames: x, y, relative seconds, valid mask |            1009 | Two causal 16-channel kernel-three convolutions, tanh, masked mean pooling, one logit |

All methods use Adam at 0.02, 200 epochs and fixed initializations 7, 19 and 43 on the same training drops and cutoffs. Causal left
padding preserves time direction; masked pooling allows the full retained observation window to affect the result. The
[PyTorch Conv1d contract](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv1d.html) defines the convolution axes.
True mechanical velocity appears only in the post-fit reconstruction diagnostic, never a learned input.

Original-outcome accuracy/Brier are scored on all 2500 outer-test parents. Paired gains compare richer inputs with position on those
same parents. A separate matched-future panel evaluates each model's fixed probability against the same 128 mechanical snapshots and
fresh future ensembles as the full-state estimates. Fixed initialization scores are averaged within each parent before resampling;
three fits and five frames do not multiply the independent-drop count.

Distributional forecasts have wider precedent, including
[Neural general circulation models for weather and climate](https://pmc.ncbi.nlm.nih.gov/articles/PMC11357988/).
That paper motivates probabilistic modeling generally; it provides no predictability bound for this game.

## Read and redraw retained evidence

```bash
poetry run bouncemarket replay-study --output build/stochastic-replay results --section ceilings --limit 5
poetry run bouncemarket replay-study --output build/stochastic-replay results --section paired_gains --limit 10
poetry run bouncemarket replay-study --output build/stochastic-replay snapshots --depth 0.5 --limit 3
poetry run bouncemarket replay-study --output build/stochastic-replay parameters --method temporal --model-seed 7 --limit 12
poetry run bouncemarket replay-study --output build/stochastic-replay render --destination build/stochastic-redraw
```

The report exposes `cache_scope`. Use it with `replay-study status --cache-scope SCOPE --limit 10` to inspect completed mechanical
receipts without refreshing or rerunning them. Queries verify saved plan, model and raw-evidence digests. Model tensors and raw future
arrays have separate bounded access paths; routine results contain summaries.

The six figures cover matched-future predictability, observed-input ablation, one-contact sensitivity, replay-budget convergence,
noise-off controls and causal velocity reconstruction. Raw outcomes, snapshots, contact eligibility/alignment, fixed models and
uncertainty summaries live under `data/`. Saved-only rendering produces `figures/` and a source/palette/artifact receipt.
The optional [latency study](latency-studies.md) preloads the packaged current default and uses the retained test observations.
`--latency-model PATH` selects an explicit alternative timing control. The original measured four-input control remains in
[its historical study](../studies/pipeline-latency-velocity/README.md); its original source selected velocity seed seven.

## Explicit default selection

Research runs freeze and compare every declared model without changing the default. The separate `promote` leaf selects a position
checkpoint solely by complete original-validation Brier across the declared depths, breaking exact ties by seed. It verifies original
training motion, preserves the prior model and a selection receipt, adds original fixed-validation metadata without changing tensors,
then atomically replaces only the expected baseline digest. It performs no fitting, collection or orders.

The [current promotion receipt](../studies/stochastic-replay/data/default-promotion.json) records the operator-requested seed-19 choice.
The reused synthetic outer test and absence of fresh live confirmation remain explicit. Use `replay-study promote --help` for its
required source and guard inputs. `default-plots` draws exact promoted weights, topology and original-test scores from saved evidence.
