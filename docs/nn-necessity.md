# Does learning improve a physics-based decision?

`necessity-study` tests the need for a neural network before adding model capacity. It compares the published physics step with
zero fitted weights, a single shared contact coefficient, and a small shared contact correction network. All methods see the same
held-out drops, causal cutoffs, adaptive launch prior and forecast compute allowance.

This is a bounded offline study of retained observations. It neither collects another live campaign nor places orders.
Its adaptive-search controls deliberately use zero future pin nudge. The active trajectory tracer separately uses the upstream
0.003-radian nudge. The learned contact laws below are experimental restitution corrections, not additional forces or the default classifier.

## The comparison

| Control                    | Fitted scalars | What changes                                                                      |
| -------------------------- | -------------: | --------------------------------------------------------------------------------- |
| Published physics          |              0 | The pinned 240 Hz step, gravity 400, restitution 0.85 and original contact order. |
| Shared contact calibration |              1 | One passive restitution offset, shared by every pin, wall, divider and step.      |
| Shared contact NN          |             17 | Two local speed inputs, four ReLU units and one bounded restitution residual.     |
| Supported material variant |             34 | Separate pin/wall networks, admitted only through independent inner validation.   |

The NN inputs are incoming normal speed and absolute tangent speed in the contact frame. The geometry supplies the normal;
there is no pin-index input, global-coordinate embedding, launch identity or timestep-specific connection. Weights are reused
across all paths, contacts and native steps. The residual changes normal restitution by at most 0.15, with the final coefficient
clipped to zero through one. Free flight and position correction retain the published equations. Zero-output weights reproduce
the published contact response exactly.

The [published step](https://github.com/Minh-Anh/bouncemarket/blob/e62155467f5b45fc75ac37625268618169ffd6db/app.py#L278-L336)
is the direct zero-weight control. [Graph Network-based Simulators](https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html)
motivate sharing local interactions across a physical system. This study implements a small residual contact law, rather than
the paper's full learned message-passing architecture.

## Where branching lives

```mermaid
flowchart LR
    A[Retained independent drops] --> B[Whole-drop train / validation / test split]
    B --> C[Development-only shared contact fit]
    C --> D[Frozen 0 / 1 / 17 weight controls]
    B --> E[Held-out causal frame prefixes]
    D --> F[Adaptive launch cells and separate paths]
    E -->|Condition and prune support| F
    F --> G[Resolved left mass]
    F --> H[Resolved right mass]
    F --> I[Unresolved mass carried forward]
    G --> J[Conditional probability bounds]
    H --> J
    I --> J
    J --> K[Bounded-time forecast and call or abstention]
```

A plausible grazing path and a plausible missed-contact path remain separate. New frames reject supported contradictions and
renormalize the remaining prior mass. Agreeing numerical probes never establish that an entire interval follows the same path.
For normalized resolved-right mass `r` and unresolved mass `u`, the conditional right probability is bounded by `[r, r + u]`.
Sampled landing clusters are diagnostics; the probability readout never averages trajectories into a path no ball took.

The point and interval integrators retain unfinished work across forecast calls. A landing is absorbing. The mesh checks an explicit
monotonic deadline between small native-step quanta, returns its current bounds and carries unfinished cells into the next update.
The default target is 100 ms per method and update, with a predeclared 5 ms quantum/summary allowance. Actual elapsed time and
deadline misses are retained. Cooperative Python scheduling is not a hard real-time guarantee; late forecasts abstain.

## Fit and evaluate independent drops

Partitioning happens before extracting contact observations. One quarter of complete independent drops is reserved for outer testing;
the remaining development drops receive a further whole-drop training/validation split. Motion hashes prevent a renamed copy of
the same drop from entering another partition. Synthetic controls must be explicitly admitted and remain separate from real data.

The contact fit uses isolated, geometry-supported pre/post-contact estimates. Observations with overlapping contact candidates,
unsupported normal ratios or insufficient incoming speed are excluded. Each development drop has equal aggregate fitting weight.
These finite-frame ratios have one-frame timing uncertainty and can absorb quantization, gravity and normal-estimation error;
they do not identify the original hidden pin-direction draws.

The shared NN uses CPU float64, Adam at learning rate 0.01, weight decay 0.0001 and 200 iterations by default. Its output starts at zero.
The network architecture and residual limits stay fixed throughout this ablation. Every resolved setting and final weight is retained.

A pin/wall split requires at least ten training contacts for each material and at least three independent validation drops containing
each material. The paired per-drop validation residual improvement must have a positive bootstrap interval. Otherwise one shared
network remains selected. After that selection, the scalar control and selected NN are refitted on all development contacts and frozen
before any outer-test forecast is computed. Outer-test local residuals are reported separately and never feed back into fitting.

## Run the study

Use this checkout's locked Poetry environment and retained round JSON files. No observer credential or network access is needed.
From the repository root, this small example uses the saved development cohort:

```bash
poetry sync
poetry run bouncemarket necessity-study --output studies/nn-necessity-example run \
  --dataset studies/development/data/2026-11-28 \
  --times 1 2 3 4 --primary-seconds 3 --forecast-ms 100 \
  --cost 0.5 --minimum-edge 0.02 --epochs 200 --seconds 300
```

A small dataset can produce a useful report while leaving neural necessity unestablished. The default conclusion requires at least
20 matched independent outer-test drops at the primary cutoff. Repeat `--dataset` to combine additional complete retained cohorts;
identical motion is deduplicated before splitting. The root `--dataset-byte-budget` supplies the aggregate input limit.

For the retained development, live-comparison and staged cohorts, the following Bash command selects all existing real round directories:

```bash
datasets=(
  --dataset studies/development/data/2026-11-28
  --dataset studies/live-comparison/data/2026-11-28
)
for directory in studies/staged-live-50/data/2026-11-28/stage-*/rounds; do
  datasets+=(--dataset "$directory")
done
poetry run bouncemarket necessity-study --output studies/nn-necessity run \
  "${datasets[@]}" --times 1 2 3 4 --primary-seconds 3 \
  --forecast-ms 100 --cost 0.5 --minimum-edge 0.02 --epochs 200 --seconds 300
```

Use a new output directory for each measured generation. A total-budget failure retains copied inputs, frozen controls when available,
and flushed partial observations. It does not publish a complete comparison. Restart explicitly into a new generation with the desired
budget; partial generations are never silently merged. The full 1,000/100-drop matrix campaign is a separate workflow.

## Read and restyle saved results

These commands inspect local evidence without fitting, collecting or numerically replaying trajectories:

```bash
poetry run bouncemarket necessity-study --output studies/nn-necessity status
poetry run bouncemarket necessity-study --output studies/nn-necessity results
poetry run bouncemarket necessity-study --output studies/nn-necessity results --method-prefix contact-nn
poetry run bouncemarket necessity-study --output studies/nn-necessity render \
  --destination build/nn-necessity-presentation
```

| Output                                         | Evidence                                                                                                                  |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `data/specification.json`, `data/rounds/`      | Predeclared settings, runtime versions/source hashes, exact source copies and whole-drop partitions.                      |
| `data/frozen-controls.json`                    | Candidate/final weights, fitting contacts and the material-selection evidence frozen before outer testing.                |
| `data/observations.jsonl`                      | Flushed shared-cutoff forecasts, intervals, unresolved mass, compute time and hypothetical calls, including partial work. |
| `data/necessity-report.json`                   | Complete source bindings, all observations, coverage, scores, paired comparisons and the bounded conclusion.              |
| `decision-value.png`                           | Primary-cutoff Brier error and hypothetical utility beside actual parameter counts and scored drop counts.                |
| `paired-gains.png`                             | Same-drop NN improvements against both non-neural controls, with per-cutoff paired intervals.                             |
| `uncertainty-budget.png`                       | Unresolved mass, on-time forecast coverage and actual forecast-call p95.                                                  |
| `contact-residuals.png`                        | Inner-validation and outer-test local residual error, kept separate from decision value.                                  |
| `metrics.csv`, `data/necessity-artifacts.json` | Every score row plus exact artifact, saved-report, source and cached-palette bindings.                                    |

Presentation-only exports copy the report and figures; the original study retains raw drops. They preserve measured forecasts and timing
rather than rerunning a time-budgeted algorithm just to change styling.

## Interpret the decision evidence

The primary cutoff is declared before fitting. A hypothetical right call needs its lower probability bound to exceed the declared cost
plus the minimum edge; a left call uses `1 - upper`. Unresolved or inconsistent support and late forecasts abstain. No missing probability
is forced to zero or one. Utility assumes a one-unit binary payout and the declared fixed cost, with zero utility for abstention.

The report shows Brier error, midpoint categorical accuracy, bound width, unresolved mass, call coverage, call accuracy and utility per
eligible drop. It compares the NN with both non-neural controls using matched independent-drop differences. Repeated contacts, paths,
frames and time cutoffs do not increase the independent denominator. Intervals at secondary cutoffs are exploratory.

The study reports evidence of a neural gain only when the predeclared primary cutoff has sufficient common-drop coverage and positive
paired intervals for both Brier improvement and hypothetical utility against both simpler controls. A local residual improvement alone
does not satisfy that criterion. If every method abstains while mass remains unresolved, the result identifies a compute/uncertainty
limit, rather than establishing that more neural weights are required.

All forecasts are retrospective causal-prefix replays. Market-open eligibility is reconstructed from the published close rule,
using the recorded crossing only to label eligibility; predictor inputs contain neither future motion nor settlement. These records
do not establish actual live admission, current quotes, executable latency, realized profit or probability calibration under a different
deployed solver. A positive exploratory result needs a new untouched real confirmation cohort before changing the default decision policy.
