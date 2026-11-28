# Launch boundaries and finite-time sensitivity

`boundary-study` tests whether resolving initial-position boundaries improves probability forecasts under the same runtime allowance.
It compares four zero-weight strategies without training, collection, orders or changing the packaged model.

## The strategy split

| Refinement       | Single-path readout | Prior-mass readout |
| ---------------- | ------------------- | ------------------ |
| Uniform          | `uniform-single`    | `uniform-mass`     |
| Boundary-focused | `boundary-single`   | `boundary-mass`    |

Uniform refinement splits the widest unresolved launch cell. Boundary refinement prioritizes cells whose prefix-consistent probes have
opposite terminal sides, then prefix support and discrepancy. Every fourth split explores the widest cell. Both use the same published
240 Hz solver, a uniform 53-bit generator prior, initial rounded-launch bin, three interior probes, interval enclosures and numerical caps.
The existing `server-mesh` reference retains its original hybrid heuristic and formal-bound midpoint.

The single-path ablation chooses the lowest-x fully prefix-consistent landed probe. The mass readout weights each active cell's probes
by its original generator mass, rejects contradicted points from the approximate quadrature, and keeps unfinished compatible paths
as unknown. If compatible right weight is `r`, unknown weight is `u` and total compatible weight is `m`, the approximate range is
`[r/m, (r+u)/m]`; the issued readout is its midpoint. Missing support remains unavailable. Formal interval support is tracked separately:
finite probes cannot certify a whole cell or discard an interval because their labels agree or disagree. Paths remain separate throughout.

Each policy computes one posterior per budget/drop, then derives both readouts from it. Independent posteriors are used for each runtime
allowance, and work continues through increasing cutoffs. The offline comparison scores every common eligible drop, using `P(right)=0.5`
for missing or late readouts. Available-only scores and coverage remain descriptive additional columns. The live matrix adds four separate
arms, each with an independent 100-ms timed posterior and explicit abstentions when its readout is unavailable.

## Finite-time hybrid behavior

The [published solver](https://github.com/Minh-Anh/bouncemarket/blob/e62155467f5b45fc75ac37625268618169ffd6db/app.py#L278-L336)
applies gravity between contacts and discrete velocity corrections at pins, side walls and the divider. The study measures whether nearby
launches take different contact sequences and terminal sides during a finite drop. It does not need an asymptotic chaos classification.

Diagnostic plots sample initial x within the first rounded observation's exact generator-key interval and filter through a fixed observed
prefix. Only actual samples receive L/R labels. Contradicted or unlanded points remain explicit; unprobed intervals have no assigned side.
Each next zoom lies between the first adjacent prefix-consistent opposite-side pair. If none is sampled, the zoom stops. Zoom weights
remain relative to the original launch prior, so a visually balanced zoom never becomes a whole-prior probability estimate.

For a neighboring opposite-side pair, the study retains actual Euclidean separation over common published frames before either landing,
its ratio to initial separation, and the first different native-step/collider contact signature. Those are finite-time measurements under
the pinned dynamics, separate from a Lyapunov exponent, fractal dimension or proof of textbook chaos.

## Run the retained-data study

Use this existing checkout's locked environment and the retained necessity report with its adjacent `data/rounds/` directory.
From the repository root:

```bash
poetry sync
poetry run bouncemarket boundary-study --output studies/boundary-sensitivity run \
  --cohort-report studies/nn-necessity/data/necessity-report.json \
  --times 0.5 1 2 --budgets-ms 25 100 250 \
  --primary-seconds 1 --primary-ms 100 --seconds 300
```

The primary comparison is `boundary-mass` versus `uniform-mass` at 1 second and 100 ms per update, declared before replay. The same
20 test drops from the earlier study are reused retrospectively. They were already analyzed, so this is a strategy comparison on retained
evidence. Fresh untouched real drops are required for confirmation. Illustrations use the first three validation drops in retained order,
with a 0.5-second prefix, 65 evenly spaced points and at most four zoom levels. Each grid retains both bracketing endpoints;
midpoints between probe keys delimit their original-prior quadrature weights. Test outcomes never select illustrations or tune settings.

Common eligibility requires the cutoff plus the complete runtime allowance and 5-ms summary/quantum allowance to precede the
retrospective published-rule close. Measured late updates use the neutral fallback. Python scheduling is cooperative; actual elapsed
integration and readout cost is retained. Earlier updates are additional computation between the observation cutoffs. Bootstrap intervals
resample independent drops, with one Brier difference per drop at a given cutoff and budget. Other grid comparisons are exploratory.

Use a new output directory for each measured generation. Inputs, the declared specification and flushed observations survive an interrupted
run, which remains incomplete until a complete report exists. Rendering consumes saved measurements and never reruns timed forecasts.

## Inspect and render evidence

```bash
poetry run bouncemarket boundary-study --output studies/boundary-sensitivity status
poetry run bouncemarket boundary-study --output studies/boundary-sensitivity results
poetry run bouncemarket boundary-study --output studies/boundary-sensitivity render \
  --destination build/boundary-presentation
```

| Output                                    | Evidence                                                                                                 |
| ----------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `data/specification.json`, `data/rounds/` | Predeclared settings, earlier partition binding, source digests and exact copied whole-drop records.     |
| `data/observations.jsonl`                 | Flushed equal-budget posteriors, point weights, unknown mass, latency and retrospective eligibility.     |
| `data/boundary-report.json`               | Complete grid, per-drop evidence, paired effects, sampled zooms and pre-landing separation measurements. |
| `metrics.csv`                             | All four arms, runtime allowances, cutoffs, coverage and Brier denominators.                             |
| `runtime-brier.png`                       | Primary-cutoff Brier versus equal allowance, alongside actual measured runtime.                          |
| `launch-boundaries.png`                   | Sampled launch x to L/R, with validation-only nested zooms and original-prior mass labels.               |
| `finite-sensitivity.png`                  | Neighboring-path separation, amplification and first contact-signature differences.                      |
| `data/boundary-artifacts.json`            | Saved-report, render-source, cached-palette and output byte bindings.                                    |

Close eligibility is reconstructed retrospectively. Predictor inputs contain only the announced observed prefix, with future motion,
arrivals and settlement removed. These measurements establish neither live admission nor executable quotes, realized profit or
agreement between the pinned source and a different deployed solver.
