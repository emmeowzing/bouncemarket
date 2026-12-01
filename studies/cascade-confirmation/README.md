# Confirm the cascade on fresh drops

<!-- default-model-context start -->

Current default: position MLP, seed 19, SHA-256 `19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).
Earlier figures retain their original frozen models, cohorts and measurement dates.

<!-- default-model-context end -->

Does the frozen cascade improve probability error without reducing accuracy?

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Result](#result)
- [Prospective design](#prospective-design)
- [Evidence and reproduction](#evidence-and-reproduction)

<!-- mdformat-toc end -->

## Result

The frozen cascade improved the observed point estimates on 100 fresh eligible drops, but failed the predeclared uncertainty gate.
The frozen cascade became the earlier packaged default under the explicit `observed-accuracy` policy; the current checkpoint is documented above.

| Frozen model                     | Correct drops | Accuracy | Mean Brier error |
| -------------------------------- | ------------: | -------: | ---------------: |
| Exact packaged `2-32-1` baseline |        86/100 |      86% |         0.097221 |
| Selected `2-32-16-8-2-1` cascade |        88/100 |      88% |         0.091133 |

Mean paired Brier gain, baseline error minus cascade error, was **0.006088**. Its descriptive paired 95% percentile-bootstrap interval
was **[-0.020118, 0.028882]**. Accuracy passed the nondecreasing gate; the Brier interval crossed zero and failed the strictly positive
lower-endpoint gate. Normal collection completed all 100 eligible drops, with 54 left and 46 right outcomes and zero exclusions.

[Accuracy and Brier comparison](cascade-confirmation.png)

The original statistical gate remains failed. Subsequent default selection prioritizes the higher observed accuracy, 88 correct
drops versus 86, and preserves the full uncertainty result. Its observed Brier error was also lower. Selection changed neither
model's fitted weights nor any committed forecast. The previous default remains in [baseline.json](data/baseline.json).

## Prospective design

Both models froze before fresh acquisition. Cascade seed 7 was selected solely by the earlier reused validation Brier at 90% floor
depth, with seed order breaking ties. The reference was the exact shipped artifact.
Every fitted tensor stayed fixed. The candidate retained its original 16 training and five validation drops.

The saved plan fixed 100 eligible complete drops, at most 200 complete observations, a 3600-second overall allowance and one paired
forecast every 15 announced frames while betting was observed open. The score uses the last such forecast before each independent
complete result. Original development motion and identities, repeated fresh motion and missing open forecasts were excluded by design.
The interval resamples paired whole-drop loss differences with seed 7 and 2000 replicates. Interim scores never changed the target,
model selection or collection stopping rule. No fitting or orders occurred during this experiment.

The plan was recorded at `2026-11-30T02:27:33.376525+00:00`, using committed source
`0fe99f765fb53ef67ea5f8bfbca91b586596d955`. The supervised run completed normally with the same clean source revision and matching
artifact hashes. This single cohort leaves improvement uncertain; it establishes no future betting return.

## Evidence and reproduction

[Frozen plan](data/confirmation-plan.json), [baseline](data/baseline.json), [candidate](data/candidate.json),
[committed forecast journal](data/confirmation-events.jsonl), [raw public rounds](data/segment-001/),
[numerical result](data/confirmation-report.json) and [plot receipt](data/confirmation-plot-receipt.json) retain the complete experiment.

From the repository root after `poetry sync`, verify the retained result without collecting or predicting again:

```bash
poetry run bouncemarket architecture-study --output studies/cascade-confirmation confirmation-results
```

The [study guide](../../docs/architecture-studies.md#fresh-cascade-confirmation) describes fresh acquisition and guarded promotion.
The [earlier cascade study](../cascade-accuracy/README.md) remains exploratory reused-cohort evidence.

[All studies](../README.md)
