# Retained legacy synthetic input

This 1,000 Hz synthetic round belongs to the existing nine-pin study. Its original input and simulation metadata are retained here so
the motion and candidate-spin views can be refreshed with their saved calibration.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Provenance](#provenance)
- [Scope](#scope)

<!-- mdformat-toc end -->

## Provenance

The two JSON files were restored byte-for-byte from the repository's earlier
[source revision](https://github.com/emmeowzing/bouncemarket/tree/fcf9c39719384cc7241db6f77c1876de13091a4a/studies/synthetic/data/candidate-1000), before the raw synthetic cohort
was replaced during the canonical-board update. The original study's canonical input digest matches the strictly loaded restored round.
No trajectory or calibration was reconstructed from an image or fitted again.

- [Original round](round-synthetic-406f5408cedd-000000.json)
- [Original generator settings and round digest](simulation.json)
- [Original study report](../../study.json)

## Scope

This archived nine-pin example remains a synthetic model comparison. The current 90-pin candidate cohort is retained separately under
`studies/synthetic/data/candidate-1000/`. The legacy round contributes no new live observations or held-out forecast claims.
