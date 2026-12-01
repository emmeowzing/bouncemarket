# Live betting validation

These bounded public-game trials compare fixed command inputs against actual execution charges. The packaged position model
remained unchanged, learning was disabled, and the minimum spending target was zero. A development account was reused
without resets or replenishment. A separate fresh-account batch tested the selected three-share profile.

## Metric and scope

Net points per game is the sum of attributable settled payouts minus execution charges, divided by every observed settled
game, including no-trade games and partial motion captures. A winning share pays one point. Quoted cost is a decision input;
it does not replace the reconciled execution charge. Unknown acceptance, unsettled shares, missing costs or an incomplete
log prefix prevent a complete net-yield claim.

The late forecast metric scores the last observed open-market prediction for each complete captured drop. It uses a different
decision time from an actual purchase. A later correct forecast does not establish that a corresponding trade could have
executed at its earlier price.

The trials use signed source `c49a56dd816a845f81904d035c04f34d93dda612` and the packaged model. They compare parameter
bundles on successive games, so they do not isolate each parameter's causal effect. Orders within one game share its result.
The small samples do not establish a stable long-run profit or an optimal policy.

## Development evidence

All five development batches used 20 complete captures, at most 360 seconds, a zero spending target and no model updates. The settled-game
denominator also includes any observed partial capture. Price limits apply to the observed quote, not a server-enforced fill
cap. Each profile had a finite attempt and worst-case point budget.

| Batch | Timing | Minimum probability | Minimum edge | Maximum quote | Shares per game | Interval, seconds | Settled games | Accepted shares | Wins | Net points | Net per game |
| ----- | ------ | ------------------- | ------------ | ------------- | --------------- | ----------------- | ------------- | --------------- | ---- | ---------- | ------------ |
| A     | On     | 0.88                | 0.10         | 0.85          | 2               | 0.20              | 20            | 6               | 3    | -0.95      | -0.0475      |
| B     | On     | 0.75                | 0.25         | 0.65          | 3               | 0.25              | 21            | 4               | 0    | -1.45      | -0.0690      |
| C     | Off    | 0.65                | 0.10         | 0.60          | 3               | 0.20              | 21            | 18              | 11   | +2.25      | +0.1071      |
| D     | Off    | 0.65                | 0.10         | 0.60          | 6               | 0                 | 21            | 19              | 8    | -0.27      | -0.0129      |
| E     | Off    | 0.88                | 0.05         | 0.85          | 6               | 0                 | 20            | 12              | 8    | -1.45      | -0.0725      |

Batch E also required a minimum quote of 0.65; the other batches used zero. It reused the development account without a reset.
Batch D also had one explicitly rejected request. No batch had an unknown order outcome or unpriced settled share.
The higher share cap did not establish better returns. The requested range of 0.30-1.00 net points per game was not reached
in these development batches.

## Independent three-share check

Profile C was fixed before a separate 40-complete-capture batch on one fresh account. Its 41 observed economic settlements
include the initial partial capture. It accepted and settled 23 shares, won 5, spent 8.86 points and returned **-3.86 net
points**, or **-0.0941 points per settled game**. Every accepted charge was reconciled, with no unknown order outcome.
The last-open forecast accuracy was 95% over 40 complete captures, while the purchased shares won 21.7% of the time.

This check failed to reproduce the development gain and did not qualify that profile as profitable. The model's late
forecast accuracy did not establish its execution-time calibration or economic return.

## Query retained execution evidence

From an existing private session directory, run:

```bash
poetry run bouncemarket betting-results --input build/my-session
```

The command reads a bounded local event prefix, logs its activity on stderr and prints numerical JSON on stdout. It does not
contact the game or place orders. It includes the input SHA-256, all-game net return, accepted/rejected/unknown coverage,
purchase-time win rate, Brier score, minimum-target groups and the separate late-forecast metric. Round and account
identifiers are not exported. Use `--expected-sha256 DIGEST` to require an already retained receipt's exact input digest.
The root `--dataset-byte-budget` bounds input bytes; `--debug` enables diagnostic logging.

Keep the raw event log and encrypted account recovery key private. Public numerical summaries omit identifiers and raw
account payloads. Local cleanup does not erase published summaries or Git history.
