# Within-round bet timing

`auto-bet --time-bets` chooses when to buy within the current drop. The command's probability, edge, price and cooldown
settings stay fixed. It compares an eligible share now with waiting for a higher-confidence observation along conditional
physical continuations, using the same resident position-only outcome NN.

`--tune-policy` is a compatibility alias for `--time-bets`. The earlier filter-learning worker is no longer started by
`auto-bet`; its [offline objective and retained study](runtime-tuner.md) remain available. Timing is off by default.

## Run with the existing observer

From the checkout root with `poetry sync` completed and the existing observer available through `BOUNCEMARKET_PLAYER_ID`
or `--player-key`, this bounded dry run creates no orders or account:

```bash
poetry run bouncemarket --device cpu auto-bet \
    --base-url https://bouncemarket.minhanhday.com \
    --reuse-player --dry-run --time-bets \
    --min-win-probability 0.88 --min-edge 0.01 \
    --shares-per-round 20 \
    --max-shares 60 --max-points 60 --rounds 3 --seconds 180 \
    --output build/timed-dry-run
```

Select a new output directory. Removing `--dry-run` permits live orders under the explicit limits. Each request buys one
share and consumes a full point of worst-case authorization. `--live-learn` remains independent: it scores settlement before
training and adopts an improved outcome model only at a new drop. `--reuse-player` preserves the selected existing observer.

Performance comparisons use the zero spending-minimum default. A positive `--min-points-per-round` requests purchases even
below the probability or edge filters, including negative modeled edge, and can leave the run with greater losses.

Timing requires CPU coordination and a position-only checkpoint. Unsupported model features fail before account initialization.
INFO reports timing transitions, purchases and settlements. Root `--debug` adds conditional estimates and work diagnostics.
The private session's `automation-events.jsonl` retains separate `timing_decision` records and current-probability order evidence.

## Decision and data flow

```mermaid
flowchart TD
    Current["Observed prefix at announced frame<br/>Current NN confidence and actual executable quotes"] --> Gates{"Current side passes fixed filters<br/>or explicit unmet spending minimum?"}
    Gates -->|No| Wait["Wait for a fresh public observation"]
    Gates -->|Yes| Continue["Sample bounded physical continuations<br/>Last three measured positions plus independent pin nudges"]
    Continue --> Open["Exclude modeled close and later states<br/>Retain unfinished members and unknown tails"]
    Open --> NN["Same resident NN on rounded projected positions<br/>Current quotes and funds held fixed for comparison"]
    NN --> Rules["Score first-threshold-crossing rules<br/>Closed missed window contributes zero"]
    Rules --> Guard{"Modeled close within guard?"}
    Guard -->|Yes| Buy["Continue current purchase checks<br/>Fresh frame, actual cash, cooldown and all caps"]
    Guard -->|No| Better{"Current confidence plus margin reaches<br/>every candidate's upper waiting value?"}
    Better -->|No| Wait
    Better -->|Yes| Buy
```

The current share is the highest-confidence qualifying side, with edge and then right breaking ties. Without timing,
the normal buyer continues to prefer the highest quoted edge. An unmet `--min-points-per-round` target permits bypassing
probability and edge filters at the selected opportunity or close guard. It never bypasses price, cash, cooldown, freshness,
attempt limits or refusal handling. Real target progress uses reconciled execution charges; unknown charges pause forcing.
See [minimum-spending ownership](auto-bet.md#minimum-spending-per-round).

For each projected path, a candidate rule stops at its **first** eligible observation whose confidence reaches a preselected
threshold. Its value is that stopped model confidence, or zero if the modeled market closes without reaching it. An unfinished
non-crossing path contributes zero to the lower estimate and one to the upper estimate. Every requested member keeps equal weight.
The search includes thresholds below the current confidence: a rule's expected overshoot can improve on buying now even if
its threshold is lower. The controller keeps the largest upper value across every candidate rule. A current opportunity
must reach that upper value within `minimum_gain`, or the close guard must fire, before a new buy decision is issued.
Unknown continuation value therefore delays a purchase instead of treating an unfinished path as evidence that now is best.
These ranges describe unresolved simulation work; they are not statistical confidence intervals or calibrated bounds on the real outcome.

For example, with future confidences `(0.91, 0.99)` and `(0.70, 0.91)`, a 0.90 threshold stops at 0.91 on both paths.
Its mean is 0.91, rather than the 0.95 mean of their hindsight maxima. The selected threshold can be executed on later actual
observations. Replanning uses each new measured prefix; it never consumes the real future path or settlement result.

## Bounded conditional projections

The physical ensemble uses the public 60 Hz observation cadence. It jitters each of the last three measured positions uniformly within half a tenth-pixel bin before
backward differentiation. It then uses the reviewed upstream 240 Hz solver with gravity 400, restitution 0.85 and independent
0.003-radian pin-direction nudges. This is an explicit approximate state-uncertainty model, not a calibrated posterior.
The source model and current NN weights are unchanged.

The upstream market closes 12 published 60 Hz frames before the last-row crossing. Only earlier projected observations are
eligible. If the crossing has not been reached within budget, the corresponding trailing 0.2 seconds are withheld and the
remaining tail stays unresolved. Simulations advance in round-robin quanta so exhausted or unfavorable paths cannot disappear.

The defaults use eight members, at most 4096 shared native steps, a 360-frame per-member horizon and a 0.02-second physical
work budget. The time check occurs between 64-step quanta; setup, NN inference and decision overhead prevent a hard latency
guarantee. Normally the plan refreshes every six fresh frames. Changed quotes, funds, minimum-spending state or model revision,
or a material confidence decrease after a buy decision, trigger earlier replanning. An observed threshold crossing can permit
a cached purchase only after unresolved alternatives cannot improve materially on the selected rule's resolved value.
The estimated 0.25-second close guard can also permit a purchase between projections.

## Configuration

`--timing-config PATH` reads a regular JSON file no larger than 64 KiB. Omitted values use these defaults:

```json
{
  "projection": {
    "members": 8,
    "horizon_frames": 360,
    "native_steps": 4096,
    "seconds": 0.02,
    "seed": 19
  },
  "decision": {
    "minimum_gain": 0.005,
    "threshold_step": 0.01,
    "close_guard_seconds": 0.25,
    "replan_frames": 6
  }
}
```

`--tuner-config` aliases this new input. Legacy `objective`/`search` files are rejected and left unchanged; create a new timing
file instead. Unknown fields, numeric strings and invalid bounds fail during local startup. Purchase caps and filters remain
CLI-owned and cannot be set through this file.

## Evidence and limits

`timing_decision` records the current confidence, chosen threshold, waiting range, all-candidate continuation upper value,
threshold activation, known peak range, close estimate, member
counts and actual physical work. Each record identifies the projection frame and whether it reuses earlier work. The peak is
a hindsight diagnostic within the sampled continuations. It is never substituted
for a causal waiting value or the actual current probability on an order.

The objective concerns modeled win confidence for the next share. Future quotes and cash are held at their current values
inside the projection, then actual values are rechecked on the next decision. This does not optimize net points, solve the
whole multi-share allocation, guarantee the true future maximum, or establish improved live returns. Close estimates depend
on reconstructed state, and transport delay can still lead to a refusal. Existing reservations and no-retry rules apply.

The stop-versus-continuation comparison follows the optimal-stopping formulation in
[Becker, Cheridito and Jentzen, Deep Optimal Stopping](https://www.jmlr.org/papers/v20/18-232.html).
This implementation is an approximate finite-ensemble search over threshold rules, with no claim of globally optimal stopping.
