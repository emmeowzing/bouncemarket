# Default auto-bet architecture

`auto-bet` uses the packaged **position-only outcome classifier** unless `--model` selects another artifact.
The default predicts the final left/right result directly from the ball's current normalized position.
With timing disabled, contact reconstruction, velocity estimation and forward physics simulation stay outside the default decision path.
Explicit `--time-bets` adds conditional physical continuations for choosing when to buy; the outcome classifier and its inputs stay the same.
Live training is off unless `--live-learn` is supplied.

With the locked environment and an existing encrypted `.config/local/observer.gpg`, run `poetry run bouncemarket auto-bet`.
An explicit `--player-key`, `BOUNCEMARKET_PLAYER_KEY` or `BOUNCEMARKET_PLAYER_ID` retains its established precedence over that
local fallback. The command defaults to the public game, 20 complete captures, 60 attempts and 60 worst-case reserved points,
with a unique private output directory under `build/`. A separate `--seconds` limit remains optional. Every setting is overridable.
The [live comparisons](live-betting-validation.md) did not establish the requested profitable profile.

This guide describes the Python CLI's `auto-bet` command. The manual research workflow's `bet` mode uses the same packaged
model through a separate collection/order implementation;
see [manual research CI](research-ci.md). Interactive `play` and explicit `buy` place user-selected orders.

## Exactly which model is the default?

| Component          | Packaged default                                                                                                        |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| Artifact           | [`pkg/bouncemarket/assets/default-model.json`](../pkg/bouncemarket/assets/default-model.json), portable JSON version 3. |
| Method             | Supervised binary outcome classification, using position features.                                                      |
| Inputs             | Two float32 values: `x / board.width`, `y / board.height` at the announced frame.                                       |
| Hidden layers      | Four tanh layers with 32, 16, 8 and 2 units.                                                                            |
| Output             | One linear logit, followed by sigmoid to produce `p = P(right)`; `P(left) = 1 - p`.                                     |
| Size               | 781 learned weights and biases, including the two-input layer and one-logit head.                                       |
| Training           | Seed 19, 200 epochs on Metal in float32, Adam at learning rate 0.02, binary cross entropy with logits.                  |
| Retained split     | 5625 synthetic training drops, 1875 fixed validation drops and 2500 outer-test drops; whole-drop partitions.            |
| Inference device   | CPU unless root `--device` or `BOUNCEMARKET_DEVICE` explicitly selects another backend.                                 |
| Adaptation         | Frozen for the run by default. Settlements update metrics, not weights.                                                 |
| Probability bounds | A point probability only; no contact-support interval or calibrated confidence bound is supplied.                       |

The saved feature contract is `causal-prefix-polynomial-v2` with `kind: position` and `window: 3`.
For this feature kind, extraction returns x/y immediately: the window does not add velocity, acceleration, or smoothing.
The collector still requires three consecutive positions ending at the announced frame before invoking the prediction callback.
Thus an early frame can be buffered without a forecast even though the NN itself only consumes the current position.

The [model loader](../pkg/bouncemarket/learning/artifacts.py) reads the saved version-three network specification.
Legacy version-one/two artifacts retain their original 32-unit tanh architecture. The default artifact SHA-256 is
`19d7ffd820fa9ba2876bc74d2052f8f670bd9021d689fa7f6e8fd25f98bccb08`.
It retains the exact seed-19 position weights from the [future-randomness input study](../studies/stochastic-replay/README.md),
with original validation metadata added for later live-learning compatibility. The three position seeds were ranked solely by
mean Brier across the five declared validation depths, with seed as the tie-breaker. Seed 19 scored 0.21141752 on that criterion.
Its own already-examined synthetic outer test scored 88.24% accuracy and Brier 0.10448506 at 90% depth.
The 88.21% study figure averages all three position seeds.

The original archive admits 10000 synthetic paths after excluding 25 generation attempts under the existing bottom-contact rule.
The outer test had been used in earlier architecture work, and the operator-requested promotion initially had no fresh live
confirmation or betting-return trial. The later [bounded betting trials](live-betting-validation.md) retain their negative
confirmation result. The prior model and selection inputs are retained in the
[promotion receipt](../studies/stochastic-replay/data/default-promotion.json).
The [earlier 100-drop live comparison](../studies/cascade-confirmation/README.md) belongs to the previous checkpoint.
Training uses five prefixes near 10%, 25%, 50%, 75% and 90% of each training drop's duration; reported test depths are floor crossings.
See the [exact current weights and plots](../studies/default-model/README.md) and [executed GPU tensor operations](gpu-kernels.md).

See [neural losses and selection criteria](model-objectives.md) for the cross-entropy training equation, Brier score,
accuracy gate, symbol definitions and the separate physical and economic objectives.

## From a stream update to a forecast

The diagram follows one validated public game update. Account events update numerical cash/holdings separately.
The [round tracker](../pkg/bouncemarket/game/tracking.py) keeps each reset independent; buffered future positions never enter
the announced frame's features. Invalid protocol data or conflicting repeated positions stop collection with an error.
One update can contain multiple buffered positions. The callback evaluates its announced cutoff once; it does not replay a buying
decision for every buffered historical frame. Duplicate cutoffs cannot authorize another purchase after an attempt at that frame.
A missing launch transition does not itself block inference or buying once the three-frame gate passes; it does exclude the
finished trajectory from complete-round research scoring and training.

```mermaid
flowchart TD
    Update["Validated public game update"] --> Track["Track this drop's positions and receipt time"]
    Track --> Falling{"Dropping update?"}
    Falling -->|No| Result{"New settlement result?"}
    Result -->|No| Wait["Wait for another update"]
    Result -->|Yes| Settle["Save round and process settlement<br/>See outcome lifecycle below"]
    Falling -->|Yes| Ready{"Announced frame f exists<br/>and f-2, f-1, f are present?"}
    Ready -->|No| Buffer["Retain motion; no frame forecast or purchase"]
    Ready -->|Yes| Position["Read only measured position at f<br/>Normalize x by width and y by height"]
    Position --> Hidden["Position NN: 2 inputs<br/>32, 16, 8, 2 tanh hidden layers"]
    Hidden --> Probability["1 logit then sigmoid<br/>p = P(right), P(left) = 1-p"]
    Probability --> Record["Commit quote_forecast<br/>p, quotes, market status, model hash"]
    Record --> Metrics["If open and newer: retain forecast<br/>for this drop's later accuracy score"]
    Metrics --> Buyer["Evaluate purchase decision<br/>See decision tree below"]
```

The [market recorder](../pkg/bouncemarket/studies/live/market.py) runs before the buyer, including while betting is closed or
the purchase budget is exhausted. Its `pick` field only asks whether either side has positive quoted edge. It does not apply
the buyer's minimum edge, price/probability filters, cash, cooldown, or attempt limits. A recorded `pick` therefore does not mean
an order was placed. For the default NN, recorder and buyer call the same fixed predictor separately with the same frame cutoff;
they do not share a mutable prediction result or consult settlement truth.

## Per-frame purchase decision tree

The [buyer](../pkg/bouncemarket/game/automation.py) evaluates these checks in order. A wait/hold returns from this callback;
it leaves the stream running. Reaching the share/point cap prevents further orders but does not itself terminate collection.
The run ends at its complete-round target, time/event budget, cancellation, or propagated error.

```mermaid
flowchart TD
    Frame["Admitted frame after forecast recording"] --> Open{"Dropping, betting open,<br/>and one-share costs supplied?"}
    Open -->|No| Wait["No order on this update"]
    Open -->|Yes| Account{"Live mode has an initial<br/>numerical account snapshot?"}
    Account -->|No| Wait
    Account -->|Yes or dry-run| Known{"Earlier attempt in this drop<br/>failed or has unknown acceptance?"}
    Known -->|Yes| Wait
    Known -->|No| RoundCap{"Below per-drop attempt cap<br/>and newer than last attempt frame?"}
    RoundCap -->|No| Wait
    RoundCap -->|Yes| RunCap{"Next attempt fits both<br/>run share cap and point cap?"}
    RunCap -->|No| Wait
    RunCap -->|Yes| Costs{"Both quoted costs finite<br/>and between 0 and 1?"}
    Costs -->|No| Error["Stop with error; no new attempt reserved"]
    Costs -->|Yes| Predict["Evaluate fixed default position NN<br/>at this same announced frame"]
    Predict --> Valid{"p finite and between 0 and 1?"}
    Valid -->|No| Error
    Valid -->|Yes| Edges["Left: qL=1-p, edgeL=qL-costL<br/>Right: qR=p, edgeR=qR-costR"]
    Edges --> Minimum{"Known spending remains below<br/>a positive min-points-per-round target?"}
    Minimum -->|Yes| Forced{"Any side within price limits<br/>and observed available cash?"}
    Forced -->|No| Wait
    Forced -->|Yes| Likely["Choose most likely eligible side<br/>Then edge and right break ties"]
    Minimum -->|No| Qualify{"At least one side passes all:<br/>edge >= min-edge<br/>min-share-price <= cost <= max-share-price<br/>q >= min-win-probability<br/>cost <= observed live cash?"}
    Qualify -->|No| Wait
    Qualify -->|Yes| Choose["Choose eligible side<br/>Highest edge normally; highest confidence with time-bets"]
    Choose --> Timing{"Timing disabled<br/>or conditional timing says buy now?"}
    Likely --> Timing
    Timing -->|No| Wait
    Timing -->|Yes| Cooldown{"Cooldown elapsed since<br/>last purchase finished?"}
    Cooldown -->|No| Wait
    Cooldown -->|Yes| Reserve["Reserve one attempt and one full point<br/>Record model hash and decision-time quote"]
    Reserve --> Mode{"Dry-run?"}
    Mode -->|Yes| Paper["Commit one hypothetical share<br/>at observed quote; no order request"]
    Mode -->|No| Send["Submit exactly one buy request<br/>See outcome lifecycle below"]
```

For a default one-point winning payout, `edge = modeled win probability - quoted one-share cost` is modeled net value per share.
Without `--time-bets`, the chosen side can differ from the most likely outcome: a cheaper side can have the larger qualifying edge.
Timing instead prefers the highest-confidence qualifying side, with edge then right breaking ties.
Displayed marginal market prices are recorded for context; the filters use executable one-share **costs**.
Cash is an observed snapshot, and the quote can change before the server processes the request.
`--min-share-price` and `--max-share-price` filter the observed one-share quote. They do not constrain the server's final charge.

| Control                                     | CLI default       | Effect                                                                                                                                 |
| ------------------------------------------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `--max-shares`, `--max-points`              | `60`, `60`        | Before an attempt, `attempts < max_shares` and `attempts + 1 <= max_points` must hold.                                                 |
| `--shares-per-round`                        | `1`               | One attempted share per drop, including a failed or unknown request.                                                                   |
| `--min-points-per-round`                    | `0` points        | Optional spending target; bypasses probability/edge filters until met, while all price, cash, timing and attempt limits remain active. |
| `--bet-interval`                            | `0` seconds       | No additional cooldown. When positive, timing is checked after inference and starts again after purchase completion.                   |
| `--min-edge`                                | `0.05`            | Each side needs at least 0.05 modeled points of quoted edge.                                                                           |
| `--max-share-price`                         | `1` point         | Chosen side's observed cost must be at or below the ceiling.                                                                           |
| `--min-share-price`                         | `0` points        | Chosen side's observed one-share cost must meet this floor; it cannot exceed the configured ceiling.                                   |
| `--min-win-probability`                     | `0`               | No additional probability floor beyond the positive edge requirement.                                                                  |
| `--dry-run`                                 | Off               | Live orders are enabled by invoking this explicitly bounded command.                                                                   |
| `--time-bets`, `--tune-policy`              | Off               | Time purchases within each drop using conditional continuations; probability and edge filters stay fixed.                              |
| `--rounds`, `--seconds`                     | `20`, no deadline | Stop after the complete-round target; an explicit `--seconds` adds an overall time limit.                                              |
| `--live-learn`, `--fresh-player`, `--plots` | Off               | Training, fresh named accounts, and background PNG exports require explicit flags.                                                     |

For a synthetic quote example, with `p = 0.80`, left cost `0.10`, and right cost `0.60`, the edges are `0.10` left and `0.20` right.
Both pass the default filters if cash and attempt limits permit, so the buyer selects right. If the right quote becomes `0.78`,
its edge falls to `0.02`, so only left qualifies and the buyer selects left despite right remaining the more likely outcome.

### Minimum spending per round

Add `--min-points-per-round 1 --shares-per-round 20` to target at least one game point of spending in each drop.
While the target is unmet, fresh open-market frames select the most likely side within the current price limits and observed cash.
The normal minimum-probability and minimum-edge tests resume once the target is met. The target is fixed for the invocation;
`--time-bets` cannot change it. With timing enabled, the target follows the same selected opportunity or close-guard decision;
it can bypass probability/edge filters at that point while preserving price, cash, cooldown and attempt limits.

Live progress counts only this invocation's reconciled execution charges. Decision-time quotes and rejected requests do not count
as actual spending. If an accepted charge cannot be attributed, forced spending pauses and normal qualification remains available.
Dry-run uses hypothetical quoted spending and never places orders.

Each request still buys exactly one share, so the last fill can overshoot the target. Closed markets, unavailable forecasts,
price limits, funds, cooldowns and share/point caps can prevent completion. The target cannot exceed `--shares-per-round`, since
one share costs at most one point. Every settled drop records `minimum_spending_result` and logs the target, spending, completion
status and attempt count, including drops with no purchases. Unknown execution spending remains explicitly unavailable.

## Order acceptance and final outcomes

An attempted order, a confirmed acceptance, a settled win/loss, and an account balance change are separate facts.
Every attempt reserves one full point before transport, regardless of the quote. Reservations are cumulative run limits;
settlement does not replenish them. The default per-drop cap prevents another attempt after the first reservation.

```mermaid
flowchart TD
    Send["One live buy request"] --> Reply{"Response outcome?"}
    Reply -->|Non-timeout 4xx refusal| Rejected["Record order_rejected<br/>Keep reservation; block this drop"]
    Rejected --> Recover{"409 conflict, or recognized<br/>400 market/funds refusal?"}
    Recover -->|Yes| Continue["Continue observations and settlements<br/>Only a later drop can authorize another buy"]
    Recover -->|No| Stop["Propagate unhandled refusal<br/>No automatic retry"]
    Reply -->|Timeout, 5xx, redirect, or lost response| Unknown["Record failed_or_unknown<br/>Keep reservation; stop<br/>No automatic retry"]
    Reply -->|Confirmed acceptance| Accepted["Record accepted order<br/>Reconcile charge when account evidence agrees"]
    Paper["Hypothetical share at observed quote"] --> Await["Await newly published market result"]
    Accepted --> Await
    Await --> Seen{"Result observed before session ends?"}
    Seen -->|No| Pending["Keep accepted or hypothetical share unsettled"]
    Seen -->|Yes| Match{"Purchased side matches result?"}
    Match -->|Yes| Win["Win: one-point payout<br/>Net = 1 - attributable cost"]
    Match -->|No| Loss["Loss: zero payout<br/>Net = -attributable cost"]
```

The market can change after an open quote was received. A confirmed HTTP 409 conflict, or an HTTP 400 response whose exact recognized
reason is a closed market or insufficient points, holds the rest of that drop and lets collection, training and earlier accepted-share
settlements continue. The request is never resubmitted. A later independent drop still needs a fresh qualifying observation, available
cash, completion-time cooldown and both remaining budgets. The rejected attempt consumes its full reservation.

Other refusals, including authentication errors, unrecognized HTTP 400 responses and rate limits, remain terminal. HTTP 408,
server errors, redirects and lost responses retain unknown acceptance and stop the run. Numerical summaries separately report
`rejected_orders` and `unknown_orders`; the compatible `failed_or_unknown_orders` field remains their combined count.
Older stored summaries without the new split leave it unavailable.

Diagnostics retain the HTTP status and only a fixed reason category. Rejected bodies are read up to 4096 bytes, and arbitrary text,
names, credentials and extra fields are discarded. The original generic error omitted both status and reason, so earlier failures
cannot be retrospectively classified from that message. HTTP conflict semantics follow [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html#name-409-conflict).

Live execution costs are attributed only when the one-share holdings, spending, and cash evidence agree.
Otherwise the win/loss is still known after settlement but execution net remains unavailable. Dry-run net uses the observed quote
and excludes market impact. Account cash change is reported separately because it can include open exposure and other account activity.
An observed result can settle a bet even if missing launch/motion evidence makes that drop unsuitable for research scoring.

Model accuracy uses one **last observed open-market forecast per complete non-training drop**, classifying right when `p >= 0.5`.
Bet win rate counts the actual purchased shares at their earlier decision frames. These can differ, especially when multiple shares
are allowed or the selected side differs from the most likely outcome. A later correct forecast does not rewrite an earlier losing bet.
See [session metrics](research.md#live-session-metrics-and-plots) for cost coverage and plot definitions.

## Explicit alternatives to the default

| Selection                     | What changes                                                                                                                                                                                                               |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--model another-neural.json` | Loads that artifact's saved feature contract and network. It can use velocity or acceleration instead of the packaged position-only inputs.                                                                                |
| `--model hybrid-contact.json` | Selects the [native contact-hypothesis pipeline](hybrid-contact.md), with its saved contact law, finite state support, calibration and runtime budget. This is an explicit alternative, not a stage inside the default NN. |
| `--live-learn`                | Adds the isolated training lifecycle below, retaining the selected standalone classifier's feature contract and network. It does not switch the default to a contact NN.                                                   |

An explicitly selected forecast can abstain when no probability is available. The recorder writes `quote_abstention`, and an otherwise
eligible buyer writes `order_abstention` without reserving an attempt. When an alternative supplies operational bounds `[lower, upper]`
for `P(right)`, purchase qualification uses `qR = lower` and `qL = 1 - upper`. The packaged classifier supplies no such interval.

```mermaid
flowchart TD
    Settled["New complete settled drop<br/>Live score already committed"] --> Admit{"Unique motion outside<br/>fixed validation cohort?"}
    Admit -->|No| Exclude["Exclude from training"]
    Admit -->|Yes| Worker["One background worker<br/>Copy adopted weights; fresh optimizer<br/>Fit selected feature contract and network"]
    Worker --> Validate["Score original frozen validation cohort"]
    Validate --> Gate{"Brier improves by more than 0.000001<br/>and accuracy does not decrease?"}
    Gate -->|No| Keep["Keep current live weights"]
    Gate -->|Yes| Candidate["Hold eligible candidate"]
    Candidate --> Boundary["Adopt at first admitted frame of a new drop<br/>Never change weights within a drop"]
```

With live learning, CPU owns collection, inference, decisions, metrics, and coordination; `--training-device` selects the worker backend.
By default, each learning invocation creates a fresh random named account after encrypting its recovery inputs. `--reuse-player` keeps
the selected existing account and skips creation and naming. Training and plotting run separately from
the frame callback, while candidate adoption occurs inside that callback at a round boundary. Validation gates compare against the
current incumbent; repeated use of the fixed cohort is selection evidence, not fresh future-performance evidence.
Adopting a candidate changes the running session's model binding; it does not overwrite the packaged default artifact for future runs.
The original examples stay pinned inside `--training-window`; recent live examples roll through its remaining slots.
The default reserves 512 recent slots beyond the original anchors, with at least 512 total slots and a 10000-round cap.
For this model the effective default is 6137 fitting drops, including all 5625 original anchors.
The checkout resolves its source from `datasets/upstream-10000`; installed packages supply that archive through `--learning-data`.
The fixed 1875-drop validation cohort remains excluded from every fit. Explicit window sizes must fit the original cohort.
Each worker continues from copied adopted weights. `OUTPUT/learning/incumbent.json` tracks the last adopted checkpoint for explicit
`--model` reuse in a new session; retain its sibling inputs and cumulative exclusion journal together.
See [live learning](research.md#live-learning-during-betting) for source admission, worker cancellation, budgets, and account setup.

Contact models reach the default only after [separate selection, calibration and independent confirmation](hybrid-contact.md#refine-and-qualify-a-candidate).
The refinement command keeps the current default in place and reports every qualification gate. It does not promote a model merely
because it has more layers, a lower contact reconstruction error, or one favorable reused-data score.

## Within-round purchase timing

Explicit `--time-bets` compares the current eligible share with causal confidence-threshold rules on bounded stochastic continuations.
It waits only when the resolved conditional waiting value exceeds current confidence by the configured margin, and buys at an
observed threshold crossing, a currently better opportunity, or the modeled close guard. Purchase filters stay fixed across drops.
The existing `--tune-policy` spelling is an alias for this behavior. Live outcome learning keeps its independent validation and
round-boundary adoption gates.

See [timing configuration and evidence limits](bet-timing.md). The previous filter learner and its
[offline study](runtime-tuner.md) remain historical research; `auto-bet` no longer starts that worker.

## Implementation map

| Stage                                                      | Owning source                                                                                                                                                                                    |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| CLI defaults and callback order                            | [Automation command](../pkg/bouncemarket/cli/commands/automation.py)                                                                                                                             |
| Public stream and numerical account projection             | [Game client](../pkg/bouncemarket/game/client.py)                                                                                                                                                |
| Three-frame admission and settlement callbacks             | [Capture](../pkg/bouncemarket/game/capture.py)                                                                                                                                                   |
| Independent drop ownership                                 | [Round tracking](../pkg/bouncemarket/game/tracking.py)                                                                                                                                           |
| Default model selection                                    | [Forecast adapters](../pkg/bouncemarket/studies/live/predictors.py) and [artifact loader](../pkg/bouncemarket/learning/artifacts.py)                                                             |
| Position inputs and sigmoid inference                      | [Features](../pkg/bouncemarket/learning/features.py), [network](../pkg/bouncemarket/learning/network.py), and [inference](../pkg/bouncemarket/learning/inference.py)                             |
| Quote commitment                                           | [Market recorder](../pkg/bouncemarket/studies/live/market.py)                                                                                                                                    |
| Purchase filters, reservations, transport, and settlements | [Automatic buyer](../pkg/bouncemarket/game/automation.py)                                                                                                                                        |
| Optional within-round stopping and projected confidence    | [Timing controller](../pkg/bouncemarket/game/timing.py), [physical continuations](../pkg/bouncemarket/physics/opportunities.py), and [batched NN](../pkg/bouncemarket/learning/opportunities.py) |
| Independent-drop accuracy                                  | [Session metrics](../pkg/bouncemarket/studies/live/session.py)                                                                                                                                   |
| Optional validation and adoption                           | [Online learner](../pkg/bouncemarket/learning/online.py)                                                                                                                                         |
