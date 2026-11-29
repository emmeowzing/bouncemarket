# Runtime purchase-control tuning

The optional secondary NN learns which filters improve **allocated bankroll growth with drawdown control**.
The existing outcome NN still predicts landing side. The new NN estimates investor loss for five filter settings.
The [separate study](../studies/runtime-tuner/README.md) compares cold-start NN tuning, fixed controls, non-neural search
and cash, retaining every sequential control vector, historical validation gate and paper result.

## Investor objective

Let W0 be allocated starting shadow capital, Wt settled capital after independent drop t, rt its fractional capital
return, and Dmax the largest settled peak-to-trough fractional drawdown. Economic loss is:

$$
L(\\theta) =
-\\frac{1}{N}\\sum\_{t=1}^{N}\\log\\left(\\frac{W_t}{W\_{t-1}}\\right)
+\\lambda_D D\_{\\max}^{2}
+\\lambda_L\\frac{1}{N}\\sum\_{t=1}^{N}\\min(r_t,0)^2.
$$

Lower is better. All assigned drops count, including abstentions. Cash has zero loss. Reaching zero capital makes
log growth unavailable and rejects the candidate; the surrogate uses a finite training label of 100 for that case.

Default drawdown weight is 0.1, downside weight is 1, and historical validation drawdown ceiling is 20%.
These are declared empirical choices, without a probability bound on future drawdown. Drawdown uses settled portfolio
value; unresolved shares consume available cash rather than count as settled losses.

Capital ROI is net divided by W0. Return on cost is net divided by positive spending, and is unavailable for zero spending.
Both are reported; whole-bankroll growth drives the primary objective. A tiny wager's high percentage must not outweigh
several profitable wagers that grow allocated capital more.

The default shadow capital is 10 points. Quotes are stressed upward by 0.02 points, capped at one; hypothetical completion
takes 0.05 seconds before cooldown starts. These are stress assumptions, not observed fees or latency. Runtime account
profit continues to use attributable execution charges separately. Configure shadow capital for the allocation being studied.

## Learning and control ownership

The loss surrogate has five normalized inputs, sixteen tanh hidden units and one output: 113 trainable parameters.
It minimizes MSE between predicted standardized loss and exact economic loss from earlier chronological shadow replays.
Regression MSE is distinct from investor loss.

Hard filters and cooldowns are discontinuous. The tuner scores a completed drop before admitting its label, samples
bounded controls on an earlier training prefix, fits outside the live thread, and searches the surrogate's inputs.
At most two NN candidates are checked by exact replay on a separate historical validation suffix.
Only strict utility improvement within the observed drawdown limit permits later adoption.

```mermaid
flowchart LR
    Command["Runtime command and starting filters"] --> Initialize["Initialize secondary NN"]
    Forecast["Outcome NN and causal quotes"] --> Buyer["Fixed budgets and current filters"]
    Buyer --> Result["Settlement and existing metrics"]
    Result --> History["Complete unique past drops"]
    Initialize --> Fit["One cancellable CPU worker"]
    History --> Fit
    Fit --> Gate["Exact historical validation"]
    Gate --> Boundary["Pending controls at a new drop"]
    Boundary --> Buyer
```

The tuner adjusts minimum win probability, minimum edge, maximum quoted share price, completion-time bet interval and
minimum quoted stake. Probability and edge search between zero and one, with edge strictly inside. Price search extends
through the larger of one and the starting ceiling. Cooldown search extends through the larger of ten seconds and the
starting interval. The stake floor cannot exceed the ceiling. Default maximum movement per proposal is 0.2 in normalized
coordinates.

Starting values remain exact until adoption. Filters can tighten or loosen. Run-wide share/point authorization and the
per-drop attempt cap stay fixed. Existing fresh-frame, cash, completion-time cooldown, reservation and no-retry rules apply.

## Runtime command and configuration

From this checkout with its locked Poetry environment and existing observer supplied through the established secret-manager
environment, this explicit dry run creates no orders or account:

```bash
poetry run bouncemarket --device cpu auto-bet \
    --base-url https://bouncemarket.minhanhday.com \
    --max-shares 30 --max-points 30 --shares-per-round 1 \
    --min-win-probability 0 --min-edge 0.05 \
    --max-share-price 1 --min-bet-points 0 --bet-interval 0 \
    --tune-policy --dry-run --rounds 30 --seconds 900 \
    --output build/tuned-dry-run
```

Use a new output directory. Initial weights, command controls, proposal receipts and shutdown state live in its private
tuning directory. Attempts and settlements retain separate forecast-model and control-vector hashes. INFO uses the existing
stdout progress feed; warnings/errors use stderr. Root --debug enables diagnostics.

Export the authoritative optional configuration, edit its objective/search groups, and pass --tuner-config with its path:

```bash
mkdir -p build
poetry run bouncemarket tuner-study settings > build/tuner-config.json
```

Defaults retain 40 drops, require 12 complete drops, hold out the latest four, and request another fit after four new drops.
A fit uses at most 32 probes, 80 regression steps and 32 input-search steps. The seed is 7.
Unknown keys, coercible numeric strings, unsafe files and unbounded workloads are rejected.

Every invocation initializes afresh. One worker runs, completed results are polled without waiting, and changes occur only
before a new drop's first decision. Pending work is coalesced. Shutdown stops admission, requests cooperative cancellation
and joins the owned thread.

Within one forecast-model scope, fitted surrogate weights continue between windows. Its output layer is rebased when
target normalization changes, preserving predicted economic units before further fitting. The target scale has a fixed
0.001 floor to keep a nearly flat loss surface numerically bounded.

Only complete unique motion outside the issuing model's training set enters tuning. Partial settlements still update
existing betting metrics. A changed outcome-model hash resets controls and requires a new model-scoped history.
Frequent --live-learn promotions can therefore delay tuner warmup. The separate study freezes the outcome NN.

## New study and saved replay

Commit the implementation first. Original mixed streams remain local; only public costs, admission, receipt timestamps
and fixed causal forecasts survive projection. From the repository root:

```bash
poetry run bouncemarket tuner-study run \
    --source-study studies/opportunity-edge \
    --market-events build/live-learning-20261129T175731Z/automation-events.jsonl \
        build/contact-confirmation-20261129/automation-events.jsonl
```

The older minimal quote export omitted receipt timestamps. The new retained input supports repetition without original
mixed streams or outcome forecasting:

```bash
poetry run bouncemarket tuner-study --output build/tuner-reproduction run \
    --input studies/runtime-tuner/data/tuner-input.json \
    --tuner-config studies/runtime-tuner/data/tuner-settings.json
poetry run bouncemarket tuner-study results
poetry run bouncemarket tuner-study results --phase development
poetry run bouncemarket tuner-study render --destination build/tuner-figures
```

The earlier 90-drop and later 27-drop campaigns each start fresh. Seeds 7, 17 and 29 share the same independent drops.
Only later seed 7 owns the primary NN-versus-fixed comparison; other seeds and non-neural search assess sensitivity.

This is completed-between-drop algorithm replay. Runtime adoption waits for an actually ready worker and may lag this
idealized cadence. Measured completed-fit durations are separate from simulated quote timestamps. Each drop is scored
before its label reaches a later fitting window.

Historical validation suffixes are reused as the window advances. They gate engineering changes rather than prove future
profitability. The primary later gate requires sufficient independent drops/trades, positive capital growth, improved
investor loss, acceptable drawdown and positive paired gain intervals. The bootstrap is descriptive conditional on observed
adaptive paths. A separate fixed-look Hoeffding-Azuma interval targets conditional-mean quoted-profit improvement, with
paired range bounded by twice the per-drop share cap.

## Evidence limits and sources

Quotes remain fixed under hypothetical trades. Fills, market impact and unchosen execution prices are unobserved.
This shadow objective is not an unbiased off-policy estimate of actual profit. The already collected campaigns are reused
research evidence rather than prospective confirmation. Bounded local search cannot certify a global maximum.

The growth/risk tradeoff is informed by
[Busseti, Ryu and Boyd, Risk-Constrained Kelly Gambling](https://web.stanford.edu/~boyd/papers/kelly.html).
This finite-window empirical penalty does not implement their formal drawdown-probability constraint.
Observed feedback and counterfactual policy value are distinguished by
[Su and colleagues, CAB](https://www.cs.cornell.edu/~tj/publications/su_etal_19a.pdf).
The surrogate uses the installed [PyTorch optimizer API](https://docs.pytorch.org/docs/2.15/optim.html).
