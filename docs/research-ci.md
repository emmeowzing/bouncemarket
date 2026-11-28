# Manual research in GitHub Actions

The `Manual research` workflow runs from the reviewed default branch through `workflow_dispatch`.
It has no push or scheduled trigger. Each dispatch selects one mode and a bounded number of complete drops.
Every successful campaign opens a results PR containing all accepted observations, weights when applicable, and rendered plots.
It does not merge its results or publish a package.

| Mode      | Collection and computation                                                                                                                     | Game-point spending                                                |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `refresh` | Re-fetch the selected historical replay, collect development drops, freeze all eight methods, then collect one shared later evaluation cohort. | None.                                                              |
| `live`    | Collect observed-open forecasts from the packaged fixed CPU model and score the settled drops.                                                 | None.                                                              |
| `train`   | Score fresh drops before fitting each batch, retain every candidate, and select exports using the original frozen validation cohort.           | None.                                                              |
| `bet`     | Use the fixed packaged model, record quotes and decisions, and attempt at most one share per drop.                                             | Both `max_orders` and `max_points` are required for each dispatch. |

All physical studies use the reviewed ordered 90-pin board. A changed board fails admission so that an upstream change receives an
explicit source review. Countdown timing is independent of the physical layout. The packaged snapshot and its digest live under
`pkg/bouncemarket/assets/`; no synthetic substitute board is used by the offline control or simulation commands.

## Setup

Prerequisites are the existing encrypted observer, its available GnuPG decryption key, the locked project environment, and a GitHub CLI
session with repository administration and environment-secret permissions. From the checkout root:

```bash
poetry run python -m scripts.setup_research \
  --repo emmeowzing/bouncemarket \
  --base-url https://bouncemarket.minhanhday.com \
  --player-key .config/local/observer.gpg
```

The helper verifies public repository ownership and the game geometry, then projects only the existing observer UUID into the
`BOUNCEMARKET_PLAYER_ID` secret in the `research` and `betting` environments. Their branch policy admits only the remote default branch.
Existing reviewers are preserved; incompatible existing branch policies fail instead of being replaced. The public origin is stored
as `BOUNCEMARKET_BASE_URL`. The helper also enables GitHub Actions PR creation while preserving the repository's default token access.
It does not create a new observer, collect drops, or place orders. Use `--debug` for additional non-sensitive setup logs.

The observer remains encrypted locally. GitHub receives the UUID as an encrypted environment secret for collection jobs only.
It is not written to artifacts, Git, stdout, or diagnostic logs. Public positions, forecasts, outcomes, model weights, and order-attempt
metadata are intentionally retained in the public results PR indefinitely. Temporary same-run artifacts retain successful and partial
failure evidence for two days. Deleting an artifact or closing a PR does not erase already published commits or downloaded copies.

## Dispatch

After the workflow is reviewed and merged into the default branch, dispatch a ten-drop forecast-only run from this checkout:

```bash
gh workflow run research.yml --repo emmeowzing/bouncemarket --ref master \
  -f mode=live -f rounds=10 -f seconds=1200 -f epochs=200 -f development_rounds=20
```

For a fresh staged-learning campaign:

```bash
gh workflow run research.yml --repo emmeowzing/bouncemarket --ref master \
  -f mode=train -f rounds=50 -f seconds=600 -f epochs=200 -f development_rounds=20
```

`seconds` bounds each collection connection. Training uses batches of at most five fresh drops and has a separate connection budget per
batch. CPU fitting and plotting also consume runner time. A missed target fails publication and retains partial evidence; it does not
silently report success with fewer drops. Required source quality and tests run independently of collection. Betting waits for both.
The combined connection budget is limited to 100 minutes per collection job, leaving room in its two-hour timeout for setup and staged fitting.

Only an intentional betting dispatch may supply spend limits. This example authorizes at most two one-share attempts and reserves at
most two whole game points for those attempts:

```bash
gh workflow run research.yml --repo emmeowzing/bouncemarket --ref master \
  -f mode=bet -f rounds=3 -f seconds=180 -f epochs=200 -f development_rounds=20 \
  -f max_orders=2 -f max_points=2 -f minimum_edge=0.05
```

An attempt reserves its point before the request. Unknown responses keep that reservation, and an order is never retried. Rerunning
betting collection within the same dispatch is rejected. Inspect the retained attempt log before authorizing a new dispatch.
Quotes are not execution prices, so the report leaves net profit unavailable. Each later dispatch has its own newly explicit limits.

Open [the workflow runs](https://github.com/emmeowzing/bouncemarket/actions/workflows/research.yml) to inspect the selected run and its
results PR. The accepted study is under `studies/ci-<mode>-<run>-<attempt>/`, with figures at its root and records under `data/`.
The pipeline records immutable source, producer inventories and file digests across each artifact handoff. Collection does not render
figures; later offline jobs need no observer secret. Source checks, exact artifact verification and the final result gate must pass
before the publisher opens its uniquely named PR with API-signed bot commits. Existing published branches are preserved on retry.

GitHub's default workflow token does not start another PR-triggered pipeline for the generated PR. The originating manual run's source
checks and retained artifact receipts remain its validation evidence; a maintainer can run the ordinary CI workflow separately.
Local workflow/event tests do not establish successful hosted collection, order execution or PR publication.
