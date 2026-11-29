# Docker CLI workflows

The root `Dockerfile` has two targets. `production` installs the built wheel and locked runtime dependencies, including the portable CPU
model and real 90-pin board. `development` adds an editable checkout, Poetry, Python checks, Git, GnuPG and the exact Node toolchain.
Both run as UID/GID 10001 with Tini as PID 1. Tini forwards signals to the process group; the CLI owns cancellation and resource cleanup.
There is no listener or container port to expose.

## Pull and run

After registry activation and a successful CI image-publication job:

```bash
docker pull ghcr.io/emmeowzing/bouncemarket-dev:edge
docker pull ghcr.io/emmeowzing/bouncemarket-dev:development
docker run --rm ghcr.io/emmeowzing/bouncemarket-dev:edge --help
docker run --rm ghcr.io/emmeowzing/bouncemarket-dev:edge study --train-samples 32 --test-samples 32 --epochs 1
```

`edge` is the production target; `development` is the development target. Both convenience tags can move after an accepted branch build.
The workflow summary provides immutable `sha-<commit>` and `development-<commit>` tags and their image digests. Prefer the digest when
replaying an exact environment. Published manifests select native Linux amd64 or arm64 automatically.

These are development registry artifacts, even when using the production Docker target. They live in a dedicated `bouncemarket-dev`
package with a two-day expiry policy. The scheduled maintenance workflow becomes active after merge to the default branch; until then
its configured policy has not been exercised on the host. Release packages, ambiguous content and unknown/release tags are preserved.
This change does not publish a signed version release or a stable container tag.

GitHub initially creates new container packages privately, independently of repository visibility. For anonymous pulls, an eligible
package administrator must open [the development package settings](https://github.com/users/emmeowzing/packages/container/bouncemarket-dev/settings),
choose **Change visibility**, select **Public**, type `bouncemarket-dev` when prompted, and confirm. The image source label links access
to this public repository. A successful authenticated CI upload alone does not establish anonymous pull access.
See [GitHub's visibility contract](https://docs.github.com/en/packages/learn-github-packages/configuring-a-packages-access-control-and-visibility).

## Registry activation

Builds and tests work without a registry. Image publication, archive transfers and registry maintenance are disabled unless the repository
variable `BOUNCEMARKET_CONTAINER_PUBLICATION` is exactly `true`. Once the repository owner approves GHCR for this project:

```bash
gh variable set BOUNCEMARKET_CONTAINER_PUBLICATION --repo lavenvale/bouncemarket --body true
```

Publication additionally requires the default branch. Merge the reviewed container workflows before activation so scheduled retention is
deployed alongside publishing. GitHub runs [scheduled workflows from the default branch](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule).
After activation, a default-branch run can be retried with **Re-run all jobs**, or manually dispatched. Feature branches and PRs cannot publish.
To disable publication and registry maintenance, set the same variable to `false`; previously uploaded artifacts remain until separately
removed or an enabled retention run deletes them.

GHCR storage and bandwidth are [currently free](https://docs.github.com/en/billing/concepts/product-billing/github-packages), and standard
GitHub-hosted runners are free for this public repository. Image-transfer artifacts share the account's storage allowance and retain for
two days. At the [published storage rate](https://docs.github.com/en/billing/concepts/product-billing/github-actions#storage-pricing),
2 GB retained for two days costs about USD 0.03 when entirely above the included allowance. Actual compressed size, publication frequency
and account usage determine charges. No paid runner size or larger cache allowance is configured here.

## Local production build

Docker Engine, Compose and Buildx must be running. macOS contributors can use the optional Docker Desktop entry in `Brewfile`.
From the repository root:

```bash
docker build --target production --tag bouncemarket:production .
docker run --rm --network none bouncemarket:production study --train-samples 32 --test-samples 32 --epochs 1
```

No Poetry, Node, Git or development dependencies enter production. Python and Node base images use immutable manifest digests.
Poetry installs the committed lockfile without resolving versions, and dependency layers/cache are reused when application source changes.
The build context allows only maintained source and development inputs. Git history, `.config`, credentials, host `.venv`, captures,
studies, build artifacts, caches and `node_modules` are excluded.

## Persistent data and credentials

For a checkout-based workflow, the production Compose profile mounts this repository at `/work`. Native and container commands therefore
use the same relative dataset, model and output paths. Pass the current host UID/GID for writes, including on Linux:

```bash
docker compose -f services/cli-compose.yaml --profile production build cli
docker compose -f services/cli-compose.yaml --profile production run --rm --user "$(id -u):$(id -g)" cli \
  simulate --engine server --rounds 8 --output captures/synthetic
docker compose -f services/cli-compose.yaml --profile production run --rm --user "$(id -u):$(id -g)" cli \
  train --dataset captures/synthetic --output captures/synthetic-model.json --epochs 200
```

Compose makes the image filesystem read-only, drops Linux capabilities and supplies a temporary writable `/tmp` for plot caches.
The project mount remains writable and is retained after the one-shot container exits. `stop_grace_period` is 15 seconds.
Use `docker stop --time 15 CONTAINER` when managing a named container directly; a cooperative interrupted CLI exits 130.

For a pull-only installation, mount just an explicit owned data directory instead of a checkout:

```bash
mkdir -p captures
docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$PWD/captures,dst=/work" \
  ghcr.io/emmeowzing/bouncemarket-dev:edge simulate --engine server --rounds 8 --output synthetic
```

Every CLI subcommand accepts the same arguments in Docker. Relative inputs and outputs resolve inside the working directory. Existing
inputs can also use a separate read-only mount. Full trajectory plots, mesh GIFs and stored-model replays write to the selected mounted
output directory. Production contains the portable model but does not embed the separate study-data archive.

Player operations receive only `BOUNCEMARKET_PLAYER_ID` from the caller's existing secret-manager environment. Use `docker run -e BOUNCEMARKET_PLAYER_ID`, without putting its value in arguments or a dotenv file. Compose forwards that same named variable only when
present. The running container and privileged Docker administrators can inspect its environment. `--rm` removes the stopped container;
it does not erase external Docker logs, daemon snapshots or host backups. Do not pass credentials as build arguments.

Production does not include GnuPG. Resolve an encrypted observer through the established host secret workflow, then supply its UUID in
the environment. Development includes GnuPG but never copies host keyrings into the image. Signed Git checkpointing remains a host
operation unless a separately authorized signing environment is provided. Containerizing does not bypass `--commit-best` signing checks.
Interactive `play` requires `docker run -it`; forecasts and datasets can keep stdout machine-readable without a TTY.
`auto-bet` streams INFO bet attempts, acceptance, settled wins/losses and session totals to stdout without a TTY. Root `--debug` adds
positions and decision metrics to that same stream. Warnings and errors remain on stderr, and the selected output directory retains
the JSONL evidence. Standard logging handlers flush each record; both container targets also set `PYTHONUNBUFFERED=1`.
`--dry-run` uses the same controls and stdout feed in both targets. It reports hypothetical outcomes without submitting orders.
`auto-bet` also reports numerical starting/current balances, cash change and priced betting averages. `--plots --plot-interval 10`
refreshes accuracy, balance and betting PNGs plus `session-metrics.json` beneath `OUTPUT/plots/`, with a final flush on normal exit
or cancellation. The worker uses the same headless renderer in both targets. Keep the output mount writable by the runtime user;
account report files and new plot directories have private permissions. No player name or bearer identifier is exported.
The image acceptance probe runs a synthetic winning paper bet with an order transport that fails the check if called.
For [live learning](research.md#live-learning-during-betting) in the development target, select `--device cpu` and
`--training-device cpu`, mount the original training/validation data read-only and use the documented GnuPG recovery access.
The CPU image contract supplies CPU workers; local Metal runs use the macOS host, and CUDA uses the locked Nvidia environment
described in [GPU execution](neural-runtime.md).

## Development

The development profile binds the existing checkout at `/workspace`, preserving its Git metadata and live source edits. A named Linux
virtual environment at `/workspace/.venv` masks the incompatible host virtual environment. Builds never copy the host environment.
From the checkout:

```bash
docker compose -f services/cli-compose.yaml --profile development build dev
docker compose -f services/cli-compose.yaml --profile development run --rm --user "$(id -u):$(id -g)" dev bouncemarket --help
docker compose -f services/cli-compose.yaml --profile development run --rm --user "$(id -u):$(id -g)" dev \
  python scripts/check.py --check ruff-check --check mypy
docker compose -f services/cli-compose.yaml --profile development run --rm --user "$(id -u):$(id -g)" dev \
  python scripts/check.py --suite test --event pull_request
docker compose -f services/cli-compose.yaml --profile development run --rm --user "$(id -u):$(id -g)" dev bash
```

After changing `poetry.lock`, refresh the container-owned dependency volume using its default user:

```bash
docker compose -f services/cli-compose.yaml --profile development run --rm dev poetry sync
docker compose -f services/cli-compose.yaml --profile development run --rm --user "$(id -u):$(id -g)" dev \
  npm --prefix scripts/documentation ci --ignore-scripts
```

Dependency changes in a pre-existing volume are not inferred from a rebuilt image. The explicit synchronization step applies the current
lockfile. To discard only this reusable dependency cache after all project containers stop, use `docker compose -f services/cli-compose.yaml down --volumes`; captured data and source remain in the host bind mount.

## Image validation and publication

Build both targets locally, then run the same bounded acceptance CLI as CI:

```bash
docker build --target production --tag bouncemarket:production .
docker build --target development --tag bouncemarket:development .
poetry run python -m scripts.containers.check
```

The checks verify non-root ownership, Tini, dependency separation, CPU weights, native architecture, canonical geometry, persisted
simulation/training/evaluation/plot outputs, and observed SIGTERM cancellation. All game transport is disabled during these checks.
`--debug` adds non-sensitive diagnostics. The probe is mounted read-only for testing and is not installed in production.

CI starts native amd64 and arm64 image builds alongside source checks and tests. Each producer validates both targets and retains their
accepted Docker config IDs and image bytes when registry publication is enabled. Only an opted-in default-branch run can
publish, after every producer succeeds. The
publisher consumes those exact artifacts without rebuilding, verifies config IDs, pushes architecture variants and assembles manifests.
Its token has `packages:write` only for that job. PRs receive build/test checks without registry write authority. Preview config receipts
are provenance evidence, not signed-release attestations. Artifact transfers expire after two days and never contain game credentials.
