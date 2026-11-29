# Public Python package publishing

The public distribution is `bouncemarket-research`; its Python import and command are `bouncemarket`.
Original code is Apache-2.0. Package metadata, project URLs, typed-package marker and the reviewed repository settings live in
[pyproject.toml](../pyproject.toml) and [.github/settings.yml](../.github/settings.yml).

## One-time publisher setup

The GitHub `pypi` environment is configured for `v*` tags only. No PyPI API token is stored in the repository.
The scoped pending publisher below was registered and verified in PyPI on 2026-11-28.
In [PyPI account publishing settings](https://pypi.org/manage/account/publishing/), sign in and add a pending GitHub publisher with:

| Field             | Value                   |
| ----------------- | ----------------------- |
| PyPI project name | `bouncemarket-research` |
| GitHub owner      | `emmeowzing`            |
| Repository        | `bouncemarket`          |
| Workflow filename | `publish.yml`           |
| Environment       | `pypi`                  |

These claims match the [publisher workflow](../.github/workflows/publish.yml).
PyPI returned HTTP 404 for the name during setup on 2026-11-28; this observation does not reserve the name or guarantee eligibility.
Pending publishers create their package on first successful publication. See [PyPI's authoritative setup guide](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).

Creating the publisher grants this workflow package-upload authority. Keep the workflow and its version-tag environment reviewed.
The GitHub repository description, homepage and topics have been applied with the official `gh` CLI; the settings file is a reviewed
declaration, not an installed settings service.

## Release pipeline

A signed annotated `vVERSION` tag triggers publication. Branch pushes and pull requests run source CI without publishing.
The tag must use a canonical PEP 440 version, for example `v0.1.0`; GitHub must verify its signature and exact source commit.
The release helper derives wheel/source versions from that tag. Published versions and tags are never replaced.

Quality, tests and package build start independently. The build checks the signed source binding, builds both distributions,
runs strict Twine metadata checks, and installs the actual wheel outside the checkout for a bounded CPU CLI smoke test.
That isolated package target reuses the locked dependency environment; it does not claim a newly resolved dependency installation.

The signing job starts after the immutable build, independently of source checks. It uses the protected `release` environment,
the committed public key and the separately configured `COSIGN_PUBLIC_KEY_SHA256` repository variable.
Cosign 3.1.6 signs the wheel, source distribution, complete `studies.tar.gz`, release manifest and source/tag provenance.
Every signature has a Sigstore bundle with public Rekor inclusion evidence. A signed `SHA256SUMS` covers the complete attachment inventory,
including those bundles, the public key and its fingerprint file. Signing publishes artifact digests, signatures and the public key to Sigstore;
private keys and passwords are excluded. Transparency records are public and retained by the service.

After source checks and signing pass, the workflow assembles a draft GitHub release and downloads every attachment to verify its bytes,
signatures and independent key fingerprint. The release notes link each Sigstore bundle and include actual log IDs and entry indices.
Rekor v2 records use their bundles as portable inclusion evidence; no legacy search URL is invented for them.

PyPI publication waits for the verified draft. The pinned PyPA publisher receives short-lived PyPI authority through OIDC,
uploads the tested wheel/source bytes, and creates PyPI attestations. Credentials are confined to the upload job.
Identical partial-upload retries are allowed only after filename/hash/yank preflight checks.

After PyPI succeeds, the verified draft becomes an immutable GitHub release. Identical partial draft uploads are retryable;
only draft signature/checksum files can be refreshed for unchanged payloads. Published attachment bytes are never replaced.
A completed published attachment set is reused without generating different signature bytes on retry.

The terminal verification job runs despite a skipped publisher unless the run is cancelled. It requires the complete intended PyPI file pair,
rejects unexpected or yanked files, downloads and hashes both artifacts, and rechecks the installed package.
It also requires the complete public immutable GitHub release and verifies downloaded attachments with the independent fingerprint.
Missing metadata gets bounded propagation retries. A green upload step alone does not establish release success.
Transit CI artifacts expire after two days; authoritative tagged PyPI releases remain indefinitely.

This checkout is still `0.1.0.dev0`. No release tag or PyPI upload is created by preparing this workflow.
Once an explicit release is requested, return the triggered pipeline URL and leave monitoring with its owner.

## Signing setup and custody

From the repository root, install the locked environment and the optional release prerequisites in `Brewfile`.
Authenticate `gh` as an eligible repository administrator, unlock the existing 1Password desktop account, and make the intended GnuPG key available.
The setup command creates no vault and never rotates an existing signing identity:

```bash
poetry run python scripts/setup_release.py --repo emmeowzing/bouncemarket --vault YOUR_EXISTING_VAULT
```

`--vault` is the name of an existing accessible recovery vault. `--gpg-recipient` can select an existing recipient;
the default is the effective Git signing key. `--key-dir .config/local/release-keys` selects an ignored temporary directory for safe retries.
The helper generates or recovers one password-encrypted Cosign key, encrypts the temporary password envelope to that GnuPG recipient,
stores the complete generation as concealed 1Password fields, then retrieves and compares every value before projecting GitHub secrets.
Secrets enter `op` and `gh` through stdin, never command arguments. Add `--debug` for bounded diagnostics that still exclude secret values.

The existing vault owns recovery indefinitely until an explicitly authorized rotation or removal. The helper stores `COSIGN_PRIVATE_KEY`
and `COSIGN_PASSWORD` in the tag-only GitHub `release` environment, and writes only the public trust anchor to `.github/signing/`.
It preserves existing environment reviewers and rejects admission policies that would need an unreviewed change.
It enables immutable releases and applies the declared description and homepage. Those writes require repository administrator authority.

After verified custody and GitHub projection, the helper removes its encrypted local key and password files. On failure it retains them in
the ignored restrictive directory for retry with the same command. File removal does not promise erasure of filesystem snapshots or device backups.
Existing vault items, public keys, passwords and fingerprints must agree; a mismatch stops setup instead of generating or replacing a key.
GitHub receives release secrets, 1Password receives the recovery generation, and local memory holds values only while the helper runs.
CI exposes the signing secrets only to its signing job; downstream jobs receive public signed attachments.

For a downloaded release, compare `sha256sum cosign.pub` on Linux or `shasum -a 256 cosign.pub` on macOS with a separately trusted fingerprint.
The repository variable can be read by an authenticated maintainer with:

```bash
gh variable get COSIGN_PUBLIC_KEY_SHA256 --repo emmeowzing/bouncemarket
cosign verify-blob --key cosign.pub --bundle SHA256SUMS.sigstore.json SHA256SUMS
shasum -a 256 --check SHA256SUMS
```

The fingerprint attachment alone does not establish independent trust. The checksum signature authenticates the complete file inventory;
individual artifact bundles additionally support direct Cosign verification of each payload.

## Local verification

From the repository root with the locked development environment:

```bash
poetry run python scripts/check.py
poetry run twine check --strict dist/*
```

Release-specific regressions use synthetic GitHub and PyPI responses; they never upload packages.
Hosted publisher authentication and a real PyPI installation remain unverified until an authorized tagged release succeeds.

After a verified release exists, Linux consumers need PyTorch's CPU wheel index:

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu bouncemarket-research
bouncemarket study --train-samples 32 --test-samples 32 --epochs 1
```

On macOS, the ordinary PyPI wheel resolves PyTorch without that extra index. Both paths explicitly place model tensors on CPU.
Until a release is available, use the README's checkout installation command.
