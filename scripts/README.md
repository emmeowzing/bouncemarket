# Repository tools

Run these tools from the checkout root with its locked Poetry environment. Normal branch publication uses `git push`, including
the installed checks. The recovery helper below is optional and does not publish a branch.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Rate-limited GitHub object recovery](#rate-limited-github-object-recovery)
- [Validation and release tools](#validation-and-release-tools)

<!-- mdformat-toc end -->

## Rate-limited GitHub object recovery

[`upload_git_objects.py`](upload_git_objects.py) retains the signed-object recovery procedure used during interrupted uploads.
`--requests-per-minute` controls serial GitHub API requests, including reads, blob creation, tree creation and commit creation.
The default is 30 requests/minute; supported values are 1-60. It does not control normal Git push bandwidth or Git's pack ordering.
GitHub recommends serial calls and at least one second between mutative requests. See its
[API best practices](https://docs.github.com/en/rest/using-the-rest-api/best-practices-for-using-the-rest-api).

Prerequisites: Git, the [authenticated GitHub CLI](https://cli.github.com/manual/gh_api), the project environment, and a clean checkout
at one reviewed PGP-signed commit. The explicit public repository must match `origin`, the sole parent must already exist there,
and the applying caller must have push permission. Other repository visibilities, merge commits, symlinks, submodule changes and
unsupported commit headers are rejected. Review the complete committed content for public disclosure before applying.

The default performs local validation only. From the checkout root, this command fills the actual origin and committed identities:

```bash
poetry run python scripts/upload_git_objects.py \
    --checkout . --repo "$(gh repo view --json nameWithOwner --jq .nameWithOwner)" \
    --commit "$(git rev-parse HEAD)" --parent "$(git rev-parse HEAD^)" \
    --requests-per-minute 15 --output build/git-object-recovery.json
```

Add `--apply` only for an authorized remote-object upload. INFO audit logs go to stderr; `--debug` adds pacing diagnostics without
printing file contents, credentials or provider error bodies. The helper uses the existing GitHub CLI authentication and introduces
no token storage. GitHub receives the committed files and original public commit metadata during apply.

Existing blobs are rechecked in the selected repository before every apply, and missing blobs are uploaded smallest first. A private
local JSON receipt records accepted blob identities after each success. Re-run the same command with a lower request rate to continue;
the receipt is progress evidence, while current remote inventory determines which blobs can be reused. No branch or tag is moved.
Final success requires the exact local tree SHA, commit SHA and a valid GitHub signature-verification result. It does not establish
branch publication or successful CI. Keep receipts under ignored `build/`; they contain identities, not source contents or credentials.
They remain until you remove them locally. Removing a receipt does not remove objects already sent to GitHub.

The helper stops on the first API error and performs no automatic write retries. When available, diagnostics report `Retry-After`
seconds and the rate-reset epoch. Wait for the applicable server limit before an explicit retry. A permanent validation error needs
a corrected input or another transport; lowering the rate cannot fix it.

The default per-blob guard is 16 MiB, configurable through `--max-blob-bytes`. This is a conservative local limit, not a promised
GitHub upload limit. An earlier 65,305,505-byte blob was rejected by the API with HTTP 422. Use ordinary checked Git transport for
the retained large study artifacts. This helper has offline regression coverage; its retained configurable version has not been
executed against the live API.

## Validation and release tools

- [`check.py`](check.py) runs the shared local/CI suites. See [hooks](../docs/hooks.md).
- [`package_smoke.py`](package_smoke.py) checks built distributions.
- [`release.py`](release.py), [`release_signing.py`](release_signing.py) and [`setup_release.py`](setup_release.py) implement
  the explicitly authorized [release workflow](../docs/publishing.md).
- [`setup_research.py`](setup_research.py) configures the explicitly selected [research workflow](../docs/research-ci.md).
