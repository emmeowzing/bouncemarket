# Repository verification inventory

Local automation, CPU/Metal execution and source validation refreshed on 2026-11-29 (America/New_York).
Retained physics and acquisition studies keep their 2026-11-28 evidence; unchanged host observations retain their earlier dates.
Hosted CI and local checks have separate status.

The 2026-11-30 collector and local-field source at `506d8da86eabc56e0825718da05ae92f863f9cff` passed all native pre-push checks,
including 625 tests with synthetic pull-request context and 86.54% combined statement/branch coverage. The root badge reflects
that measured source revision. Subsequent reader-reuse checks passed three focused archive cases with resource warnings treated
as errors and strict typing for both changed files. Final branch checks are separate from hosted CI, which was not monitored.

The [retained local-field study](../studies/local-receptive-fields/README.md) binds 10000 generated records, disjoint whole-drop
partitions, both native MPS float32 fits, frozen model hashes, all depth forecasts and six figures. All ten dataset shard digests,
record schemas and aggregate expansion limits were verified before fitting. The completed local job's twelve output digests and
the 5625/1875/2500 partition membership were checked before copying the saved study. No generated images were opened for this run.

| Contract                  | Evidence                                                                                                                                                                                              | Status                                                                                                                                  |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| CPU study                 | Independent synthetic trajectories; explicit CPU parameters/tensors; deterministic seeds.                                                                                                             | Local tests and packaged CLI pass.                                                                                                      |
| Round lifecycle           | Launch, contiguous motion, bottom evidence, and new settlement; reset/gap/cancellation regressions.                                                                                                   | Local tests pass; 20 new development and 10 later test drops retained.                                                                  |
| Live observation          | Eight fixed methods share the same 10 later drops; seven issue all 151 prefix forecasts, while the conditional server mesh issues 26 and abstains 125 times.                                          | Complete local campaign; no orders placed.                                                                                              |
| NN online score           | Position-only NN: prefix accuracy 0.6623 and Brier 0.2042; 50/50 baseline Brier 0.25. All five neural variants retain their individual reports.                                                       | Ten independent drops, nine right and one left; correlated prefixes and post-close forecasts do not establish trading returns.          |
| Historical replay         | One public 762-frame replay with its separate published result; terminal contact bracketed.                                                                                                           | Imported and analyzed; historical board revision and receipt timing unavailable.                                                        |
| Physical identification   | Collision-free fitting and contact inference, checked against independent analytic gravity/drag laws.                                                                                                 | Local regressions pass; hidden spin, solver, and noise remain unidentified.                                                             |
| Refreshed physical fit    | Sixteen whole training rounds including the selected historical segment, five validation rounds; 388 flight windows, 271 pin impacts, 52 wall impacts; fitted gravity 403.8513 pixels/second squared. | Original online fit retained; corrected candidate uses zero lateral forcing when all training launches have constant rounded x.         |
| Published-solver model    | Pinned arithmetic order, 240 Hz integration, rounded positions, finite launch prior, conservative interval mass and per-round causal caches.                                                          | Arithmetic, high-precision interval, prior-boundary, future-exclusion and ownership regressions pass; live abstentions remain explicit. |
| Matched method comparison | Position, velocity, and acceleration variants share source fingerprints, partitions, labels, and cutoffs; external live sample reused across all five variants.                                       | Local regressions and saved studies pass.                                                                                               |
| Brier decomposition       | Reliability, resolution, and uncertainty share one fixed drop cohort and causal motion-time cutoffs; exact grouping and optional explicit rounding are separate.                                      | Analytic/property/causality tests and stored three-drop online/replay studies pass.                                                     |
| Motion identity           | Float-annotated geometry is normalized before hashing; JSON round trips preserve renamed-training exclusion.                                                                                          | Regression passes; older model binding contracts remain labeled as legacy.                                                              |
| Package boundaries        | Seven responsibility packages; separate live scoring/rendering; lightweight CLI leaves include minimal-NN, mesh, likelihood, contact, corner and saved-study rendering.                               | Fresh-interpreter help, scientific layering, module-entrypoint and campaign integration checks pass.                                    |
| Rendering provenance      | Moved calculation, chart, and styling sources use package-relative resource bindings, with exact-byte and unsupported-path regressions.                                                               | Local receipt checks and installed wheel resource reads pass.                                                                           |
| Optional figures          | White TLP-themed plots, separated Brier captions, strong-log mesh GIFs and 1000-run pre-close endpoint heatmaps.                                                                                      | Generated with source/palette/artifact receipts.                                                                                        |
| Observer configuration    | Salted username/server derivation; encrypted GnuPG inputs; private permissions; no overwrite; existing UUID precedence.                                                                               | Synthetic tests and actual encrypted recovery pass.                                                                                     |
| Public protocol           | Board/schema tests, chunked SSE filtering, endpoint inventory, time/count limits, and owned-client cleanup.                                                                                           | Local tests and bounded live reads pass.                                                                                                |
| Player orders             | Run/per-drop share limits, cooldown, quote/probability/edge/funds filters, reconciled execution charges and no retry after uncertainty.                                                               | Synthetic transport regressions and an authorized local live-learning session exercised real orders; account artifacts remain ignored.  |
| Live learning             | CPU capture/inference/orders, one isolated Metal trainer, settled-only admission, fixed whole-round validation and round-boundary model promotion.                                                    | Physical Metal optimizer/portable CPU checks and bounded local live execution observed; Nvidia hardware execution remains unverified.   |
| Session metrics           | Numerical balance/cost projection, separate prequential forecast accuracy and share win rate, per-model exclusions/hashes and background PNG export.                                                  | Synthetic CLI/renderer regressions and live numerical receipts pass. No account details or session figures are published.               |
| Python quality            | Ruff, strict mypy, docstrings, exports, offline schemas, and workflow/ShellCheck; Git inventory excludes deleted paths while retaining broken-link failures.                                          | Quality checks and deletion/broken-link regressions pass on maintained Git inputs.                                                      |
| Python runtime            | `>=3.14,<3.16`; all Python 3.15 patch releases are admitted. CI selection is Python 3.14.10, with matching formatter and type-checker targets.                                                        | Poetry installation and 40 focused model, package, and dependency checks passed locally on Python 3.15.2; CI remains on 3.14.10.        |
| Documentation tooling     | Locked Markdown structure/prose, KaTeX/MathJax, Mermaid and ESLint checks; ten parser/runtime/retention regressions; shared asdf/CI Node pin and read-only TOC stage.                                 | Hooks pass; npm audit reports zero vulnerabilities.                                                                                     |
| Tests and coverage        | 488 host tests in the native pre-push gate at `873ed7f`, with maintained synthetic pull-request context; an additional explicit Metal trainer regression passed.                                      | 88.41% combined statement/branch coverage passes the 85% host gate. Hosted checks for this revision were not monitored.                 |
| Package adoption          | All 201 Python modules and seven JSON assets/schemas match the final wheel and source archive byte for byte; typed marker, Apache license and isolated CPU entrypoint retained.                       | Strict distribution checks and installed-wheel ownership/default-model smoke pass. No package was published.                            |
| Review routing            | Scoped CODEOWNERS, pinned syntax/path validator, eligible owner with repository admin permission.                                                                                                     | Local validation passes; branch protection is not configured.                                                                           |
| Vulnerability reports     | GitHub private vulnerability reporting setting.                                                                                                                                                       | Enabled and verified.                                                                                                                   |
| macOS system inventory    | brew bundle check --file=Brewfile --verbose.                                                                                                                                                          | Python, Poetry, and Node formulae require installation or updating; selected project runtimes work.                                     |
| Release and license       | Apache-2.0 selected; signed-tag PyPI pipeline, strict metadata checks, tag-only environment and scoped pending publisher configured.                                                                  | No package, release or tag published; actual tagged upload and hosted verification remain pending.                                      |

Reproduce the source, documentation, workflow, test, coverage, and build checks from the repository root:

```bash
poetry run python scripts/check.py
poetry run pre-commit run --all-files --hook-stage pre-push
```

The previously pending seven-drop validation was superseded by the completed ten-drop matched live sample.
The refresh re-fetched the same selected 762-frame historical segment and retained it in every real-data model's training partition.
All studies ran locally, producing 227 campaign plots plus a supplemental seven-method online Brier plot.
The original campaign receipt binds 414 artifacts; the supplemental comparison retains its own three-file receipt.
The all-eight-method comparison shares only one early checkpoint because the interval method later abstains.
The seven full-coverage methods retain a separate time curve on the same ten drops. Reviewed study captures and reports are retained in Git; transient build output remains ignored.

The project has no deployed service listener, Helm chart, database, cloud deployment or downstream release consumer.
The optional Nvidia acceptance route is prepared separately; its physical hardware run remains pending. Automated hosted coverage-badge publication and the optional repository intent graph
integration are not established. Passing tests and generated figures do not certify complete repository compliance or general prediction quality.

The uncertainty replay refreshed 425 owned NN, live, corner, Brier, distribution and motion artifacts while preserving original
point measurements. Legacy Brier forecasts were restored only through exact full-stream digests and selected-score equality.
All 1,000 endpoint run records and original support counts matched their pre-replay JSON; the centered six-panel layout was inspected.
The additional minimal-NN study used the retained 80 real drops with separate five-parameter standalone and contact tracks.
Standalone three-second Brier was 0.3052 versus 0.3012 for the base-rate control; local contact MSE was 4397.26 versus the scalar's
4622.09. These reused-partition results are exploratory. Sixty-six integrated uncertainty/study regressions passed, followed by
15 focused uncertainty regressions including the retained-measurement replay check. Source hooks pass locally; these observations
do not establish hosted CI or fresh live performance.

New local evidence includes 41 stationary rounded launch prefixes, symmetric corner threshold sensitivity, ten additional complete quote-observed drops, and a restarted first-contact material comparison. No orders were placed. The 1000-run endpoint study retains per-run unique pre-close cell visits, endpoint bins and support counts; all runs resolved under its explicit synthetic assumptions. Native server sampling is 240 Hz and a separate candidate example uses 1000 Hz. Network version-three JSON preserves configurable architecture, while legacy models retain their original shape.

Staged-learning regressions cover fixed validation as datasets grow, forecast-before-settlement ordering, closed-market exclusion,
candidate retention and portable default loading. Automatic-order tests cover worst-case point reservations, configurable per-drop attempts, purchase spacing and
unknown-response ownership using synthetic transports. Subsequent authorized live learning exercised fresh-account naming,
CPU decisions, concurrent Metal fitting, fixed-cohort gating and real orders. Session account records remain local and ignored.

The subsequent staged live campaign completed 50 eligible independent drops in ten signed local checkpoints, with 26 right and 24 left
outcomes. The incumbent scored 45/50 correct (90%) and Brier 0.0805883 at the last observed-open cutoff. No candidate improved its frozen
five-round validation Brier of 0.1508151; the best new candidate scored 0.1760615, so the incumbent remains the packaged default.
All candidate weights and raw observations are retained. Saved-stage replay regenerates every score prefix and records exact input,
source, palette and artifact digests without repeating acquisition, inference or training.

Release setup generated one project-scoped Cosign generation, verified exact recovery through the selected existing 1Password vault,
projected the release-scoped GitHub secrets and independently configured public fingerprint, enabled immutable releases and removed
temporary encrypted local key files. A real public synthetic probe was signed and verified with a Sigstore v0.3 bundle and one
transparency-log inclusion entry. Draft/upload retry, inventory and independent-fingerprint regressions pass locally.
No signed tag, GitHub release or PyPI artifact has been published; the hosted release pipeline remains untested.
Homebrew's dependency check identifies Python, Poetry, Node, GitHub CLI and 1Password CLI packages needing installation or updating;
the selected project runtime and currently installed release CLIs passed the checks described above.

Manual research CI now has explicit refresh, live, train and bet routes with immutable producer inventories, separate offline rendering,
source-check gates and a results PR publisher. Local route, artifact drift, directory-link, order-budget and setup-admission regressions pass.
The existing observer is configured in default-branch-only research and betting environment secrets; both admit only master, and the
repository permits Actions PR creation while retaining read-only default token permissions. No manual research workflow was run.
Hosted research collection and bot-PR publication remain unverified until an explicit dispatch.

Docker production and development targets were built locally on Linux arm64 using the pinned Python base. Both targets passed the
offline image acceptance flow: Tini as PID 1, non-root execution, CPU weights, dependency separation, synthetic simulation/training/
evaluation/plots, host-user output mounts and cooperative SIGTERM exit 130. The development Compose profile ran 229 then-current tests
at 89.45% combined coverage. Additional registry-activation guards passed focused host checks after that run. The documented development
Ruff/mypy and locked dependency-refresh commands passed through the bound checkout and dedicated Linux environment volume. Production
Compose also read the real public 90-pin board and trained from persisted synthetic records. No game orders were executed.

Registry publishing and large image-transfer artifacts remain disabled until `BOUNCEMARKET_CONTAINER_PUBLICATION=true` is explicitly
configured. Native amd64/arm64 hosted builds, GHCR upload, anonymous pulls, registry maintenance and tagged-container adoption have not
been observed. Existing package release behavior is retained, with Docker checks added before its verified draft stage. The current
development image route is separate from permanent release packages. Homebrew inventory parsing succeeded, while existing missing or
outdated host prerequisites remain unresolved; no host software was installed or upgraded.

The offline control and simulation defaults now use the reviewed 90-pin game layout. All 100 retained round files match that physical
geometry. Two earlier nine-pin synthetic examples and their animations were replaced; the superseded bytes remain in Git history.
The replacement late-prefix control scored 256/256 at Brier 0.0090518 on simulated held-out drops, without live-game accuracy claims.
The geometry-refresh receipt retains the replaced artifact bindings.
