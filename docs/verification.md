# Repository verification inventory

Local source, physics, acquisition, and study validation refreshed on 2026-11-28 (America/New_York).
Unchanged protocol and host-setting observations retain their 2026-11-27 evidence. Hosted CI and local checks have separate status.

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
| Package boundaries        | Seven responsibility packages; separate live scoring/rendering; 32 lightweight CLI leaves, including mesh, likelihood, contact, corner and saved-study rendering.                                     | Fresh-interpreter help, scientific layering, module-entrypoint and campaign integration checks pass.                                    |
| Rendering provenance      | Moved calculation, chart, and styling sources use package-relative resource bindings, with exact-byte and unsupported-path regressions.                                                               | Local receipt checks and installed wheel resource reads pass.                                                                           |
| Optional figures          | White TLP-themed plots, separated Brier captions, strong-log mesh GIFs and 1000-run pre-close endpoint heatmaps.                                                                                      | Generated with source/palette/artifact receipts.                                                                                        |
| Observer configuration    | Salted username/server derivation; encrypted GnuPG inputs; private permissions; no overwrite; existing UUID precedence.                                                                               | Synthetic tests and actual encrypted recovery pass.                                                                                     |
| Public protocol           | Board/schema tests, chunked SSE filtering, endpoint inventory, time/count limits, and owned-client cleanup.                                                                                           | Local tests and bounded live reads pass.                                                                                                |
| Player orders             | Synthetic accepted, rejected, and uncertain outcomes; exactly one POST and no retry.                                                                                                                  | No live orders executed.                                                                                                                |
| Python quality            | Ruff, strict mypy, docstrings, exports, offline schemas, and workflow/ShellCheck; Git inventory excludes deleted paths while retaining broken-link failures.                                          | Quality checks and deletion/broken-link regressions pass on maintained Git inputs.                                                      |
| Python runtime            | `>=3.14,<=3.15`; local and CI selection is Python 3.14.10, with matching formatter and type-checker targets.                                                                                          | All 224 tests pass on 3.14.10; 3.15.0 execution remains unverified.                                                                     |
| Documentation tooling     | Locked Markdown structure/prose, KaTeX/MathJax, Mermaid and ESLint checks; six parser/runtime regressions; shared asdf/CI Node pin and read-only TOC stage.                                           | Hooks pass; npm audit reports zero vulnerabilities.                                                                                     |
| Tests and coverage        | 224 tests under synthetic pull-request context on Python 3.14.10; XML covers package statements and branches.                                                                                         | 89.50% combined coverage passes the 85% gate locally; hosted run unverified at preparation.                                             |
| Package adoption          | All 125 Python modules are included in wheel/sdist; six packaged assets/schemas, typed marker and Apache license; CPU study runs from a separate wheel installation target.                           | Both local builds, package-byte verification, and installed module smoke check pass; no package published.                              |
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

The project has no service listener, container, Helm chart, database, cloud deployment, GPU job, or downstream release consumer.
Those acceptance surfaces do not apply. Automated hosted coverage-badge publication and the optional repository intent graph
integration are not established. Passing tests and generated figures do not certify complete repository compliance or general prediction quality.

New local evidence includes 41 stationary rounded launch prefixes, symmetric corner threshold sensitivity, ten additional complete quote-observed drops, and a restarted first-contact material comparison. No orders were placed. The 1000-run endpoint study retains per-run unique pre-close cell visits, endpoint bins and support counts; all runs resolved under its explicit synthetic assumptions. Native server sampling is 240 Hz and a separate candidate example uses 1000 Hz. Network version-three JSON preserves configurable architecture, while legacy models retain their original shape.

Staged-learning regressions cover fixed validation as datasets grow, forecast-before-settlement ordering, closed-market exclusion,
candidate retention and portable default loading. Automatic-order tests cover worst-case point reservations, one attempt per drop and
unknown-response ownership using synthetic transports. No automatic order has been executed against the game.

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
repository permits Actions PR creation while retaining read-only default token permissions. No research workflow or live order was run.
Hosted collection and bot-PR publication remain unverified until the reviewed workflow reaches master and is manually dispatched.

The offline control and simulation defaults now use the reviewed 90-pin game layout. All 100 retained round files match that physical
geometry. Two earlier nine-pin synthetic examples and their animations were replaced; the superseded bytes remain in Git history.
The replacement late-prefix control scored 256/256 at Brier 0.0090518 on simulated held-out drops, without live-game accuracy claims.
The geometry-refresh receipt retains the replaced artifact bindings.
