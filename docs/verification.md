# Repository verification inventory

Local source validation refreshed on 2026-11-28 (America/New_York). Live, protocol, and host observations retain
their 2026-11-27 evidence. Hosted CI and local checks have separate status.

| Contract                  | Evidence                                                                                                                                                         | Status                                                                                              |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| CPU study                 | Independent synthetic trajectories; explicit CPU parameters/tensors; deterministic seeds.                                                                        | Local tests and packaged CLI pass.                                                                  |
| Round lifecycle           | Launch, contiguous motion, bottom evidence, and new settlement; reset/gap/cancellation regressions.                                                              | Local tests pass; three complete live examples retained.                                            |
| Live observation          | 604, 536, and 569 frames; 57 forecasts committed before settlement.                                                                                              | Three-drop pilot complete; no orders placed.                                                        |
| NN online score           | Accuracy 0.6667 across 57 forecasts from three drops; Brier 0.3349, versus 0.25 for constant P(right)=0.50.                                                      | Small pilot; correlated prefixes do not become 57 independent drops.                                |
| Historical replay         | One public 762-frame replay with its separate published result; terminal contact bracketed.                                                                      | Imported and analyzed; historical board revision and receipt timing unavailable.                    |
| Physical identification   | Collision-free fitting and contact inference, checked against independent analytic gravity/drag laws.                                                            | Local regressions pass; hidden spin, solver, and noise remain unidentified.                         |
| Matched method comparison | Position, velocity, and acceleration variants share source fingerprints, partitions, labels, and cutoffs; external live sample reused across all five variants.  | Local regressions and saved studies pass.                                                           |
| Brier decomposition       | Reliability, resolution, and uncertainty share one fixed drop cohort and causal motion-time cutoffs; exact grouping and optional explicit rounding are separate. | Analytic/property/causality tests and stored three-drop online/replay studies pass.                 |
| Motion identity           | Float-annotated geometry is normalized before hashing; JSON round trips preserve renamed-training exclusion.                                                     | Regression passes; older model binding contracts remain labeled as legacy.                          |
| Package boundaries        | Seven responsibility packages; separate live scoring/rendering; all 21 CLI leaves match their earlier flags, defaults, choices, and option ownership.            | Fresh-interpreter help, scientific layering, and module-entrypoint checks pass.                     |
| Rendering provenance      | Moved calculation, chart, and styling sources use package-relative resource bindings, with exact-byte and unsupported-path regressions.                          | Local receipt checks and installed wheel resource reads pass.                                       |
| Optional figures          | TLP-themed trajectory, velocity, acceleration, timing, residuals, distributions, NN confidence/depth, and feature comparisons.                                   | Generated with source/palette/artifact receipts.                                                    |
| Observer configuration    | Salted username/server derivation; encrypted GnuPG inputs; private permissions; no overwrite; existing UUID precedence.                                          | Synthetic tests and actual encrypted recovery pass.                                                 |
| Public protocol           | Board/schema tests, chunked SSE filtering, endpoint inventory, time/count limits, and owned-client cleanup.                                                      | Local tests and bounded live reads pass.                                                            |
| Player orders             | Synthetic accepted, rejected, and uncertain outcomes; exactly one POST and no retry.                                                                             | No live orders executed.                                                                            |
| Python quality            | Ruff, strict mypy, docstrings, exports, offline schemas, and workflow/ShellCheck; Git inventory excludes deleted paths while retaining broken-link failures.     | Quality checks and deletion/broken-link regressions pass on maintained Git inputs.                  |
| Python runtime            | `>=3.14,<=3.15`; local and CI selection is Python 3.14.10, with matching formatter and type-checker targets.                                                     | Lock validation and all 176 tests pass on 3.14.10; 3.15.0 execution remains unverified.             |
| Documentation tooling     | Locked Markdown structure/prose, KaTeX/MathJax, Mermaid and ESLint checks; six parser/runtime regressions; shared asdf/CI Node pin and read-only TOC stage.      | Hooks pass; npm audit reports zero vulnerabilities.                                                 |
| Tests and coverage        | 176 tests under synthetic pull-request context on Python 3.14.10; XML covers package statements and branches.                                                    | 90.80% combined coverage passes the 85% gate locally; hosted run unverified at preparation.         |
| Package adoption          | All 93 Python modules match exact source bytes in wheel/sdist; four packaged assets/schemas; prior round/model JSON read by the installed CPU package.           | Both builds and isolated console/module entrypoints pass with locked dependency files reused.       |
| Review routing            | Scoped CODEOWNERS, pinned syntax/path validator, eligible owner with repository admin permission.                                                                | Local validation passes; branch protection is not configured.                                       |
| Vulnerability reports     | GitHub private vulnerability reporting setting.                                                                                                                  | Enabled and verified.                                                                               |
| macOS system inventory    | brew bundle check --file=Brewfile --verbose.                                                                                                                     | Python, Poetry, and Node formulae require installation or updating; selected project runtimes work. |
| Release and license       | No package, release, or tag published; no redistribution license selected.                                                                                       | Explicit release and license decisions remain.                                                      |

Reproduce the source, documentation, workflow, test, coverage, and build checks from the repository root:

```bash
poetry run python scripts/check.py
poetry run pre-commit run --all-files --hook-stage pre-push
```

The next live validation sample is seven independent drops, pending a later run. Capture it once and reuse those same records
across methods through `feature-study --evaluation-dataset`, preserving matching input fingerprints and observation cutoffs.
No additional seven-drop capture was run during this pilot.

The project has no service listener, container, Helm chart, database, cloud deployment, GPU job, or downstream release consumer.
Those acceptance surfaces do not apply. Automated hosted coverage-badge publication and the optional repository intent/ownership
integration are not established. Passing tests and generated figures do not certify complete repository compliance or general prediction quality.
