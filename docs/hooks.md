# Development hooks

The hook suite uses this checkout's locked Python and JavaScript tools. Install Python 3.14, Poetry, and Node 26
as recorded in `.python-version` and `.tool-versions`. On macOS, `brew bundle install --file=Brewfile` supplies the system prerequisites.

The Node pin in `.tool-versions` is shared by asdf and CI. With asdf installed, `asdf install` installs that selected runtime.

Run from the repository root:

```bash
poetry sync
npm --prefix scripts/documentation ci --ignore-scripts
poetry run pre-commit install --install-hooks
poetry run pre-commit run --all-files
```

`pre-commit install` installs both commit and push hooks. The pinned ownership validator uses the declared Go toolchain
in an isolated pre-commit environment. The default application environment uses CPU dependencies;
the [optional CUDA extra](neural-runtime.md) is selected only for explicit Nvidia execution.

## Hook coverage

Markdown structure checks permit `details` and `summary` for GitHub study dropdowns. Other inline HTML remains subject to MD033.

Each named check runs through `scripts/check.py`, which supplies the project interpreter, synthetic GitHub event context,
and INFO audit logs on stderr. `--debug` enables diagnostic logging. The ownership validator has its own isolated hook environment.

| Hook                           | Contract                                                                           |
| ------------------------------ | ---------------------------------------------------------------------------------- |
| `pydocstyle`                   | Google-style documentation across Python source, scripts, and tests.               |
| `pydoclint`                    | Typed argument and result sections matching function signatures.                   |
| `docstring-layout`             | Opening and closing triple double quotes on separate lines.                        |
| `public-exports`               | Literal, unique, bound `__all__` names in runtime package initializers.            |
| `ruff-check`                   | Python lint and import rules.                                                      |
| `ruff-format`                  | Python formatting freshness.                                                       |
| `mypy`                         | Whole-project strict type checking.                                                |
| `schema-artifacts`             | Packaged JSON Schema definitions and the reviewed real game-board snapshot.        |
| `event-routes`                 | Synthetic fixtures for every declared CI trigger, plus portable skill metadata.    |
| `documentation-contents`       | Regenerate every root or nested README's bounded table of contents at commit time. |
| `documentation-contents-check` | Read-only README freshness validation at pre-push and in CI.                       |
| `markdown-format`              | Markdown, YAML frontmatter, and navigation formatting.                             |
| `documentation-syntax`         | Parsed math expressions in KaTeX and MathJax.                                      |
| `mermaid-check`                | Fenced diagrams and standalone `.mmd` or `.mermaid` definitions.                   |
| `markdown-structure`           | Markdown heading hierarchy, table shape, and standard structural rules.            |
| `documentation-prose`          | Repeated words and indefinite-article grammar in prose.                            |
| `javascript`                   | ESLint for maintained documentation tooling.                                       |
| `documentation-contracts`      | Positive and negative parser regressions, including literal-code preservation.     |
| `actionlint`                   | GitHub workflow syntax and embedded Bash checked by the locked ShellCheck binary.  |
| `codeowners`                   | Complete ownership-map syntax, duplicate patterns, and matching paths.             |
| `ci-dependency-contracts`      | Hook coverage, stage separation, event routes, and source-validator regressions.   |
| `tests`                        | The full Python suite under a synthetic pull-request event, at pre-push.           |

Ordinary quality hooks run at commit, pre-push, and manual stages. The two README hooks have separate updating and checking stages.
Full tests run independently in CI's test job. The quality job installs the npm lockfile and runs the manual hook stage,
which checks README freshness without rewriting files.

## Focused commands

```bash
poetry run python scripts/check.py --check mypy
poetry run python scripts/check.py --check documentation-contents --write
poetry run python scripts/check.py --suite quality
poetry run pre-commit run --all-files --hook-stage manual
poetry run pre-commit run --all-files --hook-stage pre-push
```

`--check` accepts repeated names. `--write` is restricted to the dedicated README updater. Review regenerated changes and stage them explicitly.
The quality suite and individual hooks dispatch the same checks; the manual stage is the read-only CI entrypoint.

## Input boundaries

Discovery uses tracked and nonignored Git sources, including intended new files. Dependencies, captures, caches, and study outputs remain excluded.
Python layout checks inspect actual docstring nodes. Export checks apply to runtime package initializers; ordinary module-level data remains untouched.
Schema validation uses an explicit offline registry; unknown references fail without network retrieval.

Markdown parsers preserve ordinary code fences and inline code. Math checks cover dollar-delimited expressions, GitHub's backtick variant,
and `math` fences. MathJax compiles the base, AMS, and newcommand packages without typesetting or loading fonts.
Both engines validate independent expression contexts. Mermaid parses definitions in a local DOM without rendering a browser page.
These checks establish supported syntax; rendered layout and mathematical correctness require their own review.
See the [GitHub math syntax](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions)
and [Mermaid parsing API](https://mermaid.js.org/config/usage.html#syntax-validation-without-rendering).

Chart generation, cloud permissions, operator E2E inventories, service compilers, manuscript evidence, and standalone shell-function checks
have no matching maintained inputs in this repository and are omitted. Embedded workflow shell is covered by `actionlint`.
The hooks use public third-party packages and repository-owned adapters, with no organization-specific compiler, service, endpoint, or shared checkout dependency.
