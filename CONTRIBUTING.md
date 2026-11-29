# Contributing

Use Python 3.14 through 3.15.0 and Poetry from the repository root. The selected local and CI runtime is in `.python-version`.
System prerequisites for macOS are in `Brewfile`.

```bash
poetry sync
poetry run pre-commit install
poetry run python scripts/check.py
```

Keep runtime code in `pkg/bouncemarket/`, tests in `tests/`, and substantial tooling in `scripts/`.
Use immutable attrs records, explicit inputs, central package exceptions, complete annotations,
and Google-style docstrings with multiline triple quotes. Keep public examples synthetic.

The test runner supplies deterministic GitHub event fixtures; select another declared route with
`poetry run python scripts/check.py --suite test --event push` or `--event workflow_dispatch`.
Runtime tests use HTTPX mock transports and never place live orders.

Regenerate Markdown contents with `poetry run mdformat README.md` after editing headings.
The complete hook and CI checks discover all maintained Markdown, including nested READMEs.
The chosen TOC generator is installed from the lockfile rather than copied source.

Submit focused changes with the behavior, motivation, approach, and actual validation evidence.
Use signed commits. Preserve existing ownership rules, review contacts, and user edits.
Original project code is licensed under [Apache License 2.0](LICENSE); dependency licenses remain independent.
Do not copy third-party code without checking its exact license and attribution.

See [security reporting](SECURITY.md) for sensitive findings and [verification](docs/verification.md) for current acceptance limits.
