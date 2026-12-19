# Contributing

Issues and pull requests are welcome. For a larger change (a new artifact kind, a new engine stage, a change to the post contract) open an issue first.

## Setup

```bash
poetry install --with dev
```

Python 3.12+ and the Poetry version pinned in `.github/workflows/ci.yml`. The tests need no AWS account, credentials or network: AWS is mocked with moto, HTTP with `responses` and httpx mock transports, GitHub with fake repository objects, and `tests/conftest.py` blocks outside connections.

## Checks

```bash
scripts/check.sh          # what CI runs: ruff, black, mypy, lint-imports, pytest with the coverage gate
scripts/check.sh lint
scripts/check.sh test -x  # extra arguments go to pytest
```

CI also runs pip-audit, a gitleaks scan of the history, a Docker build and a CDK synth. A pull request should pass `scripts/check.sh`.

`pre-commit install` (with `pipx install pre-commit`) runs the fast part before each commit: ruff, black, the import contracts, the lock check, YAML/JSON syntax, large files and gitleaks on the staged changes (`.pre-commit-config.yaml`). A finding that is not a secret (an invented key in a test fixture) goes in `.gitleaksignore` by its fingerprint.

## Conventions

- Layers: the domain is pure, the application imports the domain only, adapters hold the SDKs; `pyproject.toml` (`[tool.importlinter]`) is the rule and [docs/architecture.md](./docs/architecture.md) the overview.
- A behaviour change comes with a test; a bug fix with a test that failed before it.
- Blog rules are data: a new rule that is a list or a limit goes in the post conventions spec (`assets/post_conventions.yml` for the reference blog), not in code.
- Code, comments, docstrings, commit messages and the English docs are in English. The design notes in `docs/design.md`, `docs/engine.md` and `docs/adr/` are the maintainer's, in Korean; update them when you change what they describe, or say so in the pull request.
- Commit messages follow the repository's history: `feat:`, `fix:`, `docs:`, `test:`, `ci:`, `chore:`, `build(deps):`, with a body that says why.
- Add a line to [CHANGELOG.md](./CHANGELOG.md) for a user-visible change.
- Prompt examples are invented: never name an item of the evaluation set (`eval/sets/`); a test checks this.
- Paid runs (Bedrock, Upstage, `eval.claim_replay run`) are never part of the test suite.

## License

By contributing you agree that your contribution is licensed under the [MIT License](./LICENSE).
