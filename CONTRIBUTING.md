# Contributing

## Setup

Install [uv](https://docs.astral.sh/uv/) and, optionally, [just](https://just.systems/).

```bash
uv sync --extra dev
```

## Checks

```bash
just check            # or run the three commands below
uv run --extra dev ruff check .
uv run --extra dev mypy src
uv run --extra dev pytest -q -m 'not semantic'
```

All three must pass before a pull request is merged.

## Rules

- Everything is written in English: code, identifiers, docs and commits.
- Python 3.12+, full type hints, `mypy --strict` clean.
- One class per responsibility. Follow the dependency rule in
  [docs/architecture.md](docs/architecture.md).
- Extend through ports and adapters instead of editing working code.
- Tests that need models or an LLM are marked `semantic`.
- Short commit messages in the imperative mood.
- Never commit credentials, private data or client code.

## License

By contributing you agree that your contributions are licensed under the
Apache License 2.0.
