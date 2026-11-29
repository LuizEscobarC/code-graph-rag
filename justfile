# Development tasks for code-graph-rag.

# Run the test suite without semantic tests (they need a GPU host).
test:
    uv run --extra dev pytest -q -m 'not semantic'

# Lint and check formatting.
lint:
    uv run --extra dev ruff check .
    uv run --extra dev ruff format --check .

# Type-check the package in strict mode.
typecheck:
    uv run --extra dev mypy src

# Run every check.
check: lint typecheck test
