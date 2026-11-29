# Code Graph RAG

Reusable, open-source Python building blocks for semantic search and code-graph
retrieval over any codebase.

> Status: early skeleton. The package layout, shared kernel and tooling are in
> place; retrieval techniques are added one bounded context at a time.

## Planned techniques

- Ingestion and chunking
- Embedding
- Hybrid search (lexical + vector fusion)
- Reranking
- Graph expansion over code symbols
- RAPTOR summaries
- Tree-sitter symbol extraction

## Quick start

```bash
uv sync --extra dev
uv run --extra dev pytest -q -m 'not semantic'
```

```python
from code_graph_rag.shared_kernel import ChunkId, SymbolId

chunk = ChunkId.from_content("def run(): ...")
symbol = SymbolId.parse("src/app/service.py#Service.run")
```

## Architecture

Each technique is a bounded context with `domain`, `application`,
`infrastructure` and `interface` layers, and dependencies point inward. See
[docs/architecture.md](docs/architecture.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).
