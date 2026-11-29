# Architecture

code-graph-rag is a library of retrieval techniques: ingestion, embedding, hybrid
search, reranking, graph expansion, RAPTOR and tree-sitter extraction. Each
technique is one **bounded context**, a package under `src/code_graph_rag/`.

## Layout

```text
src/code_graph_rag/
  shared_kernel/      ids, scores, DomainError, Port, Clock (stdlib only)
  composition/        composition root: Settings and build_container
  context_template/   empty template for a new context
    domain/           entities, value objects, ports
    application/      use cases
    infrastructure/   adapters that implement ports
    interface/        entry points (CLI, HTTP, library facade)
```

To start a new technique, copy `context_template/` to a new package named after
the technique and fill the layers.

## Dependency rule

Dependencies point inward:

```text
interface -> application -> domain -> shared_kernel
infrastructure -> application / domain (implements their ports)
composition -> everything (the only place that names concrete adapters)
```

- `domain` imports only the standard library, `shared_kernel` and its own context's
  `domain`. It never imports `application`, `infrastructure`, `interface` or
  `composition`.
- `shared_kernel` follows the same rule.
- Ports are abstract classes derived from `shared_kernel.Port`. Adapters live in
  `infrastructure` and are bound to ports only in `composition`.
- New behavior is added with a new adapter or a new use case, not by editing code
  that works (open/closed principle).

`tests/architecture/test_dependency_rule.py` enforces the domain rule with the
stdlib `ast` module. It scans every `*/domain` package, so new contexts are
covered without configuration.

## Slice order

Each technique is delivered as horizontal slices:

1. `domain` and `application`, with unit tests that use fakes.
2. `infrastructure` adapters and the `composition` wiring.
3. `interface` entry points.

## Semantic tests

Tests that need an embedding model, a reranker or an LLM are marked
`@pytest.mark.semantic`. They are skipped by the default test command until a GPU
host is available. Semantic behavior is never claimed as tested without them.
