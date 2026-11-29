"""Template bounded context.

Copy this package to start a new technique (ingestion, embedding, hybrid search, ...).
Layers, from the inside out:

- ``domain``: entities, value objects and ports. Imports only ``shared_kernel``.
- ``application``: use cases that orchestrate the domain through ports.
- ``infrastructure``: adapters that implement ports (databases, models, files).
- ``interface``: entry points (CLI, HTTP, library facade) that call use cases.

See ``docs/architecture.md`` for the dependency rule.
"""
