"""Ingestion bounded context: turns a source tree into documents and chunks.

Each file becomes a ``Document``; a ``ChunkingStrategy`` chosen per file type splits
it into ``Chunk`` entities with content-hash ids, so re-ingesting unchanged files
writes nothing. See ``docs/architecture.md`` for the layer rules.
"""
