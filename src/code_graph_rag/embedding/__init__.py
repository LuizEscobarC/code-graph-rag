"""Embedding context: turns chunk and query text into vectors through one port.

- ``domain``: ``Embedding``, ``EmbeddingModelId`` and the mismatch rule.
- ``application``: ``EmbeddingPort`` and the ``EmbedChunks`` / ``EmbedQuery`` use cases.
- ``infrastructure``: adapters that implement ``EmbeddingPort``.
"""
