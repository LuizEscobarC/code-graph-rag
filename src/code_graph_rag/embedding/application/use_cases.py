"""Use cases of the embedding context: embed chunks for indexing, embed a query."""

from collections.abc import Sequence

from code_graph_rag.embedding.application.ports import EmbeddingPort
from code_graph_rag.embedding.domain.model import (
    ChunkToEmbed,
    EmbeddedChunk,
    Embedding,
    EmbeddingBatchError,
    EmbeddingError,
    EmbeddingModelId,
)

DEFAULT_BATCH_SIZE = 32


def _check_batch(
    embedder: EmbeddingPort, texts: Sequence[str], embeddings: Sequence[Embedding]
) -> None:
    if len(embeddings) != len(texts):
        raise EmbeddingBatchError(
            f"embedder {embedder.model_id} returned {len(embeddings)} embeddings "
            f"for {len(texts)} texts"
        )
    for embedding in embeddings:
        embedder.model_id.require_match(embedding.model, scope="embedder output")


class EmbedChunks:
    """Embed chunks in batches of at most ``batch_size`` texts.

    Batching keeps each call to the embedder small, like the client-side sub-batch
    of ai-first ``EmbeddingService``. When ``expected_model`` is given (the model
    an existing index was built with), a different embedder model is refused
    before any text is sent.
    """

    def __init__(
        self,
        embedder: EmbeddingPort,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        expected_model: EmbeddingModelId | None = None,
    ) -> None:
        if isinstance(batch_size, bool) or batch_size <= 0:
            raise EmbeddingError(f"invalid batch size {batch_size!r}: expected a positive integer")
        self._embedder = embedder
        self._batch_size = batch_size
        self._expected_model = expected_model

    def execute(self, chunks: Sequence[ChunkToEmbed]) -> list[EmbeddedChunk]:
        if self._expected_model is not None:
            self._expected_model.require_match(self._embedder.model_id, scope="embed chunks")
        embedded: list[EmbeddedChunk] = []
        for start in range(0, len(chunks), self._batch_size):
            batch = chunks[start : start + self._batch_size]
            texts = [chunk.text for chunk in batch]
            embeddings = self._embedder.embed_batch(texts)
            _check_batch(self._embedder, texts, embeddings)
            embedded.extend(
                EmbeddedChunk(chunk.chunk_id, embedding)
                for chunk, embedding in zip(batch, embeddings, strict=True)
            )
        return embedded


class EmbedQuery:
    """Embed a search query in the same space as the stored chunks.

    ``stored_model`` is the model the index was built with. A query embedder of a
    different model raises ``EmbeddingMismatchError`` instead of returning vectors
    that cannot be compared with the index.
    """

    def __init__(self, embedder: EmbeddingPort, *, stored_model: EmbeddingModelId) -> None:
        self._embedder = embedder
        self._stored_model = stored_model

    def execute(self, query: str) -> Embedding:
        if not query.strip():
            raise EmbeddingError("query must not be blank")
        self._stored_model.require_match(self._embedder.model_id, scope="embed query")
        embedding = self._embedder.embed(query)
        self._stored_model.require_match(embedding.model, scope="embed query output")
        return embedding
