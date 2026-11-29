"""Deterministic embedder for unit tests. It carries no semantic meaning."""

import hashlib
import math
from collections.abc import Sequence

from code_graph_rag.embedding.application.ports import EmbeddingPort
from code_graph_rag.embedding.domain.model import Embedding, EmbeddingModelId

_BYTES_PER_COMPONENT = 4
_MAX_UINT32 = 2**32 - 1


class FakeHashEmbedder(EmbeddingPort):
    """Maps each text to a unit vector derived from SHA-256 of the text.

    The same text always gives the same vector, and different texts almost always
    give different vectors. Similarity between vectors means nothing: use it only
    to test logic around the port, never to test retrieval quality.
    """

    def __init__(self, dimension: int = 8, *, name: str = "sha256") -> None:
        self._model_id = EmbeddingModelId(provider="fake", name=name, dimension=dimension)
        self.calls: list[tuple[str, ...]] = []

    @property
    def model_id(self) -> EmbeddingModelId:
        return self._model_id

    def embed(self, text: str) -> Embedding:
        self.calls.append((text,))
        return self._vector_for(text)

    def embed_batch(self, texts: Sequence[str]) -> list[Embedding]:
        self.calls.append(tuple(texts))
        return [self._vector_for(text) for text in texts]

    def _vector_for(self, text: str) -> Embedding:
        dimension = self._model_id.dimension
        stream = bytearray()
        counter = 0
        while len(stream) < dimension * _BYTES_PER_COMPONENT:
            stream += hashlib.sha256(f"{counter}:{text}".encode()).digest()
            counter += 1
        raw = [
            int.from_bytes(stream[i : i + _BYTES_PER_COMPONENT], "big") / _MAX_UINT32 * 2.0 - 1.0
            for i in range(0, dimension * _BYTES_PER_COMPONENT, _BYTES_PER_COMPONENT)
        ]
        norm = math.sqrt(sum(value * value for value in raw)) or 1.0
        return Embedding.of((value / norm for value in raw), self._model_id)
