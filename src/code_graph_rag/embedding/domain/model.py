"""Embedding value objects and the model mismatch rule.

Ported from ai-first: ``EmbeddingParams`` (provider, model, dim) becomes
``EmbeddingModelId``; ``src/errors/EmbeddingMismatchError.ts`` becomes
``EmbeddingMismatchError``; the per-vector dimension check of
``assertEmbeddingDims`` in ``src/services/EmbeddingService.ts`` becomes an
invariant of ``Embedding``. Vectors from different embedding spaces must never be
compared, so a mismatch is refused instead of returning silently wrong results.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Self

from code_graph_rag.shared_kernel import ChunkId, DomainError


class EmbeddingError(DomainError):
    """Base class for every error raised by the embedding context."""


class EmbeddingDimensionError(EmbeddingError):
    """A vector does not have the dimension its model declares."""


class EmbeddingBatchError(EmbeddingError):
    """An embedder returned a batch that does not match the texts it was given."""


@dataclass(frozen=True, slots=True)
class EmbeddingModelId:
    """Identity of an embedding space: provider, model name and vector dimension.

    Two embeddings are comparable only when their model ids are equal.
    """

    provider: str
    name: str
    dimension: int

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise EmbeddingError("embedding model provider must not be blank")
        if not self.name.strip():
            raise EmbeddingError("embedding model name must not be blank")
        if isinstance(self.dimension, bool) or self.dimension <= 0:
            raise EmbeddingError(
                f"invalid embedding dimension {self.dimension!r}: expected a positive integer"
            )

    def require_match(self, found: "EmbeddingModelId", *, scope: str) -> None:
        """Raise ``EmbeddingMismatchError`` when ``found`` is a different embedding space."""
        if found != self:
            raise EmbeddingMismatchError(scope=scope, expected=self, found=found)

    def __str__(self) -> str:
        return f"{self.provider}/{self.name}@{self.dimension}"


class EmbeddingMismatchError(EmbeddingError):
    """Stored and query embeddings come from different models.

    Returning vectors from the wrong embedding space yields silently wrong
    retrieval, so the operation is refused.
    """

    def __init__(self, *, scope: str, expected: EmbeddingModelId, found: EmbeddingModelId) -> None:
        super().__init__(f"embedding mismatch in {scope}: expected {expected}, found {found}")
        self.scope = scope
        self.expected = expected
        self.found = found


@dataclass(frozen=True, slots=True)
class Embedding:
    """A vector together with the model that produced it."""

    vector: tuple[float, ...]
    model: EmbeddingModelId

    def __post_init__(self) -> None:
        if len(self.vector) != self.model.dimension:
            raise EmbeddingDimensionError(
                f"vector has dimension {len(self.vector)}, model {self.model} "
                f"expects {self.model.dimension}"
            )
        for index, value in enumerate(self.vector):
            if isinstance(value, bool) or not math.isfinite(value):
                raise EmbeddingError(f"vector[{index}] = {value!r} is not a finite number")
        object.__setattr__(self, "vector", tuple(float(value) for value in self.vector))

    @classmethod
    def of(cls, values: Iterable[float], model: EmbeddingModelId) -> Self:
        """Build an embedding from any iterable of numbers."""
        return cls(tuple(values), model)

    @property
    def dimension(self) -> int:
        return len(self.vector)


@dataclass(frozen=True, slots=True)
class ChunkToEmbed:
    """Text of a chunk waiting for its embedding."""

    chunk_id: ChunkId
    text: str

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise EmbeddingError(f"chunk {self.chunk_id} has blank text")

    @classmethod
    def from_text(cls, text: str) -> Self:
        """Build the chunk with the content-derived id used across the library."""
        return cls(ChunkId.from_content(text), text)


@dataclass(frozen=True, slots=True)
class EmbeddedChunk:
    """A chunk id paired with its embedding."""

    chunk_id: ChunkId
    embedding: Embedding
