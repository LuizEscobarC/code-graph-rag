"""Unit tests for the embedding domain, port, use cases and FakeHashEmbedder.

Nothing here runs a real model: FakeHashEmbedder vectors carry no meaning.
"""

import math
from collections.abc import Sequence

import pytest

from code_graph_rag.embedding.application import EmbedChunks, EmbeddingPort, EmbedQuery
from code_graph_rag.embedding.domain import (
    ChunkToEmbed,
    Embedding,
    EmbeddingBatchError,
    EmbeddingDimensionError,
    EmbeddingError,
    EmbeddingMismatchError,
    EmbeddingModelId,
)
from code_graph_rag.embedding.infrastructure import FakeHashEmbedder
from code_graph_rag.shared_kernel import ChunkId, DomainError, Port

BGE_M3 = EmbeddingModelId(provider="local", name="BAAI/bge-m3", dimension=1024)
FAKE_8 = EmbeddingModelId(provider="fake", name="sha256", dimension=8)


# --- EmbeddingModelId -------------------------------------------------------


def test_model_id_equality_covers_provider_name_and_dimension() -> None:
    assert EmbeddingModelId("local", "BAAI/bge-m3", 1024) == BGE_M3
    assert EmbeddingModelId("remote", "BAAI/bge-m3", 1024) != BGE_M3
    assert EmbeddingModelId("local", "other", 1024) != BGE_M3
    assert EmbeddingModelId("local", "BAAI/bge-m3", 768) != BGE_M3


def test_model_id_str() -> None:
    assert str(BGE_M3) == "local/BAAI/bge-m3@1024"


@pytest.mark.parametrize(
    ("provider", "name", "dimension"),
    [("", "m", 8), ("  ", "m", 8), ("p", "", 8), ("p", "m", 0), ("p", "m", -3), ("p", "m", True)],
)
def test_model_id_rejects_invalid_values(provider: str, name: str, dimension: int) -> None:
    with pytest.raises(EmbeddingError):
        EmbeddingModelId(provider, name, dimension)


def test_errors_derive_from_domain_error() -> None:
    for error in (EmbeddingDimensionError, EmbeddingBatchError, EmbeddingMismatchError):
        assert issubclass(error, EmbeddingError)
    assert issubclass(EmbeddingError, DomainError)


# --- mismatch rule ----------------------------------------------------------


def test_require_match_accepts_same_model() -> None:
    BGE_M3.require_match(EmbeddingModelId("local", "BAAI/bge-m3", 1024), scope="test")


def test_require_match_raises_typed_error_with_details() -> None:
    with pytest.raises(EmbeddingMismatchError) as caught:
        BGE_M3.require_match(FAKE_8, scope="index chunks")
    error = caught.value
    assert error.scope == "index chunks"
    assert error.expected == BGE_M3
    assert error.found == FAKE_8
    assert "index chunks" in str(error)
    assert str(BGE_M3) in str(error)
    assert str(FAKE_8) in str(error)


# --- Embedding --------------------------------------------------------------


def test_embedding_keeps_vector_and_model() -> None:
    embedding = Embedding.of([1, 0, 0, 0, 0, 0, 0, 0], FAKE_8)
    assert embedding.vector == (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert all(isinstance(value, float) for value in embedding.vector)
    assert embedding.dimension == 8
    assert embedding.model == FAKE_8


def test_embedding_rejects_wrong_dimension() -> None:
    with pytest.raises(EmbeddingDimensionError):
        Embedding.of([0.1] * 384, BGE_M3)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True])
def test_embedding_rejects_non_finite_components(bad: float) -> None:
    with pytest.raises(EmbeddingError):
        Embedding.of([0.0] * 7 + [bad], FAKE_8)


def test_embedding_is_immutable() -> None:
    embedding = Embedding.of([0.0] * 8, FAKE_8)
    with pytest.raises(AttributeError):
        embedding.vector = ()  # type: ignore[misc]


# --- ChunkToEmbed -----------------------------------------------------------


def test_chunk_from_text_uses_content_hash_id() -> None:
    chunk = ChunkToEmbed.from_text("def f(): pass")
    assert chunk.chunk_id == ChunkId.from_content("def f(): pass")


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_chunk_rejects_blank_text(text: str) -> None:
    with pytest.raises(EmbeddingError):
        ChunkToEmbed(ChunkId.from_content("x"), text)


# --- EmbeddingPort and FakeHashEmbedder -------------------------------------


def test_embedding_port_is_abstract() -> None:
    assert issubclass(EmbeddingPort, Port)
    with pytest.raises(TypeError):
        EmbeddingPort()  # type: ignore[abstract]


def test_fake_embedder_implements_the_port() -> None:
    embedder = FakeHashEmbedder(dimension=16)
    assert isinstance(embedder, EmbeddingPort)
    assert embedder.dimension == 16
    assert embedder.model_id == EmbeddingModelId("fake", "sha256", 16)


def test_fake_embedder_is_deterministic() -> None:
    assert FakeHashEmbedder().embed("hello") == FakeHashEmbedder().embed("hello")


def test_fake_embedder_differs_per_text() -> None:
    embedder = FakeHashEmbedder()
    assert embedder.embed("hello").vector != embedder.embed("world").vector


@pytest.mark.parametrize("dimension", [1, 7, 8, 9, 64, 1024])
def test_fake_embedder_returns_unit_vectors_of_its_dimension(dimension: int) -> None:
    embedding = FakeHashEmbedder(dimension=dimension).embed("text")
    assert embedding.dimension == dimension
    assert math.isclose(math.fsum(v * v for v in embedding.vector), 1.0, rel_tol=1e-9)


def test_fake_embedder_batch_matches_single_calls() -> None:
    embedder = FakeHashEmbedder()
    texts = ["a", "b", "c"]
    assert embedder.embed_batch(texts) == [embedder.embed(text) for text in texts]


def test_fake_embedder_name_changes_the_model() -> None:
    assert FakeHashEmbedder(name="other").model_id != FakeHashEmbedder().model_id


# --- EmbedChunks ------------------------------------------------------------


def _chunks(count: int) -> list[ChunkToEmbed]:
    return [ChunkToEmbed.from_text(f"chunk {index}") for index in range(count)]


def test_embed_chunks_returns_one_embedding_per_chunk_in_order() -> None:
    embedder = FakeHashEmbedder()
    chunks = _chunks(5)
    result = EmbedChunks(embedder, batch_size=2).execute(chunks)
    assert [item.chunk_id for item in result] == [chunk.chunk_id for chunk in chunks]
    assert [item.embedding for item in result] == [embedder.embed(c.text) for c in chunks]


@pytest.mark.parametrize(
    ("count", "batch_size", "expected_sizes"),
    [(5, 2, [2, 2, 1]), (4, 2, [2, 2]), (3, 32, [3]), (1, 1, [1]), (0, 4, [])],
)
def test_embed_chunks_splits_into_batches(
    count: int, batch_size: int, expected_sizes: list[int]
) -> None:
    embedder = FakeHashEmbedder()
    EmbedChunks(embedder, batch_size=batch_size).execute(_chunks(count))
    assert [len(call) for call in embedder.calls] == expected_sizes


@pytest.mark.parametrize("batch_size", [0, -1, True])
def test_embed_chunks_rejects_invalid_batch_size(batch_size: int) -> None:
    with pytest.raises(EmbeddingError):
        EmbedChunks(FakeHashEmbedder(), batch_size=batch_size)


def test_embed_chunks_refuses_embedder_of_other_model_before_calling_it() -> None:
    embedder = FakeHashEmbedder()
    use_case = EmbedChunks(embedder, expected_model=BGE_M3)
    with pytest.raises(EmbeddingMismatchError):
        use_case.execute(_chunks(2))
    assert embedder.calls == []


def test_embed_chunks_accepts_embedder_of_expected_model() -> None:
    embedder = FakeHashEmbedder()
    result = EmbedChunks(embedder, expected_model=embedder.model_id).execute(_chunks(2))
    assert len(result) == 2


class _ShortBatchEmbedder(FakeHashEmbedder):
    """Drops the last embedding of each batch, like a broken remote worker."""

    def embed_batch(self, texts: Sequence[str]) -> list[Embedding]:
        return super().embed_batch(texts)[:-1]


class _WrongModelEmbedder(FakeHashEmbedder):
    """Declares one model but returns vectors of another of the same dimension."""

    def _other(self, embedding: Embedding) -> Embedding:
        return Embedding(embedding.vector, EmbeddingModelId("fake", "impostor", self.dimension))

    def embed(self, text: str) -> Embedding:
        return self._other(super().embed(text))

    def embed_batch(self, texts: Sequence[str]) -> list[Embedding]:
        return [self._other(embedding) for embedding in super().embed_batch(texts)]


def test_embed_chunks_rejects_short_batch() -> None:
    with pytest.raises(EmbeddingBatchError):
        EmbedChunks(_ShortBatchEmbedder()).execute(_chunks(3))


def test_embed_chunks_rejects_output_of_other_model() -> None:
    with pytest.raises(EmbeddingMismatchError):
        EmbedChunks(_WrongModelEmbedder()).execute(_chunks(2))


# --- EmbedQuery -------------------------------------------------------------


def test_embed_query_returns_embedding_in_stored_space() -> None:
    embedder = FakeHashEmbedder()
    embedding = EmbedQuery(embedder, stored_model=embedder.model_id).execute("find foo")
    assert embedding == embedder.embed("find foo")


def test_embed_query_raises_mismatch_when_stored_model_differs() -> None:
    embedder = FakeHashEmbedder()
    with pytest.raises(EmbeddingMismatchError) as caught:
        EmbedQuery(embedder, stored_model=BGE_M3).execute("find foo")
    assert caught.value.expected == BGE_M3
    assert caught.value.found == embedder.model_id
    assert embedder.calls == []


def test_embed_query_rejects_output_of_other_model() -> None:
    embedder = _WrongModelEmbedder()
    with pytest.raises(EmbeddingMismatchError):
        EmbedQuery(embedder, stored_model=embedder.model_id).execute("find foo")


@pytest.mark.parametrize("query", ["", "  "])
def test_embed_query_rejects_blank_query(query: str) -> None:
    with pytest.raises(EmbeddingError):
        EmbedQuery(FakeHashEmbedder(), stored_model=FAKE_8).execute(query)
