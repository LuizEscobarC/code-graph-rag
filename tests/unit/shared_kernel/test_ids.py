import hashlib
import math

import pytest

from code_graph_rag.shared_kernel import (
    ChunkId,
    DocumentId,
    DomainError,
    FilePath,
    ProjectId,
    Score,
    SymbolId,
    sha256_hex,
)


def test_sha256_matches_hashlib() -> None:
    assert sha256_hex("héllo") == hashlib.sha256("héllo".encode()).hexdigest()


@pytest.mark.parametrize("value", ["code-graph-rag", "a", "p1-x2"])
def test_project_id_accepts_kebab_case(value: str) -> None:
    assert str(ProjectId(value)) == value


@pytest.mark.parametrize("value", ["", "Code", "a_b", "-a", "a-", "a--b", "a b"])
def test_project_id_rejects_other_shapes(value: str) -> None:
    with pytest.raises(DomainError):
        ProjectId(value)


def test_chunk_id_from_content_is_stable() -> None:
    assert ChunkId.from_content("x") == ChunkId.from_content("x")
    assert ChunkId.from_content("x").value == sha256_hex("x")
    assert ChunkId.from_content("x") != ChunkId.from_content("y")


def test_content_ids_of_different_kinds_are_not_equal() -> None:
    assert DocumentId.from_content("x") != ChunkId.from_content("x")  # type: ignore[comparison-overlap]


@pytest.mark.parametrize("value", ["", "abc", "A" * 64, "g" * 64, "a" * 65])
def test_content_id_rejects_non_sha256(value: str) -> None:
    with pytest.raises(DomainError, match="ChunkId"):
        ChunkId(value)


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [("src/a.py", "src/a.py"), ("./src//a.py", "src/a.py"), ("src\\a.py", "src/a.py")],
)
def test_file_path_normalizes(raw: str, normalized: str) -> None:
    assert FilePath(raw).value == normalized
    assert FilePath(raw) == FilePath(normalized)


@pytest.mark.parametrize("raw", ["", ".", "/etc/passwd", "../a.py", "a/../../b", "a#b.py"])
def test_file_path_rejects_unsafe(raw: str) -> None:
    with pytest.raises(DomainError):
        FilePath(raw)


def test_symbol_id_round_trips() -> None:
    symbol = SymbolId.parse("src/app/service.py#Service.run")
    assert symbol.file_path == FilePath("src/app/service.py")
    assert symbol.qualified_name == "Service.run"
    assert str(symbol) == "src/app/service.py#Service.run"
    assert SymbolId.parse(str(symbol)) == symbol


@pytest.mark.parametrize(
    "address", ["src/a.py", "src/a.py#", "#Foo", "src/a.py#Foo..bar", "src/a.py#1Foo", "a#b#c"]
)
def test_symbol_id_rejects_bad_addresses(address: str) -> None:
    with pytest.raises(DomainError):
        SymbolId.parse(address)


def test_score_orders_and_converts() -> None:
    assert Score(0.2) < Score(0.9)
    assert sorted([Score(3), Score(1)]) == [Score(1), Score(3)]
    assert float(Score(1)) == 1.0
    assert isinstance(Score(1).value, float)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, True])
def test_score_rejects_non_finite(value: float) -> None:
    with pytest.raises(DomainError):
        Score(value)
