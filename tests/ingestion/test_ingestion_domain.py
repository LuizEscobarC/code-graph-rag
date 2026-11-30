"""Unit tests of the ingestion domain and the IngestSource use case, on fakes."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace

import pytest

from code_graph_rag.ingestion.application.use_cases import (
    ChunkingStrategyRegistry,
    ChunkRepository,
    IngestSource,
    SourceReader,
)
from code_graph_rag.ingestion.domain.model import (
    Chunk,
    ChunkDraft,
    ChunkingStrategy,
    Document,
    IngestionReport,
    SourceFile,
    Span,
    estimate_tokens,
)
from code_graph_rag.shared_kernel import DocumentId, DomainError, FilePath, ProjectId, sha256_hex

PROJECT = ProjectId("demo")


# --- fakes -------------------------------------------------------------------------------


class FakeReader(SourceReader):
    def __init__(self, files: Mapping[str, str]) -> None:
        self.files = dict(files)

    def read(self) -> Iterator[SourceFile]:
        for path, text in self.files.items():
            yield SourceFile(FilePath(path), text)


class FakeRepository(ChunkRepository):
    def __init__(self) -> None:
        self.documents: dict[DocumentId, Document] = {}
        self.chunks: dict[DocumentId, tuple[Chunk, ...]] = {}
        self.writes = 0
        self.removals = 0

    def content_hashes(self, project: ProjectId) -> Mapping[DocumentId, str]:
        return {
            doc_id: doc.content_hash
            for doc_id, doc in self.documents.items()
            if doc.project == project
        }

    def replace(self, document: Document, chunks: tuple[Chunk, ...]) -> None:
        self.documents[document.id] = document
        self.chunks[document.id] = chunks
        self.writes += 1

    def remove(self, document_id: DocumentId) -> None:
        del self.documents[document_id]
        del self.chunks[document_id]
        self.removals += 1

    def all_chunks(self) -> list[Chunk]:
        return [chunk for chunks in self.chunks.values() for chunk in chunks]


class LineStrategy(ChunkingStrategy):
    """One chunk per non-blank line."""

    def __init__(self, name: str = "line") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def split(self, document: Document) -> Sequence[ChunkDraft]:
        return [
            ChunkDraft(text=line, span=Span(number, number))
            for number, line in enumerate(document.text.splitlines(), start=1)
            if line.strip()
        ]


class WholeFileStrategy(ChunkingStrategy):
    @property
    def name(self) -> str:
        return "whole-file"

    def split(self, document: Document) -> Sequence[ChunkDraft]:
        if not document.text.strip():
            return []
        return [ChunkDraft(text=document.text, span=Span(1, document.line_count))]


def make_use_case(
    files: Mapping[str, str], repository: FakeRepository | None = None
) -> tuple[IngestSource, FakeReader, FakeRepository]:
    reader = FakeReader(files)
    repo = repository if repository is not None else FakeRepository()
    registry = ChunkingStrategyRegistry(fallback=WholeFileStrategy())
    registry.register(LineStrategy(), [".md", "txt"])
    return IngestSource(reader, repo, registry), reader, repo


def document(path: str, text: str) -> Document:
    return Document.from_source(PROJECT, SourceFile(FilePath(path), text))


# --- domain ------------------------------------------------------------------------------


def test_span_rejects_invalid_ranges() -> None:
    assert Span(3, 5).line_count == 3
    with pytest.raises(DomainError):
        Span(0, 1)
    with pytest.raises(DomainError):
        Span(5, 4)


def test_document_id_is_stable_across_edits_and_hash_follows_text() -> None:
    before = document("src/a.py", "x = 1\n")
    after = document("src/a.py", "x = 2\n")
    assert before.id == after.id
    assert before.content_hash != after.content_hash
    assert before.content_hash == sha256_hex("x = 1\n")
    assert document("src/b.py", "x = 1\n").id != before.id
    other_project = Document.from_source(ProjectId("other"), SourceFile(FilePath("src/a.py"), ""))
    assert other_project.id != before.id


def test_document_rejects_forged_id_or_hash() -> None:
    doc = document("a.md", "hello")
    with pytest.raises(DomainError):
        replace(doc, content_hash=sha256_hex("other"))
    with pytest.raises(DomainError):
        replace(doc, id=DocumentId.from_content("forged"))


@pytest.mark.parametrize(
    ("path", "extension"),
    [("a/b.PY", ".py"), ("README", ""), (".gitignore", ""), ("a/b.tar.gz", ".gz")],
)
def test_document_extension(path: str, extension: str) -> None:
    assert document(path, "").extension == extension


def test_chunk_ids_are_deterministic_and_content_addressed() -> None:
    doc = document("notes.md", "alpha\nbeta\n")
    drafts = LineStrategy().split(doc)
    first = doc.chunk(drafts)
    second = doc.chunk(drafts)
    assert first == second
    assert [c.ordinal for c in first] == [0, 1]
    assert len({c.id for c in first}) == 2
    assert all(c.document_id == doc.id for c in first)
    assert first[0].content_hash == sha256_hex("alpha")

    edited = document("notes.md", "alpha\ngamma\n")
    edited_chunks = edited.chunk(LineStrategy().split(edited))
    assert edited_chunks[0].id == first[0].id
    assert edited_chunks[1].id != first[1].id


def test_same_text_in_two_documents_gets_two_ids() -> None:
    a = document("a.md", "same")
    b = document("b.md", "same")
    assert a.chunk(LineStrategy().split(a))[0].id != b.chunk(LineStrategy().split(b))[0].id


def test_chunk_rejects_forged_fields() -> None:
    doc = document("a.md", "one\n")
    chunk = doc.chunk(LineStrategy().split(doc))[0]
    with pytest.raises(DomainError):
        replace(chunk, text="two")
    with pytest.raises(DomainError):
        replace(chunk, ordinal=3)
    with pytest.raises(DomainError):
        Chunk.create(doc, 0, ChunkDraft(text="one", span=Span(1, 2)))


@pytest.mark.parametrize(
    "kwargs",
    [{"text": "  \n"}, {"level": -1}, {"keywords": ("ok", " ")}],
)
def test_chunk_draft_invariants(kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {"text": "body", "span": Span(1, 1)}
    with pytest.raises(DomainError):
        ChunkDraft(**{**base, **kwargs})  # type: ignore[arg-type]


def test_token_estimate_is_ceil_of_length_over_four() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    doc = document("a.md", "abcdefgh")
    assert doc.chunk(LineStrategy().split(doc))[0].token_estimate == 2


def test_report_invariants() -> None:
    report = IngestionReport(PROJECT, documents_seen=2, documents_unchanged=2)
    assert report.written == 0
    with pytest.raises(DomainError):
        IngestionReport(PROJECT, documents_seen=2, documents_unchanged=1)
    with pytest.raises(DomainError):
        IngestionReport(PROJECT, documents_seen=1, documents_written=1, strategies={})
    with pytest.raises(DomainError):
        IngestionReport(PROJECT, chunks_written=-1)
    frozen = IngestionReport(PROJECT, 1, 0, 1, strategies={"line": 1})
    with pytest.raises(TypeError):
        frozen.strategies["line"] = 2  # type: ignore[index]


# --- registry ----------------------------------------------------------------------------


def test_registry_picks_by_extension_with_fallback() -> None:
    fallback = WholeFileStrategy()
    lines = LineStrategy()
    registry = ChunkingStrategyRegistry(fallback=fallback)
    registry.register(lines, [".MD", "txt"])
    assert registry.for_document(document("a/b.md", "")) is lines
    assert registry.for_document(document("c.TXT", "")) is lines
    assert registry.for_document(document("c.py", "")) is fallback
    assert registry.for_document(document("Makefile", "")) is fallback


def test_registry_rejects_conflicts_and_bad_extensions() -> None:
    registry = ChunkingStrategyRegistry(fallback=WholeFileStrategy())
    lines = LineStrategy()
    registry.register(lines, [".md"])
    registry.register(lines, ["md"])
    with pytest.raises(DomainError):
        registry.register(LineStrategy("other"), [".py", ".md"])
    other = document("x.py", "")
    assert registry.for_document(other).name == "whole-file"
    for bad in ([], [""], ["."], ["tar.gz"], ["a/b"]):
        with pytest.raises(DomainError):
            registry.register(LineStrategy("bad"), bad)


# --- IngestSource ------------------------------------------------------------------------


FILES = {
    "README.md": "# Title\n\nIntro line\n",
    "src/app.py": "def main():\n    return 1\n",
    "empty.txt": "",
}


def test_first_run_writes_every_document_with_its_strategy() -> None:
    use_case, _, repo = make_use_case(FILES)
    report = use_case.execute(PROJECT)
    assert report == IngestionReport(
        project=PROJECT,
        documents_seen=3,
        documents_unchanged=0,
        documents_written=3,
        documents_removed=0,
        chunks_written=3,
        strategies={"line": 2, "whole-file": 1},
    )
    assert sorted(c.text for c in repo.all_chunks()) == sorted(
        ["# Title", "Intro line", FILES["src/app.py"]]
    )


def test_second_run_over_unchanged_files_writes_zero() -> None:
    use_case, _, repo = make_use_case(FILES)
    use_case.execute(PROJECT)
    chunks_before = repo.all_chunks()
    writes_before = repo.writes

    report = use_case.execute(PROJECT)

    assert report.written == 0
    assert report.documents_written == 0
    assert report.chunks_written == 0
    assert report.documents_unchanged == 3
    assert repo.writes == writes_before
    assert repo.all_chunks() == chunks_before


def test_changed_file_is_rewritten_without_duplicates() -> None:
    use_case, reader, repo = make_use_case(FILES)
    use_case.execute(PROJECT)
    reader.files["README.md"] = "# Title\n\nNew intro\n"

    report = use_case.execute(PROJECT)

    assert report.documents_written == 1
    assert report.documents_unchanged == 2
    assert report.chunks_written == 2
    readme = repo.chunks[Document.identify(PROJECT, FilePath("README.md"))]
    assert [c.text for c in readme] == ["# Title", "New intro"]
    ids = [c.id for c in repo.all_chunks()]
    assert len(ids) == len(set(ids)) == 3


def test_deleted_file_is_removed_and_counts_as_written() -> None:
    use_case, reader, repo = make_use_case(FILES)
    use_case.execute(PROJECT)
    del reader.files["src/app.py"]

    report = use_case.execute(PROJECT)

    assert report.documents_removed == 1
    assert report.written == 1
    assert Document.identify(PROJECT, FilePath("src/app.py")) not in repo.documents
    assert use_case.execute(PROJECT).written == 0


def test_other_projects_are_left_alone() -> None:
    use_case, _, repo = make_use_case(FILES)
    use_case.execute(PROJECT)
    other = ProjectId("other")

    report = use_case.execute(other)

    assert report.documents_written == 3
    assert report.documents_removed == 0
    assert len(repo.documents) == 6
    assert use_case.execute(PROJECT).written == 0


def test_duplicate_paths_from_reader_are_rejected() -> None:
    class DuplicatingReader(SourceReader):
        def read(self) -> Iterator[SourceFile]:
            yield SourceFile(FilePath("a.md"), "x")
            yield SourceFile(FilePath("./a.md"), "y")

    registry = ChunkingStrategyRegistry(fallback=WholeFileStrategy())
    use_case = IngestSource(DuplicatingReader(), FakeRepository(), registry)
    with pytest.raises(DomainError):
        use_case.execute(PROJECT)


def test_ports_are_abstract() -> None:
    for port in (SourceReader, ChunkRepository, ChunkingStrategy):
        with pytest.raises(TypeError):
            port()  # type: ignore[abstract]
