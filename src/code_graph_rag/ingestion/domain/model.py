"""Ingestion domain model.

Ported from ai-first (``src/ingest/chunker.ts`` and ``src/core/retrieval/domain/Chunk.ts``)
as entities and value objects with explicit invariants:

- A ``Document`` is one source file of a project. Its id is derived from the project
  and the path, so it is stable across edits; its ``content_hash`` changes with the
  text and is what re-ingestion compares.
- A ``Chunk`` is a span of a document. Its id is derived from the document id, the
  chunk position and the hash of its text, so the same file always yields the same
  chunk ids and an edit yields new ones.
- A ``ChunkingStrategy`` splits a document into ``ChunkDraft`` values; the document
  turns drafts into chunks, so every strategy gets the same id rules for free.
"""

from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Self

from code_graph_rag.shared_kernel import (
    ChunkId,
    DocumentId,
    DomainError,
    FilePath,
    Port,
    ProjectId,
    sha256_hex,
)

CHARS_PER_TOKEN = 4
"""Character estimate of one token, as ``ai-first:src/core/retrieval/domain/defHopSelect.ts:27``."""


def estimate_tokens(text: str) -> int:
    """Estimate the token count of ``text`` (``ceil(len / 4)``) until a tokenizer is added."""
    return -(-len(text) // CHARS_PER_TOKEN)


@dataclass(frozen=True, slots=True)
class Span:
    """Inclusive, 1-based line range inside a document."""

    start_line: int
    end_line: int

    def __post_init__(self) -> None:
        if self.start_line < 1:
            raise DomainError(f"invalid span start {self.start_line}: lines start at 1")
        if self.end_line < self.start_line:
            raise DomainError(
                f"invalid span {self.start_line}-{self.end_line}: end is before start"
            )

    @property
    def line_count(self) -> int:
        return self.end_line - self.start_line + 1


@dataclass(frozen=True, slots=True)
class SourceFile:
    """Raw file handed over by a source reader: a repository-relative path and its text."""

    path: FilePath
    text: str


@dataclass(frozen=True, slots=True)
class Document:
    """One ingested source file of a project."""

    id: DocumentId
    project: ProjectId
    path: FilePath
    text: str
    content_hash: str

    def __post_init__(self) -> None:
        if self.id != self.identify(self.project, self.path):
            raise DomainError(f"document id of {self.path} does not match its project and path")
        if self.content_hash != sha256_hex(self.text):
            raise DomainError(f"content hash of {self.path} does not match its text")

    @staticmethod
    def identify(project: ProjectId, path: FilePath) -> DocumentId:
        """Return the stable id of the document at ``path`` in ``project``."""
        return DocumentId.from_content(f"{project}|{path}")

    @classmethod
    def from_source(cls, project: ProjectId, source: SourceFile) -> Self:
        """Build the document for ``source``, deriving its id and content hash."""
        return cls(
            id=cls.identify(project, source.path),
            project=project,
            path=source.path,
            text=source.text,
            content_hash=sha256_hex(source.text),
        )

    @property
    def extension(self) -> str:
        """Lowercase file extension with its dot (``.py``), or ``""`` when there is none."""
        name = self.path.value.rsplit("/", 1)[-1]
        stem, dot, suffix = name.rpartition(".")
        return f".{suffix.lower()}" if dot and stem else ""

    @property
    def line_count(self) -> int:
        return max(1, len(self.text.splitlines()))

    def chunk(self, drafts: Sequence["ChunkDraft"]) -> tuple["Chunk", ...]:
        """Turn ``drafts`` into chunks of this document, in order."""
        return tuple(Chunk.create(self, ordinal, draft) for ordinal, draft in enumerate(drafts))


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    """Chunk proposed by a strategy, before it gets an id."""

    text: str
    span: Span
    level: int = 0
    keywords: tuple[str, ...] = ()
    heading: str | None = None

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise DomainError("a chunk needs non-blank text")
        if self.level < 0:
            raise DomainError(f"invalid chunk level {self.level}: expected 0 or more")
        if any(not keyword.strip() for keyword in self.keywords):
            raise DomainError("chunk keywords must be non-blank")


@dataclass(frozen=True, slots=True)
class Chunk:
    """Span of a document with a content-hash id.

    ``level`` is 0 for an atomic chunk and 1 or more for a summary (RAPTOR).
    """

    id: ChunkId
    document_id: DocumentId
    ordinal: int
    text: str
    span: Span
    content_hash: str
    level: int = 0
    keywords: tuple[str, ...] = ()
    heading: str | None = None

    def __post_init__(self) -> None:
        if self.ordinal < 0:
            raise DomainError(f"invalid chunk ordinal {self.ordinal}: expected 0 or more")
        if self.content_hash != sha256_hex(self.text):
            raise DomainError("chunk content hash does not match its text")
        if self.id != self.identify(self.document_id, self.ordinal, self.content_hash):
            raise DomainError("chunk id does not match its document, ordinal and content")

    @staticmethod
    def identify(document_id: DocumentId, ordinal: int, content_hash: str) -> ChunkId:
        """Return the id of the chunk at ``ordinal`` with ``content_hash`` in a document."""
        return ChunkId.from_content(f"{document_id}#{ordinal}:{content_hash}")

    @classmethod
    def create(cls, document: Document, ordinal: int, draft: ChunkDraft) -> Self:
        """Build the chunk of ``document`` at ``ordinal`` from ``draft``."""
        if draft.span.end_line > document.line_count:
            raise DomainError(
                f"chunk span ends at line {draft.span.end_line} but {document.path} "
                f"has {document.line_count} lines"
            )
        content_hash = sha256_hex(draft.text)
        return cls(
            id=cls.identify(document.id, ordinal, content_hash),
            document_id=document.id,
            ordinal=ordinal,
            text=draft.text,
            span=draft.span,
            content_hash=content_hash,
            level=draft.level,
            keywords=draft.keywords,
            heading=draft.heading,
        )

    @property
    def token_estimate(self) -> int:
        return estimate_tokens(self.text)


class ChunkingStrategy(Port):
    """Rule that splits a document into chunk drafts (by size, by heading, by AST member)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short, stable name of the strategy, for reports and logs."""

    @abstractmethod
    def split(self, document: Document) -> Sequence[ChunkDraft]:
        """Return the drafts of ``document`` in reading order; empty for an empty file."""


@dataclass(frozen=True, slots=True)
class IngestionReport:
    """Outcome of one ingestion run. A run over unchanged files has ``written == 0``."""

    project: ProjectId
    documents_seen: int = 0
    documents_unchanged: int = 0
    documents_written: int = 0
    documents_removed: int = 0
    chunks_written: int = 0
    strategies: Mapping[str, int] = field(default_factory=dict, hash=False)
    """Documents written per chunking strategy name."""

    def __post_init__(self) -> None:
        counts = (
            self.documents_seen,
            self.documents_unchanged,
            self.documents_written,
            self.documents_removed,
            self.chunks_written,
        )
        if any(count < 0 for count in (*counts, *self.strategies.values())):
            raise DomainError("ingestion report counts must be 0 or more")
        if self.documents_unchanged + self.documents_written != self.documents_seen:
            raise DomainError("every seen document is either unchanged or written")
        if sum(self.strategies.values()) != self.documents_written:
            raise DomainError("strategy counts must add up to the documents written")
        object.__setattr__(self, "strategies", MappingProxyType(dict(self.strategies)))

    @property
    def written(self) -> int:
        """Documents written or removed plus chunks written: 0 means the run changed nothing."""
        return self.documents_written + self.documents_removed + self.chunks_written
