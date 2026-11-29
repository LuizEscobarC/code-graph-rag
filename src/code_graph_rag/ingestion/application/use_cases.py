"""Ingestion use case and the ports it drives.

``IngestSource`` walks a source tree through a ``SourceReader``, compares each file's
content hash with what the ``ChunkRepository`` already holds, chunks only the files
that changed (with the strategy the ``ChunkingStrategyRegistry`` picks for the file
type), and removes documents whose files are gone. Re-ingesting an unchanged tree
writes nothing.
"""

from abc import abstractmethod
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping

from code_graph_rag.ingestion.domain.model import (
    Chunk,
    ChunkingStrategy,
    Document,
    IngestionReport,
    SourceFile,
)
from code_graph_rag.shared_kernel import DocumentId, DomainError, FilePath, Port, ProjectId


class SourceReader(Port):
    """Lists the files of a source tree, already filtered (for example by ``.gitignore``)."""

    @abstractmethod
    def read(self) -> Iterator[SourceFile]:
        """Yield every file to ingest, each path at most once."""


class ChunkRepository(Port):
    """Stores documents with their chunks, replaced as a unit per document."""

    @abstractmethod
    def content_hashes(self, project: ProjectId) -> Mapping[DocumentId, str]:
        """Return the stored content hash of every document of ``project``."""

    @abstractmethod
    def replace(self, document: Document, chunks: tuple[Chunk, ...]) -> None:
        """Store ``document`` and make ``chunks`` its only chunks."""

    @abstractmethod
    def remove(self, document_id: DocumentId) -> None:
        """Delete the document and all of its chunks."""


class ChunkingStrategyRegistry:
    """Picks the chunking strategy for a document by file extension, with a fallback.

    New file types are supported by registering a strategy, not by editing this class.
    """

    def __init__(self, fallback: ChunkingStrategy) -> None:
        self._fallback = fallback
        self._by_extension: dict[str, ChunkingStrategy] = {}

    def register(self, strategy: ChunkingStrategy, extensions: Iterable[str]) -> None:
        """Use ``strategy`` for files with any of ``extensions`` (``.py`` or ``py``)."""
        normalized = [self._normalize(extension) for extension in extensions]
        if not normalized:
            raise DomainError(f"strategy {strategy.name!r} needs at least one extension")
        for extension in normalized:
            current = self._by_extension.get(extension)
            if current is not None and current is not strategy:
                raise DomainError(
                    f"extension {extension!r} is already handled by strategy {current.name!r}"
                )
        for extension in normalized:
            self._by_extension[extension] = strategy

    def for_document(self, document: Document) -> ChunkingStrategy:
        """Return the strategy registered for the document's extension, else the fallback."""
        return self._by_extension.get(document.extension, self._fallback)

    @staticmethod
    def _normalize(extension: str) -> str:
        cleaned = extension.strip().lower().lstrip(".")
        if not cleaned or "." in cleaned or "/" in cleaned:
            raise DomainError(f"invalid file extension {extension!r}")
        return f".{cleaned}"


class IngestSource:
    """Ingest a project's source tree into documents and chunks, idempotently."""

    def __init__(
        self,
        reader: SourceReader,
        repository: ChunkRepository,
        registry: ChunkingStrategyRegistry,
    ) -> None:
        self._reader = reader
        self._repository = repository
        self._registry = registry

    def execute(self, project: ProjectId) -> IngestionReport:
        stored = dict(self._repository.content_hashes(project))
        seen: set[FilePath] = set()
        unchanged = 0
        chunks_written = 0
        strategies: Counter[str] = Counter()

        for source in self._reader.read():
            if source.path in seen:
                raise DomainError(f"source reader returned {source.path} more than once")
            seen.add(source.path)
            document = Document.from_source(project, source)
            if stored.pop(document.id, None) == document.content_hash:
                unchanged += 1
                continue
            strategy = self._registry.for_document(document)
            chunks = document.chunk(strategy.split(document))
            self._repository.replace(document, chunks)
            strategies[strategy.name] += 1
            chunks_written += len(chunks)

        for gone in sorted(stored, key=str):
            self._repository.remove(gone)

        return IngestionReport(
            project=project,
            documents_seen=len(seen),
            documents_unchanged=unchanged,
            documents_written=len(seen) - unchanged,
            documents_removed=len(stored),
            chunks_written=chunks_written,
            strategies=dict(strategies),
        )
