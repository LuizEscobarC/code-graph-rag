"""Ports, the language registry and the ``ExtractFile`` use case.

Parsing and per-language extraction are separate ports:

- ``ParserPort`` turns source bytes into a ``SyntaxTree`` (tree-sitter in
  infrastructure, a fake in tests).
- ``LanguageExtractor`` walks a ``SyntaxTree`` of its language and returns the
  symbols and imports. One strategy per language.

``LanguageExtractorRegistry`` maps file extensions to languages and languages to
extractors. A new language is added by registering a new extractor, never by
editing this module.
"""

import logging
from abc import abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath

from code_graph_rag.extraction.domain.model import (
    Extraction,
    ExtractionError,
    Language,
    ParsedFile,
)
from code_graph_rag.shared_kernel import FilePath, Port

logger = logging.getLogger(__name__)


class ParseError(ExtractionError):
    """Raised by a ``ParserPort`` when it cannot parse a source."""


class SyntaxTree(Port):
    """Parsed source of one file. Adapters subclass it to carry their own tree."""

    @property
    @abstractmethod
    def language(self) -> Language:
        """Language the source was parsed as."""

    @property
    @abstractmethod
    def source(self) -> bytes:
        """Source bytes the tree was built from."""


class ParserPort(Port):
    """Parses source bytes of a language into a ``SyntaxTree``."""

    @abstractmethod
    def supports(self, language: Language) -> bool:
        """Return whether this parser has a grammar for ``language``."""

    @abstractmethod
    def parse(self, source: bytes, language: Language) -> SyntaxTree:
        """Parse ``source``. Raises ``ParseError`` when parsing is impossible."""


class LanguageExtractor(Port):
    """Strategy that extracts symbols and imports from the syntax tree of one language."""

    @property
    @abstractmethod
    def language(self) -> Language:
        """Language this extractor handles."""

    @property
    @abstractmethod
    def extensions(self) -> frozenset[str]:
        """File extensions of the language, lowercase with the dot, for example ``.py``."""

    @abstractmethod
    def extract(self, tree: SyntaxTree, path: FilePath) -> Extraction:
        """Return the symbols and imports of ``tree``, with ids under ``path``."""


class LanguageExtractorRegistry:
    """Maps extensions to languages and languages to their extractor.

    Open for new languages (``register``), closed for change: an extension or a
    language is bound once, and a second binding is an error instead of a silent
    override.
    """

    def __init__(self, extractors: Iterable[LanguageExtractor] = ()) -> None:
        self._by_language: dict[Language, LanguageExtractor] = {}
        self._by_extension: dict[str, Language] = {}
        for extractor in extractors:
            self.register(extractor)

    def register(self, extractor: LanguageExtractor) -> None:
        language = extractor.language
        if language in self._by_language:
            raise ExtractionError(f"language {language} already has an extractor")
        extensions = {self._normalize_extension(ext) for ext in extractor.extensions}
        if not extensions:
            raise ExtractionError(f"extractor for {language} declares no file extension")
        taken = sorted(ext for ext in extensions if ext in self._by_extension)
        if taken:
            owners = {ext: str(self._by_extension[ext]) for ext in taken}
            raise ExtractionError(f"extensions already registered: {owners}")
        self._by_language[language] = extractor
        for ext in extensions:
            self._by_extension[ext] = language

    def language_for(self, path: FilePath) -> Language | None:
        """Return the language of ``path`` by extension, or ``None`` if unregistered."""
        suffix = PurePosixPath(path.value).suffix.lower()
        return self._by_extension.get(suffix) if suffix else None

    def extractor_for(self, language: Language) -> LanguageExtractor | None:
        return self._by_language.get(language)

    @property
    def languages(self) -> frozenset[Language]:
        return frozenset(self._by_language)

    @staticmethod
    def _normalize_extension(extension: str) -> str:
        ext = extension.strip().lower()
        if len(ext) < 2 or not ext.startswith(".") or "/" in ext:
            raise ExtractionError(f"invalid extension {extension!r}: expected like '.py'")
        return ext


@dataclass(frozen=True, slots=True)
class ExtractFileRequest:
    """Input of ``ExtractFile``: a repository-relative path and its source bytes."""

    path: FilePath
    source: bytes


class ExtractFile:
    """Use case: parse one file and extract its symbols and imports.

    Never raises for an unknown language or an unparsable file. Those return a
    path-only ``ParsedFile`` with a warning, which is also logged.
    """

    def __init__(self, parser: ParserPort, registry: LanguageExtractorRegistry) -> None:
        self._parser = parser
        self._registry = registry

    def execute(self, request: ExtractFileRequest) -> ParsedFile:
        path = request.path
        language = self._registry.language_for(path)
        extractor = self._registry.extractor_for(language) if language else None
        if language is None or extractor is None:
            return self._skip(path, f"no extractor registered for {path}; kept path only")
        if not self._parser.supports(language):
            return self._skip(path, f"parser has no grammar for {language}; kept path only")
        try:
            tree = self._parser.parse(request.source, language)
        except ParseError as error:
            return self._skip(path, f"could not parse {path} as {language}: {error}", language)
        return ParsedFile.from_extraction(path, language, extractor.extract(tree, path))

    @staticmethod
    def _skip(path: FilePath, warning: str, language: Language | None = None) -> ParsedFile:
        logger.warning("extraction skipped: %s", warning)
        return ParsedFile.path_only(path, warning, language)
