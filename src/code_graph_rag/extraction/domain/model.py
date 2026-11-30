"""Entities and value objects of the extraction context.

A ``ParsedFile`` is what extraction produces for one source file: the typed
``Symbol`` definitions and ``ImportSpec`` statements found in it. Symbol ids use
the shared ``path#Qualified.name`` address, so they stay compatible with ai-first
symbol data (D2623).
"""

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Self

from code_graph_rag.shared_kernel import DomainError, FilePath, SymbolId

_LANGUAGE_NAME = re.compile(r"^[a-z][a-z0-9_+-]*$")
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ExtractionError(DomainError):
    """Raised when extraction input or output breaks an invariant."""


@dataclass(frozen=True, slots=True)
class Language:
    """Name of a programming language, for example ``python`` or ``typescript``."""

    name: str

    def __post_init__(self) -> None:
        if not _LANGUAGE_NAME.fullmatch(self.name):
            raise ExtractionError(
                f"invalid language {self.name!r}: expected a lowercase name like 'python'"
            )

    def __str__(self) -> str:
        return self.name


class SymbolKind(StrEnum):
    """Kind of a code definition."""

    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    CONSTANT = "constant"
    ASSIGNMENT = "assignment"


@dataclass(frozen=True, slots=True)
class SourceSpan:
    """Inclusive 1-based line range of a node in its file."""

    start_line: int
    end_line: int

    def __post_init__(self) -> None:
        if self.start_line < 1 or self.end_line < self.start_line:
            raise ExtractionError(
                f"invalid span {self.start_line}-{self.end_line}: "
                "expected 1 <= start_line <= end_line"
            )

    def contains(self, other: "SourceSpan") -> bool:
        """Return whether ``other`` lies inside this span."""
        return self.start_line <= other.start_line and other.end_line <= self.end_line


@dataclass(frozen=True, slots=True)
class Symbol:
    """A definition found in a file: class, function, method, constant or assignment."""

    id: SymbolId
    kind: SymbolKind
    span: SourceSpan

    @classmethod
    def at(cls, path: FilePath, qualified_name: str, kind: SymbolKind, span: SourceSpan) -> Self:
        """Build the symbol ``path#qualified_name``."""
        return cls(SymbolId(path, qualified_name), kind, span)

    @property
    def name(self) -> str:
        """Unqualified name, the last segment of the qualified name."""
        return self.id.qualified_name.rpartition(".")[2]

    @property
    def qualified_name(self) -> str:
        return self.id.qualified_name

    @property
    def file_path(self) -> FilePath:
        return self.id.file_path

    @property
    def parent_name(self) -> str | None:
        """Qualified name of the enclosing symbol, or ``None`` at module level."""
        parent, separator, _ = self.id.qualified_name.rpartition(".")
        return parent if separator else None


@dataclass(frozen=True, slots=True)
class ImportSpec:
    """One imported module as written in the source, before any path resolution.

    ``module`` is the raw specifier (``os.path``, ``./util``, ``App\\Models\\User``),
    ``alias`` the local name it is bound to, if any, and ``line`` its 1-based line.
    """

    module: str
    line: int
    alias: str | None = None

    def __post_init__(self) -> None:
        if not self.module.strip() or self.module != self.module.strip():
            raise ExtractionError(f"invalid import module {self.module!r}: expected a specifier")
        if self.line < 1:
            raise ExtractionError(f"invalid import line {self.line}: expected >= 1")
        if self.alias is not None and not _IDENTIFIER.fullmatch(self.alias):
            raise ExtractionError(f"invalid import alias {self.alias!r}: expected an identifier")


@dataclass(frozen=True, slots=True)
class Extraction:
    """Symbols and imports a language extractor found in one syntax tree."""

    symbols: tuple[Symbol, ...] = ()
    imports: tuple[ImportSpec, ...] = ()


@dataclass(frozen=True, slots=True)
class ParsedFile:
    """Extraction result for one file.

    ``language`` is ``None`` when no extractor handles the file; such a file carries
    only its path and a warning. Every symbol belongs to ``path`` and symbol ids are
    unique within the file.
    """

    path: FilePath
    language: Language | None
    symbols: tuple[Symbol, ...] = ()
    imports: tuple[ImportSpec, ...] = ()
    warnings: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        foreign = [str(s.id) for s in self.symbols if s.file_path != self.path]
        if foreign:
            raise ExtractionError(f"symbols {foreign} do not belong to {self.path}")
        seen: set[SymbolId] = set()
        for symbol in self.symbols:
            if symbol.id in seen:
                raise ExtractionError(f"duplicate symbol id {symbol.id} in {self.path}")
            seen.add(symbol.id)
        if self.language is None and (self.symbols or self.imports):
            raise ExtractionError(f"{self.path} has symbols or imports but no language")

    @classmethod
    def path_only(cls, path: FilePath, warning: str, language: Language | None = None) -> Self:
        """Result for a file that could not be extracted: path and warning, nothing else."""
        return cls(path=path, language=language, warnings=(warning,))

    @classmethod
    def from_extraction(cls, path: FilePath, language: Language, extraction: Extraction) -> Self:
        return cls(
            path=path,
            language=language,
            symbols=extraction.symbols,
            imports=extraction.imports,
        )

    @property
    def is_extracted(self) -> bool:
        """Whether a language extractor ran on this file."""
        return self.language is not None and not self.warnings

    def symbol(self, qualified_name: str) -> Symbol | None:
        """Return the symbol with ``qualified_name``, if the file defines it."""
        return next((s for s in self.symbols if s.qualified_name == qualified_name), None)
