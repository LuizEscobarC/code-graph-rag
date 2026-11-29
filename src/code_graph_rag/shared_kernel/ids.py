"""Identifier and score value objects shared by every bounded context.

Content ids use the same format as ai-first (``src/ingest/chunker.ts``): the
lowercase hex SHA-256 of the content. Symbol ids use the ``path#Class.name``
address, so a symbol is found by file plus qualified name.
"""

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Self

from code_graph_rag.shared_kernel.errors import DomainError

_PROJECT_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_QUALIFIED_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_SYMBOL_SEPARATOR = "#"


def sha256_hex(content: str) -> str:
    """Return the lowercase hex SHA-256 of ``content`` encoded as UTF-8."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ProjectId:
    """Kebab-case slug that names a project, for example ``code-graph-rag``."""

    value: str

    def __post_init__(self) -> None:
        if not _PROJECT_ID.fullmatch(self.value):
            raise DomainError(f"invalid project id {self.value!r}: expected a kebab-case slug")

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class _ContentHashId:
    """Lowercase hex SHA-256 identifier."""

    value: str

    def __post_init__(self) -> None:
        if not _SHA256_HEX.fullmatch(self.value):
            raise DomainError(
                f"invalid {type(self).__name__} {self.value!r}: expected 64 lowercase hex chars"
            )

    @classmethod
    def from_content(cls, content: str) -> Self:
        """Derive the id from the content it identifies."""
        return cls(sha256_hex(content))

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class DocumentId(_ContentHashId):
    """Identifier of an ingested document."""


@dataclass(frozen=True, slots=True)
class ChunkId(_ContentHashId):
    """Identifier of a chunk, the SHA-256 of its text."""


@dataclass(frozen=True, slots=True)
class FilePath:
    """Normalized, repository-relative POSIX path, for example ``src/app/main.py``."""

    value: str

    def __post_init__(self) -> None:
        raw = self.value.replace("\\", "/")
        if not raw or raw.startswith("/"):
            raise DomainError(f"invalid file path {self.value!r}: expected a relative path")
        parts = [part for part in PurePosixPath(raw).parts if part != "."]
        if not parts or ".." in parts or _SYMBOL_SEPARATOR in raw:
            raise DomainError(
                f"invalid file path {self.value!r}: must stay inside the repository "
                f"and not contain {_SYMBOL_SEPARATOR!r}"
            )
        object.__setattr__(self, "value", "/".join(parts))

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class SymbolId:
    """Address of a code symbol: ``path#Qualified.name``, for example ``a/b.py#Foo.bar``."""

    file_path: FilePath
    qualified_name: str

    def __post_init__(self) -> None:
        if not _QUALIFIED_NAME.fullmatch(self.qualified_name):
            raise DomainError(
                f"invalid qualified name {self.qualified_name!r}: expected dotted identifiers"
            )

    @classmethod
    def parse(cls, address: str) -> Self:
        """Parse a ``path#Qualified.name`` address."""
        path, separator, name = address.partition(_SYMBOL_SEPARATOR)
        if not separator:
            raise DomainError(f"invalid symbol id {address!r}: expected 'path#Qualified.name'")
        return cls(FilePath(path), name)

    def __str__(self) -> str:
        return f"{self.file_path}{_SYMBOL_SEPARATOR}{self.qualified_name}"


@dataclass(frozen=True, slots=True, order=True)
class Score:
    """Finite relevance score. Higher is more relevant; the scale depends on the scorer."""

    value: float

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not math.isfinite(self.value):
            raise DomainError(f"invalid score {self.value!r}: expected a finite number")
        object.__setattr__(self, "value", float(self.value))

    def __float__(self) -> float:
        return self.value
