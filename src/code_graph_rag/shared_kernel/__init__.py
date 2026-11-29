"""Shared kernel: types every bounded context may import.

The kernel depends only on the standard library.
"""

from code_graph_rag.shared_kernel.clock import Clock, FixedClock, SystemClock
from code_graph_rag.shared_kernel.errors import DomainError
from code_graph_rag.shared_kernel.ids import (
    ChunkId,
    DocumentId,
    FilePath,
    ProjectId,
    Score,
    SymbolId,
    sha256_hex,
)
from code_graph_rag.shared_kernel.ports import Port

__all__ = [
    "ChunkId",
    "Clock",
    "DocumentId",
    "DomainError",
    "FilePath",
    "FixedClock",
    "Port",
    "ProjectId",
    "Score",
    "SymbolId",
    "SystemClock",
    "sha256_hex",
]
