"""Clock port and its system adapter."""

from abc import abstractmethod
from datetime import UTC, datetime

from code_graph_rag.shared_kernel.errors import DomainError
from code_graph_rag.shared_kernel.ports import Port


class Clock(Port):
    """Source of the current time, so domain code never reads the wall clock directly."""

    @abstractmethod
    def now(self) -> datetime:
        """Return the current time as a timezone-aware datetime."""


class SystemClock(Clock):
    """Clock backed by the operating system, always in UTC."""

    def now(self) -> datetime:
        return datetime.now(UTC)


class FixedClock(Clock):
    """Clock that always returns the same instant. Useful in tests and replays."""

    def __init__(self, instant: datetime) -> None:
        if instant.tzinfo is None:
            raise DomainError("FixedClock needs a timezone-aware datetime")
        self._instant = instant

    def now(self) -> datetime:
        return self._instant
