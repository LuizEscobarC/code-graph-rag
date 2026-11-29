from datetime import UTC, datetime

import pytest

from code_graph_rag.shared_kernel import Clock, DomainError, FixedClock, Port, SystemClock


def test_system_clock_is_timezone_aware() -> None:
    now = SystemClock().now()
    assert now.tzinfo is not None
    assert now.utcoffset() is not None


def test_fixed_clock_returns_its_instant() -> None:
    instant = datetime(2026, 1, 1, tzinfo=UTC)
    assert FixedClock(instant).now() == instant


def test_fixed_clock_rejects_naive_datetime() -> None:
    with pytest.raises(DomainError):
        FixedClock(datetime(2026, 1, 1))  # noqa: DTZ001


def test_clock_is_an_abstract_port() -> None:
    assert issubclass(Clock, Port)
    with pytest.raises(TypeError):
        Clock()  # type: ignore[abstract]
