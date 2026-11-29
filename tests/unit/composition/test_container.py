from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from code_graph_rag.composition import Settings, build_container
from code_graph_rag.shared_kernel import FixedClock, ProjectId, SystemClock


def test_settings_read_prefixed_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CGR_PROJECT_ID", "my-project")
    assert Settings().project() == ProjectId("my-project")


def test_settings_reject_invalid_project_id() -> None:
    with pytest.raises(ValidationError):
        Settings(project_id="Not Valid")


def test_container_binds_system_clock_by_default() -> None:
    container = build_container(Settings(project_id="demo"))
    assert container.project_id == ProjectId("demo")
    assert isinstance(container.clock, SystemClock)


def test_container_accepts_clock_override() -> None:
    clock = FixedClock(datetime(2026, 1, 1, tzinfo=UTC))
    assert build_container(Settings(), clock=clock).clock is clock
