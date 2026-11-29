"""Composition root: the only module that knows concrete adapter classes."""

from dataclasses import dataclass

from code_graph_rag.composition.settings import Settings
from code_graph_rag.shared_kernel import Clock, ProjectId, SystemClock


@dataclass(frozen=True, slots=True)
class Container:
    """Ports bound to their adapters for one process."""

    settings: Settings
    project_id: ProjectId
    clock: Clock


def build_container(settings: Settings | None = None, *, clock: Clock | None = None) -> Container:
    """Wire adapters to ports. Pass ``clock`` to override the system adapter."""
    resolved = settings if settings is not None else Settings()
    return Container(
        settings=resolved,
        project_id=resolved.project(),
        clock=clock if clock is not None else SystemClock(),
    )
