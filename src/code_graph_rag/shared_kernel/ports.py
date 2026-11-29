"""Port marker shared by every bounded context."""

from abc import ABC


class Port(ABC):  # noqa: B024 - marker base class, abstract members live in subclasses
    """Marker base class for ports.

    A port is an abstract interface owned by the domain or application layer and
    implemented by an adapter in the infrastructure layer. The composition root is
    the only place that binds a port to a concrete adapter.
    """
