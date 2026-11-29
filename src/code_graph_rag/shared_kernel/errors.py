"""Base error type shared by every bounded context."""


class DomainError(Exception):
    """Raised when a domain invariant is violated.

    Every context derives its own errors from this class, so callers can catch
    domain failures without knowing which technique raised them.
    """
