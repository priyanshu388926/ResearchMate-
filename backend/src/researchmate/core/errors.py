"""Application errors. The API layer turns each one into a stable, documented response."""


class ResearchMateError(Exception):
    """Base class. `message` is shown to API callers, so it must not contain internals."""

    code = "internal_error"
    status_code = 500

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(ResearchMateError):
    """Also used when a caller may not see a document, so its existence is not revealed."""

    code = "not_found"
    status_code = 404


class UnauthorizedError(ResearchMateError):
    code = "unauthorized"
    status_code = 401


class ForbiddenError(ResearchMateError):
    code = "forbidden"
    status_code = 403


class TooManyRequestsError(ResearchMateError):
    code = "too_many_requests"
    status_code = 429


class ConflictError(ResearchMateError):
    code = "conflict"
    status_code = 409


class DependencyUnavailableError(ResearchMateError):
    code = "dependency_unavailable"
    status_code = 503
