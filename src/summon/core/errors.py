"""Typed errors. The CLI turns these into short messages instead of tracebacks."""


class SummonError(Exception):
    """Base error with an optional hint telling the user what to do next."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


class ConfigError(SummonError):
    """Invalid or unreadable configuration."""


class AuthError(SummonError):
    """A credential was rejected by the service it belongs to."""


class ServiceError(SummonError):
    """A remote service failed or could not be reached."""


class SshError(SummonError):
    """SSH key detection or generation failed."""
