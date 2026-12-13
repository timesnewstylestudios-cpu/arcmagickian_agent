"""Errors raised by the suite. CLI maps these to exit codes."""


class ArcError(Exception):
    """Base error for arcmagickian."""


class SandboxError(ArcError):
    """A path would leave the agent workspace."""


class ToolError(ArcError):
    """A tool refused the request or the remote resource failed."""


class ValidationFailure(ArcError):
    """A payload failed Pydantic validation or the size cap."""


class MeshError(ArcError):
    """Reticulum transport failed or a peer could not be reached."""
