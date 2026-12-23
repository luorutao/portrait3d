"""Expected failures. Each maps to a stable CLI exit code."""

from __future__ import annotations


class Portrait3DError(Exception):
    """Base class for failures that are reported without a traceback."""

    exit_code = 1


class InvalidInputError(Portrait3DError):
    """The input or configuration cannot be used."""

    exit_code = 3


class MissingToolError(Portrait3DError):
    """A required external program or capability is absent."""

    exit_code = 4


class OutputConflictError(Portrait3DError):
    """The output directory holds data that must not be overwritten."""

    exit_code = 5


class QualityError(Portrait3DError):
    """Input was readable but no frame passed the quality checks."""

    exit_code = 6
