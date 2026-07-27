"""Result records produced during Monte Carlo execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Generic, TypeVar


OutputT_co = TypeVar(
    "OutputT_co",
    covariant=True,
)


class FailureStage(StrEnum):
    """Stage at which a Monte Carlo sample failed."""

    PARAMETER_APPLICATION = "parameter_application"
    RUNNER_EXECUTION = "runner_execution"


@dataclass(frozen=True, slots=True)
class SuccessfulRun(Generic[OutputT_co]):
    """Record of one successfully completed Monte Carlo run.

    Attributes
    ----------
    sample_index:
        Zero-based index of the corresponding row in the ``SampleSet``.
    output:
        Output returned by the deterministic simulation runner.
    """

    sample_index: int
    output: OutputT_co

    def __post_init__(self) -> None:
        if isinstance(self.sample_index, bool):
            raise TypeError("sample_index must be an integer")

        if not isinstance(self.sample_index, int):
            raise TypeError("sample_index must be an integer")

        if self.sample_index < 0:
            raise ValueError("sample_index must be non-negative")


@dataclass(frozen=True, slots=True)
class FailedRun:
    """Record of one failed Monte Carlo run.

    The original exception is converted to serializable diagnostic
    information rather than stored directly.

    Attributes
    ----------
    sample_index:
        Zero-based index of the corresponding row in the ``SampleSet``.
    stage:
        Execution stage at which the failure occurred.
    error_type:
        Exception class name.
    error_message:
        Human-readable exception message.
    """

    sample_index: int
    stage: FailureStage
    error_type: str
    error_message: str

    def __post_init__(self) -> None:
        if isinstance(self.sample_index, bool):
            raise TypeError("sample_index must be an integer")

        if not isinstance(self.sample_index, int):
            raise TypeError("sample_index must be an integer")

        if self.sample_index < 0:
            raise ValueError("sample_index must be non-negative")

        if not isinstance(self.stage, FailureStage):
            raise TypeError("stage must be a FailureStage")

        if not self.error_type.strip():
            raise ValueError("error_type must not be empty")

        if not self.error_message.strip():
            raise ValueError("error_message must not be empty")

    @classmethod
    def from_exception(
        cls,
        sample_index: int,
        stage: FailureStage,
        error: Exception,
    ) -> FailedRun:
        """Create a failure record from a caught exception."""

        error_message = str(error).strip()

        if not error_message:
            error_message = repr(error)

        return cls(
            sample_index=sample_index,
            stage=stage,
            error_type=type(error).__name__,
            error_message=error_message,
        )