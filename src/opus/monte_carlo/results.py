"""Result records produced during Monte Carlo execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Generic, TypeVar

import pandas as pd

from opus.sampling import SampleSet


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


@dataclass(frozen=True, slots=True)
class MonteCarloResult(Generic[OutputT_co]):
    """Aggregate result from a completed Monte Carlo campaign.

    Every sample must have exactly one associated outcome: either a
    ``SuccessfulRun`` or a ``FailedRun``.

    Attributes
    ----------
    samples:
        Original sampled input matrix and its metadata.
    successful_runs:
        Successfully completed deterministic runs.
    failed_runs:
        Runs that failed during parameter application or runner execution.
    """

    samples: SampleSet
    successful_runs: tuple[SuccessfulRun[OutputT_co], ...]
    failed_runs: tuple[FailedRun, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.samples, SampleSet):
            raise TypeError("samples must be a SampleSet instance")

        if not isinstance(self.successful_runs, tuple):
            raise TypeError("successful_runs must be a tuple")

        if not isinstance(self.failed_runs, tuple):
            raise TypeError("failed_runs must be a tuple")

        if not all(
            isinstance(run, SuccessfulRun)
            for run in self.successful_runs
        ):
            raise TypeError(
                "successful_runs must contain only SuccessfulRun instances"
            )

        if not all(
            isinstance(run, FailedRun)
            for run in self.failed_runs
        ):
            raise TypeError(
                "failed_runs must contain only FailedRun instances"
            )

        successful_indices = tuple(
            run.sample_index
            for run in self.successful_runs
        )
        failed_indices = tuple(
            run.sample_index
            for run in self.failed_runs
        )

        self._validate_unique_indices(
            indices=successful_indices,
            record_type="successful",
        )
        self._validate_unique_indices(
            indices=failed_indices,
            record_type="failed",
        )

        overlap = set(successful_indices) & set(failed_indices)

        if overlap:
            formatted_indices = ", ".join(
                str(index)
                for index in sorted(overlap)
            )
            raise ValueError(
                "sample indices cannot appear in both successful and "
                f"failed runs: {formatted_indices}"
            )

        all_indices = successful_indices + failed_indices
        expected_indices = set(range(len(self.samples)))
        actual_indices = set(all_indices)

        out_of_range = sorted(
            index
            for index in actual_indices
            if index not in expected_indices
        )

        if out_of_range:
            formatted_indices = ", ".join(
                str(index)
                for index in out_of_range
            )
            raise ValueError(
                "run records contain sample indices outside the "
                f"SampleSet range: {formatted_indices}"
            )

        missing_indices = sorted(
            expected_indices - actual_indices
        )

        if missing_indices:
            formatted_indices = ", ".join(
                str(index)
                for index in missing_indices
            )
            raise ValueError(
                "every sample must have exactly one run record; "
                f"missing sample indices: {formatted_indices}"
            )

    @staticmethod
    def _validate_unique_indices(
        indices: tuple[int, ...],
        record_type: str,
    ) -> None:
        """Ensure one record type does not contain duplicate indices."""

        if len(indices) == len(set(indices)):
            return

        duplicate_indices = sorted(
            {
                index
                for index in indices
                if indices.count(index) > 1
            }
        )

        formatted_indices = ", ".join(
            str(index)
            for index in duplicate_indices
        )

        raise ValueError(
            f"{record_type} run indices must be unique; "
            f"duplicates: {formatted_indices}"
        )

    @property
    def number_of_samples(self) -> int:
        """Return the number of sampled parameter sets."""

        return len(self.samples)

    @property
    def number_of_successes(self) -> int:
        """Return the number of successful runs."""

        return len(self.successful_runs)

    @property
    def number_of_failures(self) -> int:
        """Return the number of failed runs."""

        return len(self.failed_runs)

    @property
    def success_rate(self) -> float:
        """Return the fraction of samples that completed successfully."""

        return self.number_of_successes / self.number_of_samples

    @property
    def failure_rate(self) -> float:
        """Return the fraction of samples that failed."""

        return self.number_of_failures / self.number_of_samples

    @property
    def successful_indices(self) -> tuple[int, ...]:
        """Return successful sample indices in stored record order."""

        return tuple(
            run.sample_index
            for run in self.successful_runs
        )

    @property
    def failed_indices(self) -> tuple[int, ...]:
        """Return failed sample indices in stored record order."""

        return tuple(
            run.sample_index
            for run in self.failed_runs
        )

    @property
    def outputs(self) -> tuple[OutputT_co, ...]:
        """Return successful runner outputs in stored record order."""

        return tuple(
            run.output
            for run in self.successful_runs
        )

    def status_dataframe(self) -> pd.DataFrame:
        """Return one status row for every original sample.

        Returns
        -------
        pandas.DataFrame
            Table ordered by ``sample_id`` with success/failure status
            and failure diagnostics.
        """

        successful_by_index = {
            run.sample_index: run
            for run in self.successful_runs
        }
        failed_by_index = {
            run.sample_index: run
            for run in self.failed_runs
        }

        records: list[dict[str, object]] = []

        for sample_index in range(self.number_of_samples):
            if sample_index in successful_by_index:
                records.append(
                    {
                        "sample_id": sample_index,
                        "status": "success",
                        "stage": None,
                        "error_type": None,
                        "error_message": None,
                    }
                )
                continue

            failed_run = failed_by_index[sample_index]

            records.append(
                {
                    "sample_id": sample_index,
                    "status": "failed",
                    "stage": failed_run.stage.value,
                    "error_type": failed_run.error_type,
                    "error_message": failed_run.error_message,
                }
            )

        return pd.DataFrame.from_records(
            records,
            columns=[
                "sample_id",
                "status",
                "stage",
                "error_type",
                "error_message",
            ],
        )