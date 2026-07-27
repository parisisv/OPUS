"""Tests for individual Monte Carlo run records."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from opus.monte_carlo import (
    FailedRun,
    FailureStage,
    SuccessfulRun,
)


def test_successful_run_preserves_index_and_output():
    output = {
        "conversion": 0.82,
        "maximum_temperature": 315.0,
    }

    run = SuccessfulRun(
        sample_index=3,
        output=output,
    )

    assert run.sample_index == 3
    assert run.output is output


def test_successful_run_supports_generic_output_types():
    numeric_run: SuccessfulRun[float] = SuccessfulRun(
        sample_index=0,
        output=12.5,
    )

    mapping_run: SuccessfulRun[dict[str, Any]] = SuccessfulRun(
        sample_index=1,
        output={"status": "complete"},
    )

    assert numeric_run.output == 12.5
    assert mapping_run.output == {"status": "complete"}


def test_successful_run_is_immutable():
    run = SuccessfulRun(
        sample_index=0,
        output=10.0,
    )

    with pytest.raises(FrozenInstanceError):
        run.sample_index = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    "sample_index",
    [
        -1,
        -10,
    ],
)
def test_successful_run_rejects_negative_index(
    sample_index: int,
):
    with pytest.raises(
        ValueError,
        match="sample_index must be non-negative",
    ):
        SuccessfulRun(
            sample_index=sample_index,
            output=1.0,
        )


@pytest.mark.parametrize(
    "sample_index",
    [
        True,
        1.5,
        "1",
    ],
)
def test_successful_run_rejects_non_integer_index(
    sample_index: object,
):
    with pytest.raises(
        TypeError,
        match="sample_index must be an integer",
    ):
        SuccessfulRun(
            sample_index=sample_index,  # type: ignore[arg-type]
            output=1.0,
        )


def test_failed_run_preserves_diagnostics():
    run = FailedRun(
        sample_index=5,
        stage=FailureStage.RUNNER_EXECUTION,
        error_type="RuntimeError",
        error_message="ODE solver failed.",
    )

    assert run.sample_index == 5
    assert run.stage is FailureStage.RUNNER_EXECUTION
    assert run.error_type == "RuntimeError"
    assert run.error_message == "ODE solver failed."


def test_failed_run_from_exception():
    error = RuntimeError("Required step size is too small.")

    run = FailedRun.from_exception(
        sample_index=7,
        stage=FailureStage.RUNNER_EXECUTION,
        error=error,
    )

    assert run == FailedRun(
        sample_index=7,
        stage=FailureStage.RUNNER_EXECUTION,
        error_type="RuntimeError",
        error_message="Required step size is too small.",
    )


def test_failed_run_handles_exception_without_message():
    error = RuntimeError()

    run = FailedRun.from_exception(
        sample_index=2,
        stage=FailureStage.RUNNER_EXECUTION,
        error=error,
    )

    assert run.error_type == "RuntimeError"
    assert run.error_message == "RuntimeError()"


def test_failed_run_is_immutable():
    run = FailedRun(
        sample_index=0,
        stage=FailureStage.PARAMETER_APPLICATION,
        error_type="ValueError",
        error_message="Invalid sampled parameter.",
    )

    with pytest.raises(FrozenInstanceError):
        run.error_message = "Changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("error_type", "error_message"),
    [
        ("", "An error occurred."),
        ("   ", "An error occurred."),
        ("ValueError", ""),
        ("ValueError", "   "),
    ],
)
def test_failed_run_rejects_empty_diagnostics(
    error_type: str,
    error_message: str,
):
    with pytest.raises(ValueError):
        FailedRun(
            sample_index=0,
            stage=FailureStage.PARAMETER_APPLICATION,
            error_type=error_type,
            error_message=error_message,
        )


def test_failed_run_rejects_invalid_stage():
    with pytest.raises(
        TypeError,
        match="stage must be a FailureStage",
    ):
        FailedRun(
            sample_index=0,
            stage="runner_execution",  # type: ignore[arg-type]
            error_type="RuntimeError",
            error_message="Simulation failed.",
        )