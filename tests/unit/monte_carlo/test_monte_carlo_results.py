"""Tests for individual and aggregate Monte Carlo result records."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pandas as pd
import pytest

from opus.monte_carlo import (
    FailedRun,
    FailureStage,
    MonteCarloResult,
    SuccessfulRun,
)
from opus.sampling import SampleSet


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
        
@pytest.fixture
def sample_set() -> SampleSet:
    """Return a four-row sample set for result-container tests."""

    return SampleSet(
        values=np.array(
            [
                [950.0, 49_000.0],
                [975.0, 49_500.0],
                [1025.0, 50_500.0],
                [1050.0, 51_000.0],
            ],
            dtype=float,
        ),
        parameter_names=(
            "Feed concentration",
            "Activation energy",
        ),
        parameter_paths=(
            "feed.concentration",
            "kinetics.activation_energy",
        ),
        seed=42,
        method="monte_carlo",
        distribution_metadata=(
            {
                "kind": "normal",
                "mean": 1000.0,
                "standard_deviation": 50.0,
            },
            {
                "kind": "triangular",
                "lower": 48_000.0,
                "mode": 50_000.0,
                "upper": 52_000.0,
            },
        ),
    )


@pytest.fixture
def mixed_monte_carlo_result(
    sample_set: SampleSet,
) -> MonteCarloResult[dict[str, float]]:
    """Return a result containing two successes and two failures."""

    return MonteCarloResult(
        samples=sample_set,
        successful_runs=(
            SuccessfulRun(
                sample_index=0,
                output={"conversion": 0.80},
            ),
            SuccessfulRun(
                sample_index=2,
                output={"conversion": 0.85},
            ),
        ),
        failed_runs=(
            FailedRun(
                sample_index=1,
                stage=FailureStage.PARAMETER_APPLICATION,
                error_type="ValidationError",
                error_message="Invalid activation energy.",
            ),
            FailedRun(
                sample_index=3,
                stage=FailureStage.RUNNER_EXECUTION,
                error_type="RuntimeError",
                error_message="ODE solver failed.",
            ),
        ),
    )
    
def test_monte_carlo_result_preserves_run_records(
    sample_set: SampleSet,
    mixed_monte_carlo_result: MonteCarloResult[
        dict[str, float]
    ],
):
    result = mixed_monte_carlo_result

    assert result.samples is sample_set

    assert result.successful_runs == (
        SuccessfulRun(
            sample_index=0,
            output={"conversion": 0.80},
        ),
        SuccessfulRun(
            sample_index=2,
            output={"conversion": 0.85},
        ),
    )

    assert result.failed_runs == (
        FailedRun(
            sample_index=1,
            stage=FailureStage.PARAMETER_APPLICATION,
            error_type="ValidationError",
            error_message="Invalid activation energy.",
        ),
        FailedRun(
            sample_index=3,
            stage=FailureStage.RUNNER_EXECUTION,
            error_type="RuntimeError",
            error_message="ODE solver failed.",
        ),
    )


def test_monte_carlo_result_counts(
    mixed_monte_carlo_result: MonteCarloResult[
        dict[str, float]
    ],
):
    result = mixed_monte_carlo_result

    assert result.number_of_samples == 4
    assert result.number_of_successes == 2
    assert result.number_of_failures == 2


def test_monte_carlo_result_rates(
    mixed_monte_carlo_result: MonteCarloResult[
        dict[str, float]
    ],
):
    result = mixed_monte_carlo_result

    assert result.success_rate == pytest.approx(0.5)
    assert result.failure_rate == pytest.approx(0.5)

    assert (
        result.success_rate + result.failure_rate
        == pytest.approx(1.0)
    )


def test_monte_carlo_result_index_properties_preserve_record_order(
    mixed_monte_carlo_result: MonteCarloResult[
        dict[str, float]
    ],
):
    result = mixed_monte_carlo_result

    assert result.successful_indices == (0, 2)
    assert result.failed_indices == (1, 3)


def test_monte_carlo_result_outputs_preserve_success_order(
    mixed_monte_carlo_result: MonteCarloResult[
        dict[str, float]
    ],
):
    result = mixed_monte_carlo_result

    assert result.outputs == (
        {"conversion": 0.80},
        {"conversion": 0.85},
    )
    
def test_monte_carlo_result_supports_all_successful_runs(
    sample_set: SampleSet,
):
    result = MonteCarloResult(
        samples=sample_set,
        successful_runs=tuple(
            SuccessfulRun(
                sample_index=index,
                output=float(index),
            )
            for index in range(len(sample_set))
        ),
        failed_runs=(),
    )

    assert result.number_of_successes == 4
    assert result.number_of_failures == 0
    assert result.success_rate == pytest.approx(1.0)
    assert result.failure_rate == pytest.approx(0.0)

    assert result.successful_indices == (0, 1, 2, 3)
    assert result.failed_indices == ()


def test_monte_carlo_result_supports_all_failed_runs(
    sample_set: SampleSet,
):
    result = MonteCarloResult(
        samples=sample_set,
        successful_runs=(),
        failed_runs=tuple(
            FailedRun(
                sample_index=index,
                stage=FailureStage.RUNNER_EXECUTION,
                error_type="RuntimeError",
                error_message=f"Run {index} failed.",
            )
            for index in range(len(sample_set))
        ),
    )

    assert result.number_of_successes == 0
    assert result.number_of_failures == 4
    assert result.success_rate == pytest.approx(0.0)
    assert result.failure_rate == pytest.approx(1.0)

    assert result.successful_indices == ()
    assert result.failed_indices == (0, 1, 2, 3)
    assert result.outputs == ()
    
def test_monte_carlo_result_is_immutable(
    mixed_monte_carlo_result: MonteCarloResult[
        dict[str, float]
    ],
):
    with pytest.raises(FrozenInstanceError):
        mixed_monte_carlo_result.failed_runs = ()  # type: ignore[misc]


def test_monte_carlo_result_rejects_non_sample_set():
    with pytest.raises(
        TypeError,
        match="samples must be a SampleSet instance",
    ):
        MonteCarloResult(
            samples=object(),  # type: ignore[arg-type]
            successful_runs=(),
            failed_runs=(),
        )


def test_monte_carlo_result_requires_success_tuple(
    sample_set: SampleSet,
):
    with pytest.raises(
        TypeError,
        match="successful_runs must be a tuple",
    ):
        MonteCarloResult(
            samples=sample_set,
            successful_runs=[],  # type: ignore[arg-type]
            failed_runs=(
                FailedRun(
                    sample_index=0,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Failed.",
                ),
                FailedRun(
                    sample_index=1,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Failed.",
                ),
                FailedRun(
                    sample_index=2,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Failed.",
                ),
                FailedRun(
                    sample_index=3,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Failed.",
                ),
            ),
        )


def test_monte_carlo_result_requires_failure_tuple(
    sample_set: SampleSet,
):
    with pytest.raises(
        TypeError,
        match="failed_runs must be a tuple",
    ):
        MonteCarloResult(
            samples=sample_set,
            successful_runs=tuple(
                SuccessfulRun(
                    sample_index=index,
                    output=float(index),
                )
                for index in range(len(sample_set))
            ),
            failed_runs=[],  # type: ignore[arg-type]
        )


def test_monte_carlo_result_rejects_invalid_success_record_type(
    sample_set: SampleSet,
):
    with pytest.raises(
        TypeError,
        match=(
            "successful_runs must contain only "
            "SuccessfulRun instances"
        ),
    ):
        MonteCarloResult(
            samples=sample_set,
            successful_runs=(
                "not a run",  # type: ignore[arg-type]
            ),
            failed_runs=(
                FailedRun(
                    sample_index=0,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Failed.",
                ),
                FailedRun(
                    sample_index=1,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Failed.",
                ),
                FailedRun(
                    sample_index=2,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Failed.",
                ),
                FailedRun(
                    sample_index=3,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Failed.",
                ),
            ),
        )


def test_monte_carlo_result_rejects_invalid_failure_record_type(
    sample_set: SampleSet,
):
    with pytest.raises(
        TypeError,
        match="failed_runs must contain only FailedRun instances",
    ):
        MonteCarloResult(
            samples=sample_set,
            successful_runs=tuple(
                SuccessfulRun(
                    sample_index=index,
                    output=float(index),
                )
                for index in range(len(sample_set))
            ),
            failed_runs=(
                "not a failure",  # type: ignore[arg-type]
            ),
        )
        
def test_monte_carlo_result_rejects_duplicate_success_indices(
    sample_set: SampleSet,
):
    with pytest.raises(
        ValueError,
        match=(
            "successful run indices must be unique; "
            "duplicates: 0"
        ),
    ):
        MonteCarloResult(
            samples=sample_set,
            successful_runs=(
                SuccessfulRun(
                    sample_index=0,
                    output="first",
                ),
                SuccessfulRun(
                    sample_index=0,
                    output="duplicate",
                ),
                SuccessfulRun(
                    sample_index=2,
                    output="third",
                ),
            ),
            failed_runs=(
                FailedRun(
                    sample_index=1,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Failed.",
                ),
                FailedRun(
                    sample_index=3,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Failed.",
                ),
            ),
        )


def test_monte_carlo_result_rejects_duplicate_failure_indices(
    sample_set: SampleSet,
):
    with pytest.raises(
        ValueError,
        match=(
            "failed run indices must be unique; "
            "duplicates: 1"
        ),
    ):
        MonteCarloResult(
            samples=sample_set,
            successful_runs=(
                SuccessfulRun(
                    sample_index=0,
                    output="success",
                ),
                SuccessfulRun(
                    sample_index=2,
                    output="success",
                ),
                SuccessfulRun(
                    sample_index=3,
                    output="success",
                ),
            ),
            failed_runs=(
                FailedRun(
                    sample_index=1,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="First failure.",
                ),
                FailedRun(
                    sample_index=1,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Duplicate failure.",
                ),
            ),
        )
        
def test_monte_carlo_result_rejects_success_failure_overlap(
    sample_set: SampleSet,
):
    with pytest.raises(
        ValueError,
        match=(
            "sample indices cannot appear in both successful "
            "and failed runs: 1"
        ),
    ):
        MonteCarloResult(
            samples=sample_set,
            successful_runs=(
                SuccessfulRun(
                    sample_index=0,
                    output="success",
                ),
                SuccessfulRun(
                    sample_index=1,
                    output="success",
                ),
                SuccessfulRun(
                    sample_index=2,
                    output="success",
                ),
            ),
            failed_runs=(
                FailedRun(
                    sample_index=1,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Also failed.",
                ),
                FailedRun(
                    sample_index=3,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Failed.",
                ),
            ),
        )


def test_monte_carlo_result_rejects_out_of_range_index(
    sample_set: SampleSet,
):
    with pytest.raises(
        ValueError,
        match=(
            "run records contain sample indices outside the "
            "SampleSet range: 4"
        ),
    ):
        MonteCarloResult(
            samples=sample_set,
            successful_runs=(
                SuccessfulRun(
                    sample_index=0,
                    output="success",
                ),
                SuccessfulRun(
                    sample_index=1,
                    output="success",
                ),
                SuccessfulRun(
                    sample_index=2,
                    output="success",
                ),
                SuccessfulRun(
                    sample_index=4,
                    output="out of range",
                ),
            ),
            failed_runs=(
                FailedRun(
                    sample_index=3,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Failed.",
                ),
            ),
        )


def test_monte_carlo_result_rejects_missing_sample_outcomes(
    sample_set: SampleSet,
):
    with pytest.raises(
        ValueError,
        match=(
            "every sample must have exactly one run record; "
            "missing sample indices: 2, 3"
        ),
    ):
        MonteCarloResult(
            samples=sample_set,
            successful_runs=(
                SuccessfulRun(
                    sample_index=0,
                    output="success",
                ),
            ),
            failed_runs=(
                FailedRun(
                    sample_index=1,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Failed.",
                ),
            ),
        )
        
def test_status_dataframe_has_expected_columns_and_order(
    mixed_monte_carlo_result: MonteCarloResult[
        dict[str, float]
    ],
):
    status = mixed_monte_carlo_result.status_dataframe()

    assert isinstance(status, pd.DataFrame)

    assert list(status.columns) == [
        "sample_id",
        "status",
        "stage",
        "error_type",
        "error_message",
    ]

    assert status["sample_id"].tolist() == [0, 1, 2, 3]

    assert status["status"].tolist() == [
        "success",
        "failed",
        "success",
        "failed",
    ]


def test_status_dataframe_contains_failure_diagnostics(
    mixed_monte_carlo_result: MonteCarloResult[
        dict[str, float]
    ],
):
    status = mixed_monte_carlo_result.status_dataframe()

    parameter_failure = status.loc[
        status["sample_id"] == 1
    ].iloc[0]

    assert parameter_failure["status"] == "failed"
    assert (
        parameter_failure["stage"]
        == FailureStage.PARAMETER_APPLICATION.value
    )
    assert parameter_failure["error_type"] == "ValidationError"
    assert (
        parameter_failure["error_message"]
        == "Invalid activation energy."
    )

    runner_failure = status.loc[
        status["sample_id"] == 3
    ].iloc[0]

    assert runner_failure["status"] == "failed"
    assert (
        runner_failure["stage"]
        == FailureStage.RUNNER_EXECUTION.value
    )
    assert runner_failure["error_type"] == "RuntimeError"
    assert (
        runner_failure["error_message"]
        == "ODE solver failed."
    )


def test_status_dataframe_uses_missing_values_for_successes(
    mixed_monte_carlo_result: MonteCarloResult[
        dict[str, float]
    ],
):
    status = mixed_monte_carlo_result.status_dataframe()

    successful_rows = status.loc[
        status["status"] == "success"
    ]

    assert successful_rows["stage"].isna().all()
    assert successful_rows["error_type"].isna().all()
    assert successful_rows["error_message"].isna().all()


def test_status_dataframe_returns_a_new_dataframe(
    mixed_monte_carlo_result: MonteCarloResult[
        dict[str, float]
    ],
):
    first = mixed_monte_carlo_result.status_dataframe()
    second = mixed_monte_carlo_result.status_dataframe()

    assert first is not second

    pd.testing.assert_frame_equal(
        first,
        second,
    )
    

