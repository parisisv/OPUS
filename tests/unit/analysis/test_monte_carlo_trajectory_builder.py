"""Tests for Monte Carlo trajectory-data construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from opus.analysis import (
    MonteCarloTrajectoryData,
    TrajectoryData,
    build_monte_carlo_trajectory_data,
)
from opus.monte_carlo import (
    FailedRun,
    FailureStage,
    MonteCarloResult,
    SuccessfulRun,
)
from opus.sampling import SampleSet


@dataclass(frozen=True, slots=True)
class FakeDynamicOutput:
    """Simple dynamic output used by trajectory-builder tests."""

    time: np.ndarray
    concentration: np.ndarray
    temperature: np.ndarray


class FakeTrajectoryExtractor:
    """Extract the two trajectories from a fake dynamic output."""

    def extract(
        self,
        output: FakeDynamicOutput,
    ) -> TrajectoryData:
        return TrajectoryData(
            time=output.time,
            trajectories={
                "concentration":
                    output.concentration,
                "temperature":
                    output.temperature,
            },
        )


@pytest.fixture
def sample_set() -> SampleSet:
    """Return a four-sample Monte Carlo sample set."""

    return SampleSet(
        values=np.array(
            [
                [1.0],
                [2.0],
                [3.0],
                [4.0],
            ]
        ),
        parameter_names=(
            "Input",
        ),
        parameter_paths=(
            "input.value",
        ),
        seed=42,
        method="monte_carlo",
        distribution_metadata=(
            {"kind": "uniform"},
        ),
    )


def make_output(
    value: float,
    *,
    time: np.ndarray | None = None,
) -> FakeDynamicOutput:
    """Create deterministic fake trajectory output."""

    if time is None:
        time = np.array(
            [0.0, 1.0, 2.0]
        )

    return FakeDynamicOutput(
        time=time,
        concentration=np.array(
            [
                value,
                value + 1.0,
                value + 2.0,
            ]
        ),
        temperature=np.array(
            [
                value + 100.0,
                value + 101.0,
                value + 102.0,
            ]
        ),
    )


@pytest.fixture
def monte_carlo_result(
    sample_set: SampleSet,
) -> MonteCarloResult[FakeDynamicOutput]:
    """Return a campaign with three successes and one failure."""

    return MonteCarloResult(
        samples=sample_set,
        successful_runs=(
            SuccessfulRun(
                sample_index=3,
                output=make_output(30.0),
            ),
            SuccessfulRun(
                sample_index=0,
                output=make_output(10.0),
            ),
            SuccessfulRun(
                sample_index=2,
                output=make_output(20.0),
            ),
        ),
        failed_runs=(
            FailedRun(
                sample_index=1,
                stage=FailureStage.RUNNER_EXECUTION,
                error_type="RuntimeError",
                error_message="Simulation failed.",
            ),
        ),
    )


def test_builder_returns_monte_carlo_trajectory_data(
    monte_carlo_result: MonteCarloResult[
        FakeDynamicOutput
    ],
):
    data = build_monte_carlo_trajectory_data(
        result=monte_carlo_result,
        extractor=FakeTrajectoryExtractor(),
    )

    assert isinstance(
        data,
        MonteCarloTrajectoryData,
    )


def test_builder_preserves_original_successful_sample_order(
    monte_carlo_result: MonteCarloResult[
        FakeDynamicOutput
    ],
):
    data = build_monte_carlo_trajectory_data(
        result=monte_carlo_result,
        extractor=FakeTrajectoryExtractor(),
    )

    assert data.sample_ids == (
        0,
        2,
        3,
    )


def test_builder_excludes_failed_samples(
    monte_carlo_result: MonteCarloResult[
        FakeDynamicOutput
    ],
):
    data = build_monte_carlo_trajectory_data(
        result=monte_carlo_result,
        extractor=FakeTrajectoryExtractor(),
    )

    assert data.number_of_samples == 3
    assert 1 not in data.sample_ids


def test_builder_preserves_reference_time_grid(
    monte_carlo_result: MonteCarloResult[
        FakeDynamicOutput
    ],
):
    data = build_monte_carlo_trajectory_data(
        result=monte_carlo_result,
        extractor=FakeTrajectoryExtractor(),
    )

    np.testing.assert_array_equal(
        data.time,
        np.array(
            [0.0, 1.0, 2.0]
        ),
    )


def test_builder_stacks_trajectories_by_sample(
    monte_carlo_result: MonteCarloResult[
        FakeDynamicOutput
    ],
):
    data = build_monte_carlo_trajectory_data(
        result=monte_carlo_result,
        extractor=FakeTrajectoryExtractor(),
    )

    np.testing.assert_array_equal(
        data["concentration"],
        np.array(
            [
                [10.0, 11.0, 12.0],
                [20.0, 21.0, 22.0],
                [30.0, 31.0, 32.0],
            ]
        ),
    )

    np.testing.assert_array_equal(
        data["temperature"],
        np.array(
            [
                [110.0, 111.0, 112.0],
                [120.0, 121.0, 122.0],
                [130.0, 131.0, 132.0],
            ]
        ),
    )


def test_builder_preserves_trajectory_name_order(
    monte_carlo_result: MonteCarloResult[
        FakeDynamicOutput
    ],
):
    data = build_monte_carlo_trajectory_data(
        result=monte_carlo_result,
        extractor=FakeTrajectoryExtractor(),
    )

    assert data.trajectory_names == (
        "concentration",
        "temperature",
    )


def test_builder_accepts_different_mapping_order(
    monte_carlo_result: MonteCarloResult[
        FakeDynamicOutput
    ],
):
    class ReorderedExtractor:
        def extract(
            self,
            output: FakeDynamicOutput,
        ) -> TrajectoryData:
            if output.concentration[0] >= 20.0:
                trajectories = {
                    "temperature":
                        output.temperature,
                    "concentration":
                        output.concentration,
                }
            else:
                trajectories = {
                    "concentration":
                        output.concentration,
                    "temperature":
                        output.temperature,
                }

            return TrajectoryData(
                time=output.time,
                trajectories=trajectories,
            )

    data = build_monte_carlo_trajectory_data(
        result=monte_carlo_result,
        extractor=ReorderedExtractor(),
    )

    assert data.trajectory_names == (
        "concentration",
        "temperature",
    )

    np.testing.assert_array_equal(
        data["concentration"][:, 0],
        np.array(
            [10.0, 20.0, 30.0]
        ),
    )


def test_builder_rejects_mismatched_time_grid(
    sample_set: SampleSet,
):
    result = MonteCarloResult(
        samples=sample_set,
        successful_runs=(
            SuccessfulRun(
                sample_index=0,
                output=make_output(10.0),
            ),
            SuccessfulRun(
                sample_index=1,
                output=make_output(
                    20.0,
                    time=np.array(
                        [0.0, 1.0, 2.1]
                    ),
                ),
            ),
            SuccessfulRun(
                sample_index=2,
                output=make_output(30.0),
            ),
            SuccessfulRun(
                sample_index=3,
                output=make_output(40.0),
            ),
        ),
        failed_runs=(),
    )

    with pytest.raises(
        ValueError,
        match=(
            "time grid for sample 1 does not match "
            "the reference time grid"
        ),
    ):
        build_monte_carlo_trajectory_data(
            result=result,
            extractor=FakeTrajectoryExtractor(),
        )


def test_builder_rejects_mismatched_trajectory_schema(
    monte_carlo_result: MonteCarloResult[
        FakeDynamicOutput
    ],
):
    class InconsistentExtractor:
        def extract(
            self,
            output: FakeDynamicOutput,
        ) -> TrajectoryData:
            if output.concentration[0] == 20.0:
                return TrajectoryData(
                    time=output.time,
                    trajectories={
                        "concentration":
                            output.concentration,
                    },
                )

            return TrajectoryData(
                time=output.time,
                trajectories={
                    "concentration":
                        output.concentration,
                    "temperature":
                        output.temperature,
                },
            )

    with pytest.raises(
        ValueError,
        match=(
            "trajectory schema for sample 2 "
            "does not match the reference schema"
        ),
    ):
        build_monte_carlo_trajectory_data(
            result=monte_carlo_result,
            extractor=InconsistentExtractor(),
        )


def test_builder_reports_missing_trajectory_name(
    monte_carlo_result: MonteCarloResult[
        FakeDynamicOutput
    ],
):
    class MissingTrajectoryExtractor:
        def extract(
            self,
            output: FakeDynamicOutput,
        ) -> TrajectoryData:
            if output.concentration[0] == 20.0:
                return TrajectoryData(
                    time=output.time,
                    trajectories={
                        "concentration":
                            output.concentration,
                    },
                )

            return TrajectoryData(
                time=output.time,
                trajectories={
                    "concentration":
                        output.concentration,
                    "temperature":
                        output.temperature,
                },
            )

    with pytest.raises(
        ValueError,
        match="missing: temperature",
    ):
        build_monte_carlo_trajectory_data(
            result=monte_carlo_result,
            extractor=MissingTrajectoryExtractor(),
        )


def test_builder_reports_unexpected_trajectory_name(
    monte_carlo_result: MonteCarloResult[
        FakeDynamicOutput
    ],
):
    class ExtraTrajectoryExtractor:
        def extract(
            self,
            output: FakeDynamicOutput,
        ) -> TrajectoryData:
            trajectories = {
                "concentration":
                    output.concentration,
                "temperature":
                    output.temperature,
            }

            if output.concentration[0] == 20.0:
                trajectories["pressure"] = np.array(
                    [1.0, 1.0, 1.0]
                )

            return TrajectoryData(
                time=output.time,
                trajectories=trajectories,
            )

    with pytest.raises(
        ValueError,
        match="unexpected: pressure",
    ):
        build_monte_carlo_trajectory_data(
            result=monte_carlo_result,
            extractor=ExtraTrajectoryExtractor(),
        )


def test_builder_requires_successful_run(
    sample_set: SampleSet,
):
    result: MonteCarloResult[
        FakeDynamicOutput
    ] = MonteCarloResult(
        samples=sample_set,
        successful_runs=(),
        failed_runs=tuple(
            FailedRun(
                sample_index=sample_index,
                stage=FailureStage.RUNNER_EXECUTION,
                error_type="RuntimeError",
                error_message="Failed.",
            )
            for sample_index in range(4)
        ),
    )

    with pytest.raises(
        ValueError,
        match="at least one successful run",
    ):
        build_monte_carlo_trajectory_data(
            result=result,
            extractor=FakeTrajectoryExtractor(),
        )


def test_builder_requires_trajectory_extractor(
    monte_carlo_result: MonteCarloResult[
        FakeDynamicOutput
    ],
):
    class InvalidExtractor:
        pass

    with pytest.raises(
        TypeError,
        match="must satisfy the TrajectoryExtractor protocol",
    ):
        build_monte_carlo_trajectory_data(
            result=monte_carlo_result,
            extractor=InvalidExtractor(),  # type: ignore[arg-type]
        )


def test_builder_requires_trajectory_data_return_value(
    monte_carlo_result: MonteCarloResult[
        FakeDynamicOutput
    ],
):
    class InvalidReturnExtractor:
        def extract(
            self,
            output: FakeDynamicOutput,
        ) -> dict[str, np.ndarray]:
            return {
                "temperature":
                    output.temperature
            }

    with pytest.raises(
        TypeError,
        match=(
            "extractor must return a TrajectoryData instance"
        ),
    ):
        build_monte_carlo_trajectory_data(
            result=monte_carlo_result,
            extractor=InvalidReturnExtractor(),  # type: ignore[arg-type]
        )