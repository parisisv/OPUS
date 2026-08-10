"""Tests for CSTR dynamic trajectory extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np

from opus.analysis import (
    CSTRTrajectoryExtractor,
    TrajectoryData,
    TrajectoryExtractor,
)
from opus.models.state import CSTRStateIndex
from opus.runners import CSTRRunResult


class FakeSimulationResult:
    """Minimal SimulationResult-compatible object for extractor tests."""

    def __init__(
        self,
        *,
        time: np.ndarray,
        concentration: np.ndarray,
        temperature: np.ndarray,
    ) -> None:
        self.time = time
        self._trajectories = {
            CSTRStateIndex.CONCENTRATION:
                concentration,
            CSTRStateIndex.TEMPERATURE:
                temperature,
        }
        self.requested_states: list[
            CSTRStateIndex
        ] = []

    def state_trajectory(
        self,
        state_index: CSTRStateIndex,
    ) -> np.ndarray:
        """Return one state trajectory and record the request."""

        self.requested_states.append(
            state_index
        )

        return self._trajectories[
            state_index
        ]


@dataclass(frozen=True, slots=True)
class FakeCSTRRunResult:
    """Minimal CSTRRunResult-compatible test object."""

    simulation_result: FakeSimulationResult


def make_fake_run_result() -> tuple[
    CSTRRunResult,
    FakeSimulationResult,
]:
    """Create a fake CSTR run result for extraction tests."""

    simulation_result = FakeSimulationResult(
        time=np.array(
            [0.0, 1.0, 2.0, 3.0]
        ),
        concentration=np.array(
            [500.0, 450.0, 410.0, 390.0]
        ),
        temperature=np.array(
            [310.0, 312.0, 314.0, 313.0]
        ),
    )

    fake_run_result = FakeCSTRRunResult(
        simulation_result=simulation_result
    )

    return (
        cast(
            CSTRRunResult,
            fake_run_result,
        ),
        simulation_result,
    )


def test_cstr_extractor_satisfies_trajectory_protocol():
    extractor = CSTRTrajectoryExtractor()

    assert isinstance(
        extractor,
        TrajectoryExtractor,
    )


def test_cstr_extractor_returns_trajectory_data():
    output, _ = make_fake_run_result()

    extractor = CSTRTrajectoryExtractor()

    result = extractor.extract(
        output
    )

    assert isinstance(
        result,
        TrajectoryData,
    )


def test_cstr_extractor_preserves_time_grid():
    output, simulation_result = (
        make_fake_run_result()
    )

    trajectory_data = (
        CSTRTrajectoryExtractor().extract(
            output
        )
    )

    np.testing.assert_array_equal(
        trajectory_data.time,
        simulation_result.time,
    )


def test_cstr_extractor_extracts_concentration():
    output, _ = make_fake_run_result()

    trajectory_data = (
        CSTRTrajectoryExtractor().extract(
            output
        )
    )

    np.testing.assert_array_equal(
        trajectory_data["concentration"],
        np.array(
            [500.0, 450.0, 410.0, 390.0]
        ),
    )


def test_cstr_extractor_extracts_temperature():
    output, _ = make_fake_run_result()

    trajectory_data = (
        CSTRTrajectoryExtractor().extract(
            output
        )
    )

    np.testing.assert_array_equal(
        trajectory_data["temperature"],
        np.array(
            [310.0, 312.0, 314.0, 313.0]
        ),
    )


def test_cstr_extractor_exposes_expected_schema():
    output, _ = make_fake_run_result()

    trajectory_data = (
        CSTRTrajectoryExtractor().extract(
            output
        )
    )

    assert trajectory_data.trajectory_names == (
        "concentration",
        "temperature",
    )

    assert (
        trajectory_data.number_of_trajectories
        == 2
    )
    assert (
        trajectory_data.number_of_time_points
        == 4
    )


def test_cstr_extractor_requests_correct_state_indices():
    output, simulation_result = (
        make_fake_run_result()
    )

    CSTRTrajectoryExtractor().extract(
        output
    )

    assert simulation_result.requested_states == [
        CSTRStateIndex.CONCENTRATION,
        CSTRStateIndex.TEMPERATURE,
    ]


def test_cstr_extractor_result_is_independent_of_source_arrays():
    output, simulation_result = (
        make_fake_run_result()
    )

    trajectory_data = (
        CSTRTrajectoryExtractor().extract(
            output
        )
    )

    simulation_result.time[0] = 999.0

    simulation_result._trajectories[
        CSTRStateIndex.CONCENTRATION
    ][0] = 999.0

    simulation_result._trajectories[
        CSTRStateIndex.TEMPERATURE
    ][0] = 999.0

    assert trajectory_data.time[0] == 0.0
    assert (
        trajectory_data["concentration"][0]
        == 500.0
    )
    assert (
        trajectory_data["temperature"][0]
        == 310.0
    )