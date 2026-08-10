"""Tests for generic Monte Carlo trajectory data structures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from opus.analysis import (
    TrajectoryData,
    MonteCarloTrajectoryData,    
    TrajectoryExtractor,
)


@dataclass(frozen=True, slots=True)
class FakeOutput:
    """Simple fake dynamic simulation output."""

    time: np.ndarray
    concentration: np.ndarray
    temperature: np.ndarray


class FakeTrajectoryExtractor:
    """Protocol-compatible fake trajectory extractor."""

    def extract(
        self,
        output: FakeOutput,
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
def valid_time() -> np.ndarray:
    return np.array(
        [0.0, 1.0, 2.0, 3.0],
        dtype=float,
    )


@pytest.fixture
def trajectory_data(
    valid_time: np.ndarray,
) -> TrajectoryData:
    return TrajectoryData(
        time=valid_time,
        trajectories={
            "concentration": np.array(
                [10.0, 8.0, 6.0, 5.0]
            ),
            "temperature": np.array(
                [300.0, 305.0, 310.0, 308.0]
            ),
        },
    )


def test_fake_extractor_satisfies_protocol():
    assert isinstance(
        FakeTrajectoryExtractor(),
        TrajectoryExtractor,
    )


def test_object_without_extract_does_not_satisfy_protocol():
    class InvalidExtractor:
        pass

    assert not isinstance(
        InvalidExtractor(),
        TrajectoryExtractor,
    )


def test_trajectory_data_preserves_values(
    trajectory_data: TrajectoryData,
):
    np.testing.assert_array_equal(
        trajectory_data.time,
        np.array(
            [0.0, 1.0, 2.0, 3.0]
        ),
    )

    np.testing.assert_array_equal(
        trajectory_data[
            "concentration"
        ],
        np.array(
            [10.0, 8.0, 6.0, 5.0]
        ),
    )

    np.testing.assert_array_equal(
        trajectory_data[
            "temperature"
        ],
        np.array(
            [300.0, 305.0, 310.0, 308.0]
        ),
    )


def test_trajectory_data_properties(
    trajectory_data: TrajectoryData,
):
    assert (
        trajectory_data.number_of_time_points
        == 4
    )
    assert (
        trajectory_data.number_of_trajectories
        == 2
    )
    assert trajectory_data.trajectory_names == (
        "concentration",
        "temperature",
    )


def test_trajectory_data_copies_input_arrays():
    time = np.array(
        [0.0, 1.0, 2.0]
    )
    temperature = np.array(
        [300.0, 305.0, 310.0]
    )

    data = TrajectoryData(
        time=time,
        trajectories={
            "temperature": temperature,
        },
    )

    time[0] = 999.0
    temperature[0] = 999.0

    assert data.time[0] == pytest.approx(0.0)
    assert (
        data["temperature"][0]
        == pytest.approx(300.0)
    )


def test_trajectory_arrays_are_read_only(
    trajectory_data: TrajectoryData,
):
    assert not trajectory_data.time.flags.writeable

    assert not trajectory_data[
        "concentration"
    ].flags.writeable

    assert not trajectory_data[
        "temperature"
    ].flags.writeable

    with pytest.raises(ValueError):
        trajectory_data.time[0] = 1.0

    with pytest.raises(ValueError):
        trajectory_data[
            "temperature"
        ][0] = 400.0


def test_trajectory_mapping_is_immutable(
    trajectory_data: TrajectoryData,
):
    with pytest.raises(TypeError):
        trajectory_data.trajectories[
            "new"
        ] = np.array(  # type: ignore[index]
            [1.0, 2.0, 3.0, 4.0]
        )


def test_trajectory_lookup_rejects_unknown_name(
    trajectory_data: TrajectoryData,
):
    with pytest.raises(KeyError):
        trajectory_data[
            "unknown"
        ]


def test_trajectory_data_requires_numpy_time_array():
    with pytest.raises(
        TypeError,
        match="time must be a NumPy array",
    ):
        TrajectoryData(
            time=[0.0, 1.0],  # type: ignore[arg-type]
            trajectories={
                "x": np.array(
                    [1.0, 2.0]
                )
            },
        )


def test_trajectory_data_rejects_multidimensional_time():
    with pytest.raises(
        ValueError,
        match="time must be one-dimensional",
    ):
        TrajectoryData(
            time=np.array(
                [[0.0, 1.0]]
            ),
            trajectories={
                "x": np.array(
                    [1.0, 2.0]
                )
            },
        )


def test_trajectory_data_rejects_empty_time():
    with pytest.raises(
        ValueError,
        match="time must contain at least one point",
    ):
        TrajectoryData(
            time=np.array([]),
            trajectories={
                "x": np.array([])
            },
        )


@pytest.mark.parametrize(
    "time",
    [
        np.array(
            [0.0, np.nan, 2.0]
        ),
        np.array(
            [0.0, np.inf, 2.0]
        ),
        np.array(
            [0.0, -np.inf, 2.0]
        ),
    ],
)
def test_trajectory_data_rejects_nonfinite_time(
    time: np.ndarray,
):
    with pytest.raises(
        ValueError,
        match="time must contain only finite values",
    ):
        TrajectoryData(
            time=time,
            trajectories={
                "x": np.array(
                    [1.0, 2.0, 3.0]
                )
            },
        )


@pytest.mark.parametrize(
    "time",
    [
        np.array(
            [0.0, 0.0, 1.0]
        ),
        np.array(
            [0.0, 2.0, 1.0]
        ),
    ],
)
def test_trajectory_data_requires_strictly_increasing_time(
    time: np.ndarray,
):
    with pytest.raises(
        ValueError,
        match="time must be strictly increasing",
    ):
        TrajectoryData(
            time=time,
            trajectories={
                "x": np.array(
                    [1.0, 2.0, 3.0]
                )
            },
        )


def test_trajectory_data_requires_mapping():
    with pytest.raises(
        TypeError,
        match="trajectories must be a mapping",
    ):
        TrajectoryData(
            time=np.array(
                [0.0, 1.0]
            ),
            trajectories=[  # type: ignore[arg-type]
                np.array(
                    [1.0, 2.0]
                )
            ],
        )


def test_trajectory_data_requires_at_least_one_trajectory(
    valid_time: np.ndarray,
):
    with pytest.raises(
        ValueError,
        match=(
            "trajectories must contain "
            "at least one trajectory"
        ),
    ):
        TrajectoryData(
            time=valid_time,
            trajectories={},
        )


def test_trajectory_data_rejects_non_string_name(
    valid_time: np.ndarray,
):
    with pytest.raises(
        TypeError,
        match="trajectory names must be strings",
    ):
        TrajectoryData(
            time=valid_time,
            trajectories={
                1: np.array(  # type: ignore[dict-item]
                    [1.0, 2.0, 3.0, 4.0]
                )
            },
        )


def test_trajectory_data_rejects_empty_name(
    valid_time: np.ndarray,
):
    with pytest.raises(
        ValueError,
        match="trajectory names must not be empty",
    ):
        TrajectoryData(
            time=valid_time,
            trajectories={
                "   ": np.array(
                    [1.0, 2.0, 3.0, 4.0]
                )
            },
        )


def test_trajectory_data_requires_numpy_trajectory(
    valid_time: np.ndarray,
):
    with pytest.raises(
        TypeError,
        match=(
            "trajectory 'temperature' "
            "must be a NumPy array"
        ),
    ):
        TrajectoryData(
            time=valid_time,
            trajectories={
                "temperature": [
                    300.0,
                    301.0,
                    302.0,
                    303.0,
                ]
            },  # type: ignore[dict-item]
        )


def test_trajectory_data_rejects_multidimensional_trajectory(
    valid_time: np.ndarray,
):
    with pytest.raises(
        ValueError,
        match=(
            "trajectory 'temperature' "
            "must be one-dimensional"
        ),
    ):
        TrajectoryData(
            time=valid_time,
            trajectories={
                "temperature": np.array(
                    [
                        [
                            300.0,
                            301.0,
                            302.0,
                            303.0,
                        ]
                    ]
                )
            },
        )


def test_trajectory_data_rejects_length_mismatch(
    valid_time: np.ndarray,
):
    with pytest.raises(
        ValueError,
        match=(
            "trajectory 'temperature' length "
            "must match the time-grid length"
        ),
    ):
        TrajectoryData(
            time=valid_time,
            trajectories={
                "temperature": np.array(
                    [300.0, 301.0]
                )
            },
        )


@pytest.mark.parametrize(
    "trajectory",
    [
        np.array(
            [1.0, np.nan, 3.0, 4.0]
        ),
        np.array(
            [1.0, np.inf, 3.0, 4.0]
        ),
        np.array(
            [1.0, -np.inf, 3.0, 4.0]
        ),
    ],
)
def test_trajectory_data_rejects_nonfinite_trajectory(
    valid_time: np.ndarray,
    trajectory: np.ndarray,
):
    with pytest.raises(
        ValueError,
        match=(
            "trajectory 'x' must contain "
            "only finite values"
        ),
    ):
        TrajectoryData(
            time=valid_time,
            trajectories={
                "x": trajectory,
            },
        )


@pytest.fixture
def monte_carlo_trajectory_data() -> MonteCarloTrajectoryData:
    """Return aligned trajectory data from three successful runs."""

    return MonteCarloTrajectoryData(
        time=np.array(
            [0.0, 1.0, 2.0, 3.0]
        ),
        sample_ids=(
            0,
            2,
            5,
        ),
        trajectories={
            "concentration": np.array(
                [
                    [10.0, 8.0, 6.0, 5.0],
                    [11.0, 9.0, 7.0, 6.0],
                    [12.0, 9.5, 7.5, 6.5],
                ]
            ),
            "temperature": np.array(
                [
                    [300.0, 305.0, 310.0, 308.0],
                    [300.0, 306.0, 312.0, 309.0],
                    [300.0, 307.0, 314.0, 310.0],
                ]
            ),
        },
    )


def test_monte_carlo_trajectory_data_preserves_values(
    monte_carlo_trajectory_data: MonteCarloTrajectoryData,
):
    data = monte_carlo_trajectory_data

    np.testing.assert_array_equal(
        data.time,
        np.array(
            [0.0, 1.0, 2.0, 3.0]
        ),
    )

    assert data.sample_ids == (
        0,
        2,
        5,
    )

    np.testing.assert_array_equal(
        data["temperature"],
        np.array(
            [
                [300.0, 305.0, 310.0, 308.0],
                [300.0, 306.0, 312.0, 309.0],
                [300.0, 307.0, 314.0, 310.0],
            ]
        ),
    )


def test_monte_carlo_trajectory_data_properties(
    monte_carlo_trajectory_data: MonteCarloTrajectoryData,
):
    data = monte_carlo_trajectory_data

    assert data.number_of_samples == 3
    assert data.number_of_time_points == 4
    assert data.number_of_trajectories == 2

    assert data.trajectory_names == (
        "concentration",
        "temperature",
    )


def test_monte_carlo_trajectory_data_preserves_sample_id_order():
    data = MonteCarloTrajectoryData(
        time=np.array(
            [0.0, 1.0]
        ),
        sample_ids=(
            7,
            1,
            4,
        ),
        trajectories={
            "x": np.array(
                [
                    [1.0, 2.0],
                    [3.0, 4.0],
                    [5.0, 6.0],
                ]
            )
        },
    )

    assert data.sample_ids == (
        7,
        1,
        4,
    )


def test_monte_carlo_trajectory_data_copies_input_arrays():
    time = np.array(
        [0.0, 1.0]
    )
    matrix = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )

    data = MonteCarloTrajectoryData(
        time=time,
        sample_ids=(0, 1),
        trajectories={
            "x": matrix,
        },
    )

    time[0] = 999.0
    matrix[0, 0] = 999.0

    assert data.time[0] == pytest.approx(0.0)
    assert data["x"][0, 0] == pytest.approx(1.0)


def test_monte_carlo_trajectory_arrays_are_read_only(
    monte_carlo_trajectory_data: MonteCarloTrajectoryData,
):
    data = monte_carlo_trajectory_data

    assert not data.time.flags.writeable
    assert not data["temperature"].flags.writeable

    with pytest.raises(ValueError):
        data.time[0] = 10.0

    with pytest.raises(ValueError):
        data["temperature"][0, 0] = 400.0


def test_monte_carlo_trajectory_mapping_is_immutable(
    monte_carlo_trajectory_data: MonteCarloTrajectoryData,
):
    with pytest.raises(TypeError):
        monte_carlo_trajectory_data.trajectories[
            "new"
        ] = np.zeros(  # type: ignore[index]
            (3, 4)
        )


def test_monte_carlo_trajectory_lookup_rejects_unknown_name(
    monte_carlo_trajectory_data: MonteCarloTrajectoryData,
):
    with pytest.raises(KeyError):
        monte_carlo_trajectory_data[
            "unknown"
        ]


def test_monte_carlo_trajectory_data_requires_numpy_time():
    with pytest.raises(
        TypeError,
        match="time must be a NumPy array",
    ):
        MonteCarloTrajectoryData(
            time=[0.0, 1.0],  # type: ignore[arg-type]
            sample_ids=(0,),
            trajectories={
                "x": np.array(
                    [[1.0, 2.0]]
                )
            },
        )


def test_monte_carlo_trajectory_data_requires_sample_id_tuple():
    with pytest.raises(
        TypeError,
        match="sample_ids must be a tuple",
    ):
        MonteCarloTrajectoryData(
            time=np.array(
                [0.0, 1.0]
            ),
            sample_ids=[0, 1],  # type: ignore[arg-type]
            trajectories={
                "x": np.array(
                    [
                        [1.0, 2.0],
                        [3.0, 4.0],
                    ]
                )
            },
        )


def test_monte_carlo_trajectory_data_requires_sample_ids():
    with pytest.raises(
        ValueError,
        match=(
            "sample_ids must contain "
            "at least one sample"
        ),
    ):
        MonteCarloTrajectoryData(
            time=np.array(
                [0.0, 1.0]
            ),
            sample_ids=(),
            trajectories={
                "x": np.empty(
                    (0, 2)
                )
            },
        )


@pytest.mark.parametrize(
    "sample_ids",
    [
        (0, True),
        (0, 1.5),
        (0, "1"),
    ],
)
def test_monte_carlo_trajectory_data_requires_integer_sample_ids(
    sample_ids: tuple[object, ...],
):
    with pytest.raises(
        TypeError,
        match="sample_ids must contain integers",
    ):
        MonteCarloTrajectoryData(
            time=np.array(
                [0.0, 1.0]
            ),
            sample_ids=sample_ids,  # type: ignore[arg-type]
            trajectories={
                "x": np.zeros(
                    (2, 2)
                )
            },
        )


def test_monte_carlo_trajectory_data_rejects_negative_sample_id():
    with pytest.raises(
        ValueError,
        match="sample_ids must be non-negative",
    ):
        MonteCarloTrajectoryData(
            time=np.array(
                [0.0, 1.0]
            ),
            sample_ids=(
                0,
                -1,
            ),
            trajectories={
                "x": np.zeros(
                    (2, 2)
                )
            },
        )


def test_monte_carlo_trajectory_data_requires_unique_sample_ids():
    with pytest.raises(
        ValueError,
        match="sample_ids must be unique",
    ):
        MonteCarloTrajectoryData(
            time=np.array(
                [0.0, 1.0]
            ),
            sample_ids=(
                1,
                1,
            ),
            trajectories={
                "x": np.zeros(
                    (2, 2)
                )
            },
        )


def test_monte_carlo_trajectory_data_requires_mapping():
    with pytest.raises(
        TypeError,
        match="trajectories must be a mapping",
    ):
        MonteCarloTrajectoryData(
            time=np.array(
                [0.0, 1.0]
            ),
            sample_ids=(0,),
            trajectories=[  # type: ignore[arg-type]
                np.array(
                    [[1.0, 2.0]]
                )
            ],
        )


def test_monte_carlo_trajectory_data_requires_trajectories():
    with pytest.raises(
        ValueError,
        match=(
            "trajectories must contain "
            "at least one trajectory"
        ),
    ):
        MonteCarloTrajectoryData(
            time=np.array(
                [0.0, 1.0]
            ),
            sample_ids=(0,),
            trajectories={},
        )


def test_monte_carlo_trajectory_data_requires_two_dimensional_matrix():
    with pytest.raises(
        ValueError,
        match=(
            "trajectory 'x' must be two-dimensional"
        ),
    ):
        MonteCarloTrajectoryData(
            time=np.array(
                [0.0, 1.0]
            ),
            sample_ids=(0,),
            trajectories={
                "x": np.array(
                    [1.0, 2.0]
                )
            },
        )


@pytest.mark.parametrize(
    "matrix",
    [
        np.zeros((2, 3)),
        np.zeros((3, 2)),
    ],
)
def test_monte_carlo_trajectory_data_rejects_shape_mismatch(
    matrix: np.ndarray,
):
    with pytest.raises(
        ValueError,
        match=(
            r"trajectory 'x' must have shape \(2, 2\)"
        ),
    ):
        MonteCarloTrajectoryData(
            time=np.array(
                [0.0, 1.0]
            ),
            sample_ids=(0, 1),
            trajectories={
                "x": matrix,
            },
        )


@pytest.mark.parametrize(
    "matrix",
    [
        np.array(
            [
                [1.0, np.nan],
                [2.0, 3.0],
            ]
        ),
        np.array(
            [
                [1.0, np.inf],
                [2.0, 3.0],
            ]
        ),
        np.array(
            [
                [1.0, -np.inf],
                [2.0, 3.0],
            ]
        ),
    ],
)
def test_monte_carlo_trajectory_data_rejects_nonfinite_values(
    matrix: np.ndarray,
):
    with pytest.raises(
        ValueError,
        match=(
            "trajectory 'x' must contain "
            "only finite values"
        ),
    ):
        MonteCarloTrajectoryData(
            time=np.array(
                [0.0, 1.0]
            ),
            sample_ids=(0, 1),
            trajectories={
                "x": matrix,
            },
        )