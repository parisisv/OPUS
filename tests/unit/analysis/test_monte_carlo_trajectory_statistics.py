"""Tests for Monte Carlo trajectory statistical envelopes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from opus.analysis import (
    MonteCarloTrajectoryData,
    TrajectoryEnvelope,
    calculate_trajectory_envelope,
)


@pytest.fixture
def trajectory_data() -> MonteCarloTrajectoryData:
    """Return four aligned Monte Carlo trajectories."""

    return MonteCarloTrajectoryData(
        time=np.array(
            [0.0, 1.0, 2.0]
        ),
        sample_ids=(
            0,
            1,
            3,
            4,
        ),
        trajectories={
            "temperature": np.array(
                [
                    [300.0, 310.0, 320.0],
                    [302.0, 312.0, 322.0],
                    [304.0, 314.0, 324.0],
                    [306.0, 316.0, 326.0],
                ]
            ),
            "concentration": np.array(
                [
                    [10.0, 8.0, 6.0],
                    [11.0, 9.0, 7.0],
                    [12.0, 10.0, 8.0],
                    [13.0, 11.0, 9.0],
                ]
            ),
        },
    )


@pytest.fixture
def valid_envelope() -> TrajectoryEnvelope:
    """Return a valid manually constructed envelope."""

    return TrajectoryEnvelope(
        metric="temperature",
        time=np.array(
            [0.0, 1.0, 2.0]
        ),
        number_of_trajectories=4,
        mean=np.array(
            [303.0, 313.0, 323.0]
        ),
        standard_deviation=np.array(
            [1.0, 1.0, 1.0]
        ),
        p05=np.array(
            [300.3, 310.3, 320.3]
        ),
        p25=np.array(
            [301.5, 311.5, 321.5]
        ),
        median=np.array(
            [303.0, 313.0, 323.0]
        ),
        p75=np.array(
            [304.5, 314.5, 324.5]
        ),
        p95=np.array(
            [305.7, 315.7, 325.7]
        ),
    )


def test_calculate_trajectory_envelope_returns_result(
    trajectory_data: MonteCarloTrajectoryData,
):
    envelope = calculate_trajectory_envelope(
        data=trajectory_data,
        metric="temperature",
    )

    assert isinstance(
        envelope,
        TrajectoryEnvelope,
    )

    assert envelope.metric == "temperature"
    assert envelope.number_of_trajectories == 4
    assert envelope.number_of_time_points == 3


def test_trajectory_envelope_mean_is_correct(
    trajectory_data: MonteCarloTrajectoryData,
):
    envelope = calculate_trajectory_envelope(
        data=trajectory_data,
        metric="temperature",
    )

    np.testing.assert_allclose(
        envelope.mean,
        np.array(
            [303.0, 313.0, 323.0]
        ),
    )


def test_trajectory_envelope_standard_deviation_is_correct(
    trajectory_data: MonteCarloTrajectoryData,
):
    envelope = calculate_trajectory_envelope(
        data=trajectory_data,
        metric="temperature",
    )

    expected = np.std(
        trajectory_data["temperature"],
        axis=0,
        ddof=1,
    )

    np.testing.assert_allclose(
        envelope.standard_deviation,
        expected,
    )


def test_trajectory_envelope_quantiles_are_correct(
    trajectory_data: MonteCarloTrajectoryData,
):
    envelope = calculate_trajectory_envelope(
        data=trajectory_data,
        metric="temperature",
    )

    expected = np.quantile(
        trajectory_data["temperature"],
        [
            0.05,
            0.25,
            0.50,
            0.75,
            0.95,
        ],
        axis=0,
    )

    np.testing.assert_allclose(
        envelope.p05,
        expected[0],
    )
    np.testing.assert_allclose(
        envelope.p25,
        expected[1],
    )
    np.testing.assert_allclose(
        envelope.median,
        expected[2],
    )
    np.testing.assert_allclose(
        envelope.p75,
        expected[3],
    )
    np.testing.assert_allclose(
        envelope.p95,
        expected[4],
    )


def test_trajectory_envelope_preserves_time_grid(
    trajectory_data: MonteCarloTrajectoryData,
):
    envelope = calculate_trajectory_envelope(
        data=trajectory_data,
        metric="temperature",
    )

    np.testing.assert_array_equal(
        envelope.time,
        trajectory_data.time,
    )


def test_trajectory_envelope_arrays_are_read_only(
    trajectory_data: MonteCarloTrajectoryData,
):
    envelope = calculate_trajectory_envelope(
        data=trajectory_data,
        metric="temperature",
    )

    arrays = (
        envelope.time,
        envelope.mean,
        envelope.standard_deviation,
        envelope.p05,
        envelope.p25,
        envelope.median,
        envelope.p75,
        envelope.p95,
    )

    assert all(
        not array.flags.writeable
        for array in arrays
    )

    with pytest.raises(ValueError):
        envelope.mean[0] = 999.0


def test_trajectory_envelope_copies_input_arrays():
    time = np.array(
        [0.0, 1.0]
    )
    mean = np.array(
        [10.0, 20.0]
    )

    envelope = TrajectoryEnvelope(
        metric="x",
        time=time,
        number_of_trajectories=2,
        mean=mean,
        standard_deviation=np.array(
            [1.0, 1.0]
        ),
        p05=np.array(
            [8.0, 18.0]
        ),
        p25=np.array(
            [9.0, 19.0]
        ),
        median=np.array(
            [10.0, 20.0]
        ),
        p75=np.array(
            [11.0, 21.0]
        ),
        p95=np.array(
            [12.0, 22.0]
        ),
    )

    time[0] = 999.0
    mean[0] = 999.0

    assert envelope.time[0] == pytest.approx(
        0.0
    )
    assert envelope.mean[0] == pytest.approx(
        10.0
    )


def test_trajectory_envelope_to_dataframe(
    trajectory_data: MonteCarloTrajectoryData,
):
    envelope = calculate_trajectory_envelope(
        data=trajectory_data,
        metric="temperature",
    )

    dataframe = envelope.to_dataframe()

    assert isinstance(
        dataframe,
        pd.DataFrame,
    )

    assert tuple(
        dataframe.columns
    ) == (
        "time",
        "mean",
        "standard_deviation",
        "p05",
        "p25",
        "median",
        "p75",
        "p95",
    )

    assert len(dataframe) == 3

    np.testing.assert_array_equal(
        dataframe["time"].to_numpy(),
        envelope.time,
    )


def test_to_dataframe_returns_independent_object(
    valid_envelope: TrajectoryEnvelope,
):
    first = valid_envelope.to_dataframe()
    second = valid_envelope.to_dataframe()

    assert first is not second

    first.loc[
        0,
        "mean",
    ] = 999.0

    assert second.loc[
        0,
        "mean",
    ] == pytest.approx(303.0)


def test_calculate_envelope_rejects_unknown_metric(
    trajectory_data: MonteCarloTrajectoryData,
):
    with pytest.raises(
        ValueError,
        match="is not an available trajectory",
    ):
        calculate_trajectory_envelope(
            data=trajectory_data,
            metric="pressure",
        )


def test_calculate_envelope_requires_metric_string(
    trajectory_data: MonteCarloTrajectoryData,
):
    with pytest.raises(
        TypeError,
        match="metric must be a string",
    ):
        calculate_trajectory_envelope(
            data=trajectory_data,
            metric=1,  # type: ignore[arg-type]
        )


def test_calculate_envelope_rejects_empty_metric(
    trajectory_data: MonteCarloTrajectoryData,
):
    with pytest.raises(
        ValueError,
        match="metric must not be empty",
    ):
        calculate_trajectory_envelope(
            data=trajectory_data,
            metric="   ",
        )


def test_calculate_envelope_requires_two_trajectories():
    data = MonteCarloTrajectoryData(
        time=np.array(
            [0.0, 1.0]
        ),
        sample_ids=(0,),
        trajectories={
            "temperature": np.array(
                [
                    [300.0, 310.0]
                ]
            )
        },
    )

    with pytest.raises(
        ValueError,
        match="at least two trajectories",
    ):
        calculate_trajectory_envelope(
            data=data,
            metric="temperature",
        )


def test_envelope_requires_nonempty_metric():
    with pytest.raises(
        ValueError,
        match="metric must not be empty",
    ):
        TrajectoryEnvelope(
            metric=" ",
            time=np.array(
                [0.0, 1.0]
            ),
            number_of_trajectories=2,
            mean=np.array(
                [1.0, 2.0]
            ),
            standard_deviation=np.array(
                [1.0, 1.0]
            ),
            p05=np.array(
                [0.0, 1.0]
            ),
            p25=np.array(
                [0.5, 1.5]
            ),
            median=np.array(
                [1.0, 2.0]
            ),
            p75=np.array(
                [1.5, 2.5]
            ),
            p95=np.array(
                [2.0, 3.0]
            ),
        )


def test_envelope_requires_positive_trajectory_count():
    with pytest.raises(
        ValueError,
        match=(
            "number_of_trajectories "
            "must be positive"
        ),
    ):
        TrajectoryEnvelope(
            metric="x",
            time=np.array(
                [0.0]
            ),
            number_of_trajectories=0,
            mean=np.array(
                [1.0]
            ),
            standard_deviation=np.array(
                [0.0]
            ),
            p05=np.array(
                [1.0]
            ),
            p25=np.array(
                [1.0]
            ),
            median=np.array(
                [1.0]
            ),
            p75=np.array(
                [1.0]
            ),
            p95=np.array(
                [1.0]
            ),
        )


def test_envelope_rejects_statistic_length_mismatch():
    with pytest.raises(
        ValueError,
        match=(
            "mean length must match "
            "the time-grid length"
        ),
    ):
        TrajectoryEnvelope(
            metric="x",
            time=np.array(
                [0.0, 1.0]
            ),
            number_of_trajectories=2,
            mean=np.array(
                [1.0]
            ),
            standard_deviation=np.array(
                [1.0, 1.0]
            ),
            p05=np.array(
                [0.0, 1.0]
            ),
            p25=np.array(
                [0.5, 1.5]
            ),
            median=np.array(
                [1.0, 2.0]
            ),
            p75=np.array(
                [1.5, 2.5]
            ),
            p95=np.array(
                [2.0, 3.0]
            ),
        )


def test_envelope_rejects_negative_standard_deviation(
    valid_envelope: TrajectoryEnvelope,
):
    with pytest.raises(
        ValueError,
        match=(
            "standard_deviation "
            "must be non-negative"
        ),
    ):
        TrajectoryEnvelope(
            metric="temperature",
            time=valid_envelope.time,
            number_of_trajectories=4,
            mean=valid_envelope.mean,
            standard_deviation=np.array(
                [1.0, -1.0, 1.0]
            ),
            p05=valid_envelope.p05,
            p25=valid_envelope.p25,
            median=valid_envelope.median,
            p75=valid_envelope.p75,
            p95=valid_envelope.p95,
        )


def test_envelope_rejects_invalid_quantile_order(
    valid_envelope: TrajectoryEnvelope,
):
    with pytest.raises(
        ValueError,
        match=(
            "trajectory quantiles must satisfy"
        ),
    ):
        TrajectoryEnvelope(
            metric="temperature",
            time=valid_envelope.time,
            number_of_trajectories=4,
            mean=valid_envelope.mean,
            standard_deviation=(
                valid_envelope.standard_deviation
            ),
            p05=np.array(
                [400.0, 310.3, 320.3]
            ),
            p25=valid_envelope.p25,
            median=valid_envelope.median,
            p75=valid_envelope.p75,
            p95=valid_envelope.p95,
        )


@pytest.mark.parametrize(
    "invalid_values",
    [
        np.array(
            [1.0, np.nan, 3.0]
        ),
        np.array(
            [1.0, np.inf, 3.0]
        ),
        np.array(
            [1.0, -np.inf, 3.0]
        ),
    ],
)
def test_envelope_rejects_nonfinite_statistics(
    valid_envelope: TrajectoryEnvelope,
    invalid_values: np.ndarray,
):
    with pytest.raises(
        ValueError,
        match="mean must contain only finite values",
    ):
        TrajectoryEnvelope(
            metric="temperature",
            time=valid_envelope.time,
            number_of_trajectories=4,
            mean=invalid_values,
            standard_deviation=(
                valid_envelope.standard_deviation
            ),
            p05=valid_envelope.p05,
            p25=valid_envelope.p25,
            median=valid_envelope.median,
            p75=valid_envelope.p75,
            p95=valid_envelope.p95,
        )