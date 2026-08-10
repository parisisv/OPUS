"""Statistical envelopes for Monte Carlo trajectory data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .monte_carlo_trajectories import (
    MonteCarloTrajectoryData,
)


@dataclass(frozen=True, slots=True)
class TrajectoryEnvelope:
    """Pointwise statistical envelope for one dynamic output.

    Parameters
    ----------
    metric:
        Name of the trajectory variable represented by this envelope.
    time:
        Common simulation time grid.
    number_of_trajectories:
        Number of successful Monte Carlo trajectories used to calculate
        the statistics.
    mean:
        Pointwise arithmetic mean.
    standard_deviation:
        Pointwise sample standard deviation.
    p05:
        Pointwise 5th percentile.
    p25:
        Pointwise 25th percentile.
    median:
        Pointwise median (50th percentile).
    p75:
        Pointwise 75th percentile.
    p95:
        Pointwise 95th percentile.

    Notes
    -----
    All arrays are defensively copied and made read-only.
    """

    metric: str
    time: np.ndarray
    number_of_trajectories: int
    mean: np.ndarray
    standard_deviation: np.ndarray
    p05: np.ndarray
    p25: np.ndarray
    median: np.ndarray
    p75: np.ndarray
    p95: np.ndarray

    def __post_init__(self) -> None:
        """Validate and freeze trajectory-envelope data."""

        if not isinstance(self.metric, str):
            raise TypeError(
                "metric must be a string"
            )

        if not self.metric.strip():
            raise ValueError(
                "metric must not be empty"
            )

        if isinstance(
            self.number_of_trajectories,
            bool,
        ):
            raise TypeError(
                "number_of_trajectories must be an integer"
            )

        if not isinstance(
            self.number_of_trajectories,
            int,
        ):
            raise TypeError(
                "number_of_trajectories must be an integer"
            )

        if self.number_of_trajectories < 1:
            raise ValueError(
                "number_of_trajectories must be positive"
            )

        time = _validated_time_vector(
            self.time
        )

        statistic_names = (
            "mean",
            "standard_deviation",
            "p05",
            "p25",
            "median",
            "p75",
            "p95",
        )

        statistics: dict[
            str,
            np.ndarray,
        ] = {}

        for statistic_name in statistic_names:
            statistics[
                statistic_name
            ] = _validated_statistic_vector(
                values=getattr(
                    self,
                    statistic_name,
                ),
                name=statistic_name,
                expected_length=time.size,
            )

        if np.any(
            statistics[
                "standard_deviation"
            ] < 0.0
        ):
            raise ValueError(
                "standard_deviation must be non-negative"
            )

        _validate_quantile_order(
            p05=statistics["p05"],
            p25=statistics["p25"],
            median=statistics["median"],
            p75=statistics["p75"],
            p95=statistics["p95"],
        )

        object.__setattr__(
            self,
            "time",
            time,
        )

        for statistic_name, values in (
            statistics.items()
        ):
            object.__setattr__(
                self,
                statistic_name,
                values,
            )

    @property
    def number_of_time_points(self) -> int:
        """Return the number of points in the envelope."""

        return int(self.time.size)

    def to_dataframe(self) -> pd.DataFrame:
        """Return the trajectory envelope as a DataFrame."""

        return pd.DataFrame(
            {
                "time": self.time,
                "mean": self.mean,
                "standard_deviation":
                    self.standard_deviation,
                "p05": self.p05,
                "p25": self.p25,
                "median": self.median,
                "p75": self.p75,
                "p95": self.p95,
            }
        )


def _validated_time_vector(
    values: np.ndarray,
) -> np.ndarray:
    """Validate and freeze an envelope time vector."""

    if not isinstance(values, np.ndarray):
        raise TypeError(
            "time must be a NumPy array"
        )

    time = np.asarray(
        values,
        dtype=float,
    ).copy()

    if time.ndim != 1:
        raise ValueError(
            "time must be one-dimensional"
        )

    if time.size == 0:
        raise ValueError(
            "time must contain at least one point"
        )

    if not np.isfinite(time).all():
        raise ValueError(
            "time must contain only finite values"
        )

    if time.size > 1 and np.any(
        np.diff(time) <= 0.0
    ):
        raise ValueError(
            "time must be strictly increasing"
        )

    time.setflags(
        write=False
    )

    return time


def _validated_statistic_vector(
    *,
    values: np.ndarray,
    name: str,
    expected_length: int,
) -> np.ndarray:
    """Validate and freeze one trajectory statistic."""

    if not isinstance(values, np.ndarray):
        raise TypeError(
            f"{name} must be a NumPy array"
        )

    statistic = np.asarray(
        values,
        dtype=float,
    ).copy()

    if statistic.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional"
        )

    if statistic.size != expected_length:
        raise ValueError(
            f"{name} length must match "
            "the time-grid length"
        )

    if not np.isfinite(
        statistic
    ).all():
        raise ValueError(
            f"{name} must contain only finite values"
        )

    statistic.setflags(
        write=False
    )

    return statistic


def _validate_quantile_order(
    *,
    p05: np.ndarray,
    p25: np.ndarray,
    median: np.ndarray,
    p75: np.ndarray,
    p95: np.ndarray,
) -> None:
    """Ensure pointwise quantiles are monotonically ordered."""

    invalid = (
        (p05 > p25)
        | (p25 > median)
        | (median > p75)
        | (p75 > p95)
    )

    if np.any(invalid):
        raise ValueError(
            "trajectory quantiles must satisfy "
            "p05 <= p25 <= median <= p75 <= p95 "
            "at every time point"
        )


def calculate_trajectory_envelope(
    data: MonteCarloTrajectoryData,
    metric: str,
) -> TrajectoryEnvelope:
    """Calculate pointwise statistics across Monte Carlo trajectories.

    Statistics are calculated independently at every point on the
    common simulation time grid.

    Parameters
    ----------
    data:
        Aligned Monte Carlo trajectory data.
    metric:
        Name of the trajectory variable to analyze.

    Returns
    -------
    TrajectoryEnvelope
        Pointwise mean, sample standard deviation, and selected
        empirical quantiles.

    Raises
    ------
    ValueError
        If the requested trajectory is unavailable or fewer than two
        trajectories are available.

    Notes
    -----
    The standard deviation uses ``ddof=1``, consistent with the scalar
    Monte Carlo descriptive-statistics layer.

    Quantiles use NumPy's default linear interpolation method.
    """

    if not isinstance(
        data,
        MonteCarloTrajectoryData,
    ):
        raise TypeError(
            "data must be a MonteCarloTrajectoryData instance"
        )

    if not isinstance(
        metric,
        str,
    ):
        raise TypeError(
            "metric must be a string"
        )

    if not metric.strip():
        raise ValueError(
            "metric must not be empty"
        )

    if metric not in data.trajectory_names:
        raise ValueError(
            f"'{metric}' is not an available trajectory"
        )

    if data.number_of_samples < 2:
        raise ValueError(
            "at least two trajectories are required "
            "to calculate a trajectory envelope"
        )

    matrix = data[
        metric
    ]

    mean = np.mean(
        matrix,
        axis=0,
    )

    standard_deviation = np.std(
        matrix,
        axis=0,
        ddof=1,
    )

    quantiles = np.quantile(
        matrix,
        q=[
            0.05,
            0.25,
            0.50,
            0.75,
            0.95,
        ],
        axis=0,
    )

    return TrajectoryEnvelope(
        metric=metric,
        time=data.time,
        number_of_trajectories=(
            data.number_of_samples
        ),
        mean=mean,
        standard_deviation=standard_deviation,
        p05=quantiles[0],
        p25=quantiles[1],
        median=quantiles[2],
        p75=quantiles[3],
        p95=quantiles[4],
    )