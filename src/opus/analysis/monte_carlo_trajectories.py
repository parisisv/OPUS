"""Generic trajectory data structures for Monte Carlo analysis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, TypeVar, runtime_checkable

import numpy as np

from opus.monte_carlo import MonteCarloResult

OutputT_contra = TypeVar(
    "OutputT_contra",
    contravariant=True,
)


OutputT = TypeVar("OutputT")


@dataclass(frozen=True, slots=True)
class TrajectoryData:
    """Aligned dynamic trajectories extracted from one simulation run.

    Parameters
    ----------
    time:
        One-dimensional, finite, strictly increasing time grid.
    trajectories:
        Mapping from trajectory names to one-dimensional numerical
        arrays aligned with ``time``.

    Notes
    -----
    The input arrays are copied during construction and made read-only.
    The trajectory mapping is also exposed as an immutable mapping.
    """

    time: np.ndarray
    trajectories: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        """Validate and freeze trajectory data."""

        if not isinstance(self.time, np.ndarray):
            raise TypeError(
                "time must be a NumPy array"
            )

        time = np.asarray(
            self.time,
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

        if not isinstance(
            self.trajectories,
            Mapping,
        ):
            raise TypeError(
                "trajectories must be a mapping"
            )

        if not self.trajectories:
            raise ValueError(
                "trajectories must contain at least one trajectory"
            )

        normalized_trajectories: dict[
            str,
            np.ndarray,
        ] = {}

        for name, values in self.trajectories.items():
            if not isinstance(name, str):
                raise TypeError(
                    "trajectory names must be strings"
                )

            if not name.strip():
                raise ValueError(
                    "trajectory names must not be empty"
                )

            if not isinstance(values, np.ndarray):
                raise TypeError(
                    f"trajectory '{name}' must be a NumPy array"
                )

            trajectory = np.asarray(
                values,
                dtype=float,
            ).copy()

            if trajectory.ndim != 1:
                raise ValueError(
                    f"trajectory '{name}' must be one-dimensional"
                )

            if trajectory.size != time.size:
                raise ValueError(
                    f"trajectory '{name}' length must match "
                    "the time-grid length"
                )

            if not np.isfinite(
                trajectory
            ).all():
                raise ValueError(
                    f"trajectory '{name}' must contain "
                    "only finite values"
                )

            trajectory.setflags(
                write=False
            )

            normalized_trajectories[
                name
            ] = trajectory

        time.setflags(
            write=False
        )

        object.__setattr__(
            self,
            "time",
            time,
        )
        object.__setattr__(
            self,
            "trajectories",
            MappingProxyType(
                normalized_trajectories
            ),
        )

    @property
    def number_of_time_points(self) -> int:
        """Return the number of points in the common time grid."""

        return int(self.time.size)

    @property
    def number_of_trajectories(self) -> int:
        """Return the number of stored trajectories."""

        return len(self.trajectories)

    @property
    def trajectory_names(self) -> tuple[str, ...]:
        """Return trajectory names in stored order."""

        return tuple(
            self.trajectories.keys()
        )

    def __getitem__(
        self,
        name: str,
    ) -> np.ndarray:
        """Return one trajectory by name."""

        return self.trajectories[name]


@dataclass(frozen=True, slots=True)
class MonteCarloTrajectoryData:
    """Aligned dynamic trajectories from multiple Monte Carlo runs.

    Parameters
    ----------
    time:
        Common one-dimensional time grid shared by all trajectories.
    sample_ids:
        Original Monte Carlo sample indices corresponding to matrix rows.
    trajectories:
        Mapping from trajectory names to two-dimensional arrays with
        shape ``(number_of_samples, number_of_time_points)``.

    Notes
    -----
    Every stored array is defensively copied and made read-only. The
    trajectory mapping is also immutable.

    ``sample_ids`` refer to the original Monte Carlo campaign rather
    than being renumbered after failed simulations.
    """

    time: np.ndarray
    sample_ids: tuple[int, ...]
    trajectories: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        """Validate and freeze campaign trajectory data."""

        if not isinstance(self.time, np.ndarray):
            raise TypeError(
                "time must be a NumPy array"
            )

        time = np.asarray(
            self.time,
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

        if not isinstance(
            self.sample_ids,
            tuple,
        ):
            raise TypeError(
                "sample_ids must be a tuple"
            )

        if not self.sample_ids:
            raise ValueError(
                "sample_ids must contain at least one sample"
            )

        for sample_id in self.sample_ids:
            if isinstance(sample_id, bool):
                raise TypeError(
                    "sample_ids must contain integers"
                )

            if not isinstance(sample_id, int):
                raise TypeError(
                    "sample_ids must contain integers"
                )

            if sample_id < 0:
                raise ValueError(
                    "sample_ids must be non-negative"
                )

        if len(self.sample_ids) != len(
            set(self.sample_ids)
        ):
            raise ValueError(
                "sample_ids must be unique"
            )

        if not isinstance(
            self.trajectories,
            Mapping,
        ):
            raise TypeError(
                "trajectories must be a mapping"
            )

        if not self.trajectories:
            raise ValueError(
                "trajectories must contain at least one trajectory"
            )

        number_of_samples = len(
            self.sample_ids
        )
        number_of_time_points = int(
            time.size
        )

        normalized_trajectories: dict[
            str,
            np.ndarray,
        ] = {}

        for name, values in self.trajectories.items():
            if not isinstance(name, str):
                raise TypeError(
                    "trajectory names must be strings"
                )

            if not name.strip():
                raise ValueError(
                    "trajectory names must not be empty"
                )

            if not isinstance(
                values,
                np.ndarray,
            ):
                raise TypeError(
                    f"trajectory '{name}' must be a NumPy array"
                )

            trajectory = np.asarray(
                values,
                dtype=float,
            ).copy()

            if trajectory.ndim != 2:
                raise ValueError(
                    f"trajectory '{name}' must be two-dimensional"
                )

            expected_shape = (
                number_of_samples,
                number_of_time_points,
            )

            if trajectory.shape != expected_shape:
                raise ValueError(
                    f"trajectory '{name}' must have shape "
                    f"{expected_shape}"
                )

            if not np.isfinite(
                trajectory
            ).all():
                raise ValueError(
                    f"trajectory '{name}' must contain "
                    "only finite values"
                )

            trajectory.setflags(
                write=False
            )

            normalized_trajectories[
                name
            ] = trajectory

        time.setflags(
            write=False
        )

        object.__setattr__(
            self,
            "time",
            time,
        )
        object.__setattr__(
            self,
            "trajectories",
            MappingProxyType(
                normalized_trajectories
            ),
        )

    @property
    def number_of_samples(self) -> int:
        """Return the number of successful Monte Carlo trajectories."""

        return len(self.sample_ids)

    @property
    def number_of_time_points(self) -> int:
        """Return the number of points in the common time grid."""

        return int(self.time.size)

    @property
    def number_of_trajectories(self) -> int:
        """Return the number of stored trajectory variables."""

        return len(self.trajectories)

    @property
    def trajectory_names(self) -> tuple[str, ...]:
        """Return trajectory names in stored order."""

        return tuple(
            self.trajectories.keys()
        )

    def __getitem__(
        self,
        name: str,
    ) -> np.ndarray:
        """Return one trajectory matrix by name."""

        return self.trajectories[name]


@runtime_checkable
class TrajectoryExtractor(
    Protocol[OutputT_contra]
):
    """Protocol for extracting dynamic trajectories from runner output.

    Concrete extractors do not need to inherit from this protocol.
    Structural compatibility is sufficient.
    """

    def extract(
        self,
        output: OutputT_contra,
    ) -> TrajectoryData:
        """Extract aligned dynamic trajectories from one run."""
        ...
        
def build_monte_carlo_trajectory_data(
    result: MonteCarloResult[OutputT],
    extractor: TrajectoryExtractor[OutputT],
) -> MonteCarloTrajectoryData:
    """Build aligned trajectory matrices from successful Monte Carlo runs.

    Successful runs are processed in ascending original Monte Carlo
    ``sample_index`` order. Failed runs are excluded.

    Every successful run must expose the same trajectory names and the
    same time grid. Automatic interpolation is intentionally not
    performed.

    Parameters
    ----------
    result:
        Completed Monte Carlo campaign.
    extractor:
        Model-specific adapter that extracts dynamic trajectories from
        one successful runner output.

    Returns
    -------
    MonteCarloTrajectoryData
        Campaign-level trajectory matrices aligned by time and original
        Monte Carlo sample index.

    Raises
    ------
    ValueError
        If no successful runs exist, trajectory schemas differ, or time
        grids differ between successful simulations.
    TypeError
        If the extractor is invalid or does not return ``TrajectoryData``.
    """

    if not isinstance(
        extractor,
        TrajectoryExtractor,
    ):
        raise TypeError(
            "extractor must satisfy the TrajectoryExtractor protocol"
        )

    if result.number_of_successes == 0:
        raise ValueError(
            "at least one successful run is required "
            "to build Monte Carlo trajectory data"
        )

    successful_runs = tuple(
        sorted(
            result.successful_runs,
            key=lambda run: run.sample_index,
        )
    )

    reference_time: np.ndarray | None = None
    trajectory_names: tuple[str, ...] | None = None

    sample_ids: list[int] = []

    trajectory_rows: dict[
        str,
        list[np.ndarray],
    ] = {}

    for successful_run in successful_runs:
        sample_index = successful_run.sample_index

        extracted = extractor.extract(
            successful_run.output
        )

        if not isinstance(
            extracted,
            TrajectoryData,
        ):
            raise TypeError(
                "extractor must return a TrajectoryData instance; "
                f"sample {sample_index} returned "
                f"{type(extracted).__name__}"
            )

        current_names = (
            extracted.trajectory_names
        )

        if reference_time is None:
            reference_time = extracted.time
            trajectory_names = current_names

            trajectory_rows = {
                name: []
                for name in trajectory_names
            }

        else:
            if trajectory_names is None:
                raise RuntimeError(
                    "trajectory schema was not initialized"
                )

            _validate_trajectory_schema(
                expected_names=trajectory_names,
                actual_names=current_names,
                sample_index=sample_index,
            )

            if not np.array_equal(
                extracted.time,
                reference_time,
            ):
                raise ValueError(
                    "time grid for sample "
                    f"{sample_index} does not match "
                    "the reference time grid"
                )

        if trajectory_names is None:
            raise RuntimeError(
                "trajectory schema was not initialized"
            )

        sample_ids.append(
            sample_index
        )

        for name in trajectory_names:
            trajectory_rows[name].append(
                extracted[name]
            )

    if reference_time is None:
        raise RuntimeError(
            "reference time grid was not initialized"
        )

    if trajectory_names is None:
        raise RuntimeError(
            "trajectory schema was not initialized"
        )

    stacked_trajectories = {
        name: np.stack(
            trajectory_rows[name],
            axis=0,
        )
        for name in trajectory_names
    }

    return MonteCarloTrajectoryData(
        time=reference_time,
        sample_ids=tuple(sample_ids),
        trajectories=stacked_trajectories,
    )


def _validate_trajectory_schema(
    *,
    expected_names: tuple[str, ...],
    actual_names: tuple[str, ...],
    sample_index: int,
) -> None:
    """Ensure one run exposes the expected trajectory variables."""

    expected = set(
        expected_names
    )
    actual = set(
        actual_names
    )

    if expected == actual:
        return

    missing = sorted(
        expected - actual
    )
    unexpected = sorted(
        actual - expected
    )

    details: list[str] = []

    if missing:
        details.append(
            "missing: "
            + ", ".join(missing)
        )

    if unexpected:
        details.append(
            "unexpected: "
            + ", ".join(unexpected)
        )

    raise ValueError(
        "trajectory schema for sample "
        f"{sample_index} does not match the reference schema "
        f"({'; '.join(details)})"
    )