"""Dynamic trajectory extraction for the OPUS CSTR model."""

from __future__ import annotations

from dataclasses import dataclass

from opus.models.state import CSTRStateIndex
from opus.runners import CSTRRunResult

from .monte_carlo_trajectories import TrajectoryData


@dataclass(frozen=True, slots=True)
class CSTRTrajectoryExtractor:
    """Extract dynamic state trajectories from one CSTR run.

    The extractor acts only as an adapter between ``CSTRRunResult`` and
    the generic Monte Carlo trajectory-analysis layer.

    It currently exposes the two dynamic CSTR state variables:

    - ``concentration``
    - ``temperature``

    Derived quantities such as reaction rate, heat-generation rate, and
    cooling duty are intentionally excluded. Those can be introduced
    later without changing the generic trajectory infrastructure.
    """

    def extract(
        self,
        output: CSTRRunResult,
    ) -> TrajectoryData:
        """Extract concentration and temperature trajectories."""

        simulation_result = output.simulation_result

        concentration = simulation_result.state_trajectory(
            CSTRStateIndex.CONCENTRATION
        )
        temperature = simulation_result.state_trajectory(
            CSTRStateIndex.TEMPERATURE
        )

        return TrajectoryData(
            time=simulation_result.time,
            trajectories={
                "concentration": concentration,
                "temperature": temperature,
            },
        )