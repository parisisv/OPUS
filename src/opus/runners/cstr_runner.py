"""Deterministic runner for the OPUS CSTR model."""

from __future__ import annotations

from dataclasses import dataclass

from opus.analysis.cstr_performance import (
    CSTRPerformanceMetrics,
    SteadyStateTolerance,
    calculate_cstr_performance,
)
from opus.core.configuration import SimulationConfiguration
from opus.core.parameters import SimulationParameters
from opus.core.results import SimulationResult
from opus.models.cstr import CSTR
from opus.solvers.ode_solver import ODESolver


@dataclass(frozen=True, slots=True)
class CSTRRunResult:
    """Combined output from one deterministic CSTR simulation.

    Attributes
    ----------
    simulation_result:
        Raw time-dependent result returned by the ODE solver.
    performance_metrics:
        Engineering metrics calculated from the simulated trajectories.
    """

    simulation_result: SimulationResult
    performance_metrics: CSTRPerformanceMetrics


@dataclass(frozen=True, slots=True)
class CSTRSimulationRunner:
    """Execute one deterministic OPUS CSTR simulation.

    The physical ``SimulationParameters`` are supplied separately to
    each call to :meth:`run`. The numerical configuration and
    steady-state tolerances remain fixed for the lifetime of the runner.

    This separation allows one runner instance to execute many sampled
    physical parameter sets under the same numerical conditions.
    """

    configuration: SimulationConfiguration
    steady_state_tolerance: SteadyStateTolerance

    def run(
        self,
        parameters: SimulationParameters,
    ) -> CSTRRunResult:
        """Run one deterministic CSTR simulation.

        Parameters
        ----------
        parameters:
            Validated physical parameters for the CSTR model.

        Returns
        -------
        CSTRRunResult
            Raw solver output and calculated engineering metrics.

        Raises
        ------
        RuntimeError
            If the ODE solver reports an unsuccessful simulation.
        """

        model = CSTR(parameters)

        solver = ODESolver(
            method=self.configuration.solver.method,
            relative_tolerance=(
                self.configuration.solver.relative_tolerance
            ),
            absolute_tolerance=(
                self.configuration.solver.absolute_tolerance
            ),
            max_step=self.configuration.solver.resolved_max_step,
        )

        simulation_result = solver.solve(
            model=model,
            initial_state=(
                self.configuration.initial_state.to_vector()
            ),
            time_span=self.configuration.time_span,
            evaluation_times=self.configuration.evaluation_times,
        )

        if not simulation_result.success:
            raise RuntimeError(
                "CSTR simulation failed: "
                f"{simulation_result.message}"
            )

        performance_metrics = calculate_cstr_performance(
            model=model,
            result=simulation_result,
            steady_state_tolerance=self.steady_state_tolerance,
        )

        return CSTRRunResult(
            simulation_result=simulation_result,
            performance_metrics=performance_metrics,
        )