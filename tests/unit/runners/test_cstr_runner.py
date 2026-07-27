"""Unit tests for the deterministic CSTR simulation runner."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import numpy as np
import pytest

import opus.runners.cstr_runner as cstr_runner_module
from opus.analysis.cstr_performance import (
    CSTRPerformanceMetrics,
    SteadyStateTolerance,
)
from opus.core.configuration import (
    SimulationConfiguration,
    SolverConfiguration,
    TimeConfiguration,
)
from opus.core.parameters import (
    CoolingParameters,
    FeedParameters,
    KineticParameters,
    ReactorParameters,
    SimulationParameters,
)
from opus.core.results import SimulationResult
from opus.models.state import ReactorState
from opus.runners import (
    CSTRRunResult,
    CSTRSimulationRunner,
    SimulationRunner,
)


@pytest.fixture
def simulation_parameters() -> SimulationParameters:
    """Return a valid deterministic CSTR parameter set."""

    return SimulationParameters(
        reactor=ReactorParameters(
            volume=1.0,
            density=1000.0,
            heat_capacity=4184.0,
            UA=500.0,
        ),
        feed=FeedParameters(
            flow_rate=1.0e-3,
            concentration=1000.0,
            temperature=300.0,
        ),
        cooling=CoolingParameters(
            coolant_temperature=295.0,
        ),
        kinetics=KineticParameters(
            k0=2.0e3,
            activation_energy=50_000.0,
            heat_of_reaction=-50_000.0,
            gas_constant=8.314462618,
        ),
    )


@pytest.fixture
def simulation_configuration() -> SimulationConfiguration:
    """Return a valid numerical simulation configuration."""

    return SimulationConfiguration(
        time=TimeConfiguration(
            initial_time=0.0,
            final_time=20_000.0,
            number_of_evaluation_points=2001,
        ),
        solver=SolverConfiguration(
            method="BDF",
            relative_tolerance=1.0e-9,
            absolute_tolerance=1.0e-11,
            max_step=10.0,
        ),
        initial_state=ReactorState(
            concentration=500.0,
            temperature=310.0,
        ),
    )


@pytest.fixture
def steady_state_tolerance() -> SteadyStateTolerance:
    """Return steady-state tolerances for CSTR metrics."""

    return SteadyStateTolerance(
        concentration=1.0e-7,
        temperature=1.0e-7,
    )


@pytest.fixture
def runner(
    simulation_configuration: SimulationConfiguration,
    steady_state_tolerance: SteadyStateTolerance,
) -> CSTRSimulationRunner:
    """Return a configured deterministic CSTR runner."""

    return CSTRSimulationRunner(
        configuration=simulation_configuration,
        steady_state_tolerance=steady_state_tolerance,
    )


def test_cstr_runner_satisfies_simulation_runner_protocol(
    runner: CSTRSimulationRunner,
):
    assert isinstance(runner, SimulationRunner)


def test_cstr_runner_retains_configuration(
    runner: CSTRSimulationRunner,
    simulation_configuration: SimulationConfiguration,
    steady_state_tolerance: SteadyStateTolerance,
):
    assert runner.configuration is simulation_configuration
    assert runner.steady_state_tolerance is steady_state_tolerance


def test_cstr_runner_executes_deterministic_workflow(
    monkeypatch: pytest.MonkeyPatch,
    runner: CSTRSimulationRunner,
    simulation_parameters: SimulationParameters,
    simulation_configuration: SimulationConfiguration,
    steady_state_tolerance: SteadyStateTolerance,
):
    fake_model = object()

    fake_simulation_result = cast(
        SimulationResult,
        SimpleNamespace(
            success=True,
            message="Simulation completed successfully.",
        ),
    )

    fake_performance_metrics = cast(
        CSTRPerformanceMetrics,
        object(),
    )

    cstr_constructor = MagicMock(
        return_value=fake_model
    )

    solver_instance = MagicMock()
    solver_instance.solve.return_value = fake_simulation_result

    solver_constructor = MagicMock(
        return_value=solver_instance
    )

    performance_calculator = MagicMock(
        return_value=fake_performance_metrics
    )

    monkeypatch.setattr(
        cstr_runner_module,
        "CSTR",
        cstr_constructor,
    )
    monkeypatch.setattr(
        cstr_runner_module,
        "ODESolver",
        solver_constructor,
    )
    monkeypatch.setattr(
        cstr_runner_module,
        "calculate_cstr_performance",
        performance_calculator,
    )

    run_result = runner.run(simulation_parameters)

    assert isinstance(run_result, CSTRRunResult)
    assert (
        run_result.simulation_result
        is fake_simulation_result
    )
    assert (
        run_result.performance_metrics
        is fake_performance_metrics
    )

    cstr_constructor.assert_called_once_with(
        simulation_parameters
    )

    solver_constructor.assert_called_once_with(
        method=simulation_configuration.solver.method,
        relative_tolerance=(
            simulation_configuration.solver.relative_tolerance
        ),
        absolute_tolerance=(
            simulation_configuration.solver.absolute_tolerance
        ),
        max_step=(
            simulation_configuration.solver.resolved_max_step
        ),
    )

    solver_instance.solve.assert_called_once()

    solve_arguments = solver_instance.solve.call_args.kwargs

    assert solve_arguments["model"] is fake_model
    assert (
        solve_arguments["time_span"]
        == simulation_configuration.time_span
    )

    np.testing.assert_array_equal(
        solve_arguments["initial_state"],
        simulation_configuration.initial_state.to_vector(),
    )

    np.testing.assert_array_equal(
        solve_arguments["evaluation_times"],
        simulation_configuration.evaluation_times,
    )

    performance_calculator.assert_called_once_with(
        model=fake_model,
        result=fake_simulation_result,
        steady_state_tolerance=steady_state_tolerance,
    )


def test_cstr_runner_raises_when_solver_fails(
    monkeypatch: pytest.MonkeyPatch,
    runner: CSTRSimulationRunner,
    simulation_parameters: SimulationParameters,
):
    fake_model = object()

    failed_result = cast(
        SimulationResult,
        SimpleNamespace(
            success=False,
            message="Required step size is too small.",
        ),
    )

    cstr_constructor = MagicMock(
        return_value=fake_model
    )

    solver_instance = MagicMock()
    solver_instance.solve.return_value = failed_result

    solver_constructor = MagicMock(
        return_value=solver_instance
    )

    performance_calculator = MagicMock()

    monkeypatch.setattr(
        cstr_runner_module,
        "CSTR",
        cstr_constructor,
    )
    monkeypatch.setattr(
        cstr_runner_module,
        "ODESolver",
        solver_constructor,
    )
    monkeypatch.setattr(
        cstr_runner_module,
        "calculate_cstr_performance",
        performance_calculator,
    )

    with pytest.raises(
        RuntimeError,
        match=(
            "CSTR simulation failed: "
            "Required step size is too small"
        ),
    ):
        runner.run(simulation_parameters)

    performance_calculator.assert_not_called()