"""Integration test for the complete Monte Carlo CSTR workflow."""

from __future__ import annotations

import numpy as np
import pytest

from opus.analysis import (
    CSTRTrajectoryExtractor,
    SteadyStateTolerance,
    build_monte_carlo_trajectory_data,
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
from opus.models.state import ReactorState
from opus.monte_carlo import (
    FailurePolicy,
    MonteCarloEngine,
)
from opus.runners import (
    CSTRRunResult,
    CSTRSimulationRunner,
)
from opus.sampling import (
    MonteCarloSampler,
    TriangularDistribution,
    UncertainParameter,
    UncertaintySpecification,
    apply_sample,
)


NUMBER_OF_SAMPLES = 3
RANDOM_SEED = 42


@pytest.fixture
def baseline_parameters() -> SimulationParameters:
    """Return the deterministic CSTR baseline."""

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
    """Return the numerical configuration shared by all runs."""

    return SimulationConfiguration(
        time=TimeConfiguration(
            initial_time=0.0,
            final_time=20_000.0,
            number_of_evaluation_points=501,
        ),
        solver=SolverConfiguration(
            method="BDF",
            relative_tolerance=1.0e-9,
            absolute_tolerance=1.0e-11,
            max_step=25.0,
        ),
        initial_state=ReactorState(
            concentration=500.0,
            temperature=310.0,
        ),
    )


@pytest.fixture
def uncertainty_specification(
    baseline_parameters: SimulationParameters,
) -> UncertaintySpecification:
    """Return bounded uncertainty for two physical parameters."""

    return UncertaintySpecification(
        parameters=(
            UncertainParameter(
                name="Feed concentration",
                path="feed.concentration",
                distribution=TriangularDistribution(
                    lower=950.0,
                    mode=(
                        baseline_parameters.feed.concentration
                    ),
                    upper=1050.0,
                ),
            ),
            UncertainParameter(
                name="Activation energy",
                path="kinetics.activation_energy",
                distribution=TriangularDistribution(
                    lower=49_500.0,
                    mode=(
                        baseline_parameters
                        .kinetics
                        .activation_energy
                    ),
                    upper=50_500.0,
                ),
            ),
        )
    )


def test_real_cstr_monte_carlo_workflow(
    baseline_parameters: SimulationParameters,
    simulation_configuration: SimulationConfiguration,
    uncertainty_specification: UncertaintySpecification,
):
    """Run the complete sampling-to-CSTR execution workflow."""

    baseline_before_run = baseline_parameters.model_dump(
        mode="python"
    )

    sampler = MonteCarloSampler(
        uncertainty=uncertainty_specification,
        number_of_samples=NUMBER_OF_SAMPLES,
        seed=RANDOM_SEED,
    )

    runner = CSTRSimulationRunner(
        configuration=simulation_configuration,
        steady_state_tolerance=SteadyStateTolerance(
            concentration=1.0e-7,
            temperature=1.0e-7,
        ),
    )

    engine = MonteCarloEngine[
        SimulationParameters,
        CSTRRunResult,
    ](
        sampler=sampler,
        runner=runner,
        failure_policy=FailurePolicy.RAISE,
    )

    result = engine.run(
        baseline_model=baseline_parameters
    )

    # Campaign-level result structure
    assert result.number_of_samples == NUMBER_OF_SAMPLES
    assert result.number_of_successes == NUMBER_OF_SAMPLES
    assert result.number_of_failures == 0

    assert result.successful_indices == (0, 1, 2)
    assert result.failed_indices == ()
    assert result.samples.seed == RANDOM_SEED

    assert result.samples.parameter_paths == (
        "feed.concentration",
        "kinetics.activation_energy",
    )

    # Every output came from the real CSTR runner.
    assert all(
        isinstance(output, CSTRRunResult)
        for output in result.outputs
    )

    for output in result.outputs:
        simulation_result = output.simulation_result
        metrics = output.performance_metrics

        assert simulation_result.success

        assert np.isfinite(metrics.final_conversion)
        assert np.isfinite(metrics.final_concentration)
        assert np.isfinite(metrics.final_temperature)
        assert np.isfinite(metrics.maximum_temperature)
        assert np.isfinite(metrics.final_cooling_duty)

        assert 0.0 <= metrics.final_conversion <= 1.0
        assert metrics.final_concentration >= 0.0
        assert metrics.final_temperature > 0.0
        assert metrics.maximum_temperature > 0.0

    # The status table contains one successful row per sample.
    status = result.status_dataframe()

    assert status["sample_id"].tolist() == [0, 1, 2]
    assert status["status"].tolist() == [
        "success",
        "success",
        "success",
    ]

    assert status["stage"].isna().all()
    assert status["error_type"].isna().all()
    assert status["error_message"].isna().all()

    # Verify that the first engine output corresponds to the first
    # sampled parameter set by reproducing that run directly.
    first_sampled_parameters = apply_sample(
        baseline_model=baseline_parameters,
        sample=result.samples[0],
    )

    direct_output = runner.run(
        first_sampled_parameters
    )
    engine_output = result.successful_runs[0].output

    assert (
        engine_output.performance_metrics.final_conversion
        == pytest.approx(
            direct_output.performance_metrics.final_conversion,
            rel=1.0e-10,
            abs=1.0e-12,
        )
    )

    assert (
        engine_output.performance_metrics.maximum_temperature
        == pytest.approx(
            direct_output.performance_metrics.maximum_temperature,
            rel=1.0e-10,
            abs=1.0e-10,
        )
    )

    # Sampling and execution must not mutate the baseline model.
    assert baseline_parameters.model_dump(
        mode="python"
    ) == baseline_before_run

    assert baseline_parameters.feed.concentration == 1000.0
    assert (
        baseline_parameters.kinetics.activation_energy
        == 50_000.0
    )


    trajectory_data = build_monte_carlo_trajectory_data(
        result=result,
        extractor=CSTRTrajectoryExtractor(),
    )

    assert (
        trajectory_data.number_of_samples
        == NUMBER_OF_SAMPLES
    )

    assert trajectory_data.sample_ids == (
        0,
        1,
        2,
    )

    assert trajectory_data.trajectory_names == (
        "concentration",
        "temperature",
    )

    assert (
        trajectory_data.number_of_time_points
        == simulation_configuration.time.number_of_evaluation_points
    )

    assert trajectory_data[
        "concentration"
    ].shape == (
        NUMBER_OF_SAMPLES,
        simulation_configuration.time.number_of_evaluation_points,
    )

    assert trajectory_data[
        "temperature"
    ].shape == (
        NUMBER_OF_SAMPLES,
        simulation_configuration.time.number_of_evaluation_points,
    )

    assert np.isfinite(
        trajectory_data["concentration"]
    ).all()

    assert np.isfinite(
        trajectory_data["temperature"]
    ).all()