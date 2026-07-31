"""Unit tests for the sequential Monte Carlo engine."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict

import opus.monte_carlo.engine as engine_module
from opus.monte_carlo import (
    FailurePolicy,
    FailureStage,
    MonteCarloEngine,
)
from opus.sampling import (
    MonteCarloSampler,
    NormalDistribution,
    UncertainParameter,
    UncertaintySpecification,
)


NUMBER_OF_SAMPLES = 5
RANDOM_SEED = 42


class TestParameters(BaseModel):
    """Minimal immutable parameter model used by engine tests."""

    model_config = ConfigDict(frozen=True)

    value: float
    fixed_value: float


@dataclass(frozen=True, slots=True)
class FakeOutput:
    """Output returned by the fake deterministic runner."""

    sample_value: float
    fixed_value: float
    execution_index: int


class FakeRunnerError(RuntimeError):
    """Error raised intentionally by the fake runner."""


class ParameterApplicationSentinelError(RuntimeError):
    """Error raised intentionally during parameter application."""


class RecordingRunner:
    """Protocol-compatible runner that records execution order.

    Parameters
    ----------
    fail_on_indices:
        Zero-based runner-call indices that should raise an exception.
    """

    def __init__(
        self,
        fail_on_indices: set[int] | None = None,
    ) -> None:
        self.fail_on_indices = frozenset(
            fail_on_indices or set()
        )
        self.received_parameters: list[TestParameters] = []

    def run(
        self,
        parameters: TestParameters,
    ) -> FakeOutput:
        execution_index = len(self.received_parameters)

        self.received_parameters.append(parameters)

        if execution_index in self.fail_on_indices:
            raise FakeRunnerError(
                f"Fake runner failed at execution "
                f"{execution_index}."
            )

        return FakeOutput(
            sample_value=parameters.value,
            fixed_value=parameters.fixed_value,
            execution_index=execution_index,
        )


@pytest.fixture
def baseline_parameters() -> TestParameters:
    """Return the deterministic baseline used by engine tests."""

    return TestParameters(
        value=10.0,
        fixed_value=25.0,
    )


def make_sampler(
    *,
    number_of_samples: int = NUMBER_OF_SAMPLES,
    seed: int = RANDOM_SEED,
    parameter_path: str = "value",
) -> MonteCarloSampler:
    """Create a reproducible one-parameter Monte Carlo sampler."""

    uncertainty = UncertaintySpecification(
        parameters=(
            UncertainParameter(
                name="Uncertain value",
                path=parameter_path,
                distribution=NormalDistribution(
                    mean=10.0,
                    standard_deviation=1.0,
                ),
            ),
        )
    )

    return MonteCarloSampler(
        uncertainty=uncertainty,
        number_of_samples=number_of_samples,
        seed=seed,
    )


def make_engine(
    *,
    runner: RecordingRunner,
    failure_policy: FailurePolicy = FailurePolicy.CONTINUE,
    number_of_samples: int = NUMBER_OF_SAMPLES,
    seed: int = RANDOM_SEED,
    parameter_path: str = "value",
) -> MonteCarloEngine[TestParameters, FakeOutput]:
    """Create an engine using the real sampler and fake runner."""

    return MonteCarloEngine[
        TestParameters,
        FakeOutput,
    ](
        sampler=make_sampler(
            number_of_samples=number_of_samples,
            seed=seed,
            parameter_path=parameter_path,
        ),
        runner=runner,
        failure_policy=failure_policy,
    )


def test_engine_executes_all_samples_successfully(
    baseline_parameters: TestParameters,
):
    runner = RecordingRunner()
    engine = make_engine(runner=runner)

    result = engine.run(
        baseline_model=baseline_parameters
    )

    assert result.number_of_samples == NUMBER_OF_SAMPLES
    assert result.number_of_successes == NUMBER_OF_SAMPLES
    assert result.number_of_failures == 0

    assert result.successful_indices == (
        0,
        1,
        2,
        3,
        4,
    )
    assert result.failed_indices == ()

    assert len(runner.received_parameters) == NUMBER_OF_SAMPLES
    assert len(result.outputs) == NUMBER_OF_SAMPLES


def test_engine_preserves_sample_execution_order(
    baseline_parameters: TestParameters,
):
    runner = RecordingRunner()
    engine = make_engine(runner=runner)

    result = engine.run(
        baseline_model=baseline_parameters
    )

    expected_sample_values = result.samples.values[:, 0]

    received_values = np.array(
        [
            parameters.value
            for parameters in runner.received_parameters
        ]
    )

    output_values = np.array(
        [
            output.sample_value
            for output in result.outputs
        ]
    )

    output_execution_indices = tuple(
        output.execution_index
        for output in result.outputs
    )

    np.testing.assert_array_equal(
        received_values,
        expected_sample_values,
    )

    np.testing.assert_array_equal(
        output_values,
        expected_sample_values,
    )

    assert output_execution_indices == (
        0,
        1,
        2,
        3,
        4,
    )


def test_continue_policy_records_parameter_application_failures(
    baseline_parameters: TestParameters,
):
    runner = RecordingRunner()

    engine = make_engine(
        runner=runner,
        failure_policy=FailurePolicy.CONTINUE,
        parameter_path="missing.value",
    )

    result = engine.run(
        baseline_model=baseline_parameters
    )

    assert result.number_of_successes == 0
    assert result.number_of_failures == NUMBER_OF_SAMPLES

    assert result.successful_indices == ()
    assert result.failed_indices == (
        0,
        1,
        2,
        3,
        4,
    )

    assert all(
        failed_run.stage
        is FailureStage.PARAMETER_APPLICATION
        for failed_run in result.failed_runs
    )

    assert all(
        failed_run.error_type
        for failed_run in result.failed_runs
    )

    assert all(
        failed_run.error_message
        for failed_run in result.failed_runs
    )

    assert runner.received_parameters == []


def test_continue_policy_records_runner_failures_and_continues(
    baseline_parameters: TestParameters,
):
    runner = RecordingRunner(
        fail_on_indices={1, 3}
    )

    engine = make_engine(
        runner=runner,
        failure_policy=FailurePolicy.CONTINUE,
    )

    result = engine.run(
        baseline_model=baseline_parameters
    )

    assert result.number_of_successes == 3
    assert result.number_of_failures == 2

    assert result.successful_indices == (
        0,
        2,
        4,
    )
    assert result.failed_indices == (
        1,
        3,
    )

    assert tuple(
        output.execution_index
        for output in result.outputs
    ) == (
        0,
        2,
        4,
    )

    assert all(
        failed_run.stage
        is FailureStage.RUNNER_EXECUTION
        for failed_run in result.failed_runs
    )

    assert tuple(
        failed_run.error_type
        for failed_run in result.failed_runs
    ) == (
        "FakeRunnerError",
        "FakeRunnerError",
    )

    assert tuple(
        failed_run.error_message
        for failed_run in result.failed_runs
    ) == (
        "Fake runner failed at execution 1.",
        "Fake runner failed at execution 3.",
    )

    assert len(runner.received_parameters) == NUMBER_OF_SAMPLES


def test_raise_policy_reraises_parameter_application_error(
    monkeypatch: pytest.MonkeyPatch,
    baseline_parameters: TestParameters,
):
    runner = RecordingRunner()
    expected_error = ParameterApplicationSentinelError(
        "Parameter application failed."
    )

    application_calls = 0

    def raise_parameter_application_error(
        *,
        baseline_model: BaseModel,
        sample: Mapping[str, float],
    ) -> TestParameters:
        nonlocal application_calls

        application_calls += 1

        del baseline_model, sample

        raise expected_error

    monkeypatch.setattr(
        engine_module,
        "apply_sample",
        raise_parameter_application_error,
    )

    engine = make_engine(
        runner=runner,
        failure_policy=FailurePolicy.RAISE,
    )

    with pytest.raises(
        ParameterApplicationSentinelError,
        match="Parameter application failed",
    ) as exception_info:
        engine.run(
            baseline_model=baseline_parameters
        )

    assert exception_info.value is expected_error
    assert application_calls == 1
    assert runner.received_parameters == []


def test_raise_policy_reraises_runner_error_and_stops(
    baseline_parameters: TestParameters,
):
    runner = RecordingRunner(
        fail_on_indices={1}
    )

    engine = make_engine(
        runner=runner,
        failure_policy=FailurePolicy.RAISE,
    )

    with pytest.raises(
        FakeRunnerError,
        match="Fake runner failed at execution 1",
    ):
        engine.run(
            baseline_model=baseline_parameters
        )

    assert len(runner.received_parameters) == 2

    assert runner.received_parameters[0] is not (
        baseline_parameters
    )
    assert runner.received_parameters[1] is not (
        baseline_parameters
    )


def test_engine_is_reproducible_for_same_seed(
    baseline_parameters: TestParameters,
):
    first_runner = RecordingRunner()
    second_runner = RecordingRunner()

    first_engine = make_engine(
        runner=first_runner,
        seed=12345,
    )
    second_engine = make_engine(
        runner=second_runner,
        seed=12345,
    )

    first_result = first_engine.run(
        baseline_model=baseline_parameters
    )
    second_result = second_engine.run(
        baseline_model=baseline_parameters
    )

    np.testing.assert_array_equal(
        first_result.samples.values,
        second_result.samples.values,
    )

    assert first_result.samples.seed == 12345
    assert second_result.samples.seed == 12345

    assert first_result.successful_indices == (
        second_result.successful_indices
    )
    assert first_result.failed_indices == (
        second_result.failed_indices
    )
    assert first_result.outputs == second_result.outputs


def test_engine_does_not_mutate_baseline_model(
    baseline_parameters: TestParameters,
):
    original_dump = baseline_parameters.model_dump(
        mode="python"
    )

    runner = RecordingRunner()
    engine = make_engine(runner=runner)

    result = engine.run(
        baseline_model=baseline_parameters
    )

    assert baseline_parameters.model_dump(
        mode="python"
    ) == original_dump

    assert baseline_parameters.value == 10.0
    assert baseline_parameters.fixed_value == 25.0

    assert all(
        parameters is not baseline_parameters
        for parameters in runner.received_parameters
    )

    assert len(
        {
            id(parameters)
            for parameters in runner.received_parameters
        }
    ) == NUMBER_OF_SAMPLES

    assert all(
        parameters.fixed_value
        == baseline_parameters.fixed_value
        for parameters in runner.received_parameters
    )

    assert result.number_of_samples == NUMBER_OF_SAMPLES