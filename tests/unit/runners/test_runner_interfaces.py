"""Tests for the generic simulation-runner protocol."""

from __future__ import annotations

from dataclasses import dataclass

from opus.runners import SimulationRunner


@dataclass(frozen=True, slots=True)
class FakeParameters:
    """Minimal deterministic input used for protocol testing."""

    input_value: float


@dataclass(frozen=True, slots=True)
class FakeOutput:
    """Minimal deterministic output used for protocol testing."""

    output_value: float


class FakeSimulationRunner:
    """Structurally compatible runner that performs a simple calculation."""

    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier

    def run(
        self,
        parameters: FakeParameters,
    ) -> FakeOutput:
        return FakeOutput(
            output_value=parameters.input_value * self.multiplier
        )


class ObjectWithoutRunMethod:
    """Object that does not satisfy the SimulationRunner protocol."""


def execute_simulation(
    runner: SimulationRunner[FakeParameters, FakeOutput],
    parameters: FakeParameters,
) -> FakeOutput:
    """Execute a runner through the generic protocol interface."""

    return runner.run(parameters)


def test_fake_runner_satisfies_runtime_protocol():
    runner = FakeSimulationRunner(multiplier=2.0)

    assert isinstance(runner, SimulationRunner)


def test_fake_runner_can_be_used_through_protocol():
    runner: SimulationRunner[
        FakeParameters,
        FakeOutput,
    ] = FakeSimulationRunner(multiplier=2.5)

    parameters = FakeParameters(input_value=4.0)

    output = execute_simulation(
        runner=runner,
        parameters=parameters,
    )

    assert isinstance(output, FakeOutput)
    assert output.output_value == 10.0


def test_protocol_does_not_require_explicit_inheritance():
    assert SimulationRunner not in FakeSimulationRunner.__bases__

    runner = FakeSimulationRunner(multiplier=3.0)
    output = runner.run(FakeParameters(input_value=5.0))

    assert output == FakeOutput(output_value=15.0)


def test_object_without_run_method_fails_runtime_check():
    incompatible_object = ObjectWithoutRunMethod()

    assert not isinstance(
        incompatible_object,
        SimulationRunner,
    )