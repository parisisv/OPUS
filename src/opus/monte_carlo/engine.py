"""Sequential Monte Carlo execution engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from pydantic import BaseModel

from opus.runners import SimulationRunner
from opus.sampling import MonteCarloSampler, apply_sample

from .policies import FailurePolicy
from .results import (
    FailedRun,
    FailureStage,
    MonteCarloResult,
    SuccessfulRun,
)


ParameterT = TypeVar(
    "ParameterT",
    bound=BaseModel,
)
OutputT = TypeVar("OutputT")


@dataclass(frozen=True, slots=True)
class MonteCarloEngine(Generic[ParameterT, OutputT]):
    """Execute sampled deterministic simulations sequentially.

    The engine coordinates four model-independent operations:

    1. Generate a ``SampleSet`` using the configured sampler.
    2. Apply each sample to the deterministic baseline model.
    3. Execute the configured simulation runner.
    4. Record each sample as either successful or failed.

    The sampler generates uncertain inputs, while the runner owns all
    model-specific simulation and post-processing logic.

    Parameters
    ----------
    sampler:
        Monte Carlo sampler used to generate the uncertain input matrix.
    runner:
        Deterministic simulation runner invoked once per valid sample.
    failure_policy:
        Policy controlling whether individual failures are recorded or
        immediately re-raised.
    """

    sampler: MonteCarloSampler
    runner: SimulationRunner[ParameterT, OutputT]
    failure_policy: FailurePolicy = FailurePolicy.CONTINUE

    def __post_init__(self) -> None:
        """Validate engine configuration."""

        if not isinstance(self.sampler, MonteCarloSampler):
            raise TypeError(
                "sampler must be a MonteCarloSampler instance"
            )

        if not isinstance(self.runner, SimulationRunner):
            raise TypeError(
                "runner must satisfy the SimulationRunner protocol"
            )

        if not isinstance(self.failure_policy, FailurePolicy):
            raise TypeError(
                "failure_policy must be a FailurePolicy"
            )

    def run(
        self,
        baseline_model: ParameterT,
    ) -> MonteCarloResult[OutputT]:
        """Execute the complete Monte Carlo campaign.

        Parameters
        ----------
        baseline_model:
            Validated deterministic Pydantic model from which every
            sampled parameter model is reconstructed.

        Returns
        -------
        MonteCarloResult[OutputT]
            Original samples together with all successful and failed
            run records.

        Notes
        -----
        Sampling errors raised by ``sampler.sample()`` are campaign-level
        errors and are therefore always propagated. ``FailurePolicy``
        applies only after the sample matrix has been generated, during
        parameter application and runner execution.
        """

        if not isinstance(baseline_model, BaseModel):
            raise TypeError(
                "baseline_model must be a Pydantic BaseModel instance"
            )

        sample_set = self.sampler.sample()

        successful_runs: list[SuccessfulRun[OutputT]] = []
        failed_runs: list[FailedRun] = []

        for sample_index in range(len(sample_set)):
            sample = sample_set[sample_index]

            try:
                sampled_model = apply_sample(
                    baseline_model=baseline_model,
                    sample=sample,
                )
            except Exception as error:
                if self.failure_policy.should_raise:
                    raise

                failed_runs.append(
                    FailedRun.from_exception(
                        sample_index=sample_index,
                        stage=(
                            FailureStage.PARAMETER_APPLICATION
                        ),
                        error=error,
                    )
                )
                continue

            try:
                output = self.runner.run(sampled_model)
            except Exception as error:
                if self.failure_policy.should_raise:
                    raise

                failed_runs.append(
                    FailedRun.from_exception(
                        sample_index=sample_index,
                        stage=FailureStage.RUNNER_EXECUTION,
                        error=error,
                    )
                )
                continue

            successful_runs.append(
                SuccessfulRun(
                    sample_index=sample_index,
                    output=output,
                )
            )

        return MonteCarloResult(
            samples=sample_set,
            successful_runs=tuple(successful_runs),
            failed_runs=tuple(failed_runs),
        )