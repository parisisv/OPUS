"""Tests for generic Monte Carlo output extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from opus.analysis import (
    MonteCarloAnalysisData,
    OutputExtractor,
    build_monte_carlo_analysis_data,
)
from opus.monte_carlo import (
    FailedRun,
    FailureStage,
    MonteCarloResult,
    SuccessfulRun,
)
from opus.sampling import SampleSet


@dataclass(frozen=True, slots=True)
class FakeOutput:
    yield_value: float
    temperature: float
    converged: bool


class FakeExtractor:
    def extract(
        self,
        output: FakeOutput,
    ) -> dict[str, float | bool]:
        return {
            "yield_value": output.yield_value,
            "temperature": output.temperature,
            "converged": output.converged,
        }


@pytest.fixture
def sample_set() -> SampleSet:
    return SampleSet(
        values=np.array(
            [
                [1.0, 10.0],
                [2.0, 20.0],
                [3.0, 30.0],
            ]
        ),
        parameter_names=(
            "Input one",
            "Input two",
        ),
        parameter_paths=(
            "input.one",
            "input.two",
        ),
        seed=42,
        method="monte_carlo",
        distribution_metadata=(
            {"kind": "uniform"},
            {"kind": "uniform"},
        ),
    )


@pytest.fixture
def monte_carlo_result(
    sample_set: SampleSet,
) -> MonteCarloResult[FakeOutput]:
    return MonteCarloResult(
        samples=sample_set,
        successful_runs=(
            SuccessfulRun(
                sample_index=2,
                output=FakeOutput(
                    yield_value=0.8,
                    temperature=320.0,
                    converged=True,
                ),
            ),
            SuccessfulRun(
                sample_index=0,
                output=FakeOutput(
                    yield_value=0.6,
                    temperature=310.0,
                    converged=True,
                ),
            ),
        ),
        failed_runs=(
            FailedRun(
                sample_index=1,
                stage=FailureStage.RUNNER_EXECUTION,
                error_type="RuntimeError",
                error_message="Simulation failed.",
            ),
        ),
    )


def test_fake_extractor_satisfies_protocol():
    assert isinstance(
        FakeExtractor(),
        OutputExtractor,
    )


def test_build_analysis_data_aligns_inputs_and_outputs(
    monte_carlo_result: MonteCarloResult[FakeOutput],
):
    data = build_monte_carlo_analysis_data(
        result=monte_carlo_result,
        extractor=FakeExtractor(),
    )

    dataframe = data.to_dataframe()

    assert data.input_columns == (
        "input.one",
        "input.two",
    )

    assert data.output_columns == (
        "yield_value",
        "temperature",
        "converged",
    )

    assert data.sample_ids == (0, 2)
    assert data.number_of_rows == 2

    expected = pd.DataFrame(
        {
            "sample_id": [0, 2],
            "input.one": [1.0, 3.0],
            "input.two": [10.0, 30.0],
            "yield_value": [0.6, 0.8],
            "temperature": [310.0, 320.0],
            "converged": [True, True],
        }
    )

    pd.testing.assert_frame_equal(
        dataframe,
        expected,
    )


def test_analysis_data_returns_independent_dataframe(
    monte_carlo_result: MonteCarloResult[FakeOutput],
):
    data = build_monte_carlo_analysis_data(
        result=monte_carlo_result,
        extractor=FakeExtractor(),
    )

    first = data.to_dataframe()
    second = data.to_dataframe()

    assert first is not second

    first.loc[0, "yield_value"] = -1.0

    assert (
        second.loc[0, "yield_value"]
        == pytest.approx(0.6)
    )


def test_builder_rejects_inconsistent_output_schema(
    monte_carlo_result: MonteCarloResult[FakeOutput],
):
    class InconsistentExtractor:
        def extract(
            self,
            output: FakeOutput,
        ) -> dict[str, float]:
            if output.yield_value > 0.7:
                return {
                    "different_metric":
                        output.temperature
                }

            return {
                "yield_value":
                    output.yield_value
            }

    with pytest.raises(
        ValueError,
        match="inconsistent output metrics",
    ):
        build_monte_carlo_analysis_data(
            result=monte_carlo_result,
            extractor=InconsistentExtractor(),
        )


def test_builder_rejects_input_output_name_collision(
    monte_carlo_result: MonteCarloResult[FakeOutput],
):
    class CollidingExtractor:
        def extract(
            self,
            output: FakeOutput,
        ) -> dict[str, float]:
            return {
                "input.one":
                    output.yield_value
            }

    with pytest.raises(
        ValueError,
        match="collide with input parameter paths",
    ):
        build_monte_carlo_analysis_data(
            result=monte_carlo_result,
            extractor=CollidingExtractor(),
        )


def test_builder_requires_successful_run(
    sample_set: SampleSet,
):
    result: MonteCarloResult[FakeOutput] = (
        MonteCarloResult(
            samples=sample_set,
            successful_runs=(),
            failed_runs=tuple(
                FailedRun(
                    sample_index=index,
                    stage=FailureStage.RUNNER_EXECUTION,
                    error_type="RuntimeError",
                    error_message="Failed.",
                )
                for index in range(3)
            ),
        )
    )

    with pytest.raises(
        ValueError,
        match="at least one successful run",
    ):
        build_monte_carlo_analysis_data(
            result=result,
            extractor=FakeExtractor(),
        )