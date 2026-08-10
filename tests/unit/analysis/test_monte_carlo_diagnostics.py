"""Tests for Boolean Monte Carlo output diagnostics."""

from __future__ import annotations

import pandas as pd
import pytest

from opus.analysis import (
    MonteCarloAnalysisData,
    summarize_boolean_outputs,
)


@pytest.fixture
def analysis_data() -> MonteCarloAnalysisData:
    return MonteCarloAnalysisData(
        _dataframe=pd.DataFrame(
            {
                "sample_id": [0, 1, 2, 3],
                "input.x": [1.0, 2.0, 3.0, 4.0],
                "temperature": [
                    300.0,
                    310.0,
                    320.0,
                    330.0,
                ],
                "converged": [
                    True,
                    True,
                    False,
                    True,
                ],
                "safe": [
                    True,
                    False,
                    False,
                    True,
                ],
            }
        ),
        input_columns=("input.x",),
        output_columns=(
            "temperature",
            "converged",
            "safe",
        ),
    )


def test_boolean_summary_counts_and_rates(
    analysis_data: MonteCarloAnalysisData,
):
    summary = summarize_boolean_outputs(
        analysis_data,
        output_columns=("converged",),
    )

    row = summary.loc["converged"]

    assert row["number_of_observations"] == 4
    assert row["true_count"] == 3
    assert row["false_count"] == 1
    assert row["true_rate"] == pytest.approx(0.75)
    assert row["false_rate"] == pytest.approx(0.25)


def test_boolean_summary_detects_all_boolean_outputs(
    analysis_data: MonteCarloAnalysisData,
):
    summary = summarize_boolean_outputs(
        analysis_data
    )

    assert tuple(summary.index) == (
        "converged",
        "safe",
    )


def test_boolean_summary_preserves_requested_order(
    analysis_data: MonteCarloAnalysisData,
):
    summary = summarize_boolean_outputs(
        analysis_data,
        output_columns=(
            "safe",
            "converged",
        ),
    )

    assert tuple(summary.index) == (
        "safe",
        "converged",
    )


def test_boolean_summary_rejects_numeric_output(
    analysis_data: MonteCarloAnalysisData,
):
    with pytest.raises(
        TypeError,
        match="is not Boolean",
    ):
        summarize_boolean_outputs(
            analysis_data,
            output_columns=("temperature",),
        )


def test_boolean_summary_rejects_unknown_output(
    analysis_data: MonteCarloAnalysisData,
):
    with pytest.raises(
        ValueError,
        match="not extracted output metrics",
    ):
        summarize_boolean_outputs(
            analysis_data,
            output_columns=("unknown",),
        )